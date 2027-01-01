//! [`GpuSchur`]: the Schur reduction of a damped system on the device, and
//! the solve around it.
//!
//! The reduction splits the parameter blocks into eliminated blocks (in
//! bundle adjustment the points) and kept blocks (the cameras). An observer
//! is a coupling tile `C_o` of H between an eliminated block `e` and a kept
//! block `k`. S, the reduced system, is H over the kept blocks less the
//! eliminated blocks' part. A solve from H's tile values and the gradient
//! `b`, all on the device:
//!
//! 1. each eliminated block's diagonal tile `D_e` is factored (Cholesky),
//!    and `z_e = D_e^-1 b_e`;
//! 2. per observer, `W_o = C_o D_e^-1`;
//! 3. each tile of S is H's tile less `W_oa C_ob^T` over the pairs of
//!    observers `(oa, ob)` of one eliminated block that touch it (or steps
//!    2 and 3 from `D_e`'s Cholesky factor `L_e`: `W_o = C_o L_e^-T` and
//!    `W_oa W_ob^T`, with [`GpuSchurParams::root_w`]);
//! 4. the reduced right-hand side is `b_k` less `C_o z_e` over the kept
//!    block's observers;
//! 5. S is factored and solved for the kept blocks' step `x_k` (a
//!    [`GpuFactor`], or [`GpuCg`](crate::GpuCg)), and the solution may be
//!    refined against S (for an f32 factor);
//! 6. the eliminated blocks' step is `x_e = D_e^-1 (b_e - sum of C_o^T x_k)`
//!    over the block's observers.
//!
//! `D_e^-1` is applied by two triangular solves with `D_e`'s factor. H and
//! the gradient are in the solve's [`Values`]; S and its vectors in the
//! wide scalar ([`Wide`]), or in f32 with
//! [`GpuSchurParams::f32_reduction`]. Blocks are at most 64 columns wide.
//!
//! The refinement decides on the device whether its next step is due, so a
//! solve waits once: [`GpuSchur::solve`] reads the step, the pivot flags and
//! the refinement's state in one copy.

// D_e^-1 is never formed: multiplying by a rounded inverse loses digits in
// proportion to D_e's condition number, high for a point seen along nearly
// parallel rays.

use std::sync::Arc;

use arael_faer::bsc::SymbolicSparseBlockColMat;
use arael_faer::schur::{SchurReal, SchurSymbolic};

use crate::plan::SparseIndex;
use crate::supernodal::GpuFactor;
use crate::{Arg, Device, GpuError, Lane, Launch, Layout, Scope, Section, THREADS_AT_ONCE, Values, WIDE, Wide, define_u32s};

mod batches;

use batches::Plans;
#[doc(hidden)]
pub use batches::SplitH;

/// No kept-kept tile behind a tile of S.
const NONE: u32 = u32::MAX;

// The header of the reduction's plan buffer: where each table and array
// starts.
/// The eliminated blocks: a record of [`SE_REC`] words each (the `SE_*`
/// fields), and one more at the end for the end of the last block's
/// observers.
pub(crate) const SE: usize = 0;
/// The observers (an eliminated block's coupling to a kept block), in the
/// order of their eliminated blocks: a record of [`so_rec`] words each (the
/// `SO_*` fields).
pub(crate) const SO: usize = 1;
pub(crate) const ST_VAL_OFF: usize = 2;
/// Per tile of S: its row kept block, and its column kept block. Their
/// widths are the tile's rows and columns ([`tile_dims`]).
pub(crate) const ST_A: usize = 3;
pub(crate) const ST_B: usize = 4;
/// Per tile of S: the value offset in h of the kept-kept tile behind it, or
/// [`NONE`]. Empty in a batch's plan, whose tiles of S hold H's already.
pub(crate) const ST_COPY_OFF: usize = 5;
/// Per tile of S: where its pairs start (two observers of one eliminated
/// block: a term of the tile), the next tile's the end. In a [`SchurPlan`]
/// counted in pairs, on the device in words of the pairs' records
/// ([`pair_places`]), which the device writes (`k_schur_pairs`).
pub(crate) const ST_PAIR_PTR: usize = 6;
/// Per kept block: its first observer's place among all observers taken by
/// kept block, the next block's the end.
pub(crate) const SK_OBS_PTR: usize = 7;
pub(crate) const SK_S_OFF: usize = 8;
pub(crate) const SK_ORIG_OFF: usize = 9;
pub(crate) const SK_W: usize = 10;
/// The blocks of `k_schur_tiles` ([`tile_blocks`]), added by
/// [`GpuSchur`]'s build.
pub(crate) const SB_ITEMS: usize = 11;
/// Per kept block: its first tile of S, the next block's the end.
pub(crate) const SK_T_PTR: usize = 12;
/// Per eliminated block: its first pair in `k_schur_pairs`' threads, the
/// next block's the end (m observers make m (m + 1) / 2 pairs).
pub(crate) const SE_PAIR_PTR: usize = 13;
/// Per kept block: the sizes word ([`so_dims`]) all its observers share;
/// when they differ, the block's width with [`PAIR_MIXED`]; for a block
/// without observers, its width. The width is in the low byte in every
/// case: the tile kernels take a tile's columns from it.
/// [`PAIR_SHORT`] is added on the device ([`pair_places`]).
pub(crate) const SK_PAIR_DIMS: usize = 14;
/// Per kept block: the value offset in w of its first observer's W, the
/// others' follow in the order of their places ([`SO_PLACE`]).
pub(crate) const SK_W_OFF: usize = 15;
/// Per [`OBS_STEP`] observers: the eliminated block of the first of them,
/// from which the kernels walk to an observer's.
pub(crate) const SO_ELIM: usize = 16;
pub(crate) const SHEADER: usize = 32;
/// The observers an entry of [`SO_ELIM`] is for.
const OBS_STEP: usize = 16;
/// In [`SK_PAIR_DIMS`]: the block's observers differ in sizes.
pub(crate) const PAIR_MIXED: u32 = 1 << 31;
/// In [`SK_PAIR_DIMS`]: 16 bits name one of the block's observers.
pub(crate) const PAIR_SHORT: u32 = 1 << 30;

// The words of a pair's expanded record, what `k_schur_tiles` needs of the
// pair's observers (oa of the tile's row block, ob of its column block),
// grouped by tile (ST_PAIR_PTR), a tile's pairs in no fixed order: written
// on the device once per structure (`k_schur_pairs`, from the observers'
// records) into a block of their own, so the tile kernel reads a pair in
// one step and the host neither builds nor uploads the pairs. ob's sizes
// are its column block's (SK_PAIR_DIMS), or, when the block's observers
// differ in sizes, the record's third word. Between two blocks of
// PAIR_SHORT a record is one word: the places of oa (low half) and ob
// (high half) among their blocks' observers, which SK_W_OFF and the
// blocks' sizes turn into offsets.
/// The value offset of W_oa in w.
pub(crate) const PX_W_OFF: usize = 0;
/// The value offset of ob's coupling tile in h, or of W_ob in w
/// ([`GpuSchurParams::root_w`]).
pub(crate) const PX_C_OFF: usize = 1;
/// ob's sizes ([`so_dims`]), in a column of [`PAIR_MIXED`].
pub(crate) const PX_DIMS: usize = 2;
/// The words of a pair's record with its offsets, without sizes.
pub(crate) const PX_OFFS: usize = 2;

// The words of a kept block's observer's expanded record, what
// `k_schur_rhs` needs of the observer and its eliminated block, the
// observers by kept block ([`SK_OBS_PTR`], [`SO_PLACE`]): written on the
// device once per structure (`k_schur_kobs`) after the pairs' records, so
// the kernel reads an observer in one step, not through its record and its
// eliminated block's.
/// The observer's sizes ([`so_dims`]).
pub(crate) const KO_DIMS: usize = 0;
/// The value offset of its coupling tile in h.
pub(crate) const KO_C_OFF: usize = 1;
/// The value offset of its eliminated block's z.
pub(crate) const KO_Z_OFF: usize = 2;
pub(crate) const KO_REC: usize = 3;

// The words of a kept block's tile entry's expanded record, what
// `k_symv_sub` needs of a tile of S touching the block, one per entry of
// `kt` in its order: written on the device once per structure
// (`k_schur_kt`) after the kept blocks' observers' records, so the kernel
// reads a tile in one step, not through the tile arrays (`ST_*`) and the
// other block's offset (`SK_S_OFF`).
/// The tile's value offset in s.
pub(crate) const KT_VAL_OFF: usize = 0;
/// The tile's sizes and how the block uses it ([`kt_dims`]).
pub(crate) const KT_DIMS: usize = 1;
/// The other block's offset in the reduced vector: the tile's column
/// block's, or its row block's when transposed.
pub(crate) const KT_X_OFF: usize = 2;
pub(crate) const KT_REC: usize = 3;

// A tile of S of more pairs than a block forms beside the others
// ([`GpuSchurParams::part_pairs`]) is cut into parts, ranges of its pairs,
// a block of `k_schur_tile_parts` each, which leaves the part's sums in a
// scratch array; `k_schur_tile_finish` adds a cut tile's parts and writes
// the tile of S. Both read tables of [`GpuSchur`]'s build ([`tile_parts`]).
// The words of a part's record:
/// Its tile.
pub(crate) const PT_TILE: usize = 0;
/// Its first pair and the end of its pairs, among the tile's.
pub(crate) const PT_Q0: usize = 1;
pub(crate) const PT_Q1: usize = 2;
/// The value offset of its sums in the scratch array: the tile's rows
/// times its columns, column-major as the tile.
pub(crate) const PT_OUT: usize = 3;
pub(crate) const PT_REC: usize = 4;
// The words of a cut tile's record:
/// The tile.
pub(crate) const PC_TILE: usize = 0;
/// The value offset of its first part's sums; its parts follow each other.
pub(crate) const PC_OUT: usize = 1;
/// Its parts.
pub(crate) const PC_PARTS: usize = 2;
pub(crate) const PC_REC: usize = 3;

// The words of an eliminated block's record ([`SE`]). A kernel that walks
// the blocks reads one table, not an array per field.
/// The value offset of its diagonal tile in h.
pub(crate) const SE_DIAG_OFF: usize = 0;
pub(crate) const SE_W: usize = 1;
/// Its scalar offset in the gradient and the step.
pub(crate) const SE_ORIG_OFF: usize = 2;
/// Its first observer; the next record's is the end of its observers.
pub(crate) const SE_OBS_PTR: usize = 3;
/// The value offset of its square in dfac.
pub(crate) const SE_DFAC_OFF: usize = 4;
/// Its value offset in z.
pub(crate) const SE_Z_OFF: usize = 5;
pub(crate) const SE_REC: usize = 6;

// The words of an observer's record ([`SO`]). A large reduction has more
// observers than anything but pairs, so the record leaves out what follows
// from its eliminated block, found by [`SO_ELIM`] and the blocks' first
// observers, and from its kept block: the widths, the offset in the step,
// and the offset in W where it can.
/// Its kept block, and in the top bit whether its coupling tile is stored
/// (eliminated, kept).
pub(crate) const SO_KEPT: usize = 0;
/// Its place among its kept block's observers, in the order of their
/// eliminated blocks.
pub(crate) const SO_PLACE: usize = 1;
/// The value offset of its coupling tile in h.
pub(crate) const SO_CA_OFF: usize = 2;
/// The value offset of W_o in w, a word the record has only where the
/// eliminated blocks differ in width ([`so_rec`]). W is laid out by kept
/// block, a block's observers in the order of their places: the tiles of a
/// row of S read one stretch of it. With one width the offset follows from
/// the kept block's ([`SK_W_OFF`]) and the place.
pub(crate) const SO_W_OFF: usize = 3;

/// The words of an observer's record in a reduction of eliminated blocks of
/// the widths `elim_w`.
fn so_rec(elim_w: &[SparseIndex]) -> usize {
    if elim_w.windows(2).all(|w| w[0] == w[1]) { SO_W_OFF } else { SO_W_OFF + 1 }
}

/// An observer's sizes in one word: the width of its kept block (bits 0 to
/// 7), of its eliminated block (bits 8 to 15), and `trans` (bit 16): whether
/// its coupling tile is stored (eliminated, kept). The kernels' `DIMS_WO`,
/// `DIMS_WE` and `DIMS_TRANS` take it apart.
///
/// ```ignore
/// assert_eq!(so_dims(9, 3, true), 0x10309);
/// ```
fn so_dims(wo: u32, we: u32, trans: bool) -> u32 {
    assert!(wo < 256 && we < 256, "a block of {} columns does not fit an observer's sizes word", wo.max(we));
    wo | we << 8 | (trans as u32) << 16
}

/// A kept block's tile entry's sizes word ([`KT_DIMS`]), as `k_schur_kt`
/// packs it: the tile's rows and columns (at most 64, [`round_cap`]),
/// whether the block is its column block (the tile then transposed gives
/// the block's rows), and whether it is a diagonal tile (stored
/// upper-only). The kernel's `KT_WR`, `KT_WC`, `KT_TRANS` and `KT_DIAG`
/// take it apart.
///
/// ```ignore
/// assert_eq!(kt_dims(9, 3, true, false), 0x10309);
/// ```
#[cfg(test)]
fn kt_dims(wr: u32, wc: u32, trans: bool, diag: bool) -> u32 {
    wr | wc << 8 | (trans as u32) << 16 | (diag as u32) << 17
}

/// The order the blocks that form S take its tiles in
/// ([`GpuSchurParams::tile_order`]), with several units a block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TileOrder {
    /// By pair count, most first: the longest work starts first and a
    /// block's units finish together.
    Pairs,
    /// Column by column of S, the kept blocks renumbered so that blocks
    /// next to each other share many eliminated blocks (a chain, each next
    /// block the one sharing the most with the last; a block shared by
    /// nearly all others last): the tiles that run together share their
    /// eliminated blocks, so they read the same values of W and H. A block
    /// that would outlast the blocks after it goes first, so a reduction of
    /// few blocks is taken about as [`TileOrder::Pairs`] takes it. Faster
    /// where W and H's coupling tiles are several times the device's cache:
    /// a bundle adjustment of millions of observations.
    Columns,
}

/// The settings of a [`GpuSchur`] ([`GpuSchur::with_params`],
/// [`GpuSchur::whole_with_params`]): how the forming of S is cut over the
/// device, the scalar of the reduction, and the warps a kept block takes.
///
/// S is formed a tile at a time, each tile by a unit of threads of the
/// device's lockstep width ([`Arch::warp`], at least 32), which sums the
/// tile's pairs: the pairs of observers of one eliminated block, a term of
/// the tile each. When the kernel's shared memory would not fit the device
/// ([`Arch::shared_bytes`]), a default `tile_warps` is lowered first, then
/// a default `tile_groups`; a value set here that does not fit makes the
/// constructor return [`GpuError::Limit`].
///
/// A tile of many pairs is cut into parts, a block each, formed beside the
/// other tiles and added by a kernel of their own: the tile of two cameras
/// that share their intrinsics has a pair for every point both see, and one
/// block would keep the whole launch waiting for it. A tile is cut when its
/// block would take more than half again the launch's balanced share of
/// time (its blocks' time over the blocks the device runs at once), into
/// parts of at most that many pairs, between
/// [`min_part_pairs`](GpuSchurParams::min_part_pairs) and
/// [`part_pairs`](GpuSchurParams::part_pairs) ([`GpuSchur::part_size`]): a
/// small reduction, one that does not fill the device, cuts its tiles finer.
///
/// ```
/// use arael_gpu::GpuSchurParams;
/// // one lane group per unit, the rest as the device has it
/// let params = GpuSchurParams { tile_groups: Some(1), ..Default::default() };
/// assert_eq!((params.split_pairs, params.min_part_pairs, params.part_pairs), (128, 128, 4096));
/// ```
///
/// [`Arch::warp`]: crate::Arch::warp
/// [`Arch::shared_bytes`]: crate::Arch::shared_bytes
#[derive(Clone, Copy, Debug)]
pub struct GpuSchurParams {
    /// Units per block of the forming of S, at least 1. With several, a
    /// tile of more than [`split_pairs`](Self::split_pairs) pairs takes a
    /// whole block, split over its units, and the other tiles a unit each.
    /// `None` (the default) takes the device's value
    /// ([`Self::tile_warps_on`]).
    pub tile_warps: Option<u32>,
    /// The most pairs a tile may have and still take one unit of a block of
    /// several ([`tile_warps`](Self::tile_warps)); a tile with more takes a
    /// whole block. Default 128.
    pub split_pairs: u32,
    /// The most pairs a tile may have and be formed by one block. A tile
    /// with more is cut into parts of about equal size, at most this many
    /// pairs each: a block a part, run beside the other tiles' blocks, and
    /// a kernel of its own adds the parts' sums in their order. A reduction
    /// whose balanced share of time is shorter cuts at fewer pairs, down to
    /// [`min_part_pairs`](Self::min_part_pairs) ([`GpuSchur::part_size`]).
    /// 0 cuts no tile. Default 4096.
    pub part_pairs: u32,
    /// The fewest pairs a small reduction cuts its tiles at
    /// ([`part_pairs`](Self::part_pairs)); at or above `part_pairs` the
    /// cut is `part_pairs` on every reduction. Default 128.
    pub min_part_pairs: u32,
    /// The most observers a kept block may have for its pairs to be kept
    /// short: a pair of two such blocks takes 4 bytes of device memory
    /// instead of 8, a place of 16 bits for each observer. It needs
    /// observers of one size in each block and [`root_w`](Self::root_w);
    /// the other pairs take 8 bytes. At most 65536 counts, 0 keeps no pair
    /// short. Default 65536.
    pub short_pairs: u32,
    /// The order the blocks take the tiles in, with several units a block.
    /// `None` (the default) takes the device's ([`Self::tile_order_on`]).
    pub tile_order: Option<TileOrder>,
    /// Lane groups per unit: 1, 2, 4 or 8. Each group sums different pairs
    /// of the tile, and the groups' sums are added at the tile's end. More
    /// groups leave fewer lanes idle on small tiles (a 6 x 6 tile on 32
    /// lanes keeps 36 of 64 lane-products busy with one group, 36 of 48
    /// with two) and take more registers and shared memory. `None` (the
    /// default) takes two when they issue more than 10% fewer products over
    /// the reduction's tiles than one, else one; on an Apple GPU also one
    /// where every tile is summed by rows ([`row_lanes`](Self::row_lanes)),
    /// whose products do not go by groups. For large direct f64
    /// reductions on CUDA, arael may set this to one based on the
    /// coupling layout and the device's L2 cache size.
    pub tile_groups: Option<u32>,
    /// Whether the reduction computes in f32, as the host's f32 solve does:
    /// the eliminated blocks' factors, W, S, the reduced right-hand side,
    /// the kept blocks' solution and the eliminated blocks' step, from the
    /// inputs rounded to f32 (an f32 model's [`Values`] already are), all
    /// stored in f32 (the step in the solve's values). For a solve whose
    /// factor is f32 and that does not refine against S (a refined solve
    /// panics), or by conjugate gradients in f32. Default `false`: the
    /// reduction computes in the wide scalar.
    pub f32_reduction: bool,
    /// Whether S is formed from W alone. With `D_e = L_e L_e^T` the
    /// Cholesky factor of an eliminated block's diagonal tile, `true` takes
    /// `W_o = C_o L_e^-T` and subtracts `W_oa W_ob^T` per pair; `false`
    /// takes `W_o = C_o D_e^-1` and subtracts `W_oa C_ob^T`, the coupling
    /// tiles `C_ob` read from H. The two are equal up to rounding and take
    /// the same memory; with `true` a pair's two sides are read from one
    /// array, laid out by kept block, instead of two. `None` (the default)
    /// takes it where the tiles are summed by rows
    /// ([`row_lanes`](Self::row_lanes)), which need it, and always on an
    /// integrated AMD GPU ([`Self::root_w_on`]).
    pub root_w: Option<bool>,
    /// Whether a unit's lanes are rows when it sums a tile's pairs. `true`:
    /// each lane takes a row of its pair's two sides, and a step sums as
    /// many pairs as the unit has lanes for (10 of 6-column kept blocks on
    /// 64 lanes). `false`: each lane takes entries of the tile, and a step
    /// sums one pair per lane group ([`tile_groups`](Self::tile_groups)).
    /// Rows need an eliminated block, shared memory for them and enough
    /// pairs a step: 3 where the reduction computes in f32, 4 in the wide
    /// scalar. Without these, or with [`root_w`](Self::root_w)
    /// `Some(false)`, the reduction takes entries ([`GpuSchur::row_lanes`]
    /// says which it took), as do tiles whose pairs are narrower than the
    /// widest eliminated block. Default `true`.
    pub row_lanes: bool,
    /// Warps (32 threads) a kept block takes in the kernels with a lane per
    /// row of the block: the reduced right-hand side (over the block's
    /// observers) and the refinement's residual (over its tiles of S). 1 to
    /// 32. `None` (the default) takes, per kernel, the power of two that
    /// gives each lane group about 8 of the average kept block's items, at
    /// most 32 for the right-hand side and 8 for the residual. Kept blocks
    /// wider than 32 columns take one warp.
    pub kept_warps: Option<u32>,
    /// Host threads of arael's worker pool ([`arael_faer::pool`]) that
    /// build the reduction's plan, at least 1. The plan does not depend on
    /// it. Default 1.
    pub threads: usize,
    /// The batches the eliminated blocks are reduced in, one after another:
    /// 0 or 1 (the default) takes them all at once. W and the records of the
    /// pairs, the largest arrays of a large reduction, then exist for one
    /// batch at a time. The pairs' records are written again by every
    /// reduction, so a solve takes longer. The blocks of a batch are next to
    /// each other in a nested dissection order of S and the batches have
    /// about equal numbers of pairs; fewer batches are made where there are
    /// fewer blocks ([`GpuSchur::batches`]).
    pub batches: u32,
}

/// The most warps a kept block takes in a kernel whose lanes are its rows:
/// a block of 1024 threads.
pub(crate) const MAX_KEPT_WARPS: u32 = 32;

/// The warps (32 threads) a kept block takes in a kernel whose lanes are
/// its rows, from the items (observers, or tiles of S) the `blocks` kept
/// blocks have in all and their width rounded up (`kw_cap`, at most 32): a
/// power of two, 1 to `most`, that gives a group of lanes about 8 items. A
/// warp is `32 / kw_cap` groups of lanes, a lane a row of the block, and a
/// group takes an item at a time.
///
/// ```ignore
/// // 372 cameras of 9 parameters (two groups a warp), 147 tiles of S each
/// assert_eq!(kept_warps_for(54692, 372, 16, 8), 8);
/// ```
pub(crate) fn kept_warps_for(items: usize, blocks: usize, kw_cap: usize, most: u32) -> u32 {
    let groups = (PLANE as usize / kw_cap).max(1);
    let warps = items / (blocks.max(1) * 8 * groups);
    // the power of two at or under it
    (1u32 << warps.max(1).ilog2()).min(most)
}

impl GpuSchurParams {
    /// The [`tile_warps`](Self::tile_warps) used on the device `arch`: the
    /// value set, else 4 on a discrete GPU, 8 on an Apple GPU, 1 on another
    /// integrated GPU and the CPU device. [`GpuSchur::tile_warps`] gives the
    /// value a reduction took after the fit to the device's shared memory.
    ///
    /// On an Apple GPU one unit a block leaves a tile of thousands of pairs
    /// (a camera's own tile in a bundle adjustment) to 32 lanes, while 8 split
    /// it over a block.
    pub fn tile_warps_on(&self, arch: &crate::Arch) -> u32 {
        self.tile_warps.unwrap_or(match arch.vendor {
            crate::Vendor::Apple => 8,
            _ if arch.integrated => 1,
            _ => 4,
        })
    }

    /// The [`tile_order`](Self::tile_order) used on the device `arch`: the
    /// value set, else [`TileOrder::Columns`] on a discrete GPU and on an
    /// Apple GPU, [`TileOrder::Pairs`] on the others. Those, the other
    /// integrated GPUs and the CPU device, run one unit a block and take the
    /// tiles in storage order whatever this says.
    pub fn tile_order_on(&self, arch: &crate::Arch) -> TileOrder {
        self.tile_order.unwrap_or(match arch.vendor {
            crate::Vendor::Apple => TileOrder::Columns,
            _ if arch.integrated => TileOrder::Pairs,
            _ => TileOrder::Columns,
        })
    }

    /// The [`root_w`](Self::root_w) used on the device `arch`: the value
    /// set, else `true` where the tiles are summed `by_rows`
    /// ([`GpuSchur::row_lanes`]) and on an integrated AMD GPU.
    pub fn root_w_on(&self, arch: &crate::Arch, by_rows: bool) -> bool {
        self.root_w.unwrap_or(by_rows || (arch.vendor == crate::Vendor::Amd && arch.integrated))
    }
}

impl Default for GpuSchurParams {
    fn default() -> Self {
        GpuSchurParams { tile_warps: None, split_pairs: 128, part_pairs: 4096, min_part_pairs: 128, short_pairs: SHORT_PLACES, tile_order: None, tile_groups: None, f32_reduction: false, root_w: None, row_lanes: true, kept_warps: None, threads: 1, batches: 1 }
    }
}

// The refinement's state on the device: f64 words and u32 flags, read back
// with the step.
pub(crate) const ST_BNORM: usize = 0;
pub(crate) const ST_TOL: usize = 1;
pub(crate) const ST_RNORM: usize = 2;
/// A refinement step is due; the gate of the step's kernels.
pub(crate) const F_ACTIVE: usize = 0;
pub(crate) const F_STEPS: usize = 1;
/// The last step did not reduce the residual and is undone.
pub(crate) const F_REVERT: usize = 2;
/// An eliminated block's slot plus one when its diagonal is not definite.
pub(crate) const F_ELIM: usize = 3;
/// Nonzero when S's factorization met a pivot that is not positive.
pub(crate) const F_FACTOR: usize = 4;
pub(crate) const N_FLAGS: usize = 8;
/// Bytes from the state's start to the flags'.
pub(crate) const FLAGS_AT: usize = 64;
/// Bytes of a solve's status at [`GpuSchur::status_view`]: the
/// refinement's state and the flags, for [`GpuSchur::outcome`].
pub const STATUS_BYTES: usize = FLAGS_AT + 4 * N_FLAGS;

/// What the refinement of a solve took ([`GpuSchur::solve`]); all zero for
/// a solve without one.
#[derive(Clone, Copy, Debug, Default)]
pub struct RefineStats {
    /// Refinement steps run, a step undone for not reducing the residual
    /// among them.
    pub steps: usize,
    /// The norm of the residual `b - S x` of the reduced system at the end.
    pub rnorm: f64,
    /// The norm of the reduced right-hand side `b`.
    pub bnorm: f64,
    /// Whether `rnorm` stayed above the tolerance; a norm that is not a
    /// number does.
    pub short: bool,
}

/// What a plan reads of a reduction: the eliminated blocks and their
/// observers (in [`SchurSymbolic`]'s layout), the kept blocks, S's
/// structure, the kept-kept tiles copied from H, the pair count.
struct Elimination<'a> {
    elim_diag: &'a [SparseIndex],
    elim_w: &'a [SparseIndex],
    elim_obs_ptr: &'a [SparseIndex],
    obs_w: &'a [SparseIndex],
    obs_ca_off: &'a [SparseIndex],
    obs_trans: &'a [bool],
    obs_kept: &'a [SparseIndex],
    /// The words of an observer's record ([`so_rec`]).
    so_rec: usize,
    kept: std::borrow::Cow<'a, [SparseIndex]>,
    s: &'a SymbolicSparseBlockColMat<SparseIndex>,
    /// The tiles of H that tiles of S start from, and those tiles of S;
    /// none in a batch, where S holds them before the first.
    copies: Option<(&'a [SparseIndex], &'a [SparseIndex])>,
    pairs: usize,
    /// Per tile of S, its pairs ([`SchurSymbolic::tile_pairs`]).
    tile_pairs: std::borrow::Cow<'a, [u32]>,
}

/// Observers a thread of a reduction's plan takes at least.
const PLAN_MIN_OBSERVERS: usize = 1 << 11;

/// Kernels index words with u32. A host allocation must also fit in isize bytes.
fn check_words(table: &str, pairs: usize, words: u128) -> Result<(), GpuError> {
    let limit = (u32::MAX as usize).min(isize::MAX as usize / 4);
    if words > limit as u128 {
        return Err(GpuError::Limit(format!(
            "Schur reduction with {pairs} pairs needs at least {words} words ({} bytes) for {table}, limit {limit} words",
            4 * words
        )));
    }
    Ok(())
}

/// [`GpuError::Limit`] when `array` has more values than the kernels' u32
/// offsets address.
fn check_values(array: &str, values: u64) -> Result<(), GpuError> {
    let limit = u32::MAX;
    if values > limit as u64 {
        return Err(GpuError::Limit(format!("Schur reduction with {values} values in {array}, limit {limit} values")));
    }
    Ok(())
}

/// Byte offsets in the expanded records, after the pairs' words.
struct Records {
    kobs_at: usize,
    kt_at: usize,
    cur_at: usize,
    bytes: usize,
}

impl Records {
    /// The offsets for `np` pairs of `pair_words` words in all. Counted in
    /// words before narrowing any offset: a pair count that fits in usize
    /// can still overflow when converted to words or bytes.
    fn new(np: usize, pair_words: u128, no: usize, nkt: usize, nt: usize) -> Result<Self, GpuError> {
        let kobs = pair_words;
        let kt = kobs + KO_REC as u128 * no as u128;
        let cur = kt + KT_REC as u128 * nkt as u128;
        let words = cur + nt as u128;
        check_words("expanded records", np, words)?;
        Ok(Self {
            kobs_at: 4 * kobs as usize,
            kt_at: 4 * kt as usize,
            cur_at: 4 * cur as usize,
            bytes: 4 * (words as usize).max(1),
        })
    }
}

impl Elimination<'_> {
    fn counts(&self) -> PlanCounts {
        let (ne, no, nk, nt) = (self.elim_diag.len(), self.obs_w.len(), self.kept.len(), self.s.nblocks());
        PlanCounts { ne, no, so_rec: self.so_rec, nk, nt, copies: self.copies.is_some(), np: self.pairs }
    }
}

/// What the words of a [`SchurPlan`] are laid out for: the eliminated
/// blocks, the observers and the words of a record of theirs ([`so_rec`]),
/// the kept blocks, the tiles of S and whether they start from H's
/// ([`ST_COPY_OFF`]), the pairs.
#[derive(Default)]
struct PlanCounts {
    ne: usize,
    no: usize,
    so_rec: usize,
    nk: usize,
    nt: usize,
    copies: bool,
    np: usize,
}

impl PlanCounts {
    /// The plan's words with its header filled in, the arrays zeros.
    /// Checks the counts before anything is allocated.
    fn words(&self) -> Result<Vec<u32>, GpuError> {
        let &PlanCounts { ne, no, so_rec, nk, nt, copies, np } = self;
        // At least one kept entry per tile, even before mixed sizes and
        // off-diagonal entries are known. Two words per pair, also where
        // the records take one (PAIR_SHORT): this bounds both m * (m + 1)
        // in PlanRange and every pair prefix by u32.
        Records::new(np, PX_OFFS as u128 * np as u128, no, nt, nt)?;
        // The plan's words: the header, then the eliminated blocks' and the
        // observers' records, the tiles' arrays, the kept blocks' tables,
        // the eliminated blocks' pair pointers, the kept blocks' pair sizes
        // and places in W. Laid out once here, every region written in
        // place.
        let (ne, no, nk, nt) = (ne as u128, no as u128, nk as u128, nt as u128);
        let packed = [
            (SE, SE_REC as u128 * (ne + 1)),
            (SO, so_rec as u128 * no),
            (ST_VAL_OFF, nt),
            (ST_A, nt),
            (ST_B, nt),
            (ST_COPY_OFF, if copies { nt } else { 0 }),
            (ST_PAIR_PTR, nt + 1),
            (SK_OBS_PTR, nk + 1),
            (SK_S_OFF, nk),
            (SK_ORIG_OFF, nk),
            (SK_W, nk),
            (SK_T_PTR, nk + 1),
            (SE_PAIR_PTR, ne + 1),
            (SK_PAIR_DIMS, nk),
            (SK_W_OFF, nk),
            (SO_ELIM, no.div_ceil(OBS_STEP as u128)),
        ];
        let words = SHEADER as u128 + packed.iter().map(|p| p.1).sum::<u128>();
        // SB_ITEMS starts on the next 256-byte boundary.
        check_words("plan", np, words.next_multiple_of(64))?;
        let mut buf = vec![0; words as usize];
        let mut at = SHEADER as u32;
        for (slot, len) in packed {
            buf[slot] = at;
            at += len as u32;
        }
        Ok(buf)
    }
}

/// A range of eliminated blocks of a reduction's plan: its sums, and the
/// offsets it starts at (the earlier ranges' sums). W's offsets are not
/// among them: W is laid out by kept block ([`SK_W_OFF`]).
#[derive(Default)]
struct PlanRange {
    slots: core::ops::Range<usize>,
    sum_dfac: u64,
    sum_z: u64,
    sum_w: u64,
    sum_pairs: u32,
    ew_max: usize,
    kw_max: usize,
    dfac: u32,
    z: u32,
    pairs: u32,
}

/// A range's slices of the plan's words: the eliminated blocks' and the
/// observers' records, the blocks of the range's observers at multiples of
/// [`OBS_STEP`], and per eliminated block its block of H and its pairs' end.
struct PlanSlices<'a> {
    se: &'a mut [u32],
    so: &'a mut [u32],
    so_elim: &'a mut [u32],
    elim_blk: &'a mut [u32],
    e_pair_ptr: &'a mut [u32],
}

impl PlanRange {
    /// The range's sums: the factors' and the solves' lengths, W's
    /// length, the pairs, the widest eliminated and kept blocks.
    fn sum(&mut self, sym: &Elimination) {
        let p = sym.elim_obs_ptr;
        (self.ew_max, self.kw_max) = (1, 1);
        for slot in self.slots.clone() {
            let we = sym.elim_w[slot] as u64;
            self.ew_max = self.ew_max.max(we as usize);
            self.sum_dfac += we * we;
            self.sum_z += we;
            for o in p[slot] as usize..p[slot + 1] as usize {
                let wo = sym.obs_w[o];
                self.sum_w += wo as u64 * we;
                self.kw_max = self.kw_max.max(wo as usize);
            }
            let m = p[slot + 1] - p[slot];
            self.sum_pairs += m * (m + 1) / 2;
        }
    }

    /// The range's records from its first offsets; the observers' places and
    /// offsets in W are left to the pass over the kept blocks.
    fn fill(&self, sym: &Elimination, hsym: &SymbolicSparseBlockColMat<SparseIndex>, sl: &mut PlanSlices<'_>) {
        let (p, hpart) = (sym.elim_obs_ptr, hsym.col_part());
        let (mut dfac, mut z, mut pairs) = (self.dfac, self.z, self.pairs);
        let (s0, o0) = (self.slots.start, p[self.slots.start] as usize);
        for slot in self.slots.clone() {
            let ls = slot - s0;
            let r = &mut sl.se[SE_REC * ls..][..SE_REC];
            let dblk = sym.elim_diag[slot] as usize;
            let e = hsym.blk_row(dblk);
            let we = sym.elim_w[slot];
            (r[SE_DIAG_OFF], r[SE_W], r[SE_ORIG_OFF], r[SE_OBS_PTR], r[SE_DFAC_OFF], r[SE_Z_OFF]) = (hsym.val_range(dblk).start as u32, we, hpart[e], p[slot], dfac, z);
            sl.elim_blk[ls] = e as u32;
            dfac += we * we;
            z += we;
            for o in p[slot] as usize..p[slot + 1] as usize {
                let r = &mut sl.so[sym.so_rec * (o - o0)..][..sym.so_rec];
                (r[SO_KEPT], r[SO_CA_OFF]) = (sym.obs_kept[o] | (sym.obs_trans[o] as u32) << 31, sym.obs_ca_off[o]);
                if o % OBS_STEP == 0 {
                    sl.so_elim[o / OBS_STEP - o0.div_ceil(OBS_STEP)] = slot as u32;
                }
            }
            let m = p[slot + 1] - p[slot];
            pairs += m * (m + 1) / 2;
            sl.e_pair_ptr[ls] = pairs;
        }
    }
}

/// Where the status starts in a solve's output, after the step's `n`
/// values of `bytes` bytes.
pub(crate) fn status_at(n: usize, bytes: usize) -> usize {
    (n * bytes).div_ceil(256) * 256
}

/// The outcome of a solve with refinement `refine` from its status bytes,
/// `elim_blk` giving the block of each eliminated slot.
pub(crate) fn decode_status(status: &[u8], elim_blk: &[u32], refine: Option<(usize, f64)>) -> Result<RefineStats, GpuSchurError> {
    let word = |at: usize| bytemuck::pod_read_unaligned::<u32>(&status[at..at + 4]);
    let real = |at: usize| bytemuck::pod_read_unaligned::<f64>(&status[at..at + 8]);
    let flag = |f: usize| word(FLAGS_AT + 4 * f);
    let elim = flag(F_ELIM);
    if elim != 0 {
        return Err(GpuSchurError::Eliminated { block: elim_blk[elim as usize - 1] as usize });
    }
    if flag(F_FACTOR) != 0 {
        return Err(GpuSchurError::Reduced);
    }
    let mut stats = RefineStats::default();
    if refine.is_some_and(|r| r.0 > 0) {
        let st = |i: usize| real(8 * i);
        // a norm that is not a number is short of any tolerance
        stats = RefineStats { steps: flag(F_STEPS) as usize, rnorm: st(ST_RNORM), bnorm: st(ST_BNORM), short: !(st(ST_RNORM) <= st(ST_TOL)) };
    }
    Ok(stats)
}

const WIDTHS: [usize; 5] = [4, 8, 16, 32, 64];

fn round_cap(w: usize) -> usize {
    WIDTHS.into_iter().find(|&c| c >= w).unwrap_or_else(|| panic!("a block of {w} columns is wider than the reduction's kernels take (64)"))
}

/// The host side of a reduction: the plan words the kernels read (the
/// header's offsets relative to word 0) and the sizes of the reduction's
/// arrays.
pub(crate) struct SchurPlan {
    pub words: Vec<u32>,
    pub ne: u32,
    pub no: u32,
    pub nt: u32,
    pub nk: u32,
    /// The Hessian's scalar dimension, and the reduced system's.
    pub n: usize,
    pub nks: usize,
    /// Values of S, of the eliminated blocks' Cholesky factors, of z and of
    /// W.
    pub s_len: usize,
    pub dfac_len: usize,
    pub z_len: usize,
    pub w_len: usize,
    /// The widest eliminated block, and it and the widest kept block
    /// rounded up as the kernels take them.
    pub ew_max: usize,
    pub ew_cap: usize,
    pub kw_cap: usize,
    /// The widest kept block: a tile of S has at most kw_max^2 entries.
    pub kw_max: usize,
    /// Per eliminated slot, its block id (for the error).
    pub elim_blk: Vec<u32>,
    /// The pairs.
    pub np: usize,
    /// The words of an observer's record ([`so_rec`]).
    pub so_rec: usize,
}

/// Before an observer: no sizes seen yet ([`meet`]).
const UNSEEN: u32 = NONE - 1;

/// The sizes word two runs of observers share, `a` and `b` each such a
/// word, UNSEEN or NONE: NONE when they differ.
fn meet(a: u32, b: u32) -> u32 {
    if a == UNSEEN || a == b {
        b
    } else if b == UNSEEN {
        a
    } else {
        NONE
    }
}

impl SchurPlan {
    /// The plan of `sym`, the reduction of a matrix with the block structure `hsym`.
    /// Built on up to `threads` threads of the worker pool
    /// ([`arael_faer::pool`]), each taking at least `min_obs` observers;
    /// the plan does not depend on either.
    pub fn reduction(sym: &SchurSymbolic<SparseIndex>, hsym: &SymbolicSparseBlockColMat<SparseIndex>, threads: usize, min_obs: usize) -> Result<Self, GpuError> {
        let elim = Elimination {
            elim_diag: sym.elim_diag(),
            elim_w: sym.elim_w(),
            elim_obs_ptr: sym.elim_obs_ptr(),
            obs_w: sym.obs_w(),
            obs_ca_off: sym.obs_ca_off(),
            obs_trans: sym.obs_trans(),
            obs_kept: sym.obs_kept(),
            so_rec: so_rec(sym.elim_w()),
            kept: std::borrow::Cow::Borrowed(&sym.kept),
            s: &sym.s,
            copies: Some(sym.copy_tiles()),
            pairs: sym.pair_count(),
            tile_pairs: std::borrow::Cow::Borrowed(sym.tile_pairs()),
        };
        Self::build(elim.counts().words()?, &elim, hsym, threads, min_obs)
    }

    /// The plan with nothing eliminated: S is H.
    pub fn whole(hsym: &SymbolicSparseBlockColMat<SparseIndex>) -> Result<Self, GpuError> {
        let blocks: Vec<SparseIndex> = (0..hsym.nblk_cols() as SparseIndex).collect();
        let tiles: Vec<SparseIndex> = (0..hsym.nblocks() as SparseIndex).collect();
        Self::without_elimination(hsym, hsym, &blocks, (&tiles, &tiles))
    }

    /// The plan of `sym`'s kept blocks and tiles of S alone, for a reduction
    /// whose eliminated blocks are in plans of their own ([`Plans`]).
    fn kept(sym: &SchurSymbolic<SparseIndex>, hsym: &SymbolicSparseBlockColMat<SparseIndex>) -> Result<Self, GpuError> {
        Self::without_elimination(hsym, &sym.s, &sym.kept, sym.copy_tiles())
    }

    /// The plan of a reduced system of structure `s` over the blocks `kept`
    /// of H without eliminated blocks: the tiles `copies.0` of H are the
    /// tiles `copies.1` of S.
    fn without_elimination(hsym: &SymbolicSparseBlockColMat<SparseIndex>, s: &SymbolicSparseBlockColMat<SparseIndex>, kept: &[SparseIndex], copies: (&[SparseIndex], &[SparseIndex])) -> Result<Self, GpuError> {
        let words = PlanCounts { nk: kept.len(), nt: s.nblocks(), copies: true, ..Default::default() }.words()?;
        Self::build(
            words,
            &Elimination {
                elim_diag: &[],
                elim_w: &[],
                elim_obs_ptr: &[0],
                obs_w: &[],
                obs_ca_off: &[],
                obs_trans: &[],
                obs_kept: &[],
                so_rec: SO_W_OFF,
                kept: std::borrow::Cow::Borrowed(kept),
                s,
                copies: Some(copies),
                pairs: 0,
                tile_pairs: std::borrow::Cow::Owned(vec![0; s.nblocks()]),
            },
            hsym,
            1,
            PLAN_MIN_OBSERVERS,
        )
    }

    fn build(mut buf: Vec<u32>, sym: &Elimination, hsym: &SymbolicSparseBlockColMat<SparseIndex>, threads: usize, min_obs: usize) -> Result<Self, GpuError> {
        let ne = sym.elim_diag.len();
        let no = sym.obs_w.len();
        let nk = sym.kept.len();
        let n = hsym.ncols();
        let nks = sym.s.nrows();
        let hpart = hsym.col_part();
        let ssym = sym.s;
        let spart = ssym.col_part();
        let nt = ssym.nblocks();
        let np = sym.pairs;
        let e_obs_ptr = sym.elim_obs_ptr;
        let rest = &mut buf[SHEADER..];
        let (se, rest) = rest.split_at_mut(SE_REC * (ne + 1));
        let (so, rest) = rest.split_at_mut(sym.so_rec * no);
        let (t_val, rest) = rest.split_at_mut(nt);
        let (t_a, rest) = rest.split_at_mut(nt);
        let (t_b, rest) = rest.split_at_mut(nt);
        let (t_copy, rest) = rest.split_at_mut(if sym.copies.is_some() { nt } else { 0 });
        let (t_pair_ptr, rest) = rest.split_at_mut(nt + 1);
        let (k_obs_ptr, rest) = rest.split_at_mut(nk + 1);
        let (k_s_off, rest) = rest.split_at_mut(nk);
        let (k_orig, rest) = rest.split_at_mut(nk);
        let (k_w, rest) = rest.split_at_mut(nk);
        let (k_t_ptr, rest) = rest.split_at_mut(nk + 1);
        let (e_pair_ptr, rest) = rest.split_at_mut(ne + 1);
        let (k_dims, rest) = rest.split_at_mut(nk);
        let (k_w_off, so_elim) = rest.split_at_mut(nk);

        // The eliminated blocks by ranges of about equal observers, on up
        // to `threads` threads: first each range's sums, from which every
        // range's first offsets follow, then each range's records.
        let parts = threads.min(no / min_obs.max(1)).clamp(1, ne.max(1));
        let mut cuts = vec![0usize];
        for t in 1..parts {
            let at = e_obs_ptr.partition_point(|&o| (o as usize) < no * t / parts).min(ne);
            cuts.push(at.max(cuts[t - 1]));
        }
        cuts.push(ne);
        let mut ranges: Vec<PlanRange> = (0..parts).map(|t| PlanRange { slots: cuts[t]..cuts[t + 1], ..Default::default() }).collect();
        let sum = |_: usize, r: &mut PlanRange| r.sum(sym);
        let over = |ranges: &mut Vec<PlanRange>, f: &(dyn Fn(usize, &mut PlanRange) + Sync)| {
            if let [one] = &mut ranges[..] {
                f(0, one);
            } else {
                arael_faer::pool::run_over(ranges, f);
            }
        };
        over(&mut ranges, &sum);
        // before any offset into these arrays is narrowed to u32
        let total = |f: fn(&PlanRange) -> u64| ranges.iter().map(f).sum::<u64>();
        let (dfac_len, z_len, w_len) = (total(|r| r.sum_dfac), total(|r| r.sum_z), total(|r| r.sum_w));
        for (array, values) in [("H", hsym.val_count() as u64), ("S", ssym.val_count() as u64), ("W", w_len), ("the eliminated blocks' factors", dfac_len)] {
            check_values(array, values)?;
        }
        let (mut dfac, mut z, mut pairs) = (0u32, 0u32, 0u32);
        let (mut ew_max, mut kw_max) = (1usize, 1usize);
        for r in ranges.iter_mut() {
            (r.dfac, r.z, r.pairs) = (dfac, z, pairs);
            dfac += r.sum_dfac as u32;
            z += r.sum_z as u32;
            pairs += r.sum_pairs;
            ew_max = ew_max.max(r.ew_max);
            kw_max = kw_max.max(r.kw_max);
        }
        let mut elim_blk = vec![0u32; ne];
        // where the ranges' observers' records start
        let so_cuts: Vec<usize> = cuts.iter().map(|&c| sym.so_rec * e_obs_ptr[c] as usize).collect();
        {
            // each range's slices of the records, the observers' blocks,
            // the eliminated blocks and their pair pointers
            let mut se = arael_faer::cut_slices(&mut se[..SE_REC * ne], &cuts.iter().map(|&c| SE_REC * c).collect::<Vec<_>>()).into_iter();
            let mut so = arael_faer::cut_slices(so, &so_cuts).into_iter();
            let mut oe = arael_faer::cut_slices(so_elim, &cuts.iter().map(|&c| (e_obs_ptr[c] as usize).div_ceil(OBS_STEP)).collect::<Vec<_>>()).into_iter();
            let mut eb = arael_faer::cut_slices(&mut elim_blk, &cuts).into_iter();
            let mut ep = arael_faer::cut_slices(&mut e_pair_ptr[1..], &cuts).into_iter();
            let mut fills: Vec<(&PlanRange, PlanSlices<'_>)> = ranges
                .iter()
                .map(|r| (r, PlanSlices { se: se.next().unwrap(), so: so.next().unwrap(), so_elim: oe.next().unwrap(), elim_blk: eb.next().unwrap(), e_pair_ptr: ep.next().unwrap() }))
                .collect();
            let fill = |_: usize, (r, sl): &mut (&PlanRange, PlanSlices<'_>)| r.fill(sym, hsym, sl);
            if let [one] = &mut fills[..] {
                fill(0, one);
            } else {
                arael_faer::pool::run_over(&mut fills, fill);
            }
        }
        // the end of the last eliminated block's observers
        se[SE_REC * ne + SE_OBS_PTR] = e_obs_ptr[ne];

        // the tiles of S, in storage order, with their kept-kept source
        t_copy.fill(NONE);
        for (&src, &dst) in sym.copies.iter().flat_map(|(src, dst)| src.iter().zip(dst.iter())) {
            t_copy[dst as usize] = hsym.val_range(src as usize).start as u32;
        }
        // a tile's blocks' offsets in the reduced vector are the kept blocks' (SK_S_OFF of ST_A and ST_B)
        for bcol in 0..ssym.nblk_cols() {
            for t in ssym.col_range(bcol) {
                let (wr, wc) = ssym.block_dims(t);
                kw_max = kw_max.max(wr).max(wc);
                (t_val[t], t_a[t], t_b[t]) = (ssym.val_range(t).start as u32, ssym.blk_row(t) as u32, bcol as u32);
            }
        }
        // the observers' places among their kept blocks' and their offsets in
        // W, which follows the places, by the ranges: each counts its
        // observers and their values of W per kept block, then places them
        // after the earlier ranges' of the block
        let kept_of_obs = sym.obs_kept;
        // per kept block: observers, values of W and the sizes its
        // observers share ([`meet`]), then the next observer's place and
        // offset in W
        let mut kat: Vec<Vec<[u32; 3]>> = vec![Vec::new(); parts];
        let count = |t: usize, at: &mut Vec<[u32; 3]>| {
            at.resize(nk, [0, 0, UNSEEN]);
            for slot in cuts[t]..cuts[t + 1] {
                let we = sym.elim_w[slot];
                for o in e_obs_ptr[slot] as usize..e_obs_ptr[slot + 1] as usize {
                    let a = &mut at[kept_of_obs[o] as usize];
                    a[0] += 1;
                    a[1] += sym.obs_w[o] * we;
                    a[2] = meet(a[2], so_dims(sym.obs_w[o], we, sym.obs_trans[o]));
                }
            }
        };
        if let [one] = &mut kat[..] {
            count(0, one);
        } else {
            arael_faer::pool::run_over(&mut kat, count);
        }
        let mut w_at = 0u32;
        for k in 0..nk {
            let (mut m, mut dims) = (0u32, UNSEEN);
            k_w_off[k] = w_at;
            for at in kat.iter_mut() {
                let [c, w, d] = at[k];
                at[k] = [m, w_at, 0];
                m += c;
                w_at += w;
                dims = meet(dims, d);
            }
            k_obs_ptr[k + 1] = k_obs_ptr[k] + m;
            // the sizes the observers share, UNSEEN or NONE: made the
            // block's word below, with its width
            k_dims[k] = dims;
        }
        assert_eq!(w_at as u64, w_len, "the kept blocks' observers are the eliminated blocks'");
        {
            let so = arael_faer::cut_slices(so, &so_cuts);
            let mut places: Vec<(Vec<[u32; 3]>, &mut [u32])> = kat.into_iter().zip(so).collect();
            let place = |t: usize, (at, so): &mut (Vec<[u32; 3]>, &mut [u32])| {
                let o0 = e_obs_ptr[cuts[t]] as usize;
                for slot in cuts[t]..cuts[t + 1] {
                    let we = sym.elim_w[slot];
                    for o in e_obs_ptr[slot] as usize..e_obs_ptr[slot + 1] as usize {
                        let a = &mut at[kept_of_obs[o] as usize];
                        let r = &mut so[sym.so_rec * (o - o0)..][..sym.so_rec];
                        r[SO_PLACE] = a[0];
                        if let Some(w_off) = r.get_mut(SO_W_OFF) {
                            *w_off = a[1];
                        }
                        a[0] += 1;
                        a[1] += sym.obs_w[o] * we;
                    }
                }
            };
            if let [one] = &mut places[..] {
                place(0, one);
            } else {
                arael_faer::pool::run_over(&mut places, place);
            }
        }
        for k in 0..nk {
            (k_s_off[k], k_orig[k], k_w[k], k_t_ptr[k]) = (spart[k], hpart[sym.kept[k] as usize], spart[k + 1] - spart[k], ssym.col_range(k).start as u32);
            k_dims[k] = match k_dims[k] {
                UNSEEN => k_w[k],
                NONE => k_w[k] | PAIR_MIXED,
                d => {
                    assert_eq!(d & 0xff, k_w[k], "kept block {k}: its observers' width is the block's");
                    d
                }
            };
        }
        k_t_ptr[nk] = nt as u32;
        // each tile's first pair, from the symbolic's count of each tile's
        // pairs (every (oa, ob) of one eliminated block with kept(oa) <=
        // kept(ob)); the device writes the pairs (`k_schur_pairs`)
        assert_eq!(sym.tile_pairs.len(), nt, "a pair count per tile of S");
        for t in 0..nt {
            t_pair_ptr[t + 1] = t_pair_ptr[t] + sym.tile_pairs[t];
        }
        assert_eq!(t_pair_ptr[nt] as usize, np, "the reduction counted its pairs");
        let ew_cap = round_cap(ew_max);
        let kw_cap = round_cap(kw_max);
        Ok(SchurPlan {
            words: buf,
            ne: ne as u32,
            no: no as u32,
            nt: nt as u32,
            nk: nk as u32,
            n,
            nks,
            s_len: ssym.val_count(),
            dfac_len: dfac_len as usize,
            z_len: z_len as usize,
            w_len: w_len as usize,
            ew_max,
            ew_cap,
            kw_cap,
            kw_max,
            elim_blk,
            np,
            so_rec: sym.so_rec,
        })
    }
}

/// The most observers 16 bits name.
const SHORT_PLACES: u32 = 1 << 16;

/// The words of a pair's record in a tile whose row block has the sizes
/// word `ca` and whose column block `cb` ([`SK_PAIR_DIMS`]), as the
/// kernels' `PAIR_WORDS`.
fn pair_words(ca: u32, cb: u32) -> usize {
    if ca & cb & PAIR_SHORT != 0 {
        1
    } else if cb & PAIR_MIXED != 0 {
        PX_OFFS + 1
    } else {
        PX_OFFS
    }
}

/// Turns the plan (`words`, `nt` tiles, `nk` kept blocks) from counts of
/// pairs to the places of their records, and returns the records' words:
/// [`PAIR_SHORT`] is set on the kept blocks of at most `short` observers,
/// all of one size (`short` 0: on none), and the tiles' pairs
/// ([`ST_PAIR_PTR`]) then start at a word of the records. Where the words
/// exceed u32 the plan is not usable. Once, after the last function that
/// counts a tile's pairs.
///
/// ```ignore
/// // tiles of 3 and 2 pairs, only the first between two short blocks:
/// // the tiles' pairs at 0, 3 and 5 become words 0, 3 and 7
/// assert_eq!(pair_places(&mut words, 2, 2, 65536), 7);
/// ```
fn pair_places(words: &mut [u32], nt: usize, nk: usize, short: u32) -> u64 {
    let [ptr, rows, cols, dims, obs] = [ST_PAIR_PTR, ST_A, ST_B, SK_PAIR_DIMS, SK_OBS_PTR].map(|slot| words[slot] as usize);
    for k in 0..nk {
        let observers = words[obs + k + 1] - words[obs + k];
        if (1..=short.min(SHORT_PLACES)).contains(&observers) && words[dims + k] & PAIR_MIXED == 0 {
            words[dims + k] |= PAIR_SHORT;
        }
    }
    let (mut first, mut at) = (words[ptr], 0u64);
    for t in 0..nt {
        let end = words[ptr + t + 1];
        let size = |blocks: usize| words[dims + words[blocks + t] as usize];
        at += (end - first) as u64 * pair_words(size(rows), size(cols)) as u64;
        words[ptr + t + 1] = at as u32;
        first = end;
    }
    at
}

/// What the kernels over a reduction's plan share: the plan's header, the
/// reduction's scalar, the records' sizes words. Compiled before
/// [`SOURCE`], and before the conjugate gradients' kernels.
pub(crate) const SHARED: &str = include_str!("../kernels/schur.h");
/// The kernels, compiled per block-width class.
const SOURCE: &str = include_str!("../kernels/schur.cpp");

/// Threads per block of the kernels over entries and blocks.
pub(crate) const THREADS: u32 = 256;
/// Threads per block of the kernels over the tiles of S and the kept blocks.
pub(crate) const PLANE: u32 = 32;

/// The next reduction's identity ([`GpuSchur::id`]).
static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// Why a [`GpuSchur`] solve failed.
#[derive(Clone, Debug)]
pub enum GpuSchurError {
    /// The diagonal tile of the eliminated block `block` is not positive
    /// definite; the caller raises the damping.
    Eliminated { block: usize },
    /// The reduced system is not positive definite; the caller raises the
    /// damping.
    Reduced,
    /// A device operation failed.
    Device(GpuError),
}

impl From<GpuError> for GpuSchurError {
    fn from(e: GpuError) -> Self {
        GpuSchurError::Device(e)
    }
}

impl core::fmt::Display for GpuSchurError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            GpuSchurError::Eliminated { block } => write!(f, "the diagonal tile of eliminated block {block} is not positive definite"),
            GpuSchurError::Reduced => write!(f, "the reduced system is not positive definite"),
            GpuSchurError::Device(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for GpuSchurError {}

/// What a captured attempt depends on beyond the reduction's own blocks:
/// the factor whose kernels it recorded and the refinement's launches and
/// tolerance.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct GraphKey {
    factor: u64,
    max_steps: usize,
    tol_bits: u64,
}

struct Kernels<K> {
    zero_u32: K,
    elim: K,
    w: K,
    tiles: K,
    rhs: K,
    scatter_kept: K,
    backsub: K,
    symv_sub: K,
    copy: K,
    refine_start: K,
    refine_apply: K,
    refine_judge: K,
    refine_revert: K,
    pairs: K,
    kobs: K,
    kt: K,
    tile_parts: K,
    tile_finish: K,
    base: K,
    gather_kept: K,
}

/// W is live from k_schur_w through k_schur_tiles. A device assembly
/// can lend its records for those launches.
#[derive(Clone, Copy)]
enum WStorage {
    Work { at: usize },
    External { bytes: usize },
}

/// Launches what forms H's coupling tiles of a batch, by its number, and
/// returns where they are ([`GpuSchur::with_formed_couplings`]).
#[doc(hidden)]
pub type FormCouplings<'a, B> = &'a dyn Fn(usize) -> Result<(&'a B, usize), GpuError>;

/// Eliminated blocks that are reduced together: their plan and records on
/// the device and the sizes of their launches. All of them, or one of
/// [`GpuSchurParams::batches`].
struct Batch {
    /// The plan's byte offset in the block of plans, and its header as the
    /// kernels take it (its offsets count from the plan's start).
    plan: usize,
    header: [u32; SHEADER],
    /// The eliminated blocks of the batches before.
    first: u32,
    ne: u32,
    no: u32,
    nk: u32,
    nt: u32,
    np: u32,
    /// Byte offsets in the expanded records: the pairs' (one to three words
    /// each, [`pair_words`]), for `k_schur_tiles`; the kept blocks'
    /// observers' ([`KO_REC`] words each), for `k_schur_rhs`; the tiles'
    /// pair counters.
    pairs_at: usize,
    kobs_at: usize,
    cur_at: usize,
    /// The blocks of `k_schur_tiles`.
    tile_blocks: u32,
    /// The parts of the tiles cut and those tiles, with their tables' byte
    /// offsets in the block of plans ([`PT_REC`] and [`PC_REC`] words a
    /// record).
    parts: u32,
    cut_tiles: u32,
    parts_at: usize,
    cut_at: usize,
}

/// How the tiles of S are cut over the device: [`GpuSchurParams`] fitted to
/// it.
#[derive(Clone, Copy)]
struct TileCut {
    /// [`GpuSchurParams::tile_warps`] and the blocks the device runs at once.
    units: u32,
    at_once: u32,
    split_pairs: u32,
    /// [`GpuSchurParams::min_part_pairs`] and [`GpuSchurParams::part_pairs`].
    part_pairs: (u32, u32),
    /// [`GpuSchurParams::short_pairs`], 0 without [`GpuSchurParams::root_w`].
    short_pairs: u32,
    order: TileOrder,
}

/// A plan as the device holds it: its words, then tables of their own, each
/// from a 256-byte boundary, in a tail written apart from the words
/// (appending to those would reallocate them).
struct PlacedPlan {
    words: Vec<u32>,
    tail: Vec<u32>,
    /// The batch of its eliminated blocks, offsets counted from the plan's
    /// start and the records', and what its tiles' cut takes: the most pairs
    /// a part, the parts' sums.
    batch: Batch,
    part_size: u32,
    part_values: usize,
    /// The words of the pairs' records.
    pair_words: u64,
    /// Word offset and length of the tables, for the description.
    tables: Vec<(&'static str, usize, usize)>,
}

impl PlacedPlan {
    /// `p` with the tables of the forming of its tiles.
    fn new(p: &mut SchurPlan, cut: &TileCut) -> Result<Self, GpuError> {
        let mut words = std::mem::take(&mut p.words);
        let (nt, nk) = (p.nt as usize, p.nk as usize);
        let part_size = part_size(&words, nt, cut.units, cut.split_pairs, cut.at_once, cut.part_pairs.0, cut.part_pairs.1);
        let parts = tile_parts(&words, nt, part_size)?;
        let blocks = tile_blocks(&words, nt, nk, cut.units as usize, cut.split_pairs, part_size, cut.order, cut.at_once);
        check_words("tile blocks", p.np, blocks.len() as u128)?;
        let pair_words = pair_places(&mut words, nt, nk, cut.short_pairs);
        let batch = Batch {
            plan: 0,
            header: [0; SHEADER],
            first: 0,
            ne: p.ne,
            no: p.no,
            nk: p.nk,
            nt: p.nt,
            np: p.np as u32,
            pairs_at: 0,
            kobs_at: 0,
            cur_at: 0,
            tile_blocks: (blocks.len() / (cut.units as usize + 1)) as u32,
            parts: (parts.parts.len() / PT_REC) as u32,
            cut_tiles: (parts.tiles.len() / PC_REC) as u32,
            parts_at: 0,
            cut_at: 0,
        };
        let mut placed = PlacedPlan { words, tail: Vec::new(), batch, part_size, part_values: parts.values, pair_words, tables: Vec::new() };
        placed.words[SB_ITEMS] = placed.put("tile_blocks", &blocks) as u32;
        placed.batch.parts_at = 4 * placed.put("tile_parts", &parts.parts);
        placed.batch.cut_at = 4 * placed.put("cut_tiles", &parts.tiles);
        placed.batch.header = placed.words[..SHEADER].try_into().expect("the plan's header");
        Ok(placed)
    }

    /// The plan `p` of the kept blocks alone, without tiles to form.
    fn kept_only(p: &mut SchurPlan) -> Self {
        let words = std::mem::take(&mut p.words);
        let header = words[..SHEADER].try_into().expect("the plan's header");
        let batch = Batch { plan: 0, header, first: 0, ne: 0, no: 0, nk: p.nk, nt: p.nt, np: 0, pairs_at: 0, kobs_at: 0, cur_at: 0, tile_blocks: 0, parts: 0, cut_tiles: 0, parts_at: 0, cut_at: 0 };
        PlacedPlan { words, tail: Vec::new(), batch, part_size: 0, part_values: 0, pair_words: 0, tables: Vec::new() }
    }

    /// Adds the table `v`; its word offset from the plan's start.
    fn put(&mut self, name: &'static str, v: &[u32]) -> usize {
        let at = self.len().next_multiple_of(64);
        self.tail.resize(at - self.words.len(), 0);
        self.tail.extend_from_slice(v);
        self.tables.push((name, at, v.len()));
        at
    }

    /// The words of the plan and its tables.
    fn len(&self) -> usize {
        self.words.len() + self.tail.len()
    }

    /// The sections of the plan from byte `at` of the block of plans, their
    /// names followed by `suffix`.
    fn sections(&self, at: usize, suffix: &str) -> Vec<Section> {
        let mut v = plan_sections(&self.words);
        v.extend(self.tables.iter().map(|&(name, word, len)| {
            let s = Section::u32s(name, 4 * word, len);
            match name {
                "tile_blocks" => s.doc("k_schur_tiles' blocks: per block its units' tiles (and split parts)"),
                "on" => s.doc("a word holding 1: the gate of kernels that always run"),
                "kt_ptr" => s.doc("per kept block: where its tiles of S start in kt"),
                "kt" => s.doc("the tiles of S touching each kept block (tile index * 2, +1 when the block is the tile's column)"),
                "tile_parts" => s.record(PT_REC).doc(
                    "k_schur_tile_parts' blocks: per part of a cut tile its tile, its first pair and its pairs' end among the tile's, the value offset of its sums in part_sums",
                ),
                "cut_tiles" => s.record(PC_REC).doc("k_schur_tile_finish's blocks: per cut tile the tile, the value offset of its first part's sums and its parts"),
                _ => s,
            }
        }));
        for s in &mut v {
            s.at += at;
            s.name += suffix;
        }
        v
    }
}

/// The launches that write the batch `b`'s records into `expanded`: its
/// pairs' and its kept blocks' observers'. Once where the eliminated blocks
/// are reduced at once, in each reduction where batches share the place.
fn write_records<D: Device>(dev: &D, k: &Kernels<D::Kernel>, ints: &D::Block, expanded: &D::Block, b: &Batch) -> Result<(), GpuError> {
    let (plan, hd) = (Arg::Block(ints, b.plan), Arg::Bytes(bytemuck::cast_slice(&b.header)));
    let at = |at: usize| Arg::Block(expanded, at);
    if b.np > 0 {
        dev.launch(&k.zero_u32, Launch::linear(b.nt, PLANE), &[at(b.cur_at), Arg::U32(b.nt)])?;
        dev.launch(&k.pairs, Launch::linear(b.np, THREADS), &[plan, hd, at(b.cur_at), at(b.pairs_at), Arg::U32(b.np), Arg::U32(b.ne)])?;
    }
    if b.no > 0 {
        dev.launch(&k.kobs, Launch::linear(b.no, THREADS), &[plan, hd, at(b.kobs_at), Arg::U32(b.no)])?;
    }
    Ok(())
}

/// Byte offsets of the work block's sections.
struct Sections {
    /// The Hessian's tile values and the gradient, in the route's values.
    h: usize,
    rhs: usize,
    dfac: usize,
    z: usize,
    w: WStorage,
    s: usize,
    /// The sums of the cut tiles' parts ([`PT_OUT`]).
    part_sums: usize,
    rhs_kept: usize,
    x_kept: usize,
    x_prev: usize,
    r: usize,
    /// What a solve reads back, in one copy: the full step (`n` values),
    /// then at `status_at` from here the refinement's state and the flags.
    out: usize,
    bytes: usize,
}

/// The reduced system of a [`GpuSchur`] on its device, for a solver of it
/// that is not a factor: where S, the right-hand side and the solution
/// are, and the kept blocks' records. Offsets are bytes into their block.
pub(crate) struct ReducedSystem<'a, D: Device> {
    /// The reduction's kernels' #defines: the plan's and the records'
    /// words, the block-width caps, the scalars.
    pub defines: &'a str,
    /// The plan's words, and its header as the kernels take it.
    pub plan: &'a D::Block,
    pub header: &'a [u32; SHEADER],
    /// In `plan`, per kept block: where its tile entries start.
    pub kt_ptr: usize,
    /// The expanded records, the kept blocks' tile entries ([`KT_REC`]
    /// words each) from `kt` on.
    pub expanded: &'a D::Block,
    pub kt: usize,
    /// The work block: S's tile values, the reduced right-hand side, the
    /// kept blocks' solution (what the back-substitution reads) and a
    /// residual vector, all in the reduction's scalar; the solve's flags
    /// ([`N_FLAGS`] words).
    pub work: &'a D::Block,
    pub s: usize,
    pub b: usize,
    pub x: usize,
    pub r: usize,
    pub flags: usize,
    /// Kept blocks, the reduced system's scalar dimension, the widest kept
    /// block's columns and them rounded up to the kernels' cap (`KW`), and
    /// the kept blocks' tile entries in all.
    pub nk: u32,
    pub nks: usize,
    pub kw_max: usize,
    pub kw_cap: usize,
    pub kt_entries: usize,
}

/// The Schur reduction of one sparsity structure on a [`Device`], and the
/// damped solves around it ([module docs](self)). Build it once per
/// structure, then call [`solve`](Self::solve) once per damped attempt:
/// from H's tile values and the gradient on the host to the step, with one
/// wait. Every device buffer is made in [`new`](Self::new).
///
/// The parts of a solve can also be queued one by one, without a wait, for
/// a caller whose H and gradient are already on the device (written at
/// [`h_target`](Self::h_target) and [`rhs_target`](Self::rhs_target)) or
/// that solves S another way: [`launch_reduce`](Self::launch_reduce), a
/// solve of S ([`launch_factored`](Self::launch_factored), or
/// [`GpuCg`](crate::GpuCg)), [`launch_backsub`](Self::launch_backsub).
/// The step is then at [`step_view`](Self::step_view) and the status at
/// [`status_view`](Self::status_view), to read together and hand to
/// [`outcome`](Self::outcome).
///
/// ```ignore
/// use arael_gpu::{GpuFactor, GpuPrecision, GpuSchur, GpuSchurError, Wide, schur::STATUS_BYTES};
///
/// let mut schur = GpuSchur::new(&dev, &schur_sym, h.symbolic(), Wide::F64)?;
/// let mut factor = GpuFactor::new(&dev, GpuPrecision::F32, &sn_of_s, &schur_sym.s, &Default::default(), Wide::F64)?;
/// let refine = Some((4, 1e-10));
/// match schur.solve(&mut factor, &hvals, &rhs, refine, &mut delta) {
///     Ok(stats) => {}                                                          // delta holds the step
///     Err(GpuSchurError::Eliminated { .. } | GpuSchurError::Reduced) => {}     // raise the damping
///     Err(GpuSchurError::Device(e)) => return Err(e.into()),
/// }
///
/// // the same by parts
/// schur.upload(&hvals, &rhs)?;
/// schur.launch_reduce()?;
/// schur.launch_factored(&factor, refine)?;
/// schur.launch_backsub()?;
/// let (mut step, mut status) = (vec![0u8; schur.values().bytes() * schur.dim()], [0u8; STATUS_BYTES]);
/// let ((sb, sa), (tb, ta)) = (schur.step_view(), schur.status_view());
/// dev.read_many(&mut [(sb, sa, &mut step[..]), (tb, ta, &mut status[..])])?;  // the one wait
/// let stats = schur.outcome(&status, refine)?;
/// ```
pub struct GpuSchur<D: Device> {
    /// The last attempt's launches as a graph, with what it was captured
    /// against; first, so it is dropped before the blocks it records.
    graph: Option<(GraphKey, D::Graph)>,
    graphs: bool,
    replayed: bool,
    dev: Arc<D>,
    /// [`id`](Self::id).
    id: u64,
    /// The kernels' #defines, for another unit over the same plan (the
    /// conjugate gradients').
    defines: String,
    /// The widest kept block's columns, and them rounded up to the
    /// kernels' cap (`KW`).
    kw_max: usize,
    kw_cap: usize,
    /// The kept blocks' tile entries: a tile of S once for its row block
    /// and, off the diagonal, once for its column block.
    kt_entries: usize,
    /// Threads a block of the reduced right-hand side's kernel and of the
    /// residual's.
    rhs_threads: u32,
    symv_threads: u32,
    values: Values,
    wide: Wide,
    /// [`GpuSchurParams::f32_reduction`].
    f32_reduction: bool,
    /// [`GpuSchurParams::root_w`], as set or the device's.
    root_w: bool,
    /// Whether tiles are summed by rows ([`GpuSchurParams::row_lanes`]).
    row_lanes: bool,
    k: Kernels<D::Kernel>,
    /// The plan of the kept blocks and all tiles of S (at 0, as the plan's
    /// header offsets require), with a word holding 1, at `on`: the gate of
    /// kernels that always run, and per kept block the tiles of S touching
    /// it, `kt_ptr` (byte offset) and their list, for the residual; then the
    /// batches' plans. The plan at 0 is also the one batch's where the
    /// eliminated blocks are reduced at once.
    ints: D::Block,
    /// The header of the plan at 0, as the kernels take it: a launch
    /// parameter.
    header: [u32; SHEADER],
    /// The expanded records: a batch's ([`Batch::pairs_at`]), and from byte
    /// `kt_at` on the kept blocks' tile entries' ([`KT_REC`] words each),
    /// for `k_symv_sub`. Several batches take one place, in turn.
    expanded: D::Block,
    kt_at: usize,
    on: usize,
    kt_ptr: usize,
    work: D::Block,
    sec: Sections,
    status_at: usize,
    /// The eliminated blocks in the order they are reduced; `batched` with
    /// [`GpuSchurParams::batches`], where each reduction writes a batch's
    /// records before it reads them.
    batches: Vec<Batch>,
    batched: bool,
    /// The caller forms H's couplings
    /// ([`with_formed_couplings`](Self::with_formed_couplings)).
    forming: bool,
    /// Tiles of S.
    nt: u32,
    /// Threads per unit of `k_schur_tiles`, its units per block, its lane
    /// groups per unit and its shared memory in bytes.
    lanes: u32,
    tile_warps: u32,
    tile_groups: u32,
    tile_shared: u32,
    tile_order: TileOrder,
    /// The most pairs a part of a cut tile takes ([`part_size`]), of any
    /// batch.
    part_size: u32,
    /// Threads per observer in `k_schur_w`.
    w_rows: u32,
    nk: u32,
    n: usize,
    nks: usize,
    nh: usize,
    s_len: usize,
    elim_blk: Vec<u32>,
    /// The stamps [`solve`](Self::solve) makes ([`stamp_solves`](Self::stamp_solves)).
    stamps: Option<(usize, usize)>,
    /// The inputs encoded in the route's values.
    conv: Vec<u8>,
    /// The step and the status as a solve reads them.
    host_out: Vec<u8>,
    step: Vec<f64>,
}

impl<D: Device> GpuSchur<D> {
    /// The reduction on `dev` of a matrix of block structure `hsym` (H's),
    /// as arael-faer's symbolic Schur analysis `sym` of it splits the
    /// blocks, for a solve of `values` (a [`Wide`] for an f64 model): the
    /// plan uploaded, the device memory allocated, the kernels compiled.
    ///
    /// # Errors
    ///
    /// [`GpuError::Unavailable`] for [`Wide::F64`] on a device without f64;
    /// [`GpuError::Limit`] when the reduction's records or values do not fit
    /// 32-bit offsets, or the forming of S needs more shared memory than the
    /// device has; a compile or driver error.
    ///
    /// # Panics
    ///
    /// When a block is wider than 64 columns.
    pub fn new(dev: &Arc<D>, sym: &SchurSymbolic<SparseIndex>, hsym: &SymbolicSparseBlockColMat<SparseIndex>, values: impl Into<Values>) -> Result<Self, GpuError> {
        Self::with_params(dev, sym, hsym, values, &GpuSchurParams::default())
    }

    /// [`new`](Self::new) with the settings `params`. A `tile_warps` or
    /// `tile_groups` set that does not fit the device's shared memory is
    /// [`GpuError::Limit`].
    ///
    /// ```ignore
    /// let params = GpuSchurParams { tile_groups: Some(1), ..Default::default() };
    /// let g = GpuSchur::with_params(&dev, &sym, h.symbolic(), Wide::F64, &params)?;
    /// ```
    ///
    /// # Panics
    ///
    /// As [`new`](Self::new), and for `params` out of range: `tile_warps`
    /// 0, `tile_groups` not 1, 2, 4 or 8, `kept_warps` not 1 to 32.
    pub fn with_params(dev: &Arc<D>, sym: &SchurSymbolic<SparseIndex>, hsym: &SymbolicSparseBlockColMat<SparseIndex>, values: impl Into<Values>, params: &GpuSchurParams) -> Result<Self, GpuError> {
        Self::build(dev, Plans::of(sym, hsym, params)?, hsym.val_count(), values.into(), params, false)
    }

    /// Like `with_params`, with W supplied at each reduction by the device
    /// assembly. Use `launch_reduce_with_w` for the reduction, including
    /// on retries. The ordinary constructors own their W storage.
    #[doc(hidden)]
    pub fn with_external_w(dev: &Arc<D>, sym: &SchurSymbolic<SparseIndex>, hsym: &SymbolicSparseBlockColMat<SparseIndex>, values: impl Into<Values>, params: &GpuSchurParams) -> Result<Self, GpuError> {
        Self::build(dev, Plans::of(sym, hsym, params)?, hsym.val_count(), values.into(), params, true)
    }

    /// Like `with_external_w`, in [`GpuSchurParams::batches`] batches, with
    /// H's coupling tiles formed by the caller for a batch at a time. The
    /// rest of H is at [`h_target`](Self::h_target), where the [`SplitH`]
    /// returned says. `launch_reduce_forming` and `launch_backsub_forming`
    /// take the place of the launches over a whole H.
    #[doc(hidden)]
    pub fn with_formed_couplings(
        dev: &Arc<D>, sym: &SchurSymbolic<SparseIndex>, hsym: &SymbolicSparseBlockColMat<SparseIndex>, values: impl Into<Values>, params: &GpuSchurParams,
    ) -> Result<(Self, SplitH), GpuError> {
        let mut plans = Plans::forming(sym, hsym, params)?;
        let split = plans.split.take().expect("the plans of formed couplings split H");
        let mut schur = Self::build(dev, plans, split.kept, values.into(), params, true)?;
        schur.forming = true;
        Ok((schur, split))
    }

    /// [`new`](Self::new) with nothing eliminated: S is H, and a solve is
    /// the whole system's. Errors and panics as [`new`](Self::new).
    pub fn whole(dev: &Arc<D>, hsym: &SymbolicSparseBlockColMat<SparseIndex>, values: impl Into<Values>) -> Result<Self, GpuError> {
        Self::whole_with_params(dev, hsym, values, &GpuSchurParams::default())
    }

    /// [`whole`](Self::whole) with the settings `params`, as
    /// [`with_params`](Self::with_params) takes them: with
    /// [`GpuSchurParams::f32_reduction`], S (H) and the solve's vectors in
    /// f32, as the host's f32 solve keeps them.
    ///
    /// ```ignore
    /// let params = GpuSchurParams { f32_reduction: true, ..Default::default() };
    /// let g = GpuSchur::whole_with_params(&dev, h.symbolic(), Values::f32(Wide::Df32), &params)?;
    /// ```
    pub fn whole_with_params(dev: &Arc<D>, hsym: &SymbolicSparseBlockColMat<SparseIndex>, values: impl Into<Values>, params: &GpuSchurParams) -> Result<Self, GpuError> {
        Self::build(dev, SchurPlan::whole(hsym)?.into(), hsym.val_count(), values.into(), params, false)
    }

    fn build(dev: &Arc<D>, plans: Plans, nh: usize, values: Values, params: &GpuSchurParams, external_w: bool) -> Result<Self, GpuError> {
        crate::check_f64(dev.arch(), values.wide() == Wide::F64, "Wide::F64")?;
        Self::build_lanes(dev, plans, nh, values, dev.arch().warp.max(PLANE), params, external_w)
    }

    /// [`build`](Self::build) with `lanes` threads per unit of
    /// `k_schur_tiles` (the device's lockstep width in `build`).
    fn build_lanes(dev: &Arc<D>, plans: Plans, nh: usize, values: Values, lanes: u32, params: &GpuSchurParams, external_w: bool) -> Result<Self, GpuError> {
        let (p, eliminating) = (&plans.base, plans.eliminating());
        // k_schur_w's threads per observer, a row of W each
        let w_rows = p.kw_cap as u32;
        // a unit wider than the device's lockstep width takes a block alone:
        // its barrier is the block's
        let warps = if lanes == dev.arch().warp { params.tile_warps_on(dev.arch()) } else { 1 };
        let elem = if params.f32_reduction { 4 } else { 8 };
        let widths = TileWidths { kw_cap: p.kw_cap, ew_cap: p.ew_cap, kw_max: p.kw_max, ew_max: p.ew_max, lanes, elem };
        // without pairs the tiles are only copied: no shared memory for sums
        let by_rows = params.row_lanes && params.root_w != Some(false) && p.np > 0;
        let rows_of = |warps, groups| if by_rows { RowTiles::new(&widths, warps, groups, dev.arch().shared_bytes) } else { None };
        let groups = params.tile_groups.unwrap_or_else(|| {
            // tiles summed by rows leave the lane groups only the last sums
            if dev.arch().vendor == crate::Vendor::Apple && eliminating.iter().all(|b| rows_only(&b.words, b.nk as usize, p.ew_max)) && rows_of(warps, 1).is_some() {
                1
            } else {
                tile_groups(eliminating.iter().map(|b| (&b.words[..], b.nt as usize)), lanes)
            }
        });
        let set = (params.tile_warps.is_some() && lanes == dev.arch().warp, params.tile_groups.is_some());
        let (tile_warps, tile_groups, mut tile_shared) = fit_tiles(&widths, (warps, groups), set, dev.arch().shared_bytes)?;
        let rows = rows_of(tile_warps, tile_groups);
        let root_w = params.root_w_on(dev.arch(), rows.is_some());
        if let Some(r) = &rows {
            tile_shared = r.shared_bytes;
        }
        let (kt_ptr_words, kt_words) = tiles_by_kept_block(p);
        let nkt = kt_words.len();
        // the warps a kept block takes in the kernels whose lanes are its
        // rows: the reduced right-hand side over its observers (a batch's
        // over the kept blocks the batch touches), the residual over its
        // tile entries
        let kept_warps = |items: usize, blocks: usize, most: u32| {
            let warps = params.kept_warps.unwrap_or_else(|| kept_warps_for(items, blocks, p.kw_cap, most));
            assert!((1..=MAX_KEPT_WARPS).contains(&warps), "{warps} warps a kept block, 1 to {MAX_KEPT_WARPS}");
            // a block wider than a plane's lanes takes one warp, its lanes over the items
            if p.kw_cap <= PLANE as usize { warps } else { 1 }
        };
        let (observers, observed) = eliminating.iter().fold((0, 0), |(o, k), b| (o + b.no as usize, k + b.nk as usize));
        let (rhs_warps, symv_warps) = (kept_warps(observers, observed, MAX_KEPT_WARPS), kept_warps(nkt, p.nk as usize, 8));
        let batched = !plans.batches.is_empty();
        let defines = format!(
            "{}#define SCHUR_F32 {}\n#define BATCHED {}\n#define RWARPS {rhs_warps}u\n#define SWARPS {symv_warps}u\n{}",
            values.defines(),
            params.f32_reduction as u32,
            batched as u32,
            defines(p, lanes, tile_warps, tile_groups, root_w, rows.as_ref())
        );
        let tile_order = params.tile_order_on(dev.arch());
        let cut = TileCut {
            units: tile_warps,
            // the blocks of the tile kernel the device runs at once
            at_once: dev.arch().multiprocessors.max(1) * (THREADS_AT_ONCE / (lanes * tile_warps)).max(1),
            split_pairs: params.split_pairs,
            part_pairs: (params.min_part_pairs, params.part_pairs),
            // places among a block's W find C_ob only where it is read from w
            short_pairs: if root_w { params.short_pairs } else { 0 },
            order: tile_order,
        };
        let Plans { base: mut p, batches, .. } = plans;
        // the plan of the kept blocks first, then the batches', each from a
        // 256-byte boundary
        let mut placed = vec![if batched { PlacedPlan::kept_only(&mut p) } else { PlacedPlan::new(&mut p, &cut)? }];
        let on = 4 * placed[0].put("on", &[1]);
        let kt_ptr = 4 * placed[0].put("kt_ptr", &kt_ptr_words);
        let kt_list = 4 * placed[0].put("kt", &kt_words);
        placed.extend(batches::placed(batches, &cut, params.threads)?);
        let mut plan_words = 0usize;
        for b in &mut placed {
            plan_words = plan_words.next_multiple_of(64);
            b.batch.plan = 4 * plan_words;
            b.batch.parts_at += 4 * plan_words;
            b.batch.cut_at += 4 * plan_words;
            plan_words += b.len();
        }
        // the expanded records: the one batch's with the kept blocks' tile
        // entries among them, or those entries and then a place the batches
        // take in turn
        let (kt_at, record_bytes) = if batched {
            let kept = Records::new(0, 0, 0, nkt, 0)?;
            let at = kept.bytes.next_multiple_of(256);
            let mut most = 0;
            for b in &mut placed[1..] {
                let r = Records::new(b.batch.np as usize, b.pair_words as u128, b.batch.no as usize, 0, b.batch.nt as usize)?;
                (b.batch.pairs_at, b.batch.kobs_at, b.batch.cur_at) = (at, at + r.kobs_at, at + r.cur_at);
                most = most.max(r.bytes);
            }
            (kept.kt_at, at + most)
        } else {
            let b = &mut placed[0];
            let r = Records::new(b.batch.np as usize, b.pair_words as u128, b.batch.no as usize, nkt, b.batch.nt as usize)?;
            (b.batch.kobs_at, b.batch.cur_at) = (r.kobs_at, r.cur_at);
            (r.kt_at, r.bytes)
        };
        let mut ints = dev.alloc(4 * plan_words)?;
        for b in &placed {
            dev.write(&mut ints, b.batch.plan, bytemuck::cast_slice(&b.words))?;
            dev.write(&mut ints, b.batch.plan + 4 * b.words.len(), bytemuck::cast_slice(&b.tail))?;
        }
        let part_values = placed.iter().map(|b| b.part_values).max().unwrap_or(0);
        let status_at = status_at(p.n, values.bytes());
        let mut l = Layout::new();
        let sec = Sections {
            h: l.take(nh * values.bytes()),
            rhs: l.take(p.n * values.bytes()),
            dfac: l.take(p.dfac_len * elem),
            z: l.take(p.z_len * elem),
            w: if external_w && p.w_len != 0 {
                WStorage::External { bytes: p.w_len * elem }
            } else {
                WStorage::Work { at: l.take(p.w_len * elem) }
            },
            s: l.take(p.s_len * elem),
            part_sums: l.take(part_values * elem),
            rhs_kept: l.take(p.nks * elem),
            x_kept: l.take(p.nks * elem),
            x_prev: l.take(p.nks * elem),
            r: l.take(p.nks * elem),
            out: l.take(status_at + STATUS_BYTES),
            bytes: l.bytes(),
        };
        let work = dev.alloc(sec.bytes)?;
        let entries = [
            "k_zero_u32", "k_schur_elim", "k_schur_w", "k_schur_tiles", "k_schur_rhs", "k_scatter_kept", "k_schur_backsub", "k_symv_sub", "k_copy_r",
            "k_refine_start", "k_refine_apply", "k_refine_judge", "k_refine_revert", "k_schur_pairs", "k_schur_kobs", "k_schur_kt", "k_schur_tile_parts",
            "k_schur_tile_finish", "k_schur_base", "k_gather_kept",
        ];
        let [zero_u32, elim, w, tiles, rhs, scatter_kept, backsub, symv_sub, copy, refine_start, refine_apply, refine_judge, refine_revert, pairs, kobs, kt, tile_parts, tile_finish, base, gather_kept]: [D::Kernel; 20] =
            dev.compile_static(&[WIDE, SHARED, SOURCE], &defines, &entries)?.try_into().ok().expect("a kernel per entry point");
        let k = Kernels {
            zero_u32, elim, w, tiles, rhs, scatter_kept, backsub, symv_sub, copy, refine_start, refine_apply, refine_judge, refine_revert, pairs, kobs, kt,
            tile_parts, tile_finish, base, gather_kept,
        };
        // the expanded records of the pairs, the kept blocks'
        // observers and the kept blocks' tile entries, written on the
        // device from the plan, and the tiles' pair counters the pairs'
        // writing takes
        let expanded = dev.alloc(record_bytes)?;
        dev.describe(&expanded, "schur.expanded", &|| {
            let kept_tiles = Section::u32s("kept_tiles", kt_at, KT_REC * nkt).record(KT_REC).doc(
                "per entry of kt (the tiles of S by kept block): the tile's value offset in s, its sizes (transposed when the block is the \
                 tile's column), the other block's offset in the reduced vector",
            );
            if batched {
                let at = placed[1].batch.pairs_at;
                return vec![
                    kept_tiles,
                    Section::u32s("batch_records", at, (record_bytes - at) / 4)
                        .doc("the records of the batch being reduced: its pairs, the observers of its kept blocks, its tiles' pair counters"),
                ];
            }
            let b = &placed[0].batch;
            vec![
                Section::u32s("pairs", b.pairs_at, placed[0].pair_words as usize).doc(
                    "per pair, by tile (ST_PAIR_PTR), a tile's in no fixed order. Two words: W's value offset in w of its observer of the \
                     tile's row block, the coupling tile's value offset in h of its observer of the column block (with root_w, W's in w); \
                     a third, the latter's sizes, where the column block is PAIR_MIXED. Between two PAIR_SHORT blocks one word: the \
                     observers' places in their blocks' lists, 16 bits each",
                ),
                Section::u32s("kept_obs", b.kobs_at, KO_REC * b.no as usize).record(KO_REC).doc(
                    "per observer, by kept block (SK_OBS_PTR, SO_PLACE): its sizes, its coupling tile's value offset in h, its \
                     eliminated block's value offset in z",
                ),
                kept_tiles,
                Section::u32s("pair_counts", b.cur_at, b.nt as usize).doc("per tile of S: its pairs written, the counter k_schur_pairs takes a pair's place from"),
            ]
        });
        dev.describe(&ints, "schur.plan", &|| {
            let suffix = |i: usize| if i == 0 { String::new() } else { format!(".{}", i - 1) };
            placed.iter().enumerate().flat_map(|(i, b)| b.sections(b.batch.plan, &suffix(i))).collect()
        });
        let header = placed[0].batch.header;
        let part_size = placed.iter().map(|b| b.part_size).max().unwrap_or(0);
        let mut batches: Vec<Batch> = placed.into_iter().skip(batched as usize).map(|b| b.batch).collect();
        let mut first = 0;
        for b in &mut batches {
            b.first = first;
            first += b.ne;
        }
        if !batched {
            write_records(&**dev, &k, &ints, &expanded, &batches[0])?;
        }
        if nkt > 0 {
            let args = [Arg::Block(&ints, 0), Arg::Bytes(bytemuck::cast_slice(&header)), Arg::Block(&ints, kt_list), Arg::Block(&expanded, kt_at), Arg::U32(nkt as u32)];
            dev.launch(&k.kt, Launch::linear(nkt as u32, THREADS), &args)?;
        }
        dev.describe(&work, "schur.work", &|| {
            let reduced = if params.f32_reduction { "f32" } else { values.wide().name() };
            let r = |name: &str, at: usize, count: usize| Section::new(name, at, count * elem, elem, reduced).role("R");
            let mut sections = vec![
                Section::values("h", sec.h, nh, values).doc("H's tile values: assembled or uploaded, its diagonal damped in place"),
                Section::values("rhs", sec.rhs, p.n, values).doc("the gradient"),
                r("dfac", sec.dfac, p.dfac_len).doc("the eliminated blocks' Cholesky factors"),
                r("z", sec.z, p.z_len).doc("per eliminated block: z = D^-1 b"),
            ];
            if let WStorage::Work { at } = sec.w {
                sections.push(r("w", at, p.w_len).doc(if root_w { "per observer, by kept block: W = C L^-T, D = L L^T" } else { "per observer, by kept block: W = C D^-1" }));
            }
            sections.extend([
                r("s", sec.s, p.s_len).doc("S's tile values: the reduced system"),
                r("part_sums", sec.part_sums, part_values).doc("per part of a cut tile: W_oa C_ob^T summed over its pairs, the tile's rows x columns"),
                r("rhs_kept", sec.rhs_kept, p.nks).doc("the reduced right-hand side"),
                r("x_kept", sec.x_kept, p.nks).doc("the kept blocks' solution"),
                r("x_prev", sec.x_prev, p.nks).doc("the refinement's previous iterate"),
                r("r", sec.r, p.nks).doc("the refinement's residual"),
                Section::values("step", sec.out, p.n, values).doc("the full step, what a solve reads back"),
                Section::wide("state", sec.out + status_at, FLAGS_AT / 8, values.wide()).doc("the refinement's state: norms and tolerance"),
                Section::u32s("flags", sec.out + status_at + FLAGS_AT, N_FLAGS).doc("the solve's flags: refinement active, steps, revert, failed eliminated block, failed pivot"),
            ]);
            sections
        });
        Ok(GpuSchur {
            graph: None,
            graphs: true,
            replayed: false,
            dev: dev.clone(),
            id: NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            defines,
            kw_max: p.kw_max,
            kw_cap: p.kw_cap,
            kt_entries: nkt,
            rhs_threads: rhs_warps * PLANE,
            symv_threads: symv_warps * PLANE,
            values,
            wide: values.wide(),
            f32_reduction: params.f32_reduction,
            root_w,
            row_lanes: rows.is_some(),
            k,
            ints,
            header,
            expanded,
            kt_at,
            on,
            kt_ptr,
            work,
            sec,
            status_at,
            batches,
            batched,
            forming: false,
            nt: p.nt,
            lanes,
            tile_warps,
            tile_groups,
            tile_shared,
            tile_order,
            part_size,
            w_rows,
            nk: p.nk,
            n: p.n,
            nks: p.nks,
            nh,
            s_len: p.s_len,
            elim_blk: p.elim_blk,
            stamps: None,
            conv: Vec::new(),
            host_out: vec![0; status_at + STATUS_BYTES],
            step: vec![0.0; p.n],
        })
    }

    /// The lane groups per unit of the forming of S
    /// ([`GpuSchurParams::tile_groups`]), as given or as the plan chose,
    /// lowered to fit the device's shared memory.
    pub fn tile_groups(&self) -> u32 {
        self.tile_groups
    }

    /// The units per block of the forming of S
    /// ([`GpuSchurParams::tile_warps`]), as given or the device's, lowered
    /// to fit its shared memory.
    pub fn tile_warps(&self) -> u32 {
        self.tile_warps
    }

    /// The order the blocks that form S take its tiles in
    /// ([`GpuSchurParams::tile_order`]), as given or the device's; `None`
    /// with one unit a block ([`Self::tile_warps`]), where the tiles are
    /// taken in storage order.
    pub fn tile_order(&self) -> Option<TileOrder> {
        (self.tile_warps > 1).then_some(self.tile_order)
    }

    /// Whether S is formed from W alone ([`GpuSchurParams::root_w`]), as
    /// given or the device's.
    pub fn root_w(&self) -> bool {
        self.root_w
    }

    /// Whether the tiles of S are summed with a lane a row
    /// ([`GpuSchurParams::row_lanes`]): asked for, and possible for these
    /// block widths on this device.
    pub fn row_lanes(&self) -> bool {
        self.row_lanes
    }

    /// The tiles of S formed by parts ([`Self::part_size`]) and their parts
    /// in all; zeros when no tile has that many pairs. In batches
    /// ([`Self::batches`]) a tile counts once for each batch that cuts it.
    pub fn cut_tiles(&self) -> (u32, u32) {
        self.batches.iter().fold((0, 0), |(tiles, parts), b| (tiles + b.cut_tiles, parts + b.parts))
    }

    /// The most pairs a tile of S is formed from by one block: a tile of
    /// more is cut into parts of at most this many
    /// ([`GpuSchurParams::part_pairs`]); 0 cuts none. In batches
    /// ([`Self::batches`]), each of which has its own, the largest.
    pub fn part_size(&self) -> u32 {
        self.part_size
    }

    /// The batches the eliminated blocks are reduced in
    /// ([`GpuSchurParams::batches`]): at most the number set, 1 when they
    /// are reduced at once or nothing is eliminated.
    pub fn batches(&self) -> usize {
        self.batches.len()
    }

    /// The device the reduction runs on; its factor runs there too.
    pub fn device(&self) -> &Arc<D> {
        &self.dev
    }

    /// The reduction's identity, unique in the process: what was built
    /// over this reduction's blocks (a graph, the conjugate gradients)
    /// runs only with it.
    pub fn id(&self) -> u64 {
        self.id
    }

    /// The reduced system as a solver of it other than a factor reads it.
    pub(crate) fn reduced_system(&self) -> ReducedSystem<'_, D> {
        ReducedSystem {
            defines: &self.defines,
            plan: &self.ints,
            header: &self.header,
            kt_ptr: self.kt_ptr,
            expanded: &self.expanded,
            kt: self.kt_at,
            work: &self.work,
            s: self.sec.s,
            b: self.sec.rhs_kept,
            x: self.sec.x_kept,
            r: self.sec.r,
            flags: self.flag_at(0),
            nk: self.nk,
            nks: self.nks,
            kw_max: self.kw_max,
            kw_cap: self.kw_cap,
            kt_entries: self.kt_entries,
        }
    }

    /// The Hessian's scalar dimension.
    pub fn dim(&self) -> usize {
        self.n
    }

    /// The reduced system's scalar dimension.
    pub fn kept_size(&self) -> usize {
        self.nks
    }

    /// S's values on the device (block, byte offset) and their count, in the
    /// storage order of the symbolic's `s`, as the last reduction left them,
    /// in [`reduced`](Self::reduced).
    pub fn s_values(&self) -> ((&D::Block, usize), usize) {
        ((&self.work, self.sec.s), self.s_len)
    }

    /// The route's wide scalar: the refinement's state's, and the
    /// reduction's without [`GpuSchurParams::f32_reduction`].
    pub fn wide(&self) -> Wide {
        self.wide
    }

    /// The route's values: H's, the gradient's and the step's scalar.
    pub fn values(&self) -> Values {
        self.values
    }

    /// Whether the reduction computes in f32
    /// ([`GpuSchurParams::f32_reduction`]).
    pub fn f32_reduction(&self) -> bool {
        self.f32_reduction
    }

    /// The reduced right-hand side on the device, [`kept_size`](Self::kept_size)
    /// values of [`reduced`](Self::reduced).
    pub fn rhs_kept(&self) -> (&D::Block, usize) {
        (&self.work, self.sec.rhs_kept)
    }

    /// Where [`launch`](Self::launch) reads the Hessian's tile values: the
    /// structure's value count, in [`values`](Self::values), for a device
    /// assembly to write.
    pub fn h_target(&self) -> (&D::Block, usize) {
        (&self.work, self.sec.h)
    }

    /// Where [`launch`](Self::launch) reads the gradient: [`dim`](Self::dim) values.
    pub fn rhs_target(&self) -> (&D::Block, usize) {
        (&self.work, self.sec.rhs)
    }

    /// The step of the last solve: [`dim`](Self::dim) values of
    /// [`values`](Self::values).
    pub fn step_view(&self) -> (&D::Block, usize) {
        (&self.work, self.sec.out)
    }

    /// The last solve's status ([`STATUS_BYTES`] bytes), to read and hand to
    /// [`outcome`](Self::outcome).
    pub fn status_view(&self) -> (&D::Block, usize) {
        (&self.work, self.sec.out + self.status_at)
    }

    /// The Hessian's tile values as the last upload or device assembly left
    /// them, read back.
    #[cfg(test)]
    pub(crate) fn h_values(&self) -> Result<Vec<f64>, GpuError> {
        let mut bytes = vec![0u8; self.values.bytes() * self.nh];
        self.dev.read(&self.work, self.sec.h, &mut bytes)?;
        let mut v = vec![0.0f64; self.nh];
        self.values.decode(&bytes, &mut v);
        Ok(v)
    }

    /// S's values and the reduced right-hand side read back.
    #[cfg(test)]
    pub(crate) fn download(&self) -> Result<(Vec<f64>, Vec<f64>), GpuError> {
        Ok((self.read_reduced(self.sec.s, self.s_len)?, self.read_reduced(self.sec.rhs_kept, self.nks)?))
    }

    /// The scalar the reduction computes and keeps S and its vectors in: f32
    /// with [`GpuSchurParams::f32_reduction`], else the wide scalar.
    pub fn reduced(&self) -> Values {
        Values::of(if self.f32_reduction { 4 } else { 8 }, self.wide)
    }

    /// `n` values of [`reduced`](Self::reduced) of the work block from byte
    /// `at` on, read back.
    #[cfg(test)]
    fn read_reduced(&self, at: usize, n: usize) -> Result<Vec<f64>, GpuError> {
        let r = self.reduced();
        let mut bytes = vec![0u8; r.bytes() * n];
        self.dev.read(&self.work, at, &mut bytes)?;
        let mut v = vec![0.0f64; n];
        r.decode(&bytes, &mut v);
        Ok(v)
    }

    /// Byte offset of flag `f` in the work block.
    fn flag_at(&self, f: usize) -> usize {
        self.sec.out + self.status_at + FLAGS_AT + 4 * f
    }

    /// Writes the Hessian's tile values `hvals`, in the storage order of the
    /// structure the reduction was built for, and the gradient `rhs` at
    /// [`h_target`](Self::h_target) and [`rhs_target`](Self::rhs_target),
    /// converted to [`values`](Self::values), for the launches after it
    /// (no wait).
    ///
    /// # Panics
    ///
    /// When `hvals` is not the structure's value count or `rhs` not
    /// [`dim`](Self::dim) values.
    pub fn upload<M: SchurReal + 'static>(&mut self, hvals: &[M], rhs: &[M]) -> Result<(), GpuError> {
        assert_eq!(hvals.len(), self.nh, "the Hessian's values, in the structure the reduction was built for");
        assert_eq!(rhs.len(), self.n);
        let values = self.values;
        self.conv.clear();
        values.extend(hvals.iter().map(|v| v.to_f64()), &mut self.conv);
        self.dev.write(&mut self.work, self.sec.h, &self.conv)?;
        self.conv.clear();
        values.extend(rhs.iter().map(|v| v.to_f64()), &mut self.conv);
        self.dev.write(&mut self.work, self.sec.rhs, &self.conv)
    }

    /// `kernel` over `blocks` blocks of `threads`; nothing when there are no blocks.
    fn run(&self, kernel: &D::Kernel, blocks: u32, threads: u32, args: &[Arg<'_, D::Block>]) -> Result<(), GpuError> {
        self.run_shared(kernel, blocks, threads, 0, args)
    }

    /// [`run`](Self::run) with `shared_bytes` of dynamic shared memory a block.
    fn run_shared(&self, kernel: &D::Kernel, blocks: u32, threads: u32, shared_bytes: u32, args: &[Arg<'_, D::Block>]) -> Result<(), GpuError> {
        self.dev.launch(kernel, Launch { grid: [blocks, 1, 1], block: [threads, 1, 1], shared_bytes }, args)
    }

    /// The plan's header as a launch's argument.
    fn header_arg(&self) -> Arg<'_, D::Block> {
        Arg::Bytes(bytemuck::cast_slice(&self.header))
    }

    /// The launches of the reduction, the first stage of a damped solve:
    /// the flags zeroed, then S and the reduced right-hand side formed from
    /// the damped Hessian's values and the gradient on the device (at
    /// [`h_target`](Self::h_target) and [`rhs_target`](Self::rhs_target)).
    /// [`launch`](Self::launch) runs the three stages with a factor; a
    /// caller with another solver of the reduced system launches it between
    /// this and [`launch_backsub`](Self::launch_backsub).
    ///
    /// ```ignore
    /// g.launch_reduce()?;
    /// g.launch_factored(&factor, None)?;
    /// g.launch_backsub()?;
    /// ```
    pub fn launch_reduce(&self) -> Result<(), GpuError> {
        let WStorage::Work { at } = self.sec.w else {
            return Err(GpuError::Limit("Schur reduction requires external W storage".into()));
        };
        self.reduce_at(Arg::Block(&self.work, at), None)
    }

    /// Bytes to reserve in the assembly for W, zero for an owned W.
    #[doc(hidden)]
    pub fn external_w_bytes(&self) -> usize {
        match self.sec.w {
            WStorage::External { bytes } => bytes,
            WStorage::Work { .. } => 0,
        }
    }

    /// Supplies a byte range of the assembly's block when the reduction
    /// needs external W storage. A graph recorded here must keep the
    /// block and its layout for every replay.
    #[doc(hidden)]
    pub fn launch_reduce_with_w(&self, block: &D::Block, range: std::ops::Range<usize>) -> Result<(), GpuError> {
        self.reduce_with_w(block, range, None)
    }

    /// `launch_reduce_with_w` of a reduction built with
    /// `with_formed_couplings`: `form` launches what puts the couplings of
    /// batch `b` in place, where [`SplitH`] has them from the block and byte
    /// offset it returns. It may write over the range of W, and over the
    /// couplings of the batch before.
    #[doc(hidden)]
    pub fn launch_reduce_forming(&self, block: &D::Block, range: std::ops::Range<usize>, form: FormCouplings<'_, D::Block>) -> Result<(), GpuError> {
        self.reduce_with_w(block, range, Some(form))
    }

    fn reduce_with_w(&self, block: &D::Block, range: std::ops::Range<usize>, form: Option<FormCouplings<'_, D::Block>>) -> Result<(), GpuError> {
        let bytes = match self.sec.w {
            WStorage::Work { at } => return self.reduce_at(Arg::Block(&self.work, at), form),
            WStorage::External { bytes } => bytes,
        };
        if range.start % 256 != 0 || range.len() < bytes {
            return Err(GpuError::Limit("misaligned or short Schur W storage".into()));
        }
        self.reduce_at(Arg::Block(block, range.start), form)
    }

    /// Whether the caller's `form` is given where the reduction needs it.
    fn check_forming(&self, form: bool) -> Result<(), GpuError> {
        if form != self.forming {
            return Err(GpuError::Limit(if form { "the reduction has H's couplings" } else { "the reduction needs H's couplings formed" }.into()));
        }
        Ok(())
    }

    fn reduce_at(&self, w_at: Arg<'_, D::Block>, form: Option<FormCouplings<'_, D::Block>>) -> Result<(), GpuError> {
        self.check_forming(form.is_some())?;
        let _scope = Scope::new(&*self.dev, "reduce");
        let s = &self.sec;
        let w = |at: usize| Arg::Block(&self.work, at);
        self.run(&self.k.zero_u32, 1, PLANE, &[w(self.flag_at(0)), Arg::U32(N_FLAGS as u32)])?;
        if self.batched {
            let (plan, hd) = (Arg::Block(&self.ints, 0), self.header_arg());
            self.run(&self.k.base, self.nt.div_ceil(THREADS), THREADS, &[plan, hd, w(s.h), w(s.s), Arg::U32(self.nt)])?;
            self.run(&self.k.gather_kept, self.nk.div_ceil(THREADS), THREADS, &[plan, hd, w(s.rhs), w(s.rhs_kept), Arg::U32(self.nk)])?;
        }
        for (i, b) in self.batches.iter().enumerate() {
            let c = match form {
                Some(form) => form(i).map(|(block, at)| Arg::Block(block, at))?,
                None => w(s.h),
            };
            if self.batched {
                write_records(&*self.dev, &self.k, &self.ints, &self.expanded, b)?;
            }
            self.reduce_batch(b, w_at, c)?;
        }
        Ok(())
    }

    /// The launches that take the batch `b` of eliminated blocks off S and
    /// the reduced right-hand side, its W at `w_at`, H's coupling tiles at
    /// `c`.
    fn reduce_batch(&self, b: &Batch, w_at: Arg<'_, D::Block>, c: Arg<'_, D::Block>) -> Result<(), GpuError> {
        let (s, plan, hd) = (&self.sec, Arg::Block(&self.ints, b.plan), Arg::Bytes(bytemuck::cast_slice(&b.header)));
        let w = |at: usize| Arg::Block(&self.work, at);
        let elim = [plan, hd, w(s.h), w(s.rhs), w(s.dfac), w(s.z), w(self.flag_at(F_ELIM)), Arg::U32(b.ne), Arg::U32(b.first)];
        self.run(&self.k.elim, b.ne.div_ceil(THREADS), THREADS, &elim)?;
        self.run(&self.k.w, (b.no * self.w_rows).div_ceil(THREADS), THREADS, &[plan, hd, c, w(s.dfac), w_at, Arg::U32(b.no)])?;
        let (pairs, kobs) = (Arg::Block(&self.expanded, b.pairs_at), Arg::Block(&self.expanded, b.kobs_at));
        let tile_block = [self.lanes * self.tile_warps, 1, 1];
        // the cut tiles' parts on the side stream, beside the other tiles;
        // their sums added once both are done
        if b.parts > 0 {
            self.dev.fork()?;
            let launch = Launch { grid: [b.parts, 1, 1], block: tile_block, shared_bytes: self.tile_shared };
            let args = [plan, hd, Arg::Block(&self.ints, b.parts_at), pairs, c, w_at, w(s.part_sums)];
            self.dev.launch_on(Lane::Side, &self.k.tile_parts, launch, &args)?;
        }
        self.run_shared(&self.k.tiles, b.tile_blocks, tile_block[0], self.tile_shared, &[plan, hd, pairs, c, w_at, w(s.s)])?;
        if b.parts > 0 {
            self.dev.join()?;
            self.run(&self.k.tile_finish, b.cut_tiles, PLANE, &[plan, hd, Arg::Block(&self.ints, b.cut_at), w(s.h), w(s.part_sums), w(s.s)])?;
        }
        self.run(&self.k.rhs, b.nk, self.rhs_threads, &[plan, hd, kobs, c, w(s.rhs), w(s.z), w(s.rhs_kept)])
    }

    /// Forms S and the reduced right-hand side from the damped Hessian's
    /// tile values `hvals` and the gradient `rhs` (as [`upload`](Self::upload)
    /// takes them), and waits for the eliminated blocks' pivot flags: the
    /// first stage of [`solve`](Self::solve) on its own, for inspection.
    /// [`GpuSchurError::Eliminated`] when an eliminated block's diagonal
    /// tile is not positive definite.
    pub fn reduce<M: SchurReal + 'static>(&mut self, hvals: &[M], rhs: &[M]) -> Result<(), GpuSchurError> {
        self.upload(hvals, rhs)?;
        self.launch_reduce()?;
        let mut failed = [0u32];
        self.dev.read(&self.work, self.flag_at(F_ELIM), bytemuck::cast_slice_mut(&mut failed))?;
        if failed[0] != 0 { Err(GpuSchurError::Eliminated { block: self.elim_blk[failed[0] as usize - 1] as usize }) } else { Ok(()) }
    }

    /// Turns graphs on (the default) or off for [`solve`](Self::solve). With
    /// graphs, the first solve with a factor and a refinement setting runs
    /// its kernels and records them as a graph, and the solves after it
    /// with the same factor and setting replay the recording, one launch
    /// instead of hundreds.
    pub fn use_graphs(&mut self, on: bool) {
        self.graphs = on;
        if !on {
            self.graph = None;
        }
    }

    /// Whether solves capture and replay graphs ([`use_graphs`](Self::use_graphs)).
    pub fn graphs(&self) -> bool {
        self.graphs
    }

    /// Whether the last [`solve`](Self::solve) replayed a captured graph.
    pub fn replayed(&self) -> bool {
        self.replayed
    }

    /// The launches of one damped solve after the uploads: the reduction,
    /// the factorization, the solve, `max_steps` refinement steps, the
    /// back-substitution. The same sequence every time for the same factor
    /// and refinement, which is what makes it a graph.
    fn launch_attempt(&self, factor: &GpuFactor<D>, max_steps: usize, tol_rel: f64) -> Result<(), GpuError> {
        self.launch_reduce()?;
        self.launch_solve(factor, None, max_steps, tol_rel)?;
        self.launch_backsub()
    }

    /// The launches that solve the reduced system with `factor`, the stage
    /// between [`launch_reduce`](Self::launch_reduce) and
    /// [`launch_backsub`](Self::launch_backsub): S factorized, the kept
    /// blocks solved for, and the solution refined against S under `refine`
    /// (`(max_steps, tolerance)`, as [`solve`](Self::solve) takes it).
    ///
    /// # Panics
    ///
    /// When `factor` is not on this reduction's device (the same `Arc`),
    /// and for a refinement of a reduction with
    /// [`GpuSchurParams::f32_reduction`].
    pub fn launch_factored(&self, factor: &GpuFactor<D>, refine: Option<(usize, f64)>) -> Result<(), GpuError> {
        self.launch_factored_at(factor, None, refine)
    }

    /// [`launch_factored`](Self::launch_factored) with the factor stored in
    /// a byte range of the caller's block, when it has no storage of its
    /// own ([`GpuFactor::without_storage`]). S is formed by then, so the
    /// range may be the one W was in
    /// ([`launch_reduce_with_w`](Self::launch_reduce_with_w)). A graph
    /// recorded here must keep the block and its layout for every replay.
    #[doc(hidden)]
    pub fn launch_factored_in(&self, factor: &GpuFactor<D>, block: &D::Block, range: std::ops::Range<usize>, refine: Option<(usize, f64)>) -> Result<(), GpuError> {
        if range.start % 256 != 0 || range.len() < factor.storage_bytes() {
            return Err(GpuError::Limit("misaligned or short storage for the factor".into()));
        }
        self.launch_factored_at(factor, Some((block, range.start)), refine)
    }

    fn launch_factored_at(&self, factor: &GpuFactor<D>, storage: Option<(&D::Block, usize)>, refine: Option<(usize, f64)>) -> Result<(), GpuError> {
        assert!(Arc::ptr_eq(&self.dev, factor.device()), "the factor runs on the reduction's device, so S never leaves it");
        let (max_steps, tol_rel) = refine.filter(|r| r.0 > 0).unwrap_or((0, 0.0));
        self.launch_solve(factor, storage, max_steps, tol_rel)
    }

    /// [`launch_factored`](Self::launch_factored) with the refinement's
    /// steps and tolerance as they are launched, the factor in `storage`
    /// when it has none of its own.
    fn launch_solve(&self, factor: &GpuFactor<D>, storage: Option<(&D::Block, usize)>, max_steps: usize, tol_rel: f64) -> Result<(), GpuError> {
        assert!(!(self.f32_reduction && max_steps > 0), "a refinement measures its residuals against S, which GpuSchurParams::f32_reduction forms in f32");
        let s = &self.sec;
        let w = |at: usize| Arg::Block(&self.work, at);
        {
            let _scope = Scope::new(&*self.dev, "factorize");
            factor.factorize_at(storage, (&self.work, s.s), self.f32_reduction, (&self.work, self.flag_at(F_FACTOR)))?;
        }
        let nks = self.nks as u32;
        let per_entry = nks.div_ceil(THREADS);
        let on = Arg::Block(&self.ints, self.on);
        // the flags, and the one that gates a refinement step's kernels
        let flags = w(self.flag_at(0));
        let gate = w(self.flag_at(F_ACTIVE));
        let state = w(s.out + self.status_at);
        let copy = |gate, dst: usize, src: usize| self.run(&self.k.copy, per_entry, THREADS, &[gate, w(dst), w(src), Arg::U32(nks)]);
        let residual = |gate| self.launch_residual(gate);
        {
            let _scope = Scope::new(&*self.dev, "solve");
            copy(on, s.x_kept, s.rhs_kept)?;
            factor.solve_at(storage, (&self.work, s.x_kept), None, self.f32_reduction)?;
        }
        if max_steps > 0 {
            let _scope = Scope::new(&*self.dev, "refine");
            residual(on)?;
            self.run(&self.k.refine_start, 1, THREADS, &[w(s.rhs_kept), w(s.r), state, flags, Arg::U32(nks), self.wide.arg(tol_rel)])?;
            for _ in 0..max_steps {
                factor.solve_at(storage, (&self.work, s.r), Some((&self.work, self.flag_at(F_ACTIVE))), false)?;
                self.run(&self.k.refine_apply, per_entry, THREADS, &[flags, w(s.x_kept), w(s.x_prev), w(s.r), Arg::U32(nks)])?;
                residual(gate)?;
                self.run(&self.k.refine_judge, 1, THREADS, &[w(s.r), state, flags, Arg::U32(nks)])?;
            }
            self.run(&self.k.refine_revert, per_entry, THREADS, &[flags, w(s.x_kept), w(s.x_prev), Arg::U32(nks)])?;
        }
        Ok(())
    }

    /// The launches of the residual of the kept blocks' solution, `r = b -
    /// S x` (the reduced right-hand side, S, the solution and `r` in the
    /// work block), when `gate[0]` is nonzero.
    pub(crate) fn launch_residual(&self, gate: Arg<'_, D::Block>) -> Result<(), GpuError> {
        let (s, plan) = (&self.sec, Arg::Block(&self.ints, 0));
        let w = |at: usize| Arg::Block(&self.work, at);
        let nks = self.nks as u32;
        self.run(&self.k.copy, nks.div_ceil(THREADS), THREADS, &[gate, w(s.r), w(s.rhs_kept), Arg::U32(nks)])?;
        let (kt_ptr, kt) = (Arg::Block(&self.ints, self.kt_ptr), Arg::Block(&self.expanded, self.kt_at));
        self.run(&self.k.symv_sub, self.nk, self.symv_threads, &[gate, plan, self.header_arg(), kt_ptr, kt, w(s.s), w(s.x_kept), w(s.r)])
    }

    /// The launches of the back-substitution, the last stage of a damped
    /// solve: the kept blocks' solution into the full step (at
    /// [`step_view`](Self::step_view)), then the eliminated blocks'.
    pub fn launch_backsub(&self) -> Result<(), GpuError> {
        self.backsub(None)
    }

    /// `launch_backsub` of a reduction built with `with_formed_couplings`,
    /// `form` as `launch_reduce_forming` takes it.
    #[doc(hidden)]
    pub fn launch_backsub_forming(&self, form: FormCouplings<'_, D::Block>) -> Result<(), GpuError> {
        self.backsub(Some(form))
    }

    fn backsub(&self, form: Option<FormCouplings<'_, D::Block>>) -> Result<(), GpuError> {
        self.check_forming(form.is_some())?;
        let _scope = Scope::new(&*self.dev, "backsub");
        let (s, plan, hd) = (&self.sec, Arg::Block(&self.ints, 0), self.header_arg());
        let w = |at: usize| Arg::Block(&self.work, at);
        self.run(&self.k.scatter_kept, self.nk.div_ceil(THREADS), THREADS, &[plan, hd, w(s.x_kept), w(s.out), Arg::U32(self.nk)])?;
        for (i, b) in self.batches.iter().enumerate() {
            let c = match form {
                Some(form) => form(i).map(|(block, at)| Arg::Block(block, at))?,
                None => w(s.h),
            };
            let (plan, hd) = (Arg::Block(&self.ints, b.plan), Arg::Bytes(bytemuck::cast_slice(&b.header)));
            self.run(&self.k.backsub, b.ne.div_ceil(THREADS), THREADS, &[plan, hd, c, w(s.rhs), w(s.dfac), w(s.out), Arg::U32(b.ne)])?;
        }
        Ok(())
    }

    /// Have [`solve`](Self::solve) stamp the device's queue
    /// ([`Device::stamp`]) before its upload (`stamps.0`) and after its
    /// launches (`stamps.1`), so the span between them, read after the
    /// solve, is the device's time for it; `None` (the default) stamps
    /// nothing.
    ///
    /// ```ignore
    /// g.stamp_solves(Some((0, 1)));
    /// g.solve(&mut factor, &hvals, &rhs, None, &mut delta)?;
    /// let seconds = dev.span(0, 1)?;
    /// ```
    pub fn stamp_solves(&mut self, stamps: Option<(usize, usize)>) {
        self.stamps = stamps;
    }

    /// Solves the damped system for the step into `delta`, on the device,
    /// with one wait. The input is the damped Hessian's tile values `hvals`
    /// and the gradient `rhs`, as [`upload`](Self::upload) takes them;
    /// `factor` factorizes and solves S. `refine` is `Some((max_steps,
    /// tol))` to refine the solution against S (for an f32 factor), `tol`
    /// relative to the norm of the reduced right-hand side; its
    /// [`RefineStats`] come back.
    ///
    /// The refinement decides on the device: `max_steps` steps are
    /// launched, and those after it has converged or stalled do nothing. A
    /// failed pivot is found with the result, so a failing solve runs to the
    /// end; `delta` is then left as it was. The launches are captured as a
    /// graph and replayed by the solves after it (see
    /// [`use_graphs`](Self::use_graphs)).
    ///
    /// ```ignore
    /// let stats = schur.solve(&mut factor, h.vals(), &rhs, Some((4, 1e-10)), &mut delta)?;
    /// if stats.short {
    ///     // the refinement stopped above the tolerance
    /// }
    /// ```
    ///
    /// # Errors
    ///
    /// [`GpuSchurError::Eliminated`] or [`GpuSchurError::Reduced`] when a
    /// matrix is not positive definite (raise the damping and solve again);
    /// [`GpuSchurError::Device`] when a device operation fails.
    ///
    /// # Panics
    ///
    /// As [`upload`](Self::upload) and
    /// [`launch_factored`](Self::launch_factored), and when `delta` is not
    /// [`dim`](Self::dim) values.
    pub fn solve<M: SchurReal + 'static>(
        &mut self,
        factor: &mut GpuFactor<D>,
        hvals: &[M],
        rhs: &[M],
        refine: Option<(usize, f64)>,
        delta: &mut [M],
    ) -> Result<RefineStats, GpuSchurError> {
        self.start_solve(hvals, rhs)?;
        self.enqueue(factor, refine)?;
        self.finish_solve(refine, delta)
    }

    /// The start of a damped solve from host values: the stamp before it
    /// ([`stamp_solves`](Self::stamp_solves)) and the upload of the
    /// Hessian's tile values and the gradient; the solve's launches follow.
    pub(crate) fn start_solve<M: SchurReal + 'static>(&mut self, hvals: &[M], rhs: &[M]) -> Result<(), GpuError> {
        if let Some((before, _)) = self.stamps {
            self.dev.stamp(before)?;
        }
        self.upload(hvals, rhs)
    }

    /// The end of a damped solve, after its launches: the stamp after it,
    /// one read of the step and the status (the wait for the solve), the
    /// outcome under the refinement `refine`, and the step into `delta`
    /// (left as it was by a failed solve).
    pub(crate) fn finish_solve<M: SchurReal + 'static>(&mut self, refine: Option<(usize, f64)>, delta: &mut [M]) -> Result<RefineStats, GpuSchurError> {
        assert_eq!(delta.len(), self.n);
        if let Some((_, after)) = self.stamps {
            self.dev.stamp(after)?;
        }
        self.dev.read(&self.work, self.sec.out, &mut self.host_out)?;
        let stats = self.outcome(&self.host_out[self.status_at..], refine)?;
        self.values.decode(&self.host_out[..self.values.bytes() * self.n], &mut self.step);
        for (d, &v) in delta.iter_mut().zip(&self.step) {
            *d = M::from_f64(v);
        }
        Ok(stats)
    }

    /// The attempt's launches, replayed when a graph of them is captured,
    /// without waiting; with graphs on and none captured for this factor and
    /// refinement, the launches are recorded right after they are queued, so
    /// the recording overlaps their run.
    fn enqueue(&mut self, factor: &GpuFactor<D>, refine: Option<(usize, f64)>) -> Result<(), GpuError> {
        assert!(Arc::ptr_eq(&self.dev, factor.device()), "the factor runs on the reduction's device, so S never leaves it");
        let (max_steps, tol_rel) = refine.filter(|r| r.0 > 0).unwrap_or((0, 0.0));
        let key = self.graph_key(factor, refine);
        let replay = self.graphs && self.graph.as_ref().is_some_and(|g| g.0 == key);
        self.replayed = replay;
        if replay {
            return self.dev.replay(&self.graph.as_ref().unwrap().1);
        }
        self.launch_attempt(factor, max_steps, tol_rel)?;
        if self.graphs {
            self.graph = None;
            let this = &*self;
            let graph = self.dev.capture(|| this.launch_attempt(factor, max_steps, tol_rel))?;
            self.graph = Some((key, graph));
        }
        Ok(())
    }

    /// The launches of [`solve`](Self::solve) and nothing else, from the
    /// damped Hessian's values and the gradient already on the device (at
    /// [`h_target`](Self::h_target) and [`rhs_target`](Self::rhs_target)):
    /// the step lands at [`step_view`](Self::step_view), the status at
    /// [`status_view`](Self::status_view), for the caller to read with its
    /// own results and hand to [`outcome`](Self::outcome). Launches only, so
    /// a caller can capture them in a graph of its own (keyed by
    /// [`graph_key`](Self::graph_key)). Panics as
    /// [`launch_factored`](Self::launch_factored).
    pub fn launch(&self, factor: &GpuFactor<D>, refine: Option<(usize, f64)>) -> Result<(), GpuError> {
        assert!(Arc::ptr_eq(&self.dev, factor.device()), "the factor runs on the reduction's device, so S never leaves it");
        let (max_steps, tol_rel) = refine.filter(|r| r.0 > 0).unwrap_or((0, 0.0));
        self.launch_attempt(factor, max_steps, tol_rel)
    }

    /// What a captured [`launch`](Self::launch) depends on beyond the
    /// reduction's own blocks: the factor and the refinement. A graph
    /// replays only under its key.
    pub fn graph_key(&self, factor: &GpuFactor<D>, refine: Option<(usize, f64)>) -> GraphKey {
        let (max_steps, tol_rel) = refine.filter(|r| r.0 > 0).unwrap_or((0, 0.0));
        GraphKey { factor: factor.id(), max_steps, tol_bits: tol_rel.to_bits() }
    }

    /// The outcome of a solve with refinement `refine` from its status bytes
    /// (as read from [`status_view`](Self::status_view)).
    pub fn outcome(&self, status: &[u8], refine: Option<(usize, f64)>) -> Result<RefineStats, GpuSchurError> {
        // the state's words as f64, the flags after them as they are
        let mut f64_status = status[..STATUS_BYTES].to_vec();
        for c in f64_status[..FLAGS_AT].as_chunks_mut::<8>().0 {
            *c = self.wide.value(u64::from_le_bytes(*c)).to_le_bytes();
        }
        Ok(decode_status(&f64_status, &self.elim_blk, refine)?)
    }
}

/// The plan words' sections, for [`Device::describe`]: the header, then
/// the table or array of each of its slots.
fn plan_sections(words: &[u32]) -> Vec<Section> {
    let slots = [
        (
            SE,
            "SE",
            "per eliminated block, a record: the value offset of its diagonal tile in h, its width, its scalar offset in the gradient and the step, \
             its first observer (the next record's is their end; one record more than blocks), the value offset of its square in dfac, its value offset in z",
        ),
        (
            SO,
            "SO",
            "per observer, a record: its kept block (the top bit set when its coupling tile is stored (eliminated, kept)), its place among that \
             block's observers, the value offset of its coupling tile in h; where the eliminated blocks differ in width, the value offset of W_o in w",
        ),
        (ST_VAL_OFF, "ST_VAL_OFF", "per tile of S: its value offset in s"),
        (ST_A, "ST_A", "per tile of S: its row kept block"),
        (ST_B, "ST_B", "per tile of S: its column kept block"),
        (ST_COPY_OFF, "ST_COPY_OFF", "per tile of S: the value offset in h of the kept-kept tile behind it, or NONE"),
        (ST_PAIR_PTR, "ST_PAIR_PTR", "per tile of S: its pairs' first word"),
        (SK_OBS_PTR, "SK_OBS_PTR", "per kept block: its first observer's place among all observers taken by kept block"),
        (SK_S_OFF, "SK_S_OFF", "per kept block: its scalar offset in the reduced vector"),
        (SK_ORIG_OFF, "SK_ORIG_OFF", "per kept block: its scalar offset in the step"),
        (SK_W, "SK_W", "per kept block: its width"),
        (SK_T_PTR, "SK_T_PTR", "per kept block: its first tile of S, its column's"),
        (SE_PAIR_PTR, "SE_PAIR_PTR", "per eliminated block: its first pair in k_schur_pairs' threads"),
        (
            SK_PAIR_DIMS,
            "SK_PAIR_DIMS",
            "per kept block: the sizes all its observers share, or its width with PAIR_MIXED when they differ; PAIR_SHORT where 16 bits name an observer",
        ),
        (SK_W_OFF, "SK_W_OFF", "per kept block: the value offset in w of its first observer's W"),
        (SO_ELIM, "SO_ELIM", "per 16 observers (OBS_STEP): the eliminated block of the first of them"),
    ];
    // the words of an observer's record (so_rec): the last record of SE,
    // before SO, ends with the observers' number
    let at = |slot: usize| words[slot] as usize;
    let observers = words[at(SO) - SE_REC + SE_OBS_PTR] as usize;
    let so_rec = (at(ST_VAL_OFF) - at(SO)) / observers.max(1);
    let mut sections = crate::plan_sections(words, SHEADER, &slots);
    for s in &mut sections {
        match s.name.as_str() {
            "SE" => s.record = SE_REC,
            "SO" if observers > 0 => s.record = so_rec,
            _ => {}
        }
    }
    sections
}

/// Per kept block, the tiles of S touching it: `(ptr, tiles)` with block
/// k's at `tiles[ptr[k]..ptr[k + 1]]`, each a tile index times 2, plus 1
/// when k is the tile's column block and not its row block. The device
/// expands each into its record for `k_symv_sub` (`k_schur_kt`, [`KT_REC`]).
fn tiles_by_kept_block(p: &SchurPlan) -> (Vec<u32>, Vec<u32>) {
    let (nt, nk) = (p.nt as usize, p.nk as usize);
    let array = |slot: usize| &p.words[p.words[slot] as usize..][..nt];
    let (ta, tb) = (array(ST_A), array(ST_B));
    let mut ptr = vec![0u32; nk + 1];
    for t in 0..nt {
        ptr[ta[t] as usize + 1] += 1;
        if ta[t] != tb[t] {
            ptr[tb[t] as usize + 1] += 1;
        }
    }
    for k in 0..nk {
        ptr[k + 1] += ptr[k];
    }
    let mut fill = ptr.clone();
    let mut tiles = vec![0u32; ptr[nk] as usize];
    for t in 0..nt {
        let a = ta[t] as usize;
        tiles[fill[a] as usize] = 2 * t as u32;
        fill[a] += 1;
        if ta[t] != tb[t] {
            let b = tb[t] as usize;
            tiles[fill[b] as usize] = 2 * t as u32 + 1;
            fill[b] += 1;
        }
    }
    (ptr, tiles)
}

/// Whether a tile of `pairs` pairs is cut into parts
/// ([`GpuSchurParams::part_pairs`]; 0 cuts none).
fn is_cut(pairs: u32, part_pairs: u32) -> bool {
    part_pairs != 0 && pairs > part_pairs
}

/// The most pairs a tile of the plan's `nt` tiles (`words`) is formed from
/// by one block of `k_schur_tiles` ([`GpuSchurParams::part_pairs`]): half
/// again the launch's balanced share of time, at least `least` and at most
/// `most`; 0 (no tile cut) when `most` is 0.
///
/// The share is the blocks' time in all over the `at_once` blocks the
/// device runs at once, in pairs a block of `units` units sums in that
/// time. A tile of more than `split_pairs` pairs takes a block alone, its
/// pairs over the units; the others share blocks, `units` to a block, a
/// block their largest tile's pairs, taken here by pair count, most first.
/// A tile longer than the share keeps the launch waiting for it; within
/// half again of it, its parts cost more than they save.
///
/// ```ignore
/// // one tile of 600 pairs and 4 of 8, on 4 units a block, 2 at once:
/// // 150 + 8 steps, a share of 79 steps or 316 pairs, cut at 474
/// assert_eq!(part_size(&words, 5, 4, 128, 2, 1, 4096), 474);
/// ```
fn part_size(words: &[u32], nt: usize, units: u32, split_pairs: u32, at_once: u32, least: u32, most: u32) -> u32 {
    if most == 0 {
        return 0;
    }
    let ptr = &words[words[ST_PAIR_PTR] as usize..][..nt + 1];
    let units = units.max(1) as u64;
    // the steps of the tiles alone on a block, and the others counted by
    // pairs, up to the largest of them (not `split_pairs`, which may be
    // u32::MAX)
    let mut steps = 0u64;
    let mut shared = Vec::<u64>::new();
    for w in ptr.windows(2) {
        let pairs = (w[1] - w[0]) as u64;
        if units == 1 {
            steps += pairs;
        } else if pairs > split_pairs as u64 {
            steps += pairs.div_ceil(units);
        } else {
            if pairs as usize >= shared.len() {
                shared.resize(pairs as usize + 1, 0);
            }
            shared[pairs as usize] += 1;
        }
    }
    // most pairs first: a block starts at every multiple of `units` and
    // takes its first tile's time
    let mut at = 0u64;
    for (pairs, &n) in shared.iter().enumerate().rev() {
        steps += pairs as u64 * ((at + n).div_ceil(units) - at.div_ceil(units));
        at += n;
    }
    let share = steps.div_ceil(at_once.max(1) as u64) * units;
    (share * 3 / 2).max(least as u64).min(most as u64) as u32
}

/// The tables of the tiles cut into parts ([`tile_parts`]).
#[derive(Default)]
struct CutTiles {
    /// A record of [`PT_REC`] words a part: a block of `k_schur_tile_parts`.
    parts: Vec<u32>,
    /// A record of [`PC_REC`] words a cut tile: a block of
    /// `k_schur_tile_finish`.
    tiles: Vec<u32>,
    /// The parts' sums in all: per part its tile's rows times its columns.
    values: usize,
}

/// The rows and columns of tile `t` of S of the plan `words`: the widths of
/// its kept blocks.
fn tile_dims(words: &[u32], t: usize) -> (u32, u32) {
    let width = |blocks: usize| words[(words[SK_W] + words[words[blocks] as usize + t]) as usize];
    (width(ST_A), width(ST_B))
}

/// The plan's tiles (`words`, `nt` of them) of more than `part_pairs`
/// pairs, each cut into the fewest parts of at most `part_pairs` pairs,
/// the parts of about equal size and in the order of the tile's pairs.
/// [`GpuError::Limit`] when the part records or sums exceed 32-bit offsets.
///
/// ```ignore
/// // a tile of 10 pairs, at 4 pairs a part: 3 parts
/// // [0, 3), [3, 6), [6, 10)
/// ```
fn tile_parts(words: &[u32], nt: usize, part_pairs: u32) -> Result<CutTiles, GpuError> {
    let at = |slot: usize, n: usize| &words[words[slot] as usize..][..n];
    let ptr = at(ST_PAIR_PTR, nt + 1);
    let mut cut = CutTiles::default();
    for t in 0..nt {
        let pairs = ptr[t + 1] - ptr[t];
        if !is_cut(pairs, part_pairs) {
            continue;
        }
        let n = pairs.div_ceil(part_pairs);
        // The kernel indexes the parts by PT_REC * block_x().
        check_words("tile parts", ptr[nt] as usize, cut.parts.len() as u128 + PT_REC as u128 * n as u128)?;
        let (rows, cols) = tile_dims(words, t);
        let values = (rows * cols) as usize;
        let end = cut.values as u64 + n as u64 * values as u64;
        if end > u32::MAX as u64 {
            return Err(GpuError::Limit(format!("the sums of the reduction's cut tiles take {end} values and more, more than u32 addresses")));
        }
        cut.tiles.extend_from_slice(&[t as u32, cut.values as u32, n]);
        for k in 0..n {
            // part k of n takes the pairs from k pairs / n to (k + 1) pairs / n
            let q = |k: u32| (k as u64 * pairs as u64 / n as u64) as u32;
            cut.parts.extend_from_slice(&[t as u32, q(k), q(k + 1), (cut.values + k as usize * values) as u32]);
        }
        cut.values = end as usize;
    }
    Ok(cut)
}

/// The part of a launch's time a block may take at the launch's end with
/// nothing after it, as a divisor ([`long_blocks_first`]).
const TILE_END_PART: u64 = 64;

/// The blocks of `k_schur_tiles` of `units` units over the plan's `nt`
/// tiles (`words`: its pair pointers at `ST_PAIR_PTR`, its columns' first
/// tiles at `SK_T_PTR`, `nk` columns), `units` + 1 words each: a tile of
/// more than `split_pairs` pairs alone on a block (word 0 one), the others
/// `units` to a block (word 0 zero, idle units NONE). The tiles of more
/// than `part_pairs` pairs are left out: they are formed by parts
/// ([`tile_parts`]). One unit: a block per tile, in storage order.
///
/// [`TileOrder::Pairs`]: the tiles by pair count, most first, so the
/// longest work starts first and a block's units finish together.
///
/// [`TileOrder::Columns`]: column by column of S in the kept blocks'
/// [`locality_numbering`], a tile in the column of the later of its two
/// blocks: a column's split tiles in its rows' order, then its other
/// tiles by pair count (those left of a last block go with the next
/// column's). The blocks the launch would wait for at its end are then put
/// first ([`long_blocks_first`], by a block's time: a split tile's pairs
/// over the units, a group's largest tile, both steps of a unit; `at_once`
/// blocks run at once): every block of a small reduction, which is then
/// taken longest first, and a few of the last columns' of a large one.
#[allow(clippy::too_many_arguments)]
fn tile_blocks(words: &[u32], nt: usize, nk: usize, units: usize, split_pairs: u32, part_pairs: u32, order: TileOrder, at_once: u32) -> Vec<u32> {
    let ptr = &words[words[ST_PAIR_PTR] as usize..][..nt + 1];
    let pairs = |t: u32| ptr[t as usize + 1] - ptr[t as usize];
    let uncut = |t: &u32| !is_cut(pairs(*t), part_pairs);
    if units == 1 {
        // a block per tile, in storage order: nothing to split or group
        return (0..nt as u32).filter(uncut).flat_map(|t| [0, t]).collect();
    }
    let rec = units + 1;
    let alone = |out: &mut Vec<u32>, t: u32| {
        out.extend_from_slice(&[1, t]);
        out.extend(std::iter::repeat_n(NONE, units - 1));
    };
    let group = |out: &mut Vec<u32>, tiles: &[u32]| {
        out.push(0);
        out.extend_from_slice(tiles);
        out.extend(std::iter::repeat_n(NONE, units - tiles.len()));
    };
    let mut out = Vec::new();
    if order == TileOrder::Pairs {
        let mut tiles: Vec<u32> = (0..nt as u32).filter(uncut).collect();
        tiles.sort_by_key(|&t| std::cmp::Reverse(pairs(t)));
        let split = tiles.iter().take_while(|&&t| pairs(t) > split_pairs).count();
        out.reserve((split + (tiles.len() - split).div_ceil(units)) * rec);
        tiles[..split].iter().for_each(|&t| alone(&mut out, t));
        tiles[split..].chunks(units).for_each(|c| group(&mut out, c));
        return out;
    }
    let col = &words[words[SK_T_PTR] as usize..][..nk + 1];
    let rows = &words[words[ST_A] as usize..][..nt];
    // the tiles by column and row in the locality numbering: by row, then
    // by column keeping the rows' order (a tile's row is one of a column's)
    let num = locality_numbering(words, nt, nk);
    let place = |k: usize, t: u32| {
        let (x, y) = (num[k], num[rows[t as usize] as usize]);
        (x.max(y) as usize, x.min(y) as usize)
    };
    let (mut at, mut row_at) = (vec![0usize; nk + 1], vec![0usize; nk + 1]);
    for k in 0..nk {
        for t in (col[k]..col[k + 1]).filter(uncut) {
            let (c, r) = place(k, t);
            at[c + 1] += 1;
            row_at[r + 1] += 1;
        }
    }
    for k in 0..nk {
        at[k + 1] += at[k];
        row_at[k + 1] += row_at[k];
    }
    let mut by_row = vec![(0u32, 0u32); at[nk]];
    for k in 0..nk {
        for t in (col[k]..col[k + 1]).filter(uncut) {
            let (c, r) = place(k, t);
            by_row[row_at[r]] = (c as u32, t);
            row_at[r] += 1;
        }
    }
    let mut keyed = vec![0u32; at[nk]];
    let mut fill = at.clone();
    for &(c, t) in &by_row {
        keyed[fill[c as usize]] = t;
        fill[c as usize] += 1;
    }
    drop(by_row);
    // each block's time, in steps of a unit
    let mut time: Vec<u32> = Vec::new();
    let mut small: Vec<u32> = Vec::new();
    for k in 0..nk {
        for &t in &keyed[at[k]..at[k + 1]] {
            if pairs(t) > split_pairs {
                alone(&mut out, t);
                time.push(pairs(t).div_ceil(units as u32));
            } else {
                small.push(t);
            }
        }
        small.sort_by_key(|&t| std::cmp::Reverse(pairs(t)));
        let full = if k + 1 == nk { small.len() } else { small.len() / units * units };
        for tiles in small[..full].chunks(units) {
            group(&mut out, tiles);
            time.push(pairs(tiles[0]));
        }
        small.drain(..full);
    }
    long_blocks_first(&time, at_once).into_iter().flat_map(|i| out[rec * i..rec * (i + 1)].iter().copied()).collect()
}

/// A kept block whose tiles of S off its diagonal number more than this
/// many times the median of the blocks that have any is a hub of
/// [`locality_numbering`].
const HUB_DEGREE: u64 = 4;

/// A numbering of the plan's `nk` kept blocks (old to new) in which blocks
/// next to each other share many eliminated blocks: a chain over S's `nt`
/// tiles (`words`: their rows at `ST_A`, the columns' first tiles at
/// `SK_T_PTR`, their pairs at `ST_PAIR_PTR`), each next block the one not
/// yet numbered whose tile with the last block has the most pairs. Forming
/// S by its columns in this numbering, the columns that run together read
/// the same rows of W, which stay in the device's cache.
///
/// The chain starts at a block of fewest tiles off the diagonal. When the
/// last block has no neighbour left, it goes on from the latest block that
/// has one, and when no block has, from the next block of fewest tiles (a
/// part of S not connected to the rest). A hub, a block with more than
/// [`HUB_DEGREE`] times the median tiles of the blocks that have any (a
/// camera shared by every image), is left out of the chain and numbered
/// last: it shares the most pairs with every block. Ties go to the lower
/// index.
fn locality_numbering(words: &[u32], nt: usize, nk: usize) -> Vec<u32> {
    let rows = &words[words[ST_A] as usize..][..nt];
    let col = &words[words[SK_T_PTR] as usize..][..nk + 1];
    let pair_ptr = &words[words[ST_PAIR_PTR] as usize..][..nt + 1];
    // each tile off the diagonal as (row, column, pairs)
    let edges = || (0..nk).flat_map(move |b| (col[b] as usize..col[b + 1] as usize).map(move |t| (rows[t] as usize, b, pair_ptr[t + 1] - pair_ptr[t]))).filter(|&(a, b, _)| a != b);
    let mut deg = vec![0u32; nk];
    for (a, b, _) in edges() {
        deg[a] += 1;
        deg[b] += 1;
    }
    let mut sorted: Vec<u32> = deg.iter().copied().filter(|&d| d != 0).collect();
    sorted.sort_unstable();
    let bound = sorted.get(sorted.len() / 2).map_or(0, |&d| d as u64 * HUB_DEGREE);
    let hub: Vec<bool> = deg.iter().map(|&d| d as u64 > bound).collect();
    // the chain's starts: the blocks by tiles, fewest first
    let mut by_deg: Vec<u32> = (0..nk as u32).collect();
    by_deg.sort_unstable_by_key(|&k| (deg[k as usize], k));
    // each block's neighbours that are not hubs, with the pairs they share
    let mut ptr = vec![0usize; nk + 1];
    for (a, b, _) in edges().filter(|&(a, b, _)| !hub[a] && !hub[b]) {
        ptr[a + 1] += 1;
        ptr[b + 1] += 1;
    }
    for k in 0..nk {
        ptr[k + 1] += ptr[k];
    }
    let mut adj = vec![(0u32, 0u32); ptr[nk]];
    let mut fill = ptr.clone();
    for (a, b, w) in edges().filter(|&(a, b, _)| !hub[a] && !hub[b]) {
        adj[fill[a]] = (b as u32, w);
        fill[a] += 1;
        adj[fill[b]] = (a as u32, w);
        fill[b] += 1;
    }
    drop(fill);
    let mut seen = hub.clone();
    // the neighbour not numbered yet sharing the most pairs with block k
    let strongest = |k: u32, seen: &[bool]| {
        let mut best: Option<(u32, u32)> = None;
        for &(v, w) in &adj[ptr[k as usize]..ptr[k as usize + 1]] {
            if !seen[v as usize] && best.is_none_or(|(bv, bw)| w > bw || (w == bw && v < bv)) {
                best = Some((v, w));
            }
        }
        best.map(|b| b.0)
    };
    let mut order: Vec<u32> = Vec::with_capacity(nk);
    // the numbered blocks that may have neighbours left, latest last
    let mut open: Vec<u32> = Vec::new();
    let mut starts = by_deg.iter().copied();
    let mut next = starts.find(|&s| !seen[s as usize]);
    while let Some(k) = next {
        seen[k as usize] = true;
        order.push(k);
        open.push(k);
        next = None;
        while let Some(&last) = open.last() {
            next = strongest(last, &seen);
            if next.is_some() {
                break;
            }
            open.pop();
        }
        if next.is_none() {
            next = starts.find(|&s| !seen[s as usize]);
        }
    }
    order.extend((0..nk as u32).filter(|&k| hub[k as usize]));
    let mut num = vec![0u32; nk];
    for (i, &k) in order.iter().enumerate() {
        num[k as usize] = i as u32;
    }
    num
}

/// The order to run blocks of `time` steps each in, on a device that runs
/// `at_once` of them at once, so that the launch does not wait for a long
/// block at its end. Returns the blocks' indices.
///
/// From the last block back, a block stays in place when its time times
/// `at_once` is at most the steps of the blocks that stay after it plus
/// 1/[`TILE_END_PART`] of all blocks' steps. The others are taken out and
/// put first, the longest first (blocks of one time in their order).
///
/// With few steps in all every block is taken out: the order is by time.
/// With many, the blocks keep their order but for long ones near the end.
///
/// ```ignore
/// // 664 steps: a block of up to 10 / at_once steps may end the launch
/// let mut time = vec![1; 600];
/// time.push(64);
/// // the long last block goes first, the others stay
/// assert_eq!(long_blocks_first(&time, 8)[..3], [600, 0, 1]);
/// // 14 steps in all: by time
/// assert_eq!(long_blocks_first(&[1, 1, 10, 1, 1], 2), [2, 0, 1, 3, 4]);
/// ```
fn long_blocks_first(time: &[u32], at_once: u32) -> Vec<usize> {
    // the steps of the blocks that stay after a block, from a start that
    // lets a block of a small part of the launch's time end it
    let mut after = time.iter().map(|&t| t as u64).sum::<u64>() / TILE_END_PART;
    let mut first: Vec<usize> = Vec::new();
    let mut moved = vec![false; time.len()];
    for i in (0..time.len()).rev() {
        if time[i] as u64 * at_once as u64 > after {
            first.push(i);
            moved[i] = true;
        } else {
            after += time[i] as u64;
        }
    }
    first.sort_by_key(|&i| (std::cmp::Reverse(time[i]), i));
    first.extend((0..time.len()).filter(|&i| !moved[i]));
    first
}

/// The entries of a tile of S per lane of `k_schur_tiles`, at most, for
/// kept blocks of at most `kw_max` columns, `groups` groups of a unit of
/// `lanes` lanes.
fn tile_acc(kw_max: usize, lanes: u32, groups: u32) -> usize {
    (kw_max * kw_max).div_ceil((lanes / groups) as usize)
}

/// The block widths `k_schur_tiles` is compiled for: the kept and the
/// eliminated blocks' rounded up (`KW`, `EW`), the widest of each, and a
/// unit's lanes.
struct TileWidths {
    kw_cap: usize,
    ew_cap: usize,
    kw_max: usize,
    ew_max: usize,
    lanes: u32,
    /// Bytes of a value as the reduction computes: 8 in the wide scalar
    /// (f64 or df32), 4 in f32 ([`GpuSchurParams::f32_reduction`]).
    elem: usize,
}

/// `k_schur_tiles`' shared memory a block, in bytes, at `warps` units of
/// `groups` lane groups: the groups' W_oa and C_ob (`KW x EW` each) and the
/// units' sums of a split tile, `elem` bytes each.
///
/// Kept blocks of 9 columns, eliminated of 3 (`KW` 16, `EW` 4), on 32
/// lanes, 1 unit of 1 group, in the wide scalar: 8 (2 x 64 + 3 x 32) = 1792.
fn tiles_shared_bytes(w: &TileWidths, warps: u32, groups: u32) -> usize {
    let unit = 2 * groups as usize * w.kw_cap * w.ew_cap + tile_acc(w.kw_max, w.lanes, groups) * (w.lanes / groups) as usize;
    w.elem * warps as usize * unit
}

/// The fewest pairs a step of a unit whose lanes are rows takes, for values
/// of `elem` bytes: with fewer the tiles are summed by entries. Measured on
/// an NVIDIA GPU with 9 x 9 tiles, 3 pairs a step on 32 lanes: `k_schur_tiles`
/// takes half the time of the entries' form in f32, 10% more in f64.
fn min_row_pairs(elem: usize) -> usize {
    if elem == 4 { 3 } else { 4 }
}

/// The tile kernels' shapes with a lane a row ([`GpuSchurParams::row_lanes`],
/// the kernels' `sum_rows`).
struct RowTiles {
    /// The pairs a unit takes a step, `kw_max` lanes each.
    pairs: usize,
    /// The values from one pair's rows of W in shared memory to the next
    /// pair's: a tile side's, rounded up to four (in f32 the 16 bytes AMD's
    /// widest shared memory load is aligned to).
    stride: usize,
    /// A unit's values in shared memory: the larger of what its lane groups
    /// take (tiles summed by entries), its pairs' rows, and its pairs' sums.
    unit_values: usize,
    /// The kernels' shared memory a block, in bytes.
    shared_bytes: u32,
}

impl RowTiles {
    /// The shapes for blocks of the widths `w` on `warps` units a block of
    /// `groups` lane groups; `None` where a step would take fewer than
    /// [`min_row_pairs`] pairs or the shared memory is over `limit` bytes.
    ///
    /// ```ignore
    /// // cameras of 6 columns, points of 3, f32, 64 lanes: 10 pairs a step
    /// // on 60 lanes, 18 values a side, 36 a pair's sum
    /// let r = RowTiles::new(&w, 1, 1, 65536).unwrap();
    /// assert_eq!((r.pairs, r.stride, r.unit_values), (10, 20, 360));
    /// ```
    fn new(w: &TileWidths, warps: u32, groups: u32, limit: u32) -> Option<Self> {
        let pairs = w.lanes as usize / w.kw_max.max(1);
        let stride = (w.kw_max * w.ew_max).next_multiple_of(4);
        let unit_values = (2 * groups as usize * w.kw_cap * w.ew_cap).max(pairs * stride).max(pairs * w.kw_max * w.kw_max);
        let sums = tile_acc(w.kw_max, w.lanes, groups) * (w.lanes / groups) as usize;
        let bytes = w.elem * warps as usize * (unit_values + sums);
        (pairs >= min_row_pairs(w.elem) && bytes <= limit as usize).then_some(RowTiles { pairs, stride, unit_values, shared_bytes: bytes as u32 })
    }
}

/// Whether one group of one warp can reduce these tiles. The default
/// schedule can shrink to this size before the layout becomes unusable.
pub fn tiles_fit(kept: usize, eliminated: usize, warp: u32, elem: usize, shared_bytes: u32) -> bool {
    if kept.max(eliminated) > WIDTHS[WIDTHS.len() - 1] {
        return false;
    }
    let widths = TileWidths {
        kw_max: kept, ew_max: eliminated, kw_cap: round_cap(kept),
        ew_cap: round_cap(eliminated), lanes: warp.max(PLANE), elem,
    };
    tiles_shared_bytes(&widths, 1, 1) <= shared_bytes as usize
}

/// The units per block and lane groups of `k_schur_tiles` that fit
/// `limit` bytes of shared memory, and its bytes: `want` lowered, the units
/// first, then the groups (halved, staying 1, 2, 4 or 8), where it is the
/// default; [`GpuError::Limit`] where a value set (`set`: the units', the
/// groups') does not fit, or one unit of one group does not.
fn fit_tiles(w: &TileWidths, want: (u32, u32), set: (bool, bool), limit: u32) -> Result<(u32, u32, u32), GpuError> {
    let (mut warps, mut groups) = want;
    assert!(warps >= 1, "tile_warps {warps} is at least 1");
    assert!(matches!(groups, 1 | 2 | 4 | 8), "tile_groups {groups} is 1, 2, 4 or 8");
    let fits = |warps, groups| tiles_shared_bytes(w, warps, groups) <= limit as usize;
    while !fits(warps, groups) && !set.0 && warps > 1 {
        warps -= 1;
    }
    while !fits(warps, groups) && !set.1 && groups > 1 {
        groups /= 2;
    }
    let bytes = tiles_shared_bytes(w, warps, groups);
    if bytes > limit as usize {
        let what = match set {
            (true, _) | (_, true) => format!("GpuSchurParams' tile_warps {warps} and tile_groups {groups}"),
            _ => "one unit of one lane group".to_string(),
        };
        return Err(GpuError::Limit(format!(
            "the forming of S (k_schur_tiles) takes {bytes} bytes of shared memory for kept blocks of {} and eliminated blocks of {} columns at {what}, the device {limit}",
            w.kw_max, w.ew_max
        )));
    }
    Ok((warps, groups, bytes as u32))
}

/// [`tile_groups`] picks two lane groups per unit when they issue fewer
/// products than one by more than this share.
const TWO_GROUPS_SAVING: f64 = 0.1;

/// The lane groups per unit of `k_schur_tiles`
/// ([`GpuSchurParams::tile_groups`]) for `plans`, each the words of a plan
/// and its tiles, on units of `lanes` lanes: two when they issue more than
/// [`TWO_GROUPS_SAVING`] fewer products than one ([`issued_products`]),
/// else one. Measured on an NVIDIA discrete and an AMD integrated GPU: on
/// SLAM's 6 x 6 tiles two groups save 24% of the products and take 20% and
/// 11% less time than one; on bundle adjustment's 9 x 9 tiles they save 2%
/// and take 3% and 15% more; four groups are slower than two on both.
fn tile_groups<'a>(plans: impl Iterator<Item = (&'a [u32], usize)> + Clone, lanes: u32) -> u32 {
    let issued = |groups| plans.clone().map(|(words, nt)| issued_products(words, nt, lanes, groups)).sum::<u64>();
    let (one, two) = (issued(1), issued(2));
    if (two as f64) < (1.0 - TWO_GROUPS_SAVING) * one as f64 { 2 } else { 1 }
}

/// Whether every tile with pairs can be summed by rows
/// ([`GpuSchurParams::row_lanes`]) in the plan `words` of `nk` kept blocks:
/// each kept block's observers have one size (`SK_PAIR_DIMS`), of the widest
/// eliminated block's `ew_max` columns.
fn rows_only(words: &[u32], nk: usize, ew_max: usize) -> bool {
    let dims = &words[words[SK_PAIR_DIMS] as usize..][..nk];
    // no columns: a kept block without observers, so without pairs
    dims.iter().all(|&d| d & PAIR_MIXED == 0 && matches!((d >> 8) as usize & 0xff, we if we == 0 || we == ew_max))
}

/// The products `k_schur_tiles` issues over the plan's `nt` tiles
/// (`words`) with `groups` groups of a unit of `lanes` lanes, per column of
/// the pairs' eliminated blocks: per tile, its pairs over the groups times
/// its entries over a group's lanes, both rounded up.
///
/// A 6 x 6 tile of 4 pairs on 32 lanes: 2 x 3 with 2 groups against 4 x 2
/// with one; of 1 pair, 1 x 3 against 1 x 2.
fn issued_products(words: &[u32], nt: usize, lanes: u32, groups: u32) -> u64 {
    let at = |slot: usize| &words[words[slot] as usize..][..nt];
    let (a, b) = (at(ST_A), at(ST_B));
    let ptr = &words[words[ST_PAIR_PTR] as usize..][..nt + 1];
    let group_lanes = (lanes / groups) as u64;
    (0..nt)
        .map(|t| {
            let (rows, cols) = tile_dims(words, t);
            let (r, c) = (rows as u64, cols as u64);
            let entries = if a[t] == b[t] { r * (r + 1) / 2 } else { r * c };
            ((ptr[t + 1] - ptr[t]) as u64).div_ceil(groups as u64) * entries.div_ceil(group_lanes)
        })
        .sum()
}

/// The `#define`s of `schur.cpp`: the block sizes, the width classes, and
/// the plan header's and the status's slots of [`crate::schur`].
fn defines(p: &SchurPlan, lanes: u32, tile_warps: u32, tile_groups: u32, root_w: bool, rows: Option<&RowTiles>) -> String {
    let mut s = String::new();
    define_u32s(
        &mut s,
        &[
            ("THREADS", THREADS as usize),
            ("TILE_LANES", lanes as usize),
            ("TILE_WARPS", tile_warps as usize),
            ("TILE_GROUPS", tile_groups as usize),
            ("ROOT_W", root_w as usize),
            ("KWX", p.kw_max),
            ("ROW_LANES", rows.is_some() as usize),
            ("ROW_PAIRS", rows.map_or(0, |r| r.pairs)),
            ("ROW_STRIDE", rows.map_or(0, |r| r.stride)),
            ("UNIT_VALUES", rows.map_or(0, |r| r.unit_values)),
            ("EWX", p.ew_max),
            ("EW", p.ew_cap),
            ("KW", p.kw_cap),
            ("ACC", tile_acc(p.kw_max, lanes, tile_groups)),
            ("SHEADER", SHEADER),
            ("SE", SE),
            ("SE_REC", SE_REC),
            ("SE_DIAG_OFF", SE_DIAG_OFF),
            ("SE_W", SE_W),
            ("SE_ORIG_OFF", SE_ORIG_OFF),
            ("SE_OBS_PTR", SE_OBS_PTR),
            ("SE_DFAC_OFF", SE_DFAC_OFF),
            ("SE_Z_OFF", SE_Z_OFF),
            ("SO", SO),
            ("SO_REC", p.so_rec),
            ("SO_KEPT", SO_KEPT),
            ("SO_PLACE", SO_PLACE),
            ("SO_CA_OFF", SO_CA_OFF),
            ("SO_W_OFF", SO_W_OFF),
            ("ST_VAL_OFF", ST_VAL_OFF),
            ("ST_A", ST_A),
            ("ST_B", ST_B),
            ("ST_COPY_OFF", ST_COPY_OFF),
            ("ST_PAIR_PTR", ST_PAIR_PTR),
            ("SK_T_PTR", SK_T_PTR),
            ("SE_PAIR_PTR", SE_PAIR_PTR),
            ("SK_PAIR_DIMS", SK_PAIR_DIMS),
            ("SK_W_OFF", SK_W_OFF),
            ("SO_ELIM", SO_ELIM),
            ("OBS_STEP", OBS_STEP),
            ("PAIR_MIXED", PAIR_MIXED as usize),
            ("PAIR_SHORT", PAIR_SHORT as usize),
            ("PX_W_OFF", PX_W_OFF),
            ("PX_C_OFF", PX_C_OFF),
            ("PX_DIMS", PX_DIMS),
            ("KO_REC", KO_REC),
            ("KO_DIMS", KO_DIMS),
            ("KO_C_OFF", KO_C_OFF),
            ("KO_Z_OFF", KO_Z_OFF),
            ("KT_REC", KT_REC),
            ("KT_VAL_OFF", KT_VAL_OFF),
            ("KT_DIMS", KT_DIMS),
            ("KT_X_OFF", KT_X_OFF),
            ("SK_OBS_PTR", SK_OBS_PTR),
            ("SK_S_OFF", SK_S_OFF),
            ("SK_ORIG_OFF", SK_ORIG_OFF),
            ("SK_W", SK_W),
            ("SB_ITEMS", SB_ITEMS),
            ("PT_REC", PT_REC),
            ("PT_TILE", PT_TILE),
            ("PT_Q0", PT_Q0),
            ("PT_Q1", PT_Q1),
            ("PT_OUT", PT_OUT),
            ("PC_REC", PC_REC),
            ("PC_TILE", PC_TILE),
            ("PC_OUT", PC_OUT),
            ("PC_PARTS", PC_PARTS),
            ("R_BNORM", ST_BNORM),
            ("R_TOL", ST_TOL),
            ("R_RNORM", ST_RNORM),
            ("F_ACTIVE", F_ACTIVE),
            ("F_STEPS", F_STEPS),
            ("F_REVERT", F_REVERT),
        ],
    );
    s
}

#[cfg(all(test, any(feature = "cuda", feature = "hip", feature = "cpu", all(feature = "metal", target_vendor = "apple"))))]
mod tests {
    use super::*;
    use crate::GpuPrecision;
    use crate::TestDevice;
    use crate::test_util::{ba_ill_conditioned, ba_like, ba_like_shared, ba_like_uniform, precisions, rel_residual, wide, wides};
    use arael_faer::schur::{SchurContext, schur_reduce, schur_symbolic};
    use arael_faer::supernodal::{SupernodalParams, SupernodalSymbolic, nd_block_order};

    type Matrix = arael_faer::bsc::SparseBlockColMat<SparseIndex, f64>;
    type Matrix32 = arael_faer::bsc::SparseBlockColMat<SparseIndex, f32>;

    pub(super) fn device() -> Arc<TestDevice> {
        Arc::new(TestDevice::new(0).unwrap())
    }

    pub(super) fn err_max(a: &[f64], b: &[f64]) -> f64 {
        let m = b.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        a.iter().zip(b).fold(0.0f64, |e, (x, y)| e.max((x - y).abs())) / m
    }

    /// Unset, the forming of S takes 4 units a block on a discrete GPU, 8 on
    /// an Apple GPU, 1 on another integrated GPU and on the CPU device; set,
    /// the value set on every device.
    #[test]
    fn the_tile_warps_are_the_devices_unless_set() {
        let arch = |vendor, integrated| crate::Arch {
            name: String::new(),
            vendor,
            target: String::new(),
            warp: 32,
            shared_bytes: 32768,
            multiprocessors: 10,
            has_f64: true,
            flushes_subnormals: false,
            integrated,
        };
        use crate::Vendor::{Amd, Apple, Cpu, Nvidia};
        let devices = [arch(Nvidia, false), arch(Apple, true), arch(Amd, true), arch(Cpu, true)];
        let unset = GpuSchurParams::default();
        assert_eq!(devices.each_ref().map(|a| unset.tile_warps_on(a)), [4, 8, 1, 1]);
        let set = GpuSchurParams { tile_warps: Some(2), ..unset };
        assert_eq!(devices.each_ref().map(|a| set.tile_warps_on(a)), [2; 4]);
        // the tiles' order: by columns on a discrete and on an Apple GPU, by
        // pairs on the others, unless set
        use TileOrder::{Columns, Pairs};
        assert_eq!(devices.each_ref().map(|a| unset.tile_order_on(a)), [Columns, Columns, Pairs, Pairs]);
        let set = GpuSchurParams { tile_order: Some(Columns), ..unset };
        assert_eq!(devices.each_ref().map(|a| set.tile_order_on(a)), [Columns; 4]);
        // S from W alone: where tiles are summed by rows and on an
        // integrated AMD GPU, unless set
        assert_eq!(devices.each_ref().map(|a| unset.root_w_on(a, false)), [false, false, true, false]);
        assert_eq!(devices.each_ref().map(|a| unset.root_w_on(a, true)), [true; 4]);
        assert!(!unset.root_w_on(&arch(Amd, false), false));
        for on in [false, true] {
            let set = GpuSchurParams { root_w: Some(on), ..unset };
            for by_rows in [false, true] {
                assert_eq!(devices.each_ref().map(|a| set.root_w_on(a, by_rows)), [on; 4]);
            }
        }
    }

    /// The ways S is formed: from W and H, from W alone
    /// ([`GpuSchurParams::root_w`]), and from W alone with a lane a row
    /// ([`GpuSchurParams::row_lanes`]).
    pub(super) fn forms() -> [GpuSchurParams; 3] {
        [(false, false), (true, false), (true, true)].map(|(r, l)| GpuSchurParams { root_w: Some(r), row_lanes: l, ..Default::default() })
    }

    /// The wide scalars `dev` computes in, each with every form of S.
    pub(super) fn wides_and_forms(dev: &TestDevice) -> Vec<(Wide, GpuSchurParams)> {
        wides(dev).into_iter().flat_map(|w| forms().map(|f| (w, f))).collect()
    }

    /// The factor scalars `dev` computes in, each with its refinement and
    /// the residual a solve reaches: f64 unrefined, f32 refined.
    pub(super) fn solve_settings(dev: &TestDevice) -> Vec<(GpuPrecision, Option<(usize, f64)>, f64)> {
        precisions(dev)
            .into_iter()
            .map(|p| match p {
                GpuPrecision::F64 => (p, None, 1e-10),
                GpuPrecision::F32 => (p, Some((4usize, 1e-10f64)), 1e-8),
            })
            .collect()
    }

    pub(super) fn factor(dev: &Arc<TestDevice>, precision: GpuPrecision, sn: &SupernodalSymbolic, s: &SymbolicSparseBlockColMat<SparseIndex>, wide: Wide) -> GpuFactor<TestDevice> {
        GpuFactor::new(dev, precision, sn, s, &Default::default(), wide).unwrap()
    }

    /// A BA-like system, its Schur symbolic and the supernodal analysis of S.
    pub(super) fn setup(np: usize, nl: usize, seed: u64) -> (Matrix, Vec<f64>, Vec<f64>, Vec<usize>, SchurSymbolic<SparseIndex>, SupernodalSymbolic) {
        let (h, dense, rhs, elim) = ba_like(np, nl, seed);
        let sym = schur_symbolic(h.symbolic(), &elim).unwrap();
        let order = nd_block_order(&sym.s);
        let sn = SupernodalSymbolic::new(&sym.s, Some(&order), &SupernodalParams::default()).unwrap();
        (h, dense, rhs, elim, sym, sn)
    }

    #[test]
    fn the_reduction_matches_the_cpu() {
        for wide in wides(&*device()) {
            the_reduction_matches_the_cpu_in(wide);
        }
    }

    /// The forming of S fits the shared memory: its default units per block
    /// lowered first, then its lane groups; a value set that does not fit,
    /// or one unit of one group that does not, is a limit error.
    #[test]
    fn the_tiles_fit_the_shared_memory_or_say_why_not() {
        assert!(tiles_fit(9, 3, 32, 8, 1792));
        assert!(!tiles_fit(9, 3, 32, 8, 1791));
        assert!(tiles_fit(64, 3, 32, 8, 65536));
        assert!(!tiles_fit(65, 3, 32, 8, u32::MAX));
        assert!(!tiles_fit(8, 65, 32, 8, u32::MAX));
        let ba = TileWidths { kw_cap: 16, ew_cap: 4, kw_max: 9, ew_max: 3, lanes: 32, elem: 8 };
        assert_eq!(tiles_shared_bytes(&ba, 1, 1), 1792);
        // f32 products: half
        assert_eq!(tiles_shared_bytes(&TileWidths { elem: 4, ..ba }, 1, 1), 896);
        let b = |w: &TileWidths, warps, groups| tiles_shared_bytes(w, warps, groups) as u32;
        assert_eq!(fit_tiles(&ba, (4, 2), (false, false), 32 * 1024).unwrap(), (4, 2, b(&ba, 4, 2)), "fits as wanted");
        // kept blocks of 20 columns, eliminated of 32: a unit of two groups
        // over 32 KB, of one under it
        let wide = TileWidths { kw_cap: 32, ew_cap: 32, kw_max: 20, ew_max: 20, lanes: 32, elem: 8 };
        assert!(b(&wide, 1, 2) > 32 * 1024 && b(&wide, 1, 1) < 32 * 1024);
        assert_eq!(fit_tiles(&wide, (4, 2), (false, false), 32 * 1024).unwrap(), (1, 1, b(&wide, 1, 1)), "units, then groups");
        assert_eq!(fit_tiles(&wide, (4, 2), (false, false), 48 * 1024).unwrap(), (1, 2, b(&wide, 1, 2)), "units alone");
        assert_eq!(fit_tiles(&wide, (2, 2), (false, false), 100 * 1024).unwrap(), (2, 2, b(&wide, 2, 2)));
        // set values are not lowered
        let e = fit_tiles(&wide, (4, 2), (true, false), 48 * 1024).unwrap_err();
        assert!(matches!(&e, GpuError::Limit(m) if m.contains("tile_warps 4 and tile_groups 1")), "{e}");
        let e = fit_tiles(&wide, (4, 2), (false, true), 32 * 1024).unwrap_err();
        assert!(matches!(&e, GpuError::Limit(m) if m.contains("tile_warps 1 and tile_groups 2")), "{e}");
        // blocks of 40 columns: one unit of one group over 64 KB
        let widest = TileWidths { kw_cap: 64, ew_cap: 64, kw_max: 40, ew_max: 40, lanes: 32, elem: 8 };
        let e = fit_tiles(&widest, (1, 1), (false, false), 64 * 1024).unwrap_err();
        assert!(
            matches!(&e, GpuError::Limit(m) if m.contains("one unit of one lane group") && m.contains("kept blocks of 40 and eliminated blocks of 40 columns")),
            "{e}"
        );
    }

    /// The shapes of tiles summed by rows: the pairs a step, the shared
    /// memory of the largest of its three uses, and none where a step would
    /// take under four pairs or the shared memory is not there.
    #[test]
    fn rows_take_as_many_pairs_as_the_lanes_hold() {
        let ba = TileWidths { kw_cap: 8, ew_cap: 4, kw_max: 6, ew_max: 3, lanes: 64, elem: 4 };
        let shape = |w: &TileWidths, warps, groups| RowTiles::new(w, warps, groups, 65536).map(|r| (r.pairs, r.stride, r.unit_values, r.shared_bytes));
        // 10 pairs' sums of 36 values, and 64 of a split tile's
        assert_eq!(shape(&ba, 1, 1), Some((10, 20, 360, 4 * (360 + 64))));
        assert_eq!(shape(&TileWidths { elem: 8, ..ba }, 4, 1), Some((10, 20, 360, 8 * 4 * (360 + 64))));
        assert_eq!(shape(&TileWidths { lanes: 32, ..ba }, 1, 1), Some((5, 20, 180, 4 * (180 + 64))));
        // the lane groups' share is the largest: 8 groups of 2 x 8 x 4
        assert_eq!(shape(&ba, 1, 8).unwrap().2, 512);
        // a pair's rows are the largest: kept blocks narrower than eliminated
        assert_eq!(shape(&TileWidths { kw_cap: 4, ew_cap: 16, kw_max: 2, ew_max: 13, ..ba }, 1, 1), Some((32, 28, 896, 4 * (896 + 64))));
        // 9 columns: 7 pairs on 64 lanes, 3 on 32, enough in f32 alone
        let bal = TileWidths { kw_cap: 16, kw_max: 9, ..ba };
        assert_eq!(shape(&bal, 1, 2).unwrap().0, 7);
        assert_eq!(shape(&TileWidths { lanes: 32, ..bal }, 1, 1).unwrap().0, 3);
        assert_eq!(shape(&TileWidths { lanes: 32, elem: 8, ..bal }, 1, 1), None);
        // 12 columns: 2 pairs on 32 lanes
        assert_eq!(shape(&TileWidths { lanes: 32, kw_max: 12, ..bal }, 1, 1), None);
        // Apple's 8 units a block in its 32 KB, df32: 6 columns
        assert!(RowTiles::new(&TileWidths { lanes: 32, elem: 8, ..ba }, 8, 2, 32 * 1024).is_some());
        assert!(RowTiles::new(&ba, 1, 1, 4 * 424).is_some() && RowTiles::new(&ba, 1, 1, 4 * 424 - 1).is_none());
    }

    /// A checkerboard grid of `k x k` blocks (`k` odd), the even blocks `ew`
    /// columns wide and eliminated, the odd ones `kw` wide and kept: no two
    /// eliminated blocks touch.
    fn checkerboard(k: usize, ew: usize, kw: usize) -> (Matrix, Vec<f64>, SchurSymbolic<SparseIndex>) {
        assert!(k % 2 == 1, "an odd side keeps the block index's parity the cell's");
        let (h, _, rhs) = crate::test_util::grid_spd(k, &[ew, kw], 7);
        let elim: Vec<usize> = (0..k * k).step_by(2).collect();
        let sym = schur_symbolic(h.symbolic(), &elim).unwrap();
        (h, rhs, sym)
    }

    /// Kept blocks of 20 columns against eliminated ones of 10 (`KW` 32,
    /// `EW` 16) reduce as the CPU does, in the shared memory the device
    /// has; units per block set past it are a limit error.
    #[test]
    fn wide_blocks_reduce_in_the_shared_memory_the_device_has() {
        let (h, rhs, sym) = checkerboard(5, 10, 20);
        let mut s_cpu = sym.alloc_s::<f64>();
        let mut rhs_cpu = vec![0.0f64; sym.kept_size()];
        schur_reduce(&sym, &h, &rhs, &mut SchurContext::new(), &mut s_cpu, &mut rhs_cpu).unwrap();
        let dev = device();
        let limit = dev.arch().shared_bytes;
        for wide in wides(&*dev) {
            let mut g = GpuSchur::new(&dev, &sym, h.symbolic(), wide).unwrap();
            assert!(g.tile_shared <= limit, "{} bytes, the device {limit}", g.tile_shared);
            g.reduce(h.vals(), &rhs).unwrap();
            let es = err_max(&g.download().unwrap().0, s_cpu.vals());
            assert!(es < 1e-12, "{wide:?}, {} units of {} groups: S err/max {es}", g.tile_warps(), g.tile_groups());
        }
        let w = TileWidths { kw_cap: 32, ew_cap: 16, kw_max: 20, ew_max: 10, lanes: dev.arch().warp.max(PLANE), elem: 8 };
        if w.lanes == dev.arch().warp {
            let warps = limit / tiles_shared_bytes(&w, 1, 1) as u32 + 1;
            let params = GpuSchurParams { tile_warps: Some(warps), tile_groups: Some(1), ..Default::default() };
            let e = GpuSchur::with_params(&dev, &sym, h.symbolic(), wide(&*dev), &params).err().expect("a limit error");
            assert!(matches!(&e, GpuError::Limit(m) if m.contains(&format!("tile_warps {warps}"))), "{e}");
        }
    }

    /// Blocks of 40 columns (`KW` and `EW` 64): one unit of one group takes
    /// 78336 bytes, a limit error on a device with less shared memory (a
    /// Metal GPU, the CPU device), else a reduction as the CPU's.
    #[test]
    fn the_widest_blocks_reduce_or_are_a_limit_error() {
        let (h, rhs, sym) = checkerboard(3, 40, 40);
        let dev = device();
        let w = TileWidths { kw_cap: 64, ew_cap: 64, kw_max: 40, ew_max: 40, lanes: dev.arch().warp.max(PLANE), elem: 8 };
        let need = tiles_shared_bytes(&w, 1, 1);
        match GpuSchur::new(&dev, &sym, h.symbolic(), wide(&*dev)) {
            Err(GpuError::Limit(m)) => assert!(need > dev.arch().shared_bytes as usize, "{m}"),
            Err(e) => panic!("{e}"),
            Ok(mut g) => {
                assert!(need <= dev.arch().shared_bytes as usize);
                let mut s_cpu = sym.alloc_s::<f64>();
                let mut rhs_cpu = vec![0.0f64; sym.kept_size()];
                schur_reduce(&sym, &h, &rhs, &mut SchurContext::new(), &mut s_cpu, &mut rhs_cpu).unwrap();
                g.reduce(h.vals(), &rhs).unwrap();
                let es = err_max(&g.download().unwrap().0, s_cpu.vals());
                assert!(es < 1e-12, "S err/max {es}");
            }
        }
    }

    fn the_reduction_matches_the_cpu_in(wide: Wide) {
        let (h, _, rhs, elim) = ba_like(40, 300, 5);
        let sym = schur_symbolic(h.symbolic(), &elim).unwrap();
        let mut s_cpu = sym.alloc_s::<f64>();
        let mut rhs_cpu = vec![0.0f64; sym.kept_size()];
        let mut ctx = SchurContext::new();
        schur_reduce(&sym, &h, &rhs, &mut ctx, &mut s_cpu, &mut rhs_cpu).unwrap();
        let dev = device();
        let mut g = GpuSchur::new(&dev, &sym, h.symbolic(), wide).unwrap();
        g.reduce(h.vals(), &rhs).unwrap();
        let (s_gpu, rhs_gpu) = g.download().unwrap();
        assert_eq!(s_gpu.len(), s_cpu.vals().len());
        let es = err_max(&s_gpu, s_cpu.vals());
        let er = err_max(&rhs_gpu, &rhs_cpu);
        assert!(es < 1e-12 && er < 1e-12, "S err/max {es}, rhs err/max {er}");
        assert!(sym.obs_trans().iter().any(|&t| t) && sym.obs_trans().iter().any(|&t| !t), "both tile orientations in the fixture");
        // the same from f32 inputs, widened on the host
        let (h32, r32): (Vec<f32>, Vec<f32>) = (h.vals().iter().map(|&v| v as f32).collect(), rhs.iter().map(|&v| v as f32).collect());
        g.reduce(&h32, &r32).unwrap();
        let (s32, _) = g.download().unwrap();
        let h64: Vec<f64> = h32.iter().map(|&v| v as f64).collect();
        let r64: Vec<f64> = r32.iter().map(|&v| v as f64).collect();
        g.reduce(&h64, &r64).unwrap();
        let s64 = g.download().unwrap().0;
        assert_eq!(s32, s64, "f32 inputs are their f64 twins");
        // f32 values (an f32 root's) reduced in the wide scalar: as f32
        // inputs widened, and held as f32
        let mut g32 = GpuSchur::new(&dev, &sym, h.symbolic(), Values::f32(wide)).unwrap();
        g32.reduce(&h32, &r32).unwrap();
        assert_eq!(g32.h_values().unwrap(), h64, "{wide:?}: H in f32");
        let es = err_max(&g32.download().unwrap().0, &s64);
        assert!(es < 1e-13, "{wide:?}: S from f32 values, err/max {es} against the wide inputs'");
    }

    /// The cut is half again the launch's balanced share of time: a tile
    /// alone on a block takes its pairs over the units, tiles sharing a
    /// block their largest's pairs; the share is in pairs of a whole block,
    /// between the least and the most; 0 most cuts none.
    #[test]
    fn part_size_is_half_again_the_balanced_share() {
        // a plan's words holding only the tiles' pair pointers
        let words_of = |pairs: &[u32]| {
            let mut words = vec![0u32; ST_PAIR_PTR + 1];
            words[ST_PAIR_PTR] = words.len() as u32;
            words.push(0);
            for &n in pairs {
                words.push(words.last().unwrap() + n);
            }
            words
        };
        let size_split = |pairs: &[u32], units: u32, split_pairs: u32, at_once: u32, least: u32, most: u32| part_size(&words_of(pairs), pairs.len(), units, split_pairs, at_once, least, most);
        let size = |pairs: &[u32], units: u32, at_once: u32, least: u32, most: u32| size_split(pairs, units, 128, at_once, least, most);
        // one tile of 600 pairs alone (150 steps), four of 8 on a block (8
        // steps): 79 steps a block at 2 at once, 316 pairs, cut at 474
        assert_eq!(size(&[600, 8, 8, 8, 8], 4, 2, 1, 4096), 474);
        // the tiles that share blocks, by pair count: 128 | 100 100 1 and
        // 1 1, so 128 + 1 steps
        assert_eq!(size(&[1, 100, 128, 1, 100, 1], 4, 1, 1, 4096), 129 * 4 * 3 / 2);
        // a unit a block: a tile's pairs are its steps
        assert_eq!(size(&[10, 20, 30], 1, 2, 1, 4096), 45);
        // a small reduction on a large device: the least
        assert_eq!(size(&[600, 8, 8, 8, 8], 4, 1536, 128, 4096), 128);
        // a large one: the most
        let large = vec![1000; 100_000];
        assert_eq!(size(&large, 4, 1536, 128, 4096), 4096);
        // between: 3000 tiles of 250 steps over 1536 blocks, 489 steps
        assert_eq!(size(&large[..3000], 4, 1536, 128, 4096), 489 * 4 * 3 / 2);
        // a least above the most takes the most; no most, no cut
        assert_eq!(size(&[600, 8, 8, 8, 8], 4, 1536, 512, 300), 300);
        assert_eq!(size(&large, 4, 1536, 128, 0), 0);
        // no tile alone (`split_pairs` u32::MAX, counts sized by the tiles,
        // not by it): 600 | 8 8 8 and 8, so 608 steps, 304 a block at 2 at
        // once, 1216 pairs, cut at 1824
        assert_eq!(size_split(&[600, 8, 8, 8, 8], 4, u32::MAX, 2, 1, 4096), 1824);
        assert_eq!(size_split(&large, 4, u32::MAX, 1536, 128, 4096), 4096);
    }

    /// The tiles of more than `part_pairs` pairs are cut into parts: a cut
    /// tile's parts cover its pairs once and in order, none of more than
    /// `part_pairs` pairs and no two of sizes more than one apart, their
    /// sums side by side; the other tiles' blocks hold every tile not cut
    /// and none that is. 0 cuts none.
    #[test]
    fn a_tile_of_many_pairs_is_cut_into_parts() {
        let (h, _, _, elim) = ba_like_shared(40, 300, 2, 5);
        let sym = schur_symbolic(h.symbolic(), &elim).unwrap();
        let p = SchurPlan::reduction(&sym, h.symbolic(), 1, PLAN_MIN_OBSERVERS).unwrap();
        let nt = p.nt as usize;
        let at = |slot: usize, n: usize| &p.words[p.words[slot] as usize..][..n];
        let ptr = at(ST_PAIR_PTR, nt + 1);
        let pairs = |t: usize| ptr[t + 1] - ptr[t];
        let most = (0..nt).map(pairs).max().unwrap();
        assert_eq!(most, 300, "the shared block's own tile has a pair a landmark");
        for part_pairs in [1, 2, 7, 50, 299, 300] {
            let cut = tile_parts(&p.words, nt, part_pairs).unwrap();
            let mut covered = vec![0u32; nt];
            let mut values = 0usize;
            let mut part = cut.parts.chunks(PT_REC);
            for c in cut.tiles.chunks(PC_REC) {
                let (t, n) = (c[PC_TILE] as usize, c[PC_PARTS]);
                assert!(pairs(t) > part_pairs, "tile {t} of {} pairs cut at {part_pairs}", pairs(t));
                assert_eq!(n, pairs(t).div_ceil(part_pairs), "the fewest parts");
                assert_eq!(c[PC_OUT] as usize, values, "a tile's sums follow the tile's before it");
                let mut q = 0;
                let (mut least, mut largest) = (u32::MAX, 0);
                for k in 0..n {
                    let r = part.next().expect("a part's record");
                    assert_eq!((r[PT_TILE] as usize, r[PT_Q0]), (t, q), "part {k} of tile {t} starts where the last ended");
                    assert_eq!(r[PT_OUT] as usize, values, "part {k} of tile {t}: its sums");
                    let size = r[PT_Q1] - r[PT_Q0];
                    (least, largest) = (least.min(size), largest.max(size));
                    q = r[PT_Q1];
                    let (rows, cols) = sym.s.block_dims(t);
                    values += rows * cols;
                }
                assert_eq!(q, pairs(t), "the parts end at the tile's last pair");
                assert!(least >= 1 && largest <= part_pairs && largest - least <= 1, "tile {t}: parts of {least} to {largest} pairs at {part_pairs}");
                covered[t] += 1;
            }
            assert!(part.next().is_none(), "no part without its tile");
            assert_eq!(cut.values, values);
            for units in [1, 4] {
                let mut seen = covered.clone();
                for item in tile_blocks(&p.words, nt, p.nk as usize, units, 20, part_pairs, TileOrder::Pairs, 0).chunks(units + 1) {
                    let tiles = if item[0] != 0 { &item[1..2] } else { &item[1..] };
                    tiles.iter().filter(|&&t| t != NONE).for_each(|&t| seen[t as usize] += 1);
                }
                assert!(seen.iter().all(|&c| c == 1), "at {part_pairs} pairs a part, {units} units: every tile cut or in a block, not both");
            }
            assert_eq!(cut.tiles.is_empty(), part_pairs >= most, "at {part_pairs}: the largest tile has {most} pairs");
        }
        let none = tile_parts(&p.words, nt, 0).unwrap();
        assert!(none.parts.is_empty() && none.tiles.is_empty() && none.values == 0, "0 cuts no tile");
    }

    /// A block the launch would wait for at its end goes first, the
    /// longest first; the others keep their order. Few steps in all: every
    /// block goes, and the order is by time.
    #[test]
    fn long_blocks_go_first() {
        let seq = |r: std::ops::RangeInclusive<usize>| r.collect::<Vec<usize>>();
        assert!(long_blocks_first(&[], 8).is_empty());
        // nothing at once: every block stays
        assert_eq!(long_blocks_first(&[3, 9, 1, 4], 0), [0, 1, 2, 3]);
        // few steps in all: by time, blocks of one time in their order
        assert_eq!(long_blocks_first(&[1, 1, 10, 1, 1], 2), [2, 0, 1, 3, 4]);
        assert_eq!(long_blocks_first(&[3, 9, 1, 4], 100), [1, 3, 0, 2]);
        assert_eq!(long_blocks_first(&[2, 7, 7, 2], 100), [1, 2, 0, 3]);
        // 664 steps, 8 at once: a block of one step may end the launch (8
        // against 664 / 64), one of 64 may not
        let mut time = vec![1u32; 600];
        time.push(64);
        assert_eq!(long_blocks_first(&time, 8), [vec![600], seq(0..=599)].concat(), "the long last block goes first");
        // with the short ones after it (600 steps against its 64 x 8) it stays
        let mut time = vec![64u32];
        time.extend([1; 600]);
        assert_eq!(long_blocks_first(&time, 8), seq(0..=600), "the long block stays ahead of 600 short ones");
        // a long block with 50 steps after it goes, one with 350 stays
        let time = [vec![64u32], vec![1; 300], vec![64], vec![1; 50]].concat();
        assert_eq!(long_blocks_first(&time, 2), [vec![301], seq(0..=300), seq(302..=351)].concat());
        // a block taken out is not work after another: the block of 30
        // steps has the 64 of the last after it, which goes first itself
        let mut time = vec![1u32; 2000];
        time.extend([30, 64]);
        assert_eq!(long_blocks_first(&time, 2), [vec![2001, 2000], seq(0..=1999)].concat());
    }

    /// The tiles by columns: every tile not cut is in one block, a tile of
    /// more than `split_pairs` pairs alone and the others grouped; with no
    /// block moved the split tiles are in the order of their columns, then
    /// rows, in the kept blocks' locality numbering, and with the
    /// device running blocks at once the blocks are the same, reordered as
    /// `long_blocks_first` orders their times.
    #[test]
    fn tiles_by_columns_keep_a_long_block_from_the_end() {
        let (h, _, _, elim) = ba_like_shared(40, 300, 2, 5);
        let sym = schur_symbolic(h.symbolic(), &elim).unwrap();
        let p = SchurPlan::reduction(&sym, h.symbolic(), 1, PLAN_MIN_OBSERVERS).unwrap();
        let (nt, nk) = (p.nt as usize, p.nk as usize);
        let at = |slot: usize, n: usize| &p.words[p.words[slot] as usize..][..n];
        let (ptr, ta, tb) = (at(ST_PAIR_PTR, nt + 1), at(ST_A, nt), at(ST_B, nt));
        let pairs = |t: u32| ptr[t as usize + 1] - ptr[t as usize];
        // a tile's column and row in the locality numbering
        let num = locality_numbering(&p.words, nt, nk);
        let place = |t: u32| {
            let (x, y) = (num[tb[t as usize] as usize], num[ta[t as usize] as usize]);
            (x.max(y), x.min(y))
        };
        let (units, split_pairs, part_pairs) = (4usize, 20u32, 50u32);
        let rec = units + 1;
        let plain = tile_blocks(&p.words, nt, nk, units, split_pairs, part_pairs, TileOrder::Columns, 0);
        let items: Vec<&[u32]> = plain.chunks(rec).collect();
        let mut seen = vec![0u32; nt];
        for item in &items {
            if item[0] != 0 {
                assert!(pairs(item[1]) > split_pairs && item[2..].iter().all(|&t| t == NONE), "split item {item:?}");
            }
            for &t in item[1..].iter().filter(|&&t| t != NONE) {
                assert!(item[0] != 0 || pairs(t) <= split_pairs, "tile {t} of {} pairs on one unit", pairs(t));
                seen[t as usize] += 1;
            }
        }
        for t in 0..nt as u32 {
            assert_eq!(seen[t as usize], !is_cut(pairs(t), part_pairs) as u32, "tile {t} of {} pairs", pairs(t));
        }
        let alone: Vec<(u32, u32)> = items.iter().filter(|i| i[0] != 0).map(|i| place(i[1])).collect();
        assert!(alone.len() > 50 && alone.windows(2).all(|x| x[0] < x[1]), "the split tiles by column, then row, in the numbering");
        // a group's tiles by pair count, from one column or the one before
        // it (what a column leaves of a last block goes with the next)
        let groups: Vec<&&[u32]> = items.iter().filter(|i| i[0] == 0).collect();
        assert!(groups.len() > 20);
        for g in &groups {
            let tiles: Vec<u32> = g[1..].iter().copied().filter(|&t| t != NONE).collect();
            assert!(tiles.windows(2).all(|x| pairs(x[0]) >= pairs(x[1])), "group {g:?}: by pair count");
        }
        assert!(groups[..groups.len() - 1].iter().all(|g| g[1..].iter().all(|&t| t != NONE)), "only the last group has idle units");
        // the blocks' times, and the order with blocks run at once: the
        // same blocks as `long_blocks_first` orders their times
        let time: Vec<u32> = items.iter().map(|i| if i[0] != 0 { pairs(i[1]).div_ceil(units as u32) } else { pairs(i[1]) }).collect();
        for at_once in [1u32, 8, 64, 100_000] {
            let order = long_blocks_first(&time, at_once);
            let expect: Vec<u32> = order.iter().flat_map(|&i| items[i].iter().copied()).collect();
            assert_eq!(tile_blocks(&p.words, nt, nk, units, split_pairs, part_pairs, TileOrder::Columns, at_once), expect, "at {at_once}");
            if at_once == 100_000 {
                // the fixture's steps are few against that many at once:
                // every block is taken out, and the order is by time
                assert!(order.windows(2).all(|x| time[x[0]] >= time[x[1]]), "by time");
                assert!(order.iter().enumerate().any(|(k, &i)| k != i), "a block is moved in the fixture");
            }
        }
    }

    /// The tiles reduce as the CPU in either order, by pairs and by
    /// columns, with split and grouped tiles and with tiles cut into parts,
    /// where the observers of a kept block differ in sizes and where they
    /// share them.
    #[test]
    fn tiles_in_either_order_reduce_as_the_cpu() {
        let dev = device();
        for uniform in [false, true] {
            tiles_in_either_order_reduce_as_the_cpu_on(&dev, uniform);
        }
    }

    fn tiles_in_either_order_reduce_as_the_cpu_on(dev: &Arc<TestDevice>, uniform: bool) {
        let (h, _, rhs, elim) = if uniform { ba_like_uniform(40, 300, 2, 5) } else { ba_like_shared(40, 300, 2, 5) };
        let sym = schur_symbolic(h.symbolic(), &elim).unwrap();
        let mut s_cpu = sym.alloc_s::<f64>();
        let mut rhs_cpu = vec![0.0f64; sym.kept_size()];
        schur_reduce(&sym, &h, &rhs, &mut SchurContext::new(), &mut s_cpu, &mut rhs_cpu).unwrap();
        assert_eq!(mixed_blocks(&SchurPlan::reduction(&sym, h.symbolic(), 1, PLAN_MIN_OBSERVERS).unwrap()).is_empty(), uniform);
        for wide in wides(&**dev) {
            for order in [TileOrder::Pairs, TileOrder::Columns] {
                for (warps, split_pairs, part_pairs) in [(Some(4), 128, 4096), (Some(4), 5, 0), (Some(2), 5, 40), (None, 128, 50)] {
                    let params = GpuSchurParams { tile_order: Some(order), tile_warps: warps, split_pairs, part_pairs, ..Default::default() };
                    let mut g = GpuSchur::with_params(dev, &sym, h.symbolic(), wide, &params).unwrap();
                    // the order taken is the one set, where a block has several units
                    assert_eq!(g.tile_order(), (g.tile_warps() > 1).then_some(order));
                    g.reduce(h.vals(), &rhs).unwrap();
                    let (s, r) = g.download().unwrap();
                    let (es, er) = (err_max(&s, s_cpu.vals()), err_max(&r, &rhs_cpu));
                    assert!(es < 1e-12 && er < 1e-12, "uniform {uniform}, {wide:?}, {order:?}, {warps:?} units, split at {split_pairs}, parts of {part_pairs}: S err/max {es}, rhs err/max {er}");
                }
            }
        }
    }

    /// Tiles cut into parts reduce as the CPU, and as the same tiles on one
    /// block each: a system with a kept block every landmark observes (its
    /// own tile has a pair a landmark, its tiles with the poses are 6 x 2),
    /// at parts of one pair up to parts that leave that tile alone cut, on
    /// one unit a block and on several, with one lane group and two, in
    /// every wide scalar; a solve through the cut tiles, run twice (the
    /// second replays the first's graph), solves the system.
    #[test]
    fn cut_tiles_reduce_as_the_cpu() {
        let dev = device();
        let (h, dense, rhs, elim) = ba_like_shared(40, 300, 2, 5);
        let n = h.symbolic().ncols();
        let sym = schur_symbolic(h.symbolic(), &elim).unwrap();
        let sn = SupernodalSymbolic::new(&sym.s, Some(&nd_block_order(&sym.s)), &SupernodalParams::default()).unwrap();
        let mut s_cpu = sym.alloc_s::<f64>();
        let mut rhs_cpu = vec![0.0f64; sym.kept_size()];
        schur_reduce(&sym, &h, &rhs, &mut SchurContext::new(), &mut s_cpu, &mut rhs_cpu).unwrap();
        for wide in wides(&*dev) {
            for (warps, groups, root_w) in [
                (None, None, None), (Some(1), Some(1), Some(false)), (Some(2), Some(2), Some(false)), (Some(3), Some(1), Some(false)),
                (Some(1), Some(1), Some(true)), (Some(2), Some(2), Some(true)),
            ] {
                let with = |part_pairs: u32| {
                    let params = GpuSchurParams { part_pairs, min_part_pairs: part_pairs, tile_warps: warps, tile_groups: groups, root_w, row_lanes: root_w.is_none(), ..Default::default() };
                    GpuSchur::with_params(&dev, &sym, h.symbolic(), wide, &params).unwrap()
                };
                let mut whole = with(0);
                assert_eq!(whole.cut_tiles(), (0, 0), "0 cuts no tile");
                whole.reduce(h.vals(), &rhs).unwrap();
                let s_whole = whole.download().unwrap().0;
                for part_pairs in [1, 3, 50, 299, 4096] {
                    let at = (wide, warps, groups, root_w, part_pairs);
                    let mut g = with(part_pairs);
                    match part_pairs {
                        4096 => assert_eq!(g.cut_tiles(), (0, 0), "{at:?}: no tile has that many pairs"),
                        299 => assert_eq!(g.cut_tiles(), (1, 2), "{at:?}: the shared block's tile alone, in two parts"),
                        50 => assert_eq!(g.cut_tiles(), (1, 6), "{at:?}: the shared block's tile alone, in six parts"),
                        _ => {
                            let (tiles, parts) = g.cut_tiles();
                            assert!(tiles > 100 && parts > 2 * tiles, "{at:?}: {parts} parts of {tiles} tiles");
                        }
                    }
                    g.reduce(h.vals(), &rhs).unwrap();
                    let (s, r) = g.download().unwrap();
                    let (es, er) = (err_max(&s, s_cpu.vals()), err_max(&r, &rhs_cpu));
                    assert!(es < 1e-12 && er < 1e-12, "{at:?}: against the CPU, S err/max {es}, rhs err/max {er}");
                    let ew = err_max(&s, &s_whole);
                    assert!(ew < 1e-13, "{at:?}: against the tiles on one block each, S err/max {ew}");
                    if part_pairs == 50 {
                        for (precision, refine, tol) in solve_settings(&dev) {
                            let mut f = factor(&dev, precision, &sn, &sym.s, wide);
                            let mut first = vec![0.0f64; n];
                            g.solve(&mut f, h.vals(), &rhs, refine, &mut first).unwrap();
                            let res = rel_residual(&dense, n, &first, &rhs);
                            assert!(res < tol, "{at:?}, {precision:?} factor: residual {res}");
                            let mut again = vec![0.0f64; n];
                            g.solve(&mut f, h.vals(), &rhs, refine, &mut again).unwrap();
                            let res = rel_residual(&dense, n, &again, &rhs);
                            assert!(res < tol, "{at:?}, {precision:?} factor, the graph replayed: residual {res}");
                        }
                    }
                }
            }
        }
    }

    /// Tiles summed with a lane a row reduce as the CPU: on 32 and 64
    /// lanes, on one unit a block and on several, whole, split over a
    /// block's units and cut into parts, in every wide scalar and in f32;
    /// tiles as wide as the widest kept block and narrower ones (poses of 6
    /// columns and a block of 2 or 7 that every landmark observes). Every
    /// eliminated block is 3 columns wide, so every tile takes this path.
    #[test]
    fn tiles_by_rows_reduce_as_the_cpu() {
        let dev = device();
        for shared in [2, 7] {
            let (h, _, rhs, elim) = ba_like_uniform(40, 300, shared, 5);
            let hs = h.symbolic();
            let sym = schur_symbolic(hs, &elim).unwrap();
            let mut s_cpu = sym.alloc_s::<f64>();
            let mut rhs_cpu = vec![0.0f64; sym.kept_size()];
            schur_reduce(&sym, &h, &rhs, &mut SchurContext::new(), &mut s_cpu, &mut rhs_cpu).unwrap();
            let plan = || SchurPlan::reduction(&sym, hs, 1, PLAN_MIN_OBSERVERS).unwrap();
            assert!(mixed_blocks(&plan()).is_empty() && sym.elim_w().iter().all(|&w| w == 3), "a shared block of {shared}: pairs of one width");
            for (wide, f32_reduction) in wides(&*dev).into_iter().flat_map(|w| [(w, false), (w, true)]) {
                for lanes in [32, 64].into_iter().filter(|&l| l >= dev.arch().warp) {
                    for (warps, groups, split_pairs, part_pairs) in [(1, 1, 128, 0), (1, 2, 128, 0), (4, 1, 128, 0), (4, 2, 3, 0), (1, 1, 128, 10), (3, 1, 128, 7)] {
                        // units narrower than the build's run a block alone
                        let tile_warps = (lanes == dev.arch().warp.max(PLANE)).then_some(warps);
                        let params = GpuSchurParams {
                            tile_warps, split_pairs, part_pairs, min_part_pairs: part_pairs, tile_groups: Some(groups), f32_reduction,
                            root_w: Some(true), row_lanes: true, ..Default::default()
                        };
                        let at = (shared, wide, f32_reduction, lanes, tile_warps, groups, split_pairs, part_pairs);
                        let mut g = GpuSchur::build_lanes(&dev, plan().into(), hs.val_count(), wide.into(), lanes, &params, false).unwrap();
                        // 7 columns: 4 pairs a step on 32 lanes, 9 on 64
                        assert!(g.root_w() && g.row_lanes(), "{at:?}: summed by rows");
                        assert_eq!(g.cut_tiles().0 > 0, part_pairs > 0, "{at:?}: {:?}", g.cut_tiles());
                        g.reduce(h.vals(), &rhs).unwrap();
                        let (s, r) = g.download().unwrap();
                        let (es, er) = (err_max(&s, s_cpu.vals()), err_max(&r, &rhs_cpu));
                        let tol = if f32_reduction { 2e-6 } else { 1e-12 };
                        assert!(es < tol && er < tol, "{at:?}: S err/max {es}, rhs err/max {er}");
                    }
                }
            }
        }
        // nothing eliminated: no pairs to sum
        let (h, _, _, _) = ba_like_uniform(6, 20, 2, 5);
        let rows = GpuSchurParams { root_w: Some(true), row_lanes: true, ..Default::default() };
        assert!(!GpuSchur::whole_with_params(&dev, h.symbolic(), wide(&*dev), &rows).unwrap().row_lanes());
        // asked for without W's root form: summed by entries
        let (h, _, sym) = checkerboard(3, 3, 6);
        let params = GpuSchurParams { root_w: Some(false), row_lanes: true, ..Default::default() };
        assert!(!GpuSchur::with_params(&dev, &sym, h.symbolic(), wide(&*dev), &params).unwrap().row_lanes());
    }

    /// The f32 reduction's cut tiles hold f32 values, the exact reduction's
    /// to single precision.
    #[test]
    fn cut_tiles_reduce_in_f32() {
        let dev = device();
        let (h, _, rhs, elim) = ba_like_shared(40, 300, 2, 5);
        let sym = schur_symbolic(h.symbolic(), &elim).unwrap();
        let h32: Vec<f32> = h.vals().iter().map(|&v| v as f32).collect();
        let r32: Vec<f32> = rhs.iter().map(|&v| v as f32).collect();
        let h64 = Matrix::new(h.symbolic().clone(), h32.iter().map(|&v| v as f64).collect());
        let r64: Vec<f64> = r32.iter().map(|&v| v as f64).collect();
        let mut s_exact = sym.alloc_s::<f64>();
        let mut rhs_exact = vec![0.0f64; sym.kept_size()];
        schur_reduce(&sym, &h64, &r64, &mut SchurContext::new(), &mut s_exact, &mut rhs_exact).unwrap();
        for values in wides(&*dev).into_iter().flat_map(|w| [Values::from(w), Values::f32(w)]) {
            for (part_pairs, groups, root_w) in [(1, 1, Some(false)), (3, 2, Some(false)), (50, 1, Some(false)), (50, 2, Some(false)), (3, 2, Some(true)), (50, 1, Some(true))] {
                let params = GpuSchurParams { f32_reduction: true, part_pairs, min_part_pairs: part_pairs, tile_groups: Some(groups), root_w, row_lanes: false, ..Default::default() };
                let mut g = GpuSchur::with_params(&dev, &sym, h.symbolic(), values, &params).unwrap();
                assert!(g.cut_tiles().0 > 0, "a cut tile in the fixture");
                g.reduce(&h32, &r32).unwrap();
                let (s, r) = g.download().unwrap();
                let at = (values, part_pairs, groups, root_w);
                assert!(s.iter().chain(&r).all(|&v| v as f32 as f64 == v), "{at:?}: S and the right-hand side hold f32 values");
                let (es, er) = (err_max(&s, s_exact.vals()), err_max(&r, &rhs_exact));
                assert!(es < 1e-6 && er < 1e-6, "{at:?}: against the exact reduction, S err/max {es}, rhs err/max {er}");
            }
        }
    }

    /// Point blocks of condition numbers near 1e8, a direction of each
    /// almost unobserved (as for a point seen along nearly parallel rays)
    /// and bounded by the damping: S and the reduced right-hand side are
    /// the CPU's, and the back-substitution's points solve their rows, to
    /// the wide scalar's rounding.
    #[test]
    fn ill_conditioned_point_blocks_reduce_and_solve_as_on_the_cpu() {
        let dev = device();
        let (h, rhs, elim) = ba_ill_conditioned(30, 200, 1e-8, 1e-8, 3);
        let hs = h.symbolic();
        let sym = schur_symbolic(hs, &elim).unwrap();
        let sn = SupernodalSymbolic::new(&sym.s, Some(&nd_block_order(&sym.s)), &SupernodalParams::default()).unwrap();
        let mut s_cpu = sym.alloc_s::<f64>();
        let mut rhs_cpu = vec![0.0f64; sym.kept_size()];
        schur_reduce(&sym, &h, &rhs, &mut SchurContext::new(), &mut s_cpu, &mut rhs_cpu).unwrap();
        for (wide, form) in wides_and_forms(&dev) {
            // multiplying by D's rounded inverse: 1e-9 in f64, 1e-7 in df32
            let tol = if wide == Wide::F64 { 1e-14 } else { 1e-12 };
            let mut g = GpuSchur::with_params(&dev, &sym, hs, wide, &form).unwrap();
            g.reduce(h.vals(), &rhs).unwrap();
            let (s, r) = g.download().unwrap();
            let (es, er) = (err_max(&s, s_cpu.vals()), err_max(&r, &rhs_cpu));
            let (precision, refine, _) = solve_settings(&dev)[0];
            let mut f = factor(&dev, precision, &sn, &sym.s, wide);
            let mut delta = vec![0.0f64; hs.ncols()];
            g.solve(&mut f, h.vals(), &rhs, refine, &mut delta).unwrap();
            let eb = point_residual(&h, &sym, &elim, &rhs, &delta);
            assert!(es < tol && er < tol && eb < tol, "{wide:?}, {form:?}: S err/max {es}, rhs err/max {er}, points' residual {eb}");
        }
    }

    /// [`ill_conditioned_point_blocks_reduce_and_solve_as_on_the_cpu`] in
    /// f32, at f32's scales (condition numbers near 1e4): the f32 reduction
    /// is the CPU's f32 reduction's to its rounding and solves.
    #[test]
    fn ill_conditioned_point_blocks_reduce_in_f32_as_on_the_cpu() {
        let dev = device();
        let (h, rhs, elim) = ba_ill_conditioned(30, 200, 1e-3, 1e-4, 3);
        let hs = h.symbolic();
        let sym = schur_symbolic(hs, &elim).unwrap();
        let sn = SupernodalSymbolic::new(&sym.s, Some(&nd_block_order(&sym.s)), &SupernodalParams::default()).unwrap();
        let h32 = Matrix32::new(hs.clone(), h.vals().iter().map(|&v| v as f32).collect());
        let r32: Vec<f32> = rhs.iter().map(|&v| v as f32).collect();
        let mut s_cpu32 = sym.alloc_s::<f32>();
        let mut rhs_cpu32 = vec![0.0f32; sym.kept_size()];
        schur_reduce(&sym, &h32, &r32, &mut SchurContext::new(), &mut s_cpu32, &mut rhs_cpu32).unwrap();
        let (s_cpu32, rhs_cpu32): (Vec<f64>, Vec<f64>) = (s_cpu32.vals().iter().map(|&v| v as f64).collect(), rhs_cpu32.iter().map(|&v| v as f64).collect());
        let h64 = Matrix::new(hs.clone(), h32.vals().iter().map(|&v| v as f64).collect());
        let r64: Vec<f64> = r32.iter().map(|&v| v as f64).collect();
        for (wide, form) in wides_and_forms(&dev) {
            let params = GpuSchurParams { f32_reduction: true, ..form };
            let mut g = GpuSchur::with_params(&dev, &sym, hs, wide, &params).unwrap();
            g.reduce(h32.vals(), &r32).unwrap();
            let (s, r) = g.download().unwrap();
            let (es, er) = (err_max(&s, &s_cpu32), err_max(&r, &rhs_cpu32));
            let mut f = factor(&dev, GpuPrecision::F32, &sn, &sym.s, wide);
            let mut delta = vec![0.0f64; hs.ncols()];
            g.solve(&mut f, h64.vals(), &r64, None, &mut delta).unwrap();
            let eb = point_residual(&h64, &sym, &elim, &r64, &delta);
            assert!(es < 2e-5 && er < 2e-5 && eb < 1e-6, "{wide:?}, {form:?}: S err/max {es}, rhs err/max {er}, points' residual {eb}");
        }
    }

    /// The worst point's `|D_e x_e - t_e| / (|D_e| |x_e| + |t_e|)` (max
    /// norms), `t_e = b_e - sum C_o^T x_o` over its observers: how well the
    /// step's points solve their rows given its kept blocks.
    fn point_residual(h: &Matrix, sym: &SchurSymbolic<SparseIndex>, elim: &[usize], rhs: &[f64], x: &[f64]) -> f64 {
        let (hs, hv) = (h.symbolic(), h.vals());
        let mut worst = 0.0f64;
        for (slot, &e) in elim.iter().enumerate() {
            let we = sym.elim_w()[slot] as usize;
            let off = hs.col_span(e).start;
            let mut t: Vec<f64> = rhs[off..off + we].to_vec();
            for o in sym.elim_obs_ptr()[slot] as usize..sym.elim_obs_ptr()[slot + 1] as usize {
                let (wo, ca, xo) = (sym.obs_w()[o] as usize, sym.obs_ca_off()[o] as usize, sym.obs_orig_off()[o] as usize);
                for (k, tk) in t.iter_mut().enumerate() {
                    for i in 0..wo {
                        let c = if sym.obs_trans()[o] { hv[ca + k + i * we] } else { hv[ca + i + k * wo] };
                        *tk -= c * x[xo + i];
                    }
                }
            }
            let diag = hs.val_range(sym.elim_diag()[slot] as usize).start;
            let d = |i: usize, j: usize| if i <= j { hv[diag + i + j * we] } else { hv[diag + j + i * we] };
            let xe = &x[off..off + we];
            let (mut res, mut dn) = (0.0f64, 0.0f64);
            for i in 0..we {
                let row: f64 = (0..we).map(|j| d(i, j) * xe[j]).sum();
                res = res.max((row - t[i]).abs());
                dn = dn.max((0..we).map(|j| d(i, j).abs()).sum());
            }
            let xn = xe.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            let tn = t.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            worst = worst.max(res / (dn * xn + tn));
        }
        worst
    }

    /// The f32 reduction is the CPU's f32 route: from f32 inputs, S and the
    /// reduced right-hand side are f32 values, the CPU's f32 reduction's to
    /// its rounding and the exact reduction's to single precision, on split
    /// and grouped tiles and on wide blocks, in either wide scalar, the
    /// inputs held in it or in f32; a solve through them solves the system
    /// to single precision.
    #[test]
    fn the_f32_reduction_reduces_as_the_cpu_in_f32() {
        let dev = device();
        let (h, dense, rhs, elim) = ba_like(40, 300, 5);
        let n = h.symbolic().ncols();
        let ba = (h.clone(), rhs, schur_symbolic(h.symbolic(), &elim).unwrap());
        for (fixture, (h, rhs, sym)) in [ba, checkerboard(5, 10, 20)].into_iter().enumerate() {
            let h32 = Matrix32::new(h.symbolic().clone(), h.vals().iter().map(|&v| v as f32).collect());
            let r32: Vec<f32> = rhs.iter().map(|&v| v as f32).collect();
            let mut s_cpu32 = sym.alloc_s::<f32>();
            let mut rhs_cpu32 = vec![0.0f32; sym.kept_size()];
            schur_reduce(&sym, &h32, &r32, &mut SchurContext::new(), &mut s_cpu32, &mut rhs_cpu32).unwrap();
            let (s_cpu32, rhs_cpu32): (Vec<f64>, Vec<f64>) = (s_cpu32.vals().iter().map(|&v| v as f64).collect(), rhs_cpu32.iter().map(|&v| v as f64).collect());
            // the exact reduction of the f32 inputs
            let h64 = Matrix::new(h.symbolic().clone(), h32.vals().iter().map(|&v| v as f64).collect());
            let r64: Vec<f64> = r32.iter().map(|&v| v as f64).collect();
            let mut s_exact = sym.alloc_s::<f64>();
            let mut rhs_exact = vec![0.0f64; sym.kept_size()];
            schur_reduce(&sym, &h64, &r64, &mut SchurContext::new(), &mut s_exact, &mut rhs_exact).unwrap();
            // the inputs in the wide scalar or in f32 (an f32 root's values)
            let values = wides(&*dev).into_iter().flat_map(|w| [Values::from(w), Values::f32(w)]);
            for values in values {
                let wide = values.wide();
                for (groups, split_pairs, form) in [(1, 128), (2, 128), (1, 1)].into_iter().flat_map(|(g, s)| forms().map(|f| (g, s, f))) {
                    let params = GpuSchurParams { f32_reduction: true, tile_groups: Some(groups), split_pairs, ..form };
                    let mut g = GpuSchur::with_params(&dev, &sym, h.symbolic(), values, &params).unwrap();
                    g.reduce(h32.vals(), &r32).unwrap();
                    let (s, r) = g.download().unwrap();
                    let at = (fixture, values, groups, split_pairs, form);
                    assert!(s.iter().chain(&r).all(|&v| v as f32 as f64 == v), "{at:?}: S and the right-hand side hold f32 values");
                    let (es, er) = (err_max(&s, &s_cpu32), err_max(&r, &rhs_cpu32));
                    assert!(es < 1e-6 && er < 1e-6, "{at:?}: against the CPU's f32 reduction, S err/max {es}, rhs err/max {er}");
                    let (es, er) = (err_max(&s, s_exact.vals()), err_max(&r, &rhs_exact));
                    assert!(es < 1e-6 && er < 1e-6, "{at:?}: against the exact reduction, S err/max {es}, rhs err/max {er}");
                    if fixture == 0 {
                        let sn = SupernodalSymbolic::new(&sym.s, Some(&nd_block_order(&sym.s)), &SupernodalParams::default()).unwrap();
                        let mut f = factor(&dev, GpuPrecision::F32, &sn, &sym.s, wide);
                        let mut delta = vec![0.0f64; n];
                        g.solve(&mut f, h64.vals(), &r64, None, &mut delta).unwrap();
                        let res = rel_residual(&dense, n, &delta, &rhs);
                        assert!(res < 1e-5, "{at:?}: residual {res}");
                        if values.is_f32() {
                            assert!(delta.iter().all(|&v| v as f32 as f64 == v), "{at:?}: the step in f32");
                        }
                    }
                }
            }
        }
    }

    /// A refinement measures its residuals against S: refining against an
    /// S formed in f32 is refused.
    #[test]
    #[should_panic(expected = "f32_reduction")]
    fn a_refined_solve_through_the_f32_reduction_panics() {
        let (h, _, rhs, _, sym, sn) = setup(10, 30, 2);
        let dev = device();
        let wide = wide(&*dev);
        let params = GpuSchurParams { f32_reduction: true, ..Default::default() };
        let mut g = GpuSchur::with_params(&dev, &sym, h.symbolic(), wide, &params).unwrap();
        let mut f = factor(&dev, GpuPrecision::F32, &sn, &sym.s, wide);
        let mut delta = vec![0.0f64; h.symbolic().ncols()];
        let _ = g.solve(&mut f, h.vals(), &rhs, Some((4, 1e-10)), &mut delta);
    }

    /// Tiles split over a block's units (every tile of more than one pair)
    /// and tiles on one unit each, on 1, 2, 4 and 8 lane groups a unit,
    /// reduce as the CPU does, in both wide scalars. The fixture's
    /// eliminated blocks are 2 and 3 wide, so a step's groups take pairs of
    /// different widths.
    #[test]
    fn split_and_grouped_tiles_reduce_as_the_cpu() {
        let (h, _, rhs, elim) = ba_like(40, 300, 5);
        let sym = schur_symbolic(h.symbolic(), &elim).unwrap();
        assert!(sym.elim_w().contains(&2) && sym.elim_w().contains(&3), "eliminated blocks of two widths");
        let mut s_cpu = sym.alloc_s::<f64>();
        let mut rhs_cpu = vec![0.0f64; sym.kept_size()];
        schur_reduce(&sym, &h, &rhs, &mut SchurContext::new(), &mut s_cpu, &mut rhs_cpu).unwrap();
        let dev = device();
        for (wide, form) in wides_and_forms(&dev) {
            for split_pairs in [1, u32::MAX] {
                for groups in [1, 2, 4, 8] {
                    let params = GpuSchurParams { split_pairs, tile_groups: Some(groups), ..form };
                    let mut g = GpuSchur::with_params(&dev, &sym, h.symbolic(), wide, &params).unwrap();
                    assert_eq!(Some(g.root_w()), form.root_w);
                    g.reduce(h.vals(), &rhs).unwrap();
                    let es = err_max(&g.download().unwrap().0, s_cpu.vals());
                    assert!(es < 1e-12, "{wide:?}, {form:?}, tiles over {split_pairs} pairs split, {groups} groups: S err/max {es}");
                }
            }
        }
    }

    /// A retry must overwrite W even when the previous contents are NaNs.
    /// Exercise a nonzero offset, both element sizes and graph replay.
    #[test]
    fn external_w_replaces_the_work_section_and_survives_replay() {
        let dev = device();
        let (h, rhs, sym) = checkerboard(5, 3, 7);
        for (wide, form) in wides_and_forms(&dev) {
            for f32_reduction in [false, true] {
                let params = GpuSchurParams { f32_reduction, ..form };
                let mut owned = GpuSchur::with_params(&dev, &sym, h.symbolic(), wide, &params).unwrap();
                let mut shared = GpuSchur::with_external_w(&dev, &sym, h.symbolic(), wide, &params).unwrap();
                let bytes = shared.external_w_bytes();
                let elem = if f32_reduction { 4 } else { 8 };
                assert_eq!(bytes, sym.obs_w().len() * 3 * 7 * elem);
                assert_eq!(owned.external_w_bytes(), 0);
                assert_eq!(owned.sec.bytes - shared.sec.bytes, bytes.next_multiple_of(256));
                let mut scratch = dev.alloc(256 + bytes + 256).unwrap();
                assert!(shared.launch_reduce().is_err());
                assert!(shared.launch_reduce_with_w(&scratch, 1..1 + bytes).is_err());
                assert!(shared.launch_reduce_with_w(&scratch, 256..256 + bytes - 1).is_err());
                let poison = vec![0xff; 256 + bytes + 256];
                let mut graph = None;
                for (round, scale) in [1.0, 0.5, 2.0].into_iter().enumerate() {
                    let vals: Vec<_> = h.vals().iter().map(|v| v * scale).collect();
                    owned.reduce(&vals, &rhs).unwrap();
                    let (want_s, want_rhs) = owned.download().unwrap();
                    shared.upload(&vals, &rhs).unwrap();
                    dev.write(&mut scratch, 0, &poison).unwrap();
                    let reduce = || shared.launch_reduce_with_w(&scratch, 256..256 + bytes);
                    match round {
                        0 => reduce().unwrap(),
                        1 => {
                            let g = dev.capture(reduce).unwrap();
                            dev.replay(&g).unwrap();
                            graph = Some(g);
                        }
                        _ => dev.replay(graph.as_ref().unwrap()).unwrap(),
                    }
                    let (s, r) = shared.download().unwrap();
                    let tol = if f32_reduction { 1e-5 } else { 1e-12 };
                    assert!(s.iter().chain(&r).all(|x| x.is_finite()));
                    assert!(err_max(&s, &want_s) < tol && err_max(&r, &want_rhs) < tol);
                    for at in [0, 256 + bytes] {
                        let mut guard = [0; 256];
                        dev.read(&scratch, at, &mut guard).unwrap();
                        assert_eq!(guard, [0xff; 256]);
                    }
                }
            }
        }
    }

    /// Mixed kept widths, both orientations of the couplings and tiles
    /// on either side of the default split. The last two kept blocks
    /// have a direct coupling but no common eliminated block.
    #[test]
    fn full_warp_reduction_at_the_tile_split() {
        let mut widths = vec![3; 64];
        widths.extend([6, 2, 6, 2]);
        widths.extend([3; 65]);
        let elim: Vec<_> = (0..64).chain(68..widths.len()).collect();
        let mut part = vec![0u32];
        for &w in &widths {
            part.push(part.last().unwrap() + w);
        }
        let mut cells: Vec<_> = (0..widths.len()).map(|i| (i, i)).collect();
        cells.push((66, 67));
        for (i, &e) in elim.iter().enumerate() {
            for (j, take) in [true, i < 128, i < 127, i == 128].into_iter().enumerate() {
                if take {
                    let k = 64 + j;
                    cells.push((e.min(k), e.max(k)));
                }
            }
        }
        let hs = SymbolicSparseBlockColMat::covering(part.clone(), part.clone(), cells.len(), |i| {
            (part[cells[i].0] as usize, part[cells[i].1] as usize)
        });
        let sym = schur_symbolic(&hs, &elim).unwrap();
        for pairs in [0, 1, 127, 128, 129] {
            assert!(sym.tile_pairs().contains(&pairs));
        }
        let mut vals: Vec<f64> = (0..hs.val_count()).map(|k| (k % 17) as f64 * 1e-4).collect();
        for (j, &width) in widths.iter().enumerate() {
            let b = hs.col_range(j).next_back().unwrap();
            for k in 0..width as usize {
                vals[hs.val_range(b).start + k * (width as usize + 1)] = 2.0;
            }
        }
        let rhs: Vec<_> = (0..hs.ncols()).map(|i| (i % 7) as f64).collect();
        let h = Matrix::new(hs, vals);
        let dense = crate::test_util::dense_of(&h);
        let mut s = sym.alloc_s::<f64>();
        let mut r = vec![0.0; sym.kept_size()];
        schur_reduce(&sym, &h, &rhs, &mut SchurContext::new(), &mut s, &mut r).unwrap();
        let dev = device();
        let wide = wide(&*dev);
        let params = GpuSchurParams { tile_groups: Some(1), tile_warps: Some(4), ..Default::default() };
        let mut g = GpuSchur::with_params(&dev, &sym, h.symbolic(), wide, &params).unwrap();
        assert_eq!((g.tile_groups(), g.tile_warps()), (1, 4));
        g.reduce(h.vals(), &rhs).unwrap();
        let (sd, rd) = g.download().unwrap();
        assert!(err_max(&sd, s.vals()) < 1e-11);
        assert!(err_max(&rd, &r) < 1e-11);

        let sn = SupernodalSymbolic::new(&sym.s, None, &SupernodalParams::default()).unwrap();
        let (precision, refine, tol) = solve_settings(&dev)[0];
        let mut f = factor(&dev, precision, &sn, &sym.s, wide);
        let mut step = vec![0.0; rhs.len()];
        for graphs in [false, true, true] {
            g.use_graphs(graphs);
            g.solve(&mut f, h.vals(), &rhs, refine, &mut step).unwrap();
            assert!(rel_residual(&dense, rhs.len(), &step, &rhs) < tol);
        }
    }

    /// The plan's kept blocks whose observers differ in sizes.
    fn mixed_blocks(p: &SchurPlan) -> Vec<usize> {
        let dims = &p.words[p.words[SK_PAIR_DIMS] as usize..][..p.nk as usize];
        (0..dims.len()).filter(|&k| dims[k] & PAIR_MIXED != 0).collect()
    }

    /// What the kernels derive of the observer `o` of the eliminated block
    /// `e` from its record in the plan: its sizes ([`so_dims`]), the value
    /// offset of its coupling tile in h and of its W in w.
    fn observer(p: &SchurPlan, e: usize, o: usize) -> [u32; 3] {
        let w = &p.words;
        let r = &w[w[SO] as usize + p.so_rec * o..][..p.so_rec];
        let k = (r[SO_KEPT] & 0x7fff_ffff) as usize;
        let (wo, we) = (w[w[SK_W] as usize + k], w[w[SE] as usize + SE_REC * e + SE_W]);
        let w_off = r.get(SO_W_OFF).copied().unwrap_or_else(|| w[w[SK_W_OFF] as usize + k] + r[SO_PLACE] * wo * we);
        [so_dims(wo, we, r[SO_KEPT] >> 31 == 1), r[SO_CA_OFF], w_off]
    }

    /// The device writes every pair's expanded record once per structure,
    /// grouped by tile of S in storage order: a tile (a, b) holds every
    /// pair (oa, ob) of one eliminated block's observers with kept(oa) = a
    /// and kept(ob) = b, in no fixed order, as W's offset of oa, the
    /// coupling tile's offset of ob (with S from W alone, W's offset of
    /// ob) and ob's sizes: the column's (SK_PAIR_DIMS) where the column's
    /// observers share them, else the record's third word. With S from W
    /// alone a tile of two blocks of one size each and of few enough
    /// observers holds the observers' places in a word instead. The plan
    /// counts the pairs by tile (ST_PAIR_PTR) and names each column's first
    /// tile (SK_T_PTR) and each eliminated block's first pair
    /// (SE_PAIR_PTR). Landmarks of two widths
    /// on both sides of the poses give poses whose observers differ in
    /// sizes; landmarks of one width before the poses, none. A block every
    /// landmark observes has more observers than the poses.
    #[test]
    fn the_device_writes_each_tiles_pairs() {
        let systems = [(10, 30, 0, false, 2), (12, 60, 0, false, 4), (6, 40, 2, false, 5), (10, 30, 0, true, 2), (12, 60, 2, true, 4)];
        let forms = [(false, SHORT_PLACES), (true, 0), (true, 40), (true, SHORT_PLACES), (true, u32::MAX)];
        let mut met = [0usize; 4];
        for ((root_w, short), (poses, landmarks, shared, uniform, seed)) in forms.into_iter().flat_map(|f| systems.map(|s| (f, s))) {
            let (h, _, _, elim) = if uniform { ba_like_uniform(poses, landmarks, shared, seed) } else { ba_like_shared(poses, landmarks, shared, seed) };
            let sym = schur_symbolic(h.symbolic(), &elim).unwrap();
            let p = SchurPlan::reduction(&sym, h.symbolic(), 1, PLAN_MIN_OBSERVERS).unwrap();
            let w = &p.words;
            let (ssym, kept, eptr) = (&sym.s, sym.obs_kept(), sym.elim_obs_ptr());
            let rec = |e: usize, oa: usize, ob: usize| {
                let [dims, ca, wb] = observer(&p, e, ob);
                [observer(&p, e, oa)[2], if root_w { wb } else { ca }, dims]
            };
            let mut want: std::collections::HashMap<(usize, usize), Vec<[u32; 3]>> = std::collections::HashMap::new();
            for slot in 0..eptr.len() - 1 {
                for i in eptr[slot] as usize..eptr[slot + 1] as usize {
                    for j in i..eptr[slot + 1] as usize {
                        want.entry((kept[i] as usize, kept[j] as usize)).or_default().push(rec(slot, i, j));
                    }
                }
            }
            let at = |slot: usize, n: usize| &w[w[slot] as usize..][..n];
            let nk = p.nk as usize;
            let t_ptr: Vec<u32> = (0..ssym.nblk_cols()).map(|b| ssym.col_range(b).start as u32).chain([p.nt]).collect();
            assert_eq!(at(SK_T_PTR, nk + 1), &t_ptr[..]);
            let e_ptr: Vec<u32> = std::iter::once(0)
                .chain((0..p.ne as usize).scan(0u32, |s, e| {
                    let m = eptr[e + 1] - eptr[e];
                    *s += m * (m + 1) / 2;
                    Some(*s)
                }))
                .collect();
            assert_eq!(at(SE_PAIR_PTR, p.ne as usize + 1), &e_ptr[..]);
            let ptr = at(ST_PAIR_PTR, p.nt as usize + 1);
            assert!(p.np > 100 && ptr[p.nt as usize] as usize == p.np, "pairs: {}", p.np);
            let dims = at(SK_PAIR_DIMS, nk);
            assert!((0..nk).all(|b| dims[b] & 0xff == ssym.col_span(b).len() as u32), "every column's word holds its width");
            assert_eq!(mixed_blocks(&p).is_empty(), uniform, "a pose's observers differ in sizes, or landmarks of one width before the poses");
            // a block's observers, their W one after another
            let (obs, w_off) = (at(SK_OBS_PTR, nk + 1), at(SK_W_OFF, nk));
            let is_short = |k: usize| root_w && dims[k] & PAIR_MIXED == 0 && obs[k + 1] - obs[k] <= short;
            let size = |k: usize| (dims[k] & 0xff) * (dims[k] >> 8 & 0xff);
            let mut words = 0;
            let first: Vec<usize> = (0..p.nt as usize)
                .map(|t| {
                    let (a, b) = (at(ST_A, t + 1)[t] as usize, at(ST_B, t + 1)[t] as usize);
                    let form = if is_short(a) && is_short(b) { 1 } else if dims[b] & PAIR_MIXED != 0 { 3 } else { 2 };
                    met[form] += (ptr[t + 1] > ptr[t]) as usize;
                    let start = words;
                    words += form * (ptr[t + 1] - ptr[t]) as usize;
                    start
                })
                .collect();
            let dev = device();
            let params = GpuSchurParams { root_w: Some(root_w), short_pairs: short, ..Default::default() };
            let g = GpuSchur::with_params(&dev, &sym, h.symbolic(), wide(&*dev), &params).unwrap();
            assert_eq!(g.batches[0].kobs_at, 4 * words, "the records take no more than their tiles' words");
            let mut px = vec![0u32; words];
            dev.read(&g.expanded, 0, bytemuck::cast_slice_mut(&mut px)).unwrap();
            for b in 0..ssym.nblk_cols() {
                for t in ssym.col_range(b) {
                    let a = ssym.blk_row(t);
                    let pair = |q: usize| {
                        if is_short(a) && is_short(b) {
                            let x = px[first[t] + q];
                            return [w_off[a] + (x & 0xffff) * size(a), w_off[b] + (x >> 16) * size(b), dims[b]];
                        }
                        if dims[b] & PAIR_MIXED != 0 {
                            return px[first[t] + 3 * q..][..3].try_into().unwrap();
                        }
                        [px[first[t] + 2 * q], px[first[t] + 2 * q + 1], dims[b]]
                    };
                    let mut got: Vec<[u32; 3]> = (0..(ptr[t + 1] - ptr[t]) as usize).map(pair).collect();
                    let mut expect = want.remove(&(a, b)).unwrap_or_default();
                    got.sort_unstable();
                    expect.sort_unstable();
                    assert_eq!(got, expect, "tile {t} ({a}, {b}), root_w {root_w}, short {short}");
                }
            }
            assert!(want.is_empty(), "every pair's tile is a tile of S");
        }
        assert!(met[1..].iter().all(|&tiles| tiles > 10), "tiles of one, two and three words a pair: {met:?}");
    }

    /// S and the reduced right-hand side are the CPU's with every pair
    /// short, with none, and with the tiles of a block of too many
    /// observers long beside the others' short ones: summed by rows and by
    /// entries, whole, split over a block's units and cut into parts.
    /// Short pairs take half the records' words.
    #[test]
    fn short_pairs_reduce_as_the_cpu() {
        let dev = device();
        let (h, _, rhs, elim) = ba_like_uniform(40, 300, 2, 5);
        let sym = schur_symbolic(h.symbolic(), &elim).unwrap();
        let mut s_cpu = sym.alloc_s::<f64>();
        let mut rhs_cpu = vec![0.0f64; sym.kept_size()];
        schur_reduce(&sym, &h, &rhs, &mut SchurContext::new(), &mut s_cpu, &mut rhs_cpu).unwrap();
        for wide in wides(&*dev) {
            for (row_lanes, split_pairs, part_pairs) in [(true, 128, 0), (true, 5, 0), (true, 5, 10), (false, 128, 0), (false, 5, 0), (false, 5, 10)] {
                // the shared block has 300 observers, a pose fewer
                let words = [0, 299, SHORT_PLACES].map(|short_pairs| {
                    let params = GpuSchurParams { root_w: Some(true), row_lanes, split_pairs, part_pairs, min_part_pairs: part_pairs, short_pairs, ..Default::default() };
                    let mut g = GpuSchur::with_params(&dev, &sym, h.symbolic(), wide, &params).unwrap();
                    assert_eq!(g.cut_tiles().0 > 0, part_pairs > 0);
                    g.reduce(h.vals(), &rhs).unwrap();
                    let (s, r) = g.download().unwrap();
                    let (es, er) = (err_max(&s, s_cpu.vals()), err_max(&r, &rhs_cpu));
                    assert!(es < 1e-12 && er < 1e-12, "{wide:?}, {params:?}: S err/max {es}, rhs err/max {er}");
                    g.batches[0].kobs_at / 4
                });
                let np = sym.pair_count();
                assert_eq!((words[0], words[2]), (2 * np, np));
                assert!(np < words[1] && words[1] < 2 * np, "both forms in one reduction: {words:?} words");
            }
        }
    }

    /// The tiles' pairs start at words of their records: one word a pair
    /// between two blocks of one size and few observers, three in a column
    /// of observers that differ in sizes, two in the others.
    #[test]
    fn the_places_of_the_pairs_follow_their_blocks() {
        let block = so_dims(6, 3, true);
        // kept blocks: 2 observers, 70000, 3 that differ, 65536
        let plan = || {
            let mut words = vec![0u32; SHEADER];
            let arrays: [(usize, Vec<u32>); 5] = [
                (ST_A, vec![0, 0, 1, 0, 2, 3]),
                (ST_B, vec![0, 1, 1, 2, 2, 3]),
                (ST_PAIR_PTR, vec![0, 5, 15, 15, 22, 25, 125]),
                (SK_OBS_PTR, vec![0, 2, 70002, 70005, 135541]),
                (SK_PAIR_DIMS, vec![block, block, 6 | PAIR_MIXED, block]),
            ];
            for (slot, v) in arrays {
                words[slot] = words.len() as u32;
                words.extend(v);
            }
            words
        };
        let places = |short: u32| {
            let mut w = plan();
            let words = pair_places(&mut w, 6, 4, short);
            let short: Vec<bool> = w[w[SK_PAIR_DIMS] as usize..][..4].iter().map(|d| d & PAIR_SHORT != 0).collect();
            (w[w[ST_PAIR_PTR] as usize..][..7].to_vec(), words, short)
        };
        assert_eq!(places(0), (vec![0, 10, 30, 30, 51, 60, 260], 260, vec![false; 4]));
        let most = (vec![0, 5, 25, 25, 46, 55, 155], 155, vec![true, false, false, true]);
        assert_eq!(places(SHORT_PLACES), most);
        assert_eq!(places(u32::MAX), most, "16 bits name 65536 observers at most");
        assert_eq!(places(65535), (vec![0, 5, 25, 25, 46, 55, 255], 255, vec![true, false, false, false]));
    }

    /// The device expands every observer once per structure, a kept block's
    /// after the earlier blocks' in the order of their eliminated blocks: its
    /// sizes, its coupling tile's offset, its eliminated block's z offset.
    /// With landmarks of two widths and of one.
    #[test]
    fn the_device_expands_each_kept_observer_into_its_words() {
        let dev = device();
        for uniform in [false, true] {
            let (h, _, _, elim) = if uniform { ba_like_uniform(10, 300, 2, 2) } else { ba_like(10, 300, 2) };
            let sym = schur_symbolic(h.symbolic(), &elim).unwrap();
            let eptr = sym.elim_obs_ptr();
            let mut z_off = 0;
            let mut by_kept: Vec<Vec<u32>> = vec![Vec::new(); sym.kept.len()];
            for (e, &we) in sym.elim_w().iter().enumerate() {
                for o in eptr[e] as usize..eptr[e + 1] as usize {
                    by_kept[sym.obs_kept()[o] as usize].extend([so_dims(sym.obs_w()[o], we, sym.obs_trans()[o]), sym.obs_ca_off()[o], z_off]);
                }
                z_off += we;
            }
            let g = GpuSchur::new(&dev, &sym, h.symbolic(), wide(&*dev)).unwrap();
            let mut got = vec![0u32; KO_REC * sym.obs_kept().len()];
            dev.read(&g.expanded, g.batches[0].kobs_at, bytemuck::cast_slice_mut(&mut got)).unwrap();
            assert_eq!(got, by_kept.concat(), "uniform {uniform}");
        }
    }

    /// The device expands a kept block's tile entries once per structure:
    /// each tile of S touching the block, once, its value offset, sizes and
    /// the other block's offset in the reduced vector, transposed when the
    /// block is the tile's column block, a diagonal tile marked.
    #[test]
    fn the_device_expands_a_kept_blocks_tile_entries_into_records() {
        let (h, _, _, elim) = ba_like(10, 30, 2);
        let sym = schur_symbolic(h.symbolic(), &elim).unwrap();
        let p = SchurPlan::reduction(&sym, h.symbolic(), 1, PLAN_MIN_OBSERVERS).unwrap();
        let (nt, nk) = (p.nt as usize, p.nk as usize);
        let at = |slot: usize, i: usize| p.words[p.words[slot] as usize + i];
        let (ptr, _) = tiles_by_kept_block(&p);
        let dev = device();
        let g = GpuSchur::new(&dev, &sym, h.symbolic(), wide(&*dev)).unwrap();
        let mut kt = vec![0u32; KT_REC * ptr[nk] as usize];
        dev.read(&g.expanded, g.kt_at, bytemuck::cast_slice_mut(&mut kt)).unwrap();
        let mut seen = vec![0u32; nt];
        for k in 0..nk {
            for q in ptr[k] as usize..ptr[k + 1] as usize {
                let r = &kt[KT_REC * q..][..KT_REC];
                let t = (0..nt).find(|&t| at(ST_VAL_OFF, t) == r[KT_VAL_OFF]).expect("a tile's value offset");
                let (a, b) = (at(ST_A, t) as usize, at(ST_B, t) as usize);
                let trans = k != a;
                let (rows, cols) = sym.s.block_dims(t);
                assert_eq!(k, if trans { b } else { a });
                assert_eq!(r[KT_DIMS], kt_dims(rows as u32, cols as u32, trans, a == b));
                assert_eq!(r[KT_X_OFF], at(SK_S_OFF, if trans { a } else { b }));
                seen[t] += 1;
            }
        }
        let diag = (0..nt).filter(|&t| at(ST_A, t) == at(ST_B, t)).count();
        assert!(diag == nk && nt > 2 * nk, "tiles {nt}, diagonal {diag}");
        for t in 0..nt {
            assert_eq!(seen[t], if at(ST_A, t) == at(ST_B, t) { 1 } else { 2 }, "tile {t}");
        }
    }

    /// Two runs of observers share a sizes word when every observer has
    /// it; differing words meet in NONE, and NONE stays.
    #[test]
    fn observers_sizes_meet_in_one_word_or_none() {
        let (a, b) = (so_dims(6, 3, true), so_dims(6, 2, true));
        assert_eq!(meet(UNSEEN, a), a);
        assert_eq!(meet(a, UNSEEN), a);
        assert_eq!(meet(UNSEEN, UNSEEN), UNSEEN);
        assert_eq!(meet(a, a), a);
        assert_eq!(meet(a, b), NONE);
        assert_eq!(meet(a, so_dims(6, 3, false)), NONE);
        assert_eq!(meet(NONE, a), NONE);
        assert_eq!(meet(a, NONE), NONE);
        assert_eq!(meet(UNSEEN, NONE), NONE);
    }

    /// The plan built on threads, the eliminated blocks cut into ranges
    /// of a few observers, is the plan one thread builds.
    #[test]
    fn the_plan_on_threads_is_the_plan_on_one() {
        for uniform in [false, true] {
            let (h, _, _, elim) = if uniform { ba_like_uniform(40, 3000, 0, 5) } else { ba_like(40, 3000, 5) };
            let sym = schur_symbolic(h.symbolic(), &elim).unwrap();
            let one = SchurPlan::reduction(&sym, h.symbolic(), 1, PLAN_MIN_OBSERVERS).unwrap();
            assert_eq!(mixed_blocks(&one).is_empty(), uniform);
            let key = |p: &SchurPlan| (p.words.clone(), p.elim_blk.clone(), p.dfac_len, p.z_len, p.w_len, p.ew_max, p.kw_max, p.np);
            for (threads, min_obs) in [(2, 1), (3, 100), (8, 1), (64, 1)] {
                let many = SchurPlan::reduction(&sym, h.symbolic(), threads, min_obs).unwrap();
                assert!(key(&many) == key(&one), "uniform {uniform}: {threads} threads, {min_obs} observers at least");
            }
        }
    }

    #[test]
    fn schur_record_limits_include_every_section() {
        let limit = (u32::MAX as usize).min(isize::MAX as usize / 4);
        assert_eq!(Records::new(0, 0, 0, 0, 0).unwrap().bytes, 4);
        assert!(Records::new(limit, limit as u128, 0, 0, 0).is_ok());
        assert!(matches!(Records::new(limit, limit as u128 + 1, 0, 0, 0), Err(GpuError::Limit(_))));
        assert!(matches!(Records::new(usize::MAX, 2 * usize::MAX as u128, 0, 0, 0), Err(GpuError::Limit(_))));

        // Two observers, three kept tile entries and two tile counters
        // fill the last 17 words.
        let (np, words) = (limit / 2, limit as u128 - 17);
        let r = Records::new(np, words, 2, 3, 2).unwrap();
        assert_eq!((r.kobs_at, r.kt_at, r.cur_at, r.bytes), (4 * (limit - 17), 4 * (limit - 11), 4 * (limit - 2), 4 * limit));
        assert!(matches!(Records::new(np, words + 1, 2, 3, 2), Err(GpuError::Limit(_))));
        assert!(matches!(Records::new(np, words, 2, 4, 2), Err(GpuError::Limit(_))));
    }

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn schur_record_limits_report_counts_larger_than_u32() {
        let pairs = 8_600 * (1_000 * 1_001 / 2);
        let tiles = 1_000 * 1_001 / 2;
        let Err(GpuError::Limit(why)) = (PlanCounts { ne: 8_600, no: 8_600_000, so_rec: SO_W_OFF, nk: 1_000, nt: tiles, copies: true, np: pairs }).words() else {
            panic!("the pair prefix exceeds u32");
        };
        assert!(why.contains("4304300000 pairs") && why.contains("34545608000 bytes"), "{why}");
    }

    #[test]
    fn a_whole_system_can_exceed_the_plan_limit_without_pairs() {
        let n = (u32::MAX as usize).min(isize::MAX as usize / 4) / 8;
        assert!(Records::new(0, 0, 0, n, n).is_ok());
        assert!(matches!(PlanCounts { nk: n, nt: n, copies: true, ..Default::default() }.words(), Err(GpuError::Limit(why)) if why.contains("plan")));
    }

    /// One eliminated block of 64 columns with 64 observers of 2^20 columns:
    /// few records, and 2^32 values of W.
    #[test]
    fn more_values_of_w_than_u32_addresses_are_refused() {
        assert!(check_values("W", u32::MAX as u64).is_ok());
        let (h, _, _, _) = ba_like(4, 6, 2);
        let hsym = h.symbolic();
        let (no, nk, nt) = (64, hsym.nblk_cols(), hsym.nblocks());
        let pairs = no * (no + 1) / 2;
        let elim = Elimination {
            elim_diag: &[0],
            elim_w: &[64],
            elim_obs_ptr: &[0, no as u32],
            obs_w: &vec![1 << 20; no],
            obs_ca_off: &vec![0; no],
            obs_trans: &vec![false; no],
            obs_kept: &vec![0; no],
            so_rec: SO_W_OFF,
            kept: std::borrow::Cow::Owned((0..nk as u32).collect()),
            s: hsym,
            copies: None,
            pairs,
            tile_pairs: std::borrow::Cow::Owned(vec![0; nt]),
        };
        let plan = SchurPlan::build(elim.counts().words().unwrap(), &elim, hsym, 1, PLAN_MIN_OBSERVERS);
        assert!(matches!(plan, Err(GpuError::Limit(why)) if why.contains("4294967296 values in W")));
    }

    #[test]
    fn cut_tile_records_and_sums_have_separate_limits() {
        // Each case also exceeds the sums limit, so neither allocates the parts.
        let cut = |pairs| tile_parts(&tiles_plan(&[(64, 64, true, pairs)]), 1, 1);
        assert!(matches!(cut(1 << 30), Err(GpuError::Limit(why)) if why.contains("tile parts")));
        assert!(matches!(cut(1 << 20), Err(GpuError::Limit(why)) if why.contains("sums")));
    }

    /// Only the count is large: a small plan whose last tile's pairs take
    /// its records past the limit, before any device buffers are made.
    #[test]
    fn oversized_schur_records_allocate_no_device_memory() {
        let dev = device();
        let (h, _, _, elim) = ba_like(10, 30, 2);
        let sym = schur_symbolic(h.symbolic(), &elim).unwrap();
        let mut p = SchurPlan::reduction(&sym, h.symbolic(), 1, PLAN_MIN_OBSERVERS).unwrap();
        let end = p.words[ST_PAIR_PTR] as usize + p.nt as usize;
        p.words[end] = u32::MAX / PX_OFFS as u32;
        let before = dev.allocations();
        let whole = GpuSchurParams { part_pairs: 0, ..Default::default() };
        let result = GpuSchur::build(&dev, p.into(), h.symbolic().val_count(), wide(&*dev).into(), &whole, false);
        assert!(matches!(result, Err(GpuError::Limit(why)) if why.contains("expanded records")));
        assert_eq!(dev.allocations(), before);
    }

    /// The plan's tables: a record per eliminated block and one more for
    /// the end of the last one's observers; a record per observer, of three
    /// words, and a fourth where the eliminated blocks differ in width; per
    /// tile of S the count of its pairs (two observers of one eliminated
    /// block, of its row and column blocks).
    #[test]
    fn the_plan_holds_a_record_per_block_and_observer_and_counts_the_pairs() {
        assert_eq!(so_dims(9, 3, true), 0x10309);
        assert_eq!(so_dims(6, 3, false), 0x306);
        for (uniform, so_rec) in [(false, 4), (true, 3)] {
            let (h, _, _, elim) = if uniform { ba_like_uniform(10, 30, 2, 2) } else { ba_like(10, 30, 2) };
            let sym = schur_symbolic(h.symbolic(), &elim).unwrap();
            let p = SchurPlan::reduction(&sym, h.symbolic(), 1, PLAN_MIN_OBSERVERS).unwrap();
            assert_eq!(p.so_rec, so_rec);
            plan_holds(&p, &sym, h.symbolic());
        }
    }

    /// The checks of a plan's tables against its symbolic, for
    /// [`the_plan_holds_a_record_per_block_and_observer_and_counts_the_pairs`].
    fn plan_holds(p: &SchurPlan, sym: &SchurSymbolic<SparseIndex>, hsym: &SymbolicSparseBlockColMat<SparseIndex>) {
        let (ne, no, nt, np) = (p.ne as usize, p.no as usize, p.nt as usize, sym.pair_count());
        let w = &p.words;
        // the words were reserved for, not grown into
        assert_eq!(w.capacity(), w.len());
        let whole = SchurPlan::whole(hsym).unwrap();
        assert_eq!(whole.words.capacity(), whole.words.len());
        let se = &w[w[SE] as usize..][..SE_REC * (ne + 1)];
        let so = &w[w[SO] as usize..][..p.so_rec * no];
        for (e, r) in se.chunks_exact(SE_REC).enumerate() {
            assert_eq!(r[SE_OBS_PTR], sym.elim_obs_ptr()[e]);
            if e < ne {
                assert_eq!(r[SE_W], sym.elim_w()[e]);
            }
        }
        assert_eq!(se[SE_REC * ne + SE_OBS_PTR] as usize, no, "the record past the last block: the observers' end");
        let at = |slot: usize| &w[w[slot] as usize..];
        let elim_of = |o: usize| sym.elim_obs_ptr().partition_point(|&first| first as usize <= o) - 1;
        for (o, r) in so.chunks_exact(p.so_rec).enumerate() {
            let (e, k) = (elim_of(o), sym.obs_kept()[o]);
            if o % OBS_STEP == 0 {
                assert_eq!(at(SO_ELIM)[o / OBS_STEP] as usize, e, "observer {o}");
            }
            assert_eq!(r[SO_KEPT], k | (sym.obs_trans()[o] as u32) << 31, "observer {o}");
            assert_eq!(at(SK_ORIG_OFF)[k as usize], sym.obs_orig_off()[o], "observer {o}");
            assert_eq!(observer(p, e, o)[..2], [so_dims(sym.obs_w()[o], sym.elim_w()[e], sym.obs_trans()[o]), sym.obs_ca_off()[o]], "observer {o}");
        }
        // W by kept block: a block's observers follow each other in it, in
        // the order of their places, which is their eliminated blocks'
        let k_ptr = &at(SK_OBS_PTR)[..p.nk as usize + 1];
        assert_eq!((k_ptr[0], k_ptr[p.nk as usize] as usize), (0, no));
        let mut w_len = 0;
        for k in 0..p.nk as usize {
            let list: Vec<usize> = (0..no).filter(|&o| sym.obs_kept()[o] as usize == k).collect();
            assert_eq!(list.len(), (k_ptr[k + 1] - k_ptr[k]) as usize, "kept block {k}'s observers");
            for (place, &o) in list.iter().enumerate() {
                assert_eq!(so[p.so_rec * o + SO_PLACE] as usize, place, "observer {o} of kept block {k}");
                assert_eq!(observer(p, elim_of(o), o)[2], w_len, "observer {o} of kept block {k}");
                w_len += sym.obs_w()[o] * sym.elim_w()[elim_of(o)];
            }
        }
        assert_eq!(w_len as usize, p.w_len);
        let (ptr, a, b) = (at(ST_PAIR_PTR), at(ST_A), at(ST_B));
        assert_eq!((ptr[0], ptr[nt] as usize), (0, np));
        let (kept, eptr) = (sym.obs_kept(), sym.elim_obs_ptr());
        let mut count: std::collections::HashMap<(u32, u32), u32> = std::collections::HashMap::new();
        for e in 0..ne {
            for i in eptr[e] as usize..eptr[e + 1] as usize {
                for j in i..eptr[e + 1] as usize {
                    *count.entry((kept[i] as u32, kept[j] as u32)).or_default() += 1;
                }
            }
        }
        for t in 0..nt {
            assert_eq!(ptr[t + 1] - ptr[t], count.get(&(a[t], b[t])).copied().unwrap_or(0), "tile {t}'s pairs");
        }
    }

    /// Every tile of S is in one block of `k_schur_tiles`: those of more
    /// than the split's pairs alone on a block, the others on one unit, in
    /// [`TileOrder::Pairs`] the tiles by pair count, most first; with one
    /// unit a block, a block per tile in storage order.
    #[test]
    fn the_tile_blocks_hold_every_tile_once() {
        let (h, _, _, elim) = ba_like(40, 300, 5);
        let sym = schur_symbolic(h.symbolic(), &elim).unwrap();
        let p = SchurPlan::reduction(&sym, h.symbolic(), 1, PLAN_MIN_OBSERVERS).unwrap();
        let ptr = &p.words[p.words[ST_PAIR_PTR] as usize..][..p.nt as usize + 1];
        let pairs = |t: u32| ptr[t as usize + 1] - ptr[t as usize];
        let split_pairs = 20;
        let units = 4;
        let blocks = tile_blocks(&p.words, p.nt as usize, p.nk as usize, units, split_pairs, 0, TileOrder::Pairs, 0);
        let mut seen = vec![0u32; p.nt as usize];
        let mut order = Vec::new();
        for item in blocks.chunks(units + 1) {
            if item[0] != 0 {
                assert!(pairs(item[1]) > split_pairs && item[2..].iter().all(|&t| t == NONE), "split item {item:?}");
                seen[item[1] as usize] += 1;
                order.push(pairs(item[1]));
            } else {
                for &t in item[1..].iter().filter(|&&t| t != NONE) {
                    assert!(pairs(t) <= split_pairs, "tile {t} of {} pairs on one unit", pairs(t));
                    seen[t as usize] += 1;
                    order.push(pairs(t));
                }
            }
        }
        assert!(seen.iter().all(|&c| c == 1), "every tile once");
        assert!(order.windows(2).all(|x| x[0] >= x[1]), "tiles by pair count, most first");
        assert!(blocks.chunks(units + 1).any(|it| it[0] != 0), "a split tile in the fixture");
        // one unit: a block per tile, in storage order
        let one = tile_blocks(&p.words, p.nt as usize, p.nk as usize, 1, split_pairs, 0, TileOrder::Pairs, 0);
        assert_eq!(one, (0..p.nt).flat_map(|t| [0, t]).collect::<Vec<u32>>());
    }

    /// The plan words [`locality_numbering`] reads for `nk` kept blocks and
    /// the tiles `edges` off the diagonal (block, block, pairs; each once,
    /// either way round), with every diagonal tile (1 pair): the tiles by
    /// column, rows ascending. Returns the words and the tile count.
    fn structure_plan(nk: usize, edges: &[(u32, u32, u32)]) -> (Vec<u32>, usize) {
        let mut cols: Vec<Vec<(u32, u32)>> = (0..nk as u32).map(|k| vec![(k, 1)]).collect();
        for &(a, b, pairs) in edges {
            cols[a.max(b) as usize].push((a.min(b), pairs));
        }
        let (mut rows, mut pair_ptr) = (Vec::new(), vec![0u32]);
        let mut ptr = vec![0u32];
        for c in &mut cols {
            c.sort_unstable();
            assert!(c.windows(2).all(|x| x[0].0 < x[1].0), "a tile once");
            for &(r, pairs) in c.iter() {
                rows.push(r);
                pair_ptr.push(pair_ptr.last().unwrap() + pairs);
            }
            ptr.push(rows.len() as u32);
        }
        let nt = rows.len();
        let mut words = vec![0u32; SHEADER];
        for (slot, v) in [(ST_A, rows), (SK_T_PTR, ptr), (ST_PAIR_PTR, pair_ptr)] {
            words[slot] = words.len() as u32;
            words.extend(v);
        }
        (words, nt)
    }

    /// The locality numbering follows a chain of blocks numbered out of
    /// order by the pairs they share: each next block the one sharing the
    /// most with the last. A block that shares more with every other (a
    /// shared camera) is numbered last, also beside more blocks without
    /// tiles off the diagonal than with, which come first.
    #[test]
    fn the_locality_numbering_follows_the_most_shared_pairs() {
        let nk = 200u32;
        // the chain's i-th block is block `hidden(i)`, sharing 5 pairs
        // with the next and 1 with the one after
        let hidden = |i: u32| (i * 73) % nk;
        let chain: Vec<(u32, u32, u32)> = (0..nk - 1).map(|i| (hidden(i), hidden(i + 1), 5)).chain((0..nk - 2).map(|i| (hidden(i), hidden(i + 2), 1))).collect();
        let in_chain = |num: &[u32], first: u32| (0..nk).all(|i| num[hidden(i) as usize] == first + i);
        let (words, nt) = structure_plan(nk as usize, &chain);
        let num = locality_numbering(&words, nt, nk as usize);
        assert!(in_chain(&num, 0), "the chain in order: {num:?}");
        // a camera every block shares 100 pairs with
        let hub = nk;
        let with_hub: Vec<(u32, u32, u32)> = chain.iter().copied().chain((0..nk).map(|k| (k, hub, 100))).collect();
        let (words, nt) = structure_plan(nk as usize + 1, &with_hub);
        let num = locality_numbering(&words, nt, nk as usize + 1);
        assert_eq!(num[hub as usize], nk, "the hub last");
        assert!(in_chain(&num, 0), "the chain in order with the hub: {num:?}");
        // 2 * nk blocks without edges: the hub is judged by the blocks with
        // edges; the lone blocks first, by index
        let all = 3 * nk + 1;
        let (words, nt) = structure_plan(all as usize, &with_hub);
        let num = locality_numbering(&words, nt, all as usize);
        assert_eq!(num[hub as usize], all - 1, "the hub last, among lone blocks");
        assert!((nk + 1..all).all(|k| num[k as usize] == k - nk - 1), "the lone blocks first");
        assert!(in_chain(&num, 2 * nk), "the chain in order among lone blocks: {num:?}");
    }

    /// Where the last block has no neighbour left, the chain goes on from
    /// the latest block that has one: a spine of 5 blocks sharing 5 pairs
    /// each, block j with a leaf (block 5 + j) sharing 3. From the first
    /// leaf (fewest tiles, lowest index) the chain runs the spine, then
    /// takes the leaves back from its end.
    #[test]
    fn the_locality_numbering_goes_back_to_the_latest_open_block() {
        let spine = (0..4u32).map(|j| (j, j + 1, 5));
        let leaves = (0..5u32).map(|j| (j, 5 + j, 3));
        let (words, nt) = structure_plan(10, &spine.chain(leaves).collect::<Vec<_>>());
        let num = locality_numbering(&words, nt, 10);
        let mut order = vec![0u32; 10];
        for (k, &n) in num.iter().enumerate() {
            order[n as usize] = k as u32;
        }
        assert_eq!(order, [5, 0, 1, 2, 3, 4, 9, 8, 7, 6]);
    }

    /// The plan words [`issued_products`] reads, for tiles of (rows,
    /// columns, diagonal, pairs).
    fn tiles_plan(tiles: &[(u32, u32, bool, u32)]) -> Vec<u32> {
        let mut words = vec![0u32; SHEADER];
        let mut ptr = vec![0u32];
        for t in tiles {
            ptr.push(ptr.last().unwrap() + t.3);
        }
        // a row and a column block per tile
        let arrays: [(usize, Vec<u32>); 4] = [
            (SK_W, tiles.iter().flat_map(|t| [t.0, t.1]).collect()),
            (ST_A, (0..tiles.len() as u32).map(|i| 2 * i).collect()),
            (ST_B, tiles.iter().zip(0u32..).map(|(t, i)| 2 * i + !t.2 as u32).collect()),
            (ST_PAIR_PTR, ptr),
        ];
        for (slot, v) in arrays {
            words[slot] = words.len() as u32;
            words.extend(v);
        }
        words
    }

    /// A tile's issued products: its pairs over the groups times its
    /// entries over a group's lanes, both rounded up; a diagonal tile's
    /// entries its upper ones.
    #[test]
    fn the_issued_products_count_steps_and_lane_passes() {
        let issued = |tile, groups| issued_products(&tiles_plan(&[tile]), 1, 32, groups);
        assert_eq!(issued((6, 6, false, 4), 1), 4 * 2);
        assert_eq!(issued((6, 6, false, 4), 2), 2 * 3);
        assert_eq!(issued((6, 6, false, 1), 1), 2);
        assert_eq!(issued((6, 6, false, 1), 2), 3);
        // 21 upper entries
        assert_eq!(issued((6, 6, true, 4), 1), 4);
        assert_eq!(issued((6, 6, true, 4), 2), 2 * 2);
        assert_eq!(issued((6, 6, false, 0), 2), 0);
    }

    /// Two lane groups for 6 x 6 tiles of many pairs (SLAM), one for 9 x 9
    /// tiles (bundle adjustment) and for tiles of one pair.
    #[test]
    fn two_groups_take_small_tiles_of_many_pairs() {
        let groups = |tile| tile_groups(std::iter::once((&tiles_plan(&[tile; 10])[..], 10)), 32);
        assert_eq!(groups((6, 6, false, 40)), 2);
        assert_eq!(groups((9, 9, false, 40)), 1);
        assert_eq!(groups((6, 6, false, 1)), 1);
        // no pairs, as in a whole system's plan
        assert_eq!(groups((6, 6, false, 0)), 1);
    }

    /// Tiles that are all summed by rows take one lane group on an Apple GPU,
    /// where the tiles' products would choose two; a reduction with points of
    /// two widths, and one told not to take rows, keep the products' choice,
    /// as every reduction does on the other devices. S is the CPU's.
    #[test]
    fn tiles_by_rows_take_one_group_on_an_apple_gpu() {
        let dev = device();
        let apple = dev.arch().vendor == crate::Vendor::Apple;
        for uniform in [true, false] {
            let (h, _, rhs, elim) = if uniform { ba_like_uniform(40, 300, 0, 5) } else { ba_like(40, 300, 5) };
            let sym = schur_symbolic(h.symbolic(), &elim).unwrap();
            let p = SchurPlan::reduction(&sym, h.symbolic(), 1, PLAN_MIN_OBSERVERS).unwrap();
            assert_eq!(rows_only(&p.words, p.nk as usize, p.ew_max), uniform);
            let by_products = tile_groups(std::iter::once((&p.words[..], p.nt as usize)), dev.arch().warp.max(PLANE));
            assert_eq!(by_products, 2, "the fixture's tiles choose two groups");
            let mut s_cpu = sym.alloc_s::<f64>();
            let mut rhs_cpu = vec![0.0f64; sym.kept_size()];
            schur_reduce(&sym, &h, &rhs, &mut SchurContext::new(), &mut s_cpu, &mut rhs_cpu).unwrap();
            for wide in wides(&*dev) {
                for row_lanes in [true, false] {
                    let params = GpuSchurParams { row_lanes, ..Default::default() };
                    let mut g = GpuSchur::with_params(&dev, &sym, h.symbolic(), wide, &params).unwrap();
                    let one = apple && uniform && row_lanes;
                    assert_eq!(g.tile_groups(), if one { 1 } else { by_products }, "{wide:?}, uniform {uniform}, rows {row_lanes}");
                    assert!(!one || g.row_lanes());
                    g.reduce(h.vals(), &rhs).unwrap();
                    let es = err_max(&g.download().unwrap().0, s_cpu.vals());
                    assert!(es < 1e-12, "{wide:?}, uniform {uniform}, rows {row_lanes}: S err/max {es}");
                }
            }
        }
    }

    /// A tile of S on 64 lanes, as on a 64-lane wavefront, is the tile on
    /// 32, with one lane group a unit and with several, to rounding: each
    /// build orders a tile's pairs its own way.
    #[test]
    fn a_tile_on_64_lanes_is_the_tile_on_32() {
        let (h, _, rhs, elim) = ba_like(40, 300, 5);
        let sym = schur_symbolic(h.symbolic(), &elim).unwrap();
        let dev = device();
        for (wide, form) in wides_and_forms(&dev) {
            for groups in [1, 4] {
                let reduce = |lanes| {
                    let p = SchurPlan::reduction(&sym, h.symbolic(), 1, PLAN_MIN_OBSERVERS).unwrap();
                    let params = GpuSchurParams { tile_groups: Some(groups), ..form };
                    let mut g = GpuSchur::build_lanes(&dev, p.into(), h.symbolic().val_count(), wide.into(), lanes, &params, false).unwrap();
                    g.reduce(h.vals(), &rhs).unwrap();
                    g.download().unwrap()
                };
                let ((s64, r64), (s32, r32)) = (reduce(64), reduce(32));
                let (es, er) = (err_max(&s64, &s32), err_max(&r64, &r32));
                assert!(es < 1e-12 && er < 1e-12, "{wide:?}, {form:?}, {groups} groups: S {es}, rhs {er}");
            }
        }
    }

    #[test]
    fn the_reduced_solve_solves_the_whole_system() {
        for wide in wides(&*device()) {
            the_reduced_solve_solves_the_whole_system_in(wide);
        }
    }

    fn the_reduced_solve_solves_the_whole_system_in(wide: Wide) {
        let (h, dense, rhs, _, sym, sn) = setup(40, 300, 9);
        let n = h.symbolic().ncols();
        let dev = device();
        let mut g = GpuSchur::new(&dev, &sym, h.symbolic(), wide).unwrap();
        for (precision, refine, tol) in solve_settings(&dev) {
            let mut f = factor(&dev, precision, &sn, &sym.s, wide);
            let mut delta = vec![0.0f64; n];
            let stats = g.solve(&mut f, h.vals(), &rhs, refine, &mut delta).unwrap();
            let res = rel_residual(&dense, n, &delta, &rhs);
            assert!(res < tol, "{precision:?}: residual {res}");
            if refine.is_some() {
                assert!(stats.steps > 0 && !stats.short && stats.rnorm <= 1e-10 * stats.bnorm, "{stats:?}");
            } else {
                assert_eq!(stats.steps, 0);
            }
            // a second solve of the same structure
            let mut delta2 = vec![0.0f64; n];
            g.solve(&mut f, h.vals(), &rhs, refine, &mut delta2).unwrap();
            assert!(rel_residual(&dense, n, &delta2, &rhs) < tol);
        }
    }

    /// The reduced right-hand side is the CPU's and the solve solves the
    /// whole system where the coupling tiles are all of the largest widths,
    /// where some are narrower on either side, and where the largest has
    /// more values (12 x 3) than k_schur_backsub loads at once.
    #[test]
    fn coupling_tiles_of_every_size_solve_the_whole_system() {
        let dev = device();
        // kept blocks of 6 columns, the last of `shared` where not 0
        for (shared, uniform) in [(0, true), (2, false), (10, true), (10, false), (12, false)] {
            let (h, dense, rhs, elim) = if uniform { ba_like_uniform(20, 150, shared, 4) } else { ba_like_shared(20, 150, shared, 4) };
            let sym = schur_symbolic(h.symbolic(), &elim).unwrap();
            let sn = SupernodalSymbolic::new(&sym.s, Some(&nd_block_order(&sym.s)), &SupernodalParams::default()).unwrap();
            let mut s_cpu = sym.alloc_s::<f64>();
            let mut rhs_cpu = vec![0.0f64; sym.kept_size()];
            schur_reduce(&sym, &h, &rhs, &mut SchurContext::new(), &mut s_cpu, &mut rhs_cpu).unwrap();
            let n = h.symbolic().ncols();
            for wide in wides(&*dev) {
                let mut g = GpuSchur::new(&dev, &sym, h.symbolic(), wide).unwrap();
                g.reduce(h.vals(), &rhs).unwrap();
                let er = err_max(&g.download().unwrap().1, &rhs_cpu);
                assert!(er < 1e-12, "shared {shared}, uniform {uniform}, {wide:?}: rhs err/max {er}");
                for (precision, refine, tol) in solve_settings(&dev) {
                    let mut f = factor(&dev, precision, &sn, &sym.s, wide);
                    let mut delta = vec![0.0f64; n];
                    g.solve(&mut f, h.vals(), &rhs, refine, &mut delta).unwrap();
                    let res = rel_residual(&dense, n, &delta, &rhs);
                    assert!(res < tol, "shared {shared}, uniform {uniform}, {wide:?}, {precision:?}: residual {res}");
                }
            }
        }
    }

    /// With nothing eliminated S is H: the reduction solves the whole
    /// system, refinement included.
    #[test]
    fn nothing_eliminated_solves_the_whole_system() {
        for wide in wides(&*device()) {
            nothing_eliminated_solves_the_whole_system_in(wide);
        }
    }

    /// An f32 root's whole system (f32 values, the f32 reduction): S is H
    /// in f32, and the f32 factor solves it to single precision, the step
    /// in f32.
    #[test]
    fn an_f32_whole_system_solves_in_f32() {
        let (h, dense, rhs, _) = ba_like(30, 200, 5);
        let n = h.symbolic().ncols();
        let h32: Vec<f32> = h.vals().iter().map(|&v| v as f32).collect();
        let r32: Vec<f32> = rhs.iter().map(|&v| v as f32).collect();
        let sn = SupernodalSymbolic::new(h.symbolic(), Some(&nd_block_order(h.symbolic())), &SupernodalParams::default()).unwrap();
        let dev = device();
        for wide in wides(&*dev) {
            let params = GpuSchurParams { f32_reduction: true, ..Default::default() };
            let mut g = GpuSchur::whole_with_params(&dev, h.symbolic(), Values::f32(wide), &params).unwrap();
            assert!(g.f32_reduction() && g.reduced().is_f32());
            g.reduce(&h32, &r32).unwrap();
            let (s, r) = g.download().unwrap();
            assert!(s.iter().chain(&r).all(|&v| v as f32 as f64 == v), "{wide:?}: S and the right-hand side in f32");
            assert_eq!(r, r32.iter().map(|&v| v as f64).collect::<Vec<_>>(), "{wide:?}: the right-hand side is the gradient");
            let mut f = factor(&dev, GpuPrecision::F32, &sn, h.symbolic(), wide);
            let mut delta = vec![0.0f32; n];
            g.solve(&mut f, &h32, &r32, None, &mut delta).unwrap();
            let delta: Vec<f64> = delta.iter().map(|&v| v as f64).collect();
            let res = rel_residual(&dense, n, &delta, &rhs);
            assert!(res < 1e-5, "{wide:?}: residual {res}");
        }
    }

    fn nothing_eliminated_solves_the_whole_system_in(wide: Wide) {
        let (h, dense, rhs, _) = ba_like(30, 200, 5);
        let n = h.symbolic().ncols();
        let order = nd_block_order(h.symbolic());
        let sn = SupernodalSymbolic::new(h.symbolic(), Some(&order), &SupernodalParams::default()).unwrap();
        let dev = device();
        let mut g = GpuSchur::whole(&dev, h.symbolic(), wide).unwrap();
        for (precision, refine, tol) in solve_settings(&dev) {
            let mut f = factor(&dev, precision, &sn, h.symbolic(), wide);
            for _ in 0..2 {
                let mut delta = vec![0.0f64; n];
                let stats = g.solve(&mut f, h.vals(), &rhs, refine, &mut delta).unwrap();
                let res = rel_residual(&dense, n, &delta, &rhs);
                assert!(res < tol, "{precision:?}: residual {res}");
                if refine.is_some() {
                    assert!(stats.steps > 0 && !stats.short, "{stats:?}");
                }
            }
        }
    }

    /// The refinement decides on the device: it stops once below the
    /// tolerance, launched steps after that doing nothing; with a tolerance
    /// it cannot reach it stops at the first step that does not reduce the
    /// residual, and undoes that step.
    #[test]
    fn the_refinement_stops_on_the_device() {
        for wide in wides(&*device()) {
            the_refinement_stops_on_the_device_in(wide);
        }
    }

    /// A residual norm that is not a number is not a converged solve: a
    /// right-hand side with a NaN leaves the refinement short of its
    /// tolerance, whatever the comparisons with a NaN say.
    #[test]
    fn a_nan_residual_is_not_a_converged_refinement() {
        for wide in wides(&*device()) {
            let (h, _, mut rhs, _, sym, sn) = setup(40, 300, 9);
            let n = h.symbolic().ncols();
            let dev = device();
            let mut g = GpuSchur::new(&dev, &sym, h.symbolic(), wide).unwrap();
            let mut f = factor(&dev, GpuPrecision::F32, &sn, &sym.s, wide);
            rhs[n / 2] = f64::NAN;
            let mut delta = vec![0.0f64; n];
            let stats = g.solve(&mut f, h.vals(), &rhs, Some((12, 1e-10)), &mut delta).unwrap();
            assert!(stats.short && stats.rnorm.is_nan(), "{wide:?}: {stats:?}");
        }
    }

    fn the_refinement_stops_on_the_device_in(wide: Wide) {
        let (h, dense, rhs, _, sym, sn) = setup(40, 300, 9);
        let n = h.symbolic().ncols();
        let dev = device();
        let mut g = GpuSchur::new(&dev, &sym, h.symbolic(), wide).unwrap();
        let mut f = factor(&dev, GpuPrecision::F32, &sn, &sym.s, wide);
        let mut delta = vec![0.0f64; n];
        let reached = g.solve(&mut f, h.vals(), &rhs, Some((12, 1e-10)), &mut delta).unwrap();
        assert!(reached.steps > 0 && reached.steps < 12 && !reached.short, "{reached:?}");
        let res = rel_residual(&dense, n, &delta, &rhs);
        assert!(res < 1e-8, "residual {res}");
        let mut delta0 = vec![0.0f64; n];
        let stalled = g.solve(&mut f, h.vals(), &rhs, Some((40, 0.0)), &mut delta0).unwrap();
        assert!(stalled.short && stalled.steps > reached.steps && stalled.steps < 40, "{stalled:?}");
        assert!(stalled.rnorm <= reached.rnorm, "{stalled:?} against {reached:?}");
        let res0 = rel_residual(&dense, n, &delta0, &rhs);
        assert!(res0 < 1e-8, "residual {res0} after the undone step");
    }

    /// The kernels whose lanes are a kept block's rows give the same sums
    /// over any number of warps a block: the reduced right-hand side is the
    /// CPU's, and a refined solve (its residuals by `k_symv_sub`) solves
    /// the system, with 1 warp, with a count that is no power of two, and
    /// with as many as leave most warps without an item.
    #[test]
    fn the_kept_blocks_kernels_sum_the_same_over_any_warps() {
        let (h, dense, rhs, _, sym, sn) = setup(40, 300, 9);
        let n = h.symbolic().ncols();
        let mut s_cpu = sym.alloc_s::<f64>();
        let mut rhs_cpu = vec![0.0f64; sym.kept_size()];
        schur_reduce(&sym, &h, &rhs, &mut SchurContext::new(), &mut s_cpu, &mut rhs_cpu).unwrap();
        let dev = device();
        let wide = wide(&*dev);
        for warps in [1u32, 3, 8, 32] {
            let params = GpuSchurParams { kept_warps: Some(warps), ..Default::default() };
            let mut g = GpuSchur::with_params(&dev, &sym, h.symbolic(), wide, &params).unwrap();
            g.reduce(h.vals(), &rhs).unwrap();
            let er = err_max(&g.download().unwrap().1, &rhs_cpu);
            assert!(er < 1e-12, "{warps} warps: rhs err/max {er}");
            let mut f = factor(&dev, GpuPrecision::F32, &sn, &sym.s, wide);
            let mut delta = vec![0.0f64; n];
            let stats = g.solve(&mut f, h.vals(), &rhs, Some((12, 1e-10)), &mut delta).unwrap();
            assert!(stats.steps > 0 && !stats.short, "{warps} warps: {stats:?}");
            let res = rel_residual(&dense, n, &delta, &rhs);
            assert!(res < 1e-8, "{warps} warps: residual {res}");
        }
    }

    /// The warps a kept block takes: about 8 items a group of lanes, a
    /// power of two from 1 to the most asked.
    #[test]
    fn the_kept_blocks_warps_follow_their_items() {
        // 372 cameras of 9 parameters (two groups a warp): 147 tiles of S
        // and 550 observers a block
        assert_eq!(kept_warps_for(54692, 372, 16, 8), 8);
        assert_eq!(kept_warps_for(550 * 372, 372, 16, 32), 32);
        assert_eq!(kept_warps_for(394 * 1723, 1723, 16, 32), 16);
        // a SLAM map's 900 poses of 6 (four groups a warp), 145 observers each
        assert_eq!(kept_warps_for(130823, 900, 8, 32), 4);
        assert_eq!(kept_warps_for(40 * 100, 100, 16, 8), 2);
        assert_eq!(kept_warps_for(5 * 100, 100, 8, 8), 1);
        assert_eq!(kept_warps_for(0, 0, 4, 8), 1);
    }

    /// `h2` and `dense2`: the diagonal of every diagonal tile scaled by 1.5.
    fn damped(h: &Matrix, dense: &[f64]) -> (Matrix, Vec<f64>) {
        let hs = h.symbolic().clone();
        let n = hs.ncols();
        let mut h2 = h.clone();
        for blk in 0..hs.nblk_cols() {
            let t = hs.col_range(blk).find(|&b| hs.blk_row(b) == blk).unwrap();
            let (w, _) = hs.block_dims(t);
            let base = hs.val_range(t).start;
            for i in 0..w {
                h2.vals_mut()[base + i * w + i] *= 1.5;
            }
        }
        let mut dense2 = dense.to_vec();
        for i in 0..n {
            dense2[i + i * n] *= 1.5;
        }
        (h2, dense2)
    }

    /// The second solve with a factor and a refinement setting replays the
    /// graph the first captured, against new values, and lands exactly where
    /// the launched kernels land; a new factor or another refinement setting
    /// is captured anew.
    #[test]
    fn replayed_solves_match_launched_ones() {
        for wide in wides(&*device()) {
            replayed_solves_match_launched_ones_in(wide);
        }
    }

    fn replayed_solves_match_launched_ones_in(wide: Wide) {
        let (h, dense, rhs, _, sym, sn) = setup(40, 300, 9);
        let n = h.symbolic().ncols();
        let dev = device();
        // another damping: the replay must see the values written before it
        let (h2, dense2) = damped(&h, &dense);
        for precision in precisions(&*dev) {
            let refine = (precision == GpuPrecision::F32).then_some((4, 1e-10));
            let mut launched = GpuSchur::new(&dev, &sym, h.symbolic(), wide).unwrap();
            launched.use_graphs(false);
            let mut fl = factor(&dev, precision, &sn, &sym.s, wide);
            let mut g = GpuSchur::new(&dev, &sym, h.symbolic(), wide).unwrap();
            let mut f = factor(&dev, precision, &sn, &sym.s, wide);
            for (round, (hm, dm)) in [(&h, &dense), (&h2, &dense2), (&h, &dense)].into_iter().enumerate() {
                let (mut a, mut b) = (vec![0.0f64; n], vec![0.0f64; n]);
                let sa = launched.solve(&mut fl, hm.vals(), &rhs, refine, &mut a).unwrap();
                let sb = g.solve(&mut f, hm.vals(), &rhs, refine, &mut b).unwrap();
                assert!(!launched.replayed());
                assert_eq!(g.replayed(), round > 0, "{precision:?} round {round}");
                assert_eq!(sa.steps, sb.steps);
                let res = rel_residual(dm, n, &b, &rhs);
                assert!(res < 1e-8, "{precision:?} round {round}: residual {res}");
                let dx = a.iter().zip(&b).fold(0.0f64, |m, (x, y)| m.max((x - y).abs())) / a.iter().fold(0.0f64, |m, x| m.max(x.abs()));
                assert!(dx < 1e-12, "{precision:?} round {round}: replay against launches {dx}");
            }
            // another factor of the same structure, then another refinement setting
            let mut f2 = factor(&dev, precision, &sn, &sym.s, wide);
            let mut d = vec![0.0f64; n];
            g.solve(&mut f2, h.vals(), &rhs, refine, &mut d).unwrap();
            assert!(!g.replayed());
            g.solve(&mut f2, h.vals(), &rhs, Some((2, 1e-10)), &mut d).unwrap();
            assert!(!g.replayed());
            g.solve(&mut f2, h.vals(), &rhs, Some((2, 1e-10)), &mut d).unwrap();
            assert!(g.replayed());
            assert!(rel_residual(&dense, n, &d, &rhs) < 1e-8);
        }
    }

    /// The launches alone, from values written at the targets, read back
    /// through the views, give what `solve` gives; and a graph the caller
    /// captures of them replays to the same; so do its three stages
    /// launched one after another.
    #[test]
    fn the_launches_alone_match_solve() {
        for wide in wides(&*device()) {
            the_launches_alone_match_solve_in(wide);
        }
    }

    fn the_launches_alone_match_solve_in(wide: Wide) {
        let (h, _, rhs, _, sym, sn) = setup(30, 250, 4);
        let n = h.symbolic().ncols();
        let dev = device();
        let refine = Some((4usize, 1e-10f64));
        let mut g = GpuSchur::new(&dev, &sym, h.symbolic(), wide).unwrap();
        g.use_graphs(false);
        let mut f = factor(&dev, GpuPrecision::F32, &sn, &sym.s, wide);
        let mut want = vec![0.0f64; n];
        let stats = g.solve(&mut f, h.vals(), &rhs, refine, &mut want).unwrap();
        // fresh blocks, the inputs written at the targets
        let mut g = GpuSchur::new(&dev, &sym, h.symbolic(), wide).unwrap();
        let f = factor(&dev, GpuPrecision::F32, &sn, &sym.s, wide);
        g.upload(h.vals(), &rhs).unwrap();
        let held: Vec<f64> = h.vals().iter().map(|&v| wide.value(wide.bits(v))).collect();
        assert_eq!(g.h_values().unwrap(), held, "the values as the wide scalar holds them");
        let read_result = |g: &GpuSchur<TestDevice>| {
            let mut step = vec![0.0f64; n];
            let mut bytes = vec![0u8; 8 * n];
            let mut status = vec![0u8; STATUS_BYTES];
            let (b, at) = g.step_view();
            dev.read(b, at, &mut bytes).unwrap();
            wide.decode(&bytes, &mut step);
            let (b, at) = g.status_view();
            dev.read(b, at, &mut status).unwrap();
            (step, g.outcome(&status, refine).unwrap())
        };
        g.launch(&f, refine).unwrap();
        let (step, got) = read_result(&g);
        assert_eq!(got.steps, stats.steps);
        let dx = err_max(&step, &want);
        assert!(dx < 1e-12, "launches against solve: {dx}");
        let graph = dev.capture(|| g.launch(&f, refine)).unwrap();
        dev.replay(&graph).unwrap();
        let (step2, got2) = read_result(&g);
        assert_eq!(got2.steps, stats.steps);
        assert!(err_max(&step2, &want) < 1e-12);
        assert_eq!(g.graph_key(&f, refine), g.graph_key(&f, Some((4, 1e-10))));
        assert_ne!(g.graph_key(&f, refine), g.graph_key(&f, Some((3, 1e-10))));
        // the three stages one after another are the attempt: on fresh
        // blocks, so nothing of the launches above is read
        let mut g = GpuSchur::new(&dev, &sym, h.symbolic(), wide).unwrap();
        let f = factor(&dev, GpuPrecision::F32, &sn, &sym.s, wide);
        g.upload(h.vals(), &rhs).unwrap();
        g.launch_reduce().unwrap();
        g.launch_factored(&f, refine).unwrap();
        g.launch_backsub().unwrap();
        let (step3, got3) = read_result(&g);
        assert_eq!(got3.steps, stats.steps);
        assert!(err_max(&step3, &want) < 1e-12, "the stages against solve");
    }

    /// The factor in W's place, both in a caller's block full of NaNs at
    /// every attempt: launched, recorded, replayed, and after a failed
    /// attempt, the step is the one with a storage each.
    #[test]
    fn a_factor_takes_the_place_of_w() {
        let dev = device();
        for wide in wides(&*dev) {
            a_factor_takes_the_place_of_w_in(&dev, wide);
        }
    }

    fn a_factor_takes_the_place_of_w_in(dev: &Arc<TestDevice>, wide: Wide) {
        let (h, dense, rhs, _, sym, sn) = setup(30, 400, 1);
        let n = h.symbolic().ncols();
        // and an f32 factor of an f32 reduction, unrefined, its blocks
        // eliminated at once and in batches
        let single = (GpuPrecision::F32, None, 1e-3);
        let settings = solve_settings(dev).into_iter().map(|s| (false, 1, s)).chain([(true, 1, single), (true, 5, single)]);
        for (f32_reduction, batches, (precision, refine, tol)) in settings {
            let params = GpuSchurParams { f32_reduction, batches, ..Default::default() };
            let mut own = GpuSchur::with_params(dev, &sym, h.symbolic(), wide, &params).unwrap();
            let mut own_f = factor(dev, precision, &sn, &sym.s, wide);
            assert_eq!(own_f.storage_bytes(), 0);
            let mut g = GpuSchur::with_external_w(dev, &sym, h.symbolic(), wide, &params).unwrap();
            let mut f = GpuFactor::without_storage(dev, precision, &sn, &sym.s, &Default::default(), wide).unwrap();
            let (w, bytes) = (g.external_w_bytes(), f.storage_bytes());
            assert!(w > 0 && bytes > 0);
            let (at, len) = (256, w.max(bytes));
            let mut lent = dev.alloc(at + len + 256).unwrap();
            let poison = vec![0xff; at + len + 256];
            // no storage, or not all of it: an error, nothing launched
            assert!(g.launch_factored(&f, refine).is_err());
            assert!(g.launch_factored_in(&f, &lent, at + 4..at + 4 + bytes, refine).is_err());
            assert!(g.launch_factored_in(&f, &lent, at..at + bytes - 1, refine).is_err());
            assert!(f.factorize(&vec![1.0; sym.s.val_count()]).is_err() && f.solve(&mut vec![1.0; sym.s.ncols()]).is_err(), "no room for a host matrix");
            let mut graph = None;
            for (round, lambda) in [1.0, 0.0, 3.0, 0.5].into_iter().enumerate() {
                // round 1: a matrix that is not positive definite
                let (damped, _) = damped(&h, &dense);
                let vals: Vec<f64> = damped.vals().iter().map(|v| if round == 1 { -v } else { v * (1.0 + lambda) }).collect();
                g.upload(&vals, &rhs).unwrap();
                dev.write(&mut lent, 0, &poison).unwrap();
                let attempt = || {
                    g.launch_reduce_with_w(&lent, at..at + len)?;
                    g.launch_factored_in(&f, &lent, at..at + len, refine)?;
                    g.launch_backsub()
                };
                match round {
                    0 | 1 => attempt().unwrap(),
                    2 => {
                        let made = dev.capture(attempt).unwrap();
                        dev.replay(&made).unwrap();
                        graph = Some(made);
                    }
                    _ => dev.replay(graph.as_ref().unwrap()).unwrap(),
                }
                let (mut step, mut status) = (vec![0u8; g.values().bytes() * n], [0u8; STATUS_BYTES]);
                let ((sb, sa), (tb, ta)) = (g.step_view(), g.status_view());
                dev.read_many(&mut [(sb, sa, &mut step[..]), (tb, ta, &mut status[..])]).unwrap();
                let (mut got, mut want) = (vec![0.0; n], vec![0.0; n]);
                g.values().decode(&step, &mut got);
                let solved = own.solve(&mut own_f, &vals, &rhs, refine, &mut want);
                assert_eq!(g.outcome(&status, refine).is_ok(), solved.is_ok(), "{wide:?}, {precision:?}, round {round}");
                assert_eq!(solved.is_ok(), round != 1);
                if solved.is_ok() {
                    let e = err_max(&got, &want);
                    assert!(e < tol, "{wide:?}, {precision:?}, {refine:?}, round {round}: {e}");
                }
                for edge in [0, at + len] {
                    let mut guard = [0; 256];
                    dev.read(&lent, edge, &mut guard).unwrap();
                    assert_eq!(guard, [0xff; 256], "written outside the lent range");
                }
            }
            drop(graph);
            // and with a storage of its own after all
            f.own_storage().unwrap();
            assert_eq!(f.storage_bytes(), 0);
            g.launch_factored(&f, refine).unwrap();
        }
    }

    /// Solves, their captures and replays included, allocate nothing: the
    /// blocks are made when the reduction and the factor are (from the
    /// device's pool once an earlier structure has filled it).
    #[test]
    fn solves_allocate_nothing() {
        for wide in wides(&*device()) {
            solves_allocate_nothing_in(wide);
        }
    }

    fn solves_allocate_nothing_in(wide: Wide) {
        let dev = device();
        for (np, nl, seed) in [(30, 400, 1u64), (60, 900, 2), (20, 200, 3)] {
            let (h, dense, rhs, _, sym, sn) = setup(np, nl, seed);
            let n = h.symbolic().ncols();
            let before = dev.allocations();
            let mut g = GpuSchur::new(&dev, &sym, h.symbolic(), wide).unwrap();
            let fresh = dev.allocations() - before;
            // the plan block, the expanded records and the work block
            if before == 0 {
                assert_eq!(fresh, 3);
            } else {
                assert!(fresh <= 3, "{fresh}");
            }
            let mut f = factor(&dev, GpuPrecision::F32, &sn, &sym.s, wide);
            let made = dev.allocations();
            let mut delta = vec![0.0f64; n];
            for _ in 0..3 {
                g.solve(&mut f, h.vals(), &rhs, Some((4, 1e-10)), &mut delta).unwrap();
                assert!(rel_residual(&dense, n, &delta, &rhs) < 1e-8);
            }
            assert!(g.replayed());
            assert_eq!(dev.allocations(), made, "no block made by a solve");
        }
    }

    /// A pivot that fails, in an eliminated block or in S, comes back with
    /// the solve's result and leaves the step as it was; the next solve of
    /// the same objects starts clean.
    #[test]
    fn bad_pivots_are_reported_with_the_result() {
        for wide in wides(&*device()) {
            bad_pivots_are_reported_with_the_result_in(wide);
        }
    }

    fn bad_pivots_are_reported_with_the_result_in(wide: Wide) {
        let (good, dense, rhs, elim, sym, sn) = setup(10, 30, 2);
        let n = good.symbolic().ncols();
        let asym = good.symbolic().clone();
        let diag0 = |blk: usize| asym.val_range(asym.col_range(blk).find(|&b| asym.blk_row(b) == blk).unwrap()).start;
        let dev = device();
        let mut g = GpuSchur::new(&dev, &sym, &asym, wide).unwrap();
        for precision in precisions(&*dev) {
            let mut f = factor(&dev, precision, &sn, &sym.s, wide);
            let refine = (precision == GpuPrecision::F32).then_some((4, 1e-10));
            // an eliminated block
            let e = elim[3];
            let mut h = good.clone();
            h.vals_mut()[diag0(e)] = -1.0;
            assert!(matches!(g.reduce(h.vals(), &rhs), Err(GpuSchurError::Eliminated { block }) if block == e));
            let mut delta = vec![7.0f64; n];
            let err = g.solve(&mut f, h.vals(), &rhs, refine, &mut delta).unwrap_err();
            assert!(matches!(err, GpuSchurError::Eliminated { block } if block == e), "{err:?}");
            assert!(delta.iter().all(|&v| v == 7.0), "the step is left as it was");
            // a kept block: S(k, k) is H(k, k) less a semidefinite sum
            let k = sym.kept[0] as usize;
            let mut h = good.clone();
            h.vals_mut()[diag0(k)] = -1e8;
            let err = g.solve(&mut f, h.vals(), &rhs, refine, &mut delta).unwrap_err();
            assert!(matches!(err, GpuSchurError::Reduced), "{err:?}");
            // and the good matrix again
            g.solve(&mut f, good.vals(), &rhs, refine, &mut delta).unwrap();
            assert!(rel_residual(&dense, n, &delta, &rhs) < 1e-8);
        }
    }

    /// At BA widths (eliminated blocks of 3, kept of 6) the per-thread
    /// arrays stay in registers: no kernel uses local memory (a GPU's), on
    /// 1, 2, 4 and 8 lane groups a unit, and in batches.
    #[test]
    #[cfg(any(feature = "cuda", feature = "hip"))]
    fn the_kernels_keep_their_arrays_in_registers() {
        for wide in wides(&*device()) {
            the_kernels_keep_their_arrays_in_registers_in(wide);
        }
    }

    #[cfg(any(feature = "cuda", feature = "hip"))]
    fn the_kernels_keep_their_arrays_in_registers_in(wide: Wide) {
        let (h, _, _, _, sym, _) = setup(10, 30, 2);
        // reduced at once with each, in batches with one lane group
        let shapes = [(1, 1), (2, 1), (4, 1), (8, 1), (1, 3)];
        let shapes = shapes.into_iter().flat_map(|g| forms().map(|f| (g, f))).flat_map(|(g, f)| [(g, f, false), (g, f, true)]);
        let mut spills = Vec::new();
        for ((groups, batches), form, f32_reduction) in shapes {
            let params = GpuSchurParams { tile_groups: Some(groups), batches, f32_reduction, ..form };
            let g = GpuSchur::with_params(&device(), &sym, h.symbolic(), wide, &params).unwrap();
            let k = &g.k;
            for (name, kernel) in [("elim", &k.elim), ("w", &k.w), ("tiles", &k.tiles), ("tile_parts", &k.tile_parts), ("rhs", &k.rhs), ("backsub", &k.backsub), ("pairs", &k.pairs), ("kobs", &k.kobs), ("kt", &k.kt), ("base", &k.base)] {
                let bytes = kernel.local_bytes().unwrap();
                if bytes > 0 {
                    let (root_w, row_lanes) = (form.root_w, form.row_lanes);
                    spills.push(format!("k_schur_{name}: {bytes} bytes at {} registers, {groups} tile groups, {batches} batches, f32_reduction {f32_reduction}, root_w {root_w:?}, row_lanes {row_lanes:?}", kernel.registers().unwrap()));
                }
            }
        }
        assert!(spills.is_empty(), "{wide:?}, in local memory:\n{}", spills.join("\n"));
        // the largest coupling tile k_schur_backsub loads at once: 10 x 3
        let (h, _, _, elim) = ba_like_shared(10, 30, 10, 2);
        let sym = schur_symbolic(h.symbolic(), &elim).unwrap();
        for f32_reduction in [false, true] {
            let params = GpuSchurParams { f32_reduction, ..Default::default() };
            let g = GpuSchur::with_params(&device(), &sym, h.symbolic(), wide, &params).unwrap();
            for (name, kernel) in [("rhs", &g.k.rhs), ("backsub", &g.k.backsub)] {
                assert_eq!(kernel.local_bytes().unwrap(), 0, "k_schur_{name}, {wide:?}, f32_reduction {f32_reduction}, 10 x 3 tiles");
            }
        }
    }

}
