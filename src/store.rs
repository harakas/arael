//! The block store: what the generated sweeps and the solver share.
//!
//! Inner API. Everything here is public so that the code `#[arael(root)]`
//! generates can reach it and so that it can be read, and none of it is
//! stable: it changes with the macro. A model declares its blocks with
//! the markers in [`crate::model`](mod@crate::model) (`SelfBlock`,
//! `CrossBlock`) and never
//! names anything in this module; a solver reaches it through
//! [`Context`].
//!
//! Per root the macro generates a `<Root>Blocks` struct holding one
//! [`SelfBlockArray`] per entity container with a self block and one
//! [`CrossBlockArray`] (or [`VarCrossBlockArray`] for a `VarCrossBlock`
//! field) per cross-block field, plus the COO list. A
//! [`Context`] owns one such store per thread,
//! type-erased behind [`BlockStore`], and a [`Cut`] says which slot range
//! of each walk a store covers. A sweep takes its store, walks the ranges
//! [`Leaves`] gives it, and writes through the arrays; the join scatters
//! the stores into the Hessian with the positions a [`HessianBinder`]
//! bound.

use std::any::Any;
use std::time::Duration;
#[cfg(target_arch = "wasm32")]
use web_time::Instant;
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;

use arael_faer::{value_index, ValueIndex};
use crate::threads::{Context, ParTiming};

// ---------------------------------------------------------------------------
// Walking part of a container
// ---------------------------------------------------------------------------

/// A container a sweep can walk part of: the five shapes a constraint
/// or entity collection takes, each able to yield a slot range.
pub trait Leaves {
    type Item;
    /// Number of index slots (an arena counts its free slots too).
    fn count(&self) -> usize;
    /// Every live item with its slot index, in container order. The cut
    /// is built over this: a weight per unit, and the slot it falls on.
    fn each(&self, f: impl FnMut(u32, &Self::Item));
    /// The live items of the slot range `[lo, hi)`, in container order.
    ///
    /// Slots, not positions, so a range means the same thing whether or
    /// not the container has holes, and `hi` clamps to [`count`](Self::count).
    /// This is how a sweep walks part of a container: `0 .. count()` is the
    /// whole of it and has to cost what the plain iterator costs.
    fn range_iter(&self, lo: u32, hi: u32) -> impl Iterator<Item = &Self::Item>;
}

impl<T> Leaves for std::vec::Vec<T> {
    type Item = T;
    fn count(&self) -> usize { self.len() }
    fn each(&self, mut f: impl FnMut(u32, &T)) {
        for (i, x) in self.iter().enumerate() { f(i as u32, x); }
    }
    #[inline(always)]
    fn range_iter(&self, lo: u32, hi: u32) -> impl Iterator<Item = &T> {
        let hi = (hi as usize).min(self.len());
        let lo = (lo as usize).min(hi);
        self[lo..hi].iter()
    }
}

impl<T> Leaves for crate::refs::Vec<T> {
    type Item = T;
    fn count(&self) -> usize { self.len() }
    fn each(&self, mut f: impl FnMut(u32, &T)) {
        for (i, x) in self.iter().enumerate() { f(i as u32, x); }
    }
    #[inline(always)]
    fn range_iter(&self, lo: u32, hi: u32) -> impl Iterator<Item = &T> {
        self.range(lo, hi)
    }
}

impl<T> Leaves for crate::refs::Deque<T> {
    type Item = T;
    fn count(&self) -> usize { self.len() }
    fn each(&self, mut f: impl FnMut(u32, &T)) {
        for (i, x) in self.iter().enumerate() { f(i as u32, x); }
    }
    #[inline(always)]
    fn range_iter(&self, lo: u32, hi: u32) -> impl Iterator<Item = &T> {
        self.range(lo, hi)
    }
}

impl<T> Leaves for crate::refs::Arena<T> {
    type Item = T;
    fn count(&self) -> usize { self.slot_count() }
    fn each(&self, mut f: impl FnMut(u32, &T)) {
        for (r, x) in self.iter_refs() { f(r.index(), x); }
    }
    #[inline(always)]
    fn range_iter(&self, lo: u32, hi: u32) -> impl Iterator<Item = &T> {
        self.iter_range(lo, hi)
    }
}

impl<T> Leaves for Option<T> {
    type Item = T;
    fn count(&self) -> usize { 1 }
    fn each(&self, mut f: impl FnMut(u32, &T)) {
        if let Some(x) = self { f(0, x); }
    }
    #[inline(always)]
    fn range_iter(&self, lo: u32, hi: u32) -> impl Iterator<Item = &T> {
        // One slot, taken or not.
        let live = lo == 0 && hi > 0;
        self.as_ref().filter(|_| live).into_iter()
    }
}


// ---------------------------------------------------------------------------
// The clock
// ---------------------------------------------------------------------------

/// A clock the timing turns on: `start` reads the time only then, so a
/// solve without timing makes no clock calls at all.
#[derive(Clone, Copy, Debug)]
pub struct Clock {
    on: bool,
}

impl Clock {
    /// A clock that reads the time only when `on`.
    #[inline]
    pub fn new(on: bool) -> Self { Clock { on } }

    /// The start time, `None` when off.
    #[inline]
    pub fn start(self) -> Option<Instant> {
        if self.on { Some(Instant::now()) } else { None }
    }

    /// The time since `started`; zero when off.
    #[inline]
    pub fn stop(self, started: Option<Instant>) -> Duration {
        started.map_or(Duration::ZERO, |t| t.elapsed())
    }
}


// ---------------------------------------------------------------------------
// The stores a context holds
// ---------------------------------------------------------------------------

/// A root's generated block store, held type-erased so the context does
/// not name it. `Send + Sync` so a root may keep a context in a field
/// and stay `Sync` for the dispatch.
pub(crate) trait AnyStore: Any + Send + Sync {
    fn store_any(&self) -> &dyn Any;
    fn store_any_mut(&mut self) -> &mut dyn Any;
    fn store_clone(&self) -> Box<dyn AnyStore>;
    /// The footprints of the first `n` stores held.
    fn store_footprints(&self, n: usize) -> std::vec::Vec<StoreFootprint>;
}

/// What a store holds: its block counts and the bytes of its arrays.
/// Summed over a solve's stores and set against the whole model, it
/// says how much the split stores duplicate: a self block every store
/// whose range touches its entity claims, a cross block exactly one
/// store holds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StoreFootprint {
    /// Self blocks held (entities with a tile and a gradient stash).
    pub self_blocks: usize,
    /// Cross blocks held.
    pub cross_blocks: usize,
    /// COO entries held after the last sweep.
    pub coo_entries: usize,
    /// Bytes of the arrays, including any scratch for the gradient merge.
    pub bytes: usize,
}

impl StoreFootprint {
    /// Add another store's footprint to this one.
    pub fn add(&mut self, other: StoreFootprint) {
        self.self_blocks += other.self_blocks;
        self.cross_blocks += other.cross_blocks;
        self.coo_entries += other.coo_entries;
        self.bytes += other.bytes;
    }

    /// The sum over stores.
    pub fn sum<'a>(stores: impl IntoIterator<Item = &'a StoreFootprint>) -> StoreFootprint {
        let mut total = StoreFootprint::default();
        for s in stores { total.add(*s); }
        total
    }
}

/// What a generated block store is: the macro implements it on the type
/// it emits per root.
pub trait BlockStore: Clone + Default + Send + Sync + 'static {
    /// The store's block counts and bytes.
    fn footprint(&self) -> StoreFootprint;
}

impl<S: BlockStore> AnyStore for S {
    fn store_any(&self) -> &dyn Any { self }
    fn store_any_mut(&mut self) -> &mut dyn Any { self }
    fn store_clone(&self) -> Box<dyn AnyStore> { Box::new(self.clone()) }
    fn store_footprints(&self, _n: usize) -> std::vec::Vec<StoreFootprint> { vec![self.footprint()] }
}

// The context's payload is the whole list, not one store. Spelled out
// rather than blanket: a blanket over `Any + Send + Sync + Clone` also
// covers `&Box<dyn AnyStore>`, and method calls stop derefing to the
// trait object.
impl<S: BlockStore> AnyStore for std::vec::Vec<S> {
    fn store_any(&self) -> &dyn Any { self }
    fn store_any_mut(&mut self) -> &mut dyn Any { self }
    fn store_clone(&self) -> Box<dyn AnyStore> { Box::new(self.clone()) }
    fn store_footprints(&self, n: usize) -> std::vec::Vec<StoreFootprint> {
        self[..n.min(self.len())].iter().map(|s| s.footprint()).collect()
    }
}


// ---------------------------------------------------------------------------
// The context's stores
// ---------------------------------------------------------------------------

/// What the generated code and the solve use: a root sizes and fills
/// its stores in `begin_with_context` and reads them back per sweep, the
/// solve records what its hooks do. A user of [`Context`] needs none of
/// these.
impl Context {
    /// Record that this solve's extended hook pushes COO entries, so its
    /// Hessian pattern is only knowable after a compute. Set once per
    /// solve, before the first assembly.
    pub fn set_runtime_coo(&mut self, on: bool) { self.runtime_coo = on; }

    /// Whether the hook pushes COO entries (see
    /// [`set_runtime_coo`](Self::set_runtime_coo)).
    pub fn runtime_coo(&self) -> bool { self.runtime_coo }

    /// Whether the context holds block stores, built by
    /// `begin_with_context` or by the first walk that needed them.
    pub fn has_blocks(&self) -> bool { self.blocks.is_some() }

    /// Drop the block stores, their cut and what they were built for: the
    /// next walk that needs them builds them again. A solve that assembles
    /// on a GPU starts so, and builds none.
    pub fn clear_blocks(&mut self) {
        self.blocks = None;
        self.blocks_len = 0;
        self.shape.clear();
        self.keep = 0;
        self.cut.clear();
        self.whole = StoreFootprint::default();
    }

    /// Where this solve's sweeps spent their time, as the sweeps record
    /// it; [`sweeps`](Self::sweeps) is the read for a user.
    pub fn sweep_timing(&self) -> &ParTiming { &self.sweeps }

    /// This root's Hessian block stores, if the context holds them: one
    /// per thread. A solve that threads nothing has exactly one, and
    /// every walk over the list reads the same whatever its length.
    pub fn blocks_list<S: BlockStore>(&self) -> Option<&[S]> {
        self.blocks.as_ref()
            .and_then(|b| b.store_any().downcast_ref::<std::vec::Vec<S>>())
            .map(|v| &v[..self.blocks_len.min(v.len())])
    }

    /// The stores of this solve, `n` of them, with the cut that divides
    /// the walks among them. Empty stores when the context held none or
    /// another root's; the generated build fills them.
    ///
    /// The list is never shortened, only re-lengthened: a solve with fewer
    /// stores than the last one keeps the spare allocations and uses the
    /// front of the list. The two come together because a build needs
    /// both and taking them one at a time would borrow the context twice.
    pub fn stores_mut<S: BlockStore>(&mut self, n: usize) -> (&mut [S], &Cut) {
        let n = n.max(1);
        let Context { blocks, blocks_len, cut, .. } = self;
        let v = ensure::<S>(blocks, blocks_len, n);
        (&mut v[..n], &*cut)
    }

    /// What a sweep needs from the context at once: the stores this solve
    /// is already using (without changing how many), the cut, and
    /// somewhere to record where the time went. Three disjoint fields,
    /// so one call rather than three borrows.
    pub fn sweep_parts_mut<S: BlockStore>(&mut self)
        -> (&mut [S], &Cut, &mut ParTiming)
    {
        let n = self.blocks_len.max(1);
        let Context { blocks, blocks_len, cut, sweeps, .. } = self;
        let v = ensure::<S>(blocks, blocks_len, n);
        (&mut v[..n], &*cut, sweeps)
    }

    /// How this solve's walks are divided among its stores.
    pub fn cut(&self) -> &Cut { &self.cut }

    /// The cut, to build.
    pub fn cut_mut(&mut self) -> &mut Cut { &mut self.cut }

    /// The shape the stores were built for: the model's count per block
    /// array, in array order. Empty until a build records one.
    pub fn shape(&self) -> &[u64] { &self.shape }

    /// What each of this solve's stores holds, in store order; empty
    /// when the context holds no stores.
    pub fn footprints(&self) -> std::vec::Vec<StoreFootprint> {
        self.blocks.as_ref().map_or_else(std::vec::Vec::new, |b| b.store_footprints(self.blocks_len.max(1)))
    }

    /// What one whole store of the model holds: the model's block
    /// counts and the bytes they take with nothing duplicated, as the
    /// build records it. Set against [`footprints`](Self::footprints)
    /// summed, the difference is what the split stores duplicate.
    pub fn whole(&self) -> StoreFootprint { self.whole }

    /// Record the whole model's footprint a build was made for.
    pub fn set_whole(&mut self, whole: StoreFootprint) { self.whole = whole; }

    /// Record the shape a build was made for.
    pub fn set_shape(&mut self, shape: &[u64]) {
        self.shape.clear();
        self.shape.extend_from_slice(shape);
    }

    /// The hash of the keep bits the stores were built with
    /// ([`Keep::hash`]): which cross blocks the kept constraints write. 0
    /// until a build records one, and for a model without guarded cross
    /// blocks.
    pub fn keep(&self) -> u64 { self.keep }

    /// Record the keep bits' hash a build was made with.
    pub fn set_keep(&mut self, keep: u64) { self.keep = keep; }
}

/// The store list for `S` in `blocks`, `n` long at least, replacing
/// another root's list if that is what was held; `blocks_len` records
/// how many of them the solve uses.
fn ensure<'a, S: BlockStore>(
    blocks: &'a mut Option<Box<dyn AnyStore>>,
    blocks_len: &mut usize,
    n: usize,
) -> &'a mut std::vec::Vec<S> {
    let holds = blocks.as_ref()
        .is_some_and(|b| b.store_any().is::<std::vec::Vec<S>>());
    if !holds {
        *blocks = Some(Box::new(std::vec::Vec::<S>::new()));
    }
    let v = blocks.as_mut().unwrap().store_any_mut()
        .downcast_mut::<std::vec::Vec<S>>().unwrap();
    if v.len() < n { v.resize_with(n, S::default); }
    *blocks_len = n;
    v
}


// ---------------------------------------------------------------------------
// The dispatch
// ---------------------------------------------------------------------------

/// What the threaded sweeps need of a root's model: every store's task
/// reads it at once, so it must be `Sync`. Every `Sync` type is one. A
/// generated root asserts it, so a root holding an `Rc` or a `Cell` is
/// told to opt out with `#[arael(root, seq)]`; the `Sync` error beside
/// it names the field.
#[diagnostic::on_unimplemented(
    message = "`{Self}` cannot be swept on several threads: it is not `Sync`",
    label = "this root's model is not `Sync`",
    note = "opt the root out of the threaded sweeps with `#[arael(root, seq)]`, \
            or replace the field that is not `Sync` (`Rc`, `Cell`, `RefCell`)"
)]
pub trait SweepsInParallel {}
#[diagnostic::do_not_recommend]
impl<T: Sync + ?Sized> SweepsInParallel for T {}

/// Run `f` over every store with the model, told which store it is so it
/// can take its own row of the cut: one task per store on the sweep
/// workers ([`crate::pool`]) when threaded, else in order on the calling
/// thread. The two forms do the same arithmetic in the same order per
/// store -- the region is what changes, not the work.
pub fn run_indexed<Mo: Sync + ?Sized, M: Send>(
    model: &Mo, par: bool, stores: &mut [M], f: impl Fn(&Mo, usize, &mut M) + Sync,
) {
    #[cfg(feature = "threads")]
    if par {
        crate::pool::run_over(stores, |i, m| f(model, i, m));
        return;
    }
    let _ = par;
    for (i, m) in stores.iter_mut().enumerate() {
        f(model, i, m);
    }
}
// ---------------------------------------------------------------------------
// The partition
// ---------------------------------------------------------------------------

/// The start of store `t`'s range when `n` slots are divided into `p`
/// contiguous ranges of about equal length; `t == p` gives `n`.
#[inline]
pub fn cut(n: usize, p: usize, t: usize) -> usize {
    (n * t).div_ceil(p)
}

/// How a solve's walks are divided among its stores.
///
/// One row per store, one entry per walk: the slot range that store
/// covers of that walk. An empty cut is the whole model in one store,
/// which is what a sequential solve uses and what every solve uses until
/// a cut is built for it -- every row then reads as the empty table
/// [`walk_range`] treats as "all of it".
#[derive(Clone, Debug, Default)]
pub struct Cut {
    /// `stores * walks` entries, one row per store.
    segments: std::vec::Vec<(u32, u32)>,
    walks: usize,
    stores: usize,
}

impl Cut {
    /// A cut dividing nothing: the whole model, one store.
    pub fn new() -> Self { Cut { segments: std::vec::Vec::new(), walks: 0, stores: 0 } }

    /// True while no cut has been built.
    pub fn is_empty(&self) -> bool { self.stores == 0 }

    /// The stores this cut divides the walks among.
    pub fn stores(&self) -> usize { self.stores }

    /// The walks it has a range for.
    pub fn walks(&self) -> usize { self.walks }

    /// Forget the cut: back to the whole model in one store. This is the
    /// single answer to "is a store a slice or all of it" -- an empty cut
    /// means whole, everywhere that asks.
    pub fn clear(&mut self) {
        self.segments.clear();
        self.stores = 0;
        self.walks = 0;
    }

    /// Start a cut of `walks` walks over `stores` stores, every range
    /// covering nothing until it is set. Keeps its allocation.
    pub fn reset(&mut self, stores: usize, walks: usize) {
        self.segments.clear();
        self.segments.resize(stores * walks, (0, 0));
        self.stores = stores;
        self.walks = walks;
    }

    /// Give store `s` the slot range `[lo, hi)` of walk `w`.
    pub fn set(&mut self, s: usize, w: usize, lo: u32, hi: u32) {
        self.segments[s * self.walks + w] = (lo, hi);
    }

    /// The ranges store `s` covers, one per walk. Empty while no cut has
    /// been built, which every walk reads as the whole of its container.
    #[inline]
    pub fn store(&self, s: usize) -> &[(u32, u32)] {
        if self.is_empty() { return &[]; }
        &self.segments[s * self.walks..(s + 1) * self.walks]
    }
}

/// The slot range walk `k` of a sweep should cover.
///
/// A sweep is handed one range per top-level walk, in the order the walks
/// are emitted. An empty table means the whole model, which is what the
/// sequential path passes and what every walk gets until a cut exists to
/// fill the table in: [`Leaves::range_iter`] clamps `u32::MAX` to the
/// container's length, so the full range is the plain walk.
#[inline(always)]
pub fn walk_range(segments: &[(u32, u32)], k: usize) -> (u32, u32) {
    if segments.is_empty() { (0, u32::MAX) } else { segments[k] }
}

/// The cross blocks a kept constraint writes: a bit per slot, per cross
/// array of which every writer has a guard. A kept constraint instance is
/// one whose guard is true.
///
/// The generated `__keep_bits` marks them once per store build; the fill
/// leaves the indices of an unmarked block unset, so its entry keeps its
/// slot, lists no Hessian cell and scatters nothing. An array with an
/// unguarded writer has no bits: all of its blocks are written.
///
/// ```ignore
/// let mut keep = Keep::new(&[edges.len()]);
/// keep.mark(0, 3);
/// assert!(keep.kept(0, 3) && !keep.kept(0, 4));
/// ```
#[derive(Clone, Debug, Default)]
pub struct Keep {
    bits: std::vec::Vec<std::vec::Vec<u64>>,
}

impl Keep {
    /// Nothing marked, `slots[k]` slots in array `k`.
    pub fn new(slots: &[usize]) -> Self {
        Keep { bits: slots.iter().map(|&n| std::vec![0u64; n.div_ceil(64)]).collect() }
    }

    /// Mark the block at `slot` of array `k`.
    #[inline]
    pub fn mark(&mut self, k: usize, slot: u32) {
        self.bits[k][(slot >> 6) as usize] |= 1u64 << (slot & 63);
    }

    /// Whether the block at `slot` of array `k` is marked.
    #[inline]
    pub fn kept(&self, k: usize, slot: u32) -> bool {
        (self.bits[k][(slot >> 6) as usize] >> (slot & 63)) & 1 != 0
    }

    /// A hash of the bits, 0 without any array: equal bits give an equal
    /// hash, and a context records it so a warm
    /// [`LmSession`](crate::simple_lm::LmSession) can tell a guard that
    /// changed without `invalidate()`.
    pub fn hash(&self) -> u64 {
        if self.bits.is_empty() {
            return 0;
        }
        let mut h = 0x9e37_79b9_7f4a_7c15u64;
        let mut mix = |w: u64| {
            h = (h ^ w).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            h ^= h >> 29;
        };
        for a in &self.bits {
            mix(a.len() as u64);
            for &w in a {
                mix(w);
            }
        }
        // 0 is the hash of no array
        h | 1
    }
}


// ---------------------------------------------------------------------------
// Hessian tiles and their positions
// ---------------------------------------------------------------------------

/// Upper triangle index: element (i,j) with i<=j in an NxN symmetric matrix.
#[inline]
fn tri_idx(n: usize, i: usize, j: usize) -> usize {
    i * (2 * n - i - 1) / 2 + j
}


/// One tiled block in the position stream: which block it is and where
/// its tile lies in the assembled value buffer. The tile is the dense
/// `rows` by `cols` rectangle the pattern stores for the block's cell,
/// column-major from `base` with the columns `stride` apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TileEntry {
    base: ValueIndex,
    /// Column stride and the TRANSPOSE and ZERO_TILE flags.
    stride: ValueIndex,
    /// The block's index in its array.
    index: u32,
    /// The store the block is in and the array of that store.
    store: u8,
    array: u8,
    rows: u8,
    cols: u8,
}

// A diagonal tile of stride s contains s*s values, so the two high
// stride bits are free even on the largest addressable Hessian.
const TRANSPOSE: ValueIndex = 1 << (ValueIndex::BITS - 1);
const ZERO_TILE: ValueIndex = TRANSPOSE >> 1;
const STRIDE_MASK: ValueIndex = !(TRANSPOSE | ZERO_TILE);

/// The scatter targets of a bound pattern: what every assembly of a
/// solve replays. Built by binding the root's block stores against the
/// pattern (`LmProblemInternals::bind_hessian_positions`) and closed
/// with [`finish`](Self::finish). The blocks keep nothing, so the stream
/// is the whole binding and a fresh set of blocks of the same shape
/// scatters through it as is.
///
/// Against a tile-expanded pattern ([`HessianBinder::Tiled`]) every
/// block binds to its tile. The tiles are sorted by where they lie in
/// the value buffer, so the blocks that land on one tile are neighbours
/// in the stream: the scatter writes the first of them over the tile
/// and adds the rest to it, and needs no zeroed buffer to add into. The
/// sorted stream is cut at segment starts (see [`HessianBinder::Tiled`])
/// into one range of the buffer per store, for the scatter to run on
/// every thread ([`scatter_tiles`]). The COO list has no tiles and scatters
/// through one position per entry after them. Against a pattern without
/// tiles ([`HessianBinder::Scalar`]) every block and the COO list bind
/// to one position per entry, and the stores replay them in walk order.
#[derive(Clone, Debug, Default)]
pub struct PositionStream {
    // Present only while binding into a permuted block matrix.
    pub(crate) grouping: Option<std::sync::Arc<arael_faer::schur::GroupedLayout>>,
    /// One position per entry for the blocks without a tile and the COO
    /// list, in walk order.
    positions: std::vec::Vec<ValueIndex>,
    /// The tiled blocks: in binding order until `finish`, by tile after.
    tiles: std::vec::Vec<TileEntry>,
    /// Per tiled block the first value index of its tile's segment
    /// ([`HessianBinder::Tiled`]). Emptied by `finish`, which cuts on it.
    segments: std::vec::Vec<ValueIndex>,
    /// Chunk `c` is the tiles `chunks[c].0..chunks[c + 1].0`, writing
    /// the value buffer from `chunks[c].1` up to `chunks[c + 1].1`; the
    /// last pair closes the table with `ValueIndex::MAX` for the
    /// buffer's end.
    chunks: std::vec::Vec<(u32, ValueIndex)>,
    /// How many cells of the value buffer the tiles write.
    covered: usize,
    /// How many stores the tiles were bound from.
    stores: usize,
    /// Whether the blocks bound to tiles.
    tiled: bool,
}

impl PositionStream {
    pub fn new() -> Self { Self::default() }

    /// The stream of a pattern given as one position per emitted entry,
    /// a [`CooMatrix::to_csc_with_map`](crate::simple_lm::CooMatrix::to_csc_with_map)
    /// map: the blocks and the COO list replay it in the order they
    /// emitted.
    pub fn from_map(map: &[ValueIndex]) -> Self {
        PositionStream { positions: map.to_vec(), ..Default::default() }
    }

    /// The per-entry positions.
    pub fn positions(&self) -> &[ValueIndex] { &self.positions }

    /// How many blocks bound to tiles.
    pub fn tiles(&self) -> usize { self.tiles.len() }

    /// Whether the blocks bound to tiles rather than to per-entry
    /// positions.
    pub fn tiled(&self) -> bool { self.tiled }

    /// Whether the tiles write every cell of a value buffer `len` long,
    /// so that the scatter needs no zeroing before it.
    pub fn covers(&self, len: usize) -> bool { self.tiled && self.covered == len }

    /// How many chunks the tiles are cut into.
    pub fn chunks(&self) -> usize { self.chunks.len().saturating_sub(1) }

    /// The bytes the stream holds.
    pub fn bytes(&self) -> usize {
        self.positions.len() * std::mem::size_of::<ValueIndex>()
            + self.tiles.len() * std::mem::size_of::<TileEntry>()
            + self.chunks.len() * std::mem::size_of::<(u32, ValueIndex)>()
    }

    pub(crate) fn push_position(&mut self, position: usize) {
        self.positions.push(value_index(position));
    }

    /// Room for `n` more tiles.
    pub(crate) fn reserve_tiles(&mut self, n: usize) {
        self.tiles.reserve(n);
        self.segments.reserve(n);
    }

    fn resolve(
        &self,
        bind: &mut dyn FnMut(u32, u32) -> (usize, usize, usize),
        row: u32,
        col: u32,
    ) -> (usize, usize, usize) {
        let (row, col) = match &self.grouping {
            None => (row, col),
            Some(layout) => (layout.to_solver()[row as usize], layout.to_solver()[col as usize]),
        };
        let (base, stride, segment) = bind(row.min(col), row.max(col));
        assert!(stride <= STRIDE_MASK as usize, "tile stride exceeds the Hessian index range");
        let stride = if row > col { stride | TRANSPOSE as usize } else { stride };
        (base, stride, segment)
    }

    /// Bind the lower rectangle of each grouped pair's diagonal tile.
    /// Every block binds above the diagonal, so no block writes there;
    /// the scatter writes it as zeros, as a self block writes its lower
    /// triangle, and the tiles still cover every cell of the buffer they
    /// reach. Call while the stream holds the layout, before
    /// [`finish`](Self::finish).
    pub(crate) fn bind_pair_lower(&mut self, bind: &mut dyn FnMut(u32, u32) -> (usize, usize, usize)) {
        let Some(layout) = self.grouping.clone() else { return };
        for p in layout.pair_spans() {
            let (base, stride, segment) = bind((p.start + p.first) as u32, p.start as u32);
            assert!(stride <= STRIDE_MASK as usize, "tile stride exceeds the Hessian index range");
            self.push_tile(base, stride | ZERO_TILE as usize, segment, 0, 0, 0, p.second, p.first);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn push_tile(
        &mut self, base: usize, stride: usize, segment: usize,
        store: usize, array: usize, index: usize, rows: usize, cols: usize,
    ) {
        assert!(store <= u8::MAX as usize && array <= u8::MAX as usize,
            "the position stream holds up to {} stores of {} arrays", u8::MAX as usize + 1, u8::MAX as usize + 1);
        assert!(rows <= u8::MAX as usize && cols <= u8::MAX as usize,
            "a tile of {} by {}: an entity's block spans up to {} parameters", rows, cols, u8::MAX);
        self.tiles.push(TileEntry {
            base: value_index(base), stride: value_index(stride), index: index as u32,
            store: store as u8, array: array as u8, rows: rows as u8, cols: cols as u8,
        });
        self.segments.push(value_index(segment));
    }

    /// An empty stream with this one's grouping, to bind a part of the
    /// stores into ([`bind_stores`]).
    #[cfg(feature = "threads")]
    fn part(&self) -> Self {
        PositionStream { grouping: self.grouping.clone(), ..Default::default() }
    }

    /// Append the bindings of `parts`, in their order, after this
    /// stream's: the stream binding their stores one after the other
    /// into this one gives. Before [`finish`](Self::finish).
    #[cfg(feature = "threads")]
    fn append(&mut self, parts: std::vec::Vec<PositionStream>) {
        self.positions.reserve(parts.iter().map(|p| p.positions.len()).sum());
        self.tiles.reserve(parts.iter().map(|p| p.tiles.len()).sum());
        self.segments.reserve(parts.iter().map(|p| p.segments.len()).sum());
        for mut part in parts {
            self.positions.append(&mut part.positions);
            self.tiles.append(&mut part.tiles);
            self.segments.append(&mut part.segments);
            self.tiled |= part.tiled;
        }
    }

    /// Close a binding from `stores` stores: sort the tiles by where
    /// they lie, count the cells they cover and cut them into `stores`
    /// chunks of about equal length. A chunk starts where a segment does,
    /// so no tile straddles two, and two chunks never write one cell.
    pub fn finish(&mut self, stores: usize) {
        self.finish_on(stores, 1);
    }

    /// [`finish`](Self::finish) on up to `threads` threads of the worker
    /// pool ([`crate::pool`]), each taking at least [`FINISH_MIN`] tiles:
    /// the same stream.
    pub fn finish_on(&mut self, stores: usize, threads: usize) {
        self.stores = stores;
        let n = self.tiles.len();
        #[cfg(not(feature = "threads"))]
        let threads = { let _ = threads; 1 };
        let parts = threads.min(n / FINISH_MIN).max(1);
        let bounds: std::vec::Vec<usize> = (0..=parts).map(|p| cut(n, parts, p)).collect();
        // By tile, and in binding order within one, so the sum over a
        // tile's blocks is in one fixed order: the tile's base over the
        // entry's place, as one key.
        let mut keys = vec![0u64; n];
        {
            let tiles = &self.tiles;
            let mut parts = arael_faer::cut_slices(&mut keys, &bounds);
            run_parts(&mut parts, |p, keys| {
                for (i, key) in keys.iter_mut().enumerate() {
                    let k = bounds[p] + i;
                    *key = ((tiles[k].base as u64) << 32) | k as u64;
                }
            });
        }
        arael_faer::sort_keys_threaded(&mut keys, 32..64, parts);
        // The tiles and their segments in the keys' order.
        let mut tiles: std::vec::Vec<TileEntry> = std::vec::Vec::with_capacity(n);
        let mut segments: std::vec::Vec<ValueIndex> = std::vec::Vec::with_capacity(n);
        {
            let (old_tiles, old_segments, keys) = (&self.tiles, &self.segments, &keys);
            let new_tiles = arael_faer::cut_slices(&mut tiles.spare_capacity_mut()[..n], &bounds);
            let new_segments = arael_faer::cut_slices(&mut segments.spare_capacity_mut()[..n], &bounds);
            let mut parts: std::vec::Vec<_> = new_tiles.into_iter().zip(new_segments).collect();
            run_parts(&mut parts, |p, (tiles, segments)| {
                for (i, (t, q)) in tiles.iter_mut().zip(segments.iter_mut()).enumerate() {
                    let at = (keys[bounds[p] + i] & 0xffff_ffff) as usize;
                    t.write(old_tiles[at]);
                    q.write(old_segments[at]);
                }
            });
        }
        // SAFETY: the parts cover 0..n, and each wrote every entry of
        // its range of both.
        unsafe {
            tiles.set_len(n);
            segments.set_len(n);
        }
        drop(keys);
        self.tiles = tiles;
        self.segments = std::vec::Vec::new();
        // Every block on a tile writes the whole of it, so all agree on
        // its shape, and the tile counts once.
        let mut covered = vec![0usize; parts];
        {
            let tiles = &self.tiles;
            run_parts(&mut covered, |p, covered| {
                for k in bounds[p]..bounds[p + 1] {
                    let t = &tiles[k];
                    if k > 0 && tiles[k - 1].base == t.base {
                        let p = &tiles[k - 1];
                        assert!((p.stride, p.rows, p.cols) == (t.stride, t.rows, t.cols),
                            "two blocks bound to one tile with different shapes");
                    } else {
                        *covered += t.rows as usize * t.cols as usize;
                    }
                }
            });
        }
        self.covered = covered.iter().sum();
        let k = stores.max(1);
        self.chunks.clear();
        let mut prev = 0usize;
        for c in 0..k {
            let mut at = cut(n, k, c).max(prev);
            while at > 0 && at < n && segments[at] == segments[at - 1] {
                at += 1;
            }
            self.chunks.push((at as u32, if at < n { segments[at] } else { ValueIndex::MAX }));
            prev = at;
        }
        self.chunks.push((n as u32, ValueIndex::MAX));
    }
}

/// The per-entry positions by entry: what a hand-written problem reads
/// its map through.
impl std::ops::Index<usize> for PositionStream {
    type Output = ValueIndex;
    fn index(&self, k: usize) -> &ValueIndex { &self.positions[k] }
}

/// A root's block store as the tiled scatter reads it: any block of any
/// of its arrays, written into its tile. The tile lies in `vals`
/// column-major from `base`, its columns `stride` apart. Implemented by
/// the generated store.
pub trait TileSource: Sync {
    /// Write block `index` of array `array` over its tile: every cell
    /// of the tile is assigned, the ones the block does not reach as
    /// zeros.
    fn assign_block<F: crate::utils::Float>(&self, array: u8, index: u32, vals: &mut [F], base: usize, stride: usize);
    /// Add block `index` of array `array` to what its tile holds.
    fn add_block<F: crate::utils::Float>(&self, array: u8, index: u32, vals: &mut [F], base: usize, stride: usize);
    /// Scatter a cross block whose public row and column changed order.
    /// Only stores proposing Schur groups need this operation.
    fn transposed_block<F: crate::utils::Float>(
        &self, _array: u8, _index: u32, _vals: &mut [F], _base: usize, _stride: usize, _assign: bool,
    ) {
        panic!("this store does not support transposed cross blocks");
    }
}

/// One store's share of the tiled scatter: a range of the value buffer
/// and the sorted tiles that lie in it.
struct TileChunk<'a, F> {
    vals: &'a mut [F],
    /// The value index `vals` starts at.
    start: usize,
    tiles: &'a [TileEntry],
}

/// Write every tiled block of `stream` into `vals`: the first block of
/// a tile over the whole of it, the rest of its blocks added, so a cell
/// of a tile owes nothing to what the buffer held. One chunk of the
/// buffer per store the stream was bound from, each on a thread of its
/// own when there are several ([`crate::pool`]).
pub fn scatter_tiles<S: TileSource, F: crate::utils::Float + Send>(
    stores: &[S], stream: &PositionStream, vals: &mut [F],
) {
    if stream.tiles.is_empty() {
        return;
    }
    assert!(stream.stores == stores.len(),
        "the position stream was bound from {} stores and is scattered from {}: \
         a bound pattern serves one store count", stream.stores, stores.len());
    let chunks = &stream.chunks;
    let n = chunks.len() - 1;
    let len = vals.len();
    let at = |c: usize| {
        let v = chunks[c].1;
        if v == ValueIndex::MAX { len } else { v as usize }
    };
    let mut parts: std::vec::Vec<TileChunk<F>> = std::vec::Vec::with_capacity(n);
    let mut rest: &mut [F] = vals;
    let mut taken = 0usize;
    for c in 0..n {
        let (lo, hi) = (at(c), at(c + 1));
        let (_, r) = std::mem::take(&mut rest).split_at_mut(lo - taken);
        let (mine, r) = r.split_at_mut(hi - lo);
        rest = r;
        taken = hi;
        parts.push(TileChunk {
            vals: mine,
            start: lo,
            tiles: &stream.tiles[chunks[c].0 as usize..chunks[c + 1].0 as usize],
        });
    }
    run_indexed(stores, n > 1, &mut parts, |stores, _, chunk| scatter_chunk(stores, chunk));
}

/// The scatter of one chunk, straight into its range of the buffer: the
/// first entry of a tile assigns the tile, the entries after it on the
/// same tile add. A chunk opens on a segment, so a tile's entries are
/// all in one chunk and its first is the first the chunk sees.
fn scatter_chunk<S: TileSource, F: crate::utils::Float>(stores: &[S], chunk: &mut TileChunk<F>) {
    let vals = &mut *chunk.vals;
    let mut tile = usize::MAX;
    for e in chunk.tiles {
        let (base, stride) = (e.base as usize - chunk.start, (e.stride & STRIDE_MASK) as usize);
        let assign = e.base as usize != tile;
        tile = e.base as usize;
        if e.stride & ZERO_TILE != 0 {
            for c in 0..e.cols as usize {
                vals[base + c * stride..][..e.rows as usize].fill(F::zero());
            }
            continue;
        }
        let store = &stores[e.store as usize];
        if e.stride & TRANSPOSE != 0 {
            store.transposed_block(e.array, e.index, vals, base, stride, assign);
        } else if assign {
            store.assign_block(e.array, e.index, vals, base, stride);
        } else {
            store.add_block(e.array, e.index, vals, base, stride);
        }
    }
}

/// The next per-entry position of the stream, and the caller's error
/// explained when there is none.
#[inline]
fn take_position(positions: &[ValueIndex], cursor: &mut usize) -> usize {
    let Some(&p) = positions.get(*cursor) else {
        panic!("Hessian scatter ran past the bound pattern: the stores were never bound \
                to it (LmProblemInternals::bind_hessian_positions), their emission order \
                changed within the solve, or the pattern was bound at another store count");
    };
    *cursor += 1;
    p as usize
}

/// Smallest live index in `indices`, or `u32::MAX` if every slot is fixed.
///
/// Parameters serialize in declaration order and the index arrays are filled
/// in that same order, so live indices ascend with the slot and the first one
/// found is the smallest. `bind_tile` asserts this before relying on it.
#[inline]
fn tile_start(indices: &[u32]) -> u32 {
    for &i in indices {
        if i != u32::MAX {
            return i;
        }
    }
    u32::MAX
}

/// How a backend hands out scatter targets when a root binds its block
/// stores to an assembled pattern (`LmProblemInternals::bind_hessian_positions`).
pub enum HessianBinder<'a> {
    /// Tile-expanded pattern: every stored cell holds a full dense tile.
    /// Given a tile's first scalar row and column: the tile's first value
    /// index, the distance between its columns, and the first value index
    /// of its segment. A segment is one range of the buffer that holds
    /// whole tiles and that no tile outside it writes in: the stored
    /// block in a block-sparse pattern
    /// ([`PositionResolver::resolve_tile`](arael_faer::bsc::PositionResolver::resolve_tile)),
    /// the block column in a scalar one, where a column's tiles
    /// interleave ([`ScalarCscResolver::resolve_tile`]).
    Tiled(&'a mut dyn FnMut(u32, u32) -> (usize, usize, usize)),
    /// Pattern built from a COO pass: a cell's entries are not contiguous in
    /// the value buffer, so every scalar needs its own position and the
    /// blocks fall back to the per-scalar map.
    Scalar(&'a mut dyn FnMut(u32, u32) -> usize),
}

/// One thread's tiled binder ([`HessianBinder::Tiled`]'s closure), as a
/// factory makes it for each thread that binds stores
/// ([`LmProblemInternals::bind_hessian_tiles`](crate::simple_lm::LmProblemInternals::bind_hessian_tiles)).
///
/// ```ignore
/// let resolver = arael_faer::bsc::PositionResolver::new(&hsym);
/// // each binder resolves with a memo of its own over the shared tables
/// let binders = || -> TileBind<'_> {
///     let mut r = resolver.clone();
///     Box::new(move |i, j| r.resolve_tile(i as usize, j as usize))
/// };
/// problem.bind_hessian_tiles(&binders, &mut stream, ctx);
/// ```
pub type TileBind<'a> = Box<dyn FnMut(u32, u32) -> (usize, usize, usize) + 'a>;

/// Tiles a thread of [`PositionStream::finish_on`] takes at least.
pub const FINISH_MIN: usize = 64 * 1024;

/// Bind `stores` to a tiled pattern, appending to `out`: store `s` by
/// `bind(&stores[s], binder, out, s)`. With `threads` more than one and
/// several stores, each store on a thread of its own with a binder from
/// `binders`, into a part of its own, the parts appended in store order:
/// `out` then holds what binding the stores one after the other with one
/// binder gives. `out` is left to [`PositionStream::finish_on`].
pub fn bind_stores<'b, S: BlockStore>(
    stores: &[S],
    binders: &(dyn Fn() -> TileBind<'b> + Sync + 'b),
    out: &mut PositionStream,
    threads: usize,
    bind: impl Fn(&S, &mut HessianBinder, &mut PositionStream, usize) + Sync,
) {
    #[cfg(feature = "threads")]
    if threads > 1 && stores.len() > 1 {
        // A part holds at most a tile a block, taken here at once: a part
        // grown on its thread leaves the allocator of that thread holding
        // what it outgrew (0.17 GiB more at the solve's peak on 27 M
        // observations and 8 threads).
        let mut parts: std::vec::Vec<PositionStream> = stores
            .iter()
            .map(|store| {
                let mut part = out.part();
                let f = store.footprint();
                part.reserve_tiles(f.self_blocks + f.cross_blocks);
                part
            })
            .collect();
        crate::pool::run_over(&mut parts, |s, part| {
            let mut binder = binders();
            bind(&stores[s], &mut HessianBinder::Tiled(&mut *binder), part, s);
        });
        out.append(parts);
        return;
    }
    let _ = threads;
    let mut binder = binders();
    for (s, store) in stores.iter().enumerate() {
        bind(store, &mut HessianBinder::Tiled(&mut *binder), out, s);
    }
}

/// Run `f(i, &mut items[i])` for every item: on the worker pool when
/// there are several and the build threads, else one after the other.
fn run_parts<M: Send>(items: &mut [M], f: impl Fn(usize, &mut M) + Sync) {
    #[cfg(feature = "threads")]
    if items.len() > 1 {
        crate::pool::run_over(items, f);
        return;
    }
    for (i, m) in items.iter_mut().enumerate() {
        f(i, m);
    }
}

/// A value index as the device tables hold it.
pub(crate) fn device_word(v: usize) -> u32 {
    u32::try_from(v).expect("a Hessian of more than 2^32 values has no device table")
}

/// The first live index in `indices` and how many follow it: the block's
/// span along one side of its tile. `u32::MAX` and 0 when every slot is
/// fixed. An entity's live parameters serialize as one run, which the
/// tile arithmetic relies on, so a gap is an error here.
pub(crate) fn tile_extent(indices: &[u32]) -> (u32, usize) {
    let (mut first, mut last, mut live, mut ascends) = (u32::MAX, 0u32, 0usize, true);
    for &i in indices {
        if i == u32::MAX { continue; }
        if live == 0 {
            first = i;
        } else {
            ascends &= i > last;
        }
        last = i;
        live += 1;
    }
    if live == 0 {
        return (u32::MAX, 0);
    }
    assert!(ascends && (last - first) as usize + 1 == live,
        "live parameter indices must ascend with slot order and form one run");
    (first, live)
}

/// Bind one block to its tile: the block's spans from its indices, the
/// tile from the binder. A block with a side entirely fixed has no tile
/// and scatters nothing.
#[inline]
fn bind_tile(
    bind: &mut dyn FnMut(u32, u32) -> (usize, usize, usize),
    row: &[u32], col: &[u32],
    out: &mut PositionStream, store: usize, array: usize, index: usize,
) {
    out.tiled = true;
    let (r, rows) = tile_extent(row);
    // A self block binds its indices on both sides.
    let (c, cols) = if std::ptr::eq(row, col) { (r, rows) } else { tile_extent(col) };
    if rows == 0 || cols == 0 {
        return;
    }
    // The tile holds the upper block triangle, so the lower-numbered span
    // walks the rows.
    let (r, rows, c, cols) = if r <= c { (r, rows, c, cols) } else { (c, cols, r, rows) };
    let (base, stride, segment) = out.resolve(bind, r, c);
    out.push_tile(base, stride, segment, store, array, index, rows, cols);
}



// ---------------------------------------------------------------------------
// Self blocks
// ---------------------------------------------------------------------------

// The self-block arithmetic, shared by [`SelfBlock`] and the
// [`SelfBlockArray`] slabs: one block is its N parameter indices and the
// M entries of its upper triangle.

/// The entity's parameter span as `(offset, width)`; nothing when every
/// slot is fixed.
#[inline]
fn self_param_block<const N: usize>(indices: &[u32; N], out: &mut std::vec::Vec<(u32, u32)>) {
    let mut min = u32::MAX;
    let mut count = 0u32;
    for &i in indices {
        if i != u32::MAX {
            if i < min { min = i; }
            count += 1;
        }
    }
    if count > 0 {
        out.push((min, count));
    }
}

/// One representative coordinate of the block's cell: its anchor on the
/// diagonal of the entity partition.
#[inline]
fn self_cells<const N: usize>(indices: &[u32; N], out: &mut std::vec::Vec<(u32, u32)>) {
    let min = tile_start(indices);
    if min != u32::MAX {
        out.push((min, min));
    }
}

/// The block's scatter target: against a tiled pattern its tile, in the
/// stream's tile list; otherwise one position per entry.
#[inline]
fn self_bind<const N: usize>(
    indices: &[u32; N], binder: &mut HessianBinder, out: &mut PositionStream,
    store: usize, array: usize, index: usize,
) {
    let resolve = match binder {
        HessianBinder::Tiled(bind) => return bind_tile(*bind, indices, indices, out, store, array, index),
        HessianBinder::Scalar(resolve) => resolve,
    };
    for i in 0..N {
        let gi = indices[i];
        if gi == u32::MAX { continue; }
        for j in i..N {
            let gj = indices[j];
            if gj == u32::MAX { continue; }
            let (lo, hi) = if gi <= gj { (gi, gj) } else { (gj, gi) };
            out.push_position(resolve(lo, hi));
        }
    }
}

/// Write one block's triangle into its tile in the value buffer, the
/// cell `(r, c)` of the tile at `base + c * stride + r`. With `ASSIGN`
/// the whole tile is written, its lower triangle as zeros; without, the
/// triangle is added to what the tile holds.
#[inline]
fn self_tile<const ASSIGN: bool, const N: usize, const M: usize, T: crate::utils::Float, F: crate::utils::Float>(
    indices: &[u32; N], hessian: &[T; M], vals: &mut [F], base: usize, stride: usize,
) {
    let start = tile_start(indices) as usize;
    for i in 0..N {
        let gi = indices[i];
        if gi == u32::MAX { continue; }
        let r = gi as usize - start;
        let tri = i * (2 * N - i - 1) / 2;
        for j in i..N {
            let gj = indices[j];
            if gj == u32::MAX { continue; }
            let c = gj as usize - start;
            let val = F::from(hessian[tri + j]).unwrap();
            if ASSIGN {
                vals[base + c * stride + r] = val;
                if r != c {
                    vals[base + r * stride + c] = F::zero();
                }
            } else {
                vals[base + c * stride + r] += val;
            }
        }
    }
}

/// The dense symmetric scatter of one block.
#[inline]
fn self_dense<const N: usize, const M: usize, T: crate::utils::Float, F: crate::utils::Float>(
    indices: &[u32; N], hessian: &[T; M], out: &mut [F],
) {
    let n_total = (out.len() as f64).sqrt() as usize;
    for i in 0..N {
        let gi = indices[i];
        if gi == u32::MAX { continue; }
        let gi = gi as usize;
        for j in i..N {
            let gj = indices[j];
            if gj == u32::MAX { continue; }
            let gj = gj as usize;
            let val = F::from(hessian[tri_idx(N, i, j)]).unwrap();
            out[gi * n_total + gj] += val;
            if gi != gj {
                out[gj * n_total + gi] += val;
            }
        }
    }
}

/// The band scatter of one block (column-major, (kd+1)*n).
#[inline]
fn self_band<const N: usize, const M: usize, T: crate::utils::Float, F: crate::utils::Float>(
    indices: &[u32; N], hessian: &[T; M], band: &mut [F], kd: usize,
) -> Result<(), crate::simple_lm::SetupError> {
    let ldab = kd + 1;
    for i in 0..N {
        let gi = indices[i];
        if gi == u32::MAX { continue; }
        let gi = gi as usize;
        for j in i..N {
            let gj = indices[j];
            if gj == u32::MAX { continue; }
            let gj = gj as usize;
            let (lo, hi) = if gi <= gj { (gi, gj) } else { (gj, gi) };
            if hi - lo > kd {
                return Err(crate::simple_lm::SetupError::BandOverflow { row: lo, col: hi, kd });
            }
            band[(kd + lo - hi) + hi * ldab] += F::from(hessian[tri_idx(N, i, j)]).unwrap();
        }
    }
    Ok(())
}

/// The COO scatter of one block, upper triangle only.
#[inline]
fn self_coo<const N: usize, const M: usize, T: crate::utils::Float, F: crate::utils::Float>(
    indices: &[u32; N], hessian: &[T; M], coo: &mut crate::simple_lm::CooMatrix<F>,
) {
    for i in 0..N {
        let gi = indices[i];
        if gi == u32::MAX { continue; }
        for j in i..N {
            let gj = indices[j];
            if gj == u32::MAX { continue; }
            let (lo, hi) = if gi <= gj { (gi, gj) } else { (gj, gi) };
            coo.push(lo, hi, F::from(hessian[tri_idx(N, i, j)]).unwrap());
        }
    }
}

/// The direct CSC scatter of one block, by position lookup.
#[inline]
fn self_direct<const N: usize, const M: usize, T: crate::utils::Float, F: crate::utils::Float>(
    indices: &[u32; N], hessian: &[T; M], csc: &mut crate::simple_lm::CscMatrix<F>,
) {
    for i in 0..N {
        let gi = indices[i];
        if gi == u32::MAX { continue; }
        for j in i..N {
            let gj = indices[j];
            if gj == u32::MAX { continue; }
            let (lo, hi) = if gi <= gj { (gi, gj) } else { (gj, gi) };
            let val = F::from(hessian[tri_idx(N, i, j)]).unwrap();
            if let Some(pos) = csc.find_pos(lo as usize, hi as usize) {
                csc.vals[pos] += val;
            }
        }
    }
}

/// The scatter of one block through the per-entry positions, `cursor`
/// advancing in lockstep with the block traversal. An all-fixed block
/// emits nothing and so consumes none.
#[inline]
fn self_mapped<const N: usize, const M: usize, T: crate::utils::Float, F: crate::utils::Float>(
    indices: &[u32; N], hessian: &[T; M],
    vals: &mut [F], positions: &[ValueIndex], cursor: &mut usize,
) {
    for i in 0..N {
        let gi = indices[i];
        if gi == u32::MAX { continue; }
        for j in i..N {
            if indices[j] == u32::MAX { continue; }
            vals[take_position(positions, cursor)] += F::from(hessian[tri_idx(N, i, j)]).unwrap();
        }
    }
}

/// How an entity's gradient stash accumulates, chosen by the root keywords
/// `grad_kahan`, `grad_f64` and `wide_sums` (docs/MODEL.md, "The gradient
/// sum"): in the root's scalar with plain adds (the default), in a wider
/// one on an f32 root, with compensated adds, or both. The plain policy keeps the stash inside
/// the block's value run, next to the triangle a residual writes with it;
/// the others hold it in an array of its own.
pub trait GradPolicy<T: crate::utils::Float>: Clone + Default + 'static {
    /// The stash's scalar.
    type Acc: crate::utils::Float;
    /// Compensated (Kahan) adds: every entry carries a running remainder.
    const KAHAN: bool;
    /// The stash lives apart from the triangle, in the policy's scalar.
    const APART: bool;
    /// Convert a gradient operand to the stash's scalar.
    fn widen(x: T) -> Self::Acc;
}

/// Plain adds in the root's scalar; the default.
#[derive(Clone, Copy, Default, Debug)]
pub struct GradPlain;
/// Compensated adds in the root's scalar (`grad_kahan`).
#[derive(Clone, Copy, Default, Debug)]
pub struct GradKahan;
/// A stash in `W` on an f32 root: f64 (`grad_f64`) or the root's wide
/// scalar (`wide_sums`); on an f64 root, plain adds.
#[derive(Clone, Copy, Default, Debug)]
pub struct GradWide<W = f64>(std::marker::PhantomData<W>);
/// [`GradWide`] with compensated adds.
#[derive(Clone, Copy, Default, Debug)]
pub struct GradWideKahan<W = f64>(std::marker::PhantomData<W>);

impl<T: crate::utils::Float> GradPolicy<T> for GradPlain {
    type Acc = T;
    const KAHAN: bool = false;
    const APART: bool = false;
    #[inline(always)]
    fn widen(x: T) -> T { x }
}
impl<T: crate::utils::Float> GradPolicy<T> for GradKahan {
    type Acc = T;
    const KAHAN: bool = true;
    const APART: bool = true;
    #[inline(always)]
    fn widen(x: T) -> T { x }
}
impl<W: crate::utils::Wide<f32> + Default> GradPolicy<f32> for GradWide<W> {
    type Acc = W;
    const KAHAN: bool = false;
    const APART: bool = true;
    #[inline(always)]
    fn widen(x: f32) -> W { W::widen(x) }
}
impl<W: Clone + Default + 'static> GradPolicy<f64> for GradWide<W> {
    type Acc = f64;
    const KAHAN: bool = false;
    const APART: bool = false;
    #[inline(always)]
    fn widen(x: f64) -> f64 { x }
}
impl<W: crate::utils::Wide<f32> + Default> GradPolicy<f32> for GradWideKahan<W> {
    type Acc = W;
    const KAHAN: bool = true;
    const APART: bool = true;
    #[inline(always)]
    fn widen(x: f32) -> W { W::widen(x) }
}
impl<W: Clone + Default + 'static> GradPolicy<f64> for GradWideKahan<W> {
    type Acc = f64;
    const KAHAN: bool = true;
    const APART: bool = true;
    #[inline(always)]
    fn widen(x: f64) -> f64 { x }
}

/// Form both products in the accumulator's precision.
#[inline(always)]
fn gradient_term<T: crate::utils::Float, P: GradPolicy<T>>(scale: T, r: T, dr: T) -> P::Acc {
    P::widen(scale) * P::widen(r) * P::widen(dr)
}

/// Add one partial to the block's inline gradient or its separate stash.
#[inline(always)]
fn stash_add<T: crate::utils::Float, P: GradPolicy<T>>(
    g: &mut [T], grad: &mut [P::Acc], base: usize, i: usize, scale: T, r: T, dr: T,
) {
    if P::APART {
        let x = gradient_term::<T, P>(scale, r, dr);
        if P::KAHAN {
            let (sum, comp) = grad[base..base + 2 * g.len()].split_at_mut(g.len());
            crate::utils::kahan_add(&mut sum[i], &mut comp[i], x);
        } else {
            grad[base + i] += x;
        }
    } else {
        g[i] += scale * r * dr;
    }
}

/// A slab of self blocks with the indices apart from the values: per
/// entity its container slot and its N parameter indices in one array,
/// the M entries of its upper triangle and its N gradient entries in one
/// flat array. A root's generated block store holds one per entity
/// container, for the entities its range writes (see [`Context`]).
///
/// The build pushes the indices only and then calls
/// [`finish`](Self::finish), which sizes the value array in one zeroed
/// allocation and keeps it when the length has not changed. The sweep
/// zeroes the whole slab before it writes.
///
/// One entity's triangle and its gradient stash are adjacent in `data`,
/// at stride `M + N`: a residual writes both, so they share the region
/// the write pulls in rather than sitting in two arrays a thread has to
/// stream separately. Under a [`GradPolicy`] that widens or compensates
/// the stash, the stash is in `grad` instead and the `N` entries in
/// `data` stay zero.
#[derive(Clone)]
pub struct SelfBlockArray<const N: usize, const M: usize, T: crate::utils::Float = f64, P: GradPolicy<T> = GradPlain> {
    entity: std::vec::Vec<u32>,
    indices: std::vec::Vec<[u32; N]>,
    /// Per entity: `M` triangle entries, then `N` gradient entries.
    data: std::vec::Vec<T>,
    /// Per entity under a policy that keeps the stash apart: `N` entries
    /// in the policy's scalar, then `N` Kahan remainders when it
    /// compensates. Empty under the plain policy.
    grad: std::vec::Vec<P::Acc>,
    /// Global slot to this slab's position, for a slab holding only some
    /// of the entities. Empty on a slab that holds them all, where the
    /// marker's slot addresses the data directly.
    map: std::vec::Vec<u32>,
}

impl<const N: usize, const M: usize, T: crate::utils::Float, P: GradPolicy<T>> Default for SelfBlockArray<N, M, T, P> {
    fn default() -> Self { Self::new() }
}

impl<const N: usize, const M: usize, T: crate::utils::Float, P: GradPolicy<T>> SelfBlockArray<N, M, T, P> {
    const CHECK_M: () = assert!(M == N * (N + 1) / 2, "SelfBlockArray: M must equal N*(N+1)/2");
    /// One entity's span of [`data`](Self::data): the triangle then the stash.
    const STRIDE: usize = M + N;
    /// One entity's span of [`grad`](Self::grad): the stash, and the
    /// remainders when the policy compensates.
    const GSTRIDE: usize = if P::KAHAN { 2 * N } else { N };

    /// The device assembly's table of this array, slot by slot: the
    /// entities' global parameter indices (`N` a slot, `u32::MAX` for a
    /// fixed one), and their tiles as `(base, stride, start)` from
    /// `resolve`, the tiled pattern's resolver (zeros for an entity whose
    /// every parameter is fixed). Over a slab holding every entity.
    pub fn device_table(&self, resolve: &mut dyn FnMut(u32, u32) -> (usize, usize, usize)) -> (std::vec::Vec<u32>, std::vec::Vec<u32>) {
        assert!(self.map.is_empty(), "a device table is built from a slab holding every entity");
        let mut idx = std::vec::Vec::with_capacity(N * self.indices.len());
        let mut tile = std::vec::Vec::with_capacity(3 * self.indices.len());
        for ix in &self.indices {
            idx.extend_from_slice(ix);
            let (start, live) = tile_extent(ix);
            if live == 0 {
                tile.extend_from_slice(&[0, 0, 0]);
            } else {
                let (base, stride, _) = resolve(start, start);
                tile.extend_from_slice(&[device_word(base), device_word(stride), start]);
            }
        }
        (idx, tile)
    }

    /// An empty slab.
    pub fn new() -> Self {
        let () = Self::CHECK_M;
        SelfBlockArray {
            entity: std::vec::Vec::new(),
            indices: std::vec::Vec::new(),
            data: std::vec::Vec::new(),
            grad: std::vec::Vec::new(),
            map: std::vec::Vec::new(),
        }
    }

    /// The number of entities.
    pub fn len(&self) -> usize { self.entity.len() }

    /// Bytes one block takes in a whole store: its triangle and stash,
    /// its indices and its entity slot.
    pub const BLOCK_BYTES: usize = Self::STRIDE * std::mem::size_of::<T>()
        + if P::APART { Self::GSTRIDE * std::mem::size_of::<P::Acc>() } else { 0 }
        + N * 4 + 4;

    /// The blocks held and the bytes of the arrays, the map included.
    pub fn footprint(&self) -> StoreFootprint {
        StoreFootprint {
            self_blocks: self.entity.len(),
            cross_blocks: 0,
            coo_entries: 0,
            bytes: self.data.len() * std::mem::size_of::<T>()
                + self.grad.len() * std::mem::size_of::<P::Acc>()
                + self.indices.len() * N * 4 + self.entity.len() * 4 + self.map.len() * 4,
        }
    }

    /// True if the slab holds no entity.
    pub fn is_empty(&self) -> bool { self.entity.is_empty() }

    /// Drop every entity's indices; the value storage stays for `finish`.
    ///
    /// The map goes too (its allocation stays): a whole build never
    /// touches it and must find it empty, and a split build reads it to
    /// ask whether it has already given a slot a place, where a stale
    /// entry from the last solve would answer yes.
    pub fn clear(&mut self) {
        self.entity.clear();
        self.indices.clear();
        self.map.clear();
    }

    /// True if `slot` already has a place in this slab.
    #[inline]
    pub fn holds(&self, slot: usize) -> bool {
        self.map.get(slot).is_some_and(|&k| k != u32::MAX)
    }

    /// Room for `n` more entities' indices.
    pub fn reserve(&mut self, n: usize) {
        self.entity.reserve(n);
        self.indices.reserve(n);
    }

    /// Append the entity at container slot `entity` with its parameter
    /// indices, and return the slab slot it took. A store holding a whole
    /// container is built this way, in container order, so the marker's
    /// slot is the slab slot and no map is kept.
    #[inline]
    pub fn push(&mut self, entity: u32, indices: &[u32; N]) -> u32 {
        let k = self.entity.len() as u32;
        self.entity.push(entity);
        self.indices.push(*indices);
        k
    }

    /// Record that global `slot` sits at slab slot `k`. The build sizes
    /// the map first ([`map_resize`](Self::map_resize)) to what the
    /// numbering can reach, so growing here means that count was short;
    /// a debug build says so, a release build grows and carries on.
    #[inline]
    fn map_to(&mut self, slot: u32, k: u32) {
        if self.map.len() <= slot as usize {
            debug_assert!(false,
                "slot {} lies past the map's {} entries: the build presized it short",
                slot, self.map.len());
            self.map.resize(slot as usize + 1, u32::MAX);
        }
        self.map[slot as usize] = k;
    }

    /// Room for `n` global slots in the map.
    ///
    /// The entries are not cleared, and do not need to be: a slot this
    /// slab never claims is never read, because a sweep walks the very
    /// instances the build walked and the build claims a place for every
    /// one of them. Only the length has to be right.
    pub fn map_resize(&mut self, n: usize) {
        if self.map.len() < n { self.map.resize(n, u32::MAX); }
    }

    /// Take global `slot` into this slab, returning where it landed. A
    /// store holding part of a container is built this way, and the map
    /// it fills is what makes the slab addressable by the marker's slot.
    pub fn push_at(&mut self, slot: u32, entity: u32, indices: &[u32; N]) -> u32 {
        let k = self.push(entity, indices);
        self.map_to(slot, k);
        k
    }

    /// Where global `slot` sits in this slab: the slot itself in a slab
    /// holding the whole container, else through the map. `split` says
    /// which; the sweep decides it once from its range table and hands
    /// it to every write, so the test is on a register and nothing is
    /// reloaded from the slab it is writing.
    ///
    /// A slot a split build never claimed lands here as `u32::MAX` and
    /// the write would run off the end. That means the build's idea of
    /// which entities a store touches disagrees with what its sweep
    /// writes, so it says which slot rather than panicking on an index
    /// far away.
    #[inline(always)]
    pub fn slab_of(&self, split: bool, slot: usize) -> usize {
        if !split {
            return slot;
        }
        let k = self.map[slot];
        debug_assert!(k != u32::MAX,
            "slot {} is written by this store's sweep but the build gave it no place \
             in the slab", slot);
        k as usize
    }

    /// Size the value array to the entities pushed: a fresh zeroed
    /// allocation when the length changed, else the existing storage,
    /// whose stale values [`zero`](Self::zero) clears.
    pub fn finish(&mut self) {
        let n = self.entity.len() * Self::STRIDE;
        if self.data.len() != n {
            self.data = vec![T::zero(); n];
        }
        if P::APART {
            let ng = self.entity.len() * Self::GSTRIDE;
            if self.grad.len() != ng {
                self.grad = vec![<P::Acc as num::Zero>::zero(); ng];
            }
        }
    }

    /// Reset every triangle and every gradient stash.
    pub fn zero(&mut self) {
        self.data.fill(T::zero());
        self.grad.fill(<P::Acc as num::Zero>::zero());
    }

    /// The container slot of entity `k`.
    pub fn entity(&self, k: usize) -> u32 { self.entity[k] }

    /// The parameter indices of entity `k` (`u32::MAX` for a fixed one).
    pub fn indices(&self, k: usize) -> &[u32; N] { &self.indices[k] }

    #[inline]
    fn block(&self, k: usize) -> &[T; M] {
        let base = k * Self::STRIDE;
        (&self.data[base..base + M]).try_into().unwrap()
    }

    /// Entry `i` of entity `k`'s stash.
    #[inline]
    fn stash(&self, k: usize, i: usize) -> P::Acc {
        if P::APART {
            self.grad[k * Self::GSTRIDE + i]
        } else {
            P::widen(self.data[k * Self::STRIDE + M + i])
        }
    }

    /// Add one residual's contribution to the entity at global `slot`
    /// (the marker's; see [`slab_of`](Self::slab_of)): `2 r dr` into its
    /// gradient stash and `2 dr dr^T` into its triangle, every parameter,
    /// fixed or not. A fixed parameter's row is accumulated like any
    /// other and dropped by [`scatter_grad`](Self::scatter_grad) and the
    /// Hessian walks, which read the indices.
    #[inline]
    pub fn add_residual(&mut self, split: bool, slot: usize, r: T, dr: &[T; N]) {
        let k = self.slab_of(split, slot);
        self.add_scaled(k, T::two(), r, dr);
    }

    /// [`add_residual`](Self::add_residual) scaled by the loss weight `w`.
    #[inline]
    pub fn add_residual_with_loss(&mut self, split: bool, slot: usize, w: T, r: T, dr: &[T; N]) {
        let k = self.slab_of(split, slot);
        self.add_scaled(k, T::two() * w, r, dr);
    }

    /// [`add_residual`](Self::add_residual) over the `K` parameters at
    /// the positions `at` (ascending, below `N`) of the entity; the
    /// row's other partials are zero and add nothing. Generated code
    /// passes `at` as a literal, and the write is always inlined so the
    /// positions are constants in it.
    #[inline(always)]
    pub fn add_residual_at<const K: usize>(
        &mut self, split: bool, slot: usize, r: T, dr: &[T; K], at: &[usize; K],
    ) {
        let k = self.slab_of(split, slot);
        self.add_scaled_at(k, T::two(), r, dr, at);
    }

    /// [`add_residual_at`](Self::add_residual_at) scaled by the loss
    /// weight `w`.
    #[inline(always)]
    pub fn add_residual_with_loss_at<const K: usize>(
        &mut self, split: bool, slot: usize, w: T, r: T, dr: &[T; K], at: &[usize; K],
    ) {
        let k = self.slab_of(split, slot);
        self.add_scaled_at(k, T::two() * w, r, dr, at);
    }

    #[inline]
    fn add_scaled(&mut self, k: usize, scale: T, r: T, dr: &[T; N]) {
        let base = k * Self::STRIDE;
        let (h, g) = self.data[base..base + Self::STRIDE].split_at_mut(M);
        let h: &mut [T; M] = h.try_into().unwrap();
        let g: &mut [T; N] = g.try_into().unwrap();
        for i in 0..N {
            stash_add::<T, P>(g, &mut self.grad, k * Self::GSTRIDE, i, scale, r, dr[i]);
            let tdi = scale * dr[i];
            for j in i..N {
                h[tri_idx(N, i, j)] += tdi * dr[j];
            }
        }
    }

    #[inline(always)]
    fn add_scaled_at<const K: usize>(&mut self, k: usize, scale: T, r: T, dr: &[T; K], at: &[usize; K]) {
        debug_assert!(at.windows(2).all(|w| w[0] < w[1]) && at.last().is_none_or(|&l| l < N),
            "positions must ascend and lie below the entity's parameter count");
        let base = k * Self::STRIDE;
        let (h, g) = self.data[base..base + Self::STRIDE].split_at_mut(M);
        let h: &mut [T; M] = h.try_into().unwrap();
        let g: &mut [T; N] = g.try_into().unwrap();
        for i in 0..K {
            stash_add::<T, P>(g, &mut self.grad, k * Self::GSTRIDE, at[i], scale, r, dr[i]);
            let tdi = scale * dr[i];
            for j in i..K {
                h[tri_idx(N, at[i], at[j])] += tdi * dr[j];
            }
        }
    }

    /// Add every entity's stash into the global gradient at its live
    /// indices; a fixed slot has none and is dropped here.
    pub fn scatter_grad<F: crate::utils::Float>(&self, grad: &mut [F]) {
        self.for_each_grad(|i, v| grad[i] += F::from(v).unwrap());
    }

    /// Visit each live gradient entry in the stash's own precision.
    #[inline]
    pub fn for_each_grad(&self, mut add: impl FnMut(usize, P::Acc)) {
        for k in 0..self.entity.len() {
            let idx = &self.indices[k];
            for i in 0..N {
                let gi = idx[i];
                if gi == u32::MAX { continue; }
                add(gi as usize, self.stash(k, i));
            }
        }
    }

    /// Append entity `k`'s `(offset, width)` span of the flat parameter
    /// vector, or nothing when all of its params are fixed.
    pub fn collect_param_block(&self, k: usize, out: &mut std::vec::Vec<(u32, u32)>) {
        self_param_block(&self.indices[k], out);
    }

    /// Append one representative scalar coordinate of each entity's
    /// triangle, over every entity. Structure only, no values.
    pub fn collect_hessian_cells(&self, out: &mut std::vec::Vec<(u32, u32)>) {
        for idx in &self.indices {
            self_cells(idx, out);
        }
    }

    /// Record where each entity's triangle scatters in the assembled value
    /// buffer, over every entity, as array `array` of store `store`. See
    /// [`LmProblemInternals::bind_hessian_positions`](crate::simple_lm::LmProblemInternals::bind_hessian_positions).
    pub fn bind_hessian_positions(&self, binder: &mut HessianBinder, out: &mut PositionStream, store: usize, array: usize) {
        out.reserve_tiles(self.indices.len());
        for (k, idx) in self.indices.iter().enumerate() {
            self_bind(idx, binder, out, store, array, k);
        }
    }

    /// Write entity `k`'s triangle over its tile, which lies in `vals`
    /// from `base` with its columns `stride` apart (see [`TileSource`]).
    #[inline]
    pub fn assign_block<F: crate::utils::Float>(&self, k: usize, vals: &mut [F], base: usize, stride: usize) {
        self_tile::<true, N, M, _, _>(&self.indices[k], self.block(k), vals, base, stride);
    }

    /// Add entity `k`'s triangle to what its tile holds.
    #[inline]
    pub fn add_block<F: crate::utils::Float>(&self, k: usize, vals: &mut [F], base: usize, stride: usize) {
        self_tile::<false, N, M, _, _>(&self.indices[k], self.block(k), vals, base, stride);
    }

    /// Add every entity's triangle into the dense symmetric Hessian,
    /// both sides of the diagonal.
    pub fn accumulate_hessian<F: crate::utils::Float>(&self, hessian: &mut [F]) {
        for k in 0..self.entity.len() {
            self_dense(&self.indices[k], self.block(k), hessian);
        }
    }

    /// Add every entity's triangle into an upper-band Hessian of
    /// half-bandwidth `kd` (LAPACK layout). Errors when an entry falls
    /// outside the band.
    pub fn accumulate_hessian_band<F: crate::utils::Float>(&self, band: &mut [F], kd: usize)
        -> Result<(), crate::simple_lm::SetupError>
    {
        for k in 0..self.entity.len() {
            self_band(&self.indices[k], self.block(k), band, kd)?;
        }
        Ok(())
    }

    /// Push every entity's triangle into a COO Hessian as `(row, col,
    /// value)` triplets.
    pub fn accumulate_hessian_sparse<F: crate::utils::Float>(&self, coo: &mut crate::simple_lm::CooMatrix<F>) {
        for k in 0..self.entity.len() {
            self_coo(&self.indices[k], self.block(k), coo);
        }
    }

    /// Add every entity's triangle straight into an already-patterned CSC
    /// Hessian, looking each entry up by column.
    pub fn accumulate_hessian_sparse_direct<F: crate::utils::Float>(&self, csc: &mut crate::simple_lm::CscMatrix<F>) {
        for k in 0..self.entity.len() {
            self_direct(&self.indices[k], self.block(k), csc);
        }
    }

    /// Add every entity's triangle into the assembled value buffer through
    /// the per-entry positions [`bind_hessian_positions`](Self::bind_hessian_positions)
    /// recorded against a pattern without tiles, reading them in the same
    /// order.
    pub fn accumulate_hessian_sparse_indexed<F: crate::utils::Float>(&self, vals: &mut [F], positions: &[ValueIndex], cursor: &mut usize) {
        for k in 0..self.entity.len() {
            self_mapped(&self.indices[k], self.block(k), vals, positions, cursor);
        }
    }
}


// ---------------------------------------------------------------------------
// Cross blocks
// ---------------------------------------------------------------------------

// The cross-block arithmetic, shared by [`CrossBlock`] and the
// [`CrossBlockArray`] lists: one block is its A and B indices, its tile
// position and its NA x NB row-major values.

/// `values += scale * dr_a * dr_b^T`, skipping the rows whose `dr_a` is zero.
#[inline]
fn cross_add<const NA: usize, const NB: usize, const P: usize, T: crate::utils::Float>(
    values: &mut [T; P], scale: T, dr_a: &[T; NA], dr_b: &[T; NB],
) {
    for i in 0..NA {
        let dai = dr_a[i];
        if dai == T::zero() { continue; }
        let row = i * NB;
        for j in 0..NB {
            values[row + j] += scale * dai * dr_b[j];
        }
    }
}

/// [`cross_add`] over the rows `at_a` and the columns `at_b` of the tile
/// (ascending positions, below `NA` and `NB`): the pairs of the row's
/// live partials on each side. Always inlined: the positions are
/// literals at the call.
#[inline(always)]
fn cross_add_at<const NB: usize, const P: usize, const KA: usize, const KB: usize, T: crate::utils::Float>(
    values: &mut [T; P], scale: T, dr_a: &[T; KA], at_a: &[usize; KA], dr_b: &[T; KB], at_b: &[usize; KB],
) {
    debug_assert!(at_a.windows(2).all(|w| w[0] < w[1]) && at_a.last().is_none_or(|&l| l * NB < P)
        && at_b.windows(2).all(|w| w[0] < w[1]) && at_b.last().is_none_or(|&l| l < NB),
        "positions must ascend and lie within the tile");
    for i in 0..KA {
        let sai = scale * dr_a[i];
        let row = at_a[i] * NB;
        for j in 0..KB {
            values[row + at_b[j]] += sai * dr_b[j];
        }
    }
}

/// The dense symmetric scatter of one block.
#[inline]
fn cross_dense<const NA: usize, const NB: usize, const P: usize, T: crate::utils::Float, F: crate::utils::Float>(
    a: &[u32; NA], b: &[u32; NB], values: &[T; P], hessian: &mut [F],
) {
    let n_total = (hessian.len() as f64).sqrt() as usize;
    for i in 0..NA {
        let gi = a[i];
        if gi == u32::MAX { continue; }
        let gi = gi as usize;
        let row = i * NB;
        for j in 0..NB {
            let gj = b[j];
            if gj == u32::MAX { continue; }
            let gj = gj as usize;
            let val = F::from(values[row + j]).unwrap();
            hessian[gi * n_total + gj] += val;
            hessian[gj * n_total + gi] += val;
        }
    }
}

/// The band scatter of one block (column-major, (kd+1)*n).
#[inline]
fn cross_band<const NA: usize, const NB: usize, const P: usize, T: crate::utils::Float, F: crate::utils::Float>(
    a: &[u32; NA], b: &[u32; NB], values: &[T; P], band: &mut [F], kd: usize,
) -> Result<(), crate::simple_lm::SetupError> {
    let ldab = kd + 1;
    for i in 0..NA {
        let gi = a[i];
        if gi == u32::MAX { continue; }
        let gi = gi as usize;
        let row = i * NB;
        for j in 0..NB {
            let gj = b[j];
            if gj == u32::MAX { continue; }
            let gj = gj as usize;
            let (lo, hi) = if gi <= gj { (gi, gj) } else { (gj, gi) };
            if hi - lo > kd {
                return Err(crate::simple_lm::SetupError::BandOverflow { row: lo, col: hi, kd });
            }
            let val = F::from(values[row + j]).unwrap();
            // Aliased slots (same entity in both refs): the triangle
            // stores each symmetric pair once, so the diagonal needs
            // both of the 2*dr_a*dr_b contributions explicitly.
            let val = if gi == gj { val + val } else { val };
            band[(kd + lo - hi) + hi * ldab] += val;
        }
    }
    Ok(())
}

/// One representative coordinate of a block's cell: the two entities are
/// contiguous spans, so every pair lands in one cell of the entity
/// partition (the diagonal cell when aliased).
#[inline]
fn cross_cells<const NA: usize, const NB: usize>(a: &[u32; NA], b: &[u32; NB], out: &mut std::vec::Vec<(u32, u32)>) {
    let min_live = |idx: &[u32]| {
        let mut min = u32::MAX;
        for &i in idx {
            if i != u32::MAX && i < min { min = i; }
        }
        min
    };
    let (ma, mb) = (min_live(a), min_live(b));
    if ma != u32::MAX && mb != u32::MAX {
        out.push((ma.min(mb), ma.max(mb)));
    }
}

/// The block's scatter target: against a tiled pattern its tile, in the
/// stream's tile list; otherwise one position per entry.
#[inline]
fn cross_bind<const NA: usize, const NB: usize>(
    a: &[u32; NA], b: &[u32; NB], binder: &mut HessianBinder, out: &mut PositionStream,
    store: usize, array: usize, index: usize,
) {
    let resolve = match binder {
        HessianBinder::Tiled(bind) => return bind_tile(*bind, a, b, out, store, array, index),
        HessianBinder::Scalar(resolve) => resolve,
    };
    for i in 0..NA {
        let gi = a[i];
        if gi == u32::MAX { continue; }
        for j in 0..NB {
            let gj = b[j];
            if gj == u32::MAX { continue; }
            let (lo, hi) = if gi <= gj { (gi, gj) } else { (gj, gi) };
            out.push_position(resolve(lo, hi));
        }
    }
}

/// Write one block into its tile in the value buffer, the cell `(r, c)`
/// of the tile at `base + c * stride + r`. The tile holds the upper
/// block triangle, so the lower-numbered entity walks the rows. With
/// `ASSIGN` the whole tile is written; without, the block is added to
/// what the tile holds.
#[inline]
fn cross_tile<const ASSIGN: bool, const TRANSPOSED: bool, const NA: usize, const NB: usize, const P: usize, T: crate::utils::Float, F: crate::utils::Float>(
    a: &[u32; NA], b: &[u32; NB], values: &[T; P], vals: &mut [F], base: usize, stride: usize,
) {
    let (sa, sb) = (tile_start(a) as usize, tile_start(b) as usize);
    if sa == sb {
        // Aliased: both slots index one entity, so the pairs land on a
        // diagonal tile and which side is the row flips per element.
        // Two pairs share a cell, so an assigning block clears the tile
        // and adds.
        if ASSIGN {
            let n = a.iter().filter(|&&g| g != u32::MAX).count();
            for c in 0..n {
                vals[base + c * stride..base + c * stride + n].fill(F::zero());
            }
        }
        for i in 0..NA {
            let gi = a[i];
            if gi == u32::MAX { continue; }
            let row = i * NB;
            for j in 0..NB {
                let gj = b[j];
                if gj == u32::MAX { continue; }
                let (lo, hi) = if gi <= gj { (gi, gj) } else { (gj, gi) };
                let val = F::from(values[row + j]).unwrap();
                // The triangle stores each symmetric pair once, so a pair
                // that lands on the diagonal needs both contributions.
                let val = if gi == gj { val + val } else { val };
                vals[base + (hi as usize - sa) * stride + (lo as usize - sa)] += val;
            }
        }
        return;
    }
    let (step_a, step_b) = if (sa < sb) != TRANSPOSED { (1, stride) } else { (stride, 1) };
    for i in 0..NA {
        let gi = a[i];
        if gi == u32::MAX { continue; }
        let pa = base + (gi as usize - sa) * step_a;
        let row = i * NB;
        for j in 0..NB {
            let gj = b[j];
            if gj == u32::MAX { continue; }
            let val = F::from(values[row + j]).unwrap();
            let at = pa + (gj as usize - sb) * step_b;
            if ASSIGN {
                vals[at] = val;
            } else {
                vals[at] += val;
            }
        }
    }
}

/// The COO scatter of one block, upper triangle only.
#[inline]
fn cross_coo<const NA: usize, const NB: usize, const P: usize, T: crate::utils::Float, F: crate::utils::Float>(
    a: &[u32; NA], b: &[u32; NB], values: &[T; P], coo: &mut crate::simple_lm::CooMatrix<F>,
) {
    for i in 0..NA {
        let gi = a[i];
        if gi == u32::MAX { continue; }
        let row = i * NB;
        for j in 0..NB {
            let gj = b[j];
            if gj == u32::MAX { continue; }
            let (lo, hi) = if gi <= gj { (gi, gj) } else { (gj, gi) };
            let val = F::from(values[row + j]).unwrap();
            // Aliased diagonal: see cross_band.
            let val = if gi == gj { val + val } else { val };
            coo.push(lo, hi, val);
        }
    }
}

/// The direct CSC scatter of one block, by position lookup.
#[inline]
fn cross_direct<const NA: usize, const NB: usize, const P: usize, T: crate::utils::Float, F: crate::utils::Float>(
    a: &[u32; NA], b: &[u32; NB], values: &[T; P], csc: &mut crate::simple_lm::CscMatrix<F>,
) {
    for i in 0..NA {
        let gi = a[i];
        if gi == u32::MAX { continue; }
        let row = i * NB;
        for j in 0..NB {
            let gj = b[j];
            if gj == u32::MAX { continue; }
            let (lo, hi) = if gi <= gj { (gi, gj) } else { (gj, gi) };
            let val = F::from(values[row + j]).unwrap();
            // Aliased diagonal: see cross_band.
            let val = if gi == gj { val + val } else { val };
            if let Some(pos) = csc.find_pos(lo as usize, hi as usize) {
                csc.vals[pos] += val;
            }
        }
    }
}

/// The scatter of one block through the per-entry positions.
#[inline]
fn cross_mapped<const NA: usize, const NB: usize, const P: usize, T: crate::utils::Float, F: crate::utils::Float>(
    a: &[u32; NA], b: &[u32; NB], values: &[T; P], vals: &mut [F], positions: &[ValueIndex], cursor: &mut usize,
) {
    for i in 0..NA {
        let gi = a[i];
        if gi == u32::MAX { continue; }
        let row = i * NB;
        for j in 0..NB {
            let gj = b[j];
            if gj == u32::MAX { continue; }
            let val = F::from(values[row + j]).unwrap();
            // Aliased diagonal: see cross_band.
            let val = if gi == gj { val + val } else { val };
            vals[take_position(positions, cursor)] += val;
        }
    }
}

/// A list of cross blocks with the indices apart from the values: per
/// block the A and B indices and the tile position in one array, the
/// `NA x NB` values in one flat array. A block store holds its cross
/// blocks this way. The build pushes the indices only and
/// then calls [`finish`](Self::finish), which sizes the value array in
/// one zeroed allocation (never written by the build; the sweep zeroes
/// each block before it writes it) and keeps it when the length has not
/// changed.
#[derive(Clone)]
pub struct CrossBlockArray<const NA: usize, const NB: usize, const P: usize, T: crate::utils::Float = f64> {
    a: std::vec::Vec<[u32; NA]>,
    b: std::vec::Vec<[u32; NB]>,
    values: std::vec::Vec<T>,
    /// The global slot this array's first block holds. A range of the walk
    /// is a contiguous run of the numbering, so an array covering one runs
    /// from here; zero on an array covering all of them.
    base: u32,
}

impl<const NA: usize, const NB: usize, const P: usize, T: crate::utils::Float> Default for CrossBlockArray<NA, NB, P, T> {
    fn default() -> Self { Self::new() }
}

/// One block of a [`CrossBlockArray`] list, borrowed for the sweep's writes.
pub struct CrossBlockMut<'a, const NA: usize, const NB: usize, const P: usize, T: crate::utils::Float> {
    values: &'a mut [T; P],
}

impl<const NA: usize, const NB: usize, const P: usize, T: crate::utils::Float> CrossBlockMut<'_, NA, NB, P, T> {
    /// Reset the values to zero.
    #[inline]
    pub fn zero(&mut self) {
        self.values.fill(T::zero());
    }

    /// Add one residual's cross pairs `2 dr_a dr_b^T` into the tile. The
    /// residual itself belongs to the two entities' gradients, not here.
    #[inline]
    pub fn add_residual_cross(&mut self, dr_a: &[T; NA], dr_b: &[T; NB]) {
        cross_add(self.values, T::two(), dr_a, dr_b);
    }

    /// [`add_residual_cross`](Self::add_residual_cross) with the pairs
    /// scaled by the loss weight `w`. `w = 1` is the plain form.
    #[inline]
    pub fn add_residual_cross_with_loss(&mut self, w: T, dr_a: &[T; NA], dr_b: &[T; NB]) {
        cross_add(self.values, T::two() * w, dr_a, dr_b);
    }

    /// [`add_residual_cross`](Self::add_residual_cross) over the `KA`
    /// A-side parameters at the positions `at_a` and the `KB` B-side
    /// parameters at `at_b` (ascending); the row's other partials are
    /// zero and add nothing.
    #[inline(always)]
    pub fn add_residual_cross_at<const KA: usize, const KB: usize>(
        &mut self, dr_a: &[T; KA], at_a: &[usize; KA], dr_b: &[T; KB], at_b: &[usize; KB],
    ) {
        cross_add_at::<NB, P, KA, KB, T>(self.values, T::two(), dr_a, at_a, dr_b, at_b);
    }

    /// [`add_residual_cross_at`](Self::add_residual_cross_at) with the
    /// pairs scaled by the loss weight `w`.
    #[inline(always)]
    pub fn add_residual_cross_with_loss_at<const KA: usize, const KB: usize>(
        &mut self, w: T, dr_a: &[T; KA], at_a: &[usize; KA], dr_b: &[T; KB], at_b: &[usize; KB],
    ) {
        cross_add_at::<NB, P, KA, KB, T>(self.values, T::two() * w, dr_a, at_a, dr_b, at_b);
    }
}

impl<const NA: usize, const NB: usize, const P: usize, T: crate::utils::Float> CrossBlockArray<NA, NB, P, T> {
    const CHECK_P: () = assert!(P == NA * NB, "CrossBlockArray: P must equal NA*NB");

    /// The device assembly's table of this array, slot by slot: the tile
    /// as `(base, stride, flip)` from `resolve`, `flip` 1 when the
    /// b-side's span is the lower-numbered one and lies on the tile's
    /// rows (zeros when either side is fixed throughout). Over a list
    /// holding every block.
    pub fn device_table(&self, resolve: &mut dyn FnMut(u32, u32) -> (usize, usize, usize)) -> std::vec::Vec<u32> {
        assert!(self.base == 0, "a device table is built from a list holding every block");
        let mut tile = std::vec::Vec::with_capacity(3 * self.a.len());
        for (a, b) in self.a.iter().zip(&self.b) {
            let (ra, wa) = tile_extent(a);
            let (rb, wb) = tile_extent(b);
            if wa == 0 || wb == 0 {
                tile.extend_from_slice(&[0, 0, 0]);
                continue;
            }
            let flip = rb < ra;
            let (base, stride, _) = if flip { resolve(rb, ra) } else { resolve(ra, rb) };
            tile.extend_from_slice(&[device_word(base), device_word(stride), flip as u32]);
        }
        tile
    }

    /// An empty list.
    pub fn new() -> Self {
        let () = Self::CHECK_P;
        CrossBlockArray {
            a: std::vec::Vec::new(),
            b: std::vec::Vec::new(),
            values: std::vec::Vec::new(),
            base: 0,
        }
    }

    /// The number of blocks.
    pub fn len(&self) -> usize { self.a.len() }

    /// Bytes one block takes: its tile and its two index rows.
    pub const BLOCK_BYTES: usize = P * std::mem::size_of::<T>() + (NA + NB) * 4;

    /// The blocks held and the bytes of the arrays.
    pub fn footprint(&self) -> StoreFootprint {
        StoreFootprint {
            self_blocks: 0,
            cross_blocks: self.a.len(),
            coo_entries: 0,
            bytes: self.values.len() * std::mem::size_of::<T>() + self.a.len() * NA * 4 + self.b.len() * NB * 4,
        }
    }

    /// True if the list holds no block.
    pub fn is_empty(&self) -> bool { self.a.is_empty() }

    /// Drop every block's indices; the value storage stays for `finish`.
    pub fn clear(&mut self) {
        self.a.clear();
        self.b.clear();
    }

    /// Room for `n` more blocks' indices.
    pub fn reserve(&mut self, n: usize) {
        self.a.reserve(n);
        self.b.reserve(n);
    }

    /// Append a block with its parameter indices, unbound.
    #[inline]
    pub fn push(&mut self, a: &[u32; NA], b: &[u32; NB]) {
        self.a.push(*a);
        self.b.push(*b);
    }

    /// Size the value array to the blocks pushed: a fresh zeroed
    /// allocation when the length changed, else the existing storage,
    /// whose stale values the sweep overwrites.
    pub fn finish(&mut self) {
        let n = self.a.len() * P;
        if self.values.len() != n {
            self.values = vec![T::zero(); n];
        }
    }

    /// Reset every tile.
    pub fn zero(&mut self) {
        self.values.fill(T::zero());
    }

    /// The block at the marker's global `slot`, for writing. An array
    /// covering one run of the walk (`split`) opens on its
    /// [`base`](Self::base); a whole one is addressed by the slot as it
    /// stands. The sweep decides `split` once from its range table, as
    /// for [`SelfBlockArray::slab_of`].
    #[inline]
    pub fn block_mut(&mut self, split: bool, slot: usize) -> CrossBlockMut<'_, NA, NB, P, T> {
        let k = if split { slot - self.base as usize } else { slot };
        let values: &mut [T; P] = (&mut self.values[k * P..(k + 1) * P]).try_into().unwrap();
        CrossBlockMut { values }
    }

    /// The global slot this array opens on.
    pub fn base(&self) -> u32 { self.base }

    /// Set the global slot this array opens on.
    pub fn set_base(&mut self, base: u32) { self.base = base; }

    /// The indices of block `k`.
    pub fn indices(&self, k: usize) -> (&[u32; NA], &[u32; NB]) {
        (&self.a[k], &self.b[k])
    }

    /// The values of block `k`, row-major `NA x NB`.
    pub fn values(&self, k: usize) -> &[T] {
        &self.values[k * P..(k + 1) * P]
    }

    fn block(&self, k: usize) -> &[T; P] {
        (&self.values[k * P..(k + 1) * P]).try_into().unwrap()
    }

    /// Append one representative scalar coordinate of each tile, over
    /// every block. Structure only, no values.
    pub fn collect_hessian_cells(&self, out: &mut std::vec::Vec<(u32, u32)>) {
        for k in 0..self.a.len() {
            cross_cells(&self.a[k], &self.b[k], out);
        }
    }

    /// Record where each tile scatters in the assembled value buffer, over
    /// every block, as array `array` of store `store`. See
    /// [`LmProblemInternals::bind_hessian_positions`](crate::simple_lm::LmProblemInternals::bind_hessian_positions).
    pub fn bind_hessian_positions(&self, binder: &mut HessianBinder, out: &mut PositionStream, store: usize, array: usize) {
        out.reserve_tiles(self.a.len());
        for k in 0..self.a.len() {
            cross_bind(&self.a[k], &self.b[k], binder, out, store, array, k);
        }
    }

    /// Write block `k` over its tile, which lies in `vals` from `base`
    /// with its columns `stride` apart (see [`TileSource`]).
    #[inline]
    pub fn assign_block<F: crate::utils::Float>(&self, k: usize, vals: &mut [F], base: usize, stride: usize) {
        cross_tile::<true, false, NA, NB, P, _, _>(&self.a[k], &self.b[k], self.block(k), vals, base, stride);
    }

    /// Add block `k` to what its tile holds.
    #[inline]
    pub fn add_block<F: crate::utils::Float>(&self, k: usize, vals: &mut [F], base: usize, stride: usize) {
        cross_tile::<false, false, NA, NB, P, _, _>(&self.a[k], &self.b[k], self.block(k), vals, base, stride);
    }

    /// Write block `k` in the opposite orientation to its public indices.
    #[inline]
    pub fn transposed_block<F: crate::utils::Float>(&self, k: usize, vals: &mut [F], base: usize, stride: usize, assign: bool) {
        if assign {
            cross_tile::<true, true, NA, NB, P, _, _>(&self.a[k], &self.b[k], self.block(k), vals, base, stride);
        } else {
            cross_tile::<false, true, NA, NB, P, _, _>(&self.a[k], &self.b[k], self.block(k), vals, base, stride);
        }
    }

    /// Add every tile into the dense symmetric Hessian, at `(A, B)` and
    /// its transpose.
    pub fn accumulate_hessian<F: crate::utils::Float>(&self, hessian: &mut [F]) {
        for k in 0..self.a.len() {
            cross_dense(&self.a[k], &self.b[k], self.block(k), hessian);
        }
    }

    /// Add every tile into an upper-band Hessian of half-bandwidth `kd`
    /// (LAPACK layout). Errors when an entry falls outside the band.
    pub fn accumulate_hessian_band<F: crate::utils::Float>(&self, band: &mut [F], kd: usize)
        -> Result<(), crate::simple_lm::SetupError>
    {
        for k in 0..self.a.len() {
            cross_band(&self.a[k], &self.b[k], self.block(k), band, kd)?;
        }
        Ok(())
    }

    /// Push every tile into a COO Hessian as `(row, col, value)` triplets.
    pub fn accumulate_hessian_sparse<F: crate::utils::Float>(&self, coo: &mut crate::simple_lm::CooMatrix<F>) {
        for k in 0..self.a.len() {
            cross_coo(&self.a[k], &self.b[k], self.block(k), coo);
        }
    }

    /// Add every tile straight into an already-patterned CSC Hessian,
    /// looking each entry up by column.
    pub fn accumulate_hessian_sparse_direct<F: crate::utils::Float>(&self, csc: &mut crate::simple_lm::CscMatrix<F>) {
        for k in 0..self.a.len() {
            cross_direct(&self.a[k], &self.b[k], self.block(k), csc);
        }
    }

    /// Add every block into the assembled value buffer through the
    /// per-entry positions [`bind_hessian_positions`](Self::bind_hessian_positions)
    /// recorded against a pattern without tiles, reading them in the same
    /// order.
    pub fn accumulate_hessian_sparse_indexed<F: crate::utils::Float>(&self, vals: &mut [F], positions: &[ValueIndex], cursor: &mut usize) {
        for k in 0..self.a.len() {
            cross_mapped(&self.a[k], &self.b[k], self.block(k), vals, positions, cursor);
        }
    }
}



// ---------------------------------------------------------------------------
// Variable-width cross blocks
// ---------------------------------------------------------------------------

/// A fixed slot position in a block's row map.
const VAR_NO_ROW: u16 = u16::MAX;
/// A fixed slot position in a block's column map.
const VAR_NO_COL: u8 = u8::MAX;

/// One block of a [`VarCrossBlockArray`]: where its live rectangle lies
/// in the values, each side's first live global index and live width,
/// and per side the live slot positions and the compact place of every
/// slot position. A side's live indices are one ascending run (what
/// `tile_extent` asserts), so a live slot's compact place is its
/// index minus the side's first.
#[derive(Clone, Copy, Debug)]
pub struct VarCrossMeta<const NA: usize, const NB: usize> {
    /// First value of the block.
    off: u32,
    /// First live global index of the A side; `u32::MAX` when every
    /// slot of the side is fixed and the block stores nothing.
    sa: u32,
    /// The same for the B side.
    sb: u32,
    /// Live width of the A side.
    wa: u8,
    /// Live width of the B side.
    wb: u8,
    /// The live slot positions of the A side, ascending, in the first
    /// `wa` entries: what a write over every slot walks.
    live_a: [u8; NA],
    /// The same for the B side, `wb` entries.
    live_b: [u8; NB],
    /// Slot position to the offset of its row, `ci * wb`; `VAR_NO_ROW`
    /// for a fixed one. What a write over a subset of slots maps through.
    rows: [u16; NA],
    /// Slot position to its column `cj`; `VAR_NO_COL` for a fixed one.
    cols: [u8; NB],
}

impl<const NA: usize, const NB: usize> VarCrossMeta<NA, NB> {
    /// The block of index rows `a` and `b`, its values from `off`.
    fn new(a: &[u32; NA], b: &[u32; NB], off: usize) -> Self {
        let (sa, wa) = tile_extent(a);
        let (sb, wb) = tile_extent(b);
        let mut rows = [VAR_NO_ROW; NA];
        let mut live_a = [0u8; NA];
        for i in 0..NA {
            if a[i] != u32::MAX {
                let ci = (a[i] - sa) as usize;
                rows[i] = (ci * wb) as u16;
                live_a[ci] = i as u8;
            }
        }
        let mut cols = [VAR_NO_COL; NB];
        let mut live_b = [0u8; NB];
        for j in 0..NB {
            if b[j] != u32::MAX {
                let cj = (b[j] - sb) as usize;
                cols[j] = cj as u8;
                live_b[cj] = j as u8;
            }
        }
        let off = u32::try_from(off)
            .expect("a variable-width cross array holds up to 2^32 values");
        VarCrossMeta { off, sa, sb, wa: wa as u8, wb: wb as u8, live_a, live_b, rows, cols }
    }

    /// The values the block holds.
    #[inline]
    fn len(&self) -> usize { self.wa as usize * self.wb as usize }
}

/// `values += scale * dr_a * dr_b^T` over the rows `at_a` and the
/// columns `at_b` of a variable-width block, each position mapped
/// through the block's row and column maps; a fixed position adds
/// nothing. Always inlined: the positions are literals at the call.
#[inline(always)]
fn var_cross_add<const NA: usize, const NB: usize, const KA: usize, const KB: usize, T: crate::utils::Float>(
    values: &mut [T], rows: &[u16; NA], cols: &[u8; NB], scale: T,
    dr_a: &[T; KA], at_a: &[usize; KA], dr_b: &[T; KB], at_b: &[usize; KB],
) {
    debug_assert!(at_a.windows(2).all(|w| w[0] < w[1]) && at_a.last().is_none_or(|&l| l < NA)
        && at_b.windows(2).all(|w| w[0] < w[1]) && at_b.last().is_none_or(|&l| l < NB),
        "positions must ascend and lie within the block");
    for i in 0..KA {
        let ro = rows[at_a[i]];
        if ro == VAR_NO_ROW { continue; }
        let sai = scale * dr_a[i];
        let ro = ro as usize;
        for j in 0..KB {
            let cj = cols[at_b[j]];
            if cj == VAR_NO_COL { continue; }
            values[ro + cj as usize] += sai * dr_b[j];
        }
    }
}

/// A list of cross blocks each stored at its live size: per block the
/// `wa x wb` rectangle of its two sides' live parameters, row-major,
/// the blocks back to back in one value array, and a [`VarCrossMeta`]
/// saying where and how wide. What a
/// [`VarCrossBlock`](crate::model::VarCrossBlock) field declares.
///
/// Against [`CrossBlockArray`], which stores the full `NA x NB` tile
/// whatever the indices say: a fixed parameter takes no room here, so
/// the zeroing, the sweep's writes and the scatter touch the live cells
/// only. A write over every slot walks the block's live positions and
/// gathers their partials, `wa x wb` products; a write over a subset of
/// slots maps each through the block's meta, which a fixed-width block
/// does not need. The build pushes the index rows as for a
/// `CrossBlockArray`, then [`finish`](Self::finish) sizes the values; a
/// block's tile and its readers follow from its extents alone, compact
/// row `ci` being global index `sa + ci`.
#[derive(Clone)]
pub struct VarCrossBlockArray<const NA: usize, const NB: usize, T: crate::utils::Float = f64> {
    meta: std::vec::Vec<VarCrossMeta<NA, NB>>,
    values: std::vec::Vec<T>,
    /// The values the blocks pushed take: the next block's offset.
    total: usize,
    /// As [`CrossBlockArray::base`].
    base: u32,
}

impl<const NA: usize, const NB: usize, T: crate::utils::Float> Default for VarCrossBlockArray<NA, NB, T> {
    fn default() -> Self { Self::new() }
}

/// One block of a [`VarCrossBlockArray`], borrowed for the sweep's
/// writes. The same methods as [`CrossBlockMut`].
pub struct VarCrossBlockMut<'a, const NA: usize, const NB: usize, T: crate::utils::Float> {
    values: &'a mut [T],
    /// The live slot positions of each side, `wa` and `wb` long.
    live_a: &'a [u8],
    live_b: &'a [u8],
    rows: &'a [u16; NA],
    cols: &'a [u8; NB],
}

impl<const NA: usize, const NB: usize, T: crate::utils::Float> VarCrossBlockMut<'_, NA, NB, T> {
    /// Reset the values to zero.
    #[inline]
    pub fn zero(&mut self) {
        self.values.fill(T::zero());
    }

    /// Add one residual's cross pairs `2 dr_a dr_b^T` over the live
    /// parameters, walking the block's live positions; a fixed one is
    /// never read.
    #[inline]
    pub fn add_residual_cross(&mut self, dr_a: &[T; NA], dr_b: &[T; NB]) {
        self.add(T::two(), dr_a, dr_b);
    }

    /// [`add_residual_cross`](Self::add_residual_cross) with the pairs
    /// scaled by the loss weight `w`.
    #[inline]
    pub fn add_residual_cross_with_loss(&mut self, w: T, dr_a: &[T; NA], dr_b: &[T; NB]) {
        self.add(T::two() * w, dr_a, dr_b);
    }

    /// [`add_residual_cross`](Self::add_residual_cross) over the `KA`
    /// A-side parameters at the positions `at_a` and the `KB` B-side
    /// parameters at `at_b` (ascending); the row's other partials are
    /// zero and add nothing.
    #[inline(always)]
    pub fn add_residual_cross_at<const KA: usize, const KB: usize>(
        &mut self, dr_a: &[T; KA], at_a: &[usize; KA], dr_b: &[T; KB], at_b: &[usize; KB],
    ) {
        var_cross_add(self.values, self.rows, self.cols, T::two(), dr_a, at_a, dr_b, at_b);
    }

    /// [`add_residual_cross_at`](Self::add_residual_cross_at) with the
    /// pairs scaled by the loss weight `w`.
    #[inline(always)]
    pub fn add_residual_cross_with_loss_at<const KA: usize, const KB: usize>(
        &mut self, w: T, dr_a: &[T; KA], at_a: &[usize; KA], dr_b: &[T; KB], at_b: &[usize; KB],
    ) {
        var_cross_add(self.values, self.rows, self.cols, T::two() * w, dr_a, at_a, dr_b, at_b);
    }

    /// `values += scale * dr_a * dr_b^T` over the live slots: a walk of
    /// the block's live positions, gathering each side's partials, so
    /// the work is the live rectangle whatever the declared width. A
    /// row whose `dr_a` is zero is skipped.
    #[inline]
    fn add(&mut self, scale: T, dr_a: &[T; NA], dr_b: &[T; NB]) {
        let wb = self.live_b.len();
        for (ia, &i) in self.live_a.iter().enumerate() {
            let dai = dr_a[i as usize];
            if dai == T::zero() { continue; }
            let sai = scale * dai;
            let row = &mut self.values[ia * wb..(ia + 1) * wb];
            for (cell, &j) in row.iter_mut().zip(self.live_b) {
                *cell += sai * dr_b[j as usize];
            }
        }
    }
}

impl<const NA: usize, const NB: usize, T: crate::utils::Float> VarCrossBlockArray<NA, NB, T> {
    const CHECK_SIDES: () = assert!(NA <= u8::MAX as usize && NB <= u8::MAX as usize,
        "VarCrossBlockArray: a side holds up to 255 parameters");

    /// An empty list.
    pub fn new() -> Self {
        let () = Self::CHECK_SIDES;
        VarCrossBlockArray {
            meta: std::vec::Vec::new(),
            values: std::vec::Vec::new(),
            total: 0,
            base: 0,
        }
    }

    /// The number of blocks.
    pub fn len(&self) -> usize { self.meta.len() }

    /// Bytes one block takes besides its values.
    pub const META_BYTES: usize = std::mem::size_of::<VarCrossMeta<NA, NB>>();

    /// The blocks held and the bytes of the arrays.
    pub fn footprint(&self) -> StoreFootprint {
        StoreFootprint {
            self_blocks: 0,
            cross_blocks: self.meta.len(),
            coo_entries: 0,
            bytes: self.value_bytes() + self.meta.len() * Self::META_BYTES,
        }
    }

    /// Bytes the blocks' values take.
    pub fn value_bytes(&self) -> usize { self.values.len() * std::mem::size_of::<T>() }

    /// True if the list holds no block.
    pub fn is_empty(&self) -> bool { self.meta.is_empty() }

    /// Drop every block; the value storage stays for `finish`.
    pub fn clear(&mut self) {
        self.meta.clear();
        self.total = 0;
    }

    /// Room for `n` more blocks.
    pub fn reserve(&mut self, n: usize) {
        self.meta.reserve(n);
    }

    /// Append a block with its parameter indices (`u32::MAX` for a fixed
    /// one). Each side's live indices must be one ascending run, as an
    /// entity's are.
    #[inline]
    pub fn push(&mut self, a: &[u32; NA], b: &[u32; NB]) {
        let m = VarCrossMeta::new(a, b, self.total);
        self.total += m.len();
        self.meta.push(m);
    }

    /// Size the value array to the blocks pushed: a fresh zeroed
    /// allocation when the length changed, else the existing storage,
    /// whose stale values the sweep's [`zero`](Self::zero) clears.
    pub fn finish(&mut self) {
        if self.values.len() != self.total {
            self.values = vec![T::zero(); self.total];
        }
    }

    /// Reset every block.
    pub fn zero(&mut self) {
        self.values.fill(T::zero());
    }

    /// The block at the marker's global `slot`, for writing; `split` as
    /// for [`CrossBlockArray::block_mut`].
    #[inline]
    pub fn block_mut(&mut self, split: bool, slot: usize) -> VarCrossBlockMut<'_, NA, NB, T> {
        let k = if split { slot - self.base as usize } else { slot };
        let m = &self.meta[k];
        let off = m.off as usize;
        VarCrossBlockMut {
            values: &mut self.values[off..off + m.len()],
            live_a: &m.live_a[..m.wa as usize],
            live_b: &m.live_b[..m.wb as usize],
            rows: &m.rows,
            cols: &m.cols,
        }
    }

    /// The global slot this array opens on.
    pub fn base(&self) -> u32 { self.base }

    /// Set the global slot this array opens on.
    pub fn set_base(&mut self, base: u32) { self.base = base; }

    /// The extent of block `k`: each side's first live global index
    /// (`u32::MAX` when the side is entirely fixed) and live width, as
    /// `(sa, wa, sb, wb)`.
    pub fn extent(&self, k: usize) -> (u32, usize, u32, usize) {
        let m = &self.meta[k];
        (m.sa, m.wa as usize, m.sb, m.wb as usize)
    }

    /// The values of block `k`, row-major `wa x wb`.
    pub fn values(&self, k: usize) -> &[T] {
        let m = &self.meta[k];
        &self.values[m.off as usize..m.off as usize + m.len()]
    }

    /// The pairs of block `k`: the A and B global indices and the value,
    /// in row-major order over the live rectangle.
    #[inline]
    fn pairs(&self, k: usize) -> impl Iterator<Item = (u32, u32, T)> + '_ {
        let m = &self.meta[k];
        let (wa, wb) = (m.wa as usize, m.wb as usize);
        let v = &self.values[m.off as usize..m.off as usize + wa * wb];
        (0..wa).flat_map(move |ci| {
            (0..wb).map(move |cj| (m.sa + ci as u32, m.sb + cj as u32, v[ci * wb + cj]))
        })
    }

    /// Append one representative scalar coordinate of each block's cell,
    /// over every block. Structure only, no values.
    pub fn collect_hessian_cells(&self, out: &mut std::vec::Vec<(u32, u32)>) {
        for m in &self.meta {
            if m.wa > 0 && m.wb > 0 {
                out.push((m.sa.min(m.sb), m.sa.max(m.sb)));
            }
        }
    }

    /// Record where each block scatters in the assembled value buffer,
    /// over every block, as array `array` of store `store`: its tile, or
    /// one position per entry on a pattern without tiles. See
    /// [`LmProblemInternals::bind_hessian_positions`](crate::simple_lm::LmProblemInternals::bind_hessian_positions).
    pub fn bind_hessian_positions(&self, binder: &mut HessianBinder, out: &mut PositionStream, store: usize, array: usize) {
        out.reserve_tiles(self.meta.len());
        let resolve = match binder {
            HessianBinder::Tiled(bind) => {
                out.tiled = true;
                for (k, m) in self.meta.iter().enumerate() {
                    if m.wa == 0 || m.wb == 0 {
                        continue;
                    }
                    // The tile holds the upper block triangle, so the
                    // lower-numbered side walks the rows.
                    let (r, rows, c, cols) = if m.sa <= m.sb {
                        (m.sa, m.wa, m.sb, m.wb)
                    } else {
                        (m.sb, m.wb, m.sa, m.wa)
                    };
                    let (base, stride, segment) = out.resolve(*bind, r, c);
                    out.push_tile(base, stride, segment, store, array, k, rows as usize, cols as usize);
                }
                return;
            }
            HessianBinder::Scalar(resolve) => resolve,
        };
        for k in 0..self.meta.len() {
            for (gi, gj, _) in self.pairs(k) {
                let (lo, hi) = if gi <= gj { (gi, gj) } else { (gj, gi) };
                out.push_position(resolve(lo, hi));
            }
        }
    }

    /// Write block `k` over its tile, which lies in `vals` from `base`
    /// with its columns `stride` apart (see [`TileSource`]).
    #[inline]
    pub fn assign_block<F: crate::utils::Float>(&self, k: usize, vals: &mut [F], base: usize, stride: usize) {
        self.tile::<true, false, F>(k, vals, base, stride);
    }

    /// Add block `k` to what its tile holds.
    #[inline]
    pub fn add_block<F: crate::utils::Float>(&self, k: usize, vals: &mut [F], base: usize, stride: usize) {
        self.tile::<false, false, F>(k, vals, base, stride);
    }

    /// Write block `k` in the opposite orientation to its public indices.
    #[inline]
    pub fn transposed_block<F: crate::utils::Float>(&self, k: usize, vals: &mut [F], base: usize, stride: usize, assign: bool) {
        if assign {
            self.tile::<true, true, F>(k, vals, base, stride);
        } else {
            self.tile::<false, true, F>(k, vals, base, stride);
        }
    }

    /// Write block `k` into its tile, the cell `(r, c)` of the tile at
    /// `base + c * stride + r`, the lower-numbered side walking the
    /// rows. With `ASSIGN` the whole tile is written, else the block is
    /// added to what it holds. The tile is the live rectangle, so every
    /// cell is reached and no index is tested.
    #[inline]
    fn tile<const ASSIGN: bool, const TRANSPOSED: bool, F: crate::utils::Float>(&self, k: usize, vals: &mut [F], base: usize, stride: usize) {
        let m = &self.meta[k];
        let (wa, wb) = (m.wa as usize, m.wb as usize);
        let v = &self.values[m.off as usize..m.off as usize + wa * wb];
        if m.sa == m.sb {
            // Aliased: both sides index one entity, so the pairs land on
            // a diagonal tile and which side is the row flips per
            // element. Two pairs share a cell, so an assigning block
            // clears the tile and adds; a pair on the diagonal counts
            // for both symmetric halves.
            if ASSIGN {
                for c in 0..wa {
                    vals[base + c * stride..base + c * stride + wa].fill(F::zero());
                }
            }
            for ci in 0..wa {
                for cj in 0..wb {
                    let (lo, hi) = if ci <= cj { (ci, cj) } else { (cj, ci) };
                    let val = F::from(v[ci * wb + cj]).unwrap();
                    let val = if ci == cj { val + val } else { val };
                    vals[base + hi * stride + lo] += val;
                }
            }
            return;
        }
        let (step_a, step_b) = if (m.sa < m.sb) != TRANSPOSED { (1, stride) } else { (stride, 1) };
        for ci in 0..wa {
            let pa = base + ci * step_a;
            let row = &v[ci * wb..(ci + 1) * wb];
            for cj in 0..wb {
                let at = pa + cj * step_b;
                let val = F::from(row[cj]).unwrap();
                if ASSIGN {
                    vals[at] = val;
                } else {
                    vals[at] += val;
                }
            }
        }
    }

    /// Add every block into the dense symmetric Hessian, at `(A, B)` and
    /// its transpose.
    pub fn accumulate_hessian<F: crate::utils::Float>(&self, hessian: &mut [F]) {
        let n_total = (hessian.len() as f64).sqrt() as usize;
        for k in 0..self.meta.len() {
            for (gi, gj, v) in self.pairs(k) {
                let (gi, gj) = (gi as usize, gj as usize);
                let val = F::from(v).unwrap();
                hessian[gi * n_total + gj] += val;
                hessian[gj * n_total + gi] += val;
            }
        }
    }

    /// Add every block into an upper-band Hessian of half-bandwidth `kd`
    /// (LAPACK layout). Errors when an entry falls outside the band.
    pub fn accumulate_hessian_band<F: crate::utils::Float>(&self, band: &mut [F], kd: usize)
        -> Result<(), crate::simple_lm::SetupError>
    {
        let ldab = kd + 1;
        for k in 0..self.meta.len() {
            for (gi, gj, v) in self.pairs(k) {
                let (gi, gj) = (gi as usize, gj as usize);
                let (lo, hi) = if gi <= gj { (gi, gj) } else { (gj, gi) };
                if hi - lo > kd {
                    return Err(crate::simple_lm::SetupError::BandOverflow { row: lo, col: hi, kd });
                }
                let val = F::from(v).unwrap();
                // Aliased diagonal: see cross_band.
                let val = if gi == gj { val + val } else { val };
                band[(kd + lo - hi) + hi * ldab] += val;
            }
        }
        Ok(())
    }

    /// Push every block into a COO Hessian as `(row, col, value)`
    /// triplets, upper triangle only.
    pub fn accumulate_hessian_sparse<F: crate::utils::Float>(&self, coo: &mut crate::simple_lm::CooMatrix<F>) {
        for k in 0..self.meta.len() {
            for (gi, gj, v) in self.pairs(k) {
                let (lo, hi) = if gi <= gj { (gi, gj) } else { (gj, gi) };
                let val = F::from(v).unwrap();
                let val = if gi == gj { val + val } else { val };
                coo.push(lo, hi, val);
            }
        }
    }

    /// Add every block straight into an already-patterned CSC Hessian,
    /// looking each entry up by column.
    pub fn accumulate_hessian_sparse_direct<F: crate::utils::Float>(&self, csc: &mut crate::simple_lm::CscMatrix<F>) {
        for k in 0..self.meta.len() {
            for (gi, gj, v) in self.pairs(k) {
                let (lo, hi) = if gi <= gj { (gi, gj) } else { (gj, gi) };
                let val = F::from(v).unwrap();
                let val = if gi == gj { val + val } else { val };
                if let Some(pos) = csc.find_pos(lo as usize, hi as usize) {
                    csc.vals[pos] += val;
                }
            }
        }
    }

    /// Add every block into the assembled value buffer through the
    /// per-entry positions [`bind_hessian_positions`](Self::bind_hessian_positions)
    /// recorded against a pattern without tiles, reading them in the same
    /// order.
    pub fn accumulate_hessian_sparse_indexed<F: crate::utils::Float>(&self, vals: &mut [F], positions: &[ValueIndex], cursor: &mut usize) {
        for k in 0..self.meta.len() {
            for (gi, gj, v) in self.pairs(k) {
                let val = F::from(v).unwrap();
                let val = if gi == gj { val + val } else { val };
                vals[take_position(positions, cursor)] += val;
            }
        }
    }
}


// ---------------------------------------------------------------------------
// Variable-width self blocks
// ---------------------------------------------------------------------------

/// A fixed slot position in a block's position map.
const VAR_NO_POS: u8 = u8::MAX;

/// One entity's block in a [`VarSelfBlockArray`]: where its compact
/// triangle and stash lie in the values, its first live global index
/// and live width, the live slot positions and the compact place of
/// every slot position. The live indices are one ascending run, so a
/// live slot's compact place is its index minus the first.
#[derive(Clone, Copy, Debug)]
pub struct VarSelfMeta<const N: usize> {
    /// First value of the block: the triangle, then the stash.
    off: u32,
    /// First entry of the block's stash in the array a [`GradPolicy`]
    /// keeps apart: `w` entries, then `w` remainders when it compensates.
    goff: u32,
    /// First live global index; `u32::MAX` when every slot is fixed
    /// and the block stores nothing.
    s: u32,
    /// Live width.
    w: u8,
    /// The live slot positions, ascending, in the first `w` entries:
    /// what a write over every slot walks.
    live: [u8; N],
    /// Slot position to its compact place; `VAR_NO_POS` for a fixed
    /// one. What a write over a subset of slots maps through.
    pos: [u8; N],
}

impl<const N: usize> VarSelfMeta<N> {
    /// The block of index row `indices`, its values from `off` and its
    /// apart stash from `goff`.
    fn new(indices: &[u32; N], off: usize, goff: usize) -> Self {
        let (s, w) = tile_extent(indices);
        let mut live = [0u8; N];
        let mut pos = [VAR_NO_POS; N];
        for i in 0..N {
            if indices[i] != u32::MAX {
                let ci = (indices[i] - s) as usize;
                pos[i] = ci as u8;
                live[ci] = i as u8;
            }
        }
        let off = u32::try_from(off)
            .expect("a variable-width self array holds up to 2^32 values");
        let goff = u32::try_from(goff)
            .expect("a variable-width self array holds up to 2^32 stash entries");
        VarSelfMeta { off, goff, s, w: w as u8, live, pos }
    }

    /// The entries of the triangle.
    #[inline]
    fn tri(&self) -> usize {
        let w = self.w as usize;
        w * (w + 1) / 2
    }

    /// The values the block holds: the triangle, then the stash.
    #[inline]
    fn len(&self) -> usize { self.tri() + self.w as usize }
}

/// A slab of self blocks each stored at its live size: per entity the
/// upper triangle over its `w` live parameters and their `w` gradient
/// entries, back to back in one value array, and a [`VarSelfMeta`]
/// saying where and how wide. What a
/// [`VarSelfBlock`](crate::model::VarSelfBlock) field declares.
///
/// Against [`SelfBlockArray`], which stores the full `N` by `N`
/// triangle and the `N` stash whatever the indices say: a fixed
/// parameter takes no room here, so the zeroing, the sweep's writes,
/// the gather and the scatter touch the live cells only. A write over
/// every slot walks the block's live positions and gathers their
/// partials; a write over a subset of slots maps each through the
/// block's meta. The slab is built and addressed as a `SelfBlockArray`
/// is (`push`, `push_at`, the map of a split store, `slab_of`), and
/// its readers work from the extent alone, compact position `ci` being
/// global index `s + ci`.
#[derive(Clone)]
pub struct VarSelfBlockArray<const N: usize, T: crate::utils::Float = f64, P: GradPolicy<T> = GradPlain> {
    entity: std::vec::Vec<u32>,
    meta: std::vec::Vec<VarSelfMeta<N>>,
    data: std::vec::Vec<T>,
    /// The stashes under a policy that keeps them apart (see
    /// [`SelfBlockArray`]): per entity `w` entries, then `w` remainders
    /// when it compensates, at the meta's `goff`. Empty under the plain
    /// policy, whose stash follows the triangle in `data`.
    grad: std::vec::Vec<P::Acc>,
    /// The values the blocks pushed take: the next block's offset.
    total: usize,
    /// The apart stash entries the blocks pushed take.
    total_g: usize,
    /// As [`SelfBlockArray`]'s map: global slot to slab position for a
    /// slab holding only some of the entities.
    map: std::vec::Vec<u32>,
}

impl<const N: usize, T: crate::utils::Float, P: GradPolicy<T>> Default for VarSelfBlockArray<N, T, P> {
    fn default() -> Self { Self::new() }
}

impl<const N: usize, T: crate::utils::Float, P: GradPolicy<T>> VarSelfBlockArray<N, T, P> {
    const CHECK_WIDTH: () = assert!(N <= u8::MAX as usize,
        "VarSelfBlockArray: an entity holds up to 255 parameters");
    /// Apart stash entries per live parameter: the entry, and its
    /// remainder when the policy compensates.
    const GPER: usize = if P::KAHAN { 2 } else { 1 };

    /// The device assembly's table of this array, as
    /// [`SelfBlockArray::device_table`]'s: per slot the entity's `N`
    /// global parameter indices (`u32::MAX` for a fixed one) and its tile
    /// `(base, stride, start)`. Over a slab holding every entity.
    pub fn device_table(&self, resolve: &mut dyn FnMut(u32, u32) -> (usize, usize, usize)) -> (std::vec::Vec<u32>, std::vec::Vec<u32>) {
        assert!(self.map.is_empty(), "a device table is built from a slab holding every entity");
        let mut idx = std::vec::Vec::with_capacity(N * self.meta.len());
        let mut tile = std::vec::Vec::with_capacity(3 * self.meta.len());
        for m in &self.meta {
            idx.extend(m.pos.iter().map(|&p| if p == VAR_NO_POS { u32::MAX } else { m.s + p as u32 }));
            if m.w == 0 {
                tile.extend_from_slice(&[0, 0, 0]);
            } else {
                let (base, stride, _) = resolve(m.s, m.s);
                tile.extend_from_slice(&[device_word(base), device_word(stride), m.s]);
            }
        }
        (idx, tile)
    }

    /// An empty slab.
    pub fn new() -> Self {
        let () = Self::CHECK_WIDTH;
        VarSelfBlockArray {
            entity: std::vec::Vec::new(),
            meta: std::vec::Vec::new(),
            data: std::vec::Vec::new(),
            grad: std::vec::Vec::new(),
            total: 0,
            total_g: 0,
            map: std::vec::Vec::new(),
        }
    }

    /// The number of entities.
    pub fn len(&self) -> usize { self.entity.len() }

    /// Bytes one block takes besides its values: its meta and its slot.
    pub const META_BYTES: usize = std::mem::size_of::<VarSelfMeta<N>>() + 4;

    /// The blocks held and the bytes of the arrays, the map included.
    pub fn footprint(&self) -> StoreFootprint {
        StoreFootprint {
            self_blocks: self.entity.len(),
            cross_blocks: 0,
            coo_entries: 0,
            bytes: self.value_bytes() + self.entity.len() * Self::META_BYTES + self.map.len() * 4,
        }
    }

    /// Bytes the blocks' values take, the apart stashes included.
    pub fn value_bytes(&self) -> usize {
        self.data.len() * std::mem::size_of::<T>() + self.grad.len() * std::mem::size_of::<P::Acc>()
    }

    /// Bytes the values of every entity held by any of `arrays` take,
    /// each entity once: the split stores of a solve hold an entity in
    /// every store whose range touches it, and the whole model holds it
    /// once.
    pub fn whole_value_bytes<'a>(arrays: impl Iterator<Item = &'a Self>) -> usize
    where
        T: 'a,
    {
        let mut seen: std::vec::Vec<bool> = std::vec::Vec::new();
        let mut values = 0usize;
        for a in arrays {
            for (k, &e) in a.entity.iter().enumerate() {
                let e = e as usize;
                if seen.len() <= e {
                    seen.resize(e + 1, false);
                }
                if !seen[e] {
                    seen[e] = true;
                    values += a.meta[k].len();
                }
            }
        }
        values * std::mem::size_of::<T>()
    }

    /// True if the slab holds no entity.
    pub fn is_empty(&self) -> bool { self.entity.is_empty() }

    /// Drop every entity; the value storage stays for `finish`. The map
    /// goes too, as for [`SelfBlockArray::clear`].
    pub fn clear(&mut self) {
        self.entity.clear();
        self.meta.clear();
        self.map.clear();
        self.total = 0;
        self.total_g = 0;
    }

    /// True if `slot` already has a place in this slab.
    #[inline]
    pub fn holds(&self, slot: usize) -> bool {
        self.map.get(slot).is_some_and(|&k| k != u32::MAX)
    }

    /// Room for `n` more entities.
    pub fn reserve(&mut self, n: usize) {
        self.entity.reserve(n);
        self.meta.reserve(n);
    }

    /// Append the entity at container slot `entity` with its parameter
    /// indices (`u32::MAX` for a fixed one, the live ones one ascending
    /// run), and return the slab slot it took.
    #[inline]
    pub fn push(&mut self, entity: u32, indices: &[u32; N]) -> u32 {
        let k = self.entity.len() as u32;
        let m = VarSelfMeta::new(indices, self.total, self.total_g);
        self.total += m.len();
        if P::APART {
            self.total_g += m.w as usize * Self::GPER;
        }
        self.entity.push(entity);
        self.meta.push(m);
        k
    }

    /// Record that global `slot` sits at slab slot `k`; see
    /// [`SelfBlockArray::map_resize`] for the sizing.
    #[inline]
    fn map_to(&mut self, slot: u32, k: u32) {
        if self.map.len() <= slot as usize {
            debug_assert!(false,
                "slot {} lies past the map's {} entries: the build presized it short",
                slot, self.map.len());
            self.map.resize(slot as usize + 1, u32::MAX);
        }
        self.map[slot as usize] = k;
    }

    /// Room for `n` global slots in the map.
    pub fn map_resize(&mut self, n: usize) {
        if self.map.len() < n { self.map.resize(n, u32::MAX); }
    }

    /// Take global `slot` into this slab, returning where it landed.
    pub fn push_at(&mut self, slot: u32, entity: u32, indices: &[u32; N]) -> u32 {
        let k = self.push(entity, indices);
        self.map_to(slot, k);
        k
    }

    /// Where global `slot` sits in this slab; see [`SelfBlockArray::slab_of`].
    #[inline(always)]
    pub fn slab_of(&self, split: bool, slot: usize) -> usize {
        if !split {
            return slot;
        }
        let k = self.map[slot];
        debug_assert!(k != u32::MAX,
            "slot {} is written by this store's sweep but the build gave it no place \
             in the slab", slot);
        k as usize
    }

    /// Size the value array to the entities pushed: a fresh zeroed
    /// allocation when the length changed, else the existing storage,
    /// whose stale values [`zero`](Self::zero) clears.
    pub fn finish(&mut self) {
        if self.data.len() != self.total {
            self.data = vec![T::zero(); self.total];
        }
        if self.grad.len() != self.total_g {
            self.grad = vec![<P::Acc as num::Zero>::zero(); self.total_g];
        }
    }

    /// Reset every triangle and every gradient stash.
    pub fn zero(&mut self) {
        self.data.fill(T::zero());
        self.grad.fill(<P::Acc as num::Zero>::zero());
    }

    /// The container slot of entity `k`.
    pub fn entity(&self, k: usize) -> u32 { self.entity[k] }

    /// The extent of entity `k`: its first live global index
    /// (`u32::MAX` when every slot is fixed) and its live width.
    pub fn extent(&self, k: usize) -> (u32, usize) {
        let m = &self.meta[k];
        (m.s, m.w as usize)
    }

    /// The values of entity `k`: its compact upper triangle, row-major
    /// over the live parameters, then its gradient stash.
    pub fn values(&self, k: usize) -> &[T] {
        let m = &self.meta[k];
        &self.data[m.off as usize..m.off as usize + m.len()]
    }

    /// Add one residual's contribution to the entity at global `slot`:
    /// `2 r dr` into its gradient stash and `2 dr dr^T` into its
    /// triangle, walking the block's live positions; a fixed
    /// parameter's partial is never read.
    #[inline]
    pub fn add_residual(&mut self, split: bool, slot: usize, r: T, dr: &[T; N]) {
        let k = self.slab_of(split, slot);
        self.add_scaled(k, T::two(), r, dr);
    }

    /// [`add_residual`](Self::add_residual) scaled by the loss weight `w`.
    #[inline]
    pub fn add_residual_with_loss(&mut self, split: bool, slot: usize, w: T, r: T, dr: &[T; N]) {
        let k = self.slab_of(split, slot);
        self.add_scaled(k, T::two() * w, r, dr);
    }

    /// [`add_residual`](Self::add_residual) over the `K` parameters at
    /// the positions `at` (ascending, below `N`), each mapped to its
    /// place; a fixed one adds nothing.
    #[inline(always)]
    pub fn add_residual_at<const K: usize>(
        &mut self, split: bool, slot: usize, r: T, dr: &[T; K], at: &[usize; K],
    ) {
        let k = self.slab_of(split, slot);
        self.add_scaled_at(k, T::two(), r, dr, at);
    }

    /// [`add_residual_at`](Self::add_residual_at) scaled by the loss
    /// weight `w`.
    #[inline(always)]
    pub fn add_residual_with_loss_at<const K: usize>(
        &mut self, split: bool, slot: usize, w: T, r: T, dr: &[T; K], at: &[usize; K],
    ) {
        let k = self.slab_of(split, slot);
        self.add_scaled_at(k, T::two() * w, r, dr, at);
    }

    #[inline]
    fn add_scaled(&mut self, k: usize, scale: T, r: T, dr: &[T; N]) {
        let m = self.meta[k];
        let w = m.w as usize;
        let tri = m.tri();
        let off = m.off as usize;
        let (h, g) = self.data[off..off + tri + w].split_at_mut(tri);
        let live = &m.live[..w];
        for (ia, &i) in live.iter().enumerate() {
            let di = dr[i as usize];
            stash_add::<T, P>(g, &mut self.grad, m.goff as usize, ia, scale, r, di);
            let tdi = scale * di;
            // The row's entries `(ia, ia..w)` of the triangle are one run.
            let start = tri_idx(w, ia, ia);
            let row = &mut h[start..start + w - ia];
            for (cell, &j) in row.iter_mut().zip(&live[ia..]) {
                *cell += tdi * dr[j as usize];
            }
        }
    }

    #[inline(always)]
    fn add_scaled_at<const K: usize>(&mut self, k: usize, scale: T, r: T, dr: &[T; K], at: &[usize; K]) {
        debug_assert!(at.windows(2).all(|w| w[0] < w[1]) && at.last().is_none_or(|&l| l < N),
            "positions must ascend and lie below the entity's parameter count");
        let m = self.meta[k];
        let w = m.w as usize;
        let tri = m.tri();
        let off = m.off as usize;
        let (h, g) = self.data[off..off + tri + w].split_at_mut(tri);
        for i in 0..K {
            let ci = m.pos[at[i]];
            if ci == VAR_NO_POS { continue; }
            let ci = ci as usize;
            stash_add::<T, P>(g, &mut self.grad, m.goff as usize, ci, scale, r, dr[i]);
            let tdi = scale * dr[i];
            for j in i..K {
                let cj = m.pos[at[j]];
                if cj == VAR_NO_POS { continue; }
                h[tri_idx(w, ci, cj as usize)] += tdi * dr[j];
            }
        }
    }

    /// The pairs of entity `k`'s triangle: both global indices (row at
    /// or below column) and the value, row-major.
    #[inline]
    fn pairs(&self, k: usize) -> impl Iterator<Item = (u32, u32, T)> + '_ {
        let m = &self.meta[k];
        let w = m.w as usize;
        let h = &self.data[m.off as usize..m.off as usize + m.tri()];
        (0..w).flat_map(move |ci| {
            (ci..w).map(move |cj| (m.s + ci as u32, m.s + cj as u32, h[tri_idx(w, ci, cj)]))
        })
    }

    /// Add every entity's stash into the global gradient at its live
    /// indices.
    pub fn scatter_grad<F: crate::utils::Float>(&self, grad: &mut [F]) {
        self.for_each_grad(|i, v| grad[i] += F::from(v).unwrap());
    }

    /// Visit each live gradient entry in the stash's own precision.
    #[inline]
    pub fn for_each_grad(&self, mut add: impl FnMut(usize, P::Acc)) {
        for m in &self.meta {
            let w = m.w as usize;
            for ci in 0..w {
                let v = if P::APART {
                    self.grad[m.goff as usize + ci]
                } else {
                    P::widen(self.data[m.off as usize + m.tri() + ci])
                };
                add(m.s as usize + ci, v);
            }
        }
    }

    /// Append entity `k`'s `(offset, width)` span of the flat parameter
    /// vector, or nothing when all of its params are fixed.
    pub fn collect_param_block(&self, k: usize, out: &mut std::vec::Vec<(u32, u32)>) {
        let m = &self.meta[k];
        if m.w > 0 {
            out.push((m.s, m.w as u32));
        }
    }

    /// Append one representative scalar coordinate of each entity's
    /// triangle, over every entity. Structure only, no values.
    pub fn collect_hessian_cells(&self, out: &mut std::vec::Vec<(u32, u32)>) {
        for m in &self.meta {
            if m.w > 0 {
                out.push((m.s, m.s));
            }
        }
    }

    /// Record where each entity's triangle scatters in the assembled
    /// value buffer, over every entity, as array `array` of store
    /// `store`: its tile, or one position per entry on a pattern
    /// without tiles. See
    /// [`LmProblemInternals::bind_hessian_positions`](crate::simple_lm::LmProblemInternals::bind_hessian_positions).
    pub fn bind_hessian_positions(&self, binder: &mut HessianBinder, out: &mut PositionStream, store: usize, array: usize) {
        out.reserve_tiles(self.meta.len());
        let resolve = match binder {
            HessianBinder::Tiled(bind) => {
                out.tiled = true;
                for (k, m) in self.meta.iter().enumerate() {
                    if m.w == 0 {
                        continue;
                    }
                    let (base, stride, segment) = out.resolve(*bind, m.s, m.s);
                    out.push_tile(base, stride, segment, store, array, k, m.w as usize, m.w as usize);
                }
                return;
            }
            HessianBinder::Scalar(resolve) => resolve,
        };
        for k in 0..self.meta.len() {
            for (gi, gj, _) in self.pairs(k) {
                out.push_position(resolve(gi, gj));
            }
        }
    }

    /// Write entity `k`'s triangle over its tile, which lies in `vals`
    /// from `base` with its columns `stride` apart (see [`TileSource`]).
    #[inline]
    pub fn assign_block<F: crate::utils::Float>(&self, k: usize, vals: &mut [F], base: usize, stride: usize) {
        self.tile::<true, F>(k, vals, base, stride);
    }

    /// Add entity `k`'s triangle to what its tile holds.
    #[inline]
    pub fn add_block<F: crate::utils::Float>(&self, k: usize, vals: &mut [F], base: usize, stride: usize) {
        self.tile::<false, F>(k, vals, base, stride);
    }

    /// Write entity `k`'s triangle into its tile, the cell `(r, c)` at
    /// `base + c * stride + r`. With `ASSIGN` the whole tile is written,
    /// its lower triangle as zeros; without, the triangle is added.
    #[inline]
    fn tile<const ASSIGN: bool, F: crate::utils::Float>(&self, k: usize, vals: &mut [F], base: usize, stride: usize) {
        let m = &self.meta[k];
        let w = m.w as usize;
        let h = &self.data[m.off as usize..m.off as usize + m.tri()];
        for ci in 0..w {
            for cj in ci..w {
                let val = F::from(h[tri_idx(w, ci, cj)]).unwrap();
                if ASSIGN {
                    vals[base + cj * stride + ci] = val;
                    if ci != cj {
                        vals[base + ci * stride + cj] = F::zero();
                    }
                } else {
                    vals[base + cj * stride + ci] += val;
                }
            }
        }
    }

    /// Add every entity's triangle into the dense symmetric Hessian,
    /// both sides of the diagonal.
    pub fn accumulate_hessian<F: crate::utils::Float>(&self, hessian: &mut [F]) {
        let n_total = (hessian.len() as f64).sqrt() as usize;
        for k in 0..self.meta.len() {
            for (gi, gj, v) in self.pairs(k) {
                let (gi, gj) = (gi as usize, gj as usize);
                let val = F::from(v).unwrap();
                hessian[gi * n_total + gj] += val;
                if gi != gj {
                    hessian[gj * n_total + gi] += val;
                }
            }
        }
    }

    /// Add every entity's triangle into an upper-band Hessian of
    /// half-bandwidth `kd` (LAPACK layout). Errors when an entry falls
    /// outside the band.
    pub fn accumulate_hessian_band<F: crate::utils::Float>(&self, band: &mut [F], kd: usize)
        -> Result<(), crate::simple_lm::SetupError>
    {
        let ldab = kd + 1;
        for k in 0..self.meta.len() {
            for (lo, hi, v) in self.pairs(k) {
                let (lo, hi) = (lo as usize, hi as usize);
                if hi - lo > kd {
                    return Err(crate::simple_lm::SetupError::BandOverflow { row: lo, col: hi, kd });
                }
                band[(kd + lo - hi) + hi * ldab] += F::from(v).unwrap();
            }
        }
        Ok(())
    }

    /// Push every entity's triangle into a COO Hessian as `(row, col,
    /// value)` triplets.
    pub fn accumulate_hessian_sparse<F: crate::utils::Float>(&self, coo: &mut crate::simple_lm::CooMatrix<F>) {
        for k in 0..self.meta.len() {
            for (lo, hi, v) in self.pairs(k) {
                coo.push(lo, hi, F::from(v).unwrap());
            }
        }
    }

    /// Add every entity's triangle straight into an already-patterned
    /// CSC Hessian, looking each entry up by column.
    pub fn accumulate_hessian_sparse_direct<F: crate::utils::Float>(&self, csc: &mut crate::simple_lm::CscMatrix<F>) {
        for k in 0..self.meta.len() {
            for (lo, hi, v) in self.pairs(k) {
                if let Some(pos) = csc.find_pos(lo as usize, hi as usize) {
                    csc.vals[pos] += F::from(v).unwrap();
                }
            }
        }
    }

    /// Add every entity's triangle into the assembled value buffer
    /// through the per-entry positions
    /// [`bind_hessian_positions`](Self::bind_hessian_positions) recorded
    /// against a pattern without tiles, reading them in the same order.
    pub fn accumulate_hessian_sparse_indexed<F: crate::utils::Float>(&self, vals: &mut [F], positions: &[ValueIndex], cursor: &mut usize) {
        for k in 0..self.meta.len() {
            for (_, _, v) in self.pairs(k) {
                vals[take_position(positions, cursor)] += F::from(v).unwrap();
            }
        }
    }
}


/// Expand an upper-band matrix (LAPACK layout, `ldab = kd + 1`) into a
/// full dense symmetric `n * n` matrix. For the tests of the band walks.
#[cfg(test)]
pub(crate) fn densify_band(band: &[f64], n: usize, kd: usize) -> Vec<f64> {
    let ldab = kd + 1;
    let mut full = vec![0.0; n * n];
    for j in 0..n {
        for i in j.saturating_sub(kd)..=j {
            let v = band[(kd + i - j) + j * ldab];
            full[i * n + j] = v;
            full[j * n + i] = v;
        }
    }
    full
}


// ---------------------------------------------------------------------------
// A scalar CSC pattern from block cells
// ---------------------------------------------------------------------------


/// Scalar-coordinate -> CSC-position resolver over a tile-expanded
/// pattern built by [`csc_from_cells`], memoized per run of same-cell
/// coordinates (one cell lookup per contributing block object). Owns
/// its lookup tables, so it has no lifetime ties to the matrix.
#[derive(Clone)]
pub struct ScalarCscResolver {
    col_ptr: std::vec::Vec<usize>,
    row_part: std::vec::Vec<usize>,
    blk_of: std::vec::Vec<u32>,
    /// sorted (block_col << 32 | block_row) keys of the stored cells
    keys: std::vec::Vec<u64>,
    /// per block column, where its cells start in `keys`; one more entry
    /// closes the last
    col_cells: std::vec::Vec<u32>,
    /// per stored cell: scalar-row prefix of the tiles above it within
    /// its block column (column-independent)
    prefix: std::vec::Vec<usize>,
    memo_key: u64,
    memo_prefix: usize,
    memo_row_start: usize,
}

impl ScalarCscResolver {
    /// Position of scalar (row, col) in the tile-expanded CSC. Panics
    /// if the coordinate's cell is not part of the structure.
    #[inline]
    pub fn resolve(&mut self, i: u32, j: u32) -> usize {
        let (i, j) = (i as usize, j as usize);
        let bc = self.blk_of[j] as usize;
        let key = ((bc as u64) << 32) | self.blk_of[i] as u64;
        if key != self.memo_key {
            self.memo_key = key;
            // The search is over the block column's own cells.
            // INVARIANT: the pattern holds every cell the macro emits; a miss is
            // a codegen bug, so fail loud rather than scatter into a wrong slot.
            let lo = self.col_cells[bc] as usize;
            let c = lo + self.keys[lo..self.col_cells[bc + 1] as usize].binary_search(&key)
                .expect("coordinate outside the built pattern");
            self.memo_prefix = self.prefix[c];
            self.memo_row_start = self.row_part[self.blk_of[i] as usize];
        }
        self.col_ptr[j] + self.memo_prefix + (i - self.memo_row_start)
    }

    /// Position of scalar (row, col), the column stride of its tile and
    /// the first position of its segment, the block column's storage.
    /// Every scalar column of a block column stores the same rows, so the
    /// stride is the block column's height, the tile is affine in both
    /// coordinates, the block column's columns are one range of the buffer
    /// and its tiles interleave in it.
    #[inline]
    pub fn resolve_tile(&mut self, i: u32, j: u32) -> (usize, usize, usize) {
        let pos = self.resolve(i, j);
        let j = j as usize;
        let segment = self.col_ptr[self.row_part[self.blk_of[j] as usize]];
        (pos, self.col_ptr[j + 1] - self.col_ptr[j], segment)
    }
}

/// Build a scalar CSC pattern by tile-expanding the block cells of an
/// entity partition (the two-scan construction, scalar flavor): every
/// stored cell contributes its full dense tile, so the pattern carries
/// the tiles' structural zeros (~1% on entity-block models) and needs
/// no COO pass. Returns the zero-valued matrix and the position
/// resolver for [`crate::simple_lm::LmProblemInternals::bind_hessian_positions`].
pub fn csc_from_cells<T: crate::utils::Float>(
    partition: &[usize],
    cells: &[(u32, u32)],
) -> (crate::simple_lm::CscMatrix<T>, ScalarCscResolver) {
    let nblk = partition.len() - 1;
    let n = partition[nblk];
    let mut blk_of = vec![0u32; n];
    for b in 0..nblk {
        for i in partition[b]..partition[b + 1] {
            blk_of[i] = b as u32;
        }
    }

    // cell set, sorted by (block_col, block_row), run-compressed first
    let mut keys: std::vec::Vec<u64> = std::vec::Vec::with_capacity(1024);
    let mut last = u64::MAX;
    for &(i, j) in cells {
        let key = ((blk_of[j as usize] as u64) << 32) | blk_of[i as usize] as u64;
        if key != last {
            keys.push(key);
            last = key;
        }
    }
    arael_faer::sort_keys(&mut keys, 0..64);
    keys.dedup();

    // per-cell row prefix within its block column; per-column nnz and
    // cell count
    let mut prefix = vec![0usize; keys.len()];
    let mut col_ptr = vec![0usize; n + 1];
    let mut col_cells = vec![0u32; nblk + 1];
    {
        let mut c = 0;
        while c < keys.len() {
            let bc = (keys[c] >> 32) as usize;
            let mut acc = 0usize;
            let mut e = c;
            while e < keys.len() && (keys[e] >> 32) as usize == bc {
                let br = keys[e] as u32 as usize;
                prefix[e] = acc;
                acc += partition[br + 1] - partition[br];
                e += 1;
            }
            col_cells[bc + 1] = (e - c) as u32;
            // every scalar column of this block column holds `acc` rows
            for j in partition[bc]..partition[bc + 1] {
                col_ptr[j + 1] = acc;
            }
            c = e;
        }
    }
    for j in 0..n {
        col_ptr[j + 1] += col_ptr[j];
    }
    for b in 0..nblk {
        col_cells[b + 1] += col_cells[b];
    }

    // row indices: per block column, the tiles' row spans, repeated for
    // each scalar column; diagonal positions where the diagonal tile is
    // stored (0 otherwise -- degenerate model, matching to_csc)
    let nnz = col_ptr[n];
    let mut row_idx = std::vec::Vec::with_capacity(nnz);
    let mut diag_pos = vec![0 as ValueIndex; n];
    {
        let mut c = 0;
        while c < keys.len() {
            let bc = (keys[c] >> 32) as usize;
            let mut e = c;
            while e < keys.len() && (keys[e] >> 32) as usize == bc {
                e += 1;
            }
            for j in partition[bc]..partition[bc + 1] {
                for k in c..e {
                    let br = keys[k] as u32 as usize;
                    if br == bc {
                        diag_pos[j] = value_index(col_ptr[j] + prefix[k] + (j - partition[br]));
                    }
                    for i in partition[br]..partition[br + 1] {
                        row_idx.push(i as u32);
                    }
                }
            }
            c = e;
        }
    }

    let csc = crate::simple_lm::CscMatrix {
        n,
        col_ptr: col_ptr.clone(),
        row_idx,
        vals: vec![T::zero(); nnz],
        diag_pos,
    };
    let resolver = ScalarCscResolver {
        col_ptr,
        row_part: partition.to_vec(),
        blk_of,
        keys,
        col_cells,
        prefix,
        memo_key: u64::MAX,
        memo_prefix: 0,
        memo_row_start: 0,
    };
    (csc, resolver)
}

/// Turn entity spans (from [`crate::simple_lm::LmProblemInternals::param_block_spans`]) into a
/// full block partition of `0..n`: ascending scalar offsets with one
/// entry per block boundary, first 0, last `n`. Parameters not covered
/// by any entity span (e.g. `skip_self_block` models) become one block
/// per gap. Span ORDER is free: the generated walk emits each span at
/// its block FIELD's declaration position while offsets follow the
/// params' serialize positions (a root's `hb` declared after its
/// collections arrives last with offset 0), so the spans are sorted
/// here. Panics if spans overlap.
pub fn block_partition_from_spans(spans: &[(u32, u32)], n: usize) -> std::vec::Vec<usize> {
    let mut spans = spans.to_vec();
    spans.sort_unstable();
    let mut part = std::vec::Vec::with_capacity(spans.len() + 2);
    part.push(0usize);
    let mut end = 0usize;
    for &(off, width) in &spans {
        let off = off as usize;
        assert!(off >= end, "param block spans overlap");
        if off > end {
            // gap: params owned by no SelfBlock form their own block
            part.push(off);
        }
        end = off + width as usize;
        part.push(end);
    }
    assert!(end <= n);
    if end < n {
        part.push(n);
    }
    part
}

// ---------------------------------------------------------------------------
// The sums of the block a sweep is on
// ---------------------------------------------------------------------------

/// The sums of one self block, on the stack of the sweep that writes it.
///
/// All rows of an inner loop write to the block of the entity around the
/// loop, or of an entity it refers to: a camera's observations to the
/// camera's block. They add here, in `S`, and [`flush`](Self::flush) adds
/// the sums into the stored block.
///
/// Thousands of rows added one by one in f32 are off by enough to make the
/// Hessian indefinite. A sum in the root's own f32 is therefore flushed
/// every `ROWS` rows, so no sum is long; one in f64 or in the root's wide
/// scalar only when the block changes (`ROWS` 0).
///
/// ```ignore
/// let mut sum = store.cameras.sum::<f64, 0>();
/// for obs in observations {
///     sum.at(&mut store.cameras, split, slot).add_residual(r, &dr);
/// }
/// sum.flush(&mut store.cameras, split);
/// ```
pub struct SelfSum<const N: usize, T: crate::utils::Float, S, P: GradPolicy<T>, const ROWS: usize> {
    /// The global slot of the block summed; [`NO_BLOCK`] before the first.
    slot: usize,
    /// The rows summed, counted where `ROWS` limits them.
    rows: usize,
    side: SumSide,
    /// Entry `(i, j)` of the triangle, `i <= j`.
    hessian: [[S; N]; N],
    /// The gradient, under a policy that keeps it in the root's scalar.
    grad: [S; N],
    /// The gradient under a policy with a stash of its own: summed as the
    /// policy says, with the Kahan remainders in `carry`.
    apart: [P::Acc; N],
    carry: [P::Acc; N],
}

/// The sums of one cross block, as [`SelfSum`] is of a self block.
pub struct CrossSum<const NA: usize, const NB: usize, S, const ROWS: usize> {
    slot: usize,
    rows: usize,
    a: SumSide,
    b: SumSide,
    hessian: [[S; NB]; NA],
}

// Below an 8 by 8 tile the straight-line writes and bulk clear cost
// less than walking position masks. A full row needs no index remap.
const SMALL_SUM: usize = 8 * 8;

// For a masked row each selected position also needs a rank in the
// partial list. Only pay for that when very few products survive.
const MASKED_SAVING: usize = 32;

/// One bit per parameter position. An axis wider than a word keeps the
/// dense kernel. All self sums admitted by the macro fit in one word.
struct SumSide {
    /// Positions worth filtering to, or all ones for the dense kernel.
    live: u64,
    /// Union of the positions written by any row in this sweep.
    used: u64,
}

impl SumSide {
    fn full<const N: usize>() -> u64 {
        if N >= 64 { u64::MAX } else { (1u64 << N) - 1 }
    }

    fn new<const N: usize>() -> Self { Self { live: u64::MAX, used: Self::full::<N>() } }

    #[inline]
    fn set<const N: usize>(&mut self, live: &[u8]) {
        // Keep the vectorizable loop when most positions are live.
        self.live = if live.len() * 2 > N {
            u64::MAX
        } else {
            live.iter().fold(0, |m, &i| m | (1 << i))
        };
    }

    #[inline(always)]
    fn mask<const N: usize, const K: usize>(at: &[usize; K]) -> u64 {
        if K == 0 { return 0; }
        if N > 64 || K == N { return Self::full::<N>(); }
        at.iter().fold(0, |m, &i| m | (1 << i))
    }

    /// Index in a row's sorted partials, given the original position.
    #[inline(always)]
    fn partial<const N: usize, const K: usize>(mask: u64, i: usize) -> usize {
        if K == N { i } else { (mask & ((1u64 << i) - 1)).count_ones() as usize }
    }
}

#[inline(always)]
fn positions(mut mask: u64, mut visit: impl FnMut(usize)) {
    while mask != 0 {
        let i = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        visit(i);
    }
}

/// No slot.
const NO_BLOCK: usize = usize::MAX;

/// An array of self blocks a [`SelfSum`] is added to.
pub trait SelfBlocks<const N: usize, T: crate::utils::Float, P: GradPolicy<T>> {
    /// Live positions for a variable block.
    fn sum_live(&self, _split: bool, _slot: usize) -> Option<&[u8]> { None }

    /// Add `sum` into its block.
    fn add_sum<S: crate::utils::Wide<T>, const ROWS: usize>(&mut self, split: bool, sum: &SelfSum<N, T, S, P, ROWS>);
}

/// An array of cross blocks a [`CrossSum`] is added to.
pub trait CrossBlocks<const NA: usize, const NB: usize, T: crate::utils::Float> {
    /// Live positions on each side of a variable block.
    fn sum_live(&self, _split: bool, _slot: usize) -> Option<(&[u8], &[u8])> { None }

    /// Add `sum` into its block.
    fn add_sum<S: crate::utils::Wide<T>, const ROWS: usize>(&mut self, split: bool, sum: &CrossSum<NA, NB, S, ROWS>);
}

/// `0, 1, .., N - 1`: the positions of a write over every parameter.
#[inline(always)]
fn every<const N: usize>() -> [usize; N] {
    std::array::from_fn(|i| i)
}

impl<const N: usize, T, S, P, const ROWS: usize> SelfSum<N, T, S, P, ROWS>
where T: crate::utils::Float, S: crate::utils::Wide<T>, P: GradPolicy<T> {
    fn new() -> Self {
        SelfSum {
            slot: NO_BLOCK,
            rows: 0,
            side: SumSide::new::<N>(),
            hessian: [[S::zero(); N]; N],
            grad: [S::zero(); N],
            apart: [<P::Acc as num::Zero>::zero(); N],
            carry: [<P::Acc as num::Zero>::zero(); N],
        }
    }

    /// The sums of the block at the marker's global `slot`, for one more
    /// row, after flushing those of another block or of `ROWS` rows.
    #[inline(always)]
    pub fn at(&mut self, blocks: &mut impl SelfBlocks<N, T, P>, split: bool, slot: usize) -> &mut Self {
        if slot != self.slot || (ROWS != 0 && self.rows == ROWS) {
            self.switch(blocks, split, slot);
        }
        if ROWS != 0 {
            self.rows += 1;
        }
        self
    }

    /// The positions any row of the sweep can touch, set before the first write.
    pub fn positions(&mut self, mask: u64) {
        debug_assert_eq!(mask & !SumSide::full::<N>(), 0);
        self.side.used = mask;
    }

    /// Add the sums into their block and end the run.
    #[inline]
    pub fn flush(&mut self, blocks: &mut impl SelfBlocks<N, T, P>, split: bool) {
        self.switch(blocks, split, NO_BLOCK);
    }

    #[inline(never)]
    fn switch(&mut self, blocks: &mut impl SelfBlocks<N, T, P>, split: bool, slot: usize) {
        if self.slot != NO_BLOCK {
            blocks.add_sum(split, self);
        }
        if slot != NO_BLOCK {
            // A single possible entry cannot shrink further. The store
            // already discards it if that parameter is fixed.
            let single = self.side.used.is_power_of_two();
            if slot != self.slot && N <= 64 && N * N >= SMALL_SUM && !single
                && let Some(live) = blocks.sum_live(split, slot)
            {
                self.side.set::<N>(live);
            }
            // Clear for the incoming slot, including positions that were
            // fixed in the previous one. There is no final reset.
            let used = self.side.used & self.side.live;
            // From half the positions on, clearing it all at once is faster.
            if N <= 64 && N * N > SMALL_SUM && (single || (used.count_ones() as usize) < N / 2) {
                positions(used, |i| {
                    self.grad[i] = S::zero();
                    if P::APART { self.apart[i] = <P::Acc as num::Zero>::zero(); }
                    if P::KAHAN { self.carry[i] = <P::Acc as num::Zero>::zero(); }
                    positions(used & (u64::MAX << i), |j| self.hessian[i][j] = S::zero());
                });
            } else {
                self.hessian.fill([S::zero(); N]);
                self.grad.fill(S::zero());
                if P::APART { self.apart.fill(<P::Acc as num::Zero>::zero()); }
                if P::KAHAN { self.carry.fill(<P::Acc as num::Zero>::zero()); }
            }
        }
        self.slot = slot;
        self.rows = 0;
    }

    /// Add one residual: `2 r dr` to the gradient, `2 dr dr^T` to the
    /// triangle.
    #[inline(always)]
    pub fn add_residual(&mut self, r: T, dr: &[T; N]) {
        self.add(T::two(), r, dr, &every());
    }

    /// [`add_residual`](Self::add_residual) scaled by the loss weight `w`.
    #[inline(always)]
    pub fn add_residual_with_loss(&mut self, w: T, r: T, dr: &[T; N]) {
        self.add(T::two() * w, r, dr, &every());
    }

    /// [`add_residual`](Self::add_residual) over the `K` parameters at the
    /// positions `at` (ascending, below `N`).
    #[inline(always)]
    pub fn add_residual_at<const K: usize>(&mut self, r: T, dr: &[T; K], at: &[usize; K]) {
        self.add(T::two(), r, dr, at);
    }

    /// [`add_residual_at`](Self::add_residual_at) scaled by the loss
    /// weight `w`.
    #[inline(always)]
    pub fn add_residual_with_loss_at<const K: usize>(&mut self, w: T, r: T, dr: &[T; K], at: &[usize; K]) {
        self.add(T::two() * w, r, dr, at);
    }

    #[inline(always)]
    fn add<const K: usize>(&mut self, scale: T, r: T, dr: &[T; K], at: &[usize; K]) {
        debug_assert!(at.windows(2).all(|w| w[0] < w[1]) && at.last().is_none_or(|&l| l < N),
            "positions must ascend and lie below the entity's parameter count");
        if N <= 64 && K * K >= SMALL_SUM && self.side.live != u64::MAX {
            let mask = SumSide::mask::<N, K>(at);
            let live = self.side.live & mask;
            if live == 0 { return; }
            if live != mask && (K == N || (live.count_ones() as usize).pow(2) * MASKED_SAVING <= K * K) {
                self.filtered(scale, r, dr, mask, live);
                return;
            }
        }
        if P::APART {
            for i in 0..K {
                let x = gradient_term::<T, P>(scale, r, dr[i]);
                if P::KAHAN {
                    crate::utils::kahan_add(&mut self.apart[at[i]], &mut self.carry[at[i]], x);
                } else {
                    self.apart[at[i]] += x;
                }
            }
        }
        let (scale, r) = (S::widen(scale), S::widen(r));
        let d: [S; K] = std::array::from_fn(|i| S::widen(dr[i]));
        let sr = scale * r;
        for i in 0..K {
            if !P::APART {
                self.grad[at[i]] += sr * d[i];
            }
            let sd = scale * d[i];
            if K == N {
                for (cell, &dj) in self.hessian[i][i..].iter_mut().zip(&d[i..]) {
                    *cell += sd * dj;
                }
            } else {
                let row = &mut self.hessian[at[i]];
                for j in i..K {
                    row[at[j]] += sd * d[j];
                }
            }
        }
    }

    #[inline(never)]
    fn filtered<const K: usize>(&mut self, scale: T, r: T, dr: &[T; K], mask: u64, live: u64) {
        let get = |i| dr[SumSide::partial::<N, K>(mask, i)];
        let sr = S::widen(scale) * S::widen(r);
        positions(live, |i| {
            let d = get(i);
            if P::APART {
                let x = gradient_term::<T, P>(scale, r, d);
                if P::KAHAN {
                    crate::utils::kahan_add(&mut self.apart[i], &mut self.carry[i], x);
                } else {
                    self.apart[i] += x;
                }
            } else {
                self.grad[i] += sr * S::widen(d);
            }
            let sd = S::widen(scale) * S::widen(d);
            positions(live & (u64::MAX << i), |j| self.hessian[i][j] += sd * S::widen(get(j)));
        });
    }

    /// Add entry `i` of the gradient into entry `ci` of a block's stash:
    /// `data` in the root's scalar, or `stash`, `w` sums and their
    /// remainders, under a policy with one of its own.
    #[inline(always)]
    fn add_grad(&self, i: usize, data: &mut [T], stash: &mut [P::Acc], w: usize, ci: usize) {
        if !P::APART {
            data[ci] += self.grad[i].narrow();
        } else if P::KAHAN {
            let (sum, comp) = stash.split_at_mut(w);
            crate::utils::kahan_add(&mut sum[ci], &mut comp[ci], self.apart[i]);
            crate::utils::kahan_add(&mut sum[ci], &mut comp[ci], -self.carry[i]);
        } else {
            stash[ci] += self.apart[i];
        }
    }
}

impl<const NA: usize, const NB: usize, S: num::Zero + Copy, const ROWS: usize> CrossSum<NA, NB, S, ROWS> {
    fn new() -> Self {
        CrossSum {
            slot: NO_BLOCK, rows: 0,
            a: SumSide::new::<NA>(), b: SumSide::new::<NB>(),
            hessian: [[S::zero(); NB]; NA],
        }
    }

    /// The sums of the block at the marker's global `slot`, for one more
    /// row, after flushing those of another block or of `ROWS` rows.
    #[inline(always)]
    pub fn at<T: crate::utils::Float>(&mut self, blocks: &mut impl CrossBlocks<NA, NB, T>, split: bool, slot: usize) -> &mut Self
    where S: crate::utils::Wide<T> {
        if slot != self.slot || (ROWS != 0 && self.rows == ROWS) {
            self.switch(blocks, split, slot);
        }
        if ROWS != 0 {
            self.rows += 1;
        }
        self
    }

    /// Per-side positions any row of the sweep can touch.
    pub fn positions(&mut self, a: u64, b: u64) {
        debug_assert_eq!(a & !SumSide::full::<NA>(), 0);
        debug_assert_eq!(b & !SumSide::full::<NB>(), 0);
        self.a.used = a;
        self.b.used = b;
    }

    /// Add the sums into their block and end the run.
    #[inline]
    pub fn flush<T: crate::utils::Float>(&mut self, blocks: &mut impl CrossBlocks<NA, NB, T>, split: bool)
    where S: crate::utils::Wide<T> {
        self.switch(blocks, split, NO_BLOCK);
    }

    #[inline(never)]
    fn switch<T: crate::utils::Float>(&mut self, blocks: &mut impl CrossBlocks<NA, NB, T>, split: bool, slot: usize)
    where S: crate::utils::Wide<T> {
        if self.slot != NO_BLOCK {
            blocks.add_sum(split, self);
        }
        if slot != NO_BLOCK {
            let single = self.a.used.is_power_of_two() && self.b.used.is_power_of_two();
            if slot != self.slot && NA <= 64 && NB <= 64 && NA * NB >= SMALL_SUM && !single
                && let Some((a, b)) = blocks.sum_live(split, slot)
            {
                self.a.set::<NA>(a);
                self.b.set::<NB>(b);
            }
            let a = self.a.used & self.a.live;
            let b = self.b.used & self.b.live;
            if NA <= 64 && NB <= 64 && NA * NB > SMALL_SUM
                && (single || a.count_ones() as usize * (b.count_ones() as usize) < NA * NB / 4)
            {
                positions(a, |i| positions(b, |j| self.hessian[i][j] = S::zero()));
            } else {
                self.hessian.fill([S::zero(); NB]);
            }
        }
        self.slot = slot;
        self.rows = 0;
    }

    /// Add one residual's cross pairs `2 dr_a dr_b^T`.
    #[inline(always)]
    pub fn add_residual_cross<T: crate::utils::Float>(&mut self, dr_a: &[T; NA], dr_b: &[T; NB])
    where S: crate::utils::Wide<T> {
        self.add(T::two(), dr_a, &every(), dr_b, &every());
    }

    /// [`add_residual_cross`](Self::add_residual_cross) scaled by the loss
    /// weight `w`.
    #[inline(always)]
    pub fn add_residual_cross_with_loss<T: crate::utils::Float>(&mut self, w: T, dr_a: &[T; NA], dr_b: &[T; NB])
    where S: crate::utils::Wide<T> {
        self.add(T::two() * w, dr_a, &every(), dr_b, &every());
    }

    /// [`add_residual_cross`](Self::add_residual_cross) over the A side's
    /// parameters at the positions `at_a` and the B side's at `at_b`
    /// (ascending).
    #[inline(always)]
    pub fn add_residual_cross_at<T: crate::utils::Float, const KA: usize, const KB: usize>(
        &mut self, dr_a: &[T; KA], at_a: &[usize; KA], dr_b: &[T; KB], at_b: &[usize; KB],
    ) where S: crate::utils::Wide<T> {
        self.add(T::two(), dr_a, at_a, dr_b, at_b);
    }

    /// [`add_residual_cross_at`](Self::add_residual_cross_at) scaled by the
    /// loss weight `w`.
    #[inline(always)]
    pub fn add_residual_cross_with_loss_at<T: crate::utils::Float, const KA: usize, const KB: usize>(
        &mut self, w: T, dr_a: &[T; KA], at_a: &[usize; KA], dr_b: &[T; KB], at_b: &[usize; KB],
    ) where S: crate::utils::Wide<T> {
        self.add(T::two() * w, dr_a, at_a, dr_b, at_b);
    }

    #[inline(always)]
    fn add<T: crate::utils::Float, const KA: usize, const KB: usize>(
        &mut self, scale: T, dr_a: &[T; KA], at_a: &[usize; KA], dr_b: &[T; KB], at_b: &[usize; KB],
    ) where S: crate::utils::Wide<T> {
        debug_assert!(at_a.windows(2).all(|w| w[0] < w[1]) && at_a.last().is_none_or(|&l| l < NA));
        debug_assert!(at_b.windows(2).all(|w| w[0] < w[1]) && at_b.last().is_none_or(|&l| l < NB));
        let scale = S::widen(scale);
        if NA <= 64 && NB <= 64 && KA * KB >= SMALL_SUM && (self.a.live & self.b.live) != u64::MAX {
            let ma = SumSide::mask::<NA, KA>(at_a);
            let mb = SumSide::mask::<NB, KB>(at_b);
            let (a, b) = (self.a.live & ma, self.b.live & mb);
            if a == 0 || b == 0 { return; }
            if (a != ma || b != mb) && ((KA == NA && KB == NB)
                || a.count_ones() as usize * b.count_ones() as usize * MASKED_SAVING <= KA * KB)
            {
                self.filtered(scale, dr_a, dr_b, ma, mb, a, b);
                return;
            }
        }
        let b: [S; KB] = std::array::from_fn(|j| S::widen(dr_b[j]));
        for i in 0..KA {
            let sa = scale * S::widen(dr_a[i]);
            let row = &mut self.hessian[if KA == NA { i } else { at_a[i] }];
            if KB == NB {
                for (cell, &bj) in row.iter_mut().zip(&b) { *cell += sa * bj; }
            } else {
                for j in 0..KB { row[at_b[j]] += sa * b[j]; }
            }
        }
    }

    #[inline(never)]
    fn filtered<T: crate::utils::Float, const KA: usize, const KB: usize>(
        &mut self, scale: S, da: &[T; KA], db: &[T; KB], ma: u64, mb: u64, a: u64, b: u64,
    ) where S: crate::utils::Wide<T> {
        positions(a, |i| {
            let p = SumSide::partial::<NA, KA>(ma, i);
            let sd = scale * S::widen(da[p]);
            positions(b, |j| {
                let q = SumSide::partial::<NB, KB>(mb, j);
                self.hessian[i][j] += sd * S::widen(db[q]);
            });
        });
    }
}

impl<const N: usize, const M: usize, T: crate::utils::Float, P: GradPolicy<T>> SelfBlockArray<N, M, T, P> {
    /// An empty sum for this array's blocks, in `S`, of at most `ROWS` rows
    /// where that is not 0.
    pub fn sum<S: crate::utils::Wide<T>, const ROWS: usize>(&self) -> SelfSum<N, T, S, P, ROWS> { SelfSum::new() }
}

impl<const N: usize, const M: usize, T: crate::utils::Float, P: GradPolicy<T>> SelfBlocks<N, T, P> for SelfBlockArray<N, M, T, P> {
    fn add_sum<S: crate::utils::Wide<T>, const ROWS: usize>(&mut self, split: bool, sum: &SelfSum<N, T, S, P, ROWS>) {
        let k = self.slab_of(split, sum.slot);
        let (h, g) = self.data[k * Self::STRIDE..(k + 1) * Self::STRIDE].split_at_mut(M);
        let stash = if P::APART { &mut self.grad[k * Self::GSTRIDE..(k + 1) * Self::GSTRIDE] } else { &mut [][..] };
        for i in 0..N {
            sum.add_grad(i, g, stash, N, i);
            for j in i..N {
                h[tri_idx(N, i, j)] += sum.hessian[i][j].narrow();
            }
        }
    }
}

impl<const N: usize, T: crate::utils::Float, P: GradPolicy<T>> VarSelfBlockArray<N, T, P> {
    /// An empty sum for this array's blocks, in `S`, of at most `ROWS` rows
    /// where that is not 0.
    pub fn sum<S: crate::utils::Wide<T>, const ROWS: usize>(&self) -> SelfSum<N, T, S, P, ROWS> { SelfSum::new() }
}

impl<const N: usize, T: crate::utils::Float, P: GradPolicy<T>> SelfBlocks<N, T, P> for VarSelfBlockArray<N, T, P> {
    fn sum_live(&self, split: bool, slot: usize) -> Option<&[u8]> {
        let m = &self.meta[self.slab_of(split, slot)];
        Some(&m.live[..m.w as usize])
    }

    fn add_sum<S: crate::utils::Wide<T>, const ROWS: usize>(&mut self, split: bool, sum: &SelfSum<N, T, S, P, ROWS>) {
        let m = self.meta[self.slab_of(split, sum.slot)];
        let (w, off, goff) = (m.w as usize, m.off as usize, m.goff as usize);
        let (h, g) = self.data[off..off + m.len()].split_at_mut(m.tri());
        let stash = if P::APART { &mut self.grad[goff..goff + if P::KAHAN { 2 * w } else { w }] } else { &mut [][..] };
        // A sparse row may touch only a few of the live positions.
        // Use the store's map when walking that subset is cheaper.
        if N <= 64 && N * N > SMALL_SUM && w > 2 && (sum.side.used.count_ones() as usize) * 2 < w {
            positions(sum.side.used, |i| {
                let ci = m.pos[i];
                if ci == VAR_NO_POS { return; }
                sum.add_grad(i, g, stash, w, ci as usize);
                positions(sum.side.used & (u64::MAX << i), |j| {
                    let cj = m.pos[j];
                    if cj != VAR_NO_POS {
                        h[tri_idx(w, ci as usize, cj as usize)] += sum.hessian[i][j].narrow();
                    }
                });
            });
            return;
        }
        let live = &m.live[..w];
        for (ci, &i) in live.iter().enumerate() {
            sum.add_grad(i as usize, g, stash, w, ci);
            for (cj, &j) in live.iter().enumerate().skip(ci) {
                h[tri_idx(w, ci, cj)] += sum.hessian[i as usize][j as usize].narrow();
            }
        }
    }
}

impl<const NA: usize, const NB: usize, const P: usize, T: crate::utils::Float> CrossBlockArray<NA, NB, P, T> {
    /// An empty sum for this array's blocks, in `S`, of at most `ROWS` rows
    /// where that is not 0.
    pub fn sum<S: crate::utils::Wide<T>, const ROWS: usize>(&self) -> CrossSum<NA, NB, S, ROWS> { CrossSum::new() }
}

impl<const NA: usize, const NB: usize, const P: usize, T: crate::utils::Float> CrossBlocks<NA, NB, T> for CrossBlockArray<NA, NB, P, T> {
    fn add_sum<S: crate::utils::Wide<T>, const ROWS: usize>(&mut self, split: bool, sum: &CrossSum<NA, NB, S, ROWS>) {
        let block = self.block_mut(split, sum.slot);
        for (cells, row) in block.values.chunks_exact_mut(NB).zip(&sum.hessian) {
            for (cell, v) in cells.iter_mut().zip(row) {
                *cell += v.narrow();
            }
        }
    }
}

impl<const NA: usize, const NB: usize, T: crate::utils::Float> VarCrossBlockArray<NA, NB, T> {
    /// An empty sum for this array's blocks, in `S`, of at most `ROWS` rows
    /// where that is not 0.
    pub fn sum<S: crate::utils::Wide<T>, const ROWS: usize>(&self) -> CrossSum<NA, NB, S, ROWS> { CrossSum::new() }
}

impl<const NA: usize, const NB: usize, T: crate::utils::Float> CrossBlocks<NA, NB, T> for VarCrossBlockArray<NA, NB, T> {
    fn sum_live(&self, split: bool, slot: usize) -> Option<(&[u8], &[u8])> {
        let m = &self.meta[if split { slot - self.base as usize } else { slot }];
        Some((&m.live_a[..m.wa as usize], &m.live_b[..m.wb as usize]))
    }

    fn add_sum<S: crate::utils::Wide<T>, const ROWS: usize>(&mut self, split: bool, sum: &CrossSum<NA, NB, S, ROWS>) {
        let block = self.block_mut(split, sum.slot);
        let wb = block.live_b.len();
        if NA <= 64 && NB <= 64 && NA * NB > SMALL_SUM && block.values.len() > 4
            && (sum.a.used.count_ones() * sum.b.used.count_ones()) as usize * 4 < block.values.len()
        {
            positions(sum.a.used, |i| {
                let row = block.rows[i];
                if row == VAR_NO_ROW { return; }
                positions(sum.b.used, |j| {
                    let col = block.cols[j];
                    if col != VAR_NO_COL {
                        block.values[row as usize + col as usize] += sum.hessian[i][j].narrow();
                    }
                });
            });
            return;
        }
        for (ca, &i) in block.live_a.iter().enumerate() {
            for (cb, &j) in block.live_b.iter().enumerate() {
                block.values[ca * wb + cb] += sum.hessian[i as usize][j as usize].narrow();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // The keep bits: a mark is read back at its slot and array alone, also
    // across a word's edge; the hash is 0 without an array and tells apart
    // one block switched for another at the same count.
    #[test]
    fn keep_bits_mark_their_slot_and_hash_their_marks() {
        let mut keep = Keep::new(&[130, 5]);
        for slot in [0, 63, 64, 129] {
            keep.mark(0, slot);
        }
        keep.mark(1, 4);
        for slot in 0..130 {
            assert_eq!(keep.kept(0, slot), [0, 63, 64, 129].contains(&slot), "array 0, slot {slot}");
        }
        for slot in 0..5 {
            assert_eq!(keep.kept(1, slot), slot == 4, "array 1, slot {slot}");
        }
        assert_eq!(Keep::new(&[]).hash(), 0);
        assert_ne!(Keep::new(&[130, 5]).hash(), 0, "arrays without a mark are not no array");
        let marked = |slots: &[u32]| {
            let mut k = Keep::new(&[130, 5]);
            for &s in slots {
                k.mark(0, s);
            }
            k.hash()
        };
        assert_eq!(marked(&[3, 70]), marked(&[70, 3]));
        assert_ne!(marked(&[3, 70]), marked(&[4, 70]), "one block switched for another");
        assert_ne!(marked(&[3, 70]), marked(&[3]));
    }

    // The property every later stage rests on: a set of contiguous slot
    // ranges covering the container yields the full walk, in order, once
    // each -- holes and container kind notwithstanding.
    fn ranges_partition_the_walk<C: Leaves>(c: &C, whole: &[i32])
    where C::Item: PartialEq<i32> + std::fmt::Debug + Copy + Into<i32> {
        let n = c.count() as u32;
        let got: std::vec::Vec<i32> = c.range_iter(0, n).map(|x| (*x).into()).collect();
        assert_eq!(got, whole, "0..count is the whole walk");
        for cuts in [vec![], vec![n / 2], vec![n / 3, 2 * n / 3], (0..=n).collect()] {
            let mut bounds = vec![0u32];
            bounds.extend(cuts);
            bounds.push(n);
            let mut seen: std::vec::Vec<i32> = std::vec::Vec::new();
            for w in bounds.windows(2) {
                seen.extend(c.range_iter(w[0], w[1]).map(|x| (*x).into()));
            }
            assert_eq!(seen, whole, "segments {:?} must rebuild the walk", bounds);
        }
    }

    #[test]
    fn an_unbuilt_cut_is_the_whole_model() {
        let c = Cut::new();
        assert!(c.is_empty());
        // Every store reads the empty table, which every walk takes as all
        // of its container.
        assert!(c.store(0).is_empty());
        assert_eq!(walk_range(c.store(0), 0), (0, u32::MAX));
    }

    #[test]
    fn a_cut_hands_each_store_its_own_row() {
        let mut c = Cut::new();
        c.reset(3, 2);
        assert!(!c.is_empty());
        assert_eq!((c.stores(), c.walks()), (3, 2));
        // Two walks of 100 slots, cut three ways.
        for (s, (lo, hi)) in [(0usize, (0u32, 34u32)), (1, (34, 67)), (2, (67, 100))] {
            c.set(s, 0, lo, hi);
            c.set(s, 1, lo, hi);
        }
        assert_eq!(c.store(0), &[(0, 34), (0, 34)]);
        assert_eq!(c.store(2), &[(67, 100), (67, 100)]);
        assert_eq!(walk_range(c.store(1), 1), (34, 67));
        // The rows together cover each walk once, which is what keeps a
        // contribution from being counted twice or dropped.
        let mut covered: std::vec::Vec<(u32, u32)> =
            (0..3).map(|s| walk_range(c.store(s), 0)).collect();
        covered.sort();
        assert_eq!(covered, vec![(0, 34), (34, 67), (67, 100)]);
    }

    #[derive(Clone, Default, Debug, PartialEq)]
    struct TestStore { tag: u32 }
    impl BlockStore for TestStore {
        fn footprint(&self) -> StoreFootprint { StoreFootprint::default() }
    }

    #[test]
    fn the_store_list_keeps_its_stores_and_uses_the_front() {
        let mut ctx = Context::new();
        for (i, s) in ctx.stores_mut::<TestStore>(4).0.iter_mut().enumerate() {
            s.tag = i as u32 + 1;
        }
        assert_eq!(ctx.blocks_list::<TestStore>().unwrap().len(), 4);

        // A solve wanting fewer stores uses the front of the list.
        assert_eq!(ctx.stores_mut::<TestStore>(1).0.len(), 1);
        assert_eq!(ctx.blocks_list::<TestStore>().unwrap().len(), 1);
        assert_eq!(ctx.blocks_list::<TestStore>().unwrap()[0].tag, 1);

        // The spares were kept, not dropped and rebuilt: growing back finds
        // the same stores, which is what keeps their allocations.
        let back: std::vec::Vec<u32> =
            ctx.stores_mut::<TestStore>(4).0.iter().map(|s| s.tag).collect();
        assert_eq!(back, vec![1, 2, 3, 4]);
    }

    #[test]
    fn the_sweep_parts_keep_the_count_the_solve_began_with() {
        let mut ctx = Context::new();
        ctx.stores_mut::<TestStore>(3).0[2].tag = 7;
        // A sweep reads the active list; it must not narrow it.
        let (stores, cut, _timing) = ctx.sweep_parts_mut::<TestStore>();
        assert_eq!(stores.len(), 3);
        assert_eq!(stores[2].tag, 7);
        assert!(cut.is_empty(), "no cut was built");
        assert_eq!(ctx.blocks_list::<TestStore>().unwrap().len(), 3);
        // On a context that holds nothing, the parts are one empty store.
        let mut fresh = Context::new();
        assert_eq!(fresh.sweep_parts_mut::<TestStore>().0.len(), 1);
    }

    #[test]
    fn another_roots_store_starts_over() {
        #[derive(Clone, Default)]
        struct OtherStore;
        impl BlockStore for OtherStore {
            fn footprint(&self) -> StoreFootprint { StoreFootprint::default() }
        }

        let mut ctx = Context::new();
        ctx.stores_mut::<TestStore>(2).0[1].tag = 5;
        assert!(ctx.blocks_list::<OtherStore>().is_none(), "a different root holds none");
        assert_eq!(ctx.stores_mut::<OtherStore>(2).0.len(), 2);
        // Taking it for one root drops the other's, as a context serves one.
        assert!(ctx.blocks_list::<TestStore>().is_none());
    }

    #[test]
    fn range_iter_partitions_every_container() {
        let v: std::vec::Vec<i32> = vec![1, 2, 3, 4, 5];
        ranges_partition_the_walk(&v, &[1, 2, 3, 4, 5]);

        let rv = crate::refs::Vec::from_vec(vec![1, 2, 3, 4, 5]);
        ranges_partition_the_walk(&rv, &[1, 2, 3, 4, 5]);

        let mut dq: crate::refs::Deque<i32> = crate::refs::Deque::new();
        for x in [2, 3, 4, 5] { dq.push_back(x); }
        dq.push_front(1);
        ranges_partition_the_walk(&dq, &[1, 2, 3, 4, 5]);

        // An arena with holes: the slot count spans them, the walk does not.
        let mut ar: crate::refs::Arena<i32> = crate::refs::Arena::with_block_size(2);
        let r: std::vec::Vec<_> = (1..=7).map(|x| ar.push(x)).collect();
        ar.remove(r[1]);
        ar.remove(r[5]);
        ranges_partition_the_walk(&ar, &[1, 3, 4, 5, 7]);

        let some: Option<i32> = Some(9);
        ranges_partition_the_walk(&some, &[9]);
        let none: Option<i32> = None;
        ranges_partition_the_walk(&none, &[]);
    }

    #[test]
    fn cut_covers_the_leaves_in_order() {
        for &(n, p) in &[(0usize, 1usize), (1, 4), (3, 4), (4, 4), (10, 3), (204_472, 4)] {
            assert_eq!(cut(n, p, 0), 0);
            assert_eq!(cut(n, p, p), n);
            let lens: std::vec::Vec<usize> = (0..p).map(|t| cut(n, p, t + 1) - cut(n, p, t)).collect();
            let (lo, hi) = (lens.iter().min().unwrap(), lens.iter().max().unwrap());
            assert!(hi - lo <= 1, "n {} p {}: {:?}", n, p, lens);
        }
    }

    #[test]
    fn a_clock_off_reads_nothing() {
        let off = Clock { on: false };
        assert!(off.start().is_none());
        assert_eq!(off.stop(None), Duration::ZERO);
        let on = Clock { on: true };
        let t = on.start();
        assert!(t.is_some());
        let _ = on.stop(t);
        let mut ctx = Context::new();
        assert!(!ctx.timing());
        ctx.set_timing(true);
        assert!(ctx.clone().timing());
    }

    // A slab holding only some entities reaches them through the map, and
    // must accumulate exactly what the whole slab does for those it holds.
    #[test]
    fn a_mapped_slab_matches_the_whole_one() {
        // Whole: four entities, the marker's slot addressing the data.
        let mut whole: SelfBlockArray<3, 6, f64> = SelfBlockArray::new();
        for e in 0..4u32 { whole.push(e, &[3 * e, 3 * e + 1, 3 * e + 2]); }
        whole.finish();

        // Partial: entities 1 and 3 only, in the order first met.
        let mut part: SelfBlockArray<3, 6, f64> = SelfBlockArray::new();
        part.map_resize(4);
        part.push_at(3, 3, &[9, 10, 11]);
        part.push_at(1, 1, &[3, 4, 5]);
        part.finish();
        assert_eq!(part.slab_of(true, 3), 0);
        assert_eq!(part.slab_of(true, 1), 1);

        let rows = [(1usize, 0.5, [1.0, -0.25, 0.75]), (3, -0.4, [0.2, 1.5, -0.6]),
                    (1, 0.9, [-1.0, 0.3, 0.1])];
        for (slot, r, dr) in rows {
            whole.add_residual(false, slot, r, &dr);
            part.add_residual(true, slot, r, &dr);
        }
        for (slot, r, dr) in rows {
            whole.add_residual_with_loss(false, slot, 0.25, r, &dr);
            part.add_residual_with_loss(true, slot, 0.25, r, &dr);
        }

        let n = 12;
        let (mut a, mut b) = (vec![0.0; n * n], vec![0.0; n * n]);
        whole.accumulate_hessian(&mut a);
        part.accumulate_hessian(&mut b);
        assert_eq!(a, b, "the mapped slab's Hessian must be the whole one's");
        let (mut ga, mut gb) = (vec![0.0; n], vec![0.0; n]);
        whole.scatter_grad(&mut ga);
        part.scatter_grad(&mut gb);
        assert_eq!(ga, gb, "and its gradient too");
    }

    #[test]
    fn map_resize_keeps_what_was_claimed() {
        let mut arr: SelfBlockArray<3, 6, f64> = SelfBlockArray::new();
        arr.map_resize(4);
        arr.push_at(2, 2, &[6, 7, 8]);
        // Sizing again must not forget a claim: the build sizes once per
        // solve and the entries outlive it.
        arr.map_resize(4);
        arr.map_resize(2);
        assert_eq!(arr.slab_of(true, 2), 0);
    }

    // A cross array covering one run of the walk is addressed by the same
    // global slot the marker carries.
    #[test]
    fn a_based_cross_array_matches_the_whole_one() {
        let mut whole: CrossBlockArray<2, 2, 4, f64> = CrossBlockArray::new();
        for k in 0..4u32 { whole.push(&[2 * k, 2 * k + 1], &[8 + 2 * k, 9 + 2 * k]); }
        whole.finish();
        assert_eq!(whole.base(), 0);

        // The run [2, 4), which is what a thread owning that range holds.
        let mut run: CrossBlockArray<2, 2, 4, f64> = CrossBlockArray::new();
        for k in 2..4u32 { run.push(&[2 * k, 2 * k + 1], &[8 + 2 * k, 9 + 2 * k]); }
        run.finish();
        run.set_base(2);

        for slot in 2..4usize {
            let dr_a = [1.0 + slot as f64, -0.5];
            let dr_b = [0.25, 2.0 - slot as f64];
            whole.block_mut(false, slot).add_residual_cross(&dr_a, &dr_b);
            run.block_mut(true, slot).add_residual_cross(&dr_a, &dr_b);
        }
        assert_eq!(whole.values(2), run.values(0), "slot 2 is the run's first block");
        assert_eq!(whole.values(3), run.values(1));
    }

    // The property a cut has to satisfy: sweeping disjoint ranges into
    // separate stores and summing them gives what one store sweeping the
    // whole walk gives. This drives the arrays the way the generated sweep
    // does -- the entity's marker slot for a self write, the instance's for
    // a cross one -- so a base or a map that is wrong shows up here rather
    // than as a wrong Hessian in a threaded solve.
    //
    // Instance i couples two of six entities; entities 0, 2, 3 and 4 are
    // reached from both halves, which is the case where two slabs land on
    // the same Hessian tile.
    const PAIRS: [(usize, usize); 8] =
        [(0, 1), (1, 2), (2, 3), (3, 4), (3, 4), (4, 5), (5, 0), (0, 2)];

    fn residual(i: usize) -> (f64, [f64; 2], [f64; 2]) {
        (0.1 * (i as f64 + 1.0), [1.0 + i as f64, -0.5], [0.25, 2.0 - i as f64])
    }

    /// Sweep instances `[lo, hi)` into one store. `split` says whether the
    /// store holds a slice of the walk (a thread's) or all of it; the
    /// writes are the same either way.
    fn sweep(
        split: bool,
        lo: usize, hi: usize,
        hess: &mut [f64], grad: &mut [f64],
    ) {
        let mut selfs: SelfBlockArray<2, 3, f64> = SelfBlockArray::new();
        let mut cross: CrossBlockArray<2, 2, 4, f64> = CrossBlockArray::new();
        if split {
            // The build claims a slab place the first time this range meets
            // an entity, and the cross array opens on the range's first slot.
            selfs.map_resize(6);
            let mut seen = [false; 6];
            for i in lo..hi {
                for e in [PAIRS[i].0, PAIRS[i].1] {
                    if !seen[e] {
                        seen[e] = true;
                        selfs.push_at(e as u32, e as u32, &[2 * e as u32, 2 * e as u32 + 1]);
                    }
                }
            }
            for i in lo..hi {
                let (a, b) = PAIRS[i];
                cross.push(&[2 * a as u32, 2 * a as u32 + 1], &[2 * b as u32, 2 * b as u32 + 1]);
            }
            cross.set_base(lo as u32);
        } else {
            for e in 0..6usize {
                selfs.push(e as u32, &[2 * e as u32, 2 * e as u32 + 1]);
            }
            for &(a, b) in PAIRS.iter() {
                cross.push(&[2 * a as u32, 2 * a as u32 + 1], &[2 * b as u32, 2 * b as u32 + 1]);
            }
        }
        selfs.finish();
        cross.finish();

        for i in lo..hi {
            let (a, b) = PAIRS[i];
            let (r, dr_a, dr_b) = residual(i);
            // The slot is the marker's either way; the array resolves it.
            selfs.add_residual(split, a, r, &dr_a);
            selfs.add_residual(split, b, r, &dr_b);
            cross.block_mut(split, i).add_residual_cross(&dr_a, &dr_b);
        }
        selfs.accumulate_hessian(hess);
        cross.accumulate_hessian(hess);
        selfs.scatter_grad(grad);
    }

    #[test]
    fn disjoint_ranges_sum_to_the_whole_walk() {
        let n = 12;
        let (mut hw, mut gw) = (vec![0.0; n * n], vec![0.0; n]);
        sweep(false, 0, 8, &mut hw, &mut gw);

        // Every way of cutting the walk in two must rebuild it.
        for cut in 1..8usize {
            let (mut h, mut g) = (vec![0.0; n * n], vec![0.0; n]);
            sweep(true,0, cut, &mut h, &mut g);
            sweep(true,cut, 8, &mut h, &mut g);
            for k in 0..n * n {
                assert!((h[k] - hw[k]).abs() < 1e-12,
                    "cut at {}: hessian[{}] {} vs whole {}", cut, k, h[k], hw[k]);
            }
            for k in 0..n {
                assert!((g[k] - gw[k]).abs() < 1e-12,
                    "cut at {}: grad[{}] {} vs whole {}", cut, k, g[k], gw[k]);
            }
        }
    }

    #[test]
    fn three_ranges_sum_to_the_whole_walk() {
        let n = 12;
        let (mut hw, mut gw) = (vec![0.0; n * n], vec![0.0; n]);
        sweep(false, 0, 8, &mut hw, &mut gw);
        let (mut h, mut g) = (vec![0.0; n * n], vec![0.0; n]);
        for (lo, hi) in [(0, 3), (3, 3), (3, 6), (6, 8)] {   // one empty range
            sweep(true,lo, hi, &mut h, &mut g);
        }
        for k in 0..n * n {
            assert!((h[k] - hw[k]).abs() < 1e-12, "hessian[{}] {} vs {}", k, h[k], hw[k]);
        }
        for k in 0..n {
            assert!((g[k] - gw[k]).abs() < 1e-12, "grad[{}] {} vs {}", k, g[k], gw[k]);
        }
    }

    #[test]
    fn self_blocks_band_matches_dense() {
        let n = 4;
        let kd = 2;
        let mut arr: SelfBlockArray<3, 6, f64> = SelfBlockArray::new();
        arr.push(0, &[0, 1, 2]);
        arr.finish();
        arr.add_residual(false, 0, 0.3, &[1.0, 0.5, -0.25]);
        arr.add_residual(false, 0, -0.7, &[0.2, -1.5, 0.75]);

        let mut dense = vec![0.0; n * n];
        arr.accumulate_hessian(&mut dense);
        let mut band = vec![0.0; (kd + 1) * n];
        arr.accumulate_hessian_band(&mut band, kd).unwrap();
        assert_eq!(densify_band(&band, n, kd), dense);
    }

    #[test]
    fn cross_blocks_band_matches_dense() {
        let n = 5;
        let kd = 3;
        let mut arr: CrossBlockArray<2, 2, 4, f64> = CrossBlockArray::new();
        arr.push(&[0, 1], &[2, 3]);
        arr.finish();
        arr.block_mut(false, 0).add_residual_cross(&[1.0, -0.5], &[0.25, 2.0]);
        arr.block_mut(false, 0).add_residual_cross(&[0.3, 0.7], &[-0.6, 0.1]);

        let mut dense = vec![0.0; n * n];
        arr.accumulate_hessian(&mut dense);
        let mut band = vec![0.0; (kd + 1) * n];
        arr.accumulate_hessian_band(&mut band, kd).unwrap();
        assert_eq!(densify_band(&band, n, kd), dense);
    }

    // A hand-written store for the tiled scatter: one self array of
    // 2-wide entities and one cross array over pairs of them.
    #[derive(Clone, Default)]
    struct TwoArrays {
        selfs: SelfBlockArray<2, 3, f64>,
        cross: CrossBlockArray<2, 2, 4, f64>,
    }

    impl BlockStore for TwoArrays {
        fn footprint(&self) -> StoreFootprint {
            StoreFootprint { self_blocks: self.selfs.len(), cross_blocks: self.cross.len(), coo_entries: 0, bytes: 0 }
        }
    }

    impl TileSource for TwoArrays {
        fn assign_block<F: crate::utils::Float>(&self, array: u8, index: u32, vals: &mut [F], base: usize, stride: usize) {
            match array {
                0 => self.selfs.assign_block(index as usize, vals, base, stride),
                1 => self.cross.assign_block(index as usize, vals, base, stride),
                _ => unreachable!(),
            }
        }
        fn add_block<F: crate::utils::Float>(&self, array: u8, index: u32, vals: &mut [F], base: usize, stride: usize) {
            match array {
                0 => self.selfs.add_block(index as usize, vals, base, stride),
                1 => self.cross.add_block(index as usize, vals, base, stride),
                _ => unreachable!(),
            }
        }
    }

    /// Three 2-wide entities over a dense 6 by 6 column-major buffer:
    /// tile `(bi, bj)` at `12 bj + 2 bi`, its columns 6 apart, in the
    /// segment of block column `bj` at `12 bj`.
    const N6: usize = 6;
    fn dense_tiles(i: u32, j: u32) -> (usize, usize, usize) {
        ((j as usize) * N6 + i as usize, N6, (j as usize / 2) * 2 * N6)
    }

    /// Two stores that share entity 1: self blocks for entities 0 and 1
    /// in the first, 1 and 2 in the second; cross blocks on the pair
    /// (0, 1) in both, one aliased on entity 1 in the first, one with the
    /// higher entity on its A side in the second.
    fn two_stores() -> std::vec::Vec<TwoArrays> {
        let mut s0 = TwoArrays::default();
        s0.selfs.push(0, &[0, 1]);
        s0.selfs.push(1, &[2, 3]);
        s0.selfs.finish();
        s0.selfs.add_residual(false, 0, 0.5, &[1.0, -0.25]);
        s0.selfs.add_residual(false, 1, -0.4, &[0.2, 1.5]);
        s0.cross.push(&[0, 1], &[2, 3]);
        s0.cross.push(&[2, 3], &[2, 3]);
        s0.cross.finish();
        s0.cross.block_mut(false, 0).add_residual_cross(&[1.0, -0.5], &[0.25, 2.0]);
        s0.cross.block_mut(false, 1).add_residual_cross(&[0.3, 0.7], &[-0.6, 0.1]);

        let mut s1 = TwoArrays::default();
        s1.selfs.push(1, &[2, 3]);
        s1.selfs.push(2, &[4, 5]);
        s1.selfs.finish();
        s1.selfs.add_residual(false, 0, 0.9, &[-1.0, 0.3]);
        s1.selfs.add_residual(false, 1, 0.1, &[0.4, -0.8]);
        s1.cross.push(&[0, 1], &[2, 3]);
        s1.cross.push(&[4, 5], &[2, 3]);
        s1.cross.finish();
        s1.cross.block_mut(false, 0).add_residual_cross(&[-0.2, 0.9], &[1.1, 0.4]);
        s1.cross.block_mut(false, 1).add_residual_cross(&[0.6, -0.3], &[0.8, -1.2]);
        vec![s0, s1]
    }

    /// The stores bound each on a thread of its own, into parts appended
    /// in store order, are the stores bound one after the other with one
    /// binder: the same tiles, segments and positions, and closed, the same
    /// stream. With one thread or one store the binding is that one.
    #[test]
    fn stores_bound_on_threads_are_the_stores_bound_in_order() {
        let stores: std::vec::Vec<TwoArrays> = (0..3).flat_map(|_| two_stores()).collect();
        let bind = |store: &TwoArrays, binder: &mut HessianBinder, out: &mut PositionStream, s: usize| {
            store.selfs.bind_hessian_positions(binder, out, s, 0);
            store.cross.bind_hessian_positions(binder, out, s, 1);
        };
        let mut want = PositionStream::new();
        for (s, store) in stores.iter().enumerate() {
            bind(store, &mut HessianBinder::Tiled(&mut dense_tiles), &mut want, s);
        }
        assert!(want.tiles.len() >= 12, "two blocks a store at least");
        let binders = || -> TileBind<'static> { Box::new(dense_tiles) };
        for threads in [1, 2, 6, 13] {
            for stores in [&stores[..], &stores[..1]] {
                let mut want = PositionStream::new();
                for (s, store) in stores.iter().enumerate() {
                    bind(store, &mut HessianBinder::Tiled(&mut dense_tiles), &mut want, s);
                }
                let mut got = PositionStream::new();
                bind_stores(stores, &binders, &mut got, threads, &bind);
                assert_eq!((&got.tiles, &got.segments, &got.positions, got.tiled), (&want.tiles, &want.segments, &want.positions, want.tiled), "{threads} threads, {} stores", stores.len());
                want.finish(stores.len());
                got.finish_on(stores.len(), threads);
                assert_eq!((&got.tiles, &got.chunks, got.covered, got.stores), (&want.tiles, &want.chunks, want.covered, want.stores), "{threads} threads, {} stores: closed", stores.len());
            }
        }
    }

    /// `finish_on` on threads closes a stream as `finish` does, on a
    /// stream of many entries on few tiles bound in no order: the tiles in
    /// the same order (a tile's entries in binding order), the same chunks
    /// and the same cells covered.
    #[test]
    fn finish_on_threads_is_finish() {
        // 5000 tiles of up to 4 by 3 cells, 100 to a segment, 16 cells apart
        let tile = |t: usize| {
            let (rows, cols) = (1 + t % 4, 1 + (t / 4) % 3);
            let segment = (t / 100) * 100_000;
            (segment + (t % 100) * 16, rows, segment, rows, cols)
        };
        let mut x = 0x2545f4914f6cdd1du64;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x as usize
        };
        let n = 9 * FINISH_MIN + 123;
        let mut stream = PositionStream::new();
        stream.tiled = true;
        let mut seen = std::collections::BTreeSet::new();
        for k in 0..n {
            let t = next() % 5000;
            seen.insert(t);
            let (base, stride, segment, rows, cols) = tile(t);
            stream.push_tile(base, stride, segment, k % 5, k % 2, k, rows, cols);
        }
        let covered: usize = seen.iter().map(|&t| tile(t).3 * tile(t).4).sum();
        for stores in [1, 4, 8] {
            let mut want = stream.clone();
            want.finish(stores);
            assert_eq!(want.covered, covered);
            assert!(want.tiles.windows(2).all(|w| w[0].base < w[1].base || (w[0].base == w[1].base && w[0].index < w[1].index)), "by tile, then in binding order");
            for threads in [2, 3, 8, 32] {
                let mut got = stream.clone();
                got.finish_on(stores, threads);
                assert_eq!((&got.tiles, &got.chunks, got.covered, got.stores), (&want.tiles, &want.chunks, want.covered, want.stores), "{stores} stores, {threads} threads");
                assert!(got.segments.is_empty());
            }
        }
    }

    fn bind_two_stores(stores: &[TwoArrays], chunks: usize) -> PositionStream {
        let mut stream = PositionStream::new();
        for (s, store) in stores.iter().enumerate() {
            store.selfs.bind_hessian_positions(&mut HessianBinder::Tiled(&mut dense_tiles), &mut stream, s, 0);
            store.cross.bind_hessian_positions(&mut HessianBinder::Tiled(&mut dense_tiles), &mut stream, s, 1);
        }
        stream.finish(chunks);
        stream
    }

    /// What the tiled scatter must leave in the buffer: the upper
    /// triangle of the dense sum on every cell of a tile some block
    /// binds to, zero on the lower triangle of a diagonal tile, and
    /// `garbage` where no tile lies.
    fn expected_tiles(stores: &[TwoArrays], garbage: f64) -> std::vec::Vec<f64> {
        let mut dense = vec![0.0; N6 * N6];
        for s in stores {
            s.selfs.accumulate_hessian(&mut dense);
            s.cross.accumulate_hessian(&mut dense);
        }
        let mut out = vec![garbage; N6 * N6];
        for (bi, bj) in [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2)] {
            for i in 2 * bi..2 * bi + 2 {
                for j in 2 * bj..2 * bj + 2 {
                    out[j * N6 + i] = if i <= j { dense[i * N6 + j] } else { 0.0 };
                }
            }
        }
        out
    }

    /// The buffer against the expectation: a cell no tile writes and the
    /// lower triangle of a diagonal tile exactly, a summed cell to
    /// rounding (the dense reference adds an aliased pair and its
    /// transpose one at a time, the tile adds them doubled).
    fn assert_tiles(vals: &[f64], expected: &[f64]) {
        assert_eq!(vals.len(), expected.len());
        for (k, (v, e)) in std::iter::zip(vals, expected).enumerate() {
            assert!((v - e).abs() <= 1e-14 * (1.0 + e.abs()), "cell {}: {} vs {}", k, v, e);
        }
    }

    #[test]
    fn the_tiled_scatter_sums_each_tile_once_from_every_store() {
        let stores = two_stores();
        let stream = bind_two_stores(&stores, 2);
        assert!(stream.tiled());
        assert_eq!(stream.tiles(), 8, "every block binds");
        assert_eq!(stream.chunks(), 2);
        assert!(!stream.covers(N6 * N6), "five tiles of four cells do not cover the buffer");
        assert!(stream.positions().is_empty());
        let mut vals = vec![9.0; N6 * N6];
        scatter_tiles(&stores, &stream, &mut vals);
        assert_tiles(&vals, &expected_tiles(&stores, 9.0));
    }

    #[test]
    fn the_256th_store_assigns_and_adds_real_tiles() {
        let mut stores = two_stores();
        stores.resize_with(256, TwoArrays::default);
        stores.swap(1, 255);
        let stream = bind_two_stores(&stores, stores.len());
        // Exercise the full store range without spawning 255 worker threads.
        let mut vals = vec![9.0; N6 * N6];
        scatter_chunk(&stores, &mut TileChunk { vals: &mut vals, start: 0, tiles: &stream.tiles });
        assert_tiles(&vals, &expected_tiles(&stores, 9.0));
    }

    #[test]
    #[should_panic(expected = "the position stream holds up to 256 stores")]
    fn a_store_number_that_would_wrap_is_rejected() {
        let mut stream = PositionStream::new();
        let stores = two_stores();
        stores[0].selfs.bind_hessian_positions(&mut HessianBinder::Tiled(&mut dense_tiles), &mut stream, 256, 0);
    }

    #[test]
    #[should_panic(expected = "tile stride exceeds the Hessian index range")]
    fn a_bound_stride_cannot_mark_a_real_tile_as_zero() {
        PositionStream::new().resolve(&mut |_, _| (0, ZERO_TILE as usize, 0), 0, 0);
    }

    #[test]
    fn the_chunks_cut_at_segments_and_may_be_empty() {
        let mut stores = two_stores();
        // A third store with nothing in it. Eight entries over five tiles
        // in three segments: the first cut, wanted after entry 3, moves to
        // the segment boundary after entry 6, and the second, wanted after
        // entry 6, is already there, so the middle chunk is empty.
        stores.push(TwoArrays::default());
        let stream = bind_two_stores(&stores, 3);
        assert_eq!(stream.chunks(), 3);
        let segment2 = 2 * N6 as ValueIndex * 2;
        assert_eq!(stream.chunks[0], (0, 0));
        assert_eq!(stream.chunks[1], (6, segment2), "the cut after the tiles of block column 1");
        assert_eq!(stream.chunks[2], (6, segment2), "empty");
        assert_eq!(stream.chunks[3], (8, ValueIndex::MAX));
        let mut vals = vec![-1.0; N6 * N6];
        scatter_tiles(&stores, &stream, &mut vals);
        assert_tiles(&vals, &expected_tiles(&stores, -1.0));
    }

    /// An aliased cross block as the first writer of a diagonal tile:
    /// two of its pairs share a cell, so it clears the tile and adds, and
    /// the tile's lower triangle comes out zero whatever the buffer held.
    #[test]
    fn an_aliased_block_assigns_its_whole_tile() {
        let mut s = TwoArrays::default();
        s.selfs.finish();
        s.cross.push(&[2, 3], &[2, 3]);
        s.cross.finish();
        s.cross.block_mut(false, 0).add_residual_cross(&[0.3, 0.7], &[-0.6, 0.1]);
        let stores = vec![s];
        let stream = bind_two_stores(&stores, 1);
        assert_eq!(stream.tiles(), 1);
        let mut vals = vec![5.0; N6 * N6];
        scatter_tiles(&stores, &stream, &mut vals);
        // values = 2 dr_a dr_b^T, row-major over (a, b).
        let v = [2.0 * 0.3 * -0.6, 2.0 * 0.3 * 0.1, 2.0 * 0.7 * -0.6, 2.0 * 0.7 * 0.1];
        let mut expected = vec![5.0; N6 * N6];
        expected[2 * N6 + 2] = v[0] + v[0];
        expected[3 * N6 + 2] = v[1] + v[2];
        expected[2 * N6 + 3] = 0.0;
        expected[3 * N6 + 3] = v[3] + v[3];
        assert_tiles(&vals, &expected);
    }

    /// Entities 1 and 2 paired, 0 eliminated: the pair's diagonal tile
    /// holds both self blocks and their cross block above the diagonal,
    /// and nothing binds below it. The zero tile completes the coverage,
    /// so the scatter writes every cell of a buffer that held NaN. Cut
    /// over several stores, the stored blocks' tiles stay in one chunk:
    /// the four on the pair's diagonal block interleave.
    #[test]
    fn a_pairs_lower_rectangle_is_written_as_zeros() {
        let mut s = TwoArrays::default();
        for (e, idx) in [[0u32, 1], [2, 3], [4, 5]].into_iter().enumerate() {
            s.selfs.push(e as u32, &idx);
        }
        s.selfs.finish();
        for (k, d) in [[1.0, -0.25], [0.2, 1.5], [-1.0, 0.3]].iter().enumerate() {
            s.selfs.add_residual(false, k, 0.5, d);
        }
        for (a, b) in [([0, 1], [2, 3]), ([0, 1], [4, 5]), ([2, 3], [4, 5])] {
            s.cross.push(&a, &b);
        }
        s.cross.finish();
        for (k, (a, b)) in [([1.0, -0.5], [0.25, 2.0]), ([0.3, 0.7], [-0.6, 0.1]), ([-0.2, 0.9], [1.1, 0.4])].iter().enumerate() {
            s.cross.block_mut(false, k).add_residual_cross(a, b);
        }
        let stores = vec![s];
        let cells = [(0, 0), (2, 2), (4, 4), (0, 2), (0, 4), (2, 4)];
        let (pattern, layout) = arael_faer::schur::SchurGrouping::Auto.pattern(
            vec![0, 2, 4, 6], &[0], &cells, 1, |_| true, |out| out.push((2, 4)));
        let layout = std::sync::Arc::new(layout.expect("the pair groups"));
        assert_eq!(layout.to_public(), &[0, 1, 2, 3, 4, 5]);
        let len = pattern.val_count();
        assert_eq!(len, 4 + 8 + 16);
        let mut resolver = arael_faer::bsc::PositionResolver::new(&pattern);
        let mut bind = |i: u32, j: u32| resolver.resolve_tile(i as usize, j as usize);
        let mut bound = |lower: bool, count: usize| {
            let mut stream = PositionStream::new();
            stream.grouping = Some(layout.clone());
            if lower {
                stream.bind_pair_lower(&mut bind);
            }
            stores[0].selfs.bind_hessian_positions(&mut HessianBinder::Tiled(&mut bind), &mut stream, 0, 0);
            stores[0].cross.bind_hessian_positions(&mut HessianBinder::Tiled(&mut bind), &mut stream, 0, 1);
            stream.finish(count);
            stream
        };
        assert!(!bound(false, 1).covers(len), "the blocks leave the 2 by 2 lower rectangle");
        let stream = bound(true, 1);
        assert_eq!(stream.tiles(), 7);
        assert!(stream.covers(len));
        let mut vals = vec![f64::NAN; len];
        scatter_tiles(&stores, &stream, &mut vals);
        let mut dense = vec![0.0; N6 * N6];
        stores[0].selfs.accumulate_hessian(&mut dense);
        stores[0].cross.accumulate_hessian(&mut dense);
        let mut expected = vec![f64::NAN; len];
        let mut resolver = arael_faer::bsc::PositionResolver::new(&pattern);
        // tiles (E0, E0), (E0, pair), (pair, pair) by their scalar ranges:
        // the dense sum above the diagonal, zero below it
        for (rows, cols) in [(0..2, 0..2), (0..2, 2..6), (2..6, 2..6)] {
            for i in rows.clone() {
                for j in cols.clone() {
                    expected[resolver.resolve(i, j)] = if i <= j { dense[i * N6 + j] } else { 0.0 };
                }
            }
        }
        assert_tiles(&vals, &expected);
        let starts: std::collections::BTreeSet<ValueIndex> =
            (0..pattern.nblocks()).map(|b| pattern.val_range(b).start as ValueIndex).collect();
        for count in [2, 3, 4, 7] {
            let stream = bound(true, count);
            for &(at, _) in &stream.chunks[1..count] {
                let at = at as usize;
                assert!(at == stream.tiles.len() || starts.contains(&stream.tiles[at].base),
                    "{count} stores: a cut inside a stored block, at entry {at}");
            }
            let mut all = stores.clone();
            all.resize(count, TwoArrays::default());
            let mut vals = vec![f64::NAN; len];
            scatter_tiles(&all, &stream, &mut vals);
            assert_tiles(&vals, &expected);
        }
    }

    /// Six 2-wide entities that all share a seventh, last in the order,
    /// as points share a camera: a block-sparse pattern stores the
    /// seventh's block column as seven blocks one after the other, and the
    /// cut over four stores lands between two of them. Entity 0's cross
    /// block twice, so one tile has two entries.
    #[test]
    fn a_shared_entitys_block_column_is_cut_between_its_blocks() {
        const N: usize = 14;
        let mut s = TwoArrays::default();
        for e in 0..7u32 {
            s.selfs.push(e, &[2 * e, 2 * e + 1]);
        }
        s.selfs.finish();
        for k in 0..7 {
            s.selfs.add_residual(false, k, 0.5 + 0.1 * k as f64, &[1.0 - 0.2 * k as f64, 0.3 * k as f64 - 0.5]);
        }
        for e in [0u32, 0, 1, 2, 3, 4, 5] {
            s.cross.push(&[2 * e, 2 * e + 1], &[12, 13]);
        }
        s.cross.finish();
        for k in 0..7 {
            let f = k as f64;
            s.cross.block_mut(false, k).add_residual_cross(&[0.4 - 0.1 * f, 0.2 * f], &[1.0 + 0.05 * f, -0.3]);
        }
        let mut cells: std::vec::Vec<(usize, usize)> = (0..7).map(|b| (b, b)).collect();
        cells.extend((0..6).map(|b| (b, 6)));
        let part: std::vec::Vec<arael_faer::SparseIndex> = (0..=7).map(|b| 2 * b).collect();
        let pattern = arael_faer::bsc::SymbolicSparseBlockColMat::covering(
            part.clone(), part, cells.len(), |k| (2 * cells[k].0, 2 * cells[k].1));
        let len = pattern.val_count();
        assert_eq!(len, 13 * 4);
        let column = pattern.val_range(pattern.col_range(6).start).start as ValueIndex;
        let mut resolver = arael_faer::bsc::PositionResolver::new(&pattern);
        let mut bind = |i: u32, j: u32| resolver.resolve_tile(i as usize, j as usize);
        let mut stream = PositionStream::new();
        s.selfs.bind_hessian_positions(&mut HessianBinder::Tiled(&mut bind), &mut stream, 0, 0);
        s.cross.bind_hessian_positions(&mut HessianBinder::Tiled(&mut bind), &mut stream, 0, 1);
        stream.finish(4);
        assert_eq!(stream.tiles(), 14);
        assert!(stream.covers(len));
        // 14 entries in four chunks of about 3.5: entries 6 and 7 are the
        // one tile of entity 0's cross block, so the cut wanted at 7 moves
        // to 8, and the one wanted at 11 lands between two blocks of the
        // shared column.
        let cuts: std::vec::Vec<u32> = stream.chunks.iter().map(|c| c.0).collect();
        assert_eq!(cuts, [0, 4, 8, 11, 14]);
        assert!(stream.tiles[8].base > column && stream.tiles[11].base > column,
            "two chunks open inside the shared block column");
        let mut dense = vec![0.0; N * N];
        s.selfs.accumulate_hessian(&mut dense);
        s.cross.accumulate_hessian(&mut dense);
        let mut expected = vec![f64::NAN; len];
        let mut resolver = arael_faer::bsc::PositionResolver::new(&pattern);
        for &(bi, bj) in &cells {
            for i in 2 * bi..2 * bi + 2 {
                for j in 2 * bj..2 * bj + 2 {
                    expected[resolver.resolve(i, j)] = if i <= j { dense[i * N + j] } else { 0.0 };
                }
            }
        }
        let mut stores = vec![s];
        stores.resize(4, TwoArrays::default());
        let mut vals = vec![f64::NAN; len];
        scatter_tiles(&stores, &stream, &mut vals);
        assert_tiles(&vals, &expected);
    }

    #[test]
    #[should_panic(expected = "one store count")]
    fn a_stream_scatters_from_the_store_count_it_was_bound_at() {
        let stores = two_stores();
        let stream = bind_two_stores(&stores, 2);
        let mut vals = vec![0.0; N6 * N6];
        scatter_tiles(&stores[..1], &stream, &mut vals);
    }

    #[test]
    fn a_pattern_without_tiles_binds_one_position_per_entry() {
        let stores = two_stores();
        let mut stream = PositionStream::new();
        let mut scalar = |i: u32, j: u32| dense_tiles(i, j).0;
        for (s, store) in stores.iter().enumerate() {
            store.selfs.bind_hessian_positions(&mut HessianBinder::Scalar(&mut scalar), &mut stream, s, 0);
            store.cross.bind_hessian_positions(&mut HessianBinder::Scalar(&mut scalar), &mut stream, s, 1);
        }
        stream.finish(2);
        assert!(!stream.tiled());
        assert_eq!(stream.tiles(), 0);
        assert_eq!(stream.positions().len(), 4 * 3 + 4 * 4, "three per triangle, four per cross block");
        assert!(!stream.covers(N6 * N6));
        assert!(!stream.covers(0), "a pattern without tiles writes nothing on its own");
        let map = PositionStream::from_map(&[3, 1, 2]);
        assert_eq!(map[1], 1);
        assert_eq!(map.positions(), &[3, 1, 2]);
    }

    #[test]
    #[should_panic(expected = "form one run")]
    fn a_gap_in_an_entitys_live_indices_is_refused() {
        tile_extent(&[0, u32::MAX, 2]);
    }

    /// A slab stored at the live sizes gives the device the table the
    /// full-size slab gives: the indices with the fixed ones marked, the
    /// tiles, zeros for an entity fixed throughout.
    #[test]
    fn var_self_device_table_matches_the_full_slab() {
        let rows: [[u32; 3]; 4] = [[0, 1, 2], [u32::MAX, 3, 4], [u32::MAX; 3], [5, u32::MAX, u32::MAX]];
        let mut full: SelfBlockArray<3, 6, f64> = SelfBlockArray::default();
        let mut var: VarSelfBlockArray<3, f64> = VarSelfBlockArray::default();
        for (e, ix) in rows.iter().enumerate() {
            full.push(e as u32, ix);
            var.push(e as u32, ix);
        }
        full.finish();
        var.finish();
        let mut resolve = |r: u32, c: u32| (100 * r as usize + c as usize, 7, 0);
        let expect = full.device_table(&mut resolve);
        assert_eq!(var.device_table(&mut resolve), expect);
        assert_eq!(expect.0[3..6], [u32::MAX, 3, 4]);
        assert_eq!(expect.1[6..9], [0, 0, 0]);
    }

    #[test]
    fn tile_extent_spans_the_live_run() {
        assert_eq!(tile_extent(&[u32::MAX, 4, 5, 6]), (4, 3));
        assert_eq!(tile_extent(&[7, u32::MAX, u32::MAX]), (7, 1));
        assert_eq!(tile_extent(&[u32::MAX, u32::MAX]), (u32::MAX, 0));
    }

    /// A self write over a subset of the positions equals the full write
    /// with zeros elsewhere: the gradient stash and the triangle, plain
    /// and with a loss weight, in both precisions.
    fn self_subset_writes_match<T: crate::utils::Float>() {
        let mut full: SelfBlockArray<5, 15, T> = SelfBlockArray::default();
        let mut sub: SelfBlockArray<5, 15, T> = SelfBlockArray::default();
        for arr in [&mut full, &mut sub] {
            arr.push(0, &[0, 1, 2, 3, 4]);
            arr.push(1, &[5, u32::MAX, 7, 8, 9]);
            arr.finish();
        }
        let c = |v: f64| T::from(v).unwrap();
        let r = c(0.7);
        let w = c(0.3);
        // Slot 0: positions 0, 2, 3 live (plain).
        full.add_residual(false, 0, r, &[c(1.5), c(0.0), c(-2.0), c(0.25), c(0.0)]);
        sub.add_residual_at(false, 0, r, &[c(1.5), c(-2.0), c(0.25)], &[0, 2, 3]);
        // Slot 1: positions 1 and 4 live, under a loss weight.
        full.add_residual_with_loss(false, 1, w, r, &[c(0.0), c(-0.5), c(0.0), c(0.0), c(3.0)]);
        sub.add_residual_with_loss_at(false, 1, w, r, &[c(-0.5), c(3.0)], &[1, 4]);
        // One live position, and an empty subset.
        full.add_residual(false, 0, r, &[c(0.0), c(0.0), c(0.0), c(0.0), c(1.25)]);
        sub.add_residual_at(false, 0, r, &[c(1.25)], &[4]);
        sub.add_residual_at::<0>(false, 1, r, &[], &[]);
        assert_eq!(full.data, sub.data);
    }

    #[test]
    fn self_subset_writes_match_the_full_write() {
        self_subset_writes_match::<f64>();
        self_subset_writes_match::<f32>();
    }

    /// A cross write over subsets of both sides equals the full write
    /// with zeros elsewhere, plain and with a loss weight.
    fn cross_subset_writes_match<T: crate::utils::Float>() {
        let mut full: CrossBlockArray<3, 4, 12, T> = CrossBlockArray::new();
        let mut sub: CrossBlockArray<3, 4, 12, T> = CrossBlockArray::new();
        for arr in [&mut full, &mut sub] {
            arr.push(&[0, 1, 2], &[3, 4, 5, 6]);
            arr.finish();
        }
        let c = |v: f64| T::from(v).unwrap();
        full.block_mut(false, 0).add_residual_cross(
            &[c(1.0), c(0.0), c(-0.5)], &[c(0.0), c(2.0), c(0.0), c(0.75)]);
        sub.block_mut(false, 0).add_residual_cross_at(
            &[c(1.0), c(-0.5)], &[0, 2], &[c(2.0), c(0.75)], &[1, 3]);
        let w = c(0.4);
        full.block_mut(false, 0).add_residual_cross_with_loss(w,
            &[c(0.0), c(0.3), c(0.0)], &[c(-1.0), c(0.0), c(0.0), c(0.0)]);
        sub.block_mut(false, 0).add_residual_cross_with_loss_at(w,
            &[c(0.3)], &[1], &[c(-1.0)], &[0]);
        assert_eq!(full.values, sub.values);
    }

    #[test]
    fn cross_subset_writes_match_the_full_write() {
        cross_subset_writes_match::<f64>();
        cross_subset_writes_match::<f32>();
    }

    // The variable-width cross array against the fixed-width one: the
    // same index rows and the same writes, read through every route.

    /// The index rows of 3 by 4 blocks: every slot live, fixed slots at
    /// the front, in the middle and at the back, one live slot a side, a
    /// side entirely fixed, the B side below the A side, and a block on
    /// the tile of an earlier one. Indices lie in `0..N20`.
    const N20: usize = 20;
    fn var_patterns() -> std::vec::Vec<([u32; 3], [u32; 4])> {
        const X: u32 = u32::MAX;
        vec![
            ([0, 1, 2], [3, 4, 5, 6]),
            ([7, X, 8], [9, 10, 11, 12]),
            ([13, 14, 15], [X, 16, 17, X]),
            ([X, X, 18], [19, X, X, X]),
            ([X, X, X], [0, 1, 2, 3]),
            ([4, 5, 6], [X, X, X, X]),
            ([9, 10, 11], [0, 1, 2, X]),
            ([7, X, 8], [9, 10, 11, 12]),
        ]
    }

    /// Three residuals into block `k` of both arrays: the plain write on
    /// both, then the plain write on the full array against the `_at`
    /// write on the variable one, with and without a loss weight.
    fn var_write<T: crate::utils::Float>(
        full: &mut CrossBlockArray<3, 4, 12, T>, var: &mut VarCrossBlockArray<3, 4, T>, k: usize,
    ) {
        let c = |v: f64| T::from(v).unwrap();
        let s = k as f64;
        let dr_a = [c(1.0 + s), c(-0.5), c(0.25 * s)];
        let dr_b = [c(0.3), c(2.0 - s), c(-1.5), c(0.75)];
        full.block_mut(false, k).add_residual_cross(&dr_a, &dr_b);
        var.block_mut(false, k).add_residual_cross(&dr_a, &dr_b);
        let w = c(0.4);
        full.block_mut(false, k).add_residual_cross_with_loss(w,
            &[c(0.0), c(0.6), c(-0.2)], &[c(1.1), c(0.0), c(0.0), c(-0.9)]);
        var.block_mut(false, k).add_residual_cross_with_loss_at(w,
            &[c(0.6), c(-0.2)], &[1, 2], &[c(1.1), c(-0.9)], &[0, 3]);
        full.block_mut(false, k).add_residual_cross(
            &[c(0.0), c(0.0), c(2.5)], &[c(0.0), c(-0.7), c(0.0), c(0.0)]);
        var.block_mut(false, k).add_residual_cross_at(&[c(2.5)], &[2], &[c(-0.7)], &[1]);
    }

    fn var_pair<T: crate::utils::Float>() -> (CrossBlockArray<3, 4, 12, T>, VarCrossBlockArray<3, 4, T>) {
        let mut full = CrossBlockArray::new();
        let mut var = VarCrossBlockArray::new();
        let patterns = var_patterns();
        for (a, b) in &patterns {
            full.push(a, b);
            var.push(a, b);
        }
        full.finish();
        var.finish();
        for k in 0..patterns.len() {
            var_write(&mut full, &mut var, k);
        }
        (full, var)
    }

    #[test]
    fn a_var_cross_array_stores_the_live_rectangles() {
        let (full, var) = var_pair::<f64>();
        const X: u32 = u32::MAX;
        let extents = [(0, 3, 3, 4), (7, 2, 9, 4), (13, 3, 16, 2), (18, 1, 19, 1),
                       (X, 0, 0, 4), (4, 3, X, 0), (9, 3, 0, 3), (7, 2, 9, 4)];
        for (k, e) in extents.iter().enumerate() {
            assert_eq!(var.extent(k), *e, "block {}", k);
        }
        assert_eq!(var.values.len(), 12 + 8 + 6 + 1 + 0 + 0 + 9 + 8);
        assert_eq!(var.len(), full.len());
        // Block 1: A slots 0 and 2 live, every B slot; its values are the
        // full tile's rows 0 and 2.
        assert_eq!(var.values(1), [&full.values(1)[0..4], &full.values(1)[8..12]].concat());
        assert_eq!(&var.meta[1].live_a[..2], &[0, 2]);
        assert_eq!(&var.meta[2].live_b[..2], &[1, 2], "block 2: B slots 1 and 2 live");
        assert_eq!(var.meta[1].rows, [0, VAR_NO_ROW, 4]);
        assert_eq!(var.meta[2].cols, [VAR_NO_COL, 0, 1, VAR_NO_COL]);
        assert!(var.footprint().bytes < full.footprint().bytes);
        assert_eq!(var.footprint().cross_blocks, 8);
        let mut cells = std::vec::Vec::new();
        var.collect_hessian_cells(&mut cells);
        let mut expected = std::vec::Vec::new();
        full.collect_hessian_cells(&mut expected);
        assert_eq!(cells, expected);
    }

    fn var_cross_matches_the_full_tile<T: crate::utils::Float>() {
        let (full, var) = var_pair::<T>();
        let n = N20;
        // Dense.
        let (mut hf, mut hv) = (vec![T::zero(); n * n], vec![T::zero(); n * n]);
        full.accumulate_hessian(&mut hf);
        var.accumulate_hessian(&mut hv);
        assert_eq!(hf, hv);
        // Band, wide enough for every pair.
        let kd = n - 1;
        let (mut bf, mut bv) = (vec![T::zero(); (kd + 1) * n], vec![T::zero(); (kd + 1) * n]);
        full.accumulate_hessian_band(&mut bf, kd).unwrap();
        var.accumulate_hessian_band(&mut bv, kd).unwrap();
        assert_eq!(bf, bv);
        assert!(var.accumulate_hessian_band(&mut bv, 2).is_err(), "a pair outside the band");
        // COO: the same triplets in the same order.
        let mut cf = crate::simple_lm::CooMatrix::<T>::new(n);
        let mut cv = crate::simple_lm::CooMatrix::<T>::new(n);
        full.accumulate_hessian_sparse(&mut cf);
        var.accumulate_hessian_sparse(&mut cv);
        assert_eq!((&cf.rows, &cf.cols, &cf.vals), (&cv.rows, &cv.cols, &cv.vals));
        // Direct CSC over the pattern the COO gives, its diagonal added
        // so that the pattern is a Hessian's.
        for i in 0..n as u32 {
            cf.push(i, i, T::one());
            cv.push(i, i, T::one());
        }
        let mut df = cf.to_csc().unwrap();
        let mut dv = cv.to_csc().unwrap();
        df.vals.fill(T::zero());
        dv.vals.fill(T::zero());
        full.accumulate_hessian_sparse_direct(&mut df);
        var.accumulate_hessian_sparse_direct(&mut dv);
        assert_eq!(df.vals, dv.vals);
        // One position per entry, as a pattern without tiles binds.
        let mut scalar = |i: u32, j: u32| i as usize * n + j as usize;
        let (mut sf, mut sv) = (PositionStream::new(), PositionStream::new());
        full.bind_hessian_positions(&mut HessianBinder::Scalar(&mut scalar), &mut sf, 0, 0);
        var.bind_hessian_positions(&mut HessianBinder::Scalar(&mut scalar), &mut sv, 0, 0);
        assert_eq!(sf.positions(), sv.positions());
        let (mut mf, mut mv) = (vec![T::zero(); n * n], vec![T::zero(); n * n]);
        let (mut kf, mut kv) = (0usize, 0usize);
        full.accumulate_hessian_sparse_indexed(&mut mf, sf.positions(), &mut kf);
        var.accumulate_hessian_sparse_indexed(&mut mv, sv.positions(), &mut kv);
        assert_eq!(kf, sf.positions().len());
        assert_eq!(kv, kf);
        assert_eq!(mf, mv);
    }

    #[test]
    fn a_var_cross_array_matches_the_full_tile_on_every_route() {
        var_cross_matches_the_full_tile::<f64>();
        var_cross_matches_the_full_tile::<f32>();
    }

    struct FullOnly(CrossBlockArray<3, 4, 12, f64>);
    struct VarOnly(VarCrossBlockArray<3, 4, f64>);

    impl TileSource for FullOnly {
        fn assign_block<F: crate::utils::Float>(&self, _array: u8, index: u32, vals: &mut [F], base: usize, stride: usize) {
            self.0.assign_block(index as usize, vals, base, stride);
        }
        fn add_block<F: crate::utils::Float>(&self, _array: u8, index: u32, vals: &mut [F], base: usize, stride: usize) {
            self.0.add_block(index as usize, vals, base, stride);
        }
    }

    impl TileSource for VarOnly {
        fn assign_block<F: crate::utils::Float>(&self, _array: u8, index: u32, vals: &mut [F], base: usize, stride: usize) {
            self.0.assign_block(index as usize, vals, base, stride);
        }
        fn add_block<F: crate::utils::Float>(&self, _array: u8, index: u32, vals: &mut [F], base: usize, stride: usize) {
            self.0.add_block(index as usize, vals, base, stride);
        }
    }

    /// A dense `N20` by `N20` column-major buffer as the tiled pattern:
    /// tile `(i, j)` at `j * N20 + i`, its columns `N20` apart.
    fn dense_tiles_20(i: u32, j: u32) -> (usize, usize, usize) {
        ((j as usize) * N20 + i as usize, N20, (j as usize) * N20)
    }

    /// The tiled scatter of the variable array leaves what the full
    /// array's leaves: the assigned tiles, the one tile two blocks bind
    /// to summed, and the buffer's garbage everywhere else.
    #[test]
    fn a_var_cross_array_scatters_its_tiles_like_the_full_one() {
        let (full, var) = var_pair::<f64>();
        let (mut sf, mut sv) = (PositionStream::new(), PositionStream::new());
        full.bind_hessian_positions(&mut HessianBinder::Tiled(&mut dense_tiles_20), &mut sf, 0, 0);
        var.bind_hessian_positions(&mut HessianBinder::Tiled(&mut dense_tiles_20), &mut sv, 0, 0);
        assert_eq!(sf.tiles(), 6, "the two blocks with a fixed side bind no tile");
        assert_eq!(sv.tiles(), sf.tiles());
        sf.finish(1);
        sv.finish(1);
        assert_eq!(sf.covered, sv.covered);
        let (mut vf, mut vv) = (vec![9.0; N20 * N20], vec![9.0; N20 * N20]);
        scatter_tiles(&[FullOnly(full)], &sf, &mut vf);
        scatter_tiles(&[VarOnly(var)], &sv, &mut vv);
        assert_eq!(vf, vv);
        assert!(vf.iter().filter(|&&v| v != 9.0).count() >= 12 + 8 + 6 + 1 + 9, "the tiles were written");
    }

    /// An aliased block (both sides one entity) with a fixed slot: the
    /// diagonal tile as the full array writes it, assigned over garbage
    /// and added to.
    fn aliased_var_cross_matches<T: crate::utils::Float + Send + Sync>() {
        const X: u32 = u32::MAX;
        let mut full: CrossBlockArray<2, 2, 4, T> = CrossBlockArray::new();
        let mut var: VarCrossBlockArray<2, 2, T> = VarCrossBlockArray::new();
        for (a, b) in [([2, 3], [2, 3]), ([X, 5], [X, 5]), ([2, 3], [2, 3])] {
            full.push(&a, &b);
            var.push(&a, &b);
        }
        full.finish();
        var.finish();
        let c = |v: f64| T::from(v).unwrap();
        for k in 0..3 {
            let (dr_a, dr_b) = ([c(0.3 + k as f64), c(0.7)], [c(-0.6), c(0.1 * k as f64)]);
            full.block_mut(false, k).add_residual_cross(&dr_a, &dr_b);
            var.block_mut(false, k).add_residual_cross(&dr_a, &dr_b);
        }
        assert_eq!(var.extent(1), (5, 1, 5, 1));
        let n = 6;
        let (mut hf, mut hv) = (vec![T::zero(); n * n], vec![T::zero(); n * n]);
        full.accumulate_hessian(&mut hf);
        var.accumulate_hessian(&mut hv);
        assert_eq!(hf, hv);
        let mut tiles = |i: u32, j: u32| ((j as usize) * n + i as usize, n, (j as usize) * n);
        let (mut sf, mut sv) = (PositionStream::new(), PositionStream::new());
        full.bind_hessian_positions(&mut HessianBinder::Tiled(&mut tiles), &mut sf, 0, 0);
        var.bind_hessian_positions(&mut HessianBinder::Tiled(&mut tiles), &mut sv, 0, 0);
        sf.finish(1);
        sv.finish(1);
        struct Full2<T: crate::utils::Float>(CrossBlockArray<2, 2, 4, T>);
        struct Var2<T: crate::utils::Float>(VarCrossBlockArray<2, 2, T>);
        impl<T: crate::utils::Float + Sync> TileSource for Full2<T> {
            fn assign_block<F: crate::utils::Float>(&self, _a: u8, k: u32, vals: &mut [F], base: usize, stride: usize) {
                self.0.assign_block(k as usize, vals, base, stride);
            }
            fn add_block<F: crate::utils::Float>(&self, _a: u8, k: u32, vals: &mut [F], base: usize, stride: usize) {
                self.0.add_block(k as usize, vals, base, stride);
            }
        }
        impl<T: crate::utils::Float + Sync> TileSource for Var2<T> {
            fn assign_block<F: crate::utils::Float>(&self, _a: u8, k: u32, vals: &mut [F], base: usize, stride: usize) {
                self.0.assign_block(k as usize, vals, base, stride);
            }
            fn add_block<F: crate::utils::Float>(&self, _a: u8, k: u32, vals: &mut [F], base: usize, stride: usize) {
                self.0.add_block(k as usize, vals, base, stride);
            }
        }
        let (mut vf, mut vv) = (vec![c(5.0); n * n], vec![c(5.0); n * n]);
        scatter_tiles(&[Full2(full)], &sf, &mut vf);
        scatter_tiles(&[Var2(var)], &sv, &mut vv);
        assert_eq!(vf, vv);
        assert_eq!(vv[5 * n + 5], hv[5 * n + 5], "the one-slot block's cell");
        assert_eq!(vv[3 * n + 2], hv[2 * n + 3]);
        assert_eq!(vv[2 * n + 3], T::zero(), "the lower triangle of the diagonal tile is cleared");
    }

    #[test]
    fn an_aliased_var_cross_block_matches_the_full_one() {
        aliased_var_cross_matches::<f64>();
        aliased_var_cross_matches::<f32>();
    }

    #[test]
    fn a_based_var_cross_array_matches_the_whole_one() {
        const X: u32 = u32::MAX;
        let mut whole: VarCrossBlockArray<2, 3, f64> = VarCrossBlockArray::new();
        for k in 0..4u32 { whole.push(&[2 * k, 2 * k + 1], &[X, 8 + 2 * k, 9 + 2 * k]); }
        whole.finish();
        let mut run: VarCrossBlockArray<2, 3, f64> = VarCrossBlockArray::new();
        for k in 2..4u32 { run.push(&[2 * k, 2 * k + 1], &[X, 8 + 2 * k, 9 + 2 * k]); }
        run.finish();
        run.set_base(2);
        for slot in 2..4usize {
            let dr_a = [1.0 + slot as f64, -0.5];
            let dr_b = [0.4, 0.25, 2.0 - slot as f64];
            whole.block_mut(false, slot).add_residual_cross(&dr_a, &dr_b);
            run.block_mut(true, slot).add_residual_cross(&dr_a, &dr_b);
        }
        assert_eq!(whole.values(2), run.values(0), "slot 2 is the run's first block");
        assert_eq!(whole.values(3), run.values(1));
        assert_eq!(whole.values(3).len(), 4, "two by two live");
    }

    #[test]
    #[should_panic(expected = "form one run")]
    fn a_var_cross_block_refuses_a_gap_in_a_side() {
        let mut arr: VarCrossBlockArray<3, 4, f64> = VarCrossBlockArray::new();
        arr.push(&[0, u32::MAX, 2], &[3, 4, 5, 6]);
    }

    // The variable-width self slab against the fixed-width one: the
    // same index rows and the same writes, read through every route.

    /// The index rows of 5-wide entities: every slot live, fixed at the
    /// front, in the middle, at the back, one live, every slot fixed.
    /// Indices lie in `0..N20` and no two entities share one.
    fn var_self_patterns() -> std::vec::Vec<[u32; 5]> {
        const X: u32 = u32::MAX;
        vec![
            [0, 1, 2, 3, 4],
            [X, X, 5, 6, 7],
            [8, X, 9, 10, X],
            [11, 12, 13, X, X],
            [X, X, 14, X, X],
            [X, X, X, X, X],
            [15, 16, 17, 18, 19],
        ]
    }

    /// Three residuals into entity `k` of both slabs: the plain write on
    /// both, then the plain write on the full slab against the `_at`
    /// write on the variable one, with and without a loss weight.
    fn var_self_write<T: crate::utils::Float>(
        full: &mut SelfBlockArray<5, 15, T>, var: &mut VarSelfBlockArray<5, T>, k: usize,
    ) {
        let c = |v: f64| T::from(v).unwrap();
        let s = k as f64;
        let r = c(0.7 - 0.1 * s);
        let dr = [c(1.5 + s), c(-0.5), c(0.25 * s), c(2.0), c(-1.25)];
        full.add_residual(false, k, r, &dr);
        var.add_residual(false, k, r, &dr);
        let w = c(0.3);
        full.add_residual_with_loss(false, k, w, r, &[c(0.0), c(-0.5), c(0.0), c(0.0), c(3.0)]);
        var.add_residual_with_loss_at(false, k, w, r, &[c(-0.5), c(3.0)], &[1, 4]);
        full.add_residual(false, k, r, &[c(1.25), c(0.0), c(-2.0), c(0.0), c(0.0)]);
        var.add_residual_at(false, k, r, &[c(1.25), c(-2.0)], &[0, 2]);
    }

    fn var_self_pair<T: crate::utils::Float>() -> (SelfBlockArray<5, 15, T>, VarSelfBlockArray<5, T>) {
        let mut full = SelfBlockArray::new();
        let mut var = VarSelfBlockArray::new();
        let patterns = var_self_patterns();
        for (e, idx) in patterns.iter().enumerate() {
            full.push(e as u32, idx);
            var.push(e as u32, idx);
        }
        full.finish();
        var.finish();
        for k in 0..patterns.len() {
            var_self_write(&mut full, &mut var, k);
        }
        (full, var)
    }

    #[test]
    fn a_var_self_slab_stores_the_live_triangles() {
        let (full, var) = var_self_pair::<f64>();
        const X: u32 = u32::MAX;
        let extents = [(0, 5), (5, 3), (8, 3), (11, 3), (14, 1), (X, 0), (15, 5)];
        for (k, e) in extents.iter().enumerate() {
            assert_eq!(var.extent(k), *e, "entity {}", k);
        }
        // A width w takes w (w + 3) / 2 values: the triangle and the stash.
        assert_eq!(var.data.len(), 20 + 9 + 9 + 9 + 2 + 0 + 20);
        assert_eq!(&var.meta[2].live[..3], &[0, 2, 3]);
        assert_eq!(var.meta[2].pos, [0, VAR_NO_POS, 1, 2, VAR_NO_POS]);
        assert!(var.footprint().bytes < full.footprint().bytes);
        assert_eq!(var.footprint().self_blocks, 7);
        assert_eq!(var.len(), full.len());
        // Entity 2's stash is the full slab's at its live slots.
        let g = &var.values(2)[6..9];
        let gf = &full.data[2 * 20 + 15..2 * 20 + 20];
        assert_eq!(g, &[gf[0], gf[2], gf[3]]);
        let (mut cells, mut expected) = (std::vec::Vec::new(), std::vec::Vec::new());
        var.collect_hessian_cells(&mut cells);
        full.collect_hessian_cells(&mut expected);
        assert_eq!(cells, expected);
        let (mut spans, mut spans_full) = (std::vec::Vec::new(), std::vec::Vec::new());
        for k in 0..7 {
            var.collect_param_block(k, &mut spans);
            full.collect_param_block(k, &mut spans_full);
        }
        assert_eq!(spans, spans_full);
        // The whole-model bytes count an entity once over several slabs.
        let twice = VarSelfBlockArray::<5, f64>::whole_value_bytes([&var, &var].into_iter());
        assert_eq!(twice, var.value_bytes());
    }

    // Inspect the local sum for a full row, before flush drops the fixed
    // positions. Small masked writes use the straight-line kernel.
    #[test]
    fn variable_self_sum_only_updates_live_entries() {
        const X: u32 = u32::MAX;
        let mut blocks = VarSelfBlockArray::<8, f32>::new();
        blocks.push(0, &[X, 0, X, 1, X, X, X, X]);
        blocks.push(1, &[X; 8]);
        blocks.push(2, &[X, X, 2, X, X, X, X, X]);
        blocks.finish();
        let mut sum = blocks.sum::<f64, 0>();
        sum.at(&mut blocks, false, 0).add_residual(1., &[9., 2., 9., 3., 9., 9., 9., 9.]);
        assert_eq!(sum.grad.iter().sum::<f64>(), 10.);
        assert_eq!(sum.hessian.iter().flatten().sum::<f64>(), 38.);
        // Position 2 is fixed here, but becomes live at slot 2.
        sum.at(&mut blocks, false, 0).add_residual_at(2., &[f32::NAN, 4.], &[2, 3]);
        assert_eq!(sum.grad[3], 22.);
        assert_eq!(sum.hessian[3][3], 50.);
        sum.at(&mut blocks, false, 1).add_residual(1., &[9.; 8]);
        assert_eq!(sum.hessian.iter().flatten().sum::<f64>(), 0.);
        sum.at(&mut blocks, false, 2).add_residual(2., &[1.; 8]);
        sum.flush(&mut blocks, false);
        assert_eq!(blocks.values(0), &[8., 12., 50., 4., 22.]);
        assert_eq!(blocks.values(2), &[2., 4.]);
    }

    #[test]
    fn variable_cross_sum_only_updates_live_entries() {
        const X: u32 = u32::MAX;
        let mut blocks = VarCrossBlockArray::<4, 16, f32>::new();
        blocks.set_base(7);
        let mut b = [X; 16];
        (b[2], b[4]) = (1, 2);
        blocks.push(&[X, 0, X, X], &b);
        blocks.push(&[0, 1, 2, 3], &[X; 16]);
        blocks.push(&[0, 1, 2, 3], &std::array::from_fn(|i| i as u32 + 4));
        blocks.finish();
        let mut sum = blocks.sum::<f64, 0>();
        let mut d = [9.; 16];
        (d[2], d[4]) = (3., 4.);
        sum.at(&mut blocks, true, 7).add_residual_cross(&[9., 2., 9., 9.], &d);
        assert_eq!(sum.hessian.iter().flatten().sum::<f64>(), 28.);
        sum.at(&mut blocks, true, 7).add_residual_cross_with_loss_at(
            0.5, &[2., f32::NAN], &[1, 2], &[f32::NAN, 1.], &[0, 4]);
        assert_eq!(sum.hessian[1][4], 18.);
        sum.at(&mut blocks, true, 8).add_residual_cross(&[9.; 4], &[9.; 16]);
        assert_eq!(sum.hessian.iter().flatten().sum::<f64>(), 0.);
        sum.at(&mut blocks, true, 9).add_residual_cross(&[1.; 4], &[2.; 16]);
        sum.flush(&mut blocks, true);
        assert_eq!(blocks.values(0), &[12., 18.]);
        assert_eq!(blocks.values(2), &[4.; 64]);
    }

    #[test]
    fn cross_sum_with_one_dense_axis_clears_only_declared_positions() {
        let mut blocks = VarCrossBlockArray::<16, 16, f32>::new();
        let mut a = [u32::MAX; 16];
        a[15] = 0;
        blocks.push(&a, &std::array::from_fn(|i| i as u32 + 1));
        blocks.finish();
        // A sum with no explicit masks defaults to the full declared rectangle.
        let mut sum = blocks.sum::<f32, 64>();
        for _ in 0..65 {
            sum.at(&mut blocks, false, 0).add_residual_cross(&[1.; 16], &[3.; 16]);
        }
        sum.flush(&mut blocks, false);
        assert_eq!(blocks.values(0), &[390.; 16]);
    }

    #[test]
    fn cross_sums_keep_the_last_position_at_and_beyond_the_mask_width() {
        fn check<const N: usize>() {
            let mut blocks = VarCrossBlockArray::<N, 2, f32>::new();
            let mut a = [u32::MAX; N];
            a[N - 1] = 0;
            blocks.push(&a, &[u32::MAX, 1]);
            blocks.finish();
            let mut sum = blocks.sum::<f32, 64>();
            sum.positions(SumSide::full::<N>(), 3);
            for _ in 0..65 {
                sum.at(&mut blocks, false, 0).add_residual_cross(&[2.; N], &[3., 4.]);
            }
            sum.flush(&mut blocks, false);
            assert_eq!(blocks.values(0), &[1040.]);
        }
        check::<64>();
        check::<65>();
    }

    #[test]
    fn masked_sums_use_the_intersection_and_reset_for_each_slot() {
        const X: u32 = u32::MAX;
        let mut a = [X; 16];
        let mut b = [X; 16];
        (a[1], a[14]) = (0, 1);
        (b[3], b[13]) = (2, 3);
        let mut own = VarSelfBlockArray::<16, f32, GradWideKahan>::new();
        own.map_resize(5);
        own.push_at(4, 4, &a);
        own.push_at(2, 2, &b);
        own.finish();
        let mut cross = VarCrossBlockArray::<16, 16, f32>::new();
        cross.push(&a, &b);
        cross.push(&b, &a);
        cross.finish();
        let mut s = own.sum::<f32, 64>();
        let mut c = cross.sum::<f32, 64>();
        let at = [0, 1, 3, 4, 5, 6, 7, 9, 10, 11, 13, 14];
        let d = [99., 1., 3., 99., 99., 99., 99., 99., 99., 99., 4., 2.];
        for _ in 0..65 {
            s.at(&mut own, true, 4).add_residual_with_loss_at(0.5, 1., &d, &at);
            c.at(&mut cross, false, 0).add_residual_cross_with_loss_at(0.5, &d, &at, &d, &at);
        }
        // Only the 65th contribution is still in the local sums.
        assert_eq!(s.hessian.iter().flatten().sum::<f32>(), 7.);
        assert_eq!(c.hessian.iter().flatten().sum::<f32>(), 21.);
        s.at(&mut own, true, 2).add_residual_at(1., &[2., 1.], &[3, 13]);
        c.at(&mut cross, false, 1).add_residual_cross_at(&[2.], &[3], &[3.], &[14]);
        s.at(&mut own, true, 4).add_residual_at(1., &[1.], &[14]);
        c.at(&mut cross, false, 0).add_residual_cross_at(&[1.], &[1], &[1.], &[13]);
        s.flush(&mut own, true);
        c.flush(&mut cross, false);
        assert_eq!(&own.values(0)[..3], &[65., 130., 262.]);
        assert_eq!(&own.values(1)[..3], &[8., 4., 2.]);
        let mut grad = [0.0f32; 4];
        own.scatter_grad(&mut grad);
        assert_eq!(grad, [65., 132., 4., 2.]);
        assert_eq!(cross.values(0), &[195., 262., 390., 520.]);
        assert_eq!(cross.values(1), &[0., 12., 0., 0.]);
    }

    /// Two products that differ by one round to the same f32. The first
    /// entry tests r * dr, the second tests the loss weight times r.
    #[test]
    fn wide_gradient_products_in_full_and_masked_writes() {
        fn check<P: GradPolicy<f32>>() {
            let mut full = SelfBlockArray::<3, 6, f32, P>::new();
            let mut var = VarSelfBlockArray::<3, f32, P>::new();
            let indices = [0, u32::MAX, 1];
            full.push(0, &indices);
            var.push(0, &indices);
            full.finish();
            var.finish();
            for (r, d) in [(4097.0, 4097.0), (-4098.0, 4096.0)] {
                let w = d / 8192.0;
                full.add_residual(false, 0, r, &[d, 0.0, 0.0]);
                var.add_residual(false, 0, r, &[d, 0.0, 0.0]);
                full.add_residual_with_loss_at(false, 0, w, r, &[4096.0], &[2]);
                var.add_residual_with_loss_at(false, 0, w, r, &[4096.0], &[2]);
            }
            let (mut g, mut gv) = ([0.0f32; 2], [0.0f32; 2]);
            full.scatter_grad(&mut g);
            var.scatter_grad(&mut gv);
            // 4097 * 4097 - 4098 * 4096 = 1. The loss halves the gradient.
            assert_eq!(g, [2.0, 1.0]);
            assert_eq!(gv, g);
        }
        check::<GradWide>();
        check::<GradWideKahan>();
        check::<GradWide<crate::df32>>();
    }

    fn var_self_matches_the_full_slab<T: crate::utils::Float>() {
        let (full, var) = var_self_pair::<T>();
        let n = N20;
        let (mut gf, mut gv) = (vec![T::zero(); n], vec![T::zero(); n]);
        full.scatter_grad(&mut gf);
        var.scatter_grad(&mut gv);
        assert_eq!(gf, gv);
        let (mut hf, mut hv) = (vec![T::zero(); n * n], vec![T::zero(); n * n]);
        full.accumulate_hessian(&mut hf);
        var.accumulate_hessian(&mut hv);
        assert_eq!(hf, hv);
        let kd = n - 1;
        let (mut bf, mut bv) = (vec![T::zero(); (kd + 1) * n], vec![T::zero(); (kd + 1) * n]);
        full.accumulate_hessian_band(&mut bf, kd).unwrap();
        var.accumulate_hessian_band(&mut bv, kd).unwrap();
        assert_eq!(bf, bv);
        assert!(var.accumulate_hessian_band(&mut bv, 1).is_err(), "a pair outside the band");
        let mut cf = crate::simple_lm::CooMatrix::<T>::new(n);
        let mut cv = crate::simple_lm::CooMatrix::<T>::new(n);
        full.accumulate_hessian_sparse(&mut cf);
        var.accumulate_hessian_sparse(&mut cv);
        assert_eq!((&cf.rows, &cf.cols, &cf.vals), (&cv.rows, &cv.cols, &cv.vals));
        let mut df = cf.to_csc().unwrap();
        let mut dv = cv.to_csc().unwrap();
        df.vals.fill(T::zero());
        dv.vals.fill(T::zero());
        full.accumulate_hessian_sparse_direct(&mut df);
        var.accumulate_hessian_sparse_direct(&mut dv);
        assert_eq!(df.vals, dv.vals);
        let mut scalar = |i: u32, j: u32| i as usize * n + j as usize;
        let (mut sf, mut sv) = (PositionStream::new(), PositionStream::new());
        full.bind_hessian_positions(&mut HessianBinder::Scalar(&mut scalar), &mut sf, 0, 0);
        var.bind_hessian_positions(&mut HessianBinder::Scalar(&mut scalar), &mut sv, 0, 0);
        assert_eq!(sf.positions(), sv.positions());
        let (mut mf, mut mv) = (vec![T::zero(); n * n], vec![T::zero(); n * n]);
        let (mut kf, mut kv) = (0usize, 0usize);
        full.accumulate_hessian_sparse_indexed(&mut mf, sf.positions(), &mut kf);
        var.accumulate_hessian_sparse_indexed(&mut mv, sv.positions(), &mut kv);
        assert_eq!(kv, kf);
        assert_eq!(mf, mv);
    }

    #[test]
    fn a_var_self_slab_matches_the_full_slab_on_every_route() {
        var_self_matches_the_full_slab::<f64>();
        var_self_matches_the_full_slab::<f32>();
    }

    struct FullSelfOnly(SelfBlockArray<5, 15, f64>);
    struct VarSelfOnly(VarSelfBlockArray<5, f64>);

    impl TileSource for FullSelfOnly {
        fn assign_block<F: crate::utils::Float>(&self, _array: u8, index: u32, vals: &mut [F], base: usize, stride: usize) {
            self.0.assign_block(index as usize, vals, base, stride);
        }
        fn add_block<F: crate::utils::Float>(&self, _array: u8, index: u32, vals: &mut [F], base: usize, stride: usize) {
            self.0.add_block(index as usize, vals, base, stride);
        }
    }

    impl TileSource for VarSelfOnly {
        fn assign_block<F: crate::utils::Float>(&self, _array: u8, index: u32, vals: &mut [F], base: usize, stride: usize) {
            self.0.assign_block(index as usize, vals, base, stride);
        }
        fn add_block<F: crate::utils::Float>(&self, _array: u8, index: u32, vals: &mut [F], base: usize, stride: usize) {
            self.0.add_block(index as usize, vals, base, stride);
        }
    }

    /// The tiled scatter of the variable slab leaves what the full
    /// slab's leaves: each live triangle over its tile, the tile's lower
    /// triangle cleared, the buffer's garbage everywhere else.
    #[test]
    fn a_var_self_slab_scatters_its_tiles_like_the_full_one() {
        let (full, var) = var_self_pair::<f64>();
        let (mut sf, mut sv) = (PositionStream::new(), PositionStream::new());
        full.bind_hessian_positions(&mut HessianBinder::Tiled(&mut dense_tiles_20), &mut sf, 0, 0);
        var.bind_hessian_positions(&mut HessianBinder::Tiled(&mut dense_tiles_20), &mut sv, 0, 0);
        assert_eq!(sf.tiles(), 6, "the all-fixed entity binds no tile");
        assert_eq!(sv.tiles(), sf.tiles());
        sf.finish(1);
        sv.finish(1);
        let (mut vf, mut vv) = (vec![9.0; N20 * N20], vec![9.0; N20 * N20]);
        scatter_tiles(&[FullSelfOnly(full)], &sf, &mut vf);
        scatter_tiles(&[VarSelfOnly(var)], &sv, &mut vv);
        assert_eq!(vf, vv);
        // Column-major: cell (row 9, column 8) of entity 2's tile is its
        // lower triangle, (row 8, column 9) its upper.
        assert_eq!(vv[8 * N20 + 9], 0.0, "entity 2's tile: the lower triangle is cleared");
        assert_ne!(vv[9 * N20 + 8], 9.0, "and its upper triangle written");
    }

    /// A slab holding some of the entities, addressed through its map,
    /// accumulates what the whole slab does for those it holds, with a
    /// fixed slot among them.
    #[test]
    fn a_mapped_var_self_slab_matches_the_whole_one() {
        const X: u32 = u32::MAX;
        let rows_of = |e: u32| -> [u32; 3] {
            if e == 1 { [3, X, 4] } else { [3 * e, 3 * e + 1, 3 * e + 2] }
        };
        let mut whole: VarSelfBlockArray<3, f64> = VarSelfBlockArray::new();
        for e in 0..4u32 { whole.push(e, &rows_of(e)); }
        whole.finish();
        let mut part: VarSelfBlockArray<3, f64> = VarSelfBlockArray::new();
        part.map_resize(4);
        part.push_at(3, 3, &rows_of(3));
        part.push_at(1, 1, &rows_of(1));
        part.finish();
        assert_eq!(part.slab_of(true, 3), 0);
        assert_eq!(part.slab_of(true, 1), 1);
        assert!(part.holds(1) && !part.holds(2));
        let rows = [(1usize, 0.5, [1.0, -0.25, 0.75]), (3, -0.4, [0.2, 1.5, -0.6]),
                    (1, 0.9, [-1.0, 0.3, 0.1])];
        for (slot, r, dr) in rows {
            whole.add_residual(false, slot, r, &dr);
            part.add_residual(true, slot, r, &dr);
        }
        for (slot, r, dr) in rows {
            whole.add_residual_with_loss(false, slot, 0.25, r, &dr);
            part.add_residual_with_loss(true, slot, 0.25, r, &dr);
        }
        let n = 12;
        let (mut a, mut b) = (vec![0.0; n * n], vec![0.0; n * n]);
        whole.accumulate_hessian(&mut a);
        part.accumulate_hessian(&mut b);
        assert_eq!(a, b, "the mapped slab's Hessian must be the whole one's");
        let (mut ga, mut gb) = (vec![0.0; n], vec![0.0; n]);
        whole.scatter_grad(&mut ga);
        part.scatter_grad(&mut gb);
        assert_eq!(ga, gb, "and its gradient too");
        assert_eq!(whole.extent(1), (3, 2));
        assert_eq!(VarSelfBlockArray::<3, f64>::whole_value_bytes([&whole, &part].into_iter()),
            whole.value_bytes(), "the whole counts each entity once");
    }

    #[test]
    #[should_panic(expected = "form one run")]
    fn a_var_self_block_refuses_a_gap() {
        let mut arr: VarSelfBlockArray<3, f64> = VarSelfBlockArray::new();
        arr.push(0, &[0, u32::MAX, 2]);
    }
}
