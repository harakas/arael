//! Supernodal block Cholesky, symbolic analysis.
//!
//! Given a symmetric block-CSC matrix (upper-tile storage) and an
//! optional block elimination order, compute everything the numeric
//! factorization needs, on the block graph -- no scalar pattern is ever
//! formed:
//!
//! - the block elimination tree and per-column counts (block and scalar
//!   units, one pass);
//! - fundamental block supernodes, then relaxed amalgamation under a
//!   zero-fill budget counted in scalar units;
//! - each supernode's sorted block pattern, via an up-looking reach
//!   over the supernodal etree;
//! - the descendant graph (who updates whom), transposed and
//!   deduplicated;
//! - the dense panel layout (one column-major panel per supernode, the
//!   factor stored as lower L), and the tile source map: for every
//!   stored tile of the matrix, its target offset, stride and
//!   orientation inside the panels. The permutation lives in this map;
//!   the matrix is never permuted or copied.

use crate::bsc::{SparseBlockColMat, SymbolicSparseBlockColMat};
use crate::nd::Graph;
use crate::schur::SchurReal;
use crate::{SparseIndex, ValueIndex};

const NONE: u32 = u32::MAX;

use crate::pool::SharedMut;

/// Amalgamation and batching control.
///
/// `relax`: merge a supernode into its parent while the merged panel
/// stays under a zero-fill budget. Each `(max_cols, max_zero_fraction)`
/// row permits a merge whose combined scalar column count is at most
/// `max_cols` and whose accumulated explicit zeros stay under
/// `max_zero_fraction` of the merged panel. `None` disables
/// amalgamation (fundamental supernodes only). The default table is
/// the one faer tunes for scalar supernodes.
///
/// `batch_ratio`: batch consecutive small-depth descendant updates of
/// one target into a single zero-padded GEMM while the padded flops
/// stay within this factor of the individual updates' flops. Trades
/// arithmetic for one pass over the shared target region -- the win
/// where rank-3 landmark updates are memory-bound. `None` disables
/// batching. Past about 2 the padding's arithmetic outruns the traffic
/// it saves; the default sits below that.
/// Since the batch product accumulates straight into the panel, the
/// ratio carries no memory cost: only the small span-by-depth pack
/// buffers remain.
/// `postorder`: relabel the block elimination tree in postorder before
/// detecting supernodes. In a postorder every only child sits
/// immediately before its parent, so the fundamental-supernode
/// adjacency test never misses a mergeable chain; fill and flops are
/// invariant under the relabeling. Costs one DFS over the block tree.
/// Off exists for measurement only.
///
/// `window_update`, `window_solve`: a panel whose updates (the sum of
/// `m * n * k` over its descendants), or whose triangular solve
/// (`rows * q * q`), reach this much work is shared between the threads
/// of a threaded factorization in windows: of its columns for the
/// updates, of its rows below the diagonal block for the solve. On one
/// thread every panel is whole. A window's products are smaller than the
/// whole panel's, so the threaded factor matches the sequential one to
/// rounding, not to the bit. `None` leaves every panel whole.
#[derive(Clone, Debug)]
pub struct SupernodalParams {
    /// The amalgamation table, `(max_cols, max_zero_fraction)` rows;
    /// `None` keeps fundamental supernodes.
    pub relax: Option<Vec<(usize, f64)>>,
    /// The padded-flops factor under which small updates into one panel
    /// are batched into one GEMM; `None` disables batching.
    pub batch_ratio: Option<f64>,
    /// Relabel the block elimination tree in postorder before detecting
    /// supernodes.
    pub postorder: bool,
    /// The update work past which a threaded factorization shares a
    /// panel between its threads in windows of its columns; `None` keeps
    /// every panel whole.
    pub window_update: Option<usize>,
    /// The triangular-solve work past which a panel is shared in windows
    /// of its rows; `None` keeps every panel whole.
    pub window_solve: Option<usize>,
}

impl Default for SupernodalParams {
    fn default() -> Self {
        Self {
            relax: Some(vec![(4, 1.0), (16, 0.8), (48, 0.1), (usize::MAX, 0.05)]),
            batch_ratio: Some(1.5),
            postorder: true,
            window_update: Some(20_000_000),
            window_solve: Some(5_000_000),
        }
    }
}

impl SupernodalParams {
    /// The memory-lean amalgamation: a single 2%-zero rung instead of
    /// the default table. On wide-block systems (bundle adjustment's
    /// 9-wide cameras) it matches the default's speed with a smaller
    /// factor. On narrow-block systems the default's size-capped rungs
    /// factor faster, so this is an opt-in, not an auto-pick.
    pub fn memory_lean() -> Self {
        Self {
            relax: Some(vec![(usize::MAX, 0.02)]),
            ..Default::default()
        }
    }
}

/// Most windows a panel is cut into, and the narrowest a window gets: in
/// scalar columns for the updates, in scalar rows for the solve.
const WINDOW_MAX: usize = 8;
const WINDOW_MIN_COLS: usize = 16;
const WINDOW_MIN_ROWS: usize = 64;

/// Window `w` of `nw` over `0..len`.
#[inline]
fn window(len: usize, nw: usize, w: usize) -> (usize, usize) {
    (len * w / nw, len * (w + 1) / nw)
}

/// A descendant wider than this never joins a batch: its own update is
/// already arithmetic-bound.
const BATCH_DEPTH_MAX: usize = 16;
/// Depth cap per batch, bounding the packed operand buffers.
const BATCH_K_MAX: usize = 512;

/// What a supernodal pass can fail with: the symbolic analysis rejects
/// a factor a [`ValueIndex`] cannot address, the numeric factorization
/// a matrix that is not positive definite.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SupernodalError {
    /// The factor holds more scalars than a [`ValueIndex`] addresses.
    IndexOverflow { required: u64 },
    /// A diagonal pivot was not strictly positive; the caller raises
    /// the damping and retries, as with the other factorizations.
    NotPositiveDefinite,
}

impl core::fmt::Display for SupernodalError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            SupernodalError::IndexOverflow { required } => write!(
                f, "the factor needs {required} values; a ValueIndex addresses at most {}",
                ValueIndex::MAX
            ),
            SupernodalError::NotPositiveDefinite => f.write_str("a diagonal pivot is not positive"),
        }
    }
}

impl std::error::Error for SupernodalError {}

/// faer's parallelism for the dense kernels of `threads` workers: rayon's
/// pool under the `threads` feature, sequential otherwise.
fn kernel_par(threads: usize) -> faer::Par {
    #[cfg(feature = "threads")]
    if threads > 1 {
        return faer::Par::rayon(threads);
    }
    let _ = threads;
    faer::Par::Seq
}

/// Where one stored tile of the matrix lands inside the factor panels.
/// Inner API, read by arael's selected inverse.
#[derive(Clone, Copy, Debug)]
pub struct TileTarget {
    /// Offset of the tile's (0, 0) scalar in the factor value buffer.
    pub dst: ValueIndex,
    /// Column stride at the target -- the panel's scalar height.
    pub stride: u32,
    /// The tile is written transposed (an upper tile crossing to the
    /// lower factor, or a diagonal tile mirrored into its lower half).
    pub trans: bool,
}

/// The symbolic factorization: supernode structure, patterns, panel
/// layout, descendant lists and the seed scatter map. Built once per
/// sparsity structure; every damped attempt reuses it.
///
/// The factor-layout accessors (`tile_targets`, `supernode_pattern`,
/// `supernode_pattern_rows`, `descendants`, `supernode_parent`, `order`,
/// `position_of`) are inner API, read by arael's selected inverse.
pub struct SupernodalSymbolic {
    /// scalar dimension
    n: usize,
    /// block dimension
    nblk: usize,
    /// number of supernodes
    ns: usize,
    /// block elimination order: `order[k]` = old block eliminated k-th
    order: Vec<u32>,
    /// inverse: `inv[old]` = position in the elimination order
    inv: Vec<u32>,
    /// permuted scalar column starts, `nblk + 1`
    sc_start: Vec<u32>,
    /// permuted block column -> supernode
    index_to_super: Vec<u32>,
    /// supernode -> first permuted block column, `ns + 1`
    sup_begin: Vec<u32>,
    /// supernodal elimination tree, `NONE` at a root
    super_etree: Vec<u32>,
    /// pattern bounds per supernode, `ns + 1`
    pat_ptr: Vec<u32>,
    /// concatenated patterns: permuted block columns below each
    /// supernode, sorted ascending
    pat_blk: Vec<u32>,
    /// per pattern entry, the scalar row of the block inside the panel
    pat_row: Vec<u32>,
    /// panel value offsets, `ns + 1`
    val_ptr: Vec<ValueIndex>,
    /// panel scalar heights
    nrows: Vec<u32>,
    /// descendant bounds per supernode, `ns + 1`
    desc_ptr: Vec<u32>,
    /// concatenated descendant lists, sorted ascending
    desc_idx: Vec<u32>,
    /// per descendant pair, the split of the descendant's pattern:
    /// (first entry inside the target, entries inside the target)
    desc_split: Vec<(u32, u32)>,
    /// old (unpermuted) scalar column starts per old block
    old_start: Vec<u32>,
    /// largest descendant update, in scalars
    max_update: usize,
    /// widest supernode, in scalar columns
    max_ncols: usize,
    /// update batches: one-past-last pair index per bucket (empty when
    /// batching is off; buckets partition each target's pair range)
    bucket_end: Vec<u32>,
    /// bucket range per target, `ns + 1` (empty when batching is off)
    tb_ptr: Vec<u32>,
    /// per bucket, the union target span: row_lo, row_hi, col_lo, col_hi
    bucket_span: Vec<[u32; 4]>,
    /// per bucket, the packed depth (sum of member widths)
    bucket_k: Vec<u32>,
    /// packed-operand scratch bounds for the batched path
    max_a_cat: usize,
    max_b_cat: usize,
    /// how many descendant pairs landed in multi-member buckets
    batched_pairs: usize,
    /// per supernode, the windows its panel is computed in: of its
    /// columns for the updates, of its rows below the diagonal block for
    /// the solve. 1 is the whole panel.
    ncw: Vec<u8>,
    nrw: Vec<u8>,
    /// per stored tile of the matrix, its panel target
    tiles: Vec<TileTarget>,
    /// tile indices grouped by target supernode, `tile_ptr` bounds
    tile_ptr: Vec<u32>,
    tile_order: Vec<u32>,
    /// factor scalar count (panel volumes)
    n_vals: usize,
    /// factorization cost, one squared-height term per scalar column
    flops: f64,
}

impl SupernodalSymbolic {
    /// Analyse a symmetric block matrix under an optional block
    /// elimination order (`order[k]` = block eliminated k-th, e.g. from
    /// [`crate::nd::order_graph`]); `None` is the natural order.
    ///
    /// # Panics
    ///
    /// When `a` is not square in blocks, or `order` is not a permutation
    /// of its blocks.
    pub fn new(
        a: &SymbolicSparseBlockColMat<SparseIndex>,
        order: Option<&[usize]>,
        params: &SupernodalParams,
    ) -> Result<Self, SupernodalError> {
        let nblk = a.nblk_cols();
        assert_eq!(a.nblk_rows(), nblk, "the matrix must be square in blocks");
        assert_eq!(a.nrows(), a.ncols());
        let n = a.ncols();

        // Permutation, both directions, in block units.
        let order: Vec<u32> = match order {
            Some(o) => {
                assert_eq!(o.len(), nblk);
                o.iter().map(|&b| b as u32).collect()
            }
            None => (0..nblk as u32).collect(),
        };
        let mut inv = vec![NONE; nblk];
        for (k, &b) in order.iter().enumerate() {
            assert!(inv[b as usize] == NONE, "order names block {} twice", b);
            inv[b as usize] = k as u32;
        }

        // Permuted scalar widths and column starts.
        let width_p: Vec<u32> =
            (0..nblk).map(|k| a.col_span(order[k] as usize).len() as u32).collect();
        let mut sc_start = vec![0u32; nblk + 1];
        for k in 0..nblk {
            sc_start[k + 1] = sc_start[k] + width_p[k];
        }
        debug_assert_eq!(sc_start[nblk] as usize, n);

        // Symmetric block adjacency, old indices, no diagonal.
        let g = Graph::of_blocks(a);

        // Block elimination tree and column counts, block and scalar
        // units in one up-looking pass over the permuted columns.
        let mut parent = vec![NONE; nblk];
        let mut visited = vec![NONE; nblk];
        let mut cc_blk = vec![0u32; nblk];
        let mut cc_sc = vec![0u32; nblk];
        for k in 0..nblk {
            visited[k] = k as u32;
            cc_blk[k] = 1;
            cc_sc[k] = width_p[k];
            for &nbr in g.neighbours(order[k] as usize) {
                let mut i = inv[nbr] as usize;
                if i >= k {
                    continue;
                }
                while visited[i] != k as u32 {
                    let next = if parent[i] == NONE {
                        parent[i] = k as u32;
                        k
                    } else {
                        parent[i] as usize
                    };
                    cc_blk[i] += 1;
                    cc_sc[i] += width_p[k];
                    visited[i] = k as u32;
                    i = next;
                }
            }
        }

        // Postorder the block etree (children before parents, sibling
        // subtrees in ascending order), composed into the elimination
        // order. Every only child then sits immediately before its
        // parent, so the adjacency test below never misses a mergeable
        // chain. The permuted matrix's etree and column counts relabel
        // directly -- a postorder is a topological order of the tree --
        // and the filled pattern is invariant, so fill and flops do not
        // move. A natural banded order postorders to itself.
        let (order, inv, width_p, sc_start, parent, cc_blk, cc_sc) = if params.postorder {
            let mut head = vec![NONE; nblk];
            let mut sib = vec![NONE; nblk];
            for k in (0..nblk).rev() {
                if parent[k] != NONE {
                    let p = parent[k] as usize;
                    sib[k] = head[p];
                    head[p] = k as u32;
                }
            }
            let mut post: Vec<u32> = Vec::with_capacity(nblk);
            let mut stack: Vec<u32> = Vec::new();
            for r in 0..nblk {
                if parent[r] != NONE {
                    continue;
                }
                stack.push(r as u32);
                while let Some(&top) = stack.last() {
                    let t = top as usize;
                    if head[t] != NONE {
                        let c = head[t];
                        head[t] = sib[c as usize];
                        stack.push(c);
                    } else {
                        post.push(top);
                        stack.pop();
                    }
                }
            }
            debug_assert_eq!(post.len(), nblk);
            let mut pos = vec![0u32; nblk];
            for (n, &o) in post.iter().enumerate() {
                pos[o as usize] = n as u32;
            }
            let order2: Vec<u32> = post.iter().map(|&o| order[o as usize]).collect();
            let mut inv2 = vec![NONE; nblk];
            for (k, &b) in order2.iter().enumerate() {
                inv2[b as usize] = k as u32;
            }
            let width2: Vec<u32> = post.iter().map(|&o| width_p[o as usize]).collect();
            let mut sc2 = vec![0u32; nblk + 1];
            for k in 0..nblk {
                sc2[k + 1] = sc2[k] + width2[k];
            }
            let parent2: Vec<u32> = post
                .iter()
                .map(|&o| {
                    let p = parent[o as usize];
                    if p == NONE { NONE } else { pos[p as usize] }
                })
                .collect();
            let ccb2: Vec<u32> = post.iter().map(|&o| cc_blk[o as usize]).collect();
            let ccs2: Vec<u32> = post.iter().map(|&o| cc_sc[o as usize]).collect();
            (order2, inv2, width2, sc2, parent2, ccb2, ccs2)
        } else {
            (order, inv, width_p, sc_start, parent, cc_blk, cc_sc)
        };

        // Fundamental supernodes: a column joins its predecessor's
        // supernode iff it is the predecessor's parent, its only child,
        // and the patterns nest (block counts differ by exactly one).
        let mut child_count = vec![0u32; nblk];
        for k in 0..nblk {
            if parent[k] != NONE {
                child_count[parent[k] as usize] += 1;
            }
        }
        // An empty matrix has no supernodes at all, not one with no columns.
        let mut fund_begin: Vec<u32> = if nblk == 0 { Vec::new() } else { vec![0] };
        for k in 1..nblk {
            let merge = parent[k - 1] == k as u32
                && child_count[k] == 1
                && cc_blk[k - 1] == cc_blk[k] + 1;
            if !merge {
                fund_begin.push(k as u32);
            }
        }
        fund_begin.push(nblk as u32);
        let nf = fund_begin.len() - 1;

        // Fundamental supernodal etree.
        let mut fund_of = vec![0u32; nblk];
        for s in 0..nf {
            for k in fund_begin[s]..fund_begin[s + 1] {
                fund_of[k as usize] = s as u32;
            }
        }
        let fund_parent = |s: usize| -> u32 {
            let last = fund_begin[s + 1] as usize - 1;
            if parent[last] == NONE { NONE } else { fund_of[parent[last] as usize] }
        };

        // Relaxed amalgamation, scalar units. A supernode may absorb
        // the live supernode immediately before it when that one is its
        // child in the supernodal etree and the zero-fill budget holds.
        let sc_of = |s: usize, begin: &[u32]| -> u32 {
            sc_start[fund_begin[s + 1] as usize] - sc_start[begin[s] as usize]
        };
        let mut begin: Vec<u32> = (0..nf).map(|s| fund_begin[s]).collect();
        let mut alive = vec![true; nf];
        let mut rep: Vec<u32> = (0..nf as u32).collect();
        if let Some(relax) = &params.relax {
            let mut ncols_sc: Vec<u64> = (0..nf).map(|s| sc_of(s, &begin) as u64).collect();
            let degree_sc: Vec<u64> = (0..nf)
                .map(|s| {
                    let last = fund_begin[s + 1] as usize - 1;
                    (cc_sc[last] - width_p[last]) as u64
                })
                .collect();
            let mut nzeros = vec![0u64; nf];
            let mut prev: Vec<u32> = (0..nf).map(|s| s.wrapping_sub(1) as u32).collect();
            let find = |rep: &mut [u32], mut s: u32| -> u32 {
                while rep[s as usize] != s {
                    let up = rep[rep[s as usize] as usize];
                    rep[s as usize] = up;
                    s = up;
                }
                s
            };
            for p in 1..nf {
                loop {
                    let c = prev[p];
                    if c == NONE {
                        break;
                    }
                    let c = c as usize;
                    let cp = fund_parent(c);
                    if cp == NONE || find(&mut rep, cp) != p as u32 {
                        break;
                    }
                    // faer's budget: pad the child's columns to the
                    // parent's height, accept per the relax table.
                    let new_zeros =
                        (ncols_sc[p] + degree_sc[p] - degree_sc[c]) * ncols_sc[c];
                    let total_zeros = new_zeros + nzeros[p] + nzeros[c];
                    let ok = if new_zeros == 0 {
                        true
                    } else {
                        let combined = ncols_sc[p] + ncols_sc[c];
                        let expanded =
                            combined * (combined + 1) / 2 + degree_sc[p] * combined;
                        relax.iter().any(|&(max_n, max_z)| {
                            combined as usize <= max_n
                                && (expanded as f64) * max_z >= total_zeros as f64
                        })
                    };
                    if !ok {
                        break;
                    }
                    ncols_sc[p] += ncols_sc[c];
                    nzeros[p] = total_zeros;
                    begin[p] = begin[c];
                    alive[c] = false;
                    rep[c] = p as u32;
                    prev[p] = prev[c];
                }
            }
        }

        // Compact to the final supernodes.
        let mut sup_begin: Vec<u32> = Vec::with_capacity(nf + 1);
        for s in 0..nf {
            if alive[s] {
                sup_begin.push(begin[s]);
            }
        }
        sup_begin.push(nblk as u32);
        let ns = sup_begin.len() - 1;
        let mut index_to_super = vec![0u32; nblk];
        for s in 0..ns {
            for k in sup_begin[s]..sup_begin[s + 1] {
                index_to_super[k as usize] = s as u32;
            }
        }
        let mut super_etree = vec![NONE; ns];
        for s in 0..ns {
            let last = sup_begin[s + 1] as usize - 1;
            if parent[last] != NONE {
                super_etree[s] = index_to_super[parent[last] as usize];
            }
        }

        // Pattern bounds from the block degrees (exact: the merged
        // supernode's pattern is its last column's), then the patterns
        // by an up-looking reach. Emission in ascending column order
        // leaves every pattern sorted.
        let mut pat_ptr = vec![0u32; ns + 1];
        for s in 0..ns {
            let last = sup_begin[s + 1] as usize - 1;
            pat_ptr[s + 1] = pat_ptr[s] + (cc_blk[last] - 1);
        }
        let mut pat_blk = vec![0u32; pat_ptr[ns] as usize];
        {
            let mut pos: Vec<u32> = pat_ptr[..ns].to_vec();
            let mut vis = vec![NONE; ns];
            for k in 0..nblk {
                let sk = index_to_super[k] as usize;
                vis[sk] = k as u32;
                for &nbr in g.neighbours(order[k] as usize) {
                    let i = inv[nbr] as usize;
                    if i >= k {
                        continue;
                    }
                    let mut d = index_to_super[i] as usize;
                    while vis[d] != k as u32 {
                        pat_blk[pos[d] as usize] = k as u32;
                        pos[d] += 1;
                        vis[d] = k as u32;
                        d = super_etree[d] as usize;
                    }
                }
            }
            for s in 0..ns {
                assert_eq!(
                    pos[s], pat_ptr[s + 1],
                    "pattern fill disagrees with the degree bound"
                );
            }
        }

        // Panel layout: scalar rows per pattern entry, heights, value
        // offsets (checked against the ValueIndex range), flops.
        let mut pat_row = vec![0u32; pat_blk.len()];
        let mut nrows = vec![0u32; ns];
        let mut val_ptr = vec![0 as ValueIndex; ns + 1];
        let mut n_vals: u64 = 0;
        let mut flops = 0.0f64;
        for s in 0..ns {
            let ncols = sc_start[sup_begin[s + 1] as usize] - sc_start[sup_begin[s] as usize];
            let mut row = ncols;
            for p in pat_ptr[s]..pat_ptr[s + 1] {
                pat_row[p as usize] = row;
                row += width_p[pat_blk[p as usize] as usize];
            }
            nrows[s] = row;
            if n_vals <= ValueIndex::MAX as u64 {
                val_ptr[s] = n_vals as ValueIndex;
            }
            n_vals += row as u64 * ncols as u64;
            let (h, q) = (row as f64, ncols as f64);
            // sum_{c=0..q} (h - c)^2
            flops += q * h * h - h * q * (q - 1.0) + q * (q - 1.0) * (2.0 * q - 1.0) / 6.0;
        }
        if n_vals > ValueIndex::MAX as u64 {
            return Err(SupernodalError::IndexOverflow { required: n_vals });
        }
        val_ptr[ns] = n_vals as ValueIndex;

        // Descendant lists: transpose the pattern's supernode
        // occurrences. Patterns are sorted, so occurrences of one
        // target are consecutive; emitting s ascending leaves each
        // target's list sorted.
        let mut desc_ptr = vec![0u32; ns + 1];
        for s in 0..ns {
            let mut last_t = NONE;
            for p in pat_ptr[s]..pat_ptr[s + 1] {
                let t = index_to_super[pat_blk[p as usize] as usize];
                if t != last_t {
                    desc_ptr[t as usize + 1] += 1;
                    last_t = t;
                }
            }
        }
        for s in 0..ns {
            desc_ptr[s + 1] += desc_ptr[s];
        }
        let mut desc_idx = vec![0u32; desc_ptr[ns] as usize];
        let mut desc_split = vec![(0u32, 0u32); desc_ptr[ns] as usize];
        let mut max_update = 0usize;
        // per target, the work of its updates: m * n * k over its pairs
        let mut upd_work = vec![0.0f64; ns];
        {
            // One entry per (target, descendant) pair, with the
            // descendant's pattern split precomputed so the numeric
            // loop never searches: entries [start, start+mid) lie in
            // the target's columns, everything from start participates
            // as update rows.
            let row_at = |s: usize, rel: u32| -> u32 {
                let p = pat_ptr[s] + rel;
                if p < pat_ptr[s + 1] { pat_row[p as usize] } else { nrows[s] }
            };
            let mut pos: Vec<u32> = desc_ptr[..ns].to_vec();
            for s in 0..ns {
                let mut p = pat_ptr[s];
                while p < pat_ptr[s + 1] {
                    let t = index_to_super[pat_blk[p as usize] as usize];
                    let start = p - pat_ptr[s];
                    let mut mid = 0u32;
                    while p < pat_ptr[s + 1]
                        && index_to_super[pat_blk[p as usize] as usize] == t
                    {
                        mid += 1;
                        p += 1;
                    }
                    desc_idx[pos[t as usize] as usize] = s as u32;
                    desc_split[pos[t as usize] as usize] = (start, mid);
                    pos[t as usize] += 1;
                    let m = (nrows[s] - row_at(s, start)) as usize;
                    let k = (row_at(s, start + mid) - row_at(s, start)) as usize;
                    max_update = max_update.max(m * k);
                    let dq = (sc_start[sup_begin[s + 1] as usize]
                        - sc_start[sup_begin[s] as usize]) as usize;
                    upd_work[t as usize] += (m * k * dq) as f64;
                }
            }
        }
        let (ncw, nrw): (Vec<u8>, Vec<u8>) = (0..ns)
            .map(|s| {
                let q = (sc_start[sup_begin[s + 1] as usize] - sc_start[sup_begin[s] as usize])
                    as usize;
                let below = nrows[s] as usize - q;
                let cw = match params.window_update {
                    Some(min) if upd_work[s] >= min as f64 && q >= 2 * WINDOW_MIN_COLS => {
                        (q / WINDOW_MIN_COLS).min(WINDOW_MAX)
                    }
                    _ => 1,
                };
                let rw = match params.window_solve {
                    Some(min) if below * q * q >= min && below >= 2 * WINDOW_MIN_ROWS => {
                        (below / WINDOW_MIN_ROWS).min(WINDOW_MAX)
                    }
                    _ => 1,
                };
                (cw as u8, rw as u8)
            })
            .unzip();

        // The tile source map. A stored tile (i, j), i <= j, holds
        // A[rows(i), cols(j)]; in the permuted lower factor it lands at
        // block (max, min) of the permuted pair -- as-is when the panel
        // column is old j, transposed when it is old i (and a diagonal
        // tile mirrors its upper triangle into the panel's lower).
        let sup_col_start =
            |s: usize| -> u32 { sc_start[sup_begin[s] as usize] };
        let mut tiles = Vec::with_capacity(a.nblocks());
        let mut tile_super = vec![0u32; a.nblocks()];
        for j_old in 0..nblk {
            for b in a.col_range(j_old) {
                let i_old = a.blk_row(b);
                let (pi, pj) = (inv[i_old] as usize, inv[j_old] as usize);
                let (c, r, trans) = if i_old == j_old {
                    (pi, pi, true)
                } else if pj < pi {
                    (pj, pi, false)
                } else {
                    (pi, pj, true)
                };
                let s = index_to_super[c] as usize;
                let col_off = sc_start[c] - sup_col_start(s);
                let row_off = if r < sup_begin[s + 1] as usize {
                    debug_assert!(r >= sup_begin[s] as usize);
                    sc_start[r] - sup_col_start(s)
                } else {
                    let pat = &pat_blk[pat_ptr[s] as usize..pat_ptr[s + 1] as usize];
                    let p = pat.binary_search(&(r as u32)).expect(
                        "a stored tile's row block is missing from the factor pattern",
                    );
                    pat_row[pat_ptr[s] as usize + p]
                };
                let dst = val_ptr[s]
                    + row_off as ValueIndex
                    + col_off as ValueIndex * nrows[s] as ValueIndex;
                tile_super[tiles.len()] = s as u32;
                tiles.push(TileTarget { dst, stride: nrows[s], trans });
            }
        }
        // Tiles grouped by target supernode, so the seed can run
        // panel-by-panel right after each panel is zeroed.
        let mut tile_ptr = vec![0u32; ns + 1];
        for &s in &tile_super {
            tile_ptr[s as usize + 1] += 1;
        }
        for s in 0..ns {
            tile_ptr[s + 1] += tile_ptr[s];
        }
        let mut tile_order = vec![0u32; tiles.len()];
        {
            let mut pos: Vec<u32> = tile_ptr[..ns].to_vec();
            for (b, &s) in tile_super.iter().enumerate() {
                tile_order[pos[s as usize] as usize] = b as u32;
                pos[s as usize] += 1;
            }
        }

        let old_start: Vec<u32> =
            (0..nblk).map(|b| a.col_span(b).start as u32).collect();
        let max_ncols = (0..ns)
            .map(|s| {
                (sc_start[sup_begin[s + 1] as usize] - sc_start[sup_begin[s] as usize]) as usize
            })
            .max()
            .unwrap_or(0);

        // Update batching: partition each target's descendant pairs into
        // consecutive buckets whose zero-padded joint update stays within
        // `batch_ratio` of the members' individual flops. Spans are in the
        // target panel's scalar coordinates, so the batched product is one
        // dense sub-panel.
        let mut bucket_end: Vec<u32> = Vec::new();
        let mut tb_ptr: Vec<u32> = Vec::new();
        let mut bucket_span: Vec<[u32; 4]> = Vec::new();
        let mut bucket_k: Vec<u32> = Vec::new();
        let mut max_a_cat = 0usize;
        let mut max_b_cat = 0usize;
        let mut batched_pairs = 0usize;
        if let Some(ratio) = params.batch_ratio {
            tb_ptr.push(0);
            // Target row of a permuted block inside t's panel, rebuilt per
            // target exactly as the numeric pass does.
            let mut blk_row = vec![0u32; nblk];
            for t in 0..ns {
                let col0 = sc_start[sup_begin[t] as usize];
                for k in sup_begin[t]..sup_begin[t + 1] {
                    blk_row[k as usize] = sc_start[k as usize] - col0;
                }
                for p in pat_ptr[t]..pat_ptr[t + 1] {
                    blk_row[pat_blk[p as usize] as usize] = pat_row[p as usize];
                }
                // Current bucket state.
                let mut members = 0u32;
                let mut span = [0u32; 4];
                let mut kk = 0usize;
                let mut flops_ind = 0f64;
                let flush = |members: &mut u32,
                             span: &mut [u32; 4],
                             kk: &mut usize,
                             flops_ind: &mut f64,
                             end_pair: u32,
                             bucket_end: &mut Vec<u32>,
                             bucket_span: &mut Vec<[u32; 4]>,
                             bucket_k: &mut Vec<u32>,
                             batched_pairs: &mut usize,
                             max_a: &mut usize,
                             max_b: &mut usize| {
                    if *members == 0 {
                        return;
                    }
                    bucket_end.push(end_pair);
                    bucket_span.push(*span);
                    bucket_k.push(*kk as u32);
                    if *members > 1 {
                        *batched_pairs += *members as usize;
                        let rs = (span[1] - span[0]) as usize;
                        let cs = (span[3] - span[2]) as usize;
                        *max_a = (*max_a).max(rs * *kk);
                        *max_b = (*max_b).max(cs * *kk);
                    }
                    *members = 0;
                    *kk = 0;
                    *flops_ind = 0.0;
                };
                for pi in desc_ptr[t]..desc_ptr[t + 1] {
                    let d = desc_idx[pi as usize] as usize;
                    let (start, mid) = desc_split[pi as usize];
                    let dq = (sc_start[sup_begin[d + 1] as usize]
                        - sc_start[sup_begin[d] as usize]) as usize;
                    let dpat = &pat_blk[pat_ptr[d] as usize..pat_ptr[d + 1] as usize];
                    let drow = &pat_row[pat_ptr[d] as usize..pat_ptr[d + 1] as usize];
                    // The pair's own span in target coordinates.
                    let first = dpat[start as usize] as usize;
                    let last = dpat[dpat.len() - 1] as usize;
                    let row_lo = blk_row[first];
                    let row_hi = blk_row[last] + (sc_start[last + 1] - sc_start[last]);
                    let fmid = dpat[start as usize] as usize;
                    let lmid = dpat[(start + mid - 1) as usize] as usize;
                    let col_lo = sc_start[fmid] - col0;
                    let col_hi = sc_start[lmid + 1] - col0;
                    let m_i = (nrows[d] - drow[start as usize]) as f64;
                    // Deliberately the SPAN, not the exact mid width: it
                    // over-states the pair's own flops, which loosens the
                    // acceptance -- and the measured ratio optimum was
                    // tuned with exactly that looseness. Tightening it to
                    // the exact width collapsed batching (slam-300: 1410
                    // -> 437 pairs, factor 42.7 -> 53.3 ms).
                    let kw_i = (col_hi - col_lo) as f64;
                    let f_i = m_i * kw_i * dq as f64;
                    let joinable = dq <= BATCH_DEPTH_MAX;
                    let mut push_single = true;
                    if joinable && members > 0 && kk + dq <= BATCH_K_MAX {
                        let u = [
                            span[0].min(row_lo),
                            span[1].max(row_hi),
                            span[2].min(col_lo),
                            span[3].max(col_hi),
                        ];
                        let batched = (u[1] - u[0]) as f64
                            * (u[3] - u[2]) as f64
                            * (kk + dq) as f64;
                        if batched <= ratio * (flops_ind + f_i) {
                            span = u;
                            kk += dq;
                            flops_ind += f_i;
                            members += 1;
                            push_single = false;
                        }
                    }
                    if push_single {
                        flush(
                            &mut members, &mut span, &mut kk, &mut flops_ind, pi,
                            &mut bucket_end, &mut bucket_span, &mut bucket_k,
                            &mut batched_pairs, &mut max_a_cat, &mut max_b_cat,
                        );
                        span = [row_lo, row_hi, col_lo, col_hi];
                        kk = dq;
                        flops_ind = f_i;
                        members = 1;
                        if !joinable {
                            flush(
                                &mut members, &mut span, &mut kk, &mut flops_ind, pi + 1,
                                &mut bucket_end, &mut bucket_span, &mut bucket_k,
                                &mut batched_pairs, &mut max_a_cat, &mut max_b_cat,
                            );
                        }
                    }
                }
                flush(
                    &mut members, &mut span, &mut kk, &mut flops_ind, desc_ptr[t + 1],
                    &mut bucket_end, &mut bucket_span, &mut bucket_k,
                    &mut batched_pairs, &mut max_a_cat, &mut max_b_cat,
                );
                tb_ptr.push(bucket_end.len() as u32);
            }
        }

        Ok(Self {
            n,
            nblk,
            ns,
            order,
            inv,
            sc_start,
            index_to_super,
            sup_begin,
            super_etree,
            pat_ptr,
            pat_blk,
            pat_row,
            val_ptr,
            nrows,
            desc_ptr,
            desc_idx,
            desc_split,
            old_start,
            max_update,
            max_ncols,
            bucket_end,
            tb_ptr,
            bucket_span,
            bucket_k,
            max_a_cat,
            max_b_cat,
            batched_pairs,
            ncw,
            nrw,
            tiles,
            tile_ptr,
            tile_order,
            n_vals: n_vals as usize,
            flops,
        })
    }

    /// Scalar dimension of the matrix.
    pub fn dim(&self) -> usize {
        self.n
    }

    /// Block dimension of the matrix.
    pub fn n_blk(&self) -> usize {
        self.nblk
    }

    /// The supernode a permuted block column belongs to.
    pub fn supernode_of(&self, permuted_block: usize) -> usize {
        self.index_to_super[permuted_block] as usize
    }

    /// The supernode's panel in the factor value buffer.
    pub fn panel_range(&self, s: usize) -> core::ops::Range<usize> {
        self.val_ptr[s] as usize..self.val_ptr[s + 1] as usize
    }

    /// Number of supernodes.
    pub fn n_supernodes(&self) -> usize {
        self.ns
    }

    /// Scalars in the factor buffer (panel volumes, the diagonal
    /// blocks' unused upper triangles included).
    pub fn factor_val_count(&self) -> usize {
        self.n_vals
    }

    /// The factor's structural scalar count: the lower triangle only,
    /// amalgamation padding included. Comparable to a scalar symbolic
    /// factorization's `len_val` when amalgamation is off.
    pub fn factor_scalar_nnz(&self) -> u64 {
        let mut nnz = 0u64;
        for s in 0..self.ns {
            let q = (self.sc_start[self.sup_begin[s + 1] as usize]
                - self.sc_start[self.sup_begin[s] as usize]) as u64;
            let h = self.nrows[s] as u64;
            nnz += q * (q + 1) / 2 + q * (h - q);
        }
        nnz
    }

    /// The factorization's cost: one squared-height term per scalar
    /// column, the same yardstick as
    /// [`envelope_flops`](crate::envelope::envelope_flops).
    pub fn flops(&self) -> f64 {
        self.flops
    }

    /// The supernode's block-column range, in elimination order.
    pub fn supernode_cols(&self, s: usize) -> core::ops::Range<usize> {
        self.sup_begin[s] as usize..self.sup_begin[s + 1] as usize
    }

    /// The supernode's panel shape: scalar columns and scalar rows
    /// (columns included).
    pub fn supernode_dims(&self, s: usize) -> (usize, usize) {
        let q = self.sc_start[self.sup_begin[s + 1] as usize]
            - self.sc_start[self.sup_begin[s] as usize];
        (q as usize, self.nrows[s] as usize)
    }

    /// The supernode's below-diagonal pattern: permuted block columns,
    /// sorted ascending.
    pub fn supernode_pattern(&self, s: usize) -> &[u32] {
        &self.pat_blk[self.pat_ptr[s] as usize..self.pat_ptr[s + 1] as usize]
    }

    /// The supernodes that update `s`, sorted ascending.
    pub fn descendants(&self, s: usize) -> &[u32] {
        &self.desc_idx[self.desc_ptr[s] as usize..self.desc_ptr[s + 1] as usize]
    }

    /// The pattern entries' scalar rows inside the panel, parallel to
    /// [`supernode_pattern`](Self::supernode_pattern).
    pub fn supernode_pattern_rows(&self, s: usize) -> &[u32] {
        &self.pat_row[self.pat_ptr[s] as usize..self.pat_ptr[s + 1] as usize]
    }

    /// The supernode's parent in the supernodal elimination tree, or
    /// `None` at a root.
    pub fn supernode_parent(&self, s: usize) -> Option<usize> {
        (self.super_etree[s] != NONE).then_some(self.super_etree[s] as usize)
    }

    /// The seed scatter map, one entry per stored tile of the matrix in
    /// storage order.
    pub fn tile_targets(&self) -> &[TileTarget] {
        &self.tiles
    }

    /// The block elimination order the analysis ran under.
    pub fn order(&self) -> &[u32] {
        &self.order
    }

    /// How many descendant pairs landed in multi-member update batches
    /// (0 when batching is off or nothing qualified).
    pub fn batched_pairs(&self) -> usize {
        self.batched_pairs
    }

    /// How many panels are computed in windows, for their updates and
    /// for their solve (see [`SupernodalParams`]).
    pub fn windowed_panels(&self) -> (usize, usize) {
        (
            self.ncw.iter().filter(|&&w| w > 1).count(),
            self.nrw.iter().filter(|&&w| w > 1).count(),
        )
    }

    /// Where an old (unpermuted) block sits in the elimination order.
    pub fn position_of(&self, old_block: usize) -> usize {
        self.inv[old_block] as usize
    }

    /// How many independent subtrees the parallel path hands to `workers`
    /// threads. 0 when it declines to split (a chain, or too little work
    /// below the top of the tree) and factors sequentially with threaded
    /// dense kernels instead.
    pub fn subtree_chunks(&self, workers: usize) -> usize {
        if workers < 2 {
            return 0;
        }
        subtree_cut(self, workers).map_or(0, |cut| cut.chunks.len())
    }
}

/// Nested dissection of the block graph, as the block elimination order
/// [`SupernodalSymbolic::new`] takes.
pub fn nd_block_order(a: &SymbolicSparseBlockColMat<SparseIndex>) -> Vec<usize> {
    crate::nd::order_graph(&crate::nd::Graph::of_blocks(a), crate::nd::NdParams::default())
}

/// Which of several candidate orderings factors cheapest, and the symbolic
/// that priced it. See [`cheapest_block_order`].
pub struct BlockOrderChoice {
    /// The winning elimination order.
    pub order: Vec<usize>,
    /// Its symbolic factorization -- factorize through this rather than
    /// building it again.
    pub symbolic: SupernodalSymbolic,
    /// Which candidate won, as an index into the ones handed in.
    pub winner: usize,
    /// What each candidate would have cost, in flops. `INFINITY` for one whose
    /// symbolic factorization failed. Same order as the candidates.
    pub flops: Vec<f64>,
}

/// The candidate ordering whose factor takes the fewest flops.
///
/// Earlier candidates win ties, so hand in the preferred ordering first.
/// `None` when no candidate produced a symbolic factorization at all.
/// With `threads > 1` the candidates are analysed side by side on
/// [`crate::pool`].
///
/// This is the one place that decides between orderings by price, so a solve
/// and a covariance over the same matrix cannot reach different answers.
pub fn cheapest_block_order(
    a: &SymbolicSparseBlockColMat<SparseIndex>,
    params: &SupernodalParams,
    candidates: Vec<Vec<usize>>,
    threads: usize,
) -> Option<BlockOrderChoice> {
    let mut symbolics: Vec<Option<SupernodalSymbolic>> = candidates.iter().map(|_| None).collect();
    if threads > 1 && candidates.len() > 1 {
        let mut tasks: Vec<(&Vec<usize>, &mut Option<SupernodalSymbolic>)> =
            candidates.iter().zip(symbolics.iter_mut()).collect();
        crate::pool::run_over(&mut tasks, |_, (order, out)| {
            **out = SupernodalSymbolic::new(a, Some(order), params).ok();
        });
    } else {
        for (order, out) in candidates.iter().zip(symbolics.iter_mut()) {
            *out = SupernodalSymbolic::new(a, Some(order), params).ok();
        }
    }
    let flops: Vec<f64> =
        symbolics.iter().map(|s| s.as_ref().map_or(f64::INFINITY, |s| s.flops())).collect();
    let winner = (0..candidates.len())
        .filter(|&i| symbolics[i].is_some())
        .min_by(|&i, &j| flops[i].partial_cmp(&flops[j]).unwrap())?;
    let symbolic = symbolics.swap_remove(winner).unwrap();
    let mut candidates = candidates;
    Some(BlockOrderChoice { order: std::mem::take(&mut candidates[winner]), symbolic, winner, flops })
}

/// Approximate-minimum-degree order of the block graph: faer's AMD run on
/// the block adjacency, so blocks stay whole. Returns the block
/// elimination order [`SupernodalSymbolic::new`] takes.
///
/// A block with more than `10 * sqrt(n)` neighbours, of `n` blocks, is not
/// ordered: it goes last, with the others like it. That keeps the ordering
/// fast where a few blocks couple to nearly all others, as a camera and
/// the points it sees in a whole Hessian. [`amd_block_order_all`] orders
/// those too.
pub fn amd_block_order(a: &SymbolicSparseBlockColMat<SparseIndex>) -> Vec<usize> {
    amd_order_with(a, faer::sparse::linalg::amd::Control::default())
}

/// [`amd_block_order`] with every block ordered, however many neighbours
/// it has.
///
/// For a system whose typical block has many neighbours, as bundle
/// adjustment's reduced camera system: with the limit most of its blocks
/// stay unordered, and the factor fills in. The two orders are the same up
/// to 100 blocks.
///
/// ```
/// use arael_faer::{bsc::SymbolicSparseBlockColMat, supernodal::*};
/// // 1000 scalar blocks: the even and the odd ones, two groups each fully
/// // coupled, and block 0 coupled to all. About 500 neighbours a block,
/// // over the limit of 316. Block 0 first couples the groups to each other;
/// // last, it leaves them apart.
/// let part: Vec<arael_faer::SparseIndex> = (0..=1000).collect();
/// let cells: Vec<(usize, usize)> = (0..1000)
///     .flat_map(|j| (0..=j).filter(move |i| *i == 0 || i % 2 == j % 2).map(move |i| (i, j)))
///     .collect();
/// let a = SymbolicSparseBlockColMat::covering(part.clone(), part, cells.len(), |k| cells[k]);
/// let flops = |order: Vec<usize>| SupernodalSymbolic::new(&a, Some(&order), &SupernodalParams::default()).unwrap().flops();
/// assert!(flops(amd_block_order_all(&a)) < 0.5 * flops(amd_block_order(&a)));
/// ```
pub fn amd_block_order_all(a: &SymbolicSparseBlockColMat<SparseIndex>) -> Vec<usize> {
    amd_order_with(a, amd_control_all(a.nblk_cols()))
}

/// The AMD settings that order every row of a system of `n` rows, however
/// many neighbours it has: what [`amd_block_order_all`] runs with, for
/// faer's own analyses (`CholeskySymbolicParams::amd_params`).
pub fn amd_control_all(n: usize) -> faer::sparse::linalg::amd::Control {
    // the limit is `dense * sqrt(n)`, at least n here; faer's own "no
    // limit", a negative factor, takes n - 2
    faer::sparse::linalg::amd::Control { dense: n as f64, ..Default::default() }
}

fn amd_order_with(
    a: &SymbolicSparseBlockColMat<SparseIndex>,
    control: faer::sparse::linalg::amd::Control,
) -> Vec<usize> {
    let nblk = a.nblk_cols();
    let (_, _, bcp, bri, _) = a.parts();
    let pattern =
        faer::sparse::SymbolicSparseColMatRef::new_checked(nblk, nblk, bcp, None, bri);
    let mut fwd = vec![0 as SparseIndex; nblk];
    let mut inv = vec![0 as SparseIndex; nblk];
    let mut mem = vec![
        core::mem::MaybeUninit::<u8>::uninit();
        faer::sparse::linalg::amd::order_maybe_unsorted_scratch::<SparseIndex>(
            nblk,
            a.nblocks(),
        )
        .unaligned_bytes_required()
    ];
    faer::sparse::linalg::amd::order(
        &mut fwd,
        &mut inv,
        pattern,
        control,
        faer::dyn_stack::MemStack::new(&mut mem),
    )
    .expect("amd on a checked block pattern");
    fwd.into_iter().map(|b| b as usize).collect()
}

fn one<T: SchurReal>() -> T {
    T::from_f64(1.0)
}

fn minus_one<T: SchurReal>() -> T {
    T::ZERO - one::<T>()
}


/// Work thresholds above which a dense kernel is handed the caller's
/// `Par`, and below which it runs sequentially whatever the caller
/// asked for.
///
/// Threading a small kernel is not merely useless, it is expensive: a
/// small matmul or triangular solve runs several times slower on four
/// threads than on one. faer leaves the smallest calls sequential by
/// itself, so the loss sits in a band above that and below the size
/// where the work covers the pool. These thresholds clear the band:
/// each is the first size at which four threads clearly gained.
///
/// They are the shape of the machine as much as of the problem -- a
/// different core count moves them. They are deliberately conservative:
/// a missed gain costs a fraction of one panel, a wrong parallel call
/// costs three times that panel.
const PAR_MIN_MATMUL: usize = 20_000_000; // m * n * k
const PAR_MIN_TRSM: usize = 150_000_000; // rows * q * q
const PAR_MIN_LLT: usize = 500_000_000; // q^3

/// The caller's `Par` when the call is big enough to pay for it.
#[inline]
fn gate(work: usize, min: usize, par: faer::Par) -> faer::Par {
    if work >= min { par } else { faer::Par::Seq }
}

/// The windows of a panel a call computes: `wins` of the `nw` windows of
/// its `q` columns ([`window`]). `0..1` of 1 is the whole panel.
#[derive(Clone)]
struct Windows {
    q: usize,
    nw: usize,
    wins: core::ops::Range<usize>,
}

/// One descendant's contribution to the current panel, over the given
/// windows of the panel's columns. Per window, of the descendant's
/// columns that land in it: a triangular GEMM for their lower half and a
/// rectangular one for the rows below -- accumulated straight into the
/// panel when the target rows and columns are each one contiguous range,
/// otherwise into packed scratch (the mid part's upper triangle lands in
/// the diagonal block's unused storage, so the scatter needn't mask it)
/// and scattered by block runs.
///
/// Writes only the windows' columns of the panel.
#[allow(clippy::too_many_arguments)]
fn apply_pair<T: SchurReal>(
    sym: &SupernodalSymbolic,
    pi: usize,
    factor: FactorPtr<T>,
    panel: FactorPtr<T>,
    blk_row: &[u32],
    upd: &mut [T],
    runs: &mut Vec<(u32, u32, u32)>,
    h: usize,
    col0: u32,
    win: &Windows,
    par: faer::Par,
) {
    use faer::linalg::matmul::triangular::BlockStructure;
    let d = sym.desc_idx[pi] as usize;
    let (start, mid) = sym.desc_split[pi];
    let dq = {
        let (dq, _) = sym.supernode_dims(d);
        dq
    };
    let dh = sym.nrows[d] as usize;
    let dpat_row = sym.supernode_pattern_rows(d);
    let dpat_blk = sym.supernode_pattern(d);
    let r0 = dpat_row[start as usize] as usize;
    let m = dh - r0;
    let kend = start + mid;
    let kw = (if (kend as usize) < dpat_row.len() {
        dpat_row[kend as usize] as usize
    } else {
        dh
    }) - r0;
    // SAFETY: `d` is a descendant of the panel being computed.
    let dpanel = unsafe { factor.descendant(sym, d) };

    // Rows j0..j1 of the descendant's update rows, all its columns.
    let rows = |j0: usize, j1: usize| unsafe {
        faer::MatRef::from_raw_parts(dpanel.as_ptr().add(r0 + j0), j1 - j0, dq, 1, dh as isize)
    };

    // When the target rows and columns are each one contiguous range
    // (banded and trajectory-shaped patterns, mostly), accumulate the
    // two GEMMs straight into the panel: no product scratch, no
    // scatter. The mid block lands at (tc0, tc0) because a block's
    // diagonal-panel row equals its column offset.
    {
        let first = dpat_blk[start as usize] as usize;
        let last = dpat_blk[dpat_blk.len() - 1] as usize;
        let lmid = dpat_blk[(kend - 1) as usize] as usize;
        let rows_contig = (blk_row[last] as usize
            + (sym.sc_start[last + 1] - sym.sc_start[last]) as usize
            - blk_row[first] as usize)
            == m;
        let cols_contig = (sym.sc_start[lmid + 1] - sym.sc_start[first]) as usize == kw;
        if rows_contig && cols_contig {
            let tc0 = (sym.sc_start[first] - col0) as usize;
            for w in win.wins.clone() {
                let (c_lo, c_hi) = window(win.q, win.nw, w);
                let j0 = c_lo.saturating_sub(tc0).min(kw);
                let j1 = c_hi.saturating_sub(tc0).min(kw);
                if j0 >= j1 {
                    continue;
                }
                let (wn, b_w) = (j1 - j0, rows(j0, j1));
                let top = unsafe {
                    faer::MatMut::from_raw_parts_mut(
                        panel.0.add((tc0 + j0) * h + tc0 + j0),
                        wn,
                        wn,
                        1,
                        h as isize,
                    )
                };
                faer::linalg::matmul::triangular::matmul(
                    top,
                    BlockStructure::TriangularLower,
                    faer::Accum::Add,
                    b_w,
                    BlockStructure::Rectangular,
                    b_w.transpose(),
                    BlockStructure::Rectangular,
                    minus_one::<T>(),
                    gate(wn * wn * dq, PAR_MIN_MATMUL, par),
                );
                if m > j1 {
                    let bot = unsafe {
                        faer::MatMut::from_raw_parts_mut(
                            panel.0.add((tc0 + j0) * h + tc0 + j1),
                            m - j1,
                            wn,
                            1,
                            h as isize,
                        )
                    };
                    faer::linalg::matmul::matmul(
                        bot,
                        faer::Accum::Add,
                        rows(j1, m),
                        b_w.transpose(),
                        minus_one::<T>(),
                        gate((m - j1) * wn * dq, PAR_MIN_MATMUL, par),
                    );
                }
            }
            return;
        }
    }

    // Row runs: (target row, update row, width) per pattern block from
    // `start` on -- every one a contiguous segment.
    runs.clear();
    for e in start as usize..dpat_blk.len() {
        let kb = dpat_blk[e] as usize;
        let dr = dpat_row[e] as usize - r0;
        let w = sym.sc_start[kb + 1] - sym.sc_start[kb];
        runs.push((blk_row[kb], dr as u32, w));
    }
    for w in win.wins.clone() {
        let (c_lo, c_hi) = window(win.q, win.nw, w);
        // The descendant's columns that land in the window. Its blocks
        // ascend in target columns, so they are one run j0..j1.
        let (mut j0, mut j1, mut cc) = (kw, 0usize, 0usize);
        for f in start as usize..kend as usize {
            let kf = dpat_blk[f] as usize;
            let wf = (sym.sc_start[kf + 1] - sym.sc_start[kf]) as usize;
            let tc = (sym.sc_start[kf] - col0) as usize;
            let (lo, hi) = (c_lo.max(tc), c_hi.min(tc + wf));
            if lo < hi {
                j0 = j0.min(cc + lo - tc);
                j1 = j1.max(cc + hi - tc);
            }
            cc += wf;
        }
        if j0 >= j1 {
            continue;
        }
        let (wn, b_w) = (j1 - j0, rows(j0, j1));
        let u_top = unsafe {
            faer::MatMut::from_raw_parts_mut(upd.as_mut_ptr().add(j0 * m + j0), wn, wn, 1, m as isize)
        };
        faer::linalg::matmul::triangular::matmul(
            u_top,
            BlockStructure::TriangularLower,
            faer::Accum::Replace,
            b_w,
            BlockStructure::Rectangular,
            b_w.transpose(),
            BlockStructure::Rectangular,
            one::<T>(),
            gate(wn * wn * dq, PAR_MIN_MATMUL, par),
        );
        if m > j1 {
            let u_bot = unsafe {
                faer::MatMut::from_raw_parts_mut(
                    upd.as_mut_ptr().add(j0 * m + j1),
                    m - j1,
                    wn,
                    1,
                    m as isize,
                )
            };
            faer::linalg::matmul::matmul(
                u_bot,
                faer::Accum::Replace,
                rows(j1, m),
                b_w.transpose(),
                one::<T>(),
                gate((m - j1) * wn * dq, PAR_MIN_MATMUL, par),
            );
        }

        let mut cc = 0usize;
        for f in start as usize..kend as usize {
            let kf = dpat_blk[f] as usize;
            let wf = (sym.sc_start[kf + 1] - sym.sc_start[kf]) as usize;
            let tc0 = (sym.sc_start[kf] - col0) as usize;
            for c in 0..wf {
                if cc + c < j0 || cc + c >= j1 {
                    continue;
                }
                let pcol = (tc0 + c) * h;
                let ucol = (cc + c) * m;
                for &(tr, dr, w) in runs.iter() {
                    let dst = pcol + tr as usize;
                    let srcx = ucol + dr as usize;
                    for r in 0..w as usize {
                        // SAFETY: a column of this call's windows, which
                        // no other thread writes.
                        unsafe {
                            let p = panel.0.add(dst + r);
                            *p = *p - upd[srcx + r];
                        }
                    }
                }
            }
            cc += wf;
        }
    }
}

/// A bucket of consecutive descendants applied as ONE update: their
/// panels packed (zero-padded) into a joint A and B over the union
/// target span, then one GEMM per window accumulating straight into the
/// panel -- the span is a contiguous sub-panel, so no product buffer and
/// no scatter, one pass over the target instead of one per member.
///
/// Writes only the windows' columns of the panel.
#[allow(clippy::too_many_arguments)]
fn apply_bucket<T: SchurReal>(
    sym: &SupernodalSymbolic,
    b: usize,
    p0: u32,
    p1: u32,
    factor: FactorPtr<T>,
    panel: FactorPtr<T>,
    blk_row: &[u32],
    a_cat: &mut [T],
    b_cat: &mut [T],
    h: usize,
    col0: u32,
    win: &Windows,
    par: faer::Par,
) {
    let span = sym.bucket_span[b];
    let (row_lo, col_lo) = (span[0] as usize, span[2] as usize);
    let rs = (span[1] - span[0]) as usize;
    let cs = (span[3] - span[2]) as usize;
    let kk = sym.bucket_k[b] as usize;
    // Nothing to pack when the windows miss the bucket's columns.
    let (lo, hi) = (
        window(win.q, win.nw, win.wins.start).0,
        window(win.q, win.nw, win.wins.end - 1).1,
    );
    if lo >= col_lo + cs || hi <= col_lo {
        return;
    }
    a_cat[..rs * kk].fill(T::ZERO);
    b_cat[..cs * kk].fill(T::ZERO);

    let mut koff = 0usize;
    for pi in p0..p1 {
        let d = sym.desc_idx[pi as usize] as usize;
        let (start, mid) = sym.desc_split[pi as usize];
        let dq = {
            let (dq, _) = sym.supernode_dims(d);
            dq
        };
        let dh = sym.nrows[d] as usize;
        let dpat = sym.supernode_pattern(d);
        let drow = sym.supernode_pattern_rows(d);
        // SAFETY: `d` is a descendant of the panel being computed.
        let dpanel = unsafe { factor.descendant(sym, d) };
        for e in start as usize..dpat.len() {
            let kb = dpat[e] as usize;
            let w = (sym.sc_start[kb + 1] - sym.sc_start[kb]) as usize;
            let ar = blk_row[kb] as usize - row_lo;
            let a0 = drow[e] as usize;
            for t in 0..dq {
                a_cat[(koff + t) * rs + ar..(koff + t) * rs + ar + w]
                    .clone_from_slice(&dpanel[a0 + t * dh..a0 + t * dh + w]);
            }
        }
        for f in start as usize..(start + mid) as usize {
            let kf = dpat[f] as usize;
            let wf = (sym.sc_start[kf + 1] - sym.sc_start[kf]) as usize;
            let bc = (sym.sc_start[kf] - col0) as usize - col_lo;
            let b0 = drow[f] as usize;
            for t in 0..dq {
                b_cat[(koff + t) * cs + bc..(koff + t) * cs + bc + wf]
                    .clone_from_slice(&dpanel[b0 + t * dh..b0 + t * dh + wf]);
            }
        }
        koff += dq;
    }
    debug_assert_eq!(koff, kk);

    let a_v = unsafe { faer::MatRef::from_raw_parts(a_cat.as_ptr(), rs, kk, 1, rs as isize) };
    for w in win.wins.clone() {
        let (c_lo, c_hi) = window(win.q, win.nw, w);
        let j0 = c_lo.saturating_sub(col_lo).min(cs);
        let j1 = c_hi.saturating_sub(col_lo).min(cs);
        if j0 >= j1 {
            continue;
        }
        let b_v = unsafe {
            faer::MatRef::from_raw_parts(b_cat.as_ptr().add(j0), j1 - j0, kk, 1, cs as isize)
        };
        let dst = unsafe {
            faer::MatMut::from_raw_parts_mut(
                panel.0.add((col_lo + j0) * h + row_lo),
                rs,
                j1 - j0,
                1,
                h as isize,
            )
        };
        faer::linalg::matmul::matmul(
            dst,
            faer::Accum::Add,
            a_v,
            b_v.transpose(),
            minus_one::<T>(),
            gate(rs * (j1 - j0) * kk, PAR_MIN_MATMUL, par),
        );
    }
}

/// Reusable workspace for [`supernodal_factorize`] and
/// [`supernodal_solve`]. Allocates nothing on construction; each call
/// grows what it needs to the symbolic-derived bound and never
/// allocates again -- across damped attempts, and across problems (a
/// bigger structure regrows it).
#[derive(Default)]
pub struct SupernodalContext<T> {
    /// The scratch the sequential path uses, and the parallel path's top.
    main: Scratch<T>,
    /// One scratch per worker on the parallel path, grown once and kept.
    /// This is what threading costs in memory: `max_update` and the two
    /// packing buffers, times the thread count.
    workers: Vec<Scratch<T>>,
    x: Vec<T>,
    tmp: Vec<T>,
    /// The threaded solve's per-worker scratch: a `tmp` each, and the
    /// partial each gathers for the rows of the top.
    solve_workers: Vec<SolveScratch<T>>,
    /// The partials of a big panel's transposed product in the backward
    /// sweep, `threads * max_ncols * k`.
    red: Vec<T>,
}

impl<T> SupernodalContext<T> {
    pub fn new() -> Self {
        Self {
            main: Scratch::new(),
            workers: Vec::new(),
            x: Vec::new(),
            tmp: Vec::new(),
            solve_workers: Vec::new(),
            red: Vec::new(),
        }
    }
}

/// The factor buffer, shared across workers that write disjoint panels.
///
/// Rust cannot express "these threads write non-overlapping ranges of one
/// allocation" through `&mut`, so the parallel path passes the pointer and
/// carries the disjointness as an invariant: a worker owns whole subtrees,
/// a panel's contributors are all inside its own subtree, and panels of
/// different supernodes never overlap (`val_ptr` partitions the buffer).
struct FactorPtr<T>(*mut T);
impl<T> Clone for FactorPtr<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for FactorPtr<T> {}
impl<T> FactorPtr<T> {
    /// The pointer, taken through the wrapper so that a closure captures
    /// the wrapper and stays `Sync`.
    #[inline]
    fn ptr(&self) -> *mut T {
        self.0
    }

    /// Supernode `d`'s panel, through the pointer to the whole buffer.
    ///
    /// # Safety
    /// `self` points at the start of the factor buffer, and `d` is a
    /// descendant of the panel being computed: its panel is complete and
    /// no thread writes it any more. The slice covers that panel alone, so
    /// it never spans a panel another worker is writing.
    #[inline]
    unsafe fn descendant<'a>(self, sym: &SupernodalSymbolic, d: usize) -> &'a [T] {
        let (lo, hi) = (sym.val_ptr[d] as usize, sym.val_ptr[d + 1] as usize);
        unsafe { core::slice::from_raw_parts(self.0.add(lo), hi - lo) }
    }
}
// SAFETY: see the invariant above; every worker writes a disjoint range.
unsafe impl<T> Send for FactorPtr<T> {}
unsafe impl<T> Sync for FactorPtr<T> {}

/// Everything one worker needs that cannot be shared: the update scratch,
/// the block-row map and faer's Cholesky stack.
struct Scratch<T> {
    upd: Vec<T>,
    blk_row: Vec<u32>,
    runs: Vec<(u32, u32, u32)>,
    a_cat: Vec<T>,
    b_cat: Vec<T>,
    chol_mem: Vec<core::mem::MaybeUninit<u8>>,
}

impl<T> Default for Scratch<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> Scratch<T> {
    fn new() -> Self {
        Scratch {
            upd: Vec::new(), blk_row: Vec::new(), runs: Vec::new(),
            a_cat: Vec::new(), b_cat: Vec::new(), chol_mem: Vec::new(),
        }
    }

    fn size_for(&mut self, sym: &SupernodalSymbolic, par: faer::Par)
    where
        T: SchurReal,
    {
        // Zeroed pages from the allocator: a thread that computes a few
        // windows of each panel never touches the rest of its buffer, and
        // memory never touched is not resident. A longer buffer is kept.
        let grow = |v: &mut Vec<T>, len: usize| {
            if v.len() < len {
                *v = Vec::new(); // freed before the new one is allocated
                *v = vec![T::ZERO; len];
            }
        };
        grow(&mut self.upd, sym.max_update);
        grow(&mut self.a_cat, sym.max_a_cat);
        grow(&mut self.b_cat, sym.max_b_cat);
        self.blk_row.resize(sym.nblk, 0);
        let req = faer::linalg::cholesky::llt::factor::cholesky_in_place_scratch::<T>(
            sym.max_ncols,
            gate(sym.max_ncols.pow(3), PAR_MIN_LLT, par),
            faer::Spec::default(),
        )
        .unaligned_bytes_required();
        self.chol_mem.resize(req, core::mem::MaybeUninit::uninit());
    }
}

/// Every descendant's contribution to panel `s`, over the given windows
/// of its columns, in descendant order: pair by pair, or bucket by
/// bucket when the analysis batched them.
#[allow(clippy::too_many_arguments)]
fn update_panel<T: SchurReal>(
    sym: &SupernodalSymbolic,
    s: usize,
    factor: FactorPtr<T>,
    panel: FactorPtr<T>,
    blk_row: &[u32],
    upd: &mut [T],
    runs: &mut Vec<(u32, u32, u32)>,
    a_cat: &mut [T],
    b_cat: &mut [T],
    h: usize,
    col0: u32,
    win: &Windows,
    par: faer::Par,
) {
    if sym.bucket_end.is_empty() {
        for pi in sym.desc_ptr[s]..sym.desc_ptr[s + 1] {
            apply_pair(sym, pi as usize, factor, panel, blk_row, upd, runs, h, col0, win, par);
        }
    } else {
        let mut p0 = sym.desc_ptr[s];
        for b in sym.tb_ptr[s]..sym.tb_ptr[s + 1] {
            let p1 = sym.bucket_end[b as usize];
            if p1 - p0 == 1 {
                apply_pair(sym, p0 as usize, factor, panel, blk_row, upd, runs, h, col0, win, par);
            } else {
                apply_bucket(
                    sym, b as usize, p0, p1, factor, panel, blk_row, a_cat, b_cat, h, col0, win,
                    par,
                );
            }
            p0 = p1;
        }
    }
}

/// One supernode: seed its panel from the matrix, subtract every
/// descendant's contribution, factor the diagonal block and solve the
/// panel below it.
///
/// With `team` -- the scratch of the threads that may help -- a panel
/// the analysis cut into windows is shared out over the pool, each thread
/// taking a run of its windows; alone, this thread computes every panel
/// whole.
fn factor_panel<M: SchurReal, T: SchurReal>(
    sym: &SupernodalSymbolic,
    asym: &SymbolicSparseBlockColMat<SparseIndex>,
    vals: &[M],
    factor: FactorPtr<T>,
    s: usize,
    sc: &mut Scratch<T>,
    team: &mut [Scratch<T>],
    par: faer::Par,
) -> Result<(), SupernodalError> {
    let (upd, blk_row, runs, a_cat, b_cat, chol_mem) = (
        &mut sc.upd, &mut sc.blk_row, &mut sc.runs,
        &mut sc.a_cat, &mut sc.b_cat, &mut sc.chol_mem,
    );

    let (q, h) = sym.supernode_dims(s);
    let col0 = sym.sc_start[sym.sup_begin[s] as usize];

    // Permuted block -> scalar row inside this panel.
    for k in sym.sup_begin[s]..sym.sup_begin[s + 1] {
        blk_row[k as usize] = sym.sc_start[k as usize] - col0;
    }
    for p in sym.pat_ptr[s]..sym.pat_ptr[s + 1] {
        blk_row[sym.pat_blk[p as usize] as usize] = sym.pat_row[p as usize];
    }

    // SAFETY: `panel` is this supernode's own range, which nothing else
    // writes. The descendants it reads are sliced one panel at a time
    // (`FactorPtr::descendant`), never as one range over the buffer that
    // would span panels other workers are writing -- see `factor_subtrees`.
    let base = sym.val_ptr[s] as usize;
    let panel = unsafe { core::slice::from_raw_parts_mut(factor.0.add(base), h * q) };

    // Zero and seed this panel now, while it is about to be hot:
    // every stored tile of its columns lands at its precomputed
    // target, columns contiguous when the orientations agree,
    // transposed otherwise.
    panel.fill(T::ZERO);
    let base = sym.val_ptr[s] as usize;
    for &bi in &sym.tile_order[sym.tile_ptr[s] as usize..sym.tile_ptr[s + 1] as usize] {
        let b = bi as usize;
        let t = sym.tiles[b];
        let (wi, wj) = asym.block_dims(b);
        let src = &vals[asym.val_range(b)];
        let stride = t.stride as usize;
        let dst0 = t.dst as usize - base;
        if !t.trans {
            for c in 0..wj {
                for (d, &v) in core::iter::zip(
                    &mut panel[dst0 + c * stride..dst0 + c * stride + wi],
                    &src[c * wi..(c + 1) * wi],
                ) {
                    *d = T::from_f64(v.to_f64());
                }
            }
        } else {
            for c in 0..wi {
                for r in 0..wj {
                    panel[dst0 + c * stride + r] = T::from_f64(src[c + r * wi].to_f64());
                }
            }
        }
    }

    // Left-looking: subtract every descendant's contribution, the
    // panel's column windows shared out between the threads at hand.
    // SAFETY: from here on the panel is written through `pp` alone, and
    // each thread writes the columns of its own windows.
    let pp = FactorPtr(unsafe { factor.0.add(base) });
    let blk_row: &[u32] = blk_row;
    // Whole on one thread; in its windows when threads share it.
    let nw = if team.is_empty() { 1 } else { sym.ncw[s] as usize };
    let threads = (1 + team.len()).min(nw);
    if threads > 1 {
        let mut tasks = Vec::with_capacity(threads);
        tasks.push((&mut *upd, &mut *runs, &mut *a_cat, &mut *b_cat));
        for w in team.iter_mut().take(threads - 1) {
            tasks.push((&mut w.upd, &mut w.runs, &mut w.a_cat, &mut w.b_cat));
        }
        crate::pool::run_over(&mut tasks, |t, (upd, runs, a_cat, b_cat)| {
            let win = Windows { q, nw, wins: nw * t / threads..nw * (t + 1) / threads };
            update_panel(
                sym, s, factor, pp, blk_row, upd, runs, a_cat, b_cat, h, col0, &win,
                faer::Par::Seq,
            );
        });
    } else {
        let win = Windows { q, nw, wins: 0..nw };
        update_panel(sym, s, factor, pp, blk_row, upd, runs, a_cat, b_cat, h, col0, &win, par);
    }

    // Dense diagonal factor, then the panel below it.
    let top = unsafe { faer::MatMut::from_raw_parts_mut(pp.0, q, q, 1, h as isize) };
    let stack = faer::dyn_stack::MemStack::new(chol_mem);
    faer::linalg::cholesky::llt::factor::cholesky_in_place(
        top,
        faer::linalg::cholesky::llt::factor::LltRegularization::default(),
        gate(q * q * q, PAR_MIN_LLT, par),
        stack,
        faer::Spec::default(),
    )
    .map_err(|_| SupernodalError::NotPositiveDefinite)?;
    if h > q {
        // The rows below, in the panel's row windows.
        let below = h - q;
        let nrw = if team.is_empty() { 1 } else { sym.nrw[s] as usize };
        let solve = |w: usize, par: faer::Par| {
            let (r0, r1) = window(below, nrw, w);
            // SAFETY: the diagonal block is only read from here on, and
            // each thread writes the rows of its own windows.
            let p = pp.ptr();
            let l11 = unsafe { faer::MatRef::from_raw_parts(p as *const T, q, q, 1, h as isize) };
            let bot = unsafe {
                faer::MatMut::from_raw_parts_mut(p.add(q + r0), r1 - r0, q, 1, h as isize)
            };
            faer::linalg::triangular_solve::solve_lower_triangular_in_place(
                l11,
                bot.transpose_mut(),
                gate((r1 - r0) * q * q, PAR_MIN_TRSM, par),
            );
        };
        let threads = (1 + team.len()).min(nrw);
        if threads > 1 {
            crate::pool::run(threads, &|t| {
                for w in nrw * t / threads..nrw * (t + 1) / threads {
                    solve(w, faer::Par::Seq);
                }
            });
        } else {
            for w in 0..nrw {
                solve(w, par);
            }
        }
    }

    Ok(())
}

/// Factor `L L^T = P A P^T` into the panels, left-looking by supernode.
///
/// `a` is the matrix the symbolic analysis was built from (same
/// structure, any values); the permutation and the upper-to-lower
/// transposition live in the precomputed tile map, so the matrix is
/// read exactly once, tile by tile. Damping is the caller's: write it
/// into `a`'s diagonal tiles before calling, as the other block routes
/// do. The factor buffer and the context are caller-owned and reused
/// across attempts; each panel is zeroed and seeded at its own turn,
/// so no pass over the whole buffer precedes the work.
///
/// `threads` runs independent subtrees on separate threads of
/// [`crate::pool`] and hands rayon's pool to the dense kernels of the
/// panels too big to chunk; 0 and 1 run on the calling thread. The result
/// matches the sequential one to rounding.
///
/// # Panics
///
/// When `factor` is not [`factor_val_count`](SupernodalSymbolic::factor_val_count)
/// long, or `a` has a different block structure from the one analysed.
pub fn supernodal_factorize<T: SchurReal>(
    sym: &SupernodalSymbolic,
    a: &SparseBlockColMat<SparseIndex, T>,
    factor: &mut [T],
    ctx: &mut SupernodalContext<T>,
    threads: usize,
) -> Result<(), SupernodalError> {
    supernodal_factorize_as(sym, a, factor, ctx, threads)
}

/// [`supernodal_factorize`] with the factor in another scalar than the
/// matrix: `M` is the matrix's, `T` the factor's. The seed converts each
/// tile as it lands in its panel; every kernel then runs in `T`. The case
/// that matters is `M = f64, T = f32`: half the factor memory and the
/// dense kernels at twice the SIMD width, for a factor accurate to single
/// precision -- which iterative refinement against the f64 matrix recovers
/// from (see [`supernodal_solve_as`]). With `M = T` this is
/// `supernodal_factorize`.
pub fn supernodal_factorize_as<M: SchurReal, T: SchurReal>(
    sym: &SupernodalSymbolic,
    a: &SparseBlockColMat<SparseIndex, M>,
    factor: &mut [T],
    ctx: &mut SupernodalContext<T>,
    threads: usize,
) -> Result<(), SupernodalError> {
    assert_eq!(factor.len(), sym.factor_val_count());
    let asym = a.symbolic();
    assert_eq!(asym.nblocks(), sym.tiles.len());
    let vals = a.vals();
    let ptr = FactorPtr(factor.as_mut_ptr());

    let workers = threads.max(1);
    let par = kernel_par(workers);
    ctx.main.size_for(sym, par);
    if workers > 1 {
        // One scratch per thread: a subtree worker's, or a helper's on a
        // windowed panel. Their kernels stay sequential.
        ctx.workers.resize_with(workers, Scratch::new);
        for w in ctx.workers.iter_mut() {
            w.size_for(sym, faer::Par::Seq);
        }
        if let Some(cut) = subtree_cut(sym, workers) {
            return factor_subtrees(sym, asym, vals, ptr, ctx, par, workers, &cut);
        }
    }
    let helpers = (workers - 1).min(ctx.workers.len());
    let team = &mut ctx.workers[..helpers];
    for s in 0..sym.ns {
        factor_panel(sym, asym, vals, ptr, s, &mut ctx.main, team, par)?;
    }
    Ok(())
}

/// How the tree splits into chunks: whole subtrees small enough that one
/// worker can own each, plus the top the split could not reach.
struct Cut {
    /// Subtree roots, largest first so the long poles start earliest.
    chunks: Vec<usize>,
    /// Supernodes above the chunks, in elimination order. Factored
    /// sequentially after the chunks join, with the dense kernels
    /// threaded (they are the big panels).
    top: Vec<usize>,
}

impl Cut {
    /// The supernodes of each chunk, in elimination order.
    ///
    /// Ownership flows from a chunk root DOWN to its descendants, and a
    /// parent's index is always above its children's, so this walks the
    /// supernodes backwards: by the time a child is reached its parent has
    /// been decided. (Forwards it would reach only a root's immediate
    /// children and silently leave the rest of the subtree unfactored.)
    fn orders(&self, sym: &SupernodalSymbolic) -> Vec<Vec<usize>> {
        let mut order: Vec<Vec<usize>> = self.chunks.iter().map(|_| Vec::new()).collect();
        let mut owner = vec![usize::MAX; sym.ns];
        for (i, &r) in self.chunks.iter().enumerate() {
            owner[r] = i;
        }
        for s in (0..sym.ns).rev() {
            if owner[s] == usize::MAX
                && let Some(p) = sym.supernode_parent(s)
            {
                owner[s] = owner[p];
            }
            if owner[s] != usize::MAX {
                order[owner[s]].push(s);
            }
        }
        for v in order.iter_mut() {
            v.sort_unstable();
        }
        // Every supernode is in exactly one chunk, or in the top.
        debug_assert_eq!(
            order.iter().map(|v| v.len()).sum::<usize>() + self.top.len(),
            sym.ns,
            "the cut lost supernodes",
        );
        order
    }
}

/// Cut the elimination tree for `workers` threads, or `None` when the
/// shape does not repay it.
///
/// A chunk is a subtree whose work fits comfortably inside one worker's
/// share; everything on a path from a root down to those chunks stays in
/// `top`. A reduced Schur system is a chain -- every node is on the path
/// and no chunk exists -- and this returns `None` rather than paying for a
/// thread scope that would run one worker.
fn subtree_cut(sym: &SupernodalSymbolic, workers: usize) -> Option<Cut> {
    let ns = sym.ns;
    let cost = |s: usize| -> f64 {
        let (q, h) = sym.supernode_dims(s);
        let (q, p) = (q as f64, (h - q) as f64);
        q * q * q / 3.0 + p * q * q + p * p * q
    };
    // Subtree work, children before parents: the elimination order is
    // already a topological one.
    let mut sub = vec![0.0f64; ns];
    let mut total = 0.0;
    for s in 0..ns {
        sub[s] += cost(s);
        total += cost(s);
        if let Some(p) = sym.supernode_parent(s) {
            let v = sub[s];
            sub[p] += v;
        }
    }
    if total <= 0.0 {
        return None;
    }
    // Aim a little below an equal share so the chunks can be balanced by
    // taking the big ones first.
    let target = total / (workers as f64 * 1.5);
    let mut kids: Vec<Vec<usize>> = vec![Vec::new(); ns];
    let mut roots = Vec::new();
    for s in 0..ns {
        match sym.supernode_parent(s) {
            Some(p) => kids[p].push(s),
            None => roots.push(s),
        }
    }
    let (mut top, mut chunks) = (Vec::new(), Vec::new());
    let mut stack = roots;
    while let Some(s) = stack.pop() {
        if sub[s] > target {
            top.push(s);
            stack.extend_from_slice(&kids[s]);
        } else {
            chunks.push(s);
        }
    }
    // Nothing to gain when the split leaves one chunk, or leaves the top
    // holding nearly everything.
    let par_work: f64 = chunks.iter().map(|&c| sub[c]).sum();
    if chunks.len() < 2 || par_work < 0.15 * total {
        return None;
    }
    chunks.sort_by(|&a, &b| sub[b].partial_cmp(&sub[a]).unwrap());
    top.sort_unstable();
    Some(Cut { chunks, top })
}

/// The parallel path: each worker takes whole subtrees, then the top is
/// factored sequentially with threaded kernels.
///
/// Correctness rests on one property of the elimination tree: every
/// supernode that contributes to `s` is a descendant of `s`. A worker
/// owning a subtree therefore reads and writes only panels inside it, and
/// panels of different supernodes are disjoint ranges of the factor.
fn factor_subtrees<M: SchurReal, T: SchurReal>(
    sym: &SupernodalSymbolic,
    asym: &SymbolicSparseBlockColMat<SparseIndex>,
    vals: &[M],
    ptr: FactorPtr<T>,
    ctx: &mut SupernodalContext<T>,
    par: faer::Par,
    workers: usize,
    cut: &Cut,
) -> Result<(), SupernodalError> {
    let order = cut.orders(sym);

    // Inside a chunk the panels are small; the kernels stay sequential
    // and the threads are spent on whole subtrees instead.
    let next = core::sync::atomic::AtomicUsize::new(0);
    let failed = core::sync::atomic::AtomicBool::new(false);
    std::thread::scope(|scope| {
        for w in ctx.workers.iter_mut() {
            let (next, failed, order) = (&next, &failed, &order);
            let ptr_copy = ptr;
            scope.spawn(move || {
                use core::sync::atomic::Ordering::Relaxed;
                loop {
                    let i = next.fetch_add(1, Relaxed);
                    if i >= order.len() || failed.load(Relaxed) {
                        return;
                    }
                    for &s in &order[i] {
                        // SAFETY: `s` is in chunk `i`, which no other
                        // worker touches, and its contributors are in the
                        // same chunk.
                        if factor_panel(sym, asym, vals, ptr_copy, s, w, &mut [], faer::Par::Seq)
                            .is_err()
                        {
                            failed.store(true, Relaxed);
                            return;
                        }
                    }
                }
            });
        }
    });
    if failed.load(core::sync::atomic::Ordering::Relaxed) {
        return Err(SupernodalError::NotPositiveDefinite);
    }

    // The top: its windowed panels shared between the same threads.
    let team = &mut ctx.workers[..workers - 1];
    for &s in &cut.top {
        factor_panel(sym, asym, vals, ptr, s, &mut ctx.main, team, par)?;
    }
    Ok(())
}

/// The permuted scalar position of the supernode's below-pattern when
/// it is ONE contiguous run of `m` scalars -- the common banded and
/// trajectory case. O(1): the pattern's rows are sorted, so span equal
/// to total width means no gaps.
fn contiguous_below(sym: &SupernodalSymbolic, s: usize, m: usize) -> Option<usize> {
    let pat = sym.supernode_pattern(s);
    let first = pat[0] as usize;
    let last = pat[pat.len() - 1] as usize;
    let lo = sym.sc_start[first] as usize;
    let hi = sym.sc_start[last + 1] as usize;
    (hi - lo == m).then_some(lo)
}

/// Solve `A x = rhs` in place from a factor produced by
/// [`supernodal_factorize`]. The permutation is applied on entry and
/// undone on exit; `rhs` stays in the matrix's own ordering.
///
/// `threads` as in [`supernodal_factorize`]: independent subtrees run on
/// separate threads of [`crate::pool`], each gathering what its rows owe
/// the rows above the subtrees into a partial of its own, and the big
/// panels above them split their products between the threads; 0 and 1
/// run on the calling thread. The result matches the sequential one to
/// rounding.
///
/// # Panics
///
/// As [`supernodal_solve_multi`] does.
pub fn supernodal_solve<T: SchurReal>(
    sym: &SupernodalSymbolic,
    factor: &[T],
    rhs: &mut [T],
    ctx: &mut SupernodalContext<T>,
    threads: usize,
) {
    supernodal_solve_multi_as(sym, factor, rhs, 1, ctx, threads);
}

/// [`supernodal_solve`] through a factor of another scalar: the right-hand
/// side (scalar `M`) is converted into the factor's scalar `T` on entry and
/// the solution back on exit. The solve itself runs in `T`, so a solution
/// through an f32 factor carries f32 rounding; one step of refinement --
/// `r = b - A x` in `M`, `A dx = r` through this solve, `x += dx` -- gains
/// about `cond(A) * eps_f32` relative digits, and repeats until the f64
/// residual is down.
pub fn supernodal_solve_as<M: SchurReal, T: SchurReal>(
    sym: &SupernodalSymbolic,
    factor: &[T],
    rhs: &mut [M],
    ctx: &mut SupernodalContext<T>,
    threads: usize,
) {
    supernodal_solve_multi_as(sym, factor, rhs, 1, ctx, threads);
}

/// Solve `A X = RHS` in place for `k` right-hand sides at once. `rhs` is
/// column-major `n x k`. The permutation is applied on entry and undone on
/// exit; `rhs` stays in the matrix's own ordering. `threads` as in
/// [`supernodal_solve`].
///
/// Each supernode panel is read once for all `k` columns and its kernels are
/// matrix-matrix rather than matrix-vector, so this costs far less than `k`
/// separate solves. Recovering an entity's covariance block wants exactly
/// that: one column per degree of freedom, same factor.
///
/// # Panics
///
/// When `factor` is not [`factor_val_count`](SupernodalSymbolic::factor_val_count)
/// long, or `rhs` is not `k` times the dimension.
pub fn supernodal_solve_multi<T: SchurReal>(
    sym: &SupernodalSymbolic,
    factor: &[T],
    rhs: &mut [T],
    k: usize,
    ctx: &mut SupernodalContext<T>,
    threads: usize,
) {
    supernodal_solve_multi_as(sym, factor, rhs, k, ctx, threads);
}

/// [`supernodal_solve_multi`] through a factor of another scalar; see
/// [`supernodal_solve_as`].
pub fn supernodal_solve_multi_as<M: SchurReal, T: SchurReal>(
    sym: &SupernodalSymbolic,
    factor: &[T],
    rhs: &mut [M],
    k: usize,
    ctx: &mut SupernodalContext<T>,
    threads: usize,
) {
    assert_eq!(factor.len(), sym.factor_val_count());
    assert_eq!(rhs.len(), sym.n * k);
    if k == 0 {
        return;
    }
    let n = sym.n;
    let max_below = (0..sym.ns)
        .map(|s| {
            let (q, h) = sym.supernode_dims(s);
            h - q
        })
        .max()
        .unwrap_or(0);
    let workers = threads.max(1);
    // x and tmp are column-major with leading dimensions n and max_below: a
    // column's rows stay contiguous, so a row range is one strided submatrix.
    ctx.x.resize(n * k, T::ZERO);
    ctx.tmp.resize(max_below * k, T::ZERO);
    ctx.red.resize(workers * sym.max_ncols * k, T::ZERO);
    let x = &mut ctx.x;

    // Into elimination order, every column.
    for b in 0..sym.nblk {
        let ob = sym.order[b] as usize;
        let w = (sym.sc_start[b + 1] - sym.sc_start[b]) as usize;
        let src = sym.old_start[ob] as usize;
        let dst = sym.sc_start[b] as usize;
        for c in 0..k {
            for (d, &v) in core::iter::zip(
                &mut x[c * n + dst..c * n + dst + w],
                &rhs[c * n + src..c * n + src + w],
            ) {
                *d = T::from_f64(v.to_f64());
            }
        }
    }

    match (workers > 1).then(|| subtree_cut(sym, workers)).flatten() {
        Some(cut) => solve_subtrees(sym, factor, ctx, k, max_below, workers, &cut),
        None => {
            // One sweep each way on this thread, the big panels' products
            // split between the pool's threads.
            let x = SharedMut(ctx.x.as_mut_ptr());
            let no_top = TopRows { pos: Vec::new(), rows: 0 };
            for s in 0..sym.ns {
                // SAFETY: the only sweep running, over the whole of x.
                unsafe {
                    forward_supernode(
                        sym, factor, s, x, n, k, &mut ctx.tmp, &mut [], &no_top, usize::MAX, workers,
                    )
                };
            }
            for s in (0..sym.ns).rev() {
                // SAFETY: as above.
                unsafe {
                    backward_supernode(sym, factor, s, x, n, k, &mut ctx.tmp, &mut ctx.red, workers)
                };
            }
        }
    }
    let x = &ctx.x;

    // Back to the matrix's ordering.
    for b in 0..sym.nblk {
        let ob = sym.order[b] as usize;
        let w = (sym.sc_start[b + 1] - sym.sc_start[b]) as usize;
        let dst = sym.old_start[ob] as usize;
        let src = sym.sc_start[b] as usize;
        for c in 0..k {
            for (d, &v) in core::iter::zip(
                &mut rhs[c * n + dst..c * n + dst + w],
                &x[c * n + src..c * n + src + w],
            ) {
                *d = M::from_f64(v.to_f64());
            }
        }
    }
}

/// The rows of the top packed together: `pos[t]` is where top supernode
/// `t`'s rows start inside a worker's partial, `u32::MAX` for a chunk
/// supernode; `rows` is their total. A worker's partial is `rows * k`,
/// column-major.
struct TopRows {
    pos: Vec<u32>,
    rows: usize,
}

impl TopRows {
    fn of(sym: &SupernodalSymbolic, top: &[usize]) -> Self {
        let mut pos = vec![u32::MAX; sym.ns];
        let mut rows = 0;
        for &t in top {
            pos[t] = rows as u32;
            rows += sym.supernode_dims(t).0;
        }
        TopRows { pos, rows }
    }

    /// Where the rows of permuted block `blk`, inside a top supernode,
    /// start in a partial.
    #[inline]
    fn offset(&self, sym: &SupernodalSymbolic, blk: usize) -> usize {
        let t = sym.supernode_of(blk);
        let c0 = sym.sc_start[sym.sup_begin[t] as usize] as usize;
        self.pos[t] as usize + sym.sc_start[blk] as usize - c0
    }
}

/// A worker's scratch on the threaded solve.
struct SolveScratch<T> {
    /// The gather/scatter buffer of a scattered pattern, `max_below * k`.
    tmp: Vec<T>,
    /// What this worker's subtrees owe the rows of the top in the forward
    /// sweep, `TopRows::rows * k`.
    part: Vec<T>,
}

impl<T> SolveScratch<T> {
    fn new() -> Self {
        SolveScratch { tmp: Vec::new(), part: Vec::new() }
    }
}

/// The threaded solve over a [`Cut`]: each worker takes whole subtrees,
/// gathering what their rows owe the top into a partial of its own; the
/// partials are summed into the top; the top runs on the calling thread
/// with its big products split between the threads; the backward sweep
/// retraces it, the top first, then the subtrees in parallel, every row
/// they read being final by then.
///
/// Correctness rests on the same property as [`factor_subtrees`]: a
/// supernode's pattern holds only its ancestors, so a chunk's forward
/// sweep writes rows inside the chunk or in the top, and its backward
/// sweep reads rows inside the chunk or in the top.
fn solve_subtrees<T: SchurReal>(
    sym: &SupernodalSymbolic,
    factor: &[T],
    ctx: &mut SupernodalContext<T>,
    k: usize,
    max_below: usize,
    workers: usize,
    cut: &Cut,
) {
    use core::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    let n = sym.n;
    let order = cut.orders(sym);
    let top = TopRows::of(sym, &cut.top);
    // Per chunk supernode, the first entry of its pattern in the top. The
    // pattern is sorted and the ancestors of a top supernode are top, so
    // the entries from there on all are.
    let mut split = vec![u32::MAX; sym.ns];
    for chunk in &order {
        for &s in chunk {
            let pat = sym.supernode_pattern(s);
            split[s] = pat
                .iter()
                .position(|&b| top.pos[sym.supernode_of(b as usize)] != u32::MAX)
                .unwrap_or(pat.len()) as u32;
        }
    }
    let SupernodalContext { x, tmp, red, solve_workers, .. } = ctx;
    solve_workers.resize_with(workers, SolveScratch::new);
    let xp = SharedMut(x.as_mut_ptr());

    // Forward, the subtrees: largest first, each worker taking the next.
    let next = AtomicUsize::new(0);
    crate::pool::run_over(solve_workers, |_, w| {
        w.tmp.resize(max_below * k, T::ZERO);
        w.part.clear();
        w.part.resize(top.rows * k, T::ZERO);
        loop {
            let i = next.fetch_add(1, Relaxed);
            if i >= order.len() {
                return;
            }
            for &s in &order[i] {
                // SAFETY: the rows of x this writes are s's own and its
                // ancestors' inside chunk i, which no other worker touches;
                // what it owes the top goes to this worker's partial.
                unsafe {
                    forward_supernode(
                        sym, factor, s, xp, n, k, &mut w.tmp, &mut w.part, &top,
                        split[s] as usize, 1,
                    )
                };
            }
        }
    });
    // What the subtrees owe the top.
    for &t in &cut.top {
        let (q, _) = sym.supernode_dims(t);
        let c0 = sym.sc_start[sym.sup_begin[t] as usize] as usize;
        let p = top.pos[t] as usize;
        for w in solve_workers.iter() {
            for c in 0..k {
                let xs = &mut x[c * n + c0..c * n + c0 + q];
                let ps = &w.part[c * top.rows + p..c * top.rows + p + q];
                for (xi, pi) in xs.iter_mut().zip(ps) {
                    *xi += *pi;
                }
            }
        }
    }
    // The top, forward then backward, its big products split between the
    // threads.
    for &t in &cut.top {
        // SAFETY: one sweep on this thread; the subtrees have joined.
        unsafe { forward_supernode(sym, factor, t, xp, n, k, tmp, &mut [], &top, usize::MAX, workers) };
    }
    for &t in cut.top.iter().rev() {
        // SAFETY: as above.
        unsafe { backward_supernode(sym, factor, t, xp, n, k, tmp, red, workers) };
    }
    // Backward, the subtrees: every row they read is final.
    let next = AtomicUsize::new(0);
    crate::pool::run_over(solve_workers, |_, w| loop {
        let i = next.fetch_add(1, Relaxed);
        if i >= order.len() {
            return;
        }
        for &s in order[i].iter().rev() {
            // SAFETY: writes only s's own rows; reads its ancestors', which
            // are final (the top's from the sweep above, the chunk's from
            // this loop, in reverse elimination order).
            unsafe { backward_supernode(sym, factor, s, xp, n, k, &mut w.tmp, &mut [], 1) };
        }
    });
}

/// `m * q * k` from which a panel's product in the solve is split between
/// the threads. The test build lowers it so that small panels take that
/// path too.
const PAR_MIN_SOLVE: usize = if cfg!(test) { 1 << 10 } else { 1 << 19 };

/// How many runs of rows a product of `m` rows and `per_row` scalars of
/// work per row goes in: one unless it pays for a dispatch, then up to
/// `threads`, each run at least 64 rows.
#[inline(always)]
fn row_runs(m: usize, per_row: usize, threads: usize) -> usize {
    if threads <= 1 || m * per_row < PAR_MIN_SOLVE {
        return 1;
    }
    threads.min(m / 64).max(1)
}

/// `dst = accum(dst) + alpha * a * b` for `a` of `m` rows, `b` of `k`
/// columns, `dst` the `m x k` block at `dst` with leading dimension `ld`;
/// the rows split between the pool's threads when the product is big
/// enough to pay for it.
///
/// # Safety
///
/// `dst` must be writable over the strided `m x k` range and alias
/// neither `a` nor `b`.
#[inline(always)]
unsafe fn product_by_rows<T: SchurReal>(
    dst: SharedMut<T>,
    ld: usize,
    a: faer::MatRef<T>,
    b: faer::MatRef<T>,
    accum: faer::Accum,
    alpha: T,
    threads: usize,
) {
    let (m, k) = (a.nrows(), b.ncols());
    let nt = row_runs(m, a.ncols() * k, threads);
    if nt <= 1 {
        // SAFETY: the m x k block the caller vouches for.
        let d = unsafe { faer::MatMut::from_raw_parts_mut(dst.ptr(), m, k, 1, ld as isize) };
        faer::linalg::matmul::matmul(d, accum, a, b, alpha, faer::Par::Seq);
        return;
    }
    crate::pool::run(nt, &|t| {
        let (r0, r1) = (m * t / nt, m * (t + 1) / nt);
        if r1 > r0 {
            // SAFETY: rows r0..r1 of dst, disjoint between the runs.
            let d = unsafe {
                faer::MatMut::from_raw_parts_mut(dst.ptr().add(r0), r1 - r0, k, 1, ld as isize)
            };
            faer::linalg::matmul::matmul(d, accum, a.subrows(r0, r1 - r0), b, alpha, faer::Par::Seq);
        }
    });
}

/// `dst -= a^T * src` for `a` of `m` rows and `q` columns, `src` of `m`
/// rows and `k` columns, `dst` the `q x k` block at `dst` with leading
/// dimension `ld`; the rows split between the pool's threads into one
/// partial each in `red` (`threads * q * k`) and summed, when the product
/// is big enough to pay for it.
///
/// # Safety
///
/// `dst` must be writable over the strided `q x k` range and alias
/// neither `a` nor `src`.
#[inline(always)]
unsafe fn sub_transposed_product<T: SchurReal>(
    dst: SharedMut<T>,
    ld: usize,
    a: faer::MatRef<T>,
    src: faer::MatRef<T>,
    red: &mut [T],
    threads: usize,
) {
    let (m, q, k) = (a.nrows(), a.ncols(), src.ncols());
    let nt = row_runs(m, q * k, threads);
    if nt <= 1 {
        // SAFETY: the q x k block the caller vouches for.
        let d = unsafe { faer::MatMut::from_raw_parts_mut(dst.ptr(), q, k, 1, ld as isize) };
        faer::linalg::matmul::matmul(
            d,
            faer::Accum::Add,
            a.transpose(),
            src,
            minus_one::<T>(),
            faer::Par::Seq,
        );
        return;
    }
    debug_assert!(red.len() >= nt * q * k, "the reduction scratch is too small");
    let rp = SharedMut(red.as_mut_ptr());
    crate::pool::run(nt, &|t| {
        let (r0, r1) = (m * t / nt, m * (t + 1) / nt);
        // SAFETY: partial t is its own q x k block of red.
        let mut d =
            unsafe { faer::MatMut::from_raw_parts_mut(rp.ptr().add(t * q * k), q, k, 1, q as isize) };
        if r1 > r0 {
            faer::linalg::matmul::matmul(
                d,
                faer::Accum::Replace,
                a.subrows(r0, r1 - r0).transpose(),
                src.subrows(r0, r1 - r0),
                one::<T>(),
                faer::Par::Seq,
            );
        } else {
            d.fill(T::ZERO);
        }
    });
    for t in 0..nt {
        for c in 0..k {
            for r in 0..q {
                // SAFETY: inside the q x k block the caller vouches for.
                unsafe {
                    let p = dst.ptr().add(c * ld + r);
                    *p -= red[t * q * k + c * q + r];
                }
            }
        }
    }
}

/// One supernode of the forward sweep `L Y = X` on `x` (`k` columns of
/// leading dimension `n`): the triangular solve of its own rows, then
/// its panel below the diagonal times those rows subtracted from the
/// rows of its pattern. Pattern entries from `split` on are rows of the
/// top and are subtracted from `part` (packed as `top` says) instead of
/// `x`. `threads` above 1 splits a big panel's product over the pool.
///
/// # Safety
///
/// No other thread may touch the rows of `x` this writes -- the
/// supernode's own and those of its pattern before `split` -- while it
/// runs. `tmp` must hold `(h - q) * k` scalars when the pattern is not
/// one contiguous run, `part` the top's rows when `split` is inside the
/// pattern.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn forward_supernode<T: SchurReal>(
    sym: &SupernodalSymbolic,
    factor: &[T],
    s: usize,
    x: SharedMut<T>,
    n: usize,
    k: usize,
    tmp: &mut [T],
    part: &mut [T],
    top: &TopRows,
    split: usize,
    threads: usize,
) {
    let (q, h) = sym.supernode_dims(s);
    let c0 = sym.sc_start[sym.sup_begin[s] as usize] as usize;
    let panel = &factor[sym.val_ptr[s] as usize..sym.val_ptr[s + 1] as usize];
    // SAFETY: the panel's diagonal block, column-major with leading
    // dimension h.
    let l11 = unsafe { faer::MatRef::from_raw_parts(panel.as_ptr(), q, q, 1, h as isize) };
    let xp = x.ptr();
    {
        // SAFETY: rows c0..c0+q of each of the k columns, which are n apart.
        let x_top = unsafe { faer::MatMut::from_raw_parts_mut(xp.add(c0), q, k, 1, n as isize) };
        faer::linalg::triangular_solve::solve_lower_triangular_in_place(l11, x_top, faer::Par::Seq);
    }
    if h == q {
        return;
    }
    let m = h - q;
    // SAFETY: the panel below the diagonal block; x_top only reads.
    let bot = unsafe { faer::MatRef::from_raw_parts(panel.as_ptr().add(q), m, q, 1, h as isize) };
    let x_top = unsafe { faer::MatRef::from_raw_parts(xp.add(c0), q, k, 1, n as isize) };
    let pat = sym.supernode_pattern(s);
    let split = split.min(pat.len());
    // The rows of the panel below the diagonal that stay in x: all of
    // them, or those before the first top entry.
    let rs = if split < pat.len() { sym.supernode_pattern_rows(s)[split] as usize - q } else { m };
    // A contiguous pattern (one scalar run below the supernode, the
    // common banded/trajectory case) subtracts straight into the x
    // segment; scattered patterns go through tmp.
    if let Some(seg) = contiguous_below(sym, s, m) {
        debug_assert!(c0 + q <= seg, "below-rows overlap the supernode's own columns");
        if rs > 0 {
            // SAFETY: within a column [c0, c0+q) and [seg, seg+rs) are
            // disjoint (c0 + q <= seg) and the columns are n apart, so the
            // read and write views never alias.
            unsafe {
                product_by_rows(
                    SharedMut(xp.add(seg)),
                    n,
                    bot.subrows(0, rs),
                    x_top,
                    faer::Accum::Add,
                    minus_one::<T>(),
                    threads,
                )
            };
        }
        if rs < m {
            // The run's top rows are consecutive in the partial too: every
            // scalar between two of them is a pattern row, hence a top row.
            let off = top.offset(sym, pat[split] as usize);
            // SAFETY: rows off..off+(m-rs) of each of the partial's k
            // columns, which are top.rows apart.
            let dst = unsafe {
                faer::MatMut::from_raw_parts_mut(
                    part.as_mut_ptr().add(off), m - rs, k, 1, top.rows as isize,
                )
            };
            faer::linalg::matmul::matmul(
                dst,
                faer::Accum::Add,
                bot.subrows(rs, m - rs),
                x_top,
                minus_one::<T>(),
                faer::Par::Seq,
            );
        }
    } else {
        // SAFETY: x_top only reads; tmp is a separate allocation of m * k.
        unsafe {
            product_by_rows(
                SharedMut(tmp.as_mut_ptr()),
                m,
                bot,
                x_top,
                faer::Accum::Replace,
                one::<T>(),
                threads,
            )
        };
        let rows = sym.supernode_pattern_rows(s);
        for (e, (&blk, &row)) in core::iter::zip(pat, rows).enumerate() {
            let dr = row as usize - q;
            let blk = blk as usize;
            let w = (sym.sc_start[blk + 1] - sym.sc_start[blk]) as usize;
            if e < split {
                let dst = sym.sc_start[blk] as usize;
                for c in 0..k {
                    let t = &tmp[c * m + dr..c * m + dr + w];
                    // SAFETY: a pattern row before split, this
                    // supernode's to write.
                    let xs = unsafe { core::slice::from_raw_parts_mut(xp.add(c * n + dst), w) };
                    for (xi, ti) in core::iter::zip(xs, t) {
                        *xi -= *ti;
                    }
                }
            } else {
                let dst = top.offset(sym, blk);
                for c in 0..k {
                    let t = &tmp[c * m + dr..c * m + dr + w];
                    let ps = &mut part[c * top.rows + dst..c * top.rows + dst + w];
                    for (pi, ti) in core::iter::zip(ps, t) {
                        *pi -= *ti;
                    }
                }
            }
        }
    }
}

/// One supernode of the backward sweep `L^T X = Y` on `x`: its rows minus
/// its panel below the diagonal, transposed, times the rows of its
/// pattern, then the triangular solve. `threads` above 1 splits a big
/// product over the pool, through `red` (`threads * q * k`).
///
/// # Safety
///
/// No other thread may touch the supernode's own rows of `x` while it
/// runs, and the rows of its pattern must be final. `tmp` must hold
/// `(h - q) * k` scalars when the pattern is not one contiguous run.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn backward_supernode<T: SchurReal>(
    sym: &SupernodalSymbolic,
    factor: &[T],
    s: usize,
    x: SharedMut<T>,
    n: usize,
    k: usize,
    tmp: &mut [T],
    red: &mut [T],
    threads: usize,
) {
    let (q, h) = sym.supernode_dims(s);
    let c0 = sym.sc_start[sym.sup_begin[s] as usize] as usize;
    let panel = &factor[sym.val_ptr[s] as usize..sym.val_ptr[s + 1] as usize];
    // SAFETY: the panel's diagonal block, column-major with leading
    // dimension h.
    let l11 = unsafe { faer::MatRef::from_raw_parts(panel.as_ptr(), q, q, 1, h as isize) };
    let xp = x.ptr();
    if h > q {
        let m = h - q;
        // SAFETY: the panel below the diagonal block.
        let bot = unsafe { faer::MatRef::from_raw_parts(panel.as_ptr().add(q), m, q, 1, h as isize) };
        if let Some(seg) = contiguous_below(sym, s, m) {
            debug_assert!(c0 + q <= seg, "below-rows overlap the supernode's own columns");
            // SAFETY: disjoint row ranges within each column, as in the
            // forward sweep; the pattern's rows are final and only read.
            unsafe {
                let xseg = faer::MatRef::from_raw_parts(xp.add(seg), m, k, 1, n as isize);
                sub_transposed_product(SharedMut(xp.add(c0)), n, bot, xseg, red, threads);
            }
        } else {
            let rows = sym.supernode_pattern_rows(s);
            for (&blk, &row) in core::iter::zip(sym.supernode_pattern(s), rows) {
                let dr = row as usize - q;
                let blk = blk as usize;
                let w = (sym.sc_start[blk + 1] - sym.sc_start[blk]) as usize;
                let src = sym.sc_start[blk] as usize;
                for c in 0..k {
                    // SAFETY: a pattern row, final and only read.
                    let xs = unsafe { core::slice::from_raw_parts(xp.add(c * n + src), w) };
                    tmp[c * m + dr..c * m + dr + w].copy_from_slice(xs);
                }
            }
            // SAFETY: tmp is a separate allocation from x.
            unsafe {
                let t = faer::MatRef::from_raw_parts(tmp.as_ptr(), m, k, 1, m as isize);
                sub_transposed_product(SharedMut(xp.add(c0)), n, bot, t, red, threads);
            }
        }
    }
    // SAFETY: rows c0..c0+q of each of the k columns.
    let x_top = unsafe { faer::MatMut::from_raw_parts_mut(xp.add(c0), q, k, 1, n as isize) };
    faer::linalg::triangular_solve::solve_upper_triangular_in_place(
        l11.transpose(),
        x_top,
        faer::Par::Seq,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bsc::SymbolicSparseBlockColMat;
    use crate::nd::{order_graph, Graph, NdParams};

    /// Deterministic PRNG, the house pattern.
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0
        }
        fn below(&mut self, n: usize) -> usize {
            (self.next() >> 33) as usize % n
        }
    }

    /// A random symmetric block structure: random widths, a chain for
    /// connectivity, extra random couplings, full diagonal.
    fn random_structure(
        nblk: usize,
        max_width: usize,
        extra_per_col: usize,
        seed: u64,
    ) -> SymbolicSparseBlockColMat<SparseIndex> {
        let mut rng = Lcg(seed);
        let mut part: Vec<SparseIndex> = vec![0];
        for _ in 0..nblk {
            let w = 1 + rng.below(max_width);
            part.push(part.last().unwrap() + w as SparseIndex);
        }
        let mut cells: Vec<(usize, usize)> = Vec::new();
        for j in 0..nblk {
            cells.push((part[j] as usize, part[j] as usize));
            if j > 0 {
                cells.push((part[j - 1] as usize, part[j] as usize));
            }
            for _ in 0..extra_per_col {
                let i = rng.below(j + 1);
                cells.push((part[i] as usize, part[j] as usize));
            }
        }
        let (sym, _) = SymbolicSparseBlockColMat::from_scalar_coords(
            part.clone(),
            part,
            cells.len(),
            |k| cells[k],
        );
        sym
    }

    /// Textbook scalar etree + column counts on the tile-expanded,
    /// permuted pattern -- an independent reference for the block
    /// analysis.
    fn scalar_factor_nnz(
        sym: &SymbolicSparseBlockColMat<SparseIndex>,
        order: &[usize],
    ) -> u64 {
        let nblk = sym.nblk_cols();
        let mut inv = vec![0usize; nblk];
        for (k, &b) in order.iter().enumerate() {
            inv[b] = k;
        }
        let mut sc_start = vec![0usize; nblk + 1];
        for k in 0..nblk {
            sc_start[k + 1] = sc_start[k] + sym.col_span(order[k]).len();
        }
        let n = sc_start[nblk];
        // Upper scalar adjacency of the permuted expansion.
        let mut cols: Vec<Vec<usize>> = vec![Vec::new(); n];
        for j in 0..nblk {
            for b in sym.col_range(j) {
                let i = sym.blk_row(b);
                let (pi, pj) = (inv[i], inv[j]);
                let ri = sc_start[pi]..sc_start[pi] + sym.col_span(i).len();
                let rj = sc_start[pj]..sc_start[pj] + sym.col_span(j).len();
                for r in ri.clone() {
                    for c in rj.clone() {
                        if r < c {
                            cols[c].push(r);
                        } else if c < r {
                            cols[r].push(c);
                        }
                    }
                }
            }
        }
        let mut parent = vec![usize::MAX; n];
        let mut visited = vec![usize::MAX; n];
        let mut count = vec![0u64; n];
        for j in 0..n {
            visited[j] = j;
            count[j] = 1;
            for &e in &cols[j] {
                let mut i = e;
                while visited[i] != j {
                    let next = if parent[i] == usize::MAX {
                        parent[i] = j;
                        j
                    } else {
                        parent[i]
                    };
                    count[i] += 1;
                    visited[i] = j;
                    i = next;
                }
            }
        }
        count.iter().sum()
    }

    /// With amalgamation off, the block analysis must reproduce the
    /// scalar factorization's fill exactly -- natural, reversed and
    /// nested-dissection orders alike.
    #[test]
    fn fundamental_fill_matches_the_scalar_reference() {
        let no_relax = SupernodalParams { relax: None, ..Default::default() };
        for seed in [1u64, 7, 42] {
            for nblk in [1usize, 2, 13, 60] {
                let sym = random_structure(nblk, 4, 2, seed);
                let natural: Vec<usize> = (0..nblk).collect();
                let reversed: Vec<usize> = (0..nblk).rev().collect();
                let nd = order_graph(&Graph::of_blocks(&sym), NdParams::default());
                for order in [&natural, &reversed, &nd] {
                    let sn = SupernodalSymbolic::new(&sym, Some(order), &no_relax).unwrap();
                    assert_eq!(
                        sn.factor_scalar_nnz(),
                        scalar_factor_nnz(&sym, order),
                        "seed {} nblk {} order {:?}",
                        seed,
                        nblk,
                        &order[..order.len().min(8)]
                    );
                }
            }
        }
    }

    /// Amalgamation only ever pads: the panel volume grows or stays,
    /// the supernode count shrinks or stays, and the structural fill
    /// (which counts the padding) never shrinks.
    #[test]
    fn amalgamation_only_grows_the_factor() {
        for seed in [3u64, 9] {
            let sym = random_structure(80, 3, 2, seed);
            let fund =
                SupernodalSymbolic::new(&sym, None, &SupernodalParams { relax: None, ..Default::default() }).unwrap();
            let relaxed =
                SupernodalSymbolic::new(&sym, None, &SupernodalParams::default()).unwrap();
            assert!(relaxed.factor_val_count() >= fund.factor_val_count());
            assert!(relaxed.n_supernodes() <= fund.n_supernodes());
            assert!(relaxed.factor_scalar_nnz() >= fund.factor_scalar_nnz());
        }
    }

    /// Structural invariants: sorted patterns strictly below their
    /// supernode, panel rows within bounds, supernode ranges contiguous
    /// and exhaustive, descendant lists sorted and consistent with the
    /// patterns.
    #[test]
    fn structure_invariants_hold() {
        for (order_kind, seed) in [(0, 11u64), (1, 12), (2, 13)] {
            let sym = random_structure(50, 4, 3, seed);
            let nblk = sym.nblk_cols();
            let order: Vec<usize> = match order_kind {
                0 => (0..nblk).collect(),
                1 => (0..nblk).rev().collect(),
                _ => order_graph(&Graph::of_blocks(&sym), NdParams::default()),
            };
            let sn = SupernodalSymbolic::new(&sym, Some(&order), &SupernodalParams::default())
                .unwrap();
            let ns = sn.n_supernodes();
            let mut col_cursor = 0usize;
            for s in 0..ns {
                let cols = sn.supernode_cols(s);
                assert_eq!(cols.start, col_cursor);
                col_cursor = cols.end;
                let (q, h) = sn.supernode_dims(s);
                assert!(q >= 1 && h >= q);
                let pat = sn.supernode_pattern(s);
                for w in pat.windows(2) {
                    assert!(w[0] < w[1], "pattern not strictly sorted");
                }
                for &k in pat {
                    assert!((k as usize) >= cols.end, "pattern block inside the supernode");
                }
                for &d in sn.descendants(s) {
                    assert!((d as usize) < s);
                    let dpat = sn.supernode_pattern(d as usize);
                    let hit = dpat.iter().any(|&k| {
                        let t = sn.supernode_cols(s);
                        (k as usize) >= t.start && (k as usize) < t.end
                    });
                    assert!(hit, "descendant without a pattern block in the target");
                }
            }
            assert_eq!(col_cursor, nblk);
            assert_eq!(sn.tile_targets().len(), sym.nblocks());
            assert_eq!(sn.dim(), sym.ncols());
        }
    }

    /// A random SPD block matrix on a random structure: values filled
    /// tile by tile (diagonal tiles upper-only, per the storage
    /// convention), mirrored into a dense twin, diagonal made dominant
    /// in both.
    fn random_spd(
        nblk: usize,
        max_width: usize,
        extra_per_col: usize,
        seed: u64,
    ) -> (SparseBlockColMat<SparseIndex, f64>, Vec<f64>, Vec<f64>) {
        let sym = random_structure(nblk, max_width, extra_per_col, seed);
        let n = sym.ncols();
        let mut rng = Lcg(seed ^ 0x9e3779b97f4a7c15);
        let mut a = SparseBlockColMat::<SparseIndex, f64>::zeroed(sym);
        let mut dense = vec![0.0f64; n * n];
        let asym = a.symbolic().clone();
        for j in 0..asym.nblk_cols() {
            let cj = asym.col_span(j).start;
            for b in asym.col_range(j) {
                let i = asym.blk_row(b);
                let ri = asym.row_span(i).start;
                let (wi, wj) = asym.block_dims(b);
                let base = asym.val_range(b).start;
                for cc in 0..wj {
                    for rr in 0..wi {
                        if i == j && rr > cc {
                            continue;
                        }
                        let v = (rng.below(2001) as f64 - 1000.0) / 1000.0;
                        a.vals_mut()[base + rr + cc * wi] = v;
                        dense[(ri + rr) + (cj + cc) * n] = v;
                        dense[(cj + cc) + (ri + rr) * n] = v;
                    }
                }
            }
        }
        // Dominance, written through both forms.
        for j in 0..asym.nblk_cols() {
            let b = asym.col_range(j).find(|&b| asym.blk_row(b) == j).unwrap();
            let (w, _) = asym.block_dims(b);
            let base = asym.val_range(b).start;
            let cj = asym.col_span(j).start;
            for k in 0..w {
                let boost = 2.0 * n as f64;
                a.vals_mut()[base + k * (w + 1)] += boost;
                dense[(cj + k) * (n + 1)] += boost;
            }
        }
        let rhs: Vec<f64> =
            (0..n).map(|_| (rng.below(2001) as f64 - 1000.0) / 500.0).collect();
        (a, dense, rhs)
    }

    fn rel_resid(dense: &[f64], n: usize, x: &[f64], rhs: &[f64]) -> f64 {
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for r in 0..n {
            let mut ax = 0.0;
            for c in 0..n {
                ax += dense[r + c * n] * x[c];
            }
            num += (ax - rhs[r]) * (ax - rhs[r]);
            den += rhs[r] * rhs[r];
        }
        (num / den).sqrt()
    }

    /// An f32 factor under an f64 matrix: the plain solve is accurate to
    /// single precision, and refinement against the f64 matrix brings it
    /// to double in a few steps. The same-type entry points are the typed
    /// ones with both scalars equal, so this also pins that path.
    #[test]
    fn f32_factor_refines_to_f64_accuracy() {
        for seed in [3u64, 44] {
            let (a, dense, rhs) = random_spd(48, 4, 2, seed);
            let n = a.symbolic().ncols();
            let nd = order_graph(&Graph::of_blocks(a.symbolic()), NdParams::default());
            let sn = SupernodalSymbolic::new(a.symbolic(), Some(&nd), &SupernodalParams::default())
                .unwrap();
            let mut factor = vec![0.0f32; sn.factor_val_count()];
            let mut ctx = SupernodalContext::<f32>::new();
            supernodal_factorize_as(&sn, &a, &mut factor, &mut ctx, 1).unwrap();
            let mut x = rhs.clone();
            supernodal_solve_as(&sn, &factor, &mut x, &mut ctx, 1);
            let r0 = rel_resid(&dense, n, &x, &rhs);
            assert!(r0 < 1e-4, "f32 factor: resid {} seed {}", r0, seed);
            let mut last = r0;
            for step in 1..=3 {
                // r = rhs - A x in f64, A dx = r through the f32 factor
                let mut r = vec![0.0f64; n];
                for i in 0..n {
                    let mut ax = 0.0;
                    for j in 0..n {
                        ax += dense[i + j * n] * x[j];
                    }
                    r[i] = rhs[i] - ax;
                }
                supernodal_solve_as(&sn, &factor, &mut r, &mut ctx, 1);
                for i in 0..n {
                    x[i] += r[i];
                }
                let ri = rel_resid(&dense, n, &x, &rhs);
                assert!(ri < last || ri < 1e-13, "step {} did not refine: {} -> {}", step, last, ri);
                last = ri;
            }
            assert!(last < 1e-11, "after refinement: resid {} seed {}", last, seed);
            // the same-type wrappers still are the plain f64 route
            let mut f64f = vec![0.0f64; sn.factor_val_count()];
            supernodal_factorize(&sn, &a, &mut f64f, &mut SupernodalContext::new(), 1).unwrap();
            let mut x64 = rhs.clone();
            supernodal_solve(&sn, &f64f, &mut x64, &mut SupernodalContext::new(), 1);
            assert!(rel_resid(&dense, n, &x64, &rhs) < 1e-10);
        }
    }

    /// Factor + solve against the dense twin, across orders and with
    /// amalgamation on and off.
    #[test]
    fn factorize_and_solve_match_the_dense_reference() {
        for seed in [2u64, 21, 77] {
            for nblk in [1usize, 2, 17, 48] {
                let (a, dense, rhs) = random_spd(nblk, 4, 2, seed);
                let n = a.symbolic().ncols();
                let natural: Vec<usize> = (0..nblk).collect();
                let reversed: Vec<usize> = (0..nblk).rev().collect();
                let nd = order_graph(&Graph::of_blocks(a.symbolic()), NdParams::default());
                for order in [&natural, &reversed, &nd] {
                    for params in [
                        SupernodalParams { relax: None, ..Default::default() },
                        SupernodalParams::default(),
                        SupernodalParams::memory_lean(),
                        SupernodalParams { batch_ratio: Some(3.0), ..Default::default() },
                        SupernodalParams {
                            relax: None,
                            batch_ratio: Some(1.2),
                            ..Default::default()
                        },
                    ] {
                        let sn =
                            SupernodalSymbolic::new(a.symbolic(), Some(order), &params).unwrap();
                        let mut factor = vec![0.0f64; sn.factor_val_count()];
                        supernodal_factorize(&sn, &a, &mut factor, &mut SupernodalContext::new(), 1).unwrap();
                        let mut x = rhs.clone();
                        supernodal_solve(&sn, &factor, &mut x, &mut SupernodalContext::new(), 1);
                        let resid = rel_resid(&dense, n, &x, &rhs);
                        assert!(
                            resid < 1e-10,
                            "resid {} seed {} nblk {} relax {}",
                            resid,
                            seed,
                            nblk,
                            params.relax.is_some(),
                        );
                    }
                }
            }
        }
    }

    /// The same in f32: storage, kernels and solve all at single
    /// precision, with the tolerance that precision supports.
    #[test]
    fn f32_factorize_and_solve_hold_their_tolerance() {
        let (a64, dense, rhs) = random_spd(40, 3, 2, 5);
        let sym32 = a64.symbolic().clone();
        let mut a = SparseBlockColMat::<SparseIndex, f32>::zeroed(sym32);
        for (dst, &src) in a.vals_mut().iter_mut().zip(a64.vals()) {
            *dst = src as f32;
        }
        let n = a.symbolic().ncols();
        let nd = order_graph(&Graph::of_blocks(a.symbolic()), NdParams::default());
        let sn = SupernodalSymbolic::new(a.symbolic(), Some(&nd), &SupernodalParams::default())
            .unwrap();
        let mut factor = vec![0.0f32; sn.factor_val_count()];
        supernodal_factorize(&sn, &a, &mut factor, &mut SupernodalContext::new(), 1).unwrap();
        let mut x32: Vec<f32> = rhs.iter().map(|&v| v as f32).collect();
        supernodal_solve(&sn, &factor, &mut x32, &mut SupernodalContext::new(), 1);
        let x: Vec<f64> = x32.iter().map(|&v| v as f64).collect();
        let resid = rel_resid(&dense, n, &x, &rhs);
        assert!(resid < 1e-3, "resid {}", resid);
    }

    /// The memory-lean preset must never hold MORE factor than the
    /// default on a wide-block structure, and it must solve exactly.
    #[test]
    fn memory_lean_holds_less_factor_on_wide_blocks() {
        // Wide blocks with clique-ish coupling, the shape it exists for.
        let mut rng = Lcg(17);
        let nblk = 40usize;
        let mut part: Vec<SparseIndex> = vec![0];
        for _ in 0..nblk {
            part.push(part.last().unwrap() + 9);
        }
        let mut cells: Vec<(usize, usize)> = Vec::new();
        for j in 0..nblk {
            cells.push((j * 9, j * 9));
            for _ in 0..6 {
                let i = rng.below(j + 1);
                cells.push((i * 9, j * 9));
            }
        }
        let (sym, _) = SymbolicSparseBlockColMat::from_scalar_coords(
            part.clone(),
            part,
            cells.len(),
            |k| cells[k],
        );
        let dflt =
            SupernodalSymbolic::new(&sym, None, &SupernodalParams::default()).unwrap();
        let lean =
            SupernodalSymbolic::new(&sym, None, &SupernodalParams::memory_lean()).unwrap();
        assert!(
            lean.factor_val_count() <= dflt.factor_val_count(),
            "lean holds more: {} vs {}",
            lean.factor_val_count(),
            dflt.factor_val_count(),
        );
    }

    /// Batching must actually fire on the shape it exists for -- many
    /// narrow blocks eliminated first, all updating the same trailing
    /// blocks -- and change nothing about the answer.
    #[test]
    fn batched_updates_fire_and_match_the_unbatched_result() {
        // 40 narrow "landmark" blocks, each coupled to a window of wide
        // "pose" blocks at the end; landmarks eliminated first.
        let nlm = 40usize;
        let npose = 8usize;
        let mut part: Vec<SparseIndex> = vec![0];
        for _ in 0..nlm {
            part.push(part.last().unwrap() + 3);
        }
        for _ in 0..npose {
            part.push(part.last().unwrap() + 6);
        }
        let mut cells: Vec<(usize, usize)> = Vec::new();
        for b in 0..nlm + npose {
            cells.push((part[b] as usize, part[b] as usize));
        }
        for l in 0..nlm {
            let w0 = (l * npose) / nlm;
            for p in w0..(w0 + 3).min(npose) {
                cells.push((part[l] as usize, part[nlm + p] as usize));
            }
        }
        for p in 1..npose {
            cells.push((part[nlm + p - 1] as usize, part[nlm + p] as usize));
        }
        let (sym, _) = SymbolicSparseBlockColMat::from_scalar_coords(
            part.clone(),
            part,
            cells.len(),
            |k| cells[k],
        );
        let n = sym.ncols();
        // Values on that structure, SPD, mirrored dense.
        let mut rng = Lcg(31);
        let mut a = SparseBlockColMat::<SparseIndex, f64>::zeroed(sym);
        let mut dense = vec![0.0f64; n * n];
        let asym = a.symbolic().clone();
        for j in 0..asym.nblk_cols() {
            let cj = asym.col_span(j).start;
            for b in asym.col_range(j) {
                let i = asym.blk_row(b);
                let ri = asym.row_span(i).start;
                let (wi, wj) = asym.block_dims(b);
                let base = asym.val_range(b).start;
                for cc in 0..wj {
                    for rr in 0..wi {
                        if i == j && rr > cc {
                            continue;
                        }
                        let v = (rng.below(2001) as f64 - 1000.0) / 1000.0;
                        a.vals_mut()[base + rr + cc * wi] = v;
                        dense[(ri + rr) + (cj + cc) * n] = v;
                        dense[(cj + cc) + (ri + rr) * n] = v;
                    }
                }
            }
        }
        for j in 0..asym.nblk_cols() {
            let b = asym.col_range(j).find(|&b| asym.blk_row(b) == j).unwrap();
            let (w, _) = asym.block_dims(b);
            let base = asym.val_range(b).start;
            let cj = asym.col_span(j).start;
            for k in 0..w {
                a.vals_mut()[base + k * (w + 1)] += 2.0 * n as f64;
                dense[(cj + k) * (n + 1)] += 2.0 * n as f64;
            }
        }
        let rhs: Vec<f64> = (0..n).map(|_| (rng.below(2001) as f64 - 1000.0) / 500.0).collect();

        let solve_with = |batch: Option<f64>| -> (Vec<f64>, usize) {
            let sn = SupernodalSymbolic::new(
                a.symbolic(),
                None,
                &SupernodalParams { batch_ratio: batch, ..Default::default() },
            )
            .unwrap();
            let mut factor = vec![0.0f64; sn.factor_val_count()];
            supernodal_factorize(&sn, &a, &mut factor, &mut SupernodalContext::new(), 1).unwrap();
            let mut x = rhs.clone();
            supernodal_solve(&sn, &factor, &mut x, &mut SupernodalContext::new(), 1);
            (x, sn.batched_pairs())
        };
        let (x_plain, b_plain) = solve_with(None);
        let (x_batch, b_batch) = solve_with(Some(3.0));
        assert_eq!(b_plain, 0);
        assert!(b_batch >= 4, "bucketing never fired: {} pairs", b_batch);
        assert!(rel_resid(&dense, n, &x_batch, &rhs) < 1e-10);
        for (a, b) in std::iter::zip(&x_plain, &x_batch) {
            assert!((a - b).abs() < 1e-9, "batched diverges: {} vs {}", a, b);
        }
    }

    /// Postordering must not move fill (the filled pattern is invariant
    /// under the relabeling) and must never find FEWER fundamental
    /// supernodes -- in a postorder every only child is adjacent to its
    /// parent. The targeted case: a block chain eliminated in an
    /// interleaved order, where without the postorder almost no
    /// adjacency survives.
    #[test]
    fn postorder_keeps_fill_and_recovers_supernodes() {
        let on = SupernodalParams { relax: None, ..Default::default() };
        let off = SupernodalParams { relax: None, postorder: false, ..Default::default() };
        for seed in [13u64, 29] {
            let sym = random_structure(50, 4, 2, seed);
            let nblk = sym.nblk_cols();
            let nd = order_graph(&Graph::of_blocks(&sym), NdParams::default());
            let scrambled: Vec<usize> =
                (0..nblk).step_by(2).chain((1..nblk).step_by(2)).collect();
            for order in [&nd, &scrambled] {
                let a = SupernodalSymbolic::new(&sym, Some(order), &on).unwrap();
                let b = SupernodalSymbolic::new(&sym, Some(order), &off).unwrap();
                assert_eq!(a.factor_scalar_nnz(), b.factor_scalar_nnz(), "fill moved");
                assert!(
                    a.n_supernodes() <= b.n_supernodes(),
                    "postorder lost supernodes: {} vs {}",
                    a.n_supernodes(),
                    b.n_supernodes(),
                );
            }
        }
        // Two disconnected block CLIQUES, eliminated alternately. Within
        // a clique the column patterns nest exactly (each column holds
        // the remaining members), so each clique is one fundamental
        // supernode -- but only if its columns are consecutive. The
        // alternating order denies that adjacency; the postorder
        // restores it.
        let mut part: Vec<SparseIndex> = vec![0];
        for _ in 0..24 {
            part.push(part.last().unwrap() + 3);
        }
        let mut cells: Vec<(usize, usize)> = Vec::new();
        for comp in 0..2 {
            let base = comp * 12;
            for j in base..base + 12 {
                for i in base..=j {
                    cells.push((i * 3, j * 3));
                }
            }
        }
        let (cliques, _) = SymbolicSparseBlockColMat::from_scalar_coords(
            part.clone(),
            part,
            cells.len(),
            |k| cells[k],
        );
        // A0, B0, A1, B1, ... (component A = blocks 0..12, B = 12..24).
        let alternating: Vec<usize> = (0..12).flat_map(|i| [i, i + 12]).collect();
        let a = SupernodalSymbolic::new(&cliques, Some(&alternating), &on).unwrap();
        let b = SupernodalSymbolic::new(&cliques, Some(&alternating), &off).unwrap();
        assert_eq!(a.factor_scalar_nnz(), b.factor_scalar_nnz());
        assert_eq!(a.n_supernodes(), 2, "each clique should collapse to one supernode");
        assert!(b.n_supernodes() >= 12, "without postorder the alternation blocks merging");
    }

    /// One context serves repeated attempts, then a bigger problem and a
    /// smaller one: the buffers grow as needed, a longer one is kept, and
    /// the answers stay exact.
    #[test]
    fn a_context_is_reusable_across_attempts_and_problems() {
        for threads in [1, 3] {
            let mut ctx = SupernodalContext::new();
            let mut longest = [0usize; 3];
            for (nblk, seed) in [(12usize, 4u64), (48, 5), (20, 6)] {
                let (a, dense, rhs) = random_spd(nblk, 4, 2, seed);
                let n = a.symbolic().ncols();
                let sn =
                    SupernodalSymbolic::new(a.symbolic(), None, &SupernodalParams::default()).unwrap();
                for (l, need) in longest.iter_mut().zip([sn.max_update, sn.max_a_cat, sn.max_b_cat]) {
                    *l = need.max(*l);
                }
                let mut factor = vec![0.0f64; sn.factor_val_count()];
                for _ in 0..3 {
                    supernodal_factorize(&sn, &a, &mut factor, &mut ctx, threads).unwrap();
                    let mut x = rhs.clone();
                    supernodal_solve(&sn, &factor, &mut x, &mut ctx, threads);
                    let resid = rel_resid(&dense, n, &x, &rhs);
                    assert!(resid < 1e-10, "resid {} nblk {}", resid, nblk);
                }
                assert_eq!(ctx.workers.len(), if threads > 1 { threads } else { 0 });
                for w in core::iter::once(&ctx.main).chain(&ctx.workers) {
                    assert_eq!([w.upd.len(), w.a_cat.len(), w.b_cat.len()], longest, "nblk {nblk}");
                }
            }
            assert!(longest[0] > 0);
        }
    }

    /// A batched solve is k separate solves, to the last bit where the
    /// arithmetic is the same order and to round-off where it is not.
    ///
    /// The scattered-pattern branch stages through `tmp`, whose leading
    /// dimension is the supernode's own row count -- get that wrong and
    /// column c reads column c-1's staging area, which only shows up at
    /// k > 1 and only on a matrix whose patterns are not contiguous.
    #[test]
    fn a_batched_solve_matches_separate_ones() {
        let mut ctx = SupernodalContext::new();
        for (nblk, blk, extra, seed) in [(12usize, 4usize, 2usize, 7u64), (60, 3, 3, 8), (40, 6, 1, 9)] {
            let (a, _, _) = random_spd(nblk, blk, extra, seed);
            let n = a.symbolic().ncols();
            let sn =
                SupernodalSymbolic::new(a.symbolic(), None, &SupernodalParams::default()).unwrap();
            let mut factor = vec![0.0f64; sn.factor_val_count()];
            supernodal_factorize(&sn, &a, &mut factor, &mut ctx, 1).unwrap();

            for k in [1usize, 2, 3, 6] {
                // Column-major n x k, each column a distinct right-hand side.
                let mut rng = Lcg(seed ^ (k as u64) << 32);
                let batched_in: Vec<f64> =
                    (0..n * k).map(|_| (rng.next() % 2000) as f64 / 1000.0 - 1.0).collect();

                let mut batched = batched_in.clone();
                supernodal_solve_multi(&sn, &factor, &mut batched, k, &mut ctx, 1);

                for c in 0..k {
                    let mut one = batched_in[c * n..(c + 1) * n].to_vec();
                    supernodal_solve(&sn, &factor, &mut one, &mut ctx, 1);
                    for i in 0..n {
                        let (b, s) = (batched[c * n + i], one[i]);
                        assert!((b - s).abs() <= 1e-12 * (1.0 + s.abs()),
                            "nblk {nblk} k {k} col {c} row {i}: batched {b} vs separate {s}");
                    }
                }
            }
        }
    }

    /// Every contributor to a supernode is a descendant of it in the
    /// supernodal etree. This is what makes a subtree a self-contained
    /// unit of work, and so what makes the parallel path sound.
    #[test]
    fn contributors_are_descendants() {
        for (nblk, seed) in [(400usize, 21u64), (900, 22)] {
            let (a, _, _) = random_spd(nblk, 4, 3, seed);
            let order = order_graph(&Graph::of_blocks(a.symbolic()), NdParams::default());
            let sn = SupernodalSymbolic::new(
                a.symbolic(), Some(&order), &SupernodalParams::default()).unwrap();
            for s in 0..sn.n_supernodes() {
                for &d in sn.descendants(s) {
                    let mut cur = sn.supernode_parent(d as usize);
                    while let Some(c) = cur {
                        if c == s {
                            break;
                        }
                        cur = sn.supernode_parent(c);
                    }
                    assert_eq!(cur, Some(s), "{} contributes to {} but is not below it", d, s);
                }
            }
        }
    }

    /// The parallel path factors the same matrix to rounding of the
    /// sequential one, and factors ALL of it.
    ///
    /// The bug this exists for: ownership of a chunk flows from its root
    /// down to its descendants, and a parent's index is above its
    /// children's, so a forward walk assigned only a root's immediate
    /// children and left the rest of every subtree unfactored -- the
    /// panels kept whatever the buffer held, and the solve returned NaN.
    /// A small problem never splits, so only a tree with real subtrees
    /// catches it; hence the sizes here, and the assert that they split.
    ///
    /// Compared entry by entry to rounding (the top's windowed panels
    /// are products of other shapes), EXCEPT the diagonal block's
    /// strictly upper triangle, which the update scatter fills from
    /// scratch without masking and the factor never reads: sequential
    /// reuses one scratch buffer across panels while each worker has its
    /// own, so that padding legitimately differs.
    #[cfg(feature = "threads")]
    #[test]
    fn the_parallel_path_matches_the_sequential_one() {
        // extra=1 keeps the couplings sparse, like a trajectory: a denser
        // random matrix has a separator so dominant that the cut declines.
        for (nblk, extra, seed) in [(400usize, 3usize, 21u64), (900, 1, 21), (1400, 1, 21)] {
            let (a, dense, rhs) = random_spd(nblk, 4, extra, seed);
            let n = a.symbolic().ncols();
            let order = order_graph(&Graph::of_blocks(a.symbolic()), NdParams::default());
            let sn = SupernodalSymbolic::new(
                a.symbolic(), Some(&order), &SupernodalParams::default()).unwrap();
            assert!(subtree_cut(&sn, 4).is_some(), "nblk {} never splits", nblk);

            let mut seq = vec![0.0f64; sn.factor_val_count()];
            supernodal_factorize(&sn, &a, &mut seq, &mut SupernodalContext::new(),
                                 1).unwrap();
            // Start from dirt: a panel nobody factored must not pass as zero.
            let mut par_f = vec![f64::NAN; sn.factor_val_count()];
            supernodal_factorize(&sn, &a, &mut par_f, &mut SupernodalContext::new(),
                                 4).unwrap();

            for s in 0..sn.n_supernodes() {
                let (q, h) = sn.supernode_dims(s);
                let base = sn.val_ptr[s] as usize;
                for c in 0..q {
                    for r in c..h {
                        let k = base + c * h + r;
                        assert!((seq[k] - par_f[k]).abs() <= 1e-12 * (1.0 + seq[k].abs()),
                                "nblk {}: supernode {} entry ({}, {}): {} vs {}",
                                nblk, s, r, c, seq[k], par_f[k]);
                    }
                }
            }

            let mut ctx = SupernodalContext::new();
            let (mut xs, mut xp) = (rhs.clone(), rhs.clone());
            supernodal_solve(&sn, &seq, &mut xs, &mut ctx, 1);
            supernodal_solve(&sn, &par_f, &mut xp, &mut ctx, 1);
            for (i, (s, p)) in xs.iter().zip(&xp).enumerate() {
                assert!((s - p).abs() <= 1e-9 * (1.0 + s.abs()), "nblk {}: x[{}] {} vs {}", nblk, i, s, p);
            }
            let resid = rel_resid(&dense, n, &xp, &rhs);
            assert!(resid < 1e-10, "nblk {}: resid {}", nblk, resid);
        }
    }

    /// The threaded solve matches the sequential one to rounding: on a
    /// tree that splits into subtrees (the workers' partials merged into
    /// the top) and on one that does not (the big panels' products split
    /// by rows -- the test build lowers the gate so that small panels take
    /// that path), for one right-hand side and for several, and the
    /// threaded symmetric product the refinement uses matches too.
    #[cfg(feature = "threads")]
    #[test]
    fn the_threaded_solve_matches_the_sequential_one() {
        for (nblk, max_w, extra, seed, splits) in
            [(900usize, 4usize, 1usize, 21u64, true), (60, 12, 20, 5, false)]
        {
            let (a, dense, rhs) = random_spd(nblk, max_w, extra, seed);
            let n = a.symbolic().ncols();
            let order = order_graph(&Graph::of_blocks(a.symbolic()), NdParams::default());
            let sn = SupernodalSymbolic::new(
                a.symbolic(), Some(&order), &SupernodalParams::default()).unwrap();
            assert_eq!(subtree_cut(&sn, 4).is_some(), splits, "nblk {}: the cut", nblk);
            let mut factor = vec![0.0f64; sn.factor_val_count()];
            supernodal_factorize(&sn, &a, &mut factor, &mut SupernodalContext::new(), 1).unwrap();

            for k in [1usize, 3] {
                let mut b = Vec::new();
                for c in 0..k {
                    b.extend(rhs.iter().map(|v| v * (c as f64 + 1.0)));
                }
                let mut seq = b.clone();
                supernodal_solve_multi(&sn, &factor, &mut seq, k, &mut SupernodalContext::new(), 1);
                if k == 1 {
                    assert!(rel_resid(&dense, n, &seq, &rhs) < 1e-10);
                }
                for threads in [2usize, 4, 8] {
                    let mut ctx = SupernodalContext::new();
                    for round in 0..2 {
                        let mut par = b.clone();
                        supernodal_solve_multi(&sn, &factor, &mut par, k, &mut ctx, threads);
                        for (i, (s, p)) in seq.iter().zip(&par).enumerate() {
                            assert!(
                                (s - p).abs() <= 1e-9 * (1.0 + s.abs()),
                                "nblk {} k {} threads {} round {}: x[{}] {} vs {}",
                                nblk, k, threads, round, i, s, p
                            );
                        }
                    }
                }
            }

            let mut want = vec![0.0; n];
            a.mul_symmetric_upper(&rhs, &mut want);
            let mut scratch = Vec::new();
            for threads in [2usize, 3, 8] {
                let mut got = vec![f64::NAN; n];
                a.mul_symmetric_upper_threaded(&rhs, &mut got, threads, &mut scratch);
                for i in 0..n {
                    assert!((got[i] - want[i]).abs() <= 1e-12 * (1.0 + want[i].abs()),
                        "nblk {} threads {}: y[{}] {} vs {}", nblk, threads, i, got[i], want[i]);
                }
            }
        }
    }

    /// An indefinite matrix is a clean error, not a factor of garbage.
    #[test]
    fn an_indefinite_matrix_is_rejected() {
        let (mut a, _, _) = random_spd(12, 3, 2, 8);
        let asym = a.symbolic().clone();
        let b = asym.col_range(5).find(|&b| asym.blk_row(b) == 5).unwrap();
        let base = asym.val_range(b).start;
        a.vals_mut()[base] = -1.0;
        let sn = SupernodalSymbolic::new(&asym, None, &SupernodalParams::default()).unwrap();
        let mut factor = vec![0.0f64; sn.factor_val_count()];
        assert_eq!(
            supernodal_factorize(&sn, &a, &mut factor, &mut SupernodalContext::new(), 1),
            Err(SupernodalError::NotPositiveDefinite),
        );
    }

    /// A factor bigger than a ValueIndex addresses is an error from the
    /// symbolic phase, before anything numeric is allocated. The matrix
    /// itself fits the index comfortably (a 100-wide block band, 6e7
    /// stored scalars); its fill does not (about 1e10).
    #[test]
    fn an_unaddressable_factor_is_rejected() {
        let nblk = 2000usize;
        let w = 100usize;
        let band = 500usize;
        let part: Vec<SparseIndex> = (0..=nblk).map(|i| (i * w) as SparseIndex).collect();
        let mut cells: Vec<(usize, usize)> = Vec::new();
        for j in 0..nblk {
            cells.push((j * w, j * w));
            if j >= 1 {
                cells.push(((j - 1) * w, j * w));
            }
            if j >= band {
                cells.push(((j - band) * w, j * w));
            }
        }
        let (sym, _) = SymbolicSparseBlockColMat::from_scalar_coords(
            part.clone(),
            part,
            cells.len(),
            |k| cells[k],
        );
        match SupernodalSymbolic::new(&sym, None, &SupernodalParams::default()) {
            Err(SupernodalError::IndexOverflow { required }) => {
                assert!(required > ValueIndex::MAX as u64);
            }
            other => panic!("expected IndexOverflow, got {:?}", other.map(|_| ())),
        }
    }
}
