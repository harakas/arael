//! The plans of a reduction in batches ([`GpuSchurParams::batches`]): which
//! eliminated blocks go together, and a plan for each batch, over the kept
//! blocks and the tiles of S it touches.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

use arael_faer::supernodal::nd_block_order;

use super::*;

/// Where H's values go when its coupling tiles (a kept and an eliminated
/// block's) are formed a batch of eliminated blocks at a time
/// ([`GpuSchur::with_formed_couplings`]). The other tiles, the kept blocks'
/// and the eliminated blocks' diagonal ones, are kept for the whole solve; a
/// batch's coupling tiles lie one after another from wherever the batch's
/// start.
///
/// ```text
/// // value v of block b of H, of the values hsym.val_range(b)
/// at[b] + (v - hsym.val_range(b).start)
/// // of the values kept when both its blocks are kept or b is a diagonal
/// // tile, else of its batch's couplings
/// ```
#[doc(hidden)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SplitH {
    /// Per block of H, where its values start.
    pub at: Vec<u32>,
    /// Per block row of H, the batch that eliminates it, [`SplitH::KEPT`]
    /// for a kept block.
    pub batch: Vec<u32>,
    /// The values kept.
    pub kept: usize,
    /// Per batch, the values of its coupling tiles.
    pub couplings: Vec<usize>,
}

impl SplitH {
    /// The batch of a kept block.
    pub const KEPT: u32 = u32::MAX;

    /// Where the values of `hsym` go with the blocks that `sym` eliminates
    /// in `batches` batches, as [`GpuSchur::with_formed_couplings`] has
    /// them.
    pub fn of(sym: &SchurSymbolic<SparseIndex>, hsym: &SymbolicSparseBlockColMat<SparseIndex>, batches: u32, threads: usize) -> Result<Self, GpuError> {
        split_h(sym, hsym, &cut_batches(sym, batches as usize), threads)
    }

    /// Where value `v` of H goes, of its block `b` of `hsym`.
    pub fn moved(&self, hsym: &SymbolicSparseBlockColMat<SparseIndex>, b: usize, v: usize) -> usize {
        self.at[b] as usize + (v - hsym.val_range(b).start)
    }
}

/// The plans of a reduction.
pub(super) struct Plans {
    /// The kept blocks and every tile of S; the eliminated blocks too where
    /// they are reduced at once. In batches, its counts and lengths of the
    /// eliminated blocks' arrays are the batches' in all, W's length the
    /// longest batch's, its widest blocks the widest of any batch.
    pub base: SchurPlan,
    /// The batches' plans, in the order they are reduced; empty where the
    /// eliminated blocks are reduced at once. Value offsets (in H, S, the
    /// eliminated blocks' factors and z) and offsets of the gradient, the
    /// step and the reduced vector are the whole reduction's, W's offsets the
    /// batch's own; blocks, observers and tiles are numbered within the
    /// batch.
    pub batches: Vec<SchurPlan>,
    /// Where H's values are, when the caller forms its couplings: the plans'
    /// offsets in H are those.
    pub split: Option<SplitH>,
}

impl From<SchurPlan> for Plans {
    fn from(base: SchurPlan) -> Self {
        Plans { base, batches: Vec::new(), split: None }
    }
}

impl Plans {
    /// The plans of `sym`, the reduction of a matrix of block structure
    /// `hsym`, as `params` has it: at once or in batches.
    pub fn of(sym: &SchurSymbolic<SparseIndex>, hsym: &SymbolicSparseBlockColMat<SparseIndex>, params: &GpuSchurParams) -> Result<Self, GpuError> {
        if params.batches < 2 || sym.elim_diag().is_empty() {
            return Ok(SchurPlan::reduction(sym, hsym, params.threads, PLAN_MIN_OBSERVERS)?.into());
        }
        Self::in_batches(sym, hsym, params.batches as usize, params.threads, false)
    }

    /// The plans of `sym` in batches, H's couplings formed by the caller.
    pub fn forming(sym: &SchurSymbolic<SparseIndex>, hsym: &SymbolicSparseBlockColMat<SparseIndex>, params: &GpuSchurParams) -> Result<Self, GpuError> {
        Self::in_batches(sym, hsym, params.batches as usize, params.threads, true)
    }

    /// The plans with the eliminated blocks: the batches', or the whole
    /// reduction's.
    pub fn eliminating(&self) -> &[SchurPlan] {
        if self.batches.is_empty() { std::slice::from_ref(&self.base) } else { &self.batches }
    }

    fn in_batches(sym: &SchurSymbolic<SparseIndex>, hsym: &SymbolicSparseBlockColMat<SparseIndex>, count: usize, threads: usize, forming: bool) -> Result<Self, GpuError> {
        // one record width for the kernels, which take every batch
        let so_rec = so_rec(sym.elim_w());
        let cut = cut_batches(sym, count);
        let split = if forming { Some(split_h(sym, hsym, &cut, threads)?) } else { None };
        let mut batches = on_threads(cut, threads, |slots| batch_plan(sym, hsym, &slots, so_rec, split.is_some()))?;
        let mut base = SchurPlan { so_rec, ..SchurPlan::kept(sym, hsym)? };
        if let Some(split) = &split {
            let copies = base.words[ST_COPY_OFF] as usize;
            for (&src, &dst) in sym.copy_tiles().0.iter().zip(sym.copy_tiles().1) {
                base.words[copies + dst as usize] = split.at[src as usize];
            }
        }
        // before any offset into these arrays is narrowed to u32
        check_values("the eliminated blocks' factors", batches.iter().map(|b| b.dfac_len as u64).sum())?;
        for b in &mut batches {
            // the batch's factors and z follow the earlier batches'
            let se = b.words[SE] as usize;
            for (r, &e) in b.words[se..][..SE_REC * b.ne as usize].chunks_mut(SE_REC).zip(&b.elim_blk) {
                r[SE_DFAC_OFF] += base.dfac_len as u32;
                r[SE_Z_OFF] += base.z_len as u32;
                if let Some(split) = &split {
                    r[SE_DIAG_OFF] = split.at[block_of(hsym, e as usize, e as usize)];
                }
            }
            base.dfac_len += b.dfac_len;
            base.z_len += b.z_len;
            base.w_len = base.w_len.max(b.w_len);
            base.np += b.np;
            base.ew_max = base.ew_max.max(b.ew_max);
            base.kw_max = base.kw_max.max(b.kw_max);
            base.elim_blk.append(&mut b.elim_blk);
        }
        (base.ew_cap, base.kw_cap) = (round_cap(base.ew_max), round_cap(base.kw_max));
        Ok(Plans { base, batches, split })
    }
}

/// The stored block of H at block row `r` and column `c`.
fn block_of(hsym: &SymbolicSparseBlockColMat<SparseIndex>, r: usize, c: usize) -> usize {
    let column = hsym.col_range(c);
    column.start + hsym.parts().3[column].binary_search(&(r as SparseIndex)).expect("a stored block of H")
}

/// Where H's values go with the eliminated blocks in the batches `cut`: the
/// kept blocks' tiles, then the diagonal tiles batch after batch; a batch's
/// couplings in the order of its observers.
fn split_h(sym: &SchurSymbolic<SparseIndex>, hsym: &SymbolicSparseBlockColMat<SparseIndex>, cut: &[Vec<u32>], threads: usize) -> Result<SplitH, GpuError> {
    let at: Vec<AtomicU32> = (0..hsym.nblocks()).map(|_| AtomicU32::new(NONE)).collect();
    let mut batch = vec![SplitH::KEPT; hsym.nblk_cols()];
    let mut kept = 0usize;
    let mut keep = |t: usize| {
        at[t].store(kept as u32, Ordering::Relaxed);
        kept += hsym.val_range(t).len();
    };
    sym.copy_tiles().0.iter().for_each(|&t| keep(t as usize));
    for (b, slots) in cut.iter().enumerate() {
        for &e in slots {
            let t = sym.elim_diag()[e as usize] as usize;
            batch[hsym.blk_row(t)] = b as u32;
            keep(t);
        }
    }
    let couplings = on_threads(cut.iter().collect(), threads, |slots: &Vec<u32>| {
        let mut len = 0usize;
        for &e in slots {
            let row = hsym.blk_row(sym.elim_diag()[e as usize] as usize);
            for o in sym.elim_obs_ptr()[e as usize] as usize..sym.elim_obs_ptr()[e as usize + 1] as usize {
                let k = sym.kept[sym.obs_kept()[o] as usize] as usize;
                // the tile is stored in the column of the later block
                let (r, c) = if sym.obs_trans()[o] { (row, k) } else { (k, row) };
                let t = block_of(hsym, r, c);
                debug_assert_eq!(hsym.val_range(t).start, sym.obs_ca_off()[o] as usize);
                at[t].store(len as u32, Ordering::Relaxed);
                len += hsym.val_range(t).len();
            }
        }
        check_values("the couplings of a batch", len as u64)?;
        Ok(len)
    })?;
    let at: Vec<u32> = at.into_iter().map(AtomicU32::into_inner).collect();
    assert!(!at.contains(&NONE), "every block of H is the kept blocks', an eliminated block's own or a coupling");
    Ok(SplitH { at, batch, kept, couplings })
}

/// The batches' plans as the device holds them, made on up to `threads`
/// threads.
pub(super) fn placed(batches: Vec<SchurPlan>, cut: &TileCut, threads: usize) -> Result<Vec<PlacedPlan>, GpuError> {
    on_threads(batches, threads, |mut p| PlacedPlan::new(&mut p, cut))
}

/// `f` of each of `items`, in their order, on up to `threads` threads of the
/// worker pool: an item a task, taken by the threads as they come free.
fn on_threads<T: Send, U: Send>(items: Vec<T>, threads: usize, f: impl Fn(T) -> Result<U, GpuError> + Sync) -> Result<Vec<U>, GpuError> {
    enum Slot<T, U> {
        Item(T),
        Taken,
        Done(Result<U, GpuError>),
    }
    let slots: Vec<Mutex<Slot<T, U>>> = items.into_iter().map(|t| Mutex::new(Slot::Item(t))).collect();
    let next = AtomicUsize::new(0);
    let lock = |i: usize| slots[i].lock().unwrap_or_else(|e| e.into_inner());
    arael_faer::pool::run(threads.clamp(1, slots.len().max(1)), &|_| {
        while let Some(i) = Some(next.fetch_add(1, Ordering::Relaxed)).filter(|&i| i < slots.len()) {
            let taken = std::mem::replace(&mut *lock(i), Slot::Taken);
            if let Slot::Item(item) = taken {
                let done = f(item);
                *lock(i) = Slot::Done(done);
            }
        }
    });
    let done = slots.into_iter().map(|s| match s.into_inner().unwrap_or_else(|e| e.into_inner()) {
        Slot::Done(r) => r,
        _ => unreachable!("every item was taken and done"),
    });
    done.collect()
}

/// The eliminated blocks of `sym` in at most `count` batches of about equal
/// pairs, as slots, each batch's ascending.
///
/// The blocks are taken by the first of their kept blocks in a nested
/// dissection order of S. That order puts the kept blocks of one part of the
/// problem together, and what joins the parts after them: a batch of blocks
/// next to each other touches few tiles of S outside its own part.
fn cut_batches(sym: &SchurSymbolic<SparseIndex>, count: usize) -> Vec<Vec<u32>> {
    let (ptr, kept) = (sym.elim_obs_ptr(), sym.obs_kept());
    let (ne, nk) = (sym.elim_diag().len(), sym.kept.len());
    let mut place = vec![0u32; nk];
    for (at, &k) in nd_block_order(&sym.s).iter().enumerate() {
        place[k] = at as u32;
    }
    let observers = |e: usize| ptr[e] as usize..ptr[e + 1] as usize;
    // a counting sort by the first place; a block without observers is last
    let first: Vec<u32> = (0..ne).map(|e| kept[observers(e)].iter().map(|&k| place[k as usize]).min().unwrap_or(nk as u32)).collect();
    let mut at = vec![0usize; nk + 2];
    for &f in &first {
        at[f as usize + 1] += 1;
    }
    for p in 0..=nk {
        at[p + 1] += at[p];
    }
    let mut sorted = vec![0u32; ne];
    for (e, &f) in first.iter().enumerate() {
        sorted[at[f as usize]] = e as u32;
        at[f as usize] += 1;
    }
    // a batch ends where the pairs so far reach another share of them
    let (total, count) = ((sym.pair_count() as u128).max(1), count as u128);
    let mut out: Vec<Vec<u32>> = Vec::new();
    let (mut from, mut pairs, mut shares) = (0, 0u128, 0u128);
    for i in 0..ne {
        let m = observers(sorted[i] as usize).len() as u128;
        pairs += m * (m + 1) / 2;
        let reached = pairs * count / total;
        if i + 1 == ne || (reached > shares && reached < count) {
            out.push(sorted[from..=i].to_vec());
            (from, shares) = (i + 1, reached);
        }
    }
    for b in &mut out {
        b.sort_unstable();
    }
    out
}

/// The plan of the eliminated blocks `slots` of `sym` alone, `so_rec` words
/// an observer's record. Its factors' and z's offsets start at 0
/// ([`Plans::in_batches`] moves them). With `forming` its coupling tiles are
/// where [`split_h`] puts them.
fn batch_plan(sym: &SchurSymbolic<SparseIndex>, hsym: &SymbolicSparseBlockColMat<SparseIndex>, slots: &[u32], so_rec: usize, forming: bool) -> Result<SchurPlan, GpuError> {
    let s = &sym.s;
    let (ptr, obs_kept) = (sym.elim_obs_ptr(), sym.obs_kept());
    let observers = |e: u32| ptr[e as usize] as usize..ptr[e as usize + 1] as usize;
    // the kept blocks the batch touches, numbered in their order
    let mut local = vec![NONE; sym.kept.len()];
    for &e in slots {
        for &k in &obs_kept[observers(e)] {
            local[k as usize] = 0;
        }
    }
    let mut kept: Vec<u32> = Vec::new();
    for (k, l) in local.iter_mut().enumerate().filter(|(_, l)| **l == 0) {
        *l = kept.len() as u32;
        kept.push(k as u32);
    }
    let of_blocks = |v: &[SparseIndex]| -> Vec<SparseIndex> { slots.iter().map(|&e| v[e as usize]).collect() };
    let of_observers = |v: &[SparseIndex]| -> Vec<SparseIndex> { slots.iter().flat_map(|&e| v[observers(e)].iter().copied()).collect() };
    let mut obs_ptr: Vec<SparseIndex> = vec![0];
    let mut pairs = 0usize;
    for &e in slots {
        let m = observers(e).len();
        obs_ptr.push(obs_ptr[obs_ptr.len() - 1] + m as SparseIndex);
        pairs += m * (m + 1) / 2;
    }
    let obs_trans: Vec<bool> = slots.iter().flat_map(|&e| sym.obs_trans()[observers(e)].iter().copied()).collect();
    let obs_local: Vec<SparseIndex> = slots.iter().flat_map(|&e| obs_kept[observers(e)].iter().map(|&k| local[k as usize])).collect();
    let tiles = BatchTiles::count(s, &local, &kept, &obs_ptr, &obs_local);
    let (elim_diag, elim_w) = (of_blocks(sym.elim_diag()), of_blocks(sym.elim_w()));
    let (obs_w, mut obs_ca_off) = (of_observers(sym.obs_w()), of_observers(sym.obs_ca_off()));
    if forming {
        let mut at = 0;
        for (slot, &we) in elim_w.iter().enumerate() {
            for o in obs_ptr[slot] as usize..obs_ptr[slot + 1] as usize {
                obs_ca_off[o] = at;
                at += obs_w[o] * we;
            }
        }
    }
    let elim = Elimination {
        elim_diag: &elim_diag,
        elim_w: &elim_w,
        elim_obs_ptr: &obs_ptr,
        obs_w: &obs_w,
        obs_ca_off: &obs_ca_off,
        obs_trans: &obs_trans,
        obs_kept: &obs_local,
        so_rec,
        kept: kept.iter().map(|&k| sym.kept[k as usize]).collect::<Vec<_>>().into(),
        s: &tiles.structure,
        copies: None,
        pairs,
        tile_pairs: std::borrow::Cow::Borrowed(&tiles.pairs),
    };
    let mut plan = SchurPlan::build(elim.counts().words()?, &elim, hsym, 1, PLAN_MIN_OBSERVERS)?;
    // the tiles and the kept blocks' parts of the vectors are S's
    let (vals, offs) = (plan.words[ST_VAL_OFF] as usize, plan.words[SK_S_OFF] as usize);
    for (at, &t) in plan.words[vals..].iter_mut().zip(&tiles.of_s) {
        *at = s.val_range(t as usize).start as u32;
    }
    for (at, &k) in plan.words[offs..].iter_mut().zip(&kept) {
        *at = s.col_part()[k as usize];
    }
    Ok(plan)
}

/// The tiles of S a batch's pairs touch.
struct BatchTiles {
    /// Their structure over the batch's kept blocks.
    structure: SymbolicSparseBlockColMat<SparseIndex>,
    /// Per tile: the tile of S it is, and the batch's pairs in it.
    of_s: Vec<u32>,
    pairs: Vec<u32>,
}

impl BatchTiles {
    /// The tiles of `s` the pairs of a batch's observers touch: `kept` the
    /// batch's kept blocks and `local` their numbers in the batch (NONE for
    /// the others), `obs_ptr` the eliminated blocks' first observers,
    /// `obs_kept` the observers' kept blocks in the batch's numbers,
    /// ascending within an eliminated block.
    fn count(s: &SymbolicSparseBlockColMat<SparseIndex>, local: &[u32], kept: &[u32], obs_ptr: &[SparseIndex], obs_kept: &[SparseIndex]) -> Self {
        // the observers by kept block, each with its eliminated block's first
        let mut at = vec![0usize; kept.len() + 1];
        for &k in obs_kept {
            at[k as usize + 1] += 1;
        }
        for k in 0..kept.len() {
            at[k + 1] += at[k];
        }
        let mut lists = vec![(0u32, 0u32); obs_kept.len()];
        let mut fill = at.clone();
        for w in obs_ptr.windows(2) {
            for o in w[0]..w[1] {
                let f = &mut fill[obs_kept[o as usize] as usize];
                lists[*f] = (w[0], o);
                *f += 1;
            }
        }
        // column by column of S: each row's place in the column, then the
        // column's pairs by place
        let mut place = vec![0u32; kept.len()];
        let mut count: Vec<u32> = Vec::new();
        let (mut part, mut col_ptr, mut rows, mut val_ptr) = (vec![0u32], vec![0u32], Vec::new(), vec![0u32]);
        let (mut of_s, mut pairs) = (Vec::new(), Vec::new());
        for (k, &col) in kept.iter().enumerate() {
            let column = s.col_range(col as usize);
            for (i, t) in column.clone().enumerate() {
                let row = local[s.blk_row(t)];
                if row != NONE {
                    place[row as usize] = i as u32;
                }
            }
            count.clear();
            count.resize(column.len(), 0);
            for &(first, o) in &lists[at[k]..at[k + 1]] {
                for &row in &obs_kept[first as usize..=o as usize] {
                    count[place[row as usize] as usize] += 1;
                }
            }
            for (t, &n) in column.zip(&count).filter(|(_, n)| **n != 0) {
                let (wr, wc) = s.block_dims(t);
                rows.push(local[s.blk_row(t)]);
                val_ptr.push(val_ptr[val_ptr.len() - 1] + (wr * wc) as u32);
                of_s.push(t as u32);
                pairs.push(n);
            }
            part.push(part[k] + s.col_span(col as usize).len() as u32);
            col_ptr.push(rows.len() as u32);
        }
        BatchTiles { structure: SymbolicSparseBlockColMat::new_checked(part.clone(), part, col_ptr, rows, val_ptr), of_s, pairs }
    }
}

#[cfg(all(test, any(feature = "cuda", feature = "hip", feature = "cpu", all(feature = "metal", target_vendor = "apple"))))]
mod tests {
    use super::super::tests::{device, err_max, factor, forms, setup, solve_settings, wides_and_forms};
    use super::*;
    use crate::cg::{GpuCg, GpuCgParams};
    use crate::test_util::{ba_like, ba_like_shared, ba_like_uniform, rel_residual, wide, wides};
    use arael_faer::cg::CgParams;
    use arael_faer::schur::{SchurContext, schur_reduce, schur_symbolic};
    use arael_faer::supernodal::SupernodalSymbolic;

    fn batched(batches: u32) -> GpuSchurParams {
        GpuSchurParams { batches, ..Default::default() }
    }

    /// Every eliminated block is in one batch, the batches have about equal
    /// pairs, and the batches' plans have the pairs of every tile of S, at
    /// the tile's place in S, whatever the threads.
    #[test]
    fn the_batches_hold_every_pair_once() {
        for (h, _, _, elim) in [ba_like(60, 900, 3), ba_like_shared(40, 300, 2, 5), ba_like_uniform(40, 300, 7, 5)] {
            let hs = h.symbolic();
            let sym = schur_symbolic(hs, &elim).unwrap();
            let (ne, np) = (sym.elim_diag().len(), sym.pair_count());
            for count in [2, 5, 16, 100_000] {
                let cut = cut_batches(&sym, count);
                assert!(cut.len() <= count && cut.len() >= count.min(ne) / 2, "{count}: {} batches of {ne} blocks", cut.len());
                assert!(cut.iter().all(|b| b.is_sorted() && !b.is_empty()));
                let mut all: Vec<u32> = cut.concat();
                all.sort_unstable();
                assert!(all.iter().copied().eq(0..ne as u32), "{count}: every block in one batch");
                let plans = Plans::of(&sym, hs, &batched(count as u32)).unwrap();
                let again = Plans::of(&sym, hs, &GpuSchurParams { threads: 3, ..batched(count as u32) }).unwrap();
                assert!(plans.batches.iter().zip(&again.batches).all(|(a, b)| a.words == b.words), "{count}: the plan of three threads");
                assert_eq!((plans.batches.len(), plans.base.ne, plans.base.np), (cut.len(), 0, np));
                // a tile's place in S to its pairs
                let of_s: std::collections::HashMap<u32, usize> = (0..sym.s.nblocks()).map(|t| (sym.s.val_range(t).start as u32, t)).collect();
                let mut pairs = vec![0u32; sym.s.nblocks()];
                for (b, slots) in plans.batches.iter().zip(&cut) {
                    if count <= 16 {
                        assert!((b.np as f64) < 1.5 * np as f64 / count as f64 + 10.0, "{count}: a batch of {} pairs of {np}", b.np);
                    }
                    assert_eq!(b.ne as usize, slots.len());
                    let at = |slot: usize, n: usize| &b.words[b.words[slot] as usize..][..n];
                    let (vals, ptr) = (at(ST_VAL_OFF, b.nt as usize), at(ST_PAIR_PTR, b.nt as usize + 1));
                    for (t, v) in vals.iter().enumerate() {
                        assert!(ptr[t + 1] > ptr[t], "a batch has the tiles its pairs touch");
                        pairs[of_s[v]] += ptr[t + 1] - ptr[t];
                    }
                }
                assert_eq!(pairs, sym.tile_pairs(), "{count}: every pair once, in its tile");
            }
        }
    }

    /// S and the reduced right-hand side of a reduction in batches are the
    /// CPU's: in every wide scalar and in f32, in each form of S, over blocks
    /// of one size and of several, with tiles whole, split over a block's
    /// units and cut into parts; twice, as the second reduction starts from
    /// what the first left.
    #[test]
    fn batches_reduce_as_the_cpu() {
        let dev = device();
        for (h, _, rhs, elim) in [ba_like_shared(40, 300, 2, 5), ba_like_uniform(40, 300, 7, 5)] {
            let sym = schur_symbolic(h.symbolic(), &elim).unwrap();
            let mut s_cpu = sym.alloc_s::<f64>();
            let mut rhs_cpu = vec![0.0f64; sym.kept_size()];
            schur_reduce(&sym, &h, &rhs, &mut SchurContext::new(), &mut s_cpu, &mut rhs_cpu).unwrap();
            for (wide, form) in wides_and_forms(&dev) {
                for f32_reduction in [false, true] {
                    for (batches, split_pairs, part_pairs) in [(2, 128, 0), (7, 3, 0), (7, 128, 10), (100_000, 128, 0)] {
                        let params = GpuSchurParams { batches, split_pairs, part_pairs, min_part_pairs: part_pairs, f32_reduction, tile_groups: Some(1), kept_warps: Some(2), ..form };
                        let mut g = GpuSchur::with_params(&dev, &sym, h.symbolic(), wide, &params).unwrap();
                        assert!(g.batches() > 1 && g.batches() <= batches as usize);
                        assert_eq!(g.cut_tiles().0 > 0, part_pairs > 0);
                        for _ in 0..2 {
                            g.reduce(h.vals(), &rhs).unwrap();
                            let (s, r) = g.download().unwrap();
                            let (es, er) = (err_max(&s, s_cpu.vals()), err_max(&r, &rhs_cpu));
                            let tol = if f32_reduction { 4e-6 } else { 1e-12 };
                            assert!(es < tol && er < tol, "{wide:?}, {params:?}: S err/max {es}, rhs err/max {er}");
                        }
                    }
                }
            }
        }
    }

    /// The whole solve in batches solves the system: with each factor, run
    /// and replayed, and with conjugate gradients; no solve allocates. One
    /// batch, or nothing eliminated, is a reduction at once.
    #[test]
    fn batches_solve_the_whole_system() {
        let dev = device();
        let (h, dense, rhs, _, sym, sn) = setup(40, 300, 9);
        let n = h.symbolic().ncols();
        for wide in wides(&*dev) {
            let mut g = GpuSchur::with_params(&dev, &sym, h.symbolic(), wide, &batched(6)).unwrap();
            assert_eq!(g.batches(), 6);
            for (precision, refine, tol) in solve_settings(&dev) {
                let mut f = factor(&dev, precision, &sn, &sym.s, wide);
                let made = dev.allocations();
                for round in 0..3 {
                    let mut delta = vec![0.0f64; n];
                    g.solve(&mut f, h.vals(), &rhs, refine, &mut delta).unwrap();
                    let res = rel_residual(&dense, n, &delta, &rhs);
                    assert!(res < tol, "{wide:?}, {precision:?}, round {round}: residual {res}");
                }
                assert!(g.replayed());
                assert_eq!(dev.allocations(), made, "no block made by a solve");
            }
            let cg = CgParams { tol: 1e-20, ..Default::default() };
            let mut solver = GpuCg::new(&g, &cg, &GpuCgParams::default()).unwrap();
            let mut delta = vec![0.0f64; n];
            solver.solve(&mut g, h.vals(), &rhs, &mut delta).unwrap();
            let res = rel_residual(&dense, n, &delta, &rhs);
            assert!(res < 1e-9, "{wide:?}, conjugate gradients: residual {res}");
        }
        let whole = GpuSchur::whole_with_params(&dev, h.symbolic(), wide(&*dev), &batched(6)).unwrap();
        assert_eq!(whole.batches(), 1);
        assert_eq!(GpuSchur::with_params(&dev, &sym, h.symbolic(), wide(&*dev), &batched(1)).unwrap().batches(), 1);
    }

    /// A reduction whose couplings the caller forms solves the system: every
    /// value of H is in one place, those kept and each batch's couplings one
    /// after another, and the solve reads no other.
    #[test]
    fn formed_couplings_solve_the_whole_system() {
        let dev = device();
        let mut orders = [false; 2];
        for (h, dense, rhs, elim) in [ba_like(60, 900, 3), ba_like_shared(40, 300, 2, 5), ba_like_uniform(40, 300, 7, 5)] {
            let (hs, n) = (h.symbolic(), h.symbolic().ncols());
            let sym = schur_symbolic(hs, &elim).unwrap();
            sym.obs_trans().iter().for_each(|&t| orders[t as usize] = true);
            let sn = SupernodalSymbolic::new(&sym.s, None, &Default::default()).unwrap();
            for wide in wides(&*dev) {
                let (mut g, split) = GpuSchur::with_formed_couplings(&dev, &sym, hs, wide, &batched(6)).unwrap();
                assert_eq!((g.batches(), split.couplings.len()), (6, 6));
                assert_eq!(split.kept + split.couplings.iter().sum::<usize>(), hs.val_count());
                // H's values as the split has them, NaN where none is put
                let mut kept = vec![f64::NAN; split.kept];
                let mut couplings: Vec<Vec<f64>> = split.couplings.iter().map(|&n| vec![f64::NAN; n]).collect();
                for c in 0..hs.nblk_cols() {
                    for t in hs.col_range(c) {
                        let (a, b) = (split.batch[hs.blk_row(t)], split.batch[c]);
                        let to = if a == b { &mut kept } else { &mut couplings[a.min(b) as usize] };
                        let (at, vals) = (split.at[t] as usize, &h.vals()[hs.val_range(t)]);
                        assert!(to[at..at + vals.len()].iter().all(|v| v.is_nan()), "two blocks in one place");
                        to[at..at + vals.len()].copy_from_slice(vals);
                    }
                }
                assert!(!kept.iter().chain(couplings.iter().flatten()).any(|v| v.is_nan()));
                // each batch's couplings in a place of their own, from a
                // 256-byte boundary
                let size = |n: usize| (8 * n).next_multiple_of(256).max(256);
                let mut block = dev.alloc(split.couplings.iter().map(|&n| size(n)).sum()).unwrap();
                let mut places = vec![0];
                for c in &couplings {
                    let at = places[places.len() - 1];
                    dev.write(&mut block, at, &wide.encode(c)).unwrap();
                    places.push(at + size(c.len()));
                }
                let form = |b: usize| Ok((&block, places[b]));
                let w = dev.alloc(g.external_w_bytes()).unwrap();
                let range = 0..g.external_w_bytes();
                g.upload(&kept, &rhs).unwrap();
                assert!(g.launch_reduce_with_w(&w, range.clone()).is_err() && g.launch_backsub().is_err(), "the couplings are the caller's");
                for (precision, refine, tol) in solve_settings(&dev) {
                    let f = factor(&dev, precision, &sn, &sym.s, wide);
                    for _ in 0..2 {
                        g.launch_reduce_forming(&w, range.clone(), &form).unwrap();
                        g.launch_factored(&f, refine).unwrap();
                        g.launch_backsub_forming(&form).unwrap();
                        let (mut step, mut status) = (vec![0u8; 8 * n], [0u8; STATUS_BYTES]);
                        let ((sb, sa), (tb, ta)) = (g.step_view(), g.status_view());
                        dev.read_many(&mut [(sb, sa, &mut step[..]), (tb, ta, &mut status[..])]).unwrap();
                        g.outcome(&status, refine).unwrap();
                        let mut delta = vec![0.0; n];
                        wide.decode(&step, &mut delta);
                        let res = rel_residual(&dense, n, &delta, &rhs);
                        assert!(res < tol, "{wide:?}, {precision:?}: residual {res}");
                    }
                }
            }
        }
        assert_eq!(orders, [true; 2], "coupling tiles stored either way");
        // a reduction that has its H takes no couplings
        let (h, _, _, _, sym, _) = setup(10, 30, 2);
        let g = GpuSchur::with_params(&dev, &sym, h.symbolic(), wide(&*dev), &batched(4)).unwrap();
        assert!(g.launch_backsub_forming(&|_| unreachable!("nothing to form")).is_err());
    }

    /// A pivot that fails in any batch is reported as its own block.
    #[test]
    fn a_bad_pivot_of_any_batch_names_its_block() {
        let dev = device();
        let (good, _, rhs, elim, sym, _) = setup(10, 30, 2);
        let hs = good.symbolic().clone();
        let mut g = GpuSchur::with_params(&dev, &sym, &hs, wide(&*dev), &batched(4)).unwrap();
        for &e in &elim {
            let t = hs.col_range(e).find(|&b| hs.blk_row(b) == e).unwrap();
            let mut h = good.clone();
            h.vals_mut()[hs.val_range(t).start] = -1.0;
            let err = g.reduce(h.vals(), &rhs).unwrap_err();
            assert!(matches!(err, GpuSchurError::Eliminated { block } if block == e), "block {e}: {err:?}");
        }
        g.reduce(good.vals(), &rhs).unwrap();
    }

    /// Batches hold W and the pairs' records for one batch: the blocks they
    /// are in shrink with the batches. W lent by the caller is a batch's.
    #[test]
    fn batches_take_less_memory() {
        let dev = device();
        let (h, _, _, elim) = ba_like_uniform(60, 3000, 0, 5);
        let sym = schur_symbolic(h.symbolic(), &elim).unwrap();
        for params in forms() {
            let sizes = |batches| {
                let p = GpuSchurParams { batches, ..params };
                let g = GpuSchur::with_external_w(&dev, &sym, h.symbolic(), wide(&*dev), &p).unwrap();
                let records = g.batches.iter().map(|b| b.cur_at - b.pairs_at).max().unwrap();
                (g.external_w_bytes(), records)
            };
            let ((w1, p1), (w8, p8)) = (sizes(1), sizes(8));
            assert!(w8 * 6 < w1 && p8 * 5 < p1, "W {w1} and {w8} bytes, records {p1} and {p8}");
        }
    }
}
