//! The plans of a reduction in batches ([`GpuSchurParams::batches`]): which
//! eliminated blocks go together, and a plan for each batch, over the kept
//! blocks and the tiles of S it touches.

use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use arael_faer::supernodal::nd_block_order;

use super::*;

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
}

impl From<SchurPlan> for Plans {
    fn from(base: SchurPlan) -> Self {
        Plans { base, batches: Vec::new() }
    }
}

impl Plans {
    /// The plans of `sym`, the reduction of a matrix of block structure
    /// `hsym`, as `params` has it: at once or in batches.
    pub fn of(sym: &SchurSymbolic<SparseIndex>, hsym: &SymbolicSparseBlockColMat<SparseIndex>, params: &GpuSchurParams) -> Result<Self, GpuError> {
        if params.batches < 2 || sym.elim_diag().is_empty() {
            return Ok(SchurPlan::reduction(sym, hsym, params.threads, PLAN_MIN_OBSERVERS)?.into());
        }
        Self::in_batches(sym, hsym, params.batches as usize, params.threads)
    }

    /// The plans with the eliminated blocks: the batches', or the whole
    /// reduction's.
    pub fn eliminating(&self) -> &[SchurPlan] {
        if self.batches.is_empty() { std::slice::from_ref(&self.base) } else { &self.batches }
    }

    fn in_batches(sym: &SchurSymbolic<SparseIndex>, hsym: &SymbolicSparseBlockColMat<SparseIndex>, count: usize, threads: usize) -> Result<Self, GpuError> {
        let mut batches = on_threads(cut_batches(sym, count), threads, |slots| batch_plan(sym, hsym, &slots))?;
        let mut base = SchurPlan::kept(sym, hsym)?;
        // before any offset into these arrays is narrowed to u32
        check_values("the eliminated blocks' factors", batches.iter().map(|b| b.dfac_len as u64).sum())?;
        for b in &mut batches {
            // the batch's factors and z follow the earlier batches'
            let se = b.words[SE] as usize;
            for r in b.words[se..][..SE_REC * b.ne as usize].chunks_mut(SE_REC) {
                r[SE_DFAC_OFF] += base.dfac_len as u32;
                r[SE_Z_OFF] += base.z_len as u32;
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
        Ok(Plans { base, batches })
    }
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

/// The plan of the eliminated blocks `slots` of `sym` alone. Its factors'
/// and z's offsets start at 0 ([`Plans::in_batches`] moves them).
fn batch_plan(sym: &SchurSymbolic<SparseIndex>, hsym: &SymbolicSparseBlockColMat<SparseIndex>, slots: &[u32]) -> Result<SchurPlan, GpuError> {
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
    let (obs_w, obs_ca_off, obs_orig_off) = (of_observers(sym.obs_w()), of_observers(sym.obs_ca_off()), of_observers(sym.obs_orig_off()));
    let words = SchurPlan::plan_words(slots.len(), obs_local.len(), kept.len(), tiles.of_s.len(), pairs)?;
    let elim = Elimination {
        elim_diag: &elim_diag,
        elim_w: &elim_w,
        elim_obs_ptr: &obs_ptr,
        obs_w: &obs_w,
        obs_ca_off: &obs_ca_off,
        obs_trans: &obs_trans,
        obs_orig_off: &obs_orig_off,
        obs_kept: &obs_local,
        kept: kept.iter().map(|&k| sym.kept[k as usize]).collect::<Vec<_>>().into(),
        s: &tiles.structure,
        // H's kept-kept tiles are in S before the first batch
        copy_src: std::borrow::Cow::Borrowed(&[]),
        copy_dst: std::borrow::Cow::Borrowed(&[]),
        pairs,
        tile_pairs: std::borrow::Cow::Borrowed(&tiles.pairs),
    };
    let mut plan = SchurPlan::build(words, &elim, hsym, 1, PLAN_MIN_OBSERVERS)?;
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

#[cfg(test)]
mod tests {
    use super::super::tests::{device, err_max, factor, forms, setup, solve_settings, wides_and_forms};
    use super::*;
    use crate::cg::{GpuCg, GpuCgParams};
    use crate::test_util::{ba_like, ba_like_shared, ba_like_uniform, rel_residual, wide, wides};
    use arael_faer::cg::CgParams;
    use arael_faer::schur::{SchurContext, schur_reduce, schur_symbolic};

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
