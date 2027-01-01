//! [`DeviceSolver`]: the [`GpuSolver`] on any [`Device`].

use std::sync::Arc;

use arael_faer::bsc::SymbolicSparseBlockColMat;
use arael_faer::cg::CgParams;
use arael_faer::schur::{GroupedLayout, SchurReal, SchurSymbolic};
use arael_faer::{SparseIndex, ValueIndex};
use arael_gpu::lm::{N_SCALARS, S_COST_TRY, S_COST_X, Scalars};
use arael_gpu::schur::{STATUS_BYTES, SplitH};
use arael_gpu::{Arch, Device, GpuCg, GpuCgParams, GpuError, GpuFactor, GpuPrecision, GpuSchur, GpuSchurError, GpuSchurParams, LmVectors, Scope, Values, Vendor, Wide};

use super::{GpuSolver, Method, SolveStats, narrow, resident_attempt};
use crate::device::DeviceRoot;
use crate::device::DeviceAssembly;
use crate::simple_lm::{DeviceFailure, DiagonalFault, GpuSolve, LmProblemInternals, ResidentAttempt};

/// What solves the system, the reduction and the route on one [`Device`].
/// In the order they are dropped: a graph before the blocks it records (the
/// route's record everything, the conjugate gradients' the reduction's
/// blocks, the reduction's the factor's).
pub(crate) struct DeviceSolver<T, D: Device> {
    route: Option<Route<T, D>>,
    /// Conjugate gradients over the reduction, built with it
    /// ([`Solve::Cg`]).
    cg: Option<GpuCg<D>>,
    schur: Option<GpuSchur<D>>,
    /// The form `schur` was last built in, or tried to be, and where H's
    /// values are with a [`Reduction::Formed`].
    how: Reduction,
    split: Option<SplitH>,
    solve: Solve<D>,
    dev: Arc<D>,
    /// The route's wide scalar: the cost's and the loop's scalars'
    /// ([`values`](Self::values) for the vectors, H and the gradient).
    wide: Wide,
    /// Where the device assembly's image is written before it is copied.
    staging: crate::device::Staging,
    /// The reduction in f32 (`GpuSchurParams::f32_reduction`).
    f32_reduction: bool,
    /// The device's work is timed ([`GpuSolver::set_timing`]), its times so
    /// far, and whether a linearization was stamped since they were read.
    timed: bool,
    times: crate::simple_lm::GpuTiming,
    linearized: bool,
}

/// The batches the eliminated blocks are reduced in
/// (`GpuSchurParams::batches`) where the device has no memory for the
/// reduction at once.
const BATCHES: u32 = 16;

/// How the blocks are eliminated, each taking less of the device's memory
/// and more time than the one before.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Reduction {
    /// All together.
    AtOnce,
    /// In [`BATCHES`], the whole of H on the device.
    Batches,
    /// In [`BATCHES`], a batch's couplings in H formed when it is eliminated
    /// (`GpuSchur::with_formed_couplings`, [`DeviceAssembly::in_batches`]).
    Formed,
}

impl Reduction {
    /// The next one that takes less memory. Only the device assembly forms
    /// H's couplings.
    fn smaller(self, device_assembly: bool) -> Option<Reduction> {
        match self {
            Reduction::AtOnce => Some(Reduction::Batches),
            Reduction::Batches if device_assembly => Some(Reduction::Formed),
            _ => None,
        }
    }
}

/// What solves the system on the device ([`Method`]).
enum Solve<D: Device> {
    /// The factor, its solves refined against S under `refine`
    /// (`(max_steps, tolerance)`): under mixed precision, where it is f32.
    Factor { factor: GpuFactor<D>, refine: Option<(usize, f64)> },
    /// Conjugate gradients under these settings, built over the reduction
    /// ([`DeviceSolver::cg`]).
    Cg(CgParams),
}

/// Whether one group should load each Schur pair on the full warp. The
/// product estimate favors two groups on small tiles, but each group
/// needs a second, partly filled load for couplings of 17 to 31 values.
fn prefer_full_warp(arch: &Arch, l2: usize, sym: &SchurSymbolic<SparseIndex>) -> bool {
    if arch.vendor != Vendor::Nvidia || arch.integrated || arch.warp != 32 || l2 == 0 {
        return false;
    }
    let lanes = arch.warp as usize;
    // Even a full warp of doubles per observer must reach the threshold.
    let threshold = l2.saturating_mul(2);
    if sym.obs_w().len() < threshold.div_ceil(lanes * size_of::<f64>()) {
        return false;
    }
    let Some(&ew) = sym.elim_w().first() else { return false };
    if ew == 0 || ew as usize > lanes || !sym.elim_w().iter().all(|&w| w == ew) {
        return false;
    }
    // The Schur kernels round widths up to powers of two starting at four.
    let max_width = lanes / (ew as usize).max(4).next_power_of_two();
    let (s, pairs) = (&sym.s, sym.tile_pairs());
    let mut partial = 0u64;
    let mut other = 0u64;
    for j in 0..s.nblk_cols() {
        let mut col = s.col_range(j);
        let Some(diag) = col.next_back() else { continue };
        if s.blk_row(diag) != j || pairs[diag] == 0 {
            continue;
        }
        let width = s.col_span(j).len();
        if width > max_width {
            return false;
        }
        // A diagonal pair counts one observer. The preceding row counts
        // those also observing j-1. Their W blocks are adjacent, so count
        // just the first block of each run as a scattered load.
        let shared = col.next_back().filter(|&b| s.blk_row(b) + 1 == j).map_or(0, |b| pairs[b]);
        let entries = width * ew as usize;
        let bytes = u64::from(pairs[diag] - shared) * (entries * size_of::<f64>()) as u64;
        if entries > lanes / 2 && entries < lanes {
            partial += bytes;
        } else {
            other += bytes;
        }
    }
    // Keep the product estimate for uniform loads. For mixed loads
    // require at least half the scattered bytes in partial second loads
    // and a working set of at least twice L2 (an empirical margin).
    other > 0 && partial >= other && partial + other >= threshold as u64
}

/// The stamps ([`Device::stamp`]) around a linearization, around an
/// attempt, and within it around the conjugate gradients' iterations.
const LIN: (usize, usize) = (0, 1);
const ATTEMPT: (usize, usize) = (2, 3);
const CG: (usize, usize) = (4, 5);

/// The device assembly of the reduced route and the LM loop's vectors
/// beside it.
struct Route<T, D: Device> {
    /// An attempt's launches and an accept's with the linearization after
    /// it, captured as graphs, with the assembly's generation (and the
    /// diagonal's floor) they were captured against; first, so they are
    /// dropped before the blocks they record. With a factor an attempt is
    /// one graph (damping, solve, trial point, trial cost). With conjugate
    /// gradients, whose iterations are queued between them, it is two:
    /// `attempt_graph` up to the iterations' start, `tail_graph` after
    /// them.
    attempt_graph: Option<(u64, D::Graph)>,
    tail_graph: Option<(u64, D::Graph)>,
    step_graph: Option<((u64, u64), D::Graph)>,
    grouping: Option<Arc<GroupedLayout>>,
    asm: DeviceAssembly<T, D>,
    vec: LmVectors<D>,
    /// The undamped diagonal of the last compute that read it back.
    diag_host: Vec<T>,
    /// What the reads land in, then decoded, before they are narrowed to `T`.
    bytes: Vec<u8>,
    host: Vec<f64>,
    /// H's tile values.
    nh: usize,
    /// The device holds H and the gradient at the loop's parameters.
    live: bool,
    /// The model's data on the device predates this solve.
    stale: bool,
    /// [`LmConfig::min_diagonal`](crate::simple_lm::LmConfig::min_diagonal).
    floor: Option<f64>,
    /// An accepted trial point waits to become the parameters: the next
    /// linearization, or the end of the solve, takes it.
    accept_due: bool,
}

/// `r`'s value, or the failure of the device operation `operation`.
fn on_device<V>(r: Result<V, GpuError>, operation: &'static str) -> Result<V, DeviceFailure> {
    r.map_err(|e| DeviceFailure { operation, message: e.to_string() })
}

/// `pos`, where H's diagonal is in the values of `hsym`, as `split` has it.
fn split_diagonal(split: &SplitH, hsym: &SymbolicSparseBlockColMat<SparseIndex>, pos: &[ValueIndex]) -> Vec<ValueIndex> {
    let mut at = pos.to_vec();
    for c in 0..hsym.nblk_cols() {
        let b = hsym.col_range(c).find(|&b| hsym.blk_row(b) == c).expect("a diagonal block");
        at[hsym.row_span(c)].iter_mut().for_each(|v| *v = split.moved(hsym, b, *v as usize) as ValueIndex);
    }
    at
}

impl<T, D: Device> DeviceSolver<T, D> {
    /// A solver by `method` on `dev`: a factor is built here (its storage
    /// chosen with the reduction), conjugate gradients with the reduction. The reduction and the route built
    /// after it work in `wide`, the route's image staged in `staging`, the
    /// reduction in f32 with `f32_reduction`.
    pub fn new(dev: &Arc<D>, method: Method<'_>, wide: Wide, staging: crate::device::Staging, f32_reduction: bool) -> Result<Self, GpuError> {
        let solve = match method {
            Method::Factor { precision, sn, asym, refine } => {
                let _scope = (Scope::new(&**dev, "setup"), Scope::new(&**dev, "factor"));
                Solve::Factor { factor: GpuFactor::without_storage(dev, precision, sn, asym, &Default::default(), wide)?, refine }
            }
            Method::Cg(params) => Solve::Cg(params),
        };
        Ok(DeviceSolver { route: None, cg: None, schur: None, how: Reduction::AtOnce, split: None, solve, dev: dev.clone(), wide, staging, f32_reduction, timed: false, times: Default::default(), linearized: false })
    }

    /// The scalar of the vectors, H and the gradient: the root's, as the
    /// host keeps them.
    fn values(&self) -> Values {
        Values::of(core::mem::size_of::<T>(), self.wide)
    }
}

/// Append a model vector in device order to the upload buffer.
fn pack<T: SchurReal>(host: &mut Vec<f64>, src: &[T], grouping: Option<&GroupedLayout>) {
    if let Some(layout) = grouping {
        host.extend(layout.to_public().iter().map(|&i| SchurReal::to_f64(src[i as usize])));
    } else {
        host.extend(src.iter().map(|&v| SchurReal::to_f64(v)));
    }
}

/// The values of `ranges` (block, byte offset, count, scalar), read with
/// one wait into `bytes` and decoded into `host`, one range after another.
fn read_values<D: Device>(
    dev: &D,
    ranges: &[(&D::Block, usize, usize, Values)],
    bytes: &mut Vec<u8>,
    host: &mut Vec<f64>,
) -> Result<(), GpuError> {
    bytes.resize(ranges.iter().map(|r| r.2 * r.3.bytes()).sum(), 0);
    let mut reads = Vec::with_capacity(ranges.len());
    let mut rest = &mut bytes[..];
    for &(b, at, n, v) in ranges {
        let (head, tail) = rest.split_at_mut(n * v.bytes());
        reads.push((b, at, head));
        rest = tail;
    }
    dev.read_many(&mut reads)?;
    host.resize(ranges.iter().map(|r| r.2).sum(), 0.0);
    let (mut b, mut h) = (&bytes[..], &mut host[..]);
    for &(_, _, n, v) in ranges {
        let (bh, bt) = b.split_at(n * v.bytes());
        let (hh, ht) = h.split_at_mut(n);
        v.decode(bh, hh);
        (b, h) = (bt, ht);
    }
    Ok(())
}

/// The device found the first fault in solver order. Only later entries
/// with a smaller public index can precede it in the model. Read the
/// span containing those entries once, only on a failed linearization.
#[cold]
fn first_public_fault<'a>(
    to_public: &[u32],
    (index, fault): (usize, DiagonalFault),
    has_floor: bool,
    read: impl FnOnce(std::ops::Range<usize>) -> Result<&'a [f64], DeviceFailure>,
) -> Result<(usize, DiagonalFault), DeviceFailure> {
    let mut first = (to_public[index], fault);
    let mut candidates = (index + 1..to_public.len()).filter(|&j| to_public[j] < first.0);
    if let Some(lo) = candidates.next() {
        let hi = candidates.next_back().unwrap_or(lo) + 1;
        let diagonal = read(lo..hi)?;
        for (&p, &d) in to_public[lo..hi].iter().zip(diagonal) {
            if p < first.0 && let Some(f) = DiagonalFault::check(d, has_floor) {
                first = (p, f);
            }
        }
    }
    Ok((first.0 as usize, first.1))
}

/// An accepted trial point becomes the parameters: the reference rotations
/// moved by its steps (the last gather was the trial point's), the point
/// copied, its rotation steps zeroed.
fn accept_on_device<T: crate::utils::Float, D: Device>(asm: &DeviceAssembly<T, D>, vec: &LmVectors<D>) -> Result<(), GpuError> {
    asm.advance()?;
    vec.accept()?;
    asm.zero_steps(vec.x())
}

/// Run `launches` (kernel launches only) as the graph `slot` holds when it
/// was captured under `key`; otherwise run them, and record them into
/// `slot` while they run.
fn run_graph<D: Device, K: PartialEq>(
    dev: &D,
    slot: &mut Option<(K, D::Graph)>,
    key: K,
    launches: impl Fn() -> Result<(), GpuError>,
) -> Result<(), GpuError> {
    if let Some((k, graph)) = slot.as_ref()
        && *k == key
    {
        return dev.replay(graph);
    }
    *slot = None;
    launches()?;
    *slot = Some((key, dev.capture(&launches)?));
    Ok(())
}

/// Stamp `dev`'s queue at `slot` when its work is `timed`.
fn stamp<D: Device>(dev: &D, timed: bool, slot: usize) -> Result<(), DeviceFailure> {
    if !timed {
        return Ok(());
    }
    on_device(dev.stamp(slot), "timestamp")
}

impl<T: crate::utils::Float, D: Device> DeviceSolver<T, D> {
    /// Add the spans of the stamps made since the last call: an attempt's
    /// when `attempt`, a linearization's when one was stamped. The device
    /// has passed them: the caller has just read from it.
    fn collect(&mut self, attempt: bool) -> Result<(), DeviceFailure> {
        if !self.timed {
            return Ok(());
        }
        let dev = &self.dev;
        let span = |(a, b): (usize, usize)| on_device(dev.span(a, b), "timestamp").map(|s| s.map(std::time::Duration::from_secs_f64));
        if std::mem::take(&mut self.linearized) && let Some(d) = span(LIN)? {
            self.times.assembly += d;
            self.times.assembly_count += 1;
        }
        if attempt && let Some(d) = span(ATTEMPT)? {
            self.times.attempts += d;
            self.times.attempt_count += 1;
        }
        // the iterations of the attempt's conjugate gradients, when it ran
        // any: its rounds since the last attempt
        if attempt && let Some(cg) = self.cg.as_mut() {
            let rounds = cg.take_rounds();
            if rounds > 0 && let Some(d) = span(CG)? {
                self.times.cg += d;
                self.times.cg_rounds += rounds;
            }
        }
        Ok(())
    }

    /// The pending accept applied, without waiting.
    fn settle(&mut self) -> Result<(), DeviceFailure> {
        let r = self.route.as_mut().expect("a device route");
        if std::mem::take(&mut r.accept_due) {
            let _scope = Scope::new(&**r.asm.device(), "accept");
            on_device(accept_on_device(&r.asm, &r.vec), "accept")?;
        }
        Ok(())
    }
}

impl<T: crate::utils::Float + SchurReal, D: Device> DeviceSolver<T, D> {
    /// [`prepare_reduction`](GpuSolver::prepare_reduction) in the form `how`.
    fn reduction_in(
        &mut self, how: Reduction, schur: Option<&SchurSymbolic<SparseIndex>>, hsym: &SymbolicSparseBlockColMat<SparseIndex>, threads: usize,
        device_assembly: bool,
    ) -> Result<(), GpuError> {
        // the old blocks go first, so the device holds one structure's at a
        // time: a graph before the blocks it records
        self.route = None;
        self.cg = None;
        self.schur = None;
        self.split = None;
        self.how = how;
        let dev = &self.dev;
        let batches = if how == Reduction::AtOnce { 1 } else { BATCHES };
        if batches > 1 {
            // memory is short: no small block in the place of a larger one
            dev.trim()?;
        }
        let _scope = (Scope::new(&**dev, "setup"), Scope::new(&**dev, "reduction"));
        let mut params = GpuSchurParams { f32_reduction: self.f32_reduction, threads, batches, ..Default::default() };
        let values = self.values();
        if let Some(s) = schur
            && values == Values::from(Wide::F64) && !params.f32_reduction
            && matches!(&self.solve, Solve::Factor { factor, refine: None } if factor.precision() == GpuPrecision::F64)
            && prefer_full_warp(dev.arch(), dev.l2_cache_bytes(), s)
        {
            params.tile_groups = Some(1);
        }
        let mut gs = match schur {
            Some(s) if how == Reduction::Formed => {
                let (gs, split) = GpuSchur::with_formed_couplings(dev, s, hsym, values, &params)?;
                self.split = Some(split);
                gs
            }
            Some(s) if device_assembly => GpuSchur::with_external_w(dev, s, hsym, values, &params)?,
            Some(s) => GpuSchur::with_params(dev, s, hsym, values, &params)?,
            None => GpuSchur::whole_with_params(dev, hsym, values, &params)?,
        };
        gs.stamp_solves(self.timed.then_some(ATTEMPT));
        if let Solve::Cg(params) = &self.solve {
            let mut cg = GpuCg::new(&gs, params, &GpuCgParams::default())?;
            cg.stamp_runs(self.timed.then_some(CG));
            self.cg = Some(cg);
        }
        // a device assembly lends the factor its records' space on every
        // attempt; without one the factor keeps its own
        if let Solve::Factor { factor, .. } = &mut self.solve
            && !device_assembly
        {
            factor.own_storage()?;
        }
        self.schur = Some(gs);
        Ok(())
    }

    /// Builds the reduction by `schur` again in a form that takes less memory,
    /// the first the device has the memory for; `false`, with nothing done,
    /// when there is none or nothing is eliminated.
    fn make_room(&mut self, schur: Option<&SchurSymbolic<SparseIndex>>, hsym: &SymbolicSparseBlockColMat<SparseIndex>, threads: usize, device_assembly: bool) -> Result<bool, GpuError> {
        let mut built = Ok(false);
        while let Some(how) = self.how.smaller(device_assembly).filter(|_| schur.is_some()) {
            built = self.reduction_in(how, schur, hsym, threads, device_assembly).map(|()| true);
            if !matches!(built, Err(GpuError::Memory(_))) {
                break;
            }
        }
        built
    }

    /// The route's assembly of `root` and its loop's vectors, for the
    /// reduction that is built.
    #[allow(clippy::too_many_arguments)]
    fn route_blocks(
        &mut self, root: &dyn DeviceRoot<T>, hsym: &SymbolicSparseBlockColMat<SparseIndex>, bdiag_pos: &[ValueIndex], threads: usize,
        structure: &mut Option<crate::device::DeviceStructure>, schur: Option<&SchurSymbolic<SparseIndex>>,
    ) -> Result<(DeviceAssembly<T, D>, LmVectors<D>), GpuError> {
        let (dev, forms, wide, staging, lent) = (self.dev.clone(), crate::device::AssemblyForms::default(), self.wide, self.staging, self.lent_records());
        if let Some(split) = &self.split {
            let vec = LmVectors::new(&dev, &split_diagonal(split, hsym, bdiag_pos), self.values())?;
            let asm = DeviceAssembly::in_batches(&dev, root, hsym, split, threads, wide, staging, structure, forms, lent)?;
            return Ok((asm, vec));
        }
        let vec = LmVectors::new(&dev, bdiag_pos, self.values())?;
        // the same assembly serves a reduction in batches, which takes a
        // smaller place of it
        let less = &mut || match self.how {
            Reduction::AtOnce if schur.is_some() => self.reduction_in(Reduction::Batches, schur, hsym, threads, true).map(|()| Some(self.lent_records())),
            _ => Ok(None),
        };
        let asm = DeviceAssembly::with_lent_records(&dev, root, hsym, threads, wide, staging, structure, forms, lent, less)?;
        Ok((asm, vec))
    }

    /// What the reduction and the factor are lent of the assembly's records.
    fn lent_records(&self) -> crate::device::LentRecords {
        let factor = match &self.solve {
            Solve::Factor { factor, .. } => factor.storage_bytes(),
            Solve::Cg(_) => 0,
        };
        crate::device::LentRecords { w: self.schur.as_ref().map_or(0, |gs| gs.external_w_bytes()), factor }
    }
}

impl<T: crate::utils::Float + SchurReal, D: Device> GpuSolver<T> for DeviceSolver<T, D> {
    fn solve(&self) -> GpuSolve {
        match &self.solve {
            Solve::Factor { factor, .. } => GpuSolve::Factor { f32: factor.precision() == GpuPrecision::F32 },
            Solve::Cg(_) => GpuSolve::ConjugateGradients,
        }
    }

    fn arch(&self) -> &arael_gpu::Arch {
        self.dev.arch()
    }

    fn set_timing(&mut self, on: bool) {
        self.timed = on;
        self.times = Default::default();
        self.linearized = false;
        if let Some(gs) = self.schur.as_mut() {
            gs.stamp_solves(on.then_some(ATTEMPT));
        }
        if let Some(cg) = self.cg.as_mut() {
            cg.stamp_runs(on.then_some(CG));
            cg.take_rounds();
        }
    }

    fn timing(&self) -> Option<crate::simple_lm::GpuTiming> {
        (self.timed && self.times.assembly_count + self.times.attempt_count > 0).then_some(self.times)
    }

    fn prepare_reduction(&mut self, schur: Option<&SchurSymbolic<SparseIndex>>, hsym: &SymbolicSparseBlockColMat<SparseIndex>, threads: usize, device_assembly: bool) -> Result<(), GpuError> {
        match self.reduction_in(Reduction::AtOnce, schur, hsym, threads, device_assembly) {
            Err(e @ GpuError::Memory(_)) => if self.make_room(schur, hsym, threads, device_assembly)? { Ok(()) } else { Err(e) },
            built => built,
        }
    }

    fn reduces(&self) -> bool {
        self.schur.is_some()
    }

    fn f32_reduction(&self) -> bool {
        self.schur.as_ref().is_some_and(|s| s.f32_reduction())
    }

    fn cut_tiles(&self) -> (u32, u32) {
        self.schur.as_ref().map_or((0, 0), |s| s.cut_tiles())
    }

    fn part_size(&self) -> u32 {
        self.schur.as_ref().map_or(0, |s| s.part_size())
    }

    fn tile_order(&self) -> Option<arael_gpu::TileOrder> {
        self.schur.as_ref().and_then(|s| s.tile_order())
    }

    fn wide_factor_levels(&self) -> Option<(usize, u32, u32)> {
        match &self.solve {
            Solve::Factor { factor, .. } => Some(factor.wide_update_levels()),
            Solve::Cg(_) => None,
        }
    }

    fn big_update_targets(&self) -> Option<(usize, usize)> {
        match &self.solve {
            Solve::Factor { factor, .. } => Some(factor.big_update_targets()),
            Solve::Cg(_) => None,
        }
    }

    fn solve_reduced(&mut self, hvals: &[T], grad: &[T], delta: &mut [T]) -> Result<Option<SolveStats>, DeviceFailure> {
        let dev = self.dev.clone();
        let _scope = Scope::new(&*dev, "solve_reduced");
        let gs = self.schur.as_mut().expect("the device reduction is built with the Schur symbolic");
        let solved = match &mut self.solve {
            Solve::Factor { factor, refine } => gs.solve(factor, hvals, grad, *refine, delta).map(SolveStats::Refined),
            Solve::Cg(_) => self.cg.as_mut().expect("conjugate gradients are built with the reduction").solve(gs, hvals, grad, delta).map(SolveStats::Cg),
        };
        let solved = match solved {
            Ok(stats) => Some(stats),
            Err(GpuSchurError::Eliminated { .. } | GpuSchurError::Reduced) => None,
            Err(GpuSchurError::Device(e)) => return on_device(Err(e), "reduced solve"),
        };
        self.collect(true)?;
        Ok(solved)
    }

    fn build_route(
        &mut self, root: &dyn DeviceRoot<T>, hsym: &SymbolicSparseBlockColMat<SparseIndex>,
        bdiag_pos: &[ValueIndex], threads: usize, mut structure: Option<crate::device::DeviceStructure>,
        grouping: Option<Arc<GroupedLayout>>, schur: Option<&SchurSymbolic<SparseIndex>>,
    ) -> Result<(), GpuError> {
        self.route = None;
        if self.schur.is_none() {
            return Ok(());
        }
        let dev = self.dev.clone();
        let _scope = (Scope::new(&*dev, "setup"), Scope::new(&*dev, "route"));
        if let Some(layout) = &grouping {
            let st = structure.get_or_insert_with(|| crate::device::structure_of(root, (threads, crate::device::WALK_MIN)));
            for i in st.idx.iter_mut().flatten() {
                if *i != arael_gpu::FIXED {
                    *i = layout.to_solver()[*i as usize];
                }
            }
        }
        let (mut asm, vec) = loop {
            match self.route_blocks(root, hsym, bdiag_pos, threads, &mut structure, schur) {
                // what the blocks had is free again
                Err(GpuError::Memory(_)) if self.make_room(schur, hsym, threads, true)? => {}
                built => break built?,
            }
        };
        if let Some(layout) = &grouping {
            asm.restore_public_indices(layout);
        }
        self.route = Some(Route {
            grouping,
            attempt_graph: None,
            tail_graph: None,
            step_graph: None,
            asm,
            vec,
            diag_host: vec![T::zero(); bdiag_pos.len()],
            bytes: Vec::new(),
            host: Vec::new(),
            nh: self.split.as_ref().map_or(hsym.val_count(), |s| s.kept),
            live: false,
            stale: false,
            floor: None,
            accept_due: false,
        });
        Ok(())
    }

    fn batches(&self) -> usize {
        self.schur.as_ref().map_or(1, |s| s.batches())
    }

    fn forms_couplings(&self) -> bool {
        self.split.is_some()
    }

    fn has_route(&self) -> bool {
        self.route.is_some()
    }

    fn split_sums(&self) -> crate::device::SplitSums {
        self.route.as_ref().map_or_else(Default::default, |r| r.asm.split_sums())
    }

    fn route_live(&self) -> bool {
        self.route.as_ref().is_some_and(|r| r.live)
    }

    fn mark_stale(&mut self) {
        if let Some(r) = self.route.as_mut() {
            r.stale = true;
        }
    }

    fn route_compute(&mut self, problem: &mut dyn LmProblemInternals<T>, params: &[T], grad: &mut [T]) -> Result<T, DeviceFailure> {
        let (values, wide) = (self.values(), Values::from(self.wide));
        let dev = self.dev.clone();
        let _scope = Scope::new(&*dev, "compute");
        let timed = self.timed;
        let gs = self.schur.as_ref().expect("a device route has its reduction");
        let r = self.route.as_mut().expect("a device route");
        // what the device holds is the last compute's only once this one
        // ends
        r.live = false;
        if r.stale {
            problem.device_root_mut().expect("a device route's problem has a device root").device_update(params);
            on_device(r.asm.refresh(problem.device_root().expect("a device route's problem has a device root")), "upload of the model's data")?;
            r.stale = false;
        }
        let n = grad.len();
        r.host.clear();
        pack(&mut r.host, params, r.grouping.as_deref());
        on_device(r.vec.write_x(&r.host), "upload of the parameters")?;
        let (g, h, cost) = (gs.rhs_target(), gs.h_target(), r.vec.slot(S_COST_X));
        stamp(&*dev, timed, LIN.0)?;
        let queued = r.asm.assemble_at(r.vec.x(), g, n, h, r.nh, cost).and_then(|()| r.vec.gather_diag(h));
        on_device(queued, "assembly")?;
        stamp(&*dev, timed, LIN.1)?;
        let diag = r.vec.diag();
        let read = read_values(&**r.asm.device(), &[(g.0, g.1, n, values), (diag.0, diag.1, n, values), (cost.0, cost.1, 1, wide)], &mut r.bytes, &mut r.host);
        on_device(read, "read of the gradient")?;
        narrow(grad, &r.host[..n], r.grouping.as_deref());
        narrow(&mut r.diag_host, &r.host[n..2 * n], r.grouping.as_deref());
        r.live = true;
        let cost = T::from(r.host[2 * n]).unwrap();
        self.linearized = timed;
        self.collect(false)?;
        Ok(cost)
    }

    fn route_diagonal(&self, diagonal: &mut [T]) {
        diagonal.copy_from_slice(&self.route.as_ref().expect("a device route").diag_host);
    }

    /// The caller's diagonal and damping scale go to the device, then an
    /// attempt of the loop runs as it does there (the parameters are the
    /// last compute's, so its trial point and trial cost are computed too
    /// and not read), and the step comes back.
    fn route_solve(&mut self, diagonal: &[T], damp: &[T], lambda: f64, delta: &mut [T]) -> Result<Option<SolveStats>, DeviceFailure> {
        {
            let r = self.route.as_mut().expect("a device route");
            assert!(r.live, "a damped solve on the device follows a compute there");
            let n = diagonal.len();
            r.host.clear();
            pack(&mut r.host, diagonal, r.grouping.as_deref());
            pack(&mut r.host, damp, r.grouping.as_deref());
            on_device(r.vec.write_damping(&r.host[..n], &r.host[n..]), "upload of the diagonal and the damping scale")?;
        }
        // The caller supplied the diagonal. No device linearization
        // populated the fault slot for this attempt.
        let (stats, _) = self.attempt(lambda, false)?;
        if stats.is_some() {
            let values = self.values();
            let gs = self.schur.as_ref().expect("a device route has its reduction");
            let r = self.route.as_mut().expect("a device route");
            let s = gs.step_view();
            on_device(read_values(&**r.asm.device(), &[(s.0, s.1, delta.len(), values)], &mut r.bytes, &mut r.host), "read of the step")?;
            narrow(delta, &r.host, r.grouping.as_deref());
        }
        Ok(stats)
    }

    fn start(&mut self, x: &[T], floor: Option<f64>) -> Result<(), DeviceFailure> {
        let dev = self.dev.clone();
        let _scope = Scope::new(&*dev, "start");
        let r = self.route.as_mut().expect("a resident solve has its device route");
        r.floor = floor;
        r.accept_due = false;
        r.host.clear();
        pack(&mut r.host, x, r.grouping.as_deref());
        on_device(r.vec.write_x(&r.host), "upload of the parameters")?;
        if r.live {
            // this linearization was assembled there: its diagonal pass only
            let gs = self.schur.as_ref().expect("a device route has its reduction");
            let _scope = Scope::new(&*dev, "pass");
            on_device(r.vec.linearized(gs.rhs_target(), gs.h_target(), r.floor), "linearization")
        } else {
            self.linearize()
        }
    }

    /// The pending accept, when there is one, and the linearization at the
    /// parameters after it (the assembly and the pass over the diagonal and
    /// the gradient), without waiting. An accept with its linearization is
    /// one captured graph.
    fn linearize(&mut self) -> Result<(), DeviceFailure> {
        let dev = self.dev.clone();
        let _scope = Scope::new(&*dev, "linearize");
        let timed = self.timed;
        let gs = self.schur.as_ref().expect("a device route has its reduction");
        let r = self.route.as_mut().expect("a device route");
        r.live = false;
        stamp(&*dev, timed, LIN.0)?;
        let accept = std::mem::take(&mut r.accept_due);
        let key = (r.asm.generation(), r.floor.map_or(u64::MAX, f64::to_bits));
        let (asm, vec, nh, floor) = (&r.asm, &r.vec, r.nh, r.floor);
        let (g, h) = (gs.rhs_target(), gs.h_target());
        let launches = || {
            if accept {
                let _scope = Scope::new(&**asm.device(), "accept");
                accept_on_device(asm, vec)?;
            }
            asm.assemble_at(vec.x(), g, vec.len(), h, nh, vec.slot(S_COST_X))?;
            let _scope = Scope::new(&**asm.device(), "pass");
            vec.linearized(g, h, floor)
        };
        let queued = if accept { run_graph(&**asm.device(), &mut r.step_graph, key, launches) } else { launches() };
        on_device(queued, "linearization")?;
        stamp(&*dev, timed, LIN.1)?;
        r.live = true;
        // its span is read at the next wait, an attempt's
        self.linearized = timed;
        Ok(())
    }

    /// With a factor, one captured graph and one wait. With conjugate
    /// gradients, a graph up to the iterations' start, the iterations (a
    /// wait a round, [`GpuCg::run`]), a graph after them, and the wait for
    /// the result. A grouped diagonal fault can require one extra read.
    fn attempt(&mut self, lambda: f64, resident: bool) -> Result<(Option<SolveStats>, ResidentAttempt), DeviceFailure> {
        let dev = self.dev.clone();
        let _scope = Scope::new(&*dev, "attempt");
        let timed = self.timed;
        let gs = self.schur.as_ref().expect("a device route has its reduction");
        let r = self.route.as_mut().expect("a resident solve has its device route");
        stamp(&*dev, timed, ATTEMPT.0)?;
        on_device(r.vec.set_lambda(lambda), "upload of the damping")?;
        let key = r.asm.generation();
        let (asm, vec) = (&r.asm, &r.vec);
        // All record readers precede W on the same stream, and all of W's
        // readers the factor, which takes its place once S is formed. A
        // retry rebuilds W from the damped Hessian without reading records,
        // and the back-substitution reads neither: but where it forms H's
        // couplings, their records take the place again, and the
        // linearization's gather is a trial point's by now.
        let forming = asm.forms_couplings();
        let form = |b: usize| asm.form_couplings(b);
        let reduce = || {
            if forming {
                asm.gather_at(vec.x())?;
            }
            {
                let _scope = Scope::new(&**asm.device(), "damp");
                vec.damp(gs.h_target())?;
            }
            let (block, range) = asm.record_storage();
            if forming { gs.launch_reduce_forming(block, range, &form) } else { gs.launch_reduce_with_w(block, range) }
        };
        let backsub = || if forming { gs.launch_backsub_forming(&form) } else { gs.launch_backsub() };
        // the trial point from the step, and its cost
        let trial = || {
            {
                let _scope = Scope::new(&**asm.device(), "step");
                vec.step(gs.step_view(), gs.rhs_target())?;
            }
            asm.cost_at(vec.x_try(), vec.slot(S_COST_TRY))
        };
        let (refine, iterated) = match &self.solve {
            Solve::Factor { factor, refine } => {
                let launches = || {
                    reduce()?;
                    let (block, range) = asm.record_storage();
                    gs.launch_factored_in(factor, block, range, *refine)?;
                    backsub()?;
                    trial()
                };
                on_device(run_graph(&**asm.device(), &mut r.attempt_graph, key, launches), "attempt")?;
                (*refine, None)
            }
            Solve::Cg(_) => {
                let cg = self.cg.as_mut().expect("conjugate gradients are built with the reduction");
                let head = || {
                    reduce()?;
                    cg.launch_start(gs)
                };
                on_device(run_graph(&**asm.device(), &mut r.attempt_graph, key, head), "attempt")?;
                let stats = on_device(cg.run(gs), "conjugate gradients")?;
                let tail = || {
                    backsub()?;
                    trial()
                };
                on_device(run_graph(&**asm.device(), &mut r.tail_graph, key, tail), "attempt")?;
                (None, Some(stats))
            }
        };
        stamp(&*dev, timed, ATTEMPT.1)?;
        let (mut status, mut scalars) = ([0u8; STATUS_BYTES], [0u8; 8 * N_SCALARS]);
        let (st, sc) = (gs.status_view(), vec.scalars());
        on_device(asm.device().read_many(&mut [(st.0, st.1, &mut status[..]), (sc.0, sc.1, &mut scalars[..])]), "read of the attempt")?;
        let solved = match gs.outcome(&status, refine) {
            Ok(stats) => Some(iterated.map_or(SolveStats::Refined(stats), SolveStats::Cg)),
            Err(GpuSchurError::Eliminated { .. } | GpuSchurError::Reduced) => None,
            Err(GpuSchurError::Device(e)) => return on_device(Err(e), "attempt"),
        };
        let mut values = [0.0f64; N_SCALARS];
        self.wide.decode(&scalars, &mut values);
        // the read above waited for the attempt, and for the linearization
        // queued before it
        let mut attempt = resident_attempt(solved.is_some(), &Scalars::from_values(&values));
        if let (Some(layout), Some(fault)) = (&r.grouping, &mut attempt.fault) && resident {
            *fault = first_public_fault(layout.to_public(), *fault, r.floor.is_some(), |range| {
                let (block, offset) = vec.diag();
                let values = vec.values();
                let at = offset + range.start * values.bytes();
                let read = read_values(&*dev, &[(block, at, range.len(), values)], &mut r.bytes, &mut r.host);
                on_device(read, "read of the undamped diagonal")?;
                Ok(&r.host)
            })?;
        }
        self.collect(true)?;
        Ok((solved, attempt))
    }

    fn accept(&mut self) {
        // applied with the next linearization, in its graph
        self.route.as_mut().expect("a resident solve has its device route").accept_due = true;
    }

    fn accepted_cost(&mut self) -> Result<f64, DeviceFailure> {
        self.settle()?;
        let r = self.route.as_mut().expect("a resident solve has its device route");
        let cost = r.vec.slot(S_COST_X);
        on_device(r.asm.cost_at(r.vec.x(), cost), "cost after acceptance")?;
        let read = read_values(&**r.asm.device(), &[(cost.0, cost.1, 1, Values::from(self.wide))], &mut r.bytes, &mut r.host);
        on_device(read, "read of the accepted cost")?;
        Ok(r.host[0])
    }

    fn params(&mut self, x: &mut [T]) -> Result<(), DeviceFailure> {
        self.settle()?;
        let values = self.values();
        let r = self.route.as_mut().expect("a resident solve has its device route");
        let at = r.vec.x();
        on_device(read_values(&**r.asm.device(), &[(at.0, at.1, x.len(), values)], &mut r.bytes, &mut r.host), "read of the parameters")?;
        narrow(x, &r.host, r.grouping.as_deref());
        Ok(())
    }

    fn vectors(&mut self, grad: &mut [T], diagonal: &mut [T], step: &mut [T]) -> Result<(), DeviceFailure> {
        let values = self.values();
        let gs = self.schur.as_ref().expect("a device route has its reduction");
        let r = self.route.as_mut().expect("a resident solve has its device route");
        let n = grad.len();
        let (g, d, s) = (gs.rhs_target(), r.vec.diag(), gs.step_view());
        let read = read_values(&**r.asm.device(), &[(g.0, g.1, n, values), (d.0, d.1, n, values), (s.0, s.1, n, values)], &mut r.bytes, &mut r.host);
        on_device(read, "read of the vectors")?;
        narrow(grad, &r.host[..n], r.grouping.as_deref());
        narrow(diagonal, &r.host[n..2 * n], r.grouping.as_deref());
        narrow(step, &r.host[2 * n..], r.grouping.as_deref());
        Ok(())
    }

    fn nonfinite(&mut self) -> Result<[usize; 4], DeviceFailure> {
        let values = self.values();
        let gs = self.schur.as_ref().expect("a device route has its reduction");
        let r = self.route.as_mut().expect("a resident solve has its device route");
        let n = r.vec.len();
        let (g, d, x, h) = (gs.rhs_target(), r.vec.diag(), r.vec.x(), gs.h_target());
        let ranges = [(g.0, g.1, n, values), (d.0, d.1, n, values), (x.0, x.1, n, values), (h.0, h.1, r.nh, values)];
        let read = read_values(&**r.asm.device(), &ranges, &mut r.bytes, &mut r.host);
        on_device(read, "read of the vectors")?;
        let count = |v: &[f64]| v.iter().filter(|v| !v.is_finite()).count();
        let v = &r.host;
        Ok([count(&v[..n]), count(&v[n..2 * n]), count(&v[2 * n..3 * n]), count(&v[3 * n..])])
    }

    fn finish(&mut self, problem: &mut dyn LmProblemInternals<T>, x: &mut [T]) -> Result<(), DeviceFailure> {
        let dev = self.dev.clone();
        let _scope = Scope::new(&*dev, "finish");
        self.params(x)?;
        // a linearization no attempt followed
        self.collect(false)?;
        let r = self.route.as_ref().expect("a resident solve has its device route");
        on_device(r.asm.restore(problem.device_root_mut().expect("a device route's problem has a device root")), "read of the rotations")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arael_faer::schur::schur_symbolic;

    #[test]
    fn a_fault_already_first_in_public_order_needs_no_read() {
        let fault = first_public_fault(&[1, 0, 2, 3], (1, DiagonalFault::Nan), false, |_| panic!("unexpected read"));
        assert_eq!(fault.unwrap(), (0, DiagonalFault::Nan));
    }

    #[test]
    fn a_grouped_fault_reads_only_the_candidate_span_and_keeps_the_winning_kind() {
        use DiagonalFault::*;
        // The device found public scalar 5 first. The span of possible
        // earlier faults also contains scalar 7, which cannot win.
        let order = [0, 5, 6, 3, 7, 1, 2, 4, 8];
        let scan = |diagonal: &[f64], floor| {
            first_public_fault(&order, (1, Negative), floor, |range| {
                assert_eq!(range, 3..8);
                Ok(diagonal)
            }).unwrap()
        };
        let diagonal = [f64::NAN, 1.0, 0.0, -1.0, 2.0];
        assert_eq!(scan(&diagonal, false), (1, Zero));
        assert_eq!(scan(&diagonal, true), (2, Negative));
        assert_eq!(scan(&[f64::NAN, 1.0, 0.0, 1.0, 2.0], true), (3, Nan));
        assert_eq!(scan(&[1.0, f64::NAN, 0.0, 1.0, 2.0], true), (5, Negative));
    }

    #[test]
    fn a_failed_diagonal_read_is_reported() {
        let error = DeviceFailure { operation: "read", message: "failed".into() };
        let fault = first_public_fault(&[1, 0], (0, DiagonalFault::Zero), false, |range| {
            assert_eq!(range, 1..2);
            Err(error.clone())
        });
        assert_eq!(fault, Err(error));
    }

    fn discrete() -> Arch {
        Arch {
            name: String::new(),
            vendor: Vendor::Nvidia,
            target: String::new(),
            warp: 32,
            shared_bytes: 49152,
            multiprocessors: 16,
            has_f64: true,
            flushes_subnormals: false,
            integrated: false,
        }
    }

    // Each eliminated block touches the listed kept blocks. A kept block
    // outside that list contributes a diagonal with no pairs.
    fn reduction(kept: &[u32], eliminated: &[u32], observers: &[usize]) -> SchurSymbolic<SparseIndex> {
        let mut part = vec![0];
        for &w in kept.iter().chain(eliminated) {
            part.push(part.last().unwrap() + w);
        }
        let n = part.len() - 1;
        let elim: Vec<_> = (kept.len()..n).collect();
        let mut cells: Vec<_> = (0..n).map(|k| (k, k)).collect();
        for &e in &elim {
            cells.extend(observers.iter().map(|&j| (j, e)));
        }
        let h = SymbolicSparseBlockColMat::covering(part.clone(), part.clone(), cells.len(), |i| {
            (part[cells[i].0] as usize, part[cells[i].1] as usize)
        });
        schur_symbolic(&h, &elim).unwrap()
    }

    #[test]
    #[cfg(feature = "gpu-cpu")]
    fn only_a_reduction_with_device_assembly_borrows_records() {
        let dev = Arc::new(arael_gpu::cpu::CpuDevice::new(0).unwrap());
        let mut solver = DeviceSolver::<f32, _>::new(
            &dev, Method::Cg(CgParams::default()), Wide::F64, crate::device::Staging::Pageable, true,
        ).unwrap();
        let part = vec![0, 3, 5];
        let cells = [(0, 0), (0, 3), (3, 3)];
        let h = SymbolicSparseBlockColMat::covering(part.clone(), part, cells.len(), |i| cells[i]);
        let sym = schur_symbolic(&h, &[1]).unwrap();
        for (reduction, device_assembly, bytes) in [
            (Some(&sym), true, 3 * 2 * 4),
            (Some(&sym), false, 0),
            (None, true, 0),
        ] {
            solver.prepare_reduction(reduction, &h, 1, device_assembly).unwrap();
            assert_eq!(solver.schur.as_ref().unwrap().external_w_bytes(), bytes);
        }
    }

    #[test]
    #[cfg(feature = "gpu-cpu")]
    fn only_a_factor_without_device_assembly_has_a_storage_of_its_own() {
        let dev = Arc::new(arael_gpu::cpu::CpuDevice::new(0).unwrap());
        let part = vec![0, 3, 5];
        let cells = [(0, 0), (0, 3), (3, 3)];
        let h = SymbolicSparseBlockColMat::covering(part.clone(), part, cells.len(), |i| cells[i]);
        let sym = schur_symbolic(&h, &[1]).unwrap();
        let sn = arael_faer::supernodal::SupernodalSymbolic::new(&sym.s, None, &Default::default()).unwrap();
        for (device_assembly, lent) in [(true, true), (false, false)] {
            let method = Method::Factor { precision: GpuPrecision::F32, sn: &sn, asym: &sym.s, refine: None };
            let mut solver = DeviceSolver::<f32, _>::new(&dev, method, Wide::F64, crate::device::Staging::Pageable, true).unwrap();
            solver.prepare_reduction(Some(&sym), &h, 1, device_assembly).unwrap();
            let Solve::Factor { factor, .. } = &solver.solve else { panic!("a factor") };
            assert_eq!(factor.storage_bytes() > 0, lent);
        }
    }

    #[test]
    fn the_schur_schedule_uses_scattered_loads_and_the_device_cache() {
        let arch = discrete();
        // Eight rows of W, each with two separate runs of 18 and 6 doubles.
        let separate = reduction(&[6, 2, 2], &[3; 8], &[0, 2]);
        let adjacent = reduction(&[6, 2, 2], &[3; 8], &[0, 1]);
        assert_eq!(separate.pair_count(), adjacent.pair_count());
        assert!(prefer_full_warp(&arch, 768, &separate));
        assert!(!prefer_full_warp(&arch, 769, &separate));
        assert!(!prefer_full_warp(&arch, 768, &adjacent));
        assert!(!prefer_full_warp(&arch, 0, &separate));
        // Different widths and unequal counts also straddle the half warp.
        let more = reduction(&[5, 1, 7, 1, 3], &[4; 8], &[0, 2, 4]);
        assert!(prefer_full_warp(&arch, 768, &more));
        for other in [Arch { integrated: true, ..discrete() }, Arch { warp: 64, ..discrete() }, Arch { vendor: Vendor::Amd, ..discrete() }] {
            assert!(!prefer_full_warp(&other, 768, &separate));
        }
    }

    #[test]
    fn other_schur_shapes_keep_the_product_estimate() {
        let arch = discrete();
        for sym in [
            reduction(&[6, 2, 2], &[3; 8], &[]),
            reduction(&[6, 2, 2], &[2, 3, 3, 3], &[0, 2]),
            reduction(&[6, 2, 2], &[2; 8], &[0, 2]),
            reduction(&[6, 2, 2], &[5; 8], &[0, 2]),
            // Two fully occupied passes for 4 x 8, one for 2 x 8.
            reduction(&[4, 1, 2], &[8; 8], &[0, 2]),
            reduction(&[6, 6, 6], &[3; 8], &[0, 2]),
            reduction(&[9, 9, 9], &[3; 8], &[0, 2]),
            reduction(&[4, 1, 5, 1, 6], &[3; 8], &[0, 2, 4]),
        ] {
            assert!(!prefer_full_warp(&arch, 32, &sym));
        }
    }
}
