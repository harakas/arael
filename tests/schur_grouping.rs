//! A sensor owns channels, each with a reference to a gain. Levels
//! precede both kept types, so both fixed and variable cross blocks
//! must reverse orientation. The gains are in reverse sensor order.

use arael::model::{CrossBlock, Param, SelfBlock, VarCrossBlock, VarSelfBlock};
use arael::refs::{self, Ref};
use arael::simple_lm::{
    EnvelopeMode, GpuDevice, LmConfig, LmProblem, LmProblemInternals, LmSession, LmSolver, RootProblem,
    SchurGrouping, SchurPolicy, SolveOrdering, SolverReport, SparseFaer, SparseFaerOptions,
};
use arael::simple_lm::{SchurGroupingStatus, SchurPlan};
use arael::utils::Float;
use arael::vect::{vect, vect2};

#[arael::model]
#[arael(constraint(hb, { [level.value.x - 1.0, level.value.y + 0.4] }))]
struct Level<T: Float> {
    value: Param<vect2<T>>,
    hb: SelfBlock<Level<T>, T>,
}

#[arael::model]
#[arael(constraint(hb, {
    let c = sensor.coefficients;
    [sensor.offset - 0.3, (sensor.drift - 0.1) * sensor.weight, c[0], c[1], c[2], c[3], c[4], c[5]]
}))]
struct Sensor<T: Float> {
    offset: Param<T>,
    drift: Param<T>,
    coefficients: Param<vect<T, 6>>,
    weight: T,
    channels: Vec<Channel<T>>,
    hb: VarSelfBlock<Sensor<T>, T>,
}

#[arael::model]
#[arael(constraint(hb, { [branch(gain.limit - gain.factor, gain.factor - 1.0, 0.0)] }))]
struct Gain<T: Float> {
    factor: Param<T>,
    limit: T,
    hb: SelfBlock<Gain<T>, T>,
}

#[arael::model]
struct Channel<T: Float> {
    #[arael(ref = root.gains)]
    gain: Ref<Gain<T>>,
    readings: Vec<Reading<T>>,
    joint: VarCrossBlock<Gain<T>, Sensor<T>, T>,
}

#[arael::model]
#[arael(constraint([left, right, parent.joint],
    parent = channel, parent.parent = sensor, guard = self.enabled, {
    let factor = branch(channel.gain.limit - channel.gain.factor, channel.gain.factor, 1.0);
    [level.value.x * factor + sensor.offset + sensor.coefficients[0] - reading.y,
     factor * level.value.y - sensor.drift * reading.y]
}))]
struct Reading<T: Float> {
    #[arael(ref = root.levels)]
    level: Ref<Level<T>>,
    y: T,
    enabled: bool,
    left: VarCrossBlock<Level<T>, Sensor<T>, T>,
    right: CrossBlock<Gain<T>, Level<T>, T>,
}

#[arael::model]
#[arael(root, marginalize(levels))]
struct Calibration {
    levels: refs::Vec<Level<f64>>,
    sensors: refs::Vec<Sensor<f64>>,
    gains: refs::Vec<Gain<f64>>,
}

/// [`Calibration`] in f32: on a GPU it assembles on the device, Metal's
/// included.
#[arael::model]
#[arael(root, f32, marginalize(levels))]
struct CalibrationF {
    levels: refs::Vec<Level<f32>>,
    sensors: refs::Vec<Sensor<f32>>,
    gains: refs::Vec<Gain<f32>>,
}

/// The calibration's tables: four levels, two gains, two sensors of one
/// and two channels, each channel reading every level.
type Tables<T> = (refs::Vec<Level<T>>, refs::Vec<Sensor<T>>, refs::Vec<Gain<T>>);

fn tables<T: Float>() -> Tables<T> {
    let f = |v: f64| T::from(v).unwrap();
    let (mut levels, mut sensors, mut gains) = (refs::Vec::new(), refs::Vec::new(), refs::Vec::new());
    for i in 0..4 {
        levels.push(Level {
            value: Param::new(vect2::new(f(1.0 + i as f64), f(0.2 * i as f64))),
            hb: SelfBlock::new(),
        });
    }
    let a = gains.push(Gain {
        factor: Param::new(f(1.2)),
        limit: f(10.0),
        hb: SelfBlock::new(),
    });
    let b = gains.push(Gain {
        factor: Param::new(f(0.9)),
        limit: f(10.0),
        hb: SelfBlock::new(),
    });
    for (i, gain) in [b, a].into_iter().enumerate() {
        let mut offset = Param::new(f(0.1));
        offset.optimize = i != 0;
        let mut channels = Vec::new();
        for j in 0..=i {
            let readings = levels
                .iter_refs()
                .enumerate()
                .map(|(k, (level, _))| Reading {
                    level,
                    y: f((i + j + k) as f64 + 0.1),
                    enabled: true,
                    left: VarCrossBlock::new(),
                    right: CrossBlock::new(),
                })
                .collect();
            channels.push(Channel {
                gain,
                readings,
                joint: VarCrossBlock::new(),
            });
        }
        let mut coefficients = Param::new(vect::new([f(0.0); 6]));
        coefficients.optimize = false;
        sensors.push(Sensor {
            offset,
            drift: Param::new(f(0.4)),
            coefficients,
            weight: f(1.0),
            channels,
            hb: VarSelfBlock::new(),
        });
    }
    (levels, sensors, gains)
}

fn build() -> Calibration {
    let (levels, sensors, gains) = tables();
    Calibration { levels, sensors, gains }
}

#[cfg(any(feature = "gpu-cpu", feature = "gpu-cuda", feature = "gpu-hip", gpu_metal))]
fn build_f32() -> CalibrationF {
    let (levels, sensors, gains) = tables();
    CalibrationF { levels, sensors, gains }
}

fn options(grouping: SchurGrouping) -> SparseFaerOptions {
    SparseFaerOptions::default()
        .with_policy(SchurPolicy::Force)
        .with_envelope_schur(EnvelopeMode::Never)
        .with_schur_grouping(grouping)
}

/// [`options`] under mixed precision: an f32 factor whose steps are
/// refined, the only direct route of an f64 model on Metal.
fn mixed(grouping: SchurGrouping) -> SparseFaerOptions {
    options(grouping).with_mixed_precision(Some(Default::default()))
}

/// [`options`] or [`mixed`].
type Opts = fn(SchurGrouping) -> SparseFaerOptions;

fn close(a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len());
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        assert!((x - y).abs() <= 1e-8 * (1.0 + x.abs()), "index {i}: {x} vs {y}");
    }
}

fn linearizations(opts: &SparseFaerOptions, groups: usize) -> Vec<f64> {
    let mut model = build();
    let mut x = Vec::new();
    model.serialize(&mut x);
    let mut links = Vec::new();
    model.schur_grouping_candidates(&mut links);
    assert_eq!(links, [(12, 8), (11, 9), (11, 9)]);
    let n = x.len();
    let mut solver = SparseFaer::from_options(opts);
    let mut ctx = arael::Context::new();
    let mut matrix = solver.new_matrix(n);
    let mut out = vec![];
    for _ in 0..2 {
        let mut grad = vec![0.0; n];
        let mut diag = vec![0.0; n];
        out.push(
            solver
                .compute(&mut model, &x, &mut grad, &mut matrix, &mut ctx)
                .unwrap(),
        );
        assert_eq!(solver.plan().unwrap().grouped_pairs, groups);
        solver.extract_diagonal(&matrix, &mut diag);
        out.extend_from_slice(&grad);
        out.extend_from_slice(&diag);
        let damp: Vec<_> = (0..n).map(|i| 1.0 + i as f64).collect();
        for lambda in [0.002, 0.8, 0.01] {
            let mut step = vec![f64::NAN; n];
            assert!(
                solver
                    .solve_damped(n, &mut matrix, &diag, &damp, lambda, &grad, &mut step)
                    .unwrap()
            );
            out.extend(step);
        }
        for (i, v) in x.iter_mut().enumerate() {
            *v += i as f64 * 0.01;
        }
    }
    out
}

#[test]
fn public_order_survives_reversed_tiles_and_damping_retries() {
    assert_eq!(SparseFaerOptions::default().schur_grouping, SchurGrouping::Off);
    let expected = linearizations(&options(SchurGrouping::Off), 0);
    close(&expected, &linearizations(&options(SchurGrouping::Auto), 2));
    let natural = options(SchurGrouping::Auto).with_ordering(SolveOrdering::Natural);
    close(&expected, &linearizations(&natural, 0));
}

#[test]
fn the_report_distinguishes_skipped_search_and_rejection() {
    use SchurGroupingStatus::*;
    let auto = || options(SchurGrouping::Auto);
    for (opts, reduced, status) in [
        (options(SchurGrouping::Off), true, Off),
        (auto().with_policy(SchurPolicy::default()), true, AutomaticPolicy),
        (auto().with_policy(SchurPolicy::Never), false, NoReduction),
        (mixed(SchurGrouping::Auto), true, Grouped),
        (auto().with_ordering(SolveOrdering::Natural), true, ExplicitOrdering),
        (auto().with_iterative_schur(Default::default()), true, Iterative),
        (auto().with_schur_grouping_max_width(2), true, WidthLimit),
        (auto(), true, Grouped),
    ] {
        let mut solver = SparseFaer::from_options(&opts);
        let result = build()
            .solve_with(&mut solver, &LmConfig::well_conditioned().with_max_iters(2))
            .unwrap();
        let plan = solver.plan().unwrap();
        assert_eq!(plan.reduced, reduced, "{status}");
        assert_eq!(plan.grouping.status, status);
        assert_eq!(plan.grouped_pairs, if status == Grouped { 2 } else { 0 });
        if matches!(status, Grouped | WidthLimit) {
            assert_eq!(plan.grouping.candidates, 2);
            assert_eq!(plan.grouping.width, 3);
        } else {
            assert_eq!(plan.grouping.candidates, 0);
        }
        assert!(result.report().contains(&plan.grouping_summary()));
        assert!(plan.grouping_summary().contains(&status.to_string()));
    }
}

fn wide_solve(nine: bool, opts: &SparseFaerOptions) -> (SchurPlan, Vec<f64>) {
    let mut m = build();
    m.sensors[0].coefficients.optimize = true;
    m.sensors[0].offset.optimize = nine;
    let mut solver = SparseFaer::from_options(opts);
    let result = m
        .solve_with(&mut solver, &LmConfig::well_conditioned().with_max_iters(3))
        .unwrap();
    (solver.plan().unwrap(), result.x)
}

/// Solves the calibration with the gain of the second sensor fixed: the
/// model proposes no pair for that sensor, which is grouped alone. The
/// first sensor's coefficients are live, so its pair is 8 wide and the
/// second sensor 2.
fn fixed_gain_solve(opts: &SparseFaerOptions) -> (SchurPlan, Vec<f64>, f64, Option<arael::simple_lm::GpuWork>) {
    let mut m = build();
    m.gains[0].factor.optimize = false;
    m.sensors[0].coefficients.optimize = true;
    m.serialize(&mut Vec::new());
    let mut links = Vec::new();
    m.schur_grouping_candidates(&mut links);
    // gain b with the first sensor; the second sensor, at 15, has none
    assert_eq!(links, [(17, 8)]);
    let mut solver = SparseFaer::from_options(opts);
    let r = m.solve_with(&mut solver, &LmConfig::well_conditioned().with_max_iters(5)).unwrap();
    (solver.plan().unwrap(), r.x, r.end_cost, r.gpu.map(|g| g.work))
}

/// [`fixed_gain_solve`] grouped as with `opts`, against the solve
/// without grouping.
fn grouped_alone(opts: Opts, device: Option<GpuDevice>) {
    let (off, x, cost, _) = fixed_gain_solve(&opts(SchurGrouping::Off).with_gpu(device.clone()));
    assert_eq!(off.grouped_pairs, 0);
    let auto = opts(SchurGrouping::Auto).with_schur_grouping_l2_factor(0.0).with_gpu(device.clone());
    let (plan, y, c, work) = fixed_gain_solve(&auto);
    // as in `session`: the loop on a device of f64, the damped solves on Metal
    match (&device, work) {
        (None, work) => assert!(work.is_none()),
        (Some(d), Some(work)) if d.has_f64() => assert_eq!(work, arael::simple_lm::GpuWork::Loop),
        (Some(_), work) => assert!(matches!(work, Some(arael::simple_lm::GpuWork::Solves(_))), "{work:?}"),
    }
    assert_eq!(plan.grouping.status, SchurGroupingStatus::Grouped);
    assert_eq!((plan.grouped_pairs, plan.grouping.candidates, plan.grouping.width), (1, 1, 8));
    assert!(plan.grouping_summary().contains("grouped 1 of 1"));
    close(&x, &y);
    close(&[cost], &[c]);
}

#[test]
fn a_block_without_a_live_partner_is_grouped_alone() {
    grouped_alone(options, None);
    grouped_alone(mixed, None);
}

/// A grouped Hessian is not cleared before its scatter, as an ungrouped
/// one is not: the tiles, the zero tiles below the pairs' diagonal
/// among them, write every value.
#[test]
fn grouped_tiles_cover_the_hessian() {
    use std::sync::{Arc, Mutex};
    let seen = Arc::new(Mutex::new(Vec::<String>::new()));
    let sink = Arc::clone(&seen);
    arael::log::set_sink(move |_, msg| sink.lock().unwrap().push(msg.to_string()));
    for (grouping, pairs) in [(SchurGrouping::Off, 0), (SchurGrouping::Auto, 2)] {
        let mut solver = SparseFaer::from_options(&options(grouping));
        let cfg = LmConfig::well_conditioned().with_max_iters(2).with_verbose(true);
        build().solve_with(&mut solver, &cfg).unwrap();
        assert_eq!(solver.plan().unwrap().grouped_pairs, pairs);
    }
    arael::log::reset_sink();
    let assembly: Vec<_> = seen.lock().unwrap().iter().filter(|m| m.contains("assembly: ")).cloned().collect();
    assert_eq!(assembly.len(), 2, "{assembly:?}");
    assert!(assembly.iter().all(|m| m.ends_with("the tiles cover them")), "{assembly:?}");
}

#[test]
fn invalid_cache_factors_are_rejected_when_the_solver_is_configured() {
    for factor in [f64::NAN, f64::INFINITY, -1.0] {
        let opts = options(SchurGrouping::Auto).with_schur_grouping_l2_factor(factor);
        assert!(std::panic::catch_unwind(|| SparseFaer::<f64>::from_options(&opts)).is_err());
    }
}

#[test]
fn a_single_wide_pair_is_gated_by_live_width() {
    let auto = options(SchurGrouping::Auto);
    assert_eq!(auto.schur_grouping_max_width, 8);
    assert_eq!(auto.schur_grouping_l2_factor, 1.0);
    let (eight, a) = wide_solve(false, &auto);
    assert_eq!((eight.grouped_pairs, eight.grouping.width), (2, 8));
    close(&a, &wide_solve(false, &options(SchurGrouping::Off)).1);
    let (nine, b) = wide_solve(true, &auto);
    assert_eq!(nine.grouping.status, SchurGroupingStatus::WidthLimit);
    assert_eq!((nine.grouped_pairs, nine.grouping.width), (0, 9));
    let (allowed, c) = wide_solve(true, &auto.with_schur_grouping_max_width(9));
    assert_eq!((allowed.grouped_pairs, allowed.grouping.width), (2, 9));
    close(&b, &c);
}

#[test]
fn original_marginalization_errors_survive_a_candidate() {
    use arael::simple_lm::{SetupError, SolveFailureKind};

    let error = |grouping| {
        let opts = options(grouping).with_marginalize(8..13);
        build()
            .solve_with(&mut SparseFaer::from_options(&opts), &LmConfig::default())
            .unwrap_err()
            .kind
    };
    let original = error(SchurGrouping::Off);
    assert!(matches!(
        original,
        SolveFailureKind::Setup(SetupError::CoupledMarginalization { .. })
    ));
    assert_eq!(error(SchurGrouping::Auto), original);
}

fn diagonal_fault(device: Option<GpuDevice>, opts: Opts) {
    use arael::simple_lm::{DiagonalFault, SolveFailureKind};

    let mut m = build();
    // The initial host check sees zero derivatives in the drift's
    // prior and all its measurements.
    m.sensors[0].weight = 0.0;
    for r in &mut m.sensors[0].channels[0].readings {
        r.y = 0.0;
    }
    let mut x = Vec::new();
    m.serialize(&mut x);
    let opts = opts(SchurGrouping::Auto).with_gpu(device);
    let mut solver = SparseFaer::from_options(&opts);
    let e = arael::simple_lm::lm_solve(&x, &mut solver, &mut m, &LmConfig::default()).unwrap_err();
    assert_eq!(solver.plan().unwrap().grouped_pairs, 2);
    assert_eq!(
        e.kind,
        SolveFailureKind::DegenerateDiagonal {
            param: 8,
            fault: DiagonalFault::Zero
        }
    );
}

fn session(device: Option<GpuDevice>, opts: Opts) {
    let reference_opts = opts(SchurGrouping::Off);
    let opts = opts(SchurGrouping::Auto).with_gpu(device.clone());
    let mut session = LmSession::new(SparseFaer::from_options(&opts));
    let cfg = LmConfig::well_conditioned().with_max_iters(5).with_num_threads(3);
    for pass in 0..4 {
        let mut m = build();
        let mut reference = build();
        for model in [&mut m, &mut reference] {
            let mut sensors = model.sensors.iter_mut();
            let first = sensors.next().unwrap();
            let second = sensors.next().unwrap();
            match pass {
                1 => first.channels[0].readings[0].y += 1.0,
                2 => second.channels[0].gain = first.channels[0].gain,
                3 => first.channels[0].readings.iter_mut().for_each(|r| r.enabled = false),
                _ => {}
            }
        }
        if pass >= 2 {
            session.invalidate();
        }
        let expected = reference.solve_with(&mut SparseFaer::from_options(&reference_opts), &cfg).unwrap();
        let r = session.solve(&mut m, &cfg).unwrap();
        let Some(SolverReport::Schur(plan)) = r.solver else {
            panic!("no Schur report")
        };
        assert_eq!(plan.grouped_pairs, if pass < 2 { 2 } else { 0 });
        assert_eq!(
            plan.grouping.status,
            match pass {
                2 => SchurGroupingStatus::SharedBlock,
                3 => SchurGroupingStatus::MissingEdge,
                _ => SchurGroupingStatus::Grouped,
            }
        );
        // the loop on a device of f64; on Metal the f64 model assembles on
        // the host and the device takes the damped solves
        if let Some(d) = &device {
            let work = r.gpu.unwrap().work;
            if d.has_f64() {
                assert_eq!(work, arael::simple_lm::GpuWork::Loop);
            } else {
                assert!(matches!(work, arael::simple_lm::GpuWork::Solves(_)), "{work:?}");
            }
        }
        close(&expected.x, &r.x);
        close(&[expected.end_cost], &[r.end_cost]);
    }
}

#[test]
fn session_reuses_pairs_and_rechecks_after_invalidation() {
    session(None, options);
    diagonal_fault(None, options);
}

/// Grouping under mixed precision ([`mixed`]): the f32 factor's refined
/// steps under damping retries, a warm session across invalidations and a
/// diagonal fault in public order match the ungrouped solve's.
#[test]
fn grouped_pairs_refine_as_ungrouped_ones_under_mixed_precision() {
    close(&linearizations(&mixed(SchurGrouping::Off), 0), &linearizations(&mixed(SchurGrouping::Auto), 2));
    let (plan, step) = wide_solve(true, &mixed(SchurGrouping::Auto).with_schur_grouping_max_width(9));
    assert_eq!(plan.grouped_pairs, 2);
    close(&step, &wide_solve(true, &mixed(SchurGrouping::Off)).1);
    session(None, mixed);
    diagonal_fault(None, mixed);
}

/// Every device compiled in.
#[cfg(any(feature = "gpu-cpu", feature = "gpu-cuda", feature = "gpu-hip", gpu_metal))]
fn gpus() -> Vec<GpuDevice> {
    vec![
        #[cfg(feature = "gpu-cpu")]
        GpuDevice::cpu(),
        #[cfg(feature = "gpu-cuda")]
        GpuDevice::cuda(0),
        #[cfg(feature = "gpu-hip")]
        GpuDevice::hip(0),
        #[cfg(gpu_metal)]
        GpuDevice::metal(0),
    ]
}

/// The gains are public scalars 11 and 12, but grouping puts 12 first.
/// With zero initial levels only the priors drive the gains' first step.
/// They cross their limits after that step, when the device checks the
/// diagonal itself.
#[cfg(any(feature = "gpu-cpu", feature = "gpu-cuda", feature = "gpu-hip", gpu_metal))]
#[test]
fn the_first_bad_diagonal_is_chosen_in_public_order() {
    use arael::simple_lm::{DiagonalFault, GpuWork, SolveFailureKind};

    for gpu in std::iter::once(None).chain(gpus().into_iter().map(Some)) {
        for grouping in [SchurGrouping::Off, SchurGrouping::Auto] {
            for (limits, param) in [([0.95, 10.0], 11), ([10.0, 0.95], 12), ([0.95, 0.95], 11)] {
                let mut m = build_f32();
                for level in m.levels.iter_mut() {
                    level.value.value = vect2::new(0.0, 0.0);
                }
                for (gain, limit) in m.gains.iter_mut().zip(limits) {
                    gain.factor.value = 0.9;
                    gain.limit = limit;
                }
                let mut solver = SparseFaer::from_options(&options(grouping).with_gpu(gpu.clone()));
                let error = m.solve_with(&mut solver, &LmConfig::default()).unwrap_err();
                let state = error.partial.unwrap();
                assert_eq!(state.gpu.as_ref().map(|g| &g.work), gpu.as_ref().map(|_| &GpuWork::Loop));
                assert_eq!(solver.plan().unwrap().grouped_pairs, if grouping == SchurGrouping::Auto { 2 } else { 0 });
                assert_eq!((state.iterations, state.accepted_iterations), (1, 1));
                assert_eq!(error.kind, SolveFailureKind::DegenerateDiagonal { param, fault: DiagonalFault::Zero },
                    "{gpu:?} {grouping:?} {limits:?}");
            }
        }
    }
}

/// The f32 twin on each device, assembled there: grouped solves, with and
/// without mixed precision, end where the ungrouped ones do.
#[cfg(any(feature = "gpu-cpu", feature = "gpu-cuda", feature = "gpu-hip", gpu_metal))]
#[test]
fn f32_grouped_solves_on_each_device_end_where_ungrouped_ones_do() {
    for device in gpus() {
        for opts in [options as Opts, mixed] {
            let solve = |grouping| {
                let mut solver = SparseFaer::<f32>::from_options(&opts(grouping).with_gpu(Some(device.clone())));
                let r = build_f32().solve_with(&mut solver, &LmConfig::well_conditioned().with_max_iters(5)).unwrap();
                assert_eq!(r.gpu.as_ref().unwrap().work, arael::simple_lm::GpuWork::Loop, "{:?}", device.backend());
                (solver.plan().unwrap().grouped_pairs, r)
            };
            let ((off, a), (on, b)) = (solve(SchurGrouping::Off), solve(SchurGrouping::Auto));
            assert_eq!((off, on), (0, 2), "{:?}", device.backend());
            for (k, (&x, &y)) in a.x.iter().zip(&b.x).enumerate() {
                assert!((x - y).abs() <= 1e-4 * (1.0 + x.abs()), "{:?} index {k}: {x} vs {y}", device.backend());
            }
            assert!((a.end_cost - b.end_cost).abs() <= 1e-4 * (1.0 + a.end_cost.abs()), "{:?}", device.backend());
        }
    }
}

/// Each device with and without mixed precision: Metal factors in f32, so
/// an f64 solve on it takes [`mixed`] only.
#[cfg(any(feature = "gpu-cpu", feature = "gpu-cuda", feature = "gpu-hip", gpu_metal))]
#[test]
fn device_assembly_and_host_assembly_use_the_same_pairs() {
    for device in gpus() {
        let modes: &[Opts] = if device.has_f64() { &[options, mixed] } else { &[mixed] };
        for &opts in modes {
            let expected = linearizations(&opts(SchurGrouping::Off), 0);
            let wide = opts(SchurGrouping::Auto)
                .with_schur_grouping_max_width(9)
                .with_schur_grouping_l2_factor(0.0)
                .with_gpu(Some(device.clone()));
            let (plan, step) = wide_solve(true, &wide);
            assert_eq!(plan.grouped_pairs, 2);
            close(&step, &wide_solve(true, &opts(SchurGrouping::Off)).1);
            if device.backend() == arael::simple_lm::GpuBackend::Cuda {
                let (declined, _) = wide_solve(true, &wide.with_schur_grouping_l2_factor(1.0));
                assert_eq!(declined.grouping.status, SchurGroupingStatus::Cache);
            }
            for assembly in [false, true] {
                let o = opts(SchurGrouping::Auto).with_gpu(Some(device.clone())).with_gpu_assembly(assembly);
                close(&expected, &linearizations(&o, 2));
            }
            diagonal_fault(Some(device.clone()), opts);
            session(Some(device.clone()), opts);
            grouped_alone(opts, Some(device.clone()));
        }
    }
}
