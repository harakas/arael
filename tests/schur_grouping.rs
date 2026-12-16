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
use arael::vect::{vect2d, vectd};

#[arael::model]
#[arael(constraint(hb, { [level.value.x - 1.0, level.value.y + 0.4] }))]
struct Level {
    value: Param<vect2d>,
    hb: SelfBlock<Level>,
}

#[arael::model]
#[arael(constraint(hb, {
    let c = sensor.coefficients;
    [sensor.offset - 0.3, (sensor.drift - 0.1) * sensor.weight, c[0], c[1], c[2], c[3], c[4], c[5]]
}))]
struct Sensor {
    offset: Param<f64>,
    drift: Param<f64>,
    coefficients: Param<vectd<6>>,
    weight: f64,
    channels: Vec<Channel>,
    hb: VarSelfBlock<Sensor>,
}

#[arael::model]
#[arael(constraint(hb, { [gain.factor - 1.0] }))]
struct Gain {
    factor: Param<f64>,
    hb: SelfBlock<Gain>,
}

#[arael::model]
struct Channel {
    #[arael(ref = root.gains)]
    gain: Ref<Gain>,
    readings: Vec<Reading>,
    joint: VarCrossBlock<Gain, Sensor>,
}

#[arael::model]
#[arael(constraint([left, right, parent.joint],
    parent = channel, parent.parent = sensor, guard = self.enabled, {
    [level.value.x * channel.gain.factor + sensor.offset + sensor.coefficients[0] - reading.y,
     channel.gain.factor * level.value.y - sensor.drift * reading.y]
}))]
struct Reading {
    #[arael(ref = root.levels)]
    level: Ref<Level>,
    y: f64,
    enabled: bool,
    left: VarCrossBlock<Level, Sensor>,
    right: CrossBlock<Gain, Level>,
}

#[arael::model]
#[arael(root, marginalize(levels))]
struct Calibration {
    levels: refs::Vec<Level>,
    sensors: refs::Vec<Sensor>,
    gains: refs::Vec<Gain>,
}

fn build() -> Calibration {
    let mut m = Calibration {
        levels: refs::Vec::new(),
        sensors: refs::Vec::new(),
        gains: refs::Vec::new(),
    };
    for i in 0..4 {
        m.levels.push(Level {
            value: Param::new(vect2d::new(1.0 + i as f64, 0.2 * i as f64)),
            hb: SelfBlock::new(),
        });
    }
    let a = m.gains.push(Gain {
        factor: Param::new(1.2),
        hb: SelfBlock::new(),
    });
    let b = m.gains.push(Gain {
        factor: Param::new(0.9),
        hb: SelfBlock::new(),
    });
    for (i, gain) in [b, a].into_iter().enumerate() {
        let mut offset = Param::new(0.1);
        offset.optimize = i != 0;
        let mut channels = Vec::new();
        for j in 0..=i {
            let readings = m
                .levels
                .iter_refs()
                .enumerate()
                .map(|(k, (level, _))| Reading {
                    level,
                    y: (i + j + k) as f64 + 0.1,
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
        let mut coefficients = Param::new(vectd::new([0.0; 6]));
        coefficients.optimize = false;
        m.sensors.push(Sensor {
            offset,
            drift: Param::new(0.4),
            coefficients,
            weight: 1.0,
            channels,
            hb: VarSelfBlock::new(),
        });
    }
    m
}

fn options(grouping: SchurGrouping) -> SparseFaerOptions {
    SparseFaerOptions::default()
        .with_policy(SchurPolicy::Force)
        .with_envelope_schur(EnvelopeMode::Never)
        .with_schur_grouping(grouping)
}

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
        (
            auto().with_mixed_precision(Some(Default::default())),
            true,
            MixedPrecision,
        ),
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

fn diagonal_fault(device: Option<GpuDevice>) {
    use arael::simple_lm::{DiagonalFault, SolveFailureKind};

    let mut m = build();
    // The drift is public scalar 8 but physical scalar 0. Its prior
    // and all its measurements have zero derivative in this instance.
    m.sensors[0].weight = 0.0;
    for r in &mut m.sensors[0].channels[0].readings {
        r.y = 0.0;
    }
    let mut x = Vec::new();
    m.serialize(&mut x);
    let opts = options(SchurGrouping::Auto).with_gpu(device);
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

fn session(device: Option<GpuDevice>) {
    let opts = options(SchurGrouping::Auto).with_gpu(device.clone());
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
        let expected = reference
            .solve_with(&mut SparseFaer::from_options(&options(SchurGrouping::Off)), &cfg)
            .unwrap();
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
        if device.is_some() {
            assert_eq!(r.gpu.unwrap().work, arael::simple_lm::GpuWork::Loop);
        }
        close(&expected.x, &r.x);
        close(&[expected.end_cost], &[r.end_cost]);
    }
}

#[test]
fn session_reuses_pairs_and_rechecks_after_invalidation() {
    session(None);
    diagonal_fault(None);
}

#[cfg(any(feature = "gpu-cpu", feature = "gpu-cuda", feature = "gpu-hip"))]
#[test]
fn device_assembly_and_host_assembly_use_the_same_pairs() {
    let expected = linearizations(&options(SchurGrouping::Off), 0);
    for device in [
        #[cfg(feature = "gpu-cpu")]
        GpuDevice::cpu(),
        #[cfg(feature = "gpu-cuda")]
        GpuDevice::cuda(0),
        #[cfg(feature = "gpu-hip")]
        GpuDevice::hip(0),
    ] {
        let wide = options(SchurGrouping::Auto)
            .with_schur_grouping_max_width(9)
            .with_schur_grouping_l2_factor(0.0)
            .with_gpu(Some(device.clone()));
        let (plan, step) = wide_solve(true, &wide);
        assert_eq!(plan.grouped_pairs, 2);
        close(&step, &wide_solve(true, &options(SchurGrouping::Off)).1);
        if device.backend() == arael::simple_lm::GpuBackend::Cuda {
            let (declined, _) = wide_solve(true, &wide.with_schur_grouping_l2_factor(1.0));
            assert_eq!(declined.grouping.status, SchurGroupingStatus::Cache);
        }
        for assembly in [false, true] {
            let opts = options(SchurGrouping::Auto)
                .with_gpu(Some(device.clone()))
                .with_gpu_assembly(assembly);
            close(&expected, &linearizations(&opts, 2));
        }
        diagonal_fault(Some(device.clone()));
        session(Some(device));
    }
}
