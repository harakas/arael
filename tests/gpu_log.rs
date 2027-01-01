// What a solve logs about its GPU: a warning when one is given and the
// route does not run on it, and under `verbose` the device and its share of
// the work. One test in a binary of its own: the log's sink is the
// process's, and the test asserts what is absent too.
#![cfg(feature = "gpu-cpu")]

use std::sync::{Arc, Mutex};

use arael::log::{self, Level};
use arael::model::{CrossBlock, Param, SelfBlock};
use arael::refs::{self, Ref};
use arael::simple_lm::{
    lm_solve, BlockSupernodalMode, EnvelopeMode, GpuDevice, LmConfig, RootProblem, SchurPolicy, SolveOrdering, SparseFaer, SparseFaerOptions,
};

#[arael::model]
#[arael(constraint(hb, { [(pose.x - pose.ax) * 0.1, (pose.y - pose.ay) * 0.1] }))]
struct Pose {
    x: Param<f64>,
    y: Param<f64>,
    ax: f64,
    ay: f64,
    hb: SelfBlock<Pose>,
}

#[arael::model]
struct Landmark {
    x: Param<f64>,
    y: Param<f64>,
    hb: SelfBlock<Landmark>,
}

#[arael::model]
#[arael(constraint(hb, { [l.x - p.x - obs.dx, l.y - p.y - obs.dy] }))]
struct Obs {
    #[arael(ref = root.poses)]
    p: Ref<Pose>,
    #[arael(ref = root.landmarks)]
    l: Ref<Landmark>,
    dx: f64,
    dy: f64,
    hb: CrossBlock<Pose, Landmark>,
}

#[arael::model]
#[arael(root)]
struct World {
    poses: refs::Vec<Pose>,
    landmarks: refs::Vec<Landmark>,
    obs: std::vec::Vec<Obs>,
}

/// Six poses near their anchors, each seeing all of the `landmarks`.
fn build(landmarks: usize) -> World {
    let mut w = World { poses: refs::Vec::new(), landmarks: refs::Vec::new(), obs: std::vec::Vec::new() };
    let pose = |i: usize| (i as f64, 0.5 * i as f64);
    let landmark = |j: usize| (j as f64, 2.0 + j as f64);
    for i in 0..6 {
        let (x, y) = pose(i);
        w.poses.push(Pose { x: Param::new(x + 0.05), y: Param::new(y - 0.05), ax: x, ay: y, hb: SelfBlock::new() });
    }
    for j in 0..landmarks {
        let (x, y) = landmark(j);
        w.landmarks.push(Landmark { x: Param::new(x - 0.05), y: Param::new(y + 0.05), hb: SelfBlock::new() });
    }
    for i in 0..6 {
        for j in 0..landmarks {
            let ((px, py), (lx, ly)) = (pose(i), landmark(j));
            w.obs.push(Obs { p: w.poses.ref_at(i), l: w.landmarks.ref_at(j), dx: lx - px, dy: ly - py, hb: CrossBlock::new() });
        }
    }
    w
}

#[test]
fn a_solve_logs_what_its_gpu_does() {
    let seen: Arc<Mutex<Vec<(Level, String)>>> = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&seen);
    log::set_sink(move |level, msg| sink.lock().unwrap().push((level, msg.to_string())));
    // a solve's log
    let solve_of = |landmarks: usize, opts: SparseFaerOptions, verbose: bool| {
        seen.lock().unwrap().clear();
        let mut w = build(landmarks);
        let mut params = Vec::new();
        RootProblem::serialize(&mut w, &mut params);
        let r = lm_solve(&params, &mut SparseFaer::from_options(&opts), &mut w, &LmConfig { max_iters: 20, verbose, ..Default::default() }).unwrap();
        (seen.lock().unwrap().clone(), r)
    };
    let solve = |opts: SparseFaerOptions, verbose: bool| solve_of(8, opts, verbose);
    let reduced = || SparseFaerOptions::default().with_policy(SchurPolicy::Force);
    let supernodal = || reduced().with_envelope_schur(EnvelopeMode::Never).with_block_supernodal(BlockSupernodalMode::Always);
    let unused = |log: &[(Level, String)]| -> Vec<String> {
        log.iter().filter(|(l, m)| *l == Level::Warn && m.contains("was given and is not used")).map(|(_, m)| m.clone()).collect()
    };
    let about_gpu = |log: &[(Level, String)]| log.iter().filter(|(_, m)| m.starts_with("gpu: cpu:0 ")).count();

    // the verbose setup report: its items add up to its total, the GPU's
    // open one of them when the solver has a GPU
    let setup_items = |log: &[(Level, String)]| -> (String, Vec<f64>) {
        let line = log.iter().find(|(l, m)| *l == Level::Info && m.starts_with("schur: setup")).unwrap_or_else(|| panic!("the setup report in {log:?}"));
        let nums: Vec<f64> = line.1.split_whitespace().filter_map(|t| t.parse().ok()).collect();
        let parts: f64 = nums[1..].iter().sum();
        assert!((nums[0] - parts).abs() <= 0.05 * nums.len() as f64, "{}", line.1);
        (line.1.clone(), nums)
    };

    // an attempt's line of the verbose log, `i/j: a->b / d, lambda=l
    // (step=us ...)`: all of them, and the lines the device's attempts used
    // to get beside them
    let attempts = |log: &[(Level, String)]| -> Vec<String> { log.iter().filter(|(_, m)| m.contains(" (step=")).map(|(_, m)| m.clone()).collect() };
    let beside = |log: &[(Level, String)]| log.iter().filter(|(_, m)| m.starts_with("gpu schur")).count();

    // no GPU: nothing about one
    let (log, _) = solve(supernodal(), true);
    assert_eq!(about_gpu(&log), 0, "{log:?}");
    let (line, nums) = setup_items(&log);
    assert!(!line.contains("GPU") && nums.len() == 6, "{line}");
    assert!(!attempts(&log).is_empty() && attempts(&log).iter().all(|l| !l.contains("gpu=")), "{log:?}");

    // on the device: no warning, and quiet unless verbose
    let (log, r) = solve(supernodal().with_gpu(Some(GpuDevice::cpu())), false);
    assert_ne!(r.gpu.unwrap().work, arael::simple_lm::GpuWork::Unused);
    assert_eq!(about_gpu(&log), 0, "{log:?}");
    let (log, _) = solve(supernodal().with_gpu(Some(GpuDevice::cpu())), true);
    assert!(unused(&log).is_empty(), "{log:?}");
    let line = log.iter().find(|(l, m)| *l == Level::Info && m.starts_with("gpu: cpu:0 ")).unwrap_or_else(|| panic!("the device's line in {log:?}"));
    assert!(line.1.contains(", wide f64 -- ") && line.1.contains("on the device"), "{}", line.1);
    let (line, nums) = setup_items(&log);
    assert!(line.contains(" + ordering it ") && line.contains(" + opening the GPU ") && nums.len() == 7, "{line}");
    // each attempt's line ends with the device's time in it, in
    // microseconds, and no line of the device's own stands beside it
    let lines = attempts(&log);
    assert!(!lines.is_empty() && beside(&log) == 0, "{log:?}");
    for l in &lines {
        let us = l.rsplit_once(", gpu=").and_then(|(_, t)| t.strip_suffix(')')).unwrap_or_else(|| panic!("the device's time in `{l}`"));
        assert!(us.parse::<u64>().is_ok_and(|us| us > 0), "{l}");
    }

    // mixed precision: the attempt's line has the refinement too
    let (log, _) = solve(supernodal().with_mixed_precision(Some(Default::default())).with_gpu(Some(GpuDevice::cpu())), true);
    let lines = attempts(&log);
    assert!(!lines.is_empty() && beside(&log) == 0, "{log:?}");
    assert!(lines.iter().all(|l| l.contains(", gpu=") && l.contains(" refinement step") && l.contains(", residual ")), "{lines:?}");

    // conjugate gradients on the formed reduced system run on the device
    // too: no warning, and under verbose each attempt's iterations
    let (log, r) = solve(reduced().with_iterative_schur(Default::default()).with_gpu(Some(GpuDevice::cpu())), true);
    let g = r.gpu.unwrap();
    assert!(g.solve == Some(arael::simple_lm::GpuSolve::ConjugateGradients) && !g.f32_system, "an f64 solve, its system in f64: {g:?}");
    assert!(unused(&log).is_empty(), "{log:?}");
    let lines = attempts(&log);
    assert!(!lines.is_empty() && beside(&log) == 0, "{log:?}");
    assert!(lines.iter().all(|l| l.contains(", gpu=") && l.contains(", cg ") && l.contains(" iteration") && l.contains(" queued in 1 round), residual ")), "{lines:?}");

    // mixed precision with conjugate gradients: on the device the reduced
    // system in f32, no warning; on the CPU ignored, with a warning
    let mixed = |log: &[(Level, String)]| log.iter().filter(|(l, m)| *l == Level::Warn && m.starts_with("mixed precision is ignored")).count();
    assert_eq!(mixed(&log), 0, "{log:?}");
    let cg_mixed = || reduced().with_iterative_schur(Default::default()).with_mixed_precision(Some(Default::default()));
    let (log, r) = solve(cg_mixed().with_gpu(Some(GpuDevice::cpu())), false);
    let g = r.gpu.unwrap();
    assert!(g.f32_system && g.solve == Some(arael::simple_lm::GpuSolve::ConjugateGradients), "{g:?}");
    assert_eq!(mixed(&log), 0, "{log:?}");
    let (log, _) = solve(cg_mixed(), false);
    assert_eq!(mixed(&log), 1, "{log:?}");
    // the implicit route is on the CPU also with a GPU given
    let (log, _) = solve(reduced().with_implicit_schur(Default::default()).with_mixed_precision(Some(Default::default())).with_gpu(Some(GpuDevice::cpu())), false);
    assert_eq!(mixed(&log), 1, "{log:?}");

    // out of memory for the landmarks at once: the log says how they are
    // eliminated, and nothing without a limit
    let in_batches = |log: &[(Level, String)]| log.iter().filter(|(_, m)| m.contains("the variables are eliminated in ")).map(|(_, m)| m.clone()).collect::<Vec<_>>();
    let gpu = GpuDevice::cpu();
    let (log, _) = solve_of(4000, supernodal().with_gpu(Some(gpu.clone())), true);
    assert!(in_batches(&log).is_empty(), "{log:?}");
    let limited = GpuDevice::cpu().with_memory_limit(Some(gpu.peak_bytes() * 5 / 8));
    let (log, r) = solve_of(4000, supernodal().with_gpu(Some(limited)), true);
    let g = r.gpu.unwrap();
    assert_eq!((g.work, g.elimination), (arael::simple_lm::GpuWork::Loop, Some(arael::simple_lm::GpuElimination::HessianBatches)));
    assert!(log.iter().any(|(_, m)| m.starts_with("gpu: cpu:0 ") && m.ends_with(", variables eliminated in batches with their Hessian tiles")), "{log:?}");
    let lines = in_batches(&log);
    assert!(lines.len() == 1 && lines[0].contains("in 16 batches, and the Hessian's tiles between them and the others formed for one batch at a time: at once, "), "{lines:?}");

    // given and not used: one warning a solve, naming the route that ran
    let cases = [
        (reduced().with_implicit_schur(Default::default()), "the reduced system is solved by conjugate gradients without being formed"),
        (reduced().with_envelope_schur(EnvelopeMode::Always).with_ordering(SolveOrdering::Natural), "the reduced system is factored under its envelope"),
        (reduced().with_envelope_schur(EnvelopeMode::Never).with_block_supernodal(BlockSupernodalMode::Never), "the reduced system is factored by the scalar sparse Cholesky"),
        (SparseFaerOptions::default().with_policy(SchurPolicy::Never).with_block_supernodal(BlockSupernodalMode::Never), "the whole system is factored by the scalar sparse Cholesky"),
    ];
    for (opts, route) in cases {
        let (log, r) = solve(opts.with_gpu(Some(GpuDevice::cpu())), false);
        let g = r.gpu.unwrap();
        assert_eq!((g.work, g.elimination), (arael::simple_lm::GpuWork::Unused, None), "{route}");
        let warnings = unused(&log);
        assert_eq!(warnings.len(), 1, "{route}: {log:?}");
        assert!(warnings[0].starts_with("gpu: cpu:0 was given and is not used -- ") && warnings[0].contains(&format!("{route}, on the host.")), "{route}: {}", warnings[0]);
    }
    // A natural envelope is known to run on the host. Automatic ordering
    // can require device properties before the envelope is chosen.
    let envelope = reduced().with_envelope_schur(EnvelopeMode::Always)
        .with_gpu(Some(GpuDevice::shared(arael::simple_lm::GpuBackend::Cpu, 7)));
    let (log, _) = solve(envelope.clone().with_ordering(SolveOrdering::Natural), false);
    assert!(!log.iter().any(|(_, m)| m.contains("index 0 only, not 7")), "{log:?}");
    let (log, r) = solve(envelope, false);
    assert_eq!(r.gpu.unwrap().work, arael::simple_lm::GpuWork::Unused);
    assert!(log.iter().any(|(l, m)| *l == Level::Warn && m.contains("index 0 only, not 7")), "{log:?}");
    log::reset_sink();
}
