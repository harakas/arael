// Synthetic bundle adjustment benchmark: arael vs Ceres on generated shared-
// camera and rig problems (scene.rs's presets), on the shared benchmark
// harness (benchmarks/harness) -- the same probes, timing rules, table and
// core pin as bal, slam, pgo and loc. Local to this benchmark: the scenes, the
// reference cost every system is scored by, and the accuracy against the
// generated truth.

use std::rc::Rc;

use ba_synth_bench::runner::{cg_options, label_of, routes, Problem, Route};
use ba_synth_bench::{io, model, scene};

/// The presets of the run: BA_PRESET (comma-separated names), every one but
/// the optional ones when unset; with BA_OUTLIERS (a share of the
/// observations replaced by uniform pixels) and BA_LOSS (`none`, or
/// `cauchy`, `soft_l1` or `huber` with the scale in pixels: `cauchy:2`)
/// applied to each.
fn selected(names: Option<&str>) -> Vec<scene::Preset> {
    let outliers: Option<f64> = bench_harness::env::parsed("BA_OUTLIERS", "a share of the observations");
    if let Some(o) = outliers {
        assert!((0.0..=1.0).contains(&o), "BA_OUTLIERS={o}: expected a fraction in [0, 1]");
    }
    let loss = std::env::var("BA_LOSS").ok().map(|v| parse_loss(&v).unwrap_or_else(|why| {
        eprintln!("BA_LOSS={v}: {why}");
        std::process::exit(2);
    }));
    let mut presets = match names {
        Some(v) => v.split(',').map(|n| scene::preset(n.trim())).collect(),
        None => scene::default_presets(),
    };
    for p in &mut presets {
        if let Some(o) = outliers {
            p.draws.outliers = o;
        }
        if let Some(l) = loss {
            p.loss = l;
        }
    }
    presets
}

fn parse_loss(v: &str) -> Result<scene::Loss, String> {
    if v == "none" {
        return Ok(scene::Loss { kind: 0, k2: 1.0 });
    }
    let (name, scale) = v.split_once(':').ok_or("expected none or <loss>:<scale in px>")?;
    let kind = match name {
        "cauchy" => 1,
        "soft_l1" => 2,
        "huber" => 3,
        _ => return Err(format!("unknown loss {name}: none, cauchy, soft_l1 or huber")),
    };
    let a: f64 = scale.parse().map_err(|_| format!("{scale} is not a scale"))?;
    let k2 = a * a;
    if a <= 0.0 || k2 == 0.0 || !k2.is_finite() {
        return Err("the scale and its square must be finite and positive".into());
    }
    Ok(scene::Loss { kind, k2 })
}

/// BA_SEED, the scenes' seed (default 1).
fn seed() -> u64 {
    bench_harness::env::parsed("BA_SEED", "a seed").unwrap_or(1)
}

/// The shared environment variables this benchmark does not read
/// (`bench_harness::env::check`).
const NOT_READ: &[&str] = &["ARAEL_ENVELOPE", "BENCH_COV"];

fn print_header(rounds: usize, presets: &[scene::Preset]) {
    use bench_harness::header::Header;
    Header::new("ba-synth-bench")
        .rounds(rounds)
        .line("presets", format!("{} [BA_PRESET]", presets.iter().map(|p| p.name).collect::<Vec<_>>().join(", ")))
        .line("seed", format!("{} [BA_SEED]", seed()))
        .line("outliers, loss", format!("{} [BA_OUTLIERS], {} [BA_LOSS]",
            presets.first().map_or(0.0, |p| p.draws.outliers),
            presets.first().map_or("none".into(), |p| p.loss.name())))
        .systems()
        .line("arael lambda0", match bench_harness::arael::lambda0_override() {
            Some(v) => format!("{v:e} -- ARAEL_LAMBDA0 overrides every preset"),
            None => format!("per preset: {} [ARAEL_LAMBDA0]",
                presets.iter().map(|p| format!("{} {:e}", p.name, p.lambda0)).collect::<Vec<_>>().join(", ")),
        })
        .line("ceres radius0", match std::env::var("CERES_RADIUS0") {
            Ok(v) => format!("{v} -- CERES_RADIUS0 overrides every preset"),
            Err(_) => format!("per preset: {} [CERES_RADIUS0]",
                presets.iter().map(|p| format!("{} {:e}", p.name, p.ceres_radius0)).collect::<Vec<_>>().join(", ")),
        })
        .line("arael schur-cg", {
            let cg = cg_options();
            format!("tol {:e} [ARAEL_CG_TOL], max iters {} [ARAEL_CG_MAXITER], restart {} [ARAEL_CG_RESTART]",
                cg.tol, cg.max_iters, cg.restart_every)
        })
        .ceres("ceres_ba_synth")
        .gpu()
        .verbose()
        .memory()
        .core()
        .print();
}

/// Peak memory: each arael row alone in a process of its own (VmHWM is the
/// process's high-water mark). BA_MEM names the row, BA_MEM_PRESET the preset.
fn mem_pass(which: &str, preset: &scene::Preset) {
    use bench_harness::arael::memory_solve;
    let s = Rc::new(scene::generate(preset, seed()));
    let iters = bench_harness::env::mem_iters();
    for (route, f32_row) in routes() {
        if label_of(route, f32_row) != which {
            continue;
        }
        let p = Problem { scene: s, lambda0: preset.lambda0, route };
        if f32_row {
            memory_solve::<model::SceneF>(&p, iters);
        } else {
            memory_solve::<model::Scene>(&p, iters);
        }
        bench_harness::mem::report_peak();
        return;
    }
    panic!("unknown system for the memory pass: {which}");
}

/// Ceres's linear solvers: dense_schur while the reduced system is small
/// (a few hundred frames, Ceres's own guidance), sparse_schur and
/// iterative_schur; sparse_schur_cuda when the Ceres build has it.
fn ceres_linsolvers(p: &scene::Preset) -> Vec<&'static str> {
    let mut v = if p.frames <= 400 { vec!["dense_schur"] } else { vec![] };
    v.extend(["sparse_schur", "iterative_schur"]);
    if bench_harness::ceres::cuda_rows("ceres_ba_synth") {
        v.push("sparse_schur_cuda");
    }
    v
}

/// An external system's cost at the start, as it computes it, must be the
/// reference cost: the proof it minimizes the same objective.
fn check_initial(label: &str, reported: f64, reference: f64) {
    let rel = ((reported - reference) / reference).abs();
    assert!(rel < 1e-9, "{label} initial cost {reported} vs reference {reference} (rel {rel:.2e})");
}

struct Ext {
    row: bench_harness::table::Row<scene::Solution>,
    initial_cost: f64,
}

fn run_ceres(problem: &std::path::Path, linsolver: &str, radius0: f64, s: &scene::Scene) -> Result<Ext, String> {
    let out = std::env::temp_dir().join(format!("ceres_ba_synth_{linsolver}.bin"));
    let mut cmd = std::process::Command::new(bench_harness::ceres::runner("ceres_ba_synth"));
    if std::env::var("CERES_RADIUS0").is_err() {
        cmd.env("CERES_RADIUS0", format!("{radius0:e}"));
    }
    cmd.args([problem.to_str().unwrap(), out.to_str().unwrap(), linsolver]);
    let p = bench_harness::external::run(cmd);
    let solution = io::read_solution(&out, s)?;
    let mut row = bench_harness::table::Row::new(p.solve_ms, p.first_iter_ms, p.iterations, solution);
    row.accepted = p.accepted;
    row.full_ms = p.full_ms;
    row.iters = p.iters;
    row.peak_mb = p.json.get("peak_mb").and_then(|v| v.as_f64());
    Ok(Ext {
        row,
        initial_cost: p.json.get("initial_cost").and_then(|v| v.as_f64()).expect("runner reported no initial_cost"),
    })
}

/// The geometry the shared table is generic over.
struct Geo<'a>(&'a scene::Scene);

impl bench_harness::table::Geometry for Geo<'_> {
    type Solution = scene::Solution;

    // The gauge is held (frame 0 and one coordinate of frame 1), so two
    // solutions are compared by their frame centres without alignment,
    // relative to the centres' spread. Converged rows sit within about 1e-3
    // of each other (the valley is flat: equal costs to 3e-6 at 9e-4).
    const DISTANCE_GATE: f64 = 2e-3;
    const DISTANCE_GATE_NAME: &'static str = "frame-centre RMS distance to the best < 2e-3 of their spread";

    fn cost(&self, s: &scene::Solution) -> f64 {
        scene::reference_cost(self.0, s)
    }

    fn distance(a: &scene::Solution, b: &scene::Solution) -> f64 {
        scene::center_distance(a, b)
    }

    // What the result is worth: the reprojection error's median and 95th
    // percentile (px), and against the generated truth the frame centres'
    // RMS error, the rotations' RMS error and the focal lengths' mean
    // relative error.
    const QUALITY_HEAD: &'static str = "px p50/p95   centre   rotation   focal";
    fn quality(&self, s: &scene::Solution, _best: &scene::Solution) -> Option<String> {
        let e = scene::reprojection_errors(self.0, s);
        let pct = |q: f64| e[((e.len() - 1) as f64 * q).round() as usize];
        let (c, r, f) = scene::accuracy(self.0, s);
        Some(format!("{:.3}/{:.3} {:>6.2}mm {:>7.4}deg {:>8.2e}", pct(0.5), pct(0.95), c * 1e3, r, f))
    }
}

fn main() {
    bench_harness::env::check(NOT_READ);
    bench_harness::pin::enforce_cores();
    let memory = std::env::var("BA_MEM").ok();
    let names = match &memory {
        Some(_) => Some(std::env::var("BA_MEM_PRESET").expect("BA_MEM_PRESET")),
        None => std::env::var("BA_PRESET").ok(),
    };
    let presets = selected(names.as_deref());
    if let Some(which) = memory {
        let [preset] = presets.as_slice() else { panic!("expected one BA_MEM_PRESET") };
        mem_pass(&which, preset);
        return;
    }
    bench_harness::env::note_filtered();
    let rounds = bench_harness::env::rounds(3);
    print_header(rounds, &presets);

    let runner = bench_harness::ceres::runner("ceres_ba_synth");
    let ceres_ok = std::path::Path::new(&runner).exists();
    if !ceres_ok {
        eprintln!("WARNING: {runner} missing (cmake -B cpp/build cpp && cmake --build cpp/build); skipping Ceres");
    }

    for preset in &presets {
        let t0 = std::time::Instant::now();
        let s = Rc::new(scene::generate(preset, seed()));
        println!("\n=== {} : {} ===", preset.name, preset.about);
        println!("{} frames, {} images, {} cameras, {} points, {} observations, {} parameters; \
                  generated in {:.2} s; loss {}",
            s.start.frames.len(), s.images(), s.cameras.len(), s.start.points.len(), s.obs.len(),
            s.parameters(), t0.elapsed().as_secs_f64(), s.loss.name());
        println!("{}", scene::stats(&s).report(preset.targets.as_ref()));
        let initial = scene::reference_cost(&s, &s.start);
        println!("initial reference cost: {initial:.6e}, at the truth {:.6e}", scene::reference_cost(&s, &s.truth));

        // the preset's rows when BENCH_SYSTEMS is unset
        let filter = bench_harness::env::systems().or_else(|| preset.rows.map(str::to_string));
        if bench_harness::env::systems().is_none() {
            if let Some(rows) = preset.rows {
                println!("rows: {rows} (the preset's; BENCH_SYSTEMS overrides)");
            }
        }
        let want = |label: &str| bench_harness::env::wants_in(filter.as_deref(), label);
        let ceres_rows = ceres_ok
            && ceres_linsolvers(preset).iter().any(|l| want(&bench_harness::ceres::label(l)));

        let problem = std::env::temp_dir().join(format!("ba_synth_{}.bin", preset.name));
        if ceres_rows {
            io::write_problem(&s, &problem).unwrap_or_else(|e| panic!("cannot write {}: {e}", problem.display()));
        }

        let geo = Geo(&s);
        let mut t = bench_harness::table::Table::new(&geo);
        t.set_reference(&label_of(Route::Schur, false));
        for _ in 0..rounds {
            for (route, f32_row) in routes() {
                let label = label_of(route, f32_row);
                if !want(&label) {
                    continue;
                }
                let p = Problem { scene: Rc::clone(&s), lambda0: preset.lambda0, route };
                let row = if f32_row {
                    bench_harness::arael::run::<model::SceneF>(&p)
                } else {
                    bench_harness::arael::run::<model::Scene>(&p)
                };
                t.record_result(&label, row);
            }
            if ceres_rows {
                for linsolver in ceres_linsolvers(preset) {
                    let label = bench_harness::ceres::label(linsolver);
                    if !want(&label) {
                        continue;
                    }
                    match run_ceres(&problem, linsolver, preset.ceres_radius0, &s) {
                        Ok(e) => {
                            check_initial(&label, e.initial_cost, initial);
                            t.record(&label, e.row.inexact(linsolver == "iterative_schur"));
                        }
                        Err(why) => t.record_failure(&label, why),
                    }
                }
            }
        }
        if bench_harness::env::memory_pass() {
            for (route, f32_row) in routes() {
                let label = label_of(route, f32_row);
                if !want(&label) {
                    continue;
                }
                if let Some(mb) = bench_harness::mem::measure("BA_MEM", &label, &[("BA_MEM_PRESET", preset.name)]) {
                    t.set_peak_mb(&label, mb);
                }
            }
        }
        t.print();
    }
}
