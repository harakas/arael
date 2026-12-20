//! The statistics of the presets' scenes against their targets, for fitting
//! the presets:
//!
//!   cargo run -r --bin stats [preset...]
//!
//! Without presets, every one. BA_SEED sets the seed (default 1). BA_TUNE
//! overrides a preset's fields while fitting it, comma-separated
//! `field=value` pairs: candidates, detect, point_skew, image_skew,
//! min_depth, max_depth, max_angle, noise_px, height, pitch, frames, room
//! (`x:y:z`), pos_jitter, yaw_jitter.
//!
//!   BA_TUNE=detect=0.8,point_skew=2 cargo run -r --bin stats dslr

use ba_synth_bench::scene;

fn tune(p: &mut scene::Preset, spec: &str) {
    for kv in spec.split(',').filter(|s| !s.is_empty()) {
        let (k, v) = kv.split_once('=').unwrap_or_else(|| panic!("BA_TUNE: {kv} is not field=value"));
        let f = || v.parse::<f64>().unwrap_or_else(|_| panic!("BA_TUNE: {kv}: not a number"));
        match k {
            "candidates" => p.draws.candidates = f() as usize,
            "detect" => p.draws.detect = f(),
            "point_skew" => p.draws.point_skew = f(),
            "image_skew" => p.draws.image_skew = f(),
            "min_depth" => p.draws.min_depth = f(),
            "max_depth" => p.draws.max_depth = f(),
            "max_angle" => p.draws.max_angle = f(),
            "noise_px" => p.draws.noise_px = f(),
            "height" => p.layout.height = f(),
            "pitch" => p.layout.pitch = f(),
            "frames" => p.frames = f() as usize,
            "pos_jitter" => p.layout.pos_jitter = f(),
            "yaw_jitter" => p.layout.yaw_jitter = f(),
            "laps" => p.layout.laps = f() as usize,
            "object_share" => p.layout.object_share = f(),
            "room" => {
                let r: Vec<f64> = v.split(':').map(|x| x.parse().expect("BA_TUNE room: x:y:z")).collect();
                p.layout.room = [r[0], r[1], r[2]];
            }
            _ => panic!("BA_TUNE: unknown field {k}"),
        }
    }
}

fn main() {
    let seed: u64 = std::env::var("BA_SEED").ok().map(|v| v.parse().expect("BA_SEED: an integer")).unwrap_or(1);
    let tuning = std::env::var("BA_TUNE").unwrap_or_default();
    let names: Vec<String> = std::env::args().skip(1).collect();
    for mut p in scene::presets() {
        if !names.is_empty() && !names.iter().any(|n| n == p.name) {
            continue;
        }
        tune(&mut p, &tuning);
        let t0 = std::time::Instant::now();
        let s = scene::generate(&p, seed);
        let gen = t0.elapsed().as_secs_f64();
        println!("== {} ({}), seed {seed}: generated in {gen:.2} s", p.name, p.about);
        println!("  {} parameters, {} residuals; start cost {:.4e}, truth cost {:.4e}",
            s.parameters(), s.residuals(),
            scene::reference_cost(&s, &s.start), scene::reference_cost(&s, &s.truth));
        println!("{}", scene::stats(&s).report(p.targets.as_ref()));
    }
}
