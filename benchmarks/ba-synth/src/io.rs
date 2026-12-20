//! The problem file the C++ runners read, and the solution file they write.
//! Little-endian, read by `cpp/ceres_ba_synth.cpp`'s `load` and written by
//! its `save`:
//!
//! ```text
//! problem:  "BASYNTH1"
//!           u32 cameras, frames, points, observations, held axis, loss kind
//!           f64 loss k2
//!           per camera: u32 model, f64 params[12], u32 refined (bit i: param i),
//!                       f64 cam-from-rig q[4] (w, x, y, z), t[3]
//!           per frame:  u32 n, u32 camera[n], f64 q[4], t[3] (rig-from-world)
//!           per point:  f64 x, y, z
//!           per observation: u32 frame, camera, point, f64 u, v
//! solution: "BASOLUT1"
//!           u32 frames, cameras, points
//!           per frame: f64 q[4], t[3]; per camera: f64 params[12];
//!           per point: f64 x, y, z
//! ```

use crate::scene::{Pose, Scene, Solution};
use std::io::{Read, Write};

fn u32s(out: &mut Vec<u8>, v: &[u32]) {
    for x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
}

fn f64s(out: &mut Vec<u8>, v: &[f64]) {
    for x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
}

/// Write the scene's start state for the C++ runners.
pub fn write_problem(s: &Scene, path: &std::path::Path) -> std::io::Result<()> {
    let mut b = Vec::with_capacity(64 + s.obs.len() * 28 + s.start.points.len() * 24);
    b.extend_from_slice(b"BASYNTH1");
    u32s(&mut b, &[s.cameras.len() as u32, s.start.frames.len() as u32, s.start.points.len() as u32,
                   s.obs.len() as u32, s.held_axis as u32, s.loss.kind]);
    f64s(&mut b, &[s.loss.k2]);
    for (k, c) in s.cameras.iter().enumerate() {
        u32s(&mut b, &[c.intrinsics.model as u32]);
        f64s(&mut b, &s.start.cameras[k]);
        let mask = c.intrinsics.refined().iter().fold(0u32, |m, &i| m | (1 << i));
        u32s(&mut b, &[mask]);
        f64s(&mut b, &c.cam_from_rig.q);
        f64s(&mut b, &c.cam_from_rig.t);
    }
    for (f, fr) in s.start.frames.iter().enumerate() {
        u32s(&mut b, &[s.frame_cameras[f].len() as u32]);
        u32s(&mut b, &s.frame_cameras[f]);
        f64s(&mut b, &fr.q);
        f64s(&mut b, &fr.t);
    }
    for p in &s.start.points {
        f64s(&mut b, p);
    }
    for o in &s.obs {
        u32s(&mut b, &[o.frame, o.camera, o.point]);
        f64s(&mut b, &o.px);
    }
    std::fs::File::create(path)?.write_all(&b)
}

/// Read a solution file. `Err` says what is wrong with it rather than
/// reading past its end: a runner that died mid-write leaves a short file.
pub fn read_solution(path: &std::path::Path, s: &Scene) -> Result<Solution, String> {
    let mut bytes = Vec::new();
    std::fs::File::open(path)
        .and_then(|mut f| f.read_to_end(&mut bytes))
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let mut at = 0usize;
    let mut take = |n: usize| -> Result<&[u8], String> {
        let out = bytes.get(at..at + n).ok_or_else(|| format!("{}: truncated at byte {at}", path.display()))?;
        at += n;
        Ok(out)
    };
    if take(8)? != b"BASOLUT1" {
        return Err(format!("{}: not a solution file", path.display()));
    }
    let mut u = || -> Result<usize, String> { Ok(u32::from_le_bytes(take(4)?.try_into().unwrap()) as usize) };
    let (nf, nc, np) = (u()?, u()?, u()?);
    if (nf, nc, np) != (s.start.frames.len(), s.cameras.len(), s.start.points.len()) {
        return Err(format!("{}: {nf} frames, {nc} cameras, {np} points; the scene has {}, {}, {}",
            path.display(), s.start.frames.len(), s.cameras.len(), s.start.points.len()));
    }
    let mut f = |n: usize| -> Result<Vec<f64>, String> {
        let raw = take(8 * n)?;
        Ok(raw.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect())
    };
    let mut frames = Vec::with_capacity(nf);
    for _ in 0..nf {
        let v = f(7)?;
        frames.push(Pose { q: [v[0], v[1], v[2], v[3]], t: [v[4], v[5], v[6]] });
    }
    let mut cameras = Vec::with_capacity(nc);
    for _ in 0..nc {
        cameras.push(f(12)?.try_into().unwrap());
    }
    let mut points = Vec::with_capacity(np);
    for _ in 0..np {
        let v = f(3)?;
        points.push([v[0], v[1], v[2]]);
    }
    Ok(Solution { frames, cameras, points })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A solution file that stops short is reported, not read past.
    #[test]
    fn a_truncated_solution_is_an_error() {
        let mut p = crate::scene::preset("dslr");
        p.draws.candidates = 500;
        let s = crate::scene::generate(&p, 1);
        let dir = std::env::temp_dir().join("ba_synth_io_test");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("short.bin");
        let mut b = b"BASOLUT1".to_vec();
        for n in [s.start.frames.len(), s.cameras.len(), s.start.points.len()] {
            b.extend_from_slice(&(n as u32).to_le_bytes());
        }
        b.extend_from_slice(&1.0f64.to_le_bytes());
        std::fs::write(&path, &b).unwrap();
        let e = read_solution(&path, &s).err().expect("a truncated file must not read");
        assert!(e.contains("truncated"), "{e}");
        std::fs::remove_dir_all(&dir).ok();
    }
}
