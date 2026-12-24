//! Multi-root fixture: two roots at different precisions in one
//! crate. The export puts both shims in one capi crate (each in its
//! own module; symbols are root-prefixed) and each root's header in a
//! nested namespace (`cxx_mr::line` / `cxx_mr::decay`), so one C++
//! translation unit can use both. The entities are generic over the
//! float and each root instantiates them at its precision, so the
//! export spells them concretely per root. `Tie` is not generic and
//! names the generic `Cell` at its root's precision: in a `Ref`, in a
//! cross block and beside a math value spelled with the float. `Part`
//! holds the built-in components, at the root's precision and at an
//! explicit f64. `Far` solves for f64 parameters in the f32 root.

use arael::angle::AngleParam;
use arael::model::{Component, CrossBlock, Param, RecenteredParam, SelfBlock};
use arael::refs::{self, Ref};
use arael::transform::{ScaledTransformParam, TransformParam};
use arael::unitvec::UnitVecParam;
use arael::utils::Float;
use arael::vect::{vect2, vect3};

/// Root A (f64): fit y = k * x through the observations.
#[arael::model]
#[arael(constraint(root.hb, {
    [ob.y - line.k * ob.x]
}))]
#[derive(Default)]
pub struct Ob<T: Float> {
    pub x: T,
    pub y: T,
}

#[arael::model]
#[arael(root)]
#[derive(Default)]
pub struct Line {
    pub k: Param<f64>,
    pub obs: std::vec::Vec<Ob<f64>>,
    pub hb: SelfBlock<Line>,
}

/// Root B (f32): per-cell value pulled to its target against a weak
/// zero prior, so the optimum is a nonzero-cost compromise.
#[arael::model]
#[arael(constraint(hb, {
    [(cell.v - cell.t) * cell.w,
     cell.v * 0.5]
}))]
#[derive(Default)]
pub struct Cell<T: Float> {
    pub v: Param<T>,
    pub t: T,
    pub w: T,
    pub hb: SelfBlock<Cell<T>, T>,
}

/// Two cells of root B held `d` apart. Not generic: it names `Cell` at
/// the root's precision.
#[arael::model]
#[arael(constraint(hb, {
    [(b.v - a.v - tie.d) * 0.5]
}))]
#[derive(Default)]
pub struct Tie {
    #[arael(ref = root.cells)]
    pub a: Ref<Cell<f32>>,
    #[arael(ref = root.cells)]
    pub b: Ref<Cell<f32>>,
    pub d: f32,
    /// Data only, spelled with the float.
    pub at: vect2<f32>,
    pub hb: CrossBlock<Cell<f32>, Cell<f32>, f32>,
}

/// A built-in component inside a component.
#[arael::model]
#[arael(component)]
#[derive(Default)]
pub struct Mount<T: Float> {
    pub at: TransformParam<T>,
    pub gain: Param<T>,
}

impl<T: Float> Component for Mount<T> {}

/// The built-in components at root B's precision, each pulled to the data
/// beside it. The rotations of `pose`, `scaled` and `mount.at` are held.
#[arael::model]
#[arael(constraint(hb, {
    let p = part.pose.rotation_matrix * part.arm + part.pose.translation - part.at;
    let s = part.scaled.rotation_matrix * part.arm + part.scaled.translation - part.at;
    let m = part.mount.at.rotation_matrix * part.arm + part.mount.at.translation - part.at;
    let d = part.dir.unit - part.axis;
    [p.x, p.y, p.z, s.x, s.y, s.z, m.x, m.y, m.z, d.x, d.y, d.z,
     part.scaled.scale_factor - part.gain,
     part.mount.gain - part.gain,
     part.heading.angle - part.turn]
}))]
#[derive(Default)]
pub struct Part<T: Float> {
    pub pose: TransformParam<T>,
    pub scaled: ScaledTransformParam<T>,
    pub dir: UnitVecParam<T>,
    pub heading: AngleParam<T>,
    pub mount: Mount<T>,
    /// Held and in no constraint.
    pub fine: TransformParam<f64>,
    pub arm: vect3<T>,
    pub at: vect3<T>,
    pub axis: vect3<T>,
    pub gain: T,
    pub turn: T,
    pub hb: SelfBlock<Part<T>, T>,
}

/// Parameters and data in f64 in the f32 root, far from the origin.
#[arael::model]
#[arael(constraint(hb, {
    let p = far.frame.rotation_matrix.transpose() * (far.pos - far.frame.translation);
    let d = far.pos - far.goal;
    [p.x - far.seen.x, p.y - far.seen.y, p.z - far.seen.z, d.x, d.y, d.z]
}))]
#[derive(Default)]
pub struct Far {
    pub pos: RecenteredParam<vect3<f64>>,
    pub frame: TransformParam<f64>,
    pub goal: vect3<f64>,
    pub seen: vect3<f32>,
    pub hb: SelfBlock<Far, f32>,
}

#[arael::model]
#[arael(root, f32)]
#[derive(Default)]
pub struct Decay {
    pub cells: refs::Vec<Cell<f32>>,
    pub ties: std::vec::Vec<Tie>,
    pub parts: refs::Vec<Part<f32>>,
    pub fars: refs::Vec<Far>,
}
