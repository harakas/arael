// The importing crate: registers the model crate's layouts with one
// invocation, then defines its own entity, a cross-crate constraint, and
// f64 + f32 roots mixing local and imported types.

use arael::model::{CrossBlock, Param, SelfBlock, VarCrossBlock, VarSelfBlock};
use arael::refs::{self, Ref};
use arael::utils::Float;
use export_models::{Beacon, Cal, Far, Mark, Spring, Trio};

export_models::arael_import!();
// A second import of the same bundle must be harmless (diamond imports:
// two dependencies both re-exporting the same model crate).
export_models::arael_import!();

/// A local entity: one shared bias, weakly pulled to zero, its block
/// stored at its live size.
#[arael::model]
#[arael(constraint(hb, {
    [bias.v * 0.1]
}))]
pub struct Bias<T: Float> {
    pub v: Param<T>,
    pub hb: VarSelfBlock<Bias<T>, T>,
}

/// A LOCAL constraint over an IMPORTED entity and a local one -- the
/// CrossBlock rewrite resolves `Beacon_PARAM_COUNT` from the import.
#[arael::model]
#[arael(constraint(hb, {
    [(bk.pos.x + bl.v - biaslink.m) * 2.0]
}))]
pub struct BiasLink<T: Float> {
    #[arael(ref = root.beacons)]
    pub bk: Ref<Beacon<T>>,
    #[arael(ref = root.biases)]
    pub bl: Ref<Bias<T>>,
    pub m: T,
    pub hb: CrossBlock<Beacon<T>, Bias<T>, T>,
}

/// The same coupling through a block stored at its live size: the
/// `VarCrossBlock` rewrite resolves the imported count too.
#[arael::model]
#[arael(constraint(hb, {
    [(bk.pos.y - bl.v - biasvarlink.m) * 1.5]
}))]
pub struct BiasVarLink<T: Float> {
    #[arael(ref = root.beacons)]
    pub bk: Ref<Beacon<T>>,
    #[arael(ref = root.biases)]
    pub bl: Ref<Bias<T>>,
    pub m: T,
    pub hb: VarCrossBlock<Beacon<T>, Bias<T>, T>,
}

/// A local constraint reading an IMPORTED param-less record through a
/// data ref: `mk` joins no block, its fields are pure reads.
#[arael::model]
#[arael(constraint(hb, {
    [(bk.pos.y + bl.v - mk.anchor) * mk.w]
}))]
pub struct MarkLink<T: Float> {
    #[arael(ref = root.beacons)]
    pub bk: Ref<Beacon<T>>,
    #[arael(ref = root.biases)]
    pub bl: Ref<Bias<T>>,
    #[arael(ref = root.marks)]
    pub mk: Ref<Mark<T>>,
    pub hb: CrossBlock<Beacon<T>, Bias<T>, T>,
}

#[arael::model]
#[arael(root)]
pub struct World64 {
    pub beacons: refs::Vec<Beacon<f64>>,
    pub biases: refs::Vec<Bias<f64>>,
    pub springs: std::vec::Vec<Spring<f64>>,
    pub links: std::vec::Vec<BiasLink<f64>>,
    pub var_links: std::vec::Vec<BiasVarLink<f64>>,
    pub cals: refs::Vec<Cal<f64>>,
    pub marks: refs::Vec<Mark<f64>>,
    pub mark_links: std::vec::Vec<MarkLink<f64>>,
}

#[arael::model]
#[arael(root, f32)]
pub struct World32 {
    pub beacons: refs::Vec<Beacon<f32>>,
    pub biases: refs::Vec<Bias<f32>>,
    pub springs: std::vec::Vec<Spring<f32>>,
    pub links: std::vec::Vec<BiasLink<f32>>,
    pub var_links: std::vec::Vec<BiasVarLink<f32>>,
    pub cals: refs::Vec<Cal<f32>>,
    pub marks: refs::Vec<Mark<f32>>,
    pub mark_links: std::vec::Vec<MarkLink<f32>>,
}

/// Imported entities alone, of built-in types only: roots with a device
/// assembly.
#[arael::model]
#[arael(root)]
pub struct CalWorld64 {
    pub cals: refs::Vec<Cal<f64>>,
}

#[arael::model]
#[arael(root, f32)]
pub struct CalWorld32 {
    pub cals: refs::Vec<Cal<f32>>,
}

/// An imported entity whose fields are f64, in an f32 root.
#[arael::model]
#[arael(root, f32)]
pub struct FarWorld {
    pub fars: refs::Vec<Far>,
}

/// A local parent owns a cross block between an imported beacon and a bias.
#[arael::model]
pub struct Receiver {
    #[arael(ref = root.beacons)]
    pub beacon: Ref<Beacon<f64>>,
    #[arael(ref = root.biases)]
    pub bias: Ref<Bias<f64>>,
    pub samples: std::vec::Vec<Sample>,
    pub joint: CrossBlock<Beacon<f64>, Bias<f64>>,
}

#[arael::model]
#[arael(constraint([left, right, parent.joint], parent = receiver, {
    [receiver.beacon.pos.x + receiver.bias.v - cal.v[0]]
}))]
pub struct Sample {
    #[arael(ref = root.cals)]
    pub cal: Ref<Cal<f64>>,
    pub left: CrossBlock<Beacon<f64>, Cal<f64>>,
    pub right: CrossBlock<Bias<f64>, Cal<f64>>,
}

#[arael::model]
#[arael(root, marginalize(cals))]
pub struct PairedWorld {
    pub beacons: refs::Vec<Beacon<f64>>,
    pub cals: refs::Vec<Cal<f64>>,
    pub biases: refs::Vec<Bias<f64>>,
    pub receiver: Option<Receiver>,
}

/// A local entity whose params couple to the root's through `[hb, coo]`.
#[arael::model]
#[arael(constraint([hb, coo], {
    [(scaled.v * root.scale - scaled.t) * 2.0]
}))]
pub struct Scaled<T: Float> {
    pub v: Param<T>,
    pub t: T,
    pub hb: SelfBlock<Scaled<T>, T>,
}

/// The `coo` forms across the crate boundary: the imported N-ary
/// [`Trio`] and a local `[hb, coo]` to a root param.
#[arael::model]
#[arael(root)]
#[arael(constraint(hb, { [(worldcoo64.scale - 1.0) * 0.1] }))]
pub struct WorldCoo64 {
    pub scale: Param<f64>,
    pub beacons: refs::Vec<Beacon<f64>>,
    pub trios: std::vec::Vec<Trio<f64>>,
    pub scaled: refs::Vec<Scaled<f64>>,
    pub hb: SelfBlock<WorldCoo64>,
}
