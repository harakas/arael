//! The device assembly (feature `gpu`): the gradient, the Hessian's tile
//! values and the cost computed on a GPU from the model's constraints.
//!
//! A root whose constraints all have a device form gets an implementation
//! of [`DeviceRoot`] from `#[arael(root)]`: its layout ([`DeviceShape`]), a
//! walk of its structure (the entities' indices, the guards, the kept
//! instances' slots), a walk of its values (the entities' fixed values,
//! references and data, the root's data, the instances' data), the data
//! records' Rust and C++ mirrors and its constraint kernels in C++
//! ([`DeviceRoot::device_cpp`]).
//! [`DeviceAssembly`] lays a root out on a [`Device`] once per structure and
//! then assembles at any parameter vector into device blocks, which the
//! device solve reads in place: the model's data as columns and records in
//! one block, each value stored once in the table it belongs to (the root,
//! an entity table, an instance table), the sums in the route's [`Wide`]
//! scalar and no atomic writes (`arael-gpu/kernels/assembly.cpp`). The
//! structure is uploaded once; a refresh writes and uploads the values only
//! ([`Staging`]).
//!
//! The layout table holds the byte offset of every column in the block, one
//! `u64` each, in the order [`columns`] gives them, and the kernels take it
//! as a launch parameter (`Arg::Bytes`, `TABLE_PARAM(ArgLayout) L`, read
//! from the launch's parameters, not from device memory). A kernel reads a
//! column through its slot of the table (`ARAEL_COL_<name>`), so a root's
//! kernels compile once whatever the problem's size, and only the offsets
//! change with it. An index column that follows a rule has the rule in its
//! slot, and its values are not in the block ([`Form`]): the host writes
//! the whole structure, then the block is laid out for what is left of it
//! ([`Layout::packed`]).

mod batched;
mod index_form;

use index_form::Form;
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use arael_gpu::{Arg, Device, ENTRY_CHUNK, FIXED, GpuError, Launch, Scope, Section, TILE_STORE, Values, WIDE, Wide};

/// A root's device layout, as its generated code describes it.
#[derive(Clone, Debug)]
pub struct DeviceShape {
    /// Per entity type with a self block, in the store's order: the
    /// parameters of one entity.
    pub entities: Vec<usize>,
    /// Per referenced parameter field a constraint reads.
    pub references: Vec<DeviceReference>,
    /// How many cross arrays the store holds.
    pub crosses: usize,
    /// The root's constraint types, in the order of their kernels.
    pub constraints: Vec<DeviceConstraint>,
    /// Per entity table: the bytes of one entity's data record, a multiple
    /// of 16, zero for none.
    pub entity_data: Vec<usize>,
    /// The bytes of the root's data record, a multiple of 16, zero for
    /// none.
    pub root_data: usize,
}

/// One referenced parameter field of a [`DeviceShape`]: a parameter whose
/// step is measured from a reference that moves to it after every accepted
/// step, or whose values the device computes or keeps apart from it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceReference {
    /// Its entity array.
    pub entity: usize,
    /// The offset of its step among the entity's parameters.
    pub step: usize,
    /// The parameter's type: how its reference composes with its step.
    pub kind: ReferenceKind,
    /// Whether the parameter is of the wide scalar in a narrower root: its
    /// reference is kept and composed in it.
    pub wide: bool,
}

impl DeviceReference {
    /// The values of its reference, zero where the parameters are the value
    /// themselves.
    pub fn reference_len(&self) -> usize {
        match self.kind {
            ReferenceKind::Euler | ReferenceKind::MixedEuler => 9,
            ReferenceKind::Quaternion | ReferenceKind::UnitVec => 4,
            ReferenceKind::Transform => 7,
            ReferenceKind::SimpleEuler => if self.wide { 3 } else { 0 },
            ReferenceKind::Value(n) | ReferenceKind::Held(n) => n,
        }
    }

    /// Whether an accepted step moves the reference and zeroes the step.
    pub fn recentres(&self) -> bool {
        !matches!(self.kind, ReferenceKind::SimpleEuler | ReferenceKind::Held(_))
    }

    /// The scalar its reference is kept and composed in on a route of
    /// `values`: the root's, as the host's parameter keeps it, or the wide
    /// one.
    ///
    /// ```
    /// use arael::__gpu::{DeviceReference, ReferenceKind, Values, Wide};
    /// let f32s = Values::f32(Wide::Df32);
    /// let of = |wide| DeviceReference { entity: 0, step: 0, kind: ReferenceKind::Euler, wide };
    /// assert_eq!(of(false).scalar(f32s), f32s);
    /// assert_eq!(of(true).scalar(f32s), Values::from(Wide::Df32));
    /// ```
    pub fn scalar(&self, values: Values) -> Values {
        if self.wide { values.wide().into() } else { values }
    }

    /// The scalar the values' derivatives by its step are kept in on a
    /// route of `values`: the parameter's own.
    fn derivative_scalar(&self, values: Values) -> Values {
        if self.kind == ReferenceKind::MixedEuler { values } else { self.scalar(values) }
    }

    /// The kernels of its kind and scalar.
    fn kernels(&self) -> Option<&'static ReferenceSource> {
        self.kind.kernels(self.wide)
    }

    /// Its reference `v` as the model takes it back, of a kind that
    /// [`recentres`](Self::recentres).
    fn reference<'a>(&self, v: &'a [f64]) -> crate::model::Reference<'a> {
        use crate::model::Reference;
        match self.kind {
            ReferenceKind::Euler | ReferenceKind::MixedEuler => Reference::Matrix(v.try_into().unwrap()),
            ReferenceKind::Quaternion | ReferenceKind::UnitVec => Reference::Quaternion(v.try_into().unwrap()),
            ReferenceKind::Transform => Reference::Transform(v.try_into().unwrap()),
            ReferenceKind::Value(_) => Reference::Value(v),
            ReferenceKind::SimpleEuler | ReferenceKind::Held(_) => unreachable!("{:?} is never re-centred", self.kind),
        }
    }
}

/// The kinds of referenced parameters, each with kernels that compose its
/// reference with its step and move the reference.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReferenceKind {
    /// `EulerAngleParam`: a rotation matrix (row-major) and Euler angles.
    Euler,
    /// `MixedEulerAngleParam`: an [`Euler`](Self::Euler) whose reference is
    /// always wide and whose derivatives are of the root's scalar.
    MixedEuler,
    /// `QuaternionParam`: a unit quaternion (w, x, y, z) and a rotation
    /// vector.
    Quaternion,
    /// `TransformParam`: a unit quaternion and a translation, and a twist
    /// (rotation vector, then translation rate).
    Transform,
    /// `UnitVecParam`: a unit quaternion and a 2D tangent step.
    UnitVec,
    /// `SimpleEulerAngleParam`: its angles are the parameters themselves,
    /// never re-centred. A wide one keeps its angles as a
    /// [`Held`](Self::Held) does.
    SimpleEuler,
    /// `RecenteredParam` of this many components: a value, and the step added
    /// to it, which the constraint kernels sum where they read it.
    Value(usize),
    /// A wide `Param` of this many components, never re-centred: the value
    /// where it is fixed, which its entry in the root's scalar would round,
    /// and zero where it is optimized. The constraint kernels add the entry.
    Held(usize),
}

/// The kernels of a [`ReferenceKind`] over references of one scalar: their
/// source and entry points.
pub struct ReferenceSource {
    /// Compiled after [`ASSEMBLY`](arael_gpu::ASSEMBLY), whose functions
    /// they call.
    pub source: &'static str,
    pub values: &'static str,
    pub derivatives: &'static str,
    /// `None` for a kind that is not re-centred.
    pub advance: Option<&'static str>,
}

/// The kernels `k_<name>_values`, `_derivatives` and with `advance`
/// `_advance` over references of `T` (the C++ type `V` or `W`), the
/// derivatives in `D` (`F` or `W`), calling the functions of `kind`.
macro_rules! reference_source {
    ($name:literal, $kind:literal, $t:literal, $d:literal $(, $advance:ident)?) => {{
        &ReferenceSource {
            source: concat!(
                "KERNEL_THREADS(256) void k_", $name, "_values(GLOBAL const ", $t, "* RESTRICT refr, GLOBAL const F* RESTRICT ev, ",
                "GLOBAL const u32* RESTRICT at, GLOBAL W* RESTRICT wide, GLOBAL F* RESTRICT val, u32 n) {\n    ",
                $kind, "_values(refr, ev, at, wide, val, n, global_x());\n}\n",
                "KERNEL_THREADS(256) void k_", $name, "_derivatives(GLOBAL const ", $t, "* RESTRICT refr, GLOBAL const F* RESTRICT ev, ",
                "GLOBAL const u32* RESTRICT at, GLOBAL W* RESTRICT wide, GLOBAL F* RESTRICT val, GLOBAL ", $d, "* RESTRICT der, u32 n) {\n    ",
                $kind, "_derivs(refr, ev, at, wide, val, der, n, global_x());\n}\n",
                $(reference_source!(@$advance $name, $kind, $t))?
            ),
            values: concat!("k_", $name, "_values"),
            derivatives: concat!("k_", $name, "_derivatives"),
            advance: [$(reference_source!(@name $advance $name),)? None][0],
        }
    }};
    (@advance $name:literal, $kind:literal, $t:literal) => {
        concat!(
            "KERNEL_THREADS(256) void k_", $name, "_advance(GLOBAL ", $t, "* RESTRICT refr, GLOBAL const F* RESTRICT ev, ",
            "GLOBAL const u32* RESTRICT at, u32 n) {\n    ", $kind, "_advance(refr, ev, at, n, global_x());\n}\n",
        )
    };
    (@name advance $name:literal) => { Some(concat!("k_", $name, "_advance")) };
}

impl ReferenceKind {
    /// The parameters of one step.
    pub fn step_len(self) -> usize {
        match self {
            ReferenceKind::Euler | ReferenceKind::MixedEuler | ReferenceKind::Quaternion | ReferenceKind::SimpleEuler => 3,
            ReferenceKind::Transform => 6,
            ReferenceKind::UnitVec => 2,
            ReferenceKind::Value(n) | ReferenceKind::Held(n) => n,
        }
    }

    /// The values a constraint reads of one entity that are computed ahead
    /// of it: a rotation matrix (9), a rotation matrix and a translation
    /// (12), a direction (3).
    pub fn values(self) -> usize {
        match self {
            ReferenceKind::Euler | ReferenceKind::MixedEuler | ReferenceKind::Quaternion | ReferenceKind::SimpleEuler => 9,
            ReferenceKind::Transform => 12,
            ReferenceKind::UnitVec => 3,
            ReferenceKind::Value(_) | ReferenceKind::Held(_) => 0,
        }
    }

    /// The derivatives of the values by the step a linearization reads.
    pub fn derivatives(self) -> usize {
        match self {
            ReferenceKind::Euler | ReferenceKind::MixedEuler | ReferenceKind::Quaternion | ReferenceKind::SimpleEuler => 27,
            ReferenceKind::Transform => 45,
            ReferenceKind::UnitVec => 6,
            ReferenceKind::Value(_) | ReferenceKind::Held(_) => 0,
        }
    }

    /// Its kernels over references of the root's scalar, or `wide` of the
    /// wide one; `None` for a [`Value`](Self::Value) and a
    /// [`Held`](Self::Held), which have nothing to compute ahead.
    pub fn kernels(self, wide: bool) -> Option<&'static ReferenceSource> {
        Some(match (self, wide) {
            (ReferenceKind::Euler, false) => reference_source!("euler", "euler", "V", "F", advance),
            (ReferenceKind::Euler, true) => reference_source!("wide_euler", "euler", "W", "W", advance),
            (ReferenceKind::MixedEuler, _) => reference_source!("mixed_euler", "euler", "W", "F", advance),
            (ReferenceKind::Quaternion, false) => reference_source!("quat", "quat", "V", "F", advance),
            (ReferenceKind::Quaternion, true) => reference_source!("wide_quat", "quat", "W", "W", advance),
            (ReferenceKind::Transform, false) => reference_source!("transform", "transform", "V", "F", advance),
            (ReferenceKind::Transform, true) => reference_source!("wide_transform", "transform", "W", "W", advance),
            (ReferenceKind::UnitVec, false) => reference_source!("unitvec", "unitvec", "V", "F", advance),
            (ReferenceKind::UnitVec, true) => reference_source!("wide_unitvec", "unitvec", "W", "W", advance),
            (ReferenceKind::SimpleEuler, false) => reference_source!("simple_euler", "simple_euler", "V", "F"),
            (ReferenceKind::SimpleEuler, true) => reference_source!("wide_simple_euler", "kept_euler", "W", "W"),
            (ReferenceKind::Value(_) | ReferenceKind::Held(_), _) => return None,
        })
    }
}

/// One constraint of a [`DeviceShape`]: its entities (its sides), each of
/// which it writes into its own tile and gradient, and the cross tiles
/// between pairs of them.
///
/// ```ignore
/// // three lines, a cross tile per pair: an instance is the words
/// // [s0, s1, s2, x01, x02, x12]
/// DeviceConstraint { data: 0, wide_data: 0, rows: 3, sides: vec![0, 0, 0], pairs: vec![(0, 1, 0), (0, 2, 1), (1, 2, 2)] }
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceConstraint {
    /// Its instance data columns in the root's scalar.
    pub data: usize,
    /// Its instance data columns in the wide scalar.
    pub wide_data: usize,
    /// Its residual rows.
    pub rows: usize,
    /// Per side, its entity array, in the order of an instance's slots and
    /// of a row's partials.
    pub sides: Vec<usize>,
    /// Per cross tile of an instance: its two sides and its cross array.
    pub pairs: Vec<(usize, usize, usize)>,
}

impl DeviceConstraint {
    /// The words of one instance: its sides' slots, then its pairs' cross
    /// slots.
    pub fn words(&self) -> usize {
        self.sides.len() + self.pairs.len()
    }
}

/// What a root's structure walk reads from the model, once per structure:
/// per entity table the parameters' global indices slot by slot (`FIXED`
/// for a fixed one), per constraint the instances its guard keeps (their
/// words, [`DeviceConstraint::words`] each: each side's slot, then each
/// pair's cross slot) and, in walk order, which instances it keeps.
#[derive(Clone, Debug, Default)]
pub struct DeviceStructure {
    pub idx: Vec<Vec<u32>>,
    pub rows: Vec<Vec<u32>>,
    pub keep: Vec<Vec<bool>>,
    /// How the walks were cut, for the values walk to follow.
    parts: WalkParts,
}

/// One walk of a root's structure and values: a loop over the slots of one
/// container, everything below a slot in full.
#[derive(Clone, Copy, Debug)]
pub struct DeviceWalk {
    /// The container's slots.
    pub units: u32,
    pub over: WalkOver,
}

/// What a [`DeviceWalk`] goes over.
#[derive(Clone, Copy, Debug)]
pub enum WalkOver {
    /// The entities of an entity table.
    Entities(usize),
    /// The instances of these constraints, one of each a step.
    Instances(&'static [usize]),
}

/// The parts a structure's walks were cut into, and the threads they run
/// on.
#[derive(Clone, Debug, Default)]
struct WalkParts {
    parts: Vec<WalkPart>,
    threads: usize,
}

/// A part of a walk: a range of its container's slots, and what of the
/// structure is its own.
#[derive(Clone, Debug)]
struct WalkPart {
    walk: usize,
    /// First and end. The walk's last part ends at `u32::MAX`, so what a
    /// model gained since the structure walk is met, not passed over.
    units: (u32, u32),
    over: WalkOver,
    /// The entity slots, or per constraint of the walk its instances.
    seen: Vec<core::ops::Range<usize>>,
    /// The entity slots again, or per constraint its kept instances' rows.
    kept: Vec<core::ops::Range<usize>>,
}

/// The parts a thread takes on average: enough that a part of heavy units
/// does not keep the others waiting.
const PARTS_PER_THREAD: usize = 4;

/// The least entities and instances a thread of the walks, and instances a
/// thread of the cells.
pub(crate) const WALK_MIN: usize = 4096;

/// A stretch of a column of the structure that one part of a walk fills.
#[derive(Default)]
struct Fill<'a, V> {
    to: &'a mut [core::mem::MaybeUninit<V>],
    n: usize,
}

impl<V: Copy> Fill<'_, V> {
    #[inline(always)]
    fn push<const N: usize>(&mut self, v: [V; N]) {
        let end = self.n + N;
        for (to, x) in self.to[self.n..end].iter_mut().zip(v) {
            to.write(x);
        }
        self.n = end;
    }
}

/// The columns reserved for one constraint in a part of an instance walk.
struct InstanceFill<'a> {
    flags: Fill<'a, bool>,
    rows: Fill<'a, u32>,
    width: usize,
    kept: usize,
}

/// Where one part of the structure walk writes
/// ([`DeviceRoot::device_structure`]).
pub struct StructurePart<'a> {
    /// The entities' indices.
    idx: Fill<'a, u32>,
    entity_width: Option<usize>,
    /// The slot of the part's first entity, and its entities so far.
    first: usize,
    entities: usize,
    /// Per constraint its keep flags and its kept instances' words, empty
    /// for one the walk does not go over.
    instances: Vec<Option<InstanceFill<'a>>>,
}

impl StructurePart<'_> {
    /// The next entity of the walk's table, at `slot`, its parameters'
    /// global indices `idx`. False when `slot` does not follow the entity
    /// before.
    #[inline]
    #[must_use]
    pub fn entity<const N: usize>(&mut self, slot: u32, idx: [u32; N]) -> bool {
        assert_eq!(self.entity_width, Some(N), "wrong number of indices per entity");
        if self.entities == 0 {
            self.first = slot as usize;
        }
        self.idx.push(idx);
        self.entities += 1;
        slot as usize + 1 == self.first + self.entities
    }

    /// Whether constraint `c` keeps its next instance: `keep`, noted.
    #[inline(always)]
    pub fn keep(&mut self, c: usize, keep: bool) -> bool {
        let part = self.instances[c].as_mut().expect("a constraint of the walk");
        part.flags.push([keep]);
        part.kept += keep as usize;
        keep
    }

    /// The words of the instance constraint `c` just kept.
    #[inline(always)]
    pub fn row<const N: usize>(&mut self, c: usize, words: [u32; N]) {
        let part = self.instances[c].as_mut().expect("a constraint of the walk");
        assert_eq!(part.width, N, "constraint {c}: wrong number of words per row");
        part.rows.push(words);
    }
}

/// `f` over `items` with `root`, on `threads` threads, each taking the next
/// item not taken yet.
fn over_root<T, M: Send>(root: &dyn DeviceRoot<T>, threads: usize, items: &mut [M], f: impl Fn(&dyn DeviceRoot<T>, &mut M) + Sync) {
    let threads = threads.min(items.len());
    if threads <= 1 {
        items.iter_mut().for_each(|m| f(root, m));
        return;
    }
    let queue = std::sync::Mutex::new(items.iter_mut());
    root.device_run(threads, &|root| {
        loop {
            // a panic in `f` leaves the queue whole: it holds no lock there
            let next = queue.lock().unwrap_or_else(|e| e.into_inner()).next();
            let Some(m) = next else { break };
            f(root, m);
        }
    });
}

/// The walks of `root` cut into parts for at most `threads` threads, each
/// of at least `min` entities and instances: the parts (their walk and
/// units), in walk order, and the threads. One part a walk for one thread.
fn cut_walks<T>(root: &dyn DeviceRoot<T>, walks: &[DeviceWalk], (threads, min): (usize, usize)) -> (Vec<(usize, (u32, u32))>, usize) {
    const SAMPLES: u32 = 64;
    // what the units of a walk hold, from a sample of them
    let load = |(walk, w): (usize, &DeviceWalk)| -> u64 {
        if w.units <= SAMPLES {
            return root.device_under(walk, (0, w.units));
        }
        let at = |k: u32| (k as u64 * w.units as u64 / SAMPLES as u64) as u32;
        let sample: u64 = (0..SAMPLES).map(|k| root.device_under(walk, (at(k), at(k) + 1))).sum();
        sample * w.units as u64 / SAMPLES as u64
    };
    let threads = if root.device_threaded() { threads } else { 1 };
    let loads: Vec<u64> = if threads > 1 { walks.iter().enumerate().map(load).collect() } else { vec![0; walks.len()] };
    let total: u64 = loads.iter().sum();
    let threads = threads.min((total / min.max(1) as u64) as usize).max(1);
    let mut parts = Vec::new();
    for (walk, (w, &load)) in walks.iter().zip(&loads).enumerate() {
        let n = if threads == 1 { 1 } else { (load * (threads * PARTS_PER_THREAD) as u64).div_ceil(total).clamp(1, w.units.max(1) as u64) as usize };
        let at = |p: usize| crate::store::cut(w.units as usize, n, p) as u32;
        parts.extend((0..n).map(|p| (walk, (at(p), if p + 1 == n { u32::MAX } else { at(p + 1) }))));
    }
    (parts, threads)
}

/// The structure of `root` ([`DeviceRoot::device_structure`]), walked on up
/// to `threads` threads of the worker pool by parts of at least `min`
/// entities and instances a thread. The model's working copies must be
/// current: the walk reads the guards.
///
/// Every part writes at its place: the entities and instances under each
/// part are counted first. The count is of the most a part may hold (an
/// arena's free slots, the instances a guard drops), so the columns are
/// closed up after, where it was more.
pub(crate) fn structure_of<T>(root: &dyn DeviceRoot<T>, par: (usize, usize)) -> DeviceStructure {
    walk_structure(root, &root.device_shape(), &root.device_walks(), par)
}

fn walk_structure<T>(root: &dyn DeviceRoot<T>, shape: &DeviceShape, walks: &[DeviceWalk], par: (usize, usize)) -> DeviceStructure {
    let (cuts, threads) = cut_walks(root, walks, par);
    let mut under: Vec<((usize, (u32, u32)), usize)> = cuts.into_iter().map(|cut| (cut, 0)).collect();
    over_root(root, threads, &mut under, |root, ((walk, units), n)| {
        *n = usize::try_from(root.device_under(*walk, *units)).expect("device walk count fits usize");
    });

    let mut idx: Vec<Vec<u32>> = shape.entities.iter().map(|_| Vec::new()).collect();
    let mut rows: Vec<Vec<u32>> = shape.constraints.iter().map(|_| Vec::new()).collect();
    let mut keep: Vec<Vec<bool>> = shape.constraints.iter().map(|_| Vec::new()).collect();
    // the most each column takes
    let (mut entities, mut instances) = (vec![0usize; idx.len()], vec![0usize; rows.len()]);
    for &((walk, _), n) in &under {
        match walks[walk].over {
            WalkOver::Entities(e) => entities[e] = entities[e].checked_add(n).expect("entity count overflow"),
            WalkOver::Instances(cs) => {
                for &c in cs {
                    instances[c] = instances[c].checked_add(n).expect("instance count overflow");
                }
            }
        }
    }
    for (e, v) in idx.iter_mut().enumerate() {
        v.reserve_exact(entities[e].checked_mul(shape.entities[e]).expect("entity index count overflow"));
    }
    for (c, k) in shape.constraints.iter().enumerate() {
        rows[c].reserve_exact(instances[c].checked_mul(k.words()).expect("instance word count overflow"));
        keep[c].reserve_exact(instances[c]);
    }
    // the parts' stretches of the columns, in walk order
    let mut out: Vec<StructurePart<'_>> = Vec::with_capacity(under.len());
    {
        let mut idx: Vec<_> = idx.iter_mut().map(|v| v.spare_capacity_mut()).collect();
        let mut rows: Vec<_> = rows.iter_mut().map(|v| v.spare_capacity_mut()).collect();
        let mut keep: Vec<_> = keep.iter_mut().map(|v| v.spare_capacity_mut()).collect();
        for &((walk, _), n) in &under {
            let mut part = StructurePart { idx: Fill::default(), entity_width: None, first: 0, entities: 0, instances: Vec::new() };
            match walks[walk].over {
                WalkOver::Entities(e) => {
                    part.entity_width = Some(shape.entities[e]);
                    part.idx = take_fill(&mut idx[e], n * shape.entities[e]);
                }
                WalkOver::Instances(cs) => {
                    part.instances.resize_with(shape.constraints.len(), || None);
                    for &c in cs {
                        // Replacing a fill would leave its first reservation unwritten.
                        assert!(part.instances[c].is_none(), "constraint {c} occurs twice in one device walk");
                        let width = shape.constraints[c].words();
                        part.instances[c] = Some(InstanceFill {
                            flags: take_fill(&mut keep[c], n),
                            rows: take_fill(&mut rows[c], n * width),
                            width,
                            kept: 0,
                        });
                    }
                }
            }
            out.push(part);
        }
    }
    let mut work: Vec<_> = under.iter().map(|&(cut, _)| cut).zip(out).collect();
    over_root(root, threads, &mut work, |root, ((walk, units), part)| root.device_structure(*walk, *units, part));

    // what each part wrote, and where it lies once the columns are closed up
    let mut parts = Vec::with_capacity(work.len());
    let (mut entities, mut seen, mut kept) = (vec![0usize; shape.entities.len()], vec![0usize; shape.constraints.len()], vec![0usize; shape.constraints.len()]);
    let next = |at: &mut usize, n: usize| {
        *at += n;
        *at - n..*at
    };
    for ((walk, units), part) in &work {
        let over = walks[*walk].over;
        let (s, k) = match over {
            WalkOver::Entities(e) => {
                assert_eq!(part.idx.n, part.entities * shape.entities[e], "entity table {e}: incomplete indices");
                let slots = next(&mut entities[e], part.entities);
                assert!(
                    part.entities == 0 || part.first == slots.start,
                    "{}, entity table {e}: the device numbers the entities in container order, as the block markers are",
                    root.device_name()
                );
                (vec![slots.clone()], vec![slots])
            }
            WalkOver::Instances(cs) => cs
                .iter()
                .map(|&c| {
                    let fill = part.instances[c].as_ref().expect("a constraint of the walk");
                    assert_eq!(fill.rows.n, fill.kept * fill.width, "constraint {c}: expected one row per kept instance");
                    (next(&mut seen[c], fill.flags.n), next(&mut kept[c], fill.kept))
                })
                .unzip(),
        };
        parts.push(WalkPart { walk: *walk, units: *units, over, seen: s, kept: k });
    }
    drop(work);
    let mut placed = (vec![0usize; idx.len()], vec![0usize; rows.len()]);
    let times = |r: &core::ops::Range<usize>, w: usize| r.start * w..r.end * w;
    for (&((walk, _), n), part) in under.iter().zip(&parts) {
        match walks[walk].over {
            WalkOver::Entities(e) => {
                let (at, w) = (next(&mut placed.0[e], n), shape.entities[e]);
                // SAFETY: the initialized prefix counted by Fill matches
                // the part's slot count times the table width, checked above.
                unsafe { close_up(&mut idx[e], times(&at, w), times(&part.seen[0], w)) };
            }
            WalkOver::Instances(cs) => {
                for ((&c, s), k) in cs.iter().zip(&part.seen).zip(&part.kept) {
                    let (at, w) = (next(&mut placed.1[c], n), shape.constraints[c].words());
                    // SAFETY: as above, its flags and its rows.
                    unsafe {
                        close_up(&mut keep[c], at.clone(), s.clone());
                        close_up(&mut rows[c], times(&at, w), times(k, w));
                    }
                }
            }
        }
    }
    DeviceStructure { idx, rows, keep, parts: WalkParts { parts, threads } }
}

/// The first `n` places of `free`, to fill; `free` keeps the rest.
fn take_fill<'a, V>(free: &mut &'a mut [core::mem::MaybeUninit<V>], n: usize) -> Fill<'a, V> {
    let (to, rest) = core::mem::take(free).split_at_mut(n);
    *free = rest;
    Fill { to, n: 0 }
}

/// Appends to `v` what a part wrote of its places `at` in `v`'s spare
/// capacity: the elements `to`, which follow the part before.
///
/// # Safety
///
/// The first `to.len()` of the places `at` are written.
unsafe fn close_up<V: Copy>(v: &mut Vec<V>, at: core::ops::Range<usize>, to: core::ops::Range<usize>) {
    assert!(to.start == v.len() && to.start <= at.start && to.len() <= at.len() && at.end <= v.capacity(), "a part's places");
    let p = v.as_mut_ptr();
    // SAFETY: both ranges lie within the capacity (checked above); the
    // elements up to `to.end` are written, by the parts before and this one.
    unsafe {
        if at.start != to.start {
            core::ptr::copy(p.add(at.start), p.add(to.start), to.len());
        }
        v.set_len(to.end);
    }
}

/// H's cells of the structure `st` of `root`, as the root's block stores
/// list them, one scalar coordinate per block, the upper one: per entity
/// table, per slot with a live parameter, its first live index twice;
/// per constraint, per kept instance and pair of sides, the two sides'
/// first live indices, the lower one first. A pair with a side fixed
/// throughout lists its live side's diagonal again (or the first entity's,
/// with neither live), a cell already in the list, so that every pair of
/// every instance takes one place and the list is written on up to
/// `threads` threads of the worker pool, by ranges of at least `min`
/// instances. Two sides with no more combinations of slots than the
/// constraint has instances (the points and the few camera models of a
/// bundle adjustment) list each combination that occurs once instead. The
/// blocks of an instance a guard drops, and a cross block no constraint
/// writes, are not among the cells: the device writes none of them.
pub(crate) fn cells_of(shape: &DeviceShape, st: &DeviceStructure, out: &mut Vec<(u32, u32)>, (threads, min): (usize, usize)) {
    use crate::store::tile_extent;
    // per entity table, per slot: its first live index, u32::MAX without one
    let first: Vec<Vec<u32>> = shape
        .entities
        .iter()
        .zip(&st.idx)
        .map(|(&n, idx)| if n == 0 { Vec::new() } else { idx.chunks_exact(n).map(|ix| tile_extent(ix).0).collect() })
        .collect();
    let base = out.len();
    for f in &first {
        out.extend(f.iter().filter(|&&s| s != u32::MAX).map(|&s| (s, s)));
    }
    let Some(&fill) = out.get(base) else {
        // no live entity, no cell
        return;
    };
    // per constraint and pair of sides with few combinations of slots, a
    // flag for each, set where an instance has it
    let few: Vec<Vec<Option<Vec<AtomicBool>>>> = shape
        .constraints
        .iter()
        .zip(&st.rows)
        .map(|(k, rows)| {
            let n = if k.pairs.is_empty() { 0 } else { rows.len() / k.words() };
            let combinations = |i: usize, j: usize| first[k.sides[i]].len().saturating_mul(first[k.sides[j]].len());
            k.pairs
                .iter()
                .map(|&(i, j, _)| {
                    let slots = combinations(i, j);
                    (slots > 0 && slots <= n).then(|| unset_flags(slots))
                })
                .collect()
        })
        .collect();
    let listed = |c: usize| few[c].iter().filter(|f| f.is_none()).count();
    // ranges of instances of one constraint: (constraint, rows)
    let mut runs: Vec<(usize, core::ops::Range<usize>)> = Vec::new();
    let mut total = 0usize;
    for (c, k) in shape.constraints.iter().enumerate() {
        if k.pairs.is_empty() {
            continue;
        }
        let n = st.rows[c].len() / k.words();
        let parts = threads.min(n / min.max(1)).max(1);
        let step = n.div_ceil(parts).max(1);
        for r in 0..parts {
            let rows = r * step..((r + 1) * step).min(n);
            if !rows.is_empty() {
                total += rows.len() * listed(c);
                runs.push((c, rows));
            }
        }
    }
    // the cells' pages are first touched by the threads that fill them
    type Cells<'a> = &'a mut [core::mem::MaybeUninit<(u32, u32)>];
    let at = out.len();
    // the flags' cells at most: places not written take no memory
    out.reserve(total + few.iter().flatten().flatten().map(|f| f.len()).sum::<usize>());
    let mut tasks: Vec<((usize, core::ops::Range<usize>), Cells<'_>)> = Vec::with_capacity(runs.len());
    let mut rest = &mut out.spare_capacity_mut()[..total];
    for run in runs {
        let (head, tail) = core::mem::take(&mut rest).split_at_mut(run.1.len() * listed(run.0));
        tasks.push((run, head));
        rest = tail;
    }
    // two sides' cell, from their first live indices
    let cell_of = |a: u32, b: u32| match (a != u32::MAX, b != u32::MAX) {
        (true, true) => (a.min(b), a.max(b)),
        (true, false) => (a, a),
        (false, true) => (b, b),
        (false, false) => fill,
    };
    // the range's cells pair by pair, so the instances that share a cross
    // block (a parent's, say) list it in a run, which the pattern's run
    // compression shrinks to one key
    let write = |_: usize, ((c, rows), cells): &mut ((usize, core::ops::Range<usize>), Cells<'_>)| {
        let k = &shape.constraints[*c];
        let w = k.words();
        let recs = &st.rows[*c][rows.start * w..rows.end * w];
        let mut lists = cells.chunks_mut(rows.len());
        for (&(i, j, _), few) in k.pairs.iter().zip(&few[*c]) {
            let (fa, fb) = (&first[k.sides[i]], &first[k.sides[j]]);
            if let Some(flags) = few {
                for rec in recs.chunks_exact(w) {
                    let f = &flags[rec[i] as usize * fb.len() + rec[j] as usize];
                    // read first: threads share the flags' cache lines
                    if !f.load(Relaxed) {
                        f.store(true, Relaxed);
                    }
                }
                continue;
            }
            let list = lists.next().expect("a place for every listed pair");
            for (cell, rec) in list.iter_mut().zip(recs.chunks_exact(w)) {
                cell.write(cell_of(fa[rec[i] as usize], fb[rec[j] as usize]));
            }
        }
    };
    if tasks.len() <= 1 || threads <= 1 {
        tasks.iter_mut().for_each(|t| write(0, t));
    } else {
        arael_faer::pool::run_over(&mut tasks, write);
    }
    // SAFETY: the runs take `total` places back to back, and each writes a
    // cell for every listed pair of every instance of its own.
    unsafe { out.set_len(at + total) };
    for (k, few) in shape.constraints.iter().zip(&few) {
        for (&(i, j, _), flags) in k.pairs.iter().zip(few) {
            let Some(flags) = flags else { continue };
            // the first side's slots in ranges of at least `min` flags
            let (fa, fb) = (&first[k.sides[i]], &first[k.sides[j]]);
            let parts = threads.min(flags.len() / min.max(1)).max(1);
            let step = fa.len().div_ceil(parts);
            let slots = |p: usize| (p * step).min(fa.len())..((p + 1) * step).min(fa.len());
            let mut cuts = vec![0usize; parts + 1];
            arael_faer::pool::run_over(&mut cuts[1..], |p, n| {
                let a = slots(p);
                *n = flags[a.start * fb.len()..a.end * fb.len()].iter().filter(|f| f.load(Relaxed)).count();
            });
            for p in 0..parts {
                cuts[p + 1] += cuts[p];
            }
            let (at, n) = (out.len(), cuts[parts]);
            let mut lists = arael_faer::cut_slices(&mut out.spare_capacity_mut()[..n], &cuts);
            arael_faer::pool::run_over(&mut lists, |p, list| {
                let mut list = list.iter_mut();
                for a in slots(p) {
                    for (&b, f) in fb.iter().zip(&flags[a * fb.len()..]) {
                        if f.load(Relaxed) {
                            list.next().expect("a place for every flag set").write(cell_of(fa[a], b));
                        }
                    }
                }
                assert!(list.next().is_none(), "a flag for every place");
            });
            // SAFETY: every range wrote as many cells as it has places.
            unsafe { out.set_len(at + n) };
        }
    }
}

/// `n` flags, none set, their pages first touched by who sets them.
fn unset_flags(n: usize) -> Vec<AtomicBool> {
    let mut flags = std::mem::ManuallyDrop::new(vec![false; n]);
    // SAFETY: an AtomicBool has the size, alignment and values of a bool.
    unsafe { Vec::from_raw_parts(flags.as_mut_ptr().cast(), n, flags.capacity()) }
}

/// Word `q` of every instance of `rows`, `w` words each.
fn word(rows: &[u32], w: usize, q: usize) -> impl Iterator<Item = u32> + Clone + '_ {
    rows.iter().skip(q).step_by(w).copied()
}

/// A data leaf of a model as `f64`, for the values walk to write into a
/// column or record of the root's scalar: a float (`f32`, `f64`, `df32`),
/// or an integer or `bool` field that picks a select's arm (exact as long
/// as it is below 2^24 in `f32`, 2^53 in `f64`; a larger one stays outside
/// any arm).
pub trait DeviceLeaf {
    /// The significand bits the type carries: 24 for `f32`, 48 for `df32`,
    /// 53 for `f64`; an integer or `bool` counts as 53, exact as data.
    const BITS: u32;
    /// The value as the device's data stores it.
    fn device_leaf(self) -> f64;
}

macro_rules! device_leaf_as {
    ($bits:literal: $($t:ty),*) => { $(
        impl DeviceLeaf for $t {
            const BITS: u32 = $bits;
            #[inline]
            fn device_leaf(self) -> f64 { self as f64 }
        }
    )* };
}
device_leaf_as!(24: f32);
device_leaf_as!(53: f64, i8, i16, i32, i64, isize, u8, u16, u32, u64, usize);

impl DeviceLeaf for bool {
    const BITS: u32 = 53;
    #[inline]
    fn device_leaf(self) -> f64 {
        u8::from(self) as f64
    }
}

impl DeviceLeaf for crate::df32 {
    const BITS: u32 = 48;
    #[inline]
    fn device_leaf(self) -> f64 {
        leaf_f64(self)
    }
}

/// A model's leaf value (`f32`, `f64` or `df32`) as `f64`, for the walks
/// the device head generates: a mixed parameter keeps its step and its
/// reference rotation in the root's wide scalar.
pub fn leaf_f64<V: num::ToPrimitive>(v: V) -> f64 {
    v.to_f64().expect("a model's scalars convert to f64")
}

/// The values columns of a [`DeviceShape`] in the image's staging buffer,
/// each at its offset.
struct ValueColumns {
    /// Per entity table: the fixed values' offset, the parameters, the slots.
    fixed: Vec<(usize, usize, usize)>,
    /// Per entity table: the data records' offset and record bytes.
    data: Vec<(usize, usize)>,
    /// Per referenced field: offset, values per slot, owning entity table
    /// and scalar ([`DeviceReference::scalar`]).
    refr: Vec<(usize, usize, usize, Values)>,
    /// The root's record: offset and bytes.
    root: (usize, usize),
    /// Per constraint: its instance columns' offsets, in the root's scalar
    /// and in the wide one, and its rows.
    inst: Vec<(Vec<usize>, Vec<usize>, usize)>,
    /// The wide scalar.
    wide: Wide,
}

/// Where the device has the entities and the instances that the model's
/// walks number in order: as they come where a table or a constraint has
/// no places, else in an order of the device's own ([`batched`]).
#[derive(Default)]
struct Places {
    /// Per entity table, per slot of the walk its slot on the device, each
    /// of the table's once.
    slots: Vec<Vec<u32>>,
    /// Per constraint, per row of the walk its row on the device, each of
    /// the constraint's once.
    rows: Vec<Vec<u32>>,
}

impl Places {
    /// The place of `k`, by `places` of a table or constraint.
    #[inline(always)]
    fn of(places: &[Vec<u32>], table: usize, k: usize) -> usize {
        places.get(table).and_then(|p| p.get(k)).map_or(k, |&p| p as usize)
    }
}

/// Where one part of the values walk writes, in the image's staging buffer
/// ([`DeviceRoot::device_values`]). A write takes a whole row, checked once
/// against its column's extent and against the part's own rows: no two
/// parts write the same bytes.
pub struct DeviceWriter<'a, T> {
    bytes: arael_faer::pool::SharedMut<u8>,
    len: usize,
    cols: &'a ValueColumns,
    places: &'a Places,
    /// Which instances the structure walk kept.
    keep: &'a [Vec<bool>],
    /// The part, none for the root's data.
    part: Option<&'a WalkPart>,
    /// The part's entity slots.
    slots: core::ops::Range<usize>,
    /// Per constraint the part's rows, empty for one it does not go over.
    rows: Vec<core::ops::Range<usize>>,
    /// The fewest significand bits of the leaves read ([`DeviceLeaf::BITS`]).
    bits: u32,
    _t: core::marker::PhantomData<(&'a mut [u8], fn(T))>,
}

impl<'a, T: crate::utils::Float> DeviceWriter<'a, T> {
    /// A writer of `part` (`None`: of the root's data) into the `len` bytes
    /// at `bytes`, laid out as `cols`, an entity's and an instance's row in
    /// its column at its place.
    ///
    /// # Safety
    ///
    /// The buffer is borrowed for `'a` with the disjoint columns in `cols`.
    /// Each part has at most one writer and owns its rows in those columns;
    /// `places` has no two rows of a column in one place.
    unsafe fn new(
        bytes: arael_faer::pool::SharedMut<u8>, len: usize, cols: &'a ValueColumns, places: &'a Places, keep: &'a [Vec<bool>], part: Option<&'a WalkPart>,
    ) -> Self {
        let (mut slots, mut rows) = (0..0, Vec::new());
        match part.map(|p| (p.over, p)) {
            Some((WalkOver::Entities(e), p)) => {
                slots = p.seen[0].clone();
                assert!(slots.end <= cols.fixed[e].2, "entity table {e}: slots {slots:?} exceed the table");
            }
            Some((WalkOver::Instances(cs), p)) => {
                rows.resize(cols.inst.len(), 0..0);
                for (&c, k) in cs.iter().zip(&p.kept) {
                    rows[c] = k.clone();
                }
            }
            None => {}
        }
        DeviceWriter { bytes, len, cols, places, keep, part, slots, rows, bits: 53, _t: core::marker::PhantomData }
    }

    /// The part's slots of entity table `e`.
    #[inline]
    pub fn slots(&self, e: usize) -> core::ops::Range<usize> {
        assert!(matches!(self.part, Some(WalkPart { over: WalkOver::Entities(o), .. }) if *o == e), "a part of entity table {e}");
        self.slots.clone()
    }

    /// The part's instances of constraint `c`: whether each is kept, and
    /// the first kept one's row.
    pub fn instances(&self, c: usize) -> (&'a [bool], usize) {
        let part = self.part.expect("a part of the instances");
        let WalkOver::Instances(cs) = part.over else { panic!("a part of constraint {c}'s instances") };
        let k = cs.iter().position(|&o| o == c).expect("a constraint of the walk");
        (&self.keep[c][part.seen[k].clone()], part.kept[k].start)
    }

    /// The leaf `l` as `f64`, its type's bits counted.
    #[inline]
    pub fn leaf<L: DeviceLeaf>(&mut self, l: L) -> f64 {
        self.bits = self.bits.min(L::BITS);
        l.device_leaf()
    }

    /// The leaf `l` as a value of the wide scalar is stored, its type's bits
    /// counted.
    #[inline]
    pub fn wide_leaf<L: DeviceLeaf>(&mut self, l: L) -> u64 {
        let v = self.leaf(l);
        self.wide_bits(v)
    }

    /// `v` as a value of the wide scalar is stored.
    #[inline]
    pub fn wide_bits(&self, v: f64) -> u64 {
        self.cols.wide.bits(v)
    }

    /// The values `v` from byte `at` on, back to back.
    #[inline]
    fn run<V: arael_gpu::bytemuck::NoUninit>(&mut self, at: usize, v: &[V]) {
        let n = core::mem::size_of_val(v);
        assert!(at <= self.len && n <= self.len - at, "a write past the staging buffer's {} bytes", self.len);
        // SAFETY: within the buffer (checked above), in the part's own rows
        // (checked by the callers), which no other writer touches.
        // NoUninit guarantees that all bytes of the source are initialized.
        unsafe { core::ptr::copy_nonoverlapping(v.as_ptr() as *const u8, self.bytes.ptr().add(at), n) }
    }

    /// The parameters of the entity at `slot` of entity table `e`: their
    /// values where they are fixed (a live one is read from the parameters).
    #[inline]
    pub fn fixed<const N: usize>(&mut self, e: usize, slot: usize, v: [T; N])
    where
        T: arael_gpu::bytemuck::NoUninit,
    {
        let (at, n, _) = self.cols.fixed[e];
        assert!(self.slots(e).contains(&slot) && n == N, "entity table {e}: {N} parameters at slot {slot}, expected {n} in {:?}", self.slots);
        self.run(at + Places::of(&self.places.slots, e, slot) * N * core::mem::size_of::<T>(), &v);
    }

    /// The reference of referenced field `r` of the entity at `slot`, in
    /// its scalar ([`DeviceReference::scalar`]).
    #[inline]
    pub fn reference<const K: usize>(&mut self, r: usize, slot: usize, v: [f64; K]) {
        let (at, len, e, scalar) = self.cols.refr[r];
        assert!(self.slots(e).contains(&slot) && len == K, "referenced field {r}: {K} values at slot {slot}, expected {len} in {:?}", self.slots);
        let slot = Places::of(&self.places.slots, e, slot);
        if scalar.is_f32() {
            self.run(at + slot * K * 4, &v.map(|x| x as f32));
        } else {
            let wide = scalar.wide();
            self.run(at + slot * K * 8, &v.map(|x| wide.bits(x)));
        }
    }

    /// The data record of the entity at `slot` of entity table `e`.
    #[inline]
    pub fn entity_data<R: arael_gpu::bytemuck::Pod>(&mut self, e: usize, slot: usize, rec: R) {
        let (at, bytes) = self.cols.data[e];
        assert!(
            self.slots(e).contains(&slot) && core::mem::size_of::<R>() == bytes,
            "entity table {e}: a record of {} bytes at slot {slot}, expected {bytes} in {:?}", core::mem::size_of::<R>(), self.slots
        );
        self.run(at + Places::of(&self.places.slots, e, slot) * bytes, core::slice::from_ref(&rec));
    }

    /// The root's data record.
    pub fn root_data<R: arael_gpu::bytemuck::Pod>(&mut self, rec: R) {
        let (at, bytes) = self.cols.root;
        assert!(self.part.is_none() && core::mem::size_of::<R>() == bytes, "the root's record");
        self.run(at, core::slice::from_ref(&rec));
    }

    /// The instance data of constraint `c` at `row`, one value per column:
    /// `v` in the root's scalar, `wide` in the wide one
    /// ([`wide_leaf`](Self::wide_leaf)).
    #[inline]
    pub fn instance<const N: usize, const M: usize>(&mut self, c: usize, row: usize, v: [T; N], wide: [u64; M])
    where
        T: arael_gpu::bytemuck::NoUninit,
    {
        let (cols, wides, rows) = &self.cols.inst[c];
        assert!(
            self.rows[c].contains(&row) && row < *rows && cols.len() == N && wides.len() == M,
            "constraint {c}: {N} and {M} columns at row {row}, {} and {} over {rows} rows, the part's {:?}", cols.len(), wides.len(), self.rows[c]
        );
        // SAFETY: each column holds `rows` values of its scalar within the
        // buffer (the layout's), and `row < rows` is the part's own, as is
        // its place, one of the `rows` too.
        let row = Places::of(&self.places.rows, c, row);
        unsafe {
            self.column(cols, row, &v);
            self.column(wides, row, &wide);
        }
    }

    /// The values `v` at `row` of the columns at `cols`.
    ///
    /// # Safety
    ///
    /// Each column holds more than `row` values of `V` within the buffer,
    /// and no other writer touches the row.
    #[inline(always)]
    unsafe fn column<V: arael_gpu::bytemuck::NoUninit>(&mut self, cols: &[usize], row: usize, v: &[V]) {
        let (base, size) = (self.bytes.ptr(), core::mem::size_of::<V>());
        for (&at, &x) in cols.iter().zip(v) {
            debug_assert!(at + (row + 1) * size <= self.len);
            // SAFETY: the caller's.
            unsafe { (base.add(at + row * size) as *mut V).write_unaligned(x) }
        }
    }
}

/// What `#[arael(root)]` generates for a root the device assembly covers.
pub trait DeviceRoot<T> {
    /// The root's layout.
    fn device_shape(&self) -> DeviceShape;
    /// Bring the model's working copies to `params`: what the structure
    /// and values walks read. Derivative caches are left as they are; the
    /// walks do not read them.
    fn device_update(&mut self, params: &[T]);
    /// The walks the structure and the values are read by, a loop over one
    /// container each: per entity table, then per group of constraints, one
    /// per place the entities or instances are held in.
    fn device_walks(&self) -> Vec<DeviceWalk>;
    /// The entities or instances under slots `units` (first and end) of
    /// `walk`, at most: an arena's free slots count too.
    fn device_under(&self, walk: usize, units: (u32, u32)) -> u64;
    /// The structure under slots `units` of `walk`: an entity table's
    /// indices in slot order (the slots the block markers hold, which the
    /// walk checks), or its constraints' guards and kept instances' slots.
    /// The model's working copies must be current (a guard may read them):
    /// see [`device_update`](Self::device_update).
    fn device_structure(&self, walk: usize, units: (u32, u32), s: &mut StructurePart<'_>);
    /// The values under slots `units` of `walk`, a part of the structure
    /// walk: its entities' fixed values, references and data, or its kept
    /// instances' data. Panics when the model has other entities or
    /// instances there than at the structure walk.
    fn device_values(&self, walk: usize, units: (u32, u32), w: &mut DeviceWriter<'_, T>);
    /// The root's own data.
    fn device_root_data(&self, w: &mut DeviceWriter<'_, T>);
    /// Whether several threads may read the root at once: not one that
    /// opted out of the threaded sweeps (`#[arael(root, seq)]`), whose walks
    /// run on the calling thread.
    fn device_threaded(&self) -> bool;
    /// `task` with the root, `threads` times, once on each thread of its
    /// sweeps ([`run_indexed`](crate::store::run_indexed)); in turn on the
    /// calling thread where it is not [threaded](Self::device_threaded).
    fn device_run(&self, threads: usize, task: &(dyn Fn(&dyn DeviceRoot<T>) + Sync));
    /// The constraint kernels in C++: per constraint `c`, `__dk<c>_gh` and `__dk<c>_cost`, compiled after
    /// `arael-gpu/kernels/assembly.cpp` with the layout table's slots
    /// (`ARAEL_COL_*`) defined in front.
    fn device_cpp(&self) -> &'static str;
    /// The root's type name: the name of its kernel dump.
    fn device_name(&self) -> &'static str;
    /// Set the references of the model's optimized referenced parameters
    /// from `refs`, keyed by the first live index of the step, and zero
    /// their steps: a device solve's re-centring handed back.
    fn device_restore<'r>(&mut self, refs: &mut dyn FnMut(u32) -> Option<crate::model::Reference<'r>>);
}

/// What [`device_check`] found: the host's and the device's cost, and the
/// largest differences of the gradient and of the Hessian's values, each
/// relative to the largest host entry.
#[derive(Clone, Copy, Debug)]
pub struct DeviceCheck {
    /// The cost the host's assembly computed.
    pub host_cost: f64,
    /// The cost the device's assembly computed.
    pub device_cost: f64,
    /// The largest difference of a gradient entry, relative to the largest
    /// host entry.
    pub grad_err: f64,
    /// The largest difference of a Hessian value, relative to the largest
    /// host value.
    pub hess_err: f64,
    /// The pattern's values.
    pub values: usize,
    /// The fewest significand bits of the model's leaves
    /// ([`DeviceAssembly::leaf_bits`]).
    pub leaf_bits: u32,
    /// The most instances of one constraint: the longest chain of adds in
    /// the host's cost sum ([`check_cost_tolerance`]).
    pub chain: usize,
    /// H's blocks: the cells the block stores list, which are the device
    /// structure's (checked). A block no kept constraint writes is not
    /// among them.
    pub blocks: usize,
    /// The split sums of the form with the most parts
    /// ([`DeviceAssembly::split_sums`]).
    pub split: SplitSums,
    /// The index columns the device's own form holds by a rule
    /// ([`DeviceAssembly::index_rules`]); one form holds none.
    pub rules: IndexRules,
    /// The batches the device also assembled H's couplings in, every form
    /// again, with as many blocks of H eliminated as have no tile between
    /// them; 0 where there is no such block.
    pub batches: usize,
}

/// Threads per block of every assembly kernel (`kernels/assembly.cpp`).
const THREADS: u32 = 256;

/// Lanes of a kernel's warp (`arael_gpu.h`'s `WARP`, on every device).
const WARP: usize = 32;

/// The environment variable naming the directory a device assembly writes
/// the translation unit it compiles to, as `<root>.<target>.<wide>.cu`
/// (`SPath.sm_89.f64.cu`): the architecture's and the layout's defines,
/// the kernel headers, the shared kernels and the root's.
///
/// ```sh
/// ARAEL_KERNEL_DUMP=target/kernels cargo test --features gpu-cuda --test device_assembly
/// ```
pub const KERNEL_DUMP_VAR: &str = "ARAEL_KERNEL_DUMP";

/// Writes `unit` to `<dir>/<root>.<target>.<wide>.cu`, creating `dir`.
fn dump_unit(dir: &std::path::Path, root: &str, target: &str, wide: Wide, unit: &str) -> Result<std::path::PathBuf, GpuError> {
    let err = |e: std::io::Error| GpuError::Dump(format!("{}: {e}", dir.display()));
    std::fs::create_dir_all(dir).map_err(err)?;
    let path = dir.join(format!("{root}.{target}.{}.cu", wide.name()));
    std::fs::write(&path, unit).map_err(err)?;
    Ok(path)
}

/// One column of the model block: its name in the kernels, the size of an
/// element in bytes, and its element count.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Column {
    name: String,
    elem: usize,
    len: usize,
}

/// Blocks of [`THREADS`] over `n` instances: the cost's parts.
fn parts(n: usize) -> usize {
    n.div_ceil(THREADS as usize).max(1)
}

/// Per constraint, its record's geometry as the kernels read it (column
/// `C<c>_RGEO`): the values of a row (the residual, then each side's
/// partials), then per side the offset of its partials in a row and their
/// count. A side holds its entity's partials up to its last parameter live
/// in some entity of the table ([`live_params`]), as the CPU route
/// assembles an entity up to its last live parameter: a 16-slot camera
/// whose slots 0 and 2 are live holds 3, a side whose parameters are all
/// fixed holds none.
fn record_geometry(shape: &DeviceShape, live: &[Vec<bool>]) -> Vec<Vec<u32>> {
    shape
        .constraints
        .iter()
        .map(|k| {
            let mut geo = vec![0u32];
            let mut at = 1u32;
            for &e in &k.sides {
                let width = live[e].iter().rposition(|&l| l).map_or(0, |p| p + 1) as u32;
                geo.extend([at, width]);
                at += width;
            }
            geo[0] = at;
            geo
        })
        .collect()
}

/// Per entity table, per parameter of its entities: whether it is live (not
/// [`FIXED`]) in some entity of the table. A table whose parameters are all
/// live by one of its entities (points, poses) is read no further.
fn live_params(shape: &DeviceShape, st: &DeviceStructure) -> Vec<Vec<bool>> {
    shape
        .entities
        .iter()
        .zip(&st.idx)
        .map(|(&n, idx)| {
            let mut live = vec![false; n];
            if n > 0 {
                for entity in idx.chunks_exact(n) {
                    for (l, &g) in live.iter_mut().zip(entity) {
                        *l |= g != FIXED;
                    }
                    if live.iter().all(|&l| l) {
                        break;
                    }
                }
            }
            live
        })
        .collect()
}

/// Per constraint, per side: the entries of its entities' tiles and
/// gradients that some slot writes, as the kernels number them (the tile's
/// upper triangle row by row, then the gradient): tile entry (i, j) when
/// parameters i and j are live in some entity of the side's table
/// (`live`, [`live_params`]), gradient entry i when i is. The entity
/// kernels take their threads (or warps) over these entries only.
///
/// ```text
/// entities of 3 parameters, the second fixed everywhere
/// -> tile (0,0) 0, (0,2) 2, (2,2) 5; gradient 0 6, 2 8: [0, 2, 5, 6, 8]
/// ```
fn side_entries(shape: &DeviceShape, live: &[Vec<bool>]) -> Vec<Vec<Vec<u32>>> {
    shape
        .constraints
        .iter()
        .map(|k| {
            k.sides
                .iter()
                .map(|&e| {
                    let (n, live) = (shape.entities[e], &live[e]);
                    let mut entries = Vec::new();
                    let mut at = 0u32;
                    for i in 0..n {
                        for j in i..n {
                            if live[i] && live[j] {
                                entries.push(at);
                            }
                            at += 1;
                        }
                    }
                    for (i, &l) in live.iter().enumerate() {
                        if l {
                            entries.push(at + i as u32);
                        }
                    }
                    entries
                })
                .collect()
        })
        .collect()
}

/// Per constraint, per pair of its sides: the entries of the pair's cross
/// tiles that some slot writes, `i | j << 16` for each parameter `i` of
/// side A's entity and `j` of side B's that is live (not [`FIXED`]) in some
/// entity of its table (`live`, [`live_params`]), `i` major. The cross
/// kernels take a thread per slot and listed entry, so a parameter fixed
/// in every entity (a camera model's unused slots) takes no thread; a slot
/// whose own parameter is fixed still skips its entry.
///
/// ```text
/// entities A of 2 parameters, the second fixed everywhere; B of 3, all live
/// -> [0 | 0 << 16, 0 | 1 << 16, 0 | 2 << 16]
/// ```
fn cross_entries(shape: &DeviceShape, live: &[Vec<bool>]) -> Vec<Vec<Vec<u32>>> {
    shape
        .constraints
        .iter()
        .map(|k| {
            k.pairs
                .iter()
                .map(|&(i, j, _)| {
                    let (a, b) = (k.sides[i], k.sides[j]);
                    let mut entries = Vec::new();
                    for (ia, _) in live[a].iter().enumerate().filter(|(_, l)| **l) {
                        for (jb, _) in live[b].iter().enumerate().filter(|(_, l)| **l) {
                            entries.push(ia as u32 | (jb as u32) << 16);
                        }
                    }
                    entries
                })
                .collect()
        })
        .collect()
}

/// The image's columns of an instance's words: `S<i>` per side, the first
/// words of its row. Its cross slots, a word per pair after them, stay on
/// the host: no kernel reads them, the instances are grouped by them
/// (`XOFF`, `XINST`).
fn word_names(k: &DeviceConstraint) -> impl Iterator<Item = String> {
    (0..k.sides.len()).map(|i| format!("S{i}"))
}

/// The image's columns of an entity's tile, after the table's name: its
/// base in H's values, its stride (with [`TILE_STORE`]) and the entity's
/// first live index ([`tiles`]).
const TILE_COLUMNS: [&str; 3] = ["TILE", "TILE_SW", "TILE_AT"];
/// Those of a cross tile: its base and its stride.
const CROSS_COLUMNS: [&str; 2] = ["TILE", "TILE_SW"];
/// The words of their records on the host, one a column.
const TILE_WORDS: usize = TILE_COLUMNS.len();
const CROSS_WORDS: usize = CROSS_COLUMNS.len();

/// A column's kind: its name without the table it is of, the numbers and
/// the batch (`XINST` of `C0_XINST2` and of `C0_XINST2.7`, `TILE_SW` of
/// `E1_TILE_SW`).
fn kind(name: &str) -> &str {
    let name = name.split_once('.').map_or(name, |(n, _)| n);
    name.split_once('_').map_or(name, |(_, k)| k).trim_end_matches(|x: char| x.is_ascii_digit())
}

/// The table a column is of: its letter and number (`E`, 1 of
/// `E1_TILE_SW`), none for the root's.
fn table_of(name: &str) -> Option<(u8, usize)> {
    let table = name.split('_').next()?;
    Some((*table.as_bytes().first()?, table.get(1..)?.parse().ok()?))
}

/// Whether the kernels read the column `name` as an index column, which the
/// block may hold by its rule ([`Form`]), and then whether they take
/// [`Form::Steps`].
fn index_column(name: &str) -> Option<bool> {
    match kind(name) {
        "S" => Some(true),
        "OFF" | "INST" | "XOFF" | "XINST" => Some(false),
        k if TILE_COLUMNS.contains(&k) => Some(false),
        _ => None,
    }
}

/// The root's columns in layout table order and the first indices of
/// the values, computed columns and per-constraint scratch pairs.
fn columns(
    shape: &DeviceShape,
    slots: &[usize],
    cross_slots: &[usize],
    counts: &[usize],
    geometry: &[Vec<u32>],
    ts: usize,
    route: Values,
) -> (Vec<Column>, usize, usize, usize) {
    let col = |name: String, elem: usize, len: usize| Column { name, elem, len };
    let mut v = Vec::new();
    for (e, &n) in shape.entities.iter().enumerate() {
        let s = slots[e];
        v.push(col(format!("E{e}_IDX"), 4, n * s));
        v.extend(TILE_COLUMNS.map(|t| col(format!("E{e}_{t}"), 4, s)));
    }
    for (r, rf) in shape.references.iter().enumerate() {
        v.push(col(format!("R{r}_AT"), 4, slots[rf.entity]));
    }
    for (x, &s) in cross_slots.iter().enumerate() {
        v.extend(CROSS_COLUMNS.map(|t| col(format!("X{x}_{t}"), 4, s)));
    }
    for (c, k) in shape.constraints.iter().enumerate() {
        let n = counts[c];
        for name in word_names(k) {
            v.push(col(format!("C{c}_{name}"), 4, n));
        }
        for (i, &e) in k.sides.iter().enumerate() {
            v.push(col(format!("C{c}_OFF{i}"), 4, slots[e] + 1));
            v.push(col(format!("C{c}_INST{i}"), 4, n));
            // at most every entry of the entity's tile and gradient ([`side_entries`])
            let ne = shape.entities[e];
            v.push(col(format!("C{c}_ELIVE{i}"), 4, ne * (ne + 1) / 2 + ne));
        }
        for (p, &(i, j, x)) in k.pairs.iter().enumerate() {
            v.push(col(format!("C{c}_XOFF{p}"), 4, cross_slots[x] + 1));
            v.push(col(format!("C{c}_XINST{p}"), 4, n));
            // at most every entry of the pair's tile ([`cross_entries`])
            v.push(col(format!("C{c}_XLIVE{p}"), 4, shape.entities[k.sides[i]] * shape.entities[k.sides[j]]));
        }
        v.push(col(format!("C{c}_RGEO"), 4, geometry[c].len()));
    }
    let structure = v.len();
    for (e, &n) in shape.entities.iter().enumerate() {
        let s = slots[e];
        v.push(col(format!("E{e}_FIXED"), ts, n * s));
        v.push(col(format!("E{e}_DATA"), shape.entity_data[e], s));
    }
    for (r, rf) in shape.references.iter().enumerate() {
        v.push(col(format!("R{r}_REFR"), rf.scalar(route).bytes(), rf.reference_len() * slots[rf.entity]));
    }
    v.push(col("ROOT".to_string(), shape.root_data, 1));
    for (c, k) in shape.constraints.iter().enumerate() {
        v.extend((0..k.data).map(|j| col(format!("C{c}_D{j}"), ts, counts[c])));
        v.extend((0..k.wide_data).map(|j| col(format!("C{c}_DW{j}"), 8, counts[c])));
    }
    let values = v.len();
    for (e, &n) in shape.entities.iter().enumerate() {
        v.push(col(format!("E{e}_EV"), ts, n * slots[e]));
    }
    for (r, rf) in shape.references.iter().enumerate() {
        let s = slots[rf.entity];
        v.push(col(format!("R{r}_VAL"), ts, rf.kind.values() * s));
        v.push(col(format!("R{r}_VALW"), 8, rf.kind.values() * s));
        v.push(col(format!("R{r}_DER"), rf.derivative_scalar(route).bytes(), rf.kind.derivatives() * s));
    }
    let scratch = v.len();
    for (c, &n) in counts.iter().enumerate() {
        v.push(col(format!("C{c}_REC"), ts, record_values(shape, c, &geometry[c], n)));
        // the cost's partials in the root's CACC: W or narrower
        v.push(col(format!("C{c}_PART"), 8, parts(n)));
    }
    (v, structure, values, scratch)
}

/// The values of `n` records of constraint `c`, of `geometry`, and a tail as
/// wide as the widest entity: the block kernel loads all of an entity's
/// partials, past a side the record trims (reduce_entity_block).
fn record_values(shape: &DeviceShape, c: usize, geometry: &[u32], n: usize) -> usize {
    let k = &shape.constraints[c];
    let tail = k.sides.iter().map(|&e| shape.entities[e]).max().unwrap_or(0);
    n * k.rows * geometry[0] as usize + tail
}

/// What a solve keeps in the records' place after each assembly, one after
/// the other: bytes of W, until S is formed, then of the factor of S.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct LentRecords {
    pub w: usize,
    pub factor: usize,
}

impl LentRecords {
    fn bytes(self) -> usize {
        self.w.max(self.factor)
    }
}

/// Where every column sits in the block: each column on a 256-byte
/// boundary. The structure columns end at `structure_bytes`, the values
/// columns at `host_bytes`: what the host writes. The kernels write the
/// rest. `table`: the offsets as the kernels take them, the layout table,
/// an index column's with its form ([`Form::word`]).
#[derive(Clone, Debug, PartialEq, Eq)]
struct Layout {
    columns: Vec<Column>,
    /// How the block holds each column, and which column's place it has:
    /// its own, or that of an earlier one with the same values.
    forms: Vec<(Form, usize)>,
    /// The first of the values, the computed columns and the scratch pairs.
    groups: [usize; 3],
    offsets: Vec<usize>,
    table: Vec<u64>,
    structure_bytes: usize,
    host_bytes: usize,
    records_at: usize,
    bytes: usize,
}

impl Layout {
    /// Every column as it is, in a place of its own: the host's image.
    fn new((columns, structure, values, scratch): (Vec<Column>, usize, usize, usize)) -> Self {
        let forms = (0..columns.len()).map(|k| (Form::Stored, k)).collect();
        Self::with_forms(columns, forms, [structure, values, scratch])
    }

    fn with_forms(columns: Vec<Column>, forms: Vec<(Form, usize)>, groups: [usize; 3]) -> Self {
        let [structure, values, scratch] = groups;
        let mut at = 0;
        let mut offsets = vec![0; columns.len()];
        let mut place = |k: usize, at: &mut usize| {
            let (c, (form, of)) = (&columns[k], forms[k]);
            offsets[k] = if of == k { *at } else { offsets[of] };
            if of != k || matches!(form, Form::Line { .. }) {
                return;
            }
            let bytes = if form == Form::Stored { c.elem.checked_mul(c.len) } else { Some(form.bytes(c.len)) };
            *at = bytes
                .and_then(|n| n.max(1).checked_next_multiple_of(256))
                .and_then(|n| at.checked_add(n))
                .unwrap_or_else(|| panic!("device column {} exceeds the address space", c.name));
        };
        let (mut structure_bytes, mut host_bytes) = (at, at);
        for k in 0..scratch {
            place(k, &mut at);
            if k < structure {
                structure_bytes = at;
            }
            if k < values {
                host_bytes = at;
            }
        }
        // Keep the compiled kernels' (REC, PART) slot order. Only the
        // runtime offsets change: all cost partials first, then one
        // contiguous record area available to Schur after the sums.
        for k in (scratch + 1..columns.len()).step_by(2) {
            place(k, &mut at);
        }
        let records_at = at;
        for k in (scratch..columns.len()).step_by(2) {
            place(k, &mut at);
        }
        let table = forms.iter().zip(&offsets).map(|((form, _), &o)| form.word(o)).collect();
        Layout { columns, forms, groups, offsets, table, structure_bytes, host_bytes, records_at, bytes: at }
    }

    /// Column `k`'s word of the table from its value `at` on.
    fn word_from(&self, k: usize, at: usize) -> u64 {
        match self.forms[k].0 {
            _ if at == 0 => self.table[k],
            Form::Line { start, step } => Form::Line { start: start + step * at as u32, step }.word(0),
            Form::Stored => self.table[k] + (at * self.columns[k].elem) as u64,
            Form::Steps => panic!("column {} is counted from its first value", self.columns[k].name),
        }
    }

    /// The bytes of column `k` in its own place: none of a line, nor of a
    /// column that has another's.
    fn stored_bytes(&self, k: usize) -> usize {
        let (c, (form, of)) = (&self.columns[k], self.forms[k]);
        match form {
            _ if of != k => 0,
            Form::Stored => c.elem * c.len,
            form => form.bytes(c.len),
        }
    }

    /// The layout of the block for the structure in `image`, which `self`
    /// lays out: each index column in the form its values have, columns of
    /// the same values once. The image's columns are put into their forms,
    /// and the copies that take them to the block returned: the bytes of
    /// the image, and where they go.
    fn packed(&self, image: &mut [u8], threads: usize) -> (Layout, Vec<(core::ops::Range<usize>, usize)>) {
        use arael_gpu::bytemuck::{cast_slice, cast_slice_mut};
        let structure = self.groups[0];
        let mut forms = self.forms.clone();
        let mut steps = Vec::new();
        let values = |k: usize| -> &[u32] { cast_slice(&image[self.offsets[k]..self.offsets[k] + 4 * self.columns[k].len]) };
        for k in 0..structure {
            let Some(takes_steps) = index_column(&self.columns[k].name) else { continue };
            forms[k].0 = Form::of(values(k), takes_steps, threads);
            match forms[k].0 {
                Form::Line { .. } => {}
                Form::Steps => steps.push((k, index_form::steps(values(k), threads))),
                Form::Stored => {
                    let twin = (0..k).find(|&j| {
                        forms[j] == (Form::Stored, j) && index_column(&self.columns[j].name).is_some() && index_form::same(values(j), values(k), threads)
                    });
                    forms[k].1 = twin.unwrap_or(k);
                }
            }
        }
        for (k, words) in steps {
            cast_slice_mut(&mut image[self.offsets[k]..self.offsets[k] + 4 * words.len()]).copy_from_slice(&words);
        }
        let block = Self::with_forms(self.columns.clone(), forms, self.groups);
        let mut copies: Vec<(core::ops::Range<usize>, usize)> = Vec::new();
        for k in (0..structure).filter(|&k| block.stored_bytes(k) > 0) {
            let (from, to) = (self.offsets[k], block.offsets[k]);
            let end = from + block.stored_bytes(k);
            match copies.last_mut() {
                // as far apart in the image as in the block: one copy
                Some((range, at)) if from - range.start == to - *at => range.end = end,
                _ => copies.push((from..end, to)),
            }
        }
        (block, copies)
    }

    /// Reserve `bytes` from the records' start on, where they take less.
    /// The split sums use scratch after both, and must be able to read
    /// records while writing it.
    fn reserve(&mut self, bytes: usize) -> Result<(), GpuError> {
        let end = self.records_at.checked_add(bytes)
            .and_then(|n| n.checked_next_multiple_of(256))
            .ok_or_else(|| GpuError::Limit("size of the storage in the records' place overflows".into()))?;
        self.bytes = self.bytes.max(end);
        Ok(())
    }

    /// The columns [`groups`] writes, in layout order: per constraint, per
    /// side and then per pair, where each slot's instances start and the
    /// instances.
    fn group_columns<'a>(&self, image: &'a mut [u8]) -> Vec<&'a mut [u32]> {
        let (mut rest, mut at) = (image, 0);
        let mut out = Vec::new();
        for (c, &o) in self.columns.iter().zip(&self.offsets) {
            if matches!(kind(&c.name), "OFF" | "INST" | "XOFF" | "XINST") {
                let (column, tail) = rest.split_at_mut(o - at).1.split_at_mut(4 * c.len);
                out.push(arael_gpu::bytemuck::cast_slice_mut(column));
                (rest, at) = (tail, o + 4 * c.len);
            }
        }
        out
    }

    /// The `#define`s of the table's size and slots, for the kernels.
    fn defines(&self) -> String {
        let slots: String = self.columns.iter().enumerate().map(|(k, c)| format!("#define ARAEL_COL_{} {k}\n", c.name)).collect();
        format!("#define ARAEL_COLS {}\n{slots}", self.columns.len())
    }

    fn index(&self) -> HashMap<String, usize> {
        self.columns.iter().zip(&self.offsets).map(|(c, &o)| (c.name.clone(), o)).collect()
    }

    /// Each column's slot of the table, by name.
    fn slots(&self) -> HashMap<String, usize> {
        self.columns.iter().enumerate().map(|(k, c)| (c.name.clone(), k)).collect()
    }
}

/// A constraint's kernels: the instance kernel (records and cost parts),
/// the sum of its cost parts, the cost alone, and the sums of its records
/// per side (a thread per live entry; for entities of many instances,
/// [`HEAVY_SIDE`], a block per entity, or a warp per entity and chunk of
/// live entries where [`warp_chunks_pay`], split over more warps where
/// those leave the device idle) and per pair's cross tiles (a
/// thread per slot and chunk of live entries; for cross slots of many
/// instances a warp per slot and chunk, split likewise, [`cross_sum`]).
struct ConstraintKernels<K> {
    gh: K,
    csum: K,
    cost: K,
    sides: Vec<K>,
    side_blocks: Vec<K>,
    side_warps: Vec<K>,
    pairs: Vec<K>,
    pair_warps: Vec<K>,
}

/// Whether a side of many instances, its entity of `entries` tile and
/// gradient entries, `live` of them listed, takes a warp per entity and
/// chunk of listed entries (`reduce_entity_warp`) rather than a block per
/// entity (`reduce_entity_block`): when the listed entries, rounded up to
/// whole chunks of `ENTRY_CHUNK`, are at most half of `entries`.
///
/// The block's threads sum every entry, live or not, in one pass over the
/// records; the warps make a pass per chunk, at about twice the block's
/// cost per entry. A 16-parameter camera with 2 parameters live (5 of 152
/// entries) takes the warps, a 9-parameter camera with all of them live
/// (54 of 54) the block.
fn warp_chunks_pay(entries: usize, live: usize) -> bool {
    let chunk = ENTRY_CHUNK as usize;
    2 * live.div_ceil(chunk) * chunk <= entries
}

/// The live entries a thread of a cross kernel (`reduce_cross`, a thread
/// per cross slot and chunk of entries) sums on the device `arch`:
/// [`ENTRY_CHUNK`] on an Apple GPU, 1 elsewhere. On bundle adjustments the
/// chunks make the kernel faster on Apple GPUs and slower on NVIDIA GPUs.
pub fn cross_chunk_on(arch: &arael_gpu::Arch) -> usize {
    match arch.vendor {
        arael_gpu::Vendor::Apple => ENTRY_CHUNK as usize,
        _ => 1,
    }
}

/// How a device sums a side of many instances a slot whose entries take a
/// block per entity ([`side_sum`]): the block's threads, and on AMD whether
/// the side takes a thread per live entry instead.
///
/// ```
/// use arael::__gpu::HeavySums;
/// // 256 threads a block on every heavy side
/// let all = HeavySums::Blocks(256);
/// // a 6-CU AMD GPU with 8-byte values
/// let amd = HeavySums::Sized { cus: 6, wide_values: true };
/// assert_ne!(all, amd);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeavySums {
    /// A block of this many threads per entity: a multiple of 32, at most
    /// 256.
    Blocks(u32),
    /// The block's threads from the side's slots against the device's `cus`
    /// compute units of 4 SIMDs: 64 (one 64-lane wavefront) for at least
    /// 4 x `cus` slots, 128 for at least 2 x `cus`, else 256. Each warp of
    /// a block sums all the entity's entries again at its end, so a smaller
    /// block costs less where its threads have few instances each. With
    /// `wide_values` (8-byte values, f64 or df32) a side of fewer than
    /// [`THREADED_SIDE`] instances a slot takes a thread per slot and live
    /// entry once those threads number 8 x `cus` x 64 (two wavefronts a
    /// SIMD), the reduction of 8-byte values costing more than the
    /// threads' longer loops.
    Sized { cus: usize, wide_values: bool },
}

/// The instances a slot below which a side of 8-byte values takes a thread
/// per slot and live entry under [`HeavySums::Sized`], given threads
/// enough.
pub const THREADED_SIDE: usize = 128;

/// The heavy-side sums on the device `arch` for `values`:
/// [`HeavySums::Sized`] on AMD, [`HeavySums::Blocks`] of 128 threads on
/// NVIDIA, of 256 threads elsewhere and on an AMD device that reports no
/// compute units. `Sized` was
/// measured on a 64-lane AMD iGPU (gfx90c, 6 CUs) over bundle-adjustment
/// scenes of 12 to 1536 cameras and 24 to 1536 observations a camera
/// (`side_sum_sweep` in tests/device_assembly.rs): significantly faster
/// than 256-thread blocks on most, and close to the fastest form on each.
/// Apple keeps 256 threads by choice: on an M4 Pro, smaller blocks and
/// the thread form win in `side_sum_sweep`, but smaller blocks are slower
/// on BAL's Ladybug-372 and on a COLMAP global bundle adjustment of 778
/// images. NVIDIA takes 128 threads: on an RTX 4090 they are faster than
/// 256 in f64 and level in f32 on BAL, slam and COLMAP global bundle
/// adjustments; 32 and 64 threads win in `side_sum_sweep` but are slower
/// on BAL's Ladybug-1723.
///
/// ```
/// use arael::__gpu::{Arch, HeavySums, Values, Vendor, Wide, heavy_sums_on};
/// let arch = Arch {
///     name: String::new(), vendor: Vendor::Amd, target: "gfx90c".into(), warp: 64,
///     shared_bytes: 65536, multiprocessors: 6, has_f64: true, flushes_subnormals: false, integrated: true,
/// };
/// assert_eq!(heavy_sums_on(&arch, Values::from(Wide::F64)), HeavySums::Sized { cus: 6, wide_values: true });
/// assert_eq!(heavy_sums_on(&Arch { vendor: Vendor::Nvidia, ..arch.clone() }, Values::from(Wide::F64)), HeavySums::Blocks(128));
/// assert_eq!(heavy_sums_on(&Arch { vendor: Vendor::Apple, ..arch }, Values::from(Wide::Df32)), HeavySums::Blocks(256));
/// ```
pub fn heavy_sums_on(arch: &arael_gpu::Arch, values: Values) -> HeavySums {
    match arch.vendor {
        arael_gpu::Vendor::Amd if arch.multiprocessors > 0 => HeavySums::Sized { cus: arch.multiprocessors as usize, wide_values: !values.is_f32() },
        arael_gpu::Vendor::Nvidia => HeavySums::Blocks(128),
        _ => HeavySums::Blocks(THREADS),
    }
}

/// The kernel forms of a [`DeviceAssembly`] that depend on the device, each
/// `None` for the device's own. Tests and timings set them to run a form
/// on any device.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AssemblyForms {
    /// The live entries a thread of a cross kernel sums ([`cross_chunk_on`]).
    pub cross_chunk: Option<usize>,
    /// The sums of sides of many instances a slot ([`heavy_sums_on`]).
    pub heavy: Option<HeavySums>,
    /// The warps the device is taken to run at once, which a split side or
    /// pair fills ([`split_parts`]); 0 splits none.
    pub warps_at_once: Option<usize>,
    /// Whether the block holds the index columns that follow a rule (the
    /// instances in order, a stride alike for every tile) by the rule,
    /// without their values: unless `Some(false)`.
    pub index_rules: Option<bool>,
}

/// The minimum average number of instances per slot for parallel sums
/// within a slot. A constraint side uses a block per entity (sized by the
/// device's [`HeavySums`]) or, where [`warp_chunks_pay`], a warp per entity
/// and chunk of live entries, split across several warps per chunk where
/// those warps leave the device idle.
/// A pair of sides uses the same threshold for its cross tiles, with
/// one warp per cross slot and chunk of live entries.
pub const HEAVY_SIDE: usize = 64;

/// How a constraint side reduces its records. A split side writes one
/// partial per stripe and live entry before reducing those partials.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SideSum {
    Threads,
    Blocks { threads: u32 },
    Warps,
    Split { parts: usize },
    /// Not summed: the other kernels alone, for [`side_sum_timing`].
    Skip,
}

/// How a side of `instances` over `slots` entity slots, its entity of
/// `entries` tile and gradient entries, `live` of them listed, sums on a
/// device of `heavy` sums that runs `at_once` warps at once.
///
/// A side whose warp launch (a warp per slot and chunk of live entries)
/// leaves the device idle splits its lists, on every device: into as many
/// parts as fill the device, each of at least [`MIN_STRIPE`] instances of
/// a slot on average. A camera shared by the images of a bundle adjustment,
/// or the few images of a local one, otherwise leave a few warps to read
/// every observation. At most 16,384 warps in all: scratch stays at 1 MiB
/// (eight doubles per warp), and both launches and their scratch indices
/// fit in u32.
fn side_sum(instances: usize, slots: usize, entries: usize, live: usize, heavy: HeavySums, at_once: usize) -> SideSum {
    if slots == 0 || live == 0 || instances / slots < HEAVY_SIDE {
        return SideSum::Threads;
    }
    if !warp_chunks_pay(entries, live) {
        return match heavy {
            HeavySums::Blocks(threads) => SideSum::Blocks { threads },
            HeavySums::Sized { cus, wide_values } => {
                if wide_values && instances / slots < THREADED_SIDE && slots.saturating_mul(live) >= 8 * cus * 64 {
                    SideSum::Threads
                } else {
                    let threads = if slots >= 4 * cus {
                        64
                    } else if slots >= 2 * cus {
                        128
                    } else {
                        THREADS
                    };
                    SideSum::Blocks { threads }
                }
            }
        };
    }
    match split_parts(instances, slots, live, at_once) {
        Some(parts) => SideSum::Split { parts },
        None => SideSum::Warps,
    }
}

/// The parts a warp-form sum of `instances` over `slots` slots, `live`
/// listed entries, splits into on a device that runs `at_once` warps at
/// once: as many as fill the device, each of at least [`MIN_STRIPE`]
/// instances of a slot on average, at most 16,384 warps in all; `None`
/// below 2 parts. A side's sums ([`side_sum`]) and a pair's cross tiles
/// ([`cross_sum`]) take the same rule.
///
/// ```text
/// 6 slots, 52,928 instances, 12 live entries, 6,144 warps at once
/// -> 12 warps unsplit; min(6,144 / 12, 8,822 / 32, 16,384 / 12) = 275 parts
/// ```
fn split_parts(instances: usize, slots: usize, live: usize, at_once: usize) -> Option<usize> {
    let warps = slots.checked_mul(live.div_ceil(ENTRY_CHUNK as usize))?;
    if warps == 0 {
        return None;
    }
    let parts = (at_once / warps).min(instances.div_ceil(slots) / MIN_STRIPE).min(16384 / warps);
    (parts >= 2).then_some(parts)
}

/// The fewest instances of a slot, on average, a part of a split sum
/// takes ([`split_parts`]): a warp's pass.
const MIN_STRIPE: usize = 32;

/// The split sums of a device assembly ([`DeviceAssembly::split_sums`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SplitSums {
    /// The constraint sides that sum in parts.
    pub sides: usize,
    /// The pairs of constraint sides whose cross tiles sum in parts.
    pub pairs: usize,
    /// The most parts a side or pair takes.
    pub parts: usize,
}

/// The index columns of a device assembly whose values are not in its block
/// as they are ([`DeviceAssembly::index_rules`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IndexRules {
    /// The columns that are `start + step * k`: none of their values there.
    pub lines: usize,
    /// The sides' slots in order, a bit per instance.
    pub steps: usize,
    /// The columns with the values of an earlier one, there once.
    pub twins: usize,
}

/// How a pair of constraint sides reduces its cross tiles. A split pair
/// writes one partial per stripe, cross slot and live entry before
/// reducing those partials.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CrossSum {
    /// A thread per cross slot and chunk of live entries (`reduce_cross`).
    Threads,
    /// A warp per cross slot and chunk of live entries (`reduce_cross_warp`).
    Warps,
    /// The warps' lists in parts (`k_cross_parts`, `k_cross_finish`).
    Split { parts: usize },
}

/// How a pair of `instances` over `slots` cross slots, `live` of its
/// entries listed, sums on a device that runs `at_once` warps at once: a
/// thread per slot and chunk below [`HEAVY_SIDE`] instances a slot on
/// average, else a warp per slot and chunk, split where those warps leave
/// the device idle ([`split_parts`]). The pose-camera tiles of a local
/// bundle adjustment, a few images of thousands of observations each,
/// otherwise leave a dozen warps to read every observation.
fn cross_sum(instances: usize, slots: usize, live: usize, at_once: usize) -> CrossSum {
    if slots == 0 || live == 0 || instances / slots < HEAVY_SIDE {
        return CrossSum::Threads;
    }
    match split_parts(instances, slots, live, at_once) {
        Some(parts) => CrossSum::Split { parts },
        None => CrossSum::Warps,
    }
}

/// The warps of [`WARP`] threads the device `arch` runs at once
/// ([`arael_gpu::Arch::threads_at_once`]).
fn warps_at_once(arch: &arael_gpu::Arch) -> usize {
    arch.threads_at_once() / WARP
}

/// All split sides and cross pairs use the same kernels and scratch space
/// in launch order. The scratch follows the last column of the assembly
/// block.
struct SplitKernels<K> {
    /// `k_entity_parts` and `k_entity_finish`, where some side splits.
    sides: Option<(K, K)>,
    /// `k_cross_parts` and `k_cross_finish`, where some pair splits.
    crosses: Option<(K, K)>,
    bytes: usize,
}

/// The kernels of one [`ReferenceKind`]: the values, the values with
/// their derivatives, and, of a kind that re-centres, the references moved
/// by their steps.
struct ReferenceKernels<K> {
    values: K,
    derivatives: K,
    advance: Option<K>,
}

/// The kernels of a root, compiled once per device, wide scalar and layout
/// of slots.
struct Kernels<K> {
    gather: K,
    /// Per kind and scalar of the root's references that has kernels
    /// ([`reference_kinds`]).
    references: Vec<((ReferenceKind, bool), ReferenceKernels<K>)>,
    /// Moves the references that are values, in the root's scalar and in
    /// the wide one, where the root has them.
    value_advance: [Option<K>; 2],
    /// Zeroes the cost (W), and H and the gradient (V, the root's scalar).
    zero: K,
    zero_values: K,
    zero_steps: K,
    constraints: Vec<ConstraintKernels<K>>,
    split: Option<SplitKernels<K>>,
}

impl<K> Kernels<K> {
    fn reference(&self, rf: &DeviceReference) -> Option<&ReferenceKernels<K>> {
        self.references.iter().find(|(of, _)| *of == (rf.kind, rf.wide)).map(|(_, k)| k)
    }
}

/// The kinds and scalars of a root's references that have kernels, each
/// once, with those kernels.
fn reference_kinds(references: &[DeviceReference]) -> Vec<((ReferenceKind, bool), &'static ReferenceSource)> {
    let mut kinds: Vec<((ReferenceKind, bool), &'static ReferenceSource)> = Vec::new();
    for rf in references {
        if let Some(k) = rf.kernels() && !kinds.iter().any(|(of, _)| *of == (rf.kind, rf.wide)) {
            kinds.push(((rf.kind, rf.wide), k));
        }
    }
    kinds
}

/// Where the host writes the device image before it is copied over.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Staging {
    /// Pinned (page-locked) memory: a copy from it is asynchronous, so the
    /// host goes on while it moves.
    #[default]
    Pinned,
    /// Ordinary memory: the runtime stages each copy itself, and the call
    /// returns once it holds the bytes. For platforms where copies from
    /// pinned memory are slow.
    Pageable,
}

/// The image's host memory of a [`Staging`] kind.
enum HostBuf<H> {
    Pinned(H),
    /// In words of 8 bytes, for the alignment of every column, and its bytes.
    Pageable(Vec<u64>, usize),
}

impl<H> HostBuf<H> {
    /// `bytes` of `staging`'s kind on `dev`.
    fn new<D: Device<Host = H>>(dev: &D, staging: Staging, bytes: usize) -> Result<Self, GpuError> {
        Ok(match staging {
            Staging::Pinned => HostBuf::Pinned(dev.alloc_host(bytes)?),
            Staging::Pageable => HostBuf::Pageable(vec![0; bytes.div_ceil(8)], bytes),
        })
    }

    /// Its bytes, to write, once the copies from it have completed.
    fn bytes_mut<'a, D: Device<Host = H>>(&'a mut self, dev: &D) -> Result<&'a mut [u8], GpuError> {
        match self {
            HostBuf::Pinned(h) => dev.host_mut(h),
            HostBuf::Pageable(v, bytes) => Ok(&mut arael_gpu::bytemuck::cast_slice_mut(v)[..*bytes]),
        }
    }

    /// Its bytes `range` into `dst` from byte `offset` on.
    fn upload<D: Device<Host = H>>(&self, dev: &D, dst: &mut D::Block, offset: usize, range: core::ops::Range<usize>) -> Result<(), GpuError> {
        match self {
            HostBuf::Pinned(h) => dev.write_from_host(dst, offset, h, range),
            HostBuf::Pageable(v, _) => dev.write(dst, offset, &arael_gpu::bytemuck::cast_slice(v)[range]),
        }
    }
}

/// The instances a pass of the constraints' kernels goes over, the slots
/// its sums are for, and where their columns are.
struct View {
    /// The layout table of the pass.
    table: Vec<u64>,
    /// Per entity table and per cross array its slots, numbered from 0.
    slots: Vec<usize>,
    cross_slots: Vec<usize>,
    /// Per constraint its instances.
    counts: Vec<usize>,
    /// Per constraint and side, the live entry count and reduction.
    side_sums: Vec<Vec<(usize, SideSum)>>,
    /// Per constraint, per pair: its live entries ([`cross_entries`]), the
    /// threads (in chunks of [`cross_chunk_on`]) a slot of its cross kernel
    /// takes, and its reduction.
    cross_sums: Vec<Vec<(usize, CrossSum)>>,
}

impl View {
    /// The sums of `counts` instances per constraint over `slots` and
    /// `cross_slots`, the sides and pairs of `shape` with the live entries
    /// `elive` and `xlive` ([`side_entries`], [`cross_entries`]), in the
    /// forms of `heavy` and `at_once`.
    fn new(
        table: Vec<u64>, shape: &DeviceShape, slots: Vec<usize>, cross_slots: Vec<usize>, counts: Vec<usize>, (elive, xlive): (&[Vec<Vec<u32>>], &[Vec<Vec<u32>>]),
        (heavy, at_once): (HeavySums, usize),
    ) -> View {
        let of = |(c, k): (usize, &DeviceConstraint)| {
            let sides = k.sides.iter().zip(&elive[c]).map(|(&e, live)| {
                let np = shape.entities[e];
                (live.len(), side_sum(counts[c], slots[e], np * (np + 1) / 2 + np, live.len(), heavy, at_once))
            });
            let pairs = k.pairs.iter().zip(&xlive[c]).map(|(&(_, _, x), live)| (live.len(), cross_sum(counts[c], cross_slots[x], live.len(), at_once)));
            (sides.collect(), pairs.collect())
        };
        let (side_sums, cross_sums) = shape.constraints.iter().enumerate().map(of).unzip();
        View { table, slots, cross_slots, counts, side_sums, cross_sums }
    }

    /// Whether a side and whether a pair sums in parts, and the values of
    /// the parts' sums.
    fn split(&self, shape: &DeviceShape) -> (bool, bool, usize) {
        let (mut sides, mut crosses, mut values) = (false, false, 0);
        for (c, k) in shape.constraints.iter().enumerate() {
            for (&e, &(live, sum)) in k.sides.iter().zip(&self.side_sums[c]) {
                if let SideSum::Split { parts } = sum {
                    sides = true;
                    values = values.max(self.slots[e] * live * parts);
                }
            }
            for (&(_, _, x), &(live, sum)) in k.pairs.iter().zip(&self.cross_sums[c]) {
                if let CrossSum::Split { parts } = sum {
                    crosses = true;
                    values = values.max(self.cross_slots[x] * live * parts);
                }
            }
        }
        (sides, crosses, values)
    }

    fn arg<B>(&self) -> Arg<'_, B> {
        table_arg(&self.table)
    }
}

/// A layout table as a launch's argument.
fn table_arg<B>(table: &[u64]) -> Arg<'_, B> {
    Arg::Bytes(arael_gpu::bytemuck::cast_slice(table))
}

/// A buffer the assembly writes or reads that is not its own: a block and a
/// byte offset into it.
pub type Target<'a, B> = (&'a B, usize);

/// A root laid out on a [`Device`] in one block: its structure uploaded
/// once, its values written into the staging ([`Staging`]) and uploaded per
/// solve; the
/// parameter vector, the targets and the cost are the caller's buffers:
/// the parameters, H and the gradient in the assembly's [`Values`], the
/// cost in its [`Wide`] scalar.
pub struct DeviceAssembly<T, D: Device> {
    dev: Arc<D>,
    wide: Wide,
    /// The root's [`Values`] on the route of `wide`.
    route: Values,
    shape: DeviceShape,
    /// Per entity table its slots, per constraint its instances, and where
    /// the device has them.
    slots: Vec<usize>,
    rows: Vec<usize>,
    places: Places,
    /// What the linearization and the cost go over: every instance in one
    /// view, or in several, each once.
    views: Vec<View>,
    /// Of an assembly in batches, what forms H's coupling tiles.
    couplings: Option<batched::Couplings>,
    /// The live entries a thread of a cross kernel sums ([`cross_chunk_on`]).
    cross_chunk: usize,
    /// Per constraint, its record's geometry ([`record_geometry`]), the
    /// sums' arguments.
    geometry: Vec<Vec<u32>>,
    /// H's values in the pattern laid out against.
    nh: usize,
    /// Whether an assembly zeroes H first: not when every block of H is
    /// one stored tile ([`stores`]).
    zero_h: bool,
    /// Per referenced field, per slot: the global index of the step's first
    /// live parameter, [`FIXED`] when the step is fixed.
    ref_index: Vec<Vec<u32>>,
    /// Per constraint, in walk order: which instances its guard keeps.
    keep: Vec<Vec<bool>>,
    /// The parts of the structure walk, which the values walk follows.
    parts: WalkParts,
    layout: Layout,
    /// Per column its byte offset in the block, and per column of the
    /// kernels' layout table its slot, by name.
    offset: HashMap<String, usize>,
    slot: HashMap<String, usize>,
    /// Byte offset of the split sums' scratch.
    scratch_at: usize,
    block: D::Block,
    /// The values range of the block on the host: what a refresh rewrites.
    staged: HostBuf<D::Host>,
    kernels: Kernels<D::Kernel>,
    generation: u64,
    /// The fewest significand bits of the model's leaves at the last
    /// refresh ([`DeviceLeaf::BITS`]).
    leaf_bits: u32,
    _t: core::marker::PhantomData<fn() -> T>,
}

fn launch_n(n: usize) -> Launch {
    Launch::linear((n as u32).max(1), THREADS)
}

/// Per cross slot of one cross array, given the block of H each slot's
/// tile lies in ([`Tiles::cross_block`], [`NO_BLOCK`] without a tile), the
/// first slot whose tile is in the same block: the array's slots between
/// the same two entities share their tile, the only one of the array in
/// that block. A slot without a tile (a side fixed throughout, or no
/// instance names it) is its own. `first` holds [`NO_BLOCK`] per block of
/// H, and holds it again on return. On up to `threads` threads of the
/// worker pool, each taking at least `min` slots: each block's first slot
/// as an atomic minimum over ranges of slots, then each slot's owner read
/// by ranges.
fn tile_owners(blocks: &[u32], first: &mut [u32], (threads, min): (usize, usize)) -> Vec<u32> {
    use core::sync::atomic::{AtomicU32, Ordering::Relaxed};
    // An AtomicU32 has the layout of a u32, and `first` is borrowed
    // through this alone until it is reset.
    let at: &[AtomicU32] = unsafe { &*(first as *mut [u32] as *const [AtomicU32]) };
    let parts = threads.min(blocks.len() / min.max(1)).max(1);
    let step = blocks.len().div_ceil(parts).max(1);
    let over = |f: &(dyn Fn(core::ops::Range<usize>) + Sync)| {
        if parts == 1 {
            f(0..blocks.len());
        } else {
            arael_faer::pool::run(parts, &|p| f(p * step..((p + 1) * step).min(blocks.len())));
        }
    };
    over(&|range| {
        for s in range {
            let b = blocks[s];
            if b != NO_BLOCK {
                at[b as usize].fetch_min(s as u32, Relaxed);
            }
        }
    });
    let mut owner = vec![0u32; blocks.len()];
    {
        let out = arael_faer::pool::SharedMut(owner.as_mut_ptr());
        over(&|range| {
            for s in range {
                let b = blocks[s];
                let o = if b == NO_BLOCK { s as u32 } else { at[b as usize].load(Relaxed) };
                // each range writes its own slots only
                unsafe { *out.ptr().add(s) = o };
            }
        });
    }
    // the blocks this array touched back to NO_BLOCK, for the next array
    over(&|range| {
        for s in range {
            let b = blocks[s];
            if b != NO_BLOCK {
                at[b as usize].store(NO_BLOCK, Relaxed);
            }
        }
    });
    owner
}

/// [`tile_owners`] of every cross array of `t`, against H's `nblocks`.
fn all_tile_owners(t: &Tiles, nblocks: usize, par: (usize, usize)) -> Vec<Vec<u32>> {
    let mut first = vec![NO_BLOCK; nblocks];
    let subtiles = t.whole.contains(&false);
    t.cross_block.iter().zip(&t.cross).map(|(blocks, records)| {
        let mut owners = tile_owners(blocks, &mut first, par);
        if subtiles && records.chunks_exact(CROSS_WORDS).zip(&owners)
            .any(|(tile, &slot)| tile[0] != records[slot as usize * CROSS_WORDS])
        {
            // Distinct rectangles of one block can now belong to this
            // array. Equal bases identify exactly the same rectangle.
            let mut keys = Vec::with_capacity(owners.len());
            for (i, tile) in records.chunks_exact(CROSS_WORDS).enumerate() {
                owners[i] = i as u32;
                if tile[1] != 0 {
                    keys.push(((tile[0] as u64) << 32) | i as u64);
                }
            }
            arael_faer::sort_keys_threaded(&mut keys, 32..64, par.0);
            for run in keys.chunk_by(|a, b| a >> 32 == b >> 32) {
                for &key in run {
                    owners[key as u32 as usize] = run[0] as u32;
                }
            }
        }
        owners
    }).collect()
}

/// [`Tiles::cross_block`] of a slot without a tile.
const NO_BLOCK: u32 = u32::MAX;

/// The slot each instance of a constraint refers to by one word of its row,
/// or, through `owners`, by the owner of that slot's tile.
#[derive(Clone, Copy)]
struct SlotOf<'a> {
    rows: &'a [u32],
    /// The words of a row, and the one read.
    width: usize,
    word: usize,
    owners: Option<&'a [u32]>,
}

impl SlotOf<'_> {
    fn instances(&self) -> usize {
        self.rows.len() / self.width
    }

    /// `f(o, slot)` for the instances `o` of `range`, in order.
    #[inline(always)]
    fn each(&self, range: core::ops::Range<usize>, mut f: impl FnMut(usize, usize)) {
        let rows = self.rows[range.start * self.width..range.end * self.width].chunks_exact(self.width);
        match self.owners {
            None => rows.zip(range).for_each(|(row, o)| f(o, row[self.word] as usize)),
            Some(owners) => rows.zip(range).for_each(|(row, o)| f(o, owners[row[self.word] as usize] as usize)),
        }
    }
}

/// The instances, numbered in order, grouped by the slot each refers to
/// (`of`): slot `s`'s instances at `inst[ptr[s]..ptr[s + 1]]`, ascending.
/// `ptr` takes a place more than there are slots.
fn by_slot(of: SlotOf<'_>, ptr: &mut [u32], inst: &mut [u32]) {
    let slots = ptr.len() - 1;
    ptr.fill(0);
    of.each(0..inst.len(), |_, s| ptr[s + 1] += 1);
    for s in 0..slots {
        ptr[s + 1] += ptr[s];
    }
    // ptr[s] is where slot s's next instance goes, at the end where slot
    // s + 1 starts
    of.each(0..inst.len(), |o, s| {
        inst[ptr[s] as usize] = o as u32;
        ptr[s] += 1;
    });
    ptr.copy_within(0..slots, 1);
    ptr[0] = 0;
}

/// One grouping of a constraint's instances ([`by_slot`]) and where it goes.
struct Pass<'a> {
    of: SlotOf<'a>,
    ptr: &'a mut [u32],
    inst: &'a mut [u32],
}

/// The slots a thread of [`by_slots_on`] counts one by one; of more slots it
/// makes [`BUCKETS`] ranges first.
const DIRECT_SLOTS: usize = 1 << 15;
/// The slot ranges, at most: few enough that a thread's writes to all of
/// them stay in its cache, and that the places of one range's slots do.
const BUCKETS: usize = 256;

/// [`by_slot`] of every pass of `passes`, all of one constraint's rows, on
/// `threads` threads of the worker pool. `work` is scratch space, kept for
/// the next call.
///
/// The rows are read twice, a block at a time for all the passes, each
/// thread its own range. The first time counts the instances per bucket,
/// which gives each thread its own places in every bucket, in instance
/// order. The second writes them there. With few slots a bucket is a slot,
/// and that is all. With many a bucket is a range of slots: its instances go
/// to `work` with their slots, and one thread then groups them by slot. A
/// pass whose instances name their slots in ascending order needs neither:
/// `inst` counts up, and a slot starts where its first instance is.
fn by_slots_on(threads: usize, passes: &mut [Pass<'_>], work: &mut Vec<u64>) {
    use arael_faer::pool::{run_over, SharedMut};
    /// What a thread knows of a pass: its places' next per bucket (first
    /// its counts), and whether its slots ascend, from which to which.
    struct Mine {
        at: Vec<u32>,
        ascend: bool,
        first: usize,
        last: usize,
    }
    /// How a pass is placed.
    enum Form {
        Ascending,
        Direct,
        /// By way of the places of `work` from here on.
        Divided(usize),
    }
    let Some(n) = passes.first().map(|p| p.inst.len()).filter(|&n| n > 0) else {
        return passes.iter_mut().for_each(|p| p.ptr.fill(0));
    };
    let width = passes[0].of.width;
    assert!(passes.iter().all(|p| p.inst.len() == n && p.of.instances() == n && p.of.width == width), "the passes of one constraint");
    // per pass the shift from a slot to its bucket, the least that leaves
    // few enough, and the buckets
    let split: Vec<(u32, usize)> = passes
        .iter()
        .map(|p| {
            let slots = p.ptr.len() - 1;
            let shift = if slots <= DIRECT_SLOTS { 0 } else { usize::BITS - ((slots - 1) / BUCKETS).leading_zeros() };
            (shift, slots.div_ceil(1 << shift))
        })
        .collect();
    let threads = threads.min(n);
    let bound = |t: usize| (n as u64 * t as u64 / threads as u64) as usize;
    // 16 KiB of rows at a time
    let block = (4096 / width).max(1);
    let blocks = |t: usize| (bound(t)..bound(t + 1)).step_by(block).map(move |o| o..(o + block).min(bound(t + 1)));

    let mut mine: Vec<Vec<Mine>> = (0..threads).map(|_| split.iter().map(|&(_, buckets)| Mine { at: vec![0; buckets], ascend: true, first: usize::MAX, last: 0 }).collect()).collect();
    let of: Vec<SlotOf<'_>> = passes.iter().map(|p| p.of).collect();
    run_over(&mut mine, |t, mine| {
        for range in blocks(t) {
            for ((of, m), &(shift, _)) in of.iter().zip(mine.iter_mut()).zip(&split) {
                let (mut last, mut ascend) = (m.last, m.ascend);
                of.each(range.clone(), |_, s| {
                    m.at[s >> shift] += 1;
                    ascend &= last <= s;
                    if m.first == usize::MAX {
                        m.first = s;
                    }
                    last = s;
                });
                (m.last, m.ascend) = (last, ascend);
            }
        }
    });

    // where each bucket starts, and each thread's places in it
    let mut divided = 0;
    let mut starts: Vec<Vec<u32>> = Vec::with_capacity(passes.len());
    let mut forms: Vec<Form> = Vec::with_capacity(passes.len());
    for (p, (pass, &(shift, buckets))) in passes.iter_mut().zip(&split).enumerate() {
        let mut from = Vec::with_capacity(buckets + 1);
        let mut next = 0u32;
        for b in 0..buckets {
            from.push(next);
            for m in &mut mine {
                next += core::mem::replace(&mut m[p].at[b], next);
            }
        }
        from.push(next);
        assert_eq!(next as usize, n, "every instance counted");
        forms.push(if mine.iter().all(|m| m[p].ascend) && mine.windows(2).all(|w| w[0][p].last <= w[1][p].first) {
            // the slots past the last one named, and the end
            pass.ptr[mine[threads - 1][p].last + 1..].fill(n as u32);
            Form::Ascending
        } else if shift == 0 {
            pass.ptr.copy_from_slice(&from);
            Form::Direct
        } else {
            *pass.ptr.last_mut().unwrap() = n as u32;
            divided += 1;
            Form::Divided((divided - 1) * n)
        });
        starts.push(from);
    }
    // an ascending range starts the slots after the last of the range before
    for t in 0..threads {
        let (before, rest) = mine.split_at_mut(t);
        for (p, m) in rest[0].iter_mut().enumerate() {
            m.first = before.last().map_or(0, |b| b[p].last + 1);
        }
    }

    work.clear();
    work.reserve_exact(divided * n);
    let to: Vec<(SharedMut<u32>, SharedMut<u32>)> = passes.iter_mut().map(|p| (SharedMut(p.ptr.as_mut_ptr()), SharedMut(p.inst.as_mut_ptr()))).collect();
    let places = SharedMut(work.as_mut_ptr());
    run_over(&mut mine, |t, mine| {
        for range in blocks(t) {
            for (p, (of, m)) in of.iter().zip(mine.iter_mut()).enumerate() {
                let (ptr, inst) = to[p];
                match forms[p] {
                    // SAFETY: the instances of the thread's range, and the
                    // slots above the last of the range before up to its own
                    // last: no other thread's, as the slots ascend.
                    Form::Ascending => of.each(range.clone(), |o, s| unsafe {
                        *inst.ptr().add(o) = o as u32;
                        while m.first <= s {
                            *ptr.ptr().add(m.first) = o as u32;
                            m.first += 1;
                        }
                    }),
                    // SAFETY: a thread's places of a slot are the ones
                    // counted for it above, from the same rows: below n, no
                    // other thread's.
                    Form::Direct => of.each(range.clone(), |o, s| unsafe {
                        *inst.ptr().add(m.at[s] as usize) = o as u32;
                        m.at[s] += 1;
                    }),
                    // SAFETY: as above, a thread's places of a bucket, in
                    // the pass's n places of `work`.
                    Form::Divided(base) => of.each(range.clone(), |o, s| unsafe {
                        let at = &mut m.at[s >> split[p].0];
                        *places.ptr().add(base + *at as usize) = (s as u64) << 32 | o as u64;
                        *at += 1;
                    }),
                }
            }
        }
    });
    if divided == 0 {
        return;
    }
    // SAFETY: every divided pass wrote its n places, one an instance.
    unsafe { work.set_len(divided * n) };

    // a divided pass's buckets cut for the threads by their instances, and
    // with them its slots and places
    struct Finish<'a> {
        shift: u32,
        /// The buckets, and where each starts in `items`.
        buckets: core::ops::Range<usize>,
        starts: &'a [u32],
        items: &'a [u64],
        ptr: &'a mut [u32],
        inst: &'a mut [u32],
    }
    let mut tasks: Vec<Vec<Finish<'_>>> = (0..threads).map(|_| Vec::with_capacity(divided)).collect();
    for (p, pass) in passes.iter_mut().enumerate() {
        let Form::Divided(base) = forms[p] else { continue };
        let ((shift, buckets), starts, slots) = (split[p], &starts[p][..], pass.ptr.len() - 1);
        let cuts: Vec<usize> = (0..=threads).map(|t| if t == threads { buckets } else { starts[..buckets].partition_point(|&at| (at as usize) < bound(t)) }).collect();
        let slot_cuts: Vec<usize> = cuts.iter().map(|&b| (b << shift).min(slots)).collect();
        let place_cuts: Vec<usize> = cuts.iter().map(|&b| starts[b] as usize).collect();
        let (ptrs, insts) = (arael_faer::cut_slices(&mut pass.ptr[..slots], &slot_cuts), arael_faer::cut_slices(pass.inst, &place_cuts));
        for (t, (ptr, inst)) in ptrs.into_iter().zip(insts).enumerate() {
            tasks[t].push(Finish { shift, buckets: cuts[t]..cuts[t + 1], starts, items: &work[base..base + n], ptr, inst });
        }
    }
    run_over(&mut tasks, |_, tasks| {
        for Finish { shift, buckets, starts, items, ptr, inst } in tasks {
            let (s0, p0) = (buckets.start << *shift, starts[buckets.start] as usize);
            for b in buckets.clone() {
                let from = starts[b] as usize;
                let items = &items[from..starts[b + 1] as usize];
                let first = b << *shift;
                let end = (first - s0 + (1 << *shift)).min(ptr.len());
                let ptr = &mut ptr[first - s0..end];
                ptr.fill(0);
                for &x in items {
                    ptr[(x >> 32) as usize - first] += 1;
                }
                let mut next = from as u32;
                for p in ptr.iter_mut() {
                    next += core::mem::replace(p, next);
                }
                for &x in items {
                    let p = &mut ptr[(x >> 32) as usize - first];
                    inst[*p as usize - p0] = x as u32;
                    *p += 1;
                }
                // from where each slot ends to where it starts
                ptr.copy_within(..ptr.len() - 1, 1);
                ptr[0] = from as u32;
            }
        }
    });
}

/// The positions in H, the resolver of the solver's pattern.
type Resolver<'a> = arael_faer::bsc::PositionResolver<'a, arael_faer::SparseIndex>;

/// Lookups a thread takes at least before the work is split over more.
pub(crate) const PAR_MIN: usize = 8 * 1024;

/// The work a thread of [`tiles`] takes at least, by the cost of an item:
/// a split wakes the worker pool's threads, which only pays where each
/// takes enough work. `From<usize>` sets all three to one value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TilesMin {
    /// Entity slots, a tile lookup each.
    entity: usize,
    /// Cross tiles, looked up in batches ([`CrossTiles`]).
    cross: usize,
    /// The passes of a word or two an item: the cross arrays' fill, the
    /// check of the rows' order, the scan for each cross slot's first row.
    cheap: usize,
}

impl From<usize> for TilesMin {
    fn from(n: usize) -> Self {
        TilesMin { entity: n, cross: n, cheap: n }
    }
}

/// The device tiles' minimums: small solves (a pose graph of a few thousand
/// poses, a bundle adjustment of a few dozen cameras) split their lookups,
/// not their cheap passes.
const TILES_MIN: TilesMin = TilesMin { entity: 2048, cross: 4096, cheap: PAR_MIN };

/// `f` over `0..n` cut into at most `threads` ranges of at least `min`,
/// on arael's worker pool (`arael_faer::pool`, the sweeps' threads), each
/// range with its own clone of `r`, the results in range order; on the
/// calling thread alone when there is one range.
fn par_ranges<R: Send>(n: usize, threads: usize, min: usize, r: &Resolver<'_>, f: impl Fn(std::ops::Range<usize>, &mut Resolver<'_>) -> R + Sync) -> Vec<R> {
    let parts = threads.min(n / min.max(1)).max(1);
    if parts == 1 {
        return vec![f(0..n, &mut r.clone())];
    }
    let step = n.div_ceil(parts);
    let mut out: Vec<(Resolver<'_>, Option<R>)> = (0..parts).map(|_| (r.clone(), None)).collect();
    arael_faer::pool::run_over(&mut out, |k, (r, res)| *res = Some(f(k * step..((k + 1) * step).min(n), r)));
    out.into_iter().map(|(_, res)| res.expect("every range ran")).collect()
}

/// `n` copies of `value`, written by ranges of at least `min` on up to
/// `threads` threads of the worker pool: a large array's pages are first
/// touched by the threads that fill it, not by the caller alone.
fn filled(n: usize, value: u32, (threads, min): (usize, usize)) -> Vec<u32> {
    let parts = threads.min(n / min.max(1)).max(1);
    if parts == 1 {
        return vec![value; n];
    }
    let mut v: Vec<u32> = Vec::with_capacity(n);
    let mut chunks: Vec<&mut [core::mem::MaybeUninit<u32>]> = v.spare_capacity_mut()[..n].chunks_mut(n.div_ceil(parts)).collect();
    arael_faer::pool::run_over(&mut chunks, |_, c| {
        for x in c.iter_mut() {
            x.write(value);
        }
    });
    drop(chunks);
    // every element of the first `n` was written above
    unsafe { v.set_len(n) };
    v
}

/// Columns of H at least this many blocks long get a [`Columns`]
/// directory.
const LONG_COLUMN: usize = 1 << 16;

/// The blocks a bucket of a [`Columns`] directory holds on average, at
/// most.
const DIRECTORY_STEP: usize = 8;

/// H's block columns, with a directory for each long one: its rows cut
/// into buckets of equal width, a power of two, holding about
/// [`DIRECTORY_STEP`] blocks each, and per bucket the column's first block
/// in it. A row's block is searched among its bucket's blocks, not the
/// whole column's (a camera shared by every point has a column of every
/// point).
struct Columns<'a> {
    sym: &'a arael_faer::bsc::SymbolicSparseBlockColMat<arael_faer::SparseIndex>,
    /// The columns this long or longer have a directory.
    long_from: usize,
    /// The long columns, ascending; per long column its first row, the
    /// log2 of its buckets' width and where its buckets start in `starts`.
    long: Vec<u32>,
    first: Vec<u32>,
    shift: Vec<u32>,
    at: Vec<usize>,
    /// Per long column, per bucket the place in the column of its first
    /// block, then the column's length.
    starts: Vec<u32>,
}

impl<'a> Columns<'a> {
    /// The columns of `sym`, directories for those of [`LONG_COLUMN`]
    /// blocks or more.
    fn new(sym: &'a arael_faer::bsc::SymbolicSparseBlockColMat<arael_faer::SparseIndex>) -> Self {
        Self::with_long(sym, LONG_COLUMN)
    }

    /// The columns of `sym`, directories for those of `long_from` blocks
    /// or more (at least 2 * [`DIRECTORY_STEP`]).
    fn with_long(sym: &'a arael_faer::bsc::SymbolicSparseBlockColMat<arael_faer::SparseIndex>, long_from: usize) -> Self {
        assert!(long_from >= 2 * DIRECTORY_STEP, "a long column has at least two buckets' blocks");
        let blk_rows = sym.parts().3;
        let mut c = Columns { sym, long_from, long: Vec::new(), first: Vec::new(), shift: Vec::new(), at: Vec::new(), starts: Vec::new() };
        for j in 0..sym.nblk_cols() {
            let range = sym.col_range(j);
            if range.len() < long_from {
                continue;
            }
            let rows = &blk_rows[range];
            let first = rows[0];
            // the narrowest power of two that cuts the column's rows into
            // at most len / DIRECTORY_STEP buckets
            let span = (rows[rows.len() - 1] - first) as u64 + 1;
            let shift = span.div_ceil((rows.len() / DIRECTORY_STEP) as u64).next_power_of_two().trailing_zeros();
            c.long.push(j as u32);
            c.first.push(first);
            c.shift.push(shift);
            c.at.push(c.starts.len());
            let mut k = 0usize;
            for q in 0..span.div_ceil(1 << shift) {
                while ((rows[k] - first) as u64) < q << shift {
                    k += 1;
                }
                c.starts.push(k as u32);
            }
            c.starts.push(rows.len() as u32);
        }
        c
    }

    /// The blocks of column `col` that can hold row `row`: the index in
    /// H's blocks of their first, and their count. `last` is the long
    /// column of the previous call, a hint.
    fn window(&self, col: u32, row: u32, last: &mut usize) -> (usize, usize) {
        let range = self.sym.col_range(col as usize);
        if range.len() < self.long_from {
            return (range.start, range.len());
        }
        if self.long.get(*last) != Some(&col) {
            *last = self.long.binary_search(&col).expect("a long column has a directory");
        }
        let l = *last;
        let at = self.at[l];
        let buckets = self.at.get(l + 1).copied().unwrap_or(self.starts.len()) - at - 1;
        let q = ((row.saturating_sub(self.first[l]) >> self.shift[l]) as usize).min(buckets - 1);
        let (a, b) = (self.starts[at + q] as usize, self.starts[at + q + 1] as usize);
        // an empty bucket holds no row: one block of the column, which the
        // search does not find the row in
        (range.start + a.min(range.len() - 1), (b - a).max(1))
    }
}

/// An entity slot's key in [`tiles`]: the block row of H its tile lies in
/// (`NO_BLOCK` where the slot is fixed throughout), and the block's height
/// (the tile's stride) with, above [`KEY_SHIFT`], the tile's first row in
/// the block.
type Key = [u32; 2];

/// Where a [`Key`]'s second word holds the tile's row in its block.
const KEY_SHIFT: u32 = 16;

/// The [`Key`] of a tile at `offset` in a block of `stride` rows, at block
/// row `row`.
fn key(row: usize, stride: usize, offset: usize) -> Key {
    assert!(stride < 1 << KEY_SHIFT, "a block of H of {stride} rows: the device's tiles take up to {}", (1 << KEY_SHIFT) - 1);
    [row as u32, (stride | offset << KEY_SHIFT) as u32]
}

/// The cross tiles a [`CrossTiles`] looks up together.
const TILE_BATCH: usize = 32;

/// Up to [`TILE_BATCH`] cross tiles, queued to be looked up together. A
/// tile lies in the block of H at its two sides' block rows, found by a
/// search in the column of the higher one, at the sides' rows in their
/// blocks. A batch takes each step (the columns, the searches, the blocks'
/// values) for all its tiles before the next: the reads of different
/// tiles, far apart in a large H, overlap.
struct CrossTiles {
    n: usize,
    /// Per tile the slot its record is written to and the keys of its row
    /// side (the lower-numbered span) and its column side.
    at: [u32; TILE_BATCH],
    row: [Key; TILE_BATCH],
    col: [Key; TILE_BATCH],
    /// The long column of the last search ([`Columns::window`]).
    last: usize,
}

impl CrossTiles {
    fn new() -> Self {
        CrossTiles { n: 0, at: [0; TILE_BATCH], row: [[0; 2]; TILE_BATCH], col: [[0; 2]; TILE_BATCH], last: 0 }
    }

    /// Queue the tile of slot `at` between the pair's sides of keys `x`
    /// and `y`, none where a side is fixed throughout; whether the batch is
    /// full.
    fn push(&mut self, at: usize, x: Key, y: Key) -> bool {
        if x[0] == NO_BLOCK || y[0] == NO_BLOCK {
            return false;
        }
        let k = self.n;
        self.at[k] = at as u32;
        let lower = (y[0], y[1] >> KEY_SHIFT) < (x[0], x[1] >> KEY_SHIFT);
        (self.row[k], self.col[k]) = if lower { (y, x) } else { (x, y) };
        self.n += 1;
        self.n == TILE_BATCH
    }

    /// Look the queued tiles up in `cols` and empty the batch: per tile its
    /// record into `rec` and its block into `blk`, at its slot.
    fn flush(&mut self, cols: &Columns<'_>, rec: &mut [u32], blk: &mut [u32]) {
        use crate::store::device_word;
        let n = core::mem::take(&mut self.n);
        let sym = cols.sym;
        let blk_rows = sym.parts().3;
        // the column's blocks that can hold the row, `size` from `base`
        let mut base = [0usize; TILE_BATCH];
        let mut size = [0usize; TILE_BATCH];
        for k in 0..n {
            (base[k], size[k]) = cols.window(self.col[k][0], self.row[k][0], &mut self.last);
        }
        for k in 0..n {
            base[k] += blk_rows[base[k]..base[k] + size[k]].binary_search(&self.row[k][0]).expect("a pair's block is outside H's structure");
        }
        // the tile in its block, which is stored column after column
        let low = (1u32 << KEY_SHIFT) - 1;
        for k in 0..n {
            let (bl, at) = (base[k], self.at[k] as usize);
            let (r, c) = (self.row[k][1], self.col[k][1]);
            let pos = sym.val_range(bl).start + (c >> KEY_SHIFT) as usize * (r & low) as usize + (r >> KEY_SHIFT) as usize;
            rec[CROSS_WORDS * at..CROSS_WORDS * (at + 1)].copy_from_slice(&[device_word(pos), r & low]);
            blk[at] = bl as u32;
        }
    }
}

/// The tiles of the structure `st` in the pattern `r` resolves, on up to
/// `threads` threads of at least `min`'s work each ([`TilesMin`]): per
/// entity table `(base, stride, start)` per slot,
/// per cross array `(base, stride)` per slot its instances name, the
/// lower-numbered side's span on the tile's rows. Zeros where a side is
/// fixed throughout.
fn tiles(
    shape: &DeviceShape,
    st: &DeviceStructure,
    slots: &[usize],
    cross_slots: &[usize],
    r: &Resolver<'_>,
    (threads, min): (usize, impl Into<TilesMin>),
) -> Tiles {
    use crate::store::{device_word, tile_extent};
    let min: TilesMin = min.into();
    let sym = r.symbolic();
    // a diagonal block square, a cross tile between whole tiles whole
    assert!(sym.parts().0 == sym.parts().1, "H's rows and columns are cut alike");
    let extent = |e: usize, s: usize| {
        let n = shape.entities[e];
        tile_extent(&st.idx[e][s * n..(s + 1) * n])
    };
    let mut entity: Vec<Vec<u32>> = Vec::with_capacity(slots.len());
    // per entity table, per slot its key, what its cross tiles are found
    // from
    let mut ekey: Vec<Vec<Key>> = Vec::with_capacity(slots.len());
    let mut whole = Vec::with_capacity(slots.len());
    // per entity table whether a slot of it has a tile
    let mut any_live = Vec::with_capacity(slots.len());
    for (e, &ns) in slots.iter().enumerate() {
        // per range its records and keys, whether each of its tiles is its
        // block, whether it has a tile
        let parts: Vec<(Vec<u32>, Vec<Key>, bool, bool)> = par_ranges(ns, threads, min.entity, r, |range, r| {
            let (mut all, mut any) = (true, false);
            let mut recs = Vec::with_capacity(3 * range.len());
            let mut keys = Vec::with_capacity(range.len());
            for s in range {
                let (start, live) = extent(e, s);
                if live == 0 {
                    recs.extend_from_slice(&[0, 0, 0]);
                    keys.push([NO_BLOCK, 0]);
                    continue;
                }
                any = true;
                let (base, stride, b) = r.resolve_tile_block(start as usize, start as usize);
                all &= stride == live && base == sym.val_range(b).start;
                let br = sym.blk_row(b);
                recs.extend_from_slice(&[device_word(base), device_word(stride), start]);
                keys.push(key(br, stride, start as usize - sym.row_span(br).start));
            }
            (recs, keys, all, any)
        });
        whole.push(parts.iter().all(|p| p.2));
        any_live.push(parts.iter().any(|p| p.3));
        entity.push(parts.iter().map(|p| &p.0[..]).collect::<Vec<_>>().concat());
        ekey.push(parts.iter().map(|p| &p.1[..]).collect::<Vec<_>>().concat());
    }
    let mut cross: Vec<Vec<u32>> = cross_slots.iter().map(|&n| vec![0u32; CROSS_WORDS * n]).collect();
    let mut cross_block: Vec<Vec<u32>> = cross_slots.iter().map(|&n| filled(n, NO_BLOCK, (threads, min.cheap))).collect();
    let cols = Columns::new(sym);
    let mut done: Vec<Vec<bool>> = cross_slots.iter().map(|&n| vec![false; n]).collect();
    for (c, k) in shape.constraints.iter().enumerate() {
        let (w, rows) = (k.words(), &st.rows[c]);
        let nrows = rows.len() / w;
        // The rows of one slot name the same two entities, so a slot's
        // tile is its first row's. Rows that name a pair's slots in
        // non-decreasing order (the order a walk of the model gives them)
        // have each slot's rows in one run: its first row starts the run,
        // and a range of rows starts the runs of a range of slots, which
        // it writes alone. Per pair, whether its slots come so.
        let ns_sides = k.sides.len();
        let sorted: Vec<bool> = par_ranges(nrows, threads, min.cheap, r, |range, _| {
            let mut ok = vec![true; k.pairs.len()];
            for row in range.start.max(1)..range.end {
                let (prev, this) = (&rows[(row - 1) * w + ns_sides..row * w], &rows[row * w + ns_sides..(row + 1) * w]);
                for (o, (a, b)) in ok.iter_mut().zip(prev.iter().zip(this)) {
                    *o &= a <= b;
                }
            }
            ok
        })
        .into_iter()
        .fold(vec![true; k.pairs.len()], |all, ok| all.iter().zip(&ok).map(|(a, b)| *a && *b).collect());
        for (p, &(i, j, x)) in k.pairs.iter().enumerate() {
            let (ea, eb) = (k.sides[i], k.sides[j]);
            let q = ns_sides + p;
            let ns = cross_slots[x];
            // a side fixed throughout in every slot of its table: no tiles,
            // the records stay as they are
            if !any_live[ea] || !any_live[eb] {
                continue;
            }
            let (ka, kb) = (&ekey[ea][..], &ekey[eb][..]);
            let slot = |row: usize| rows[row * w + q] as usize;
            if sorted[p] {
                let parts = threads.min(nrows / min.cross.max(1)).max(1);
                let step = nrows.div_ceil(parts).max(1);
                let row_cuts: Vec<usize> = (0..=parts).map(|t| (t * step).min(nrows)).collect();
                // a range starts the runs of the slots above the one its
                // preceding row names
                let mut slot_cuts: Vec<usize> = row_cuts[..parts].iter().map(|&r0| if r0 == 0 { 0 } else { slot(r0 - 1) + 1 }).collect();
                slot_cuts.push(ns);
                let rec_cuts: Vec<usize> = slot_cuts.iter().map(|&s| CROSS_WORDS * s).collect();
                type Task<'t> = (core::ops::Range<usize>, usize, &'t mut [u32], &'t mut [u32], &'t mut [bool]);
                let mut tasks: Vec<Task<'_>> = arael_faer::cut_slices(&mut cross[x], &rec_cuts)
                    .into_iter()
                    .zip(arael_faer::cut_slices(&mut cross_block[x], &slot_cuts))
                    .zip(arael_faer::cut_slices(&mut done[x], &slot_cuts))
                    .enumerate()
                    .map(|(t, ((rec, blk), dn))| (row_cuts[t]..row_cuts[t + 1], slot_cuts[t], rec, blk, dn))
                    .collect();
                let lookup = |_: usize, (range, s0, rec, blk, dn): &mut Task<'_>| {
                    let mut batch = CrossTiles::new();
                    for row in range.clone() {
                        let s = slot(row);
                        if row > 0 && slot(row - 1) == s {
                            continue;
                        }
                        let ls = s - *s0;
                        if dn[ls] {
                            continue;
                        }
                        dn[ls] = true;
                        let at = row * w;
                        if batch.push(ls, ka[rows[at + i] as usize], kb[rows[at + j] as usize]) {
                            batch.flush(&cols, rec, blk);
                        }
                    }
                    batch.flush(&cols, rec, blk);
                };
                if let [one] = &mut tasks[..] {
                    lookup(0, one);
                } else {
                    arael_faer::pool::run_over(&mut tasks, lookup);
                }
            } else {
                // per cross slot not yet done, the first row naming it
                let first: Vec<core::sync::atomic::AtomicU32> = (0..ns).map(|_| core::sync::atomic::AtomicU32::new(u32::MAX)).collect();
                {
                    let done = &done[x];
                    par_ranges(nrows, threads, min.cheap, r, |range, _| {
                        for row in range {
                            let s = slot(row);
                            if !done[s] {
                                first[s].fetch_min(row as u32, core::sync::atomic::Ordering::Relaxed);
                            }
                        }
                    });
                }
                // per range of slots, its slices of the records, blocks and marks
                let parts = threads.min(ns / min.cross.max(1)).max(1);
                let step = ns.div_ceil(parts).max(1);
                let mut tasks: Vec<(usize, &mut [u32], &mut [u32], &mut [bool])> = cross[x]
                    .chunks_mut(CROSS_WORDS * step)
                    .zip(cross_block[x].chunks_mut(step))
                    .zip(done[x].chunks_mut(step))
                    .enumerate()
                    .map(|(t, ((rec, blk), dn))| (t * step, rec, blk, dn))
                    .collect();
                let lookup = |_: usize, (s0, rec, blk, dn): &mut (usize, &mut [u32], &mut [u32], &mut [bool])| {
                    let mut batch = CrossTiles::new();
                    for ls in 0..blk.len() {
                        let row = first[*s0 + ls].load(core::sync::atomic::Ordering::Relaxed);
                        if row == u32::MAX {
                            continue;
                        }
                        dn[ls] = true;
                        let at = row as usize * w;
                        if batch.push(ls, ka[rows[at + i] as usize], kb[rows[at + j] as usize]) {
                            batch.flush(&cols, rec, blk);
                        }
                    }
                    batch.flush(&cols, rec, blk);
                };
                if let [one] = &mut tasks[..] {
                    lookup(0, one);
                } else {
                    arael_faer::pool::run_over(&mut tasks, lookup);
                }
            }
        }
    }
    Tiles { entity, cross, cross_block, whole }
}

/// The tiles of a structure in H ([`tiles`]): per entity table and per
/// cross array the slots' records ([`TILE_WORDS`] and [`CROSS_WORDS`] words
/// each), and per entity
/// table whether each of its tiles is all of its block of H: then a cross
/// tile between two such tables is all of its block too, H's rows and
/// columns being cut alike.
#[derive(Debug, PartialEq, Eq)]
struct Tiles {
    entity: Vec<Vec<u32>>,
    cross: Vec<Vec<u32>>,
    /// Per cross array, per slot, the block of H its tile lies in
    /// ([`NO_BLOCK`] without a tile).
    cross_block: Vec<Vec<u32>>,
    whole: Vec<bool>,
}

/// The instances of a constraint, counted once a pass, from which
/// [`groups`] runs its passes on all the threads together
/// ([`by_slots_on`]). Below, a pass finds its places in cache and each has
/// a thread of its own.
const SPLIT_PASSES: usize = 1 << 23;

/// Groups every constraint's instances ([`by_slot`]) into the image's
/// columns: per side by its entity slot (`OFF`, `INST`), per pair by the
/// owner of its cross slot's tile ([`tile_owners`]; `XOFF`, `XINST`), so a
/// tile has one summing thread per entry. On up to `threads` threads of
/// arael's worker pool, each taking at least `min` instances: the passes of
/// a constraint that hold `split` together on all of them, the others side
/// by side. Returns the threads' scratch memory.
fn groups(image: &mut [u8], layout: &Layout, shape: &DeviceShape, st: &DeviceStructure, owners: &[Vec<u32>], (threads, min, split): (usize, usize, usize)) -> Vec<u64> {
    let mut columns = layout.group_columns(image).into_iter();
    // per constraint its passes: the sides, then the pairs
    let mut passes: Vec<Vec<Pass<'_>>> = shape
        .constraints
        .iter()
        .zip(&st.rows)
        .map(|(k, rows)| {
            let (width, ns) = (k.words(), k.sides.len());
            let of = |word: usize| SlotOf { rows, width, word, owners: word.checked_sub(ns).map(|p| &owners[k.pairs[p].2][..]) };
            (0..ns + k.pairs.len()).map(|q| Pass { of: of(q), ptr: columns.next().unwrap(), inst: columns.next().unwrap() }).collect()
        })
        .collect();
    let held = |passes: &[Pass<'_>]| passes.iter().map(|p| p.inst.len()).sum::<usize>();
    let mut work = Vec::new();
    let mut small = Vec::new();
    for passes in &mut passes {
        if threads > 1 && held(passes) >= split.max(1) {
            by_slots_on(threads, passes, &mut work);
        } else {
            small.extend(passes);
        }
    }
    let instances: usize = small.iter().map(|p| p.inst.len()).sum();
    pack_columns(small, threads.min(instances / min.max(1)), |p| p.inst.len(), |_, p| by_slot(p.of, p.ptr, p.inst));
    work
}

/// Where each slot's instances start in the image's grouped columns
/// ([`groups`]), a constraint each: per side `OFF`, per pair `XOFF`.
struct Starts<'a> {
    sides: Vec<&'a [u32]>,
    pairs: Vec<&'a [u32]>,
}

impl<'a> Starts<'a> {
    fn of(image: &'a [u8], layout: &Layout, shape: &DeviceShape) -> Vec<Self> {
        let index = layout.index();
        let column = |name: String| {
            let (at, len) = (index[&name], layout.columns.iter().find(|c| c.name == name).expect("a column").len);
            arael_gpu::bytemuck::cast_slice(&image[at..at + 4 * len])
        };
        let of = |(c, k): (usize, &DeviceConstraint)| Starts {
            sides: (0..k.sides.len()).map(|i| column(format!("C{c}_OFF{i}"))).collect(),
            pairs: (0..k.pairs.len()).map(|p| column(format!("C{c}_XOFF{p}"))).collect(),
        };
        shape.constraints.iter().enumerate().map(of).collect()
    }
}

/// Per entity table the constraint and side that alone write its entities'
/// diagonal tiles, as its only reader, and per cross array the constraint
/// and pair that alone write its tiles: its only user, between two tables no
/// other array joins. None where several write.
#[allow(clippy::type_complexity)]
fn sole_writers(shape: &DeviceShape) -> (Vec<Option<(usize, usize)>>, Vec<Option<(usize, usize)>>) {
    let mut readers: Vec<Vec<(usize, usize)>> = vec![Vec::new(); shape.entities.len()];
    let mut users: Vec<Vec<(usize, usize)>> = vec![Vec::new(); shape.crosses];
    let mut joins: Vec<Option<(usize, usize)>> = vec![None; shape.crosses];
    for (c, k) in shape.constraints.iter().enumerate() {
        for (i, &e) in k.sides.iter().enumerate() {
            readers[e].push((c, i));
        }
        for (p, &(i, j, x)) in k.pairs.iter().enumerate() {
            users[x].push((c, p));
            let (ea, eb) = (k.sides[i], k.sides[j]);
            joins[x] = Some((ea.min(eb), ea.max(eb)));
        }
    }
    let one = |of: &Vec<(usize, usize)>| if let [one] = of[..] { Some(one) } else { None };
    let apart = |x: usize| joins[x].is_some_and(|(a, b)| a != b) && joins.iter().filter(|&&j| j == joins[x]).count() == 1;
    (readers.iter().map(one).collect(), users.iter().enumerate().map(|(x, of)| one(of).filter(|_| apart(x))).collect())
}

/// Which tiles of H their kernels store, and whether the assembly zeroes H
/// first. A kernel that alone writes its tiles ([`sole_writers`]) stores
/// its sums: [`TILE_STORE`] in the stride word of their tables' records
/// (a slot without instances writes nothing, so the bit on its record is
/// never read). H needs no zeroing when such tiles, each all of its block
/// ([`Tiles::whole`]) and with instances (`starts`), are every one of the
/// pattern's `nblocks` blocks. Returns whether H is zeroed first.
///
/// ```ignore
/// // bundle adjustment: one side reads the cameras, one the points, one
/// // pair joins them: every tile stored, H not zeroed;
/// // a pose graph: both sides of an edge read the poses: their tiles
/// // added to, H zeroed
/// ```
fn stores(shape: &DeviceShape, starts: &[Starts<'_>], t: &mut Tiles, nblocks: usize) -> bool {
    let (entities, crosses) = sole_writers(shape);
    let has = |ptr: &[u32], s: usize| ptr[s + 1] > ptr[s];
    let mut covered = 0usize;
    for (e, writer) in entities.into_iter().enumerate() {
        if let Some((c, i)) = writer {
            let ptr = starts[c].sides[i];
            for (s, rec) in t.entity[e].chunks_exact_mut(TILE_WORDS).enumerate().filter(|(_, rec)| rec[1] != 0) {
                rec[1] |= TILE_STORE;
                covered += (t.whole[e] && has(ptr, s)) as usize;
            }
        }
    }
    for (x, writer) in crosses.into_iter().enumerate() {
        let Some((c, p)) = writer else { continue };
        let (k, ptr) = (&shape.constraints[c], starts[c].pairs[p]);
        let whole = t.whole[k.sides[k.pairs[p].0]] && t.whole[k.sides[k.pairs[p].1]];
        for (s, rec) in t.cross[x].chunks_exact_mut(CROSS_WORDS).enumerate().filter(|(_, rec)| rec[1] != 0) {
            rec[1] |= TILE_STORE;
            covered += (whole && has(ptr, s)) as usize;
        }
    }
    covered != nblocks
}

/// Packing threads including the caller. Small uploads cost less to
/// pack locally than to dispatch through the worker pool.
fn packing_threads(threads: usize, bytes: usize) -> usize {
    const BYTES_PER_THREAD: usize = 512 * 1024;
    threads.min(bytes / BYTES_PER_THREAD).max(1)
}

/// Distributes disjoint column writes over at most `threads` workers.
/// The pool starts one worker per item besides the caller. Give each
/// worker a list, balancing large writes first.
fn pack_columns<T: Send>(mut tasks: Vec<T>, threads: usize, weight: impl Fn(&T) -> usize, write: impl Fn(usize, &mut T) + Sync) {
    if threads <= 1 || tasks.len() <= 1 {
        tasks.iter_mut().for_each(|t| write(0, t));
    } else if tasks.len() <= threads {
        arael_faer::pool::run_over(&mut tasks, write);
    } else {
        let mut batches: Vec<_> = (0..threads).map(|_| (0usize, Vec::new())).collect();
        tasks.sort_unstable_by_key(|t| core::cmp::Reverse(weight(t)));
        for task in tasks {
            let (load, batch) = batches.iter_mut().min_by_key(|(load, _)| *load).unwrap();
            *load += weight(&task);
            batch.push(task);
        }
        arael_faer::pool::run_over(&mut batches, |i, (_, batch)| {
            for task in batch {
                write(i, task);
            }
        });
    }
}

/// Writes the side slots of one range of constraint records. Finish
/// all the columns for 16 KiB of input at a time so each column can
/// read the same records from cache.
fn pack_slots(rows: &[u32], width: usize, columns: &mut [&mut [[u8; 4]]]) {
    let step = (4096 / width).max(1);
    for (i, block) in rows.chunks(step * width).enumerate() {
        for (q, col) in columns.iter_mut().enumerate() {
            for (dst, rec) in col[i * step..].iter_mut().zip(block.chunks_exact(width)) {
                *dst = rec[q].to_le_bytes();
            }
        }
    }
}

/// Per referenced field, per slot of its table: where its step starts among
/// the entities' parameters, and the step's first live global index (the
/// key of its reference), from the tables' indices `idx`. A
/// [`ReferenceKind`] of two halves may hold one of them fixed.
fn reference_steps(shape: &DeviceShape, idx: &[Vec<u32>], slots: &[usize]) -> (Vec<Vec<u32>>, Vec<Vec<u32>>) {
    let of = |rf: &DeviceReference| {
        let (n, idx) = (shape.entities[rf.entity], &idx[rf.entity]);
        let at: Vec<u32> = (0..slots[rf.entity]).map(|s| (s * n + rf.step) as u32).collect();
        let first = |&a: &u32| idx[a as usize..a as usize + rf.kind.step_len()].iter().copied().find(|&g| g != FIXED).unwrap_or(FIXED);
        let keys = at.iter().map(first).collect();
        (at, keys)
    };
    shape.references.iter().map(of).unzip()
}

/// The block's structure columns into `image` (the structure range): the
/// entity tables' indices and tiles, the referenced fields' step offsets,
/// the cross tiles, the instances' slots (not their groups: [`groups`]
/// writes those), the sides'
/// and the pairs' live entries (`elive`, [`side_entries`]; `xlive`,
/// [`cross_entries`]). Copies and ranges of records are distributed over
/// up to `threads` threads of the worker pool.
/// Returns per referenced field, per slot, the step's first live global
/// index (the key of its reference).
#[allow(clippy::too_many_arguments)]
fn write_structure(
    image: &mut [u8],
    offset: &HashMap<String, usize>,
    shape: &DeviceShape,
    st: &DeviceStructure,
    slots: &[usize],
    t: &Tiles,
    (elive, xlive, geometry): (&[Vec<Vec<u32>>], &[Vec<Vec<u32>>], &[Vec<u32>]),
    (threads, min): (usize, usize),
) -> Vec<Vec<u32>> {
    use arael_gpu::bytemuck::cast_slice;
    let (ats, ref_index) = reference_steps(shape, &st.idx, slots);
    // Each range of records has one writer for all its slot columns.
    enum Fill<'a> {
        Copy(&'a [u8]),
        /// One word of every tile record, of so many words.
        Tiles(&'a [u32], usize, usize),
        Slots(usize),
    }
    enum Work<'a> {
        Copy(&'a mut [u8], &'a [u8]),
        Tiles(&'a mut [[u8; 4]], &'a [u32], usize, usize),
        Slots { rows: &'a [u32], width: usize, columns: Vec<&'a mut [[u8; 4]]> },
    }
    let mut tasks = Vec::new();
    type Jobs<'a> = Vec<(usize, usize, Fill<'a>)>;
    fn tile_jobs<'a>(offset: &HashMap<String, usize>, table: String, columns: &[&str], records: &'a [u32], jobs: &mut Jobs<'a>) {
        let width = columns.len();
        for (w, name) in columns.iter().enumerate() {
            jobs.push((offset[&format!("{table}_{name}")], records.len() / width * 4, Fill::Tiles(records, w, width)));
        }
    }
    fn pack_word<const N: usize>(dst: &mut [[u8; 4]], records: &[u32], w: usize) {
        for (d, r) in dst.iter_mut().zip(records.as_chunks::<N>().0) {
            *d = r[w].to_le_bytes();
        }
    }
    let mut jobs: Jobs<'_> = Vec::new();
    for (e, (idx, tile)) in st.idx.iter().zip(&t.entity).enumerate() {
        jobs.push((offset[&format!("E{e}_IDX")], idx.len() * 4, Fill::Copy(cast_slice(idx))));
        tile_jobs(offset, format!("E{e}"), &TILE_COLUMNS, tile, &mut jobs);
    }
    for (r, at) in ats.iter().enumerate() {
        jobs.push((offset[&format!("R{r}_AT")], at.len() * 4, Fill::Copy(cast_slice(at))));
    }
    for (x, tile) in t.cross.iter().enumerate() {
        tile_jobs(offset, format!("X{x}"), &CROSS_COLUMNS, tile, &mut jobs);
    }
    for (c, k) in shape.constraints.iter().enumerate() {
        let (w, rows) = (k.words(), &st.rows[c]);
        let n = rows.len() / w;
        let parts = threads.min(n / min.max(1)).max(1);
        let step = n.div_ceil(parts).max(1);
        let first = tasks.len();
        for from in (0..n).step_by(step) {
            let end = (from + step).min(n);
            tasks.push(Work::Slots { rows: &rows[from * w..end * w], width: w, columns: Vec::with_capacity(k.sides.len()) });
        }
        for name in word_names(k) {
            let o = offset[&format!("C{c}_{name}")];
            for (p, from) in (0..n).step_by(step).enumerate() {
                let len = step.min(n - from);
                jobs.push((o + 4 * from, 4 * len, Fill::Slots(first + p)));
            }
        }
        for (i, entries) in elive[c].iter().enumerate() {
            jobs.push((offset[&format!("C{c}_ELIVE{i}")], entries.len() * 4, Fill::Copy(cast_slice(entries))));
        }
        for (p, entries) in xlive[c].iter().enumerate() {
            jobs.push((offset[&format!("C{c}_XLIVE{p}")], entries.len() * 4, Fill::Copy(cast_slice(entries))));
        }
        jobs.push((offset[&format!("C{c}_RGEO")], geometry[c].len() * 4, Fill::Copy(cast_slice(&geometry[c]))));
    }
    // each job its own slice of the image, cut in offset order
    jobs.retain(|j| j.1 > 0);
    jobs.sort_by_key(|j| j.0);
    tasks.reserve(jobs.len());
    let (mut rest, mut at) = (&mut image[..], 0usize);
    for (o, len, fill) in jobs {
        let (_, tail) = core::mem::take(&mut rest).split_at_mut(o - at);
        let (dst, tail) = tail.split_at_mut(len);
        match fill {
            Fill::Copy(src) => {
                // A single tile column can be larger than one worker's
                // share of the upload. Divide it into independent copies.
                const CHUNK: usize = 1024 * 1024;
                tasks.extend(dst.chunks_mut(CHUNK).zip(src.chunks(CHUNK)).map(|(d, s)| Work::Copy(d, s)));
            }
            Fill::Tiles(records, w, width) => {
                const TILES: usize = 128 * 1024;
                let tiles = dst.as_chunks_mut::<4>().0.chunks_mut(TILES).zip(records.chunks(TILES * width));
                tasks.extend(tiles.map(|(d, r)| Work::Tiles(d, r, w, width)));
            }
            Fill::Slots(id) => {
                let Work::Slots { columns, .. } = &mut tasks[id] else { unreachable!() };
                // The layout places the slot columns in side order.
                columns.push(dst.as_chunks_mut::<4>().0);
            }
        }
        rest = tail;
        at = o + len;
    }
    let weight = |t: &Work<'_>| match t {
        Work::Copy(_, bytes) => bytes.len(),
        Work::Tiles(_, records, ..) => std::mem::size_of_val(*records),
        Work::Slots { rows, .. } => std::mem::size_of_val(*rows),
    };
    pack_columns(tasks, threads, weight, |_, task| match task {
        Work::Copy(dst, src) => dst.copy_from_slice(src),
        Work::Tiles(dst, records, w, TILE_WORDS) => pack_word::<TILE_WORDS>(dst, records, *w),
        Work::Tiles(dst, records, w, _) => pack_word::<CROSS_WORDS>(dst, records, *w),
        Work::Slots { rows, width, columns } => pack_slots(rows, *width, columns),
    });
    ref_index
}

/// What an assembly is laid out from: the root's shape and structure, and
/// the forms its kernels take on the device.
struct Setup {
    /// The size of the root's scalar.
    ts: usize,
    wide: Wide,
    route: Values,
    shape: DeviceShape,
    st: DeviceStructure,
    /// Per entity table its slots, per cross array its slots, per constraint
    /// its instances.
    slots: Vec<usize>,
    cross_slots: Vec<usize>,
    counts: Vec<usize>,
    geometry: Vec<Vec<u32>>,
    elive: Vec<Vec<Vec<u32>>>,
    xlive: Vec<Vec<Vec<u32>>>,
    cross_chunk: usize,
    heavy: HeavySums,
    at_once: usize,
}

impl Setup {
    fn new<T>(
        arch: &arael_gpu::Arch, root: &dyn DeviceRoot<T>, threads: usize, wide: Wide, structure: Option<DeviceStructure>, forms: AssemblyForms,
    ) -> Self {
        let ts = core::mem::size_of::<T>();
        assert!(ts == 4 || ts == 8, "the device assembly takes an f32 or an f64 model");
        let cross_chunk = forms.cross_chunk.unwrap_or_else(|| cross_chunk_on(arch));
        assert!((1..=ENTRY_CHUNK as usize).contains(&cross_chunk), "a cross kernel's thread sums 1 to {ENTRY_CHUNK} entries, not {cross_chunk}");
        let route = Values::of(ts, wide);
        let heavy = forms.heavy.unwrap_or_else(|| heavy_sums_on(arch, route));
        let at_once = forms.warps_at_once.unwrap_or_else(|| warps_at_once(arch));
        if let HeavySums::Blocks(n) = heavy {
            let w = WARP as u32;
            assert!(n % w == 0 && (w..=THREADS).contains(&n), "an entity block takes a multiple of {w} threads up to {THREADS}, not {n}");
        }
        let shape = root.device_shape();
        let st = structure.unwrap_or_else(|| walk_structure(root, &shape, &root.device_walks(), (threads, WALK_MIN)));
        let slots = shape.entities.iter().zip(&st.idx).map(|(&n, ix)| ix.len() / n.max(1)).collect();
        let counts = shape.constraints.iter().zip(&st.rows).map(|(k, r)| r.len() / k.words()).collect();
        let mut cross_slots = vec![0usize; shape.crosses];
        for (c, k) in shape.constraints.iter().enumerate() {
            for (p, &(_, _, x)) in k.pairs.iter().enumerate() {
                if let Some(m) = word(&st.rows[c], k.words(), k.sides.len() + p).max() {
                    cross_slots[x] = cross_slots[x].max(m as usize + 1);
                }
            }
        }
        let live = live_params(&shape, &st);
        let (geometry, elive, xlive) = (record_geometry(&shape, &live), side_entries(&shape, &live), cross_entries(&shape, &live));
        Setup { ts, wide, route, shape, st, slots, cross_slots, counts, geometry, elive, xlive, cross_chunk, heavy, at_once }
    }
}

impl<T: crate::utils::Float + 'static, D: Device> DeviceAssembly<T, D> {
    /// Lay `root` out on `dev` against the tiled pattern `pattern` (its
    /// tiles looked up on up to `threads` threads), its sums in `wide`,
    /// compile its kernels, and upload its structure and values from
    /// `staging`. `structure` is the root's structure when the caller has
    /// walked it already ([`structure_of`]), else it is walked here. The
    /// model's working copies must be current (its guards, fixed values and
    /// references are read). `forms` sets the kernel forms that depend on
    /// the device, the device's own where `None`.
    ///
    /// # Panics
    ///
    /// On a cross chunk not 1 to [`ENTRY_CHUNK`], or a [`HeavySums::Blocks`]
    /// size not a multiple of 32 from 32 to 256.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        dev: &Arc<D>,
        root: &dyn DeviceRoot<T>,
        pattern: &arael_faer::bsc::SymbolicSparseBlockColMat<arael_faer::SparseIndex>,
        threads: usize,
        wide: Wide,
        staging: Staging,
        structure: Option<DeviceStructure>,
        forms: AssemblyForms,
    ) -> Result<Self, GpuError> {
        Self::with_lent_records(dev, root, pattern, threads, wide, staging, &mut { structure }, forms, LentRecords::default(), &mut || Ok(None))
    }

    /// [`new`](Self::new) with room in the records' place for what it is
    /// `lent` to after each assembly ([`record_storage`](Self::record_storage)).
    /// When the device has no memory for the block, `less` may free some and
    /// give a smaller room to try once more with; after an error that it has
    /// none, `structure` is the root's.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn with_lent_records(
        dev: &Arc<D>,
        root: &dyn DeviceRoot<T>,
        pattern: &arael_faer::bsc::SymbolicSparseBlockColMat<arael_faer::SparseIndex>,
        threads: usize,
        wide: Wide,
        staging: Staging,
        structure: &mut Option<DeviceStructure>,
        forms: AssemblyForms,
        mut lent: LentRecords,
        less: &mut dyn FnMut() -> Result<Option<LentRecords>, GpuError>,
    ) -> Result<Self, GpuError> {
        let s = Setup::new(dev.arch(), root, threads, wide, structure.take(), forms);
        let mut t = tiles(&s.shape, &s.st, &s.slots, &s.cross_slots, &Resolver::new(pattern), (threads, TILES_MIN));
        let owners = all_tile_owners(&t, pattern.nblocks(), (threads, PAR_MIN));
        // the image on the host; the block's layout follows from its contents
        let whole = Layout::new(columns(&s.shape, &s.slots, &s.cross_slots, &s.counts, &s.geometry, s.ts, s.route));
        let mut view = View::new(Vec::new(), &s.shape, s.slots.clone(), s.cross_slots.clone(), s.counts.clone(), (&s.elive, &s.xlive), (s.heavy, s.at_once));
        let split = view.split(&s.shape);
        let scratch = split.2 * s.route.bytes();
        let kernels = Self::kernels(dev, root, &s, &whole.defines(), split)?;
        // the structure: the structure columns, copied once
        let mut host = HostBuf::new(&**dev, staging, whole.structure_bytes)?;
        let image = host.bytes_mut(&**dev)?;
        let grouping = groups(image, &whole, &s.shape, &s.st, &owners, (threads, PAR_MIN, SPLIT_PASSES));
        let zero_h = stores(&s.shape, &Starts::of(image, &whole, &s.shape), &mut t, pattern.nblocks());
        let pack = packing_threads(threads, whole.structure_bytes);
        let ref_index = write_structure(image, &whole.index(), &s.shape, &s.st, &s.slots, &t, (&s.elive, &s.xlive, &s.geometry), (pack, PAR_MIN));
        let (packed, copies) = match forms.index_rules {
            Some(false) => (whole.clone(), vec![(0..whole.structure_bytes, 0)]),
            _ => whole.packed(image, pack),
        };
        let place = |lent: LentRecords| {
            let mut layout = packed.clone();
            layout.reserve(lent.bytes())?;
            let bytes = layout.bytes.checked_add(scratch).ok_or_else(|| GpuError::Limit("assembly scratch size overflow".into()))?;
            dev.alloc(bytes).map(|block| (layout, block))
        };
        let mut placed = place(lent);
        if matches!(placed, Err(GpuError::Memory(_))) {
            match less() {
                Ok(Some(smaller)) => {
                    lent = smaller;
                    placed = place(lent);
                }
                Ok(None) => {}
                Err(e) => placed = Err(e),
            }
        }
        let (layout, mut block) = match placed {
            Err(e) => {
                *structure = Some(s.st);
                return Err(e);
            }
            Ok(placed) => placed,
        };
        for (range, at) in copies {
            host.upload(&**dev, &mut block, at, range)?;
        }
        drop(host);
        view.table = layout.table.clone();
        let (slot, scratch_at, staged) = (layout.slots(), layout.bytes, HostBuf::new(&**dev, staging, layout.host_bytes - layout.structure_bytes)?);
        let asm = DeviceAssembly {
            dev: dev.clone(),
            wide,
            route: s.route,
            shape: s.shape,
            slots: s.slots,
            rows: s.counts,
            places: Places::default(),
            views: vec![view],
            couplings: None,
            cross_chunk: s.cross_chunk,
            geometry: s.geometry,
            nh: pattern.val_count(),
            zero_h,
            ref_index,
            keep: s.st.keep,
            parts: s.st.parts,
            offset: layout.index(),
            slot,
            scratch_at,
            layout,
            block,
            staged,
            kernels,
            generation: 0,
            leaf_bits: 53,
            _t: core::marker::PhantomData,
        };
        // the structure's working copies, released off this thread
        arael_faer::pool::drop_later((s.st.idx, s.st.rows, t, owners, grouping));
        asm.ready(root, lent)
    }

    /// The assembly described to the device ([`Device::describe`]), with the
    /// values of `root`.
    fn ready(mut self, root: &dyn DeviceRoot<T>, lent: LentRecords) -> Result<Self, GpuError> {
        self.dev.describe(&self.block, "image", &|| self.sections(lent));
        self.refresh(root)?;
        Ok(self)
    }

    /// The kernels of `root` on `dev`, `columns` the `#define`s of the
    /// layout table's slots; `split`: whether a side and whether a pair sums
    /// in parts, and the values of the parts' sums ([`View::split`]).
    fn kernels(dev: &Arc<D>, root: &dyn DeviceRoot<T>, s: &Setup, columns: &str, split: (bool, bool, usize)) -> Result<Kernels<D::Kernel>, GpuError> {
        let (shape, (split_sides, split_crosses, _)) = (&s.shape, split);
        let scalar = if s.ts == 8 { "double" } else { "float" };
        let defines = format!("{}#define SCALAR {scalar}\n#define CROSS_CHUNK {}u\n{columns}", s.route.defines(), s.cross_chunk);
        let kinds = reference_kinds(&shape.references);
        // the scalars of the values an accepted step is added to: the
        // root's, the wide one
        let moves = [false, true].map(|wide| shape.references.iter().any(|rf| matches!(rf.kind, ReferenceKind::Value(_)) && rf.wide == wide));
        let mut sources = vec![WIDE, arael_gpu::ASSEMBLY];
        sources.extend(kinds.iter().map(|(_, k)| k.source));
        sources.push(root.device_cpp());
        if let Some(dir) = std::env::var_os(KERNEL_DUMP_VAR) {
            dump_unit(dir.as_ref(), root.device_name(), &dev.arch().target, s.wide, &dev.unit(&sources.join("\n"), &defines))?;
        }
        // every entry point in one lookup of the source, in the order the
        // kernels take them below
        let mut entries: Vec<String> = ["k_gather_params", "k_zero_wide", "k_zero_values", "k_zero_steps"].map(String::from).to_vec();
        for (_, k) in &kinds {
            entries.extend([Some(k.values), Some(k.derivatives), k.advance].into_iter().flatten().map(String::from));
        }
        entries.extend(["k_value_advance", "k_wide_value_advance"].into_iter().zip(moves).filter(|m| m.1).map(|m| m.0.to_string()));
        for (c, k) in shape.constraints.iter().enumerate() {
            entries.extend(["gh", "csum", "cost"].map(|e| format!("__dk{c}_{e}")));
            entries.extend((0..k.sides.len()).map(|i| format!("__dk{c}_r{i}")));
            entries.extend((0..k.sides.len()).map(|i| format!("__dk{c}_rb{i}")));
            entries.extend((0..k.sides.len()).map(|i| format!("__dk{c}_rw{i}")));
            entries.extend((0..k.pairs.len()).map(|p| format!("__dk{c}_x{p}")));
            entries.extend((0..k.pairs.len()).map(|p| format!("__dk{c}_xw{p}")));
        }
        if split_sides {
            entries.extend(["k_entity_parts", "k_entity_finish"].map(String::from));
        }
        if split_crosses {
            entries.extend(["k_cross_parts", "k_cross_finish"].map(String::from));
        }
        let entries: Vec<&str> = entries.iter().map(String::as_str).collect();
        let mut compiled = dev.compile_static(&sources, &defines, &entries)?.into_iter();
        let mut k = || compiled.next().expect("a kernel per entry point");
        Ok(Kernels {
            gather: k(),
            zero: k(),
            zero_values: k(),
            zero_steps: k(),
            references: kinds
                .iter()
                .map(|(of, s)| (*of, ReferenceKernels { values: k(), derivatives: k(), advance: s.advance.map(|_| k()) }))
                .collect(),
            value_advance: moves.map(|m| m.then(&mut k)),
            constraints: shape
                .constraints
                .iter()
                .map(|c| ConstraintKernels {
                    gh: k(),
                    csum: k(),
                    cost: k(),
                    sides: c.sides.iter().map(|_| k()).collect(),
                    side_blocks: c.sides.iter().map(|_| k()).collect(),
                    side_warps: c.sides.iter().map(|_| k()).collect(),
                    pairs: c.pairs.iter().map(|_| k()).collect(),
                    pair_warps: c.pairs.iter().map(|_| k()).collect(),
                })
                .collect(),
            split: (split_sides || split_crosses).then(|| {
                let (sides, crosses) = (split_sides.then(|| (k(), k())), split_crosses.then(|| (k(), k())));
                SplitKernels { sides, crosses, bytes: split.2 * s.route.bytes() }
            }),
        })
    }

    /// The records' place, for what it was laid out for
    /// ([`LentRecords`]). The records are dead after assembly. A new
    /// assembly rewrites them before any sums, even after a failed
    /// reduction or graph replay.
    pub(crate) fn record_storage(&self) -> (&D::Block, std::ops::Range<usize>) {
        (&self.block, self.layout.records_at..self.layout.bytes)
    }

    /// Read the model's values again (the entities' fixed values,
    /// references and data, the root's data, the instances' data), which a
    /// solve may have been handed changed, and upload them. The structure,
    /// the block and its layout stay, so graphs recorded against it stay
    /// valid. The model's working copies must be current; a model of
    /// another structure panics (the session's structure is rebuilt by
    /// `LmSession::invalidate`).
    pub fn refresh(&mut self, root: &dyn DeviceRoot<T>) -> Result<(), GpuError> {
        let _scope = Scope::new(&*self.dev, "image");
        let base = self.layout.structure_bytes;
        let at = |name: &str| self.offset[name] - base;
        let n_ent = self.shape.entities.len();
        let cols = ValueColumns {
            fixed: (0..n_ent).map(|e| (at(&format!("E{e}_FIXED")), self.shape.entities[e], self.slots[e])).collect(),
            data: (0..n_ent).map(|e| (at(&format!("E{e}_DATA")), self.shape.entity_data[e])).collect(),
            refr: self
                .shape
                .references
                .iter()
                .enumerate()
                .map(|(r, rf)| (at(&format!("R{r}_REFR")), rf.reference_len(), rf.entity, rf.scalar(self.route)))
                .collect(),
            root: (at("ROOT"), self.shape.root_data),
            inst: self
                .shape
                .constraints
                .iter()
                .enumerate()
                .map(|(c, k)| {
                    let columns = |kind: &str, n: usize| (0..n).map(|j| at(&format!("C{c}_{kind}{j}"))).collect();
                    (columns("D", k.data), columns("DW", k.wide_data), self.rows[c])
                })
                .collect(),
            wide: self.wide,
        };
        let len = self.layout.host_bytes - base;
        let bytes = arael_faer::pool::SharedMut(self.staged.bytes_mut(&*self.dev)?[..len].as_mut_ptr());
        // SAFETY: the buffer is borrowed by `bytes` until the walks are
        // done; the root's data goes first, alone, then every part of the
        // structure to one writer.
        let writer = |part| unsafe { DeviceWriter::new(bytes, len, &cols, &self.places, &self.keep, part) };
        let mut w = writer(None);
        root.device_root_data(&mut w);
        let mut parts: Vec<(&WalkPart, u32)> = self.parts.parts.iter().map(|p| (p, 53)).collect();
        over_root(root, self.parts.threads, &mut parts, |root, (part, bits)| {
            let mut w = writer(Some(*part));
            root.device_values(part.walk, part.units, &mut w);
            *bits = w.bits;
        });
        self.leaf_bits = parts.iter().map(|&(_, bits)| bits).fold(w.bits, u32::min);
        self.staged.upload(&*self.dev, &mut self.block, base, 0..len)
    }

    /// The block's sections, for the tools that inspect a device's work
    /// ([`Device::describe`]): every column with its group (`structure`:
    /// written once; `values`: rewritten per solve; `computed`: written by
    /// the kernels), stored type and meaning.
    fn sections(&self, lent: LentRecords) -> Vec<Section> {
        let l = &self.layout;
        let (f, w) = (if core::mem::size_of::<T>() == 4 { "f32" } else { "f64" }, self.wide.name());
        let mut v = Vec::with_capacity(l.columns.len());
        for (k, (c, &at)) in l.columns.iter().zip(&l.offsets).enumerate() {
            let group = if k < l.groups[0] {
                "structure"
            } else if k < l.groups[1] {
                "values"
            } else {
                "computed"
            };
            // what the block does not hold is no section of it
            let bytes = l.stored_bytes(k);
            if bytes == 0 && c.len > 0 {
                continue;
            }
            let number = |name: &str| name[1..].split('_').next().and_then(|n| n.parse::<usize>().ok());
            let (ty, role, doc): (&str, &str, &str) = match (c.name.as_bytes()[0], kind(&c.name)) {
                (b'E', "IDX") => ("u32", "", "per entity parameter: its global index in x, FIXED when not optimized"),
                (b'E', "TILE") => ("u32", "", "per entity: where its diagonal tile starts in H's values"),
                (b'E' | b'X', "TILE_SW") => ("u32", "", "per tile: its stride, with TILE_STORE when its kernel stores it"),
                (b'E', "TILE_AT") => ("u32", "", "per entity: its first live index"),
                (b'E', "FIXED") => (f, "F", "per entity parameter: its value where fixed (zero, no step, where a reference holds the value)"),
                (b'E', "DATA") => (f, "F", "per entity: the record of its data the constraints read (W values first, then F values)"),
                (b'E', "EV") => (f, "F", "per entity parameter: its value at the current x, gathered"),
                (b'R', "AT") => ("u32", "", "per entity: where the referenced field's step starts among its parameters"),
                (b'R', "REFR") => (number(&c.name).map_or(w, |r| self.shape.references[r].scalar(self.route).ty()), "", "per entity: the referenced field's reference (rotation, quaternion or value)"),
                (b'R', "VAL") => (f, "F", "per entity: the referenced field's composed values"),
                (b'R', "VALW") => (w, "W", "per entity: the referenced field's composed values in the wide scalar"),
                (b'R', "DER") => (number(&c.name).map_or(f, |r| self.shape.references[r].derivative_scalar(self.route).ty()), "", "per entity: the composed values' derivatives by the step"),
                (b'X', "TILE") => ("u32", "", "per cross block: where its tile starts in H's values"),
                (b'C', "S") => ("u32", "", "per instance: this side's entity slot"),
                (b'C', "OFF") => ("u32", "", "per entity slot of this side: where its instances start in INST"),
                (b'C', "INST") => ("u32", "", "the instances grouped by this side's entity"),
                (b'C', "XOFF") => ("u32", "", "per cross tile slot: where its instances start in XINST"),
                (b'C', "XINST") => ("u32", "", "the instances grouped by this pair's cross tile"),
                (b'C', "XLIVE") => ("u32", "", "per pair: its cross tiles' entries some slot writes, i | j << 16 (parameters live in some entity of each side)"),
                (b'C', "ELIVE") => ("u32", "", "per side: its entities' tile and gradient entries some slot writes (parameters live in some entity)"),
                (b'C', "D") => (f, "F", "per instance: one datum of the constraint"),
                (b'C', "DW") => (w, "W", "per instance: one datum of the constraint in the wide scalar"),
                (b'C', "REC") => (f, "F", "per instance: its record, the residual rows and each side's partials up to its last parameter live in some entity (RGEO); then a tail of the widest entity's partials"),
                (b'C', "RGEO") => ("u32", "", "the record's geometry: the values of a row, then per side the offset of its partials in a row and their count"),
                (b'C', "PART") => ("bytes", "CACC", "per block of 256 instances: its part of the cost, in the root's CACC (V, or W with cost_f64 or wide_sums), an 8-byte slot each"),
                (b'R', "ROOT") => (f, "F", "the root's record of data the constraints read (W values first, then F values)"),
                _ if c.elem == 4 && group == "structure" => ("u32", "", "structure words"),
                _ => ("bytes", "", ""),
            };
            // a record of F values counts by its values
            let ts = core::mem::size_of::<T>();
            let elem = if role == "F" && c.elem > ts { ts } else { c.elem };
            let mut doc = doc.to_string();
            if l.forms[k].0 == Form::Steps {
                doc.push_str("; sorted, so per 32 values the first and a bit for each that is one more than the value before it");
            }
            let also: Vec<&str> = (k + 1..l.groups[0]).filter(|&j| l.forms[j].1 == k).map(|j| l.columns[j].name.as_str()).collect();
            if !also.is_empty() {
                doc.push_str(&format!("; also {}, with the same values", also.join(", ")));
            }
            v.push(Section::new(c.name.clone(), at, bytes, elem, ty).role(role).group(group).doc(&doc));
        }
        v.extend(self.coupling_sections(lent));
        v.sort_unstable_by_key(|s| s.at);
        if lent.bytes() != 0 && self.couplings.is_none() {
            // Describe only the additional bytes as a section. Counting
            // the overlapping prefix again would overstate live memory.
            let end = v.last().map_or(l.records_at, |s| (s.at + s.bytes).max(l.records_at));
            if let Some(first) = v.iter_mut().find(|s| s.at == l.records_at) {
                for (what, bytes) in [("Schur W reuses", lent.w), ("then the factor reuses", lent.factor)] {
                    if bytes != 0 {
                        first.doc.push_str(&format!("; {what} {bytes} bytes starting here after assembly"));
                    }
                }
            }
            let tail = (l.records_at + lent.bytes()).saturating_sub(end);
            if tail > 0 {
                v.push(Section::new("lent_tail", end, tail, 1, "bytes")
                    .group("computed").doc("extra space for Schur W or the factor beyond the records"));
            }
        }
        if let Some(split) = &self.kernels.split {
            v.push(
                Section::new("split_partials", self.scratch_at, split.bytes, self.route.bytes(), self.route.ty())
                    .role("V")
                    .group("computed")
                    .doc("stripe sums per live entry of a split side or cross pair, reused across them"),
            );
        }
        v
    }

    /// A counter of the block's layout: it changes whenever the block or its
    /// offsets change. A captured graph of the launches replays only under
    /// the generation it was captured in.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// The fewest significand bits of the model's leaves at the last
    /// refresh ([`DeviceLeaf::BITS`]): below the root scalar's, a leaf of a
    /// narrower type, whose rows the host computes in that type while the
    /// device computes every row in the root's.
    pub fn leaf_bits(&self) -> u32 {
        self.leaf_bits
    }

    /// The scalar of the cost and the references.
    pub fn wide(&self) -> Wide {
        self.wide
    }

    /// The scalar of the parameters, H and the gradient: the root's, as the
    /// host keeps them (f32 for an f32 root, else [`wide`](Self::wide)).
    pub fn values(&self) -> Values {
        self.route
    }

    /// A column of the block as a kernel argument.
    fn col(&self, name: &str) -> Arg<'_, D::Block> {
        Arg::Block(&self.block, self.offset[name])
    }

    /// A column of `view` as a kernel argument, and an index column's word
    /// of the layout table, for a kernel that takes its columns as
    /// arguments.
    fn view_col(&self, view: &View, name: &str) -> Arg<'_, D::Block> {
        Arg::Block(&self.block, view.table[self.slot[name]] as usize)
    }

    fn view_word(&self, view: &View, name: &str) -> Arg<'_, D::Block> {
        Arg::Bits(view.table[self.slot[name]])
    }

    fn run(&self, kernel: &D::Kernel, n: usize, args: &[Arg<'_, D::Block>]) -> Result<(), GpuError> {
        if n == 0 {
            return Ok(());
        }
        self.dev.launch(kernel, launch_n(n), args)
    }

    fn zero(&self, t: Target<'_, D::Block>, n: usize) -> Result<(), GpuError> {
        self.run(&self.kernels.zero, n, &[Arg::Block(t.0, t.1), Arg::U32(n as u32)])
    }

    /// `n` values of H or the gradient zeroed, in [`values`](Self::values).
    fn zero_values(&self, t: Target<'_, D::Block>, n: usize) -> Result<(), GpuError> {
        self.run(&self.kernels.zero_values, n.div_ceil(4), &[Arg::Block(t.0, t.1), Arg::U32(n as u32)])
    }

    /// H's values (`nh` of them, the pattern's) zeroed, unless every block
    /// of H is a tile its kernel stores ([`stores`]).
    fn zero_h(&self, h: Target<'_, D::Block>, nh: usize) -> Result<(), GpuError> {
        assert_eq!(nh, self.nh, "an H of {nh} values, the assembly laid out against {}", self.nh);
        if self.zero_h { self.zero_values(h, nh) } else { Ok(()) }
    }

    /// The entities' parameter values and the referenced fields' values at
    /// the parameters `x`; with `derivatives`, their derivatives too.
    fn gather(&self, x: Target<'_, D::Block>, derivatives: bool) -> Result<(), GpuError> {
        let _scope = Scope::new(&*self.dev, "gather");
        for (e, &n) in self.shape.entities.iter().enumerate() {
            let len = n * self.slots[e];
            let args = [Arg::Block(x.0, x.1), self.col(&format!("E{e}_IDX")), self.col(&format!("E{e}_FIXED")), self.col(&format!("E{e}_EV")), Arg::U32(len as u32)];
            self.run(&self.kernels.gather, len, &args)?;
        }
        for (r, rf) in self.shape.references.iter().enumerate() {
            let Some(k) = self.kernels.reference(rf) else { continue };
            let (e, s) = (rf.entity, self.slots[rf.entity]);
            let (refr, ev, at, valw, val) =
                (self.col(&format!("R{r}_REFR")), self.col(&format!("E{e}_EV")), self.col(&format!("R{r}_AT")), self.col(&format!("R{r}_VALW")), self.col(&format!("R{r}_VAL")));
            if derivatives {
                let args = [refr, ev, at, valw, val, self.col(&format!("R{r}_DER")), Arg::U32(s as u32)];
                self.run(&k.derivatives, s, &args)?;
            } else {
                self.run(&k.values, s, &[refr, ev, at, valw, val, Arg::U32(s as u32)])?;
            }
        }
        Ok(())
    }

    /// The gradient (`ng` values at `g`), the pattern's tile values (`nh`
    /// at `h`, every one written: zeroed first unless every block is a tile
    /// its kernel stores) and the cost (one value at `cost`) at the
    /// parameters `x`, the gradient and the cost zeroed first: the
    /// parameters, the gradient and H in
    /// [`values`](Self::values), the cost in [`wide`](Self::wide); nothing
    /// read back.
    pub fn assemble_at(
        &self,
        x: Target<'_, D::Block>,
        g: Target<'_, D::Block>,
        ng: usize,
        h: Target<'_, D::Block>,
        nh: usize,
        cost: Target<'_, D::Block>,
    ) -> Result<(), GpuError> {
        let _scope = Scope::new(&*self.dev, "assemble");
        {
            let _scope = Scope::new(&*self.dev, "zero");
            self.zero_values(g, ng)?;
            self.zero_h(h, nh)?;
            self.zero(cost, 1)?;
        }
        self.gather(x, true)?;
        let _constraints = Scope::new(&*self.dev, "constraints");
        self.views.iter().try_for_each(|view| self.sum_view(view, g, h, cost))
    }

    /// The instances of `view` at the last gathered parameters: their sums
    /// added to the gradient at `g` and the cost at `cost`, and added to or
    /// stored in H's tiles at `h`.
    fn sum_view(&self, view: &View, g: Target<'_, D::Block>, h: Target<'_, D::Block>, cost: Target<'_, D::Block>) -> Result<(), GpuError> {
        for (c, &n) in view.counts.iter().enumerate().filter(|(_, n)| **n > 0) {
            self.records(view, c)?;
            let args = [Arg::Block(&self.block, 0), view.arg(), Arg::Block(cost.0, cost.1), Arg::U32(parts(n) as u32)];
            self.dev.launch(&self.kernels.constraints[c].csum, Launch::linear(THREADS, THREADS), &args)?;
            self.side_sums(view, c, g, h)?;
            self.pair_sums(view, c, h)?;
        }
        Ok(())
    }

    /// The records of constraint `c`'s instances in `view`, and the parts of
    /// their cost.
    fn records(&self, view: &View, c: usize) -> Result<(), GpuError> {
        let n = view.counts[c];
        self.run(&self.kernels.constraints[c].gh, n, &[Arg::Block(&self.block, 0), view.arg(), Arg::U32(n as u32)])
    }

    /// The row stride of constraint `c`'s records and, per side, where its
    /// partials are in a row ([`record_geometry`]).
    fn strides<'a>(&'a self, c: usize) -> (Arg<'a, D::Block>, impl Fn(usize) -> Arg<'a, D::Block>) {
        let geo = &self.geometry[c];
        (Arg::U32(geo[0]), |i: usize| Arg::U32(geo[1 + 2 * i]))
    }

    /// Constraint `c`'s records summed per side: its entities' tiles in H at
    /// `h` and their gradients at `g` ([`side_sum`]).
    fn side_sums(&self, view: &View, c: usize, g: Target<'_, D::Block>, h: Target<'_, D::Block>) -> Result<(), GpuError> {
        let (b, l, h, g) = (Arg::Block(&self.block, 0), view.arg(), Arg::Block(h.0, h.1), Arg::Block(g.0, g.1));
        let (k, shape, (stride, offset)) = (&self.kernels.constraints[c], &self.shape.constraints[c], self.strides(c));
        let side_kernels = k.sides.iter().zip(&k.side_blocks).zip(&k.side_warps);
        for (i, ((&e, ((kr, kb), kw)), &(live, sum))) in shape.sides.iter().zip(side_kernels).zip(&view.side_sums[c]).enumerate() {
            let (np, se) = (self.shape.entities[e], view.slots[e]);
            let (slots, nlive) = (Arg::U32(se as u32), Arg::U32(live as u32));
            let args = [b, l, h, g, stride, offset(i), slots, nlive];
            let warps = || se * live.div_ceil(ENTRY_CHUNK as usize);
            match sum {
                SideSum::Threads => self.run(kr, se * live, &args)?,
                SideSum::Blocks { threads } => {
                    let block = [b, l, h, g, stride, offset(i), slots, Arg::U32(threads)];
                    self.dev.launch(kb, Launch::linear((se as u32) * threads, threads), &block)?
                }
                SideSum::Skip => {}
                SideSum::Warps => self.run(kw, warps() * WARP, &args)?,
                SideSum::Split { parts } => {
                    let split = self.kernels.split.as_ref().and_then(|s| s.sides.as_ref()).expect("split side kernels");
                    let scratch = Arg::Block(&self.block, self.scratch_at);
                    let (width, rows, stripes) = (Arg::U32(np as u32), Arg::U32(shape.rows as u32), Arg::U32(parts as u32));
                    let rec = self.view_col(view, &format!("C{c}_REC"));
                    let off = self.view_word(view, &format!("C{c}_OFF{i}"));
                    let inst = self.view_word(view, &format!("C{c}_INST{i}"));
                    let entries = self.view_col(view, &format!("C{c}_ELIVE{i}"));
                    let idx = self.view_col(view, &format!("E{e}_IDX"));
                    let [tile, tile_sw, tile_at] = TILE_COLUMNS.map(|t| self.view_word(view, &format!("E{e}_{t}")));
                    let first = [b, rec, off, inst, entries, scratch, width, rows, stride, offset(i), slots, nlive, stripes];
                    let last = [b, scratch, off, idx, tile, tile_sw, tile_at, entries, h, g, width, slots, nlive, stripes];
                    self.run(&split.0, warps() * parts * WARP, &first)?;
                    self.run(&split.1, se * live * WARP, &last)?;
                }
            }
        }
        Ok(())
    }

    /// Constraint `c`'s records summed per pair: its cross tiles in H at `h`
    /// ([`cross_sum`]), a thread per slot and chunk of live entries, or for
    /// cross slots of many instances a warp per slot and chunk, split where
    /// those leave the device idle.
    fn pair_sums(&self, view: &View, c: usize, h: Target<'_, D::Block>) -> Result<(), GpuError> {
        let (b, l, h) = (Arg::Block(&self.block, 0), view.arg(), Arg::Block(h.0, h.1));
        let (k, shape, (stride, offset)) = (&self.kernels.constraints[c], &self.shape.constraints[c], self.strides(c));
        let pair_kernels = k.pairs.iter().zip(&k.pair_warps);
        for (p, ((&(i, j, x), (kx, kxw)), &(live, sum))) in shape.pairs.iter().zip(pair_kernels).zip(&view.cross_sums[c]).enumerate() {
            let sx = view.cross_slots[x];
            let (slots, nlive) = (Arg::U32(sx as u32), Arg::U32(live as u32));
            let args = [b, l, h, stride, offset(i), offset(j), slots, nlive];
            let warps = || sx * live.div_ceil(ENTRY_CHUNK as usize);
            match sum {
                CrossSum::Threads => self.run(kx, sx * live.div_ceil(self.cross_chunk), &args)?,
                CrossSum::Warps => self.run(kxw, warps() * WARP, &args)?,
                CrossSum::Split { parts } => {
                    let split = self.kernels.split.as_ref().and_then(|s| s.crosses.as_ref()).expect("split cross kernels");
                    let scratch = Arg::Block(&self.block, self.scratch_at);
                    let (ea, eb) = (shape.sides[i], shape.sides[j]);
                    let (na, nb) = (Arg::U32(self.shape.entities[ea] as u32), Arg::U32(self.shape.entities[eb] as u32));
                    let (rows, stripes) = (Arg::U32(shape.rows as u32), Arg::U32(parts as u32));
                    let rec = self.view_col(view, &format!("C{c}_REC"));
                    let off = self.view_word(view, &format!("C{c}_XOFF{p}"));
                    let inst = self.view_word(view, &format!("C{c}_XINST{p}"));
                    let (slot_a, slot_b) = (self.view_word(view, &format!("C{c}_S{i}")), self.view_word(view, &format!("C{c}_S{j}")));
                    let (idx_a, first_a) = (self.view_col(view, &format!("E{ea}_IDX")), self.view_word(view, &format!("E{ea}_TILE_AT")));
                    let (idx_b, first_b) = (self.view_col(view, &format!("E{eb}_IDX")), self.view_word(view, &format!("E{eb}_TILE_AT")));
                    let [tile, tile_sw] = CROSS_COLUMNS.map(|t| self.view_word(view, &format!("X{x}_{t}")));
                    let entries = self.view_col(view, &format!("C{c}_XLIVE{p}"));
                    let first = [b, rec, off, inst, slot_a, slot_b, first_a, first_b, entries, scratch, na, nb, rows, stride, offset(i), offset(j), slots, nlive, stripes];
                    let last = [b, scratch, off, inst, slot_a, slot_b, idx_a, first_a, idx_b, first_b, tile, tile_sw, entries, h, na, nb, slots, nlive, stripes];
                    self.run(&split.0, warps() * parts * WARP, &first)?;
                    self.run(&split.1, sx * live * WARP, &last)?;
                }
            }
        }
        Ok(())
    }

    /// The cost (one value at `cost`) at the parameters `x`, zeroed first;
    /// the referenced fields' derivatives are not computed. Nothing read back.
    pub fn cost_at(&self, x: Target<'_, D::Block>, cost: Target<'_, D::Block>) -> Result<(), GpuError> {
        let _scope = Scope::new(&*self.dev, "cost");
        self.zero(cost, 1)?;
        self.gather(x, false)?;
        let _constraints = Scope::new(&*self.dev, "constraints");
        let (b, cost) = (Arg::Block(&self.block, 0), Arg::Block(cost.0, cost.1));
        for view in &self.views {
            for (k, &n) in self.kernels.constraints.iter().zip(&view.counts).filter(|(_, n)| **n > 0) {
                self.run(&k.cost, n, &[b, view.arg(), Arg::U32(n as u32)])?;
                self.dev.launch(&k.csum, Launch::linear(THREADS, THREADS), &[b, view.arg(), cost, Arg::U32(parts(n) as u32)])?;
            }
        }
        Ok(())
    }

    /// The referenced fields' steps of the parameters `x` zeroed, as
    /// re-centring after [`advance`](Self::advance) leaves them.
    pub fn zero_steps(&self, x: Target<'_, D::Block>) -> Result<(), GpuError> {
        for (r, rf) in self.shape.references.iter().enumerate().filter(|(_, rf)| rf.recentres()) {
            let (e, s) = (rf.entity, self.slots[rf.entity]);
            let args = [
                Arg::Block(x.0, x.1),
                self.col(&format!("E{e}_IDX")),
                self.col(&format!("R{r}_AT")),
                Arg::U32(rf.kind.step_len() as u32),
                Arg::U32(s as u32),
            ];
            self.run(&self.kernels.zero_steps, s, &args)?;
        }
        Ok(())
    }

    /// The references moved by the steps of the last gathered `x` (an
    /// accepted step's), as the model's `advance_params` moves its own.
    pub fn advance(&self) -> Result<(), GpuError> {
        for (r, rf) in self.shape.references.iter().enumerate().filter(|(_, rf)| rf.recentres()) {
            let (e, s) = (rf.entity, self.slots[rf.entity]);
            let (refr, ev, at, n) = (self.col(&format!("R{r}_REFR")), self.col(&format!("E{e}_EV")), self.col(&format!("R{r}_AT")), Arg::U32(s as u32));
            match self.kernels.reference(rf).and_then(|k| k.advance.as_ref()) {
                Some(advance) => self.run(advance, s, &[refr, ev, at, n])?,
                None => {
                    let advance = self.kernels.value_advance[usize::from(rf.wide)].as_ref().expect("the kernel of a reference that is a value");
                    self.run(advance, s, &[refr, ev, at, Arg::U32(rf.reference_len() as u32), n])?
                }
            }
        }
        Ok(())
    }

    /// Reference restoration looks up model fields by their public indices.
    pub(crate) fn restore_public_indices(&mut self, layout: &arael_faer::schur::GroupedLayout) {
        for index in self.ref_index.iter_mut().flatten() {
            if *index != FIXED {
                *index = layout.to_public()[*index as usize];
            }
        }
    }

    /// Write the device's references into the model's optimized referenced
    /// fields ([`DeviceRoot::device_restore`]), one read per field.
    pub fn restore(&self, root: &mut dyn DeviceRoot<T>) -> Result<(), GpuError> {
        let mut refr: Vec<Vec<f64>> = Vec::new();
        for (r, rf) in self.shape.references.iter().enumerate() {
            let n = rf.reference_len() * self.slots[rf.entity];
            let scalar = rf.scalar(self.route);
            let mut bytes = vec![0u8; scalar.bytes() * n];
            self.dev.read(&self.block, self.offset[&format!("R{r}_REFR")], &mut bytes)?;
            let mut v = vec![0f64; n];
            scalar.decode(&bytes, &mut v);
            refr.push(v);
        }
        // by global index the referenced field and the slot whose step
        // starts there, with a reference to hand back once
        let steps = || {
            let recentred = self.ref_index.iter().enumerate().filter(|(r, _)| self.shape.references[*r].recentres());
            recentred.flat_map(|(r, ix)| ix.iter().enumerate().filter(|(_, g)| **g != FIXED).map(move |(s, &g)| (g, (r as u32, s as u32))))
        };
        const NONE: (u32, u32) = (u32::MAX, u32::MAX);
        let mut at = vec![NONE; steps().map(|(g, _)| g as usize + 1).max().unwrap_or(0)];
        let mut left = 0usize;
        for (g, to) in steps() {
            left += usize::from(core::mem::replace(&mut at[g as usize], to) == NONE);
        }
        root.device_restore(&mut |g| {
            let (r, s) = core::mem::replace(at.get_mut(g as usize)?, NONE);
            if (r, s) == NONE {
                return None;
            }
            left -= 1;
            let (rf, s) = (&self.shape.references[r as usize], s as usize);
            let n = rf.reference_len();
            Some(rf.reference(&refr[r as usize][n * s..n * s + n]))
        });
        assert_eq!(left, 0, "the model's walk reaches every reference the device re-centred");
        Ok(())
    }

    /// The device the assembly runs on.
    pub fn device(&self) -> &Arc<D> {
        &self.dev
    }

    /// The constraint sides and pairs that sum in parts, their warps alone
    /// leaving the device idle ([`split_parts`]).
    pub fn split_sums(&self) -> SplitSums {
        let sides = self.views.iter().flat_map(|v| v.side_sums.iter().flatten()).filter_map(|&(_, sum)| match sum {
            SideSum::Split { parts } => Some(parts),
            _ => None,
        });
        let pairs = self.views.iter().flat_map(|v| v.cross_sums.iter().flatten()).filter_map(|&(_, sum)| match sum {
            CrossSum::Split { parts } => Some(parts),
            _ => None,
        });
        let (sides, pairs) = (sides.collect::<Vec<_>>(), pairs.collect::<Vec<_>>());
        SplitSums { sides: sides.len(), pairs: pairs.len(), parts: sides.iter().chain(&pairs).copied().max().unwrap_or(0) }
    }

    /// The index columns the block holds by the rule they follow.
    pub fn index_rules(&self) -> IndexRules {
        let count = |is: &dyn Fn(usize, Form, usize) -> bool| self.layout.forms.iter().enumerate().filter(|&(k, &(form, of))| is(k, form, of)).count();
        IndexRules {
            lines: count(&|_, form, _| matches!(form, Form::Line { .. })),
            steps: count(&|_, form, _| form == Form::Steps),
            twins: count(&|k, _, of| of != k),
        }
    }

    /// Whether some side of the root sums by blocks on a device of
    /// [`HeavySums::Blocks`] (on some device, then, whatever this one takes).
    fn sums_by_blocks(&self) -> bool {
        self.any_side(|sum| matches!(sum, SideSum::Blocks { .. }))
    }

    /// Whether some side or pair of the root takes the warp form, split or
    /// not (on some device, then, both).
    fn sums_by_warps(&self) -> bool {
        let pair = self.views.iter().any(|v| {
            self.shape.constraints.iter().enumerate().any(|(c, k)| {
                k.pairs.iter().zip(&v.cross_sums[c]).any(|(&(_, _, x), &(live, _))| cross_sum(v.counts[c], v.cross_slots[x], live, 0) == CrossSum::Warps)
            })
        });
        pair || self.any_side(|sum| sum == SideSum::Warps)
    }

    /// Whether `test` holds for the sum of some side of the root on a
    /// device of [`HeavySums::Blocks`] that splits no side.
    fn any_side(&self, test: impl Fn(SideSum) -> bool) -> bool {
        self.views.iter().any(|v| {
            self.shape.constraints.iter().enumerate().any(|(c, k)| {
                k.sides.iter().zip(&v.side_sums[c]).any(|(&e, &(live, _))| {
                    let np = self.shape.entities[e];
                    test(side_sum(v.counts[c], v.slots[e], np * (np + 1) / 2 + np, live, HeavySums::Blocks(THREADS), 0))
                })
            })
        })
    }
}

/// Assemble `problem` at `x` on the host and on `dev` in `wide` against one
/// tiled pattern (the reduced route's), and compare (for tests). The device
/// is laid out from the model at `x0`, as a solve lays it out at its start
/// and assembles at the points it moves to: what it computes at `x` must
/// not lean on the model's caches at `x0`. The device assembles once per
/// chunk of entries a cross kernel's thread may sum (1 and
/// [`ENTRY_CHUNK`], [`cross_chunk_on`]), for a root with a side that sums
/// by blocks, once per block size a device may take (32, 64, 128 and 256
/// threads, [`heavy_sums_on`]), and for a root with a side or pair of the
/// warp form, once with none split and once with the most parts
/// ([`split_parts`]); the check reports the worst.
pub fn device_check<T, D>(problem: &mut dyn crate::simple_lm::LmProblemInternals<T>, x0: &[T], x: &[T], dev: &Arc<D>, wide: Wide) -> DeviceCheck
where
    T: crate::utils::Float + 'static,
    D: Device,
{
    try_device_check(problem, x0, x, dev, wide).unwrap_or_else(|panic| std::panic::resume_unwind(panic))
}

/// [`device_check`], a panic of the host's assembly at `x` (a model that
/// panics on its data) caught and returned, the model put back at `x0`.
fn try_device_check<T, D>(
    problem: &mut dyn crate::simple_lm::LmProblemInternals<T>,
    x0: &[T],
    x: &[T],
    dev: &Arc<D>,
    wide: Wide,
) -> Result<DeviceCheck, Box<dyn std::any::Any + Send>>
where
    T: crate::utils::Float + 'static,
    D: Device,
{
    use crate::store::{HessianBinder, PositionStream};
    let mut ctx = crate::threads::Context::new();
    problem.begin_with_context(&mut ctx);
    let (mut cells, mut spans) = (Vec::new(), Vec::new());
    problem.collect_hessian_cells(&mut cells, &mut ctx);
    problem.collect_param_block_spans(&mut spans, &mut ctx);
    let n = x.len();
    let partition = crate::store::block_partition_from_spans(&spans, n);
    let part = crate::simple_lm::partition_idx(&partition);
    let hsym = arael_faer::bsc::SymbolicSparseBlockColMat::covering(part.clone(), part, cells.len(), |k| (cells[k].0 as usize, cells[k].1 as usize));
    let mut resolver = arael_faer::bsc::PositionResolver::new(&hsym);
    let mut positions = PositionStream::new();
    problem.bind_hessian_positions(&mut HessianBinder::Tiled(&mut |i, j| resolver.resolve_tile(i as usize, j as usize)), &mut positions, &mut ctx);
    let nv = hsym.val_count();
    let (mut grad, mut vals) = (vec![T::zero(); n], vec![T::zero(); nv]);
    let host_cost = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        problem.calc_grad_hessian_sparse_indexed(x, &mut grad, &mut vals, &positions, &mut ctx)
    }));
    // the device laid out from the model at x0
    problem.device_root_mut().expect("the root has a device assembly").device_update(x0);
    let host_cost = host_cost?.to_f64().unwrap();
    let root = problem.device_root().expect("the root has a device assembly");
    // H's cells from the device structure are the block stores': a block no
    // kept constraint writes is in neither
    let blocks = {
        let mut stored: Vec<(u32, u32)> = cells.iter().map(|&(i, j)| (i as u32, j as u32)).collect();
        stored.sort_unstable();
        stored.dedup();
        let mut device = Vec::new();
        cells_of(&root.device_shape(), &structure_of(root, (1, usize::MAX)), &mut device, (1, usize::MAX));
        device.sort_unstable();
        device.dedup();
        let foreign: Vec<&(u32, u32)> = device.iter().filter(|c| stored.binary_search(c).is_err()).collect();
        assert!(foreign.is_empty(), "the device structure's cells {foreign:?} are no block store's");
        let unwritten: Vec<&(u32, u32)> = stored.iter().filter(|c| device.binary_search(c).is_err()).collect();
        assert!(unwritten.is_empty(), "the block stores' cells {unwritten:?} are not the device structure's");
        stored.len()
    };
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(8);
    let err = |dev: &[f64], cpu: &[T]| -> f64 { check_error(dev, &cpu.iter().map(|v| v.to_f64().unwrap()).collect::<Vec<_>>()) };
    // the device assembled with each chunk of entries a cross kernel's
    // thread may sum ([`cross_chunk_on`]) and, where a side sums by blocks
    // on some device, with each block size; the check is the worst of them
    let mut check: Option<DeviceCheck> = None;
    let chunk = |cross_chunk: usize| AssemblyForms { cross_chunk: Some(cross_chunk), ..AssemblyForms::default() };
    let split_h = split_to_check(&hsym, threads);
    let mut forms = vec![chunk(1), chunk(ENTRY_CHUNK as usize), AssemblyForms { index_rules: Some(false), ..chunk(1) }];
    let mut next = 0;
    while let Some(&form) = forms.get(next) {
        next += 1;
        let asm = DeviceAssembly::<T, D>::new(dev, root, &hsym, threads, wide, Staging::Pinned, None, form).expect("lay the root out on the device");
        if next == 1 && asm.sums_by_blocks() {
            forms.extend([32, 64, 128, THREADS].map(|n| AssemblyForms { heavy: Some(HeavySums::Blocks(n)), ..chunk(1) }));
        }
        if next == 1 && asm.sums_by_warps() {
            forms.extend([0, 16384].map(|w| AssemblyForms { warps_at_once: Some(w), ..chunk(1) }));
        }
        // the cost (wide), x, the gradient and the values (the root's values)
        // in one block of the test's own
        let values = asm.values();
        let (at_cost, at_x) = (0, 8);
        let at_g = at_x + n * values.bytes();
        let at_h = at_g + n * values.bytes();
        let bytes = at_h + nv * values.bytes();
        let mut work = dev.alloc(bytes).expect("allocate the targets");
        // every target NaN first: the assembly writes all of them (H's values
        // stored or zeroed, the gradient and the cost zeroed)
        dev.write(&mut work, 0, &vec![0xffu8; bytes]).expect("fill the targets");
        let x64: Vec<f64> = x.iter().map(|v| v.to_f64().unwrap()).collect();
        dev.write(&mut work, at_x, &values.encode(&x64)).expect("upload x");
        asm.assemble_at((&work, at_x), (&work, at_g), n, (&work, at_h), nv, (&work, at_cost)).expect("assemble on the device");
        let read = |work: &D::Block, at: usize, len: usize, values: Values| -> Vec<f64> {
            let mut bytes = vec![0u8; values.bytes() * len];
            dev.read(work, at, &mut bytes).expect("read a target");
            let mut v = vec![0f64; len];
            values.decode(&bytes, &mut v);
            v
        };
        let (gd, hd, cost) = (read(&work, at_g, n, values), read(&work, at_h, nv, values), read(&work, at_cost, 1, wide.into()));
        let chain = asm.rows.iter().copied().max().unwrap_or(0);
        // how far a device cost is off the host's, a NaN farthest
        let off = |cost: f64| if cost.is_nan() { f64::INFINITY } else { (cost - host_cost).abs() };
        let (split, rules) = (asm.split_sums(), asm.index_rules());
        assert!(form.index_rules.is_none() || rules == IndexRules::default(), "every index column as it is");
        let mut this = DeviceCheck {
            host_cost, device_cost: cost[0], grad_err: err(&gd, &grad), hess_err: err(&hd, &vals), values: nv, leaf_bits: asm.leaf_bits(), chain, blocks, split, rules,
            batches: 0,
        };
        if let Some(h) = &split_h {
            let asm = DeviceAssembly::<T, D>::in_batches(dev, root, &hsym, h, threads, wide, Staging::Pinned, &mut None, form, LentRecords::default());
            let (mut asm, batches) = (asm.expect("lay the root out in batches"), h.couplings.len());
            dev.write(&mut work, 0, &vec![0xffu8; bytes]).expect("fill the targets");
            dev.write(&mut work, at_x, &values.encode(&x64)).expect("upload x");
            asm.assemble_at((&work, at_x), (&work, at_g), n, (&work, at_h), h.kept, (&work, at_cost)).expect("assemble on the device");
            // H from its split values, a batch's couplings at a time
            let kept = read(&work, at_h, h.kept, values);
            let mut hd = vec![f64::NAN; nv];
            let mut put = |batch: Option<u32>, from: &[f64]| {
                for c in 0..hsym.nblk_cols() {
                    for b in hsym.col_range(c) {
                        let (r, c) = (h.batch[hsym.blk_row(b)], h.batch[c]);
                        if batch == (r != c).then(|| r.min(c)) {
                            let at = h.at[b] as usize;
                            hd[hsym.val_range(b)].copy_from_slice(&from[at..at + hsym.val_range(b).len()]);
                        }
                    }
                }
            };
            put(None, &kept);
            for (b, &len) in h.couplings.iter().enumerate() {
                let from = asm.fill_couplings(b).expect("form a batch's couplings");
                put(Some(b as u32), &from[..len]);
            }
            let (gd, cost) = (read(&work, at_g, n, values), read(&work, at_cost, 1, wide.into())[0]);
            this.batches = batches;
            this.grad_err = worse_error(this.grad_err, err(&gd, &grad));
            this.hess_err = worse_error(this.hess_err, err(&hd, &vals));
            if off(cost) > off(this.device_cost) {
                this.device_cost = cost;
            }
        }
        check = Some(match check {
            None => this,
            Some(c) => DeviceCheck {
                device_cost: if off(this.device_cost) > off(c.device_cost) { this.device_cost } else { c.device_cost },
                grad_err: worse_error(c.grad_err, this.grad_err),
                hess_err: worse_error(c.hess_err, this.hess_err),
                split: if this.split.parts > c.split.parts { this.split } else { c.split },
                ..c
            },
        });
    }
    Ok(check.expect("a check per form"))
}

/// H split as a reduction in up to three batches splits it, its eliminated
/// blocks as many as the walk of H finds with no tile between them, and a
/// block kept; none without such a block.
fn split_to_check(hsym: &arael_faer::bsc::SymbolicSparseBlockColMat<arael_faer::SparseIndex>, threads: usize) -> Option<arael_gpu::schur::SplitH> {
    let blocks = hsym.nblk_cols();
    let mut joined: Vec<Vec<usize>> = vec![Vec::new(); blocks];
    for c in 0..blocks {
        for r in hsym.col_range(c).map(|b| hsym.blk_row(b)).filter(|&r| r != c) {
            joined[c].push(r);
            joined[r].push(c);
        }
    }
    let (mut order, mut eliminated) = ((0..blocks).collect::<Vec<_>>(), vec![false; blocks]);
    order.sort_by_key(|&b| joined[b].len());
    for b in order.into_iter().take(blocks.saturating_sub(1)) {
        eliminated[b] = hsym.col_range(b).any(|t| hsym.blk_row(t) == b) && !joined[b].iter().any(|&o| eliminated[o]);
    }
    let eliminated: Vec<usize> = (0..blocks).filter(|&b| eliminated[b]).collect();
    if eliminated.is_empty() {
        return None;
    }
    let sym = arael_faer::schur::schur_symbolic(hsym, &eliminated).expect("blocks with no tile between them");
    Some(arael_gpu::schur::SplitH::of(&sym, hsym, 3, threads).expect("split H"))
}

/// The larger of two errors, NaN when either is.
fn worse_error(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() { f64::NAN } else { a.max(b) }
}

/// The device assembly of `problem` at `x` on `dev`, timed with its timed
/// sides in each form (for tuning [`heavy_sums_on`]): ms a call, the best of
/// `runs` runs of `reps` calls after 3 calls of warm-up. The timed sides are
/// those that sum by blocks, warps or split lists on a device of 256-thread
/// blocks (on some device, whatever this one takes), and with `min_ips`
/// also those of at least that many instances a slot. The forms:
/// "auto" (the device's), "threads", "warps", "blocks32" to "blocks256"
/// and "skip" (not summed, the other kernels alone: a form's side sums
/// take its time less this). Also a line per timed side: its slots,
/// instances, entries and live entries and the device's form.
#[allow(clippy::too_many_arguments)]
pub fn side_sum_timing<T, D>(
    problem: &mut dyn crate::simple_lm::LmProblemInternals<T>,
    x: &[T],
    dev: &Arc<D>,
    wide: Wide,
    min_ips: Option<usize>,
    reps: usize,
    runs: usize,
) -> (Vec<(String, f64)>, Vec<String>)
where
    T: crate::utils::Float + 'static,
    D: Device,
{
    let mut ctx = crate::threads::Context::new();
    problem.begin_with_context(&mut ctx);
    let (mut cells, mut spans) = (Vec::new(), Vec::new());
    problem.collect_hessian_cells(&mut cells, &mut ctx);
    problem.collect_param_block_spans(&mut spans, &mut ctx);
    let n = x.len();
    let partition = crate::store::block_partition_from_spans(&spans, n);
    let part = crate::simple_lm::partition_idx(&partition);
    let hsym = arael_faer::bsc::SymbolicSparseBlockColMat::covering(part.clone(), part, cells.len(), |k| (cells[k].0 as usize, cells[k].1 as usize));
    problem.device_root_mut().expect("the root has a device assembly").device_update(x);
    let root = problem.device_root().expect("the root has a device assembly");
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(8);
    let mut asm = DeviceAssembly::<T, D>::new(dev, root, &hsym, threads, wide, Staging::Pinned, None, AssemblyForms::default()).expect("lay the root out on the device");
    let values = asm.values();
    let nv = hsym.val_count();
    let (at_cost, at_x) = (0, 8);
    let at_g = at_x + n * values.bytes();
    let at_h = at_g + n * values.bytes();
    let mut work = dev.alloc(at_h + nv * values.bytes()).expect("allocate the targets");
    let x64: Vec<f64> = x.iter().map(|v| v.to_f64().unwrap()).collect();
    dev.write(&mut work, at_x, &values.encode(&x64)).expect("upload x");
    let auto = asm.views[0].side_sums.clone();
    let mut timed = Vec::new();
    let mut shapes = Vec::new();
    for (c, k) in asm.shape.constraints.iter().enumerate() {
        for (i, &e) in k.sides.iter().enumerate() {
            let (se, (live, sum)) = (asm.slots[e], auto[c][i]);
            let (np, n) = (asm.shape.entities[e], asm.rows[c]);
            let entries = np * (np + 1) / 2 + np;
            let heavy = side_sum(n, se, entries, live, HeavySums::Blocks(THREADS), warps_at_once(dev.arch())) != SideSum::Threads;
            if heavy || min_ips.is_some_and(|m| se > 0 && live > 0 && n / se >= m) {
                timed.push((c, i));
                shapes.push(format!("C{c} side {i}: {se} slots, {n} instances, {entries} entries, {live} live, the device's {sum:?}"));
            }
        }
    }
    let mut forms: Vec<(String, Option<SideSum>)> = vec![("auto".into(), None), ("threads".into(), Some(SideSum::Threads)), ("warps".into(), Some(SideSum::Warps))];
    forms.extend([32, 64, 128, THREADS].map(|t| (format!("blocks{t}"), Some(SideSum::Blocks { threads: t }))));
    forms.push(("skip".into(), Some(SideSum::Skip)));
    let mut times = Vec::new();
    for (name, form) in forms {
        asm.views[0].side_sums = auto.clone();
        if let Some(f) = form {
            for &(c, i) in &timed {
                asm.views[0].side_sums[c][i].1 = f;
            }
        }
        let call = |asm: &DeviceAssembly<T, D>| asm.assemble_at((&work, at_x), (&work, at_g), n, (&work, at_h), nv, (&work, at_cost)).expect("assemble on the device");
        let wait = || dev.read(&work, 0, &mut [0u8; 8]).expect("read the cost");
        for _ in 0..3 {
            call(&asm);
        }
        wait();
        let mut best = f64::INFINITY;
        for _ in 0..runs {
            let t = std::time::Instant::now();
            for _ in 0..reps {
                call(&asm);
            }
            wait();
            best = best.min(t.elapsed().as_secs_f64() * 1e3 / reps as f64);
        }
        times.push((name, best));
    }
    (times, shapes)
}

/// The device's values' largest difference from the host's, relative to
/// the host's largest magnitude (absolute when the host's are all 0): NaN
/// where one side of a value is NaN (a value the device never wrote reads
/// NaN), none where both are.
fn check_error(dev: &[f64], host: &[f64]) -> f64 {
    let max = host.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let diff = dev.iter().zip(host).fold(0.0f64, |m, (&d, &h)| {
        worse_error(m, if d.is_nan() && h.is_nan() { 0.0 } else { (d - h).abs() })
    });
    if max > 0.0 { diff / max } else { diff }
}

/// The environment variable that turns on the device check: set (to
/// anything but `0`), every solve checks the device assembly against the
/// host's. The first solve of each root type with a device assembly also
/// assembles that root on the device, near its starting point (each
/// parameter moved by up to three thousandths of its size, or absolutely
/// below 1), in both wide scalars ([`device_check`]), and panics where the
/// device's cost, gradient or Hessian values differ from the host's beyond
/// [`check_tolerance`] of the model's narrowest scalar (the root's, or a
/// leaf's: an `f32` entity in an `f64` root has its rows computed in `f32`
/// on the host). A test suite run with it set checks the device assembly
/// of every model it solves:
///
/// ```sh
/// ARAEL_DEVICE_CHECK=1 cargo test --features gpu-cuda
/// ```
pub const DEVICE_CHECK_VAR: &str = "ARAEL_DEVICE_CHECK";

/// The environment variable naming a file the device check appends a line
/// to per root type it meets: checked, with its largest differences, or
/// without a device assembly, and why.
pub const DEVICE_CHECK_LOG_VAR: &str = "ARAEL_DEVICE_CHECK_LOG";

/// The device check's tolerance for a model whose narrowest scalar (the
/// root's, or a leaf's, [`DeviceCheck::leaf_bits`]) carries `bits`
/// significand bits: relative to the host's cost, and to the largest host
/// entry of the gradient and of the Hessian. Where it is `f32` the host
/// computes and sums in it, the device in its own scalars.
pub fn check_tolerance(bits: u32) -> f64 {
    match bits {
        53.. => 1e-10,
        48.. => 1e-8,
        _ => 1e-4,
    }
}

/// The device check's tolerance for the cost, relative to the host's:
/// [`check_tolerance`] of the narrowest scalar's `bits`, plus the rounding
/// of the host's cost sum, a chain of up to `chain` adds in the root's
/// scalar of `root_bits` significand bits (`chain * 2^-root_bits`, the
/// bound for positive terms; the device sums in trees):
///
/// ```ignore
/// check_cost_tolerance(24, 24, 204_472) // 1e-4 + 1.2e-2
/// check_cost_tolerance(53, 53, 204_472) // 1e-10 + 2.3e-11
/// ```
pub fn check_cost_tolerance(bits: u32, root_bits: u32, chain: usize) -> f64 {
    check_tolerance(bits) + chain as f64 * (-(root_bits as f64)).exp2()
}

/// The device the check runs on: CUDA when it is compiled in, else HIP,
/// else Metal, else the CPU device.
#[cfg(feature = "gpu-cuda")]
type CheckDevice = arael_gpu::cuda::CudaDevice;
#[cfg(all(feature = "gpu-hip", not(feature = "gpu-cuda")))]
type CheckDevice = arael_gpu::hip::HipDevice;
#[cfg(all(gpu_metal, not(any(feature = "gpu-cuda", feature = "gpu-hip"))))]
type CheckDevice = arael_gpu::metal::MetalDevice;
#[cfg(all(feature = "gpu-cpu", not(any(feature = "gpu-cuda", feature = "gpu-hip", gpu_metal))))]
type CheckDevice = arael_gpu::cpu::CpuDevice;

/// The check's device, made at its first use.
#[cfg(any(feature = "gpu-cuda", feature = "gpu-hip", feature = "gpu-cpu", gpu_metal))]
fn check_device() -> &'static Arc<CheckDevice> {
    static DEV: std::sync::OnceLock<Arc<CheckDevice>> = std::sync::OnceLock::new();
    DEV.get_or_init(|| Arc::new(CheckDevice::new(0).unwrap_or_else(|e| panic!("{DEVICE_CHECK_VAR}: no device: {e}"))))
}

/// Whether the check's device computes in f64 (Metal does not).
#[cfg(any(feature = "gpu-cuda", feature = "gpu-hip", feature = "gpu-cpu", gpu_metal))]
fn check_device_has_f64() -> bool {
    check_device().arch().has_f64
}

#[cfg(not(any(feature = "gpu-cuda", feature = "gpu-hip", feature = "gpu-cpu", gpu_metal)))]
fn check_device_has_f64() -> bool {
    true
}

/// The device check ([`DEVICE_CHECK_VAR`]) at a solve's start and at a
/// root's assembly entry points: `problem`, of the root type `P`, at `x0`.
/// Reads the variable once per process.
#[doc(hidden)]
pub fn check_solve<T, P>(problem: &mut P, x0: &[T])
where
    T: crate::utils::Float + 'static,
    P: crate::simple_lm::LmProblemInternals<T>,
{
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os(DEVICE_CHECK_VAR).is_some_and(|v| v != "0")) {
        return;
    }
    // the root types checked, one check at a time (tests solve on several
    // threads); a root is marked when its check ends, so a check a panic
    // cuts short runs again at the next call, and so does one whose CPU
    // assembly panics on the model's data (a test's deliberately bad
    // model): there is nothing to check against, and the solve goes on to
    // meet the panic itself, or not on the device's route
    static SEEN: std::sync::Mutex<Vec<&'static str>> = std::sync::Mutex::new(Vec::new());
    let name = std::any::type_name::<P>();
    let mut seen = SEEN.lock().unwrap_or_else(|p| p.into_inner());
    if seen.contains(&name) {
        return;
    }
    let line = match problem.device_unsupported() {
        Some(why) => {
            seen.push(name);
            format!("{name}: no device assembly: {why}")
        }
        // an f64 root assembles on the CPU where the device has no f64
        None if core::mem::size_of::<T>() == 8 && !check_device_has_f64() => {
            seen.push(name);
            format!("{name} (f64): no device assembly here: the device has no f64")
        }
        None => {
            let precision = if core::mem::size_of::<T>() == 8 { "f64" } else { "f32" };
            match check_root(problem, x0, name) {
                Ok(found) => {
                    seen.push(name);
                    format!("{name} ({precision}): checked: {found}")
                }
                Err(why) => format!("{name} ({precision}): not checked here: the CPU assembly panics: {why}"),
            }
        }
    };
    drop(seen);
    if let Some(path) = std::env::var_os(DEVICE_CHECK_LOG_VAR) {
        use std::io::Write;
        // one write per line: test processes append to one log at once
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .and_then(|mut f| f.write_all(format!("{line}\n").as_bytes()))
            .unwrap_or_else(|e| panic!("{DEVICE_CHECK_LOG_VAR}: cannot append to {}: {e}", std::path::Path::new(&path).display()));
    }
}

/// [`check_solve`]'s check of the root `name`: its largest differences,
/// or a panic where one is beyond [`check_tolerance`]; `Err` with the
/// message of a panic of the host's assembly.
#[cfg(any(feature = "gpu-cuda", feature = "gpu-hip", feature = "gpu-cpu", gpu_metal))]
fn check_root<T, P>(problem: &mut P, x0: &[T], name: &str) -> Result<String, String>
where
    T: crate::utils::Float + 'static,
    P: crate::simple_lm::LmProblemInternals<T>,
{
    let dev = check_device();
    // moved off the start by up to three thousandths of each parameter's
    // size, or absolutely below 1: the residuals then stand well above the
    // rounding of the terms they are made of, and the re-centred
    // parameters' steps leave zero
    let x1: Vec<T> = x0
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let v = v.to_f64().unwrap();
            T::from(v + 1e-3 * ((i % 7) as f64 - 3.0) * v.abs().max(1.0)).unwrap()
        })
        .collect();
    let root_bits = if core::mem::size_of::<T>() == 8 { 53 } else { 24 };
    let mut worst = [0.0f64; 3];
    let mut bits = root_bits;
    let mut cost_tol = 0.0f64;
    // both wide scalars, df32 alone on a device without f64
    let wides: &[Wide] = if dev.arch().has_f64 { &[Wide::F64, Wide::Df32] } else { &[Wide::Df32] };
    for &wide in wides {
        let chk = try_device_check(problem, x0, &x1, dev, wide).map_err(|panic| {
            panic.downcast_ref::<&str>().map(|m| m.to_string()).or_else(|| panic.downcast_ref::<String>().cloned()).unwrap_or_else(|| "a panic without a message".into())
        })?;
        bits = root_bits.min(chk.leaf_bits);
        let tol = check_tolerance(bits);
        cost_tol = check_cost_tolerance(bits, root_bits, chk.chain);
        let cost = (chk.device_cost - chk.host_cost).abs() / chk.host_cost.abs().max(f64::MIN_POSITIVE);
        if !(cost <= cost_tol && chk.grad_err <= tol && chk.hess_err <= tol) {
            panic!(
                "{DEVICE_CHECK_VAR}: `{name}` assembles on the device ({wide:?} sums) other than on the host: \
                 cost {} against {} ({cost:.1e}, tolerance {cost_tol:.1e}), gradient {:.1e}, Hessian {:.1e}, tolerance {tol:.0e}",
                chk.device_cost, chk.host_cost, chk.grad_err, chk.hess_err
            );
        }
        for (w, e) in worst.iter_mut().zip([cost, chk.grad_err, chk.hess_err]) {
            *w = w.max(e);
        }
    }
    let narrow = if bits < root_bits { format!(" (leaves of {bits} significand bits, tolerance {:.0e})", check_tolerance(bits)) } else { String::new() };
    Ok(format!("cost {:.1e} (tolerance {cost_tol:.1e}), gradient {:.1e}, Hessian {:.1e}{narrow}", worst[0], worst[1], worst[2]))
}

#[cfg(not(any(feature = "gpu-cuda", feature = "gpu-hip", feature = "gpu-cpu", gpu_metal)))]
fn check_root<T, P>(_problem: &mut P, _x0: &[T], name: &str) -> Result<String, String>
where
    T: crate::utils::Float + 'static,
    P: crate::simple_lm::LmProblemInternals<T>,
{
    panic!("{DEVICE_CHECK_VAR}: `{name}`: the check needs a device runtime (feature gpu-cuda, gpu-hip, gpu-metal or gpu-cpu)")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A NaN on one side of a value (a value the device never wrote) is an
    /// error of NaN, which no tolerance passes, though `f64::max` would drop
    /// it; NaN on both sides agrees.
    #[test]
    fn a_nan_on_one_side_fails_the_device_check() {
        assert_eq!(check_error(&[1.0, 2.5], &[1.0, 2.0]), 0.25);
        assert!(check_error(&[1.0, f64::NAN], &[1.0, 2.0]).is_nan());
        assert!(check_error(&[f64::NAN, 2.0], &[1.0, 2.0]).is_nan());
        assert!(check_error(&[1.0, 2.0], &[1.0, f64::NAN]).is_nan());
        assert_eq!(check_error(&[1.0, f64::NAN], &[1.0, f64::NAN]), 0.0);
        assert_eq!(check_error(&[0.5], &[0.0]), 0.5);
        assert!(worse_error(1e-9, f64::NAN).is_nan());
        assert_eq!(worse_error(1e-9, 1e-6), 1e-6);
    }

    /// The block holds the columns alone, from byte 0 on 256-byte
    /// boundaries; the layout table, each column's offset, is the kernels'
    /// launch parameter, its size and slots their defines.
    #[test]
    fn the_layout_table_is_a_parameter_not_in_the_block() {
        let col = |name: &str, elem, len| Column { name: name.into(), elem, len };
        let layout = Layout::new((vec![col("E0_IDX", 4, 10), col("E0_VAL", 8, 100), col("C0_REC", 4, 1)], 1, 2, 2));
        assert_eq!(layout.offsets, [0, 256, 1280]);
        assert_eq!(layout.table, [0, 256, 1280]);
        assert_eq!((layout.structure_bytes, layout.host_bytes, layout.bytes), (256, 1280, 1536));
        assert_eq!(layout.defines(), "#define ARAEL_COLS 3\n#define ARAEL_COL_E0_IDX 0\n#define ARAEL_COL_E0_VAL 1\n#define ARAEL_COL_C0_REC 2\n");
        match table_arg::<()>(&layout.table) {
            Arg::Bytes(b) => assert_eq!(b, arael_gpu::bytemuck::cast_slice::<u64, u8>(&[0, 256, 1280])),
            _ => panic!("the table is a bytes argument"),
        }
    }

    /// The block holds no index column that follows a rule, one of equal
    /// columns, and a side's sorted slots as steps; the copies take the rest
    /// of the image there, and the table says where and in which form.
    #[test]
    fn a_packed_layout_leaves_out_what_follows_from_a_rule() {
        use arael_gpu::bytemuck::{cast_slice, cast_slice_mut};
        let n = 700;
        let of = |f: &dyn Fn(u32) -> u32| (0..n as u32).map(f).collect::<Vec<u32>>();
        let mixed = of(&|k| k * 37 % 701);
        let columns: Vec<(&str, Vec<u32>)> = vec![
            ("E0_IDX", of(&|k| k)),
            ("E0_TILE", mixed.clone()),
            ("E0_TILE_SW", of(&|_| 6 | TILE_STORE)),
            ("E0_TILE_AT", of(&|k| 3 + 6 * k)),
            ("C0_S0", mixed.clone()),
            ("C0_S1", of(&|k| k / 4)),
            ("C0_S2", of(&|_| 0)),
            ("C0_INST0", of(&|k| n as u32 - 1 - k)),
            ("C0_INST1", of(&|k| k)),
            ("C0_XINST0", of(&|k| n as u32 - 1 - k)),
            ("C0_RGEO", of(&|_| 5)),
        ];
        let structure = columns.len();
        let mut all: Vec<Column> = columns.iter().map(|(name, v)| Column { name: name.to_string(), elem: 4, len: v.len() }).collect();
        all.extend([("E0_FIXED", 8, 9), ("C0_REC", 8, 50), ("C0_PART", 8, 3)].map(|(name, elem, len)| Column { name: name.into(), elem, len }));
        let whole = Layout::new((all, structure, structure + 1, structure + 1));
        let mut words = vec![0u64; whole.structure_bytes / 8];
        let image: &mut [u8] = cast_slice_mut(&mut words);
        for ((_, v), &at) in columns.iter().zip(&whole.offsets) {
            image[at..at + 4 * n].copy_from_slice(cast_slice(v));
        }
        let (layout, copies) = whole.packed(image, 2);
        let k = |name: &str| layout.columns.iter().position(|c| c.name == name).unwrap();
        let (own, line) = (|k| (Form::Stored, k), |k, start, step| (Form::Line { start, step }, k));
        let want = [
            own(0), // read by kernels that take no rule
            own(1),
            line(2, 6 | TILE_STORE, 0),
            line(3, 3, 6),
            own(1), // the values of E0_TILE
            (Form::Steps, 5),
            line(6, 0, 0),
            own(7),
            line(8, 0, 1),
            own(7),
            own(10), // no index column
        ];
        assert_eq!(layout.forms[..structure], want);
        assert_eq!(layout.defines(), whole.defines());
        // what is left: four columns and the steps, then the values
        let column = (4 * n).next_multiple_of(256);
        assert_eq!(layout.structure_bytes, 4 * column + Form::Steps.bytes(n).next_multiple_of(256));
        assert_eq!(layout.offsets[k("E0_FIXED")], layout.structure_bytes);
        assert_eq!(layout.bytes - layout.structure_bytes, whole.bytes - whole.structure_bytes);
        assert_eq!(layout.table[k("C0_XINST0")], layout.offsets[k("C0_INST0")] as u64);
        assert_eq!(layout.table[k("C0_S1")], Form::Steps.word(layout.offsets[k("C0_S1")]));
        // the copies, in order and apart, hold each stored column
        let mut block = vec![0u8; layout.structure_bytes];
        for (range, at) in &copies {
            block[*at..at + range.len()].copy_from_slice(&image[range.clone()]);
        }
        assert!(copies.windows(2).all(|w| w[0].0.end <= w[1].0.start && w[0].1 + w[0].0.len() <= w[1].1));
        for (name, v) in &columns {
            let at = layout.offsets[k(name)];
            match layout.forms[k(name)].0 {
                Form::Stored => assert_eq!(cast_slice::<u8, u32>(&block[at..at + 4 * n]), v, "{name}"),
                Form::Steps => assert_eq!(cast_slice::<u8, u32>(&block[at..at + Form::Steps.bytes(n)]), index_form::steps(v, 1), "{name}"),
                Form::Line { start, step } => assert!(v.iter().enumerate().all(|(k, &v)| v == start + step * k as u32), "{name}"),
            }
        }
        // nothing to pack: one copy of the whole
        let plain = Layout::new((vec![Column { name: "E0_IDX".into(), elem: 4, len: 9 }, Column { name: "C0_RGEO".into(), elem: 4, len: 9 }], 2, 2, 2));
        let mut words = vec![0u64; plain.structure_bytes / 8];
        let (same, copies) = plain.packed(cast_slice_mut(&mut words), 1);
        assert_eq!((same, copies), (plain.clone(), vec![(0..256 + 36, 0)]));
    }

    #[test]
    #[should_panic(expected = "device column ROOT exceeds the address space")]
    fn staging_columns_cannot_wrap_during_alignment() {
        let columns = vec![Column { name: "ROOT".into(), elem: usize::MAX, len: 1 }];
        Layout::new((columns, 0, 1, 1));
    }

    #[test]
    fn a_reserve_extends_only_the_record_area() {
        let columns = vec![
            Column { name: "C0_REC".into(), elem: 4, len: 95 },
            Column { name: "C0_PART".into(), elem: 8, len: 5 },
            Column { name: "C1_REC".into(), elem: 4, len: 48 },
            Column { name: "C1_PART".into(), elem: 8, len: 6 },
        ];
        let original = Layout::new((columns, 0, 0, 0));
        assert_eq!(original.table, [512, 0, 1024, 256]);
        assert_eq!((original.records_at, original.bytes), (512, 1280));
        for (request, expected) in [(0, 1280), (32, 1280), (768, 1280), (769, 1536), (2048, 2560)] {
            let mut l = original.clone();
            l.reserve(request).unwrap();
            assert_eq!(l.bytes, expected);
            assert_eq!(l.table, original.table);
            assert_eq!(l.records_at, l.offsets[0]);
        }
        let mut l = original;
        assert!(l.reserve(usize::MAX).is_err());
        assert!(l.reserve(usize::MAX - l.records_at).is_err());
    }

    /// A kernel dump lands at `<dir>/<root>.<target>.<wide>.cu`, the
    /// directory made, and a dump that cannot be written is an error.
    #[test]
    fn a_kernel_dump_is_named_by_root_target_and_wide_scalar() {
        let dir = std::env::temp_dir().join(format!("arael-kernel-dump-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dump_unit(&dir.join("sub"), "Scene", "sm_89", Wide::Df32, "// unit\n").unwrap();
        assert_eq!(path, dir.join("sub").join("Scene.sm_89.df32.cu"));
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "// unit\n");
        // a file where the directory would be
        let blocked = dir.join("file");
        std::fs::write(&blocked, "").unwrap();
        assert!(matches!(dump_unit(&blocked, "Scene", "sm_89", Wide::F64, ""), Err(GpuError::Dump(_))));
    }

    /// A cross slot's owner is the first slot whose tile is in the same
    /// block; a slot without a tile is its own.
    #[test]
    fn a_slot_is_owned_by_the_first_slot_of_its_tile() {
        // the block per slot: 4, 2, 4, none, 2, 0, 4, none
        let blocks = [4, 2, 4, NO_BLOCK, 2, 0, 4, NO_BLOCK];
        let mut first = vec![NO_BLOCK; 5];
        // on one thread, and on threads in ranges of one slot and of three;
        // `first` back to NO_BLOCK after each
        for par in [(1, usize::MAX), (8, 1), (3, 3)] {
            assert_eq!(tile_owners(&blocks, &mut first, par), [0, 1, 0, 3, 1, 5, 0, 7], "{par:?}");
            assert!(first.iter().all(|&f| f == NO_BLOCK), "{par:?}");
        }
    }

    #[test]
    fn distinct_subtiles_of_one_block_have_distinct_owners() {
        let t = Tiles {
            entity: vec![],
            whole: vec![false, true],
            // Slots 0 and 1 address disjoint rectangles in block 4.
            // Reversed references to the same rectangle still share it.
            cross_block: vec![vec![4, 4, NO_BLOCK, 4, 4, 2]],
            cross: vec![[[10, 8], [16, 8], [0, 0], [16, 8], [10, 8], [0, 3]].concat()],
        };
        for par in [(1, usize::MAX), (4, 1)] {
            assert_eq!(all_tile_owners(&t, 5, par), [vec![0, 1, 2, 1, 0, 5]]);
        }
    }

    #[test]
    fn packing_slot_columns_covers_partial_ranges_and_skips_cross_slots() {
        for width in [1, 3, 6, 10] {
            let sides = match width {
                1 => 1,
                3 => 2,
                6 => 3,
                _ => 4,
            };
            for n in [0, 1, 4096 / width, 4096 / width + 1, 8_201] {
                let rows: Vec<_> = (0..(n * width) as u32).collect();
                let mut data = vec![vec![[0xff; 4]; n]; sides];
                pack_slots(&rows, width, &mut data.iter_mut().map(Vec::as_mut_slice).collect::<Vec<_>>());
                for (q, col) in data.iter().enumerate() {
                    for (i, &v) in col.iter().enumerate() {
                        assert_eq!(u32::from_le_bytes(v) as usize, i * width + q);
                    }
                }
            }
        }
    }

    #[test]
    fn packing_copies_the_tail_of_a_large_column_and_preserves_padding() {
        // The indices and each word of the tiles end one word past 1 MiB,
        // with padding before the next aligned offset.
        let n = 256 * 1024 + 1;
        let shape = DeviceShape { entities: vec![1], references: Vec::new(), crosses: 0, constraints: Vec::new(), entity_data: vec![0], root_data: 0 };
        let st = DeviceStructure { idx: vec![(0..n as u32).collect()], ..Default::default() };
        let t = Tiles { entity: vec![(0..n as u32).flat_map(|i| [i, 1, i]).collect()], cross: Vec::new(), cross_block: Vec::new(), whole: vec![true] };
        let layout = Layout::new(columns(&shape, &[n], &[], &[], &[], 8, Values::of(8, Wide::F64)));
        let offset = layout.index();
        let mut image = vec![0xa5; layout.structure_bytes];
        write_structure(&mut image, &offset, &shape, &st, &[n], &t, (&[], &[], &[]), (4, PAR_MIN));
        let word = |w: usize| t.entity[0].iter().skip(w).step_by(TILE_WORDS).copied().collect::<Vec<u32>>();
        for (name, words, end) in [
            ("E0_IDX", st.idx[0].clone(), offset["E0_TILE"]),
            ("E0_TILE", word(0), offset["E0_TILE_SW"]),
            ("E0_TILE_SW", word(1), offset["E0_TILE_AT"]),
            ("E0_TILE_AT", word(2), image.len()),
        ] {
            let bytes = arael_gpu::bytemuck::cast_slice::<u32, u8>(&words);
            let (copied, padding) = image[offset[name]..end].split_at(bytes.len());
            assert!(copied == bytes, "contents of {name}");
            assert!(padding.iter().all(|&b| b == 0xa5));
        }
    }

    #[test]
    fn packing_respects_the_thread_limit_and_keeps_small_uploads_local() {
        assert_eq!(packing_threads(8, 58_000), 1);
        assert_eq!(packing_threads(8, 1_048_575), 1);
        assert_eq!(packing_threads(8, 1_048_576), 2);
        assert_eq!(packing_threads(8, 135_000_000), 8);
        assert_eq!(packing_threads(1, 135_000_000), 1);
        for (columns, threads) in [(0, 4), (1, 4), (2, 4), (62, 1), (83, 8)] {
            let mut owners = vec![None; columns];
            let jobs: Vec<_> = owners.iter_mut().enumerate().collect();
            pack_columns(
                jobs,
                threads,
                |(j, _)| j + 1,
                |i, (_, owner)| {
                    assert!(owner.replace(i).is_none());
                },
            );
            let mut used = vec![false; threads];
            for id in owners {
                used[id.unwrap()] = true;
            }
            assert_eq!(used.iter().filter(|&&b| b).count(), columns.min(threads));
        }
    }

    /// A column's directory window holds every row the column stores: a
    /// column with a row every third, one with two clusters (most buckets
    /// empty), a short one; every row of H tried in each, the columns
    /// alternating (the long-column hint).
    #[test]
    fn a_directory_window_holds_every_row_of_its_column() {
        let n = 3000usize;
        let mut cells: Vec<(usize, usize)> = (0..n).map(|b| (b, b)).collect();
        cells.extend((0..n - 1).step_by(3).map(|i| (i, n - 1)));
        cells.extend((0..40).chain(2000..2010).map(|i| (i, n - 2)));
        cells.extend([(5, n - 3), (2500, n - 3)]);
        let p: Vec<usize> = (0..=n).collect();
        let p = crate::simple_lm::partition_idx(&p);
        let sym = arael_faer::bsc::SymbolicSparseBlockColMat::covering(p.clone(), p, cells.len(), |k| cells[k]);
        let blk_rows = sym.parts().3;
        let cols = Columns::with_long(&sym, 16);
        assert_eq!(cols.long, [n as u32 - 2, n as u32 - 1]);
        // at most a bucket per DIRECTORY_STEP blocks, and its end
        let lens = [sym.col_range(n - 2).len(), sym.col_range(n - 1).len()];
        assert!(cols.starts.len() <= lens.iter().map(|l| l / DIRECTORY_STEP + 1).sum::<usize>());
        let mut last = 0;
        for row in 0..n as u32 {
            for col in [n - 1, n - 3, n - 2, n - 1] {
                let range = sym.col_range(col);
                let (start, len) = cols.window(col as u32, row, &mut last);
                assert!(len >= 1 && range.start <= start && start + len <= range.end, "row {row}, column {col}");
                let stored = blk_rows[range].contains(&row);
                assert_eq!(blk_rows[start..start + len].contains(&row), stored, "row {row}, column {col}");
                if col == n - 1 && stored {
                    assert!(len <= 2 * DIRECTORY_STEP, "row {row}: a window of {len} in an even column");
                }
            }
        }
    }

    /// A cross tile in a long column (an entity shared by many: two
    /// cameras, each of 70,000 points, past [`LONG_COLUMN`]) is the one the
    /// resolver gives, through the directory: a stretch of points the first
    /// camera does not see (empty buckets), points fixed throughout, the
    /// cameras alternating row by row, the sides in both orders (the
    /// point's span on the rows or flipped), on one thread and on four.
    #[test]
    fn a_tile_in_a_long_column_is_the_resolvers() {
        let (s0, s1) = (70_000usize, 2usize);
        let mut idx0: Vec<u32> = (0..s0 as u32).collect();
        idx0[5..8].fill(FIXED);
        let idx1: Vec<u32> = (0..s1 as u32).map(|c| s0 as u32 + c).collect();
        // (point, camera) per row: every point through both cameras but
        // points 1,000 to 2,999 through the second only
        let obs: Vec<(u32, u32)> = (0..s0 as u32).flat_map(|p| [(p, 0), (p, 1)]).filter(|&(p, c)| c == 1 || !(1000..3000).contains(&p)).collect();
        let nrows = obs.len();
        let shape = DeviceShape {
            entities: vec![1, 1],
            references: Vec::new(),
            crosses: 2,
            constraints: vec![
                DeviceConstraint { data: 0, wide_data: 0, rows: 1, sides: vec![0, 1], pairs: vec![(0, 1, 0)] },
                DeviceConstraint { data: 0, wide_data: 0, rows: 1, sides: vec![1, 0], pairs: vec![(0, 1, 1)] },
            ],
            entity_data: vec![0, 0],
            root_data: 0,
        };
        let rows: Vec<u32> = obs.iter().enumerate().flat_map(|(k, &(p, c))| [p, c, k as u32]).collect();
        let swapped: Vec<u32> = obs.iter().enumerate().flat_map(|(k, &(p, c))| [c, p, k as u32]).collect();
        let st = DeviceStructure { idx: vec![idx0, idx1], rows: vec![rows, swapped], keep: vec![vec![true; nrows]; 2], ..Default::default() };
        let part: Vec<usize> = (0..=s0 + s1).collect();
        let mut cells: Vec<(usize, usize)> = (0..s0 + s1).map(|b| (b, b)).collect();
        cells.extend(obs.iter().map(|&(p, c)| (p as usize, s0 + c as usize)));
        let p = crate::simple_lm::partition_idx(&part);
        let pattern = arael_faer::bsc::SymbolicSparseBlockColMat::covering(p.clone(), p, cells.len(), |k| cells[k]);
        assert!(Columns::new(&pattern).long.len() == 2, "both cameras' columns have a directory");
        let r = Resolver::new(&pattern);
        let one = tiles(&shape, &st, &[s0, s1], &[nrows, nrows], &r, (1, usize::MAX));
        assert_eq!(one.whole, [true, true]);
        assert_eq!(tiles(&shape, &st, &[s0, s1], &[nrows, nrows], &r, (4, 1)), one);
        let mut resolve = r.clone();
        for (k, &(p, c)) in obs.iter().enumerate() {
            for x in 0..2 {
                let rec = &one.cross[x][2 * k..2 * k + 2];
                if (5..8).contains(&p) {
                    assert_eq!((rec, one.cross_block[x][k]), (&[0u32, 0][..], NO_BLOCK), "slot {k}: a point fixed throughout");
                    continue;
                }
                let (base, stride, bl) = resolve.resolve_tile_block(p as usize, s0 + c as usize);
                assert_eq!((rec, one.cross_block[x][k]), (&[base as u32, stride as u32][..], bl as u32), "slot {k} of array {x}");
            }
        }
    }

    /// A cross tile between entities grouped into blocks of H (a block of
    /// two entities of the two tables, either first) is the one the
    /// resolver gives: every pair of slots, the sides in both orders.
    #[test]
    fn a_tile_between_grouped_entities_is_the_resolvers() {
        // scalars: A0 0-1, B0 2 | A1 3-4 | B1 5 | A2 6-7, B2 8 | B3 9, A3 10-11
        let a_idx: Vec<u32> = vec![0, 1, 3, 4, 6, 7, 10, 11];
        let b_idx: Vec<u32> = vec![2, 5, 8, 9];
        let part = [0usize, 3, 5, 6, 9, 12];
        let pairs: Vec<(u32, u32)> = (0..4).flat_map(|a| (0..4).map(move |b| (a, b))).collect();
        let n = pairs.len();
        let shape = DeviceShape {
            entities: vec![2, 1],
            references: Vec::new(),
            crosses: 2,
            constraints: vec![
                DeviceConstraint { data: 0, wide_data: 0, rows: 1, sides: vec![0, 1], pairs: vec![(0, 1, 0)] },
                DeviceConstraint { data: 0, wide_data: 0, rows: 1, sides: vec![1, 0], pairs: vec![(0, 1, 1)] },
            ],
            entity_data: vec![0, 0],
            root_data: 0,
        };
        let rows: Vec<u32> = pairs.iter().enumerate().flat_map(|(k, &(a, b))| [a, b, k as u32]).collect();
        let swapped: Vec<u32> = pairs.iter().enumerate().flat_map(|(k, &(a, b))| [b, a, k as u32]).collect();
        let st = DeviceStructure { idx: vec![a_idx.clone(), b_idx.clone()], rows: vec![rows, swapped], keep: vec![vec![true; n]; 2], ..Default::default() };
        // every cell: the pattern is dense
        let cells: Vec<(usize, usize)> = (0..12).flat_map(|j| (0..=j).map(move |i| (i, j))).collect();
        let p = crate::simple_lm::partition_idx(&part);
        let pattern = arael_faer::bsc::SymbolicSparseBlockColMat::covering(p.clone(), p, cells.len(), |k| cells[k]);
        let r = Resolver::new(&pattern);
        let t = tiles(&shape, &st, &[4, 4], &[n, n], &r, (1, usize::MAX));
        assert_eq!(t.whole, [false, false]);
        let mut resolve = r.clone();
        for (k, &(a, b)) in pairs.iter().enumerate() {
            let (ra, rb) = (a_idx[2 * a as usize] as usize, b_idx[b as usize] as usize);
            let (base, stride, bl) = resolve.resolve_tile_block(ra.min(rb), ra.max(rb));
            for x in 0..2 {
                assert_eq!((&t.cross[x][2 * k..2 * k + 2], t.cross_block[x][k]), (&[base as u32, stride as u32][..], bl as u32), "pair {a} {b}, array {x}");
            }
        }
    }

    /// The tiles looked up, the instances grouped, H's cells listed and the
    /// structure written on several threads equal the ones on one: two
    /// entity tables (three and two parameters a slot, some fixed
    /// throughout), a cross constraint between them, every row a lookup,
    /// and a one-sided constraint on the second table.
    /// A device root of nested containers: entity table 0 in an arena (a
    /// `None` a free slot) and in a vector, each entity with its instances;
    /// instance `(w, on)` of constraint 0 when `on`, and of constraint 1.
    struct Nested {
        arena: Vec<Option<Vec<(u32, bool)>>>,
        vector: Vec<Vec<(u32, bool)>>,
        threaded: bool,
        omit_rows: bool,
    }

    impl Nested {
        fn slots(&self) -> usize {
            self.arena.iter().flatten().count()
        }

        /// The entities under `units` of `walk` and their slots.
        fn under(&self, walk: usize, units: (u32, u32)) -> Vec<(usize, &Vec<(u32, bool)>)> {
            let range = |n: usize| (units.0 as usize).min(n)..(units.1 as usize).min(n);
            if walk.is_multiple_of(2) {
                let r = range(self.arena.len());
                let before = self.arena[..r.start].iter().flatten().count();
                self.arena[r].iter().flatten().enumerate().map(|(k, e)| (before + k, e)).collect()
            } else {
                let r = range(self.vector.len());
                self.vector[r.clone()].iter().enumerate().map(|(k, e)| (self.slots() + r.start + k, e)).collect()
            }
        }
    }

    impl DeviceRoot<f64> for Nested {
        fn device_shape(&self) -> DeviceShape {
            DeviceShape {
                entities: vec![2],
                references: Vec::new(),
                crosses: 0,
                constraints: vec![
                    DeviceConstraint { data: 1, wide_data: 0, rows: 1, sides: vec![0, 0], pairs: Vec::new() },
                    DeviceConstraint { data: 0, wide_data: 0, rows: 1, sides: vec![0], pairs: Vec::new() },
                ],
                entity_data: vec![0],
                root_data: 0,
            }
        }
        fn device_update(&mut self, _: &[f64]) {}
        fn device_walks(&self) -> Vec<DeviceWalk> {
            let units = [self.arena.len() as u32, self.vector.len() as u32];
            let over = [WalkOver::Entities(0), WalkOver::Instances(&[0, 1])];
            over.into_iter().flat_map(|over| units.map(|units| DeviceWalk { units, over })).collect()
        }
        fn device_under(&self, walk: usize, units: (u32, u32)) -> u64 {
            let all = if walk.is_multiple_of(2) { self.arena.len() } else { self.vector.len() } as u32;
            match walk {
                // slots, free ones too
                0 | 1 => units.1.min(all).saturating_sub(units.0) as u64,
                _ => self.under(walk, units).iter().map(|(_, e)| e.len() as u64).sum(),
            }
        }
        fn device_structure(&self, walk: usize, units: (u32, u32), s: &mut StructurePart<'_>) {
            for (slot, e) in self.under(walk, units) {
                if walk < 2 {
                    assert!(s.entity(slot as u32, [2 * slot as u32, 2 * slot as u32 + 1]));
                    continue;
                }
                for &(w, on) in e {
                    if s.keep(0, on) {
                        s.row(0, [slot as u32, w]);
                    }
                    if s.keep(1, true) && !self.omit_rows {
                        s.row(1, [w]);
                    }
                }
            }
        }
        fn device_values(&self, walk: usize, units: (u32, u32), w: &mut DeviceWriter<'_, f64>) {
            let under = self.under(walk, units);
            if walk < 2 {
                assert_eq!(under.iter().map(|&(slot, _)| slot).collect::<Vec<_>>(), w.slots(0).collect::<Vec<_>>());
                under.iter().for_each(|&(slot, e)| w.fixed(0, slot, [slot as f64, e.len() as f64]));
                return;
            }
            let (keep, mut row) = w.instances(0);
            let all: Vec<(u32, bool)> = under.into_iter().flat_map(|(_, e)| e.iter().copied()).collect();
            assert_eq!(keep, all.iter().map(|o| o.1).collect::<Vec<_>>());
            for (word, _) in all.into_iter().filter(|o| o.1) {
                w.instance(0, row, [word as f64], []);
                row += 1;
            }
        }
        fn device_root_data(&self, _: &mut DeviceWriter<'_, f64>) {}
        fn device_threaded(&self) -> bool {
            self.threaded
        }
        fn device_run(&self, threads: usize, task: &(dyn Fn(&dyn DeviceRoot<f64>) + Sync)) {
            assert!(self.threaded || threads <= 1, "a root of one thread");
            crate::store::run_indexed(self, threads > 1, &mut vec![(); threads], |root, _, _| task(root));
        }
        fn device_cpp(&self) -> &'static str {
            ""
        }
        fn device_name(&self) -> &'static str {
            "Nested"
        }
        fn device_restore<'r>(&mut self, _: &mut dyn FnMut(u32) -> Option<crate::model::Reference<'r>>) {}
    }

    /// `marks` entities in the arena, a free slot after every fifth, and 200
    /// in the vector, with 0 to 6 instances each, one of them with 400.
    fn nested(marks: usize) -> Nested {
        let mut word = 0;
        let mut entity = |n: usize| -> Vec<(u32, bool)> {
            (0..n)
                .map(|_| {
                    word += 1;
                    (word, word % 4 != 0)
                })
                .collect()
        };
        let mut arena = Vec::new();
        for k in 0..marks {
            arena.push(Some(entity(if k == 7 { 400 } else { k * 5 % 7 })));
            if k % 5 == 0 {
                arena.push(None);
            }
        }
        Nested { arena, vector: (0..200).map(|k| entity(k % 3)).collect(), threaded: true, omit_rows: false }
    }

    #[test]
    #[should_panic(expected = "wrong number of indices per entity")]
    fn a_short_entity_record_is_rejected_before_compaction() {
        let root = nested(4);
        let mut shape = root.device_shape();
        shape.entities[0] = 3; // Nested writes two indices per entity.
        walk_structure(&root, &shape, &root.device_walks(), (1, 1));
    }

    #[test]
    #[should_panic(expected = "wrong number of words per row")]
    fn a_short_instance_record_is_rejected_before_compaction() {
        let root = nested(4);
        let mut shape = root.device_shape();
        shape.constraints[0].sides.push(0);
        walk_structure(&root, &shape, &root.device_walks(), (1, 1));
    }

    #[test]
    #[should_panic(expected = "expected one row per kept instance")]
    fn a_kept_instance_requires_a_row() {
        let mut root = nested(4);
        root.omit_rows = true;
        structure_of(&root, (4, 1));
    }

    #[test]
    #[should_panic(expected = "entity index count overflow")]
    fn an_oversized_table_is_rejected_before_reserving_indices() {
        let root = nested(4);
        let mut shape = root.device_shape();
        shape.entities[0] = usize::MAX;
        walk_structure(&root, &shape, &root.device_walks(), (1, 1));
    }

    #[test]
    #[should_panic(expected = "constraint 0 occurs twice in one device walk")]
    fn a_walk_cannot_reserve_the_same_constraint_twice() {
        let root = nested(0);
        let mut walks = root.device_walks();
        walks[2].over = WalkOver::Instances(&[0, 0, 1]);
        walk_structure(&root, &root.device_shape(), &walks, (1, 1));
    }

    fn entity_part(e: usize) -> WalkPart {
        WalkPart { walk: e, units: (0, 1), over: WalkOver::Entities(e), seen: vec![0..1], kept: vec![0..1] }
    }

    fn two_tables() -> ValueColumns {
        ValueColumns {
            fixed: vec![(0, 1, 1), (8, 1, 1)],
            data: vec![(16, 16), (32, 16)],
            refr: vec![(48, 4, 0, Wide::F64.into()), (80, 4, 1, Wide::F64.into())],
            root: (0, 0),
            inst: Vec::new(),
            wide: Wide::F64,
        }
    }

    #[test]
    fn a_writer_cannot_use_another_tables_slot() {
        let (cols, places) = (two_tables(), Places::default());
        let part = entity_part(0);
        for field in 0..3 {
            let mut out = [0u8; 112];
            let bytes = arael_faer::pool::SharedMut(out.as_mut_ptr());
            // SAFETY: one writer with a live buffer covering both tables.
            let mut w = unsafe { DeviceWriter::<f64>::new(bytes, out.len(), &cols, &places, &[], Some(&part)) };
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match field {
                0 => w.fixed(1, 0, [1.0]),
                1 => w.entity_data(1, 0, [1u32; 4]),
                _ => w.reference(1, 0, [1.0; 4]),
            }));
            assert!(result.is_err(), "field {field} accepted another table's slot");
            assert_eq!(out, [0; 112]);
        }
    }

    #[test]
    fn two_tables_write_their_own_slot_zero_in_parallel() {
        let (cols, places) = (two_tables(), Places::default());
        let mut out = [0u64; 14];
        let bytes = arael_faer::pool::SharedMut(out.as_mut_ptr().cast::<u8>());
        let len = core::mem::size_of_val(&out);
        let mut parts = [entity_part(0), entity_part(1)];
        arael_faer::pool::run_over(&mut parts, |e, part| {
            // SAFETY: the two parts own distinct columns in the live buffer.
            let mut w = unsafe { DeviceWriter::<f64>::new(bytes, len, &cols, &places, &[], Some(part)) };
            let x = e as f64 + 1.0;
            w.fixed(e, 0, [x]);
            w.entity_data(e, 0, [10 + e as u64; 2]);
            w.reference(e, 0, [x + 2.0; 4]);
        });
        assert_eq!(&out[..2], &[1.0f64.to_bits(), 2.0f64.to_bits()]);
        assert_eq!(&out[2..6], &[10, 10, 11, 11]);
        assert_eq!(&out[6..10], &[3.0f64.to_bits(); 4]);
        assert_eq!(&out[10..], &[4.0f64.to_bits(); 4]);
    }

    /// The structure and the values written part by part on several threads
    /// are the single walk's, whatever the parts: free slots and dropped
    /// instances leave no gap.
    #[test]
    fn walks_on_several_threads_give_the_walk_on_one() {
        let values = |root: &Nested, st: &DeviceStructure| -> Vec<f64> {
            let (slots, rows) = (st.idx[0].len() / 2, st.rows[0].len() / 2);
            let mut out = vec![f64::NAN; 2 * slots + rows];
            let cols = ValueColumns { fixed: vec![(0, 2, slots)], data: vec![(0, 0)], refr: Vec::new(), root: (0, 0), inst: vec![(vec![16 * slots], Vec::new(), rows), (Vec::new(), Vec::new(), 0)], wide: Wide::F64 };
            let bytes = arael_faer::pool::SharedMut(out.as_mut_ptr() as *mut u8);
            let (len, places) = (8 * out.len(), Places::default());
            let mut parts: Vec<&WalkPart> = st.parts.parts.iter().collect();
            over_root(root, st.parts.threads, &mut parts, |root, part| {
                // SAFETY: a writer a part, of a buffer that outlives them.
                root.device_values(part.walk, part.units, &mut unsafe { DeviceWriter::new(bytes, len, &cols, &places, &st.keep, Some(*part)) });
            });
            out
        };
        for marks in [0, 1, 40, 3000] {
            let root = nested(marks);
            let one = structure_of(&root, (1, usize::MAX));
            assert_eq!((one.parts.parts.len(), one.parts.threads), (4, 1), "a part a walk on one thread");
            assert_eq!(one.idx[0], (0..2 * (marks + 200) as u32).collect::<Vec<_>>());
            assert_eq!(one.keep[0].iter().filter(|k| **k).count() * 2, one.rows[0].len());
            assert_eq!(one.rows[1], (1..=one.rows[1].len() as u32).collect::<Vec<_>>());
            let expect = values(&root, &one);
            assert!(expect.iter().all(|v| !v.is_nan()));
            for threads in 2..=8 {
                let st = structure_of(&root, (threads, 1));
                assert_eq!(st.parts.threads, threads, "{marks} marks");
                assert_eq!((&st.idx, &st.rows, &st.keep), (&one.idx, &one.rows, &one.keep), "{marks} marks on {threads} threads");
                assert_eq!(values(&root, &st), expect, "{marks} marks on {threads} threads");
            }
        }
    }

    /// A root that several threads may not read is walked on one, and so is
    /// one too small for two threads' least work.
    #[test]
    fn a_root_that_is_not_threaded_or_is_small_is_walked_on_one_thread() {
        let mut root = nested(3000);
        let work = 3600 + 200 + root.arena.iter().flatten().chain(&root.vector).map(|e| e.len()).sum::<usize>();
        assert_eq!(structure_of(&root, (8, 1)).parts.threads, 8);
        assert!(structure_of(&root, (8, work / 3)).parts.threads.abs_diff(3) <= 1, "about three threads' work, from a sample");
        assert_eq!(structure_of(&root, (8, work)).parts.parts.len(), 4);
        root.threaded = false;
        let st = structure_of(&root, (8, 1));
        assert_eq!((st.parts.threads, st.parts.parts.len()), (1, 4));
    }

    /// Two sides with few combinations of slots list each once in H's
    /// cells, the others once an instance: poses, points and two camera
    /// models, a point and a model fixed. The cells are those of every pair
    /// of every instance, on any number of threads.
    #[test]
    fn sides_with_few_combinations_list_each_cell_once() {
        let (poses, points, models, n) = (40usize, 90usize, 2usize, 600usize);
        let mut idx: Vec<Vec<u32>> = vec![(0..6 * poses as u32).collect(), (240..240 + 3 * points as u32).collect(), (510..510 + 2 * models as u32).collect()];
        idx[1][21..24].fill(FIXED);
        idx[2][2..4].fill(FIXED);
        let shape = DeviceShape {
            entities: vec![6, 3, 2],
            references: Vec::new(),
            crosses: 3,
            constraints: vec![DeviceConstraint { data: 0, wide_data: 0, rows: 2, sides: vec![0, 1, 2], pairs: vec![(0, 1, 0), (0, 2, 1), (1, 2, 2)] }],
            entity_data: vec![0; 3],
            root_data: 0,
        };
        let rec = |k: usize| [k * 7 % poses, (k * k + 3 * k) % points, (k / 5) % models];
        let w = shape.constraints[0].words();
        let rows: Vec<u32> = (0..n).flat_map(|k| rec(k).map(|s| s as u32).into_iter().chain((3..w).map(move |_| k as u32))).collect();
        let st = DeviceStructure { idx: idx.clone(), rows: vec![rows], keep: vec![vec![true; n]], ..Default::default() };
        let first = |t: usize, s: usize| Some(idx[t][s * shape.entities[t]]).filter(|&i| i != FIXED);
        let mut want: Vec<(u32, u32)> = (0..3).flat_map(|t| (0..[poses, points, models][t]).filter_map(move |s| first(t, s).map(|i| (i, i)))).collect();
        let live = want.len();
        assert_eq!(live, poses + points + models - 2);
        for k in 0..n {
            let r = rec(k);
            want.extend([(0, 1), (0, 2), (1, 2)].into_iter().filter_map(|(i, j)| Some((first(i, r[i])?, first(j, r[j])?))));
        }
        want.sort_unstable();
        want.dedup();
        let few: std::collections::HashSet<(usize, usize, usize)> = (0..n).flat_map(|k| [(0, rec(k)[0], rec(k)[2]), (1, rec(k)[1], rec(k)[2])]).collect();
        for par in [(1, usize::MAX), (3, 50), (8, 1)] {
            let mut got = vec![(9, 9)];
            cells_of(&shape, &st, &mut got, par);
            assert_eq!(got.remove(0), (9, 9), "what the list held stays");
            assert_eq!(got.len(), live + n + few.len(), "{par:?}: the poses' and points' pair an instance, the others once each");
            got.sort_unstable();
            got.dedup();
            assert!(got == want, "{par:?}");
        }
    }

    #[test]
    fn the_layout_on_several_threads_is_the_layout_on_one() {
        let (s0, s1, nrows) = (50usize, 70usize, 300usize);
        let mut idx0: Vec<u32> = (0..3 * s0 as u32).collect();
        let mut idx1: Vec<u32> = (0..2 * s1 as u32).map(|i| 3 * s0 as u32 + i).collect();
        // entity 7 of the first table and entity 11 of the second fixed
        idx0[21..24].fill(FIXED);
        idx1[22..24].fill(FIXED);
        let cols: Vec<Vec<u32>> = vec![
            (0..nrows as u32).map(|k| k * 7 % s0 as u32).collect(),
            (0..nrows as u32).map(|k| k * 11 % s1 as u32).collect(),
            (0..nrows as u32).collect(),
        ];
        let shape = DeviceShape {
            entities: vec![3, 2],
            references: Vec::new(),
            crosses: 1,
            constraints: vec![
                DeviceConstraint { data: 0, wide_data: 0, rows: 1, sides: vec![0, 1], pairs: vec![(0, 1, 0)] },
                DeviceConstraint { data: 0, wide_data: 0, rows: 1, sides: vec![1], pairs: Vec::new() },
            ],
            entity_data: vec![0, 0],
            root_data: 0,
        };
        let rows: Vec<u32> = (0..nrows).flat_map(|k| [cols[0][k], cols[1][k], cols[2][k]]).collect();
        let priors: Vec<u32> = (0..40).map(|k| k * 3 % s1 as u32).collect();
        let st = DeviceStructure { idx: vec![idx0, idx1], rows: vec![rows, priors], keep: vec![vec![true; nrows], vec![true; 40]], ..Default::default() };
        // one block per entity, the diagonal blocks and the coupled pairs
        let mut part = vec![0usize];
        for k in 0..s0 + s1 {
            part.push(part[k] + if k < s0 { 3 } else { 2 });
        }
        let mut cells: Vec<(usize, usize)> = (0..s0 + s1).map(|b| (b, b)).collect();
        for (&a, &b) in cols[0].iter().zip(&cols[1]) {
            cells.push((a as usize, s0 + b as usize));
        }
        cells.sort_unstable();
        cells.dedup();
        // one scalar coordinate per block cell, its first
        let p = crate::simple_lm::partition_idx(&part);
        let pattern = arael_faer::bsc::SymbolicSparseBlockColMat::covering(p.clone(), p, cells.len(), |k| (part[cells[k].0], part[cells[k].1]));
        let r = Resolver::new(&pattern);
        let one = tiles(&shape, &st, &[s0, s1], &[nrows], &r, (1, usize::MAX));
        let many = tiles(&shape, &st, &[s0, s1], &[nrows], &r, (4, 1));
        assert_eq!(one, many);
        // each kind of work split while the others are not, and the
        // minimums the layout takes
        let none = usize::MAX;
        let mixes = [
            TilesMin { entity: 1, cross: none, cheap: none },
            TilesMin { entity: none, cross: 1, cheap: none },
            TilesMin { entity: none, cross: none, cheap: 1 },
            TilesMin { entity: 1, cross: 1, cheap: none },
            TILES_MIN,
        ];
        for min in mixes {
            assert_eq!(tiles(&shape, &st, &[s0, s1], &[nrows], &r, (4, min)), one, "{min:?}");
        }
        // every slot's tile is the one the resolver gives its two entities
        // from their first live indices
        let agrees = |t: &Tiles, r: &Resolver<'_>| {
            let mut resolve = r.clone();
            for k in 0..nrows {
                let (a, b) = (cols[0][k] as usize, cols[1][k] as usize);
                let rec = &t.cross[0][2 * k..2 * k + 2];
                if a == 7 || b == 11 {
                    assert_eq!((rec, t.cross_block[0][k]), (&[0u32, 0][..], NO_BLOCK), "slot {k}: a side fixed throughout");
                    continue;
                }
                let (base, stride, bl) = resolve.resolve_tile_block(3 * a, 3 * s0 + 2 * b);
                assert_eq!((rec, t.cross_block[0][k]), (&[base as u32, stride as u32][..], bl as u32), "slot {k}");
            }
        };
        agrees(&one, &r);
        // the first two entities in one block of H: the first table's
        // tiles are not whole blocks, and its pairs' tiles are parts of
        // theirs
        let mut part2 = vec![0usize, 6];
        for k in 2..s0 + s1 {
            part2.push(part2[k - 1] + if k < s0 { 3 } else { 2 });
        }
        let coords: Vec<(usize, usize)> = (0..s0)
            .map(|a| (3 * a, 3 * a))
            .chain((0..s1).map(|b| (3 * s0 + 2 * b, 3 * s0 + 2 * b)))
            .chain((0..nrows).map(|k| (3 * cols[0][k] as usize, 3 * s0 + 2 * cols[1][k] as usize)))
            .collect();
        let p2 = crate::simple_lm::partition_idx(&part2);
        let pattern2 = arael_faer::bsc::SymbolicSparseBlockColMat::covering(p2.clone(), p2, coords.len(), |k| coords[k]);
        let r2 = Resolver::new(&pattern2);
        let loose = tiles(&shape, &st, &[s0, s1], &[nrows], &r2, (1, usize::MAX));
        assert_eq!(loose.whole, [false, true]);
        assert_eq!(tiles(&shape, &st, &[s0, s1], &[nrows], &r2, (4, 1)), loose);
        agrees(&loose, &r2);
        // the rows in another order name their slots out of order: the same tiles
        let reversed: Vec<u32> = (0..nrows).rev().flat_map(|k| [cols[0][k], cols[1][k], cols[2][k]]).collect();
        let st_rev = DeviceStructure { idx: st.idx.clone(), rows: vec![reversed, st.rows[1].clone()], keep: st.keep.clone(), ..Default::default() };
        for par in [(1, usize::MAX), (4, 1)] {
            assert_eq!(tiles(&shape, &st_rev, &[s0, s1], &[nrows], &r, par), one, "{par:?}");
        }
        for min in mixes {
            assert_eq!(tiles(&shape, &st_rev, &[s0, s1], &[nrows], &r, (4, min)), one, "{min:?}");
        }
        // three rows a slot, in runs that straddle the threads' ranges (43
        // rows each), and the same rows reversed
        let run_rows = |order: &mut dyn Iterator<Item = usize>| -> Vec<u32> { order.flat_map(|k| [cols[0][k / 3], cols[1][k / 3], (k / 3) as u32]).collect() };
        let st_runs = DeviceStructure { idx: st.idx.clone(), rows: vec![run_rows(&mut (0..nrows)), st.rows[1].clone()], keep: st.keep.clone(), ..Default::default() };
        let st_runs_rev = DeviceStructure { idx: st.idx.clone(), rows: vec![run_rows(&mut (0..nrows).rev()), st.rows[1].clone()], keep: st.keep.clone(), ..Default::default() };
        let runs = tiles(&shape, &st_runs, &[s0, s1], &[nrows / 3], &r, (1, usize::MAX));
        assert_eq!(runs.cross[0][..], one.cross[0][..CROSS_WORDS * (nrows / 3)], "slot k of the runs is slot k of the rows");
        assert_eq!(tiles(&shape, &st_runs, &[s0, s1], &[nrows / 3], &r, (7, 1)), runs);
        for par in [(1, usize::MAX), (7, 1)] {
            assert_eq!(tiles(&shape, &st_runs_rev, &[s0, s1], &[nrows / 3], &r, par), runs, "{par:?}");
        }
        for min in mixes {
            assert_eq!(tiles(&shape, &st_runs, &[s0, s1], &[nrows / 3], &r, (7, min)), runs, "{min:?}");
            assert_eq!(tiles(&shape, &st_runs_rev, &[s0, s1], &[nrows / 3], &r, (7, min)), runs, "{min:?}");
        }
        // the fixed entities have no tile, the others one each, all of its block
        assert_eq!(one.entity[0][21..24], [0, 0, 0]);
        assert!(one.entity[0][..21].chunks(3).all(|t| t[1] > 0));
        assert_eq!(one.whole, [true, true]);
        // a cross slot's tile is in its block, and the slots of a block share it
        for (t, b) in one.cross.iter().zip(&one.cross_block) {
            for (s, &blk) in b.iter().enumerate() {
                if blk == NO_BLOCK {
                    assert_eq!(t[2 * s + 1], 0, "slot {s} has no tile");
                } else {
                    assert!(pattern.val_range(blk as usize).contains(&(t[2 * s] as usize)), "slot {s}: its tile in its block");
                }
            }
        }
        let owners = all_tile_owners(&one, pattern.nblocks(), (1, usize::MAX));
        // H's cells from the structure, every one a block of the pattern
        let cells_with = |par| {
            let mut out = Vec::new();
            cells_of(&shape, &st, &mut out, par);
            out
        };
        let cells_one = cells_with((1, usize::MAX));
        assert_eq!(cells_with((4, 7)), cells_one);
        assert_eq!(cells_one.len(), s0 + s1 - 2 + nrows);
        assert!(cells_one.iter().all(|&(i, j)| pattern.block_of_scalar(i as usize, j as usize).is_some()));
        // the structure columns, a job per column and in ranges of 7 instances
        let mut t = tiles(&shape, &st, &[s0, s1], &[nrows], &r, (1, usize::MAX));
        // no parameter is fixed in every entity: all 3 x 2 entries are live,
        // and every entry of each side's tiles and gradients; the records
        // hold every partial
        let live = live_params(&shape, &st);
        let geometry = record_geometry(&shape, &live);
        assert_eq!(geometry, vec![vec![6, 1, 3, 4, 2], vec![3, 1, 2]]);
        let layout = Layout::new(columns(&shape, &[s0, s1], &[nrows], &[nrows, 40], &geometry, 8, Values::of(8, Wide::F64)));
        let offset = layout.index();
        assert_eq!(layout.records_at, offset["C0_REC"]);
        assert!(layout.defines().contains(&format!("#define ARAEL_COL_C0_REC {}\n", layout.columns.len() - 4)));
        assert!(offset["C0_PART"] < layout.records_at && offset["C1_PART"] < layout.records_at);
        assert!(offset["C1_REC"] > layout.records_at);
        let xlive = cross_entries(&shape, &live);
        assert_eq!(xlive, vec![vec![vec![0, 1 << 16, 1, 1 | 1 << 16, 2, 2 | 1 << 16]], vec![]]);
        let elive = side_entries(&shape, &live);
        assert_eq!(elive, vec![vec![(0..9).collect::<Vec<u32>>(), (0..5).collect()], vec![(0..5).collect()]]);
        let mut words = vec![0u64; layout.structure_bytes.div_ceil(8)];
        let image: &mut [u8] = arael_gpu::bytemuck::cast_slice_mut(&mut words);
        groups(image, &layout, &shape, &st, &owners, (1, usize::MAX, 1));
        stores(&shape, &Starts::of(image, &layout, &shape), &mut t, pattern.nblocks());
        let write = |(threads, min, split)| {
            let mut words = vec![0u64; layout.structure_bytes.div_ceil(8)];
            let image: &mut [u8] = arael_gpu::bytemuck::cast_slice_mut(&mut words);
            groups(image, &layout, &shape, &st, &owners, (threads, min, split));
            let refs = write_structure(image, &offset, &shape, &st, &[s0, s1], &t, (&elive, &xlive, &geometry), (threads, min));
            (image.to_vec(), refs)
        };
        let image_one = write((1, usize::MAX, 1));
        // four passes: side by side, on two threads two each, on eight one
        // each, or each constraint's on all the threads
        for threads in [2, 4, 8] {
            for split in [usize::MAX, 1] {
                assert_eq!(write((threads, 7, split)), image_one, "{threads} threads, split {split}");
            }
        }
        let inst = |name: &str| {
            let c = layout.columns.iter().position(|c| c.name == name).unwrap();
            let start = layout.offsets[c];
            image_one.0[start..start + 4 * layout.columns[c].len].as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect::<Vec<u32>>()
        };
        assert_eq!((inst("C1_INST0").len(), inst("C1_OFF0")[s1]), (40, 40));
        for (side, col) in cols[..2].iter().enumerate() {
            let (off, inst) = (inst(&format!("C0_OFF{side}")), inst(&format!("C0_INST{side}")));
            for (s, range) in off.windows(2).enumerate() {
                assert!(inst[range[0] as usize..range[1] as usize].iter().all(|&o| col[o as usize] == s as u32), "side {side}, slot {s}");
            }
        }
        for (i, col) in cols[..2].iter().enumerate() {
            let start = offset[&format!("C0_S{i}")];
            let slots = &image_one.0[start..start + 4 * nrows];
            assert!(slots.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).eq(col.iter().copied()));
        }
        let live0 = &image_one.0[offset["C0_XLIVE0"]..offset["C0_XLIVE0"] + 4 * 6];
        assert!(live0.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).eq(xlive[0][0].iter().copied()));
        let geo0 = &image_one.0[offset["C0_RGEO"]..offset["C0_RGEO"] + 4 * 5];
        assert!(geo0.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).eq(geometry[0].iter().copied()));
        // the records, then a tail as wide as the widest entity
        assert_eq!(layout.columns.iter().find(|c| c.name == "C0_REC").map(|c| c.len), Some(nrows * 6 + 3));
    }

    /// The passes of a constraint on several threads group its instances as
    /// a pass on one thread does: few slots and many, one, a slot without
    /// instances, one that holds most of them, slots in order and not,
    /// through owners, fewer instances than threads.
    #[test]
    fn grouping_passes_on_several_threads_are_the_ones_on_one() {
        let mut seed = 7u64;
        let mut rand = |n: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) as usize % n) as u32
        };
        let n = 60_000;
        let many = 3 * DIRECT_SLOTS + 5;
        let words: Vec<(&str, usize, Vec<u32>)> = vec![
            ("one slot", 1, vec![0; n]),
            ("few slots", 300, (0..n).map(|_| rand(299)).collect()),
            ("few slots in order", 300, (0..n).map(|o| (o / 210) as u32).collect()),
            ("in order but for one", 300, (0..n).map(|o| if o == 30_000 { 0 } else { (o / 210) as u32 }).collect()),
            ("the most slots of the direct form", DIRECT_SLOTS, (0..n).map(|_| rand(DIRECT_SLOTS)).collect()),
            ("the fewest of the other", DIRECT_SLOTS + 1, (0..n).map(|_| rand(DIRECT_SLOTS + 1)).collect()),
            ("many slots", many, (0..n).map(|_| rand(many)).collect()),
            ("many slots in order", many, (0..n).map(|o| (o + o / 7) as u32).collect()),
            ("a slot an instance", n, (0..n as u32).collect()),
            ("most in one of many", many, (0..n).map(|o| if o % 5 == 0 { rand(many) } else { 70_000 }).collect()),
            ("the last of many alone", many, vec![many as u32 - 1; n]),
        ];
        let width = words.len();
        // owners: each slot's is the even one at or below it
        let owners: Vec<u32> = (0..many as u32).map(|s| s & !1).collect();
        let mut work = Vec::new();
        for n in [n, 5, 1, 0] {
            let rows: Vec<u32> = (0..n).flat_map(|o| words.iter().map(move |w| w.2[o])).collect();
            let of: Vec<(SlotOf<'_>, usize)> = (0..width)
                .flat_map(|word| [None, Some(&owners[..])].map(|owners| (SlotOf { rows: &rows, width, word, owners }, words[word].1)))
                .collect();
            let fresh = || of.iter().map(|&(_, slots)| (vec![7u32; slots + 1], vec![7u32; n])).collect::<Vec<_>>();
            let mut want = fresh();
            for (&(of, slots), (ptr, inst)) in of.iter().zip(&mut want) {
                by_slot(of, ptr, inst);
                assert_eq!((ptr[0], ptr[slots]), (0, n as u32));
                of.each(0..n, |o, s| assert!(inst[ptr[s] as usize..ptr[s + 1] as usize].binary_search(&(o as u32)).is_ok(), "{}: instance {o} at slot {s}", words[of.word].0));
            }
            for threads in [1, 2, 3, 8] {
                let mut got = fresh();
                let mut passes: Vec<Pass<'_>> = of.iter().zip(&mut got).map(|(&(of, _), (ptr, inst))| Pass { of, ptr, inst }).collect();
                by_slots_on(threads, &mut passes, &mut work);
                for ((of, _), (got, want)) in of.iter().zip(got.iter().zip(&want)) {
                    assert!(got == want, "{}, owners {}, {n} instances, {threads} threads", words[of.word].0, of.owners.is_some());
                }
            }
        }
    }

    /// A record holds each side's partials up to its last parameter live in
    /// some entity: parameters fixed everywhere past it are left out, one
    /// before it kept, a side fixed throughout holds none.
    #[test]
    fn a_records_sides_end_at_their_last_live_parameter() {
        let shape = DeviceShape {
            entities: vec![4, 3, 2],
            references: Vec::new(),
            crosses: 0,
            constraints: vec![
                DeviceConstraint { data: 0, wide_data: 0, rows: 2, sides: vec![0, 1, 2], pairs: Vec::new() },
                DeviceConstraint { data: 0, wide_data: 0, rows: 1, sides: vec![2, 0], pairs: Vec::new() },
            ],
            entity_data: vec![0, 0, 0],
            root_data: 0,
        };
        // table 0: parameters 0 and 2 live somewhere, 1 and 3 fixed
        // everywhere; table 1: fixed throughout; table 2: all live
        let st = DeviceStructure {
            idx: vec![vec![0, FIXED, FIXED, FIXED, FIXED, FIXED, 1, FIXED], vec![FIXED; 6], vec![2, 3, 4, 5]],
            rows: vec![Vec::new(), Vec::new()],
            keep: vec![Vec::new(), Vec::new()],
            ..Default::default()
        };
        let geometry = record_geometry(&shape, &live_params(&shape, &st));
        // a row: the residual, table 0's first 3 partials, none of table 1,
        // table 2's 2
        assert_eq!(geometry, vec![vec![6, 1, 3, 4, 0, 4, 2], vec![6, 1, 2, 3, 3]]);
    }

    /// A side of many instances takes the warps when its live entries, in
    /// whole chunks, fill at most half of its entity's entries.
    #[test]
    fn entities_of_few_live_entries_take_the_warps() {
        // a 16-parameter camera, 152 entries: 2, 4, 8 and 16 parameters live
        assert!(warp_chunks_pay(152, 5));
        assert!(warp_chunks_pay(152, 14));
        assert!(warp_chunks_pay(152, 44));
        assert!(!warp_chunks_pay(152, 152));
        // a pose (27 entries) and a 9-parameter camera (54), all live
        assert!(!warp_chunks_pay(27, 27));
        assert!(!warp_chunks_pay(54, 54));
        // the 9-parameter camera with 3 (2 chunks) or 6 (4 chunks) live
        assert!(warp_chunks_pay(54, 9));
        assert!(!warp_chunks_pay(54, 27));
        // nothing live: no warps to launch
        assert!(warp_chunks_pay(27, 0));
    }

    /// A side of the warp form splits where its warps leave the device
    /// idle: into the parts that fill the device, each of 32 instances of
    /// a slot at least, 16,384 warps in all at most.
    #[test]
    fn split_warp_lists_that_leave_the_device_idle() {
        use SideSum::*;
        // an RTX 4090: 128 multiprocessors of 48 warps
        let side_sum = |instances, slots, entries, live| super::side_sum(instances, slots, entries, live, HeavySums::Blocks(THREADS), 6144);
        assert_eq!(side_sum(0, 0, 152, 5), Threads);
        assert_eq!(side_sum(4096, 1, 152, 0), Threads);
        assert_eq!(side_sum(63, 1, 152, 5), Threads);
        assert_eq!(side_sum(4096, 1, 54, 54), Blocks { threads: 256 });
        // parts of 32 instances at least
        assert_eq!(side_sum(64, 1, 152, 5), Split { parts: 2 });
        assert_eq!(side_sum(95, 1, 152, 5), Split { parts: 2 });
        assert_eq!(side_sum(96, 1, 152, 5), Split { parts: 3 });
        // a local bundle adjustment's 53 images of about 990 observations
        assert_eq!(side_sum(52_363, 53, 152, 5), Split { parts: 30 });
        // as many parts as fill the device: 6144 warps over 64 slots; the
        // ninth entry starts another chunk, doubling the warps
        for live in [7, 8] {
            assert_eq!(side_sum(4096 * 64, 64, 54, live), Split { parts: 96 });
        }
        assert_eq!(side_sum(4096 * 64, 64, 54, 9), Split { parts: 48 });
        // a launch that fills the device takes no split
        assert_eq!(side_sum(3072 * 1000, 3072, 152, 5), Split { parts: 2 });
        assert_eq!(side_sum(3073 * 1000, 3073, 152, 5), Warps);
        // a camera shared by 798,249 observations, two slots
        assert_eq!(side_sum(798_249, 2, 152, 5), Split { parts: 3072 });
        // the scratch's bound on a device of 100,000 warps
        let large = |instances, slots| super::side_sum(instances, slots, 54, 8, HeavySums::Blocks(THREADS), 100_000);
        assert_eq!(large(u32::MAX as usize, 1), Split { parts: 16384 });
        assert_eq!(large(u32::MAX as usize, 64), Split { parts: 256 });
    }

    /// A pair's cross tiles: a thread per slot below HEAVY_SIDE instances a
    /// slot, else warps, split by the sides' rule (split_parts).
    #[test]
    fn split_cross_lists_that_leave_the_device_idle() {
        use CrossSum::*;
        // an RTX 4090: 128 multiprocessors of 48 warps
        let cross_sum = |instances, slots, live| super::cross_sum(instances, slots, live, 6144);
        assert_eq!(cross_sum(0, 0, 12), Threads);
        assert_eq!(cross_sum(4096, 1, 0), Threads);
        // a point's tiles with a pose: one instance a slot
        assert_eq!(cross_sum(52_928, 52_928, 18), Threads);
        assert_eq!(cross_sum(63, 1, 12), Threads);
        assert_eq!(cross_sum(64, 1, 12), Split { parts: 2 });
        // a local bundle adjustment's 6 free images of about 8,800
        // observations, a pose and a 2-parameter camera: 12 warps
        assert_eq!(cross_sum(52_928, 6, 12), Split { parts: 275 });
        // the ninth entry starts another chunk, doubling the warps
        assert_eq!(cross_sum(4096 * 64, 64, 8), Split { parts: 96 });
        assert_eq!(cross_sum(4096 * 64, 64, 9), Split { parts: 48 });
        // a global one's 3,073 images fill the device
        assert_eq!(cross_sum(3073 * 1000, 3073, 6), Warps);
        // no split on a device taken to run no warps (device_check's form)
        assert_eq!(super::cross_sum(52_928, 6, 12, 0), Warps);
        // the scratch's bound on a device of 100,000 warps
        assert_eq!(super::cross_sum(u32::MAX as usize, 1, 8, 100_000), Split { parts: 16384 });
    }

    /// AMD's heavy sides: blocks of a wavefront where the slots give every
    /// SIMD (4 a CU) a block, larger where they do not, and on 8-byte
    /// values a thread per live entry for sides of fewer than
    /// THREADED_SIDE instances a slot once there are 8 x CUs x 64 threads.
    /// The shapes are the camera sums of BAL's Ladybug-49 and -372 and the
    /// pose sums of slam-bench's 1200-pose figure-eight on a 6-CU device.
    #[test]
    fn amd_sizes_heavy_blocks_by_slots_and_threads_wide_values_of_few_instances() {
        use SideSum::*;
        // 6 CUs of 48 warps
        let side_sum = |instances, slots, entries, live, heavy| super::side_sum(instances, slots, entries, live, heavy, 288);
        let wide = HeavySums::Sized { cus: 6, wide_values: true };
        let narrow = HeavySums::Sized { cus: 6, wide_values: false };
        for heavy in [wide, narrow] {
            assert_eq!(side_sum(49 * 650, 49, 54, 54, heavy), Blocks { threads: 64 });
            assert_eq!(side_sum(372 * 550, 372, 54, 54, heavy), Blocks { threads: 64 });
            assert_eq!(side_sum(1200 * 180, 1200, 27, 27, heavy), Blocks { threads: 64 });
            assert_eq!(side_sum(24 * 650, 24, 54, 54, heavy), Blocks { threads: 64 });
            assert_eq!(side_sum(23 * 650, 23, 54, 54, heavy), Blocks { threads: 128 });
            assert_eq!(side_sum(12 * 650, 12, 54, 54, heavy), Blocks { threads: 128 });
            assert_eq!(side_sum(11 * 650, 11, 54, 54, heavy), Blocks { threads: 256 });
            // below HEAVY_SIDE, and where warps pay, as on every device
            assert_eq!(side_sum(96 * 63, 96, 54, 54, heavy), Threads);
            assert_eq!(side_sum(16 * 4096, 16, 152, 5, heavy), Split { parts: 18 });
            assert_eq!(side_sum(6 * 400, 6, 152, 5, heavy), Split { parts: 12 });
            assert_eq!(side_sum(300 * 400, 300, 152, 5, heavy), Warps);
        }
        // the thread form: under THREADED_SIDE instances a slot, at least
        // 8 x 6 x 64 = 3072 threads (slots x live entries)
        assert_eq!(side_sum(96 * 96, 96, 54, 54, wide), Threads);
        assert_eq!(side_sum(96 * 96, 96, 54, 54, narrow), Blocks { threads: 64 });
        assert_eq!(side_sum(96 * 127, 96, 54, 54, wide), Threads);
        assert_eq!(side_sum(96 * 128, 96, 54, 54, wide), Blocks { threads: 64 });
        assert_eq!(side_sum(57 * 96, 57, 54, 54, wide), Threads);
        assert_eq!(side_sum(56 * 96, 56, 54, 54, wide), Blocks { threads: 64 });
        // fewer live entries take more slots for as many threads
        assert_eq!(side_sum(113 * 96, 113, 54, 27, wide), Blocks { threads: 64 });
        assert_eq!(side_sum(114 * 96, 114, 54, 27, wide), Threads);
    }

    /// AMD takes the sized blocks, 8-byte values (f64 or df32) the thread
    /// form too; NVIDIA 128 threads a block; other vendors, and an AMD
    /// device of unknown compute units, 256.
    #[test]
    fn heavy_sums_follow_the_vendor() {
        let amd = arael_gpu::Arch {
            name: String::new(),
            vendor: arael_gpu::Vendor::Amd,
            target: "gfx90c".into(),
            warp: 64,
            shared_bytes: 65536,
            multiprocessors: 6,
            has_f64: true,
            flushes_subnormals: false,
            integrated: true,
        };
        assert_eq!(heavy_sums_on(&amd, Values::from(Wide::F64)), HeavySums::Sized { cus: 6, wide_values: true });
        assert_eq!(heavy_sums_on(&amd, Values::from(Wide::Df32)), HeavySums::Sized { cus: 6, wide_values: true });
        assert_eq!(heavy_sums_on(&amd, Values::f32(Wide::F64)), HeavySums::Sized { cus: 6, wide_values: false });
        assert_eq!(heavy_sums_on(&arael_gpu::Arch { multiprocessors: 0, ..amd.clone() }, Values::from(Wide::F64)), HeavySums::Blocks(256));
        for (vendor, threads) in [(arael_gpu::Vendor::Nvidia, 128), (arael_gpu::Vendor::Apple, 256), (arael_gpu::Vendor::Cpu, 256)] {
            let arch = arael_gpu::Arch { vendor, ..amd.clone() };
            for values in [Values::from(Wide::F64), Values::f32(Wide::Df32)] {
                assert_eq!(heavy_sums_on(&arch, values), HeavySums::Blocks(threads));
            }
        }
    }

    /// A pair's live entries leave out the parameters fixed in every entity
    /// of a side, and keep a parameter fixed in some entities only.
    #[test]
    fn a_pairs_live_entries_leave_out_parameters_fixed_everywhere() {
        let shape = DeviceShape {
            entities: vec![3, 2],
            references: Vec::new(),
            crosses: 1,
            constraints: vec![DeviceConstraint { data: 0, wide_data: 0, rows: 1, sides: vec![0, 1], pairs: vec![(0, 1, 0)] }],
            entity_data: vec![0, 0],
            root_data: 0,
        };
        // side A: parameter 1 fixed in both entities; side B: parameter 0
        // fixed in one of its two entities
        let st = DeviceStructure {
            idx: vec![vec![0, FIXED, 1, 2, FIXED, 3], vec![FIXED, 4, 5, 6]],
            rows: vec![Vec::new()],
            keep: vec![Vec::new()],
            ..Default::default()
        };
        let entry = |i: u32, j: u32| i | j << 16;
        assert_eq!(cross_entries(&shape, &live_params(&shape, &st)), vec![vec![vec![entry(0, 0), entry(0, 1), entry(2, 0), entry(2, 1)]]]);
        // side A, 3 parameters: tile entries (0,0) 0, (0,1) 1, (0,2) 2, (1,1) 3,
        // (1,2) 4, (2,2) 5, gradient 6, 7, 8; parameter 1 takes 1, 3, 4, 7.
        // Side B: all of (0,0) 0, (0,1) 1, (1,1) 2, gradient 3, 4.
        assert_eq!(side_entries(&shape, &live_params(&shape, &st)), vec![vec![vec![0, 2, 5, 6, 8], vec![0, 1, 2, 3, 4]]]);
    }

    /// Which kernels store their tiles, and whether H is zeroed first. A
    /// camera-point-like scene (two entity tables of three and two
    /// parameters a slot, one constraint between them, its pairs repeating
    /// in cross slots of their own) stores every tile and zeroes nothing.
    /// A prior on the second table's entities takes that table's stores
    /// back; a second constraint joining the two tables through an array
    /// of its own takes back both tables' (a second reader each) and the
    /// first array's (its tiles may be the second's); a partly fixed entity
    /// (its tile part of its block) or an entity in no instance (its block
    /// written by none) keep the stores and zero H.
    #[test]
    fn kernels_store_the_tiles_they_alone_write() {
        // per table and the first cross array whether each slot is stored,
        // and whether H is zeroed
        let case = |prior: bool, second: bool, partial: bool, unused: bool| {
            let (s0, s1, n) = (20usize, 30usize, 120usize);
            let mut idx0: Vec<u32> = (0..3 * s0 as u32).collect();
            if partial {
                idx0[30] = FIXED;
            }
            let idx1: Vec<u32> = (0..2 * s1 as u32).map(|i| 3 * s0 as u32 + i).collect();
            let named = if unused { 19 } else { 20 };
            let pairs: Vec<(u32, u32)> = (0..n as u32).map(|k| (k * 7 % named, k * 11 % s1 as u32)).collect();
            let rows: Vec<u32> = pairs.iter().enumerate().flat_map(|(k, &(a, b))| [a, b, k as u32]).collect();
            let mut constraints = vec![DeviceConstraint { data: 0, wide_data: 0, rows: 1, sides: vec![0, 1], pairs: vec![(0, 1, 0)] }];
            let mut all_rows = vec![rows];
            if prior {
                constraints.push(DeviceConstraint { data: 0, wide_data: 0, rows: 1, sides: vec![1], pairs: vec![] });
                all_rows.push((0..10).collect());
            }
            if second {
                constraints.push(DeviceConstraint { data: 0, wide_data: 0, rows: 1, sides: vec![0, 1], pairs: vec![(0, 1, 1)] });
                all_rows.push(pairs[..5].iter().enumerate().flat_map(|(k, &(a, b))| [a, b, k as u32]).collect());
            }
            let keep = all_rows.iter().zip(&constraints).map(|(r, k)| vec![true; r.len() / k.words()]).collect();
            let shape = DeviceShape { entities: vec![3, 2], references: Vec::new(), crosses: 2, constraints, entity_data: vec![0, 0], root_data: 0 };
            let st = DeviceStructure { idx: vec![idx0, idx1], rows: all_rows, keep, ..Default::default() };
            let mut part = vec![0usize];
            for k in 0..s0 + s1 {
                part.push(part[k] + if k < s0 { 3 } else { 2 });
            }
            let mut cells: Vec<(usize, usize)> = (0..s0 + s1).map(|b| (b, b)).collect();
            cells.extend(pairs.iter().map(|&(a, b)| (a as usize, s0 + b as usize)));
            cells.sort_unstable();
            cells.dedup();
            let p = crate::simple_lm::partition_idx(&part);
            let pattern = arael_faer::bsc::SymbolicSparseBlockColMat::covering(p.clone(), p, cells.len(), |k| (part[cells[k].0], part[cells[k].1]));
            let (slots, cross_slots) = ([s0, s1], [n, if second { 5 } else { 0 }]);
            let mut t = tiles(&shape, &st, &slots, &cross_slots, &Resolver::new(&pattern), (1, usize::MAX));
            let owners = all_tile_owners(&t, pattern.nblocks(), (1, usize::MAX));
            let counts: Vec<usize> = shape.constraints.iter().zip(&st.rows).map(|(k, r)| r.len() / k.words()).collect();
            let geometry = record_geometry(&shape, &live_params(&shape, &st));
            let layout = Layout::new(columns(&shape, &slots, &cross_slots, &counts, &geometry, 8, Values::of(8, Wide::F64)));
            let mut words = vec![0u64; layout.structure_bytes.div_ceil(8)];
            let image: &mut [u8] = arael_gpu::bytemuck::cast_slice_mut(&mut words);
            groups(image, &layout, &shape, &st, &owners, (1, usize::MAX, usize::MAX));
            let zero = stores(&shape, &Starts::of(image, &layout, &shape), &mut t, pattern.nblocks());
            let stored = |recs: &[u32], words: usize| recs.chunks(words).map(|r| r[1] & TILE_STORE != 0).collect::<Vec<bool>>();
            (stored(&t.entity[0], TILE_WORDS), stored(&t.entity[1], TILE_WORDS), stored(&t.cross[0], CROSS_WORDS), zero)
        };
        let all = |v: &[bool], want: bool| v.iter().all(|&b| b == want);
        let (e0, e1, x0, zero) = case(false, false, false, false);
        assert!(all(&e0, true) && all(&e1, true) && all(&x0, true) && !zero, "bundle adjustment");
        let (e0, e1, x0, zero) = case(true, false, false, false);
        assert!(all(&e0, true) && all(&e1, false) && all(&x0, true) && zero, "a prior");
        let (e0, e1, x0, zero) = case(false, true, false, false);
        assert!(all(&e0, false) && all(&e1, false) && all(&x0, false) && zero, "a second array");
        let (e0, e1, x0, zero) = case(false, false, true, false);
        assert!(all(&e0, true) && all(&e1, true) && all(&x0, true) && zero, "a partly fixed entity");
        let (e0, e1, x0, zero) = case(false, false, false, true);
        assert!(all(&e0, true) && all(&e1, true) && all(&x0, true) && zero, "an entity in no instance");
    }
}
