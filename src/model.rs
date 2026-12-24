//! Parameters, models and the traits generated models implement.
//!
//! [`Param`] holds one optimizable value. The rotation parameters
//! ([`SimpleEulerAngleParam`], [`EulerAngleParam`], [`QuaternionParam`])
//! optimize a small delta around a re-centered reference. [`Model`] is
//! the protocol `#[arael::model]` generates (serialize, deserialize,
//! update, advance), [`Component`] the lifecycle hooks of a compound
//! parameter, [`ExtendedModel`] the hand-written residuals a root adds.
//! [`SelfBlock`] and [`CrossBlock`] declare which parameters a
//! constraint couples; [`Coo`] collects entries for pairs it does not
//! name. [`Jacobian`] and [`JacobianModel`] are the `jacobian` root's
//! diagnostics.

// ---------------------------------------------------------------------------
// ParamType -- types that can be optimization parameters
// ---------------------------------------------------------------------------

/// Types that can be optimization parameters (f32, f64, vect2, vect3).
///
/// Defines the size in scalar elements, human-readable suffixes for parameter
/// names, and conversion routines between the concrete type and f32/f64 slices.
pub trait ParamType: Copy + Default + 'static {
    const SIZE: usize;
    const SUFFIXES: &'static [&'static str];
    fn write_to<F: crate::utils::Float>(&self, dst: &mut [F]);
    fn read_from<F: crate::utils::Float>(src: &[F]) -> Self;
}

impl ParamType for f32 {
    const SIZE: usize = 1;
    const SUFFIXES: &'static [&'static str] = &[""];
    fn write_to<F: crate::utils::Float>(&self, dst: &mut [F]) { dst[0] = F::from(*self).unwrap(); }
    fn read_from<F: crate::utils::Float>(src: &[F]) -> Self { src[0].to_f32().unwrap() }
}

impl ParamType for f64 {
    const SIZE: usize = 1;
    const SUFFIXES: &'static [&'static str] = &[""];
    fn write_to<F: crate::utils::Float>(&self, dst: &mut [F]) { dst[0] = F::from(*self).unwrap(); }
    fn read_from<F: crate::utils::Float>(src: &[F]) -> Self { src[0].to_f64().unwrap() }
}

impl<T: crate::utils::Float> ParamType for crate::vect::vect2<T> {
    const SIZE: usize = 2;
    const SUFFIXES: &'static [&'static str] = &[".x", ".y"];
    fn write_to<F: crate::utils::Float>(&self, dst: &mut [F]) { dst[0] = F::from(self.x).unwrap(); dst[1] = F::from(self.y).unwrap(); }
    fn read_from<F: crate::utils::Float>(src: &[F]) -> Self { Self::new(T::from(src[0]).unwrap(), T::from(src[1]).unwrap()) }
}

impl<T: crate::utils::Float> ParamType for crate::vect::vect3<T> {
    const SIZE: usize = 3;
    const SUFFIXES: &'static [&'static str] = &[".x", ".y", ".z"];
    fn write_to<F: crate::utils::Float>(&self, dst: &mut [F]) { dst[0] = F::from(self.x).unwrap(); dst[1] = F::from(self.y).unwrap(); dst[2] = F::from(self.z).unwrap(); }
    fn read_from<F: crate::utils::Float>(src: &[F]) -> Self { Self::new(T::from(src[0]).unwrap(), T::from(src[1]).unwrap(), T::from(src[2]).unwrap()) }
}

// No const string arrays for arbitrary N: an empty SUFFIXES list makes
// `Param::param_symbols` fall back to indexed component names ("[i]").
impl<T: crate::utils::Float, const N: usize> ParamType for crate::vect::vect<T, N> {
    const SIZE: usize = N;
    const SUFFIXES: &'static [&'static str] = &[];
    fn write_to<F: crate::utils::Float>(&self, dst: &mut [F]) {
        for i in 0..N { dst[i] = F::from(self.e[i]).unwrap(); }
    }
    fn read_from<F: crate::utils::Float>(src: &[F]) -> Self {
        crate::vect::vect { e: std::array::from_fn(|i| T::from(src[i]).unwrap()) }
    }
}

/// One parameter slot of a model: a [`Param<T>`] or one of the euler-angle
/// parameter types. Gives the slot's width and where it sits in the flat
/// parameter vector, which is what Hessian block indices and parameter
/// spans are built from.
///
/// A slot is live or fixed as a whole (`Param::optimize`): a fixed slot
/// has no index and occupies nothing in the parameter vector, so the live
/// slots of a model stay contiguous there whatever is fixed between them.
///
/// A parameter type that holds slots rather than being one -- `AngleParam`,
/// `UnitVecParam`, `TransformParam` -- implements no `ParamSlot` of its
/// own. It must forward [`Model::fold_param_span`] to the slots it holds,
/// or the span of an entity holding it will not cover its parameters.
pub trait ParamSlot {
    /// Scalar components this slot occupies when live.
    const COUNT: usize;

    /// Index of the first component in the flat parameter vector, or
    /// `u32::MAX` when the slot is fixed.
    fn param_index(&self) -> u32;

    /// Write the per-component indices into `out` (`COUNT` long):
    /// consecutive from [`param_index`](Self::param_index), or `u32::MAX`
    /// throughout when fixed.
    fn write_param_indices(&self, out: &mut [u32]) {
        let base = self.param_index();
        if base == u32::MAX {
            out.fill(u32::MAX);
        } else {
            for (k, o) in out.iter_mut().enumerate() {
                *o = base + k as u32;
            }
        }
    }

    /// Fold this slot into a running `(smallest live index, live count)`.
    fn fold_param_span(&self, min: &mut u32, count: &mut u32) {
        let i = self.param_index();
        if i != u32::MAX {
            if i < *min {
                *min = i;
            }
            *count += Self::COUNT as u32;
        }
    }
}

// ---------------------------------------------------------------------------
// Param<T> -- wrapper for an optimizable parameter
// ---------------------------------------------------------------------------

/// Optimizable parameter wrapper.
///
/// Holds the persistent `value`, a `work` copy used during optimization
/// iterations, and an `index` into the flat parameter vector. When
/// `optimize` is false the parameter is fixed and excluded from the
/// parameter vector.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct Param<T: ParamType> {
    /// Whether the solver moves this parameter; `false` holds it at `value`.
    #[serde(default = "default_true")]
    pub optimize: bool,
    /// The value: initial in, optimized out.
    pub value: T,
    #[serde(skip)]
    work: T,
    // A plain skip would restore 0 -- a valid parameter index; the
    // inactive sentinel must survive deserialization.
    #[serde(skip, default = "inactive_index")]
    index: u32,
}

fn default_true() -> bool { true }
fn inactive_index() -> u32 { u32::MAX }

/// An optimizable parameter at the type's zero value -- the state a
/// generated-interface `push()` hands out to fill.
impl<T: ParamType> Default for Param<T> {
    fn default() -> Self {
        Param::new(T::default())
    }
}

impl<T: ParamType> Param<T> {
    /// Create a new optimizable parameter with the given initial value.
    pub fn new(value: T) -> Self {
        Param { optimize: true, value, work: T::default(), index: u32::MAX }
    }

    /// Create a fixed (non-optimizable) parameter with the given value.
    pub fn fixed(value: T) -> Self {
        Param { optimize: false, value, work: T::default(), index: u32::MAX }
    }

    /// Return the current working-copy value (set during `update_params`).
    pub fn work(&self) -> T { self.work }
    /// Return a mutable reference to the current working-copy value.
    pub fn work_mut(&mut self) -> &mut T { &mut self.work }

    /// Return this parameter's index into the flat parameter vector, or `u32::MAX` if fixed.
    pub fn index(&self) -> u32 { self.index }

    /// Write this parameter's per-component indices into `out`, or `u32::MAX` if fixed.
    pub fn write_indices(&self, out: &mut [u32]) { ParamSlot::write_param_indices(self, out) }

    /// Write the entries of an optimized parameter at its value.
    #[doc(hidden)]
    pub fn __store<F: crate::utils::Float>(&self, params: &mut [F]) {
        if self.index != u32::MAX {
            let i = self.index as usize;
            self.value.write_to(&mut params[i..i + T::SIZE]);
        }
    }
}

impl<T: ParamType> ParamSlot for Param<T> {
    const COUNT: usize = T::SIZE;
    fn param_index(&self) -> u32 { self.index }
}

impl<T: ParamType + std::fmt::Debug> std::fmt::Debug for Param<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        if self.optimize {
            write!(f, "Param({:?}, idx={})", self.value, self.index)
        } else {
            write!(f, "Param({:?}, fixed)", self.value)
        }
    }
}

// ---------------------------------------------------------------------------
// Model trait -- hierarchical serialize/deserialize/update protocol
// ---------------------------------------------------------------------------

/// Protocol for hierarchical parameter serialization, deserialization, and update.
///
/// You rarely need to implement this manually -- the `#[arael::model]` macro
/// generates it automatically for your structs. It is also implemented for
/// `Param<T>`, euler angle params, and collections (`Vec`, `Arena`, `Option`).
/// The trait drives the optimization loop:
///
/// - `serialize_params` -- flatten optimizable parameters into a vector
///   and assign indices.
/// - `deserialize_params` -- write optimized values back into `Param::value`.
/// - `update_params` -- copy a candidate parameter vector into working copies.
/// - `update_self` -- reset working copies to current `value` (and precompute
///   derived quantities like rotation matrices).
/// - `release_blocks` -- a no-op kept for callers: every Hessian entry
///   lives in the block store the solve keeps in its
///   [`Context`](crate::threads::Context), so a model holds no assembly
///   memory of its own to free.
///
/// The parameter-vector methods are generic over the solve precision `F`.
/// A model holds no Hessian entries: the block fields are markers, and the
/// values live in the block store the solve owns.
pub trait Model {
    fn serialize_params<F: crate::utils::Float>(&mut self, _data: &mut std::vec::Vec<F>) {}
    fn deserialize_params<F: crate::utils::Float>(&mut self, _data: &[F]) {}
    /// Set the working copies from the parameter vector `data`: the step
    /// every cost evaluation and assembly starts with. The solver calls
    /// it. After changing values by hand, call
    /// [`update_self`](Self::update_self) instead.
    fn update_params<F: crate::utils::Float>(&mut self, _data: &[F]) {}
    /// Refresh working copies and derived fields from the model's own
    /// values. This includes rotation matrices and their derivatives,
    /// `compute` and `symbolic` fields. Call it after the values change,
    /// by hand or through `deserialize` (a solve ends with one), and
    /// before reading such a field.
    ///
    /// ```ignore
    /// // `yaw` is declared `#[arael(compute = ea.z)]`
    /// pose.ea.value.z = 0.25;
    /// pose.update_self();
    /// // pose.yaw is 0.25, pose.ea.work() the new angles
    /// ```
    fn update_self(&mut self) {}

    /// Refresh working copies from parameters already read back, keeping
    /// component references and any nonzero step intact.
    #[doc(hidden)]
    fn __refresh_after_deserialize(&mut self) {
        self.update_self();
    }

    /// Refresh working values for a generated sweep. Cost evaluation and
    /// device packing can skip derivative caches. Hand-written models
    /// keep their normal update unless they opt into the distinction.
    #[doc(hidden)]
    fn __update_params<F: crate::utils::Float, const DERIVATIVES: bool>(&mut self, data: &[F]) {
        self.update_params(data);
    }

    /// Scalar count of the type's parameters: the dimension of its blocks.
    const PARAM_COUNT: u32 = 0;
    /// Number of scalars [`serialize_params`](Self::serialize_params) would
    /// append with the current optimization flags, including sub-models.
    fn serialize_size(&self) -> u32 { 0 }
    /// Append the parameter names under `base`, one per scalar, in
    /// serialization order.
    fn param_symbols(_base: &str, _out: &mut std::vec::Vec<String>) {}


    /// Append this model's parameter blocks as `(offset, width)` spans of
    /// the flat parameter vector -- one span per entity, folded from the
    /// entity's own parameter slots (see
    /// [`fold_param_span`](Self::fold_param_span)). A parameter or a
    /// component reports its own span, so a covariance query can name
    /// one. Valid only after `serialize` has assigned indices. Entities
    /// whose params are all fixed contribute nothing.
    fn collect_param_blocks(&self, _out: &mut std::vec::Vec<(u32, u32)>) {}

    /// Fold this model's own parameter slots into a running `(smallest
    /// live index, live count)` -- the span
    /// [`collect_param_blocks`](Self::collect_param_blocks) reports for
    /// one entity. Implemented by the parameter types and, through the
    /// macro, by `#[arael(component)]` structs, whose slots fold into
    /// the owning entity's span. Everything else contributes nothing:
    /// a collection is many entities, not one span, and a plain
    /// sub-model's parameters are not part of its owner's block.
    fn fold_param_span(&self, _min: &mut u32, _count: &mut u32) {}

    /// Release the assembly memory this model and its sub-models hold
    /// between solves. A block field declares where Hessian entries go and
    /// holds none of them -- they are in the block store the solve keeps
    /// in its [`Context`](crate::threads::Context) and go with it -- so
    /// the call frees nothing and is safe at any time. Default: no-op.
    fn release_blocks(&mut self) {}

    /// Fold the accepted step of every parameter that keeps a reference
    /// into it, and zero the step's entries in the parameter vector: the
    /// rotations and transforms, [`UnitVecParam`](crate::unitvec::UnitVecParam)
    /// and [`RecenteredParam`]. A no-op for the others, whose entries are
    /// their values. Recurses through the model tree like
    /// update/serialize, so params at any nesting depth are advanced.
    fn advance_params<F: crate::utils::Float>(&mut self, _params: &mut [F]) {}

    /// Set the reference of each optimized `EulerAngleParam`,
    /// `MixedEulerAngleParam`, `QuaternionParam`, `TransformParam`,
    /// `UnitVecParam` and `RecenteredParam` that `refs` knows, keyed by the
    /// first live index of its step, and zero its step:
    /// the device solve's re-centring handed back in place of
    /// `advance_params`. Recurses like `advance_params`.
    #[doc(hidden)]
    fn set_references<'r>(&mut self, _refs: &mut dyn FnMut(u32) -> Option<Reference<'r>>) {}
}

/// A parameter's reference as a device solve hands it back to
/// [`Model::set_references`].
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Reference<'a> {
    /// A rotation matrix, row-major: an Euler-angle parameter's.
    Matrix([f64; 9]),
    /// A unit quaternion (w, x, y, z): a `QuaternionParam`'s or a
    /// `UnitVecParam`'s.
    Quaternion([f64; 4]),
    /// A `TransformParam`'s rotation as a unit quaternion (w, x, y, z), then
    /// its translation (x, y, z).
    Transform([f64; 7]),
    /// The components of a value: a `RecenteredParam`'s.
    Value(&'a [f64]),
}

impl Reference<'_> {
    /// The value of a `RecenteredParam`'s reference.
    fn value<T: ParamType>(self) -> T {
        match self {
            Reference::Value(v) if v.len() == T::SIZE => T::read_from(v),
            r => panic!("the reference is a value of {} components, not {r:?}", T::SIZE),
        }
    }

    /// The rotation matrix of an Euler-angle parameter's reference.
    fn matrix<T: crate::utils::Float>(self) -> matrix3<T> {
        match self {
            Reference::Matrix(m) => matrix_from_rows(m),
            r => panic!("an Euler-angle parameter's reference is a matrix, not {r:?}"),
        }
    }

    /// The quaternion of a `QuaternionParam`'s or a `UnitVecParam`'s
    /// reference, as [`reference_quaternion`] takes it.
    pub(crate) fn quaternion<T: crate::utils::Float>(self) -> crate::quatern::quatern<T> {
        match self {
            Reference::Quaternion(q) => reference_quaternion(quaternion_of(&q)),
            r => panic!("the reference is a quaternion, not {r:?}"),
        }
    }

    /// The rotation and the translation of a `TransformParam`'s reference,
    /// the rotation as [`reference_quaternion`] takes it.
    pub(crate) fn transform<T: crate::utils::Float>(self) -> (crate::quatern::quatern<T>, vect3<T>) {
        match self {
            Reference::Transform(v) => {
                let c = |k: usize| T::from(v[k]).unwrap();
                (reference_quaternion(quaternion_of::<T>(&v[..4])), vect3::new(c(4), c(5), c(6)))
            }
            r => panic!("a TransformParam's reference is a transform, not {r:?}"),
        }
    }
}

/// The components of `(w, x, y, z)` in the parameter's scalar.
fn quaternion_of<T: crate::utils::Float>(q: &[f64]) -> crate::quatern::quatern<T> {
    let c = |k: usize| T::from(q[k]).unwrap();
    crate::quatern::quatern::new(c(0), vect3::new(c(1), c(2), c(3)))
}

#[inline]
fn is_f32<T: 'static>() -> bool {
    std::any::TypeId::of::<T>() == std::any::TypeId::of::<f32>()
}

/// The unit quaternion a rotation reference keeps for `value`: the
/// reference of [`QuaternionParam`], of the transforms and of
/// [`UnitVecParam`](crate::unitvec::UnitVecParam).
///
/// A unit quaternion rounded to f32 can differ in length from one by up to
/// half an f32 epsilon. Such a value is kept as it is, so a reference
/// read back from a solve, a file or a device starts the next solve at
/// the same rotation. Any other f32 value is normalized in f64.
#[inline]
pub(crate) fn reference_quaternion<T: crate::utils::Float>(value: crate::quatern::quatern<T>) -> crate::quatern::quatern<T> {
    if is_f32::<T>() {
        let q = value.cast::<f64>();
        let norm = q.norm();
        if (norm - 1.0).abs() <= 0.5 * f64::from(f32::EPSILON) {
            return value;
        }
        return (q * norm.recip()).cast();
    }
    value.unit()
}

/// The reference `q` moved by the rotation-vector step `delta`:
/// `unit(q unit(1, delta / 2))`, and `q` itself at a zero step.
///
/// An f32 reference is composed and normalized in f64 and rounded once.
/// A trial reads `R(q) R(delta)`; the product rounded and normalized
/// again in f32 is a rotation far enough from it to move a cost when the
/// step is accepted. The device's `reference_advance` (arael-gpu
/// kernels/assembly.cpp) does the same in the solve's wide scalar.
#[inline]
pub(crate) fn retract_quaternion<T: crate::utils::Float>(q: crate::quatern::quatern<T>, delta: vect3<T>) -> crate::quatern::quatern<T> {
    use crate::quatern::quatern;
    if zero_step(delta) {
        return q;
    }
    if is_f32::<T>() {
        // Normalizing the product takes in the length of `(1, delta / 2)`:
        // one square root in place of two.
        let step = quatern::new(1.0, delta.cast::<f64>() * 0.5);
        return (q.cast::<f64>() * step).unit().cast();
    }
    (q * quatern::from_rotation_vector_small(delta)).unit()
}

/// The [`collect_param_blocks`](Model::collect_param_blocks) of a parameter
/// type or component: its own live span, folded by
/// [`fold_param_span`](Model::fold_param_span), when any of it is live.
pub(crate) fn push_own_span<M: Model + ?Sized>(m: &M, out: &mut std::vec::Vec<(u32, u32)>) {
    let mut span = (u32::MAX, 0u32);
    m.fold_param_span(&mut span.0, &mut span.1);
    if span.1 > 0 {
        out.push(span);
    }
}

// ---------------------------------------------------------------------------
// Component -- compound-parameter lifecycle
// ---------------------------------------------------------------------------

/// Runtime lifecycle of a `#[arael(component)]` struct -- a compound
/// parameter whose `Param` fields fold into the OWNING struct's span.
/// The macro calls these around the solve; the symbolic meaning of the
/// component's user-facing fields is given separately by
/// `#[arael(symbolic = ...)]` field attributes (which the macro
/// differentiates at expansion time -- a trait method body cannot be).
///
/// Like any non-root model struct, a component may be generic over its
/// scalar: exactly one type parameter, bounded inline by `Float`
/// (`struct Dir<T: Float>`), with fields spelled generically
/// (`quatern<T>`, `Param<vect2<T>>`, bare `Param<T>`). One definition
/// then serves f64 and f32 models alike -- see
/// `examples/plane_slam_demo.rs`.
///
/// All methods default to no-ops: a stateless reparameterization
/// implements nothing.
pub trait Component {
    /// Seed the reference from the user-facing value. Generated components
    /// call this before serialization and on explicit [`Model::update_self`].
    /// It must be safe to repeat for the same input.
    fn start(&mut self) {}
    /// Re-center after an accepted step: the component's `Param` values
    /// hold the accepted step; fold them into the reference and reset
    /// them. Runs at the advance point; the macro writes the reset values
    /// back into the parameter vector afterwards.
    fn update(&mut self) {}
    /// Write the user-facing value back from the reference/params. Runs
    /// at deserialize.
    fn finish(&mut self) {}
}

// ---------------------------------------------------------------------------
// ExtendedModel -- user-defined constraint hook for root structs
// ---------------------------------------------------------------------------

/// Extension hooks for custom constraints on `#[arael(root, extended)]` structs.
///
/// Use this when you need constraints that can't be expressed via
/// `#[arael(constraint(...))]` at compile time -- for example, constraints
/// parsed from user input at runtime, or constraints that need access to
/// the full root struct.
///
/// A key use case is **runtime differentiation**: parse an equation string
/// with `arael_sym::parse`, symbolically differentiate with
/// `E::diff`, then evaluate numerically each solver iteration. This
/// powers the parametric expression dimensions in `arael-sketch` (where
/// the user types `d0 * 2 + 3` as a dimension value) and the
/// `runtime_fit_demo` example (which accepts an arbitrary curve-fitting
/// equation from the command line).
///
/// To use: mark the root struct with `#[arael(root, extended)]` and
/// implement this trait. The macro-generated `LmProblem` calls these
/// methods at the appropriate points in the optimization loop. Default
/// implementations are no-ops, so you only override what you need.
///
/// `extended` does not change the solver route by itself: a root that
/// only syncs derived state (`extended_update` / `extended_deserialize`
/// / `extended_cost`) keeps its static block pattern and the fast
/// structure-based sparse routes. A hook that pushes COO entries moves
/// the solve to compute-first pattern discovery, because those entries
/// exist only at runtime.
///
/// Custom gradient and Hessian contributions need nothing declared:
/// `extended_compute` is handed the solve's [`Coo`] list and writes the
/// gradient into the slice it is given.
///
/// # Execution order
///
/// Each solver iteration runs:
/// 1. `Model::update_params` -- copies params into working values
/// 2. **`extended_update`** -- set up derived state before calculations
/// 3. The block store is zeroed, its COO list included
/// 4. Macro-generated constraint loops -- fill the block store in the
///    [`Context`](crate::threads::Context)
/// 5. **`extended_compute`** -- push custom residuals into the [`Coo`]
///    list it is handed, writing grad entries directly into the
///    LM-provided global slice
/// 6. The store's own walk -- read every Hessian entry into the global
///    Hessian
///
/// For cost evaluation: `Model::update_params` -> `extended_update` ->
/// macro-generated cost loop -> **`extended_cost`**.
///
/// # Example
///
/// Robust curve fitting where the equation is parsed at runtime. The
/// residual and its derivatives are symbolic expressions evaluated
/// numerically each iteration (see `examples/runtime_fit_demo.rs`):
///
/// ```ignore
/// #[arael::model]
/// #[arael(root, extended)]
/// struct RegressionModel {
///     coeffs: refs::Vec<Coefficient>,         // optimizable parameters
///     residual_expr: Option<arael_sym::E>,    // parsed equation
///     derivs: Vec<(String, u32, arael_sym::E)>, // (name, param_index, d_residual/d_param)
///     data: Vec<(f64, f64)>,
///     param_names: Vec<String>,
/// }
///
/// // Setup: parse equation, differentiate symbolically (once)
/// let expr = arael_sym::parse("a * x + b").unwrap();
/// let residual = (expr - arael_sym::symbol("y")) / arael_sym::constant(sigma);
/// let dr_da = residual.diff("a");
/// let dr_db = residual.diff("b");
///
/// impl ExtendedModel<f64> for RegressionModel {
///     fn extended_compute(&mut self, params: &[f64], grad: &mut [f64],
///                         coo: &mut Coo<f64>) {
///         // Evaluate symbolically-differentiated expressions numerically
///         for &(x, y) in &self.data {
///             vars.insert("x", x);
///             vars.insert("y", y);
///             let r = self.residual_expr.eval(&vars).unwrap();
///             let dr: Vec<f64> = self.derivs.iter()
///                 .map(|(_, _, d)| d.eval(&vars).unwrap()).collect();
///             let indices: Vec<u32> = self.derivs.iter()
///                 .map(|(_, idx, _)| *idx).collect();
///             // add_residual writes 2*r*dr into `grad` AND pushes the
///             // full upper-triangle Hessian into the COO list
///             coo.add_residual(r, &indices, &dr, grad);
///         }
///     }
///
///     fn extended_cost(&self, params: &[f64]) -> f64 {
///         // Sum of squared residuals
///         self.data.iter().filter_map(|&(x, y)| {
///             vars.insert("x", x);
///             vars.insert("y", y);
///             let r = self.residual_expr.eval(&vars).ok()?;
///             Some(r * r)
///         }).sum()
///     }
/// }
/// ```
///
/// See `examples/runtime_fit_demo.rs` for the complete working example,
/// and `arael-sketch-solver` for a production use of this pattern with
/// parametric expression dimensions.
/// The trait is parameterized by the solve width: implement it at your
/// root's precision (`impl ExtendedModel<f64> for MyRoot`) with plainly
/// typed bodies. A root generated at one precision requires the matching
/// instantiation, so a width mismatch is a missing-impl compile error.
pub trait ExtendedModel<F: crate::utils::Float> {
    /// Called after `deserialize` writes optimized values back to `Param::value`.
    /// Use to sync derived persistent state (e.g. copy one param's value to another).
    fn extended_deserialize(&mut self) {}
    /// Called after `update_params`, before cost/constraint calculations.
    /// Use to compute derived state that constraints depend on.
    fn extended_update(&mut self, _params: &[F]) {}
    /// Additional cost contribution. Called after the
    /// macro-generated cost loop.
    fn extended_cost(&self, _params: &[F]) -> F { F::zero() }
    /// Compute custom constraint residuals. Called after the
    /// macro-generated constraints, on the calling thread. Writes
    /// gradient contributions directly into `grad` and Hessian entries
    /// into `coo`, the solve's own COO list.
    ///
    /// **Iteration-invariance contract:** the sparse solvers cache the
    /// Hessian sparsity pattern from the first iteration of a solve and
    /// replay it positionally on every later iteration. The number and
    /// order of the entries this hook pushes must therefore stay constant
    /// within one `lm_solve` call -- residual *values* may change freely,
    /// entry *structure* may not. Violations are detected and reported
    /// ("sparsity pattern changed between iterations"). Restructure
    /// between solves instead; `LmSolver::reset()` rebuilds the cached
    /// pattern.
    fn extended_compute(&mut self, _params: &[F], _grad: &mut [F], _coo: &mut Coo<F>) {}
    /// Append Jacobian rows for runtime constraints.
    /// `cid` is the constraint counter -- increment per constraint object.
    fn extended_jacobian(&mut self, _params: &[F], _rows: &mut std::vec::Vec<JacobianRow<F>>, _cid: &mut u32) {}
}


// ---------------------------------------------------------------------------
// Model impl for Param<T>
// ---------------------------------------------------------------------------

impl<T: ParamType> Model for Param<T> {
    fn fold_param_span(&self, min: &mut u32, count: &mut u32) {
        ParamSlot::fold_param_span(self, min, count)
    }
    fn collect_param_blocks(&self, out: &mut std::vec::Vec<(u32, u32)>) {
        push_own_span(self, out)
    }

    fn serialize_params<F: crate::utils::Float>(&mut self, data: &mut std::vec::Vec<F>) {
        if self.optimize {
            self.index = data.len() as u32;
            let start = data.len();
            data.resize(start + T::SIZE, F::zero());
            self.value.write_to(&mut data[start..start + T::SIZE]);
        } else {
            self.index = u32::MAX;
        }
    }

    fn deserialize_params<F: crate::utils::Float>(&mut self, data: &[F]) {
        if self.index != u32::MAX {
            let i = self.index as usize;
            self.value = T::read_from(&data[i..i + T::SIZE]);
        }
    }

    fn update_params<F: crate::utils::Float>(&mut self, data: &[F]) {
        if self.index != u32::MAX {
            let i = self.index as usize;
            self.work = T::read_from(&data[i..i + T::SIZE]);
        } else {
            self.work = self.value;
        }
    }

    fn update_self(&mut self) {
        self.work = self.value;
    }

    const PARAM_COUNT: u32 = T::SIZE as u32;
    fn serialize_size(&self) -> u32 { if self.optimize { T::SIZE as u32 } else { 0 } }
    fn param_symbols(base: &str, out: &mut std::vec::Vec<String>) {
        if T::SUFFIXES.len() == T::SIZE {
            for suffix in T::SUFFIXES {
                out.push(format!("{}{}", base, suffix));
            }
        } else {
            // Types without a const suffix table (vect<T, N>): indexed
            // component names.
            for i in 0..T::SIZE {
                out.push(format!("{}[{}]", base, i));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// RecenteredParam<T> -- a parameter solved for by its step from a reference
// ---------------------------------------------------------------------------

/// Optimizable parameter whose entries in the solver's vector are its step
/// from a reference, not its value: a [`Param`] that keeps the digits of a
/// `T` wider than the solve's scalar.
///
/// The reference starts at `value`. Every accepted step re-centers it: the
/// step is added to the reference and starts again from zero. Constraint
/// bodies read reference plus step, as they read a `Param`.
///
/// ```ignore
/// #[arael::model]
/// struct Point {
///     // an f32 model solves for it and it keeps its f64 digits
///     pos: RecenteredParam<vect3<f64>>,
///     hb: SelfBlock<Point, f32>,
/// }
/// point.pos.value.x = 4_500_000.25;
/// ```
///
/// As with the rotation parameters, `value` is the start of a solve until
/// `deserialize` reads the result back, and a parameter vector holds the
/// step: to return to a state, set `value`.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct RecenteredParam<T: ParamType> {
    /// Whether the solver moves this parameter; `false` holds it at `value`.
    #[serde(default = "default_true")]
    pub optimize: bool,
    /// The value: initial in, optimized out.
    pub value: T,
    /// What the step is measured from: `value` as a solve starts, moved by
    /// every accepted step.
    #[serde(skip)]
    reference: T,
    /// `reference + step`: what a constraint body reads.
    #[serde(skip)]
    work: T,
    #[serde(skip, default = "inactive_index")]
    index: u32,
}

impl<T: ParamType> Default for RecenteredParam<T> {
    fn default() -> Self {
        RecenteredParam::new(T::default())
    }
}

impl<T: ParamType> RecenteredParam<T> {
    /// Create a new optimizable parameter with the given initial value.
    pub fn new(value: T) -> Self {
        RecenteredParam { optimize: true, value, reference: value, work: T::default(), index: u32::MAX }
    }

    /// Create a fixed (non-optimizable) parameter with the given value.
    pub fn fixed(value: T) -> Self {
        RecenteredParam { optimize: false, ..Self::new(value) }
    }

    /// Return the current working value, the reference plus the step (set
    /// during `update_params`).
    pub fn work(&self) -> T { self.work }

    /// Return what the step is measured from.
    pub fn reference(&self) -> T { self.reference }

    /// Return this parameter's index into the flat parameter vector, or `u32::MAX` if fixed.
    pub fn index(&self) -> u32 { self.index }

    /// Write this parameter's per-component indices into `out`, or `u32::MAX` if fixed.
    pub fn write_indices(&self, out: &mut [u32]) { ParamSlot::write_param_indices(self, out) }
}

impl<T: ParamType + std::ops::Add<Output = T>> RecenteredParam<T> {
    /// The reference moved by its step in the parameter vector.
    #[inline(always)]
    fn moved<F: crate::utils::Float>(&self, params: &[F]) -> T {
        let i = self.index as usize;
        self.reference + T::read_from(&params[i..i + T::SIZE])
    }

    /// Restart an optimized parameter at its value, its entries zero.
    #[doc(hidden)]
    pub fn __store<F: crate::utils::Float>(&mut self, params: &mut [F]) {
        if self.index != u32::MAX {
            self.reference = self.value;
            let i = self.index as usize;
            params[i..i + T::SIZE].fill(F::zero());
        }
    }
}

impl<T: ParamType> ParamSlot for RecenteredParam<T> {
    const COUNT: usize = T::SIZE;
    fn param_index(&self) -> u32 { self.index }
}

impl<T: ParamType + std::fmt::Debug> std::fmt::Debug for RecenteredParam<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        if self.optimize {
            write!(f, "RecenteredParam({:?}, reference={:?}, idx={})", self.value, self.reference, self.index)
        } else {
            write!(f, "RecenteredParam({:?}, fixed)", self.value)
        }
    }
}

impl<T: ParamType + std::ops::Add<Output = T>> Model for RecenteredParam<T> {
    fn fold_param_span(&self, min: &mut u32, count: &mut u32) {
        ParamSlot::fold_param_span(self, min, count)
    }
    fn collect_param_blocks(&self, out: &mut std::vec::Vec<(u32, u32)>) {
        push_own_span(self, out)
    }

    fn serialize_params<F: crate::utils::Float>(&mut self, data: &mut std::vec::Vec<F>) {
        self.reference = self.value;
        if self.optimize {
            self.index = data.len() as u32;
            data.resize(data.len() + T::SIZE, F::zero());
        } else {
            self.index = u32::MAX;
        }
    }

    fn deserialize_params<F: crate::utils::Float>(&mut self, data: &[F]) {
        if self.index != u32::MAX {
            self.reference = self.moved(data);
            self.value = self.reference;
        }
    }

    fn update_params<F: crate::utils::Float>(&mut self, data: &[F]) {
        if self.index != u32::MAX {
            self.work = self.moved(data);
        } else {
            self.work = self.value;
        }
    }

    fn advance_params<F: crate::utils::Float>(&mut self, params: &mut [F]) {
        if self.index != u32::MAX {
            self.reference = self.moved(params);
            let i = self.index as usize;
            params[i..i + T::SIZE].fill(F::zero());
        }
    }

    fn set_references<'r>(&mut self, refs: &mut dyn FnMut(u32) -> Option<Reference<'r>>) {
        if self.index != u32::MAX && let Some(r) = refs(self.index) {
            self.reference = r.value();
        }
    }

    fn update_self(&mut self) {
        self.reference = self.value;
        self.work = self.value;
    }

    const PARAM_COUNT: u32 = T::SIZE as u32;
    fn serialize_size(&self) -> u32 { if self.optimize { T::SIZE as u32 } else { 0 } }
    fn param_symbols(base: &str, out: &mut std::vec::Vec<String>) {
        <Param<T> as Model>::param_symbols(base, out)
    }
}

// ---------------------------------------------------------------------------
// SimpleEulerAngleParam -- euler angles with precomputed rotation matrix
// ---------------------------------------------------------------------------

use crate::vect::vect3;
use crate::matrix::matrix3;

/// Euler angle parameter with a precomputed rotation matrix.
///
/// Stores roll/pitch/yaw (x/y/z) as a `vect3<T>`. Each update computes the
/// rotation matrix. The linearization shares its derivatives across all
/// constraints reading the rotation.
///
/// Convention: x = roll, y = pitch, z = yaw. Axes: x = forward, y = left,
/// z = up. Rotation order: R = Rz(yaw) * Ry(pitch) * Rx(roll).
///
/// Suitable when angles stay far from gimbal lock (pitch near +-90 deg).
/// For near-gimbal-lock scenarios use [`EulerAngleParam`] instead.
#[derive(Clone, Copy)]
pub struct SimpleEulerAngleParam<T: crate::utils::Float> {
    /// Whether the solver moves this rotation.
    pub optimize: bool,
    /// The euler angles (roll, pitch, yaw): initial in, optimized out.
    pub value: vect3<T>,
    work: vect3<T>,
    index: u32,
    #[doc(hidden)] pub rotation_matrix: matrix3<T>,
    /// Precomputed d(rotation_matrix)/d(value.{x,y,z}) -- the pose rotation
    /// Jacobian, so constraints that differentiate through the rotation read it
    /// once per pose instead of rebuilding it per observation.
    #[doc(hidden)] pub rotation_matrix_deriv: [matrix3<T>; 3],
}

impl<T: crate::utils::Float> Default for SimpleEulerAngleParam<T> {
    fn default() -> Self {
        Self {
            optimize: true,
            value: vect3::<T>::default(),
            work: vect3::<T>::default(),
            index: u32::MAX,
            rotation_matrix: matrix3::<T>::identity(),
            rotation_matrix_deriv: [matrix3::<T>::identity(),
                                    matrix3::<T>::identity(),
                                    matrix3::<T>::identity()],
        }
    }
}

impl<T: crate::utils::Float> SimpleEulerAngleParam<T> {
    /// Create a new optimizable euler angle parameter with the given initial angles.
    pub fn new(value: vect3<T>) -> Self {
        Self { value, ..Default::default() }
    }
    /// Create a fixed (non-optimizable) euler angle parameter.
    pub fn fixed(value: vect3<T>) -> Self {
        Self { optimize: false, value, ..Default::default() }
    }
    /// Return the current working-copy euler angles.
    pub fn work(&self) -> vect3<T> { self.work }
    /// Return this parameter's index into the flat parameter vector, or `u32::MAX` if fixed.
    pub fn index(&self) -> u32 { self.index }
    /// Write per-component indices into `out`, or `u32::MAX` if fixed.
    pub fn write_indices(&self, out: &mut [u32]) { ParamSlot::write_param_indices(self, out) }
    /// Precompute the rotation matrix and its derivative from current work value.
    #[doc(hidden)]
    pub fn __precompute(&mut self) {
        self.precompute::<true>();
    }

    fn precompute<const DERIVATIVES: bool>(&mut self) {
        let (s, c) = self.work.sincos();
        self.rotation_matrix = matrix3::<T>::rotation_from_euler_angles_sincos(s, c);
        if !DERIVATIVES { return; }
        // Pose rotation Jacobian: dR/d(value.k), read once per pose by the
        // constraint Jacobian instead of rebuilt from sincos per observation.
        self.rotation_matrix_deriv = matrix3::<T>::rotation_from_euler_angles_sincos_deriv(s, c);
    }
}

impl<T: crate::utils::Float> ParamSlot for SimpleEulerAngleParam<T> {
    const COUNT: usize = 3;
    fn param_index(&self) -> u32 { self.index }
}

impl<T: crate::utils::Float> serde::Serialize for SimpleEulerAngleParam<T> where T: serde::Serialize {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let mut st = s.serialize_struct("SimpleEulerAngleParam", 2)?;
        st.serialize_field("optimize", &self.optimize)?;
        st.serialize_field("value", &self.value)?;
        st.end()
    }
}

impl<'de, T: crate::utils::Float + serde::Deserialize<'de>> serde::Deserialize<'de> for SimpleEulerAngleParam<T> {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        use serde::de::{self, MapAccess, Visitor};
        struct V<U>(std::marker::PhantomData<U>);
        impl<'de2, U: crate::utils::Float + serde::Deserialize<'de2>> Visitor<'de2> for V<U> {
            type Value = SimpleEulerAngleParam<U>;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("SimpleEulerAngleParam")
            }
            fn visit_map<A: MapAccess<'de2>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut opt = None; let mut val = None;
                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "optimize" => opt = Some(map.next_value()?),
                        "value" => val = Some(map.next_value()?),
                        _ => { let _ = map.next_value::<de::IgnoredAny>()?; }
                    }
                }
                Ok(SimpleEulerAngleParam {
                    optimize: opt.unwrap_or(true),
                    value: val.unwrap_or_default(),
                    ..Default::default()
                })
            }
        }
        d.deserialize_map(V::<T>(std::marker::PhantomData))
    }
}

impl<T: crate::utils::Float> Model for SimpleEulerAngleParam<T> where vect3<T>: ParamType {
    fn fold_param_span(&self, min: &mut u32, count: &mut u32) {
        ParamSlot::fold_param_span(self, min, count)
    }
    fn collect_param_blocks(&self, out: &mut std::vec::Vec<(u32, u32)>) {
        push_own_span(self, out)
    }

    fn serialize_params<F: crate::utils::Float>(&mut self, data: &mut std::vec::Vec<F>) {
        if self.optimize {
            self.index = data.len() as u32;
            let start = data.len();
            data.resize(start + 3, F::zero());
            self.value.write_to(&mut data[start..start + 3]);
        } else { self.index = u32::MAX; }
    }
    fn deserialize_params<F: crate::utils::Float>(&mut self, data: &[F]) {
        if self.index != u32::MAX {
            let i = self.index as usize;
            self.value = <vect3<T> as ParamType>::read_from(&data[i..i + 3]);
        }
    }
    fn update_params<F: crate::utils::Float>(&mut self, data: &[F]) {
        self.__update_params::<F, true>(data);
    }
    fn __update_params<F: crate::utils::Float, const DERIVATIVES: bool>(&mut self, data: &[F]) {
        if self.index != u32::MAX {
            let i = self.index as usize;
            self.work = <vect3<T> as ParamType>::read_from(&data[i..i + 3]);
        } else { self.work = self.value; }
        self.precompute::<DERIVATIVES>();
    }
    fn update_self(&mut self) {
        self.work = self.value;
        self.__precompute();
    }

    const PARAM_COUNT: u32 = 3;
    fn serialize_size(&self) -> u32 { if self.optimize { 3 } else { 0 } }
    fn param_symbols(base: &str, out: &mut std::vec::Vec<String>) {
        for suffix in <vect3<T> as ParamType>::SUFFIXES {
            out.push(format!("{}{}", base, suffix));
        }
    }
}

// ---------------------------------------------------------------------------
// EulerAngleParam -- gimbal-lock-free euler angles with reference rotation
// ---------------------------------------------------------------------------

/// Gimbal-lock-free euler angle parameter.
///
/// Instead of directly optimizing the three angles, this type maintains a
/// reference rotation matrix and optimizes a small delta rotation around it.
/// After each solver iteration, `advance()` folds the delta into the
/// reference rotation and resets the delta to zero, keeping the
/// linearization point near the identity where euler angles are well-behaved.
///
/// Convention: x = roll, y = pitch, z = yaw. Axes: x = forward, y = left,
/// z = up. Rotation order: R = Rz(yaw) * Ry(pitch) * Rx(roll).
///
/// The working Euler angles are derived from the composed matrix on demand.
///
/// A solve writes `value` from its reference rotation. While `value` holds
/// those angles the reference is kept, so the next solve and
/// `update_self()` start from the rotation the solve ended at, which the
/// angles hold to their rounding only. A `value` set since then replaces
/// the reference.
#[derive(Clone, Copy)]
pub struct EulerAngleParam<T: crate::utils::Float> {
    /// Whether the solver moves this rotation.
    pub optimize: bool,
    /// The euler angles (roll, pitch, yaw): initial in, optimized out.
    pub value: vect3<T>,
    index: u32,
    #[doc(hidden)] pub ref_rotation: matrix3<T>,
    #[doc(hidden)] pub delta: vect3<T>,
    #[doc(hidden)] pub rotation_matrix: matrix3<T>,
    /// Precomputed d(rotation_matrix)/d(delta.{x,y,z}) -- the pose rotation
    /// Jacobian, so constraints that differentiate through the rotation read it
    /// once per pose instead of rebuilding R_ref * dR(delta)/ddelta per
    /// observation.
    #[doc(hidden)] pub rotation_matrix_deriv: [matrix3<T>; 3],
}

impl<T: crate::utils::Float> Default for EulerAngleParam<T> {
    fn default() -> Self {
        Self {
            optimize: true,
            value: vect3::<T>::default(),
            index: u32::MAX,
            ref_rotation: matrix3::<T>::identity(),
            delta: vect3::<T>::default(),
            rotation_matrix: matrix3::<T>::identity(),
            rotation_matrix_deriv: [matrix3::<T>::identity(),
                                    matrix3::<T>::identity(),
                                    matrix3::<T>::identity()],
        }
    }
}

impl<T: crate::utils::Float> EulerAngleParam<T> {
    /// Create a new optimizable euler angle parameter with the given initial angles.
    pub fn new(value: vect3<T>) -> Self {
        Self { value, ..Default::default() }
    }
    /// Create a fixed (non-optimizable) euler angle parameter.
    pub fn fixed(value: vect3<T>) -> Self {
        Self { optimize: false, value, ..Default::default() }
    }
    /// Return the current working-copy euler angles (derived from ref_rotation * delta).
    pub fn work(&self) -> vect3<T> { self.rotation_matrix.get_euler_angles() }
    /// Return this parameter's index into the flat parameter vector, or `u32::MAX` if fixed.
    pub fn index(&self) -> u32 { self.index }
    /// Write per-component indices into `out`, or `u32::MAX` if fixed.
    pub fn write_indices(&self, out: &mut [u32]) { ParamSlot::write_param_indices(self, out) }
    /// Absorb current delta into reference rotation and reset delta. The
    /// composition is re-orthonormalized (`compose_reference`), so its
    /// rounding does not build up over the steps. A zero delta leaves
    /// the reference as it is.
    pub fn advance(&mut self) {
        self.ref_rotation = compose_reference(self.ref_rotation, self.delta);
        self.delta = vect3::<T>::default();
    }
    /// Precompute the composed rotation and its derivatives.
    #[doc(hidden)]
    pub fn __precompute(&mut self) {
        self.precompute::<true>();
    }

    fn precompute<const DERIVATIVES: bool>(&mut self) {
        if zero_step(self.delta) {
            self.rotation_matrix = self.ref_rotation;
            if DERIVATIVES {
                self.rotation_matrix_deriv = zero_step_rotation_deriv(self.ref_rotation);
            }
            return;
        }
        let (s, c) = self.delta.sincos();
        let dea_rot = matrix3::<T>::rotation_from_euler_angles_sincos(s, c);
        self.rotation_matrix = self.ref_rotation * dea_rot;
        if !DERIVATIVES { return; }
        // Pose rotation Jacobian: the composed rotation is linear in the delta
        // rotation, so d(R_ref*R(d))/dd.k = R_ref * dR(d)/dd.k. Read once per
        // pose by the constraint Jacobian instead of composed per observation.
        let dea_rot_deriv = matrix3::<T>::rotation_from_euler_angles_sincos_deriv(s, c);
        self.rotation_matrix_deriv = [self.ref_rotation * dea_rot_deriv[0],
                                      self.ref_rotation * dea_rot_deriv[1],
                                      self.ref_rotation * dea_rot_deriv[2]];
    }
}

impl<T: crate::utils::Float> ParamSlot for EulerAngleParam<T> {
    const COUNT: usize = 3;
    fn param_index(&self) -> u32 { self.index }
}

impl<T: crate::utils::Float> serde::Serialize for EulerAngleParam<T> where T: serde::Serialize {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let mut st = s.serialize_struct("EulerAngleParam", 2)?;
        st.serialize_field("optimize", &self.optimize)?;
        st.serialize_field("value", &self.value)?;
        st.end()
    }
}

impl<'de, T: crate::utils::Float + serde::Deserialize<'de>> serde::Deserialize<'de> for EulerAngleParam<T> {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        use serde::de::{self, MapAccess, Visitor};
        struct V<U>(std::marker::PhantomData<U>);
        impl<'de2, U: crate::utils::Float + serde::Deserialize<'de2>> Visitor<'de2> for V<U> {
            type Value = EulerAngleParam<U>;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("EulerAngleParam")
            }
            fn visit_map<A: MapAccess<'de2>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut opt = None; let mut val = None;
                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "optimize" => opt = Some(map.next_value()?),
                        "value" => val = Some(map.next_value()?),
                        _ => { let _ = map.next_value::<de::IgnoredAny>()?; }
                    }
                }
                Ok(EulerAngleParam {
                    optimize: opt.unwrap_or(true),
                    value: val.unwrap_or_default(),
                    ..Default::default()
                })
            }
        }
        d.deserialize_map(V::<T>(std::marker::PhantomData))
    }
}

impl<T: crate::utils::Float> Model for EulerAngleParam<T> where vect3<T>: ParamType {
    fn fold_param_span(&self, min: &mut u32, count: &mut u32) {
        ParamSlot::fold_param_span(self, min, count)
    }
    fn collect_param_blocks(&self, out: &mut std::vec::Vec<(u32, u32)>) {
        push_own_span(self, out)
    }

    fn serialize_params<F: crate::utils::Float>(&mut self, data: &mut std::vec::Vec<F>) {
        // Seed the reference from value for fixed params too -- constraints
        // evaluate a fixed rotation through ref_rotation as well.
        self.ref_rotation = reference_of_angles(self.ref_rotation, self.value);
        if self.optimize {
            self.index = data.len() as u32;
            data.push(F::zero()); data.push(F::zero()); data.push(F::zero());
        } else { self.index = u32::MAX; }
    }
    fn deserialize_params<F: crate::utils::Float>(&mut self, data: &[F]) {
        if self.index != u32::MAX {
            let i = self.index as usize;
            let dea = <vect3<T> as ParamType>::read_from(&data[i..i + 3]);
            self.ref_rotation = compose_reference(self.ref_rotation, dea);
            self.value = self.ref_rotation.get_euler_angles();
            self.delta = vect3::<T>::default();
        }
    }
    fn update_params<F: crate::utils::Float>(&mut self, data: &[F]) {
        self.__update_params::<F, true>(data);
    }
    fn __update_params<F: crate::utils::Float, const DERIVATIVES: bool>(&mut self, data: &[F]) {
        if self.index != u32::MAX {
            let i = self.index as usize;
            self.delta = <vect3<T> as ParamType>::read_from(&data[i..i + 3]);
        } else { self.delta = vect3::<T>::default(); }
        self.precompute::<DERIVATIVES>();
    }
    fn update_self(&mut self) {
        self.ref_rotation = reference_of_angles(self.ref_rotation, self.value);
        self.delta = vect3::<T>::default();
        self.__precompute();
    }

    const PARAM_COUNT: u32 = 3;
    fn serialize_size(&self) -> u32 { if self.optimize { 3 } else { 0 } }
    fn param_symbols(base: &str, out: &mut std::vec::Vec<String>) {
        for suffix in <vect3<T> as ParamType>::SUFFIXES {
            out.push(format!("{}{}", base, suffix));
        }
    }

    fn advance_params<F: crate::utils::Float>(&mut self, params: &mut [F]) {
        if self.index != u32::MAX {
            let i = self.index as usize;
            self.advance();
            params[i] = F::zero(); params[i + 1] = F::zero(); params[i + 2] = F::zero();
        }
    }

    fn set_references<'r>(&mut self, refs: &mut dyn FnMut(u32) -> Option<Reference<'r>>) {
        if self.index != u32::MAX && let Some(r) = refs(self.index) {
            self.ref_rotation = r.matrix();
            self.delta = vect3::<T>::default();
        }
    }
}

/// Whether a step is exactly zero. Every linearization of a solve is at a
/// zero step: an accepted step is folded into the reference first.
#[inline]
pub(crate) fn zero_step<T: crate::utils::Float>(v: vect3<T>) -> bool {
    v.x == T::zero() && v.y == T::zero() && v.z == T::zero()
}

/// The derivatives of `r * R(step)` by the step's three components at a
/// zero step, for the Euler-angle and the rotation-vector `R` alike: `r`
/// times the cross-product matrix of each basis vector, whose columns are
/// `r`'s columns with signs.
#[inline]
pub(crate) fn zero_step_rotation_deriv<T: crate::utils::Float>(r: matrix3<T>) -> [matrix3<T>; 3] {
    let [x, y, z] = r.transpose().rows;
    let o = vect3::<T>::default();
    [matrix3::from_cols(o, z, -y),
     matrix3::from_cols(-z, o, x),
     matrix3::from_cols(y, -x, o)]
}

/// An Euler-angle reference rotation moved by the step `delta`: `r
/// R(delta)`, then one Newton step towards the nearest rotation, `m (3 I -
/// m^T m) / 2`, which squares the product's distance from orthonormal. In
/// f32 the plain product drifts from orthonormal as steps compose into it
/// (2e-6 after 125 steps); with the Newton step it stays at f32's rounding.
/// A zero step returns `r` as it is. The device's `euler_advance`
/// (arael-gpu kernels/assembly.cpp) does the same.
fn compose_reference<T: crate::utils::Float>(r: matrix3<T>, delta: vect3<T>) -> matrix3<T> {
    if zero_step(delta) {
        return r;
    }
    let m = r * matrix3::<T>::rotation_from_euler_angles(delta);
    let three = T::from(3.0).unwrap();
    (m * (matrix3::<T>::identity() * three - m.transpose() * m)) * T::half()
}

/// The reference rotation of an Euler-angle parameter whose `value` is
/// `angles`: `held`, the reference it has, while `angles` are the angles
/// `held` reads back as, else the rotation of `angles`.
///
/// A solve writes `value` from its reference, and the angles lose a part of
/// the rotation to rounding. Keeping the reference starts the next solve at
/// the rotation the last one ended at. A `value` set since then takes a new
/// reference.
fn reference_of_angles<T: crate::utils::Float>(held: matrix3<T>, angles: vect3<T>) -> matrix3<T> {
    let read = held.get_euler_angles();
    if read.x == angles.x && read.y == angles.y && read.z == angles.z {
        return held;
    }
    matrix3::<T>::rotation_from_euler_angles(angles)
}

/// A 3x3 matrix from its row-major f64 entries.
fn matrix_from_rows<T: crate::utils::Float>(m: [f64; 9]) -> matrix3<T> {
    let c = |k: usize| T::from(m[k]).unwrap();
    matrix3 { rows: [vect3::new(c(0), c(1), c(2)), vect3::new(c(3), c(4), c(5)), vect3::new(c(6), c(7), c(8))] }
}

// ---------------------------------------------------------------------------
// MixedEulerAngleParam -- EulerAngleParam with its state in a wide scalar
// ---------------------------------------------------------------------------

/// [`EulerAngleParam`] with its state in a wide scalar `H` whatever the
/// body's `T`: the rotation an f32 model reads in `H` inside a `with_wide`
/// scope of a constraint body.
///
/// `value`, the reference rotation, the delta and the composed rotation use
/// `H`. The rotation matrix and its Jacobian are narrowed to `T` for the
/// body. `work()` extracts angles in `H` and narrows them to `T` on demand.
/// Re-centering composes in `H`, so accepted steps accumulate
/// without `T` rounding. `H` is f64 by default and must be the root's wide
/// scalar (`wide = <type>` on `#[arael(root, ...)]`, f64 when absent); the
/// macro reports a mismatch. Same convention and parameterization as
/// `EulerAngleParam`: a delta of euler angles (roll, pitch, yaw) composed
/// with a reference, R = Rz(yaw) * Ry(pitch) * Rx(roll). With `T = H` it
/// is `EulerAngleParam<H>` holding its rotation twice; use that instead.
///
/// ```rust,ignore
/// #[arael::model]
/// #[arael(constraint(hb, {
///     let pc = cam.ea.rotation_matrix() * pt.pos + cam.t;
///     [with_wide(cam.f * (-pc.x / pc.z) - obs.x)]
/// }))]
/// struct Obs<T: Float> { /* ... */ }
///
/// struct Camera<T: Float> {
///     ea: MixedEulerAngleParam<T>,   // f64 rotation inside the scope
///     t: Param<vect3<T>>,
///     f: Param<T>,
///     hb: SelfBlock<Camera<T>, T>,
/// }
/// ```
#[derive(Clone, Copy)]
pub struct MixedEulerAngleParam<T: crate::utils::Float, H: crate::utils::Wide<T> = f64> {
    /// Whether the solver moves this rotation.
    pub optimize: bool,
    /// The euler angles (roll, pitch, yaw) in `H`: initial in, optimized out.
    pub value: vect3<H>,
    index: u32,
    #[doc(hidden)] pub ref_rotation: matrix3<H>,
    #[doc(hidden)] pub delta: vect3<H>,
    /// The composed rotation in `H`, and narrowed to `T`.
    #[doc(hidden)] pub rotation_matrix_wide: matrix3<H>,
    #[doc(hidden)] pub rotation_matrix: matrix3<T>,
    /// d(rotation_matrix)/d(delta.{x,y,z}), composed in `H` and narrowed.
    #[doc(hidden)] pub rotation_matrix_deriv: [matrix3<T>; 3],
}

/// `v` with every component narrowed to `T`.
fn narrow_vect3<T: crate::utils::Float, H: crate::utils::Wide<T>>(v: vect3<H>) -> vect3<T> {
    vect3::new(v.x.narrow(), v.y.narrow(), v.z.narrow())
}

/// `m` with every entry narrowed to `T`.
fn narrow_matrix3<T: crate::utils::Float, H: crate::utils::Wide<T>>(m: matrix3<H>) -> matrix3<T> {
    matrix3::from_rows(narrow_vect3(m[0]), narrow_vect3(m[1]), narrow_vect3(m[2]))
}

impl<T: crate::utils::Float, H: crate::utils::Wide<T>> Default for MixedEulerAngleParam<T, H> {
    fn default() -> Self {
        Self {
            optimize: true,
            value: vect3::<H>::default(),
            index: u32::MAX,
            ref_rotation: matrix3::<H>::identity(),
            delta: vect3::<H>::default(),
            rotation_matrix_wide: matrix3::<H>::identity(),
            rotation_matrix: matrix3::<T>::identity(),
            rotation_matrix_deriv: [matrix3::<T>::identity(),
                                    matrix3::<T>::identity(),
                                    matrix3::<T>::identity()],
        }
    }
}

impl<T: crate::utils::Float, H: crate::utils::Wide<T>> MixedEulerAngleParam<T, H> {
    /// Create a new optimizable euler angle parameter with the given initial angles.
    pub fn new(value: vect3<H>) -> Self {
        Self { value, ..Default::default() }
    }
    /// Create a fixed (non-optimizable) euler angle parameter.
    pub fn fixed(value: vect3<H>) -> Self {
        Self { optimize: false, value, ..Default::default() }
    }
    /// Return the current working-copy euler angles in `T` (from ref_rotation * delta).
    pub fn work(&self) -> vect3<T> { narrow_vect3(self.rotation_matrix_wide.get_euler_angles()) }
    /// Return this parameter's index into the flat parameter vector, or `u32::MAX` if fixed.
    pub fn index(&self) -> u32 { self.index }
    /// Write per-component indices into `out`, or `u32::MAX` if fixed.
    pub fn write_indices(&self, out: &mut [u32]) { ParamSlot::write_param_indices(self, out) }
    /// Absorb current delta into reference rotation and reset delta,
    /// re-orthonormalized as [`EulerAngleParam::advance`].
    pub fn advance(&mut self) {
        self.ref_rotation = compose_reference(self.ref_rotation, self.delta);
        self.delta = vect3::<H>::default();
    }
    /// Precompute the wide and narrow rotation matrices and the narrow Jacobian.
    #[doc(hidden)]
    pub fn __precompute(&mut self) {
        self.precompute::<true>();
    }

    fn precompute<const DERIVATIVES: bool>(&mut self) {
        if zero_step(self.delta) {
            self.rotation_matrix_wide = self.ref_rotation;
            self.rotation_matrix = narrow_matrix3(self.ref_rotation);
            if DERIVATIVES {
                self.rotation_matrix_deriv = zero_step_rotation_deriv(self.ref_rotation).map(narrow_matrix3);
            }
            return;
        }
        let (s, c) = self.delta.sincos();
        let dea_rot = matrix3::<H>::rotation_from_euler_angles_sincos(s, c);
        self.rotation_matrix_wide = self.ref_rotation * dea_rot;
        self.rotation_matrix = narrow_matrix3(self.rotation_matrix_wide);
        if !DERIVATIVES { return; }
        // d(R_ref*R(d))/dd.k = R_ref * dR(d)/dd.k, composed in H and
        // narrowed once per pose.
        let dea_rot_deriv = matrix3::<H>::rotation_from_euler_angles_sincos_deriv(s, c);
        self.rotation_matrix_deriv = [narrow_matrix3(self.ref_rotation * dea_rot_deriv[0]),
                                      narrow_matrix3(self.ref_rotation * dea_rot_deriv[1]),
                                      narrow_matrix3(self.ref_rotation * dea_rot_deriv[2])];
    }
}

impl<T: crate::utils::Float, H: crate::utils::Wide<T>> ParamSlot for MixedEulerAngleParam<T, H> {
    const COUNT: usize = 3;
    fn param_index(&self) -> u32 { self.index }
}

impl<T: crate::utils::Float, H: crate::utils::Wide<T> + serde::Serialize> serde::Serialize for MixedEulerAngleParam<T, H> {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let mut st = s.serialize_struct("MixedEulerAngleParam", 2)?;
        st.serialize_field("optimize", &self.optimize)?;
        st.serialize_field("value", &self.value)?;
        st.end()
    }
}

impl<'de, T: crate::utils::Float, H: crate::utils::Wide<T> + serde::Deserialize<'de>> serde::Deserialize<'de> for MixedEulerAngleParam<T, H> {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        use serde::de::{self, MapAccess, Visitor};
        struct V<U, W>(std::marker::PhantomData<(U, W)>);
        impl<'de2, U: crate::utils::Float, W: crate::utils::Wide<U> + serde::Deserialize<'de2>> Visitor<'de2> for V<U, W> {
            type Value = MixedEulerAngleParam<U, W>;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("MixedEulerAngleParam")
            }
            fn visit_map<A: MapAccess<'de2>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut opt = None; let mut val = None;
                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "optimize" => opt = Some(map.next_value()?),
                        "value" => val = Some(map.next_value()?),
                        _ => { let _ = map.next_value::<de::IgnoredAny>()?; }
                    }
                }
                Ok(MixedEulerAngleParam {
                    optimize: opt.unwrap_or(true),
                    value: val.unwrap_or_default(),
                    ..Default::default()
                })
            }
        }
        d.deserialize_map(V::<T, H>(std::marker::PhantomData))
    }
}

impl<T: crate::utils::Float, H: crate::utils::Wide<T>> Model for MixedEulerAngleParam<T, H>
    where vect3<T>: ParamType, vect3<H>: ParamType
{
    fn fold_param_span(&self, min: &mut u32, count: &mut u32) {
        ParamSlot::fold_param_span(self, min, count)
    }
    fn collect_param_blocks(&self, out: &mut std::vec::Vec<(u32, u32)>) {
        push_own_span(self, out)
    }

    fn serialize_params<F: crate::utils::Float>(&mut self, data: &mut std::vec::Vec<F>) {
        // Seed the reference from value for fixed params too -- constraints
        // evaluate a fixed rotation through ref_rotation as well.
        self.ref_rotation = reference_of_angles(self.ref_rotation, self.value);
        if self.optimize {
            self.index = data.len() as u32;
            data.push(F::zero()); data.push(F::zero()); data.push(F::zero());
        } else { self.index = u32::MAX; }
    }
    fn deserialize_params<F: crate::utils::Float>(&mut self, data: &[F]) {
        if self.index != u32::MAX {
            let i = self.index as usize;
            let dea = <vect3<H> as ParamType>::read_from(&data[i..i + 3]);
            self.ref_rotation = compose_reference(self.ref_rotation, dea);
            self.value = self.ref_rotation.get_euler_angles();
            self.delta = vect3::<H>::default();
        }
    }
    fn update_params<F: crate::utils::Float>(&mut self, data: &[F]) {
        self.__update_params::<F, true>(data);
    }
    fn __update_params<F: crate::utils::Float, const DERIVATIVES: bool>(&mut self, data: &[F]) {
        if self.index != u32::MAX {
            let i = self.index as usize;
            self.delta = <vect3<H> as ParamType>::read_from(&data[i..i + 3]);
        } else { self.delta = vect3::<H>::default(); }
        self.precompute::<DERIVATIVES>();
    }
    fn update_self(&mut self) {
        self.ref_rotation = reference_of_angles(self.ref_rotation, self.value);
        self.delta = vect3::<H>::default();
        self.__precompute();
    }

    const PARAM_COUNT: u32 = 3;
    fn serialize_size(&self) -> u32 { if self.optimize { 3 } else { 0 } }
    fn param_symbols(base: &str, out: &mut std::vec::Vec<String>) {
        for suffix in <vect3<T> as ParamType>::SUFFIXES {
            out.push(format!("{}{}", base, suffix));
        }
    }

    fn advance_params<F: crate::utils::Float>(&mut self, params: &mut [F]) {
        if self.index != u32::MAX {
            let i = self.index as usize;
            self.advance();
            params[i] = F::zero(); params[i + 1] = F::zero(); params[i + 2] = F::zero();
        }
    }

    fn set_references<'r>(&mut self, refs: &mut dyn FnMut(u32) -> Option<Reference<'r>>) {
        if self.index != u32::MAX && let Some(r) = refs(self.index) {
            self.ref_rotation = r.matrix();
            self.delta = vect3::<H>::default();
        }
    }
}

// ---------------------------------------------------------------------------
// QuaternionParam -- gimbal-lock-free rotation with a quaternion reference
// ---------------------------------------------------------------------------

/// Gimbal-lock-free rotation parameter with a quaternion reference.
///
/// Each accepted rotation-vector step updates the unit quaternion and
/// resets the step to zero. For f32 parameters the composition and
/// normalization use f64 on the CPU and the wide scalar on a GPU. The
/// stored reference and the rotation matrix remain in f32.
/// Constraints read the same matrix fields as for [`EulerAngleParam`].
///
/// `value` is the initial orientation going in and the optimized orientation
/// coming out: the solver keeps its working state in an internal reference
/// quaternion and syncs `value` only when `deserialize_params` reads
/// the result back. As with the other rotation parameters, call
/// `deserialize(&result.x)` after a solve to get the result.
///
/// Convention: x = roll, y = pitch, z = yaw. Axes: x = forward, y = left,
/// z = up. Rotation order: R = Rz(yaw) * Ry(pitch) * Rx(roll).
#[derive(Clone, Copy)]
pub struct QuaternionParam<T: crate::utils::Float> {
    /// Whether the solver moves this rotation.
    pub optimize: bool,
    /// Initial orientation in, optimized orientation out (synced by
    /// `deserialize_params`); a unit quaternion.
    pub value: crate::quatern::quatern<T>,
    /// Solver-internal reference orientation, kept as a unit quaternion;
    /// `advance` folds each accepted delta into it (renormalized).
    ref_value: crate::quatern::quatern<T>,
    index: u32,
    #[doc(hidden)] pub ref_rotation: matrix3<T>,
    #[doc(hidden)] pub delta: vect3<T>,
    #[doc(hidden)] pub rotation_matrix: matrix3<T>,
    /// Precomputed d(rotation_matrix)/d(delta.{x,y,z}) -- the pose rotation
    /// Jacobian, so constraints that differentiate through the retraction read
    /// it once per pose instead of recomputing it per observation.
    #[doc(hidden)] pub rotation_matrix_deriv: [matrix3<T>; 3],
}

impl<T: crate::utils::Float> Default for QuaternionParam<T> {
    fn default() -> Self {
        Self {
            optimize: true,
            value: crate::quatern::quatern::<T>::identity(),
            ref_value: crate::quatern::quatern::<T>::identity(),
            index: u32::MAX,
            ref_rotation: matrix3::<T>::identity(),
            delta: vect3::<T>::default(),
            rotation_matrix: matrix3::<T>::identity(),
            rotation_matrix_deriv: [matrix3::<T>::identity(),
                                    matrix3::<T>::identity(),
                                    matrix3::<T>::identity()],
        }
    }
}

impl<T: crate::utils::Float> QuaternionParam<T> {
    /// Create an optimizable rotation parameter from an initial quaternion.
    pub fn new(value: crate::quatern::quatern<T>) -> Self {
        Self { value: reference_quaternion(value), ..Default::default() }
    }
    /// Create a fixed (non-optimizable) rotation parameter.
    pub fn fixed(value: crate::quatern::quatern<T>) -> Self {
        Self { optimize: false, value: reference_quaternion(value), ..Default::default() }
    }
    /// Create from initial euler angles (roll, pitch, yaw).
    pub fn from_euler_angles(ea: vect3<T>) -> Self {
        Self::new(crate::quatern::quatern::<T>::from_euler_angles(ea))
    }
    /// Create from an initial axis-angle rotation (axis must be unit).
    pub fn from_axis_angle(axis: vect3<T>, angle: T) -> Self {
        Self::new(crate::quatern::quatern::<T>::from_axis_angle(axis, angle))
    }
    /// Create from an initial rotation matrix.
    pub fn from_rotation_matrix(m: matrix3<T>) -> Self {
        Self::new(crate::quatern::quatern::<T>::from_rotation_matrix(m))
    }
    /// The working orientation as euler angles (from `ref_rotation * R(delta)`).
    /// Named apart from the other params' `work()` because it is not the type
    /// of `value`.
    pub fn work_euler_angles(&self) -> vect3<T> { self.rotation_matrix.get_euler_angles() }
    /// Return this parameter's index into the flat parameter vector, or `u32::MAX` if fixed.
    pub fn index(&self) -> u32 { self.index }
    /// Write per-component indices into `out`, or `u32::MAX` if fixed.
    pub fn write_indices(&self, out: &mut [u32]) { ParamSlot::write_param_indices(self, out) }
    /// Absorb the current delta (a rotation vector) into the internal
    /// reference quaternion via the retraction (renormalized) and reset
    /// delta. `value` is left untouched -- it syncs on deserialize.
    pub fn advance(&mut self) {
        self.ref_value = retract_quaternion(self.ref_value, self.delta);
        self.ref_rotation = self.ref_value.rotation_matrix();
        self.delta = vect3::<T>::default();
    }
    /// The reference quaternion (w, x, y, z) in f64: what the device
    /// assembly's pack walk reads.
    #[doc(hidden)]
    pub fn __reference_quaternion(&self) -> [f64; 4] {
        let q = self.ref_value;
        let f = |v: T| v.to_f64().unwrap();
        [f(q.t), f(q.v.x), f(q.v.y), f(q.v.z)]
    }
    /// Precompute the composed rotation R_ref * R(delta) and its Jacobian.
    #[doc(hidden)]
    pub fn __precompute(&mut self) {
        self.precompute::<true>();
    }

    fn precompute<const DERIVATIVES: bool>(&mut self) {
        if zero_step(self.delta) {
            self.rotation_matrix = self.ref_rotation;
            if DERIVATIVES {
                self.rotation_matrix_deriv = zero_step_rotation_deriv(self.ref_rotation);
            }
            return;
        }
        let dea_rot = matrix3::<T>::from_rotation_vector_small(self.delta);
        self.rotation_matrix = self.ref_rotation * dea_rot;
        if !DERIVATIVES { return; }
        // Compose the retraction's Jacobian with the reference: the composed
        // rotation is linear in the retraction, so d(R_ref*R(d))/dd.k =
        // R_ref * dR(d)/dd.k. Read once per pose by the constraint Jacobian.
        let d = matrix3::<T>::from_rotation_vector_small_deriv(self.delta);
        self.rotation_matrix_deriv = [self.ref_rotation * d[0],
                                      self.ref_rotation * d[1],
                                      self.ref_rotation * d[2]];
    }
}

impl<T: crate::utils::Float> ParamSlot for QuaternionParam<T> {
    const COUNT: usize = 3;
    fn param_index(&self) -> u32 { self.index }
}

impl<T: crate::utils::Float> serde::Serialize for QuaternionParam<T> where T: serde::Serialize {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let mut st = s.serialize_struct("QuaternionParam", 2)?;
        st.serialize_field("optimize", &self.optimize)?;
        st.serialize_field("value", &self.value)?;
        st.end()
    }
}

impl<'de, T: crate::utils::Float + serde::Deserialize<'de>> serde::Deserialize<'de> for QuaternionParam<T> {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        use serde::de::{self, MapAccess, Visitor};
        struct V<U>(std::marker::PhantomData<U>);
        impl<'de2, U: crate::utils::Float + serde::Deserialize<'de2>> Visitor<'de2> for V<U> {
            type Value = QuaternionParam<U>;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("QuaternionParam")
            }
            fn visit_map<A: MapAccess<'de2>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut opt = None; let mut val = None;
                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "optimize" => opt = Some(map.next_value()?),
                        "value" => val = Some(map.next_value()?),
                        _ => { let _ = map.next_value::<de::IgnoredAny>()?; }
                    }
                }
                let value = val.unwrap_or_else(crate::quatern::quatern::<U>::identity);
                Ok(QuaternionParam {
                    optimize: opt.unwrap_or(true),
                    value: reference_quaternion(value),
                    ..Default::default()
                })
            }
        }
        d.deserialize_map(V::<T>(std::marker::PhantomData))
    }
}

impl<T: crate::utils::Float> Model for QuaternionParam<T> where vect3<T>: ParamType {
    fn fold_param_span(&self, min: &mut u32, count: &mut u32) {
        ParamSlot::fold_param_span(self, min, count)
    }
    fn collect_param_blocks(&self, out: &mut std::vec::Vec<(u32, u32)>) {
        push_own_span(self, out)
    }

    fn serialize_params<F: crate::utils::Float>(&mut self, data: &mut std::vec::Vec<F>) {
        // Seed the internal reference from value for fixed params too --
        // constraints evaluate a fixed rotation through ref_rotation as well.
        self.ref_value = reference_quaternion(self.value);
        self.ref_rotation = self.ref_value.rotation_matrix();
        if self.optimize {
            self.index = data.len() as u32;
            data.push(F::zero()); data.push(F::zero()); data.push(F::zero());
        } else { self.index = u32::MAX; }
    }
    fn deserialize_params<F: crate::utils::Float>(&mut self, data: &[F]) {
        if self.index != u32::MAX {
            let i = self.index as usize;
            let dvec = <vect3<T> as ParamType>::read_from(&data[i..i + 3]);
            // Fold the handed-back rotation-vector delta with the same
            // retraction advance uses. The reference itself is not mutated,
            // so repeated deserialize calls are idempotent.
            self.value = retract_quaternion(self.ref_value, dvec);
            self.ref_rotation = self.value.rotation_matrix();
            self.delta = vect3::<T>::default();
        }
    }
    fn update_params<F: crate::utils::Float>(&mut self, data: &[F]) {
        self.__update_params::<F, true>(data);
    }
    fn __update_params<F: crate::utils::Float, const DERIVATIVES: bool>(&mut self, data: &[F]) {
        if self.index != u32::MAX {
            let i = self.index as usize;
            self.delta = <vect3<T> as ParamType>::read_from(&data[i..i + 3]);
        } else { self.delta = vect3::<T>::default(); }
        self.precompute::<DERIVATIVES>();
    }
    fn update_self(&mut self) {
        self.ref_value = reference_quaternion(self.value);
        self.ref_rotation = self.ref_value.rotation_matrix();
        self.delta = vect3::<T>::default();
        self.__precompute();
    }

    const PARAM_COUNT: u32 = 3;
    fn serialize_size(&self) -> u32 { if self.optimize { 3 } else { 0 } }
    fn param_symbols(base: &str, out: &mut std::vec::Vec<String>) {
        for suffix in <vect3<T> as ParamType>::SUFFIXES {
            out.push(format!("{}{}", base, suffix));
        }
    }

    fn advance_params<F: crate::utils::Float>(&mut self, params: &mut [F]) {
        if self.index != u32::MAX {
            let i = self.index as usize;
            self.advance();
            params[i] = F::zero(); params[i + 1] = F::zero(); params[i + 2] = F::zero();
        }
    }

    fn set_references<'r>(&mut self, refs: &mut dyn FnMut(u32) -> Option<Reference<'r>>) {
        if self.index != u32::MAX && let Some(r) = refs(self.index) {
            self.ref_value = r.quaternion();
            self.ref_rotation = self.ref_value.rotation_matrix();
            self.delta = vect3::<T>::default();
        }
    }

}

// ---------------------------------------------------------------------------
// No-op Model impls for leaf types
// ---------------------------------------------------------------------------

// Every Model method defaults to a no-op, so a leaf type participates
// with an empty impl. Kept in step with impl_scalar_model_sym! below: a
// primitive field needs both a Model and a ModelSym to be usable without
// `#[arael(skip)]`.
macro_rules! impl_model_noop {
    ($($ty:ty),* $(,)?) => {
        $( impl Model for $ty {} )*
    };
}

impl_model_noop!(
    bool, char, String,
    i8, i16, i32, i64, i128, isize,
    u8, u16, u32, u64, u128, usize,
    f32, f64, crate::df32,
);

macro_rules! impl_model_noop_generic {
    ($($m:ident :: $t:ident),* $(,)?) => {
        $( impl<F: crate::utils::Float> Model for crate::$m::$t<F> {} )*
    };
}

impl_model_noop_generic!(
    vect::vect3, vect::vect2,
    matrix::matrix3, matrix::matrix2,
    quatern::quatern,
);

impl<F: crate::utils::Float, const N: usize> Model for crate::vect::vect<F, N> {}
impl<F: crate::utils::Float, const R: usize, const C: usize> Model
    for crate::matrix::matrix<F, R, C> {}

impl<T> Model for crate::refs::Ref<T> {}

// ---------------------------------------------------------------------------
// Collection Model impls -- iterate and recurse
// ---------------------------------------------------------------------------

macro_rules! impl_model_collection {
    ($ty:ty, $iter_mut:ident) => {
        impl<T: Model> Model for $ty {
            fn serialize_params<F: crate::utils::Float>(&mut self, data: &mut std::vec::Vec<F>) {
                for item in self.$iter_mut() { item.serialize_params(data); }
            }
            fn deserialize_params<F: crate::utils::Float>(&mut self, data: &[F]) {
                for item in self.$iter_mut() { item.deserialize_params(data); }
            }
            fn update_params<F: crate::utils::Float>(&mut self, data: &[F]) {
                self.__update_params::<F, true>(data);
            }
            fn __update_params<F: crate::utils::Float, const DERIVATIVES: bool>(&mut self, data: &[F]) {
                for item in self.$iter_mut() { item.__update_params::<F, DERIVATIVES>(data); }
            }
            fn update_self(&mut self) {
                for item in self.$iter_mut() { item.update_self(); }
            }
            fn __refresh_after_deserialize(&mut self) {
                for item in self.$iter_mut() { item.__refresh_after_deserialize(); }
            }
            fn advance_params<F: crate::utils::Float>(&mut self, params: &mut [F]) {
                for item in self.$iter_mut() { item.advance_params(params); }
            }
            fn set_references<'r>(&mut self, refs: &mut dyn FnMut(u32) -> Option<Reference<'r>>) {
                for item in self.$iter_mut() { item.set_references(refs); }
            }
            fn collect_param_blocks(&self, out: &mut std::vec::Vec<(u32, u32)>) {
                for item in self.iter() { item.collect_param_blocks(out); }
            }
            fn release_blocks(&mut self) {
                for item in self.$iter_mut() { item.release_blocks(); }
            }
            fn serialize_size(&self) -> u32 {
                self.iter().map(|item| item.serialize_size()).sum()
            }
        }
    };
}

impl_model_collection!(std::vec::Vec<T>, iter_mut);
impl_model_collection!(crate::refs::Vec<T>, iter_mut);
impl_model_collection!(crate::refs::Deque<T>, iter_mut);

// Arena needs a manual impl because iter()/iter_mut() return impl Iterator
impl<T: Model> Model for crate::refs::Arena<T> {
    fn serialize_params<F: crate::utils::Float>(&mut self, data: &mut std::vec::Vec<F>) {
        for item in self.iter_mut() { item.serialize_params(data); }
    }
    fn deserialize_params<F: crate::utils::Float>(&mut self, data: &[F]) {
        for item in self.iter_mut() { item.deserialize_params(data); }
    }
    fn update_params<F: crate::utils::Float>(&mut self, data: &[F]) {
        self.__update_params::<F, true>(data);
    }
    fn __update_params<F: crate::utils::Float, const DERIVATIVES: bool>(&mut self, data: &[F]) {
        for item in self.iter_mut() { item.__update_params::<F, DERIVATIVES>(data); }
    }
    fn update_self(&mut self) {
        for item in self.iter_mut() { item.update_self(); }
    }
    fn __refresh_after_deserialize(&mut self) {
        for item in self.iter_mut() { item.__refresh_after_deserialize(); }
    }
    fn advance_params<F: crate::utils::Float>(&mut self, params: &mut [F]) {
        for item in self.iter_mut() { item.advance_params(params); }
    }
    fn set_references<'r>(&mut self, refs: &mut dyn FnMut(u32) -> Option<Reference<'r>>) {
        for item in self.iter_mut() { item.set_references(refs); }
    }
    fn collect_param_blocks(&self, out: &mut std::vec::Vec<(u32, u32)>) {
        for item in self.iter() { item.collect_param_blocks(out); }
    }
    fn release_blocks(&mut self) {
        for item in self.iter_mut() { item.release_blocks(); }
    }
    fn serialize_size(&self) -> u32 {
        self.iter().map(|item| item.serialize_size()).sum()
    }
}

impl<T: Model> Model for Option<T> {
    fn serialize_params<F: crate::utils::Float>(&mut self, data: &mut std::vec::Vec<F>) {
        if let Some(inner) = self { inner.serialize_params(data); }
    }
    fn deserialize_params<F: crate::utils::Float>(&mut self, data: &[F]) {
        if let Some(inner) = self { inner.deserialize_params(data); }
    }
    fn update_params<F: crate::utils::Float>(&mut self, data: &[F]) {
        self.__update_params::<F, true>(data);
    }
    fn __update_params<F: crate::utils::Float, const DERIVATIVES: bool>(&mut self, data: &[F]) {
        if let Some(inner) = self { inner.__update_params::<F, DERIVATIVES>(data); }
    }
    fn update_self(&mut self) {
        if let Some(inner) = self { inner.update_self(); }
    }
    fn __refresh_after_deserialize(&mut self) {
        if let Some(inner) = self { inner.__refresh_after_deserialize(); }
    }
    fn advance_params<F: crate::utils::Float>(&mut self, params: &mut [F]) {
        if let Some(inner) = self { inner.advance_params(params); }
    }
    fn set_references<'r>(&mut self, refs: &mut dyn FnMut(u32) -> Option<Reference<'r>>) {
        if let Some(inner) = self { inner.set_references(refs); }
    }
    fn serialize_size(&self) -> u32 {
        if let Some(inner) = self { inner.serialize_size() } else { 0 }
    }
    fn collect_param_blocks(&self, out: &mut std::vec::Vec<(u32, u32)>) {
        if let Some(inner) = self { inner.collect_param_blocks(out); }
    }
    fn release_blocks(&mut self) {
        if let Some(inner) = self { inner.release_blocks(); }
    }
}

// ---------------------------------------------------------------------------
// SelfBlock / CrossBlock -- the block markers
// ---------------------------------------------------------------------------


use arael_faer::ValueIndex;
use crate::store::HessianBinder;
/// Declares that one entity has a diagonal Hessian block.
///
/// The block itself is a marker. Its values -- the upper triangle of the
/// Gauss-Newton Hessian approximation (2*dr*dr^T) over that entity's own
/// parameters, and the entity's gradient -- live in a
/// [`SelfBlockArray`](crate::store::SelfBlockArray)
/// in the block store, the generated `<Root>Blocks` struct the solve keeps
/// in its [`Context`](crate::threads::Context). The marker's
/// [`slot`](Self::slot) is its index into that array.
/// `N` equals `A::PARAM_COUNT`, `M` the triangle length `N*(N+1)/2`.
/// `T` is the float type (f32 or f64, default f64).
///
/// Declared as a field on the entity, one per entity that has parameters.
#[derive(Clone)]
pub struct SelfBlock<A, const N: usize, const M: usize, T: crate::utils::Float = f64> {
    /// This block's position in its container's array of the solve's
    /// block store, or `u32::MAX` before the store's build has wired it.
    /// An entity reached through a `Ref` has no ordinal at the write
    /// site, so the block carries its own.
    slot: u32,
    _marker: std::marker::PhantomData<(A, T)>,
}

impl<A, const N: usize, const M: usize, T: crate::utils::Float> Default for SelfBlock<A, N, M, T> {
    fn default() -> Self { Self::new() }
}

impl<A, const N: usize, const M: usize, T: crate::utils::Float> SelfBlock<A, N, M, T> {
    /// Compile-time guard that `M` matches `N` (the macro sets both; a
    /// hand-written mismatch fails here rather than corrupting silently).
    const CHECK_M: () = assert!(M == N * (N + 1) / 2, "SelfBlock: M must equal N*(N+1)/2");

    /// A new, unwired block.
    pub fn new() -> Self {
        let () = Self::CHECK_M;
        SelfBlock { slot: u32::MAX, _marker: std::marker::PhantomData }
    }

    /// This block's position in its container's store array; `u32::MAX`
    /// until the build wires it.
    #[inline]
    pub fn slot(&self) -> u32 { self.slot }

    /// Set this block's store position. The build calls it once per
    /// instance, in container order.
    #[inline]
    pub fn set_slot(&mut self, slot: u32) { self.slot = slot; }

    /// No-op: the block owns no storage to free. Kept so a generated
    /// `release_blocks` can call it uniformly.
    pub fn release(&mut self) {}
}

/// The heap-backed twin of [`SelfBlock`], kept as an alias of it.
///
/// Up to 0.8.3 a block field was the container: `SelfBlock` embedded its
/// Hessian triangle in the entity struct as a fixed array, and this twin
/// held the same behind a `Box` so it could be freed between solves and
/// skipped for a frozen sub-tree. From 0.9.0 a block field declares a
/// block and holds no values, so there is nothing to box and nothing to
/// choose between. Use [`SelfBlock`].
#[deprecated(since = "0.9.0", note = "a block declares, it does not store; use SelfBlock")]
pub type BoxedSelfBlock<A, const N: usize, const M: usize, T = f64> = SelfBlock<A, N, M, T>;

/// Declares that two entities are coupled in the Hessian.
///
/// The block itself is a marker. Its values -- the rectangular A x B cross
/// pairs, and nothing else -- live in a
/// [`CrossBlockArray`](crate::store::CrossBlockArray) in the block
/// store, the generated `<Root>Blocks` struct the solve keeps in its
/// [`Context`](crate::threads::Context). The marker's
/// [`slot`](Self::slot) is its index into that array. A's gradient and A-A
/// diagonal belong to A's own [`SelfBlock`]; same for B. So every
/// `dr/dp_i * dr/dp_j` pair is written in exactly one place.
///
/// `NA = A::PARAM_COUNT`, `NB = B::PARAM_COUNT`, and the tile is NA x NB
/// row-major. `T` is the float type (f32 or f64, default f64).
///
/// Placement: normally a field on the constraint struct itself (one tile
/// per constraint instance). When many constraints couple the SAME two
/// entities, declare ONE CrossBlock on a struct that holds the constraint
/// collection and name it with the `constraint(parent.<field>, ...)` block
/// spec -- every instance then accumulates into that shared tile. With
/// Ref fields on the constraint (declared in `[Ref<A>, Ref<B>]` order)
/// all instances under one parent must reference the same (A, B) pair --
/// a mismatch panics at solve setup; with none, the parent's own ref
/// fields fill the slots and bodies read `parent.<ref>.<field>`. See
/// docs/MODEL.md, "Shared CrossBlock on a containing parent".
pub struct CrossBlock<A, B, const NA: usize, const NB: usize, const P: usize, T: crate::utils::Float = f64> {
    /// See [`SelfBlock::slot`].
    slot: u32,
    _marker: std::marker::PhantomData<(A, B, T)>,
}

impl<A, B, const NA: usize, const NB: usize, const P: usize, T: crate::utils::Float> Clone for CrossBlock<A, B, NA, NB, P, T> {
    fn clone(&self) -> Self {
        CrossBlock { slot: self.slot, _marker: std::marker::PhantomData }
    }
}

impl<A, B, const NA: usize, const NB: usize, const P: usize, T: crate::utils::Float> Default for CrossBlock<A, B, NA, NB, P, T> {
    fn default() -> Self { Self::new() }
}

impl<A, B, const NA: usize, const NB: usize, const P: usize, T: crate::utils::Float> CrossBlock<A, B, NA, NB, P, T> {
    /// Compile-time guard that `P` matches `NA*NB` (set by the macro).
    const CHECK_P: () = assert!(P == NA * NB, "CrossBlock: P must equal NA*NB");

    /// A new, unwired tile.
    pub fn new() -> Self {
        let () = Self::CHECK_P;
        CrossBlock { slot: u32::MAX, _marker: std::marker::PhantomData }
    }

    /// Return the number of parameters belonging to model A.
    pub fn na(&self) -> usize { NA }
    /// Return the number of parameters belonging to model B.
    pub fn nb(&self) -> usize { NB }

    /// See [`SelfBlock::slot`].
    #[inline]
    pub fn slot(&self) -> u32 { self.slot }

    /// See [`SelfBlock::set_slot`].
    #[inline]
    pub fn set_slot(&mut self, slot: u32) { self.slot = slot; }

    /// No-op: the tile owns no storage to free.
    pub fn release(&mut self) {}
}

// ---------------------------------------------------------------------------

/// The heap-backed twin of [`CrossBlock`], kept as an alias of it. See
/// [`BoxedSelfBlock`] for what changed in 0.9.0. Use [`CrossBlock`].
#[deprecated(since = "0.9.0", note = "a block declares, it does not store; use CrossBlock")]
pub type BoxedCrossBlock<A, B, const NA: usize, const NB: usize, const P: usize, T = f64> =
    CrossBlock<A, B, NA, NB, P, T>;

/// Declares an entity's own Hessian block, stored at its live size.
///
/// A [`SelfBlock`] stores the full triangle over the entity's `N`
/// parameters and their `N` gradient entries whatever parameters are
/// held, and every residual on the entity writes all of it. A
/// `VarSelfBlock` stores the triangle and the stash over the live
/// parameters only, so a held parameter costs the assembly nothing: a
/// write over every parameter walks the live ones, and a write over a
/// subset maps each to its place. Pick it for an entity whose
/// parameters are commonly held, in whole or in part, and which many
/// residuals write; keep `SelfBlock` where every parameter is usually
/// live, whose writes are at constant offsets.
///
/// Everything else is as for `SelfBlock`: one per entity type with
/// parameters, named by the constraints that write it, the gradient
/// and the diagonal block in one place. `N = A::PARAM_COUNT`; `T` is
/// the float type (f32 or f64, default f64).
///
/// ```rust,ignore
/// #[arael::model]
/// struct Cam {
///     f: Param<f64>,
///     c: Param<vect2d>,      // the principal point, usually held
///     k: Param<f64>,
///     hb: VarSelfBlock<Cam>,
/// }
/// ```
pub struct VarSelfBlock<A, const N: usize, T: crate::utils::Float = f64> {
    /// See [`SelfBlock::slot`].
    slot: u32,
    _marker: std::marker::PhantomData<(A, T)>,
}

impl<A, const N: usize, T: crate::utils::Float> Clone for VarSelfBlock<A, N, T> {
    fn clone(&self) -> Self {
        VarSelfBlock { slot: self.slot, _marker: std::marker::PhantomData }
    }
}

impl<A, const N: usize, T: crate::utils::Float> Default for VarSelfBlock<A, N, T> {
    fn default() -> Self { Self::new() }
}

impl<A, const N: usize, T: crate::utils::Float> VarSelfBlock<A, N, T> {
    /// A new, unwired block.
    pub fn new() -> Self {
        VarSelfBlock { slot: u32::MAX, _marker: std::marker::PhantomData }
    }

    /// Return the number of parameters of model A.
    pub fn n(&self) -> usize { N }

    /// See [`SelfBlock::slot`].
    #[inline]
    pub fn slot(&self) -> u32 { self.slot }

    /// See [`SelfBlock::set_slot`].
    #[inline]
    pub fn set_slot(&mut self, slot: u32) { self.slot = slot; }

    /// No-op: the block owns no storage to free.
    pub fn release(&mut self) {}
}

/// Declares that two entities are coupled in the Hessian, with the block
/// stored at its live size.
///
/// A [`CrossBlock`] stores the full `NA x NB` tile of its two entities
/// whatever parameters are held, and the assembly zeroes, writes and
/// scatters all of it. A `VarCrossBlock` stores the `wa x wb` rectangle
/// of the two entities' live parameters, so a held parameter costs the
/// assembly nothing: a write over every parameter walks the block's
/// live ones, and a write over a subset maps each to its place in the
/// rectangle. Pick it when the entities' parameters are commonly held,
/// in whole or in part; keep `CrossBlock` where every parameter is
/// usually live, whose writes are at constant offsets.
///
/// Everything else is as for `CrossBlock`: the placement on the
/// constraint struct or on a containing parent (`constraint(parent.<field>,
/// ...)`), an aliased pair, and the writes the generated sweep makes.
/// The values live in a
/// [`VarCrossBlockArray`](crate::store::VarCrossBlockArray) of the block
/// store. `NA = A::PARAM_COUNT`, `NB = B::PARAM_COUNT`; `T` is the float
/// type (f32 or f64, default f64).
///
/// ```rust,ignore
/// #[arael::model]
/// #[arael(constraint([hb_point_cam], parent = image, {
///     project(image.cam, point.pos) - obs.px
/// }))]
/// struct Obs {
///     #[arael(ref = root.points)]
///     point: Ref<Point>,
///     px: vect2d,
///     // The camera's intrinsics are mostly held: store the live ones.
///     hb_point_cam: VarCrossBlock<Point, Cam>,
/// }
/// ```
pub struct VarCrossBlock<A, B, const NA: usize, const NB: usize, T: crate::utils::Float = f64> {
    /// See [`SelfBlock::slot`].
    slot: u32,
    _marker: std::marker::PhantomData<(A, B, T)>,
}

impl<A, B, const NA: usize, const NB: usize, T: crate::utils::Float> Clone for VarCrossBlock<A, B, NA, NB, T> {
    fn clone(&self) -> Self {
        VarCrossBlock { slot: self.slot, _marker: std::marker::PhantomData }
    }
}

impl<A, B, const NA: usize, const NB: usize, T: crate::utils::Float> Default for VarCrossBlock<A, B, NA, NB, T> {
    fn default() -> Self { Self::new() }
}

impl<A, B, const NA: usize, const NB: usize, T: crate::utils::Float> VarCrossBlock<A, B, NA, NB, T> {
    /// A new, unwired block.
    pub fn new() -> Self {
        VarCrossBlock { slot: u32::MAX, _marker: std::marker::PhantomData }
    }

    /// Return the number of parameters belonging to model A.
    pub fn na(&self) -> usize { NA }
    /// Return the number of parameters belonging to model B.
    pub fn nb(&self) -> usize { NB }

    /// See [`SelfBlock::slot`].
    #[inline]
    pub fn slot(&self) -> u32 { self.slot }

    /// See [`SelfBlock::set_slot`].
    #[inline]
    pub fn set_slot(&mut self, slot: u32) { self.slot = slot; }

    /// No-op: the block owns no storage to free.
    pub fn release(&mut self) {}
}


/// Hessian entries in coordinate form: row, column and value, one entry at
/// a time.
///
/// [`SelfBlock`] and [`CrossBlock`] name their sides in the type, so the
/// solve hands them packed tiles of a size it knows in advance. Pairs that
/// cannot be named that way -- a constraint over more entities than a
/// pair, or residuals parsed at runtime -- go here instead, at the price
/// of a `Vec` push per entry. **Use a `CrossBlock` wherever the two sides
/// can be named.**
///
/// A `Coo` is not a model field: one belongs to the solve, which keeps one
/// per thread. A constraint reaches it with the `coo` keyword, and an
/// [`ExtendedModel`] hook is handed one, so nothing is declared.
///
/// It holds only the across-entity pairs (pairs whose two params belong to
/// different entity spans). The within-entity `H[A,A]` / `H[B,B]` / ...
/// diagonals and the gradient belong to each entity's `SelfBlock<Self>`,
/// so every `dr/dp_i * dr/dp_j` pair is written in exactly one place.
///
/// Two entry points:
/// - [`add_residual`](Coo::add_residual) for callers with a flat param
///   layout and no per-entity SelfBlocks: writes the gradient into the
///   provided global slice AND pushes the full upper-triangle Hessian
///   (including diagonal). One call, everything done.
/// - [`add_residual_cross`](Coo::add_residual_cross) for macro-emitted
///   N-ary constraints where each participating entity has its own
///   SelfBlock holding its grad+diagonal: stores ONLY across-entity pairs,
///   using the `entity_offsets` span list to skip within-entity pairs.
///
/// Not [`CooMatrix`](crate::simple_lm::CooMatrix), which is a whole matrix
/// in triplet form.
#[derive(Clone)]
pub struct Coo<T: crate::utils::Float = f64> {
    /// Hessian entries: upper-triangle (lo, hi, 2*dr_i*dr_j). Only cross-
    /// entity pairs are stored (within-entity pairs live in each entity's
    /// `SelfBlock`). Callers that manage their own flat param layout
    /// without per-entity blocks can pass each param as its own "entity"
    /// (entity_offsets = [0, 1, 2, ..., N]) to make every pair cross.
    hessian: std::vec::Vec<(u32, u32, T)>,
}

impl<T: crate::utils::Float> Default for Coo<T> {
    fn default() -> Self { Self::new() }
}

impl<T: crate::utils::Float> Coo<T> {
    /// An empty list.
    pub fn new() -> Self {
        Coo { hessian: std::vec::Vec::new() }
    }

    /// Reset to empty (called at start of each optimization step).
    pub fn zero(&mut self) {
        self.hessian.clear();
    }

    /// Entries pushed so far.
    pub fn len(&self) -> usize { self.hessian.len() }

    /// True while nothing has been pushed.
    pub fn is_empty(&self) -> bool { self.hessian.is_empty() }

    /// The entries as pushed: `(lo, hi, value)` per upper-triangle pair.
    pub fn entries(&self) -> &[(u32, u32, T)] { &self.hessian }

    /// No-op: the entries are a heap `Vec` cleared each step, so there is
    /// nothing to release. Present for symmetry with the block markers.
    pub fn release(&mut self) {}

    /// One-shot entry for direct callers with a flat param layout and no
    /// per-entity SelfBlocks. Writes the gradient entries `2*r*dr[i]` into
    /// the provided global `grad` slice, and pushes the full upper-triangle
    /// Hessian `(i, j, 2*dr[i]*dr[j])` for every `i <= j` (including the
    /// diagonal) into `self.hessian`. `u32::MAX` entries in `indices` are
    /// skipped (fixed/non-optimizable params).
    pub fn add_residual(&mut self, r: T, indices: &[u32], dr: &[T], grad: &mut [T]) {
        let two = T::two();
        let n = indices.len();
        for i in 0..n {
            if indices[i] == u32::MAX { continue; }
            let gi = indices[i] as usize;
            grad[gi] += two * r * dr[i];
            for j in i..n {
                if indices[j] == u32::MAX { continue; }
                let (lo, hi) = if indices[i] <= indices[j] {
                    (indices[i], indices[j])
                } else {
                    (indices[j], indices[i])
                };
                self.hessian.push((lo, hi, two * dr[i] * dr[j]));
            }
        }
    }

    /// Robust-weighted variant of [`add_residual`](Self::add_residual): scales
    /// the gradient and Hessian pairs by the loss weight `w`. `w = 1` is
    /// bit-identical.
    pub fn add_residual_with_loss(&mut self, w: T, r: T, indices: &[u32], dr: &[T], grad: &mut [T]) {
        let two_w = T::two() * w;
        let wr = two_w * r;
        let n = indices.len();
        for i in 0..n {
            if indices[i] == u32::MAX { continue; }
            let gi = indices[i] as usize;
            grad[gi] += wr * dr[i];
            for j in i..n {
                if indices[j] == u32::MAX { continue; }
                let (lo, hi) = if indices[i] <= indices[j] {
                    (indices[i], indices[j])
                } else {
                    (indices[j], indices[i])
                };
                self.hessian.push((lo, hi, two_w * dr[i] * dr[j]));
            }
        }
    }

    /// Macro-emission entry for N-ary constraints where each participating
    /// entity has its own `SelfBlock<Self>` holding its grad + within-entity
    /// Hessian diagonal. Stores ONLY across-entity pairs -- within-entity
    /// pairs are skipped (they live in the entity SelfBlock).
    ///
    /// `entity_offsets` is the cumulative span boundary list
    /// (e.g. `[0, 6, 12, 18]` for three 6-param entities). Pairs `(i, j)`
    /// where `i` and `j` fall inside the same entity span are skipped.
    pub fn add_residual_cross(&mut self, indices: &[u32], dr: &[T], entity_offsets: &[u32]) {
        let two = T::two();
        let n = indices.len();
        let span_of = |i: u32| -> u32 {
            let mut k = 0u32;
            for (idx, &off) in entity_offsets.iter().enumerate() {
                if off <= i { k = idx as u32; } else { break; }
            }
            k
        };
        for i in 0..n {
            if indices[i] == u32::MAX { continue; }
            let span_i = span_of(i as u32);
            for j in (i + 1)..n {
                if indices[j] == u32::MAX { continue; }
                let span_j = span_of(j as u32);
                if span_i == span_j { continue; }
                let (lo, hi) = if indices[i] <= indices[j] {
                    (indices[i], indices[j])
                } else {
                    (indices[j], indices[i])
                };
                let v = two * dr[i] * dr[j];
                // lo == hi here can only mean two slots of DIFFERENT spans
                // resolving to the same global parameter (aliased entities;
                // span_i == span_j above already excluded within-entity
                // diagonals). The symmetric pair collapses to one diagonal
                // cell, which needs both contributions.
                let v = if lo == hi { v + v } else { v };
                self.hessian.push((lo, hi, v));
            }
        }
    }

    /// Robust-weighted variant of
    /// [`add_residual_cross`](Self::add_residual_cross): scales the
    /// across-entity Hessian pairs by the loss weight `w`. `w = 1` is
    /// bit-identical.
    pub fn add_residual_cross_with_loss(&mut self, w: T, indices: &[u32], dr: &[T], entity_offsets: &[u32]) {
        let two_w = T::two() * w;
        let n = indices.len();
        let span_of = |i: u32| -> u32 {
            let mut k = 0u32;
            for (idx, &off) in entity_offsets.iter().enumerate() {
                if off <= i { k = idx as u32; } else { break; }
            }
            k
        };
        for i in 0..n {
            if indices[i] == u32::MAX { continue; }
            let span_i = span_of(i as u32);
            for j in (i + 1)..n {
                if indices[j] == u32::MAX { continue; }
                let span_j = span_of(j as u32);
                if span_i == span_j { continue; }
                let (lo, hi) = if indices[i] <= indices[j] {
                    (indices[i], indices[j])
                } else {
                    (indices[j], indices[i])
                };
                let v = two_w * dr[i] * dr[j];
                let v = if lo == hi { v + v } else { v };
                self.hessian.push((lo, hi, v));
            }
        }
    }

    /// Accumulate Hessian pairs into the full dense symmetric hessian.
    /// Generic over the target width; the conversion is an identity when it
    /// matches the block's storage.
    pub fn accumulate_hessian<F: crate::utils::Float>(&self, hessian: &mut [F]) {
        let n_total = (hessian.len() as f64).sqrt() as usize;
        for &(i, j, v) in &self.hessian {
            let (i, j) = (i as usize, j as usize);
            let v = F::from(v).unwrap();
            hessian[i * n_total + j] += v;
            if i != j {
                hessian[j * n_total + i] += v;
            }
        }
    }

    /// Accumulate into upper-band format (LAPACK layout: A[r, c] at
    /// band[(kd + r - c) + c * ldab], matching SelfBlock/CrossBlock and
    /// the band solvers).
    pub fn accumulate_hessian_band<F: crate::utils::Float>(&self, band: &mut [F], kd: usize)
        -> Result<(), crate::simple_lm::SetupError>
    {
        let ldab = kd + 1;
        for &(row, col, v) in &self.hessian {
            let (r, c) = (row as usize, col as usize);
            if c < r || c - r > kd {
                return Err(crate::simple_lm::SetupError::BandOverflow { row: r, col: c, kd });
            }
            band[(kd + r - c) + c * ldab] += F::from(v).unwrap();
        }
        Ok(())
    }

    /// Accumulate into COO sparse format. Upper triangle only.
    /// Emit one coordinate per stored entry (raw, as pushed by the
    /// extended model -- matching accumulate_hessian_sparse exactly).
    /// Requires the block populated (run a compute pass first).
    ///
    /// CONTRACT: a `Coo` must be refilled with the same entries
    /// in the same order every iteration of a solve. Count changes trip
    /// the indexed-fill assert; same-count cell or order changes
    /// produce a silently wrong Hessian. Rebuild the solver (reset the
    /// pattern) when the constraint structure changes.
    pub fn collect_hessian_cells(&self, out: &mut std::vec::Vec<(u32, u32)>) {
        for &(i, j, _) in &self.hessian {
            out.push((i, j));
        }
    }

    /// Push one scatter position per entry, in the emission order of
    /// [`accumulate_hessian_sparse`](Self::accumulate_hessian_sparse).
    ///
    /// The entries carry no static tile shape -- the pattern is only known
    /// after a compute -- so this block keeps the per-scalar map that
    /// [`SelfBlock`] and [`CrossBlock`] no longer need.
    pub fn bind_hessian_positions(
        &self,
        binder: &mut HessianBinder,
        out: &mut crate::store::PositionStream,
    ) {
        for &(i, j, _) in &self.hessian {
            out.push_position(match binder {
                HessianBinder::Tiled(bind) => bind(i, j).0,
                HessianBinder::Scalar(resolve) => resolve(i, j),
            });
        }
    }

    /// Scatter this block into COO triplets.
    pub fn accumulate_hessian_sparse<F: crate::utils::Float>(&self, coo: &mut crate::simple_lm::CooMatrix<F>) {
        for &(i, j, v) in &self.hessian {
            coo.push(i, j, F::from(v).unwrap());
        }
    }

    /// Accumulate directly into CSC vals via position lookup.
    pub fn accumulate_hessian_sparse_direct<F: crate::utils::Float>(&self, csc: &mut crate::simple_lm::CscMatrix<F>) {
        for &(row, col, v) in &self.hessian {
            if let Some(pos) = csc.find_pos(row as usize, col as usize) {
                csc.vals[pos] += F::from(v).unwrap();
            }
        }
    }

    /// Accumulate into CSC vals via precomputed position list.
    ///
    /// The position list is built once per solve from the first
    /// iteration's entry sequence; this block must push the same number
    /// of tuples every iteration (see `ExtendedModel` contract notes).
    pub fn accumulate_hessian_sparse_indexed<F: crate::utils::Float>(&self, vals: &mut [F], positions: &[ValueIndex], cursor: &mut usize) {
        assert!(*cursor + self.hessian.len() <= positions.len(),
            "sparsity pattern changed between iterations: the COO list holds {} \
             entries but only {} slots remain in the cached pattern",
            self.hessian.len(), positions.len() - *cursor);
        for &(_, _, v) in &self.hessian {
            vals[positions[*cursor] as usize] += F::from(v).unwrap();
            *cursor += 1;
        }
    }
}

// ---------------------------------------------------------------------------
// Model impls for the block types
// ---------------------------------------------------------------------------
//
// A block is a node of the model tree like any other field: generated code
// walks it through the same uniform `Model::` recursion. The walk methods
// are generic over the target width and forward to the blocks' inherent
// methods, which convert stored values on accumulation -- an identity when
// the widths match, which is the only case generated roots emit.

// A self or cross block contributes nothing to the `Model` walks: it
// holds no values at all now, only its place in the solve's store, which
// the root walks itself. `release_blocks` stays a no-op so a generated
// `release` can call it uniformly.
impl<A, const N: usize, const M: usize, T: crate::utils::Float> Model for SelfBlock<A, N, M, T> {}
impl<A, B, const NA: usize, const NB: usize, const P: usize, T: crate::utils::Float> Model
    for CrossBlock<A, B, NA, NB, P, T> {}
impl<A, B, const NA: usize, const NB: usize, T: crate::utils::Float> Model
    for VarCrossBlock<A, B, NA, NB, T> {}
impl<A, const N: usize, T: crate::utils::Float> Model for VarSelfBlock<A, N, T> {}

// ---------------------------------------------------------------------------
// Jacobian -- sparse Jacobian matrix for analysis (DOF, SVD, etc.)
// ---------------------------------------------------------------------------

/// Sparse Jacobian matrix.
///
/// Each row corresponds to one residual, with sparse partial derivatives
/// against the parameters involved. The primary consumer is SVD/rank
/// analysis for DOF detection.
///
/// Generated by `calc_jacobian()` when `#[arael(root, jacobian)]` is used.
pub struct Jacobian<T: crate::utils::Float = f64> {
    /// Number of parameters (columns).
    pub num_params: usize,
    /// Jacobian rows, one per residual. Ordered by constraint iteration order.
    pub rows: std::vec::Vec<JacobianRow<T>>,
}

/// One row of the Jacobian: a residual and its partial derivatives.
pub struct JacobianRow<T> {
    /// Constraint index -- matches the `#[arael(constraint_index)]` field
    /// on the source constraint struct. All residuals from the same
    /// constraint object share this value.
    pub constraint: u32,
    /// Human-readable label for this constraint attribute. Defaults to the
    /// constraint struct's type name; for structs with multiple constraint
    /// attributes, suffixed with `:N` where N is the attribute index. Can
    /// be overridden via `#[arael(constraint(hb, name = "custom", ...))]`.
    pub label: &'static str,
    /// Residual value.
    pub residual: T,
    /// Sparse partial derivatives: (global_param_index, dr/dp).
    /// Only active (optimizable) parameters included. Indices are unique:
    /// when a constraint touches the same parameter through several slots
    /// (aliased CrossBlock refs), the contributions are summed into one
    /// entry at construction (see `Jacobian::merge_duplicate_entries`).
    pub entries: std::vec::Vec<(u32, T)>,
}

impl<T: crate::utils::Float> Jacobian<T> {
    /// Number of residuals (rows).
    pub fn num_residuals(&self) -> usize { self.rows.len() }

    /// Sum entries that share a parameter index (a constraint reaching the
    /// same parameter through several slots, e.g. aliased CrossBlock refs:
    /// the total derivative is the sum of the per-slot partials). Called by
    /// the generated `calc_jacobian` so consumers can rely on unique
    /// indices per row.
    pub fn merge_duplicate_entries(&mut self) {
        for row in &mut self.rows {
            // Fast path: indices are already unique unless a constraint
            // reaches the same parameter through several slots (aliased
            // refs) -- a cheap scan keeps the common case free of sorting
            // and allocation. Rows are small (one entry per touched
            // parameter), so the quadratic scan is a handful of integer
            // compares.
            let n = row.entries.len();
            let has_dup = (1..n).any(|i| {
                let ji = row.entries[i].0;
                row.entries[..i].iter().any(|&(j, _)| j == ji)
            });
            if !has_dup { continue; }
            row.entries.sort_unstable_by_key(|&(j, _)| j);
            row.entries.dedup_by(|a, b| {
                if a.0 == b.0 {
                    b.1 = b.1 + a.1;
                    true
                } else {
                    false
                }
            });
        }
    }

    /// Residual vector.
    pub fn residuals(&self) -> std::vec::Vec<T> {
        self.rows.iter().map(|r| r.residual).collect()
    }

    /// Convert to dense row-major m x n matrix.
    pub fn to_dense(&self) -> std::vec::Vec<T> {
        let m = self.rows.len();
        let n = self.num_params;
        let mut data = vec![T::zero(); m * n];
        for (i, row) in self.rows.iter().enumerate() {
            for &(j, v) in &row.entries {
                data[i * n + j as usize] = v;
            }
        }
        data
    }

    /// Build an f64 dense row-major m x n matrix. Casts each entry from
    /// `T` via `num::NumCast`. Used by the SVD methods, which always
    /// operate in f64 regardless of `T` for rank-detection precision.
    fn to_dense_f64(&self) -> std::vec::Vec<f64> {
        let m = self.rows.len();
        let n = self.num_params;
        let mut data = vec![0.0f64; m * n];
        for (i, row) in self.rows.iter().enumerate() {
            for &(j, v) in &row.entries {
                data[i * n + j as usize] = <f64 as num::NumCast>::from(v).unwrap_or(0.0);
            }
        }
        data
    }

    /// Singular values of this Jacobian, sorted descending. Always
    /// computed in f64 regardless of `T`.
    ///
    /// Near-zero singular values count the degrees of freedom of the
    /// underlying constraint system. Backend choice mirrors the solver:
    /// nalgebra for small problems (n < 32), faer for larger.
    pub fn singular_values(&self) -> std::vec::Vec<f64> {
        let m = self.num_residuals();
        let n = self.num_params;
        if m == 0 || n == 0 { return std::vec::Vec::new(); }
        let dense = self.to_dense_f64();
        if n < 32 {
            let j = nalgebra::DMatrix::from_row_slice(m, n, &dense);
            j.singular_values().iter().cloned().collect()
        } else {
            let faer_j = faer::Mat::from_fn(m, n, |i, k| dense[i * n + k]);
            match faer_j.thin_svd() {
                Ok(svd) => {
                    let s = svd.S().column_vector();
                    (0..s.nrows()).map(|i| s[i]).collect()
                }
                Err(_) => std::vec::Vec::new(),
            }
        }
    }

    /// Full thin SVD: the singular values, U, V. Use this when you need the directions of
    /// rank deficiency; right singular vectors (columns of `V`) with
    /// singular values near 0 name the free-parameter directions in a DOF analysis.
    ///
    /// Thin dimensions: U is m x k, V is n x k, the singular values have k entries where
    /// k = min(m, n). Matrices stored row-major. Always in f64.
    pub fn svd(&self) -> SvdResult {
        let m = self.num_residuals();
        let n = self.num_params;
        let dense = self.to_dense_f64();
        svd_dense_f64(m, n, &dense)
    }

    /// L2 norm of each Jacobian column, in parameter-index order.
    /// Useful for column-preconditioning before SVD: scaling each
    /// column by `1 / col_norm` produces a matrix whose singular
    /// values reflect only row-space linear dependence, not the
    /// per-parameter scale differences that leak through from the
    /// residual formulation.
    pub fn column_l2_norms(&self) -> std::vec::Vec<f64> {
        let n = self.num_params;
        let mut sum_sq = vec![0.0f64; n];
        for row in &self.rows {
            for &(j, v) in &row.entries {
                let vf: f64 = <f64 as num::NumCast>::from(v).unwrap_or(0.0);
                sum_sq[j as usize] += vf * vf;
            }
        }
        sum_sq.into_iter().map(|s| s.sqrt()).collect()
    }

    /// Singular values of the column-normalized Jacobian (each column
    /// scaled by `1 / max(col_norm, 1e-15)`). Preserves the null-space
    /// (rank) of the Jacobian but flattens its spectrum: no scale-
    /// dependent conditioning leaks into rank detection.
    pub fn singular_values_column_normalized(&self) -> std::vec::Vec<f64> {
        let m = self.num_residuals();
        let n = self.num_params;
        if m == 0 || n == 0 { return std::vec::Vec::new(); }
        let col_norms = self.column_l2_norms();
        let mut dense = self.to_dense_f64();
        for r in 0..m {
            for c in 0..n {
                dense[r * n + c] /= col_norms[c].max(1e-15);
            }
        }
        if n < 32 {
            let j = nalgebra::DMatrix::from_row_slice(m, n, &dense);
            j.singular_values().iter().cloned().collect()
        } else {
            let faer_j = faer::Mat::from_fn(m, n, |i, k| dense[i * n + k]);
            match faer_j.thin_svd() {
                Ok(svd) => {
                    let s = svd.S().column_vector();
                    (0..s.nrows()).map(|i| s[i]).collect()
                }
                Err(_) => std::vec::Vec::new(),
            }
        }
    }

    /// Full SVD of the column-normalized Jacobian (see
    /// [`Self::singular_values_column_normalized`]). Also returns the
    /// column L2 norms used for normalization so callers can back-
    /// transform right singular vectors from normalized parameter
    /// space to raw: `v_raw[i] = v[i] / col_norms[i]` (then renormalize
    /// to unit length if needed).
    pub fn svd_column_normalized(&self) -> (SvdResult, std::vec::Vec<f64>) {
        let m = self.num_residuals();
        let n = self.num_params;
        if m == 0 || n == 0 {
            return (SvdResult {
                singular_values: std::vec::Vec::new(),
                u: std::vec::Vec::new(),
                v: std::vec::Vec::new(),
                m, n,
            }, std::vec::Vec::new());
        }
        let col_norms = self.column_l2_norms();
        let mut dense = self.to_dense_f64();
        for r in 0..m {
            for c in 0..n {
                dense[r * n + c] /= col_norms[c].max(1e-15);
            }
        }
        (svd_dense_f64(m, n, &dense), col_norms)
    }
}

fn svd_dense_f64(m: usize, n: usize, dense: &[f64]) -> SvdResult {
    if m == 0 || n == 0 {
        return SvdResult {
            singular_values: std::vec::Vec::new(),
            u: std::vec::Vec::new(),
            v: std::vec::Vec::new(),
            m, n,
        };
    }
    let k = m.min(n);
    if n < 32 {
        let j = nalgebra::DMatrix::from_row_slice(m, n, dense);
        let svd = j.svd(true, true);
        let singular_values: std::vec::Vec<f64> = svd.singular_values.iter().cloned().collect();
        // INVARIANT: svd(true, true) above computes both U and V^t.
        let u_mat = svd.u.as_ref().expect("U requested");
        let vt_mat = svd.v_t.as_ref().expect("V^t requested");
        let mut u = vec![0.0f64; m * k];
        let mut v = vec![0.0f64; n * k];
        let kk = singular_values.len().min(k);
        for i in 0..m {
            for j in 0..kk {
                u[i * k + j] = u_mat[(i, j)];
            }
        }
        for i in 0..n {
            for j in 0..kk {
                v[i * k + j] = vt_mat[(j, i)];
            }
        }
        SvdResult { singular_values, u, v, m, n }
    } else {
        let faer_j = faer::Mat::from_fn(m, n, |i, k| dense[i * n + k]);
        match faer_j.thin_svd() {
            Ok(svd) => {
                let s = svd.S().column_vector();
                let singular_values: std::vec::Vec<f64> = (0..s.nrows()).map(|i| s[i]).collect();
                let u_mat = svd.U();
                let v_mat = svd.V();
                let mut u = vec![0.0f64; m * k];
                let mut v = vec![0.0f64; n * k];
                let kk = singular_values.len().min(k);
                for i in 0..m {
                    for j in 0..kk {
                        u[i * k + j] = u_mat[(i, j)];
                    }
                }
                for i in 0..n {
                    for j in 0..kk {
                        v[i * k + j] = v_mat[(i, j)];
                    }
                }
                SvdResult { singular_values, u, v, m, n }
            }
            Err(_) => SvdResult {
                singular_values: std::vec::Vec::new(),
                u: std::vec::Vec::new(),
                v: std::vec::Vec::new(),
                m, n,
            },
        }
    }
}

/// Result of an SVD decomposition of a [`Jacobian`]. Thin SVD: U is m x k,
/// V is n x k, the singular values have k = min(m, n) entries. Matrices are stored row-major.
/// Always in f64 regardless of the source Jacobian's element type.
pub struct SvdResult {
    /// Singular values, descending order.
    pub singular_values: std::vec::Vec<f64>,
    /// Left singular vectors, m x k row-major.
    pub u: std::vec::Vec<f64>,
    /// Right singular vectors, n x k row-major. Column `i` corresponds to
    /// `singular_values[i]`.
    pub v: std::vec::Vec<f64>,
    /// Number of residuals (rows of the original Jacobian).
    pub m: usize,
    /// Number of parameters (columns of the original Jacobian).
    pub n: usize,
}

// ---------------------------------------------------------------------------
// JacobianModel trait -- emitted by `#[arael(root, jacobian)]`
// ---------------------------------------------------------------------------

/// Instrumentation API emitted for root structs declared with
/// `#[arael(root, jacobian)]`.
///
/// Gives access to the sparse Jacobian matrix and a per-label cost table
/// for DOF analysis, constraint diagnostics, and sparsity inspection.
/// The methods mirror what the solver computes during `calc_cost` /
/// `calc_grad_hessian_*`, but retain constraint provenance
/// ([`JacobianRow::constraint`] and [`JacobianRow::label`]).
///
/// Intended for debugging and observability -- call sites on the hot
/// path should prefer the solver's `calc_cost` / `calc_grad_hessian_*`
/// methods, which are faster.
pub trait JacobianModel<T: crate::utils::Float> {
    /// Compute the sparse Jacobian at the given parameter vector. Each
    /// emitted row carries its source constraint ID
    /// ([`JacobianRow::constraint`]) and static label
    /// ([`JacobianRow::label`]). A robust `loss` scales rows and
    /// entries by `sqrt(rho'(s))`, so `J^T J` and `2 J^T r` match the
    /// assembled Gauss-Newton system.
    fn calc_jacobian(&mut self, params: &[T]) -> Jacobian<T>;

    /// Return the per-label cost total: which constraint group is
    /// contributing how much cost at a given parameter point.
    ///
    /// The macro-generated impl computes each block's ROBUSTIFIED cost
    /// (`rho(s)` under a `loss`), so the table sums to the solver's
    /// `calc_cost`. The row-derived default below does NOT apply
    /// losses; it serves hand-written impls without them.
    fn calc_cost_table(&mut self, params: &[T]) -> std::collections::HashMap<&'static str, T> {
        let j = self.calc_jacobian(params);
        let mut out = std::collections::HashMap::new();
        for row in &j.rows {
            let e = out.entry(row.label).or_insert(T::zero());
            *e += row.residual * row.residual;
        }
        out
    }
}

/// Build sparse Jacobian entries from index array and derivatives.
/// Filters out fixed parameters (index == u32::MAX).
pub fn jacobian_entries<T: crate::utils::Float>(indices: &[u32], derivatives: &[T]) -> std::vec::Vec<(u32, T)> {
    indices.iter().zip(derivatives.iter())
        .filter(|&(&idx, _)| idx != u32::MAX)
        .map(|(&idx, &d)| (idx, d))
        .collect()
}

// ---------------------------------------------------------------------------
// ModelSym -- symbolic companion type generation
// ---------------------------------------------------------------------------

/// Maps a concrete model type to its symbolic companion.
///
/// For each model struct `Foo`, the `#[arael::model]` macro generates a
/// `FooSym` struct whose fields are symbolic expressions (`arael_sym::E`),
/// and implements `ModelSym for Foo` with `type Sym = FooSym`. This is used
/// by the constraint code generator to build symbolic residual expressions
/// that can be differentiated at compile time.
pub trait ModelSym {
    type Sym;
    /// The companion with every field a symbol named under `base`.
    fn sym(base: &str) -> Self::Sym;
}

use arael_sym::E;

// Leaf fields carry no symbolic structure: their Sym is a single named symbol.
// A floating-point field reads as a symbolic constant inside a constraint body;
// integer, bool, char and string fields normally appear only in guards
// (evaluated at runtime), so every primitive works as a plain model field
// without `#[arael(skip)]`.
macro_rules! impl_scalar_model_sym {
    ($($t:ty),* $(,)?) => {
        $(
            impl ModelSym for $t {
                type Sym = E;
                fn sym(base: &str) -> E { arael_sym::symbol(base) }
            }
        )*
    };
}

impl_scalar_model_sym!(
    bool, char, String,
    i8, i16, i32, i64, i128, isize,
    u8, u16, u32, u64, u128, usize,
    f32, f64, crate::df32,
);

// One impl per math type family: the sym twin carries names and shapes
// only, so every precision shares it.
macro_rules! impl_math_model_sym {
    ($($m:ident :: $t:ident => $sym:ident),* $(,)?) => {
        $(
            impl<F: crate::utils::Float> ModelSym for crate::$m::$t<F> {
                type Sym = crate::$m::$sym;
                fn sym(base: &str) -> Self::Sym { crate::$m::$sym::new(base) }
            }
        )*
    };
}

impl_math_model_sym!(
    vect::vect3 => vect3sym,
    vect::vect2 => vect2sym,
    matrix::matrix3 => matrix3sym,
    matrix::matrix2 => matrix2sym,
    quatern::quatern => quaternsym,
);

// The N-dimensional types: the sym twin carries the dims as runtime
// values, taken from the const generics here.
impl<F: crate::utils::Float, const N: usize> ModelSym for crate::vect::vect<F, N> {
    type Sym = arael_sym::vectsym;
    fn sym(base: &str) -> Self::Sym { arael_sym::vectsym::new(base, N) }
}
impl<F: crate::utils::Float, const R: usize, const C: usize> ModelSym
    for crate::matrix::matrix<F, R, C>
{
    type Sym = arael_sym::matrixsym;
    fn sym(base: &str) -> Self::Sym { arael_sym::matrixsym::new(base, R, C) }
}

impl<T: ParamType + ModelSym> ModelSym for Param<T> {
    type Sym = T::Sym;
    fn sym(base: &str) -> Self::Sym { T::sym(base) }
}

impl<T: ParamType + ModelSym> ModelSym for RecenteredParam<T> {
    type Sym = T::Sym;
    fn sym(base: &str) -> Self::Sym { T::sym(base) }
}

impl<T: crate::utils::Float> ModelSym for SimpleEulerAngleParam<T>
    where vect3<T>: ModelSym
{
    type Sym = <vect3<T> as ModelSym>::Sym;
    fn sym(base: &str) -> Self::Sym { <vect3<T> as ModelSym>::sym(base) }
}

impl<T: crate::utils::Float> ModelSym for EulerAngleParam<T>
    where vect3<T>: ModelSym
{
    type Sym = <vect3<T> as ModelSym>::Sym;
    fn sym(base: &str) -> Self::Sym { <vect3<T> as ModelSym>::sym(base) }
}

impl<T: crate::utils::Float, H: crate::utils::Wide<T>> ModelSym for MixedEulerAngleParam<T, H>
    where vect3<T>: ModelSym
{
    type Sym = <vect3<T> as ModelSym>::Sym;
    fn sym(base: &str) -> Self::Sym { <vect3<T> as ModelSym>::sym(base) }
}

impl<T: crate::utils::Float> ModelSym for QuaternionParam<T>
    where vect3<T>: ModelSym
{
    type Sym = <vect3<T> as ModelSym>::Sym;
    fn sym(base: &str) -> Self::Sym { <vect3<T> as ModelSym>::sym(base) }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::{densify_band, SelfBlockArray};
    use crate::vect::{vect3f, vect2f};

    #[test]
    fn test_param_f32_serialize_deserialize() {
        let mut a = Param::new(3.0f32);
        let mut b = Param::new(7.0f32);
        let mut c = Param::fixed(99.0f32);

        let mut data: std::vec::Vec<f32> = Vec::new();
        a.serialize_params(&mut data);
        b.serialize_params(&mut data);
        c.serialize_params(&mut data);

        assert_eq!(data, vec![3.0, 7.0]);
        assert_eq!(a.index, 0);
        assert_eq!(b.index, 1);
        assert_eq!(c.index, u32::MAX);

        // modify and deserialize
        data[0] = 10.0;
        data[1] = 20.0;
        a.deserialize_params(&data);
        b.deserialize_params(&data);
        c.deserialize_params(&data);
        assert_eq!(a.value, 10.0);
        assert_eq!(b.value, 20.0);
        assert_eq!(c.value, 99.0); // unchanged -- fixed
    }

    #[test]
    fn test_param_vect3f_serialize() {
        let mut p = Param::new(vect3f::new(1.0, 2.0, 3.0));
        let mut data: std::vec::Vec<f32> = Vec::new();
        p.serialize_params(&mut data);
        assert_eq!(data, vec![1.0, 2.0, 3.0]);
        assert_eq!(p.index, 0);
    }

    #[test]
    fn test_param_update() {
        let mut p = Param::new(5.0f32);
        let mut data: std::vec::Vec<f32> = Vec::new();
        p.serialize_params(&mut data);
        data[0] = 42.0;

        p.update_params(&data);
        assert_eq!(p.work(), 42.0);
        assert_eq!(p.value, 5.0); // value unchanged

        p.update_self();
        assert_eq!(p.work(), 5.0); // work reset to value
    }

    #[test]
    fn test_param_fixed_update() {
        let mut p = Param::fixed(5.0f32);
        let mut data: std::vec::Vec<f32> = Vec::new();
        p.serialize_params(&mut data);
        assert!(data.is_empty()); // fixed param not serialized

        p.update_params(&data);
        assert_eq!(p.work(), 5.0); // gets value since not optimized
    }

    #[test]
    fn test_param_vect2f() {
        let mut p = Param::new(vect2f::new(1.0, 2.0));
        let mut data: std::vec::Vec<f32> = Vec::new();
        p.serialize_params(&mut data);
        assert_eq!(data, vec![1.0, 2.0]);

        data[0] = 10.0;
        data[1] = 20.0;
        p.update_params(&data);
        assert_eq!(p.work().x, 10.0);
        assert_eq!(p.work().y, 20.0);
    }

    #[test]
    fn test_param_f32_serialize64_roundtrip() {
        let mut a = Param::new(3.0f32);
        let mut b = Param::new(7.0f32);
        let mut c = Param::fixed(99.0f32);

        let mut data: std::vec::Vec<f64> = Vec::new();
        a.serialize_params(&mut data);
        b.serialize_params(&mut data);
        c.serialize_params(&mut data);

        assert_eq!(data, vec![3.0f64, 7.0]);
        assert_eq!(a.index, 0);
        assert_eq!(b.index, 1);
        assert_eq!(c.index, u32::MAX);

        // modify and deserialize through the f64 vector
        data[0] = 10.0;
        data[1] = 20.0;
        a.deserialize_params(&data);
        b.deserialize_params(&data);
        c.deserialize_params(&data);
        assert_eq!(a.value, 10.0f32);
        assert_eq!(b.value, 20.0f32);
        assert_eq!(c.value, 99.0f32);
    }

    #[test]
    fn test_param_vect3f_serialize64_roundtrip() {
        let mut p = Param::new(vect3f::new(1.0, 2.0, 3.0));
        let mut data: std::vec::Vec<f64> = Vec::new();
        p.serialize_params(&mut data);
        assert_eq!(data, vec![1.0f64, 2.0, 3.0]);

        data[0] = 10.5;
        data[1] = 20.5;
        data[2] = 30.5;
        p.update_params(&data);
        assert_eq!(p.work().x, 10.5f32);
        assert_eq!(p.work().y, 20.5f32);
        assert_eq!(p.work().z, 30.5f32);
    }

    #[test]
    fn test_param_fixed_update64() {
        let mut p = Param::fixed(5.0f32);
        let mut data: std::vec::Vec<f64> = Vec::new();
        p.serialize_params(&mut data);
        assert!(data.is_empty());

        p.update_params(&data);
        assert_eq!(p.work(), 5.0f32);
    }

    #[test]
    fn test_param_count() {
        assert_eq!(Param::<f32>::PARAM_COUNT, 1);
        assert_eq!(Param::<vect2f>::PARAM_COUNT, 2);
        assert_eq!(Param::<vect3f>::PARAM_COUNT, 3);
    }

    #[test]
    fn test_serialize_size() {
        let a = Param::new(1.0f32);
        let b = Param::fixed(2.0f32);
        let c = Param::new(vect3f::new(1.0, 2.0, 3.0));
        assert_eq!(a.serialize_size(), 1);
        assert_eq!(b.serialize_size(), 0);
        assert_eq!(c.serialize_size(), 3);
    }

    #[test]
    fn test_leaf_param_count_and_serialize_size() {
        // Leaf types have PARAM_COUNT 0 and serialize_size 0
        assert_eq!(f32::PARAM_COUNT, 0);
        assert_eq!(0.0f32.serialize_size(), 0);
        assert_eq!(vect3f::PARAM_COUNT, 0);
        assert_eq!(vect3f::new(1.0, 2.0, 3.0).serialize_size(), 0);
    }

    #[test]
    fn test_collection_serialize_size() {
        let mut v = vec![Param::new(1.0f32), Param::new(2.0f32), Param::fixed(3.0f32)];
        let mut data: std::vec::Vec<f32> = Vec::new();
        v.serialize_params(&mut data);
        // 2 optimized params
        assert_eq!(v.serialize_size(), 2);

        let none: Option<Param<f32>> = None;
        assert_eq!(none.serialize_size(), 0);
        let some = Some(Param::new(1.0f32));
        assert_eq!(some.serialize_size(), 1);
    }

    // -----------------------------------------------------------------
    // Block accumulation format equivalence: every block type must land
    // identical values through its dense and band accumulate paths. The
    // band format is the LAPACK upper-band convention used by the band
    // solvers: A[i, j] lives at band[(kd + i - j) + j * ldab] for
    // max(0, j - kd) <= i <= j, ldab = kd + 1.
    // -----------------------------------------------------------------


    #[test]
    fn tripletblock_band_matches_dense() {
        let n = 4;
        let kd = 2;
        let mut blk: Coo<f64> = Coo::new();
        let mut grad = vec![0.0; n];
        blk.add_residual(0.3, &[0, 1, 2], &[1.0, 0.5, -0.25], &mut grad);
        blk.add_residual(-0.7, &[1, 3], &[2.0, -1.5], &mut grad);

        let mut dense = vec![0.0; n * n];
        blk.accumulate_hessian(&mut dense);
        let mut band = vec![0.0; (kd + 1) * n];
        blk.accumulate_hessian_band(&mut band, kd).unwrap();
        assert_eq!(densify_band(&band, n, kd), dense,
            "COO band accumulation must use the same upper-band \
             layout as SelfBlock/CrossBlock and the band solvers");
    }

    #[test]
    fn coo_band_rejects_an_entry_outside_the_band() {
        let mut blk: Coo<f64> = Coo::new();
        blk.hessian.push((0, 1, 1.0));
        blk.hessian.push((0, 3, 1.0));
        let n = 4;
        let kd = 1;
        let mut band = vec![0.0; (kd + 1) * n];
        let err = blk.accumulate_hessian_band(&mut band, kd).unwrap_err();
        assert_eq!(err, crate::simple_lm::SetupError::BandOverflow { row: 0, col: 3, kd: 1 });
    }

    #[test]
    fn coo_loss_weight_scales_gradient_and_pairs() {
        let n = 4;
        let (idx, dr) = ([0u32, 2, 3], [1.0_f64, -0.5, 0.25]);
        let (r, w) = (0.7_f64, 0.3_f64);
        let mut plain: Coo<f64> = Coo::new();
        let mut g_plain = vec![0.0; n];
        plain.add_residual(r, &idx, &dr, &mut g_plain);
        let mut lossy: Coo<f64> = Coo::new();
        let mut g_lossy = vec![0.0; n];
        lossy.add_residual_with_loss(w, r, &idx, &dr, &mut g_lossy);
        assert_eq!(plain.len(), lossy.len());
        for (a, b) in std::iter::zip(&plain.hessian, &lossy.hessian) {
            assert_eq!((a.0, a.1), (b.0, b.1), "same cells in the same order");
            assert!((w * a.2 - b.2).abs() < 1e-15, "{} vs {}", w * a.2, b.2);
        }
        for (a, b) in std::iter::zip(&g_plain, &g_lossy) {
            assert!((w * a - b).abs() < 1e-15);
        }
    }

    #[test]
    fn tripletblock_aliased_spans_double_the_diagonal() {
        // Two spans resolving to the same global parameters (aliased
        // entities). The cross pair for a shared parameter collapses to
        // one diagonal tuple, which must carry BOTH 2*dr_i*dr_j
        // contributions: the full Hessian for the shared params is
        // 2 * (dr_a + dr_b) outer (dr_a + dr_b); the self blocks own the
        // dr_a*dr_a / dr_b*dr_b parts, this block the rest.
        let n = 2;
        let (da, db) = ([1.0_f64, 0.5], [-0.25_f64, 2.0]);
        let mut blk: Coo<f64> = Coo::new();
        // Slots: [a0, a1, b0, b1] with both spans on params [0, 1].
        blk.add_residual_cross(
            &[0, 1, 0, 1],
            &[da[0], da[1], db[0], db[1]],
            &[0, 2],
        );

        let mut dense = vec![0.0; n * n];
        blk.accumulate_hessian(&mut dense);

        // Expected cross-only contribution, uniform for every cell
        // including the diagonal: 2 * (da_i*db_j + db_i*da_j).
        for i in 0..n {
            for j in 0..n {
                let expected = 2.0 * (da[i] * db[j] + db[i] * da[j]);
                assert!((dense[i * n + j] - expected).abs() < 1e-14,
                    "H[{},{}] = {} expected {}", i, j, dense[i * n + j], expected);
            }
        }

        // All formats must agree on the aliased tuples.
        let kd = n - 1;
        let mut band = vec![0.0; (kd + 1) * n];
        blk.accumulate_hessian_band(&mut band, kd).unwrap();
        assert_eq!(densify_band(&band, n, kd), dense,
            "aliased triplet band differs from dense");
    }

    #[test]
    fn tripletblock_band_matches_self_block_array_band() {
        // The same residual pushed through both block types must produce
        // byte-identical gradient and band arrays.
        let n = 4;
        let kd = 3;
        let r = 0.9;
        let dr = [1.0, -2.0, 0.5];
        let idx = [0u32, 1, 3];

        let mut arr: SelfBlockArray<3, 6, f64> = SelfBlockArray::new();
        arr.push(0, &idx);
        arr.finish();
        arr.add_residual(false, 0, r, &dr);
        let mut g_self = vec![0.0; n];
        arr.scatter_grad(&mut g_self);

        let mut g_triplet = vec![0.0; n];
        let mut tb: Coo<f64> = Coo::new();
        tb.add_residual(r, &idx, &dr, &mut g_triplet);

        assert_eq!(g_self, g_triplet);

        let mut band_self = vec![0.0; (kd + 1) * n];
        arr.accumulate_hessian_band(&mut band_self, kd).unwrap();
        let mut band_triplet = vec![0.0; (kd + 1) * n];
        tb.accumulate_hessian_band(&mut band_triplet, kd).unwrap();
        assert_eq!(band_self, band_triplet);
    }
}
