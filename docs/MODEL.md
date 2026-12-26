# Model Structure

This is the reference for every piece that appears in an `#[arael::model]`
declaration: parameter types, Hessian blocks, collection types, macro
attributes (struct-level, constraint-level, field-level), and the
patterns for placing constraints.

For an end-to-end walk-through see
[examples/single_root_demo.rs](../examples/single_root_demo.rs) (the
smallest complete model) and
[examples/slam_demo.rs](../examples/slam_demo.rs) (a full SLAM setup).

## Parameter types

Every field the solver is allowed to move during the solve must be a
parameter type. A field declared with a plain scalar / vector type is
treated as a constant.

| Type | Size | Use it when |
|---|---|---|
| `Param<f32>` / `Param<f64>` | 1 | scalar parameter |
| `Param<vect2<T>>` | 2 | 2D point / direction |
| `Param<vect3<T>>` | 3 | 3D position, velocity, linear vector |
| `Param<vect<T, N>>` | N | N-dof parameter vector (calibration, biases, coefficients); components read as `v[i]` with literal indices |
| `RecenteredParam<...>` | as `Param` | a `Param` that is solved for by its step from a reference: it keeps f64 digits in an f32 model. See [below](#recenteredparam) |
| `SimpleEulerAngleParam<T>` | 3 | three independent Euler angles (roll, pitch, yaw) stored directly |
| `EulerAngleParam<T>` | 3 | "universal" Euler angles: parameters are a delta composed with a fixed reference rotation, avoiding parameterisation singularities for large-angle motion |
| `MixedEulerAngleParam<T, H = f64>` | 3 | An Euler rotation with its value, reference and composed matrix in the root's wide scalar `H`. A `with_wide` scope reads the wide matrix. Ordinary reads and the Jacobian use `T`. |
| `QuaternionParam<T>` | 3 | a rotation-vector delta composed with a unit-quaternion reference |
| `TransformParam<T>` | 6 | a rigid transform, such as a robot pose: a translation and a rotation moved together; the optimized delta is a twist (`twist3`), so a rotation correction carries the translation with it. Clear `optimize_translation` or `optimize_rotation` to hold either half |
| `ScaledTransformParam<T>` | 7 | a similarity transform (Sim(3)): `TransformParam` plus a uniform scale, acting on a point as `s * (R * x) + t` -- the state of monocular loop closing. Bodies read `scale_factor`; the scale is optimized as its logarithm, so it stays positive and a scale-difference residual is linear. Clear `optimize_scale` to fix the scale (stereo/RGB-D) |
| `UnitVecParam<T>` | 2 | a direction on the unit sphere, such as the normal of a mapped plane landmark: read and write `unit`, which stays unit length because the two parameters rotate a reference direction rather than move its components; clear `optimize` to hold it |

`QuaternionParam`, `TransformParam`, `ScaledTransformParam` and
`UnitVecParam` keep their rotation as a unit quaternion in `T`. An
accepted step moves it. For f32 the product and its normalization use
f64 on the CPU and the GPU's wide scalar (f64 or df32) on a device, and
the result is rounded once.

No rotation moves at a zero step, so a held half of a transform stays
where it is. A solve that follows another starts from the rotations
that one ended at. An Euler-angle parameter and a `UnitVecParam` keep
their internal rotation while `value` or `unit` is what the solve wrote
there; a value set since then replaces it.

Each pose computes its rotation matrix once per update and shares it
across observations. The linearization also computes the rotation
Jacobian. Generated cost sweeps and GPU packing can skip the built-in
derivative caches. `Model::update_params` still performs a full update.
Extended hooks, components and `compute =` expressions keep full
updates of their inputs.

`EulerAngleParam::work()`, `MixedEulerAngleParam::work()` and
`QuaternionParam::work_euler_angles()` extract Euler angles from the
working matrix on demand. The mixed parameter extracts them in `H`
before converting to `T`. See the [rotation-parameterization comparison](../benchmarks/slam/README.md#rotation-parameterization-simple-vs-euler-vs-quaternion).

```rust,ignore
#[arael::model]
struct Pose {
    pos: Param<vect3f>,              // 3 scalar params
    ea: SimpleEulerAngleParam<f32>,  // 3 scalar params (roll, pitch, yaw)
    // info: plain non-Param data (sigmas, measurements) is fine
    info: PoseInfo,
    hb_pose: SelfBlock<Pose, f32>,   // mandatory; see below
}
```

Each parameter stores a current `value` and a per-iteration `work`
copy. The macro rewrites `pose.ea` in a constraint body to
`pose.ea.work()` so the LM trial step is evaluated without mutating
the stored value until the step is accepted.

### Fields in the wide scalar of an f32 model

Any parameter or data field of an f32 root can be of the root's wide
scalar (f64, or `arael::df32` with `wide = arael::df32`). A residual that
reads such a field is computed in the wide scalar, and so are its
derivatives; the Hessian and the solve stay f32. Use it for coordinates far from the
origin: at 1000 an f32 has steps of 6e-5.

```rust,ignore
#[arael::model]
struct Pose { r2w: TransformParam<f64>, hb: SelfBlock<Pose, f32> }
#[arael::model]
struct Point { pos: RecenteredParam<vect3<f64>>, hb: SelfBlock<Point, f32> }

#[arael::model]
#[arael(constraint(hb, {
    let p = pose.r2w.inv() * point.pos;
    [p.x - self.seen.x, p.y - self.seen.y, p.z - self.seen.z]
}))]
struct Observation {
    #[arael(ref = root.poses)] pose: Ref<Pose>,
    #[arael(ref = root.points)] point: Ref<Point>,
    seen: vect3<f32>,
    hb: CrossBlock<Pose, Point, f32>,
}
// #[arael(root, f32)] on the root
```

The type of a field decides the arithmetic, as in ordinary code:

- A residual that reads a wide field is computed in the wide scalar, its
  f32 values widened first, and rounded once at the end. So are all of its
  derivatives, whatever they read. The same goes for a robust loss and its
  derivative.
- When a `branch` or `match` is the whole residual, each arm, condition
  and index uses the precision of its own inputs. A branch inside wide
  arithmetic compares in the wide scalar for both the residual and its
  derivatives.
- A residual that reads no wide field is computed in f32 with its
  derivatives, unless in `with_wide`.

```rust,ignore
// a: an f64 field; b, c: f32 fields; x, y: f32 parameters
[a - x * (b - c),             // f64, and its derivative by x, c - b
 a + branch(b - c, x, -x),   // compare in f64 even after a drops out
 x * y]                       // f32, and its derivatives
```

A field is recognised by the spelling of its type: `f64`, `vect3<f64>`,
`vect3d`. An alias of a scalar (`type Real = f64`) is not.

What a solve leaves of a wide parameter's digits depends on what the
solver's vector, which is f32, holds of it:

| Parameter | In the vector | After a solve |
|---|---|---|
| `RecenteredParam`, `EulerAngleParam`, `MixedEulerAngleParam`, `QuaternionParam`, `TransformParam`, `UnitVecParam`, the translation and rotation of `ScaledTransformParam` | the step | keeps its digits |
| `Param`, `SimpleEulerAngleParam`, `AngleParam`, the scale of `ScaledTransformParam` | the value | rounded to f32 |

A parameter that is held fixed keeps its digits, whatever its type.

### RecenteredParam

`RecenteredParam<T>` is a `Param<T>` whose entries in the solver's vector
are its step from a reference instead of its value. The reference starts
at `value`. Every accepted step re-centers it: the step is added to the
reference and starts again from zero. A constraint body reads the two
summed, and `pos_value` is the start of the solve, as with a `Param`.

```rust,ignore
let mut p = Point { pos: RecenteredParam::new(vect3d::new(4_500_000.25, 0.0, 0.0)), ..Default::default() };
p.pos.optimize = false;          // hold it, as RecenteredParam::fixed does
let start = p.pos.value;
```

`LmResult::x`, an observer, an `ExtendedModel` hook and
`parameter_tolerance` see the step, as they do of a rotation. To return
to a state, set `value`: a kept vector does not hold it.

### Initial values via `_value` suffix

Inside a constraint body, `pose.pos_value` (any `<field>_value`) resolves
to the original stored value of the parameter, i.e. the point the LM
trial-step is measured *against* -- not the trial step itself. Use it
to build drift / regularising residuals:

```rust,ignore
let pos_drift = pose.pos - pose.pos_value;
[pos_drift.x * path.drift_pos_isigma,
 pos_drift.y * path.drift_pos_isigma,
 pos_drift.z * path.drift_pos_isigma]
```

The drift measures how far the solver has pushed `pose.pos` away from
the seed the caller provided.

### Reading derived values -- `update_self()`

`model.update_self()` refreshes working copies and derived fields from
the values on the model. Call it after editing values or after a solve
before reading `work()`, `compute`, `symbolic` or derivative fields.
Reading the returned parameter values alone needs no extra walk.

```rust,ignore
// `yaw` is declared `#[arael(compute = ea.z)]`
model.solve_sparse(&config)?;
model.update_self();
let yaw = model.poses[k].yaw;

model.poses[k].ea.value.z = 0.25;
model.update_self();
```

For a transform, the inputs are `translation`, `rotation` and, on a
scaled transform, `scale`. For a unit direction, the input is `unit`.
The refresh preserves those fields and computes derivatives for the
enabled parameters at a zero step, even before serialization.

```rust,ignore
camera.pose.translation.x = 10.0;
camera.pose.rotation = q;
camera.update_self();
let world = camera.pose.transform(point);
```

Generated components call `Component::start` on an explicit
`update_self()` and at serialization. The hook should seed its internal
parameters from the current inputs and tolerate repeated calls.

`model.update_params(&params)` evaluates a solver vector relative to
the serialized references. A trial can temporarily replace fields such
as `translation` and `unit`. Use `deserialize` to read back the chosen
vector. Serialize again after editing the model by hand.

In the vector, transforms, unit directions, `EulerAngleParam`,
`MixedEulerAngleParam`, `QuaternionParam` and components with a
reference are steps from that reference. `deserialize` and
`update_self()` can move the reference to the current values. Serialize
again before using a vector with nonzero steps a second time, or its
steps are applied twice. A solve returns zero steps, so its `result.x`
stays valid.

```rust,ignore
// `x` holds steps set by hand
model.deserialize(&x);
model.update_self();
x.clear();
model.serialize(&mut x);
let cost = model.calc_cost(&x);
```

## Parameter control

Three ways to keep a parameter out of the solve:

1. **`Param::fixed(v)` at construction** -- immutable; the macro never
   emits indices for it. Typical use: problem-wide constants that are
   shaped like parameters (e.g. a known camera pose).
2. **Mutate `.optimize` at runtime** -- `pose.pos.optimize = false;`
   freezes a live parameter for the next solve call. Flip it back on
   to re-include. Use for staged optimisation (freeze subset, solve,
   unfreeze, solve again).
3. **The `_value` trick described above** -- the parameter still moves
   but the residual is anchored to its initial position via a drift
   constraint.

```rust,ignore
// (1) fixed at construction
let camera = Pose {
    pos: Param::fixed(known_position),     // never optimised
    ea:  Param::fixed(known_orientation),
    /* ... */
};

// (2) runtime freeze for a staged solve
for pose in path.poses.iter_mut() {
    pose.pos.optimize = false;
    pose.ea.optimize = false;
}
// ...solve only the remaining live params...
for pose in path.poses.iter_mut() {
    pose.pos.optimize = true;
    pose.ea.optimize = true;
}
```

See `Path::optimise_center` in
[examples/loc_global_demo.rs](../examples/loc_global_demo.rs) for a
real usage of runtime `.optimize = false` -- it freezes every pose,
solves only for the root-level global rigid transform, bakes the
result into the poses, then un-freezes.

## Hessian block types

The full Gauss-Newton Hessian is a **symmetric** block matrix, with
one block per (entity, entity) pair in the parameter vector. The
block at position `(Ei, Ej)` is the `NEi × NEj` matrix of second
partials; by symmetry `H[Ei, Ej] = H[Ej, Ei]^T`. Each unique block is
kept once and the accumulator fills in the transpose when assembling
into a dense / band / sparse matrix.

You declare which blocks the Hessian has by declaring block fields on
the model. A block field is a marker, not a container: it names a
coupling, and the values for it live in the solve's block store (see
[A block field is a declaration](#a-block-field-is-a-declaration)).

- **A diagonal block (`Ei == Ej`)** is declared by `Ei`'s own
  `SelfBlock<Ei>`. It is symmetric, so only its upper triangle is
  kept, and every constraint touching `Ei`'s parameters adds to it.
- **An off-diagonal block (`Ei != Ej`)** is declared by a
  `CrossBlock<Ei, Ej>`, or, unnamed, through the `coo` keyword.
  One `CrossBlock<A, B>` declares both `H[A, B]` and its transpose
  `H[B, A]`; the accumulator writes both halves from the one
  rectangle.

Gradient contributions `2 * r * dr` reach the solver's gradient vector
directly. Only the Hessian is described block by block.

Pick the block shape that matches the constraint body's parameter
reach:

| Type | Declares | Pick it when |
|---|---|---|
| **`SelfBlock<T>`** | the `(T, T)` diagonal block -- entity T coupled with itself | **mandatory on every params-having struct** |
| **`CrossBlock<A, B>`** | the `(A, B)` off-diagonal block, and its transpose | **default for cross-entity Hessian pairs.** Packed in-place writes, cheap to assemble. One entry per unordered (A, B) entity pair in a constraint; (A, A) / (B, B) diagonals stay on each entity's SelfBlock. When many constraints couple the SAME (A, B) pair, share one block on a containing parent via `constraint(parent.<field>, ...)` (below) |
| **`VarCrossBlock<A, B>`** | the same block, stored at the size of the two entities' live parameters | **entities whose parameters are commonly held**, in whole or in part: a held parameter then costs the assembly nothing (see "Blocks stored at their live size" below) |
| **`VarSelfBlock<T>`** | the `(T, T)` diagonal block, stored at the size of the entity's live parameters | **an entity whose parameters are commonly held** and which many residuals write (same section) |
| **`coo`** (a keyword, not a field) | across-entity pairs a constraint does not name, kept as row, column and value in a list the solve owns | pairs between an entity's params and the root's or a containing parent's (`[hb, coo]`), N-ary constraints without a block per pair (`constraint(coo, ...)`), and the `ExtendedModel` hook, which is handed the list. Slower to assemble than a `CrossBlock`: every entry is a push. When the constraint touches ONLY root params (the entity is pure data), name the root's SelfBlock as the primary block instead, `constraint(root.hb, ...)` -- dense writes, no list |

`SelfBlock<Self>` is required on every Model that has parameters --
failing to declare it is a compile-time error. An entity's diagonal
block is always its own `SelfBlock`; `CrossBlock` and `coo` carry
cross pairs only.

```rust,ignore
// Entity with its mandatory SelfBlock.
#[arael::model]
struct Pose {
    pos: Param<vect3f>,
    ea:  SimpleEulerAngleParam<f32>,
    hb_pose: SelfBlock<Pose, f32>,   // required
}

// Constraint struct linking two entities via a CrossBlock.
#[arael::model]
#[arael(constraint(hb, { /* residuals involving prev and cur */ }))]
struct PosePair {
    #[arael(ref = root.poses)] prev: Ref<Pose>,
    #[arael(ref = root.poses)] cur:  Ref<Pose>,
    hb: CrossBlock<Pose, Pose, f32>, // only the (prev, cur) cross block
}
```

### Blocks stored at their live size

A `CrossBlock<A, B>` stores the full `NA x NB` tile of its two
entities whatever parameters are held, and the assembly zeroes,
writes and scatters all of it. `VarCrossBlock<A, B>` stores the
rectangle of the two entities' live parameters instead, so a held
parameter costs the assembly nothing: a write over every parameter
walks the block's live ones, and a write over a subset maps each to
its place. A `CrossBlock` write is at constant offsets instead, so
pick the variable-width block where parameters are commonly held and
keep `CrossBlock` where every parameter is usually live. The
declaration is otherwise
the same: on the constraint struct or on a containing parent
(`parent.<field>`, below), with `#[arael(cross = (a, b))]`, aliased,
at either precision.

`VarSelfBlock<T>` is the same for an entity's own block: the
triangle and the gradient stash over its live parameters, the plain
write walking them, the subset write mapping. It pays where the
entity's parameters are commonly held and many residuals write the
block, a camera seen from thousands of observations with its
principal point held; an entity whose parameters are usually all
live keeps `SelfBlock`.

```rust,ignore
// The camera's intrinsics are mostly held: store the live ones.
#[arael::model]
struct Cam {
    f: Param<vect2d>,
    c: Param<vect2d>,          // the principal point, usually held
    k: Param<vect2d>,
    hb: VarSelfBlock<Cam>,
}

#[arael::model]
#[arael(constraint([hb_point_cam], parent = image, {
    project(image.cam, point.pos) - obs.px
}))]
struct Obs {
    #[arael(ref = root.points)] point: Ref<Point>,
    px: vect2d,
    hb_point_cam: VarCrossBlock<Point, Cam>,
}
```

### Shared CrossBlock on a containing parent

When many constraint instances couple the SAME two entities, a
per-instance `CrossBlock` declares one block per instance for what is
really one block of the Hessian, and the assembly scatters each of
them. Declare it on a containing parent instead: the `parent.<field>`
block spec makes every instance in the parent's collection add to that
one block.

```rust,ignore
#[arael::model]
struct PathPair {
    matches: std::vec::Vec<PathMatch>,
    hb: CrossBlock<PathInstance, PathInstance, f32>, // shared by all matches
}

#[arael::model]
#[arael(constraint(parent.hb, { /* residual over a and b */ }))]
struct PathMatch {
    #[arael(ref = root.paths)] a: Ref<PathInstance>,
    #[arael(ref = root.paths)] b: Ref<PathInstance>,
    // per-match data
}
```

- Every instance under one parent must reference the same (A, B)
  pair: the constraint's Ref fields must be exactly
  `[Ref<A>, Ref<B>]` in declaration order, and an instance wired to
  a different pair panics at solve setup, naming both index pairs.
- Diagonal writes still land on each entity's SelfBlock; only the
  (A, B) tile is shared. Guards and robust losses apply per
  instance, unchanged.
- A parent with an empty collection leaves its block unwired and
  inert.
- A CrossBlock that no constraint writes is a compile error, on a
  constraint struct as on a plain one.

With NO Ref fields on the constraint struct, the **parent's** ref
fields fill the slots instead -- no per-instance ref storage, the
same-pair contract holds by construction, resolution and wiring
happen once per parent:

```rust,ignore
#[arael::model]
struct PathPair {
    #[arael(ref = root.paths)] a: Ref<PathInstance>,
    #[arael(ref = root.paths)] b: Ref<PathInstance>,
    gain: f32,                           // pair-level shared data
    matches: std::vec::Vec<PathMatch>,
    hb: CrossBlock<PathInstance, PathInstance, f32>,
}

#[arael::model]
#[arael(constraint(parent.hb, {
    // entities read as parent.<ref>; parent data as parent.<field>
    [(parent.b.x - parent.a.x - pathmatch.d) * parent.gain]
}))]
struct PathMatch { d: f32 }
```

- Entities bind ONLY as `parent.<ref>` -- a bare ref name is an
  error naming the available bindings. The parent's plain data
  fields read as `parent.<field>`, in guards too (see "Parent
  values" under Constraint attributes).
- In the shared-cross forms, `parent = <name>` names the parent
  binding: `<name>.a` and `parent.a` are the same read (both stay
  valid). A name colliding with an existing binding or a field of
  the constraint struct is a compile error.
- The parent is a plain container: Param fields on it are a compile
  error (couple parent params through `parent.<selfblock>` or
  `[hb, coo]`).
- Slot mapping is by declaration order of the parent's matching ref
  fields; `#[arael(cross = (a, b))]` on the block field overrides.
  Aliased slots (one entity in both) need the own-refs form; at
  runtime two parent refs may still point at the same entity.

### Own tiles beside parent-owned ones (the mixed form)

A bracketed list may mix the constraint's own CrossBlocks with one or
more `parent.<crossblock>` entries. The bundle-adjustment shape: an
image holds its camera ref and declares the `(pose, cam)` block every
one of its observations adds to; each observation holds its point ref
and declares the two point blocks. The pose is the entity holding the image, two levels up,
reached as `parent.parent` or through the alias `parent.parent =
<name>`:

```rust,ignore
#[arael::model]
struct Pose {
    rot: QuaternionParam<f64>,
    tx: Param<f64>, ty: Param<f64>, tz: Param<f64>,
    images: std::vec::Vec<Image>,
    hb: SelfBlock<Pose>,
}

#[arael::model]
struct Image {
    #[arael(ref = root.cams)] cam: Ref<Cam>,
    obs: std::vec::Vec<Obs>,
    hb_pose_cam: CrossBlock<Pose, Cam>,       // shared by all obs of the image
}

#[arael::model]
#[arael(constraint([hb_point_pose, hb_point_cam, parent.hb_pose_cam],
    parent = image, parent.parent = pose, {
    let p = pose.rot.rotation_matrix() * point.pos;
    [image.cam.f * (p.x + pose.tx) / (p.z + pose.tz) - obs.u, ...]
}))]
struct Obs {
    #[arael(ref = root.points)] point: Ref<Point>,
    u: f64,
    hb_point_pose: CrossBlock<Point, Pose>,   // per observation
    hb_point_cam: CrossBlock<Point, Cam>,
}
```

- The entities are the constraint's own refs, then the parent's
  refs (`parent.<ref>`, `image.<ref>`), then the entity two levels
  up (`parent.parent`, `pose`), params differentiated. Every
  unordered pair is claimed by exactly one block, own or parent-owned.
- A parent-owned tile's sides must be parent refs or the entity two
  levels up: an instance-varying own ref cannot share a tile. A side
  type no ref supplies resolves to the entity two levels up, which
  is how `CrossBlock<Pose, Cam>` on the image pairs the pose above
  with the image's camera.
- The parent stays a plain container (no Params); the constraint's
  collection sits below the root, two levels below it when
  `parent.parent` is used. Diagonal writes land on each entity's
  own SelfBlock; guards and losses stay per instance.
- `parent.parent = <name>` is a second key root over the same
  binding, the way `parent = <name>` names the parent; an alias
  colliding with a field or an existing binding is a compile error.
  Two `parent.` levels only.
- Without `parent.parent`, the same form works with the images held
  by the root and a pose ref on each image.
- Without any parent-owned tile, the same bindings still apply when
  an own tile names an entity no own ref supplies: the parent's ref
  fills it (the parent-ref form). An image with a constant pose,
  held by the root, holding its camera ref and its pose as data;
  each observation holds its point ref and declares the
  `(point, cam)` block:

```rust,ignore
#[arael::model]
struct FixedImage {
    #[arael(ref = root.cams)] cam: Ref<Cam>,
    r: matrix3d,                              // constant world-to-camera
    t: vect3d,
    obs: std::vec::Vec<FixedObs>,
}

#[arael::model]
#[arael(constraint([hb_point_cam], parent = image, {
    let p = image.r * point.pos + image.t;
    [image.cam.f * p.x / p.z + image.cam.cx - obs.u, ...]
}))]
struct FixedObs {
    #[arael(ref = root.points)] point: Ref<Point>,
    u: f64,
    hb_point_cam: CrossBlock<Point, Cam>,
}
```

  The camera resolves once per image, not per observation. A parent
  with params is not this form: there the containing entity is the
  coupled `A` of the frine-style forms.

### A block field is a declaration

A block field declares a block of the Hessian; it does not hold one.
It tells the macro which entities are coupled, at what precision, and
it carries that block's place in the block store, a generated struct
of one array per declared block field that the solve keeps in its
[`Context`](SOLVERS.md#threads). So an entity struct is its parameters
and a `u32`.

That has two consequences worth knowing.

- **A sweep reads only what it needs.** Evaluating cost walks the
  entities' data without dragging Hessian storage through cache with
  it.

- **The storage is the solve's, not the model's.** It is sized when the
  solve begins and released with the solve, so a long-lived model that
  is solved occasionally holds no assembly memory between solves.
  `release_blocks()` on the root still exists and is still safe to
  call; there is simply nothing left for it to free.

`BoxedSelfBlock` and `BoxedCrossBlock` are deprecated aliases of the
same types, kept so existing models compile. New models say `SelfBlock`
and `CrossBlock`.

### Named pairs and the `coo` list

A `CrossBlock` names its two sides in the type, so it gets a packed
tile of a size known in advance and writes in place. The `coo` keyword
names nothing: each entry is kept on its own, as a triplet of row,
column and value, the coordinate form a sparse matrix is built from,
in a list the solve owns. Every entry is a push, so it assembles
slower than a tile.

So name the pairs wherever they can be named, and use `coo` where
they cannot. The macro accepts three shapes:

- **`constraint([hb_ab, hb_ac, hb_bc], { ... })`** -- one
  `CrossBlock<A, B>` field per unordered entity pair on the
  constraint struct. Packed rectangular storage, one write per pair.
- **`constraint(coo, { ... })`** -- every across-entity pair of the
  constraint's refs goes to the list. Each participant keeps its
  diagonal on its own `SelfBlock`.
- **`constraint([hb, coo], { ... })`** -- the entity's own params
  couple to the root's or to its containing parent's: the body reads
  one of the two, and that is the co-entity. The pairs go to the
  list, the diagonals to each side's own `SelfBlock`. `parent =
  <name>` binds the parent under that name.

`coo` stands alone or second behind the struct's own `SelfBlock`; no
other block list holds it. A constraint whose body reads only the
root's params, or only the parent's, names that block as its primary
instead (`root.hb`, `parent.hb`): dense writes, no list.

```rust,ignore
// Multi-CrossBlock: explicit Hessian pair per unordered entity pair.
#[arael::model]
#[arael(constraint([hb_ab, hb_ac, hb_bc], { /* 3-line residual */ }))]
struct SymmetryLL {
    #[arael(ref = root.lines)] a: Ref<Line>,
    #[arael(ref = root.lines)] b: Ref<Line>,
    #[arael(ref = root.lines)] c: Ref<Line>,
    #[arael(cross = (a, b))] hb_ab: CrossBlock<Line, Line>,
    #[arael(cross = (a, c))] hb_ac: CrossBlock<Line, Line>,
    #[arael(cross = (b, c))] hb_bc: CrossBlock<Line, Line>,
}

// The coo list: the residual reads the root's params, so the
// (pose, root) pairs go to the solve's list; no block field for them.
#[arael(constraint([hb_pose, coo], { /* residual touching pose + root */ }))]
struct Pose { /* ... hb_pose: SelfBlock<Pose, f32> ... */ }
```

**Prefer multi-CrossBlock whenever the set of cross-pairs is fixed
and dense.** The push grows a list and gives up locality, where a
CrossBlock writes in place into a pre-sized `NA * NB` rectangle at a
known offset; the rectangle also suits the factorization that follows.

Reach for `coo` in two situations:

1. **The root has its own `Param` fields** and constraints couple
   per-entity params with root params. The (entity, root) pairs need
   a place; `[hb, coo]` gives them one without a block field per
   entity type. A `CrossBlock<Entity, Root>` on the constraint struct
   works too; `loc_global_demo` shows both.
2. **Runtime-parsed residuals via `ExtendedModel`**. The macro cannot
   enumerate pairs it does not see; `extended_compute` is handed the
   list and pushes into it -- see
   [examples/runtime_fit_demo.rs](../examples/runtime_fit_demo.rs).

**Caveat for case 1 -- root-level `Param`s destroy sparsity.** Every
constraint that reads a root param introduces an (entity, root)
cross pair in the Hessian. If *many* constraints read the same root
param -- which is the whole point of "global" root params -- the
root's rows and columns in the Hessian become dense (coupled to
every entity that touches them). Sparse Cholesky's fill-in grows
accordingly and solve times suffer. Use root `Param`s only when the
quantity is genuinely system-wide. Two canonical examples:

- **Frame corrections** -- rigid translation + rotation applied to
  *every* pose (the `loc_global_demo` pattern).
- **Global calibration** -- one-per-sensor quantities referenced by
  every observation from that sensor: camera intrinsics
  (`fx`, `fy`, `cx`, `cy`), lens-distortion coefficients, IMU bias
  and scale factors, magnetometer declination, barometric altitude
  reference. These live on the root naturally because there's one
  of them for the whole problem and every measurement reads them.

Prefer per-entity params whenever the quantity is local. A root
`Param` referenced by 1% of constraints is fine; one referenced by
90% of them will dominate factorisation cost.

## Collection types

Wrap entities in these when you have many of them:

| Type | Use it when |
|---|---|
| `refs::Vec<T>` | dense indexed list, contiguous storage, stable `Ref<T>` handles |
| `refs::Deque<T>` | like Vec but supports `push_front` / `push_back` (rolling pose history) |
| `refs::Arena<T>` | arbitrary insertion and deletion with stable handles |
| `Ref<T>` | a handle into the containing collection; dereferences via the parent struct |

A Model struct is "directly composed" if a child Model appears as a
plain field (e.g. `sub: Sub` -- see `single_root_demo.rs`). It's
"collection-composed" if it's wrapped in one of the containers above.
An `Option<T>` field holds zero or one entity: when `Some` its params
and constraints participate like any other entity, when `None` it
contributes nothing (like an empty collection). This works for
constraint entities too -- an optional per-pose observation
(`gps: Option<GpsObs>` on a pose) or an optional root-level constraint
(`loop_closure: Option<Tie>`) fires only when present. Whether the
Option is Some or None must not change during a solve (it shapes the
sparsity pattern, like a guard); flipping it between solves is fine.
A cross/triplet constraint struct as a PLAIN direct field is rejected
at compile time (hold it in a collection or an Option), as is the same
entity type held in more than one location.

Containers are recognized by their literal type name (`Vec`, `Deque`,
`Arena`, `Option`, `Ref`), so they must be spelled out with the element
type visible. An aliased container (`use refs::Vec as RVec` +
`pts: RVec<P>`) would read as an opaque data field and silently drop
`P`'s containment; the macro rejects any unrecognized generic wrapper
holding a model type, in either definition order. To hold model-typed
data deliberately outside the model (a stash, an undo buffer), mark the
field `#[arael(skip)]`. A non-generic alias (`type Poses =
refs::Vec<Pose>` + `poses: Poses`) hides the element type completely and
cannot be detected -- do not alias container types.

Composition nests to any depth: a root may hold `Vec<Path>` where each
`Path` is a Model with its own collections of entities and constraints.
The macro recurses serialize / accumulate / index-wiring through the
intermediate (often block-less) grouping structs, so entities and
constraints can live at any level below the root. A constraint that deep
resolves `root.<coll>` against the root and `parent.<coll>` against its
immediate containing sub-model (see `slam2d_multi_demo.rs`).

```rust,ignore
#[arael::model]
#[arael(root)]
struct Path {
    // collection-composed: many Pose instances, iterated by the macro
    poses: refs::Deque<Pose>,
    // direct composition: a single Sub entity as a plain field
    globals: Globals,
    hb: SelfBlock<Path, f64>,
}
```

## Struct-level macro attributes

| Attribute | Purpose |
|---|---|
| `#[arael::model]` | declare a Model; generates the `Model` trait impl (`serialize_params` / `deserialize_params` / `update_params` / `advance_params` and the rest) |
| `#[arael(root)]` | mark the top-level Model. Generates the `LmProblem` and `RootProblem` impls (unlocking LmProblem's `solve_with` / `solve_dense` / `solve_sparse`), manages indices, owns the update cycle |
| `#[arael(root, f32)]` | scalar precision for the generated solver surface (default is f64). Produces `*_f32` methods. Every block in the model (`SelfBlock` / `CrossBlock`, whose scalar defaults to f64) must match this precision -- a mismatch is a compile error naming the struct and block field. Storage and `Param` precision are free to differ (an f32-storage model solving f64 casts at the boundary) |
| `#[arael(root, jacobian)]` | additionally emit `calc_jacobian(&params) -> Jacobian<T>` and `calc_cost_table(&params)` for diagnostics |
| `#[arael(root, extended)]` | the root also implements `ExtendedModel` by hand, for residuals the macro cannot express (parsed at runtime, say); the generated sweeps call its `extended_update` / `extended_cost` / `extended_compute`, and `extended_jacobian` under `jacobian`. See [Runtime differentiation](#runtime-differentiation-extendedmodel) |
| `#[arael(root, fast_atan)]` | generated code calls `arael::utils::fast_atan` / `fast_atan2` (max error < 1e-6 rad) instead of libm atan / atan2 -- everywhere in residuals, gradients, Hessians, Jacobians. Derivatives are the exact rational forms either way. Alternatively call `fast_atan` / `fast_atan2` per site in a constraint body |
| `#[arael(root, cost_plain)]` | the cost is summed with plain adds in the root's precision, one partial per loop (the default; see [The cost sum](#the-cost-sum)) |
| `#[arael(root, cost_kahan)]` | every add of the cost sum is compensated (Kahan), so the sum's rounding does not grow with the row count |
| `#[arael(root, cost_f64)]` | the cost sum is accumulated in f64 on an f32 root; ignored on an f64 root; combines with `cost_kahan` |
| `#[arael(root, wide = <type>)]` | the scalar the bodies' `with_wide` scopes compute in, and [`wide_sums`](#wide-sums) with them, a type path implementing `arael::utils::Wide<T>` over the body scalar: `f64` when absent, or `arael::df32`, two f32s with 48 bits of significand for a target without f64. A `MixedEulerAngleParam<T, H>` in the model must have the same `H` |
| `#[arael(root, grad_plain)]` / `grad_kahan` / `grad_f64` | the same three choices for the gradient: how each entity's gradient entries sum the terms of its residuals in the block stores (see [The gradient sum](#the-gradient-sum)) |
| `#[arael(root, wide_sums)]` | the cost, the gradient and the Hessian's long sums add in the wide scalar on an f32 root; ignored on an f64 root (see [Wide sums](#wide-sums)) |
| `#[arael(root, seq)]` | keep the cost and assembly sweeps, and a GPU solve's reading of the model, on one thread whatever `num_threads` says; the linear solve still threads. For a root that is not `Sync` (a `Cell`, `RefCell` or `Rc` field) or one that should stay sequential. Without it, under the `threads` cargo feature, every root's sweeps thread (see [docs/SOLVERS.md, Threads](SOLVERS.md#threads)). |
| `#[arael(root, marginalize(field, ...))]` | mark landmark-style fields (small blocks coupled to poses but never to each other) for the sparse solver to marginalize. Generates `LmProblemInternals::marginalize_hint()` with the fields' parameter ranges, which `SparseFaer` reads off the model itself. Optional: without it the solver finds the marginalizable families in the model's coupling graph anyway. Use it to override that -- the named blocks are used as given, and must be mutually uncoupled |
| `#[arael(fit(coll, \|e\| body))]` / `fit64(...)` | shorthand: sum-of-squares fit of a residual body over one collection (f32; `fit64` is f64). Implements `FitProblem`, whose `fit()` / `fit_with()` run the dense LM round trip |
| `#[arael(skip_self_block)]` | opt out of the mandatory `SelfBlock<Self>`. Reserved for Models whose parameters only appear inside constraints declared elsewhere (rare) |

### The cost sum

The cost is the sum of the squared residuals (of `rho` of each block's
squared norm under a loss) over every constraint of the model. Two
generated sweeps compute it: `calc_cost` alone, and the assembly of the
gradient and Hessian, which gets it as a by-product.

A sum of many terms accumulates rounding: every add rounds to the
running total, and the errors build up along the chain of adds. The
larger the model and the coarser the precision, f32 above all, the
larger the error of the total. The solver decides on that total. It
accepts a step when the cost at the new point is lower than at the
old one, and near the optimum the true difference between the two is
a few rounding units of the total. When the accumulated error is
larger than that, the comparison is noise: a good step is rejected
and a bad one accepted at random, damping climbs for no reason, and
the solve either runs on with nothing to gain or ends in a failure at
the optimum it has already reached.

To keep the accumulated error below what the solver has to resolve,
the generated sum is structured by default and two optional
accumulation modes can be switched on, at some cost per row, where a
model needs more. The three keywords pick the mode, and it applies to
both sweeps alike, since the solver compares costs the two of them
produced.

**`cost_plain`, the default.** Plain adds in the root's precision,
but every loop of a sweep sums into a partial of its own and adds it
once into the loop around it: observations into their image's partial,
images into their pose's, poses into the sweep's, and the sweep into
the total. A row's chain of adds is as long as its innermost loop, not
the model, so the rounding of the total follows the nesting instead of
the row count. For a two-level nest the generated cost sweep reads:

```rust,ignore
let mut __cost = 0.0 as f64;
let mut __cost2 = 0.0 as f64;
for __seg0 in self.images.iter() {
    let mut __cost1 = 0.0 as f64;
    for __frine in __seg0.obs.iter() {
        // ...
        __cost1 += (__r_0 as f64) * (__r_0 as f64);
        __cost1 += (__r_1 as f64) * (__r_1 as f64);
    }
    __cost2 += __cost1;
}
__cost += __cost2;
```

A single chain's rounding grows with the square root of its length;
the partials keep every chain short. The cost is one add per loop
iteration.

**`cost_kahan`.** The cost is summed with Kahan summation: more
precision in the cost at a slight computational cost.

**`cost_f64`.** On an f32 root the accumulator and the partials are
f64; the rows stay f32 and the total is rounded to f32 once at the
end. The accumulation's rounding disappears at no cost, since the
chain is one add per row either way. On an f64 root the keyword does
nothing. It combines with `cost_kahan`.

`cost_plain` is the explicit spelling of the default and cannot be
combined with the other two.

On the GPU's device assembly the cost sums in the root's scalar, or
with `cost_f64` in the device's wide scalar ([docs/SOLVERS.md](SOLVERS.md)).
Its sums are trees, short chains already, so `cost_kahan` sums as the
default there.

What none of them change is the rounding of the residuals themselves:
a residual computed in f32 carries about `f32::EPSILON` times its
intermediate magnitudes, and the sum of those errors over the rows
remains after the accumulation is exact. That is the floor a solver in
that precision works against. For an f32 model `cost_f64` is the setting
to use where f64 is fast, or [`wide_sums`](#wide-sums); for an f64 model
the default is enough, and `cost_kahan` removes what is left of the
accumulation.

### The gradient sum

An entity's gradient entries are sums too: one term `2 r dr` per
residual that touches the entity, added into the entity's stash in its
block store as the sweep runs, and the stashes of the threads added
into the gradient at the end. A camera seen in hundreds of observations
sums hundreds of terms per entry, and the terms cancel near the
optimum, where the gradient is small and its rounding matters most. The
root keywords `grad_plain`, `grad_kahan` and `grad_f64` choose how the
stash sums, with the meanings of their `cost_` twins:

```rust,ignore
#[arael::model]
#[arael(root, f32, cost_f64, grad_f64)]
struct Scene { cameras: refs::Vec<Camera<f32>>, points: refs::Vec<Point<f32>>, obs: Vec<Obs<f32>> }
```

**`grad_plain`, the default.** Plain adds in the root's precision into
a stash that sits next to the entity's Hessian triangle.

**`grad_kahan`.** Every add is compensated; the stash carries a
remainder per entry, in its own array.

**`grad_f64`.** On an f32 root the host forms and sums gradient terms
in f64. The loss scale, residual and partial are converted before
multiplication. The host merges the workers' sums in f64 and rounds
once to f32. The keyword combines with `grad_kahan` and has no effect
on an f64 root.

With `grad_f64` or [`wide_sums`](#wide-sums), a threaded host assembly
uses one shared buffer for the merge. It holds one wide value per active
scalar parameter (8 bytes for f64 or df32). The solve context reuses
the allocation. A single worker writes directly to the gradient.

The keywords cover the block stores (`SelfBlock` and `VarSelfBlock`
entities). A residual whose gradient goes straight into the gradient
vector, as the `coo` storage's does, sums in the root's precision.

On the GPU's device assembly the gradient and the Hessian sum in the
root's scalar, in trees; `grad_kahan` and `grad_f64` apply to the CPU's
block stores only.

### The Hessian sums

An entry of an entity's Hessian block is a sum over all residuals that
touch the entity, thousands of them for a camera. Added one by one in f32
it is off by tens of f32 epsilons, enough to leave a poorly conditioned
Hessian indefinite: its factorization fails until the solver raises the
damping.

An assembly on the host therefore sums the blocks around its innermost
loop on the stack, and adds each sum to the stored block:

- Residuals computed in f32 are summed in f32, at most 64 at a time.
- Residuals that read a [wide field](#fields-in-the-wide-scalar-of-an-f32-model)
  are summed in the root's wide scalar, and so are all residuals under
  [`wide_sums`](#wide-sums).
- An f64 root sums in f64.

This takes no memory in the model. A block is around the innermost loop
when it belongs to the element that holds the collection looped over, to
an entity that element refers to, or to the root:

```rust,ignore
#[arael::model]
struct Image {
    #[arael(ref = root.cams)] cam: Ref<Cam<f32>>,
    #[arael(ref = root.poses)] pose: Ref<Pose<f32>>,
    pose_cam: CrossBlock<Pose<f32>, Cam<f32>, f32>,
    obs: std::vec::Vec<Observation>,   // the innermost loop
}
// On the stack: the blocks of the image's pose and camera, and pose_cam.
// In the store: the block of each observation's point.
```

A flat list of observations that each refer to a camera and a point has
no such block: each residual is added to the stored blocks. In an f32
model hold the observations in the image, or in whatever collects the
most of them. A block of more than 4096 entries (64 by 64) is summed in
the store too.

The gradient of such a block is summed with it under `grad_plain`.
`grad_kahan` and `grad_f64` keep their meaning.

### Wide sums

`wide_sums` makes the assembly and the cost of an f32 root add in the
root's wide scalar: the cost, the gradient, and the blocks of
[the Hessian](#the-hessian-sums) summed on the stack. The wide scalar is
f64, or the type `wide` names:

```rust,ignore
#[arael(root, f32, wide_sums)]                       // sums in f64
#[arael(root, f32, wide_sums, wide = arael::df32)]   // two f32, for a target without f64
```

The host forms the gradient products and merges the workers' sums in
the wide scalar, as with [`grad_f64`](#the-gradient-sum). The residuals
and stored Hessian blocks stay f32. On an f64 root the keyword does
nothing. It combines with `cost_kahan` and `grad_kahan`. It takes
the place of `cost_f64` and `grad_f64`, which widen one sum each to f64,
and cannot be combined with them.

An f32 root that asks for nothing wide, neither here nor by those two
keywords, a wide field or `with_wide`, is assembled in f32 only.

On the GPU's device assembly `wide_sums` widens the cost, as `cost_f64`
does; the gradient and the Hessian sum in f32, in trees.

### Generic models

Any `#[arael::model]` struct except the root (and `fit` structs) may
take exactly one type parameter with an inline `Float` bound. Fields
are spelled generically -- `Param<vect2<T>>`, `quatern<T>`, bare
`Param<T>`, `SelfBlock<Pose<T>, T>`, `CrossBlock<Pose<T>, Lm<T>, T>` --
and one definition then serves f64 and f32 models alike. The root stays
concrete and picks the precision by instantiating the entities
(`poses: refs::Vec<Pose<f32>>`); a root must spell every use of an
entity identically (one instantiation per root). See
`examples/plane_slam_demo.rs` for a generic component and
`tests/generic_entity.rs` for a generic entity/constraint model with
f64 and f32 roots.

### Exporting models to other crates

A crate can share its models. After all `#[arael::model]` definitions
(macro expansion is top-down -- the bottom of lib.rs is the natural
place), emit the crate's import macro:

```rust,ignore
arael::export_models!();
```

Every `pub` model struct and enum defined above the invocation joins the
bundle. An importing crate registers all of them in one line, before
defining its own models over them:

```rust,ignore
use model_crate::{Pose, Frine};
model_crate::arael_import!();
```

After that the imported types work like local ones: component fields,
`Ref<Pose>` on local constraint structs, `CrossBlock<Pose, Local>`,
local roots over imported entities, at either precision. Importing the
same bundle twice (diamond dependencies) is harmless, and a model crate
that imports another and calls `export_models!()` re-exports what it
imported.

Rules:

- Exported structs need `pub` fields -- generated code in the importing
  crate reads them directly. A `pub` struct with a non-pub field still
  compiles but is excluded from the bundle; an importer that reaches for
  it gets an error naming the field. `#[arael(skip)]` fields may stay
  private.
- Roots and `fit(...)` structs are not importable: their generated
  solvers are already ordinary pub API.
- An imported constraint struct keeps its `root.<field>` resolution
  paths: the importing root must name its collections as the model
  crate's constraints expect.
- The bundle records each struct's param count; the importer recomputes
  it from the same tokens and fails the build on mismatch (incompatible
  arael-macros versions between the two crates).

Constraints can also appear on the root itself -- useful for
regularising root-level parameters (see `global_delta_drift` and
`global_rot_drift` on `Path` in `loc_global_demo.rs`).

```rust,ignore
// Root-level constraint pinning global_delta near its initial value.
#[arael::model]
#[arael(root, f32, jacobian)]
#[arael(constraint(hb, name = "global_delta_drift", {
    let d = path.global_delta - path.global_delta_value;
    [d.x * path.drift_pos_isigma,
     d.y * path.drift_pos_isigma,
     d.z * path.drift_pos_isigma]
}))]
struct Path {
    // ...
    global_delta: Param<vect3f>,
    drift_pos_isigma: f32,
    hb: SelfBlock<Path, f32>,
}
```

## Constraint attributes

The constraint body is symbolic Rust that the macro differentiates
against every parameter it reaches. Attach one or more of these to
any Model struct:

### Block-spec forms

```rust,ignore
#[arael(constraint(hb, { body }))]                      // single local block
#[arael(constraint([hb_ab, hb_ac, hb_bc], { body }))]   // bracketed multi-block (N ≥ 2)
#[arael(constraint(pose.hb_pose, { body }))]            // remote SelfBlock (reach into Ref target)
#[arael(constraint([hb_pose, coo], { body }))]          // self-primary + coo pairs with the root or the parent
#[arael(constraint(coo, { body }))]                     // every across-entity pair of the refs to the coo list
#[arael(constraint(root.hb, { body }))]                 // root's own SelfBlock (root params only)
#[arael(constraint(parent.hb, { body }))]               // containing parent's SelfBlock (parent params only)
                                                        // -- or its shared CrossBlock (see Hessian block types)
#[arael(constraint([hb_ab, hb_ac, parent.hb_bc],        // own CrossBlocks + parent-owned shared ones
    parent = image, parent.parent = pose, { body }))]   // (the mixed form, see Hessian block types)
#[arael(constraint([hb_ab], parent = image, { body }))] // own CrossBlock, one side from the parent's ref
                                                        // (the parent-ref form, see Hessian block types)
```

The positional form carries a single block only. Any N ≥ 2 block
list -- `[hb, coo]` included -- must use brackets so multi-block
attributes have one unambiguous syntax. Writing
`constraint(hb_a, hb_b, { body })` is rejected at macro expansion.

Dotted names mean two different things depending on the first
segment:

- **`<ref_field>.<block>`** -- reach the target entity's SelfBlock
  through a `Ref<T>` field on this struct. Used by the SLAM
  PointFrine pattern: the constraint lives on PointFrine but writes
  grad / diagonal into Pose's own `hb_pose`.
- **`coo`** -- (keyword) the solve's COO list. Alone, every
  across-entity pair of the constraint's refs goes there; second
  behind the entity's own `SelfBlock`, the pairs between the entity's
  params and the root's or the containing parent's, whichever the
  body reads.
- **`root.<selfblock>`** as the PRIMARY block -- the constraint writes
  the root's own `SelfBlock<Self>` directly. For the "one shared
  parameter set, many observations" shape: the entity carries only
  data (no `Param`, no blocks), every param in the body is the
  root's, and the writes take the dense SelfBlock path (no COO). An
  entity with its own `Param` fields is rejected -- its (entity, root)
  cross pairs need the `[hb, coo]` form. In bodies `root`
  names the root (`root.a`), as does the lowercased root type name.
  See examples/root_fit_demo.rs.
- **`parent.<selfblock>`** as the PRIMARY block -- the same shape one
  level down: the data-only entity nests in a collection (or Option)
  INSIDE the parameter-bearing entity and writes the parent's own
  `SelfBlock<Self>`. Every param in the body is the parent's, bound as
  the lowercased parent type name (or a `parent = <alias>`); the sweep
  iterates each parent instance's own observations, so every parent
  fits its own data. The parent may live at any depth below the root.
  If the containing parent turns out to be the root, use `root.hb`.
  See examples/robust_curve_fitting.rs -- observations nest directly
  under the `Curve` they fit, no container struct, no Ref.

```rust,ignore
// Remote SelfBlock: PointFrine lives on PointLandmark but writes
// pose's diagonal via pose.hb_pose; the (pose, path) cross-pair goes
// into a local CrossBlock<Pose, Path>.
#[arael::model]
#[arael(constraint([pose.hb_pose, hb_root], parent = lm, {
    /* residual involving lm, pose, feature, path */
}))]
struct PointFrine {
    #[arael(ref = root.poses)]         pose:    Ref<Pose>,
    #[arael(ref = pose.info.features)] feature: Ref<PointFeature>,
    hb_root: CrossBlock<Pose, Path, f32>,
}

// Self-primary + coo: tilt on Pose reads path.global_rot, so the
// (pose, path) pairs go to the solve's COO list.
#[arael(constraint([hb_pose, coo], {
    let mr_global = path.global_rot.rotation_matrix();
    let mr2w_eff  = mr_global * pose.ea.rotation_matrix();
    let ea_eff    = mr2w_eff.get_euler_angles();
    [(ea_eff.x - pose.info.tilt_roll)  * path.tilt_isigma,
     (ea_eff.y - pose.info.tilt_pitch) * path.tilt_isigma]
}))]
struct Pose { /* ... hb_pose: SelfBlock<Pose, f32> ... */ }
```

### Modifiers

| Modifier | Purpose |
|---|---|
| `parent = <name>` | bind the parent iteration variable to `<name>` inside the body (default is `a_type.to_lowercase()`) |
| `name = "label"` | label the residual group. Shows up in `calc_cost_table` and `JacobianRow::label`. Useful for cost-breakdown diagnostics |
| `guard = <bool expr>` | when false the whole constraint contributes nothing, on every path. Use for optional observations (has GPS this frame?). Reads `self.`, `parent.` and `root.` fields. Must not change during a solve -- see [Guards and optional data](#guards-and-optional-data----the-contract) |
| `<var>: <Type>` | declare an extra binding so the body can refer to `<var>` as typed `<Type>`. Resolved via `Ref` / collection lookup |

```rust,ignore
// `parent = lm` so the body can refer to the enclosing PointLandmark
// as `lm`; `name = "feature_obs"` labels the residual group; `guard`
// skips the whole constraint when the flag is false.
#[arael(constraint([pose.hb_pose, hb_root],
    parent = lm,
    name = "feature_obs",
    guard = feature.enabled,
    {
        /* residual using lm.pos, pose.*, feature.*, path.* */
    }
))]
struct PointFrine { /* ... */ }
```

### Guards and optional data -- the contract

Two rules govern `guard =` and `Option` reads. Both exist because the
solver discovers the sparsity pattern once, at the first assembly, and
every later iteration writes into that pattern.

**1. Guard values must not change during a solve.** A guard switches a
constraint's cells in or out of the pattern, so a guard that flips
mid-solve either writes outside the discovered pattern or leaves a
zero-curvature parameter (the solve fails DegenerateDiagonal). Set
guards before solving; flipping them BETWEEN solves is fine (call
`invalidate()` on a warm `LmSession`). A cross block is in the pattern
only while a constraint with a true guard writes it, so a warm session
panics on a flip that switches one in or out; other flips it does not
notice, and `invalidate()` is the rule for all of them. For a residual
that must switch
itself off numerically DURING a solve -- an observation that becomes
undefined at the current iterate -- use `branch()` in the body instead:
it changes the value, not the pattern.

A body switched off by one `branch` costs nothing while it is off. When
every row is a `branch` on the same condition with zero on the other
side (`k * branch(q, r, 0.0)`, `max(r, 0.0)` and the like), every
derivative is too, and the generated assembly evaluates the condition
and skips the rows, the loss and the block writes when it is off. Rows
under two different conditions, or a branch whose other side is not
zero, are assembled as written.

**2. A body that reads through an `Option` sub-struct must be guarded
on it.** A residual is a number, so a `None` has no value to
propagate: the generated read is an unwrap, and the guard is what
keeps it from evaluating.

```rust,ignore
#[arael::model]
struct Extra { off: f64 }

#[arael::model]
#[arael(constraint(hb, guard = self.has_extra, {
    [(p.x - p.extra.off) * 2.0]     // read through the Option: guarded
}))]
struct P {
    x: Param<f64>,
    extra: Option<Extra>,
    has_extra: bool,                 // = extra.is_some(), set when building
    hb: SelfBlock<P>,
}
```

A guarded constraint is fully protected: when the guard is false the
body is not evaluated on ANY path (cost, gradient/Hessian, jacobian),
so the `None` is never touched. An unguarded read panics at solve time
on the first `None`, naming the field as the body spells it
(``optional `p.extra` is None -- guard the constraint reading it``).
Note the guard field is plain data the model carries -- rule 1 applies
to it like any guard.

This contract is about reading Option DATA inside a body. Holding a
whole ENTITY in an Option (`gps: Option<GpsObs>` -- see
[Collection types](#collection-types)) needs no guard: the macro wraps
that entity's sweeps itself, and a `None` contributes nothing.

### Parent values (`parent.<field>`)

A constraint held inside a sub-model reads the containing parent's
plain data fields -- scalars, vectors, nested data structs -- in its
body and guard as `parent.<field>`, instead of copying the values
into every instance:

```rust,ignore
#[arael::model]
#[arael(constraint(hb, guard = parent.enabled, {
    [(cur.x - prev.x - posepair.delta) * parent.isigma]
}))]
struct PosePair { /* ... */ }

#[arael::model]
struct Path {
    isigma: f64,          // shared by all pose pairs
    enabled: bool,
    poses: refs::Deque<Pose>,
    pose_pairs: std::vec::Vec<PosePair>,
}
```

- Where the containing parent is a coupled entity of the form
  (frine-style `parent = <name>`, `parent.<selfblock>`,
  `[hb, coo]`), `parent` aliases that entity binding:
  full access, Params differentiated.
- Otherwise the binding is data-only: reading a parent Param in a
  BODY is a compile error naming the coupling forms (its derivative
  pairs would be dropped). Guards read values only, so they may read
  anything.
- One `parent.` level, except in the mixed parent-cross form, where
  `parent.parent` (or its alias from `parent.parent = <name>`) is the
  entity two levels up, params differentiated, in the body and the
  guard. No containing parent below the root (constraint held
  directly by the root -- use `root.<field>`), or a type held under
  several containment paths ("the parent" is ambiguous): any
  `parent.` read is a targeted compile error.

### Constraint placement

Where the attribute is attached decides what iterates over what:

| Attribute lives on | What iterates | Typical use |
|---|---|---|
| An entity struct (`Pose`) | root iterates `root.<collection of that entity>` | per-entity constraint: drift, tilt |
| A dedicated constraint struct (`PointFrine`) with `Ref<T>` fields | root iterates the collection of constraint structs (often nested: `landmark.frines.iter()`) | observation linking two or more entities |
| The root struct | fires once per solve | regularise root-level params, fix global DOF |

`Pose` can carry both kinds: one `#[arael(constraint(...))]` attribute
per residual group, mixed freely.

## Field-level macro attributes

| Attribute | Applies to | Purpose |
|---|---|---|
| `#[arael(ref = <path>)]` | `Ref<T>` field | where to resolve the Ref: `root.<collection>` (a collection on the root), `parent.<collection>` (a collection on the immediate containing sub-model -- for a constraint nested below the root), `<other_ref>.<sub_collection>` (chain into a nested collection), or `parent.<ref>.<collection>` (through a parent ref of the parent-refs shared-cross form; data refs only) |
| `#[arael(cross = (<refA>, <refB>))]` | `CrossBlock<T, T>` field | disambiguate *which* ref pair this CrossBlock serves when two local Refs share the same T |
| `#[arael(compute = <expr>)]` | any data field | derived field: excluded from serialization, reassigned as `self.<field> = <expr>` on every `update()` (param names in the expression read their current working values). Example: `#[arael(compute = ea.rotation_matrix())]` caching a rotation matrix (see examples/model_demo.rs) |
| `#[arael(symbolic = <expr>)]` | any data field | a computed field with derivatives: a constraint-body read of it expands to the expression, so the solver differentiates through it. Filled by the generated symbolic precompute |
| `#[arael(deriv = <field>, by = <param>)]` | an array field | the declared Jacobian cache `d(field)/d(param)`: one entry per component of `param`, each shaped like `field`. Filled by the generated symbolic precompute; constraint Jacobians read it instead of re-deriving the expression per observation |
| `#[arael(constraint_index)]` | `u32` field | receives a unique row id per constraint instance, useful for building per-constraint diagnostics / logs |
| `#[arael(skip)]` | any field | exclude from the model entirely: not serialized, not updated, and a skipped entity collection gets no constraint sweeps. Use sparingly -- the macro already handles non-Param fields correctly |

```rust,ignore
#[arael::model]
struct PointFeature {
    pixel: vect2f,
    // Camera is a Ref<Camera>; we don't want the macro to walk it as
    // a nested Model, so skip it.
    #[arael(skip)] camera: Ref<Camera>,
    // ... measurement data ...
}

#[arael::model]
#[arael(constraint(hb, { /* ... */ }))]
struct PosePair {
    #[arael(ref = root.poses)] prev: Ref<Pose>,
    #[arael(ref = root.poses)] cur:  Ref<Pose>,
    // constraint_index: the macro writes the per-constraint row id
    // here so you can correlate log entries to this specific pair.
    #[arael(constraint_index)] ci: u32,
    hb: CrossBlock<Pose, Pose, f32>,
}
```

### Data refs

A `Ref<T>` whose target type has no `Param` fields is a **data ref**: a
pure read. It fills no block slot and joins no entity accounting; the
body and guard read the target's fields under the ref field's name.
Store a shared record once and reference it instead of copying it into
every constraint:

```rust,ignore
#[arael::model]
struct Landmark { mu: vect2f, w: f32 }     // no Params: data

#[arael::model]
#[arael(constraint(hb, {
    [(b.x - a.x - lm.mu.x) * lm.w]
}))]
struct Match {
    #[arael(ref = root.poses)] a: Ref<Pose>,
    #[arael(ref = root.poses)] b: Ref<Pose>,
    #[arael(ref = root.landmarks)] lm: Ref<Landmark>,  // data ref
    hb: CrossBlock<Pose, Pose>,
}
```

All resolve-path forms apply; `parent.<ref>.<collection>` additionally
lets a constraint in the parent-refs shared-cross form reach a
collection owned by one of the parent's referenced entities. A data
ref read by a self-block constraint must resolve through
`root.<collection>`, with the entity in a collection.

### N-dimensional values in bodies

`vect<T, N>` / `matrix<T, R, C>` fields (aliases `vectf`/`vectd`,
`matrixf`/`matrixd`) work in bodies with literal component indices and
dimension-checked ops:

```rust,ignore
#[arael(constraint(hb, {
    let p = link.h * (b.v - a.v);            // matrix<2, 5> * vect<5>
    let q = matrix2sym::rotation(link.phi) * p;  // dim-2 result IS a Vec2
    [(q.x - link.z0) * link.iw, (q.y - link.z1) * link.iw]
}))]
```

- Indices must be literals (`v[0]`, `m[1][2]`); a runtime index cannot
  be differentiated at compile time and is rejected.
- Dimension mismatches are compile errors naming both dims.
- A result of dim 2/3 (or 2x2/3x3) IS the fixed type: `.x`/`.y`
  access and the fixed-type ops apply directly.
- Vectors may be `Param`s; matrices are data-only.

## Constraint-body language

The body inside `#[arael(constraint(..., { body }))]` is interpreted
by the macro (it is never compiled as ordinary Rust), symbolically
differentiated, CSE-optimized, and emitted as flat floating-point
code. The dialect:

- **Statements**: `let` bindings followed by ONE final array
  expression `[r0, r1, ...]` -- each element a residual. Macro calls
  (`assert!`, `println!`), item declarations, and non-final expression
  statements are compile errors.
- **Variables**: the constraint's own entity -- reachable by the
  struct's lowercase name (e.g. `pose2` inside `Pose2`'s constraint) or
  by `self`, the same way a guard names it -- plus its `Ref` field
  names (`a`, `b`, ...), the `parent =` name if given, and the root --
  reachable by the root type's lowercase name or by the `root` keyword
  (`root.a` and `path.a` are the same param; a `Ref` field literally
  named `root` keeps its own meaning). `let` bindings shadow
  everything, constants included (Rust semantics).
- **Constants**: `pi`, `e`, `epsilon` resolve as named constants when
  not shadowed by a `let`.
- **`<field>_value`**: the last-committed value of a param field as a
  zero-derivative constant (see "Initial values via `_value`" above).
- **Scalar functions**: the arael-sym registry -- `sin cos tan asin
  acos atan sinh cosh tanh exp ln log2 log10 sqrt abs heaviside
  identity safe_sqrt safe_asin safe_acos atan2 pow safe_atan2 rad_diff
  rad_sum clamp branch min max sign select multibranch piecewise
  with_wide` and the robust kernels `loss_huber loss_soft_l1 loss_cauchy
  loss_geman_mcclure loss_tukey loss_select` -- plus any
  `#[arael::function]` you define (next section). Derivative
  conventions for the `safe_*`/`heaviside`/`clamp`/`branch` family are
  documented in [SYM.md](SYM.md). `branch(q, a, b)` compiles to `if q
  >= 0.0 { a } else { b }`, so only the taken side runs and its
  derivative is the one selected; `piecewise` and `multibranch` are
  its N-way forms.
- **Precision scope**: `with_wide(x)` computes `x` in f64 whatever the
  root's scalar and narrows the value back; the derivatives of `x` stay
  in the root's scalar, unless `x` reads a [wide
  field](#fields-in-the-wide-scalar-of-an-f32-model). Branches in the
  scope select the derivative using the same wide comparison. On an f64 root,
  whose scalar is the wide scalar, the macro drops the scope: the body
  generates the code it would without it, so one body serves an f32 and
  an f64 root at no cost to the f64 one.
  Use it in an f32 model around a residual whose intermediates are far
  larger than the residual itself, such as a projection at a focal
  length of 1000 whose predicted pixel rounds at 6e-5 px in f32:

  ```rust,ignore
  let pc = cam.ea.rotation_matrix() * pt.pos + cam.t;
  let px = -pc.x / pc.z;
  [with_wide(cam.intr.x * px - obs.xy.x)]
  ```

  The scope computes in the root's wide scalar, `wide = <type>` on the
  root attribute: f64 when absent, or `df32` (two f32s, 48 bits of
  significand, f32 arithmetic only) for a target without f64. Inside the scope a
  `MixedEulerAngleParam`'s rotation is read from the wide rotation the
  parameter keeps beside its rounded `rotation_matrix` (above,
  "Parameter types"); in f32 arithmetic the body reads the rounded one.
  Every other precomputed value, the plain rotation params' matrices,
  `symbolic =` fields and transforms, enters the scope at its own
  precision: that of its field
  ([Fields in the wide scalar](#fields-in-the-wide-scalar-of-an-f32-model)).
  The cost on an f32 root is one wide evaluation of the wrapped
  expressions per residual. Code generation: [SYM.md](SYM.md),
  "Precision: `with_wide`".
- **`match`**: `match k { 0 => a, 1 => b, _ => d }` on a scalar picks
  an arm by an integer at runtime. It compiles to a `match` that
  evaluates only the taken arm, and differentiates to that arm's
  derivative. Patterns are the integer literals `0, 1, ...` in that
  order, optionally ending with `_` as the default; without `_` any
  other value panics. An arm is an expression or a block with `let`s,
  and yields a scalar, a vector, a matrix, a quaternion, or a tuple or
  array of those, every arm the same kind; one `match` then switches
  several values at once:

  ```rust,ignore
  let (d, fy) = match cam.model {
      0 => (n, cam.fy),
      1 => (radial(n, cam.k1, cam.k2), cam.fx),
      _ => (opencv(n, cam.k1, cam.k2, cam.p1, cam.p2), cam.fy),
  };
  ```

  The scrutinee is normally an
  integer data field (`u32`, `i32`, `bool`); a float works when it
  holds an integer value and panics otherwise. An integer or bool
  field is read only this way: a body computes in the root's float
  type, so any other read of one is a compile error naming the field. Works in residual
  bodies, in `#[arael::function]` bodies, and in the `loss =` clause,
  where it picks a robust kernel per solve from one residual body:
  `loss = |s| match obs.kind { 0 => s, 1 => loss_huber(s, obs.k2), _
  => loss_cauchy(s, obs.k2) }`. `loss_select(obs.kind, s, obs.k2)` is
  the shorthand over all six built-in kernels. A dispatching
  constraint always takes the with-loss path, even when kind 0 selects
  plain least squares; a model that only ever wants one kernel should
  still write it directly. When the arms of a `match` in a residual
  body touch different parameters, the block writes are emitted once
  per arm over the parameters that arm touches, so an entity can carry
  the parameters of every variant (a camera with the parameters of
  every model, one `match` on the model) and a variant pays only for
  its own.
- **Vectors / matrices / quaternions**: fields of runtime type
  `vect2*/vect3*/matrix2*/matrix3*/quatern*` dispatch through their
  symbolic companions -- arithmetic, `transpose`, `det`, indexing
  (`m[0]` row, `m[0].x` element), `rotation_matrix()`,
  `get_euler_angles()`, cross products (`%` or `.cross()`),
  `norm/square/unit`, and the static constructors
  (`matrix2sym::rotation(a)`, `matrix3sym::from_rows/from_cols/
  from_elements/rotation_from_euler_angles/rotation_from_axis_angle`,
  `vect2sym/vect3sym::from_components`, `quaternsym::identity/
  from_euler_angles/from_axis_angle`). Constructors are matched by
  path suffix, so any spelling ending in `matrix3sym::rotation_from_
  axis_angle` works. Full surface: [SYM.md](SYM.md), "Geometric
  Primitives".
- **Transforms**: a `TransformParam` or `ScaledTransformParam` field
  named as a whole is a value with the transform's algebra. With the
  frame convention `tr2w` (robot to world), `pose.tr2w * pos_r` is
  `pos_w`:

  | spelling | meaning |
  |---|---|
  | `tr2w * x`, `tr2w.transform(x)` | `R x + t`; `s (R x) + t` for a similarity |
  | `tr2w.inv() * y`, `tr2w.inverse_transform(y)` | `R^T (y - t)`; `/ s` for a similarity |
  | `tr2w.rotate(v)`, `tr2w.inverse_rotate(v)` | `R v`, `R^T v`, never scaled |
  | `a.r2w.inv() * b.r2w` | composition: b's frame expressed in a's |
  | `.rotation_matrix`, `.translation`, `.scale_factor` | the parts of any transform value |

  `*` is left-associative, so `a * b * x` is `(a * b) * x`. The
  generated code is the same as the hand-written composition (the
  transform reads the same cached parts and Jacobian caches), and
  `inv()` is lazy, so `tr2w.inv() * y` emits `R^T (y - t)` as written
  by hand. A transform cannot be a residual, a `symbolic =` field, a
  function argument, negated, or multiplied from the right.
  The same names exist at runtime on the params, reading the cached
  parts a body reads: `pose.r2w.transform(x)`, `&pose.r2w * x`,
  `pose.r2w.inv() * &other.r2w`. `inv()` and compositions return the
  plain values `arael::transform::transform3` (rigid) and
  `scaled_transform3` (with a scale); a rigid result stays rigid, so
  it never pays for a scale it does not have.
- **Option fields**: reading through an `Option` struct field is an
  unwrap -- the constraint must be guarded so the body never evaluates
  when the field is `None`, or the first `None` panics at solve time.
  Contract and worked example:
  [Guards and optional data](#guards-and-optional-data----the-contract).
- **Ordering rule**: every entity struct must be defined BEFORE the
  root struct, in top-down file order -- the root's expansion consumes
  the stashed constraints. Violations are a macro error ("define it
  BEFORE the root"), enforced for every containment form at any depth:
  a type registering after a root that can reach it (through
  collections, Option fields, or nested holders) fails its own
  expansion naming that root. The same applies across modules within a
  crate (expansion order follows item order); use `export_models!` /
  `arael_import!` to share models across crates.
- **One name per crate**: the macro sees bare struct names, not module
  paths, so two `#[arael::model]` structs (or two `#[arael::function]`
  fns) with the same name anywhere in one crate are an error naming the
  first definition. Rename one of them.
- **Errors**: body and attribute diagnostics are prefixed with the
  constraint's `file:line` (spans do not survive the macro's stash
  round trip, so the error arrow points at the root struct -- read the
  prefix). A type error inside generated code is read from the code
  itself: `ARAEL_DUMP_ROOT=<RootName> cargo build` prints the root's
  generated methods to stderr.

## User-defined functions (`#[arael::function]`)

Constraint bodies have a fixed set of built-in ops (arithmetic,
`sin` / `cos` / `exp` / `sqrt` / `clamp` / `safe_asin` / ..., vector
helpers). When your residual needs a custom function -- a factored-
out symbolic helper, or an opaque numerical routine with a known
closed-form derivative -- declare it with `#[arael::function]` and
use it in constraint bodies the same way you'd use `sin`.

Three forms, distinguished by the attributed fn's signature.

### Form A: purely symbolic

`fn name(x: E, ...) -> E { expr }` -- the body is an arael-sym
expression. The macro captures the body as an arael-sym source
string, re-parses it at constraint-expansion time, and inlines the
resulting `E` tree into the surrounding residual. Derivatives come
from arael-sym's own auto-diff.

```rust,ignore
use arael::sym::E;

#[arael::function]
fn sigmoid(x: E) -> E {
    1.0 / (1.0 + exp(-x))
}

#[arael::function]
fn square(x: E) -> E { x * x }

#[arael::model]
#[arael(root, jacobian)]
#[arael(constraint(hb, name = "fit", {
    [(sigmoid(m.x) - m.target) * m.isigma,
     (square(m.y) - 9.0) * m.isigma]
}))]
struct M {
    x: Param<f64>,
    y: Param<f64>,
    target: f64,
    isigma: f64,
    hb: SelfBlock<M>,
}
```

The body is stringified and handed to
`arael_sym::parse_with_functions`, so identifiers resolve against
arael-sym's parser rather than Rust's name resolution. `E` is
`arael::sym::E`; the crate needs no dependency on arael-sym itself.
A `match` in the body is rewritten to `select` / `select_or` before
the parse, under the constraint-body rules: literal patterns `0, 1,
...` in order, an optional trailing `_`, no guards, one expression
per arm.

Optional `derivs = [expr, ...]` overrides auto-diff with an
explicit partial per parameter. Expressions are raw tokens, not
strings or closures.

### Form B: opaque numerical eval

`#[arael::function(sym_name[, derivs = [...]])]` on a
`fn name_eval(...)` over `f32` or `f64`. The eval fn is opaque
numerical code the macro never inspects. The positional `sym_name`
names the symbolic sibling the macro emits for use inside
constraints. The signature says where the derivative comes from:

| shape | signature | derivative |
|---|---|---|
| without one | `fn f_eval([root: &R,] x: f64, ...) -> f64`, no `derivs` | none |
| symbolic | the same, with `derivs = [...]` | the expressions |
| numeric | `fn f_eval([root: &R,] x: f64, ..., derivs: bool) -> (f64, [f64; N])`, no `derivs` | from the call |

**The root.** The eval fn may take the model root as its first
parameter, a shared reference to the root type, or to a generic
parameter with the fn's own bound. Every call passes it explicitly,
as `root` or the root's own name: `gain(root, m.x)` in a body,
`slope(root, x)` in derivs. A root-taking function works in
constraint bodies, Form C bodies and derivs; not in a `symbolic =`
field, where no root exists.

**Symbolic.** `derivs` has one expression per scalar parameter, same
token shape as Form A derivs, over the eval fn's own parameter names
in declaration order, the root's fields as `root.<field>`, and other
registered functions, root-taking ones included; mutual recursion is
resolved by a two-pass bag build at constraint-expansion time.

**Numeric.** The fn returns its value and its first partial derivative
by each scalar parameter from the same call: `.0` the value, `.1[i]`
the partial derivative by the i-th scalar parameter. The trailing `derivs: bool` says
whether the partials will be read: the cost sweep passes false, the
Jacobian assembly true, and the array is ignored when false. One call
serves the residual and its Jacobian. Only first derivatives exist, by
design: a numeric partial has no derivative of its own.

**Without one.** A scalar-returning fn with no `derivs`. It serves
where no derivative of it is needed: in another function's derivs, or
applied to data. Applied to a parameter in a residual, the Jacobian
needs the derivative it does not have, and that is a compile error
naming the function.

```rust,ignore
// A gain table on the root: its value, the slope it also gives, and
// a lookup returning both from one search.
#[arael::function(slope)]
fn slope_eval(root: &Scene, x: f64) -> f64 { root.table.slope(x) }

#[arael::function(gain, derivs = [slope(root, x)])]
fn gain_eval(root: &Scene, x: f64) -> f64 { root.table.value(x) }

#[arael::function(lookup)]
fn lookup_eval(root: &Scene, x: f64, derivs: bool) -> (f64, [f64; 1]) {
    let (v, dv) = root.table.at(x);
    (v, [if derivs { dv } else { 0.0 }])
}

// `my_safe_asin` clamps its input before calling the libm asin
// and supplies a closed-form derivative that stays finite at the
// clamp edge. The `identity(...)` guard blocks the simplifier
// from reordering `1 - x*x + 1e-12` into `1 + 1e-12 - x*x` -- at
// |x| ~ 1 the subtraction already cancels most significant bits
// and the reordered form loses the 1e-12 floor. Same pattern as
// arael-sym's built-in `safe_asin`.
#[arael::function(my_safe_asin,
    derivs = [1.0 / sqrt(identity(1.0 - x * x) + 1e-12)])]
fn my_safe_asin_eval(x: f64) -> f64 {
    x.clamp(-1.0, 1.0).asin()
}

#[arael::model]
#[arael(root, jacobian)]
#[arael(constraint(hb, name = "fit", {
    [(gain(root, scene.x) - scene.target) * scene.isigma,
     lookup(root, scene.x) - scene.target2,
     my_safe_asin(scene.y) - 0.5]
}))]
struct Scene {
    table: Table,
    x: Param<f64>,
    y: Param<f64>,
    target: f64,
    target2: f64,
    isigma: f64,
    hb: SelfBlock<Scene>,
}
```

The sibling takes the root as an `E` too, `gain(root, x)`, and builds
the expression for ordinary Rust. A root-taking function cannot be
evaluated there, since there is no root at runtime: the scalar
shapes panic, the numeric one returns an error.

### Form C: typed, with `let` bindings and tuples

`fn name(p: vect3sym, k: E, ...) -> (E, E) { let ...; expr }` -- the
parameters and the result are the values a constraint body works
with: `E`, `vect2sym`, `vect3sym`, `matrix2sym`, `matrix3sym`,
`quaternsym`, a tuple of them, or an `[E; N]` array. The body is a
block under the constraint-body grammar: `let` bindings (a name, `_`,
or a tuple pattern over a tuple value), vector and matrix arithmetic,
component access, `match`, `branch`, calls of builtins and of other
functions. A call inlines the body at the call site with the
arguments bound to the parameters, so the generated code is what the
body would have produced written out, derivatives included. The body
sees only its parameters and its `let`s; `self`, `parent` and `root`
are not in scope.

A tuple is destructured, it is the residual, or it is the value of a
`match` arm: `let (u, v) = project(...);` in a body, a call returning
`(E, E)` or `[E; 2]` as the body's final expression, whose elements
become the rows, or `let (d, s) = match k { 0 => (a, 1.0), _ => (b,
c) };`. A tuple is not a value to compute with, and its elements are
scalars, vectors or matrices, never a tuple.

```rust,ignore
use arael::sym::{vect2sym, vect3sym, E};

/// Pinhole projection of a camera-frame point, zero below
/// machine-epsilon depth.
#[arael::function]
fn project(p: vect3sym, f: E, c: vect2sym) -> (E, E) {
    let ok = p.z - epsilon_for(p.z);
    (branch(ok, f * (p.x / p.z) + c.x, 0.0),
     branch(ok, f * (p.y / p.z) + c.y, 0.0))
}

#[arael::function]
fn pixel(p: vect3sym, f: E, c: vect2sym, obs: vect2sym) -> [E; 2] {
    let (u, v) = project(p, f, c);
    [u - obs.x, v - obs.y]
}

// In a constraint body (an observation held by its camera):
//     pixel(cam.rot.rotation_matrix() * obs.point.pos + cam.t,
//           cam.f, cam.c, obs.px)
```

An all-`E` signature with a single-expression body is Form A; the
same signature with `let` bindings is Form C. A typed function is
declared before the constraint that calls it, in the same crate, and
it may not call itself. The fn is also emitted as ordinary Rust over
the arael-sym types, so user code can call it with `E` and vector
values to build expressions; the signature's type names must be in
scope there (`use arael::sym::{vect3sym, E}`).

### Ergonomics

- Parameter names in deriv expressions resolve to the attributed
  fn's own parameters, not to anything in the surrounding module.
- Numeric literals accept scientific notation (`1e-12`, `2.5E+2`).
- The sibling fn (Form A body, Form B positional name, Form C as
  written) is also callable from ordinary Rust with `E` and sym
  vector arguments, so user fns compose with `ExtendedModel` /
  runtime `parse_with_functions` workflows for residuals that
  aren't known at compile time. Mutually-referencing Form A and B
  fns (and forward references to fns declared later in the file or
  in a dependency) work at runtime via a registry populated through
  `inventory`; cross-crate composition works without
  re-declaration. Form C is inlined at expansion and has no runtime
  registry: same crate, declared first.
- Errors point at user source: bad signatures, mismatched deriv
  counts, and name collisions fire at attribute expansion;
  parse failures and arity mismatches fire at the call site
  inside the constraint body.

See [examples/user_function_demo.rs](../examples/user_function_demo.rs)
for a runnable two-form demo.

## Runtime differentiation (`ExtendedModel`)

For Models whose residuals aren't known at compile time (e.g. a
user-supplied expression parsed at runtime), implement
`ExtendedModel` in addition to the Model trait. The macro does not
generate the residual evaluation -- you do, by filling in:

```rust,ignore
fn extended_update(&mut self, params: &[f64]);
fn extended_compute(&mut self, params: &[f64], grad: &mut [f64], coo: &mut Coo<f64>);
```

`extended_compute` evaluates residuals, writes into the solver's `grad`
slice and pushes Hessian entries into `coo`, the solve's own list;
`Coo::add_residual` does both for one residual. The entries it pushes
must come in the same number and order on every call within one solve:
the sparse solvers bind the pattern once and replay it by position.
Before the first assembly the solve calls the hook once on its own to
see whether it pushes anything. The
[runtime_fit_demo](../examples/runtime_fit_demo.rs) walks through the
full pattern: symbolic parse → compile-time differentiation of the
parsed expression → use inside the `extended_compute` body.

## Numeric rank and null space (`arael::rank`)

`Jacobian::numeric_rank(&RankOptions)` computes the numeric rank of the
column-normalised Jacobian and returns a `RankResult`: `rank`,
`nullity` (the model's free directions -- DOF), and an orthonormal
null-space basis. Small problems use a dense SVD; large ones use sparse
shift-inverted subspace iteration, with the rank decision taken from
the Jacobian's own singular values either way. `RankResult::reduces_rank`
tests whether a candidate constraint row would remove a free direction
without recomputing the rank, and `numeric_rank_warm` re-evaluates
cheaply after value-only parameter changes. Non-finite Jacobian entries
return an error instead of a NaN spectrum.
