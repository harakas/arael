# The JSON model sidecar

A machine-readable description of a root model's layout, one JSON file
per root, for interface generators and external tooling. The schema is
an interface: additions are allowed, existing fields keep their
meaning, and the `schema` number bumps on breaking changes.

## Emitting

Set `ARAEL_SIDECAR_DIR` while the crate holding the root compiles:

```
ARAEL_SIDECAR_DIR=out cargo build
```

Every `#[arael(root)]` that expands writes `out/<Root>.json`. The
variable is not tracked by cargo's fingerprints, so a cached crate
does not re-emit -- touch a source file or use a fresh target dir to
force expansion. `cargo arael export` handles this automatically.

## Schema (version 1)

```json
{
  "schema": 1,
  "root": "Path",
  "precision": "f32",
  "jacobian": false,
  "serde": false,
  "types": { "<TypeName>": { ... }, ... },
  "constraints": [
    {"on": "PoseTie", "label": "PoseTie", "file": "src/model.rs", "line": 51}
  ]
}
```

`jacobian` says whether the root was declared `#[arael(root, jacobian)]`
-- generators gate the per-constraint cost-table surface on it.

`serde` says whether the root derives serde's `Serialize` and
`Deserialize` -- generators then emit saving and loading the model as
JSON.

`types` holds every model type reachable from the root, keyed by bare
type name. Each entry:

| Key | Meaning |
|---|---|
| `role` | `root`, `entity`, or `component` |
| `param_count` | total optimizable scalars, components folded in |
| `self_block` | name of the `SelfBlock<Self>` field, when one exists |
| `builtin` | `true` for arael's built-in components (`TransformParam`, `ScaledTransformParam`, `UnitVecParam`, `AngleParam`); their `fields` are empty and generators special-case them by name |
| `fields` | declared fields, in declaration order |

Each field has `name`, a `kind`, and kind-specific keys:

| `kind` | Extra keys | Meaning |
|---|---|---|
| `data` | `of` (type spelling), `symbolic` (optional, `true`) | plain scalar or math value (`f64`, `bool`, `vect3f`, `matrix3f`, `quaternd`, ...). Symbolic fields are computed reads in constraint bodies but stay settable data |
| `param` | `of` (inner type), `params` (scalar count) | `Param<T>` or `RecenteredParam<T>` -- optimized value |
| `euler_param` | `variant` (`simple` / `universal` / `mixed` / `rotvec`), `scalar`, `params`; for `mixed` also `wide`, the scalar of its `value` (`f64`, or `df32`, which the generators do not map) | rotation parameter (`SimpleEulerAngleParam`, `EulerAngleParam`, `MixedEulerAngleParam<T, H>`, `QuaternionParam`) |
| `component` | `of`, optional `scalar` | compound parameter field. Its parameters count towards the containing struct. For built-ins with a float argument, `scalar` gives the resolved `f32`, `f64` or `df32` (which the generators do not export) |
| `struct` | `of` | direct-composed sub-model |
| `optional` | `of` | `Option<Entity>` -- zero or one instance |
| `collection` | `container` (`vec` / `deque` / `arena`), `of` (element type), `spelled` (full spelling) | entity collection |
| `ref` | `of` (target type), `target` (resolution path, e.g. `root.poses`) | `Ref<T>` handle |
| `self_block` / `cross_block` | `scalar`; cross adds `a`, `b`; `var: true` on a `VarSelfBlock` or `VarCrossBlock` | Hessian block storage -- no external accessor |
| `skip` | `of` | excluded from the model (`#[arael(skip)]`, deriv caches, constraint indices) |
| `opaque` | `of` | present but not representable (e.g. `String`, user types) -- generators list these so nothing silently disappears |

`constraints` is informational (labels and source locations of the
constraint attributes on reachable types); it is not needed to build
an interface.

## Notes

- Field order is declaration order; type order is sorted by name.
  Output is deterministic for a given model.
- Built-in components keep their bare type name in `of`. For example,
  `TransformParam<T>` in an f32 entity has `"of": "TransformParam"` and
  `"scalar": "f32"`. An explicit `TransformParam<f64>` keeps `"scalar": "f64"`.
  Without `scalar`, an `F` suffix such as `TransformParamF` means f32.
  The unsuffixed default is f64.
- `collection.of` comes from the registry (reliable); `spelled` is the
  literal source spelling for generators that need the container
  flavor (`refs::Vec` vs `std::vec::Vec`).
- A generic entity (`Pose<T: Float>`) is spelled at the root's
  precision: `Param<vect2<T>>` reads `Param<vect2f>` in an f32 root's
  sidecar, `CrossBlock<Point<T>, Pose<T>, T>` reads
  `CrossBlock<Point, Pose, f32>`, and entity names carry no argument.
  The type entry carries `"generic": true`, so a generator that names
  the Rust type instantiates it (`Pose<f32>`).
- A `struct`, `component`, `optional` or `collection` field that holds a
  generic struct at another precision than the root's carries it in
  `scalar`: `Info<f64>` in an f32 root gives `"of": "Info", "scalar":
  "f64"`. `cargo arael export` refuses such a field.
- A struct that is not generic and names a generic entity or a math
  type at a float reads the same way: `Ref<Pose<f64>>` gives `"of":
  "Pose"`, `CrossBlock<Pose<f64>, Pose<f64>, f64>` gives `"a": "Pose",
  "b": "Pose"`, and `vect3<f64>` reads `vect3d`. Its collections'
  `spelled` stays the source spelling (`refs::Vec<Pose<f64>>`).
- Emission never alters generated code -- with the variable unset the
  build is byte-identical.
