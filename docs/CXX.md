# C++ interface for arael models

`cargo arael export` turns a crate holding an `#[arael(root)]` model
into a C++ interface: build the problem from C++, solve, read the
results back, with the same math types as the Rust side.

## Model author

```
cargo install cargo-arael
cd mymodel/          # the crate with the model
cargo arael export
git add capi cxx
```

Requirements on the model crate: structs and fields `pub`, entities
constructible with `Default` (a generated `push()` hands out a zeroed
entity to fill), containers spelled `refs::Vec<..>` /
`std::vec::Vec<..>` / `refs::Deque<..>` / `refs::Arena<..>`.

`export` generates:

| Path | Content |
|---|---|
| `capi/` | a Rust crate with the C ABI over the model (`cdylib` + `staticlib`) |
| `cxx/include/<root>.hpp` | the C++ interface |
| `cxx/include/arael/*.hpp` | vendored math + support headers |
| `cxx/CMakeLists.txt` | build glue |
| `python/<ns>/` | the Python interface (docs/PYTHON.md) |
| `wasm/` | the JavaScript interface, a wasm-bindgen crate (docs/WASM.md) |

`export` also adds, when missing, a build profile to the workspace
`Cargo.toml` that compiles the arael macro crates at `opt-level = 3` in
the dev and release profiles. The model's code is generated inside those
crates at compile time, and cargo builds macro crates unoptimized, so
without the profile a large model builds slowly. Only the missing
entries are added. `cargo arael setup` adds the profile alone.

Commit the generated files and rerun `export` after model changes.
`cargo arael check` fails when they are stale (run it in CI); it changes
nothing, and notes a missing macro build profile. Every command takes
`--manifest-dir <path>` to name the model crate instead of the current
directory.

`interfaces = ["cxx"]` under `[package.metadata.arael]` in the model
crate's `Cargo.toml` limits `export` and `check` to the trees listed
(`capi`, `cxx`, `python`, `wasm`; `cxx` and `python` bring `capi`,
which they call). Without it all four are written; `--interfaces
<list>` overrides it for one run.

A root that the model crate builds only with one of its cargo features
is listed with that feature under
`[package.metadata.arael.root-features]`, so that a build pays for the
root only when it asks for it:

```toml
[features]
f32 = []

[package.metadata.arael.root-features]
FitF32 = "f32"
```

```rust
#[cfg(feature = "f32")]
#[arael::model]
#[arael(root, f32)]
pub struct FitF32 { /* ... */ }
```

`export` and `check` build the crate once, with these features on, and
read every root from that build: a feature listed here must not change
a root that is not behind it. The feature cannot be named `gpu-cuda`,
`gpu-hip`, `gpu-metal` or `gpu-cpu`, which the capi crate defines
itself.

The root's part of the capi crate is compiled only with the capi
feature of the same name (`f32 = ["mymodel/f32"]` in `capi/Cargo.toml`;
`export` names the line when a file written earlier lacks it), and the
CMake glue takes the features to build in `ARAEL_FEATURES`:

```
cmake -S path/to/mymodel/cxx -B build -DARAEL_FEATURES=f32
```

The root's header is written as for any root; include it only in a
build that has its feature. Such a root needs another root beside it,
and is exported to `capi` and `cxx` only.

`capi/Cargo.toml` is written once and then left alone: edit it freely,
or delete it to regenerate it. Only its generated first line is kept up
to date. Every other file is regenerated on each export, but a file
whose content did not change is not rewritten, so a consumer's build
recompiles only what the export changed.

`export` removes the generated files it did not write this time: a
dropped root's header and module, a tree left out of `interfaces`. It
removes only files carrying cargo-arael's stamp on their first line,
never a written-once `Cargo.toml` or a file of your own, and a
directory only once it is empty. `check` lists such files as stale.

Several roots in one crate work: the one capi crate carries every
root's shim (symbols are root-prefixed), each root gets its own
header, and the namespaces nest -- `mycrate::root_a` /
`mycrate::root_b` -- so one translation unit can use both, even at
different precisions. `--root <Name>` exports a single root with the
flat single-root layout instead. A generic entity (`Cell<T: Float>`)
is exported at each root's precision: the f32 root's header reads
its fields as `float`, the f64 root's as `double`.

### What cannot be exported

`export` and `check` stop with an error that names every field of these
kinds:

| Field | Use instead |
|---|---|
| a built-in component in an `Option`: `Option<TransformParam<T>>` | a struct holding the component, in the `Option` |
| a generic struct at another precision than the root's, held directly, in an `Option` or in a collection: `Info<f64>` in an f32 root | the root's precision, or a struct without the type parameter |
| a collection of plain values: `std::vec::Vec<f32>` | a collection of structs |
| an integer other than `i32` and `u32`: `usize`, `u8` | `i32` or `u32` |
| a math type written with its path: `arael::vect::vect3d` | `use arael::vect::vect3d;` and `vect3d` |
| a field at df32: `RecenteredParam<vect3<df32>>`, `TransformParam<df32>`, `MixedEulerAngleParam<f32, df32>` | f64 |

These fields are left out, and the rest of the struct is exported: a
`String`, an `Option` of a plain value or of a `Param`, and a field
marked `#[arael(skip)]`.

## C++ consumer

```cmake
add_subdirectory(path/to/mymodel/cxx)
target_link_libraries(app PRIVATE arael::mymodel)
```

The glue runs cargo for the Rust parts, so a Rust toolchain is needed
alongside the C++17 compiler. It runs cargo in the `capi/` directory, so
a `.cargo/config.toml` or a `rust-toolchain.toml` in the model crate's
directory, or above it, applies as in a build by hand: the place for the
[compiler flags](SOLVERS.md#compiler-flags). Without CMake: compile
against `-I cxx/include`, link the staticlib cargo builds from `capi/`,
plus `-lpthread -ldl -lm`.

On Linux the target also links with `--exclude-libs,lib<model>_capi.a`,
which keeps the staticlib's symbols inside a shared library built on
it. Without CMake, pass `-Wl,--exclude-libs,lib<model>_capi.a` when
linking a shared library. Exported, the assembly routines faer uses on
x86-64 call one another through lazily bound PLT (procedure linkage
table) slots, and crash or compute wrong results.

```cpp
#include <mymodel.hpp>
using namespace mymodel;   // the model and the re-exported arael math

Fit fit;
auto p = fit.poses().push_back();       // stable pointer wrapper
p.set_pos({0, 0, 0});
p.set_ea({0.0, 0.1, 0.2});              // roll, pitch, yaw

auto tie = fit.ties().push();
tie.set_a(fit.poses().ref_at(0));       // typed refs
tie.set_b(fit.poses().ref_at(1));

LmConfig cfg;                            // the Rust defaults; edit and pass
cfg.max_iters = 50;
SolveResult r = fit.solve_dense(cfg);    // result<LmResult, SolveError>
if (r.is_err())
    fprintf(stderr, "%s\n", r.error().message);
else
    use(r->end_cost, fit.poses()[0].pos());
```

`LmConfig` mirrors the Rust struct field for field, `num_threads` and
`assembly_threads` included; both take effect when the exported crate is
built with arael's `threads` feature ([docs/SOLVERS.md](SOLVERS.md#threads)).
The defaults are the Rust ones, so `ARAEL_NUM_THREADS` in the environment
sets `num_threads` here too.
A threaded solve leaves arael's sweep workers parked for the life of the
process; `pool_shutdown()` in the model's namespace joins them, and the
next threaded solve spawns them again. `arael_version()` in the same
namespace is the arael version the shim was built with, an
`AraelVersion`: `major`, `minor`, `patch` and `pre`, the tag after the
dash (`"dev"` in `0.9.0-dev`, empty for a release).

### Matching the library to the header

The generated C++ interface checks the library's application binary
interface (ABI) on first use of each root. The solver revision and
exported model layout must match. Constructing `SparseOptions` or
`LmSession` first also runs the check. A mismatch throws
`std::runtime_error`. A missing query can cause a link or load error.

After an incompatible change, run `cargo arael export` and rebuild the
library and its consumers together. Older clients have no check. Direct
C callers should compare the string from the root's query (for example
`const char* fit_arael_abi(void)`) with the ID from their export before
making other calls. The library owns the string.

## The generated interface

The generated interface lives in a namespace named after the model
crate (hyphens as underscores; override with `namespace = "..."`
under `[package.metadata.arael]`): the model is the project's, not
arael's. It re-exports the arael value types it uses, so one
`using namespace mymodel;` brings both; the vendored headers
themselves stay in `namespace arael`. Different generated models
coexist in one translation unit and one binary.

Naming: an entity class carries the model type's own name (`Pose` is
a thin stable pointer into its collection); `PoseRef` is the typed
u32 handle -- the C++ spelling of Rust's `Ref<Pose>`. Collection
views are named by their container's nature: `PathPosesDeque`,
`PathLandmarksArena`, `LandmarkFrinesVec`.

### Values

- N-dimensional types: a model field of `vect<T, N>` /
  `matrix<T, R, C>` (or the `vectf/vectd/matrixf/matrixd` aliases)
  maps to the header templates `arael::vect<double, N>` /
  `arael::matrix<double, R, C>` (float for f32 models) -- plain
  aggregates (`T e[N]` / `vect<T, C> rows[R]`) with the core operator
  set (`+ - *` including dot/matvec/matmul, `[]`, `transpose`,
  `norm`), passed by value like the fixed types.
- Math types (`vect2/3`, `matrix2/3`, `quatern`, f/d suffixes)
  mirror the Rust types: `*` is dot, `%` is cross, euler is x=roll,
  y=pitch, z=yaw with `R = R(z)R(y)R(x)`, quaternions store the
  scalar part first. `matrix2/3::symmetric_eigen()` matches the Rust
  one (ascending eigenvalues, eigenvector columns) to rounding.
  `arael/geometry.hpp` carries the pinhole camera
  (`cameraf` / `camerad`; `Camera` is an alias of `cameraf`);
  `arael/g2o.hpp` the pose-graph file I/O (`Dataset2` for
  VERTEX_SE2/EDGE_SE2 with `iso_sqrt_info`/`eigen_sqrt_info`
  whitening accessors, `Dataset3` for VERTEX_SE3:QUAT/EDGE_SE3:QUAT
  with sqrt-information Cholesky blocks; `to_g2o()`/`save(path)`
  write the graph back out in the Rust writer's format).
- Eigen interop: `#include <arael/eigen.hpp>` (after Eigen is on
  the include path) and every value type converts both ways.
  `v.to_eigen()` returns the plain Eigen value (`Eigen::Matrix<T, N,
  1>` / `<T, R, C>`, `Eigen::Quaternion<T>` with `w() = t`, an
  `Isometry` for `transform3`, an `Affine` with `linear() = s R` for
  `scaled_transform3`); `vect3d::from_eigen(x)` takes any Eigen
  expression of the right shape, blocks included, so
  `p.set_pu_tr(arael::matrix3d::from_eigen(S.block<3, 3>(0, 3)))`
  replaces a nine-entry copy; `m.eigen_map()` is an `Eigen::Map` over
  the arael storage (row-major for matrices) for reading or assigning
  in place. `arael::to_eigen(v)`, `arael::from_eigen<vect3d>(x)` and
  `arael::eigen_map(v)` are the free spellings. Without the include
  nothing changes: the math headers never name an Eigen type, and a
  `to_eigen()` call in a file that did not include it fails at that
  call with a message pointing at the header to include.
- Params read/write their value; `set_<p>_optimize(false)` fixes
  one. Rotation params take euler `vect3` (or a quaternion for
  `QuaternionParam`); `TransformParam` exposes translation, rotation,
  and per-half optimize flags, `ScaledTransformParam` those plus
  `scale` and `optimize_scale`; `UnitVecParam` exposes `unit`, its
  `optimize` flag and the read-only chart basis `unit_d0`/`unit_d1`
  (for covariance Jacobians); `AngleParam` exposes `<f>_angle` (read/write + optimize)
  and the read-only `<f>_rotation_matrix`. User `#[arael(component)]` structs surface like nested
  sub-models: their fields (set-before / read-after values included)
  behind an accessor. Entity wrappers carry
  `static constexpr param_count`.
- Built-in components use the field's precision in both accessors and
  columns. For example, `TransformParam<T>` in `Pose<f32>` exposes
  `vect3f` and `quaternf`, while `TransformParam<f64>` on the same pose
  exposes `vect3d` and `quaternd`.
- Transforms: a `TransformParam` / `ScaledTransformParam` field is
  also a live view, `frame.pose()`, whose parts read and write through
  (`translation()`, `set_rotation(q)`, `set_optimize_scale(false)`)
  and which acts like a transform, with `r2w` reading as "robot to
  world":

  ```cpp
  vect3d x_w = frame.pose() * x_r;                 // R x + t
  vect3d x_r = frame.pose().inv() * x_w;           // R^T (x_w - t)
  vect3d d_w = frame.pose().rotate(d_r);           // a vector: no translation
  transform3d b2a = a.pose().inv() * b.pose();     // composition: b's pose seen from a
  scaled_transform3d c2w = frame.pose() * frame.st();   // rigid times scaled is scaled
  ```

  `inv()` and compositions are the plain values `arael::transform3<T>`
  and `arael::scaled_transform3<T>` (`transform3d` / `f`,
  `scaled_transform3d` / `f`, in `arael/transform.hpp`), with the same
  methods and `operator*`; `to_transform()` / `to_scaled_transform()`
  are the snapshots. A scaled transform acts as `s (R x) + t`, its
  inverse as `R^T (x - t) / s`; `rotate` never scales.

### Collections

- `push` (deque: `push_back`/`push_front`) returns an element
  wrapper; an `Arena` `push` returns the ref itself (`remove` takes it
  back).
- `refs::`-backed containers also give `ref_at(i)`, `get(ref)`,
  `contains(ref)` and `try_get(ref)` (an `option`, empty for a stale
  ref where `get` would abort). Vec gives `first_ref()`/`last_ref()`
  and deque `front_ref()`/`back_ref()` (null when empty). A
  default-constructed ref is the null sentinel, as Rust's
  `Ref::default()`; `ref.valid()` tests it.
- Every view has `size()`, `empty()` and `reserve(n)`; vec and deque
  add `front()`/`back()` (undefined on an empty container, like the
  STL).
- Removal mirrors Rust: vec `pop`/`truncate`/`clear`, deque
  `pop_back`/`pop_front`/`truncate`/`clear`, arena `remove`/`clear`.
  The pops report whether anything was dropped; the value itself is
  dropped in place.
- Every view has bidirectional iterators (`for (auto e : view)`,
  `++`/`--` pre and post, `==`/`!=`, `->`, `rbegin()`/`rend()`, the
  std iterator typedefs); the arena's iterators walk its live slots
  and also expose `.ref()`. Dereference yields a value wrapper (like
  `vector<bool>`). Modifying a container while iterating it is
  undefined behavior.
- `refs::` element pointers are stable across pushes;
  `std::vec::Vec` ones are not: fetch them again after a push.
- Option entities: `has_x()` / `make_x()` / `clear_x()` and `x()`
  returning `option<X>`.

#### Many elements per call

Vec and deque views build and read whole runs of elements in one call
each, rather than one call per element and field:

- `push_many(n)` (deque: `push_back_many(n)`) appends `n` default
  elements and returns the index of the first.
- `set_<field>(start, values, n, stride)` sets one field of elements
  `start..start + n` from an array, and `get_<field>(start, out, n,
  stride)` reads it back. Every field the element wrapper has a setter
  for has one: a `Param` gives `x` and `x_optimize`, a math value is
  its struct (`vect2d`, `quaternd`), a ref its `XRef`. `stride` is the
  distance between values in bytes, the element size by default; 0 sets
  every element to `values[0]`. Both return false, and change nothing,
  when the range runs past the end.
- `refs::` containers give `get_refs(start, out, n)`, the refs of a run
  of elements.

```cpp
std::vector<vect2d> px = ...;          // one per observation
std::vector<PointRef> point = ...;
auto obs = img.obs();
uint32_t first = obs.push_many(px.size());
obs.set_px(first, px.data(), px.size());
obs.set_point(first, point.data(), point.size());

std::vector<vect3d> pos(f.points().size());
f.points().get_pos(0, pos.data(), pos.size());   // after the solve
```

### Solving

- `solve_dense` / `solve_sparse` / `solve_band(kd)` -- the last a
  band Cholesky for banded Hessians, `kd` the half-bandwidth in
  scalar parameters. `cost()` on the root evaluates the total cost at
  the current parameter values (no solve).
- `LmConfig` is a plain struct holding the chosen preset's
  Rust values (fetched from the Rust library at construction) -- inspect the
  real defaults, edit fields, pass it back whole. Presets:
  `defaults()`, `conservative()`, `well_conditioned()`,
  `ill_conditioned()` (the Nielsen lambda driver). Every Rust field is
  there except the lambda driver (the preset supplies it); Rust
  `Option` fields are `arael::option<F>`
  (`cfg.gradient_tolerance = 1e-8;` or `= {};`), `time_limit` as
  `time_limit_seconds`, `max_accepted_iters` and `assembly_threads` as
  `option<uint32_t>`, `covariance` as `option<CovMode>` with
  `covariance_ordering` and `covariance_block_supernodal` beside it. The shared
  solver types live in `arael/solver.hpp`.
  Warm restart: `cfg.initial_lambda = r.final_lambda` re-enters at
  the previous damping (Rust's `continue_from`); the optimized
  parameters already live in the model.
  `set_log_level(LogLevel::Warn)` quiets arael's diagnostics
  process-wide (Info, everything, is the default).
  `set_log_sink(sink)` sends them to `sink(level, message)` instead of
  stderr, and an empty `sink` puts stderr back:

  ```cpp
  set_log_sink([](LogLevel level, const char* message) {
      my_logger::write(int(level), message);
  });
  ```

  The sink is process-wide. `message` is valid only during the call. With
  threads it is called from the solve's worker threads, several at once,
  so it must be safe to call from any thread. An exception it throws is
  dropped. Do not call `set_log_sink` from inside a sink.
- Observer: `cfg.observer` (+ `cfg.observer_user`, passed back as
  its first argument) is called once per damped attempt with an
  `LmIter` -- iteration counts, accepted flag, costs, lambda, and the
  current parameter vector (on a GPU, see `device_observer_params`
  under [Solving on a GPU](#solving-on-a-gpu)). Return false to stop
  the solve (status `ObserverTerminated`, current best state kept). A
  capture-less lambda converts directly.
- Sparse backend options: `solve_sparse(cfg, opts)` takes a
  `SparseOptions`, constructed with the Rust defaults (the
  one-argument `solve_sparse(cfg)` uses them):
  - `schur`, the Schur policy (Rust's `policy`: Auto / Force / Never),
    with the Auto pricing's tuning `flop_margin` and
    `obvious_flop_ratio`;
  - `ordering`, the elimination ordering (Auto / Amd /
    MarginalizeFirst / Natural / NestedDissection);
  - `envelope`, the envelope route for the reduced system (Auto /
    Always / Never), with `envelope_panel_width`;
  - `supernodal` and `narrow_band`;
  - `schur_grouping` defaults to `SchurGrouping::Off`. With
    `schur = SchurPolicy::Force`, set it to `SchurGrouping::Auto` to
    [group compatible kept blocks](SOLVERS.md#grouping-kept-blocks).
    `schur_grouping_max_width` defaults to 8. The GPU cache multiplier
    `schur_grouping_l2_factor` defaults to 1.0. Zero skips the cache check.
    The plan reports `grouped_pairs`, `grouping_candidates`, `grouping_width`
    and `grouping_status` (`SchurGroupingStatus`).
  - `schur_short_sums`, on by default:
    [short sums in an f32 reduction](SOLVERS.md#short-sums-in-an-f32-reduction);
  - `schur_solve`, how the reduced system is solved (`SchurMethod`
    Factorize / Iterative / IterativeImplicit: Cholesky, or
    preconditioned conjugate gradients on the formed or the implicit
    reduced system; the iterative ones need `schur = Force`), with
    `cg_tol`, `cg_max_iters` and `cg_restart_every`;
  - the block supernodal Cholesky: `block_supernodal`
    (`BlockSupernodalMode` Auto / Always / Never), its batching ratio
    `block_supernodal_batch`, its memory-lean amalgamation
    `block_supernodal_memory_lean`, and `mixed_precision` with
    `max_refinements` and `refine_tol`: an f32 factor, each damped
    solve refined against the matrix, reported by the plan's
    `f32_factor`, `refinements` and `refinement_shortfalls`;
  - the GPU options, under [Solving on a GPU](#solving-on-a-gpu).
- LmSession: warm reuse over repeated sparse solves --
  `LmSession sess;` (optionally over a `SparseOptions`), then
  `sess.solve(model, cfg)` keeps the sparsity analysis (pattern,
  ordering, symbolic factorization, Schur plan) across solves, so
  only the first pays for it. Call `invalidate()` after any structural
  change: without it a changed parameter or block count panics, which
  reaches C++ as `arael::PanicError`, and a change that keeps every
  count solves warm through stale analysis.
- Status helpers: `is_success(r->status)` / `as_str(r->status)`
  mirror the Rust helpers. Success is not `code >= 0`: hitting
  max_iters or the time limit is Ok-side but not a success.
- Failures: a solve failure comes back as
  `Err(SolveError{status, message, partial, failure})` (Rust's
  `SolveFailure`). `partial` holds the state the solve stopped at when
  it got past its first assembly, usable for diagnosis (its report
  renders like any result), and the model holds its parameters.
  `failure` is the structured cause:
  `SolveFailureKind` (Rust's, with the setup error's data flattened
  in) plus the indices a caller can act on -- the offending parameter
  for `UnconstrainedParameter` / `DegenerateDiagonal` with its
  `DiagonalFault`, row/col/kd for `BandOverflow`, and so on; -1 where
  not applicable. For `DegenerateDiagonal`, the reported parameter
  is the lowest failing scalar index in the model's parameter order.
  `NanCost` reports a NaN cost. `lowest` holds the lowest cost before it.
  `CostJump` reports an excessive rise after an accepted step, including
  on the final cost check. `lowest` and `cost` hold the two costs.
  See [Cost jumps](SOLVERS.md#cost-jumps). `NonFiniteLambda` means the damping
  was NaN or infinite. The message names its source and value. Invalid
  `initial_lambda` or `lambda_floor` settings leave the model unchanged.
  `Other` describes a kind newer than this interface. Every enum the interface
  reports back (`LmStatus`, `SchurGroupingStatus`, the orderings, the GPU
  report's) has an `Other` value the same way. A caught Rust panic (a stale
  ref, an unguarded Option read, a bad options tag) throws `arael::PanicError` with the
  panic text; the model's parameters are unchanged and a session in
  use was invalidated. `validate()` returns the diagnostic text (""
  when clean).

### Saving and loading

A root that derives serde's `Serialize` and `Deserialize`, with every
type in its model, gets `save_json(path)` and `load_json(path)`: the
model as JSON, its entities, their data, and its parameters' values and
optimize flags. Both return false on failure, the reason in
`last_error()`. A load replaces the model; entity handles into the old
one are invalid after it.

```cpp
Fit f;
// ... build f ...
if (!f.save_json("case.json")) std::fprintf(stderr, "%s\n", f.last_error());
Fit g;
g.load_json("case.json");  // g solves as f would
```

Rust reads the same file with serde_json:
`let f: Fit = serde_json::from_reader(std::fs::File::open("case.json")?)?;`

### Results

- The returned `LmResult` owns the full Rust-side result; copies of a
  result share ownership. `r.report()` / `r.pretty_report()` render
  it -- status, costs, iterations, the timing breakdown, the backend's
  plan -- and stay valid however many solves follow. `r.plan()`
  returns the sparse backend's `SchurPlan` as data (reduction taken
  or not, eliminated/kept parameters, ordering, bandwidth, whether the
  envelope or the block supernodal route factorized, the Auto policy's
  evidence); empty for dense and band solves. `r.threads()` returns
  what the solve's threads did (`ThreadReport`) and `r.threads_held()`
  what each split store held.
- Timing: set `cfg.gather_timing`; the result then carries `timing`
  (per-phase wall-clock seconds plus call counts; `has_timing` flags
  validity) and `r.steps()`, the per-attempt timeline as a vector of
  `LmStep` (a damping retry is its own record). `timing.setup` is
  where the analysis went (`option<SetupTiming>`) and `timing.gpu` the
  GPU's own time (`option<GpuTiming>`); see
  [docs/SOLVERS.md](SOLVERS.md#profiling-a-solve----lmtiming).
- result / option mirror Rust's shapes; reading the wrong side
  prints the failed check and aborts (`arael_assert_true`, always
  on).
- `cost_table()`, only when the root is `#[arael(root, jacobian)]`:
  per-constraint cost breakdown, label -> that group's robustified
  cost, sorted by label and summing to `cost()`. Labels come from
  `name = "..."` on the constraint attribute, else the struct name.
- `calc_jacobian()`, same gate: an owned snapshot of the sparse
  Jacobian for the analysis of rank and DOF (degrees of freedom). `num_residuals()` / `num_params()`,
  `singular_values()` (descending, always f64; pass `true` to
  column-normalise first, so near-zero values count the free DOF
  without per-parameter scale leaking in), `column_l2_norms()`.
  Copies share it, the last copy releases it; later solves or edits
  do not touch it.

### Covariance

`cfg.covariance = CovMode::AllMarginals;` makes the solve assemble the
parameter covariance at its solution, and `r->covariance()` moves it
out of the result into a `Covariance` view (an error naming why when
the config did not ask, an earlier call took it, or the assembly
failed). `model.assemble_covariance(CovMode)` assembles one at the
current parameters without a solve;
`sess.assemble_covariance(model, CovMode)` over a session's context.

The view's calls drop Rust's `_cov` suffix:

- `cov->marginal(entity)`: the entity's marginal block, typed by size
  (1 param -> `double`, 2 -> `matrix2d`, 3 -> `matrix3d`, larger via a
  caller buffer);
- `cov->cross(a, b, out, cap)`: the row-major pa x pb
  cross-covariance between two entities (returns the row count or a
  negative code);
- `cov->std_dev(entity, out, cap)`: the per-parameter standard
  deviations (every CovMode, TriDiagonal included);
- `cov->conditional(entity, out, cap)`: the conditional covariance
  (all other parameters held fixed);
- `cov->plan()`: a `CovPlan` saying which ordering the assembly kept,
  what the candidates priced at, how many symbolic factorizations it
  built and whether the block route ran.

The view owns its assembly: copies share it, the last copy releases
it, and every `assemble_covariance` call is independent -- older views
keep answering from their own assembly. Entity arguments must come
from the live model; `last_error()` carries the failure text.

`cfg.covariance_ordering` (`CovOrdering`) and
`cfg.covariance_block_supernodal`, or `assemble_covariance(CovMode,
const CovOptions&)` on the model and the session, choose how it is
assembled. `CovOrdering::Auto` builds a symbolic factorization per
candidate ordering to choose between them; naming the ordering skips
that work.

## Solving on a GPU

A sparse solve can run on a GPU: the assembly, the damped solves and
the Levenberg-Marquardt (LM) loop. A GPU pays where the factor is
large, as in bundle adjustment from a few hundred cameras up and SLAM
(simultaneous localization and mapping) maps with landmarks; pose
graphs solve faster on the host. A GPU solve
agrees with a host solve to rounding.
[docs/SOLVERS.md](SOLVERS.md#solving-on-a-gpu) describes it in detail.

### Building

The CMake cache variable `ARAEL_GPU` builds the interface with GPU
runtimes, one or a list separated by commas (`-DARAEL_GPU=cuda,hip`):

| `ARAEL_GPU` | GPU | Needed at run time |
|---|---|---|
| `cuda` | NVIDIA | the CUDA driver library and NVRTC (CUDA's run-time compiler) |
| `hip` | AMD | the HIP runtime and hipRTC, from ROCm |
| `metal` | Apple silicon | macOS |
| `cpu` | none: the GPU kernels run on the host, for tests | a C++ compiler |

```
cmake -S path/to/mymodel/cxx -B build -DARAEL_GPU=cuda,hip
```

The runtimes load their libraries at run time, so the build needs no
CUDA toolkit or ROCm, and the program runs on machines without that
GPU too; `detect_gpu()` picks among the runtimes built in. `ARAEL_GPU`
builds the capi crate with the features `gpu-<runtime>`, which are
declared in `capi/Cargo.toml`. `export` writes that file once: if yours
has no `[features]` section, delete it and export again.

### Solving

```cpp
SparseOptions so;
if (auto gpu = detect_gpu()) {          // empty without a GPU: the solve stays on the host
    so.gpu = gpu->backend;
    so.gpu_index = gpu->index;
    so.mixed_precision = !arael::has_f64(so.gpu);   // see Metal below
}
SolveResult r = fit.solve_sparse(cfg, so);
if (r.is_ok()) {
    if (auto g = r->gpu()) {            // empty for a solve without a GPU
        if (g->work == GpuWork::Unused)
            std::puts("the GPU was not used");      // the solve logged why
        else
            std::printf("solved on %s (%s)\n", g->name, g->target);
    }
}
```

`detect_gpu()` picks the machine's preferred GPU among the runtimes
the interface was built with: a discrete one before an integrated one,
then CUDA, HIP, Metal, then the lower index. It logs what it found.
`available_gpus()` lists them all as `GpuInfo` values (`backend`,
`index`, `name`, `integrated`), preferred first. Neither opens a
device, and neither lists the CPU device.

`has_gpu_runtime(GpuBackend::Cuda)` says whether the interface was
built with a runtime, whatever GPUs the machine has. A solve given a
runtime the interface lacks fails.

`flush_gpu_kernels()` clears the in-memory kernel caches
on all devices of the model's library: every model the library exports
shares them, and another model library keeps its own. Existing solvers
and captured graphs keep their kernels. The disk cache and buffer pools
stay intact.

`r->gpu()` is a `GpuReport` of what the solve did on its GPU
(`arael/solver.hpp` documents each field), and `r->report()` prints it
as a `gpu` block. Its `work` says how much ran there: `Loop`, the
assembly, the damped solves and the LM loop; `Solves`, the damped
solves, while the host assembled (`host_assembly` says why); `Unused`,
nothing. Its `elimination` says how a Schur solve eliminated the
variables: `AtOnce`, or in batches where the GPU's memory was short
(`Batches`, `HessianBatches`), which takes more time.

The GPU runs the block supernodal Cholesky, of the reduced system or
of the whole one, and conjugate gradients on the formed reduced system
(`SchurMethod::Iterative`). The other routes run on the host, and a GPU
given to them is not used: `envelope` (`Auto` can choose the envelope
for a reduced system; `EnvelopeMode::Never` keeps it on the GPU),
`narrow_band`, `BlockSupernodalMode::Never` or a model without block
structure, and `SchurMethod::IterativeImplicit`.

The GPU assembles when every constraint has a device form: GPU
kernels, which `#[arael(root)]` generates unless the constraint writes
`coo` pairs or reads a value Rust code computes
([details](SOLVERS.md#device-forms)). Otherwise the host assembles, and
`host_assembly` is `NoDeviceForm` with the reason in `no_device_form`.

With the LM loop on the GPU the parameters stay there: the observer's
`LmIter::params` is empty unless `cfg.device_observer_params` is set,
which reads them back after each accepted step.

All solves of a process on one GPU share its memory, so solve after
solve of the same structure allocates nothing (`buffers_created` stays
the same). `peak_bytes` is the maximum live byte count in the shared
device pool since the latest solve began. It includes buffers still
held by earlier sessions at that point. `reserved_bytes` also counts
spare capacity and free buffers at the end of the solve
([docs/SOLVERS.md](SOLVERS.md#choosing-a-gpu)). The GPU's kernels are
compiled at their first use and kept
in a disk cache, so only a program's first run on a machine compiles
them. `ARAEL_KERNEL_CACHE` names the cache's directory, or `off`.

A GPU whose runtime the interface was not built with fails the solve
with `SolveFailureKind::SolverUnavailable`, the parameters untouched. A
GPU that fails during the solve fails it with `SolveFailureKind::Device`,
the operation and the runtime's message in `message`.

### Options

The GPU fields of `SparseOptions`:

| Field | Default | What it does | When to change it |
|---|---|---|---|
| `gpu` | `None` | the runtime to solve on: `Cuda`, `Hip`, `Metal`, or `Cpu` (the GPU kernels on the host) | to solve on a GPU |
| `gpu_index` | 0 | the GPU of that runtime, as the runtime numbers them | on a machine with several GPUs of one runtime |
| `gpu_assembly` | true | the GPU also assembles and keeps the LM loop, when the model has a device form | off to have the host assemble, as to check a result against the host's assembly |
| `gpu_wide` | `Default` | the wide scalar, which the GPU computes in where the host computes in f64: `F64`, `Df32` (two f32 whose sum is the value, about 48 bits of significand, in f32 arithmetic), or `Default`: `Df32` on Metal, else `F64` | `Df32` on a GPU whose f64 arithmetic is slow, as on most consumer cards |
| `gpu_staging` | `Pinned` | where the GPU assembly writes the model's data before copying it to the GPU: `Pinned` host memory, whose copies run while the host goes on, or `Pageable` ordinary memory | `Pageable` on a platform where copies from pinned memory are slow |
| `gpu_memory_limit` | 0 | the most bytes of its memory the GPU holds for the solves, 0 for no limit (on Metal the working set macOS recommends); a Schur solve that would pass it eliminates the variables in batches, in less memory and more time | to leave GPU memory to other programs |
| `mixed_precision` | false | an f32 factor, each damped solve refined against the system; on a GPU it also sets the precision of the system the GPU solves ([precision](SOLVERS.md#precision)) | to factor in f32 |

### Metal

Metal has no f64 (`arael::has_f64(GpuBackend::Metal)` is false). Its
wide scalar is df32, and `gpu_wide = GpuWide::F64` fails the solve with
`SolverUnavailable`. An f64 solve that factorizes needs
`mixed_precision`, or it fails the same way; conjugate gradients need
nothing. An f64 model assembles on the host (`host_assembly` is
`NoF64`).

## Contract

One model, one thread. Wrappers are plain pointers: they die with the
model (or an `Arena::remove`). Whatever validity discipline the Rust
API enforces at compile time is the C++ caller's responsibility here.

## Examples

Worked examples live in `cxx-examples/`: `slam2d_simple_demo` (2D
SLAM, plotting, covariance ellipses), `slam_demo_gm` (visual-inertial
SLAM with a robust loss, a graduated ramp, and relative covariance
from `cross()`), `loc_demo` (localization against a known map on the
band solver, TriDiagonal `std_dev`), `m3500_demo` (pose graph
from a g2o file), and `bal_demo` (bundle adjustment of a BAL file,
with or without a GPU).

docs/PYTHON.md describes the Python interface, which the same export
writes over the same C ABI.
