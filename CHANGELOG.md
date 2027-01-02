# Changelog

Released versions only; entries are written from the commit log when a release
is cut.

## 0.11.2 - 2027-01-02

### Added

- **Larger problems fit on a GPU.** When landmarks are marginalized and
  the GPU does not have the memory for all of them at once, the solve
  takes them in batches, which is slower. Before, it ran out of memory.
  See docs/SOLVERS.md.
- `GpuDevice::with_memory_limit` sets how much memory the GPU may hold
  for the solves, to leave the rest to other programs.
- `GpuReport::elimination` says whether a solve took the landmarks at
  once or in batches.
- arael-gpu: `GpuError::Memory`, the GPU has no memory left or the limit
  is reached.

### Changed

- arael's crates require each other at exactly the same version, so a
  build cannot mix them. A plain `arael = "0.11"` works as before.
- On Metal, solves hold at most the memory macOS recommends, unless
  `with_memory_limit` sets another limit.

### Fixed

- On a GPU, the Hessian could be wrong when two constraints shared a
  cross block, linked the same two entities in both directions, and a
  guard skipped one of the links. The cost and the gradient were right.
- On an NVIDIA GPU, a solve could run out of memory while enough of it
  was free.

### Performance

- Large bundle adjustments take much less GPU memory, in the same time.

### C++ and Python

- The option `gpu_memory_limit` and the report's `elimination`.
- After updating, run `cargo arael export` and rebuild the library and
  the programs that use it.

## 0.11.1 - 2026-12-31

### Added

- arael-faer: `amd_block_order_all` and `amd_control_all`, approximate
  minimum degree (AMD) that orders every block, also those with many
  neighbours. `nd::BlockOrder` holds an elimination order of a matrix's
  blocks. `NestedDissection::of_blocks_while` can stop a dissection that
  is getting too expensive.

### Changed

- With landmarks marginalized, `SolveOrdering::Auto` compares orderings
  on the CPU too, and takes the one with the cheaper factorization: the
  natural order or AMD for a large dense system, AMD or nested
  dissection for a very large sparse one. `with_ordering` still names
  one.

### Fixed

- A solve with `max_iters` 0 reported NaN as its cost, and a model
  without free parameters reported 0. Both now report the model's cost,
  and fail when it is NaN.

### Performance

- Large bundle adjustments solve faster on the CPU and on a GPU. The
  largest need much less memory.
- Setup is shorter for models where the solver weighs marginalizing the
  landmarks against solving the whole system.

## 0.11.0 - 2026-12-27

### Added

- **f64 fields in an f32 model.** A parameter or data field of an f32
  root can be f64, for coordinates far from the origin. Residuals that
  read it are computed in f64; the solve stays f32. With
  `wide = df32` on the root the field is `df32`. See docs/MODEL.md.
- `RecenteredParam`, a `Param` that keeps its f64 digits when an f32
  model optimizes it.
- `wide_sums` on an f32 root adds up the cost, the gradient and the long
  sums of the Hessian in f64, or in `df32` with `wide = df32`. On a GPU
  it applies to the cost only.
- `SolveFailureKind::NanCost`, `CostJump` and `NonFiniteLambda`: the
  cost became NaN, the cost jumped after an accepted step, the damping
  was not a finite number.
- `SparseFaerOptions::with_schur_grouping` treats a camera's pose and
  its own intrinsics as one block when the points are marginalized. Off
  by default. See docs/SOLVERS.md.
- `GpuReport::peak_bytes`, the most GPU memory a solve used.
  `GpuBackend::compiled_in()` tells whether a build has a GPU runtime.
  `GpuDevice::flush()` drops the compiled kernels kept in memory.
- `cargo arael export` handles a root behind a cargo feature of its
  model crate, so only the builds that need the root compile it.
- `cargo arael` and the C++ interfaces it generates work on Windows.

### Breaking

- A failed solve writes the state it stopped at into the model. Before,
  the model kept its starting values.
- Enums and report structs that may grow are `#[non_exhaustive]`, among
  them `SolveFailureKind`, `LmStatus`, `SetupError`, `SolveOrdering`,
  `SchurMethod`, `CovMode` and `GpuBackend`. A `match` on one needs a
  `_` arm.
- `SolveFailureKind` is no longer `Eq`.
- `SparseFaerOptions` has new fields. Build it with its `with_` methods
  or `..Default::default()`.
- For hand-written backends that keep the solver loop on a device:
  `ResidentLoop` has a new required method, `accepted_cost`.
- arael-faer: `SchurSymbolic::gemm_shapes` returns a `Vec`.

### Changed

- `LmResult::end_cost` is the cost of the parameters the solve returns.
  In f32 it can differ slightly from the last step's cost.
- Marginalizing in f32 on the CPU keeps more digits and is a little
  slower. `SparseFaerOptions::with_schur_short_sums(false)` turns this
  off, for small well-conditioned problems.

### Fixed

- An f32 solve could stop short of the optimum: accepting a step
  slightly moved the rotations, transforms and unit vectors it had just
  tested.
- The factorization of an f32 model could fail until the damping was
  raised, when thousands of residuals or marginalized points shared a
  camera or a pose.
- `grad_f64` lost digits: each term was multiplied in f32, and the
  threads' sums were rounded to f32 before they were added.
- Marginalizing gave wrong results for blocks of 16 or more parameters.
- With landmarks marginalized, a session could panic or solve wrongly
  after the model's structure changed.
- Mixed precision could fail the factorization again and again when the
  damping was small.
- `update_self()` could undo a value set by hand on a transform or a
  `UnitVecParam`, and left a transform's log-scale out of date.
- A `compute` field that reads a rotation's angles saw those of the
  evaluation before.
- A cost evaluated on a new `Context` made the next assembly panic.
- A `match` could panic on its index in a branch that was not taken.
- Constraint bodies that did not compile: `with_wide` inside an arm of
  a `match` or `branch`, two matches on one field where one uses the
  other, and a `branch` in a `df32` scope.
- `cargo arael export` wrote an interface that did not compile for a
  `TransformParam<T>`, `UnitVecParam<T>` or `AngleParam<T>` in an f32
  root. A field it cannot export is now an error that names it.
- A GPU that failed to open could be reported with the wrong error.

### Performance

- Large bundle adjustments solve faster on a GPU and hold less of its
  memory.
- More of a large problem's setup runs on threads, for solves on the
  CPU and on a GPU.
- Models with many fixed parameters in their variable-width blocks
  (`VarSelfBlock`, `VarCrossBlock`) assemble faster on the CPU.

### C++, Python and JavaScript

- The C++ and Python interfaces check on first use that the library
  matches the generated files. After updating, run `cargo arael export`
  and rebuild the library and the programs that use it.
- In C++ and Python, a failure carries the lowest cost reached and the
  cost it jumped to.
- A status or failure newer than the interface is reported as `Other`.
- `has_gpu_runtime` and `flush_gpu_kernels` in C++ and Python.
- The options `schur_grouping` and `schur_short_sums`, in JavaScript
  `schurGrouping` and `schurShortSums`.

## 0.10.1 - 2026-12-12

### Fixed

- In 0.10.0 a large model could take minutes and gigabytes of memory to
  compile. The generated code is the same as before.

## 0.10.0 - 2026-12-05

### Added

- **Solving on a GPU.** With the `gpu-cuda` (NVIDIA), `gpu-hip` (AMD) or
  `gpu-metal` (Apple silicon) feature, `SparseFaerOptions::with_gpu`
  runs a sparse solve on the GPU: the assembly, the factorization or
  conjugate gradients, and the solver loop. Kernels are compiled at
  first use and cached on disk. The runtime is the new `arael-gpu`
  crate. See docs/SOLVERS.md.
- `GpuDevice::detect()` and `GpuDevice::available()` find the machine's
  GPUs. `LmResult::gpu` reports what a solve did on one.
- **Mixed precision.** `MixedPrecision` factors in f32 under an f64
  solve and refines the solution to f64, on the CPU and on a GPU.
- `with_wide(x)` in a constraint body computes `x` in f64 inside an f32
  model, for residuals that lose digits in f32.
  `MixedEulerAngleParam` keeps its rotation in f64 for such bodies.
- `df32`, two f32 numbers used as one wider number, for targets without
  f64; `wide = df32` on the root makes `with_wide` use it.
- `grad_kahan` and `grad_f64` on the root sum the gradient with more
  precision, as `cost_kahan` and `cost_f64` do for the cost.
- A timed solve reports where its setup time went.
- arael-sym: `to_cpp` and `to_cubecl` print an expression as C++ or
  CubeCL code for GPU kernels; `strip_with_wide`.
- Examples: `slam_demo` solves on the machine's GPU when it has one;
  `bal_demo` in cxx-examples does bundle adjustment from C++ on the CPU
  or a GPU.

### Breaking

- For hand-written backends: `LmSolver::compute` and
  `LmSolver::solve_damped` report a failure as a `SolveFailureKind`.
  Before, `compute` returned a `SetupError` and `solve_damped` a bool.
- `SolveFailureKind` has a new variant, `Device`, and is no longer
  `Copy`. `ReducedOrdering` has a new variant, `Natural`.
- arael-faer: `supernodal_solve` and `supernodal_solve_multi` take a
  thread count.
- arael-sym: `cse::Intermediate` has a new variant, `Wide`.

### Changed

- With landmarks marginalized, `SolveOrdering::Amd` and
  `SolveOrdering::Natural` now order the reduced system as asked.
  Before, only nested dissection was honoured.

### Fixed

- An f32 solve could stop short of the optimum, taken for converged.
- After a long f32 solve the model could cost slightly more than the
  solve reported.
- A custom loss that is not zero at zero was miscounted for constraints
  switched off by a `branch`.
- The Cauchy, Tukey and soft-L1 losses lost precision for residuals far
  below their scale.
- `CovMode::AllMarginals` could panic, and a covariance query on a
  single parameter returned an empty matrix.
- A constraint writing a block of a parent that has parameters
  panicked.
- A constant as the first argument of `atan2` or `pow` in a constraint
  body did not compile.
- An integer or bool field used as a number in a constraint body is
  now a clear macro error.
- A data race in the threaded supernodal factorization.
- `cargo arael export` left behind files it no longer generates.

### Performance

- The analysis of a problem's structure, paid on its first solve, is
  faster, and runs on threads in a threaded solve.

### C++, Python and JavaScript

- Solving on a GPU from C++ and Python, and mixed precision from C++,
  Python and JavaScript.
- `set_log_sink` sends arael's log messages to a callback
  (`setLogSink` in JavaScript). The JavaScript interface also gets
  `setLogLevel`, and writes to the console when no sink is set.
- A root deriving serde's `Serialize` and `Deserialize` gets
  `save_json` and `load_json` in C, C++ and Python.
- C++ collections fill and read many elements in one call, as Python's
  already did.
- The C++ and Python enums `FaerOrdering` and `SchurSolve` are renamed
  `SolveOrdering` and `SchurMethod`, as in Rust. The old names still
  work, deprecated.
- `cargo arael kernels` writes out a model's GPU kernels; it needs no
  GPU.
- CMake: `ARAEL_GPU` selects the GPU runtimes to build in.
- Fixed: from Python on arm64, small vectors and matrices passed by
  value could arrive corrupted.

### arael-sketch

- Updated to egui 0.37.

## 0.9.3 - 2026-10-27

### Added

- `VarCrossBlock<A, B>` and `VarSelfBlock<A>`: Hessian blocks stored at
  the size of their entities' free parameters, so a parameter held fixed
  costs the assembly nothing. For entities with many parameters that are
  often held, such as a camera type that carries the parameters of
  several camera models.
- A `match` in a constraint body can yield a vector, a matrix, a
  quaternion, or a tuple or array of those, so one `match` switches
  several values at once. Every arm yields the same kind of value; arms
  of different kinds are a compile error naming both.
- A `match` arm in a typed `#[arael::function]` can be a block with
  `let` bindings.
- arael-sym: `select_value` with the `Select` and `IntoSelect` traits, a
  `select` over values made of scalars; `E::for_each_node_while`, a
  top-down walk that can stop at a node; `cse::Intermediate::free_vars`
  is public.
- cargo-arael: `interfaces = [...]` under `[package.metadata.arael]` in
  the model crate's `Cargo.toml` chooses which of the C, C++, Python and
  JavaScript interfaces `export` writes and `check` covers;
  `--interfaces` does the same for one run. Without either, all four,
  as before.

### Changed

- arael-sym simplifies a `branch` whose two sides are the same
  expression, and a `select_or` whose arms and default all are, to that
  expression.
- arael-sketch: the undo history and the rollbacks of failed edits keep
  their snapshots with postcard instead of bincode, which is
  unmaintained. The snapshots live in memory only; no file format
  changes.
- arael-sketch: the open and save dialogs use rfd 0.17, which on Linux
  no longer goes through zbus. The lock file takes tokio 1.54.1, past
  RUSTSEC-2026-0386.

### Performance

- A residual that uses only part of an entity's parameters writes only
  that part of the entity's Hessian blocks.
- In a constraint body with a `match`, each arm computes and writes only
  the Hessian entries of the parameters it uses, with the constants it
  fixes folded into its arithmetic. An entity that carries the
  parameters of several variants pays only for the variant in use.

## 0.9.2 - 2026-10-12

### Performance

- A covariance asked for in the solve's config reuses the solve's analysis
  of the problem instead of redoing it, and runs on the solve's threads.
  Large pose graphs solve faster with their covariance.

## 0.9.1 - 2026-10-11

### Fixed

- A typed `#[arael::function]` can read matrix and vector elements by
  index.
- On Linux, a shared library that links a C++ interface exported by
  cargo-arael no longer exports the interface's symbols. Exported, the
  matrix routines faer uses on x86-64 could crash or return wrong
  results.
- On x86-64, arael-faer requires private-gemm-x86 0.1.22 or newer, so
  updating arael moves a project off the yanked 0.1.20.

## 0.9.0 - 2026-10-10

### Added

- **Multithreaded solving.** With the `threads` feature (formerly
  `rayon`) every stage of a solve runs on several threads, not just
  the factorization. Off until `LmConfig::num_threads` is set.
- `ARAEL_NUM_THREADS` in the environment sets the default thread count;
  a count set in code still wins.
- `LmConfig::max_accepted_iters` stops a solve after that many accepted
  steps.
- arael-faer's error types implement `Display` and `Error`.
- `arael::VERSION`, a `Version` with the three numbers and the
  pre-release tag, and every generated interface reports the arael
  version it was built with in the same shape: `arael_version()` in C,
  C++ and Python, `araelVersion()` in JavaScript.
- arael-sym: `FunctionBag::add_n` (the old `addN` is deprecated), and an
  `E` can be made from an `Expr`.
- `#[arael::function]` eval fns may take the model root as their first
  argument, may return their value and partials from one call, or may
  have no derivative at all; arael-sym has the nodes behind that.
- `UnitVecParam` has an `optimize` flag, in Rust and every skin.
- The C, C++, Python and JS skins carry the solve's thread report.
- The solve result reports what the threads did and where the time
  went.
- `Context`: where a solve keeps its working data -- the Hessian
  blocks, the gradient, the per-thread stores -- instead of inside the
  model.
- Constraints whose Hessian entries do not fit a block use the `coo`
  keyword. Replaces `TripletBlock`.
- `ScaledTransformParam`: a pose with a scale, for similarity
  transforms.
- `TransformParam` and `ScaledTransformParam` can be used directly in
  constraint formulas: transform a point, compose two transforms,
  invert one.
- Rust `match` syntax is now allowed in the symbolic math of
  constraints and user functions.
- Two new robust loss functions: `loss_soft_l1`, and `loss_select`,
  which picks one of the built-in kernels by number.
- User functions (`#[arael::function]`) can take and return vectors,
  matrices, quaternions and tuples, and have multi-statement bodies.
- Constraints can reach the entity two levels up (`parent.parent`),
  share blocks with their parent in more ways, and be guarded on root
  fields.
- The cost is summed in a way that keeps its accuracy on large models;
  Kahan and f64 summation are available.
- Generic entities (`Pose<T>`) can be exported to C++ and Python.
- The g2o reader accepts full information matrices.
- `LmResult::covariance`, filled when `LmConfig::covariance` asks for
  it; the same in the C, C++, Python and JS configs and results.

### Breaking

- **Hessian blocks moved out of the model.** A `SelfBlock` or
  `CrossBlock` field is now a marker that declares the block; the
  solver holds the numbers. Models are smaller and keep no solver
  memory between solves. The `Boxed*` names are now aliases.
- **`TripletBlock` is gone.** Use `coo`.
- `se3` is renamed `twist3`. The old name still works, deprecated.
- `Arena::contains`, deprecated since 0.7.3, is gone; `contains_ref` is
  the test. The `SparseCoo` and `SparseDirectCsc` baselines stay,
  deprecated, as test oracles; they are out of the backend tables.
- For hand-written problems: `LmProblem` keeps the methods you
  implement; the solver's own moved to `LmProblemInternals`, and a few
  signatures changed (docs/SOLVERS.md).
- The free `simple_lm::solve_*` functions are gone. A root solves
  through its `solve_sparse`, `solve_dense`, `solve_with` or
  `solve(SolverKind, ..)`; a hand-written problem through `lm_solve`
  with a backend instance.
- `SparseFaerOptions` is the one way to configure the sparse backend:
  `SparseFaer::new()` for the defaults, `SparseFaer::from_options` for
  anything else. The `SparseFaer::with_*` builders and the
  `whole_system` / `forced_schur` presets are gone; the options gain
  `with_schur_solve`.
- Renamed: `SolveError` is `SetupError`, `FaerOrdering` is
  `SolveOrdering`, `SchurSolve` is `SchurMethod`, arael-faer's
  `CgOptions` is `CgParams` (the old names stay as deprecated
  aliases); `ReducedOrdering::Nd` is `NestedDissection`; the
  sparse option `supernodal` is `scalar_supernodal`; `Style.colour` is
  `color`; the Jacobian's `*_column_normalised` methods are
  `*_column_normalized`; `QuaternionParam::work()` is
  `work_euler_angles()`. The `SparseFaerF32` and `SparseEigenF32`
  aliases are gone: write `SparseFaer::<f32>`. The C++ and Python
  names are unchanged.
- The prelude now carries the solve result and status types, the
  lambda drivers, `LmSession`, the covariance options and the dynamic
  vector and matrix aliases; `Similar` and `LmSolver` are out of it.
- For hand-written problems: `marginalize_hint` and the entity-span
  methods are on `LmProblemInternals` only, and the band assembly
  reports a `SetupError` (the `BandOverflow` struct is gone). Sparse
  backends use `CscMatrix` as their matrix; `SparseMatrix` is gone. The
  CSC helpers (`csc_from_cells`, `block_partition_from_spans`,
  `ScalarCscResolver`) live in `arael::store`; their old paths still
  work. Gone: `Param::work_ref`, `FIXED_SIZE_THRESHOLD`,
  `geometry::Camera`, and the `solve_spd*` functions are no longer
  public.
- arael-faer: the factorization and Schur APIs take a thread count.
- arael-sym: `cse::replace_pub` is renamed `cse::replace`; it and
  `replace_many` replace exactly, `E::substitute` with simplification.
- arael-sym: evaluation and the function bag fail with a typed
  `SymError` instead of a string. `ParseError` stays as the parser's
  error and is wrapped as `SymError::Parse`.
- `LmResult` and `SolveFailure` no longer derive `Clone`.
- The model's solve methods (`solve_sparse` and the rest) now require `Model`.

### Fixed

- `validate()` left the model slightly moved.
- `#[arael::function]` did not build outside arael's own workspace.
- Two same-named collections under different parents conflicted.
- Models with large repeated subexpressions took very long to compile.
- On large models a step could be accepted or rejected on rounding
  noise.

### Performance

- Multithreaded solves are much faster: 0.8.3 threaded the
  factorization only, now every stage runs on threads.
- `private-gemm-x86` is updated to 0.1.22 for faster threaded solves,
  and an x86-specific performance fix speeds them up further.
- Taking the Hessian blocks out of the model speeds up the cost and
  assembly sweeps: they read only the parameters, not the block storage
  that used to sit between them. The sparse Hessian is also written
  without being zeroed first.
- More block sizes have specialized inline kernels, covering the common
  bundle adjustment layouts.
- Only the taken side of a `branch` or `match` is computed; a
  constraint switched off by its branch skips its rows entirely.
- Whole-number powers compile to multiplications.
- Very large models now compile properly, preserving inlining.

### C++, Python and WebAssembly

- **A JavaScript / WebAssembly export**, with classes shaped like the
  Python package. See docs/WASM.md.
- From C++ and Python a pose is an object you can multiply and invert.
- Eigen conversions for every C++ math type.
- Faster model building from Python: fill a whole collection in one
  call, and read or write one field of every element at once as a
  numpy array.
- `cargo arael setup` sets the build profile that keeps model builds
  fast; exports leave unchanged files alone.

## 0.8.3 - 2026-08-23

### Added

- **Const-generic `vect<T, N>` and `matrix<T, R, C>`** parameter types, and
  they cross to C++ and Python.
- **Shared parent-owned blocks**: `constraint(parent.<field>, ...)` keeps one
  CrossBlock on the parent for the constraints that share it. With it:
  parent-held refs, parent value reads in nested constraint bodies and
  guards, and `parent = <name>` aliasing in the shared-cross forms.
- **Data-only refs**: a `Ref` to a param-less type is a pure read -- shared
  data referenced without adding parameters.
- `slam2d_direct_align_demo`: path-only alignment on a shared parent
  CrossBlock, landmarks stored once per run behind a data ref.
- cargo-arael writes `capi/Cargo.toml` only once, so user edits to the
  exported crate manifest survive a re-export.
- **`arael::rank`**: numeric rank and null-space basis of a sparse Jacobian,
  with candidate-row probes answering "would this row remove a degree of
  freedom" in microseconds.

### Fixed

- The Hessian block pattern was condemned to COO discovery on any extended
  root, and a parent-owned `TripletBlock` escaped detection entirely -- the
  structure-built pattern lacked its entries and the sparse solve panicked
  with "sparsity pattern changed between iterations". The gate is now the
  presence of a `TripletBlock` anywhere in the containment tree.
- A solve starting at or below `cost_threshold` never consulted it: every
  step from there is a rejection, and the damping ladder ran to exhaustion
  to establish there was nothing to do. The threshold is now tested against
  the starting cost.
- The derived `Clone` on `CrossBlock<A, B>` bounded the phantom entity types,
  so constraint structs could not derive `Clone` unless the entities did.
  Only the index arrays and the Hessian tile are cloned; the manual impl
  bounds neither.
- An empty matrix no longer panics the supernodal factorization.

### arael-sketch

The 2D sketch editor grew from a demo into a constraint-solving CAD tool this
cycle; the highlights:

- **Tools**: Offset (round corners, caps, per-side dimensions), Pattern
  (rectangular and circular, editable in place), Mirror, Scale, Split and
  Trim, Fillet and Chamfer on a typed corner engine, Ellipse and elliptic
  arcs, tangent snaps, typed size and radius inputs.
- **Meta-constraints** record what a tool built (offset, pattern, mirror) as
  a named, selectable, editable object. Editing a pattern diffs its grid
  cells: surviving copies keep their entities, so constraints attached to
  them survive quantity and spacing changes.
- **Structural DOF is incremental**: entity creations and constraints on
  just-created geometry adjust the counted DOF exactly, without a rank
  analysis -- creating and connecting geometry costs the same in a 30
  thousand parameter sketch as in an empty one. Everything else answers
  from a rank analysis keyed to the structure generation, and rejections
  name the blocking constraints from a rowspan certificate.
- **Drags are stable**: snap targets and auto-perp/collinear/H-V hints are
  decided when the mouse moves and held while it is still, candidates whose
  released constraint a rank test would reject are never offered, and snaps
  that would collapse an entity (a chain link to zero length) are excluded
  by coincidence-cluster reasoning.
- **Interactive costs on a large scene** (30k parameters): placing a line
  657 ms -> 41 ms, a drag frame 790 ms -> ~60 ms, creating a 7x7 pattern
  5.7 s -> 0.04 s.
- **A headless GUI test harness** drives the real update loop with synthetic
  input; the GUI feature set is covered by gesture tests.

## 0.8.2 - 2026-08-06

### Added

- **Block supernodal Cholesky**, and it is the default.
  `BlockSupernodalMode { Auto, Always, Never }` with `with_block_supernodal` on
  the solver and the options. `Auto` factorizes in block form wherever the
  scalar route would -- the whole Hessian, and a reduced Schur system the
  envelope declined. Models without block structure keep the scalar route, and
  the envelope and iterative routes keep precedence in every mode.
- **The supernodal factorization takes threads.** Dense kernels run behind a
  work threshold, and independent subtrees are chunked across workers -- each
  owns whole subtrees and runs their panels sequentially, then the top is
  factored with the threaded kernels.
- **`CovOptions`** carries the two decisions a covariance assembly makes:
  `ordering` (`CovOrdering`) and `block_supernodal`. `assemble_covariance_with`
  takes it; `assemble_covariance` keeps its signature and the defaults. Neither
  changes the covariance, only what producing it costs.
- **`CovAssembly::plan`** reports what an assembly picked -- the ordering it
  kept, the flops of each candidate `CovOrdering::Auto` priced, and how many
  symbolic analyses it built -- the way `SchurPlan` reports a solve's route.
  `took_block_route` says whether the block route ran.
- **The whole-Hessian supernodal route picks its elimination ordering.** A
  marginalize set named by `with_marginalize` or the model's `marginalize(..)`
  attribute is eliminated first; otherwise, under `FaerOrdering::Auto`, a
  detected set is priced against block-AMD by building both symbolics and
  taking the fewer flops.
- **C++ and Python** gained the block supernodal mode with its batching and
  amalgamation knobs, `SchurPlan`'s block flag, and the covariance ordering and
  factorization options.

### Breaking

- **`arael_faer::supernodal_factorize` takes a `faer::Par`.** It hands it to
  the update GEMMs, the panel triangular solve and the diagonal Cholesky, each
  behind its own work threshold.
- **The default factorization route changed**, so results can differ from 0.8.1
  in the last ulp. Bit-identity holds per route: pinned to `Never` or `Always`,
  one and four threads match exactly.

### Fixed

- `SchurPolicy::Auto` priced the reduction against the whole system under AMD
  alone, so a trajectory that revisits -- a loop closure, a figure-8 crossing --
  was compared against the worse of the two orderings and the reduction won a
  comparison it should have lost. It now analyses both, prices against the
  cheaper, and hands the winning ordering to the route that runs.
- A declined reduction (`SchurPolicy::Auto` weighing the reduction and saying
  no) fell through to the scalar route, bypassing `BlockSupernodalMode::Auto`.
- `EnvelopeMode::Auto` priced the envelope against faer's scalar symbolic,
  which stopped being the competitor once a declined envelope went to the block
  supernodal. It builds a `SupernodalSymbolic` in the same natural order and
  compares against that, handing the symbolic on rather than letting the route
  rebuild it.
- `nd::order_graph` recursed once per cut with no balance guarantee and
  overflowed the stack on a 47.8k-block bundle-adjustment problem.
- A covariance assembly built symbolic analyses it discarded: `block_perm`
  returns a permutation for the scalar factorization, which runs its own
  symbolic analysis over it, so a named ordering built a full
  `SupernodalSymbolic` and dropped it unread and `CovOrdering::Auto` built two.
  Named orderings now take the order alone.

### Performance

- The supernodal default measured at or ahead of the scalar route on every
  benchmark, with a 2-10x cheaper symbolic phase and 17-35% less peak memory.
  Pose-graph iterations are 5.5-19% cheaper on it, their peak memory 8-27%.
- Threading reaches the supernodal factorization: at four threads, figure-8
  landmark SLAM is 2.2x at 1200 poses and 2.5x at 4800, bundle adjustment 1.5x.
  A pose graph is unchanged -- its panels sit below the work threshold.
- Pricing the whole route under nested dissection turns a revisiting trajectory
  around: the 1200-pose figure-8 iterates 4.0x cheaper on half the peak memory.
- A covariance assembly is about twice as cheap to build on a bundle problem,
  and a revisiting trajectory recovers a pose marginal 2.2x cheaper and every
  marginal 3.2x cheaper by ordering the factor by dissection.

## 0.8.1 - 2026-08-01

### Added

- **Iterative Schur.** `SchurSolve::Iterative` solves the reduced system by
  preconditioned conjugate gradients instead of factorizing it;
  `SchurSolve::IterativeImplicit` never forms it, applying the operator block by
  block. On Ladybug-1723-clean the iteration is 5.7x and 6.6x cheaper than the
  factorized route, the implicit one on under half the memory.
- **`EnvelopeMode`** prices the envelope factorization of the reduced system
  against the ordered sparse factor it would replace, per solve. `SchurPlan`
  reports which route ran.
- **`camera<T>`**, with `cameraf` and `camerad`. `Camera` remains as an alias.
- **C++ and Python interfaces** gained the per-constraint cost table, Jacobian
  diagnostics (singular values, column norms), covariance views that own their
  assembly, `LmSession` warm reuse, the sparse backend options including
  iterative Schur, the per-attempt timeline, structured `SolveFailure` as data,
  log-level control, SE3 g2o reading, and g2o write-back. A caught Rust panic
  raises in both skins instead of aborting the process.

### Breaking

- **`Model` is generic over the solve width.** Each 32/64 method pair collapses
  into one method: `serialize_params`, `deserialize_params`, `update_params`,
  `advance_params` and the `accumulate_hessian*` family take `<F: Float>`;
  `collect_hessian_cells` and `bind_hessian_positions` lose their suffixes.
  `ParamType` follows, with `write_to<F>` / `read_from<F>`.
- **`ExtendedModel` is `ExtendedModel<F: Float>`**, implemented at the root's
  precision, and its methods drop the 32/64 suffixes.
- **The generated `serialize64` / `serialize32` / `deserialize64` /
  `deserialize32` are gone.** Call `RootProblem::serialize` / `deserialize`,
  which is in the prelude; off-width serialization is
  `Model::serialize_params::<F>`.
- `SchurPlan::narrow_band` is renamed `SchurPlan::envelope`: both band routes set
  it, and the reduced system's envelope is often not narrow.
  `SparseFaer::with_narrow_band` keeps its name.

### Fixed

- Robust losses reached neither `calc_cost_table` nor `calc_jacobian`: the table
  summed raw squared residuals, and the Jacobian rows broke the `J^T J` /
  `2 J^T r` match with the assembled system on lossy models.
- `SchurPolicy::Auto` could take a reduction that keeps the system nearly whole.
  Its cheap flop ratio prices the reduced route against a floor no whole-system
  factorization can beat, which is a bound rather than a cost.
- A Python element wrapper cached a pointer into its collection, so growing that
  collection left it reading the old buffer. Wrappers now re-resolve on access.
- A constraint sweep over an `Option` frine field emitted `for x in &field`,
  which raises `for_loops_over_fallibles` in the model crate's own build.

### Performance

- Peak memory is down 6-35% across the pose-graph and bundle-adjustment suites:
  the assembly scatter map rides in the blocks, and value-buffer offsets and the
  sparse structures index 32 bits wide.

## 0.8.0 - 2026-07-27

### Added

- **C++ and Python interfaces.** `cargo-arael` generates a C ABI, C++ headers and
  Python bindings from a model, with CMake glue. Demos in `cxx-examples/`.
- **Parameter covariance.** Marginal, conditional and cross covariance, and
  standard deviations, at the solution. A single query factors once and solves
  per block; `AllMarginals` runs one bulk selected inverse for every block at
  once, at a cost independent of how many are read. Banded systems take a
  block-tridiagonal path.
- **User-defined components.** A component struct with symbolic fields and
  declared Jacobian caches packages reusable geometry for any model.
- **Cross-crate models.** `export_models!` / `arael_import!` share a model
  definition between crates.
- **Generic models.** One entity, constraint or component definition serves both
  f64 and f32 models instead of duplicated twins.
- **Block-level robust loss.** Geman-McClure and Cauchy applied to a whole
  residual block rather than per element.
- **`LmSession`** keeps the learned structure across solves, for warm re-solves.
- **Narrow-band Cholesky** (`SparseFaer::with_narrow_band`) for systems banded in
  natural order: no fill-reducing ordering and no symbolic phase.
- **`SolverKind`** selects the linear backend at runtime.
- **New parameters:** `TransformParam` (se3 twist), `UnitVecParam`, `AngleParam`.
- **`LmConfig`:** presets and per-field builders, a wall-clock budget, gradient
  and parameter tolerances, `min_diagonal`, `num_threads` (rayon feature), an
  iteration observer, and a solve report with setup timing.
- **`model.validate()`** linter and a finite-difference gradient checker.
- **g2o pose-graph file I/O.**
- **Generational refs.** A `Ref` carries a generation, so a stale handle, or one
  from another collection, fails instead of silently naming the wrong element.
- New examples: `slam_demo_gm`, `plane_slam_demo`, `robust_curve_fitting`,
  `root_fit_demo`; a plane-SLAM benchmark.

### Breaking

- Solve entry points return `Result<LmResult, SolveFailure>`. A system that
  cannot be built or factored, and a bad Hessian diagonal, are errors rather than
  panics or a normal-looking result; the best accepted state rides in
  `SolveFailure::partial`.
- One meaning per sparse-solve name: the free `solve_sparse` is now the faer
  backend rather than the COO baseline, `solve` picks by problem size, and the
  old `Sparse` / `SparseDirect` names are gone. The COO and direct-CSC baselines
  are renamed and deprecated.
- A `Ref` comes from its collection -- `push`/`alloc`, `ref_at`, or iteration --
  never from a bare index. `Arena`'s slot-keyed lookup is gone.
- `simple_lm::BandError` is now `BandOverflow`.

### Performance

- Per-iteration cost is down roughly 5-15% on the sparse and Schur paths.
- Unrolled kernels for the Schur one-column updates, and a cheaper symbolic pass.
- Logging macros no longer de-optimize the hot callers they inline into.
