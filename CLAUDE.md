 * Do not use unicode in comments or debug prints.
 * Commit only when I request it.
 * When finding a bug/issue and adding a fix, also add a test for it.
 * When adding a new feature -- add tests for it.
 * We use following euler angles and coordinate system convention: x is roll, y is pitch, z is yaw. Axes are x=forward, y=left, z=up. And rotation=rot(ea.z)*rot(ea.y)*rot(ea.x).
 * When committing a sub-crate/component, prefix commit message with `<component name>: message`
 * When updating README.md also update src/lib.rs crate documentation -- and the other way around
 * export-tests/ is a standalone mini-workspace (like benchmarks/) proving cross-crate model export/import; run `cargo test` inside it after macro or model-API changes.
 * Run `cargo audit` periodically to check dependencies for known vulnerabilities.
 * Arael-sketch has command interface and MCP server to allow outside agents to use it. It is documented in ./arael-sketch-backend/docs/COMMANDS.md -- when adding new ui features, also add commands to accomplish the same programmatically/by agent.
 * When leaving things unimplemented in the plan, add them into TODO.md with explanation why they weren't implemented.
 * When adding/modifying arael-sketch commands, also update the documentation in COMMANDS.md.
 * Arael-sketch architecture: commands -> actions -> sketch (solver). Both the GUI and the command interface call actions. Actions mutate the sketch. Never call commands from actions or the GUI -- always go through actions. Helper points (Pc) used internally by constraints are created inside action apply() methods, invisible to callers.
 * arael-sketch: you can run test scripts inline with stdout and nogui: `cargo run -r -p arael-sketch -- --empty --nogui --stdout --script script.cmd`
 * Never hide errors. One bug does not justify another or klunky workarounds -- fix issues at the source or prompt for decision by user.
 * When something is "impossible" to fix due to limited API, extend the API/refactor the code instead of working around or ignoring problems and creating more bugs and bad code. A small change might cause a big change -- that is fine if the architectural changes needed take us forward.
 * arael-sketch: having to use the `force` keyword on a constraint to take hold (rejected otherwise for not changing dof) means that either we have a bug or our assumptions about the constraint are invalid and it actually does not constrain anything. So don't go adding force to places and handwaving it away with "degenerate geometry so force needed".
 * When a test fails then it's probably a bug in changes. First instinct should not be to "fix" the test but to understand why it fails. Hallucinating plausible but unverified reasons from local changes is not acceptable. Causes must be verified.
 * arael-sketch: We have color scheme in colors.rs -- so don't hardcode colors but add/reuse entries.
 * There is no need to add #[arael(skip)] on every non-parameter bool, f32/f64, String, etc. They just clutter the code and reduce readability.
 * When modifying arael-sym with new features and docs -- also update docs/SYM.md
 * arael-sym's built-in function names are listed in three places: `FUNCTIONS` in arael-sym/src/lib.rs, the `parse` doc in arael-sym/src/parse.rs, and docs/SYM.md ("Built-in functions recognised"). When adding or renaming a built-in, update all three.
 * When adding/changing features that might have performance impacts, run before and after benchmarks to compare, reject regressions in performance, and flag improvements.
 * Keep CUDA, HIP, Metal and the CPU test device in sync when changing GPU code. Share implementations and tests where practical. Explain any backend-specific differences and report which backends were tested.
 * Track GPU memory usage alongside performance. Compare peak live allocations and pool reservations before and after changes. Flag large increases and opportunities to reduce memory use at little or no cost to solve time.
 * When benchmark numbers change, regenerate the charts (`benchmarks/make_slam_loc_chart.py`, `benchmarks/pgo/make_chart.py`) and update links in README/docs.
 * Charts live in `benchmarks/charts/v<version>/` -- the path carries the version. Do not delete legacy versions as they are referenced by published crates.
 * Use Edit/Write tools to change files so I can see the diff of what you are doing. Unless procedural, try to avoid using python for doing edits.
 * Documentation: concentrate on the API proper and be direct and brief, avoid essays
 * Documentation: first sentence should define what the function/variable is about
 * Documentation: avoid essays at the end of which the knowledge is -- definition should come first, after that a small optional explanation
 * Documentation: add examples, and prefer examples to a long essay describing the functionality
 * Documentation: write simple english, avoid jargon
 * Documentation: properly define acronyms
 * Documentation: avoid speculative opinions, guesses, only write what is there, the facts
 * Documentation: do not narrate our journey to the solution, or history / changelog, describe what is there now (unless it's a major change)
 * Documentation: do not add comments like "rows: uint; // rows" -- what can be obviously read from function / variable / argument names should not need to be stated again.
 * Documentation: do not add out of context benchmark numbers or "10x faster on this random problem" that mean little to the reader. It's fine to say "significantly faster on bundle adjustment solvers / compared to this other method".
 * Documentation: do not repeat things that are obvious from context
 * Documentation: avoid unicode
 * Use codegen-units = 1 compile setting when benchmarking rust.
 * When adding/changing main API make sure the cxx/python export also gets the same API when relevant -- and update docs/CXX.md and docs/PYTHON.md with it.
 * Bump `REVISION` in `cargo-arael/src/abi.rs` for breaking changes to the shared C ABI. Model field changes are fingerprinted automatically.
 * When encountering missing API/functionality that would simplify implementation, add the API instead of doing hacky workarounds.
 * arael-sketch: when modifying or adding features to gui, if possible create tests for them using the gui test harness.
 * When adding timing debug API make sure time is not queried when debug is disabled.
 * Threaded solves: no requirement for bit-exact result compared to single threaded. Also threaded solves are allowed to come to different results across tries (within floating point rounding). Same applies to GPU solves.
 * Benchmarks run pinned, threaded ones too, with library threads that sleep instead of spinning (benchmarks/README.md, "Threads and pinning").
 * Run only one application or test at a time on an AMD integrated GPU. This includes tests within the same process.
