# Symbolic Math Library (arael-sym)

`arael-sym` provides a lightweight computer algebra system built around a reference-counted expression tree (`E`). Expressions are constructed from symbols and constants, combined with standard arithmetic operators (which auto-simplify), and then differentiated, evaluated, pretty-printed, or compiled to Rust source code.

This crate is the symbolic engine behind the [`arael`](https://docs.rs/arael) optimization framework, where it powers compile-time constraint differentiation and code generation. It can also be used independently for any symbolic math task: building, differentiating, evaluating and printing expressions need nothing else. The Rust code it generates calls into arael for a few built-ins (`rad_diff`, `rad_sum`, `safe_sqrt`, `epsilon_for`, `fast_atan`, `fast_atan2`, `ln_1p`, `exp_m1`, `select`).

See [`examples/sym_demo.rs`](../examples/sym_demo.rs) for a runnable walkthrough of the basics below (`cargo run --example sym_demo`).

## Scope and limitations

`arael-sym` is focused on what's needed for nonlinear optimization: scalar expressions, differentiation, and code generation. Compared to a full CAS like Python's SymPy, it does not support:

- Symbolic integration
- Equation solving (solve for x)
- Symbolic matrix algebra (symbolic determinant, inverse, eigenvalues)
- Polynomial factoring, GCD, partial fractions
- Limits, series expansion, Taylor series
- Assumptions / domain reasoning (positive, real, integer)
- Pattern matching / rewrite rules
- Pretty-printing of intermediate simplification steps

## Basics

```rust
use arael_sym::*;

sym! {
    let (x, y) = symbols!(x, y);

    println!("x + y = {}", x + y);            // x + y
    println!("x * y - 1 = {}", x * y - 1.0);  // x * y - 1
    println!("x^2 = {}", pow(x, 2.0));        // x^2
}
```

The `symbols!` macro expands each bare identifier to
`symbol("<name>")` and returns a tuple.

The `sym!` macro auto-inserts `.clone()` on variable reuse, eliminating ownership boilerplate.

Every expression has type `arael_sym::E` (`arael::sym::E` through arael), defined as `struct E(Rc<Expr>)`. Cloning is cheap (a reference-count bump) -- the `.clone()` calls `sym!` inserts don't duplicate the expression tree.

### Auto-simplification

All operations auto-simplify:

```rust
sym! {
    let (x, y) = symbols!(x, y);
    println!("{}", (x + y) / (x + y));  // 1
    println!("{}", x + 0.0);            // x
    println!("{}", x * 1.0);            // x
    println!("{}", x * 0.0);            // 0
    println!("{}", -(-x));              // x
    println!("{}", x - x);              // 0
    println!("{}", 3.0 * x + 2.0 * x);  // 5 * x
    println!("{}", x * x);              // x^2
}
```

## Derivatives

The library implements all standard calculus rules:

```rust
sym! {
    let x = symbol("x");

    // Power rule
    println!("d/dx(x^4) = {}", pow(x, 4.0).diff(x));
    // 4 * x^3

    // Product rule
    println!("d/dx(x*sin(x)) = {}", (x * sin(x)).diff(x));
    // x * cos(x) + sin(x)

    // Quotient rule
    println!("d/dx(sin(x)/x) = {}", (sin(x) / x).diff(x));
    // (x * cos(x) - sin(x)) / x^2

    // Chain rule
    println!("d/dx(exp(sin(x))) = {}", exp(sin(x)).diff(x));
    // cos(x) * exp(sin(x))

    // Nested chain rule
    let e = ln(sqrt(pow(x, 2.0) + 1.0));
    println!("d/dx(ln(sqrt(x^2+1))) = {}", e.diff(x));
    // x / sqrt(x^2 + 1)^2

    // General power
    println!("d/dx(x^x) = {}", pow(x, x).diff(x));
    // x^x * (ln(x) + 1)
}
```

### Trigonometric derivatives

```rust
sym! {
    let x = symbol("x");
    println!("d/dx(sin(x)) = {}", sin(x).diff(x));    // cos(x)
    println!("d/dx(cos(x)) = {}", cos(x).diff(x));    // -sin(x)
    println!("d/dx(tan(x)) = {}", tan(x).diff(x));    // 1 / cos(x)^2
    println!("d/dx(asin(x)) = {}", asin(x).diff(x));  // 1 / sqrt(-x^2 + 1)
    println!("d/dx(acos(x)) = {}", acos(x).diff(x));  // -1 / sqrt(-x^2 + 1)
    println!("d/dx(atan(x)) = {}", atan(x).diff(x));  // 1 / (x^2 + 1)
}
```

## Expansion and Collection

```rust
sym! {
    let (a, b, x, y) = symbols!(a, b, x, y);

    println!("{}", (x * (a + b)).expand());      // a * x + b * x
    println!("{}", pow(x + y, 2.0).expand());    // x^2 + 2 * x * y + y^2
    println!("{}", pow(x - y, 3.0).expand());    // x^3 - 3 * x^2 * y + 3 * x * y^2 - y^3
    println!("{}", (a * x + b * x).collect(x));  // x * (a + b)
}
```

## Evaluation and Substitution

```rust
use std::collections::HashMap;

sym! {
    let (x, y) = symbols!(x, y);
    let f = pow(x, 2.0) + 3.0 * x + 1.0;

    let vars = HashMap::from([("x", 2.0)]);
    println!("f(2) = {}", f.eval(&vars).unwrap()); // 11

    println!("f(y+1) = {}", f.subs(x, &(y + 1.0)));
    // (y + 1)^2 + 3 * (y + 1) + 1
}
```

Three substitution forms:

- `f.subs(x, &g)` replaces the variable `x` by `g`.
- `cse::replace(&f, &target, &g)` replaces every subexpression equal to
  `target`, without simplifying. A product target also matches inside a
  larger product by its factors. `cse::replace_many(&f, &[(t1, g1), (t2, g2)])`
  does several targets in one walk, matching whole nodes only.
- `f.substitute(&[(t1, g1)])` is the simplifying form: the result is
  rebuilt through the operators.

### Kinematics example

```rust
sym! {
    let (t, v0, a) = symbols!(t, v0, a);

    let s = 0.5 * a * pow(t, 2.0) + v0 * t;
    let v = s.diff(t);   // a * t + v0
    let acc = v.diff(t); // a

    println!("s(t) = {}", s);
    println!("v(t) = {}", v);
    println!("a(t) = {}", acc);
}
```

## Errors

`eval` (on `E`, `SymVec` and `SymMat`), the `FunctionBag` `add*` methods and `FunctionBag::call` fail with `SymError`:

| variant | when |
|---|---|
| `UnboundSymbol(name)` | `vars` does not bind a symbol of the expression |
| `SelectIndexNotInteger(value)` | a select index is NaN, infinite or fractional |
| `SelectIndexOutOfRange { value, arms }` | a select index is outside `0..arms` and there is no default arm |
| `NoEval(function)` | an extern function that runs only in generated code was evaluated |
| `NoDerivative { of, why }` | a derivative declared not to exist was evaluated |
| `Arity { function, expected, got }` | a bag function was called with the wrong number of arguments |
| `BadCall { function, message }` | a variadic built-in got the wrong argument shape, or an eval fn returned fewer partial derivatives than asked |
| `NotAFunction { source }` | a `FunctionBag::add*` method was given something that is not a function call |
| `Parse(ParseError)` | the text did not parse |

`parse` and `parse_with_functions` return `ParseError`, which carries the position in the text. `SymError` implements `From<ParseError>`, so one `?` covers a parse followed by an eval. Both implement `Display` and `std::error::Error`.

## Free Variables

```rust
sym! {
    let (x, y, z) = symbols!(x, y, z);
    let e = x * y + sin(z);
    println!("{:?}", e.free_vars()); // {"x", "y", "z"}
}
```

## Walking the Tree

An expression is a DAG: a shared subexpression is one node. `e.for_each_node(&mut |n| ...)` calls the closure on every node once, children before parents. `e.for_each_node_while(&mut |n| ...)` visits top-down, parents first, and descends into a node's children only when the closure returns `true`, so a walk can stop at a kind of node (the outermost `branch` of every path, say). `e.map_nodes(&mut |n| ...)` rebuilds the expression bottom-up; the closure returns the replacement node, or `None` to keep it, and the result is not simplified. `e.dag_size()` counts the unique nodes.

## Linear Algebra

```rust
sym! {
    let (x, y) = symbols!(x, y);
    let v = SymVec::new([x, y]);
    println!("v.v = {}", v.dot(&v));      // x^2 + y^2

    let m = SymMat::new(2, 2, [1.0, 2.0, 3.0, 4.0]);
    println!("M*v = {}", m * v);          // [x + 2 * y, 3 * x + 4 * y]
    println!("M^T = {}", m.transpose());  // [1, 3; 2, 4]

    let exprs = vec![x * y, pow(x, 2.0) + sin(y)];
    let j = jacobian(&exprs, &["x", "y"]);
    println!("J = {}", j);                // [y, x; 2 * x, cos(y)]
}
```

## Geometric Primitives

Fixed-shape symbolic vectors/matrices live in `arael_sym::geo`. They're used by `#[arael::model]` constraint bodies as the companions to the runtime `vect2f`/`vect3f`/`matrix2f`/`matrix3f` types -- the macro's body interpreter dispatches operators and methods through these.

| Symbolic         | Runtime companion        | Fields / shape                     |
| ---------------- | ------------------------ | ---------------------------------- |
| `vect2sym`       | `vect2f` / `vect2d`      | `.x .y`                            |
| `vect3sym`       | `vect3f` / `vect3d`      | `.x .y .z`                         |
| `matrix2sym`     | `matrix2f` / `matrix2d`  | `rows: [vect2sym; 2]`              |
| `matrix3sym`     | `matrix3f` / `matrix3d`  | `rows: [vect3sym; 3]`              |
| `vectsym`        | `vect<T, N>`             | `e: Vec<E>`, dims checked at use   |
| `matrixsym`      | `matrix<T, R, C>`        | `rows: Vec<vectsym>`               |
| `quaternsym`     | `quaternf` / `quaternd`  | `.t` (scalar) + `.v` (vect3sym)    |
| `transform3sym`  | `TransformParam` / `ScaledTransformParam` | `rot`, `t`, optional `scale`, lazy inverse |

### vect2sym / vect3sym

```rust
let v = vect2sym::new("v");      // v.x, v.y as symbols
let u = vect2sym::new("u");
let w = vect2sym::from_components(symbol("a"), symbol("b")); // from scalar exprs
let dot     = v.clone() * u.clone();   // E (scalar)
let scaled  = v.clone() * symbol("k"); // vect2sym
let perp    = v.clone().across();      // (-v.y, v.x)
let cross_z = v.cross(&u);             // E: v.x*u.y - v.y*u.x
let n2      = v.square();              // v.x*v.x + v.y*v.y
let n       = v.norm();                // sqrt(v.square())
let u_hat   = v.unit();                // v / v.norm()
```

`vect3sym` has the same surface (`from_components`, `square`, `norm`,
`unit`, division by a scalar) with a 3D cross product -- `a.cross(&b)` or
the `%` operator, mirroring the runtime `vect3` -- and adds
`.rotation_matrix()` (intrinsic ZYX Euler angles -> `matrix3sym`) plus
the usual dot / scaled / negate / add / sub.

`v[i]` is component `i` (0 is `x`) and a matrix's `m[i]` is row `i`, so
`m[i][j]` is an element, as on the runtime types.

Both `from_components` constructors are also available inside
`#[arael(constraint(...))]` bodies (`vect3sym::from_components(a, b, c)`)
for assembling a vector from scalar expressions -- e.g. the vee of a
skew-symmetric matrix.

### matrix2sym

```rust
let r = matrix2sym::rotation(symbol("a"));    // 2D rotation
let rs = matrix2sym::rotation_from_sincos(symbol("s"), symbol("c"));
let rt = r.transpose();                       // R(-a)
let v  = vect2sym::new("v");
let rv = r.clone() * v.clone();               // matrix * vec  -> vect2sym
let vr = v * r.clone();                       // vec * matrix = M^T v
let rr = r.clone() * rt;                      // matrix * matrix -> matrix2sym
let r0 = r.row(0);                            // row as vect2sym
let c1 = r.col(1);                            // column as vect2sym
let a  = r.get_rotation_angle();              // E: atan2(m10, m00)
let d  = r.det();                             // E
```

Constructors: `identity()`, `from_rows(r0, r1)`, `from_cols(c0, c1)`,
`from_elements(m00, m01, m10, m11)` (row-major). Matrices add, subtract,
negate, and scale by a scalar (`m * k`, `k * m`).

### matrix3sym

```rust
let m = matrix3sym::new("m");                 // 9 symbols
let mt = m.transpose();
let ea = m.get_euler_angles();                // -> vect3sym
let c  = m.col(1);                            // column as vect3sym
let r  = m.row(2);                            // row as vect3sym
let w  = m.get_rotation_vector_small();       // vee((M - M^T)/2):
                                              // sin(theta) * axis, the
                                              // rotation vector near identity
let mv = m.clone() * vect3sym::new("v");      // -> vect3sym
let vm = vect3sym::new("v") * m.clone();      // vec * matrix = M^T v
let mm = m.clone() * m.clone();               // -> matrix3sym
let d  = m.det();                             // E
```

Constructors: `identity()`, `from_rows/from_cols` (three vectors),
`from_elements` (nine scalars, row-major),
`rotation_from_euler_angles(&ea)` (intrinsic ZYX, same as
`ea.rotation_matrix()`), `rotation_from_axis_angle(&axis, phi)` (axis must
be unit length). Add / Sub / Neg / scalar Mul as for `matrix2sym`.

### quaternsym

```rust
let q = quaternsym::new("q");                 // q.t + q.v (vect3sym)
let r = quaternsym::from_axis_angle(&vect3sym::new("ax"), symbol("ang"));
let p = quaternsym::from_euler_angles(&vect3sym::new("ea"));
let h = q.clone() * r.clone();                // Hamilton product
let c = q.conj();                             // negated vector part
let v = q.rotate(&vect3sym::new("v"));        // q * (0, v) * q'
let m = q.rotation_matrix();                  // -> matrix3sym
let e = q.get_euler_angles();                 // continuous: safe_asin pitch
let d = q.dot(&r);                            // E
let n = q.norm();                             // E
let u = q.clone().unit();
```

Mirrors the runtime `quatern` surface for everything branch-free; Add /
Sub / Neg / scalar Mul as for the vectors, plus `identity()`. The branchy
runtime operations (`pow`, `log`, `exp`, `slerp`, `from_two_vectors`,
`get_axis_angle`) are deliberately absent: constraint expressions must
stay continuous. `get_euler_angles` uses `safe_asin` for
the pitch instead of the runtime's boundary branches.

### transform3sym

A rigid or similarity transform acting on a point as `s (R x) + t`
(`s = 1` when rigid):

```rust
let a = transform3sym::rigid(matrix3sym::new("ra"), vect3sym::new("ta"));
let b = transform3sym::scaled(matrix3sym::new("rb"), vect3sym::new("tb"), symbol("s"));
let x = vect3sym::new("x");
let y = a.clone() * x.clone();                 // ra * x + ta
let z = a.clone().inv() * x.clone();           // ra^T * (x - ta)
let ab = a.clone() * b.clone();                // composition: b first, then a
let (r, t, s) = ab.parts();                    // (ra * rb, ra * tb + ta, Some(s))
let p = a.transform(&x);                       // the named forms
let q = a.inverse_transform(&x);
let v = a.rotate(&x);                          // ra * x, never scaled
let w = a.inverse_rotate(&x);
```

`inv()` is lazy: it flips a flag, and an inverted value acts as
`R^T (x - t) / s` directly, the form a hand-written body has. Only
`compose` (and the part accessors `rotation_matrix`, `translation`,
`scale_factor` on an inverted value) materialize `R^T`, `-R^T t / s`,
`1 / s`. `inv().inv()` is the original at no cost.

### Use in constraint bodies

Inside `#[arael(constraint(..., { ... }))]` the body is interpreted (not compiled as Rust), so you write the *runtime* type names but the macro dispatches through the symbolic companions:

```rust
#[arael(constraint(hb, parent = lm, {
    // pose.gamma is a Param<f32>; lm.pos / pose.pos are Param<vect2f>.
    let world_angle = pose.gamma + frine.measured;
    let aligned = matrix2sym::rotation(world_angle).transpose()
                  * (lm.pos - pose.pos);
    [atan2(aligned.y, aligned.x) * frine.isigma]
}))]
```

You don't need `use arael::matrix::matrix2sym;` -- the macro matches `matrix2sym::rotation(...)` by path suffix, so any spelling that ends in `matrix2sym::rotation` works.

## Output Formatting / Code Generation

Any `E` renders five ways: `Display` for human reading, `to_latex()` for typeset output, `to_rust("f64")` / `to_rust("f32")` for generated Rust code (the scalar type controls the literals' suffixes), and `to_cpp` and `to_cubecl` for GPU kernels ([below](#code-for-gpu-kernels-c)). A power with a whole exponent is written as `powi`, which compiles to multiplications; any other as `powf`. Passing `""` omits the suffixes and lets literals infer from context; an `atan2` or `powf` whose first argument is a constant is then written as a call, `arael::utils::atan2(1.0, x)`, since rustc cannot call a method on an unsuffixed literal. For code targeting a generic `T: Float` scope -- where an unsuffixed literal cannot infer -- `to_rust_generic()` wraps every literal as `__c(<lit>)` and expects the caller to provide a conversion helper `__c` returning the scalar type.

```rust
sym! {
    let (x, y) = symbols!(x, y);
    // Rosenbrock: a benchmark function with shared subterms.
    let f = pow(1.0 - x, 2.0) + 100.0 * pow(y - x * x, 2.0);

    println!("Display:  {f}");
    println!("LaTeX:    {}", f.to_latex());
    println!("Rust f64: {}", f.to_rust("f64"));
}
```

Output:

```text
Display:  (-x + 1)^2 + 100 * (-x^2 + y)^2
LaTeX:    \left(-x + 1\right)^{2} + 100 \cdot \left(-x^{2} + y\right)^{2}
Rust f64: (-x + 1.0_f64).powi(2) + 100.0_f64 * (-x.powi(2) + y).powi(2)
```

### Code for GPU kernels (C++)

`to_cpp("f32")` / `to_cpp("f64")` prints an expression as C++ for a kernel of arael's own GPU runtime, written in the C++ subset CUDA, HIP and Metal share: `float` or `double`, every literal rounded to it, functions called by their overloaded names (`sin(x)`, `fabs(x)`, `log(x)`), whole powers up to 8 as products, a `branch` as `?:` (only the taken side is evaluated), and `with_wide` blocks computed in `double` and cast back. `to_cpp_with(scalar, map)` prints each symbol as `map(name)`, the value the kernel reads it from, and `cpp_body` runs `cse_scoped_wide` and prints the statements and then one expression per output:

```rust
use arael_sym::{cpp_body, sqrt, symbols};
let (x, y) = symbols!(x, y);
let r = sqrt(x.clone() * x.clone() + y.clone() * y.clone()) - 1.0;
let body = cpp_body(&[r.clone(), r.diff("x"), r.diff("y")], "f32").unwrap();
assert_eq!(body.stmts, "const float __x0 = sqrt(((x * x) + (y * y)));\nconst float __x1 = (1.0f / __x0);\n");
assert_eq!(body.outputs, ["(__x0 - 1.0f)", "(x * __x1)", "(y * __x1)"]);
```

After CSE every branch is an `if` that runs only the taken side, the names it binds declared before it, as with `cubecl_body` below.

`to_cpp_in(scalar, wide, map)` and `cpp_body_in` compute `with_wide` blocks in the C++ type `wide` instead of `double`, whatever the host's wide scalar: arael's kernels name theirs `W`, which is `double` or a two-float type. A literal of such a type prints as `ARAEL_WIDE(d, hi, lo)`, a macro the kernel defines: the value as a double literal, then its two-f32 split.

```rust
use arael_sym::{symbols, with_wide};
let (x,) = symbols!(x);
let e = with_wide(x * 0.1 - 1.0);
assert_eq!(e.to_cpp_in("f32", "W", &|s| Some(s.to_string())).unwrap(),
    "((float)((ARAEL_WIDE(0.1, 0.1f, (-1.4901161e-9f)) * ((W)x)) - ARAEL_WIDE(1.0, 1.0f, 0.0f)))");
```

`to_cpp_wide(wide, map)` computes the whole expression in the C++ type `wide`; the map gives values of that type.

arael's own external functions print as calls of their helpers in arael's kernel library (`EXTERN_CPP`): `rad_diff` as `arael_rad_diff(a, b)`, `rad_sum`, `safe_sqrt`, `epsilon_for`, `fast_atan` and `fast_atan2` likewise (the fast ones with `arael::utils`' folds, polynomial and constants), `exp_m1` as `expm1` and `ln_1p` as `log1p`.

A `select` on an index takes the arm the library's `arael_select_index(index, n)` names: an integer in `0..n`, -1 for an integer outside the arms (the default arm), -2 for a NaN, an infinity or a fraction. Where the Rust form panics (no integer; an integer outside the arms with no default) the kernel's values are NaN (`arael_nan_of`). Printed directly a select is a `?:` chain over the arms; after CSE it is a `switch` assigning the names declared before it:

```rust
use arael_sym::{cpp_body, select, symbols};
let (k, x) = symbols!(k, x);
let body = cpp_body(&[select(k, vec![x.clone() * 2.0, x * 3.0], None)], "f64").unwrap();
assert!(body.stmts.contains("switch (arael_select_index(k, 2u))"));
```

A function with a symbolic body (a `#[arael::function]` written over `E` or the typed values) prints inline. An external function with no helper, whose value is Rust code (a `#[arael::function]` with a numeric body), has no C++ form: an error naming it.

### Code for GPU kernels (CubeCL)

[CubeCL](https://github.com/tracel-ai/cubecl) is a Rust crate for GPU kernels: a function marked `#[cube]` is compiled, at its first launch, for CUDA, HIP or another of CubeCL's runtimes, and its body may use only the part of Rust CubeCL understands. `to_cubecl("f32")` / `to_cubecl("f64")` prints an expression as Rust that such a body accepts, as `to_rust` prints it for ordinary Rust. The scalar is concrete (every literal suffixed and rounded to it), functions are called as `f64::sin(x)`, whole powers up to 8 are products, and `with_wide` blocks compute in `f64` and cast back. Symbols print by their own names; `to_cubecl_with(scalar, map)` prints each as `map(name)` instead, the value the kernel reads it from.

A kernel body is usually several outputs sharing work, so the usual path is CSE first. `cubecl_body` runs `cse_scoped_wide` and prints the statements and then one expression per output, for the caller to place in its `#[cube]` function:

```rust
use arael_sym::{cubecl_body, sqrt, symbols};
let (x, y) = symbols!(x, y);
// a range residual and its two partials share the square root and its reciprocal
let r = sqrt(x.clone() * x.clone() + y.clone() * y.clone()) - 1.0;
let body = cubecl_body(&[r.clone(), r.diff("x"), r.diff("y")], "f32").unwrap();
assert_eq!(body.stmts, "let __x0 = f32::sqrt(((x * x) + (y * y)));\nlet __x1 = (1.0f32 / __x0);\n");
assert_eq!(body.outputs, ["(__x0 - 1.0f32)", "(x * __x1)", "(y * __x1)"]);
```

In a kernel that reads `x` and `y` from slices and writes the three values, that becomes:

```rust,ignore
#[cube(launch)]
fn range(xs: &[f32], ys: &[f32], out: &mut [f32]) {
    let i = ABSOLUTE_POS;
    let x = xs[i];
    let y = ys[i];
    let __x0 = f32::sqrt(((x * x) + (y * y)));   // body.stmts
    let __x1 = (1.0f32 / __x0);
    out[3 * i] = (__x0 - 1.0f32);                 // body.outputs
    out[3 * i + 1] = (x * __x1);
    out[3 * i + 2] = (y * __x1);
}
```

`Intermediate::to_cubecl` prints one statement of a CSE result the caller ran itself (`cse_scoped_wide`; plain `cse`'s list is not taken).

Branches: a `branch` printed directly is CubeCL's `select`, which evaluates both sides and returns the taken one: a NaN or an infinity on the other side does not reach the result, but its work is done.

```rust
use arael_sym::{branch, sqrt, symbols};
let (x,) = symbols!(x);
// sqrt(x) is computed for a negative x too (NaN), and discarded
let e = branch(x.clone(), sqrt(x), 0.0);
assert_eq!(e.to_cubecl("f32").unwrap(), "select(x >= 0.0f32, f32::sqrt(x), 0.0f32)");
```

After CSE every branch is an `if` that runs only the taken side, as `to_rust`'s does, the names it binds declared before it:

```rust
use arael_sym::{branch, cubecl_body, sqrt, symbols};
let (x,) = symbols!(x);
let body = cubecl_body(&[branch(x.clone(), sqrt(x), 0.0)], "f32").unwrap();
assert_eq!(body.stmts, "let mut __m0 = 0.0f32;\nif x >= 0.0f32 {\n__m0 = f32::sqrt(x);\n} else {\n__m0 = 0.0f32;\n}\n");
assert_eq!(body.outputs, ["__m0"]);
```

Outputs under one condition share one `if`, and work only the taken side needs is computed inside it -- a guarded residual and its derivative:

```rust
use arael_sym::{branch, cubecl_body, sqrt, symbols};
let (q, x, y) = symbols!(q, x, y);
let r = branch(q, sqrt(x) * y, 0.0);
let body = cubecl_body(&[r.clone(), r.diff("x")], "f64").unwrap();
assert_eq!(body.outputs, ["__m0", "__m1"]);
// let mut __m0 = 0.0f64;
// let mut __m1 = 0.0f64;
// if q >= 0.0f64 {
// let __x2 = f64::sqrt(x);
// __m0 = (y * __x2);
// __m1 = ((0.5f64 * y) / __x2);
// } else {
// __m0 = 0.0f64;
// __m1 = 0.0f64;
// }
```

`clamp` and `heaviside` are `select`s too. What has no CubeCL form is an error naming it: a `select` on an index, an external function (`#[arael::function]`, `fast_atan` and the other numeric helpers of `arael::utils`), and a wide scalar other than `f64`.

## Common Subexpression Elimination

`E::is_zero()` tests for the literal constant zero -- after `simplify`, a
structurally-zero expression (e.g. a derivative of a residual with respect
to a parameter it does not touch) is exactly that, and codegen uses the
test to elide dead derivative emission and block-accumulation calls.

`cse(&[expr0, expr1, ...])` walks a batch of expressions, finds subtrees that appear more than once across the batch, and factors them into named intermediates. Paired with `to_rust`, it produces generated code that computes the shared work once.

Continuing the Rosenbrock example, its value and its two partial derivatives share `y - x*x` and `1 - x`:

```rust
sym! {
    let (x, y) = symbols!(x, y);
    let f = pow(1.0 - x, 2.0) + 100.0 * pow(y - x * x, 2.0);

    let batch = [f, f.diff(x), f.diff(y)];
    let (intermediates, simplified) = cse(&batch);

    for (name, val) in &intermediates {
        println!("let {name} = {};", val.to_rust("f64"));
    }
    let names = ["f", "df_dx", "df_dy"];
    for (i, s) in simplified.iter().enumerate() {
        println!("let {} = {};", names[i], s.to_rust("f64"));
    }
}
```

Output:

```text
let __x1 = -x + 1.0_f64;
let __x0 = -x.powi(2) + y;
let f = __x1.powi(2) + 100.0_f64 * __x0.powi(2);
let df_dx = -400.0_f64 * (x * __x0) - 2.0_f64 * __x1;
let df_dy = 200.0_f64 * __x0;
```

`y - x*x` and `1 - x` each appear once, as `__x0` and `__x1`, rather than being recomputed at every use. CSE is applied automatically by `arael`'s constraint code-generation macro, where batches grow much larger.

### `cse_scoped`: CSE when the batch contains `select`

`select(i, a0, a1, ...)` picks one of several expressions by an integer at runtime (see Switching and Clamping below). The candidates `a0, a1, ...` are its arms, and only the chosen arm is evaluated. Plain `cse` does not know that: an expression that repeats inside the arms is hoisted above the `select` like any other, so it runs whether or not its arm is chosen. That is harmless for a few operations and wasteful when the arms are whole formulas, such as a robust loss kernel picked per solve.

`cse_scoped` is `cse` with two extra rules for `select` and `branch` (whose two sides are its arms):

- work used only inside arms stays inside the arm that uses it, so it runs only when that arm is chosen; work also used outside the switch is hoisted once and reused inside;
- every `select` on the same index, and every `branch` on the same condition, in the batch becomes one `match` or `if` that yields one value per switch, so expressions that switch together (a loss and its derivative, say) share their work inside the arm. A switch nested in an arm gets the same treatment inside that arm, which is how `multibranch` and `piecewise` become `if / else if / else` ladders.

A `match` with work inside it is a statement, not an expression, so `cse_scoped` returns `Vec<Intermediate>` instead of `(name, expr)` pairs: an `Intermediate` is a `Let` (`name`, `expr`) or a `Match`. `to_rust` / `to_rust_generic` render either as Rust; `as_let()` reads a plain `let`; `names()` lists what a statement defines and `free_vars()` what it reads, nested arms included. Everything else is as for `cse`, and a batch without `select` gives the same intermediates.

Example: a robust loss picked by `k` from three kernels, and its weight `rho'(s)`. Both select on `k`, so they come out as one `match`. Inside the Huber arm the loss's and the weight's `branch` on `k2 - s` fuse into one `if`, with the square root on its else side only; the Cauchy reciprocal sits inside the Cauchy arm only:

```rust
sym! {
    let (k, s, k2) = symbols!(k, s, k2);
    let rho = select(k, vec![
        s,                       // k = 0: plain least squares
        loss_huber(s, k2),       // k = 1
        loss_cauchy(s, k2),      // k = 2
    ], None);                    // no default: any other k panics
    let w = rho.diff(s);
    let (intermediates, simplified) = cse_scoped(&[rho, w]);
    for stmt in &intermediates {
        println!("{}", stmt.to_rust("f64"));
    }
    println!("{} {}", simplified[0], simplified[1]);
}
```

```text
let (__m0, __m1) = { let __sel = k.select_index(); match __sel {
    0 => (s, 1.0_f64),
    1 => { let __x2 = k2 - s;
           let (__m3, __m4) = if __x2 >= 0.0 { (s, 1.0_f64) }
               else { let __x5 = (k2 * s).sqrt(); (-k2 + 2.0_f64 * __x5, k2 / __x5) };
           (__m3, __m4) },
    2 => { let __x6 = s / k2; (k2 * arael::utils::ln_1p(__x6), 1.0_f64 / (__x6 + 1.0_f64)) },
    _ => panic!("select index {} out of range 0..3", __sel) } };
__m0 __m1
```

(Line breaks added; the statement is emitted on one line.) `.select_index()` converts the index to the integer the `match` switches on; arael provides it as a trait on integer, `bool` and float values, and generated code needs it in scope. `branch` gets the same treatment, as the Huber arm shows: its two sides are scopes, and every `branch` on one condition in the batch fuses into one `if`. Under plain `cse` the Huber square root would be hoisted above the `if` and computed for inliers too.

## Custom Functions

The library can build named function nodes (`Expr::Func`) that carry a body, formal parameters, and a behavioural kind. Use these when you want a function that participates in differentiation and code generation but stays distinct in the expression tree (e.g., to avoid CSE across the call boundary, or to call out to an extern Rust function at eval time).

Three families exist, picked based on how derivatives and numeric eval are produced:

| constructor                | body for diff / codegen | numeric eval                      | per-arg derivs |
| -------------------------- | ----------------------- | --------------------------------- | -------------- |
| `simple_func1` / `2` / `func`     | symbolic body inlined  | inlined body                      | auto-diffed    |
| `simple_func1_derivs` / `2_derivs` / `_derivs` | symbolic body inlined | inlined body | explicit       |
| `extern_func1` / `2` / `func`     | (none -- external)      | `eval_fn: fn(&[f64]) -> f64`      | explicit       |

Each constructor returns a *closure* that, when applied to actual argument expressions, produces an `Expr::Func` E.

### Symbolic with auto-diff

```rust
sym! {
    let (x, y) = symbols!(x, y);
    let sq = simple_func1("sq", |t| t * t);
    let f = sq(x) + sq(y);
    println!("f = {}", f);                  // sq(x) + sq(y)
    println!("df/dx = {}", f.diff(x));      // 2 * x
}
```

The body lambda runs once with placeholder symbols to capture the body expression; auto-differentiation operates on that body when the resulting Func is differentiated.

### Symbolic with explicit derivatives

When auto-diff would yield brittle or expensive derivatives, supply them explicitly:

```rust
sym! {
    let x = symbol("x");
    let safe_sq = simple_func1_derivs(
        "safe_sq",
        |t| t * t,
        |t| [2.0 * t],   // d/dt
    );
    let f = safe_sq(x);
    println!("df/dx = {}", f.diff(x));      // 2 * x
}
```

The arael-sym built-ins `safe_sqrt`, `safe_atan2`, `safe_asin`, `safe_acos`, `rad_diff`, and `rad_sum` are themselves built using these `simple_func*_derivs` / `extern_func*` constructors -- their source is a useful reference for non-trivial derivative wiring.

### Extern (call out to a Rust function at eval)

When the body is implemented natively (not as a symbolic expression), use `extern_func1/2/func`. The function is generated as a normal Rust call (`call_path(args...)`) by `to_rust(float_type)` codegen, and uses `eval_fn` for numeric evaluation.

```rust
sym! {
    // lerp(a, b, t) = a*(1-t) + b*t. Eval calls `my_crate::lerp`
    // at runtime; diff uses the supplied per-arg derivatives;
    // codegen emits `my_crate::lerp(a, b, t)`.
    let lerp = extern_func(
        "lerp", 3, "my_crate::lerp",
        // [d/da, d/db, d/dt] for lerp(a, b, t):
        |args| {
            let a = args[0].clone();
            let b = args[1].clone();
            let t = args[2].clone();
            vec![1.0 - t, t, b - a]
        },
        |args: &[f64]| args[0] * (1.0 - args[2]) + args[1] * args[2],
    );

    let (x, y, t) = symbols!(x, y, t);
    let e = lerp(vec![x, y, t]);
    println!("{e}");                   // lerp(x, y, t)
    println!("d/dx = {}", e.diff(x));  // 1 - t
    println!("d/dt = {}", e.diff(t));  // y - x
}
```

### Extern functions with numeric derivatives: `extern_func_numeric_derivs`

`extern_func_numeric_derivs(name, arity, call_path, context_arg, eval_fn)`
creates an extern function whose Rust eval returns the value and its
first partial derivatives by each argument together, `(f64, [f64; N])`. Only
first derivatives exist, by design: a partial has no derivative of its
own. Like `extern_func` it returns a builder. The value it builds differentiates into partials read from
the same call, which CSE then shares, so one call serves a residual
and its Jacobian. Codegen writes `call_path(args..., read)`, the
trailing `read` telling the eval fn whether the partials will be used;
`with_partials_read(&e, read)` sets it, which code generators do per
emitted batch. With `context_arg` the first argument is a Rust value
the eval fn takes before the numbers, written into the call as it is
and given no partial. `eval_fn` takes the arguments as `&[f64]` and
returns the value and the partials; `None` when the function runs
only in generated code. `partial_of(&value, i)` is the i-th partial of
such a value.

```rust
use arael_sym::*;
fn sq(args: &[f64]) -> (f64, Vec<f64>) { (args[0] * args[0], vec![2.0 * args[0]]) }
let f = extern_func_numeric_derivs("sq", 1, "sq_eval", false, Some(sq));
let e = f(vec![symbol("x")]);
println!("{}", e.to_rust("f64"));            // sq_eval(x, true).0
println!("{}", e.diff("x").to_rust("f64"));  // sq_eval(x, true).1[0]
```

`no_derivative(of, why)` is the derivative that does not exist: give it
as a deriv of an extern function that has none; differentiating a
partial of a numeric-derivs function yields it too. Eval returns
`Err`, `to_rust` writes `compile_error!`, and it prints as
`<no derivative of f: why>`.

### `FuncKind`: the underlying enum

Every `Expr::Func` carries one `FuncKind` variant:

- `FuncKind::Symbolic { body }` -- the simplest case; the body is auto-differentiated and inlined for evaluation and codegen.
- `FuncKind::SymbolicDerivs { body, derivs }` -- body for evaluation/codegen, explicit per-argument derivatives.
- `FuncKind::Extern { derivs, eval_fn, call_path }` -- explicit derivatives, native eval function, codegen emits `call_path(args...)`.
- `FuncKind::ExternNumericDerivs { call_path, partials_read, context_arg, eval_fn }` -- the eval fn's whole result, value and partials; codegen emits `call_path(args..., partials_read)`.
- `FuncKind::ExternOutput { index }` -- one output of that result, its single argument: 0 the value, `1 + i` the partial by argument `i`.
- `FuncKind::NoDerivative { of, why }` -- the derivative that does not exist.

You can construct `Expr::Func` values directly via `FuncKind` if you need to bypass the constructors above; usually the constructors are easier.

### Replacing functions in an expression

`e.replace_function(name, &|args| ...)` returns the expression with
every occurrence of the named function rebuilt by the closure from its
(already-transformed) arguments, recursing through the whole tree.
Built-in nodes match by their conventional name (`"sin"`, `"atan2"`,
`"pow"`, ... -- the names in `FUNCTIONS`), `Expr::Func` nodes by their
`name`; operators are not addressable.

```rust
sym! {
    let f = sin(atan2(y, x));
    let g = f.replace_function("atan2", &|args| fast_atan2(args[0].clone(), args[1].clone()));
    // sin(fast_atan2(y, x))
}
```

### `fast_atan` / `fast_atan2`

Approximate arctangents (max error < 1e-6 radians), the cheap
alternative when the residual tolerates it -- e.g. bearing residuals
in a localization pipeline. Codegen emits `arael::utils::fast_atan` /
`fast_atan2`, eval runs the same polynomial, and the derivatives are
the exact rational forms. Usable directly in constraint bodies by
name; the `#[arael(root, fast_atan)]` macro keyword rewrites every
plain `atan`/`atan2` in a model onto them via `replace_function`.

## Precision: `with_wide`

`with_wide(x)` is `x` computed in a wide scalar whatever the scalar of the
code around it. The wide scalar is f64 by default; a code generator names
another through `cse_scoped_wide` (the arael macro takes it from the root's
`wide = <type>` keyword), a type implementing `arael::utils::Wide<T>` over
the surrounding scalar `T`, such as arael's `df32`, two f32s for a target
without f64. The generated code reads the symbols inside
through `<H as arael::utils::Wide<_>>::widen`, evaluates everything inside
in `H`, and narrows the result back through `arael::utils::narrow`. The
derivative is the derivative of `x` in the surrounding scalar, the scope
dropped: `with_wide` widens a value, not the Jacobian. In f64 code with the
f64 wide scalar it is the identity, and the simplifier removes it around a
symbol, a constant expression, or inside another `with_wide`.

`strip_with_wide(e)` is `e` with every scope removed. A generator for code
whose scalar is the wide scalar strips the scopes before the CSE, so the
wrapped expressions share subexpressions with the code around them; the
arael macro does on a root whose scalar is its wide scalar (an f64 root).

```rust,ignore
// A residual whose intermediates are thousands of times its own size:
// in f32 the predicted pixel rounds at f * eps_f32, about 6e-5 px at a
// focal length of 1000, and the gradient's sums no longer cancel.
[with_wide(f * d * px - obs_x), with_wide(f * d * py - obs_y)]
```

The scope is opaque to common subexpression elimination. Nothing inside is
hoisted out, even a subexpression the plain part of the body also uses: an
f32 copy of it is what the scope exists to avoid, so the inside is computed
again in the wide scalar. Every `with_wide` of one scope level fuses into
one wide block that shares the work between them (`cse_scoped` emits it as
`let (__w0, __w1) = { ... };`), and a scope inside a `branch` or `select`
arm belongs to that arm. The cost is one wide evaluation of the wrapped
expressions per residual, also where the wide scalar is the code's own:
strip the scopes there (`strip_with_wide`). Literals inside a block are written in the wide
scalar: suffixed for `f32` / `f64`, through
`arael::utils::WideScalar::from_f64` for any other type. `to_rust` on an
expression that still holds a scope writes it inline, in f64.

A bare symbol inside a scope is a value of the surrounding scalar, read
widened. `wide(symbol)` marks a leaf that is already in the wide scalar: a
value a model keeps there next to its rounded copy, such as a cached
rotation. Code generators put these in with `cse::substitute_in_with_wide`,
which rewrites inside scopes only, after differentiation (a derivative
drops the scope and reads the rounded copy). The result is narrowed to the
type of the first bare symbol of the scope in name order, and to f32 when the
scope holds `wide` leaves and constants alone. `wide` is not a parsed built-in.

`narrowed(symbol)` is such a leaf read rounded to the surrounding scalar.
`cse::round_wide_values(e)` rounds the `wide` leaves outside a scope: a sum
with one as a term becomes a `with_wide`, so it is rounded once, and any other
becomes `narrowed`. The arael macro reads the fields an f32 model keeps in its
wide scalar this way in the derivatives; a residual that reads one is a
`with_wide` as a whole.

```rust
use arael_sym::{cse::round_wide_values, symbols, wide};
let (far, origin, gain) = symbols!(far, origin, gain);
let e = (wide(far.clone()) - wide(origin)) * gain * wide(far);
assert_eq!(round_wide_values(&e).to_string(),
    "gain * with_wide(wide(far) - wide(origin)) * narrowed(far)");
```

## Switching and Clamping: `heaviside`, `clamp`, `branch`, `multibranch`, `piecewise`, `select`, `min`, `max`, `sign`

### `heaviside(x)`

The Heaviside step function: 0 for `x < 0`, 1 for `x >= 0`, and 0 for NaN (interpreted eval and compiled code agree on this). Auto-differentiates to 0 everywhere -- the true derivative is a Dirac delta, whose applications in numeric calculations are limited, so we drop it. `H` is a parser-level alias: `parse("H(x)")` is the same as `parse("heaviside(x)")`.

### `branch(q, a, b)`

Selects between two subexpressions on the sign of a third: `branch(q, a, b) = q >= 0 ? a : b`, with the same `>= 0` / NaN sense as `heaviside` (a NaN condition selects `b`). It compiles to `if q >= 0.0 { a } else { b }` and interprets the same way, so only the taken side is evaluated -- the untaken arm may be undefined (a division by zero, a `ln` of a negative) without poisoning the result. Differentiation selects the taken side's derivative: `d/dvar branch(q, a, b) = branch(q, d a/dvar, d b/dvar)`. The switch `q` contributes nothing (the jump at `q = 0` is dropped, as with `heaviside`), so `branch` gives a piecewise residual the correct one-sided gradient with no spurious boundary term. Use it for asymmetric penalties, one-sided barriers, or guarding an inner computation valid on only one side of a condition. A branch whose two sides simplify to the same expression is that expression: the derivative of a guarded residual with respect to a parameter it does not touch, `branch(q, 0, 0)`, simplifies to `0`.

### `multibranch(q0, a0, q1, a1, ..., default)`

A condition chain: `a0` if `q0 >= 0`, else `a1` if `q1 >= 0`, and so on, else `default`. It is nested `branch`es (`branch(q0, a0, branch(q1, a1, default))`), so it evaluates only the taken arm, differentiates to the taken arm's derivative, and a NaN condition falls through to the next. The Rust constructor takes the pairs, `multibranch(vec![(q0, a0), (q1, a1)], default)`; Display shows the nested `branch` form, as for `min` and `max`. Under `cse_scoped` the chain emits as an `if / else if / else` ladder.

### `piecewise(x, a0, b0, a1, b1, ..., an)`

The piecewise function of one variable, written as one reads its definition: `a0` for `x <= b0`, then `a1` for `x <= b1`, and so on, `an` above the last break. Breaks ascending. The Rust constructor takes the arms and breaks as two lists, `piecewise(x, vec![a0, a1, a2], vec![b0, b1])`, one more arm than breaks (a mismatch panics naming both counts). It is `multibranch` with the conditions `b - x`, so the break belongs to the lower arm, a NaN `x` takes the last arm, and only the taken arm runs. Huber on the squared norm is `piecewise(s, vec![s, 2 * sqrt(k2 * s) - k2], vec![k2])`.

### `select(i, a0, a1, ...)`, `select_or(i, a0, ..., default)`

An N-way switch on an integer index: `select(i, a0, a1, ...)` is `a0` for `i = 0`, `a1` for `i = 1`, and so on. Any other value takes the default when there is one (`select_or`, default last) and otherwise panics in generated code and errors in `eval`. The index must be an integer value: integer and `bool` fields convert exactly, a float index that is NaN or has a fraction panics rather than silently taking arm 0. It compiles to a `match`, so only the taken arm is evaluated, and differentiation selects the taken arm's derivative, the index contributing nothing, as with `branch`. In Rust the constructor is `select(index, arms, default)` with `arms: Vec<E>` and `default: Option<E>`; the parser accepts both spellings above. Use it where a body has to pick one of several formulas at runtime, such as a robust loss chosen per solve (`loss_select`). `cse_scoped` (see Common Subexpression Elimination above) keeps each arm's work inside the arm. A `select_or` whose arms and default all simplify to the same expression is that expression; a `select` without a default keeps the switch, since an index past its arms must still panic.

`select_value(index, arms, default)` is `select` over values made of scalars: vectors, matrices, quaternions, and tuples or arrays of those (the `Select` trait). Each scalar component is its own `select` on `index`, and `cse_scoped` emits the selects on one index as one `match`. `IntoSelect` converts a number to `E` and leaves the sym types as they are, element by element through tuples and arrays.

```rust
use arael_sym::{select_value, symbol, vect2sym, IntoSelect};
let k = symbol("k");
let arms = vec![(vect2sym::new("a"), 1.0).into_select(), (vect2sym::new("b"), 2.0).into_select()];
let (p, w) = select_value(k, arms, None);
assert_eq!(format!("{}", p.y), "select(k, a.y, b.y)");
assert_eq!(format!("{}", w), "select(k, 1, 2)");
```

### `min(a, b)`, `max(a, b)`, `sign(x)`

`min` and `max` return the smaller and larger of two arguments. They are built on `branch` (`min(a, b) = branch(b - a, a, b)`, `max(a, b) = branch(a - b, a, b)`), so they are differentiable away from the kink -- the derivative is the taken side's. At a tie (`a == b`) both return `a` and use `a`'s derivative.

`sign(x)` is `-1` for `x < 0`, `0` at `x == 0`, and `+1` for `x > 0`. It is built on `heaviside` (`sign(x) = heaviside(x) - heaviside(-x)`), so its derivative is 0 everywhere -- the jumps are dropped, as with `heaviside`.

All three accept `impl Into<E>`, so bare numeric arguments compose: `max(x, 0.0)` is a one-sided ramp.

### `clamp(value, lo, hi)`

Clamps the value to `[lo, hi]` for numeric evaluation. Differentiation passes through as if clamp were the identity on `value`: `d/dvar clamp(v, lo, hi)` is `v.diff(var)`, independent of the bounds. This makes clamp useful for *bounding the input* of an inner function whose math is undefined or numerically unstable outside `[lo, hi]`, without the derivative flattening to zero at the boundary.

```rust
sym! {
    let x = symbol("x");
    let safe = asin(clamp(x, -1.0, 1.0));
    println!("{}", safe);                   // asin(clamp(x, -1, 1))
    println!("d/dx = {}", safe.diff(x));    // 1 / sqrt(-clamp(x, -1, 1)^2 + 1)
}
```

The catch: at `|x| >= 1`, `clamp(x, -1, 1) = +/-1`, so `asin`'s derivative `1 / sqrt(1 - x^2)` becomes `1 / sqrt(0)` -- numerically NaN or infinite. The pass-through derivative is the right choice for inputs strictly inside `[lo, hi]`, but it doesn't tame a singularity at the boundary. When the inner function has one (as `asin` does at `|x| = 1`), the standard fix is to replace the auto-diffed derivative with an epsilon-regularised explicit derivative via `simple_func1_derivs`, as the next subsection shows.

### Example: building `safe_asin` from scratch

The arael-sym built-in `safe_asin` combines `clamp` for the body with an `epsilon`-regularised derivative supplied via `simple_func1_derivs`:

```rust
sym! {
    let x = symbol("x");
    let safe_asin = simple_func1_derivs(
        "safe_asin",
        // Body: clamp the input, then asin. Used for both numeric
        // evaluation and codegen.
        |x| asin(clamp(x, -1.0, 1.0)),
        // Derivative: 1 / sqrt(1 - xc^2 + eps^2), where `xc` is `x`
        // clamped to [-1, 1] so `1 - xc^2` stays non-negative for
        // any input (an unclamped `1 - x*x` at |x| > 1 goes
        // negative, sqrt NaNs, and the eps^2 term can't recover
        // it). The `identity` guard around `1 - xc^2` prevents the
        // simplifier from reordering the subtraction relative to
        // `+eps^2`, which would otherwise cancel in floating point
        // near |x| = 1. `epsilon_for(xc)` is machine epsilon anchored
        // to the TYPE of `xc` (see below).
        |x| {
            let xc = clamp(x, -1.0, 1.0);
            let e = epsilon_for(xc.clone());
            [1.0 / sqrt(identity(1.0 - xc.clone() * xc) + e.clone() * e)]
        },
    );
    let f = safe_asin(x);
    println!("{}",       f);             // safe_asin(x)
    println!("d/dx = {}", f.diff(x));    // uses epsilon_for(clamp(x, -1, 1)) as the guard
}
```

Why explicit derivatives? Auto-differentiating `asin(clamp(x, -1, 1))` would produce `(d/dx clamp) / sqrt(1 - clamp(x, -1, 1)^2)`, which still diverges at the boundary because `clamp`'s derivative is the identity. The regularised version replaces `sqrt(1 - x^2)` with `sqrt(1 - clamp(x, -1, 1)^2 + eps^2)` (clamp on both the body and the derivative input) and uses `identity` to defend the subtraction from simplifier reordering.

Why `epsilon_for(xc)` and not the nullary `epsilon()`? The constant machine epsilon is precision-DEPENDENT (`f32::EPSILON` != `f64::EPSILON`). In type-inferred codegen (unsuffixed literals, one body for both f32 and f64), `epsilon()` folds to a single literal and bakes in the f64 value -- an f32 constraint then gets a guard ~1e18x too small. `epsilon_for(anchor)` instead emits `arael::utils::epsilon_for(anchor)`, whose type parameter is inferred from a nearby concrete value (here `xc`, a field-typed expression), so f32 code gets `f32::EPSILON` and f64 code `f64::EPSILON`. Its symbolic eval is `f64::EPSILON` and its derivative w.r.t. the anchor is 0.

`epsilon_for` is a registered builtin, so you can call it directly in a constraint body (or in `parse`) to write your own precision-safe guard, e.g. `1 / sqrt(1 - x*x + epsilon_for(x)^2)` -- anchor it to a parameter or field so it picks up the model's precision.

The same pattern -- `simple_func*_derivs` plus `clamp` and/or `epsilon_for`-regularisation in the derivative -- is how `safe_acos`, `safe_sqrt`, `safe_atan2`, and similar are implemented.

## Robust loss kernels

`loss_huber`, `loss_soft_l1`, `loss_cauchy`, `loss_geman_mcclure`, and `loss_tukey` take the squared residual norm `s = |r|^2` and return the robustified cost that replaces it. The scale (`k2`, `c2`) is SQUARED, in the same chi-square units as `s` -- the units inlier thresholds are naturally quoted in (a chi-square quantile such as 7.815 goes in unchanged). All five equal `s` near zero, so an inlier is left as plain least squares, and their weight `rho'(s)` is what a solver multiplies the block's gradient and Hessian by.

| Kernel | `rho(s)` | Weight `rho'(s)` | Behaviour |
|---|---|---|---|
| `loss_huber(s, k2)` | `s` if `s <= k2`, else `2*sqrt(k2*s) - k2` | `1`, then `sqrt(k2/s)` | convex, never rejects, kink at the knee |
| `loss_soft_l1(s, k2)` | `2*k2*(sqrt(1 + s/k2) - 1)` | `1/sqrt(1 + s/k2)` | convex, never rejects, smooth |
| `loss_cauchy(s, c2)` | `c2 * ln(1 + s/c2)` | `c2/(c2 + s)` | smooth, redescends slowly |
| `loss_geman_mcclure(s, c2)` | `c2*s/(c2 + s)`, saturating at `c2` | `(c2/(c2 + s))^2` | smooth, redescends fast: a gross outlier's cost is capped and its weight falls toward zero |
| `loss_tukey(s, c2)` | `(c2/3)(1 - (1 - s/c2)^3)`, capped at `c2/3` | `(1 - s/c2)^2`, then `0` | rejects `s >= c2` outright |

They are composed from `branch`, `sqrt`, and `ln_1p`, so they differentiate, CSE, and generate code with no special handling. Each cost keeps its precision for `s` far below the scale: Cauchy goes through `ln_1p`, and soft-L1 and Tukey are computed in forms without the cancellation in `sqrt(1 + s/k2) - 1` and `1 - (1 - s/c2)^3`, with their derivatives given in closed form.

`loss_select(kind, s, k2)` picks one of them by an integer at runtime: `0` none (`rho = s`), `1` Huber, `2` soft-L1, `3` Cauchy, `4` Geman-McClure, `5` Tukey, the table's order of increasing aggressiveness. Any other `kind` panics. It is a `select` over the kernels, so only the taken one is evaluated and `cse_scoped` keeps each kernel's work inside its arm (the CSE section shows the emitted shape); a hand-written `select` compiles only the kernels it lists.

```rust
let s = symbol("s");
let rho = loss_huber(s.clone(), constant(2.25)); // k2 = 2.25 (norm-axis 1.5)
let w = rho.diff("s");                   // the weight, sqrt(k2/s) past the knot
```

## Parsing

`parse(input)` reads an expression in standard infix notation: arithmetic, parentheses, function calls, the `^` operator for power, and the named constants `pi` and `e`. Numeric literals accept an optional scientific exponent (`1e-12`, `2.5E+2`). Anything else becomes a free symbol.

```rust
let e: E = "x^2 + 3*x + 1".parse().unwrap();
let f = parse("sqrt(atan2(y, x) + pi)").unwrap();
let g = parse("exp(sin(x)) * cos(x)").unwrap();
println!("d/dx = {}", g.diff("x")); // cos(x)^2 * exp(sin(x)) - exp(sin(x)) * sin(x)
```

<!-- Keep this list in sync with FUNCTIONS in arael-sym/src/lib.rs and the parse() doc in arael-sym/src/parse.rs. -->
Built-in functions recognised: `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `sinh`, `cosh`, `tanh`, `exp`, `exp_m1`, `ln`, `ln_1p`, `log2`, `log10`, `sqrt`, `abs`, `heaviside` (alias `H`), `sign`, `identity`, `cached`, `with_wide`, `safe_sqrt`, `safe_asin`, `safe_acos`, `epsilon_for`, `fast_atan`, `atan2`, `pow`, `safe_atan2`, `fast_atan2`, `rad_diff`, `rad_sum`, `min`, `max`, `loss_geman_mcclure`, `loss_cauchy`, `loss_huber`, `loss_tukey`, `loss_soft_l1`, `clamp`, `branch`, `loss_select`, `select`, `select_or`, `multibranch`, `piecewise`. The same list is `FUNCTIONS`, enumerable at runtime via `function_names()`.

`function_by_name(name)` looks a built-in up by name and returns a `FunctionRef`: `Unary`, `Binary` or `Ternary` holding the function, or `Variadic` for the functions that take a variable number of arguments, which check the count themselves and report a bad call as an error string. `FUNCTIONS` is the table behind it.

### User-defined functions: `parse_with_functions` + `FunctionBag`

The plain `parse` only knows the built-in function set. To recognise additional functions defined at runtime, pass a `FunctionBag` to `parse_with_functions`:

```rust
let mut bag = FunctionBag::new();
bag.add1(simple_func1("sq", |t| t.clone() * t)).unwrap();

let e = parse_with_functions("sq(3) + 1", &bag).unwrap();
assert_eq!(e.eval(&HashMap::new()).unwrap(), 10.0);
```

The parser checks the bag first then falls back to built-ins, so:
- An empty `FunctionBag` behaves exactly like plain `parse` (built-ins always available).
- Adding a name that matches a built-in shadows it for the duration of the parse.
- `parse(s)` is shorthand for `parse_with_functions(s, &FunctionBag::new())`.

Ways to register a function in the bag:

```rust
// add1 / add2: pass the closure returned by simple_func1 / simple_func2
//              (or extern_func1 / extern_func2). The bag invokes it
//              once with placeholder symbols to extract name, params,
//              and kind.
bag.add1(simple_func1("sq", |t| t.clone() * t)).unwrap();
bag.add2(simple_func2("hypot",
    |a, b| sqrt(a.clone() * a + b.clone() * b))).unwrap();

// add_n: n-ary closure. Takes `Vec<E>`, matching the shape of
//        `simple_func` / `simple_func_derivs` / `extern_func`. No
//        upper arity bound.
bag.add_n(4, simple_func("blend", 4, |args: Vec<E>|
    args[0].clone() + args[1].clone() + args[2].clone() + args[3].clone()
)).unwrap();

// add: register an already-formed Expr::Func E directly (e.g. after
//      pre-applying a constructor to placeholder symbols).
let cube = simple_func1("cube", |t| t.clone() * t.clone() * t)(symbol("x"));
bag.add(cube).unwrap();

// add_symbolic: explicit name + parameter list + body. Use when the
//               body is an already-built E (e.g. from parse).
bag.add_symbolic("doublex", vec!["x".into()], parse("2*x").unwrap());
```

For escape-hatch cases there's also `add_with_kind(name, params, FuncKind)` that takes the parts directly.

Plus `remove(name) -> bool`, `contains(name)`, `names() -> Vec<String>`, `entries() -> impl Iterator<Item=(&str, usize)>` for management, and `get_info(name) -> Option<(&[String], &FuncKind)>` for read-only inspection.

#### Parameter shadowing

Formal parameters always shadow outer variables of the same name during the function body's evaluation. This is what you want for an interactive REPL: defining `sq(x) = x*x` after `x = 5` should still yield 9 when you call `sq(3)`, not 25.

```rust
use std::collections::HashMap;

let mut bag = FunctionBag::new();
bag.add_symbolic("sq", vec!["x".into()], parse("x*x").unwrap());
let e = parse_with_functions("sq(3)", &bag).unwrap();
let vars = HashMap::from([("x", 5.0)]);
assert_eq!(e.eval(&vars).unwrap(), 9.0); // 3*3, not 5*5
```

See [`examples/calc_demo.rs`](https://github.com/harakas/arael/blob/master/examples/calc_demo.rs) for a complete bc-style REPL built on `FunctionBag` + `parse_with_functions`, with readline-style history.
