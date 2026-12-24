use std::fmt;
use super::{Expr, E};

// Operator precedence for minimal parenthesization
fn precedence(e: &Expr) -> u8 {
    match e {
        Expr::Add(..) | Expr::Sub(..) => 1,
        Expr::Mul(..) | Expr::Div(..) => 2,
        Expr::Neg(..) => 3,
        Expr::Pow(..) => 4,
        _ => 10, // atoms and functions
    }
}

fn fmt_child(f: &mut fmt::Formatter<'_>, child: &Expr, parent_prec: u8, right_assoc: bool) -> fmt::Result {
    let child_prec = precedence(child);
    let needs_parens = if right_assoc {
        child_prec < parent_prec || (child_prec == parent_prec && parent_prec <= 2)
    } else {
        child_prec < parent_prec
    };
    if needs_parens {
        write!(f, "(")?;
        fmt::Display::fmt(child, f)?;
        write!(f, ")")
    } else {
        fmt::Display::fmt(child, f)
    }
}

fn fmt_unary(f: &mut fmt::Formatter<'_>, name: &str, arg: &Expr) -> fmt::Result {
    write!(f, "{name}(")?;
    fmt::Display::fmt(arg, f)?;
    write!(f, ")")
}

fn fmt_binary_fn(f: &mut fmt::Formatter<'_>, name: &str, a: &Expr, b: &Expr) -> fmt::Result {
    write!(f, "{name}(")?;
    fmt::Display::fmt(a, f)?;
    write!(f, ", ")?;
    fmt::Display::fmt(b, f)?;
    write!(f, ")")
}

/// Human-readable constant: integer-valued floats print without a
/// decimal point (Display and LaTeX).
fn fmt_const(f: &mut fmt::Formatter<'_>, v: f64) -> fmt::Result {
    match crate::as_exact_int(v) {
        Some(i) => write!(f, "{i}"),
        None => write!(f, "{v}"),
    }
}

/// Rust-source constant: always a FLOAT literal (integer-valued floats
/// get a trailing `.0` so they cannot parse as integer literals), with
/// the float-type suffix when one is requested. An empty `ft` emits an
/// unsuffixed literal for type-inferred contexts (macro-generated code).
/// Sentinel `float_type` selecting [`Expr::to_rust_generic`]'s literal
/// wrapping; never a valid Rust type suffix.
const GENERIC_FT: &str = "@generic";

/// `__c(<lit>)`: a literal routed through the caller's generic conversion
/// helper. The literal itself is emitted unsuffixed (f64 by inference of
/// the helper's argument).
fn push_wrapped_literal(buf: &mut String, v: f64) {
    buf.push_str("__c(");
    buf.push_str(&rust_float_literal(v, ""));
    buf.push(')');
}

/// Whether `e` is emitted as an unsuffixed literal: the type-inferred
/// context writes every symbol-free subtree that way. rustc cannot call a
/// method such as `atan2` on one (an ambiguous numeric type), so a
/// two-argument call whose receiver this is goes through the free function
/// in `arael::utils`, which takes its type from the other argument.
fn is_untyped_literal(e: &Expr, ft: &str) -> bool {
    ft.is_empty() && crate::E::new(e.clone()).symbols().is_empty()
}

/// A power's exponent, when it is a whole number of a size a chain of
/// multiplications serves.
fn whole_exponent(e: &Expr) -> Option<i32> {
    let v = match e {
        Expr::Const(v) => *v,
        Expr::Neg(a) => match a.as_ref() {
            Expr::Const(v) => -*v,
            _ => return None,
        },
        _ => return None,
    };
    (v.fract() == 0.0 && v.abs() <= 64.0).then_some(v as i32)
}

/// Whether `ft` is a wide scalar other than `f32` / `f64`: a type path
/// whose literals are written through `arael::utils::WideScalar`.
fn is_software_wide(ft: &str) -> bool {
    !ft.is_empty() && ft != "f32" && ft != "f64" && ft != GENERIC_FT
}

fn rust_float_literal(v: f64, ft: &str) -> String {
    if is_software_wide(ft) {
        return format!("<{ft} as arael::utils::WideScalar>::from_f64({})", rust_float_literal(v, "f64"));
    }
    if !v.is_finite() {
        // `{v}` prints inf/NaN, which are not Rust tokens. Suffixed
        // contexts get the typed constant path; the type-inferred
        // context gets a literal expression that adopts the surrounding
        // precision (a `f64::` path would pin it).
        if ft.is_empty() {
            return if v.is_nan() { "(0.0 / 0.0)".to_string() }
                else if v > 0.0 { "(1.0 / 0.0)".to_string() }
                else { "(-1.0 / 0.0)".to_string() };
        }
        let path = if v.is_nan() { "NAN" } else if v > 0.0 { "INFINITY" } else { "NEG_INFINITY" };
        return format!("{ft}::{path}");
    }
    let base = match crate::as_exact_int(v) {
        Some(i) => format!("{i}.0"),
        None => format!("{v}"),
    };
    if ft.is_empty() { base } else { format!("{base}_{ft}") }
}

/// A sink taking at most `limit` bytes: the write past it is cut at a
/// character boundary and reported as an error, which stops the
/// formatting there.
struct Prefix {
    buf: String,
    limit: usize,
    truncated: bool,
}

impl fmt::Write for Prefix {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        let room = self.limit - self.buf.len();
        if s.len() <= room {
            self.buf.push_str(s);
            return Ok(());
        }
        let mut cut = room;
        while !s.is_char_boundary(cut) {
            cut -= 1;
        }
        self.buf.push_str(&s[..cut]);
        self.truncated = true;
        Err(fmt::Error)
    }
}

fn display_prefix(e: &E, limit: usize) -> (String, bool) {
    use fmt::Write as _;
    let mut p = Prefix { buf: String::with_capacity(limit), limit, truncated: false };
    let _ = write!(p, "{}", e);
    (p.buf, p.truncated)
}

/// The order of two expressions' Display strings, found without
/// rendering either in full: both are written into bounded prefixes,
/// compared, and extended only while they still agree. A shared
/// subexpression renders at its unfolded size, so the full strings can
/// be enormous where the difference sits in the first few characters.
/// One node against itself is equal at once.
pub(crate) fn display_cmp(a: &E, b: &E) -> std::cmp::Ordering {
    if std::rc::Rc::ptr_eq(&a.0, &b.0) {
        return std::cmp::Ordering::Equal;
    }
    let mut limit = 64;
    loop {
        let (sa, ta) = display_prefix(a, limit);
        let (sb, tb) = display_prefix(b, limit);
        if sa == sb && (ta || tb) {
            limit *= 8;
            continue;
        }
        return sa.cmp(&sb);
    }
}

impl fmt::Display for Expr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Expr::Sym(name) => write!(f, "{name}"),
            Expr::Const(v) => fmt_const(f, *v),
            Expr::NamedConst { name, .. } => write!(f, "{name}"),
            Expr::Neg(a) => {
                write!(f, "-")?;
                let needs_parens = matches!(a.as_ref(), Expr::Add(..) | Expr::Sub(..) | Expr::Neg(_));
                if needs_parens {
                    write!(f, "(")?;
                    fmt::Display::fmt(a.as_ref(), f)?;
                    write!(f, ")")
                } else {
                    fmt::Display::fmt(a.as_ref(), f)
                }
            }
            Expr::Add(a, b) => {
                let p = precedence(self);
                fmt_child(f, a, p, false)?;
                write!(f, " + ")?;
                fmt_child(f, b, p, false)
            }
            Expr::Sub(a, b) => {
                let p = precedence(self);
                fmt_child(f, a, p, false)?;
                write!(f, " - ")?;
                fmt_child(f, b, p, true)
            }
            Expr::Mul(a, b) => {
                let p = precedence(self);
                fmt_child(f, a, p, false)?;
                write!(f, " * ")?;
                fmt_child(f, b, p, false)
            }
            Expr::Div(a, b) => {
                let p = precedence(self);
                fmt_child(f, a, p, false)?;
                write!(f, " / ")?;
                fmt_child(f, b, p, true)
            }
            Expr::Pow(a, b) => {
                // A Pow base must also be parenthesized: `x^2^3` re-parses
                // right-associatively as x^(2^3), not the (x^2)^3 it prints.
                let base_needs = precedence(a) < precedence(self)
                    || matches!(&**a, Expr::Pow(..));
                if base_needs {
                    write!(f, "(")?;
                    fmt::Display::fmt(a.as_ref(), f)?;
                    write!(f, ")")?;
                } else {
                    fmt::Display::fmt(a.as_ref(), f)?;
                }
                write!(f, "^")?;
                let exp_needs = precedence(b) < 10;
                if exp_needs {
                    write!(f, "(")?;
                    fmt::Display::fmt(b.as_ref(), f)?;
                    write!(f, ")")
                } else {
                    fmt::Display::fmt(b.as_ref(), f)
                }
            }
            Expr::Sin(a) => fmt_unary(f, "sin", a),
            Expr::Cos(a) => fmt_unary(f, "cos", a),
            Expr::Tan(a) => fmt_unary(f, "tan", a),
            Expr::Asin(a) => fmt_unary(f, "asin", a),
            Expr::Acos(a) => fmt_unary(f, "acos", a),
            Expr::Atan(a) => fmt_unary(f, "atan", a),
            Expr::Atan2(y, x) => fmt_binary_fn(f, "atan2", y, x),
            Expr::Sinh(a) => fmt_unary(f, "sinh", a),
            Expr::Cosh(a) => fmt_unary(f, "cosh", a),
            Expr::Tanh(a) => fmt_unary(f, "tanh", a),
            Expr::Exp(a) => fmt_unary(f, "exp", a),
            Expr::Ln(a) => fmt_unary(f, "ln", a),
            Expr::Log2(a) => fmt_unary(f, "log2", a),
            Expr::Log10(a) => fmt_unary(f, "log10", a),
            Expr::Sqrt(a) => fmt_unary(f, "sqrt", a),
            Expr::Abs(a) => fmt_unary(f, "abs", a),
            Expr::Heaviside(a) => fmt_unary(f, "H", a),
            Expr::Clamp(val, lo, hi) => {
                write!(f, "clamp(")?;
                fmt::Display::fmt(val.as_ref(), f)?;
                write!(f, ", ")?;
                fmt::Display::fmt(lo.as_ref(), f)?;
                write!(f, ", ")?;
                fmt::Display::fmt(hi.as_ref(), f)?;
                write!(f, ")")
            }
            Expr::Branch(q, a, b) => {
                write!(f, "branch(")?;
                fmt::Display::fmt(q.as_ref(), f)?;
                write!(f, ", ")?;
                fmt::Display::fmt(a.as_ref(), f)?;
                write!(f, ", ")?;
                fmt::Display::fmt(b.as_ref(), f)?;
                write!(f, ")")
            }
            Expr::Select { index, arms, default } => {
                // `select(i, a0, ...)`, or `select_or(i, a0, ..., default)`:
                // two names so the default is never ambiguous with an arm.
                write!(f, "{}(", if default.is_some() { "select_or" } else { "select" })?;
                fmt::Display::fmt(index.as_ref(), f)?;
                for a in arms.iter().chain(default.iter()) {
                    write!(f, ", ")?;
                    fmt::Display::fmt(a.as_ref(), f)?;
                }
                write!(f, ")")
            }
            Expr::Func { name, kind, args, .. } => {
                match kind {
                    crate::FuncKind::ExternOutput { index } => {
                        fmt::Display::fmt(args[0].as_ref(), f)?;
                        return if *index == 0 { write!(f, ".0") } else { write!(f, ".1[{}]", index - 1) };
                    }
                    crate::FuncKind::NoDerivative { of, why } => {
                        return write!(f, "<no derivative of {of}: {why}>");
                    }
                    _ => {}
                }
                write!(f, "{name}(")?;
                for (i, arg) in args.iter().enumerate() {
                    if i > 0 { write!(f, ", ")?; }
                    fmt::Display::fmt(arg.as_ref(), f)?;
                }
                write!(f, ")")
            }
        }
    }
}

impl fmt::Display for E {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self.as_ref(), f)
    }
}

impl fmt::Debug for E {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Use Display for Debug too — more readable
        fmt::Display::fmt(self.as_ref(), f)
    }
}

// --- LaTeX output ---

impl Expr {
    /// Format the expression as LaTeX math notation.
    ///
    /// Produces a string suitable for embedding in LaTeX documents, using
    /// `\frac`, `\sqrt`, `\sin`, etc.
    pub fn to_latex(&self) -> String {
        let mut buf = String::new();
        self.write_latex(&mut buf);
        buf
    }

    fn write_latex(&self, buf: &mut String) {
        match self {
            Expr::Sym(name) => buf.push_str(name),
            Expr::Const(v) => {
                match crate::as_exact_int(*v) {
                    Some(i) => buf.push_str(&format!("{i}")),
                    None => buf.push_str(&format!("{v}")),
                }
            }
            Expr::NamedConst { latex, .. } => buf.push_str(latex),
            Expr::Neg(a) => {
                buf.push('-');
                let needs_parens = matches!(a.as_ref(), Expr::Add(..) | Expr::Sub(..));
                if needs_parens {
                    buf.push_str("\\left(");
                    a.write_latex(buf);
                    buf.push_str("\\right)");
                } else {
                    a.write_latex(buf);
                }
            }
            Expr::Add(a, b) => {
                a.write_latex(buf);
                buf.push_str(" + ");
                b.write_latex(buf);
            }
            Expr::Sub(a, b) => {
                a.write_latex(buf);
                buf.push_str(" - ");
                let needs_parens = matches!(b.as_ref(), Expr::Add(..) | Expr::Sub(..));
                if needs_parens {
                    buf.push_str("\\left(");
                    b.write_latex(buf);
                    buf.push_str("\\right)");
                } else {
                    b.write_latex(buf);
                }
            }
            Expr::Mul(a, b) => {
                let a_needs = matches!(a.as_ref(), Expr::Add(..) | Expr::Sub(..));
                if a_needs {
                    buf.push_str("\\left(");
                    a.write_latex(buf);
                    buf.push_str("\\right)");
                } else {
                    a.write_latex(buf);
                }
                buf.push_str(" \\cdot ");
                let b_needs = matches!(b.as_ref(), Expr::Add(..) | Expr::Sub(..));
                if b_needs {
                    buf.push_str("\\left(");
                    b.write_latex(buf);
                    buf.push_str("\\right)");
                } else {
                    b.write_latex(buf);
                }
            }
            Expr::Div(a, b) => {
                buf.push_str("\\frac{");
                a.write_latex(buf);
                buf.push_str("}{");
                b.write_latex(buf);
                buf.push('}');
            }
            Expr::Pow(a, b) => {
                let needs_parens = matches!(
                    a.as_ref(),
                    Expr::Add(..) | Expr::Sub(..) | Expr::Mul(..) | Expr::Div(..) | Expr::Neg(..)
                );
                if needs_parens {
                    buf.push_str("\\left(");
                    a.write_latex(buf);
                    buf.push_str("\\right)");
                } else {
                    a.write_latex(buf);
                }
                buf.push_str("^{");
                b.write_latex(buf);
                buf.push('}');
            }
            Expr::Sin(a) => Self::write_latex_fn(buf, "\\sin", a),
            Expr::Cos(a) => Self::write_latex_fn(buf, "\\cos", a),
            Expr::Tan(a) => Self::write_latex_fn(buf, "\\tan", a),
            Expr::Asin(a) => Self::write_latex_fn(buf, "\\arcsin", a),
            Expr::Acos(a) => Self::write_latex_fn(buf, "\\arccos", a),
            Expr::Atan(a) => Self::write_latex_fn(buf, "\\arctan", a),
            Expr::Atan2(y, x) => {
                buf.push_str("\\operatorname{atan2}\\left(");
                y.write_latex(buf);
                buf.push_str(", ");
                x.write_latex(buf);
                buf.push_str("\\right)");
            }
            Expr::Sinh(a) => Self::write_latex_fn(buf, "\\sinh", a),
            Expr::Cosh(a) => Self::write_latex_fn(buf, "\\cosh", a),
            Expr::Tanh(a) => Self::write_latex_fn(buf, "\\tanh", a),
            Expr::Exp(a) => {
                buf.push_str("e^{");
                a.write_latex(buf);
                buf.push('}');
            }
            Expr::Ln(a) => Self::write_latex_fn(buf, "\\ln", a),
            Expr::Log2(a) => Self::write_latex_fn(buf, "\\log_2", a),
            Expr::Log10(a) => Self::write_latex_fn(buf, "\\log_{10}", a),
            Expr::Sqrt(a) => {
                buf.push_str("\\sqrt{");
                a.write_latex(buf);
                buf.push('}');
            }
            Expr::Abs(a) => {
                buf.push_str("\\left|");
                a.write_latex(buf);
                buf.push_str("\\right|");
            }
            Expr::Heaviside(a) => Self::write_latex_fn(buf, "H", a),
            Expr::Clamp(val, lo, hi) => {
                buf.push_str("\\operatorname{clamp}\\left(");
                val.write_latex(buf);
                buf.push_str(", ");
                lo.write_latex(buf);
                buf.push_str(", ");
                hi.write_latex(buf);
                buf.push_str("\\right)");
            }
            Expr::Branch(q, a, b) => {
                buf.push_str("\\operatorname{branch}\\left(");
                q.write_latex(buf);
                buf.push_str(", ");
                a.write_latex(buf);
                buf.push_str(", ");
                b.write_latex(buf);
                buf.push_str("\\right)");
            }
            Expr::Select { index, arms, default } => {
                buf.push_str("\\begin{cases}");
                for (k, a) in arms.iter().enumerate() {
                    if k > 0 { buf.push_str(" \\\\ "); }
                    a.write_latex(buf);
                    buf.push_str(" & ");
                    index.write_latex(buf);
                    buf.push_str(&format!(" = {k}"));
                }
                if let Some(d) = default {
                    buf.push_str(" \\\\ ");
                    d.write_latex(buf);
                    buf.push_str(" & \\text{otherwise}");
                }
                buf.push_str("\\end{cases}");
            }
            Expr::Func { name, kind, args, .. } => {
                match kind {
                    crate::FuncKind::ExternOutput { index } => {
                        buf.push_str("\\left(");
                        args[0].write_latex(buf);
                        buf.push_str(&format!("\\right)_{{{index}}}"));
                        return;
                    }
                    crate::FuncKind::NoDerivative { of, why } => {
                        let text = format!("no derivative of {of}: {why}").replace('_', "\\_");
                        buf.push_str(&format!("\\text{{{text}}}"));
                        return;
                    }
                    _ => {}
                }
                let escaped = name.replace('_', "\\_");
                buf.push_str(&format!("\\operatorname{{{escaped}}}\\left("));
                for (i, arg) in args.iter().enumerate() {
                    if i > 0 { buf.push_str(", "); }
                    arg.write_latex(buf);
                }
                buf.push_str("\\right)");
            }
        }
    }

    fn write_latex_fn(buf: &mut String, name: &str, arg: &Expr) {
        buf.push_str(name);
        buf.push_str("\\left(");
        arg.write_latex(buf);
        buf.push_str("\\right)");
    }

    // --- Rust code output ---

    /// Generate Rust source code for this expression.
    ///
    /// The `float_type` parameter (e.g. `"f64"`) controls numeric literal
    /// suffixes. Pass an empty string to omit type suffixes.
    pub fn to_rust(&self, float_type: &str) -> String {
        let mut buf = String::new();
        self.write_rust(&mut buf, float_type, 0);
        buf
    }

    /// Generate Rust source code for a generic `T: Float` context, where
    /// unsuffixed literals cannot infer their type: every numeric literal
    /// is wrapped as `__c(<lit>)` and the zero in a branch comparison
    /// becomes `__c(0.0)`. The caller must place a conversion helper
    /// `fn __c<F: Float>(v: f64) -> F` in scope of the emitted code.
    pub fn to_rust_generic(&self) -> String {
        let mut buf = String::new();
        self.write_rust(&mut buf, GENERIC_FT, 0);
        buf
    }

    // Precedence levels (matching Rust):
    // 0 = top level
    // 5 = Add, Sub
    // 6 = Mul, Div
    // 7 = Unary Neg
    // 8 = Atoms, method calls (never need parens)
    fn prec(&self) -> u8 {
        match self {
            Expr::Add(_, _) | Expr::Sub(_, _) => 5,
            Expr::Mul(_, _) | Expr::Div(_, _) => 6,
            Expr::Neg(_) => 7,
            _ => 8,
        }
    }

    fn write_rust(&self, buf: &mut String, ft: &str, parent_prec: u8) {
        // Type-inferred context: fold symbol-free subtrees to a single
        // literal. NamedConsts (pi, epsilon, ...) deliberately survive
        // simplification, so trees like epsilon^2 reach codegen intact --
        // but an unsuffixed literal cannot take method calls
        // (`2.2e-16.powi(2)` is an ambiguous numeric type), so the
        // subtree must become one literal that infers its precision from
        // the surrounding expression.
        if (ft.is_empty() || ft == GENERIC_FT)
            && !matches!(self, Expr::Const(_) | Expr::Sym(_))
            && let e = crate::E::new(self.clone())
            && e.symbols().is_empty()
            && let Ok(v) = e.eval(&std::collections::HashMap::new())
            && v.is_finite() {
                if ft == GENERIC_FT {
                    push_wrapped_literal(buf, v);
                    return;
                }
                let lit = rust_float_literal(v, "");
                if v < 0.0 && parent_prec > 5 {
                    buf.push('(');
                    buf.push_str(&lit);
                    buf.push(')');
                } else {
                    buf.push_str(&lit);
                }
                return;
        }

        let my_prec = self.prec();
        // Need parens when our precedence is lower than parent's,
        // or for Sub/Div right-hand side at same precedence (non-associative)
        let need_parens = my_prec < parent_prec;
        if need_parens { buf.push('('); }

        match self {
            Expr::Sym(name) => buf.push_str(name),
            Expr::Const(v) => {
                if ft == GENERIC_FT {
                    push_wrapped_literal(buf, *v);
                } else {
                    buf.push_str(&rust_float_literal(*v, ft));
                }
            }
            Expr::NamedConst { rust_f32, rust_f64, value, .. } => {
                if ft == "f32" {
                    buf.push_str(rust_f32);
                } else if ft == GENERIC_FT {
                    push_wrapped_literal(buf, *value);
                } else if ft.is_empty() {
                    // Type-inferred context (macro-generated constraint
                    // code emits unsuffixed literals throughout): emit the
                    // numeric value so it adopts the surrounding
                    // expression's precision. Exact for pi/e; for epsilon
                    // an f32 context gets the f64 magnitude, which keeps
                    // the safe_* derivative guards finite.
                    buf.push_str(&rust_float_literal(*value, ""));
                } else if is_software_wide(ft) {
                    buf.push_str(&format!("<{ft} as arael::utils::WideScalar>::from_f64({rust_f64})"));
                } else {
                    buf.push_str(rust_f64);
                }
            }
            Expr::Neg(a) => {
                buf.push('-');
                a.write_rust(buf, ft, 7);
            }
            Expr::Add(a, b) => {
                a.write_rust(buf, ft, 5);
                buf.push_str(" + ");
                b.write_rust(buf, ft, 6); // right side: need parens for sub at same level
            }
            Expr::Sub(a, b) => {
                a.write_rust(buf, ft, 5);
                buf.push_str(" - ");
                b.write_rust(buf, ft, 6); // right side of sub: parens for add/sub
            }
            Expr::Mul(a, b) => {
                a.write_rust(buf, ft, 6);
                buf.push_str(" * ");
                b.write_rust(buf, ft, 7); // right side: need parens for div at same level
            }
            Expr::Div(a, b) => {
                a.write_rust(buf, ft, 6);
                buf.push_str(" / ");
                b.write_rust(buf, ft, 7); // right side of div: parens for mul/div
            }
            Expr::Pow(a, b) => {
                // A whole exponent compiles to multiplications through
                // `powi`; `powf` is a library call for all but the square.
                if let Some(n) = whole_exponent(b) {
                    a.write_rust(buf, ft, 8);
                    buf.push_str(".powi(");
                    buf.push_str(&n.to_string());
                    buf.push(')');
                } else if is_untyped_literal(a, ft) {
                    Self::write_rust_call(buf, ft, "arael::utils::powf", &[a, b]);
                } else {
                    a.write_rust(buf, ft, 8);
                    buf.push_str(".powf(");
                    b.write_rust(buf, ft, 0);
                    buf.push(')');
                }
            }
            Expr::Sin(a) => Self::write_rust_method(buf, ft, a, "sin"),
            Expr::Cos(a) => Self::write_rust_method(buf, ft, a, "cos"),
            Expr::Tan(a) => Self::write_rust_method(buf, ft, a, "tan"),
            Expr::Asin(a) => Self::write_rust_method(buf, ft, a, "asin"),
            Expr::Acos(a) => Self::write_rust_method(buf, ft, a, "acos"),
            Expr::Atan(a) => Self::write_rust_method(buf, ft, a, "atan"),
            Expr::Atan2(y, x) => {
                if is_untyped_literal(y, ft) {
                    Self::write_rust_call(buf, ft, "arael::utils::atan2", &[y, x]);
                } else {
                    y.write_rust(buf, ft, 8);
                    buf.push_str(".atan2(");
                    x.write_rust(buf, ft, 0);
                    buf.push(')');
                }
            }
            Expr::Sinh(a) => Self::write_rust_method(buf, ft, a, "sinh"),
            Expr::Cosh(a) => Self::write_rust_method(buf, ft, a, "cosh"),
            Expr::Tanh(a) => Self::write_rust_method(buf, ft, a, "tanh"),
            Expr::Exp(a) => Self::write_rust_method(buf, ft, a, "exp"),
            Expr::Ln(a) => Self::write_rust_method(buf, ft, a, "ln"),
            Expr::Log2(a) => Self::write_rust_method(buf, ft, a, "log2"),
            Expr::Log10(a) => Self::write_rust_method(buf, ft, a, "log10"),
            Expr::Sqrt(a) => Self::write_rust_method(buf, ft, a, "sqrt"),
            Expr::Abs(a) => Self::write_rust_method(buf, ft, a, "abs"),
            Expr::Heaviside(a) => Self::write_rust_method(buf, ft, a, "heaviside"),
            Expr::Clamp(val, lo, hi) => {
                val.write_rust(buf, ft, 8);
                buf.push_str(".clamp(");
                lo.write_rust(buf, ft, 0);
                buf.push_str(", ");
                hi.write_rust(buf, ft, 0);
                buf.push(')');
            }
            Expr::Branch(q, a, b) => {
                // q >= 0 ? a : b, lazy (only the taken side runs). The `0.0`
                // infers to the expression's float type from the comparison.
                buf.push_str("(if ");
                q.write_rust(buf, ft, 0);
                if ft == GENERIC_FT {
                    buf.push_str(" >= __c(0.0) { ");
                } else {
                    buf.push_str(" >= 0.0 { ");
                }
                a.write_rust(buf, ft, 0);
                buf.push_str(" } else { ");
                b.write_rust(buf, ft, 0);
                buf.push_str(" })");
            }
            Expr::Select { index, arms, default } => {
                // Inline form, used when the tree is emitted without CSE
                // (CSE emits every select as a fused `let ... = match`
                // statement instead). `.select_index()` is the runtime
                // conversion trait, in scope like `.heaviside()`.
                buf.push_str("{ let __sel = ");
                Self::write_select_index(buf, ft, index);
                buf.push_str("; match __sel { ");
                for (k, a) in arms.iter().enumerate() {
                    buf.push_str(&format!("{k} => "));
                    a.write_rust(buf, ft, 0);
                    buf.push_str(", ");
                }
                buf.push_str("_ => ");
                match default {
                    Some(d) => d.write_rust(buf, ft, 0),
                    None => Self::write_select_panic(buf, "__sel", arms.len()),
                }
                buf.push_str(" } }");
            }
            Expr::Func { name, params, kind, args } => {
                if name == "with_wide" && args.len() == 1 {
                    // A precision scope emitted inline, in f64: the inside
                    // over widened leaves, narrowed back through one of
                    // them. The scoped CSE fuses scopes into a block of the
                    // wide scalar it is given instead; the inline form has
                    // no scalar to take and is f64.
                    let inner = crate::strip_with_wide(&args[0]);
                    let witness = crate::narrow_witness(&inner);
                    write_narrowed(buf, &crate::widen_leaves(&inner), &witness,
                        crate::has_wide_leaf(&inner), ft, "f64", parent_prec);
                } else if name == "widen" && args.len() == 1 {
                    // A leaf of the body read into a scope: `ft` is the
                    // wide scalar inside a scope.
                    buf.push_str("<");
                    buf.push_str(ft);
                    buf.push_str(" as arael::utils::Wide<_>>::widen(");
                    args[0].write_rust(buf, ft, 0);
                    buf.push(')');
                } else if name == "narrowed" && args.len() == 1 {
                    // A value kept in the wide scalar, rounded to the body's.
                    buf.push_str("arael::utils::Wide::<f32>::narrow(");
                    args[0].write_rust(buf, ft, 0);
                    buf.push(')');
                } else if name == "wide" && args.len() == 1 {
                    // A value already in the wide scalar.
                    args[0].write_rust(buf, ft, parent_prec);
                } else if let Some(body) = kind.body() {
                    // Symbolic: inline the expanded body.
                    // Identity functions force parentheses to preserve eval order.
                    let prec = if name == "identity" || name == "cached" { 8 } else { parent_prec };
                    crate::expand_func(params, body, args).write_rust(buf, ft, prec);
                } else if let crate::FuncKind::Extern { call_path, .. } = kind {
                    // Extern: emit function call
                    buf.push_str(call_path);
                    buf.push('(');
                    for (i, arg) in args.iter().enumerate() {
                        if i > 0 { buf.push_str(", "); }
                        arg.write_rust(buf, ft, 0);
                    }
                    buf.push(')');
                } else if let crate::FuncKind::ExternNumericDerivs { call_path, partials_read, .. } = kind {
                    // The call, whether the partials are read last.
                    buf.push_str(call_path);
                    buf.push('(');
                    for arg in args {
                        arg.write_rust(buf, ft, 0);
                        buf.push_str(", ");
                    }
                    buf.push_str(if *partials_read { "true" } else { "false" });
                    buf.push(')');
                } else if let crate::FuncKind::ExternOutput { index } = kind {
                    // The call, or its hoisted name: an atom either way.
                    args[0].write_rust(buf, ft, 0);
                    if *index == 0 {
                        buf.push_str(".0");
                    } else {
                        buf.push_str(&format!(".1[{}]", index - 1));
                    }
                } else if let crate::FuncKind::NoDerivative { of, why } = kind {
                    buf.push_str(&format!("compile_error!(\"no derivative of {of}: {why}\")"));
                }
                return; // already wrote, skip trailing paren logic
            }
        }

        if need_parens { buf.push(')'); }
    }

    fn write_rust_method(buf: &mut String, ft: &str, arg: &Expr, method: &str) {
        arg.write_rust(buf, ft, 8);
        buf.push('.');
        buf.push_str(method);
        buf.push_str("()");
    }

    /// `path(args...)`: a free-function call.
    fn write_rust_call(buf: &mut String, ft: &str, path: &str, args: &[&Expr]) {
        buf.push_str(path);
        buf.push('(');
        for (i, arg) in args.iter().enumerate() {
            if i > 0 { buf.push_str(", "); }
            arg.write_rust(buf, ft, 0);
        }
        buf.push(')');
    }

    /// `(index).select_index()`: the runtime conversion of a select index
    /// to the integer the `match` switches on.
    fn write_select_index(buf: &mut String, ft: &str, index: &Expr) {
        index.write_rust(buf, ft, 8);
        buf.push_str(".select_index()");
    }

    /// The `_` arm of a select without a default.
    fn write_select_panic(buf: &mut String, var: &str, n_arms: usize) {
        buf.push_str(&format!(
            "panic!(\"select index {{}} out of range 0..{n_arms}\", {var})"));
    }
}

// --- CSE statements ---

use crate::cse::{Arm, Intermediate, Switch};

/// Write a `with_wide` scope's value `v`, its leaves widened already
/// ([`widen_leaves`](crate::widen_leaves)): in the wide scalar `wide_ft`,
/// narrowed back to the body's scalar through the `witness` symbol. With
/// no witness the scope reads values kept in the wide scalar alone
/// (`reads_wide`) or is a constant. The first narrows to f32, the one body scalar a model keeps
/// wide copies beside; a constant is written at the body's scalar and
/// infers its type where it is used.
fn write_narrowed(
    buf: &mut String, v: &E, witness: &Option<String>, reads_wide: bool,
    ft: &str, wide_ft: &str, parent_prec: u8,
) {
    match witness {
        Some(w) => {
            buf.push_str("arael::utils::narrow(");
            v.write_rust(buf, wide_ft, 0);
            buf.push_str(", ");
            buf.push_str(w);
            buf.push(')');
        }
        None if reads_wide => {
            buf.push_str(&format!("<{wide_ft} as arael::utils::Wide<f32>>::narrow("));
            v.write_rust(buf, wide_ft, 0);
            buf.push(')');
        }
        None => v.write_rust(buf, ft, parent_prec),
    }
}

fn write_names(buf: &mut String, names: &[String]) {
    if names.len() == 1 {
        buf.push_str(&names[0]);
        return;
    }
    buf.push('(');
    for (i, n) in names.iter().enumerate() {
        if i > 0 { buf.push_str(", "); }
        buf.push_str(n);
    }
    buf.push(')');
}

impl Intermediate {
    /// The Rust statement this intermediate emits; `float_type` as for
    /// [`Expr::to_rust`].
    pub fn to_rust(&self, float_type: &str) -> String {
        let mut buf = String::new();
        self.write_rust(&mut buf, float_type);
        buf
    }

    /// The statement for a generic `T: Float` context, see
    /// [`Expr::to_rust_generic`].
    pub fn to_rust_generic(&self) -> String {
        let mut buf = String::new();
        self.write_rust(&mut buf, GENERIC_FT);
        buf
    }

    fn write_rust(&self, buf: &mut String, ft: &str) {
        match self {
            Intermediate::Let { name, expr } => {
                buf.push_str("let ");
                buf.push_str(name);
                buf.push_str(" = ");
                expr.write_rust(buf, ft, 0);
                buf.push(';');
            }
            Intermediate::Match { switch: Switch::Index(index), names, arms, default } => {
                buf.push_str("let ");
                write_names(buf, names);
                buf.push_str(" = { let __sel = ");
                Expr::write_select_index(buf, ft, index);
                buf.push_str("; match __sel { ");
                for (k, arm) in arms.iter().enumerate() {
                    buf.push_str(&format!("{k} => "));
                    arm.write_rust(buf, ft, false);
                    buf.push_str(", ");
                }
                buf.push_str("_ => ");
                match default {
                    Some(arm) => arm.write_rust(buf, ft, false),
                    None => Expr::write_select_panic(buf, "__sel", arms.len()),
                }
                buf.push_str(" } };");
            }
            Intermediate::Match { switch: Switch::Sign(q), names, arms, default } => {
                // Same comparison as the inline branch emitter, so NaN
                // takes the else side either way.
                buf.push_str("let ");
                write_names(buf, names);
                buf.push_str(" = if ");
                q.write_rust(buf, ft, 0);
                if ft == GENERIC_FT {
                    buf.push_str(" >= __c(0.0) ");
                } else {
                    buf.push_str(" >= 0.0 ");
                }
                arms[0].write_rust(buf, ft, true);
                buf.push_str(" else ");
                default.as_ref().expect("a fused branch has an else side").write_rust(buf, ft, true);
                buf.push(';');
            }
            Intermediate::Wide { names, witness, wide_ft, inters, values } => {
                // The block is the wide scalar throughout: its
                // intermediates and values are emitted with that type, the
                // leaves having been widened when the scope was built.
                buf.push_str("let ");
                write_names(buf, names);
                buf.push_str(" = { ");
                for it in inters {
                    it.write_rust(buf, wide_ft);
                    buf.push(' ');
                }
                // A value may be a local of the block, whose statements then
                // hold the leaves; a block of constants has no statements.
                let narrow = |buf: &mut String, v: &E| write_narrowed(buf, v, witness,
                    !inters.is_empty() || crate::has_wide_leaf(v), ft, wide_ft, 0);
                if values.len() == 1 {
                    narrow(buf, &values[0]);
                } else {
                    buf.push('(');
                    for (i, v) in values.iter().enumerate() {
                        if i > 0 { buf.push_str(", "); }
                        narrow(buf, v);
                    }
                    buf.push(')');
                }
                buf.push_str(" };");
            }
        }
    }
}

impl Arm {
    /// The arm's value (a tuple for a fused match), in a block holding
    /// the arm's intermediates first when it has any, or always when
    /// `block` (an `if` side must be a block).
    fn write_rust(&self, buf: &mut String, ft: &str, block: bool) {
        let block = block || !self.inters.is_empty();
        if block {
            buf.push_str("{ ");
            for it in &self.inters {
                it.write_rust(buf, ft);
                buf.push(' ');
            }
        }
        if self.values.len() == 1 {
            self.values[0].write_rust(buf, ft, 0);
        } else {
            buf.push('(');
            for (i, v) in self.values.iter().enumerate() {
                if i > 0 { buf.push_str(", "); }
                v.write_rust(buf, ft, 0);
            }
            buf.push(')');
        }
        if block {
            buf.push_str(" }");
        }
    }
}

/// The statement in the symbolic notation of [`Expr`]'s `Display`.
impl fmt::Display for Intermediate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Intermediate::Let { name, expr } => write!(f, "let {name} = {expr};"),
            Intermediate::Match { switch: Switch::Index(index), names, arms, default } => {
                let mut names_s = String::new();
                write_names(&mut names_s, names);
                write!(f, "let {names_s} = match {index} {{")?;
                for (k, arm) in arms.iter().enumerate() {
                    write!(f, " {k} => {arm},")?;
                }
                match default {
                    Some(arm) => write!(f, " _ => {arm} }};"),
                    None => write!(f, " _ => panic }};"),
                }
            }
            Intermediate::Wide { names, inters, values, .. } => {
                let mut names_s = String::new();
                write_names(&mut names_s, names);
                write!(f, "let {names_s} = with_wide {{")?;
                for it in inters {
                    write!(f, " {it}")?;
                }
                for (i, v) in values.iter().enumerate() {
                    write!(f, "{}{v}", if i == 0 { " " } else { ", " })?;
                }
                write!(f, " }};")
            }
            Intermediate::Match { switch: Switch::Sign(q), names, arms, default } => {
                let mut names_s = String::new();
                write_names(&mut names_s, names);
                let default = default.as_ref().expect("a fused branch has an else side");
                write!(f, "let {names_s} = if {q} >= 0 {{ {} }} else {{ {} }};",
                    arms[0].display_bare(), default.display_bare())
            }
        }
    }
}

impl Arm {
    /// The arm's Display without the outer braces an `if` side supplies.
    fn display_bare(&self) -> String {
        let s = format!("{self}");
        if !self.inters.is_empty() {
            s[1..s.len() - 1].trim().to_string()
        } else {
            s
        }
    }
}

impl fmt::Display for Arm {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let block = !self.inters.is_empty();
        if block {
            write!(f, "{{")?;
            for it in &self.inters {
                write!(f, " {it}")?;
            }
            write!(f, " ")?;
        }
        if self.values.len() == 1 {
            write!(f, "{}", self.values[0])?;
        } else {
            write!(f, "(")?;
            for (i, v) in self.values.iter().enumerate() {
                if i > 0 { write!(f, ", ")?; }
                write!(f, "{v}")?;
            }
            write!(f, ")")?;
        }
        if block {
            write!(f, " }}")?;
        }
        Ok(())
    }
}
