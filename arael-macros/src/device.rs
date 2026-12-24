//! The device head of `#[arael(root)]`: a constraint's body as two C++
//! kernels (the assembly's and the cost's) over its entities' parameter
//! values, the caches of their referenced fields and its data leaves, each
//! leaf read from the table it belongs to (the instance's columns, its
//! entity's data record, the root's record); the records' Rust and C++
//! mirrors; and the walks that write a model's structure (once per
//! structure: the entities' indices, the guards, the kept instances' slots)
//! and its values (per solve) for them, as an implementation of
//! `arael::__gpu::DeviceRoot`. All of it is wrapped in
//! `arael::__gpu_items!`, which drops it when arael is built without its
//! `gpu` feature.
//!
//! A constraint is read off the block writes its CPU assembly makes (the
//! constraint emission's plan): a side per entity with parameters written
//! into a self block (an entity through a ref, the instance itself, its
//! parent, an ancestor, the root), a pair per cross block between two of
//! them (the instance's own or a parent's), whatever the constraint's form.
//! Its instances are walked along the instance type's containment paths
//! (the root's own constraint has the root for its one instance), the walk
//! binding the names the plan's block places, the body's data leaves and
//! the guard read. Guards are evaluated once per structure (a
//! guard does not change during a solve); a robust loss scales the record
//! by `sqrt(rho'(s))`, as the CPU's Jacobian rows are. Over referenced fields
//! (`SimpleEulerAngleParam` angles, computed and never re-centred; Euler-angle
//! and `QuaternionParam` rotations, `TransformParam` poses, `UnitVecParam`
//! directions, whose references the device keeps and moves; a
//! `ScaledTransformParam`'s pose as a transform's), caches of `symbolic =`
//! and `deriv =` fields (an `AngleParam`'s sin and cos, a scale
//! `exp(log_s)`, a user component's values), computed in the kernel from
//! their expressions when those read parameters alone, and `f32` or `f64`
//! roots. A parameter's stored value (`<field>_value`) is data: a solve
//! moves the working copy and stores the value when it ends. Index selects
//! print as C++ `switch`es (an integer or `bool` index leaf written into
//! its float column, exact for any arm); user functions with a symbolic
//! body inline; `fast_atan` and `fast_atan2` call their kernel library
//! twins. A constraint has no device form when its rows write `coo` pairs,
//! when it calls a function whose value is Rust code, or when it reads a
//! leaf that follows the parameters and that the device does not compute
//! (a cache over data a component's update moves, a stored value inside a
//! component, a `compute =` field); its root then assembles on the CPU.

use std::collections::BTreeSet;

use arael_sym::cse::Intermediate;
use arael_sym::E;
use proc_macro2::TokenStream as TokenStream2;
use quote::{format_ident, quote};

/// One entity of a device constraint.
pub(crate) struct DevSide {
    pub ty: String,
    /// The head of its symbols in the body (`cam` of `cam.t.work().x`).
    pub var: String,
    /// Its SelfBlock field.
    pub hb: String,
    /// Its parameter symbols in slot order (`cam.t.work().x`, ...).
    pub params: Vec<String>,
    /// Its self block in the instance walk (`self.cams[__ei_cam].hb`,
    /// `__item.hb`), whose marker's slot is its row.
    pub slot: TokenStream2,
}

/// A cross tile of a device constraint: between its sides `i` and `j`
/// (`i < j`), the CrossBlock field `block` of the type `holder`, reached in
/// the walk as `access` (`__frine.hb`).
pub(crate) struct DevPair {
    pub i: usize,
    pub j: usize,
    pub holder: String,
    pub block: String,
    pub access: TokenStream2,
}

/// One device constraint, as the root's emission needs it.
pub(crate) struct DevConstraint {
    /// The group whose walk packs it.
    pub group_key: String,
    /// Its entities, in the order of a row's partials.
    pub sides: Vec<DevSide>,
    /// The cross tiles between pairs of its sides.
    pub pairs: Vec<DevPair>,
    /// The instance's type.
    pub holder: String,
    /// The instance data leaves, as the Rust expressions the walk reads:
    /// those the kernels read in F.
    pub inst: Vec<String>,
    /// Those they read in W.
    pub inst_wide: Vec<String>,
    /// Per side, the entity data leaves, as paths in the entity
    /// (`prior.x`), and whether the kernels read them in W.
    pub ent: Vec<Vec<(String, bool)>>,
    /// The root data leaves, as paths in the root, likewise.
    pub root: Vec<(String, bool)>,
    /// The referenced fields read.
    pub refs: Vec<DevRef>,
    /// The kernels in C++, named by `cid`: they read every column through
    /// the layout table by the constraint's own names (`C<cid>_S0`,
    /// `C<cid>_EV0`, `C<cid>_VAL<r>`, ...), which the root aliases to its
    /// numbering ([`device_root`]).
    pub cpp: String,
    pub cid: usize,
    /// Residual rows.
    pub rows: usize,
    /// The constraint's guard, evaluated once per structure by the
    /// structure walk: an instance it drops gets no row.
    pub filter: Option<TokenStream2>,
    /// The constraint attribute's source file and line, and its text
    /// (from the source, else its tokens): the kernels' comments.
    pub site: (String, u32),
    pub source: String,
}

/// The text of the attribute that starts at line `line` of `file`
/// (`#[arael(constraint(...))]`, through its closing bracket), read from
/// the source file, its lines after the first dedented by the attribute's
/// column; `None` when the file cannot be read there or the attribute does
/// not close.
pub(crate) fn attribute_text(file: &str, line: u32) -> Option<String> {
    let text = std::fs::read_to_string(file).ok()?;
    let start: usize = text.split_inclusive('\n').take(line.saturating_sub(1) as usize).map(str::len).sum();
    let rest = text.get(start..)?;
    let open = rest.find("#[")?;
    let column = open - rest[..open].rfind('\n').map_or(0, |p| p + 1);
    let dedent = |s: &str| -> String {
        let mut lines = s.lines();
        let mut out = lines.next().unwrap_or("").to_string();
        for l in lines {
            let ws = l.len() - l.trim_start().len();
            out.push('\n');
            out.push_str(&l[ws.min(column)..]);
        }
        out
    };
    // the brackets from `#[` to their balance, skipping strings and
    // comments
    let b = rest.as_bytes();
    let (mut depth, mut i) = (0i32, open + 1);
    while i < b.len() {
        match b[i] {
            b'[' => depth += 1,
            b']' => {
                depth -= 1;
                if depth == 0 {
                    return Some(dedent(&rest[open..=i]));
                }
            }
            b'"' => {
                i += 1;
                while i < b.len() && b[i] != b'"' {
                    i += if b[i] == b'\\' { 2 } else { 1 };
                }
            }
            b'/' if b.get(i + 1) == Some(&b'/') => {
                while i < b.len() && b[i] != b'\n' {
                    i += 1;
                }
            }
            b'/' if b.get(i + 1) == Some(&b'*') => {
                i += 2;
                while i + 1 < b.len() && !(b[i] == b'*' && b[i + 1] == b'/') {
                    i += 1;
                }
                i += 1;
            }
            _ => {}
        }
        i += 1;
    }
    None
}

/// The symbol `s` of a constraint of `holder` as its attribute writes it:
/// the instance's own fields, `__frine.<path>` in the body, as
/// `<holder in lower case>.<path>`.
fn shown(s: &str, holder: &str) -> String {
    match s.strip_prefix("__frine.") {
        Some(path) => format!("{}.{path}", holder.to_lowercase()),
        None => s.to_string(),
    }
}

/// `text` as C++ line comments, each line after `prefix`. A line ending in
/// a backslash gets a closing `//`, so it does not continue the comment
/// onto the next line.
fn comment_lines(text: &str, prefix: &str) -> String {
    text.lines()
        .map(|l| {
            let l = l.trim_end();
            let close = if l.ends_with('\\') { " //" } else { "" };
            format!("//{prefix}{l}{close}\n")
        })
        .collect()
}

/// The generated C++ indented four spaces per open brace: a line starting
/// with `}` one level out, the braces of comments and strings not counted.
pub(crate) fn format_cpp(src: &str) -> String {
    let mut out = String::with_capacity(src.len() + src.len() / 4);
    let mut depth: i32 = 0;
    for line in src.lines() {
        let line = line.trim();
        if line.is_empty() {
            out.push('\n');
            continue;
        }
        // the code part: before a `//` comment, outside strings
        let mut code = String::new();
        let mut in_str = false;
        let mut chars = line.chars().peekable();
        while let Some(c) = chars.next() {
            match c {
                '"' => in_str = !in_str,
                '\\' if in_str => {
                    chars.next();
                    continue;
                }
                '/' if !in_str && chars.peek() == Some(&'/') => break,
                _ => {}
            }
            if !in_str {
                code.push(c);
            }
        }
        let opens = code.matches('{').count() as i32;
        let closes = code.matches('}').count() as i32;
        let at = (depth - i32::from(code.starts_with('}'))).max(0);
        for _ in 0..at {
            out.push_str("    ");
        }
        out.push_str(line);
        out.push('\n');
        depth = (depth + opens - closes).max(0);
    }
    out
}

/// The environment variable naming the directory `#[arael(root)]` writes
/// each root's kernels to as it expands, `<dir>/<crate>/<Root>.cu`; a root
/// without a device form gets a file saying why. `cargo arael kernels`
/// sets it.
pub(crate) const KERNELS_DIR_VAR: &str = "ARAEL_KERNELS_DIR";

/// Writes the kernels of the root `root`, `Ok(cpp)`, or why it has none,
/// `Err(why)`, under [`KERNELS_DIR_VAR`] when it is set.
pub(crate) fn dump_kernels(root: &str, kernels: Result<&str, &str>) -> Result<(), String> {
    let Some(dir) = std::env::var_os(KERNELS_DIR_VAR) else {
        return Ok(());
    };
    let krate = std::env::var("CARGO_CRATE_NAME").unwrap_or_else(|_| "crate".to_string());
    write_kernels(std::path::Path::new(&dir), &krate, root, kernels).map(|_| ())
}

/// [`dump_kernels`]'s file: `<dir>/<krate>/<root>.cu`.
fn write_kernels(dir: &std::path::Path, krate: &str, root: &str, kernels: Result<&str, &str>) -> Result<std::path::PathBuf, String> {
    let dir = dir.join(krate);
    let text = match kernels {
        Ok(cpp) => cpp.to_string(),
        Err(why) => {
            let at = crate::registry_site(root).map_or(String::new(), |(f, l)| format!(" ({f}:{l})"));
            format!("// `{root}`{at} has no device form: {why}\n// Its solves assemble on the CPU.\n")
        }
    };
    let path = dir.join(format!("{root}.cu"));
    std::fs::create_dir_all(&dir)
        .and_then(|_| std::fs::write(&path, text))
        .map_err(|e| format!("{KERNELS_DIR_VAR}: cannot write {}: {e}", path.display()))?;
    Ok(path)
}

/// A referenced parameter field a device constraint reads: a parameter
/// whose step is measured from a reference that moves to it after every
/// accepted step.
#[derive(Clone)]
pub(crate) struct DevRef {
    /// Its constraint side.
    pub side: usize,
    /// Its field in the entity.
    pub path: String,
    /// The offset of its step among the entity's parameters.
    pub step: usize,
    pub kind: RefKind,
    /// Whether its reference is in the wide scalar of a narrower root: a
    /// `MixedEulerAngleParam`'s, and a parameter's of the wide scalar.
    pub wide: bool,
}

/// The referenced parameter types the device keeps the reference of
/// (`arael::__gpu::ReferenceKind`).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum RefKind {
    /// An `EulerAngleParam` or a `MixedEulerAngleParam`.
    Euler,
    Quaternion,
    Transform,
    UnitVec,
    SimpleEuler,
    /// A `RecenteredParam` of this many components.
    Value(usize),
    /// A `Param` of the wide scalar and this many components.
    Held(usize),
}

/// Which column of a referenced field's values a leaf reads.
#[derive(Clone, Copy)]
enum RefCol {
    /// The values in F.
    Val,
    /// The values in W.
    ValW,
    /// The derivatives by the step, in F.
    Der,
}

impl RefKind {
    /// The kind of the field `field` of the registered type `ty`, whose
    /// values the device computes ahead of the constraints.
    fn of(ty: &str, field: &str) -> Option<RefKind> {
        let l = crate::registry_lookup(ty)?;
        if l.universal_euler_angle_fields.iter().any(|f| f == field) || l.mixed_euler_angle_fields.iter().any(|(f, _)| f == field) {
            return Some(RefKind::Euler);
        }
        if l.universal_rotvec_fields.iter().any(|f| f == field) {
            return Some(RefKind::Quaternion);
        }
        if l.euler_angle_fields.iter().any(|f| f == field) {
            return Some(RefKind::SimpleEuler);
        }
        match l.fields.iter().find(|(f, _)| f == field)? {
            (_, crate::SymFieldType::Struct(t)) => match t.as_str() {
                // a scaled transform's pose is a transform's, its scale an
                // absolute parameter the atom caches compute
                "TransformParam" | "TransformParamF" | "ScaledTransformParam" | "ScaledTransformParamF" => Some(RefKind::Transform),
                "UnitVecParam" | "UnitVecParamF" => Some(RefKind::UnitVec),
                _ => None,
            },
            _ => None,
        }
    }

    /// The values and the derivatives one entity holds (`ReferenceKind`'s
    /// `values` and `derivatives`).
    fn widths(self) -> (usize, usize) {
        match self {
            RefKind::Euler | RefKind::Quaternion | RefKind::SimpleEuler => (9, 27),
            RefKind::Transform => (12, 45),
            RefKind::UnitVec => (3, 6),
            RefKind::Value(_) | RefKind::Held(_) => (0, 0),
        }
    }

    /// The parameters of the step after its first, as `<var>.<field>`
    /// suffixes: (the first's, the others' with their offsets).
    fn step(self) -> (&'static str, &'static [(&'static str, usize)]) {
        match self {
            RefKind::Euler | RefKind::Quaternion => ("delta.x", &[("delta.y", 1), ("delta.z", 2)]),
            RefKind::Transform => ("w.work().x", &[("w.work().y", 1), ("w.work().z", 2), ("d.work().x", 3), ("d.work().y", 4), ("d.work().z", 5)]),
            RefKind::UnitVec => ("d.work().x", &[("d.work().y", 1)]),
            RefKind::SimpleEuler => ("work().x", &[("work().y", 1), ("work().z", 2)]),
            RefKind::Value(_) | RefKind::Held(_) => ("", &[]),
        }
    }

    /// The column and the offset of the cache `tail` reads (what follows
    /// `<var>.<field>.`), per entity.
    fn leaf(self, tail: &str) -> Option<(RefCol, usize)> {
        fn idx(r: &str) -> Option<(usize, &str)> {
            let r = r.strip_prefix('[')?;
            let close = r.find(']')?;
            let i: usize = r[..close].trim().parse().ok()?;
            (i < 3).then_some((i, &r[close + 1..]))
        }
        fn comp(r: &str) -> Option<usize> {
            match r {
                ".x" => Some(0),
                ".y" => Some(1),
                ".z" => Some(2),
                _ => None,
            }
        }
        // `<name>[r].c`, `<name>[k][r].c`, `<name>.c`, `<name>[k].c`
        let mat = |r: &str| idx(r).and_then(|(row, r)| Some(row * 3 + comp(r)?));
        let dmat = |r: &str| idx(r).and_then(|(k, r)| Some(k * 9 + mat(r)?));
        let dvec = |r: &str| idx(r).and_then(|(k, r)| Some(k * 3 + comp(r)?));
        let (name, rest) = tail.split_at(tail.find(['[', '.']).unwrap_or(tail.len()));
        match (self, name) {
            (RefKind::Euler | RefKind::Quaternion | RefKind::Transform | RefKind::SimpleEuler, "rotation_matrix") => Some((RefCol::Val, mat(rest)?)),
            (RefKind::Euler, "rotation_matrix_wide") => Some((RefCol::ValW, mat(rest)?)),
            (RefKind::Euler | RefKind::Quaternion | RefKind::SimpleEuler, "rotation_matrix_deriv") => Some((RefCol::Der, dmat(rest)?)),
            (RefKind::Transform, "translation") => Some((RefCol::Val, 9 + comp(rest)?)),
            (RefKind::Transform, "rotation_matrix_dw") => Some((RefCol::Der, dmat(rest)?)),
            (RefKind::Transform, "translation_dd") => Some((RefCol::Der, 27 + dvec(rest)?)),
            (RefKind::Transform, "translation_dw") => Some((RefCol::Der, 36 + dvec(rest)?)),
            (RefKind::UnitVec, "unit") => Some((RefCol::Val, comp(rest)?)),
            (RefKind::UnitVec, "unit_d") => Some((RefCol::Der, dvec(rest)?)),
            _ => None,
        }
    }

    /// Whether an accepted step moves the reference and zeroes the step.
    pub(crate) fn recentres(self) -> bool {
        !matches!(self, RefKind::SimpleEuler | RefKind::Held(_))
    }

    fn ident(self) -> TokenStream2 {
        match self {
            RefKind::Euler => quote! { Euler },
            RefKind::Quaternion => quote! { Quaternion },
            RefKind::Transform => quote! { Transform },
            RefKind::UnitVec => quote! { UnitVec },
            RefKind::SimpleEuler => quote! { SimpleEuler },
            RefKind::Value(n) => quote! { Value(#n) },
            RefKind::Held(n) => quote! { Held(#n) },
        }
    }
}

impl DevRef {
    /// The values walk's read of the reference of the field `field`, an
    /// `[f64; N]`; `params` are the entity's parameters. `None` where the
    /// parameters are the value themselves.
    fn read(&self, field: &TokenStream2, params: &[String]) -> Option<TokenStream2> {
        // the components of `value`, the parameters' `<path>.work()<component>`
        let comps = |n: usize, value: TokenStream2| {
            let comps = params[self.step..self.step + n].iter().map(|p| -> TokenStream2 {
                p.rsplit_once(".work()").expect("a parameter's working copy").1.parse().expect("a component")
            });
            quote! { { let __v = #value; [#(::arael::__gpu::leaf_f64(__v #comps)),*] } }
        };
        // a fixed parameter's value; a live one's is its entries, over zero
        let held = |n: usize| comps(n, quote! {
            if #field.index() == u32::MAX { #field.value } else { ::core::default::Default::default() }
        });
        Some(match self.kind {
            RefKind::SimpleEuler if self.wide => held(3),
            RefKind::SimpleEuler => return None,
            RefKind::Held(n) => held(n),
            RefKind::Value(n) => comps(n, quote! { #field.reference() }),
            RefKind::Euler => quote! {
                {
                    let __m = &#field.ref_rotation;
                    let __f = ::arael::__gpu::leaf_f64;
                    [__f(__m[0].x), __f(__m[0].y), __f(__m[0].z), __f(__m[1].x), __f(__m[1].y), __f(__m[1].z), __f(__m[2].x), __f(__m[2].y), __f(__m[2].z)]
                }
            },
            RefKind::Quaternion | RefKind::UnitVec => quote! { #field.__reference_quaternion() },
            RefKind::Transform => quote! { #field.__reference() },
        })
    }

    /// The entity's parameters, `at` among them, that are added to this
    /// reference's value.
    fn adds(&self, at: usize) -> bool {
        let n = match self.kind {
            RefKind::Value(n) | RefKind::Held(n) => n,
            RefKind::SimpleEuler if self.wide => 3,
            _ => 0,
        };
        (self.step..self.step + n).contains(&at)
    }
}

/// A robust loss of a device constraint, over the squared norm of its
/// instance's rows ([`LOSS_ARG_SYM`]): `rho(s)` for the cost kernel, and
/// `rho(s)` and the weight `rho'(s)` with shared statements for the
/// assembly kernel. `off`: the loss at zero rows, `rho(0)`, which an
/// instance behind the assembly kernel's guard adds to the cost; None
/// where it is zero by its form.
pub(crate) struct DevLoss {
    pub cost: (Vec<Intermediate>, E),
    pub gh: (Vec<Intermediate>, E, E),
    pub off: Option<(Vec<Intermediate>, E)>,
}

use crate::constraint::{LOSS_ARG_SYM, WideFields};

/// A CSE temporary's name: `__x3`, `__w1`, `__m2`.
fn is_temp(s: &str) -> bool {
    let rest = s.strip_prefix("__x").or_else(|| s.strip_prefix("__w")).or_else(|| s.strip_prefix("__m"));
    rest.is_some_and(|r| !r.is_empty() && r.bytes().all(|b| b.is_ascii_digit()))
}

/// The leaves `e` reads: its symbols but the CSE's temporaries and the
/// loss's argument, which the kernel computes.
fn syms_of(e: &E, out: &mut BTreeSet<String>) {
    for s in e.symbols() {
        if !is_temp(&s) && s != LOSS_ARG_SYM {
            out.insert(s);
        }
    }
}

fn syms_of_inters(inters: &[Intermediate], out: &mut BTreeSet<String>) {
    each_expr(inters, &mut |e| syms_of(e, out));
}

/// Applies `f` to every expression of `inters`.
fn each_expr(inters: &[Intermediate], f: &mut dyn FnMut(&E)) {
    for it in inters {
        match it {
            Intermediate::Let { expr, .. } => f(expr),
            Intermediate::Match { switch, arms, default, .. } => {
                match switch {
                    arael_sym::cse::Switch::Index(e) | arael_sym::cse::Switch::Sign(e) => f(e),
                }
                for arm in arms.iter().chain(default.iter()) {
                    each_expr(&arm.inters, f);
                    arm.values.iter().for_each(&mut *f);
                }
            }
            Intermediate::Wide { inters, values, .. } => {
                each_expr(inters, f);
                values.iter().for_each(&mut *f);
            }
        }
    }
}

/// The fields of `fields` that `e` reads in the wide scalar: the symbols it
/// takes as `wide(x)`.
fn wide_reads(e: &E, fields: &WideFields, out: &mut BTreeSet<String>) {
    e.map_nodes(&mut |n| {
        if let arael_sym::Expr::Func { name, args, .. } = n.as_ref()
            && name == "wide"
        {
            out.extend(args.iter().flat_map(|a| a.symbols()).filter(|s| fields.read(s).is_some()));
        }
        None
    });
}

/// The value that `sym`, a parameter of the entity `sd`, is added to: a
/// `RecenteredParam`'s reference, or where the field is of the wide scalar
/// (`wide`) the value a fixed parameter keeps in it. Its path in the entity,
/// the offset of its first parameter, its kind and the component. `None`
/// for a parameter that is its value, and for the step of a rotation, a
/// transform or a direction.
fn kept_value(sym: &str, wide: bool, sd: &DevSide) -> Result<Option<(String, usize, RefKind, usize)>, String> {
    let Some((field, _)) = sym.rsplit_once(".work()") else {
        return Ok(None);
    };
    let path = field.strip_prefix(&format!("{}.", sd.var)).expect("a parameter of the entity");
    // the type that holds the parameter, down the path
    let (mut owner, mut parts) = (sd.ty.clone(), path.split('.').peekable());
    let last = loop {
        let part = parts.next().unwrap_or_default();
        if parts.peek().is_none() {
            break part;
        }
        let inner = crate::registry_lookup(&owner).and_then(|l| {
            l.fields.iter().find_map(|(f, t)| match t {
                crate::SymFieldType::Struct(t) | crate::SymFieldType::OptionalStruct(t) if f == part => Some(t.clone()),
                _ => None,
            })
        });
        owner = inner.ok_or_else(|| format!("the parameter `{sym}` is in no registered type"))?;
    };
    let recentered = crate::registry_lookup(&owner).is_some_and(|l| l.spelled_types.iter().any(|(f, ty)| f == last && crate::is_recentered(ty)));
    if !recentered && !wide {
        return Ok(None);
    }
    let steps: &[&str] = match owner.as_str() {
        "TransformParam" | "TransformParamF" | "ScaledTransformParam" | "ScaledTransformParamF" => &["w", "d"],
        "UnitVecParam" | "UnitVecParamF" => &["d"],
        _ => &[],
    };
    if steps.contains(&last) {
        if path.split('.').count() > 2 {
            return Err(format!("`{field}` is the step of a parameter of the wide scalar inside a component, whose reference the device does not keep"));
        }
        return Ok(None);
    }
    let of = format!("{field}.work()");
    let first = sd.params.iter().position(|p| p.starts_with(&of)).expect("the parameter itself");
    let n = sd.params[first..].iter().take_while(|p| p.starts_with(&of)).count();
    let at = sd.params.iter().position(|p| p == sym).expect("a parameter of the entity");
    let kind = match RefKind::of(&sd.ty, path) {
        Some(RefKind::SimpleEuler) => RefKind::SimpleEuler,
        _ if recentered => RefKind::Value(n),
        _ => RefKind::Held(n),
    };
    Ok(Some((path.to_string(), first, kind, at - first)))
}

/// The referenced field a leaf reads a cache of: (side, field, kind,
/// column, offset). `None` for a leaf of no referenced field.
fn reference_leaf(s: &str, sides: &[DevSide]) -> Option<(usize, String, RefKind, RefCol, usize)> {
    let (var, rest) = s.split_once('.')?;
    let (side, sd) = sides.iter().enumerate().find(|(_, sd)| sd.var == var)?;
    let (field, tail) = rest.split_once('.')?;
    let kind = RefKind::of(&sd.ty, field)?;
    let (col, off) = kind.leaf(tail)?;
    Some((side, field.to_string(), kind, col, off))
}

/// True if `field` of the registered type `ty` is a parameter or a
/// component of parameters.
fn parameter_field(ty: &str, field: &str) -> bool {
    crate::registry_lookup(ty).is_some_and(|l| {
        l.param_fields.iter().any(|f| f == field)
            || l.fields.iter().any(|(f, t)| {
                f == field && matches!(t, crate::SymFieldType::Struct(inner) if crate::registry_lookup(inner).is_some_and(|c| c.component))
            })
    })
}

/// True if `field` of the registered type `ty` is a `compute =` field: data
/// Rust code reassigns on every update.
fn compute_field(ty: &str, field: &str) -> bool {
    crate::registry_lookup(ty).is_some_and(|l| l.compute_fields.iter().any(|f| f == field))
}

/// Why the device cannot pack `s` as data: it reads a parameter field of
/// one of the entities, or a component of parameters, other than through
/// the leaves the device computes (the parameters, the referenced fields'
/// caches, the atom caches), or a `compute =` field of an entity or of the
/// root (`root_var` of type `root_ty`), so it would hold the value the
/// solve started from.
fn parameter_state(s: &str, sides: &[DevSide], (root_var, root_ty): (&str, &str)) -> Option<String> {
    let (var, rest) = s.split_once('.')?;
    let field = rest.split(['.', '[']).next()?;
    let side = sides.iter().find(|sd| sd.var == var);
    let ty = match side {
        Some(side) => side.ty.as_str(),
        None if var == root_var => root_ty,
        None => return None,
    };
    if compute_field(ty, field) {
        return Some(format!("the device reads `{s}`, a `compute =` field Rust code reassigns as the parameters move, without computing it"));
    }
    if side.is_none() || !parameter_field(ty, field) {
        return None;
    }
    // a parameter's stored value (`<field>_value` in the body): a solve
    // moves the working copy and stores the value only when it ends, so it
    // is data; a component's update may store its parameters' between steps
    let after = &rest[field.len()..];
    let stored = after == ".value" || after.starts_with(".value.") || after.starts_with(".value[");
    let direct = crate::registry_lookup(ty).is_some_and(|l| l.param_fields.iter().any(|f| f == field));
    if stored && direct {
        return None;
    }
    if after.contains(".value") && !direct {
        return Some(format!("the device reads `{s}`, a stored value inside the component `{var}.{field}`, whose update may move it between steps, without computing it"));
    }
    Some(format!("the device reads `{s}`, which follows the parameters of `{var}.{field}`, without computing it"))
}

/// The read of an optional sub-struct in a body symbol's path:
/// `.as_ref().expect("<message>")`.
const OPTION_READ: &str = ".as_ref().expect(\"";

/// The byte ranges of `path`'s optional reads.
fn option_reads(path: &str) -> Vec<std::ops::Range<usize>> {
    let mut out = Vec::new();
    let mut from = 0;
    while let Some(k) = path[from..].find(OPTION_READ) {
        let start = from + k;
        let end = match path[start + OPTION_READ.len()..].find("\")") {
            Some(e) => start + OPTION_READ.len() + e + 2,
            None => path.len(),
        };
        out.push(start..end);
        from = end;
    }
    out
}

/// A record field's name for the model path `path`, the same in the Rust
/// and the C++ mirrors: the path's optional reads dropped, then letters and
/// digits as they are and every other character `_` and a letter (`_u` for
/// `_`, `_d` for `.`, `_l` / `_r` for `[` / `]`, `_o` / `_c` for `(` / `)`,
/// `_x<hex>_` for the rest), so no two paths take one name:
/// `prior_rot[0].x` is `prior_urot_l0_r_dx`.
pub(crate) fn field_name(path: &str) -> String {
    let mut stripped = String::with_capacity(path.len());
    let mut at = 0;
    for r in option_reads(path) {
        stripped.push_str(&path[at..r.start]);
        at = r.end;
    }
    stripped.push_str(&path[at..]);
    let mut out = String::with_capacity(stripped.len() + 8);
    for ch in stripped.chars() {
        match ch {
            c if c.is_ascii_alphanumeric() => out.push(c),
            '_' => out.push_str("_u"),
            '.' => out.push_str("_d"),
            '[' => out.push_str("_l"),
            ']' => out.push_str("_r"),
            '(' => out.push_str("_o"),
            ')' => out.push_str("_c"),
            c => out.push_str(&format!("_x{:x}_", c as u32)),
        }
    }
    out
}

/// What a leaf symbol reads in the kernel.
enum Leaf {
    /// Parameter `p` of side `s`.
    Param(usize, usize),
    /// Parameter `p` of side `s`, added to component `c` of referenced
    /// field `r`'s value.
    Kept { r: usize, c: usize, s: usize, p: usize },
    /// A cache of referenced field `r`: its column and offset per entity.
    Ref(usize, RefCol, usize),
    /// Instance data column `j`, of those in F or in W.
    Inst(usize, bool),
    /// A field of side `s`'s entity data record.
    Ent(usize, String),
    /// A field of the root's data record.
    Root(String),
    /// An atom cache (`a.rot.sin`), computed from its atom over the
    /// parameters (`sin(a.rot.angle.work())`).
    Atom(E),
}

/// The kernels of a constraint over the entities `sides`, with a cross tile
/// per pair of `pairs`, an instance of `holder`: `gh` and `guard` from the
/// assembly's CSE (per row the residual, then the partials side by side),
/// `cost` from the cost's. `ft` is the root's scalar. `atoms` are the
/// body's atom caches and their atoms (`a.rot.sin`, `sin(a.rot.angle.work())`),
/// `fields` the fields it reads that are of the wide scalar.
#[allow(clippy::too_many_arguments)]
pub(crate) fn device_constraint(
    cid: usize,
    group_key: String,
    ft: &str,
    sides: Vec<DevSide>,
    pairs: Vec<DevPair>,
    holder: String,
    rows: usize,
    gh: (&[Intermediate], &[E]),
    guard: Option<(&[Intermediate], &E)>,
    cost: (&[Intermediate], &[E]),
    loss: Option<&DevLoss>,
    atoms: &[(String, E)],
    fields: &WideFields,
    (root_var, root_ty): (&str, &str),
) -> Result<DevConstraint, String> {
    if ft != "f32" && ft != "f64" {
        return Err(format!("a root of `{ft}` has no device assembly"));
    }
    if let Some(sd) = sides.iter().find(|sd| sd.params.is_empty()) {
        return Err(format!("the entity `{}` has no parameters", sd.var));
    }
    if let Some(p) = pairs.iter().find(|p| p.i >= p.j || p.j >= sides.len()) {
        return Err(format!("the cross tile `{}` joins sides {} and {} of {}", p.block, p.i, p.j, sides.len()));
    }
    let ns: Vec<usize> = sides.iter().map(|sd| sd.params.len()).collect();
    // the leaves each kernel reads
    let mut gh_syms = BTreeSet::new();
    syms_of_inters(gh.0, &mut gh_syms);
    gh.1.iter().for_each(|e| syms_of(e, &mut gh_syms));
    if let Some((pre, q)) = guard {
        syms_of_inters(pre, &mut gh_syms);
        syms_of(q, &mut gh_syms);
    }
    let mut cost_syms = BTreeSet::new();
    syms_of_inters(cost.0, &mut cost_syms);
    cost.1.iter().for_each(|e| syms_of(e, &mut cost_syms));
    if let Some(l) = loss {
        syms_of_inters(&l.gh.0, &mut gh_syms);
        [&l.gh.1, &l.gh.2].into_iter().for_each(|e| syms_of(e, &mut gh_syms));
        syms_of_inters(&l.cost.0, &mut cost_syms);
        syms_of(&l.cost.1, &mut cost_syms);
        if let Some((ints, rho0)) = &l.off {
            syms_of_inters(ints, &mut gh_syms);
            syms_of(rho0, &mut gh_syms);
        }
    }
    // a kernel computing an atom reads its parameters; a referenced field's
    // cache (a transform's pose) is the reference kind's, not an atom
    let atom = |s: &str| {
        if reference_leaf(s, &sides).is_some() {
            return None;
        }
        atoms.iter().find(|(c, _)| c == s).map(|(_, e)| e)
    };
    for syms in [&mut gh_syms, &mut cost_syms] {
        let used: Vec<&E> = syms.iter().filter_map(|s| atom(s)).collect();
        let mut more = BTreeSet::new();
        used.into_iter().for_each(|e| syms_of(e, &mut more));
        syms.append(&mut more);
    }
    let all: BTreeSet<&String> = gh_syms.iter().chain(&cost_syms).collect();
    // the leaves of the wide scalar a kernel holds in W: read as `wide(x)`,
    // or by an atom computed in W
    let mut wide = BTreeSet::new();
    {
        let mut read = |e: &E| wide_reads(e, fields, &mut wide);
        [gh.0, cost.0, guard.map_or(&[], |g| g.0)].into_iter().for_each(|i| each_expr(i, &mut read));
        gh.1.iter().chain(cost.1).chain(guard.map(|g| g.1)).for_each(&mut read);
        if let Some(l) = loss {
            [&l.gh.0, &l.cost.0].into_iter().chain(l.off.as_ref().map(|o| &o.0)).for_each(|i| each_expr(i, &mut read));
            [&l.gh.1, &l.gh.2, &l.cost.1].into_iter().chain(l.off.as_ref().map(|o| &o.1)).for_each(&mut read);
        }
        for s in &all {
            match atom(s) {
                Some(e) if fields.read(s).is_some() => read(&arael_sym::wide(e.clone())),
                Some(e) => read(&fields.apply(e)),
                None => {}
            }
        }
    }
    // classified, the data leaves and the referenced fields numbered in order
    let (mut inst, mut inst_wide): (Vec<String>, Vec<String>) = Default::default();
    let mut ent: Vec<Vec<(String, bool)>> = sides.iter().map(|_| Vec::new()).collect();
    let mut root: Vec<(String, bool)> = Vec::new();
    let mut refs: Vec<DevRef> = Vec::new();
    let mut leaf: std::collections::BTreeMap<String, Leaf> = Default::default();
    let param = |s: &str| sides.iter().enumerate().find_map(|(i, sd)| sd.params.iter().position(|p| p == s).map(|p| (i, p)));
    for s in all {
        let l = if let Some(e) = atom(s) {
            if let Some(d) = e.symbols().into_iter().find(|d| param(d).is_none()) {
                return Err(format!(
                    "the cache `{s}` is computed from `{d}`, not a parameter of the constraint's entities \
                     (the device computes caches over parameters alone, not data a component's update may move)"
                ));
            }
            Leaf::Atom(e.clone())
        } else if let Some((side, p)) = param(s) {
            let wide = fields.read(s).is_some();
            match kept_value(s, wide, &sides[side])? {
                Some((path, step, kind, c)) => {
                    let r = refs.iter().position(|r| r.side == side && r.path == path).unwrap_or_else(|| {
                        refs.push(DevRef { side, path, step, kind, wide });
                        refs.len() - 1
                    });
                    Leaf::Kept { r, c, s: side, p }
                }
                None => Leaf::Param(side, p),
            }
        } else if let Some((side, path, kind, col, off)) = reference_leaf(s, &sides) {
            let r = match refs.iter().position(|r| r.side == side && r.path == path) {
                Some(r) => r,
                None => {
                    // the step: its entity's parameters at `<var>.<field>.<first>`
                    // and after
                    let sd = &sides[side];
                    let (first, rest) = kind.step();
                    let name = |suffix: &str| format!("{}.{}.{}", sd.var, path, suffix);
                    let step = sd.params.iter().position(|p| *p == name(first))
                        .ok_or_else(|| format!("`{}.{}` has no step among its entity's parameters", sd.var, path))?;
                    if let Some((p, _)) = rest.iter().find(|(p, k)| sd.params.get(step + k) != Some(&name(p))) {
                        return Err(format!("`{}.{}`'s step is not in order among its entity's parameters at `{p}`", sd.var, path));
                    }
                    let mixed = crate::registry_lookup(&sd.ty).is_some_and(|l| l.mixed_euler_angle_fields.iter().any(|(f, _)| *f == path));
                    refs.push(DevRef { side, path, step, kind, wide: mixed || fields.read(s).is_some() });
                    refs.len() - 1
                }
            };
            Leaf::Ref(r, col, off)
        } else {
            if let Some(why) = parameter_state(s, &sides, (root_var, root_ty)) {
                return Err(why);
            }
            let (var, path) = s.split_once('.').unwrap_or((s.as_str(), ""));
            let side = sides.iter().position(|sd| sd.var == var);
            match side {
                Some(side) if !path.is_empty() => {
                    ent[side].push((path.to_string(), wide.contains(s)));
                    Leaf::Ent(side, field_name(path))
                }
                _ if var == root_var && !path.is_empty() => {
                    root.push((path.to_string(), wide.contains(s)));
                    Leaf::Root(field_name(path))
                }
                _ => {
                    let to = if wide.contains(s) { &mut inst_wide } else { &mut inst };
                    to.push(s.clone());
                    Leaf::Inst(to.len() - 1, wide.contains(s))
                }
            }
        };
        leaf.insert(s.clone(), l);
    }
    let names: std::collections::BTreeMap<String, String> = leaf.keys().enumerate().map(|(i, s)| (s.clone(), format!("__l{i}"))).collect();
    let pair_sides: Vec<(usize, usize)> = pairs.iter().map(|p| (p.i, p.j)).collect();
    let cpp = cpp_kernels(cid, ft, &holder, (&ns, &pair_sides), rows, &leaf, &names, &refs, (&gh_syms, &cost_syms), gh, guard, cost, loss, (fields, &wide))?;
    Ok(DevConstraint { group_key, sides, pairs, holder, inst, inst_wide, ent, root, refs, cpp, cid, rows, filter: None, site: (String::new(), 0), source: String::new() })
}

/// The kernels of [`device_constraint`] in C++
/// (`arael-gpu/kernels/assembly.cpp` is compiled in front of them): every
/// column of the model's block `B` is read through the layout table `L`, a
/// launch parameter, by the constraint's own column names. `ns` are the sides'
/// parameters, `pairs` the sides of each cross tile; a leaf read is
/// commented with its symbol as the attribute of the constraint of
/// `holder` writes it. Of the `fields` of the wide scalar the leaves of
/// `wide` are held in W, the others rounded to F as they are read.
#[allow(clippy::too_many_arguments)]
fn cpp_kernels(
    cid: usize,
    ft: &str,
    holder: &str,
    (ns, pairs): (&[usize], &[(usize, usize)]),
    rows: usize,
    leaf: &std::collections::BTreeMap<String, Leaf>,
    names: &std::collections::BTreeMap<String, String>,
    refs: &[DevRef],
    (gh_syms, cost_syms): (&BTreeSet<String>, &BTreeSet<String>),
    gh: (&[Intermediate], &[E]),
    guard: Option<(&[Intermediate], &E)>,
    cost: (&[Intermediate], &[E]),
    loss: Option<&DevLoss>,
    (fields, wide): (&WideFields, &BTreeSet<String>),
) -> Result<String, String> {
    // where each side's partials start in a row
    let offs: Vec<usize> = ns.iter().scan(1, |at, &n| {
        let o = *at;
        *at += n;
        Some(o)
    }).collect();
    // the loss's argument is the kernel's local of that name
    let map = |s: &str| -> Option<String> {
        if s == LOSS_ARG_SYM {
            Some(s.to_string())
        } else {
            names.get(s).cloned()
        }
    };
    // of an atom computed in W, what is held in F converted
    let map_wide = |s: &str| -> Option<String> {
        let name = names.get(s)?;
        Some(if wide.contains(s) { name.clone() } else { format!("((W){name})") })
    };
    // a leaf's type and the read that gives it
    let read = |s: &str| -> Result<(&'static str, String), String> {
        let (w, of_wide) = (wide.contains(s), fields.read(s).is_some());
        let ty = if w { "W" } else { "F" };
        // a value stored in `at`: in W where some kernel holds it so
        let stored = |at: String| (ty, if of_wide && !w { format!("(F){at}") } else { at });
        let step = |i: usize, p: usize| format!("COL(B, F, C{cid}_EV{i})[s{i} * {}u + {p}u]", ns[i]);
        Ok(match leaf[s] {
            Leaf::Param(i, p) if w => ("W", format!("(W){}", step(i, p))),
            Leaf::Param(i, p) => ("F", step(i, p)),
            Leaf::Kept { r, c, s: i, p } => {
                let n = match refs[r].kind {
                    RefKind::Value(n) | RefKind::Held(n) => n,
                    _ => 3,
                };
                let sum = |t: &str| format!("COL(B, {t}, C{cid}_REFR{r})[s{i} * {n}u + {c}u] + ({t}){}", step(i, p));
                match (refs[r].wide, w) {
                    (false, _) => ("F", format!("(F)({})", sum("V"))),
                    (true, true) => ("W", sum("W")),
                    (true, false) => ("F", format!("(F)({})", sum("W"))),
                }
            }
            Leaf::Ref(r, col, off) => {
                let i = refs[r].side;
                let (nv, nd) = refs[r].kind.widths();
                match col {
                    RefCol::Val if !w => ("F", format!("COL(B, F, C{cid}_VAL{r})[s{i} * {nv}u + {off}u]")),
                    RefCol::Val | RefCol::ValW => ("W", format!("COL(B, W, C{cid}_VALW{r})[s{i} * {nv}u + {off}u]")),
                    RefCol::Der => ("F", format!("COL(B, F, C{cid}_DER{r})[s{i} * {nd}u + {off}u]")),
                }
            }
            Leaf::Inst(j, false) => ("F", format!("COL(B, F, C{cid}_D{j})[o]")),
            Leaf::Inst(j, true) => ("W", format!("COL(B, W, C{cid}_DW{j})[o]")),
            Leaf::Ent(i, ref f) => stored(format!("COL(B, C{cid}_Rec{i}, C{cid}_DATA{i})[s{i}].{f}")),
            Leaf::Root(ref f) => stored(format!("COL(B, RootData, ROOT)[0].{f}")),
            Leaf::Atom(ref e) if of_wide => {
                let v = e.to_cpp_wide("W", &map_wide).map_err(|e| e.0)?;
                (ty, if w { v } else { format!("(F)({v})") })
            }
            Leaf::Atom(ref e) => ("F", fields.apply(e).to_cpp_in(ft, "W", &map).map_err(|e| e.0)?),
        })
    };
    // the atoms after the parameters they read
    let lets = |syms: &BTreeSet<String>| -> Result<String, String> {
        let (atoms, plain): (Vec<&String>, Vec<&String>) = syms.iter().partition(|s| matches!(leaf[*s], Leaf::Atom(_)));
        plain.into_iter().chain(atoms)
            .map(|s| {
                let (t, e) = read(s)?;
                Ok(format!("const {t} {} = {e}; // {}\n", names[s], shown(s, holder)))
            })
            .collect()
    };
    // wide blocks in W, the kernel's wide scalar (wide.h)
    let stmts = |inters: &[Intermediate]| -> Result<String, String> {
        inters.iter().map(|i| i.to_cpp_in(ft, "W", &map).map_err(|e| e.0)).collect()
    };
    let expr = |e: &E| -> Result<String, String> { e.to_cpp_in(ft, "W", &map).map_err(|e| e.0) };
    let prologue = |b: &str| {
        let slots: String = (0..ns.len()).map(|i| format!("const u32 s{i} = COL({b}, u32, C{cid}_S{i})[o];\n")).collect();
        format!("const u32 o = global_x();\nCACC c = 0.0f;\nif (o < n) {{\n{slots}")
    };
    // the linearization: per instance its record, R rows of the residual
    // and the sides' derivatives, zero where the guard drops it
    let n_partials: usize = ns.iter().sum();
    let stride = 1 + n_partials;
    let recw = rows * stride;
    let mut body = stmts(gh.0)?;
    for ri in 0..rows {
        let r = expr(&gh.1[ri * stride])?;
        body.push_str(&format!("rec[{}] = {r};\n", ri * stride));
        for p in 0..n_partials {
            let d = expr(&gh.1[ri * stride + 1 + p])?;
            body.push_str(&format!("rec[{}] = {d};\n", ri * stride + 1 + p));
        }
    }
    // Under a loss the cost is rho(s) of the rows' squared norm s, and the
    // record is scaled by
    // sqrt(rho'(s)) (zero where rho' is not positive, as the CPU's
    // Jacobian rows are): the reducers' sums of its products are then the
    // CPU's rho'(s)-weighted gradient and Hessian. In a block of its own,
    // so the loss's temporaries do not meet the body's. Behind the guard,
    // as the CPU's assembly skips the loss where the rows are off; there
    // the cost takes the loss at zero, rho(0), as the cost kernel's does.
    let costs = match loss {
        Some(l) => {
            body.push_str(&format!("F {LOSS_ARG_SYM} = (F)0.0f;\n"));
            for ri in 0..rows {
                body.push_str(&format!("{LOSS_ARG_SYM} += rec[{0}] * rec[{0}];\n", ri * stride));
            }
            body.push_str(&format!(
                "{{\n{}c += (CACC)({});\nconst F __lw = {};\nconst F __sw = __lw > (F)0.0f ? sqrt(__lw) : (F)0.0f;\n\
                 #pragma unroll\nfor (u32 k = 0; k < {recw}u; k++) rec[k] *= __sw;\n}}\n",
                stmts(&l.gh.0)?,
                expr(&l.gh.1)?,
                expr(&l.gh.2)?
            ));
            String::new()
        }
        None => (0..rows).map(|ri| format!("c += (CACC)rec[{0}] * (CACC)rec[{0}];\n", ri * stride)).collect(),
    };
    let gh_code = match guard {
        Some((pre, q)) => {
            let off = match loss.and_then(|l| l.off.as_ref()) {
                Some((ints, rho0)) => format!(" else {{\n{}c += (CACC)({});\n}}", stmts(ints)?, expr(rho0)?),
                None => String::new(),
            };
            format!("{}if ({} >= 0.0f) {{\n{body}}}{off}\n", stmts(pre)?, expr(q)?)
        }
        None => body,
    };
    // the record out, narrower than `rec`: per row the residual, then each
    // side's partials up to its width, where the record's geometry
    // (C<c>_RGEO: the row stride, then per side its partials' offset in a
    // row and their count) puts them; straight-line, so that `rec` stays in
    // registers. A pointer per row and side: its partials at constant
    // offsets from it.
    let mut out = format!(
        "GLOBAL const u32* RESTRICT geo = COL(B, u32, C{cid}_RGEO);\nconst u32 rs = geo[0];\n\
         GLOBAL F* out = COL_MUT(B, F, C{cid}_REC) + o * ({rows}u * rs);\n"
    );
    for i in 0..ns.len() {
        out.push_str(&format!("const u32 so{i} = geo[{}], sw{i} = geo[{}];\n", 1 + 2 * i, 2 + 2 * i));
    }
    for ri in 0..rows {
        out.push_str(&format!("{{\nGLOBAL F* row = out + {ri}u * rs;\nrow[0] = rec[{}];\n", ri * stride));
        for (i, (&n, &off)) in ns.iter().zip(&offs).enumerate() {
            out.push_str(&format!("GLOBAL F* d{i} = row + so{i};\n"));
            for k in 0..n {
                out.push_str(&format!("if ({k}u < sw{i}) d{i}[{k}] = rec[{}];\n", ri * stride + off + k));
            }
        }
        out.push_str("}\n");
    }
    let gh_kernel = format!(
        "// C{cid}'s linearization, a thread per instance: its record of {rows} row{} (the residual, then each side's\n\
         // partials up to its last parameter live in some entity) and its block's part of the cost\n\
         KERNEL_THREADS(256) void __dk{cid}_gh(GLOBAL u8* RESTRICT B, TABLE_PARAM(ArgLayout) L, u32 n) {{\n{}// the leaves the body reads\n{}\
         F rec[{recw}];\n#pragma unroll\nfor (u32 k = 0; k < {recw}u; k++) rec[k] = (F)0.0f;\n// the body: the rows and their partials\n{gh_code}{costs}\
         // the record out\n{out}\
         }}\nSHARED CACC arael_sh[256];\ncost_partial(COL_MUT(B, CACC, C{cid}_PART), c, arael_sh, thread_x(), block_x());\n}}\n",
        if rows == 1 { "" } else { "s" },
        prologue("B"),
        lets(gh_syms)?
    );
    // the sums of the records: the cost, each side's entities, each pair's
    // cross tiles
    let mut reduce = format!(
        "// C{cid}: its cost parts summed into the cost\n\
         KERNEL_THREADS(256) void __dk{cid}_csum(GLOBAL const u8* RESTRICT B, TABLE_PARAM(ArgLayout) L, GLOBAL W* RESTRICT cost, u32 parts) {{\n\
         SHARED CACC arael_sh[256];\ncost_sum(COL(B, CACC, C{cid}_PART), parts, cost, arael_sh, thread_x());\n}}\n"
    );
    // a sum takes the record's geometry (C<c>_RGEO) as arguments: the row
    // stride and its sides' partials' offsets in a row
    for (i, &n) in ns.iter().enumerate() {
        reduce.push_str(&format!(
            "\n// C{cid}, side {i}: each entity's tile and gradient, summed over its instances' records, a thread per live entry\n\
             // ({n} parameters)\n\
             KERNEL_THREADS(256) void __dk{cid}_r{i}(GLOBAL const u8* RESTRICT B, TABLE_PARAM(ArgLayout) L, GLOBAL V* RESTRICT h, GLOBAL V* RESTRICT g, u32 rstride, u32 roff, u32 slots, u32 nlive) {{\n\
             reduce_entity<{n}u, {rows}u>(COL(B, F, C{cid}_REC), COL(B, u32, C{cid}_OFF{i}), COL(B, u32, C{cid}_INST{i}), \
             COL(B, u32, C{cid}_IDX{i}), COL(B, u32, C{cid}_TILE{i}), COL(B, u32, C{cid}_ELIVE{i}), h, g, rstride, roff, slots, nlive, global_x());\n}}\n"
        ));
        reduce.push_str(&format!(
            "\n// C{cid}, side {i}, for wide entities of many instances: a warp per entity and chunk of live entries\n\
             KERNEL_THREADS(256) void __dk{cid}_rw{i}(GLOBAL const u8* RESTRICT B, TABLE_PARAM(ArgLayout) L, GLOBAL V* RESTRICT h, GLOBAL V* RESTRICT g, u32 rstride, u32 roff, u32 slots, u32 nlive) {{\n\
             reduce_entity_warp<{n}u, {rows}u>(COL(B, F, C{cid}_REC), COL(B, u32, C{cid}_OFF{i}), COL(B, u32, C{cid}_INST{i}), \
             COL(B, u32, C{cid}_IDX{i}), COL(B, u32, C{cid}_TILE{i}), COL(B, u32, C{cid}_ELIVE{i}), h, g, rstride, roff, slots, nlive, global_x());\n}}\n"
        ));
        let ne = n * (n + 1) / 2 + n;
        reduce.push_str(&format!(
            "\n// C{cid}, side {i}, for entities of many instances: a block of `threads` (a multiple of WARP, at most 256) per entity\n\
             KERNEL_THREADS(256) void __dk{cid}_rb{i}(GLOBAL const u8* RESTRICT B, TABLE_PARAM(ArgLayout) L, GLOBAL V* RESTRICT h, GLOBAL V* RESTRICT g, u32 rstride, u32 roff, u32 slots, u32 threads) {{\n\
             SHARED V arael_rsh[(256u / WARP) * {ne}u];\n\
             reduce_entity_block<{n}u, {rows}u>(COL(B, F, C{cid}_REC), COL(B, u32, C{cid}_OFF{i}), COL(B, u32, C{cid}_INST{i}), \
             COL(B, u32, C{cid}_IDX{i}), COL(B, u32, C{cid}_TILE{i}), h, g, arael_rsh, rstride, roff, slots, block_x(), thread_x(), threads);\n}}\n"
        ));
    }
    for (p, &(i, j)) in pairs.iter().enumerate() {
        let (ni, nj) = (ns[i], ns[j]);
        reduce.push_str(&format!(
            "\n// C{cid}, cross tile {p} (sides {i} and {j}): each tile summed over its instances' products, a thread per tile and chunk of CROSS_CHUNK live entries\n\
             KERNEL_THREADS(256) void __dk{cid}_x{p}(GLOBAL const u8* RESTRICT B, TABLE_PARAM(ArgLayout) L, GLOBAL V* RESTRICT h, u32 rstride, u32 roffa, u32 roffb, u32 slots, u32 nlive) {{\n\
             reduce_cross<{ni}u, {nj}u, {rows}u, CROSS_CHUNK>(COL(B, F, C{cid}_REC), COL(B, u32, C{cid}_XOFF{p}), COL(B, u32, C{cid}_XINST{p}), \
             COL(B, u32, C{cid}_S{i}), COL(B, u32, C{cid}_S{j}), COL(B, u32, C{cid}_IDX{i}), COL(B, u32, C{cid}_TILE{i}), \
             COL(B, u32, C{cid}_IDX{j}), COL(B, u32, C{cid}_TILE{j}), COL(B, u32, C{cid}_TILEX{p}), COL(B, u32, C{cid}_XLIVE{p}), h, \
             rstride, roffa, roffb, slots, nlive, global_x());\n}}\n"
        ));
        reduce.push_str(&format!(
            "\n// C{cid}, cross tile {p}, for cross slots of many instances: a warp per tile and chunk of live entries\n\
             KERNEL_THREADS(256) void __dk{cid}_xw{p}(GLOBAL const u8* RESTRICT B, TABLE_PARAM(ArgLayout) L, GLOBAL V* RESTRICT h, u32 rstride, u32 roffa, u32 roffb, u32 slots, u32 nlive) {{\n\
             reduce_cross_warp<{ni}u, {nj}u, {rows}u>(COL(B, F, C{cid}_REC), COL(B, u32, C{cid}_XOFF{p}), COL(B, u32, C{cid}_XINST{p}), \
             COL(B, u32, C{cid}_S{i}), COL(B, u32, C{cid}_S{j}), COL(B, u32, C{cid}_IDX{i}), COL(B, u32, C{cid}_TILE{i}), \
             COL(B, u32, C{cid}_IDX{j}), COL(B, u32, C{cid}_TILE{j}), COL(B, u32, C{cid}_TILEX{p}), COL(B, u32, C{cid}_XLIVE{p}), h, \
             rstride, roffa, roffb, slots, nlive, global_x());\n}}\n"
        ));
    }
    // the cost: the rows alone, or rho of their squared norm
    let mut cbody = stmts(cost.0)?;
    if loss.is_some() {
        cbody.push_str(&format!("F {LOSS_ARG_SYM} = (F)0.0f;\n"));
    }
    for (ri, r) in cost.1.iter().enumerate() {
        let r = expr(r)?;
        cbody.push_str(&match loss {
            Some(_) => format!("const F r{ri} = {r};\n{LOSS_ARG_SYM} += r{ri} * r{ri};\n"),
            None => format!("const F r{ri} = {r};\nc += (CACC)r{ri} * (CACC)r{ri};\n"),
        });
    }
    if let Some(l) = loss {
        cbody.push_str(&format!("{{\n{}c += (CACC)({});\n}}\n", stmts(&l.cost.0)?, expr(&l.cost.1)?));
    }
    let cost_kernel = format!(
        "// C{cid}'s cost alone, at a trial point: the rows without their partials\n\
         KERNEL_THREADS(256) void __dk{cid}_cost(GLOBAL u8* RESTRICT B, TABLE_PARAM(ArgLayout) L, u32 n) {{\n{}{}{cbody}}}\nSHARED CACC arael_sh[256];\ncost_partial(COL_MUT(B, CACC, C{cid}_PART), c, arael_sh, thread_x(), block_x());\n}}\n",
        prologue("B"),
        lets(cost_syms)?
    );
    Ok(format!("{gh_kernel}\n{reduce}\n{cost_kernel}"))
}

/// One walk of the root's device head, as the root's emission hands it over:
/// loops around a body, the outermost over the slots `__r` (`(u32, u32)`,
/// first and end) of its container, everything below a slot in full.
pub(crate) struct DevWalk {
    /// The outermost container's slots, a `u32` expression over `self`.
    pub units: TokenStream2,
    /// The bodies run under the slots `__r` at most (an arena's free slots
    /// count too), a `u64` expression over `self`.
    pub under: TokenStream2,
    pub walk: Box<dyn Fn(&TokenStream2) -> TokenStream2>,
}

/// The walks over a constraint's instances, one per containment path. Their
/// body reads the instance as `__frine`, its entities, its parents and the
/// root by the names the body and the plan's block places use.
pub(crate) struct DevGroup {
    pub walks: Vec<DevWalk>,
}

/// A data record of the image (an entity table's or the root's): its fields
/// in order, those in W first, then those in F, padded to 16 bytes, as a
/// Rust struct and a C++ struct of the same layout.
struct Record {
    /// Of the fields in W: (field name, model path).
    wide: Vec<(String, String)>,
    /// Of the fields in F.
    fields: Vec<(String, String)>,
    /// The values of F that fill it up.
    pad: usize,
}

impl Record {
    /// The record of the data paths `paths`, each with whether a constraint
    /// reads it in W; a path met twice is one field (paths of one name
    /// differ at most in their optional reads, which read the same field).
    fn new(paths: &[(String, bool)], ft: &str) -> Record {
        let mut all: Vec<(String, String, bool)> = Vec::new();
        for (p, w) in paths {
            let f = field_name(p);
            match all.iter_mut().find(|(n, ..)| *n == f) {
                Some((.., wide)) => *wide |= w,
                None => all.push((f, p.clone(), *w)),
            }
        }
        let of = |wide: bool| all.iter().filter(|(.., w)| *w == wide).map(|(f, p, _)| (f.clone(), p.clone())).collect::<Vec<_>>();
        let (wide, fields) = (of(true), of(false));
        let size = if ft == "f64" { 8 } else { 4 };
        let pad = (16 - (8 * wide.len() + size * fields.len()) % 16) % 16 / size;
        Record { wide, fields, pad }
    }

    fn is_empty(&self) -> bool {
        self.wide.is_empty() && self.fields.is_empty()
    }

    fn bytes(&self, ft: &str) -> usize {
        8 * self.wide.len() + (self.fields.len() + self.pad) * if ft == "f64" { 8 } else { 4 }
    }

    /// The C++ struct, `name`, a field per line commented with its model
    /// path, after the comment `what`.
    fn cpp(&self, name: &str, what: &str) -> String {
        if self.is_empty() {
            return String::new();
        }
        let mut s = format!("{}struct alignas(16) {name} {{\n", comment_lines(what, " "));
        for (t, fields) in [("W", &self.wide), ("F", &self.fields)] {
            for (f, p) in fields {
                s.push_str(&format!("{t} {f}; // {p}\n"));
            }
        }
        if self.pad > 0 {
            s.push_str(&format!("F _pad[{}]; // to 16 bytes\n", self.pad));
        }
        s.push_str("};\n\n");
        s
    }

    /// The Rust struct, `name`, with its `Pod` implementation.
    fn rust(&self, name: &syn::Ident, scalar: &syn::Type) -> TokenStream2 {
        if self.is_empty() {
            return quote! {};
        }
        let idents = |fields: &[(String, String)]| fields.iter().map(|(f, _)| format_ident!("{}", f)).collect::<Vec<_>>();
        let (ws, fs) = (idents(&self.wide), idents(&self.fields));
        let pad = self.pad;
        let pad_field = (pad > 0).then(|| quote! { _pad: [#scalar; #pad], });
        quote! {
            #[repr(C)]
            #[derive(Clone, Copy)]
            #[allow(non_camel_case_types)]
            #[doc(hidden)]
            pub struct #name { #( #ws: u64, )* #( #fs: #scalar, )* #pad_field }
            // SAFETY: `repr(C)`, the 8-byte values first, then scalars of
            // one type, padded by hand to a multiple of 16 bytes: no
            // padding bytes, any bit pattern valid.
            unsafe impl ::arael::__gpu::bytemuck::Zeroable for #name {}
            unsafe impl ::arael::__gpu::bytemuck::Pod for #name {}
        }
    }

    /// The record's value with each field read from `acc.<path>` through
    /// the values walk's writer `__w`, which counts the leaves' bits. A path
    /// through an optional sub-struct reads NaN where it is `None`: every
    /// entity's record is written, but only the instances a guard keeps
    /// read it, and an unguarded read turns the kernel's values NaN where
    /// the CPU's panics.
    fn value(&self, name: &syn::Ident, acc: &TokenStream2, scalar: &syn::Type) -> TokenStream2 {
        // the leaf at a model path through `leaf`, `none` where it is behind
        // an absent sub-struct
        let read = |p: &str, leaf: TokenStream2, none: TokenStream2| -> TokenStream2 {
            let ranges = option_reads(p);
            if ranges.is_empty() {
                let read: syn::Expr = syn::parse_str(&format!("__acc.{p}")).expect("a data path is an expression");
                return quote! { __w.#leaf(#read) };
            }
            // each optional read as `.as_ref()?` in a closure
            let mut chained = String::with_capacity(p.len());
            let mut at = 0;
            for r in ranges {
                chained.push_str(&p[at..r.start]);
                chained.push_str(".as_ref()?");
                at = r.end;
            }
            chained.push_str(&p[at..]);
            let read: syn::Expr = syn::parse_str(&format!("__acc.{chained}")).expect("a data path is an expression");
            quote! {
                match (|| ::core::option::Option::Some(__w.#leaf(#read)))() {
                    ::core::option::Option::Some(__v) => __v,
                    ::core::option::Option::None => #none,
                }
            }
        };
        let wide = self.wide.iter().map(|(f, p)| {
            let (f, v) = (format_ident!("{}", f), read(p, quote! { wide_leaf }, quote! { __w.wide_bits(f64::NAN) }));
            quote! { #f: #v, }
        });
        let fields = self.fields.iter().map(|(f, p)| {
            let (f, v) = (format_ident!("{}", f), read(p, quote! { leaf }, quote! { f64::NAN }));
            quote! { #f: (#v) as #scalar, }
        });
        let pad = self.pad;
        let pad_field = (pad > 0).then(|| quote! { _pad: [0.0 as #scalar; #pad], });
        quote! {
            {
                let __acc = #acc;
                #name { #(#wide)* #(#fields)* #pad_field }
            }
        }
    }
}

/// The device items of a root whose every constraint has a device form,
/// and their C++ (the root's `device_cpp`). The cost sums in the root's
/// scalar, or with `cost_f64` in the wide one; a `par` root's walks may run
/// on several threads. `entity_walks(type)` are the walks over the entities
/// of `type`, in slot order, their body reading one as `__ent`;
/// `idx_stmts(type, acc, idx)` fills `idx` with the parameters' global
/// indices of the entity `acc`.
pub(crate) fn device_root(
    root_name: &syn::Ident,
    ft: &str,
    (cost_f64, par): (bool, bool),
    constraints: &[DevConstraint],
    groups: &std::collections::BTreeMap<String, DevGroup>,
    entity_walks: &dyn Fn(&str) -> Vec<DevWalk>,
    idx_stmts: &dyn Fn(&str, &TokenStream2, &syn::Ident) -> Vec<TokenStream2>,
) -> (TokenStream2, String) {
    let scalar: syn::Type = syn::parse_str(ft).unwrap();
    // the device's numbering of the entity tables, referenced fields and
    // cross arrays the constraints read; per entity table its type, self
    // block field, parameters (paths in the entity) and data paths
    struct Entity {
        ty: String,
        hb: String,
        params: Vec<String>,
        data: Vec<(String, bool)>,
    }
    let mut entities: Vec<Entity> = Vec::new();
    let mut references: Vec<(usize, DevRef)> = Vec::new();
    let mut crosses: Vec<(String, String)> = Vec::new();
    let mut root_data: Vec<(String, bool)> = Vec::new();
    let entity_of = |entities: &mut Vec<Entity>, s: &DevSide, data: &[(String, bool)]| -> usize {
        let e = match entities.iter().position(|en| en.ty == s.ty && en.hb == s.hb) {
            Some(e) => e,
            None => {
                let prefix = format!("{}.", s.var);
                let params = s.params.iter().map(|p| p.strip_prefix(&prefix).expect("a parameter of the side's entity").to_string()).collect();
                entities.push(Entity { ty: s.ty.clone(), hb: s.hb.clone(), params, data: Vec::new() });
                entities.len() - 1
            }
        };
        for d in data {
            if !entities[e].data.contains(d) {
                entities[e].data.push(d.clone());
            }
        }
        e
    };
    struct Ids {
        /// Per side its entity table.
        sides: Vec<usize>,
        /// Per pair its sides and its cross array.
        pairs: Vec<(usize, usize, usize)>,
        refs: Vec<usize>,
    }
    let mut ids: Vec<Ids> = Vec::new();
    for c in constraints {
        let sides: Vec<usize> = c.sides.iter().zip(&c.ent).map(|(sd, ent)| entity_of(&mut entities, sd, ent)).collect();
        let pairs = c
            .pairs
            .iter()
            .map(|p| {
                let x = match crosses.iter().position(|(h, bl)| *h == p.holder && *bl == p.block) {
                    Some(x) => x,
                    None => {
                        crosses.push((p.holder.clone(), p.block.clone()));
                        crosses.len() - 1
                    }
                };
                (p.i, p.j, x)
            })
            .collect();
        let refs = c
            .refs
            .iter()
            .map(|rf| {
                let e = sides[rf.side];
                match references.iter().position(|(re, r)| *re == e && r.path == rf.path) {
                    Some(r) => r,
                    None => {
                        references.push((e, rf.clone()));
                        references.len() - 1
                    }
                }
            })
            .collect();
        for d in &c.root {
            if !root_data.contains(d) {
                root_data.push(d.clone());
            }
        }
        ids.push(Ids { sides, pairs, refs });
    }
    // the records and their mirrors
    let records: Vec<Record> = entities.iter().map(|en| Record::new(&en.data, ft)).collect();
    let root_record = Record::new(&root_data, ft);
    let rec_ident = |e: usize| format_ident!("__{}DevE{}", root_name, e);
    let root_ident = format_ident!("__{}DevRoot", root_name);
    let rust_records: Vec<TokenStream2> = records.iter().enumerate().map(|(e, r)| r.rust(&rec_ident(e), &scalar)).collect();
    let rust_root = root_record.rust(&root_ident, &scalar);
    let entity_bytes: Vec<usize> = records.iter().map(|r| r.bytes(ft)).collect();
    let root_bytes = root_record.bytes(ft);

    let ref_shape: Vec<TokenStream2> = references
        .iter()
        .map(|(e, r)| {
            let (step, kind, wide) = (r.step, r.kind.ident(), r.wide);
            quote! { ::arael::__gpu::DeviceReference { entity: #e, step: #step, kind: ::arael::__gpu::ReferenceKind::#kind, wide: #wide } }
        })
        .collect();
    let entity_n: Vec<usize> = entities.iter().map(|e| e.params.len()).collect();
    let n_cross = crosses.len();
    let cshape: Vec<TokenStream2> = constraints.iter().zip(&ids).map(|(c, id)| {
        let (nd, nw, rows, sides) = (c.inst.len(), c.inst_wide.len(), c.rows, &id.sides);
        let pairs = id.pairs.iter().map(|(i, j, x)| quote! { (#i, #j, #x) });
        quote! { ::arael::__gpu::DeviceConstraint { data: #nd, wide_data: #nw, rows: #rows, sides: vec![#(#sides),*], pairs: vec![#(#pairs),*] } }
    }).collect();
    // the C++: a header naming the root and its tables, the records, then
    // the kernels, each constraint's column and record names aliased to the
    // root's numbering, which the host's layout table follows; every piece
    // commented with the model's names and source sites
    let site = |ty: &str| crate::registry_site(ty).map_or(String::new(), |(f, l)| format!(" ({f}:{l})"));
    let mut cpp = format!(
        "// Device assembly of the root `{root_name}`{}, generated by #[arael::model].\n\
         // Compiled after arael-gpu's kernels/assembly.cpp: F is {ft}, W the wide scalar of the sums.\n\
         // A column is read as COL(B, type, name), through the layout table L at the start of the block B.\n\
         //\n",
        site(&root_name.to_string())
    );
    cpp.push_str(&format!(
        "// CACC: the scalar of the cost's terms and sums, {}.\ntypedef {} CACC;\n//\n",
        if cost_f64 { "the wide one (the root's `cost_f64`)" } else { "the root's (V)" },
        if cost_f64 { "W" } else { "V" }
    ));
    cpp.push_str("// Entity tables, a row per entity in slot order: E<e>_EV its parameter values, E<e>_IDX their\n\
                  // global indices, E<e>_TILE its Hessian tile, E<e>_DATA its data record E<e>Data.\n");
    for (e, en) in entities.iter().enumerate() {
        cpp.push_str(&format!("//   E{e}: `{}`{}, self block `{}`, parameters: {}\n", en.ty, site(&en.ty), en.hb, en.params.join(", ")));
    }
    if !references.is_empty() {
        cpp.push_str("// Referenced fields, a row per entity of their table: R<r>_VAL their values in F, R<r>_VALW in W,\n\
                      // R<r>_DER their derivatives by the step, R<r>_REFR their references.\n");
        for (r, (e, rf)) in references.iter().enumerate() {
            let kind = match rf.kind {
                RefKind::Value(n) => format!("a RecenteredParam of {n}"),
                RefKind::Held(n) => format!("a Param of {n}, its value where fixed and zero elsewhere"),
                kind => format!("a {}", kind.ident()),
            };
            cpp.push_str(&format!("//   R{r}: `{}.{}`, of E{e}, {kind}{}\n", entities[*e].ty, rf.path, if rf.wide { ", its reference in W" } else { "" }));
        }
    }
    if !crosses.is_empty() {
        cpp.push_str("// Cross tile arrays, X<x>_TILE a cross block's Hessian tile:\n");
        for (x, (holder, block)) in crosses.iter().enumerate() {
            cpp.push_str(&format!("//   X{x}: `{holder}.{block}`\n"));
        }
    }
    cpp.push('\n');
    for (e, r) in records.iter().enumerate() {
        let ty = &entities[e].ty;
        cpp.push_str(&r.cpp(&format!("E{e}Data"), &format!("E{e}Data: per `{ty}`{} of E{e}, the data the constraints read", site(ty))));
    }
    cpp.push_str(&root_record.cpp("RootData", &format!("RootData: the data of the root `{root_name}` the constraints read")));
    let rule = format!("//{}\n", "-".repeat(98));
    for (c, id) in constraints.iter().zip(&ids) {
        let k = c.cid;
        let at = if c.site.0.is_empty() { String::new() } else { format!(" ({}:{})", c.site.0, c.site.1) };
        cpp.push_str(&format!("{rule}// C{k}: a constraint of `{}`{at}, {} row{}\n", c.holder, c.rows, if c.rows == 1 { "" } else { "s" }));
        cpp.push_str(&comment_lines(&c.source, "   "));
        cpp.push_str("// Sides, in the order of a row's partials:\n");
        for (i, (sd, e)) in c.sides.iter().zip(&id.sides).enumerate() {
            cpp.push_str(&format!("//   {i}: `{}`, E{e}: {}\n", sd.var, sd.params.join(", ")));
        }
        for (p, (i, j, x)) in id.pairs.iter().enumerate() {
            cpp.push_str(&format!("// Cross tile {p}: sides {i} and {j}, X{x}\n"));
        }
        for (name, inst) in [("D", &c.inst), ("DW", &c.inst_wide)] {
            for (j, d) in inst.iter().enumerate() {
                cpp.push_str(&format!("// Instance data {name}{j}: {}\n", shown(d, &c.holder)));
            }
        }
        for (lr, (rf, &r)) in c.refs.iter().zip(&id.refs).enumerate() {
            cpp.push_str(&format!("// Referenced field {lr}: `{}.{}`, R{r}\n", c.sides[rf.side].var, rf.path));
        }
        cpp.push_str(&format!("{rule}// C{k}'s names of the root's columns\n"));
        let mut alias = |local: &str, root: String| cpp.push_str(&format!("#define ARAEL_COL_C{k}_{local} ARAEL_COL_{root}\n"));
        for (i, e) in id.sides.iter().enumerate() {
            for col in ["EV", "IDX", "TILE", "DATA"] {
                alias(&format!("{col}{i}"), format!("E{e}_{col}"));
            }
        }
        for (p, (_, _, x)) in id.pairs.iter().enumerate() {
            alias(&format!("TILEX{p}"), format!("X{x}_TILE"));
        }
        for (lr, &r) in id.refs.iter().enumerate() {
            alias(&format!("VAL{lr}"), format!("R{r}_VAL"));
            alias(&format!("VALW{lr}"), format!("R{r}_VALW"));
            alias(&format!("DER{lr}"), format!("R{r}_DER"));
            if (0..c.sides[c.refs[lr].side].params.len()).any(|p| c.refs[lr].adds(p)) {
                alias(&format!("REFR{lr}"), format!("R{r}_REFR"));
            }
        }
        for (i, e) in id.sides.iter().enumerate() {
            if !c.ent[i].is_empty() {
                cpp.push_str(&format!("typedef E{e}Data C{k}_Rec{i};\n"));
            }
        }
        cpp.push('\n');
        cpp.push_str(&c.cpp);
        cpp.push('\n');
    }
    let cpp = format_cpp(&cpp);

    // the walks: per entity table and per constraint group, one per
    // containment path, each its shape, its bodies under a slot range, and
    // the structure and values passes over one
    let idx_ident = format_ident!("__idx");
    let mut shapes: Vec<TokenStream2> = Vec::new();
    let mut unders: Vec<TokenStream2> = Vec::new();
    let mut structure_walks: Vec<TokenStream2> = Vec::new();
    let mut values_walks: Vec<TokenStream2> = Vec::new();
    // per entity table its indices in slot order; its fixed values,
    // references and data record
    for (e, en) in entities.iter().enumerate() {
        let (hb, n, ty) = (format_ident!("{}", en.hb), en.params.len(), &en.ty);
        let fill = idx_stmts(&en.ty, &quote! { __ent }, &idx_ident);
        let msg = format!("{ty}: the device numbers the entities in container order, as the block markers are");
        let structure = quote! {
            let mut __idx = [u32::MAX; #n];
            #(#fill)*
            assert!(__s.entity(__ent.#hb.slot(), __idx), #msg);
        };
        // a fixed parameter that is added to a kept value is all in the
        // value
        let mine = || references.iter().filter(|(re, _)| *re == e);
        let reads: Vec<TokenStream2> = en.params.iter().enumerate().map(|(k, p)| {
            if mine().any(|(_, rf)| rf.adds(k)) {
                return quote! { 0.0 };
            }
            let read: syn::Expr = syn::parse_str(&format!("__ent.{p}")).expect("a parameter path is an expression");
            quote! { __w.leaf(#read) as #scalar }
        }).collect();
        let fixed = quote! {
            {
                let __v = [#(#reads),*];
                __w.fixed(#e, __n, __v);
            }
        };
        let refs: Vec<TokenStream2> = references.iter().enumerate().filter(|(_, (re, _))| *re == e).filter_map(|(r, (_, rf))| {
            let field: syn::Expr = syn::parse_str(&format!("__ent.{}", rf.path)).expect("a referenced field path");
            let read = rf.read(&quote! { #field }, &en.params)?;
            Some(quote! { __w.reference(#r, __n, #read); })
        }).collect();
        let data = (!records[e].is_empty()).then(|| {
            let value = records[e].value(&rec_ident(e), &quote! { __ent }, &scalar);
            quote! {
                {
                    let __v = #value;
                    __w.entity_data(#e, __n, __v);
                }
            }
        });
        let changed = format!("{ty}: the model has other entities than its structure: it changed without LmSession::invalidate()");
        let values = quote! {
            assert!(__n < __slots.end, #changed);
            #fixed
            #(#refs)*
            #data
            __n += 1;
        };
        for w in entity_walks(&en.ty) {
            let units = &w.units;
            shapes.push(quote! { ::arael::__gpu::DeviceWalk { units: #units, over: ::arael::__gpu::WalkOver::Entities(#e) } });
            unders.push(w.under.clone());
            structure_walks.push((w.walk)(&structure));
            let walk = (w.walk)(&values);
            values_walks.push(quote! {
                let __slots = __w.slots(#e);
                let mut __n = __slots.start;
                #walk
                assert_eq!(__n, __slots.end, #changed);
            });
        }
    }
    // the root's record of data
    let values_root = (!root_record.is_empty()).then(|| {
        let value = root_record.value(&root_ident, &quote! { self }, &scalar);
        quote! {
            let __v = #value;
            __w.root_data(__v);
        }
    });
    for (key, g) in groups {
        let mine: Vec<&DevConstraint> = constraints.iter().filter(|c| c.group_key == *key).collect();
        if mine.is_empty() {
            continue;
        }
        // per constraint its keep flags and its kept instances' words: the
        // sides' slots, then the pairs' cross slots
        let structure: Vec<TokenStream2> = mine.iter().map(|c| {
            let cid = c.cid;
            let words = c
                .sides
                .iter()
                .map(|sd| {
                    let slot = &sd.slot;
                    quote! { #slot.slot() }
                })
                .chain(c.pairs.iter().map(|p| {
                    let access = &p.access;
                    quote! { #access.slot() }
                }));
            let cond = c.filter.clone().unwrap_or_else(|| quote! { true });
            quote! {
                if __s.keep(#cid, #cond) {
                    __s.row(#cid, [#(#words),*]);
                }
            }
        }).collect();
        // per kept instance its data
        let at = |c: &DevConstraint| (format_ident!("__keep{}", c.cid), format_ident!("__i{}", c.cid), format_ident!("__row{}", c.cid));
        let values: Vec<TokenStream2> = mine.iter().map(|c| {
            let cid = c.cid;
            let (keep, i, row) = at(c);
            let reads = |inst: &[String]| inst.iter().map(|d| syn::parse_str(d).expect("a data leaf is an expression")).collect::<Vec<syn::Expr>>();
            let (narrow, wide) = (reads(&c.inst), reads(&c.inst_wide));
            let write = (!narrow.is_empty() || !wide.is_empty()).then(|| quote! {
                let __v = [#( __w.leaf(#narrow) as #scalar ),*];
                let __wide = [#( __w.wide_leaf(#wide) ),*];
                __w.instance(#cid, #row, __v, __wide);
            });
            let msg = format!("{}: the model has more instances than its structure: it changed without LmSession::invalidate()", c.holder);
            quote! {
                {
                    let __k = *#keep.get(#i).expect(#msg);
                    #i += 1;
                    if __k {
                        #write
                        #row += 1;
                    }
                }
            }
        }).collect();
        let starts: Vec<TokenStream2> = mine.iter().map(|c| {
            let cid = c.cid;
            let (keep, i, row) = at(c);
            quote! { let (#keep, mut #row) = __w.instances(#cid); let mut #i = 0usize; }
        }).collect();
        let ends: Vec<TokenStream2> = mine.iter().map(|c| {
            let (keep, i, _) = at(c);
            let fewer = format!("{}: the model has fewer instances than its structure: it changed without LmSession::invalidate()", c.holder);
            quote! { assert_eq!(#i, #keep.len(), #fewer); }
        }).collect();
        let cids: Vec<usize> = mine.iter().map(|c| c.cid).collect();
        for w in &g.walks {
            let units = &w.units;
            shapes.push(quote! { ::arael::__gpu::DeviceWalk { units: #units, over: ::arael::__gpu::WalkOver::Instances(&[#(#cids),*]) } });
            unders.push(w.under.clone());
            structure_walks.push((w.walk)(&quote! { #(#structure)* }));
            let walk = (w.walk)(&quote! { #(#values)* });
            values_walks.push(quote! { #(#starts)* #walk #(#ends)* });
        }
    }
    let arms = |bodies: &[TokenStream2]| -> TokenStream2 {
        let k = 0..bodies.len();
        quote! { match __walk { #(#k => { #bodies })* _ => unreachable!("the root has no walk {}", __walk), } }
    };
    let (unders, structure_walks, values_walks) = (arms(&unders), arms(&structure_walks), arms(&values_walks));
    // as the sweeps run: through `run_indexed`, whose `Sync` bound a `par`
    // root meets already
    let run = if par {
        quote! { ::arael::store::run_indexed(self, __threads > 1, &mut vec![(); __threads], |__root, _, _| __task(__root)); }
    } else {
        quote! { (0..__threads).for_each(|_| __task(self)); }
    };
    let root_str = root_name.to_string();
    let items = quote! {
        ::arael::__gpu_items! {
            #(#rust_records)*
            #rust_root

            impl ::arael::__gpu::DeviceRoot<#scalar> for #root_name {
                fn device_shape(&self) -> ::arael::__gpu::DeviceShape {
                    ::arael::__gpu::DeviceShape {
                        entities: vec![#(#entity_n),*],
                        references: vec![#(#ref_shape),*],
                        crosses: #n_cross,
                        constraints: vec![#(#cshape),*],
                        entity_data: vec![#(#entity_bytes),*],
                        root_data: #root_bytes,
                    }
                }

                fn device_update(&mut self, __params: &[#scalar]) {
                    arael::model::Model::__update_params::<_, false>(self, __params);
                }

                fn device_walks(&self) -> ::std::vec::Vec<::arael::__gpu::DeviceWalk> {
                    vec![#(#shapes),*]
                }

                #[allow(unused_variables, clippy::all)]
                fn device_under(&self, __walk: usize, __r: (u32, u32)) -> u64 {
                    #unders
                }

                #[allow(unused_variables, clippy::all)]
                fn device_structure(&self, __walk: usize, __r: (u32, u32), __s: &mut ::arael::__gpu::StructurePart<'_>) {
                    use arael::utils::{Float as _, SelectIndex as _};
                    use arael::store::Leaves as _;
                    #structure_walks
                }

                #[allow(unused_variables, unused_mut, clippy::all)]
                fn device_values(&self, __walk: usize, __r: (u32, u32), __w: &mut ::arael::__gpu::DeviceWriter<'_, #scalar>) {
                    use arael::utils::{Float as _, SelectIndex as _};
                    use arael::store::Leaves as _;
                    #values_walks
                }

                #[allow(unused_variables, clippy::all)]
                fn device_root_data(&self, __w: &mut ::arael::__gpu::DeviceWriter<'_, #scalar>) {
                    use arael::utils::{Float as _, SelectIndex as _};
                    use arael::store::Leaves as _;
                    #values_root
                }

                fn device_threaded(&self) -> bool {
                    #par
                }

                fn device_run(&self, __threads: usize, __task: &(dyn Fn(&dyn ::arael::__gpu::DeviceRoot<#scalar>) + ::core::marker::Sync)) {
                    #run
                }

                fn device_cpp(&self) -> &'static str {
                    #cpp
                }

                fn device_name(&self) -> &'static str {
                    #root_str
                }

                fn device_restore<'r>(&mut self, refs: &mut dyn FnMut(u32) -> Option<arael::model::Reference<'r>>) {
                    arael::model::Model::set_references(self, refs);
                }
            }
        }
    };
    (items, cpp)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("arael-macros-device-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn format_cpp_indents_by_braces_outside_comments_and_strings() {
        let src = "void k() {\nif (a) {\nx = \"{\";\n} else {\n// a } in a comment\ny = 1; // and { here\n}\n\nswitch (i) {\ncase 0: {\nz = 2;\n} break;\n}\n}\n";
        let want = "void k() {\n    if (a) {\n        x = \"{\";\n    } else {\n        // a } in a comment\n        y = 1; // and { here\n    }\n\n    switch (i) {\n        case 0: {\n            z = 2;\n        } break;\n    }\n}\n";
        assert_eq!(format_cpp(src), want);
    }

    #[test]
    fn attribute_text_reads_the_whole_attribute_dedented() {
        let dir = scratch("attr");
        let file = dir.join("m.rs");
        std::fs::write(
            &file,
            "mod m {\n    #[arael(constraint(hb, {\n        let s = \"]\"; // ]\n        [a.x - 1.0]\n    }))]\n    struct A;\n    #[arael(constraint(hb, {\n",
        )
        .unwrap();
        let f = file.to_str().unwrap();
        assert_eq!(
            attribute_text(f, 2).as_deref(),
            Some("#[arael(constraint(hb, {\n    let s = \"]\"; // ]\n    [a.x - 1.0]\n}))]")
        );
        assert_eq!(attribute_text(f, 7), None, "an attribute that does not close");
        assert_eq!(attribute_text(dir.join("none.rs").to_str().unwrap(), 1), None);
    }

    #[test]
    fn a_comment_line_ending_in_a_backslash_does_not_continue() {
        assert_eq!(comment_lines("a \\\nb", "   "), "//   a \\ //\n//   b\n");
    }

    #[test]
    fn instance_fields_show_as_the_attribute_names_them() {
        assert_eq!(shown("__frine.mf2r[0].x", "SFrine"), "sfrine.mf2r[0].x");
        assert_eq!(shown("pose.pos.work().x", "SFrine"), "pose.pos.work().x");
    }

    #[test]
    fn kernels_are_written_per_crate_and_root() {
        let dir = scratch("dump");
        let path = write_kernels(&dir, "tests_a", "Scene", Ok("// kernels\n")).unwrap();
        assert_eq!(path, dir.join("tests_a").join("Scene.cu"));
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "// kernels\n");
        let path = write_kernels(&dir, "tests_a", "Other", Err("a `coo` pair has no device form yet")).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.starts_with("// `Other` has no device form: a `coo` pair has no device form yet\n"), "{text}");
    }
}
