//! Constraint attribute: typed symbolic expression interpreter and code generator.
//!
//! Interprets constraint body expressions at compile time using arael-sym types,
//! differentiates symbolically, and generates compiled evaluate code.

use proc_macro2::TokenStream as TokenStream2;
use quote::quote;
use syn::{Expr, Stmt, Pat};
use std::collections::{BTreeMap, HashMap, HashSet};

use arael_sym::{self, E, vect2sym, vect3sym, matrix2sym, matrix3sym, quaternsym};

use crate::{registry_lookup, SymFieldType, extract_wrapper_inner};

// ---------------------------------------------------------------------------
// Typed symbolic value
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub enum SymVal {
    Scalar(E),
    /// A tuple or array literal, or a typed function's tuple result: only
    /// destructured by `let (a, b) = ...` or taken as the residual rows.
    Tuple(Vec<SymVal>),
    Vec2(vect2sym),
    Vec3(vect3sym),
    Mat2(arael_sym::geo::matrix2sym),
    Mat3(matrix3sym),
    Quat(quaternsym),
    /// N-dimensional vector. NEVER of dim 2 or 3: every production site
    /// narrows those to Vec2/Vec3 (see `narrow_vec`), so the fixed-type
    /// ops and `.x`/`.y` access compose.
    VecN(arael_sym::vectsym),
    /// R x C matrix. Never 2x2 or 3x3 (narrowed to Mat2/Mat3).
    MatN(arael_sym::matrixsym),
    /// Universal euler angles: composed ea for .x/.y/.z, composed rotation for .rotation_matrix()
    UniversalEulerAngles {
        ea: vect3sym,       // get_euler_angles(R_ref * rotation(ea_delta))
        rot: matrix3sym,    // R_ref * rotation(ea_delta)
    },
    /// A `TransformParam` / `ScaledTransformParam` field read as a value:
    /// `*` acts on a point or composes, `inv()` inverts (lazily), and the
    /// parts read back. Built from the field's already-bound parts, so
    /// every derivative through it redirects to the Jacobian caches.
    Transform(arael_sym::geo::transform3sym),
}

impl SymVal {
    fn type_name(&self) -> &'static str {
        match self {
            SymVal::Scalar(_) => "scalar",
            SymVal::Tuple(_) => "tuple",
            SymVal::Vec2(_) => "vec2",
            SymVal::Vec3(_) => "vec3",
            SymVal::Mat2(_) => "mat2",
            SymVal::Mat3(_) => "mat3",
            SymVal::Quat(_) => "quat",
            SymVal::VecN(_) => "vect<N>",
            SymVal::MatN(_) => "matrix<R, C>",
            SymVal::UniversalEulerAngles { .. } => "universal_euler_angles",
            SymVal::Transform(_) => "transform",
        }
    }
}

/// Wrap a symbolic vector, narrowing dims 2/3 to the fixed types.
fn narrow_vec(v: arael_sym::vectsym) -> SymVal {
    match v.e.len() {
        2 => SymVal::Vec2(vect2sym::from_components(v.e[0].clone(), v.e[1].clone())),
        3 => SymVal::Vec3(vect3sym::from_components(
            v.e[0].clone(), v.e[1].clone(), v.e[2].clone())),
        _ => SymVal::VecN(v),
    }
}

/// Wrap a symbolic matrix, narrowing 2x2 / 3x3 to the fixed types.
fn narrow_mat(m: arael_sym::matrixsym) -> SymVal {
    match (m.nrows(), m.ncols()) {
        (2, 2) => SymVal::Mat2(arael_sym::geo::matrix2sym {
            rows: [
                vect2sym::from_components(m.rows[0].e[0].clone(), m.rows[0].e[1].clone()),
                vect2sym::from_components(m.rows[1].e[0].clone(), m.rows[1].e[1].clone()),
            ],
        }),
        (3, 3) => SymVal::Mat3(matrix3sym {
            rows: std::array::from_fn(|i| vect3sym::from_components(
                m.rows[i].e[0].clone(), m.rows[i].e[1].clone(), m.rows[i].e[2].clone())),
        }),
        _ => SymVal::MatN(m),
    }
}

fn widen_vec2(v: &vect2sym) -> arael_sym::vectsym {
    arael_sym::vectsym::from_components(vec![v.x.clone(), v.y.clone()])
}

fn widen_vec3(v: &vect3sym) -> arael_sym::vectsym {
    arael_sym::vectsym::from_components(vec![v.x.clone(), v.y.clone(), v.z.clone()])
}

fn widen_mat2(m: &arael_sym::geo::matrix2sym) -> arael_sym::matrixsym {
    arael_sym::matrixsym::from_rows(m.rows.iter().map(widen_vec2).collect())
}

fn widen_mat3(m: &matrix3sym) -> arael_sym::matrixsym {
    arael_sym::matrixsym::from_rows(m.rows.iter().map(widen_vec3).collect())
}

/// Accessor of a param field's working value: `work()`, or
/// `work_euler_angles()` on a `QuaternionParam`.
fn work_call(field: &str, rotvec_fields: &[String]) -> &'static str {
    if rotvec_fields.iter().any(|f| f == field) { "work_euler_angles()" } else { "work()" }
}

// ---------------------------------------------------------------------------
// Constraint context
// ---------------------------------------------------------------------------

/// Generated body of `__precompute_symbolic`: numeric evaluation of every
/// `#[arael(symbolic = ...)]` field and every declared `#[arael(deriv = ...)]`
/// cache, shared through one CSE pass. Called wherever the model refreshes
/// its computed fields, so generated constraint code can read the fields
/// (and their deriv caches) instead of re-deriving the expressions per
/// observation.
pub(crate) fn generate_symbolic_precompute(
    type_name: &str,
    fields: &[(String, SymFieldType)],
    param_fields: &[String],
    rotvec_fields: &[String],
    symbolic_fields: &[(String, String)],
    deriv_fields: &[(String, String, String)],
    scalar_generic: Option<&str>,
) -> syn::Result<TokenStream2> {
    if symbolic_fields.is_empty() {
        return Ok(TokenStream2::new());
    }
    let sp = proc_macro2::Span::call_site();
    let mut scratch = ConstraintCtx::new();
    for (fname, sft) in fields {
        if matches!(sft,
            SymFieldType::Skip
            | SymFieldType::Struct(_)
            | SymFieldType::OptionalStruct(_)) { continue; }
        let is_param = param_fields.iter().any(|p| p == fname);
        let base = if is_param {
            format!("self.{}.{}", fname, work_call(fname, rotvec_fields))
        } else {
            format!("self.{}", fname)
        };
        scratch.bindings.insert(fname.clone(), ConstraintCtx::make_sym_val(&base, sft));
        if is_param {
            scratch.bindings.insert(format!("{}_value", fname),
                ConstraintCtx::make_sym_val(&format!("self.{}.value", fname), sft));
        }
    }
    // (assignment target, component expression, Some(by-param) for
    // deriv-cache entries), values in declaration order then deriv-cache
    // entries. Everything stays fully inline (no reads of the just-written
    // fields), so the CSE below owns all the sharing and the emission order
    // cannot go stale.
    let mut assigns: Vec<(String, E, Option<String>)> = Vec::new();
    let mut sym_vals: Vec<(String, SymVal)> = Vec::new();
    for (fname, expr_str) in symbolic_fields {
        let parsed: Expr = syn::parse_str(expr_str).map_err(|e| {
            syn::Error::new(sp, format!(
                "symbolic = expression on `{}.{}` does not parse: {}",
                type_name, fname, e))
        })?;
        let val = eval_expr(&parsed, &mut scratch).map_err(|e| {
            syn::Error::new(e.span(), format!(
                "symbolic = expression on `{}.{}`: {}", type_name, fname, e))
        })?;
        let comps = symval_components(&val).ok_or_else(|| syn::Error::new(sp,
            format!("symbolic field `{}.{}`: only scalar, vec2 and vec3 \
                     shapes can be precomputed", type_name, fname)))?;
        for (suffix, e) in &comps {
            assigns.push((format!("self.{}{}", fname, suffix), e.clone(), None));
        }
        sym_vals.push((fname.clone(), val.clone()));
        scratch.bindings.insert(fname.clone(), val);
    }
    for (dfield, of, by) in deriv_fields {
        let Some((_, of_val)) = sym_vals.iter().find(|(n, _)| n == of) else {
            return Err(syn::Error::new(sp, format!(
                "`{}.{}`: deriv `of = {}` must name a `symbolic =` field",
                type_name, dfield, of)));
        };
        let by_sft = fields.iter()
            .find(|(n, _)| n == by)
            .filter(|_| param_fields.iter().any(|p| p == by))
            .map(|(_, t)| t);
        let work = work_call(by, rotvec_fields);
        let with = |names: &[&str]| -> Vec<String> {
            names.iter().map(|c| format!("self.{}.{}.{}", by, work, c)).collect()
        };
        let dvars: Vec<String> = match by_sft {
            Some(SymFieldType::Scalar) => vec![format!("self.{}.{}", by, work)],
            Some(SymFieldType::Vec2) => with(&["x", "y"]),
            Some(SymFieldType::Vec3) => with(&["x", "y", "z"]),
            _ => return Err(syn::Error::new(sp, format!(
                "`{}.{}`: deriv `by = {}` must name a scalar, vec2 or vec3 \
                 param field", type_name, dfield, by))),
        };
        let comps = symval_components(of_val).expect("of is a precomputed shape");
        for (k, dvar) in dvars.iter().enumerate() {
            for (suffix, e) in &comps {
                assigns.push((format!("self.{}[{}]{}", dfield, k, suffix),
                    e.diff(dvar.as_str()), Some(by.clone())));
            }
        }
    }
    let mut exprs: Vec<E> = assigns.iter().map(|(_, e, _)| e.clone()).collect();
    finish_batch(&mut exprs, sp, true)?;
    let (inters, outs) = arael_sym::cse_scoped(&exprs);
    // In a generic `T: Float` struct an unsuffixed literal cannot infer
    // its type; emit every literal through a local conversion closure.
    // The closure's explicit return type pins each `__c(lit)` to the
    // scalar parameter -- a generic helper fn would leave `__c(x) * t`
    // with an unresolved `?F: Mul<T>` obligation instead of `?F = T`.
    let generic = scalar_generic.is_some();
    let emit = |e: &E| -> syn::Result<Expr> {
        parse_sym_code(&if generic { e.to_rust_generic() } else { e.to_rust("") })
    };
    let mut stmts: Vec<TokenStream2> = Vec::new();
    if let Some(sg) = scalar_generic {
        let sg = syn::Ident::new(sg, sp);
        stmts.push(quote! {
            #[allow(unused_variables)]
            let __c = |v: f64| -> #sg { #sg::from(v).unwrap() };
        });
    }
    stmts.push(quote! { use arael::utils::{Float as _, SelectIndex as _}; });
    stmts.extend(cse_stmts(&inters, if generic { None } else { Some("") })?);
    // update_self can run before serialization assigns indices. The
    // optimization flag also tells us which derivatives to fill then.
    let mut guarded: std::collections::BTreeMap<String, Vec<TokenStream2>> =
        std::collections::BTreeMap::new();
    for ((lhs, _, by), out) in assigns.iter().zip(&outs) {
        let lhs_expr: Expr = syn::parse_str(lhs).map_err(|e| syn::Error::new(sp,
            format!("internal: bad precompute target `{}`: {}", lhs, e)))?;
        let code = emit(out)?;
        let assign = quote! { #lhs_expr = #code; };
        match by {
            None => stmts.push(assign),
            Some(b) => guarded.entry(b.clone()).or_default().push(assign),
        }
    }
    for (by, group) in guarded {
        let by_id = syn::Ident::new(&by, sp);
        stmts.push(quote! {
            if self.#by_id.optimize {
                #(#group)*
            }
        });
    }
    Ok(quote! {
        /// Refresh `symbolic =` field values and declared `deriv =` caches
        /// from the current parameters. Generated; called by the update and
        /// deserialize paths.
        #[doc(hidden)]
        pub fn __precompute_symbolic(&mut self) {
            #(#stmts)*
        }
    })
}

/// The scalar components of a symbolic value, each with the suffix its
/// field-read symbol carries ("" for a scalar) -- the same suffixes the
/// runtime type indexes by, so a component doubles as an assignment
/// target (`self.rot[0].x`). None for shapes the symbolic-field cache
/// does not support.
fn symval_components(v: &SymVal) -> Option<Vec<(&'static str, E)>> {
    Some(match v {
        SymVal::Scalar(e) => vec![("", e.clone())],
        SymVal::Vec2(v2) => vec![(".x", v2.x.clone()), (".y", v2.y.clone())],
        SymVal::Vec3(v3) => vec![(".x", v3.x.clone()), (".y", v3.y.clone()), (".z", v3.z.clone())],
        SymVal::Mat2(m) => vec![
            ("[0].x", m.rows[0].x.clone()), ("[0].y", m.rows[0].y.clone()),
            ("[1].x", m.rows[1].x.clone()), ("[1].y", m.rows[1].y.clone()),
        ],
        SymVal::Mat3(m) => vec![
            ("[0].x", m.rows[0].x.clone()), ("[0].y", m.rows[0].y.clone()), ("[0].z", m.rows[0].z.clone()),
            ("[1].x", m.rows[1].x.clone()), ("[1].y", m.rows[1].y.clone()), ("[1].z", m.rows[1].z.clone()),
            ("[2].x", m.rows[2].x.clone()), ("[2].y", m.rows[2].y.clone()), ("[2].z", m.rows[2].z.clone()),
        ],
        SymVal::Quat(q) => vec![
            (".t", q.t.clone()),
            (".v.x", q.v.x.clone()), (".v.y", q.v.y.clone()), (".v.z", q.v.z.clone()),
        ],
        // Dynamic dims cannot carry 'static suffixes; symbolic-field
        // caching of N-dimensional values is unsupported.
        SymVal::VecN(_) | SymVal::MatN(_) => return None,
        SymVal::UniversalEulerAngles { .. } | SymVal::Transform(_) | SymVal::Tuple(_) =>
            return None,
    })
}

/// Rebuild a symbolic value of `shape`'s kind from replacement components.
fn symval_from_components(shape: &SymVal, mut comps: Vec<E>) -> SymVal {
    let c = |i: usize| comps[i].clone();
    match shape {
        SymVal::Scalar(_) => SymVal::Scalar(comps.remove(0)),
        SymVal::Vec2(_) => SymVal::Vec2(vect2sym::from_components(c(0), c(1))),
        SymVal::Vec3(_) => SymVal::Vec3(vect3sym::from_components(c(0), c(1), c(2))),
        SymVal::Mat2(_) => SymVal::Mat2(matrix2sym::from_elements(c(0), c(1), c(2), c(3))),
        SymVal::Mat3(_) => SymVal::Mat3(matrix3sym::from_elements(
            c(0), c(1), c(2), c(3), c(4), c(5), c(6), c(7), c(8))),
        SymVal::Quat(_) => SymVal::Quat(quaternsym {
            t: c(0),
            v: vect3sym::from_components(c(1), c(2), c(3)),
        }),
        SymVal::VecN(_) | SymVal::MatN(_) | SymVal::UniversalEulerAngles { .. }
        | SymVal::Transform(_) | SymVal::Tuple(_) =>
            unreachable!("guarded by symval_components"),
    }
}

/// `pose.tr2w` read as a value: when a dotted body path lands on a field
/// of one of the transform builtins, the transform built from that
/// field's already-bound parts (`rotation_matrix`, `translation`,
/// `scale_factor`). Those bindings are the `cached()`-wrapped values the
/// seeding pass made, so a derivative through the transform redirects to
/// the `deriv =` caches exactly as a hand-written body's does. `None`
/// for any other path.
fn transform_at_path(ctx: &ConstraintCtx, path: &str) -> syn::Result<Option<SymVal>> {
    let mut segs = path.split('.');
    let head = segs.next().unwrap_or("");
    let Some(mut cur) = ctx.entity_vars.get(head).cloned() else { return Ok(None) };
    let mut leaf: Option<String> = None;
    for seg in segs {
        let Some(layout) = registry_lookup(&cur) else { return Ok(None) };
        let Some((_, sft)) = layout.fields.iter().find(|(n, _)| n == seg) else {
            return Ok(None);
        };
        match sft {
            SymFieldType::Struct(inner) | SymFieldType::OptionalStruct(inner) => {
                cur = inner.clone();
                leaf = Some(inner.clone());
            }
            _ => return Ok(None),
        }
    }
    let scaled = match leaf.as_deref() {
        Some("TransformParam") | Some("TransformParamF") => false,
        Some("ScaledTransformParam") | Some("ScaledTransformParamF") => true,
        _ => return Ok(None),
    };
    let part = |name: &str| -> syn::Result<SymVal> {
        ctx.bindings.get(&format!("{}.{}", path, name)).cloned().ok_or_else(|| {
            syn::Error::new(proc_macro2::Span::call_site(),
                format!("internal: transform part `{}.{}` is not bound", path, name))
        })
    };
    let (SymVal::Mat3(rot), SymVal::Vec3(t)) = (part("rotation_matrix")?, part("translation")?)
    else {
        return Err(syn::Error::new(proc_macro2::Span::call_site(),
            format!("internal: transform parts of `{}` have the wrong shapes", path)));
    };
    let v = if scaled {
        let SymVal::Scalar(s) = part("scale_factor")? else {
            return Err(syn::Error::new(proc_macro2::Span::call_site(),
                format!("internal: `{}.scale_factor` is not a scalar", path)));
        };
        arael_sym::geo::transform3sym::scaled(rot, t, s)
    } else {
        arael_sym::geo::transform3sym::rigid(rot, t)
    };
    Ok(Some(SymVal::Transform(v)))
}

struct ConstraintCtx {
    // variable name -> SymVal
    bindings: HashMap<String, SymVal>,
    // Entity variables (heads of pre-registered dotted paths) and their
    // registered type names. Drives field-path validation: a dotted path
    // starting at a known entity that is neither pre-registered nor a
    // skip/opaque field is a typo, reported with a suggestion instead of
    // being spliced into generated code as a free symbol.
    entity_vars: HashMap<String, String>,
    // User `let` binding names. Lets shadow pre-registered entity paths
    // (Rust semantics), so field lookup consults these before the dotted
    // binding table.
    lets: std::collections::HashSet<String>,
    // Poisoned path prefixes: a body path equal to a prefix (or starting
    // with `prefix.`) that resolved to no registered binding errors with
    // the recorded message instead of the generic fallback. Carries the
    // targeted diagnostics for `parent.` misuse: a parent Param read, a
    // `parent.parent.` chain, or `parent.` where no parent binding exists.
    poisoned: Vec<(String, String)>,
    // Substitutions collected while registering bindings: cached() units of
    // symbolic component fields (values and declared deriv caches), resolved
    // after differentiation to precomputed field reads -- the same pattern
    // as the rotation-matrix substitutions.
    subs: Vec<(arael_sym::E, arael_sym::E)>,
    // The typed `#[arael::function]`s being evaluated, innermost last:
    // their bodies see only their own parameters and `let`s, and a
    // function may not call itself.
    typed_fn: Vec<String>,
    // The model root, where a body has one: its type name and the
    // variable the generated code binds it to (the type name lowercased).
    // A root-taking function gets that variable's symbol as its first
    // argument. `None` in a symbolic-field precompute.
    root: Option<(String, String)>,
    // Integer and bool data fields: symbol -> (body path, type). They may
    // only pick a `match` arm; see `check_integer_reads`.
    int_fields: HashMap<String, (String, String)>,
    // The body's fields kept in the root's wide scalar, that scalar where
    // the root's own is narrower, and whether the type parameter of the
    // struct being bound stands for it.
    wide_fields: WideFields,
    wide_scalar: Option<String>,
    param_is_wide: bool,
    // The atom caches' symbols (`a.rot.sin`) and the atoms they stand for,
    // in the parameters' symbols (`sin(a.rot.angle.work())`): the CPU reads
    // the cache, refreshed per iteration; the device computes the atom.
    atom_caches: Vec<(String, arael_sym::E)>,
}

impl ConstraintCtx {
    fn new() -> Self {
        ConstraintCtx {
            bindings: HashMap::new(),
            entity_vars: HashMap::new(),
            lets: std::collections::HashSet::new(),
            poisoned: Vec::new(),
            subs: Vec::new(),
            typed_fn: Vec::new(),
            root: None,
            int_fields: HashMap::new(),
            wide_fields: WideFields::default(),
            wide_scalar: None,
            param_is_wide: false,
            atom_caches: Vec::new(),
        }
    }

    /// Whether the field `field` of a struct of `layout` is kept in the
    /// root's wide scalar. A built-in's fields have no spelling: they are
    /// all in its one type parameter.
    fn is_wide(&self, layout: &crate::SymLayout, field: &str) -> bool {
        let Some(wide) = &self.wide_scalar else { return false };
        match layout.spelled_types.iter().find(|(f, _)| f == field) {
            None => self.param_is_wide,
            Some((_, ty)) => {
                let scalar = crate::scalar_of(ty);
                if layout.scalar_generic.as_ref() == Some(&scalar) { self.param_is_wide } else { wide_is_scalar(&scalar, wide) }
            }
        }
    }

    /// `bind` with the type parameter of the struct it binds standing for
    /// the wide scalar or not.
    fn with_param_wide<R>(&mut self, is_wide: bool, bind: impl FnOnce(&mut Self) -> R) -> R {
        let outer = std::mem::replace(&mut self.param_is_wide, is_wide);
        let bound = bind(self);
        self.param_is_wide = outer;
        bound
    }

    /// The poison message for a path, if a poisoned prefix covers it.
    fn poison_for(&self, path: &str) -> Option<&str> {
        self.poisoned.iter()
            .find(|(p, _)| path == p || path.starts_with(&format!("{}.", p)))
            .map(|(_, m)| m.as_str())
    }

    /// The bindings a constraint body may start a path from, for error
    /// messages: entity variables with their types (the self alias is
    /// the lowercased struct name), then user `let`s.
    fn available_bindings_hint(&self) -> String {
        let mut vars: Vec<String> = self.entity_vars.iter()
            .map(|(name, ty)| format!("{} ({})", name, ty))
            .collect();
        vars.sort();
        let mut lets: Vec<&str> = self.lets.iter().map(|s| s.as_str()).collect();
        lets.sort();
        vars.extend(lets.into_iter().map(|l| format!("{} (let)", l)));
        if vars.is_empty() {
            "none".to_string()
        } else {
            vars.join(", ")
        }
    }

    /// Create a SymVal for a struct field, given the field's sym type and a base name.
    fn make_sym_val(base: &str, sft: &SymFieldType) -> SymVal {
        match sft {
            SymFieldType::Scalar => SymVal::Scalar(arael_sym::symbol(base)),
            SymFieldType::Vec2 => SymVal::Vec2(vect2sym::new(base)),
            SymFieldType::Vec3 => SymVal::Vec3(vect3sym::new(base)),
            SymFieldType::Mat2 => SymVal::Mat2(matrix2sym::new(base)),
            SymFieldType::Mat3 => SymVal::Mat3(matrix3sym::new(base)),
            SymFieldType::Quat => SymVal::Quat(quaternsym::new(base)),
            // Dims 2/3 narrow so the fixed-type ergonomics apply.
            SymFieldType::VecN(n) => narrow_vec(arael_sym::vectsym::new(base, *n)),
            SymFieldType::MatN(r, c) => narrow_mat(arael_sym::matrixsym::new(base, *r, *c)),
            SymFieldType::Struct(_) | SymFieldType::OptionalStruct(_) | SymFieldType::Skip => {
                // Struct fields are resolved lazily via field access
                SymVal::Scalar(arael_sym::symbol(base))
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Expression interpreter
// ---------------------------------------------------------------------------

fn eval_expr(expr: &Expr, ctx: &mut ConstraintCtx) -> Result<SymVal, syn::Error> {
    match expr {
        // Block with `let` intermediates and one final expression -- the
        // constraint-body grammar, usable anywhere an expression is (a
        // `symbolic =` chain, most usefully). The bindings are scoped to
        // the block: shadowed values are restored and new names removed on
        // exit, so intermediates cannot leak into sibling expressions.
        Expr::Block(blk) => {
            let mut saved: Vec<(String, Option<SymVal>, bool)> = Vec::new();
            let mut result: Option<SymVal> = None;
            let n = blk.block.stmts.len();
            for (si, stmt) in blk.block.stmts.iter().enumerate() {
                match stmt {
                    Stmt::Local(local) => {
                        let init = local.init.as_ref().ok_or_else(||
                            syn::Error::new_spanned(local, "initializer required"))?;
                        let val = eval_expr(&init.expr, ctx)?;
                        bind_let_pattern(&local.pat, val, ctx, &mut saved)?;
                    }
                    Stmt::Expr(e, semi) => {
                        if si + 1 != n || semi.is_some() {
                            return Err(syn::Error::new_spanned(e,
                                "a block expression holds `let` bindings and ONE final \
                                 expression, no trailing semicolon"));
                        }
                        result = Some(eval_expr(e, ctx)?);
                    }
                    other => return Err(syn::Error::new_spanned(other,
                        "only `let` bindings may precede the final expression")),
                }
            }
            for (name, prev, newly) in saved.into_iter().rev() {
                match prev {
                    Some(v) => { ctx.bindings.insert(name.clone(), v); }
                    None => { ctx.bindings.remove(&name); }
                }
                if newly {
                    ctx.lets.remove(&name);
                }
            }
            result.ok_or_else(|| syn::Error::new_spanned(expr,
                "empty block: a final expression is required"))
        }
        // Variable reference
        Expr::Path(ep) if ep.qself.is_none() => {
            if let Some(ident) = ep.path.get_ident() {
                let name = ident.to_string();
                // Bindings shadow named constants, matching Rust `let`
                // semantics: `let e = ...` must refer to the binding, not
                // silently to Euler's number.
                if let Some(val) = ctx.bindings.get(&name) {
                    return Ok(val.clone());
                }
                // Named constants
                match name.as_str() {
                    "pi" => return Ok(SymVal::Scalar(arael_sym::pi())),
                    "epsilon" => return Ok(SymVal::Scalar(arael_sym::epsilon())),
                    "e" => return Ok(SymVal::Scalar(arael_sym::euler())),
                    _ => {}
                }
                return Err(syn::Error::new_spanned(ident,
                    format!("unknown variable '{}' in constraint; available bindings: {}",
                        name, ctx.available_bindings_hint())));
            }
            Err(syn::Error::new_spanned(expr, "unsupported path in constraint"))
        }

        // Field access: expr.field
        Expr::Field(ef) => {
            let field_name = match &ef.member {
                syn::Member::Named(n) => n.to_string(),
                syn::Member::Unnamed(i) => i.index.to_string(),
            };

            // Try to resolve as a dotted path first (e.g., "pose.ea" as a
            // binding key) -- unless the path head is a user `let`, which
            // shadows pre-registered entity paths (Rust semantics; the
            // dotted lookup used to win, silently ignoring the let).
            let dotted = build_dotted_path(expr);
            let head_is_let = dotted.as_ref()
                .and_then(|p| p.split('.').next())
                .is_some_and(|h| ctx.lets.contains(h));
            if !head_is_let
                && let Some(ref path) = dotted
                && let Some(val) = ctx.bindings.get(path) {
                    return Ok(val.clone());
                }

            // A transform builtin named as a whole is a value of its own.
            if !head_is_let
                && let Some(ref path) = dotted
                && let Some(val) = transform_at_path(ctx, path)? {
                    return Ok(val);
                }

            // Try evaluating the base for component access on known types
            if let Ok(base) = eval_expr(&ef.base, ctx) {
                match (&base, field_name.as_str()) {
                    // The parts of a transform value (an inverted one
                    // materializes them here).
                    (SymVal::Transform(t), "rotation_matrix") =>
                        return Ok(SymVal::Mat3(t.rotation_matrix())),
                    (SymVal::Transform(t), "translation") =>
                        return Ok(SymVal::Vec3(t.translation())),
                    (SymVal::Transform(t), "scale_factor") => {
                        return match t.scale_factor() {
                            Some(s) => Ok(SymVal::Scalar(s)),
                            None => Err(syn::Error::new_spanned(expr,
                                "`.scale_factor` on a rigid transform (a TransformParam); \
                                 only a ScaledTransformParam carries a scale")),
                        };
                    }
                    // Vec3 component access
                    (SymVal::Vec3(v), "x") => return Ok(SymVal::Scalar(v.x.clone())),
                    (SymVal::Vec3(v), "y") => return Ok(SymVal::Scalar(v.y.clone())),
                    (SymVal::Vec3(v), "z") => return Ok(SymVal::Scalar(v.z.clone())),
                    // UniversalEulerAngles component access → composed ea
                    (SymVal::UniversalEulerAngles { ea, .. }, "x") => return Ok(SymVal::Scalar(ea.x.clone())),
                    (SymVal::UniversalEulerAngles { ea, .. }, "y") => return Ok(SymVal::Scalar(ea.y.clone())),
                    (SymVal::UniversalEulerAngles { ea, .. }, "z") => return Ok(SymVal::Scalar(ea.z.clone())),
                    // Vec2 component access
                    (SymVal::Vec2(v), "x") => return Ok(SymVal::Scalar(v.x.clone())),
                    (SymVal::Vec2(v), "y") => return Ok(SymVal::Scalar(v.y.clone())),
                    // Quaternion parts
                    (SymVal::Quat(q), "t") => return Ok(SymVal::Scalar(q.t.clone())),
                    (SymVal::Quat(q), "v") => return Ok(SymVal::Vec3(q.v.clone())),
                    _ => {}
                }
            }

            // Fallback: a scalar symbol spliced verbatim into generated
            // code. Legitimate for skip fields and fields of types not
            // registered with #[arael::model]; a typo would otherwise
            // surface as a rustc E0609 at the root struct with no hint of
            // the constraint, or silently compile against an unintended
            // field. Validate against the registered layouts first.
            if let Some(ref path) = dotted {
                if head_is_let {
                    return Err(syn::Error::new_spanned(expr,
                        format!("cannot access `{}`: the path root is a local `let` binding \
                                 and the field is not a known component", path)));
                }
                if let Some(f) = ctx.typed_fn.last() {
                    return Err(syn::Error::new_spanned(expr,
                        format!("unknown binding `{}` in arael::function `{}`: a typed function \
                                 sees only its parameters and its `let`s", path, f)));
                }
                if let Some(msg) = ctx.poison_for(path) {
                    return Err(syn::Error::new_spanned(expr,
                        format!("`{}`: {}", path, msg)));
                }
                let head = path.split('.').next().unwrap();
                if let Some(type_name) = ctx.entity_vars.get(head).cloned() {
                    validate_entity_path(&type_name, head, &path[head.len() + 1..], expr)?;
                } else if !ctx.entity_vars.is_empty() {
                    // In a constraint body every path must start at a
                    // binding: an unknown head is a typo (usually the
                    // self alias, which is the LOWERCASED STRUCT NAME).
                    // It used to be spliced verbatim into generated code
                    // and surface as a bare rustc "cannot find value"
                    // pointing at the whole macro. (Symbolic-precompute
                    // contexts have no entity vars and keep the
                    // passthrough for component field reads.)
                    return Err(syn::Error::new_spanned(expr,
                        format!("unknown binding '{}' in `{}`; available bindings: {}",
                            head, path, ctx.available_bindings_hint())));
                }
                return Ok(SymVal::Scalar(arael_sym::symbol(path)));
            }

            Err(syn::Error::new_spanned(expr,
                format!("cannot resolve field access .{}", field_name)))
        }

        // Method call: expr.method(args)
        Expr::MethodCall(mc) => {
            let receiver = eval_expr(&mc.receiver, ctx)?;
            let method = mc.method.to_string();
            match (&receiver, method.as_str()) {
                (SymVal::Transform(t), "inv") => {
                    if !mc.args.is_empty() {
                        return Err(syn::Error::new_spanned(&mc.method,
                            ".inv() takes no arguments"));
                    }
                    Ok(SymVal::Transform(t.clone().inv()))
                }
                (SymVal::Transform(t),
                 "transform" | "inverse_transform" | "rotate" | "inverse_rotate") => {
                    if mc.args.len() != 1 {
                        return Err(syn::Error::new_spanned(&mc.method,
                            format!(".{}() requires 1 argument", method)));
                    }
                    match eval_expr(&mc.args[0], ctx)? {
                        SymVal::Vec3(v) => Ok(SymVal::Vec3(match method.as_str() {
                            "transform" => t.transform(&v),
                            "inverse_transform" => t.inverse_transform(&v),
                            "rotate" => t.rotate(&v),
                            _ => t.inverse_rotate(&v),
                        })),
                        other => Err(syn::Error::new_spanned(&mc.args[0],
                            format!(".{}() on a transform requires a vec3 argument, got {}",
                                method, other.type_name()))),
                    }
                }
                (SymVal::Vec3(v), "rotation_matrix") => {
                    // cached() so the SimpleEulerAngleParam precompute substitution
                    // matches the entries (CSE still dedupes the shared sin/cos
                    // inside; a raw non-param vect3 just gets a harmless barrier).
                    Ok(SymVal::Mat3(cache_rotation_entries(&v.rotation_matrix())))
                }
                (SymVal::UniversalEulerAngles { rot, .. }, "rotation_matrix") => {
                    Ok(SymVal::Mat3(rot.clone()))
                }
                (SymVal::Mat3(m), "transpose") => {
                    Ok(SymVal::Mat3(m.transpose()))
                }
                (SymVal::Mat3(m), "get_euler_angles") => {
                    Ok(SymVal::Vec3(m.get_euler_angles()))
                }
                (SymVal::Mat3(m), "get_rotation_vector_small") => {
                    Ok(SymVal::Vec3(m.get_rotation_vector_small()))
                }
                (SymVal::Mat3(m), "col") | (SymVal::Mat3(m), "row") => {
                    let name = mc.method.to_string();
                    if mc.args.len() != 1 {
                        return Err(syn::Error::new_spanned(&mc.method,
                            format!(".{}() requires 1 argument", name)));
                    }
                    let idx = match &mc.args[0] {
                        syn::Expr::Lit(l) => match &l.lit {
                            syn::Lit::Int(i) => i.base10_parse::<usize>().ok(),
                            _ => None,
                        },
                        _ => None,
                    };
                    match idx {
                        Some(i) if i < 3 => Ok(SymVal::Vec3(
                            if name == "col" { m.col(i) } else { m.row(i) })),
                        _ => Err(syn::Error::new_spanned(&mc.args[0],
                            format!(".{}() index must be an integer literal 0, 1 or 2", name))),
                    }
                }
                (SymVal::Mat2(m), "transpose") => {
                    Ok(SymVal::Mat2(m.transpose()))
                }
                (SymVal::Mat2(m), "col") | (SymVal::Mat2(m), "row") => {
                    let name = mc.method.to_string();
                    if mc.args.len() != 1 {
                        return Err(syn::Error::new_spanned(&mc.method,
                            format!(".{}() requires 1 argument", name)));
                    }
                    let idx = match &mc.args[0] {
                        syn::Expr::Lit(l) => match &l.lit {
                            syn::Lit::Int(i) => i.base10_parse::<usize>().ok(),
                            _ => None,
                        },
                        _ => None,
                    };
                    match idx {
                        Some(i) if i < 2 => Ok(SymVal::Vec2(
                            if name == "col" { m.col(i) } else { m.row(i) })),
                        _ => Err(syn::Error::new_spanned(&mc.args[0],
                            format!(".{}() index must be an integer literal 0 or 1", name))),
                    }
                }
                (SymVal::Mat2(m), "det") => Ok(SymVal::Scalar(m.det())),
                (SymVal::Mat3(m), "det") => Ok(SymVal::Scalar(m.det())),
                (SymVal::Mat2(m), "get_rotation_angle") => {
                    Ok(SymVal::Scalar(m.get_rotation_angle()))
                }
                (SymVal::Vec2(v), "norm") => Ok(SymVal::Scalar(v.norm())),
                (SymVal::Vec2(v), "square") => Ok(SymVal::Scalar(v.square())),
                (SymVal::Vec2(v), "unit") => Ok(SymVal::Vec2(v.clone().unit())),
                (SymVal::Vec2(v), "across") => Ok(SymVal::Vec2(v.clone().across())),
                (SymVal::Vec2(v), "cross") => {
                    if mc.args.len() != 1 {
                        return Err(syn::Error::new_spanned(&mc.method, ".cross() requires 1 argument"));
                    }
                    let arg = eval_expr(&mc.args[0], ctx)?;
                    match arg {
                        SymVal::Vec2(rhs) => Ok(SymVal::Scalar(v.cross(&rhs))),
                        _ => Err(syn::Error::new_spanned(&mc.args[0], ".cross() argument must be Vec2")),
                    }
                }
                (SymVal::Quat(q), "norm") => Ok(SymVal::Scalar(q.norm())),
                (SymVal::Quat(q), "unit") => Ok(SymVal::Quat(q.clone().unit())),
                (SymVal::Quat(q), "conj") => Ok(SymVal::Quat(q.conj())),
                (SymVal::Quat(q), "rotation_matrix") => Ok(SymVal::Mat3(q.rotation_matrix())),
                (SymVal::Quat(q), "get_euler_angles") => Ok(SymVal::Vec3(q.get_euler_angles())),
                (SymVal::Quat(q), "dot") => {
                    if mc.args.len() != 1 {
                        return Err(syn::Error::new_spanned(&mc.method, ".dot() requires 1 argument"));
                    }
                    match eval_expr(&mc.args[0], ctx)? {
                        SymVal::Quat(rhs) => Ok(SymVal::Scalar(q.dot(&rhs))),
                        other => Err(syn::Error::new_spanned(&mc.args[0],
                            format!(".dot() on a quaternion requires a quaternion argument, got {}", other.type_name()))),
                    }
                }
                (SymVal::Quat(q), "rotate") => {
                    if mc.args.len() != 1 {
                        return Err(syn::Error::new_spanned(&mc.method, ".rotate() requires 1 argument"));
                    }
                    match eval_expr(&mc.args[0], ctx)? {
                        SymVal::Vec3(v) => Ok(SymVal::Vec3(q.rotate(&v))),
                        other => Err(syn::Error::new_spanned(&mc.args[0],
                            format!(".rotate() requires a Vec3 argument, got {}", other.type_name()))),
                    }
                }
                (SymVal::Vec3(v), "norm") => Ok(SymVal::Scalar(v.norm())),
                (SymVal::Vec3(v), "square") => Ok(SymVal::Scalar(v.square())),
                (SymVal::Vec3(v), "unit") => Ok(SymVal::Vec3(v.clone().unit())),
                (SymVal::Vec3(v), "cross") => {
                    if mc.args.len() != 1 {
                        return Err(syn::Error::new_spanned(&mc.method, ".cross() requires 1 argument"));
                    }
                    let arg = eval_expr(&mc.args[0], ctx)?;
                    match arg {
                        SymVal::Vec3(rhs) => Ok(SymVal::Vec3(v.cross(&rhs))),
                        _ => Err(syn::Error::new_spanned(&mc.args[0], ".cross() argument must be Vec3")),
                    }
                }
                (SymVal::VecN(v), "norm") => Ok(SymVal::Scalar(v.norm())),
                (SymVal::VecN(v), "square") => Ok(SymVal::Scalar(v.square())),
                (SymVal::VecN(v), "norm_squared") => Ok(SymVal::Scalar(v.square())),
                (SymVal::MatN(m), "transpose") => Ok(narrow_mat(m.transpose())),
                _ => Err(syn::Error::new_spanned(&mc.method,
                    format!("unsupported method .{}() on {}", method, receiver.type_name()))),
            }
        }

        // Binary operations
        Expr::Binary(eb) => {
            let left = eval_expr(&eb.left, ctx)?;
            let right = eval_expr(&eb.right, ctx)?;
            if matches!(left, SymVal::Tuple(_)) || matches!(right, SymVal::Tuple(_)) {
                return Err(syn::Error::new_spanned(expr,
                    "a tuple is destructured with `let (a, b) = ...` or returned as the \
                     residual rows; it is not a value to compute with"));
            }
            match eb.op {
                syn::BinOp::Add(_) => sym_add(left, right, expr),
                syn::BinOp::Sub(_) => sym_sub(left, right, expr),
                syn::BinOp::Mul(_) => sym_mul(left, right, expr),
                syn::BinOp::Div(_) => sym_div(left, right, expr),
                syn::BinOp::Rem(_) => sym_rem(left, right, expr),
                _ => Err(syn::Error::new_spanned(expr, "unsupported operator in constraint")),
            }
        }

        // Unary negation
        Expr::Unary(eu) => {
            let inner = eval_expr(&eu.expr, ctx)?;
            match eu.op {
                syn::UnOp::Neg(_) => match inner {
                    SymVal::Scalar(e) => Ok(SymVal::Scalar(-e)),
                    SymVal::Vec2(v) => Ok(SymVal::Vec2(-v)),
                    SymVal::Vec3(v) => Ok(SymVal::Vec3(-v)),
                    SymVal::UniversalEulerAngles { ea, .. } => Ok(SymVal::Vec3(-ea)),
                    SymVal::Mat2(m) => Ok(SymVal::Mat2(-m)),
                    SymVal::Mat3(m) => Ok(SymVal::Mat3(-m)),
                    SymVal::Quat(q) => Ok(SymVal::Quat(-q)),
                    SymVal::VecN(v) => Ok(SymVal::VecN(-v)),
                    SymVal::MatN(m) => Ok(SymVal::MatN(arael_sym::matrixsym::from_rows(
                        m.rows.into_iter().map(|r| -r).collect()))),
                    SymVal::Transform(_) => Err(syn::Error::new_spanned(expr,
                        "a transform has no negation; `.inv()` is its inverse")),
                    SymVal::Tuple(_) => Err(syn::Error::new_spanned(expr,
                        "a tuple is destructured with `let (a, b) = ...` or returned as \
                         the residual rows; it is not a value to compute with")),
                },
                _ => Err(syn::Error::new_spanned(expr, "unsupported unary operator")),
            }
        }

        // Function calls: atan2, atan, sin, cos, etc.
        Expr::Call(ec) => {
            if let Expr::Path(func_path) = ec.func.as_ref() {
                // A bare `root` (or the root's own name) as an argument is
                // the model root, handed to a root-taking function as the
                // root binding's symbol; `root_args` says where it is.
                let mut root_args: Vec<bool> = Vec::with_capacity(ec.args.len());
                let mut args: Vec<SymVal> = Vec::with_capacity(ec.args.len());
                for a in &ec.args {
                    if let Some(var) = root_arg_name(a, ctx) {
                        let Some((_, root_var)) = &ctx.root else {
                            return Err(syn::Error::new_spanned(a, format!(
                                "`{var}`: no model root here; a function that reads the root \
                                 can be used only in a constraint body")));
                        };
                        root_args.push(true);
                        args.push(SymVal::Scalar(arael_sym::symbol(root_var)));
                    } else {
                        root_args.push(false);
                        args.push(eval_expr(a, ctx)?);
                    }
                }
                // Single-segment path: a builtin, a typed user function
                // (evaluated here, in a scope of its own) or a scalar
                // user function through arael-sym's parser.
                if let Some(func_name) = func_path.path.get_ident() {
                    let name = func_name.to_string();
                    if arael_sym::function_by_name(&name).is_none()
                        && let Some(uf @ crate::UserFunction::Typed { .. }) =
                            crate::registry_lookup_function(&name)
                    {
                        if root_args.iter().any(|r| *r) {
                            return Err(syn::Error::new_spanned(expr, format!(
                                "`{name}` is a typed function and takes no root")));
                        }
                        return eval_typed_call(&uf, args, ctx, expr);
                    }
                    return eval_function(&name, args, &root_args, expr, ctx);
                }
                // Multi-segment path: static constructors on symbolic types,
                // e.g. matrix2sym::rotation(angle). Match by the last two
                // segments so all of `matrix2sym::rotation`,
                // `arael::matrix::matrix2sym::rotation`, etc. resolve the same.
                let segs: Vec<String> = func_path.path.segments.iter()
                    .map(|s| s.ident.to_string()).collect();
                if segs.len() >= 2 {
                    let ty = &segs[segs.len() - 2];
                    let func = &segs[segs.len() - 1];
                    return eval_static_constructor(ty, func, args, expr);
                }
            }
            Err(syn::Error::new_spanned(expr, "unsupported function call in constraint"))
        }

        // Parenthesized
        Expr::Paren(ep) => eval_expr(&ep.expr, ctx),

        // A tuple or array literal: a value that only `let (a, b) = ...`
        // destructures, or the residual rows as the final expression.
        Expr::Tuple(et) => tuple_value(et.elems.iter(), ctx, expr),
        Expr::Array(ea) => tuple_value(ea.elems.iter(), ctx, expr),

        // Literals
        Expr::Lit(el) => match &el.lit {
            syn::Lit::Float(lf) => {
                let val: f64 = lf.base10_parse()?;
                Ok(SymVal::Scalar(arael_sym::constant(val)))
            }
            syn::Lit::Int(li) => {
                let val: i64 = li.base10_parse()?;
                Ok(SymVal::Scalar(arael_sym::constant(val as f64)))
            }
            _ => Err(syn::Error::new_spanned(expr, "unsupported literal in constraint")),
        },

        // Index access: expr[i]. Vec2/Vec3 arms make chained m[i][j]
        // element access work (m[i] yields the row vector).
        Expr::Index(idx) => {
            let base = eval_expr(&idx.expr, ctx)?;
            let i = literal_index(&idx.index)?;
            match &base {
                SymVal::Mat3(m) => match m.rows.get(i) {
                    Some(row) => Ok(SymVal::Vec3(row.clone())),
                    None => Err(syn::Error::new_spanned(&idx.index, "matrix3 index out of range")),
                },
                SymVal::Mat2(m) => match m.rows.get(i) {
                    Some(row) => Ok(SymVal::Vec2(row.clone())),
                    None => Err(syn::Error::new_spanned(&idx.index, "matrix2 index out of range")),
                },
                SymVal::Vec3(v) => match i {
                    0 => Ok(SymVal::Scalar(v.x.clone())),
                    1 => Ok(SymVal::Scalar(v.y.clone())),
                    2 => Ok(SymVal::Scalar(v.z.clone())),
                    _ => Err(syn::Error::new_spanned(&idx.index, "vec3 index out of range")),
                },
                SymVal::Vec2(v) => match i {
                    0 => Ok(SymVal::Scalar(v.x.clone())),
                    1 => Ok(SymVal::Scalar(v.y.clone())),
                    _ => Err(syn::Error::new_spanned(&idx.index, "vec2 index out of range")),
                },
                SymVal::VecN(v) => match v.e.get(i) {
                    Some(c) => Ok(SymVal::Scalar(c.clone())),
                    None => Err(syn::Error::new_spanned(&idx.index,
                        format!("index {} out of range for vect of dim {}", i, v.e.len()))),
                },
                SymVal::MatN(m) => match m.rows.get(i) {
                    Some(row) => Ok(narrow_vec(row.clone())),
                    None => Err(syn::Error::new_spanned(&idx.index,
                        format!("row {} out of range for matrix of {} rows", i, m.nrows()))),
                },
                _ => Err(syn::Error::new_spanned(expr,
                    format!("cannot index into {}", base.type_name()))),
            }
        }

        // `match k { 0 => a, 1 => b, _ => d }` on a scalar: arms in pattern
        // order, `_` (optional, last) as the default. The arms yield one
        // kind of value; each scalar of it is a select node on `k`.
        Expr::Match(em) => {
            let index = match eval_expr(&em.expr, ctx)? {
                SymVal::Scalar(e) => e,
                other => return Err(syn::Error::new_spanned(&em.expr,
                    format!("match on a {}; the scrutinee must be a scalar", other.type_name()))),
            };
            let (arm_pats, default_pat) = match_arm_patterns(&em.arms)?;
            let mut arms = Vec::with_capacity(arm_pats.len());
            for arm in &em.arms[..arm_pats.len()] {
                arms.push(eval_expr(&arm.body, ctx)?);
            }
            let default = match default_pat {
                Some(i) => Some(eval_expr(&em.arms[i].body, ctx)?),
                None => None,
            };
            if let arael_sym::Expr::Const(v) = index.as_ref()
                && default.is_none()
                && !(*v >= 0.0 && *v < arms.len() as f64 && v.fract() == 0.0) {
                    return Err(syn::Error::new_spanned(&em.expr,
                        format!("match on the constant {} has no arm for it", v)));
                }
            // Every arm's value against the first's: same kind, same
            // dimensions, same tuple shape.
            let bodies: Vec<&Expr> = em.arms.iter().map(|a| &*a.body).collect();
            let mut shape: Option<ValueShape> = None;
            for (v, body) in arms.iter().chain(default.iter()).zip(&bodies) {
                let s = ValueShape::of(v).ok_or_else(|| syn::Error::new_spanned(body,
                    format!("a match arm yields a scalar, a vector, a matrix, a quaternion, \
                             or a tuple or array of those; this one yields a {}", v.type_name())))?;
                match &shape {
                    None => shape = Some(s),
                    Some(first) if *first != s => return Err(syn::Error::new_spanned(body,
                        format!("this arm yields a {}, the first a {}: every arm of a match \
                                 yields the same kind of value", s, first))),
                    Some(_) => {}
                }
            }
            Ok(switch_values(&index, &shape.expect("a match has an arm"), arms, default))
        }

        _ => Err(syn::Error::new_spanned(expr, "unsupported expression in constraint")),
    }
}

/// Check a body `match`'s arms: patterns must be the integer literals
/// `0, 1, ..., N-1` in that order, optionally followed by one `_`, with
/// no guards. Returns the count of numbered arms and the index of the
/// `_` arm when present.
pub(crate) fn match_arm_patterns(arms: &[syn::Arm]) -> syn::Result<(Vec<usize>, Option<usize>)> {
    let mut numbered = Vec::new();
    let mut default = None;
    for (i, arm) in arms.iter().enumerate() {
        if let Some((if_token, _)) = &arm.guard {
            return Err(syn::Error::new_spanned(if_token,
                "match arm guards are not supported"));
        }
        if default.is_some() {
            return Err(syn::Error::new_spanned(&arm.pat,
                "the `_` arm must be the last arm of a match"));
        }
        match &arm.pat {
            Pat::Wild(_) => default = Some(i),
            Pat::Lit(lit) => {
                let n = match &lit.lit {
                    syn::Lit::Int(li) => li.base10_parse::<usize>().ok(),
                    _ => None,
                };
                match n {
                    Some(n) if n == numbered.len() => numbered.push(n),
                    _ => return Err(syn::Error::new_spanned(&arm.pat,
                        format!("match arm patterns must be the integer literals 0, 1, ... \
                                 in order (expected {} here), optionally ending with `_`",
                                numbered.len()))),
                }
            }
            other => return Err(syn::Error::new_spanned(other,
                format!("match arm patterns must be the integer literals 0, 1, ... \
                         in order (expected {} here), optionally ending with `_`",
                        numbered.len()))),
        }
    }
    if numbered.is_empty() && default.is_none() {
        return Err(syn::Error::new(proc_macro2::Span::call_site(),
            "a match needs at least one arm"));
    }
    Ok((numbered, default))
}

/// The kind and dimensions of a value a `match` arm may yield.
#[derive(PartialEq)]
enum ValueShape {
    Scalar,
    Vec2,
    Vec3,
    VecN(usize),
    Mat2,
    Mat3,
    MatN(usize, usize),
    Quat,
    Tuple(Vec<ValueShape>),
}

impl ValueShape {
    /// `None` for the values a `match` does not switch: transforms and
    /// euler-angle field values.
    fn of(v: &SymVal) -> Option<ValueShape> {
        Some(match v {
            SymVal::Scalar(_) => ValueShape::Scalar,
            SymVal::Vec2(_) => ValueShape::Vec2,
            SymVal::Vec3(_) => ValueShape::Vec3,
            SymVal::VecN(v) => ValueShape::VecN(v.e.len()),
            SymVal::Mat2(_) => ValueShape::Mat2,
            SymVal::Mat3(_) => ValueShape::Mat3,
            SymVal::MatN(m) => ValueShape::MatN(m.nrows(), m.ncols()),
            SymVal::Quat(_) => ValueShape::Quat,
            SymVal::Tuple(items) => ValueShape::Tuple(
                items.iter().map(ValueShape::of).collect::<Option<_>>()?),
            SymVal::UniversalEulerAngles { .. } | SymVal::Transform(_) => return None,
        })
    }
}

impl std::fmt::Display for ValueShape {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            ValueShape::Scalar => write!(f, "scalar"),
            ValueShape::Vec2 => write!(f, "vec2"),
            ValueShape::Vec3 => write!(f, "vec3"),
            ValueShape::VecN(n) => write!(f, "vect<{}>", n),
            ValueShape::Mat2 => write!(f, "mat2"),
            ValueShape::Mat3 => write!(f, "mat3"),
            ValueShape::MatN(r, c) => write!(f, "matrix<{}, {}>", r, c),
            ValueShape::Quat => write!(f, "quat"),
            ValueShape::Tuple(items) => {
                write!(f, "(")?;
                for (i, s) in items.iter().enumerate() {
                    if i > 0 { write!(f, ", ")?; }
                    write!(f, "{}", s)?;
                }
                write!(f, ")")
            }
        }
    }
}

/// The `match` value over `arms` and `default`, all of `shape`: each
/// scalar component a select on `index`.
fn switch_values(index: &E, shape: &ValueShape, arms: Vec<SymVal>, default: Option<SymVal>) -> SymVal {
    use arael_sym::Select;
    macro_rules! switch {
        ($var:ident, $ty:ty) => {{
            let take = |v: SymVal| match v {
                SymVal::$var(x) => x,
                _ => unreachable!("the arms' shapes are checked"),
            };
            SymVal::$var(<$ty>::select_arms(index, arms.into_iter().map(take).collect(), default.map(take)))
        }};
    }
    match shape {
        ValueShape::Scalar => switch!(Scalar, E),
        ValueShape::Vec2 => switch!(Vec2, vect2sym),
        ValueShape::Vec3 => switch!(Vec3, vect3sym),
        ValueShape::VecN(_) => switch!(VecN, arael_sym::vectsym),
        ValueShape::Mat2 => switch!(Mat2, matrix2sym),
        ValueShape::Mat3 => switch!(Mat3, matrix3sym),
        ValueShape::MatN(..) => switch!(MatN, arael_sym::matrixsym),
        ValueShape::Quat => switch!(Quat, quaternsym),
        ValueShape::Tuple(items) => {
            let take = |v: SymVal| match v {
                SymVal::Tuple(x) => x,
                _ => unreachable!("the arms' shapes are checked"),
            };
            let mut by_item: Vec<Vec<SymVal>> = items.iter().map(|_| Vec::with_capacity(arms.len())).collect();
            for arm in arms {
                for (k, v) in take(arm).into_iter().enumerate() {
                    by_item[k].push(v);
                }
            }
            let mut default_items: Vec<Option<SymVal>> = match default {
                Some(d) => take(d).into_iter().map(Some).collect(),
                None => items.iter().map(|_| None).collect(),
            };
            SymVal::Tuple(items.iter().zip(by_item).zip(default_items.drain(..))
                .map(|((s, a), d)| switch_values(index, s, a, d))
                .collect())
        }
    }
}

/// Build a dotted path string from a field access chain: a.b.c -> "a.b.c"
fn build_dotted_path(expr: &Expr) -> Option<String> {
    match expr {
        Expr::Path(ep) if ep.qself.is_none() => {
            ep.path.get_ident().map(|i| i.to_string())
        }
        Expr::Field(ef) => {
            let base = build_dotted_path(&ef.base)?;
            let field = match &ef.member {
                syn::Member::Named(n) => n.to_string(),
                syn::Member::Unnamed(i) => i.index.to_string(),
            };
            Some(format!("{}.{}", base, field))
        }
        _ => None,
    }
}

/// Build a `FunctionBag` pre-populated with every user-registered
/// `#[arael::function]` so calls inside a user function's body /
/// derivatives can resolve each other. Mutually-recursive references
/// (e.g. `f`'s deriv is `g(x)`, `g`'s deriv is `-f(x)`) are handled by
/// a two-pass build: the first pass registers every user fn with
/// placeholder derivs / bodies so all names resolve at parse time;
/// the second pass re-parses under the full bag and replaces the
/// stubs.
/// A bag of every registered scalar user function as a stub: enough for
/// the parser to resolve a call by name and arity. Typed functions are
/// not scalar expressions; the interpreter inlines them. A tuple
/// function's stub is already its final entry.
fn stub_bag(all: &[crate::UserFunction]) -> arael_sym::FunctionBag {
    fn dummy_eval(_args: &[f64]) -> f64 { 0.0 }
    let mut bag = arael_sym::FunctionBag::new();
    for uf in all {
        match uf {
            crate::UserFunction::Typed { .. } => {}
            crate::UserFunction::Symbolic { sym_name, param_names, .. } => {
                bag.add_symbolic(sym_name.clone(), param_names.clone(), arael_sym::symbol(sym_name));
            }
            crate::UserFunction::Extern { sym_name, eval_path, param_names, numeric: true, root, .. } => {
                bag.add_with_kind(sym_name.clone(), param_names.clone(),
                    arael_sym::FuncKind::ExternNumericDerivs {
                        call_path: eval_path.clone(), partials_read: true,
                        context_arg: root.is_some(), eval_fn: None,
                    });
            }
            crate::UserFunction::Extern { sym_name, eval_path, param_names, arity, .. } => {
                let zero: Vec<arael_sym::E> = (0..*arity).map(|_| arael_sym::constant(0.0)).collect();
                bag.add_with_kind(sym_name.clone(), param_names.clone(),
                    arael_sym::FuncKind::Extern {
                        derivs: zero, eval_fn: dummy_eval, call_path: eval_path.clone(),
                    });
            }
        }
    }
    bag
}

/// Every registered user function, parsed. With a body context, `root`
/// and `root.<field>` in a deriv expression become the body's bindings.
fn build_user_function_bag(ctx: Option<&ConstraintCtx>) -> syn::Result<arael_sym::FunctionBag> {
    fn dummy_eval(_args: &[f64]) -> f64 { 0.0 }
    let all = crate::registry_all_functions();
    // Pass 1: stubs so cross-references resolve when parsing.
    let mut bag = stub_bag(&all);

    // Pass 2: re-parse each fn's body / derivs under a stub bag with the
    // fn's own parameters as 0-ary symbols, and replace the stub. A body
    // or deriv that does not parse is an error naming the function, not
    // a silent drop that surfaces as an unknown function at a caller.
    for uf in &all {
        match uf {
            crate::UserFunction::Typed { .. } => continue,
            crate::UserFunction::Symbolic { sym_name, param_names, body, .. } => {
                let mut sub = stub_bag(&all);
                for p in param_names {
                    sub.add_symbolic(p.clone(), Vec::<String>::new(), arael_sym::symbol(p));
                }
                let body_e = arael_sym::parse_with_functions(body, &sub)
                    .map_err(|err| syn::Error::new(proc_macro2::Span::call_site(),
                        format!("arael::function `{}`: body does not parse: {}",
                            sym_name, err)))?;
                bag.add_symbolic(sym_name.clone(), param_names.clone(), body_e);
            }
            crate::UserFunction::Extern { numeric: true, .. } => continue,
            crate::UserFunction::Extern {
                sym_name, eval_path, param_names, arity, deriv_strings, root, ..
            } => {
                let mut sub = stub_bag(&all);
                for p in param_names {
                    sub.add_symbolic(p.clone(), Vec::<String>::new(), arael_sym::symbol(p));
                }
                let mut derivs: Vec<arael_sym::E> = Vec::with_capacity(*arity);
                if root.is_some() {
                    derivs.push(arael_sym::constant(0.0));
                }
                match deriv_strings {
                    None => {
                        for _ in 0..*arity - usize::from(root.is_some()) {
                            derivs.push(arael_sym::no_derivative(sym_name, NO_DERIVATIVE_WHY));
                        }
                    }
                    Some(ds) => for (i, s) in ds.iter().enumerate() {
                        let e = arael_sym::parse_with_functions(s, &sub)
                            .map_err(|err| syn::Error::new(proc_macro2::Span::call_site(),
                                format!("arael::function `{}`: derivs[{}] `{}` does not parse: {}",
                                    sym_name, i, s, err)))?;
                        let e = match ctx {
                            Some(c) => root_bindings(&e, c)
                                .map_err(|err| syn::Error::new(proc_macro2::Span::call_site(),
                                    format!("arael::function `{}`: derivs[{}]: {}", sym_name, i, err)))?,
                            None => e,
                        };
                        derivs.push(e);
                    },
                }
                bag.add_with_kind(
                    sym_name.clone(),
                    param_names.clone(),
                    arael_sym::FuncKind::Extern {
                        derivs,
                        eval_fn: dummy_eval,
                        call_path: eval_path.clone(),
                    },
                );
            }
        }
    }
    Ok(bag)
}

/// What a batch of expressions needs before it is rendered: no
/// derivative that does not exist in it, no root read where no root is
/// bound (`no_root`), and every numeric-derivs call told whether its
/// partials are read in this batch.
fn finish_batch(exprs: &mut [arael_sym::E], sp: proc_macro2::Span, no_root: bool) -> syn::Result<()> {
    use arael_sym::{Expr as SExpr, FuncKind};
    let mut poison: Option<String> = None;
    let mut calls: Vec<arael_sym::E> = Vec::new();
    let mut partial_read: Vec<arael_sym::E> = Vec::new();
    for e in exprs.iter() {
        e.for_each_node(&mut |n| match n.as_ref() {
            SExpr::Func { kind: FuncKind::NoDerivative { of, why }, .. } => {
                if poison.is_none() {
                    poison = Some(format!("no derivative of `{of}`: {why}"));
                }
            }
            SExpr::Func { kind: FuncKind::ExternNumericDerivs { .. }, .. } => {
                if !calls.contains(n) {
                    calls.push(n.clone());
                }
            }
            SExpr::Func { kind: FuncKind::ExternOutput { index }, args, .. } if *index > 0 => {
                if !partial_read.contains(&args[0]) {
                    partial_read.push(args[0].clone());
                }
            }
            _ => {}
        });
        if no_root {
            for v in e.free_vars() {
                if v == "root" || v.starts_with("root.") {
                    return Err(syn::Error::new(sp, format!(
                        "`{v}`: a function reading the model root was used where no root is bound")));
                }
            }
        }
    }
    if let Some(msg) = poison {
        return Err(syn::Error::new(sp, msg));
    }
    let mut pairs: Vec<(arael_sym::E, arael_sym::E)> = Vec::new();
    for c in calls {
        let wanted = partial_read.contains(&c);
        if let SExpr::Func { kind: FuncKind::ExternNumericDerivs { partials_read, .. }, .. } = c.as_ref()
            && *partials_read != wanted
        {
            pairs.push((c.clone(), arael_sym::with_partials_read(&c, wanted)));
        }
    }
    if !pairs.is_empty() {
        for e in exprs.iter_mut() {
            *e = arael_sym::cse::replace_many(e, &pairs);
        }
    }
    Ok(())
}

/// Bind a `let` pattern to a value: a name, `_`, or a tuple of those
/// against a tuple value of the same arity. Records each binding in
/// `saved` for the enclosing block to undo.
fn bind_let_pattern(
    pat: &Pat,
    val: SymVal,
    ctx: &mut ConstraintCtx,
    saved: &mut Vec<(String, Option<SymVal>, bool)>,
) -> Result<(), syn::Error> {
    match pat {
        Pat::Ident(pi) => {
            let name = pi.ident.to_string();
            let prev = ctx.bindings.insert(name.clone(), val);
            let newly = ctx.lets.insert(name.clone());
            saved.push((name, prev, newly));
            Ok(())
        }
        Pat::Wild(_) => Ok(()),
        Pat::Tuple(pt) => {
            let SymVal::Tuple(items) = val else {
                return Err(syn::Error::new_spanned(pat,
                    format!("a tuple pattern needs a tuple value, got a {}", val.type_name())));
            };
            if items.len() != pt.elems.len() {
                return Err(syn::Error::new_spanned(pat,
                    format!("the pattern has {} names, the tuple {} values",
                        pt.elems.len(), items.len())));
            }
            for (p, item) in pt.elems.iter().zip(items) {
                bind_let_pattern(p, item, ctx, saved)?;
            }
            Ok(())
        }
        Pat::Paren(pp) => bind_let_pattern(&pp.pat, val, ctx, saved),
        _ => Err(syn::Error::new_spanned(pat,
            "a `let` binds a name, `_`, or a tuple of those")),
    }
}

/// The value of a tuple or array literal: its elements, none of them a
/// tuple itself.
fn tuple_value<'a>(
    elems: impl Iterator<Item = &'a Expr>,
    ctx: &mut ConstraintCtx,
    span: &Expr,
) -> Result<SymVal, syn::Error> {
    let mut items = Vec::new();
    for e in elems {
        match eval_expr(e, ctx)? {
            SymVal::Tuple(_) => return Err(syn::Error::new_spanned(span,
                "a tuple does not nest: its elements are scalars, vectors or matrices")),
            v => items.push(v),
        }
    }
    Ok(SymVal::Tuple(items))
}

/// Whether a value is of the kind a typed function's signature names.
fn typed_kind_matches(kind: &str, v: &SymVal) -> bool {
    matches!((kind, v),
        ("E", SymVal::Scalar(_))
        | ("vect2sym", SymVal::Vec2(_))
        | ("vect3sym", SymVal::Vec3(_))
        | ("matrix2sym", SymVal::Mat2(_))
        | ("matrix3sym", SymVal::Mat3(_))
        | ("quaternsym", SymVal::Quat(_)))
}

/// A call of a typed `#[arael::function]`: the arguments bound to the
/// parameters in a scope of their own, the stored block evaluated by
/// this interpreter, the result checked against the declared kinds.
fn eval_typed_call(
    uf: &crate::UserFunction,
    args: Vec<SymVal>,
    ctx: &mut ConstraintCtx,
    span: &Expr,
) -> Result<SymVal, syn::Error> {
    let crate::UserFunction::Typed {
        sym_name, param_names, param_kinds, ret_kinds, ret_tuple, body, ..
    } = uf else {
        unreachable!("eval_typed_call takes a typed function");
    };
    let at = |msg: String| syn::Error::new_spanned(span,
        format!("arael::function `{}`: {}", sym_name, msg));
    if args.len() != param_names.len() {
        return Err(at(format!("expects {} argument(s), got {}", param_names.len(), args.len())));
    }
    for ((name, kind), arg) in param_names.iter().zip(param_kinds).zip(&args) {
        if !typed_kind_matches(kind, arg) {
            return Err(at(format!("parameter `{}` is a `{}`, the argument is a {}",
                name, kind, arg.type_name())));
        }
    }
    if ctx.typed_fn.iter().any(|f| f == sym_name) {
        return Err(at(if ctx.typed_fn.last() == Some(sym_name) {
            "calls itself".to_string()
        } else {
            format!("calls itself through {} -> {}", ctx.typed_fn.join(" -> "), sym_name)
        }));
    }
    let block: syn::Block = syn::parse_str(body)
        .map_err(|e| at(format!("body does not parse: {}", e)))?;

    // The body sees its parameters and nothing of the caller.
    let saved_bindings = std::mem::take(&mut ctx.bindings);
    let saved_entities = std::mem::take(&mut ctx.entity_vars);
    let saved_lets = std::mem::take(&mut ctx.lets);
    let saved_poisoned = std::mem::take(&mut ctx.poisoned);
    for (name, arg) in param_names.iter().zip(args) {
        ctx.bindings.insert(name.clone(), arg);
        ctx.lets.insert(name.clone());
    }
    ctx.typed_fn.push(sym_name.clone());
    let result = eval_expr(
        &Expr::Block(syn::ExprBlock { attrs: Vec::new(), label: None, block }), ctx);
    ctx.typed_fn.pop();
    ctx.bindings = saved_bindings;
    ctx.entity_vars = saved_entities;
    ctx.lets = saved_lets;
    ctx.poisoned = saved_poisoned;
    // An error from a nested typed call already names its function.
    let result = result.map_err(|e| {
        let msg = e.to_string();
        if msg.starts_with("arael::function `") { syn::Error::new_spanned(span, msg) } else { at(msg) }
    })?;

    // The result against the signature.
    match (&result, *ret_tuple) {
        (SymVal::Tuple(items), true) => {
            if items.len() != ret_kinds.len() {
                return Err(at(format!("declared to return {} values, the body yields {}",
                    ret_kinds.len(), items.len())));
            }
            for (i, (kind, item)) in ret_kinds.iter().zip(items).enumerate() {
                if !typed_kind_matches(kind, item) {
                    return Err(at(format!("result {} is declared `{}`, the body yields a {}",
                        i, kind, item.type_name())));
                }
            }
        }
        (SymVal::Tuple(items), false) => {
            return Err(at(format!("declared to return one `{}`, the body yields a tuple of {}",
                ret_kinds[0], items.len())));
        }
        (v, true) => {
            return Err(at(format!("declared to return a tuple, the body yields a {}",
                v.type_name())));
        }
        (v, false) => {
            if !typed_kind_matches(&ret_kinds[0], v) {
                return Err(at(format!("declared to return `{}`, the body yields a {}",
                    ret_kinds[0], v.type_name())));
            }
        }
    }
    Ok(result)
}

/// The model root as a call argument: `root`, or the root variable's own
/// name, unless a `let` or a field of that name shadows it.
fn root_arg_name(a: &Expr, ctx: &ConstraintCtx) -> Option<String> {
    let Expr::Path(ep) = a else { return None };
    let ident = ep.path.get_ident()?.to_string();
    if ctx.lets.contains(&ident) || ctx.bindings.contains_key(&ident) {
        return None;
    }
    if ident == "root" {
        // A Ref field named `root` keeps its own meaning.
        let is_field = ctx.entity_vars.get("root")
            .is_some_and(|t| ctx.root.as_ref().is_none_or(|(rt, _)| t != rt));
        return (!is_field).then_some(ident);
    }
    ctx.root.as_ref().is_some_and(|(_, v)| *v == ident).then_some(ident)
}

/// A scalar read off a body binding by its dotted path: the binding
/// itself, or a component of a vector or quaternion binding.
fn scalar_at_path(ctx: &ConstraintCtx, path: &str) -> Option<arael_sym::E> {
    if let Some(SymVal::Scalar(e)) = ctx.bindings.get(path) {
        return Some(e.clone());
    }
    let (head, comp) = path.rsplit_once('.')?;
    match (ctx.bindings.get(head)?, comp) {
        (SymVal::Vec2(v), "x") => Some(v.x.clone()),
        (SymVal::Vec2(v), "y") => Some(v.y.clone()),
        (SymVal::Vec3(v), "x") => Some(v.x.clone()),
        (SymVal::Vec3(v), "y") => Some(v.y.clone()),
        (SymVal::Vec3(v), "z") => Some(v.z.clone()),
        (SymVal::Quat(q), "t") => Some(q.t.clone()),
        (SymVal::Quat(q), "x") => Some(q.v.x.clone()),
        (SymVal::Quat(q), "y") => Some(q.v.y.clone()),
        (SymVal::Quat(q), "z") => Some(q.v.z.clone()),
        _ => None,
    }
}

/// `root` and `root.<field>` in a deriv expression, as the body reads
/// them: the root variable's symbol, and the body's binding for the
/// field. Nothing to do without a root.
fn root_bindings(e: &arael_sym::E, ctx: &ConstraintCtx) -> Result<arael_sym::E, String> {
    let Some((_, root_var)) = &ctx.root else { return Ok(e.clone()) };
    let mut subs: Vec<(arael_sym::E, arael_sym::E)> = Vec::new();
    for v in e.free_vars() {
        if v == "root" {
            subs.push((arael_sym::symbol("root"), arael_sym::symbol(root_var)));
        } else if v.starts_with("root.") {
            let Some(val) = scalar_at_path(ctx, &v) else {
                return Err(format!("`{v}`: no such scalar on the root"));
            };
            subs.push((arael_sym::symbol(&v), val));
        }
    }
    Ok(if subs.is_empty() { e.clone() } else { e.substitute(&subs) })
}

const NO_DERIVATIVE_WHY: &str = "declared without a derivative; add derivs = [...] or return partials";

fn eval_function(
    name: &str,
    args: Vec<SymVal>,
    root_args: &[bool],
    span: &Expr,
    ctx: &ConstraintCtx,
) -> Result<SymVal, syn::Error> {
    let with_root = root_args.iter().any(|r| *r);
    // Delegate scalar functions to arael-sym's name-based lookup. Arity and
    // scalar-ness are validated here since SymVal is a macro-local type.
    if let Some(fnref) = arael_sym::function_by_name(name) {
        if with_root {
            return Err(syn::Error::new_spanned(span, format!("`{name}` takes no root")));
        }
        return match fnref {
            arael_sym::FunctionRef::Unary(f) => {
                if args.len() != 1 {
                    return Err(syn::Error::new_spanned(span, format!("{} expects 1 arg", name)));
                }
                match &args[0] {
                    SymVal::Scalar(e) => Ok(SymVal::Scalar(f(e.clone()))),
                    _ => Err(syn::Error::new_spanned(span, format!("{} expects a scalar argument", name))),
                }
            }
            arael_sym::FunctionRef::Binary(f) => {
                if args.len() != 2 {
                    return Err(syn::Error::new_spanned(span, format!("{} expects 2 args", name)));
                }
                match (&args[0], &args[1]) {
                    (SymVal::Scalar(a), SymVal::Scalar(b)) => Ok(SymVal::Scalar(f(a.clone(), b.clone()))),
                    _ => Err(syn::Error::new_spanned(span, format!("{} expects scalar arguments", name))),
                }
            }
            arael_sym::FunctionRef::Ternary(f) => {
                if args.len() != 3 {
                    return Err(syn::Error::new_spanned(span, format!("{} expects 3 args", name)));
                }
                match (&args[0], &args[1], &args[2]) {
                    (SymVal::Scalar(a), SymVal::Scalar(b), SymVal::Scalar(c)) =>
                        Ok(SymVal::Scalar(f(a.clone(), b.clone(), c.clone()))),
                    _ => Err(syn::Error::new_spanned(span, format!("{} expects scalar arguments", name))),
                }
            }
            arael_sym::FunctionRef::Variadic(f) => {
                let scalars: Vec<arael_sym::E> = args.iter().map(|a| match a {
                    SymVal::Scalar(e) => Ok(e.clone()),
                    other => Err(syn::Error::new_spanned(span,
                        format!("{} expects scalar arguments, got {}", name, other.type_name()))),
                }).collect::<Result<_, _>>()?;
                f(scalars).map(SymVal::Scalar)
                    .map_err(|msg| syn::Error::new_spanned(span, msg))
            }
        };
    }
    // User-defined `#[arael::function]` fallback: consult the macro
    // registry for a matching user function. If found, dispatch through
    // arael-sym's own parser with a bag binding args to param names and
    // registering every other user function. This keeps a single surface
    // language and handles cross-referencing user functions (e.g.
    // elliptic_k's derivative mentions elliptic_e).
    if let Some(uf) = crate::registry_lookup_function(name) {
        let expected_arity = uf.param_names().len();
        if args.len() != expected_arity {
            return Err(syn::Error::new_spanned(span, format!(
                "{} expects {} arg(s), got {}", name, expected_arity, args.len())));
        }
        // The root: first for a function that takes it, nowhere otherwise.
        let takes_root = matches!(&uf, crate::UserFunction::Extern { root: Some(_), .. });
        if takes_root {
            if !root_args[0] {
                return Err(syn::Error::new_spanned(span, format!(
                    "`{name}` reads the model root: pass `root` as its first argument")));
            }
            if root_args[1..].iter().any(|r| *r) {
                return Err(syn::Error::new_spanned(span, format!(
                    "`{name}` takes the root once, as its first argument")));
            }
            if let crate::UserFunction::Extern { root: Some((rty, false)), .. } = &uf
                && let Some((model_root, _)) = &ctx.root
                && rty != model_root
            {
                return Err(syn::Error::new_spanned(span, format!(
                    "`{name}` takes `&{rty}`, and this model's root is `{model_root}`")));
            }
        } else if with_root {
            return Err(syn::Error::new_spanned(span, format!("`{name}` takes no root")));
        }
        let arg_es: Vec<arael_sym::E> = args.iter().map(|a| match a {
            SymVal::Scalar(e) => Ok(e.clone()),
            _ => Err(syn::Error::new_spanned(span,
                format!("{} expects scalar argument(s)", name))),
        }).collect::<Result<_, _>>()?;

        // Build bag for resolving OTHER user-fn calls inside the body.
        // Parameter names themselves are parsed as symbols and then
        // substituted with the actual arg expressions -- that keeps the
        // generated code pointing at the caller's binding (e.g. `m.x.work()`
        // rather than a naked `x`).
        let bag = build_user_function_bag(Some(ctx))?;
        let subs: Vec<(arael_sym::E, arael_sym::E)> = uf.param_names().iter().zip(arg_es.iter())
            .map(|(pname, e)| (arael_sym::symbol(pname), e.clone()))
            .collect();

        match &uf {
            crate::UserFunction::Typed { .. } => {
                return Err(syn::Error::new_spanned(span, format!(
                    "arael::function `{}` is typed: it is called from a constraint body or \
                     another typed function, not from a scalar expression", name)));
            }
            crate::UserFunction::Symbolic { body, .. } => {
                let parsed = arael_sym::parse_with_functions(body, &bag)
                    .map_err(|err| syn::Error::new_spanned(span,
                        format!("arael::function `{}` body parse: {}", name, err)))?;
                return Ok(SymVal::Scalar(parsed.substitute(&subs)));
            }
            crate::UserFunction::Extern { numeric: true, eval_path, .. } => {
                // The value; whether the partials are read is settled per
                // rendered batch.
                let f = arael_sym::extern_func_numeric_derivs(
                    name, expected_arity, eval_path, takes_root, None);
                return Ok(SymVal::Scalar(f(arg_es.clone())));
            }
            crate::UserFunction::Extern { eval_path, deriv_strings, .. } => {
                // Parse each deriv against the full user-function bag plus
                // the user's own param names (so `g(x)` resolves if `g` is
                // another user fn and `x` is our param). The resulting E
                // uses the user's chosen param names as symbols; rewrite
                // those to __p0 / __p1 / ... so arael-sym's chain-rule
                // substitution at diff time works as expected. The root
                // answers to its own name and to `root`, and has a zero
                // derivative; `root.<field>` reads the body's binding.
                fn __dummy_eval(_args: &[f64]) -> f64 { 0.0 }
                let user_param_syms: Vec<arael_sym::E> = uf.param_names().iter()
                    .map(|p| arael_sym::symbol(p)).collect();
                let placeholder_param_syms: Vec<arael_sym::E> = (0..expected_arity)
                    .map(|i| arael_sym::symbol(&format!("__p{}", i))).collect();
                let mut rewrite_subs: Vec<(arael_sym::E, arael_sym::E)> = user_param_syms.iter()
                    .zip(placeholder_param_syms.iter())
                    .map(|(u, p)| (u.clone(), p.clone())).collect();
                if takes_root {
                    rewrite_subs.push((arael_sym::symbol("root"), placeholder_param_syms[0].clone()));
                }

                let mut combined = build_user_function_bag(Some(ctx))?;
                for (pname, e) in uf.param_names().iter().zip(user_param_syms.iter()) {
                    combined.add_symbolic(pname.clone(), std::vec::Vec::<String>::new(), e.clone());
                }
                let mut derivs_e: Vec<arael_sym::E> = Vec::with_capacity(expected_arity);
                if takes_root {
                    derivs_e.push(arael_sym::constant(0.0));
                }
                match deriv_strings {
                    None => {
                        for _ in 0..expected_arity - usize::from(takes_root) {
                            derivs_e.push(arael_sym::no_derivative(name, NO_DERIVATIVE_WHY));
                        }
                    }
                    Some(ds) => for s in ds {
                        let d = arael_sym::parse_with_functions(s, &combined)
                            .map_err(|err| syn::Error::new_spanned(span,
                                format!("arael::function `{}` deriv parse: {}", name, err)))?;
                        let d = root_bindings(&d.substitute(&rewrite_subs), ctx)
                            .map_err(|err| syn::Error::new_spanned(span,
                                format!("arael::function `{}` deriv: {}", name, err)))?;
                        derivs_e.push(d);
                    },
                }
                let node = arael_sym::extern_func(
                    name,
                    expected_arity,
                    eval_path,
                    {
                        let derivs_e = derivs_e.clone();
                        move |_: std::vec::Vec<arael_sym::E>| derivs_e.clone()
                    },
                    __dummy_eval,
                )(arg_es.clone());
                return Ok(SymVal::Scalar(node));
            }
        }
    }

    // Vector-typed functions stay local: they operate on the macro's
    // SymVal::Vec2 type, which arael-sym doesn't know about.
    match name {
        "dot" | "cross2" => {
            if args.len() != 2 { return Err(syn::Error::new_spanned(span, format!("{} expects 2 args", name))); }
            let mut it = args.into_iter();
            let a = it.next().unwrap();
            let b = it.next().unwrap();
            if name == "dot" {
                sym_mul(a, b, span)
            } else {
                match (a, b) {
                    (SymVal::Vec2(va), SymVal::Vec2(vb)) => Ok(SymVal::Scalar(va.cross(&vb))),
                    _ => Err(syn::Error::new_spanned(span, "cross2 expects Vec2 arguments")),
                }
            }
        }
        _ => Err(syn::Error::new_spanned(span, format!("unknown function '{}' in constraint", name))),
    }
}

/// Parse an index expression that must be a literal integer.
fn literal_index(index_expr: &Expr) -> Result<usize, syn::Error> {
    if let Expr::Lit(lit) = index_expr
        && let syn::Lit::Int(li) = &lit.lit {
            return li.base10_parse();
        }
    Err(syn::Error::new_spanned(index_expr, "index must be a literal integer"))
}

/// Extract Vec3 from SymVal, coercing UniversalEulerAngles to its composed ea.
fn as_vec3(v: SymVal) -> Option<vect3sym> {
    match v {
        SymVal::Vec3(v) => Some(v),
        SymVal::UniversalEulerAngles { ea, .. } => Some(ea),
        _ => None,
    }
}

fn sym_add(left: SymVal, right: SymVal, span: &Expr) -> Result<SymVal, syn::Error> {
    match (&left, &right) {
        (SymVal::Scalar(_), SymVal::Scalar(_)) => {
            if let (SymVal::Scalar(a), SymVal::Scalar(b)) = (left, right) { Ok(SymVal::Scalar(a + b)) } else { unreachable!() }
        }
        (SymVal::Vec2(_), SymVal::Vec2(_)) => {
            if let (SymVal::Vec2(a), SymVal::Vec2(b)) = (left, right) { Ok(SymVal::Vec2(a + b)) } else { unreachable!() }
        }
        (SymVal::Mat2(_), SymVal::Mat2(_)) => {
            if let (SymVal::Mat2(a), SymVal::Mat2(b)) = (left, right) { Ok(SymVal::Mat2(a + b)) } else { unreachable!() }
        }
        (SymVal::Mat3(_), SymVal::Mat3(_)) => {
            if let (SymVal::Mat3(a), SymVal::Mat3(b)) = (left, right) { Ok(SymVal::Mat3(a + b)) } else { unreachable!() }
        }
        (SymVal::Quat(_), SymVal::Quat(_)) => {
            if let (SymVal::Quat(a), SymVal::Quat(b)) = (left, right) { Ok(SymVal::Quat(a + b)) } else { unreachable!() }
        }
        (SymVal::VecN(a), SymVal::VecN(b)) => {
            if a.len() != b.len() {
                return Err(syn::Error::new_spanned(span,
                    format!("vector dims {} vs {} in addition", a.len(), b.len())));
            }
            if let (SymVal::VecN(a), SymVal::VecN(b)) = (left, right) { Ok(SymVal::VecN(a + b)) } else { unreachable!() }
        }
        (SymVal::MatN(a), SymVal::MatN(b)) => {
            if (a.nrows(), a.ncols()) != (b.nrows(), b.ncols()) {
                return Err(syn::Error::new_spanned(span,
                    format!("matrix dims {}x{} vs {}x{} in addition",
                        a.nrows(), a.ncols(), b.nrows(), b.ncols())));
            }
            if let (SymVal::MatN(a), SymVal::MatN(b)) = (left, right) { Ok(SymVal::MatN(a + b)) } else { unreachable!() }
        }
        _ => {
            if let (Some(a), Some(b)) = (as_vec3(left), as_vec3(right)) {
                Ok(SymVal::Vec3(a + b))
            } else {
                Err(syn::Error::new_spanned(span, "type mismatch in addition"))
            }
        }
    }
}

fn sym_sub(left: SymVal, right: SymVal, span: &Expr) -> Result<SymVal, syn::Error> {
    match (&left, &right) {
        (SymVal::Scalar(_), SymVal::Scalar(_)) => {
            if let (SymVal::Scalar(a), SymVal::Scalar(b)) = (left, right) { Ok(SymVal::Scalar(a - b)) } else { unreachable!() }
        }
        (SymVal::Vec2(_), SymVal::Vec2(_)) => {
            if let (SymVal::Vec2(a), SymVal::Vec2(b)) = (left, right) { Ok(SymVal::Vec2(a - b)) } else { unreachable!() }
        }
        (SymVal::Mat2(_), SymVal::Mat2(_)) => {
            if let (SymVal::Mat2(a), SymVal::Mat2(b)) = (left, right) { Ok(SymVal::Mat2(a - b)) } else { unreachable!() }
        }
        (SymVal::Mat3(_), SymVal::Mat3(_)) => {
            if let (SymVal::Mat3(a), SymVal::Mat3(b)) = (left, right) { Ok(SymVal::Mat3(a - b)) } else { unreachable!() }
        }
        (SymVal::Quat(_), SymVal::Quat(_)) => {
            if let (SymVal::Quat(a), SymVal::Quat(b)) = (left, right) { Ok(SymVal::Quat(a - b)) } else { unreachable!() }
        }
        (SymVal::VecN(a), SymVal::VecN(b)) => {
            if a.len() != b.len() {
                return Err(syn::Error::new_spanned(span,
                    format!("vector dims {} vs {} in subtraction", a.len(), b.len())));
            }
            if let (SymVal::VecN(a), SymVal::VecN(b)) = (left, right) { Ok(SymVal::VecN(a - b)) } else { unreachable!() }
        }
        (SymVal::MatN(a), SymVal::MatN(b)) => {
            if (a.nrows(), a.ncols()) != (b.nrows(), b.ncols()) {
                return Err(syn::Error::new_spanned(span,
                    format!("matrix dims {}x{} vs {}x{} in subtraction",
                        a.nrows(), a.ncols(), b.nrows(), b.ncols())));
            }
            if let (SymVal::MatN(a), SymVal::MatN(b)) = (left, right) { Ok(SymVal::MatN(a - b)) } else { unreachable!() }
        }
        _ => {
            if let (Some(a), Some(b)) = (as_vec3(left), as_vec3(right)) {
                Ok(SymVal::Vec3(a - b))
            } else {
                Err(syn::Error::new_spanned(span, "type mismatch in subtraction"))
            }
        }
    }
}

fn sym_mul(left: SymVal, right: SymVal, span: &Expr) -> Result<SymVal, syn::Error> {
    // Euler angle params coerce to their composed angle vector, exactly as
    // in sym_add/sym_sub.
    let left = match left {
        SymVal::UniversalEulerAngles { ea, .. } => SymVal::Vec3(ea),
        other => other,
    };
    let right = match right {
        SymVal::UniversalEulerAngles { ea, .. } => SymVal::Vec3(ea),
        other => other,
    };
    match (left, right) {
        (SymVal::Scalar(a), SymVal::Scalar(b)) => Ok(SymVal::Scalar(a * b)),
        (SymVal::Scalar(a), SymVal::Vec2(b)) => Ok(SymVal::Vec2(arael_sym::geo::vect2sym { x: a.clone() * b.x, y: a * b.y })),
        (SymVal::Vec2(a), SymVal::Scalar(b)) => Ok(SymVal::Vec2(arael_sym::geo::vect2sym { x: a.x * b.clone(), y: a.y * b })),
        (SymVal::Scalar(a), SymVal::Vec3(b)) => Ok(SymVal::Vec3(a * b)),
        (SymVal::Vec3(a), SymVal::Scalar(b)) => Ok(SymVal::Vec3(a * b)),
        (SymVal::Vec2(a), SymVal::Vec2(b)) => Ok(SymVal::Scalar(a * b)), // dot product
        (SymVal::Vec3(a), SymVal::Vec3(b)) => Ok(SymVal::Scalar(a * b)), // dot product
        (SymVal::Mat2(a), SymVal::Vec2(b)) => Ok(SymVal::Vec2(a * b)),
        (SymVal::Mat2(a), SymVal::Mat2(b)) => Ok(SymVal::Mat2(a * b)),
        (SymVal::Mat3(a), SymVal::Vec3(b)) => Ok(SymVal::Vec3(a * b)),
        (SymVal::Mat3(a), SymVal::Mat3(b)) => Ok(SymVal::Mat3(a * b)),
        (SymVal::Vec2(a), SymVal::Mat2(b)) => Ok(SymVal::Vec2(a * b)), // v * M = M^T v
        (SymVal::Vec3(a), SymVal::Mat3(b)) => Ok(SymVal::Vec3(a * b)), // v * M = M^T v
        (SymVal::Scalar(a), SymVal::Mat2(b)) => Ok(SymVal::Mat2(a * b)),
        (SymVal::Mat2(a), SymVal::Scalar(b)) => Ok(SymVal::Mat2(a * b)),
        (SymVal::Scalar(a), SymVal::Mat3(b)) => Ok(SymVal::Mat3(a * b)),
        (SymVal::Mat3(a), SymVal::Scalar(b)) => Ok(SymVal::Mat3(a * b)),
        (SymVal::Quat(a), SymVal::Quat(b)) => Ok(SymVal::Quat(a * b)), // Hamilton product
        (SymVal::Scalar(a), SymVal::Quat(b)) => Ok(SymVal::Quat(a * b)),
        (SymVal::Quat(a), SymVal::Scalar(b)) => Ok(SymVal::Quat(a * b)),
        // A transform acts on a point and composes with a transform.
        (SymVal::Transform(a), SymVal::Vec3(b)) => Ok(SymVal::Vec3(a * b)),
        (SymVal::Transform(a), SymVal::Transform(b)) => Ok(SymVal::Transform(a * b)),
        (SymVal::Vec3(_), SymVal::Transform(_)) => Err(syn::Error::new_spanned(span,
            "a transform acts from the left: write `transform * point`")),
        (SymVal::Transform(_), other) | (other, SymVal::Transform(_)) =>
            Err(syn::Error::new_spanned(span,
                format!("a transform multiplies a vec3 or another transform, not {}",
                    other.type_name()))),
        // N-dimensional arms. Results narrow (dims 2/3 become the fixed
        // types); dims are checked here so mismatches carry the span.
        (SymVal::Scalar(a), SymVal::VecN(b)) => Ok(SymVal::VecN(b * a)),
        (SymVal::VecN(a), SymVal::Scalar(b)) => Ok(SymVal::VecN(a * b)),
        (SymVal::Scalar(a), SymVal::MatN(b)) => Ok(SymVal::MatN(a * b)),
        (SymVal::MatN(a), SymVal::Scalar(b)) => Ok(SymVal::MatN(a * b)),
        (SymVal::VecN(a), SymVal::VecN(b)) => {
            if a.len() != b.len() {
                return Err(syn::Error::new_spanned(span,
                    format!("vector dims {} vs {} in dot product", a.len(), b.len())));
            }
            Ok(SymVal::Scalar(a * b))
        }
        (SymVal::MatN(a), SymVal::VecN(b)) => {
            if a.ncols() != b.len() {
                return Err(syn::Error::new_spanned(span,
                    format!("matrix {}x{} times vector of dim {}", a.nrows(), a.ncols(), b.len())));
            }
            Ok(narrow_vec(a * b))
        }
        (SymVal::MatN(a), SymVal::Vec2(b)) => {
            if a.ncols() != 2 {
                return Err(syn::Error::new_spanned(span,
                    format!("matrix {}x{} times vector of dim 2", a.nrows(), a.ncols())));
            }
            Ok(narrow_vec(a * widen_vec2(&b)))
        }
        (SymVal::MatN(a), SymVal::Vec3(b)) => {
            if a.ncols() != 3 {
                return Err(syn::Error::new_spanned(span,
                    format!("matrix {}x{} times vector of dim 3", a.nrows(), a.ncols())));
            }
            Ok(narrow_vec(a * widen_vec3(&b)))
        }
        // v * M = M^T v, mirroring the fixed-type convention.
        (SymVal::VecN(a), SymVal::MatN(b)) => {
            if b.nrows() != a.len() {
                return Err(syn::Error::new_spanned(span,
                    format!("vector of dim {} times matrix {}x{}", a.len(), b.nrows(), b.ncols())));
            }
            Ok(narrow_vec(b.transpose() * a))
        }
        (SymVal::Vec2(a), SymVal::MatN(b)) => {
            if b.nrows() != 2 {
                return Err(syn::Error::new_spanned(span,
                    format!("vector of dim 2 times matrix {}x{}", b.nrows(), b.ncols())));
            }
            Ok(narrow_vec(b.transpose() * widen_vec2(&a)))
        }
        (SymVal::Vec3(a), SymVal::MatN(b)) => {
            if b.nrows() != 3 {
                return Err(syn::Error::new_spanned(span,
                    format!("vector of dim 3 times matrix {}x{}", b.nrows(), b.ncols())));
            }
            Ok(narrow_vec(b.transpose() * widen_vec3(&a)))
        }
        (SymVal::MatN(a), SymVal::MatN(b)) => {
            if a.ncols() != b.nrows() {
                return Err(syn::Error::new_spanned(span,
                    format!("matrix {}x{} times matrix {}x{}",
                        a.nrows(), a.ncols(), b.nrows(), b.ncols())));
            }
            Ok(narrow_mat(a * b))
        }
        (SymVal::MatN(a), SymVal::Mat2(b)) => {
            if a.ncols() != 2 {
                return Err(syn::Error::new_spanned(span,
                    format!("matrix {}x{} times matrix 2x2", a.nrows(), a.ncols())));
            }
            Ok(narrow_mat(a * widen_mat2(&b)))
        }
        (SymVal::MatN(a), SymVal::Mat3(b)) => {
            if a.ncols() != 3 {
                return Err(syn::Error::new_spanned(span,
                    format!("matrix {}x{} times matrix 3x3", a.nrows(), a.ncols())));
            }
            Ok(narrow_mat(a * widen_mat3(&b)))
        }
        (SymVal::Mat2(a), SymVal::MatN(b)) => {
            if b.nrows() != 2 {
                return Err(syn::Error::new_spanned(span,
                    format!("matrix 2x2 times matrix {}x{}", b.nrows(), b.ncols())));
            }
            Ok(narrow_mat(widen_mat2(&a) * b))
        }
        (SymVal::Mat3(a), SymVal::MatN(b)) => {
            if b.nrows() != 3 {
                return Err(syn::Error::new_spanned(span,
                    format!("matrix 3x3 times matrix {}x{}", b.nrows(), b.ncols())));
            }
            Ok(narrow_mat(widen_mat3(&a) * b))
        }
        _ => Err(syn::Error::new_spanned(span, "type mismatch in multiplication")),
    }
}

/// Static constructor dispatch for `matrix2sym::rotation(angle)` etc.
/// Match-by-last-two-segments lets users write either `matrix2sym::rotation(x)`
/// (with `use arael::matrix::matrix2sym;`) or the fully qualified
/// `arael::matrix::matrix2sym::rotation(x)`; both end with the same pair.
fn eval_static_constructor(ty: &str, func: &str, args: Vec<SymVal>, span: &Expr)
    -> Result<SymVal, syn::Error>
{
    // Small extractors so each constructor arm reads as its signature.
    let scalar = |i: usize| -> Result<E, syn::Error> {
        match &args[i] {
            SymVal::Scalar(e) => Ok(e.clone()),
            other => Err(syn::Error::new_spanned(span,
                format!("{}::{} argument {} must be scalar, got {}",
                    ty, func, i + 1, other.type_name()))),
        }
    };
    let vec2 = |i: usize| -> Result<vect2sym, syn::Error> {
        match &args[i] {
            SymVal::Vec2(v) => Ok(v.clone()),
            other => Err(syn::Error::new_spanned(span,
                format!("{}::{} argument {} must be Vec2, got {}",
                    ty, func, i + 1, other.type_name()))),
        }
    };
    let vec3 = |i: usize| -> Result<vect3sym, syn::Error> {
        match &args[i] {
            SymVal::Vec3(v) => Ok(v.clone()),
            other => Err(syn::Error::new_spanned(span,
                format!("{}::{} argument {} must be Vec3, got {}",
                    ty, func, i + 1, other.type_name()))),
        }
    };
    let arity = |n: usize| -> Result<(), syn::Error> {
        if args.len() == n { Ok(()) } else {
            Err(syn::Error::new_spanned(span,
                format!("{}::{} expects {} argument(s), got {}",
                    ty, func, n, args.len())))
        }
    };

    match (ty, func) {
        ("matrix2sym", "rotation") => {
            arity(1)?;
            Ok(SymVal::Mat2(matrix2sym::rotation(scalar(0)?)))
        }
        ("matrix2sym", "rotation_from_sincos") => {
            arity(2)?;
            Ok(SymVal::Mat2(matrix2sym::rotation_from_sincos(scalar(0)?, scalar(1)?)))
        }
        ("matrix2sym", "identity") => {
            arity(0)?;
            Ok(SymVal::Mat2(matrix2sym::identity()))
        }
        ("matrix2sym", "from_rows") => {
            arity(2)?;
            Ok(SymVal::Mat2(matrix2sym::from_rows(vec2(0)?, vec2(1)?)))
        }
        ("matrix2sym", "from_cols") => {
            arity(2)?;
            Ok(SymVal::Mat2(matrix2sym::from_cols(vec2(0)?, vec2(1)?)))
        }
        ("matrix2sym", "from_elements") => {
            arity(4)?;
            Ok(SymVal::Mat2(matrix2sym::from_elements(
                scalar(0)?, scalar(1)?, scalar(2)?, scalar(3)?)))
        }
        ("matrix3sym", "identity") => {
            arity(0)?;
            Ok(SymVal::Mat3(matrix3sym::identity()))
        }
        ("matrix3sym", "from_rows") => {
            arity(3)?;
            Ok(SymVal::Mat3(matrix3sym::from_rows(vec3(0)?, vec3(1)?, vec3(2)?)))
        }
        ("matrix3sym", "from_cols") => {
            arity(3)?;
            Ok(SymVal::Mat3(matrix3sym::from_cols(vec3(0)?, vec3(1)?, vec3(2)?)))
        }
        ("matrix3sym", "from_elements") => {
            arity(9)?;
            Ok(SymVal::Mat3(matrix3sym::from_elements(
                scalar(0)?, scalar(1)?, scalar(2)?,
                scalar(3)?, scalar(4)?, scalar(5)?,
                scalar(6)?, scalar(7)?, scalar(8)?)))
        }
        ("matrix3sym", "rotation_from_euler_angles") => {
            arity(1)?;
            Ok(SymVal::Mat3(matrix3sym::rotation_from_euler_angles(&vec3(0)?)))
        }
        ("matrix3sym", "rotation_from_axis_angle") => {
            arity(2)?;
            Ok(SymVal::Mat3(matrix3sym::rotation_from_axis_angle(&vec3(0)?, scalar(1)?)))
        }
        // The rotation of the normalized first-order quaternion
        // (1, v/2) -- rational (no trig), exact for every v, and the same
        // retraction `QuaternionParam` applies internally. A component
        // that owns its own rotation delta builds its chart with this.
        ("matrix3sym", "from_rotation_vector_small") => {
            arity(1)?;
            Ok(SymVal::Mat3(matrix3sym::from_rotation_vector_small(&vec3(0)?)))
        }
        ("vect2sym", "from_components") => {
            arity(2)?;
            Ok(SymVal::Vec2(vect2sym::from_components(scalar(0)?, scalar(1)?)))
        }
        ("vect3sym", "from_components") => {
            arity(3)?;
            Ok(SymVal::Vec3(vect3sym::from_components(scalar(0)?, scalar(1)?, scalar(2)?)))
        }
        ("quaternsym", "identity") => {
            arity(0)?;
            Ok(SymVal::Quat(quaternsym::identity()))
        }
        ("quaternsym", "from_euler_angles") => {
            arity(1)?;
            Ok(SymVal::Quat(quaternsym::from_euler_angles(&vec3(0)?)))
        }
        ("quaternsym", "from_axis_angle") => {
            arity(2)?;
            Ok(SymVal::Quat(quaternsym::from_axis_angle(&vec3(0)?, scalar(1)?)))
        }
        _ => Err(syn::Error::new_spanned(span,
            format!("unsupported constructor `{}::{}` in constraint", ty, func))),
    }
}

fn sym_div(left: SymVal, right: SymVal, span: &Expr) -> Result<SymVal, syn::Error> {
    let left = match left {
        SymVal::UniversalEulerAngles { ea, .. } => SymVal::Vec3(ea),
        other => other,
    };
    match (left, right) {
        (SymVal::Scalar(a), SymVal::Scalar(b)) => Ok(SymVal::Scalar(a / b)),
        (SymVal::Vec2(a), SymVal::Scalar(b)) => Ok(SymVal::Vec2(a / b)),
        (SymVal::Vec3(a), SymVal::Scalar(b)) => Ok(SymVal::Vec3(a / b)),
        (SymVal::VecN(a), SymVal::Scalar(b)) => Ok(SymVal::VecN(a / b)),
        (SymVal::MatN(a), SymVal::Scalar(b)) => Ok(SymVal::MatN(
            arael_sym::matrixsym::from_rows(
                a.rows.into_iter().map(|r| r / b.clone()).collect()))),
        _ => Err(syn::Error::new_spanned(span, "unsupported division types")),
    }
}

fn sym_rem(left: SymVal, right: SymVal, span: &Expr) -> Result<SymVal, syn::Error> {
    match (left, right) {
        // `%` is the cross product operator, mirroring the runtime vect3.
        (SymVal::Vec3(a), SymVal::Vec3(b)) => Ok(SymVal::Vec3(a % b)),
        _ => Err(syn::Error::new_spanned(span,
            "`%` (cross product) requires Vec3 operands")),
    }
}

// ---------------------------------------------------------------------------
// Constraint attribute parsing and code generation
// ---------------------------------------------------------------------------

pub struct ConstraintVar {
    pub name: String,
    pub type_name: Option<String>,
}

pub struct ConstraintAttr {
    /// Declared block-field names on the constraint struct. Single-ident
    /// form `constraint(hb, ...)` parses to a 1-element Vec; bracketed form
    /// `constraint([hb_ab, hb_ac, hb_bc], ...)` parses to N elements. Each
    /// element may be a dotted path (e.g. `pose.hb_pose`) for remote-block
    /// references.
    pub block_fields: Vec<String>,
    pub parent_name: Option<String>,  // e.g. "lm" for parent=lm
    /// `parent.parent = <name>`: an alias for the entity two levels up
    /// in the mixed parent-cross form.
    pub ancestor_name: Option<String>,
    pub guard: Option<String>,        // runtime guard expression, e.g. "self.info.gps.is_some()"
    pub loss: Option<String>,         // robust loss closure, e.g. "|s| loss_huber(s, self.k)"
    pub name: Option<String>,         // optional label for Jacobian rows, e.g. name = "sweep"
    pub vars: Vec<ConstraintVar>,     // explicit variables (legacy, may be empty)
    pub body_stmts: Vec<Stmt>,
}

impl ConstraintAttr {
    /// The first (and for single-block constraints, only) block-field name.
    /// Shorthand for `&self.block_fields[0]`; callers that currently handle
    /// only one block continue to use this. Multi-block routing uses
    /// `block_fields` directly.
    pub fn primary_block_field(&self) -> &str { &self.block_fields[0] }
}

/// Parse all `#[arael(constraint(...))]` attributes (supports multiple per struct).
#[allow(dead_code)]
pub fn parse_constraint_attrs(attrs: &[syn::Attribute]) -> syn::Result<Vec<ConstraintAttr>> {
    let mut results = Vec::new();
    for attr in attrs {
        if !attr.path().is_ident("arael") { continue; }
        let content: TokenStream2 = attr.parse_args()?;
        let tokens: Vec<proc_macro2::TokenTree> = content.into_iter().collect();
        if tokens.is_empty() { continue; }

        if let proc_macro2::TokenTree::Ident(ref ident) = tokens[0] {
            if *ident != "constraint" { continue; }

            if tokens.len() < 2 {
                return Err(syn::Error::new_spanned(ident, "expected constraint(...)"));
            }
            if let proc_macro2::TokenTree::Group(ref group) = tokens[1] {
                if group.delimiter() != proc_macro2::Delimiter::Parenthesis {
                    return Err(syn::Error::new_spanned(ident, "expected parentheses after constraint"));
                }
                let inner: Vec<proc_macro2::TokenTree> = group.stream().into_iter().collect();
                if let Some(c) = parse_constraint_inner_impl(&inner, ident)? {
                    results.push(c);
                }
            }
        }
    }
    Ok(results)
}

fn parse_constraint_inner_impl(
    tokens: &[proc_macro2::TokenTree],
    err_span: &proc_macro2::Ident,
) -> syn::Result<Option<ConstraintAttr>> {
    // Syntax: constraint(hb, [parent=name,] [var: Type, ...], { body })
    // Multi-block form: constraint([hb_ab, hb_ac, hb_bc], [parent=...,] { body })
    let mut pos = 0;
    let mut block_fields: Vec<String> = Vec::new();
    let mut parent_name: Option<String> = None;
    let mut ancestor_name: Option<String> = None;
    let mut guard: Option<String> = None;
    let mut loss: Option<String> = None;
    let mut name_label: Option<String> = None;
    let mut vars: Vec<ConstraintVar> = Vec::new();
    // Track the first-token span of each positional block field so we
    // can point errors back at the offending item. Only populated for
    // items that come in via the positional loop below; entries from
    // the bracketed branch skip this vec because the bracketed form is
    // unrestricted (any N >= 1 is fine).
    let mut positional_spans: Vec<proc_macro2::Span> = Vec::new();
    let mut was_bracketed = false;

    // Bracketed list form: first token is [ ... ]. Walk its stream as a
    // comma-separated list of (dotted) idents to populate block_fields.
    if let Some(proc_macro2::TokenTree::Group(g)) = tokens.first()
        && g.delimiter() == proc_macro2::Delimiter::Bracket {
            let inner: Vec<proc_macro2::TokenTree> = g.stream().into_iter().collect();
            let mut ipos = 0;
            while ipos < inner.len() {
                match &inner[ipos] {
                    proc_macro2::TokenTree::Ident(id) => {
                        let mut full_name = id.to_string();
                        ipos += 1;
                        // Collect dotted segments: ident.ident.ident
                        while let Some(proc_macro2::TokenTree::Punct(p)) = inner.get(ipos) {
                            if p.as_char() == '.' {
                                ipos += 1;
                                if let Some(proc_macro2::TokenTree::Ident(next_id)) = inner.get(ipos) {
                                    full_name = format!("{}.{}", full_name, next_id);
                                    ipos += 1;
                                } else { break; }
                            } else { break; }
                        }
                        block_fields.push(full_name);
                    }
                    proc_macro2::TokenTree::Punct(p) if p.as_char() == ',' => { ipos += 1; }
                    tt => return Err(syn::Error::new_spanned(err_span,
                        format!("expected ident or ',' in constraint block list, got `{}`", tt))),
                }
            }
            if block_fields.is_empty() {
                return Err(syn::Error::new_spanned(err_span,
                    "constraint block list must name at least one field"));
            }
            pos += 1;
            was_bracketed = true;
            // Skip optional trailing comma between list and next arg
            if let Some(proc_macro2::TokenTree::Punct(p)) = tokens.get(pos)
                && p.as_char() == ',' { pos += 1; }
        }

    loop {
        match tokens.get(pos) {
            Some(proc_macro2::TokenTree::Ident(id)) => {
                let name = id.to_string();
                let ident_span = id.span();
                pos += 1;
                // Check for = (parent=lm) or : (var: Type)
                match tokens.get(pos) {
                    Some(proc_macro2::TokenTree::Punct(p)) if p.as_char() == '=' => {
                        pos += 1;
                        if name == "parent" {
                            if let Some(proc_macro2::TokenTree::Ident(val)) = tokens.get(pos) {
                                parent_name = Some(val.to_string());
                                pos += 1;
                            } else {
                                return Err(syn::Error::new(ident_span,
                                    "parent = expects an entity field name"));
                            }
                        } else if name == "guard" {
                            // Collect tokens until the comma before the body.
                            // A top-level brace group only terminates the
                            // guard when it is the FINAL token (the body with
                            // a missing comma) -- guards may legitimately
                            // contain block expressions.
                            let mut guard_tokens = Vec::new();
                            while pos < tokens.len() {
                                match &tokens[pos] {
                                    proc_macro2::TokenTree::Punct(p) if p.as_char() == ',' => break,
                                    proc_macro2::TokenTree::Group(g)
                                        if g.delimiter() == proc_macro2::Delimiter::Brace
                                            && pos + 1 == tokens.len() => break,
                                    t => { guard_tokens.push(t.clone()); pos += 1; }
                                }
                            }
                            let guard_ts: proc_macro2::TokenStream = guard_tokens.into_iter().collect();
                            guard = Some(guard_ts.to_string());
                        } else if name == "loss" {
                            // A robust-loss closure `|s| <expr>`. Collect its
                            // tokens up to the comma before the body, with the
                            // same final-brace guard as `guard` (a trailing
                            // `{ body }` with no comma terminates it).
                            let mut loss_tokens = Vec::new();
                            while pos < tokens.len() {
                                match &tokens[pos] {
                                    proc_macro2::TokenTree::Punct(p) if p.as_char() == ',' => break,
                                    proc_macro2::TokenTree::Group(g)
                                        if g.delimiter() == proc_macro2::Delimiter::Brace
                                            && pos + 1 == tokens.len() => break,
                                    t => { loss_tokens.push(t.clone()); pos += 1; }
                                }
                            }
                            let loss_ts: proc_macro2::TokenStream = loss_tokens.into_iter().collect();
                            loss = Some(loss_ts.to_string());
                        } else if name == "name" {
                            // Expect a string literal
                            if let Some(proc_macro2::TokenTree::Literal(lit)) = tokens.get(pos) {
                                let s = lit.to_string();
                                // Strip surrounding quotes
                                if s.starts_with('"') && s.ends_with('"') && s.len() >= 2 {
                                    name_label = Some(s[1..s.len()-1].to_string());
                                } else {
                                    return Err(syn::Error::new_spanned(err_span,
                                        "name = \"...\" expects a string literal"));
                                }
                                pos += 1;
                            } else {
                                return Err(syn::Error::new_spanned(err_span,
                                    "name = \"...\" expects a string literal"));
                            }
                        } else {
                            // A silently swallowed key here is dangerous:
                            // `gaurd = ...` would compile as an unguarded,
                            // always-active constraint.
                            return Err(syn::Error::new(ident_span,
                                format!("unknown constraint attribute key `{}`, expected `parent`, `guard`, `loss`, or `name`", name)));
                        }
                    }
                    Some(proc_macro2::TokenTree::Punct(p)) if p.as_char() == ':' => {
                        pos += 1;
                        let type_name = match tokens.get(pos) {
                            Some(proc_macro2::TokenTree::Ident(type_id)) => {
                                pos += 1;
                                Some(type_id.to_string())
                            }
                            _ => return Err(syn::Error::new_spanned(err_span, "expected type after :")),
                        };
                        if block_fields.is_empty() {
                            block_fields.push(name);
                            positional_spans.push(ident_span);
                        } else {
                            vars.push(ConstraintVar { name, type_name });
                        }
                    }
                    _ => {
                        // Check for dotted path: ident.ident (e.g., pose.hb_pose)
                        let mut full_name = name.clone();
                        while let Some(proc_macro2::TokenTree::Punct(p)) = tokens.get(pos) {
                            if p.as_char() == '.' {
                                pos += 1;
                                if let Some(proc_macro2::TokenTree::Ident(next_id)) = tokens.get(pos) {
                                    full_name = format!("{}.{}", full_name, next_id);
                                    pos += 1;
                                } else {
                                    break;
                                }
                            } else {
                                break;
                            }
                        }
                        // `parent.parent = <name>`: the alias for the
                        // entity two levels up (mixed parent-cross form).
                        if full_name == "parent.parent"
                            && matches!(tokens.get(pos),
                                Some(proc_macro2::TokenTree::Punct(p)) if p.as_char() == '=')
                        {
                            pos += 1;
                            if let Some(proc_macro2::TokenTree::Ident(val)) = tokens.get(pos) {
                                ancestor_name = Some(val.to_string());
                                pos += 1;
                            } else {
                                return Err(syn::Error::new(ident_span,
                                    "parent.parent = expects an alias name"));
                            }
                            continue;
                        }
                        // Any bare ident / dotted path at a positional
                        // slot (not `name=val`, not `name: Type`) is a
                        // block-field reference. The positional form
                        // is restricted: see the post-loop check for
                        // the allowed shapes.
                        block_fields.push(full_name);
                        positional_spans.push(ident_span);
                    }
                }
            }
            Some(proc_macro2::TokenTree::Punct(p)) if p.as_char() == ',' => {
                pos += 1;
            }
            Some(proc_macro2::TokenTree::Group(g))
                if g.delimiter() == proc_macro2::Delimiter::Brace => {
                break;
            }
            _ => {
                return Err(syn::Error::new_spanned(err_span,
                    "expected: constraint(hb, [parent=name,] { body })"));
            }
        }
    }

    if block_fields.is_empty() {
        return Err(syn::Error::new_spanned(err_span,
            "constraint needs at least the block field name"));
    }

    // Positional block lists are restricted to N = 1. Any N >= 2 list
    // (including `(<local>, coo)`) must use the bracketed
    // form `constraint([a, b, ...], { body })` so the attribute has one
    // unambiguous shape for multi-block constraints.
    if !was_bracketed && positional_spans.len() >= 2 {
        let span = positional_spans[1];
        return Err(syn::Error::new(span,
            "constraint(...) accepts a single positional block; wrap \
             N >= 2 block lists in brackets: \
             `constraint([a, b, ...], { body })`"));
    }

    // `coo` names the solve's COO list, and a list holds it in exactly two
    // shapes: alone (the N-ary form over the constraint's refs) or second
    // behind the constraint struct's own SelfBlock. Anything else is
    // rejected here, before the resolution paths see it: each of them
    // reads one slot and would take a stray `coo` for a form it is not.
    let coo_count = block_fields.iter().filter(|b| *b == "coo").count();
    if coo_count > 1 {
        return Err(syn::Error::new_spanned(err_span,
            "`coo` is named twice -- the COO list is one place: write \
             `constraint(coo, { body })` for the cross pairs of every Ref \
             field, or `constraint([<selfblock>, coo], { body })` for an \
             entity's pairs with the root or its containing parent"));
    }
    if coo_count == 1 && block_fields.len() > 2 {
        return Err(syn::Error::new_spanned(err_span,
            "`coo` takes at most one companion, the constraint struct's own \
             SelfBlock: `constraint([<selfblock>, coo], { body })`"));
    }
    if coo_count == 1 && block_fields.len() == 2 {
        if block_fields[0] == "coo" {
            return Err(syn::Error::new_spanned(err_span,
                "`coo` goes second: `constraint([<selfblock>, coo], { body })` \
                 -- the SelfBlock names the entity, `coo` where its pairs with \
                 the root or the containing parent go"));
        }
        if block_fields[0].contains('.') {
            return Err(syn::Error::new_spanned(err_span, format!(
                "`[{}, coo]`: the companion of `coo` is this struct's own \
                 SelfBlock field, not a `root.` or `parent.` block -- \
                 `constraint([<selfblock>, coo], {{ body }})`, with the root's \
                 or the parent's params read in the body", block_fields[0])));
        }
    }

    // Parse the body block
    let body_group = match tokens.get(pos) {
        Some(proc_macro2::TokenTree::Group(g)) => g,
        _ => return Err(syn::Error::new_spanned(err_span, "expected { body }")),
    };
    let block_tokens = proc_macro2::TokenStream::from(
        proc_macro2::TokenTree::Group(body_group.clone())
    );
    let block: syn::Block = syn::parse2(block_tokens)?;

    Ok(Some(ConstraintAttr {
        block_fields,
        parent_name,
        ancestor_name,
        guard,
        loss,
        name: name_label,
        vars,
        body_stmts: block.stmts,
    }))
}

/// Generate the debug `constraints()` function that returns symbolic expressions.
pub fn generate_constraint_impl(
    struct_name: &syn::Ident,
    fields: &syn::punctuated::Punctuated<syn::Field, syn::token::Comma>,
    constraint: &ConstraintAttr,
) -> syn::Result<TokenStream2> {
    // Build variable setup: let pose = Pose::sym("pose"); etc.
    let struct_layout = registry_lookup(&struct_name.to_string());
    let ref_paths = struct_layout.as_ref().map(|l| &l.ref_paths[..]).unwrap_or(&[]);

    let block_field = fields.iter().find(|f| {
        f.ident.as_ref().map(|i| i.to_string()) == Some(constraint.primary_block_field().to_string())
    }).ok_or_else(|| {
        syn::Error::new_spanned(struct_name,
            format!("constraint block field '{}' not found", constraint.primary_block_field()))
    })?;
    let (a_type, _b_type) = extract_block_type_args(&block_field.ty)?;
    let parent_name = constraint.parent_name.clone()
        .unwrap_or_else(|| a_type.to_lowercase());

    // Collect variable setup statements
    let mut var_setup: Vec<TokenStream2> = Vec::new();

    // Ref fields
    for (field_name, _) in ref_paths {
        if let Some(field) = fields.iter().find(|f| f.ident.as_ref().map(|i| i.to_string()) == Some(field_name.clone()))
            && let Some((_, inner_ident)) = extract_wrapper_inner(&field.ty, "Ref") {
                let var_ident = syn::Ident::new(field_name, proc_macro2::Span::call_site());
                let type_ident = syn::Ident::new(&inner_ident.to_string(), inner_ident.span());
                let name_str = field_name.as_str();
                var_setup.push(quote! { let #var_ident = #type_ident::sym(#name_str); });
            }
    }
    // Parent
    let parent_ident = syn::Ident::new(&parent_name, proc_macro2::Span::call_site());
    let a_type_ident = syn::Ident::new(&a_type, proc_macro2::Span::call_site());
    let parent_name_str = parent_name.as_str();
    var_setup.push(quote! { let #parent_ident = #a_type_ident::sym(#parent_name_str); });
    // Root
    var_setup.push(quote! { let path = Path::sym("path"); });

    // The constraint body: all stmts except the last, then wrap the last (array) in .to_vec()
    let body_stmts = &constraint.body_stmts;
    let (init_stmts, final_expr) = if body_stmts.len() > 1 {
        (&body_stmts[..body_stmts.len()-1], &body_stmts[body_stmts.len()-1])
    } else {
        (&body_stmts[..0], &body_stmts[0])
    };

    Ok(quote! {
        impl #struct_name {
            /// Auto-generated: returns symbolic constraint expressions for debug/inspection.
            pub fn constraints() -> std::vec::Vec<arael::sym::E> {
                use arael::model::ModelSym;
                use arael::sym::{atan2, atan, sin, cos};
                arael::sym! {
                    #(#var_setup)*
                    #(#init_stmts)*
                    #final_expr .to_vec()
                }
            }
        }
    })
}

/// Build symbolic substitution pairs for euler_angles precomputation.
/// Given a variable base (e.g. "pose") and field name (e.g. "ea"),
/// returns pairs (from_expr, to_expr) that replace rotation matrix entries
/// and their derivatives with precomputed matrix fields. Any sin/cos of the
/// angles left outside those patterns stays inline (evaluated via `work()`).
/// A `MixedEulerAngleParam<_, H>` field against the root's wide scalar
/// (`wide = ...`): a mismatch would read the field's rotation into a scope
/// of another type, so it is reported here rather than as a type error in
/// the generated code. Compared by the last path segment.
fn check_wide_field(prefix: &str, field: &str, field_wide: &str, root_wide: &str) -> syn::Result<()> {
    let last = |p: &str| p.rsplit("::").next().unwrap_or(p).to_string();
    if last(field_wide) != last(root_wide) {
        return Err(syn::Error::new(proc_macro2::Span::call_site(), format!(
            "`{}.{}` is a MixedEulerAngleParam<_, {}> but this root's wide scalar is `{}`: \
             add `wide = {}` to the root's #[arael(root, ...)] or change the field",
            prefix, field, field_wide, root_wide, field_wide)));
    }
    Ok(())
}

/// The fields a body reads that an f32 model keeps in its wide scalar, by
/// the path their symbols start with (`point.pos` of `point.pos.work().x`).
#[derive(Clone, Debug, Default)]
pub(crate) struct WideFields(HashSet<String>);

impl WideFields {
    /// Whether `sym` reads one of them: whether a path it starts with is
    /// one's.
    pub(crate) fn reads(&self, sym: &str) -> bool {
        let mut path = Some(sym).filter(|_| !self.0.is_empty());
        while let Some(p) = path {
            if self.0.contains(p) {
                return true;
            }
            path = p.rfind(['.', '[']).map(|end| &p[..end]);
        }
        false
    }

    /// `e`, a row of a body or the loss, computed in the wide scalar where
    /// it reads one of them and rounded once, as in a `with_wide`. A
    /// `branch` and a `match` are left standing: each of their arms is an
    /// expression of its own, and so is what picks the arm, wherever they
    /// stand.
    pub(crate) fn promote(&self, e: &E) -> E {
        self.promote_as(e, e)
    }

    /// Keep a whole-row switch until its arms have their own precision.
    /// Two offsets can disappear on differentiation, leaving identical
    /// expressions whose nested comparisons still need different scalars.
    fn derivative(&self, row: &E, by: &str) -> E {
        use arael_sym::Expr::{Branch, Select};
        if self.0.is_empty() {
            return row.diff(by);
        }
        match row.as_ref() {
            Branch(q, a, b) if self.is_wide(row) =>
                arael_sym::branch(q.clone(), self.derivative(a, by), self.derivative(b, by)),
            Select { index, arms, default } if self.is_wide(row) => arael_sym::select(
                index.clone(),
                arms.iter().map(|a| self.derivative(a, by)).collect(),
                default.as_ref().map(|d| self.derivative(d, by)),
            ),
            _ => row.diff(by),
        }
    }

    /// `e`, a derivative of `row`, in the scalar [`promote`](Self::promote)
    /// computes the row in, whatever the derivative reads itself. The
    /// derivative of an arm goes with that arm, and is picked as it is.
    fn promote_as(&self, e: &E, row: &E) -> E {
        use arael_sym::Expr::{Branch, Select};
        let same = |a: &E, b: &E| a == b || a.simplify() == b.simplify();
        match (e.as_ref(), row.as_ref()) {
            _ if self.0.is_empty() => e.clone(),
            // Split the derivatives by arm only where the row itself
            // splits. Differentiating offset + branch(q, a, b) can leave
            // just a branch. Its comparison still belongs to the wide sum.
            (Branch(q, a, b), Branch(of, row_a, row_b)) if same(of, q) => {
                let a = self.promote_as(a, row_a);
                let b = self.promote_as(b, row_b);
                if a == b { a } else { arael_sym::branch(self.promote(q), a, b) }
            }
            (Select { index, arms, default }, Select { index: of, arms: row_arms, default: row_default })
                if row_arms.len() == arms.len() && same(of, index) =>
            {
                let arms: Vec<_> = arms.iter().zip(row_arms).map(|(a, of)| self.promote_as(a, of)).collect();
                let default = default.as_ref().map(|d| self.promote_as(d, row_default.as_ref().unwrap_or(row)));
                if let Some(d) = &default && arms.iter().all(|a| a == d) {
                    d.clone()
                } else {
                    arael_sym::select(self.promote(index), arms, default)
                }
            }
            _ if !self.is_wide(row) && !e.symbols().iter().any(|s| self.reads(s)) => e.clone(),
            _ => {
                let e = e.map_nodes(&mut |n| match n.as_ref() {
                    Branch(q, a, b) => Some(arael_sym::branch(self.promote(q), a.clone(), b.clone())),
                    Select { index, arms, default } =>
                        Some(arael_sym::select(self.promote(index), arms.clone(), default.clone())),
                    _ => None,
                });
                let scoped = self.nothing_to_compute(&e) || arael_sym::with_wide_arg(&e).is_some();
                if scoped { e } else { arael_sym::with_wide(e) }
            }
        }
    }

    /// Whether `row`, or an arm of it, reads one of them.
    fn is_wide(&self, row: &E) -> bool {
        match row.as_ref() {
            arael_sym::Expr::Branch(_, a, b) => self.is_wide(a) || self.is_wide(b),
            arael_sym::Expr::Select { arms, default, .. } => arms.iter().chain(default).any(|a| self.is_wide(a)),
            _ => row.symbols().iter().any(|s| self.reads(s)),
        }
    }

    /// Whether `e` is a value of the root's scalar as it stands: a constant,
    /// or a symbol or its negative.
    fn nothing_to_compute(&self, e: &E) -> bool {
        match e.as_ref() {
            arael_sym::Expr::Const(_) | arael_sym::Expr::NamedConst { .. } => true,
            arael_sym::Expr::Sym(s) => !self.reads(s),
            arael_sym::Expr::Neg(a) => self.nothing_to_compute(a),
            _ => false,
        }
    }

    /// `e` with every read of one of them marked as a value of the wide
    /// scalar ([`wide`](arael_sym::wide)).
    pub(crate) fn mark(&self, e: &E) -> E {
        if self.0.is_empty() {
            return e.clone();
        }
        e.map_nodes(&mut |n| match n.as_ref() {
            arael_sym::Expr::Sym(s) if self.reads(s) => Some(arael_sym::wide(n.clone())),
            _ => None,
        })
    }
}

/// The substitutions a constraint's expressions go through after
/// differentiation: `subs` everywhere; `fields`, which of them are computed
/// in the wide scalar; `wide` only inside `with_wide` scopes, where a cached
/// rotation entry reads its wide copy.
#[derive(Default)]
struct Substitutions {
    subs: Vec<(arael_sym::E, arael_sym::E)>,
    wide: Vec<(arael_sym::E, arael_sym::E)>,
    fields: WideFields,
}

impl Substitutions {
    fn extend(&mut self, other: Substitutions) {
        self.subs.extend(other.subs);
        self.wide.extend(other.wide);
    }
}

fn build_euler_substitutions(var_base: &str, field_name: &str) -> Substitutions {
    let mut subs = Substitutions::default();

    let ea_sym = arael_sym::vect3sym::new(&format!("{}.{}.work()", var_base, field_name));
    let rot = ea_sym.rotation_matrix();
    push_rotation_matrix_subs(&mut subs, &rot, var_base, field_name, false);
    let dvar_prefix = format!("{}.{}.work()", var_base, field_name);
    push_rotation_deriv_subs(&mut subs.subs, &rot, &dvar_prefix, var_base, field_name);

    subs
}

/// Build symbolic substitutions for universal_euler_angles precomputation.
/// Substitutes composed rotation (R_ref * rotation(ea_delta)) entries and
/// their derivatives with precomputed matrix fields. The delta is
/// solver-internal, so no sin/cos of it can appear outside those patterns.
/// `wide` is the `MixedEulerAngleParam`, whose f64 rotation a `with_wide`
/// scope reads.
fn build_universal_euler_substitutions(var_base: &str, field_name: &str, wide: bool) -> Substitutions {
    let mut subs = Substitutions::default();

    // Build composed rotation: R_ref * rotation(ea_delta)
    let r_ref_sym = matrix3sym::new(&format!("{}.{}.ref_rotation", var_base, field_name));
    let dea_sym = vect3sym::new(&format!("{}.{}.delta", var_base, field_name));
    let composed = r_ref_sym * dea_sym.rotation_matrix();

    push_rotation_matrix_subs(&mut subs, &composed, var_base, field_name, wide);
    let dvar_prefix = format!("{}.{}.delta", var_base, field_name);
    push_rotation_deriv_subs(&mut subs.subs, &composed, &dvar_prefix, var_base, field_name);

    subs
}

/// Wrap each entry of a symbolic rotation matrix in `cached()`. The composed
/// R_ref * retraction(delta) entries otherwise get mixed into the surrounding
/// residual math and reshaped by simplification, so the substitution can no
/// longer match them against the precompute entries. `cached()` is an identity
/// barrier: the entry stays a stable, matchable subtree, and the substitution
/// (which also wraps its `from` in `cached()`) hits it reliably. See
/// [`build_universal_rotvec_substitutions`].
fn cache_rotation_entries(m: &matrix3sym) -> matrix3sym {
    let c = |e: &arael_sym::E| arael_sym::cached(e.clone());
    matrix3sym::from_elements(
        c(&m.rows[0].x), c(&m.rows[0].y), c(&m.rows[0].z),
        c(&m.rows[1].x), c(&m.rows[1].y), c(&m.rows[1].z),
        c(&m.rows[2].x), c(&m.rows[2].y), c(&m.rows[2].z),
    )
}

/// Push `cached(entry) -> <field>.rotation_matrix[row].col` substitutions for
/// every entry of a composed rotation matrix, and with `wide` (a param that
/// keeps its rotation in the wide scalar beside the rounded one) the
/// entry's wide read inside `with_wide` scopes,
/// `wide(<field>.rotation_matrix_wide[row].col)`. Shared by the three
/// rotation-param substitution builders; the `from` is wrapped in
/// `cached()` to match the cached entries the binding /
/// `.rotation_matrix()` emits (see [`cache_rotation_entries`]).
fn push_rotation_matrix_subs(
    subs: &mut Substitutions,
    composed: &matrix3sym,
    var_base: &str,
    field_name: &str,
    wide: bool,
) {
    use arael_sym::{symbol, cached};
    for (row, r) in composed.rows.iter().enumerate() {
        for (col_name, col_expr) in [("x", &r.x), ("y", &r.y), ("z", &r.z)] {
            let to_sym = symbol(&format!("{}.{}.rotation_matrix[{}].{}", var_base, field_name, row, col_name));
            subs.subs.push((cached(col_expr.clone()), to_sym.clone()));
            if wide {
                let to_wide = arael_sym::wide(symbol(&format!("{}.{}.rotation_matrix_wide[{}].{}", var_base, field_name, row, col_name)));
                subs.wide.push((to_sym, to_wide));
            }
        }
    }
}

/// Push `cached(d(entry)/d(param.k)) -> <field>.rotation_matrix_deriv[k][row].col`
/// substitutions for a rotation matrix's Jacobian. cached() is a STICKY barrier
/// under differentiation (d(cached(g))/dx = cached(dg/dx)), so the constraint
/// Jacobian carries these cached derivative units; they resolve to the per-pose
/// precomputed `rotation_matrix_deriv` field -- computed once per pose in
/// `__precompute` instead of re-derived at every observation. Shared by all
/// three rotation-param builders; `dvar_prefix` is the base of the parameter to
/// differentiate by (`<field>.delta` for the delta-based params, `<field>.work()`
/// for the direct euler param), each with `.x/.y/.z` appended.
fn push_rotation_deriv_subs(
    subs: &mut Vec<(arael_sym::E, arael_sym::E)>,
    composed: &matrix3sym,
    dvar_prefix: &str,
    var_base: &str,
    field_name: &str,
) {
    use arael_sym::{symbol, cached};
    for (k, dcomp) in ["x", "y", "z"].iter().enumerate() {
        let dvar = format!("{}.{}", dvar_prefix, dcomp);
        for (row, r) in composed.rows.iter().enumerate() {
            for (col_name, col_expr) in [("x", &r.x), ("y", &r.y), ("z", &r.z)] {
                let deriv = col_expr.diff(dvar.as_str());
                let to_sym = symbol(&format!("{}.{}.rotation_matrix_deriv[{}][{}].{}",
                    var_base, field_name, k, row, col_name));
                subs.push((cached(deriv), to_sym));
            }
        }
    }
}

/// Substitutions for a QuaternionParam (rotation-vector delta) field: replace
/// the composed rotation R_ref * retraction(delta) entries with reads of the
/// precomputed `<field>.rotation_matrix`. The retraction is rational (no
/// transcendentals), so there is no sincos analog to precompute. Each `from`
/// is wrapped in `cached()` to match the cached entries the binding emits (see
/// [`cache_rotation_entries`]).
fn build_universal_rotvec_substitutions(var_base: &str, field_name: &str) -> Substitutions {
    let mut subs = Substitutions::default();
    let r_ref_sym = matrix3sym::new(&format!("{}.{}.ref_rotation", var_base, field_name));
    let dea_sym = vect3sym::new(&format!("{}.{}.delta", var_base, field_name));
    let composed = r_ref_sym * matrix3sym::from_rotation_vector_small(&dea_sym);
    push_rotation_matrix_subs(&mut subs, &composed, var_base, field_name, false);
    let dvar_prefix = format!("{}.{}.delta", var_base, field_name);
    push_rotation_deriv_subs(&mut subs.subs, &composed, &dvar_prefix, var_base, field_name);
    subs
}

/// The one `branch` condition every expression sits under, when replacing
/// each `branch` by its other side leaves every expression exactly zero, and
/// the expressions with each `branch` replaced by its on side. The condition
/// decides in the scalar the branches do
/// ([`map_branches`](arael_sym::E::map_branches)). `None` when there is no
/// branch, more than one distinct outermost condition, or anything survives
/// on the other side, and when the branches are in arms of a match that may
/// not be taken: their condition must not be computed then. A branch inside
/// another's arm is that arm's business and does not count.
fn off_branch_guard(exprs: &[arael_sym::E]) -> Option<(arael_sym::E, Vec<arael_sym::E>)> {
    let mut conds: Vec<arael_sym::E> = Vec::new();
    let off: Vec<arael_sym::E> = exprs.iter().map(|e| e.map_branches(&mut |q, _, b| {
        if !conds.contains(q) {
            conds.push(q.clone());
        }
        b.clone()
    })).collect();
    // The other sides are rebuilt raw and simplified once: the answer is
    // only whether that comes out zero.
    if conds.len() != 1 || !off.iter().all(|e| e.simplify().is_zero()) {
        return None;
    }
    let mark = arael_sym::symbol("__cond");
    if !exprs.iter().any(|e| always_reads(&e.map_branches(&mut |_, _, _| mark.clone()), "__cond")) {
        return None;
    }
    Some((conds.pop()?, exprs.iter().map(|e| e.map_branches(&mut |_, a, _| a.clone())).collect()))
}

/// Whether computing `e`, an expression without a branch, reads the symbol
/// `name` whichever arm its matches take.
fn always_reads(e: &arael_sym::E, name: &str) -> bool {
    let mut reads = false;
    e.for_each_node_while(&mut |n| {
        match n.as_ref() {
            arael_sym::Expr::Sym(s) => reads |= s == name,
            arael_sym::Expr::Select { index, arms, default } => {
                reads |= always_reads(index, name)
                    || arms.iter().chain(default).all(|a| always_reads(a, name));
                return false;
            }
            _ => {}
        }
        !reads
    });
    reads
}

/// Whether a root's scalar is its wide scalar (an f64 root with the f64
/// wide scalar): a `with_wide` scope then computes what the code around it
/// computes. Compared by the last path segment, as [`check_wide_field`]
/// compares.
fn wide_is_scalar(precision: &str, wide: &str) -> bool {
    wide.rsplit("::").next().unwrap_or(wide).trim() == precision
}

/// Whether [`apply_substitutions`] has a row of `rows` computed in the
/// wide scalar, its derivatives with it.
fn rows_are_wide(rows: &[arael_sym::E], subs: &Substitutions, drop_wide: bool) -> bool {
    !drop_wide && rows.iter().any(|r| subs.fields.is_wide(&arael_sym::cse::replace_many(r, &subs.subs)))
}

/// Apply substitutions to a list of expressions, in place: groups of
/// `group`, each a row, or the loss, and its derivatives. `drop_wide`
/// ([`wide_is_scalar`]) removes the `with_wide` scopes instead of pointing
/// them at the wide rotation copies.
fn apply_substitutions(exprs: &mut [arael_sym::E], group: usize, subs: &Substitutions, drop_wide: bool) {
    // Every target is a cached()/symbol node matched by exact structural
    // equality; replace_many resolves them all in one memoized pass, applying
    // subs in list order (first mapping wins on a duplicate target).
    for e in exprs.iter_mut() {
        *e = arael_sym::cse::replace_many(e, &subs.subs);
    }
    // Where the scalar is the wide scalar the scopes go: their contents
    // then share subexpressions with the rest of the body, and read the
    // same rotation entries as it, which hold the same values as the wide
    // copies.
    if drop_wide {
        for e in exprs.iter_mut() {
            *e = arael_sym::strip_with_wide(e);
        }
        return;
    }
    // A row that reads a field of the wide scalar is computed in it with
    // its derivatives, each in a scope of its own.
    for rows in exprs.chunks_mut(group) {
        let row = rows[0].clone();
        for e in rows {
            *e = subs.fields.promote_as(e, &row);
        }
    }
    // Inside a `with_wide` scope a cached rotation reads its f64 copy: the
    // rotation params keep `rotation_matrix_wide` next to `rotation_matrix`
    // (src/model.rs), and the scope would otherwise widen the rounded T
    // entries, whose error is most of what the scope exists to remove.
    // Applied after differentiation, so a derivative reads the T entries
    // unless it is computed in the wide scalar itself.
    for e in exprs.iter_mut() {
        *e = arael_sym::cse::substitute_in_with_wide(e, &subs.wide);
    }
    for e in exprs.iter_mut() {
        *e = subs.fields.mark(e);
    }
}

/// `#[arael(root, fast_atan)]`: route every atan/atan2 in the generated
/// code through `arael_sym::fast_atan` / `fast_atan2` (max error < 1e-6
/// radians). Applied after differentiation, so derivatives stay the
/// exact rational forms; only the emitted call targets change.
fn replace_atan_fast(exprs: &mut Vec<arael_sym::E>) {
    for e in exprs.iter_mut() {
        *e = e
            .replace_function("atan", &|args| arael_sym::fast_atan(args[0].clone()))
            .replace_function("atan2", &|args| arael_sym::fast_atan2(args[0].clone(), args[1].clone()));
    }
}

/// Recursively register sym bindings for a variable and all its nested struct fields.
/// `key_prefix` is used for binding lookup (e.g. "pose.info.gps")
/// `sym_prefix` is used for generated code (e.g. "pose.info.gps.as_ref().unwrap()")
/// One optimizable run of a type's flat layout, in serialize (field
/// declaration) order: a direct Param field, or -- through a
/// `#[arael(component)]` struct field -- a nested one. `path` is dotted
/// relative to the type ("w", "dir.d").
#[derive(Clone)]
struct ParamSlot {
    path: String,
    sft: SymFieldType,
    /// EulerAngleParam / QuaternionParam: symbol is `.delta`, not `.work()`.
    universal_delta: bool,
}

fn param_slot_size(sft: &SymFieldType) -> usize {
    match sft {
        SymFieldType::Scalar => 1,
        SymFieldType::Vec2 => 2,
        SymFieldType::Vec3 => 3,
        SymFieldType::VecN(n) => *n,
        _ => 0,
    }
}

fn collect_param_slots(type_name: &str, prefix: &str, out: &mut Vec<ParamSlot>) {
    let Some(layout) = registry_lookup(type_name) else { return };
    for (fname, sft) in &layout.fields {
        let path = if prefix.is_empty() { fname.clone() } else { format!("{}.{}", prefix, fname) };
        if layout.param_fields.contains(fname) {
            if param_slot_size(sft) > 0 {
                out.push(ParamSlot {
                    path,
                    sft: sft.clone(),
                    universal_delta: layout.universal_euler_angle_fields.contains(fname)
                        || layout.mixed_euler_angle_fields.iter().any(|(f, _)| f == fname)
                        || layout.universal_rotvec_fields.contains(fname),
                });
            }
        } else if let SymFieldType::Struct(inner) = sft
            && registry_lookup(inner).map(|l| l.component).unwrap_or(false)
        {
            collect_param_slots(inner, &path, out);
        }
    }
}

fn param_slots(type_name: &str) -> Vec<ParamSlot> {
    let mut v = Vec::new();
    collect_param_slots(type_name, "", &mut v);
    v
}

fn param_total(type_name: &str) -> usize {
    param_slots(type_name).iter().map(|s| param_slot_size(&s.sft)).sum()
}

/// A bare `coo` in a block list's secondary slot, resolved: which
/// co-entity the body couples the entity to. Returns `None` when the
/// constraint has no such entry; otherwise (reads root params, reads
/// parent params, the containing parent's type when there is one). Both
/// or neither is an error, which each caller words for itself.
fn coo_secondary_join(
    constraint: &ConstraintAttr,
    struct_name: &str,
    root_type_name: &str,
) -> Option<(bool, bool, Option<String>)> {
    if !constraint.block_fields.iter().skip(1).any(|bf| bf == "coo") {
        return None;
    }
    let parent = find_containing_parent(root_type_name, struct_name)
        .filter(|p| p != root_type_name);
    let root_vars = vec!["root".to_string(), root_type_name.to_lowercase()];
    let reads_root = body_reads_params(&constraint.body_stmts, &root_vars, root_type_name);
    let reads_parent = parent.as_ref().is_some_and(|ptype| {
        let var = constraint.parent_name.clone().unwrap_or_else(|| ptype.to_lowercase());
        body_reads_params(&constraint.body_stmts, &[var], ptype)
    });
    Some((reads_root, reads_parent, parent))
}

/// Does the body read a PARAMETER of `type_name` through one of the
/// bindings in `vars`? Bodies name a parameter as `<binding>.<field>`,
/// so that pair is what this looks for, with `<field>` the head of one of
/// the type's parameter slots. A data field of the same entity does not
/// count: reading one couples nothing. This is what decides the
/// co-entity of `constraint([<self_block>, coo], ...)`.
fn body_reads_params(body: &[Stmt], vars: &[String], type_name: &str) -> bool {
    let heads: std::collections::HashSet<String> = param_slots(type_name).iter()
        .filter_map(|s| s.path.split('.').next().map(|h| h.to_string()))
        .collect();
    if heads.is_empty() || vars.is_empty() { return false; }
    fn walk(
        ts: TokenStream2,
        vars: &[String],
        heads: &std::collections::HashSet<String>,
    ) -> bool {
        let tt: Vec<proc_macro2::TokenTree> = ts.into_iter().collect();
        for w in tt.windows(3) {
            if let proc_macro2::TokenTree::Ident(a) = &w[0]
                && let proc_macro2::TokenTree::Punct(p) = &w[1]
                && let proc_macro2::TokenTree::Ident(b) = &w[2]
                && p.as_char() == '.'
                && vars.iter().any(|v| a == v.as_str())
                && heads.contains(&b.to_string())
            {
                return true;
            }
        }
        tt.into_iter().any(|t| match t {
            proc_macro2::TokenTree::Group(g) => walk(g.stream(), vars, heads),
            _ => false,
        })
    }
    walk(quote! { #(#body)* }, vars, &heads)
}

/// A `Ref<T>` whose registered target holds no params (directly or in
/// components) is a DATA ref: a pure read, excluded from entity/block
/// accounting. Unregistered targets are not data refs -- they keep
/// their existing errors.
fn is_data_ref_target(type_name: &str) -> bool {
    registry_lookup(type_name).is_some() && param_total(type_name) == 0
}

/// `base.dir.d` field-access tokens for a dotted slot path.
fn slot_access(base: TokenStream2, path: &str) -> TokenStream2 {
    let mut t = base;
    for seg in path.split('.') {
        let id = syn::Ident::new(seg, proc_macro2::Span::call_site());
        t = quote! { #t.#id };
    }
    t
}

fn register_bindings_recursive(
    ctx: &mut ConstraintCtx,
    key_prefix: &str,
    sym_prefix: &str,
    type_name: &str,
) -> syn::Result<()> {
    let mut stack = Vec::new();
    register_bindings_guarded(ctx, key_prefix, sym_prefix, type_name, &mut stack)
}

/// The recursive body of [`register_bindings_recursive`], with a
/// type-name path stack. Binding registration follows Ref fields on
/// purpose (a body reads `tie.a.v` through the ref), so a containment +
/// ref cycle (A holds B, B refs A) would recurse forever without the
/// guard -- it used to overflow rustc's stack (SIGSEGV, no diagnostic).
/// A type already on the CURRENT path stops: bindings deeper than one
/// cycle turn are unreachable in any finite body, while the same type
/// on parallel branches (a diamond) still registers on each.
fn register_bindings_guarded(
    ctx: &mut ConstraintCtx,
    key_prefix: &str,
    sym_prefix: &str,
    type_name: &str,
    stack: &mut Vec<String>,
) -> syn::Result<()> {
    if stack.iter().any(|s| s == type_name) {
        return Ok(());
    }
    stack.push(type_name.to_string());
    let result = register_bindings_body(ctx, key_prefix, sym_prefix, type_name, stack);
    stack.pop();
    result
}

fn register_bindings_body(
    ctx: &mut ConstraintCtx,
    key_prefix: &str,
    sym_prefix: &str,
    type_name: &str,
    stack: &mut Vec<String>,
) -> syn::Result<()> {
    if let Some(layout) = registry_lookup(type_name) {
        for (field_name, sft) in &layout.fields {
            if matches!(sft, SymFieldType::Skip) { continue; }
            let is_param = layout.param_fields.contains(field_name);
            let sym_base = if is_param {
                format!("{}.{}.{}", sym_prefix, field_name,
                    work_call(field_name, &layout.universal_rotvec_fields))
            } else {
                format!("{}.{}", sym_prefix, field_name)
            };
            let binding_key = format!("{}.{}", key_prefix, field_name);
            let is_wide = ctx.is_wide(&layout, field_name);
            match sft {
                SymFieldType::Struct(inner_type) => {
                    let nested_key = format!("{}.{}", key_prefix, field_name);
                    let nested_sym = format!("{}.{}", sym_prefix, field_name);
                    ctx.with_param_wide(is_wide, |ctx| register_bindings_guarded(ctx, &nested_key, &nested_sym, inner_type, stack))?;
                }
                SymFieldType::OptionalStruct(inner_type) => {
                    // CONTRACT (documented in MODEL.md, "Guards and
                    // optional data"): a body reading through an Option
                    // sub-struct must be guarded so it never evaluates
                    // when the field is None -- the read is this expect.
                    // A guard suppresses the body on every path (cost,
                    // grad/Hessian, jacobian), so the read is safe under
                    // it; an unguarded read panics on the first None at
                    // solve time, naming the field as the body spells it.
                    let nested_key = format!("{}.{}", key_prefix, field_name);
                    let nested_sym = format!(
                        "{}.{}.as_ref().expect(\"optional `{}` is None -- guard the \
                         constraint reading it (see MODEL.md, Guards and optional data)\")",
                        sym_prefix, field_name, nested_key);
                    ctx.with_param_wide(is_wide, |ctx| register_bindings_guarded(ctx, &nested_key, &nested_sym, inner_type, stack))?;
                }
                _ => {
                    if is_wide {
                        let path = format!("{}.{}", sym_prefix, field_name);
                        ctx.wide_fields.0.insert(path);
                    }
                    // The mixed Euler param binds like the universal one:
                    // the same composition, read from the same T caches.
                    let is_universal_ea = is_param
                        && (layout.universal_euler_angle_fields.contains(field_name)
                            || layout.mixed_euler_angle_fields.iter().any(|(f, _)| f == field_name));
                    let is_universal_rotvec = is_param
                        && layout.universal_rotvec_fields.contains(field_name);
                    if is_universal_ea || is_universal_rotvec {
                        // Build composed rotation R_ref * R(delta) symbolically.
                        // EulerAngleParam maps the delta through the euler
                        // rotation; QuaternionParam through the so(3) exp map.
                        let r_ref_sym = matrix3sym::new(
                            &format!("{}.{}.ref_rotation", sym_prefix, field_name));
                        let dea_sym = vect3sym::new(
                            &format!("{}.{}.delta", sym_prefix, field_name));
                        let delta_rot = if is_universal_rotvec {
                            // Sqrt-free rotation matrix of the retraction normalize(1, delta/2).
                            matrix3sym::from_rotation_vector_small(&dea_sym)
                        } else {
                            dea_sym.rotation_matrix()
                        };
                        let composed_rot = r_ref_sym * delta_rot;
                        // The composed entries get reshaped by simplification and
                        // mixed into the residual; wrap each in cached() (a
                        // barrier) so the precompute substitution matches them
                        // reliably -- both the euler-angle and rotvec deltas (see
                        // cache_rotation_entries).
                        let composed_rot = cache_rotation_entries(&composed_rot);
                        let composed_ea = composed_rot.get_euler_angles();
                        ctx.bindings.insert(binding_key,
                            SymVal::UniversalEulerAngles {
                                ea: composed_ea,
                                rot: composed_rot,
                            });
                    } else {
                        if !is_param
                            && let Some((_, ty)) = layout.spelled_types.iter()
                                .find(|(n, _)| n == field_name)
                            && is_integer_or_bool(ty)
                        {
                            ctx.int_fields.entry(sym_base.clone())
                                .or_insert_with(|| (binding_key.clone(), ty.clone()));
                        }
                        ctx.bindings.insert(binding_key,
                            ConstraintCtx::make_sym_val(&sym_base, sft));
                    }
                    // For Param fields, also register .value as a constant
                    if is_param {
                        let value_key = format!("{}.{}_value", key_prefix, field_name);
                        let value_base = format!("{}.{}.value", sym_prefix, field_name);
                        ctx.bindings.insert(value_key, ConstraintCtx::make_sym_val(&value_base, sft));
                    }
                }
            }
        }

        // Second pass: `#[arael(symbolic = <expr>)]` fields. Each expression
        // is evaluated over the struct's OWN fields (bare names; params read
        // as param symbols, data as constants, `<param>_value` as constants),
        // and the result REPLACES the field's plain-constant binding -- body
        // reads of the field then carry the expression's derivatives.
        // Declaration order: a later symbolic field sees the earlier ones.
        if !layout.symbolic_fields.is_empty() {
            let mut scratch = ConstraintCtx::new();
            for (field_name, sft) in &layout.fields {
                if matches!(sft,
                    SymFieldType::Skip
                    | SymFieldType::Struct(_)
                    | SymFieldType::OptionalStruct(_)) { continue; }
                let is_param = layout.param_fields.contains(field_name);
                let sym_base = if is_param {
                    format!("{}.{}.{}", sym_prefix, field_name,
                        work_call(field_name, &layout.universal_rotvec_fields))
                } else {
                    format!("{}.{}", sym_prefix, field_name)
                };
                scratch.bindings.insert(field_name.clone(),
                    ConstraintCtx::make_sym_val(&sym_base, sft));
                if is_param {
                    scratch.bindings.insert(format!("{}_value", field_name),
                        ConstraintCtx::make_sym_val(
                            &format!("{}.{}.value", sym_prefix, field_name), sft));
                }
            }
            for (fname, expr_str) in &layout.symbolic_fields {
                let parsed: Expr = syn::parse_str(expr_str).map_err(|e| {
                    syn::Error::new(proc_macro2::Span::call_site(),
                        format!("symbolic = expression on `{}.{}` does not parse: {}",
                            type_name, fname, e))
                })?;
                let val = eval_expr(&parsed, &mut scratch).map_err(|e| {
                    syn::Error::new(e.span(),
                        format!("symbolic = expression on `{}.{}`: {}",
                            type_name, fname, e))
                })?;
                // Wrap each component in cached() -- a sticky substitution
                // barrier -- so bodies and sibling expressions carry
                // matchable units. After differentiation the value units
                // resolve to reads of the precomputed field, and (for
                // declared `deriv =` caches) the derivative units to reads
                // of the cache array -- the rotation-matrix pattern.
                // Component derivative variables for a `by` param field --
                // its scalar/vec components as their work symbols.
                let dvars_for = |by: &str| -> syn::Result<std::vec::Vec<String>> {
                    let by_sft = layout.fields.iter()
                        .find(|(n, _)| n == by).map(|(_, t)| t);
                    let work = work_call(by, &layout.universal_rotvec_fields);
                    let comps_of = |names: &[&str]| -> std::vec::Vec<String> {
                        names.iter().map(|c|
                            format!("{}.{}.{}.{}", sym_prefix, by, work, c)).collect()
                    };
                    match by_sft {
                        Some(SymFieldType::Scalar) =>
                            Ok(vec![format!("{}.{}.{}", sym_prefix, by, work)]),
                        Some(SymFieldType::Vec2) => Ok(comps_of(&["x", "y"])),
                        Some(SymFieldType::Vec3) => Ok(comps_of(&["x", "y", "z"])),
                        _ => Err(syn::Error::new(proc_macro2::Span::call_site(),
                            format!("`{}.{}`: `by = {}` must name a scalar, vec2 or \
                                     vec3 param field", type_name, fname, by))),
                    }
                };
                let val = if let Some(comps) = symval_components(&val) {
                    let mut wrapped = std::vec::Vec::new();
                    if let Some((_, by, atoms)) =
                        layout.atom_cached_fields.iter().find(|(n, _, _)| n == fname)
                    {
                        // The field is computed, not stored: replace its atoms
                        // (sub-expressions like sin(angle)) with reads of the
                        // scalar caches. Applied to each value component AND its
                        // derivative, so both read the caches -- no field storage,
                        // no re-derived trig. `substitute` carries the signs.
                        let mut atom_map: std::vec::Vec<(arael_sym::E, arael_sym::E)> =
                            std::vec::Vec::new();
                        for (atom_src, cache_field) in atoms {
                            let parsed: Expr = syn::parse_str(atom_src).map_err(|e| {
                                syn::Error::new(proc_macro2::Span::call_site(),
                                    format!("atom `{}` on `{}.{}` does not parse: {}",
                                        atom_src, type_name, fname, e))
                            })?;
                            let atom_e = match eval_expr(&parsed, &mut scratch)? {
                                SymVal::Scalar(e) => e,
                                other => return Err(syn::Error::new(
                                    proc_macro2::Span::call_site(),
                                    format!("atom `{}` on `{}.{}` must be a scalar, got {}",
                                        atom_src, type_name, fname, other.type_name()))),
                            };
                            let cache = format!("{}.{}", sym_prefix, cache_field);
                            ctx.atom_caches.push((cache.clone(), atom_e.clone()));
                            atom_map.push((atom_e, arael_sym::symbol(&cache)));
                        }
                        let dvars = dvars_for(by)?;
                        for (_, e) in &comps {
                            let ce = arael_sym::cached(e.clone());
                            ctx.subs.push((ce.clone(), e.substitute(&atom_map)));
                            for dvar in &dvars {
                                let de = e.diff(dvar.as_str());
                                ctx.subs.push((arael_sym::cached(de.clone()),
                                    de.substitute(&atom_map)));
                            }
                            wrapped.push(ce);
                        }
                    } else {
                        // The field's value components and its declared
                        // derivative caches read as their stored fields;
                        // each is recorded with its defining expression,
                        // which the device computes in its kernel when the
                        // expression reads parameters alone.
                        for (suffix, e) in &comps {
                            let ce = arael_sym::cached(e.clone());
                            let cache = format!("{}.{}{}", sym_prefix, fname, suffix);
                            ctx.atom_caches.push((cache.clone(), e.clone()));
                            ctx.subs.push((ce.clone(), arael_sym::symbol(&cache)));
                            wrapped.push(ce);
                        }
                        for (dfield, of, by) in &layout.deriv_fields {
                            if of != fname { continue; }
                            if ctx.is_wide(&layout, dfield) {
                                ctx.wide_fields.0.insert(format!("{}.{}", sym_prefix, dfield));
                            }
                            let dvars = dvars_for(by)?;
                            for (k, dvar) in dvars.iter().enumerate() {
                                for (suffix, e) in &comps {
                                    let de = e.diff(dvar.as_str());
                                    let cache = format!("{}.{}[{}]{}", sym_prefix, dfield, k, suffix);
                                    ctx.atom_caches.push((cache.clone(), de.clone()));
                                    ctx.subs.push((arael_sym::cached(de), arael_sym::symbol(&cache)));
                                }
                            }
                        }
                    }
                    symval_from_components(&val, wrapped)
                } else {
                    val
                };
                scratch.bindings.insert(fname.clone(), val.clone());
                ctx.bindings.insert(format!("{}.{}", key_prefix, fname), val);
            }
        }
    }
    Ok(())
}

/// Walk a dotted field path through the registered layouts. Paths through
/// `#[arael(skip)]` fields or types without a registered layout are opaque
/// and allowed (they emit verbatim field access); a segment that names no
/// field on a registered type is a typo -- error with the closest match.
fn validate_entity_path(type_name: &str, var_head: &str, rest: &str, span: &Expr) -> syn::Result<()> {
    let mut cur_type = type_name.to_string();
    let mut walked = var_head.to_string();
    let mut segs = rest.split('.').peekable();
    while let Some(seg) = segs.next() {
        let Some(layout) = registry_lookup(&cur_type) else {
            return Ok(()); // unregistered type: opaque, trust the user
        };
        // Param `.value` aliases register as `<field>_value` bindings; if
        // one reaches this fallback it is either a typo or a suffix on a
        // param that resolves fine -- treat the bare field name.
        let field = layout.fields.iter().find(|(n, _)| n == seg);
        let Some((_, _)) = field else {
            let mut pool: Vec<String> = layout.fields.iter().map(|(n, _)| n.clone()).collect();
            for pf in &layout.param_fields {
                pool.push(format!("{}_value", pf));
            }
            let suggestion = pool.iter()
                .map(|c| (edit_distance(seg, c), c.as_str()))
                .filter(|(d, _)| *d <= 2)
                .min_by_key(|(d, c)| (*d, c.to_string()))
                .map(|(_, c)| format!(" (did you mean `{}`?)", c))
                .unwrap_or_default();
            return Err(syn::Error::new_spanned(span,
                format!("no field `{}` on `{}` (in `{}.{}`){}",
                    seg, cur_type, walked, seg, suggestion)));
        };
        walked = format!("{}.{}", walked, seg);
        match &field.unwrap().1 {
            SymFieldType::Struct(inner) | SymFieldType::OptionalStruct(inner) => {
                cur_type = inner.clone();
            }
            SymFieldType::Skip => return Ok(()), // opaque from here on
            _ => {
                // Leaf field with segments left: pre-registration and the
                // component arms already cover every valid access, so
                // whatever remains is not a component of this field.
                if let Some(extra) = segs.next() {
                    return Err(syn::Error::new_spanned(span,
                        format!("`{}` has no component `{}` (in `{}`)", walked, extra, walked)));
                }
                return Ok(());
            }
        }
    }
    Ok(())
}

/// Replace every `self` path in a guard expression with the given
/// identifier, on the AST (no string surgery).
/// Rename every occurrence of ident `from` to `to` in a token stream,
/// recursing into groups. Used to rewrite generated constraint code from
/// body-binding names (entity var, root var) to direct loop-item / `self`
/// access: reads become disjoint field projections through the loop's
/// `&mut` item or `self`, so the emission needs no whole-struct alias
/// binding (the old `&*(self as *const Self)` laundering was undefined
/// behavior under Stacked/Tree Borrows).
/// Renames only identifiers in VARIABLE position. An identifier directly
/// after `.` (a field or method) or after `:` (a path segment) names
/// something inside another value and has nothing to do with the binding
/// being renamed -- a model field named like the root type's lowercase
/// (`m2` under root `M2`) or like the constraint struct's own lowercase
/// otherwise turned into `self` / `__item` mid-path.
fn rename_ident(ts: TokenStream2, from: &str, to: &str) -> TokenStream2 {
    let mut out = TokenStream2::new();
    let mut after_selector = false;
    for tt in ts {
        let selector = matches!(&tt,
            proc_macro2::TokenTree::Punct(p) if p.as_char() == '.' || p.as_char() == ':');
        let renamable = !after_selector;
        after_selector = selector;
        out.extend(std::iter::once(match tt {
            proc_macro2::TokenTree::Ident(id) if renamable && id == from => {
                proc_macro2::TokenTree::Ident(proc_macro2::Ident::new(to, id.span()))
            }
            proc_macro2::TokenTree::Group(g) => {
                // A group opens a fresh expression: its first token is never
                // in selector position.
                let mut ng = proc_macro2::Group::new(g.delimiter(), rename_ident(g.stream(), from, to));
                ng.set_span(g.span());
                proc_macro2::TokenTree::Group(ng)
            }
            other => other,
        }));
    }
    out
}

fn rewrite_guard_self(e: &mut syn::Expr, replacement: &str) {
    use syn::visit_mut::VisitMut;
    struct R<'a>(&'a str);
    impl<'a> VisitMut for R<'a> {
        fn visit_expr_mut(&mut self, node: &mut syn::Expr) {
            if let syn::Expr::Path(p) = node
                && p.qself.is_none()
                && p.path.is_ident("self") {
                    let ident = syn::Ident::new(self.0, proc_macro2::Span::call_site());
                    *node = syn::parse_quote!(#ident);
                    return;
                }
            syn::visit_mut::visit_expr_mut(self, node);
        }
    }
    R(replacement).visit_expr_mut(e);
}

/// Rewrite every `root` path in a guard to `self`: the generated sweep is
/// a method on the root, so a root field reads as `self.<field>` there.
/// Runs after `rewrite_guard_self`, which has already renamed the
/// author's `self`.
fn rewrite_guard_root(e: &mut syn::Expr) {
    use syn::visit_mut::VisitMut;
    struct R;
    impl VisitMut for R {
        fn visit_expr_mut(&mut self, node: &mut syn::Expr) {
            if let syn::Expr::Path(p) = node
                && p.qself.is_none()
                && p.path.is_ident("root") {
                    *node = syn::parse_quote!(self);
                    return;
                }
            syn::visit_mut::visit_expr_mut(self, node);
        }
    }
    R.visit_expr_mut(e);
}

/// Rewrite every `self` path to `replacement` across a constraint BODY, so
/// `self.x` names the constraint's own entity (its lowercased struct name),
/// exactly as `self` does in a guard. Applied once before the body is
/// interpreted; downstream resolution then treats it like the ordinary
/// `<struct_lower>.x` form users already write.
fn rewrite_body_self(stmts: &mut [syn::Stmt], replacement: &str) {
    use syn::visit_mut::VisitMut;
    struct R<'a>(&'a str);
    impl<'a> VisitMut for R<'a> {
        fn visit_expr_mut(&mut self, node: &mut syn::Expr) {
            if let syn::Expr::Path(p) = node
                && p.qself.is_none()
                && p.path.is_ident("self") {
                    let ident = syn::Ident::new(self.0, proc_macro2::Span::call_site());
                    *node = syn::parse_quote!(#ident);
                    return;
                }
            syn::visit_mut::visit_expr_mut(self, node);
        }
    }
    let mut r = R(replacement);
    for stmt in stmts.iter_mut() {
        r.visit_stmt_mut(stmt);
    }
}

/// Levenshtein distance, for typo suggestions.
fn edit_distance(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for i in 1..=a.len() {
        let mut cur = vec![i; b.len() + 1];
        for j in 1..=b.len() {
            let cost = if a[i - 1] == b[j - 1] { 0 } else { 1 };
            cur[j] = (prev[j] + 1).min(cur[j - 1] + 1).min(prev[j - 1] + cost);
        }
        prev = cur;
    }
    prev[b.len()]
}

fn parse_sym_code(code: &str) -> syn::Result<Expr> {
    syn::parse_str(code).map_err(|e| {
        syn::Error::new(proc_macro2::Span::call_site(),
            format!("failed to parse generated code: {}\ncode: {}", e, &code[..code.len().min(200)]))
    })
}

/// The statements of a CSE result: plain `let`s and the fused select
/// matches. `float_type` is `None` for the generic `T: Float` form, else
/// the literal suffix (`""` for none).
pub(crate) fn cse_stmts(
    inters: &[arael_sym::cse::Intermediate],
    float_type: Option<&str>,
) -> syn::Result<Vec<TokenStream2>> {
    inters.iter().map(|it| {
        let code = match float_type {
            Some(ft) => it.to_rust(ft),
            None => it.to_rust_generic(),
        };
        let stmt: syn::Stmt = syn::parse_str(&code).map_err(|e| {
            syn::Error::new(proc_macro2::Span::call_site(),
                format!("failed to parse generated code: {}\ncode: {}", e, &code[..code.len().min(200)]))
        })?;
        Ok(quote! { #stmt })
    }).collect()
}

fn extract_block_type_args(ty: &syn::Type) -> syn::Result<(String, Option<String>)> {
    if let syn::Type::Path(tp) = ty
        && let Some(seg) = tp.path.segments.last() {
            if let syn::PathArguments::AngleBracketed(args) = &seg.arguments {
                let type_args: Vec<&syn::Type> = args.args.iter()
                    .filter_map(|a| if let syn::GenericArgument::Type(t) = a { Some(t) } else { None })
                    .collect();
                if (seg.ident == "SelfBlock" || seg.ident == "BoxedSelfBlock" || seg.ident == "VarSelfBlock")
                    && !type_args.is_empty()
                {
                    let a = type_ident_name(type_args[0])?;
                    return Ok((a, None));
                }
                if (seg.ident == "CrossBlock" || seg.ident == "BoxedCrossBlock" || seg.ident == "VarCrossBlock")
                    && type_args.len() >= 2
                {
                    let a = type_ident_name(type_args[0])?;
                    let b = type_ident_name(type_args[1])?;
                    return Ok((a, Some(b)));
                }
            }
        }
    Err(syn::Error::new_spanned(ty, "expected SelfBlock<A>, CrossBlock<A, B> or VarCrossBlock<A, B>"))
}

/// A `parent.<crossblock>` primary resolved against the containing parent:
/// a shared cross accumulator for every constraint instance the parent
/// holds.
struct ParentCross {
    /// The CrossBlock field on the parent.
    field: syn::Ident,
    parent_type: String,
    a_type: String,
    b_type: String,
    /// None: the constraint declares its own `[Ref<A>, Ref<B>]` (wiring
    /// checks that all instances under one parent agree). Some((ra, rb)):
    /// the parent's ref fields fill the (A, B) slots -- no per-instance
    /// refs, resolution hoisted to the parent, wired once per parent.
    parent_refs: Option<(String, String)>,
}

/// One block write of a constraint's rows: the assembly emits it per row
/// over the row's partials, the device head reads the constraint's sides
/// and cross tiles from the list of them. `target` is the block's place in
/// the assembly loop (`self.nodes[__ei_a].hb`, `__frine.hb`, `__seg0.hb`),
/// built from names the device's instance walk binds as well.
enum BlockWrite {
    /// The partials at `start..start + count` into the self block `field`
    /// of an entity of type `ty`: its gradient and diagonal tile. `place`
    /// is the block in the instance walk: through the ref's bound local
    /// for an entity reached by a ref (`a.hb`), else `target`.
    Own { ty: String, field: String, target: TokenStream2, place: TokenStream2, start: usize, count: usize },
    /// The partials of spans `a` and `b` into the CrossBlock `field` of
    /// `holder`.
    Cross { holder: String, field: String, target: TokenStream2, a: (usize, usize), b: (usize, usize) },
    /// The cross pairs of the spans into the solve's list, written when two
    /// of them are live.
    Coo { spans: Vec<(usize, usize)> },
}

/// The most entries a block may have to be summed on a sweep's stack: 32 kB
/// in f64.
const MAX_SUM_ENTRIES: usize = 4096;

/// The most rows an f32 root adds into a sum in f32 before the sum goes
/// into the store.
const F32_SUM_ROWS: usize = 64;

/// The blocks the assembly sums on a sweep's stack before it adds them into
/// the store (`arael::store::SelfSum`, `CrossSum`): those that every row of
/// an inner loop writes to. Entry `k` is the local `__sum<k>`. A sweep
/// declares the ones its writes name.
#[derive(Default)]
struct BlockSums(Vec<BlockSum>);

/// Positions a sweep can write to each sum, across all rows and match
/// arms. A cross block has a second mask for the other axis.
#[derive(Clone, Default)]
struct SumWrites(BTreeMap<usize, (u64, Option<u64>)>);

impl SumWrites {
    fn include(&mut self, k: usize, a: u64, b: Option<u64>) {
        let entry = self.0.entry(k).or_default();
        entry.0 |= a;
        if let Some(b) = b { *entry.1.get_or_insert(0) |= b; }
    }

    fn merge(&mut self, other: &Self) {
        for (&k, &(a, b)) in &other.0 { self.include(k, a, b); }
    }

    fn mask(slots: &[usize]) -> u64 {
        slots.iter().fold(0, |mask, &i| mask | 1u64.checked_shl(i as u32).unwrap_or(u64::MAX))
    }
}

struct BlockSum {
    /// The store's array.
    arr: syn::Ident,
    /// The block's place in the loop.
    place: String,
    /// Summed in the root's wide scalar.
    wide: bool,
}

impl BlockSums {
    fn local(k: usize) -> syn::Ident {
        syn::Ident::new(&format!("__sum{k}"), proc_macro2::Span::call_site())
    }

    /// The local summing the block `target` of the store array `arr`.
    fn of(&mut self, arr: &syn::Ident, target: &TokenStream2, wide: bool) -> usize {
        let place = target.to_string();
        self.0.iter().position(|s| s.arr == *arr && s.place == place && s.wide == wide).unwrap_or_else(|| {
            self.0.push(BlockSum { arr: arr.clone(), place, wide });
            self.0.len() - 1
        })
    }

    /// The declarations of the sums a sweep's writes name and the flushes
    /// that end it, for a root of `precision` and its `wide` scalar.
    fn around(&self, writes: &SumWrites, precision: &str, wide: &syn::Type) -> (TokenStream2, TokenStream2) {
        let (mut open, mut close) = (quote! {}, quote! {});
        for (&k, &(a, b)) in &writes.0 {
            let (sum, arr) = (Self::local(k), &self.0[k].arr);
            let (scalar, rows) = if self.0[k].wide {
                (quote! { #wide }, 0)
            } else {
                let scalar = syn::Ident::new(precision, proc_macro2::Span::call_site());
                (quote! { #scalar }, if precision == "f32" { F32_SUM_ROWS } else { 0 })
            };
            open.extend(quote! { let mut #sum = __store.#arr.sum::<#scalar, #rows>(); });
            if let Some(b) = b {
                open.extend(quote! { #sum.positions(#a, #b); });
            } else {
                open.extend(quote! { #sum.positions(#a); });
            }
            close.extend(quote! { #sum.flush(&mut __store.#arr, __split); });
        }
        (open, close)
    }
}

/// Every identifier of `tokens`, those in groups included.
fn each_ident(tokens: &TokenStream2, f: &mut impl FnMut(&syn::Ident)) {
    for t in tokens.clone() {
        match t {
            proc_macro2::TokenTree::Ident(id) => f(&id),
            proc_macro2::TokenTree::Group(g) => each_ident(&g.stream(), f),
            _ => {}
        }
    }
}

/// The mixed parent-cross form: a bracketed block list holding the
/// constraint's own CrossBlocks together with CrossBlocks owned by the
/// containing parent, each shared by every instance the parent holds.
/// The entity list is the constraint's own refs, then the parent's
/// param-bearing refs, then (when reached) the entity holding the
/// parent, `parent.parent`.
struct MixedParent {
    parent_type: String,
    /// Parent-owned CrossBlocks named in the list:
    /// (field, A type, B type, `cross = (a, b)` on the parent's field).
    /// Empty in the parent-ref form: own blocks only, an endpoint
    /// supplied by the parent's ref or the entity two levels up.
    blocks: Vec<(syn::Ident, String, String, Option<(String, String)>)>,
    /// The parent's param-bearing Ref fields in declaration order:
    /// (field, target type, resolve path).
    parent_refs: Vec<(String, String, String)>,
    /// The entity two levels up: (type, alias from `parent.parent = <name>`).
    /// Its accessor is the prefix binding two levels out, `__seg{n-2}`.
    ancestor: Option<(String, Option<String>)>,
}

impl MixedParent {
    /// The ancestor's Rust accessor for a constraint whose collection
    /// sits `prefix_len` segments below the root.
    fn ancestor_accessor(prefix_len: usize) -> String {
        format!("__seg{}", prefix_len - 2)
    }
}

/// Recognize the mixed parent-cross form and validate its rules. `None`
/// hands the list to the other forms (the `coo` secondary, the
/// single parent-cross primary, remote blocks), which report their own
/// errors.
fn detect_mixed_parent(
    struct_name: &str,
    loc: &str,
    constraint: &ConstraintAttr,
    fields: &syn::FieldsNamed,
    root_name: &str,
) -> syn::Result<Option<MixedParent>> {
    let err = |msg: String| syn::Error::new(proc_macro2::Span::call_site(),
        format!("{}: {}", loc, msg));
    // A primary that is the constraint's own SelfBlock is the `coo`
    // shape `[hb, coo]`, never this form.
    let primary = constraint.primary_block_field();
    if !primary.contains('.')
        && let Some(field) = fields.named.iter()
            .find(|f| f.ident.as_ref().is_some_and(|i| i == primary))
        && let Ok((_, None)) = extract_block_type_args(&field.ty)
    {
        return Ok(None);
    }
    let Some(parent_type) = find_containing_parent(root_name, struct_name) else {
        return Ok(None);
    };
    if parent_type == root_name { return Ok(None); }
    let Some(playout) = registry_lookup(&parent_type) else { return Ok(None); };
    let mut blocks: Vec<(syn::Ident, String, String, Option<(String, String)>)> = Vec::new();
    for bf in &constraint.block_fields {
        let Some(rest) = bf.strip_prefix("parent.") else { continue };
        if let Some(f) = playout.cross_block_fields.iter().find(|f| f.name == rest) {
            blocks.push((syn::Ident::new(rest, proc_macro2::Span::call_site()),
                f.a.clone(), f.b.clone(), f.over.clone()));
        } else if playout.self_block_field.as_deref() == Some(rest) {
            return Ok(None);
        } else {
            let have: Vec<String> = playout.cross_block_fields.iter()
                .map(|f| format!("{} `{}`", f.spelled(), f.name)).collect();
            let have = if have.is_empty() { "no cross block fields".to_string() }
                else { have.join(", ") };
            return Err(err(format!(
                "`parent.{}` does not name a cross block field of the containing parent \
                 `{}` -- it has {}", rest, parent_type, have)));
        }
    }
    // No parent-owned entry: the parent-ref form, whose parent is a
    // plain container. A parent with params, direct or in components,
    // is the coupled entity of the other forms (frine-style), never
    // this one.
    if blocks.is_empty() && param_total(&parent_type) > 0 { return Ok(None); }

    if registry_lookup(struct_name).map(|l| !l.param_fields.is_empty()).unwrap_or(false) {
        return Err(err(format!(
            "`{}` has its own Param fields, so a parent-owned CrossBlock would drop \
             their cross pairs -- declare a `SelfBlock<{}>` on `{}` and use local \
             blocks instead", struct_name, struct_name, struct_name)));
    }
    if !playout.param_fields.is_empty() {
        return Err(err(format!(
            "`parent.{}`: `{}` has its own Param fields -- the parent of a shared \
             CrossBlock is a plain container; couple its params from a constraint \
             held below it through `parent.parent`, or through `[hb, coo]`",
            blocks[0].0, parent_type)));
    }
    if let Some(bf) = constraint.block_fields.iter()
        .find(|bf| bf.contains('.') && !bf.starts_with("parent."))
    {
        return Err(err(format!(
            "`{}`: a remote block cannot be combined with parent-owned CrossBlocks", bf)));
    }
    // Own entries: CrossBlock fields on the constraint struct.
    let mut own_side_types: Vec<String> = Vec::new();
    let mut own_ref_types: Vec<String> = Vec::new();
    for f in fields.named.iter() {
        if let Some((_, t)) = extract_wrapper_inner(&f.ty, "Ref")
            && !is_data_ref_target(&t.to_string())
        {
            own_ref_types.push(t.to_string());
        }
    }
    for bf in &constraint.block_fields {
        if bf.contains('.') { continue; }
        let Some(field) = fields.named.iter()
            .find(|f| f.ident.as_ref().is_some_and(|i| i == bf.as_str())) else {
            return Err(err(format!(
                "constraint names block field `{}` but `{}` has no such field",
                bf, struct_name)));
        };
        let (a, b) = extract_block_type_args(&field.ty)?;
        let Some(b) = b else {
            return Err(err(format!(
                "`{}` must be a `CrossBlock<A, B>` -- the mixed parent-cross form takes \
                 own CrossBlocks and `parent.<crossblock>` entries only", bf)));
        };
        own_side_types.push(a);
        own_side_types.push(b);
    }
    // The parent's param-bearing refs, declaration order, root-anchored
    // (the hoisted resolve indexes `self.<coll>` directly).
    let mut parent_refs: Vec<(String, String, String)> = Vec::new();
    for (rf, rp) in &playout.ref_paths {
        let Some((_, sft)) = playout.fields.iter().find(|(n, _)| n == rf) else { continue };
        let SymFieldType::Struct(t) = sft else { continue };
        if is_data_ref_target(t) { continue; }
        if !rp.starts_with("root.") {
            return Err(err(format!(
                "`{}.{}` resolves through `{}` -- a parent ref of the mixed form must \
                 target a root collection (`ref = root.<coll>`)", parent_type, rf, rp)));
        }
        parent_refs.push((rf.clone(), t.clone(), rp.clone()));
    }
    for f in fields.named.iter() {
        let Some(id) = f.ident.as_ref() else { continue };
        if extract_wrapper_inner(&f.ty, "Ref").is_some()
            && parent_refs.iter().any(|(n, _, _)| n == &id.to_string())
        {
            return Err(err(format!(
                "ref field `{}` on `{}` shadows the parent ref of the same name -- \
                 rename the field", id, struct_name)));
        }
    }
    // The entity two levels up: reached by an alias, a `parent.parent`
    // read in the body or guard, or a block side no ref supplies.
    let parent_ref_types: Vec<&String> = parent_refs.iter().map(|(_, t, _)| t).collect();
    let supplied = |t: &String| own_ref_types.contains(t) || parent_ref_types.contains(&t);
    let body_stmts = &constraint.body_stmts;
    let body_src = quote! { #(#body_stmts)* }.to_string().replace(' ', "");
    let guard_src = constraint.guard.clone().unwrap_or_default().replace(' ', "");
    let mut reached = constraint.ancestor_name.is_some()
        || body_src.contains("parent.parent")
        || guard_src.contains("parent.parent");
    let mut unsupplied: Vec<String> = Vec::new();
    for t in own_side_types.iter().chain(blocks.iter().flat_map(|(_, a, b, _)| [a, b])) {
        if !supplied(t) && !unsupplied.contains(t) { unsupplied.push(t.clone()); }
    }
    if !unsupplied.is_empty() { reached = true; }
    let ancestor = if reached {
        let anc = find_containing_parent(root_name, &parent_type);
        let Some(anc) = anc.filter(|a| a != root_name) else {
            return Err(err(format!(
                "`parent.parent`: `{}`, the parent of `{}`, is held by the root -- \
                 there is no entity two levels up (root fields read as `root.<field>`)",
                parent_type, struct_name)));
        };
        if let Some(t) = unsupplied.iter().find(|t| **t != anc) {
            return Err(err(format!(
                "a block names `{}`, which no ref of `{}` or of `{}` supplies and \
                 which is not the entity two levels up (`{}`)",
                t, struct_name, parent_type, anc)));
        }
        Some((anc, constraint.ancestor_name.clone()))
    } else { None };
    if let Some((_, Some(al))) = &ancestor {
        if al == "parent" || al == "root" || constraint.parent_name.as_deref() == Some(al) {
            return Err(err(format!(
                "`parent.parent = {}` collides with an existing binding -- pick another \
                 alias", al)));
        }
        if fields.named.iter().any(|f| f.ident.as_ref().is_some_and(|i| i == al.as_str())) {
            return Err(err(format!(
                "`parent.parent = {}` collides with a field of the constraint struct -- \
                 rename the alias or the field", al)));
        }
    }
    Ok(Some(MixedParent { parent_type, blocks, parent_refs, ancestor }))
}

/// How a constraint body's `parent` binding resolves, decided by the
/// containing form's sweep shape.
#[derive(Clone)]
enum ParentBinding {
    /// No containing parent below the root: any `parent.` read errors
    /// with a `root.<field>` suggestion.
    None,
    /// The constraint's type is held under several containment paths --
    /// "the parent" is ambiguous; any `parent.` read errors.
    Ambiguous,
    /// The containing parent is already a coupled entity bound under
    /// `var` (frine-style, `parent.<selfblock>`, `[hb, coo]`,
    /// remote primary): `parent` aliases that binding -- full access,
    /// Params differentiated.
    Entity { var: String, type_name: String },
    /// Plain containing parent: data fields readable through the prefix
    /// accessor; Param fields poisoned (their derivative pairs would be
    /// dropped).
    Data { type_name: String, accessor: String },
}

/// Register the `<key_root>.<field>` data bindings for a plain
/// containing parent: plain data fields (nested data structs included)
/// render through `accessor`; ref fields, collections and blocks stay
/// unbound; Param fields are poisoned with the coupling-forms message.
/// `key_root` is `parent` or a `parent = <name>` alias.
fn register_parent_data_bindings(
    ctx: &mut ConstraintCtx,
    type_name: &str,
    accessor: &str,
    key_root: &str,
) -> syn::Result<()> {
    ctx.entity_vars.insert(key_root.to_string(), type_name.to_string());
    let Some(playout) = registry_lookup(type_name) else { return Ok(()); };
    for (fname, sft) in &playout.fields {
        if matches!(sft, SymFieldType::Skip) { continue; }
        if playout.ref_paths.iter().any(|(n, _)| n == fname) { continue; }
        if playout.collection_fields.contains(fname) { continue; }
        if playout.param_fields.contains(fname) {
            ctx.poisoned.push((format!("{}.{}", key_root, fname), format!(
                "`{}.{}` is a Param -- reading it here would drop its derivative \
                 pairs; couple parent params through `parent.<selfblock>` or \
                 `[hb, coo]`", type_name, fname)));
            continue;
        }
        let key = format!("{}.{}", key_root, fname);
        let sym = format!("{}.{}", accessor, fname);
        let is_wide = ctx.is_wide(&playout, fname);
        match sft {
            SymFieldType::Struct(inner) => {
                ctx.with_param_wide(is_wide, |ctx| register_bindings_recursive(ctx, &key, &sym, inner))?;
            }
            // Optional data on the parent: out of scope; read it through
            // per-instance data instead.
            SymFieldType::OptionalStruct(_) => {}
            _ => {
                if is_wide {
                    ctx.wide_fields.0.insert(sym.clone());
                }
                ctx.bindings.insert(key, ConstraintCtx::make_sym_val(&sym, sft));
            }
        }
    }
    Ok(())
}

/// Apply a resolved [`ParentBinding`] to the body context. `alias` is a
/// `parent = <name>` second key root for the Data form (the parent-cross
/// forms; elsewhere the attribute keeps its historical meanings).
fn register_parent_binding(
    ctx: &mut ConstraintCtx,
    binding: &ParentBinding,
    alias: Option<&str>,
) -> syn::Result<()> {
    match binding {
        ParentBinding::None => {
            ctx.poisoned.push(("parent".to_string(),
                "the constraint is held directly by the root -- there is no \
                 containing parent; root fields read as `root.<field>`".to_string()));
        }
        ParentBinding::Ambiguous => {
            ctx.poisoned.push(("parent".to_string(),
                "the constraint's type is held under several containment paths, \
                 so `parent` is ambiguous -- hold it under a single path to \
                 read parent fields".to_string()));
        }
        ParentBinding::Entity { var, type_name } => {
            ctx.entity_vars.insert("parent".to_string(), type_name.clone());
            register_bindings_recursive(ctx, "parent", var, type_name)?;
            ctx.poisoned.push(("parent.parent".to_string(),
                "one `parent.` level only".to_string()));
        }
        ParentBinding::Data { type_name, accessor } => {
            register_parent_data_bindings(ctx, type_name, accessor, "parent")?;
            if let Some(al) = alias {
                register_parent_data_bindings(ctx, type_name, accessor, al)?;
            }
            ctx.poisoned.push(("parent.parent".to_string(),
                "one `parent.` level only".to_string()));
        }
    }
    Ok(())
}

/// Rewrite `parent`-headed paths in a GUARD expression (guards are raw
/// tokens, not sym-processed). `entity_refs` maps `parent.<ref>` to the
/// resolved local for the parent-refs cross form; every other `parent`
/// head becomes `to`. Returns Err when a `parent` path exists but the
/// binding mode has no rendering (None / Ambiguous).
fn rewrite_guard_parent(
    expr: &mut syn::Expr,
    binding: &ParentBinding,
    entity_refs: Option<&(String, String)>,
    alias: Option<&str>,
    mixed: Option<&GuardMixed>,
) -> syn::Result<()> {
    struct V<'a> {
        to: Option<&'a str>,
        entity_refs: Option<&'a (String, String)>,
        alias: Option<&'a str>,
        mixed: Option<&'a GuardMixed>,
        bad: bool,
    }
    impl syn::visit_mut::VisitMut for V<'_> {
        fn visit_expr_mut(&mut self, e: &mut syn::Expr) {
            let alias = self.alias;
            let is_parent_head = move |x: &syn::Expr| matches!(x, syn::Expr::Path(p)
                if p.qself.is_none() && p.path.segments.len() == 1
                    && (p.path.segments[0].ident == "parent"
                        || alias.is_some_and(|a| p.path.segments[0].ident == a)));
            // Mixed form: `parent.parent` and the ancestor alias -> the
            // ancestor's prefix binding; `parent.<ref>` -> the resolved
            // local named after the parent's ref field.
            if let Some(mx) = self.mixed {
                if let Some((acc, anc_alias)) = &mx.ancestor {
                    let acc_ident = syn::Ident::new(acc, proc_macro2::Span::call_site());
                    if let syn::Expr::Field(f) = e
                        && is_parent_head(&f.base)
                        && let syn::Member::Named(m) = &f.member
                        && m == "parent" {
                            *e = syn::parse_quote!(#acc_ident);
                            return;
                    }
                    if let syn::Expr::Path(p) = e
                        && p.qself.is_none() && p.path.segments.len() == 1
                        && anc_alias.as_deref().is_some_and(|a| p.path.segments[0].ident == a) {
                            *e = syn::parse_quote!(#acc_ident);
                            return;
                    }
                }
                if let syn::Expr::Field(f) = e
                    && is_parent_head(&f.base)
                    && let syn::Member::Named(m) = &f.member
                    && mx.parent_refs.iter().any(|r| m == r) {
                        let ident = m.clone();
                        *e = syn::parse_quote!(#ident);
                        return;
                }
            }
            // `parent.<ref>` -> the resolved entity local (parent-refs form).
            if let syn::Expr::Field(f) = e
                && is_parent_head(&f.base)
                && let syn::Member::Named(m) = &f.member
                && let Some((ra, rb)) = self.entity_refs
                && (m == ra || m == rb) {
                    let ident = m.clone();
                    *e = syn::parse_quote!(#ident);
                    return;
            }
            if is_parent_head(e) {
                match self.to {
                    Some(to) => {
                        let ident = syn::Ident::new(to, proc_macro2::Span::call_site());
                        *e = syn::parse_quote!(#ident);
                    }
                    None => { self.bad = true; }
                }
                return;
            }
            syn::visit_mut::visit_expr_mut(self, e);
        }
    }
    let to: Option<String> = match binding {
        ParentBinding::Entity { var, .. } => Some(var.clone()),
        ParentBinding::Data { accessor, .. } => Some(accessor.clone()),
        ParentBinding::None | ParentBinding::Ambiguous => None,
    };
    let mut v = V { to: to.as_deref(), entity_refs, alias, mixed, bad: false };
    syn::visit_mut::VisitMut::visit_expr_mut(&mut v, expr);
    if v.bad {
        return Err(syn::Error::new_spanned(&*expr,
            "`parent.` in a guard needs a containing parent below the root \
             (single containment path)"));
    }
    Ok(())
}

/// What a guard of the mixed parent-cross form rewrites: the parent's
/// ref names, and the ancestor's accessor with its alias.
struct GuardMixed {
    parent_refs: Vec<String>,
    ancestor: Option<(String, Option<String>)>,
}

/// Per-pair routing info for a multi-CrossBlock constraint. Built by
/// `build_multi_cross_routing` from the declared block-field list and the
/// struct's ref-field layout.
#[derive(Clone)]
#[allow(dead_code)]  // a_idx/b_idx kept for diagnostics; emission reads starts/counts
pub struct MultiCrossRouting {
    pub block_ident: syn::Ident,
    /// Index of A-side ref in triplet_entities.
    pub a_idx: usize,
    /// Index of B-side ref in triplet_entities.
    pub b_idx: usize,
    /// Starting offset in __all_idx of entity A's params.
    pub a_start: usize,
    pub a_count: usize,
    pub b_start: usize,
    pub b_count: usize,
    /// The block lives on the containing parent (mixed parent-cross
    /// form): written through the parent prefix binding, shared by every
    /// instance the parent holds.
    pub parent_owned: bool,
}

/// The mixed parent-cross form's extra routing inputs.
pub struct MixedRouting {
    /// Parent-owned CrossBlocks: (field, A, B, `cross = (a, b)` on the
    /// parent's field, naming the parent's refs).
    pub parent_blocks: Vec<(syn::Ident, String, String, Option<(String, String)>)>,
    /// Var names of the constraint's own refs: instance-varying sides a
    /// parent-owned block may not take.
    pub own_vars: Vec<String>,
    /// The parent's ref names; `cross = (parent.<ref>, ..)` on an own
    /// block strips the prefix.
    pub parent_ref_names: Vec<String>,
    /// The ancestor's var ident and the names that reach it
    /// (`parent.parent` and the alias).
    pub ancestor: Option<(String, Vec<String>)>,
}

/// Build the multi-cross routing table for a constraint struct that
/// declares multiple block fields (all CrossBlocks). For each declared
/// CrossBlock field, resolves which (ordered) ref pair it serves, using
/// `#[arael(cross = (refA, refB))]` when present and type-based
/// auto-resolution otherwise. Every unordered entity pair must be covered
/// by exactly one CrossBlock; uncovered pairs and ambiguous auto-resolution
/// produce compile-time errors. In the mixed parent-cross form the
/// parent-owned blocks route too, over the parent's refs and the
/// ancestor only.
pub fn build_multi_cross_routing(
    fields: &syn::FieldsNamed,
    block_fields: &[String],
    triplet_entities: &[(syn::Ident, syn::Ident, usize, usize)],
    struct_ident: &syn::Ident,
    mixed: Option<&MixedRouting>,
) -> syn::Result<Vec<MultiCrossRouting>> {
    let mut out: Vec<MultiCrossRouting> = Vec::new();
    // Normalized unordered pairs already claimed (prevents two CrossBlocks
    // on the same Hessian pair).
    let mut claimed: std::collections::HashSet<(usize, usize)> = std::collections::HashSet::new();
    let candidates_desc = || triplet_entities.iter()
        .map(|(v, _, _, _)| v.to_string()).collect::<Vec<_>>().join(", ");

    // (block name, A, B, cross override, parent-owned), own blocks first.
    let mut entries: Vec<(String, String, String, Option<(String, String)>, bool)> = Vec::new();
    if block_fields.iter().any(|b| b == "coo") {
        return Err(syn::Error::new_spanned(struct_ident,
            "`coo` cannot share a block list with CrossBlock fields -- name the blocks \
whose pairs you want tiled, or `coo` alone for all of them"));
    }
    for block_name in block_fields {
        // Dotted-path entries (e.g. `pose.hb_pose`) are remote-block
        // references resolved by the remote-block emission path, not
        // local CrossBlock fields on this struct. Skip them here --
        // they don't participate in per-pair routing. (`parent.<field>`
        // entries of the mixed form come in through `mixed`.)
        if block_name.contains('.') { continue; }
        let field = fields.named.iter().find(|f|
            f.ident.as_ref().map(|i| i.to_string()) == Some(block_name.clone())
        ).ok_or_else(|| syn::Error::new_spanned(struct_ident,
            format!("constraint declares block field `{}` but no such field found on `{}`",
                    block_name, struct_ident)))?;

        let (a_type, b_type_opt) = extract_block_type_args(&field.ty)?;
        let b_type = b_type_opt.ok_or_else(|| syn::Error::new_spanned(struct_ident,
            format!("field `{}` must be CrossBlock<A, B>, not SelfBlock (SelfBlock<Self> lives on the entity struct, not here)", block_name)))?;

        // Parse #[arael(cross = (refA, refB))] on this field, if present.
        let cross_attr = crate::parse_arael_attr(&field.attrs)?;
        let cross_refs: Option<(String, String)> = match cross_attr {
            Some(crate::AraelAttr::Cross(refs)) if refs.len() == 2 =>
                Some((refs[0].clone(), refs[1].clone())),
            _ => None,
        };
        entries.push((block_name.clone(), a_type, b_type, cross_refs, false));
    }
    if let Some(mx) = mixed {
        for (field, a, b, over) in &mx.parent_blocks {
            entries.push((format!("parent.{}", field), a.clone(), b.clone(), over.clone(), true));
        }
    }
    // A `cross = (..)` name to the entity var it denotes: `parent.<ref>`
    // is the parent's ref, `parent.parent` or the alias is the ancestor.
    let resolve_name = |name: &str| -> String {
        if let Some(mx) = mixed {
            if let Some((var, aliases)) = &mx.ancestor
                && aliases.iter().any(|a| a == name) {
                return var.clone();
            }
            if let Some(rest) = name.strip_prefix("parent.")
                && mx.parent_ref_names.iter().any(|r| r == rest) {
                return rest.to_string();
            }
        }
        name.to_string()
    };
    let is_own_var = |var: &str| mixed.is_some_and(|mx| mx.own_vars.iter().any(|v| v == var));

    for (block_name, a_type, b_type, cross_refs, parent_owned) in entries {
        let block_name = &block_name;
        let a_type = a_type.as_str();
        let b_type = b_type.as_str();
        // Resolve entity indices (A-side, B-side).
        let (a_idx, b_idx) = if let Some((ra, rb)) = cross_refs {
            let (ra, rb) = (resolve_name(&ra), resolve_name(&rb));
            let a_idx = triplet_entities.iter().position(|(v, _, _, _)| v == &ra)
                .ok_or_else(|| syn::Error::new_spanned(struct_ident,
                    format!("on field `{}`: cross = ({}, {}) references unknown ref field `{}` (candidates: {})",
                        block_name, ra, rb, ra, candidates_desc())))?;
            let b_idx = triplet_entities.iter().position(|(v, _, _, _)| v == &rb)
                .ok_or_else(|| syn::Error::new_spanned(struct_ident,
                    format!("on field `{}`: cross = ({}, {}) references unknown ref field `{}` (candidates: {})",
                        block_name, ra, rb, rb, candidates_desc())))?;
            if a_idx == b_idx {
                return Err(syn::Error::new_spanned(struct_ident,
                    format!("on field `{}`: cross = ({}, {}) names the same ref field twice", block_name, ra, rb)));
            }
            // Types must match the CrossBlock's A and B exactly (order-sensitive).
            let a_ty = triplet_entities[a_idx].1.to_string();
            let b_ty = triplet_entities[b_idx].1.to_string();
            if a_ty != a_type {
                return Err(syn::Error::new_spanned(struct_ident,
                    format!("on field `{}: CrossBlock<{}, {}>`: cross = ({}, {}) -- `{}` is Ref<{}>, expected Ref<{}>",
                        block_name, a_type, b_type, ra, rb, ra, a_ty, a_type)));
            }
            if b_ty != b_type {
                return Err(syn::Error::new_spanned(struct_ident,
                    format!("on field `{}: CrossBlock<{}, {}>`: cross = ({}, {}) -- `{}` is Ref<{}>, expected Ref<{}>",
                        block_name, a_type, b_type, ra, rb, rb, b_ty, b_type)));
            }
            (a_idx, b_idx)
        } else {
            // Type-based auto-resolution. When A == B (same type on both
            // sides), (i, j) and (j, i) label the same Hessian pair, so we
            // canonicalize on i < j to avoid spurious ambiguity. When
            // A != B, search all ordered pairs.
            let mut pairs: Vec<(usize, usize)> = Vec::new();
            let same_type = a_type == b_type;
            for ai in 0..triplet_entities.len() {
                for bi in 0..triplet_entities.len() {
                    if ai == bi { continue; }
                    if same_type && ai > bi { continue; }
                    // A parent-owned tile is shared by every instance, so
                    // an instance-varying own ref cannot be one of its sides.
                    if parent_owned && (is_own_var(&triplet_entities[ai].0.to_string())
                        || is_own_var(&triplet_entities[bi].0.to_string())) { continue; }
                    if triplet_entities[ai].1 == a_type
                        && triplet_entities[bi].1 == b_type
                    {
                        pairs.push((ai, bi));
                    }
                }
            }
            match pairs.len() {
                0 if parent_owned => return Err(syn::Error::new_spanned(struct_ident,
                    format!("on `{}: CrossBlock<{}, {}>`: a parent-owned CrossBlock is shared by \
                             every instance under the parent, so its sides must be the parent's \
                             refs or the entity two levels up -- no such Ref<{}> + Ref<{}> pair \
                             exists (the constraint's own refs cannot fill it)",
                        block_name, a_type, b_type, a_type, b_type))),
                0 => return Err(syn::Error::new_spanned(struct_ident,
                    format!("on field `{}: CrossBlock<{}, {}>`: no Ref<{}> + Ref<{}> pair found on the struct",
                        block_name, a_type, b_type, a_type, b_type))),
                1 => pairs[0],
                _ => {
                    let listed = pairs.iter().map(|(a,b)|
                        format!("({}, {})", triplet_entities[*a].0, triplet_entities[*b].0)
                    ).collect::<Vec<_>>().join(", ");
                    return Err(syn::Error::new_spanned(struct_ident,
                        format!("on field `{}: CrossBlock<{}, {}>` is ambiguous -- matches multiple ref pairs: {}. Add `#[arael(cross = (refA, refB))]` to disambiguate",
                            block_name, a_type, b_type, listed)));
                }
            }
        };

        if parent_owned {
            for idx in [a_idx, b_idx] {
                let var = triplet_entities[idx].0.to_string();
                if is_own_var(&var) {
                    return Err(syn::Error::new_spanned(struct_ident,
                        format!("on `{}`: `{}` is a ref of the constraint instance, but a \
                                 parent-owned CrossBlock is shared by every instance under \
                                 the parent -- its sides must be the parent's refs or the \
                                 entity two levels up",
                            block_name, var)));
                }
            }
        }

        // Unordered-pair uniqueness: (a, b) and (b, a) are the same Hessian
        // pair and must not be claimed twice.
        let norm = if a_idx < b_idx { (a_idx, b_idx) } else { (b_idx, a_idx) };
        if !claimed.insert(norm) {
            return Err(syn::Error::new_spanned(struct_ident,
                format!("on field `{}`: ref pair ({}, {}) is already claimed by another CrossBlock on this constraint",
                    block_name, triplet_entities[a_idx].0, triplet_entities[b_idx].0)));
        }

        let (_, _, a_start, a_count) = &triplet_entities[a_idx];
        let (_, _, b_start, b_count) = &triplet_entities[b_idx];
        let field_name = block_name.strip_prefix("parent.").unwrap_or(block_name);
        out.push(MultiCrossRouting {
            block_ident: syn::Ident::new(field_name, proc_macro2::Span::call_site()),
            a_idx, b_idx,
            a_start: *a_start, a_count: *a_count,
            b_start: *b_start, b_count: *b_count,
            parent_owned,
        });
    }

    // Every unordered entity pair must be covered. Dropping any pair
    // would violate the "never drop cross-Hessian" invariant.
    for i in 0..triplet_entities.len() {
        for j in (i + 1)..triplet_entities.len() {
            if !claimed.contains(&(i, j)) {
                return Err(syn::Error::new_spanned(struct_ident,
                    format!("residual on `{}` references entity pair ({}, {}) but no declared CrossBlock covers it -- add `CrossBlock<{}, {}>` with `#[arael(cross = ({}, {}))]` to the struct and list it in `#[arael(constraint([...], ...))]`",
                        struct_ident,
                        triplet_entities[i].0, triplet_entities[j].0,
                        triplet_entities[i].1, triplet_entities[j].1,
                        triplet_entities[i].0, triplet_entities[j].0)));
            }
        }
    }

    Ok(out)
}

fn type_ident_name(ty: &syn::Type) -> syn::Result<String> {
    if let syn::Type::Path(tp) = ty
        && let Some(seg) = tp.path.segments.last() {
            return Ok(seg.ident.to_string());
        }
    Err(syn::Error::new_spanned(ty, "expected a simple type name"))
}

/// Expression of type `Option<&Collection>` resolving a ref field's
/// target collection, relative to `self` (the root) and the current
/// entity `__e`. `root.`-rooted paths descend plain fields; a path
/// whose head is another ref field of the same entity chains through
/// that ref with `get()`. Returns `None` for shapes the walker does not
/// handle (`parent.`-scoped refs in nested sub-models).
fn ref_target_expr(
    elem_ref_paths: &[(String, String)],
    path: &str,
) -> Option<TokenStream2> {
    let (head, rest) = path.split_once('.')?;
    let segs: Vec<syn::Ident> = rest
        .split('.')
        .map(|s| syn::Ident::new(s, proc_macro2::Span::call_site()))
        .collect();
    if head == "root" {
        return Some(quote! { Some(&self.#(#segs).*) });
    }
    let head_path = &elem_ref_paths.iter().find(|(f, _)| f == head)?.1;
    let head_expr = ref_target_expr(elem_ref_paths, head_path)?;
    let head_ident = syn::Ident::new(head, proc_macro2::Span::call_site());
    Some(quote! {
        #head_expr.and_then(|__c| __c.get(__e.#head_ident)).map(|__p| &__p.#(#segs).*)
    })
}

/// Stale-ref checks for one entity bound as `__e`: one `if` per ref
/// field whose target the walker can resolve. `path_fmt` / `path_args`
/// format the reported location (e.g. `"edges[{}].{}"` with the loop
/// index).
fn ref_checks_for_entity(
    ref_paths: &[(String, String)],
    path_fmt: &str,
    path_args: &TokenStream2,
) -> Vec<TokenStream2> {
    let mut checks = Vec::new();
    for (ref_field, path) in ref_paths {
        let Some(target) = ref_target_expr(ref_paths, path) else { continue };
        let ref_ident = syn::Ident::new(ref_field, proc_macro2::Span::call_site());
        let ref_name = ref_field.clone();
        checks.push(quote! {
            if #target.map_or(true, |__c| __c.get(__e.#ref_ident).is_none()) {
                __issues.push(arael::validate::Issue::StaleRef {
                    path: format!(#path_fmt, #path_args #ref_name),
                });
            }
        });
    }
    checks
}

/// The `RootProblem::collect_ref_issues` override: walk the root's own
/// ref fields, its direct struct fields, and every root-level
/// collection whose element type carries `#[arael(ref = ...)]` fields,
/// reporting each ref that no longer resolves. `parent.`-scoped refs
/// inside nested sub-models are not walked. Emits nothing when there is
/// nothing to check (the trait default applies).
fn generate_ref_issue_walker(root_name: &str) -> TokenStream2 {
    let Some(root_layout) = registry_lookup(root_name) else {
        return quote! {};
    };
    let mut body: Vec<TokenStream2> = Vec::new();
    // The root's own ref fields.
    {
        let checks = ref_checks_for_entity(&root_layout.ref_paths, "{}", &quote! {});
        if !checks.is_empty() {
            body.push(quote! {
                {
                    let __e = &*self;
                    #(#checks)*
                }
            });
        }
    }
    for (field, sft) in &root_layout.fields {
        let SymFieldType::Struct(elem) = sft else { continue };
        // A ref field of the root itself is checked above, not descended.
        if root_layout.ref_paths.iter().any(|(f, _)| f == field) {
            continue;
        }
        let Some(elem_layout) = registry_lookup(elem) else { continue };
        if elem_layout.ref_paths.is_empty() {
            continue;
        }
        let field_ident = syn::Ident::new(field, proc_macro2::Span::call_site());
        if root_layout.collection_fields.contains(field) {
            let fmt = format!("{}[{{}}].{{}}", field);
            let checks = ref_checks_for_entity(&elem_layout.ref_paths, &fmt, &quote! { __i, });
            if !checks.is_empty() {
                body.push(quote! {
                    for (__i, __e) in self.#field_ident.iter().enumerate() {
                        #(#checks)*
                    }
                });
            }
        } else {
            let fmt = format!("{}.{{}}", field);
            let checks = ref_checks_for_entity(&elem_layout.ref_paths, &fmt, &quote! {});
            if !checks.is_empty() {
                body.push(quote! {
                    {
                        let __e = &self.#field_ident;
                        #(#checks)*
                    }
                });
            }
        }
    }
    if body.is_empty() {
        return quote! {};
    }
    quote! {
        fn collect_ref_issues(&self, __issues: &mut std::vec::Vec<arael::validate::Issue>) {
            #(#body)*
        }
    }
}

fn add_param_symbols(base: &str, sft: &SymFieldType, out: &mut Vec<String>) {
    match sft {
        SymFieldType::Scalar => out.push(base.to_string()),
        SymFieldType::Vec2 => {
            out.push(format!("{}.x", base));
            out.push(format!("{}.y", base));
        }
        SymFieldType::Vec3 => {
            out.push(format!("{}.x", base));
            out.push(format!("{}.y", base));
            out.push(format!("{}.z", base));
        }
        SymFieldType::VecN(n) => {
            for i in 0..*n {
                out.push(format!("{}[{}]", base, i));
            }
        }
        _ => {}
    }
}

/// Generate `calc_cost` and `calc_grad_hessian` methods on the root struct.
/// `precision` is "f32" or "f64".
/// A statement of the block assembly as emitted for the sequential sweep
/// and for the split-store sweep of a threaded root: shared, sequential only, or
/// one form each.
enum GhStmt {
    Both(TokenStream2),
    Seq(TokenStream2),
}

/// The two statement lists of a [`GhStmt`] sequence.
fn split_gh(stmts: &[GhStmt]) -> (Vec<TokenStream2>, Vec<TokenStream2>) {
    let mut seq = Vec::with_capacity(stmts.len());
    let mut par = Vec::with_capacity(stmts.len());
    for s in stmts {
        match s {
            GhStmt::Both(t) => { seq.push(t.clone()); par.push(t.clone()); }
            GhStmt::Seq(t) => seq.push(t.clone()),
        }
    }
    (seq, par)
}

// ---- Writes per select arm --------------------------------------------

/// The `match` of a constraint body that the row writes dispatch on, and
/// per arm which outputs of the gradient/Hessian batch are zero when it
/// takes that arm. A partial an arm does not touch is the literal zero
/// inside the arm; the writes of that arm skip it, where the merged code
/// after the match cannot (docs/dev/ARM_WRITES.md).
struct ArmWrites {
    /// The select index after CSE, evaluated again at the dispatch.
    index: E,
    /// Per numbered arm, then the default arm when there is one: the zero
    /// flag of every output of the batch.
    arms: Vec<Vec<bool>>,
    /// The match's position among the top-level statements, when it is
    /// one of them: the epilogue is then emitted inside its arms.
    top_level: Option<usize>,
}

/// What a name of the CSE output stands for.
enum Binding<'a> {
    Let(&'a E),
    /// Output `pos` of the match at `id` in the flat match list.
    Match { id: usize, pos: usize },
}

/// Flatten the matches of `inters`, nested arms included, and bind every
/// name; `top` collects the names bound outside any arm, `top_index` per
/// match its position among the top-level statements, when it is one.
fn bind_cse_names<'a>(
    inters: &'a [arael_sym::cse::Intermediate],
    at_top: bool,
    all_matches: &mut Vec<&'a arael_sym::cse::Intermediate>,
    top_index: &mut Vec<Option<usize>>,
    env: &mut HashMap<&'a str, Binding<'a>>,
    top: &mut std::collections::HashSet<&'a str>,
) {
    use arael_sym::cse::Intermediate;
    for (i, it) in inters.iter().enumerate() {
        match it {
            Intermediate::Let { name, expr } => {
                env.insert(name, Binding::Let(expr));
                if at_top { top.insert(name); }
            }
            Intermediate::Match { names, arms, default, .. } => {
                let id = all_matches.len();
                all_matches.push(it);
                top_index.push(if at_top { Some(i) } else { None });
                for (pos, name) in names.iter().enumerate() {
                    env.insert(name, Binding::Match { id, pos });
                    if at_top { top.insert(name); }
                }
                for arm in arms.iter().chain(default.iter()) {
                    bind_cse_names(&arm.inters, false, all_matches, top_index, env, top);
                }
            }
            // A precision block binds its names to f64 values computed
            // inside it; for the zero analysis each is its value
            // expression (a widened one is never found zero, which is
            // the safe answer).
            Intermediate::Wide { names, inters, values, .. } => {
                for (name, value) in names.iter().zip(values) {
                    env.insert(name, Binding::Let(value));
                    if at_top { top.insert(name); }
                }
                bind_cse_names(inters, false, all_matches, top_index, env, top);
            }
        }
    }
}

/// Whether `e` is zero when the match at `chosen` takes arm `arm` (`None`
/// for its default arm): constants, the bound names, and the operators
/// that pass a zero through; any other match is zero only when every arm
/// of it is.
fn zero_under(
    e: &E, chosen: usize, arm: Option<usize>,
    all_matches: &[&arael_sym::cse::Intermediate], env: &HashMap<&str, Binding>,
    memo: &mut HashMap<*const arael_sym::Expr, bool>,
) -> bool {
    use arael_sym::Expr as X;
    let key = e.as_ref() as *const X;
    if let Some(&z) = memo.get(&key) { return z; }
    let zero = |x: &E, memo: &mut HashMap<*const X, bool>| {
        zero_under(x, chosen, arm, all_matches, env, memo)
    };
    let z = match e.as_ref() {
        X::Const(v) => *v == 0.0,
        X::Sym(name) => match env.get(name.as_str()) {
            Some(Binding::Let(def)) => zero(def, memo),
            Some(Binding::Match { id, pos }) => {
                let arael_sym::cse::Intermediate::Match { arms, default, .. } = all_matches[*id]
                    else { unreachable!() };
                if *id == chosen {
                    let taken = match arm {
                        Some(k) => &arms[k],
                        None => default.as_ref().expect("the default arm exists"),
                    };
                    zero(&taken.values[*pos], memo)
                } else {
                    arms.iter().chain(default.iter()).all(|a| zero(&a.values[*pos], memo))
                }
            }
            None => false,
        },
        X::Neg(a) => zero(a, memo),
        X::Add(a, b) | X::Sub(a, b) => zero(a, memo) && zero(b, memo),
        X::Mul(a, b) => zero(a, memo) || zero(b, memo),
        X::Div(a, _) => zero(a, memo),
        X::Pow(a, p) => matches!(p.as_ref(), X::Const(v) if *v > 0.0) && zero(a, memo),
        X::Branch(_, a, b) => zero(a, memo) && zero(b, memo),
        X::Select { arms, default, .. } => arms.iter().chain(default.iter()).all(|a| zero(a, memo)),
        _ => false,
    };
    memo.insert(key, z);
    z
}

/// The match to specialize the row writes on: the one whose arms have the
/// most partials (the batch outputs at `partials`) zero beyond the merged
/// flags; none when no arm has any, or when its index reads a name bound
/// inside an arm (it is evaluated again after the math).
fn arm_writes(
    inters: &[arael_sym::cse::Intermediate], outputs: &[E], partials: &[usize],
) -> Option<ArmWrites> {
    use arael_sym::cse::{Intermediate, Switch};
    let mut all_matches = Vec::new();
    let mut top_index = Vec::new();
    let mut env = HashMap::new();
    let mut top = std::collections::HashSet::new();
    bind_cse_names(inters, true, &mut all_matches, &mut top_index, &mut env, &mut top);
    let merged: Vec<bool> = outputs.iter().map(|e| e.is_zero()).collect();
    let mut best: Option<(usize, ArmWrites)> = None;
    for (id, it) in all_matches.iter().enumerate() {
        let Intermediate::Match { switch: Switch::Index(index), arms, default, .. } = it
            else { continue };
        if index.free_vars().iter().any(|v| env.contains_key(v.as_str()) && !top.contains(v.as_str())) {
            continue;
        }
        let variants = (0..arms.len()).map(Some).chain(default.iter().map(|_| None));
        let mut flags = Vec::with_capacity(arms.len() + 1);
        let mut gain = 0usize;
        for arm in variants {
            let mut memo = HashMap::new();
            let f: Vec<bool> = outputs.iter()
                .map(|e| zero_under(e, id, arm, &all_matches, &env, &mut memo))
                .collect();
            gain += partials.iter().filter(|&&i| f[i] && !merged[i]).count();
            flags.push(f);
        }
        if gain > 0 && best.as_ref().is_none_or(|(g, _)| gain > *g) {
            best = Some((gain, ArmWrites {
                index: index.clone(), arms: flags,
                top_level: top_index[id],
            }));
        }
    }
    best.map(|(_, aw)| aw)
}

/// `it` with `consts` substituted into every expression it holds, nested
/// arms included. A plain `let` is folded by [`fold_arm_consts`]; this
/// keeps a match's shape.
fn subst_inter(it: &arael_sym::cse::Intermediate, consts: &[(E, E)]) -> arael_sym::cse::Intermediate {
    use arael_sym::cse::{Arm, Intermediate, Switch};
    match it {
        Intermediate::Let { name, expr } => {
            Intermediate::Let { name: name.clone(), expr: expr.substitute(consts) }
        }
        Intermediate::Match { switch, names, arms, default } => {
            let switch = match switch {
                Switch::Index(e) => Switch::Index(e.substitute(consts)),
                Switch::Sign(e) => Switch::Sign(e.substitute(consts)),
            };
            let arm = |a: &Arm| Arm {
                inters: a.inters.iter().map(|i| subst_inter(i, consts)).collect(),
                values: a.values.iter().map(|v| v.substitute(consts)).collect(),
            };
            Intermediate::Match {
                switch,
                names: names.clone(),
                arms: arms.iter().map(arm).collect(),
                default: default.as_ref().map(arm),
            }
        }
        Intermediate::Wide { names, witness, wide_ft, inters, values } => Intermediate::Wide {
            names: names.clone(),
            witness: witness.clone(),
            wide_ft: wide_ft.clone(),
            inters: inters.iter().map(|i| subst_inter(i, consts)).collect(),
            values: values.iter().map(|v| v.substitute(consts)).collect(),
        },
    }
}

/// The statements after a sunk match, emitted for one arm with the arm's
/// constants folded in: a `let` whose expression becomes a constant under
/// `consts` joins them instead of being emitted, so a product with a
/// partial the arm does not have is gone rather than computed. A nested
/// match keeps its shape with the constants substituted.
fn fold_arm_consts(
    inters: &[arael_sym::cse::Intermediate], consts: &mut Vec<(E, E)>,
) -> syn::Result<Vec<TokenStream2>> {
    use arael_sym::cse::Intermediate;
    let mut out = Vec::new();
    for it in inters {
        let folded = match it {
            Intermediate::Let { name, expr } => {
                let e = expr.substitute(consts);
                if matches!(e.as_ref(), arael_sym::Expr::Const(_)) {
                    consts.push((arael_sym::symbol(name), e));
                    continue;
                }
                Intermediate::Let { name: name.clone(), expr: e }
            }
            Intermediate::Match { .. } | Intermediate::Wide { .. } => subst_inter(it, consts),
        };
        out.extend(cse_stmts(std::slice::from_ref(&folded), Some(""))?);
    }
    Ok(out)
}

// ---- The block store -----------------------------------------------
//
// One array per containment path and block field, built by one walk
// over the containers. A block's two sides are its type arguments;
// each side's parameter slots are a registry lookup by type name; and
// the instance of each side is reached through this struct's own `Ref`
// fields, through containment, or through the root. None of that needs
// a constraint, so the walk visits every declared block, used or not.

/// The store's array for one block field: per declaring type, not per
/// container. A type in two collections keeps one array numbered
/// straight through both -- the instances are distinct either way, the
/// dimensions come from the declaration, and a write site reads the
/// block's slot rather than working out which container it came from.
/// Claim `acc`'s place in its type's self slab, with `idx` as its
/// parameter indices. Nothing when the type declares no self block or has
/// no parameters: there is no slab to hold it.
fn self_claim(type_name: &str, acc: &TokenStream2, idx: &syn::Ident) -> TokenStream2 {
    let Some(hb) = registry_lookup(type_name).and_then(|l| l.self_block_field.clone())
    else { return TokenStream2::new() };
    if param_total(type_name) == 0 { return TokenStream2::new(); }
    let hb_id = syn::Ident::new(&hb, proc_macro2::Span::call_site());
    let arr = store_array_ident(type_name, &hb);
    quote! {
        {
            let __g = #acc.#hb_id.slot();
            if __g != u32::MAX && !__store.#arr.holds(__g as usize) {
                __store.#arr.push_at(__g, __g, &#idx);
            }
        }
    }
}

/// Claim `acc`'s place in its type's self slab, filling its parameter
/// indices on the spot. `None` when the type declares no self block or
/// has no parameters: there is no slab to hold it.
fn claim_entity(type_name: &str, acc: &TokenStream2) -> Option<TokenStream2> {
    let hb = registry_lookup(type_name).and_then(|l| l.self_block_field.clone())?;
    let n = param_total(type_name);
    if n == 0 { return None; }
    let hb_id = syn::Ident::new(&hb, proc_macro2::Span::call_site());
    let arr = store_array_ident(type_name, &hb);
    let idx = syn::Ident::new("__cl_idx", proc_macro2::Span::call_site());
    let (_, stmts) = store_idx_stmts(type_name, acc, &idx);
    Some(quote! {
        {
            let __g = #acc.#hb_id.slot();
            if __g != u32::MAX && !__store.#arr.holds(__g as usize) {
                let mut #idx = [u32::MAX; #n];
                #(#stmts)*
                __store.#arr.push_at(__g, __g, &#idx);
            }
        }
    })
}

/// How many constraint instances of this walk sit under one unit of the
/// container it is cut by, as an expression over `__u`.
///
/// A flat walk's unit is its instance, so one. A nested walk's unit is the
/// outermost element and the instances are what hangs below it, which is
/// what an even split by unit count gets wrong: two landmarks are one unit
/// each whether one carries two observations and the other two hundred.
fn unit_count_expr(prefix: &[AccessSegment], inner: &syn::Ident) -> TokenStream2 {
    let Some(k) = prefix.iter().position(|s| s.collection || s.optional) else {
        return quote! { 1u64 };
    };
    let mut body = quote! {
        __n += arael::store::Leaves::count(&__c.#inner) as u64;
    };
    for seg in prefix[k + 1..].iter().rev() {
        let f = syn::Ident::new(&seg.field, proc_macro2::Span::call_site());
        body = if seg.collection || seg.optional {
            quote! {
                for __c in arael::store::Leaves::range_iter(&__c.#f, 0, u32::MAX) { #body }
            }
        } else {
            quote! { { let __c = &__c.#f; #body } }
        };
    }
    quote! { { let mut __n = 0u64; let __c = __u; #body __n } }
}

/// The walk of a constraint's instances: one per containment path of the
/// instance type, `emit` the loops of a path around a body, the outermost
/// one over the slot range given or the whole container.
struct InstanceWalk {
    paths: Vec<Vec<AccessSegment>>,
    #[allow(clippy::type_complexity)]
    emit: std::rc::Rc<dyn Fn(&[AccessSegment], &TokenStream2, Option<&TokenStream2>) -> TokenStream2>,
}

impl InstanceWalk {
    /// Every instance, in walk order.
    fn whole(&self, body: &TokenStream2) -> TokenStream2 {
        let walks = self.paths.iter().map(|path| (self.emit)(path, body, None));
        quote! { #(#walks)* }
    }

    /// The device head's walks, a path each.
    fn device_walks(&self) -> Vec<crate::device::DevWalk> {
        self.paths.iter().map(|path| device_walk(path, {
            let (path, emit) = (path.clone(), self.emit.clone());
            Box::new(move |body| emit(&path, body, Some(&quote! { __r })))
        })).collect()
    }
}

/// A walk of the device head along `path`, over the slots `__r` of its
/// outermost container ([`crate::device::DevWalk`]); `walk` emits its loops.
fn device_walk(path: &[AccessSegment], walk: Box<dyn Fn(&TokenStream2) -> TokenStream2>) -> crate::device::DevWalk {
    let loops = |s: &AccessSegment| s.collection || s.optional;
    let Some(outer) = path.iter().position(loops) else {
        // one instance, reached through no container
        return crate::device::DevWalk { units: quote! { 1u32 }, under: quote! { 1u64 }, walk };
    };
    let field = |s: &AccessSegment| syn::Ident::new(&s.field, proc_macro2::Span::call_site());
    let to_outer: Vec<syn::Ident> = path[..=outer].iter().map(field).collect();
    let units = quote! { arael::store::Leaves::count(&self #(.#to_outer)*) as u32 };
    let last = path.iter().rposition(loops).expect("the outermost level is one");
    let under = if last == outer {
        quote! { (#units).min(__r.1).saturating_sub(__r.0) as u64 }
    } else {
        let f = field(&path[last]);
        let mut body = quote! { __n += arael::store::Leaves::count(&__c.#f) as u64; };
        for seg in path[outer + 1..last].iter().rev() {
            let f = field(seg);
            body = if loops(seg) {
                quote! { for __c in arael::store::Leaves::range_iter(&__c.#f, 0, u32::MAX) { #body } }
            } else {
                quote! { { let __c = &__c.#f; #body } }
            };
        }
        quote! {{
            let mut __n = 0u64;
            for __c in arael::store::Leaves::range_iter(&self #(.#to_outer)*, __r.0, __r.1) { #body }
            __n
        }}
    };
    crate::device::DevWalk { units, under, walk }
}

/// How many slots the entities along one containment path take, as an
/// expression over `self`: the count of the last level, summed over every
/// instance of the levels above it. A single-instance level counts one.
/// An arena counts its holes, so this bounds the dense numbering from
/// above, which is what presizing a split store's map needs.
fn slot_count_expr(path: &[AccessSegment]) -> TokenStream2 {
    let Some((last, above)) = path.split_last() else {
        return quote! { 1u64 };
    };
    let f = syn::Ident::new(&last.field, proc_macro2::Span::call_site());
    let mut body = if last.collection || last.optional {
        quote! { __n += arael::store::Leaves::count(&__c.#f) as u64; }
    } else {
        quote! { let _ = &__c.#f; __n += 1u64; }
    };
    for seg in above.iter().rev() {
        let f = syn::Ident::new(&seg.field, proc_macro2::Span::call_site());
        body = if seg.collection || seg.optional {
            quote! {
                for __c in arael::store::Leaves::range_iter(&__c.#f, 0, u32::MAX) { #body }
            }
        } else {
            quote! { { let __c = &__c.#f; #body } }
        };
    }
    quote! { { let mut __n = 0u64; let __c = &*self; #body __n } }
}

fn store_array_ident(type_name: &str, field: &str) -> syn::Ident {
    syn::Ident::new(&format!("__a_{}__{}", type_name.to_lowercase(), field),
        proc_macro2::Span::call_site())
}

/// The type at each level of a containment path, root first: the
/// element type of each hop, read off the holder's registry entry.
fn store_path_types(root_name: &str, path: &[AccessSegment]) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = root_name.to_string();
    for seg in path {
        let Some(layout) = registry_lookup(&cur) else { break };
        let next = layout.fields.iter().find(|(n, _)| *n == seg.field).and_then(|(_, t)| match t {
            SymFieldType::Struct(s) | SymFieldType::OptionalStruct(s) => Some(s.clone()),
            _ => None,
        });
        match next {
            Some(t) => { out.push(t.clone()); cur = t; }
            None => break,
        }
    }
    out
}

/// How a cross tile's two sides are reached from the instance holding
/// it. The pair resolves together because the refs are taken in
/// declaration order -- `[Ref<A>, Ref<B>]` -- so the A side claims one
/// before the B side looks, which is what decides it when both sides are
/// the same type. `#[arael(cross = (a, b))]` names them outright
/// instead. A side with no ref of its own is the containing parent, or
/// the root.
fn store_cross_sides(
    holder: &str,
    a_type: &str,
    b_type: &str,
    over: Option<&(String, String)>,
    item: &TokenStream2,
    ancestors: &[(TokenStream2, String)],
    root_name: &str,
) -> Option<(TokenStream2, TokenStream2, TokenStream2)> {
    let layout = registry_lookup(holder)?;
    let target_of = |f: &str| -> Option<String> {
        layout.fields.iter().find(|(n, _)| n == f).and_then(|(_, t)| match t {
            SymFieldType::Struct(s) | SymFieldType::OptionalStruct(s) => Some(s.clone()),
            _ => None,
        })
    };
    let mut free: Vec<String> = layout.ref_paths.iter().map(|(f, _)| f.clone()).collect();
    let mut take = |want: &str, named: Option<&String>| -> Option<String> {
        let pos = match named {
            Some(f) => free.iter().position(|c| c == f),
            None => free.iter().position(|c| target_of(c).as_deref() == Some(want)),
        }?;
        Some(free.remove(pos))
    };
    let a_field = take(a_type, over.map(|o| &o.0));
    let b_field = take(b_type, over.map(|o| &o.1));
    let up = ancestors.last().map(|(e, _)| e);

    let side = |side_ty: &str, field: Option<String>| -> Option<TokenStream2> {
        if let Some(f) = field {
            return store_ref_access(holder, &f, item, up, 0);
        }
        // Any ancestor of the right type, nearest first: `parent.parent`
        // is just the level above the one above.
        if let Some((e, _)) = ancestors.iter().rev().find(|(_, t)| t == side_ty) {
            return Some(e.clone());
        }
        // Or an ancestor's own reference -- an observation under an image
        // reaches the pose the image points at.
        for (l, (aexpr, atype)) in ancestors.iter().enumerate().rev() {
            let Some(al) = registry_lookup(atype) else { continue };
            let target = |f: &str| al.fields.iter().find(|(n, _)| n == f).and_then(|(_, t)| match t {
                SymFieldType::Struct(s) | SymFieldType::OptionalStruct(s) => Some(s.clone()),
                _ => None,
            });
            if let Some((f, _)) = al.ref_paths.iter().find(|(f, _)| target(f).as_deref() == Some(side_ty))
                && let Some(acc) = store_ref_access(
                    atype, f, aexpr, l.checked_sub(1).map(|u| &ancestors[u].0), 0)
            {
                return Some(acc);
            }
        }
        if side_ty == root_name {
            return Some(quote! { (*self) });
        }
        None
    };
    if let (Some(a), Some(b)) = (side(a_type, a_field.clone()), side(b_type, b_field.clone())) {
        return Some((a, b, quote! {}));
    }
    // The tile is the parent's and its two ends are its children's:
    // every child under one parent must name the same pair, so the first
    // child wires it. An empty collection leaves it inert.
    let layout = registry_lookup(holder)?;
    for (cf, cty) in layout.fields.iter().filter_map(|(n, t)| match t {
        SymFieldType::Struct(c) if layout.collection_fields.contains(n) => Some((n.clone(), c.clone())),
        _ => None,
    }) {
        let child = quote! { __kid };
        if let Some((a, b, _)) = store_cross_sides(
            &cty, a_type, b_type, over, &child, ancestors, root_name)
        {
            let cfi = syn::Ident::new(&cf, proc_macro2::Span::call_site());
            return Some((a, b, quote! { let Some(__kid) = #item.#cfi.iter().next() }));
        }
    }
    None
}

/// A `Ref` field's target, as a place expression: the declared
/// resolve path indexed by the ref, with a path through another ref
/// resolved the same way.
fn store_ref_access(
    holder: &str,
    field: &str,
    item: &TokenStream2,
    parent: Option<&TokenStream2>,
    depth: usize,
) -> Option<TokenStream2> {
    if depth > 8 { return None; }
    let layout = registry_lookup(holder)?;
    let path = layout.ref_paths.iter().find(|(f, _)| f == field).map(|(_, p)| p.clone())?;
    let fi = syn::Ident::new(field, proc_macro2::Span::call_site());
    let mut parts = path.split('.');
    let head = parts.next()?;
    let rest: Vec<&str> = parts.collect();
    if rest.is_empty() { return None; }
    let rest_idents: Vec<syn::Ident> = rest.iter()
        .map(|s| syn::Ident::new(s, proc_macro2::Span::call_site()))
        .collect();
    if head == "root" {
        return Some(quote! { self.#(#rest_idents).* [#item.#fi] });
    }
    // `parent.nodes`: the collection belongs to the containing instance,
    // which the walk has bound one level up.
    if head == "parent" {
        let p = parent?;
        return Some(quote! { #p.#(#rest_idents).* [#item.#fi] });
    }
    // `pose.features`: resolve `pose` first, then walk the rest.
    let base = store_ref_access(holder, head, item, parent, depth + 1)?;
    Some(quote! { #base.#(#rest_idents).* [#item.#fi] })
}

/// `write_indices` statements for one entity type over `base`, into
/// `out`, and the number of scalars they fill.
fn store_idx_stmts(type_name: &str, base: &TokenStream2, out: &syn::Ident)
    -> (usize, Vec<TokenStream2>)
{
    let mut stmts = Vec::new();
    let mut offset = 0usize;
    for slot in param_slots(type_name) {
        let size = param_slot_size(&slot.sft);
        if size == 0 { continue; }
        let end = offset + size;
        let access = slot_access(base.clone(), &slot.path);
        stmts.push(quote! { #access.write_indices(&mut #out[#offset..#end]); });
        offset = end;
    }
    (offset, stmts)
}

pub fn generate_root_methods(
    root_name: &syn::Ident,
    root_fields: &syn::punctuated::Punctuated<syn::Field, syn::token::Comma>,
    precision: &str,
    custom: bool,
    jacobian: bool,
    fast_atan: bool,
    cost_kahan: bool,
    cost_f64: bool,
    grad_kahan: bool,
    grad_f64: bool,
    wide_sums: bool,
    wide: &str,
    marginalize_hint_fn: &Option<TokenStream2>,
    marginalize_candidates_fn: &Option<TokenStream2>,
    uses_coo: bool,
    par: bool,
    serde: bool,
) -> syn::Result<TokenStream2> {
    let stashed = crate::registry_constraints();
    let drop_wide = wide_is_scalar(precision, wide);
    // The device head (docs/dev/GPU.md, E9 stage 3): the constraints with a
    // device form, and why the root has no device assembly when one lacks it.
    let mut device_constraints: Vec<crate::device::DevConstraint> = Vec::new();
    // the walk groups of the device's constraints of one entity (the cross
    // constraints' are their cross groups)
    let mut device_groups: std::collections::BTreeMap<String, crate::device::DevGroup> = std::collections::BTreeMap::new();
    let mut device_unsupported: Option<String> = None;
    // The keep walks of the guarded constraints (`Keep`), by instance
    // walk: the walk, and per constraint its guard and the cross blocks it
    // writes, each by its store array's name and its place in the walk.
    type KeepMarks = Vec<(TokenStream2, Vec<(String, TokenStream2)>)>;
    let mut keep_groups: std::collections::BTreeMap<String, (InstanceWalk, KeepMarks)> = std::collections::BTreeMap::new();
    // Per cross array, by name: one entry per constraint writing it,
    // whether that constraint marks the blocks it keeps.
    let mut cross_writers: std::collections::HashMap<String, Vec<bool>> = std::collections::HashMap::new();
    let root_var_name = root_name.to_string().to_lowercase();
    let root_var_ident = syn::Ident::new(&root_var_name, proc_macro2::Span::call_site());
    let cast_type: syn::Type = syn::parse_str(precision)
        .map_err(|e| syn::Error::new(proc_macro2::Span::call_site(),
            format!("invalid precision type '{}': {}", precision, e)))?;
    let wide_type: syn::Type = syn::parse_str(wide)?;
    // `wide_sums` (docs/MODEL.md, "Wide sums") widens the sums of an f32
    // root, unless its wide scalar is f32 itself.
    let wide_sums = wide_sums && precision == "f32" && !drop_wide;
    // The gradient stash's policy in the block stores (docs/MODEL.md, "The
    // gradient sum"): `grad_f64` and `wide_sums` widen it on an f32 root,
    // `grad_kahan` compensates its adds.
    let grad_policy: TokenStream2 = match (grad_f64 || wide_sums, grad_kahan) {
        (false, false) => quote! { arael::store::GradPlain },
        (false, true) => quote! { arael::store::GradKahan },
        (true, false) if wide_sums => quote! { arael::store::GradWide<#wide_type> },
        (true, true) if wide_sums => quote! { arael::store::GradWideKahan<#wide_type> },
        (true, false) => quote! { arael::store::GradWide },
        (true, true) => quote! { arael::store::GradWideKahan },
    };
    // The cost accumulator: `cost_f64` widens it to f64 (a no-op on an f64
    // root), `wide_sums` to the root's wide scalar, `cost_kahan` compensates
    // the rounding of every add. Both cost paths, the cost-only sweep and
    // the one fused into the block assembly, use the same declaration and
    // add.
    let acc_type: syn::Type = if wide_sums {
        wide_type.clone()
    } else if cost_f64 {
        syn::parse_quote!(f64)
    } else {
        cast_type.clone()
    };
    // Into the accumulator's scalar and back into the root's: a cast, or
    // the conversions of a software scalar.
    let acc_is_cast = !wide_sums || wide == "f64";
    let to_acc = |x: TokenStream2| -> TokenStream2 {
        if acc_is_cast {
            quote! { (#x as #acc_type) }
        } else {
            quote! { <#acc_type as arael::utils::Wide<#cast_type>>::widen(#x as #cast_type) }
        }
    };
    let from_acc = |x: TokenStream2| -> TokenStream2 {
        if acc_is_cast {
            quote! { (#x as #cast_type) }
        } else {
            quote! { <#acc_type as arael::utils::Wide<#cast_type>>::narrow(#x) }
        }
    };
    let acc_zero = to_acc(quote! { 0.0 });
    let cost_decl: TokenStream2 = if cost_kahan {
        quote! { let mut __cost = #acc_zero; let mut __cost_c = #acc_zero; }
    } else {
        quote! { let mut __cost = #acc_zero; }
    };
    // `term` is already at the accumulator's precision.
    let cost_add = |term: TokenStream2| -> TokenStream2 {
        if cost_kahan {
            quote! { arael::utils::kahan_add(&mut __cost, &mut __cost_c, #term); }
        } else {
            quote! { __cost += #term; }
        }
    };
    // A partial joins the enclosing sum with its remainder: `kahan_add`
    // leaves in `comp` the excess rounded into `sum`, so the partial's
    // value is `sum - comp`, added as two terms. Without the second the
    // remainder of every scope would be dropped at its boundary.
    let cost_merge = |sum: TokenStream2, carry: TokenStream2| -> TokenStream2 {
        if cost_kahan {
            quote! {
                arael::utils::kahan_add(&mut __cost, &mut __cost_c, #sum);
                arael::utils::kahan_add(&mut __cost, &mut __cost_c, -(#carry));
            }
        } else {
            quote! { __cost += #sum; }
        }
    };
    // A scope of the cost sum: the wrapped code sums into a partial of its
    // own, `__cost<n>`, merged once into the enclosing accumulator. Every
    // loop level of a cost sweep and every constraint's sweep is one, so a
    // row's chain of adds is as long as its innermost loop, not the model.
    // The wrapped code's `__cost` is renamed to the partial, so nested
    // scopes read as a declaration before each loop and one merge after it.
    let scope_count = std::cell::Cell::new(0usize);
    let scope = |t: TokenStream2| -> TokenStream2 {
        let n = scope_count.get() + 1;
        scope_count.set(n);
        let part = format!("__cost{n}");
        let part_c = format!("__cost_c{n}");
        let part_id = syn::Ident::new(&part, proc_macro2::Span::call_site());
        let part_c_id = syn::Ident::new(&part_c, proc_macro2::Span::call_site());
        let inner = rename_ident(rename_ident(t, "__cost", &part), "__cost_c", &part_c);
        let decl = if cost_kahan {
            quote! { let mut #part_id = #acc_zero; let mut #part_c_id = #acc_zero; }
        } else {
            quote! { let mut #part_id = #acc_zero; }
        };
        let flush = cost_merge(quote! { #part_id }, quote! { #part_c_id });
        quote! { #decl #inner #flush }
    };
    // A top-level sweep of the cost or the block assembly becomes a
    // method of its own, which is its outermost scope: its adds go to the
    // method's accumulator and come back as the method's result. The
    // inner loop levels are scopes as before.
    let wrap_in_prefix_sweep = |prefix: &[AccessSegment], mutable: bool, inner: TokenStream2| -> TokenStream2 {
        // A mutable walk is a tail walk: nothing cuts it, so it keeps the
        // whole container.
        let r = quote! { __r };
        let range = if mutable { None } else { Some(&r) };
        wrap_in_prefix_ranged(prefix, mutable, inner, Some(&scope), false, range)
    };
    // The iterator a sweep's own loop takes. That loop is the walk's
    // outermost only when no collection level sits above it in the prefix;
    // when one does, the range went there instead.
    let sweep_iter_for = |prefix: &[AccessSegment], mutable: bool| -> TokenStream2 {
        if mutable { quote! { iter_mut() } }
        else if prefix.iter().any(|s| s.collection || s.optional) { quote! { iter() } }
        else { quote! { range_iter(__r.0, __r.1) } }
    };
    // A unit is one slot of a walk's outermost container, so a range is
    // keyed by that container rather than by the walk: several walks can
    // share one (an entity's self-block walk and a constraint walk over the
    // same collection), and they have to be cut alike. The build enumerates
    // by containment path, not by walk, and keys the same way.
    let container_keys: std::cell::RefCell<Vec<String>> = std::cell::RefCell::new(Vec::new());
    let container_id = |prefix: &[AccessSegment], own: &str| -> usize {
        let key = match prefix.iter().find(|s| s.collection || s.optional) {
            Some(seg) => seg.field.clone(),
            None => own.to_string(),
        };
        let mut v = container_keys.borrow_mut();
        match v.iter().position(|k| *k == key) {
            Some(i) => i,
            None => { v.push(key); v.len() - 1 }
        }
    };
    // One entry per walk: which container it is cut by. Split exactly as
    // the walk lists are, merged-then-loops, so the concatenation below
    // lines up entry for entry with them.
    let mut merged_containers: Vec<usize> = Vec::new();
    let mut loop_containers: Vec<usize> = Vec::new();
    // Beside each, what one unit of that container is worth: the instances
    // of this walk under it.
    let mut merged_weights: Vec<TokenStream2> = Vec::new();
    let mut loop_weights: Vec<TokenStream2> = Vec::new();

    // The assembly sweep writes the store, never the model: tiles and
    // gradient stashes through the block arrays, COO entries into the
    // store's own list. So it takes `&self`, which is what a thread can
    // be handed.
    let sweep_self = quote! { &self };
    let sweep_iter = quote! { iter() };
    // The single-instance shapes (the root itself, a direct field, an
    // `Option`) reach their entity through a binding rather than a loop;
    // reading the marker's slot needs only a shared one.
    let sweep_self_ref = quote! { let __self_ref = &*self; };

    // The nested-parent form builds its loops directly rather than through
    // the prefix wrapper, so its outermost one takes the range here. The
    // loops below it stay whole: a range cuts a walk's outermost level and
    // everything under it belongs to the unit.
    let range_it = quote! { range_iter(__r.0, __r.1) };
    let outer_mc = range_it.clone();
    let outer_plain = range_it.clone();

    let mut cost_loops: Vec<TokenStream2> = Vec::new();
    // calc_cost_table twins: the same traversals with each constraint's
    // cost shadowed into a per-label table entry (jacobian roots only).
    let mut ct_loops: Vec<TokenStream2> = Vec::new();
    let mut grad_hessian_loops: Vec<(TokenStream2, SumWrites)> = Vec::new();
    let block_sums = std::cell::RefCell::new(BlockSums::default());
    let mut jacobian_loops: Vec<TokenStream2> = Vec::new();
    let mut set_block_indices_loops: Vec<TokenStream2> = Vec::new();
    // What a split store claims before it sweeps: a place in a self slab
    // for every entity its sweeps write, in the walk that writes it.
    let mut self_claim_walks: Vec<TokenStream2> = Vec::new();

    // Grouping for root-level cross-constraints on the same collection.
    // Merges multiple #[arael(constraint(...))] attributes into one loop per collection.
    struct CrossCollectionGroup {
        rc_ident: syn::Ident,
        // Outer hops from root to the constraint collection `rc_ident`. Empty
        // for a constraint struct directly on the root (PosePair on root);
        // [paths] when the constraint lives in root.paths[k].<rc_ident>.
        prefix: Vec<AccessSegment>,
        a_param_count: usize,
        b_param_count: usize,
        block_ident: syn::Ident,
        // Set for a shared parent-owned CrossBlock (`parent.<field>`
        // primary): (constraint struct name, "Parent.field"). Switches the
        // set_indices emission to wire the parent's block once per parent
        // with a pair-agreement check; the panic message names both.
        parent_cross_desc: Option<(String, String)>,
        // Parent-refs form: the pair comes from the parent's own refs --
        // resolution and wiring hoisted to the parent, no agreement check.
        parent_refs_mode: bool,
        constraint_index_field: Option<syn::Ident>,
        // Shared across all attributes on this struct (recomputed from the first attribute)
        a_idx_stmts: Vec<TokenStream2>,
        b_idx_stmts: Vec<TokenStream2>,
        resolve_stmts: Vec<TokenStream2>,
        // Loop-invariant resolves only (parent-supplied refs) for the
        // once-per-parent wiring of the parent-refs form.
        wiring_resolve_stmts: Vec<TokenStream2>,
        root_var_ident: syn::Ident,
        // Per-attribute entries (with guards baked in, matching SelfBlock pattern)
        cost_entries: Vec<TokenStream2>,
        ct_entries: Vec<TokenStream2>,
        sum_writes: SumWrites,
        gh_entries: Vec<TokenStream2>,
        jac_entries: Vec<TokenStream2>,
    }
    // All four emission group maps are BTreeMaps: their iteration order
    // drives code emission (loop order, __cid assignment, floating-point
    // accumulation order). HashMap's per-instance random state made every
    // rustc invocation emit differently -- non-reproducible builds and
    // last-ulp numeric drift between recompiles.
    let mut cross_groups: std::collections::BTreeMap<String, CrossCollectionGroup> = std::collections::BTreeMap::new();

    // Grouping for the N-ary constraints on the same collection: `coo`
    // and multi-cross (N entities coupled through CrossBlock fields).
    // When `is_multi_cross` holds, the one COO write in the gh loop is
    // replaced by per-pair CrossBlock.add_residual_cross calls (emitted
    // into gh_entries), which reach their tiles through the store and
    // so read no index array.
    struct TripletCollectionGroup {
        rc_ident: syn::Ident,
        /// Outer hops to the constraint collection when it sits below the
        /// root (the mixed parent-cross form); empty for a root collection.
        prefix: Vec<AccessSegment>,
        triplet_param_count: usize,
        constraint_index_field: Option<syn::Ident>,
        triplet_idx_stmts: Vec<TokenStream2>,
        entity_offsets: Vec<u32>,           // cumulative entity span boundaries
        resolve_stmts: Vec<TokenStream2>,
        root_var_ident: syn::Ident,
        cost_entries: Vec<TokenStream2>,
        ct_entries: Vec<TokenStream2>,
        sum_writes: SumWrites,
        gh_entries: Vec<TokenStream2>,
        jac_entries: Vec<TokenStream2>,
        /// What a split store has to claim before it sweeps: the self
        /// blocks of the participants these entries write through refs.
        claim_entries: Vec<TokenStream2>,
        /// The constraint declared its own CrossBlock fields rather than
        /// `coo`. Mixing the two on a struct is rejected.
        is_multi_cross: bool,
    }
    let mut triplet_groups: std::collections::BTreeMap<String, TripletCollectionGroup> = std::collections::BTreeMap::new();

    // Grouping for constraints that iterate the same collection.
    // Merges SelfBlock + nested CrossBlock into a single loop per collection.
    struct CollectionGroup {
        coll_ident: syn::Ident,
        // Outer hops from root down to `coll_ident`'s container. Empty for a
        // collection directly on the root; e.g. [paths] when the entity lives
        // in root.paths[k].<coll_ident>. The emitter wraps the per-entity loop
        // in one loop per prefix segment.
        prefix: Vec<AccessSegment>,
        self_var: syn::Ident,
        a_type_ident: syn::Ident,
        // SelfBlock: index setup + constraint entries
        self_block: Option<SelfBlockInfo>,
        // Data-ref locals (`let t = &self.tags[__item.t];`), emitted at
        // the top of every sweep loop.
        resolve_stmts: Vec<TokenStream2>,
        // Cost/GH/Jacobian entries that go directly in the outer loop (SelfBlock constraints)
        cost_entries: Vec<TokenStream2>,
        ct_entries: Vec<TokenStream2>,
        sum_writes: SumWrites,
        gh_entries: Vec<TokenStream2>,
        jac_entries: Vec<TokenStream2>,
        // Nested CrossBlock: inner loops over frines
        nested_cost_loops: Vec<TokenStream2>,
        nested_ct_loops: Vec<TokenStream2>,
        nested_gh_loops: Vec<TokenStream2>,
        nested_jac_loops: Vec<TokenStream2>,
        /// The collections those inner loops walk. A unit of this group is
        /// worth what hangs below it, and this is what hangs below it.
        nested_colls: Vec<syn::Ident>,
        /// Ancestors whose self block a constraint of this group writes
        /// through `parent.<block>` or `root.<block>` -- a block the item
        /// itself does not hold. A split store claims each in the walk
        /// that writes it.
        ancestor_self_blocks: Vec<AncestorSelfBlock>,
    }
    #[derive(PartialEq)]
    enum AncestorSelfBlock {
        /// The entity holding the group's collection: the walk's container.
        Parent { type_name: String },
        Root,
    }
    struct SelfBlockInfo {
        a_param_count: usize,
        a_idx_stmts: Vec<TokenStream2>,
    }
    let mut collection_groups: std::collections::BTreeMap<String, CollectionGroup> = std::collections::BTreeMap::new();

    // Grouping for SelfBlock constraints that live on a single-instance entity
    // (the root itself, or a direct-composed sub-model field). Keyed by the
    // access path ("self" for RootSelf, "self.<field>" for DirectField).
    // Multiple #[arael(constraint(...))] attributes on the same entity merge
    // into one emitted block per path.
    struct SingleInstanceGroup {
        accessor_read: TokenStream2,
        accessor_write: TokenStream2,
        /// An Option<Entity> location: the accessors yield Option refs and
        /// every emitted block is wrapped in `if let Some(__item) = ...`.
        optional: bool,
        self_var: syn::Ident,
        root_var_ident: syn::Ident,
        a_param_count: usize,
        a_idx_stmts: Vec<TokenStream2>,
        /// The entity's type, so a split store can be told which slab to
        /// give it a place in.
        type_name: String,
        constraint_index_field: Option<syn::Ident>,
        cost_entries: Vec<TokenStream2>,
        ct_entries: Vec<TokenStream2>,
        sum_writes: SumWrites,
        gh_entries: Vec<TokenStream2>,
        jac_entries: Vec<TokenStream2>,
    }
    let mut single_instance_groups: std::collections::BTreeMap<String, SingleInstanceGroup> = std::collections::BTreeMap::new();

    // Collect all types reachable from this root (for multi-root support).
    // Seeded with the root alone: its layout was registered earlier in this
    // same expansion, and every containment form (collections, Option,
    // direct fields, Ref targets) is a Struct/OptionalStruct link there --
    // and layouts are skip-aware by construction (`#[arael(skip)]` fields
    // classify as Skip), so a skipped stash of model types does not leak
    // into the set. (A syntax-side seed used to run here too; it pulled in
    // skipped and non-containment wrapper args, which false-positived the
    // reachable-set checks.)
    let store_ty = syn::Ident::new(&format!("{}Blocks", root_name), proc_macro2::Span::call_site());

    let reachable = {
        let mut set = std::collections::HashSet::new();
        let mut queue = Vec::new();
        queue.push(root_name.to_string());
        while let Some(type_name) = queue.pop() {
            if !set.insert(type_name.clone()) { continue; }
            if let Some(layout) = registry_lookup(&type_name) {
                for (_, sft) in &layout.fields {
                    // OptionalStruct too: a type reachable only through an
                    // Option<T> field used to be invisible here, silently
                    // dropping its constraints.
                    if let SymFieldType::Struct(s) | SymFieldType::OptionalStruct(s) = sft {
                        queue.push(s.clone());
                    }
                }
            }
        }
        set
    };

    // Constraint ids exist for the `constraint_index` fields. The walk
    // that numbers them is one sequence over every group, so it is all
    // or nothing: without a taker there is nothing to number.
    let has_ci = reachable.iter().any(|t| registry_lookup(t)
        .map(|l| l.constraint_index_field.is_some()).unwrap_or(false));
    let cid_bump = if has_ci { quote! { __cid += 1; } } else { quote! {} };

    // The block store's walk: every container that holds blocks, visited
    // once, assigning each block instance its slot in that container's
    // array. One counter per containment path and block field, so a type
    // held in two collections gets one array (and one numbering) each.
    //
    // This is the only walk that numbers blocks. The `set_indices` calls
    // below are emitted per constraint and can reach one entity's block
    // from several of them, which is harmless for indices (idempotent)
    // but would double-count a slot.
    // Ordering guard: every collection element type in the root's fields
    // must have a registered layout by the time the root expands. Macro
    // expansion is file-order top-down, so a #[arael::model] struct
    // defined AFTER the root (or in another crate: the registry is
    // per-rustc-process) is invisible -- its constraints would be
    // silently dropped. Collection elements must implement Model, so a
    // missing layout here is always an error, never an external type.
    {
        let root_fields_ordered: syn::FieldsNamed = syn::parse2(quote! { { #root_fields } })?;
        // The registry and the emitted access paths key entities by BARE
        // type name, so one root cannot hold two instantiations of the
        // same generic entity (`Vec<Pose<f32>>` next to `Vec<Pose<f64>>`)
        // -- nor two spellings of one instantiation. name -> full spelling.
        let mut spellings: std::collections::HashMap<String, String> =
            std::collections::HashMap::new();
        let mut check_spelling = |field: &syn::Field, name: &str, ty: &syn::Type|
            -> syn::Result<()> {
            let spelled = quote! { #ty }.to_string()
                .replace(" < ", "<").replace(" > ", ">").replace(" >", ">");
            match spellings.get(name) {
                Some(prev) if *prev != spelled => Err(syn::Error::new_spanned(field,
                    format!("root holds `{}` both as `{}` and `{}` -- entities are \
                             resolved by bare type name, so a root must spell every \
                             use of `{}` identically (one instantiation per root)",
                            name, prev, spelled, name))),
                _ => {
                    spellings.insert(name.to_string(), spelled);
                    Ok(())
                }
            }
        };
        for field in &root_fields_ordered.named {
            if field_is_skipped(field) { continue; }
            if let syn::Type::Path(tp) = &field.ty
                && let Some(seg) = tp.path.segments.last() {
                    if matches!(seg.ident.to_string().as_str(), "Vec" | "Deque" | "Arena")
                        && let syn::PathArguments::AngleBracketed(args) = &seg.arguments
                        && let Some(syn::GenericArgument::Type(inner)) = args.args.first()
                        && let Ok(name) = type_ident_name(inner) {
                            if registry_lookup(&name).is_none() {
                                if let Some(reason) = crate::registry_excluded_reason(&name) {
                                    return Err(syn::Error::new_spanned(field,
                                        format!("collection element type `{}` was not exported by its \
                                                 defining crate: {}", name, reason)));
                                }
                                return Err(syn::Error::new_spanned(field,
                                    format!("collection element type `{}` has no registered #[arael::model] \
                                             layout: define it (or import its crate's arael_import! bundle) \
                                             BEFORE the root struct -- macro expansion is top-down file \
                                             order within one crate", name)));
                            }
                            check_spelling(field, &name, inner)?;
                    } else {
                        // Direct struct-typed field of a registered entity.
                        let name = seg.ident.to_string();
                        if registry_lookup(&name).is_some() {
                            check_spelling(field, &name, &field.ty)?;
                        }
                    }
                }
        }
    }

    // Block precision must match the root's solve precision -- storage /
    // Param precision is free (the walks cast at the boundary). Checked
    // across every reachable type so the mismatch names the struct and
    // block field instead of surfacing as an E0308 inside generated code.
    // A "generic" block precision resolves per instantiation: the holder's
    // recorded element spelling (`Vec<G<f32>>`) carries it.
    {
        let mut sorted: Vec<&String> = reachable.iter().collect();
        sorted.sort();
        for tn in sorted {
            let Some(layout) = registry_lookup(tn) else { continue };
            if let Some((bfield, bp)) = &layout.block_precision
                && bp != "generic" && bp != precision {
                    return Err(syn::Error::new(root_name.span(), format!(
                        "`{}` declares block `{}` at {}, but root `{}` solves at {} -- \
                         block precision must match the root; storage/Param precision \
                         may differ (casts happen at the boundary)",
                        tn, bfield, bp, root_name, precision)));
                }
            for (hfield, elem, fl) in &layout.inst_precisions {
                if fl != precision && reachable.contains(elem)
                    && registry_lookup(elem).and_then(|l| l.block_precision)
                        .is_some_and(|(_, p)| p == "generic") {
                    return Err(syn::Error::new(root_name.span(), format!(
                        "`{}.{}` instantiates generic model `{}` at {}, but root `{}` \
                         solves at {} -- the instantiation sets the block precision, \
                         which must match the root",
                        tn, hfield, elem, fl, root_name, precision)));
                }
            }
        }
    }

    // JSON model sidecar for interface generators (docs/SIDECAR.md),
    // emitted here because the registry and the reachable set are
    // complete for this root. Env-gated: `cargo arael export` sets the
    // variable; manual use is `ARAEL_SIDECAR_DIR=out cargo build`.
    if let Ok(dir) = std::env::var("ARAEL_SIDECAR_DIR") {
        let mut sorted: Vec<String> = reachable.iter().cloned().collect();
        sorted.sort();
        crate::sidecar::emit(&dir, &root_name.to_string(), precision, jacobian, serde, &sorted)
            .map_err(|e| syn::Error::new(root_name.span(),
                format!("arael sidecar: {}", e)))?;
    }

    // Count constraint attributes per struct (for default label naming).
    let mut attr_count_per_struct: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    for sc in &stashed {
        if !reachable.contains(&sc.struct_name) { continue; }
        *attr_count_per_struct.entry(sc.struct_name.clone()).or_insert(0) += 1;
    }
    let mut attr_idx_per_struct: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    // (parent type, field) pairs claimed by a `parent.<crossblock>`
    // primary; the post-loop check rejects declared-but-unclaimed shared
    // cross blocks (they would sit inert, looking like wired accumulators).
    let mut claimed_parent_blocks: std::collections::HashSet<(String, String)> =
        std::collections::HashSet::new();
    let mut grouping_fields = std::collections::HashSet::new();

    for sc in &stashed {
        // Skip constraints for types not reachable from this root
        if !reachable.contains(&sc.struct_name) { continue; }
        // Determine this attribute's index within the struct (for default label).
        let this_idx = {
            let slot = attr_idx_per_struct.entry(sc.struct_name.clone()).or_insert(0);
            let idx = *slot;
            *slot += 1;
            idx
        };
        let total_attrs = *attr_count_per_struct.get(&sc.struct_name).unwrap_or(&1);
        // Re-parse constraint
        let attr_ts: proc_macro2::TokenStream = sc.attr_tokens.parse()
            .map_err(|e| syn::Error::new(proc_macro2::Span::call_site(),
                format!("failed to re-parse constraint for {}: {}", sc.struct_name, e)))?;
        let attr_tokens: Vec<proc_macro2::TokenTree> = attr_ts.into_iter().collect();
        let err_ident = syn::Ident::new(&sc.struct_name, proc_macro2::Span::call_site());

        let constraint = match &attr_tokens[0] {
            proc_macro2::TokenTree::Ident(id) if *id == "constraint" => {
                if let Some(proc_macro2::TokenTree::Group(g)) = attr_tokens.get(1) {
                    // The stash string round trip loses the original
                    // spans, so errors would point at the root attribute.
                    // Prefix the message with the constraint's recorded
                    // source location instead.
                    parse_constraint_inner_impl(
                        &g.stream().into_iter().collect::<Vec<_>>(), &err_ident)
                        .map_err(|e| syn::Error::new(e.span(),
                            format!("{}:{}: {}", sc.attr_file, sc.attr_line, e)))?
                } else { None }
            }
            _ => None,
        };
        let mut constraint = match constraint { Some(c) => c, None => continue };
        // In a constraint body `self` names the constraint itself, matching the
        // guard. Rewrite `self.x` -> `<struct_lower>.x` (the constraint's own
        // entity) so the existing name-based resolution handles it uniformly.
        rewrite_body_self(&mut constraint.body_stmts, &sc.struct_name.to_lowercase());

        // Compute the JacobianRow label for this constraint attribute:
        // - If user provided `name = "..."`, use it verbatim
        // - Otherwise use the struct name, suffixed with ":<idx>" if multi-attribute
        let label_str: String = if let Some(ref n) = constraint.name {
            n.clone()
        } else if total_attrs <= 1 {
            sc.struct_name.clone()
        } else {
            format!("{}:{}", sc.struct_name, this_idx)
        };
        let label_literal = syn::LitStr::new(&label_str, proc_macro2::Span::call_site());

        // Re-parse fields
        let fields_ts: proc_macro2::TokenStream = sc.fields_tokens.parse()
            .map_err(|e| syn::Error::new(proc_macro2::Span::call_site(),
                format!("failed to re-parse fields for {}: {}", sc.struct_name, e)))?;
        let fields: syn::FieldsNamed = syn::parse2(quote! { { #fields_ts } })?;
        let struct_ident = syn::Ident::new(&sc.struct_name, proc_macro2::Span::call_site());

        // Generate the debug constraints() function (only once per struct,
        // skip for constraints that use _value bindings since Sym can't represent them)
        let _has_value_refs = constraint.body_stmts.iter().any(|s| {
            format!("{}", quote! { #s }).contains("_value")
        });
        // Skip debug constraints() function for now (it has hardcoded root type)
        // TODO: pass root_name to generate_constraint_impl

        // Now generate the traversal code for root methods
        //
        // `root.<field>` as the PRIMARY block: the constraint writes the
        // ROOT's own SelfBlock<Self> -- the "shared parameter set, many
        // observations" shape, where the entity supplies only data and every
        // param lives on the root. Validated here, before the dotted-path
        // check treats `root` as a Ref field name.
        let root_self_primary: Option<syn::Ident> = if let Some(rest) =
            constraint.primary_block_field().strip_prefix("root.")
        {
            let rest = rest.to_string();
            let root_field = root_fields.iter().find(|f|
                f.ident.as_ref().map(|i| i.to_string()) == Some(rest.clone()))
                .ok_or_else(|| syn::Error::new(proc_macro2::Span::call_site(),
                    format!("{}:{}: constraint names `root.{}` but root `{}` has no field `{}`",
                        sc.attr_file, sc.attr_line, rest, root_name, rest)))?;
            let seg_name = if let syn::Type::Path(tp) = &root_field.ty {
                tp.path.segments.last().map(|s| s.ident.to_string()).unwrap_or_default()
            } else { String::new() };
            match seg_name.as_str() {
                "SelfBlock" | "VarSelfBlock" => {
                    let (a, b) = extract_block_type_args(&root_field.ty)?;
                    if a != root_name.to_string() || b.is_some() {
                        return Err(syn::Error::new(proc_macro2::Span::call_site(),
                            format!("{}:{}: `root.{}` must be the root's `SelfBlock<Self>`, \
                                     found `{}<{}>`",
                                sc.attr_file, sc.attr_line, rest, seg_name, a)));
                    }
                }
                _ => {
                    return Err(syn::Error::new(proc_macro2::Span::call_site(),
                        format!("{}:{}: a `root.<field>` primary block must name the \
                                 root's `SelfBlock<Self>` field; `root.{}` is not one",
                            sc.attr_file, sc.attr_line, rest)));
                }
            }
            // The constraint may touch ONLY root params: the entity's own
            // params would form (entity, root) cross pairs this block cannot
            // hold, and dropping them is never acceptable.
            let entity_has_params = registry_lookup(&sc.struct_name)
                .map(|l| !l.param_fields.is_empty()).unwrap_or(false);
            if entity_has_params {
                return Err(syn::Error::new(proc_macro2::Span::call_site(),
                    format!("{}:{}: `{}` has its own Param fields, so a `root.{}` \
                             constraint would drop the (entity, root) cross pairs -- \
                             declare a `SelfBlock<{}>` on `{}` and write \
                             `constraint([<self_block>, coo], ...)`",
                        sc.attr_file, sc.attr_line, sc.struct_name, rest,
                        sc.struct_name, sc.struct_name)));
            }
            Some(syn::Ident::new(&rest, proc_macro2::Span::call_site()))
        } else { None };

        // `parent.<field>` primary -- the field on the containing parent
        // selects the form.
        // `parent.<selfblock>`: the data-only entity is contained in a
        // parameter-bearing entity (any depth below the root) and writes
        // into THAT entity's SelfBlock -- the non-root analog of
        // `root.<selfblock>`. (field ident, parent type name).
        // `parent.<crossblock>`: a CrossBlock on the containing parent,
        // shared by every constraint instance the parent holds. With own
        // Ref fields on the constraint, every instance must reference the
        // same (A, B) pair -- checked at wiring time. With NO own Ref
        // fields, the parent's ref fields fill the slots (bodies read
        // `parent.<ref>.<field>`), resolved once per parent.
        // The mixed parent-cross form (own CrossBlocks plus parent-owned
        // ones in one bracketed list) is recognized first; it supersedes
        // the single-block `parent.` primary for lists of two or more.
        // The parent-ref form: own CrossBlocks only, one of them naming an
        // entity no own ref supplies -- the parent's ref or the entity two
        // levels up fills it. The same detector recognizes it, with no
        // parent-owned entries.
        let parent_ref_form = !constraint.block_fields.is_empty()
            && constraint.block_fields.iter().all(|bf| !bf.contains('.'))
            && {
                let root = root_name.to_string();
                let own_ref_types: Vec<String> = fields.named.iter()
                    .filter_map(|f| extract_wrapper_inner(&f.ty, "Ref")
                        .map(|(_, t)| t.to_string()))
                    .filter(|t| !is_data_ref_target(t))
                    .collect();
                constraint.block_fields.iter().any(|bf| {
                    fields.named.iter()
                        .find(|f| f.ident.as_ref().is_some_and(|i| i == bf.as_str()))
                        .and_then(|f| extract_block_type_args(&f.ty).ok())
                        .is_some_and(|(a, b)| b.is_some_and(|b| {
                            [a, b].iter().any(|t| *t != root && !own_ref_types.contains(t))
                        }))
                })
            };
        let mixed: Option<MixedParent> = if (constraint.block_fields.len() >= 2
            && constraint.block_fields.iter().any(|bf| bf.starts_with("parent.")))
            || parent_ref_form
        {
            let loc = format!("{}:{}", sc.attr_file, sc.attr_line);
            detect_mixed_parent(&sc.struct_name, &loc, &constraint, &fields,
                &root_name.to_string())?
        } else { None };
        if let Some(mx) = &mixed {
            for (field, _, _, _) in &mx.blocks {
                claimed_parent_blocks.insert((mx.parent_type.clone(), field.to_string()));
            }
        }
        let mut parent_self_primary: Option<(syn::Ident, String)> = None;
        let mut parent_cross: Option<ParentCross> = None;
        if mixed.is_none()
            && let Some(rest) = constraint.primary_block_field().strip_prefix("parent.") {
            let rest = rest.to_string();
            let parent_type = find_containing_parent(&root_name.to_string(), &sc.struct_name)
                .ok_or_else(|| syn::Error::new(proc_macro2::Span::call_site(),
                    format!("{}:{}: `parent.{}`: no registered struct contains `{}`",
                        sc.attr_file, sc.attr_line, rest, sc.struct_name)))?;
            if parent_type == root_name.to_string() {
                return Err(syn::Error::new(proc_macro2::Span::call_site(),
                    format!("{}:{}: `{}`'s containing parent is the root -- use \
                             `constraint(root.{}, ...)`",
                        sc.attr_file, sc.attr_line, sc.struct_name, rest)));
            }
            let playout = registry_lookup(&parent_type)
                .ok_or_else(|| syn::Error::new(proc_macro2::Span::call_site(),
                    format!("{}:{}: parent type `{}` not in registry",
                        sc.attr_file, sc.attr_line, parent_type)))?;
            let entity_has_params = registry_lookup(&sc.struct_name)
                .map(|l| !l.param_fields.is_empty()).unwrap_or(false);
            if playout.self_block_field.as_deref() == Some(rest.as_str()) {
                // The constraint may touch ONLY parent params: the entity's own
                // params would form (entity, parent) cross pairs this block
                // cannot hold, and dropping them is never acceptable.
                if entity_has_params {
                    return Err(syn::Error::new(proc_macro2::Span::call_site(),
                        format!("{}:{}: `{}` has its own Param fields, so a `parent.{}` \
                                 constraint would drop the (entity, parent) cross pairs -- \
                                 declare a `SelfBlock<{}>` on `{}` and write \
                                 `constraint([<self_block>, coo], ...)`",
                            sc.attr_file, sc.attr_line, sc.struct_name, rest,
                            sc.struct_name, sc.struct_name)));
                }
                parent_self_primary = Some((
                    syn::Ident::new(&rest, proc_macro2::Span::call_site()), parent_type));
            } else if let Some(crate::CrossField { a: ca, b: cb, over: cross_over, .. }) =
                playout.cross_block_fields.iter().find(|f| f.name == rest).cloned()
            {
                if constraint.block_fields.len() != 1 {
                    return Err(syn::Error::new(proc_macro2::Span::call_site(),
                        format!("{}:{}: a `parent.<crossblock>` primary allows no further \
                                 block fields -- {} block fields given",
                            sc.attr_file, sc.attr_line, constraint.block_fields.len())));
                }
                if entity_has_params {
                    return Err(syn::Error::new(proc_macro2::Span::call_site(),
                        format!("{}:{}: `{}` has its own Param fields, so a `parent.{}` \
                                 cross constraint would drop their cross pairs against the \
                                 referenced entities -- declare a `SelfBlock<{}>` on `{}` \
                                 and use local blocks instead",
                            sc.attr_file, sc.attr_line, sc.struct_name, rest,
                            sc.struct_name, sc.struct_name)));
                }
                // Param-bearing own refs only: refs to param-less types
                // are data refs (pure reads, no block slot to fill), so
                // they neither pick the form nor enter the slot check.
                let ref_types: Vec<String> = fields.named.iter()
                    .filter_map(|f| extract_wrapper_inner(&f.ty, "Ref")
                        .map(|(_, id)| id.to_string()))
                    .filter(|t| !is_data_ref_target(t))
                    .collect();
                let parent_refs: Option<(String, String)> = if ref_types.is_empty() {
                    // No own refs: the parent's ref fields fill the slots.
                    if !playout.param_fields.is_empty() {
                        return Err(syn::Error::new(proc_macro2::Span::call_site(),
                            format!("{}:{}: `parent.{}`: `{}` has its own Param fields -- \
                                     the parent of a shared CrossBlock is a plain container; \
                                     couple parent params through `parent.<selfblock>` or \
                                     `[hb, coo]` instead",
                                sc.attr_file, sc.attr_line, rest, parent_type)));
                    }
                    // The parent's Ref fields in declaration order, with types.
                    let prefs: Vec<(String, String)> = playout.ref_paths.iter()
                        .filter_map(|(rf, _)| {
                            playout.fields.iter().find(|(fname, _)| fname == rf)
                                .and_then(|(_, sft)| match sft {
                                    SymFieldType::Struct(t) => Some((rf.clone(), t.clone())),
                                    _ => None,
                                })
                        }).collect();
                    let listing = || prefs.iter().map(|(n, t)| format!("{}: Ref<{}>", n, t))
                        .collect::<Vec<_>>().join(", ");
                    let chosen: (String, String) = if let Some((ra, rb)) = &cross_over {
                        for (rn, want) in [(ra, &ca), (rb, &cb)] {
                            match prefs.iter().find(|(n, _)| n == rn) {
                                None => return Err(syn::Error::new(proc_macro2::Span::call_site(),
                                    format!("{}:{}: `cross = ({}, {})` on `{}.{}`: `{}` is \
                                             not a Ref field of `{}` (which has {})",
                                        sc.attr_file, sc.attr_line, ra, rb, parent_type,
                                        rest, rn, parent_type, listing()))),
                                Some((_, t)) if t != want =>
                                    return Err(syn::Error::new(proc_macro2::Span::call_site(),
                                    format!("{}:{}: `cross = ({}, {})` on `{}.{}`: `{}` is \
                                             `Ref<{}>` but the slot needs `Ref<{}>`",
                                        sc.attr_file, sc.attr_line, ra, rb, parent_type,
                                        rest, rn, t, want))),
                                _ => {}
                            }
                        }
                        if ra == rb {
                            return Err(syn::Error::new(proc_macro2::Span::call_site(),
                                format!("{}:{}: `cross = ({}, {})` aliases both slots to one \
                                         parent ref -- aliased slots need the own-refs form \
                                         (Ref fields on `{}`)",
                                    sc.attr_file, sc.attr_line, ra, rb, sc.struct_name)));
                        }
                        (ra.clone(), rb.clone())
                    } else if ca == cb {
                        let c: Vec<&String> = prefs.iter()
                            .filter(|(_, t)| *t == ca).map(|(n, _)| n).collect();
                        if c.len() != 2 {
                            return Err(syn::Error::new(proc_macro2::Span::call_site(),
                                format!("{}:{}: `parent.{}` is a `CrossBlock<{}, {}>` and `{}` \
                                         declares no Ref fields -- `{}` must declare exactly \
                                         two `Ref<{}>` fields to fill the slots (it has {}); \
                                         with more, pick two via `#[arael(cross = (a, b))]` \
                                         on the block field",
                                    sc.attr_file, sc.attr_line, rest, ca, cb, sc.struct_name,
                                    parent_type, ca, listing())));
                        }
                        (c[0].clone(), c[1].clone())
                    } else {
                        let a_c: Vec<&String> = prefs.iter()
                            .filter(|(_, t)| *t == ca).map(|(n, _)| n).collect();
                        let b_c: Vec<&String> = prefs.iter()
                            .filter(|(_, t)| *t == cb).map(|(n, _)| n).collect();
                        if a_c.len() != 1 || b_c.len() != 1 {
                            return Err(syn::Error::new(proc_macro2::Span::call_site(),
                                format!("{}:{}: `parent.{}` is a `CrossBlock<{}, {}>` and `{}` \
                                         declares no Ref fields -- `{}` must supply exactly \
                                         one `Ref<{}>` and one `Ref<{}>` (it has {}); \
                                         disambiguate via `#[arael(cross = (a, b))]` on the \
                                         block field",
                                    sc.attr_file, sc.attr_line, rest, ca, cb, sc.struct_name,
                                    parent_type, ca, cb, listing())));
                        }
                        (a_c[0].clone(), b_c[0].clone())
                    };
                    // The chosen refs must target root collections: the
                    // hoisted resolve indexes `self.<coll>` directly.
                    for rn in [&chosen.0, &chosen.1] {
                        let rp = &playout.ref_paths.iter()
                            .find(|(n, _)| *n == **rn).unwrap().1;
                        if !rp.starts_with("root.") {
                            return Err(syn::Error::new(proc_macro2::Span::call_site(),
                                format!("{}:{}: `{}.{}` resolves through `{}` -- parent refs \
                                         filling a shared CrossBlock must target a root \
                                         collection (`ref = root.<coll>`)",
                                    sc.attr_file, sc.attr_line, parent_type, rn, rp)));
                        }
                    }
                    Some(chosen)
                } else {
                    // Own refs, in declaration order, must be exactly
                    // [Ref<A>, Ref<B>] of the parent's CrossBlock<A, B>.
                    if ref_types != [ca.clone(), cb.clone()] {
                        return Err(syn::Error::new(proc_macro2::Span::call_site(),
                            format!("{}:{}: `parent.{}` is a `CrossBlock<{}, {}>` on `{}` -- \
                                     `{}` must declare exactly two Ref fields, [Ref<{}>, Ref<{}>] \
                                     in declaration order; found [{}]",
                                sc.attr_file, sc.attr_line, rest, ca, cb, parent_type,
                                sc.struct_name, ca, cb, ref_types.join(", "))));
                    }
                    None
                };
                claimed_parent_blocks.insert((parent_type.clone(), rest.clone()));
                parent_cross = Some(ParentCross {
                    field: syn::Ident::new(&rest, proc_macro2::Span::call_site()),
                    parent_type, a_type: ca, b_type: cb, parent_refs,
                });
            } else {
                let mut have: Vec<String> = Vec::new();
                if let Some(sb) = &playout.self_block_field {
                    have.push(format!("SelfBlock `{}`", sb));
                }
                for f in &playout.cross_block_fields {
                    have.push(format!("{} `{}`", f.spelled(), f.name));
                }
                let have = if have.is_empty() { "no block fields".to_string() }
                    else { have.join(", ") };
                return Err(syn::Error::new(proc_macro2::Span::call_site(),
                    format!("{}:{}: `parent.{}` does not name a block field of the \
                             containing parent `{}` -- it has {}",
                        sc.attr_file, sc.attr_line, rest, parent_type, have)));
            }
        }

        // `coo` is the keyword for the solve's COO list, so a block field
        // of that name could never be named in a constraint.
        if let Some(f) = fields.named.iter().find(|f|
            f.ident.as_ref().is_some_and(|i| i == "coo"))
            && extract_block_type_args(&f.ty).is_ok()
        {
            return Err(syn::Error::new_spanned(f,
                format!("{}:{}: `coo` is reserved: it names the solve's COO list in a \
                         constraint, so a block field cannot be called that",
                    sc.attr_file, sc.attr_line)));
        }

        // Check if block_field is a dotted path (remote block, e.g. pose.hb_pose)
        let is_remote_block = constraint.primary_block_field().contains('.')
            && root_self_primary.is_none() && parent_self_primary.is_none()
            && parent_cross.is_none() && mixed.is_none();

        let (a_type, b_type, remote_block_info) = if root_self_primary.is_some()
            || parent_self_primary.is_some() {
            // Iterate the entity's containment; every param is the root's
            // (or the containing parent's), so there is no local block and
            // no remote Ref target.
            (sc.struct_name.clone(), None, None)
        } else if let Some(mx) = &mixed {
            // Mixed parent-cross: the first entry's CrossBlock<A, B>, own
            // or parent-owned, fills the legacy a/b pair; routing works
            // per block over the whole entity list.
            let first = constraint.primary_block_field();
            if let Some(rest) = first.strip_prefix("parent.") {
                let (_, a, b, _) = mx.blocks.iter().find(|(n, _, _, _)| n == rest)
                    .expect("parent block validated by detect_mixed_parent");
                (a.clone(), Some(b.clone()), None)
            } else {
                let f = fields.named.iter()
                    .find(|f| f.ident.as_ref().is_some_and(|i| i == first))
                    .expect("own block validated by detect_mixed_parent");
                let (a, b) = extract_block_type_args(&f.ty)?;
                (a, b, None)
            }
        } else if let Some(pc) = &parent_cross {
            // Shared parent CrossBlock: entity types from the parent's
            // block declaration (the refs were validated to match it).
            (pc.a_type.clone(), Some(pc.b_type.clone()), None)
        } else if is_remote_block {
            // Remote block: e.g. "pose.hb_pose" means the block lives on a Ref<Pose>'s field
            let parts: Vec<&str> = constraint.primary_block_field().split('.').collect();
            let ref_field_name = parts[0];
            let target_block_field = parts[1];

            // Find the Ref<T> field on the constraint struct to get target type
            let ref_field = fields.named.iter().find(|f|
                f.ident.as_ref().map(|i| i.to_string()) == Some(ref_field_name.to_string())
            ).ok_or_else(|| syn::Error::new(proc_macro2::Span::call_site(),
                format!("remote block field '{}' not found on {}", ref_field_name, sc.struct_name)))?;
            let (_, ref_type_ident) = extract_wrapper_inner(&ref_field.ty, "Ref")
                .ok_or_else(|| syn::Error::new(proc_macro2::Span::call_site(),
                    format!("field '{}' is not a Ref<T>", ref_field_name)))?;
            let target_type = ref_type_ident.to_string();

            // Find the parent struct that contains this constraint struct.
            // The CURRENT root wins when it holds the collection directly
            // (root-level observations): the global scan is alphabetical
            // and another root holding the same collection would hijack
            // the resolution.
            let parent_type = find_containing_parent(&root_name.to_string(), &sc.struct_name)
                .ok_or_else(|| syn::Error::new(proc_macro2::Span::call_site(),
                    format!("cannot find parent struct containing {}", sc.struct_name)))?;

            (parent_type, None, Some((ref_field_name.to_string(), target_block_field.to_string(), target_type)))
        } else if constraint.primary_block_field() == "coo" {
            // `constraint(coo, {...})`: the N-ary form. The participants
            // are the constraint's `Ref` fields, their diagonals go to
            // their own self blocks and the cross pairs to the store's COO
            // list. Nothing is declared on the struct.
            ("__triplet__".to_string(), None, None)
        } else {
            // Local block field on this struct
            let block_field_obj = fields.named.iter().find(|f|
                f.ident.as_ref().map(|i| i.to_string()) == Some(constraint.primary_block_field().to_string())
            );
            let Some(_) = block_field_obj else {
                return Err(syn::Error::new(proc_macro2::Span::call_site(),
                    format!("{}:{}: constraint names block field `{}` but `{}` has no such \
                             field -- the constraint would be silently dropped",
                        sc.attr_file, sc.attr_line,
                        constraint.primary_block_field(), sc.struct_name)));
            };
            let (a, b) = extract_block_type_args(&block_field_obj.unwrap().ty)?;
            (a, b, None)
        };

        let parent_name = constraint.parent_name.clone()
            .unwrap_or_else(|| a_type.to_lowercase());
        let a_type_ident = syn::Ident::new(&a_type, proc_macro2::Span::call_site());

        let is_self_block = b_type.is_none() && !is_remote_block && a_type != "__triplet__";
        let is_triplet = a_type == "__triplet__";

        // Multi-cross: constraint declares multiple block fields. Valid
        // only when the non-remote block fields are all CrossBlock (mixing
        // `coo` into a multi-block list is out of scope). Overrides
        // the primary-block-driven flags: in multi-cross mode, cross pairs
        // are routed per-block, not to a single CrossBlock or the COO
        // list. The entity-span setup (__all_idx +
        // triplet_entities) is shared with is_triplet. Multi-cross may
        // coexist with is_remote_block when the *primary* block is a
        // dotted-path remote reference (e.g. `pose.hb_pose`) and the
        // additional block fields are local CrossBlocks.
        let is_multi_cross = (constraint.block_fields.len() > 1 || mixed.is_some())
            && !is_self_block && !is_triplet;

        // Does any declared local CrossBlock field reference the root
        // type? If so, root joins the constraint's entity list as an
        // implicit participant (no Ref<T> field needed; root accessed
        // via `&*__self_ref` / `&mut *self`).
        let root_type_str = root_name.to_string();
        let has_root_entity = is_multi_cross && constraint.block_fields.iter().any(|bf| {
            if bf.contains('.') { return false; }
            let Some(field) = fields.named.iter().find(|f|
                f.ident.as_ref().map(|i| i.to_string()) == Some(bf.clone())) else { return false; };
            let Ok((a, b_opt)) = extract_block_type_args(&field.ty) else { return false; };
            a == root_type_str || b_opt.as_deref() == Some(root_type_str.as_str())
        });

        // Self-primary + `coo` secondary:
        //   #[arael(constraint([<local_self_block>, coo], {...}))]
        // The entity has its own params, the cross pairs go to the store's
        // COO list, and the co-entity is whichever of the root or the
        // containing parent the body reads PARAMS of -- reading both is
        // an error.
        let coo_join = if is_self_block {
            coo_secondary_join(&constraint, &sc.struct_name, &root_type_str)
        } else { None };
        let coo_parent: Option<String> = coo_join.as_ref().and_then(|(_, _, p)| p.clone());
        let (coo_joins_root, coo_joins_parent) = if let Some((reads_root, reads_parent, _)) = coo_join {
            match (reads_root, reads_parent) {
                (true, true) => return Err(syn::Error::new(proc_macro2::Span::call_site(),
                    format!("{}:{}: `coo` couples this entity to one co-entity, but the \
                             body reads params of both the root `{}` and the containing \
                             parent `{}`",
                        sc.attr_file, sc.attr_line, root_name,
                        coo_parent.clone().unwrap_or_default()))),
                (false, false) => return Err(syn::Error::new(proc_macro2::Span::call_site(),
                    format!("{}:{}: `coo` has no cross pairs to hold -- the body reads no \
                             params of the root `{}`{}. Name the self block alone.",
                        sc.attr_file, sc.attr_line, root_name,
                        coo_parent.as_ref().map(|p| format!(" or of the containing parent `{}`", p))
                            .unwrap_or_default()))),
                (r, _) => (r, !r),
            }
        } else { (false, false) };
        let coo_ident = || syn::Ident::new("coo", proc_macro2::Span::call_site());

        // `[hb, coo]` joined to the root: the body touches both self
        // params and root params; diagonal writes land on each entity's
        // SelfBlock<Self>, cross pairs go to the COO list. Self is treated
        // like an implicit entity -- parallel to `has_root_entity` for
        // CrossBlock-backed multi-cross, but with COO storage and no
        // per-pair routing.
        let root_triplet_field: Option<syn::Ident> =
            if coo_joins_root { Some(coo_ident()) } else { None };
        let is_root_triplet_self = root_triplet_field.is_some();
        // A `root.`-prefixed secondary that did not resolve above would
        // otherwise fall through to codegen and die as an E0308 far from
        // the attribute.
        if is_self_block && !is_root_triplet_self
            && let Some(rest) = constraint.block_fields.iter().skip(1)
                .find_map(|bf| bf.strip_prefix("root.")) {
            return Err(syn::Error::new(proc_macro2::Span::call_site(),
                format!("{}:{}: `root.{}` is not a block a constraint can name here -- \
                         the (entity, root) cross pairs go to COO: write \
                         `constraint([{}, coo], ...)` and read the root's params in \
                         the body",
                    sc.attr_file, sc.attr_line, rest,
                    constraint.primary_block_field())));
        }

        // `[hb, coo]` joined to the containing parent: the entity has
        // its own params (SelfBlock primary), the coupled co-entity is
        // the CONTAINING parent, and the (entity, parent) cross pairs go
        // to the COO list. (field ident, parent type name.)
        let parent_triplet: Option<(syn::Ident, String)> = if coo_joins_parent {
            Some((coo_ident(), coo_parent.clone().unwrap_or_default()))
        } else if is_self_block && parent_self_primary.is_none() && mixed.is_none() {
            constraint.block_fields.iter().skip(1)
                .filter_map(|bf| bf.strip_prefix("parent."))
                .next()
                .map(|rest| -> syn::Result<(syn::Ident, String)> {
                    let parent_type = find_containing_parent(&root_name.to_string(), &sc.struct_name)
                        .ok_or_else(|| syn::Error::new(proc_macro2::Span::call_site(),
                            format!("{}:{}: `parent.{}`: no registered struct contains `{}`",
                                sc.attr_file, sc.attr_line, rest, sc.struct_name)))?;
                    if parent_type == root_name.to_string() {
                        return Err(syn::Error::new(proc_macro2::Span::call_site(),
                            format!("{}:{}: `{}`'s containing parent is the root -- write \
                                     `constraint([{}, coo], ...)` and read the root's \
                                     params in the body",
                                sc.attr_file, sc.attr_line, sc.struct_name,
                                constraint.primary_block_field())));
                    }
                    let playout = registry_lookup(&parent_type)
                        .ok_or_else(|| syn::Error::new(proc_macro2::Span::call_site(),
                            format!("{}:{}: parent type `{}` not in registry",
                                sc.attr_file, sc.attr_line, parent_type)))?;
                    let _ = &playout;
                    // A `parent.` secondary names nothing: the (entity,
                    // parent) pairs go to COO, and which co-entity they
                    // couple comes from the params the body reads.
                    Err(syn::Error::new(proc_macro2::Span::call_site(),
                        format!("{}:{}: `parent.{}` is not a block a constraint can name \
                                 here -- the (entity, parent) cross pairs go to COO: write \
                                 `constraint([{}, coo], ...)` and read the parent's params \
                                 in the body",
                            sc.attr_file, sc.attr_line, rest,
                            constraint.primary_block_field())))
                })
                .transpose()?
        } else { None };

        // For SelfBlock: the struct itself is in a root collection
        // For CrossBlock: find parent collection + frines field
        let self_var_name = if is_self_block {
            a_type.to_lowercase()
        } else {
            parent_name.clone()
        };

        // Resolve where the constrained entity lives on the root — a Vec/Deque/Arena
        // collection, a plain struct-typed field (direct composition), or the root
        // itself. Non-SelfBlock constraints still require a Collection (see below).
        // When the primary block is a dotted-path remote reference, the
        // iteration structure follows the remote path (iterate parent
        // collection -> frines) regardless of whether extra local
        // CrossBlock fields are declared for multi-cross routing.
        // Otherwise is_triplet / is_multi_cross / is_self_block all
        // iterate on the constraint struct itself (or its parent for
        // nested cross), so the struct name is the right coll_type.
        let coll_type = if is_remote_block { &a_type }
            else if is_triplet || is_multi_cross || is_self_block { &sc.struct_name }
            else { &a_type };
        let entity_location = match resolve_entity_location(root_fields, &root_name.to_string(), coll_type) {
            Some(loc) => loc,
            None => continue,
        };
        // Duplicate containment guard, over EVERY containment path (one-hop
        // and nested alike). SelfBlock sweeps handle a type held in several
        // collections -- one sweep per path, below. Everything else drives
        // its iteration from a SINGLE resolved location and would silently
        // skip the rest: a self-block type mixed with a single-instance
        // holding, a cross/triplet CONSTRAINT struct under two paths, or a
        // frines-style constraint under a duplicated parent. Reject those
        // loudly.
        let containing_paths = containment_paths(root_fields, &root_name.to_string(), coll_type);
        let reject: Option<(&str, Vec<Vec<AccessSegment>>)> = if is_self_block {
            let all_collections = containing_paths.iter()
                .all(|p| p.last().is_some_and(|s| s.collection));
            (containing_paths.len() > 1 && !all_collections)
                .then(|| (coll_type.as_str(), containing_paths.clone()))
        } else {
            let struct_paths = containment_paths(root_fields, &root_name.to_string(), &sc.struct_name);
            if struct_paths.len() > 1 {
                Some((sc.struct_name.as_str(), struct_paths))
            } else if struct_paths.is_empty() && containing_paths.len() > 1 {
                // Constraint struct not on the root: iteration goes through
                // its parent (the A-type), which must be unique.
                Some((coll_type.as_str(), containing_paths.clone()))
            } else {
                None
            }
        };
        // Aliasing guard: a constraint entity contained under the SAME
        // root collection one of its refs targets (A holds B, B refs
        // root.aa) would make the sweep iterate `self.aa` mutably while
        // writing ref-target blocks into `self.aa` -- unsound, and the
        // generated code fails with a bare E0502 pointing at the macro.
        // (This containment+ref cycle used to overflow rustc during
        // binding registration before the cycle guard there.) Reject it
        // with the shape named. `parent.`-scoped refs are fine: they
        // resolve into sibling fields of the iterated entity.
        if !is_self_block
            && let Some(layout) = registry_lookup(&sc.struct_name) {
                let struct_paths = containment_paths(root_fields, &root_name.to_string(), &sc.struct_name);
                for (rf, rpath) in &layout.ref_paths {
                    let Some(rest) = rpath.strip_prefix("root.") else { continue };
                    let target_root_field = rest.split('.').next().unwrap_or(rest);
                    for path in &struct_paths {
                        if path.first().is_some_and(|s| s.field == target_root_field) {
                            return Err(syn::Error::new(proc_macro2::Span::call_site(),
                                format!("{}:{}: `{}` is contained under `{}` (via {}) and its \
                                         ref field `{}` targets that same collection -- the \
                                         sweep would iterate `{}` mutably while writing into \
                                         it. Hold `{}` outside the referenced collection \
                                         (e.g. a root-level collection)",
                                    sc.attr_file, sc.attr_line, sc.struct_name,
                                    target_root_field, path_display(path), rf,
                                    target_root_field, sc.struct_name)));
                        }
                    }
                }
            }
        if let Some((dup_type, paths)) = reject {
            let names: Vec<String> = paths.iter().map(|p| path_display(p)).collect();
            return Err(syn::Error::new(proc_macro2::Span::call_site(),
                format!("`{}` is contained in multiple locations ({}); its \
                    constraints would only be evaluated for `{}`. Multiple \
                    containment locations are supported only for \
                    SelfBlock-constrained entities in collections -- wrap \
                    the others in distinct types",
                    dup_type, names.join(", "), names[0])));
        }
        if !is_self_block
            && !(is_remote_block
                && matches!(entity_location, EntityLocation::RootSelf))
            // An Option-held triplet/multi-cross constraint struct is fine:
            // Option iterates as a zero-or-one collection. (For a plain
            // cross, entity_location is the TARGET type's location, so
            // Optional there means an Option-held parent entity -- an
            // unsupported iteration shape, rejected below.)
            && !(matches!(entity_location, EntityLocation::OptionalField { .. })
                && (is_triplet || is_multi_cross))
            && !matches!(entity_location,
                EntityLocation::Collection { .. } | EntityLocation::Nested { .. }) {
            // `coo` and CrossBlock constraints drive their iteration
            // from the constraint struct's containing collection, so a
            // single-instance location (direct field, Option field, the
            // root itself without a remote block) has no loop to emit.
            // Rejected loudly -- a silent skip here would drop the
            // constraint. (A remote-block constraint whose parent IS the
            // root passes above: its sweep is a single loop over that
            // collection; a Nested A-type is fine, cross emission wraps
            // its own prefix loops.)
            return Err(syn::Error::new(proc_macro2::Span::call_site(),
                format!("{}:{}: cross/triplet constraint on `{}` needs the \
                         constraint struct to live in a collection \
                         (Vec/Deque/Arena) on the root; it is a single \
                         instance here, so its sweep has no loop to iterate \
                         -- put it in a collection (a collection of one is \
                         fine)",
                    sc.attr_file, sc.attr_line, sc.struct_name)));
        }
        // `coll_ident(_str)` is only consumed by the Collection SelfBlock path and the
        // nested CrossBlock path (both of which require a Collection). For DirectField
        // / RootSelf we divert below and these placeholders are never read.
        // (SelfBlock sweeps take their per-path idents/prefixes from
        // `containing_paths`, not from here.)
        let (coll_ident_str, coll_ident) = match &entity_location {
            EntityLocation::Collection { field, .. } => {
                (field.clone(), syn::Ident::new(field, proc_macro2::Span::call_site()))
            }
            EntityLocation::Nested { segments } => {
                // Last segment holds the entity; earlier segments are the loops
                // wrapped around it.
                let last = segments.last().expect("Nested location has >= 1 segment");
                (last.field.clone(), syn::Ident::new(&last.field, proc_macro2::Span::call_site()))
            }
            EntityLocation::DirectField { field }
            | EntityLocation::OptionalField { field } => {
                (String::new(), syn::Ident::new(field, proc_macro2::Span::call_site()))
            }
            EntityLocation::RootSelf => {
                (String::new(), root_name.clone())
            }
        };
        // CrossBlock/remote: find frines field and build ref resolution
        let mut frines_ident = None;
        let mut resolve_stmts = Vec::new();
        // Loop-invariant subset (parent-supplied refs): serves the
        // once-per-parent wiring of the parent-refs form, where no
        // `__frine` is in scope.
        let mut wiring_resolve_stmts = Vec::new();
        // Same bindings with #[allow(unused_variables)], re-emitted after
        // each residual row's block writes: the writes take temporary
        // `&mut` into the resolved collections, ending the row's shared
        // borrows, so the next row re-establishes them (cheap address
        // math; measured at parity with the old aliased-pointer code).
        let mut resolve_reread_stmts = Vec::new();
        let mut entity_index_copies: Vec<TokenStream2> = Vec::new();
        // The index locals of the refs the innermost loop's element holds:
        // a block reached through one changes from row to row.
        let mut inner_index_copies: HashSet<String> = HashSet::new();
        // field name -> "self."-rooted index path (e.g. "self.poses"),
        // used to build the WRITE access path for an entity's blocks:
        // `self.poses[__frine.pose].hb_pose` -- a temporary exclusive
        // borrow, taken per call, so aliased entities are sound.
        let mut ref_index_paths: std::collections::HashMap<String, String> = std::collections::HashMap::new();
        let mut parent_ident = None;
        let mut is_root_level_cross = false;  // constraint struct lives on root (possibly nested)
        // Outer hops to the constraint collection when it lives in a sub-model
        // collection (empty when the constraint struct is directly on root).
        let mut cross_prefix: Vec<AccessSegment> = Vec::new();

        // Validate every own `#[arael(ref = <path>)]` resolution path
        // against the registered layouts, so a bad path errors here
        // (naming the field and the rule) instead of surfacing as a
        // rustc error inside the generated sweep. Anchors: `root.`,
        // `parent.` (containing sub-model), `parent.<ref>.` (a parent
        // ref of the parent-refs form), or another ref field of this
        // struct. Intermediate segments must be plain struct fields;
        // the final segment must be a collection of the ref's target
        // type. Skip fields and unregistered types are opaque --
        // allowed, like body reads.
        let validate_ref_path = |field_name: &str, path: &str, target: &str| -> syn::Result<()> {
            let perr = |msg: String| syn::Error::new(proc_macro2::Span::call_site(),
                format!("{}:{}: `ref = {}` on `{}.{}`: {}",
                    sc.attr_file, sc.attr_line, path, sc.struct_name, field_name, msg));
            let own_ref_target = |name: &str| fields.named.iter()
                .find(|f| f.ident.as_ref().is_some_and(|i| i == name))
                .and_then(|f| extract_wrapper_inner(&f.ty, "Ref")
                    .map(|(_, id)| id.to_string()));
            let segs: Vec<&str> = path.split('.').collect();
            if segs.len() < 2 {
                return Err(perr("a resolve path needs an anchor and a collection \
                                 (`root.<coll>`, `parent.<coll>`, `<ref>.<coll>`)".into()));
            }
            let (mut cur, rest): (String, &[&str]) = match segs[0] {
                "root" => (root_name.to_string(), &segs[1..]),
                "parent" => {
                    let parent_ref_hit = parent_cross.as_ref()
                        .and_then(|pc| pc.parent_refs.as_ref().map(|(ra, rb)| (pc, ra, rb)))
                        .and_then(|(pc, ra, rb)| {
                            if segs.len() >= 3 && segs[1] == ra { Some(pc.a_type.clone()) }
                            else if segs.len() >= 3 && segs[1] == rb { Some(pc.b_type.clone()) }
                            else { None }
                        });
                    if let Some(t) = parent_ref_hit {
                        (t, &segs[2..])
                    } else {
                        let ptype = parent_cross.as_ref().map(|pc| pc.parent_type.clone())
                            .or_else(|| find_containing_parent(
                                &root_name.to_string(), &sc.struct_name));
                        let Some(ptype) = ptype else {
                            return Err(perr("no containing parent to anchor \
                                             `parent.` at".into()));
                        };
                        let head_is_parent_ref = segs.len() >= 3
                            && registry_lookup(&ptype)
                                .is_some_and(|l| l.ref_paths.iter()
                                    .any(|(n, _)| n == segs[1]));
                        if head_is_parent_ref {
                            if let Some(pc) = &parent_cross
                                && let Some((ra, rb)) = &pc.parent_refs {
                                return Err(perr(format!(
                                    "`{}` is not a parent ref of this form -- \
                                     `parent.{}` binds `{}` and `{}`",
                                    segs[1], pc.field, ra, rb)));
                            }
                            return Err(perr(format!(
                                "chaining through the parent ref `{}.{}` needs the \
                                 parent-refs shared-cross form \
                                 (`constraint(parent.<crossblock>, ...)` with the \
                                 refs held by the parent)", ptype, segs[1])));
                        }
                        (ptype, &segs[1..])
                    }
                }
                head => match own_ref_target(head) {
                    Some(t) => (t, &segs[1..]),
                    None => return Err(perr(format!(
                        "`{}` is not `root`, `parent`, or a Ref field of `{}` -- \
                         a resolve path must anchor at one of those",
                        head, sc.struct_name))),
                },
            };
            for (k, seg) in rest.iter().enumerate() {
                let Some(layout) = registry_lookup(&cur) else { return Ok(()) };
                let Some((_, sft)) = layout.fields.iter()
                    .find(|(n, _)| n == seg) else {
                    return Err(perr(format!("`{}` has no field `{}`", cur, seg)));
                };
                let last = k + 1 == rest.len();
                if last {
                    if !layout.collection_fields.contains(&seg.to_string()) {
                        return Err(perr(format!(
                            "`{}.{}` is not a collection (Vec/Deque/Arena) -- a ref \
                             resolves by indexing one", cur, seg)));
                    }
                    if let SymFieldType::Struct(elem) = sft && elem != target {
                        return Err(perr(format!(
                            "`{}.{}` holds `{}`, the field is `Ref<{}>`",
                            cur, seg, elem, target)));
                    }
                } else {
                    if matches!(sft, SymFieldType::Skip) { return Ok(()); }
                    if layout.collection_fields.contains(&seg.to_string()) {
                        return Err(perr(format!(
                            "`{}.{}` is a collection mid-path -- only the final \
                             segment may be one", cur, seg)));
                    }
                    if layout.ref_paths.iter().any(|(n, _)| n == *seg) {
                        return Err(perr(format!(
                            "`{}.{}` is a Ref field mid-path -- a path may chain \
                             through a ref only at its head", cur, seg)));
                    }
                    match sft {
                        SymFieldType::Struct(t) => cur = t.clone(),
                        _ => return Err(perr(format!(
                            "`{}.{}` is not a struct field", cur, seg))),
                    }
                }
            }
            Ok(())
        };
        // Self-block constraints: DATA refs (param-less targets) resolve
        // at the top of the entity sweep. Only `root.<coll...>` anchors
        // are supported here (a self entity may live under several
        // containment paths, so parent-relative anchors are ambiguous),
        // and only collection-held entities (the single-instance shapes
        // reject below). Param-bearing refs on a self-block struct stay
        // untouched storage, as before.
        let mut self_resolve_stmts: Vec<TokenStream2> = Vec::new();
        if is_self_block && !is_remote_block {
            let layout = registry_lookup(&sc.struct_name);
            for (f, p) in layout.as_ref().map(|l| l.ref_paths.clone()).unwrap_or_default() {
                let Some(field) = fields.named.iter().find(|fd|
                    fd.ident.as_ref().is_some_and(|i| i == f.as_str())) else { continue };
                let Some((_, target)) = extract_wrapper_inner(&field.ty, "Ref") else { continue };
                let target = target.to_string();
                if !is_data_ref_target(&target) { continue; }
                validate_ref_path(&f, &p, &target)?;
                if !p.starts_with("root.") {
                    return Err(syn::Error::new(proc_macro2::Span::call_site(),
                        format!("{}:{}: `ref = {}` on `{}.{}`: a data ref read by a \
                                 self-block constraint must resolve through a root \
                                 collection (`ref = root.<coll>`)",
                            sc.attr_file, sc.attr_line, p, sc.struct_name, f)));
                }
                let fi = syn::Ident::new(&f, proc_macro2::Span::call_site());
                let access: syn::Expr = syn::parse_str(
                    &format!("{}[__item.{}]", p.replace("root.", "self."), f))
                    .map_err(|e| syn::Error::new(proc_macro2::Span::call_site(),
                        format!("failed to parse resolve path: {}", e)))?;
                self_resolve_stmts.push(quote! {
                    #[allow(unused_variables)]
                    let #fi = &#access;
                });
            }
        }
        if is_triplet || is_multi_cross || (!is_self_block || is_remote_block) {
            // First try: constraint struct nested under A-type (e.g. PointFrine
            // under PointLandmark). An `Option<Frine>` field works the same --
            // Option iterates as a zero-or-one collection, so the emitted
            // loops need no special casing.
            let parent_layout = registry_lookup(&a_type);
            let frines_field = parent_layout.as_ref().and_then(|l| {
                l.fields.iter().find(|(_, sft)| {
                    matches!(sft,
                        SymFieldType::Struct(s) | SymFieldType::OptionalStruct(s)
                            if s == &sc.struct_name)
                }).map(|(name, _)| name.clone())
            });

            if let Some(ff) = frines_field {
                // Nested case (e.g. PointFrine under PointLandmark)
                frines_ident = Some(syn::Ident::new(&ff, proc_macro2::Span::call_site()));
                parent_ident = Some(syn::Ident::new(&parent_name, proc_macro2::Span::call_site()));
            } else {
                // Constraint struct in a root collection (PosePair directly on
                // root) or nested in a sub-model collection (PosePair in
                // root.paths[k].pose_pairs). resolve_entity_location finds both.
                let (rc_name, prefix) = match find_root_collection(root_fields, &sc.struct_name) {
                    Some(name) => (name, Vec::new()),
                    None => match resolve_entity_location(root_fields, &root_name.to_string(), &sc.struct_name) {
                        Some(EntityLocation::Nested { segments }) => {
                            let last = segments.last().expect("Nested has >= 1 segment");
                            (last.field.clone(), segments[..segments.len() - 1].to_vec())
                        }
                        // An Option<Frine> iterates as a zero-or-one
                        // collection (Option's iter/iter_mut), so the
                        // emitted loops handle it unchanged.
                        Some(EntityLocation::OptionalField { field }) => {
                            (field.clone(), Vec::new())
                        }
                        // A plain direct field has no iteration at all:
                        // skipping would silently drop the constraint.
                        // (A `None` resolution is different -- the type is
                        // not contained in this root at all, e.g. another
                        // root's constraint struct reachable through a Ref
                        // edge -- and stays skipped.)
                        Some(EntityLocation::DirectField { field }) => {
                            return Err(syn::Error::new(proc_macro2::Span::call_site(),
                                format!("{}:{}: cross/triplet constraint struct `{}` is held \
                                         as a plain single-instance field (root field `{}`); \
                                         its sweep needs something to iterate -- hold it in \
                                         a Vec/Deque/Arena or an Option",
                                    sc.attr_file, sc.attr_line, sc.struct_name, field)));
                        }
                        _ => continue,
                    },
                };
                frines_ident = Some(syn::Ident::new(&rc_name, proc_macro2::Span::call_site()));
                cross_prefix = prefix;
                is_root_level_cross = true;
            }

            // A shared parent CrossBlock needs the parent instance as a
            // prefix binding of the nested sweep: the constraint must NOT
            // be contained in one of its referenced entity types (that
            // takes the frine-style path above), and its collection must
            // sit below the root.
            if let Some(pc) = &parent_cross {
                if !is_root_level_cross {
                    return Err(syn::Error::new(proc_macro2::Span::call_site(),
                        format!("{}:{}: `parent.{}`: `{}` is contained in `{}`, an entity \
                                 the constraint references -- hold shared-cross constraints \
                                 in a plain container struct (e.g. `{}`), not in an \
                                 optimized participant",
                            sc.attr_file, sc.attr_line, pc.field, sc.struct_name,
                            a_type, pc.parent_type)));
                }
                if cross_prefix.is_empty() {
                    return Err(syn::Error::new(proc_macro2::Span::call_site(),
                        format!("{}:{}: `parent.{}`: `{}`'s collection sits directly on the \
                                 root -- the shared block's parent must be a struct below \
                                 the root",
                            sc.attr_file, sc.attr_line, pc.field, sc.struct_name)));
                }
            }

            // The mixed form needs the parent instance as a prefix binding
            // and, for `parent.parent`, one more level above it.
            if let Some(mx) = &mixed {
                if !is_root_level_cross {
                    return Err(syn::Error::new(proc_macro2::Span::call_site(),
                        format!("{}:{}: `{}` is contained in `{}`, an entity the constraint \
                                 references -- hold a mixed parent-cross constraint in a \
                                 plain container struct (e.g. `{}`), not in an optimized \
                                 participant",
                            sc.attr_file, sc.attr_line, sc.struct_name, a_type,
                            mx.parent_type)));
                }
                if cross_prefix.is_empty() {
                    return Err(syn::Error::new(proc_macro2::Span::call_site(),
                        format!("{}:{}: `{}`'s collection sits directly on the root -- the \
                                 parent of a shared CrossBlock must be a struct below the \
                                 root",
                            sc.attr_file, sc.attr_line, sc.struct_name)));
                }
                if mx.ancestor.is_some() && cross_prefix.len() < 2 {
                    return Err(syn::Error::new(proc_macro2::Span::call_site(),
                        format!("{}:{}: `parent.parent`: `{}` is held by `{}`, which sits \
                                 directly on the root -- there is no entity two levels up",
                            sc.attr_file, sc.attr_line, sc.struct_name, mx.parent_type)));
                }
            }
            let struct_layout = registry_lookup(&sc.struct_name);
            // (ref field, resolve path, index owner expr). Own refs index
            // through `__frine`; parent-supplied refs (the parent-refs
            // form) through the parent prefix binding, so the index read
            // is loop-invariant.
            let resolve_sources: Vec<(String, String, String)> =
                if let Some(mx) = &mixed {
                    // Mixed form: the parent's refs index through the
                    // parent prefix binding, the own refs through `__frine`.
                    let owner = format!("__seg{}", cross_prefix.len() - 1);
                    let mut v: Vec<(String, String, String)> = mx.parent_refs.iter()
                        .map(|(rn, _, rp)| (rn.clone(), rp.clone(), owner.clone()))
                        .collect();
                    for (f, p) in struct_layout.as_ref()
                        .map(|l| l.ref_paths.clone()).unwrap_or_default() {
                        v.push((f, p, "__frine".to_string()));
                    }
                    v
                } else if let Some(pc) = &parent_cross
                    && let Some((ra, rb)) = &pc.parent_refs {
                    let owner = format!("__seg{}", cross_prefix.len() - 1);
                    let playout = registry_lookup(&pc.parent_type);
                    let mut v: Vec<(String, String, String)> = [ra, rb].iter().map(|rn| {
                        let rp = playout.as_ref()
                            .and_then(|l| l.ref_paths.iter()
                                .find(|(n, _)| n == *rn).map(|(_, p)| p.clone()))
                            .expect("parent ref validated at parse");
                        ((*rn).clone(), rp, owner.clone())
                    }).collect();
                    // Own data refs ride along, resolved AFTER the parent
                    // refs (their paths may chain through those locals).
                    for (f, p) in struct_layout.as_ref()
                        .map(|l| l.ref_paths.clone()).unwrap_or_default() {
                        if f == *ra || f == *rb {
                            return Err(syn::Error::new(proc_macro2::Span::call_site(),
                                format!("{}:{}: ref field `{}` on `{}` shadows the parent \
                                         ref of the same name filling the `parent.{}` \
                                         slot -- rename the field",
                                    sc.attr_file, sc.attr_line, f, sc.struct_name,
                                    pc.field)));
                        }
                        v.push((f, p, "__frine".to_string()));
                    }
                    v
                } else {
                    struct_layout.as_ref()
                        .map(|l| l.ref_paths.clone()).unwrap_or_default()
                        .into_iter()
                        .map(|(f, p)| (f, p, "__frine".to_string()))
                        .collect()
                };
            let mut seen_ref_fields: std::collections::HashSet<String> = std::collections::HashSet::new();
            for (field_name, resolve_path, idx_owner) in &resolve_sources {
                if idx_owner == "__frine"
                    && let Some(field) = fields.named.iter().find(|f|
                        f.ident.as_ref().is_some_and(|i| i == field_name.as_str()))
                    && let Some((_, target)) = extract_wrapper_inner(&field.ty, "Ref") {
                    validate_ref_path(field_name, resolve_path, &target.to_string())?;
                }
                let field_ident_inner = syn::Ident::new(field_name, proc_macro2::Span::call_site());
                // `root.<coll>` -> `self.<coll>`. `parent.<coll>` -> the
                // containing sub-model instance (`__seg{n-1}`) for a nested
                // constraint; only reached when cross_prefix is non-empty.
                // `parent.<ref>.<coll>` chains through a parent ref: valid
                // only in the parent-refs cross form, where that ref is a
                // bound local -- rewrite to it.
                let adjusted_path = resolve_path.replace("root.", "self.");
                let adjusted_path = if let Some(rest) = adjusted_path.strip_prefix("parent.")
                    && let Some(pc) = &parent_cross
                    && let Some((ra, rb)) = &pc.parent_refs
                    && rest.split('.').next()
                        .is_some_and(|h| h == ra || h == rb)
                {
                    // Chains through a bound parent-ref local (`a.tags`);
                    // validity checked by validate_ref_path above.
                    rest.to_string()
                } else if cross_prefix.is_empty() {
                    adjusted_path
                } else {
                    adjusted_path.replace("parent.",
                        &format!("__seg{}.", cross_prefix.len() - 1))
                };
                let resolve_expr: syn::Expr = syn::parse_str(
                    &format!("{}[{}.{}]", adjusted_path, idx_owner, field_name)
                ).map_err(|e| syn::Error::new(proc_macro2::Span::call_site(),
                    format!("failed to parse resolve path: {}", e)))?;
                resolve_stmts.push(quote! { let #field_ident_inner = &#resolve_expr; });
                if idx_owner != "__frine" {
                    wiring_resolve_stmts.push(quote! { let #field_ident_inner = &#resolve_expr; });
                }
                // Copy the Ref index to a local ONCE per constraint
                // instance: rereads and block writes then index through the
                // local, so the optimizer never has to re-load the Ref
                // through the collection borrow after a write (measurable
                // reload cost otherwise).
                if seen_ref_fields.insert(field_name.clone()) {
                    let ei_ident = syn::Ident::new(&format!("__ei_{}", field_name), proc_macro2::Span::call_site());
                    let idx_expr: syn::Expr = syn::parse_str(
                        &format!("{}.{}", idx_owner, field_name)
                    ).map_err(|e| syn::Error::new(proc_macro2::Span::call_site(),
                        format!("failed to parse index owner: {}", e)))?;
                    if idx_owner == "__frine" {
                        inner_index_copies.insert(ei_ident.to_string());
                    }
                    entity_index_copies.push(quote! {
                        #[allow(unused_variables)]
                        let #ei_ident = #idx_expr;
                    });
                }
                let reread_expr: syn::Expr = syn::parse_str(
                    &format!("{}[__ei_{}]", adjusted_path, field_name)
                ).map_err(|e| syn::Error::new(proc_macro2::Span::call_site(),
                    format!("failed to parse resolve path: {}", e)))?;
                resolve_reread_stmts.push(quote! {
                    #[allow(unused_variables)]
                    let #field_ident_inner = &#reread_expr;
                });
                ref_index_paths.insert(field_name.clone(), adjusted_path);
            }
        }

        // Build a `self.`-rooted mutable access expression for an entity's
        // field: `self.poses[__frine.pose]`. Resolve paths may chain through
        // other refs ("pose.info.features"); substitute recursively until
        // the path is `self.`-rooted.
        let entity_access_expr = |field_name: &str| -> syn::Result<syn::Expr> {
            // The ancestor of the mixed form is a prefix loop binding, a
            // `&mut` place of its own: no collection to index.
            if field_name.starts_with("__seg") {
                return syn::parse_str(field_name).map_err(|e| syn::Error::new(
                    proc_macro2::Span::call_site(),
                    format!("failed to parse entity access path `{}`: {}", field_name, e)));
            }
            let mut path = match ref_index_paths.get(field_name) {
                Some(p) => format!("{}[__ei_{}]", p, field_name),
                None => return Err(syn::Error::new(proc_macro2::Span::call_site(),
                    format!("no resolve path for entity ref `{}`", field_name))),
            };
            for _ in 0..8 {
                // `self.` (root) and `__seg{i}.` (a nested sub-model loop
                // variable, in scope in the emitted loop) are both already
                // rooted at a valid mutable place.
                if path.starts_with("self.") || path.starts_with("__seg") { break; }
                let head = path.split('.').next().unwrap_or("").to_string();
                let sub = ref_index_paths.get(&head)
                    .map(|p| format!("{}[__ei_{}]", p, head));
                match sub {
                    Some(s) => path = format!("{}{}", s, &path[head.len()..]),
                    None => return Err(syn::Error::new(proc_macro2::Span::call_site(),
                        format!("cannot root entity access path `{}` at self", path))),
                }
            }
            syn::parse_str(&path).map_err(|e| syn::Error::new(proc_macro2::Span::call_site(),
                format!("failed to parse entity access path `{}`: {}", path, e)))
        };

        // How `parent.` resolves in this constraint's body and guard:
        // an alias to an already-coupled parent entity, a data-only
        // binding through the prefix accessor, or a poisoned name (no
        // parent / ambiguous containment).
        let parent_binding: ParentBinding = if let Some((_, ptype)) = &parent_self_primary {
            ParentBinding::Entity {
                var: constraint.parent_name.clone()
                    .unwrap_or_else(|| ptype.to_lowercase()),
                type_name: ptype.clone(),
            }
        } else if let Some((_, ptype)) = &parent_triplet {
            ParentBinding::Entity {
                var: ptype.to_lowercase(),
                type_name: ptype.clone(),
            }
        } else if let Some(mx) = &mixed {
            ParentBinding::Data {
                type_name: mx.parent_type.clone(),
                accessor: format!("__seg{}", cross_prefix.len() - 1),
            }
        } else if let Some(pc) = &parent_cross {
            ParentBinding::Data {
                type_name: pc.parent_type.clone(),
                accessor: format!("__seg{}", cross_prefix.len() - 1),
            }
        } else if frines_ident.is_some() && !is_root_level_cross && !is_self_block {
            // Frine-style / remote: the containing parent IS the A-type
            // entity, bound under the parent alias -- params included.
            ParentBinding::Entity {
                var: parent_name.clone(),
                type_name: a_type.clone(),
            }
        } else if is_root_level_cross && !is_triplet && !is_multi_cross {
            if cross_prefix.is_empty() {
                ParentBinding::None
            } else {
                match find_containing_parent(&root_name.to_string(), &sc.struct_name) {
                    Some(pt) if pt != root_name.to_string() => ParentBinding::Data {
                        type_name: pt,
                        accessor: format!("__seg{}", cross_prefix.len() - 1),
                    },
                    _ => ParentBinding::None,
                }
            }
        } else if is_self_block {
            if containing_paths.len() > 1 {
                ParentBinding::Ambiguous
            } else if let EntityLocation::Nested { segments } = &entity_location
                && segments.len() >= 2
                && segments.last().is_some_and(|s| s.collection || s.optional) {
                match find_containing_parent(&root_name.to_string(), &sc.struct_name) {
                    Some(pt) if pt != root_name.to_string() => ParentBinding::Data {
                        type_name: pt,
                        accessor: format!("__seg{}", segments.len() - 2),
                    },
                    _ => ParentBinding::None,
                }
            } else {
                ParentBinding::None
            }
        } else {
            ParentBinding::None
        };

        // Re-process constraint body to get residual-only code and full code
        // We need the symbolic expressions again
        let root_name_str = root_name.to_string();
        let (residual_exprs, param_symbols, loss_expr, mut all_subs, atom_caches) = interpret_constraint_body(
            &struct_ident, &fields.named, &constraint, &root_name_str,
            parent_cross.as_ref(), &parent_binding, mixed.as_ref(), cross_prefix.len(),
            (precision == "f32" && !drop_wide).then_some(wide))
            .map_err(|e| syn::Error::new(e.span(),
                format!("{}:{}: {}", sc.attr_file, sc.attr_line, e)))?;
        check_residual_coverage(sc, &struct_ident, &residual_exprs, &param_symbols)?;

        // The body comes with the substitutions collected while its bindings
        // were registered: symbolic component-field units (values + declared
        // deriv caches). Add the rotations' of all referenced types.
        // Build var_infos to know which variables reference which types
        let struct_layout_for_subs = registry_lookup(&sc.struct_name);
        let ref_paths_for_subs = struct_layout_for_subs.as_ref()
            .map(|l| l.ref_paths.clone()).unwrap_or_default();
        // Check each variable's type for euler_angle_fields
        for (field_name, _) in &ref_paths_for_subs {
            if let Some(field) = fields.named.iter().find(|f|
                f.ident.as_ref().map(|i| i.to_string()) == Some(field_name.clone()))
                && let Some((_, inner_ident)) = extract_wrapper_inner(&field.ty, "Ref") {
                    let type_name = inner_ident.to_string();
                    if let Some(layout) = registry_lookup(&type_name) {
                        for ea in &layout.euler_angle_fields {
                            all_subs.extend(build_euler_substitutions(field_name, ea));
                        }
                        for ea in &layout.universal_euler_angle_fields {
                            all_subs.extend(build_universal_euler_substitutions(field_name, ea, false));
                        }
                        for (ea, h) in &layout.mixed_euler_angle_fields {
                            check_wide_field(field_name, ea, h, wide)?;
                            all_subs.extend(build_universal_euler_substitutions(field_name, ea, true));
                        }
                        for rv in &layout.universal_rotvec_fields {
                            all_subs.extend(build_universal_rotvec_substitutions(field_name, rv));
                        }
                    }
                }
        }
        // Check the coupled entity types for rotation params. The
        // parent-refs cross form binds its entities under the parent's
        // ref field names (stage 1 binds own refs, covered by the
        // ref-field loop above; the parent alias binds parent DATA, so
        // no A-type subs under it). Every other form reads the A type
        // under the parent/self alias.
        let mut sub_targets: Vec<(String, String)> = Vec::new();
        if let Some(mx) = &mixed {
            // Mixed form: the parent's refs bind under the ref field
            // names, the ancestor under its prefix binding; the own
            // refs are covered by the ref-field loop above.
            for (rn, tn, _) in &mx.parent_refs {
                sub_targets.push((rn.clone(), tn.clone()));
            }
            if let Some((anc, _)) = &mx.ancestor {
                sub_targets.push((MixedParent::ancestor_accessor(cross_prefix.len()), anc.clone()));
            }
        } else if let Some(pc) = &parent_cross {
            if let Some((ra, rb)) = &pc.parent_refs {
                sub_targets.push((ra.clone(), pc.a_type.clone()));
                sub_targets.push((rb.clone(), pc.b_type.clone()));
            }
        } else {
            sub_targets.push((self_var_name.clone(), a_type.clone()));
        }
        // A constraint writing its parent's block (`parent.hb`, a parent
        // triplet) reads the parent's parameters under the parent's
        // binding: its rotations read the parent's caches too, as the
        // parent's own constraints do.
        if let ParentBinding::Entity { var, type_name } = &parent_binding
            && !sub_targets.iter().any(|(p, _)| p == var)
        {
            sub_targets.push((var.clone(), type_name.clone()));
        }
        for (prefix, tname) in &sub_targets {
            if let Some(layout) = registry_lookup(tname) {
                for ea in &layout.euler_angle_fields {
                    all_subs.extend(build_euler_substitutions(prefix, ea));
                }
                for ea in &layout.universal_euler_angle_fields {
                    all_subs.extend(build_universal_euler_substitutions(prefix, ea, false));
                }
                for (ea, h) in &layout.mixed_euler_angle_fields {
                    check_wide_field(prefix, ea, h, wide)?;
                    all_subs.extend(build_universal_euler_substitutions(prefix, ea, true));
                }
                for rv in &layout.universal_rotvec_fields {
                    all_subs.extend(build_universal_rotvec_substitutions(prefix, rv));
                }
            }
        }
        // For SelfBlock, also check the struct itself (it IS the A type)
        if is_self_block
            && let Some(self_layout) = registry_lookup(&sc.struct_name) {
                for ea in &self_layout.euler_angle_fields {
                    all_subs.extend(build_euler_substitutions(&self_var_name, ea));
                }
            }

        let block_ident = if let Some(root_hb) = &root_self_primary {
            // The root's SelfBlock field. Only ever emitted through
            // `self.<field>` (the entity has no block of its own).
            root_hb.clone()
        } else if let Some((parent_hb, _)) = &parent_self_primary {
            // The parent's SelfBlock field, emitted through the prefix
            // binding (the entity has no block of its own).
            parent_hb.clone()
        } else if let Some(pc) = &parent_cross {
            // The parent's shared CrossBlock field, emitted through the
            // prefix binding (`__seg{n-1}`).
            pc.field.clone()
        } else if mixed.is_some() {
            // Mixed form: the primary may be a parent-owned block; the
            // per-block routing carries the real targets, this ident only
            // labels the group.
            let first = constraint.primary_block_field();
            syn::Ident::new(first.strip_prefix("parent.").unwrap_or(first),
                proc_macro2::Span::call_site())
        } else if is_remote_block {
            // For remote blocks, the actual block field name is the last segment
            let parts: Vec<&str> = constraint.primary_block_field().split('.').collect();
            syn::Ident::new(parts.last().unwrap(), proc_macro2::Span::call_site())
        } else {
            syn::Ident::new(constraint.primary_block_field(), proc_macro2::Span::call_site())
        };
        let param_strs: Vec<&str> = param_symbols.iter().map(|s| s.as_str()).collect();
        let n_params = param_symbols.len();
        let n_residuals = residual_exprs.len();

        // COO per-entity span info (needed by gh_stmts emission below).
        // Built alongside triplet_idx_stmts later in this same iteration —
        // collect it here so the emission has access. Each entry:
        // (ref-field ident bound in scope, entity type ident, dr-slice start,
        //  entity param count).
        let mut triplet_entities: Vec<(syn::Ident, syn::Ident, usize, usize)> = Vec::new();
        let multi_cross_routing: Vec<MultiCrossRouting>;
        // A `parent.`-coupled constraint entity (`parent.<selfblock>`
        // primary or `[hb, coo]` joined to the parent) must live in a collection
        // (or Option) INSIDE its parent, so the sweep has the parent
        // instance in scope as a prefix binding.
        let parent_prefix: Option<Vec<AccessSegment>> = if parent_self_primary.is_some()
            || parent_triplet.is_some() {
            match &entity_location {
                EntityLocation::Nested { segments }
                    if segments.last().is_some_and(|l| l.collection || l.optional)
                        && segments.len() >= 2 =>
                {
                    Some(segments[..segments.len() - 1].to_vec())
                }
                _ => {
                    return Err(syn::Error::new(proc_macro2::Span::call_site(),
                        format!("{}:{}: a `parent.`-coupled constraint must live in a                                  collection (Vec/Deque/Arena) or an Option INSIDE its                                  parent entity",
                            sc.attr_file, sc.attr_line)));
                }
            }
        } else { None };
        // The joined co-entity of a self-primary form: the root
        // (`root.<selfblock>` / `[hb, coo]` reading root params, accessed
        // as `self`) or the containing parent (`parent.<selfblock>` /
        // `[hb, coo]` reading parent params, accessed as the innermost
        // prefix binding). For `parent.<selfblock>` the `parent =`
        // attribute names the parent binding (the entity keeps its own
        // name); for `[hb, coo]` the parent binds as its lowercased
        // type name, like the root does in the root forms.
        let (joined_accessor, joined_type, joined_var): (TokenStream2, String, String) =
            if let Some((_, ptype)) = &parent_self_primary {
                let pvar = constraint.parent_name.clone()
                    .unwrap_or_else(|| ptype.to_lowercase());
                (nested_container(parent_prefix.as_deref().unwrap()), ptype.clone(), pvar)
            } else if let Some((_, ptype)) = &parent_triplet {
                (nested_container(parent_prefix.as_deref().unwrap()), ptype.clone(),
                 ptype.to_lowercase())
            } else {
                (quote! { self }, root_type_str.clone(), root_type_str.to_lowercase())
            };
        // The co-entity joins the entity list for every self-primary
        // form; either span may be absent (a param-less entity pushes no
        // self entry, and root./parent.<selfblock> never has one).
        let is_root_joined = is_root_triplet_self || root_self_primary.is_some()
            || parent_self_primary.is_some() || parent_triplet.is_some();
        if is_root_joined {
            // Entities are [self, joined] in that order. Self is accessed
            // via `__item` (iter_mut item on the struct's collection);
            // the joined co-entity through its accessor (`self` for the
            // root, the prefix binding for a parent).
            // param_total walks #[arael(component)] fields, so component
            // params count into the spans like direct ones.
            let self_count = param_total(&sc.struct_name);
            if self_count > 0 {
                triplet_entities.push((
                    syn::Ident::new("__item", proc_macro2::Span::call_site()),
                    syn::Ident::new(&sc.struct_name, proc_macro2::Span::call_site()),
                    0, self_count,
                ));
            }
            let joined_count = param_total(&joined_type);
            if joined_count > 0 {
                triplet_entities.push((
                    syn::Ident::new(&joined_var, proc_macro2::Span::call_site()),
                    syn::Ident::new(&joined_type, proc_macro2::Span::call_site()),
                    self_count, joined_count,
                ));
            }
        } else if is_triplet || is_multi_cross {
            let struct_layout = registry_lookup(&sc.struct_name);
            let ref_paths = struct_layout.as_ref().map(|l| l.ref_paths.clone()).unwrap_or_default();
            let mut used = std::collections::HashSet::new();
            let mut offset = 0usize;
            for (field_name, _) in &ref_paths {
                if !used.insert(field_name.clone()) { continue; }
                if let Some(field) = fields.named.iter().find(|f|
                    f.ident.as_ref().map(|i| i.to_string()) == Some(field_name.clone()))
                    && let Some((_, inner_ident)) = extract_wrapper_inner(&field.ty, "Ref") {
                        let type_name = inner_ident.to_string();
                        if registry_lookup(&type_name).is_some() {
                            let var_ident = syn::Ident::new(field_name, proc_macro2::Span::call_site());
                            let type_ident = syn::Ident::new(&type_name, proc_macro2::Span::call_site());
                            let entity_start = offset;
                            offset += param_total(&type_name);
                            let entity_count = offset - entity_start;
                            if entity_count > 0 {
                                triplet_entities.push((var_ident, type_ident, entity_start, entity_count));
                            }
                        }
                    }
            }
            // Mixed parent-cross: the parent's refs, then the entity two
            // levels up, join after the own refs -- the order the body's
            // parameter symbols use. A parent ref binds as the local named
            // after the ref field; the ancestor as its prefix binding.
            if let Some(mx) = &mixed {
                for (rn, tn, _) in &mx.parent_refs {
                    let entity_start = offset;
                    offset += param_total(tn);
                    let entity_count = offset - entity_start;
                    if entity_count > 0 {
                        triplet_entities.push((
                            syn::Ident::new(rn, proc_macro2::Span::call_site()),
                            syn::Ident::new(tn, proc_macro2::Span::call_site()),
                            entity_start, entity_count));
                    }
                }
                if let Some((anc_type, _)) = &mx.ancestor {
                    let entity_start = offset;
                    offset += param_total(anc_type);
                    let entity_count = offset - entity_start;
                    if entity_count > 0 {
                        triplet_entities.push((
                            syn::Ident::new(&MixedParent::ancestor_accessor(cross_prefix.len()),
                                proc_macro2::Span::call_site()),
                            syn::Ident::new(anc_type, proc_macro2::Span::call_site()),
                            entity_start, entity_count));
                    }
                }
            }
            // Append root as an implicit entity when any declared
            // CrossBlock references the root type. The var_ident is the
            // root's lowercased name (already bound in emitted scope as
            // `let <root_lc> = &*__self_ref;`).
            if has_root_entity && registry_lookup(&root_type_str).is_some() {
                let entity_start = offset;
                offset += param_total(&root_type_str);
                let entity_count = offset - entity_start;
                if entity_count > 0 {
                    let var_ident = syn::Ident::new(
                        &root_type_str.to_lowercase(), proc_macro2::Span::call_site());
                    let type_ident = root_name.clone();
                    triplet_entities.push((var_ident, type_ident, entity_start, entity_count));
                }
            }
        }

        // Multi-cross routing: one entry per declared CrossBlock on the
        // constraint struct. Every unordered ref pair in triplet_entities
        // must be claimed; ambiguous type matches without
        // `#[arael(cross = (refA, refB))]` are rejected. Empty Vec for
        // non-multi-cross constraints.
        multi_cross_routing = if is_multi_cross {
            let mixed_routing: Option<MixedRouting> = mixed.as_ref().map(|mx| MixedRouting {
                parent_blocks: mx.blocks.clone(),
                own_vars: fields.named.iter()
                    .filter(|f| extract_wrapper_inner(&f.ty, "Ref").is_some())
                    .filter_map(|f| f.ident.as_ref().map(|i| i.to_string()))
                    .collect(),
                parent_ref_names: mx.parent_refs.iter().map(|(n, _, _)| n.clone()).collect(),
                ancestor: mx.ancestor.as_ref().map(|(_, alias)| {
                    let mut names = vec!["parent.parent".to_string()];
                    if let Some(a) = alias { names.push(a.clone()); }
                    (MixedParent::ancestor_accessor(cross_prefix.len()), names)
                }),
            });
            build_multi_cross_routing(
                &fields, &constraint.block_fields, &triplet_entities, &struct_ident,
                mixed_routing.as_ref())?
        } else {
            Vec::new()
        };

        // A- and B-entity param counts (scalar width). Hoisted up here so
        // both the gh_stmts cross-emission and the index-building code can
        // use them. `param_symbols` is ordered A-first then B for cross
        // blocks; the first a_param_count derivatives correspond to A's
        // params, the next b_param_count to B's.
        let a_param_count = param_total(&a_type);
        let b_param_count = b_type.as_ref().map(|b| param_total(b)).unwrap_or(0);

        // Resolve the A- and B-var idents for CrossBlock's 3-call emission.
        let a_var_ident_for_block: Option<syn::Ident> = if is_self_block {
            Some(syn::Ident::new("__item", proc_macro2::Span::call_site()))
        } else if let Some(pc) = &parent_cross
            && let Some((ra, _)) = &pc.parent_refs {
            // Parent-refs form: the resolved local carries the parent's
            // ref field name.
            Some(syn::Ident::new(ra, proc_macro2::Span::call_site()))
        } else if is_root_level_cross {
            let struct_layout = registry_lookup(&sc.struct_name);
            let a_ref_field = struct_layout.as_ref().and_then(|l| {
                l.ref_paths.iter().find(|(field_name, _)| {
                    fields.named.iter().any(|f| {
                        f.ident.as_ref().map(|i| i.to_string()) == Some(field_name.clone())
                            && extract_wrapper_inner(&f.ty, "Ref")
                                .map(|(_, id)| *id == a_type)
                                .unwrap_or(false)
                    })
                }).map(|(name, _)| name.clone())
            }).unwrap_or_else(|| a_type.to_lowercase());
            Some(syn::Ident::new(&a_ref_field, proc_macro2::Span::call_site()))
        } else {
            Some(syn::Ident::new("__item", proc_macro2::Span::call_site()))
        };
        let b_var_ident_for_block: Option<syn::Ident> = if let Some(pc) = &parent_cross
            && let Some((_, rb)) = &pc.parent_refs {
            Some(syn::Ident::new(rb, proc_macro2::Span::call_site()))
        } else if let Some(ref b_type_name) = b_type {
            let struct_layout_b = registry_lookup(&sc.struct_name);
            let ref_paths_b = struct_layout_b.as_ref().map(|l| l.ref_paths.clone()).unwrap_or_default();
            let mut skip_first_match = is_root_level_cross && a_type == *b_type_name;
            ref_paths_b.iter().find(|(field_name, _)| {
                let matches = fields.named.iter().any(|f| {
                    f.ident.as_ref().map(|i| i.to_string()) == Some(field_name.clone())
                        && extract_wrapper_inner(&f.ty, "Ref")
                            .map(|(_, id)| id.to_string() == *b_type_name)
                            .unwrap_or(false)
                });
                if matches && skip_first_match {
                    skip_first_match = false;
                    return false;
                }
                matches
            }).map(|(name, _)| syn::Ident::new(name, proc_macro2::Span::call_site()))
        } else {
            None
        };

        // --- Robust loss setup ---
        // With a loss the block accumulates its squared residual norm into
        // __block_cost, then contributes rho(s) to __cost and scales every
        // Hessian/gradient write by the weight __w = rho'(s). Without a loss,
        // every token below is empty and the emission is byte-identical.
        let loss_present = loss_expr.is_some();
        let m_cross: TokenStream2 = if loss_present {
            quote! { add_residual_cross_with_loss }
        } else {
            quote! { add_residual_cross }
        };
        // A write into the store names the entity by the marker's global
        // slot; the array resolves it (a map for a self block, a base for a
        // cross tile), so one sweep serves a whole store and a thread's
        // alike.
        let s_add: TokenStream2 = if loss_present {
            quote! { add_residual_with_loss }
        } else {
            quote! { add_residual }
        };
        // The same writes over the live positions of a span the row
        // touches in part.
        let s_add_at: TokenStream2 = if loss_present {
            quote! { add_residual_with_loss_at }
        } else {
            quote! { add_residual_at }
        };
        let m_cross_at: TokenStream2 = if loss_present {
            quote! { add_residual_cross_with_loss_at }
        } else {
            quote! { add_residual_cross_at }
        };
        // Build the finalize statements (compute rho, and for the gh path the
        // weight) from the loss expression, sharing the residual pipeline:
        // differentiate for the weight, then substitute + fast_atan + CSE.
        // The block accumulator lives at RESIDUAL precision (inferred from
        // the rows), not the block's: loss expressions mix it with model
        // fields, and a model can store f32 fields while solving f64
        // (blocks f64). Casts to #cast_type happen at the boundaries
        // (__w, __cost) instead.
        let block_cost_decl: TokenStream2 = if loss_present {
            quote! { let mut __block_cost = 0.0; }
        } else { quote! {} };
        let emit_loss = |want_weight: bool| -> syn::Result<TokenStream2> {
            let Some(loss_e) = &loss_expr else { return Ok(quote! {}); };
            let mut exprs = vec![loss_e.clone()];
            if want_weight { exprs.push(all_subs.fields.derivative(loss_e, LOSS_ARG_SYM)); }
            let group = exprs.len();
            apply_substitutions(&mut exprs, group, &all_subs, drop_wide);
            if fast_atan { replace_atan_fast(&mut exprs); }
            let (ints, simplified) = arael_sym::cse_scoped_wide(&exprs, wide);
            let stmts = cse_stmts(&ints, Some(""))?;
            let rho_code: Expr = parse_sym_code(&simplified[0].to_rust(""))?;
            let weight_stmt = if want_weight {
                let w_code: Expr = parse_sym_code(&simplified[1].to_rust(""))?;
                quote! { let __w = (#w_code) as #cast_type; }
            } else { quote! {} };
            let rho_add = cost_add(to_acc(quote! { (#rho_code) }));
            Ok(quote! {
                #(#stmts)*
                #weight_stmt
                #rho_add
            })
        };
        let loss_cost_finalize = emit_loss(false)?;
        let loss_gh_finalize = emit_loss(true)?;
        // The loss at zero rows, rho(0): what an instance the dead-branch
        // skip jumps over still adds to the cost, as the cost path's
        // rho(s) with every row zero does. None where it simplifies to
        // zero (a loss of the form s * f(s)); the built-in losses come out
        // zero when evaluated.
        let loss_off: Option<arael_sym::E> = loss_expr.as_ref().and_then(|loss_e| {
            let rho0 = loss_e.subs(LOSS_ARG_SYM, &arael_sym::constant(0.0)).simplify();
            (!rho0.is_zero()).then_some(rho0)
        });
        let loss_off_cost: Option<TokenStream2> = match (&loss_expr, &loss_off) {
            (Some(loss_e), Some(rho0)) => {
                let mut exprs = vec![loss_e.clone(), rho0.clone()];
                apply_substitutions(&mut exprs, 2, &all_subs, drop_wide);
                exprs.remove(0);
                if fast_atan { replace_atan_fast(&mut exprs); }
                let (ints, simplified) = arael_sym::cse_scoped_wide(&exprs, wide);
                let stmts = cse_stmts(&ints, Some(""))?;
                let rho_code: Expr = parse_sym_code(&simplified[0].to_rust(""))?;
                let rho_add = cost_add(to_acc(quote! { (#rho_code) }));
                Some(quote! { #(#stmts)* #rho_add })
            }
            _ => None,
        };
        // The same loss for the device head: rho for its cost kernel, rho
        // and the weight for its assembly kernel.
        let device_loss: Option<crate::device::DevLoss> = loss_expr.as_ref().map(|loss_e| {
            // rho and what follows it, of which the first `skip` are left out
            let cse = |mut exprs: Vec<arael_sym::E>, skip: usize| {
                let group = exprs.len();
                apply_substitutions(&mut exprs, group, &all_subs, drop_wide);
                exprs.drain(..skip);
                if fast_atan { replace_atan_fast(&mut exprs); }
                arael_sym::cse_scoped_wide(&exprs, wide)
            };
            let (cost_ints, mut rho) = cse(vec![loss_e.clone()], 0);
            let (gh_ints, mut gh) = cse(vec![loss_e.clone(), all_subs.fields.derivative(loss_e, LOSS_ARG_SYM)], 0);
            let w = gh.pop().unwrap();
            let off = loss_off.as_ref().map(|rho0| {
                let (ints, mut rho0) = cse(vec![loss_e.clone(), rho0.clone()], 1);
                (ints, rho0.pop().unwrap())
            });
            crate::device::DevLoss { cost: (cost_ints, rho.pop().unwrap()), gh: (gh_ints, gh.pop().unwrap(), w), off }
        });
        // calc_cost_table twin of a finished cost blob: identical
        // statements with the accumulator shadowed, so this constraint's
        // robustified cost (rho(s) under a loss, the raw row sum without)
        // lands on its label.
        let cost_of_label = from_acc(quote! { __cost });
        let ct_wrap = |blob: &TokenStream2| -> TokenStream2 {
            quote! {
                {
                    #cost_decl
                    #blob
                    *__table.entry(#label_literal).or_insert(0.0 as #cast_type) += #cost_of_label;
                }
            }
        };
        // Per-row cost accumulation: into __block_cost (the rows' own
        // precision, a few rows) under a loss, else the row squared at the
        // accumulator's precision into __cost.
        let row_acc = |r_ident: &syn::Ident| -> TokenStream2 {
            if loss_present {
                quote! { __block_cost += #r_ident * #r_ident; }
            } else {
                let r = to_acc(quote! { #r_ident });
                cost_add(quote! { #r * #r })
            }
        };

        // --- Cost-only code: differentiate FIRST, then apply substitutions, then CSE ---
        // Apply substitutions to residuals (cost-only, no derivatives)
        let mut cost_exprs = residual_exprs.clone();
        apply_substitutions(&mut cost_exprs, 1, &all_subs, drop_wide);
        if fast_atan { replace_atan_fast(&mut cost_exprs); }
        finish_batch(&mut cost_exprs, proc_macro2::Span::call_site(), false)?;
        let (cost_intermediates, cost_simplified) = arael_sym::cse_scoped_wide(&cost_exprs, wide);
        let mut cost_stmts = Vec::new();
        cost_stmts.push(block_cost_decl.clone());
        cost_stmts.extend(cse_stmts(&cost_intermediates, Some(""))?);
        for (ri, r) in cost_simplified.iter().enumerate() {
            let r_ident = syn::Ident::new(&format!("__r_{}", ri), proc_macro2::Span::call_site());
            let r_expr: Expr = parse_sym_code(&r.to_rust(""))?;
            let acc = row_acc(&r_ident);
            cost_stmts.push(quote! {
                let #r_ident= #r_expr;
                #acc
            });
        }
        cost_stmts.push(loss_cost_finalize);

        // --- Grad+hessian code with CSE ---
        // Collect all expressions: residuals + all derivatives (from originals, before substitution)
        let mut all_gh_exprs: Vec<arael_sym::E> = Vec::new();
        for r in &residual_exprs {
            all_gh_exprs.push(r.clone());
            for p in &param_strs {
                all_gh_exprs.push(all_subs.fields.derivative(r, p));
            }
        }
        // Apply substitutions AFTER differentiation, BEFORE CSE
        apply_substitutions(&mut all_gh_exprs, 1 + param_strs.len(), &all_subs, drop_wide);
        if fast_atan { replace_atan_fast(&mut all_gh_exprs); }
        // Dead-branch skip: when every row and derivative sits under one
        // `branch` condition with zero on its other side, the rows are all
        // zero off that side. Every branch on it then takes its on side,
        // and everything from the CSE statements to the writes runs behind
        // the condition, computed first from its own CSE. The Jacobian
        // rows keep the branches: a row is zero on the off side.
        let off_guard = off_branch_guard(&all_gh_exprs);
        let jac_exprs: Option<Vec<arael_sym::E>> =
            if jacobian && off_guard.is_some() { Some(all_gh_exprs.clone()) } else { None };
        let mut guard_code: Option<(Vec<TokenStream2>, Expr)> = None;
        // The same guard for the device head: its statements and condition.
        let mut device_guard: Option<(Vec<arael_sym::cse::Intermediate>, arael_sym::E)> = None;
        let (gh_intermediates, gh_simplified) = match &off_guard {
            Some((q, on)) => {
                // One CSE over the condition and the rows, so the rows
                // reuse what the condition computes: its statements run
                // before the test, the rows' behind it.
                let mut joint = vec![q.clone()];
                joint.extend(on.iter().cloned());
                finish_batch(&mut joint, proc_macro2::Span::call_site(), false)?;
                let ((pre, q_simplified), (rest, simplified)) =
                    arael_sym::cse::cse_guarded(&joint[0], &joint[1..], wide);
                guard_code = Some((cse_stmts(&pre, Some(""))?, parse_sym_code(&q_simplified.to_rust(""))?));
                device_guard = Some((pre, q_simplified));
                (rest, simplified)
            }
            None => {
                finish_batch(&mut all_gh_exprs, proc_macro2::Span::call_site(), false)?;
                arael_sym::cse_scoped_wide(&all_gh_exprs, wide)
            }
        };
        let (jac_intermediates, jac_simplified) = match jac_exprs {
            Some(mut exprs) => {
                finish_batch(&mut exprs, proc_macro2::Span::call_site(), false)?;
                arael_sym::cse_scoped_wide(&exprs, wide)
            }
            None => (gh_intermediates.clone(), gh_simplified.clone()),
        };
        // A `match` of the body whose arms leave partials zero that the
        // merged flags cannot see: at the top level of the statements the
        // rows, the loss and the writes are emitted inside its arms, each
        // over the arm's partials; nested in another switch the writes
        // alone dispatch on it after the math.
        let n_partials = param_strs.len();
        let partial_outputs: Vec<usize> = (0..residual_exprs.len())
            .flat_map(|ri| (0..n_partials).map(move |pi| ri * (1 + n_partials) + 1 + pi))
            .collect();
        let arm_writes = arm_writes(&gh_intermediates, &gh_simplified, &partial_outputs);
        let arm_index_code: Option<Expr> = match &arm_writes {
            Some(aw) => Some(parse_sym_code(&aw.index.to_rust(""))?),
            None => None,
        };
        let sink: Option<usize> = arm_writes.as_ref().and_then(|aw| aw.top_level);

        // The sequential sweep's statements and, for a threaded root, the
        // split-store sweep's: the same computes, the writes into the
        // store's slots, and no rereads (the model is never written there).
        let mut gh: Vec<GhStmt> = Vec::new();
        gh.push(GhStmt::Both(block_cost_decl.clone()));

        // Cross-block write targets: mutable access paths taken fresh at
        // every add_residual call (a temporary exclusive borrow, ending at
        // the statement). Aliased A/B slots (both refs resolving to one
        // entity) are sound automatically: the two writes are sequential
        // borrows of the same place, never simultaneous.
        let is_cross_block = !is_self_block && !is_triplet && !is_remote_block && !is_multi_cross;
        let (a_write_target, b_write_target): (Option<TokenStream2>, Option<TokenStream2>) = if is_cross_block {
            let b_type_name = b_type.as_ref().expect("cross block requires B");
            let a_hb = registry_lookup(&a_type)
                .and_then(|l| l.self_block_field.clone())
                .ok_or_else(|| syn::Error::new_spanned(&struct_ident,
                    format!("type `{}` must declare a `SelfBlock<Self>` field (cross-block participants need a self-block)", a_type)))?;
            let b_hb = registry_lookup(b_type_name)
                .and_then(|l| l.self_block_field.clone())
                .ok_or_else(|| syn::Error::new_spanned(&struct_ident,
                    format!("type `{}` must declare a `SelfBlock<Self>` field (cross-block participants need a self-block)", b_type_name)))?;
            let a_hb_ident = syn::Ident::new(&a_hb, proc_macro2::Span::call_site());
            let b_hb_ident = syn::Ident::new(&b_hb, proc_macro2::Span::call_site());
            let a_var_id = a_var_ident_for_block.as_ref()
                .ok_or_else(|| syn::Error::new_spanned(&struct_ident,
                    "cross-block constraint missing A-var binding"))?;
            let b_var_id = b_var_ident_for_block.as_ref()
                .ok_or_else(|| syn::Error::new_spanned(&struct_ident,
                    "cross-block constraint missing B-var binding"))?;
            let a_target: TokenStream2 = if is_root_level_cross {
                // A is a Ref entity: index the owning collection directly.
                let access = entity_access_expr(&a_var_id.to_string())?;
                quote! { #access.#a_hb_ident }
            } else {
                // Nested cross: A is the parent (`__item`, the outer loop's
                // &mut item); its block is a field disjoint from the frines
                // collection the inner loop iterates.
                quote! { __item.#a_hb_ident }
            };
            let b_access = entity_access_expr(&b_var_id.to_string())?;
            let b_target: TokenStream2 = quote! { #b_access.#b_hb_ident };
            (Some(a_target), Some(b_target))
        } else { (None, None) };

        // Remote (dotted-path) block write target: the block lives on a
        // Ref-resolved entity (e.g. `pose.hb_pose`); write through its
        // owning collection slot, fresh per call.
        let remote_target_write: Option<TokenStream2> = if is_remote_block {
            let (ref_field_name, _, _) = remote_block_info.as_ref().unwrap();
            let access = entity_access_expr(ref_field_name)?;
            Some(quote! { #access.#block_ident })
        } else { None };

        // The constraint's block writes, in the order the rows emit them.
        let self_block_of = |ty: &str| registry_lookup(ty).and_then(|l| l.self_block_field.clone());
        let block_ident_of = |f: &str| syn::Ident::new(f, proc_macro2::Span::call_site());
        let mut plan: Vec<BlockWrite> = Vec::new();
        if is_triplet {
            // `coo`: per-entity SelfBlock writes grad + within-entity
            // diagonals; the COO list gets only cross-entity pairs.
            for (var_id, type_id, start, count) in &triplet_entities {
                let ty = type_id.to_string();
                let hb = self_block_of(&ty).ok_or_else(|| syn::Error::new_spanned(&struct_ident,
                    format!("type `{}` must declare a `SelfBlock<Self>` field (required as a `coo` participant)", type_id)))?;
                let (hb_ident, access) = (block_ident_of(&hb), entity_access_expr(&var_id.to_string())?);
                plan.push(BlockWrite::Own { ty, field: hb, target: quote! { #access.#hb_ident }, place: quote! { #var_id.#hb_ident }, start: *start, count: *count });
            }
            plan.push(BlockWrite::Coo { spans: triplet_entities.iter().map(|(_, _, s, c)| (*s, *c)).collect() });
        } else if is_multi_cross {
            // Multi-cross: per-entity SelfBlock writes (the root through
            // `self`, a remote primary through its target path, after the
            // others) and one write per declared CrossBlock, which together
            // cover every unordered pair of entities (verified by the
            // routing build).
            let root_ident_str = root_name.to_string();
            let remote_target_type: Option<String> = if is_remote_block {
                remote_block_info.as_ref().map(|(_, _, t)| t.clone())
            } else { None };
            let mut remote_write: Option<BlockWrite> = None;
            for (var_id, type_id, start, count) in &triplet_entities {
                let ty = type_id.to_string();
                let (start, count) = (*start, *count);
                if ty == root_ident_str {
                    let hb = self_block_of(&ty).ok_or_else(|| syn::Error::new_spanned(&struct_ident,
                        format!("root type `{}` must declare a `SelfBlock<Self>` field (required as implicit multi-cross participant)", type_id)))?;
                    let hb_ident = block_ident_of(&hb);
                    plan.push(BlockWrite::Own { ty, field: hb, target: quote! { self.#hb_ident }, place: quote! { self.#hb_ident }, start, count });
                } else if remote_target_type.as_deref() == Some(ty.as_str()) {
                    let rtw = remote_target_write.as_ref().unwrap();
                    let field = self_block_of(&ty).unwrap_or_default();
                    let rv = block_ident_of(&remote_block_info.as_ref().unwrap().0);
                    remote_write = Some(BlockWrite::Own { ty, field, target: quote! { #rtw }, place: quote! { #rv.#block_ident }, start, count });
                } else {
                    let hb = self_block_of(&ty).ok_or_else(|| syn::Error::new_spanned(&struct_ident,
                        format!("type `{}` must declare a `SelfBlock<Self>` field (required as multi-cross participant)", type_id)))?;
                    let (hb_ident, access) = (block_ident_of(&hb), entity_access_expr(&var_id.to_string())?);
                    plan.push(BlockWrite::Own { ty, field: hb, target: quote! { #access.#hb_ident }, place: quote! { #var_id.#hb_ident }, start, count });
                }
            }
            plan.extend(remote_write);
            for route in &multi_cross_routing {
                let block = &route.block_ident;
                // A parent-owned tile is written through the parent prefix
                // binding, a field disjoint from the iterated collection.
                let (target, holder): (TokenStream2, String) = if route.parent_owned {
                    let ctn = nested_container(&cross_prefix);
                    let pt = find_containing_parent(&root_name.to_string(), &sc.struct_name)
                        .unwrap_or_else(|| sc.struct_name.clone());
                    (quote! { #ctn.#block }, pt)
                } else {
                    (quote! { __frine.#block }, sc.struct_name.clone())
                };
                // A shared tile linking two sides of a three-way constraint
                // gives the planner a pair to try without walking the children.
                if route.parent_owned && !uses_coo {
                    let a = &triplet_entities[route.a_idx].1;
                    let b = &triplet_entities[route.b_idx].1;
                    if a != b && triplet_entities.iter().any(|(_, ty, _, _)| ty != a && ty != b) {
                        grouping_fields.insert((holder.clone(), block.to_string()));
                    }
                }
                plan.push(BlockWrite::Cross {
                    holder, field: block.to_string(), target,
                    a: (route.a_start, route.a_count), b: (route.b_start, route.b_count),
                });
            }
        } else if is_remote_block {
            let rtw = remote_target_write.as_ref().unwrap();
            let rty = remote_block_info.as_ref().unwrap().2.clone();
            let rv = block_ident_of(&remote_block_info.as_ref().unwrap().0);
            plan.push(BlockWrite::Own { ty: rty, field: block_ident.to_string(), target: quote! { #rtw }, place: quote! { #rv.#block_ident }, start: 0, count: n_params });
        } else if is_self_block && is_root_joined {
            // Root-coupled self-primary: [hb, root.hbt] or a
            // `root.<selfblock>` primary, the partials [self..., joined...],
            // either span possibly absent (a param-less entity has no self
            // entry; `root.<selfblock>` never has one). Up to three writes
            // preserve every J^T J pair: the self block, the joined
            // entity's block (a field disjoint from the iterated
            // collection), and for `[hb, coo]` the (self, joined) pairs.
            let self_entry = triplet_entities.iter().find(|(v, _, _, _)| *v == "__item").cloned();
            let joined_entry = triplet_entities.iter().find(|(v, _, _, _)| *v != "__item").cloned();
            let joined_hb = self_block_of(&joined_type)
                .ok_or_else(|| syn::Error::new_spanned(&struct_ident,
                    format!("`{}` must declare a `SelfBlock<Self>` field (required as coupled participant)", joined_type)))?;
            if let Some(named) = &root_self_primary
                && *named != joined_hb {
                return Err(syn::Error::new_spanned(&struct_ident,
                    format!("`root.{}` does not name the root's `SelfBlock<Self>` \
                             field (which is `{}`)", named, joined_hb)));
            }
            let joined_hb_ident = block_ident_of(&joined_hb);
            if let Some((_, _, s, c)) = &self_entry {
                plan.push(BlockWrite::Own { ty: a_type.clone(), field: block_ident.to_string(), target: quote! { __item.#block_ident }, place: quote! { __item.#block_ident }, start: *s, count: *c });
            }
            if let Some((_, _, s, c)) = &joined_entry {
                plan.push(BlockWrite::Own { ty: joined_type.clone(), field: joined_hb.clone(), target: quote! { #joined_accessor.#joined_hb_ident }, place: quote! { #joined_accessor.#joined_hb_ident }, start: *s, count: *c });
            }
            let owns_coo = root_triplet_field.is_some() || parent_triplet.is_some();
            if let (true, Some((_, _, ss, sc_)), Some((_, _, js, jc))) = (owns_coo, &self_entry, &joined_entry) {
                plan.push(BlockWrite::Coo { spans: vec![(*ss, *sc_), (*js, *jc)] });
            }
        } else if is_self_block {
            plan.push(BlockWrite::Own { ty: a_type.clone(), field: block_ident.to_string(), target: quote! { __item.#block_ident }, place: quote! { __item.#block_ident }, start: 0, count: n_params });
        } else {
            // CrossBlock: A's and B's self blocks take their gradients and
            // diagonals, the cross block the A-B rectangle: the
            // constraint's own block, or the shared parent-owned block
            // reached through the prefix binding (a field disjoint from the
            // iterated collection, so the borrow splits cleanly).
            let a_hb_name = self_block_of(&a_type).unwrap_or_default();
            let b_ty = b_type.clone().unwrap_or_default();
            let b_hb_name = self_block_of(&b_ty).unwrap_or_default();
            let (a_target, b_target) = (a_write_target.clone().unwrap(), b_write_target.clone().unwrap());
            // in the walk: a ref's bound local (A of a nested cross
            // constraint is the parent, `__item`)
            let (a_hb_ident, b_hb_ident) = (block_ident_of(&a_hb_name), block_ident_of(&b_hb_name));
            let a_place = if is_root_level_cross {
                let v = a_var_ident_for_block.as_ref().unwrap();
                quote! { #v.#a_hb_ident }
            } else {
                a_target.clone()
            };
            let b_var = b_var_ident_for_block.as_ref().unwrap();
            plan.push(BlockWrite::Own { ty: a_type.clone(), field: a_hb_name, target: a_target, place: a_place, start: 0, count: a_param_count });
            plan.push(BlockWrite::Own { ty: b_ty, field: b_hb_name, target: b_target, place: quote! { #b_var.#b_hb_ident }, start: a_param_count, count: b_param_count });
            let (cross_target, cross_holder): (TokenStream2, String) = if let Some(pc) = &parent_cross {
                let ctn = nested_container(&cross_prefix);
                (quote! { #ctn.#block_ident }, pc.parent_type.clone())
            } else {
                (quote! { __frine.#block_ident }, sc.struct_name.clone())
            };
            plan.push(BlockWrite::Cross {
                holder: cross_holder, field: block_ident.to_string(), target: cross_target,
                a: (0, a_param_count), b: (a_param_count, b_param_count),
            });
        }

        // The dead-branch condition's own statements; everything from here
        // to the deferred writes is skipped when the test is off.
        if let Some((q_stmts, _)) = &guard_code {
            for s in q_stmts { gh.push(GhStmt::Both(s.clone())); }
        }
        let skip_split = gh.len();
        // The statements before a sunk match; the rest go inside its arms.
        let cse_head = match sink {
            Some(m) => &gh_intermediates[..m],
            None => &gh_intermediates[..],
        };
        for s in cse_stmts(cse_head, Some(""))? { gh.push(GhStmt::Both(s)); }

        // Pre-residual setup for the `[hb, coo]` forms (joined to the
        // root or to the parent): build __all_idx (concatenation of entity
        // param indices, self-first, joined co-entity second) and
        // __entity_offsets once per __item iteration, so per-residual
        // Coo::add_residual_cross calls can pass them directly.
        if is_root_triplet_self || parent_triplet.is_some() {
            let self_layout = registry_lookup(&sc.struct_name)
                .ok_or_else(|| syn::Error::new_spanned(&struct_ident,
                    format!("type `{}` not in registry", sc.struct_name)))?;
            let joined_layout = registry_lookup(&joined_type)
                .ok_or_else(|| syn::Error::new_spanned(&struct_ident,
                    format!("coupled type `{}` not in registry", joined_type)))?;
            // param_slots walks #[arael(component)] fields, so component
            // params are wired into the span like direct ones.
            let _ = (&self_layout, &joined_layout);
            let mut self_count = 0usize;
            let mut self_idx_stmts: Vec<TokenStream2> = Vec::new();
            for slot in param_slots(&sc.struct_name) {
                let size = param_slot_size(&slot.sft);
                if size == 0 { continue; }
                let offset = self_count;
                let end = offset + size;
                let access = slot_access(quote! { __item }, &slot.path);
                self_idx_stmts.push(quote! {
                    #access.write_indices(&mut __all_idx[#offset..#end]);
                });
                self_count += size;
            }
            let mut joined_count = 0usize;
            let mut joined_idx_stmts: Vec<TokenStream2> = Vec::new();
            for slot in param_slots(&joined_type) {
                let size = param_slot_size(&slot.sft);
                if size == 0 { continue; }
                let offset = self_count + joined_count;
                let end = offset + size;
                let access = slot_access(joined_accessor.clone(), &slot.path);
                joined_idx_stmts.push(quote! {
                    #access.write_indices(&mut __all_idx[#offset..#end]);
                });
                joined_count += size;
            }
            let total = self_count + joined_count;
            let sc_u32 = self_count as u32;
            let total_u32 = total as u32;
            gh.push(GhStmt::Seq(quote! {
                let mut __all_idx = [0u32; #total];
                #(#self_idx_stmts)*
                #(#joined_idx_stmts)*
                let __entity_offsets: [u32; 3] = [0u32, #sc_u32, #total_u32];
            }));
        }

        // The block of an entity around the innermost loop takes the rows
        // of all of it, and is summed on the sweep's stack: in the scalar
        // the rows are computed in, or wide under `wide_sums`.
        let sums_wide = wide_sums || (precision == "f32" && rows_are_wide(&residual_exprs, &all_subs, drop_wide));
        let innermost = if is_self_block { "__item" } else { "__frine" };
        let sum_writes = std::cell::RefCell::new(SumWrites::default());
        let summed = |arr: &syn::Ident, target: &TokenStream2, entries: usize, a: &[usize], b: &[usize]| -> Option<TokenStream2> {
            let mut inner = false;
            each_ident(target, &mut |id| inner |= id == innermost || inner_index_copies.contains(&id.to_string()));
            (!inner && entries <= MAX_SUM_ENTRIES).then(|| {
                let k = block_sums.borrow_mut().of(arr, target, sums_wide);
                sum_writes.borrow_mut().include(k, SumWrites::mask(a), (!b.is_empty()).then(|| SumWrites::mask(b)));
                let sum = BlockSums::local(k);
                quote! { #sum.at(&mut __store.#arr, __split, #target.slot() as usize) }
            })
        };

        // The epilogue of the sweep: the rows (residual, cost, partials and
        // the block writes), the loss finalize and the deferred writes.
        // `flags` are the zero flags of the batch outputs for one arm of a
        // sunk match; without them the merged flags, and the writes
        // dispatch on a nested match when there is one.
        // `consts`: inside a sunk arm, the names the arm binds to constants
        // and what folds to a constant under them; the rows read them as
        // the constants they are.
        let epilogue = |flags: Option<&[bool]>, consts: &[(E, E)]| -> syn::Result<Vec<TokenStream2>> {
        let mut out: Vec<TokenStream2> = Vec::new();
        let mut deferred: Vec<TokenStream2> = Vec::new();
        let mut idx = 0;
        // Remote-block constraints write only through the target path (plus
        // per-frine cross blocks in multi-cross mode): emit ALL rows'
        // computes first and defer the writes to the end, in original
        // order. Reads are then never interrupted, so no reread bindings
        // are needed (the old code cached one &mut across rows; per-row
        // re-resolution measurably regressed the band bench). Measured
        // remote-only: extending deferral to the other families regressed
        // the sparse bench, so they keep the interleaved compute/write
        // shape with per-row rereads.
        // A loss forces deferral: every write is scaled by __w = rho'(s),
        // which is only known once __block_cost has summed all rows.
        let defer_writes = is_remote_block || loss_present;
        for ri in 0..n_residuals {
            // Residual rows interleave reads (residual + derivative
            // evaluation through shared borrows) and writes (temporary
            // exclusive borrows into the resolved collections). The writes
            // end the previous row's shared borrows, so every row after the
            // first re-establishes the ref bindings.
            if ri > 0 && !resolve_reread_stmts.is_empty() && !defer_writes {
                out.push(quote! { #(#resolve_reread_stmts)* });
            }
            let r_ident = syn::Ident::new(&format!("__r_{}", ri), proc_macro2::Span::call_site());
            let under = |e: &E| if consts.is_empty() { e.clone() } else { e.substitute(consts) };
            let r_expr: Expr = parse_sym_code(&under(&gh_simplified[idx]).to_rust(""))?;
            // Accumulate the cost alongside the derivatives: the residual
            // value is already in hand, so the fused calc_cost_grad_hessian_*
            // entry points get the cost for free (saves a separate cost-only
            // model evaluation in the LM loop). Under a loss this sums into
            // __block_cost = |r|^2 instead, and rho(s) is added to __cost once.
            let acc = row_acc(&r_ident);
            out.push(quote! {
                let #r_ident= #r_expr;
                #acc
            });
            idx += 1;
            // The leading argument every accumulation call passes: the residual
            // cast to the block type, prefixed by the weight when a loss is on.
            let wr: TokenStream2 = if loss_present {
                quote! { __w, #r_ident as #cast_type }
            } else {
                quote! { #r_ident as #cast_type }
            };
            // A cross write takes no residual: only the weight, when a
            // loss is on.
            let w_only: TokenStream2 = if loss_present { quote! { __w, } } else { quote! {} };

            // Structurally-zero derivatives (residual does not touch the
            // parameter) are known post-simplify: skip their declarations,
            // inline 0.0 literals where a full-width slice is still needed,
            // and elide whole block calls when an entity's span is all
            // zeros -- the accumulated contribution would be exactly 0.
            let row_first = idx;
            let mut merged_zero: Vec<bool> = Vec::with_capacity(n_params);
            for pi in 0..n_params {
                let e = under(&gh_simplified[idx]);
                let zero = match flags {
                    Some(f) => f[idx] || e.is_zero(),
                    None => e.is_zero(),
                };
                merged_zero.push(zero);
                if !zero {
                    let dr_ident = syn::Ident::new(&format!("__dr_{}_{}", ri, pi), proc_macro2::Span::call_site());
                    let dr_expr: Expr = parse_sym_code(&e.to_rust(""))?;
                    out.push(quote! { let #dr_ident= #dr_expr; });
                }
                idx += 1;
            }
            // The row's writes: once over the flags in hand, or once per
            // arm of the dispatch match over the arm's flags (a partial
            // zero in the merged flags is zero in every arm, so every
            // partial a variant reads is declared). Either way a span
            // the row touches in part is written over its live positions.
            let variants: Vec<(Vec<bool>, bool)> = match (flags, &arm_writes) {
                (Some(_), _) | (None, None) => vec![(merged_zero.clone(), true)],
                (None, Some(aw)) => aw.arms.iter()
                    .map(|f| (f[row_first..row_first + n_params].to_vec(), true))
                    .collect(),
            };
            let mut variant_writes: Vec<TokenStream2> = Vec::with_capacity(variants.len());
            for (dr_zero, masked) in &variants {
                let masked = *masked;
                let dr_f64: Vec<TokenStream2> = (0..n_params).map(|pi| {
                    if dr_zero[pi] {
                        quote! { 0.0 as #cast_type }
                    } else {
                        let dr_ident = syn::Ident::new(&format!("__dr_{}_{}", ri, pi), proc_macro2::Span::call_site());
                        quote! { #dr_ident as #cast_type }
                    }
                }).collect();
                let span_zero = |start: usize, count: usize| -> bool {
                    count == 0 || dr_zero[start..start + count].iter().all(|&z| z)
                };
                // A self-block write over an entity's span: nothing for a span
                // of zeros, the plain call over a live span, and in an arm
                // variant the `_at` call over the live positions of a mixed
                // span.
                let self_write = |arr: &syn::Ident, slot: TokenStream2, start: usize, count: usize| -> TokenStream2 {
                    if span_zero(start, count) { return quote! {}; }
                    let live: Vec<usize> = (0..count).filter(|&i| !dr_zero[start + i]).collect();
                    let sum = summed(arr, &slot, count * count, &live, &[]);
                    if !masked || live.len() == count {
                        let entity_dr = &dr_f64[start..start + count];
                        match sum {
                            Some(sum) => quote! { #sum.#s_add(#wr, &[#(#entity_dr),*]); },
                            None => quote! {
                                __store.#arr.#s_add(__split,
                                    #slot.slot() as usize, #wr, &[#(#entity_dr),*]);
                            },
                        }
                    } else {
                        let vals = live.iter().map(|&i| &dr_f64[start + i]);
                        match sum {
                            Some(sum) => quote! { #sum.#s_add_at(#wr, &[#(#vals),*], &[#(#live),*]); },
                            None => quote! {
                                __store.#arr.#s_add_at(__split,
                                    #slot.slot() as usize, #wr, &[#(#vals),*], &[#(#live),*]);
                            },
                        }
                    }
                };
                // The same for a cross tile over two spans.
                let cross_write = |arr: &syn::Ident, target: TokenStream2,
                                   a_start: usize, a_count: usize, b_start: usize, b_count: usize| -> TokenStream2 {
                    if span_zero(a_start, a_count) || span_zero(b_start, b_count) { return quote! {}; }
                    let live_a: Vec<usize> = (0..a_count).filter(|&i| !dr_zero[a_start + i]).collect();
                    let live_b: Vec<usize> = (0..b_count).filter(|&i| !dr_zero[b_start + i]).collect();
                    let tile = summed(arr, &target, a_count * b_count, &live_a, &live_b).unwrap_or_else(||
                        quote! { __store.#arr.block_mut(__split,#target.slot() as usize) });
                    if !masked || (live_a.len() == a_count && live_b.len() == b_count) {
                        let dr_a = &dr_f64[a_start..a_start + a_count];
                        let dr_b = &dr_f64[b_start..b_start + b_count];
                        quote! {
                            #tile
                                .#m_cross(#w_only &[#(#dr_a),*], &[#(#dr_b),*]);
                        }
                    } else {
                        let va = live_a.iter().map(|&i| &dr_f64[a_start + i]);
                        let vb = live_b.iter().map(|&i| &dr_f64[b_start + i]);
                        quote! {
                            #tile
                                .#m_cross_at(#w_only &[#(#va),*], &[#(#live_a),*], &[#(#vb),*], &[#(#live_b),*]);
                        }
                    }
                };
                // The row's writes, as the plan lists them: a self block
                // write over an entity's span, a cross tile write over two,
                // the `coo` pairs when two spans are live.
                let writes: TokenStream2 = plan.iter().map(|w| match w {
                    BlockWrite::Own { ty, field, target, start, count, .. } =>
                        self_write(&store_array_ident(ty, field), target.clone(), *start, *count),
                    BlockWrite::Cross { holder, field, target, a, b } =>
                        cross_write(&store_array_ident(holder, field), target.clone(), a.0, a.1, b.0, b.1),
                    BlockWrite::Coo { spans } => {
                        if spans.iter().filter(|(s, c)| !span_zero(*s, *c)).count() <= 1 {
                            quote! {}
                        } else {
                            quote! {
                                __store.__coo.#m_cross(
                                    #w_only
                                    &__all_idx,
                                    &[#(#dr_f64),*],
                                    &__entity_offsets,
                                );
                            }
                        }
                    }
                }).collect();
                variant_writes.push(writes);
            }
            // One variant: its writes as they are. Several: a `match` on
            // the select index picks the arm's. The math's match on it may be
            // in an arm of another switch. Where that arm is not taken the
            // index can be anything, out of range or not an integer, and the
            // writes of every arm fit: an output is zero in one only if it is
            // zero on the other switch's other sides too.
            let writes: TokenStream2 = match (flags, &arm_writes, &arm_index_code) {
                (None, Some(aw), Some(index_code)) if !variant_writes.iter().all(|w| w.is_empty()) => {
                    let (rest, numbered) = variant_writes.split_last().unwrap();
                    let arms = numbered.iter().enumerate().map(|(k, w)| {
                        let k = proc_macro2::Literal::i64_unsuffixed(k as i64);
                        quote! { Some(#k) => { #w } }
                    });
                    quote! { match (#index_code).try_select_index() { #(#arms)* _ => { #rest } } }
                }
                (None, Some(_), _) => quote! {},
                _ => variant_writes.pop().unwrap(),
            };
            if !writes.is_empty() {
                if defer_writes { deferred.push(writes); } else { out.push(writes); }
            }
        }

        // Finalize the loss before the deferred writes: __cost += rho(s) and
        // let __w = rho'(s), which every deferred write below scales by.
        out.push(loss_gh_finalize.clone());
        out.extend(deferred);
        Ok(out)
        };

        match sink {
            Some(m) => {
                // The sunk match: each arm holds its own statements, its
                // values as lets, the statements after the match and the
                // epilogue over the arm's partials. An index past the arms
                // panics as the fused match did.
                let aw = arm_writes.as_ref().unwrap();
                let index_code = arm_index_code.as_ref().unwrap();
                let arael_sym::cse::Intermediate::Match { names, arms, default, .. } = &gh_intermediates[m]
                    else { unreachable!() };
                let mut arm_blocks: Vec<TokenStream2> = Vec::new();
                for (k, arm) in arms.iter().chain(default.iter()).enumerate() {
                    let inters = cse_stmts(&arm.inters, Some(""))?;
                    // A value the arm binds to a constant is folded into
                    // the statements after the match and the rows, not
                    // bound: what a partial the arm does not have
                    // multiplies is gone rather than computed.
                    let mut consts: Vec<(E, E)> = Vec::new();
                    let mut lets: Vec<TokenStream2> = Vec::new();
                    for (name, value) in names.iter().zip(&arm.values) {
                        if matches!(value.as_ref(), arael_sym::Expr::Const(_)) {
                            consts.push((arael_sym::symbol(name), value.clone()));
                            continue;
                        }
                        let id = syn::Ident::new(name, proc_macro2::Span::call_site());
                        let e: Expr = parse_sym_code(&value.to_rust(""))?;
                        lets.push(quote! { let #id = #e; });
                    }
                    let after = fold_arm_consts(&gh_intermediates[m + 1..], &mut consts)?;
                    let body = epilogue(Some(&aw.arms[k]), &consts)?;
                    let pat = if k < arms.len() {
                        let lit = proc_macro2::Literal::i64_unsuffixed(k as i64);
                        quote! { #lit }
                    } else {
                        quote! { _ }
                    };
                    arm_blocks.push(quote! {
                        #pat => { #(#inters)* #(#lets)* #(#after)* #(#body)* }
                    });
                }
                let rest = if default.is_some() {
                    quote! {}
                } else {
                    let n = arms.len();
                    quote! { _ => panic!("select index {} out of range 0..{}", __sel, #n) }
                };
                gh.push(GhStmt::Seq(quote! {
                    { let __sel = (#index_code).select_index(); match __sel { #(#arm_blocks)* #rest } }
                }));
            }
            None => {
                for s in epilogue(None, &[])? { gh.push(GhStmt::Seq(s)); }
            }
        }
        if let Some((_, q_code)) = &guard_code {
            // Off that side every row is zero, so the rows' cost and the
            // writes contribute nothing; the loss still adds its value at
            // zero, rho(0), where that is not zero. A NaN condition is
            // off, as in `branch`.
            let tail = gh.split_off(skip_split);
            let (tail_seq, _) = split_gh(&tail);
            let off = loss_off_cost.as_ref().map(|c| quote! { else { #c } });
            gh.push(GhStmt::Seq(
                quote! { if (#q_code) >= 0.0 { #(#tail_seq)* } #off },
            ));
        }
        let (gh_stmts, _) = split_gh(&gh);

        // --- Jacobian code: same intermediates + residuals + derivatives, push rows ---
        let mut jac_stmts = Vec::new();
        if jacobian {
            // Reuse the same CSE'd expressions
            jac_stmts.extend(cse_stmts(&jac_intermediates, Some(""))?);
            // Under a robust loss, rows and entries are scaled by
            // sqrt(rho'(s)) -- the same weight the gradient/Hessian
            // assembly applies -- so J^T J and 2 J^T r reproduce the
            // assembled Gauss-Newton system. Residuals come first (the
            // weight needs the whole block's s), then the rows.
            let (jac_w_finalize, row_scale): (TokenStream2, TokenStream2) = if loss_present {
                let loss_e = loss_expr.as_ref().unwrap();
                let mut exprs = vec![loss_e.clone(), all_subs.fields.derivative(loss_e, LOSS_ARG_SYM)];
                apply_substitutions(&mut exprs, 2, &all_subs, drop_wide);
                exprs.remove(0);
                if fast_atan { replace_atan_fast(&mut exprs); }
                let (ints, simplified) = arael_sym::cse_scoped_wide(&exprs, wide);
                let stmts = cse_stmts(&ints, Some(""))?;
                let w_code: Expr = parse_sym_code(&simplified[0].to_rust(""))?;
                (
                    quote! {
                        #(#stmts)*
                        let __jac_sw = (((#w_code) as #cast_type).max(0.0 as #cast_type)).sqrt();
                    },
                    quote! { * __jac_sw },
                )
            } else {
                (quote! {}, quote! {})
            };
            if loss_present {
                jac_stmts.push(quote! { let mut __block_cost = 0.0; });
            }
            let mut push_stmts: Vec<TokenStream2> = Vec::new();
            let mut jidx = 0;
            for ri in 0..n_residuals {
                let r_ident = syn::Ident::new(&format!("__r_{}", ri), proc_macro2::Span::call_site());
                let r_expr: Expr = parse_sym_code(&jac_simplified[jidx].to_rust(""))?;
                jac_stmts.push(quote! { let #r_ident= #r_expr; });
                if loss_present {
                    jac_stmts.push(quote! { __block_cost += #r_ident * #r_ident; });
                }
                jidx += 1;

                let mut dr_idents = Vec::new();
                for pi in 0..n_params {
                    let dr_ident = syn::Ident::new(&format!("__dr_{}_{}", ri, pi), proc_macro2::Span::call_site());
                    let dr_expr: Expr = parse_sym_code(&jac_simplified[jidx].to_rust(""))?;
                    jac_stmts.push(quote! { let #dr_ident= #dr_expr; });
                    dr_idents.push(dr_ident);
                    jidx += 1;
                }
                let dr_f64: Vec<TokenStream2> = dr_idents.iter().map(|d| quote! { (#d as #cast_type) #row_scale }).collect();
                push_stmts.push(quote! {
                    __jac_rows.push(arael::model::JacobianRow {
                        constraint: __jac_cid,
                        label: #label_literal,
                        residual: (#r_ident as #cast_type) #row_scale,
                        entries: arael::model::jacobian_entries(&__jac_idx, &[#(#dr_f64),*]),
                    });
                });
            }
            jac_stmts.push(jac_w_finalize);
            jac_stmts.extend(push_stmts);
        }

        // Build index setup code — separate A (parent) and B (ref) indices.
        // The slot walk folds `#[arael(component)]` params in serialize order.
        let mut a_idx_stmts = Vec::new();
        let mut b_idx_stmts = Vec::new();
        {
            let a_item = if is_self_block {
                syn::Ident::new("__item", proc_macro2::Span::call_site())
            } else if let Some(pc) = &parent_cross
                && let Some((ra, _)) = &pc.parent_refs {
                syn::Ident::new(ra, proc_macro2::Span::call_site())
            } else if is_root_level_cross {
                // For root-level cross, A-type ref is the first Ref<A> field on the constraint struct
                let struct_layout = registry_lookup(&sc.struct_name);
                let a_ref_field = struct_layout.as_ref().and_then(|l| {
                    l.ref_paths.iter().find(|(field_name, _)| {
                        fields.named.iter().any(|f| {
                            f.ident.as_ref().map(|i| i.to_string()) == Some(field_name.clone())
                                && extract_wrapper_inner(&f.ty, "Ref")
                                    .map(|(_, id)| *id == a_type)
                                    .unwrap_or(false)
                        })
                    }).map(|(name, _)| name.clone())
                }).unwrap_or_else(|| a_type.to_lowercase());
                syn::Ident::new(&a_ref_field, proc_macro2::Span::call_site())
            } else {
                syn::Ident::new("__item", proc_macro2::Span::call_site())
            };
            let mut offset = 0usize;
            for slot in param_slots(&a_type) {
                let size = param_slot_size(&slot.sft);
                let end = offset + size;
                let access = slot_access(quote! { #a_item }, &slot.path);
                a_idx_stmts.push(quote! {
                    #access.write_indices(&mut __a_idx[#offset..#end]);
                });
                offset = end;
            }
        }
        if let Some(ref b_type_name) = b_type
            && let Some(b_layout) = registry_lookup(b_type_name) {
                // Find ref field matching B type. Parent-refs form: the
                // parent's chosen B ref field directly.
                let struct_layout_b = registry_lookup(&sc.struct_name);
                let ref_paths_b = struct_layout_b.as_ref().map(|l| l.ref_paths.clone()).unwrap_or_default();
                // For root-level cross where A==B, the first ref is used for A,
                // so skip it to find B's ref (the second one of the same type)
                let mut skip_first_match = is_root_level_cross && a_type == *b_type_name;
                let b_ref_field = if let Some(pc) = &parent_cross
                    && let Some((_, rb)) = &pc.parent_refs {
                    Some((rb.clone(), String::new()))
                } else {
                    ref_paths_b.iter().find(|(field_name, _)| {
                        let matches = fields.named.iter().any(|f| {
                            f.ident.as_ref().map(|i| i.to_string()) == Some(field_name.clone())
                                && extract_wrapper_inner(&f.ty, "Ref")
                                    .map(|(_, id)| id.to_string() == *b_type_name)
                                    .unwrap_or(false)
                        });
                        if matches && skip_first_match {
                            skip_first_match = false;
                            return false; // skip first match (used for A)
                        }
                        matches
                    }).cloned()
                };
                if let Some((b_field_name, _)) = &b_ref_field {
                    let b_var_ident = syn::Ident::new(b_field_name, proc_macro2::Span::call_site());
                    let _ = &b_layout;
                    let mut offset = 0usize;
                    for slot in param_slots(b_type_name) {
                        let size = param_slot_size(&slot.sft);
                        let end = offset + size;
                        let access = slot_access(quote! { #b_var_ident }, &slot.path);
                        b_idx_stmts.push(quote! {
                            #access.write_indices(&mut __b_idx[#offset..#end]);
                        });
                        offset = end;
                    }
                }
            }

        let a_param_count = param_total(&a_type);
        let b_param_count = b_type.as_ref().map(|b| param_total(b)).unwrap_or(0);

        // `coo`: build the flat index array from all ref fields.
        // Entity span layout is computed above for gh_stmts; here we emit the
        // write_indices() calls per-param-field.
        let mut triplet_idx_stmts: Vec<TokenStream2> = Vec::new();
        let mut triplet_param_count = 0usize;
        if is_triplet || is_multi_cross {
            let struct_layout = registry_lookup(&sc.struct_name);
            let ref_paths = struct_layout.as_ref().map(|l| l.ref_paths.clone()).unwrap_or_default();
            let mut used = std::collections::HashSet::new();
            for (field_name, _) in &ref_paths {
                if !used.insert(field_name.clone()) { continue; }
                if let Some(field) = fields.named.iter().find(|f|
                    f.ident.as_ref().map(|i| i.to_string()) == Some(field_name.clone()))
                    && let Some((_, inner_ident)) = extract_wrapper_inner(&field.ty, "Ref") {
                        let type_name = inner_ident.to_string();
                        if registry_lookup(&type_name).is_some() {
                            let var_ident = syn::Ident::new(field_name, proc_macro2::Span::call_site());
                            for slot in param_slots(&type_name) {
                                let size = param_slot_size(&slot.sft);
                                if size == 0 { continue; }
                                let offset = triplet_param_count;
                                let end = offset + size;
                                let access = slot_access(quote! { #var_ident }, &slot.path);
                                triplet_idx_stmts.push(quote! {
                                    #access.write_indices(&mut __all_idx[#offset..#end]);
                                });
                                triplet_param_count += size;
                            }
                        }
                    }
            }
            // Mixed parent-cross: the parent's refs (resolved locals named
            // after the ref fields) and the ancestor (its prefix binding),
            // in the entity-list order.
            if let Some(mx) = &mixed {
                for (rn, tn, _) in &mx.parent_refs {
                    let var_ident = syn::Ident::new(rn, proc_macro2::Span::call_site());
                    for slot in param_slots(tn) {
                        let size = param_slot_size(&slot.sft);
                        if size == 0 { continue; }
                        let offset = triplet_param_count;
                        let end = offset + size;
                        let access = slot_access(quote! { #var_ident }, &slot.path);
                        triplet_idx_stmts.push(quote! {
                            #access.write_indices(&mut __all_idx[#offset..#end]);
                        });
                        triplet_param_count += size;
                    }
                }
                if let Some((anc_type, _)) = &mx.ancestor {
                    let acc = syn::Ident::new(
                        &MixedParent::ancestor_accessor(cross_prefix.len()),
                        proc_macro2::Span::call_site());
                    for slot in param_slots(anc_type) {
                        let size = param_slot_size(&slot.sft);
                        if size == 0 { continue; }
                        let offset = triplet_param_count;
                        let end = offset + size;
                        let access = slot_access(quote! { #acc }, &slot.path);
                        triplet_idx_stmts.push(quote! {
                            #access.write_indices(&mut __all_idx[#offset..#end]);
                        });
                        triplet_param_count += size;
                    }
                }
            }
            // Append root's write_indices calls when root is an implicit
            // entity. Accessed via `self.<param>` since root is the
            // enclosing `Self`.
            if has_root_entity && registry_lookup(&root_type_str).is_some() {
                for slot in param_slots(&root_type_str) {
                    let size = param_slot_size(&slot.sft);
                    if size == 0 { continue; }
                    let offset = triplet_param_count;
                    let end = offset + size;
                    let access = slot_access(quote! { self }, &slot.path);
                    triplet_idx_stmts.push(quote! {
                        #access.write_indices(&mut __all_idx[#offset..#end]);
                    });
                    triplet_param_count += size;
                }
            }
        }
        // Cumulative entity offsets derived from triplet_entities (for the
        // add_residual span boundaries).
        let triplet_entity_offsets: Vec<u32> = {
            let mut v: Vec<u32> = vec![0];
            for (_, _, _start, count) in &triplet_entities {
                let next = v.last().unwrap() + *count as u32;
                v.push(next);
            }
            v
        };

        // Parse the guard and rewrite `self` on the AST -- string surgery
        // (`replacen("self.", ..)`) capped out at 10 occurrences, corrupted
        // identifiers merely containing "self.", and could not handle
        // block expressions.
        let guard_expr: Option<syn::Expr> = constraint.guard.as_ref()
            .map(|g| -> syn::Result<syn::Expr> {
                let mut e: syn::Expr = syn::parse_str(g).map_err(|err|
                    syn::Error::new(proc_macro2::Span::call_site(),
                        format!("failed to parse guard expression `{}`: {}", g, err)))?;
                let replacement = if is_self_block {
                    self_var_name.clone()
                } else {
                    // CrossBlock / `coo`: `self` is the constraint struct (__frine)
                    "__frine".to_string()
                };
                rewrite_guard_self(&mut e, &replacement);
                rewrite_guard_root(&mut e);
                // Guards read values only, so `parent.` needs no
                // differentiation -- rewrite the head to the binding's
                // rendering (entity alias local / prefix accessor).
                let guard_mixed: Option<GuardMixed> = mixed.as_ref().map(|mx| GuardMixed {
                    parent_refs: mx.parent_refs.iter().map(|(n, _, _)| n.clone()).collect(),
                    ancestor: mx.ancestor.as_ref().map(|(_, alias)|
                        (MixedParent::ancestor_accessor(cross_prefix.len()), alias.clone())),
                });
                rewrite_guard_parent(&mut e, &parent_binding,
                    parent_cross.as_ref().and_then(|pc| pc.parent_refs.as_ref()),
                    if parent_cross.is_some() || mixed.is_some() {
                        constraint.parent_name.as_deref()
                    } else { None },
                    guard_mixed.as_ref())?;
                Ok(e)
            })
            .transpose()?;

        // The instance walk: a read-only walk over the constraint's
        // instances along the instance type's containment paths, its body
        // run once per instance with the names the plan's targets and the
        // guard read: the instance (`__frine`), the assembly loop's
        // `__item` (the instance, or its parent for a cross constraint
        // nested in its parent entity), the self and parent names, the
        // refs, the root. The root's own constraint has the root for its
        // one instance, at the empty path. Returned with a key that is
        // equal for two constraints walking the same instances under the
        // same names, so their bodies can share one walk. `Err` names a
        // placing that has no such walk.
        let instance_walk = || -> Result<(String, InstanceWalk), String> {
            let on_root = is_self_block && sc.struct_name == root_name.to_string();
            let paths = if on_root {
                vec![Vec::new()]
            } else if is_self_block {
                containing_paths.clone()
            } else {
                containment_paths(root_fields, &root_name.to_string(), &sc.struct_name)
            };
            if paths.is_empty() || (!on_root && paths.iter().any(|p| p.is_empty())) {
                return Err("an instance outside the root's collections and fields has no device walk yet".into());
            }
            let item_is_parent = is_cross_block && !is_root_level_cross;
            if item_is_parent && paths.iter().any(|p| p.len() < 2) {
                return Err("a cross constraint nested in its parent entity outside a collection of it".into());
            }
            let mut names: Vec<TokenStream2> = Vec::new();
            if is_self_block {
                let v = syn::Ident::new(&self_var_name, proc_macro2::Span::call_site());
                names.push(quote! { let #v = __frine; });
                names.extend(self_resolve_stmts.iter().cloned());
            } else {
                names.extend(entity_index_copies.iter().cloned());
                names.extend(resolve_stmts.iter().cloned());
            }
            let key = format!("{}.{}.{}.{}", sc.struct_name, item_is_parent, parent_name, quote! { #(#names)* });
            let root_var = root_var_ident.clone();
            // the parent under its name, first, so the instance's own
            // names override it
            let parent = syn::Ident::new(&parent_name, proc_macro2::Span::call_site());
            let emit = move |path: &[AccessSegment], body: &TokenStream2, range: Option<&TokenStream2>| -> TokenStream2 {
                let n = path.len();
                if n == 0 {
                    return quote! {
                        {
                            let __frine = &*self;
                            let __item = __frine;
                            #(#names)*
                            let #root_var = &*self;
                            #body
                        }
                    };
                }
                let seg = |k: usize| syn::Ident::new(&format!("__seg{k}"), proc_macro2::Span::call_site());
                let frine = seg(n - 1);
                let item = if item_is_parent { seg(n - 2) } else { frine.clone() };
                let parent_alias = (n >= 2).then(|| {
                    let p = seg(n - 2);
                    quote! { let #parent = #p; }
                });
                wrap_in_prefix_ranged(path, false, quote! {
                    {
                        #parent_alias
                        let __frine = #frine;
                        let __item = #item;
                        #(#names)*
                        let #root_var = &*self;
                        #body
                    }
                }, None, false, range)
            };
            Ok((key, InstanceWalk { paths, emit: std::rc::Rc::new(emit) }))
        };

        // The keep walk of a guarded constraint: its kept instances mark
        // the cross blocks they write (`Keep`, `__keep_bits`), so the
        // store fill can leave a block no kept constraint writes out of
        // the Hessian pattern. Every cross write is recorded with whether
        // it marks: an array takes bits only when every writer does. A
        // guarded constraint whose placing has no instance walk does not
        // mark, and its blocks stay in the pattern.
        {
            let writes: Vec<(String, TokenStream2)> = plan.iter().filter_map(|w| match w {
                BlockWrite::Cross { holder, field, target, a, b } if a.1 > 0 && b.1 > 0 =>
                    Some((store_array_ident(holder, field).to_string(), target.clone())),
                _ => None,
            }).collect();
            if !writes.is_empty() {
                let walked = guard_expr.as_ref().and_then(|g| instance_walk().ok().map(|kw| (g, kw)));
                for (name, _) in &writes {
                    cross_writers.entry(name.clone()).or_default().push(walked.is_some());
                }
                if let Some((g, (key, walk))) = walked {
                    keep_groups.entry(key).or_insert_with(|| (walk, Vec::new())).1
                        .push((quote! { #g }, writes));
                }
            }
        }

        // The device form, read off the plan whatever the constraint's
        // form: a side per entity with parameters the rows write into a
        // self block of, in the order of the partials; a pair per cross
        // tile between two of them. The instances are walked by the
        // instance walk. A select whose arms write
        // apart needs nothing of its own: the record holds every partial,
        // an arm's absent ones zero, which sum as the CPU's skipped writes.
        if device_unsupported.is_none() {
            let built = (|| -> Result<(crate::device::DevConstraint, String, crate::device::DevGroup), String> {
                if plan.iter().any(|w| matches!(w, BlockWrite::Coo { .. })) {
                    return Err("a `coo` pair has no device form yet".into());
                }
                let mut owns: Vec<(&String, &String, &TokenStream2, usize, usize)> = plan
                    .iter()
                    .filter_map(|w| match w {
                        BlockWrite::Own { ty, field, place, start, count, .. } if *count > 0 => Some((ty, field, place, *start, *count)),
                        _ => None,
                    })
                    .collect();
                owns.sort_by_key(|o| o.3);
                let mut at = 0;
                for o in &owns {
                    if o.3 != at {
                        return Err(format!("its partials {at}..{} write into no entity's self block", o.3));
                    }
                    at += o.4;
                }
                if at != n_params {
                    return Err(format!("its partials {at}..{n_params} write into no entity's self block"));
                }
                let sides: Vec<crate::device::DevSide> = owns
                    .iter()
                    .map(|&(ty, field, target, start, count)| crate::device::DevSide {
                        ty: ty.clone(),
                        var: param_strs[start].split('.').next().unwrap_or_default().to_string(),
                        hb: field.clone(),
                        params: param_strs[start..start + count].iter().map(|p| p.to_string()).collect(),
                        slot: target.clone(),
                    })
                    .collect();
                let side_at = |start: usize| owns.iter().position(|o| o.3 == start);
                let mut pairs: Vec<crate::device::DevPair> = Vec::new();
                for w in &plan {
                    let BlockWrite::Cross { holder, field, target, a, b } = w else { continue };
                    if a.1 == 0 || b.1 == 0 {
                        continue;
                    }
                    let (Some(i), Some(j)) = (side_at(a.0), side_at(b.0)) else {
                        return Err(format!("the cross block `{field}` joins partials of no entity's self block"));
                    };
                    pairs.push(crate::device::DevPair { i: i.min(j), j: i.max(j), holder: holder.clone(), block: field.clone(), access: target.clone() });
                }
                let (key, walk) = instance_walk()?;
                let mut dc = crate::device::device_constraint(
                    device_constraints.len(),
                    key.clone(),
                    precision,
                    sides,
                    pairs,
                    sc.struct_name.clone(),
                    residual_exprs.len(),
                    (&gh_intermediates, &gh_simplified),
                    device_guard.as_ref().map(|(p, q)| (p.as_slice(), q)),
                    (&cost_intermediates, &cost_simplified),
                    device_loss.as_ref(),
                    &atom_caches,
                    &all_subs.fields,
                    (&root_var_name, &root_name.to_string()),
                )?;
                dc.filter = guard_expr.as_ref().map(|g| quote! { #g });
                dc.site = (sc.attr_file.clone(), sc.attr_line);
                dc.source = crate::device::attribute_text(&sc.attr_file, sc.attr_line).unwrap_or_else(|| sc.attr_tokens.clone());
                Ok((dc, key, crate::device::DevGroup { walks: walk.device_walks() }))
            })();
            match built {
                Ok((dc, key, group)) => {
                    device_constraints.push(dc);
                    device_groups.entry(key).or_insert(group);
                }
                Err(why) => device_unsupported = Some(format!("{}: {why}", sc.struct_name)),
            }
        }
        if is_remote_block {
            // Remote block: iterate parent collection -> frines,
            // but write to a block on the referenced struct (e.g. pose.hb_pose)
            let frines_ident = frines_ident.unwrap();
            let parent_ident = parent_ident.unwrap();
            // Parent IS the root: the constraint structs live in a
            // root-level collection, so the sweep is one loop directly
            // over it and the parent binding is the root itself.
            let parent_is_root = matches!(entity_location, EntityLocation::RootSelf);
            let parent_rename_to = if parent_is_root { "self" } else { "__lm" };
            let (_, _, target_type) = remote_block_info.as_ref().unwrap();

            let marker = source_marker(sc);

            // A guard (`self` already rewritten to `__frine`, the loop item)
            // wraps the residual statements so a filtered instance contributes
            // nothing to cost, gradient or Hessian.
            let remote_guarded_cost = if let Some(ref guard) = guard_expr {
                quote! { if #guard { #(#cost_stmts)* } }
            } else {
                quote! { #(#cost_stmts)* }
            };
            let remote_guarded_gh = if let Some(ref guard) = guard_expr {
                quote! { if #guard { #(#gh_stmts)* } }
            } else {
                quote! { { #(#gh_stmts)* } }
            };

            // Cost loop: iterate parent -> frines, resolve refs, evaluate
            // The cost sweep covers its walk's range; the jacobian walk is
            // diagnostic and always covers everything, so the two differ by
            // the outermost iterator and nothing else.
            loop_containers.push(container_id(&[], &if parent_is_root {
                frines_ident.to_string()
            } else {
                coll_ident.to_string()
            }));
            // Cut by the frines when they hang off the root, else by the
            // parent collection -- and then a parent is worth its children.
            loop_weights.push(if parent_is_root {
                quote! { 1u64 }
            } else {
                quote! { arael::store::Leaves::count(&__u.#frines_ident) as u64 }
            });
            // A split store claims what its sweep writes: the entity each
            // remote block's ref names, and the other participants of the
            // multi-cross form, all in containers cut on their own. The
            // claim takes the sweep's own walk, cut to this store's range.
            {
                let (ref_field_name, _, target_type) = remote_block_info.as_ref().unwrap();
                let mut claims: Vec<TokenStream2> = Vec::new();
                let target = entity_access_expr(ref_field_name)?;
                claims.extend(claim_entity(target_type, &quote! { #target }));
                for (var_id, type_id, _start, count) in &triplet_entities {
                    let ty = type_id.to_string();
                    if *count == 0 || ty == *target_type { continue; }
                    let acc = if ty == root_name.to_string() {
                        quote! { (*self) }
                    } else {
                        let a = entity_access_expr(&var_id.to_string())?;
                        quote! { #a }
                    };
                    claims.extend(claim_entity(&ty, &acc));
                }
                if !claims.is_empty() {
                    let cid = container_id(&[], &if parent_is_root {
                        frines_ident.to_string()
                    } else {
                        coll_ident.to_string()
                    });
                    let body = quote! { #(#entity_index_copies)* #(#claims)* };
                    let walk = if parent_is_root {
                        quote! { for __frine in self.#frines_ident.range_iter(__r.0, __r.1) { #body } }
                    } else {
                        quote! {
                            for __lm in self.#coll_ident.range_iter(__r.0, __r.1) {
                                for __frine in __lm.#frines_ident.iter() { #body }
                            }
                        }
                    };
                    let walk = rename_ident(
                        rename_ident(walk, &parent_name, parent_rename_to), &root_var_name, "self");
                    self_claim_walks.push(quote! {
                        if __split {
                            let __r = arael::store::walk_range(__ranges, #cid);
                            #walk
                        }
                    });
                }
            }
            if parent_is_root {
                let mk = |it: &TokenStream2| quote! {
                    {
                        #marker
                        for __frine in self.#frines_ident.#it {
                            #(#resolve_stmts)*
                            #[allow(unused_variables)]
                            let #parent_ident = &*__self_ref;
                            let #root_var_ident = &*__self_ref;
                            #remote_guarded_cost
                        }
                    }
                };
                if jacobian { ct_loops.push(ct_wrap(&mk(&quote! { iter() }))); }
                cost_loops.push(mk(&range_it));
            } else {
                let mk = |it: &TokenStream2| quote! {
                    {
                        #marker
                        for __lm in self.#coll_ident.#it {
                            for __frine in __lm.#frines_ident.iter() {
                                #(#resolve_stmts)*
                                let #parent_ident = __lm;
                                let #root_var_ident = &*__self_ref;
                                #remote_guarded_cost
                            }
                        }
                    }
                };
                if jacobian { ct_loops.push(ct_wrap(&mk(&quote! { iter() }))); }
                cost_loops.push(mk(&range_it));
            }

            // Grad+hessian loop: same traversal but get mutable access
            // to target block. When is_multi_cross also holds (primary
            // remote block + extra local CrossBlocks), switch to
            // iter_mut so __frine.<local_cross>.add_residual_cross and
            // set_indices see a &mut Frine.
            let marker_gh = marker.clone();
            // Every other entity a local CrossBlock couples needs its
            // own SelfBlock for the diagonal writes.
            if is_multi_cross {
                let root_ident_str_local = root_name.to_string();
                for (_var_id, type_id, _start, count) in &triplet_entities {
                    if type_id.to_string() == root_ident_str_local { continue; }
                    if *count == 0 { continue; }
                    if type_id.to_string() == *target_type { continue; }
                    registry_lookup(&type_id.to_string())
                        .and_then(|l| l.self_block_field.clone())
                        .ok_or_else(|| syn::Error::new_spanned(&struct_ident,
                            format!("type `{}` must declare a `SelfBlock<Self>` field (required as a multi-cross/remote participant)", type_id)))?;
                }
            }
            // Remote-target writes go through the owning collection slot
            // (built into gh_stmts as `self.<coll>[__frine.<ref>].<block>`),
            // a temporary exclusive borrow per call -- disjoint from the
            // parent collection this loop iterates. Parent reads are
            // `__lm.*` field projections; root reads go through `self`.
            let gh_body = quote! {
                #(#entity_index_copies)*
                #(#resolve_reread_stmts)*
                #remote_guarded_gh
            };
            let gh_loop = match (parent_is_root, is_multi_cross) {
                (true, true) => quote! {
                    { #marker_gh for __frine in self.#frines_ident.#outer_mc { #gh_body } }
                },
                (true, false) => quote! {
                    { #marker_gh for __frine in self.#frines_ident.#outer_plain { #gh_body } }
                },
                (false, true) => quote! {
                    {
                        #marker_gh
                        for __lm in self.#coll_ident.#outer_mc {
                            for __frine in __lm.#frines_ident.#sweep_iter { #gh_body }
                        }
                    }
                },
                (false, false) => quote! {
                    {
                        #marker_gh
                        for __lm in self.#coll_ident.#outer_plain {
                            for __frine in __lm.#frines_ident.iter() { #gh_body }
                        }
                    }
                },
            };
            let gh_loop = rename_ident(
                rename_ident(gh_loop, &parent_name, parent_rename_to), &root_var_name, "self");
            grad_hessian_loops.push((gh_loop, sum_writes.into_inner()));



            // The remote form wires nothing at serialize: the store holds
            // the indices and the marker its slot.
            let _ = remote_target_write.as_ref().unwrap();
        } else if is_self_block {
            let self_var = syn::Ident::new(&self_var_name, proc_macro2::Span::call_site());
            let marker = source_marker(sc);

            let cost_entry = if let Some(ref guard) = guard_expr {
                quote! { if #guard { #marker #(#cost_stmts)* } }
            } else {
                quote! { { #marker #(#cost_stmts)* } }
            };
            // parent.<selfblock>: parent reads in the cost body resolve
            // through the innermost prefix binding (the cost loop binds
            // the self alias and root, but not the parent).
            let cost_entry = match parent_prefix.as_ref() {
                Some(p) => rename_ident(cost_entry, &joined_var,
                    &format!("__seg{}", p.len() - 1)),
                None => cost_entry,
            };

            // Grad+hessian entries access the entity through `__item` (the
            // loop's `&mut` item) directly: reads are field projections,
            // writes are temporary exclusive borrows of the block field --
            // no whole-struct alias binding needed. Root-field reads go
            // through `self` (disjoint from the iterated collection).
            let gh_entry = if let Some(ref guard) = guard_expr {
                quote! { if #guard { #marker #(#gh_stmts)* } }
            } else {
                quote! { { #marker #(#gh_stmts)* } }
            };
            let gh_entry = {
                let renamed = rename_ident(gh_entry, &self_var_name, "__item");
                if root_var_name != self_var_name {
                    rename_ident(renamed, &root_var_name, "self")
                } else { renamed }
            };
            // parent.<selfblock>: the parent binding in body/write tokens
            // becomes the innermost prefix binding of the nested sweep.
            let parent_seg_rename: Option<(String, String)> = parent_prefix.as_ref()
                .map(|p| (joined_var.clone(), format!("__seg{}", p.len() - 1)));
            let gh_entry = match &parent_seg_rename {
                Some((from, to)) => rename_ident(gh_entry, from, to),
                None => gh_entry,
            };

            let jac_entry = if !jac_stmts.is_empty() {
                let entry = if let Some(ref guard) = guard_expr {
                    quote! { if #guard { #marker #(#jac_stmts)* } }
                } else {
                    quote! { { #marker #(#jac_stmts)* } }
                };
                let entry = match parent_prefix.as_ref() {
                    Some(p) => rename_ident(entry, &joined_var,
                        &format!("__seg{}", p.len() - 1)),
                    None => entry,
                };
                Some(entry)
            } else { None };


            match &entity_location {
                EntityLocation::Collection { .. } | EntityLocation::Nested { .. } => {
                    // SelfBlock on a Vec/Deque/Arena (possibly nested below
                    // the root): group by full access path for merged-loop
                    // emission. A type held in SEVERAL collections -- root
                    // level or nested, in any mix -- gets one sweep per
                    // containment path: same entries, distinct groups (the
                    // entries reference `__item` and `self` only, never the
                    // collection path). The guard above has already rejected
                    // any non-collection path in the set.
                    let locations: Vec<(syn::Ident, Vec<AccessSegment>, String)> =
                        containing_paths.iter().map(|segments| {
                            let last = segments.last().expect("path has >= 1 segment");
                            (syn::Ident::new(&last.field, proc_macro2::Span::call_site()),
                             segments[..segments.len() - 1].to_vec(),
                             path_display(segments))
                        }).collect();
                    for (loc_ident, loc_prefix, loc_key) in locations {
                        let group = collection_groups.entry(loc_key).or_insert_with(|| CollectionGroup {
                            coll_ident: loc_ident.clone(),
                            prefix: loc_prefix.clone(),
                            self_var: self_var.clone(),
                            a_type_ident: a_type_ident.clone(),
                            self_block: None,
                            resolve_stmts: Vec::new(),
                            cost_entries: Vec::new(), ct_entries: Vec::new(),
                            sum_writes: SumWrites::default(),
                            gh_entries: Vec::new(),
                            jac_entries: Vec::new(),
                            nested_cost_loops: Vec::new(), nested_ct_loops: Vec::new(),
                            nested_gh_loops: Vec::new(),
                            nested_jac_loops: Vec::new(),
                            nested_colls: Vec::new(),
                            ancestor_self_blocks: Vec::new(),
                        });
                        if group.resolve_stmts.is_empty() && !self_resolve_stmts.is_empty() {
                            group.resolve_stmts = self_resolve_stmts.clone();
                        }
                        // A root./parent.<selfblock> constraint has no entity
                        // block of its own: the block it writes is the
                        // ancestor's, so that is what a split store has to
                        // claim.
                        if group.self_block.is_none() && root_self_primary.is_none()
                            && parent_self_primary.is_none() {
                            group.self_block = Some(SelfBlockInfo {
                                a_param_count,
                                a_idx_stmts: a_idx_stmts.clone(),
                            });
                        }
                        // The COO forms write the joined co-entity's
                        // diagonal too -- the root's or the parent's,
                        // whichever the body reads params of --
                        // so every store sweeping this collection claims
                        // it, not just the one whose range opens on it.
                        let ancestor = if root_self_primary.is_some() || is_root_triplet_self {
                            Some(AncestorSelfBlock::Root)
                        } else if let Some((_, ptype)) = &parent_triplet {
                            Some(AncestorSelfBlock::Parent { type_name: ptype.clone() })
                        } else {
                            parent_self_primary.as_ref().map(|(_, ptype)|
                                AncestorSelfBlock::Parent { type_name: ptype.clone() })
                        };
                        if let Some(a) = ancestor
                            && !group.ancestor_self_blocks.contains(&a)
                        {
                            group.ancestor_self_blocks.push(a);
                        }
                        if jacobian { group.ct_entries.push(ct_wrap(&cost_entry)); }
                        group.cost_entries.push(cost_entry.clone());
                        group.sum_writes.merge(&sum_writes.borrow());
                        group.gh_entries.push(gh_entry.clone());
                        if let Some(ref je) = jac_entry { group.jac_entries.push(je.clone()); }
                    }
                }
                EntityLocation::RootSelf
                | EntityLocation::DirectField { .. }
                | EntityLocation::OptionalField { .. } => {
                    if !self_resolve_stmts.is_empty() {
                        // The root-self sweep binds the whole root mutably,
                        // so a sibling-collection read cannot borrow; keep
                        // the single-instance shapes uniform and reject.
                        return Err(syn::Error::new(proc_macro2::Span::call_site(),
                            format!("{}:{}: `{}` reads data refs but is not held in a \
                                     collection -- data refs on a self-block constraint \
                                     need the entity in a Vec/Deque/Arena",
                                sc.attr_file, sc.attr_line, sc.struct_name)));
                    }
                    if root_self_primary.is_some() {
                        // The single-instance emission writes through the
                        // ENTITY's block field, which this form does not have.
                        return Err(syn::Error::new(proc_macro2::Span::call_site(),
                            format!("{}:{}: a `root.<selfblock>` constraint must live on \
                                     an entity in a collection (Vec/Deque/Arena); for a \
                                     constraint on the root itself use \
                                     `constraint({}, ...)` directly",
                                sc.attr_file, sc.attr_line,
                                constraint.primary_block_field().strip_prefix("root.").unwrap())));
                    }
                    // (parent.<selfblock> single-instance shapes were already
                    // rejected at the parent_prefix validation above.)
                    // SelfBlock on the root itself, on a direct-composed
                    // sub-model, or on an Option<Entity>: emit a single
                    // evaluation (no loop; if-let-wrapped for Option). Group
                    // by access path so multiple constraints on the same
                    // entity merge into one block.
                    let (group_key, accessor_read, accessor_write, optional) = match &entity_location {
                        EntityLocation::RootSelf => (
                            "self".to_string(),
                            quote! { &*__self_ref },
                            quote! { &mut *self },
                            false,
                        ),
                        EntityLocation::DirectField { field } => {
                            let fi = syn::Ident::new(field, proc_macro2::Span::call_site());
                            (
                                format!("self.{}", field),
                                quote! { &self.#fi },
                                quote! { &mut self.#fi },
                                false,
                            )
                        }
                        EntityLocation::OptionalField { field } => {
                            let fi = syn::Ident::new(field, proc_macro2::Span::call_site());
                            (
                                format!("self.{}", field),
                                quote! { __self_ref.#fi.as_ref() },
                                quote! { self.#fi.as_mut() },
                                true,
                            )
                        }
                        _ => unreachable!(),
                    };
                    let ci_field = registry_lookup(&sc.struct_name)
                        .and_then(|l| l.constraint_index_field.as_ref().map(|f| {
                            syn::Ident::new(f, proc_macro2::Span::call_site())
                        }));
                    let group = single_instance_groups.entry(group_key).or_insert_with(|| SingleInstanceGroup {
                        accessor_read,
                        accessor_write,
                        optional,
                        self_var: self_var.clone(),
                        root_var_ident: root_var_ident.clone(),
                        a_param_count,
                        a_idx_stmts: a_idx_stmts.clone(),
                        type_name: a_type.clone(),
                        constraint_index_field: ci_field,
                        cost_entries: Vec::new(), ct_entries: Vec::new(),
                        sum_writes: SumWrites::default(),
                        gh_entries: Vec::new(),
                        jac_entries: Vec::new(),
                    });
                    if jacobian { group.ct_entries.push(ct_wrap(&cost_entry)); }
                    group.cost_entries.push(cost_entry);
                    group.sum_writes.merge(&sum_writes.borrow());
                    group.gh_entries.push(gh_entry);
                    if let Some(je) = jac_entry { group.jac_entries.push(je); }
                }
            }
        } else if is_triplet || is_multi_cross {
            // `coo` or multi-CrossBlock: N-ary constraint, flat
            // iteration on root collection. Both share the outer loop +
            // __all_idx setup; emission differs only in the gh_stmts
            // contents (one COO call vs. per-pair CrossBlock
            // calls). set_block_indices is populated with per-CrossBlock
            // set_indices when multi_cross_blocks is non-empty.
            let rc_ident = frines_ident.unwrap();
            // A collection below the root (mixed form) groups by its full
            // path, so same-named collections at different depths stay apart.
            let group_key = if cross_prefix.is_empty() {
                rc_ident.to_string()
            } else {
                format!("{}.{}", path_display(&cross_prefix), rc_ident)
            };
            let marker = source_marker(sc);

            let cost_entry = if let Some(ref guard) = guard_expr {
                quote! { if #guard { #marker #(#cost_stmts)* } }
            } else {
                quote! { { #marker #(#cost_stmts)* } }
            };
            // Entry re-establishes the ref bindings at its top: a preceding
            // entry's block writes ended the loop-level shared borrows.
            // Rereads go BEFORE the guard -- guards may reference resolved
            // entity vars (e.g. `guard = arc.is_ellipse`).
            let gh_entry = if let Some(ref guard) = guard_expr {
                quote! { { #marker #(#entity_index_copies)* #(#resolve_reread_stmts)* if #guard { #(#gh_stmts)* } } }
            } else {
                quote! { { #marker #(#entity_index_copies)* #(#resolve_reread_stmts)* #(#gh_stmts)* } }
            };
            let gh_entry = rename_ident(gh_entry, &root_var_name, "self");
            // A split store claims what its sweep writes. This walk writes
            // every participant's own diagonal through its ref, and those
            // entities sit in containers cut on their own, so each store
            // claims the participants it will write -- here, where the
            // instances are in hand. Claiming twice is a no-op, and a
            // guarded entry claims a place it may not write into: one
            // empty tile, never a missing one.
            let mut claim_entries: Vec<TokenStream2> = Vec::new();
            for (var_id, type_id, _start, count) in &triplet_entities {
                if *count == 0 { continue; }
                let ty = type_id.to_string();
                // The root joins as an implicit participant and has no ref
                // to resolve: it is reached where every walk reaches it.
                let acc = if ty == root_name.to_string() {
                    quote! { (*self) }
                } else {
                    let a = entity_access_expr(&var_id.to_string())?;
                    quote! { #a }
                };
                claim_entries.extend(claim_entity(&ty, &acc));
            }
            let claim_entry = if claim_entries.is_empty() {
                None
            } else {
                Some(rename_ident(quote! {
                    #(#entity_index_copies)* #(#claim_entries)*
                }, &root_var_name, "self"))
            };
            let jac_entry = if !jac_stmts.is_empty() {
                if let Some(ref guard) = guard_expr {
                    Some(quote! { if #guard { #marker #(#jac_stmts)* } })
                } else {
                    Some(quote! { { #marker #(#jac_stmts)* } })
                }
            } else { None };

            // The constraint declared CrossBlock fields of its own; empty
            // for `coo` constraints.
            let is_mcb = !multi_cross_routing.is_empty();

            // Every participant carries its own diagonal and gradient, so
            // it must declare a SelfBlock -- checked here, where the
            // participant list is known, rather than leaving the entity
            // to lose its diagonal silently.
            let root_ident_str = root_name.to_string();
            for (var_id, type_id, _start, count) in &triplet_entities {
                if type_id.to_string() == root_ident_str { continue; }
                if *count == 0 { continue; }
                registry_lookup(&type_id.to_string())
                    .and_then(|l| l.self_block_field.clone())
                    .ok_or_else(|| syn::Error::new_spanned(&struct_ident,
                        format!("type `{}` must declare a `SelfBlock<Self>` field (required as a multi-cross or `coo` participant)", type_id)))?;
                entity_access_expr(&var_id.to_string())?;
            }

            let group = triplet_groups.entry(group_key).or_insert_with(|| {
                let ci_field = crate::registry_lookup(&sc.struct_name)
                    .and_then(|l| l.constraint_index_field.as_ref().map(|f| {
                        syn::Ident::new(f, proc_macro2::Span::call_site())
                    }));
                TripletCollectionGroup {
                    rc_ident: rc_ident.clone(),
                    prefix: cross_prefix.clone(),
                    triplet_param_count,
                    constraint_index_field: ci_field,
                    triplet_idx_stmts: triplet_idx_stmts.clone(),
                    entity_offsets: triplet_entity_offsets.clone(),
                    resolve_stmts: resolve_stmts.clone(),
                    root_var_ident: root_var_ident.clone(),
                    cost_entries: Vec::new(), ct_entries: Vec::new(),
                    sum_writes: SumWrites::default(),
                    gh_entries: Vec::new(),
                    jac_entries: Vec::new(),
                    claim_entries: Vec::new(),
                    is_multi_cross: is_mcb,
                }
            });
            // The group was created by the first attribute; a later one
            // of the other kind on the same struct is rejected.
            if group.is_multi_cross != is_mcb {
                return Err(syn::Error::new_spanned(&struct_ident,
                    format!("on `{}`: cannot mix `coo` and multi-CrossBlock constraint attributes on the same struct", struct_ident)));
            }
            if jacobian { group.ct_entries.push(ct_wrap(&cost_entry)); }
            group.cost_entries.push(cost_entry);
            group.sum_writes.merge(&sum_writes.borrow());
            group.gh_entries.push(gh_entry);
            if let Some(ce) = claim_entry { group.claim_entries.push(ce); }
            if let Some(je) = jac_entry { group.jac_entries.push(je); }
        } else if is_root_level_cross {
            // Root-level CrossBlock: constraint struct is directly on root (e.g. PosePair, CoincidentPP)
            // Flat iteration, no nesting. Multiple #[arael(constraint(...))] attributes on the
            // same struct are merged into a single loop per collection via cross_groups.
            let rc_ident = frines_ident.unwrap();
            // A collection below the root groups by its full path, so
            // same-named collections under different parents stay apart.
            let group_key = if cross_prefix.is_empty() {
                rc_ident.to_string()
            } else {
                format!("{}.{}", path_display(&cross_prefix), rc_ident)
            };
            let marker = source_marker(sc);

            let cost_entry = if let Some(ref guard) = guard_expr {
                quote! { if #guard { #marker #(#cost_stmts)* } }
            } else {
                quote! { { #marker #(#cost_stmts)* } }
            };
            // Entry-top rereads before the guard: see the triplet entry above.
            let gh_entry = if let Some(ref guard) = guard_expr {
                quote! { { #marker #(#entity_index_copies)* #(#resolve_reread_stmts)* if #guard { #(#gh_stmts)* } } }
            } else {
                quote! { { #marker #(#entity_index_copies)* #(#resolve_reread_stmts)* #(#gh_stmts)* } }
            };
            let gh_entry = rename_ident(gh_entry, &root_var_name, "self");
            let jac_entry = if !jac_stmts.is_empty() {
                if let Some(ref guard) = guard_expr {
                    Some(quote! { if #guard { #marker #(#jac_stmts)* } })
                } else {
                    Some(quote! { { #marker #(#jac_stmts)* } })
                }
            } else { None };

            let this_parent_cross_desc = parent_cross.as_ref()
                .map(|pc| (sc.struct_name.clone(), format!("{}.{}", pc.parent_type, pc.field)));
            let group = cross_groups.entry(group_key).or_insert_with(|| {
                let ci_field = crate::registry_lookup(&sc.struct_name)
                    .and_then(|l| l.constraint_index_field.as_ref().map(|f| {
                        syn::Ident::new(f, proc_macro2::Span::call_site())
                    }));
                CrossCollectionGroup {
                    rc_ident: rc_ident.clone(),
                    prefix: cross_prefix.clone(),
                    a_param_count,
                    b_param_count,
                    block_ident: block_ident.clone(),
                    parent_cross_desc: this_parent_cross_desc.clone(),
                    parent_refs_mode: parent_cross.as_ref()
                        .is_some_and(|pc| pc.parent_refs.is_some()),
                    constraint_index_field: ci_field,
                    a_idx_stmts: a_idx_stmts.clone(),
                    b_idx_stmts: b_idx_stmts.clone(),
                    resolve_stmts: resolve_stmts.clone(),
                    wiring_resolve_stmts: wiring_resolve_stmts.clone(),
                    root_var_ident: root_var_ident.clone(),
                    cost_entries: Vec::new(), ct_entries: Vec::new(),
                    sum_writes: SumWrites::default(),
                    gh_entries: Vec::new(),
                    jac_entries: Vec::new(),
                }
            });
            // One collection wires one block: a later attribute naming a
            // different primary block would leave its block silently
            // unwired (set_indices runs per group, not per attribute).
            if group.block_ident.to_string() != block_ident.to_string()
                || group.parent_cross_desc != this_parent_cross_desc {
                return Err(syn::Error::new(proc_macro2::Span::call_site(),
                    format!("{}:{}: constraint attributes on `{}` disagree on the primary \
                             block (`{}` vs `{}`) -- all attributes of one cross-constraint \
                             struct must name the same block",
                        sc.attr_file, sc.attr_line, sc.struct_name,
                        group.block_ident, block_ident)));
            }
            if jacobian { group.ct_entries.push(ct_wrap(&cost_entry)); }
            group.cost_entries.push(cost_entry);
            group.sum_writes.merge(&sum_writes.borrow());
            group.gh_entries.push(gh_entry);
            if let Some(je) = jac_entry { group.jac_entries.push(je); }
        } else {
            // Nested CrossBlock: add inner loops to the collection group
            let frines_ident = frines_ident.unwrap();
            let parent_ident = parent_ident.unwrap();
            let group_key = coll_ident_str.clone();


            let self_var = syn::Ident::new(&a_type.to_lowercase(), proc_macro2::Span::call_site());
            let marker = source_marker(sc);

            // Honor an optional guard: `self` was already rewritten to
            // `__frine` in guard_expr, matching the loop variable here.
            let nested_cost_body = if let Some(ref guard) = guard_expr {
                quote! { if #guard { #(#cost_stmts)* } }
            } else {
                quote! { #(#cost_stmts)* }
            };
            let nested_cost_loop = scope(quote! {
                for __frine in __item.#frines_ident.iter() {
                    #(#resolve_stmts)*
                    let #root_var_ident = &*__self_ref;
                    #nested_cost_body
                }
            });
            let nested_cost = quote! {
                {
                    #marker
                    let #parent_ident = __item;
                    #nested_cost_loop
                }
            };

            // Parent reads become `__item.*` field projections (disjoint
            // from the iterated frines field); root reads go through
            // `self`; entity writes are temporary borrows built into
            // gh_stmts. No alias bindings remain.
            let nested_gh_body = if let Some(ref guard) = guard_expr {
                quote! { if #guard { #(#gh_stmts)* } }
            } else {
                quote! { { #(#gh_stmts)* } }
            };
            let nested_gh_loop = scope(quote! {
                for __frine in __item.#frines_ident.#sweep_iter {
                    #(#entity_index_copies)*
                    #(#resolve_reread_stmts)*
                    #nested_gh_body
                }
            });
            let nested_gh = quote! {
                {
                    #marker
                    #nested_gh_loop
                }
            };
            let nested_gh = {
                let renamed = rename_ident(nested_gh, &parent_name, "__item");
                rename_ident(renamed, &root_var_name, "self")
            };

            let nested_jac = if !jac_stmts.is_empty() {
                let resolve_stmts_j = resolve_stmts.clone();
                let b_idx_stmts_j = b_idx_stmts.clone();
                let marker_j = marker.clone();
                // Emit rows only for constraint instances the guard admits.
                let jac_body = quote! {
                    let __jac_idx: std::vec::Vec<u32> = {
                        let mut __b_idx = [0u32; #b_param_count];
                        #(#b_idx_stmts_j)*
                        let mut __v = std::vec::Vec::with_capacity(#a_param_count + #b_param_count);
                        __v.extend_from_slice(&__jac_a_idx);
                        __v.extend_from_slice(&__b_idx);
                        __v
                    };
                    #(#jac_stmts)*
                    __jac_cid += 1;
                };
                let jac_body = if let Some(ref guard) = guard_expr {
                    quote! { if #guard { #jac_body } }
                } else {
                    quote! { #jac_body }
                };
                Some(quote! {
                    {
                        #marker_j
                        let #parent_ident = __item;
                        for __frine in __item.#frines_ident.iter() {
                            #(#resolve_stmts_j)*
                            let #root_var_ident = &*__self_ref;
                            #jac_body
                        }
                    }
                })
            } else { None };

            let group = collection_groups.entry(group_key).or_insert_with(|| CollectionGroup {
                coll_ident: coll_ident.clone(),
                prefix: Vec::new(),
                self_var: self_var.clone(),
                a_type_ident: a_type_ident.clone(),
                self_block: None,
                resolve_stmts: Vec::new(),
                cost_entries: Vec::new(), ct_entries: Vec::new(),
                sum_writes: SumWrites::default(),
                gh_entries: Vec::new(),
                jac_entries: Vec::new(),
                nested_cost_loops: Vec::new(), nested_ct_loops: Vec::new(),
                nested_gh_loops: Vec::new(),
                nested_jac_loops: Vec::new(),
                nested_colls: Vec::new(),
                ancestor_self_blocks: Vec::new(),
            });
            if jacobian { group.nested_ct_loops.push(ct_wrap(&nested_cost)); }
            group.nested_cost_loops.push(nested_cost);
            group.sum_writes.merge(&sum_writes.borrow());
            group.nested_gh_loops.push(nested_gh);
            group.nested_colls.push(frines_ident.clone());
            if let Some(nj) = nested_jac { group.nested_jac_loops.push(nj); }

            if has_ci {
                let ci_set_nested = crate::registry_lookup(&sc.struct_name)
                    .and_then(|l| l.constraint_index_field.as_ref().map(|f| {
                        let fi = syn::Ident::new(f, proc_macro2::Span::call_site());
                        quote! { __frine.#fi = __cid; }
                    }));
                set_block_indices_loops.push(quote! {
                    for __item in self.#coll_ident.iter_mut() {
                        for __frine in __item.#frines_ident.iter_mut() {
                            #ci_set_nested
                            __cid += 1;
                        }
                    }
                });
            }
        }
    }

    // A CrossBlock declared on a plain (non-constraint) struct that no
    // constraint claims via `parent.<field>` would sit inert -- dead
    // weight that reads like a wired accumulator. Rejected here, where
    // every constraint of this root is known. (Constraint structs own
    // their CrossBlocks through their block-field lists instead.)
    {
        let mut names: Vec<&String> = reachable.iter().collect();
        names.sort();
        for tn in names {
            if attr_count_per_struct.contains_key(tn.as_str()) { continue; }
            let Some(l) = registry_lookup(tn) else { continue };
            for f in &l.cross_block_fields {
                if !claimed_parent_blocks.contains(&(tn.clone(), f.name.clone())) {
                    return Err(syn::Error::new(root_name.span(),
                        format!("`{}` declares `{}: {}` but no constraint \
                                 writes to it -- add a `constraint(parent.{}, ...)` on a \
                                 struct held inside `{}`, or remove the field",
                            tn, f.name, f.spelled(), f.name, tn)));
                }
            }
        }
    }

    // A CrossBlock no constraint writes, on any struct: it would take a
    // store array and a slot per instance and never hold a value. (A
    // block with a parameter-less side has no array and is left alone.)
    {
        let mut names: Vec<&String> = reachable.iter().collect();
        names.sort();
        for tn in names {
            let Some(l) = registry_lookup(tn) else { continue };
            for f in &l.cross_block_fields {
                if param_total(&f.a) == 0 || param_total(&f.b) == 0 { continue; }
                if !cross_writers.contains_key(&store_array_ident(tn, &f.name).to_string()) {
                    return Err(syn::Error::new(root_name.span(),
                        format!("`{}` declares `{}: {}` but no constraint writes to it -- \
                                 name it in a constraint's block list, or remove the field",
                            tn, f.name, f.spelled())));
                }
            }
        }
    }
    // The cross arrays that take keep bits, by name, each with its index
    // in `Keep`: those of which every writer marks.
    let keep_index: std::collections::BTreeMap<String, usize> = {
        let mut names: Vec<&String> = cross_writers.iter()
            .filter(|(_, w)| w.iter().all(|&marks| marks))
            .map(|(n, _)| n).collect();
        names.sort();
        names.into_iter().cloned().enumerate().map(|(k, n)| (n, k)).collect()
    };

    // Emit merged loops for collection groups FIRST, then append existing
    // non-merged loops. This ensures SelfBlock entities get lower constraint
    // IDs than cross-block/triplet constraints.
    // A self-block constraint writes an entity that no cross block need
    // mention, so its container is claimed here -- otherwise a split store
    // could sweep an entity it was never given a place for.
    let mut merged_cost: Vec<TokenStream2> = Vec::new();
    let mut merged_ct: Vec<TokenStream2> = Vec::new();
    let mut merged_gh: Vec<(TokenStream2, SumWrites)> = Vec::new();
    let mut merged_jac: Vec<TokenStream2> = Vec::new();
    let mut merged_sbi: Vec<TokenStream2> = Vec::new();
    for group in collection_groups.values() {
        let coll = &group.coll_ident;
        let prefix = &group.prefix;
        let ctn = nested_container(prefix);     // `self` (one-hop) or `__seg{n-1}` (nested)
        let self_var = &group.self_var;
        let a_type = &group.a_type_ident;
        let _ = a_type;
        let cost_entries = &group.cost_entries;
        let gh_entries = &group.gh_entries;
        let jac_entries = &group.jac_entries;
        let nested_cost = &group.nested_cost_loops;
        let nested_gh = &group.nested_gh_loops;
        let nested_jac = &group.nested_jac_loops;
        let resolve_stmts = &group.resolve_stmts;

        // Merged cost loop: SelfBlock entries + nested CrossBlock inner loops
        merged_containers.push(container_id(prefix, &coll.to_string()));
        {
            let own = unit_count_expr(prefix, coll);
            let nested: Vec<TokenStream2> = group.nested_colls.iter()
                .map(|c| quote! { arael::store::Leaves::count(&__u.#c) as u64 })
                .collect();
            merged_weights.push(quote! { #own #( + #nested )* });
        }
        let __it = sweep_iter_for(prefix, false);
        merged_cost.push(wrap_in_prefix_sweep(prefix, false, quote! {
            for __item in #ctn.#coll.#__it {
                let #self_var = __item;
                let #root_var_ident = &*__self_ref;
                #(#resolve_stmts)*
                #(#cost_entries)*
                #(#nested_cost)*
            }
        }));
        if jacobian {
            let ct_entries = &group.ct_entries;
            let nested_ct = &group.nested_ct_loops;
            merged_ct.push(wrap_in_prefix(prefix, false, quote! {
                for __item in #ctn.#coll.iter() {
                    let #self_var = __item;
                    let #root_var_ident = &*__self_ref;
                    #(#resolve_stmts)*
                    #(#ct_entries)*
                    #(#nested_ct)*
                }
            }));
        }

        // The claim of this container: every self block its constraints
        // write. A store claims exactly what its sweep writes, so the claim
        // takes the sweep's own walk -- the outermost level cut to the
        // store's range, everything below it in full -- and names the entity
        // each constraint writes: the item's own block, or the ancestor's a
        // `parent.`/`root.` primary writes instead.
        let mut claims: Vec<TokenStream2> = Vec::new();
        if let Some(sb) = &group.self_block {
            let a_count = sb.a_param_count;
            let a_idx = &sb.a_idx_stmts;
            let ty = a_type.to_string();
            if a_count > 0
                && let Some(hb) = registry_lookup(&ty).and_then(|l| l.self_block_field.clone())
            {
                let hb_id = syn::Ident::new(&hb, proc_macro2::Span::call_site());
                let arr = store_array_ident(&ty, &hb);
                claims.push(quote! {
                    {
                        let mut __a_idx = [u32::MAX; #a_count];
                        #(#a_idx)*
                        let __g = __item.#hb_id.slot();
                        if __g != u32::MAX && !__store.#arr.holds(__g as usize) {
                            __store.#arr.push_at(__g, __g, &__a_idx);
                        }
                    }
                });
            }
        }
        for ancestor in &group.ancestor_self_blocks {
            let (ty, acc) = match ancestor {
                AncestorSelfBlock::Parent { type_name } => (type_name.clone(), quote! { #ctn }),
                AncestorSelfBlock::Root => (root_name.to_string(), quote! { (*self) }),
            };
            // One ancestor, many children: the claim tests before it fills
            // the indices, so a parent is indexed once per store, not once
            // per child.
            claims.extend(claim_entity(&ty, &acc));
        }
        if !claims.is_empty() {
            let cid = container_id(prefix, &coll.to_string());
            let it = sweep_iter_for(prefix, false);
            let body = quote! {
                for __item in #ctn.#coll.#it {
                    let _ = &__item;
                    #(#claims)*
                }
            };
            let r = quote! { __r };
            let walk = wrap_in_prefix_ranged(prefix, false, body, None, false, Some(&r));
            self_claim_walks.push(quote! {
                if __split {
                    let __r = arael::store::walk_range(__ranges, #cid);
                    #walk
                }
            });
        }

        // Merged grad+hessian loop. Entries access the entity as `__item`
        // and the root as `self` directly (renamed at entry creation) --
        // no alias bindings.
        let __it = sweep_iter_for(prefix, false);
        let sweep = wrap_in_prefix_sweep(prefix, false, quote! {
            for __item in #ctn.#coll.#__it {
                #(#resolve_stmts)*
                #(#gh_entries)*
                #(#nested_gh)*
            }
        });
        merged_gh.push((sweep, group.sum_writes.clone()));

        // Merged Jacobian loop (only if Jacobian entries/nested exist)
        if !jac_entries.is_empty() || !nested_jac.is_empty() {
            let a_count = group.self_block.as_ref().map(|sb| sb.a_param_count).unwrap_or(0);
            let a_idx_stmts_j: Vec<_> = group.self_block.as_ref()
                .map(|sb| sb.a_idx_stmts.clone()).unwrap_or_default();
            merged_jac.push(wrap_in_prefix(prefix, false, quote! {
                for __item in #ctn.#coll.iter() {
                    let #self_var = __item;
                    let #root_var_ident = &*__self_ref;
                    #(#resolve_stmts)*
                    let __jac_idx: std::vec::Vec<u32> = {
                        let mut __a_idx = [0u32; #a_count];
                        #(#a_idx_stmts_j)*
                        __a_idx.to_vec()
                    };
                    let __jac_a_idx = __jac_idx.clone();
                    #(#jac_entries)*
                    #(#nested_jac)*
                    __jac_cid += 1;
                }
            }));
        }

        // Constraint ids, one per instance (only if there's a SelfBlock).
        if has_ci && group.self_block.is_some() {
            let a_type_name = a_type.to_string();
            let ci_set = crate::registry_lookup(&a_type_name)
                .and_then(|l| l.constraint_index_field.as_ref().map(|f| {
                    let fi = syn::Ident::new(f, proc_macro2::Span::call_site());
                    quote! { __item.#fi = __cid; }
                }));
            merged_sbi.push(wrap_in_prefix(prefix, true, quote! {
                for __item in #ctn.#coll.iter_mut() {
                    #ci_set
                    __cid += 1;
                }
            }));
        }
    }

    // Emit single-instance entity groups (RootSelf + DirectField). No loops —
    // each block evaluates its constraint(s) exactly once, with __item bound to
    // the entity (or a reborrow of self for RootSelf). Still advances __cid /
    // __jac_cid by one per constraint, matching the count=1 case of the
    // collection path. Emitted after the collection groups so entity IDs
    // remain deterministic, and before cross/triplet loops so self-entities
    // continue to get lower IDs than cross constraints.
    for group in single_instance_groups.values() {
        let accessor_read = &group.accessor_read;
        let accessor_write = &group.accessor_write;
        let self_var = &group.self_var;
        let root_var = &group.root_var_ident;
        let a_count = group.a_param_count;
        let a_idx_stmts = &group.a_idx_stmts;
        let cost_entries = &group.cost_entries;
        let gh_entries = &group.gh_entries;
        let jac_entries = &group.jac_entries;
        let ci_set = group.constraint_index_field.as_ref().map(|fi| {
            quote! { __item.#fi = __cid; }
        });

        // An Option<Entity> location evaluates only when Some -- a None
        // contributes nothing anywhere, like an empty collection (__cid /
        // __jac_cid advance only for the live instance, consistently
        // across the cost / gh / jac / set-indices passes).
        let wrap = |accessor: &TokenStream2, body: TokenStream2| -> TokenStream2 {
            if group.optional {
                quote! { if let Some(__item) = #accessor { #body } }
            } else {
                quote! { { let __item = #accessor; #body } }
            }
        };
        // A single instance is one unit, and it belongs to the store whose
        // range opens on it. Without this every store evaluates it and the
        // contribution is counted once per store. Only the cost and the
        // assembly are cut; the jacobian and the slot walk cover everything.
        let wrap_ranged = |accessor: &TokenStream2, body: TokenStream2| -> TokenStream2 {
            let inner = wrap(accessor, body);
            quote! { if __r.0 == 0 { #inner } }
        };

        merged_cost.push(wrap_ranged(accessor_read, quote! {
            let #self_var = __item;
            let #root_var = &*__self_ref;
            #(#cost_entries)*
        }));
        if jacobian {
            let ct_entries = &group.ct_entries;
            merged_ct.push(wrap(accessor_read, quote! {
                let #self_var = __item;
                let #root_var = &*__self_ref;
                #(#ct_entries)*
            }));
        }

        merged_containers.push(container_id(&[], "self"));
        merged_weights.push(quote! { 1u64 });
        // A single instance is claimed by the store whose range opens on
        // it, the same store that sweeps it.
        if group.a_param_count > 0
            && let Some(hb) = registry_lookup(&group.type_name)
                .and_then(|l| l.self_block_field.clone())
        {
            let a_count = group.a_param_count;
            let a_idx = &group.a_idx_stmts;
            let hb_id = syn::Ident::new(&hb, proc_macro2::Span::call_site());
            let arr = store_array_ident(&group.type_name, &hb);
            let cid = container_id(&[], "self");
            let inner = quote! {
                let mut __a_idx = [u32::MAX; #a_count];
                #(#a_idx)*
                let __g = __item.#hb_id.slot();
                if __g != u32::MAX && !__store.#arr.holds(__g as usize) {
                    __store.#arr.push_at(__g, __g, &__a_idx);
                }
            };
            let bound = wrap(accessor_read, inner);
            self_claim_walks.push(quote! {
                if __split {
                    let __r = arael::store::walk_range(__ranges, #cid);
                    if __r.0 == 0 { #bound }
                }
            });
        }
        let gh_accessor = accessor_read;
        let sweep = wrap_ranged(gh_accessor, quote! { #(#gh_entries)* });
        merged_gh.push((sweep, group.sum_writes.clone()));

        if !jac_entries.is_empty() {
            merged_jac.push(wrap(accessor_read, quote! {
                let #self_var = __item;
                let #root_var = &*__self_ref;
                let __jac_idx: std::vec::Vec<u32> = {
                    let mut __a_idx = [0u32; #a_count];
                    #(#a_idx_stmts)*
                    __a_idx.to_vec()
                };
                let __jac_a_idx = __jac_idx.clone();
                let _ = &__jac_a_idx;
                #(#jac_entries)*
                __jac_cid += 1;
            }));
        }

        if has_ci {
            merged_sbi.push(wrap(accessor_write, quote! {
                #ci_set
                __cid += 1;
            }));
        }
    }

    // Emit merged cross-constraint loops (one per collection, all attributes inside)
    for group in cross_groups.values() {
        let rc_ident = &group.rc_ident;
        let prefix = &group.prefix;
        let ctn = nested_container(prefix);   // `self` (root-level) or `__seg{n-1}` (nested)
        let a_param_count = group.a_param_count;
        let b_param_count = group.b_param_count;
        let a_idx_stmts = &group.a_idx_stmts;
        let b_idx_stmts = &group.b_idx_stmts;
        let resolve_stmts = &group.resolve_stmts;
        let _wiring_resolve_stmts = &group.wiring_resolve_stmts;
        let root_var = &group.root_var_ident;
        let cost_entries = &group.cost_entries;
        let gh_entries = &group.gh_entries;
        let jac_entries = &group.jac_entries;
        let ci_set = group.constraint_index_field.as_ref().map(|fi| {
            quote! { __frine.#fi = __cid; }
        });

        loop_containers.push(container_id(prefix, &rc_ident.to_string()));
        loop_weights.push(unit_count_expr(prefix, rc_ident));
        let __it = sweep_iter_for(prefix, false);
        cost_loops.push(wrap_in_prefix_sweep(prefix, false, quote! {
            for __frine in #ctn.#rc_ident.#__it {
                #(#resolve_stmts)*
                let #root_var = &*__self_ref;
                #(#cost_entries)*
            }
        }));
        if jacobian {
            let ct_entries = &group.ct_entries;
            ct_loops.push(wrap_in_prefix(prefix, false, quote! {
                for __frine in #ctn.#rc_ident.iter() {
                    #(#resolve_stmts)*
                    let #root_var = &*__self_ref;
                    #(#ct_entries)*
                }
            }));
        }

        // Entries carry their own ref rereads at the top; root reads go
        // through `self` (renamed at entry creation).
        let __it = sweep_iter_for(prefix, false);
        let sweep = wrap_in_prefix_sweep(prefix, false, quote! {
            for __frine in #ctn.#rc_ident.#__it {
                #(#gh_entries)*
            }
        });
        grad_hessian_loops.push((sweep, group.sum_writes.clone()));

        if !jac_entries.is_empty() {
            jacobian_loops.push(wrap_in_prefix(prefix, false, quote! {
                for __frine in #ctn.#rc_ident.iter() {
                    #(#resolve_stmts)*
                    let #root_var = &*__self_ref;
                    let __jac_idx: std::vec::Vec<u32> = {
                        let mut __a_idx = [0u32; #a_param_count];
                        #(#a_idx_stmts)*
                        let mut __b_idx = [0u32; #b_param_count];
                        #(#b_idx_stmts)*
                        let mut __v = std::vec::Vec::with_capacity(#a_param_count + #b_param_count);
                        __v.extend_from_slice(&__a_idx);
                        __v.extend_from_slice(&__b_idx);
                        __v
                    };
                    #(#jac_entries)*
                    __jac_cid += 1;
                }
            }));
        }

        if !group.parent_refs_mode && let Some((cname, pdesc)) = &group.parent_cross_desc {
            // Shared parent block: every instance under one parent must
            // agree on its pair -- one accumulator holds exactly one
            // (A, B) tile. Checked once per solve setup, not per
            // iteration. (The parent-refs form has nothing to check: the
            // pair is the parent's own.)
            let msg = syn::LitStr::new(&format!(
                "{}: all instances under one parent must reference the same \
                 entity pair -- they share the CrossBlock `{}`; the first \
                 instance wired param indices ({{:?}}, {{:?}}), a later \
                 instance has ({{:?}}, {{:?}})",
                cname, pdesc), proc_macro2::Span::call_site());
            set_block_indices_loops.push(wrap_in_prefix(prefix, true, quote! {
                let mut __wired: Option<([u32; #a_param_count], [u32; #b_param_count])> = None;
                for __frine in #ctn.#rc_ident.iter_mut() {
                    #(#resolve_stmts)*
                    let mut __a_idx = [0u32; #a_param_count];
                    #(#a_idx_stmts)*
                    let mut __b_idx = [0u32; #b_param_count];
                    #(#b_idx_stmts)*
                    match &__wired {
                        None => {
                            __wired = Some((__a_idx, __b_idx));
                        }
                        Some((__wa, __wb)) => {
                            if *__wa != __a_idx || *__wb != __b_idx {
                                panic!(#msg, __wa, __wb, __a_idx, __b_idx);
                            }
                        }
                    }
                    #ci_set
                    #cid_bump
                }
            }));
        } else if has_ci {
            set_block_indices_loops.push(wrap_in_prefix(prefix, true, quote! {
                for __frine in #ctn.#rc_ident.iter_mut() {
                    #ci_set
                    __cid += 1;
                }
            }));
        }
    }

    // Emit the merged N-ary loops, one per collection.
    for group in triplet_groups.values() {
        let rc_ident = &group.rc_ident;
        let tp = group.triplet_param_count;
        let triplet_idx_stmts = &group.triplet_idx_stmts;
        let resolve_stmts = &group.resolve_stmts;
        let root_var = &group.root_var_ident;
        let cost_entries = &group.cost_entries;
        let gh_entries = &group.gh_entries;
        let jac_entries = &group.jac_entries;
        let ci_set = group.constraint_index_field.as_ref().map(|fi| {
            quote! { __frine.#fi = __cid; }
        });

        // `self.<coll>` for a root collection; the mixed form's collection
        // sits below the root, reached through the prefix loops.
        let prefix = &group.prefix;
        let ctn = nested_container(prefix);
        loop_containers.push(container_id(prefix, &rc_ident.to_string()));
        loop_weights.push(unit_count_expr(prefix, rc_ident));

        // The claim walk takes the sweep's own walk -- the outermost level
        // cut to this store's range -- and names every participant the
        // entries below write through a ref.
        if !group.claim_entries.is_empty() {
            let claim_entries = &group.claim_entries;
            let cid = container_id(prefix, &rc_ident.to_string());
            let it = sweep_iter_for(prefix, false);
            let body = quote! {
                for __frine in #ctn.#rc_ident.#it {
                    let _ = &__frine;
                    #(#resolve_stmts)*
                    #(#claim_entries)*
                }
            };
            let r = quote! { __r };
            let walk = wrap_in_prefix_ranged(prefix, false, body, None, false, Some(&r));
            self_claim_walks.push(quote! {
                if __split {
                    let __r = arael::store::walk_range(__ranges, #cid);
                    #walk
                }
            });
        }

        let __it = sweep_iter_for(prefix, false);
        cost_loops.push(wrap_in_prefix_sweep(prefix, false, quote! {
            for __frine in #ctn.#rc_ident.#__it {
                #(#resolve_stmts)*
                let #root_var = &*__self_ref;
                #(#cost_entries)*
            }
        }));
        if jacobian {
            let ct_entries = &group.ct_entries;
            ct_loops.push(wrap_in_prefix(prefix, false, quote! {
                for __frine in #ctn.#rc_ident.iter() {
                    #(#resolve_stmts)*
                    let #root_var = &*__self_ref;
                    #(#ct_entries)*
                }
            }));
        }

        let entity_offsets = &group.entity_offsets;
        let entity_offsets_len = entity_offsets.len();
        // Only a COO write reads the index array and the entity
        // spans -- self and cross writes reach the store by their slot --
        // and the loop-level resolves are there to feed that build, the
        // entries re-establishing their own bindings. Several entry forms
        // can be the reader, so ask the tokens: without one, the array is
        // a write_indices call per parameter per instance that nothing
        // ever looks at.
        let reads_idx = gh_entries.iter().any(|e| {
            let s = e.to_string();
            s.contains("__all_idx") || s.contains("__entity_offsets")
        });
        let idx_prelude = if reads_idx {
            quote! {
                #(#resolve_stmts)*
                let mut __all_idx = [0u32; #tp];
                #(#triplet_idx_stmts)*
                let __entity_offsets: [u32; #entity_offsets_len] = [#(#entity_offsets),*];
            }
        } else {
            quote! {}
        };
        let __it = sweep_iter_for(prefix, false);
        let sweep = wrap_in_prefix_sweep(prefix, false, quote! {
            for __frine in #ctn.#rc_ident.#__it {
                #idx_prelude
                #(#gh_entries)*
            }
        });
        grad_hessian_loops.push((sweep, group.sum_writes.clone()));

        if !jac_entries.is_empty() {
            jacobian_loops.push(wrap_in_prefix(prefix, false, quote! {
                for __frine in #ctn.#rc_ident.iter() {
                    #(#resolve_stmts)*
                    let #root_var = &*__self_ref;
                    let __jac_idx: std::vec::Vec<u32> = {
                        let mut __all_idx = [0u32; #tp];
                        #(#triplet_idx_stmts)*
                        __all_idx.to_vec()
                    };
                    #(#jac_entries)*
                    __jac_cid += 1;
                }
            }));
        }

        // The store holds the indices and the blocks their slot, so what
        // is left is the constraint id.
        if has_ci {
            set_block_indices_loops.push(wrap_in_prefix(prefix, true, quote! {
                for __frine in #ctn.#rc_ident.iter_mut() {
                    #ci_set
                    __cid += 1;
                }
            }));
        }
    }

    // Prepend merged SelfBlock loops before cross/triplet loops
    // so entities get lower constraint IDs than cross-block constraints.
    let mut ordered_cost = merged_cost; ordered_cost.append(&mut cost_loops);
    let mut ordered_ct = merged_ct; ordered_ct.append(&mut ct_loops);
    let ct_loops = ordered_ct;
    let cost_loops = ordered_cost;
    merged_gh.append(&mut grad_hessian_loops);
    let grad_hessian_loops = merged_gh;
    let walk_containers = {
        let mut v = merged_containers; v.append(&mut loop_containers); v
    };
    let walk_weights = {
        let mut v = merged_weights; v.append(&mut loop_weights); v
    };
    // Each walk opens by naming the slot range it covers. The number is
    // its position in this list, and the two lists are in step (checked
    // below), so one cut means the same thing to the cost sweep and the
    // assembly sweep. An empty table is the whole model, which is what
    // every caller passes until a cut exists to fill it.
    let with_range = |k: usize, w: &TokenStream2| {
        let c = walk_containers.get(k).copied().unwrap_or(0);
        quote! {
            {
                let __r = arael::store::walk_range(__ranges, #c);
                let _ = &__r;
                #w
            }
        }
    };
    let mut ordered_jac = merged_jac; ordered_jac.append(&mut jacobian_loops);
    let jacobian_loops = ordered_jac;
    let mut ordered_sbi = merged_sbi; ordered_sbi.append(&mut set_block_indices_loops);
    let set_block_indices_loops = ordered_sbi;
    // The numbering walk, and the parent-cross agreement check that rides
    // it; nothing at all when neither applies.
    let (number_constraints_fn, number_constraints_call) = if set_block_indices_loops.is_empty() {
        (quote! {}, quote! {})
    } else {
        let cid_decl = if has_ci { quote! { let mut __cid: u32 = 0; } } else { quote! {} };
        (quote! {
            /// Number every constraint instance in walk order, for the
            /// `constraint_index` fields, and check that the instances
            /// sharing a parent's CrossBlock agree on their pair.
            fn __number_constraints(&mut self) {
                #cid_decl
                #(#set_block_indices_loops)*
            }
        }, quote! { self.__number_constraints(); })
    };

    // Generate methods on root -- precision-aware
    let prec_type: syn::Type = syn::parse_str(precision)
        .map_err(|e| syn::Error::new(proc_macro2::Span::call_site(),
            format!("invalid precision type '{}': {}", precision, e)))?;

    // Each sweep is its own method. The inlining budget is per function,
    // so a model with many collections would otherwise grow one body past
    // it and lose the inlining of the block accumulation and the checked
    // collection access that a small body keeps. Each method sums into a
    // partial of its own, added once by the caller, which is the sum the
    // single body already formed.
    // The accumulator's value at the end of a sweep, the remainder included.
    let cost_ret: TokenStream2 = if cost_kahan {
        from_acc(quote! { (__cost - __cost_c) })
    } else {
        from_acc(quote! { __cost })
    };
    // A sweep method hands back its partial with its remainder, so the
    // caller's merge loses nothing at the boundary.
    let (sweep_ret_ty, sweep_ret): (TokenStream2, TokenStream2) = if cost_kahan {
        (quote! { (#acc_type, #acc_type) }, quote! { (__cost, __cost_c) })
    } else {
        (quote! { #acc_type }, quote! { __cost })
    };
    let sweep_call = |call: TokenStream2| -> TokenStream2 {
        if cost_kahan {
            let merge = cost_merge(quote! { __s }, quote! { __c });
            quote! { { let (__s, __c) = #call; #merge } }
        } else {
            cost_add(call)
        }
    };

    // The cost walks and the assembly walks are numbered the same, because
    // one cut has to mean the same thing to both: every emission site above
    // pushes one of each, in the same order, with nothing between them that
    // can skip one. If that ever stops holding, walk `k` names two
    // different containers and a range cuts the wrong one, silently -- so
    // it is checked here rather than left to hold by habit.
    if walk_containers.len() != grad_hessian_loops.len() {
        return Err(syn::Error::new(proc_macro2::Span::call_site(), format!(
            "`{}`: {} walks but {} of them recorded a container. Every push of a \
             walk has to record which container cuts it, in the same order.",
            root_name, grad_hessian_loops.len(), walk_containers.len())));
    }
    if cost_loops.len() != grad_hessian_loops.len() {
        return Err(syn::Error::new(proc_macro2::Span::call_site(), format!(
            "`{}`: the cost and assembly walks came out of step ({} against {}). \
             They are numbered together, so an emission site that pushes one has \
             to push the other.",
            root_name, cost_loops.len(), grad_hessian_loops.len())));
    }
    let mut gh_sweep_methods: Vec<TokenStream2> = Vec::new();
    // The calls against a shared binding of the model, which is what a
    // dispatched task holds and what the sequential loop binds the same
    // way: one list per instantiation.
    let mut gh_calls_m: Vec<TokenStream2> = Vec::new();
    let mut gh_calls_split_m: Vec<TokenStream2> = Vec::new();
    for (i, (body, writes)) in grad_hessian_loops.iter().enumerate() {
        let sweep = with_range(i, body);
        let name = syn::Ident::new(
            &format!("__compute_sweep{i}"), proc_macro2::Span::call_site());
        // `SPLIT` says whether the store holds part of its container (a
        // thread's) or all of it, which decides how every write addresses
        // its array. A constant of the instantiation rather than a flag:
        // a single body with both paths in it costs the short residuals a
        // few percent of the sweep however the flag reaches the write,
        // and the whole-store copy must not pay for the map at all.
        let (open_sums, close_sums) = block_sums.borrow().around(writes, precision, &wide_type);
        gh_sweep_methods.push(quote! {
            #[inline(never)]
            #[allow(unused_variables)]
            fn #name<const SPLIT: bool>(#sweep_self, __store: &mut #store_ty, params: &[#prec_type], __ranges: &[(u32, u32)]) -> #sweep_ret_ty {
                use arael::utils::{Float as _, SelectIndex as _};
                use arael::store::Leaves as _;
                #sweep_self_ref
                let __split: bool = SPLIT;
                #cost_decl
                #open_sums
                #sweep
                #close_sums
                #sweep_ret
            }
        });
        gh_calls_m.push(sweep_call(quote! { __model.#name::<false>(__store, params, __ranges) }));
        gh_calls_split_m.push(sweep_call(quote! { __model.#name::<true>(__store, params, __ranges) }));
    }

    // A whole store is an empty cut, the same test the build makes. Only
    // a root that can thread ever has a split store, so only it carries
    // the second instantiation.
    let gh_dispatch = if par {
        quote! {
            if __cut.is_empty() { #(#gh_calls_m)* } else { #(#gh_calls_split_m)* }
        }
    } else {
        quote! { #(#gh_calls_m)* }
    };

    // The merge of every store's accumulator into the caller's, in store
    // order.
    let cost_gather = if cost_kahan {
        let m = cost_merge(quote! { __store.__cost.0 }, quote! { __store.__cost.1 });
        quote! { for __store in __stores.iter() { #m } }
    } else {
        let m = cost_merge(quote! { __store.__cost }, quote! {});
        quote! { for __store in __stores.iter() { #m } }
    };

    // The cost-only sweeps are split the same way. They only read, so
    // they take a shared borrow and rebind the reborrow the bodies use.
    let mut cost_sweep_methods: Vec<TokenStream2> = Vec::new();
    let mut cost_sweep_calls_m: Vec<TokenStream2> = Vec::new();
    for (i, body) in cost_loops.iter().enumerate() {
        let sweep = with_range(i, body);
        let name = syn::Ident::new(
            &format!("__cost_sweep{i}"), proc_macro2::Span::call_site());
        cost_sweep_methods.push(quote! {
            #[inline(never)]
            #[allow(unused_variables)]
            fn #name(&self, params: &[#prec_type], __ranges: &[(u32, u32)]) -> #sweep_ret_ty {
                use arael::utils::{Float as _, SelectIndex as _};
                use arael::store::Leaves as _;
                let __self_ref = &*self;
                #cost_decl
                #sweep
                #sweep_ret
            }
        });
        cost_sweep_calls_m.push(sweep_call(quote! { __model.#name(params, __ranges) }));
    }

    // One region shape for the assembly and the cost: every store sweeps
    // its own ranges into its own accumulator, and the join after it
    // merges the stores in order. Dispatching asks the model for `Sync`,
    // which a `seq` root should not have to be -- one holding an `Rc` is
    // a perfectly good sequential model -- so only a threaded root gets
    // the dispatch; the rest walk their one store in place.
    let region_over = |first: TokenStream2, calls: TokenStream2| -> TokenStream2 {
        let task = quote! {
            let __ranges = __cut.store(__si);
            let __ts = __clock.start();
            #first
            #cost_decl
            #calls
            __store.__cost = #sweep_ret;
            __store.__time = __clock.stop(__ts);
        };
        if par {
            quote! {
                arael::store::run_indexed(&*self, __par, __stores, |__model, __si, __store| { #task });
            }
        } else {
            quote! {
                let __model = &*self;
                for (__si, __store) in __stores.iter_mut().enumerate() { #task }
            }
        }
    };
    // An assembly's task zeroes its store before it sweeps, so the
    // zeroing runs on every thread. A cost sweep writes no blocks and
    // leaves the last assembly's in place.
    let zero_first = quote! {
        __store.zero();
        __store.__zero = __clock.stop(__ts);
    };
    let region = region_over(zero_first, gh_dispatch);
    let cost_region = region_over(quote! {}, quote! { #(#cost_sweep_calls_m)* });

    // The store's arrays and the walk that fills them: one array per
    // containment path and block field, read-only, in the same container
    // order the slot walk numbers by, so an instance's slot is where its
    // entry landed.
    let mut store_names: Vec<syn::Ident> = Vec::new();
    let mut store_tys: Vec<TokenStream2> = Vec::new();
    // Each array's type by name, for the bytes one whole store holds.
    let mut store_ty_of: std::collections::HashMap<String, TokenStream2> =
        std::collections::HashMap::new();
    let mut store_seen: std::collections::HashSet<String> = std::collections::HashSet::new();
    // The self arrays alone carry gradient stashes.
    let mut store_self_names: Vec<syn::Ident> = Vec::new();
    // Per self array, one slot-count term per path to its type: a split
    // store sizes its map to their sum before it claims.
    let mut store_self_counts: std::collections::HashMap<String, Vec<TokenStream2>> =
        std::collections::HashMap::new();
    // The cross arrays, in a stable order, so a store's run can be told
    // which global slot it opens on.
    let mut store_cross_names: Vec<syn::Ident> = Vec::new();
    // Per cross array, one count term per path to its type, for the
    // shape a build is recorded under.
    let mut store_cross_counts: std::collections::HashMap<String, Vec<TokenStream2>> =
        std::collections::HashMap::new();
    // Per cross array, one term per path to its type: the blocks a store
    // takes from its range of that path's walk.
    let mut store_cross_range_counts: std::collections::HashMap<String, Vec<TokenStream2>> =
        std::collections::HashMap::new();
    // The arrays stored at their live size, whose value bytes a build
    // reads off the stores rather than off a per-block constant: the
    // cross ones, held by one store each, and the self ones, held by
    // every store whose range touches the entity.
    let mut store_var_names: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut store_var_self_names: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut build_walks: Vec<TokenStream2> = Vec::new();
    let mut grouping_walks = Vec::new();
    {
        let mut types: Vec<&String> = reachable.iter().collect();
        types.sort();
        let root_str = root_name.to_string();
        for type_name in types {
            let Some(layout) = registry_lookup(type_name) else { continue };
            let self_field = layout.self_block_field.clone();
            let self_var = layout.self_block_var;
            let cross_fields = layout.cross_block_fields.clone();
            if self_field.is_none() && cross_fields.is_empty() { continue; }
            let paths: Vec<Vec<AccessSegment>> = if type_name == &root_str {
                vec![Vec::new()]
            } else {
                containment_paths(root_fields, &root_str, type_name)
            };
            // One array for the type, filled by every path to it in turn.
            for path in paths.into_iter() {
                let item: TokenStream2 = match path.len().checked_sub(1) {
                    Some(last) => {
                        let i = syn::Ident::new(&format!("__seg{}", last), proc_macro2::Span::call_site());
                        quote! { #i }
                    }
                    None => quote! { (*self) },
                };
                // Every level above this one, root-most first, with the
                // type it holds: an ancestor side names one of these.
                let level_types = store_path_types(&root_str, &path);
                let ancestors: Vec<(TokenStream2, String)> = level_types.iter().enumerate()
                    .take(level_types.len().saturating_sub(1))
                    .map(|(l, t)| {
                        let i = syn::Ident::new(&format!("__seg{}", l), proc_macro2::Span::call_site());
                        (quote! { #i }, t.clone())
                    })
                    .collect();
                // Self entries go to every store whole, so their walk is
                // not cut; cross entries belong to the store that owns the
                // unit they sit under, so theirs is.
                let mut body_self: Vec<TokenStream2> = Vec::new();
                let mut body: Vec<TokenStream2> = Vec::new();
                // The cross arrays `body` pushes to, one block each per unit
                // of the walk.
                let mut body_arrays: Vec<String> = Vec::new();
                // The type's own self block: its indices are its params.
                if let Some(hb) = &self_field {
                    let n = param_total(type_name);
                    if n > 0 {
                        let m = n * (n + 1) / 2;
                        let name = store_array_ident(type_name, hb);
                        let idx = syn::Ident::new("__idx", proc_macro2::Span::call_site());
                        let (_, stmts) = store_idx_stmts(type_name, &item, &idx);
                        body_self.push(quote! {
                            {
                                let mut #idx = [u32::MAX; #n];
                                #(#stmts)*
                                // Only a whole store holds every entity of
                                // the container. A split one holds what its
                                // own range writes, which the constraint
                                // walks claim -- walking the container here
                                // would give it entities it never touches.
                                if !__split {
                                    let __e = __store.#name.len() as u32;
                                    __store.#name.push(__e, &#idx);
                                }
                            }
                        });
                        store_self_counts.entry(name.to_string()).or_default()
                            .push(slot_count_expr(&path));
                        if store_seen.insert(name.to_string()) {
                            // A `VarSelfBlock` field takes the slab that
                            // stores each entity at its live size.
                            let ty = if self_var {
                                store_var_self_names.insert(name.to_string());
                                quote! { arael::store::VarSelfBlockArray<#n, #cast_type, #grad_policy> }
                            } else {
                                quote! { arael::store::SelfBlockArray<#n, #m, #cast_type, #grad_policy> }
                            };
                            store_ty_of.insert(name.to_string(), ty.clone());
                            store_self_names.push(name.clone());
                            store_names.push(name);
                            store_tys.push(ty);
                        }
                    }
                }
                // Each cross tile: its two sides are its type arguments.
                for field in &cross_fields {
                    let (fname, a_type, b_type, over) = (&field.name, &field.a, &field.b, &field.over);
                    let (na, nb) = (param_total(a_type), param_total(b_type));
                    if na == 0 || nb == 0 { continue; }
                    // A block with no array has nowhere to be written, so
                    // an unresolved side is an error here rather than a
                    // silently missing tile later.
                    let Some((a_acc, b_acc, guard)) = store_cross_sides(
                        type_name, a_type, b_type, over.as_ref(), &item, &ancestors, &root_str)
                    else {
                        return Err(syn::Error::new(proc_macro2::Span::call_site(), format!(
                            "`{}`: cannot tell which instances `{}.{}: {}` \
                             couples. Each side is a `Ref` field of `{}` (taken in \
                             declaration order), the containing parent, or the root; name \
                             them with #[arael(cross = (a, b))] when several refs fit.",
                            root_name, type_name, fname, field.spelled(), type_name)));
                    };
                    let ai = syn::Ident::new("__ai", proc_macro2::Span::call_site());
                    let bi = syn::Ident::new("__bi", proc_macro2::Span::call_site());
                    let (_, a_stmts) = store_idx_stmts(a_type, &a_acc, &ai);
                    let (_, b_stmts) = store_idx_stmts(b_type, &b_acc, &bi);
                    if grouping_fields.contains(&(type_name.clone(), fname.clone())) {
                        let pair = quote! {
                            let mut #ai = [u32::MAX; #na];
                            let mut #bi = [u32::MAX; #nb];
                            #(#a_stmts)*
                            #(#b_stmts)*
                            if let (Some(a), Some(b)) = (
                                #ai.iter().copied().find(|&i| i != u32::MAX),
                                #bi.iter().copied().find(|&i| i != u32::MAX),
                            ) {
                                __pairs.push((a, b));
                            }
                        };
                        let inner = if guard.is_empty() {
                            quote! { { #pair } }
                        } else {
                            quote! { if #guard { #pair } }
                        };
                        grouping_walks.push(wrap_in_prefix_scoped(&path, false, inner, None, false));
                    }
                    let pcount = na * nb;
                    let name = store_array_ident(type_name, fname);
                    // A guarded pair (the parent-owned form) leaves the
                    // indices inactive when there is no child to read, so
                    // the entry still takes its slot and scatters nothing.
                    // A split store holds only the entities its own range
                    // writes, so each side claims a place here -- this walk
                    // knows which instances are the store's. Claiming twice
                    // is a no-op. Inside the guard, where the accessors are.
                    let claim_a = self_claim(a_type, &a_acc, &ai);
                    let claim_b = self_claim(b_type, &b_acc, &bi);
                    let claims = quote! { if __split { #claim_a #claim_b } };
                    // A block of an array with keep bits that no kept
                    // constraint writes is left the same way: inactive, in
                    // its slot, out of the Hessian pattern.
                    let kept = keep_index.get(&name.to_string()).map(|k| {
                        let f = syn::Ident::new(fname, proc_macro2::Span::call_site());
                        quote! { __keep.kept(#k, #item.#f.slot()) }
                    });
                    let fill = match (kept, guard.is_empty()) {
                        (None, true) => quote! { #(#a_stmts)* #(#b_stmts)* #claims },
                        (None, false) => quote! { if #guard { #(#a_stmts)* #(#b_stmts)* #claims } },
                        (Some(kept), true) => quote! { if #kept { #(#a_stmts)* #(#b_stmts)* #claims } },
                        (Some(kept), false) => quote! { if #kept && #guard { #(#a_stmts)* #(#b_stmts)* #claims } },
                    };
                    body.push(quote! {
                        {
                            let mut #ai = [u32::MAX; #na];
                            let mut #bi = [u32::MAX; #nb];
                            #fill
                            __store.#name.push(&#ai, &#bi);
                        }
                    });
                    store_cross_counts.entry(name.to_string()).or_default()
                        .push(slot_count_expr(&path));
                    body_arrays.push(name.to_string());
                    if store_seen.insert(name.to_string()) {
                        // A `VarCrossBlock` field takes the array that
                        // stores each block at its live size.
                        let ty = if field.var {
                            store_var_names.insert(name.to_string());
                            quote! { arael::store::VarCrossBlockArray<#na, #nb, #cast_type> }
                        } else {
                            quote! { arael::store::CrossBlockArray<#na, #nb, #pcount, #cast_type> }
                        };
                        store_ty_of.insert(name.to_string(), ty.clone());
                        store_cross_names.push(name.clone());
                        store_names.push(name);
                        store_tys.push(ty);
                    }
                }
                if !body_self.is_empty() {
                    let inner = quote! { #(#body_self)* };
                    build_walks.push(if path.is_empty() {
                        inner
                    } else {
                        wrap_in_prefix_scoped(&path, false, inner, None, false)
                    });
                }
                if !body.is_empty() {
                    let cid = container_id(&path, "self");
                    let inner = quote! { #(#body)* };
                    let walk = if path.is_empty() {
                        // One unit: it belongs to whichever store opens at 0.
                        quote! { if __r.0 == 0 { #inner } }
                    } else {
                        wrap_in_prefix_ranged(&path, false, inner, None, false,
                            Some(&quote! { __r }))
                    };
                    build_walks.push(quote! {
                        {
                            let __r = arael::store::walk_range(__ranges, #cid);
                            let _ = &__r;
                            #walk
                        }
                    });
                    // The same walk, counting its units.
                    let count_walk = if path.is_empty() {
                        quote! { if __r.0 == 0 { __n += 1; } }
                    } else {
                        wrap_in_prefix_ranged(&path, false, quote! { __n += 1; }, None, false,
                            Some(&quote! { __r }))
                    };
                    let units = quote! {
                        {
                            let __r = arael::store::walk_range(__ranges, #cid);
                            let mut __n = 0usize;
                            #count_walk
                            __n
                        }
                    };
                    for name in body_arrays {
                        store_cross_range_counts.entry(name).or_default().push(units.clone());
                    }
                }
            }
        }
    }

    // The slot count of each self array, in the arrays' order: the sum
    // over every path to its type.
    let store_self_slot_counts: Vec<TokenStream2> = store_self_names.iter().map(|name| {
        let terms = &store_self_counts[&name.to_string()];
        quote! { (0u64 #(+ #terms)*) as usize }
    }).collect();
    // The blocks each cross array takes from a store's ranges, in the
    // arrays' order.
    let store_cross_range_terms: Vec<TokenStream2> = store_cross_names.iter().map(|name| {
        let terms = &store_cross_range_counts[&name.to_string()];
        quote! { 0usize #(+ #terms)* }
    }).collect();
    // The keep bits: the slot count of each array that takes them, in
    // index order, and the walks that mark, one per instance walk.
    let mut keep_slot_terms: Vec<TokenStream2> = Vec::new();
    for name in keep_index.keys() {
        let Some(terms) = store_cross_counts.get(name) else {
            return Err(syn::Error::new(root_name.span(), format!(
                "`{}`: a constraint writes the cross block array `{}`, which the block store \
                 does not hold (internal error)", root_name, name)));
        };
        keep_slot_terms.push(quote! { (0u64 #(+ #terms)*) as usize });
    }
    let keep_walks: Vec<TokenStream2> = keep_groups.values().filter_map(|(walk, marks)| {
        let bodies: Vec<TokenStream2> = marks.iter().filter_map(|(guard, writes)| {
            let ms: Vec<TokenStream2> = writes.iter().filter_map(|(name, target)| {
                keep_index.get(name).map(|k| quote! { __keep.mark(#k, #target.slot()); })
            }).collect();
            (!ms.is_empty()).then(|| quote! { if #guard { #(#ms)* } })
        }).collect();
        (!bodies.is_empty()).then(|| walk.whole(&quote! { #(#bodies)* }))
    }).collect();
    // The model's shape: the count of every block array, self arrays
    // then cross arrays. A build is recorded under it, and a direct call
    // with a model of another shape trips on it. Counts only: the same
    // counts with other refs pass, so it is a tripwire, not the contract
    // (a context is for one structure).
    let store_shape_terms: Vec<TokenStream2> = store_self_names.iter()
        .map(|name| &store_self_counts[&name.to_string()])
        .chain(store_cross_names.iter().map(|name| &store_cross_counts[&name.to_string()]))
        .map(|terms| quote! { (0u64 #(+ #terms)*) })
        .collect();
    let n_shape = store_shape_terms.len();
    // What one whole store of the model holds, recorded with every
    // build: the block counts and the bytes they take with nothing
    // duplicated, so a solve's report can set the split stores against it.
    let whole_self_terms: Vec<&TokenStream2> = store_self_names.iter()
        .flat_map(|name| store_self_counts[&name.to_string()].iter()).collect();
    let whole_cross_terms: Vec<&TokenStream2> = store_cross_names.iter()
        .flat_map(|name| store_cross_counts[&name.to_string()].iter()).collect();
    let whole_bytes_terms: Vec<TokenStream2> = store_self_names.iter().chain(store_cross_names.iter())
        .map(|name| {
            let key = name.to_string();
            let ty = &store_ty_of[&key];
            let terms = store_self_counts.get(&key).or_else(|| store_cross_counts.get(&key)).unwrap();
            if store_var_names.contains(&key) || store_var_self_names.contains(&key) {
                quote! { <#ty>::META_BYTES * ((0u64 #(+ #terms)*) as usize) }
            } else {
                quote! { <#ty>::BLOCK_BYTES * ((0u64 #(+ #terms)*) as usize) }
            }
        })
        .collect();
    // The values of a variable-width array vary with the live
    // parameters, so their bytes are read off the built stores while
    // those are still borrowed: a cross block is held by one store, so
    // the sum over the stores is the whole model's; a self block is
    // held by every store whose range touches its entity, so the slab
    // counts each entity once over the stores. A root without such an
    // array emits nothing here.
    let var_names: Vec<&syn::Ident> = store_cross_names.iter()
        .filter(|n| store_var_names.contains(&n.to_string())).collect();
    let var_self_names: Vec<&syn::Ident> = store_self_names.iter()
        .filter(|n| store_var_self_names.contains(&n.to_string())).collect();
    let var_self_tys: Vec<&TokenStream2> = var_self_names.iter()
        .map(|n| &store_ty_of[&n.to_string()]).collect();
    let (whole_pre, var_bytes_term) = if var_names.is_empty() && var_self_names.is_empty() {
        (quote! {}, quote! {})
    } else {
        (quote! {
            let __var_bytes: usize = 0usize
                #(+ __stores.iter().map(|__s| __s.#var_names.value_bytes()).sum::<usize>())*
                #(+ <#var_self_tys>::whole_value_bytes(__stores.iter().map(|__s| &__s.#var_self_names)))*;
        }, quote! { + __var_bytes })
    };
    let set_whole = quote! {
        ctx.set_whole(arael::store::StoreFootprint {
            self_blocks: (0u64 #(+ #whole_self_terms)*) as usize,
            cross_blocks: (0u64 #(+ #whole_cross_terms)*) as usize,
            coo_entries: 0,
            bytes: 0usize #(+ #whole_bytes_terms)* #var_bytes_term,
        });
    };

    // A `seq` root, or a build without `rayon`, keeps one store and no cut: an
    // empty cut is the whole model in one store, which is what every walk
    // reads it as.
    let begin_cut = if par {
        quote! {
            let __n = ctx.threads();
            self.__build_cut(ctx.cut_mut(), __n);
        }
    } else {
        quote! {
            let __n = 1usize;
            ctx.cut_mut().clear();
        }
    };
    // The stores filled from their rows of the cut: on the sweep workers,
    // a store each, when the root threads its sweeps; the cross arrays
    // are opened in store order after.
    let fill_stores = if par {
        quote! {
            arael::store::run_indexed(&*self, __stores.len() > 1, __stores, |__model, __s, __store| {
                __model.__fill_kept(__store, __cut.store(__s), &__keep);
            });
        }
    } else {
        quote! {
            for (__s, __store) in __stores.iter_mut().enumerate() {
                self.__fill_kept(__store, __cut.store(__s), &__keep);
            }
        }
    };

    let cross_idx: Vec<syn::Index> =
        (0..store_cross_names.len()).map(syn::Index::from).collect();
    let n_cross = store_cross_names.len();
    // The tiled scatter names an array by its place in the store, in one
    // byte.
    if store_names.len() > u8::MAX as usize {
        return Err(syn::Error::new(proc_macro2::Span::call_site(), format!(
            "`{}`: {} block arrays; a root holds up to {}",
            root_name, store_names.len(), u8::MAX)));
    }
    let array_ids: Vec<syn::Index> = (0..store_names.len()).map(syn::Index::from).collect();
    let n_arrays = store_names.len();
    let transpose_dispatch = (!grouping_walks.is_empty()).then(|| {
        let arms = store_names.iter().zip(&array_ids)
            .filter(|(name, _)| store_cross_names.contains(name))
            .map(|(name, id)| quote! {
                #id => self.#name.transposed_block(index as usize, vals, base, stride, assign),
            });
        quote! {
            #[inline]
            fn transposed_block<F: arael::utils::Float>(
                &self, array: u8, index: u32, vals: &mut [F], base: usize, stride: usize, assign: bool,
            ) {
                match array {
                    #(#arms)*
                    _ => unreachable!("only a cross block can reverse orientation"),
                }
            }
        }
    });

    // Each container's slot count, in the order the ranges are keyed by.
    // Per container, what one of its units is worth: the instances every
    // walk it cuts puts under that unit. Within a container the per-instance
    // cost is the same for every unit, so it cancels out of the shares --
    // what does not cancel is how many instances a unit carries.
    let cut_walks: Vec<TokenStream2> = container_keys.borrow().iter().enumerate().map(|(cid, key)| {
        if key == "self" {
            // One unit, and it belongs to the store that opens on it.
            return quote! {
                __cut.set(0usize, #cid, 0u32, 1u32);
                for __s in 1..stores { __cut.set(__s, #cid, 1u32, 1u32); }
            };
        }
        let f = syn::Ident::new(key, proc_macro2::Span::call_site());
        let terms: Vec<&TokenStream2> = walk_containers.iter().enumerate()
            .filter(|(k, c)| **c == cid && k < &walk_weights.len())
            .map(|(k, _)| &walk_weights[k]).collect();
        let weight = if terms.is_empty() {
            quote! { 1u64 }
        } else {
            quote! { 0u64 #( + #terms )* }
        };
        quote! {
            {
                let __n = arael::store::Leaves::count(&self.#f) as u32;
                let mut __total = 0u64;
                arael::store::Leaves::each(&self.#f, |_, __u| { __total += #weight; });
                if __total == 0 {
                    // Nothing to weigh; an even split of the slots is as
                    // good an answer as any.
                    for __s in 0..stores {
                        let __lo = arael::store::cut(__n as usize, stores, __s) as u32;
                        let __hi = arael::store::cut(__n as usize, stores, __s + 1) as u32;
                        __cut.set(__s, #cid, __lo, __hi);
                    }
                } else {
                    let mut __acc = 0u64;
                    let mut __s = 0usize;
                    let mut __lo = 0u32;
                    arael::store::Leaves::each(&self.#f, |__slot, __u| {
                        __acc += #weight;
                        let __end = __slot + 1;
                        // A unit heavier than a whole share closes more
                        // than one store, which is the case no cut fixes.
                        while __s + 1 < stores
                            && __acc * (stores as u64) >= __total * ((__s + 1) as u64)
                        {
                            __cut.set(__s, #cid, __lo, __end);
                            __lo = __end;
                            __s += 1;
                        }
                    });
                    while __s < stores {
                        __cut.set(__s, #cid, __lo, __n);
                        __lo = __n;
                        __s += 1;
                    }
                }
            }
        }
    }).collect();

    let container_counts: Vec<TokenStream2> = container_keys.borrow().iter().map(|k| {
        if k == "self" {
            quote! { 1u32 }
        } else {
            let f = syn::Ident::new(k, proc_macro2::Span::call_site());
            quote! { arael::store::Leaves::count(&self.#f) as u32 }
        }
    }).collect();
    let n_containers = container_counts.len();

    // The cut and what it is built from exist for a root that splits its
    // walks; every other root reads an empty cut as the whole model and
    // needs none of this.
    // The pool reads the model from every task at once, so a threaded
    // root must be `Sync`. Asserted through the marker trait, whose
    // error names the way out; the `Sync` error beside it names the
    // field.
    let sync_check = if par {
        quote! {
            const _: fn() = {
                fn __sweeps_in_parallel<T: ?Sized + arael::store::SweepsInParallel>() {}
                __sweeps_in_parallel::<#root_name>
            };
        }
    } else {
        quote! {}
    };
    let cut_methods = if par {
        quote! {
            /// How many cross arrays a store holds, so a caller can size the
            /// running base.
            pub const __CROSS_ARRAYS: usize = #n_cross;

            /// How many slots each container has, in the order a cut keys
            /// its ranges by.
            pub fn __container_counts(&self) -> [u32; #n_containers] {
                [#(#container_counts),*]
            }

            /// Divide every container evenly among `stores`. A weighted
            /// split replaces the even one; the shape is the same either
            /// way, one range per store per container.
            pub fn __build_cut(&self, __cut: &mut arael::store::Cut, stores: usize) {
                // One store is the whole model, and an empty cut is how
                // every other part of the solve is told so.
                if stores <= 1 { __cut.clear(); return; }
                __cut.reset(stores, #n_containers);
                #(#cut_walks)*
            }
        }
    } else {
        quote! {}
    };

    let slot_walks: Vec<TokenStream2> = {
        let mut walks: Vec<TokenStream2> = Vec::new();
        let mut types: Vec<&String> = reachable.iter().collect();
        types.sort();
        for type_name in types {
            let Some(layout) = registry_lookup(type_name) else { continue };
            // Every block field the type declares, in a stable order.
            let mut fields: Vec<String> = Vec::new();
            if let Some(hb) = &layout.self_block_field { fields.push(hb.clone()); }
            for f in &layout.cross_block_fields { fields.push(f.name.clone()); }
            if fields.is_empty() { continue; }
            let field_idents: Vec<syn::Ident> = fields.iter()
                .map(|f| syn::Ident::new(f, proc_macro2::Span::call_site()))
                .collect();

            if type_name == &root_name.to_string() {
                // The root is one instance; its blocks are slot 0.
                walks.push(quote! { #(self.#field_idents.set_slot(0);)* });
                continue;
            }
            // One counter per block field, running across every path to
            // the type, because the array does too.
            let counters: Vec<syn::Ident> = fields.iter().map(|f| syn::Ident::new(
                &format!("__slot_{}_{}", type_name.to_lowercase(), f),
                proc_macro2::Span::call_site())).collect();
            let mut per_path: Vec<TokenStream2> = Vec::new();
            for path in containment_paths(root_fields, &root_name.to_string(), type_name) {
                let Some(last) = path.len().checked_sub(1) else { continue };
                let item = syn::Ident::new(&format!("__seg{}", last), proc_macro2::Span::call_site());
                let body = quote! {
                    #(#item.#field_idents.set_slot(#counters); #counters += 1;)*
                };
                per_path.push(wrap_in_prefix_scoped(&path, true, body, None, false));
            }
            if per_path.is_empty() { continue; }
            walks.push(quote! {
                #(let mut #counters: u32 = 0;)*
                #(#per_path)*
                #(let _ = #counters;)*
            });
        }
        walks
    };


    // advance(): fold accepted-step euler angle deltas. Recurses through
    // the whole model tree via Model::advance_params, so EA params at any
    // location (collections, root-level fields, direct-composed structs,
    // nested sub-models) are re-centered.
    let advance_call = quote! { arael::model::Model::advance_params(self, params); };

    // `extended_compute_call` now passes `grad` so the extended hook can
    // write gradient entries directly into the LM-provided slice. The
    // trait's width parameter is inferred from `params`.
    let extended_update_call =
        quote! { arael::model::ExtendedModel::extended_update(self, params); };
    // Extended hooks can read derivative caches even in the cost pass.
    let update_values = quote! {
        arael::model::Model::__update_params::<_, #custom>(self, params);
    };
    // The accumulator is the root type in the entry points and the cost
    // accumulator's type in calc_cost.
    let extended_cost_call =
        quote! { __cost += arael::model::ExtendedModel::extended_cost(self, params); };
    // The extended model's cost joins the sum like any other term.
    let extended_cost_call_acc =
        cost_add(to_acc(quote! { arael::model::ExtendedModel::extended_cost(self, params) }));
    // The hook runs after the join, on the calling thread, and pushes
    // into the first store's COO list -- its entries follow that store's
    // own in the position stream.
    let extended_compute_call =
        quote! {
            arael::model::ExtendedModel::extended_compute(
                self, params, grad, &mut __stores[0].__coo);
        };

    let extended_jacobian_call = if custom {
        quote! { arael::model::ExtendedModel::extended_jacobian(self, params, &mut __jac_rows, &mut __jac_cid); }
    } else {
        quote! {}
    };

    // The Hessian pattern is only knowable after a compute when a `coo`
    // constraint exists anywhere in the containment tree (its entries are
    // pushed at runtime). `extended` alone does NOT force it: whether a
    // hook pushes is observed by the probe below, once per solve.
    let requires_compute = uses_coo;
    let grouping_fn = (!grouping_walks.is_empty()).then(|| quote! {
        fn schur_grouping_candidates(&self, __pairs: &mut std::vec::Vec<(u32, u32)>) {
            #(#grouping_walks)*
        }
    });

    // An `extended` root's hook is handed the COO list, and only running
    // it says whether it pushes. The probe runs it alone -- no sweeps, no
    // store -- into a list of its own, and throws the gradient away.
    let extended_probe_fn = if custom {
        quote! {
            fn extended_hook_writes_coo(&mut self, params: &[#prec_type]) -> bool {
                let mut __probe = arael::model::Coo::<#cast_type>::new();
                let mut __grad = std::vec![0 as #prec_type; params.len()];
                arael::model::Model::update_params(self, params);
                arael::model::ExtendedModel::extended_update(self, params);
                arael::model::ExtendedModel::extended_compute(
                    self, params, &mut __grad, &mut __probe);
                !__probe.is_empty()
            }
        }
    } else {
        quote! {}
    };

    let ref_issue_walker = generate_ref_issue_walker(&root_name.to_string());

    // The first store owns the one reusable gradient buffer for this
    // context. Only an f32 root with wide gradients and several stores
    // needs it. A single store can narrow straight into the output.
    let clear_grad = quote! { grad.iter_mut().for_each(|g| *g = 0.0); };
    let gather_grad = quote! { for __store in __stores.iter() { __store.scatter_grad(grad); } };
    let mut grad_buffer = quote! {};
    let mut grad_bytes = quote! {};
    let mut reset_grad = quote! {};
    let (clear_grad, gather_grad) = if par && precision == "f32" && (grad_f64 || wide_sums) && !store_self_names.is_empty() {
        let acc = quote! { <#grad_policy as arael::store::GradPolicy<f32>>::Acc };
        grad_buffer = quote! { __wide_grad: std::vec::Vec<#acc>, };
        grad_bytes = quote! { __f.bytes += self.__wide_grad.len() * std::mem::size_of::<#acc>(); };
        reset_grad = quote! { self.__wide_grad.clear(); };
        let gather = quote! {
            if __par {
                let mut __wide = std::mem::take(&mut __stores[0].__wide_grad);
                __wide.resize(grad.len(), <#acc as arael::utils::Wide<f32>>::widen(0.0));
                for __store in __stores.iter() {
                    #(__store.#store_self_names.for_each_grad(|i, v| __wide[i] += v);)*
                }
                for (g, &v) in grad.iter_mut().zip(&__wide) {
                    *g = <#acc as arael::utils::Wide<f32>>::narrow(v);
                }
                __stores[0].__wide_grad = __wide;
            } else {
                #clear_grad
                #gather_grad
            }
        };
        (quote! {}, gather)
    } else {
        (clear_grad, gather_grad)
    };

    // The entry points own the root post-passes: Model::serialize_params /
    // deserialize_params stay pure tree walks, and the RootProblem impl
    // appends the block wiring / the extended-deserialize hook (the latter
    // via UFCS -- it carries no width in its signature).
    let mut tokens = quote! {

        /// Every Hessian block of this root, as one array per container
        /// and block field. Owned by the solve context, not the model.
        #[doc(hidden)]
        #[derive(Clone, Default)]
        pub struct #store_ty {
            #(#store_names: #store_tys,)*
            #grad_buffer
            /// The Hessian pairs this store's sweeps could not put in a
            /// tile: the COO entries of the constraints that declare one.
            /// Pushed in sweep order and read back in it, so the position
            /// stream a solve caches replays exactly.
            __coo: arael::model::Coo<#cast_type>,
            /// What this store's own range summed to. A dispatched region
            /// leaves it here and the join merges the stores in order, so
            /// the total does not depend on which finished first.
            __cost: #sweep_ret_ty,
            /// How long this store's own sweep took. The region's total
            /// beyond the longest of these is the dispatch, the wake-up
            /// and the join; the spread between longest and shortest is
            /// what the cut left unbalanced.
            __time: std::time::Duration,
            /// How much of that was the store's zeroing, the first step
            /// of an assembly sweep.
            __zero: std::time::Duration,
        }

        #sync_check

        impl arael::store::BlockStore for #store_ty {
            fn footprint(&self) -> arael::store::StoreFootprint {
                let mut __f = arael::store::StoreFootprint::default();
                #(__f.add(self.#store_names.footprint());)*
                #grad_bytes
                __f.coo_entries = self.__coo.len();
                __f.bytes += self.__coo.len() * std::mem::size_of::<(u32, u32, #cast_type)>();
                __f
            }
        }

        // The arrays by their place in the store, the order the binding
        // names them in.
        impl arael::store::TileSource for #store_ty {
            #transpose_dispatch
            #[inline]
            fn assign_block<F: arael::utils::Float>(&self, array: u8, index: u32, vals: &mut [F], base: usize, stride: usize) {
                match array {
                    #(#array_ids => self.#store_names.assign_block(index as usize, vals, base, stride),)*
                    _ => unreachable!("block array {} of a store with {}", array, #n_arrays),
                }
            }
            #[inline]
            fn add_block<F: arael::utils::Float>(&self, array: u8, index: u32, vals: &mut [F], base: usize, stride: usize) {
                match array {
                    #(#array_ids => self.#store_names.add_block(index as usize, vals, base, stride),)*
                    _ => unreachable!("block array {} of a store with {}", array, #n_arrays),
                }
            }
        }

        #[doc(hidden)]
        #[allow(dead_code)]
        impl #store_ty {
            /// Clear every tile, every gradient stash and the COO list.
            fn zero(&mut self) {
                #(self.#store_names.zero();)*
                #reset_grad
                self.__coo.zero();
            }
            /// Add the entities' stashes into the global gradient.
            fn scatter_grad(&self, grad: &mut [#prec_type]) {
                #(self.#store_self_names.scatter_grad(grad);)*
            }
            // The three walks below share the position stream's cursor,
            // so they must agree on this order -- the arrays as declared,
            // then the COO list.
            fn collect_hessian_cells(&self, out: &mut std::vec::Vec<(u32, u32)>) {
                #(self.#store_names.collect_hessian_cells(out);)*
                self.__coo.collect_hessian_cells(out);
            }
            fn bind_hessian_positions(&self, binder: &mut arael::store::HessianBinder, out: &mut arael::store::PositionStream, __store: usize) {
                #(self.#store_names.bind_hessian_positions(binder, out, __store, #array_ids);)*
                self.__coo.bind_hessian_positions(binder, out);
            }
            fn accumulate_hessian<F: arael::utils::Float>(&self, hessian: &mut [F]) {
                #(self.#store_names.accumulate_hessian(hessian);)*
                self.__coo.accumulate_hessian(hessian);
            }
            fn accumulate_hessian_band<F: arael::utils::Float>(&self, band: &mut [F], kd: usize)
                -> Result<(), arael::simple_lm::SetupError>
            {
                #(self.#store_names.accumulate_hessian_band(band, kd)?;)*
                self.__coo.accumulate_hessian_band(band, kd)?;
                Ok(())
            }
            fn accumulate_hessian_sparse<F: arael::utils::Float>(&self, coo: &mut arael::simple_lm::CooMatrix<F>) {
                #(self.#store_names.accumulate_hessian_sparse(coo);)*
                self.__coo.accumulate_hessian_sparse(coo);
            }
            fn accumulate_hessian_sparse_direct<F: arael::utils::Float>(&self, csc: &mut arael::simple_lm::CscMatrix<F>) {
                #(self.#store_names.accumulate_hessian_sparse_direct(csc);)*
                self.__coo.accumulate_hessian_sparse_direct(csc);
            }
            // The per-entry part of the scatter: the arrays only against a
            // pattern without tiles (arael::store::scatter_tiles writes
            // them otherwise), the COO list always.
            fn accumulate_hessian_sparse_indexed<F: arael::utils::Float>(&self, vals: &mut [F], stream: &arael::store::PositionStream, cursor: &mut usize) {
                let positions = stream.positions();
                if !stream.tiled() {
                    #(self.#store_names.accumulate_hessian_sparse_indexed(vals, positions, cursor);)*
                }
                self.__coo.accumulate_hessian_sparse_indexed(vals, positions, cursor);
            }
        }

        impl arael::simple_lm::RootProblem<#prec_type> for #root_name {
            fn serialize(&mut self, data: &mut std::vec::Vec<#prec_type>) {
                arael::model::Model::serialize_params(self, data);
                #number_constraints_call
                self.__assign_block_slots();
            }
            fn deserialize(&mut self, data: &[#prec_type]) {
                arael::model::Model::deserialize_params(self, data);
                <#root_name as arael::model::ExtendedModel<#prec_type>>::extended_deserialize(self);
            }
            #ref_issue_walker
        }

        impl #root_name {
            #number_constraints_fn

            /// Number every block by its position in its container's
            /// array of the solve's block store. One walk per containment
            /// path, each instance visited once.
            #[allow(unused_variables, unused_mut)]
            fn __assign_block_slots(&mut self) {
                #(#slot_walks)*
            }

            /// [`__fill_blocks_at`](Self::__fill_blocks_at), then the
            /// store's cross arrays opened at `__base`
            /// ([`__open_cross_at`](Self::__open_cross_at)).
            #[doc(hidden)]
            #[allow(unused_variables, dead_code)]
            pub fn __build_blocks_at(&self, __store: &mut #store_ty,
                                     __ranges: &[(u32, u32)], __base: &mut [u32]) {
                self.__fill_blocks_at(__store, __ranges);
                Self::__open_cross_at(__store, __base);
            }

            /// Open the store's cross arrays at the global slot each has
            /// reached in `__base`, and advance it past them: the runs
            /// are contiguous in walk order, so this is the marker's slot
            /// for the first block a store holds. Open the stores in
            /// order and it is right by construction.
            #[doc(hidden)]
            #[allow(unused_variables, dead_code)]
            pub fn __open_cross_at(__store: &mut #store_ty, __base: &mut [u32]) {
                #(
                    __store.#store_cross_names.set_base(__base[#cross_idx]);
                    __base[#cross_idx] += __store.#store_cross_names.len() as u32;
                )*
            }

            /// The cross blocks the kept constraints write
            /// ([`Keep`](arael::store::Keep)): every guarded constraint's
            /// instances walked once, a kept one marking the blocks it
            /// writes. Read-only in the model. Empty, and no walk, for a
            /// root without a cross array whose writers are all guarded.
            #[doc(hidden)]
            #[allow(unused_variables, unused_mut, dead_code, clippy::all)]
            pub fn __keep_bits(&self) -> arael::store::Keep {
                use arael::utils::{Float as _, SelectIndex as _};
                use arael::store::Leaves as _;
                let mut __keep = arael::store::Keep::new(&[#(#keep_slot_terms),*]);
                #(#keep_walks)*
                __keep
            }

            /// [`__fill_kept`](Self::__fill_kept) with the model's keep
            /// bits, taken here.
            #[doc(hidden)]
            #[allow(unused_variables, dead_code)]
            pub fn __fill_blocks_at(&self, __store: &mut #store_ty, __ranges: &[(u32, u32)]) {
                let __keep = self.__keep_bits();
                self.__fill_kept(__store, __ranges, &__keep);
            }

            /// Fill one store from the units `__ranges` gives it: every
            /// block's parameter indices, pushed in the container order
            /// `__assign_block_slots` numbers by, so a block's slot is where
            /// its entry landed. A cross block `__keep` has bits for and
            /// does not mark keeps its entry with the indices unset.
            /// Read-only in the model -- a reference can
            /// point into the very collection being walked -- and in the
            /// other stores, so the stores fill on threads.
            #[doc(hidden)]
            #[allow(unused_variables, dead_code)]
            pub fn __fill_kept(&self, __store: &mut #store_ty, __ranges: &[(u32, u32)], __keep: &arael::store::Keep) {
                use arael::store::Leaves as _;
                // A range table means the solve divided its walks, so the
                // stores are addressed as slices rather than as the whole.
                let __split = !__ranges.is_empty();
                let _ = __split;
                // The single-instance accessors read through this, as the
                // sweeps do.
                let __self_ref = &*self;
                let _ = __self_ref;
                #(__store.#store_names.clear();)*
                // The cross arrays sized to their blocks first: grown on
                // several threads at once, large reallocations can stall
                // for seconds (macOS copies them through the kernel).
                let __counts = self.__cross_counts_at(__ranges);
                #(__store.#store_cross_names.reserve(__counts[#cross_idx]);)*
                // A split store's maps, sized once to what the numbering
                // can reach, so a claim never grows them.
                if __split {
                    #(__store.#store_self_names.map_resize(#store_self_slot_counts);)*
                }
                #(#self_claim_walks)*
                #(#build_walks)*
                #(__store.#store_names.finish();)*
            }

            /// The blocks each cross array of a store takes from the units
            /// `__ranges` gives it, in the arrays' order: one per unit the
            /// fill walks.
            #[doc(hidden)]
            #[allow(unused_variables, dead_code)]
            pub fn __cross_counts_at(&self, __ranges: &[(u32, u32)]) -> [usize; #n_cross] {
                use arael::store::Leaves as _;
                [#(#store_cross_range_terms),*]
            }

            /// The whole model into one store.
            pub fn __build_blocks(&self, __store: &mut #store_ty) {
                let mut __base = [0u32; #n_cross];
                self.__build_blocks_at(__store, &[], &mut __base);
            }

            #cut_methods

            /// Make sure `ctx` holds this root's blocks. A solve builds
            /// them in `begin_with_context` and this returns at once; a
            /// direct call on a context of one's own builds them here,
            /// so the structure is built once per context and not once
            /// per walk.
            ///
            /// A context is tied to the structure it was built for. It
            /// is filled once and then reused, so a model whose blocks
            /// have changed -- a fixed parameter, a collection resized,
            /// a guard switched -- needs a fresh one, which is what every solve gets in
            /// `begin_with_context`. A model of another shape, by its
            /// block-array counts, panics here; the same counts with
            /// other refs are not told apart.
            #[doc(hidden)]
            pub fn __blocks_in(&self, ctx: &mut arael::threads::Context) {
                let __shape = self.__shape();
                if ctx.blocks_list::<#store_ty>().is_some() {
                    // Stale stores hold another model's parameter indices
                    // and the sweep would write through them. A model of
                    // the same counts but other refs is not told apart,
                    // so this is a tripwire, not a repair.
                    assert!(ctx.shape() == &__shape[..],
                        "{}: a Context holds the structure it was built for, and this \
                         model's block counts differ from it -- use a fresh Context for \
                         another model (a solve builds its own)",
                        stringify!(#root_name));
                    return;
                }
                ctx.cut_mut().clear();
                let __keep = self.__keep_bits();
                let (__stores, __cut) = ctx.stores_mut::<#store_ty>(1);
                let mut __base = [0u32; #n_cross];
                for (__s, __store) in __stores.iter_mut().enumerate() {
                    self.__fill_kept(__store, __cut.store(__s), &__keep);
                    Self::__open_cross_at(__store, &mut __base);
                }
                #whole_pre
                ctx.set_shape(&__shape);
                ctx.set_keep(__keep.hash());
                #set_whole
            }

            /// The model's count per block array, self arrays then cross
            /// arrays: what a build is recorded under, so a context can
            /// tell a model of another shape from the one it holds.
            #[doc(hidden)]
            pub fn __shape(&self) -> [u64; #n_shape] {
                [#(#store_shape_terms),*]
            }

            /// Returns the cost (sum of squared residuals, excluding
            /// extended-model residuals) as a byproduct of the sweep.
            fn __compute_blocks(&mut self, params: &[#prec_type], grad: &mut [#prec_type], __stores: &mut [#store_ty], __cut: &arael::store::Cut, __tm: &mut arael::threads::ParTiming) -> #prec_type {
                // Generated expressions may call Float trait methods
                // (e.g. heaviside from safe-function derivatives).
                use arael::utils::{Float as _, SelectIndex as _};
                let __clock = arael::store::Clock::new(__tm.on);
                let __t = __clock.start();
                arael::model::Model::update_params(self, params);
                #extended_update_call
                __tm.assembly_update += __clock.stop(__t);
                // Each store zeroes itself and sweeps the ranges the cut
                // gave it. An unbuilt cut hands every walk the whole of its
                // container, which is one store covering the model.
                // Dispatch only when there is more than one to run.
                let __par = __stores.len() > 1;
                let __t = __clock.start();
                #region
                let __region = __clock.stop(__t);
                __tm.assembly.record(__region, __par, __stores.iter().map(|__s| __s.__time));
                __tm.assembly_zero += __stores.iter().map(|__s| __s.__zero).max().unwrap_or_default();
                #cost_decl
                #cost_gather
                // The sweeps stash each entity's gradient beside its
                // triangle; this is where it reaches the caller's vector.
                let __t = __clock.start();
                #gather_grad
                __tm.gather_grad += __clock.stop(__t);
                #extended_compute_call
                #cost_ret
            }

            /// The cost over the stores: each sweeps its own ranges into
            /// its own accumulator and the join merges them in store
            /// order, the shape the assembly has. A cost sweep only reads
            /// the model, so the split is for the parallelism alone.
            fn __cost_in(&mut self, params: &[#prec_type], __stores: &mut [#store_ty], __cut: &arael::store::Cut, __tm: &mut arael::threads::ParTiming) -> #prec_type {
                use arael::utils::{Float as _, SelectIndex as _};
                let __clock = arael::store::Clock::new(__tm.on);
                let __t = __clock.start();
                #update_values
                #extended_update_call
                __tm.cost_update += __clock.stop(__t);
                let __par = __stores.len() > 1;
                let __t = __clock.start();
                #cost_region
                let __region = __clock.stop(__t);
                __tm.cost.record(__region, __par, __stores.iter().map(|__s| __s.__time));
                #cost_decl
                #cost_gather
                #extended_cost_call_acc
                #cost_ret
            }

            // One assembly against a given store: the caller decides
            // whether that is the solve context's or one of its own.
            // The store's arrays come first in every walk that shares the
            // position stream, then its COO list.
            fn __gh_dense_in(&mut self, params: &[#prec_type], grad: &mut [#prec_type], hessian: &mut [#prec_type], __stores: &mut [#store_ty], __cut: &arael::store::Cut, __tm: &mut arael::threads::ParTiming) -> #prec_type {
                #clear_grad
                let mut __cost = self.__compute_blocks(params, grad, __stores, __cut, __tm);
                #extended_cost_call
                hessian.iter_mut().for_each(|h| *h = 0.0);
                { let __c = arael::store::Clock::new(__tm.on); let __t = __c.start();
                  for __store in __stores.iter() { __store.accumulate_hessian(hessian); }
                  __tm.scatter += __c.stop(__t); }
                __cost
            }

            fn __gh_band_in(&mut self, params: &[#prec_type], grad: &mut [#prec_type], band: &mut [#prec_type], kd: usize, __stores: &mut [#store_ty], __cut: &arael::store::Cut, __tm: &mut arael::threads::ParTiming) -> Result<#prec_type, arael::simple_lm::SetupError> {
                #clear_grad
                let mut __cost = self.__compute_blocks(params, grad, __stores, __cut, __tm);
                #extended_cost_call
                band.iter_mut().for_each(|b| *b = 0.0);
                { let __c = arael::store::Clock::new(__tm.on); let __t = __c.start();
                  for __store in __stores.iter() { __store.accumulate_hessian_band(band, kd)?; }
                  __tm.scatter += __c.stop(__t); }
                Ok(__cost)
            }

            fn __gh_sparse_in(&mut self, params: &[#prec_type], grad: &mut [#prec_type], coo: &mut arael::simple_lm::CooMatrix<#prec_type>, __stores: &mut [#store_ty], __cut: &arael::store::Cut, __tm: &mut arael::threads::ParTiming) -> #prec_type {
                #clear_grad
                let mut __cost = self.__compute_blocks(params, grad, __stores, __cut, __tm);
                #extended_cost_call
                coo.clear();
                { let __c = arael::store::Clock::new(__tm.on); let __t = __c.start();
                  for __store in __stores.iter() { __store.accumulate_hessian_sparse(coo); }
                  __tm.scatter += __c.stop(__t); }
                __cost
            }

            fn __gh_direct_in(&mut self, params: &[#prec_type], grad: &mut [#prec_type], csc: &mut arael::simple_lm::CscMatrix<#prec_type>, __stores: &mut [#store_ty], __cut: &arael::store::Cut, __tm: &mut arael::threads::ParTiming) -> #prec_type {
                #clear_grad
                let mut __cost = self.__compute_blocks(params, grad, __stores, __cut, __tm);
                #extended_cost_call
                csc.vals.iter_mut().for_each(|v| *v = 0.0 as #prec_type);
                { let __c = arael::store::Clock::new(__tm.on); let __t = __c.start();
                  for __store in __stores.iter() { __store.accumulate_hessian_sparse_direct(csc); }
                  __tm.scatter += __c.stop(__t); }
                __cost
            }

            fn __gh_indexed_in(&mut self, params: &[#prec_type], grad: &mut [#prec_type], vals: &mut [#prec_type], positions: &arael::store::PositionStream, __stores: &mut [#store_ty], __cut: &arael::store::Cut, __tm: &mut arael::threads::ParTiming) -> #prec_type {
                #clear_grad
                let mut __cost = self.__compute_blocks(params, grad, __stores, __cut, __tm);
                #extended_cost_call
                let __c = arael::store::Clock::new(__tm.on);
                // The tiles write every cell they cover, so a buffer they
                // cover whole is never zeroed.
                let __t = __c.start();
                if !positions.covers(vals.len()) {
                    vals.iter_mut().for_each(|v| *v = 0.0 as #prec_type);
                }
                __tm.assembly_zero_vals += __c.stop(__t);
                let __t = __c.start();
                let cursor = Self::__scatter_indexed(vals, positions, __stores);
                __tm.scatter += __c.stop(__t);
                // The per-entry positions are replayed by cursor and assume
                // an identical entry sequence every iteration. A shorter
                // sequence (a `coo` constraint or an extended hook emitting
                // fewer entries than when the pattern was built) would
                // scatter every subsequent block into wrong slots -- a
                // silently wrong Hessian.
                assert!(cursor == positions.positions().len(),
                    "sparsity pattern changed between iterations: {} Hessian entries \
                     accumulated but the cached pattern has {} (the entries a `coo` \
                     constraint or an extended hook pushes must stay constant within \
                     one solve, and a cached pattern serves one store count)",
                    cursor, positions.positions().len());
                __cost
            }

            /// The scatter of the stores' blocks into an assembled value
            /// buffer through a bound stream: the tiles, then what
            /// scatters through per-entry positions. Returns how many of
            /// those were used.
            fn __scatter_indexed(vals: &mut [#prec_type], positions: &arael::store::PositionStream, __stores: &[#store_ty]) -> usize {
                arael::store::scatter_tiles(__stores, positions, vals);
                let mut cursor = 0usize;
                for __store in __stores.iter() { __store.accumulate_hessian_sparse_indexed(vals, positions, &mut cursor); }
                cursor
            }

            #(#gh_sweep_methods)*
            #(#cost_sweep_methods)*
        }
    };

    // Generate JacobianModel impl if requested
    if jacobian {
        let ext_update = if custom { extended_update_call.clone() } else { quote! {} };
        // Extended cost joins the table under its own label.
        let ext_ct = if custom {
            quote! {
                {
                    let mut __cost = 0.0 as #prec_type;
                    #extended_cost_call
                    *__table.entry("extended").or_insert(0.0 as #prec_type) += __cost;
                }
            }
        } else {
            quote! {}
        };
        tokens.extend(quote! {
            impl arael::model::JacobianModel<#prec_type> for #root_name {
                fn calc_cost_table(&mut self, params: &[#prec_type])
                    -> std::collections::HashMap<&'static str, #prec_type>
                {
                    // The robustified per-label cost: each constraint's
                    // cost pass (rho(s) under a loss) shadowed into its
                    // label's slot, so the table sums to calc_cost.
                    use arael::utils::{Float as _, SelectIndex as _};
                    #update_values
                    #ext_update
                    #[allow(unused_variables)]
                    let __self_ref = &*self;
                    let mut __table: std::collections::HashMap<&'static str, #prec_type> =
                        std::collections::HashMap::new();
                    #(#ct_loops)*
                    #ext_ct
                    __table
                }

                fn calc_jacobian(&mut self, params: &[#prec_type]) -> arael::model::Jacobian<#prec_type> {
                    // Generated expressions may call Float trait methods
                    // (e.g. heaviside from safe-function derivatives).
                    use arael::utils::{Float as _, SelectIndex as _};
                    arael::model::Model::update_params(self, params);
                    #ext_update
                    // Read-only traversal: a plain shared reborrow suffices.
                    let __self_ref = &*self;
                    let mut __jac_rows: std::vec::Vec<arael::model::JacobianRow<#prec_type>> = std::vec::Vec::new();
                    let mut __jac_cid: u32 = 0;
                    #(#jacobian_loops)*
                    #extended_jacobian_call
                    let mut __jac = arael::model::Jacobian { num_params: params.len(), rows: __jac_rows };
                    // Shared-parameter slots (aliased CrossBlock refs) emit one
                    // entry per slot; merge so rows carry unique indices.
                    __jac.merge_duplicate_entries();
                    __jac
                }
            }
        });
    }

    // Summary doc-comment listing every constraint's source location. Shows
    // up above the generated `impl LmProblem` block in `cargo expand`, and
    // appears in rustdoc output for the root type too.
    let summary_docs: Vec<TokenStream2> = {
        let mut lines: Vec<TokenStream2> = Vec::new();
        lines.push({
            let s = syn::LitStr::new(
                "Auto-generated by `#[arael::model]` / `#[arael(root)]`. Constraint sources:",
                proc_macro2::Span::call_site());
            quote! { #[doc = #s] }
        });
        for sc in &stashed {
            if !reachable.contains(&sc.struct_name) { continue; }
            let line = format!(
                "- `{}[{}]` @ {}:{}",
                sc.struct_name, sc.label_hint, sc.attr_file, sc.attr_line
            );
            let lit = syn::LitStr::new(&line, proc_macro2::Span::call_site());
            lines.push(quote! { #[doc = #lit] });
        }
        lines
    };

    // The device head: emitted when every constraint has a device form.
    if custom && device_unsupported.is_none() {
        device_unsupported = Some("an extended root's hook has no device form".to_string());
    }
    if uses_coo && device_unsupported.is_none() {
        device_unsupported = Some("a `coo` constraint has no device form".to_string());
    }
    if device_constraints.is_empty() && device_unsupported.is_none() {
        device_unsupported = Some("the root has no constraints".to_string());
    }
    // A complete device description lists every reference the constraints
    // read, even in a CPU build. Some of them hold absolute values.
    // Be conservative for custom hooks and incomplete descriptions.
    let recentres = device_unsupported.is_some() || device_constraints.iter()
        .flat_map(|c| &c.refs)
        .any(|r| r.kind.recentres());
    let (device_items, device_why, device_accessor) = match &device_unsupported {
        Some(why) => {
            crate::device::dump_kernels(&root_name.to_string(), Err(why)).map_err(|e| syn::Error::new(root_name.span(), e))?;
            (quote! {}, quote! { Some(#why) }, quote! {})
        }
        None => {
            let groups = device_groups;
            let root_str = root_name.to_string();
            // every entity of a type in slot order: the order the block
            // markers are numbered in, over every path to the type; the
            // root is the one entity of its type
            let entity_walks = |ty: &str| -> Vec<crate::device::DevWalk> {
                let paths = if ty == root_str { vec![Vec::new()] } else { containment_paths(root_fields, &root_str, ty) };
                paths.into_iter().filter(|path| ty == root_str || !path.is_empty()).map(|path| device_walk(&path, {
                    let path = path.clone();
                    Box::new(move |body| {
                        let Some(last) = path.len().checked_sub(1) else {
                            return quote! { { let __ent = &*self; #body } };
                        };
                        let item = syn::Ident::new(&format!("__seg{}", last), proc_macro2::Span::call_site());
                        wrap_in_prefix_ranged(&path, false, quote! { { let __ent = &*#item; #body } }, None, false, Some(&quote! { __r }))
                    })
                })).collect()
            };
            let idx_fill = |ty: &str, acc: &TokenStream2, out: &syn::Ident| store_idx_stmts(ty, acc, out).1;
            let (items, cpp) = crate::device::device_root(root_name, precision, (cost_f64 || wide_sums, par), &device_constraints, &groups, &entity_walks, &idx_fill);
            crate::device::dump_kernels(&root_str, Ok(&cpp)).map_err(|e| syn::Error::new(root_name.span(), e))?;
            (items, quote! { None }, quote! {
                ::arael::__gpu_items! {
                    fn device_root(&self) -> Option<&dyn ::arael::__gpu::DeviceRoot<#prec_type>> { Some(self) }
                    fn device_root_mut(&mut self) -> Option<&mut dyn ::arael::__gpu::DeviceRoot<#prec_type>> { Some(self) }
                }
            })
        }
    };
    tokens.extend(quote! {

        #(#summary_docs)*
        impl arael::simple_lm::LmProblem<#prec_type> for #root_name {
            fn calc_cost(&mut self, params: &[#prec_type]) -> #prec_type {
                ::arael::__device_check!(self, params);
                // One store, empty (a cost writes no block), the whole
                // model in it.
                let mut __stores = [#store_ty::default()];
                let __cut = arael::store::Cut::new();
                let mut __tm = arael::threads::ParTiming::default();
                self.__cost_in(params, &mut __stores, &__cut, &mut __tm)
            }
            fn calc_grad_hessian_dense(&mut self, params: &[#prec_type], grad: &mut [#prec_type], hessian: &mut [#prec_type]) -> #prec_type {
                ::arael::__device_check!(self, params);
                let mut __stores = [#store_ty::default()];
                let __cut = arael::store::Cut::new();
                let mut __tm = arael::threads::ParTiming::default();
                let __tm = &mut __tm;
                self.__build_blocks(&mut __stores[0]);
                self.__gh_dense_in(params, grad, hessian, &mut __stores, &__cut, __tm)
            }
            fn calc_grad_hessian_sparse(&mut self, params: &[#prec_type], grad: &mut [#prec_type], coo: &mut arael::simple_lm::CooMatrix<#prec_type>) -> #prec_type {
                ::arael::__device_check!(self, params);
                let mut __stores = [#store_ty::default()];
                let __cut = arael::store::Cut::new();
                let mut __tm = arael::threads::ParTiming::default();
                let __tm = &mut __tm;
                self.__build_blocks(&mut __stores[0]);
                self.__gh_sparse_in(params, grad, coo, &mut __stores, &__cut, __tm)
            }
            fn advance(&mut self, params: &mut [#prec_type]) {
                #advance_call
            }
        }

        // The solver-facing half: the routes a backend picks, the
        // context forms, the structure walks and the elimination
        // hints. Inner API, generated in full here.
        impl arael::simple_lm::LmProblemInternals<#prec_type> for #root_name {
            fn recentres_on_accept(&self) -> bool { #recentres }
            fn hessian_pattern_requires_compute(&self) -> bool { #requires_compute }
            #extended_probe_fn
            #marginalize_hint_fn
            #marginalize_candidates_fn
            #grouping_fn
            fn begin_with_context(&mut self, ctx: &mut arael::threads::Context) {
                #begin_cut
                // The guards read once, before the stores fill on threads.
                let __keep = self.__keep_bits();
                let (__stores, __cut) = ctx.stores_mut::<#store_ty>(__n);
                #fill_stores
                let mut __base = [0u32; #n_cross];
                // In store order: a run opens where the previous one ended.
                for __store in __stores.iter_mut() {
                    Self::__open_cross_at(__store, &mut __base);
                }
                #whole_pre
                ctx.set_shape(&self.__shape());
                ctx.set_keep(__keep.hash());
                #set_whole
            }
            fn calc_cost_with_context(&mut self, params: &[#prec_type], ctx: &mut arael::threads::Context) -> #prec_type {
                // An empty store would look like a built structure to the next assembly.
                if !ctx.has_blocks() {
                    return arael::simple_lm::LmProblem::calc_cost(self, params);
                }
                let (__stores, __cut, __tm) = ctx.sweep_parts_mut::<#store_ty>();
                self.__cost_in(params, __stores, __cut, __tm)
            }
            fn calc_grad_hessian_dense_with_context(&mut self, params: &[#prec_type], grad: &mut [#prec_type], hessian: &mut [#prec_type], ctx: &mut arael::threads::Context) -> #prec_type {
                self.__blocks_in(ctx);
                let (__stores, __cut, __tm) = ctx.sweep_parts_mut::<#store_ty>();
                self.__gh_dense_in(params, grad, hessian, __stores, __cut, __tm)
            }
            fn calc_grad_hessian_sparse_with_context(&mut self, params: &[#prec_type], grad: &mut [#prec_type], coo: &mut arael::simple_lm::CooMatrix<#prec_type>, ctx: &mut arael::threads::Context) -> #prec_type {
                self.__blocks_in(ctx);
                let (__stores, __cut, __tm) = ctx.sweep_parts_mut::<#store_ty>();
                self.__gh_sparse_in(params, grad, coo, __stores, __cut, __tm)
            }
            fn calc_grad_hessian_band(&mut self, params: &[#prec_type], grad: &mut [#prec_type], band: &mut [#prec_type], kd: usize, ctx: &mut arael::threads::Context) -> Result<#prec_type, arael::simple_lm::SetupError> {
                self.__blocks_in(ctx);
                let (__stores, __cut, __tm) = ctx.sweep_parts_mut::<#store_ty>();
                self.__gh_band_in(params, grad, band, kd, __stores, __cut, __tm)
            }
            fn calc_grad_hessian_sparse_direct(&mut self, params: &[#prec_type], grad: &mut [#prec_type], csc: &mut arael::simple_lm::CscMatrix<#prec_type>, ctx: &mut arael::threads::Context) -> #prec_type {
                self.__blocks_in(ctx);
                let (__stores, __cut, __tm) = ctx.sweep_parts_mut::<#store_ty>();
                self.__gh_direct_in(params, grad, csc, __stores, __cut, __tm)
            }
            fn calc_grad_hessian_sparse_indexed(&mut self, params: &[#prec_type], grad: &mut [#prec_type], vals: &mut [#prec_type], positions: &arael::store::PositionStream, ctx: &mut arael::threads::Context) -> #prec_type {
                self.__blocks_in(ctx);
                let (__stores, __cut, __tm) = ctx.sweep_parts_mut::<#store_ty>();
                self.__gh_indexed_in(params, grad, vals, positions, __stores, __cut, __tm)
            }
            fn collect_hessian_cells(&self, out: &mut std::vec::Vec<(u32, u32)>, ctx: &mut arael::threads::Context) {
                self.__blocks_in(ctx);
                if let Some(__stores) = ctx.blocks_list::<#store_ty>() {
                    for __store in __stores.iter() { __store.collect_hessian_cells(out); }
                }
            }
            fn bind_hessian_positions(&mut self, binder: &mut arael::store::HessianBinder, out: &mut arael::store::PositionStream, ctx: &mut arael::threads::Context) {
                self.__blocks_in(ctx);
                let __threads = ctx.threads();
                // Reads the solve's stores; must not narrow the list.
                let (__stores, _, __tm) = ctx.sweep_parts_mut::<#store_ty>();
                let __c = arael::store::Clock::new(__tm.on);
                let __t = __c.start();
                for (__s, __store) in __stores.iter().enumerate() { __store.bind_hessian_positions(binder, out, __s); }
                out.finish_on(__stores.len(), __threads);
                __tm.bind += __c.stop(__t);
            }
            // The stores bound each on a thread of its own, into the
            // stream binding them one after the other gives.
            fn bind_hessian_tiles<'__b>(&mut self, binders: &(dyn Fn() -> arael::store::TileBind<'__b> + Sync + '__b), out: &mut arael::store::PositionStream, ctx: &mut arael::threads::Context) {
                self.__blocks_in(ctx);
                let __threads = ctx.threads();
                // Reads the solve's stores; must not narrow the list.
                let (__stores, _, __tm) = ctx.sweep_parts_mut::<#store_ty>();
                let __c = arael::store::Clock::new(__tm.on);
                let __t = __c.start();
                arael::store::bind_stores(&*__stores, binders, out, __threads, |__store, __binder, __out, __s| __store.bind_hessian_positions(__binder, __out, __s));
                out.finish_on(__stores.len(), __threads);
                __tm.bind += __c.stop(__t);
            }
            fn scatter_hessian_indexed(&self, vals: &mut [#prec_type], positions: &arael::store::PositionStream, ctx: &mut arael::threads::Context) {
                if !positions.covers(vals.len()) {
                    vals.iter_mut().for_each(|v| *v = 0.0 as #prec_type);
                }
                let mut cursor = 0usize;
                if let Some(__stores) = ctx.blocks_list::<#store_ty>() {
                    cursor = Self::__scatter_indexed(vals, positions, __stores);
                }
                assert!(cursor == positions.positions().len(),
                    "scatter_hessian_indexed: {} entries against a stream of {}",
                    cursor, positions.positions().len());
            }
            fn param_block_spans(&self) -> std::vec::Vec<(u32, u32)> {
                let mut __out = std::vec::Vec::new();
                arael::model::Model::collect_param_blocks(self, &mut __out);
                __out
            }
            fn collect_param_block_spans(&self, out: &mut std::vec::Vec<(u32, u32)>, _ctx: &mut arael::threads::Context) {
                arael::model::Model::collect_param_blocks(self, out)
            }
            fn device_unsupported(&self) -> Option<&'static str> {
                #device_why
            }
            #device_accessor
        }
    });
    tokens.extend(device_items);

    // Generate default ExtendedModel impl unless `extended` flag is set
    if !custom {
        tokens.extend(quote! {
            impl arael::model::ExtendedModel<#prec_type> for #root_name {}
        });
    }

    Ok(tokens)
}

/// The synthetic symbol the loss closure's argument binds to. The loss
/// codegen accumulates the block's squared residual norm into a local of this
/// name, and the loss/weight expressions read it back by rendering the symbol
/// verbatim.
pub const LOSS_ARG_SYM: &str = "__block_cost";

/// A constraint body interpreted: its residual expressions, its parameter
/// symbols, its robust loss rho(s) in terms of [`LOSS_ARG_SYM`], its
/// components' substitutions with its wide fields, and its atom caches (see
/// `ConstraintCtx::atom_caches`).
type BodyParts = (Vec<E>, Vec<String>, Option<E>, Substitutions, Vec<(String, E)>);

/// Interpret a constraint body into its [`BodyParts`].
fn interpret_constraint_body(
    struct_name: &syn::Ident,
    fields: &syn::punctuated::Punctuated<syn::Field, syn::token::Comma>,
    constraint: &ConstraintAttr,
    root_type_name: &str,
    // `parent.<crossblock>` primary, resolved by the caller. The symbol
    // environment matches a plain two-ref cross constraint; in the
    // parent-refs form the entities register under `parent.<ref>` keys.
    parent_cross: Option<&ParentCross>,
    // How `parent.` resolves in the body, decided by the caller from the
    // containing form's sweep shape.
    parent_binding: &ParentBinding,
    // The mixed parent-cross form and the depth of the constraint's
    // collection below the root (the ancestor binds as `__seg{depth-2}`).
    mixed: Option<&MixedParent>,
    prefix_len: usize,
    // The root's wide scalar, where the root's own is narrower.
    wide_scalar: Option<&str>,
) -> syn::Result<BodyParts> {
    // `root.<selfblock>` primary: the entity supplies only data, every param
    // is the root's. Deep validation lives in the traversal side (which sees
    // the real field types); here it only shapes the symbol environment.
    let is_root_self_primary = constraint.primary_block_field().starts_with("root.");
    // `parent.<field>` primary: the SelfBlock form binds the containing
    // entity's params; the CrossBlock form (parent_cross set) is a
    // plain cross constraint whose block lives on the parent.
    let is_parent_primary = constraint.primary_block_field().starts_with("parent.");
    let is_parent_self_primary = is_parent_primary && parent_cross.is_none();
    let is_remote = constraint.primary_block_field().contains('.')
        && !is_root_self_primary && !is_parent_primary;
    let (a_type, b_type) = if is_root_self_primary || is_parent_self_primary {
        (struct_name.to_string(), None)
    } else if let Some(pc) = parent_cross {
        (pc.a_type.clone(), Some(pc.b_type.clone()))
    } else if is_remote {
        // Remote block: e.g. "pose.hb_pose" — target type from Ref field
        let parts: Vec<&str> = constraint.primary_block_field().split('.').collect();
        let ref_field_name = parts[0];
        let ref_field = fields.iter().find(|f|
            f.ident.as_ref().map(|i| i.to_string()) == Some(ref_field_name.to_string())
        ).ok_or_else(|| syn::Error::new_spanned(struct_name,
            format!("remote block ref field '{}' not found", ref_field_name)))?;
        let (_, inner) = extract_wrapper_inner(&ref_field.ty, "Ref")
            .ok_or_else(|| syn::Error::new_spanned(struct_name,
                format!("field '{}' is not Ref<T>", ref_field_name)))?;
        // Find the parent struct (who contains this constraint struct)
        // through the same shared scan the traversal side uses. The
        // fallback to the target type covers per-struct expansion phases
        // where the parent is not registered yet.
        let parent_type = find_containing_parent(root_type_name, &struct_name.to_string())
            .unwrap_or_else(|| inner.to_string());
        (parent_type, Some(inner.to_string()))
    } else if constraint.primary_block_field() == "coo" {
        // The N-ary COO form: no block on the struct, participants are
        // its `Ref` fields.
        ("__triplet__".to_string(), None)
    } else {
        let block_field = fields.iter().find(|f| {
            f.ident.as_ref().map(|i| i.to_string()) == Some(constraint.primary_block_field().to_string())
        }).ok_or_else(|| {
            syn::Error::new_spanned(struct_name, format!("block field '{}' not found", constraint.primary_block_field()))
        })?;
        extract_block_type_args(&block_field.ty)?
    };
    let struct_layout = registry_lookup(&struct_name.to_string());
    let ref_paths = struct_layout.as_ref().map(|l| &l.ref_paths[..]).unwrap_or(&[]);
    let parent_name = constraint.parent_name.clone().unwrap_or_else(|| a_type.to_lowercase());
    // A bare `coo` secondary joins the root or the containing parent,
    // whichever the body reads params of -- the same question the
    // traversal side answers, asked the same way.
    let coo_join = coo_secondary_join(constraint, &struct_name.to_string(), root_type_name);

    // `constraint(coo, ..)`: the participants are the `Ref` fields whose
    // targets carry params. The constraint struct's own params have no
    // block in this form, and a struct with no such ref couples nothing,
    // so both are errors here rather than terms the sweep silently drops.
    if a_type == "__triplet__" && constraint.block_fields.len() == 1 {
        let own = struct_name.to_string();
        let participants = fields.iter().filter(|f| {
            extract_wrapper_inner(&f.ty, "Ref")
                .is_some_and(|(_, inner)| param_total(&inner.to_string()) > 0)
        }).count();
        if participants == 0 {
            return Err(syn::Error::new_spanned(struct_name, format!(
                "`constraint(coo, ..)` on `{}` couples the entities its `Ref` fields point \
                 at, and none of them has params. Its own params take `constraint(hb, ..)` \
                 with `hb: SelfBlock<{}>`, and `constraint([hb, coo], ..)` when they couple \
                 to the root's or the containing parent's", own, own)));
        }
        let self_vars = [own.to_lowercase(), "self".to_string()];
        if param_total(&own) > 0 && body_reads_params(&constraint.body_stmts, &self_vars, &own) {
            return Err(syn::Error::new_spanned(struct_name, format!(
                "`constraint(coo, ..)` on `{}` reads `{}`'s own params, which have no \
                 block in this form: `coo` couples only the entities the `Ref` fields point \
                 at. A struct whose own params join the residual declares `hb: \
                 SelfBlock<{}>` and writes `constraint(hb, ..)`, or `constraint([hb, coo], \
                 ..)` to couple them to the root or the containing parent",
                own, own, own)));
        }
    }

    // Multi-cross vs single-cross discriminator — needed before building
    // var_infos so we can skip the parent_name entry in multi-cross
    // (where the primary A is already covered by a Ref field and adding a
    // parent_name alias would pollute param_symbols with duplicate params
    // under a second var name).
    let is_multi_cross_early = constraint.block_fields.len() > 1 || mixed.is_some();

    // Build var_infos
    let mut var_infos: Vec<(String, String)> = Vec::new();
    // Parent-refs form: the entities enter var_infos under the parent's
    // ref field names (param-symbol naming and rendered locals), but
    // their BODY keys are `parent.<ref>` -- registered separately below,
    // so bare `<ref>` deliberately does not bind.
    let mut parent_ref_names: std::collections::HashSet<String> = parent_cross
        .and_then(|pc| pc.parent_refs.as_ref())
        .map(|(ra, rb)| [ra.clone(), rb.clone()].into_iter().collect())
        .unwrap_or_default();
    // Mixed form: the parent's refs and the ancestor's prefix binding
    // enter var_infos for the symbol span, but bind only under their
    // explicit keys (`parent.<ref>`, `parent.parent`, the aliases).
    if let Some(mx) = mixed {
        for (rn, _, _) in &mx.parent_refs { parent_ref_names.insert(rn.clone()); }
        if mx.ancestor.is_some() {
            parent_ref_names.insert(MixedParent::ancestor_accessor(prefix_len));
        }
    }
    if let Some(pc) = parent_cross
        && let Some((ra, rb)) = &pc.parent_refs {
        var_infos.push((ra.clone(), pc.a_type.clone()));
        var_infos.push((rb.clone(), pc.b_type.clone()));
    }
    if !constraint.vars.is_empty() {
        for var in &constraint.vars {
            if let Some(ref tn) = var.type_name { var_infos.push((var.name.clone(), tn.clone())); }
        }
    } else {
        for (field_name, _) in ref_paths {
            if let Some(field) = fields.iter().find(|f| f.ident.as_ref().map(|i| i.to_string()) == Some(field_name.clone()))
                && let Some((_, inner_ident)) = extract_wrapper_inner(&field.ty, "Ref") {
                    var_infos.push((field_name.clone(), inner_ident.to_string()));
                }
        }
        // Skip the parent_name alias only for pure multi-cross (not
        // remote-block, no root-triplet). In the pure case, parent_name
        // = a_type.lower() is always a duplicate of a ref field on the
        // struct. For remote-block + multi-cross, parent_name names the
        // parent *type* (e.g. `lm` -> PointLandmark) which is distinct
        // from the refs. For `[hb, coo]` joined to the root, there is
        // no Ref<Self> field and parent_name is the only path that
        // resolves `<self_lc>.*` in the body.
        let has_root_triplet_block = constraint.block_fields.iter()
            .any(|bf| bf.starts_with("root."))
            || matches!(coo_join, Some((true, _, _)));
        // `[hb, coo]` joined to the parent (a `parent.` primary is the
        // selfblock or crossblock form, never this).
        let has_parent_triplet_block = !is_parent_primary && mixed.is_none()
            && (constraint.block_fields.iter().any(|bf| bf.starts_with("parent."))
                || matches!(coo_join, Some((false, true, _))));
        let is_pure_multi_cross = is_multi_cross_early && !is_remote
            && !has_root_triplet_block && !has_parent_triplet_block;
        if is_parent_self_primary {
            // Self alias binds the constraint struct; the `parent =`
            // alias (default: the parent type, lowercased) binds the
            // CONTAINING entity, whose params this block holds.
            var_infos.push((struct_name.to_string().to_lowercase(), struct_name.to_string()));
            let parent_type = find_containing_parent(root_type_name, &struct_name.to_string())
                .unwrap_or_else(|| root_type_name.to_string());
            let pvar = constraint.parent_name.clone()
                .unwrap_or_else(|| parent_type.to_lowercase());
            var_infos.push((pvar, parent_type));
        } else if a_type != "__triplet__" && !is_pure_multi_cross
            && parent_cross.is_none() {
            // Skipped for the parent-cross forms too: there `parent =`
            // names the PARENT binding (registered below), and the A-type
            // alias would be a duplicate of the ref slots anyway.
            var_infos.push((parent_name.clone(), a_type.clone()));
        }
        if has_parent_triplet_block {
            // The containing parent joins as a coupled entity, bound by
            // its lowercased type name (like the root in the root forms;
            // `parent =` renames the SELF alias here, not this binding).
            // Pushed after the self alias so the param-symbol order is
            // [self..., parent...], matching the entity spans.
            let parent_type = find_containing_parent(root_type_name, &struct_name.to_string())
                .unwrap_or_else(|| root_type_name.to_string());
            var_infos.push((parent_type.to_lowercase(), parent_type));
        }
        // Mixed form: the parent's refs, then the ancestor, after the own
        // refs -- the entity-list order the emission uses for its spans.
        if let Some(mx) = mixed {
            for (rn, tn, _) in &mx.parent_refs {
                var_infos.push((rn.clone(), tn.clone()));
            }
            if let Some((anc, _)) = &mx.ancestor {
                var_infos.push((MixedParent::ancestor_accessor(prefix_len), anc.clone()));
            }
        }
        let root_var = root_type_name.to_lowercase();
        var_infos.push((root_var, root_type_name.to_string()));
    }

    // Setup context — recursively register all fields including nested structs
    let mut ctx = ConstraintCtx::new();
    ctx.wide_scalar = wide_scalar.map(str::to_string);
    ctx.root = Some((root_type_name.to_string(), root_type_name.to_lowercase()));
    for (var_name, type_name) in &var_infos {
        if parent_ref_names.contains(var_name) { continue; }
        // Two variables with the same name and different types is a real
        // collision (e.g. a Ref field named `path` vs the auto-registered
        // root variable for a root type `Path`): whichever registered
        // last would silently win.
        if let Some(prev) = ctx.entity_vars.get(var_name)
            && prev != type_name {
                return Err(syn::Error::new_spanned(struct_name,
                    format!("variable name `{}` is ambiguous in this constraint: it refers \
                             to both `{}` and `{}` (a Ref field colliding with an \
                             auto-registered variable) -- rename the field",
                        var_name, prev, type_name)));
            }
        ctx.entity_vars.insert(var_name.clone(), type_name.clone());
        register_bindings_recursive(&mut ctx, var_name, var_name, type_name)?;
    }

    // In the parent-cross forms, `parent = <name>` names the parent
    // binding: `<name>.x` and `parent.x` are the same read. (In the
    // other forms the attribute keeps its historical meanings.)
    let parent_alias: Option<&str> = if parent_cross.is_some() || mixed.is_some() {
        constraint.parent_name.as_deref().filter(|n| *n != "parent")
    } else { None };
    if let Some(al) = parent_alias {
        if var_infos.iter().any(|(vn, _)| vn == al) {
            return Err(syn::Error::new_spanned(struct_name,
                format!("`parent = {}` collides with an existing binding of the \
                         same name -- pick another alias", al)));
        }
        if fields.iter().any(|f| f.ident.as_ref().is_some_and(|i| i == al)) {
            return Err(syn::Error::new_spanned(struct_name,
                format!("`parent = {}` collides with a field of the constraint \
                         struct -- rename the alias or the field", al)));
        }
    }

    // Parent-refs form: entities bind under explicit `parent.<ref>` keys
    // (rendered through the resolved locals named after the parent's ref
    // fields). Bare `<ref>` stays unbound on purpose -- the source of
    // every read is visible. The parent's data fields come through the
    // general parent binding below.
    if let Some(pc) = parent_cross
        && let Some((ra, rb)) = &pc.parent_refs {
        if fields.iter().any(|f| f.ident.as_ref().is_some_and(|i| i == "parent")) {
            return Err(syn::Error::new_spanned(struct_name,
                "a field named `parent` collides with the parent binding of the \
                 parent-refs form -- rename the field"));
        }
        for (rn, tn) in [(ra, &pc.a_type), (rb, &pc.b_type)] {
            ctx.entity_vars.insert(format!("parent.{}", rn), tn.clone());
            register_bindings_recursive(&mut ctx, &format!("parent.{}", rn), rn, tn)?;
            if let Some(al) = parent_alias {
                ctx.entity_vars.insert(format!("{}.{}", al, rn), tn.clone());
                register_bindings_recursive(&mut ctx, &format!("{}.{}", al, rn), rn, tn)?;
            }
        }
    }

    // The general `parent.<field>` binding: an alias to the coupled
    // parent entity, a data-only binding, or a poisoned name with a
    // targeted error.
    register_parent_binding(&mut ctx, parent_binding, parent_alias)?;

    // Mixed form: the parent's refs bind under `parent.<ref>` (and the
    // parent alias), rendered through the resolved locals named after
    // the ref fields; the ancestor binds under `parent.parent` (and its
    // alias) through its prefix binding, params differentiated. The
    // "one level only" poison is lifted for it.
    if let Some(mx) = mixed {
        if fields.iter().any(|f| f.ident.as_ref().is_some_and(|i| i == "parent")) {
            return Err(syn::Error::new_spanned(struct_name,
                "a field named `parent` collides with the parent binding of the \
                 mixed parent-cross form -- rename the field"));
        }
        for (rn, tn, _) in &mx.parent_refs {
            ctx.entity_vars.insert(format!("parent.{}", rn), tn.clone());
            register_bindings_recursive(&mut ctx, &format!("parent.{}", rn), rn, tn)?;
            if let Some(al) = parent_alias {
                ctx.entity_vars.insert(format!("{}.{}", al, rn), tn.clone());
                register_bindings_recursive(&mut ctx, &format!("{}.{}", al, rn), rn, tn)?;
            }
        }
        if let Some((anc, alias)) = &mx.ancestor {
            let acc = MixedParent::ancestor_accessor(prefix_len);
            ctx.poisoned.retain(|(p, _)| p != "parent.parent");
            ctx.entity_vars.insert("parent.parent".to_string(), anc.clone());
            register_bindings_recursive(&mut ctx, "parent.parent", &acc, anc)?;
            ctx.poisoned.push(("parent.parent.parent".to_string(),
                "two `parent.` levels only".to_string()));
            if let Some(al) = alias {
                if ctx.entity_vars.contains_key(al) {
                    return Err(syn::Error::new_spanned(struct_name,
                        format!("`parent.parent = {}` collides with an existing binding of \
                                 the same name -- pick another alias", al)));
                }
                ctx.entity_vars.insert(al.clone(), anc.clone());
                register_bindings_recursive(&mut ctx, al, &acc, anc)?;
            }
        }
    }

    // `root` aliases the root variable in constraint bodies, matching the
    // `root.<field>` block spec: `root.a` and `<root_lc>.a` are the same
    // param. The alias renders through the lowercased-type access path, so
    // everything downstream (param symbols, emission bindings) is untouched.
    // A Ref field genuinely named `root` keeps its own meaning.
    if !ctx.entity_vars.contains_key("root")
        && var_infos.iter().any(|(_, tn)| tn == root_type_name)
    {
        let root_var = root_type_name.to_lowercase();
        ctx.entity_vars.insert("root".to_string(), root_type_name.to_string());
        register_bindings_recursive(&mut ctx, "root", &root_var, root_type_name)?;
    }

    // Register the constraint struct's own non-Ref fields
    // For CrossBlock: accessible via lowercase struct name, code uses __frine
    // For SelfBlock: the struct IS the variable (already registered above via var_infos)
    if b_type.is_some() || a_type == "__triplet__" {
        // Use a simple name derived from the struct name
        // Derive self-reference name from struct: PosePair -> "posepair"
        let self_var = struct_name.to_string().to_lowercase();
        ctx.entity_vars.entry(self_var.clone()).or_insert_with(|| struct_name.to_string());
        register_bindings_recursive(&mut ctx, &self_var, "__frine", &struct_name.to_string())?;
    }

    // Collect param symbols
    let mut param_symbols: Vec<String> = Vec::new();
    let is_triplet = a_type == "__triplet__";
    // Multi-cross: multiple block fields. Treat like triplet for
    // param-symbol collection (gather params from ALL ref fields, not
    // just the primary block's A/B). Routing in the emission path
    // ensures every cross pair is covered by a declared CrossBlock.
    // Multi-cross may coexist with a remote primary block (e.g. the
    // first block is `pose.hb_pose`, the rest are local CrossBlocks).
    let is_multi_cross = constraint.block_fields.len() > 1 || mixed.is_some();

    // Root-as-entity: if any declared local CrossBlock references the
    // root type, OR `coo` joins the root, include root's
    // Params in the symbol set too.
    let has_root_entity = is_multi_cross && (matches!(coo_join, Some((true, _, _)))
        || constraint.block_fields.iter().any(|bf| {
        if bf.starts_with("root.") { return true; }
        if bf.contains('.') { return false; }
        let Some(field) = fields.iter().find(|f|
            f.ident.as_ref().map(|i| i.to_string()) == Some(bf.clone())) else { return false; };
        let Ok((a, b_opt)) = extract_block_type_args(&field.ty) else { return false; };
        a == root_type_name || b_opt.as_deref() == Some(root_type_name)
    }));

    if is_triplet || is_multi_cross {
        // `coo` / multi-cross: collect params from ALL ref fields
        // (no A/B distinction). Root's Params are included when a
        // declared CrossBlock<X, Root> opts the root into the constraint
        // (has_root_entity) — the root is bound as `<root_lc>` in the
        // emission scope.
        let mut used_vars = std::collections::HashSet::new();
        for (var_name, type_name) in &var_infos {
            if type_name == root_type_name && !has_root_entity { continue; } // skip root unless opted in
            if !used_vars.insert(var_name.clone()) { continue; }
            // param_slots walks #[arael(component)] fields, so component
            // params appear in the symbol span like direct ones.
            for slot in param_slots(type_name) {
                let sym_base = if slot.universal_delta {
                    format!("{}.{}.delta", var_name, slot.path)
                } else {
                    format!("{}.{}.work()", var_name, slot.path)
                };
                add_param_symbols(&sym_base, &slot.sft, &mut param_symbols);
            }
        }
    } else {
        // SelfBlock/CrossBlock: collect params from A and optionally B
        let a_var_name = {
            var_infos.iter().find(|(_, tn)| *tn == a_type)
                .map(|(vn, _)| vn.clone()).unwrap_or(parent_name.clone())
        };

        // A remote block holds its target's (B's) params only: the
        // containing parent (A) has no block in this form, so its params
        // do not join the span the write covers.
        if !is_remote {
            for slot in param_slots(&a_type) {
                let sym_base = if slot.universal_delta {
                    format!("{}.{}.delta", a_var_name, slot.path)
                } else {
                    format!("{}.{}.work()", a_var_name, slot.path)
                };
                add_param_symbols(&sym_base, &slot.sft, &mut param_symbols);
            }
        }
        if let Some(ref b_type_name) = b_type {
            let b_var = var_infos.iter().find(|(vn, tn)| {
                tn == b_type_name && *vn != a_var_name
            }).or_else(|| var_infos.iter().find(|(_, tn)| tn == b_type_name))
                .map(|(vn, _)| vn.clone()).unwrap_or_else(|| b_type_name.to_lowercase());
            for slot in param_slots(b_type_name) {
                let sym_base = if slot.universal_delta {
                    format!("{}.{}.delta", b_var, slot.path)
                } else {
                    format!("{}.{}.work()", b_var, slot.path)
                };
                add_param_symbols(&sym_base, &slot.sft, &mut param_symbols);
            }
        }

        // `root.<selfblock>` primary: the residuals read the root's params,
        // bound as the lowercased root type (the same name the root-triplet
        // form uses). The entity contributes no params of its own.
        if is_root_self_primary {
            let root_var = root_type_name.to_lowercase();
            for slot in param_slots(root_type_name) {
                let sym_base = if slot.universal_delta {
                    format!("{}.{}.delta", root_var, slot.path)
                } else {
                    format!("{}.{}.work()", root_var, slot.path)
                };
                add_param_symbols(&sym_base, &slot.sft, &mut param_symbols);
            }
        }

        // `parent.<selfblock>` primary: every param is the containing
        // entity's, read through the parent binding.
        if is_parent_self_primary {
            let parent_type = find_containing_parent(root_type_name, &struct_name.to_string())
                .unwrap_or_else(|| root_type_name.to_string());
            let pvar = constraint.parent_name.clone()
                .unwrap_or_else(|| parent_type.to_lowercase());
            for slot in param_slots(&parent_type) {
                let sym_base = if slot.universal_delta {
                    format!("{}.{}.delta", pvar, slot.path)
                } else {
                    format!("{}.{}.work()", pvar, slot.path)
                };
                add_param_symbols(&sym_base, &slot.sft, &mut param_symbols);
            }
        }
    }

    // Interpret body. Only `let` bindings and one final residual
    // expression are meaningful here; anything else used to be silently
    // dropped (macros, items) or silently treated as extra residuals
    // (stray semicolon-terminated expressions).
    let mut residuals: Vec<E> = Vec::new();
    let n_stmts = constraint.body_stmts.len();
    for (si, stmt) in constraint.body_stmts.iter().enumerate() {
        match stmt {
            Stmt::Local(local) => {
                let init = local.init.as_ref().ok_or_else(|| syn::Error::new_spanned(local, "initializer required"))?;
                let val = eval_expr(&init.expr, &mut ctx)?;
                // Body-level bindings live to the end of the body.
                let mut kept = Vec::new();
                bind_let_pattern(&local.pat, val, &mut ctx, &mut kept)?;
            }
            Stmt::Expr(expr, semi) => {
                if si + 1 != n_stmts {
                    return Err(syn::Error::new_spanned(expr,
                        "only `let` bindings may precede the final residual expression \
                         (this expression statement would otherwise be treated as extra \
                         residuals or dropped)"));
                }
                if semi.is_some() {
                    return Err(syn::Error::new_spanned(expr,
                        "the residual expression must not end with a semicolon"));
                }
                if let Expr::Array(arr) = expr {
                    for elem in &arr.elems {
                        match eval_expr(elem, &mut ctx)? {
                            SymVal::Scalar(e) => residuals.push(e),
                            _ => return Err(syn::Error::new_spanned(elem, "residual must be scalar")),
                        }
                    }
                } else {
                    match eval_expr(expr, &mut ctx)? {
                        SymVal::Scalar(e) => residuals.push(e),
                        SymVal::Tuple(items) => for item in items {
                            match item {
                                SymVal::Scalar(e) => residuals.push(e),
                                other => return Err(syn::Error::new_spanned(expr,
                                    format!("residual rows must be scalars, got a {}",
                                        other.type_name()))),
                            }
                        },
                        _ => return Err(syn::Error::new_spanned(expr, "residual must be scalar")),
                    }
                }
            }
            Stmt::Macro(m) => {
                return Err(syn::Error::new_spanned(m,
                    "macro statements are not supported in constraint bodies \
                     (they were silently dropped before)"));
            }
            Stmt::Item(item) => {
                return Err(syn::Error::new_spanned(item,
                    "item declarations are not supported in constraint bodies"));
            }
        }
    }

    if !params_from_registry_check(&param_symbols) {
        let mut all_vars = std::collections::BTreeSet::new();
        for r in &residuals { all_vars.extend(r.free_vars()); }
        for var in &all_vars {
            if var.contains(".work()") { param_symbols.push(var.clone()); }
        }
    }

    // A remote block takes the derivatives of its target's params and no
    // others; any other param the body reads would lose its derivatives.
    if is_remote && !is_triplet && !is_multi_cross {
        let known: std::collections::HashSet<&str> =
            param_symbols.iter().map(|s| s.as_str()).collect();
        let mut outside = std::collections::BTreeSet::new();
        for r in &residuals {
            outside.extend(r.free_vars().into_iter()
                .filter(|v| v.contains(".work()") && !known.contains(v.as_str())));
        }
        if !outside.is_empty() {
            let list: Vec<String> = outside.into_iter()
                .map(|v| v.replace(".work()", "")).collect();
            return Err(syn::Error::new_spanned(struct_name, format!(
                "`{}` writes only the remote block `{}`, which holds `{}`'s params; \
                 it reads [{}], params outside that block, whose derivatives would \
                 have nowhere to go",
                struct_name, constraint.primary_block_field(),
                b_type.as_deref().unwrap_or("?"), list.join(", "))));
        }
    }

    // Optional robust loss: a closure `|s| <expr>` over the block's squared
    // residual norm. Evaluate its body against the same ctx as the residuals
    // (so field reads like `self.k` / `parent.gamma` resolve identically),
    // with the argument bound to the synthetic LOSS_ARG_SYM symbol.
    let loss_expr = if let Some(loss_src) = &constraint.loss {
        let mut closure: syn::ExprClosure = syn::parse_str(loss_src)
            .map_err(|e| syn::Error::new_spanned(struct_name,
                format!("constraint `loss` must be a closure `|s| <expr>`: {}", e)))?;
        if closure.inputs.len() != 1 {
            return Err(syn::Error::new_spanned(struct_name,
                "constraint `loss` closure takes exactly one argument (the squared residual norm)"));
        }
        let arg = match &closure.inputs[0] {
            syn::Pat::Ident(pi) => pi.ident.to_string(),
            syn::Pat::Type(pt) => match &*pt.pat {
                syn::Pat::Ident(pi) => pi.ident.to_string(),
                _ => return Err(syn::Error::new_spanned(struct_name,
                    "constraint `loss` argument must be a plain identifier")),
            },
            _ => return Err(syn::Error::new_spanned(struct_name,
                "constraint `loss` argument must be a plain identifier")),
        };
        // Mirror the body's `self` rewrite so field reads resolve the same way.
        rewrite_guard_self(&mut closure.body, &struct_name.to_string().to_lowercase());
        ctx.bindings.insert(arg.clone(), SymVal::Scalar(arael_sym::symbol(LOSS_ARG_SYM)));
        ctx.lets.insert(arg);
        match eval_expr(&closure.body, &mut ctx)? {
            SymVal::Scalar(e) => Some(e),
            other => return Err(syn::Error::new_spanned(struct_name,
                format!("constraint `loss` must evaluate to a scalar, got {}", other.type_name()))),
        }
    } else {
        None
    };

    check_integer_reads(struct_name,
        residuals.iter().chain(loss_expr.iter()), &ctx.int_fields)?;

    let subs = Substitutions { subs: ctx.subs, wide: Vec::new(), fields: ctx.wide_fields };
    Ok((residuals, param_symbols, loss_expr, subs, ctx.atom_caches))
}

/// An integer or bool type, by the last segment of its spelling.
fn is_integer_or_bool(ty: &str) -> bool {
    matches!(ty.rsplit("::").next().unwrap_or(ty),
        "bool" | "u8" | "u16" | "u32" | "u64" | "usize"
        | "i8" | "i16" | "i32" | "i64" | "isize")
}

/// A body computes in the root's float type, so an integer or bool data
/// field may only pick a `match` arm (a select index); any other read is an
/// error naming the field. The select indices that are such a field are
/// blanked first; an integer field still free afterwards is read elsewhere.
fn check_integer_reads<'a>(
    struct_name: &syn::Ident,
    exprs: impl Iterator<Item = &'a E>,
    int_fields: &HashMap<String, (String, String)>,
) -> syn::Result<()> {
    if int_fields.is_empty() {
        return Ok(());
    }
    let is_int_sym = |e: &E| matches!(e.as_ref(),
        arael_sym::Expr::Sym(s) if int_fields.contains_key(s));
    let mut misread = std::collections::BTreeSet::new();
    for e in exprs {
        let blanked = e.map_nodes(&mut |n| match n.as_ref() {
            arael_sym::Expr::Select { index, arms, default } if is_int_sym(index) =>
                Some(E::from(arael_sym::Expr::Select {
                    index: arael_sym::c(0.0),
                    arms: arms.clone(),
                    default: default.clone(),
                })),
            _ => None,
        });
        misread.extend(blanked.free_vars().into_iter()
            .filter_map(|v| int_fields.get(&v).cloned()));
    }
    if let Some((path, ty)) = misread.into_iter().next() {
        return Err(syn::Error::new_spanned(struct_name, format!(
            "`{}` is a `{}`: a constraint body computes in the root's float type, so \
             an integer or bool field can only pick a `match` arm (or a `loss_select` \
             kernel). Store a quantity as a float field",
            path, ty)));
    }
    Ok(())
}

/// Zero-cost source-origin marker: emits a doc-attribute on a nested dummy
/// const so `cargo expand` renders a `///` line above each constraint block.
/// `#[doc = "..."]` is the token form of a `///` comment, and pretty-printers
/// typically render it back into the `///` syntax. Attaching it to
/// `const _: () = ();` keeps the attribute legal inside function bodies (bare
/// `#[doc]` on a statement isn't allowed on stable).
fn source_marker(sc: &crate::StashedConstraint) -> TokenStream2 {
    let text = format!(
        " arael: {}[{}] @ {}:{}",
        sc.struct_name, sc.label_hint, sc.attr_file, sc.attr_line
    );
    let lit = syn::LitStr::new(&text, proc_macro2::Span::call_site());
    quote! {
        #[doc = #lit]
        const _: () = ();
    }
}

/// `.work()` coverage check: every `.work()` symbol reached by the residuals
/// must be in `param_symbols`. Otherwise the generated `add_residual` call
/// emits a gradient vector that silently drops the derivative w.r.t. the
/// missing parameter — the optimizer compiles but fails to move it.
///
/// Common trigger: referencing a root-struct Param from a sub-entity's
/// constraint (root-level params need their own block machinery; not yet
/// supported). Error message leads with `file:line:` so most terminals /
/// IDEs auto-link the diagnostic text to the offending constraint
/// attribute, even though the syn::Error span (at the root's
/// `#[arael::model]`) can't be fixed — spans don't cross proc-macro
/// invocations.
pub(crate) fn check_residual_coverage(
    sc: &crate::StashedConstraint,
    struct_name: &syn::Ident,
    residuals: &[E],
    param_symbols: &[String],
) -> syn::Result<()> {
    let param_set: std::collections::HashSet<&str> =
        param_symbols.iter().map(|s| s.as_str()).collect();
    let mut missing: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    for r in residuals {
        for v in r.free_vars() {
            if v.contains(".work()") && !param_set.contains(v.as_str()) {
                missing.insert(v);
            }
        }
    }
    if missing.is_empty() { return Ok(()); }
    let list: Vec<String> = missing.into_iter().collect();

    // Tailor the hint to the shape of the mismatch. Three cases:
    //  (1) Every missing param's top-level binding is a `Ref<T>` field on the
    //      constraint struct itself — so the user HAS enough refs declared,
    //      just too many of them for a CrossBlock. `coo` covers all
    //      ref-referenced entities at once.
    //  (2) Some missing param references something not in the struct's refs
    //      (typically a root-level ident like `path.foo`) — root-level params
    //      don't have a block slot yet.
    //  (3) Mix of the two.
    let ref_field_names: std::collections::HashSet<String> = registry_lookup(&struct_name.to_string())
        .map(|l| l.ref_paths.iter().map(|(n, _)| n.clone()).collect())
        .unwrap_or_default();
    let head_of = |s: &str| -> String {
        s.split_once('.').map(|(h, _)| h.to_string()).unwrap_or_else(|| s.to_string())
    };
    let all_via_struct_refs = !ref_field_names.is_empty()
        && list.iter().all(|m| ref_field_names.contains(&head_of(m)));
    let hint = if all_via_struct_refs {
        " -- every missing param resolves through this struct's own `Ref<T>` fields, \
         more than one CrossBlock<A, B> covers. Name one CrossBlock per pair \
         (`constraint([hb_ab, hb_ac, ..], ..)`), or `constraint(coo, ..)` to put every \
         cross pair in the solve's COO list.".to_string()
    } else {
        " (a SelfBlock<A> covers A's own params; CrossBlock<A, B> covers A and B; \
         `constraint(coo, ..)` covers every entity a `Ref` field of this struct points \
         at. The root's or the containing parent's params join an entity only through \
         `constraint([<selfblock>, coo], ..)`, with the body reading them; a `coo` \
         constraint over refs cannot read them)".to_string()
    };

    let msg = format!(
        "{}:{}: constraint on `struct {}` references param(s) outside its hessian block: [{}]{}",
        sc.attr_file, sc.attr_line, struct_name, list.join(", "), hint
    );
    Err(syn::Error::new_spanned(struct_name, msg))
}

fn params_from_registry_check(params: &[String]) -> bool {
    !params.is_empty()
}

/// Root fields containing `type_name` -- collections (Vec/Deque/Arena) of it
/// (`true`) or direct struct-typed fields (`false`) -- in declaration order.
/// Multiple matches are supported only for SelfBlock-constrained entities in
/// collections; the guard in `generate_root_methods` rejects the rest.
/// How a root field holds an entity type.
#[derive(Clone, Copy, PartialEq)]
enum ContainKind {
    /// Vec / Deque / Arena -- multi-instance, iterated.
    Collection,
    /// Plain struct-typed field -- single instance.
    Direct,
    /// Option<T> -- zero or one instance; iterates as a zero-or-one
    /// collection (frines) or is if-let wrapped (single-instance sweeps).
    Optional,
}

/// `#[arael(skip)]` on the field: excluded from the model entirely --
/// not serialized, not updated, and (via [`root_containments`]) not a
/// containment location, so no constraint sweep ever runs over it.
fn field_is_skipped(field: &syn::Field) -> bool {
    field.attrs.iter().any(|a| {
        a.path().is_ident("arael")
            && a.parse_args::<proc_macro2::TokenStream>().map_or(false, |ts| {
                ts.into_iter().next().is_some_and(|t| t.to_string() == "skip")
            })
    })
}

/// THE one-hop containment walk: every root field holding `type_name`,
/// in declaration order, with how it holds it. The single syntax-side
/// authority on which root fields count as containment -- location
/// resolution, collection lookup, and the duplicate-containment guard
/// are all views of this list, so a containment rule (a new container
/// kind, an attribute exclusion) is added exactly once.
/// `#[arael(skip)]` fields are not containment: serialize/update ignore
/// them, so a sweep over one would evaluate never-updated params.
fn root_containments(
    root_fields: &syn::punctuated::Punctuated<syn::Field, syn::token::Comma>,
    type_name: &str,
) -> Vec<(String, ContainKind)> {
    let mut out = Vec::new();
    for field in root_fields {
        let Some(ident) = field.ident.as_ref() else { continue };
        if field_is_skipped(field) { continue; }
        if let syn::Type::Path(tp) = &field.ty
            && let Some(seg) = tp.path.segments.last() {
                let container = seg.ident.to_string();
                let wrapped_matches = || {
                    if let syn::PathArguments::AngleBracketed(args) = &seg.arguments
                        && let Some(syn::GenericArgument::Type(inner)) = args.args.first()
                            && let Ok(inner_name) = type_ident_name(inner) {
                                inner_name == type_name
                            } else { false }
                };
                match container.as_str() {
                    "Vec" | "Deque" | "Arena" => {
                        if wrapped_matches() {
                            out.push((ident.to_string(), ContainKind::Collection));
                        }
                    }
                    "Option" => {
                        if wrapped_matches() {
                            out.push((ident.to_string(), ContainKind::Optional));
                        }
                    }
                    _ => {
                        if seg.ident == type_name {
                            out.push((ident.to_string(), ContainKind::Direct));
                        }
                    }
                }
            }
    }
    out
}

/// First root collection (Vec/Deque/Arena) holding `type_name`.
fn find_root_collection(
    root_fields: &syn::punctuated::Punctuated<syn::Field, syn::token::Comma>,
    type_name: &str,
) -> Option<String> {
    root_containments(root_fields, type_name).into_iter()
        .find(|(_, k)| *k == ContainKind::Collection)
        .map(|(f, _)| f)
}

/// The struct whose layout CONTAINS `struct_name` (a Struct or
/// OptionalStruct field; a collection records its element type as
/// Struct). The current root wins when it holds the struct directly --
/// the global registry scan is alphabetical, and another root holding
/// the same collection would hijack the resolution. Shared by the two
/// remote-block resolution phases so they cannot drift.
fn find_containing_parent(root_type_name: &str, struct_name: &str) -> Option<String> {
    let holds = |sft: &SymFieldType| matches!(sft,
        SymFieldType::Struct(s) | SymFieldType::OptionalStruct(s)
            if s == struct_name);
    let current_root_holds = registry_lookup(root_type_name)
        .map(|l| l.fields.iter().any(|(_, sft)| holds(sft)))
        .unwrap_or(false);
    if current_root_holds {
        return Some(root_type_name.to_string());
    }
    let guard = crate::SYM_REGISTRY.lock().unwrap_or_else(|p| p.into_inner());
    guard.as_ref().and_then(|reg| {
        reg.layouts.iter().find(|(_, layout)| {
            layout.fields.iter().any(|(_, sft)| holds(sft))
        }).map(|(name, _)| name.clone())
    })
}

/// Where on the root struct an entity of a given type lives.
#[derive(Clone)]
enum EntityLocation {
    /// Vec<T> / Deque<T> / Arena<T> field on root. Multi-instance, iterated.
    Collection { field: String },
    /// Plain struct-typed field on root (e.g. `sub: Sub`). Single instance.
    DirectField { field: String },
    /// Option<T> field on root. Zero or one instance; sweeps are wrapped
    /// in `if let Some(..)` so a None contributes nothing.
    OptionalField { field: String },
    /// The constraint's entity type is the root struct itself. Single instance, accessor is `self`.
    RootSelf,
    /// Entity reachable two or more hops below the root through a chain of
    /// collection / direct-struct fields (e.g. `root.paths[k].poses`). The
    /// last segment is the collection holding the entity; earlier segments are
    /// the loops the emitter wraps around it.
    Nested { segments: Vec<AccessSegment> },
}

fn resolve_entity_location(
    root_fields: &syn::punctuated::Punctuated<syn::Field, syn::token::Comma>,
    root_name: &str,
    type_name: &str,
) -> Option<EntityLocation> {
    if type_name == root_name {
        return Some(EntityLocation::RootSelf);
    }
    // One-hop containment from the shared walk. A collection wins over a
    // single-instance holding whatever the declaration order (the
    // duplicate guard rejects every mixed multi-holding shape anyway;
    // this keeps the resolution stable for the legal ones).
    let one_hop = root_containments(root_fields, type_name);
    if let Some((field, _)) = one_hop.iter().find(|(_, k)| *k == ContainKind::Collection) {
        return Some(EntityLocation::Collection { field: field.clone() });
    }
    if let Some((field, kind)) = one_hop.into_iter().next() {
        return Some(match kind {
            ContainKind::Direct => EntityLocation::DirectField { field },
            ContainKind::Optional => EntityLocation::OptionalField { field },
            ContainKind::Collection => unreachable!(),
        });
    }
    // Not a direct child of the root: walk the registry for a deeper
    // containment path (e.g. root -> Vec<Path> -> Deque<Pose>).
    if let Some(segments) = resolve_nested_path(root_name, type_name) {
        return Some(EntityLocation::Nested { segments });
    }
    None
}

/// One hop in a root -> entity access path through the model tree.
#[derive(Clone, Debug, PartialEq)]
struct AccessSegment {
    /// Field name on the containing struct.
    field: String,
    /// true = Vec/Deque/Arena (the emitter iterates it); false = a plain
    /// struct-typed field (single instance).
    collection: bool,
    /// true = Option<T>: iterated like a zero-or-one collection, so a
    /// None along the path contributes nothing.
    optional: bool,
}

/// EVERY containment path from the root to `target`, shallowest first:
/// the one-hop locations from the shared syntax walk
/// ([`root_containments`], so `#[arael(skip)]` fields are excluded),
/// then every distinct registry path of two or more hops -- a
/// duplicated intermediate collection yields one path per holding
/// field. The duplicate-containment guard and the per-path SelfBlock
/// sweep emission both consume this list, so a path one of them sees,
/// the other sees too.
fn containment_paths(
    root_fields: &syn::punctuated::Punctuated<syn::Field, syn::token::Comma>,
    root_name: &str,
    target: &str,
) -> Vec<Vec<AccessSegment>> {
    let mut out: Vec<Vec<AccessSegment>> = root_containments(root_fields, target)
        .into_iter()
        .map(|(field, kind)| vec![AccessSegment {
            field,
            collection: kind == ContainKind::Collection,
            optional: kind == ContainKind::Optional,
        }])
        .collect();
    fn walk(
        cur: &str,
        target: &str,
        path: &mut Vec<AccessSegment>,
        stack: &mut Vec<String>,
        out: &mut Vec<Vec<AccessSegment>>,
    ) {
        let Some(layout) = registry_lookup(cur) else { return };
        if stack.iter().any(|s| s == cur) { return; } // cycle guard
        stack.push(cur.to_string());
        for (fname, sft) in &layout.fields {
            // Ref<T> fields point at an entity, they do not CONTAIN it.
            if layout.ref_paths.iter().any(|(rf, _)| rf == fname) { continue; }
            let (child, collection, optional) = match sft {
                SymFieldType::Struct(c) =>
                    (c.clone(), layout.collection_fields.iter().any(|f| f == fname), false),
                SymFieldType::OptionalStruct(c) => (c.clone(), false, true),
                _ => continue,
            };
            path.push(AccessSegment { field: fname.clone(), collection, optional });
            // Depth-1 hits already came from the syntax walk above.
            if child == target && path.len() >= 2 {
                out.push(path.clone());
            }
            walk(&child, target, path, stack, out);
            path.pop();
        }
        stack.pop();
    }
    let mut path = Vec::new();
    let mut stack = Vec::new();
    walk(root_name, target, &mut path, &mut stack, &mut out);
    out
}

/// Dotted display form of a containment path (`ga.subs`).
fn path_display(segments: &[AccessSegment]) -> String {
    segments.iter().map(|s| s.field.as_str()).collect::<Vec<_>>().join(".")
}

/// Walk the type registry from `root_name` to find where a struct of
/// `target` type lives, returning the chain of field hops (root -> ... ->
/// the field holding `target`; the last segment's element type is `target`).
/// Follows only CONTAINMENT edges -- collection fields and direct struct
/// fields -- and skips `Ref<T>` fields (recorded in `ref_paths`, not
/// containment) and block/param fields. Returns the first path found in
/// deterministic field order. `None` if `target` is not reachable by
/// containment (or is the root itself / a one-hop child; those are handled by
/// `resolve_entity_location`'s direct arms).
fn resolve_nested_path(root_name: &str, target: &str) -> Option<Vec<AccessSegment>> {
    fn walk(cur: &str, target: &str, path: &mut Vec<AccessSegment>, stack: &mut Vec<String>)
        -> Option<Vec<AccessSegment>>
    {
        let layout = registry_lookup(cur)?;
        if stack.iter().any(|s| s == cur) { return None; } // cycle guard
        stack.push(cur.to_string());
        for (fname, sft) in &layout.fields {
            // Ref<T> fields point at an entity, they do not CONTAIN it.
            if layout.ref_paths.iter().any(|(rf, _)| rf == fname) { continue; }
            let (child, collection, optional) = match sft {
                SymFieldType::Struct(c) =>
                    (c.clone(), layout.collection_fields.iter().any(|f| f == fname), false),
                SymFieldType::OptionalStruct(c) => (c.clone(), false, true),
                _ => continue, // Scalar/Vec2/.../Skip: not a struct edge
            };
            path.push(AccessSegment { field: fname.clone(), collection, optional });
            if child == target {
                return Some(path.clone());
            }
            if let Some(found) = walk(&child, target, path, stack) {
                return Some(found);
            }
            path.pop();
        }
        stack.pop();
        None
    }
    let mut path = Vec::new();
    let mut stack = Vec::new();
    walk(root_name, target, &mut path, &mut stack)
}

/// The accessor the innermost entity loop uses for its own collection: `self`
/// when the prefix is empty (one-hop), otherwise the last prefix loop variable
/// `__seg{n-1}` (e.g. the current `Path` when iterating `root.paths`).
fn nested_container(prefix: &[AccessSegment]) -> TokenStream2 {
    if prefix.is_empty() {
        quote! { self }
    } else {
        let last = syn::Ident::new(&format!("__seg{}", prefix.len() - 1),
            proc_macro2::Span::call_site());
        quote! { #last }
    }
}

/// Wrap `inner` in one `for` loop per `prefix` segment (the outer hops root ->
/// ... -> the container of the innermost collection). `inner` is expected to
/// reference the accessor returned by `nested_container(prefix)`. `mutable`
/// picks iter_mut vs iter (the whole borrow chain must agree). A collection
/// segment emits a loop binding `__seg{i}`; a direct struct segment emits a
/// `let` binding. With an empty prefix this returns `inner` unchanged, so
/// one-hop emission is byte-identical to before.
fn wrap_in_prefix(prefix: &[AccessSegment], mutable: bool, inner: TokenStream2) -> TokenStream2 {
    wrap_in_prefix_scoped(prefix, mutable, inner, None, true)
}

/// `wrap_in_prefix` for a cost-carrying sweep: with `scope`, every loop
/// level is wrapped by it, so each level sums into an accumulator of its
/// own and adds that once into its parent's. The rows of a loop then form
/// a chain as long as that loop, not the whole sweep, and the drift of
/// the total shrinks with the nesting instead of growing with the row
/// count.
fn wrap_in_prefix_scoped(
    prefix: &[AccessSegment],
    mutable: bool,
    inner: TokenStream2,
    scope: Option<&dyn Fn(TokenStream2) -> TokenStream2>,
    outer_scoped: bool,
) -> TokenStream2 {
    wrap_in_prefix_ranged(prefix, mutable, inner, scope, outer_scoped, None)
}

/// `wrap_in_prefix_scoped` whose outermost loop covers a slot range
/// instead of the whole container. That level is the walk's unit level --
/// the one a thread's range cuts -- and everything under it runs in full,
/// so a thread owns whole subtrees. `None` walks all of it.
fn wrap_in_prefix_ranged(
    prefix: &[AccessSegment],
    mutable: bool,
    inner: TokenStream2,
    scope: Option<&dyn Fn(TokenStream2) -> TokenStream2>,
    outer_scoped: bool,
    outer_range: Option<&TokenStream2>,
) -> TokenStream2 {
    // The outermost loop level: the first collection segment, or the
    // inner sweep itself when the prefix has none. A sweep that becomes
    // a method of its own is that method's scope already, so the level
    // is left unscoped for it (`outer_scoped` false) and its adds land
    // in the method's accumulator.
    let outer = prefix.iter().position(|s| s.collection || s.optional);
    let apply = |level: Option<usize>, code: TokenStream2| -> TokenStream2 {
        match scope {
            Some(s) if outer_scoped || level != outer => s(code),
            _ => code,
        }
    };
    // The innermost loop is a level too.
    let mut code = apply(None, inner);
    for (i, seg) in prefix.iter().enumerate().rev() {
        let field = syn::Ident::new(&seg.field, proc_macro2::Span::call_site());
        let bind = syn::Ident::new(&format!("__seg{}", i), proc_macro2::Span::call_site());
        let parent: TokenStream2 = if i == 0 {
            quote! { self }
        } else {
            let pv = syn::Ident::new(&format!("__seg{}", i - 1), proc_macro2::Span::call_site());
            quote! { #pv }
        };
        code = if seg.collection || seg.optional {
            // An Option segment iterates as a zero-or-one collection: a
            // None along the path contributes nothing, and the binding
            // inside the loop is the CONTAINED struct, so later hops and
            // the inner sweep are container-agnostic.
            let looped = match (outer_range, Some(i) == outer) {
                (Some(r), true) => quote! { for #bind in #parent.#field.range_iter(#r.0, #r.1) { #code } },
                _ if mutable    => quote! { for #bind in #parent.#field.iter_mut() { #code } },
                _               => quote! { for #bind in #parent.#field.iter()     { #code } },
            };
            apply(Some(i), looped)
        } else if mutable {
            quote! { { let #bind = &mut #parent.#field; #code } }
        } else {
            quote! { { let #bind = &#parent.#field; #code } }
        };
    }
    code
}

#[allow(dead_code)]
fn find_var_for_type_annotated(vars: &[ConstraintVar], type_name: &str) -> syn::Result<String> {
    // First check explicit type annotations
    for v in vars {
        if let Some(ref tn) = v.type_name
            && tn == type_name {
                return Ok(v.name.clone());
            }
    }
    // Fall back to name matching
    let var_names: Vec<String> = vars.iter().map(|v| v.name.clone()).collect();
    find_var_for_type(&var_names, type_name)
}

#[allow(dead_code)]
fn find_var_for_type(var_names: &[String], type_name: &str) -> syn::Result<String> {
    // Exact lowercase match: Pose -> pose
    let lower = type_name.to_lowercase();
    for v in var_names {
        if v.to_lowercase() == lower {
            return Ok(v.clone());
        }
    }
    // Check if the type is in the registry and matches a variable name
    for v in var_names {
        if let Some(layout) = find_layout_for_var(v) {
            // This variable resolved to a layout — check if that layout's origin
            // name matches the type we're looking for. This is fragile but works
            // for cases like variable "lm" matching to registered type "PointLandmark"
            // if the user happened to register under that name.
            let _ = layout; // just checking existence
        }
    }
    // Fallback: try matching variable name to type name by checking if the registry
    // entry for the type was stored. Then find a variable that has a matching layout.
    if registry_lookup(type_name).is_some() {
        // The type is registered. Find which variable has a layout that matches.
        for v in var_names {
            if let Some(var_layout) = find_layout_for_var(v)
                && let Some(type_layout) = registry_lookup(type_name)
                    && var_layout.param_fields == type_layout.param_fields {
                        return Ok(v.clone());
                    }
        }
    }
    // Last resort: if there's only one unmatched variable, use it
    // For now, just return an error with helpful message
    Err(syn::Error::new(proc_macro2::Span::call_site(),
        format!("cannot determine which constraint variable corresponds to type '{}'. \
                 Name the variable '{}' to match automatically.", type_name, lower)))
}

#[allow(dead_code)]
fn find_layout_for_var(var_name: &str) -> Option<crate::SymLayout> {
    let guard = crate::SYM_REGISTRY.lock().unwrap_or_else(|p| p.into_inner());
    let reg = guard.as_ref()?;

    // Direct match
    if let Some(l) = reg.layouts.get(var_name) { return Some(l.clone()); }

    // Capitalize first letter
    let capitalized = {
        let mut c = var_name.chars();
        match c.next() {
            None => String::new(),
            Some(f) => f.to_uppercase().collect::<String>() + c.as_str(),
        }
    };
    if let Some(l) = reg.layouts.get(&capitalized) { return Some(l.clone()); }

    // Case-insensitive match
    let lower = var_name.to_lowercase();
    for (k, v) in &reg.layouts {
        if k.to_lowercase() == lower {
            return Some(v.clone());
        }
    }

    None
}

/// Generate code for all stashed constraints (called when #[arael(root)] is processed).
#[allow(dead_code)]
pub fn generate_all_stashed_constraints() -> syn::Result<TokenStream2> {
    let stashed = crate::registry_constraints();
    let mut all_impls = Vec::new();

    for sc in &stashed {
        // Re-parse the constraint attribute tokens
        let attr_ts: proc_macro2::TokenStream = sc.attr_tokens.parse()
            .map_err(|e| syn::Error::new(proc_macro2::Span::call_site(),
                format!("failed to re-parse constraint tokens for {}: {}", sc.struct_name, e)))?;
        let attr_tokens: Vec<proc_macro2::TokenTree> = attr_ts.into_iter().collect();

        // Parse as constraint attribute
        let err_ident = syn::Ident::new(&sc.struct_name, proc_macro2::Span::call_site());
        let constraint = match &attr_tokens[0] {
            proc_macro2::TokenTree::Ident(id) if *id == "constraint" => {
                if let Some(proc_macro2::TokenTree::Group(g)) = attr_tokens.get(1) {
                    let inner: Vec<proc_macro2::TokenTree> = g.stream().into_iter().collect();
                    parse_constraint_inner_impl(&inner, &err_ident)?
                } else {
                    None
                }
            }
            _ => None,
        };

        let constraint = match constraint {
            Some(c) => c,
            None => continue,
        };

        // Re-parse the fields
        let fields_ts: proc_macro2::TokenStream = sc.fields_tokens.parse()
            .map_err(|e| syn::Error::new(proc_macro2::Span::call_site(),
                format!("failed to re-parse fields for {}: {}", sc.struct_name, e)))?;
        let fields: syn::FieldsNamed = syn::parse2(quote::quote! { { #fields_ts } })?;

        let struct_ident = syn::Ident::new(&sc.struct_name, proc_macro2::Span::call_site());
        let impl_code = generate_constraint_impl(&struct_ident, &fields.named, &constraint)?;
        all_impls.push(impl_code);
    }

    Ok(quote::quote! { #(#all_impls)* })
}


#[cfg(test)]
mod nested_path_tests {
    use super::*;
    use crate::{SymLayout, registry_store};

    // Build a minimal SymLayout for resolver tests. Only `fields`,
    // `collection_fields` and `ref_paths` matter to resolve_nested_path.
    fn layout(fields: &[(&str, SymFieldType)], collections: &[&str]) -> SymLayout {
        SymLayout {
            fields: fields.iter().map(|(n, t)| (n.to_string(), t.clone())).collect(),
            collection_fields: collections.iter().map(|s| s.to_string()).collect(),
            ..Default::default()
        }
    }

    fn coll(field: &str) -> AccessSegment {
        AccessSegment { field: field.to_string(), collection: true, optional: false }
    }

    #[test]
    fn resolves_entity_two_collection_hops_below_root() {
        // Map { paths: Vec<Path>, landmarks: Vec<Landmark> }
        // Path { poses: Deque<Pose>, pose_pairs: Vec<PosePair> }
        // Distinct "Nrt" names so the process-global registry never collides.
        registry_store("NrtMap", layout(
            &[("paths", SymFieldType::Struct("NrtPath".into())),
              ("landmarks", SymFieldType::Struct("NrtLandmark".into()))],
            &["paths", "landmarks"]), None).unwrap();
        registry_store("NrtPath", layout(
            &[("poses", SymFieldType::Struct("NrtPose".into())),
              ("pose_pairs", SymFieldType::Struct("NrtPosePair".into()))],
            &["poses", "pose_pairs"]), None).unwrap();
        registry_store("NrtPose", layout(&[], &[]), None).unwrap();
        registry_store("NrtLandmark", layout(&[], &[]), None).unwrap();

        // Two-hop nested entity.
        assert_eq!(resolve_nested_path("NrtMap", "NrtPose"),
                   Some(vec![coll("paths"), coll("poses")]));
        // One-hop child is still found (real use routes it through the direct arms).
        assert_eq!(resolve_nested_path("NrtMap", "NrtLandmark"),
                   Some(vec![coll("landmarks")]));
        // Unreachable.
        assert_eq!(resolve_nested_path("NrtMap", "Nonexistent"), None);
    }

    #[test]
    fn ref_fields_are_not_containment() {
        // A constraint struct with a Ref<Target> must NOT make Target reachable
        // by containment (that would be a spurious path through a reference).
        registry_store("NrtRefRoot", layout(
            &[("cons", SymFieldType::Struct("NrtCons".into()))], &["cons"]), None).unwrap();
        let mut cons = layout(&[("target", SymFieldType::Struct("NrtTarget".into()))], &[]);
        cons.ref_paths.push(("target".to_string(), "root.somewhere".to_string()));
        registry_store("NrtCons", cons, None).unwrap();
        registry_store("NrtTarget", layout(&[], &[]), None).unwrap();

        assert_eq!(resolve_nested_path("NrtRefRoot", "NrtTarget"), None);
    }
}

/// Does any constraint on this struct route its cross pairs to COO --
/// the `coo` keyword in either block slot? The Hessian pattern of such a
/// model is only knowable after a compute, which is what the root asks
/// this to decide.
pub(crate) fn struct_uses_coo(struct_name: &str) -> bool {
    let err_ident = syn::Ident::new("__coo_probe", proc_macro2::Span::call_site());
    crate::registry_constraints().iter()
        .filter(|sc| sc.struct_name == struct_name)
        .any(|sc| {
            let Ok(ts) = sc.attr_tokens.parse::<proc_macro2::TokenStream>() else { return false };
            let tokens: Vec<proc_macro2::TokenTree> = ts.into_iter().collect();
            let Some(proc_macro2::TokenTree::Ident(id)) = tokens.first() else { return false };
            if *id != "constraint" { return false; }
            let Some(proc_macro2::TokenTree::Group(g)) = tokens.get(1) else { return false };
            let parsed = parse_constraint_inner_impl(
                &g.stream().into_iter().collect::<Vec<_>>(), &err_ident);
            matches!(parsed, Ok(Some(c)) if c.block_fields.iter().any(|bf| bf == "coo"))
        })
}

#[cfg(test)]
mod wide_scope_tests {
    use super::*;
    use arael_sym::{cached, symbol, wide, with_wide, with_wide_arg, E};

    /// A residual value in a scope plus a term outside it, both through
    /// one cached rotation entry, and the entry's substitutions.
    fn scoped() -> (E, Substitutions) {
        let entry = cached(symbol("r00"));
        let plain = symbol("cam.ea.rotation_matrix[0].x");
        let subs = Substitutions {
            subs: vec![(entry.clone(), plain.clone())],
            wide: vec![(plain, wide(symbol("cam.ea.rotation_matrix_wide[0].x")))],
            fields: WideFields::default(),
        };
        (with_wide(entry.clone() * symbol("p") - symbol("d")) + entry * symbol("q"), subs)
    }

    fn scopes(e: &E) -> usize {
        let mut n = 0;
        e.for_each_node(&mut |node| n += with_wide_arg(node).is_some() as usize);
        n
    }

    /// The rows are skipped by a condition they compute whichever arm their
    /// matches take, not by one that only some arm computes.
    #[test]
    fn a_skip_does_not_take_its_condition_out_of_an_untaken_arm() {
        use arael_sym::{branch, select};
        let (k, q, x) = (symbol("k"), symbol("q"), symbol("x"));
        let row = branch(q.clone(), x.clone(), 0.0);
        let guard = |exprs: &[E]| off_branch_guard(exprs).map(|(q, on)| (q.to_string(), on[0].to_string()));
        let on = |q: &str, on: &str| Some((q.to_string(), on.to_string()));
        let every = select(k.clone(), vec![row.clone()], Some(2.0 * row.clone()));
        let some = select(k.clone(), vec![0.0.into()], Some(row.clone()));
        let default = select(k.clone(), vec![row.clone()], Some(0.0.into()));
        let bare = select(k.clone(), vec![row.clone(), row.clone()], None);
        assert_eq!(guard(std::slice::from_ref(&row)), on("q", "x"));
        assert_eq!(guard(std::slice::from_ref(&every)), on("q", "select_or(k, x, 2 * x)"));
        assert_eq!(guard(std::slice::from_ref(&some)), None);
        assert_eq!(guard(std::slice::from_ref(&default)), None);
        assert_eq!(guard(&[with_wide(some.clone())]), None);
        // an index outside the arms has to panic
        assert_eq!(guard(std::slice::from_ref(&bare)), None);
        // another row computes it
        assert_eq!(guard(&[some, row.clone()]), on("q", "select_or(k, 0, x)"));
        // the index is computed in any case
        assert_eq!(guard(&[select(row, vec![0.0.into()], Some(0.0.into()))]), on("q", "select_or(x, 0, 0)"));
    }

    #[test]
    fn a_scope_reads_the_wide_rotation() {
        let (e, subs) = scoped();
        let mut exprs = vec![e];
        apply_substitutions(&mut exprs, 1, &subs, false);
        let text = exprs[0].to_string();
        assert_eq!(scopes(&exprs[0]), 1, "{text}");
        assert!(text.contains("rotation_matrix_wide[0].x") && text.contains("rotation_matrix[0].x"), "{text}");
    }

    #[test]
    fn the_scopes_go_where_the_scalar_is_the_wide_scalar() {
        let (e, subs) = scoped();
        let mut exprs = vec![e];
        apply_substitutions(&mut exprs, 1, &subs, true);
        let text = exprs[0].to_string();
        assert_eq!(scopes(&exprs[0]), 0, "{text}");
        assert!(!text.contains("rotation_matrix_wide") && text.contains("rotation_matrix[0].x"), "{text}");
        // one read of the entry is left for the CSE to share
        let (inters, _) = arael_sym::cse_scoped_wide(&exprs, "f64");
        assert!(inters.iter().all(|i| !matches!(i, arael_sym::cse::Intermediate::Wide { .. })));
    }

    #[test]
    fn the_wide_scalar_is_compared_by_its_last_segment() {
        assert!(wide_is_scalar("f64", "f64"));
        assert!(wide_is_scalar("f64", "core::primitive::f64"));
        assert!(!wide_is_scalar("f32", "f64"));
        assert!(!wide_is_scalar("f32", "arael::df32"));
        assert!(!wide_is_scalar("f64", "df32"));
    }

    #[test]
    fn a_fields_scalar_is_read_off_its_spelling() {
        for (ty, scalar) in [
            ("f64", "f64"), ("df32", "df32"), ("arael::df32", "df32"), ("u32", "u32"),
            ("vect3d", "f64"), ("vect3<f32>", "f32"), ("arael::vect::vect<f64, 4>", "f64"), ("matrixf<2, 3>", "f32"),
            ("Param<vect3<f64>>", "f64"), ("Param<vect2f>", "f32"), ("Option<vect3<arael::df32>>", "df32"),
            ("TransformParam", "f64"), ("TransformParam<f32>", "f32"), ("UnitVecParamF", "f32"),
            ("MixedEulerAngleParam<f32, f64>", "f32"), ("Param<vect3<T>>", "T"), ("Unregistered", "Unregistered"),
        ] {
            assert_eq!(crate::scalar_of(ty), scalar, "{ty}");
        }
    }

    /// A symbol is of the field whose path it starts with, a derivative
    /// cache of a wide parameter a derivative; a name that only begins
    /// alike is another field.
    #[test]
    fn a_symbol_reads_the_field_its_path_starts_with() {
        let fields = WideFields(HashSet::from(["p.pos".to_string(), "c.q".to_string()]));
        for sym in ["p.pos", "p.pos.work().x", "c.q.rotation_matrix[0].x", "c.q.rotation_matrix_deriv[1][0].x"] {
            assert!(fields.reads(sym), "{sym}");
            assert!(!WideFields::default().reads(sym), "{sym}");
        }
        for sym in ["p.position.x", "p", "q", "a.p.pos"] {
            assert!(!fields.reads(sym), "{sym}");
        }
    }

    #[test]
    fn what_reads_a_wide_field_is_computed_in_the_wide_scalar() {
        let fields = WideFields(HashSet::from(["a".to_string(), "b".to_string()]));
        let (a, b, x, y) = (symbol("a"), symbol("b"), symbol("x"), symbol("y"));
        let promoted = |e: &E| fields.mark(&fields.promote(e)).to_string();
        assert_eq!(promoted(&(a.clone() * b.clone())), "with_wide(wide(a) * wide(b))");
        assert_eq!(promoted(&(a.clone() * x.clone())), "with_wide(wide(a) * x)");
        assert_eq!(promoted(&(x.clone() * y.clone())), "x * y");
        // a derivative as its row, whatever it reads
        let derivative = |row: &E, by: &str| fields.mark(&fields.promote_as(&fields.derivative(row, by), row)).to_string();
        let row = a.clone() * b.clone() * x.clone() + x.clone() * y.clone() * y.clone();
        assert_eq!(derivative(&row, "x"), "with_wide(wide(a) * wide(b) + y^2)");
        assert_eq!(derivative(&row, "y"), "with_wide(2 * x * y)");
        assert_eq!(derivative(&(x.clone() * y.clone() * y.clone()), "y"), "2 * x * y");
        // but for a value there is nothing to compute of
        assert_eq!(derivative(&(a.clone() - x.clone() * y.clone()), "x"), "-y");
        assert_eq!(derivative(&(a.clone() - x.clone()), "x"), "-1");
        assert_eq!(derivative(&(a.clone() * x.clone()), "x"), "with_wide(wide(a))");
        // of an arm, as that arm
        let square = x.clone() * x.clone();
        let row = arael_sym::branch(y.clone(), a.clone() - square.clone() * y.clone(), square.clone() * y.clone());
        assert_eq!(derivative(&row, "x"), "branch(y, with_wide(-2 * x * y), 2 * x * y)");
        let row = arael_sym::select(y.clone(), vec![square.clone() * y.clone(), a.clone() - square.clone() * y.clone()], Some(square * y.clone()));
        assert_eq!(derivative(&row, "x"), "select_or(y, 2 * x * y, with_wide(-2 * x * y), 2 * x * y)");
        // The offsets vanish but the precisions still differ.
        let row = arael_sym::branch(y.clone(), a.clone() + x.clone() * y.clone() * y.clone(), x.clone() * y.clone() * y.clone());
        assert_eq!(derivative(&row, "x"), "branch(y, with_wide(y^2), y^2)");
        assert_eq!(derivative(&row, "z"), "0");
        // the index of a match, also of one inside a row
        let picked = arael_sym::select(a.clone(), vec![x.clone(), y.clone()], None);
        assert_eq!(promoted(&picked), "select(with_wide(wide(a)), x, y)");
        assert_eq!(promoted(&(picked * y.clone())), "with_wide(y * select(with_wide(wide(a)), x, y))");
        // the arms and the condition of a branch apart, an f32 arm as it is
        let e = arael_sym::branch(a.clone() - b.clone(), a * x.clone(), x * y);
        let arm = fields.promote(&e);
        let arael_sym::Expr::Branch(q, one, other) = arm.as_ref() else { panic!("{arm}") };
        assert!([q, one].iter().all(|e| with_wide_arg(e).is_some()) && with_wide_arg(other).is_none(), "{arm}");
        let d = fields.promote_as(&e.diff("x"), &e);
        assert!(matches!(d.as_ref(), arael_sym::Expr::Branch(same, ..) if same == q), "{d}");
    }

    /// An f32 root sums f32 rows in f32, a few at a time, and wide ones wide.
    #[test]
    fn a_block_is_summed_in_the_scalar_of_its_rows() {
        let mut sums = BlockSums::default();
        let arr = syn::parse_quote!(cams);
        let place = quote! { self.cams[__ei_cam].hb };
        let (narrow, wide) = (sums.of(&arr, &place, false), sums.of(&arr, &place, true));
        assert_ne!(narrow, wide);
        assert_eq!(narrow, sums.of(&arr, &place, false));
        let open = |sum, precision| {
            let mut writes = SumWrites::default();
            writes.include(sum, 1, None);
            sums.around(&writes, precision, &syn::parse_quote!(arael::df32)).0.to_string()
        };
        assert_eq!(open(narrow, "f32"), quote! { let mut __sum0 = __store.cams.sum::<f32, 64usize>(); __sum0.positions(1u64); }.to_string());
        assert_eq!(open(narrow, "f64"), quote! { let mut __sum0 = __store.cams.sum::<f64, 0usize>(); __sum0.positions(1u64); }.to_string());
        assert_eq!(open(wide, "f32"), quote! { let mut __sum1 = __store.cams.sum::<arael::df32, 0usize>(); __sum1.positions(1u64); }.to_string());
    }

    #[test]
    fn a_sweep_covers_both_sides_of_every_write() {
        let mut a = SumWrites::default();
        a.include(3, SumWrites::mask(&[0, 3]), Some(SumWrites::mask(&[2])));
        a.include(1, SumWrites::mask(&[1, 63]), None);
        let mut b = SumWrites::default();
        b.include(3, SumWrites::mask(&[1]), Some(SumWrites::mask(&[0, 2])));
        a.merge(&b);
        assert_eq!(a.0[&3], (0b1011, Some(0b101)));
        assert_eq!(a.0[&1], (2 | (1 << 63), None));
        assert_eq!(SumWrites::mask(&[0, 64]), u64::MAX);
    }

    #[test]
    fn a_wide_row_and_its_partial_share_one_branch_in_the_wide_block() {
        use arael_sym::cse::{Intermediate, Switch};
        let fields = WideFields(HashSet::from(["a".to_string(), "b".to_string()]));
        let (a, b, x, y) = (symbol("a"), symbol("b"), symbol("x"), symbol("y"));
        let e = arael_sym::branch(a.clone() - b, a.clone() * x.clone(), x.clone() * y.clone());
        let exposed = a + arael_sym::branch(y - symbol("z"), -x.clone(), x);
        for row in [symbol("g") * e.clone(), with_wide(symbol("g") * e), exposed] {
            let pair = [row.clone(), row.diff("x")].map(|v| fields.mark(&fields.promote_as(&v, &row)));
            let (code, _) = arael_sym::cse_scoped(&pair);
            let [Intermediate::Wide { inters, .. }] = code.as_slice() else { panic!("{code:?}") };
            let switches: Vec<_> = inters.iter().filter_map(|i| match i {
                Intermediate::Match { switch: Switch::Sign(_), names, .. } => Some(names.len()),
                _ => None,
            }).collect();
            assert_eq!(switches, [2], "{row}: {code:?}");
        }
    }
}
