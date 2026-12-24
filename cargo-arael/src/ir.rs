//! The model IR: a typed mirror of the JSON sidecar (docs/SIDECAR.md,
//! schema 1). Every emitter consumes this, so the backends cannot
//! drift from each other.

// The IR mirrors the whole schema; fields the current emitters do not
// read yet are still part of the interface.
#![allow(dead_code)]

use serde::Deserialize;
use std::collections::BTreeMap;

#[derive(Deserialize, Debug)]
pub struct Model {
    pub schema: u32,
    pub root: String,
    pub precision: String,
    /// The root was declared `#[arael(root, jacobian)]`; gates the
    /// per-constraint cost-table surface.
    #[serde(default)]
    pub jacobian: bool,
    /// The root derives serde's `Serialize` and `Deserialize`; gates
    /// saving and loading the model as JSON.
    #[serde(default)]
    pub serde: bool,
    pub types: BTreeMap<String, Type>,
    #[serde(default)]
    pub constraints: Vec<Constraint>,
}

#[derive(Deserialize, Debug)]
pub struct Type {
    pub role: String,
    pub param_count: u32,
    #[serde(default)]
    pub self_block: Option<String>,
    #[serde(default)]
    pub builtin: bool,
    /// A struct with a float type parameter, instantiated at the root's
    /// precision.
    #[serde(default)]
    pub generic: bool,
    pub fields: Vec<Field>,
}

#[derive(Deserialize, Debug, Default)]
pub struct Field {
    pub name: String,
    pub kind: String,
    #[serde(default)]
    pub of: Option<String>,
    #[serde(default)]
    pub params: Option<u32>,
    #[serde(default)]
    pub container: Option<String>,
    #[serde(default)]
    pub spelled: Option<String>,
    #[serde(default)]
    pub target: Option<String>,
    #[serde(default)]
    pub variant: Option<String>,
    #[serde(default)]
    pub scalar: Option<String>,
    /// The `mixed` rotation variant's wide scalar, the scalar of its
    /// `value` (`f64` when absent).
    #[serde(default)]
    pub wide: Option<String>,
    #[serde(default)]
    pub a: Option<String>,
    #[serde(default)]
    pub b: Option<String>,
    #[serde(default)]
    pub symbolic: bool,
}

#[derive(Deserialize, Debug)]
pub struct Constraint {
    pub on: String,
    pub label: String,
    pub file: String,
    pub line: u32,
}

impl Field {
    pub(crate) fn is_refs_collection(&self) -> bool {
        self.spelled.as_deref().is_some_and(|s| s.contains("refs::"))
    }

    /// Built-in component precision. Aliases and older sidecars encode
    /// f32 with a trailing F and default to f64.
    pub(crate) fn component_is_f32(&self) -> bool {
        match self.scalar.as_deref() {
            Some(scalar) => scalar == "f32",
            None => self.of.as_deref().is_some_and(|name| name.ends_with('F')),
        }
    }

    /// The scalar of a rotation parameter's `value`: the field's scalar,
    /// or for the `mixed` variant its wide scalar, which has to be `f32`
    /// or `f64` to cross an interface. A `df32` value has no interface
    /// type and stops the export here.
    pub fn euler_value_scalar(&self) -> &str {
        let scalar = self.scalar.as_deref().unwrap_or("f64");
        if self.variant.as_deref() != Some("mixed") {
            return scalar;
        }
        match self.wide.as_deref().unwrap_or("f64") {
            w @ ("f32" | "f64") => w,
            other => panic!(
                "field `{}`: a MixedEulerAngleParam with the wide scalar `{}` cannot be exported, \
                 its value has no interface type",
                self.name, other),
        }
    }
}

impl Model {
    pub fn parse(json: &str) -> Result<Model, String> {
        let m: Model = serde_json::from_str(json).map_err(|e| format!("sidecar parse: {e}"))?;
        if m.schema != 1 {
            return Err(format!("sidecar schema {} not supported (want 1)", m.schema));
        }
        Ok(m)
    }

    /// `Err` with every field the generated interfaces cannot represent,
    /// and what to write instead. The list is in docs/CXX.md, "What cannot
    /// be exported".
    pub fn check_exportable(&self) -> Result<(), String> {
        let lines: Vec<String> = self.types.iter()
            .flat_map(|(name, t)| t.fields.iter().map(move |f| (name, f)))
            .filter_map(|(name, f)| Some(format!("  `{name}.{}`: {}", f.name, self.not_exportable(f)?)))
            .collect();
        if lines.is_empty() {
            return Ok(());
        }
        Err(format!("`{}` cannot be exported:\n{}", self.root, lines.join("\n")))
    }

    /// Why field `f` cannot be exported, if it cannot.
    fn not_exportable(&self, f: &Field) -> Option<String> {
        let of = f.of.as_deref().unwrap_or("?");
        let held = self.types.get(of);
        match f.kind.as_str() {
            "optional" if held.is_some_and(|t| t.builtin) => Some(format!(
                "the built-in `{of}` in an `Option`; put it in a struct and make the struct optional")),
            "collection" if held.is_none() => Some(format!(
                "a collection of `{of}`; the elements have to be structs of the model")),
            "struct" | "component" | "optional" | "collection" if held.is_some_and(|t| t.generic) => {
                let scalar = f.scalar.as_deref().filter(|s| *s != self.precision)?;
                Some(format!(
                    "the generic `{of}` at {scalar} in an {} root; use the root's precision, \
                     or a struct without the type parameter", self.precision))
            }
            "data" | "param" if !crate::emit_ffi::has_accessor(of) => {
                let short = of.rsplit("::").next().unwrap_or(of);
                Some(if short != of && crate::emit_ffi::has_accessor(short) {
                    format!("the type is written `{of}`; import it and write `{short}`")
                } else {
                    format!("a value of type `{of}`; use f32, f64, bool, i32, u32 or a math type")
                })
            }
            "euler_param" if f.variant.as_deref() == Some("mixed")
                && !matches!(f.wide.as_deref(), None | Some("f32" | "f64")) => Some(format!(
                "a MixedEulerAngleParam with the wide scalar `{}`; use f32 or f64", f.wide.as_deref()?)),
            // a parameter in the two-f32 scalar of `wide = df32`
            "euler_param" | "component" if f.scalar.as_deref().is_some_and(|s| s.rsplit("::").next() == Some("df32")) => Some(format!(
                "{} at df32; use f32 or f64", match f.kind.as_str() {
                    "component" => format!("the built-in `{of}`"),
                    _ => "a rotation parameter".to_string(),
                })),
            _ => None,
        }
    }
}

/// The N-dimensional math spellings, parsed to (scalar, dims):
/// `vect<f64, 4>` / `vectd<4>` -> ("f64", \[4\]);
/// `matrix<f32, 2, 4>` / `matrixf<2, 4>` -> ("f32", [2, 4]).
/// None for anything else.
pub fn ndim_math(of: &str) -> Option<(String, Vec<usize>)> {
    let (head, rest) = of.split_once('<')?;
    let args: Vec<&str> = rest.strip_suffix('>')?.split(',').map(str::trim).collect();
    let (scalar, dims, want) = match head.trim() {
        "vect" => (args.first()?.to_string(), &args[1..], 1),
        "vectf" => ("f32".to_string(), &args[..], 1),
        "vectd" => ("f64".to_string(), &args[..], 1),
        "matrix" => (args.first()?.to_string(), &args[1..], 2),
        "matrixf" => ("f32".to_string(), &args[..], 2),
        "matrixd" => ("f64".to_string(), &args[..], 2),
        _ => return None,
    };
    if dims.len() != want || !matches!(scalar.as_str(), "f32" | "f64") {
        return None;
    }
    let dims: Option<Vec<usize>> = dims.iter().map(|d| d.parse().ok()).collect();
    Some((scalar, dims?))
}

/// snake_case of a CamelCase type name: PoseTie -> pose_tie.
pub fn snake(name: &str) -> String {
    let mut out = String::new();
    for (i, c) in name.chars().enumerate() {
        if c.is_uppercase() {
            if i > 0 {
                out.push('_');
            }
            out.push(c.to_ascii_lowercase());
        } else {
            out.push(c);
        }
    }
    out
}
