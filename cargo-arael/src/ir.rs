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
