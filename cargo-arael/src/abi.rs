//! The generated C interface has a shared solver revision and a per-root ID.

use crate::emit_ffi::surfaced_types;
use crate::ir::{Model, ndim_math, snake};
use crate::leaves::{leaves, record_slots};
use sha2::{Digest, Sha256};

// Bump for incompatible changes to shared layouts, tags, calls or packing.
// A change to a user's exported fields is covered by the model ID below.
pub(crate) const REVISION: u32 = 1;

/// Hash only the exported shape. Source locations, constraints, other roots
/// and build features have no bearing on the layout of a call.
pub(crate) fn identifier(model: &Model) -> Result<String, String> {
    let root = model.types.get(&model.root).ok_or("root type missing from sidecar")?;
    let mut types = Vec::new();
    // The type map is sorted. Field order matters even when all accessors
    // have the same signatures, since it sets the order of bulk slots.
    for (name, ty) in std::iter::once((&model.root, root)).chain(surfaced_types(model)) {
        let mut fields = Vec::new();
        for f in &ty.fields {
            if matches!(f.kind.as_str(), "self_block" | "cross_block" | "triplet_block" | "skip" | "opaque") {
                continue;
            }
            if matches!(f.kind.as_str(), "data" | "param" | "euler_param" | "ref" | "optional")
                && ((name == &model.root && f.name == "arael_abi")
                    || (name != &model.root && f.name == "abi" && snake(name) == "arael"))
            {
                return Err(format!("field `{name}.{}` conflicts with the generated `{}_arael_abi` query",
                    f.name, snake(&model.root)));
            }
            let of = f.of.as_deref().map(|of| {
                if f.kind == "component" && model.types.get(of).is_some_and(|t| t.builtin) {
                    // Alias precision is already in the column layout.
                    of.strip_suffix('F').unwrap_or(of).to_owned()
                } else if let Some(shape) = ndim_math(of) {
                    crate::emit_ffi::ndim_mirror_name(&shape)
                } else {
                    of.to_owned()
                }
            });
            fields.push((&f.name, &f.kind, of, f.params, &f.variant, &f.target,
                         &f.container, f.is_refs_collection()));
        }
        // The emitters' leaf walk resolves component aliases, scalar widths
        // (including mixed rotations), math dimensions and optimize flags.
        let layout = leaves(model, ty);
        let slots = record_slots(&layout);
        let columns: Vec<_> = layout.into_iter()
            .map(|leaf| (leaf.name, leaf.ty.column_c().to_owned(), leaf.ty.slots()))
            .collect();
        types.push((name, &ty.role, ty.param_count, fields, slots, columns));
    }
    let shape = (&model.root, &model.precision, model.jacobian, model.serde, types);
    let bytes = serde_json::to_vec(&shape).map_err(|e| e.to_string())?;
    let hash = Sha256::digest(bytes);
    Ok(format!("{REVISION}:{:.32x}", hash))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fit() -> Model {
        Model::parse(include_str!("../tests/golden/fit.json")).unwrap()
    }

    #[test]
    fn the_id_tracks_changes_to_the_exported_model() {
        let expected = identifier(&fit()).unwrap();
        let changes: &[fn(&mut Model)] = &[
            |m| m.precision = "f32".into(),
            |m| m.serde = !m.serde,
            |m| m.jacobian = !m.jacobian,
            |m| m.types.get_mut("Fit").unwrap().fields[0].of = Some("f32".into()),
            |m| m.types.get_mut("Frame").unwrap().fields[0].scalar = Some("f32".into()),
            |m| m.types.get_mut("Pose").unwrap().fields[0].scalar = Some("f32".into()),
            |m| m.types.get_mut("Vn").unwrap().fields[2].of = Some("matrixd<4, 2>".into()),
            |m| m.types.get_mut("Fit").unwrap().fields.iter_mut()
                .find(|f| f.name == "obs").unwrap().spelled = Some("refs::Vec<Obs>".into()),
            // Both are f64. The accessor types agree but the bulk records differ.
            |m| m.types.get_mut("Obs").unwrap().fields.swap(0, 1),
        ];
        for (i, change) in changes.iter().enumerate() {
            let mut model = fit();
            change(&mut model);
            assert_ne!(identifier(&model).unwrap(), expected, "model change {i}");
        }
    }

    #[test]
    fn equivalent_exports_share_an_id() {
        let mut model = fit();
        let expected = identifier(&model).unwrap();
        model.constraints.clear();
        model.types.get_mut("Fit").unwrap().fields.retain(|f| f.kind != "opaque");
        model.types.get_mut("Frame").unwrap().fields[0].scalar = None;
        model.types.get_mut("Vn").unwrap().fields[2].of = Some("matrix<f64,2,4>".into());
        assert_eq!(identifier(&model).unwrap(), expected);
    }

    #[test]
    fn a_conflicting_accessor_is_diagnosed() {
        let mut model = fit();
        model.types.get_mut("Fit").unwrap().fields[0].name = "arael_abi".into();
        let error = identifier(&model).unwrap_err();
        assert!(error.contains("Fit.arael_abi") && error.contains("fit_arael_abi"), "{error}");
    }
}
