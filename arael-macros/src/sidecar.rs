//! JSON model sidecar: one file per root describing the model layout
//! for interface generators (schema in docs/SIDECAR.md). Emitted at
//! root expansion -- the registry and the reachable set are complete
//! there -- when `ARAEL_SIDECAR_DIR` is set. `cargo arael export`
//! drives this; manual use: `ARAEL_SIDECAR_DIR=out cargo build`.

use crate::{SymFieldType, SymLayout, registry_lookup, registry_param_total};

pub(crate) fn emit(
    dir: &str,
    root: &str,
    precision: &str,
    jacobian: bool,
    serde: bool,
    reachable_sorted: &[String],
) -> Result<(), String> {
    let json = build_json(root, precision, jacobian, serde, reachable_sorted);
    let path = std::path::Path::new(dir);
    std::fs::create_dir_all(path).map_err(|e| format!("create {}: {}", dir, e))?;
    let file = path.join(format!("{}.json", root));
    std::fs::write(&file, json).map_err(|e| format!("write {}: {}", file.display(), e))?;
    Ok(())
}

/// JSON string escape (quotes, backslashes, control characters).
fn esc(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            '\r' => out.push_str("\\r"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn q(s: &str) -> String {
    format!("\"{}\"", esc(s))
}

/// Scalar / math type names emitted as `data` fields; everything else
/// non-model becomes `opaque` (present, no accessor).
fn is_data_name(n: &str) -> bool {
    matches!(n,
        "f32" | "f64" | "bool"
        | "u8" | "u16" | "u32" | "u64" | "usize"
        | "i8" | "i16" | "i32" | "i64" | "isize"
        | "vect2" | "vect2f" | "vect2d" | "vect3" | "vect3f" | "vect3d"
        | "matrix2" | "matrix2f" | "matrix2d" | "matrix3" | "matrix3f" | "matrix3d"
        | "quatern" | "quaternf" | "quaternd")
}

/// Last generic argument of a spelling if it is a float name, else the
/// default: `SelfBlock<Pose, f32>` -> "f32", `SelfBlock<Pose>` -> "f64".
fn block_scalar(spelling: &str) -> &str {
    let inner = spelling.find('<')
        .map(|i| &spelling[i + 1..spelling.len().saturating_sub(1)])
        .unwrap_or("");
    match inner.rsplit(',').next().map(str::trim) {
        Some("f32") => "f32",
        Some("f64") => "f64",
        _ => "f64",
    }
}

fn is_ident(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// A generic struct's spelling at a root's precision: `vect2<T>` ->
/// `vect2f`, `Point<T>` -> `Point`, `Param<T>` -> `Param<f32>`,
/// `CrossBlock<Point<T>, Pose<T>, T>` -> `CrossBlock<Point, Pose, f32>`.
/// The parameter becomes the float, then the spelling is made canonical
/// ([`canonical`]).
fn concretize(spelling: &str, generic: &str, precision: &str) -> String {
    let mut out = String::with_capacity(spelling.len());
    let bytes = spelling.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let end = i + generic.len();
        if spelling[i..].starts_with(generic)
            && (i == 0 || !is_ident(bytes[i - 1]))
            && (end == bytes.len() || !is_ident(bytes[end]))
        {
            out.push_str(precision);
            i = end;
        } else {
            out.push(bytes[i] as char);
            i += 1;
        }
    }
    canonical(&out)
}

/// The sidecar's form of a spelling whose floats are concrete: a math
/// type takes its suffix and an entity instantiation drops its argument,
/// as the sidecar names both. `vect3<f64>` -> `vect3d`, `Ref<Pose<f64>>`
/// -> `Ref<Pose>`, `CrossBlock<Pose<f32>, Pose<f32>, f32>` ->
/// `CrossBlock<Pose, Pose, f32>`. Wrappers (`Param<f32>`) and builtin
/// components keep their argument. A non-generic struct naming a generic
/// entity at a precision goes through here as a generic one does after
/// [`concretize`], so both read the same.
fn canonical(spelling: &str) -> String {
    let mut s = spelling.to_string();
    for (float, suffix) in [("f32", "f"), ("f64", "d")] {
        let arg = format!("<{float}>");
        let mut from = 0;
        while let Some(pos) = s[from..].find(&arg) {
            let at = from + pos;
            let head_start = s[..at].bytes().rposition(|b| !is_ident(b)).map(|p| p + 1).unwrap_or(0);
            let head = &s[head_start..at];
            if matches!(head, "vect2" | "vect3" | "matrix2" | "matrix3" | "quatern") {
                s.replace_range(at..at + arg.len(), suffix);
                from = at + suffix.len();
            } else if registry_lookup(head).is_some_and(|l| !l.component) {
                s.replace_range(at..at + arg.len(), "");
                from = at;
            } else {
                from = at + arg.len();
            }
        }
    }
    s
}

/// Inner of a single-generic spelling: `Param<vect3f>` -> `vect3f`.
fn generic_inner(spelling: &str) -> &str {
    match (spelling.find('<'), spelling.ends_with('>')) {
        (Some(i), true) => &spelling[i + 1..spelling.len() - 1],
        _ => spelling,
    }
}

fn sft_size(sft: &SymFieldType) -> u32 {
    match sft {
        SymFieldType::Scalar => 1,
        SymFieldType::Vec2 => 2,
        SymFieldType::Vec3 => 3,
        SymFieldType::VecN(n) => *n as u32,
        _ => 0,
    }
}

/// The precision of the generic struct `of` that field `fname` holds,
/// where it is not the root's: from the argument (`Info<f64>`), or from
/// the parameter's default when the field names the struct alone.
fn other_precision(layout: &SymLayout, fname: &str, of: &str, precision: &str) -> Option<String> {
    let held = registry_lookup(of)?;
    held.scalar_generic.as_ref()?;
    let spelled = &layout.spelled_types.iter().find(|(f, _)| f == fname)?.1;
    let float = match layout.inst_precisions.iter().find(|(f, _, _)| f == fname) {
        Some((_, _, float)) => Some(float.clone()),
        None if !spelled.contains(&format!("{of}<")) => held.scalar_default,
        None => None,
    };
    float.filter(|f| f != precision)
}

/// One field's JSON object body (the `{...}` content, no braces), from
/// the field's canonical spelling; `spelled` is what a collection reports
/// as its spelling, `precision` the root's.
fn field_kind(layout: &SymLayout, fname: &str, spelling: &str, spelled: &str, precision: &str) -> String {
    let mut held: Option<&str> = None;
    let sft = layout.fields.iter().find(|(n, _)| n == fname).map(|(_, s)| s);
    let bare = spelling.strip_prefix("Option<")
        .and_then(|s| s.strip_suffix('>'))
        .unwrap_or(spelling);
    let mut parts: Vec<String> = vec![format!("\"name\": {}", q(fname))];
    let head = bare.split('<').next().unwrap_or(bare);
    let head_last = head.rsplit("::").next().unwrap_or(head);

    if matches!(head_last, "SelfBlock" | "BoxedSelfBlock" | "VarSelfBlock") {
        parts.push("\"kind\": \"self_block\"".into());
        parts.push(format!("\"scalar\": {}", q(block_scalar(bare))));
        if head_last == "VarSelfBlock" {
            parts.push("\"var\": true".into());
        }
    } else if matches!(head_last, "CrossBlock" | "BoxedCrossBlock" | "VarCrossBlock") {
        parts.push("\"kind\": \"cross_block\"".into());
        let inner = generic_inner(bare);
        let args: Vec<&str> = inner.split(',').map(str::trim).collect();
        if args.len() >= 2 {
            parts.push(format!("\"a\": {}", q(args[0])));
            parts.push(format!("\"b\": {}", q(args[1])));
        }
        parts.push(format!("\"scalar\": {}", q(block_scalar(bare))));
        if head_last == "VarCrossBlock" {
            parts.push("\"var\": true".into());
        }
    } else if layout.param_fields.iter().any(|f| f == fname) {
        let (variant, is_euler) = if layout.euler_angle_fields.iter().any(|f| f == fname) {
            ("simple", true)
        } else if layout.universal_euler_angle_fields.iter().any(|f| f == fname) {
            ("universal", true)
        } else if layout.mixed_euler_angle_fields.iter().any(|(f, _)| f == fname) {
            ("mixed", true)
        } else if layout.universal_rotvec_fields.iter().any(|f| f == fname) {
            ("rotvec", true)
        } else {
            ("", false)
        };
        if is_euler {
            parts.push("\"kind\": \"euler_param\"".into());
            parts.push(format!("\"variant\": {}", q(variant)));
            parts.push(format!("\"scalar\": {}", q(generic_inner(spelling))));
            // The mixed variant's value is in its wide scalar, not the
            // field's; the generators type it from this.
            if let Some((_, wide)) = layout.mixed_euler_angle_fields.iter().find(|(f, _)| f == fname) {
                parts.push(format!("\"wide\": {}", q(wide)));
            }
            parts.push("\"params\": 3".into());
        } else {
            parts.push("\"kind\": \"param\"".into());
            parts.push(format!("\"of\": {}", q(generic_inner(spelling))));
            parts.push(format!("\"params\": {}", sft.map(sft_size).unwrap_or(0)));
        }
    } else if let Some((_, target)) = layout.ref_paths.iter().find(|(n, _)| n == fname) {
        parts.push("\"kind\": \"ref\"".into());
        parts.push(format!("\"of\": {}", q(generic_inner(bare))));
        parts.push(format!("\"target\": {}", q(target)));
    } else if layout.collection_fields.iter().any(|f| f == fname) {
        let container = if head_last == "Deque" { "deque" }
            else if head_last == "Arena" { "arena" }
            else { "vec" };
        let elem = match sft {
            Some(SymFieldType::Struct(e)) => e.clone(),
            _ => generic_inner(bare).to_string(),
        };
        parts.push("\"kind\": \"collection\"".into());
        parts.push(format!("\"container\": {}", q(container)));
        parts.push(format!("\"of\": {}", q(&elem)));
        parts.push(format!("\"spelled\": {}", q(spelled)));
        if let Some(SymFieldType::Struct(e)) = sft {
            held = Some(e);
        }
    } else {
        match sft {
            Some(SymFieldType::OptionalStruct(inner)) => {
                if registry_lookup(inner).is_some_and(|l| !l.fields.is_empty()) {
                    parts.push("\"kind\": \"optional\"".into());
                    parts.push(format!("\"of\": {}", q(inner)));
                    held = Some(inner);
                } else {
                    parts.push("\"kind\": \"opaque\"".into());
                    parts.push(format!("\"of\": {}", q(spelling)));
                }
            }
            Some(SymFieldType::Struct(inner)) => {
                match registry_lookup(inner) {
                    Some(l) if l.component => {
                        parts.push("\"kind\": \"component\"".into());
                        parts.push(format!("\"of\": {}", q(inner)));
                        held = Some(inner);
                        // The registry name omits the type argument. Two fields
                        // of the same built-in can have different precisions.
                        let scalar = generic_inner(bare);
                        let scalar = scalar.rsplit("::").next().unwrap_or(scalar);
                        if l.spelled_types.is_empty() && matches!(scalar, "f32" | "f64" | "df32") {
                            parts.push(format!("\"scalar\": {}", q(scalar)));
                        }
                    }
                    Some(l) if !l.fields.is_empty() => {
                        parts.push("\"kind\": \"struct\"".into());
                        parts.push(format!("\"of\": {}", q(inner)));
                        held = Some(inner);
                    }
                    _ if is_data_name(inner) => {
                        parts.push("\"kind\": \"data\"".into());
                        parts.push(format!("\"of\": {}", q(spelling)));
                    }
                    _ => {
                        parts.push("\"kind\": \"opaque\"".into());
                        parts.push(format!("\"of\": {}", q(spelling)));
                    }
                }
            }
            Some(SymFieldType::Scalar) | Some(SymFieldType::Vec2) | Some(SymFieldType::Vec3)
            | Some(SymFieldType::Mat2) | Some(SymFieldType::Mat3) | Some(SymFieldType::Quat)
            | Some(SymFieldType::VecN(_)) | Some(SymFieldType::MatN(_, _)) => {
                parts.push("\"kind\": \"data\"".into());
                parts.push(format!("\"of\": {}", q(spelling)));
            }
            _ => {
                parts.push("\"kind\": \"skip\"".into());
                parts.push(format!("\"of\": {}", q(spelling)));
            }
        }
    }
    if let Some(scalar) = held.and_then(|of| other_precision(layout, fname, of, precision)) {
        parts.push(format!("\"scalar\": {}", q(&scalar)));
    }
    if layout.symbolic_fields.iter().any(|(n, _)| n == fname) {
        parts.push("\"symbolic\": true".into());
    }
    parts.join(", ")
}

pub(crate) fn build_json(
    root: &str,
    precision: &str,
    jacobian: bool,
    serde: bool,
    reachable_sorted: &[String],
) -> String {
    let mut out = String::new();
    out.push_str("{\n");
    out.push_str("  \"schema\": 1,\n");
    out.push_str(&format!("  \"root\": {},\n", q(root)));
    out.push_str(&format!("  \"precision\": {},\n", q(precision)));
    out.push_str(&format!("  \"jacobian\": {},\n", jacobian));
    out.push_str(&format!("  \"serde\": {},\n", serde));
    out.push_str("  \"types\": {\n");

    let mut type_entries: Vec<String> = Vec::new();
    for tn in reachable_sorted {
        let Some(layout) = registry_lookup(tn) else { continue };
        if layout.fields.is_empty() && layout.spelled_types.is_empty() { continue; }
        let role = if tn == root { "root" }
            else if layout.component { "component" }
            else { "entity" };
        let mut e = String::new();
        e.push_str(&format!("    {}: {{\n", q(tn)));
        e.push_str(&format!("      \"role\": {},\n", q(role)));
        e.push_str(&format!("      \"param_count\": {},\n", registry_param_total(tn)));
        if layout.scalar_generic.is_some() {
            e.push_str("      \"generic\": true,\n");
        }
        if let Some(sb) = &layout.self_block_field {
            e.push_str(&format!("      \"self_block\": {},\n", q(sb)));
        }
        if layout.spelled_types.is_empty() {
            // Built-in component (TransformParam etc.): registered from
            // arael's own source, no field spellings. The generator
            // special-cases these by name.
            e.push_str("      \"builtin\": true,\n");
            e.push_str("      \"fields\": []\n");
        } else {
            e.push_str("      \"fields\": [\n");
            // Every type name canonical, a generic struct's at the root's
            // precision. A collection of a non-generic struct keeps its
            // source spelling beside it.
            let rows: Vec<String> = layout.spelled_types.iter()
                .map(|(fname, sp)| {
                    let (canon, spelled) = match &layout.scalar_generic {
                        Some(g) => {
                            let c = concretize(sp, g, precision);
                            (c.clone(), c)
                        }
                        None => (canonical(sp), sp.clone()),
                    };
                    format!("        {{{}}}", field_kind(&layout, fname, &canon, &spelled, precision))
                })
                .collect();
            e.push_str(&rows.join(",\n"));
            e.push_str("\n      ]\n");
        }
        e.push_str("    }");
        type_entries.push(e);
    }
    out.push_str(&type_entries.join(",\n"));
    out.push_str("\n  },\n");

    out.push_str("  \"constraints\": [\n");
    let rows: Vec<String> = crate::registry_constraints().iter()
        .filter(|sc| reachable_sorted.iter().any(|t| *t == sc.struct_name))
        .map(|sc| format!(
            "    {{\"on\": {}, \"label\": {}, \"file\": {}, \"line\": {}}}",
            q(&sc.struct_name), q(&sc.label_hint), q(&sc.attr_file), sc.attr_line))
        .collect();
    out.push_str(&rows.join(",\n"));
    out.push_str("\n  ]\n");
    out.push_str("}\n");
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::registry_store;

    fn store(name: &str, l: SymLayout) {
        registry_store(name, l, None).unwrap();
    }

    #[test]
    fn generic_entities_are_spelled_at_the_root_precision() {
        store("ScgPt", SymLayout {
            fields: vec![
                ("p".into(), SymFieldType::Vec2),
                ("hb".into(), SymFieldType::Skip),
            ],
            param_fields: vec!["p".into()],
            self_block_field: Some("hb".into()),
            scalar_generic: Some("T".into()),
            spelled_types: vec![
                ("p".into(), "Param<vect2<T>>".into()),
                ("hb".into(), "SelfBlock<ScgPt<T>, T>".into()),
            ],
            ..Default::default()
        });
        store("ScgWorld", SymLayout {
            fields: vec![("pts".into(), SymFieldType::Struct("ScgPt".into()))],
            collection_fields: vec!["pts".into()],
            is_root: true,
            spelled_types: vec![("pts".into(), "refs::Vec<ScgPt<f32>>".into())],
            ..Default::default()
        });

        // Wrappers keep the float, entities drop it, math types take
        // the suffix, and only the parameter itself is replaced.
        assert_eq!(concretize("Param<vect2<T>>", "T", "f32"), "Param<vect2f>");
        assert_eq!(concretize("Param<T>", "T", "f64"), "Param<f64>");
        assert_eq!(concretize("QuaternionParam<T>", "T", "f32"), "QuaternionParam<f32>");
        assert_eq!(concretize("Ref<ScgPt<T>>", "T", "f32"), "Ref<ScgPt>");
        assert_eq!(concretize("std::vec::Vec<ScgPt<T>>", "T", "f32"), "std::vec::Vec<ScgPt>");
        assert_eq!(concretize("CrossBlock<ScgPt<T>, ScgPt<T>, T>", "T", "f32"),
            "CrossBlock<ScgPt, ScgPt, f32>");
        assert_eq!(concretize("SelfBlock<ScgPt<T>, T>", "T", "f64"), "SelfBlock<ScgPt, f64>");
        assert_eq!(concretize("matrix3<T>", "T", "f32"), "matrix3f");
        assert_eq!(concretize("Param<TT>", "T", "f32"), "Param<TT>");

        let json = build_json("ScgWorld", "f32", false, false,
            &["ScgPt".to_string(), "ScgWorld".to_string()]);
        assert!(json.contains("\"of\": \"vect2f\""), "{json}");
        assert!(json.contains("\"kind\": \"self_block\", \"scalar\": \"f32\""), "{json}");
        assert!(!json.contains("<T>"), "{json}");
        assert!(json.contains("\"ScgPt\": {\n      \"role\": \"entity\",\n      \"param_count\": 2,\n      \"generic\": true,"), "{json}");
        assert!(!json.contains("\"ScgWorld\": {\n      \"role\": \"root\",\n      \"param_count\": 0,\n      \"generic\""), "{json}");
    }

    #[test]
    fn builtin_components_keep_their_field_precision() {
        let fields = [
            ("pose", "TransformParam", "arael::transform::TransformParam<T>"),
            ("scaled", "ScaledTransformParam", "ScaledTransformParam<T>"),
            ("dir", "UnitVecParam", "UnitVecParam<T>"),
            ("heading", "AngleParam", "AngleParam<T>"),
            ("wide", "TransformParam", "TransformParam<f64>"),
            ("single", "TransformParam", "TransformParam<f32>"),
            ("two_f32", "UnitVecParam", "UnitVecParam<df32>"),
            ("by_path", "AngleParam", "AngleParam<arael::df32>"),
        ];
        store("ScbPose", SymLayout {
            scalar_generic: Some("T".into()),
            fields: fields.iter().map(|&(n, ty, _)| (n.into(), SymFieldType::Struct(ty.into()))).collect(),
            spelled_types: fields.iter().map(|&(n, _, sp)| (n.into(), sp.into())).collect(),
            ..Default::default()
        });
        for precision in ["f32", "f64"] {
            let json = build_json("ScbWorld", precision, false, false, &["ScbPose".into()]);
            for (name, ty, _) in fields {
                let scalar = match name { "wide" => "f64", "single" => "f32", "two_f32" | "by_path" => "df32", _ => precision };
                let row = format!(r#""name": "{name}", "kind": "component", "of": "{ty}", "scalar": "{scalar}""#);
                assert!(json.contains(&row), "{json}");
            }
        }
    }

    #[test]
    fn a_struct_at_another_precision_than_the_root_carries_it() {
        store("ScoInfo", SymLayout {
            fields: vec![("v".into(), SymFieldType::Vec3)],
            scalar_generic: Some("T".into()),
            scalar_default: Some("f64".into()),
            spelled_types: vec![("v".into(), "vect3<T>".into())],
            ..Default::default()
        });
        // (field, spelling, explicit float, scalar in an f32 root, in an f64 root)
        let fields = [
            ("own", "ScoInfo<T>", None, None, None),
            ("wide", "ScoInfo<f64>", Some("f64"), Some("f64"), None),
            ("narrow", "m::ScoInfo<f32>", Some("f32"), None, Some("f32")),
            ("bare", "ScoInfo", None, Some("f64"), None),
        ];
        let info = || SymFieldType::Struct("ScoInfo".into());
        store("ScoPose", SymLayout {
            scalar_generic: Some("T".into()),
            fields: fields.iter().map(|f| (f.0.into(), info())).chain([
                ("some".into(), SymFieldType::OptionalStruct("ScoInfo".into())),
                ("list".into(), info()),
            ]).collect(),
            collection_fields: vec!["list".into()],
            inst_precisions: fields.iter().filter_map(|f| Some((f.0.into(), "ScoInfo".into(), f.2?.into()))).chain([
                ("some".into(), "ScoInfo".into(), "f64".into()),
                ("list".into(), "ScoInfo".into(), "f64".into()),
            ]).collect(),
            spelled_types: fields.iter().map(|f| (f.0.into(), f.1.into())).chain([
                ("some".into(), "Option<ScoInfo<f64>>".into()),
                ("list".into(), "refs::Vec<ScoInfo<f64>>".into()),
            ]).collect(),
            ..Default::default()
        });
        for precision in ["f32", "f64"] {
            let json = build_json("ScoWorld", precision, false, false, &["ScoPose".into()]);
            let other = |scalar: Option<&str>| scalar.map(|s| format!(r#", "scalar": "{s}""#)).unwrap_or_default();
            for (name, _, _, in_f32, in_f64) in fields {
                let scalar = other(if precision == "f32" { in_f32 } else { in_f64 });
                let row = format!(r#"{{"name": "{name}", "kind": "struct", "of": "ScoInfo"{scalar}}}"#);
                assert!(json.contains(&row), "{row}\n{json}");
            }
            let scalar = other((precision == "f32").then_some("f64"));
            for row in [
                format!(r#"{{"name": "some", "kind": "optional", "of": "ScoInfo"{scalar}}}"#),
                format!(r#""of": "ScoInfo", "spelled": "refs::Vec<ScoInfo>"{scalar}}}"#),
            ] {
                assert!(json.contains(&row), "{row}\n{json}");
            }
        }
    }

    // A non-generic struct naming a generic entity at a precision reads as
    // a generic struct does at the root's: the ref's target and the cross
    // block's sides carry no argument, a math type takes its suffix. The
    // collection's `spelled` stays the source spelling.
    #[test]
    fn a_non_generic_struct_names_a_generic_entity_without_its_argument() {
        store("ScnPose", SymLayout {
            fields: vec![
                ("pos".into(), SymFieldType::Vec3),
                ("hb".into(), SymFieldType::Skip),
            ],
            param_fields: vec!["pos".into()],
            self_block_field: Some("hb".into()),
            scalar_generic: Some("T".into()),
            spelled_types: vec![
                ("pos".into(), "Param<vect3<T>>".into()),
                ("hb".into(), "SelfBlock<ScnPose<T>, T>".into()),
            ],
            ..Default::default()
        });
        store("ScnTie", SymLayout {
            fields: vec![
                ("a".into(), SymFieldType::Skip),
                ("b".into(), SymFieldType::Skip),
                ("at".into(), SymFieldType::Vec3),
                ("off".into(), SymFieldType::Vec2),
                ("hb".into(), SymFieldType::Skip),
            ],
            param_fields: vec!["off".into()],
            ref_paths: vec![("a".into(), "root.poses".into()), ("b".into(), "root.poses".into())],
            spelled_types: vec![
                ("a".into(), "Ref<ScnPose<f64>>".into()),
                ("b".into(), "Option<Ref<ScnPose<f64>>>".into()),
                ("at".into(), "vect3<f64>".into()),
                ("off".into(), "Param<arael::vect::vect2<f64>>".into()),
                ("hb".into(), "CrossBlock<ScnPose<f64>, ScnPose<f64>, f64>".into()),
            ],
            ..Default::default()
        });
        store("ScnWorld", SymLayout {
            fields: vec![
                ("poses".into(), SymFieldType::Struct("ScnPose".into())),
                ("ties".into(), SymFieldType::Struct("ScnTie".into())),
            ],
            collection_fields: vec!["poses".into(), "ties".into()],
            is_root: true,
            spelled_types: vec![
                ("poses".into(), "refs::Vec<ScnPose<f64>>".into()),
                ("ties".into(), "std::vec::Vec<ScnTie>".into()),
            ],
            ..Default::default()
        });

        assert_eq!(canonical("Ref<ScnPose<f64>>"), "Ref<ScnPose>");
        assert_eq!(canonical("CrossBlock<ScnPose<f32>, ScnPose<f32>, f32>"), "CrossBlock<ScnPose, ScnPose, f32>");
        assert_eq!(canonical("Param<vect3<f32>>"), "Param<vect3f>");
        assert_eq!(canonical("quatern<f64>"), "quaternd");
        // a wrapper keeps its float, and so does a name that only ends
        // like a math type or is no entity
        assert_eq!(canonical("Param<f64>"), "Param<f64>");
        assert_eq!(canonical("myvect3<f64>"), "myvect3<f64>");
        assert_eq!(canonical("Unknown<f64>"), "Unknown<f64>");

        let json = build_json("ScnWorld", "f64", false, false,
            &["ScnPose".to_string(), "ScnTie".to_string(), "ScnWorld".to_string()]);
        assert!(json.contains(
            "{\"name\": \"a\", \"kind\": \"ref\", \"of\": \"ScnPose\", \"target\": \"root.poses\"}"), "{json}");
        assert!(json.contains(
            "{\"name\": \"b\", \"kind\": \"ref\", \"of\": \"ScnPose\", \"target\": \"root.poses\"}"), "{json}");
        assert!(json.contains("{\"name\": \"at\", \"kind\": \"data\", \"of\": \"vect3d\"}"), "{json}");
        assert!(json.contains(
            "{\"name\": \"off\", \"kind\": \"param\", \"of\": \"arael::vect::vect2d\", \"params\": 2}"), "{json}");
        assert!(json.contains(
            "{\"name\": \"hb\", \"kind\": \"cross_block\", \"a\": \"ScnPose\", \"b\": \"ScnPose\", \"scalar\": \"f64\"}"),
            "{json}");
        assert!(json.contains(
            "{\"name\": \"poses\", \"kind\": \"collection\", \"container\": \"vec\", \
             \"of\": \"ScnPose\", \"spelled\": \"refs::Vec<ScnPose<f64>>\"}"), "{json}");
        assert_eq!(json.matches("ScnPose<f64>").count(), 1, "only the collection's source spelling keeps the argument: {json}");
    }

    #[test]
    fn sidecar_json_for_a_hand_built_model() {
        // Distinct "Scj" prefix: the registry is process-global across
        // unit tests.
        store("ScjPose", SymLayout {
            fields: vec![
                ("pos".into(), SymFieldType::Vec3),
                ("stamp".into(), SymFieldType::Scalar),
                ("note".into(), SymFieldType::Struct("String".into())),
                ("hb".into(), SymFieldType::Skip),
            ],
            param_fields: vec!["pos".into()],
            self_block_field: Some("hb".into()),
            spelled_types: vec![
                ("pos".into(), "Param<vect3f>".into()),
                ("stamp".into(), "f64".into()),
                ("note".into(), "String".into()),
                ("hb".into(), "SelfBlock<ScjPose, f32>".into()),
            ],
            ..Default::default()
        });
        store("ScjWorld", SymLayout {
            fields: vec![("poses".into(), SymFieldType::Struct("ScjPose".into()))],
            collection_fields: vec!["poses".into()],
            is_root: true,
            spelled_types: vec![("poses".into(), "refs::Vec<ScjPose>".into())],
            ..Default::default()
        });

        let json = build_json("ScjWorld", "f32", false, false,
            &["ScjPose".to_string(), "ScjWorld".to_string()]);

        assert!(json.contains("\"schema\": 1"), "{json}");
        assert!(json.contains("\"root\": \"ScjWorld\""), "{json}");
        assert!(json.contains("\"precision\": \"f32\""), "{json}");
        assert!(json.contains("\"jacobian\": false"), "{json}");
        assert!(json.contains("\"serde\": false"), "{json}");
        assert!(json.contains(
            "{\"name\": \"pos\", \"kind\": \"param\", \"of\": \"vect3f\", \"params\": 3}"),
            "{json}");
        assert!(json.contains(
            "{\"name\": \"stamp\", \"kind\": \"data\", \"of\": \"f64\"}"), "{json}");
        assert!(json.contains(
            "{\"name\": \"note\", \"kind\": \"opaque\", \"of\": \"String\"}"), "{json}");
        assert!(json.contains(
            "{\"name\": \"hb\", \"kind\": \"self_block\", \"scalar\": \"f32\"}"), "{json}");
        assert!(json.contains(
            "{\"name\": \"poses\", \"kind\": \"collection\", \"container\": \"vec\", \
             \"of\": \"ScjPose\", \"spelled\": \"refs::Vec<ScjPose>\"}"), "{json}");
        assert!(json.contains("\"self_block\": \"hb\""), "{json}");
        assert!(json.contains("\"role\": \"root\""), "{json}");
        // Valid-enough JSON: braces balance.
        assert_eq!(json.matches('{').count(), json.matches('}').count(), "{json}");
    }

    #[test]
    fn sidecar_kinds_for_refs_euler_option_and_components() {
        store("ScjOff", SymLayout {
            fields: vec![
                ("ref_c".into(), SymFieldType::Scalar),
                ("d".into(), SymFieldType::Scalar),
                ("c".into(), SymFieldType::Scalar),
            ],
            param_fields: vec!["d".into()],
            component: true,
            symbolic_fields: vec![("c".into(), "ref_c + d".into())],
            spelled_types: vec![
                ("ref_c".into(), "f64".into()),
                ("d".into(), "Param<f64>".into()),
                ("c".into(), "f64".into()),
            ],
            ..Default::default()
        });
        store("ScjGps", SymLayout {
            fields: vec![("m".into(), SymFieldType::Vec3)],
            spelled_types: vec![("m".into(), "vect3d".into())],
            ..Default::default()
        });
        store("ScjNode", SymLayout {
            fields: vec![
                ("ea".into(), SymFieldType::Vec3),
                ("off".into(), SymFieldType::Struct("ScjOff".into())),
                ("gps".into(), SymFieldType::OptionalStruct("ScjGps".into())),
                ("hb".into(), SymFieldType::Skip),
            ],
            param_fields: vec!["ea".into()],
            euler_angle_fields: vec!["ea".into()],
            self_block_field: Some("hb".into()),
            spelled_types: vec![
                ("ea".into(), "SimpleEulerAngleParam<f64>".into()),
                ("off".into(), "ScjOff".into()),
                ("gps".into(), "Option<ScjGps>".into()),
                ("hb".into(), "SelfBlock<ScjNode>".into()),
            ],
            ..Default::default()
        });
        store("ScjTie", SymLayout {
            fields: vec![
                ("a".into(), SymFieldType::Struct("ScjNode".into())),
                ("d".into(), SymFieldType::Scalar),
                ("hb".into(), SymFieldType::Skip),
            ],
            ref_paths: vec![("a".into(), "root.nodes".into())],
            spelled_types: vec![
                ("a".into(), "Ref<ScjNode>".into()),
                ("d".into(), "f64".into()),
                ("hb".into(), "CrossBlock<ScjNode, ScjNode>".into()),
            ],
            ..Default::default()
        });

        let json = build_json("ScjNode", "f64", true, true,
            &["ScjGps".into(), "ScjNode".into(), "ScjOff".into(), "ScjTie".into()]);

        assert!(json.contains("\"jacobian\": true"), "{json}");
        assert!(json.contains("\"serde\": true"), "{json}");

        assert!(json.contains(
            "{\"name\": \"ea\", \"kind\": \"euler_param\", \"variant\": \"simple\", \
             \"scalar\": \"f64\", \"params\": 3}"), "{json}");
        assert!(json.contains(
            "{\"name\": \"off\", \"kind\": \"component\", \"of\": \"ScjOff\"}"), "{json}");
        assert!(json.contains(
            "{\"name\": \"gps\", \"kind\": \"optional\", \"of\": \"ScjGps\"}"), "{json}");
        assert!(json.contains(
            "{\"name\": \"a\", \"kind\": \"ref\", \"of\": \"ScjNode\", \
             \"target\": \"root.nodes\"}"), "{json}");
        assert!(json.contains(
            "{\"name\": \"hb\", \"kind\": \"cross_block\", \"a\": \"ScjNode\", \
             \"b\": \"ScjNode\", \"scalar\": \"f64\"}"), "{json}");
        assert!(json.contains(
            "{\"name\": \"c\", \"kind\": \"data\", \"of\": \"f64\", \"symbolic\": true}"),
            "{json}");
        assert!(json.contains("\"role\": \"component\""), "{json}");
    }
}
