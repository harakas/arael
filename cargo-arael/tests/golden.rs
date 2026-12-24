// Golden-file tests: a fixed sidecar JSON in, byte-exact emitter
// output out. The golden files are the cxx-tests fixture's committed
// artifacts, so this pins the generator without needing a model build.
// Regenerate after intentional emitter changes:
//   cp cxx-tests/model/capi/src/lib.rs cargo-arael/tests/golden/fit_ffi.rs
//   cp cxx-tests/model/python/cxx_fit/fit.py cargo-arael/tests/golden/fit.py
//   cp cxx-tests/model/python/cxx_fit/_fit_ffi.py cargo-arael/tests/golden/fit_ffi.py
//   cp cxx-tests/model/cxx/include/fit.hpp cargo-arael/tests/golden/fit.hpp
//   cp cxx-tests/model/wasm/src/lib.rs cargo-arael/tests/golden/fit_wasm.rs
// (after `cargo arael export` in cxx-tests/model), and when the fixture
// model itself changed, its sidecar too:
//   cp cxx-tests/model/target/arael-sidecar/Fit.json cargo-arael/tests/golden/fit.json

use cargo_arael::{emit_ffi, emit_hpp, emit_py, emit_wasm, ir::Model};

fn model() -> Model {
    Model::parse(include_str!("golden/fit.json")).unwrap()
}

#[test]
fn wasm_matches_golden() {
    let got = emit_wasm::emit(&[&model()], "cxx_fit").unwrap();
    let want = include_str!("golden/fit_wasm.rs");
    assert!(got == want,
        "wasm emitter drifted from golden (see file header for regeneration)");
}

#[test]
fn ffi_shim_matches_golden() {
    let got = emit_ffi::emit(&model(), "cxx_fit").unwrap();
    let want = include_str!("golden/fit_ffi.rs");
    assert!(got == want,
        "ffi emitter drifted from golden (see file header for regeneration)");
}

#[test]
fn hpp_matches_golden() {
    let got = emit_hpp::emit(&model(), "cxx_fit").unwrap();
    let want = include_str!("golden/fit.hpp");
    assert!(got == want,
        "hpp emitter drifted from golden (see file header for regeneration)");
}

#[test]
fn py_matches_golden() {
    let (ffi, api) = emit_py::emit(&model(), "cxx_fit_capi").unwrap();
    assert!(ffi == include_str!("golden/fit_ffi.py"),
        "python ffi emitter drifted from golden (see file header for regeneration)");
    assert!(api == include_str!("golden/fit.py"),
        "python api emitter drifted from golden (see file header for regeneration)");
}

#[test]
fn generic_entities_are_instantiated_at_the_root_precision() {
    // The cxx-mr fixture's f32 root over a generic `Cell<T>`: the
    // sidecar spells the entity concretely and marks it generic; the
    // shim imports it as an alias at the root's precision, and the
    // header reads it at that precision. Regenerate the fixture after
    // intentional changes:
    //   cp cxx-tests/mr/target/arael-sidecar/Decay.json cargo-arael/tests/golden/mr_decay.json
    let m = Model::parse(include_str!("golden/mr_decay.json")).unwrap();
    assert!(m.types["Cell"].generic);
    assert!(!m.types["Decay"].generic);
    assert_eq!(m.types["Cell"].fields[0].of.as_deref(), Some("f32"));

    let shim = emit_ffi::emit(&m, "cxx_mr").unwrap();
    assert!(shim.contains("type Cell = cxx_mr::Cell<f32>;"), "{shim}");
    assert!(!shim.contains("use cxx_mr::{Cell"), "{shim}");
    assert!(shim.contains("use cxx_mr::{Decay, Tie};"), "{shim}");

    let hpp = emit_hpp::emit(&m, "cxx_mr").unwrap();
    assert!(hpp.contains("float v() const"), "{hpp}");
}

#[test]
fn a_non_generic_entity_names_a_generic_one_by_its_handle() {
    // The cxx-mr fixture's `Tie` is not generic and names `Cell<f32>`: in
    // two refs, in a cross block and beside a `vect2<f32>`. The sidecar
    // carries the entity without its argument and the math type by its
    // suffixed name, so every interface names the handle `CellRef`.
    let m = Model::parse(include_str!("golden/mr_decay.json")).unwrap();
    let tie = &m.types["Tie"];
    assert!(!tie.generic);
    let field = |n: &str| tie.fields.iter().find(|f| f.name == n).unwrap();
    assert_eq!(field("a").of.as_deref(), Some("Cell"));
    assert_eq!(field("at").of.as_deref(), Some("vect2f"));
    assert_eq!((field("hb").a.as_deref(), field("hb").b.as_deref()), (Some("Cell"), Some("Cell")));

    let hpp = emit_hpp::emit(&m, "cxx_mr").unwrap();
    assert!(hpp.contains("CellRef a() const"), "{hpp}");
    assert!(hpp.contains("void set_b(CellRef r)"), "{hpp}");
    assert!(hpp.contains("vect2f at() const"), "{hpp}");
    assert!(!hpp.contains("Cell<f32>"), "{hpp}");

    let (_, py) = emit_py::emit(&m, "cxx_mr_capi").unwrap();
    assert!(py.contains("return CellRef(_f.decay_tie_a(self._p))"), "{py}");
    assert!(!py.contains("Cell<f32>"), "{py}");
}

#[test]
fn builtin_component_precision_reaches_accessors_and_columns() {
    let mut m = model();
    for owner in ["Frame", "Pose"] {
        for f in &mut m.types.get_mut(owner).unwrap().fields {
            if f.kind == "component" {
                f.scalar = Some("f32".into());
            }
        }
    }
    let shim = emit_ffi::emit(&m, "cxx_fit").unwrap();
    assert!(shim.contains("fit_frame_pose_translation(p: *const Frame) -> CVec3F32"));
    assert!(shim.contains("fit_frame_pose_rotation(p: *const Frame) -> CQuatF32"));
    assert!(shim.contains("fit_frame_st_scale(p: *const Frame) -> f32"));
    assert!(shim.contains("fit_frame_dir_unit(p: *const Frame) -> CVec3F32"));
    assert!(shim.contains("fit_pose_heading_angle(p: *const Pose) -> f32"));

    let hpp = emit_hpp::emit(&m, "cxx_fit").unwrap();
    assert!(hpp.contains("TransformParamView<ffi::Frame, float> pose()"));
    assert!(hpp.contains("get_pose_translation(uint32_t start, vect3f* out"));
    let (ffi, py) = emit_py::emit(&m, "cxx_fit_capi").unwrap();
    assert!(ffi.contains(r#""fit_frame_pose_rotation", [ctypes.c_void_p], _m.quaternf"#));
    assert!(py.contains(r#"ScaledTransformParamView(self, "st", _tf.scaled_transform3f)"#));
    let wasm = emit_wasm::emit(&[&m], "cxx_fit").unwrap();
    // JS numbers and arrays stay f64. The conversions follow the field.
    assert!(wasm.contains("self.with(|e| e.heading.angle.value as f64)"));
    assert!(wasm.contains("e.st.scale = c[0] as f32;"));
}

#[test]
fn builtin_component_types_do_not_block_class_order() {
    // Builtin components (TransformParam, UnitVecParam, ...) appear in
    // the sidecar's type table but are inlined as methods, never
    // emitted as classes; the children-first ordering must not wait
    // for them.
    let mut v: serde_json::Value =
        serde_json::from_str(include_str!("golden/fit.json")).unwrap();
    v["types"]["TransformParamF"] = serde_json::json!({
        "role": "component", "param_count": 6, "builtin": true, "fields": []
    });
    v["types"]["Pose"]["fields"].as_array_mut().unwrap().insert(0,
        serde_json::json!({"name": "r2w", "kind": "component", "of": "TransformParamF"}));
    let m = Model::parse(&v.to_string()).unwrap();
    let hpp = emit_hpp::emit(&m, "cxx_fit").expect("builtin component must not deadlock the topo order");
    assert!(hpp.contains("vect3f r2w_translation() const"));
}

/// The golden sidecar with one extra entity type of `n` f64 data fields
/// (`f0`..) in a `std::vec::Vec` on the root.
fn with_wide_type(n: usize, extra: &[(&str, &str)]) -> Model {
    let mut v: serde_json::Value =
        serde_json::from_str(include_str!("golden/fit.json")).unwrap();
    let mut fields: Vec<serde_json::Value> = (0..n)
        .map(|i| serde_json::json!({"name": format!("f{i}"), "kind": "data", "of": "f64"}))
        .collect();
    for (name, of) in extra {
        fields.push(serde_json::json!({"name": name, "kind": "data", "of": of}));
    }
    v["types"]["Wide"] = serde_json::json!({
        "role": "entity", "param_count": 0, "fields": fields
    });
    v["types"]["Fit"]["fields"].as_array_mut().unwrap().push(serde_json::json!({
        "name": "wides", "kind": "collection", "of": "Wide",
        "container": "vec", "spelled": "std::vec::Vec<Wide>"
    }));
    Model::parse(&v.to_string()).unwrap()
}

#[test]
fn more_than_64_leaves_take_a_second_mask_word() {
    // 70 leaves: leaf 64 sits in mask word 1, bit 0, at slot 2 + 64.
    let m = with_wide_type(70, &[]);
    let ffi = emit_ffi::emit(&m, "cxx_fit").unwrap();
    assert!(ffi.contains("assign_slots_wide(e: &mut Wide, s: *const u64)"));
    assert!(ffi.contains("if *s.add(1) & (1u64 << 0) != 0 {\n        e.f64 = f64::from_bits(*s.add(66));"),
        "leaf 64 must read mask word 1 and slot 66");
    assert!(ffi.contains("assign_slots_wide(&mut e, slots.add(i * 72))"),
        "record = 2 mask words + 70 slots");
    let (_, api) = emit_py::emit(&m, "cxx_fit_capi").unwrap();
    assert!(api.contains(&format!("_wide_rec = struct.Struct(\"=QQ{}\")", "d".repeat(70))));
    assert!(api.contains("(m >> 0) & 0xFFFFFFFFFFFFFFFF, (m >> 64) & 0xFFFFFFFFFFFFFFFF"));
    assert!(api.contains("else: m |= 1 << 69\n"));
}

#[test]
fn a_field_named_index_keeps_its_name() {
    // The wrapper's `.index` accessor steps aside; `.ref` stays.
    let m = with_wide_type(1, &[("index", "u32")]);
    let (_, api) = emit_py::emit(&m, "cxx_fit_capi").unwrap();
    let cls = api.split("class Wide:").nth(1).unwrap()
        .split("\nclass ").next().unwrap();
    assert!(cls.contains("    def ref(self):"));
    assert!(!cls.contains("    def index(self):\n        \"\"\"The index this wrapper"));
    assert!(cls.contains("# field `index` takes the name the index accessor would have"));
    assert!(cls.contains("    def index(self, v):"), "the field's own setter is still there");
}

#[test]
fn an_export_names_every_field_it_cannot_represent() {
    let export = |json: &serde_json::Value| {
        let m = Model::parse(&json.to_string()).unwrap();
        cargo_arael::export::generate(&[&m], "cxx-mr", "{ path = \"..\" }", None).map(|_| ())
    };
    let mut v: serde_json::Value = serde_json::from_str(include_str!("golden/mr_decay.json")).unwrap();
    let types = v["types"].as_object_mut().unwrap();
    types.insert("TransformParam".into(), serde_json::json!(
        {"role": "component", "param_count": 6, "builtin": true, "fields": []}));
    types.insert("Info".into(), serde_json::json!(
        {"role": "entity", "param_count": 0, "generic": true, "fields": [{"name": "v", "kind": "data", "of": "vect3f"}]}));
    // What each of these stands beside has a form and is not named.
    let good = [
        serde_json::json!({"name": "pose", "kind": "component", "of": "TransformParam", "scalar": "f64"}),
        serde_json::json!({"name": "info", "kind": "struct", "of": "Info"}),
        serde_json::json!({"name": "some_info", "kind": "optional", "of": "Info"}),
        serde_json::json!({"name": "note", "kind": "opaque", "of": "String"}),
    ];
    v["types"]["Cell"]["fields"].as_array_mut().unwrap().extend(good);
    export(&v).unwrap();

    let bad = [
        (serde_json::json!({"name": "a", "kind": "optional", "of": "TransformParam"}),
            "the built-in `TransformParam` in an `Option`; put it in a struct"),
        (serde_json::json!({"name": "b", "kind": "struct", "of": "Info", "scalar": "f64"}),
            "the generic `Info` at f64 in an f32 root"),
        (serde_json::json!({"name": "c", "kind": "optional", "of": "Info", "scalar": "f64"}),
            "the generic `Info` at f64 in an f32 root"),
        (serde_json::json!({"name": "d", "kind": "collection", "container": "vec", "of": "Info", "spelled": "refs::Vec<Info>", "scalar": "f64"}),
            "the generic `Info` at f64 in an f32 root"),
        (serde_json::json!({"name": "e", "kind": "collection", "container": "vec", "of": "f32", "spelled": "Vec<f32>"}),
            "a collection of `f32`"),
        (serde_json::json!({"name": "f", "kind": "data", "of": "usize"}), "a value of type `usize`"),
        (serde_json::json!({"name": "g", "kind": "param", "of": "arael::vect::vect3f", "params": 3}),
            "the type is written `arael::vect::vect3f`; import it and write `vect3f`"),
        (serde_json::json!({"name": "h", "kind": "euler_param", "variant": "mixed", "scalar": "f32", "wide": "df32", "params": 3}),
            "a MixedEulerAngleParam with the wide scalar `df32`"),
        (serde_json::json!({"name": "i", "kind": "component", "of": "TransformParam", "scalar": "df32"}),
            "the built-in `TransformParam` at df32; use f32 or f64"),
        (serde_json::json!({"name": "j", "kind": "euler_param", "variant": "rotvec", "scalar": "arael::df32", "params": 3}),
            "a rotation parameter at df32; use f32 or f64"),
        (serde_json::json!({"name": "k", "kind": "param", "of": "df32", "params": 1}), "a value of type `df32`"),
        (serde_json::json!({"name": "l", "kind": "data", "of": "vect3<df32>"}), "a value of type `vect3<df32>`"),
        (serde_json::json!({"name": "m", "kind": "param", "of": "vect<df32, 4>", "params": 4}), "a value of type `vect<df32, 4>`"),
    ];
    let fields = v["types"]["Cell"]["fields"].as_array_mut().unwrap();
    fields.extend(bad.iter().map(|(f, _)| f.clone()));
    let e = export(&v).unwrap_err();
    assert!(e.starts_with("`Decay` cannot be exported:\n"), "{e}");
    assert_eq!(e.lines().count(), 1 + bad.len(), "{e}");
    for (f, why) in &bad {
        assert!(e.contains(&format!("\n  `Cell.{}`: {why}", f["name"].as_str().unwrap())), "{e}");
    }
}

#[test]
fn unsupported_kinds_error_loudly() {
    let mut m = model();
    let t = m.types.get_mut("N").unwrap();
    t.fields[0].kind = "data".to_string();
    t.fields[0].of = Some("SomethingWeird".to_string());
    let e = emit_ffi::emit(&m, "cxx_fit").unwrap_err();
    assert!(e.contains("not supported"), "{e}");
}
