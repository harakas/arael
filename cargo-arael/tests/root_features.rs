// A root behind a cargo feature of the model crate
// ([package.metadata.arael.root-features]): the manifest key, the gated
// shim module, the capi crate's feature, the CMake variable, and what is
// refused.

use cargo_arael::export::{
    capi_missing_features, gated_roots, generate_gated, generate_interfaces, manifest_root_features,
    Interfaces,
};
use cargo_arael::ir::Model;
use std::path::PathBuf;

fn models() -> (Model, Model) {
    (Model::parse(include_str!("golden/fit.json")).unwrap(),
     Model::parse(include_str!("golden/mr_decay.json")).unwrap())
}

fn capi_cxx() -> Interfaces {
    Interfaces::parse(["cxx"]).unwrap()
}

fn content<'a>(files: &'a [(PathBuf, String)], path: &str) -> &'a str {
    files.iter().find(|(p, _)| p == &PathBuf::from(path))
        .map(|(_, c)| c.as_str())
        .unwrap_or_else(|| panic!("no {path} among the generated files"))
}

fn gate(root: &str, feature: &str) -> Vec<(String, String)> {
    vec![(root.to_string(), feature.to_string())]
}

#[test]
fn the_manifest_lists_roots_with_their_features() {
    let text = "[package]\nname = \"m\"\n\n[package.metadata.arael]\ninterfaces = [\"cxx\"]\n\n\
                [package.metadata.arael.root-features]\n# single precision\n\
                BaProblemF32 = \"f32\"  # on request\nWide = \"wide-root\"\n\n[dependencies]\n";
    assert_eq!(manifest_root_features(text).unwrap(),
               [("BaProblemF32".to_string(), "f32".to_string()),
                ("Wide".to_string(), "wide-root".to_string())]);
    assert!(manifest_root_features("[package]\nname = \"m\"\n").unwrap().is_empty());
    // the key under another table is not ours
    assert!(manifest_root_features("[features]\nBaProblemF32 = \"f32\"\n").unwrap().is_empty());
}

#[test]
fn a_malformed_or_repeated_line_is_an_error() {
    let section = "[package.metadata.arael.root-features]\n";
    for bad in ["BaProblemF32 = f32\n", "BaProblemF32\n", "BaProblemF32 = [\"f32\"]\n", " = \"f32\"\n"] {
        let err = manifest_root_features(&format!("{section}{bad}")).unwrap_err();
        assert!(err.contains("`Root = \"feature\"`"), "{bad}: {err}");
    }
    let err = manifest_root_features(&format!("{section}A = \"x\"\nA = \"y\"\n")).unwrap_err();
    assert!(err.contains("listed twice"), "{err}");
}

#[test]
fn a_gated_root_gets_a_gated_module_a_capi_feature_and_a_cmake_variable() {
    let (fit, decay) = models();
    let gated_root = decay.root.clone();
    let root_sn = cargo_arael::ir::snake(&gated_root);
    let files = generate_gated(&[&fit, &decay], "fit-model", "{ version = \"0.10\" }", None,
                               capi_cxx(), &gate(&gated_root, "decay")).unwrap();

    let ffi = content(&files, "capi/src/lib.rs");
    assert!(ffi.contains(&format!("\n#[cfg(feature = \"decay\")]\npub mod {root_sn} {{")), "the gated module");
    assert_eq!(ffi.matches("#[cfg(feature = ").count(), 1, "only that root is gated");
    let (ungated, gated) = ffi.split_once("#[cfg(feature = ").unwrap();
    assert!(ungated.contains("fn fit_arael_abi("));
    assert!(!ungated.contains("fn decay_arael_abi("));
    assert!(gated.contains("fn decay_arael_abi("));

    let toml = content(&files, "capi/Cargo.toml");
    assert!(toml.contains("\ndecay = [\"fit-model/decay\"]\n"), "{toml}");

    let cmake = content(&files, "cxx/CMakeLists.txt");
    assert!(cmake.contains("set(ARAEL_FEATURES \"\" CACHE STRING"), "the variable");
    assert!(cmake.contains("_arael_feature STREQUAL \"decay\""), "its check");
    assert!(cmake.contains("set(_arael_all_features ${_arael_gpu_features} ${_arael_root_features})"));
    assert!(cmake.contains("set(_arael_features --features ${_arael_feature_list})"));

    // Both headers are written: a consumer includes the gated root's when
    // it builds with the feature.
    assert!(files.iter().any(|(p, _)| p == &PathBuf::from(format!("cxx/include/{root_sn}.hpp"))));
}

#[test]
fn without_gated_roots_the_files_are_as_before() {
    let (fit, decay) = models();
    let plain = generate_interfaces(&[&fit, &decay], "fit-model", "{ version = \"0.10\" }", None,
                                    capi_cxx()).unwrap();
    let gated_none = generate_gated(&[&fit, &decay], "fit-model", "{ version = \"0.10\" }", None,
                                    capi_cxx(), &[]).unwrap();
    assert_eq!(plain, gated_none);
    assert!(!content(&plain, "cxx/CMakeLists.txt").contains("ARAEL_FEATURES"));
    assert!(!content(&plain, "capi/src/lib.rs").contains("#[cfg(feature"));
    // A feature of a root that is not exported (`--root` picked another)
    // changes nothing.
    let other = generate_gated(&[&fit, &decay], "fit-model", "{ version = \"0.10\" }", None,
                               capi_cxx(), &gate("NotExported", "x")).unwrap();
    assert_eq!(plain, other);
}

#[test]
fn a_gated_root_alone_or_in_the_python_and_wasm_trees_is_refused() {
    let (fit, decay) = models();
    let gated = gate(&decay.root, "decay");
    let err = generate_gated(&[&decay], "fit-model", "{ version = \"0.10\" }", None,
                             capi_cxx(), &gated).unwrap_err();
    assert!(err.contains("needs another root beside it"), "{err}");
    for names in ["python", "wasm", "capi,cxx,python,wasm"] {
        let interfaces = Interfaces::parse(names.split(',')).unwrap();
        let err = generate_gated(&[&fit, &decay], "fit-model", "{ version = \"0.10\" }", None,
                                 interfaces, &gated).unwrap_err();
        assert!(err.contains("capi and cxx only"), "{names}: {err}");
    }
}

#[test]
fn a_kept_capi_manifest_must_define_the_features() {
    let gated = vec![("A".to_string(), "f32".to_string()), ("B".to_string(), "f32".to_string()),
                     ("C".to_string(), "wide".to_string())];
    let with = "[package]\nname = \"m-capi\"\n\n[features]\ngpu-cuda = [\"arael/gpu-cuda\"]\n\
                f32 = [\"m/f32\"]\nwide=[\"m/wide\"]\n";
    assert!(capi_missing_features(with, &gated).is_empty());
    let without = "[package]\nname = \"m-capi\"\n\n[dependencies]\nf32 = \"1\"\n\n[features]\n\
                   gpu-cuda = [\"arael/gpu-cuda\"]\n";
    assert_eq!(capi_missing_features(without, &gated), ["f32", "wide"]);
    assert!(capi_missing_features(without, &[]).is_empty());
    // a header with a comment, a quoted key
    let spelled = "[features] # of the shim\n\"f32\" = [\"m/f32\"]\n'wide' = [\"m/wide\"]\n";
    assert!(capi_missing_features(spelled, &gated).is_empty());
}

#[test]
fn the_table_header_is_read_with_a_comment_spaces_or_quotes() {
    let listed = [("FitF32".to_string(), "f32".to_string())];
    for header in ["[package.metadata.arael.root-features] # f32 roots",
                   "[ package.metadata.arael.root-features ]",
                   "[package . metadata . arael . root-features]",
                   "[package.metadata.arael.\"root-features\"]",
                   "  [package.metadata.arael.'root-features']#x"] {
        let text = format!("[package]\nname = \"m\"\n{header}\nFitF32 = \"f32\"\n[dependencies]\nx = \"1\"\n");
        assert_eq!(manifest_root_features(&text).unwrap(), listed, "{header}");
    }
}

#[test]
fn the_key_written_another_way_is_an_error_not_a_root_left_out() {
    for text in ["[package.metadata.arael]\ninterfaces = [\"cxx\"]\nroot-features = { FitF32 = \"f32\" }\n",
                 "[package.metadata.arael]\nroot-features.FitF32 = \"f32\"\n",
                 "[package.metadata]\narael.root-features.FitF32 = \"f32\"\n",
                 "[package]\nmetadata.arael.\"root-features\" = { FitF32 = \"f32\" }\n",
                 "[package.metadata.arael.root-features.FitF32]\nfeature = \"f32\"\n"] {
        let err = manifest_root_features(text).unwrap_err();
        assert!(err.contains("a table of its own"), "{text}: {err}");
    }
    // another tool's key of the same name is not ours
    assert!(manifest_root_features("[package.metadata.other]\nroot-features = { A = \"x\" }\n").unwrap().is_empty());
    assert!(manifest_root_features("[package.metadata.arael]\nroot-features-of = \"x\"\n").unwrap().is_empty());
}

#[test]
fn a_quoted_root_or_a_single_quoted_feature_is_read() {
    let text = "[package.metadata.arael.root-features]\n\"FitF32\" = \"f32\"\nWide = 'wide-root'\n";
    assert_eq!(manifest_root_features(text).unwrap(),
               [("FitF32".to_string(), "f32".to_string()), ("Wide".to_string(), "wide-root".to_string())]);
    // a name with another character is refused with the rule
    let err = manifest_root_features("[package.metadata.arael.root-features]\nFitF32 = \"f32.fast\"\n").unwrap_err();
    assert!(err.contains("letters, digits, `_` and `-`"), "{err}");
}

#[test]
fn a_feature_the_capi_crate_defines_itself_is_refused() {
    let (fit, decay) = models();
    for name in ["gpu-cuda", "gpu-hip", "gpu-metal", "gpu-cpu"] {
        let err = generate_gated(&[&fit, &decay], "fit-model", "{ version = \"0.10\" }", None,
                                 capi_cxx(), &gate(&decay.root, name)).unwrap_err();
        assert!(err.contains("give the model crate's feature another name"), "{name}: {err}");
    }
    // each feature is defined once in the capi manifest
    let files = generate_gated(&[&fit, &decay], "fit-model", "{ version = \"0.10\" }", None,
                               capi_cxx(), &gate(&decay.root, "gpu")).unwrap();
    let toml = content(&files, "capi/Cargo.toml");
    let mut keys: Vec<&str> = toml.lines().filter_map(|l| l.split_once(" = [")).map(|(k, _)| k).collect();
    let defined = keys.len();
    keys.sort();
    keys.dedup();
    assert_eq!(keys.len(), defined, "{toml}");
}

#[test]
fn the_roots_left_out_take_their_features_with_them() {
    let (fit, decay) = models();
    let listed = vec![(decay.root.clone(), "f32".to_string()), ("NotBuilt".to_string(), "x".to_string())];
    assert_eq!(gated_roots(&[&fit, &decay], &listed), gate(&decay.root, "f32"));
    // `--root Fit`: no root behind a feature, so the capi manifest needs none
    let narrowed = gated_roots(&[&fit], &listed);
    assert!(narrowed.is_empty());
    let plain = "[package]\nname = \"m-capi\"\n\n[features]\ngpu-cuda = [\"arael/gpu-cuda\"]\n";
    assert!(capi_missing_features(plain, &narrowed).is_empty());
}
