use arael::model::{CrossBlock, Model, Param, RecenteredParam, SelfBlock, VarCrossBlock, VarSelfBlock};
use arael::refs;
use arael::simple_lm::{LmConfig, LmProblem, LmStatus};
use arael::matrix::matrixd;
use arael::quatern::quatern;
use arael::transform::TransformParam;
use arael::vect::{vect2, vect3, vect3d, vectd};
use export_consumer::{Bias, BiasLink, BiasVarLink, FarWorld, MarkLink, World32, World64};
use export_models::{Beacon, Cal, Dir, Far, Kind, Mark, Spring, Trio};

fn target(k: usize) -> vect3d {
    vect3d::new(0.3, 1.0 + k as f64, -0.4 * k as f64).unit()
}

macro_rules! build_world {
    ($world:ident, $t:ty) => {{
        let mut w = $world {
            beacons: refs::Vec::new(),
            biases: refs::Vec::new(),
            springs: std::vec::Vec::new(),
            links: std::vec::Vec::new(),
            var_links: std::vec::Vec::new(),
            cals: refs::Vec::new(),
            marks: refs::Vec::new(),
            mark_links: std::vec::Vec::new(),
        };
        let mut brefs = std::vec::Vec::new();
        for k in 0..3 {
            let m = target(k);
            brefs.push(w.beacons.push(Beacon {
                pos: Param::new(vect2::new((k as f64 + 0.4) as $t, -0.3 as $t)),
                dir: Dir::new(vect3::new(1.0 as $t, 0.1 as $t, 0.0 as $t)),
                prior: vect2::new(k as f64 as $t, 0.0 as $t),
                target: vect3::new(m.x as $t, m.y as $t, m.z as $t),
                kind: if k == 0 { Kind::Fixed } else { Kind::Free },
                hb: SelfBlock::new(),
            }));
        }
        for k in 0..2 {
            w.springs.push(Spring {
                a: brefs[k],
                b: brefs[k + 1],
                rest: 0.8 as $t,
                w: 2.0 as $t,
                hb: CrossBlock::new(),
            });
        }
        let bias = w.biases.push(Bias { v: Param::new(0.2 as $t), hb: VarSelfBlock::new() });
        w.links.push(BiasLink { bk: brefs[1], bl: bias, m: 1.1 as $t, hb: CrossBlock::new() });
        w.var_links.push(BiasVarLink { bk: brefs[0], bl: bias, m: -0.4 as $t, hb: VarCrossBlock::new() });
        let mk = w.marks.push(Mark { anchor: 0.9 as $t, w: 0.5 as $t });
        w.mark_links.push(MarkLink { bk: brefs[2], bl: bias, mk, hb: CrossBlock::new() });
        w.cals.push(Cal {
            v: Param::new(vectd::new([0.4, -0.1, 0.9, 0.0]).cast()),
            t: vectd::new([0.1, 0.2, 0.5, -0.3]).cast(),
            h: matrixd::from_array([[1.0, 0.5, 0.0, -0.2], [0.0, 1.0, 0.3, 0.4]]).cast(),
            wp: 0.7 as $t,
            w: 1.3 as $t,
            hb: SelfBlock::new(),
        });
        w
    }};
}

#[test]
fn an_optional_parent_can_group_an_imported_entity() {
    use arael::simple_lm::{LmProblemInternals, RootProblem, SchurGrouping, SchurPolicy, SparseFaer, SparseFaerOptions};
    use export_consumer::{PairedWorld, Receiver, Sample};

    let mut w = build_world!(World64, f64);
    w.beacons.truncate(1);
    let beacon = w.beacons.iter_refs().next().unwrap().0;
    let bias = w.biases.iter_refs().next().unwrap().0;
    let cal = w.cals.iter_refs().next().unwrap().0;
    let mut problem = PairedWorld {
        beacons: w.beacons, cals: w.cals, biases: w.biases,
        receiver: Some(Receiver {
            beacon, bias, joint: CrossBlock::new(),
            samples: vec![Sample { cal, left: CrossBlock::new(), right: CrossBlock::new() }],
        }),
    };
    let opts = SparseFaerOptions::default()
        .with_policy(SchurPolicy::Force)
        .with_schur_grouping(SchurGrouping::Auto);
    let mut solver = SparseFaer::from_options(&opts);
    problem.solve_with(&mut solver, &LmConfig::well_conditioned()).unwrap();
    assert_eq!(solver.plan().unwrap().grouped_pairs, 1);
    problem.receiver = None;
    problem.serialize(&mut Vec::new());
    let mut pairs = Vec::new();
    problem.schur_grouping_candidates(&mut pairs);
    assert!(pairs.is_empty());
}

/// The imported const-generic entity carries its dims through the
/// bundle: PARAM_COUNT and the converged optimum (the priors pin the
/// vector to `t` exactly).
#[test]
fn imported_vectn_entity() {
    assert_eq!(<Cal<f64> as Model>::PARAM_COUNT, 4);
    assert_eq!(<Cal<f32> as Model>::PARAM_COUNT, 4);
    let mut w = build_world!(World64, f64);
    let r = w.solve_sparse(&LmConfig::default()).unwrap();
    assert!(matches!(r.status, LmStatus::Converged { .. }), "{:?}", r.status);
    let cal = w.cals.iter().next().unwrap();
    for k in 0..4 {
        assert!((cal.v.value[k] - cal.t[k]).abs() < 1e-6,
            "cal[{k}]: {} vs {}", cal.v.value[k], cal.t[k]);
    }
}

/// Imported params fold correctly: the component's 2 DOF inside the
/// imported entity, at both precisions.
#[test]
fn imported_param_counts() {
    assert_eq!(<Dir<f64> as Model>::PARAM_COUNT, 2);
    assert_eq!(<Beacon<f64> as Model>::PARAM_COUNT, 4);
    assert_eq!(<Beacon<f32> as Model>::PARAM_COUNT, 4);
    assert_eq!(<Spring<f64> as Model>::PARAM_COUNT, 0);
}

/// The mixed local + imported model solves at both precisions and lands
/// on the same optimum.
#[test]
fn imported_models_solve_in_both_roots() {
    let mut w64 = build_world!(World64, f64);
    let r64 = w64.solve_sparse(&LmConfig { max_iters: 100, ..Default::default() }).unwrap();
    assert!(matches!(r64.status, LmStatus::Converged), "{:?}", r64.status);

    let mut w32 = build_world!(World32, f32);
    let r32 = w32.solve_sparse(&LmConfig { max_iters: 100, ..Default::default() }).unwrap();
    assert!((r32.end_cost as f64 - r64.end_cost).abs() < 1e-3,
        "f32 cost {} vs f64 {}", r32.end_cost, r64.end_cost);

    // Imported constraints reached the solve: directions moved to their
    // targets (remote data lives on the imported entity itself).
    for (k, (b64, b32)) in w64.beacons.iter().zip(w32.beacons.iter()).enumerate() {
        let m = target(k);
        assert!((b64.dir.unit - m).norm() < 1e-4, "beacon {k} f64 dir off");
        let d32 = vect3d::new(b32.dir.unit.x as f64, b32.dir.unit.y as f64,
            b32.dir.unit.z as f64);
        assert!((d32 - b64.dir.unit).norm() < 2e-3, "beacon {k} f32 vs f64");
        let dx = b64.pos.value.x - b32.pos.value.x as f64;
        let dy = b64.pos.value.y - b32.pos.value.y as f64;
        assert!(dx.abs() < 2e-3 && dy.abs() < 2e-3, "beacon {k} pos disagree");
    }
    // The cross-crate BiasLink pulled the bias off its weak zero prior.
    let bias64 = w64.biases.iter().next().unwrap().v.value;
    assert!(bias64.abs() > 1e-3, "bias unmoved: {}", bias64);
}

/// The `coo` forms work across the crate boundary: an imported N-ary
/// `coo` constraint over imported entities and a local `[hb, coo]` to a
/// root param assemble the same Hessian on the sparse and dense routes
/// and solve to the same place.
#[test]
fn coo_forms_cross_the_crate_boundary() {
    use arael::simple_lm::LmProblemInternals;
    use export_consumer::{Scaled, WorldCoo64};
    let build = || {
        let mut w = WorldCoo64 {
            scale: Param::new(0.8),
            beacons: refs::Vec::new(),
            trios: std::vec::Vec::new(),
            scaled: refs::Vec::new(),
            hb: SelfBlock::new(),
        };
        let mut brefs = std::vec::Vec::new();
        for k in 0..4 {
            let m = target(k);
            brefs.push(w.beacons.push(Beacon {
                pos: Param::new(vect2::new(k as f64 + 0.4, -0.3)),
                dir: Dir::new(vect3::new(1.0, 0.1, 0.0)),
                prior: vect2::new(k as f64, 0.0),
                target: vect3::new(m.x, m.y, m.z),
                kind: Kind::Free,
                hb: SelfBlock::new(),
            }));
        }
        w.trios.push(Trio { a: brefs[0], b: brefs[1], c: brefs[2], sum: 3.3, w: 0.7 });
        w.trios.push(Trio { a: brefs[1], b: brefs[2], c: brefs[3], sum: 6.1, w: 0.4 });
        for k in 0..3 {
            w.scaled.push(Scaled { v: Param::new(0.5 + k as f64), t: 1.0 + k as f64, hb: SelfBlock::new() });
        }
        w
    };
    let w = build();
    assert!(LmProblemInternals::<f64>::hessian_pattern_requires_compute(&w));
    let mut sparse = build();
    let rs = sparse.solve_sparse(&LmConfig { max_iters: 100, ..Default::default() }).unwrap();
    assert!(matches!(rs.status, LmStatus::Converged), "{:?}", rs.status);
    let mut dense = build();
    let rd = dense.solve_dense(&LmConfig { max_iters: 100, ..Default::default() }).unwrap();
    assert!((rs.end_cost - rd.end_cost).abs() < 1e-9, "sparse {} vs dense {}", rs.end_cost, rd.end_cost);
    for (a, b) in std::iter::zip(&rs.x, &rd.x) {
        assert!((a - b).abs() < 1e-6, "{a} vs {b}");
    }
    // The coupling reached the solve: the root's scale left its prior.
    assert!((sparse.scale.value - 0.8).abs() > 1e-3, "scale unmoved: {}", sparse.scale.value);
}

/// The imported param-less record is a data ref: no params, no block
/// slot, its fields read per residual. Moving the record moves the
/// optimum -- the values really flow through the ref.
#[test]
fn imported_data_ref() {
    assert_eq!(<Mark<f64> as Model>::PARAM_COUNT, 0);
    let mut w = build_world!(World64, f64);
    let r = w.solve_sparse(&LmConfig::default()).unwrap();
    assert!(matches!(r.status, LmStatus::Converged), "{:?}", r.status);
    let b1 = w.biases.iter().next().unwrap().v.value;

    let mut w2 = build_world!(World64, f64);
    w2.marks.iter_mut().next().unwrap().anchor = -0.9;
    let r2 = w2.solve_sparse(&LmConfig::default()).unwrap();
    assert!(matches!(r2.status, LmStatus::Converged), "{:?}", r2.status);
    let b2 = w2.biases.iter().next().unwrap().v.value;
    assert!((b1 - b2).abs() > 1e-3,
        "mark data not read through the ref: {} vs {}", b1, b2);
}

/// The f64 fields of an imported entity keep their digits in an f32 root:
/// at 4500 km from the origin an f32 has steps of 0.5.
#[test]
fn imported_f64_fields_in_an_f32_root() {
    let goal = vect3d::new(4500000.1, -2200000.7, 1.3);
    let mut far = Far {
        pos: RecenteredParam::new(goal + vect3d::new(0.15, 0.2, -0.3)),
        frame: TransformParam::new(goal + vect3d::new(0.9, -0.3, -1.3), quatern::new(0.6, vect3d::new(0.0, 0.8, 0.0))),
        goal,
        seen: vect3::new(0.5, -0.25, 1.0),
        hb: SelfBlock::new(),
    };
    far.frame.optimize_rotation = false;
    let mut w = FarWorld { fars: refs::Vec::new() };
    let r = w.fars.push(far);
    let res = w.solve_dense(&LmConfig::<f32> { max_iters: 30, ..Default::default() }).unwrap();
    assert!(res.status.is_success(), "{:?}", res.status);
    let far = &w.fars[r];
    assert!((far.pos.value - goal).norm() < 1e-5, "{:?}", far.pos.value - goal);
    let seen = far.frame.rotation.conj().rotate(far.pos.value - far.frame.translation);
    assert!((seen - vect3d::new(0.5, -0.25, 1.0)).norm() < 1e-5, "{seen:?}");
}
