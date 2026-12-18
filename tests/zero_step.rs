//! At a zero step a re-centered rotation takes its reference and the
//! reference's signed columns instead of computing them. The results must
//! equal the general formulas evaluated at that step.

use arael::matrix::matrix3;
use arael::model::{EulerAngleParam, MixedEulerAngleParam, Model, QuaternionParam};
use arael::utils::Float;
use arael::vect::{vect3, vect3d};

const ANGLES: [[f64; 3]; 3] = [[0.3, -0.7, 1.9], [-2.4, 1.2, 0.05], [0.0, 0.0, 0.0]];
const STEPS: [[f64; 3]; 2] = [[0.0, 0.0, 0.0], [0.04, -0.02, 0.07]];

fn entries<T: Float>(m: matrix3<T>) -> [[T; 3]; 3] {
    [0, 1, 2].map(|r| [m[r].x, m[r].y, m[r].z])
}

fn v<T: Float>(a: [f64; 3]) -> vect3<T> {
    vect3::new(T::from(a[0]).unwrap(), T::from(a[1]).unwrap(), T::from(a[2]).unwrap())
}

/// `r * R(step)` and its derivatives by the step, for the Euler-angle `R`.
fn euler<T: Float>(r: matrix3<T>, step: vect3<T>) -> (matrix3<T>, [matrix3<T>; 3]) {
    let (s, c) = step.sincos();
    (r * matrix3::rotation_from_euler_angles_sincos(s, c),
     matrix3::rotation_from_euler_angles_sincos_deriv(s, c).map(|d| r * d))
}

/// The same for the rotation-vector `R`.
fn rotation_vector<T: Float>(r: matrix3<T>, step: vect3<T>) -> (matrix3<T>, [matrix3<T>; 3]) {
    (r * matrix3::from_rotation_vector_small(step),
     matrix3::from_rotation_vector_small_deriv(step).map(|d| r * d))
}

fn check<T: Float + std::fmt::Debug>(what: &str, got: (matrix3<T>, [matrix3<T>; 3]), want: (matrix3<T>, [matrix3<T>; 3])) {
    assert_eq!(entries(got.0), entries(want.0), "{what}: rotation");
    for k in 0..3 {
        assert_eq!(entries(got.1[k]), entries(want.1[k]), "{what}: derivative {k}");
    }
}

fn euler_param<T: Float + std::fmt::Debug>() where vect3<T>: arael::model::ParamType {
    for angles in ANGLES {
        for step in STEPS {
            let mut p = EulerAngleParam::<T>::new(v(angles));
            let mut x = Vec::<T>::new();
            p.serialize_params(&mut x);
            for (xi, s) in x.iter_mut().zip(step) { *xi = T::from(s).unwrap(); }
            p.update_params(&x);
            check("EulerAngleParam", (p.rotation_matrix, p.rotation_matrix_deriv), euler(p.ref_rotation, v(step)));
        }
    }
}

fn quaternion_param<T: Float + std::fmt::Debug>() where vect3<T>: arael::model::ParamType {
    for angles in ANGLES {
        for step in STEPS {
            let mut p = QuaternionParam::<T>::from_euler_angles(v(angles));
            let mut x = Vec::<T>::new();
            p.serialize_params(&mut x);
            for (xi, s) in x.iter_mut().zip(step) { *xi = T::from(s).unwrap(); }
            p.update_params(&x);
            check("QuaternionParam", (p.rotation_matrix, p.rotation_matrix_deriv), rotation_vector(p.ref_rotation, v(step)));
        }
    }
}

#[test]
fn euler_angle_params_at_a_zero_step_equal_the_general_formulas() {
    euler_param::<f64>();
    euler_param::<f32>();
}

#[test]
fn quaternion_params_at_a_zero_step_equal_the_general_formulas() {
    quaternion_param::<f64>();
    quaternion_param::<f32>();
}

#[test]
fn mixed_euler_angle_params_at_a_zero_step_equal_the_general_formulas() {
    for angles in ANGLES {
        for step in STEPS {
            let mut p = MixedEulerAngleParam::<f32>::new(vect3d::new(angles[0], angles[1], angles[2]));
            let mut x = Vec::<f64>::new();
            p.serialize_params(&mut x);
            x.copy_from_slice(&step);
            p.update_params(&x);
            let (wide, deriv) = euler(p.ref_rotation, v::<f64>(step));
            assert_eq!(entries(p.rotation_matrix_wide), entries(wide));
            check("MixedEulerAngleParam", (p.rotation_matrix, p.rotation_matrix_deriv),
                (wide.cast::<f32>(), deriv.map(|d| d.cast::<f32>())));
        }
    }
}

#[test]
fn a_fixed_rotation_reads_its_reference() {
    let angles = vect3d::new(0.3, -0.7, 1.9);
    let mut e = EulerAngleParam::<f64>::fixed(angles);
    let mut q = QuaternionParam::<f64>::from_euler_angles(angles);
    q.optimize = false;
    let mut x = Vec::<f64>::new();
    e.serialize_params(&mut x);
    q.serialize_params(&mut x);
    assert!(x.is_empty());
    e.update_params(&x);
    q.update_params(&x);
    assert_eq!(entries(e.rotation_matrix), entries(matrix3::rotation_from_euler_angles(angles)));
    assert_eq!(entries(q.rotation_matrix), entries(q.ref_rotation));
    for r in 0..3 {
        assert!((q.rotation_matrix[r] - e.rotation_matrix[r]).norm() < 1e-15);
    }
}
