//! `wide_sums` sets the scalar of the cost and the gradient sum, so the
//! keywords that set one of them cannot stand beside it.

#[allow(unused_imports)]
use arael::model::Model;

#[arael::model]
#[arael(root, f32, wide_sums, cost_f64)]
struct R {
    w: f32,
}

fn main() {}
