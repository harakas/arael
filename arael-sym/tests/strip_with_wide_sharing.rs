//! `strip_with_wide` must keep the sharing of its input. An expression is
//! a DAG of shared nodes, and the model macro strips the scopes of every
//! batch of an f64 root before the common subexpression elimination: a
//! node rebuilt along every path to it unfolds the DAG into a tree of
//! millions of nodes, and a model crate then takes minutes and gigabytes
//! to compile.

use arael_sym::{strip_with_wide, symbol, with_wide, with_wide_arg, E, Expr};
use std::collections::HashMap;

/// `x` squared plus itself, `depth` times over, every `scope_every`-th
/// level in a `with_wide` scope (0: none): a DAG of a few nodes per level
/// whose tree has `3^depth` leaves.
fn shared_chain(depth: usize, scope_every: usize) -> E {
    let mut e = symbol("x");
    for level in 0..depth {
        e = e.clone() * e.clone() + e.clone();
        if scope_every > 0 && level % scope_every == 0 {
            e = with_wide(e);
        }
    }
    e
}

fn num_scopes(e: &E) -> usize {
    let mut n = 0;
    e.for_each_node(&mut |node| n += usize::from(with_wide_arg(node).is_some()));
    n
}

fn value(e: &E, vars: &HashMap<&str, f64>) -> f64 {
    e.eval(vars).unwrap()
}

#[test]
fn an_expression_without_scopes_is_returned_as_it_is() {
    let e = shared_chain(12, 0);
    let stripped = strip_with_wide(&e);
    assert!(std::ptr::eq(stripped.as_ref() as *const Expr, e.as_ref() as *const Expr));
}

#[test]
fn stripping_scopes_does_not_unfold_shared_nodes() {
    // Unfolded, this chain has 3^12 leaves.
    let e = shared_chain(12, 3);
    // A scope built around another strips the inner one, so the count is
    // not the number of `with_wide` calls.
    let scopes = num_scopes(&e);
    assert!(scopes >= 1);
    let stripped = strip_with_wide(&e);
    assert_eq!(num_scopes(&stripped), 0);
    // Every other node is rebuilt once: the DAG loses its scopes and
    // nothing else changes in size.
    assert_eq!(stripped.dag_size(), e.dag_size() - scopes);
    let vars = HashMap::from([("x", 0.3)]);
    let (a, b) = (value(&stripped, &vars), value(&e, &vars));
    assert!((a - b).abs() <= 1e-12 * b.abs(), "{a} against {b}");
}

#[test]
fn a_scope_shared_by_several_parents_is_stripped_once() {
    let (x, y) = (symbol("x"), symbol("y"));
    let scope = with_wide(x * y);
    let e = scope.clone() + scope.clone() * scope;
    let stripped = strip_with_wide(&e);
    assert_eq!(num_scopes(&stripped), 0);
    // The one scope node is gone, its product is still one node.
    assert_eq!(stripped.dag_size(), e.dag_size() - 1);
    let vars = HashMap::from([("x", 1.5), ("y", -0.25)]);
    assert_eq!(value(&stripped, &vars), value(&e, &vars));
}
