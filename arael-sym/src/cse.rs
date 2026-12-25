//! Common Subexpression Elimination (CSE).
//!
//! Iteratively extracts repeated subexpressions, working bottom-up (deepest
//! first) so that inner replacements create new matching opportunities at
//! higher levels.
//!
//! Select arms are scopes: a subexpression used only inside arms is never
//! hoisted above the match, and every select on one index across the
//! batch is emitted as a single `match` returning one value per select,
//! with its own CSE run inside each arm.

use std::collections::{BTreeSet, HashMap};
use crate::{E, Expr, symbol};

/// What a fused [`Intermediate::Match`] switches on.
#[derive(Debug, Clone, PartialEq)]
pub enum Switch {
    /// A `select` index: `match (index).select_index() { k => arms[k], _ => default }`.
    Index(E),
    /// A `branch` condition: `if q >= 0 { arms[0] } else { default }`.
    Sign(E),
}

impl Switch {
    /// The expression switched on.
    pub fn expr(&self) -> &E {
        match self {
            Switch::Index(e) | Switch::Sign(e) => e,
        }
    }

    fn expr_mut(&mut self) -> &mut E {
        match self {
            Switch::Index(e) | Switch::Sign(e) => e,
        }
    }
}

/// One statement of a CSE result, in emission order.
#[derive(Debug, Clone, PartialEq)]
pub enum Intermediate {
    /// `let name = expr;`
    Let { name: String, expr: E },
    /// One switch shared by every select or branch on the same key in
    /// the scope: `let (names, ..) = match index { k => arms[k], _ =>
    /// default };` or `let (names, ..) = if q >= 0 { arms[0] } else {
    /// default };`. Each arm carries its own intermediates, so work used
    /// by one arm only is computed inside that arm. A select without a
    /// default panics on any index outside `0..arms.len()`; a branch
    /// always has its else side as the default.
    Match { switch: Switch, names: Vec<String>, arms: Vec<Arm>, default: Option<Arm> },
    /// Every [`with_wide`](crate::with_wide) scope of the scope level in
    /// one block of the wide scalar `wide_ft` (a Rust type path, `f64`
    /// by default): `let (names, ..) = { inters; (narrow(values), ..)
    /// };`. Inside, the symbols the scopes read are widened
    /// (`<wide_ft as arael::utils::Wide<_>>::widen`), the intermediates
    /// and values are wide, and each value is narrowed back to the
    /// surrounding scalar through `witness`, one of those symbols, whose
    /// type says what that scalar is. `None` when the values read no
    /// symbol at all, which leaves them constants that infer their type
    /// where they are used.
    Wide { names: Vec<String>, witness: Option<String>, wide_ft: String, inters: Vec<Intermediate>, values: Vec<E> },
}

/// One arm of an [`Intermediate::Match`]: local intermediates, then one
/// value per name of the match.
#[derive(Debug, Clone, PartialEq)]
pub struct Arm {
    pub inters: Vec<Intermediate>,
    pub values: Vec<E>,
}

impl Intermediate {
    /// The `(name, expr)` of a plain `let`; `None` for a match.
    pub fn as_let(&self) -> Option<(&str, &E)> {
        match self {
            Intermediate::Let { name, expr } => Some((name, expr)),
            Intermediate::Match { .. } | Intermediate::Wide { .. } => None,
        }
    }

    /// The names this statement defines.
    pub fn names(&self) -> Vec<&str> {
        match self {
            Intermediate::Let { name, .. } => vec![name],
            Intermediate::Match { names, .. } | Intermediate::Wide { names, .. } =>
                names.iter().map(String::as_str).collect(),
        }
    }

    /// Free variables read by this statement, nested arms included: what
    /// it depends on, against [`names`](Self::names), what it defines.
    pub fn free_vars(&self) -> BTreeSet<String> {
        match self {
            Intermediate::Let { expr, .. } => expr.free_vars(),
            Intermediate::Match { switch, arms, default, .. } => {
                let mut set = switch.expr().free_vars();
                for arm in arms.iter().chain(default.iter()) {
                    for i in &arm.inters { set.extend(i.free_vars()); }
                    for v in &arm.values { set.extend(v.free_vars()); }
                }
                set
            }
            Intermediate::Wide { witness, inters, values, .. } => {
                let mut set = BTreeSet::new();
                set.extend(witness.iter().cloned());
                for i in inters { set.extend(i.free_vars()); }
                for v in values { set.extend(v.free_vars()); }
                set
            }
        }
    }
}

/// Whether `e` is a [`with_wide`](crate::with_wide) scope, which the CSE
/// never looks into: its inside is another scalar's business.
fn is_wide(e: &E) -> bool {
    crate::with_wide_arg(e).is_some()
}

/// What the CSE decides on for one node: a structural hash built from
/// the children's, the cost of evaluating the expression as a tree
/// (number of operations; a select runs its index and one arm), its
/// depth, and whether a symbol occurs in it.
struct NodeFacts {
    /// The node, held so its address is not reused while the facts live.
    #[allow(dead_code)]
    e: E,
    hash: u64,
    cost: usize,
    depth: usize,
    has_symbol: bool,
}

/// The facts of every node of a batch, computed once per node over the
/// DAG: an expression shares its subexpressions, and a node reached
/// along many paths is one node here.
#[derive(Default)]
struct Facts {
    by_node: HashMap<*const Expr, NodeFacts>,
}

impl Facts {
    fn of(&mut self, e: &E) -> (u64, usize, usize, bool) {
        use std::hash::{Hash, Hasher};
        let ptr = e.as_ref() as *const Expr;
        if let Some(f) = self.by_node.get(&ptr) {
            return (f.hash, f.cost, f.depth, f.has_symbol);
        }
        let mut h = std::collections::hash_map::DefaultHasher::new();
        std::mem::discriminant(e.as_ref()).hash(&mut h);
        let (cost, depth, has_symbol) = match e.as_ref() {
            Expr::Sym(s) => {
                s.hash(&mut h);
                (0, 0, true)
            }
            Expr::Const(v) => {
                v.to_bits().hash(&mut h);
                (0, 0, false)
            }
            Expr::NamedConst { name, value, .. } => {
                name.hash(&mut h);
                value.to_bits().hash(&mut h);
                (0, 0, false)
            }
            Expr::Select { index, arms, default } => {
                let (ih, ic, id, is) = self.of(index);
                ih.hash(&mut h);
                let (mut arm_cost, mut arm_depth, mut sym) = (0, 0, is);
                for a in arms.iter().chain(default.iter()) {
                    let (ah, ac, ad, asym) = self.of(a);
                    ah.hash(&mut h);
                    arm_cost = arm_cost.max(ac);
                    arm_depth = arm_depth.max(ad);
                    sym |= asym;
                }
                default.is_some().hash(&mut h);
                (1 + ic + arm_cost, 1 + id.max(arm_depth), sym)
            }
            other => {
                if let Expr::Func { name, .. } = other {
                    name.hash(&mut h);
                }
                let (mut cost, mut depth, mut sym) = (0, 0, false);
                for c in children(e) {
                    let (ch, cc, cd, cs) = self.of(c);
                    ch.hash(&mut h);
                    cost += cc;
                    depth = depth.max(cd);
                    sym |= cs;
                }
                (1 + cost, 1 + depth, sym)
            }
        };
        let hash = h.finish();
        self.by_node.insert(ptr, NodeFacts { e: e.clone(), hash, cost, depth, has_symbol });
        (hash, cost, depth, has_symbol)
    }
}

/// A node as a table key: hashed by its cached structural hash, equal
/// when structurally equal, a comparison that short-circuits on shared
/// parts.
struct Key {
    e: E,
    hash: u64,
}

impl PartialEq for Key {
    fn eq(&self, other: &Self) -> bool {
        self.hash == other.hash && self.e == other.e
    }
}

impl Eq for Key {}

impl std::hash::Hash for Key {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        state.write_u64(self.hash);
    }
}

/// The nodes of the roots in an order with every parent before its
/// children (a reverse post-order over the DAG), and the number of
/// paths reaching each node from the roots, outside and inside a
/// select or branch arm. A node reached along several paths occurs once
/// per path, as the unfolded trees would have it, but is visited once.
/// When `scoped`, a path entering an arm counts inside from there on;
/// unscoped, everything counts outside.
fn path_counts(roots: &[&E], scoped: bool) -> (Vec<E>, HashMap<*const Expr, (usize, usize)>) {
    fn visit(e: &E, seen: &mut std::collections::HashSet<*const Expr>, order: &mut Vec<E>) {
        if !seen.insert(e.as_ref() as *const Expr) {
            return;
        }
        // A precision scope is a leaf here: its inside is counted by its
        // own CSE, in its own scalar.
        if !is_wide(e) {
            for c in children(e) {
                visit(c, seen, order);
            }
        }
        order.push(e.clone());
    }
    let mut order: Vec<E> = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for r in roots {
        visit(r, &mut seen, &mut order);
    }
    order.reverse();

    let mut paths: HashMap<*const Expr, (usize, usize)> = HashMap::new();
    for r in roots {
        paths.entry(r.as_ref() as *const Expr).or_insert((0, 0)).0 += 1;
    }
    for e in &order {
        if is_wide(e) {
            continue;
        }
        let (o, i) = paths.get(&(e.as_ref() as *const Expr)).copied().unwrap_or((0, 0));
        // The first child of a select or branch is its index or
        // condition; the rest are its arms.
        let arms_from = match e.as_ref() {
            Expr::Select { .. } | Expr::Branch(..) if scoped => 1,
            _ => usize::MAX,
        };
        for (k, c) in children(e).into_iter().enumerate() {
            let entry = paths.entry(c.as_ref() as *const Expr).or_insert((0, 0));
            if k >= arms_from {
                entry.1 += o + i;
            } else {
                entry.0 += o;
                entry.1 += i;
            }
        }
    }
    (order, paths)
}

/// Every direct child of a node. `Func` children are its arguments (the
/// body is inlined at emission); a `Select`'s are its index, arms and
/// default.
pub(crate) fn children(e: &E) -> Vec<&E> {
    match e.as_ref() {
        Expr::Sym(_) | Expr::Const(_) | Expr::NamedConst { .. } => vec![],
        Expr::Neg(a) | Expr::Sin(a) | Expr::Cos(a) | Expr::Tan(a)
        | Expr::Asin(a) | Expr::Acos(a) | Expr::Atan(a)
        | Expr::Sinh(a) | Expr::Cosh(a) | Expr::Tanh(a)
        | Expr::Exp(a) | Expr::Ln(a) | Expr::Log2(a) | Expr::Log10(a)
        | Expr::Sqrt(a) | Expr::Abs(a)
        | Expr::Heaviside(a) => vec![a],
        Expr::Add(a, b) | Expr::Sub(a, b) | Expr::Mul(a, b)
        | Expr::Div(a, b) | Expr::Pow(a, b) | Expr::Atan2(a, b) => vec![a, b],
        Expr::Clamp(a, b, c) | Expr::Branch(a, b, c) => vec![a, b, c],
        Expr::Select { index, arms, default } => {
            let mut v = vec![index];
            v.extend(arms.iter());
            v.extend(default.iter());
            v
        }
        Expr::Func { args, .. } => args.iter().collect(),
    }
}

/// Rebuild a node with every direct child mapped through `f`.
pub(crate) fn map_children(e: &E, f: &mut dyn FnMut(&E) -> E) -> E {
    E::new(match e.as_ref() {
        Expr::Sym(_) | Expr::Const(_) | Expr::NamedConst { .. } => return e.clone(),
        Expr::Neg(a) => Expr::Neg(f(a)),
        Expr::Sin(a) => Expr::Sin(f(a)),
        Expr::Cos(a) => Expr::Cos(f(a)),
        Expr::Tan(a) => Expr::Tan(f(a)),
        Expr::Asin(a) => Expr::Asin(f(a)),
        Expr::Acos(a) => Expr::Acos(f(a)),
        Expr::Atan(a) => Expr::Atan(f(a)),
        Expr::Sinh(a) => Expr::Sinh(f(a)),
        Expr::Cosh(a) => Expr::Cosh(f(a)),
        Expr::Tanh(a) => Expr::Tanh(f(a)),
        Expr::Exp(a) => Expr::Exp(f(a)),
        Expr::Ln(a) => Expr::Ln(f(a)),
        Expr::Log2(a) => Expr::Log2(f(a)),
        Expr::Log10(a) => Expr::Log10(f(a)),
        Expr::Sqrt(a) => Expr::Sqrt(f(a)),
        Expr::Abs(a) => Expr::Abs(f(a)),
        Expr::Heaviside(a) => Expr::Heaviside(f(a)),
        Expr::Add(a, b) => Expr::Add(f(a), f(b)),
        Expr::Sub(a, b) => Expr::Sub(f(a), f(b)),
        Expr::Mul(a, b) => Expr::Mul(f(a), f(b)),
        Expr::Div(a, b) => Expr::Div(f(a), f(b)),
        Expr::Pow(a, b) => Expr::Pow(f(a), f(b)),
        Expr::Atan2(a, b) => Expr::Atan2(f(a), f(b)),
        Expr::Clamp(a, b, c) => Expr::Clamp(f(a), f(b), f(c)),
        Expr::Branch(a, b, c) => Expr::Branch(f(a), f(b), f(c)),
        Expr::Select { index, arms, default } => Expr::Select {
            index: f(index),
            arms: arms.iter().map(|a| f(a)).collect(),
            default: default.as_ref().map(|d| f(d)),
        },
        Expr::Func { name, params, kind, args } => Expr::Func {
            name: name.clone(), params: params.clone(), kind: kind.clone(),
            args: args.iter().map(|a| f(a)).collect(),
        },
    })
}

/// Occurrences of every subexpression across the roots, outside and
/// inside an arm, merged over structurally equal nodes (see
/// [`path_counts`]).
fn count_subexprs(roots: &[&E], scoped: bool, facts: &mut Facts) -> HashMap<Key, (usize, usize)> {
    let (order, paths) = path_counts(roots, scoped);
    let mut counts: HashMap<Key, (usize, usize)> = HashMap::new();
    for e in &order {
        let (o, i) = paths[&(e.as_ref() as *const Expr)];
        let (hash, ..) = facts.of(e);
        let entry = counts.entry(Key { e: e.clone(), hash }).or_insert((0, 0));
        entry.0 += o;
        entry.1 += i;
    }
    counts
}

/// Occurrences of every expression as a divisor (the right side of a
/// Div) across the roots, outside and inside an arm: each Div node's
/// path counts go to its divisor.
fn count_divisors(roots: &[&E], scoped: bool, facts: &mut Facts) -> HashMap<Key, (usize, usize)> {
    let (order, paths) = path_counts(roots, scoped);
    let mut counts: HashMap<Key, (usize, usize)> = HashMap::new();
    for e in &order {
        if let Expr::Div(_, b) = e.as_ref() {
            let (o, i) = paths[&(e.as_ref() as *const Expr)];
            let (hash, ..) = facts.of(b);
            let entry = counts.entry(Key { e: b.clone(), hash }).or_insert((0, 0));
            entry.0 += o;
            entry.1 += i;
        }
    }
    counts
}

/// Replace every subexpression equal to `target` by `replacement`, without
/// simplifying. A product target also matches inside a larger product by
/// its factors: replacing `x * y` in `x * z * y` gives `z * replacement`.
/// [`replace_many`] does several targets in one walk but matches whole
/// nodes only; [`E::substitute`] is the simplifying form.
pub fn replace(e: &E, target: &E, replacement: &E) -> E {
    replace_memo(e, target, replacement, &mut Memo::new())
}

/// A memo of one rewrite over a batch, keyed by node identity and
/// holding the node with its rewrite: a shared subtree is rewritten
/// once, and an address cannot be reused while the memo lives.
type Memo = HashMap<*const Expr, (E, E)>;

fn replace_memo(e: &E, target: &E, replacement: &E, memo: &mut Memo) -> E {
    let ptr = e.as_ref() as *const Expr;
    if let Some((_, r)) = memo.get(&ptr) {
        return r.clone();
    }
    let result = replace_uncached(e, target, replacement, memo);
    memo.insert(ptr, (e.clone(), result.clone()));
    result
}

fn replace_uncached(e: &E, target: &E, replacement: &E, memo: &mut Memo) -> E {
    if e == target {
        return replacement.clone();
    }
    // Nothing is substituted into a precision scope: the scope recomputes
    // its inside in f64 on purpose.
    if is_wide(e) {
        return e.clone();
    }
    let rec = |c: &E, memo: &mut Memo| replace_memo(c, target, replacement, memo);
    match e.as_ref() {
        Expr::Sym(_) | Expr::Const(_) | Expr::NamedConst { .. } => e.clone(),
        Expr::Neg(a) => E::new(Expr::Neg(rec(a, memo))),
        Expr::Add(a, b) => E::new(Expr::Add(rec(a, memo), rec(b, memo))),
        Expr::Sub(a, b) => E::new(Expr::Sub(rec(a, memo), rec(b, memo))),
        Expr::Mul(_, _) => {
            // Factor-aware replacement: if target is a product and its factors
            // are a subset of this product's factors, replace them.
            if matches!(target.as_ref(), Expr::Mul(_, _)) {
                let (e_coeff, e_factors) = flatten_mul_factors(e);
                let (t_coeff, t_factors) = flatten_mul_factors(target);
                if t_coeff == 1.0 && t_factors.len() <= e_factors.len() {
                    // Check if all target factors appear in e's factors
                    let mut remaining = e_factors.clone();
                    let mut all_found = true;
                    for tf in &t_factors {
                        if let Some(pos) = remaining.iter().position(|f| f == tf) {
                            remaining.remove(pos);
                        } else {
                            all_found = false;
                            break;
                        }
                    }
                    if all_found {
                        // Replace target factors with replacement, keep remaining
                        remaining.push(replacement.clone());
                        // Recurse on remaining factors in case of nested matches
                        let result = build_mul_from_factors(e_coeff, remaining);
                        return replace_memo(&result, target, replacement, memo);
                    }
                }
            }
            // Default: recurse into children
            let (a, b) = match e.as_ref() {
                Expr::Mul(a, b) => (a, b),
                _ => unreachable!(),
            };
            E::new(Expr::Mul(rec(a, memo), rec(b, memo)))
        }
        Expr::Div(a, b) => E::new(Expr::Div(rec(a, memo), rec(b, memo))),
        Expr::Pow(a, b) => E::new(Expr::Pow(rec(a, memo), rec(b, memo))),
        Expr::Atan2(a, b) => E::new(Expr::Atan2(rec(a, memo), rec(b, memo))),
        Expr::Sin(a) => E::new(Expr::Sin(rec(a, memo))),
        Expr::Cos(a) => E::new(Expr::Cos(rec(a, memo))),
        Expr::Tan(a) => E::new(Expr::Tan(rec(a, memo))),
        Expr::Asin(a) => E::new(Expr::Asin(rec(a, memo))),
        Expr::Acos(a) => E::new(Expr::Acos(rec(a, memo))),
        Expr::Atan(a) => E::new(Expr::Atan(rec(a, memo))),
        Expr::Sinh(a) => E::new(Expr::Sinh(rec(a, memo))),
        Expr::Cosh(a) => E::new(Expr::Cosh(rec(a, memo))),
        Expr::Tanh(a) => E::new(Expr::Tanh(rec(a, memo))),
        Expr::Exp(a) => E::new(Expr::Exp(rec(a, memo))),
        Expr::Ln(a) => E::new(Expr::Ln(rec(a, memo))),
        Expr::Log2(a) => E::new(Expr::Log2(rec(a, memo))),
        Expr::Log10(a) => E::new(Expr::Log10(rec(a, memo))),
        Expr::Sqrt(a) => E::new(Expr::Sqrt(rec(a, memo))),
        Expr::Abs(a) => E::new(Expr::Abs(rec(a, memo))),
        Expr::Heaviside(a) => E::new(Expr::Heaviside(rec(a, memo))),
        Expr::Clamp(a, b, c) => E::new(Expr::Clamp(rec(a, memo), rec(b, memo), rec(c, memo))),
        Expr::Branch(a, b, c) => E::new(Expr::Branch(rec(a, memo), rec(b, memo), rec(c, memo))),
        Expr::Select { .. } => map_children(e, &mut |c| rec(c, memo)),
        Expr::Func { name, params, kind, args } => {
            let new_args = args.iter().map(|a| rec(a, memo)).collect();
            E::new(Expr::Func { name: name.clone(), params: params.clone(), kind: kind.clone(), args: new_args })
        }
    }
}

/// Like [`replace`] for a select target, but never descends into select
/// arms: a select nested in another select's arm belongs to that arm's
/// scope and is fused there.
fn replace_outside_arms(e: &E, target: &E, replacement: &E) -> E {
    if e == target {
        return replacement.clone();
    }
    if is_wide(e) {
        return e.clone();
    }
    match e.as_ref() {
        Expr::Select { index, arms, default } => E::new(Expr::Select {
            index: replace_outside_arms(index, target, replacement),
            arms: arms.clone(),
            default: default.clone(),
        }),
        Expr::Branch(q, a, b) => E::new(Expr::Branch(
            replace_outside_arms(q, target, replacement), a.clone(), b.clone())),
        _ => map_children(e, &mut |c| replace_outside_arms(c, target, replacement)),
    }
}

/// Every distinct select or branch node at this scope level, in
/// first-appearance order. Switches inside another switch's arms are
/// that arm's business.
fn collect_switches(e: &E, out: &mut Vec<E>) {
    if is_wide(e) {
        return;
    }
    let key = match e.as_ref() {
        Expr::Select { index, .. } => index,
        Expr::Branch(q, _, _) => q,
        _ => {
            for c in children(e) { collect_switches(c, out); }
            return;
        }
    };
    if !out.contains(e) {
        out.push(e.clone());
    }
    collect_switches(key, out);
}

/// Per switch, those of `switches` whose value has to be there first: the
/// ones in its key, and the ones in a `let` that it reads, in an arm say, or
/// that such a `let` reads.
fn switch_needs(switches: &[E], inters: &[Intermediate]) -> Vec<BTreeSet<usize>> {
    type Lets<'a> = HashMap<&'a str, (&'a E, Option<BTreeSet<usize>>)>;
    fn held(e: &E, switches: &[E]) -> BTreeSet<usize> {
        let mut found = Vec::new();
        collect_switches(e, &mut found);
        found.iter().filter_map(|f| switches.iter().position(|s| s == f)).collect()
    }
    fn through_lets(e: &E, switches: &[E], lets: &mut Lets) -> BTreeSet<usize> {
        let mut needs = BTreeSet::new();
        for name in e.free_vars() {
            let Some((expr, known)) = lets.get(name.as_str()) else { continue };
            let of_let = match known {
                Some(n) => n.clone(),
                None => {
                    let expr = *expr;
                    let mut n = held(expr, switches);
                    n.extend(through_lets(expr, switches, lets));
                    lets.get_mut(name.as_str()).expect("the let looked up above").1 = Some(n.clone());
                    n
                }
            };
            needs.extend(of_let);
        }
        needs
    }
    let mut lets: Lets = inters.iter().filter_map(Intermediate::as_let).map(|(n, e)| (n, (e, None))).collect();
    switches.iter().map(|s| {
        let (Expr::Select { index: key, .. } | Expr::Branch(key, _, _)) = s.as_ref() else { unreachable!() };
        let mut needs = held(key, switches);
        needs.extend(through_lets(s, switches, &mut lets));
        needs
    }).collect()
}

/// Whether one of the switches `from` has to come after one of `to`, by
/// `needs` and with every switch of a group in `groups` computed at once.
fn comes_after<'a>(
    from: &[usize], to: &[usize], needs: &[BTreeSet<usize>], groups: impl Iterator<Item = &'a [usize]> + Clone,
) -> bool {
    let mut seen = BTreeSet::new();
    let mut todo = from.to_vec();
    while let Some(m) = todo.pop() {
        for n in &needs[m] {
            for &n in groups.clone().find(|g| g.contains(n)).unwrap_or(std::slice::from_ref(n)) {
                if to.contains(&n) {
                    return true;
                }
                if seen.insert(n) {
                    todo.push(n);
                }
            }
        }
    }
    false
}

/// Every distinct precision scope at this scope level, in first-appearance
/// order: not inside a switch's arms (that arm's business) and not inside
/// another scope (already f64).
fn collect_wides(e: &E, out: &mut Vec<E>) {
    if is_wide(e) {
        if !out.contains(e) {
            out.push(e.clone());
        }
        return;
    }
    match e.as_ref() {
        Expr::Select { index, .. } => collect_wides(index, out),
        Expr::Branch(q, _, _) => collect_wides(q, out),
        _ => {
            for c in children(e) { collect_wides(c, out); }
        }
    }
}

/// Apply many `target -> replacement` substitutions to `e` in one memoized
/// traversal. A node structurally equal to a target is replaced wholesale;
/// other nodes are rebuilt around their substituted children, without
/// simplifying. A per-node pointer memo makes each shared subtree cost
/// once, so this does the work of N single-target passes in one walk.
///
/// `subs` is an ordered list: on a duplicate target the first pair wins, as if
/// the substitutions were applied in sequence. Targets match by exact
/// structural equality; a product is not matched by a subset of its factors,
/// which [`replace`] does. [`E::substitute`] is the simplifying form.
pub fn replace_many(e: &E, subs: &[(E, E)]) -> E {
    if subs.is_empty() {
        return e.clone();
    }
    let mut map: HashMap<&E, &E> = HashMap::with_capacity(subs.len());
    for (from, to) in subs {
        // or_insert, not insert: a repeated target keeps its FIRST replacement,
        // so the result matches applying `subs` in order. Rotation identities
        // make some targets structurally equal (e.g. dR[i][j]/d.. equals a plain
        // R[k][l]), and both replacement fields carry the same runtime value.
        map.entry(from).or_insert(to);
    }
    // Looking a node up hashes its whole subtree; only a node of a
    // target's shape is looked up.
    let shapes: std::collections::HashSet<Shape> = subs.iter().map(|(from, _)| shape(from)).collect();
    let mut memo: HashMap<*const Expr, E> = HashMap::new();
    replace_many_inner(e, &map, &shapes, &mut memo)
}

/// [`replace_many`] applied inside every [`with_wide`](crate::with_wide)
/// scope of `e` and nowhere else: what a precomputed value reads as when
/// the code around it is f64, such as the f64 copy of a cached rotation.
pub fn substitute_in_with_wide(e: &E, subs: &[(E, E)]) -> E {
    fn walk(e: &E, subs: &[(E, E)], memo: &mut HashMap<*const Expr, E>) -> E {
        let ptr = e.as_ref() as *const Expr;
        if let Some(r) = memo.get(&ptr) {
            return r.clone();
        }
        let r = match crate::with_wide_arg(e) {
            Some(inner) => crate::with_wide(replace_many(inner, subs)),
            None => map_children(e, &mut |c| walk(c, subs, memo)),
        };
        memo.insert(ptr, r.clone());
        r
    }
    if subs.is_empty() {
        return e.clone();
    }
    walk(e, subs, &mut HashMap::new())
}

/// The shallow identity of a node: its variant and, for a symbol, a
/// named constant or a function, its name.
type Shape = (std::mem::Discriminant<Expr>, Option<String>);

fn shape(e: &E) -> Shape {
    let name = match e.as_ref() {
        Expr::Sym(s) => Some(s.clone()),
        Expr::NamedConst { name, .. } | Expr::Func { name, .. } => Some(name.clone()),
        _ => None,
    };
    (std::mem::discriminant(e.as_ref()), name)
}

fn replace_many_inner(
    e: &E,
    map: &HashMap<&E, &E>,
    shapes: &std::collections::HashSet<Shape>,
    memo: &mut HashMap<*const Expr, E>,
) -> E {
    let ptr = e.as_ref() as *const Expr;
    if let Some(r) = memo.get(&ptr) {
        return r.clone();
    }
    let rec = |c: &E, memo: &mut HashMap<*const Expr, E>| replace_many_inner(c, map, shapes, memo);
    // A whole-node match takes precedence over descending into it.
    let result = if let Some(to) = shapes.contains(&shape(e)).then(|| map.get(e)).flatten() {
        (*to).clone()
    } else {
        match e.as_ref() {
            Expr::Sym(_) | Expr::Const(_) | Expr::NamedConst { .. } => e.clone(),
            Expr::Neg(a) => E::new(Expr::Neg(rec(a, memo))),
            Expr::Sin(a) => E::new(Expr::Sin(rec(a, memo))),
            Expr::Cos(a) => E::new(Expr::Cos(rec(a, memo))),
            Expr::Tan(a) => E::new(Expr::Tan(rec(a, memo))),
            Expr::Asin(a) => E::new(Expr::Asin(rec(a, memo))),
            Expr::Acos(a) => E::new(Expr::Acos(rec(a, memo))),
            Expr::Atan(a) => E::new(Expr::Atan(rec(a, memo))),
            Expr::Sinh(a) => E::new(Expr::Sinh(rec(a, memo))),
            Expr::Cosh(a) => E::new(Expr::Cosh(rec(a, memo))),
            Expr::Tanh(a) => E::new(Expr::Tanh(rec(a, memo))),
            Expr::Exp(a) => E::new(Expr::Exp(rec(a, memo))),
            Expr::Ln(a) => E::new(Expr::Ln(rec(a, memo))),
            Expr::Log2(a) => E::new(Expr::Log2(rec(a, memo))),
            Expr::Log10(a) => E::new(Expr::Log10(rec(a, memo))),
            Expr::Sqrt(a) => E::new(Expr::Sqrt(rec(a, memo))),
            Expr::Abs(a) => E::new(Expr::Abs(rec(a, memo))),
            Expr::Heaviside(a) => E::new(Expr::Heaviside(rec(a, memo))),
            Expr::Add(a, b) => E::new(Expr::Add(rec(a, memo), rec(b, memo))),
            Expr::Sub(a, b) => E::new(Expr::Sub(rec(a, memo), rec(b, memo))),
            Expr::Mul(a, b) => E::new(Expr::Mul(rec(a, memo), rec(b, memo))),
            Expr::Div(a, b) => E::new(Expr::Div(rec(a, memo), rec(b, memo))),
            Expr::Pow(a, b) => E::new(Expr::Pow(rec(a, memo), rec(b, memo))),
            Expr::Atan2(a, b) => E::new(Expr::Atan2(rec(a, memo), rec(b, memo))),
            Expr::Clamp(a, b, c) => E::new(Expr::Clamp(rec(a, memo), rec(b, memo), rec(c, memo))),
            Expr::Branch(a, b, c) => E::new(Expr::Branch(rec(a, memo), rec(b, memo), rec(c, memo))),
            Expr::Select { .. } => map_children(e, &mut |c| rec(c, memo)),
            Expr::Func { name, params, kind, args } => {
                let new_args = args.iter().map(|a| rec(a, memo)).collect();
                E::new(Expr::Func { name: name.clone(), params: params.clone(), kind: kind.clone(), args: new_args })
            }
        }
    };
    memo.insert(ptr, result.clone());
    result
}

/// Flatten a Mul tree into coefficient + list of non-constant factors.
fn flatten_mul_factors(e: &E) -> (f64, Vec<E>) {
    match e.as_ref() {
        Expr::Mul(a, b) => {
            let (ca, mut fa) = flatten_mul_factors(a);
            let (cb, fb) = flatten_mul_factors(b);
            fa.extend(fb);
            (ca * cb, fa)
        }
        Expr::Neg(a) => {
            let (c, f) = flatten_mul_factors(a);
            (-c, f)
        }
        Expr::Const(v) => (*v, vec![]),
        _ => (1.0, vec![e.clone()]),
    }
}

/// Build a Mul expression from coefficient and factors.
fn build_mul_from_factors(coeff: f64, factors: Vec<E>) -> E {
    if factors.is_empty() {
        return E::new(Expr::Const(coeff));
    }
    let mut iter = factors.into_iter();
    let mut result = iter.next().unwrap();
    for f in iter {
        result = E::new(Expr::Mul(result, f));
    }
    if coeff == 1.0 {
        result
    } else if coeff == -1.0 {
        E::new(Expr::Neg(result))
    } else {
        E::new(Expr::Mul(E::new(Expr::Const(coeff)), result))
    }
}

/// Common Subexpression Elimination.
///
/// Iteratively extracts repeated subexpressions, deepest first. Each
/// iteration: count all subexprs, pick the best candidate (deepest with
/// count >= 2), replace it everywhere, repeat until no more candidates.
/// Returns the named intermediates, in dependency order, and the
/// rewritten batch.
///
/// This is the flat form: every intermediate is a `let`, and a select's
/// arms count like the rest of the batch (as `branch` sides do), so work
/// shared by arms is hoisted above the select and the select itself is
/// rendered inline by `to_rust`. [`cse_scoped`] keeps each arm's work
/// inside the arm instead.
pub fn cse(exprs: &[E]) -> (Vec<(String, E)>, Vec<E>) {
    let mut counter = 0usize;
    let (inters, results) = cse_scope(exprs, &mut counter, false, "f64");
    let lets = inters.into_iter().map(|it| match it {
        Intermediate::Let { name, expr } => (name, expr),
        Intermediate::Match { .. } | Intermediate::Wide { .. } => unreachable!("flat cse never fuses"),
    }).collect();
    (lets, results)
}

/// [`cse`] with select arms as scopes.
///
/// A subexpression used only inside select arms is never hoisted above
/// the match; one used outside as well is hoisted once and reused inside.
/// Every select on one index across the batch fuses into a single
/// [`Intermediate::Match`] yielding one value per select (one that uses
/// another's value goes into a second match), and CSE runs
/// again inside each arm over that arm's values, so nested selects fuse
/// inside their arm the same way. Names are unique across the whole
/// result, nested scopes included. Returns the statements to emit, in
/// dependency order, and the rewritten batch. For a batch without selects
/// the result is [`cse`]'s, as `Let` statements. The
/// [`with_wide`](crate::with_wide) scopes fuse into f64 blocks; see
/// [`cse_scoped_wide`] for another wide scalar.
pub fn cse_scoped(exprs: &[E]) -> (Vec<Intermediate>, Vec<E>) {
    cse_scoped_wide(exprs, "f64")
}

/// [`cse_scoped`] with the [`with_wide`](crate::with_wide) scopes fused
/// into blocks of the scalar `wide_ft`, a Rust type path implementing
/// `arael::utils::Wide<T>` over the body's scalar `T`.
pub fn cse_scoped_wide(exprs: &[E], wide_ft: &str) -> (Vec<Intermediate>, Vec<E>) {
    let mut counter = 0usize;
    cse_scope(exprs, &mut counter, true, wide_ft)
}

/// [`cse_scoped_wide`] of `exprs` that are computed only where the condition
/// `q` is `>= 0`: the statements of `q` and `q` rewritten, to come before the
/// test, and the statements of `exprs` and `exprs` rewritten, to come behind
/// it. What is computed for `q` in any case is reused in `exprs`. All else is
/// behind the test, as in the arm of a [`branch`](crate::branch) on `q`.
///
/// ```
/// use arael_sym::{cse::cse_guarded, sin, symbols};
/// let (a, b, x) = symbols!(a, b, x);
/// let q = a * b;
/// let rows = [q.clone() * sin(x.clone()), sin(x) + 1.0];
/// let ((before, q), (behind, values)) = cse_guarded(&q, &rows, "f64");
/// // let __x0 = a * b; if __x0 >= 0 { let __x3 = x.sin(); [__x3 * __x0, __x3 + 1] }
/// assert_eq!((before[0].to_rust("f64"), q.to_string()), ("let __x0 = a * b;".into(), "__x0".into()));
/// assert_eq!(behind[0].to_rust("f64"), "let __x3 = x.sin();");
/// assert_eq!((values[0].to_string(), values[1].to_string()), ("__x3 * __x0".into(), "__x3 + 1".into()));
/// ```
#[allow(clippy::type_complexity)]
pub fn cse_guarded(q: &E, exprs: &[E], wide_ft: &str) -> ((Vec<Intermediate>, E), (Vec<Intermediate>, Vec<E>)) {
    if exprs.is_empty() {
        let (before, mut q) = cse_scoped_wide(std::slice::from_ref(q), wide_ft);
        return ((before, q.remove(0)), (vec![], vec![]));
    }
    // A branch on `q` each, with an other side of its own: no two are equal,
    // or equal to one in `exprs`, and all of them become one match.
    let guarded: Vec<E> = exprs.iter().enumerate()
        .map(|(i, e)| crate::branch(q.clone(), e.clone(), symbol(&format!("__off{i}"))))
        .collect();
    let (mut before, results) = cse_scoped_wide(&guarded, wide_ft);
    let results: Vec<String> = results.iter().map(E::to_string).collect();
    let at = before.iter().position(|it| it.names().contains(&results[0].as_str())).expect("the match of the branches");
    let Intermediate::Match { switch: Switch::Sign(q), names, mut arms, .. } = before.remove(at)
        else { unreachable!("a branch becomes a match on its sign") };
    let Arm { inters, values } = arms.remove(0);
    let values = results.iter()
        .map(|r| values[names.iter().position(|n| n == r).expect("one match for all")].clone())
        .collect();
    ((before, q), (inters, values))
}

fn cse_scope(exprs: &[E], counter: &mut usize, scoped: bool, wide_ft: &str) -> (Vec<Intermediate>, Vec<E>) {
    if exprs.is_empty() {
        return (vec![], vec![]);
    }

    let mut results = exprs.to_vec();
    let mut lets: Vec<(String, E)> = Vec::new();

    loop {
        // Count subexpressions across results AND intermediate definitions
        let mut facts = Facts::default();
        let counts = {
            let roots: Vec<&E> = results.iter().chain(lets.iter().map(|(_, e)| e)).collect();
            count_subexprs(&roots, scoped, &mut facts)
        };

        // Find the best candidate: used >= 2 times, cost >= 1, and at
        // least one symbol. Only expressions seen outside a select arm
        // are candidates; uses inside arms add to the savings (the value
        // exists above the match, so reusing it there is free) but never
        // make a candidate on their own. Symbol-free (constant)
        // subexpressions are never extracted: they cost nothing at
        // runtime (the compiler folds them), and hoisting one into its
        // own `let` strips the type context that unsuffixed literals in
        // generated code rely on (e.g. `let __x = 2.2e-16.powi(2);` is
        // an ambiguous numeric type, while the same expression inline
        // infers from its surroundings).
        // Rank by savings = (uses - 1) * cost -- how many ops we save;
        // then depth, to enable further extraction. The display string
        // as the final tie-break makes the choice a total order: HashMap
        // iteration order is randomized per instance, and max_by_key
        // keeps the LAST maximum it sees, so without it two identical
        // builds pick different candidates and emit differently-named/
        // ordered temporaries (nondeterministic generated code). Only
        // the candidates tied on savings and depth are rendered.
        let mut best_rank = (0usize, 0usize);
        let mut tied: Vec<E> = Vec::new();
        for (key, (o, i)) in counts {
            if o == 0 {
                continue;
            }
            let uses = o + i;
            if uses < 2 {
                continue;
            }
            let (_, cost, depth, has_symbol) = facts.of(&key.e);
            if cost < 1 || !has_symbol {
                continue;
            }
            let rank = ((uses - 1) * cost, depth);
            match rank.cmp(&best_rank) {
                std::cmp::Ordering::Greater => {
                    best_rank = rank;
                    tied = vec![key.e];
                }
                std::cmp::Ordering::Equal => tied.push(key.e),
                std::cmp::Ordering::Less => {}
            }
        }
        let subexpr = match tied.into_iter().max_by(|a, b| crate::fmt::display_cmp(a, b)) {
            Some(e) => e,
            None => break,
        };

        let var_name = format!("__x{}", *counter);
        *counter += 1;
        let var_sym = symbol(&var_name);

        // Replace in all results and in the existing intermediates'
        // definitions, one memo for the whole batch.
        let mut memo = Memo::new();
        for r in results.iter_mut() {
            *r = replace_memo(r, &subexpr, &var_sym, &mut memo);
        }
        for (_, expr) in lets.iter_mut() {
            *expr = replace_memo(expr, &subexpr, &var_sym, &mut memo);
        }

        lets.push((var_name, subexpr));
    }

    // Post-pass: extract common divisors as reciprocals.
    // If `/ x` appears 2+ times, extract `__xN = 1.0 / x` and replace
    // `a / x` with `a * __xN`. Same scope rule as above: a divisor seen
    // only inside arms is left to the arm's own pass.
    let divisor_counts = {
        let roots: Vec<&E> = results.iter().chain(lets.iter().map(|(_, e)| e)).collect();
        count_divisors(&roots, scoped, &mut Facts::default())
    };
    // Sort for determinism: HashMap iteration order would name and
    // order the reciprocal temporaries randomly across builds.
    let mut divisors: Vec<(E, usize)> = divisor_counts.into_iter()
        .filter(|(_, (o, _))| *o > 0)
        .map(|(key, (o, i))| (key.e, o + i))
        .collect();
    divisors.sort_by(|(a, _), (b, _)| crate::fmt::display_cmp(a, b));
    for (divisor, uses) in divisors {
        if uses >= 2 {
            let var_name = format!("__x{}", *counter);
            *counter += 1;
            let var_sym = symbol(&var_name);
            let recip = E::new(Expr::Div(E::new(Expr::Const(1.0)), divisor.clone()));
            let mut memo = Memo::new();
            for r in results.iter_mut() {
                *r = replace_divisor(r, &divisor, &var_sym, &mut memo);
            }
            for (_, expr) in lets.iter_mut() {
                *expr = replace_divisor(expr, &divisor, &var_sym, &mut memo);
            }
            lets.push((var_name, recip));
        }
    }

    let mut intermediates: Vec<Intermediate> = lets.into_iter()
        .map(|(name, expr)| Intermediate::Let { name, expr })
        .collect();

    // The flat form leaves selects in place for inline emission.
    if !scoped {
        return (topo_sort_intermediates(intermediates), results);
    }

    // Fuse: every precision scope at this level becomes one f64 block
    // computing all of their values, with its own CSE inside over the
    // widened expressions, and each scope is replaced by the name the
    // block binds. The scopes may sit in a switch's key or in a let;
    // never inside an arm (its own level) or another scope.
    let mut wides: Vec<E> = Vec::new();
    for r in &results {
        collect_wides(r, &mut wides);
    }
    for it in &intermediates {
        if let Intermediate::Let { expr, .. } = it {
            collect_wides(expr, &mut wides);
        }
    }
    if !wides.is_empty() {
        let names: Vec<String> = wides.iter().map(|_| {
            let n = format!("__w{}", *counter);
            *counter += 1;
            n
        }).collect();
        for (w, name) in wides.iter().zip(&names) {
            let sym = symbol(name);
            for r in results.iter_mut() {
                *r = replace_outside_arms(r, w, &sym);
            }
            for it in intermediates.iter_mut() {
                if let Intermediate::Let { expr, .. } = it {
                    *expr = replace_outside_arms(expr, w, &sym);
                }
            }
        }
        // A scope nested in one of these, in an arm of its match say, is
        // wide already.
        let inner: Vec<E> = wides.iter()
            .map(|w| {
                let arg = crate::with_wide_arg(w).expect("a collected scope");
                crate::widen_leaves(&crate::strip_with_wide(arg))
            })
            .collect();
        let witness = inner.iter()
            .filter_map(crate::narrow_witness)
            .collect::<BTreeSet<String>>()
            .into_iter()
            .next();
        let (inters, values) = cse_scope(&inner, counter, true, wide_ft);
        intermediates.push(Intermediate::Wide { names, witness, wide_ft: wide_ft.to_string(), inters, values });
    }

    // Fuse: every select at this scope level becomes part of one match
    // per (index, arm count, default presence), in first-appearance
    // order. Each member select is replaced by the name its match binds.
    // One that needs the value of another, in an arm say, cannot be in the
    // same match: it takes the next.
    let mut switches: Vec<E> = Vec::new();
    for r in &results {
        collect_switches(r, &mut switches);
    }
    for it in &intermediates {
        if let Intermediate::Let { expr, .. } = it {
            collect_switches(expr, &mut switches);
        }
    }
    let needs = switch_needs(&switches, &intermediates);
    // (switch, arm count, default present, the members' places in `switches`)
    let mut groups: Vec<(Switch, usize, bool, Vec<usize>)> = Vec::new();
    for (i, s) in switches.iter().enumerate() {
        let (switch, n_arms, has_default) = match s.as_ref() {
            Expr::Select { index, arms, default } =>
                (Switch::Index(index.clone()), arms.len(), default.is_some()),
            Expr::Branch(q, _, _) => (Switch::Sign(q.clone()), 1, true),
            _ => unreachable!(),
        };
        let all = groups.iter().map(|g| g.3.as_slice());
        let place = groups.iter().position(|(k, n, d, members)| {
            *k == switch && *n == n_arms && *d == has_default
                && !comes_after(&[i], members, &needs, all.clone())
                && !comes_after(members, &[i], &needs, all.clone())
        });
        match place {
            Some(g) => groups[g].3.push(i),
            None => groups.push((switch, n_arms, has_default, vec![i])),
        }
    }
    for (switch, n_arms, has_default, members) in groups {
        let members: Vec<&E> = members.iter().map(|&i| &switches[i]).collect();
        let names: Vec<String> = members.iter().map(|_| {
            let n = format!("__m{}", *counter);
            *counter += 1;
            n
        }).collect();
        for (m, name) in members.iter().zip(&names) {
            let sym = symbol(name);
            for r in results.iter_mut() {
                *r = replace_outside_arms(r, m, &sym);
            }
            for it in intermediates.iter_mut() {
                match it {
                    Intermediate::Let { expr, .. } => *expr = replace_outside_arms(expr, m, &sym),
                    // An earlier switch's key may hold this node; its
                    // arms are a scope of their own and are done already.
                    Intermediate::Match { switch: sw, .. } => {
                        let key = sw.expr_mut();
                        *key = replace_outside_arms(key, m, &sym);
                    }
                    // A precision block's inside is a scope of its own
                    // and holds no switch of this level.
                    Intermediate::Wide { .. } => {}
                }
            }
        }
        let parts = |m: &E| -> (Vec<E>, Option<E>) {
            match m.as_ref() {
                Expr::Select { arms, default, .. } => (arms.clone(), default.clone()),
                Expr::Branch(_, a, b) => (vec![a.clone()], Some(b.clone())),
                _ => unreachable!(),
            }
        };
        let arms: Vec<Arm> = (0..n_arms).map(|k| {
            let exprs: Vec<E> = members.iter().map(|m| parts(m).0[k].clone()).collect();
            let (inters, values) = cse_scope(&exprs, counter, true, wide_ft);
            Arm { inters, values }
        }).collect();
        let default = has_default.then(|| {
            let exprs: Vec<E> = members.iter().map(|m| parts(m).1.unwrap()).collect();
            let (inters, values) = cse_scope(&exprs, counter, true, wide_ft);
            Arm { inters, values }
        });
        intermediates.push(Intermediate::Match { switch, names, arms, default });
    }

    // Topological sort: ensure each intermediate is defined before it's used.
    let intermediates = topo_sort_intermediates(intermediates);
    (intermediates, results)
}

/// Replace `a / divisor` with `a * replacement` in expression `e`.
fn replace_divisor(e: &E, divisor: &E, replacement: &E, memo: &mut Memo) -> E {
    let ptr = e.as_ref() as *const Expr;
    if let Some((_, r)) = memo.get(&ptr) {
        return r.clone();
    }
    let result = replace_divisor_uncached(e, divisor, replacement, memo);
    memo.insert(ptr, (e.clone(), result.clone()));
    result
}

fn replace_divisor_uncached(e: &E, divisor: &E, replacement: &E, memo: &mut Memo) -> E {
    let rec = |c: &E, memo: &mut Memo| replace_divisor(c, divisor, replacement, memo);
    match e.as_ref() {
        Expr::Div(a, b) if b == divisor => {
            let a2 = rec(a, memo);
            E::new(Expr::Mul(a2, replacement.clone()))
        }
        Expr::Sym(_) | Expr::Const(_) | Expr::NamedConst { .. } => e.clone(),
        Expr::Neg(a) => E::new(Expr::Neg(rec(a, memo))),
        Expr::Add(a, b) => E::new(Expr::Add(rec(a, memo), rec(b, memo))),
        Expr::Sub(a, b) => E::new(Expr::Sub(rec(a, memo), rec(b, memo))),
        Expr::Mul(a, b) => E::new(Expr::Mul(rec(a, memo), rec(b, memo))),
        Expr::Div(a, b) => E::new(Expr::Div(rec(a, memo), rec(b, memo))),
        Expr::Pow(a, b) => E::new(Expr::Pow(rec(a, memo), rec(b, memo))),
        Expr::Atan2(a, b) => E::new(Expr::Atan2(rec(a, memo), rec(b, memo))),
        Expr::Sin(a) => E::new(Expr::Sin(rec(a, memo))),
        Expr::Cos(a) => E::new(Expr::Cos(rec(a, memo))),
        Expr::Tan(a) => E::new(Expr::Tan(rec(a, memo))),
        Expr::Asin(a) => E::new(Expr::Asin(rec(a, memo))),
        Expr::Acos(a) => E::new(Expr::Acos(rec(a, memo))),
        Expr::Atan(a) => E::new(Expr::Atan(rec(a, memo))),
        Expr::Sinh(a) => E::new(Expr::Sinh(rec(a, memo))),
        Expr::Cosh(a) => E::new(Expr::Cosh(rec(a, memo))),
        Expr::Tanh(a) => E::new(Expr::Tanh(rec(a, memo))),
        Expr::Exp(a) => E::new(Expr::Exp(rec(a, memo))),
        Expr::Ln(a) => E::new(Expr::Ln(rec(a, memo))),
        Expr::Log2(a) => E::new(Expr::Log2(rec(a, memo))),
        Expr::Log10(a) => E::new(Expr::Log10(rec(a, memo))),
        Expr::Sqrt(a) => E::new(Expr::Sqrt(rec(a, memo))),
        Expr::Abs(a) => E::new(Expr::Abs(rec(a, memo))),
        Expr::Heaviside(a) => E::new(Expr::Heaviside(rec(a, memo))),
        Expr::Clamp(a, b, c) => E::new(Expr::Clamp(rec(a, memo), rec(b, memo), rec(c, memo))),
        Expr::Branch(a, b, c) => E::new(Expr::Branch(rec(a, memo), rec(b, memo), rec(c, memo))),
        Expr::Select { .. } => map_children(e, &mut |c| rec(c, memo)),
        Expr::Func { name, params, kind, args } => {
            let new_args = args.iter().map(|a| rec(a, memo)).collect();
            E::new(Expr::Func { name: name.clone(), params: params.clone(), kind: kind.clone(), args: new_args })
        }
    }
}

/// Topological sort of intermediates so dependencies come first.
fn topo_sort_intermediates(intermediates: Vec<Intermediate>) -> Vec<Intermediate> {
    use std::collections::HashSet;

    let names: HashSet<String> = intermediates.iter()
        .flat_map(|it| it.names().into_iter().map(str::to_string)).collect();

    // Build dependency graph: for each intermediate, which other intermediates
    // does it reference? Sorted: HashSet iteration order would randomize the
    // dependents lists and with them the emitted definition order.
    let deps: Vec<Vec<String>> = intermediates.iter().map(|it| {
        let vars = it.free_vars();
        let mut d: Vec<String> = vars.into_iter().filter(|v| names.contains(v)).collect();
        d.sort();
        d
    }).collect();

    // Kahn's algorithm
    let n = intermediates.len();
    let name_to_idx: HashMap<String, usize> = intermediates.iter().enumerate()
        .flat_map(|(i, it)| it.names().into_iter().map(move |n| (n.to_string(), i))).collect();

    let mut in_degree = vec![0usize; n];
    let mut dependents: Vec<Vec<usize>> = vec![vec![]; n];
    for (i, dep_set) in deps.iter().enumerate() {
        for dep_name in dep_set {
            if let Some(&j) = name_to_idx.get(dep_name) {
                in_degree[i] += 1;
                dependents[j].push(i);
            }
        }
    }

    let mut queue: Vec<usize> = (0..n).filter(|&i| in_degree[i] == 0).collect();
    let mut sorted = Vec::with_capacity(n);

    while let Some(idx) = queue.pop() {
        sorted.push(idx);
        for &dep in &dependents[idx] {
            in_degree[dep] -= 1;
            if in_degree[dep] == 0 {
                queue.push(dep);
            }
        }
    }

    // A cycle would make the queue dry up early and the tail of the
    // definitions silently vanish from the generated code.
    assert_eq!(sorted.len(), n,
        "CSE topological sort dropped definitions: dependency cycle among intermediates");

    sorted.into_iter().map(|i| intermediates[i].clone()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{symbol, cached};

    #[test]
    fn replace_many_agrees_with_sequential() {
        let (x, y, z) = (symbol("x"), symbol("y"), symbol("z"));
        let (a, b) = (symbol("a"), symbol("b"));
        // A shared cached() subtree plus a bare symbol, both substitution targets.
        let cxy = cached(x.clone() * y.clone());
        let expr = cxy.clone() * z.clone() + cxy.clone() / z.clone();

        let subs = [(cxy.clone(), a.clone()), (z.clone(), b.clone())];
        let got = replace_many(&expr, &subs);

        // Sequential reference: two single-target passes.
        let seq = replace(&replace(&expr, &cxy, &a), &z, &b);
        assert_eq!(got, seq);
        assert!(!format!("{}", got).contains("cached"));
    }

    #[test]
    fn replace_matches_a_product_target_by_its_factors() {
        let (x, y, z, a) = (symbol("x"), symbol("y"), symbol("z"), symbol("a"));
        // Built by hand so x * y is not a node of the tree.
        let expr = E::new(Expr::Mul(E::new(Expr::Mul(x.clone(), z.clone())), y.clone()));
        let target = E::new(Expr::Mul(x.clone(), y.clone()));
        let got = replace(&expr, &target, &a);
        let want: std::collections::HashSet<String> =
            ["a", "z"].iter().map(|s| s.to_string()).collect();
        assert_eq!(got.symbols(), want);
        let vars = HashMap::from([("z", 5.0), ("a", 7.0)]);
        assert_eq!(got.eval(&vars).unwrap(), 35.0);
    }

    #[test]
    fn replace_many_whole_node_match_does_not_descend() {
        // cached(x) matches as a whole; the inner x is not separately rewritten.
        let x = symbol("x");
        let cx = cached(x.clone());
        let subs = [(cx.clone(), symbol("field")), (x.clone(), symbol("wrong"))];
        assert_eq!(replace_many(&cx, &subs), symbol("field"));
    }

    #[test]
    fn replace_many_first_duplicate_target_wins() {
        // A target repeated with different replacements keeps the first, matching
        // sequential application in list order. Rotation identities make some
        // matrix entries and derivative entries structurally equal, so this case
        // is real.
        let x = symbol("x");
        let subs = [(x.clone(), symbol("first")), (x.clone(), symbol("second"))];
        assert_eq!(replace_many(&x, &subs), symbol("first"));
    }

    #[test]
    fn replace_many_empty_is_identity() {
        let e = symbol("x") + symbol("y");
        assert_eq!(replace_many(&e, &[]), e);
    }

    // --- select arms as scopes, selects fused per index ---

    use crate::{constant, select, sqrt};

    /// (key expression, names, arms, default) of a fused switch.
    fn the_match(it: &Intermediate) -> (&E, &[String], &[Arm], Option<&Arm>) {
        match it {
            Intermediate::Match { switch, names, arms, default } =>
                (switch.expr(), names, arms, default.as_ref()),
            _ => panic!("expected a match, got {it}"),
        }
    }

    fn the_switch(it: &Intermediate) -> &Switch {
        match it {
            Intermediate::Match { switch, .. } => switch,
            _ => panic!("expected a match, got {it}"),
        }
    }

    #[test]
    fn select_arm_only_work_stays_in_its_arm() {
        // rho and rho' both select on k; sqrt(x*y) is shared by their
        // arm 1 only. It must be computed inside that arm, once, and
        // nothing may be hoisted above the match.
        let (k, x, y) = (symbol("k"), symbol("x"), symbol("y"));
        let root = sqrt(x.clone() * y.clone());
        let rho = select(k.clone(), vec![x.clone(), constant(2.0) * root.clone() - y.clone()], None);
        let w = select(k.clone(), vec![constant(1.0), y.clone() / root.clone()], None);
        let (inters, results) = cse_scoped(&[rho, w]);
        assert_eq!(inters.len(), 1, "{inters:?}");
        let (index, names, arms, default) = the_match(&inters[0]);
        assert_eq!(*index, k);
        assert_eq!(names, ["__m0", "__m1"]);
        assert!(default.is_none());
        assert_eq!(results, vec![symbol("__m0"), symbol("__m1")]);
        assert!(arms[0].inters.is_empty());
        assert_eq!(arms[0].values, vec![x.clone(), constant(1.0)]);
        assert_eq!(arms[1].inters.len(), 1);
        assert_eq!(arms[1].inters[0].as_let().unwrap().1, &root);
        let code = inters[0].to_rust("");
        assert!(code.starts_with("let (__m0, __m1) = { let __sel = k.select_index(); match __sel { 0 => (x, 1.0), 1 => { let __x2 = (x * y).sqrt(); "), "{code}");
        assert!(code.ends_with("_ => panic!(\"select index {} out of range 0..2\", __sel) } };"), "{code}");
    }

    #[test]
    fn select_work_also_used_outside_is_hoisted_once() {
        // sqrt(x) is used above the match and inside an arm: hoist it
        // once and reuse it inside.
        let (k, x) = (symbol("k"), symbol("x"));
        let e = sqrt(x.clone()) + select(k.clone(), vec![sqrt(x.clone()), constant(1.0)], None);
        let (inters, results) = cse_scoped(&[e]);
        assert_eq!(inters.len(), 2, "{inters:?}");
        assert_eq!(inters[0].as_let().unwrap(), ("__x0", &sqrt(x.clone())));
        let (_, names, arms, _) = the_match(&inters[1]);
        assert_eq!(names, ["__m1"]);
        assert_eq!(arms[0].values, vec![symbol("__x0")]);
        assert_eq!(format!("{}", results[0]), "__x0 + __m1");
    }

    #[test]
    fn selects_on_different_indices_are_separate_matches() {
        let (k, j, x, y) = (symbol("k"), symbol("j"), symbol("x"), symbol("y"));
        let e = select(k.clone(), vec![x.clone(), y.clone()], None)
            + select(j.clone(), vec![x.clone(), y.clone()], None);
        let (inters, results) = cse_scoped(&[e]);
        assert_eq!(inters.len(), 2);
        let mut indices = vec![the_match(&inters[0]).0.clone(), the_match(&inters[1]).0.clone()];
        indices.sort_by_key(|i| format!("{i}"));
        assert_eq!(indices, vec![j, k]);
        assert_eq!(format!("{}", results[0]), "__m0 + __m1");
    }

    #[test]
    fn nested_select_fuses_inside_its_arm() {
        let (k, j, a, b, c) = (symbol("k"), symbol("j"), symbol("a"), symbol("b"), symbol("c"));
        let inner = select(j.clone(), vec![a.clone() * b.clone(), a.clone() * b.clone() + constant(1.0)], None);
        let e = select(k.clone(), vec![inner, c.clone()], None);
        let (inters, results) = cse_scoped(&[e]);
        assert_eq!(inters.len(), 1);
        let (index, names, arms, _) = the_match(&inters[0]);
        assert_eq!(*index, k);
        assert_eq!(names, ["__m0"]);
        assert_eq!(results, vec![symbol("__m0")]);
        // Arm 0 holds the inner match; arm 1 is the bare value.
        assert_eq!(arms[0].inters.len(), 1);
        let (inner_index, inner_names, inner_arms, _) = the_match(&arms[0].inters[0]);
        assert_eq!(*inner_index, j);
        assert_eq!(inner_names, ["__m1"]);
        assert_eq!(inner_arms[0].values, vec![a.clone() * b.clone()]);
        assert_eq!(arms[0].values, vec![symbol("__m1")]);
        assert!(arms[1].inters.is_empty());
        assert_eq!(arms[1].values, vec![c]);
    }

    #[test]
    fn select_default_arm_is_rendered_not_panic() {
        let (k, x, y) = (symbol("k"), symbol("x"), symbol("y"));
        let (inters, _) = cse_scoped(&[select(k, vec![x], Some(y))]);
        assert_eq!(inters[0].to_rust(""),
            "let __m0 = { let __sel = k.select_index(); match __sel { 0 => x, _ => y } };");
        assert_eq!(format!("{}", inters[0]), "let __m0 = match k { 0 => x, _ => y };");
    }

    #[test]
    fn fused_match_renders_a_tuple() {
        let (k, x, y) = (symbol("k"), symbol("x"), symbol("y"));
        let (inters, results) = cse_scoped(&[
            select(k.clone(), vec![x.clone(), y.clone()], None),
            select(k, vec![y, x], None),
        ]);
        assert_eq!(results, vec![symbol("__m0"), symbol("__m1")]);
        assert_eq!(inters[0].to_rust(""),
            "let (__m0, __m1) = { let __sel = k.select_index(); match __sel { \
             0 => (x, y), 1 => (y, x), _ => panic!(\"select index {} out of range 0..2\", __sel) } };");
        assert_eq!(format!("{}", inters[0]),
            "let (__m0, __m1) = match k { 0 => (x, y), 1 => (y, x), _ => panic };");
    }

    #[test]
    fn select_hoisted_when_repeated_whole() {
        // The same select in two outputs is one hoisted value, and its
        // match defines that value.
        let (k, x, y) = (symbol("k"), symbol("x"), symbol("y"));
        let s = select(k.clone(), vec![x.clone(), y.clone()], None);
        let (inters, results) = cse_scoped(&[s.clone() * x.clone(), s * y.clone()]);
        // Match first (defines __m1), then the let it feeds.
        assert_eq!(*the_match(&inters[0]).0, k);
        assert_eq!(inters[1].as_let().unwrap(), ("__x0", &symbol("__m1")));
        assert_eq!(format!("{}", results[0]), "x * __x0");
        assert_eq!(format!("{}", results[1]), "y * __x0");
    }

    #[test]
    fn loss_kernels_and_weight_fuse_into_one_match() {
        // A robust loss selecting per kind and its weight rho'(s): one
        // match; inside the Huber arm its two branches fuse on k2 - s
        // into one if, with the square root on the else side only; the
        // Cauchy reciprocal inside the Cauchy arm only. This is the
        // SYM.md example; keep the two in step.
        let (k, s, k2) = (symbol("k"), symbol("s"), symbol("k2"));
        let rho = select(k, vec![
            s.clone(),
            crate::loss_huber(s.clone(), k2.clone()),
            crate::loss_cauchy(s.clone(), k2),
        ], None);
        let w = rho.diff("s");
        let (inters, simplified) = cse_scoped(&[rho, w]);
        assert_eq!(inters.len(), 1);
        assert_eq!(format!("{} {}", simplified[0], simplified[1]), "__m0 __m1");
        let code = inters[0].to_rust("f64");
        assert_eq!(code,
            "let (__m0, __m1) = { let __sel = k.select_index(); match __sel { \
             0 => (s, 1.0_f64), \
             1 => { let __x2 = k2 - s; \
             let (__m3, __m4) = if __x2 >= 0.0 { (s, 1.0_f64) } \
             else { let __x5 = (k2 * s).sqrt(); (-k2 + 2.0_f64 * __x5, k2 / __x5) }; \
             (__m3, __m4) }, \
             2 => { let __x6 = s / k2; (k2 * arael::utils::ln_1p(__x6), 1.0_f64 / (__x6 + 1.0_f64)) }, \
             _ => panic!(\"select index {} out of range 0..3\", __sel) } };");
    }

    #[test]
    fn flat_cse_keeps_its_shape_and_hoists_across_arms() {
        // The flat form: plain (name, expr) lets, arms transparent, the
        // select left in place for inline emission.
        let (k, x, y) = (symbol("k"), symbol("x"), symbol("y"));
        let root = sqrt(x.clone() * y.clone());
        let rho = select(k.clone(), vec![x.clone(), root.clone()], None);
        let w = select(k, vec![constant(1.0), root.clone() + constant(1.0)], None);
        let (lets, results) = cse(&[rho, w]);
        assert_eq!(lets, vec![("__x0".to_string(), root)]);
        assert!(matches!(results[0].as_ref(), Expr::Select { .. }));
        assert!(results[0].to_rust("").starts_with("{ let __sel = k.select_index(); match __sel { 0 => x, 1 => __x0, "));
    }

    #[test]
    fn branch_sides_are_scopes_and_fuse_on_the_condition() {
        // Huber alone: rho and rho' branch on k2 - s. The condition is
        // shared above (hoisted once), the two branches fuse into one
        // if, and the square root sits on the else side only.
        let (s, k2) = (symbol("s"), symbol("k2"));
        let rho = crate::loss_huber(s.clone(), k2.clone());
        let w = rho.diff("s");
        let (inters, results) = cse_scoped(&[rho, w]);
        assert_eq!(inters.len(), 2, "{inters:?}");
        assert_eq!(inters[0].to_rust(""), "let __x0 = k2 - s;");
        assert!(matches!(the_switch(&inters[1]), Switch::Sign(_)));
        assert_eq!(inters[1].to_rust(""),
            "let (__m1, __m2) = if __x0 >= 0.0 { (s, 1.0) } \
             else { let __x3 = (k2 * s).sqrt(); (-k2 + 2.0 * __x3, k2 / __x3) };");
        assert_eq!(results, vec![symbol("__m1"), symbol("__m2")]);
    }

    #[test]
    fn piecewise_emits_nested_ifs() {
        let (x, a0, a1, a2, b0, b1) = (symbol("x"), symbol("a0"), symbol("a1"),
            symbol("a2"), symbol("b0"), symbol("b1"));
        let e = crate::piecewise(x, vec![a0, a1, a2], vec![b0, b1]);
        let (inters, results) = cse_scoped(&[e]);
        assert_eq!(results, vec![symbol("__m0")]);
        assert_eq!(inters.len(), 1);
        assert_eq!(inters[0].to_rust(""),
            "let __m0 = if b0 - x >= 0.0 { a0 } \
             else { let __m1 = if b1 - x >= 0.0 { a1 } else { a2 }; __m1 };");
    }

    #[test]
    fn select_and_branch_nest_either_way() {
        let (q, k, x, y, z) = (symbol("q"), symbol("k"), symbol("x"), symbol("y"), symbol("z"));
        let e = crate::branch(q.clone(), select(k.clone(), vec![x.clone(), y.clone()], None), z.clone());
        let (inters, _) = cse_scoped(&[e]);
        assert!(matches!(the_switch(&inters[0]), Switch::Sign(_)));
        let then_side = &the_match(&inters[0]).2[0];
        assert!(matches!(the_switch(&then_side.inters[0]), Switch::Index(_)));

        let e = select(k, vec![crate::branch(q, x, y), z], None);
        let (inters, _) = cse_scoped(&[e]);
        assert!(matches!(the_switch(&inters[0]), Switch::Index(_)));
        let arm0 = &the_match(&inters[0]).2[0];
        assert!(matches!(the_switch(&arm0.inters[0]), Switch::Sign(_)));
    }

    #[test]
    fn flat_cse_hoists_across_branch_sides_as_before() {
        let (s, k2) = (symbol("s"), symbol("k2"));
        let rho = crate::loss_huber(s.clone(), k2);
        let w = rho.diff("s");
        let (lets, results) = cse(&[rho, w]);
        let hoisted: Vec<String> = lets.iter().map(|(_, e)| format!("{e}")).collect();
        assert!(hoisted.iter().any(|e| e.starts_with("sqrt(")), "{hoisted:?}");
        assert!(results.iter().all(|r| matches!(r.as_ref(), Expr::Branch(..))));
    }

    #[test]
    fn divisor_inside_arm_only_is_not_hoisted() {
        // 1/z twice inside one arm is that arm's reciprocal; nothing above.
        let (k, x, y, z) = (symbol("k"), symbol("x"), symbol("y"), symbol("z"));
        let e = select(k, vec![x.clone() / z.clone() + y.clone() / z.clone(), x.clone()], None);
        let (inters, _) = cse_scoped(&[e]);
        assert_eq!(inters.len(), 1);
        let arms = the_match(&inters[0]).2;
        assert_eq!(arms[0].inters.len(), 1);
        assert_eq!(arms[0].inters[0].as_let().unwrap().1, &(constant(1.0) / z));
    }

    // --- with_wide: an opaque scope in another scalar ---

    /// The derivative drops the scope; a scope around a symbol, a
    /// constant expression or another scope simplifies away.
    #[test]
    fn with_wide_differentiates_through_and_folds() {
        let (x, y) = (symbol("x"), symbol("y"));
        let e = crate::with_wide(x.clone() * x.clone() + y.clone());
        assert_eq!(format!("{}", e.diff("x")), "2 * x");
        assert_eq!(crate::with_wide(x.clone()).simplify(), x.clone());
        assert_eq!(crate::with_wide(constant(2.0) * constant(3.0)).simplify(), constant(6.0));
        let nested = crate::with_wide(crate::with_wide(x.clone() * y.clone()) + y.clone()).simplify();
        assert!(crate::with_wide_arg(&nested).is_some());
        assert_eq!(format!("{nested}"), format!("{}", crate::with_wide(x * y.clone() + y)));
    }

    /// Scopes fuse into one f64 block that shares their work; nothing of
    /// theirs is hoisted outside, not even a subexpression that the plain
    /// part of the batch also uses, and the block reads its leaves widened
    /// and narrows its values through one of them.
    #[test]
    fn with_wide_scopes_fuse_into_one_opaque_block() {
        let (a, b, c) = (symbol("a"), symbol("b"), symbol("c"));
        let ab = a.clone() * b.clone();
        let exprs = [
            crate::with_wide(ab.clone() + c.clone()),
            crate::with_wide(ab.clone() - c.clone()),
            ab.clone() * c.clone(),
            ab.clone() + a.clone(),
        ];
        let (inters, results) = cse_scoped(&exprs);
        let wide = inters.iter().find(|it| matches!(it, Intermediate::Wide { .. }))
            .expect("one fused block");
        let Intermediate::Wide { names, witness, inters: inner, values, .. } = wide else { unreachable!() };
        assert_eq!(names.len(), 2);
        assert_eq!(witness.as_deref(), Some("a"));
        assert_eq!(values.len(), 2);
        // Inside: the widened product hoisted once, in f64, over widened
        // leaves; the plain batch hoists its own a * b, which the block
        // does not use.
        let inner_text: Vec<String> = inner.iter().map(|it| it.to_rust("f64")).collect();
        assert!(inner_text.iter().any(|t| t.contains("<f64 as arael::utils::Wide<_>>::widen(a) * <f64 as arael::utils::Wide<_>>::widen(b)")),
            "{inner_text:?}");
        let outer: Vec<String> = inters.iter()
            .filter_map(|it| it.as_let().map(|(n, e)| format!("{n} = {e}"))).collect();
        let outer_ab = inters.iter()
            .find_map(|it| it.as_let().filter(|(_, e)| format!("{e}") == "a * b").map(|(n, _)| n.to_string()))
            .unwrap_or_else(|| panic!("the plain part hoists a * b: {outer:?}"));
        assert!(!inner_text.iter().any(|t| t.contains(&outer_ab)),
            "the block must not read the outer let {outer_ab}: {inner_text:?}");
        // The block's statement: f64 inside, narrowed through `a`. The
        // block's own hoisted names are wide already and must not be
        // widened again (an f32 `widen` of a wide value).
        let stmt = wide.to_rust("");
        assert!(stmt.starts_with("let (__w"), "{stmt}");
        assert!(stmt.contains("arael::utils::narrow("), "{stmt}");
        assert!(stmt.contains(", a)"), "{stmt}");
        assert!(!stmt.contains("widen(__x"), "a hoisted wide value widened again: {stmt}");
        // The results refer to the block's names.
        assert!(matches!(results[0].as_ref(), Expr::Sym(n) if n.starts_with("__w")));
        assert!(matches!(results[1].as_ref(), Expr::Sym(n) if n.starts_with("__w")));
    }

    /// Inline emission, without the scoped CSE: the widened inside and the
    /// narrowing in one expression.
    #[test]
    fn with_wide_emits_inline_when_not_fused() {
        let (a, b) = (symbol("a"), symbol("b"));
        let e = crate::with_wide(a.clone() * b + constant(1.0));
        assert_eq!(e.to_rust("f32"),
            "arael::utils::narrow(<f64 as arael::utils::Wide<_>>::widen(a) * <f64 as arael::utils::Wide<_>>::widen(b) + 1.0_f64, a)");
        // A scope inside a branch arm belongs to the arm and fuses there.
        let g = crate::branch(a.clone(), e.clone(), constant(0.0));
        let (inters, _) = cse_scoped(&[g]);
        let arm0 = &the_match(&inters[0]).2[0];
        assert!(arm0.inters.iter().any(|it| matches!(it, Intermediate::Wide { .. })), "{inters:?}");
    }

    /// A `wide` leaf is a value already in the wide scalar: read as it is,
    /// and not the symbol the scope narrows through, even when its name
    /// sorts first.
    #[test]
    fn with_wide_wide_leaves_are_wide_reads() {
        let (aa, b) = (symbol("aa"), symbol("b"));
        let e = crate::with_wide(crate::wide(aa) * b + constant(1.0));
        assert_eq!(e.to_rust("f32"),
            "arael::utils::narrow(<f64 as arael::utils::Wide<_>>::widen(b) * aa + 1.0_f64, b)");
        let (inters, _) = cse_scoped(&[e]);
        let Intermediate::Wide { witness, .. } = &inters[0] else { panic!("{inters:?}") };
        assert_eq!(witness.as_deref(), Some("b"));
        let stmt = inters[0].to_rust("f32");
        assert!(stmt.contains("<f64 as arael::utils::Wide<_>>::widen(b) * aa"), "{stmt}");
        assert!(stmt.contains(", b)"), "{stmt}");
    }

    /// Another wide scalar: the block is that type throughout, its leaves
    /// widened into it, its literals written through `WideScalar`, its
    /// values narrowed back through the witness.
    #[test]
    fn with_wide_takes_the_wide_scalar_it_is_given() {
        let (a, b) = (symbol("a"), symbol("b"));
        let e = crate::with_wide(a.clone() * b + constant(1.5));
        let (inters, _) = cse_scoped_wide(&[e], "arael::utils::df32");
        let Intermediate::Wide { wide_ft, .. } = &inters[0] else { panic!("{inters:?}") };
        assert_eq!(wide_ft, "arael::utils::df32");
        let stmt = inters[0].to_rust("f32");
        assert!(stmt.contains("<arael::utils::df32 as arael::utils::Wide<_>>::widen(a)"), "{stmt}");
        assert!(stmt.contains("<arael::utils::df32 as arael::utils::WideScalar>::from_f64(1.5_f64)"), "{stmt}");
        assert!(stmt.contains("arael::utils::narrow(") && stmt.contains(", a)"), "{stmt}");
        assert!(!stmt.contains("_f32") && !stmt.contains("1.5_f64, "), "{stmt}");
    }

    /// `substitute_in_with_wide` rewrites inside scopes only. A derivative
    /// drops the scope, so a code generator differentiates first and
    /// substitutes after: the derivative then reads the plain symbol.
    #[test]
    fn substitute_in_with_wide_touches_scopes_only() {
        let (r, p) = (symbol("r"), symbol("p"));
        let e = crate::with_wide(r.clone() * p.clone()) + r.clone();
        let subs = [(r.clone(), crate::wide(symbol("r_wide")))];
        let s = substitute_in_with_wide(&e, &subs);
        assert_eq!(format!("{s}"), "r + with_wide(p * wide(r_wide))");
        assert_eq!(format!("{}", substitute_in_with_wide(&e.diff("p"), &subs)), "r");
        assert_eq!(format!("{}", s.diff("p")), "wide(r_wide)");
        assert_eq!(substitute_in_with_wide(&e, &[]), e);
    }

    /// A scope that reads f64 caches and constants alone has no symbol to
    /// narrow through and names the type, also for a value that is a
    /// local of the block.
    #[test]
    fn with_wide_of_wide_leaves_alone_narrows_by_type() {
        let narrow = "<f64 as arael::utils::Wide<f32>>::narrow(";
        let a = crate::wide(symbol("a"));
        let e = crate::with_wide(a.clone() * constant(2.0));
        assert!(e.to_rust("f32").starts_with(narrow), "{}", e.to_rust("f32"));
        let (inters, _) = cse_scoped(&[e]);
        assert!(inters[0].to_rust("f32").contains(narrow), "{inters:?}");
        let p = a * crate::wide(symbol("b"));
        let (inters, _) = cse_scoped(&[crate::with_wide(p.clone() - crate::sqrt(p))]);
        let code = inters[0].to_rust("f32");
        assert!(code.contains("let __x") && code.contains(narrow), "{code}");
        // a constant takes its type from where it is used
        let (inters, _) = cse_scoped(&[crate::with_wide(crate::identity(constant(2.0)))]);
        assert!(inters.iter().all(|i| !i.to_rust("f32").contains("narrow")), "{inters:?}");
    }

    /// A scope in a term or in an arm of another scope is wide already:
    /// one block, narrowed once per value.
    #[test]
    fn a_scope_nested_in_a_scope_is_one_block() {
        let (a, b, c, k) = (symbol("a"), symbol("b"), symbol("c"), symbol("k"));
        let inner = crate::with_wide(a.clone() * b);
        for e in [
            crate::with_wide(inner.clone() * c.clone() - k.clone()),
            crate::with_wide(crate::select(k.clone(), vec![inner.clone() * c.clone(), a.clone()], None) - c.clone()),
            crate::with_wide(crate::branch(k, inner * c.clone(), a) - c),
        ] {
            let (inters, _) = cse_scoped(&[e]);
            let code: String = inters.iter().map(|i| i.to_rust("f32")).collect();
            assert_eq!(code.matches("narrow(").count(), 1, "{code}");
        }
    }

    /// `x` squared plus itself, `depth` times over: a few nodes per level
    /// as a DAG, exponentially many as a tree.
    fn shared_chain(depth: usize) -> E {
        let mut e = symbol("x");
        for _ in 0..depth {
            e = e.clone() * e.clone() + e.clone();
        }
        e
    }

    /// Widening a scope's leaves keeps the sharing of its expression: a
    /// node rebuilt along every path to it unfolds the DAG into a tree,
    /// and a scope with a deep body then takes minutes to emit.
    #[test]
    fn widening_leaves_does_not_unfold_shared_nodes() {
        let e = shared_chain(16);
        let widened = crate::widen_leaves(&e);
        // every node rebuilt once, and the one symbol under its `widen`
        assert_eq!(widened.dag_size(), e.dag_size() + 1);
        let vars = std::collections::HashMap::from([("x", 0.3)]);
        assert_eq!(widened.eval(&vars).unwrap(), e.eval(&vars).unwrap());
    }

    /// A walk that can stop at a node sees a shared node once, as the
    /// full walk does: what the wide-leaf searches below rely on.
    #[test]
    fn for_each_node_while_visits_a_shared_node_once() {
        let e = shared_chain(16);
        let mut visits = 0;
        e.for_each_node_while(&mut |_| { visits += 1; true });
        assert_eq!(visits, e.dag_size());
    }

    /// How many matches the CSE of `exprs` gives, and `exprs` again from its
    /// statements: every name replaced by what an earlier one computes.
    fn inlined(exprs: &[E]) -> (usize, Vec<E>) {
        let (code, values) = cse_scoped(exprs);
        let matches = code.iter().filter(|i| matches!(i, Intermediate::Match { .. })).count();
        let mut names: Vec<(E, E)> = Vec::new();
        fn run(code: &[Intermediate], names: &mut Vec<(E, E)>) {
            let put = |e: &E, names: &[(E, E)]| names.iter().rev().fold(e.clone(), |e, (n, v)| replace(&e, n, v));
            for it in code {
                match it {
                    Intermediate::Let { name, expr } => {
                        let v = put(expr, names);
                        names.push((symbol(name), v));
                    }
                    Intermediate::Match { switch, names: outputs, arms, default } => {
                        let key = put(switch.expr(), names);
                        let mut arm = |a: &Arm| -> Vec<E> {
                            let mut inner = names.clone();
                            run(&a.inters, &mut inner);
                            a.values.iter().map(|v| put(v, &inner)).collect()
                        };
                        let arms: Vec<Vec<E>> = arms.iter().map(&mut arm).collect();
                        let default = default.as_ref().map(&mut arm);
                        for (o, name) in outputs.iter().enumerate() {
                            let of = |a: &Vec<E>| a[o].clone();
                            let v = match switch {
                                Switch::Index(_) => select(key.clone(), arms.iter().map(of).collect(), default.as_ref().map(of)),
                                Switch::Sign(_) => crate::branch(key.clone(), of(&arms[0]), of(default.as_ref().unwrap())),
                            };
                            names.push((symbol(name), v));
                        }
                    }
                    Intermediate::Wide { .. } => unreachable!("no scopes here"),
                }
            }
        }
        run(&code, &mut names);
        (matches, values.iter().map(|v| names.iter().rev().fold(v.clone(), |e, (n, x)| replace(&e, n, x))).collect())
    }

    /// A switch that uses the value of another on its own condition is in a
    /// match behind it, also where the two use each other's kind crosswise.
    /// The rest of a kind is still one match.
    #[test]
    fn a_switch_in_need_of_another_comes_after_it() {
        let s = |n: &str| symbol(n);
        let at = |k: f64, j: f64| -> std::collections::HashMap<&str, f64> {
            [("k", k), ("j", j), ("p", 2.0), ("q", 3.0), ("r", 5.0), ("x", 7.0), ("y", 11.0)].into()
        };
        type Switched = fn(&E, E, E) -> E;
        let by_index: Switched = |i, a, b| select(i.clone(), vec![b], Some(a));
        let by_sign: Switched = |i, a, b| crate::branch(i.clone() - 0.5, a, b);
        for on in [by_index, by_sign] {
            let (k, j) = (s("k"), s("j"));
            let e = on(&k, s("p") * s("x"), s("x"));
            let own = vec![e.clone(), on(&k, e.clone() * s("y"), s("y")), on(&k, s("r"), s("q"))];
            let chain = vec![e.clone(), on(&k, on(&j, e * s("y"), s("q")) * s("p"), s("y"))];
            let (t1, s2) = (on(&j, s("p") * s("q"), s("r")), on(&k, s("p") * s("r"), s("q")));
            let (s1, t2) = (on(&k, t1.clone() * s("x"), s("y")), on(&j, s2.clone() * s("y"), s("x")));
            let crossed = vec![s1, t1, t2, s2];
            for (what, exprs, matches) in [("own", own, 2), ("chain", chain, 2), ("crossed", crossed, 3)] {
                let (n, inlined) = inlined(&exprs);
                assert_eq!(n, matches, "{what}");
                for (a, b) in exprs.iter().zip(&inlined) {
                    for (k, j) in [(0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0)] {
                        assert_eq!(a.eval(&at(k, j)).unwrap(), b.eval(&at(k, j)).unwrap(), "{what}, {k} {j}: {b}");
                    }
                }
            }
        }
    }

    /// A value in a scope and its derivative outside it are switched by one
    /// condition, a branch in an arm or a match's index apart.
    #[test]
    fn a_scoped_branch_and_its_derivative_have_one_condition() {
        use crate::branch;
        let (q, r, x, k) = (symbol("q"), symbol("r"), symbol("x"), symbol("k"));
        let inner = branch(r.clone(), x.clone(), -x.clone());
        let row = crate::with_wide(branch(q.clone(), inner * x.clone(), 0.0) * symbol("g"));
        let mut conditions = Vec::new();
        for e in [&row, &row.diff("x")] {
            e.map_branches(&mut |q, _, b| { conditions.push(q.to_string()); b.clone() });
        }
        assert_eq!(conditions, ["with_wide(branch(q, 1, -1))"; 2]);
        // an index is computed outside the scope around it
        let picked = crate::with_wide(select(branch(q.clone(), 0.0, 1.0), vec![x.clone(), branch(r, k, x)], None));
        let mut conditions = Vec::new();
        picked.map_branches(&mut |q, a, _| { conditions.push(q.to_string()); a.clone() });
        assert_eq!(conditions, ["q", "with_wide(branch(r, 1, -1))"]);
    }

    /// A match computes the arm it takes alone, and the guarded expressions
    /// are computed behind the test alone, whatever they share with `q`: a
    /// match on one index, or work that `q` has in an arm.
    #[test]
    fn guarded_work_stays_behind_the_condition() {
        let (a, b, x, k) = (symbol("a"), symbol("b"), symbol("x"), symbol("k"));
        let in_arm = crate::sin(a.clone());
        let q = select(k.clone(), vec![in_arm.clone(), b.clone()], None);
        let value = select(k, vec![crate::cos(x.clone()), x.clone()], None);
        for scoped in [false, true] {
            let scope = |e: E| if scoped { crate::with_wide(e) } else { e };
            let ((before, _), (behind, values)) =
                cse_guarded(&scope(q.clone()), &[scope(value.clone()), scope(in_arm.clone() * x.clone()), 0.0.into()], "f64");
            let text = |code: &[Intermediate]| code.iter().map(|i| i.to_rust("f32")).collect::<String>();
            let (before, behind) = (text(&before), text(&behind));
            assert!(before.contains("sin") && !before.contains("cos"), "{before}");
            assert!(behind.contains("cos"), "{behind}");
            assert!(behind.contains("sin") || values[1].to_string().contains("sin"), "{behind}");
            assert!(values[2].is_zero());
        }
        // what `q` computes in any case is not computed again, and equal
        // expressions are one
        let ((before, q), (behind, values)) = cse_guarded(&(in_arm.clone() * b), &[in_arm.clone() * x.clone(), in_arm * x], "f64");
        let sines = |code: &[Intermediate]| code.iter().filter(|i| i.to_rust("f64").contains("sin")).count();
        assert_eq!((sines(&before), sines(&behind), behind.len()), (1, 0, 1), "{before:?} {behind:?}");
        assert!(before.iter().any(|i| i.names() == [q.to_string()]), "{q} {before:?}");
        assert_eq!(values[0], values[1]);
        // a branch on `q` in the guarded expressions themselves
        let (q, x) = (symbol("q"), symbol("x"));
        let inner = crate::branch(q.clone(), x.clone(), 0.0);
        let (_, (behind, values)) = cse_guarded(&q, &[inner.clone(), inner * x], "f64");
        assert_eq!((behind.is_empty(), values.len()), (false, 2));
        assert_eq!(cse_guarded(&q, &[], "f64"), ((vec![], q), (vec![], vec![])));
    }

    /// The symbol a scope narrows through is a bare one: a symbol under a
    /// `wide` leaf does not count, unless it also has a bare use.
    #[test]
    fn the_narrow_witness_is_a_bare_symbol() {
        let witness = |e: &E| crate::narrow_witness(&crate::widen_leaves(e));
        let (a, b) = (symbol("a"), symbol("b"));
        let e = crate::wide(a.clone()) * b.clone() + b.clone();
        assert_eq!(witness(&e).as_deref(), Some("b"));
        assert!(crate::has_wide_leaf(&e));
        let e = crate::wide(a.clone()) + a.clone() * b.clone();
        assert_eq!(witness(&e).as_deref(), Some("a"));
        // An integer selector is never a witness for a float result.
        let picked = select(a.clone(), vec![b.clone(), -b.clone()], None);
        assert_eq!(witness(&picked).as_deref(), Some("b"));
        let only_wide = crate::wide(a.clone()) * constant(2.0);
        assert_eq!(witness(&only_wide), None);
        assert!(crate::has_wide_leaf(&only_wide));
        assert!(!crate::has_wide_leaf(&(a * b)));
    }
}
