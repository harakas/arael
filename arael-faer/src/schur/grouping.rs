//! Exact matching of kept blocks before Schur reduction.

use crate::bsc::SymbolicSparseBlockColMat;
use crate::{SparseIndex, ValueIndex};

type Pattern = SymbolicSparseBlockColMat<SparseIndex>;

/// Whether to combine pairs of kept blocks for Schur reduction.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SchurGrouping {
    /// Keep the original blocks and parameter order.
    #[default]
    Off,
    /// Try pairs proposed by the model and verify them against the Hessian.
    Auto,
}

/// Outcome of pairing kept blocks. Values are also used by the exported interfaces.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
#[repr(u32)]
pub enum SchurGroupingStatus {
    /// Off.
    #[default]
    Off = 0,
    /// Grouped.
    Grouped = 1,
    /// No Schur reduction.
    NoReduction = 2,
    /// Schur policy is Auto, grouping requires Force.
    AutomaticPolicy = 3,
    /// Iterative Schur method.
    Iterative = 4,
    /// Explicit ordering.
    ExplicitOrdering = 5,
    /// Not reported: grouping runs under mixed precision. The code stays
    /// so that the C, C++, Python and WebAssembly values keep their numbers.
    MixedPrecision = 6,
    /// Fewer than two kept blocks.
    TooFewKept = 7,
    /// Not reported: a kept block without a partner is grouped alone. The
    /// code stays so that the exported interfaces keep their numbers.
    OddKeptCount = 8,
    /// Model supplied no candidate pairs.
    NoCandidates = 9,
    /// Not reported: kept blocks no pair covers are grouped alone. The
    /// code stays so that the exported interfaces keep their numbers.
    Incomplete = 10,
    /// A kept block has multiple partners.
    SharedBlock = 11,
    /// Pair does not name two distinct kept blocks.
    InvalidEndpoint = 12,
    /// Combined width exceeds the configured limit.
    WidthLimit = 13,
    /// Wide products with couplings that fit the L2 threshold.
    Cache = 14,
    /// Grouped tile exceeds device limits.
    DeviceLimit = 15,
    /// Edge between kept blocks of different groups.
    ExtraEdge = 16,
    /// Missing edge within a proposed pair.
    MissingEdge = 17,
    /// Partners have different eliminated neighbors.
    DifferentNeighbors = 18,
    /// A group has no eliminated neighbors.
    NoNeighbors = 19,
    /// Grouped indices exceed storage limits.
    IndexOverflow = 20,
    /// Invalid partition, diagonal or elimination set.
    InvalidStructure = 21,
    /// Layout declined by cost policy.
    Declined = 22,
}

impl core::fmt::Display for SchurGroupingStatus {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::Off => "off",
            Self::Grouped => "grouped",
            Self::NoReduction => "no Schur reduction",
            Self::AutomaticPolicy => "Schur policy is Auto, grouping requires Force",
            Self::Iterative => "iterative Schur method",
            Self::ExplicitOrdering => "explicit ordering",
            Self::MixedPrecision => "mixed precision requested",
            Self::TooFewKept => "fewer than two kept blocks",
            Self::OddKeptCount => "odd number of kept blocks",
            Self::NoCandidates => "model supplied no candidate pairs",
            Self::Incomplete => "candidate pairs leave kept blocks unmatched",
            Self::SharedBlock => "a kept block has multiple partners",
            Self::InvalidEndpoint => "pair does not name two distinct kept blocks",
            Self::WidthLimit => "combined width exceeds the configured limit",
            Self::Cache => "wide products with couplings that fit the L2 threshold",
            Self::DeviceLimit => "grouped tile exceeds device limits",
            Self::ExtraEdge => "edge between kept blocks of different groups",
            Self::MissingEdge => "missing edge within a proposed pair",
            Self::DifferentNeighbors => "partners have different eliminated neighbors",
            Self::NoNeighbors => "a group has no eliminated neighbors",
            Self::IndexOverflow => "grouped indices exceed storage limits",
            Self::InvalidStructure => "invalid partition, diagonal or elimination set",
            Self::Declined => "layout declined by cost policy",
        })
    }
}

/// What the grouping check saw on the original blocks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SchurGroupingReport {
    /// Whether grouping ran and the first reason it stopped.
    pub status: SchurGroupingStatus,
    /// Distinct live candidate pairs, zero if discovery was skipped.
    pub candidates: usize,
    /// Widest combined live span, zero without a valid matching.
    pub width: usize,
}

use SchurGroupingStatus as Status;

/// Work bounds for a proposed layout before checking its full graph.
#[derive(Clone, Copy, Debug)]
pub struct GroupingCost {
    /// Width of the widest pair in live scalars.
    pub width: usize,
    /// Width of the widest eliminated block.
    pub eliminated_width: usize,
    /// Upper bound on scalar entries in the coupling tiles if the
    /// matching is valid. Exact for uniform kept and eliminated widths
    /// when every kept block is in a pair.
    pub coupling_values: usize,
}

/// A permutation of live scalars: the eliminated blocks in their original
/// elimination order, then one kept block for each group, a pair or a
/// block alone.
#[derive(Clone, Debug)]
pub struct GroupedLayout {
    to_solver: Vec<u32>,
    to_public: Vec<u32>,
    groups: usize,
    pairs: Vec<PairSpan>,
}

/// Where a pair lies in solver order: its columns are
/// `start..start + first + second`, the first member's first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PairSpan {
    /// The pair's first scalar.
    pub start: usize,
    /// The first member's width.
    pub first: usize,
    /// The second member's width.
    pub second: usize,
}

impl GroupedLayout {
    /// Number of kept blocks in the reduced system: the pairs and the
    /// blocks grouped alone.
    pub fn groups(&self) -> usize {
        self.groups
    }

    /// Number of pairs combined.
    pub fn pairs(&self) -> usize {
        self.pairs.len()
    }

    /// The pairs in solver order. A pair's diagonal tile holds its two
    /// members' blocks and their cross block above the diagonal; below it
    /// lies the `second` by `first` rectangle at row `start + first`,
    /// column `start`.
    pub fn pair_spans(&self) -> &[PairSpan] {
        &self.pairs
    }

    /// Physical scalar index for each public index.
    pub fn to_solver(&self) -> &[u32] {
        &self.to_solver
    }

    /// Public scalar index for each physical index.
    pub fn to_public(&self) -> &[u32] {
        &self.to_public
    }

    /// Copy a public vector into solver order.
    pub fn gather<T: Copy>(&self, public: &[T], solver: &mut [T]) {
        assert_eq!(public.len(), self.to_public.len());
        assert_eq!(solver.len(), public.len());
        for (out, &i) in solver.iter_mut().zip(&self.to_public) {
            *out = public[i as usize];
        }
    }

    /// Copy a solver vector into public order.
    pub fn scatter<T: Copy>(&self, solver: &[T], public: &mut [T]) {
        assert_eq!(solver.len(), self.to_solver.len());
        assert_eq!(public.len(), solver.len());
        for (out, &i) in public.iter_mut().zip(&self.to_solver) {
            *out = solver[i as usize];
        }
    }
}

impl SchurGrouping {
    /// Build the upper block pattern for a symmetric Hessian. The model
    /// proposes pairs by first live scalar index. Disjoint pairs whose two
    /// members share every eliminated neighbor are combined; a kept block
    /// no pair covers is grouped alone. Kept blocks of different groups
    /// must not couple, and every group needs an eliminated neighbor.
    /// Ineligible proposals leave the pattern unchanged.
    ///
    /// The caller can decline the work bounds before the proof. With a
    /// layout, eliminate blocks `0..pattern.nblk_cols() - layout.groups()`.
    /// Without one, use the original elimination set and error checks.
    pub fn pattern(
        self,
        part: Vec<SparseIndex>,
        eliminated: &[usize],
        cells: &[(u32, u32)],
        threads: usize,
        accept: impl FnOnce(GroupingCost) -> bool,
        propose: impl FnOnce(&mut Vec<(u32, u32)>),
    ) -> (Pattern, Option<GroupedLayout>) {
        let (pattern, layout, _) = self.pattern_with_report(
            part,
            eliminated,
            cells,
            threads,
            |cost| accept(cost).then_some(()).ok_or(Status::Declined),
            propose,
        );
        (pattern, layout)
    }

    /// Build the same pattern as [`Self::pattern`] and retain the first
    /// failed check. The cost policy supplies its own rejection reason.
    pub fn pattern_with_report(
        self,
        part: Vec<SparseIndex>,
        eliminated: &[usize],
        cells: &[(u32, u32)],
        threads: usize,
        accept: impl FnOnce(GroupingCost) -> Result<(), SchurGroupingStatus>,
        propose: impl FnOnce(&mut Vec<(u32, u32)>),
    ) -> (Pattern, Option<GroupedLayout>, SchurGroupingReport) {
        let mut report = SchurGroupingReport::default();
        let pairs = match self {
            Self::Off => Err(Status::Off),
            Self::Auto => match_pairs(&part, eliminated, propose, &mut report.candidates),
        };
        let keys = Pattern::sorted_cell_keys(
            &part,
            &part,
            cells.len(),
            |i| {
                let (r, c) = cells[i];
                (r.min(c) as usize, r.max(c) as usize)
            },
            threads,
        );
        let result = pairs.and_then(|pairs| {
            let groups = Groups::new(part.len() - 1, eliminated, &pairs)?;
            let cost = bounds(&part, eliminated, &groups, keys.len());
            report.width = cost.width;
            accept(cost)?;
            grouped(&part, eliminated, &groups, &keys)
        });
        match result {
            Ok((pattern, layout)) => {
                report.status = Status::Grouped;
                (pattern, Some(layout), report)
            }
            Err(reason) => {
                report.status = reason;
                (Pattern::from_sorted_keys(part.clone(), part, &keys, threads), None, report)
            }
        }
    }
}

// Reject conflicts before allocating anything proportional to the
// eliminated set or the number of observations.
fn match_pairs(
    part: &[SparseIndex],
    eliminated: &[usize],
    propose: impl FnOnce(&mut Vec<(u32, u32)>),
    candidates: &mut usize,
) -> Result<Vec<(usize, usize)>, Status> {
    let n = part.len().checked_sub(1).ok_or(Status::InvalidStructure)?;
    let kept = n.checked_sub(eliminated.len()).ok_or(Status::InvalidStructure)?;
    if eliminated.is_empty() {
        return Err(Status::NoReduction);
    }
    if kept < 2 {
        return Err(Status::TooFewKept);
    }
    let mut links = Vec::new();
    propose(&mut links);
    if links.is_empty() {
        return Err(Status::NoCandidates);
    }
    for (a, b) in &mut links {
        if *a > *b {
            core::mem::swap(a, b);
        }
    }
    links.sort_unstable();
    links.dedup();
    *candidates = links.len();
    if eliminated.iter().any(|&i| i >= n)
        || eliminated.windows(2).any(|p| p[0] >= p[1])
        || part.windows(2).any(|p| p[0] >= p[1])
    {
        return Err(Status::InvalidStructure);
    }
    let mut members = Vec::with_capacity(2 * links.len());
    let mut pairs = Vec::with_capacity(links.len());
    for (a, b) in links {
        let a = part
            .binary_search(&(a as SparseIndex))
            .map_err(|_| Status::InvalidEndpoint)?;
        let b = part
            .binary_search(&(b as SparseIndex))
            .map_err(|_| Status::InvalidEndpoint)?;
        if a == b || b >= n || eliminated.binary_search(&a).is_ok() || eliminated.binary_search(&b).is_ok() {
            return Err(Status::InvalidEndpoint);
        }
        members.extend([a, b]);
        pairs.push((a, b));
    }
    members.sort_unstable();
    if members.windows(2).any(|p| p[0] == p[1]) {
        return Err(Status::SharedBlock);
    }
    Ok(pairs)
}

/// The kept blocks in their grouped order: each group is a pair, its
/// members in index order, or one block alone, and the groups follow
/// their first blocks' order.
struct Groups {
    /// The kept blocks, group after group.
    members: Vec<usize>,
    /// Where each group starts in `members`, then `members.len()`.
    starts: Vec<usize>,
    pairs: usize,
}

impl Groups {
    /// The groups of the `n` blocks: `pairs`, valid and disjoint
    /// ([`match_pairs`]), and each other block not `eliminated` alone.
    fn new(n: usize, eliminated: &[usize], pairs: &[(usize, usize)]) -> Result<Self, Status> {
        const ALONE: u32 = u32::MAX;
        const SECOND: u32 = u32::MAX - 1;
        if n >= SECOND as usize {
            return Err(Status::IndexOverflow);
        }
        // A pair's first block names its second, which is skipped.
        let mut partner = vec![ALONE; n];
        for &(a, b) in pairs {
            partner[a] = b as u32;
            partner[b] = SECOND;
        }
        let mut members = Vec::with_capacity(n - eliminated.len());
        let mut starts = Vec::with_capacity(n - eliminated.len() - pairs.len() + 1);
        let mut next = eliminated.iter().copied().peekable();
        for (k, &partner) in partner.iter().enumerate() {
            if next.next_if_eq(&k).is_some() {
                continue;
            }
            match partner {
                SECOND => continue,
                ALONE => {
                    starts.push(members.len());
                    members.push(k);
                }
                b => {
                    starts.push(members.len());
                    members.extend([k, b as usize]);
                }
            }
        }
        starts.push(members.len());
        Ok(Self { members, starts, pairs: pairs.len() })
    }

    fn len(&self) -> usize {
        self.starts.len() - 1
    }

    /// Members of group `g`.
    fn members(&self, g: usize) -> &[usize] {
        &self.members[self.starts[g]..self.starts[g + 1]]
    }
}

fn bounds(part: &[SparseIndex], eliminated: &[usize], groups: &Groups, cells: usize) -> GroupingCost {
    let span = |i: usize| (part[i + 1] - part[i]) as usize;
    let widths = || (0..groups.len()).map(|g| (groups.members(g).len(), groups.members(g).iter().map(|&b| span(b)).sum::<usize>()));
    // a block alone keeps its width, so the limits judge the pairs
    let width = widths().filter(|&(members, _)| members == 2).map(|(_, w)| w).max().unwrap();
    let widest = widths().map(|(_, w)| w).max().unwrap();
    let widest_eliminated = eliminated.iter().copied().map(span).max().unwrap();
    // Apart from one diagonal per block and one internal edge per pair,
    // each cell couples an eliminated block to a group: two cells per
    // coupling of a pair, one per coupling of a block alone, which has at
    // most one per eliminated block.
    let external = cells.saturating_sub(part.len() - 1).saturating_sub(groups.pairs);
    let alone = external.min(eliminated.len().saturating_mul(groups.len() - groups.pairs));
    let couplings = external.saturating_add(alone) / 2;
    let coupling_values = couplings.saturating_mul(widest).saturating_mul(widest_eliminated);
    GroupingCost {
        width,
        eliminated_width: widest_eliminated,
        coupling_values,
    }
}

fn grouped(
    part: &[SparseIndex],
    eliminated: &[usize],
    groups: &Groups,
    keys: &[u64],
) -> Result<(Pattern, GroupedLayout), Status> {
    let ng = groups.len();
    let kept = groups.members.len();
    let ne = eliminated.len();
    let n = part.len() - 1;
    // The eliminated blocks first, in elimination order, then each group:
    // the block between an eliminated block and a group is the eliminated
    // block's rows by the group's columns, so each member's part of it is
    // contiguous in H's column-major tiles.
    let order = || eliminated.iter().copied().chain(groups.members.iter().copied());
    let mut label = vec![0u32; n];
    for (i, b) in order().enumerate() {
        label[b] = u32::try_from(i).map_err(|_| Status::IndexOverflow)?;
    }
    let span = |b: usize| part[b + 1] - part[b];
    let mut cuts = Vec::with_capacity(ne + ng + 1);
    let mut end = 0;
    cuts.push(end);
    for &b in eliminated {
        end += span(b);
        cuts.push(end);
    }
    // The group of each kept member, by its place in the grouped order.
    let mut group = vec![0u32; kept];
    let mut pairs = Vec::with_capacity(groups.pairs);
    for g in 0..ng {
        if let &[a, b] = groups.members(g) {
            pairs.push(PairSpan { start: end as usize, first: span(a) as usize, second: span(b) as usize });
        }
        for (m, &b) in (groups.starts[g]..).zip(groups.members(g)) {
            group[m] = g as u32;
            end += span(b);
        }
        cuts.push(end);
    }
    let endpoints = |key: u64| {
        let a = label[key as u32 as usize] as usize;
        let b = label[(key >> 32) as usize] as usize;
        (a.min(b), a.max(b))
    };

    // The keys are unique. Counting the only permitted diagonal and
    // kept-kept edges therefore also proves none are missing. Per kept
    // member, how many eliminated blocks it couples to.
    let mut diag = 0;
    let mut internal = 0;
    let mut offsets = vec![0usize; kept + 1];
    for &key in keys {
        let (a, b) = endpoints(key);
        if a == b {
            diag += 1;
        } else if a >= ne {
            if group[a - ne] != group[b - ne] {
                return Err(Status::ExtraEdge);
            }
            internal += 1;
        } else if b >= ne {
            offsets[b - ne + 1] += 1;
        } else {
            return Err(Status::InvalidStructure);
        }
    }
    if diag != n {
        return Err(Status::InvalidStructure);
    }
    if internal != groups.pairs {
        return Err(Status::MissingEdge);
    }
    let mut len = 0;
    for offset in &mut offsets[1..] {
        len += *offset;
        *offset = len;
    }

    // Each member's eliminated neighbors, sorted: a group column's rows.
    // A group's members must have the same nonempty list. Keep the
    // original keys intact until even the last coupling is verified.
    let mut neighbors = vec![0u32; len];
    let mut fill = offsets.clone();
    for &key in keys {
        let (a, b) = endpoints(key);
        if a < ne && b >= ne {
            let at = &mut fill[b - ne];
            neighbors[*at] = a as u32;
            *at += 1;
        }
    }
    drop(fill);
    drop(label);
    drop(group);
    let member = |m: usize| offsets[m]..offsets[m + 1];
    for m in 0..kept {
        neighbors[member(m)].sort_unstable();
    }
    for g in 0..ng {
        let first = &neighbors[member(groups.starts[g])];
        if (groups.starts[g] + 1..groups.starts[g + 1]).any(|m| neighbors[member(m)] != *first) {
            return Err(Status::DifferentNeighbors);
        }
        if first.is_empty() {
            return Err(Status::NoNeighbors);
        }
    }
    let cols = cuts.len() - 1;
    let couplings: usize = (0..ng).map(|g| member(groups.starts[g]).len()).sum();
    let mut ptr = Vec::with_capacity(cols + 1);
    let mut rows = Vec::with_capacity(cols + couplings);
    let mut values = Vec::with_capacity(cols + couplings + 1);
    ptr.push(0);
    values.push(0);
    for col in 0..cols {
        let width = cuts[col + 1] - cuts[col];
        if col >= ne {
            for &e in &neighbors[member(groups.starts[col - ne])] {
                let e = e as usize;
                rows.push(e as SparseIndex);
                push_offset(&mut values, cuts[e + 1] - cuts[e], width).ok_or(Status::IndexOverflow)?;
            }
        }
        rows.push(col as SparseIndex);
        push_offset(&mut values, width, width).ok_or(Status::IndexOverflow)?;
        ptr.push(SparseIndex::try_from(rows.len()).map_err(|_| Status::IndexOverflow)?);
    }
    drop(neighbors);
    let pattern = Pattern::new_built(cuts.clone(), cuts, ptr, rows, values);
    let mut to_solver = vec![0u32; end as usize];
    let mut to_public = Vec::with_capacity(to_solver.len());
    for block in order() {
        for s in part[block]..part[block + 1] {
            to_solver[s as usize] = to_public.len() as u32;
            to_public.push(s as u32);
        }
    }
    Ok((
        pattern,
        GroupedLayout {
            to_solver,
            to_public,
            groups: ng,
            pairs,
        },
    ))
}

fn push_offset(values: &mut Vec<SparseIndex>, rows: SparseIndex, cols: SparseIndex) -> Option<()> {
    let end = values.last()?.checked_add(rows.checked_mul(cols)?)?;
    ValueIndex::try_from(end).ok()?;
    values.push(end);
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan(
        part: &[u32],
        elim: &[usize],
        cells: &[(u32, u32)],
        links: &[(u32, u32)],
    ) -> (Pattern, Option<GroupedLayout>) {
        SchurGrouping::Auto.pattern(
            part.to_vec(),
            elim,
            cells,
            4,
            |cost| cost.width <= 8,
            |out| {
                out.extend_from_slice(links);
            },
        )
    }

    fn ordinary(part: &[u32], cells: &[(u32, u32)]) -> Pattern {
        Pattern::covering(part.to_vec(), part.to_vec(), cells.len(), |i| {
            let (r, c) = cells[i];
            (r.min(c) as usize, r.max(c) as usize)
        })
    }

    #[test]
    fn off_skips_discovery_and_preserves_every_index() {
        let part = [0, 3, 5, 6];
        let cells = [(0, 0), (0, 4), (5, 1), (3, 3), (3, 5), (5, 5)];
        let (pattern, layout) = SchurGrouping::default().pattern(
            part.to_vec(),
            &[1],
            &cells,
            1,
            |_| panic!("unexpected pricing"),
            |_| panic!("unexpected discovery"),
        );
        assert!(layout.is_none());
        assert_eq!(ordinary(&part, &cells).parts(), pattern.parts());
    }

    #[test]
    fn matching_requires_unique_live_starts_and_a_valid_elimination_set() {
        let part = [0, 2, 4, 5, 7, 9];
        let pairs = [(5, 0), (2, 7)];
        let ok = |elim: &[usize], entries: &[(u32, u32)]| {
            let mut candidates = 0;
            match_pairs(&part, elim, |out| out.extend_from_slice(entries), &mut candidates).is_ok()
        };
        assert!(ok(&[2], &pairs));
        assert!(!ok(&[5], &pairs));
        assert!(!ok(&[2, 2, 3], &pairs[..1]));
        // the blocks no pair covers are grouped alone later
        assert!(ok(&[2], &pairs[..1]));
        for bad in [0, 1, 2, 4, 5, 9, u32::MAX] {
            assert!(!ok(&[2], &[(0, 5), (2, bad)]));
        }
    }

    #[test]
    fn a_rejected_search_reports_the_first_failing_check() {
        let part = [0, 1, 2, 3, 4, 5];
        let links = [(0, 1), (2, 3)];
        let cells = [(0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (0, 1), (2, 3), (0, 4), (1, 4)];
        let inspect = |links: &[(u32, u32)], extra: &[(u32, u32)]| {
            let all = [&cells[..], extra].concat();
            let (h, layout, report) = SchurGrouping::Auto.pattern_with_report(
                part.to_vec(),
                &[4],
                &all,
                1,
                |_| Ok(()),
                |out| out.extend_from_slice(links),
            );
            assert!(layout.is_none());
            assert_eq!(h.parts(), ordinary(&part, &all).parts());
            report.status
        };
        assert_eq!(inspect(&[], &[]), Status::NoCandidates);
        // 2 and 3 are grouped alone, but they couple
        assert_eq!(inspect(&links[..1], &[]), Status::ExtraEdge);
        assert_eq!(inspect(&[(0, 1), (0, 2)], &[]), Status::SharedBlock);
        assert_eq!(inspect(&[(0, 1), (2, 4)], &[]), Status::InvalidEndpoint);
        assert_eq!(inspect(&links, &[(1, 2)]), Status::ExtraEdge);
        assert_eq!(inspect(&links, &[(3, 4)]), Status::DifferentNeighbors);
        assert_eq!(inspect(&links, &[]), Status::NoNeighbors);
        let (_, _, report) = SchurGrouping::Auto.pattern_with_report(
            part.to_vec(),
            &[0, 1, 2, 3],
            &cells,
            1,
            |_| panic!("unexpected pricing"),
            |_| panic!("unexpected discovery"),
        );
        assert_eq!(report.status, Status::TooFewKept);
    }

    #[test]
    fn a_block_without_a_partner_is_grouped_alone() {
        // Blocks 0 and 1 pair; 2 is alone, coupled to the eliminated 3;
        // the eliminated 4 couples to the pair.
        let part = [0, 2, 3, 4, 5, 6];
        let cells = [(0, 0), (2, 2), (3, 3), (4, 4), (5, 5), (0, 2), (0, 5), (2, 5), (3, 4), (4, 3)];
        let (pattern, layout, report) =
            SchurGrouping::Auto.pattern_with_report(part.to_vec(), &[3, 4], &cells, 1, |_| Ok(()), |out| out.push((0, 2)));
        assert_eq!(report.status, Status::Grouped);
        let layout = layout.unwrap();
        assert_eq!((layout.groups(), layout.pairs()), (2, 1));
        // E3, E4, then the pair (0, 1), then 2 alone
        assert_eq!(layout.to_public(), &[4, 5, 0, 1, 2, 3]);
        assert_eq!(layout.pair_spans(), &[PairSpan { start: 2, first: 2, second: 1 }]);
        assert_eq!(pattern.col_part(), &[0, 1, 2, 5, 6]);
        let permuted: Vec<_> = cells
            .iter()
            .map(|&(i, j)| (layout.to_solver()[i as usize], layout.to_solver()[j as usize]))
            .collect();
        assert_eq!(pattern.parts(), ordinary(&[0, 1, 2, 5, 6], &permuted).parts());
        // a block alone needs an eliminated neighbor, and couples to no other kept block
        let rejected = |cells: &[(u32, u32)]| {
            let (h, layout, report) =
                SchurGrouping::Auto.pattern_with_report(part.to_vec(), &[3, 4], cells, 1, |_| Ok(()), |out| out.push((0, 2)));
            assert!(layout.is_none());
            assert_eq!(h.parts(), ordinary(&part, cells).parts());
            report.status
        };
        let lone = [(0, 0), (2, 2), (3, 3), (4, 4), (5, 5), (0, 2), (0, 5), (2, 5)];
        assert_eq!(rejected(&lone), Status::NoNeighbors);
        assert_eq!(rejected(&[&cells[..], &[(3, 0)]].concat()), Status::ExtraEdge);
    }

    #[test]
    fn a_block_alone_is_priced_as_one_coupling_per_cell() {
        // the pair (0, 1) of width 3 couples to both eliminated blocks, 2
        // alone, of width 4, to one: 3 + 3 + 4 coupling values
        let part = [0, 2, 3, 7, 8, 9];
        let cells = [(0, 0), (2, 2), (3, 3), (7, 7), (8, 8), (0, 2), (0, 7), (2, 7), (0, 8), (2, 8), (3, 7)];
        let mut priced = None;
        let (_, layout) = SchurGrouping::Auto.pattern(part.to_vec(), &[3, 4], &cells, 1, |cost| {
            priced = Some(cost);
            cost.width <= 3
        }, |out| out.push((0, 2)));
        // the limits judge the pair: the block alone is as wide ungrouped
        assert_eq!(layout.unwrap().pairs(), 1);
        let cost = priced.unwrap();
        assert_eq!((cost.width, cost.eliminated_width), (3, 1));
        // 5 external cells, at most 2 of them (one per eliminated block)
        // couplings of the block alone: (5 + 2) / 2 couplings of the widest
        // group, 4 by 1, which bounds the 10 values
        assert_eq!(cost.coupling_values, 3 * 4);
    }

    #[test]
    fn price_unique_couplings_and_reuse_the_original_keys_on_decline() {
        let part = [0, 3, 5, 6];
        let cells = [(0, 0), (0, 4), (5, 1), (3, 3), (3, 5), (5, 5), (4, 0)];
        let mut priced = false;
        let (pattern, layout) = SchurGrouping::Auto.pattern(
            part.to_vec(),
            &[1],
            &cells,
            1,
            |cost| {
                assert_eq!(cost.width, 4);
                assert_eq!(cost.coupling_values, 8);
                priced = true;
                false
            },
            |out| out.push((0, 5)),
        );
        assert!(priced && layout.is_none());
        assert_eq!(pattern.parts(), ordinary(&part, &cells).parts());
    }

    #[test]
    fn every_six_block_graph_matches_a_dense_reference() {
        // Original order A, E0, B, B', E1, A'. The two pairs have
        // different widths and neither is in its final location.
        // E0, E1, then the pairs (A, A') and (B, B')
        let both = six_block_graphs(&[(4, 3), (0, 11), (11, 0)], &[(0, 5), (2, 3)], &[2, 8, 9, 10, 0, 1, 11, 3, 4, 5, 6, 7], &[0, 1, 4, 7, 12]);
        assert_eq!(both, 9);
        // only (B, B') proposed: E0, E1, then A alone, (B, B'), A' alone
        let one = six_block_graphs(&[(4, 3)], &[(2, 3)], &[2, 8, 9, 10, 0, 1, 3, 4, 5, 6, 7, 11], &[0, 1, 4, 6, 11, 12]);
        assert_eq!(one, 27);
    }

    /// Plans every symmetric graph on the six blocks of
    /// [`every_six_block_graph_matches_a_dense_reference`] with `links`,
    /// which propose `pairs`, against a dense check of the rules, the
    /// other kept blocks alone. A grouped plan has the public order
    /// `to_public` and the column partition `col_part`. Returns how many
    /// graphs were grouped.
    fn six_block_graphs(links: &[(u32, u32)], pairs: &[(usize, usize)], to_public: &[u32], col_part: &[u32]) -> usize {
        let part = [0, 2, 3, 4, 8, 11, 12];
        let elim = [1, 4];
        let kept = [0, 2, 3, 5];
        let alone: Vec<usize> = kept.into_iter().filter(|&k| pairs.iter().all(|&(a, b)| k != a && k != b)).collect();
        let mut accepted = 0;
        for mask in 0..(1u32 << 15) {
            let mut cells = Vec::new();
            let mut h = [[false; 6]; 6];
            let mut bit = 0;
            for a in 0..6 {
                for b in a..6 {
                    if a == b || mask & (1 << bit) != 0 {
                        h[a][b] = true;
                        h[b][a] = true;
                        cells.push((part[a], part[b]));
                        if (a + b) % 2 == 1 {
                            cells.push((part[b], part[a]));
                        }
                    }
                    bit += u32::from(a != b);
                }
            }
            cells.reverse();
            let expected = !h[1][4]
                && pairs.iter().all(|&(a, b)| {
                    h[a][b]
                        && kept.iter().all(|&k| k == a || k == b || (!h[a][k] && !h[b][k]))
                        && elim.iter().any(|&e| h[a][e])
                        && elim.iter().all(|&e| h[a][e] == h[b][e])
                })
                && alone.iter().all(|&a| kept.iter().all(|&k| k == a || !h[a][k]) && elim.iter().any(|&e| h[a][e]));
            let (pattern, layout) = plan(&part, &elim, &cells, links);
            assert_eq!(layout.is_some(), expected, "mask {mask}");
            let Some(layout) = layout else {
                assert_eq!(pattern.parts(), ordinary(&part, &cells).parts());
                continue;
            };
            accepted += 1;
            assert_eq!((layout.groups(), layout.pairs()), (pairs.len() + alone.len(), pairs.len()));
            assert_eq!(layout.to_public(), to_public);
            let width = |b: usize| (part[b + 1] - part[b]) as usize;
            let mut spans: Vec<_> = pairs
                .iter()
                .map(|&(a, b)| PairSpan { start: layout.to_solver()[part[a] as usize] as usize, first: width(a), second: width(b) })
                .collect();
            spans.sort_by_key(|s| s.start);
            assert_eq!(layout.pair_spans(), spans);
            assert_eq!(pattern.col_part(), col_part);
            let permuted: Vec<_> = cells
                .iter()
                .map(|&(i, j)| (layout.to_solver()[i as usize], layout.to_solver()[j as usize]))
                .collect();
            let reference = ordinary(col_part, &permuted);
            assert_eq!(pattern.parts(), reference.parts());
            let mut v = [0; 12];
            let mut original = [0; 12];
            let x: Vec<_> = (0..12).collect();
            layout.gather(&x, &mut v);
            layout.scatter(&v, &mut original);
            assert_eq!(x, original);
            for &i in &part[..6] {
                let mut missing = cells.clone();
                missing.retain(|&c| c != (i, i));
                let (p, l) = plan(&part, &elim, &missing, links);
                assert!(l.is_none());
                assert_eq!(p.parts(), ordinary(&part, &missing).parts());
            }
        }
        accepted
    }

    #[test]
    fn threaded_keys_and_late_failure_preserve_the_original_pattern() {
        let part = [0, 2, 4, 6];
        let mut cells = Vec::new();
        for _ in 0..50000 {
            cells.extend([(0, 0), (2, 2), (4, 4), (0, 4), (2, 0)]);
        }
        let (pattern, layout) = plan(&part, &[1], &cells, &[(0, 4)]);
        assert!(layout.is_none());
        assert_eq!(pattern.parts(), ordinary(&part, &cells).parts());
        cells.push((4, 2));
        let (pattern, layout) = plan(&part, &[1], &cells, &[(0, 4)]);
        assert!(layout.is_some());
        assert_eq!(pattern.col_part(), &[0, 2, 6]);
        assert_eq!(pattern.val_count(), 28);
    }

    #[test]
    fn tile_offsets_never_wrap() {
        let mut offsets = vec![0, u32::MAX - 3];
        assert!(push_offset(&mut offsets, 2, 2).is_none());
        assert!(push_offset(&mut offsets, 65536, 65536).is_none());
        assert_eq!(push_offset(&mut offsets, 3, 1), Some(()));
        assert_eq!(offsets.last(), Some(&u32::MAX));
    }
}
