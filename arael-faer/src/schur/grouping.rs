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
    /// Odd number of kept blocks.
    OddKeptCount = 8,
    /// Model supplied no candidate pairs.
    NoCandidates = 9,
    /// Candidate pairs leave kept blocks unmatched.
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
    /// Extra edge between kept blocks.
    ExtraEdge = 16,
    /// Missing edge within a proposed pair.
    MissingEdge = 17,
    /// Partners have different eliminated neighbors.
    DifferentNeighbors = 18,
    /// A pair has no eliminated neighbors.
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
            Self::ExtraEdge => "extra edge between kept blocks",
            Self::MissingEdge => "missing edge within a proposed pair",
            Self::DifferentNeighbors => "partners have different eliminated neighbors",
            Self::NoNeighbors => "a pair has no eliminated neighbors",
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
    /// Widest combined live span, zero without a complete matching.
    pub width: usize,
}

use SchurGroupingStatus as Status;

/// Work bounds for a proposed layout before checking its full graph.
#[derive(Clone, Copy, Debug)]
pub struct GroupingCost {
    /// Width of the widest proposed pair in live scalars.
    pub width: usize,
    /// Width of the widest eliminated block.
    pub eliminated_width: usize,
    /// Upper bound on scalar entries in the coupling tiles if the
    /// matching is valid. Exact for uniform kept and eliminated widths.
    pub coupling_values: usize,
}

/// A permutation of live scalars. Each pair occupies one kept block,
/// followed by the eliminated blocks in their original elimination order.
#[derive(Clone, Debug)]
pub struct GroupedLayout {
    to_solver: Vec<u32>,
    to_public: Vec<u32>,
    groups: usize,
}

impl GroupedLayout {
    /// Number of pairs in the reduced system.
    pub fn groups(&self) -> usize {
        self.groups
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
    /// proposes pairs by first live scalar index. Only disjoint pairs
    /// covering all kept blocks and sharing every eliminated neighbor
    /// can be grouped. Ineligible proposals leave the pattern unchanged.
    ///
    /// The caller can decline the work bounds before the proof. With a
    /// layout, eliminate blocks `layout.groups()..pattern.nblk_cols()`.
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
            let cost = bounds(&part, eliminated, &pairs, keys.len());
            report.width = cost.width;
            accept(cost)?;
            grouped(&part, eliminated, &pairs, &keys)
        });
        match result {
            Ok((pattern, layout)) => {
                report.status = Status::Grouped;
                (pattern, Some(layout), report)
            }
            Err(reason) => {
                report.status = reason;
                (Pattern::from_sorted_keys(part.clone(), part, &keys), None, report)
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
    if kept % 2 != 0 {
        return Err(Status::OddKeptCount);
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
    if links.len() < kept / 2 {
        return Err(Status::Incomplete);
    }
    if eliminated.iter().any(|&i| i >= n)
        || eliminated.windows(2).any(|p| p[0] >= p[1])
        || part.windows(2).any(|p| p[0] >= p[1])
    {
        return Err(Status::InvalidStructure);
    }
    let mut members = Vec::with_capacity(kept);
    let mut pairs = Vec::with_capacity(kept / 2);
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

fn bounds(part: &[SparseIndex], eliminated: &[usize], pairs: &[(usize, usize)], cells: usize) -> GroupingCost {
    let span = |i: usize| (part[i + 1] - part[i]) as usize;
    let width = pairs.iter().map(|&(a, b)| span(a) + span(b)).max().unwrap();
    let widest_eliminated = eliminated.iter().copied().map(span).max().unwrap();
    // Apart from one diagonal per block and one internal edge per pair,
    // each two distinct cells must form one coupling to a pair.
    let external = cells.saturating_sub(part.len() - 1).saturating_sub(pairs.len());
    let coupling_values = (external / 2).saturating_mul(width).saturating_mul(widest_eliminated);
    GroupingCost {
        width,
        eliminated_width: widest_eliminated,
        coupling_values,
    }
}

fn grouped(
    part: &[SparseIndex],
    eliminated: &[usize],
    pairs: &[(usize, usize)],
    keys: &[u64],
) -> Result<(Pattern, GroupedLayout), Status> {
    let groups = pairs.len();
    let kept = 2 * groups;
    let n = part.len() - 1;
    let order = || {
        pairs
            .iter()
            .flat_map(|&(a, b)| [a, b])
            .chain(eliminated.iter().copied())
    };
    let mut label = vec![0u32; n];
    let mut cuts = Vec::with_capacity(groups + eliminated.len() + 1);
    let mut end = 0;
    cuts.push(end);
    for (i, b) in order().enumerate() {
        label[b] = u32::try_from(i).map_err(|_| Status::IndexOverflow)?;
        end += part[b + 1] - part[b];
        if i >= kept || i % 2 != 0 {
            cuts.push(end);
        }
    }
    let endpoints = |key: u64| {
        let a = label[key as u32 as usize] as usize;
        let b = label[(key >> 32) as usize] as usize;
        (a.min(b), a.max(b))
    };

    // The keys are unique. Counting the only permitted diagonal and
    // kept-kept edges therefore also proves none are missing.
    let mut diag = 0;
    let mut internal = 0;
    let mut offsets = vec![0usize; eliminated.len() + 1];
    for &key in keys {
        let (a, b) = endpoints(key);
        if a == b {
            diag += 1;
        } else if b < kept {
            if a / 2 != b / 2 {
                return Err(Status::ExtraEdge);
            }
            internal += 1;
        } else if a < kept {
            offsets[b - kept + 1] += 1;
        } else {
            return Err(Status::InvalidStructure);
        }
    }
    if diag != n {
        return Err(Status::InvalidStructure);
    }
    if internal != groups {
        return Err(Status::MissingEdge);
    }
    let mut len = 0;
    for offset in &mut offsets[1..] {
        if *offset % 2 != 0 {
            return Err(Status::DifferentNeighbors);
        }
        len += *offset;
        *offset = len;
    }

    // For a fixed eliminated block E the neighbors below E occur in
    // column E, then the neighbors above E in ascending column order.
    // Fill backwards to reuse the ends as starts. Keep the original
    // keys intact until even the last coupling has been verified.
    let mut neighbors = vec![0u32; len];
    for &key in keys.iter().rev() {
        let (a, b) = endpoints(key);
        if a < kept && b >= kept {
            let offset = &mut offsets[b - kept + 1];
            *offset -= 1;
            neighbors[*offset] = a as u32;
        }
    }
    drop(label);
    let mut seen = vec![usize::MAX; groups];
    let cols = cuts.len() - 1;
    let mut ptr = Vec::with_capacity(cols + 1);
    let mut rows = Vec::with_capacity(cols + len / 2);
    let mut values = Vec::with_capacity(cols + len / 2 + 1);
    ptr.push(0);
    values.push(0);
    for col in 0..cols {
        let width = cuts[col + 1] - cuts[col];
        if col >= groups {
            let e = col - groups;
            let start = offsets[e + 1];
            let end = offsets.get(e + 2).copied().unwrap_or(len);
            let before = rows.len();
            for &member in &neighbors[start..end] {
                let g = member as usize / 2;
                if member % 2 == 0 {
                    // Pairs are numbered by first member. Their first
                    // occurrences are already in block row order.
                    seen[g] = e;
                    rows.push(g as SparseIndex);
                    push_offset(&mut values, width, cuts[g + 1] - cuts[g]).ok_or(Status::IndexOverflow)?;
                } else if seen[g] != e {
                    return Err(Status::DifferentNeighbors);
                }
            }
            // Every second member had a first. Equal counts prove the
            // converse, including when a pair's members are far apart.
            if rows.len() - before != (end - start) / 2 {
                return Err(Status::DifferentNeighbors);
            }
        }
        rows.push(col as SparseIndex);
        push_offset(&mut values, width, width).ok_or(Status::IndexOverflow)?;
        ptr.push(SparseIndex::try_from(rows.len()).map_err(|_| Status::IndexOverflow)?);
    }
    if seen.contains(&usize::MAX) {
        return Err(Status::NoNeighbors);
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
            groups,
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
        assert!(!ok(&[2], &pairs[..1]));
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
        assert_eq!(inspect(&links[..1], &[]), Status::Incomplete);
        assert_eq!(inspect(&[(0, 1), (0, 2)], &[]), Status::SharedBlock);
        assert_eq!(inspect(&[(0, 1), (2, 4)], &[]), Status::InvalidEndpoint);
        assert_eq!(inspect(&links, &[(1, 2)]), Status::ExtraEdge);
        assert_eq!(inspect(&links, &[(3, 4)]), Status::DifferentNeighbors);
        assert_eq!(inspect(&links, &[]), Status::NoNeighbors);
        for (elim, expected) in [(&[3, 4][..], Status::OddKeptCount), (&[0, 1, 2, 3], Status::TooFewKept)] {
            let (_, _, report) = SchurGrouping::Auto.pattern_with_report(
                part.to_vec(),
                elim,
                &cells,
                1,
                |_| panic!("unexpected pricing"),
                |_| panic!("unexpected discovery"),
            );
            assert_eq!(report.status, expected);
        }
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
        let part = [0, 2, 3, 4, 8, 11, 12];
        let elim = [1, 4];
        let pairs = [(0usize, 5usize), (2, 3)];
        let links = [(4, 3), (0, 11), (11, 0)];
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
                        && [0, 2, 3, 5].iter().all(|&k| k == a || k == b || (!h[a][k] && !h[b][k]))
                        && elim.iter().any(|&e| h[a][e])
                        && elim.iter().all(|&e| h[a][e] == h[b][e])
                });
            let (pattern, layout) = plan(&part, &elim, &cells, &links);
            assert_eq!(layout.is_some(), expected, "mask {mask}");
            let Some(layout) = layout else {
                assert_eq!(pattern.parts(), ordinary(&part, &cells).parts());
                continue;
            };
            accepted += 1;
            assert_eq!(layout.groups(), 2);
            assert_eq!(layout.to_public(), &[0, 1, 11, 3, 4, 5, 6, 7, 2, 8, 9, 10]);
            assert_eq!(pattern.col_part(), &[0, 3, 8, 9, 12]);
            let permuted: Vec<_> = cells
                .iter()
                .map(|&(i, j)| (layout.to_solver()[i as usize], layout.to_solver()[j as usize]))
                .collect();
            let reference = ordinary(&[0, 3, 8, 9, 12], &permuted);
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
                let (p, l) = plan(&part, &elim, &missing, &links);
                assert!(l.is_none());
                assert_eq!(p.parts(), ordinary(&part, &missing).parts());
            }
        }
        assert_eq!(accepted, 9);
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
        assert_eq!(pattern.col_part(), &[0, 4, 6]);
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
