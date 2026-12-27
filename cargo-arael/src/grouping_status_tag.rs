/// The SchurGroupingStatus tag of a status; 20 is Other, a status newer
/// than this interface.
fn grouping_status_tag(s: arael::simple_lm::SchurGroupingStatus) -> u32 {
    use arael::simple_lm::SchurGroupingStatus as S;
    match s {
        S::Off => 0,
        S::Grouped => 1,
        S::NoReduction => 2,
        S::AutomaticPolicy => 3,
        S::Iterative => 4,
        S::ExplicitOrdering => 5,
        S::TooFewKept => 6,
        S::NoCandidates => 7,
        S::SharedBlock => 8,
        S::InvalidEndpoint => 9,
        S::WidthLimit => 10,
        S::Cache => 11,
        S::DeviceLimit => 12,
        S::ExtraEdge => 13,
        S::MissingEdge => 14,
        S::DifferentNeighbors => 15,
        S::NoNeighbors => 16,
        S::IndexOverflow => 17,
        S::InvalidStructure => 18,
        S::Declined => 19,
        _ => 20,
    }
}
