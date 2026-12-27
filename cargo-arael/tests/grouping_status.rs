// The tags of SchurGroupingStatus. The function pasted into the generated
// code is compiled here against a stand-in for arael that has one status
// more than the interface knows.

mod arael {
    pub mod simple_lm {
        #[derive(Clone, Copy, Debug)]
        pub enum SchurGroupingStatus {
            Off,
            Grouped,
            NoReduction,
            AutomaticPolicy,
            Iterative,
            ExplicitOrdering,
            TooFewKept,
            NoCandidates,
            SharedBlock,
            InvalidEndpoint,
            WidthLimit,
            Cache,
            DeviceLimit,
            ExtraEdge,
            MissingEdge,
            DifferentNeighbors,
            NoNeighbors,
            IndexOverflow,
            InvalidStructure,
            Declined,
            Newer,
        }
    }
}

use arael::simple_lm::SchurGroupingStatus as Status;

include!("../src/grouping_status_tag.rs");

const KNOWN: [Status; 20] = [
    Status::Off,
    Status::Grouped,
    Status::NoReduction,
    Status::AutomaticPolicy,
    Status::Iterative,
    Status::ExplicitOrdering,
    Status::TooFewKept,
    Status::NoCandidates,
    Status::SharedBlock,
    Status::InvalidEndpoint,
    Status::WidthLimit,
    Status::Cache,
    Status::DeviceLimit,
    Status::ExtraEdge,
    Status::MissingEdge,
    Status::DifferentNeighbors,
    Status::NoNeighbors,
    Status::IndexOverflow,
    Status::InvalidStructure,
    Status::Declined,
];

/// The `Name = number` lines of an enum, from its opening line to the first
/// line that starts with `end`.
fn values(text: &str, open: &str, end: &str) -> Vec<(String, u32)> {
    let body = text.split_once(open).unwrap_or_else(|| panic!("no `{open}`")).1;
    body.lines()
        .skip(1)
        .take_while(|l| !l.starts_with(end))
        .filter_map(|l| l.trim().split_once(" = "))
        .map(|(name, n)| {
            let digits: String = n.chars().take_while(char::is_ascii_digit).collect();
            (name.to_string(), digits.parse().unwrap())
        })
        .collect()
}

fn upper_snake(name: &str) -> String {
    let mut out = String::new();
    for c in name.chars() {
        if c.is_ascii_uppercase() && !out.is_empty() {
            out.push('_');
        }
        out.push(c.to_ascii_uppercase());
    }
    out
}

#[test]
fn a_status_newer_than_the_interface_is_other() {
    let other = grouping_status_tag(Status::Newer);
    let hpp = values(include_str!("../headers/arael/solver.hpp"), "enum class SchurGroupingStatus", "}");
    assert_eq!(hpp.last(), Some(&("Other".to_string(), other)));
    for status in KNOWN {
        assert_ne!(grouping_status_tag(status), other, "{status:?}");
    }
}

#[test]
fn every_interface_has_the_tags_of_the_shim() {
    let mut tags: Vec<_> = KNOWN.iter().map(|&s| (format!("{s:?}"), grouping_status_tag(s))).collect();
    tags.push(("Other".to_string(), grouping_status_tag(Status::Newer)));

    let hpp = values(include_str!("../headers/arael/solver.hpp"), "enum class SchurGroupingStatus", "}");
    assert_eq!(hpp, tags);
    let wasm = values(include_str!("golden/fit_wasm.rs"), "pub enum JsSchurGroupingStatus", "}");
    assert_eq!(wasm, tags);
    let py = values(include_str!("../python/arael/solver.py"), "class SchurGroupingStatus(", "class ");
    let upper: Vec<_> = tags.iter().map(|(name, n)| (upper_snake(name), *n)).collect();
    assert_eq!(py, upper);
}
