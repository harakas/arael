//! Compile-fail fixtures for `#[arael(constraint(...))]` attribute
//! argument shapes the parser rejects. The positional form is
//! restricted to one block; every N >= 2 list (including the 2-item
//! `[<local_self_block>, root.<triplet>]` shape) must be bracketed.
//!
//! Regenerate snapshots with:
//!     TRYBUILD=overwrite cargo test --test constraint_attr_errors

#[test]
fn constraint_attr_compile_errors() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/constraint_attr_errors/positional_three_way.rs");
    t.compile_fail("tests/constraint_attr_errors/positional_two_non_root.rs");
    t.compile_fail("tests/constraint_attr_errors/positional_root_triplet.rs");
    t.compile_fail("tests/constraint_attr_errors/typo_gaurd.rs");
    t.compile_fail("tests/constraint_attr_errors/parent_bad_value.rs");
    t.compile_fail("tests/constraint_attr_errors/cross_bad_arity.rs");
    t.compile_fail("tests/constraint_attr_errors/root_typo_keyword.rs");
    t.compile_fail("tests/constraint_attr_errors/root_cost_plain_combined.rs");
    t.compile_fail("tests/constraint_attr_errors/root_wide_sums_combined.rs");
    t.compile_fail("tests/constraint_attr_errors/mixed_wide_mismatch.rs");
    t.compile_fail("tests/constraint_attr_errors/marginalize_bad_field.rs");
    t.compile_fail("tests/constraint_attr_errors/root_fit_combined.rs");
    t.compile_fail("tests/constraint_attr_errors/root_before_entity.rs");
    t.compile_fail("tests/constraint_attr_errors/same_name_structs.rs");
    t.compile_fail("tests/constraint_attr_errors/root_selfblock_missing_field.rs");
    t.compile_fail("tests/constraint_attr_errors/root_selfblock_entity_params.rs");
    t.compile_fail("tests/constraint_attr_errors/duplicate_containment.rs");
    t.compile_fail("tests/constraint_attr_errors/optional_duplicate_containment.rs");
    t.compile_fail("tests/constraint_attr_errors/cross_on_single_instance.rs");
    t.compile_fail("tests/constraint_attr_errors/nested_duplicate_containment.rs");
    t.compile_fail("tests/constraint_attr_errors/cyclic_containment_ref.rs");
    t.compile_fail("tests/constraint_attr_errors/parent_selfblock_entity_params.rs");
    t.compile_fail("tests/constraint_attr_errors/parent_selfblock_root_parent.rs");
    t.compile_fail("tests/constraint_attr_errors/alias_container.rs");
    t.compile_fail("tests/constraint_attr_errors/alias_container_late.rs");
    t.compile_fail("tests/constraint_attr_errors/block_precision_f32_under_f64.rs");
    t.compile_fail("tests/constraint_attr_errors/block_precision_f64_under_f32.rs");
    t.compile_fail("tests/constraint_attr_errors/block_precision_nested.rs");
    t.compile_fail("tests/constraint_attr_errors/block_precision_generic_inst.rs");
    t.compile_fail("tests/constraint_attr_errors/block_precision_mixed_fields.rs");
    t.compile_fail("tests/constraint_attr_errors/parent_triplet_bad_field.rs");
    t.compile_fail("tests/constraint_attr_errors/parent_triplet_root_parent.rs");
    t.compile_fail("tests/constraint_attr_errors/root_triplet_bad_field.rs");
    t.compile_fail("tests/constraint_attr_errors/coo_as_a_model_field.rs");
    t.compile_fail("tests/constraint_attr_errors/coo_both_co_entities.rs");
    t.compile_fail("tests/constraint_attr_errors/coo_no_co_entity.rs");
    t.compile_fail("tests/constraint_attr_errors/coo_reserved_field_name.rs");
    t.compile_fail("tests/constraint_attr_errors/coo_with_crossblocks.rs");
    t.compile_fail("tests/constraint_attr_errors/coo_before_selfblock.rs");
    t.compile_fail("tests/constraint_attr_errors/coo_twice.rs");
    t.compile_fail("tests/constraint_attr_errors/coo_three_entries.rs");
    t.compile_fail("tests/constraint_attr_errors/coo_dotted_companion.rs");
    t.compile_fail("tests/constraint_attr_errors/coo_own_params_no_refs.rs");
    t.compile_fail("tests/constraint_attr_errors/coo_own_params_with_refs.rs");
    t.compile_fail("tests/constraint_attr_errors/coo_data_refs_only.rs");
    t.compile_fail("tests/constraint_attr_errors/coo_nary_reads_root.rs");
    t.compile_fail("tests/constraint_attr_errors/cross_block_unwritten.rs");
    // A root is only generated threaded under the `threads` feature;
    // without it the root is sequential, needs no `Sync`, and compiles.
    if cfg!(feature = "threads") {
        t.compile_fail("tests/constraint_attr_errors/par_not_sync.rs");
    }
    t.compile_fail("tests/constraint_attr_errors/option_after_root.rs");
    t.compile_fail("tests/constraint_attr_errors/nested_after_root.rs");
    t.compile_fail("tests/constraint_attr_errors/parent_cross_bad_field.rs");
    t.compile_fail("tests/constraint_attr_errors/parent_cross_entity_params.rs");
    t.compile_fail("tests/constraint_attr_errors/parent_cross_ref_mismatch.rs");
    t.compile_fail("tests/constraint_attr_errors/parent_cross_extra_blocks.rs");
    t.compile_fail("tests/constraint_attr_errors/parent_cross_root_parent.rs");
    t.compile_fail("tests/constraint_attr_errors/mixed_own_side.rs");
    t.compile_fail("tests/constraint_attr_errors/mixed_bad_parent_field.rs");
    t.compile_fail("tests/constraint_attr_errors/mixed_no_ancestor.rs");
    t.compile_fail("tests/constraint_attr_errors/mixed_alias_collision.rs");
    t.compile_fail("tests/constraint_attr_errors/parent_cross_unclaimed.rs");
    t.compile_fail("tests/constraint_attr_errors/parent_cross_mixed_attrs.rs");
    t.compile_fail("tests/constraint_attr_errors/parent_cross_refs_ambiguous.rs");
    t.compile_fail("tests/constraint_attr_errors/parent_cross_over_bad.rs");
    t.compile_fail("tests/constraint_attr_errors/parent_cross_over_aliased.rs");
    t.compile_fail("tests/constraint_attr_errors/parent_cross_parent_params.rs");
    t.compile_fail("tests/constraint_attr_errors/parent_cross_bare_ref_read.rs");
    t.compile_fail("tests/constraint_attr_errors/parent_cross_unknown_parent_field.rs");
    t.compile_fail("tests/constraint_attr_errors/parent_value_param_read.rs");
    t.compile_fail("tests/constraint_attr_errors/parent_value_two_levels.rs");
    t.compile_fail("tests/constraint_attr_errors/parent_value_root_held.rs");
    t.compile_fail("tests/constraint_attr_errors/parent_value_ambiguous.rs");
    t.compile_fail("tests/constraint_attr_errors/parent_value_guard_root_held.rs");
    t.compile_fail("tests/constraint_attr_errors/parent_alias_field_collision.rs");
    t.compile_fail("tests/constraint_attr_errors/parent_alias_binding_collision.rs");
    t.compile_fail("tests/constraint_attr_errors/data_ref_parent_ref_not_of_form.rs");
    t.compile_fail("tests/constraint_attr_errors/data_ref_parent_chain_outside_form.rs");
    t.compile_fail("tests/constraint_attr_errors/data_ref_bad_anchor.rs");
    t.compile_fail("tests/constraint_attr_errors/data_ref_uncovered_param_ref.rs");
    t.compile_fail("tests/constraint_attr_errors/data_ref_not_collection.rs");
    t.compile_fail("tests/constraint_attr_errors/data_ref_shadows_parent_slot.rs");
    t.compile_fail("tests/constraint_attr_errors/same_name_models.rs");
    t.compile_fail("tests/constraint_attr_errors/same_name_functions.rs");
}
