use super::base::{BasePrecursors, FlatFragmentColumns, SpecLibBase};
use super::decoy::{decoy_precursors, DecoyType};
use super::flat::{flatten, DenseFragments, FlatPrecursors, FlattenParameters};
use crate::peptide::fragment::calc_fragment_mz_values;
use crate::test_fixtures::{b_z1, constants, no_modifications, targets, y_z1, A, G, K, L, V};

#[test]
fn test_diann_decoy_mutates_the_second_and_the_second_to_last_amino_acid() {
    // Given: a target sequence
    let sequence = b"GAKLK";

    // When: the DIA-NN decoy is made
    let decoy = DecoyType::Diann.decoy(sequence).unwrap();

    // Then: A becomes L and L becomes V
    assert_eq!(decoy, b"GLKVK");
}

#[test]
fn test_diann_keep_proline_decoy_keeps_a_proline_before_the_c_terminus() {
    // Given: a sequence with a proline before the C-terminus, and a sequence without
    let with_proline = b"GAKLPK";
    let without_proline = b"GAKLK";

    // When: the decoys are made
    let decoys = [
        DecoyType::DiannKeepProline.decoy(with_proline).unwrap(),
        DecoyType::DiannKeepProline.decoy(without_proline).unwrap(),
    ];

    // Then: the proline stays, and the amino acid before it is mutated
    assert_eq!(decoys[0], b"GLKVPK");
    assert_eq!(decoys[1], b"GLKVK");
}

#[test]
fn test_diann_inner_decoy_mutates_the_third_and_the_third_to_last_amino_acid() {
    // Given: a sequence without proline, and a sequence with a proline at both mutated positions
    let without_proline = b"GAKLAKGK";
    let with_proline = b"GAPLAPGK";

    // When: the decoys are made
    let decoys = [
        DecoyType::DiannInner.decoy(without_proline).unwrap(),
        DecoyType::DiannInner.decoy(with_proline).unwrap(),
    ];

    // Then: a proline moves the mutation to the inside of the sequence
    assert_eq!(decoys[0], b"GALLALGK");
    assert_eq!(decoys[1], b"GAPVLPGK");
}

#[test]
fn test_pseudo_reverse_decoy_reverses_all_but_the_last_amino_acid() {
    // Given: a target sequence
    let sequence = b"GAKLK";

    // When: the pseudo-reverse decoy is made
    let decoy = DecoyType::PseudoReverse.decoy(sequence).unwrap();

    // Then: the sequence without the C-terminal amino acid is reversed
    assert_eq!(decoy, b"LKAGK");
}

#[test]
fn test_decoy_of_a_short_sequence_or_an_unknown_amino_acid_is_an_error() {
    // Given: a sequence of 3 amino acids, an unknown amino acid and an unknown decoy type
    let short_sequence = b"GAK";
    let unknown_amino_acid = b"G!KLK";

    // When: the decoys are made and the decoy type is parsed
    let short = DecoyType::Diann.decoy(short_sequence);
    let unknown = DecoyType::Diann.decoy(unknown_amino_acid);
    let unknown_type = DecoyType::parse("unknown");

    // Then: each is an error
    assert!(short.is_err());
    assert!(unknown.is_err());
    assert!(unknown_type.is_err());
}

#[test]
fn test_decoy_precursors_removes_decoys_with_a_target_sequence() {
    // Given: GLKVK is the decoy of GAKLK, and a target
    let t = targets(b"GAKLKGLKVK", &[5, 5], &[2, 3], &[0, 0]);
    let c = constants();

    // When: the decoy precursors are made
    let (keep, mz) = decoy_precursors(&t, &no_modifications(), &c, DecoyType::Diann).unwrap();

    // Then: the decoy of GAKLK is removed. Its m/z is that of GLKVK.
    assert_eq!(keep, [false, true]);
    let mass = -0.0 + G + L + K + V + K + c.h2o + 0.0;
    assert_eq!(mz[0], mass / 2.0 + c.proton);
}

#[test]
fn test_flatten_keeps_the_top_k_fragments_and_counts_equal_fragments_of_the_elution_group() {
    // Given: two targets of one elution group with the same sequence and the charges 2 and 3, and their
    // decoys. Each target has 4 rows of the types b_z1 and y_z1.
    let t = targets(b"GAKLKGAKLK", &[5, 5], &[2, 3], &[0, 0]);
    let types = [b_z1(), y_z1()];
    let c = constants();
    let (mut masses, mut row_mz) = (Vec::new(), Vec::new());
    calc_fragment_mz_values(
        b"GAKLK",
        2,
        &no_modifications(),
        0,
        &types,
        &c,
        &mut masses,
        &mut row_mz,
    )
    .unwrap();
    let mz = [row_mz.clone(), row_mz.clone()].concat();
    let intensity: Vec<f32> = [0.1, 0.9, 0.5, 0.0, 0.3, 0.7, 0.2, 0.6].repeat(2);
    let dense = DenseFragments {
        mz: &mz,
        intensity: &intensity,
        num_types: 2,
        frag_start_idx: &[0, 4],
        frag_stop_idx: &[4, 8],
    };
    let precursors = FlatPrecursors {
        source: &[0, 1, 1, 0],
        decoy: &[0, 1, 0, 1],
        elution_group_idx: &[7, 7, 7, 7],
    };
    let parameters = FlattenParameters {
        top_k: 3,
        min_fragment_intensity: 0.05,
        decoy_type: DecoyType::Diann,
    };

    // When: the library is flattened with the 3 most intense fragments
    let flat = flatten(
        &precursors,
        &t,
        &no_modifications(),
        &types,
        &dense,
        &c,
        parameters,
    )
    .unwrap();

    // Then: the targets come first, each with its 3 most intense fragments in dense order
    assert_eq!(flat.flat_frag_start_idx, [0, 9, 3, 6]);
    assert_eq!(flat.flat_frag_stop_idx, [3, 12, 6, 9]);
    assert_eq!(flat.intensity[..3], [0.9, 0.7, 0.6]);
    assert_eq!(flat.position[..3], [0, 2, 3]);
    assert_eq!(flat.number[..3], [4, 2, 1]);
    assert_eq!(flat.fragment_type[..3], [b'y', b'y', b'y']);
    assert_eq!(flat.mz[..3], [mz[1], mz[5], mz[7]]);
    // the two targets have the same fragments, and so have the two decoys
    assert_eq!(flat.cardinality, [2; 12]);
    // the decoy fragments are those of the decoy sequence
    calc_fragment_mz_values(
        b"GLKVK",
        2,
        &no_modifications(),
        0,
        &types,
        &c,
        &mut masses,
        &mut row_mz,
    )
    .unwrap();
    assert_eq!(flat.mz[6..9], [row_mz[1], row_mz[5], row_mz[7]]);
}

#[test]
fn test_flatten_of_unsorted_elution_groups_is_an_error() {
    // Given: two precursors with the elution groups 2 and 1
    let t = targets(b"GAKLK", &[5], &[2], &[0]);
    let dense = DenseFragments {
        mz: &[1.0; 4],
        intensity: &[1.0; 4],
        num_types: 1,
        frag_start_idx: &[0],
        frag_stop_idx: &[4],
    };
    let precursors = FlatPrecursors {
        source: &[0, 0],
        decoy: &[0, 1],
        elution_group_idx: &[2, 1],
    };
    let parameters = FlattenParameters {
        top_k: 3,
        min_fragment_intensity: 0.0,
        decoy_type: DecoyType::Diann,
    };

    // When: the library is flattened
    let result = flatten(
        &precursors,
        &t,
        &no_modifications(),
        &[b_z1()],
        &dense,
        &constants(),
        parameters,
    );

    // Then: the order of the elution groups is an error
    assert!(result.is_err());
}

/// A library of GAK and AK with the types b_z1 and y_z1.
fn base_library() -> SpecLibBase {
    let precursors = BasePrecursors {
        sequence: vec!["GAK".to_string(), "AK".to_string()],
        charge: vec![1, 1],
        modification: vec![0, 0],
        patterns: no_modifications(),
    };
    SpecLibBase::new(precursors, vec![b_z1(), y_z1()]).unwrap()
}

#[test]
fn test_calc_fragment_mz_stores_the_precursors_one_after_another() {
    // Given
    let mut library = base_library();
    let c = constants();

    // When
    library.calc_fragment_mz(&c).unwrap();

    // Then: two rows of GAK, one row of AK
    assert_eq!(library.frag_start_idx, [0, 2]);
    assert_eq!(library.frag_stop_idx, [2, 3]);
    let b: Vec<f32> = library.fragment_mz.iter().step_by(2).copied().collect();
    assert_eq!(b, [G, G + A, A].map(|mass| (mass + c.proton) as f32));
}

#[test]
fn test_update_dense_matrices_puts_each_fragment_in_its_row_and_column() {
    // Given: b1 and y1 of AK, a charge that is not in the types, and a precursor that is not in the library
    let mut library = base_library();
    let fragments = FlatFragmentColumns {
        precursor_idx: &[7, 7, 7, 9],
        fragment_type: b"bybb",
        loss_type: &[0; 4],
        charge: &[1, 1, 3, 1],
        position: &[0; 4],
        intensity: &[1.0, 2.0, 3.0, 4.0],
        correlation: &[0.1, 0.2, 0.3, 0.4],
    };

    // When
    library
        .update_dense_matrices(&fragments, &[(7, 1)].into())
        .unwrap();

    // Then
    assert_eq!(library.fragment_intensity, [0.0, 0.0, 0.0, 0.0, 1.0, 2.0]);
    let tables: Vec<_> = library.precursor_fragments_mut();
    assert_eq!(tables[0].1, [0.0; 4]);
    assert_eq!(tables[1].0, [1.0, 2.0]);
    assert_eq!(tables[1].1, [0.1, 0.2]);
}

#[test]
fn test_update_dense_matrices_rejects_a_position_outside_of_the_precursor() {
    let fragments = FlatFragmentColumns {
        precursor_idx: &[7],
        fragment_type: b"b",
        loss_type: &[0],
        charge: &[1],
        position: &[2],
        intensity: &[1.0],
        correlation: &[0.1],
    };
    assert!(base_library()
        .update_dense_matrices(&fragments, &[(7, 0)].into())
        .is_err());
}
