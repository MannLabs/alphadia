use super::decoy::{decoy_precursors, DecoyType};
use super::flat::{flatten, DenseFragments, FlatPrecursors, FlattenParameters};
use crate::peptide::fragment::fragment_mz;
use crate::test_fixtures::{b_z1, constants, no_modifications, targets, y_z1, G, K, L, V};

#[test]
fn test_diann_decoy_mutates_the_second_and_the_second_to_last_amino_acid() {
    assert_eq!(DecoyType::Diann.decoy(b"GAKLK").unwrap(), b"GLKVK");
}

#[test]
fn test_diann_keep_proline_decoy_keeps_a_proline_before_the_c_terminus() {
    assert_eq!(
        DecoyType::DiannKeepProline.decoy(b"GAKLPK").unwrap(),
        b"GLKVPK"
    );
    assert_eq!(
        DecoyType::DiannKeepProline.decoy(b"GAKLK").unwrap(),
        b"GLKVK"
    );
}

#[test]
fn test_diann_inner_decoy_mutates_the_third_and_the_third_to_last_amino_acid() {
    assert_eq!(
        DecoyType::DiannInner.decoy(b"GAKLAKGK").unwrap(),
        b"GALLALGK"
    );
    // a proline moves the mutation inwards
    assert_eq!(
        DecoyType::DiannInner.decoy(b"GAPLAPGK").unwrap(),
        b"GAPVLPGK"
    );
}

#[test]
fn test_pseudo_reverse_decoy_reverses_all_but_the_last_amino_acid() {
    assert_eq!(DecoyType::PseudoReverse.decoy(b"GAKLK").unwrap(), b"LKAGK");
}

#[test]
fn test_decoy_of_a_short_sequence_or_an_unknown_amino_acid_is_an_error() {
    assert!(DecoyType::Diann.decoy(b"GAK").is_err());
    assert!(DecoyType::Diann.decoy(b"G!KLK").is_err());
    assert!(DecoyType::parse("unknown").is_err());
}

#[test]
fn test_decoy_precursors_removes_decoys_with_a_target_sequence() {
    // Given: GLKVK is the decoy of GAKLK, and a target
    let t = targets(b"GAKLKGLKVK", &[5, 5], &[2, 3], &[0, 0]);
    let c = constants();

    // When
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
    fragment_mz(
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

    // When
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
    fragment_mz(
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
    let result = flatten(
        &precursors,
        &t,
        &no_modifications(),
        &[b_z1()],
        &dense,
        &constants(),
        parameters,
    );
    assert!(result.is_err());
}
