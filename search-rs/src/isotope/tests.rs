use super::*;

use crate::constants::{FragmentType, Loss};
use crate::speclib_flat::{LibraryColumns, SpecLibFlat};

const PRECURSOR_IDX: usize = 3;

/// A precursor with singly charged y ions at `fragment_mz` and the given charges, numbered from 2
fn precursor(fragment_mz: &[f32], fragment_charge: &[u8]) -> Precursor {
    let n = fragment_mz.len();
    Precursor {
        precursor_idx: PRECURSOR_IDX,
        mz: 500.0,
        mz_library: 500.0,
        rt: 10.0,
        rt_library: 10.0,
        mobility: f32::NAN,
        naa: 20,
        charge: 2,
        fragment_mz: fragment_mz.to_vec(),
        fragment_mz_library: fragment_mz.to_vec(),
        fragment_intensity: vec![1.0; n],
        fragment_cardinality: vec![1; n],
        fragment_charge: fragment_charge.to_vec(),
        fragment_loss_type: vec![Loss::NONE; n],
        fragment_number: (2..2 + n as u8).collect(),
        fragment_position: (2..2 + n as u8).collect(),
        fragment_type: vec![FragmentType::Y; n],
        fragment_isotope: vec![MONOISOTOPIC; n],
        isotope_abundance: None,
    }
}

/// A library with one precursor per entry of `fragment_mz`, each with the same y ions 2, 3, .. at its m/z values,
/// in the given elution groups
fn library(fragment_mz: &[Vec<f32>], elution_groups: &[usize]) -> SpecLibFlat {
    let num_precursors = fragment_mz.len();
    let n = fragment_mz[0].len();
    SpecLibFlat::new(
        LibraryColumns {
            precursor_idx: (0..num_precursors).collect(),
            precursor_mz_library: vec![500.0; num_precursors],
            precursor_rt_library: vec![10.0; num_precursors],
            precursor_naa: vec![20; num_precursors],
            precursor_elution_group_idx: elution_groups.to_vec(),
            flat_frag_start_idx: (0..num_precursors).map(|p| p * n).collect(),
            flat_frag_stop_idx: (0..num_precursors).map(|p| (p + 1) * n).collect(),
            fragment_mz_library: fragment_mz.concat(),
            fragment_intensity: vec![1.0; num_precursors * n],
            fragment_cardinality: vec![1; num_precursors * n],
            fragment_charge: vec![1; num_precursors * n],
            fragment_loss_type: vec![Loss::NONE; num_precursors * n],
            fragment_number: (0..num_precursors).flat_map(|_| 2..2 + n as u8).collect(),
            fragment_position: (0..num_precursors).flat_map(|_| 2..2 + n as u8).collect(),
            fragment_type: vec![FragmentType::Y; num_precursors * n],
            ..LibraryColumns::default()
        }
        .with_default_annotations(),
    )
    .unwrap()
}

/// The eligibility of every precursor of `lib`, with its elution group
fn eligibility(lib: &SpecLibFlat) -> Vec<Vec<bool>> {
    (0..lib.num_precursors())
        .map(|i| {
            isotope_eligible_fragments(&lib.get_precursor(i), lib.elution_group_members(i), 7.0)
        })
        .collect()
}

#[test]
fn test_ions_two_isotope_spacings_from_the_same_ion_in_the_elution_group_are_not_eligible() {
    // Given: an elution group with a precursor, a second charge state with the same ions and a precursor whose y3
    // is two isotope spacings heavier
    let lib = library(
        &[
            vec![400.0, 1500.0],
            vec![400.0, 1500.0],
            vec![414.0, 1500.0 + 2.0 * ISOTOPE_SPACING],
        ],
        &[7, 7, 7],
    );

    // When: the eligibility of each precursor is calculated
    let eligible = eligibility(&lib);

    // Then: the y3 ion of every precursor is not eligible, and the y2 ions and the identical ions are
    assert_eq!(eligible, vec![vec![true, false]; 3]);
}

#[test]
fn test_ions_of_different_elution_groups_are_not_compared() {
    // Given: two precursors whose y3 ions are one isotope spacing apart, in different elution groups
    let lib = library(
        &[vec![400.0, 1500.0], vec![414.0, 1500.0 + ISOTOPE_SPACING]],
        &[7, 8],
    );

    // When: the eligibility of each precursor is calculated
    let eligible = eligibility(&lib);

    // Then: every ion is eligible
    assert_eq!(eligible, vec![vec![true, true]; 2]);
}

#[test]
fn test_fragments_whose_isotope_xic_overlaps_a_peak_of_another_fragment_are_not_eligible() {
    // Given: a fragment at 500, a fragment at its M+1 m/z, a doubly charged fragment two isotope spacings below
    // 800 and a distant fragment
    let precursor = precursor(
        &[
            500.0,
            500.0 + ISOTOPE_SPACING,
            800.0 - ISOTOPE_SPACING,
            800.0,
            1100.0,
        ],
        &[1, 1, 2, 1, 1],
    );

    // When: the eligibility is calculated
    let eligible = isotope_eligible_fragments(&precursor, [], 7.0);

    // Then: the first two fragments overlap each other, the 800 fragment's M-1 overlaps the M+2 peak of the
    // doubly charged fragment, and the distant fragment is eligible
    assert_eq!(eligible, vec![false, false, true, false, true]);
}

#[test]
fn test_isotope_shift_does_not_depend_on_the_order_of_the_ions() {
    // Given: pairs of ions near the edge of the tolerance window of one and two isotope spacings
    let pairs: Vec<(f32, f32)> = (0..2000)
        .map(|i| {
            let mz = 300.0 + i as f32 * 0.7;
            let offset = (i % 7) as f32 * 0.002 - 0.006;
            (mz, mz + (1 + i % 2) as f32 * ISOTOPE_SPACING + offset)
        })
        .collect();

    // When: each pair is checked in both orders
    let results: Vec<(bool, bool)> = pairs
        .iter()
        .map(|&(a, b)| {
            (
                is_isotope_shift(a, b, 1, 7.0),
                is_isotope_shift(b, a, 1, 7.0),
            )
        })
        .collect();

    // Then: both orders give the same result
    for ((a, b), (forward, backward)) in pairs.iter().zip(&results) {
        assert_eq!(forward, backward, "{a} {b}");
    }
}
