use super::*;
use crate::isotope::{expected_mplus1_ratio, isotope_mz, MONOISOTOPIC, MPLUS1};
use crate::speclib_flat::filter_sort_fragments;
use crate::traits::MobilityFilter;

fn test_precursor() -> Precursor {
    Precursor {
        precursor_idx: 0,
        mz: 500.0,
        mz_library: 500.5,
        rt: 100.0,
        rt_library: 100.5,
        mobility: f32::NAN,
        naa: 10,
        charge: 2,
        fragment_mz: vec![200.0, 300.0, 400.0, 500.0, 600.0],
        fragment_mz_library: vec![200.5, 300.5, 400.5, 500.5, 600.5],
        fragment_intensity: vec![0.0, 10.0, 5.0, 20.0, 0.0],
        fragment_cardinality: vec![1, 1, 1, 1, 1],
        fragment_charge: vec![1, 1, 1, 1, 1],
        fragment_loss_type: vec![0, 0, 0, 0, 0],
        fragment_number: vec![1, 2, 3, 4, 5],
        fragment_position: vec![1, 2, 3, 4, 5],
        isotopes: None,
        fragment_type: vec![1, 1, 1, 1, 1],
        fragment_isotope: vec![MONOISOTOPIC; 5],
    }
}

#[test]
fn test_no_filtering() {
    let precursor = test_precursor();
    let (mz, _mz_library, intensity, _, _, _, _, _, _) = filter_sort_fragments(
        &precursor.fragment_mz,
        &precursor.fragment_mz_library,
        &precursor.fragment_intensity,
        &precursor.fragment_cardinality,
        &precursor.fragment_charge,
        &precursor.fragment_loss_type,
        &precursor.fragment_number,
        &precursor.fragment_position,
        &precursor.fragment_type,
        false,
        false, // Don't filter Y1 ions in basic tests
        false,
        usize::MAX,
    );

    assert_eq!(mz, vec![200.0, 300.0, 400.0, 500.0, 600.0]);
    assert_eq!(intensity, vec![0.0, 10.0, 5.0, 20.0, 0.0]);
}

#[test]
fn test_non_zero_filtering() {
    let precursor = test_precursor();
    let (mz, _mz_library, intensity, _, _, _, _, _, _) = filter_sort_fragments(
        &precursor.fragment_mz,
        &precursor.fragment_mz_library,
        &precursor.fragment_intensity,
        &precursor.fragment_cardinality,
        &precursor.fragment_charge,
        &precursor.fragment_loss_type,
        &precursor.fragment_number,
        &precursor.fragment_position,
        &precursor.fragment_type,
        true,
        false, // Don't filter Y1 ions in basic tests
        false,
        usize::MAX,
    );

    assert_eq!(mz, vec![300.0, 400.0, 500.0]);
    assert_eq!(intensity, vec![10.0, 5.0, 20.0]);
    assert!(intensity.iter().all(|&i| i > 0.0));
}

#[test]
fn test_top_k_selection() {
    let precursor = test_precursor();
    let (mz, _mz_library, intensity, _, _, _, _, _, _) = filter_sort_fragments(
        &precursor.fragment_mz,
        &precursor.fragment_mz_library,
        &precursor.fragment_intensity,
        &precursor.fragment_cardinality,
        &precursor.fragment_charge,
        &precursor.fragment_loss_type,
        &precursor.fragment_number,
        &precursor.fragment_position,
        &precursor.fragment_type,
        false,
        false, // Don't filter Y1 ions in basic tests
        false,
        2,
    );

    // Top 2: intensity 20.0 (mz 500.0) and 10.0 (mz 300.0), sorted by fragment_mz ascending
    assert_eq!(mz, vec![300.0, 500.0]);
    assert_eq!(intensity, vec![10.0, 20.0]);
    assert!(mz.windows(2).all(|w| w[0] <= w[1])); // Sorted by fragment_mz ascending
}

#[test]
fn test_combined_filtering() {
    let precursor = test_precursor();
    let (mz, _mz_library, intensity, _, _, _, _, _, _) = filter_sort_fragments(
        &precursor.fragment_mz,
        &precursor.fragment_mz_library,
        &precursor.fragment_intensity,
        &precursor.fragment_cardinality,
        &precursor.fragment_charge,
        &precursor.fragment_loss_type,
        &precursor.fragment_number,
        &precursor.fragment_position,
        &precursor.fragment_type,
        true,
        false,
        false,
        2,
    );

    // Non-zero: [300.0->10.0, 400.0->5.0, 500.0->20.0], top 2: [300.0->10.0, 500.0->20.0]
    assert_eq!(mz, vec![300.0, 500.0]);
    assert_eq!(intensity, vec![10.0, 20.0]);
    assert!(intensity.iter().all(|&i| i > 0.0));
    assert!(mz.windows(2).all(|w| w[0] <= w[1])); // Sorted by fragment_mz ascending
}

#[test]
fn test_ordering_preservation() {
    let precursor = Precursor {
        precursor_idx: 0,
        mz: 500.0,
        mz_library: 500.5,
        rt: 100.0,
        rt_library: 100.5,
        mobility: f32::NAN,
        naa: 12,
        charge: 2,
        fragment_mz: vec![600.0, 200.0, 800.0, 100.0, 400.0],
        fragment_mz_library: vec![600.5, 200.5, 800.5, 100.5, 400.5],
        fragment_intensity: vec![15.0, 25.0, 5.0, 30.0, 20.0],
        fragment_cardinality: vec![1, 1, 1, 1, 1],
        fragment_charge: vec![1, 1, 1, 1, 1],
        fragment_loss_type: vec![0, 0, 0, 0, 0],
        fragment_number: vec![1, 2, 3, 4, 5],
        fragment_position: vec![1, 2, 3, 4, 5],
        isotopes: None,
        fragment_type: vec![1, 1, 1, 1, 1],
        fragment_isotope: vec![MONOISOTOPIC; 5],
    };

    let (mz, _mz_library, intensity, _, _, _, _, _, _) = filter_sort_fragments(
        &precursor.fragment_mz,
        &precursor.fragment_mz_library,
        &precursor.fragment_intensity,
        &precursor.fragment_cardinality,
        &precursor.fragment_charge,
        &precursor.fragment_loss_type,
        &precursor.fragment_number,
        &precursor.fragment_position,
        &precursor.fragment_type,
        false,
        false,
        false,
        3,
    );

    // Top 3: 100.0->30.0, 200.0->25.0, 400.0->20.0 sorted by fragment_mz ascending
    assert_eq!(mz, vec![100.0, 200.0, 400.0]);
    assert_eq!(intensity, vec![30.0, 25.0, 20.0]);

    // Verify top-k correctness
    let mut sorted_intensity = intensity.clone();
    sorted_intensity.sort_by(|a, b| b.partial_cmp(a).unwrap());
    assert_eq!(sorted_intensity, vec![30.0, 25.0, 20.0]);
}

#[test]
fn test_top_k_larger_than_available() {
    let small_precursor = Precursor {
        precursor_idx: 0,
        mz: 500.0,
        mz_library: 500.5,
        rt: 100.0,
        rt_library: 100.5,
        mobility: f32::NAN,
        naa: 8,
        charge: 2,
        fragment_mz: vec![300.0, 400.0],
        fragment_mz_library: vec![300.5, 400.5],
        fragment_intensity: vec![10.0, 5.0],
        fragment_cardinality: vec![1, 1],
        fragment_charge: vec![1, 1],
        fragment_loss_type: vec![0, 0],
        fragment_number: vec![1, 2],
        fragment_position: vec![1, 2],
        isotopes: None,
        fragment_type: vec![1, 1],
        fragment_isotope: vec![MONOISOTOPIC; 2],
    };

    let (mz, _mz_library, intensity, _, _, _, _, _, _) = filter_sort_fragments(
        &small_precursor.fragment_mz,
        &small_precursor.fragment_mz_library,
        &small_precursor.fragment_intensity,
        &small_precursor.fragment_cardinality,
        &small_precursor.fragment_charge,
        &small_precursor.fragment_loss_type,
        &small_precursor.fragment_number,
        &small_precursor.fragment_position,
        &small_precursor.fragment_type,
        false,
        false,
        false,
        5,
    );
    assert_eq!(mz, vec![300.0, 400.0]);
    assert_eq!(intensity, vec![10.0, 5.0]);
}

#[test]
fn test_all_zero_intensities_filtered() {
    let zero_precursor = Precursor {
        precursor_idx: 0,
        mz: 500.0,
        mz_library: 500.5,
        rt: 100.0,
        rt_library: 100.5,
        mobility: f32::NAN,
        naa: 6,
        charge: 2,
        fragment_mz: vec![300.0, 400.0],
        fragment_mz_library: vec![300.5, 400.5],
        fragment_intensity: vec![0.0, 0.0],
        fragment_cardinality: vec![1, 1],
        fragment_charge: vec![1, 1],
        fragment_loss_type: vec![0, 0],
        fragment_number: vec![1, 2],
        fragment_position: vec![1, 2],
        isotopes: None,
        fragment_type: vec![1, 1],
        fragment_isotope: vec![MONOISOTOPIC; 2],
    };

    let (mz, _mz_library, intensity, _, _, _, _, _, _) = filter_sort_fragments(
        &zero_precursor.fragment_mz,
        &zero_precursor.fragment_mz_library,
        &zero_precursor.fragment_intensity,
        &zero_precursor.fragment_cardinality,
        &zero_precursor.fragment_charge,
        &zero_precursor.fragment_loss_type,
        &zero_precursor.fragment_number,
        &zero_precursor.fragment_position,
        &zero_precursor.fragment_type,
        true,
        false,
        false,
        usize::MAX,
    );
    assert_eq!(mz, Vec::<f32>::new());
    assert_eq!(intensity, Vec::<f32>::new());
}

#[test]
fn test_with_mplus1_rows_adds_one_row_per_eligible_fragment() {
    // Given: a precursor with three fragments, of which the first and the third are isotope-eligible
    let precursor = Precursor {
        fragment_mz: vec![300.0, 400.0, 501.0],
        fragment_mz_library: vec![300.0, 400.0, 501.0],
        fragment_intensity: vec![6.0, 5.0, 4.0],
        fragment_cardinality: vec![1; 3],
        fragment_charge: vec![1, 1, 2],
        fragment_loss_type: vec![0; 3],
        fragment_number: vec![2, 3, 4],
        fragment_position: vec![2, 3, 4],
        fragment_type: vec![121; 3],
        fragment_isotope: vec![MONOISOTOPIC; 3],
        ..test_precursor()
    };

    // When: the M+1 rows are added
    let with_mplus1 = precursor.with_mplus1_rows(&[true, false, true]);

    // Then: the eligible fragments get an M+1 row at the M+1 m/z, with their annotation and the expected library
    // intensity, after the monoisotopic rows
    assert_eq!(with_mplus1.fragment_isotope, vec![0, 0, 0, MPLUS1, MPLUS1]);
    assert_eq!(with_mplus1.fragment_number, vec![2, 3, 4, 2, 4]);
    assert_eq!(with_mplus1.fragment_charge, vec![1, 1, 2, 1, 2]);
    assert_eq!(with_mplus1.fragment_mz[3], isotope_mz(300.0, 1, MPLUS1));
    assert_eq!(with_mplus1.fragment_mz[4], isotope_mz(501.0, 2, MPLUS1));
    assert_eq!(
        with_mplus1.fragment_mz_library[4],
        isotope_mz(501.0, 2, MPLUS1)
    );
    assert_eq!(
        with_mplus1.fragment_intensity[3],
        6.0 * expected_mplus1_ratio(300.0, 1)
    );
    assert_eq!(with_mplus1.fragment_intensity[..3], [6.0, 5.0, 4.0]);
}

#[test]
fn test_mobility_filter_carries_mobility_and_tolerance() {
    let mut precursor = test_precursor();
    precursor.mobility = 0.9;
    assert_eq!(
        precursor.mobility_filter(0.05),
        MobilityFilter::Window {
            mobility: 0.9,
            tolerance: 0.05
        }
    );
}

#[test]
fn test_mobility_filter_without_library_mobility_is_any() {
    let mut precursor = test_precursor();
    precursor.mobility = f32::NAN;
    assert_eq!(precursor.mobility_filter(0.05), MobilityFilter::Any);
}
