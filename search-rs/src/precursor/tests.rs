use super::*;
use crate::isotope::{expected_mplus1_ratio, isotope_mz, MONOISOTOPIC, MPLUS1};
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
