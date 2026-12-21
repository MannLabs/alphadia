use super::*;
use crate::isotope::MONOISOTOPIC;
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
        isotope_abundance: None,
        fragment_type: vec![1, 1, 1, 1, 1],
        fragment_isotope: vec![MONOISOTOPIC; 5],
    }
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
