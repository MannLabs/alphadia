use numpy::ndarray::Array3;

use super::{mobility_features, MobilityFeatures, NAMES};

const BIN_MOBILITY: [f32; 4] = [1.00, 0.99, 0.98, 0.97];

fn feature(features: &MobilityFeatures, name: &str) -> f32 {
    features.0[NAMES.iter().position(|&n| n == name).unwrap()]
}

/// Two fragments in four mobility bins and five cycles, with the given heights per bin at cycle 2.
fn xics(first: [f32; 4], second: [f32; 4]) -> Array3<f32> {
    let mut xics = Array3::zeros((4, 2, 5));
    for bin in 0..4 {
        xics[[bin, 0, 2]] = first[bin];
        xics[[bin, 1, 2]] = second[bin];
    }
    xics
}

#[test]
fn test_a_peak_in_its_window_at_the_library_mobility() {
    // Given: both fragments only in bins 1 and 2, with equal heights
    let xics = xics([0.0, 10.0, 10.0, 0.0], [0.0, 5.0, 5.0, 0.0]);

    // When: the peak has the window of bins 1 and 2, and the library mobility is between them
    let features = mobility_features(&xics, &BIN_MOBILITY, &(1..3), 2, &[2.0, 1.0], 0.985);

    // Then: all signal is in the window at the library mobility, and the peak is two bins wide
    assert!(feature(&features, "mobility_error") < 1e-6);
    assert_eq!(feature(&features, "mobility_share"), 1.0);
    assert_eq!(feature(&features, "mobility_agreement"), 1.0);
    assert_eq!(feature(&features, "mobility_width"), 2.0);
}

#[test]
fn test_signal_outside_the_window_lowers_share_and_agreement() {
    // Given: the first fragment in the window (bins 0 and 1), the second one strongest in bin 3
    let xics = xics([8.0, 8.0, 0.0, 0.0], [0.0, 2.0, 0.0, 16.0]);

    // When: the fragments have equal library intensities
    let features = mobility_features(&xics, &BIN_MOBILITY, &(0..2), 2, &[1.0, 1.0], 0.995);

    // Then: 18 of 34 intensity units are in the window, and one of two fragments is strongest there
    assert!((feature(&features, "mobility_share") - 18.0 / 34.0).abs() < 1e-6);
    assert_eq!(feature(&features, "mobility_agreement"), 0.5);
}

#[test]
fn test_the_mobility_error_is_the_distance_of_the_signal_from_the_library_mobility() {
    // Given: all signal in bin 2, at a mobility of 0.98
    let xics = xics([0.0, 0.0, 10.0, 0.0], [0.0, 0.0, 10.0, 0.0]);

    // When: the library mobility is 1.00
    let features = mobility_features(&xics, &BIN_MOBILITY, &(1..3), 2, &[1.0, 1.0], 1.0);

    // Then: the error is 0.02, although the centre of the window is at 0.985
    assert!((feature(&features, "mobility_error") - 0.02).abs() < 1e-6);
}

#[test]
fn test_no_library_mobility_and_no_signal_give_no_error() {
    let with_signal = xics([0.0, 10.0, 0.0, 0.0], [0.0, 10.0, 0.0, 0.0]);
    let features = mobility_features(
        &with_signal,
        &BIN_MOBILITY,
        &(1..3),
        2,
        &[1.0, 1.0],
        f32::NAN,
    );
    assert_eq!(feature(&features, "mobility_error"), 0.0);
    assert_eq!(feature(&features, "mobility_share"), 1.0);

    let empty = xics([0.0; 4], [0.0; 4]);
    let features = mobility_features(&empty, &BIN_MOBILITY, &(1..3), 2, &[1.0, 1.0], 0.985);
    assert_eq!(features, MobilityFeatures([0.0; NAMES.len()]));
}
