use super::*;
use numpy::ndarray::Array2;

/// Mobilograms of one fragment on scans with a 1/K0 step of 0.001, falling with the scan as on a timsTOF.
fn mobilograms(intensity: &[f32]) -> Mobilograms {
    Mobilograms {
        mobility: (0..intensity.len())
            .map(|scan| 1.0 - 0.001 * scan as f32)
            .collect(),
        fragments: Array2::from_shape_vec((1, intensity.len()), intensity.to_vec()).unwrap(),
        ms1: Vec::new(),
    }
}

/// 21 scans from 1.0 down to 0.8 1/K0, 0.01 apart.
fn scan_mobility() -> Vec<f32> {
    (0..21).map(|i| 1.0 - 0.01 * i as f32).collect()
}

/// A Gaussian peak with a sigma of 2 scans on the scans of `scan_mobility()`, at scan `center`, with `height`.
fn peak(center: f32, height: f32) -> Vec<f32> {
    (0..21)
        .map(|i| height * (-0.5 * ((i as f32 - center) / 2.0).powi(2)).exp())
        .collect()
}

/// The mobilograms of fragments with the intensities `rows` and of an MS1 peak with `ms1`.
fn fragment_mobilograms(rows: &[Vec<f32>], ms1: Vec<f32>) -> Mobilograms {
    Mobilograms {
        mobility: scan_mobility(),
        fragments: Array2::from_shape_vec((rows.len(), 21), rows.concat()).unwrap(),
        ms1,
    }
}

#[test]
fn test_observed_fwhm_is_the_width_of_a_gaussian_peak() {
    // Given a Gaussian mobility peak with a FWHM of 20 scans, 0.02 1/K0
    let sigma = 20.0 / 2.3548;
    let intensity: Vec<f32> = (0..101)
        .map(|scan| (-0.5 * ((scan as f32 - 50.0) / sigma).powi(2)).exp())
        .collect();

    // When the FWHM is measured
    let fwhm = observed_fwhm(&mobilograms(&intensity)).unwrap();

    // Then it is the FWHM of the peak, widened a little by the smoothing
    assert!((0.02..0.024).contains(&fwhm), "{fwhm}");
}

#[test]
fn test_observed_fwhm_is_none_without_signal_or_scans() {
    // Given mobilograms without signal, and with a single scan
    // When the FWHM is measured
    // Then there is none
    assert_eq!(observed_fwhm(&mobilograms(&[0.0; 10])), None);
    assert_eq!(observed_fwhm(&mobilograms(&[1.0])), None);
}

#[test]
fn test_apex_cycles_stay_within_the_candidate() {
    // Given: candidates with the apex inside, at the first cycle and at the last cycle
    let (inside, at_first, at_last) = ((0, 5, 10), (3, 3, 10), (0, 9, 10));

    // When: the apex cycles are taken
    let cycles =
        [inside, at_first, at_last].map(|(start, apex, stop)| apex_cycles(start, apex, stop));

    // Then: they are the apex and one cycle on each side, within the candidate
    assert_eq!(cycles, [(4, 7), (3, 5), (8, 10)]);
}

#[test]
fn test_fragments_of_one_peak_are_comobile_and_centred() {
    // Given: three fragments and the MS1 peak at scan 10 (0.9 1/K0), with the expected mobility 0.91
    let data = fragment_mobilograms(
        &[peak(10.0, 100.0), peak(10.0, 50.0), peak(10.0, 20.0)],
        peak(10.0, 300.0),
    );

    // When: the mobility features are calculated
    let features = calculate_mobility_features(&data, 0.91);

    // Then: the fragments are co-mobile, at 0.01 from the expected mobility, and the MS1 peak has their shape
    assert!(features.mobility_corr > 0.99);
    assert_eq!(features.mobility_comobile_share, 1.0);
    assert!((features.mobility_apex_delta - 0.01).abs() < 1e-5);
    assert!(features.mobility_apex_spread < 1e-5);
    assert!(features.mobility_ms1_corr > 0.99);
    assert_eq!(Some(features.mobility_fwhm), observed_fwhm(&data));
}

#[test]
fn test_a_fragment_at_another_mobility_lowers_the_correlation_and_spreads_the_apexes() {
    // Given: three fragments at scan 5, and the same fragments with one moved to scan 15
    let shared = fragment_mobilograms(
        &[peak(5.0, 100.0), peak(5.0, 100.0), peak(5.0, 100.0)],
        vec![],
    );
    let split = fragment_mobilograms(
        &[peak(5.0, 100.0), peak(5.0, 100.0), peak(15.0, 100.0)],
        vec![],
    );

    // When: the mobility features of both are calculated
    let shared = calculate_mobility_features(&shared, 0.95);
    let split = calculate_mobility_features(&split, 0.95);

    // Then: the moved fragment lowers the correlation and spreads the apexes, and without MS1 the MS1 term is 0
    assert!(split.mobility_corr < shared.mobility_corr);
    assert!(split.mobility_comobile_share < shared.mobility_comobile_share);
    assert!(split.mobility_apex_spread > 0.04);
    assert_eq!(split.mobility_ms1_corr, 0.0);
}

#[test]
fn test_mobilograms_without_signal_give_zero_features() {
    // Given: two fragments without signal
    let empty = fragment_mobilograms(&[vec![0.0; 21], vec![0.0; 21]], vec![0.0; 21]);

    // When: the mobility features are calculated
    let features = calculate_mobility_features(&empty, 0.9);

    // Then: all features are 0
    assert_eq!(features, MobilityFeatures::default());
}
