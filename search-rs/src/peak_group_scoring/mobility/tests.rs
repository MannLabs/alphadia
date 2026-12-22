use super::*;
use numpy::ndarray::Array2;

/// Mobilograms of one fragment on scans with a 1/K0 step of 0.001, falling with the scan as on a timsTOF.
fn mobilograms(intensity: &[f32]) -> Mobilograms {
    Mobilograms {
        mobility: (0..intensity.len())
            .map(|scan| 1.0 - 0.001 * scan as f32)
            .collect(),
        fragments: Array2::from_shape_vec((1, intensity.len()), intensity.to_vec()).unwrap(),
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
