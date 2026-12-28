use super::*;
use crate::constants::{FragmentType, Loss};
use crate::isotope::MONOISOTOPIC;
use crate::peak_group_scoring::utils::coeluting;
use numpy::ndarray::{array, Array2};

const FRAGMENT_MZ: [f32; 2] = [1001.0, 1001.0];
const FRAGMENT_CHARGE: [u8; 2] = [1, 1];
const LIBRARY: [f32; 2] = [1.0, 1.0];
const OBSERVED: [f32; 2] = [12.0, 24.0];

fn fragment_xic() -> Array2<f32> {
    array![[1.0, 10.0, 1.0], [2.0, 20.0, 2.0]]
}

fn precursor() -> Precursor {
    let n = FRAGMENT_MZ.len();
    Precursor {
        precursor_idx: 0,
        mz: 500.0,
        mz_library: 500.0,
        rt: 10.0,
        rt_library: 10.0,
        mobility: f32::NAN,
        naa: 20,
        charge: 2,
        fragment_mz: FRAGMENT_MZ.to_vec(),
        fragment_mz_library: FRAGMENT_MZ.to_vec(),
        fragment_intensity: LIBRARY.to_vec(),
        fragment_cardinality: vec![1; n],
        fragment_charge: FRAGMENT_CHARGE.to_vec(),
        fragment_loss_type: vec![Loss::NONE; n],
        fragment_number: (2..2 + n as u8).collect(),
        fragment_position: (2..2 + n as u8).collect(),
        fragment_type: vec![FragmentType::Y; n],
        fragment_isotope: vec![MONOISOTOPIC; n],
        isotope_abundance: None,
    }
}

fn isotope_xics(mplus1: &Array2<f32>, mminus1: &Array2<f32>, eligible: &[bool]) -> IsotopeXics {
    IsotopeXics {
        eligible: eligible.to_vec(),
        mplus1: mplus1.clone(),
        mminus1: mminus1.clone(),
        monoisotopic: fragment_xic(),
        monoisotopic_intensities: OBSERVED.to_vec(),
    }
}

fn calculate(
    mplus1_xic: &Array2<f32>,
    mminus1_xic: &Array2<f32>,
    correlations: &[f32],
) -> FragmentIsotopeFeatures {
    calculate_fragment_isotope_features(
        &isotope_xics(mplus1_xic, mminus1_xic, &[true, true]),
        &precursor(),
        &coeluting(correlations),
    )
}

#[test]
fn test_mplus1_at_the_expected_ratio_confirms_every_fragment() {
    // Given: co-eluting M+1 traces at the averagine ratio of a 1000 Da fragment (about 0.54) and no M-1 traces
    let mplus1_xic = array![[0.54, 5.4, 0.54], [1.08, 10.8, 1.08]];
    let mminus1_xic = Array2::zeros((2, 3));

    // When: the features are calculated
    let features = calculate(&mplus1_xic, &mminus1_xic, &[0.9, 0.9]);

    // Then: the M+1 features confirm both fragments and the M-1 features are 0
    assert!(features.mplus1_correlation > 0.99);
    assert_eq!(features.mplus1_count, 2.0);
    assert!((features.mplus1_lib_share - 1.0).abs() < 1e-6);
    assert!(features.mplus1_ratio_error < 0.05);
    assert_eq!(features.mminus1_correlation, 0.0);
    assert_eq!(features.mminus1_count, 0.0);
    assert_eq!(features.mminus1_lib_share, 0.0);
    assert_eq!(features.mminus1_intensity_share, 0.0);
}

#[test]
fn test_missing_mplus1_gives_the_maximum_ratio_error() {
    // Given: no isotope traces
    let empty_xic = Array2::zeros((2, 3));

    // When: the features are calculated
    let features = calculate(&empty_xic, &empty_xic, &[0.9, 0.9]);

    // Then: no fragment is confirmed and the ratio error is at its maximum
    assert_eq!(features.mplus1_count, 0.0);
    assert_eq!(features.mplus1_lib_share, 0.0);
    assert_eq!(features.mplus1_ratio_error, MAX_LOG_RATIO_ERROR);
}

#[test]
fn test_coeluting_mminus1_flags_the_fragment() {
    // Given: a co-eluting M-1 trace at the first fragment only
    let mplus1_xic = Array2::zeros((2, 3));
    let mminus1_xic = array![[3.0, 30.0, 3.0], [0.0, 0.0, 0.0]];

    // When: the features are calculated
    let features = calculate(&mplus1_xic, &mminus1_xic, &[0.9, 0.9]);

    // Then: the M-1 features count the first fragment and its share of the intensity
    assert_eq!(features.mminus1_count, 1.0);
    assert!((features.mminus1_lib_share - 0.5).abs() < 1e-6);
    let first_fragment_weight = OBSERVED[0] / (OBSERVED[0] + OBSERVED[1]);
    assert!((features.mminus1_correlation - first_fragment_weight).abs() < 1e-3);
    let mminus1_observed = 36.0;
    let expected_share = mminus1_observed / (mminus1_observed + OBSERVED[0] + OBSERVED[1]);
    assert!((features.mminus1_intensity_share - expected_share).abs() < 1e-6);
}

#[test]
fn test_fragments_that_do_not_coelute_are_left_out() {
    // Given: isotope traces at both fragments, but no fragment co-elutes with the median profile
    let isotope_xic = fragment_xic();

    // When: the features are calculated
    let features = calculate(&isotope_xic, &isotope_xic, &[0.1, 0.1]);

    // Then: the features are those of a candidate without isotope evidence
    assert_eq!(features, FragmentIsotopeFeatures::no_evidence());
}

#[test]
fn test_only_eligible_coeluting_fragments_with_signal_count_for_the_isotope_features() {
    // Given: an eligible, co-eluting fragment with signal, and fragments that miss one condition each
    let counts = counts_for_isotope_features(true, true, 10.0);
    let ineligible = counts_for_isotope_features(false, true, 10.0);
    let not_coeluting = counts_for_isotope_features(true, false, 10.0);
    let without_signal = counts_for_isotope_features(true, true, 0.0);

    // When / Then: only the first fragment counts
    assert!(counts);
    assert!(!ineligible);
    assert!(!not_coeluting);
    assert!(!without_signal);
}

#[test]
fn test_fragment_isotopes_of_an_ineligible_fragment_do_not_count() {
    // Given: co-eluting M+1 and M-1 traces at both fragments, but only the first fragment is eligible
    let isotope_xic = fragment_xic();

    // When: the features are calculated
    let features = calculate_fragment_isotope_features(
        &isotope_xics(&isotope_xic, &isotope_xic, &[true, false]),
        &precursor(),
        &[true, true],
    );

    // Then: only the first fragment counts, also in the library-intensity total
    assert_eq!(features.mplus1_count, 1.0);
    assert_eq!(features.mminus1_count, 1.0);
    assert!((features.mplus1_lib_share - 1.0).abs() < 1e-6);
    assert!((features.mminus1_intensity_share - 0.5).abs() < 1e-6);
}
