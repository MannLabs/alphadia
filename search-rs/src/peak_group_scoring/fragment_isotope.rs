//! Whether the isotope peaks next to a candidate's fragments confirm that the fragment peaks are real ions.
//!
//! A real fragment ion has its M+1 isotope peak at +1.00336 Da / z. This peak co-elutes with the fragment, at the
//! intensity ratio that the fragment mass predicts. A chance peak at the fragment m/z has no such partner.
//!
//! A real monoisotopic fragment has no peak at M-1. A co-eluting peak at M-1 shows that the matched peak can be the
//! M+1 isotope of a different ion.
//!
//! The features use only the co-eluting fragments of the candidate. The isotope XICs have the tolerance and the
//! cycles of the fragment XICs.
//! Only the fragments that `crate::isotope::isotope_eligible_fragments` marks count, so that decoys get no isotope
//! evidence that false targets cannot get.

use std::borrow::Cow;

use numpy::ndarray::{ArrayView2, Axis};

use crate::isotope::expected_mplus1_ratio;
use crate::peak_group_scoring::feature_block::feature_block;
use crate::peak_group_scoring::observation::IsotopeXics;
use crate::peak_group_scoring::utils::{calculate_correlation_safe, COELUTION_MIN_CORRELATION};
use crate::precursor::Precursor;

/// Maximum log ratio error of one fragment, so that a missing M+1 peak counts as a bounded error
pub const MAX_LOG_RATIO_ERROR: f32 = 3.0;

feature_block! {
    /// The fragment-isotope features of one candidate.
    pub struct FragmentIsotopeFeatures {
        /// observed-intensity weighted mean correlation of the co-eluting fragments' XICs with their M+1 XICs
        pub mplus1_correlation: f32,
        /// library-intensity share of the co-eluting fragments whose M+1 co-elutes
        pub mplus1_lib_share: f32,
        /// number of co-eluting fragments whose M+1 co-elutes
        pub mplus1_count: f32,
        /// observed-intensity weighted mean |ln(observed M+1 / M ratio / expected ratio)| over the co-eluting
        /// fragments, at most MAX_LOG_RATIO_ERROR per fragment
        pub mplus1_ratio_error: f32,
        /// observed-intensity weighted mean correlation of the co-eluting fragments' XICs with their M-1 XICs
        pub mminus1_correlation: f32,
        /// library-intensity share of the co-eluting fragments whose M-1 co-elutes
        pub mminus1_lib_share: f32,
        /// number of co-eluting fragments whose M-1 co-elutes
        pub mminus1_count: f32,
        /// M-1 intensity as a share of the M-1 and M intensity, summed over the co-eluting fragments
        pub mminus1_intensity_share: f32,
    }
}

impl FragmentIsotopeFeatures {
    /// The features of a candidate without isotope evidence. The ratio error is at its maximum, because a missing
    /// M+1 peak is the worst ratio.
    pub fn no_evidence() -> Self {
        Self {
            mplus1_ratio_error: MAX_LOG_RATIO_ERROR,
            ..Default::default()
        }
    }
}

/// Whether a fragment counts in the isotope features: it is isotope-eligible, it co-elutes with the median profile
/// and its monoisotopic XIC has signal. Only these fragments get an M-1 XIC.
pub fn counts_for_isotope_features(
    eligible: bool,
    correlation: f32,
    monoisotopic_intensity: f32,
) -> bool {
    eligible && correlation > COELUTION_MIN_CORRELATION && monoisotopic_intensity > 0.0
}

/// Row `i` of `xic`, borrowed if the row is contiguous.
fn row_slice<'a>(xic: ArrayView2<'a, f32>, i: usize) -> Cow<'a, [f32]> {
    let row = xic.index_axis_move(Axis(0), i);
    match row.to_slice() {
        Some(slice) => Cow::Borrowed(slice),
        None => Cow::Owned(row.to_vec()),
    }
}

/// The fragment-isotope features of one candidate, from its isotope XICs, its precursor and the correlation of each
/// fragment with the median profile. Fragments that are not eligible do not count, also not in the library-intensity
/// total.
pub fn calculate_fragment_isotope_features(
    isotopes: &IsotopeXics,
    precursor: &Precursor,
    correlations: &[f32],
) -> FragmentIsotopeFeatures {
    let mut features = FragmentIsotopeFeatures::no_evidence();
    let n = precursor.fragment_mz.len();
    if n == 0 {
        return features;
    }
    let dense_xic = isotopes.monoisotopic.view();
    let mplus1_xic = isotopes.mplus1.view();
    let mminus1_xic = isotopes.mminus1.view();
    let eligible = &isotopes.eligible;
    let observation_intensities = &isotopes.monoisotopic_intensities;
    let library_intensities = &precursor.fragment_intensity;
    let (fragment_mz, fragment_charge) = (&precursor.fragment_mz, &precursor.fragment_charge);

    let mplus1_intensities = mplus1_xic.sum_axis(Axis(1));
    let mminus1_intensities = mminus1_xic.sum_axis(Axis(1));
    let library_total: f32 = (0..n)
        .filter(|&i| eligible[i])
        .map(|i| library_intensities[i])
        .sum();

    let mut observed_total = 0.0f32;
    let mut mplus1_correlation_sum = 0.0f32;
    let mut mplus1_ratio_error_sum = 0.0f32;
    let mut mplus1_library = 0.0f32;
    let mut mminus1_correlation_sum = 0.0f32;
    let mut mminus1_library = 0.0f32;
    let mut mminus1_observed_total = 0.0f32;

    for i in 0..n {
        let observed = observation_intensities[i];
        if !counts_for_isotope_features(eligible[i], correlations[i], observed) {
            continue;
        }
        let trace = row_slice(dense_xic, i);
        let mplus1_correlation = calculate_correlation_safe(&trace, &row_slice(mplus1_xic, i));
        let mminus1_correlation = calculate_correlation_safe(&trace, &row_slice(mminus1_xic, i));

        let mplus1_observed = mplus1_intensities[i];
        let mplus1_ratio_error = if mplus1_observed > 0.0 {
            ((mplus1_observed / observed)
                / expected_mplus1_ratio(fragment_mz[i], fragment_charge[i]))
            .ln()
            .abs()
            .min(MAX_LOG_RATIO_ERROR)
        } else {
            MAX_LOG_RATIO_ERROR
        };

        observed_total += observed;
        mplus1_correlation_sum += observed * mplus1_correlation;
        mplus1_ratio_error_sum += observed * mplus1_ratio_error;
        mminus1_correlation_sum += observed * mminus1_correlation;
        mminus1_observed_total += mminus1_intensities[i];
        if mplus1_correlation > COELUTION_MIN_CORRELATION {
            features.mplus1_count += 1.0;
            mplus1_library += library_intensities[i];
        }
        if mminus1_correlation > COELUTION_MIN_CORRELATION {
            features.mminus1_count += 1.0;
            mminus1_library += library_intensities[i];
        }
    }

    if observed_total > 0.0 {
        features.mplus1_correlation = mplus1_correlation_sum / observed_total;
        features.mplus1_ratio_error = mplus1_ratio_error_sum / observed_total;
        features.mminus1_correlation = mminus1_correlation_sum / observed_total;
        features.mminus1_intensity_share =
            mminus1_observed_total / (mminus1_observed_total + observed_total);
    }
    if library_total > 0.0 {
        features.mplus1_lib_share = mplus1_library / library_total;
        features.mminus1_lib_share = mminus1_library / library_total;
    }
    features
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constants::{FragmentType, Loss};
    use crate::isotope::MONOISOTOPIC;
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
            naa: 20,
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
            correlations,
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
    fn test_no_evidence_has_the_worst_ratio_error_and_no_isotope_peaks() {
        // Given / When: the features of a candidate without isotope evidence
        let features = FragmentIsotopeFeatures::no_evidence();

        // Then: the ratio error is at its maximum and nothing else counts
        assert_eq!(features.mplus1_ratio_error, MAX_LOG_RATIO_ERROR);
        assert_eq!(features.mplus1_count, 0.0);
        assert_eq!(features.mplus1_correlation, 0.0);
        assert_eq!(features.mminus1_count, 0.0);
    }

    #[test]
    fn test_only_eligible_coeluting_fragments_with_signal_count_for_the_isotope_features() {
        // Given: an eligible, co-eluting fragment with signal, and fragments that miss one condition each
        let counts = counts_for_isotope_features(true, 0.9, 10.0);
        let ineligible = counts_for_isotope_features(false, 0.9, 10.0);
        let not_coeluting = counts_for_isotope_features(true, 0.1, 10.0);
        let without_signal = counts_for_isotope_features(true, 0.9, 0.0);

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
            &[0.9, 0.9],
        );

        // Then: only the first fragment counts, also in the library-intensity total
        assert_eq!(features.mplus1_count, 1.0);
        assert_eq!(features.mminus1_count, 1.0);
        assert!((features.mplus1_lib_share - 1.0).abs() < 1e-6);
        assert!((features.mminus1_intensity_share - 0.5).abs() < 1e-6);
    }
}
