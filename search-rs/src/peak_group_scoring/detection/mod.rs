//! Fragment detection block for sparsely sampled, ion-counting MS2 data (final feature set only).
//!
//! At low input on Astral a peptide's peak is about one MS2 scan wide. Correlations over the candidate window then
//! compare one spike with noise. The block holds evidence that does not need several points across the peak:
//! `shadow_lib_share` (`shadow`), the share of coherent fragments that are the M+1 isotope of another ion.

use crate::peak_group_scoring::feature_block::feature_block;
use crate::peak_group_scoring::observation::PeakGroupObservation;
use crate::precursor::Precursor;

pub mod shadow;

use shadow::shadow_lib_share;

feature_block! {
    /// The fragment detection features of one candidate.
    pub struct DetectionFeatures {
        /// library-weighted share of the coherent fragments that are the M+1 isotope of another ion (`shadow`)
        pub shadow_lib_share: f32,
    }
}

/// The detection block of one candidate. None without the shadow XIC of the observation.
pub fn calculate_detection_features(
    observation: &PeakGroupObservation,
    precursor: &Precursor,
) -> Option<DetectionFeatures> {
    let shadow_xic = observation.shadow_xic.as_ref()?;
    Some(DetectionFeatures {
        shadow_lib_share: shadow_lib_share(
            &observation.dense_xic,
            shadow_xic,
            &observation.median_profile_filtered,
            observation.apex_col,
            &observation.correlations,
            &precursor.fragment_intensity,
            &precursor.fragment_mz,
        ),
    })
}

#[cfg(test)]
mod tests;
