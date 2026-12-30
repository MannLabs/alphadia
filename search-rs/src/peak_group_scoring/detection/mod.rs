//! Fragment detection block for MS2 data with few points per peak (final feature set only).
//!
//! At low input on Astral, the peak of a peptide is about one MS2 scan wide. A correlation over the candidate window
//! then compares one spike with noise. The features of this block do not need several points across the peak.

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

/// The detection block of one candidate. None if the observation has no shadow XIC.
pub fn calculate_detection_features<F>(
    observation: &PeakGroupObservation<F>,
    precursor: &Precursor,
) -> Option<DetectionFeatures> {
    let shadow_xic = observation.shadow_xic.as_ref()?;
    Some(DetectionFeatures {
        shadow_lib_share: shadow_lib_share(
            &observation.dense_xic,
            shadow_xic,
            &observation.median_profile_filtered,
            observation.apex_col,
            &observation.coeluting,
            &precursor.fragment_intensity,
            &precursor.fragment_mz,
        ),
    })
}

#[cfg(test)]
mod tests;
