//! What candidate selection measures on a candidate besides its selection score.

use crate::peak_group_scoring::apex_coincidence::{ApexCoincidenceFeatures, ApexHitMeasures};
use crate::peak_group_scoring::feature_block::FeatureBlock;

/// The evidence of candidate selection for one candidate.
///
/// The selection score grows with the intensity of the fragments. No value here does: a weak precursor can have
/// evidence as strong as an intense one.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SelectionEvidence {
    /// distance in seconds of the apex to the retention time of the precursor
    pub abs_delta_rt: f32,
    /// whether the fragments have signal in the apex cycle more often than chance explains
    pub apex_coincidence: ApexCoincidenceFeatures,
    /// the apex hits that the apex-coincidence features do not measure
    pub apex_hits: ApexHitMeasures,
}

impl SelectionEvidence {
    /// Number of values of the evidence
    pub const NUM_VALUES: usize =
        1 + ApexCoincidenceFeatures::NAMES.len() + ApexHitMeasures::NUM_VALUES;

    /// The evidence as one value per measure: `abs_delta_rt`, the apex-coincidence features, then the apex hit
    /// measures, each in their order.
    pub fn values(&self) -> [f32; Self::NUM_VALUES] {
        let mut values = [self.abs_delta_rt; Self::NUM_VALUES];
        let num_features = ApexCoincidenceFeatures::NAMES.len();
        values[1..1 + num_features].copy_from_slice(&self.apex_coincidence.values());
        values[1 + num_features..].copy_from_slice(&self.apex_hits.values());
        values
    }
}
