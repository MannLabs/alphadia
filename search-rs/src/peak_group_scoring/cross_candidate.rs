//! Cross-candidate features: fields of a feature block that compare a candidate with the other candidates of the
//! run, so they can only be computed once every candidate is scored. Example: `ion_fisher_lib` scores a candidate's
//! fragments against an ion-class noise model fitted on all non-best candidates, and the faint-detection terms of the
//! detection block use a detection model fitted on all candidates, and the mass-error ratios of the mass-accuracy
//! block use a model of the fragment hits of all candidates.
//!
//! Every such block follows one pattern:
//! 1. `score_candidate_generic` computes the block's per-candidate fields, leaves the cross-candidate fields at 0,
//!    and puts what the cross-candidate step needs into one field of `CrossCandidateInput`. The field stays empty (or
//!    at its default) if the feature set has no such block.
//! 2. The block's own file exposes `set_cross_candidate_fields`, which reads that field of all candidates and writes
//!    the cross-candidate fields of the block.
//! 3. `set_cross_candidate_features` calls these steps in block order and frees each input field after its step.
//!    The inputs are only collected if `has_cross_candidate_blocks` is true.
//!
//! The inputs are held for every candidate at once, so they dominate the memory of scoring: keep them as small as
//! possible (indices and a few numbers, never XICs). A run-wide model is fitted in its block's step, after scoring,
//! from these inputs; it never re-extracts XICs of the candidates before or after the scoring loop.

use rayon::prelude::*;

use crate::peak_group_scoring::detection::{self, DetectionEvidence};
use crate::peak_group_scoring::feature_set::FeatureSet;
use crate::peak_group_scoring::features::CandidateFeature;
use crate::peak_group_scoring::features::FeatureBlockId;
use crate::peak_group_scoring::ion_coverage::{self, IonEvidence};
use crate::peak_group_scoring::mass_accuracy::{self, MassEvidence};
use crate::peak_group_scoring::scan_context::{self, Peak};
use crate::peak_group_scoring::window_share::{self, WindowShareEntry};

/// What one candidate hands to the cross-candidate steps, one field per block. Held for all candidates at once, so
/// keep it small. A field is empty (or at its default) if the feature set has no such block.
#[derive(Debug, Default)]
pub struct CrossCandidateInput {
    /// ion-coverage block: the fragment evidence for the noise model of `ion_fisher_lib` (about 12 bytes per
    /// fragment), freed after its step
    pub ion_evidence: Vec<IonEvidence>,
    /// window-share and scan-context blocks: where the candidate's share is compared, which is also its apex scan
    /// (12 bytes); unused (all 0) without both blocks
    pub window_share: WindowShareEntry,
    /// scan-context block: the distinct peaks that the fragments match in the apex scan (8 bytes per peak); empty
    /// without the block
    pub matched_peaks: Vec<Peak>,
    /// detection block: the fragments at the apex and in the flanks for the detection model (about 12 bytes per
    /// fragment); no fragments without the block
    pub detection: DetectionEvidence,
    /// mass-accuracy block: the fragment hits at the apex scan for the mass-error model (3 bytes per hit); no hits
    /// without the block
    pub mass: MassEvidence,
}

/// Whether `feature_set` has a block with cross-candidate fields. Must list the same blocks as
/// `set_cross_candidate_features`.
pub fn has_cross_candidate_blocks(feature_set: FeatureSet) -> bool {
    feature_set.has_block(FeatureBlockId::IonCoverage)
        || feature_set.has_block(FeatureBlockId::WindowShare)
        || feature_set.has_block(FeatureBlockId::Detection)
        || feature_set.has_block(FeatureBlockId::ScanContext)
        || feature_set.has_block(FeatureBlockId::MassAccuracy)
}

/// Computes the cross-candidate fields of every block of `feature_set`, one block after the other. `features` and
/// `inputs` are in the same candidate order.
pub fn set_cross_candidate_features(
    feature_set: FeatureSet,
    top_k_fragments: usize,
    features: &mut [CandidateFeature],
    mut inputs: Vec<CrossCandidateInput>,
) {
    debug_assert_eq!(features.len(), inputs.len());

    if feature_set.has_block(FeatureBlockId::IonCoverage) {
        ion_coverage::set_cross_candidate_fields(features, &inputs, top_k_fragments);
        inputs
            .par_iter_mut()
            .for_each(|input| input.ion_evidence = Vec::new());
    }

    if feature_set.has_block(FeatureBlockId::WindowShare) {
        window_share::set_cross_candidate_fields(features, &inputs);
    }

    if feature_set.has_block(FeatureBlockId::Detection) {
        detection::set_cross_candidate_fields(features, &inputs);
    }

    if feature_set.has_block(FeatureBlockId::ScanContext) {
        scan_context::set_cross_candidate_fields(features, &inputs);
    }

    if feature_set.has_block(FeatureBlockId::MassAccuracy) {
        mass_accuracy::set_cross_candidate_fields(features, &inputs);
    }
}
