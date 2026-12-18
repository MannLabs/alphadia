//! Fragment detection block for sparsely sampled, ion-counting MS2 data (final feature set only).
//!
//! At low input on Astral a peptide's peak is about one MS2 scan wide and a fragment is either seen (a few ions) or
//! not. Correlations over the candidate window then compare one spike with noise and collapse for faint peptides as
//! for decoys. The block holds three features that do not need several points across the peak:
//! - `shadow_lib_share` (`shadow`): the share of coherent fragments that are the M+1 isotope of another ion,
//! - `det_faint_hits`, `det_faint_miss` (`faint`): the hit and miss terms of an abundance-aware likelihood ratio of
//!   the fragments seen and missed at the apex scan, against each channel's background hit rate.
//!
//! The background hit rate of a channel is measured on the flank scans of the same channel (`flank`), so a hit in a
//! quiet channel counts more than a hit in a channel that common fragments of co-isolated peptides light up all the
//! time. Hits are intensity > 0. A channel's background rate is (flank hits + PRIOR_WEIGHT * b0) / (flank scans +
//! PRIOR_WEIGHT) with b0 the run's mean flank hit rate, estimated over all candidates alike (no labels).
//!
//! The block reads the context XIC of the candidate (`PeakGroupObservation::context_xic`). The shadow XIC is
//! extracted once per candidate, with its fragment XICs, into `PeakGroupObservation::detection`
//! (`DetectionObservation`), only when the feature set has the detection block.
//! `shadow_lib_share` is computed per candidate. The faint terms need a run-wide model (`DetectionModel`): each
//! candidate keeps a small `DetectionEvidence`, and the cross-candidate step of the block
//! (`set_cross_candidate_fields`) fits the model on the evidence of all candidates and then fills the faint terms. All
//! values are finite.

use numpy::ndarray::Array2;
use rayon::prelude::*;

use crate::peak_group_scoring::cross_candidate::CrossCandidateInput;
use crate::peak_group_scoring::feature_block::feature_block;
use crate::peak_group_scoring::features::CandidateFeature;
use crate::peak_group_scoring::flank::{flank_hit_counts, flank_hit_intensities};

pub mod faint;
pub mod shadow;

use faint::{
    apex_fragments, faint_features, fit_curve, ApexFragment, BackgroundDensity, FaintFeatures,
    FaintModel, FIT_CANDIDATES,
};
use shadow::shadow_lib_share;

/// Candidates sampled to estimate the run-wide flank hit rate and the background-hit intensity density.
pub const DETECTION_PRIOR_SAMPLE: usize = 20_000;
/// Pseudo-scans of the run-wide rate b0 added to each channel's flank count.
const PRIOR_WEIGHT: f32 = 2.0;
/// Bounds that keep the log-likelihoods finite.
const MIN_PROBABILITY: f32 = 1e-6;

feature_block! {
    /// The fragment detection features of one candidate.
    pub struct DetectionFeatures {
        /// library-weighted share of the coherent fragments that are the M+1 isotope of another ion (`shadow`)
        pub shadow_lib_share: f32,
        /// hit terms of the faint-detection likelihood ratio at its best abundance (`faint`)
        pub det_faint_hits: f32,
        /// miss terms of the faint-detection likelihood ratio at its best abundance, <= 0 (`faint`)
        pub det_faint_miss: f32,
    }
}

/// One fragment of a candidate as the faint-detection model needs it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DetectionFragment {
    pub library_intensity: f32,
    /// intensity at the apex scan, 0 if not hit
    pub apex_intensity: f32,
    /// flank scans with a hit
    pub flank_hits: u16,
}

/// What one candidate hands to the detection step of `set_cross_candidate_features`: its fragments at the apex and
/// in the flanks, about 12 bytes per fragment. The default (no fragments) is the evidence of a candidate without the
/// detection block.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DetectionEvidence {
    pub fragments: Vec<DetectionFragment>,
    /// number of flank scans of every fragment
    pub flank_scans: u16,
    /// selection score of the candidate: the curve is fitted on the FIT_CANDIDATES highest
    pub selection_score: f32,
    /// whether the candidate is sampled for the run-wide background (`is_background_sample`)
    pub background_sample: bool,
    /// intensities of all flank hits of a background sample, else empty
    pub flank_hit_intensities: Vec<f32>,
}

/// Whether the candidate at `position` among `num_candidates` is one of the about DETECTION_PRIOR_SAMPLE candidates
/// that estimate the run-wide flank hit rate and background density.
pub fn is_background_sample(position: usize, num_candidates: usize) -> bool {
    position.is_multiple_of((num_candidates / DETECTION_PRIOR_SAMPLE).max(1))
}

/// The detection block of one candidate: the shadow share, with the faint terms at 0 until the detection step fills
/// them, and the evidence for that step.
///
/// * `context_xic` - fragment XICs over the context window (`flank`), apex at column `apex_col`, flank cycles at
///   least `flank_min_distance` from the apex
/// * `shadow_xic` - XICs one isotope spacing below each fragment over the candidate's cycles
/// * `dense_xic`, `median_profile`, `correlations` - the candidate's fragment XICs, profile and correlations
/// * `profile_apex` - the column of the apex of `median_profile`
/// * `fragment_intensity`, `fragment_mz` - the library intensities and the search m/z of the fragments
/// * `selection_score` - the candidate's selection score, which picks the candidates the detection curve is fitted on
/// * `background_sample` - keep the flank hit intensities for the run-wide background
#[allow(clippy::too_many_arguments)]
pub fn calculate_detection_features(
    context_xic: &Array2<f32>,
    apex_col: usize,
    flank_min_distance: usize,
    shadow_xic: &Array2<f32>,
    dense_xic: &Array2<f32>,
    median_profile: &[f32],
    profile_apex: usize,
    correlations: &[f32],
    fragment_intensity: &[f32],
    fragment_mz: &[f32],
    selection_score: f32,
    background_sample: bool,
) -> (DetectionFeatures, DetectionEvidence) {
    let shadow_lib_share = shadow_lib_share(
        dense_xic,
        shadow_xic,
        median_profile,
        profile_apex,
        correlations,
        fragment_intensity,
        fragment_mz,
    );

    let xic = context_xic;
    let (flank_hits, flank_scans) = flank_hit_counts(xic, apex_col, flank_min_distance);
    let fragments = fragment_intensity
        .iter()
        .zip(&flank_hits)
        .enumerate()
        .map(|(f, (&library_intensity, &hits))| DetectionFragment {
            library_intensity,
            apex_intensity: xic.get((f, apex_col)).copied().unwrap_or(0.0),
            flank_hits: saturating_u16(hits),
        })
        .collect();
    let evidence = DetectionEvidence {
        fragments,
        flank_scans: saturating_u16(flank_scans),
        selection_score,
        background_sample,
        flank_hit_intensities: if background_sample {
            flank_hit_intensities(xic, apex_col, flank_min_distance)
        } else {
            Vec::new()
        },
    };
    (
        DetectionFeatures {
            shadow_lib_share,
            det_faint_hits: 0.0,
            det_faint_miss: 0.0,
        },
        evidence,
    )
}

/// The run-wide model of the detection block, fitted on the evidence of all candidates (targets and decoys alike):
/// the mean flank hit rate of a fragment channel and the log2-intensity density of flank hits over the background
/// sample, and the detection curve fitted on the FIT_CANDIDATES candidates with the highest selection scores.
pub struct DetectionModel {
    flank_hit_rate: f32,
    faint: FaintModel,
}

impl DetectionModel {
    pub fn fit(evidence: &[&DetectionEvidence]) -> Self {
        let sample: Vec<&DetectionEvidence> = evidence
            .iter()
            .copied()
            .filter(|e| e.background_sample)
            .collect();
        let (hits, scans) = sample.iter().fold((0u64, 0u64), |acc, e| {
            (
                acc.0 + e.fragments.iter().map(|f| f.flank_hits as u64).sum::<u64>(),
                acc.1 + e.flank_scans as u64 * e.fragments.len() as u64,
            )
        });
        let flank_hit_rate = if scans == 0 {
            0.0
        } else {
            hits as f32 / scans as f32
        };
        let log2_hits: Vec<f64> = sample
            .iter()
            .flat_map(|e| e.flank_hit_intensities.iter().map(|&v| (v as f64).log2()))
            .collect();
        let background = BackgroundDensity::from_log2(&log2_hits);

        let mut by_score: Vec<&DetectionEvidence> = evidence.to_vec();
        let n_fit = FIT_CANDIDATES.min(by_score.len());
        if n_fit > 0 && n_fit < by_score.len() {
            by_score.select_nth_unstable_by(n_fit - 1, |a, b| {
                b.selection_score.total_cmp(&a.selection_score)
            });
        }
        let fit_set: Vec<Vec<ApexFragment>> = by_score[..n_fit]
            .par_iter()
            .filter_map(|e| apex_fragments_of(e, flank_hit_rate))
            .collect();
        Self {
            flank_hit_rate,
            faint: FaintModel {
                curve: fit_curve(&fit_set, &background),
                background,
            },
        }
    }

    /// The faint-detection terms of one candidate.
    pub fn faint_features(&self, evidence: &DetectionEvidence) -> FaintFeatures {
        apex_fragments_of(evidence, self.flank_hit_rate)
            .map_or_else(FaintFeatures::default, |fragments| {
                faint_features(&fragments, &self.faint)
            })
    }
}

/// The apex fragments of a candidate's evidence, each channel's background rate shrunk towards the run rate `b0`.
fn apex_fragments_of(evidence: &DetectionEvidence, b0: f32) -> Option<Vec<ApexFragment>> {
    let fragments = &evidence.fragments;
    let flank_hits: Vec<u32> = fragments.iter().map(|f| f.flank_hits as u32).collect();
    let apex: Vec<f32> = fragments.iter().map(|f| f.apex_intensity).collect();
    let library: Vec<f32> = fragments.iter().map(|f| f.library_intensity).collect();
    apex_fragments(
        &apex,
        &library,
        &background_rates(&flank_hits, evidence.flank_scans as u32, b0),
    )
}

/// Each fragment channel's background hit rate from its flank hits in `flank_scans` flank scans, shrunk towards the
/// run's rate `b0`.
pub fn background_rates(flank_hits: &[u32], flank_scans: u32, b0: f32) -> Vec<f32> {
    flank_hits
        .iter()
        .map(|&k| clamp((k as f32 + PRIOR_WEIGHT * b0) / (flank_scans as f32 + PRIOR_WEIGHT)))
        .collect()
}

/// A count of flank scans as u16. Only a peak width of thousands of cycles gives more.
fn saturating_u16(count: u32) -> u16 {
    count.min(u16::MAX as u32) as u16
}

fn clamp(p: f32) -> f32 {
    p.clamp(MIN_PROBABILITY, 1.0 - MIN_PROBABILITY)
}

/// The cross-candidate step of the block (`det_faint_hits`, `det_faint_miss`): the detection model is fitted on the
/// evidence of all candidates, then scores each candidate's evidence. `features` and `inputs` are in the same candidate
/// order.
pub fn set_cross_candidate_fields(
    features: &mut [CandidateFeature],
    inputs: &[CrossCandidateInput],
) {
    let evidence: Vec<&DetectionEvidence> = inputs.iter().map(|input| &input.detection).collect();
    let model = DetectionModel::fit(&evidence);
    features
        .par_iter_mut()
        .zip(evidence.par_iter())
        .for_each(|(feature, evidence)| {
            if let Some(detection) = &mut feature.detection {
                let faint = model.faint_features(evidence);
                detection.det_faint_hits = faint.det_faint_hits;
                detection.det_faint_miss = faint.det_faint_miss;
            }
        });
}

#[cfg(test)]
mod tests;
