//! The selection score of a run with high-confidence precursors, fitted in the run.
//!
//! The dot-product score of the fragment traces grows with the intensity of the fragments. A score cutoff on it
//! thus also removes weak precursors, whatever their traces show. The score model adds what selection can measure
//! on a peak without a scaling with intensity: the distance of the apex to the retention time of the precursor and
//! how often the fragments have signal in the apex cycle beyond chance (`apex_coincidence`).
//!
//! The model is a logistic regression on these measures and the dot-product score. It tells the best peaks of the
//! high-confidence precursors from the peaks of decoys, both classes with the same weight. Its log odds are the
//! selection score. A peak is scored by a regression that was fitted without its elution group.

use crate::numeric::logistic_regression::LogisticRegression;
use crate::peak_group_scoring::apex_coincidence::{
    ApexCoincidenceFeatures, ApexHitMeasures, ApexHits,
};
use crate::peak_group_scoring::feature_block::FeatureBlock;

/// The elution groups are split into this many folds. A peak is scored by a regression that was fitted without its
/// fold.
const NUM_FOLDS: usize = 2;
/// Each regression is fitted on at least this many examples of each class.
const MIN_EXAMPLES_PER_CLASS: usize = 50;

/// The measures of a peak that the score model scores: the dot-product score, the distance of the apex to the
/// retention time of the precursor, the apex-coincidence features and the apex hit measures.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PeakMeasures([f32; PeakMeasures::NUM_VALUES]);

impl PeakMeasures {
    pub const NUM_VALUES: usize =
        2 + ApexCoincidenceFeatures::NAMES.len() + ApexHitMeasures::NUM_VALUES;

    /// The measures of a peak. `abs_delta_rt` is in seconds. Without apex hits, as for a peak without fragments,
    /// the apex measures are 0.
    pub fn new(dot_product_score: f32, abs_delta_rt: f32, apex_hits: Option<&ApexHits>) -> Self {
        let features = apex_hits.map(ApexHits::features).unwrap_or_default();
        let measures = apex_hits.map(ApexHits::measures).unwrap_or_default();
        let mut values = [dot_product_score; Self::NUM_VALUES];
        values[1] = abs_delta_rt;
        let num_features = ApexCoincidenceFeatures::NAMES.len();
        values[2..2 + num_features].copy_from_slice(&features.values());
        values[2 + num_features..].copy_from_slice(&measures.values());
        Self(values)
    }

    /// The measures in the order of the struct documentation.
    pub fn values(&self) -> &[f32; Self::NUM_VALUES] {
        &self.0
    }

    pub fn dot_product_score(&self) -> f32 {
        self.values()[0]
    }

    fn as_f64(&self) -> [f64; Self::NUM_VALUES] {
        self.values().map(f64::from)
    }
}

/// What the score model learns from a peak.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Example {
    /// the peak with the best dot-product score of a high-confidence precursor: a peak that can be identified
    HighConfidence,
    /// a peak of a decoy: a peak that cannot
    Decoy,
    /// any other peak: no example
    Unlabelled,
}

/// The fold of the peaks of an elution group. A target and its decoy share the elution group, and thus the fold.
pub fn fold_of(elution_group_idx: usize) -> usize {
    elution_group_idx % NUM_FOLDS
}

/// The fitted score model.
///
/// Only the order of the scores has a meaning: their scale depends on the fit.
pub struct ScoreModel {
    /// `regressions[fold]` was fitted without the examples of `fold`
    regressions: Vec<LogisticRegression<{ PeakMeasures::NUM_VALUES }>>,
}

impl ScoreModel {
    /// Fits the regressions, or returns None if one of them has too few examples of a class.
    ///
    /// `examples[i]` and `folds[i]` belong to `peaks[i]`.
    pub fn fit(peaks: &[PeakMeasures], examples: &[Example], folds: &[usize]) -> Option<Self> {
        let regressions = (0..NUM_FOLDS)
            .map(|held_out_fold| {
                let fitted: Vec<usize> = (0..peaks.len())
                    .filter(|&i| examples[i] != Example::Unlabelled && folds[i] != held_out_fold)
                    .collect();
                let is_high_confidence: Vec<bool> = fitted
                    .iter()
                    .map(|&i| examples[i] == Example::HighConfidence)
                    .collect();
                let num_high_confidence = is_high_confidence.iter().filter(|&&is| is).count();
                let num_decoys = is_high_confidence.len() - num_high_confidence;
                (num_high_confidence.min(num_decoys) >= MIN_EXAMPLES_PER_CLASS).then(|| {
                    LogisticRegression::fit(
                        fitted.iter().map(|&i| peaks[i].as_f64()).collect(),
                        &is_high_confidence,
                    )
                })
            })
            .collect::<Option<Vec<_>>>()?;
        Some(Self { regressions })
    }

    /// The selection score of a peak of `fold`.
    pub fn score(&self, peak: &PeakMeasures, fold: usize) -> f32 {
        self.regressions[fold].log_odds(&peak.as_f64()) as f32
    }
}

/// The cutoff on `scores` that keeps as many of them as `dot_product_scores` keeps above `dot_product_cutoff`.
///
/// `scores[i]` and `dot_product_scores[i]` belong to the same peak. Without a peak above `dot_product_cutoff`, no
/// score is above the returned cutoff.
pub fn equivalent_cutoff(
    scores: &[f32],
    dot_product_scores: &[f32],
    dot_product_cutoff: f32,
) -> f32 {
    let num_kept = dot_product_scores
        .iter()
        .filter(|&&score| score > dot_product_cutoff)
        .count();
    if num_kept == 0 {
        return f32::INFINITY;
    }
    let mut descending: Vec<f32> = scores.iter().copied().filter(|s| !s.is_nan()).collect();
    descending.sort_unstable_by(|a, b| b.total_cmp(a));
    // A peak is kept with a score above the cutoff, so the cutoff is the next lower score.
    descending
        .get(num_kept)
        .map_or(f32::NEG_INFINITY, |&next| next)
}

#[cfg(test)]
mod tests;
