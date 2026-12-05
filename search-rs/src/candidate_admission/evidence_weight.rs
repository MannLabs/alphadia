//! The evidence weight of a candidate: how typical its selection score and selection evidence are of a precursor
//! that can be identified, and not of a decoy.

use rayon::prelude::*;

use super::logistic_regression::LogisticRegression;
use crate::candidate::{Candidate, SelectionEvidence};

/// The elution groups are split into this many folds. A candidate is weighed by a regression that was fitted
/// without its fold.
pub const NUM_FOLDS: usize = 2;
/// Each regression is fitted on at least this many examples of each class.
const MIN_EXAMPLES_PER_CLASS: usize = 50;
/// The regressions are fitted on at most this many decoy candidates, taken at a fixed stride.
const MAX_DECOY_EXAMPLES: usize = 2_000_000;
/// The selection score and the selection evidence
const NUM_FEATURES: usize = 1 + SelectionEvidence::NUM_VALUES;

/// What the regressions learn from a candidate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Example {
    /// the best candidate of an identified precursor: an example of a candidate that can be identified
    Identified,
    /// a candidate of a decoy: an example of a candidate that cannot
    Decoy,
    /// any other candidate: no example
    Unlabelled,
}

/// The evidence weight of each candidate, or None if a regression has too few examples.
///
/// `examples[i]` and `folds[i]` belong to `candidates[i]`, and `folds[i]` is below `NUM_FOLDS`. A logistic
/// regression separates the identified examples from the decoy examples, both classes with the same weight. The
/// evidence weight of a candidate is its log odds in the regression that was fitted without the examples of its
/// fold. Only the order of the weights has a meaning: their scale depends on the fit.
pub fn evidence_weights(
    candidates: &[Candidate],
    examples: &[Example],
    folds: &[usize],
) -> Option<Vec<f64>> {
    let decoys: Vec<usize> = (0..candidates.len())
        .filter(|&i| examples[i] == Example::Decoy)
        .collect();
    let decoy_stride = decoys.len().div_ceil(MAX_DECOY_EXAMPLES).max(1);
    let fitted: Vec<usize> = (0..candidates.len())
        .filter(|&i| examples[i] == Example::Identified)
        .chain(decoys.into_iter().step_by(decoy_stride))
        .collect();

    let mut weights = vec![0.0; candidates.len()];
    for held_out_fold in 0..NUM_FOLDS {
        let fitted_without_fold: Vec<usize> = fitted
            .iter()
            .copied()
            .filter(|&i| folds[i] != held_out_fold)
            .collect();
        let is_identified: Vec<bool> = fitted_without_fold
            .iter()
            .map(|&i| examples[i] == Example::Identified)
            .collect();
        let num_identified = is_identified.iter().filter(|&&is| is).count();
        let num_decoys = is_identified.len() - num_identified;
        if num_identified.min(num_decoys) < MIN_EXAMPLES_PER_CLASS {
            return None;
        }
        let regression = LogisticRegression::fit(
            fitted_without_fold
                .iter()
                .map(|&i| features(&candidates[i]))
                .collect(),
            &is_identified,
        );
        weights
            .par_iter_mut()
            .enumerate()
            .filter(|(i, _)| folds[*i] == held_out_fold)
            .for_each(|(i, weight)| *weight = regression.log_odds(&features(&candidates[i])));
    }
    Some(weights)
}

/// The selection score of the candidate, then its selection evidence.
fn features(candidate: &Candidate) -> [f64; NUM_FEATURES] {
    let mut features = [candidate.score as f64; NUM_FEATURES];
    for (feature, value) in features[1..]
        .iter_mut()
        .zip(candidate.selection_evidence.values())
    {
        *feature = value as f64;
    }
    features
}
