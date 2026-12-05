//! The evidence weight of a candidate: how typical its selection score and selection evidence are of a precursor
//! that can be identified, and not of a decoy.

use super::logistic_regression::LogisticRegression;
use crate::candidate::{Candidate, SelectionEvidence};

/// The elution groups are split into this many folds. A candidate is weighed by a regression that was fitted
/// without its fold.
pub const NUM_FOLDS: usize = 2;
/// Each regression is fitted on at least this many examples of each class.
const MIN_EXAMPLES_PER_CLASS: usize = 50;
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

/// The fold of the candidates of an elution group. A target and its decoy share the elution group, and thus the
/// fold.
pub fn fold_of(elution_group_idx: usize) -> usize {
    elution_group_idx % NUM_FOLDS
}

/// The fitted evidence weight.
///
/// A logistic regression separates the identified examples from the decoy examples, both classes with the same
/// weight. The evidence weight of a candidate is its log odds in the regression that was fitted without the
/// examples of its fold. Only the order of the weights has a meaning: their scale depends on the fit.
pub struct EvidenceWeight {
    /// `regressions[fold]` was fitted without the examples of `fold`
    regressions: Vec<LogisticRegression<NUM_FEATURES>>,
}

impl EvidenceWeight {
    /// Fits the regressions, or returns None if one of them has too few examples of a class.
    ///
    /// `examples[i]` and `folds[i]` belong to `candidates[i]`, and `folds[i]` is below `NUM_FOLDS`.
    pub fn fit(candidates: &[Candidate], examples: &[Example], folds: &[usize]) -> Option<Self> {
        let regressions = (0..NUM_FOLDS)
            .map(|held_out_fold| {
                let fitted: Vec<usize> = (0..candidates.len())
                    .filter(|&i| examples[i] != Example::Unlabelled && folds[i] != held_out_fold)
                    .collect();
                let is_identified: Vec<bool> = fitted
                    .iter()
                    .map(|&i| examples[i] == Example::Identified)
                    .collect();
                let num_identified = is_identified.iter().filter(|&&is| is).count();
                let num_decoys = is_identified.len() - num_identified;
                (num_identified.min(num_decoys) >= MIN_EXAMPLES_PER_CLASS).then(|| {
                    LogisticRegression::fit(
                        fitted.iter().map(|&i| features(&candidates[i])).collect(),
                        &is_identified,
                    )
                })
            })
            .collect::<Option<Vec<_>>>()?;
        Some(Self { regressions })
    }

    /// The evidence weight of a candidate of `fold`.
    pub fn of(&self, candidate: &Candidate, fold: usize) -> f64 {
        self.regressions[fold].log_odds(&features(candidate))
    }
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
