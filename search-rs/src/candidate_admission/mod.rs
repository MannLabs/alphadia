//! Which of the selected candidates are scored.
//!
//! Candidate selection finds several candidates per precursor, and most of them are noise. Scoring all of them
//! costs time and memory. A cutoff on the selection score removes noise, but the selection score grows with the
//! intensity: the cutoff also removes the weak precursors, whatever their fragment traces show.
//!
//! The admission rule admits about as many candidates as the score cutoff and chooses them differently:
//! - It admits the candidates with an evidence weight above a minimum, see `evidence_weight`. The evidence weight
//!   combines the selection score with the selection evidence, which does not scale with intensity. It is learned
//!   in each run from the precursors that the calibration identified and from the decoys.
//! - The minimum is the one that admits as many candidates of a sample of the library as have a selection score
//!   above the cutoff.
//!
//! The rule is fitted on the candidates of a sample of the library. Selection then applies it to each candidate
//! of the other precursors as soon as it is found. Only the candidates of the sample are held before the
//! admission, whatever the size of the library.

mod evidence_weight;
mod logistic_regression;
#[cfg(test)]
mod tests;

use crate::candidate::Candidate;
use evidence_weight::EvidenceWeight;
pub use evidence_weight::{fold_of, Example};

/// The representative part of the sample has about this many precursors. It gives the decoy examples and the
/// minimum weight. More precursors make both more precise, and more candidates are held until the rule is fitted.
pub const NUM_REPRESENTATIVE_PRECURSORS: usize = 1_000_000;

/// The fitted rule that says which candidates are admitted to scoring.
pub struct AdmissionRule {
    evidence_weight: EvidenceWeight,
    min_weight: f64,
}

impl AdmissionRule {
    /// Fits the rule on the candidates of a sample of the library, or returns None if the sample has too few
    /// examples.
    ///
    /// `examples[i]`, `folds[i]` and `is_representative[i]` belong to `sample[i]`. The examples fit the evidence
    /// weight. The representative candidates are those of precursors that were sampled whatever they are: as many
    /// of them are admitted as have a selection score above `score_cutoff`. The other candidates of the sample
    /// are there only as examples.
    pub fn fit(
        sample: &[Candidate],
        examples: &[Example],
        folds: &[usize],
        is_representative: &[bool],
        score_cutoff: f32,
    ) -> Option<Self> {
        let evidence_weight = EvidenceWeight::fit(sample, examples, folds)?;
        let representative: Vec<usize> = (0..sample.len())
            .filter(|&i| is_representative[i])
            .collect();
        let num_above_cutoff = representative
            .iter()
            .filter(|&&i| sample[i].score > score_cutoff)
            .count();
        let mut weights: Vec<f64> = representative
            .iter()
            .map(|&i| evidence_weight.of(&sample[i], folds[i]))
            .collect();
        weights.sort_unstable_by(|a, b| b.total_cmp(a));
        // Without a candidate above the cutoff, no weight is high enough.
        let min_weight = match num_above_cutoff {
            0 => f64::INFINITY,
            count => weights[count - 1],
        };
        println!(
            "Admission rule: evidence weight of at least {min_weight:.3}, which admits {num_above_cutoff} of {} \
             sampled candidates",
            representative.len()
        );
        Some(Self {
            evidence_weight,
            min_weight,
        })
    }

    /// Whether a candidate of `fold` is admitted to scoring.
    pub fn admits(&self, candidate: &Candidate, fold: usize) -> bool {
        self.evidence_weight.of(candidate, fold) >= self.min_weight
    }
}
