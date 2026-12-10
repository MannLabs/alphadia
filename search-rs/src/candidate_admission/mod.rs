//! Which of the selected candidates are scored.
//!
//! Candidate selection finds several candidates per precursor, and most of them are noise. Scoring all of them
//! costs time and memory. A cutoff on the selection score removes noise, but the selection score grows with the
//! intensity: the cutoff also removes the weak precursors, whatever their fragment traces show.
//!
//! The admission rule chooses the candidates differently, and it does not take their number from a score cutoff:
//! - It admits the candidates with an evidence weight above a minimum, see `evidence_weight`. The evidence weight
//!   combines the selection score with the selection evidence, which does not scale with intensity. It is learned
//!   in each run from the precursors that the calibration identified and from the decoys.
//! - The minimum is where the targets stop outnumbering the decoys in the ranking by evidence weight: the lowest
//!   weight down to which the q-value of the precursors is at most `MAX_EVIDENCE_Q_VALUE`, see `evidence_q_value`.
//!   It rests on all precursors above it and is nearly the same in every search of a file, unlike a cutoff from
//!   the weakest identified precursors.
//! - Where the evidence weight tells little, the q-value is high from the top on and would admit next to nothing.
//!   The precursors that the calibration identified show it: if fewer than `MIN_SHARE_OF_IDENTIFIED` of them are
//!   admitted, the selection evidence cannot choose the candidates of this run, and all of them are admitted.
//!   Admitting just enough to hold the identified precursors is not enough there: the precursors that scoring
//!   identifies are weaker than those and spread over the whole ranking.
//!
//! The rule is fitted on the candidates of a sample of the library. Selection then applies it to each candidate
//! of the other precursors as soon as it is found. Only the candidates of the sample are held before the
//! admission, whatever the size of the library.

mod evidence_q_value;
mod evidence_weight;
mod logistic_regression;
#[cfg(test)]
mod tests;

use std::collections::HashMap;

use crate::candidate::Candidate;
use evidence_q_value::{lowest_weight_within, PrecursorWeight};
use evidence_weight::EvidenceWeight;
pub use evidence_weight::{fold_of, Example};

/// The representative part of the sample has about this many precursors. It gives the decoy examples and the
/// minimum weight. More precursors make both more precise, and more candidates are held until the rule is fitted.
pub const NUM_REPRESENTATIVE_PRECURSORS: usize = 1_000_000;

/// Candidates are admitted down to the evidence weight at which the q-value of the precursors reaches this value.
/// Scoring identifies precursors far below those that the evidence weight identifies by itself: in searches that
/// wrote out every candidate, nearly all of them were within this q-value, and a lower one lost them.
const MAX_EVIDENCE_Q_VALUE: f64 = 0.95;

/// The rule holds only if it admits at least this share of the identified precursors. It is not asked to admit
/// all of them: about 1 % of the identified precursors are false, and those are anywhere in the ranking.
const MIN_SHARE_OF_IDENTIFIED: f64 = 0.98;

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
    /// weight. The representative candidates are those of precursors that were sampled whatever they are, and every
    /// candidate of a decoy among them has to be a `Decoy` example: the q-value and the depth of the identified
    /// precursors are counted in them. The other candidates of the sample are there only as examples.
    pub fn fit(
        sample: &[Candidate],
        examples: &[Example],
        folds: &[usize],
        is_representative: &[bool],
    ) -> Option<Self> {
        let evidence_weight = EvidenceWeight::fit(sample, examples, folds)?;
        let weight_of = |i: usize| evidence_weight.of(&sample[i], folds[i]);
        let representative: Vec<usize> = (0..sample.len())
            .filter(|&i| is_representative[i])
            .collect();
        let mut weights: Vec<f64> = representative.iter().map(|&i| weight_of(i)).collect();

        let mut best_of_precursor: HashMap<usize, PrecursorWeight> = HashMap::new();
        for (&i, &weight) in representative.iter().zip(&weights) {
            best_of_precursor
                .entry(sample[i].precursor_idx)
                .and_modify(|best| best.weight = best.weight.max(weight))
                .or_insert(PrecursorWeight {
                    weight,
                    is_decoy: examples[i] == Example::Decoy,
                });
        }
        let lowest_weight = lowest_weight_within(
            best_of_precursor.into_values().collect(),
            MAX_EVIDENCE_Q_VALUE,
        );

        weights.sort_unstable_by(|a, b| b.total_cmp(a));
        let num_at_least = |weight: f64| weights.partition_point(|&other| other >= weight);
        let num_within_q_value = lowest_weight.map_or(0, num_at_least);

        // Depth of an identified example: the number of representative candidates with at least its weight.
        let mut depths: Vec<usize> = (0..sample.len())
            .filter(|&i| examples[i] == Example::Identified)
            .map(|i| num_at_least(weight_of(i)))
            .collect();
        depths.sort_unstable();
        let num_identified_to_hold =
            (MIN_SHARE_OF_IDENTIFIED * depths.len() as f64).ceil() as usize;
        let num_for_identified = depths[num_identified_to_hold.clamp(1, depths.len()) - 1];

        let admits_the_identified = num_within_q_value >= num_for_identified;
        let (num_admitted, min_weight) = if admits_the_identified {
            (num_within_q_value, weights[num_within_q_value - 1])
        } else {
            (weights.len(), f64::NEG_INFINITY)
        };
        println!(
            "Admission rule: {num_within_q_value} sampled candidates are within the q-value of \
             {MAX_EVIDENCE_Q_VALUE}, {num_for_identified} hold {MIN_SHARE_OF_IDENTIFIED} of the identified \
             precursors; an evidence weight of at least {min_weight:.3} admits {num_admitted} of {} sampled candidates",
            weights.len()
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
