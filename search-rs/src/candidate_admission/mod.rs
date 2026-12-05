//! Which of the selected candidates are scored.
//!
//! Candidate selection finds several candidates per precursor, and most of them are noise. Scoring all of them
//! costs time and memory. A cutoff on the selection score removes noise, but the selection score grows with the
//! intensity: the cutoff also removes the weak precursors, whatever their fragment traces show.
//!
//! Admission keeps the number of candidates that the score cutoff gives and chooses them differently:
//! - The number is the number of candidates with a selection score above the cutoff.
//! - The candidates are those with the highest evidence weight, see `evidence_weight`. The evidence weight
//!   combines the selection score with the selection evidence, which does not scale with intensity. It is learned
//!   in each run from the precursors that the calibration identified and from the decoys.
//!
//! Without enough identified precursors or decoys, the candidates above the score cutoff are admitted.

mod evidence_weight;
mod logistic_regression;
#[cfg(test)]
mod tests;

use std::collections::HashSet;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::candidate::{Candidate, CandidateCollection};
use crate::speclib_flat::SpecLibFlat;
use evidence_weight::{evidence_weights, Example, NUM_FOLDS};

/// Returns the candidates that are admitted to scoring, in the order of `candidates`.
///
/// As many candidates are admitted as have a selection score above `score_cutoff`: those with the highest evidence
/// weight. `identified_precursor_idx` holds the precursors that the calibration identified. Their best candidates
/// are the examples of candidates that can be identified, and the candidates of the decoys in `lib` are the
/// examples of candidates that cannot. Without enough examples the candidates with a selection score above
/// `score_cutoff` are admitted.
///
/// The candidates must come from candidate selection, which records their selection evidence.
///
/// Raises `ValueError` if a candidate belongs to a precursor that is not in `lib`.
#[pyfunction]
pub fn admit_candidates(
    candidates: &CandidateCollection,
    lib: &SpecLibFlat,
    score_cutoff: f32,
    identified_precursor_idx: Vec<usize>,
) -> PyResult<CandidateCollection> {
    let candidates = candidates.as_slice();
    let identified_precursors: HashSet<usize> = identified_precursor_idx.into_iter().collect();
    let (examples, folds): (Vec<Example>, Vec<usize>) = candidates
        .par_iter()
        .map(|candidate| {
            let (is_decoy, elution_group_idx) = lib
                .decoy_and_elution_group(candidate.precursor_idx)
                .ok_or(candidate.precursor_idx)?;
            // Rank 0 is the candidate with the best selection score of its precursor.
            let is_best_of_identified =
                candidate.rank == 0 && identified_precursors.contains(&candidate.precursor_idx);
            let example = if is_best_of_identified {
                Example::Identified
            } else if is_decoy {
                Example::Decoy
            } else {
                Example::Unlabelled
            };
            // A target and its decoy share the elution group, and thus the fold.
            Ok((example, elution_group_idx % NUM_FOLDS))
        })
        .collect::<Result<_, usize>>()
        .map_err(|precursor_idx| {
            PyValueError::new_err(format!(
                "candidate of precursor {precursor_idx}, which is not in the library"
            ))
        })?;

    let is_admitted = admission(candidates, &examples, &folds, score_cutoff);
    let admitted: Vec<Candidate> = candidates
        .iter()
        .zip(is_admitted)
        .filter(|(_, is_admitted)| *is_admitted)
        .map(|(candidate, _)| candidate.clone())
        .collect();
    Ok(CandidateCollection::from_vec(admitted))
}

/// Whether each candidate is admitted, see `admit_candidates`.
fn admission(
    candidates: &[Candidate],
    examples: &[Example],
    folds: &[usize],
    score_cutoff: f32,
) -> Vec<bool> {
    let is_above_cutoff: Vec<bool> = candidates
        .iter()
        .map(|candidate| candidate.score > score_cutoff)
        .collect();
    let num_above_cutoff = is_above_cutoff.iter().filter(|&&above| above).count();
    match evidence_weights(candidates, examples, folds) {
        Some(weights) => {
            println!(
                "Admitted the {num_above_cutoff} of {} candidates with the highest evidence weight",
                candidates.len()
            );
            is_among_highest(&weights, num_above_cutoff)
        }
        None => {
            println!(
                "Admitted the {num_above_cutoff} of {} candidates with a score above {score_cutoff}",
                candidates.len()
            );
            is_above_cutoff
        }
    }
}

/// Whether each value is among the `count` highest values. Of equal values, the earlier ones are the higher.
fn is_among_highest(values: &[f64], count: usize) -> Vec<bool> {
    let mut order: Vec<usize> = (0..values.len()).collect();
    if count < values.len() {
        order.select_nth_unstable_by(count, |&a, &b| {
            values[b].total_cmp(&values[a]).then(a.cmp(&b))
        });
    }
    let mut is_among_highest = vec![false; values.len()];
    for &i in &order[..count.min(values.len())] {
        is_among_highest[i] = true;
    }
    is_among_highest
}
