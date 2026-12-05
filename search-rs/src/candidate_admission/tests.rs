use super::evidence_weight::{evidence_weights, Example};
use super::{admission, admit_candidates, is_among_highest};
use crate::candidate::{Candidate, CandidateCollection, SelectionEvidence};
use crate::peak_group_scoring::apex_coincidence::ApexCoincidenceFeatures;
use crate::speclib_flat::{LibraryColumns, SpecLibFlat};

const NUM_PRECURSORS: usize = 400;
/// Selection score of a candidate with intense fragments
const INTENSE: f32 = 100.0;
/// Selection score of a candidate with weak fragments
const WEAK: f32 = 10.0;

/// A candidate with the best selection score of its precursor. A candidate with `has_evidence` has signal of its
/// fragments in the apex cycle, a candidate without has none.
fn candidate(precursor_idx: usize, score: f32, has_evidence: bool) -> Candidate {
    let apex_fraction = if has_evidence { 0.8 } else { 0.1 };
    Candidate::new(precursor_idx, 0, score, 0, 1, 2).with_selection_evidence(SelectionEvidence {
        // differs between the candidates of a class, so that no feature separates the classes without overlap
        abs_delta_rt: (precursor_idx % 7) as f32,
        apex_coincidence: ApexCoincidenceFeatures {
            apex_fraction: apex_fraction + 0.01 * (precursor_idx % 10) as f32,
            ..Default::default()
        },
    })
}

/// The candidates of a run in which the signal of the fragments at the apex, and not the selection score, tells
/// the identified precursors from the decoys.
///
/// Precursors 0..200 are targets and 200..400 are their decoys. Each precursor has one candidate. Half of the
/// candidates of each class are intense and half are weak. Every target candidate has evidence, no decoy candidate
/// has. The intense targets are the identified examples.
fn candidates_with_examples() -> (Vec<Candidate>, Vec<Example>, Vec<usize>) {
    let candidates: Vec<Candidate> = (0..NUM_PRECURSORS)
        .map(|precursor_idx| {
            let is_target = precursor_idx < NUM_PRECURSORS / 2;
            let score = if precursor_idx % 4 < 2 { INTENSE } else { WEAK };
            candidate(precursor_idx, score, is_target)
        })
        .collect();
    let examples = candidates
        .iter()
        .map(|candidate| {
            if candidate.precursor_idx >= NUM_PRECURSORS / 2 {
                Example::Decoy
            } else if candidate.score == INTENSE {
                Example::Identified
            } else {
                Example::Unlabelled
            }
        })
        .collect();
    let folds = (0..NUM_PRECURSORS).map(|i| i % 2).collect();
    (candidates, examples, folds)
}

#[test]
fn test_is_among_highest_marks_the_count_and_prefers_the_earlier_of_equal_values() {
    // given
    let values = [1.0, 3.0, 2.0, 3.0, 2.0];

    // when / then
    assert_eq!(is_among_highest(&values, 0), [false; 5]);
    assert_eq!(
        is_among_highest(&values, 3),
        [false, true, true, true, false]
    );
    assert_eq!(is_among_highest(&values, 5), [true; 5]);
}

#[test]
fn test_evidence_weights_rank_weak_targets_above_intense_decoys() {
    // given
    let (candidates, examples, folds) = candidates_with_examples();

    // when
    let weights = evidence_weights(&candidates, &examples, &folds).unwrap();

    // then: the weak targets were no examples, and still every one of them outweighs every decoy
    let lowest_of_weak_targets = (0..NUM_PRECURSORS)
        .filter(|&i| examples[i] == Example::Unlabelled)
        .map(|i| weights[i])
        .fold(f64::INFINITY, f64::min);
    let highest_of_decoys = (0..NUM_PRECURSORS)
        .filter(|&i| examples[i] == Example::Decoy)
        .map(|i| weights[i])
        .fold(f64::NEG_INFINITY, f64::max);
    assert!(lowest_of_weak_targets > highest_of_decoys);
}

#[test]
fn test_evidence_weights_need_examples_of_both_classes() {
    // given: no identified precursor
    let (candidates, examples, folds) = candidates_with_examples();
    let without_identified: Vec<Example> = examples
        .iter()
        .map(|&example| match example {
            Example::Identified => Example::Unlabelled,
            other => other,
        })
        .collect();

    // when / then
    assert!(evidence_weights(&candidates, &without_identified, &folds).is_none());
}

#[test]
fn test_admission_keeps_the_number_above_the_cutoff_and_chooses_by_evidence() {
    // given: a cutoff between the weak and the intense candidates, which half of the candidates are above
    let (candidates, examples, folds) = candidates_with_examples();
    let score_cutoff = (WEAK + INTENSE) / 2.0;

    // when
    let is_admitted = admission(&candidates, &examples, &folds, score_cutoff);

    // then: all targets are admitted, the weak ones too, and no decoy
    let is_target: Vec<bool> = (0..NUM_PRECURSORS)
        .map(|i| i < NUM_PRECURSORS / 2)
        .collect();
    assert_eq!(is_admitted, is_target);
}

#[test]
fn test_admission_falls_back_to_the_score_cutoff_without_examples() {
    // given
    let (candidates, _, folds) = candidates_with_examples();
    let examples = vec![Example::Unlabelled; NUM_PRECURSORS];
    let score_cutoff = (WEAK + INTENSE) / 2.0;

    // when
    let is_admitted = admission(&candidates, &examples, &folds, score_cutoff);

    // then
    let is_intense: Vec<bool> = candidates.iter().map(|c| c.score == INTENSE).collect();
    assert_eq!(is_admitted, is_intense);
}

/// A library with the precursors of `candidates_with_examples`: target i and decoy 200 + i share elution group i.
fn library() -> SpecLibFlat {
    let half = NUM_PRECURSORS / 2;
    SpecLibFlat::new(LibraryColumns {
        precursor_idx: (0..NUM_PRECURSORS).collect(),
        precursor_mz_library: vec![500.0; NUM_PRECURSORS],
        precursor_rt_library: vec![100.0; NUM_PRECURSORS],
        precursor_naa: vec![10; NUM_PRECURSORS],
        precursor_charge: vec![2; NUM_PRECURSORS],
        precursor_channel: vec![0; NUM_PRECURSORS],
        precursor_decoy: (0..NUM_PRECURSORS).map(|i| (i >= half) as u8).collect(),
        precursor_elution_group_idx: (0..NUM_PRECURSORS).map(|i| i % half).collect(),
        flat_frag_start_idx: vec![0; NUM_PRECURSORS],
        flat_frag_stop_idx: vec![0; NUM_PRECURSORS],
        ..Default::default()
    })
    .unwrap()
}

#[test]
fn test_admit_candidates_reads_the_examples_from_the_library_and_the_identified_precursors() {
    // given: the intense targets are identified
    let (candidates, _, _) = candidates_with_examples();
    let identified_precursor_idx: Vec<usize> = candidates
        .iter()
        .filter(|c| c.precursor_idx < NUM_PRECURSORS / 2 && c.score == INTENSE)
        .map(|c| c.precursor_idx)
        .collect();
    let collection = CandidateCollection::from_vec(candidates);

    // when
    let admitted = admit_candidates(
        &collection,
        &library(),
        (WEAK + INTENSE) / 2.0,
        identified_precursor_idx,
    )
    .unwrap();

    // then: the candidates of all targets, in their order
    let admitted_precursors: Vec<usize> = admitted.iter().map(|c| c.precursor_idx).collect();
    let targets: Vec<usize> = (0..NUM_PRECURSORS / 2).collect();
    assert_eq!(admitted_precursors, targets);
}

#[test]
fn test_admit_candidates_rejects_a_candidate_that_is_not_in_the_library() {
    // given
    pyo3::Python::initialize();
    let collection = CandidateCollection::from_vec(vec![candidate(NUM_PRECURSORS, INTENSE, true)]);

    // when
    let result = admit_candidates(&collection, &library(), 0.0, vec![]);

    // then
    assert!(result.is_err());
}
