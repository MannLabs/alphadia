use super::evidence_weight::EvidenceWeight;
use super::{fold_of, AdmissionRule, Example};
use crate::candidate::{Candidate, SelectionEvidence};
use crate::peak_group_scoring::apex_coincidence::ApexHitMeasures;

const NUM_PRECURSORS: usize = 400;
/// Selection score of a candidate with intense fragments
const INTENSE: f32 = 100.0;
/// Selection score of a candidate with weak fragments
const WEAK: f32 = 10.0;
/// A score cutoff that the intense candidates are above and the weak candidates are not
const SCORE_CUTOFF: f32 = (WEAK + INTENSE) / 2.0;

/// A candidate with the best selection score of its precursor. A candidate with `has_evidence` has signal of its
/// fragments in the apex cycle, a candidate without has none.
fn candidate(precursor_idx: usize, score: f32, has_evidence: bool) -> Candidate {
    let apex_fraction = if has_evidence { 0.8 } else { 0.1 };
    Candidate::new(precursor_idx, 0, score, 0, 1, 2).with_selection_evidence(SelectionEvidence {
        // differs between the candidates of a class, so that no feature separates the classes without overlap
        abs_delta_rt: (precursor_idx % 7) as f32,
        apex_hits: ApexHitMeasures {
            apex_fraction: apex_fraction + 0.01 * (precursor_idx % 10) as f32,
            ..Default::default()
        },
        ..Default::default()
    })
}

fn is_target(precursor_idx: usize) -> bool {
    precursor_idx < NUM_PRECURSORS / 2
}

/// The candidates of a sample in which the signal of the fragments at the apex, and not the selection score,
/// tells the identified precursors from the decoys.
///
/// Precursors 0..200 are targets and 200..400 are their decoys. Each precursor has one candidate. Half of the
/// candidates of each class are intense and half are weak. Every target candidate has evidence, no decoy candidate
/// has. The intense targets are the identified examples.
fn sample_with_examples() -> (Vec<Candidate>, Vec<Example>, Vec<usize>) {
    let sample: Vec<Candidate> = (0..NUM_PRECURSORS)
        .map(|precursor_idx| {
            let score = if precursor_idx % 4 < 2 { INTENSE } else { WEAK };
            candidate(precursor_idx, score, is_target(precursor_idx))
        })
        .collect();
    let examples = sample
        .iter()
        .map(|candidate| {
            if !is_target(candidate.precursor_idx) {
                Example::Decoy
            } else if candidate.score == INTENSE {
                Example::Identified
            } else {
                Example::Unlabelled
            }
        })
        .collect();
    let folds = (0..NUM_PRECURSORS).map(fold_of).collect();
    (sample, examples, folds)
}

#[test]
fn test_evidence_weight_ranks_weak_targets_above_intense_decoys() {
    // given
    let (sample, examples, folds) = sample_with_examples();

    // when
    let evidence_weight = EvidenceWeight::fit(&sample, &examples, &folds).unwrap();

    // then: the weak targets were no examples, and still every one of them outweighs every decoy
    let weights_of = |example: Example| -> Vec<f64> {
        (0..NUM_PRECURSORS)
            .filter(|&i| examples[i] == example)
            .map(|i| evidence_weight.of(&sample[i], folds[i]))
            .collect()
    };
    let lowest_of_weak_targets = weights_of(Example::Unlabelled)
        .into_iter()
        .fold(f64::INFINITY, f64::min);
    let highest_of_decoys = weights_of(Example::Decoy)
        .into_iter()
        .fold(f64::NEG_INFINITY, f64::max);
    assert!(lowest_of_weak_targets > highest_of_decoys);
}

#[test]
fn test_evidence_weight_needs_examples_of_both_classes() {
    // given: no identified precursor
    let (sample, examples, folds) = sample_with_examples();
    let without_identified: Vec<Example> = examples
        .iter()
        .map(|&example| match example {
            Example::Identified => Example::Unlabelled,
            other => other,
        })
        .collect();

    // when / then
    assert!(EvidenceWeight::fit(&sample, &without_identified, &folds).is_none());
}

#[test]
fn test_rule_admits_as_many_as_are_above_the_cutoff_and_chooses_by_evidence() {
    // given: half of the sample is above the score cutoff
    let (sample, examples, folds) = sample_with_examples();
    let is_representative = vec![true; NUM_PRECURSORS];

    // when
    let rule =
        AdmissionRule::fit(&sample, &examples, &folds, &is_representative, SCORE_CUTOFF).unwrap();

    // then: the rule admits all targets, the weak ones too, and no decoy
    for (candidate, &fold) in sample.iter().zip(&folds) {
        assert_eq!(
            rule.admits(candidate, fold),
            is_target(candidate.precursor_idx)
        );
    }
}

#[test]
fn test_rule_counts_only_the_representative_candidates() {
    // given: the identified targets were added to the sample as examples. Of the representative candidates,
    // which are the other targets and the decoys, the intense decoys are above the score cutoff: a third.
    let (sample, examples, folds) = sample_with_examples();
    let is_representative: Vec<bool> = examples
        .iter()
        .map(|&example| example != Example::Identified)
        .collect();

    // when
    let rule =
        AdmissionRule::fit(&sample, &examples, &folds, &is_representative, SCORE_CUTOFF).unwrap();

    // then: a third of the representative candidates is admitted, and they are the weak targets
    for i in (0..NUM_PRECURSORS).filter(|&i| is_representative[i]) {
        assert_eq!(
            rule.admits(&sample[i], folds[i]),
            is_target(sample[i].precursor_idx)
        );
    }
}

#[test]
fn test_rule_admits_nothing_when_no_candidate_is_above_the_cutoff() {
    // given
    let (sample, examples, folds) = sample_with_examples();
    let is_representative = vec![true; NUM_PRECURSORS];

    // when
    let rule = AdmissionRule::fit(&sample, &examples, &folds, &is_representative, INTENSE).unwrap();

    // then
    assert!(sample
        .iter()
        .zip(&folds)
        .all(|(candidate, &fold)| !rule.admits(candidate, fold)));
}

#[test]
fn test_rule_needs_examples() {
    // given: no example
    let (sample, _, folds) = sample_with_examples();
    let examples = vec![Example::Unlabelled; NUM_PRECURSORS];
    let is_representative = vec![true; NUM_PRECURSORS];

    // when
    let rule = AdmissionRule::fit(&sample, &examples, &folds, &is_representative, SCORE_CUTOFF);

    // then
    assert!(rule.is_none());
}
