use super::evidence_weight::EvidenceWeight;
use super::{fold_of, AdmissionRule, Example};
use crate::candidate::{Candidate, SelectionEvidence};
use crate::peak_group_scoring::apex_coincidence::ApexCoincidenceFeatures;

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

/// Number of precursors after which the evidence of `candidate` repeats, for a target and the decoy after it
const EVIDENCE_PERIOD: usize = 140;

/// Number of precursors without signal that are added to the sample, half of them targets and half decoys
const NUM_WITHOUT_SIGNAL: usize = 40_000;

/// `sample_with_examples`, and after it precursors without evidence that are targets and decoys in turn: the bulk
/// of a library, of which nothing can be identified.
fn sample_with_bulk() -> (Vec<Candidate>, Vec<Example>, Vec<usize>) {
    let (mut sample, mut examples, mut folds) = sample_with_examples();
    for i in 0..NUM_WITHOUT_SIGNAL {
        let precursor_idx = NUM_PRECURSORS + i;
        // a target and the decoy after it have the same score and evidence
        sample.push(candidate(NUM_PRECURSORS + i / 2, WEAK, false));
        sample[precursor_idx].precursor_idx = precursor_idx;
        examples.push(if i % 2 == 0 {
            Example::Unlabelled
        } else {
            Example::Decoy
        });
        folds.push(fold_of(i / 2));
    }
    (sample, examples, folds)
}

fn num_admitted(rule: &AdmissionRule, sample: &[Candidate], folds: &[usize], of: &[bool]) -> usize {
    (0..sample.len())
        .filter(|&i| of[i] && rule.admits(&sample[i], folds[i]))
        .count()
}

#[test]
fn test_rule_admits_the_candidates_with_evidence_and_part_of_the_bulk() {
    // given: 200 targets with evidence in a bulk of precursors without signal. Half of them are intense and
    // identified, the other half is weak.
    let (sample, examples, folds) = sample_with_bulk();
    let is_representative = vec![true; sample.len()];
    let num_with_evidence = NUM_PRECURSORS / 2;

    // when
    let rule = AdmissionRule::fit(&sample, &examples, &folds, &is_representative).unwrap();

    // then: every target with evidence is admitted, whatever its score
    assert!((0..NUM_PRECURSORS)
        .filter(|&i| is_target(sample[i].precursor_idx))
        .all(|i| rule.admits(&sample[i], folds[i])));
    // and of the bulk only a part: below the targets with evidence there is a decoy for every target, and the
    // identified targets are among the best 200 candidates
    let admitted = num_admitted(&rule, &sample, &folds, &is_representative);
    assert!(admitted >= num_with_evidence);
    assert!(admitted < sample.len());
}

#[test]
fn test_rule_counts_in_the_representative_candidates() {
    // given: the identified targets were added to the sample as examples and are not representative
    let (sample, examples, folds) = sample_with_bulk();
    let is_representative: Vec<bool> = examples
        .iter()
        .map(|&example| example != Example::Identified)
        .collect();
    let num_weak_with_evidence = NUM_PRECURSORS / 4;

    // when
    let rule = AdmissionRule::fit(&sample, &examples, &folds, &is_representative).unwrap();

    // then: the weak targets with evidence are admitted and of the bulk only a part
    let admitted = num_admitted(&rule, &sample, &folds, &is_representative);
    assert!(admitted >= num_weak_with_evidence);
    assert!(admitted < is_representative.iter().filter(|&&is| is).count());
}

#[test]
fn test_rule_admits_nearly_every_candidate_when_the_evidence_does_not_tell_the_identified_from_the_bulk(
) {
    // given: precursors without evidence, targets and decoys in turn. The evidence of a candidate repeats every
    // `EVIDENCE_PERIOD` precursors. The targets of every fourth period are identified, so the identified
    // precursors have the same scores and evidence as the others.
    let num_precursors = 32 * EVIDENCE_PERIOD;
    let period_of = |precursor_idx: usize| precursor_idx / EVIDENCE_PERIOD;
    let sample: Vec<Candidate> = (0..num_precursors)
        .map(|precursor_idx| {
            let mut bulk_candidate = candidate(precursor_idx / 2, WEAK, false);
            bulk_candidate.precursor_idx = precursor_idx;
            bulk_candidate
        })
        .collect();
    let examples: Vec<Example> = (0..num_precursors)
        .map(|precursor_idx| {
            if precursor_idx % 2 == 1 {
                Example::Decoy
            } else if period_of(precursor_idx) % 4 == 0 {
                Example::Identified
            } else {
                Example::Unlabelled
            }
        })
        .collect();
    // the folds change every 4 periods, so that both hold identified precursors
    let folds: Vec<usize> = (0..num_precursors)
        .map(|precursor_idx| fold_of(period_of(precursor_idx) / 4))
        .collect();
    let is_representative = vec![true; num_precursors];

    // when
    let rule = AdmissionRule::fit(&sample, &examples, &folds, &is_representative).unwrap();

    // then: the q-value admits next to nothing of the identified precursors, so every candidate is admitted
    assert_eq!(
        num_admitted(&rule, &sample, &folds, &is_representative),
        num_precursors
    );
}

#[test]
fn test_rule_needs_examples() {
    // given: no example
    let (sample, _, folds) = sample_with_examples();
    let examples = vec![Example::Unlabelled; NUM_PRECURSORS];
    let is_representative = vec![true; NUM_PRECURSORS];

    // when
    let rule = AdmissionRule::fit(&sample, &examples, &folds, &is_representative);

    // then
    assert!(rule.is_none());
}
