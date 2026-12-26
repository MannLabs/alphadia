use super::*;

const NUM_PRECURSORS: usize = 400;
/// Dot-product score of a peak with intense fragments
const INTENSE: f32 = 100.0;
/// Dot-product score of a peak with weak fragments
const WEAK: f32 = 10.0;
/// Position of `apex_fraction` in the measures
const APEX_FRACTION: usize = 2 + ApexCoincidenceFeatures::NAMES.len() + 1;

/// The measures of the best peak of `precursor_idx`. A peak with `has_apex_signal` has signal of most of its
/// fragments in the apex cycle, a peak without has little.
fn peak(precursor_idx: usize, dot_product_score: f32, has_apex_signal: bool) -> PeakMeasures {
    let apex_fraction = if has_apex_signal { 0.8 } else { 0.1 };
    let mut values = [0.0; PeakMeasures::NUM_VALUES];
    values[0] = dot_product_score;
    // differs between the peaks of a class, so that no measure separates the classes without overlap
    values[1] = (precursor_idx % 7) as f32;
    values[APEX_FRACTION] = apex_fraction + 0.01 * (precursor_idx % 10) as f32;
    PeakMeasures(values)
}

fn is_target(precursor_idx: usize) -> bool {
    precursor_idx < NUM_PRECURSORS / 2
}

/// The peaks of a sample in which the signal of the fragments at the apex, and not the dot-product score, tells the
/// high-confidence precursors from the decoys.
///
/// Precursors 0..200 are targets and 200..400 are their decoys. Each precursor has one peak. Half of the peaks of
/// each class are intense and half are weak. Every target peak has apex signal, no decoy peak has. The intense
/// targets are the high-confidence examples.
fn sample_with_examples() -> (Vec<PeakMeasures>, Vec<Example>, Vec<usize>) {
    let peaks: Vec<PeakMeasures> = (0..NUM_PRECURSORS)
        .map(|precursor_idx| {
            let score = if precursor_idx % 4 < 2 { INTENSE } else { WEAK };
            peak(precursor_idx, score, is_target(precursor_idx))
        })
        .collect();
    let examples = (0..NUM_PRECURSORS)
        .map(|precursor_idx| {
            if !is_target(precursor_idx) {
                Example::Decoy
            } else if peaks[precursor_idx].dot_product_score() == INTENSE {
                Example::HighConfidence
            } else {
                Example::Unlabelled
            }
        })
        .collect();
    let folds = (0..NUM_PRECURSORS).map(fold_of).collect();
    (peaks, examples, folds)
}

#[test]
fn test_score_ranks_weak_targets_above_intense_decoys() {
    // Given: a sample whose weak targets are no examples
    let (peaks, examples, folds) = sample_with_examples();

    // When: the model is fitted
    let model = ScoreModel::fit(&peaks, &examples, &folds).unwrap();

    // Then: every weak target scores above every decoy
    let scores_of = |example: Example| -> Vec<f32> {
        (0..NUM_PRECURSORS)
            .filter(|&i| examples[i] == example)
            .map(|i| model.score(&peaks[i], folds[i]))
            .collect()
    };
    let lowest_of_weak_targets = scores_of(Example::Unlabelled)
        .into_iter()
        .fold(f32::INFINITY, f32::min);
    let highest_of_decoys = scores_of(Example::Decoy)
        .into_iter()
        .fold(f32::NEG_INFINITY, f32::max);
    assert!(lowest_of_weak_targets > highest_of_decoys);
}

#[test]
fn test_fit_needs_examples_of_both_classes() {
    // Given: no high-confidence precursor
    let (peaks, examples, folds) = sample_with_examples();
    let without_high_confidence: Vec<Example> = examples
        .iter()
        .map(|&example| match example {
            Example::HighConfidence => Example::Unlabelled,
            other => other,
        })
        .collect();

    // When: the model is fitted
    let model = ScoreModel::fit(&peaks, &without_high_confidence, &folds);

    // Then: there is no model
    assert!(model.is_none());
}

#[test]
fn test_peak_without_apex_hits_has_zero_apex_measures() {
    // Given / When: the measures of a peak without apex hits
    let measures = PeakMeasures::new(12.5, 3.0, None);

    // Then: the dot-product score and the distance are kept, the apex measures are 0
    assert_eq!(measures.dot_product_score(), 12.5);
    assert_eq!(measures.values()[1], 3.0);
    assert!(measures.values()[2..].iter().all(|&value| value == 0.0));
}
