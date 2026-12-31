use super::{
    num_inputs, pretrained, Label, PeakFeatures, Peaks, Ranker, MOBILITY_CAP_SIGMAS,
    NUM_PRETRAINED_INPUTS, RT_CAP_SECONDS, RT_CAP_SIGMAS,
};
use crate::peak_group_selection::apex_features::{ApexFeatures, NAMES, RT_ERROR};
use crate::peak_group_selection::mobility_features::{self, MobilityFeatures, MOBILITY_ERROR};
use crate::simd::get_backend;

fn without_mobility(apex: [f32; NAMES.len()]) -> PeakFeatures {
    PeakFeatures {
        apex: ApexFeatures(apex),
        mobility: None,
    }
}

#[test]
fn test_the_embedded_network_has_the_inputs_of_the_features() {
    let network = pretrained(false);
    assert_eq!(network.dims()[0], NUM_PRETRAINED_INPUTS);
    assert_eq!(network.dims()[2], 1);
}

#[test]
fn test_the_mobility_inputs_do_not_change_the_pretrained_scores() {
    // Given: the pretrained network with and without mobility inputs, and a row of inputs
    let (plain, extended) = (pretrained(false), pretrained(true));
    let row: Vec<f32> = (0..num_inputs(true))
        .map(|i| (i as f32 * 0.37).sin())
        .collect();

    // When: both score the row, the extended network with the mobility inputs too
    let mut scores = [0f32; 2];
    plain.logits(
        get_backend(),
        &row[..NUM_PRETRAINED_INPUTS],
        &mut scores[..1],
    );
    extended.logits(get_backend(), &row, &mut scores[1..]);

    // Then: the scores are equal, as the weights of the mobility inputs are zero
    assert_eq!(extended.dims()[0], num_inputs(true));
    assert!((scores[0] - scores[1]).abs() < 1e-5);
}

#[test]
fn test_the_retention_time_inputs_are_capped() {
    let mut features = without_mobility([0.0; NAMES.len()]);
    features.apex.0[RT_ERROR] = 1000.0;
    let inputs = Ranker::raw_inputs(&features, 10.0, None);
    assert_eq!(inputs[RT_ERROR], RT_CAP_SECONDS);
    assert_eq!(inputs[NAMES.len()], RT_CAP_SIGMAS);
    assert_eq!(inputs[NAMES.len() + 1], RT_CAP_SIGMAS * RT_CAP_SIGMAS);
}

#[test]
fn test_the_mobility_inputs_follow_the_pretrained_inputs() {
    // Given: a peak 0.03 1/K0 off the library mobility, with the other mobility features 0.5
    let mut mobility = [0.5; mobility_features::NAMES.len()];
    mobility[MOBILITY_ERROR] = 0.03;
    let features = PeakFeatures {
        apex: ApexFeatures([0.0; NAMES.len()]),
        mobility: Some(MobilityFeatures(mobility)),
    };

    // When: the inputs are made with a mobility spread of 0.01, and with a spread that the error exceeds 6 times
    let inputs = Ranker::raw_inputs(&features, 10.0, Some(0.01));
    let capped = Ranker::raw_inputs(&features, 10.0, Some(0.001));
    let without = Ranker::raw_inputs(&features, 10.0, None);

    // Then: the error is in spreads with its square, capped, and followed by the other features
    let own = &inputs[NUM_PRETRAINED_INPUTS..];
    assert!((own[0] - 3.0).abs() < 1e-5);
    assert!((own[1] - 9.0).abs() < 1e-4);
    assert!(own[2..].iter().all(|&value| value == 0.5));
    assert_eq!(capped[NUM_PRETRAINED_INPUTS], MOBILITY_CAP_SIGMAS);
    assert!(without[NUM_PRETRAINED_INPUTS..]
        .iter()
        .all(|&value| value == 0.0));
}

#[test]
fn test_too_few_examples_give_no_ranker() {
    // Given: one high-confidence precursor and one decoy, a peak each
    let features = vec![
        without_mobility([1.0; NAMES.len()]),
        without_mobility([0.0; NAMES.len()]),
    ];
    let peaks = Peaks {
        features: &features,
        first: &[0, 1, 2],
        labels: &[Label::HighConfidence, Label::Decoy],
        folds: &[0, 1],
    };

    // When / Then: the ranker is not fitted
    assert!(Ranker::fit(&peaks, 5.0, None).is_none());
}

#[test]
fn test_the_fitted_ranker_prefers_the_high_confidence_precursors() {
    // Given: 200 high-confidence precursors with a high cosine and 200 decoys with a low one, in two folds
    let cosine = NAMES.iter().position(|&name| name == "cosine").unwrap();
    let mut features = Vec::new();
    let mut labels = Vec::new();
    for i in 0..400 {
        let mut values = [0.0; NAMES.len()];
        let high_confidence = i < 200;
        values[cosine] = if high_confidence { 0.9 } else { 0.3 } + (i % 7) as f32 * 0.01;
        features.push(without_mobility(values));
        labels.push(if high_confidence {
            Label::HighConfidence
        } else {
            Label::Decoy
        });
    }
    let first: Vec<usize> = (0..=400).collect();
    let folds: Vec<usize> = (0..400).map(|i| i % 2).collect();
    let peaks = Peaks {
        features: &features,
        first: &first,
        labels: &labels,
        folds: &folds,
    };

    // When: the ranker is fitted and scores a peak of each kind
    let ranker = Ranker::fit(&peaks, 5.0, None).unwrap();
    let scores = ranker.scores(&[features[0], features[200]], 0);

    // Then: the high-confidence peak scores higher
    assert!(scores[0] > scores[1]);
}

#[test]
fn test_the_fit_learns_the_mobility_inputs() {
    // Given: precursors with one peak each, which differ only in their mobility error. The high-confidence
    // precursors are near the library mobility, the decoys far from it.
    let peak = |error: f32| {
        let mut mobility = [0.5; mobility_features::NAMES.len()];
        mobility[MOBILITY_ERROR] = error;
        PeakFeatures {
            apex: ApexFeatures([0.0; NAMES.len()]),
            mobility: Some(MobilityFeatures(mobility)),
        }
    };
    let mut features = Vec::new();
    let mut labels = Vec::new();
    for i in 0..400 {
        let noise = (i % 7) as f32 * 0.001;
        if i < 200 {
            features.push(peak(0.002 + noise));
            labels.push(Label::HighConfidence);
        } else {
            features.push(peak(0.03 + 3.0 * noise));
            labels.push(Label::Decoy);
        }
    }
    let first: Vec<usize> = (0..=400).collect();
    let folds: Vec<usize> = (0..400).map(|i| i % 2).collect();
    let peaks = Peaks {
        features: &features,
        first: &first,
        labels: &labels,
        folds: &folds,
    };

    // When: the ranker is fitted with a mobility spread, and without
    let with_mobility = Ranker::fit(&peaks, 5.0, Some(0.01)).unwrap();
    let scores = with_mobility.scores(&[peak(0.002), peak(0.04)], 0);
    let without = Ranker::fit(&peaks, 5.0, None).unwrap();
    let plain = without.scores(&[peak(0.002), peak(0.04)], 0);

    // Then: only the ranker with mobility inputs prefers the peak near the library mobility
    assert!(scores[0] > scores[1] + 0.5);
    assert_eq!(plain[0], plain[1]);
}
