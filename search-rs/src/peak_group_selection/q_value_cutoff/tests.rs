use super::*;

/// No limit on the share of kept peaks
const WITHOUT_LIMIT: Option<f64> = None;

fn precursors(scores_and_decoy_flags: &[(f32, bool)]) -> Vec<PrecursorScore> {
    scores_and_decoy_flags
        .iter()
        .map(|&(score, is_decoy)| PrecursorScore { score, is_decoy })
        .collect()
}

/// One peak per precursor, the precursors numbered in the order of `scores_and_decoy_flags`.
fn sampled(scores_and_decoy_flags: &[(f32, bool)]) -> Vec<SampledScore> {
    scores_and_decoy_flags
        .iter()
        .enumerate()
        .map(|(precursor, &(score, is_decoy))| SampledScore {
            score,
            precursor,
            is_decoy,
        })
        .collect()
}

/// 4 targets above the first decoy, then targets and decoys in turn: 5 targets and 4 decoys.
const RANKING: [(f32, bool); 9] = [
    (9.0, false),
    (8.0, false),
    (7.0, false),
    (6.0, false),
    (5.0, true),
    (4.0, false),
    (3.0, true),
    (2.0, true),
    (1.0, true),
];

#[test]
fn test_lowest_score_is_where_the_decoys_reach_the_allowed_share() {
    // When: a q-value of 0.4 allows 0.32 decoys for each target
    let lowest_score = lowest_score_within(precursors(&RANKING), 0.4);

    // Then: down to score 4 there is 1 decoy for 5 targets, below there are 2
    assert_eq!(lowest_score, Some(4.0));
}

#[test]
fn test_lowest_score_is_none_when_the_decoys_lead() {
    // Given: 1 target and 2 decoys, so a q-value of 0.4 allows 0.8 decoys for the target
    let precursors = precursors(&[(2.0, true), (1.0, false), (0.0, true)]);

    // When / Then
    assert_eq!(lowest_score_within(precursors, 0.4), None);
}

#[test]
fn test_lowest_score_puts_a_decoy_before_a_target_of_the_same_score() {
    // Given
    let precursors = precursors(&[(2.0, false), (1.0, false), (1.0, true), (0.0, true)]);

    // When / Then: at score 1 the decoy counts before the target
    assert_eq!(lowest_score_within(precursors, 0.4), Some(2.0));
}

#[test]
fn test_cutoff_keeps_the_peaks_within_the_q_value() {
    // Given: the high-confidence precursors are the two best
    let limits = CutoffLimits {
        max_q_value: 0.4,
        max_share_of_peaks: WITHOUT_LIMIT,
    };

    // When
    let cutoff = q_value_cutoff(&sampled(&RANKING), &[9.0, 8.0], limits);

    // Then: the 6 peaks down to score 4 are kept
    assert_eq!(cutoff.num_within_q_value, 6);
    assert_eq!(cutoff.num_kept, 6);
    assert_eq!(cutoff.cutoff, Some(3.0));
}

#[test]
fn test_cutoff_counts_the_q_value_on_the_best_peak_of_each_precursor() {
    // Given: a second, weaker peak of the first target below every other peak
    let mut peaks = sampled(&RANKING);
    peaks.push(SampledScore {
        score: 0.5,
        precursor: 0,
        is_decoy: false,
    });
    let limits = CutoffLimits {
        max_q_value: 0.4,
        max_share_of_peaks: WITHOUT_LIMIT,
    };

    // When
    let cutoff = q_value_cutoff(&peaks, &[9.0], limits);

    // Then: the weak peak counts as no further target, so the cutoff stays where it is without it
    assert_eq!(cutoff.cutoff, Some(3.0));
}

#[test]
fn test_cutoff_keeps_every_peak_when_it_would_lose_high_confidence_precursors() {
    // Given: a high-confidence precursor below the cutoff of the q-value
    let limits = CutoffLimits {
        max_q_value: 0.4,
        max_share_of_peaks: WITHOUT_LIMIT,
    };

    // When
    let cutoff = q_value_cutoff(&sampled(&RANKING), &[9.0, 2.0], limits);

    // Then: holding it needs 8 peaks, more than the 6 within the q-value, so every peak is kept
    assert_eq!(cutoff.num_for_high_confidence, 8);
    assert_eq!(cutoff.num_kept, RANKING.len());
    assert_eq!(cutoff.cutoff, None);
}

#[test]
fn test_cutoff_keeps_every_peak_when_the_decoys_lead_from_the_top() {
    // Given: a decoy above every target
    let ranking = [(3.0, true), (2.0, false), (1.0, false), (0.0, true)];
    let limits = CutoffLimits {
        max_q_value: 0.4,
        max_share_of_peaks: WITHOUT_LIMIT,
    };

    // When
    let cutoff = q_value_cutoff(&sampled(&ranking), &[], limits);

    // Then
    assert_eq!(cutoff.num_within_q_value, 0);
    assert_eq!(cutoff.cutoff, None);
}

#[test]
fn test_cutoff_keeps_at_most_the_maximum_share_of_peaks() {
    // Given: at most 34 % of the 9 peaks, which is 3 and below the 6 within the q-value
    let limits = CutoffLimits {
        max_q_value: 0.4,
        max_share_of_peaks: Some(0.34),
    };

    // When: also when a high-confidence precursor would have every peak kept
    let within = q_value_cutoff(&sampled(&RANKING), &[9.0], limits);
    let every = q_value_cutoff(&sampled(&RANKING), &[9.0, 2.0], limits);

    // Then: the 3 best peaks are kept
    assert_eq!(within.cutoff, Some(6.0));
    assert_eq!(every.cutoff, Some(6.0));
    assert_eq!(every.num_kept, 3);
}
