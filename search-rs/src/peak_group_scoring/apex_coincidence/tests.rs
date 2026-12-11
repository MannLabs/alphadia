use super::*;
use crate::peak_group_scoring::feature_block::FeatureBlock;

/// XICs without signal over the full cycle range, and the column of the apex
fn empty_xic(n_fragments: usize) -> (Array2<f32>, usize) {
    (Array2::zeros((n_fragments, 2 * HALF_WIDTH + 1)), HALF_WIDTH)
}

#[test]
fn test_tail_probability_is_the_binomial_tail_for_equal_chances() {
    // Given: three fragments with a chance rate of one half
    let chance = [0.5; 3];

    // When: the probability of at least 0, 2 and 3 hits is calculated
    let at_least_0 = tail_probability(&chance, 0);
    let at_least_2 = tail_probability(&chance, 2);
    let at_least_3 = tail_probability(&chance, 3);

    // Then: the probabilities are those of the binomial distribution
    assert!((at_least_0 - 1.0).abs() < 1e-12);
    assert!((at_least_2 - 0.5).abs() < 1e-12);
    assert!((at_least_3 - 0.125).abs() < 1e-12);
}

#[test]
fn test_apex_hits_on_quiet_traces_are_stronger_evidence_than_on_busy_traces() {
    // Given: 4 of 6 fragments with signal in the apex cycle, on traces without and with signal in every flank cycle
    let (mut quiet_xic, apex) = empty_xic(6);
    for i in 0..4 {
        quiet_xic[[i, apex]] = 100.0;
    }
    let mut busy_xic = quiet_xic.clone();
    for i in 0..6 {
        for cycle in (0..2 * HALF_WIDTH + 1).filter(|c| c.abs_diff(apex) >= FLANK_MIN_DISTANCE) {
            busy_xic[[i, cycle]] = 100.0;
        }
    }
    let library = [1.0f32; 6];

    // When: the features of the two candidates are calculated
    let quiet = calculate_apex_coincidence_features(&quiet_xic, apex, &library);
    let busy = calculate_apex_coincidence_features(&busy_xic, apex, &library);

    // Then: only the quiet traces give evidence
    assert!(quiet.apex_coincidence > 4.0);
    assert!(busy.apex_coincidence < 0.1);
    assert!(quiet.apex_lib_excess > 0.6);
    assert!(busy.apex_lib_excess < 0.0);
    assert!(quiet.flank_hit_rate < 0.05);
    assert!(busy.flank_hit_rate > 0.95);
}

#[test]
fn test_apex_lib_excess_weights_the_fragments_by_library_intensity() {
    // Given: the two fragments of highest library intensity with signal in the apex cycle only
    let (mut xic, apex) = empty_xic(4);
    xic[[0, apex]] = 1.0;
    xic[[1, apex]] = 1.0;
    let library = [4.0f32, 3.0, 2.0, 1.0];

    // When: the features are calculated
    let features = calculate_apex_coincidence_features(&xic, apex, &library);

    // Then: the excess is the library share of the two fragments minus the share that chance predicts
    let chance = CHANCE_PSEUDO_HITS / (16.0 + 2.0 * CHANCE_PSEUDO_HITS);
    assert!((features.apex_lib_excess as f64 - (0.7 - chance)).abs() < 1e-6);
    assert!((features.flank_hit_rate as f64 - chance).abs() < 1e-6);
}

#[test]
fn test_an_apex_in_the_first_cycle_of_the_run_gives_finite_features() {
    // Given: XICs without signal that start at the apex
    let (cycle_start, cycle_stop) = cycle_range(0, 100);
    let xic = Array2::<f32>::zeros((3, cycle_stop - cycle_start));

    // When: the features are calculated
    let features = calculate_apex_coincidence_features(&xic, 0, &[1.0, 1.0, 1.0]);

    // Then: no hits give no evidence, and every feature is finite
    assert_eq!((cycle_start, cycle_stop), (0, HALF_WIDTH + 1));
    assert!(features.apex_coincidence.abs() < 1e-6);
    assert!(features.values().iter().all(|value| value.is_finite()));
}

#[test]
fn test_inputs_that_do_not_match_give_the_default() {
    // Given: XICs of two fragments
    let (xic, apex) = empty_xic(2);

    // When: the library intensities have a different length, or the apex is outside the XICs
    let wrong_length = calculate_apex_coincidence_features(&xic, apex, &[1.0]);
    let apex_outside = calculate_apex_coincidence_features(&xic, 2 * HALF_WIDTH + 1, &[1.0, 1.0]);

    // Then: the features are the default
    assert_eq!(wrong_length, ApexCoincidenceFeatures::default());
    assert_eq!(apex_outside, ApexCoincidenceFeatures::default());
}
