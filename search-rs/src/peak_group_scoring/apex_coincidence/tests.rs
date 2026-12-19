use numpy::ndarray::Array2;

use super::*;
use crate::peak_group_scoring::feature_block::FeatureBlock;
use crate::peak_group_scoring::flank::*;

/// The features of the XICs `xic` with the apex at column `apex`
fn features(
    xic: &Array2<f32>,
    apex: usize,
    library: &[f32],
    flank_min_distance: usize,
) -> ApexCoincidenceFeatures {
    calculate_apex_coincidence_features(
        &ContextXic::new(xic.clone(), apex, flank_min_distance),
        library,
    )
}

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
    let quiet = features(&quiet_xic, apex, &library, FLANK_MIN_DISTANCE);
    let busy = features(&busy_xic, apex, &library, FLANK_MIN_DISTANCE);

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
    let features = features(&xic, apex, &library, FLANK_MIN_DISTANCE);

    // Then: the excess is the library share of the two fragments minus the share that chance predicts
    let chance = CHANCE_PSEUDO_HITS / (16.0 + 2.0 * CHANCE_PSEUDO_HITS);
    assert!((features.apex_lib_excess as f64 - (0.7 - chance)).abs() < 1e-6);
    assert!((features.flank_hit_rate as f64 - chance).abs() < 1e-6);
}

#[test]
fn test_an_apex_in_the_first_cycle_of_the_run_gives_finite_features() {
    // Given: XICs without signal that start at the apex
    let window = ContextWindow::around(0, None, 100);
    let xic = Array2::<f32>::zeros((3, window.stop - window.start));

    // When: the features are calculated
    let features = features(&xic, 0, &[1.0, 1.0, 1.0], FLANK_MIN_DISTANCE);

    // Then: no hits give no evidence, and every feature is finite
    assert_eq!((window.start, window.stop), (0, HALF_WIDTH + 1));
    assert!(features.apex_coincidence.abs() < 1e-6);
    assert!(features.values().iter().all(|value| value.is_finite()));
}

#[test]
fn test_inputs_that_do_not_match_give_the_default() {
    // Given: XICs of two fragments
    let (xic, apex) = empty_xic(2);

    // When: the library intensities have a different length, or the apex is outside the XICs
    let wrong_length = features(&xic, apex, &[1.0], FLANK_MIN_DISTANCE);
    let apex_outside = features(&xic, 2 * HALF_WIDTH + 1, &[1.0, 1.0], FLANK_MIN_DISTANCE);

    // Then: the features are the default
    assert_eq!(wrong_length, ApexCoincidenceFeatures::default());
    assert_eq!(apex_outside, ApexCoincidenceFeatures::default());
}

#[test]
fn test_widths_without_a_positive_peak_width_are_the_fixed_widths() {
    // Given: no peak width, and peak widths that are not positive
    let inputs = [
        (None, 1.0),
        (None, 0.0),
        (Some(0.0), 1.0),
        (Some(-2.0), 1.0),
    ];

    for (fwhm_rt, cycle_time) in inputs {
        // When: the widths are calculated
        let fwhm_cycles = fwhm_cycles(fwhm_rt, cycle_time);

        // Then: they are the fixed widths
        assert_eq!(
            fwhm_cycles, None,
            "{fwhm_rt:?} s at {cycle_time} s per cycle"
        );
        assert_eq!(half_width(fwhm_cycles), HALF_WIDTH);
        assert_eq!(flank_min_distance(fwhm_cycles), FLANK_MIN_DISTANCE);
    }
}

#[test]
fn test_widths_follow_the_peak_width_in_cycles() {
    // Given: a peak of 2.5 cycles, a peak twice as wide, and a peak of a fraction of a cycle
    let cycle_time = 2.0;
    let widths = |fwhm_rt: f32| {
        let fwhm_cycles = fwhm_cycles(Some(fwhm_rt), cycle_time);
        (half_width(fwhm_cycles), flank_min_distance(fwhm_cycles))
    };

    // When / Then: the typical peak gets the fixed widths, the wide peak twice them, and the narrow peak keeps one
    // flank cycle on each side
    assert_eq!(widths(5.0), (HALF_WIDTH, FLANK_MIN_DISTANCE));
    assert_eq!(widths(10.0), (2 * HALF_WIDTH, 2 * FLANK_MIN_DISTANCE));
    assert_eq!(widths(0.2), (1, 1));
}

#[test]
#[should_panic(expected = "cycles at a cycle time of")]
fn test_a_peak_width_that_gives_infinite_cycles_panics() {
    // Given: a peak width and a run with a cycle time of 0
    let (fwhm_rt, cycle_time) = (Some(5.0), 0.0);

    // When / Then: the width in cycles is infinite, which panics
    fwhm_cycles(fwhm_rt, cycle_time);
}

#[test]
fn test_context_window_of_a_very_wide_peak_is_the_whole_run() {
    // Given: a peak width that gives a half width near the largest usize
    let fwhm_cycles = Some(1e30);

    // When: the context window is calculated around a cycle in the middle of the run
    let window = ContextWindow::around(50, fwhm_cycles, 100);

    // Then: the window is the whole run, without an overflow
    assert_eq!((window.start, window.stop), (0, 100));
}

#[test]
fn test_wider_flank_distance_leaves_out_the_tail_of_a_wide_peak() {
    // Given: a peak with signal in the apex and the three cycles on each side of it on all fragments, and one fragment with signal
    // in the apex only
    let (mut xic, apex) = empty_xic(4);
    for i in 0..3 {
        for cycle in apex - 3..=apex + 3 {
            xic[[i, cycle]] = 100.0;
        }
    }
    xic[[3, apex]] = 100.0;
    let library = [1.0f32; 4];

    // When: the chance rates are taken from 3 and from 4 cycles away
    let near = features(&xic, apex, &library, 3);
    let far = features(&xic, apex, &library, 4);

    // Then: with the flank beyond the peak, the peak's own tail does not count as chance
    assert!(far.flank_hit_rate < near.flank_hit_rate);
    assert!(far.apex_coincidence > near.apex_coincidence);
}

#[test]
fn test_apex_hit_measures_count_the_hits_at_and_next_to_the_apex() {
    // Given: fragment 0 with signal at the apex only, fragment 1 at the apex and next to it, fragment 2 next to it only
    let (mut xic, apex) = empty_xic(4);
    xic[[0, apex]] = 1.0;
    xic[[1, apex]] = 1.0;
    xic[[1, apex + 1]] = 1.0;
    xic[[2, apex - 1]] = 1.0;
    let library = [4.0f32, 3.0, 2.0, 1.0];

    // When: the apex hits are measured
    let hits = ApexHits::new(
        &ContextXic::new(xic.clone(), apex, FLANK_MIN_DISTANCE),
        &library,
    )
    .unwrap();
    let measures = hits.measures();

    // Then: two of four fragments with 70 % of the library intensity are at the apex, one persists, three are near
    assert_eq!(measures.apex_fraction, 0.5);
    assert!((measures.apex_lib_share - 0.7).abs() < 1e-6);
    assert_eq!(measures.apex_num_persistent, 1.0);
    assert_eq!(measures.apex_num_near, 3.0);
    let chance = CHANCE_PSEUDO_HITS / (16.0 + 2.0 * CHANCE_PSEUDO_HITS);
    assert!((measures.apex_surprise as f64 - 2.0 * -chance.ln()).abs() < 1e-4);
    assert_eq!(
        hits.features(),
        features(&xic, apex, &library, FLANK_MIN_DISTANCE)
    );
}
