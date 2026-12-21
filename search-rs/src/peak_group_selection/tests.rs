use super::algorithm::{
    add_rt_log_prior, apex_hits, best_window_score, candidate_cycle_limits, find_local_maxima,
    separate_peaks, student_t_log_prior,
};
use super::parameters::SelectionParameters;
use super::score_model::PeakMeasures;
use crate::kernel::GaussianKernel;
use crate::traits::MobilityBinnedXics;
use numpy::ndarray::Array3;
use numpy::ndarray::{arr1, Array2};
use pyo3::types::{PyDict, PyDictMethods};
use pyo3::Python;

#[test]
fn test_find_local_maxima_multiple_peaks() {
    // Local maxima at indices 2, 4 and 8
    let array = arr1(&[1.0, 2.0, 3.0, 2.0, 5.0, 3.0, 2.0, 4.0, 7.0, 5.0, 3.0, 2.0]);
    let offset = 10;
    let (indices, values) = find_local_maxima(&array, offset);

    assert_eq!(indices, vec![18, 14, 12]);
    assert_eq!(values, vec![7.0, 5.0, 3.0]);
}

#[test]
fn test_find_local_maxima_narrow_peak_with_noisy_shoulders() {
    // A one-cycle peak whose points two cycles away are higher than the direct neighbours.
    let array = arr1(&[0.0, 1.0, 0.5, 4.0, 0.6, 1.0, 0.0]);
    let (indices, values) = find_local_maxima(&array, 0);

    assert_eq!(indices, vec![3, 1, 5]);
    assert_eq!(values, vec![4.0, 1.0, 1.0]);
}

#[test]
fn test_find_local_maxima_no_peaks() {
    let array = arr1(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
    let (indices, values) = find_local_maxima(&array, 0);

    assert!(indices.is_empty());
    assert!(values.is_empty());
}

#[test]
fn test_find_local_maxima_too_few_points() {
    let array = arr1(&[1.0, 2.0]);
    let (indices, values) = find_local_maxima(&array, 0);

    assert!(indices.is_empty());
    assert!(values.is_empty());
}

#[test]
fn test_find_local_maxima_edges_are_not_maxima() {
    let array = arr1(&[5.0, 1.0, 2.0, 1.0, 5.0]);
    let (indices, values) = find_local_maxima(&array, 0);

    assert_eq!(indices, vec![2]);
    assert_eq!(values, vec![2.0]);
}

#[test]
fn test_find_local_maxima_flat_regions() {
    let array = arr1(&[1.0, 2.0, 5.0, 5.0, 5.0, 2.0, 1.0]);
    let (indices, values) = find_local_maxima(&array, 0);

    assert!(indices.is_empty());
    assert!(values.is_empty());
}

#[test]
fn test_parameter_defaults() {
    let params = SelectionParameters::new();

    // Verify all default values
    assert_eq!(params.fwhm_rt, 3.0);
    assert_eq!(params.kernel_size, 20);
    assert_eq!(params.peak_length, 5);
    assert_eq!(params.mass_tolerance, 7.0);
    assert_eq!(params.rt_tolerance, 200.0);
    assert_eq!(params.candidate_count, 3);
}

#[test]
fn test_parameter_internal_modification() {
    let mut params = SelectionParameters::new();

    // Test that we can still modify parameters internally in Rust
    // (This is for internal Rust usage, not Python)
    params.fwhm_rt = 5.0;
    params.kernel_size = 30;
    params.peak_length = 8;
    params.mass_tolerance = 12.0;
    params.rt_tolerance = 300.0;
    params.candidate_count = 4;

    assert_eq!(params.fwhm_rt, 5.0);
    assert_eq!(params.kernel_size, 30);
    assert_eq!(params.peak_length, 8);
    assert_eq!(params.mass_tolerance, 12.0);
    assert_eq!(params.rt_tolerance, 300.0);
    assert_eq!(params.candidate_count, 4);
}

#[test]
fn test_update_method_partial() {
    pyo3::Python::initialize();
    Python::attach(|py| {
        let mut params = SelectionParameters::new();

        // Update only one parameter
        let dict = PyDict::new(py);
        dict.set_item("rt_tolerance", 150.0).unwrap();

        params.update(&dict).unwrap();

        // Verify only the updated parameter changed
        assert_eq!(params.rt_tolerance, 150.0);
    });
}

#[test]
fn test_candidate_cycle_limits_apex_near_run_start() {
    assert_eq!(candidate_cycle_limits(2, 5, 100), (0, 8));
}

#[test]
fn test_candidate_cycle_limits_apex_near_run_end() {
    assert_eq!(candidate_cycle_limits(97, 5, 100), (92, 100));
}

#[test]
fn test_candidate_cycle_limits_interior() {
    assert_eq!(candidate_cycle_limits(50, 5, 100), (45, 56));
}

#[test]
fn test_score_cutoff_defaults_to_off_and_can_be_unset() {
    // Given: the default parameters without a score cutoff, then with the score cutoff 1.5
    let mut params = SelectionParameters::new();
    assert_eq!(params.score_cutoff, None);
    params.score_cutoff = Some(1.5);

    Python::initialize();
    Python::attach(|py| {
        // When: the parameters are updated from a config with the score cutoff None
        let config = PyDict::new(py);
        config.set_item("score_cutoff", py.None()).unwrap();
        params.update(&config).unwrap();

        // Then: the parameters have no score cutoff
        assert_eq!(params.score_cutoff, None);
    });
}

#[test]
fn test_rt_prior_defaults_to_off() {
    let params = SelectionParameters::new();
    assert_eq!(params.rt_prior, None);
}

#[test]
fn test_rt_prior_parameters_update() {
    Python::initialize();
    Python::attach(|py| {
        let mut params = SelectionParameters::new();
        let with_prior = PyDict::new(py);
        with_prior.set_item("rt_prior", (20.0, 5.0)).unwrap();
        params.update(&with_prior).unwrap();
        assert_eq!(params.rt_prior, Some((20.0, 5.0)));

        let without_prior = PyDict::new(py);
        without_prior.set_item("rt_prior", py.None()).unwrap();
        params.update(&without_prior).unwrap();
        assert_eq!(params.rt_prior, None);
    });
}

#[test]
fn test_rt_log_prior_is_zero_at_the_predicted_rt_and_falls_symmetrically() {
    // Cycles every 10 s, predicted RT 50 s, Student-t prior with scale 10 s and 5 degrees of freedom.
    let rt = arr1(&[0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0]);
    let mut score = arr1(&[1.0, 1.0, 1.0, 1.0, 1.0]);
    add_rt_log_prior(&mut score, &rt, 3, 50.0, 10.0, 5.0);

    // Cycles 3..8 are 30, 40, 50, 60, 70 s.
    let at_one_scale = -3.0 * (1.0f32 + 1.0 / 5.0).ln();
    let at_two_scales = -3.0 * (1.0f32 + 4.0 / 5.0).ln();
    let expected = [
        1.0 + at_two_scales,
        1.0 + at_one_scale,
        1.0,
        1.0 + at_one_scale,
        1.0 + at_two_scales,
    ];
    for (value, expected) in score.iter().zip(expected) {
        assert!((value - expected).abs() < 1e-5, "{value} != {expected}");
    }
}

#[test]
fn test_rt_log_prior_moves_the_best_peak_towards_the_predicted_rt() {
    // Two equal peaks at cycles 1 and 5, the predicted RT at cycle 5.
    let rt = arr1(&[0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0]);
    let mut score = arr1(&[0.0, 5.0, 0.0, 0.0, 0.0, 5.0, 0.0]);
    add_rt_log_prior(&mut score, &rt, 0, 50.0, 10.0, 5.0);

    let (indices, _) = find_local_maxima(&score, 0);
    assert_eq!(indices[0], 5);
}

#[test]
fn test_search_keeps_only_candidates_above_the_score_cutoff() {
    use crate::peak_group_scoring::tests::feature_sets::{dia_data, library};

    // Given: the candidates that selection finds without a cutoff
    let (dia_data, library) = (dia_data(), library());
    let all =
        super::algorithm::search_generic(&SelectionParameters::new(), &dia_data, &library, None);
    let best_score = all
        .iter()
        .map(|c| c.score)
        .fold(f32::NEG_INFINITY, f32::max);
    assert!(!all.is_empty());

    // When: the cutoff is the best score, or a value just below the best score
    let search_with_cutoff = |score_cutoff: f32| {
        let mut params = SelectionParameters::new();
        params.score_cutoff = Some(score_cutoff);
        super::algorithm::search_generic(&params, &dia_data, &library, None)
    };
    let at_best = search_with_cutoff(best_score);
    let below_best = search_with_cutoff(best_score - 1e-3 * best_score.abs().max(1.0));

    // Then: a candidate with a score equal to the cutoff is removed. The best candidate above the cutoff keeps rank 0.
    assert!(at_best.is_empty());
    let ranks: Vec<usize> = below_best.iter().map(|c| c.rank).collect();
    assert_eq!(ranks, vec![0]);
}

#[test]
fn test_apex_hits_read_the_traces_around_the_apex() {
    // Given: 4 fragments over 40 cycles; three have signal in the apex cycle 30, one of them also next to it, and
    // the fourth has signal far from the apex only
    let mut fragment_xics = Array2::<f32>::zeros((4, 40));
    fragment_xics[[0, 30]] = 10.0;
    fragment_xics[[1, 30]] = 10.0;
    fragment_xics[[1, 31]] = 5.0;
    fragment_xics[[2, 30]] = 10.0;
    fragment_xics[[3, 5]] = 10.0;
    let library_intensities = [4.0f32, 3.0, 2.0, 1.0];

    // When: the apex hits are read without a calibrated peak width
    let hits = apex_hits(&fragment_xics, 30, &library_intensities, None).unwrap();

    // Then: the measures count the hits at and next to the apex
    let (features, measures) = (hits.features(), hits.measures());
    assert_eq!(measures.apex_fraction, 0.75);
    assert!((measures.apex_lib_share - 0.9).abs() < 1e-6);
    assert_eq!(measures.apex_num_persistent, 1.0);
    assert_eq!(measures.apex_num_near, 3.0);
    assert!(features.apex_coincidence > 2.0);
    // cycle 5 is outside the 10 cycles on each side of the apex, so no trace has signal away from the peak
    assert!(features.flank_hit_rate < 0.05);
}

#[test]
fn test_peak_measures_at_the_first_cycle_are_finite() {
    // Given: an apex in the first cycle of the traces
    let mut fragment_xics = Array2::<f32>::zeros((2, 15));
    fragment_xics[[0, 0]] = 1.0;

    // When: the measures of the peak are calculated
    let hits = apex_hits(&fragment_xics, 0, &[1.0, 1.0], None);
    let measures = PeakMeasures::new(7.0, 0.0, hits.as_ref());

    // Then: every measure is finite
    assert_eq!(hits.unwrap().measures().apex_fraction, 0.5);
    assert!(measures.values().iter().all(|value| value.is_finite()));
}

#[test]
fn test_search_with_too_few_high_confidence_precursors_keeps_the_dot_product_cutoff() {
    use crate::peak_group_scoring::tests::feature_sets::{dia_data, library};

    // Given: a library that is too small for a score model, and a cutoff just below the best score
    let (dia_data, library) = (dia_data(), library());
    let all =
        super::algorithm::search_generic(&SelectionParameters::new(), &dia_data, &library, None);
    let best = all
        .iter()
        .max_by(|a, b| a.score.total_cmp(&b.score))
        .unwrap();
    let mut params = SelectionParameters::new();
    params.score_cutoff = Some(best.score - 1e-3 * best.score.abs().max(1.0));

    // When: the search gets a high-confidence precursor
    let selected =
        super::algorithm::search_generic(&params, &dia_data, &library, Some(&[best.precursor_idx]));

    // Then: the candidates above the cutoff are kept, as without high-confidence precursors
    let keys: Vec<(usize, usize, f32)> = selected
        .iter()
        .map(|c| (c.precursor_idx, c.rank, c.score))
        .collect();
    assert_eq!(keys, vec![(best.precursor_idx, best.rank, best.score)]);
}

/// The maxima of `score` that are separate peaks, as indices into `score`.
fn separate_peaks_of(score: &[f32], min_prominence: f32, count: usize) -> Vec<usize> {
    let score = arr1(score);
    let (maxima_indices, _) = find_local_maxima(&score, 0);
    separate_peaks(&score, &maxima_indices, 0, min_prominence, count)
}

#[test]
fn test_separate_peaks_drops_a_ripple_on_the_tail_of_a_peak() {
    // Given: a peak at index 2 with a slowly falling tail, and a small maximum on the tail at index 6
    let score = [1.0, 20.0, 30.0, 24.0, 21.0, 19.0, 19.5, 18.0, 16.0, 1.0];

    // When: the separate peaks are selected with a prominence of 2
    let peaks = separate_peaks_of(&score, 2.0, 3);

    // Then: the maximum on the tail is not a peak, because the score falls only 0.5 below it towards the peak
    assert_eq!(peaks, vec![2]);
}

#[test]
fn test_separate_peaks_keeps_a_second_peak_after_a_valley() {
    // Given: a peak at index 2 and a lower peak at index 7, with a deep valley between them
    let score = [1.0, 20.0, 30.0, 12.0, 3.0, 4.0, 15.0, 22.0, 10.0, 1.0];

    // When: the separate peaks are selected with a prominence of 2
    let peaks = separate_peaks_of(&score, 2.0, 3);

    // Then: both peaks are candidates, the better one first
    assert_eq!(peaks, vec![2, 7]);
}

#[test]
fn test_separate_peaks_compares_with_every_better_peak() {
    // Given: two separate peaks at index 1 and 9, and a small maximum at index 7 on the rising side of the second
    let score = [1.0, 30.0, 2.0, 1.0, 2.0, 10.0, 17.0, 17.5, 17.0, 25.0, 1.0];

    // When: the separate peaks are selected with a prominence of 2
    let peaks = separate_peaks_of(&score, 2.0, 3);

    // Then: the small maximum has a valley towards the first peak but not towards the second, so it is no peak
    assert_eq!(peaks, vec![1, 9]);
}

#[test]
fn test_separate_peaks_without_prominence_keeps_the_best_maxima() {
    // Given: a peak with a small maximum on its tail
    let score = [1.0, 20.0, 30.0, 24.0, 21.0, 19.0, 19.5, 18.0, 16.0, 1.0];

    // When: the separate peaks are selected with a prominence of 0 and a count of 2
    let peaks = separate_peaks_of(&score, 0.0, 2);

    // Then: the two best local maxima are the result
    assert_eq!(peaks, vec![2, 6]);
}

#[test]
fn test_separate_peaks_stops_at_the_count() {
    // Given: three separate peaks
    let score = [1.0, 30.0, 1.0, 20.0, 1.0, 10.0, 1.0];

    // When: the separate peaks are selected with a count of 2
    let peaks = separate_peaks_of(&score, 2.0, 2);

    // Then: the two best peaks are the result
    assert_eq!(peaks, vec![1, 3]);
}

#[test]
fn test_min_prominence_default_and_update() {
    pyo3::Python::initialize();
    Python::attach(|py| {
        // Given: the default parameters
        let mut params = SelectionParameters::new();
        assert_eq!(params.min_prominence, 2.0);

        // When: the prominence is updated
        let dict = PyDict::new(py);
        dict.set_item("min_prominence", 0.0).unwrap();
        params.update(&dict).unwrap();

        // Then: the parameter has the new value
        assert_eq!(params.min_prominence, 0.0);
    });
}

/// Three mobility bins of one scan each, with one fragment over 9 cycles and a peak at cycle 4 in bin 2.
fn binned_with_a_peak_in_the_last_bin() -> MobilityBinnedXics {
    let mut xics = Array3::<f32>::zeros((3, 1, 9));
    for (cycle, intensity) in [(3, 50.0), (4, 100.0), (5, 50.0)] {
        xics[[2, 0, cycle]] = intensity;
    }
    MobilityBinnedXics {
        xics,
        scans: vec![0..1, 1..2, 2..3],
    }
}

#[test]
fn test_best_window_score_takes_the_window_of_the_peak() {
    // Given a peak in the last of three mobility bins
    let binned = binned_with_a_peak_in_the_last_bin();
    let kernel = GaussianKernel::new(1.0, 1.0, 5, 1.0);

    // When every cycle is scored in its best window of two bins
    let (score, windows) = best_window_score(&kernel, &binned, &[1.0], |_| 0.0);

    // Then the apex scores in the window that holds the peak
    assert_eq!(score.len(), 9);
    assert_eq!(windows[4], 1..3);
}

#[test]
fn test_best_window_score_adds_the_prior_of_the_window() {
    // Given a peak in the last bin, and a prior that rules out the window holding it
    let binned = binned_with_a_peak_in_the_last_bin();
    let kernel = GaussianKernel::new(1.0, 1.0, 5, 1.0);
    let prior = |bins: &std::ops::Range<usize>| if bins.end == 3 { -1000.0 } else { 0.0 };

    // When every cycle is scored in its best window
    let (_, windows) = best_window_score(&kernel, &binned, &[1.0], prior);

    // Then the apex scores in the other window
    assert_eq!(windows[4], 0..2);
}

#[test]
fn test_best_window_score_without_bins_is_empty() {
    // Given no mobility bins, as for a library mobility outside the scans of the run
    let binned = MobilityBinnedXics {
        xics: Array3::zeros((0, 1, 9)),
        scans: Vec::new(),
    };
    let kernel = GaussianKernel::new(1.0, 1.0, 5, 1.0);

    // When the cycles are scored
    let (score, windows) = best_window_score(&kernel, &binned, &[1.0], |_| 0.0);

    // Then there is no score to find a peak in
    assert!(score.is_empty());
    assert!(windows.is_empty());
}

#[test]
fn test_student_t_log_prior_is_zero_at_the_prediction_and_falls_away_from_it() {
    // Given: a prior of scale 0.02 and 4 degrees of freedom
    let prior = |deviation: f32| student_t_log_prior(deviation, 0.02, 4.0);

    // When: the prior is evaluated at the prediction and at deviations of 0.02 and 0.04
    let (at_prediction, near, near_below, far) =
        (prior(0.0), prior(0.02), prior(-0.02), prior(0.04));

    // Then: it is zero at the prediction, and falls with the deviation on both sides
    assert_eq!(at_prediction, 0.0);
    assert!(far < near && near < 0.0);
    assert_eq!(near_below, near);
}
