use numpy::ndarray::Array2;

use super::{correlation, cosines, longest_run, summed};

#[test]
fn test_longest_run_counts_the_longest_stretch() {
    assert_eq!(
        longest_run(&[true, true, false, true, true, true, false]),
        3.0
    );
    assert_eq!(longest_run(&[false, false]), 0.0);
}

#[test]
fn test_correlation_of_a_constant_trace_is_zero() {
    assert_eq!(correlation(&[1.0, 1.0, 1.0], &[1.0, 2.0, 3.0]), 0.0);
    assert!((correlation(&[1.0, 2.0, 3.0], &[2.0, 4.0, 6.0]) - 1.0).abs() < 1e-6);
}

#[test]
fn test_summed_adds_the_neighbours_and_stops_at_the_ends() {
    let trace = [1.0, 2.0, 3.0, 4.0];
    assert_eq!(summed(&trace, 0), 3.0);
    assert_eq!(summed(&trace, 2), 9.0);
    assert_eq!(summed(&trace, 3), 7.0);
}

#[test]
fn test_cosine_is_one_where_the_observed_pattern_is_the_library_pattern() {
    // Given: two fragments with library intensities 4 and 1, observed in that ratio around cycle 5 only
    let mut xic = Array2::<f32>::zeros((2, 11));
    xic[[0, 5]] = 40.0;
    xic[[1, 5]] = 10.0;

    // When: the cosines are calculated
    let result = cosines(&xic, &[4.0, 1.0], 5.0);

    // Then: the cosine is 1 at and next to the apex, 0 without signal
    assert!((result.cosine[5] - 1.0).abs() < 1e-6);
    assert!((result.cosine[4] - 1.0).abs() < 1e-6);
    assert_eq!(result.cosine[0], 0.0);
    assert_eq!(result.observed[5], 50.0);
}
