use super::{filter_precursor, median, precursor_blocks};

#[test]
fn test_median_is_that_of_numpy() {
    assert_eq!(median(&mut [0.9, 0.1, 0.5]), 0.5);
    assert_eq!(median(&mut [1.0, 0.0, 0.5, 0.25]), 0.375);
    assert_eq!(median(&mut []), 0.0);
}

#[test]
fn test_filter_precursor_keeps_the_well_correlated_fragments() {
    // Given: the fragment without an intensity does not count for the median 0.8
    let mut intensity = [10.0, 20.0, 30.0, 0.0];
    let correlation = [0.9, 0.8, 0.3, 0.1];

    // When
    let use_for_ms2 = filter_precursor(&mut intensity, &correlation, 0.5, 0.75);

    // Then
    assert!(use_for_ms2);
    assert_eq!(intensity, [10.0, 20.0, 0.0, 0.0]);
}

#[test]
fn test_filter_precursor_rejects_a_low_median_and_no_signal() {
    assert!(!filter_precursor(&mut [1.0, 1.0], &[0.5, 0.5], 0.5, 0.75));
    assert!(!filter_precursor(&mut [0.0, 0.0], &[0.9, 0.9], 0.5, 0.75));
}

#[test]
fn test_precursor_blocks_are_the_rows_of_each_precursor() {
    // Given: a table of 4 rows and 2 types, row 1 has no precursor
    let mut table = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];

    // When
    let blocks = precursor_blocks(&mut table, &[0, 2], &[1, 4], 2).unwrap();

    // Then
    assert_eq!(blocks[0], (0, [0.0, 1.0].as_mut_slice()));
    assert_eq!(blocks[1], (4, [4.0, 5.0, 6.0, 7.0].as_mut_slice()));
}

#[test]
fn test_precursor_blocks_rejects_invalid_rows() {
    let mut table = [0.0; 4];
    for (start, stop) in [
        (vec![0, 0], vec![1, 2]),
        (vec![0], vec![5]),
        (vec![2], vec![1]),
    ] {
        assert!(precursor_blocks(&mut table, &start, &stop, 1).is_err());
    }
}
