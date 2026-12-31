use super::{filter_precursor, median, precursor_rows, Psms};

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

/// PSMs of AGK in the runs 0, 1 and 2, and of PEK in the run 0.
fn psms() -> Psms {
    Psms {
        run: vec![0, 1, 2, 0],
        precursor_idx: vec![5, 5, 5, 6],
        sequence: ["AGK", "AGK", "AGK", "PEK"].map(String::from).to_vec(),
        mods: vec![String::new(); 4],
        mod_sites: vec![String::new(); 4],
        charge: vec![2; 4],
        proba: vec![0.3, 0.1, 0.2, 0.5],
        rt_library: vec![1.0, 1.0, 1.0, 4.0],
        rt_observed: vec![10.0, 10.0, 10.0, 20.0],
        rt_calibrated: None,
    }
}

#[test]
fn test_select_top_keeps_the_lowest_proba_of_each_modified_sequence() {
    assert_eq!(psms().select_top(2), [1, 2, 3]);

    // Given: another modification is another peptide
    let mut modified = psms();
    modified.mods[0] = "Acetyl@Any_N-term".to_string();
    assert_eq!(modified.select_top(1), [1, 0, 3]);
}

#[test]
fn test_normalize_rt() {
    let mut psms = psms();
    assert_eq!(psms.normalize_rt(&[0, 3]), [0.5, 1.0]);

    // Given: the first PSM elutes 25% later than calibrated, so its library RT becomes 1.25 of 4
    psms.rt_calibrated = Some(vec![8.0, 10.0, 10.0, 20.0]);
    let rt_norm = psms.normalize_rt(&[0, 3]);
    assert_eq!(rt_norm, [0.5 * (1.25 / 4.0) + 0.25, 1.0]);
}

#[test]
fn test_precursor_rows_are_those_of_the_run() {
    let mut psms = psms();
    assert_eq!(
        precursor_rows(&psms, &[1, 0, 3], 0).unwrap(),
        [(5, 1), (6, 2)].into()
    );
    psms.precursor_idx[3] = 5;
    assert!(precursor_rows(&psms, &[1, 0, 3], 0).is_err());
}
