use super::*;

fn candidate_in(window_group: u32, apex_cycle: u32) -> WindowShareEntry {
    WindowShareEntry {
        window_group,
        apex_cycle,
        frac: 0.0,
    }
}

#[test]
fn test_scan_log_candidates_counts_the_candidates_with_the_same_apex_scan() {
    // Given: ten candidates in one scan and one candidate in a different cycle of the same window group
    let mut entries = vec![candidate_in(3, 50); 10];
    entries.push(candidate_in(3, 51));

    // When: the features are calculated
    let features = scan_context_features(&entries);

    // Then: each candidate gets the log10 of the number of candidates in its scan
    assert_eq!(features[0].scan_log_candidates, 1.0);
    assert_eq!(features[10].scan_log_candidates, 0.0);
}

#[test]
fn test_the_same_cycle_of_two_window_groups_is_two_scans() {
    // Given: two candidates in the same cycle, in different window groups
    let entries = [candidate_in(1, 7), candidate_in(2, 7)];

    // When: the features are calculated
    let features = scan_context_features(&entries);

    // Then: each candidate is alone in its scan
    assert_eq!(features[0].scan_log_candidates, 0.0);
    assert_eq!(features[1].scan_log_candidates, 0.0);
}

#[test]
fn test_a_candidate_outside_every_window_is_not_counted() {
    // Given: two candidates outside every isolation window in the same cycle, and one in a window
    let entries = [
        candidate_in(NO_WINDOW_GROUP, 7),
        candidate_in(NO_WINDOW_GROUP, 7),
        candidate_in(1, 7),
    ];

    // When: the features are calculated
    let features = scan_context_features(&entries);

    // Then: the candidates outside every window get 0, and they do not count for the candidate in the window
    assert_eq!(features[0], ScanContextFeatures::default());
    assert_eq!(features[1], ScanContextFeatures::default());
    assert_eq!(features[2].scan_log_candidates, 0.0);
}
