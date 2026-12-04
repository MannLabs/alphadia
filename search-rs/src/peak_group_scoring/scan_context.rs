//! How crowded the apex scan of a candidate is with other candidates, and how many of them match the same peaks.
//!
//! The apex scan of a candidate is the MS2 signal of its window group (`crate::window_groups`) in its apex cycle,
//! the same place in which the window-share block compares candidates. A scan with many peaks matches the fragments
//! of many library precursors by chance, so false candidates collect in such scans. A candidate in a scan that it
//! shares with few other candidates is thus more likely to be correct.
//!
//! The peaks that a false candidate matches are the common ones, which also match many other library precursors.
//! Most fragments of a correct candidate match peaks that no other candidate matches.
//!
//! The features need all scored candidates, so they are set after the per-candidate scoring. They count targets and
//! decoys alike and use no labels.

use std::collections::HashMap;

use rayon::prelude::*;

use crate::peak_group_scoring::cross_candidate::CrossCandidateInput;
use crate::peak_group_scoring::feature_block::feature_block;
use crate::peak_group_scoring::features::CandidateFeature;
use crate::peak_group_scoring::window_share::WindowShareEntry;
use crate::window_groups::NO_WINDOW_GROUP;

feature_block! {
    /// The scan-context features of one candidate. They are 0 for a candidate outside every isolation window.
    pub struct ScanContextFeatures {
        /// log10 of the number of scored candidates with the same apex scan
        pub scan_log_candidates: f32,
        /// sum over the matched peaks of 1 / number of scored candidates that match the peak. A peak that many
        /// candidates match is weak evidence for each of them.
        pub claim_rarity: f32,
    }
}

/// One peak: the index of its quadrupole observation, its m/z index and its cycle.
pub type Peak = (usize, usize, usize);

/// The apex scan of a candidate: its window group and apex cycle. None outside every isolation window.
fn apex_scan(entry: &WindowShareEntry) -> Option<(u32, u32)> {
    (entry.window_group != NO_WINDOW_GROUP).then_some((entry.window_group, entry.apex_cycle))
}

/// The scan-context features of each candidate, in the order of `inputs`.
pub fn scan_context_features(inputs: &[CrossCandidateInput]) -> Vec<ScanContextFeatures> {
    let mut candidates_per_scan: HashMap<(u32, u32), u32> = HashMap::new();
    let mut candidates_per_peak: HashMap<Peak, u32> = HashMap::new();
    for input in inputs {
        if let Some(scan) = apex_scan(&input.window_share) {
            *candidates_per_scan.entry(scan).or_insert(0) += 1;
        }
        for &peak in &input.matched_peaks {
            *candidates_per_peak.entry(peak).or_insert(0) += 1;
        }
    }
    inputs
        .par_iter()
        .map(|input| match apex_scan(&input.window_share) {
            None => ScanContextFeatures::default(),
            Some(scan) => ScanContextFeatures {
                scan_log_candidates: (candidates_per_scan[&scan] as f32).log10(),
                claim_rarity: input
                    .matched_peaks
                    .iter()
                    .map(|peak| 1.0 / candidates_per_peak[peak] as f32)
                    .sum(),
            },
        })
        .collect()
}

/// The cross-candidate step of the block: counts the candidates of each apex scan and peak, and sets the whole block.
/// `features` and `inputs` are in the same candidate order.
pub fn set_cross_candidate_fields(
    features: &mut [CandidateFeature],
    inputs: &[CrossCandidateInput],
) {
    for (feature, block) in features.iter_mut().zip(scan_context_features(inputs)) {
        feature.scan_context = Some(block);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Quadrupole observation of the peaks of `candidate`
    const OBSERVATION: usize = 0;

    /// A candidate in the apex scan (`window_group`, `apex_cycle`) whose fragments match the peaks at `matched_mz_idxs`
    fn candidate(
        window_group: u32,
        apex_cycle: u32,
        matched_mz_idxs: &[usize],
    ) -> CrossCandidateInput {
        CrossCandidateInput {
            window_share: WindowShareEntry {
                window_group,
                apex_cycle,
                frac: 0.0,
            },
            matched_peaks: matched_mz_idxs
                .iter()
                .map(|&mz_idx| (OBSERVATION, mz_idx, apex_cycle as usize))
                .collect(),
            ..Default::default()
        }
    }

    #[test]
    fn test_scan_log_candidates_counts_the_candidates_with_the_same_apex_scan() {
        // Given: ten candidates in one scan and one candidate in a different cycle of the same window group
        let mut inputs: Vec<_> = (0..10).map(|_| candidate(3, 50, &[])).collect();
        inputs.push(candidate(3, 51, &[]));

        // When: the features are calculated
        let features = scan_context_features(&inputs);

        // Then: each candidate gets the log10 of the number of candidates in its scan
        assert_eq!(features[0].scan_log_candidates, 1.0);
        assert_eq!(features[10].scan_log_candidates, 0.0);
    }

    #[test]
    fn test_the_same_cycle_of_two_window_groups_is_two_scans() {
        // Given: two candidates in the same cycle, in different window groups
        let inputs = [candidate(1, 7, &[]), candidate(2, 7, &[])];

        // When: the features are calculated
        let features = scan_context_features(&inputs);

        // Then: each candidate is alone in its scan
        assert_eq!(features[0].scan_log_candidates, 0.0);
        assert_eq!(features[1].scan_log_candidates, 0.0);
    }

    #[test]
    fn test_a_candidate_outside_every_window_is_not_counted() {
        // Given: two candidates outside every isolation window in the same cycle, and one in a window
        let inputs = [
            candidate(NO_WINDOW_GROUP, 7, &[]),
            candidate(NO_WINDOW_GROUP, 7, &[]),
            candidate(1, 7, &[]),
        ];

        // When: the features are calculated
        let features = scan_context_features(&inputs);

        // Then: the candidates outside every window get 0, and they do not count for the candidate in the window
        assert_eq!(features[0], ScanContextFeatures::default());
        assert_eq!(features[1], ScanContextFeatures::default());
        assert_eq!(features[2].scan_log_candidates, 0.0);
    }

    #[test]
    fn test_claim_rarity_divides_each_matched_peak_among_the_candidates_that_match_it() {
        // Given: one candidate with four peaks of its own, and four candidates that all match the same two peaks
        let mut inputs: Vec<_> = (0..4).map(|_| candidate(1, 5, &[50, 60])).collect();
        inputs.push(candidate(1, 5, &[10, 20, 30, 40]));

        // When: the features are calculated
        let features = scan_context_features(&inputs);

        // Then: a peak of one candidate counts 1, and a peak of four candidates counts a quarter
        assert_eq!(features[0].claim_rarity, 0.5);
        assert_eq!(features[4].claim_rarity, 4.0);
    }

    #[test]
    fn test_the_same_m_z_in_two_cycles_is_two_peaks() {
        // Given: two candidates that match the same m/z index in different cycles
        let inputs = [candidate(1, 5, &[10]), candidate(1, 6, &[10])];

        // When: the features are calculated
        let features = scan_context_features(&inputs);

        // Then: no candidate shares its peak
        assert_eq!(features[0].claim_rarity, 1.0);
        assert_eq!(features[1].claim_rarity, 1.0);
    }

    #[test]
    fn test_a_candidate_without_matched_peaks_has_no_claim_rarity() {
        // Given: a candidate without signal in its apex scan
        let inputs = [candidate(1, 5, &[])];

        // When: the features are calculated
        let features = scan_context_features(&inputs);

        // Then: the claim rarity is 0
        assert_eq!(features[0].claim_rarity, 0.0);
    }
}
