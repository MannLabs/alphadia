//! How crowded the apex scan of a candidate is with other candidates.
//!
//! The apex scan of a candidate is the MS2 signal of its window group (`crate::window_groups`) in its apex cycle,
//! the same place in which the window-share block compares candidates. A scan with many peaks matches the fragments
//! of many library precursors by chance, so false candidates collect in such scans. A candidate in a scan that it
//! shares with few other candidates is thus more likely to be correct.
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
    }
}

/// The apex scan of a candidate: its window group and apex cycle. None outside every isolation window.
fn apex_scan(entry: &WindowShareEntry) -> Option<(u32, u32)> {
    (entry.window_group != NO_WINDOW_GROUP).then_some((entry.window_group, entry.apex_cycle))
}

/// The scan-context features of each candidate, in the order of `entries`.
pub fn scan_context_features(entries: &[WindowShareEntry]) -> Vec<ScanContextFeatures> {
    let mut candidates_per_scan: HashMap<(u32, u32), u32> = HashMap::new();
    for scan in entries.iter().filter_map(apex_scan) {
        *candidates_per_scan.entry(scan).or_insert(0) += 1;
    }
    entries
        .par_iter()
        .map(|entry| match apex_scan(entry) {
            None => ScanContextFeatures::default(),
            Some(scan) => ScanContextFeatures {
                scan_log_candidates: (candidates_per_scan[&scan] as f32).log10(),
            },
        })
        .collect()
}

/// The cross-candidate step of the block: counts the candidates of each apex scan and sets the whole block.
/// `features` and `inputs` are in the same candidate order.
pub fn set_cross_candidate_fields(
    features: &mut [CandidateFeature],
    inputs: &[CrossCandidateInput],
) {
    let entries: Vec<WindowShareEntry> = inputs.iter().map(|input| input.window_share).collect();
    for (feature, block) in features.iter_mut().zip(scan_context_features(&entries)) {
        feature.scan_context = Some(block);
    }
}

#[cfg(test)]
mod tests;
