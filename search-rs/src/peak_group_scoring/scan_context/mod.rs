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

/// One peak of one spectrum, packed into 64 bits: quadrupole observation (16 bits), cycle (16 bits) and m/z index
/// (32 bits). It is held for every matched fragment of every candidate, so it is kept small.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Peak(u64);

impl Peak {
    pub fn new(observation: usize, cycle: usize, mz_idx: usize) -> Self {
        let observation =
            u16::try_from(observation).expect("more quadrupole observations than u16 holds");
        let cycle = u16::try_from(cycle).expect("more cycles than u16 holds");
        let mz_idx = u32::try_from(mz_idx).expect("more m/z indices than u32 holds");
        Self(((observation as u64) << 48) | ((cycle as u64) << 32) | mz_idx as u64)
    }
}

/// The distinct peaks of `peaks`. Two fragments of one candidate can match the same peak; the candidate claims it
/// once.
pub fn distinct_peaks(peaks: impl IntoIterator<Item = Peak>) -> Vec<Peak> {
    let mut peaks: Vec<Peak> = peaks.into_iter().collect();
    peaks.sort_unstable();
    peaks.dedup();
    peaks
}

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
mod tests;
