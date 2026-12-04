//! How crowded the apex scan of a candidate is with other candidates, and how many of them match the same peaks.
//!
//! The apex scan of a candidate is the spectrum that isolates its precursor in its apex cycle. A scan with many
//! peaks matches the fragments of many library precursors by chance, so false candidates collect in such scans. A
//! candidate in a scan that it shares with few other candidates is thus more likely to be correct.
//!
//! The peaks that a false candidate matches are the common ones, which also match many other library precursors.
//! Most fragments of a correct candidate match peaks that no other candidate matches.
//!
//! The features need all scored candidates (`ScanContextModel`). The model counts targets and decoys alike and uses
//! no labels.

use std::collections::HashMap;

use rayon::prelude::*;

use crate::peak_group_scoring::cross_candidate::CrossCandidateInput;
use crate::peak_group_scoring::feature_block::feature_block;
use crate::peak_group_scoring::features::CandidateFeature;

feature_block! {
    /// The scan-context features of one candidate. They are 0 for a candidate without an apex scan.
    pub struct ScanContextFeatures {
        /// log10 of the number of scored candidates with the same apex scan
        pub scan_log_candidates: f32,
        /// sum over the matched peaks of 1 / number of scored candidates that match the peak. A peak that many
        /// candidates match is weak evidence for each of them.
        pub claim_rarity: f32,
    }
}

/// What the scan-context model needs of one scored candidate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApexScanEvidence {
    /// the apex scan of the candidate
    pub scan: Scan,
    /// the peak that each fragment with signal in the apex scan matches
    pub matched_peaks: Vec<Peak>,
}

/// One spectrum: the index of the first observation that isolates the precursor, and the cycle.
pub type Scan = (usize, usize);

/// One peak: the index of its observation, its m/z index and its cycle.
pub type Peak = (usize, usize, usize);

/// Label-blind counts over the apex scans of all scored candidates.
pub struct ScanContextModel {
    candidates_per_scan: HashMap<Scan, u32>,
    candidates_per_peak: HashMap<Peak, u32>,
}

impl ScanContextModel {
    /// Fit on the evidence of all scored candidates.
    pub fn fit<'a, I>(evidence: I) -> Self
    where
        I: Iterator<Item = &'a ApexScanEvidence>,
    {
        let mut candidates_per_scan = HashMap::new();
        let mut candidates_per_peak = HashMap::new();
        for candidate in evidence {
            *candidates_per_scan.entry(candidate.scan).or_insert(0) += 1;
            for peak in &candidate.matched_peaks {
                *candidates_per_peak.entry(*peak).or_insert(0) += 1;
            }
        }
        Self {
            candidates_per_scan,
            candidates_per_peak,
        }
    }

    /// The scan-context features of a candidate that was part of the fit.
    pub fn features(&self, evidence: &ApexScanEvidence) -> ScanContextFeatures {
        let count = |counts: &HashMap<_, u32>, key| counts.get(key).copied().unwrap_or(1) as f32;
        ScanContextFeatures {
            scan_log_candidates: count(&self.candidates_per_scan, &evidence.scan).log10(),
            claim_rarity: evidence
                .matched_peaks
                .iter()
                .map(|peak| 1.0 / self.candidates_per_peak.get(peak).copied().unwrap_or(1) as f32)
                .sum(),
        }
    }
}

/// The cross-candidate step of the block: the scan-context model is fitted on the apex scans of targets and decoys
/// alike, and then sets the block of every candidate with an apex scan. `features` and `inputs` are in the same
/// candidate order.
pub fn set_cross_candidate_fields(
    features: &mut [CandidateFeature],
    inputs: &[CrossCandidateInput],
) {
    let model = ScanContextModel::fit(inputs.iter().filter_map(|input| input.apex_scan.as_ref()));
    features
        .par_iter_mut()
        .zip(inputs.par_iter())
        .for_each(|(feature, input)| {
            if let Some(apex_scan) = &input.apex_scan {
                feature.scan_context = Some(model.features(apex_scan));
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A candidate in the scan (`observation`, `cycle`) that matches the peaks at `matched_mz_idxs`
    fn candidate(observation: usize, cycle: usize, matched_mz_idxs: &[usize]) -> ApexScanEvidence {
        ApexScanEvidence {
            scan: (observation, cycle),
            matched_peaks: matched_mz_idxs
                .iter()
                .map(|&mz_idx| (observation, mz_idx, cycle))
                .collect(),
        }
    }

    fn scan(observation: usize, cycle: usize) -> ApexScanEvidence {
        candidate(observation, cycle, &[])
    }

    #[test]
    fn test_scan_log_candidates_counts_the_candidates_with_the_same_apex_scan() {
        // Given: ten candidates in one scan and one candidate in a different scan of the same cycle
        let crowded_scan = scan(3, 50);
        let quiet_scan = scan(4, 50);
        let mut evidence = vec![crowded_scan.clone(); 10];
        evidence.push(quiet_scan.clone());

        // When: the model is fitted on all candidates
        let model = ScanContextModel::fit(evidence.iter());

        // Then: each candidate gets the log10 of the number of candidates in its scan
        assert_eq!(model.features(&crowded_scan).scan_log_candidates, 1.0);
        assert_eq!(model.features(&quiet_scan).scan_log_candidates, 0.0);
    }

    #[test]
    fn test_the_same_cycle_of_two_observations_is_two_scans() {
        // Given: two candidates in the same cycle, in different observations
        let evidence = [scan(0, 7), scan(1, 7)];

        // When: the model is fitted
        let model = ScanContextModel::fit(evidence.iter());

        // Then: each candidate is alone in its scan
        assert_eq!(model.features(&evidence[0]).scan_log_candidates, 0.0);
        assert_eq!(model.features(&evidence[1]).scan_log_candidates, 0.0);
    }

    #[test]
    fn test_claim_rarity_divides_each_matched_peak_among_the_candidates_that_match_it() {
        // Given: one candidate with four peaks of its own, and four candidates that all match the same two peaks
        let exclusive = candidate(0, 5, &[10, 20, 30, 40]);
        let contested = candidate(0, 5, &[50, 60]);
        let mut evidence = vec![contested.clone(); 4];
        evidence.push(exclusive.clone());

        // When: the model is fitted on all candidates
        let model = ScanContextModel::fit(evidence.iter());

        // Then: a peak of one candidate counts 1, and a peak of four candidates counts a quarter
        assert_eq!(model.features(&exclusive).claim_rarity, 4.0);
        assert_eq!(model.features(&contested).claim_rarity, 0.5);
    }

    #[test]
    fn test_the_same_m_z_in_two_cycles_is_two_peaks() {
        // Given: two candidates that match the same m/z index in different cycles
        let evidence = [candidate(0, 5, &[10]), candidate(0, 6, &[10])];

        // When: the model is fitted
        let model = ScanContextModel::fit(evidence.iter());

        // Then: no candidate shares its peak
        assert_eq!(model.features(&evidence[0]).claim_rarity, 1.0);
        assert_eq!(model.features(&evidence[1]).claim_rarity, 1.0);
    }

    #[test]
    fn test_a_candidate_without_matched_peaks_has_no_claim_rarity() {
        // Given: a candidate without signal in its apex scan
        let evidence = [scan(0, 5)];

        // When: the model is fitted
        let model = ScanContextModel::fit(evidence.iter());

        // Then: the claim rarity is 0
        assert_eq!(model.features(&evidence[0]).claim_rarity, 0.0);
    }
}
