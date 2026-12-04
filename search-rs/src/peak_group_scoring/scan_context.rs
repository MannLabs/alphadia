//! How crowded the apex scan of a candidate is with other candidates.
//!
//! The apex scan of a candidate is the spectrum that isolates its precursor in its apex cycle. A scan with many
//! peaks matches the fragments of many library precursors by chance, so false candidates collect in such scans. A
//! candidate in a scan that it shares with few other candidates is thus more likely to be correct.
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
    }
}

/// What the scan-context model needs of one scored candidate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ApexScanEvidence {
    /// index of the first observation that isolates the precursor
    pub observation: usize,
    /// apex cycle of the candidate
    pub cycle: usize,
}

/// Label-blind counts over the apex scans of all scored candidates.
pub struct ScanContextModel {
    candidates_per_scan: HashMap<ApexScanEvidence, u32>,
}

impl ScanContextModel {
    /// Fit on the evidence of all scored candidates.
    pub fn fit<'a, I>(evidence: I) -> Self
    where
        I: Iterator<Item = &'a ApexScanEvidence>,
    {
        let mut candidates_per_scan = HashMap::new();
        for scan in evidence {
            *candidates_per_scan.entry(*scan).or_insert(0) += 1;
        }
        Self {
            candidates_per_scan,
        }
    }

    /// The scan-context features of a candidate that was part of the fit.
    pub fn features(&self, evidence: &ApexScanEvidence) -> ScanContextFeatures {
        let candidates = self.candidates_per_scan.get(evidence).copied().unwrap_or(1);
        ScanContextFeatures {
            scan_log_candidates: (candidates as f32).log10(),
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

    fn scan(observation: usize, cycle: usize) -> ApexScanEvidence {
        ApexScanEvidence { observation, cycle }
    }

    #[test]
    fn test_scan_log_candidates_counts_the_candidates_with_the_same_apex_scan() {
        // Given: ten candidates in one scan and one candidate in a different scan of the same cycle
        let crowded_scan = scan(3, 50);
        let quiet_scan = scan(4, 50);
        let mut evidence = vec![crowded_scan; 10];
        evidence.push(quiet_scan);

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
}
