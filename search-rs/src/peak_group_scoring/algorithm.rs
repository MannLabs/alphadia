use rayon::prelude::*;
use std::time::Instant;

use crate::candidate::{Candidate, CandidateCollection};
use crate::dense_xic_observation::DenseXICObservation;
use crate::peak_group_scoring::apex_coincidence::{
    calculate_apex_coincidence_features, cycle_range, ApexCoincidenceFeatures,
};
use crate::peak_group_scoring::core::calculate_core_features;
use crate::peak_group_scoring::feature_set::FeatureBlockId;
use crate::peak_group_scoring::features::{CandidateFeature, CandidateFeatureCollection};
use crate::peak_group_scoring::ion_coverage::{
    calculate_ion_coverage_features, num_ion_classes, IonEvidence, IonNoiseModel,
};
use crate::peak_group_scoring::library_agreement::calculate_library_agreement_features;
use crate::peak_group_scoring::observation::PeakGroupObservation;
use crate::peak_group_scoring::scan_context::{
    ApexScanEvidence, ScanContextFeatures, ScanContextModel,
};
use crate::precursor::Precursor;
use crate::traits::{DIADataTrait, QuadrupoleObservationTrait};
use crate::SpecLibFlat;

use super::ScoringParameters;

/// Generic scoring function that works with any type implementing DIADataTrait
pub(super) fn score_generic<T: DIADataTrait + Sync>(
    params: &ScoringParameters,
    dia_data: &T,
    lib: &SpecLibFlat,
    candidates: &CandidateCollection,
) -> CandidateFeatureCollection {
    let start_time = Instant::now();

    // Parallel iteration over candidates to score each one
    let (mut scored_candidates, evidence): (Vec<_>, Vec<CandidateEvidence>) = candidates
        .par_iter()
        .filter_map(|candidate| {
            // Find precursor by idx (not array position)
            match lib.get_precursor_by_idx_filtered(
                candidate.precursor_idx,
                true,  // Always filter non-zero intensities for scoring
                true,  // Filter Y1 ions by default
                false, // Scoring uses the short ions
                params.top_k_fragments,
            ) {
                Some(precursor) => score_candidate_generic(params, dia_data, &precursor, candidate),
                None => {
                    eprintln!(
                        "Warning: Candidate precursor_idx {} not found in library. Skipping.",
                        candidate.precursor_idx
                    );
                    None
                }
            }
        })
        .unzip();

    if params.feature_set.has_block(FeatureBlockId::IonCoverage) {
        set_ion_fisher_lib(params, &mut scored_candidates, &evidence);
    }
    if params.feature_set.has_block(FeatureBlockId::ScanContext) {
        set_scan_context(&mut scored_candidates, &evidence);
    }
    drop(evidence);

    let feature_collection =
        CandidateFeatureCollection::from_vec(params.feature_set, scored_candidates);

    let end_time = Instant::now();
    let duration = end_time.duration_since(start_time);

    let candidates_per_second = candidates.len() as f32 / duration.as_secs_f32();
    println!(
        "Scored {} candidates with the {:?} feature set at {:.2} candidates/second",
        candidates.len(),
        params.feature_set,
        candidates_per_second
    );

    feature_collection
}

/// The ion-class noise model needs all candidates: it is fitted on those that are not the best of their
/// precursor, targets and decoys alike, and then scores every candidate's fragments.
fn set_ion_fisher_lib(
    params: &ScoringParameters,
    scored_candidates: &mut [CandidateFeature],
    evidence: &[CandidateEvidence],
) {
    let noise_model = IonNoiseModel::fit(
        scored_candidates
            .par_iter()
            .zip(evidence.par_iter())
            .filter(|(feature, _)| feature.rank >= 1)
            .map(|(_, evidence)| evidence.ion.as_slice()),
        num_ion_classes(params.top_k_fragments),
    );
    scored_candidates
        .par_iter_mut()
        .zip(evidence.par_iter())
        .for_each(|(feature, evidence)| {
            if let Some(ion_coverage) = &mut feature.ion_coverage {
                ion_coverage.ion_fisher_lib = noise_model.fisher(&evidence.ion);
            }
        });
}

/// The scan-context model needs all candidates. It is fitted on the apex scans of targets and decoys alike, and then
/// gives the features of every candidate.
fn set_scan_context(scored_candidates: &mut [CandidateFeature], evidence: &[CandidateEvidence]) {
    let model = ScanContextModel::fit(evidence.iter().filter_map(|e| e.apex_scan.as_ref()));
    scored_candidates
        .par_iter_mut()
        .zip(evidence.par_iter())
        .for_each(|(feature, evidence)| {
            if let Some(apex_scan) = &evidence.apex_scan {
                feature.scan_context = Some(model.features(apex_scan));
            }
        });
}

/// The evidence of one candidate for the features that need all scored candidates.
#[derive(Default)]
struct CandidateEvidence {
    /// Evidence for the noise model of `ion_fisher_lib`. It is empty if the feature set has no ion-coverage block.
    ion: Vec<IonEvidence>,
    /// Evidence for the scan-context model. It is `None` if the feature set has no scan-context block, or if no
    /// observation isolates the precursor.
    apex_scan: Option<ApexScanEvidence>,
}

/// Scores one candidate with the blocks of the feature set.
fn score_candidate_generic<T: DIADataTrait + Sync>(
    params: &ScoringParameters,
    dia_data: &T,
    precursor: &Precursor,
    candidate: &Candidate,
) -> Option<(CandidateFeature, CandidateEvidence)> {
    let observation =
        PeakGroupObservation::new(dia_data, precursor, candidate, params.mass_tolerance);

    let core = calculate_core_features(&observation, precursor, candidate, &dia_data.rt_index().rt);

    let feature_set = params.feature_set;

    let (ion_coverage, ion_evidence) = if feature_set.has_block(FeatureBlockId::IonCoverage) {
        let (ion_coverage, ion_evidence) = calculate_ion_coverage_features(
            &precursor.fragment_intensity,
            &observation.observation_intensities,
            &observation.correlations,
            &precursor.fragment_type,
            &precursor.fragment_number,
            &precursor.fragment_charge,
            precursor.naa,
            params.top_k_fragments,
        );
        (Some(ion_coverage), ion_evidence)
    } else {
        (None, Vec::new())
    };

    let library_agreement = feature_set
        .has_block(FeatureBlockId::LibraryAgreement)
        .then(|| {
            calculate_library_agreement_features(
                &observation.dense_xic,
                &observation.median_profile_filtered,
                &precursor.fragment_intensity,
                &observation.observation_intensities,
                &observation.correlations,
                &precursor.fragment_type,
            )
        });

    let apex_coincidence = feature_set
        .has_block(FeatureBlockId::ApexCoincidence)
        .then(|| score_apex_coincidence(params, dia_data, precursor, candidate));

    let has_scan_context = feature_set.has_block(FeatureBlockId::ScanContext);
    let apex_scan = has_scan_context
        .then(|| apex_scan_evidence(params, dia_data, precursor, candidate))
        .flatten();

    let feature = CandidateFeature {
        precursor_idx: candidate.precursor_idx,
        rank: candidate.rank,
        core,
        ion_coverage,
        library_agreement,
        apex_coincidence,
        scan_context: has_scan_context.then(ScanContextFeatures::default),
    };
    let evidence = CandidateEvidence {
        ion: ion_evidence,
        apex_scan,
    };
    Some((feature, evidence))
}

/// The apex-coincidence features of one candidate. They read the fragment XICs over more cycles than the candidate
/// has, because the cycles away from the peak give the chance rates.
fn score_apex_coincidence<T: DIADataTrait>(
    params: &ScoringParameters,
    dia_data: &T,
    precursor: &Precursor,
    candidate: &Candidate,
) -> ApexCoincidenceFeatures {
    let apex = candidate.cycle_center;
    let (cycle_start, cycle_stop) = cycle_range(apex, dia_data.rt_index().rt.len());
    if apex >= cycle_stop {
        return ApexCoincidenceFeatures::default();
    }
    let observation = DenseXICObservation::new(
        dia_data,
        precursor.mz,
        cycle_start,
        cycle_stop,
        params.mass_tolerance,
        &precursor.fragment_mz,
    );
    calculate_apex_coincidence_features(
        &observation.dense_xic,
        apex - cycle_start,
        &precursor.fragment_intensity,
    )
}

/// The apex scan of one candidate and the peaks that its fragments match there, or `None` if no observation
/// isolates the precursor.
fn apex_scan_evidence<T: DIADataTrait>(
    params: &ScoringParameters,
    dia_data: &T,
    precursor: &Precursor,
    candidate: &Candidate,
) -> Option<ApexScanEvidence> {
    let observations = dia_data.get_valid_observations(precursor.mz);
    let cycle = candidate.cycle_center;
    let first_peak = |mz: f32| {
        observations.iter().find_map(|&observation| {
            dia_data.quadrupole_observations()[observation]
                .first_peak_in_cycle(dia_data.mz_index(), cycle, params.mass_tolerance, mz)
                .map(|mz_idx| (observation, mz_idx, cycle))
        })
    };
    Some(ApexScanEvidence {
        scan: (*observations.first()?, cycle),
        matched_peaks: precursor
            .fragment_mz
            .iter()
            .filter_map(|&mz| first_peak(mz))
            .collect(),
    })
}
