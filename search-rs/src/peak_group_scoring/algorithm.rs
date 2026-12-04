use rayon::prelude::*;
use std::time::Instant;

use crate::candidate::{Candidate, CandidateCollection};
use crate::dia_data::DIAData;
use crate::isotope::isotope_eligible_fragments;
use crate::peak_group_scoring::apex_coincidence::{
    calculate_apex_coincidence_features, cycle_range,
};
use crate::peak_group_scoring::core::calculate_core_features;
use crate::peak_group_scoring::cross_candidate::{
    has_cross_candidate_blocks, set_cross_candidate_features, CrossCandidateInput,
};
use crate::peak_group_scoring::feature_set::FeatureBlockId;
use crate::peak_group_scoring::features::{CandidateFeature, CandidateFeatureCollection};
use crate::peak_group_scoring::fragment_isotope::calculate_fragment_isotope_features;
use crate::peak_group_scoring::ion_coverage::calculate_ion_coverage_features;
use crate::peak_group_scoring::library_agreement::calculate_library_agreement_features;
use crate::peak_group_scoring::observation::PeakGroupObservation;
use crate::peak_group_scoring::scan_context::{distinct_peaks, Peak};
use crate::peak_group_scoring::window_share::{window_share_entry, WindowShareRunInputs};
use crate::precursor::Precursor;
use crate::traits::{DIADataTrait, QuadrupoleObservationTrait};
use crate::SpecLibFlat;

use super::ScoringParameters;

/// Scores the candidates of `dia_data` with the blocks of `params.feature_set`, after computing the whole-run inputs
/// of the blocks that need them.
pub(super) fn score(
    params: &ScoringParameters,
    dia_data: &DIAData,
    lib: &SpecLibFlat,
    candidates: &CandidateCollection,
) -> CandidateFeatureCollection {
    // whole-run inputs of the window-share entry, which the window-share and scan-context blocks read
    let window_share_run_inputs = (params.feature_set.has_block(FeatureBlockId::WindowShare)
        || params.feature_set.has_block(FeatureBlockId::ScanContext))
    .then(|| WindowShareRunInputs::new(dia_data.quadrupole_observations()));
    score_generic(
        params,
        dia_data,
        lib,
        candidates,
        window_share_run_inputs.as_ref(),
    )
}

/// Generic scoring function that works with any type implementing DIADataTrait
pub(super) fn score_generic<T: DIADataTrait + Sync>(
    params: &ScoringParameters,
    dia_data: &T,
    lib: &SpecLibFlat,
    candidates: &CandidateCollection,
    window_share_run_inputs: Option<&WindowShareRunInputs>,
) -> CandidateFeatureCollection {
    let start_time = Instant::now();

    let sums_isotopes = params.feature_set.sums_fragment_isotopes();

    // Parallel iteration over candidates to score each one
    // each candidate's feature, with the cross-candidate fields at 0, and the input to fill them
    let feature_input_pairs = candidates.par_iter().filter_map(|candidate| {
        // Find precursor by idx (not array position)
        match lib.get_precursor_by_idx_filtered(
            candidate.precursor_idx,
            true,  // Always filter non-zero intensities for scoring
            true,  // Filter Y1 ions by default
            false, // Scoring uses the short ions
            params.top_k_fragments,
        ) {
            Some(precursor) => {
                let isotope_eligible = sums_isotopes.then(|| {
                    isotope_eligible_fragments(
                        &precursor,
                        lib.elution_group_members(precursor.precursor_idx),
                        params.mass_tolerance,
                    )
                });
                score_candidate_generic(
                    params,
                    dia_data,
                    &precursor,
                    candidate,
                    isotope_eligible.as_deref(),
                    window_share_run_inputs,
                )
            }
            None => {
                eprintln!(
                    "Warning: Candidate precursor_idx {} not found in library. Skipping.",
                    candidate.precursor_idx
                );
                None
            }
        }
    });

    let scored_candidates: Vec<CandidateFeature> = if has_cross_candidate_blocks(params.feature_set)
    {
        // peak memory: one CrossCandidateInput per candidate
        let (mut features, inputs): (Vec<_>, Vec<_>) = feature_input_pairs.unzip();
        set_cross_candidate_features(
            params.feature_set,
            params.top_k_fragments,
            &mut features,
            inputs,
        );
        features
    } else {
        // no block reads the inputs (calibration rounds), so they are not held for all candidates
        feature_input_pairs.map(|(feature, _)| feature).collect()
    };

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

/// Scores one candidate with the blocks of the feature set. The cross-candidate fields stay 0; the returned input
/// holds what `set_cross_candidate_features` needs to fill them. `isotope_eligible` holds one value per fragment (see
/// `isotope_eligible_fragments`) if the feature set sums fragment isotopes. `window_share_run_inputs` is None without
/// the window-share and scan-context blocks.
fn score_candidate_generic<T: DIADataTrait + Sync>(
    params: &ScoringParameters,
    dia_data: &T,
    precursor: &Precursor,
    candidate: &Candidate,
    isotope_eligible: Option<&[bool]>,
    window_share_run_inputs: Option<&WindowShareRunInputs>,
) -> Option<(CandidateFeature, CrossCandidateInput)> {
    let feature_set = params.feature_set;

    // the apex-coincidence block reads the cycles away from the peak for the chance rates
    let context_cycles = feature_set
        .has_block(FeatureBlockId::ApexCoincidence)
        .then(|| cycle_range(candidate.cycle_center, dia_data.rt_index().rt.len()));
    let observation = PeakGroupObservation::new(
        dia_data,
        precursor,
        candidate,
        params.mass_tolerance,
        isotope_eligible,
        context_cycles,
    );

    let core = calculate_core_features(&observation, precursor, candidate, &dia_data.rt_index().rt);

    let mut cross_candidate_input = CrossCandidateInput::default();

    let ion_coverage = if feature_set.has_block(FeatureBlockId::IonCoverage) {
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
        cross_candidate_input.ion_evidence = ion_evidence;
        Some(ion_coverage)
    } else {
        None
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

    let fragment_isotope = observation.isotope_xics.as_ref().map(|isotopes| {
        calculate_fragment_isotope_features(isotopes, precursor, &observation.correlations)
    });

    if let Some(run_inputs) = window_share_run_inputs {
        cross_candidate_input.window_share = window_share_entry(
            &observation.dense_xic,
            &observation.median_profile_filtered,
            candidate.cycle_start,
            candidate.cycle_center,
            &observation.quadrupole_observation_indices,
            &run_inputs.cycle_intensities,
            run_inputs.window_groups.group_of(precursor.mz),
        );
    }
    if feature_set.has_block(FeatureBlockId::ScanContext) {
        cross_candidate_input.matched_peaks = matched_peaks(
            params,
            dia_data,
            precursor,
            &observation.quadrupole_observation_indices,
            cross_candidate_input.window_share.apex_cycle as usize,
        );
    }

    let apex_coincidence = observation.context_xic.as_ref().map(|context| {
        calculate_apex_coincidence_features(
            &context.dense_xic,
            candidate.cycle_center - context.cycle_start,
            &precursor.fragment_intensity,
        )
    });

    let feature = CandidateFeature {
        precursor_idx: candidate.precursor_idx,
        rank: candidate.rank,
        core,
        ion_coverage,
        library_agreement,
        // set with the whole block by set_cross_candidate_features
        window_share: None,
        fragment_isotope,
        apex_coincidence,
        // set with the whole block by set_cross_candidate_features
        scan_context: None,
    };
    Some((feature, cross_candidate_input))
}

/// The distinct peaks that the fragments match in the cycle `apex_cycle` of the quadrupole observations
/// `observations`. A fragment matches its closest peak in the first observation that has one.
fn matched_peaks<T: DIADataTrait>(
    params: &ScoringParameters,
    dia_data: &T,
    precursor: &Precursor,
    observations: &[usize],
    apex_cycle: usize,
) -> Vec<Peak> {
    let matched_peak = |mz: f32| {
        observations.iter().find_map(|&observation| {
            dia_data.quadrupole_observations()[observation]
                .closest_peak_in_cycle(dia_data.mz_index(), apex_cycle, params.mass_tolerance, mz)
                .map(|mz_idx| Peak::new(observation, apex_cycle, mz_idx))
        })
    };
    distinct_peaks(
        precursor
            .fragment_mz
            .iter()
            .filter_map(|&mz| matched_peak(mz)),
    )
}
