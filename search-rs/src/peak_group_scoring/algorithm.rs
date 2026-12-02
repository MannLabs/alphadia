use rayon::prelude::*;
use std::time::Instant;

use crate::candidate::{Candidate, CandidateCollection};
use crate::dia_data::DIAData;
use crate::dia_data::Ms1Data;
use crate::peak_group_scoring::core::calculate_core_features;
use crate::peak_group_scoring::cross_candidate::{
    has_cross_candidate_blocks, set_cross_candidate_features, CrossCandidateInput,
};
use crate::peak_group_scoring::detection::{calculate_detection_features, is_background_sample};
use crate::peak_group_scoring::feature_block::FeatureBlock;
use crate::peak_group_scoring::feature_set::FeatureBlockId;
use crate::peak_group_scoring::features::{
    CandidateFeature, CandidateFeatureCollection, FeatureColumns,
};
use crate::peak_group_scoring::ion_coverage::calculate_ion_coverage_features;
use crate::peak_group_scoring::library_agreement::calculate_library_agreement_features;
use crate::peak_group_scoring::ms1::{
    calculate_ms1_apex_calibration, calculate_ms1_features, fragment_position, Ms1ApexFeatures,
    Ms1Features, Ms1Observation,
};
use crate::peak_group_scoring::observation::PeakGroupObservation;
use crate::peak_group_scoring::utils::calculate_fwhm_rt;
use crate::peak_group_scoring::window_share::{window_share_entry, WindowShareRunInputs};
use crate::precursor::Precursor;
use crate::traits::DIADataTrait;
use crate::SpecLibFlat;

use super::ScoringParameters;

/// Whole-run inputs of the blocks, computed once before the candidates are scored; empty for the blocks that the
/// feature set does not have.
pub struct RunInputs<'a> {
    /// window-share block: None without the block
    pub window_share: Option<WindowShareRunInputs>,
    /// MS1 block: the MS1 scans; None without the block, without MS1 scans or if the library has no isotopes, so that
    /// the block costs nothing then and every candidate gets 0
    pub ms1: Option<&'a Ms1Data>,
    /// MS1 block: position of each quadrupole observation within the DIA cycle (fraction of the cycle), where the
    /// fine features place the fragment profile; empty without the block
    pub observation_positions: Vec<f32>,
}

impl<'a> RunInputs<'a> {
    pub fn new(dia_data: &'a DIAData, lib: &SpecLibFlat, params: &ScoringParameters) -> Self {
        let feature_set = params.feature_set;
        let window_share = feature_set
            .has_block(FeatureBlockId::WindowShare)
            .then(|| WindowShareRunInputs::new(dia_data.quadrupole_observations()));
        let has_ms1_block = feature_set.has_block(FeatureBlockId::Ms1);
        let ms1 = dia_data
            .ms1
            .as_ref()
            .filter(|_| has_ms1_block && lib.has_isotopes());
        let observation_positions = if has_ms1_block {
            observation_positions(dia_data)
        } else {
            Vec::new()
        };
        Self {
            window_share,
            ms1,
            observation_positions,
        }
    }
}

/// Position of each quadrupole observation within the DIA cycle: its slot over the number of slots.
fn observation_positions(dia_data: &DIAData) -> Vec<f32> {
    let num_slots = dia_data.cycle.shape()[1].max(1) as f32;
    dia_data
        .observation_slots
        .iter()
        .map(|&slot| slot as f32 / num_slots)
        .collect()
}

/// Scores the candidates of `dia_data` with the blocks of `params.feature_set`, after computing the whole-run inputs
/// of the blocks that need them.
pub(super) fn score(
    params: &ScoringParameters,
    dia_data: &DIAData,
    lib: &SpecLibFlat,
    candidates: &CandidateCollection,
) -> CandidateFeatureCollection {
    let run = RunInputs::new(dia_data, lib, params);
    score_generic(params, dia_data, lib, candidates, &run)
}

/// The apex isotope statistics of each candidate for an MS1 mass calibration, from the same MS1 slice the MS1 block
/// reads (`Ms1Observation`, without the per-scan traces): the columns of `Ms1ApexFeatures` with `precursor_idx` and
/// `rank`. All 0 for a candidate without isotopes or a run without MS1 scans.
pub(super) fn score_ms1_calibration(
    params: &ScoringParameters,
    dia_data: &DIAData,
    lib: &SpecLibFlat,
    candidates: &CandidateCollection,
) -> FeatureColumns {
    let ms1 = dia_data.ms1.as_ref().filter(|_| lib.has_isotopes());
    let cycle_rt = rt_slice(&dia_data.rt_index().rt);
    let scored: Vec<(usize, usize, Ms1ApexFeatures)> = candidates
        .par_iter()
        .filter_map(|candidate| {
            let precursor = lib.get_precursor_by_idx_filtered(
                candidate.precursor_idx,
                true,
                true,
                false,
                params.top_k_fragments,
            )?;
            let mut observation =
                PeakGroupObservation::new(dia_data, &precursor, candidate, params.mass_tolerance);
            let apex = match (ms1, &precursor.isotopes) {
                (Some(ms1), Some(isotopes)) => {
                    let ms1_observation = observation.ms1.insert(Ms1Observation::new(
                        ms1,
                        isotopes,
                        candidate,
                        &dia_data.rt_index().rt,
                        params.ms1_mass_tolerance,
                        false,
                    ));
                    calculate_ms1_apex_calibration(
                        &ms1_observation.dense_xic,
                        &ms1_observation.dense_mz,
                        &rt_slice(&ms1.rt_values)
                            [ms1_observation.scan_start_idx..ms1_observation.scan_stop_idx],
                        &cycle_rt[candidate.cycle_start..candidate.cycle_stop],
                        isotopes.ms1_mz,
                        &isotopes.abundance,
                        &observation.median_profile_filtered,
                    )
                }
                _ => Ms1ApexFeatures::default(),
            };
            Some((candidate.precursor_idx, candidate.rank, apex))
        })
        .collect();

    let mut columns = FeatureColumns::new(Ms1ApexFeatures::NAMES.to_vec(), scored.len());
    for (i, (precursor_idx, rank, apex)) in scored.iter().enumerate() {
        columns.set_row(i, *precursor_idx, *rank, apex.values());
    }
    columns
}

/// Generic scoring function that works with any type implementing DIADataTrait
pub(super) fn score_generic<T: DIADataTrait + Sync>(
    params: &ScoringParameters,
    dia_data: &T,
    lib: &SpecLibFlat,
    candidates: &CandidateCollection,
    run: &RunInputs,
) -> CandidateFeatureCollection {
    let start_time = Instant::now();
    let num_candidates = candidates.len();

    // Parallel iteration over candidates to score each one
    // each candidate's feature, with the cross-candidate fields at 0, and the input to fill them
    let feature_input_pairs =
        candidates
            .par_iter()
            .enumerate()
            .filter_map(|(position, candidate)| {
                // Find precursor by idx (not array position)
                match lib.get_precursor_by_idx_filtered(
                    candidate.precursor_idx,
                    true,  // Always filter non-zero intensities for scoring
                    true,  // Filter Y1 ions by default
                    false, // Scoring uses the short ions
                    params.top_k_fragments,
                ) {
                    Some(precursor) => score_candidate_generic(
                        params,
                        dia_data,
                        &precursor,
                        candidate,
                        run,
                        is_background_sample(position, num_candidates),
                    ),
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

/// The values of an owned 1-dimensional array as a slice.
fn rt_slice(rt: &numpy::ndarray::Array1<f32>) -> &[f32] {
    rt.as_slice().expect("an owned Array1 is contiguous")
}

/// Scores one candidate with the blocks of the feature set, all from one `PeakGroupObservation`. The cross-candidate
/// fields stay 0; the returned input holds what `set_cross_candidate_features` needs to fill them. `run` holds the
/// whole-run inputs; `background_sample` marks the candidates whose detection evidence keeps the flank hit
/// intensities for the run-wide background.
fn score_candidate_generic<T: DIADataTrait + Sync>(
    params: &ScoringParameters,
    dia_data: &T,
    precursor: &Precursor,
    candidate: &Candidate,
    run: &RunInputs,
    background_sample: bool,
) -> Option<(CandidateFeature, CrossCandidateInput)> {
    let observation =
        PeakGroupObservation::for_feature_set(dia_data, precursor, candidate, params, run.ms1);

    // read by the core and the MS1 block, so computed once before the blocks
    let fwhm_rt = calculate_fwhm_rt(
        &observation.median_profile_filtered,
        candidate.cycle_start,
        &dia_data.rt_index().rt,
    );
    let core = calculate_core_features(
        &observation,
        precursor,
        candidate,
        &dia_data.rt_index().rt,
        fwhm_rt,
    );

    let feature_set = params.feature_set;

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

    if let Some(window_share_run) = &run.window_share {
        cross_candidate_input.window_share = window_share_entry(
            &observation.dense_xic,
            &observation.median_profile_filtered,
            candidate.cycle_start,
            candidate.cycle_center,
            &observation.quadrupole_observation_indices,
            &window_share_run.cycle_intensities,
            window_share_run.window_groups.group_of(precursor.mz),
        );
    }

    let ms1 = observation.ms1.as_ref().map(|ms1_observation| {
        match (run.ms1, &precursor.isotopes) {
            (Some(ms1), Some(isotopes)) => calculate_ms1_features(
                &ms1_observation.dense_xic,
                &ms1_observation.dense_mz,
                &ms1_observation.dense_xic_accurate,
                &rt_slice(&ms1.rt_values)
                    [ms1_observation.scan_start_idx..ms1_observation.scan_stop_idx],
                &rt_slice(&dia_data.rt_index().rt)[candidate.cycle_start..candidate.cycle_stop],
                isotopes,
                &observation.median_profile_filtered,
                candidate.cycle_center.saturating_sub(candidate.cycle_start),
                fragment_position(
                    &observation.quadrupole_observation_indices,
                    &run.observation_positions,
                ),
                fwhm_rt,
            ),
            // the observation is empty
            _ => Ms1Features::default(),
        }
    });

    let detection = observation.detection.as_ref().map(|detection| {
        let (features, evidence) = calculate_detection_features(
            &detection.dense_xic,
            detection.apex_col,
            &detection.shadow_xic,
            &observation.dense_xic,
            &observation.median_profile_filtered,
            &observation.correlations,
            &precursor.fragment_intensity,
            &precursor.fragment_mz,
            candidate.score,
            background_sample,
        );
        cross_candidate_input.detection = evidence;
        features
    });

    let feature = CandidateFeature {
        precursor_idx: candidate.precursor_idx,
        rank: candidate.rank,
        core,
        ion_coverage,
        library_agreement,
        // set with the whole block by set_cross_candidate_features
        window_share: None,
        ms1,
        // faint terms set by set_cross_candidate_features
        detection,
    };
    Some((feature, cross_candidate_input))
}
