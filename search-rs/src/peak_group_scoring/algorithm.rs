use rayon::prelude::*;
use std::time::Instant;

use crate::candidate::{Candidate, CandidateCollection};
use crate::dia_data::DIAData;
use crate::isotope::isotope_eligible_fragments;
use crate::peak_group_scoring::apex_coincidence::calculate_apex_coincidence_features;
use crate::peak_group_scoring::core::calculate_core_features;
use crate::peak_group_scoring::cross_candidate::{
    has_cross_candidate_blocks, set_cross_candidate_features, CrossCandidateInput,
};
use crate::peak_group_scoring::detection::{calculate_detection_features, is_background_sample};
use crate::peak_group_scoring::features::FeatureBlockId;
use crate::peak_group_scoring::features::{CandidateFeature, CandidateFeatureCollection};
use crate::peak_group_scoring::fragment_isotope::calculate_fragment_isotope_features;
use crate::peak_group_scoring::ion_coverage::calculate_ion_coverage_features;
use crate::peak_group_scoring::library_agreement::calculate_library_agreement_features;
use crate::peak_group_scoring::mass_accuracy::calculate_mass_accuracy_features;
use crate::peak_group_scoring::mobility::{
    apex_cycles, calculate_mobility_features, observed_fwhm, MobilityFeatures,
};
use crate::peak_group_scoring::ms1::{
    calculate_ms1_apex_features, calculate_ms1_features, fragment_position, Ms1ApexFeatures,
    Ms1Features,
};
use crate::peak_group_scoring::observation::PeakGroupObservation;
use crate::peak_group_scoring::scan_context::{distinct_peaks, Peak};
use crate::peak_group_scoring::utils::calculate_fwhm_rt;
use crate::peak_group_scoring::window_share::{window_share_entry, WindowShareRunInputs};
use crate::precursor::Precursor;
use crate::speclib_flat::ShortIons;
use crate::tims_dia_data::TimsDIAData;
use crate::traits::{DIADataTrait, MobilityFilter, Mobilograms, QuadrupoleObservationTrait};
use crate::SpecLibFlat;

use super::ScoringParameters;

/// Whole-run inputs of the blocks, computed once before the candidates are scored; empty for the blocks that the
/// feature set does not have.
#[derive(Default)]
pub struct RunInputs {
    /// window-share block: None without the block
    pub window_share: Option<WindowShareRunInputs>,
    /// MS1 block: position of each quadrupole observation within the DIA cycle (fraction of the cycle), where the
    /// fine features place the fragment profile; empty without the block
    pub observation_positions: Vec<f32>,
}

impl RunInputs {
    pub fn new(dia_data: &DIAData, params: &ScoringParameters) -> Self {
        let feature_set = params.feature_set;
        // the scan-context block reads the window-share entry of each candidate too
        let window_share = (feature_set.has_block(FeatureBlockId::WindowShare)
            || feature_set.has_block(FeatureBlockId::ScanContext))
        .then(|| WindowShareRunInputs::new(dia_data.quadrupole_observations()));
        let observation_positions = if feature_set.has_block(FeatureBlockId::Ms1) {
            dia_data.observation_positions.clone()
        } else {
            Vec::new()
        };
        Self {
            window_share,
            observation_positions,
        }
    }

    /// The whole-run inputs of timsTOF data. In the cycle, each window group comes after the MS1 frame.
    pub fn for_tims(dia_data: &TimsDIAData, params: &ScoringParameters) -> Self {
        let observation_positions = if params.feature_set.has_block(FeatureBlockId::Ms1) {
            let num_slots = dia_data.cycle_len() as f32;
            (0..dia_data.quadrupole_observations.len())
                .map(|group| (group + 1) as f32 / num_slots)
                .collect()
        } else {
            Vec::new()
        };
        Self {
            window_share: None,
            observation_positions,
        }
    }
}

/// Scores the candidates of `dia_data` with the blocks of `params.feature_set`, after computing the whole-run inputs
/// of the blocks that need them.
pub(super) fn score(
    params: &ScoringParameters,
    dia_data: &DIAData,
    lib: &SpecLibFlat,
    candidates: &CandidateCollection,
) -> CandidateFeatureCollection {
    let run = RunInputs::new(dia_data, params);
    score_generic(params, dia_data, lib, candidates, &run)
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

    // The candidates of one precursor are adjacent, so one library entry serves all of them.
    let mut num_before = 0;
    let candidates_of_precursors: Vec<(usize, &[Candidate])> = candidates
        .as_slice()
        .chunk_by(|a, b| a.precursor_idx == b.precursor_idx)
        .map(|of_precursor| {
            let first_position = num_before;
            num_before += of_precursor.len();
            (first_position, of_precursor)
        })
        .collect();

    // each candidate's feature, with the cross-candidate fields at 0, and the input to fill them
    let feature_input_pairs =
        candidates_of_precursors
            .par_iter()
            .flat_map_iter(|&(first_position, of_precursor)| {
                let precursor_idx = of_precursor[0].precursor_idx;
                let Some(precursor) = lib.get_precursor_by_idx_filtered(
                    precursor_idx,
                    ShortIons::Keep,
                    params.top_k_fragments,
                ) else {
                    eprintln!(
                        "Warning: Candidate precursor_idx {precursor_idx} not found in library. Skipping."
                    );
                    return Vec::new();
                };
                let isotope_eligible = params.feature_set.sums_fragment_isotopes().then(|| {
                    isotope_eligible_fragments(
                        &precursor,
                        lib.elution_group_members(precursor_idx),
                        params.mass_tolerance,
                    )
                });
                of_precursor
                    .iter()
                    .zip(first_position..)
                    .filter_map(|(candidate, position)| {
                        score_candidate_generic(
                            params,
                            dia_data,
                            &precursor,
                            candidate,
                            isotope_eligible.as_deref(),
                            run,
                            is_background_sample(position, num_candidates),
                        )
                    })
                    .collect()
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
/// fields stay 0; the returned input holds what `set_cross_candidate_features` needs to fill them. `isotope_eligible`
/// holds one value per fragment (see `isotope_eligible_fragments`) if the feature set sums fragment isotopes. `run`
/// holds the whole-run inputs (`run.window_share` also with the scan-context block alone); `background_sample` marks the candidates whose detection evidence keeps the flank hit
/// intensities for the run-wide background.
fn score_candidate_generic<T: DIADataTrait + Sync>(
    params: &ScoringParameters,
    dia_data: &T,
    precursor: &Precursor,
    candidate: &Candidate,
    isotope_eligible: Option<&[bool]>,
    run: &RunInputs,
    background_sample: bool,
) -> Option<(CandidateFeature, CrossCandidateInput)> {
    let feature_set = params.feature_set;

    let observation = PeakGroupObservation::for_feature_set(
        dia_data,
        precursor,
        candidate,
        params,
        isotope_eligible,
    );

    let cycle_rt =
        || &rt_slice(&dia_data.rt_index().rt)[candidate.cycle_start..candidate.cycle_stop];
    // read by the core and the MS1 block, so computed once before the blocks
    let fwhm_rt = calculate_fwhm_rt(
        &observation.median_profile_filtered,
        observation.apex_col,
        cycle_rt(),
    );
    let core = calculate_core_features(
        &observation,
        precursor,
        candidate,
        &dia_data.rt_index().rt,
        fwhm_rt,
    );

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
                observation.apex_col,
                &precursor.fragment_intensity,
                &observation.observation_intensities,
                &observation.correlations,
                &precursor.fragment_type,
            )
        });

    let fragment_isotope = observation.isotope_xics.as_ref().map(|isotopes| {
        calculate_fragment_isotope_features(isotopes, precursor, &observation.correlations)
    });

    if let Some(window_share_run) = &run.window_share {
        cross_candidate_input.window_share = window_share_entry(
            &observation.dense_xic,
            observation.apex_col,
            candidate.cycle_start,
            &observation.quadrupole_observation_indices,
            &window_share_run.cycle_intensities,
            window_share_run.window_groups.group_of(precursor.mz),
        );
    }
    if feature_set.has_block(FeatureBlockId::ScanContext) {
        cross_candidate_input.matched_peaks = matched_peaks(
            params,
            dia_data,
            precursor,
            observation.mobility,
            cross_candidate_input.window_share.apex_cycle as usize,
        );
    }

    let apex_coincidence = observation
        .context_xic
        .as_ref()
        .filter(|_| feature_set.has_block(FeatureBlockId::ApexCoincidence))
        .map(|context| calculate_apex_coincidence_features(context, &precursor.fragment_intensity));

    // the MS1 slice with the precursor's isotopes, read by the MS1 and the MS1 apex block; None without MS1 data
    let ms1_slice = observation
        .ms1
        .as_ref()
        .zip(precursor.isotope_abundance.as_ref());
    let ms1 = feature_set.has_block(FeatureBlockId::Ms1).then(|| {
        ms1_slice.map_or_else(Ms1Features::default, |(slice, abundance)| {
            calculate_ms1_features(
                &slice.dense_xic,
                &slice.dense_mz,
                &slice.dense_xic_accurate,
                &slice.scan_rt,
                cycle_rt(),
                abundance,
                &observation.median_profile_filtered,
                observation.apex_col,
                fragment_position(
                    &observation.quadrupole_observation_indices,
                    &run.observation_positions,
                ),
                fwhm_rt,
            )
        })
    });
    let ms1_apex = feature_set.has_block(FeatureBlockId::Ms1Apex).then(|| {
        ms1_slice.map_or_else(Ms1ApexFeatures::default, |(slice, abundance)| {
            calculate_ms1_apex_features(
                &slice.dense_xic,
                &slice.dense_mz,
                &slice.m0_closest_mz,
                &slice.scan_rt,
                cycle_rt(),
                precursor.mz,
                abundance,
                observation.apex_col,
            )
        })
    });

    let detection =
        calculate_detection_features(&observation, precursor, candidate.score, background_sample)
            .map(|(features, evidence)| {
                cross_candidate_input.detection = evidence;
                features
            });

    let mass_accuracy = observation.apex_wide_peaks.as_ref().map(|wide_peaks| {
        let (features, evidence) = calculate_mass_accuracy_features(
            observation.monoisotopic_xic(),
            &observation.dense_mz,
            observation.apex_col,
            wide_peaks,
            &precursor.fragment_mz,
            &precursor.fragment_number,
            params.mass_tolerance,
            candidate.score,
        );
        cross_candidate_input.mass = evidence;
        features
    });

    let mobilograms = apex_mobilograms(params, dia_data, precursor, candidate);
    let mobility = feature_set.has_block(FeatureBlockId::Mobility).then(|| {
        mobilograms
            .as_ref()
            .map_or_else(MobilityFeatures::default, |mobilograms| {
                calculate_mobility_features(mobilograms, precursor.mobility)
            })
    });

    let feature = CandidateFeature {
        precursor_idx: candidate.precursor_idx,
        rank: candidate.rank,
        mobility_observed: observed_mobility(
            params,
            dia_data,
            precursor,
            candidate,
            observation.mobility,
        ),
        fwhm_mobility: mobilograms
            .as_ref()
            .and_then(observed_fwhm)
            .unwrap_or(f32::NAN),
        core,
        ion_coverage,
        library_agreement,
        // set with the whole block by set_cross_candidate_features
        window_share: None,
        fragment_isotope,
        ms1,
        // faint terms set by set_cross_candidate_features
        detection,
        ms1_apex,
        apex_coincidence,
        // set with the whole block by set_cross_candidate_features
        scan_context: None,
        mobility,
        // model values set by set_cross_candidate_features
        mass_accuracy,
    };
    Some((feature, cross_candidate_input))
}

/// The intensity-weighted mean ion mobility of the fragment peaks of `candidate` in `mobility`, its window. NaN for
/// data without ion mobility.
fn observed_mobility<T: DIADataTrait>(
    params: &ScoringParameters,
    dia_data: &T,
    precursor: &Precursor,
    candidate: &Candidate,
    mobility: MobilityFilter,
) -> f32 {
    dia_data
        .observed_mobility(
            precursor.mz,
            mobility,
            &precursor.fragment_mz,
            candidate.cycle_start,
            candidate.cycle_stop,
            params.mass_tolerance,
        )
        .unwrap_or(f32::NAN)
}

/// The mobilograms of the fragments and the MS1 peak of `candidate` at its apex. None for data without ion mobility.
///
/// The mobilograms span the search window around the library mobility. The window of the candidate is about one peak
/// wide, and would cut the peak.
fn apex_mobilograms<T: DIADataTrait>(
    params: &ScoringParameters,
    dia_data: &T,
    precursor: &Precursor,
    candidate: &Candidate,
) -> Option<Mobilograms> {
    let (apex_start, apex_stop) = apex_cycles(
        candidate.cycle_start,
        candidate.cycle_center,
        candidate.cycle_stop,
    );
    dia_data.mobilograms(
        precursor.mz,
        precursor.mobility_filter(params.mobility_tolerance),
        &precursor.fragment_mz,
        apex_start,
        apex_stop,
        params.mass_tolerance,
        params.ms1_mass_tolerance,
    )
}

/// The distinct peaks that the fragments match in the cycle `apex_cycle` of the quadrupole observations that
/// isolated the precursor within `mobility`. A fragment matches its closest peak in the first observation that has one.
fn matched_peaks<T: DIADataTrait>(
    params: &ScoringParameters,
    dia_data: &T,
    precursor: &Precursor,
    mobility: MobilityFilter,
    apex_cycle: usize,
) -> Vec<Peak> {
    let observations = dia_data.select_observations(precursor.mz, mobility);
    let matched_peak = |mz: f32| {
        observations.iter().find_map(|(observation, scan_filter)| {
            dia_data.quadrupole_observations()[*observation]
                .closest_peak_in_cycle(
                    dia_data.mz_index(),
                    scan_filter,
                    apex_cycle,
                    params.mass_tolerance,
                    mz,
                )
                .map(|mz_idx| Peak::new(*observation, apex_cycle, mz_idx))
        })
    };
    distinct_peaks(
        precursor
            .fragment_mz
            .iter()
            .filter_map(|&mz| matched_peak(mz)),
    )
}
