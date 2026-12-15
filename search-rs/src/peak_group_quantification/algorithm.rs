use rayon::prelude::*;
use std::time::Instant;

use crate::candidate::{Candidate, CandidateCollection};
use crate::dense_xic_observation::DenseXICMZObservation;
use crate::isotope::{isotope_eligible_fragments, MONOISOTOPIC};
use crate::peak_group_scoring::utils::{
    correlation_axis_0, filter_non_zero, median_axis_0, normalize_profiles,
};
use crate::precursor::Precursor;
use crate::precursor_quantified::PrecursorQuantified;
use crate::traits::DIADataTrait;
use crate::utils::calculate_fragment_mz_and_errors;
use crate::{SpecLibFlat, SpecLibFlatQuantified};
use numpy::ndarray::Axis;

use super::isotope_windows;
use super::QuantificationParameters;
use crate::isolation::IsolatedPrecursor;

pub(super) fn quantify_generic<T: DIADataTrait + Sync>(
    params: &QuantificationParameters,
    dia_data: &T,
    lib: &SpecLibFlat,
    candidates: &CandidateCollection,
) -> SpecLibFlatQuantified {
    let start_time = Instant::now();

    let quantified_precursors: Vec<PrecursorQuantified> = candidates
        .par_iter()
        .filter_map(|candidate| {
            match lib.get_precursor_by_idx_filtered(
                candidate.precursor_idx,
                true,
                true,  // Filter Y1 ions by default
                false, // Quantification uses the short ions
                params.top_k_fragments,
            ) {
                Some(precursor) => {
                    if !params.fragment_isotopes {
                        return quantify_precursor(params, dia_data, &precursor, candidate);
                    }
                    let eligible = isotope_eligible_fragments(
                        &precursor,
                        lib.elution_group_members(precursor.precursor_idx),
                        params.tolerance_ppm,
                    );
                    if params.isotope_windows {
                        // None if the precursor charge is unknown: then only the own window is quantified
                        if let Some(isolation) = IsolatedPrecursor::new(
                            dia_data,
                            precursor.mz,
                            precursor.charge,
                            precursor.mobility_filter(params.mobility_tolerance),
                        ) {
                            return isotope_windows::quantify(
                                params, dia_data, &precursor, &eligible, &isolation, candidate,
                            );
                        }
                    }
                    quantify_precursor(
                        params,
                        dia_data,
                        &precursor.with_mplus1_rows(&eligible),
                        candidate,
                    )
                }
                None => None,
            }
        })
        .collect();

    let duration = start_time.elapsed();
    println!(
        "Peak group quantification completed in {:.2}s for {} precursors",
        duration.as_secs_f64(),
        quantified_precursors.len()
    );

    SpecLibFlatQuantified::from_precursor_quantified_vec(quantified_precursors)
}

/// Quantifies one candidate, with a row for every fragment row of `precursor`.
///
/// The correlation of every row is against the median profile of the monoisotopic rows, so that M+1 rows do not
/// change the reference profile.
pub(super) fn quantify_precursor<T: DIADataTrait>(
    params: &QuantificationParameters,
    dia_data: &T,
    precursor: &Precursor,
    candidate: &Candidate,
) -> Option<PrecursorQuantified> {
    let cycle_start = candidate.cycle_start;
    let cycle_stop = candidate.cycle_stop;
    let cycle_center = candidate.cycle_center;

    let num_cycles = cycle_stop - cycle_start;

    if num_cycles == 0 || cycle_center < cycle_start || cycle_center >= cycle_stop {
        return None;
    }

    let dense_xic_mz_obs = DenseXICMZObservation::new(
        dia_data,
        precursor.mz,
        precursor.mobility_filter(params.mobility_tolerance),
        cycle_start,
        cycle_stop,
        params.tolerance_ppm,
        &precursor.fragment_mz,
    );

    // Calculate observed m/z values and mass errors for all fragments
    let (fragment_mz_observed, fragment_mass_error_observed) = calculate_fragment_mz_and_errors(
        &dense_xic_mz_obs.dense_mz,
        &dense_xic_mz_obs.dense_xic,
        &precursor.fragment_mz,
    );

    let normalized_xic = normalize_profiles(&dense_xic_mz_obs.dense_xic, 1);

    // Filter to only non-zero profiles for median calculation (same as in scoring)
    let monoisotopic_rows: Vec<usize> = (0..precursor.fragment_isotope.len())
        .filter(|&i| precursor.fragment_isotope[i] == MONOISOTOPIC)
        .collect();
    let filtered_xic = filter_non_zero(&normalized_xic.select(Axis(0), &monoisotopic_rows));
    let median_profile = median_axis_0(&filtered_xic);

    let fragment_correlation_observed = correlation_axis_0(&median_profile, &normalized_xic);

    // Calculate observed intensities from the dense XIC observation (sum across cycles)
    let observation_intensities = dense_xic_mz_obs.dense_xic.sum_axis(Axis(1));

    let rt_observed = dia_data.rt_index().rt[cycle_center];

    let precursor_quantified = PrecursorQuantified {
        precursor_idx: precursor.precursor_idx,
        mz_library: precursor.mz_library,
        mz: precursor.mz,
        rt_library: precursor.rt_library,
        rt: precursor.rt,
        naa: precursor.naa,
        rank: candidate.rank,
        rt_observed,
        score: candidate.score,
        cycle_start: candidate.cycle_start,
        cycle_center: candidate.cycle_center,
        cycle_stop: candidate.cycle_stop,
        // Clone is necessary because we only have a borrowed reference (&Precursor) to the precursor,
        // but PrecursorQuantified needs to own its Vec<T> data. Since Vec<T> contains heap-allocated
        // data, we must clone to create new owned copies rather than trying to move from a borrowed value.
        fragment_mz_library: precursor.fragment_mz_library.clone(),
        fragment_mz: precursor.fragment_mz.clone(),
        fragment_intensity: observation_intensities.to_vec(),
        fragment_intensity_library: precursor.fragment_intensity.clone(),
        fragment_cardinality: precursor.fragment_cardinality.clone(),
        fragment_charge: precursor.fragment_charge.clone(),
        fragment_loss_type: precursor.fragment_loss_type.clone(),
        fragment_number: precursor.fragment_number.clone(),
        fragment_position: precursor.fragment_position.clone(),
        fragment_type: precursor.fragment_type.clone(),
        fragment_isotope: precursor.fragment_isotope.clone(),
        fragment_mz_observed,
        fragment_correlation_observed,
        fragment_mass_error_observed,
    };

    precursor_quantified.filter_fragments_by_intensity(0.0)
}
