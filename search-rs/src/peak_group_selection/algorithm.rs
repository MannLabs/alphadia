use numpy::ndarray::{s, Array1, Array2};
use rayon::prelude::*;
use std::cmp::min;
use std::time::Instant;

use crate::candidate::{Candidate, CandidateCollection, SelectionEvidence};
use crate::convolution::convolution;
use crate::dense_xic_observation::DenseXICObservation;
use crate::kernel::GaussianKernel;
use crate::peak_group_scoring::apex_coincidence::{
    calculate_apex_coincidence_features, cycle_range,
};
use crate::precursor::Precursor;
use crate::score::axis_log_dot_product;
use crate::traits::DIADataTrait;
use crate::SpecLibFlat;

use super::SelectionParameters;

/// The cycle range [start, stop) of a candidate: peak_length cycles on each side of its apex, clipped to the run.
///
/// An apex can lie within peak_length cycles of the first cycle since the convolution smooths up to the run ends,
/// so the start must not underflow.
pub(super) fn candidate_cycle_limits(
    cycle_center_idx: usize,
    peak_length: usize,
    n_cycles: usize,
) -> (usize, usize) {
    (
        cycle_center_idx.saturating_sub(peak_length),
        min(cycle_center_idx + peak_length + 1, n_cycles),
    )
}

/// Add the log density of a Student-t prior on the retention time to the selection score of each cycle.
///
/// `score[j]` belongs to the cycle `start + j`, whose retention time is `rt[start + j]`. The log density is shifted to
/// zero at `predicted_rt`, so a peak at the predicted retention time keeps its score.
pub(super) fn add_rt_log_prior(
    score: &mut Array1<f32>,
    rt: &Array1<f32>,
    start: usize,
    predicted_rt: f32,
    scale: f32,
    df: f32,
) {
    let exponent = -0.5 * (df + 1.0);
    for (j, value) in score.iter_mut().enumerate() {
        let deviation = (rt[start + j] - predicted_rt) / scale;
        *value += exponent * (1.0 + deviation * deviation / df).ln();
    }
}

/// Finds local maxima in a 1D array.
/// A local maximum is a point strictly higher than its direct neighbours on both sides.
/// Returns a tuple of two vectors: (indices, values) sorted by value in descending order.
pub(super) fn find_local_maxima(array: &Array1<f32>, offset: usize) -> (Vec<usize>, Vec<f32>) {
    let mut indices = Vec::new();
    let mut values = Vec::new();
    let len = array.len();

    if len < 3 {
        return (indices, values);
    }

    // Only the direct neighbours are compared: at short gradients a peak spans about one cycle, so the
    // points two cycles away are background, and requiring them to be monotonic rejects real peaks.
    for i in 1..len - 1 {
        if array[i - 1] < array[i] && array[i] > array[i + 1] {
            indices.push(i + offset);
            values.push(array[i]);
        }
    }

    // Sort by value in descending order
    if !values.is_empty() {
        // Create index mapping for sorting
        let mut idx_map: Vec<usize> = (0..values.len()).collect();
        idx_map.sort_by(|&a, &b| {
            values[b]
                .partial_cmp(&values[a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        // Reorder both vectors using the sorted mapping
        let sorted_indices: Vec<usize> = idx_map.iter().map(|&i| indices[i]).collect();
        let sorted_values: Vec<f32> = idx_map.iter().map(|&i| values[i]).collect();

        indices = sorted_indices;
        values = sorted_values;
    }

    (indices, values)
}

/// The selection evidence of a candidate with its apex in column `apex` of `fragment_xics`.
///
/// `fragment_xics` holds the traces (fragments x cycles) that selection extracted over the retention time
/// tolerance. `library_intensities` holds one value per fragment, and `abs_delta_rt` is the distance in seconds of
/// the apex to the retention time of the precursor.
pub(super) fn selection_evidence(
    fragment_xics: &Array2<f32>,
    apex: usize,
    library_intensities: &[f32],
    abs_delta_rt: f32,
) -> SelectionEvidence {
    let (start, stop) = cycle_range(apex, fragment_xics.ncols());
    let xics_around_apex = fragment_xics.slice(s![.., start..stop]).to_owned();
    SelectionEvidence {
        abs_delta_rt,
        apex_coincidence: calculate_apex_coincidence_features(
            &xics_around_apex,
            apex - start,
            library_intensities,
        ),
    }
}

/// Generic search function that works with any type implementing DIADataTrait
pub(super) fn search_generic<T: DIADataTrait + Sync>(
    params: &SelectionParameters,
    dia_data: &T,
    lib: &SpecLibFlat,
) -> CandidateCollection {
    let start_time = Instant::now();
    // fwhm_rt is in seconds, the convolution runs on the cycle grid.
    let kernel = GaussianKernel::new(
        params.fwhm_rt,
        1.0, // sigma_scale_rt
        params.kernel_size,
        dia_data.rt_index().delta_t(),
    );
    // Parallel iteration over precursor indices with filter_map to collect candidates
    let candidates: Vec<Candidate> = (0..lib.num_precursors())
        .into_par_iter()
        .filter_map(|i| {
            let precursor = lib.get_precursor_filtered(
                i,
                true, // Always filter non-zero intensities for scoring
                true, // Filter Y1 ions by default
                true, // b1, b2, y1 and y2 add signal at many wrong retention times
                params.top_k_fragments,
            );
            search_precursor_generic(
                params,
                dia_data,
                &kernel,
                &precursor,
                params.mass_tolerance,
                params.rt_tolerance,
                params.candidate_count,
            )
        })
        .flatten()
        .collect();
    let end_time = Instant::now();
    let duration = end_time.duration_since(start_time);

    let precursors_per_second = lib.num_precursors() as f32 / duration.as_secs_f32();
    println!("Precursors per second: {precursors_per_second:?}");
    println!("Found {} candidates", candidates.len());

    CandidateCollection::from_vec(candidates)
}

/// Generic precursor search function that works with any type implementing DIADataTrait
fn search_precursor_generic<T: DIADataTrait>(
    params: &SelectionParameters,
    dia_data: &T,
    kernel: &GaussianKernel,
    precursor: &Precursor,
    mass_tolerance: f32,
    rt_tolerance: f32,
    candidate_count: usize,
) -> Option<Vec<Candidate>> {
    let (cycle_start_idx, cycle_stop_idx) =
        dia_data
            .rt_index()
            .get_cycle_idx_limits(precursor.rt, rt_tolerance, params.kernel_size);

    // Validate cycle range
    if cycle_stop_idx <= cycle_start_idx {
        return None;
    }

    // Create dense XIC observation using the filtered precursor fragments
    let dense_xic_obs = DenseXICObservation::new(
        dia_data,
        precursor.mz,
        cycle_start_idx,
        cycle_stop_idx,
        mass_tolerance,
        &precursor.fragment_mz,
    );

    let convolved_xic = convolution(kernel, &dense_xic_obs.dense_xic);

    let mut score = axis_log_dot_product(&convolved_xic, &precursor.fragment_intensity);

    if let Some((scale, df)) = params.rt_prior {
        add_rt_log_prior(
            &mut score,
            &dia_data.rt_index().rt,
            cycle_start_idx,
            precursor.rt,
            scale,
            df,
        );
    }

    let (local_maxima_indices, local_maxima_values) = find_local_maxima(&score, cycle_start_idx);

    // Take top maxima (they're already sorted by value in descending order)
    let max_count = std::cmp::min(candidate_count, local_maxima_indices.len());

    let mut candidates = Vec::new();

    for i in 0..max_count {
        let cycle_center_idx = local_maxima_indices[i];
        let score = local_maxima_values[i];
        // The maxima are in descending score order. Thus the candidates above the cutoff come first, and
        // their ranks start at 0 without gaps.
        if let Some(score_cutoff) = params.score_cutoff {
            if score.is_nan() || score <= score_cutoff {
                break;
            }
        }

        let (cycle_start_idx, cycle_stop_idx) = candidate_cycle_limits(
            cycle_center_idx,
            params.peak_length,
            dia_data.rt_index().len(),
        );

        let candidate = Candidate::new(
            precursor.precursor_idx,
            i,
            score,
            cycle_start_idx,
            cycle_center_idx,
            cycle_stop_idx,
        )
        .with_selection_evidence(selection_evidence(
            &dense_xic_obs.dense_xic,
            cycle_center_idx - dense_xic_obs.cycle_start_idx,
            &precursor.fragment_intensity,
            (dia_data.rt_index().rt[cycle_center_idx] - precursor.rt).abs(),
        ));

        candidates.push(candidate);
    }

    Some(candidates)
}
