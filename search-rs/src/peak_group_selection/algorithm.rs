use numpy::ndarray::Array1;
use rayon::prelude::*;
use std::cmp::min;
use std::time::Instant;

use crate::candidate::{Candidate, CandidateCollection};
use crate::convolution::convolution;
use crate::dense_xic_observation::DenseXICObservation;
use crate::kernel::GaussianKernel;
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

/// The first `count` maxima that are separate peaks, in the order of `maxima_indices`.
///
/// `maxima_indices` holds the local maxima of `score` in descending score order (see `find_local_maxima`).
/// The value `score[j]` belongs to the index `offset + j`. A maximum is a separate peak if the score falls by
/// `min_prominence` or more below it between it and each better separate peak.
///
/// The tail of an abundant peptide gives small maxima on a slowly falling score. They have no such valley towards
/// the peak, so they are not candidates of their own.
pub(super) fn separate_peaks(
    score: &Array1<f32>,
    maxima_indices: &[usize],
    offset: usize,
    min_prominence: f32,
    count: usize,
) -> Vec<usize> {
    let mut peaks: Vec<usize> = Vec::with_capacity(count.min(maxima_indices.len()));
    for &index in maxima_indices {
        if peaks.len() == count {
            break;
        }
        let valley_limit = score[index - offset] - min_prominence;
        let is_separate = peaks.iter().all(|&better| {
            let (from, to) = (index.min(better) - offset, index.max(better) - offset);
            (from + 1..to).any(|between| score[between] <= valley_limit)
        });
        if is_separate {
            peaks.push(index);
        }
    }
    peaks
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
    // Parallel iteration over precursor indices. Each rayon job reuses the memory of one precursor for all its precursors.
    let candidates: Vec<Candidate> = (0..lib.num_precursors())
        .into_par_iter()
        .map_init(Precursor::default, |precursor, i| {
            lib.fill_precursor_filtered(
                i,
                true, // Always filter non-zero intensities for scoring
                true, // Filter Y1 ions by default
                true, // b1, b2, y1 and y2 add signal at many wrong retention times
                params.top_k_fragments,
                precursor,
            );
            search_precursor_generic(
                params,
                dia_data,
                &kernel,
                precursor,
                params.mass_tolerance,
                params.rt_tolerance,
                params.candidate_count,
            )
        })
        .flatten_iter()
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
) -> Vec<Candidate> {
    let (cycle_start_idx, cycle_stop_idx) =
        dia_data
            .rt_index()
            .get_cycle_idx_limits(precursor.rt, rt_tolerance, params.kernel_size);

    // Validate cycle range
    if cycle_stop_idx <= cycle_start_idx {
        return Vec::new();
    }

    // Create dense XIC observation using the filtered precursor fragments
    let dense_xic_obs = DenseXICObservation::new(
        dia_data,
        precursor.mz,
        precursor.mobility_filter(),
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

    let (local_maxima_indices, _) = find_local_maxima(&score, cycle_start_idx);
    let peak_indices = separate_peaks(
        &score,
        &local_maxima_indices,
        cycle_start_idx,
        params.min_prominence,
        candidate_count,
    );

    let mut candidates = Vec::new();

    for (i, &cycle_center_idx) in peak_indices.iter().enumerate() {
        let score = score[cycle_center_idx - cycle_start_idx];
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
        );

        candidates.push(candidate);
    }

    candidates
}
