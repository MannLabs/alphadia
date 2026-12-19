use numpy::ndarray::{s, Array1, Array2};
use rayon::prelude::*;
use std::cmp::min;
use std::collections::HashSet;
use std::time::Instant;

use crate::candidate::{Candidate, CandidateCollection, SelectionEvidence};
use crate::candidate_admission::{fold_of, AdmissionRule, Example, NUM_REPRESENTATIVE_PRECURSORS};
use crate::convolution::convolution;
use crate::dense_xic_observation::DenseXICObservation;
use crate::kernel::GaussianKernel;
use crate::peak_group_scoring::apex_coincidence::{
    cycle_range, flank_min_distance, fwhm_cycles, half_width, ApexHits,
};
use crate::precursor::Precursor;
use crate::score::axis_log_dot_product;
use crate::speclib_flat::ShortIons;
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
/// the apex to the retention time of the precursor. `fwhm_cycles` is the peak width in cycles, see
/// `apex_coincidence::fwhm_cycles`.
pub(super) fn selection_evidence(
    fragment_xics: &Array2<f32>,
    apex: usize,
    library_intensities: &[f32],
    abs_delta_rt: f32,
    fwhm_cycles: Option<f32>,
) -> SelectionEvidence {
    let (start, stop) = cycle_range(apex, half_width(fwhm_cycles), fragment_xics.ncols());
    let xics_around_apex = fragment_xics.slice(s![.., start..stop]).to_owned();
    let hits = ApexHits::new(
        &xics_around_apex,
        apex - start,
        library_intensities,
        flank_min_distance(fwhm_cycles),
    );
    SelectionEvidence {
        abs_delta_rt,
        apex_coincidence: hits.as_ref().map(ApexHits::features).unwrap_or_default(),
        apex_hits: hits.as_ref().map(ApexHits::measures).unwrap_or_default(),
    }
}

/// Which of the candidates of a precursor selection keeps.
enum Admission<'a> {
    All,
    /// the candidates with a selection score above the value
    ScoreAbove(f32),
    /// the candidates that the rule admits
    ByEvidence(&'a AdmissionRule),
}

impl Admission<'_> {
    /// Whether a candidate of `fold` is kept.
    fn keeps(&self, candidate: &Candidate, fold: usize) -> bool {
        match self {
            Admission::All => true,
            Admission::ScoreAbove(score_cutoff) => candidate.score > *score_cutoff,
            Admission::ByEvidence(rule) => rule.admits(candidate, fold),
        }
    }
}

/// The candidates of the precursors that were selected before the others, without admission.
#[derive(Default)]
struct Preselected {
    /// index in the library of the precursor of each candidate, ascending
    precursor: Vec<usize>,
    candidates: Vec<Candidate>,
}

impl Preselected {
    /// The candidates of precursor `index`. Empty if the precursor was not selected before, or has no candidate.
    fn candidates_of(&self, index: usize) -> &[Candidate] {
        let start = self
            .precursor
            .partition_point(|&precursor| precursor < index);
        let stop = self
            .precursor
            .partition_point(|&precursor| precursor <= index);
        &self.candidates[start..stop]
    }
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
    let admission = match params.score_cutoff {
        Some(score_cutoff) => Admission::ScoreAbove(score_cutoff),
        None => Admission::All,
    };
    search_all_precursors(params, dia_data, lib, &admission, &Preselected::default())
}

/// Selects the candidates of all precursors and keeps about as many as have a score above `score_cutoff`: those
/// that an admission rule admits, see `candidate_admission`.
///
/// The rule is fitted on the candidates of a sample of the library, which are selected first: about
/// `NUM_REPRESENTATIVE_PRECURSORS` precursors at a fixed stride, and the precursors in `identified_precursor_idx`.
/// The best candidates of the identified precursors and the candidates of the decoys at the stride are the
/// examples. If they are too few for a rule, the candidates with a score above `score_cutoff` are kept.
///
/// Only the candidates of the sample are held before the admission. The rule is applied to the candidates of the
/// other precursors as soon as they are found.
pub(super) fn search_with_admission_generic<T: DIADataTrait + Sync>(
    params: &SelectionParameters,
    dia_data: &T,
    lib: &SpecLibFlat,
    score_cutoff: f32,
    identified_precursor_idx: &[usize],
) -> CandidateCollection {
    let kernel = selection_kernel(params, dia_data);
    let stride = lib
        .num_precursors()
        .div_ceil(NUM_REPRESENTATIVE_PRECURSORS)
        .max(1);
    let is_at_stride = |index: usize| index.is_multiple_of(stride);
    let identified: HashSet<usize> = identified_precursor_idx
        .iter()
        .filter_map(|&precursor_idx| lib.position_of(precursor_idx))
        .collect();
    let (precursor, candidates): (Vec<usize>, Vec<Candidate>) = (0..lib.num_precursors())
        .into_par_iter()
        .filter(|&index| is_at_stride(index) || identified.contains(&index))
        .map_init(Precursor::default, |precursor, index| {
            search_precursor(
                params,
                dia_data,
                &kernel,
                lib,
                index,
                precursor,
                &Admission::All,
            )
            .into_iter()
            .map(move |candidate| (index, candidate))
        })
        .flatten_iter()
        .unzip();
    let sample = Preselected {
        precursor,
        candidates,
    };

    let examples: Vec<Example> = sample
        .precursor
        .iter()
        .zip(&sample.candidates)
        .map(|(&index, candidate)| {
            // Rank 0 is the candidate with the best selection score of its precursor.
            if candidate.rank == 0 && identified.contains(&index) {
                Example::Identified
            } else if lib.is_decoy(index) && is_at_stride(index) {
                Example::Decoy
            } else {
                Example::Unlabelled
            }
        })
        .collect();
    let folds: Vec<usize> = sample
        .precursor
        .iter()
        .map(|&index| fold_of(lib.elution_group_idx(index)))
        .collect();
    let is_representative: Vec<bool> = sample
        .precursor
        .iter()
        .map(|&index| is_at_stride(index))
        .collect();

    let rule = AdmissionRule::fit(
        &sample.candidates,
        &examples,
        &folds,
        &is_representative,
        score_cutoff,
    );
    let admission = match &rule {
        Some(rule) => Admission::ByEvidence(rule),
        None => Admission::ScoreAbove(score_cutoff),
    };
    search_all_precursors(params, dia_data, lib, &admission, &sample)
}

/// The kernel that the fragment traces are convolved with.
fn selection_kernel<T: DIADataTrait>(params: &SelectionParameters, dia_data: &T) -> GaussianKernel {
    // fwhm_rt is in seconds, the convolution runs on the cycle grid.
    GaussianKernel::new(
        params.fwhm_rt,
        1.0, // sigma_scale_rt
        params.kernel_size,
        dia_data.rt_index().delta_t(),
    )
}

/// The candidates of all precursors of `lib` that `admission` keeps. A precursor with candidates in `preselected`
/// is not searched again.
fn search_all_precursors<T: DIADataTrait + Sync>(
    params: &SelectionParameters,
    dia_data: &T,
    lib: &SpecLibFlat,
    admission: &Admission,
    preselected: &Preselected,
) -> CandidateCollection {
    let start_time = Instant::now();
    let kernel = selection_kernel(params, dia_data);
    let candidates: Vec<Candidate> = (0..lib.num_precursors())
        .into_par_iter()
        .map_init(Precursor::default, |precursor, index| {
            let found_before = preselected.candidates_of(index);
            if found_before.is_empty() {
                return search_precursor(
                    params, dia_data, &kernel, lib, index, precursor, admission,
                );
            }
            let fold = fold_of(lib.elution_group_idx(index));
            found_before
                .iter()
                .filter(|candidate| admission.keeps(candidate, fold))
                .cloned()
                .collect()
        })
        .flatten_iter()
        .collect();
    let duration = start_time.elapsed();

    let precursors_per_second = lib.num_precursors() as f32 / duration.as_secs_f32();
    println!("Precursors per second: {precursors_per_second:?}");
    println!("Found {} candidates", candidates.len());

    CandidateCollection::from_vec(candidates)
}

/// The candidates of precursor `index` of `lib` that `admission` keeps.
fn search_precursor<T: DIADataTrait>(
    params: &SelectionParameters,
    dia_data: &T,
    kernel: &GaussianKernel,
    lib: &SpecLibFlat,
    index: usize,
    precursor: &mut Precursor,
    admission: &Admission,
) -> Vec<Candidate> {
    lib.fill_precursor_filtered(index, ShortIons::Drop, params.top_k_fragments, precursor);
    let (cycle_start_idx, cycle_stop_idx) = dia_data.rt_index().get_cycle_idx_limits(
        precursor.rt,
        params.rt_tolerance,
        params.kernel_size,
    );

    // Validate cycle range
    if cycle_stop_idx <= cycle_start_idx {
        return Vec::new();
    }

    // Create dense XIC observation using the filtered precursor fragments
    let dense_xic_obs = DenseXICObservation::new(
        dia_data,
        precursor.mz,
        precursor.mobility_filter(params.mobility_tolerance),
        cycle_start_idx,
        cycle_stop_idx,
        params.mass_tolerance,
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
        params.candidate_count,
    );
    let fold = fold_of(lib.elution_group_idx(index));

    let mut candidates = Vec::new();

    for (i, &cycle_center_idx) in peak_indices.iter().enumerate() {
        let score = score[cycle_center_idx - cycle_start_idx];
        // The maxima are in descending score order. Thus the candidates above the cutoff come first, and
        // their ranks start at 0 without gaps.
        if let Admission::ScoreAbove(score_cutoff) = admission {
            if score.is_nan() || score <= *score_cutoff {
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
            fwhm_cycles(Some(params.fwhm_rt), dia_data.rt_index().delta_t()),
        ));

        // The evidence weight does not follow the score order: a later candidate can be admitted when an
        // earlier one is not, and the admitted candidates keep their ranks.
        if admission.keeps(&candidate, fold) {
            candidates.push(candidate);
        }
    }

    candidates
}
