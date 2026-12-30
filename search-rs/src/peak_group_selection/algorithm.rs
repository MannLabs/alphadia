use numpy::ndarray::{s, Array1, Array2, Axis};
use rayon::prelude::*;
use std::borrow::Cow;
use std::cmp::min;
use std::collections::HashSet;
use std::ops::Range;
use std::time::Instant;

use crate::candidate::{Candidate, CandidateCollection};
use crate::convolution::convolution;
use crate::dense_xic_observation::DenseXICObservation;
use crate::kernel::GaussianKernel;
use crate::peak_group_scoring::apex_coincidence::ApexHits;
use crate::peak_group_scoring::flank::{fwhm_cycles, ContextWindow, ContextXic};
use crate::peak_group_scoring::utils::{apex_window, shares};
use crate::precursor::Precursor;
use crate::score::axis_log_dot_product;
use crate::speclib_flat::ShortIons;
use crate::traits::{DIADataTrait, MobilityBinnedXics, MobilityFilter};
use crate::SpecLibFlat;

use super::q_value_cutoff::{q_value_cutoff, CutoffLimits, SampledScore};
use super::score_model::{fold_of, Example, PeakMeasures, ScoreModel};
use super::SelectionParameters;

/// With a q-value cutoff, about this many precursors are sampled at a fixed stride. Their peaks give the decoy
/// examples of the score model and the cutoff. More precursors make both more precise, and more peaks are held until
/// the cutoff is chosen.
const NUM_SAMPLED_PRECURSORS: usize = 1_000_000;

/// Which candidates selection keeps.
#[derive(Clone, Copy, Debug)]
pub(super) enum Selection<'a> {
    /// every candidate, ranked by the dot-product score
    All,
    /// the candidates down to a q-value of the selection score, see `fit_selection_score`
    ByQValue {
        /// precursors that an earlier search identified with high confidence, as indices in the library
        high_confidence_precursor_idx: &'a [usize],
        limits: CutoffLimits,
    },
}

/// Ion mobility bins per mobility peak width (FWHM) in which selection extracts the fragment traces.
///
/// A mobility window of selection is two neighbouring bins, and so one peak width wide. A mobility peak is then within
/// one window wherever it falls between the bins.
const MOBILITY_BINS_PER_FWHM: f32 = 2.0;
const MOBILITY_BINS_PER_WINDOW: usize = 2;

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
    for (j, value) in score.iter_mut().enumerate() {
        *value += student_t_log_prior(rt[start + j] - predicted_rt, scale, df);
    }
}

/// The log density of a Student-t prior with `scale` and `df` at `deviation`, shifted to zero at a deviation of zero.
pub(super) fn student_t_log_prior(deviation: f32, scale: f32, df: f32) -> f32 {
    let deviation = deviation / scale;
    -0.5 * (df + 1.0) * (1.0 + deviation * deviation / df).ln()
}

/// The selection score of every cycle in its best mobility window, and the window of each cycle.
///
/// The windows are `MOBILITY_BINS_PER_WINDOW` neighbouring bins of `binned`, as ranges of bins. The score of a window
/// is the dot-product score of its summed fragment traces plus `window_log_prior` of the window. Without bins there is
/// no window, and the score is empty.
pub(super) fn best_window_score(
    kernel: &GaussianKernel,
    binned: &MobilityBinnedXics,
    fragment_intensity: &[f32],
    window_log_prior: impl Fn(&Range<usize>) -> f32,
) -> (Array1<f32>, Vec<Range<usize>>) {
    let num_bins = binned.scans.len();
    if num_bins == 0 {
        return (Array1::zeros(0), Vec::new());
    }
    let convolved: Vec<Array2<f32>> = binned
        .xics
        .axis_iter(Axis(0))
        .map(|bin| convolution(kernel, &bin.to_owned()))
        .collect();
    let num_cycles = binned.xics.dim().2;
    let mut best = Array1::from_elem(num_cycles, f32::NEG_INFINITY);
    let mut best_window = vec![0..0; num_cycles];
    for first in 0..num_bins.saturating_sub(MOBILITY_BINS_PER_WINDOW - 1).max(1) {
        let window = first..(first + MOBILITY_BINS_PER_WINDOW).min(num_bins);
        let window_xic = convolved[window.clone()]
            .iter()
            .fold(Array2::zeros(convolved[first].raw_dim()), |sum, bin| {
                sum + bin
            });
        let prior = window_log_prior(&window);
        let score = axis_log_dot_product(&window_xic, fragment_intensity);
        for (cycle, &value) in score.iter().enumerate() {
            if value + prior > best[cycle] {
                best[cycle] = value + prior;
                best_window[cycle] = window.clone();
            }
        }
    }
    (best, best_window)
}

/// The fragment traces (fragments x cycles) that selection scores a precursor on.
enum Traces {
    /// the traces over the whole search window, for data without ion mobility
    Dense(Array2<f32>),
    /// the traces per ion mobility bin, and the bins of the best mobility window of every cycle
    Binned {
        binned: MobilityBinnedXics,
        windows: Vec<Range<usize>>,
    },
}

impl Traces {
    /// The traces that the score of column `offset` is from.
    fn xic_at(&self, offset: usize) -> Cow<'_, Array2<f32>> {
        match self {
            Traces::Dense(xic) => Cow::Borrowed(xic),
            Traces::Binned { binned, windows } => Cow::Owned(
                binned
                    .xics
                    .slice(s![windows[offset].clone(), .., ..])
                    .sum_axis(Axis(0)),
            ),
        }
    }

    /// The scans of the mobility window that the score of column `offset` is from. None without ion mobility.
    fn scans_at(&self, offset: usize) -> Option<Range<usize>> {
        match self {
            Traces::Dense(_) => None,
            Traces::Binned { binned, windows } => Some(window_scans(binned, &windows[offset])),
        }
    }
}

/// The scans of the mobility bins `bins` of `binned`.
fn window_scans(binned: &MobilityBinnedXics, bins: &Range<usize>) -> Range<usize> {
    binned.scans[bins.start].start..binned.scans[bins.end - 1].end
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

/// The apex hits of a peak with its apex in column `apex` of `fragment_xics`, see `apex_coincidence`.
///
/// `fragment_xics` holds the traces (fragments x cycles) that selection extracted over the retention time
/// tolerance, and `library_intensities` holds one value per fragment. The hits are read in the cycles of the
/// apex-coincidence block around the apex. `fwhm_cycles` is the peak width in cycles, see `flank::fwhm_cycles`.
pub(super) fn apex_hits(
    fragment_xics: &Array2<f32>,
    apex: usize,
    library_intensities: &[f32],
    fwhm_cycles: Option<f32>,
) -> Option<ApexHits> {
    let window = ContextWindow::new(fwhm_cycles);
    let (start, stop) = apex_window(apex, window.half_width, fragment_xics.ncols());
    let xics = fragment_xics.slice(s![.., start..stop]).to_owned();
    ApexHits::new(
        &ContextXic::new(xics, apex - start, window.flank_min_distance),
        &shares(library_intensities),
    )
}

/// A separate peak of a precursor, before selection scores it.
struct Peak {
    /// the cycle of the apex
    cycle_center: usize,
    /// the scans of the mobility window of the peak, None for data without ion mobility
    scans: Option<Range<usize>>,
    measures: PeakMeasures,
}

/// The score of the candidates and the cutoff that a kept candidate is above.
struct SelectionScore<'a> {
    /// the fitted score model, or None for the dot-product score
    model: Option<&'a ScoreModel>,
    /// in the units of the score. None keeps all candidates.
    cutoff: Option<f32>,
}

impl SelectionScore<'_> {
    /// The candidates of the separate peaks of a precursor of `fold`: the peaks with a score above the cutoff,
    /// ranked by their score from 0.
    fn candidates(
        &self,
        peaks: &[Peak],
        precursor_idx: usize,
        fold: usize,
        peak_length: usize,
        num_cycles: usize,
    ) -> Vec<Candidate> {
        let mut scored: Vec<(f32, &Peak)> = peaks
            .iter()
            .map(|peak| {
                let score = match self.model {
                    Some(model) => model.score(&peak.measures, fold),
                    None => peak.measures.dot_product_score(),
                };
                (score, peak)
            })
            .collect();
        // descending, NaN last; the sort is stable, so peaks of equal score keep their dot-product order
        scored.sort_by(|(a, _), (b, _)| a.is_nan().cmp(&b.is_nan()).then(b.total_cmp(a)));
        scored
            .into_iter()
            .take_while(|&(score, _)| self.cutoff.is_none_or(|cutoff| score > cutoff))
            .enumerate()
            .map(|(rank, (score, peak))| {
                let (cycle_start, cycle_stop) =
                    candidate_cycle_limits(peak.cycle_center, peak_length, num_cycles);
                let candidate = Candidate::new(
                    precursor_idx,
                    rank,
                    score,
                    cycle_start,
                    peak.cycle_center,
                    cycle_stop,
                );
                match &peak.scans {
                    Some(scans) => candidate.with_scans(scans.clone()),
                    None => candidate,
                }
            })
            .collect()
    }
}

/// The peaks of the precursors of a sample of the library.
#[derive(Default)]
struct SampledPeaks {
    /// index in the library of the precursor of each peak, ascending
    precursor: Vec<usize>,
    peaks: Vec<Peak>,
}

impl SampledPeaks {
    /// The peaks of precursor `index`. Empty if the precursor was not sampled, or has no peak.
    fn peaks_of(&self, index: usize) -> &[Peak] {
        let start = self
            .precursor
            .partition_point(|&precursor| precursor < index);
        let stop = self
            .precursor
            .partition_point(|&precursor| precursor <= index);
        &self.peaks[start..stop]
    }
}

/// The selection score of a run and its cutoff.
struct FittedSelectionScore {
    /// the fitted score model, or None for the dot-product score
    model: Option<ScoreModel>,
    /// None keeps all candidates
    cutoff: Option<f32>,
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

/// Selects the candidates of the precursors of `lib`, see `Selection`.
///
/// With `Selection::ByQValue`, selection first fits the selection score and its cutoff on a sample of the library,
/// see `fit_selection_score`.
pub(super) fn search_generic<T: DIADataTrait + Sync>(
    params: &SelectionParameters,
    dia_data: &T,
    lib: &SpecLibFlat,
    selection: Selection,
) -> CandidateCollection {
    let start_time = Instant::now();
    let kernel = selection_kernel(params, dia_data);
    let (fitted, sample) = match selection {
        Selection::All => (
            FittedSelectionScore {
                model: None,
                cutoff: None,
            },
            SampledPeaks::default(),
        ),
        Selection::ByQValue {
            high_confidence_precursor_idx,
            limits,
        } => fit_selection_score(
            params,
            dia_data,
            &kernel,
            lib,
            high_confidence_precursor_idx,
            limits,
        ),
    };
    let score = SelectionScore {
        model: fitted.model.as_ref(),
        cutoff: fitted.cutoff,
    };

    let num_cycles = dia_data.rt_index().len();
    let candidates: Vec<Candidate> = (0..lib.num_precursors())
        .into_par_iter()
        .map_init(Precursor::default, |precursor, index| {
            let sampled = sample.peaks_of(index);
            let found;
            let peaks = if sampled.is_empty() {
                let measure_apex = score.model.is_some();
                found = find_peaks(
                    params,
                    dia_data,
                    &kernel,
                    lib,
                    index,
                    precursor,
                    measure_apex,
                );
                &found
            } else {
                sampled
            };
            score.candidates(
                peaks,
                lib.precursor_idx_at(index),
                fold_of(lib.elution_group_idx_at(index)),
                params.peak_length,
                num_cycles,
            )
        })
        .flatten_iter()
        .collect();
    let duration = start_time.elapsed();

    let precursors_per_second = lib.num_precursors() as f32 / duration.as_secs_f32();
    println!("Precursors per second: {precursors_per_second:?}");
    println!("Found {} candidates", candidates.len());

    CandidateCollection::from_vec(candidates)
}

/// Fits the selection score and its cutoff on the peaks of a sample of the library, and returns them with the peaks
/// of the sample.
///
/// The sample is about `NUM_SAMPLED_PRECURSORS` precursors at a fixed stride and the precursors in
/// `high_confidence_precursor_idx`. The best peaks of the high-confidence precursors and the peaks of the decoys at
/// the stride are the examples of the score model. If they are too few for a model, the selection score is the
/// dot-product score. Either way, the cutoff is the q-value cutoff of the score on the peaks at the stride, see
/// `q_value_cutoff`.
fn fit_selection_score<T: DIADataTrait + Sync>(
    params: &SelectionParameters,
    dia_data: &T,
    kernel: &GaussianKernel,
    lib: &SpecLibFlat,
    high_confidence_precursor_idx: &[usize],
    limits: CutoffLimits,
) -> (FittedSelectionScore, SampledPeaks) {
    let stride = lib.num_precursors().div_ceil(NUM_SAMPLED_PRECURSORS).max(1);
    let is_at_stride = |index: usize| index.is_multiple_of(stride);
    let high_confidence: HashSet<usize> = high_confidence_precursor_idx
        .iter()
        .filter_map(|&precursor_idx| lib.position_of(precursor_idx))
        .collect();
    let (precursor, peaks): (Vec<usize>, Vec<Peak>) = (0..lib.num_precursors())
        .into_par_iter()
        .filter(|&index| is_at_stride(index) || high_confidence.contains(&index))
        .map_init(Precursor::default, |precursor, index| {
            find_peaks(params, dia_data, kernel, lib, index, precursor, true)
                .into_iter()
                .map(move |peak| (index, peak))
        })
        .flatten_iter()
        .unzip();

    let examples: Vec<Example> = (0..peaks.len())
        .map(|i| {
            let index = precursor[i];
            // The peaks of a precursor are in descending dot-product score.
            let is_best = i == 0 || precursor[i - 1] != index;
            if is_best && high_confidence.contains(&index) {
                Example::HighConfidence
            } else if lib.is_decoy_at(index) && is_at_stride(index) {
                Example::Decoy
            } else {
                Example::Unlabelled
            }
        })
        .collect();
    let folds: Vec<usize> = precursor
        .iter()
        .map(|&index| fold_of(lib.elution_group_idx_at(index)))
        .collect();
    let measures: Vec<PeakMeasures> = peaks.iter().map(|peak| peak.measures).collect();
    let sample = SampledPeaks { precursor, peaks };

    let model = ScoreModel::fit(&measures, &examples, &folds);
    if model.is_none() {
        println!(
            "Too few examples for a selection score model: selection keeps the dot-product score"
        );
    }
    let score_of = |i: usize| match &model {
        Some(model) => model.score(&measures[i], folds[i]),
        None => measures[i].dot_product_score(),
    };
    let sampled: Vec<SampledScore> = (0..measures.len())
        .filter(|&i| is_at_stride(sample.precursor[i]))
        .map(|i| SampledScore {
            score: score_of(i),
            precursor: sample.precursor[i],
            is_decoy: lib.is_decoy_at(sample.precursor[i]),
        })
        .collect();
    let high_confidence_scores: Vec<f32> = (0..measures.len())
        .filter(|&i| examples[i] == Example::HighConfidence)
        .map(score_of)
        .collect();
    let cutoff = q_value_cutoff(&sampled, &high_confidence_scores, limits);
    println!(
        "Selection cutoff at a q-value of {} (at most {:?} of the candidates): {cutoff}",
        limits.max_q_value, limits.max_share_of_peaks
    );
    (
        FittedSelectionScore {
            model,
            cutoff: cutoff.cutoff,
        },
        sample,
    )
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

/// The separate peaks of precursor `index` of `lib`, at most `params.candidate_count`, in descending dot-product
/// score. Their apex measures are computed only with `measure_apex`, and are 0 without.
fn find_peaks<T: DIADataTrait>(
    params: &SelectionParameters,
    dia_data: &T,
    kernel: &GaussianKernel,
    lib: &SpecLibFlat,
    index: usize,
    precursor: &mut Precursor,
    measure_apex: bool,
) -> Vec<Peak> {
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

    // On data with ion mobility, the traces are extracted in mobility bins, and every cycle scores in its best
    // window of the bins. The mobility prior weighs the windows by their distance from the search mobility.
    let search_mobility = precursor.mobility_filter(params.mobility_tolerance);
    let binned = dia_data.mobility_binned_xics(
        precursor.mz,
        search_mobility,
        params.fwhm_mobility / MOBILITY_BINS_PER_FWHM,
        &precursor.fragment_mz,
        cycle_start_idx,
        cycle_stop_idx,
        params.mass_tolerance,
    );
    let (mut score, traces) = match binned {
        Some(binned) => {
            // A precursor without a library mobility has no deviation to weigh.
            let window_log_prior = |bins: &Range<usize>| {
                let Some((scale, df)) = params
                    .mobility_prior
                    .filter(|_| !precursor.mobility.is_nan())
                else {
                    return 0.0;
                };
                match dia_data.scans_mobility_filter(window_scans(&binned, bins)) {
                    Some(MobilityFilter::Window { mobility, .. }) => {
                        student_t_log_prior(mobility - precursor.mobility, scale, df)
                    }
                    _ => 0.0,
                }
            };
            let (score, windows) = best_window_score(
                kernel,
                &binned,
                &precursor.fragment_intensity,
                window_log_prior,
            );
            (score, Traces::Binned { binned, windows })
        }
        None => {
            let dense_xic = DenseXICObservation::new(
                dia_data,
                precursor.mz,
                search_mobility,
                cycle_start_idx,
                cycle_stop_idx,
                params.mass_tolerance,
                &precursor.fragment_mz,
            )
            .dense_xic;
            let convolved_xic = convolution(kernel, &dense_xic);
            let score = axis_log_dot_product(&convolved_xic, &precursor.fragment_intensity);
            (score, Traces::Dense(dense_xic))
        }
    };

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
    let fwhm_cycles = fwhm_cycles(Some(params.fwhm_rt), dia_data.rt_index().delta_t());
    peak_indices
        .into_iter()
        .map(|cycle_center| {
            let offset = cycle_center - cycle_start_idx;
            let hits = measure_apex
                .then(|| {
                    apex_hits(
                        &traces.xic_at(offset),
                        offset,
                        &precursor.fragment_intensity,
                        fwhm_cycles,
                    )
                })
                .flatten();
            Peak {
                cycle_center,
                scans: traces.scans_at(offset),
                measures: PeakMeasures::new(
                    score[cycle_center - cycle_start_idx],
                    (dia_data.rt_index().rt[cycle_center] - precursor.rt).abs(),
                    hits.as_ref(),
                ),
            }
        })
        .collect()
}
