use numpy::ndarray::{s, Array1, Array2, Axis};
use rayon::prelude::*;
use std::cmp::min;
use std::collections::HashSet;
use std::ops::Range;
use std::time::Instant;

use crate::candidate::{Candidate, CandidateCollection};
use crate::convolution::convolution;
use crate::dense_xic_observation::{DenseXICObservation, XicExtractor};
use crate::kernel::GaussianKernel;
use crate::precursor::Precursor;
use crate::score::axis_log_dot_product;
use crate::speclib_flat::ShortIons;
use crate::traits::{DIADataTrait, MobilityBinnedXics, MobilityFilter};
use crate::SpecLibFlat;

use super::apex_features::{
    apex_features, ApexFeatures, PrecursorTraces, ScanTotals, MZ_REACH, RT_ERROR,
};
use super::mobility_features::{mobility_features, MobilityFeatures, MOBILITY_ERROR};
use super::q_value_cutoff::{q_value_cutoff, CutoffLimits, SampledScore};
use super::ranker::{fold_of, Label, PeakFeatures, Peaks, Ranker};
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
    /// the traces over the whole search window, for data without ion mobility, and their intensity-weighted m/z if
    /// the apex features are measured
    Dense {
        xic: Array2<f32>,
        mz: Option<Array2<f32>>,
    },
    /// the traces per ion mobility bin, and the bins of the best mobility window of every cycle
    Binned {
        binned: MobilityBinnedXics,
        windows: Vec<Range<usize>>,
    },
}

impl Traces {
    /// The mobility features of the peaks of `precursor` with their apexes at the columns `apexes`. None without ion
    /// mobility.
    fn mobility_features<T: DIADataTrait>(
        &self,
        dia_data: &T,
        precursor: &Precursor,
        apexes: &[usize],
    ) -> Option<Vec<MobilityFeatures>> {
        let Traces::Binned { binned, windows } = self else {
            return None;
        };
        let bin_mobility: Vec<f32> = binned
            .scans
            .iter()
            .map(
                |scans| match dia_data.scans_mobility_filter(scans.clone()) {
                    Some(MobilityFilter::Window { mobility, .. }) => mobility,
                    _ => f32::NAN,
                },
            )
            .collect();
        Some(
            apexes
                .iter()
                .map(|&apex| {
                    mobility_features(
                        &binned.xics,
                        &bin_mobility,
                        &windows[apex],
                        apex,
                        &precursor.fragment_intensity,
                        precursor.mobility,
                    )
                })
                .collect(),
        )
    }

    /// The scans of the mobility window that the score of column `offset` is from. None without ion mobility.
    fn scans_at(&self, offset: usize) -> Option<Range<usize>> {
        match self {
            Traces::Dense { .. } => None,
            Traces::Binned { binned, windows } => Some(window_scans(binned, &windows[offset])),
        }
    }
}

/// The scans of the mobility bins `bins` of `binned`.
fn window_scans(binned: &MobilityBinnedXics, bins: &Range<usize>) -> Range<usize> {
    binned.scans[bins.start].start..binned.scans[bins.end - 1].end
}

/// The traces of the fragments of `precursor` (fragments x cycles) in `cycles` within `mobility`, and their
/// intensity-weighted m/z.
fn traces_with_mz<T: DIADataTrait>(
    dia_data: &T,
    precursor: &Precursor,
    mobility: MobilityFilter,
    cycles: Range<usize>,
    mass_tolerance: f32,
) -> (Array2<f32>, Array2<f32>) {
    let extractor = XicExtractor::new(
        dia_data,
        precursor.mz,
        mobility,
        cycles.start,
        cycles.end,
        mass_tolerance,
    );
    let shape = (precursor.fragment_mz.len(), extractor.num_cycles());
    let mut xic = Array2::zeros(shape);
    let mut mz = Array2::zeros(shape);
    extractor.fill_rows_with_mz(
        &mut xic,
        &mut mz,
        precursor.fragment_mz.iter().copied().enumerate(),
    );
    (xic, mz)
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

/// A separate peak of a precursor, before selection scores it.
struct Peak {
    /// the cycle of the apex
    cycle_center: usize,
    /// the scans of the mobility window of the peak, None for data without ion mobility
    scans: Option<Range<usize>>,
    dot_product_score: f32,
    /// None if they were not measured, or the precursor has no fragments
    features: Option<PeakFeatures>,
}

/// What selection needs to measure the apex features of peaks.
struct FeatureContext<T: DIADataTrait> {
    scan_totals: ScanTotals<T>,
    ms1_mass_tolerance: f32,
}

/// The robust spread of the errors `abs_errors` (absolute values) in their unit: the median absolute error scaled to
/// the standard deviation of a normal distribution.
fn robust_spread(mut abs_errors: Vec<f32>) -> f32 {
    const MAD_TO_SIGMA: f32 = 1.4826;
    if abs_errors.is_empty() {
        return 0.0;
    }
    let middle = abs_errors.len() / 2;
    let (_, median, _) = abs_errors.select_nth_unstable_by(middle, f32::total_cmp);
    MAD_TO_SIGMA * *median
}

/// The score of the candidates and the cutoff that a kept candidate is above.
struct SelectionScore<'a> {
    /// the fitted ranker, or None for the dot-product score
    model: Option<&'a Ranker>,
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
        let scores: Vec<f32> = match self.model {
            Some(model) => {
                let features: Vec<PeakFeatures> =
                    peaks.iter().filter_map(|peak| peak.features).collect();
                // the features of a precursor are measured for all its peaks or for none
                if features.len() == peaks.len() {
                    model.scores(&features, fold)
                } else {
                    vec![f32::NEG_INFINITY; peaks.len()]
                }
            }
            None => peaks.iter().map(|peak| peak.dot_product_score).collect(),
        };
        let mut scored: Vec<(f32, &Peak)> = scores.into_iter().zip(peaks).collect();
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
    /// the fitted ranker, or None for the dot-product score
    model: Option<Ranker>,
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
    let feature_context = FeatureContext {
        scan_totals: ScanTotals::new(dia_data),
        ms1_mass_tolerance: params.ms1_mass_tolerance,
    };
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
            &feature_context,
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
                found = find_peaks(
                    params,
                    dia_data,
                    &kernel,
                    lib,
                    index,
                    precursor,
                    score.model.is_some().then_some(&feature_context),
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
/// `high_confidence_precursor_idx`. The high-confidence precursors and the decoys at the stride are the examples of
/// the ranker. If they are too few, the selection score is the dot-product score. Either way, the cutoff is the
/// q-value cutoff of the score on the peaks at the stride, see `q_value_cutoff`.
fn fit_selection_score<T: DIADataTrait + Sync>(
    params: &SelectionParameters,
    dia_data: &T,
    kernel: &GaussianKernel,
    feature_context: &FeatureContext<T>,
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
            find_peaks(
                params,
                dia_data,
                kernel,
                lib,
                index,
                precursor,
                Some(feature_context),
            )
            .into_iter()
            .map(move |peak| (index, peak))
        })
        .flatten_iter()
        .unzip();

    let sample = SampledPeaks { precursor, peaks };

    // the precursors of the sample, each with its peaks `first[p]..first[p + 1]`
    let mut first = Vec::new();
    let mut sampled_precursors: Vec<usize> = Vec::new();
    for (i, &index) in sample.precursor.iter().enumerate() {
        if i == 0 || sample.precursor[i - 1] != index {
            sampled_precursors.push(index);
            first.push(i);
        }
    }
    first.push(sample.precursor.len());
    let labels: Vec<Label> = sampled_precursors
        .iter()
        .map(|&index| {
            if high_confidence.contains(&index) {
                Label::HighConfidence
            } else if lib.is_decoy_at(index) && is_at_stride(index) {
                Label::Decoy
            } else {
                Label::Unlabelled
            }
        })
        .collect();
    let precursor_folds: Vec<usize> = sampled_precursors
        .iter()
        .map(|&index| fold_of(lib.elution_group_idx_at(index)))
        .collect();
    // The peaks of a precursor are in descending dot-product score: the RT and mobility spreads are those of the best
    // peaks of the high-confidence precursors.
    let best_high_confidence: Vec<PeakFeatures> = (0..sampled_precursors.len())
        .filter(|&p| labels[p] == Label::HighConfidence)
        .filter_map(|p| sample.peaks[first[p]].features)
        .collect();
    let rt_errors: Vec<f32> = best_high_confidence
        .iter()
        .map(|f| f.apex.0[RT_ERROR])
        .collect();
    // In the MBR search the library holds the retention times observed in the first search, so the high-confidence
    // precursors lie almost exactly on them. An RT error below the peak width says nothing, so the spread is at
    // least the peak width.
    let rt_sigma = robust_spread(rt_errors).max(params.fwhm_rt);
    let features: Vec<PeakFeatures> = sample
        .peaks
        .iter()
        .map(|peak| {
            peak.features
                .expect("the features of sampled peaks are measured")
        })
        .collect();
    // A run has mobility features for all its peaks or for none. The floor of the spread is the peak width, as for
    // the retention time.
    let mobility_errors: Vec<f32> = best_high_confidence
        .iter()
        .filter_map(|f| f.mobility.map(|mobility| mobility.0[MOBILITY_ERROR]))
        .collect();
    let has_mobility = !features.is_empty() && features.iter().all(|f| f.mobility.is_some());
    let mobility_sigma =
        has_mobility.then(|| robust_spread(mobility_errors).max(params.fwhm_mobility));
    let model = Ranker::fit(
        &Peaks {
            features: &features,
            first: &first,
            labels: &labels,
            folds: &precursor_folds,
        },
        rt_sigma,
        mobility_sigma,
    );
    match (&model, mobility_sigma) {
        (Some(_), Some(mobility_sigma)) => println!(
            "Selection ranker fitted with mobility inputs, retention time spread {rt_sigma:.2} s, mobility spread \
             {mobility_sigma:.4} 1/K0"
        ),
        (Some(_), None) => {
            println!("Selection ranker fitted, retention time spread {rt_sigma:.2} s")
        }
        (None, _) => println!(
            "Too few examples for the selection ranker: selection keeps the dot-product score"
        ),
    }
    let scores: Vec<f32> = match &model {
        Some(model) => (0..sampled_precursors.len())
            .into_par_iter()
            .flat_map_iter(|p| model.scores(&features[first[p]..first[p + 1]], precursor_folds[p]))
            .collect(),
        None => sample
            .peaks
            .iter()
            .map(|peak| peak.dot_product_score)
            .collect(),
    };
    let score_of = |i: usize| scores[i];
    let sampled: Vec<SampledScore> = (0..sample.peaks.len())
        .filter(|&i| is_at_stride(sample.precursor[i]))
        .map(|i| SampledScore {
            score: score_of(i),
            precursor: sample.precursor[i],
            is_decoy: lib.is_decoy_at(sample.precursor[i]),
        })
        .collect();
    let cutoff = q_value_cutoff(&sampled, limits);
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
/// score. Their apex features are measured only with `features`, and are None without.
fn find_peaks<T: DIADataTrait>(
    params: &SelectionParameters,
    dia_data: &T,
    kernel: &GaussianKernel,
    lib: &SpecLibFlat,
    index: usize,
    precursor: &mut Precursor,
    features: Option<&FeatureContext<T>>,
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
            // the features read the m/z of the peaks too
            let (xic, mz) = match features {
                Some(_) => {
                    let (xic, mz) = traces_with_mz(
                        dia_data,
                        precursor,
                        search_mobility,
                        cycle_start_idx..cycle_stop_idx,
                        params.mass_tolerance,
                    );
                    (xic, Some(mz))
                }
                None => {
                    let xic = DenseXICObservation::new(
                        dia_data,
                        precursor.mz,
                        search_mobility,
                        cycle_start_idx,
                        cycle_stop_idx,
                        params.mass_tolerance,
                        &precursor.fragment_mz,
                    )
                    .dense_xic;
                    (xic, None)
                }
            };
            let convolved_xic = convolution(kernel, &xic);
            let score = axis_log_dot_product(&convolved_xic, &precursor.fragment_intensity);
            (score, Traces::Dense { xic, mz })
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
    let apexes: Vec<usize> = peak_indices.iter().map(|&c| c - cycle_start_idx).collect();
    let mut measured: Vec<Option<PeakFeatures>> = vec![None; apexes.len()];
    if let Some(context) = features {
        let measure = |xic: &Array2<f32>, mz: &Array2<f32>, mobility: MobilityFilter| {
            let precursor_traces = PrecursorTraces {
                precursor,
                charge: lib.charge_at(index),
                xic,
                mz,
                cycle_start: cycle_start_idx,
                mobility,
                mass_tolerance: params.mass_tolerance,
                ms1_mass_tolerance: context.ms1_mass_tolerance,
            };
            apex_features(dia_data, &context.scan_totals, &precursor_traces, &apexes)
        };
        let values: Vec<ApexFeatures> = match &traces {
            Traces::Dense { xic, mz } => measure(
                xic,
                mz.as_ref().expect("the m/z is extracted with the features"),
                search_mobility,
            ),
            Traces::Binned { binned, windows } => {
                // The peaks of a precursor lie in few mobility windows. The traces of a window are the sum of its
                // bins, and the features of all peaks are measured on them, so that a peak is compared with the other
                // peaks in its own window. The features read the m/z only next to an apex, so it is extracted only
                // there, for the peaks of the window.
                let mut of_window: Vec<(Range<usize>, Vec<ApexFeatures>)> = Vec::new();
                let mut values = Vec::with_capacity(apexes.len());
                for (peak, &apex) in apexes.iter().enumerate() {
                    let scans = traces.scans_at(apex).expect("binned traces have scans");
                    let known = of_window.iter().position(|(window, _)| *window == scans);
                    let window = known.unwrap_or_else(|| {
                        let mobility = dia_data
                            .scans_mobility_filter(scans.clone())
                            .unwrap_or(search_mobility);
                        let xic = binned
                            .xics
                            .slice(s![windows[apex].clone(), .., ..])
                            .sum_axis(Axis(0));
                        let mut mz = Array2::zeros(xic.raw_dim());
                        let in_window =
                            |other: &&usize| traces.scans_at(**other).as_ref() == Some(&scans);
                        for &other in apexes.iter().filter(in_window) {
                            let near = other.saturating_sub(MZ_REACH)
                                ..(other + MZ_REACH + 1).min(xic.ncols());
                            let (_, near_mz) = traces_with_mz(
                                dia_data,
                                precursor,
                                mobility,
                                cycle_start_idx + near.start..cycle_start_idx + near.end,
                                params.mass_tolerance,
                            );
                            mz.slice_mut(s![.., near]).assign(&near_mz);
                        }
                        of_window.push((scans, measure(&xic, &mz, mobility)));
                        of_window.len() - 1
                    });
                    values.extend(of_window[window].1.get(peak).copied());
                }
                values
            }
        };
        // without library intensities there are no features, and the ranker cannot score the peaks
        if values.len() != apexes.len() {
            return Vec::new();
        }
        let mobility = traces.mobility_features(dia_data, precursor, &apexes);
        measured = values
            .into_iter()
            .enumerate()
            .map(|(peak, apex)| {
                Some(PeakFeatures {
                    apex,
                    mobility: mobility.as_ref().map(|mobility| mobility[peak]),
                })
            })
            .collect();
    }
    peak_indices
        .into_iter()
        .zip(measured)
        .map(|(cycle_center, features)| Peak {
            cycle_center,
            scans: traces.scans_at(cycle_center - cycle_start_idx),
            dot_product_score: score[cycle_center - cycle_start_idx],
            features,
        })
        .collect()
}
