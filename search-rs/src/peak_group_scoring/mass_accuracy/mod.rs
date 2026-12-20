//! Fragment mass-accuracy block (final feature set only).
//!
//! The mass tolerance is set by the faint ions: an ion seen with a few charges is measured to a few ppm, a bright one
//! to well under 1 ppm. A mean absolute error inside the tolerance treats both alike. This block scores the mass error
//! of each fragment hit at the apex scan against what a real fragment of that intensity and ion length shows in this
//! run.
//!
//! The hits are binned by intensity (`NUM_INTENSITY_BINS` quantile bins) and by ion length (`ion_class`): a chance
//! hit on a short ion is mostly a real ion of the same composition, so it is as accurate as a real fragment, while a
//! chance hit on a long ion falls anywhere in the tolerance. Per cell, the error histogram of the hits of the
//! reference candidates (the best-ranked candidates with the highest selection scores: mostly real peptides) over
//! that of the hits of all candidates (mostly chance) is the likelihood ratio of a hit. Targets and decoys enter
//! alike, so the model is the same for every candidate (`MassModel`).
//! - `mass_llr_apex`: sum of the log ratios of the candidate's apex hits, in nats.
//! - `mass_llr_expected`: that sum for a real peptide with hits of the same intensities and ion lengths, on average.
//! - `mass_llr_z`: (`mass_llr_apex` - `mass_llr_expected`) over the spread of the sum of a real peptide: whether the
//!   hits are as accurate as real hits of their intensity. It does not grow with the number or the brightness of the
//!   hits, so a faint real peptide scores like a bright one.
//!
//! The second part reads the peaks around each fragment in a window `WIDE_TOLERANCE_FACTOR` times the mass tolerance
//! at the apex scan (`PeakGroupObservation::apex_wide_peaks`): the peaks beside the tolerance window measure how
//! crowded the spectrum is around the candidate's fragments, which is the chance level of its hits.
//! - `mass_near_misses`: fragments with peaks in the wide window but none within the tolerance.
//! - `mass_side_density`: log10 of the peaks beside the tolerance window per ppm and fragment.
//! - `mass_hit_excess`: fragments with a peak inside the tolerance window minus the number that this density gives by
//!   chance.
//! - `mass_hit_surprise`: the hits times the surprisal of one chance hit at this density, in nats: a hit in a quiet
//!   spectrum counts more than one in a crowded spectrum.
//!
//! Each candidate keeps a small `MassEvidence` (its apex hits); the cross-candidate step of the block
//! (`set_cross_candidate_fields`) fits the model on the evidence of all candidates and fills the first three values.
//! All values are finite.

use numpy::ndarray::Array2;
use rayon::prelude::*;

use crate::constants::PPM;
use crate::peak_group_scoring::cross_candidate::CrossCandidateInput;
use crate::peak_group_scoring::feature_block::feature_block;
use crate::peak_group_scoring::features::CandidateFeature;
use crate::peak_group_scoring::ion_coverage::{LONG_ION_MIN_NUMBER, SHORT_ION_MAX_NUMBER};

/// Share of the best-ranked candidates, by selection score, whose hits are the reference of the model.
const REFERENCE_SHARE: f64 = 0.03;
/// Reference hits below which no model is fitted; the model values of the block are then 0.
const MIN_REFERENCE_HITS: usize = 2_000;
const NUM_INTENSITY_BINS: usize = 8;
/// Steps of an intensity level per factor 10 of intensity: the 256 levels span 10 decades.
const INTENSITY_LEVELS_PER_DECADE: f32 = 25.0;
/// Short, mid and long ions (`ion_class`).
const NUM_ION_CLASSES: usize = 3;
const NUM_CELLS: usize = NUM_INTENSITY_BINS * NUM_ION_CLASSES;
/// Bins of the error histogram over the mass tolerance window.
pub(super) const NUM_ERROR_BINS: usize = 30;
/// Gaussian smoothing of the histograms in bins and its kernel half-width.
const SMOOTH_SIGMA_BINS: f64 = 1.0;
const SMOOTH_KERNEL_HALF: i64 = 4;
const PSEUDO_COUNT: f64 = 1.0;
/// Bound of the log ratio of one hit: one hit must not decide for or against a candidate.
const MAX_ABS_LOG_RATIO: f64 = 4.0;
/// Width of the wide window in units of the mass tolerance.
pub const WIDE_TOLERANCE_FACTOR: f32 = 10.0 / 3.0;
/// Peaks beside the tolerance window that every candidate is credited with, so that the density is never 0.
const SIDE_PEAK_PRIOR: f32 = 0.5;
/// Floor of the chance probability of a hit, which bounds the surprisal of one hit.
const MIN_CHANCE_HIT: f32 = 1e-3;

feature_block! {
    /// The fragment mass-accuracy features of one candidate.
    pub struct MassAccuracyFeatures {
        /// sum of the mass-error log likelihood ratios of the apex hits
        pub mass_llr_apex: f32,
        /// that sum for a real peptide with the same hits, on average
        pub mass_llr_expected: f32,
        /// standardised difference of the two: accuracy of the hits against real hits of their intensity
        pub mass_llr_z: f32,
        /// fragments with peaks in the wide window at the apex scan but none within the tolerance
        pub mass_near_misses: f32,
        /// log10 of the peaks beside the tolerance window per ppm and fragment
        pub mass_side_density: f32,
        /// fragments with a peak inside the tolerance window minus the chance expectation from the side density
        pub mass_hit_excess: f32,
        /// surprisal of the hits under the chance level of the side density alone, in nats
        pub mass_hit_surprise: f32,
    }
}

/// One fragment hit at the apex scan as the model needs it, 3 bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MassHit {
    /// bin of the mass error over the tolerance window (`error_bin`)
    pub error_bin: u8,
    /// intensity on a log scale (`intensity_level`)
    pub intensity_level: u8,
    /// ion length class (`ion_class`)
    pub ion_class: u8,
}

/// What one candidate hands to the cross-candidate step: its apex hits (at most one per fragment) and its selection
/// score. The default (no hits) is the evidence of a candidate without the block.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MassEvidence {
    pub hits: Vec<MassHit>,
    /// selection score of the candidate: the reference candidates are those with the highest
    pub selection_score: f32,
}

/// Ion length class of a fragment with `fragment_number` residues: short, mid or long.
pub fn ion_class(fragment_number: u8) -> u8 {
    u8::from(fragment_number > SHORT_ION_MAX_NUMBER)
        + u8::from(fragment_number >= LONG_ION_MIN_NUMBER)
}

/// Bin of a mass error in ppm among the `NUM_ERROR_BINS` equal bins of the tolerance window.
pub fn error_bin(error_ppm: f32, mass_tolerance: f32) -> u8 {
    let position = (error_ppm + mass_tolerance) / (2.0 * mass_tolerance) * NUM_ERROR_BINS as f32;
    (position.max(0.0) as usize).min(NUM_ERROR_BINS - 1) as u8
}

/// log10 of an intensity in steps of 1 / `INTENSITY_LEVELS_PER_DECADE`; intensities below 1 have level 0.
pub fn intensity_level(intensity: f32) -> u8 {
    (intensity.max(1.0).log10() * INTENSITY_LEVELS_PER_DECADE) as u8
}

/// The mass-accuracy block of one candidate, with the model values at 0 until the cross-candidate step fills them,
/// and the evidence for that step.
///
/// * `monoisotopic_xic`, `dense_mz` - monoisotopic fragment XICs and their observed m/z, apex scan at column
///   `apex_col`
/// * `wide_peaks` - peaks within `WIDE_TOLERANCE_FACTOR` times the mass tolerance of each fragment at the apex scan
/// * `fragment_mz`, `fragment_number` - search m/z and number of residues of each fragment
/// * `mass_tolerance` - the mass tolerance in ppm
/// * `selection_score` - the candidate's selection score, which picks the reference candidates of the model
pub fn calculate_mass_accuracy_features(
    monoisotopic_xic: &Array2<f32>,
    dense_mz: &Array2<f32>,
    apex_col: usize,
    wide_peaks: &[u32],
    fragment_mz: &[f32],
    fragment_number: &[u8],
    mass_tolerance: f32,
    selection_score: f32,
) -> (MassAccuracyFeatures, MassEvidence) {
    let num_fragments = fragment_mz.len();
    let at_apex =
        |values: &Array2<f32>, f: usize| values.get((f, apex_col)).copied().unwrap_or(0.0);
    let is_hit: Vec<bool> = (0..num_fragments)
        .map(|f| at_apex(monoisotopic_xic, f) > 0.0)
        .collect();
    let hits: Vec<MassHit> = (0..num_fragments)
        .filter(|&f| is_hit[f])
        .map(|f| MassHit {
            error_bin: error_bin(
                (at_apex(dense_mz, f) - fragment_mz[f]) / (fragment_mz[f] * PPM),
                mass_tolerance,
            ),
            intensity_level: intensity_level(at_apex(monoisotopic_xic, f)),
            ion_class: ion_class(fragment_number[f]),
        })
        .collect();

    // further peaks inside the tolerance window count as side peaks: they are as much chance as those beside it
    let side_peaks: u32 = (0..num_fragments)
        .map(|f| wide_peaks[f].saturating_sub(u32::from(is_hit[f])))
        .sum();
    let near_misses = (0..num_fragments)
        .filter(|&f| wide_peaks[f] > 0 && !is_hit[f])
        .count();
    let side_width = 2.0 * (WIDE_TOLERANCE_FACTOR - 1.0) * mass_tolerance;
    let density =
        (side_peaks as f32 + SIDE_PEAK_PRIOR) / (num_fragments.max(1) as f32 * side_width);
    let chance_hit = 1.0 - (-2.0 * mass_tolerance * density).exp();
    let features = MassAccuracyFeatures {
        mass_llr_apex: 0.0,
        mass_llr_expected: 0.0,
        mass_llr_z: 0.0,
        mass_near_misses: near_misses as f32,
        mass_side_density: density.log10(),
        mass_hit_excess: hits.len() as f32 - num_fragments as f32 * chance_hit,
        mass_hit_surprise: -(hits.len() as f32) * chance_hit.max(MIN_CHANCE_HIT).ln(),
    };
    (
        features,
        MassEvidence {
            hits,
            selection_score,
        },
    )
}

type ErrorHistogram = [f64; NUM_ERROR_BINS];

/// The histogram with `PSEUDO_COUNT` in every bin, normalised to 1 and smoothed with a Gaussian kernel whose ends
/// repeat the outermost bin.
fn density(counts: &ErrorHistogram) -> ErrorHistogram {
    let total: f64 = counts.iter().sum::<f64>() + PSEUDO_COUNT * NUM_ERROR_BINS as f64;
    let kernel: Vec<f64> = (-SMOOTH_KERNEL_HALF..=SMOOTH_KERNEL_HALF)
        .map(|k| (-0.5 * (k as f64 / SMOOTH_SIGMA_BINS).powi(2)).exp())
        .collect();
    let kernel_sum: f64 = kernel.iter().sum();
    let mut smoothed = [0.0; NUM_ERROR_BINS];
    for (bin, value) in smoothed.iter_mut().enumerate() {
        *value = kernel
            .iter()
            .enumerate()
            .map(|(k, weight)| {
                let source = (bin as i64 + k as i64 - SMOOTH_KERNEL_HALF)
                    .clamp(0, NUM_ERROR_BINS as i64 - 1) as usize;
                weight * (counts[source] + PSEUDO_COUNT) / total
            })
            .sum::<f64>()
            / kernel_sum;
    }
    smoothed
}

/// The run-wide model of the block: per cell (intensity bin x ion class), the log likelihood ratio of a hit by its
/// error bin, and the mean and the variance of that ratio over the hits of the reference candidates.
#[derive(Debug, Clone, PartialEq)]
pub struct MassModel {
    /// upper edge of every intensity bin but the last, as intensity level
    intensity_edges: [u8; NUM_INTENSITY_BINS - 1],
    log_ratio: [[f32; NUM_ERROR_BINS]; NUM_CELLS],
    expected: [f32; NUM_CELLS],
    variance: [f32; NUM_CELLS],
}

impl MassModel {
    /// Fits the model on the evidence of all candidates; `best_rank` marks the best-ranked candidate of each
    /// precursor. None with fewer than `MIN_REFERENCE_HITS` reference hits.
    pub fn fit(evidence: &[&MassEvidence], best_rank: &[bool]) -> Option<Self> {
        let mut scores: Vec<f32> = evidence
            .iter()
            .zip(best_rank)
            .filter(|(_, &best)| best)
            .map(|(e, _)| e.selection_score)
            .collect();
        if scores.is_empty() {
            return None;
        }
        let num_reference =
            ((scores.len() as f64 * REFERENCE_SHARE).ceil() as usize).clamp(1, scores.len());
        let (_, &mut threshold, _) =
            scores.select_nth_unstable_by(num_reference - 1, |a, b| b.total_cmp(a));
        let is_reference =
            |index: usize| best_rank[index] && evidence[index].selection_score >= threshold;

        let mut reference_levels: Vec<u8> = evidence
            .iter()
            .enumerate()
            .filter(|(index, _)| is_reference(*index))
            .flat_map(|(_, e)| e.hits.iter().map(|hit| hit.intensity_level))
            .collect();
        if reference_levels.len() < MIN_REFERENCE_HITS {
            return None;
        }
        reference_levels.sort_unstable();
        let mut model = Self {
            intensity_edges: std::array::from_fn(|bin| {
                reference_levels[(bin + 1) * (reference_levels.len() - 1) / NUM_INTENSITY_BINS]
            }),
            log_ratio: [[0.0; NUM_ERROR_BINS]; NUM_CELLS],
            expected: [0.0; NUM_CELLS],
            variance: [0.0; NUM_CELLS],
        };

        let mut reference_counts = [[0.0; NUM_ERROR_BINS]; NUM_CELLS];
        let mut all_counts = [[0.0; NUM_ERROR_BINS]; NUM_CELLS];
        for (index, e) in evidence.iter().enumerate() {
            let counts_as_reference = is_reference(index);
            for hit in &e.hits {
                let (cell, bin) = (model.cell(hit), hit.error_bin as usize);
                all_counts[cell][bin] += 1.0;
                if counts_as_reference {
                    reference_counts[cell][bin] += 1.0;
                }
            }
        }
        for cell in 0..NUM_CELLS {
            let reference = density(&reference_counts[cell]);
            let all = density(&all_counts[cell]);
            let log_ratio: ErrorHistogram = std::array::from_fn(|bin| {
                (reference[bin] / all[bin])
                    .ln()
                    .clamp(-MAX_ABS_LOG_RATIO, MAX_ABS_LOG_RATIO)
            });
            let expected: f64 = (0..NUM_ERROR_BINS)
                .map(|bin| reference[bin] * log_ratio[bin])
                .sum();
            let variance: f64 = (0..NUM_ERROR_BINS)
                .map(|bin| reference[bin] * (log_ratio[bin] - expected).powi(2))
                .sum();
            model.log_ratio[cell] = log_ratio.map(|value| value as f32);
            model.expected[cell] = expected as f32;
            model.variance[cell] = variance as f32;
        }
        Some(model)
    }

    /// Index of the cell of a hit: intensity bin x ion class.
    fn cell(&self, hit: &MassHit) -> usize {
        let intensity_bin = self
            .intensity_edges
            .iter()
            .filter(|&&edge| hit.intensity_level > edge)
            .count();
        intensity_bin * NUM_ION_CLASSES + hit.ion_class as usize
    }

    /// `mass_llr_apex`, `mass_llr_expected` and `mass_llr_z` of one candidate.
    pub fn score(&self, evidence: &MassEvidence) -> (f32, f32, f32) {
        let (mut sum, mut expected, mut variance) = (0.0f32, 0.0f32, 0.0f32);
        for hit in &evidence.hits {
            let cell = self.cell(hit);
            sum += self.log_ratio[cell][hit.error_bin as usize];
            expected += self.expected[cell];
            variance += self.variance[cell];
        }
        let z = if variance > 0.0 {
            (sum - expected) / variance.sqrt()
        } else {
            0.0
        };
        (sum, expected, z)
    }
}

/// The cross-candidate step of the block (`mass_llr_apex`, `mass_llr_expected`, `mass_llr_z`): the model is fitted on
/// the evidence of all candidates, then scores each candidate's evidence. `features` and `inputs` are in the same
/// candidate order.
pub fn set_cross_candidate_fields(
    features: &mut [CandidateFeature],
    inputs: &[CrossCandidateInput],
) {
    let evidence: Vec<&MassEvidence> = inputs.iter().map(|input| &input.mass).collect();
    let best_rank: Vec<bool> = features.iter().map(|feature| feature.rank == 0).collect();
    let Some(model) = MassModel::fit(&evidence, &best_rank) else {
        return;
    };
    features
        .par_iter_mut()
        .zip(evidence.par_iter())
        .for_each(|(feature, evidence)| {
            if let Some(mass) = &mut feature.mass_accuracy {
                (mass.mass_llr_apex, mass.mass_llr_expected, mass.mass_llr_z) =
                    model.score(evidence);
            }
        });
}

#[cfg(test)]
mod tests;
