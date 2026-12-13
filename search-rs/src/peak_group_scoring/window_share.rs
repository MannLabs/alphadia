//! How much of its isolation window's MS2 signal a candidate carries at its apex, and how that compares with the
//! other candidates of the same window.
//!
//! In DIA every MS2 spectrum is chimeric, so the share alone mostly measures how crowded the window is. A real
//! precursor still carries a large part of what its window records at its apex, while a wrong candidate that sits on
//! another precursor's peak claims only a small part of it. The rank and z-score compare the share with the
//! candidates of the same window group (`crate::window_groups`) whose apex lies within WINDOW_SHARE_CYCLE_RADIUS
//! cycles, which corrects for the crowding. Their shares have the same denominator: the signal of the same isolation
//! windows. They need all candidates, so they are set after the per-candidate scoring. A candidate outside every
//! isolation window (`NO_WINDOW_GROUP`) has no share and no window to be compared in: its share is 0, its rank 0.5
//! and its z-score 0.
//!
//! All values are finite, never NaN, because NaN rows are dropped before the classifier.

use crate::window_groups::{WindowGroups, NO_WINDOW_GROUP};
use numpy::ndarray::Array2;
use rayon::prelude::*;
use std::ops::{Range, RangeInclusive};

use crate::peak_group_scoring::cross_candidate::CrossCandidateInput;
use crate::peak_group_scoring::feature_block::feature_block;
use crate::peak_group_scoring::features::CandidateFeature;
use crate::peak_group_scoring::utils::finite_or_zero;
use crate::quadrupole_observation::QuadrupoleObservation;

/// Candidates of the same isolation window whose apex lies within this many cycles are compared for the rank and
/// z-score of the window share.
pub const WINDOW_SHARE_CYCLE_RADIUS: u32 = 2;

feature_block! {
    /// The window-share features of one candidate.
    pub struct WindowShareFeatures {
        /// share of the isolation window's MS2 intensity at the apex cycle carried by the candidate's fragment XICs
        pub apex_window_signal_frac: f32,
        /// rank of the share among the candidates of the window within WINDOW_SHARE_CYCLE_RADIUS apex cycles (ties
        /// count half, 0.5 if alone)
        pub apex_window_signal_frac_rank: f32,
        /// z-score of the share against the mean and std of the other candidates of the same window and cycles
        /// (leave-one-out), 0 with fewer than two of them or if their shares are all the same
        pub apex_window_signal_frac_zscore: f32,
    }
}

/// What the cross-candidate step needs of one candidate: the window group and apex cycle it is compared in, and its
/// share. u32 keeps it at 12 bytes, since it is held for every candidate.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct WindowShareEntry {
    pub window_group: u32,
    pub apex_cycle: u32,
    pub frac: f32,
}

/// The window-share entry of one candidate.
///
/// * `dense_xic` - fragment XICs, fragments x cycles, starting at cycle `cycle_start`
/// * `median_profile` - the candidate's median elution profile over the XICs with signal
/// * `cycle_center` - the candidate's cycle center, the apex if the median profile has no signal
/// * `quadrupole_observation_indices` - the quadrupole observations the XICs were extracted from
/// * `cycle_intensities` - summed MS2 intensity per quadrupole observation and cycle (`cycle_intensity_sums`)
/// * `window_group` - the window group of the precursor, which the candidate is compared in
pub fn window_share_entry(
    dense_xic: &Array2<f32>,
    median_profile: &[f32],
    cycle_start: usize,
    cycle_center: usize,
    quadrupole_observation_indices: &[usize],
    cycle_intensities: &[Vec<f32>],
    window_group: u32,
) -> WindowShareEntry {
    let apex = apex_column(median_profile, cycle_center.saturating_sub(cycle_start));
    let apex_cycle = cycle_start + apex;
    let window_intensity: f32 = quadrupole_observation_indices
        .iter()
        .filter_map(|&idx| cycle_intensities.get(idx)?.get(apex_cycle))
        .sum();
    WindowShareEntry {
        window_group,
        apex_cycle: apex_cycle as u32,
        frac: finite_or_zero(apex_window_signal_frac(dense_xic, apex, window_intensity)),
    }
}

/// Summed intensity of all peaks of one quadrupole observation per cycle (length = number of cycles).
pub fn cycle_intensity_sums(quadrupole_observation: &QuadrupoleObservation) -> Vec<f32> {
    let mut sums = vec![0.0; quadrupole_observation.num_cycles];
    for (&cycle, &intensity) in quadrupole_observation
        .cycle_indices
        .iter()
        .zip(&quadrupole_observation.intensities)
    {
        if let Some(sum) = sums.get_mut(cycle as usize) {
            *sum += intensity;
        }
    }
    sums
}

/// The whole-run inputs of the window-share block, computed once before the candidates are scored and only if the
/// feature set has the block.
pub struct WindowShareRunInputs {
    /// summed MS2 intensity per quadrupole observation and cycle (`cycle_intensity_sums`)
    pub cycle_intensities: Vec<Vec<f32>>,
    /// window group of every precursor m/z
    pub window_groups: WindowGroups,
}

impl WindowShareRunInputs {
    pub fn new(quadrupole_observations: &[QuadrupoleObservation]) -> Self {
        let windows: Vec<[f32; 2]> = quadrupole_observations
            .iter()
            .map(|observation| observation.isolation_window)
            .collect();
        Self {
            cycle_intensities: quadrupole_observations
                .par_iter()
                .map(cycle_intensity_sums)
                .collect(),
            window_groups: WindowGroups::new(&windows),
        }
    }
}

/// Apex of the candidate (index into the XIC columns): the maximum of the median profile, or `fallback` if the
/// profile has no signal.
pub fn apex_column(median_profile: &[f32], fallback: usize) -> usize {
    median_profile
        .iter()
        .enumerate()
        .filter(|(_, &v)| v > 0.0)
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(fallback, |(i, _)| i)
}

/// Share of the isolation window's MS2 intensity at the apex that the candidate's fragments carry: the summed
/// fragment XICs in column `apex` divided by `window_intensity`, 0 without signal.
///
/// Capped at 1: a raw peak within the m/z tolerance of two fragments is counted in both XIC rows but only once in
/// `window_intensity`, so the plain ratio can exceed 1.
pub fn apex_window_signal_frac(xic: &Array2<f32>, apex: usize, window_intensity: f32) -> f32 {
    if apex >= xic.shape()[1] || window_intensity <= 0.0 {
        return 0.0;
    }
    finite_or_zero(xic.column(apex).sum() / window_intensity).clamp(0.0, 1.0)
}

/// Smallest standard deviation of the other candidates' shares for a z-score; shares lie in [0, 1], so a smaller
/// one is rounding noise of the summed squares.
const WINDOW_SHARE_MIN_STD: f64 = 1e-6;

/// The candidates of one window group and apex cycle: their shares in `Comparison::sorted_fracs`, with their sum and
/// sum of squares.
struct Bucket {
    key: (u32, u32),
    fracs: Range<usize>,
    sum: f64,
    sum_sq: f64,
}

/// The shares of all candidates with a window group, sorted by window group, apex cycle and share, so that one sort
/// serves every candidate.
struct Comparison {
    sorted_fracs: Vec<f32>,
    /// in the order of `key`
    buckets: Vec<Bucket>,
}

impl Comparison {
    fn new(entries: &[WindowShareEntry]) -> Self {
        let mut sorted: Vec<&WindowShareEntry> = entries
            .iter()
            .filter(|entry| entry.window_group != NO_WINDOW_GROUP)
            .collect();
        sorted.par_sort_unstable_by(|a, b| {
            (a.window_group, a.apex_cycle)
                .cmp(&(b.window_group, b.apex_cycle))
                .then(a.frac.total_cmp(&b.frac))
        });

        let mut buckets = Vec::new();
        let mut start = 0;
        for group in
            sorted.chunk_by(|a, b| (a.window_group, a.apex_cycle) == (b.window_group, b.apex_cycle))
        {
            let fracs = group.iter().map(|entry| entry.frac as f64);
            buckets.push(Bucket {
                key: (group[0].window_group, group[0].apex_cycle),
                fracs: start..start + group.len(),
                sum: fracs.clone().sum(),
                sum_sq: fracs.map(|frac| frac * frac).sum(),
            });
            start += group.len();
        }
        Self {
            sorted_fracs: sorted.iter().map(|entry| entry.frac).collect(),
            buckets,
        }
    }

    /// The buckets of `window_group` with an apex cycle in `cycles`.
    fn buckets(
        &self,
        window_group: u32,
        cycles: RangeInclusive<u32>,
    ) -> impl Iterator<Item = &Bucket> {
        let first = self
            .buckets
            .partition_point(|bucket| bucket.key < (window_group, *cycles.start()));
        self.buckets[first..]
            .iter()
            .take_while(move |bucket| bucket.key <= (window_group, *cycles.end()))
    }
}

/// The window-share features of every candidate, in the order of `entries`.
///
/// Each candidate is compared to the other candidates with the same window group and
/// `|apex_cycle - own apex_cycle| <= radius`:
/// - rank: share of the other candidates with a lower fraction (ties count half), 0.5 if alone
/// - z-score of its fraction against the mean and population std of the others' fractions (leave-one-out, so that it
///   keeps the size of a difference instead of being bounded by sqrt(n - 1)), 0 with fewer than two others or if
///   their fractions are all the same
///
/// Candidates outside every isolation window (NO_WINDOW_GROUP) are not compared: rank 0.5, z-score 0.
pub fn window_share_features(
    entries: &[WindowShareEntry],
    radius: u32,
) -> Vec<WindowShareFeatures> {
    let comparison = Comparison::new(entries);
    entries
        .par_iter()
        .map(|entry| {
            let frac = entry.frac;
            if entry.window_group == NO_WINDOW_GROUP {
                return WindowShareFeatures {
                    apex_window_signal_frac: frac,
                    apex_window_signal_frac_rank: 0.5,
                    apex_window_signal_frac_zscore: 0.0,
                };
            }
            let (mut n, mut lower, mut equal) = (0usize, 0usize, 0usize);
            let (mut sum, mut sum_sq) = (0.0f64, 0.0f64);
            let cycles =
                entry.apex_cycle.saturating_sub(radius)..=entry.apex_cycle.saturating_add(radius);
            for bucket in comparison.buckets(entry.window_group, cycles) {
                let sorted = &comparison.sorted_fracs[bucket.fracs.clone()];
                let below = sorted.partition_point(|&v| v < frac);
                let not_above = sorted.partition_point(|&v| v <= frac);
                n += sorted.len();
                lower += below;
                equal += not_above - below;
                sum += bucket.sum;
                sum_sq += bucket.sum_sq;
            }
            // the candidate itself is one of the equal values
            let others = n.saturating_sub(1);
            let rank = if others == 0 {
                0.5
            } else {
                (lower as f32 + 0.5 * equal.saturating_sub(1) as f32) / others as f32
            };
            // leave-one-out: mean and population std of the others
            let zscore = if others >= 2 {
                let frac = frac as f64;
                let mean = (sum - frac) / others as f64;
                let std = ((sum_sq - frac * frac) / others as f64 - mean * mean)
                    .max(0.0)
                    .sqrt();
                if std > WINDOW_SHARE_MIN_STD {
                    ((frac - mean) / std) as f32
                } else {
                    0.0
                }
            } else {
                0.0
            };
            WindowShareFeatures {
                apex_window_signal_frac: frac,
                apex_window_signal_frac_rank: finite_or_zero(rank),
                apex_window_signal_frac_zscore: finite_or_zero(zscore),
            }
        })
        .collect()
}

/// The cross-candidate step of the block: compares each candidate's share with the candidates of the same window
/// group whose apex lies within WINDOW_SHARE_CYCLE_RADIUS cycles and sets the whole block. `features` and `inputs`
/// are in the same candidate order.
pub fn set_cross_candidate_fields(
    features: &mut [CandidateFeature],
    inputs: &[CrossCandidateInput],
) {
    let entries: Vec<WindowShareEntry> = inputs.iter().map(|input| input.window_share).collect();
    let blocks = window_share_features(&entries, WINDOW_SHARE_CYCLE_RADIUS);
    for (feature, block) in features.iter_mut().zip(blocks) {
        feature.window_share = Some(block);
    }
}
