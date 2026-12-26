//! Whether a matched fragment peak is the M+1 isotope peak of another ion.
//!
//! A true fragment match is a monoisotopic peak. A random match can also be an isotope peak of another ion. That ion
//! then has a peak one isotope spacing below the fragment, the "shadow". A fragment is shadowed if its shadow elutes
//! with the peak group and is intense enough to explain the fragment as its M+1 peak.

use numpy::ndarray::Array2;
use std::cmp::Ordering;

use crate::isotope::{expected_mplus1_ratio, isotope_mz, MMINUS1};
use crate::peak_group_scoring::utils::{
    apex_window, calculate_correlation_safe, COELUTION_MIN_CORRELATION,
};

/// Charges of the other ion that the shadow traces cover.
pub const SHADOW_CHARGES: [u8; 2] = [1, 2];
/// Minimum correlation of a shadow with the median fragment profile.
const SHADOW_MIN_CORRELATION: f32 = 0.5;
/// Minimum shadow intensity, relative to the M0 intensity that fully explains the fragment as an M+1 peak.
const SHADOW_MIN_EXPLAINED: f32 = 0.5;
/// Cycles on each side of the apex in the fragment and shadow intensities.
const SHADOW_APEX_HALF_WIDTH: usize = 1;
const EPSILON: f32 = 1e-6;

/// The m/z of the shadow traces: one trace per fragment for the first charge of `SHADOW_CHARGES`, then for the next.
pub fn shadow_mz(fragment_mz: &[f32]) -> Vec<f32> {
    SHADOW_CHARGES
        .iter()
        .flat_map(|&z| {
            fragment_mz
                .iter()
                .map(move |&mz| isotope_mz(mz, z, MMINUS1))
        })
        .collect()
}

/// The share of the coherent fragments that are shadowed, weighted by library intensity. 0 if the input shapes do not
/// match.
///
/// A fragment is coherent if its correlation with the median profile is above `COELUTION_MIN_CORRELATION`. The rows of
/// `shadow_xic` have the order of `shadow_mz`, and `apex` is the apex cycle of `median_profile`.
pub fn shadow_lib_share(
    xic: &Array2<f32>,
    shadow_xic: &Array2<f32>,
    median_profile: &[f32],
    apex: usize,
    correlations: &[f32],
    library_intensity: &[f32],
    fragment_mz: &[f32],
) -> f32 {
    let (n_fragments, n_cycles) = xic.dim();
    if n_fragments == 0
        || n_cycles == 0
        || shadow_xic.dim() != (SHADOW_CHARGES.len() * n_fragments, n_cycles)
        || median_profile.len() != n_cycles
        || correlations.len() != n_fragments
        || library_intensity.len() != n_fragments
        || fragment_mz.len() != n_fragments
    {
        return 0.0;
    }
    let total: f32 = library_intensity.iter().sum();
    if total <= 0.0 {
        return 0.0;
    }

    let (start, stop) = apex_window(apex, SHADOW_APEX_HALF_WIDTH, n_cycles);
    let apex_sum =
        |m: &Array2<f32>, row: usize| -> f32 { (start..stop).map(|c| m[[row, c]]).sum() };

    let mut shadowed_lib = 0.0f32;
    let mut coherent_lib = 0.0f32;
    for f in 0..n_fragments {
        let (row, z) = SHADOW_CHARGES
            .iter()
            .enumerate()
            .map(|(k, &z)| (k * n_fragments + f, z))
            .fold((f, SHADOW_CHARGES[0]), |best, next| {
                if apex_sum(shadow_xic, best.0).total_cmp(&apex_sum(shadow_xic, next.0))
                    == Ordering::Greater
                {
                    best
                } else {
                    next
                }
            });
        let shadow_trace = shadow_xic.row(row).to_vec();
        let shadow_corr = calculate_correlation_safe(&shadow_trace, median_profile);
        let shadow_ratio = apex_sum(shadow_xic, row) / apex_sum(xic, f).max(EPSILON);
        let expected_ratio = expected_mplus1_ratio(isotope_mz(fragment_mz[f], z, MMINUS1), z);

        let share = library_intensity[f] / total;
        let coherent = correlations[f] > COELUTION_MIN_CORRELATION;
        let shadowed = coherent
            && shadow_corr > SHADOW_MIN_CORRELATION
            && shadow_ratio > SHADOW_MIN_EXPLAINED / expected_ratio;
        if coherent {
            coherent_lib += share;
            if shadowed {
                shadowed_lib += share;
            }
        }
    }

    shadowed_lib / coherent_lib.max(EPSILON)
}
