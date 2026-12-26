//! Per-scan part of the MS1 block: MS1 at the MS1 scans' own times.
//!
//! The cycle-binned MS1 XIC sums every MS1 scan of a cycle into one point. When a cycle holds several MS1 scans
//! (Astral: ~3 per 1.5 s cycle of 300 windows), that throws away the time resolution in which a low-input peak is
//! sampled best: the precursor's MS2 window holds only 2-4 points of the peak, its MS1 trace 6-12. Here every MS1 scan
//! keeps its own point at its own retention time (`Ms1Data::rt_values`), and the fragment profile is placed at the
//! time of the precursor's own MS2 windows (the cycle's RT plus their position within the cycle), so MS1 and MS2 are
//! compared at the times they were measured.
//!
//! The MS1 block keeps the two per-scan features that the feature selection kept: the shape of the M0 points against
//! the fragment peak and the M0 / M+1 point correlation.
//! A candidate without library isotopes or a run without MS1 scans gets 0; all values are finite, never NaN.

use crate::peak_group_scoring::ms1::Ms1Features;
use crate::peak_group_scoring::utils::{calculate_correlation_safe, finite_or_zero};

/// FWHM to Gaussian standard deviation.
const FWHM_TO_SIGMA: f32 = 1.0 / 2.354_82;
/// The expected MS1 peak is never narrower than this many cycles: the fragment FWHM of a 2-4 point peak is coarse.
const MIN_SIGMA_CYCLES: f32 = 0.5;

/// Apex time of `values` sampled at the evenly spaced `times` (spacing `step`), refined by a parabola through the
/// apex `apex` and its neighbours. None if the apex has no signal.
fn refined_apex(times: &[f32], values: &[f32], apex: usize, step: f32) -> Option<f32> {
    let top = *values.get(apex)?;
    if top <= 0.0 {
        return None;
    }
    if apex == 0 || apex + 1 == values.len() {
        return Some(times[apex]);
    }
    let (left, right) = (values[apex - 1], values[apex + 1]);
    let curvature = left - 2.0 * top + right;
    let offset = if curvature < 0.0 {
        (0.5 * (left - right) / curvature).clamp(-0.5, 0.5)
    } else {
        0.0
    };
    Some(times[apex] + offset * step)
}

/// Sets `ms1_fine_shape` and `ms1_fine_iso_corr` from the per-scan M0 / M+1 XICs; leaves them unchanged if the inputs
/// do not fit or the fragment profile has no signal.
///
/// `m0`, `m1`: one point per MS1 scan at `scan_rt`; `cycle_rt`: RT of the candidate's cycles; `fragment_position`: the
/// position of the precursor's MS2 windows within the cycle (fraction); `fragment_profile`: the median fragment profile
/// over the same cycles; `apex`: the column of its apex; `fwhm`: its FWHM in RT units.
#[allow(clippy::too_many_arguments)]
pub fn set_fine_features(
    features: &mut Ms1Features,
    m0: &[f32],
    m1: &[f32],
    scan_rt: &[f32],
    cycle_rt: &[f32],
    fragment_position: f32,
    fragment_profile: &[f32],
    apex: usize,
    fwhm: f32,
) {
    let n_cycles = cycle_rt.len();
    let n_scans = scan_rt.len();
    if n_cycles < 2
        || n_scans == 0
        || m0.len() != n_scans
        || m1.len() != n_scans
        || fragment_profile.len() != n_cycles
    {
        return;
    }
    let cycle_time = (cycle_rt[n_cycles - 1] - cycle_rt[0]) / (n_cycles - 1) as f32;
    if cycle_time <= 0.0 {
        return;
    }

    let fragment_times: Vec<f32> = cycle_rt
        .iter()
        .map(|&t| t + fragment_position * cycle_time)
        .collect();
    let Some(fragment_apex) = refined_apex(&fragment_times, fragment_profile, apex, cycle_time)
    else {
        return;
    };

    let sigma = (fwhm * FWHM_TO_SIGMA).max(MIN_SIGMA_CYCLES * cycle_time);
    let expected: Vec<f32> = scan_rt
        .iter()
        .map(|&t| (-0.5 * ((t - fragment_apex) / sigma).powi(2)).exp())
        .collect();

    features.ms1_fine_shape = finite_or_zero(calculate_correlation_safe(m0, &expected));
    features.ms1_fine_iso_corr = finite_or_zero(calculate_correlation_safe(m0, m1));
}
