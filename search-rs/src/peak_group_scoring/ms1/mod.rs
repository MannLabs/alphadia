//! MS1 precursor-isotope features of a candidate peak group: the MS1 block of the final feature set, and the MS1 apex
//! block, which alphaDIA's MS1 calibration scores with `FeatureSet::Ms1Calibration`.
//!
//! The isotope XICs M-1 .. M+(n-1) are extracted from the MS1 survey scans over the candidate's cycles at the search
//! m/z of the precursor (alphaDIA: shifted by its MS1 calibration), at the calibrated MS1 tolerance. The MS1 block
//! combines four views on them:
//! - the whole candidate window against the median fragment profile (`set_profile_features`). The intensity of an
//!   isotope is the least-squares scale of that profile,
//! - the isotope ratio M+1/M0 at the fragment apex (`ms1_iso_m1_err`, from the apex isotope sums that the MS1 apex
//!   block also reads),
//! - the share of apex scans with an M0 / M+1 peak close to the calibrated m/z (`set_accuracy_features`),
//! - the M0 / M+1 points of each MS1 scan at its own time within the cycle (`set_fine_features`). A cycle can hold
//!   several MS1 scans (Astral: ~3 per 1.5 s cycle of 300 windows), so the per-scan points sample a narrow peak better
//!   than one sum per cycle.
//!
//! The ten features of the MS1 block are the ones a feature selection kept from a larger pool of MS1 features on HeLa
//! 2-12 min gradients, plasma and ProteoBench.
//!
//! The XICs are extracted once per candidate, with its fragment XICs, into `PeakGroupObservation::ms1`
//! (`Ms1Observation`), only when the feature set has the MS1 or the MS1 apex block; the blocks read that observation
//! only.
//!
//! A candidate without library isotopes (no `i_0`, `i_1`, ... columns in the library) or a run without MS1 scans gets 0
//! in every feature. All values are finite, never NaN, because NaN rows are dropped before the classifier.

use numpy::ndarray::{Array1, Array2};

use crate::isotope::{isotope_mz, IsotopeOffset};
use crate::peak_group_scoring::feature_block::feature_block;
use crate::peak_group_scoring::utils::{apex_window, calculate_correlation_safe, finite_or_zero};

/// Isotope traces extracted below the monoisotopic one (M-1: another precursor's isotope on our M0).
pub const ISOTOPES_BELOW: usize = 1;
/// Cycles on each side of the fragment apex that count as the apex.
pub const APEX_HALF_WIDTH: usize = 1;
/// Added before logarithms so that an empty trace stays finite.
const LOG_EPSILON: f32 = 1.0;
/// Isotopes M0, M+1, M+2 compared with the library isotope distribution.
const NUM_PROFILE_ISOTOPES: usize = 3;
/// Tolerance (ppm) of the accurate-mass traces, about 1.7 residual sd of the calibrated MS1 error at 5 ng Astral
/// (0.9 ppm). The extraction tolerance (4 sd) admits a chance peak at a random peptide m/z in ~40 % of the apex
/// windows, anywhere in the window; a real precursor's M0 sits close to the calibrated m/z, so the share of apex scans
/// with a peak this close separates the two better than presence and co-elution.
pub const ACCURATE_PPM: f32 = 1.5;
/// FWHM to Gaussian standard deviation.
const FWHM_TO_SIGMA: f32 = 1.0 / 2.354_82;
/// The expected MS1 peak is never narrower than this many cycles: the fragment FWHM of a 2-4 point peak is coarse.
const MIN_SIGMA_CYCLES: f32 = 0.5;

feature_block! {
    /// The MS1 features of one candidate.
    pub struct Ms1Features {
        /// 1 if the M0 XIC has signal at the apex of the fragment profile, else 0
        pub ms1_signal_at_apex: f32,
        /// mean Pearson correlation of the M+1 and M+2 XICs with the median fragment profile
        pub ms1_isotope_correlation: f32,
        /// cosine of the profile-fitted M0..M+2 intensities with the library isotope abundances
        pub ms1_isotope_cosine: f32,
        /// profile-fitted M-1 intensity over that of M-1 and M0 (M0 is another precursor's M+1)
        pub ms1_m_minus_1_frac: f32,
        /// log10(1 + profile-fitted M0 intensity at the profile maximum)
        pub ms1_log_intensity: f32,
        /// log2 of the observed apex M+1/M0 ratio minus log2 of the library ratio
        pub ms1_iso_m1_err: f32,
        /// share of the apex points (MS1 scan x apex cycle) with an M0 peak within `ACCURATE_PPM`
        pub ms1_m0_accurate_share: f32,
        /// share of the apex points with an M+1 peak within `ACCURATE_PPM`
        pub ms1_m1_accurate_share: f32,
        /// Pearson correlation of the per-scan M0 points with a Gaussian of the fragment FWHM at the fragment apex time
        pub ms1_fine_shape: f32,
        /// Pearson correlation of the per-scan M0 and M+1 points
        pub ms1_fine_iso_corr: f32,
    }
}

feature_block! {
    /// The apex view on the isotope XICs, the isotopes summed over the apex cycles of the fragment profile: what
    /// alphaDIA's MS1 calibration (`FeatureSet::Ms1Calibration`) needs to pick precursors with an MS1 signal and their
    /// mass error. All 0 without MS1 data or without library isotopes.
    pub struct Ms1ApexFeatures {
        /// cosine of the apex isotope intensities M0.. with the library isotope abundances
        pub ms1_iso_cosine: f32,
        /// number of isotopes M0.. with signal at the apex
        pub ms1_n_isotopes: f32,
        /// log10 of the monoisotopic intensity summed over the apex cycles
        pub ms1_log_m0_apex: f32,
        /// intensity-weighted signed mass error of M0 over the apex cycles in ppm, of the peak closest to M0 in each
        /// scan (`calculate_ms1_apex_features`); 0 without M0 signal
        pub ms1_ppm_signed: f32,
    }
}

/// m/z of the isotope traces M-ISOTOPES_BELOW .. M+(num_isotopes-1) of a precursor.
pub fn isotope_trace_mz(mono_mz: f32, charge: u8, num_isotopes: usize) -> Vec<f32> {
    (0..ISOTOPES_BELOW + num_isotopes)
        .map(|k| {
            isotope_mz(
                mono_mz,
                charge,
                (k as isize - ISOTOPES_BELOW as isize) as IsotopeOffset,
            )
        })
        .collect()
}

/// The cycle of each MS1 scan at `scan_rt` among the cycles starting at `cycle_rt` (ascending): the last cycle that
/// starts at or before the scan, 0 for a scan before the first.
pub fn scan_cycles(scan_rt: &[f32], cycle_rt: &[f32]) -> Vec<usize> {
    scan_rt
        .iter()
        .map(|&t| cycle_rt.partition_point(|&c| c <= t).saturating_sub(1))
        .collect()
}

/// The per-scan isotope XICs summed over the MS1 scans of each of `n_cycles` cycles (`scan_cycle`: the cycle of each
/// scan), with the intensity-weighted mean of the observed m/z.
pub fn sum_to_cycles(
    dense_xic: &Array2<f32>,
    dense_mz: &Array2<f32>,
    scan_cycle: &[usize],
    n_cycles: usize,
) -> (Array2<f32>, Array2<f32>) {
    let n_traces = dense_xic.nrows();
    let mut cycle_xic = Array2::<f32>::zeros((n_traces, n_cycles));
    let mut weighted_mz = Array2::<f32>::zeros((n_traces, n_cycles));
    for (scan, &cycle) in scan_cycle.iter().enumerate() {
        if cycle >= n_cycles {
            continue;
        }
        for k in 0..n_traces {
            let intensity = dense_xic[[k, scan]];
            cycle_xic[[k, cycle]] += intensity;
            weighted_mz[[k, cycle]] += intensity * dense_mz[[k, scan]];
        }
    }
    let cycle_mz = Array2::from_shape_fn((n_traces, n_cycles), |(k, c)| {
        if cycle_xic[[k, c]] > 0.0 {
            weighted_mz[[k, c]] / cycle_xic[[k, c]]
        } else {
            0.0
        }
    });
    (cycle_xic, cycle_mz)
}

/// The isotope intensities M0.. of `cycle_xic` ([trace, cycle], traces as in `isotope_trace_mz`) summed over the
/// apex cycles `start..stop` around `apex`, the apex of the candidate's median fragment profile over the same cycles,
/// with that window. None if the traces do not fit.
fn apex_isotope_sums(
    cycle_xic: &Array2<f32>,
    num_isotopes: usize,
    apex: usize,
) -> Option<(Vec<f32>, usize, usize)> {
    let n_cycles = cycle_xic.ncols();
    if num_isotopes == 0 || apex >= n_cycles || cycle_xic.nrows() != ISOTOPES_BELOW + num_isotopes {
        return None;
    }
    let (start, stop) = apex_window(apex, APEX_HALF_WIDTH, n_cycles);
    let apex_isotopes = (0..num_isotopes)
        .map(|k| {
            (start..stop)
                .map(|c| cycle_xic[[ISOTOPES_BELOW + k, c]])
                .sum()
        })
        .collect();
    Some((apex_isotopes, start, stop))
}

/// `ms1_iso_m1_err` of the MS1 block from the apex isotope sums (`apex_isotope_sums`): log2 of the observed apex
/// M+1/M0 ratio minus log2 of the library ratio, 0 without M0 or library M+1, or if the traces do not fit.
fn apex_isotope_ratio_error(
    cycle_xic: &Array2<f32>,
    isotope_intensity: &[f32],
    apex: usize,
) -> f32 {
    let Some((apex_isotopes, _, _)) = apex_isotope_sums(cycle_xic, isotope_intensity.len(), apex)
    else {
        return 0.0;
    };
    let m0 = apex_isotopes[0];
    let iso_m1_err = if m0 > 0.0
        && isotope_intensity.len() > 1
        && isotope_intensity[0] > 0.0
        && isotope_intensity[1] > 0.0
    {
        ((apex_isotopes[1] + LOG_EPSILON) / (m0 + LOG_EPSILON)).log2()
            - (isotope_intensity[1] / isotope_intensity[0]).log2()
    } else {
        0.0
    };
    finite_or_zero(iso_m1_err)
}

/// The MS1 apex block of one candidate from its MS1 observation's arrays (`dense_xic`, `dense_mz`: [isotope, scan]
/// over the MS1 scans at `scan_rt`), summed over the scans of each of the candidate's cycles (`cycle_rt`).
/// `mono_mz` and `isotope_intensity` are the precursor's search m/z and library isotope abundances,
/// `fragment_apex` the apex of its median fragment profile over the candidate's cycles. The M0 m/z is that of the peak closest to M0 in each scan
/// (`m0_closest_mz`), so that another peak in the MS1 tolerance does not shift the mass error. All 0 without MS1
/// scans or library isotopes.
#[allow(clippy::too_many_arguments)]
pub fn calculate_ms1_apex_features(
    dense_xic: &Array2<f32>,
    dense_mz: &Array2<f32>,
    m0_closest_mz: &[f32],
    scan_rt: &[f32],
    cycle_rt: &[f32],
    mono_mz: f32,
    isotope_intensity: &[f32],
    fragment_apex: usize,
) -> Ms1ApexFeatures {
    let scan_cycle = scan_cycles(scan_rt, cycle_rt);
    let mut dense_mz = dense_mz.clone();
    if dense_mz.nrows() > ISOTOPES_BELOW && m0_closest_mz.len() == dense_mz.ncols() {
        dense_mz
            .row_mut(ISOTOPES_BELOW)
            .assign(&Array1::from_vec(m0_closest_mz.to_vec()));
    }
    let (cycle_xic, cycle_mz) = sum_to_cycles(dense_xic, &dense_mz, &scan_cycle, cycle_rt.len());
    let Some((apex_isotopes, start, stop)) =
        apex_isotope_sums(&cycle_xic, isotope_intensity.len(), fragment_apex)
    else {
        return Ms1ApexFeatures::default();
    };
    let m0 = apex_isotopes[0];

    let dot: f32 = apex_isotopes
        .iter()
        .zip(isotope_intensity)
        .map(|(a, i)| a * i)
        .sum();
    let norm = apex_isotopes.iter().map(|a| a * a).sum::<f32>().sqrt()
        * isotope_intensity.iter().map(|i| i * i).sum::<f32>().sqrt();
    let iso_cosine = if norm > 0.0 { dot / norm } else { 0.0 };

    let n_isotopes = apex_isotopes.iter().filter(|&&a| a > 0.0).count() as f32;

    let mono_row = ISOTOPES_BELOW;
    let mut error_sum = 0.0f32;
    let mut weight_sum = 0.0f32;
    for c in start..stop {
        let intensity = cycle_xic[[mono_row, c]];
        if intensity > 0.0 {
            error_sum += (cycle_mz[[mono_row, c]] - mono_mz) / mono_mz * 1e6 * intensity;
            weight_sum += intensity;
        }
    }
    let ppm_signed = if weight_sum > 0.0 {
        error_sum / weight_sum
    } else {
        0.0
    };

    Ms1ApexFeatures {
        ms1_iso_cosine: finite_or_zero(iso_cosine),
        ms1_n_isotopes: n_isotopes,
        ms1_log_m0_apex: finite_or_zero((m0 + LOG_EPSILON).log10()),
        ms1_ppm_signed: finite_or_zero(ppm_signed),
    }
}

/// The MS1 block of one candidate from its MS1 observation's arrays, all over the MS1 scans at `scan_rt`.
///
/// * `dense_xic`, `dense_mz` - isotope XICs M-1 .. M+(n-1) at the MS1 mass tolerance: [isotope, scan]
/// * `dense_xic_accurate` - M0 and M+1 at ACCURATE_PPM: [2, scan], or empty
/// * `cycle_rt` - RT of the candidate's cycles; each scan belongs to the last cycle that starts at or before it
/// * `isotope_intensity` - the precursor's library isotope abundances M0..
/// * `fragment_profile` - the median fragment profile over the candidate's cycles, `apex` the column of its apex
/// * `fragment_position` - position of the precursor's MS2 windows within the cycle (fraction of the cycle)
/// * `fwhm_rt` - FWHM of the fragment profile in RT
///
/// The isotope XICs summed over the scans of each cycle are compared with the whole fragment profile and
/// at its apex (`ms1_iso_m1_err`); the accurate-mass traces count the apex scans with M0 / M+1 close to the MS1
/// m/z; M0 / M+1 of each scan are compared with the fragment peak at the scans' own times. Without
/// MS1 scans the features are 0.
#[allow(clippy::too_many_arguments)]
pub fn calculate_ms1_features(
    dense_xic: &Array2<f32>,
    dense_mz: &Array2<f32>,
    dense_xic_accurate: &Array2<f32>,
    scan_rt: &[f32],
    cycle_rt: &[f32],
    isotope_intensity: &[f32],
    fragment_profile: &[f32],
    apex: usize,
    fragment_position: f32,
    fwhm_rt: f32,
) -> Ms1Features {
    let mut features = Ms1Features::default();
    if scan_rt.is_empty() || dense_xic.nrows() != ISOTOPES_BELOW + isotope_intensity.len() {
        return features;
    }
    let scan_cycle = scan_cycles(scan_rt, cycle_rt);
    let (cycle_xic, _) = sum_to_cycles(dense_xic, dense_mz, &scan_cycle, cycle_rt.len());
    set_profile_features(
        &mut features,
        &cycle_xic,
        isotope_intensity,
        fragment_profile,
        apex,
    );
    features.ms1_iso_m1_err = apex_isotope_ratio_error(&cycle_xic, isotope_intensity, apex);

    set_accuracy_features(&mut features, dense_xic_accurate, &scan_cycle, apex);
    if dense_xic.nrows() >= ISOTOPES_BELOW + 2 {
        set_fine_features(
            &mut features,
            &dense_xic.row(ISOTOPES_BELOW).to_vec(),
            &dense_xic.row(ISOTOPES_BELOW + 1).to_vec(),
            scan_rt,
            cycle_rt,
            fragment_position,
            fragment_profile,
            apex,
            fwhm_rt,
        );
    }

    features
}

/// Least-squares scale `a >= 0` of `profile` that fits `xic` (`xic ~ a * profile`).
fn profile_scale(xic: &[f32], profile: &[f32], profile_norm: f32) -> f32 {
    if profile_norm <= 0.0 {
        return 0.0;
    }
    let dot: f32 = xic.iter().zip(profile).map(|(x, m)| x * m).sum();
    (dot / profile_norm).max(0.0)
}

/// Sets the elution-profile features (`ms1_signal_at_apex`, `ms1_isotope_correlation`, `ms1_isotope_cosine`,
/// `ms1_m_minus_1_frac`, `ms1_log_intensity`) from the isotope XICs (`dense_xic`: [trace, cycle], traces
/// M-1 .. M+(n-1)); leaves them unchanged if the traces do not fit.
///
/// `fragment_profile` is the candidate's median fragment profile over the same cycles and `apex` its apex column
/// (`utils::profile_apex`). Only the first `NUM_PROFILE_ISOTOPES` library abundances are used; with fewer, the
/// cosine and the isotope correlation use those there are.
fn set_profile_features(
    features: &mut Ms1Features,
    dense_xic: &Array2<f32>,
    isotope_intensity: &[f32],
    fragment_profile: &[f32],
    apex: usize,
) {
    let num_isotopes = isotope_intensity.len().min(NUM_PROFILE_ISOTOPES);
    let n_cycles = dense_xic.ncols();
    if num_isotopes == 0
        || n_cycles == 0
        || dense_xic.nrows() != ISOTOPES_BELOW + isotope_intensity.len()
        || fragment_profile.len() != n_cycles
    {
        return;
    }

    // trace of isotope k (M-1 is k = -1)
    let trace =
        |k: i32| -> Vec<f32> { dense_xic.row((k + ISOTOPES_BELOW as i32) as usize).to_vec() };
    let mono = trace(0);

    let profile_norm: f32 = fragment_profile.iter().map(|m| m * m).sum();
    let profile_max = fragment_profile.iter().cloned().fold(0.0f32, f32::max);
    let scale = |k: i32| profile_scale(&trace(k), fragment_profile, profile_norm);

    let ms1_signal_at_apex = if apex < n_cycles && mono[apex] > 0.0 {
        1.0
    } else {
        0.0
    };
    let ms1_isotope_correlation = if num_isotopes > 1 {
        (1..num_isotopes as i32)
            .map(|k| calculate_correlation_safe(&trace(k), fragment_profile))
            .sum::<f32>()
            / (num_isotopes - 1) as f32
    } else {
        0.0
    };

    let observed: Vec<f32> = (0..num_isotopes as i32).map(scale).collect();
    let library = &isotope_intensity[..num_isotopes];
    let dot: f32 = observed.iter().zip(library).map(|(o, t)| o * t).sum();
    let norm_observed = observed.iter().map(|o| o * o).sum::<f32>().sqrt();
    let norm_library = library.iter().map(|t| t * t).sum::<f32>().sqrt();
    let ms1_isotope_cosine = if norm_observed > 0.0 && norm_library > 0.0 {
        dot / (norm_observed * norm_library)
    } else {
        0.0
    };

    let (scale_minus1, scale_mono) = (scale(-1), observed[0]);
    let ms1_m_minus_1_frac = if scale_minus1 + scale_mono > 0.0 {
        scale_minus1 / (scale_minus1 + scale_mono)
    } else {
        0.0
    };

    features.ms1_signal_at_apex = ms1_signal_at_apex;
    features.ms1_isotope_correlation = finite_or_zero(ms1_isotope_correlation);
    features.ms1_isotope_cosine = finite_or_zero(ms1_isotope_cosine);
    features.ms1_m_minus_1_frac = finite_or_zero(ms1_m_minus_1_frac);
    features.ms1_log_intensity = finite_or_zero((1.0 + scale_mono * profile_max).log10());
}

/// Sets `ms1_m0_accurate_share` and `ms1_m1_accurate_share`: the shares of the apex points (MS1 scans in the apex
/// cycles, at most APEX_HALF_WIDTH from the apex `apex` of the fragment profile) with M0 and with M+1 signal in the
/// accurate-mass traces. Leaves them unchanged without accurate traces or apex points.
///
/// `dense_xic_accurate` is [2, scan] (rows M0, M+1, extracted at ACCURATE_PPM) and `scan_cycle` the cycle of each scan
/// among the candidate's cycles; the scans are kept apart because a cycle sum would count a peak once per cycle however
/// many scans carry it.
fn set_accuracy_features(
    features: &mut Ms1Features,
    dense_xic_accurate: &Array2<f32>,
    scan_cycle: &[usize],
    apex: usize,
) {
    if dense_xic_accurate.nrows() < 2 || dense_xic_accurate.ncols() != scan_cycle.len() {
        return;
    }
    let mut hits = [0usize; 2];
    let mut points = 0usize;
    for (scan, &cycle) in scan_cycle.iter().enumerate() {
        if cycle.abs_diff(apex) > APEX_HALF_WIDTH {
            continue;
        }
        points += 1;
        for (k, hit) in hits.iter_mut().enumerate() {
            if dense_xic_accurate[[k, scan]] > 0.0 {
                *hit += 1;
            }
        }
    }
    if points == 0 {
        return;
    }
    features.ms1_m0_accurate_share = hits[0] as f32 / points as f32;
    features.ms1_m1_accurate_share = hits[1] as f32 / points as f32;
}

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
fn set_fine_features(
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

/// Mean position within the DIA cycle (`positions`, one per quadrupole observation) of the observations a candidate's
/// fragment XICs were extracted from; 0 without them.
pub fn fragment_position(observation_indices: &[usize], positions: &[f32]) -> f32 {
    let known: Vec<f32> = observation_indices
        .iter()
        .filter_map(|&idx| positions.get(idx).copied())
        .collect();
    if known.is_empty() {
        0.0
    } else {
        known.iter().sum::<f32>() / known.len() as f32
    }
}

#[cfg(test)]
mod tests;
