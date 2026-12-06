//! MS1 precursor-isotope features of a candidate peak group (final feature set only).
//!
//! The isotope XICs M-1 .. M+(n-1) are extracted from the MS1 survey scans over the candidate's cycles at the MS1 m/z
//! the library sets per precursor (alphaDIA: every precursor at its own m/z, shifted by its MS1 calibration), at the
//! calibrated MS1 tolerance. The block combines four views on them:
//! - the whole candidate window against the median fragment profile (`profile`),
//! - the isotope ratio M+1/M0 at the fragment apex (`ms1_iso_m1_err`, `calculate_ms1_apex_features` here),
//! - the share of apex scans with an M0 / M+1 peak close to the calibrated m/z (`accuracy`),
//! - the M0 / M+1 points of each MS1 scan at its own time within the cycle (`fine`).
//!
//! The ten features are the ones a feature selection kept from a larger pool of MS1 features on HeLa 2-12 min
//! gradients, plasma and ProteoBench.
//!
//! The XICs are extracted once per candidate, with its fragment XICs, into `PeakGroupObservation::ms1`
//! (`Ms1Observation`), only when the feature set has the MS1 or the MS1 apex block; the blocks read that observation
//! only.
//!
//! A candidate without library isotopes (no `i_0`, `i_1`, ... columns in the library) or a run without MS1 scans gets 0
//! in every feature. All values are finite, never NaN, because NaN rows are dropped before the classifier.

use numpy::ndarray::{Array1, Array2};

use crate::candidate::Candidate;
use crate::dia_data::Ms1Data;
use crate::mz_index::MZIndex;
use crate::peak_group_scoring::feature_block::feature_block;
use crate::peak_group_scoring::utils::{apex_window, finite_or_zero};
use crate::peak_group_scoring::window_share::apex_column;
use crate::precursor::PrecursorIsotopes;
use crate::traits::QuadrupoleObservationTrait;

pub mod accuracy;
pub mod fine;
pub mod profile;

#[cfg(test)]
mod tests;

use accuracy::{set_accuracy_features, ACCURATE_PPM};
use fine::set_fine_features;
use profile::set_profile_features;

/// Mass difference between the 13C and 12C isotopes in Dalton.
pub const C13_MASS_DELTA: f32 = 1.003_354_8;
/// Isotope traces extracted below the monoisotopic one (M-1: another precursor's isotope on our M0).
pub const ISOTOPES_BELOW: usize = 1;
/// Cycles on each side of the fragment apex that count as the apex.
pub const APEX_HALF_WIDTH: usize = 1;
/// Added before logarithms so that an empty trace stays finite.
const LOG_EPSILON: f32 = 1.0;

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
        /// scan (`calculate_ms1_apex_calibration`); 0 without M0 signal
        pub ms1_ppm_signed: f32,
    }
}

/// m/z of the isotope traces M-ISOTOPES_BELOW .. M+(num_isotopes-1) of a precursor.
pub fn isotope_mz(mono_mz: f32, charge: u8, num_isotopes: usize) -> Vec<f32> {
    (0..ISOTOPES_BELOW + num_isotopes)
        .map(|k| mono_mz + (k as f32 - ISOTOPES_BELOW as f32) * C13_MASS_DELTA / charge as f32)
        .collect()
}

/// The apex features from the isotope XICs (`dense_xic`, `dense_mz`: [trace, cycle], traces as in `isotope_mz`), and
/// the MS1 block's `ms1_iso_m1_err` from the same apex isotopes: log2 of the observed apex M+1/M0 ratio minus log2 of
/// the library ratio, 0 without M0 or library M+1. All 0 if the traces do not fit.
///
/// `fragment_profile` is the candidate's median fragment profile over the same cycles.
pub fn calculate_ms1_apex_features(
    dense_xic: &Array2<f32>,
    dense_mz: &Array2<f32>,
    mono_mz: f32,
    isotope_intensity: &[f32],
    fragment_profile: &[f32],
) -> (Ms1ApexFeatures, f32) {
    let num_isotopes = isotope_intensity.len();
    let n_cycles = dense_xic.ncols();
    if num_isotopes == 0
        || n_cycles == 0
        || dense_xic.nrows() != ISOTOPES_BELOW + num_isotopes
        || fragment_profile.len() != n_cycles
    {
        return (Ms1ApexFeatures::default(), 0.0);
    }

    let (start, stop) = apex_window(fragment_profile, APEX_HALF_WIDTH);

    let apex_sum = |trace: usize| -> f32 { (start..stop).map(|c| dense_xic[[trace, c]]).sum() };
    let apex_isotopes: Vec<f32> = (0..num_isotopes)
        .map(|k| apex_sum(ISOTOPES_BELOW + k))
        .collect();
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

    let iso_m1_err =
        if m0 > 0.0 && num_isotopes > 1 && isotope_intensity[0] > 0.0 && isotope_intensity[1] > 0.0
        {
            ((apex_isotopes[1] + LOG_EPSILON) / (m0 + LOG_EPSILON)).log2()
                - (isotope_intensity[1] / isotope_intensity[0]).log2()
        } else {
            0.0
        };

    let mono_row = ISOTOPES_BELOW;
    let mut error_sum = 0.0f32;
    let mut weight_sum = 0.0f32;
    for c in start..stop {
        let intensity = dense_xic[[mono_row, c]];
        if intensity > 0.0 {
            error_sum += (dense_mz[[mono_row, c]] - mono_mz) / mono_mz * 1e6 * intensity;
            weight_sum += intensity;
        }
    }
    let ppm_signed = if weight_sum > 0.0 {
        error_sum / weight_sum
    } else {
        0.0
    };

    let apex = Ms1ApexFeatures {
        ms1_iso_cosine: finite_or_zero(iso_cosine),
        ms1_n_isotopes: n_isotopes,
        ms1_log_m0_apex: finite_or_zero((m0 + LOG_EPSILON).log10()),
        ms1_ppm_signed: finite_or_zero(ppm_signed),
    };
    (apex, finite_or_zero(iso_m1_err))
}

/// The MS1 slice of one candidate: its isotope XICs over the MS1 scans within the candidate's RT range, from the
/// start of its first cycle up to the start of the cycle after its last. The block reads the precursor's isotopes from
/// the precursor, not from here.
pub struct Ms1Observation {
    /// first MS1 scan, index into `DIAData.ms1.rt_values`
    pub scan_start_idx: usize,
    /// MS1 scan after the last one
    pub scan_stop_idx: usize,
    /// isotope XICs M-1 .. M+(n-1) (`isotope_mz`) at the MS1 mass tolerance: [isotope, scan]
    pub dense_xic: Array2<f32>,
    /// observed m/z of `dense_xic`: [isotope, scan]
    pub dense_mz: Array2<f32>,
    /// M0 and M+1 at ACCURATE_PPM: [2, scan]; empty with fewer than two library isotopes or without the MS1 block,
    /// which alone reads it
    pub dense_xic_accurate: Array2<f32>,
    /// m/z of the peak closest to M0 at the MS1 mass tolerance in each scan, 0 without a peak: [scan]; empty without
    /// the MS1 apex block, which alone reads it
    pub m0_closest_mz: Vec<f32>,
}

impl Ms1Observation {
    /// No MS1 scans: the slice of a candidate in a run without MS1 data or of a precursor without library isotopes.
    pub fn empty() -> Self {
        Self {
            scan_start_idx: 0,
            scan_stop_idx: 0,
            dense_xic: Array2::zeros((0, 0)),
            dense_mz: Array2::zeros((0, 0)),
            dense_xic_accurate: Array2::zeros((0, 0)),
            m0_closest_mz: Vec::new(),
        }
    }

    /// The isotope XICs of a precursor with `isotopes` over the MS1 scans of `candidate`'s cycles (`cycle_rt`: the RT
    /// of every cycle of the run), at `ms1_mass_tolerance`; with `accurate`, also M0 and M+1 at ACCURATE_PPM; with
    /// `closest`, also the m/z of the peak closest to M0 in each scan.
    pub fn new(
        ms1: &Ms1Data,
        isotopes: &PrecursorIsotopes,
        candidate: &Candidate,
        cycle_rt: &Array1<f32>,
        ms1_mass_tolerance: f32,
        accurate: bool,
        closest: bool,
    ) -> Self {
        let rt_start = cycle_rt[candidate.cycle_start];
        let rt_stop = cycle_rt
            .get(candidate.cycle_stop)
            .copied()
            .unwrap_or(f32::INFINITY);
        let (scan_start_idx, scan_stop_idx) = ms1.scan_range(rt_start, rt_stop);
        let n_scans = scan_stop_idx - scan_start_idx;
        let observation = &ms1.quadrupole_observation;
        let mz_index = MZIndex::global();

        let traces = isotope_mz(isotopes.ms1_mz, isotopes.charge, isotopes.abundance.len());
        let mut dense_xic = Array2::zeros((traces.len(), n_scans));
        let mut dense_mz = Array2::zeros((traces.len(), n_scans));
        for (k, &mz) in traces.iter().enumerate() {
            observation.fill_xic_and_mz_slice(
                mz_index,
                &mut dense_xic.row_mut(k),
                &mut dense_mz.row_mut(k),
                scan_start_idx,
                scan_stop_idx,
                ms1_mass_tolerance,
                mz,
            );
        }

        let accurate_mz = &traces[ISOTOPES_BELOW..(ISOTOPES_BELOW + 2).min(traces.len())];
        let mut dense_xic_accurate = Array2::zeros((0, n_scans));
        if accurate && accurate_mz.len() == 2 {
            dense_xic_accurate = Array2::zeros((2, n_scans));
            for (k, &mz) in accurate_mz.iter().enumerate() {
                observation.fill_xic_slice(
                    mz_index,
                    &mut dense_xic_accurate.row_mut(k),
                    scan_start_idx,
                    scan_stop_idx,
                    ACCURATE_PPM,
                    mz,
                );
            }
        }

        let mut m0_closest_mz = Vec::new();
        if closest {
            let mut closest_mz = Array1::zeros(n_scans);
            observation.fill_closest_mz_slice(
                mz_index,
                &mut closest_mz.view_mut(),
                scan_start_idx,
                scan_stop_idx,
                ms1_mass_tolerance,
                traces[ISOTOPES_BELOW],
            );
            m0_closest_mz = closest_mz.to_vec();
        }

        Self {
            scan_start_idx,
            scan_stop_idx,
            dense_xic,
            dense_mz,
            dense_xic_accurate,
            m0_closest_mz,
        }
    }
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

/// The apex features for the MS1 calibration from a candidate's isotope XICs (`dense_xic`, `dense_mz`:
/// [isotope, scan] over the MS1 scans at `scan_rt`), summed over the scans of each of the candidate's cycles
/// (`cycle_rt`). `ms1_mz` and `isotope_intensity` are the precursor's; `fragment_profile` its median fragment profile.
/// The M0 m/z is that of the peak closest to M0 in each scan (`m0_closest_mz`), so that another peak in the MS1
/// tolerance does not shift the mass error. All 0 without MS1 scans or library isotopes.
#[allow(clippy::too_many_arguments)]
pub fn calculate_ms1_apex_calibration(
    dense_xic: &Array2<f32>,
    dense_mz: &Array2<f32>,
    m0_closest_mz: &[f32],
    scan_rt: &[f32],
    cycle_rt: &[f32],
    ms1_mz: f32,
    isotope_intensity: &[f32],
    fragment_profile: &[f32],
) -> Ms1ApexFeatures {
    let scan_cycle = scan_cycles(scan_rt, cycle_rt);
    let mut dense_mz = dense_mz.clone();
    if dense_mz.nrows() > ISOTOPES_BELOW && m0_closest_mz.len() == dense_mz.ncols() {
        dense_mz
            .row_mut(ISOTOPES_BELOW)
            .assign(&Array1::from_vec(m0_closest_mz.to_vec()));
    }
    let (cycle_xic, cycle_mz) = sum_to_cycles(dense_xic, &dense_mz, &scan_cycle, cycle_rt.len());
    calculate_ms1_apex_features(
        &cycle_xic,
        &cycle_mz,
        ms1_mz,
        isotope_intensity,
        fragment_profile,
    )
    .0
}

/// The MS1 block of one candidate from its MS1 observation's arrays, all over the MS1 scans at `scan_rt`.
///
/// * `dense_xic`, `dense_mz` - isotope XICs M-1 .. M+(n-1) at the MS1 mass tolerance: [isotope, scan]
/// * `dense_xic_accurate` - M0 and M+1 at ACCURATE_PPM: [2, scan], or empty
/// * `cycle_rt` - RT of the candidate's cycles; each scan belongs to the last cycle that starts at or before it
/// * `isotopes` - the precursor's MS1 m/z, charge and library isotope abundances
/// * `fragment_profile` - the median fragment profile over the candidate's cycles, `cycle_center` the fallback apex
/// * `fragment_position` - position of the precursor's MS2 windows within the cycle (fraction of the cycle)
/// * `fwhm_rt` - FWHM of the fragment profile in RT
///
/// The isotope XICs summed over the scans of each cycle are compared with the whole fragment profile (`profile`) and
/// at its apex (`ms1_iso_m1_err`); the accurate-mass traces count the apex scans with M0 / M+1 close to the MS1 m/z
/// (`accuracy`); M0 / M+1 of each scan are compared with the fragment peak at the scans' own times (`fine`). Without
/// MS1 scans the features are 0.
#[allow(clippy::too_many_arguments)]
pub fn calculate_ms1_features(
    dense_xic: &Array2<f32>,
    dense_mz: &Array2<f32>,
    dense_xic_accurate: &Array2<f32>,
    scan_rt: &[f32],
    cycle_rt: &[f32],
    isotopes: &PrecursorIsotopes,
    fragment_profile: &[f32],
    cycle_center: usize,
    fragment_position: f32,
    fwhm_rt: f32,
) -> Ms1Features {
    let mut features = Ms1Features::default();
    let isotope_intensity = &isotopes.abundance;
    if scan_rt.is_empty() || dense_xic.nrows() != ISOTOPES_BELOW + isotope_intensity.len() {
        return features;
    }
    let scan_cycle = scan_cycles(scan_rt, cycle_rt);
    let (cycle_xic, cycle_mz) = sum_to_cycles(dense_xic, dense_mz, &scan_cycle, cycle_rt.len());
    let apex = apex_column(fragment_profile, cycle_center);
    set_profile_features(
        &mut features,
        &cycle_xic,
        isotope_intensity,
        fragment_profile,
        apex,
    );
    features.ms1_iso_m1_err = calculate_ms1_apex_features(
        &cycle_xic,
        &cycle_mz,
        isotopes.ms1_mz,
        isotope_intensity,
        fragment_profile,
    )
    .1;

    set_accuracy_features(
        &mut features,
        dense_xic_accurate,
        &scan_cycle,
        fragment_profile,
    );
    if dense_xic.nrows() >= ISOTOPES_BELOW + 2 {
        set_fine_features(
            &mut features,
            &dense_xic.row(ISOTOPES_BELOW).to_vec(),
            &dense_xic.row(ISOTOPES_BELOW + 1).to_vec(),
            scan_rt,
            cycle_rt,
            fragment_position,
            fragment_profile,
            fwhm_rt,
        );
    }

    features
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
