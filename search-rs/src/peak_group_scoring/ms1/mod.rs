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
//! (`Ms1Observation`), only when the feature set has the MS1 block; the block then reads that observation only.
//!
//! A candidate without library isotopes (no `i_0`, `i_1`, ... columns in the library) or a run without MS1 scans gets 0
//! in every feature. All values are finite, never NaN, because NaN rows are dropped before the classifier.

use numpy::ndarray::{s, Array2};

use crate::candidate::Candidate;
use crate::dense_xic_observation::DenseXICMZObservation;
use crate::dia_data::DIAData;
use crate::peak_group_scoring::feature_block::feature_block;
use crate::peak_group_scoring::observation::PeakGroupObservation;
use crate::peak_group_scoring::utils::{apex_window, finite_or_zero};
use crate::peak_group_scoring::window_share::apex_column;
use crate::precursor::{Precursor, PrecursorIsotopes};
use crate::traits::DIADataTrait;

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

impl Ms1Features {
    /// Feature values for a candidate without MS1 data or without library isotopes.
    pub fn missing() -> Self {
        Self::default()
    }
}

feature_block! {
    /// The apex view on the isotope XICs, the isotopes summed over the apex cycles of the fragment profile: what
    /// alphaDIA's MS1 calibration pre-pass (`PeakGroupScoring::score_ms1_calibration`) needs to pick confident
    /// precursors and their mass error. All 0 without MS1 data or without library isotopes.
    pub struct Ms1ApexFeatures {
        /// cosine of the apex isotope intensities M0.. with the library isotope abundances
        pub ms1_iso_cosine: f32,
        /// number of isotopes M0.. with signal at the apex
        pub ms1_n_isotopes: f32,
        /// log10 of the monoisotopic intensity summed over the apex cycles
        pub ms1_log_m0_apex: f32,
        /// intensity-weighted signed mass error of M0 at the apex in ppm; 0 without M0 signal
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

/// The MS1 survey scans of a run, found once before the candidates are scored, with the position of every
/// observation within the DIA cycle.
#[derive(Debug, Default)]
pub struct Ms1Scans {
    /// the quadrupole observations of the MS1 scans, which carry no isolation window (alpharaw stores [-1, -1])
    pub observation_indices: Vec<usize>,
    /// position of every quadrupole observation within the DIA cycle as a fraction of the cycle (0..1)
    cycle_positions: Vec<f32>,
}

impl Ms1Scans {
    /// The MS1 scans of `dia_data`. The cycle positions are those of `DIAData::set_cycle_positions`, else each
    /// observation's index over the number of observations per cycle.
    pub fn new(dia_data: &DIAData) -> Self {
        let observations = &dia_data.quadrupole_observations;
        let observation_indices = observations
            .iter()
            .enumerate()
            .filter(|(_, observation)| observation.isolation_window[1] < 0.0)
            .map(|(idx, _)| idx)
            .collect();
        let cycle_positions = if dia_data.cycle_positions.len() == observations.len() {
            dia_data.cycle_positions.clone()
        } else {
            (0..observations.len())
                .map(|idx| idx as f32 / observations.len().max(1) as f32)
                .collect()
        };
        Self {
            observation_indices,
            cycle_positions,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.observation_indices.is_empty()
    }

    fn position(&self, observation_idx: usize) -> f32 {
        self.cycle_positions
            .get(observation_idx)
            .copied()
            .unwrap_or(0.0)
    }
}

/// The MS1 slice of one candidate, extracted with its fragment XICs in `PeakGroupObservation` when the feature set has
/// the MS1 block (and for the MS1 calibration pre-pass): the isotope XICs M-1 .. M+(n-1) of its precursor over the MS1
/// scans and the candidate's cycles, at the precursor's MS1 m/z and the MS1 mass tolerance.
pub struct Ms1Observation {
    pub isotopes: PrecursorIsotopes,
    /// m/z of the traces M-1 .. M+(n-1)
    pub traces: Vec<f32>,
    /// isotope XICs summed over the MS1 scans of a cycle: [trace, cycle]
    pub dense_xic: Array2<f32>,
    /// observed m/z of `dense_xic`: [trace, cycle]
    pub dense_mz: Array2<f32>,
    /// the M0 / M+1 traces of each MS1 scan apart; `None` for the calibration pre-pass, which does not read them
    pub scans: Option<Ms1ScanTraces>,
}

/// The M0 / M+1 traces of each MS1 scan apart, over the candidate's cycles.
pub struct Ms1ScanTraces {
    /// M0 and M+1 at `ACCURATE_PPM`, one [2, cycle] array per MS1 scan; empty with fewer than two library isotopes
    pub accurate: Vec<Array2<f32>>,
    /// M0 at the MS1 mass tolerance: [scan, cycle]
    pub m0: Array2<f32>,
    /// M+1 at the MS1 mass tolerance: [scan, cycle]
    pub m1: Array2<f32>,
    /// position of each MS1 scan within the DIA cycle
    pub ms1_position: Vec<f32>,
    /// mean position of the fragment XICs' quadrupole observations within the DIA cycle
    pub fragment_position: f32,
    /// retention time of the candidate's cycles
    pub cycle_rt: Vec<f32>,
}

impl Ms1Observation {
    /// The summed isotope XICs of `precursor` over the MS1 scans and the candidate's cycles; None without MS1 scans or
    /// without library isotopes for the precursor.
    pub fn new<T: DIADataTrait>(
        dia_data: &T,
        precursor: &Precursor,
        candidate: &Candidate,
        ms1_scans: &Ms1Scans,
        ms1_mass_tolerance: f32,
    ) -> Option<Self> {
        if ms1_scans.is_empty() {
            return None;
        }
        let isotopes = precursor.isotopes.clone()?;
        let traces = isotope_mz(isotopes.ms1_mz, isotopes.charge, isotopes.abundance.len());
        let xic = DenseXICMZObservation::from_observations(
            dia_data,
            ms1_scans.observation_indices.clone(),
            candidate.cycle_start,
            candidate.cycle_stop,
            ms1_mass_tolerance,
            &traces,
        );
        Some(Self {
            isotopes,
            traces,
            dense_xic: xic.dense_xic,
            dense_mz: xic.dense_mz,
            scans: None,
        })
    }

    /// Adds the M0 / M+1 traces of each MS1 scan apart, which the MS1 block reads besides the summed XICs.
    /// `fragment_observations` are the quadrupole observations of the candidate's fragment XICs.
    pub fn with_scan_traces<T: DIADataTrait>(
        mut self,
        dia_data: &T,
        candidate: &Candidate,
        ms1_scans: &Ms1Scans,
        ms1_mass_tolerance: f32,
        fragment_observations: &[usize],
    ) -> Self {
        let scan_xic = |observation: usize, tolerance: f32, mz: &[f32]| {
            DenseXICMZObservation::from_observations(
                dia_data,
                vec![observation],
                candidate.cycle_start,
                candidate.cycle_stop,
                tolerance,
                mz,
            )
            .dense_xic
        };
        let scans = &ms1_scans.observation_indices;

        let accurate_mz = &self.traces[ISOTOPES_BELOW..(ISOTOPES_BELOW + 2).min(self.traces.len())];
        let accurate = if accurate_mz.len() == 2 {
            scans
                .iter()
                .map(|&observation| scan_xic(observation, ACCURATE_PPM, accurate_mz))
                .collect()
        } else {
            Vec::new()
        };

        let ms1_mz = self.isotopes.ms1_mz;
        let fine_mz = [
            ms1_mz,
            ms1_mz + C13_MASS_DELTA / self.isotopes.charge.max(1) as f32,
        ];
        let n_cycles = candidate.cycle_stop - candidate.cycle_start;
        let mut m0 = Array2::<f32>::zeros((scans.len(), n_cycles));
        let mut m1 = m0.clone();
        for (row, &observation) in scans.iter().enumerate() {
            let xic = scan_xic(observation, ms1_mass_tolerance, &fine_mz);
            m0.row_mut(row).assign(&xic.row(0));
            m1.row_mut(row).assign(&xic.row(1));
        }

        let fragment_position = if fragment_observations.is_empty() {
            0.0
        } else {
            fragment_observations
                .iter()
                .map(|&observation| ms1_scans.position(observation))
                .sum::<f32>()
                / fragment_observations.len() as f32
        };
        self.scans = Some(Ms1ScanTraces {
            accurate,
            m0,
            m1,
            ms1_position: scans
                .iter()
                .map(|&observation| ms1_scans.position(observation))
                .collect(),
            fragment_position,
            cycle_rt: dia_data
                .rt_index()
                .rt
                .slice(s![candidate.cycle_start..candidate.cycle_stop])
                .to_vec(),
        });
        self
    }
}

/// The apex features of one candidate for the MS1 calibration pre-pass; all 0 without its MS1 observation.
pub fn calculate_ms1_apex_calibration(observation: &PeakGroupObservation) -> Ms1ApexFeatures {
    observation
        .ms1
        .as_ref()
        .map_or_else(Ms1ApexFeatures::default, |ms1| {
            calculate_ms1_apex_features(
                &ms1.dense_xic,
                &ms1.dense_mz,
                ms1.isotopes.ms1_mz,
                &ms1.isotopes.abundance,
                &observation.median_profile_filtered,
            )
            .0
        })
}

/// The MS1 block of one candidate from its MS1 observation: the isotope XICs summed over the MS1 scans of a cycle,
/// against the whole fragment profile (`profile`) and at its apex (`ms1_iso_m1_err`); the M0 / M+1 traces of each MS1
/// scan apart at ACCURATE_PPM (`accuracy`) and at the MS1 mass tolerance, at the scans' own times (`fine`). Without
/// an MS1 observation (no MS1 scans, or no library isotopes for the precursor) the block takes its missing values.
pub fn calculate_ms1_features(
    observation: &PeakGroupObservation,
    candidate: &Candidate,
    fwhm_rt: f32,
) -> Ms1Features {
    let Some(ms1) = &observation.ms1 else {
        return Ms1Features::missing();
    };
    let mut features = Ms1Features::missing();
    let fragment_profile = &observation.median_profile_filtered;
    let apex = apex_column(
        fragment_profile,
        candidate.cycle_center.saturating_sub(candidate.cycle_start),
    );
    let isotope_intensity = &ms1.isotopes.abundance;
    set_profile_features(
        &mut features,
        &ms1.dense_xic,
        isotope_intensity,
        fragment_profile,
        apex,
    );
    features.ms1_iso_m1_err = calculate_ms1_apex_features(
        &ms1.dense_xic,
        &ms1.dense_mz,
        ms1.isotopes.ms1_mz,
        isotope_intensity,
        fragment_profile,
    )
    .1;

    if let Some(scans) = &ms1.scans {
        if !scans.accurate.is_empty() {
            set_accuracy_features(&mut features, &scans.accurate, fragment_profile);
        }
        set_fine_features(
            &mut features,
            &scans.m0,
            &scans.m1,
            &scans.ms1_position,
            &scans.cycle_rt,
            scans.fragment_position,
            fragment_profile,
            fwhm_rt,
        );
    }

    features
}
