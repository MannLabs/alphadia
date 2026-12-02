use numpy::ndarray::{Array1, ArrayView1};

use crate::dia_data::AlphaRawView;
use crate::dia_data::{DIAData, Ms1Data};
use crate::mz_index::MZIndex;
use crate::quadrupole_observation::QuadrupoleObservation;
use crate::rt_index::RTIndex;

/// One spectrum as the observation builder reads it: its peaks `peak_start..peak_stop` in the peak arrays and the
/// index (MS2 cycle or MS1 scan) its peaks are stored under.
struct SpectrumPeaks {
    peak_start: usize,
    peak_stop: usize,
    index: u16,
}

/// DIAData builder with single-pass binning and full parallelization
pub struct DIADataBuilder;

impl DIADataBuilder {
    /// The MS2 isolation windows of the DIA cycle become one `QuadrupoleObservation` each, indexed by MS2 cycle. The
    /// MS1 survey scans (isolation window [-1, -1] in alpharaw) become `Ms1Data`, indexed by MS1 scan, wherever they
    /// sit in the cycle. The cycle RT (`rt_index`), `rt_values` and `cycle` are those of the whole acquisition cycle.
    pub fn from_alpha_raw(alpha_raw_view: &AlphaRawView) -> DIAData {
        let rt_index = RTIndex::from_alpha_raw(alpha_raw_view);

        let (quadrupole_observations, observation_slots) =
            Self::build_ms2_observations(alpha_raw_view);

        let is_ms1 = |spectrum_idx: usize| alpha_raw_view.isolation_upper_mz[spectrum_idx] < 0.0;
        let ms1_spectra: Vec<usize> = (0..alpha_raw_view.spectrum_rt.len())
            .filter(|&spectrum_idx| is_ms1(spectrum_idx))
            .collect();
        let ms1 = Self::build_ms1(
            &ms1_spectra
                .iter()
                .map(|&i| alpha_raw_view.spectrum_rt[i])
                .collect::<Vec<f32>>(),
            &ms1_spectra
                .iter()
                .map(|&i| alpha_raw_view.spectrum_peak_start_idx[i] as usize)
                .collect::<Vec<usize>>(),
            &ms1_spectra
                .iter()
                .map(|&i| alpha_raw_view.spectrum_peak_stop_idx[i] as usize)
                .collect::<Vec<usize>>(),
            alpha_raw_view.peak_mz,
            alpha_raw_view.peak_intensity,
        );

        DIAData {
            rt_index,
            quadrupole_observations,
            observation_slots,
            rt_values: alpha_raw_view.spectrum_rt.to_owned(),
            cycle: alpha_raw_view.cycle.to_owned(),
            ms1,
        }
    }

    /// The MS1 data of the MS1 scans with retention times `rt` (ascending) and peaks `peak_start..peak_stop`; None
    /// without scans, or with more scans than an observation can index (u16), which is reported.
    pub fn build_ms1(
        rt: &[f32],
        peak_start: &[usize],
        peak_stop: &[usize],
        peak_mz: ArrayView1<f32>,
        peak_intensity: ArrayView1<f32>,
    ) -> Option<Ms1Data> {
        if rt.is_empty() {
            return None;
        }
        if rt.len() > u16::MAX as usize + 1 {
            eprintln!(
                "Warning: {} MS1 scans are more than the {} an observation can index; the MS1 scans are not used",
                rt.len(),
                u16::MAX as usize + 1
            );
            return None;
        }
        let spectra: Vec<SpectrumPeaks> = (0..rt.len())
            .map(|scan| SpectrumPeaks {
                peak_start: peak_start[scan],
                peak_stop: peak_stop[scan],
                index: scan as u16,
            })
            .collect();
        let observation =
            Self::build_observation([-1.0, -1.0], rt.len(), &spectra, peak_mz, peak_intensity);
        match Ms1Data::new(observation, Array1::from_vec(rt.to_vec())) {
            Ok(ms1) => Some(ms1),
            Err(e) => {
                eprintln!("Warning: the MS1 scans are not used: {e}");
                None
            }
        }
    }

    /// One observation per MS2 slot of the DIA cycle (`spectrum_delta_scan_idx`) in parallel, with the slot of each.
    /// Slots of MS1 scans are left out; a slot without spectra gives an empty observation.
    fn build_ms2_observations(
        alpha_raw_view: &AlphaRawView,
    ) -> (Vec<QuadrupoleObservation>, Vec<usize>) {
        use rayon::prelude::*;

        // Find the maximum delta_scan_idx (around 300)
        let max_delta_scan_idx = alpha_raw_view
            .spectrum_delta_scan_idx
            .iter()
            .max()
            .copied()
            .unwrap_or(0);

        (0..=max_delta_scan_idx)
            .into_par_iter()
            .filter_map(|delta_scan_idx| {
                Self::build_single_observation_rayon(alpha_raw_view, delta_scan_idx)
                    .map(|observation| (observation, delta_scan_idx as usize))
            })
            .unzip()
    }

    /// The observation of the slot `target_delta_scan_idx`, or None if the slot holds MS1 scans.
    fn build_single_observation_rayon(
        alpha_raw_view: &AlphaRawView,
        target_delta_scan_idx: i64,
    ) -> Option<QuadrupoleObservation> {
        let mz_index = MZIndex::global();
        // 2.1: Get all spectra with this delta_scan_idx and build list with spectra_idx
        let matching_spectra: Vec<usize> = alpha_raw_view
            .spectrum_delta_scan_idx
            .iter()
            .enumerate()
            .filter_map(|(spectrum_idx, &delta_scan_idx)| {
                if delta_scan_idx == target_delta_scan_idx {
                    Some(spectrum_idx)
                } else {
                    None
                }
            })
            .collect();

        if matching_spectra.is_empty() {
            // Return empty observation for missing delta_scan_idx
            let mut empty_obs =
                QuadrupoleObservation::new_with_capacity([0.0, 0.0], 0, mz_index.len(), 0);
            // Finalize all slices to ensure slice_starts has correct length
            for _ in 0..mz_index.len() {
                empty_obs.finalize_slice();
            }
            return Some(empty_obs);
        }

        // Extract isolation window and count unique cycles
        let first_spectrum_idx = matching_spectra[0];
        let isolation_lower = alpha_raw_view.isolation_lower_mz[first_spectrum_idx];
        let isolation_upper = alpha_raw_view.isolation_upper_mz[first_spectrum_idx];
        if isolation_upper < 0.0 {
            // MS1 survey scans, see `from_alpha_raw`
            return None;
        }

        let unique_cycles: std::collections::HashSet<_> = matching_spectra
            .iter()
            .map(|&spectrum_idx| alpha_raw_view.spectrum_cycle_idx[spectrum_idx])
            .collect();

        let spectra: Vec<SpectrumPeaks> = matching_spectra
            .iter()
            .map(|&spectrum_idx| SpectrumPeaks {
                peak_start: alpha_raw_view.spectrum_peak_start_idx[spectrum_idx] as usize,
                peak_stop: alpha_raw_view.spectrum_peak_stop_idx[spectrum_idx] as usize,
                index: alpha_raw_view.spectrum_cycle_idx[spectrum_idx] as u16,
            })
            .collect();
        Some(Self::build_observation(
            [isolation_lower, isolation_upper],
            unique_cycles.len(),
            &spectra,
            alpha_raw_view.peak_mz,
            alpha_raw_view.peak_intensity,
        ))
    }

    /// The observation of `spectra`, their peaks sorted by m/z bin and then by index (cycle or scan).
    fn build_observation(
        isolation_window: [f32; 2],
        num_cycles: usize,
        spectra: &[SpectrumPeaks],
        peak_mz: ArrayView1<f32>,
        peak_intensity: ArrayView1<f32>,
    ) -> QuadrupoleObservation {
        let mz_index = MZIndex::global();
        // 2.2: Sort peaks and accumulate QuadrupoleObservationNextGen in parallel
        let mut all_peaks: Vec<(usize, u16, f32)> = Vec::new();

        // Collect all peaks from matching spectra
        for spectrum in spectra {
            for peak_idx in spectrum.peak_start..spectrum.peak_stop {
                let mz = peak_mz[peak_idx];
                let intensity = peak_intensity[peak_idx];
                let mz_idx = mz_index.find_closest_index(mz);

                all_peaks.push((mz_idx, spectrum.index, intensity));
            }
        }

        // Sort peaks by (mz_idx, cycle_idx) to preserve temporal order within each mz_idx
        // This is critical for binary search correctness in fill_xic_slice
        all_peaks.sort_by_key(|(mz_idx, cycle_idx, _)| (*mz_idx, *cycle_idx));

        // Build observation with sorted peaks
        let mut obs = QuadrupoleObservation::new_with_capacity(
            isolation_window,
            num_cycles,
            mz_index.len(),
            all_peaks.len(),
        );

        let mut current_mz_idx = 0;
        let mut peak_idx = 0;

        while current_mz_idx < mz_index.len() {
            // Add all peaks for current mz_idx
            while peak_idx < all_peaks.len() && all_peaks[peak_idx].0 == current_mz_idx {
                let (_, cycle_idx, intensity) = all_peaks[peak_idx];
                obs.add_peak_data(cycle_idx, intensity);
                peak_idx += 1;
            }

            obs.finalize_slice();
            current_mz_idx += 1;
        }

        obs
    }
}

#[cfg(test)]
mod tests;
