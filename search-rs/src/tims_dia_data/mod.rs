//! timsTOF diaPASEF data, read from a Bruker `.d` folder with timsrust.
//!
//! Same layout as `DIAData` (peaks bucketed on the global 1 ppm m/z index and sorted
//! by cycle) with one observation per diaPASEF window group and the scan of every
//! peak kept, so XICs stay 2D (fragments × cycles) while peaks outside the
//! precursor's ion mobility range are left out.

use numpy::ndarray::{Array1, Array2, Array3, Array4};
use numpy::{PyArray1, PyArray4};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use timsrust::tdf::TdfFrameReader;
use timsrust::TimsTofPath;

mod builder;
mod layout;
mod observation;

use crate::dia_data::Ms1Data;
use crate::mz_index::MZIndex;
use crate::rt_index::RTIndex;
use crate::traits::{DIADataTrait, MobilityBinnedXics, MobilityFilter, Mobilograms};
use layout::RunLayout;
pub use observation::TimsQuadrupoleObservation;

/// A timsTOF diaPASEF run (diaPASEF, synchro-/slicePASEF) indexed for peptide-centric search.
///
/// Peaks are raw (not centroided) and their intensities are not corrected for the
/// frame accumulation time. Every cycle starts with one MS1 frame.
#[pyclass]
pub struct TimsDIAData {
    pub(crate) rt_index: RTIndex,
    pub(crate) quadrupole_observations: Vec<TimsQuadrupoleObservation>,
    /// The MS1 frames, one per cycle, at the cycle RTs. None if the MS1 frames have no peaks.
    pub(crate) ms1: Option<Ms1Data<TimsQuadrupoleObservation>>,
    /// 1/K0 of every scan, decreasing with the scan index.
    pub(crate) scan_mobility: Vec<f32>,
    /// RT of every frame slot in cycle order (MS1, then one frame per window group).
    pub(crate) rt_values: Array1<f32>,
    pub(crate) cycle: Array4<f32>,
}

#[pymethods]
impl TimsDIAData {
    /// Reads a diaPASEF `.d` folder.
    ///
    /// Raises `ValueError` if the folder cannot be read or is not a diaPASEF run.
    #[staticmethod]
    pub fn from_bruker(path: &str, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| {
            // timsrust can panic on malformed metadata; report it like any read error
            std::panic::catch_unwind(|| Self::read(path)).unwrap_or_else(|payload| {
                Err(format!(
                    "timsrust failed to read {path}: {}",
                    panic_message(payload.as_ref())
                ))
            })
        })
        .map_err(PyValueError::new_err)
    }

    #[getter]
    pub fn has_mobility(&self) -> bool {
        true
    }

    #[getter]
    pub fn has_ms1(&self) -> bool {
        self.ms1.is_some()
    }

    #[getter]
    pub fn mobility_values(&self) -> Vec<f32> {
        self.scan_mobility.clone()
    }

    #[getter]
    pub fn rt_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        PyArray1::from_array(py, &self.rt_values)
    }

    /// Isolation windows as `[1, frames per cycle, scans, 2]`, -1 where nothing was isolated
    /// (the MS1 frame and unset scans), like alphaDIA's Bruker cycle.
    #[getter]
    pub fn cycle<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray4<f32>> {
        PyArray4::from_array(py, &self.cycle)
    }

    /// Number of frames per cycle.
    #[getter]
    pub fn cycle_len(&self) -> usize {
        self.cycle.shape()[1]
    }
}

/// The text of a caught panic, when it carries one.
fn panic_message(payload: &(dyn std::any::Any + Send)) -> &str {
    payload
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("no panic message")
}

impl TimsDIAData {
    pub fn read(path: &str) -> Result<Self, String> {
        let path = TimsTofPath::new(path).map_err(|e| e.to_string())?;
        let reader: TdfFrameReader = path.frame_reader().map_err(|e| e.to_string())?;
        let num_scans = builder::first_scan_count(&reader)?;
        if num_scans > usize::from(u16::MAX) + 1 {
            return Err(format!(
                "{num_scans} scans per frame; more than 65,536 are not supported"
            ));
        }

        let layout = RunLayout::read(&path, &reader, num_scans)?;
        let (quadrupole_observations, ms1) = builder::build_observations(&path, &reader, &layout)?;

        let mut cycle = Array4::from_elem((1, layout.cycle_len(), num_scans, 2), -1.0f32);
        for (group, windows) in layout.scan_windows.iter().enumerate() {
            for (scan, window) in windows.iter().enumerate() {
                if let Some([lo, hi]) = window {
                    cycle[[0, group + 1, scan, 0]] = *lo;
                    cycle[[0, group + 1, scan, 1]] = *hi;
                }
            }
        }

        let cycle_rt = Array1::from_vec(layout.cycle_rt_seconds());
        Ok(Self {
            rt_index: RTIndex::from_rt(cycle_rt.view(), 1),
            quadrupole_observations,
            ms1: (!ms1.intensities.is_empty()).then(|| Ms1Data {
                quadrupole_observation: ms1,
                rt_values: cycle_rt,
            }),
            scan_mobility: layout.scan_mobility,
            rt_values: Array1::from_vec(layout.frame_rt_seconds),
            cycle,
        })
    }

    /// The mean 1/K0 difference of neighbouring scans.
    fn mobility_step(&self) -> f32 {
        match (self.scan_mobility.first(), self.scan_mobility.last()) {
            (Some(first), Some(last)) if self.scan_mobility.len() > 1 => {
                (first - last).abs() / (self.scan_mobility.len() - 1) as f32
            }
            _ => 0.0,
        }
    }

    /// A scan filter that keeps exactly the scans within `filter`.
    fn mobility_scan_mask(&self, filter: MobilityFilter) -> Vec<bool> {
        let mut mask = vec![false; self.scan_mobility.len()];
        mask[self.scan_range(filter)].fill(true);
        mask
    }

    /// Scans `[start, stop)` within the mobility filter; all scans for `MobilityFilter::Any`.
    fn scan_range(&self, filter: MobilityFilter) -> std::ops::Range<usize> {
        let (mobility, tolerance) = match filter {
            MobilityFilter::Any => return 0..self.scan_mobility.len(),
            MobilityFilter::Window {
                mobility,
                tolerance,
            } => (mobility, tolerance),
        };
        let lower = mobility - tolerance;
        let upper = mobility + tolerance;
        let start = self.scan_mobility.partition_point(|m| *m > upper);
        let stop = self.scan_mobility.partition_point(|m| *m >= lower);
        start..stop.max(start)
    }

    /// Calls `add_peak(fragment, cycle, scan, intensity)` for every peak of `fragment_mz` within `mobility` in the
    /// cycles `cycle_start..cycle_stop`, from the observations that isolated the precursor.
    ///
    /// `fragment` is the index in `fragment_mz`, and `cycle` is relative to `cycle_start`.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn for_each_fragment_peak(
        &self,
        precursor_mz: f32,
        mobility: MobilityFilter,
        fragment_mz: &[f32],
        cycle_start: usize,
        cycle_stop: usize,
        mass_tolerance: f32,
        mut add_peak: impl FnMut(usize, usize, usize, f32),
    ) {
        for (obs_idx, scan_mask) in self.select_observations(precursor_mz, mobility) {
            for (fragment, &mz) in fragment_mz.iter().enumerate() {
                self.quadrupole_observations[obs_idx].for_each_peak_with_scan(
                    &scan_mask,
                    MZIndex::global().tolerance_range(mz, mass_tolerance),
                    cycle_start,
                    cycle_stop,
                    |cycle, intensity, _, scan| add_peak(fragment, cycle, scan, intensity),
                );
            }
        }
    }
}

impl DIADataTrait for TimsDIAData {
    type QuadrupoleObservation = TimsQuadrupoleObservation;

    fn select_observations(
        &self,
        precursor_mz: f32,
        mobility: MobilityFilter,
    ) -> Vec<(usize, Vec<bool>)> {
        let scans = self.scan_range(mobility);
        self.quadrupole_observations
            .iter()
            .enumerate()
            .filter_map(|(obs_idx, obs)| {
                obs.scan_mask(precursor_mz, scans.clone())
                    .map(|mask| (obs_idx, mask))
            })
            .collect()
    }

    fn mz_index(&self) -> &MZIndex {
        MZIndex::global()
    }

    fn rt_index(&self) -> &RTIndex {
        &self.rt_index
    }

    fn quadrupole_observations(&self) -> &[TimsQuadrupoleObservation] {
        &self.quadrupole_observations
    }

    /// The MS1 frames. Only the scans within `mobility` count.
    fn ms1(
        &self,
        mobility: MobilityFilter,
    ) -> Option<(&Ms1Data<TimsQuadrupoleObservation>, Vec<bool>)> {
        let ms1 = self.ms1.as_ref()?;
        Some((ms1, self.mobility_scan_mask(mobility)))
    }

    fn observed_mobility(
        &self,
        precursor_mz: f32,
        mobility: MobilityFilter,
        fragment_mz: &[f32],
        cycle_start: usize,
        cycle_stop: usize,
        mass_tolerance: f32,
    ) -> Option<f32> {
        let mut total_intensity = 0.0f64;
        let mut weighted_mobility = 0.0f64;
        self.for_each_fragment_peak(
            precursor_mz,
            mobility,
            fragment_mz,
            cycle_start,
            cycle_stop,
            mass_tolerance,
            |_, _, scan, intensity| {
                total_intensity += intensity as f64;
                weighted_mobility += intensity as f64 * self.scan_mobility[scan] as f64;
            },
        );
        if total_intensity > 0.0 {
            return Some((weighted_mobility / total_intensity) as f32);
        }
        match mobility {
            MobilityFilter::Window { mobility, .. } => Some(mobility),
            MobilityFilter::Any => None,
        }
    }

    fn mobilograms(
        &self,
        precursor_mz: f32,
        mobility: MobilityFilter,
        fragment_mz: &[f32],
        cycle_start: usize,
        cycle_stop: usize,
        mass_tolerance: f32,
        ms1_mass_tolerance: f32,
    ) -> Option<Mobilograms> {
        let scans = self.scan_range(mobility);
        let mut fragments = Array2::zeros((fragment_mz.len(), scans.len()));
        self.for_each_fragment_peak(
            precursor_mz,
            mobility,
            fragment_mz,
            cycle_start,
            cycle_stop,
            mass_tolerance,
            |fragment, _, scan, intensity| fragments[[fragment, scan - scans.start]] += intensity,
        );
        let mut ms1 = Vec::new();
        if let Some(ms1_data) = self.ms1.as_ref() {
            ms1 = vec![0.0; scans.len()];
            ms1_data.quadrupole_observation.for_each_peak_with_scan(
                &self.mobility_scan_mask(mobility),
                MZIndex::global().tolerance_range(precursor_mz, ms1_mass_tolerance),
                cycle_start,
                cycle_stop,
                |_, intensity, _, scan| ms1[scan - scans.start] += intensity,
            );
        }
        Some(Mobilograms {
            mobility: self.scan_mobility[scans].to_vec(),
            fragments,
            ms1,
        })
    }

    fn mobility_binned_xics(
        &self,
        precursor_mz: f32,
        mobility: MobilityFilter,
        bin_width: f32,
        fragment_mz: &[f32],
        cycle_start: usize,
        cycle_stop: usize,
        mass_tolerance: f32,
    ) -> Option<MobilityBinnedXics> {
        let scans = self.scan_range(mobility);
        let top = self.scan_mobility.get(scans.start).copied().unwrap_or(0.0);
        let bin_of_scan: Vec<usize> = scans
            .clone()
            .map(|scan| ((top - self.scan_mobility[scan]) / bin_width) as usize)
            .collect();
        let num_bins = bin_of_scan.last().map_or(0, |last| last + 1);
        // The bins of the scans rise with the scan, as the mobility falls with the scan.
        let bin_scans: Vec<std::ops::Range<usize>> = (0..num_bins)
            .map(|bin| {
                let start = bin_of_scan.partition_point(|&b| b < bin);
                let stop = bin_of_scan.partition_point(|&b| b <= bin);
                scans.start + start..scans.start + stop
            })
            .collect();
        let mut xics = Array3::zeros((num_bins, fragment_mz.len(), cycle_stop - cycle_start));
        self.for_each_fragment_peak(
            precursor_mz,
            mobility,
            fragment_mz,
            cycle_start,
            cycle_stop,
            mass_tolerance,
            |fragment, cycle, scan, intensity| {
                xics[[bin_of_scan[scan - scans.start], fragment, cycle]] += intensity
            },
        );
        Some(MobilityBinnedXics {
            xics,
            scans: bin_scans,
        })
    }

    fn scans_mobility_filter(&self, scans: std::ops::Range<usize>) -> Option<MobilityFilter> {
        if scans.is_empty() || scans.end > self.scan_mobility.len() {
            return None;
        }
        let first = self.scan_mobility[scans.start];
        let last = self.scan_mobility[scans.end - 1];
        // Half a scan of margin keeps the outer scans in the window despite rounding.
        let margin = self.mobility_step() / 2.0;
        Some(MobilityFilter::Window {
            mobility: (first + last) / 2.0,
            tolerance: (first - last).abs() / 2.0 + margin,
        })
    }
}

#[cfg(test)]
mod tests;
