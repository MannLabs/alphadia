//! timsTOF diaPASEF data, read from a Bruker `.d` folder with timsrust.
//!
//! Same layout as `DIAData` (peaks bucketed on the global 1 ppm m/z index and sorted
//! by cycle) with one observation per diaPASEF window group and the scan of every
//! peak kept, so XICs stay 2D (fragments × cycles) while peaks outside the
//! precursor's ion mobility range are left out.

use numpy::ndarray::{Array1, Array4};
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
use crate::traits::{DIADataTrait, MobilityFilter};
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
    pub fn num_observations(&self) -> usize {
        self.quadrupole_observations.len()
    }

    #[getter]
    pub fn num_peaks(&self) -> usize {
        self.quadrupole_observations
            .iter()
            .map(TimsQuadrupoleObservation::num_peaks)
            .sum()
    }

    #[getter]
    pub fn num_ms1_peaks(&self) -> usize {
        self.ms1
            .as_ref()
            .map_or(0, |ms1| ms1.quadrupole_observation.num_peaks())
    }

    pub fn memory_footprint_bytes(&self) -> usize {
        (self.rt_index.len() + self.scan_mobility.len() + self.rt_values.len() + self.cycle.len())
            * std::mem::size_of::<f32>()
            + self
                .quadrupole_observations
                .iter()
                .map(TimsQuadrupoleObservation::memory_footprint_bytes)
                .sum::<usize>()
            + self.ms1.as_ref().map_or(0, |ms1| {
                ms1.quadrupole_observation.memory_footprint_bytes()
                    + ms1.rt_values.len() * std::mem::size_of::<f32>()
            })
    }

    pub fn memory_footprint_mb(&self) -> f64 {
        self.memory_footprint_bytes() as f64 / (1024.0 * 1024.0)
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

    /// First and last RT of the run in seconds, (0, 0) without frames.
    #[getter]
    pub fn rt_range(&self) -> (f32, f32) {
        match (self.rt_values.first(), self.rt_values.last()) {
            (Some(&first), Some(&last)) => (first, last),
            _ => (0.0, 0.0),
        }
    }

    /// Smallest and largest m/z isolated by any scan of the window groups, (0, 0) without isolation windows.
    #[getter]
    pub fn mz_range(&self) -> (f32, f32) {
        self.quadrupole_observations
            .iter()
            .flat_map(|observation| observation.scan_windows.iter().flatten())
            .fold(None, |range: Option<(f32, f32)>, &[lower, upper]| {
                Some(range.map_or((lower, upper), |(lo, hi)| (lo.min(lower), hi.max(upper))))
            })
            .unwrap_or_default()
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
            ms1: (ms1.num_peaks() > 0).then(|| Ms1Data {
                quadrupole_observation: ms1,
                rt_values: cycle_rt,
            }),
            scan_mobility: layout.scan_mobility,
            rt_values: Array1::from_vec(layout.frame_rt_seconds),
            cycle,
        })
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

    fn memory_footprint_bytes(&self) -> usize {
        self.memory_footprint_bytes()
    }

    /// The MS1 frames. Only the scans within `mobility` count.
    fn ms1(
        &self,
        mobility: MobilityFilter,
    ) -> Option<(&Ms1Data<TimsQuadrupoleObservation>, Vec<bool>)> {
        let ms1 = self.ms1.as_ref()?;
        let mut mask = vec![false; self.scan_mobility.len()];
        mask[self.scan_range(mobility)].fill(true);
        Some((ms1, mask))
    }
}

#[cfg(test)]
mod tests;
