use numpy::ndarray::{Array1, Array4};
use numpy::{PyArray1, PyArray4, PyReadonlyArray1, PyReadonlyArray4};
use pyo3::{prelude::*, Bound};
mod alpha_raw_view;
mod ms1_data;
use crate::dia_data_builder::DIADataBuilder;
use crate::mz_index::MZIndex;
use crate::quadrupole_observation::QuadrupoleObservation;
use crate::rt_index::RTIndex;
pub use alpha_raw_view::AlphaRawView;
pub use ms1_data::Ms1Data;

/// DIAData structure using optimized memory layout for peptide-centric querying.
///
/// The walkthrough below — terminology, the spectrum-centric to m/z-centric transformation and a
/// traced example — is maintained in `src/dia_data/DOCS.md` and included from there.
#[doc = include_str!("DOCS.md")]
#[pyclass]
pub struct DIAData {
    /// retention time of each DIA cycle (of its first spectrum) and the mean cycle time
    pub rt_index: RTIndex,
    /// one observation per MS2 isolation window (slot of the DIA cycle); peaks indexed by cycle
    pub quadrupole_observations: Vec<QuadrupoleObservation>,
    /// slot of each quadrupole observation within the DIA cycle (its `spectrum_delta_scan_idx`)
    pub observation_slots: Vec<usize>,
    /// retention time of each spectrum in seconds, [n_spectra]
    pub rt_values: Array1<f32>,
    /// isolation windows of the slots of the DIA cycle, (1, n_slots, n_scans, 2), as alphaDIA passes it
    pub cycle: Array4<f32>,
    /// MS1 survey scans on their own time axis; None if the run has none
    pub ms1: Option<Ms1Data>,
}

impl Default for DIAData {
    fn default() -> Self {
        Self::new()
    }
}

#[pymethods]
impl DIAData {
    #[new]
    pub fn new() -> Self {
        Self {
            rt_index: RTIndex::new(),
            quadrupole_observations: Vec::new(),
            observation_slots: Vec::new(),
            rt_values: Array1::zeros((0,)),
            cycle: Array4::zeros((0, 0, 0, 0)),
            ms1: None,
        }
    }

    /// Replace the MS1 scans by MS1 scans acquired outside the DIA cycle, e.g. at a time-based interval that the
    /// MS2 cycle does not follow. `spectrum_rt` (ascending) and the peak ranges `spectrum_peak_start_idx` ..
    /// `spectrum_peak_stop_idx` into `peak_mz` / `peak_intensity` have one entry per MS1 scan.
    pub fn set_ms1_scans<'py>(
        &mut self,
        spectrum_rt: PyReadonlyArray1<'py, f32>,
        spectrum_peak_start_idx: PyReadonlyArray1<'py, i64>,
        spectrum_peak_stop_idx: PyReadonlyArray1<'py, i64>,
        peak_mz: PyReadonlyArray1<'py, f32>,
        peak_intensity: PyReadonlyArray1<'py, f32>,
    ) -> PyResult<()> {
        let rt = spectrum_rt.as_array().to_vec();
        let start: Vec<usize> = spectrum_peak_start_idx
            .as_array()
            .iter()
            .map(|&i| i as usize)
            .collect();
        let stop: Vec<usize> = spectrum_peak_stop_idx
            .as_array()
            .iter()
            .map(|&i| i as usize)
            .collect();
        let num_peaks = peak_mz.as_array().len();
        if start.len() != rt.len()
            || stop.len() != rt.len()
            || peak_intensity.as_array().len() != num_peaks
            || start
                .iter()
                .zip(&stop)
                .any(|(&a, &b)| a > b || b > num_peaks)
        {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "expected one retention time and one peak range within the peaks per MS1 scan, and one intensity per peak",
            ));
        }
        if rt.windows(2).any(|w| w[1] < w[0]) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "MS1 retention times must be ascending",
            ));
        }
        self.ms1 = DIADataBuilder::build_ms1(
            &rt,
            &start,
            &stop,
            peak_mz.as_array(),
            peak_intensity.as_array(),
        );
        Ok(())
    }

    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    pub fn from_arrays<'py>(
        spectrum_delta_scan_idx: PyReadonlyArray1<'py, i64>,
        isolation_lower_mz: PyReadonlyArray1<'py, f32>,
        isolation_upper_mz: PyReadonlyArray1<'py, f32>,
        spectrum_peak_start_idx: PyReadonlyArray1<'py, i64>,
        spectrum_peak_stop_idx: PyReadonlyArray1<'py, i64>,
        spectrum_cycle_idx: PyReadonlyArray1<'py, i64>,
        spectrum_rt: PyReadonlyArray1<'py, f32>,
        peak_mz: PyReadonlyArray1<'py, f32>,
        peak_intensity: PyReadonlyArray1<'py, f32>,
        cycle: PyReadonlyArray4<'py, f32>,
        _py: Python<'py>,
    ) -> PyResult<Self> {
        let alpha_raw_view = AlphaRawView::new(
            spectrum_delta_scan_idx.as_array(),
            isolation_lower_mz.as_array(),
            isolation_upper_mz.as_array(),
            spectrum_peak_start_idx.as_array(),
            spectrum_peak_stop_idx.as_array(),
            spectrum_cycle_idx.as_array(),
            spectrum_rt.as_array(),
            peak_mz.as_array(),
            peak_intensity.as_array(),
            cycle.as_array(),
        );

        // Use optimized builder
        let dia_data = DIADataBuilder::from_alpha_raw(&alpha_raw_view);
        Ok(dia_data)
    }

    #[getter]
    pub fn num_observations(&self) -> usize {
        self.quadrupole_observations.len()
    }

    pub fn get_valid_observations(&self, precursor_mz: f32) -> Vec<usize> {
        let mut valid_observations = Vec::new();
        for (i, obs) in self.quadrupole_observations.iter().enumerate() {
            if obs.isolation_window[0] <= precursor_mz && obs.isolation_window[1] > precursor_mz {
                valid_observations.push(i);
            }
        }
        valid_observations
    }

    /// Returns the memory footprint of the optimized DIAData structure in bytes.
    pub fn memory_footprint_bytes(&self) -> usize {
        let mut total_size = 0;

        // Size of RTIndex (MZIndex is global and not owned by this struct)
        total_size += self.rt_index.rt.len() * std::mem::size_of::<f32>();

        // Size of quadrupole_observations Vec overhead
        total_size += std::mem::size_of::<Vec<QuadrupoleObservation>>();

        // Size of each optimized QuadrupoleObservation
        for obs in &self.quadrupole_observations {
            total_size += obs.memory_footprint_bytes();
        }

        total_size += self
            .ms1
            .as_ref()
            .map_or(0, |ms1| ms1.memory_footprint_bytes());

        total_size
    }

    /// Returns the memory footprint in megabytes for easier reading.
    pub fn memory_footprint_mb(&self) -> f64 {
        self.memory_footprint_bytes() as f64 / (1024.0 * 1024.0)
    }

    #[getter]
    pub fn has_mobility(&self) -> bool {
        false
    }

    /// Always false: alphaDIA turns on its MS1 calibration and MS1 tolerance optimization when the DIA data reports
    /// MS1, and neither runs on this backend. Whether the MS1 features have MS1 scans is `num_ms1_scans`.
    #[getter]
    pub fn has_ms1(&self) -> bool {
        false
    }

    /// Number of MS1 scans that the MS1 features read, 0 without MS1 data.
    #[getter]
    pub fn num_ms1_scans(&self) -> usize {
        self.ms1.as_ref().map_or(0, |ms1| ms1.rt_values.len())
    }

    #[getter]
    pub fn mobility_values(&self) -> Vec<f32> {
        vec![1e-6, 0.0]
    }

    #[getter]
    pub fn rt_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        PyArray1::from_array(py, &self.rt_values)
    }

    #[getter]
    pub fn cycle<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray4<f32>> {
        PyArray4::from_array(py, &self.cycle)
    }
}

// Implement the DIADataTrait for DIAData
impl crate::traits::DIADataTrait for DIAData {
    type QuadrupoleObservation = crate::quadrupole_observation::QuadrupoleObservation;

    fn get_valid_observations(&self, precursor_mz: f32) -> Vec<usize> {
        self.get_valid_observations(precursor_mz)
    }

    fn mz_index(&self) -> &crate::mz_index::MZIndex {
        MZIndex::global()
    }

    fn rt_index(&self) -> &crate::rt_index::RTIndex {
        &self.rt_index
    }

    fn quadrupole_observations(&self) -> &[Self::QuadrupoleObservation] {
        &self.quadrupole_observations
    }

    fn memory_footprint_bytes(&self) -> usize {
        self.memory_footprint_bytes()
    }
}

#[cfg(test)]
mod tests;
