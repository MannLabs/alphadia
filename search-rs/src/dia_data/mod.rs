use numpy::ndarray::{Array1, Array4};
use numpy::{PyArray1, PyArray4, PyReadonlyArray1, PyReadonlyArray4};
use pyo3::exceptions::PyValueError;
use pyo3::{prelude::*, Bound};
mod alpha_raw_view;
use crate::dia_data_builder::DIADataBuilder;
use crate::mz_index::MZIndex;
use crate::quadrupole_observation::QuadrupoleObservation;
use crate::rt_index::RTIndex;
pub use alpha_raw_view::AlphaRawView;

/// DIAData structure using optimized memory layout for peptide-centric querying.
///
/// The walkthrough below — terminology, the spectrum-centric to m/z-centric transformation and a
/// traced example — is maintained in `src/dia_data/DOCS.md` and included from there.
#[doc = include_str!("DOCS.md")]
#[pyclass]
pub struct DIAData {
    pub rt_index: RTIndex,
    pub quadrupole_observations: Vec<QuadrupoleObservation>,
    pub rt_values: Array1<f32>,
    pub cycle: Array4<f32>,
    /// Number of spectra per cycle (`cycle.shape[1]`).
    pub cycle_len: usize,
    /// First and last RT of the run, in seconds.
    pub rt_range: (f32, f32),
    /// Smallest and largest non-zero m/z of the cycle's isolation windows.
    pub mz_range: (f32, f32),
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
            rt_values: Array1::zeros((0,)),
            cycle: Array4::zeros((0, 0, 0, 0)),
            cycle_len: 0,
            rt_range: (0.0, 0.0),
            mz_range: (0.0, 0.0),
        }
    }

    /// Builds the DIA data from the alpharaw spectrum and peak arrays.
    ///
    /// Each spectrum's position within its cycle (`delta_scan_idx`) and the cycle it belongs to
    /// (`cycle_idx`) are derived from `cycle.shape[1]` and the number of spectra, so the caller
    /// does not pass them. Raises `ValueError` if `cycle` has no spectra per cycle.
    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    pub fn from_arrays<'py>(
        isolation_lower_mz: PyReadonlyArray1<'py, f32>,
        isolation_upper_mz: PyReadonlyArray1<'py, f32>,
        spectrum_peak_start_idx: PyReadonlyArray1<'py, i64>,
        spectrum_peak_stop_idx: PyReadonlyArray1<'py, i64>,
        spectrum_rt: PyReadonlyArray1<'py, f32>,
        peak_mz: PyReadonlyArray1<'py, f32>,
        peak_intensity: PyReadonlyArray1<'py, f32>,
        cycle: PyReadonlyArray4<'py, f32>,
        _py: Python<'py>,
    ) -> PyResult<Self> {
        let cycle_view = cycle.as_array();
        let cycle_len = cycle_view.shape()[1];
        if cycle_len == 0 {
            return Err(PyValueError::new_err(
                "cycle must have at least one spectrum per cycle (axis 1)",
            ));
        }
        let num_spectra = spectrum_rt.as_array().len();
        // Match the Python layout: spectra are grouped by cycle, each cycle visits the scans in
        // order. `cycle_idx = i / cycle_len`, `delta_scan_idx = i % cycle_len`.
        let spectrum_cycle_idx: Vec<i64> =
            (0..num_spectra).map(|i| (i / cycle_len) as i64).collect();
        let spectrum_delta_scan_idx: Vec<i64> =
            (0..num_spectra).map(|i| (i % cycle_len) as i64).collect();

        let alpha_raw_view = AlphaRawView::new(
            numpy::ndarray::ArrayView1::from(spectrum_delta_scan_idx.as_slice()),
            isolation_lower_mz.as_array(),
            isolation_upper_mz.as_array(),
            spectrum_peak_start_idx.as_array(),
            spectrum_peak_stop_idx.as_array(),
            numpy::ndarray::ArrayView1::from(spectrum_cycle_idx.as_slice()),
            spectrum_rt.as_array(),
            peak_mz.as_array(),
            peak_intensity.as_array(),
            cycle_view,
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

    #[getter]
    pub fn has_ms1(&self) -> bool {
        false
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

    /// Number of spectra per cycle (`cycle.shape[1]`).
    #[getter]
    pub fn cycle_len(&self) -> usize {
        self.cycle_len
    }

    /// First and last RT of the run, in seconds.
    #[getter]
    pub fn rt_range(&self) -> (f32, f32) {
        self.rt_range
    }

    /// Smallest and largest non-zero m/z of the cycle's isolation windows.
    #[getter]
    pub fn mz_range(&self) -> (f32, f32) {
        self.mz_range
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
