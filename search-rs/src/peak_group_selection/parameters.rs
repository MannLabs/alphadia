use crate::traits::{check_mobility_tolerance, DEFAULT_MOBILITY_TOLERANCE};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

#[pyclass(from_py_object)]
#[derive(Clone)]
pub struct SelectionParameters {
    #[pyo3(get)]
    pub fwhm_rt: f32,
    /// FWHM of the ion mobility peak in 1/K0, as `fwhm_rt`. On data with ion mobility, selection scores mobility
    /// windows of this width.
    #[pyo3(get)]
    pub fwhm_mobility: f32,
    #[pyo3(get)]
    pub kernel_size: usize,
    #[pyo3(get)]
    pub peak_length: usize,
    #[pyo3(get)]
    pub mass_tolerance: f32,
    #[pyo3(get)]
    pub rt_tolerance: f32,
    #[pyo3(get)]
    pub mobility_tolerance: f32,
    #[pyo3(get)]
    pub candidate_count: usize,
    #[pyo3(get)]
    pub top_k_fragments: usize,
    #[pyo3(get)]
    pub rt_prior: Option<(f32, f32)>,
    /// Student-t prior (scale, df) on the deviation of a peak from the library mobility, as `rt_prior`.
    #[pyo3(get)]
    pub mobility_prior: Option<(f32, f32)>,
    #[pyo3(get)]
    pub score_cutoff: Option<f32>,
    #[pyo3(get)]
    pub min_prominence: f32,
}

#[pymethods]
impl SelectionParameters {
    #[new]
    pub fn new() -> Self {
        Self {
            // FWHM of the RT gaussian kernel in seconds.
            fwhm_rt: 3.0,
            // FWHM of the ion mobility peak in 1/K0, which the calibration fits.
            fwhm_mobility: 0.015,
            // dimensionality of the dense gaussian kernel in number of cycles. Does not need to be changed.
            kernel_size: 20,
            // Length of the peak in number of dia_cycles from the apex. similar to window parameter in DIA-NN. A peak length of 5 means center plus/minus 5 cycles.
            peak_length: 5,
            // maximum mass error expected for fragment matching in part per million (ppm). depends on mass detector will usually be between 3 and 20ppm.
            mass_tolerance: 7.0,
            // maximum retention time error expected for fragment matching in seconds.
            rt_tolerance: 200.0,
            // maximum ion mobility (1/K0) deviation from the precursor's library value, ignored for data without mobility.
            mobility_tolerance: DEFAULT_MOBILITY_TOLERANCE,
            // maximum number of peak group candidates to select per precursor.
            candidate_count: 3,
            // maximum number of fragments to use for selecting precursors from a DIAData object.
            top_k_fragments: 12,
            // Student-t prior on the deviation of a peak from the predicted retention time, as (scale, df): scale is the
            // width in seconds, df the degrees of freedom. Its log density, zero at the predicted RT, is added to the
            // selection score.
            rt_prior: None,
            mobility_prior: None,
            // If set, selection keeps only the peak groups with a score above this value. With high-confidence
            // precursors, the score and the cutoff come from a score model, see `PeakGroupSelection::search`.
            score_cutoff: None,
            // The score must fall by this value between a candidate and each better candidate. 0 keeps all local maxima.
            // With 2, the main search chose the tail of an abundant precursor less often, and the identifications
            // stayed the same.
            min_prominence: 2.0,
        }
    }

    pub fn update(&mut self, config: &Bound<'_, PyDict>) -> PyResult<()> {
        if let Some(value) = config.get_item("fwhm_rt")? {
            self.fwhm_rt = value.extract::<f32>()?;
        }
        if let Some(value) = config.get_item("fwhm_mobility")? {
            let fwhm_mobility = value.extract::<f32>()?;
            if !(fwhm_mobility.is_finite() && fwhm_mobility > 0.0) {
                return Err(PyValueError::new_err(format!(
                    "fwhm_mobility must be a positive number, got {fwhm_mobility}"
                )));
            }
            self.fwhm_mobility = fwhm_mobility;
        }
        if let Some(value) = config.get_item("kernel_size")? {
            self.kernel_size = value.extract::<usize>()?;
        }
        if let Some(value) = config.get_item("peak_length")? {
            self.peak_length = value.extract::<usize>()?;
        }
        if let Some(value) = config.get_item("mass_tolerance")? {
            self.mass_tolerance = value.extract::<f32>()?;
        }
        if let Some(value) = config.get_item("rt_tolerance")? {
            self.rt_tolerance = value.extract::<f32>()?;
        }
        if let Some(value) = config.get_item("mobility_tolerance")? {
            self.mobility_tolerance =
                check_mobility_tolerance(value.extract::<f32>()?).map_err(PyValueError::new_err)?;
        }
        if let Some(value) = config.get_item("mobility_prior")? {
            self.mobility_prior = value.extract::<Option<(f32, f32)>>()?;
        }
        if let Some(value) = config.get_item("candidate_count")? {
            self.candidate_count = value.extract::<usize>()?;
        }
        if let Some(value) = config.get_item("top_k_fragments")? {
            self.top_k_fragments = value.extract::<usize>()?;
        }
        if let Some(value) = config.get_item("rt_prior")? {
            self.rt_prior = value.extract::<Option<(f32, f32)>>()?;
        }
        if let Some(value) = config.get_item("score_cutoff")? {
            self.score_cutoff = value.extract::<Option<f32>>()?;
        }
        if let Some(value) = config.get_item("min_prominence")? {
            self.min_prominence = value.extract::<f32>()?;
        }
        Ok(())
    }
}

impl Default for SelectionParameters {
    fn default() -> Self {
        Self::new()
    }
}
