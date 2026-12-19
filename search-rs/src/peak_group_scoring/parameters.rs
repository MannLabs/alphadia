use crate::traits::{check_mobility_tolerance, DEFAULT_MOBILITY_TOLERANCE};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::peak_group_scoring::feature_set::FeatureSet;

#[pyclass(from_py_object)]
#[derive(Clone)]
pub struct ScoringParameters {
    #[pyo3(get)]
    pub mass_tolerance: f32,
    #[pyo3(get)]
    pub mobility_tolerance: f32,
    /// Mobility window around the observed mobility of a candidate, see `mobility_refinement`. Infinite: the
    /// search window around the library mobility.
    #[pyo3(get)]
    pub mobility_refine_tolerance: f32,
    #[pyo3(get)]
    pub top_k_fragments: usize,
    #[pyo3(get)]
    pub feature_set: FeatureSet,
    #[pyo3(get)]
    pub ms1_mass_tolerance: f32,
    #[pyo3(get)]
    pub fwhm_rt: Option<f32>,
}

#[pymethods]
impl ScoringParameters {
    #[new]
    pub fn new() -> Self {
        Self {
            // maximum mass error expected for fragment matching in part per million (ppm). depends on mass detector will usually be between 3 and 20ppm.
            mass_tolerance: 7.0,
            // maximum ion mobility (1/K0) deviation from the precursor's library value, ignored for data without mobility.
            mobility_tolerance: DEFAULT_MOBILITY_TOLERANCE,
            mobility_refine_tolerance: f32::INFINITY,
            // maximum number of fragments to use for scoring per precursor. depends on the number of fragments in the precursor.
            top_k_fragments: 100,
            feature_set: FeatureSet::Full,
            // maximum mass error for matching precursor isotopes in the MS1 scans, in ppm (MS1 and MS1 apex block only)
            ms1_mass_tolerance: 10.0,
            // calibrated peak width in seconds for the apex-coincidence block; None: fixed widths
            fwhm_rt: None,
        }
    }

    pub fn update(&mut self, config: &Bound<'_, PyDict>) -> PyResult<()> {
        if let Some(value) = config.get_item("mass_tolerance")? {
            self.mass_tolerance = value.extract::<f32>()?;
        }
        if let Some(value) = config.get_item("mobility_tolerance")? {
            self.mobility_tolerance =
                check_mobility_tolerance(value.extract::<f32>()?).map_err(PyValueError::new_err)?;
        }
        if let Some(value) = config.get_item("mobility_refine_tolerance")? {
            self.mobility_refine_tolerance =
                check_mobility_tolerance(value.extract::<f32>()?).map_err(PyValueError::new_err)?;
        }
        if let Some(value) = config.get_item("top_k_fragments")? {
            self.top_k_fragments = value.extract::<usize>()?;
        }
        if let Some(value) = config.get_item("feature_set")? {
            self.feature_set = value.extract::<FeatureSet>()?;
        }
        if let Some(value) = config.get_item("ms1_mass_tolerance")? {
            self.ms1_mass_tolerance = value.extract::<f32>()?;
        }
        if let Some(value) = config.get_item("fwhm_rt")? {
            let fwhm_rt = value.extract::<Option<f32>>()?;
            if let Some(fwhm_rt) = fwhm_rt.filter(|fwhm_rt| !fwhm_rt.is_finite()) {
                return Err(PyValueError::new_err(format!(
                    "fwhm_rt must be finite, got {fwhm_rt}"
                )));
            }
            self.fwhm_rt = fwhm_rt;
        }
        Ok(())
    }
}

impl Default for ScoringParameters {
    fn default() -> Self {
        Self::new()
    }
}
