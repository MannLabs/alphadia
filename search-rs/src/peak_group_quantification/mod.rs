//! Peak group quantification operates only on candidates scored at 1% FDR.
//!
//! Avoids storing memory-intensive fragment-level properties for all possible candidates
//! (e.g., 3M precursors × 3 candidates × target+decoy = 18M candidates) by quantifying
//! only the pre-filtered high-confidence subset.

use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::any_dia_data::{with_dia_data, AnyDIAData};
use crate::candidate::CandidateCollection;
use crate::{SpecLibFlat, SpecLibFlatQuantified};

mod algorithm;
pub mod parameters;
#[cfg(test)]
mod tests;
pub use parameters::QuantificationParameters;

#[pyclass]
pub struct PeakGroupQuantification {
    params: QuantificationParameters,
}

#[pymethods]
impl PeakGroupQuantification {
    #[new]
    pub fn new(params: QuantificationParameters) -> Self {
        Self { params }
    }

    /// Quantifies `candidates`.
    ///
    /// Raises `ValueError` if `lib` does not have the precursor of a candidate.
    pub fn quantify(
        &self,
        dia_data: AnyDIAData<'_>,
        lib: &SpecLibFlat,
        candidates: &CandidateCollection,
    ) -> PyResult<SpecLibFlatQuantified> {
        candidates
            .check_precursors_in(lib)
            .map_err(PyValueError::new_err)?;
        Ok(with_dia_data!(
            dia_data,
            |data| algorithm::quantify_generic(&self.params, data, lib, candidates)
        ))
    }

    /// The library m/z and the observed m/z of each fragment in each cycle of the candidates, without the cycles that
    /// have no peak in the tolerance and the fragments with a profile correlation of at most `min_correlation`.
    ///
    /// Raises `ValueError` if `lib` does not have the precursor of a candidate.
    pub fn fragment_centroids<'py>(
        &self,
        py: Python<'py>,
        dia_data: AnyDIAData<'_>,
        lib: &SpecLibFlat,
        candidates: &CandidateCollection,
        min_correlation: f32,
    ) -> PyResult<(Bound<'py, PyArray1<f32>>, Bound<'py, PyArray1<f32>>)> {
        candidates
            .check_precursors_in(lib)
            .map_err(PyValueError::new_err)?;
        let (mz_library, mz_observed): (Vec<f32>, Vec<f32>) =
            with_dia_data!(dia_data, |data| algorithm::fragment_centroids(
                &self.params,
                data,
                lib,
                candidates,
                min_correlation
            ))
            .into_iter()
            .unzip();
        Ok((mz_library.into_pyarray(py), mz_observed.into_pyarray(py)))
    }
}
