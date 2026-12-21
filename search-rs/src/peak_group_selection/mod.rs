use pyo3::prelude::*;

use crate::any_dia_data::{with_dia_data, AnyDIAData};
use crate::candidate::CandidateCollection;
use crate::SpecLibFlat;

mod algorithm;
pub mod parameters;
mod score_model;
pub use parameters::SelectionParameters;

#[pyclass]
pub struct PeakGroupSelection {
    params: SelectionParameters,
}

#[pymethods]
impl PeakGroupSelection {
    #[new]
    pub fn new(params: SelectionParameters) -> Self {
        Self { params }
    }

    /// Selects the candidates of the precursors of `lib`.
    ///
    /// With a score cutoff in the parameters, only the candidates with a score above it are kept.
    ///
    /// `high_confidence_precursor_idx` are precursors that an earlier search identified with high confidence, such
    /// as those of the calibration. They are a heuristic: their best peaks are the examples of identifiable peaks
    /// from which, together with a score cutoff, selection fits the score of this run, see `score_model`. The cutoff
    /// then applies to that score and keeps about as many candidates as on the dot-product score. Precursors that
    /// are not in `lib` are ignored.
    #[pyo3(signature = (dia_data, lib, high_confidence_precursor_idx=None))]
    pub fn search(
        &self,
        dia_data: AnyDIAData<'_>,
        lib: &SpecLibFlat,
        high_confidence_precursor_idx: Option<Vec<usize>>,
    ) -> CandidateCollection {
        with_dia_data!(dia_data, |data| algorithm::search_generic(
            &self.params,
            data,
            lib,
            high_confidence_precursor_idx.as_deref()
        ))
    }
}

#[cfg(test)]
mod tests;
