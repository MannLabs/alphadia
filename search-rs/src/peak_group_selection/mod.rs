use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::any_dia_data::{with_dia_data, AnyDIAData};
use crate::candidate::CandidateCollection;
use crate::SpecLibFlat;

mod algorithm;
mod apex_features;
mod mobility_features;
pub mod parameters;
mod q_value_cutoff;
mod ranker;
pub use parameters::SelectionParameters;

use algorithm::Selection;
use q_value_cutoff::CutoffLimits;

/// Keep the candidates down to a q-value of the selection score, see `PeakGroupSelection::search`.
#[pyclass(frozen, from_py_object)]
#[derive(Clone, Debug)]
pub struct QValueSelection {
    /// precursors that an earlier search identified with high confidence
    #[pyo3(get)]
    pub high_confidence_precursor_idx: Vec<usize>,
    /// the candidates are kept down to the selection score at which the q-value of the precursors reaches this value
    #[pyo3(get)]
    pub max_q_value: f64,
    /// at most this share of the candidates is kept, or None for no limit
    #[pyo3(get)]
    pub max_share_of_candidates: Option<f64>,
}

#[pymethods]
impl QValueSelection {
    #[new]
    #[pyo3(signature = (high_confidence_precursor_idx, max_q_value, max_share_of_candidates=None))]
    pub fn new(
        high_confidence_precursor_idx: Vec<usize>,
        max_q_value: f64,
        max_share_of_candidates: Option<f64>,
    ) -> PyResult<Self> {
        if !(max_q_value > 0.0 && max_q_value <= 1.0) {
            return Err(PyValueError::new_err(format!(
                "max_q_value must be in (0, 1], got {max_q_value}"
            )));
        }
        if let Some(share) = max_share_of_candidates {
            if !(share > 0.0 && share <= 1.0) {
                return Err(PyValueError::new_err(format!(
                    "max_share_of_candidates must be in (0, 1], got {share}"
                )));
            }
        }
        Ok(Self {
            high_confidence_precursor_idx,
            max_q_value,
            max_share_of_candidates,
        })
    }
}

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
    /// Without `q_value_selection`, every candidate is kept and ranked by its dot-product score.
    ///
    /// With `q_value_selection`, selection fits the selection score of this run on a sample of the library, see
    /// `ranker`. Its high-confidence precursors, such as those of the calibration, are a heuristic: they are the
    /// examples of identifiable precursors, the decoys those of precursors that are not. Selection then
    /// keeps the candidates down to the score at which the q-value of the precursors reaches `max_q_value`, at most
    /// `max_share_of_candidates` of them, see `q_value_cutoff`. With too few examples for a model, the score is the
    /// dot-product score with the same cutoff. High-confidence precursors that are not in `lib` are ignored.
    #[pyo3(signature = (dia_data, lib, q_value_selection=None))]
    pub fn search(
        &self,
        dia_data: AnyDIAData<'_>,
        lib: &SpecLibFlat,
        q_value_selection: Option<QValueSelection>,
    ) -> CandidateCollection {
        let selection = match &q_value_selection {
            None => Selection::All,
            Some(q_value_selection) => Selection::ByQValue {
                high_confidence_precursor_idx: &q_value_selection.high_confidence_precursor_idx,
                limits: CutoffLimits {
                    max_q_value: q_value_selection.max_q_value,
                    max_share_of_peaks: q_value_selection.max_share_of_candidates,
                },
            },
        };
        with_dia_data!(dia_data, |data| algorithm::search_generic(
            &self.params,
            data,
            lib,
            selection
        ))
    }
}

#[cfg(test)]
mod tests;
