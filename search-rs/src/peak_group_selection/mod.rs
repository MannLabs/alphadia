use pyo3::prelude::*;

use crate::any_dia_data::{with_dia_data, AnyDIAData};
use crate::candidate::CandidateCollection;
use crate::SpecLibFlat;

mod algorithm;
pub mod parameters;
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
    /// With a score cutoff in the parameters, only the candidates with a score above it are kept. If
    /// `identified_precursor_idx` is given too, about as many candidates are kept, chosen by their evidence
    /// weight instead of by their score, see `candidate_admission`: the precursors in `identified_precursor_idx`
    /// are the examples of precursors that can be identified. Those that are not in `lib` are ignored.
    #[pyo3(signature = (dia_data, lib, identified_precursor_idx=None))]
    pub fn search(
        &self,
        dia_data: AnyDIAData<'_>,
        lib: &SpecLibFlat,
        identified_precursor_idx: Option<Vec<usize>>,
    ) -> CandidateCollection {
        with_dia_data!(
            dia_data,
            |data| match (self.params.score_cutoff, &identified_precursor_idx) {
                (Some(score_cutoff), Some(identified_precursor_idx)) => {
                    algorithm::search_with_admission_generic(
                        &self.params,
                        data,
                        lib,
                        score_cutoff,
                        identified_precursor_idx,
                    )
                }
                _ => algorithm::search_generic(&self.params, data, lib),
            }
        )
    }
}

#[cfg(test)]
mod tests;
