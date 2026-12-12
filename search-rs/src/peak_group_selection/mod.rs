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

    pub fn search(&self, dia_data: AnyDIAData<'_>, lib: &SpecLibFlat) -> CandidateCollection {
        with_dia_data!(dia_data, |data| algorithm::search_generic(
            &self.params,
            data,
            lib
        ))
    }
}

#[cfg(test)]
mod tests;
