//! Peak group quantification operates only on candidates scored at 1% FDR.
//!
//! Avoids storing memory-intensive fragment-level properties for all possible candidates
//! (e.g., 3M precursors × 3 candidates × target+decoy = 18M candidates) by quantifying
//! only the pre-filtered high-confidence subset.

use pyo3::prelude::*;

use crate::any_dia_data::{with_dia_data, AnyDIAData};
use crate::candidate::CandidateCollection;
use crate::{SpecLibFlat, SpecLibFlatQuantified};

mod algorithm;
pub(crate) mod isotope_windows;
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

    pub fn quantify(
        &self,
        dia_data: AnyDIAData<'_>,
        lib: &SpecLibFlat,
        candidates: &CandidateCollection,
    ) -> SpecLibFlatQuantified {
        with_dia_data!(dia_data, |data| algorithm::quantify_generic(
            &self.params,
            data,
            lib,
            candidates
        ))
    }
}
