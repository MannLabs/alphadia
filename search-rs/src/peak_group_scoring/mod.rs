use pyo3::prelude::*;

use crate::any_dia_data::AnyDIAData;
use crate::candidate::CandidateCollection;
use crate::peak_group_scoring::features::CandidateFeatureCollection;
use crate::SpecLibFlat;

mod algorithm;
pub mod apex_coincidence;
pub mod core;
pub mod cross_candidate;
pub mod detection;
pub mod feature_block;
pub mod feature_set;
pub mod features;
pub mod fragment_isotope;
pub mod ion_coverage;
pub mod library_agreement;
pub mod ms1;
pub mod observation;
pub mod parameters;
pub mod scan_context;
#[cfg(test)]
pub(crate) mod tests;
pub mod utils;
pub mod window_share;
pub use feature_set::FeatureSet;
pub use parameters::ScoringParameters;

#[pyclass]
pub struct PeakGroupScoring {
    params: ScoringParameters,
}

#[pymethods]
impl PeakGroupScoring {
    #[new]
    pub fn new(params: ScoringParameters) -> Self {
        Self { params }
    }

    pub fn score(
        &self,
        dia_data: AnyDIAData<'_>,
        lib: &SpecLibFlat,
        candidates: &CandidateCollection,
    ) -> CandidateFeatureCollection {
        match dia_data {
            AnyDIAData::Dia(ref data) => algorithm::score(&self.params, data, lib, candidates),
            // timsTOF data has none of the whole-run inputs (MS1, window share, scan context), so those blocks
            // are scored without them.
            #[cfg(feature = "tims")]
            AnyDIAData::Tims(ref data) => algorithm::score_generic(
                &self.params,
                &**data,
                lib,
                candidates,
                &algorithm::RunInputs::default(),
            ),
        }
    }
}
