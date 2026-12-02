use pyo3::prelude::*;

use crate::candidate::CandidateCollection;
use crate::dia_data::DIAData;
use crate::peak_group_scoring::features::CandidateFeatureCollection;
use crate::SpecLibFlat;

mod algorithm;
pub mod core;
pub mod cross_candidate;
pub mod detection;
pub mod feature_block;
pub mod feature_set;
pub mod features;
pub mod ion_coverage;
pub mod library_agreement;
pub mod ms1;
pub mod observation;
pub mod parameters;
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
        dia_data: &DIAData,
        lib: &SpecLibFlat,
        candidates: &CandidateCollection,
    ) -> CandidateFeatureCollection {
        algorithm::score(&self.params, dia_data, lib, candidates)
    }

    /// The apex isotope statistics of each candidate for an MS1 mass calibration: the columns of
    /// `ms1::Ms1ApexFeatures` (`ms1_iso_cosine`, `ms1_n_isotopes`, `ms1_log_m0_apex`, `ms1_ppm_signed`), with
    /// `precursor_idx` and `rank`, at `ms1_mass_tolerance` around the MS1 m/z of the library view
    /// (`SpecLibFlat::ms1_calibrated`).
    /// All 0 for a candidate without isotopes or a run without MS1 scans.
    pub fn score_ms1_calibration(
        &self,
        py: Python,
        dia_data: &DIAData,
        lib: &SpecLibFlat,
        candidates: &CandidateCollection,
    ) -> PyResult<Py<PyAny>> {
        algorithm::score_ms1_calibration(&self.params, dia_data, lib, candidates).into_dict(py)
    }
}
