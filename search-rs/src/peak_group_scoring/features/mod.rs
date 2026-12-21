//! The scored features of the candidates: one struct per candidate holding its feature blocks, and the collection
//! that `PeakGroupScoring::score` returns to Python.

use numpy::{ndarray::Array1, IntoPyArray};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyDictMethods};

use crate::peak_group_scoring::apex_coincidence::ApexCoincidenceFeatures;
use crate::peak_group_scoring::core::CoreFeatures;
use crate::peak_group_scoring::detection::DetectionFeatures;
use crate::peak_group_scoring::feature_block::FeatureBlock;
use crate::peak_group_scoring::feature_set::FeatureSet;
use crate::peak_group_scoring::fragment_isotope::FragmentIsotopeFeatures;
use crate::peak_group_scoring::ion_coverage::IonCoverageFeatures;
use crate::peak_group_scoring::library_agreement::LibraryAgreementFeatures;
use crate::peak_group_scoring::mobility::MobilityFeatures;
use crate::peak_group_scoring::ms1::{Ms1ApexFeatures, Ms1Features};
use crate::peak_group_scoring::scan_context::ScanContextFeatures;
use crate::peak_group_scoring::window_share::WindowShareFeatures;

#[cfg(test)]
mod tests;

/// Defines the blocks of a candidate from one list: `FeatureBlockId`, its column names, and `CandidateFeature`. To add
/// a block, add it here and to the feature sets that score it (`FeatureSet::blocks`).
macro_rules! candidate_blocks {
    ($($id:ident => $field:ident: $block:ty,)*) => {
        /// Identifies one `FeatureBlock` struct.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum FeatureBlockId {
            Core,
            $($id,)*
        }

        impl FeatureBlockId {
            pub fn names(self) -> &'static [&'static str] {
                match self {
                    FeatureBlockId::Core => CoreFeatures::NAMES,
                    $(FeatureBlockId::$id => <$block>::NAMES,)*
                }
            }
        }

        /// The features of one candidate: one field per block, `None` unless the feature set has the block. Every
        /// feature set has the core block.
        #[derive(Debug, Clone, Default, PartialEq)]
        pub struct CandidateFeature {
            pub precursor_idx: usize,
            pub rank: usize,
            /// intensity-weighted mean ion mobility (1/K0) of the fragment peaks in the window of the candidate. NaN
            /// for data without ion mobility.
            pub mobility_observed: f32,
            /// FWHM in 1/K0 of the fragment mobility peak at the apex. NaN for data without ion mobility or without
            /// signal.
            pub fwhm_mobility: f32,
            pub core: CoreFeatures,
            $(pub $field: Option<$block>,)*
        }

        impl CandidateFeature {
            /// Appends the values of `block` to `values`, or returns `None` if the candidate misses the block.
            fn append_block(&self, block: FeatureBlockId, values: &mut Vec<f32>) -> Option<()> {
                match block {
                    FeatureBlockId::Core => self.core.append_to(values),
                    $(FeatureBlockId::$id => self.$field.as_ref()?.append_to(values),)*
                }
                Some(())
            }
        }
    };
}

candidate_blocks! {
    IonCoverage => ion_coverage: IonCoverageFeatures,
    LibraryAgreement => library_agreement: LibraryAgreementFeatures,
    WindowShare => window_share: WindowShareFeatures,
    FragmentIsotope => fragment_isotope: FragmentIsotopeFeatures,
    Ms1 => ms1: Ms1Features,
    Detection => detection: DetectionFeatures,
    Ms1Apex => ms1_apex: Ms1ApexFeatures,
    ApexCoincidence => apex_coincidence: ApexCoincidenceFeatures,
    ScanContext => scan_context: ScanContextFeatures,
    Mobility => mobility: MobilityFeatures,
}

impl CandidateFeature {
    /// Feature values in the order of `feature_set.feature_names()`, or `None` if a block of the set is missing.
    pub fn values(&self, feature_set: FeatureSet) -> Option<Vec<f32>> {
        let mut values = Vec::new();
        self.append_values(feature_set, &mut values)?;
        Some(values)
    }

    fn append_values(&self, feature_set: FeatureSet, values: &mut Vec<f32>) -> Option<()> {
        (feature_set.blocks().iter()).try_for_each(|&block| self.append_block(block, values))
    }
}

#[pyclass]
pub struct CandidateFeatureCollection {
    feature_set: FeatureSet,
    features: Vec<CandidateFeature>,
}

#[pymethods]
impl CandidateFeatureCollection {
    pub fn len(&self) -> usize {
        self.features.len()
    }

    pub fn is_empty(&self) -> bool {
        self.features.is_empty()
    }

    #[getter]
    pub fn feature_set(&self) -> FeatureSet {
        self.feature_set
    }

    pub fn to_dict_arrays(&self, py: Python) -> PyResult<Py<PyAny>> {
        let names = self.feature_set.feature_names();
        let n = self.features.len();

        let mut precursor_idxs = Array1::<u64>::zeros(n);
        let mut ranks = Array1::<u64>::zeros(n);
        let mut mobility_observed = Array1::<f32>::zeros(n);
        let mut fwhm_mobility = Array1::<f32>::zeros(n);
        let mut columns: Vec<Array1<f32>> = vec![Array1::<f32>::zeros(n); names.len()];

        let mut values = Vec::with_capacity(names.len());
        for (i, feature) in self.features.iter().enumerate() {
            precursor_idxs[i] = feature.precursor_idx as u64;
            ranks[i] = feature.rank as u64;
            mobility_observed[i] = feature.mobility_observed;
            fwhm_mobility[i] = feature.fwhm_mobility;
            values.clear();
            feature.append_values(self.feature_set, &mut values).ok_or_else(|| {
                PyValueError::new_err(format!(
                    "Candidate with precursor_idx {} and rank {} misses a block of the {:?} feature set",
                    feature.precursor_idx, feature.rank, self.feature_set
                ))
            })?;
            for (column, &value) in columns.iter_mut().zip(&values) {
                column[i] = value;
            }
        }

        let dict = PyDict::new(py);
        dict.set_item("precursor_idx", precursor_idxs.into_pyarray(py))?;
        dict.set_item("rank", ranks.into_pyarray(py))?;
        dict.set_item("mobility_observed", mobility_observed.into_pyarray(py))?;
        dict.set_item("fwhm_mobility", fwhm_mobility.into_pyarray(py))?;
        for (name, column) in names.iter().zip(columns) {
            dict.set_item(*name, column.into_pyarray(py))?;
        }
        Ok(dict.into())
    }

    #[staticmethod]
    pub fn get_feature_names(feature_set: FeatureSet) -> Vec<String> {
        feature_set
            .feature_names()
            .into_iter()
            .map(String::from)
            .collect()
    }
}

impl CandidateFeatureCollection {
    pub fn from_vec(feature_set: FeatureSet, features: Vec<CandidateFeature>) -> Self {
        Self {
            feature_set,
            features,
        }
    }

    pub fn iter(&self) -> std::slice::Iter<'_, CandidateFeature> {
        self.features.iter()
    }
}
