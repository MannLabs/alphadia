//! Which features `PeakGroupScoring` computes: the calibration rounds score the core block only, the final round all
//! blocks. The window-share, fragment isotope, MS1 and detection blocks come last, in this order, so that the columns
//! of the other blocks keep their positions. alphaDIA's MS1 calibration scores the core and the MS1 apex block.

use pyo3::prelude::*;

use crate::peak_group_scoring::apex_coincidence::ApexCoincidenceFeatures;
use crate::peak_group_scoring::core::CoreFeatures;
use crate::peak_group_scoring::detection::DetectionFeatures;
use crate::peak_group_scoring::feature_block::FeatureBlock;
use crate::peak_group_scoring::fragment_isotope::FragmentIsotopeFeatures;
use crate::peak_group_scoring::ion_coverage::IonCoverageFeatures;
use crate::peak_group_scoring::library_agreement::LibraryAgreementFeatures;
use crate::peak_group_scoring::mass_accuracy::MassAccuracyFeatures;
use crate::peak_group_scoring::mobility::MobilityFeatures;
use crate::peak_group_scoring::ms1::{Ms1ApexFeatures, Ms1Features};
use crate::peak_group_scoring::scan_context::ScanContextFeatures;
use crate::peak_group_scoring::window_share::WindowShareFeatures;

#[pyclass(eq, eq_int, hash, frozen, from_py_object)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FeatureSet {
    Full,
    Calibration,
    Ms1Calibration,
}

/// Identifies one `FeatureBlock` struct.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FeatureBlockId {
    Core,
    IonCoverage,
    LibraryAgreement,
    WindowShare,
    FragmentIsotope,
    Ms1,
    Detection,
    Ms1Apex,
    ApexCoincidence,
    ScanContext,
    Mobility,
    MassAccuracy,
}

impl FeatureSet {
    /// The blocks of each feature set, in column order.
    pub fn blocks(self) -> &'static [FeatureBlockId] {
        match self {
            FeatureSet::Calibration => &[FeatureBlockId::Core],
            FeatureSet::Ms1Calibration => &[FeatureBlockId::Core, FeatureBlockId::Ms1Apex],
            FeatureSet::Full => &[
                FeatureBlockId::Core,
                FeatureBlockId::IonCoverage,
                FeatureBlockId::LibraryAgreement,
                FeatureBlockId::WindowShare,
                FeatureBlockId::FragmentIsotope,
                FeatureBlockId::Ms1,
                FeatureBlockId::Detection,
                FeatureBlockId::ApexCoincidence,
                FeatureBlockId::ScanContext,
                FeatureBlockId::Mobility,
                FeatureBlockId::MassAccuracy,
            ],
        }
    }

    /// Whether the M+1 XIC of each isotope-eligible fragment adds to its fragment XIC. The feature sets with the
    /// fragment isotope block do this, because the block reads the same isotope XICs. The calibration rounds use the
    /// monoisotopic XICs only.
    pub fn sums_fragment_isotopes(self) -> bool {
        self.has_block(FeatureBlockId::FragmentIsotope)
    }

    pub fn has_block(self, block: FeatureBlockId) -> bool {
        self.blocks().contains(&block)
    }

    pub fn feature_names(self) -> Vec<&'static str> {
        self.blocks()
            .iter()
            .flat_map(|block| block.names().iter().copied())
            .collect()
    }
}

impl FeatureBlockId {
    pub fn names(self) -> &'static [&'static str] {
        match self {
            FeatureBlockId::Core => CoreFeatures::NAMES,
            FeatureBlockId::IonCoverage => IonCoverageFeatures::NAMES,
            FeatureBlockId::LibraryAgreement => LibraryAgreementFeatures::NAMES,
            FeatureBlockId::WindowShare => WindowShareFeatures::NAMES,
            FeatureBlockId::FragmentIsotope => FragmentIsotopeFeatures::NAMES,
            FeatureBlockId::Ms1 => Ms1Features::NAMES,
            FeatureBlockId::Detection => DetectionFeatures::NAMES,
            FeatureBlockId::Ms1Apex => Ms1ApexFeatures::NAMES,
            FeatureBlockId::ApexCoincidence => ApexCoincidenceFeatures::NAMES,
            FeatureBlockId::ScanContext => ScanContextFeatures::NAMES,
            FeatureBlockId::Mobility => MobilityFeatures::NAMES,
            FeatureBlockId::MassAccuracy => MassAccuracyFeatures::NAMES,
        }
    }
}
