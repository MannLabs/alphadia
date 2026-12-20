use crate::isotope::IsotopeOffset;
use crate::traits::MobilityFilter;

#[derive(Default)]
pub struct Precursor {
    pub precursor_idx: usize,
    pub mz: f32,
    pub mz_library: f32,
    pub rt: f32,
    pub rt_library: f32,
    /// Ion mobility (1/K0), NaN when the library has none.
    pub mobility: f32,
    pub naa: u8,
    /// precursor charge, 0 if unknown
    pub charge: u8,
    pub fragment_mz: Vec<f32>,
    pub fragment_mz_library: Vec<f32>,
    pub fragment_intensity: Vec<f32>,
    pub fragment_cardinality: Vec<u8>,
    pub fragment_charge: Vec<u8>,
    pub fragment_loss_type: Vec<u8>,
    pub fragment_number: Vec<u8>,
    pub fragment_position: Vec<u8>,
    pub fragment_type: Vec<u8>,
    /// Isotope peak of every fragment row. Library fragments are monoisotopic.
    pub fragment_isotope: Vec<IsotopeOffset>,
    /// MS1 isotopes of the precursor, `None` if the library has no isotope abundances (`i_0`, `i_1`, ...) or the
    /// precursor no charge
    pub isotopes: Option<PrecursorIsotopes>,
}

impl Precursor {
    /// The mobility restriction for this precursor's XICs: a window of `tolerance` around its
    /// library mobility, or `Any` when it has none. Selection, scoring and quantification all
    /// take it from here, so they read the same peaks.
    pub fn mobility_filter(&self, tolerance: f32) -> MobilityFilter {
        MobilityFilter::from_library(self.mobility, tolerance)
            .expect("LibraryColumns and the mobility_tolerance setters validate both")
    }
}

/// What the MS1 blocks read of a precursor's isotopes, which they extract at the precursor's search m/z
/// (`Precursor::mz`).
#[derive(Debug, Clone, PartialEq)]
pub struct PrecursorIsotopes {
    pub charge: u8,
    /// library isotope abundances M0..
    pub abundance: Vec<f32>,
}

#[cfg(test)]
mod tests;
