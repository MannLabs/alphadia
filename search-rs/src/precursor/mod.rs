use crate::isotope::IsotopeOffset;
use crate::traits::MobilityFilter;

#[derive(Default)]
pub struct Precursor {
    pub precursor_idx: usize,
    pub mz: f32,
    pub mz_library: f32,
    pub rt: f32,
    pub rt_library: f32,
    /// Search ion mobility (1/K0): the library or the calibrated mobility, NaN when the library has none.
    pub mobility: f32,
    pub naa: u8,
    /// precursor charge, at least 1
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
    /// library isotope abundances M0.. of the precursor for the MS1 blocks, `None` if the library has none (`i_0`,
    /// `i_1`, ...). The MS1 blocks extract them at the precursor search m/z (`mz`).
    pub isotope_abundance: Option<Vec<f32>>,
}

impl Precursor {
    /// The mobility restriction for this precursor's XICs: a window of `tolerance` around its
    /// search mobility, or `Any` when it has none. Selection, scoring and quantification all
    /// take it from here, so they read the same peaks.
    pub fn mobility_filter(&self, tolerance: f32) -> MobilityFilter {
        MobilityFilter::from_library(self.mobility, tolerance)
            .expect("the library, its calibration and the mobility_tolerance setters validate both")
    }
}

#[cfg(test)]
mod tests;
