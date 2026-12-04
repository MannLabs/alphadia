use crate::isotope::{expected_mplus1_ratio, isotope_mz, IsotopeOffset, MPLUS1};

pub struct Precursor {
    pub precursor_idx: usize,
    pub mz: f32,
    pub mz_library: f32,
    pub rt: f32,
    pub rt_library: f32,
    pub naa: u8,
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
    /// MS1 isotopes of the precursor, `None` if the library has no isotope abundances (`i_0`, `i_1`, ...) or the precursor no charge
    pub isotopes: Option<PrecursorIsotopes>,
}

impl Precursor {
    /// The precursor with one more fragment row for the M+1 peak of each fragment that `eligible` marks.
    ///
    /// An M+1 row has the annotation of its fragment and the m/z of its M+1 peak. Its library intensity is the
    /// library intensity of its fragment times the expected M+1 / M0 ratio, so that the library pattern of the
    /// precursor also predicts its M+1 rows.
    pub fn with_mplus1_rows(mut self, eligible: &[bool]) -> Self {
        for i in (0..eligible.len()).filter(|&i| eligible[i]) {
            let charge = self.fragment_charge[i];
            self.fragment_intensity.push(
                self.fragment_intensity[i] * expected_mplus1_ratio(self.fragment_mz[i], charge),
            );
            self.fragment_mz
                .push(isotope_mz(self.fragment_mz[i], charge, MPLUS1));
            self.fragment_mz_library
                .push(isotope_mz(self.fragment_mz_library[i], charge, MPLUS1));
            self.fragment_cardinality.push(self.fragment_cardinality[i]);
            self.fragment_charge.push(charge);
            self.fragment_loss_type.push(self.fragment_loss_type[i]);
            self.fragment_number.push(self.fragment_number[i]);
            self.fragment_position.push(self.fragment_position[i]);
            self.fragment_type.push(self.fragment_type[i]);
            self.fragment_isotope.push(MPLUS1);
        }
        self
    }
}

/// What the MS1 block reads of a precursor's isotopes.
#[derive(Debug, Clone, PartialEq)]
pub struct PrecursorIsotopes {
    pub charge: u8,
    /// monoisotopic m/z at which the isotopes are extracted from the MS1 scans: the search precursor m/z
    pub ms1_mz: f32,
    /// library isotope abundances M0..
    pub abundance: Vec<f32>,
}

#[cfg(test)]
mod tests;
