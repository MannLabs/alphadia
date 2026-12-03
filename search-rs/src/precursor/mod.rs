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
    /// MS1 isotopes of the precursor, `None` if the library has no isotope abundances (`i_0`, `i_1`, ...) or the precursor no charge
    pub isotopes: Option<PrecursorIsotopes>,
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
