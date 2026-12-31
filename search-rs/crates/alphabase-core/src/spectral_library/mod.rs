//! Mirrors `alphabase.spectral_library`.

use crate::constants::modification::ModificationPatterns;

pub mod base;
pub mod decoy;
pub mod flat;

#[cfg(test)]
mod tests;

/// The HDF group of the precursor dataframe, as `SpecLibBase.save_hdf` writes it.
pub const PRECURSOR_GROUP: &str = "library/precursor_df";

/// The HDF group of the fragment dataframe, as `SpecLibBase.save_hdf` writes it.
pub const FRAGMENT_GROUP: &str = "library/fragment_df";

/// The target precursors of the base library. Row `i` of each column is target `i`.
pub struct Targets<'a> {
    /// The sequences, row-major with `sequence_width` bytes per target. Target `i` has `naa[i]` amino acids.
    pub sequences: &'a [u8],
    pub sequence_width: usize,
    pub naa: &'a [u8],
    pub charge: &'a [u8],
    /// The modification pattern of each target, a position in `ModificationPatterns`
    pub modification: &'a [u32],
}

impl Targets<'_> {
    pub fn len(&self) -> usize {
        self.naa.len()
    }

    pub fn is_empty(&self) -> bool {
        self.naa.is_empty()
    }

    pub(crate) fn sequence(&self, i: usize) -> &[u8] {
        let start = i * self.sequence_width;
        &self.sequences[start..start + self.naa[i] as usize]
    }

    pub(crate) fn validate(&self, patterns: &ModificationPatterns) -> Result<(), String> {
        let n = self.len();
        if self.charge.len() != n || self.modification.len() != n {
            return Err("The target columns have different lengths".to_string());
        }
        if self.sequences.len() != n * self.sequence_width {
            return Err("The sequences do not have one row per target".to_string());
        }
        if self
            .naa
            .iter()
            .any(|&naa| naa as usize > self.sequence_width)
        {
            return Err("A sequence is longer than the sequence rows".to_string());
        }
        if self
            .modification
            .iter()
            .any(|&m| m as usize >= patterns.len())
        {
            return Err("A modification pattern of a target does not exist".to_string());
        }
        Ok(())
    }
}
