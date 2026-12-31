//! Mirrors `alphabase.peptide.precursor`, compared with alphabase 1.11.0.

use super::mass_calc::{aa_mass, MassConstants};
use crate::compat::numpy_sum;
use crate::constants::modification::ModificationPatterns;

/// The precursor m/z of `sequence` with the modifications `pattern`, as alphabase `update_precursor_mz`.
pub fn precursor_mz(
    sequence: &[u8],
    charge: u8,
    patterns: &ModificationPatterns,
    pattern: usize,
    constants: &MassConstants,
) -> Result<f64, String> {
    let masses = sequence
        .iter()
        .map(|&amino_acid| aa_mass(amino_acid, constants))
        .collect::<Result<Vec<f64>, String>>()?;
    let peptide_mass = (numpy_sum(&masses) + constants.h2o) + patterns.mass_sum[pattern];
    Ok(peptide_mass / charge as f64 + constants.proton)
}
