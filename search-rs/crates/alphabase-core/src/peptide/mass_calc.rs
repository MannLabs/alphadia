//! Mirrors `alphabase.peptide.mass_calc`, compared with alphabase 1.11.0.
//!
//! The masses come from alphabase: `MassConstants` holds the values that the caller read from
//! `alphabase.constants`.

use crate::constants::modification::{site_slot, ModificationPatterns};

/// The masses of alphabase that the m/z values use.
#[derive(Clone, Debug)]
pub struct MassConstants {
    /// Mass of each amino acid by its ASCII code, alphabase `AA_ASCII_MASS`
    pub aa_mass: Vec<f64>,
    /// alphabase `MASS_PROTON`
    pub proton: f64,
    /// alphabase `MASS_H2O`
    pub h2o: f64,
}

/// Amino acid masses of `sequence`, with the masses of the modifications `pattern` added to their amino
/// acids, as alphabase `calc_b_y_and_peptide_masses_for_same_len_seqs` adds them.
pub(crate) fn residue_masses(
    sequence: &[u8],
    patterns: &ModificationPatterns,
    pattern: usize,
    constants: &MassConstants,
    masses: &mut Vec<f64>,
) -> Result<(), String> {
    let n = sequence.len();
    let mut modification_masses = vec![0.0f64; n];
    for k in patterns.offsets[pattern]..patterns.offsets[pattern + 1] {
        let slot = site_slot(patterns.sites[k], n)?;
        modification_masses[slot.clamp(1, n) - 1] += patterns.masses[k];
    }
    masses.clear();
    for (&amino_acid, modification_mass) in sequence.iter().zip(modification_masses) {
        masses.push(aa_mass(amino_acid, constants)? + modification_mass);
    }
    Ok(())
}

pub(crate) fn aa_mass(amino_acid: u8, constants: &MassConstants) -> Result<f64, String> {
    constants
        .aa_mass
        .get(amino_acid as usize)
        .copied()
        .ok_or_else(|| format!("The amino acid '{}' has no mass", amino_acid as char))
}
