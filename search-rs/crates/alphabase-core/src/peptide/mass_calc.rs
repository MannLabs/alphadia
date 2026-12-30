//! Mirrors `alphabase.peptide.mass_calc`, compared with alphabase 1.11.0.
//!
//! The masses come from alphabase: `MassConstants` holds the values that the caller read from
//! `alphabase.constants`.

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

/// The distinct modifications of the precursors: for each pattern, the modifications with their site and
/// mass, in the order of the `mods` column.
///
/// The modifications of pattern `i` are `offsets[i]..offsets[i + 1]` in `sites`, `masses` and `modloss`. A site is
/// the alphabase site: 0 for the N-terminus, -1 for the C-terminus, else the 1-based amino acid position.
#[derive(Clone, Debug, Default)]
pub struct ModificationPatterns {
    pub offsets: Vec<usize>,
    pub sites: Vec<i64>,
    pub masses: Vec<f64>,
    /// alphabase `MOD_LOSS_MASS` of each modification, 0 without a loss
    pub modloss: Vec<f64>,
    /// Sum of the masses of each pattern, as alphabase `calc_modification_mass_sum`, 0 without modifications
    pub mass_sum: Vec<f64>,
}

impl ModificationPatterns {
    pub(crate) fn len(&self) -> usize {
        self.mass_sum.len()
    }

    pub(crate) fn validate(&self) -> Result<(), String> {
        let n = self.len();
        if self.offsets.len() != n + 1
            || self.offsets.windows(2).any(|w| w[0] > w[1])
            || self.offsets.first() != Some(&0)
            || self.offsets[n] != self.sites.len()
            || self.sites.len() != self.masses.len()
            || self.sites.len() != self.modloss.len()
        {
            return Err("The modification patterns are not valid".to_string());
        }
        Ok(())
    }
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

/// The position of an alphabase site, with `naa + 1` for the C-terminus.
fn site_slot(site: i64, naa: usize) -> Result<usize, String> {
    match site {
        -1 => Ok(naa + 1),
        s if s >= 0 && (s as usize) <= naa => Ok(s as usize),
        _ => Err(format!(
            "The modification site {site} is not in the sequence"
        )),
    }
}

/// The modification loss of the b and y fragments, as alphabase `calc_modloss_mass`.
pub(crate) fn calc_modloss_mass(
    naa: usize,
    patterns: &ModificationPatterns,
    pattern: usize,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    let mut by_slot = vec![0.0f64; naa + 2];
    for k in patterns.offsets[pattern]..patterns.offsets[pattern + 1] {
        by_slot[site_slot(patterns.sites[k], naa)?] = patterns.modloss[k];
    }
    let closest = |closest: &mut f64, &loss: &f64| {
        if loss != 0.0 {
            *closest = loss;
        }
        Some(*closest)
    };
    let b: Vec<f64> = by_slot.iter().scan(0.0, closest).collect();
    let mut y: Vec<f64> = by_slot.iter().rev().scan(0.0, closest).collect();
    y.reverse();
    Ok((b[1..naa].to_vec(), y[2..=naa].to_vec()))
}

pub(crate) fn aa_mass(amino_acid: u8, constants: &MassConstants) -> Result<f64, String> {
    constants
        .aa_mass
        .get(amino_acid as usize)
        .copied()
        .ok_or_else(|| format!("The amino acid '{}' has no mass", amino_acid as char))
}
