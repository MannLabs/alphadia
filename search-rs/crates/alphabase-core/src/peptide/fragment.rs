//! Mirrors `alphabase.peptide.fragment`, compared with alphabase 1.11.0.
//!
//! The flattening of the fragments, `flatten_fragments` and `calc_fragment_cardinality`, is in
//! `spectral_library::flat`, because it is done for the whole library.

use super::mass_calc::{residue_masses, MassConstants};
use crate::constants::modification::{calc_modloss_mass, ModificationPatterns};

/// alphabase `LOSS_MAPPING["modloss"]`
const MODLOSS: u8 = 98;

/// The fragment charges that `mask_fragments_for_charge_greater_than_precursor_charge` masks, the default of
/// alphabase `candidate_fragment_charges`
const CANDIDATE_FRAGMENT_CHARGES: std::ops::RangeInclusive<u8> = 2..=4;

/// A charged fragment type, a column of the dense fragment tables. The names are those of alphabase `FragmentType`.
#[derive(Clone, Copy, Debug)]
pub struct FragmentType {
    /// The ion that the mass is relative to, `b'b'` or `b'y'`
    pub ref_ion: u8,
    pub charge: u8,
    /// The mass that the type adds to the b or y mass, None for the b and y types. Not used for modloss.
    pub delta_mass: Option<f64>,
    /// The ASCII code of the series
    pub series_id: u8,
    pub loss_id: u8,
    /// The direction of the numbering: 1 from the N-terminus, -1 from the C-terminus
    pub direction_id: i8,
}

/// The fragment m/z values of `sequence`, as alphabase `calc_fragment_mz_values_for_same_nAA` and
/// `mask_fragments_for_charge_greater_than_precursor_charge` compute them: one row per b/y position, one column
/// per fragment type.
#[allow(clippy::too_many_arguments)]
pub fn calc_fragment_mz_values(
    sequence: &[u8],
    precursor_charge: u8,
    patterns: &ModificationPatterns,
    pattern: usize,
    types: &[FragmentType],
    constants: &MassConstants,
    masses: &mut Vec<f64>,
    mz: &mut Vec<f32>,
) -> Result<(), String> {
    residue_masses(sequence, patterns, pattern, constants, masses)?;
    for k in 1..masses.len() {
        masses[k] += masses[k - 1];
    }
    let rows = masses.len() - 1;
    let peptide_mass = masses[rows] + constants.h2o;
    let (mut b_modloss, mut y_modloss) = (Vec::new(), Vec::new());
    if types.iter().any(|t| t.loss_id == MODLOSS) {
        b_modloss = calc_modloss_mass(sequence.len(), patterns, pattern, true)?;
        y_modloss = calc_modloss_mass(sequence.len(), patterns, pattern, false)?;
    }
    mz.clear();
    for (row, b_mass) in masses[..rows].iter().enumerate() {
        let y_mass = peptide_mass - b_mass;
        for fragment_type in types {
            let (mass, modloss) = if fragment_type.ref_ion == b'b' {
                (*b_mass, &b_modloss)
            } else {
                (y_mass, &y_modloss)
            };
            let charge = fragment_type.charge as f64;
            let value = if fragment_type.loss_id == MODLOSS {
                match modloss[row] {
                    0.0 => 0.0,
                    loss => (mass - loss) / charge + constants.proton,
                }
            } else {
                match fragment_type.delta_mass {
                    None => mass / charge + constants.proton,
                    Some(delta) => (mass + delta) / charge + constants.proton,
                }
            };
            mz.push(value as f32);
        }
    }
    mask_fragments_for_charge_greater_than_precursor_charge(mz, precursor_charge, types);
    Ok(())
}

/// Sets the m/z of the fragments with a higher charge than the precursor to 0, as the alphabase function.
fn mask_fragments_for_charge_greater_than_precursor_charge(
    mz: &mut [f32],
    precursor_charge: u8,
    types: &[FragmentType],
) {
    for (column, fragment_type) in types.iter().enumerate() {
        let charge = fragment_type.charge;
        if CANDIDATE_FRAGMENT_CHARGES.contains(&charge) && precursor_charge < charge {
            mz.iter_mut()
                .skip(column)
                .step_by(types.len())
                .for_each(|mz| *mz = 0.0);
        }
    }
}
