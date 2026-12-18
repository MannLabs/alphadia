//! Mirrors `alphabase.peptide.fragment`, compared with alphabase 1.11.0.
//!
//! The flattening of the fragments, `flatten_fragments` and `calc_fragment_cardinality`, is in
//! `spectral_library::flat`, because it is done for the whole library.

use super::mass_calc::{residue_masses, MassConstants, ModificationPatterns};

/// A charged fragment type, a column of the dense fragment tables.
#[derive(Clone, Copy, Debug)]
pub struct FragmentType {
    /// Whether the type is of the b series, else of the y series
    pub from_b: bool,
    pub charge: u8,
    /// The mass that the type adds to the b or y mass, None for the b and y types
    pub delta_mass: Option<f64>,
    /// The flat annotations of alphabase: the ASCII series code, the loss type and the direction of the
    /// numbering (1 from the N-terminus, -1 from the C-terminus)
    pub series: u8,
    pub loss_type: u8,
    pub direction: i8,
}

/// The fragment m/z values of `sequence`, as alphabase `create_fragment_mz_dataframe` computes them for a
/// precursor of charge `precursor_charge`: one row per b/y position, one column per fragment type.
#[allow(clippy::too_many_arguments)]
pub fn fragment_mz(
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
    mz.clear();
    for b_mass in &masses[..rows] {
        let y_mass = peptide_mass - b_mass;
        for fragment_type in types {
            let mass = if fragment_type.from_b {
                *b_mass
            } else {
                y_mass
            };
            let charge = fragment_type.charge as f64;
            let value = match fragment_type.delta_mass {
                None => mass / charge + constants.proton,
                Some(delta) => (mass + delta) / charge + constants.proton,
            };
            // `mask_fragments_for_charge_greater_than_precursor_charge` of alphabase
            let masked =
                (2..=4).contains(&fragment_type.charge) && precursor_charge < fragment_type.charge;
            mz.push(if masked { 0.0 } else { value as f32 });
        }
    }
    Ok(())
}
