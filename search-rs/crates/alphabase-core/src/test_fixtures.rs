//! Values and builders that the tests of several modules use.

use crate::constants::modification::ModificationPatterns;
use crate::peptide::fragment::FragmentType;
use crate::peptide::mass_calc::MassConstants;
use crate::spectral_library::Targets;

pub(crate) const G: f64 = 57.021463720689994;
pub(crate) const A: f64 = 71.03711378515;
pub(crate) const K: f64 = 128.09496301519;
pub(crate) const L: f64 = 113.08406397853;
pub(crate) const V: f64 = 99.06841391299;

/// Masses of alphabase for the amino acids of the tests, by ASCII code.
pub(crate) fn constants() -> MassConstants {
    let mut aa_mass = vec![1e8; 128];
    for (amino_acid, mass) in [
        (b'G', G),
        (b'A', A),
        (b'K', K),
        (b'L', L),
        (b'V', V),
        (b'P', 97.05276385),
    ] {
        aa_mass[amino_acid as usize] = mass;
    }
    MassConstants {
        aa_mass,
        proton: 1.007276467,
        h2o: 18.01056468403,
    }
}

pub(crate) fn no_modifications() -> ModificationPatterns {
    ModificationPatterns {
        offsets: vec![0, 0],
        sites: vec![],
        masses: vec![],
        modloss: vec![],
        mass_sum: vec![0.0],
    }
}

pub(crate) fn b_z1() -> FragmentType {
    FragmentType {
        ref_ion: b'b',
        charge: 1,
        delta_mass: None,
        series_id: b'b',
        loss_id: 0,
        direction_id: 1,
    }
}

pub(crate) fn y_z1() -> FragmentType {
    FragmentType {
        ref_ion: b'y',
        series_id: b'y',
        direction_id: -1,
        ..b_z1()
    }
}

pub(crate) fn targets<'a>(
    sequences: &'a [u8],
    naa: &'a [u8],
    charge: &'a [u8],
    modification: &'a [u32],
) -> Targets<'a> {
    Targets {
        sequences,
        sequence_width: 5,
        naa,
        charge,
        modification,
    }
}
