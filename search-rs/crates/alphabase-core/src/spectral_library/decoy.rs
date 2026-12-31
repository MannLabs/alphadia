//! Mirrors `alphabase.spectral_library.decoy`, compared with alphabase 1.11.0.

use super::Targets;
use crate::constants::modification::ModificationPatterns;
use crate::peptide::mass_calc::MassConstants;
use crate::peptide::precursor::precursor_mz;
use rayon::prelude::*;
use std::collections::HashSet;

/// A decoy scheme of `alphabase.spectral_library.decoy`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecoyType {
    /// `PseudoReverseDecoyGenerator`: the sequence without its last amino acid is reversed.
    PseudoReverse,
    /// `DIANNDecoyGenerator`: the second and the second-to-last amino acids are mutated.
    Diann,
    /// `DIANNKeepProlineDecoyGenerator`
    DiannKeepProline,
    /// `DIANNInnerDecoyGenerator`
    DiannInner,
}

impl DecoyType {
    /// Returns the decoy scheme with the name that alphabase registers, or `Err` for an unknown name.
    pub fn parse(name: &str) -> Result<Self, String> {
        match name.to_lowercase().as_str() {
            "pseudo_reverse" => Ok(Self::PseudoReverse),
            "diann" => Ok(Self::Diann),
            "diann_keep_proline" => Ok(Self::DiannKeepProline),
            "diann_inner" => Ok(Self::DiannInner),
            _ => Err(format!("Unknown decoy type '{name}'")),
        }
    }

    /// Returns the decoy of `sequence`, which has the same length.
    ///
    /// Returns `Err` if `sequence` has fewer than 4 amino acids, because some alphabase decoys of shorter
    /// sequences have another length, or if a DIA-NN scheme has no mutation for an amino acid.
    pub fn decoy(self, sequence: &[u8]) -> Result<Vec<u8>, String> {
        let n = sequence.len();
        if n < MIN_DECOY_LENGTH {
            return Err(format!(
                "The sequence '{}' is shorter than {MIN_DECOY_LENGTH} amino acids",
                String::from_utf8_lossy(sequence)
            ));
        }
        let mut decoy = sequence.to_vec();
        match self {
            Self::PseudoReverse => decoy[..n - 1].reverse(),
            Self::Diann => diann_mutate(sequence, &mut decoy, 1, n - 2)?,
            Self::DiannKeepProline => keep_proline(sequence, &mut decoy)?,
            Self::DiannInner => {
                if n < 7 {
                    keep_proline(sequence, &mut decoy)?;
                } else {
                    let (mut first, mut second) = (2, n - 3);
                    if sequence[second] == b'P' {
                        second -= 1;
                    }
                    if sequence[first] == b'P' && first + 1 < second {
                        first += 1;
                    }
                    diann_mutate(sequence, &mut decoy, first, second)?;
                }
            }
        }
        Ok(decoy)
    }
}

/// The shortest sequence that `DecoyType::decoy` takes.
pub const MIN_DECOY_LENGTH: usize = 4;

/// The amino acids that the DIA-NN decoys mutate, and the amino acids they become.
const RAW_AAS: &[u8] = b"GAVLIFMPWSCTYHKRQENDBJOUXZsty";
const MUTATED_AAS: &[u8] = b"LLLVVLLLLTSSSSLLNDQEVVVVVVtss";

fn mutate(amino_acid: u8) -> Result<u8, String> {
    RAW_AAS
        .iter()
        .position(|&raw| raw == amino_acid)
        .map(|i| MUTATED_AAS[i])
        .ok_or_else(|| {
            format!(
                "The amino acid '{}' has no DIA-NN decoy mutation",
                amino_acid as char
            )
        })
}

/// Mutates the amino acids `first` and `second` of `sequence` into `decoy`.
fn diann_mutate(
    sequence: &[u8],
    decoy: &mut [u8],
    first: usize,
    second: usize,
) -> Result<(), String> {
    decoy[first] = mutate(sequence[first])?;
    decoy[second] = mutate(sequence[second])?;
    Ok(())
}

/// `DIANNKeepProlineDecoyGenerator`: a proline before the C-terminal amino acid is kept, and the amino acid
/// before it is mutated instead.
fn keep_proline(sequence: &[u8], decoy: &mut [u8]) -> Result<(), String> {
    let n = sequence.len();
    if n < 5 || sequence[n - 2] != b'P' {
        diann_mutate(sequence, decoy, 1, n - 2)
    } else {
        diann_mutate(sequence, decoy, 1, n - 3)
    }
}

/// For each target, whether its decoy is kept, and the precursor m/z of the decoy.
///
/// The decoy of a target is removed if its sequence is the sequence of a target, as alphabase
/// `SpecLibDecoy._remove_target_seqs` does. The m/z is that of `update_precursor_mz`, also for a decoy
/// that is removed.
pub fn decoy_precursors(
    targets: &Targets,
    patterns: &ModificationPatterns,
    constants: &MassConstants,
    decoy_type: DecoyType,
) -> Result<(Vec<bool>, Vec<f64>), String> {
    patterns.validate()?;
    targets.validate(patterns)?;
    let target_sequences: HashSet<&[u8]> =
        (0..targets.len()).map(|i| targets.sequence(i)).collect();
    let decoys: Vec<(bool, f64)> = (0..targets.len())
        .into_par_iter()
        .map(|i| {
            let decoy = decoy_type.decoy(targets.sequence(i))?;
            let mz = precursor_mz(
                &decoy,
                targets.charge[i],
                patterns,
                targets.modification[i] as usize,
                constants,
            )?;
            Ok((!target_sequences.contains(decoy.as_slice()), mz))
        })
        .collect::<Result<_, String>>()?;
    Ok(decoys.into_iter().unzip())
}
