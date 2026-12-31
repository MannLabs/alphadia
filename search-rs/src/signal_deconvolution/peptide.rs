//! Numbers for the peptides of the PSMs, so that comparing two peptides compares numbers.

use std::hash::Hash;

use rustc_hash::FxHashMap;

/// Separates the modifications of a peptide in the library.
const MOD_SEPARATOR: char = ';';

/// What a peptide has in common with others. Isoleucine and leucine have the same mass, so they count as the same.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Peptide {
    pub sequence: u64,
    /// Sequence, charge and modifications without their sites
    pub form: u64,
    /// Sequence, charge and modifications with their sites: peptides that have the same ions
    pub ions: u64,
}

/// The peptides with these `charge`, sequences, modifications and modification sites, in the format of the library.
pub fn number_peptides<S: AsRef<str>>(
    charge: &[u8],
    sequence: &[S],
    mods: &[S],
    mod_sites: &[S],
) -> Vec<Peptide> {
    let mut sequences = FxHashMap::default();
    let mut forms = FxHashMap::default();
    let mut ions = FxHashMap::default();
    (0..charge.len())
        .map(|i| {
            let charge = charge[i];
            let [mods, mod_sites] = [mods, mod_sites].map(|column| column[i].as_ref());
            let sequence = number(&mut sequences, sequence[i].as_ref().replace('I', "L"));
            let mut sorted_mods: Vec<&str> = mods.split(MOD_SEPARATOR).collect();
            sorted_mods.sort_unstable();
            Peptide {
                sequence,
                form: number(&mut forms, (sequence, charge, sorted_mods)),
                ions: number(&mut ions, (sequence, charge, mods, mod_sites)),
            }
        })
        .collect()
}

/// The number of `key`, a new one for a new key.
fn number<K: Eq + Hash>(numbers: &mut FxHashMap<K, u64>, key: K) -> u64 {
    let next = numbers.len() as u64;
    *numbers.entry(key).or_insert(next)
}
