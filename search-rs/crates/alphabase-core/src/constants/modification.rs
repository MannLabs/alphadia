//! Mirrors `alphabase.constants.modification`, compared with alphabase 1.11.0.
//!
//! The masses of the modifications come from the caller, see `ModificationPatterns`.

use crate::compat::numpy_sum;
use std::collections::HashMap;

/// alphabase `ModificationKeys.SEPARATOR`
const SEPARATOR: char = ';';

/// The masses of the modifications by their name, from alphabase.
pub struct ModificationMasses {
    /// alphabase `MOD_MASS`
    pub mass: HashMap<String, f64>,
    /// alphabase `MOD_LOSS_MASS`
    pub modloss: HashMap<String, f64>,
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
    /// Returns the distinct patterns of the alphabase columns `mods` and `mod_sites`, and the pattern of each precursor.
    ///
    /// Returns `Err` for an unknown modification, or if a precursor does not have one site per modification.
    pub fn parse(
        mods: &[String],
        mod_sites: &[String],
        masses: &ModificationMasses,
    ) -> Result<(Self, Vec<u32>), String> {
        if mods.len() != mod_sites.len() {
            return Err("mods and mod_sites have different lengths".to_string());
        }
        let mut patterns = Self {
            offsets: vec![0],
            ..Default::default()
        };
        let mut known: HashMap<(&str, &str), u32> = HashMap::new();
        let mut pattern_of = Vec::with_capacity(mods.len());
        for (mods, mod_sites) in mods.iter().zip(mod_sites) {
            let key = (mods.as_str(), mod_sites.as_str());
            if let Some(&pattern) = known.get(&key) {
                pattern_of.push(pattern);
                continue;
            }
            let pattern = patterns.len() as u32;
            patterns.push(mods, mod_sites, masses)?;
            known.insert(key, pattern);
            pattern_of.push(pattern);
        }
        Ok((patterns, pattern_of))
    }

    fn push(
        &mut self,
        mods: &str,
        mod_sites: &str,
        masses: &ModificationMasses,
    ) -> Result<(), String> {
        let first = self.masses.len();
        for name in mods.split(SEPARATOR).filter(|name| !name.is_empty()) {
            let (Some(&mass), Some(&modloss)) = (masses.mass.get(name), masses.modloss.get(name))
            else {
                return Err(format!("The modification '{name}' is unknown"));
            };
            self.masses.push(mass);
            self.modloss.push(modloss);
        }
        for site in mod_sites.split(SEPARATOR).filter(|site| !site.is_empty()) {
            self.sites.push(
                site.parse()
                    .map_err(|_| format!("The modification site '{site}' is not a number"))?,
            );
        }
        if self.sites.len() != self.masses.len() {
            return Err(format!(
                "The modifications '{mods}' and their sites '{mod_sites}' do not match"
            ));
        }
        self.offsets.push(self.sites.len());
        self.mass_sum.push(numpy_sum(&self.masses[first..]));
        Ok(())
    }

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

/// The position of an alphabase site, with `naa + 1` for the C-terminus.
pub(crate) fn site_slot(site: i64, naa: usize) -> Result<usize, String> {
    match site {
        -1 => Ok(naa + 1),
        s if s >= 0 && (s as usize) <= naa => Ok(s as usize),
        _ => Err(format!(
            "The modification site {site} is not in the sequence"
        )),
    }
}

/// The modification loss of each fragment, as alphabase `calc_modloss_mass`: the loss of the modification that is
/// closest to the fragment site, for the N-terminal fragments if `for_nterm_frag`, else for the C-terminal ones.
pub(crate) fn calc_modloss_mass(
    naa: usize,
    patterns: &ModificationPatterns,
    pattern: usize,
    for_nterm_frag: bool,
) -> Result<Vec<f64>, String> {
    let mut losses = vec![0.0f64; naa + 2];
    for k in patterns.offsets[pattern]..patterns.offsets[pattern + 1] {
        losses[site_slot(patterns.sites[k], naa)?] = patterns.modloss[k];
    }
    let mut closest = 0.0;
    let take_closest = |loss: &mut f64| {
        if *loss == 0.0 {
            *loss = closest;
        } else {
            closest = *loss;
        }
    };
    if for_nterm_frag {
        losses.iter_mut().for_each(take_closest);
        Ok(losses[1..naa].to_vec())
    } else {
        losses.iter_mut().rev().for_each(take_closest);
        Ok(losses[2..=naa].to_vec())
    }
}
