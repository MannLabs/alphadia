//! Mirrors `alphabase.constants.modification`, compared with alphabase 1.11.0.
//!
//! The masses of the modifications come from the caller, see `ModificationPatterns`.

/// The distinct modifications of the precursors: for each pattern, the modifications with their site and
/// mass, in the order of the `mods` column.
///
/// The modifications of pattern `i` are `offsets[i]..offsets[i + 1]` in `sites` and `masses`. A site is
/// the alphabase site: 0 for the N-terminus, -1 for the C-terminus, else the 1-based amino acid position.
#[derive(Clone, Debug, Default)]
pub struct ModificationPatterns {
    pub offsets: Vec<usize>,
    pub sites: Vec<i64>,
    pub masses: Vec<f64>,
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
        {
            return Err("The modification patterns are not valid".to_string());
        }
        Ok(())
    }
}
