//! Mirrors `alphabase.spectral_library.base`, compared with alphabase 1.11.0.

use crate::constants::modification::ModificationPatterns;
use crate::peptide::fragment::{calc_fragment_mz_values, FragmentType};
use crate::peptide::mass_calc::MassConstants;
use rayon::prelude::*;
use std::collections::HashMap;

/// The precursors of a base library. Value `i` of each column is precursor `i`.
pub struct BasePrecursors {
    pub sequence: Vec<String>,
    pub charge: Vec<u8>,
    /// The modification pattern of each precursor, a position in `patterns`
    pub modification: Vec<u32>,
    pub patterns: ModificationPatterns,
}

/// A library with dense fragment tables, as alphabase `SpecLibBase`.
///
/// The tables are row-major, with one row per b/y position and one column per fragment type. The rows of the precursors
/// are one after another, in the order of the precursors.
pub struct SpecLibBase {
    precursors: BasePrecursors,
    pub charged_frag_types: Vec<FragmentType>,
    pub frag_start_idx: Vec<usize>,
    pub frag_stop_idx: Vec<usize>,
    pub fragment_mz: Vec<f32>,
    pub fragment_intensity: Vec<f32>,
    pub fragment_correlation: Vec<f32>,
}

/// Flat fragments, with the alphabase names of the columns.
pub struct FlatFragmentColumns<'a> {
    pub precursor_idx: &'a [i64],
    pub fragment_type: &'a [u8],
    pub loss_type: &'a [u8],
    pub charge: &'a [u8],
    pub position: &'a [u8],
    pub intensity: &'a [f32],
    pub correlation: &'a [f32],
}

impl FlatFragmentColumns<'_> {
    fn validate(&self) -> Result<(), String> {
        let n = self.precursor_idx.len();
        let lengths = [
            self.fragment_type.len(),
            self.loss_type.len(),
            self.charge.len(),
            self.position.len(),
            self.intensity.len(),
            self.correlation.len(),
        ];
        if lengths.iter().any(|&length| length != n) {
            return Err("The fragment columns have different lengths".to_string());
        }
        Ok(())
    }
}

impl SpecLibBase {
    /// Returns the library of `precursors` with all fragment values 0.
    pub fn new(
        precursors: BasePrecursors,
        charged_frag_types: Vec<FragmentType>,
    ) -> Result<Self, String> {
        let n = precursors.sequence.len();
        precursors.patterns.validate()?;
        if precursors.charge.len() != n || precursors.modification.len() != n {
            return Err("The precursor columns have different lengths".to_string());
        }
        if charged_frag_types.is_empty() {
            return Err("The library has no fragment types".to_string());
        }
        let mut frag_start_idx = Vec::with_capacity(n);
        let mut frag_stop_idx = Vec::with_capacity(n);
        let mut num_rows = 0;
        for (sequence, &modification) in precursors.sequence.iter().zip(&precursors.modification) {
            if sequence.is_empty() {
                return Err("A sequence has no amino acids".to_string());
            }
            if modification as usize >= precursors.patterns.len() {
                return Err("A modification pattern of a precursor does not exist".to_string());
            }
            frag_start_idx.push(num_rows);
            num_rows += sequence.len() - 1;
            frag_stop_idx.push(num_rows);
        }
        let table = vec![0.0f32; num_rows * charged_frag_types.len()];
        Ok(Self {
            precursors,
            charged_frag_types,
            frag_start_idx,
            frag_stop_idx,
            fragment_mz: table.clone(),
            fragment_intensity: table.clone(),
            fragment_correlation: table,
        })
    }

    /// The number of values of each precursor in a dense table.
    fn num_values(&self) -> impl Iterator<Item = usize> + '_ {
        self.precursors
            .sequence
            .iter()
            .map(|sequence| (sequence.len() - 1) * self.charged_frag_types.len())
    }

    /// Calculates the fragment m/z values, as alphabase `SpecLibBase.calc_fragment_mz_df`.
    pub fn calc_fragment_mz(&mut self, constants: &MassConstants) -> Result<(), String> {
        let mut table = std::mem::take(&mut self.fragment_mz);
        let result = split_table(&mut table, self.num_values())
            .into_par_iter()
            .enumerate()
            .try_for_each_init(
                || (Vec::new(), Vec::new()),
                |(masses, mz), (i, values)| {
                    calc_fragment_mz_values(
                        self.precursors.sequence[i].as_bytes(),
                        self.precursors.charge[i],
                        &self.precursors.patterns,
                        self.precursors.modification[i] as usize,
                        &self.charged_frag_types,
                        constants,
                        masses,
                        mz,
                    )?;
                    values.copy_from_slice(mz);
                    Ok(())
                },
            );
        self.fragment_mz = table;
        result
    }

    /// Puts the intensity and correlation of `fragments` in the dense tables, as alphabase `create_dense_matrices`.
    ///
    /// `precursor_rows` gives the precursor of the library for a `precursor_idx`. Fragments of other precursors or types
    /// are ignored. In contrast to alphabase, a position outside of the precursor is an error.
    pub fn update_dense_matrices(
        &mut self,
        fragments: &FlatFragmentColumns,
        precursor_rows: &HashMap<i64, usize>,
    ) -> Result<(), String> {
        fragments.validate()?;
        let num_types = self.charged_frag_types.len();
        let columns: HashMap<(u8, u8, u8), usize> = self
            .charged_frag_types
            .iter()
            .enumerate()
            .map(|(column, t)| ((t.series_id, t.loss_id, t.charge), column))
            .collect();
        for (i, precursor_idx) in fragments.precursor_idx.iter().enumerate() {
            let Some(&precursor) = precursor_rows.get(precursor_idx) else {
                continue;
            };
            let fragment_type = (
                fragments.fragment_type[i],
                fragments.loss_type[i],
                fragments.charge[i],
            );
            let Some(&column) = columns.get(&fragment_type) else {
                continue;
            };
            let row = self.frag_start_idx[precursor] + fragments.position[i] as usize;
            if row >= self.frag_stop_idx[precursor] {
                return Err(format!(
                    "The fragment position {} is not in the sequence {}",
                    fragments.position[i], self.precursors.sequence[precursor]
                ));
            }
            self.fragment_intensity[row * num_types + column] = fragments.intensity[i];
            self.fragment_correlation[row * num_types + column] = fragments.correlation[i];
        }
        Ok(())
    }

    /// The dense intensities and correlations of each precursor.
    pub fn precursor_fragments_mut(&mut self) -> Vec<(&mut [f32], &[f32])> {
        let num_values: Vec<usize> = self.num_values().collect();
        let mut correlation = self.fragment_correlation.as_slice();
        split_table(&mut self.fragment_intensity, num_values.into_iter())
            .into_iter()
            .map(|intensity| {
                let (values, rest) = correlation.split_at(intensity.len());
                correlation = rest;
                (intensity, values)
            })
            .collect()
    }
}

/// Splits `table` into slices with `num_values` values.
fn split_table(mut table: &mut [f32], num_values: impl Iterator<Item = usize>) -> Vec<&mut [f32]> {
    num_values
        .map(|n| {
            let (values, rest) = std::mem::take(&mut table).split_at_mut(n);
            table = rest;
            values
        })
        .collect()
}
