//! Builds the flat library with decoys from the dense fragment tables of a base library.
//!
//! Mirrors `alphabase.spectral_library.flat.SpecLibFlat.parse_base_library` and
//! `alphabase.peptide.fragment.flatten_fragments` with `calc_fragment_cardinality`, compared with
//! alphabase 1.11.0. The decoys are those of `SpecLibDecoy`, but their dense fragment tables are not built:
//! the fragment m/z of a decoy is computed when its elution group is flattened.
//!
//! The result is the library of the alphaDIA steps `DecoyGenerator`, `FlattenLibrary` and
//! `InitFlatColumns`, with the same floating point values.

use super::decoy::DecoyType;
use super::Targets;
use crate::compat::numba_argsort;
use crate::constants::modification::ModificationPatterns;
use crate::peptide::fragment::{calc_fragment_mz_values, FragmentType};
use crate::peptide::mass_calc::MassConstants;
use rayon::prelude::*;

/// The dense fragment tables of the targets: one row per b/y position, one column per fragment type.
pub struct DenseFragments<'a> {
    pub mz: &'a [f32],
    pub intensity: &'a [f32],
    pub num_types: usize,
    /// The rows of each target
    pub frag_start_idx: &'a [usize],
    pub frag_stop_idx: &'a [usize],
}

/// The precursors of the flat library, targets and decoys, sorted by elution group.
pub struct FlatPrecursors<'a> {
    /// The target of each precursor: the target itself, or the target of a decoy
    pub source: &'a [u32],
    pub decoy: &'a [u8],
    pub elution_group_idx: &'a [usize],
}

/// The selection of `flatten_fragments`.
#[derive(Clone, Copy, Debug)]
pub struct FlattenParameters {
    pub top_k: usize,
    pub min_fragment_intensity: f32,
    pub decoy_type: DecoyType,
}

/// The flat fragments, and the fragments of each precursor.
#[derive(Debug, Default, PartialEq)]
pub struct FlatFragments {
    pub flat_frag_start_idx: Vec<usize>,
    pub flat_frag_stop_idx: Vec<usize>,
    pub mz: Vec<f32>,
    pub intensity: Vec<f32>,
    pub cardinality: Vec<u8>,
    pub charge: Vec<u8>,
    pub loss_type: Vec<u8>,
    pub number: Vec<u8>,
    pub position: Vec<u8>,
    pub fragment_type: Vec<u8>,
}

/// One kept fragment of a precursor.
struct Kept {
    slot: usize,
    cardinality: u8,
}

/// The inputs of `flatten`, shared by all threads.
struct Inputs<'a> {
    precursors: &'a FlatPrecursors<'a>,
    targets: &'a Targets<'a>,
    patterns: &'a ModificationPatterns,
    types: &'a [FragmentType],
    dense: &'a DenseFragments<'a>,
    constants: &'a MassConstants,
    parameters: FlattenParameters,
}

/// Buffers of one thread.
#[derive(Default)]
struct Scratch {
    mz: Vec<Vec<f32>>,
    masses: Vec<f64>,
    order: Vec<usize>,
    kept: Vec<Kept>,
}

impl Inputs<'_> {
    fn rows(&self, precursor: usize) -> std::ops::Range<usize> {
        let target = self.precursors.source[precursor] as usize;
        self.dense.frag_start_idx[target]..self.dense.frag_stop_idx[target]
    }

    /// Calls `emit` for each precursor of the elution group `group`, in their order, with the kept fragments.
    fn flatten_group(
        &self,
        group: std::ops::Range<usize>,
        scratch: &mut Scratch,
        mut emit: impl FnMut(usize, &[Kept], &[f32]),
    ) -> Result<(), String> {
        let t = self.dense.num_types;
        let members = group.len();
        if scratch.mz.len() < members {
            scratch.mz.resize_with(members, Vec::new);
        }
        for (m, precursor) in group.clone().enumerate() {
            let target = self.precursors.source[precursor] as usize;
            let rows = self.rows(precursor);
            let mz = &mut scratch.mz[m];
            if self.precursors.decoy[precursor] == 0 {
                mz.clear();
                mz.extend_from_slice(&self.dense.mz[rows.start * t..rows.end * t]);
            } else {
                let decoy = self
                    .parameters
                    .decoy_type
                    .decoy(self.targets.sequence(target))?;
                calc_fragment_mz_values(
                    &decoy,
                    self.targets.charge[target],
                    self.patterns,
                    self.targets.modification[target] as usize,
                    self.types,
                    self.constants,
                    &mut scratch.masses,
                    mz,
                )?;
                if mz.len() != rows.len() * t {
                    return Err(format!(
                        "The target {target} has {} fragment rows, expected {}",
                        rows.len(),
                        mz.len() / t
                    ));
                }
            }
        }
        for (m, precursor) in group.clone().enumerate() {
            let rows = self.rows(precursor);
            let num_slots = rows.len() * t;
            let decoy = self.precursors.decoy[precursor];
            for (o, other) in group.clone().enumerate() {
                if self.precursors.decoy[other] == decoy && scratch.mz[o].len() != num_slots {
                    return Err(
                        "All precursors within a group must have the same number of fragments."
                            .to_string(),
                    );
                }
            }
            let intensity = &self.dense.intensity[rows.start * t..rows.end * t];
            let top_k = self.parameters.top_k;
            let in_top_k_from = if top_k >= num_slots {
                None
            } else {
                numba_argsort(intensity, &mut scratch.order);
                Some(num_slots - top_k)
            };
            let mut in_top_k = vec![in_top_k_from.is_none(); num_slots];
            if let Some(from) = in_top_k_from {
                for &slot in &scratch.order[from..] {
                    in_top_k[slot] = true;
                }
            }
            scratch.kept.clear();
            let mz = &scratch.mz[m];
            for slot in 0..num_slots {
                let excluded = intensity[slot] < self.parameters.min_fragment_intensity
                    || mz[slot] == 0.0
                    || !in_top_k[slot];
                if excluded {
                    continue;
                }
                let mut cardinality: u8 = 1;
                for (o, other) in group.clone().enumerate() {
                    if o != m
                        && self.precursors.decoy[other] == decoy
                        && (((mz[slot] - scratch.mz[o][slot]).abs()) as f64) < 0.00001
                    {
                        cardinality = cardinality.wrapping_add(1);
                    }
                }
                scratch.kept.push(Kept { slot, cardinality });
            }
            emit(precursor, &scratch.kept, mz);
        }
        Ok(())
    }
}

/// Raw pointers to the flat fragment columns, for the threads that write disjoint ranges.
struct Output {
    mz: *mut f32,
    intensity: *mut f32,
    cardinality: *mut u8,
    charge: *mut u8,
    loss_type: *mut u8,
    number: *mut u8,
    position: *mut u8,
    fragment_type: *mut u8,
}

// SAFETY: the threads write disjoint ranges of the columns, see `flatten`.
unsafe impl Sync for Output {}

/// Flattens the fragments of `precursors` as alphabase `flatten_fragments` does after alphaDIA
/// `DecoyGenerator`.
///
/// The m/z of a target fragment is that of `dense`, the m/z of a decoy fragment is computed. Targets and
/// their decoys have the same intensities. `precursors` must be sorted by elution group. The fragments of
/// the precursors are stored in the order of their dense rows in alphaDIA `DecoyGenerator`: first the
/// targets, then the decoys, each by the first dense row of their target.
pub fn flatten(
    precursors: &FlatPrecursors,
    targets: &Targets,
    patterns: &ModificationPatterns,
    types: &[FragmentType],
    dense: &DenseFragments,
    constants: &MassConstants,
    parameters: FlattenParameters,
) -> Result<FlatFragments, String> {
    patterns.validate()?;
    targets.validate(patterns)?;
    let n = precursors.source.len();
    if precursors.decoy.len() != n || precursors.elution_group_idx.len() != n {
        return Err("The precursor columns have different lengths".to_string());
    }
    if precursors
        .source
        .iter()
        .any(|&s| s as usize >= targets.len())
    {
        return Err("The target of a precursor does not exist".to_string());
    }
    if types.len() != dense.num_types
        || dense.mz.len() != dense.intensity.len()
        || dense.num_types == 0
        || !dense.mz.len().is_multiple_of(dense.num_types)
    {
        return Err("The dense fragment tables do not match the fragment types".to_string());
    }
    let num_rows = dense.mz.len() / dense.num_types;
    if dense.frag_start_idx.len() != targets.len()
        || dense.frag_stop_idx.len() != targets.len()
        || dense
            .frag_start_idx
            .iter()
            .zip(dense.frag_stop_idx)
            .any(|(&start, &stop)| start > stop || stop > num_rows)
    {
        return Err("The fragment rows of the targets are not in the dense tables".to_string());
    }
    if precursors.elution_group_idx.windows(2).any(|w| w[0] > w[1]) {
        return Err("The precursors are not sorted by elution group".to_string());
    }
    let inputs = Inputs {
        precursors,
        targets,
        patterns,
        types,
        dense,
        constants,
        parameters,
    };

    // Chunks of whole elution groups, for the threads
    const CHUNK: usize = 4096;
    let mut chunks = Vec::new();
    let mut start = 0;
    while start < n {
        let mut stop = (start + CHUNK).min(n);
        while stop < n
            && precursors.elution_group_idx[stop] == precursors.elution_group_idx[stop - 1]
        {
            stop += 1;
        }
        chunks.push(start..stop);
        start = stop;
    }
    let for_each_group = |chunk: &std::ops::Range<usize>,
                          scratch: &mut Scratch,
                          emit: &mut dyn FnMut(usize, &[Kept], &[f32])|
     -> Result<(), String> {
        let mut first = chunk.start;
        for i in chunk.start + 1..=chunk.end {
            if i == chunk.end
                || precursors.elution_group_idx[i] != precursors.elution_group_idx[i - 1]
            {
                inputs.flatten_group(first..i, scratch, &mut *emit)?;
                first = i;
            }
        }
        Ok(())
    };

    // 1. the number of fragments of each precursor
    let counts: Vec<Vec<usize>> = chunks
        .par_iter()
        .map(|chunk| {
            let mut scratch = Scratch::default();
            let mut counts = Vec::with_capacity(chunk.len());
            for_each_group(chunk, &mut scratch, &mut |_, kept, _| {
                counts.push(kept.len())
            })?;
            Ok(counts)
        })
        .collect::<Result<_, String>>()?;
    let counts: Vec<usize> = counts.into_iter().flatten().collect();

    // 2. the position of the fragments of each precursor, in the dense order of alphaDIA
    let mut layout: Vec<usize> = (0..n).collect();
    layout.sort_by_key(|&p| {
        (
            precursors.decoy[p] != 0,
            dense.frag_start_idx[precursors.source[p] as usize],
            p,
        )
    });
    let mut flat_frag_start_idx = vec![0usize; n];
    let mut flat_frag_stop_idx = vec![0usize; n];
    let mut num_fragments = 0;
    for &p in &layout {
        flat_frag_start_idx[p] = num_fragments;
        num_fragments += counts[p];
        flat_frag_stop_idx[p] = num_fragments;
    }
    drop(layout);

    // 3. the fragments
    let mut flat = FlatFragments {
        mz: vec![0.0; num_fragments],
        intensity: vec![0.0; num_fragments],
        cardinality: vec![0; num_fragments],
        charge: vec![0; num_fragments],
        loss_type: vec![0; num_fragments],
        number: vec![0; num_fragments],
        position: vec![0; num_fragments],
        fragment_type: vec![0; num_fragments],
        ..Default::default()
    };
    let output = Output {
        mz: flat.mz.as_mut_ptr(),
        intensity: flat.intensity.as_mut_ptr(),
        cardinality: flat.cardinality.as_mut_ptr(),
        charge: flat.charge.as_mut_ptr(),
        loss_type: flat.loss_type.as_mut_ptr(),
        number: flat.number.as_mut_ptr(),
        position: flat.position.as_mut_ptr(),
        fragment_type: flat.fragment_type.as_mut_ptr(),
    };
    let t = dense.num_types;
    chunks.par_iter().try_for_each(|chunk| {
        let output = &output;
        let mut scratch = Scratch::default();
        let mut result = Ok(());
        for_each_group(chunk, &mut scratch, &mut |precursor, kept, mz| {
            if kept.len() != counts[precursor] {
                result = Err("The fragments of a precursor changed".to_string());
                return;
            }
            let rows = inputs.rows(precursor);
            let row_count = rows.len();
            let start = flat_frag_start_idx[precursor];
            for (j, fragment) in kept.iter().enumerate() {
                let (row, column) = (fragment.slot / t, fragment.slot % t);
                let fragment_type = &types[column];
                let number = match fragment_type.direction_id {
                    1 => row + 1,
                    -1 => row_count - row,
                    _ => 0,
                };
                // SAFETY: `start + j` is in the fragments of `precursor`, which no other precursor writes.
                unsafe {
                    let i = start + j;
                    *output.mz.add(i) = mz[fragment.slot];
                    *output.intensity.add(i) = dense.intensity[(rows.start + row) * t + column];
                    *output.cardinality.add(i) = fragment.cardinality;
                    *output.charge.add(i) = fragment_type.charge;
                    *output.loss_type.add(i) = fragment_type.loss_id;
                    *output.number.add(i) = number as u8;
                    *output.position.add(i) = row as u8;
                    *output.fragment_type.add(i) = fragment_type.series_id;
                }
            }
        })?;
        result
    })?;
    flat.flat_frag_start_idx = flat_frag_start_idx;
    flat.flat_frag_stop_idx = flat_frag_stop_idx;
    Ok(flat)
}
