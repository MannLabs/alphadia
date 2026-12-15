//! The library columns in the compact form that a `SpecLibFlat` holds.

use super::LibraryColumns;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

/// Multiply-shift hash of a `u64` key. The keys are packed annotations, which `SipHash` hashes much slower.
#[derive(Default)]
struct PackedAnnotationHasher(u64);

impl Hasher for PackedAnnotationHasher {
    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.write_u64(self.0 ^ byte as u64);
        }
    }

    fn write_u64(&mut self, value: u64) {
        self.0 = value.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }

    fn finish(&self) -> u64 {
        self.0 ^ (self.0 >> 32)
    }
}

/// The annotation of a library fragment. A library has few distinct annotations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FragmentAnnotation {
    pub cardinality: u8,
    pub charge: u8,
    pub loss_type: u8,
    pub number: u8,
    pub position: u8,
    pub fragment_type: u8,
}

impl FragmentAnnotation {
    /// The six fields in one `u64`, a distinct value for each distinct annotation.
    fn packed(&self) -> u64 {
        u64::from_le_bytes([
            self.cardinality,
            self.charge,
            self.loss_type,
            self.number,
            self.position,
            self.fragment_type,
            0,
            0,
        ])
    }
}

/// For each fragment, the position of its annotation in the table of distinct annotations.
///
/// The positions are `u16` if the table has at most 65536 annotations, else `u32`.
#[derive(Debug, PartialEq)]
enum AnnotationCodes {
    U16(Vec<u16>),
    U32(Vec<u32>),
}

impl AnnotationCodes {
    #[inline]
    fn get(&self, i: usize) -> usize {
        match self {
            Self::U16(codes) => codes[i] as usize,
            Self::U32(codes) => codes[i] as usize,
        }
    }
}

/// The fragment annotations, as a table of the distinct annotations and a code per fragment.
///
/// A fragment needs 2 bytes instead of the 6 bytes of the annotation columns.
#[derive(Debug, PartialEq)]
pub(crate) struct FragmentAnnotations {
    table: Vec<FragmentAnnotation>,
    codes: AnnotationCodes,
}

impl FragmentAnnotations {
    fn new(columns: &LibraryColumns) -> Self {
        let num_fragments = columns.fragment_mz_library.len();
        let mut table = Vec::new();
        let mut code_of: HashMap<u64, u32, BuildHasherDefault<PackedAnnotationHasher>> =
            HashMap::default();
        let codes: Vec<u32> = (0..num_fragments)
            .map(|i| {
                let annotation = FragmentAnnotation {
                    cardinality: columns.fragment_cardinality[i],
                    charge: columns.fragment_charge[i],
                    loss_type: columns.fragment_loss_type[i],
                    number: columns.fragment_number[i],
                    position: columns.fragment_position[i],
                    fragment_type: columns.fragment_type[i],
                };
                *code_of.entry(annotation.packed()).or_insert_with(|| {
                    table.push(annotation);
                    (table.len() - 1) as u32
                })
            })
            .collect();
        let codes = if table.len() <= u16::MAX as usize + 1 {
            AnnotationCodes::U16(codes.into_iter().map(|code| code as u16).collect())
        } else {
            AnnotationCodes::U32(codes)
        };
        Self { table, codes }
    }

    /// The annotation of fragment `i`.
    #[inline]
    pub fn get(&self, i: usize) -> &FragmentAnnotation {
        &self.table[self.codes.get(i)]
    }
}

/// The library columns of `LibraryColumns`, sorted by `precursor_idx`, in a compact form.
///
/// The index columns are `u32` and the fragment annotations are coded, see `FragmentAnnotations`.
#[derive(Debug, PartialEq)]
pub(crate) struct LibraryData {
    pub precursor_idx: Vec<u32>,
    pub precursor_mz_library: Vec<f32>,
    pub precursor_rt_library: Vec<f32>,
    pub precursor_naa: Vec<u8>,
    pub precursor_charge: Vec<u8>,
    pub precursor_decoy: Vec<u8>,
    pub precursor_elution_group_idx: Vec<u32>,
    pub precursor_channel: Vec<i64>,
    pub flat_frag_start_idx: Vec<u32>,
    pub flat_frag_stop_idx: Vec<u32>,
    pub fragment_mz_library: Vec<f32>,
    pub fragment_intensity: Vec<f32>,
    pub fragment_annotations: FragmentAnnotations,
    pub precursor_isotope_intensity: Vec<f32>,
    pub num_isotopes: usize,
    pub precursor_mobility_library: Vec<f32>,
}

/// Returns `values` as `u32`, or `Err` if a value is larger than `u32::MAX`.
fn to_u32(name: &str, values: &[usize]) -> Result<Vec<u32>, String> {
    values
        .iter()
        .map(|&value| {
            u32::try_from(value).map_err(|_| {
                format!("The precursor column '{name}' has the value {value}, the largest supported value is {}", u32::MAX)
            })
        })
        .collect()
}

impl LibraryData {
    /// The compact form of `columns`, whose precursors must be sorted by `precursor_idx`.
    ///
    /// Returns `Err` if a value of `precursor_idx`, `elution_group_idx`, `flat_frag_start_idx` or
    /// `flat_frag_stop_idx` is larger than `u32::MAX`.
    pub fn new(columns: LibraryColumns) -> Result<Self, String> {
        let fragment_annotations = FragmentAnnotations::new(&columns);
        Ok(Self {
            precursor_idx: to_u32("precursor_idx", &columns.precursor_idx)?,
            precursor_elution_group_idx: to_u32(
                "elution_group_idx",
                &columns.precursor_elution_group_idx,
            )?,
            flat_frag_start_idx: to_u32("flat_frag_start_idx", &columns.flat_frag_start_idx)?,
            flat_frag_stop_idx: to_u32("flat_frag_stop_idx", &columns.flat_frag_stop_idx)?,
            precursor_mz_library: columns.precursor_mz_library,
            precursor_rt_library: columns.precursor_rt_library,
            precursor_naa: columns.precursor_naa,
            precursor_charge: columns.precursor_charge,
            precursor_decoy: columns.precursor_decoy,
            precursor_channel: columns.precursor_channel,
            fragment_mz_library: columns.fragment_mz_library,
            fragment_intensity: columns.fragment_intensity,
            fragment_annotations,
            precursor_isotope_intensity: columns.precursor_isotope_intensity,
            num_isotopes: columns.num_isotopes,
            precursor_mobility_library: columns.precursor_mobility_library,
        })
    }

    /// The fragment positions of the precursor at position `row`.
    #[inline]
    pub fn fragment_range(&self, row: usize) -> std::ops::Range<usize> {
        self.flat_frag_start_idx[row] as usize..self.flat_frag_stop_idx[row] as usize
    }

    /// The fragment annotation column `field` of the fragments `range`.
    pub fn annotation_column(
        &self,
        range: std::ops::Range<usize>,
        field: impl Fn(&FragmentAnnotation) -> u8,
    ) -> Vec<u8> {
        range
            .map(|i| field(self.fragment_annotations.get(i)))
            .collect()
    }

    /// `values[i]` as `usize` for each position `i` in `rows`.
    pub fn gather_usize(rows: &[u32], values: &[u32]) -> Vec<usize> {
        rows.iter().map(|&r| values[r as usize] as usize).collect()
    }
}

/// Returns `values[i]` for each position `i` in `rows`.
pub(crate) fn gather_rows<T: Copy>(rows: &[u32], values: &[T]) -> Vec<T> {
    rows.iter().map(|&r| values[r as usize]).collect()
}

#[cfg(test)]
mod tests;
