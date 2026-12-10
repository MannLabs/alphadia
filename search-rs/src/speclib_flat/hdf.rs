//! Reads a flat spectral library from the HDF file that alphabase `SpecLibFlat.save_hdf` writes.
//!
//! The file holds one dataset per column in the groups `PRECURSOR_GROUP` and `FRAGMENT_GROUP`.
//! alphabase compresses the datasets with LZF and shuffle.
//! HDF5 converts the stored numeric types to the types that `SpecLibFlat` uses.

use super::{LibraryColumns, SpecLibFlat};
use hdf5::{File, Group, H5Type};
use std::path::Path;

const PRECURSOR_GROUP: &str = "library/precursor_df";
const FRAGMENT_GROUP: &str = "library/fragment_df";

/// Reads the column `name` of the dataframe group `group` and converts it to `T`.
fn read_column<T: H5Type>(group: &Group, name: &str) -> Result<Vec<T>, String> {
    let dataset = group
        .dataset(name)
        .map_err(|e| format!("Column '{name}' not found in '{}': {e}", group.name()))?;
    dataset
        .read_raw::<T>()
        .map_err(|e| format!("Could not read column '{name}' of '{}': {e}", group.name()))
}

/// Reads an index column. Returns `Err` if a value is negative.
fn read_index_column(group: &Group, name: &str) -> Result<Vec<usize>, String> {
    read_column::<i64>(group, name)?
        .into_iter()
        .map(|value| {
            usize::try_from(value).map_err(|_| {
                format!(
                    "Column '{name}' of '{}' has the negative value {value}",
                    group.name()
                )
            })
        })
        .collect()
}

/// Reads the flat spectral library in `path`.
///
/// The library values are the search values. All columns of `LibraryColumns` are required, except the
/// isotope abundances `i_0`, `i_1`, ..., which are read up to the first that is missing.
pub fn read_flat_hdf(path: &Path) -> Result<SpecLibFlat, String> {
    let file = File::open(path).map_err(|e| format!("Could not open '{}': {e}", path.display()))?;
    let group = |name: &str| {
        file.group(name)
            .map_err(|e| format!("Group '{name}' not found in '{}': {e}", path.display()))
    };
    let precursors = group(PRECURSOR_GROUP)?;
    let fragments = group(FRAGMENT_GROUP)?;

    let columns = LibraryColumns {
        precursor_idx: read_index_column(&precursors, "precursor_idx")?,
        precursor_mz_library: read_column(&precursors, "mz_library")?,
        precursor_rt_library: read_column(&precursors, "rt_library")?,
        precursor_naa: read_column(&precursors, "nAA")?,
        precursor_charge: read_column(&precursors, "charge")?,
        precursor_decoy: read_column(&precursors, "decoy")?,
        precursor_elution_group_idx: read_index_column(&precursors, "elution_group_idx")?,
        precursor_channel: read_column(&precursors, "channel")?,
        flat_frag_start_idx: read_index_column(&precursors, "flat_frag_start_idx")?,
        flat_frag_stop_idx: read_index_column(&precursors, "flat_frag_stop_idx")?,
        fragment_mz_library: read_column(&fragments, "mz_library")?,
        fragment_intensity: read_column(&fragments, "intensity")?,
        fragment_cardinality: read_column(&fragments, "cardinality")?,
        fragment_charge: read_column(&fragments, "charge")?,
        fragment_loss_type: read_column(&fragments, "loss_type")?,
        fragment_number: read_column(&fragments, "number")?,
        fragment_position: read_column(&fragments, "position")?,
        fragment_type: read_column(&fragments, "type")?,
        precursor_isotope_intensity: Vec::new(),
        num_isotopes: 0,
    };
    let mut isotopes: Vec<Vec<f32>> = Vec::new();
    while precursors.link_exists(&format!("i_{}", isotopes.len())) {
        isotopes.push(read_column(&precursors, &format!("i_{}", isotopes.len()))?);
    }
    let columns = columns.with_isotopes(&isotopes)?;
    SpecLibFlat::new(columns)
        .map_err(|e| format!("The library in '{}' is not valid: {e}", path.display()))
}
