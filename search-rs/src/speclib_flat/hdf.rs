//! Reads a flat spectral library from the HDF file that alphabase `SpecLibFlat.save_hdf` writes.
//!
//! The file holds one dataset per column in the groups `PRECURSOR_GROUP` and `FRAGMENT_GROUP`.
//! alphabase compresses the datasets with LZF and shuffle.
//! The reader converts the stored numeric types to the types that `SpecLibFlat` uses, as the HDF5
//! C library does: a value outside the range of the type is clamped.
//!
//! `hdf5-pure` reads the file in Rust, so the build needs no HDF5 C library.

use super::{LibraryColumns, SpecLibFlat};
use hdf5_pure::{File, Group, H5Element};
use std::path::Path;

const PRECURSOR_GROUP: &str = "library/precursor_df";
const FRAGMENT_GROUP: &str = "library/fragment_df";

/// A dataframe group of the file and its path, for the error messages.
struct Dataframe {
    group: Group,
    path: &'static str,
}

impl Dataframe {
    /// Reads the column `name` and converts it to `T`.
    fn column<T: H5Element>(&self, name: &str) -> Result<Vec<T>, String> {
        let dataset = self
            .group
            .dataset(name)
            .map_err(|e| format!("Column '{name}' not found in '{}': {e}", self.path))?;
        dataset
            .read::<T>()
            .map_err(|e| format!("Could not read column '{name}' of '{}': {e}", self.path))
    }

    /// Returns `true` if the group holds a dataset `name`.
    fn has_column(&self, name: &str) -> Result<bool, String> {
        let names = self
            .group
            .datasets()
            .map_err(|e| format!("Could not list the columns of '{}': {e}", self.path))?;
        Ok(names.iter().any(|column| column == name))
    }

    /// Reads an index column. Returns `Err` if a value is negative.
    fn index_column(&self, name: &str) -> Result<Vec<usize>, String> {
        self.column::<i64>(name)?
            .into_iter()
            .map(|value| {
                usize::try_from(value).map_err(|_| {
                    format!(
                        "Column '{name}' of '{}' has the negative value {value}",
                        self.path
                    )
                })
            })
            .collect()
    }
}

/// Reads the flat spectral library in `path`.
///
/// The library values are the search values. All columns of `LibraryColumns` are required, except the
/// isotope abundances `i_0`, `i_1`, ..., which are read up to the first that is missing, and the library
/// ion mobility `mobility_library`.
pub fn read_flat_hdf(path: &Path) -> Result<SpecLibFlat, String> {
    let file = File::open(path).map_err(|e| format!("Could not open '{}': {e}", path.display()))?;
    let dataframe = |name: &'static str| {
        file.group(name)
            .map(|group| Dataframe { group, path: name })
            .map_err(|e| format!("Group '{name}' not found in '{}': {e}", path.display()))
    };
    let precursors = dataframe(PRECURSOR_GROUP)?;
    let fragments = dataframe(FRAGMENT_GROUP)?;

    let columns = LibraryColumns {
        precursor_idx: precursors.index_column("precursor_idx")?,
        precursor_mz_library: precursors.column("mz_library")?,
        precursor_rt_library: precursors.column("rt_library")?,
        precursor_naa: precursors.column("nAA")?,
        precursor_charge: precursors.column("charge")?,
        precursor_decoy: precursors.column("decoy")?,
        precursor_elution_group_idx: precursors.index_column("elution_group_idx")?,
        precursor_channel: precursors.column("channel")?,
        flat_frag_start_idx: precursors.index_column("flat_frag_start_idx")?,
        flat_frag_stop_idx: precursors.index_column("flat_frag_stop_idx")?,
        fragment_mz_library: fragments.column("mz_library")?,
        fragment_intensity: fragments.column("intensity")?,
        fragment_cardinality: fragments.column("cardinality")?,
        fragment_charge: fragments.column("charge")?,
        fragment_loss_type: fragments.column("loss_type")?,
        fragment_number: fragments.column("number")?,
        fragment_position: fragments.column("position")?,
        fragment_type: fragments.column("type")?,
        precursor_isotope_intensity: Vec::new(),
        num_isotopes: 0,
        precursor_mobility_library: if precursors.has_column("mobility_library")? {
            precursors.column("mobility_library")?
        } else {
            Vec::new()
        },
    };
    let mut isotopes: Vec<Vec<f32>> = Vec::new();
    while precursors.has_column(&format!("i_{}", isotopes.len()))? {
        isotopes.push(precursors.column(&format!("i_{}", isotopes.len()))?);
    }
    let columns = columns.with_isotopes(&isotopes)?;
    SpecLibFlat::new(columns)
        .map_err(|e| format!("The library in '{}' is not valid: {e}", path.display()))
}
