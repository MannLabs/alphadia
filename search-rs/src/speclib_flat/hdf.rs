//! Reads a flat spectral library from the HDF file that alphabase `SpecLibFlat.save_hdf` writes.
//!
//! `alphabase_core::io::hdf` reads the columns. This module puts them into a `SpecLibFlat`.

use super::{LibraryColumns, SpecLibFlat};
use alphabase_core::io::hdf::HdfFile;
use alphabase_core::spectral_library::{FRAGMENT_GROUP, PRECURSOR_GROUP};
use std::path::Path;

/// Reads the flat spectral library in `path`.
///
/// The library values are the search values. All columns of `LibraryColumns` are required, except the
/// isotope abundances `i_0`, `i_1`, ..., which are read up to the first that is missing, and the library
/// ion mobility `mobility_library`.
pub fn read_flat_hdf(path: &Path) -> Result<SpecLibFlat, String> {
    let file = HdfFile::open(path)?;
    let precursors = file.dataframe(PRECURSOR_GROUP)?;
    let fragments = file.dataframe(FRAGMENT_GROUP)?;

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
    let isotopes = precursors.numbered_columns::<f32>("i_")?;
    let columns = columns.with_isotopes(&isotopes)?;
    SpecLibFlat::new(columns)
        .map_err(|e| format!("The library in '{}' is not valid: {e}", path.display()))
}
