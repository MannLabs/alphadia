//! Reads the HDF files that alphabase writes.
//!
//! Mirrors the reading part of `alphabase.io.hdf.HDF_File`. The file holds one group per
//! dataframe and one dataset per column. alphabase compresses the datasets with LZF and shuffle.
//! A column is converted to the type that the caller asks for, as the HDF5 C library does: a
//! value outside the range of the type is clamped.
//!
//! `hdf5-pure` reads the file in Rust, so the build needs no HDF5 C library.

use hdf5_pure::{File, Group};
use std::path::{Path, PathBuf};

pub use hdf5_pure::H5Element;

/// An open HDF file that alphabase wrote.
pub struct HdfFile {
    file: File,
    path: PathBuf,
}

impl HdfFile {
    /// Opens the file in `path`.
    pub fn open(path: &Path) -> Result<Self, String> {
        let file =
            File::open(path).map_err(|e| format!("Could not open '{}': {e}", path.display()))?;
        Ok(Self {
            file,
            path: path.to_path_buf(),
        })
    }

    /// Returns the dataframe in the group `name`.
    pub fn dataframe(&self, name: &'static str) -> Result<Dataframe, String> {
        self.file
            .group(name)
            .map(|group| Dataframe { group, path: name })
            .map_err(|e| format!("Group '{name}' not found in '{}': {e}", self.path.display()))
    }

    /// The path of the file.
    pub fn path(&self) -> &Path {
        &self.path
    }
}

/// A dataframe group of the file and its path, for the error messages.
pub struct Dataframe {
    group: Group,
    path: &'static str,
}

impl Dataframe {
    /// Reads the column `name` and converts it to `T`.
    pub fn column<T: H5Element>(&self, name: &str) -> Result<Vec<T>, String> {
        let dataset = self
            .group
            .dataset(name)
            .map_err(|e| format!("Column '{name}' not found in '{}': {e}", self.path))?;
        dataset
            .read::<T>()
            .map_err(|e| format!("Could not read column '{name}' of '{}': {e}", self.path))
    }

    /// Returns `true` if the group holds a dataset `name`.
    pub fn has_column(&self, name: &str) -> Result<bool, String> {
        let names = self
            .group
            .datasets()
            .map_err(|e| format!("Could not list the columns of '{}': {e}", self.path))?;
        Ok(names.iter().any(|column| column == name))
    }

    /// Reads an index column. Returns `Err` if a value is negative.
    pub fn index_column(&self, name: &str) -> Result<Vec<usize>, String> {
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

    /// Reads the columns `{prefix}0`, `{prefix}1`, ... up to the first that is missing.
    ///
    /// alphabase stores a 2-dimensional property, for example the isotope abundances `i_0`,
    /// `i_1`, ..., as one column per index.
    pub fn numbered_columns<T: H5Element>(&self, prefix: &str) -> Result<Vec<Vec<T>>, String> {
        let mut columns = Vec::new();
        while self.has_column(&format!("{prefix}{}", columns.len()))? {
            columns.push(self.column(&format!("{prefix}{}", columns.len()))?);
        }
        Ok(columns)
    }
}
