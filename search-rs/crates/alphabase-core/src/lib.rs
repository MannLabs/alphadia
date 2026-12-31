//! Rust versions of the alphabase functions that the alphaDIA search uses.
//!
//! alphabase (<https://github.com/MannLabs/alphabase>) stays the reference implementation. The
//! rules for this crate:
//!
//! - The module paths follow the alphabase package: `alphabase/io/hdf.py` is in `io::hdf`,
//!   `alphabase/peptide/fragment.py` is in `peptide::fragment`.
//! - Each function copies one alphabase function. Its doc comment names that function and the
//!   alphabase version it was compared with.
//! - Chemistry data, for example amino acid and modification masses, is not stored here. The
//!   caller gives the values that alphabase loaded.
//! - Code that exists only to get results identical to numpy or numba goes in a `compat` module.
//! - The crate does not use pyo3 or numpy. The Python bindings are in `alphadia-search-rs`.

mod compat;
pub mod constants;
pub mod io;
pub mod peptide;
pub mod spectral_library;

#[cfg(test)]
mod test_fixtures;
