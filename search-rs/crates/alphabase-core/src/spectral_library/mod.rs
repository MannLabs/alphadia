//! Mirrors `alphabase.spectral_library`.

/// The HDF group of the precursor dataframe, as `SpecLibBase.save_hdf` writes it.
pub const PRECURSOR_GROUP: &str = "library/precursor_df";

/// The HDF group of the fragment dataframe, as `SpecLibBase.save_hdf` writes it.
pub const FRAGMENT_GROUP: &str = "library/fragment_df";
