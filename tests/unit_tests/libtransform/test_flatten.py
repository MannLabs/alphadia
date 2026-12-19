from types import SimpleNamespace

import numpy as np
import pandas as pd
from alphabase.peptide import fragment
from alphabase.spectral_library.base import SpecLibBase
from alphabase.spectral_library.flat import SpecLibFlat

from alphadia.libtransform.flatten import FlattenLibrary, store_rows_contiguously


def _column_major(values: np.ndarray, columns: list[str]) -> pd.DataFrame:
    """A table stored column by column, as `pd.concat` stores the tables of the decoy step."""
    table = pd.DataFrame(np.asfortranarray(values), columns=columns, copy=False)
    assert not table.to_numpy().flags.c_contiguous
    return table


def _base_library() -> SpecLibBase:
    """A base library of two elution groups with column-major dense tables. The first group has two targets."""
    rng = np.random.default_rng(1)
    frag_types = ["b_z1", "b_z2", "y_z1", "y_z2"]
    library = SpecLibBase(charged_frag_types=frag_types)
    library._precursor_df = pd.DataFrame(
        {
            "elution_group_idx": [0, 0, 1, 1],
            "decoy": [0, 0, 0, 1],
            "charge": [2, 2, 3, 3],
            "nAA": [6, 6, 8, 8],
            "frag_start_idx": [0, 5, 10, 17],
            "frag_stop_idx": [5, 10, 17, 24],
        }
    )
    mz = rng.uniform(100, 1000, (24, 4)).astype(np.float32)
    # the two targets of the first elution group share their m/z values, so their cardinality is 2
    mz[5:10] = mz[0:5]
    library._fragment_mz_df = _column_major(mz, frag_types)
    library._fragment_intensity_df = _column_major(
        rng.uniform(0, 1, (24, 4)).astype(np.float32), frag_types
    )
    return library


def test_store_rows_contiguously_keeps_the_values_and_skips_mixed_tables():
    # Given: a column-major table and a table with two dtypes
    single_dtype = _column_major(
        np.arange(12, dtype=np.float32).reshape(4, 3), list("abc")
    )
    single_dtype.index = pd.RangeIndex(10, 14)
    mixed = pd.DataFrame({"a": [1, 2], "b": [1.5, 2.5]})
    library = SimpleNamespace(single_dtype=single_dtype.copy(), mixed=mixed)

    # When: the tables are stored row by row
    store_rows_contiguously(library, ["single_dtype", "mixed"])

    # Then: the single-dtype table is row-major with the same values, and the mixed table is unchanged
    assert library.single_dtype.to_numpy().flags.c_contiguous
    pd.testing.assert_frame_equal(library.single_dtype, single_dtype)
    assert library.mixed is mixed


def test_flatten_library_gives_the_flat_library_of_alphabase():
    # Given: two copies of a base library with column-major dense tables
    library = _base_library()
    reference = _base_library()

    # When: one copy is flattened by `FlattenLibrary`, the other by alphabase alone
    flat = FlattenLibrary(top_k_fragments=6, min_fragment_intensity=0.1)(library)
    cardinality = fragment.calc_fragment_cardinality(
        reference.precursor_df, reference._fragment_mz_df
    )
    expected = SpecLibFlat(min_fragment_intensity=0.1, keep_top_k_fragments=6)
    expected.parse_base_library(reference, custom_df={"cardinality": cardinality})

    # Then: both flat libraries are equal, and the dense tables of the library are row-major
    pd.testing.assert_frame_equal(flat.fragment_df, expected.fragment_df)
    pd.testing.assert_frame_equal(flat.precursor_df, expected.precursor_df)
    assert (flat.fragment_df["cardinality"] > 1).any()
    assert library.fragment_mz_df.to_numpy().flags.c_contiguous
    assert library.fragment_intensity_df.to_numpy().flags.c_contiguous
