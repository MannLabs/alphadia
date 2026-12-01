import numpy as np
import pandas as pd
import pytest

from alphadia.outputtransform.quantification.quant_builder import (
    _ion_hash,
    isotope_from_ion,
    precursor_idx_from_ion,
    prepare_df,
)

LOSS_TYPE_SHIFT = 56


def _int64(values):
    return np.array(values, dtype=np.int64)


def test_ion_hash_rejects_uint64_precursor_idx():
    # a uint64 precursor_idx used to be silently promoted to float64
    with pytest.raises(TypeError, match="No matching definition"):
        _ion_hash(
            np.array([1], dtype=np.uint64),
            _int64([0]),
            _int64([0]),
            _int64([0]),
            _int64([0]),
            _int64([0]),
        )


def test_ion_hash_exact_above_2_53():
    # loss_type sets bit 56, above float64's 53-bit mantissa; the low bits
    # from precursor_idx must survive
    precursor_idx = _int64([1, 2])
    zeros = _int64([0, 0])
    loss_type = _int64([1, 1])

    result = _ion_hash(precursor_idx, zeros, zeros, zeros, loss_type, zeros)

    assert result.dtype == np.int64
    assert result.tolist() == [(1 << LOSS_TYPE_SHIFT) + 1, (1 << LOSS_TYPE_SHIFT) + 2]


def test_prepare_df_ion_column_is_int64_for_uint64_precursor_idx():
    fragment_df = pd.DataFrame(
        {
            "precursor_idx": np.array([1, 2], dtype=np.uint64),
            "number": np.array([0, 0], dtype=np.uint8),
            "type": np.array([0, 0], dtype=np.uint8),
            "charge": np.array([0, 0], dtype=np.uint8),
            "loss_type": np.array([1, 1], dtype=np.uint8),
            "intensity": [10.0, 20.0],
        }
    )
    psm_df = pd.DataFrame({"precursor_idx": [1, 2]})

    result = prepare_df(fragment_df, psm_df, columns=["intensity"])

    assert result["ion"].dtype == np.int64
    assert result["ion"].tolist() == [
        (1 << LOSS_TYPE_SHIFT) + 1,
        (1 << LOSS_TYPE_SHIFT) + 2,
    ]


def test_precursor_idx_from_ion_roundtrip():
    # all upper fields set, precursor_idx up to the 32-bit limit
    precursor_idx = _int64([0, 1, 123456789, 2**32 - 1])
    number = _int64([1, 255, 7, 255])
    type_ = _int64([98, 121, 255, 98])
    charge = _int64([1, 2, 3, 15])
    loss_type = _int64([0, 1, 127, 127])
    isotope = _int64([0, 1, 0, 15])

    ion = _ion_hash(precursor_idx, number, type_, charge, loss_type, isotope)
    result = precursor_idx_from_ion(ion)

    assert result.dtype == np.uint32
    assert result.tolist() == precursor_idx.tolist()
    assert isotope_from_ion(ion).tolist() == isotope.tolist()


def test_prepare_df_gives_the_isotope_peaks_of_a_fragment_different_ions():
    # Given: the monoisotopic row and the M+1 row of one fragment
    fragment_df = pd.DataFrame(
        {
            "precursor_idx": np.array([1, 1], dtype=np.uint32),
            "number": np.array([3, 3], dtype=np.uint8),
            "type": np.array([121, 121], dtype=np.uint8),
            "charge": np.array([1, 1], dtype=np.uint8),
            "loss_type": np.array([0, 0], dtype=np.uint8),
            "isotope": np.array([0, 1], dtype=np.uint8),
            "intensity": [10.0, 5.0],
        }
    )
    psm_df = pd.DataFrame({"precursor_idx": [1]})

    # When: the ion hash is added
    ions = prepare_df(fragment_df, psm_df, columns=["intensity"])["ion"].to_numpy()

    # Then: the rows are different ions, and the hash gives their isotope peaks back
    assert ions[0] != ions[1]
    assert isotope_from_ion(ions).tolist() == [0, 1]


def test_prepare_df_reads_a_table_without_isotope_column_as_monoisotopic():
    # Given: a fragment table with and without the isotope column
    fragment_df = pd.DataFrame(
        {
            "precursor_idx": np.array([1], dtype=np.uint32),
            "number": np.array([3], dtype=np.uint8),
            "type": np.array([121], dtype=np.uint8),
            "charge": np.array([1], dtype=np.uint8),
            "loss_type": np.array([0], dtype=np.uint8),
            "intensity": [10.0],
        }
    )
    monoisotopic_df = fragment_df.assign(isotope=np.array([0], dtype=np.uint8))
    psm_df = pd.DataFrame({"precursor_idx": [1]})

    # When: the ion hash is added to both
    ion_without_column = prepare_df(fragment_df, psm_df, columns=["intensity"])["ion"]
    ion_monoisotopic = prepare_df(monoisotopic_df, psm_df, columns=["intensity"])["ion"]

    # Then: the hashes are the same
    assert ion_without_column.tolist() == ion_monoisotopic.tolist()
