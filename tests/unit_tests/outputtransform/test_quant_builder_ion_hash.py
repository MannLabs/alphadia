import numpy as np
import pandas as pd
import pytest

from alphadia.outputtransform.quantification.quant_builder import (
    _ion_hash,
    precursor_idx_from_ion,
    prepare_df,
)

LOSS_TYPE_SHIFT = 56
ISOTOPE_SHIFT = 52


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


def test_ion_hash_of_the_monoisotopic_peak_is_the_hash_without_isotope():
    # Given: fragments of all charges below 16, at their monoisotopic peak
    precursor_idx = _int64([7, 7])
    number = _int64([3, 3])
    type_ = _int64([98, 121])
    charge = _int64([1, 15])
    loss_type = _int64([0, 18])

    # When: the ions are hashed
    ion = _ion_hash(precursor_idx, number, type_, charge, loss_type, _int64([0, 0]))

    # Then: the hash is the one of the fields without the isotope
    expected = (
        precursor_idx
        + (number << 32)
        + (type_ << 40)
        + (charge << 48)
        + (loss_type << 56)
    )
    assert ion.tolist() == expected.tolist()


def test_ion_hash_separates_the_isotope_peaks_of_a_fragment():
    # Given: the M0 and the M+1 peak of the same fragment
    fields = [
        _int64([7, 7]),
        _int64([3, 3]),
        _int64([98, 98]),
        _int64([2, 2]),
        _int64([0, 0]),
    ]

    # When: the peaks are hashed
    ion = _ion_hash(*fields, _int64([0, 1]))

    # Then: the peaks are different ions, and the M+1 ion has the isotope in its own bits
    assert ion[0] != ion[1]
    assert ion[1] - ion[0] == 1 << ISOTOPE_SHIFT


def test_prepare_df_without_isotope_column_hashes_the_monoisotopic_peaks():
    # Given: the same fragments with and without an isotope column of zeros
    fragment_df = pd.DataFrame(
        {
            "precursor_idx": np.array([1, 2], dtype=np.uint64),
            "number": np.array([3, 4], dtype=np.uint8),
            "type": np.array([98, 121], dtype=np.uint8),
            "charge": np.array([1, 2], dtype=np.uint8),
            "loss_type": np.array([0, 0], dtype=np.uint8),
            "intensity": [10.0, 20.0],
        }
    )
    with_isotope_df = fragment_df.assign(isotope=np.array([0, 0], dtype=np.uint8))
    psm_df = pd.DataFrame({"precursor_idx": [1, 2]})

    # When: both are prepared
    without_isotope = prepare_df(fragment_df, psm_df, columns=["intensity"])
    with_isotope = prepare_df(with_isotope_df, psm_df, columns=["intensity"])

    # Then: they get the same ions
    assert without_isotope["ion"].tolist() == with_isotope["ion"].tolist()
