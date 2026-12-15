"""Tests for the Rust isotope distribution of the precursors of a library."""

import numpy as np
import pandas as pd
import pytest
from alphabase.peptide.precursor import (
    calc_precursor_isotope_intensity as alphabase_calc_precursor_isotope_intensity,
)

from alphadia.libtransform.precursor_isotope import calc_precursor_isotope_intensity

MAX_ISOTOPE = 6
ISOTOPE_COLUMNS = [f"i_{index}" for index in range(MAX_ISOTOPE)]


def _precursor_df(sequences: list[str], mods: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "sequence": sequences,
            "mods": mods,
            "nAA": [len(sequence) for sequence in sequences],
            "precursor_mz": 500.0,
        }
    )


def test_isotope_intensities_of_an_unmodified_peptide_match_alphabase():
    # Given: a precursor dataframe with unmodified peptides
    precursor_df = _precursor_df(["PEPTIDEK", "ELVISLIVESK"], ["", ""])

    # When: the isotope intensities are calculated with both backends
    from_alphabase = alphabase_calc_precursor_isotope_intensity(
        precursor_df.copy(), max_isotope=MAX_ISOTOPE
    )
    from_rust = calc_precursor_isotope_intensity(
        precursor_df.copy(), max_isotope=MAX_ISOTOPE
    )

    # Then: both backends give the same intensities and the same monoisotopic position
    np.testing.assert_allclose(
        from_rust[ISOTOPE_COLUMNS].to_numpy(),
        from_alphabase[ISOTOPE_COLUMNS].to_numpy(),
        atol=1e-6,
    )
    np.testing.assert_array_equal(
        from_rust["mono_isotope_idx"].to_numpy(),
        from_alphabase["mono_isotope_idx"].to_numpy(),
    )


def test_isotope_intensities_of_a_modified_peptide_match_alphabase():
    # Given: precursors that carry modifications, one of them at two sites
    precursor_df = _precursor_df(
        ["PEPTIDEKMK", "CPEPTIDEK"],
        ["GG@K;Oxidation@M", "Carbamidomethyl@C"],
    )

    # When: the isotope intensities are calculated with both backends
    from_alphabase = alphabase_calc_precursor_isotope_intensity(
        precursor_df.copy(), max_isotope=MAX_ISOTOPE
    )
    from_rust = calc_precursor_isotope_intensity(
        precursor_df.copy(), max_isotope=MAX_ISOTOPE
    )

    # Then: the modifications change the intensities in the same way in both backends
    np.testing.assert_allclose(
        from_rust[ISOTOPE_COLUMNS].to_numpy(),
        from_alphabase[ISOTOPE_COLUMNS].to_numpy(),
        atol=1e-6,
    )


@pytest.mark.parametrize("normalize", ["sum", "mono"])
def test_intensities_are_normalized_as_requested(normalize: str):
    # Given: a precursor dataframe
    precursor_df = _precursor_df(["PEPTIDEK"], [""])

    # When: the isotope intensities are calculated with the given normalization
    result = calc_precursor_isotope_intensity(
        precursor_df, max_isotope=MAX_ISOTOPE, normalize=normalize
    )

    # Then: the sum of the peaks, or the monoisotopic peak, is one
    intensities = result[ISOTOPE_COLUMNS].to_numpy()[0]
    if normalize == "sum":
        assert intensities.sum() == pytest.approx(1.0, abs=1e-6)
    else:
        assert intensities[result["mono_isotope_idx"][0]] == pytest.approx(
            1.0, abs=1e-6
        )


def test_peptide_without_an_isotope_distribution_gets_zero_intensities():
    # Given: a peptide with a non-canonical amino acid, which stands for a mass that no search can identify
    precursor_df = _precursor_df(["PEPTIDEXK"], [""])

    # When: the isotope intensities are calculated
    result = calc_precursor_isotope_intensity(precursor_df, max_isotope=MAX_ISOTOPE)

    # Then: the intensities are zero, and not the NaN of alphaBase, which would spread through the search
    np.testing.assert_array_equal(
        result[ISOTOPE_COLUMNS].to_numpy()[0], np.zeros(MAX_ISOTOPE, dtype=np.float32)
    )
