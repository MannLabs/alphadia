"""Tests of the theoretical fragments, with alphabase as the reference."""

import numpy as np
import pandas as pd
import pytest
from alphabase.peptide.fragment import get_charged_frag_types
from alphabase.spectral_library.base import SpecLibBase

from alphadia.libtransform.fragments import calc_fragment_mz_df

FRAG_TYPES = [
    ["b", "y"],
    ["a", "c", "x", "z", "b_H2O", "y_NH3", "c_lossH", "z_addH"],
    ["b", "y", "b_modloss", "y_modloss"],
]


def _precursor_df() -> pd.DataFrame:
    precursor_df = pd.DataFrame(
        [
            ("PEPTMDEK", "", "", 1),
            ("AMSCDEFGHIK", "mTRAQ@Any_N-term;Oxidation@M;Phospho@S", "0;2;3", 2),
            ("SSTTK", "Phospho@S;Phospho@T;mTRAQ@K", "1;4;5", 3),
            ("ACK", "Acetyl@Protein_N-term;Carbamidomethyl@C", "0;2", 2),
        ],
        columns=["sequence", "mods", "mod_sites", "charge"],
    )
    precursor_df["nAA"] = precursor_df["sequence"].str.len()
    return precursor_df


def _alphabase_library(charged_frag_types: list[str]) -> SpecLibBase:
    library = SpecLibBase(charged_frag_types)
    library._precursor_df = _precursor_df()
    library.calc_fragment_mz_df()
    return library


@pytest.mark.parametrize("frag_types", FRAG_TYPES)
def test_calc_fragment_mz_df_is_that_of_alphabase(frag_types):
    # Given
    charged_frag_types = get_charged_frag_types(frag_types, 2)
    library = _alphabase_library(charged_frag_types)

    # When
    fragment_mz_df = calc_fragment_mz_df(_precursor_df(), charged_frag_types)

    # Then
    for (_, row), start in zip(_precursor_df().iterrows(), [0, 7, 17, 21], strict=True):
        expected = library.precursor_df.query("sequence == @row.sequence").iloc[0]
        np.testing.assert_allclose(
            fragment_mz_df.iloc[start : start + row["nAA"] - 1],
            library.fragment_mz_df.iloc[
                expected["frag_start_idx"] : expected["frag_stop_idx"]
            ],
            rtol=1e-6,
        )
