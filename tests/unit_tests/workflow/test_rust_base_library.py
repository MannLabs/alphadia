"""Tests of the search library that alphadia-search-rs builds with decoys from a base library."""

import numpy as np
import pandas as pd
import pytest
from alphabase.spectral_library.base import SpecLibBase

from alphadia.libtransform.decoy import add_decoys, make_decoys
from alphadia.libtransform.flatten import FlattenLibrary, InitFlatColumns
from alphadia.workflow.peptidecentric.rust.base_library import (
    build_rust_library,
    can_build_rust_library,
)
from alphadia.workflow.peptidecentric.rust.library import RustSpectralLibrary

# GLKLLR is the DIA-NN decoy of GAKLKR, so this decoy is removed
SEQUENCES = ["GAKLKR", "GLKLLR", "PEPTCMDEK", "AMCDEFGHIK", "LLLLLLLK", "SSSSTTTTK"]
MODS = [
    "",
    "",
    "Carbamidomethyl@C",
    "Oxidation@M;Carbamidomethyl@C",
    "",
    "Acetyl@Protein_N-term",
]
MOD_SITES = ["", "", "5", "2;3", "", "0"]


def _base_library() -> SpecLibBase:
    """A harmonized base library: each peptide with the charges 2 and 3 in one elution group."""
    rng = np.random.default_rng(0)
    rows = [
        {
            "sequence": sequence,
            "mods": mods,
            "mod_sites": sites,
            "charge": charge,
            "elution_group_idx": peptide,
            "proteins": f"P{peptide % 3}",
            "genes": f"G{peptide % 3}",
        }
        for peptide, (sequence, mods, sites) in enumerate(
            zip(SEQUENCES, MODS, MOD_SITES, strict=True)
        )
        for charge in (2, 3)
    ]
    library = SpecLibBase(["b_z1", "b_z2", "y_z1", "y_z2"])
    precursor_df = pd.DataFrame(rows)
    precursor_df["nAA"] = precursor_df["sequence"].str.len()
    precursor_df["channel"] = 0
    precursor_df["decoy"] = 0
    precursor_df["rt_pred"] = rng.random(len(precursor_df))
    precursor_df["mobility_pred"] = rng.random(len(precursor_df))
    precursor_df["i_0"] = np.float32(0.6)
    precursor_df["i_1"] = np.float32(0.4)
    library._precursor_df = precursor_df
    library.calc_precursor_mz()
    library.calc_fragment_mz_df()
    library._precursor_df["precursor_idx"] = np.arange(len(precursor_df))
    # intensities with equal values, so that the order of equal values decides the top-k selection
    intensity = rng.choice(
        [0.0, 0.005, 0.2, 0.5, 1.0], size=library._fragment_mz_df.shape
    )
    library._fragment_intensity_df = pd.DataFrame(
        intensity.astype(np.float32), columns=library._fragment_mz_df.columns
    )
    return library


def _alphabase_library(
    decoys: pd.DataFrame, top_k: int, library: SpecLibBase
) -> RustSpectralLibrary:
    add_decoys(library, decoys)
    flat = InitFlatColumns()(FlattenLibrary(top_k, 0.01)(library))
    return RustSpectralLibrary.from_speclib(flat)


@pytest.mark.parametrize(
    ("decoy_type", "top_k", "has_decoy_rt"),
    [
        ("diann", 12, False),
        ("diann", 5, False),
        ("pseudo_reverse", 12, False),
        ("diann_inner", 12, False),
        ("proteome_inner_keep_krh_by_length", 12, False),
        ("proteome_inner_keep_krh_by_length", 12, True),
    ],
)
def test_build_rust_library_is_the_library_of_the_alphabase_steps(
    decoy_type, top_k, has_decoy_rt
):
    # Given: the library that the alphabase steps build from the base library
    library = _base_library()
    decoys = make_decoys(library.precursor_df, decoy_type)
    if has_decoy_rt:
        decoys["rt_pred"] = np.linspace(0, 1, len(decoys), dtype=np.float32)
    expected = _alphabase_library(decoys, top_k, library.copy())
    assert can_build_rust_library(library)

    # When: alphadia-search-rs builds it from the same base library
    result = build_rust_library(
        library,
        decoys,
        decoy_type=decoy_type,
        top_k_fragments=top_k,
        min_fragment_intensity=0.01,
    )

    # Then: the precursors, the fragments, the isotopes and the annotations are the same
    for table in ["precursor_table", "fragment_table"]:
        expected_table = getattr(expected.speclib, table)()
        result_table = getattr(result.speclib, table)()
        for column, values in expected_table.items():
            np.testing.assert_array_equal(result_table[column], values, err_msg=column)
            assert result_table[column].dtype == values.dtype
    np.testing.assert_array_equal(
        result.speclib.isotope_table(), expected.speclib.isotope_table()
    )
    # the library has no dense fragment rows after the flattening
    columns = [
        c for c in expected.columns if c not in ("frag_start_idx", "frag_stop_idx")
    ]
    assert result.columns == columns
    pd.testing.assert_frame_equal(
        result.get_precursor_df(columns=columns),
        expected.get_precursor_df(columns=columns),
    )


def test_build_rust_library_removes_decoys_with_a_target_sequence():
    library = _base_library()

    # When
    result = build_rust_library(
        library,
        make_decoys(library.precursor_df, "diann"),
        decoy_type="diann",
        top_k_fragments=12,
        min_fragment_intensity=0.01,
    )

    # Then: the two precursors of GAKLKR have no decoy, because their decoy is the target GLKLLR
    precursors = result.get_precursor_df(columns=["sequence", "decoy"])
    decoys = precursors[precursors["decoy"] == 1]
    assert "GLKLLR" not in set(decoys["sequence"])
    assert len(decoys) == len(SEQUENCES) * 2 - 2


@pytest.mark.parametrize(
    "columns",
    [{"decoy": 1}, {"nAA": 3}, {"nAA": 256}, {"aa_mass_diffs": ""}],
)
def test_can_build_rust_library_is_false_for_unsupported_precursors(columns):
    # Given
    library = _base_library()
    library._precursor_df = library._precursor_df.assign(**columns)

    # When / Then
    assert not can_build_rust_library(library)


def test_can_build_rust_library_is_false_for_modification_losses():
    # Given
    library = _base_library()
    library._fragment_mz_df = library._fragment_mz_df.assign(b_modloss_z1=0.0)

    # When / Then
    assert not can_build_rust_library(library)
