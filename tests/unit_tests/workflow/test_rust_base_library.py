"""Tests of the search library that alphadia-search-rs builds with decoys from a base library."""

import numpy as np
import pandas as pd
import pytest
from alphabase.spectral_library.base import SpecLibBase

from alphadia.libtransform.decoy import DecoyGenerator
from alphadia.libtransform.flatten import FlattenLibrary, InitFlatColumns
from alphadia.workflow.peptidecentric.rust.base_library import (
    build_rust_library,
    unsupported_reason,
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


def _alphabase_library(decoy_type: str, top_k: int) -> RustSpectralLibrary:
    library = DecoyGenerator(decoy_type=decoy_type, mp_process_num=1)(_base_library())
    flat = InitFlatColumns()(FlattenLibrary(top_k, 0.01)(library))
    return RustSpectralLibrary.from_speclib(flat)


@pytest.mark.parametrize(
    ("decoy_type", "top_k"),
    [("diann", 12), ("diann", 5), ("pseudo_reverse", 12), ("diann_inner", 12)],
)
def test_build_rust_library_is_the_library_of_the_alphabase_steps(
    tmp_path, decoy_type, top_k
):
    # Given: the library that the alphabase steps build from the base library
    expected = _alphabase_library(decoy_type, top_k)
    library = _base_library()
    assert unsupported_reason(library, decoy_type) is None

    # When: alphadia-search-rs builds it from the same base library
    result = build_rust_library(
        library,
        decoy_type=decoy_type,
        top_k_fragments=top_k,
        min_fragment_intensity=0.01,
        annotation_path=str(tmp_path / "annotations.parquet"),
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


def test_build_rust_library_removes_decoys_with_a_target_sequence(tmp_path):
    # When
    result = build_rust_library(
        _base_library(),
        decoy_type="diann",
        top_k_fragments=12,
        min_fragment_intensity=0.01,
        annotation_path=str(tmp_path / "annotations.parquet"),
    )

    # Then: the two precursors of GAKLKR have no decoy, because their decoy is the target GLKLLR
    precursors = result.get_precursor_df(columns=["sequence", "decoy"])
    decoys = precursors[precursors["decoy"] == 1]
    assert "GLKLLR" not in set(decoys["sequence"])
    assert len(decoys) == len(SEQUENCES) * 2 - 2


def test_annotations_of_a_subset_and_of_unknown_precursors(tmp_path):
    # Given
    result = build_rust_library(
        _base_library(),
        decoy_type="diann",
        top_k_fragments=12,
        min_fragment_intensity=0.01,
        annotation_path=str(tmp_path / "annotations.parquet"),
    )
    precursors = result.get_precursor_df(columns=["sequence"])

    # When
    values = result._annotations.values(np.array([3, 1000, 0]), ["sequence"])

    # Then: an unknown precursor has a missing value
    assert values["sequence"][0] == precursors["sequence"][3]
    assert pd.isna(values["sequence"][1])
    assert values["sequence"][2] == precursors["sequence"][0]


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (lambda lib: lib._precursor_df.assign(decoy=1), "the library has decoys"),
        (
            lambda lib: lib._precursor_df.drop(columns=["channel"]),
            "the library does not have the columns ['channel']",
        ),
        (
            lambda lib: lib._precursor_df.assign(mods="Unknown@K"),
            "a modification has no mass",
        ),
    ],
)
def test_unsupported_reason_of_a_library_that_alphadia_search_rs_does_not_build(
    change, reason
):
    library = _base_library()
    library._precursor_df = change(library)
    assert unsupported_reason(library, "diann") == reason


def test_unsupported_reason_of_an_unsupported_decoy_type():
    assert unsupported_reason(_base_library(), "unknown") is not None
