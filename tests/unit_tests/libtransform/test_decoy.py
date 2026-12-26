"""Tests of the decoy sequences of alphadia-search-rs and of the decoys that a library gets from them."""

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from alphabase.spectral_library.base import SpecLibBase
from alphabase.spectral_library.decoy import decoy_lib_provider

from alphadia.constants.keys import DecoyType
from alphadia.libtransform.decoy import add_decoys, make_decoys

ALPHABASE_DECOY_TYPES = [
    DecoyType.DIANN,
    DecoyType.DIANN_INNER,
    DecoyType.PSEUDO_REVERSE,
]


def _target_library() -> SpecLibBase:
    """A target library of random tryptic peptides, a target that is the decoy of another one, and modifications."""
    rng = np.random.default_rng(0)
    residues = list("ACDEFGHIKLMNPQRSTVWY")
    sequences = [
        "".join(rng.choice(residues, size=n - 1)) + rng.choice(["K", "R"])
        for n in rng.integers(7, 31, size=300)
    ]
    sequences += ["GAKLKR", "GLKLLR", "ALLLLLLK"]
    library = SpecLibBase(["b_z1", "b_z2", "y_z1", "y_z2"])
    library._precursor_df = pd.DataFrame(
        {
            "sequence": sequences,
            "mods": "",
            "mod_sites": "",
            "charge": rng.integers(2, 4, size=len(sequences)),
            "elution_group_idx": np.arange(len(sequences)),
            "precursor_idx": np.arange(len(sequences)),
            "decoy": 0,
        }
    )
    library._precursor_df["nAA"] = library._precursor_df["sequence"].str.len()
    has_cysteine = library._precursor_df["sequence"].str.contains("C")
    sites = library._precursor_df["sequence"].str.find("C") + 1
    library._precursor_df.loc[has_cysteine, "mods"] = "Carbamidomethyl@C"
    library._precursor_df.loc[has_cysteine, "mod_sites"] = sites[has_cysteine].astype(
        str
    )
    library.calc_precursor_mz()
    library.calc_fragment_mz_df()
    library._fragment_intensity_df = pd.DataFrame(
        rng.random(library._fragment_mz_df.shape, dtype=np.float32),
        columns=library._fragment_mz_df.columns,
    )
    return library


def _alphabase_decoys(library: SpecLibBase, decoy_type: str) -> pd.DataFrame:
    decoys = decoy_lib_provider.get_decoy_lib(decoy_type, library.copy())
    decoys.decoy_sequence(multiprocessing=False)
    decoys.calc_precursor_mz()
    decoys.remove_unused_fragments()
    decoys.calc_fragment_mz_df()
    return decoys


@pytest.mark.parametrize("decoy_type", ALPHABASE_DECOY_TYPES)
def test_add_decoys_makes_the_decoys_of_alphabase(decoy_type):
    # Given
    library = _target_library()
    expected = _alphabase_decoys(library, decoy_type)

    # When
    result = library.copy()
    add_decoys(result, make_decoys(library.precursor_df, decoy_type))

    # Then: the decoys, the removed decoys and the m/z are the same
    decoy_df = result.precursor_df[result.precursor_df["decoy"] == 1]
    columns = ["elution_group_idx", "sequence", "mods", "mod_sites", "precursor_mz"]
    pd.testing.assert_frame_equal(
        decoy_df[columns].reset_index(drop=True),
        expected.precursor_df[columns].reset_index(drop=True),
    )
    rows = np.concatenate(
        [
            np.arange(a, b)
            for a, b in zip(decoy_df["frag_start_idx"], decoy_df["frag_stop_idx"])
        ]
    )
    expected_rows = np.concatenate(
        [
            np.arange(a, b)
            for a, b in expected.precursor_df[
                ["frag_start_idx", "frag_stop_idx"]
            ].to_numpy()
        ]
    )
    for table in ["fragment_mz_df", "fragment_intensity_df"]:
        np.testing.assert_array_equal(
            getattr(result, table).to_numpy()[rows],
            getattr(expected, table).to_numpy()[expected_rows],
        )


@patch("alphadia.libtransform.decoy.decoy_rt")
def test_decoys_get_the_predicted_retention_time(mock_decoy_rt):
    # Given: a library with modifications, and the retention time that alphadia-search-rs predicts for each target
    precursor_df = _target_library().precursor_df
    precursor_df["rt_pred"] = 0.5
    precursor_df.loc[:1, "mods"] = ["Acetyl@Protein_N-term;Oxidation@M", "Oxidation@M"]
    predicted = np.arange(len(precursor_df), dtype=np.float32)
    mock_decoy_rt.return_value = predicted

    # When
    decoys = make_decoys(precursor_df, DecoyType.EMPIRICAL, predict_rt=True)

    # Then
    np.testing.assert_array_equal(decoys["rt_pred"], predicted[decoys.index])
    _, _, naa, num_oxidations, num_acetylations, rt = mock_decoy_rt.call_args.args
    np.testing.assert_array_equal(naa, precursor_df["nAA"])
    np.testing.assert_array_equal(num_oxidations[:3], [1, 1, 0])
    np.testing.assert_array_equal(num_acetylations[:3], [1, 0, 0])
    np.testing.assert_array_equal(rt, precursor_df["rt_pred"])


def test_decoys_keep_the_retention_time_of_their_target_without_a_prediction():
    # Given
    library = _target_library()
    library._precursor_df["rt_pred"] = np.linspace(0, 1, len(library.precursor_df))

    # When
    add_decoys(library, make_decoys(library.precursor_df, DecoyType.EMPIRICAL))

    # Then
    groups = library.precursor_df.groupby("elution_group_idx")["rt_pred"]
    assert (groups.nunique() == 1).all()


def test_a_library_with_decoys_gets_no_other_decoys():
    # Given
    library = _target_library()
    add_decoys(library, make_decoys(library.precursor_df, DecoyType.EMPIRICAL))
    expected = library.precursor_df.copy()

    # When
    decoys = make_decoys(library.precursor_df, DecoyType.DIANN)
    add_decoys(library, decoys)

    # Then
    assert decoys.empty
    pd.testing.assert_frame_equal(library.precursor_df, expected)


@pytest.mark.parametrize("predict_rt", [False, True])
@pytest.mark.parametrize(
    ("sequences", "expected"),
    [(["AGK", "PEPTIDEK", "AG" * 150 + "K"], [1]), (["AGK", "GGK"], [])],
)
def test_sequences_of_unsupported_length_get_no_decoy(sequences, expected, predict_rt):
    # Given
    precursor_df = pd.DataFrame(
        {"sequence": sequences, "mods": "", "decoy": 0, "rt_pred": 0.5}
    )
    precursor_df["nAA"] = precursor_df["sequence"].str.len()

    # When
    decoys = make_decoys(precursor_df, DecoyType.DIANN, predict_rt=predict_rt)

    # Then
    assert list(decoys.index) == expected


def test_unknown_decoy_type_raises():
    with pytest.raises(ValueError, match="decoy"):
        make_decoys(_target_library().precursor_df, "reverse")
