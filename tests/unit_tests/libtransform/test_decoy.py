"""Tests of the decoy sequences of alphadia-search-rs and of `DecoyGenerator`, which uses them."""

import numpy as np
import pandas as pd
import pytest
from alphabase.spectral_library.base import SpecLibBase
from alphabase.spectral_library.decoy import decoy_lib_provider

from alphadia.constants.keys import DecoyType
from alphadia.libtransform.decoy import DecoyGenerator, decoy_sequences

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
def test_decoy_generator_makes_the_decoys_of_alphabase(decoy_type):
    # Given
    library = _target_library()
    expected = _alphabase_decoys(library, decoy_type)

    # When
    result = DecoyGenerator(decoy_type)(library.copy())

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


def test_composition_decoys_keep_length_ends_and_basic_residues():
    # Given
    targets = _target_library().precursor_df["sequence"]

    # When
    decoys, keep = decoy_sequences(targets, DecoyType.PROTEOME_INNER_KEEP_KRH_BY_LENGTH)

    # Then
    for target, decoy in zip(targets[keep], decoys[keep], strict=True):
        assert len(decoy) == len(target)
        changed = [(t, d) for t, d in zip(target, decoy, strict=True) if t != d]
        assert 1 <= len(changed) <= 2  # noqa: PLR2004
        assert not set("CKRHP") & {aa for pair in changed for aa in pair}


def test_decoys_of_a_peptide_are_the_same_for_each_charge():
    # Given: a library whose decoys of one peptide must be the same for each charge
    library = _target_library()
    library._precursor_df = pd.concat(
        [library._precursor_df, library._precursor_df.assign(charge=4)],
        ignore_index=True,
    )

    # When
    decoys, _ = decoy_sequences(
        library.precursor_df["sequence"], DecoyType.PROTEOME_INNER_KEEP_KRH_BY_LENGTH
    )

    # Then
    half = len(decoys) // 2
    np.testing.assert_array_equal(decoys[:half], decoys[half:])
