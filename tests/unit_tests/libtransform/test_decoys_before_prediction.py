import pandas as pd
import pytest
from alphabase.spectral_library.base import SpecLibBase

from alphadia.libtransform.decoy import DecoysBeforePrediction


def _gen_library(sequences: list[str]) -> SpecLibBase:
    """Make a library of unpredicted precursors, as a FASTA digest gives them."""
    library = SpecLibBase()
    library._precursor_df = pd.DataFrame(
        {
            "sequence": sequences,
            "mods": "",
            "mod_sites": "",
            "charge": 2,
            "precursor_mz": 500.0,
            "elution_group_idx": range(len(sequences)),
        }
    )
    return library


@pytest.mark.parametrize("decoy_type", ["diann", "diann_inner", "pseudo_reverse"])
def test_decoys_before_prediction_adds_one_decoy_per_target(decoy_type):
    """Test that every target gets a decoy of another sequence in its own elution group."""
    # Given: a library of three targets
    sequences = ["PEPTIDEK", "ELVISLIVESK", "AGHCEWQMKR"]
    library = _gen_library(sequences)

    # When: the decoys are added
    library = DecoysBeforePrediction(decoy_type=decoy_type)(library)

    # Then: the targets are followed by their decoys
    precursor_df = library.precursor_df
    target_df = precursor_df[precursor_df["decoy"] == 0]
    decoy_df = precursor_df[precursor_df["decoy"] == 1]
    assert target_df["sequence"].tolist() == sequences
    assert len(decoy_df) == len(sequences)
    assert (
        decoy_df["elution_group_idx"].tolist()
        == target_df["elution_group_idx"].tolist()
    )
    for target, decoy in zip(sequences, decoy_df["sequence"], strict=True):
        assert decoy != target
        assert len(decoy) == len(target)
    # and the m/z of the target sequence is dropped, the prediction calculates it for every precursor
    assert "precursor_mz" not in precursor_df.columns


def test_decoys_before_prediction_drops_decoys_that_are_target_sequences():
    """Test that a decoy whose sequence is also a target is left out."""
    # Given: two targets that are the pseudo-reverse of each other
    library = _gen_library(["ABCDEK", "EDCBAK"])

    # When: pseudo-reversed decoys are added
    library = DecoysBeforePrediction(decoy_type="pseudo_reverse")(library)

    # Then: no decoy remains
    assert (library.precursor_df["decoy"] == 0).all()
    assert len(library.precursor_df) == 2


def test_decoys_before_prediction_skips_a_library_with_decoys():
    """Test that a library that already has decoys is returned as it is."""
    # Given: a library with a decoy
    library = _gen_library(["PEPTIDEK", "PEPTLDAK"])
    library._precursor_df["decoy"] = [0, 1]

    # When
    library = DecoysBeforePrediction()(library)

    # Then
    assert len(library.precursor_df) == 2
    assert "precursor_mz" in library.precursor_df.columns


def test_decoys_before_prediction_rejects_an_unknown_decoy_type():
    with pytest.raises(ValueError, match="Unknown decoy_type"):
        DecoysBeforePrediction(decoy_type="unknown")
