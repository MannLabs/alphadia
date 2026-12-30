"""Tests of the transfer library requantification of the Rust backend."""

from unittest.mock import MagicMock

import numpy as np
import pandas as pd

from alphadia.workflow.peptidecentric.rust.transfer_library_requantification_handler import (
    ALL_FRAGMENTS,
    RustTransferLibraryRequantificationHandler,
    _build_candidate_speclib,
)


def _psm_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "precursor_idx": [7, 3],
            "elution_group_idx": [4, 2],
            "sequence": ["PEPTK", "AGK"],
            "mods": ["", "mTRAQ@K"],
            "mod_sites": ["", "3"],
            "charge": [2, 1],
            "decoy": [0, 1],
            "channel": [0, 0],
            "mz_library": [300.0, 400.0],
            "rt_library": [10.0, 20.0],
            "mobility_library": [0.0, 0.0],
            "flat_frag_start_idx": [100, 200],
            "flat_frag_stop_idx": [112, 212],
        }
    )


def test_candidate_speclib_has_all_fragments_of_the_psms():
    # When
    library = _build_candidate_speclib(_psm_df(), ["b_z1", "b_z2", "y_z1", "y_z2"])

    # Then: charge 1 has no z2 fragments
    precursor_df = library.get_precursor_df()
    n_fragments = (
        precursor_df["flat_frag_stop_idx"] - precursor_df["flat_frag_start_idx"]
    )
    assert precursor_df["precursor_idx"].tolist() == [3, 7]
    assert precursor_df["nAA"].tolist() == [3, 5]
    assert n_fragments.tolist() == [4, 16]
    assert library.num_fragments == 20
    np.testing.assert_array_equal(library.speclib.fragment_table()["intensity"], 1.0)


def test_requantify_quantifies_all_fragments_of_the_candidates():
    # Given
    create_extraction_handler = MagicMock()
    quantify_candidates = create_extraction_handler.return_value.quantify_candidates
    quantify_candidates.return_value = (MagicMock(), "fragments")
    candidates = MagicMock(name="candidates")
    handler = RustTransferLibraryRequantificationHandler(
        {"transfer_library": {"fragment_types": ["b", "y"], "max_charge": 2}},
        MagicMock(),
        create_extraction_handler,
    )

    # When
    psm_df = _psm_df()
    result_psm_df, fragment_df = handler.requantify(psm_df, candidates)

    # Then
    assert result_psm_df is psm_df
    assert fragment_df == "fragments"
    assert create_extraction_handler.call_args.args[0].num_fragments == 20
    quantify_candidates.assert_called_once_with(
        candidates, None, top_k_fragments=ALL_FRAGMENTS
    )
