import numpy as np
import pandas as pd
import pytest
from alphadia_search_rs import DIAData

from alphadia.fragcomp.fragcomp import compete_for_fragments
from alphadia.fragcomp.utils import candidate_hash


def _dia_data_with_two_windows() -> DIAData:
    """DIA data with the isolation windows 90 to 110 and 190 to 210 m/z, two cycles and no peaks."""
    cycle = np.array([[[[90, 110]], [[190, 210]]]], dtype=np.float32)
    n_spectra = 4
    return DIAData.from_alpharaw(
        {
            "rt": np.arange(n_spectra, dtype=np.float32),
            "isolation_lower_mz": np.tile(cycle[0, :, 0, 0], 2),
            "isolation_upper_mz": np.tile(cycle[0, :, 0, 1], 2),
            "peak_start_idx": np.zeros(n_spectra, dtype=np.int64),
            "peak_stop_idx": np.zeros(n_spectra, dtype=np.int64),
        },
        {
            "mz": np.zeros(0, dtype=np.float32),
            "intensity": np.zeros(0, dtype=np.float32),
        },
        cycle,
    )


def test_fragment_competition():
    # Given: six PSMs that share their fragments, three in each isolation window, at two RTs
    dia_data = _dia_data_with_two_windows()

    psm_df = pd.DataFrame(
        {
            "precursor_idx": np.arange(6, dtype=np.uint32),
            "rt_observed": np.array([10.0, 20.0, 20.0, 10.0, 10.0, 20]),
            "mz_observed": np.array([100, 100, 100, 200, 200, 200]),
            "proba": np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6]),
            "rank": np.zeros(6, dtype=np.uint8),
        }
    )

    frag_df = pd.DataFrame(
        {
            "precursor_idx": np.repeat(np.arange(6, dtype=np.uint32), 10),
            "mz_observed": np.tile(np.arange(100, 110), 6),
            "rank": np.zeros(60, dtype=np.uint8),
        }
    )

    # When: the PSMs compete for their fragments
    psm_df = compete_for_fragments(psm_df, frag_df, dia_data)

    # Then: in each window and at each RT, only the PSM with the lowest proba keeps its fragments
    pd.testing.assert_frame_equal(
        psm_df.reset_index(drop=True),
        pd.DataFrame(
            {
                "precursor_idx": np.array([0, 1, 3, 5], dtype=np.uint32),
                "rt_observed": np.array([10.0, 20.0, 10.0, 20]),
                "mz_observed": np.array([100, 100, 200, 200]),
                "proba": np.array([0.1, 0.2, 0.4, 0.6]),
                "rank": np.array([0, 0, 0, 0], dtype=np.uint8),
                "_candidate_idx": np.array([0, 1, 3, 5], dtype=np.uint64),
            }
        ),
    )


@pytest.mark.parametrize(
    ("tie_ratio", "sequences", "expected_precursor_idx"),
    [
        # no near-tie rule: the best PSM wins
        (1.0, None, [0]),
        # the second PSM is within 5 times of the winner: the winner is removed as well
        (5.0, None, []),
        (5.0, ["PEPTIDEA", "PEPTIDEB", "PEPTIDEC"], []),
        # the second PSM has the sequence of the winner and the third is not within 5 times: the winner stays
        (5.0, ["PEPTIDEA", "PEPTIDEA", "PEPTIDEC"], [0]),
        # a PSM with another sequence within 5 times of the winner still removes it
        (50.0, ["PEPTIDEA", "PEPTIDEA", "PEPTIDEC"], []),
    ],
)
def test_fragment_competition_near_tie(tie_ratio, sequences, expected_precursor_idx):
    # Given: three PSMs that share their fragments at one RT in one isolation window; the best PSM is 2 times
    # better than the second and 10 times better than the third
    psm_df = pd.DataFrame(
        {
            "precursor_idx": np.arange(3, dtype=np.uint32),
            "rt_observed": np.full(3, 10.0),
            "mz_observed": np.full(3, 100.0),
            "proba": np.array([0.01, 0.02, 0.1]),
            "rank": np.zeros(3, dtype=np.uint8),
        }
    )
    frag_df = pd.DataFrame(
        {
            "precursor_idx": np.repeat(np.arange(3, dtype=np.uint32), 10),
            "mz_observed": np.tile(np.arange(100, 110), 3),
            "rank": np.zeros(30, dtype=np.uint8),
        }
    )
    tie_group_of = (
        None
        if sequences is None
        else lambda precursor_idx: pd.factorize(np.array(sequences)[precursor_idx])[0]
    )

    # When: the PSMs compete for their fragments with a near-tie ratio
    psm_df = compete_for_fragments(
        psm_df,
        frag_df,
        _dia_data_with_two_windows(),
        tie_ratio=tie_ratio,
        tie_group_of=tie_group_of,
    )

    # Then: the winner of a near tie is removed as well, unless the close PSM has its sequence
    assert psm_df["precursor_idx"].tolist() == expected_precursor_idx


def test_candidate_hash():
    """Test the candidate_hash function to ensure it generates correct hashes."""
    # last element required 64 bit representation
    precursor_idx = np.array([1, 2, 1000000])
    rank = np.array([0, 1, 2])

    # Test the candidate_hash function
    hash_values = candidate_hash(precursor_idx, rank)

    assert all(hash_values == np.array([1, 4294967298, 8590934592]))
    assert hash_values.dtype == np.uint64
