import numpy as np
import pandas as pd
from alphadia_search_rs import DIAData

from alphadia.fragcomp.fragcomp import compete_for_fragments
from alphadia.fragcomp.utils import candidate_hash

SECONDS_PER_MINUTE = 60.0


def _dia_data(windows: list[list[float]], spectrum_seconds: float = 1.0) -> DIAData:
    """DIA data with these isolation windows, two cycles, a spectrum every `spectrum_seconds` and no peaks.

    `DIAData.from_alpharaw` takes the spectrum RT in minutes.
    """
    cycle = np.array([[[window] for window in windows]], dtype=np.float32)
    n_spectra = 2 * len(windows)
    return DIAData.from_alpharaw(
        {
            "rt": np.arange(n_spectra, dtype=np.float32)
            * spectrum_seconds
            / SECONDS_PER_MINUTE,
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
    dia_data = _dia_data([[90, 110], [190, 210]])

    psm_df = pd.DataFrame(
        {
            "precursor_idx": np.arange(6, dtype=np.uint32),
            "rt_observed": np.array([10.0, 20.0, 20.0, 10.0, 10.0, 20]),
            "mz_observed": np.array([100, 100, 100, 200, 200, 200]),
            "charge": np.full(6, 2, dtype=np.uint8),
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
                "charge": np.full(4, 2, dtype=np.uint8),
                "proba": np.array([0.1, 0.2, 0.4, 0.6]),
                "rank": np.array([0, 0, 0, 0], dtype=np.uint8),
                "_candidate_idx": np.array([0, 1, 3, 5], dtype=np.uint64),
            }
        ),
    )


def test_fragment_competition_across_a_window_overlap_and_one_cycle():
    # Given: windows 90 to 110 and 105 to 130 m/z with a cycle of 4 s, and two PSMs that share their fragments: one
    # only in the first window, one in the overlap, 4 s apart
    dia_data = _dia_data([[90, 110], [105, 130]], spectrum_seconds=2.0)
    psm_df = pd.DataFrame(
        {
            "precursor_idx": np.arange(2, dtype=np.uint32),
            "rt_observed": np.array([10.0, 14.0]),
            "mz_observed": np.array([100.0, 107.0]),
            "charge": np.full(2, 2, dtype=np.uint8),
            "proba": np.array([0.1, 0.2]),
            "rank": np.zeros(2, dtype=np.uint8),
        }
    )
    frag_df = pd.DataFrame(
        {
            "precursor_idx": np.repeat(np.arange(2, dtype=np.uint32), 10),
            "mz_observed": np.tile(np.arange(100, 110), 2),
            "rank": np.zeros(20, dtype=np.uint8),
        }
    )

    # When: the PSMs compete for their fragments
    psm_df = compete_for_fragments(psm_df, frag_df, dia_data)

    # Then: they share the first window and are one cycle apart, so the PSM with the lower proba keeps the fragments
    assert psm_df["precursor_idx"].tolist() == [0]


def test_candidate_hash():
    """Test the candidate_hash function to ensure it generates correct hashes."""
    # last element required 64 bit representation
    precursor_idx = np.array([1, 2, 1000000])
    rank = np.array([0, 1, 2])

    # Test the candidate_hash function
    hash_values = candidate_hash(precursor_idx, rank)

    assert all(hash_values == np.array([1, 4294967298, 8590934592]))
    assert hash_values.dtype == np.uint64
