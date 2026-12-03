import numpy as np
import pandas as pd
from alphadia_search_rs import DIAData as DiaDataRust

from alphadia.fragcomp.fragcomp import compete_for_fragments
from alphadia.fragcomp.utils import candidate_hash

# two isolation windows, 90-110 and 190-210 m/z, no mobility
_CYCLE = np.array([[[[90, 110]], [[190, 210]]]], dtype=np.float32)


def _dia_data():
    """DIA data with the windows of _CYCLE: one cycle without peaks."""
    no_peaks = np.zeros(0, dtype=np.float32)
    return DiaDataRust.from_alpharaw(
        {
            "rt": np.array([0.0, 0.01], dtype=np.float32),
            "peak_start_idx": np.zeros(2, dtype=np.int64),
            "peak_stop_idx": np.zeros(2, dtype=np.int64),
        },
        {"mz": no_peaks, "intensity": no_peaks},
        _CYCLE,
    )


def test_fragment_competition():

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

    # when
    psm_df = compete_for_fragments(psm_df, frag_df, _dia_data())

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


def test_candidate_hash():
    """Test the candidate_hash function to ensure it generates correct hashes."""
    # last element required 64 bit representation
    precursor_idx = np.array([1, 2, 1000000])
    rank = np.array([0, 1, 2])

    # Test the candidate_hash function
    hash_values = candidate_hash(precursor_idx, rank)

    assert all(hash_values == np.array([1, 4294967298, 8590934592]))
    assert hash_values.dtype == np.uint64
