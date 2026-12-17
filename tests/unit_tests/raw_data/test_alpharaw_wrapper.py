import numpy as np
import pandas as pd
import pytest

from alphadia.raw_data.alpharaw_wrapper import AlphaRaw

N_WINDOWS = 20
WINDOW_WIDTH = 20.0
FIRST_WINDOW_MZ = 400.0
N_SCANS = 3000


def _preprocessed(ms1_positions: np.ndarray, *, preprocess: bool) -> AlphaRaw:
    """AlphaRaw of a scan table with MS1 scans at `ms1_positions` and the MS2 windows cycling in between."""
    is_ms1 = np.isin(np.arange(N_SCANS), ms1_positions)
    lower = FIRST_WINDOW_MZ + ((np.cumsum(~is_ms1) - 1) % N_WINDOWS) * WINDOW_WIDTH
    raw = AlphaRaw.__new__(AlphaRaw)
    raw._preprocess = preprocess
    raw.has_ms1 = True
    raw.cycle = None
    raw.rt_values = None
    raw.spectrum_df = pd.DataFrame(
        {
            "ms_level": np.where(is_ms1, 1, 2),
            "precursor_mz": np.where(is_ms1, -1.0, lower + WINDOW_WIDTH / 2),
            "isolation_lower_mz": np.where(is_ms1, -1.0, lower),
            "isolation_upper_mz": np.where(is_ms1, -1.0, lower + WINDOW_WIDTH),
            "rt": np.arange(N_SCANS) / 1000,
            "peak_start_idx": np.arange(N_SCANS),
            "peak_stop_idx": np.arange(N_SCANS) + 1,
        }
    )
    raw.peak_df = pd.DataFrame({"mz": np.ones(N_SCANS), "intensity": np.ones(N_SCANS)})
    raw._preprocess_raw_data()
    return raw


MS1_POSITIONS = pytest.mark.parametrize(
    "ms1_positions",
    [
        np.arange(0, N_SCANS, N_WINDOWS + 1),
        # MS1 on its own clock: the scan sequence repeats only every 280 scans
        np.arange(0, N_SCANS, 14),
        np.cumsum(np.tile([14, 15], N_SCANS // 29)),
    ],
    ids=["one MS1 scan per MS2 cycle", "MS1 every 14 scans", "irregular MS1"],
)


@MS1_POSITIONS
def test_preprocess_drops_the_ms1_scans_and_determines_the_ms2_cycle(ms1_positions):
    # given / when
    raw = _preprocessed(ms1_positions, preprocess=True)

    # then
    assert raw.cycle.shape == (1, N_WINDOWS, 1, 2)
    assert not raw.has_ms1
    assert (raw.spectrum_df["ms_level"] == 2).all()
    assert raw.spectrum_df["isolation_lower_mz"].iloc[0] == FIRST_WINDOW_MZ
    assert len(raw.rt_values) == len(raw.spectrum_df)


@MS1_POSITIONS
def test_without_preprocess_the_spectra_stay_as_alpharaw_reads_them(ms1_positions):
    # given / when
    raw = _preprocessed(ms1_positions, preprocess=False)

    # then: all scans, MS1 included, and no cycle
    assert len(raw.spectrum_df) == N_SCANS
    assert (raw.spectrum_df["ms_level"] == 1).sum() == len(ms1_positions)
    assert raw.cycle is None
    assert raw.rt_values is None
