import numpy as np
import pandas as pd
import pytest

from alphadia.raw_data.alpharaw_wrapper import AlphaRaw

N_WINDOWS = 20
WINDOW_WIDTH = 20.0
FIRST_WINDOW_MZ = 400.0
N_SCANS = 3000


def _spectrum_df(ms1_positions: np.ndarray) -> pd.DataFrame:
    """A scan table with MS1 scans at the given positions and the 20 MS2 windows cycling in between."""
    is_ms1 = np.zeros(N_SCANS, dtype=bool)
    is_ms1[ms1_positions[ms1_positions < N_SCANS]] = True
    window = np.cumsum(~is_ms1) - 1
    lower = FIRST_WINDOW_MZ + (window % N_WINDOWS) * WINDOW_WIDTH
    return pd.DataFrame(
        {
            "spec_idx": np.arange(N_SCANS),
            "ms_level": np.where(is_ms1, 1, 2),
            "isolation_lower_mz": np.where(is_ms1, -1.0, lower),
            "isolation_upper_mz": np.where(is_ms1, -1.0, lower + WINDOW_WIDTH),
            "rt": np.arange(N_SCANS) / 1000,
        }
    )


def _alpha_raw(spectrum_df: pd.DataFrame) -> AlphaRaw:
    raw = AlphaRaw.__new__(AlphaRaw)
    raw.spectrum_df = spectrum_df
    return raw


@pytest.mark.parametrize(
    ("ms1_spacing", "expected"),
    [
        (N_WINDOWS + 1, True),  # one MS1 scan per MS2 cycle
        (2 * N_WINDOWS + 1, True),  # one MS1 scan every two MS2 cycles
        (N_WINDOWS // 4 + 1, True),  # four MS1 scans per MS2 cycle
        # MS1 on its own clock: the scan sequence repeats only every 280 scans
        (14, False),
    ],
)
def test_is_ms1_dia_requires_whole_ms2_cycles_between_ms1(ms1_spacing, expected):
    # given
    raw = _alpha_raw(_spectrum_df(np.arange(0, N_SCANS, ms1_spacing)))

    # when
    result = raw._is_ms1_dia()

    # then
    assert result is expected


def test_is_ms1_dia_false_for_irregular_ms1_spacing():
    # given
    positions = np.cumsum(np.tile([14, 15], N_SCANS // 29))
    raw = _alpha_raw(_spectrum_df(positions))

    # when
    result = raw._is_ms1_dia()

    # then
    assert result is False
