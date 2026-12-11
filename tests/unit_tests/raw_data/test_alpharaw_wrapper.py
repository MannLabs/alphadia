import numpy as np
import pandas as pd
import pytest

from alphadia.raw_data.alpharaw_wrapper import AlphaRaw

N_WINDOWS = 20
WINDOW_WIDTH = 20.0
FIRST_WINDOW_MZ = 400.0
N_SCANS = 3000
ASTRAL_MS1_SPACING = 14


def _spectrum_df(ms1_positions: np.ndarray) -> pd.DataFrame:
    """A scan table with MS1 scans at the given positions and the 20 MS2 windows cycling in between, one peak per scan."""
    is_ms1 = np.zeros(N_SCANS, dtype=bool)
    is_ms1[ms1_positions[ms1_positions < N_SCANS]] = True
    window = np.cumsum(~is_ms1) - 1
    lower = FIRST_WINDOW_MZ + (window % N_WINDOWS) * WINDOW_WIDTH
    return pd.DataFrame(
        {
            "spec_idx": np.arange(N_SCANS),
            "ms_level": np.where(is_ms1, 1, 2),
            "precursor_mz": np.where(is_ms1, -1.0, lower + WINDOW_WIDTH / 2),
            "isolation_lower_mz": np.where(is_ms1, -1.0, lower),
            "isolation_upper_mz": np.where(is_ms1, -1.0, lower + WINDOW_WIDTH),
            "rt": np.arange(N_SCANS) / 1000,
            "peak_start_idx": np.arange(N_SCANS),
            "peak_stop_idx": np.arange(N_SCANS) + 1,
        }
    )


def _preprocessed(spectrum_df: pd.DataFrame, *, keep_ms1: bool) -> AlphaRaw:
    raw = AlphaRaw.__new__(AlphaRaw)
    raw._keep_ms1 = keep_ms1
    raw.spectrum_df = spectrum_df
    raw.peak_df = pd.DataFrame(
        {"mz": np.full(N_SCANS, 500.0), "intensity": np.ones(N_SCANS)}
    )
    raw._preprocess_raw_data()
    return raw


MS1_LAYOUTS = {
    "one MS1 scan per MS2 cycle": np.arange(0, N_SCANS, N_WINDOWS + 1),
    "one MS1 scan every two MS2 cycles": np.arange(0, N_SCANS, 2 * N_WINDOWS + 1),
    "four MS1 scans per MS2 cycle": np.arange(0, N_SCANS, N_WINDOWS // 4 + 1),
    # the scan sequence repeats only every 280 scans
    "MS1 on its own clock": np.arange(0, N_SCANS, ASTRAL_MS1_SPACING),
    "irregular MS1 spacing": np.cumsum(np.tile([14, 15], N_SCANS // 29)),
}


@pytest.mark.parametrize("ms1_positions", MS1_LAYOUTS.values(), ids=MS1_LAYOUTS)
def test_cycle_holds_the_ms2_windows_only_wherever_the_ms1_scans_are(ms1_positions):
    # given
    spectrum_df = _spectrum_df(ms1_positions)

    # when
    raw = _preprocessed(spectrum_df, keep_ms1=True)

    # then
    assert raw.cycle.shape == (1, N_WINDOWS, 1, 2)
    assert np.array_equal(
        raw.cycle[0, :, 0, 0],
        FIRST_WINDOW_MZ + np.arange(N_WINDOWS) * WINDOW_WIDTH,
    )
    assert raw.has_ms1
    is_ms2 = raw.spectrum_df["ms_level"] == 2
    assert (raw.spectrum_df["ms_level"] == 1).any()
    assert len(raw.rt_values) == is_ms2.sum()
    assert np.array_equal(
        raw.rt_values, raw.spectrum_df.loc[is_ms2, "rt"].to_numpy(np.float32) * 60
    )


def test_spectra_start_at_the_first_ms2_scan_of_the_cycle():
    # given: an MS1 scan comes before the first MS2 scan
    spectrum_df = _spectrum_df(np.arange(0, N_SCANS, ASTRAL_MS1_SPACING))

    # when
    raw = _preprocessed(spectrum_df, keep_ms1=True)

    # then
    first = raw.spectrum_df.iloc[0]
    assert first["ms_level"] == 2
    assert first["isolation_lower_mz"] == FIRST_WINDOW_MZ
    assert raw.rt_values[0] == pytest.approx(first["rt"] * 60)


def test_without_keep_ms1_the_ms1_scans_are_dropped():
    # given
    spectrum_df = _spectrum_df(np.arange(0, N_SCANS, ASTRAL_MS1_SPACING))

    # when
    raw = _preprocessed(spectrum_df, keep_ms1=False)

    # then
    assert not raw.has_ms1
    assert (raw.spectrum_df["ms_level"] == 2).all()
    assert raw.cycle.shape == (1, N_WINDOWS, 1, 2)


def test_without_ms1_scans_has_no_ms1():
    # given
    spectrum_df = _spectrum_df(np.array([], dtype=int))

    # when
    raw = _preprocessed(spectrum_df, keep_ms1=True)

    # then
    assert not raw.has_ms1
    assert len(raw.rt_values) == N_SCANS
