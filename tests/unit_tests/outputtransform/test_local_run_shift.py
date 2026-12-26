import numpy as np
import pandas as pd
import pytest

from alphadia.outputtransform.quantification.local_run_shift import (
    correct_local_run_shifts,
)

RUNS = ["run_0", "run_1", "run_2"]
N_PRECURSORS = 3000


def _tables(shift: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Precursors along a gradient of 1000 s. `shift` holds the log2 shift of each precursor in the last run."""
    rng = np.random.default_rng(0)
    level = rng.uniform(15, 25, N_PRECURSORS)
    log_intensity = level[:, None] + rng.normal(0, 0.1, (N_PRECURSORS, len(RUNS)))
    log_intensity[:, -1] += shift
    hashes = np.arange(N_PRECURSORS)
    precursor_df = pd.DataFrame(
        {
            "ion": hashes,
            "pg": "P",
            "mod_seq_hash": hashes,
            "mod_seq_charge_hash": hashes,
        }
    )
    precursor_df[RUNS] = 2.0**log_intensity
    psm_df = pd.DataFrame(
        {
            "run": np.repeat(RUNS, N_PRECURSORS),
            "mod_seq_charge_hash": np.tile(hashes, len(RUNS)),
            "rt_observed": np.tile(np.linspace(0, 1000, N_PRECURSORS), len(RUNS)),
            "fwhm_rt": 3.0,
        }
    )
    return precursor_df, psm_df


def _run_difference(precursor_df: pd.DataFrame) -> np.ndarray:
    log_intensity = np.log2(precursor_df[RUNS].to_numpy())
    difference = log_intensity[:, -1] - log_intensity[:, 0]
    return difference - np.median(difference)


def test_a_local_shift_is_removed():
    # Given a run that loses half of its signal for 60 s, longer than the window of the neighbours
    rt = np.linspace(0, 1000, N_PRECURSORS)
    in_dip = (rt > 500) & (rt < 560)
    precursor_df, psm_df = _tables(np.where(in_dip, -1.0, 0.0))

    # When
    corrected_df = correct_local_run_shifts(precursor_df, psm_df)

    # Then
    assert np.median(_run_difference(precursor_df)[in_dip]) == pytest.approx(
        -1, abs=0.1
    )
    assert np.median(_run_difference(corrected_df)[in_dip]) == pytest.approx(0, abs=0.2)


def test_without_a_shift_the_quantities_stay():
    # Given
    precursor_df, psm_df = _tables(np.zeros(N_PRECURSORS))

    # When
    corrected_df = correct_local_run_shifts(precursor_df, psm_df)

    # Then
    change = np.log2(corrected_df[RUNS].to_numpy() / precursor_df[RUNS].to_numpy())
    assert np.abs(change).max() < 0.1


def test_missing_values_stay_missing():
    # Given
    precursor_df, psm_df = _tables(np.zeros(N_PRECURSORS))
    precursor_df.loc[:9, "run_1"] = 0.0

    # When
    corrected_df = correct_local_run_shifts(precursor_df, psm_df)

    # Then
    assert (corrected_df.loc[:9, "run_1"] == 0).all()
    assert (corrected_df.loc[10:, "run_1"] > 0).all()


def test_a_single_run_is_not_changed():
    # Given
    precursor_df, psm_df = _tables(np.zeros(N_PRECURSORS))
    precursor_df = precursor_df.drop(columns=RUNS[1:])

    # When
    corrected_df = correct_local_run_shifts(precursor_df, psm_df)

    # Then
    pd.testing.assert_frame_equal(corrected_df, precursor_df)
