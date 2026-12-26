import logging
from unittest.mock import patch

import numpy as np
import pandas as pd
from alphadia_search_rs import VarModelQuantification

from alphadia.outputtransform.quantification import quant_builder
from alphadia.outputtransform.quantification.quant_builder import (
    INTENSITY_LIBRARY_COLUMN,
    varmodel_precursor_table,
)

# the fit itself is tested in alphadia_search_rs (src/varmodel_quantification/tests*.rs), these tests
# cover the conversion of the fragment matrices to the precursor table

RUNS = ["run1", "run2", "run3"]


def _fragment_table(intensity_library, precursor, intensity):
    intensity_df = pd.DataFrame(intensity, columns=RUNS[: intensity.shape[1]])
    intensity_df.insert(0, "precursor_idx", precursor)
    intensity_df.insert(1, "ion", np.arange(len(intensity_library)))
    intensity_df["pg"] = [f"PG{p}" for p in precursor]
    intensity_df["mod_seq_hash"] = precursor
    intensity_df["mod_seq_charge_hash"] = precursor
    intensity_df[INTENSITY_LIBRARY_COLUMN] = intensity_library
    return intensity_df


def _correlation_table(intensity_df, correlation=1.0):
    return intensity_df.assign(
        **{run: correlation for run in RUNS if run in intensity_df}
    )


def test_precursor_table_has_one_sorted_row_per_precursor_with_its_runs():
    # Given two precursors in reversed order whose fragments follow the library pattern,
    # precursor 20 at twice the level in run2 and missing in run3
    intensity_library = np.array([1.0, 0.5, 0.25, 1.0, 0.5])
    precursor = np.array([20, 20, 20, 10, 10])
    totals = {20: [1000.0, 2000.0, 0.0], 10: [500.0, 500.0, 500.0]}
    intensity = np.array(
        [
            np.array(totals[p])
            * fragment_intensity_library
            / intensity_library[precursor == p].sum()
            for fragment_intensity_library, p in zip(
                intensity_library, precursor, strict=True
            )
        ]
    )
    intensity_df = _fragment_table(intensity_library, precursor, intensity)

    # When
    precursor_df = varmodel_precursor_table(
        intensity_df,
        _correlation_table(intensity_df),
        fragment_censoring_correction=False,
    )

    # Then
    assert precursor_df["mod_seq_charge_hash"].tolist() == [10, 20]
    assert precursor_df["pg"].tolist() == ["PG10", "PG20"]
    np.testing.assert_allclose(
        precursor_df.loc[0, RUNS].astype(float), 500.0, rtol=1e-4
    )
    np.testing.assert_allclose(
        precursor_df.loc[1, RUNS].astype(float), [1000.0, 2000.0, 0.0], rtol=1e-4
    )


def test_fragments_without_library_intensity_are_ignored_with_a_warning(caplog):
    # Given one fragment with a zero library intensity and one missing from the library
    intensity_library = np.array([1.0, 0.5, 0.0, np.nan])
    intensity = np.array([[100.0, 200.0], [50.0, 100.0], [10.0, 99.0], [25.0, 51.0]])
    intensity_df = _fragment_table(intensity_library, np.zeros(4, dtype=int), intensity)

    # When
    with caplog.at_level(logging.WARNING):
        precursor_df = varmodel_precursor_table(
            intensity_df,
            _correlation_table(intensity_df),
            fragment_censoring_correction=False,
        )

    # Then
    assert any(
        "2 fragment ions without library intensity" in r.message for r in caplog.records
    )
    np.testing.assert_allclose(
        precursor_df.loc[0, "run2"] / precursor_df.loc[0, "run1"], 2.0, rtol=1e-4
    )


def _fit_call(intensity_df, correlation_df, fragment_censoring_correction):
    """Positional arguments and keyword options the precursor table passes to the backend fit."""
    n_precursors = intensity_df["precursor_idx"].nunique()
    n_runs = len([c for c in RUNS if c in intensity_df])
    fit_result = {
        "quantity": np.zeros((n_runs, n_precursors)),
        "residual_scale": 0.0,
        "loss_scale": 0.0,
        "offset_shrinkage": 0.0,
    }
    with patch.object(quant_builder, "VarModelQuantification") as backend:
        backend.return_value.fit.return_value = fit_result
        varmodel_precursor_table(
            intensity_df,
            correlation_df,
            fragment_censoring_correction=fragment_censoring_correction,
        )
    return backend.return_value.fit.call_args


def test_several_runs_correct_censoring_and_pass_the_correlation_by_run():
    # Given two runs with per-cell correlations that differ by run and fragment, one missing and one out of range
    intensity_library = np.array([1.0, 0.5, 0.25])
    intensity = np.array([[100.0, 200.0], [50.0, 0.0], [25.0, 50.0]])
    intensity_df = _fragment_table(intensity_library, np.zeros(3, dtype=int), intensity)
    correlation_df = intensity_df.assign(run1=[0.9, np.nan, 0.7], run2=[0.6, 0.5, -0.1])

    # When
    args, options = _fit_call(
        intensity_df, correlation_df, fragment_censoring_correction=True
    )

    # Then the correlation is laid out like the intensity, one row per run, within [0, 1]
    intensity_arg, correlation_arg = args[0], args[4]
    assert options == {"fragment_censoring_correction": True, "ms1": None}
    assert correlation_arg.shape == intensity_arg.shape
    assert correlation_arg.flags["C_CONTIGUOUS"]
    np.testing.assert_allclose(
        correlation_arg, [[0.9, 0.0, 0.7], [0.6, 0.5, 0.0]], rtol=1e-6
    )


def test_without_the_fragment_censoring_correction_the_plain_fit_is_used():
    # Given two runs
    intensity_library = np.array([1.0, 0.5])
    intensity = np.array([[100.0, 200.0], [50.0, 100.0]])
    intensity_df = _fragment_table(intensity_library, np.zeros(2, dtype=int), intensity)

    # When
    _, options = _fit_call(
        intensity_df,
        _correlation_table(intensity_df, 0.9),
        fragment_censoring_correction=False,
    )

    # Then
    assert options == {"fragment_censoring_correction": False, "ms1": None}


def test_a_single_run_uses_the_plain_fit():
    # Given one run, where there are no run ratios to protect
    intensity_library = np.array([1.0, 0.5])
    intensity = np.array([[100.0], [50.0]])
    intensity_df = _fragment_table(intensity_library, np.zeros(2, dtype=int), intensity)

    # When
    _, options = _fit_call(
        intensity_df,
        _correlation_table(intensity_df, 0.9),
        fragment_censoring_correction=True,
    )

    # Then
    assert options == {"fragment_censoring_correction": False, "ms1": None}


MS1_COLUMNS = VarModelQuantification.ms1_columns()


def _ms1_psm_df(rows):
    """PSMs with their MS1 signal, one per (precursor, run, MS1 values)."""
    return pd.DataFrame(
        [(precursor, run, *ms1) for precursor, run, ms1 in rows],
        columns=["mod_seq_charge_hash", "run", *MS1_COLUMNS],
    )


def test_ms1_signal_is_ordered_by_run_and_precursor():
    # Given PSMs in another order than the table, one of another precursor and one run without MS1 columns
    psm_df = _ms1_psm_df(
        [
            (20, "run2", [1, 2, 3, 4, 5, 6]),
            (10, "run1", [7, 8, 9, 10, 11, 12]),
            (30, "run1", [1, 1, 1, 1, 1, 1]),
            (10, "run3", [np.nan] * 6),
        ]
    )

    # When
    ms1 = quant_builder._ms1_signal(psm_df, RUNS, np.array([10, 20]))

    # Then a precursor without a PSM or without MS1 signal in a run has 0
    expected = np.zeros((3, 2, 6))
    expected[1, 1] = [1, 2, 3, 4, 5, 6]
    expected[0, 0] = [7, 8, 9, 10, 11, 12]
    np.testing.assert_array_equal(ms1, expected)
    assert ms1.dtype == np.float32


def test_clean_ms1_signal_corrects_noisy_fragments():
    # Given 200 precursors with a ratio of 2 between two runs, noisy fragments and an accurate MS1 signal
    rng = np.random.default_rng(0)
    n_precursors, n_fragments = 200, 6
    precursor = np.repeat(np.arange(n_precursors), n_fragments)
    total = 1000.0 * np.array([1.0, 2.0])
    intensity = total / n_fragments * 2 ** rng.normal(0, 1, (len(precursor), 2))
    intensity_df = _fragment_table(np.ones(len(precursor)), precursor, intensity)
    correlation_df = _correlation_table(intensity_df)
    psm_df = _ms1_psm_df(
        [
            (p, run, [8 * level, 0.99, 0.0, 4 * level, 0.99, 0.0])
            for p in range(n_precursors)
            for run, level in zip(RUNS, total, strict=False)
        ]
    )

    def ratio_error(ms1_psm_df):
        table = varmodel_precursor_table(
            intensity_df,
            correlation_df,
            fragment_censoring_correction=True,
            ms1_psm_df=ms1_psm_df,
        )
        return np.std(np.log2(table["run2"] / table["run1"]))

    # When, then
    assert ratio_error(psm_df) < 0.5 * ratio_error(None)


def test_search_results_without_ms1_signal_are_quantified_from_the_fragments(caplog):
    # Given PSMs without the MS1 columns, as from the Python backend
    intensity_df = _fragment_table(
        np.array([1.0, 0.5]), np.zeros(2, dtype=int), np.array([[10.0, 20.0], [5, 10]])
    )
    psm_df = pd.DataFrame({"mod_seq_charge_hash": [0], "run": ["run1"]})

    # When
    with caplog.at_level(logging.WARNING):
        with_ms1, without_ms1 = (
            varmodel_precursor_table(
                intensity_df,
                _correlation_table(intensity_df),
                fragment_censoring_correction=True,
                ms1_psm_df=ms1_psm_df,
            )
            for ms1_psm_df in (psm_df, None)
        )

    # Then
    assert "no MS1 signal" in caplog.text
    pd.testing.assert_frame_equal(with_ms1, without_ms1)
