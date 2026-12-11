"""Unit tests for the alphadia-search-rs mapper."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pandas as pd

from alphadia.workflow.peptidecentric.rust.mapper import (
    dia_data_to_rust,
    to_features_df,
)


def test_to_features_df_sets_the_library_mz_as_observed_mz():
    # Given: scored candidates and their library precursors
    candidate_features = MagicMock()
    candidate_features.to_dict_arrays.return_value = {
        "precursor_idx": [2, 1],
        "rank": [0, 0],
        "score": [1.0, 2.0],
    }
    spectral_library = MagicMock()
    spectral_library.get_precursor_df.return_value = pd.DataFrame(
        {
            "precursor_idx": [1, 2],
            "decoy": [0, 1],
            "elution_group_idx": [0, 0],
            "channel": [0, 0],
            "proteins": ["P1", "P1"],
            "mz_library": [501.0, 502.0],
        }
    )

    # When: the features are converted to a DataFrame
    features_df = to_features_df(candidate_features, spectral_library)

    # Then: like the quantified precursors, the observed m/z is the library m/z
    assert features_df["mz_observed"].tolist() == [502.0, 501.0]
    assert features_df["mz_library"].tolist() == [502.0, 501.0]
    assert spectral_library.get_precursor_df.call_args.kwargs["columns"] == [
        "decoy",
        "elution_group_idx",
        "channel",
        "proteins",
        "mz_library",
    ]


def test_parse_quantification_reports_the_peak_group_in_frames():
    import numpy as np

    from alphadia.workflow.peptidecentric.rust.mapper import parse_quantification

    # Given: a quantified precursor whose peak group is cycles 2 to 6, in DIA data with 4 spectra per cycle
    quantified = MagicMock()
    quantified.to_dict_arrays.return_value = (
        {
            "precursor_idx": np.array([7]),
            "rank": np.array([0]),
            "score": np.array([1.5], dtype=np.float32),
            "cycle_start": np.array([2], dtype=np.uint64),
            "cycle_center": np.array([4], dtype=np.uint64),
            "cycle_stop": np.array([6], dtype=np.uint64),
        },
        {"precursor_idx": np.array([7]), "correlation_observed": np.array([0.9])},
    )
    dia_data = MagicMock(cycle=np.zeros((1, 4, 1, 2)))

    # When: the quantification is converted to DataFrames
    precursor_df, fragments_df = parse_quantification(quantified, dia_data)

    # Then: frames are cycles times the cycle length, the scan columns are constant and the cycle columns are removed
    row = precursor_df.iloc[0]
    assert (row["frame_start"], row["frame_center"], row["frame_stop"]) == (8, 16, 24)
    assert (row["scan_start"], row["scan_center"], row["scan_stop"]) == (0, 0, 1)
    assert row["score"] == 1.5
    assert not any(c.startswith("cycle_") for c in precursor_df.columns)
    assert "correlation" in fragments_df.columns


def test_candidates_of_selects_the_candidates_of_the_psms():
    from alphadia_search_rs import CandidateCollection

    from alphadia.workflow.peptidecentric.rust.mapper import candidates_of

    # Given: three candidates and PSMs of two of them
    candidates = CandidateCollection.from_arrays(
        [1, 1, 2], [0, 1, 0], [3.0, 2.0, 1.0], *([[0, 0, 0]] * 3), *([[1, 1, 1]] * 3)
    )
    psm_df = pd.DataFrame({"precursor_idx": [2, 1], "rank": [0, 1]})

    # When: the candidates of the PSMs are selected
    selected = candidates_of(candidates, psm_df)

    # Then: only the candidates of the PSMs remain, in the order of the candidates
    precursor_idx, rank, *_ = selected.to_arrays()
    assert list(zip(precursor_idx.tolist(), rank.tolist(), strict=True)) == [
        (1, 1),
        (2, 0),
    ]


def test_dia_data_to_rust_keeps_ms1_scans_off_the_ms2_cycle():
    # given: three MS2 windows and an MS1 scan every third scan, which does not fit the MS2 cycle
    windows = np.array([[400.0, 425.0], [425.0, 450.0], [450.0, 475.0]])
    n_scans = 30
    is_ms1 = np.arange(n_scans) % 3 == 0
    window = windows[(np.cumsum(~is_ms1) - 1) % len(windows)]
    spectrum_df = pd.DataFrame(
        {
            "isolation_lower_mz": np.where(is_ms1, -1.0, window[:, 0]),
            "isolation_upper_mz": np.where(is_ms1, -1.0, window[:, 1]),
            "peak_start_idx": np.arange(n_scans),
            "peak_stop_idx": np.arange(n_scans) + 1,
            "rt": np.arange(n_scans) / 60,
        }
    )
    dia_data = SimpleNamespace(
        spectrum_df=spectrum_df,
        peak_df=pd.DataFrame(
            {"mz": np.full(n_scans, 500.0), "intensity": np.ones(n_scans)}
        ),
        cycle=windows.reshape(1, 3, 1, 2),
    )

    # when
    dia_data_rust = dia_data_to_rust(dia_data)

    # then
    assert dia_data_rust.has_ms1
    assert dia_data_rust.cycle.shape == (1, 3, 1, 2)
    assert np.allclose(dia_data_rust.rt_values, np.flatnonzero(~is_ms1))
