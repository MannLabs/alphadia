"""Unit tests for the alphadia-search-rs mapper."""

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from alphadia.workflow.peptidecentric.rust.mapper import (
    dia_data_to_rust,
    observed_ms1_mz,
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
    dia_data = MagicMock(cycle_len=4)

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


def _dia_data(ms1_spectrum_df: pd.DataFrame | None) -> MagicMock:
    """Raw data with one MS2 window per cycle, two cycles, and `ms1_spectrum_df` kept apart from the cycle."""
    dia_data = MagicMock(name="dia_data")
    dia_data.cycle = np.array([[[[400.0, 600.0]]]], dtype=np.float32)
    dia_data.spectrum_df = pd.DataFrame(
        {
            "isolation_lower_mz": [400.0, 400.0],
            "isolation_upper_mz": [600.0, 600.0],
            "peak_start_idx": [0, 1],
            "peak_stop_idx": [1, 2],
            "rt": [1.0, 2.0],
        }
    )
    dia_data.peak_df = pd.DataFrame(
        {"mz": [300.0, 300.0, 500.0, 500.0], "intensity": [1.0, 2.0, 3.0, 4.0]}
    )
    dia_data.ms1_spectrum_df = ms1_spectrum_df
    return dia_data


@patch("alphadia.workflow.peptidecentric.rust.mapper.DiaDataRust")
def test_dia_data_to_rust_passes_the_alpharaw_columns(mock_dia_data_rust):
    # Given: raw data with one MS2 window per cycle and two cycles
    dia_data = _dia_data(ms1_spectrum_df=None)

    # When: the raw data is converted
    dia_data_rust = dia_data_to_rust(dia_data)

    # Then: the spectrum and peak columns are passed with the types of alphadia-search-rs, the RT in minutes
    assert dia_data_rust is mock_dia_data_rust.from_alpharaw.return_value
    spectra, peaks, cycle = mock_dia_data_rust.from_alpharaw.call_args.args
    assert set(spectra) == {"rt", "peak_start_idx", "peak_stop_idx"}
    np.testing.assert_allclose(spectra["rt"], [1.0, 2.0])
    assert spectra["rt"].dtype == np.float32
    assert spectra["peak_start_idx"].tolist() == [0, 1]
    assert spectra["peak_stop_idx"].dtype == np.int64
    assert set(peaks) == {"mz", "intensity"}
    assert peaks["mz"].tolist() == [300.0, 300.0, 500.0, 500.0]
    assert peaks["intensity"].dtype == np.float32
    assert cycle.dtype == np.float32
    np.testing.assert_array_equal(cycle, dia_data.cycle)


@pytest.mark.parametrize("has_ms1_apart", [True, False])
@patch("alphadia.workflow.peptidecentric.rust.mapper.DiaDataRust")
def test_dia_data_to_rust_passes_the_ms1_scans_apart_from_the_cycle(
    mock_dia_data_rust, has_ms1_apart
):
    # Given: raw data whose MS1 scans do not follow the DIA cycle, or whose MS1 scans are in the cycle
    ms1_spectrum_df = (
        pd.DataFrame(
            {"rt": [0.5, 1.5], "peak_start_idx": [2, 3], "peak_stop_idx": [3, 4]}
        )
        if has_ms1_apart
        else None
    )

    # When: the raw data is converted
    dia_data_rust = dia_data_to_rust(_dia_data(ms1_spectrum_df))

    # Then: the MS1 scans apart from the cycle are passed in seconds, with the peaks of the DIA data
    set_ms1_scans = mock_dia_data_rust.from_alpharaw.return_value.set_ms1_scans
    assert dia_data_rust is mock_dia_data_rust.from_alpharaw.return_value
    if not has_ms1_apart:
        set_ms1_scans.assert_not_called()
        return
    rt, start, stop, peak_mz, peak_intensity = set_ms1_scans.call_args.args
    np.testing.assert_allclose(rt, [30.0, 90.0])
    assert start.tolist() == [2, 3]
    assert stop.tolist() == [3, 4]
    _, peaks, _ = mock_dia_data_rust.from_alpharaw.call_args.args
    assert peak_mz is peaks["mz"]
    assert peak_intensity is peaks["intensity"]


def test_dia_data_to_rust_builds_the_ms1_scans_apart_from_the_cycle():
    # Given: raw data with MS1 scans that do not follow the DIA cycle
    ms1_spectrum_df = pd.DataFrame(
        {"rt": [0.5, 1.5], "peak_start_idx": [2, 3], "peak_stop_idx": [3, 4]}
    )

    # When: the raw data is converted with alphadia-search-rs
    dia_data_rust = dia_data_to_rust(_dia_data(ms1_spectrum_df))

    # Then: the DIA data has the cycle and RT of the MS2 scans, in seconds, and the MS1 scans
    assert dia_data_rust.cycle_len == 1
    assert dia_data_rust.rt_range == (60.0, 120.0)
    assert dia_data_rust.mz_range == (400.0, 600.0)
    assert dia_data_rust.has_ms1


def test_observed_ms1_mz_shifts_the_search_mz_by_the_ms1_mass_error():
    # Given: MS1 calibration features of two precursors and a library calibrated at their m/z
    features_df = pd.DataFrame(
        {"precursor_idx": [2, 1], "rank": [0, 0], "ms1_ppm_signed": [10.0, -5.0]}
    )
    spectral_library = MagicMock(precursor_mz_column="mz_calibrated")
    spectral_library.get_precursor_df.return_value = pd.DataFrame(
        {"precursor_idx": [1, 2], "mz_calibrated": [500.0, 600.0]}
    )

    # When: the observed MS1 m/z is computed
    mz_observed = observed_ms1_mz(features_df, spectral_library)

    # Then: it is the search m/z shifted by the signed mass error of each precursor
    np.testing.assert_allclose(mz_observed, [600.0 * (1 + 10e-6), 500.0 * (1 - 5e-6)])
    assert spectral_library.get_precursor_df.call_args.kwargs["columns"] == [
        "mz_calibrated"
    ]
