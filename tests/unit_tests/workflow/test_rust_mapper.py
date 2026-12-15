"""Unit tests for the alphadia-search-rs mapper."""

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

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


def test_to_features_df_is_the_left_merge_of_the_features_and_the_library():
    # Given: scored candidates, with two candidates of one precursor, and their library precursors
    features = {
        "precursor_idx": np.array([5, 3, 5, 9], dtype=np.uint64),
        "rank": np.array([0, 0, 1, 0], dtype=np.int64),
        "score": np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32),
    }
    library_df = pd.DataFrame(
        {
            "precursor_idx": np.array([3, 5, 9], dtype=np.int64),
            "decoy": np.array([0, 1, 0], dtype=np.int8),
            "elution_group_idx": np.array([7, 8, 9], dtype=np.int64),
            "channel": np.array([0, 0, 4], dtype=np.int64),
            "proteins": ["P3", "P5", None],
            "mz_library": np.array([503.0, 505.0, 509.0]),
        }
    )
    candidate_features = MagicMock()
    candidate_features.to_dict_arrays.return_value = {
        k: v.copy() for k, v in features.items()
    }
    spectral_library = MagicMock()
    spectral_library.get_precursor_df.return_value = library_df

    # When: the features are converted to a DataFrame
    features_df = to_features_df(candidate_features, spectral_library)

    # Then: the table is the left merge on precursor_idx, with the observed m/z
    expected = pd.DataFrame(features).merge(library_df, on="precursor_idx", how="left")
    expected["mz_observed"] = expected["mz_library"]
    pd.testing.assert_frame_equal(features_df, expected)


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


def _dia_data() -> MagicMock:
    """Raw data with one MS2 window per cycle and two cycles."""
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
    return dia_data


@patch("alphadia.workflow.peptidecentric.rust.mapper.DiaDataRust")
def test_dia_data_to_rust_passes_the_alpharaw_columns(mock_dia_data_rust):
    # Given: raw data with one MS2 window per cycle and two cycles
    dia_data = _dia_data()

    # When: the raw data is converted
    dia_data_rust = dia_data_to_rust(dia_data)

    # Then: the spectrum and peak columns are passed with the types of alphadia-search-rs, the RT in minutes
    assert dia_data_rust is mock_dia_data_rust.from_alpharaw.return_value
    spectra, peaks, cycle = mock_dia_data_rust.from_alpharaw.call_args.args
    assert set(spectra) == {
        "rt",
        "isolation_lower_mz",
        "isolation_upper_mz",
        "peak_start_idx",
        "peak_stop_idx",
    }
    np.testing.assert_allclose(spectra["rt"], [1.0, 2.0])
    assert spectra["rt"].dtype == np.float32
    assert spectra["peak_start_idx"].tolist() == [0, 1]
    assert spectra["peak_stop_idx"].dtype == np.int64
    assert set(peaks) == {"mz", "intensity"}
    assert peaks["mz"].tolist() == [300.0, 300.0, 500.0, 500.0]
    assert peaks["intensity"].dtype == np.float32
    assert cycle.dtype == np.float32
    np.testing.assert_array_equal(cycle, dia_data.cycle)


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
