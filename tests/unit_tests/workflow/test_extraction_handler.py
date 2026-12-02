"""Unit tests for the Rust extraction handler."""

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from alphadia_search_rs import CandidateCollection, FeatureSet, OptimizationContext

from alphadia.calibration.ms1_calibration import (
    MS1_PREPASS_TOLERANCE_PPM,
    Ms1Calibration,
)
from alphadia.workflow.peptidecentric.rust.extraction_handler import (
    RustExtractionHandler,
)
from alphadia.workflow.peptidecentric.rust.mapper import (
    FINAL_ROUND_EXCLUDED_FEATURES,
)

OPTIMIZATION_CONTEXT_PARAMS = {
    "rt_error": 120.0,
    "ms1_error": 30.0,
    "ms2_error": 7.5,
    "mobility_error": 0.1,
    "fwhm_rt": 5.0,
    "fwhm_mobility": -1.0,
    "num_candidates": 3,
    "score_cutoff": 0.0,
}
OPTIMIZATION_CONTEXT = OptimizationContext(**OPTIMIZATION_CONTEXT_PARAMS)


def _create_handler(
    config, fdr_manager=None, optimization_context=OPTIMIZATION_CONTEXT
):
    """Create a handler on mock DIA data without MS1 scans and a mock spectral library."""
    return RustExtractionHandler(
        config,
        optimization_context,
        fdr_manager or MagicMock(),
        MagicMock(),
        MagicMock(),
        MagicMock(name="dia_data", num_ms1_scans=0),
        MagicMock(name="spectral_library"),
    )


def test_add_columns_from_library_uses_the_search_columns_of_the_library():
    # Given: a calibrated library view and a handler on it
    spectral_library = MagicMock(name="spectral_library")
    spectral_library.rt_column = "rt_calibrated"
    spectral_library.precursor_mz_column = "mz_library"
    spectral_library.get_precursor_df.return_value = pd.DataFrame(
        {
            "precursor_idx": [1, 2],
            "rt_library": [10.0, 20.0],
            "rt_calibrated": [11.0, 21.0],
            "mz_library": [500.0, 600.0],
            "mobility_library": [0.0, 0.0],
            "charge": [2, 3],
            "decoy": [0, 0],
            "elution_group_idx": [7, 8],
            "channel": [0, 0],
            "flat_frag_start_idx": [0, 5],
            "flat_frag_stop_idx": [5, 10],
            "proteins": ["P1", "P2"],
            "genes": ["G1", "G2"],
            "sequence": ["PEPTIDE", "PEPTIDES"],
            "mods": ["", ""],
            "mod_sites": ["", ""],
        }
    )
    spectral_library.columns = [
        *spectral_library.get_precursor_df.return_value.columns,
        "i_0",
        "score_library",
    ]
    column_name_handler = MagicMock()
    column_name_handler.get_mobility_column.return_value = "mobility_library"
    handler = RustExtractionHandler(
        {},
        OPTIMIZATION_CONTEXT,
        MagicMock(),
        MagicMock(),
        column_name_handler,
        MagicMock(name="dia_data"),
        spectral_library,
    )

    # When: the handler adds the library columns to precursors
    precursor_df = handler.add_columns_from_library(
        pd.DataFrame({"precursor_idx": [2, 1], "rank": [0, 0]})
    )

    # Then: the precursors get the calibrated RT of the library view and the library m/z as observed m/z, and the
    # handler requests only the library columns that it adds
    assert precursor_df["rt_calibrated"].tolist() == [21.0, 11.0]
    assert precursor_df["mz_observed"].tolist() == [600.0, 500.0]
    assert precursor_df["elution_group_idx"].tolist() == [8, 7]
    assert spectral_library.get_precursor_df.call_args.args[0].tolist() == [2, 1]
    requested_columns = spectral_library.get_precursor_df.call_args.kwargs["columns"]
    assert {"i_0", "rt_calibrated", "elution_group_idx"} <= set(requested_columns)
    assert "score_library" not in requested_columns


@pytest.mark.parametrize("feature_set", [FeatureSet.Calibration, FeatureSet.Full])
@patch("alphadia.workflow.peptidecentric.rust.extraction_handler.to_features_df")
@patch("alphadia.workflow.peptidecentric.rust.extraction_handler.PeakGroupScoring")
def test_score_candidates_returns_the_scored_features(
    mock_scoring, mock_to_features_df, feature_set
):
    # Given: a handler with a configured top k fragments value
    config = {"search": {"top_k_fragments_scoring": 12}}
    handler = _create_handler(config)

    candidates = MagicMock(name="candidates")

    # When: the handler scores the candidates with the feature set
    features_df = handler.score_candidates(candidates, feature_set)

    # Then: the scoring parameters use the config, the feature set and the optimization context
    scoring_params = mock_scoring.call_args.args[0]
    assert scoring_params.top_k_fragments == 12
    assert scoring_params.feature_set == feature_set
    assert scoring_params.mass_tolerance == 7.5
    mock_scoring.return_value.score.assert_called_once_with(
        handler._dia_data,
        handler._spectral_library.speclib,
        candidates,
    )
    mock_to_features_df.assert_called_once_with(
        mock_scoring.return_value.score.return_value, handler._spectral_library
    )
    assert features_df is mock_to_features_df.return_value


@pytest.mark.parametrize("score_cutoff", [1.5, None])
@patch("alphadia.workflow.peptidecentric.rust.extraction_handler.PeakGroupSelection")
def test_select_candidates_passes_the_rt_prior_and_the_score_cutoff(
    mock_selection, score_cutoff
):
    # Given: a handler whose optimization context has an RT prior
    handler = _create_handler(
        {"search": {"top_k_fragments_selection": 12, "quant_window": 3}},
        optimization_context=OptimizationContext(
            **OPTIMIZATION_CONTEXT_PARAMS, rt_prior=(20.0, 5.0)
        ),
    )

    # When: the handler selects the candidates with or without a score cutoff
    candidates = handler.select_candidates(score_cutoff=score_cutoff)

    # Then: the selection uses the RT prior and the given cutoff
    selection_params = mock_selection.call_args.args[0]
    assert selection_params.rt_prior == (20.0, 5.0)
    assert selection_params.score_cutoff == score_cutoff
    assert candidates is mock_selection.return_value.search.return_value


def _fdr_handler(fit_predict):
    config = {"fdr": {"competitive_scoring": True, "fdr": 0.01}}
    fdr_manager = MagicMock(name="fdr_manager")
    fdr_manager.fit_predict.side_effect = fit_predict
    return _create_handler(config, fdr_manager=fdr_manager), fdr_manager


def _fdr_inputs():
    features_df = pd.DataFrame({"precursor_idx": [1, 2, 3], "rank": [0, 0, 1]})
    n = 3
    candidates = CandidateCollection.from_arrays(
        [1, 2, 3], [0, 0, 1], [3.0, 2.0, 1.0], *([[0] * n] * 3), *([[1] * n] * 3)
    )
    return features_df, candidates


def _keys(candidates: CandidateCollection) -> list[tuple[int, int]]:
    precursor_idx, rank, *_ = candidates.to_arrays()
    return list(zip(precursor_idx.tolist(), rank.tolist(), strict=True))


def test_perform_fdr_quantifies_only_the_competing_candidates():
    # Given: an FDR step that asks for the fragments of precursors 1 and 3 only
    received = {}

    def fit_predict(features_df, **kwargs):
        received["features_df"] = features_df.copy()
        received["fragments"] = kwargs["fragment_provider"](
            features_df[features_df["precursor_idx"] != 2]
        )
        return features_df.assign(qval=[0.0, 0.5, 0.0])

    handler, _ = _fdr_handler(fit_predict)
    features_df, candidates = _fdr_inputs()
    fragments_df = pd.DataFrame({"precursor_idx": [1, 3], "mz_observed": [1.0, 2.0]})

    # When: the handler performs FDR without given fragments
    with patch.object(
        handler, "quantify_candidates", return_value=(None, fragments_df)
    ) as mock_quantify:
        precursor_fdr_df = handler.perform_fdr(features_df, candidates)

    # Then: the handler quantifies only the competing candidates, the FDR step gets their fragments, and the
    # precursors up to the q-value threshold are returned
    assert _keys(mock_quantify.call_args.args[0]) == [(1, 0), (3, 1)]
    assert mock_quantify.call_args.args[1] is None
    assert received["fragments"] is fragments_df
    assert precursor_fdr_df["precursor_idx"].tolist() == [1, 3]


def test_perform_fdr_uses_given_fragments():
    # Given: fragments of all candidates, as the optimization rounds have them
    def fit_predict(features_df, **kwargs):
        return features_df.assign(qval=0.0)

    handler, fdr_manager = _fdr_handler(fit_predict)
    features_df, _ = _fdr_inputs()
    fragments_df = pd.DataFrame({"precursor_idx": [1], "mz_observed": [1.0]})

    # When: the handler performs FDR with these fragments
    handler.perform_fdr(features_df, fragments_df)

    # Then: the FDR step gets them directly and no provider
    kwargs = fdr_manager.fit_predict.call_args.kwargs
    assert kwargs["df_fragments"] is fragments_df
    assert kwargs["fragment_provider"] is None


@pytest.mark.parametrize(
    ("final_round", "excluded"),
    [(False, ()), (True, FINAL_ROUND_EXCLUDED_FEATURES)],
)
def test_perform_fdr_leaves_fwhm_rt_out_of_the_final_round(final_round, excluded):
    # Given: an FDR step that accepts all precursors
    def fit_predict(features_df, **kwargs):
        return features_df.assign(qval=0.0)

    handler, fdr_manager = _fdr_handler(fit_predict)
    features_df, _ = _fdr_inputs()

    # When: the handler performs FDR in the final round or in a calibration round
    handler.perform_fdr(
        features_df,
        pd.DataFrame(),
        final_round=final_round,
    )

    # Then: only the final round excludes the final round features
    kwargs = fdr_manager.fit_predict.call_args.kwargs
    assert kwargs["excluded_columns"] == excluded


@pytest.mark.parametrize("train_on_best_candidate", [True, False])
def test_perform_fdr_passes_train_on_best_candidate(
    train_on_best_candidate,
):
    # Given: an FDR step that accepts all precursors
    def fit_predict(features_df, **kwargs):
        return features_df.assign(qval=0.0)

    handler, fdr_manager = _fdr_handler(fit_predict)
    features_df, _ = _fdr_inputs()

    # When: the handler performs FDR with the train on best candidate setting
    handler.perform_fdr(
        features_df,
        pd.DataFrame(),
        train_on_best_candidate=train_on_best_candidate,
    )

    # Then: the FDR step gets the setting
    kwargs = fdr_manager.fit_predict.call_args.kwargs
    assert kwargs["train_on_best_candidate"] is train_on_best_candidate


HANDLER = "alphadia.workflow.peptidecentric.rust.extraction_handler"


class _RecordingScoringParameters:
    """Stands in for alphadia_search_rs.ScoringParameters, which needs a release with the MS1 parameters."""

    def __init__(self):
        self.params = {}

    def update(self, params):
        self.params.update(params)


def _ms1_handler():
    """A handler on DIA data with MS1 scans and a library with isotopes, with four candidates: a rank-0 target, a
    rank-1 target, a rank-0 decoy and a second rank-0 target."""
    spectral_library = MagicMock(name="spectral_library", has_isotopes=True)
    spectral_library.precursor_mz_column = "mz_calibrated"
    spectral_library.get_precursor_df.return_value = pd.DataFrame(
        {
            "precursor_idx": [1, 2, 3],
            "decoy": [0, 1, 0],
            "mz_calibrated": [500.0, 600.0, 700.0],
        }
    )
    handler = RustExtractionHandler(
        {"search": {"top_k_fragments_scoring": 12}},
        OPTIMIZATION_CONTEXT,
        MagicMock(),
        MagicMock(),
        MagicMock(),
        MagicMock(name="dia_data", num_ms1_scans=261),
        spectral_library,
    )
    candidates = MagicMock(name="candidates")
    candidates.to_arrays.return_value = (
        np.array([1, 1, 2, 3], dtype=np.uint64),
        np.array([0, 1, 0, 0], dtype=np.uint64),
        np.array([3.0, 9.0, 8.0, 2.0], dtype=np.float32),
    )
    return handler, candidates, spectral_library


@patch(f"{HANDLER}.ScoringParameters", _RecordingScoringParameters)
@patch(f"{HANDLER}.fit_ms1_calibration")
@patch(f"{HANDLER}.to_features_df")
@patch(f"{HANDLER}.PeakGroupScoring")
def test_final_round_calibrates_the_ms1_mz_once_on_target_candidates(
    mock_scoring, mock_to_features_df, mock_fit
):
    # Given: a handler that can score the MS1 features and an MS1 calibration with a tolerance of 4.2 ppm
    handler, candidates, spectral_library = _ms1_handler()
    mock_scoring.return_value.score_ms1_calibration.return_value = {
        "precursor_idx": np.array([3, 1], dtype=np.uint64),
        "ms1_ppm_signed": np.array([1.0, 2.0], dtype=np.float32),
        "ms1_n_isotopes": np.array([3.0, 3.0], dtype=np.float32),
        "ms1_log_m0_apex": np.array([5.0, 5.0], dtype=np.float32),
        "ms1_iso_cosine": np.array([0.95, 0.95], dtype=np.float32),
    }
    estimator = MagicMock(name="ms1_estimator")
    mock_fit.return_value = Ms1Calibration(estimator, 4.2, 300, 1.05)

    # When: the final round scores the candidates two times
    handler.score_candidates(candidates, FeatureSet.Full)
    handler.score_candidates(candidates, FeatureSet.Full)

    # Then: the pre-pass ran once, on the rank-0 targets, at the pre-pass tolerance around the search m/z
    mock_scoring.return_value.score_ms1_calibration.assert_called_once()
    selected_idx, selected_rank = candidates.select.call_args.args
    assert sorted(selected_idx.tolist()) == [1, 3]
    assert selected_rank.tolist() == [0, 0]
    prepass_params = mock_scoring.call_args_list[0].args[0].params
    assert prepass_params["feature_set"] == FeatureSet.Calibration
    assert prepass_params["ms1_mass_tolerance"] == MS1_PREPASS_TOLERANCE_PPM
    matches = mock_fit.call_args.args[0]
    assert matches.mz.tolist() == [700.0, 500.0]
    # and the features are scored at the calibrated MS1 m/z and the fitted tolerance
    spectral_library.ms1_calibrated.assert_called_once_with(estimator)
    calibrated_library = spectral_library.ms1_calibrated.return_value
    assert handler._spectral_library is calibrated_library
    scoring_params = mock_scoring.call_args_list[-1].args[0].params
    assert scoring_params["feature_set"] == FeatureSet.Full
    assert scoring_params["ms1_mass_tolerance"] == pytest.approx(4.2)
    mock_scoring.return_value.score.assert_called_with(
        handler._dia_data, calibrated_library.speclib, candidates
    )


@patch(f"{HANDLER}.ScoringParameters", _RecordingScoringParameters)
@patch(f"{HANDLER}.to_features_df")
@patch(f"{HANDLER}.PeakGroupScoring")
def test_calibration_rounds_calibrate_no_ms1(mock_scoring, mock_to_features_df):
    # Given: a handler that can score the MS1 features
    handler, candidates, spectral_library = _ms1_handler()

    # When: a calibration round scores the candidates
    handler.score_candidates(candidates, FeatureSet.Calibration)

    # Then: no pre-pass and no MS1 calibration
    mock_scoring.return_value.score_ms1_calibration.assert_not_called()
    spectral_library.ms1_calibrated.assert_not_called()


@pytest.mark.parametrize(
    ("num_ms1_scans", "has_isotopes", "reason"),
    [(0, True, "no MS1 scans"), (261, False, "no isotope abundances")],
)
@patch(f"{HANDLER}.ScoringParameters", _RecordingScoringParameters)
@patch(f"{HANDLER}.to_features_df")
@patch(f"{HANDLER}.PeakGroupScoring")
def test_ms1_features_are_0_with_a_warning_when_they_cannot_be_scored(
    mock_scoring, mock_to_features_df, num_ms1_scans, has_isotopes, reason
):
    # Given: a handler on DIA data or a library that the MS1 features cannot use
    handler, candidates, spectral_library = _ms1_handler()
    handler._dia_data.num_ms1_scans = num_ms1_scans
    spectral_library.has_isotopes = has_isotopes

    # When: the final round scores the candidates
    handler.score_candidates(candidates, FeatureSet.Full)

    # Then: no pre-pass, the default MS1 tolerance of alphadia-search-rs, and a warning with the reason
    mock_scoring.return_value.score_ms1_calibration.assert_not_called()
    assert "ms1_mass_tolerance" not in mock_scoring.call_args.args[0].params
    message = handler._reporter.log_string.call_args.args[0]
    assert reason in message
