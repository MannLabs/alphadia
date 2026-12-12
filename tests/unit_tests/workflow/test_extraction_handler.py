"""Unit tests for the Rust extraction handler."""

from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
from alphadia_search_rs import FeatureSet, OptimizationContext

from alphadia.workflow.peptidecentric.rust.extraction_handler import (
    RustExtractionHandler,
    quantification_cycles,
)
from alphadia.workflow.peptidecentric.rust.mapper import (
    FINAL_ROUND_EXCLUDED_FEATURES,
)

SPECLIB_TO_RUST = (
    "alphadia.workflow.peptidecentric.rust.extraction_handler.speclib_to_rust"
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
    """Create a handler on mock DIA data and a mock spectral library, with the library conversion patched."""
    with patch(SPECLIB_TO_RUST, return_value=MagicMock(name="speclib_rust")):
        return RustExtractionHandler(
            config,
            optimization_context,
            fdr_manager or MagicMock(),
            MagicMock(),
            MagicMock(),
            MagicMock(name="dia_data"),
            MagicMock(name="spectral_library"),
        )


@patch(SPECLIB_TO_RUST)
def test_converts_the_library_once_at_construction(mock_speclib_to_rust):
    # Given: a spectral library and the columns of the current calibration state
    column_name_handler = MagicMock()
    column_name_handler.get_rt_column.return_value = "rt_calibrated"
    column_name_handler.get_precursor_mz_column.return_value = "mz_calibrated"
    column_name_handler.get_fragment_mz_column.return_value = "mz_library"
    spectral_library = MagicMock(name="spectral_library")

    # When: the test creates the handler
    handler = RustExtractionHandler(
        {},
        OPTIMIZATION_CONTEXT,
        MagicMock(),
        MagicMock(),
        column_name_handler,
        MagicMock(name="dia_data"),
        spectral_library,
    )

    # Then: the handler converts the library with these columns and keeps the result
    mock_speclib_to_rust.assert_called_once_with(
        spectral_library,
        rt_column="rt_calibrated",
        precursor_mz_column="mz_calibrated",
        fragment_mz_column="mz_library",
    )
    assert handler._speclib_rust is mock_speclib_to_rust.return_value


@pytest.mark.parametrize("feature_set", [FeatureSet.Calibration, FeatureSet.Full])
@patch("alphadia.workflow.peptidecentric.rust.extraction_handler.to_features_df")
@patch("alphadia.workflow.peptidecentric.rust.extraction_handler.PeakGroupScoring")
@patch("alphadia.workflow.peptidecentric.rust.extraction_handler.candidates_to_rust")
def test_score_candidates_returns_the_scored_features(
    mock_candidates_to_rust, mock_scoring, mock_to_features_df, feature_set
):
    # Given: a handler with a configured top k fragments value
    config = {"search": {"top_k_fragments_scoring": 12}}
    handler = _create_handler(config)

    # When: the handler scores the candidates with the feature set
    features_df = handler.score_candidates(MagicMock(), feature_set)

    # Then: the scoring parameters use the config, the feature set and the optimization context
    scoring_params = mock_scoring.call_args.args[0]
    assert scoring_params.top_k_fragments == 12
    assert scoring_params.feature_set == feature_set
    assert scoring_params.mass_tolerance == 7.5
    mock_scoring.return_value.score.assert_called_once_with(
        handler._dia_data, handler._speclib_rust, mock_candidates_to_rust.return_value
    )
    mock_to_features_df.assert_called_once_with(
        mock_scoring.return_value.score.return_value, handler._spectral_library
    )
    assert features_df is mock_to_features_df.return_value


@patch("alphadia.workflow.peptidecentric.rust.extraction_handler.parse_candidates")
@patch("alphadia.workflow.peptidecentric.rust.extraction_handler.PeakGroupSelection")
def test_select_candidates_passes_the_rt_prior_of_the_optimization_context(
    mock_selection, mock_parse_candidates
):
    # Given: a handler whose optimization context has an RT prior with scale 20 s and 5 degrees of freedom
    handler = _create_handler(
        {"search": {"top_k_fragments_selection": 12, "quant_window": 3}},
        optimization_context=OptimizationContext(
            **OPTIMIZATION_CONTEXT_PARAMS, rt_prior=(20.0, 5.0)
        ),
    )

    # When: the handler selects the candidates
    handler._select_candidates()

    # Then: the selection uses the RT prior
    selection_params = mock_selection.call_args.args[0]
    assert selection_params.rt_prior == (20.0, 5.0)


EXTRACTION_HANDLER = "alphadia.workflow.peptidecentric.rust.extraction_handler"


@pytest.mark.parametrize(
    ("quant_tolerance_ppm", "expected_window_ppm"),
    [
        (30.0, 30.0),  # the window derived from the peak width measured on the file
        (None, 11.25),  # no measurement: 1.5 x the MS2 tolerance of the search (7.5 ppm)
    ],
)
@patch(f"{EXTRACTION_HANDLER}.CandidateScoring")
@patch(f"{EXTRACTION_HANDLER}.parse_quantification")
@patch(f"{EXTRACTION_HANDLER}.PeakGroupQuantification")
@patch(f"{EXTRACTION_HANDLER}.QuantificationParameters")
@patch(f"{EXTRACTION_HANDLER}.candidates_to_rust")
def test_quantify_candidates_passes_background_subtraction_and_intensity_window(
    mock_candidates_to_rust,
    mock_quant_params,
    mock_quantification,
    mock_parse_quantification,
    mock_candidate_scoring,
    quant_tolerance_ppm,
    expected_window_ppm,
):
    # Given: a handler with an MS2 tolerance of 7.5 ppm and a fallback window of 1.5 MS2 tolerances
    handler = _create_handler(
        {
            "search": {
                "quant_background_subtraction": True,
                "quant_tolerance_factor": 1.5,
            }
        }
    )
    handler._quant_tolerance_ppm = quant_tolerance_ppm
    mock_parse_quantification.return_value = (MagicMock(), MagicMock())

    # When: the handler quantifies candidates
    with patch.object(handler, "add_columns_from_library"):
        handler.quantify_candidates(MagicMock(), None)

    # Then: the backend gets the background subtraction and the intensity window
    update = mock_quant_params.return_value.update.call_args_list[0].args[0]
    assert update["background_subtraction"] is True
    assert update["intensity_tolerance_ppm"] == pytest.approx(expected_window_ppm)


@pytest.mark.parametrize(
    ("margin", "expected_updates"),
    [
        (0.0, 1),  # windows of the search: the backend is not told anything about the Q1 range
        (2.5, 2),  # widened by 2.5 Th on each side, for the intensity
    ],
)
@patch(f"{EXTRACTION_HANDLER}.CandidateScoring")
@patch(f"{EXTRACTION_HANDLER}.parse_quantification")
@patch(f"{EXTRACTION_HANDLER}.PeakGroupQuantification")
@patch(f"{EXTRACTION_HANDLER}.QuantificationParameters")
@patch(f"{EXTRACTION_HANDLER}.candidates_to_rust")
def test_quantify_candidates_passes_the_isolation_margin_of_the_intensity(
    mock_candidates_to_rust,
    mock_quant_params,
    mock_quantification,
    mock_parse_quantification,
    mock_candidate_scoring,
    margin,
    expected_updates,
):
    # Given: a handler whose quantification reads a Q1 range wider than the isolation windows by `margin`
    handler = _create_handler(
        {
            "search": {
                "quant_background_subtraction": True,
                "quant_tolerance_factor": 1.5,
                "quant_rt_fwhm_factor": 0.0,
            }
        }
    )
    handler._quant_tolerance_ppm = 30.0
    handler._quant_isolation_margin = margin
    mock_parse_quantification.return_value = (MagicMock(), MagicMock())

    # When: the handler quantifies the reported precursors (the call after the final FDR)
    with patch.object(handler, "add_columns_from_library"):
        handler.quantify_candidates(MagicMock(), MagicMock(name="precursor_fdr_df"))

    # Then: the backend gets the margin on both sides, and only when there is one
    updates = [c.args[0] for c in mock_quant_params.return_value.update.call_args_list]
    assert len(updates) == expected_updates
    if margin > 0:
        assert updates[1] == {
            "intensity_isolation_margin_lower": margin,
            "intensity_isolation_margin_upper": margin,
        }


@patch(f"{EXTRACTION_HANDLER}.CandidateScoring")
@patch(f"{EXTRACTION_HANDLER}.parse_quantification")
@patch(f"{EXTRACTION_HANDLER}.PeakGroupQuantification")
@patch(f"{EXTRACTION_HANDLER}.QuantificationParameters")
@patch(f"{EXTRACTION_HANDLER}.candidates_to_rust")
def test_quantify_candidates_keeps_the_ranges_of_the_search_before_the_final_fdr(
    mock_candidates_to_rust,
    mock_quant_params,
    mock_quantification,
    mock_parse_quantification,
    mock_candidate_scoring,
):
    # Given: a handler with a wider Q1 range, a Q1 baseline and an elution-width range for the quantification
    handler = _create_handler(
        {
            "search": {
                "quant_background_subtraction": True,
                "quant_tolerance_factor": 1.5,
                "quant_rt_fwhm_factor": 2.5,
            }
        }
    )
    handler._quant_tolerance_ppm = 30.0
    handler._quant_isolation_margin = 2.0
    handler._quant_isolation_flank = 1.5
    mock_parse_quantification.return_value = (MagicMock(), MagicMock())

    # When: candidates are quantified inside the search (calibration rounds, fragment competition)
    with patch.object(handler, "add_columns_from_library"):
        handler.quantify_candidates(MagicMock(), None)

    # Then: only the settings of the search reach the backend, so identifications cannot depend on the new ranges
    updates = [c.args[0] for c in mock_quant_params.return_value.update.call_args_list]
    assert updates == [
        {"background_subtraction": True, "intensity_tolerance_ppm": 30.0}
    ]
    mock_quantification.return_value.elution_fwhm.assert_not_called()


@patch(f"{EXTRACTION_HANDLER}.CandidateScoring")
@patch(f"{EXTRACTION_HANDLER}.parse_quantification")
@patch(f"{EXTRACTION_HANDLER}.PeakGroupQuantification")
@patch(f"{EXTRACTION_HANDLER}.QuantificationParameters")
@patch(f"{EXTRACTION_HANDLER}.candidates_to_rust")
def test_quantify_candidates_sets_the_cycles_from_the_elution_width_of_the_run(
    mock_candidates_to_rust,
    mock_quant_params,
    mock_quantification,
    mock_parse_quantification,
    mock_candidate_scoring,
):
    # Given: a run whose confident precursors elute with a FWHM of 4.4 cycles (unmeasurable ones report 0)
    handler = _create_handler(
        {
            "search": {
                "quant_background_subtraction": True,
                "quant_tolerance_factor": 1.5,
                "quant_rt_fwhm_factor": 2.5,
            }
        }
    )
    handler._quant_tolerance_ppm = 30.0
    handler._quant_isolation_flank = 1.5
    n = 60
    candidates_df = pd.DataFrame({"precursor_idx": range(n), "rank": 0})
    precursor_fdr_df = pd.DataFrame(
        {
            "precursor_idx": range(n),
            "rank": 0,
            "qval": 0.001,
            "proba": 0.01,
            "decoy": 0,
            "fwhm_rt": 1.0,
        }
    )
    mock_quantification.return_value.elution_fwhm.return_value = [4.4] * 55 + [0.0] * 5
    mock_parse_quantification.return_value = (MagicMock(), MagicMock())

    # When: the reported precursors are quantified
    with patch.object(handler, "add_columns_from_library"):
        handler.quantify_candidates(candidates_df, precursor_fdr_df)

    # Then: 2.5 x 4.4 = 11 cycles are summed and the off-peak level comes from the 16 cycles beyond, and the Q1
    # baseline is passed on
    updates = [c.args[0] for c in mock_quant_params.return_value.update.call_args_list]
    assert {"intensity_isolation_flank": 1.5} in updates
    assert updates[-1] == {
        "quant_half_width": pytest.approx(5.0),
        "background_inner_cycles": 6,
        "background_outer_cycles": 21,
    }


@patch(f"{EXTRACTION_HANDLER}.CandidateScoring")
@patch(f"{EXTRACTION_HANDLER}.parse_quantification")
@patch(f"{EXTRACTION_HANDLER}.PeakGroupQuantification")
@patch(f"{EXTRACTION_HANDLER}.QuantificationParameters")
@patch(f"{EXTRACTION_HANDLER}.candidates_to_rust")
def test_quantify_candidates_takes_the_rt_factor_of_the_raw_data_type_before_the_search_config(
    mock_candidates_to_rust,
    mock_quant_params,
    mock_quantification,
    mock_parse_quantification,
    mock_candidate_scoring,
):
    # Given: a search config that asks for the fixed cycles and a raw data type that sets 2 x the elution FWHM
    handler = _create_handler(
        {
            "search": {
                "quant_background_subtraction": True,
                "quant_tolerance_factor": 1.5,
                "quant_rt_fwhm_factor": 0.0,
            }
        }
    )
    handler._quant_tolerance_ppm = 30.0
    handler._quant_rt_fwhm_factor = 2.0
    n = 60
    candidates_df = pd.DataFrame({"precursor_idx": range(n), "rank": 0})
    precursor_fdr_df = pd.DataFrame(
        {
            "precursor_idx": range(n),
            "rank": 0,
            "qval": 0.001,
            "proba": 0.01,
            "decoy": 0,
            "fwhm_rt": 1.0,
        }
    )
    mock_quantification.return_value.elution_fwhm.return_value = [4.0] * n
    mock_parse_quantification.return_value = (MagicMock(), MagicMock())

    # When: the reported precursors are quantified
    with patch.object(handler, "add_columns_from_library"):
        handler.quantify_candidates(candidates_df, precursor_fdr_df)

    # Then: 2 x 4 = 8 cycles are summed
    updates = [c.args[0] for c in mock_quant_params.return_value.update.call_args_list]
    assert updates[-1] == {
        "quant_half_width": pytest.approx(3.5),
        "background_inner_cycles": 5,
        "background_outer_cycles": 20,
    }


@pytest.mark.parametrize(
    ("fwhm_cycles", "factor", "expected_half_width", "expected_inner"),
    [
        (1.57, 2.5, 1.4625, 3),  # 32.8 min ZT Scan runs: 3.9 and 4.1 cycles, not 3 and 5
        (1.64, 2.5, 1.55, 3),
        (4.4, 2.5, 5.0, 6),  # 11 cycles
        (0.5, 2.5, 1.0, 2),  # never fewer than 3 cycles
    ],
)
def test_quantification_cycles_follows_the_width_without_rounding(
    fwhm_cycles, factor, expected_half_width, expected_inner
):
    # When: the cycles are derived from an elution width
    cycles = quantification_cycles(fwhm_cycles, factor)

    # Then: the range is factor x width (edge cycles counted in part) and the off-peak cycles start beyond it
    assert cycles == {
        "quant_half_width": pytest.approx(expected_half_width),
        "background_inner_cycles": expected_inner,
        "background_outer_cycles": expected_inner + 15,
    }


def _fdr_handler(fit_predict):
    config = {"fdr": {"competitive_scoring": True, "fdr": 0.01}}
    fdr_manager = MagicMock(name="fdr_manager")
    fdr_manager.fit_predict.side_effect = fit_predict
    return _create_handler(config, fdr_manager=fdr_manager), fdr_manager


def _fdr_inputs():
    features_df = pd.DataFrame({"precursor_idx": [1, 2, 3], "rank": [0, 0, 1]})
    candidates_df = pd.DataFrame(
        {"precursor_idx": [1, 2, 3], "rank": [0, 0, 1], "score": [3.0, 2.0, 1.0]}
    )
    return features_df, candidates_df


def test_perform_fdr_and_filter_candidates_quantifies_only_the_competing_candidates():
    # Given: an FDR step that asks for the fragments of precursors 1 and 3 only
    received = {}

    def fit_predict(features_df, **kwargs):
        received["features_df"] = features_df.copy()
        received["fragments"] = kwargs["fragment_provider"](
            features_df[features_df["precursor_idx"] != 2]
        )
        return features_df.assign(qval=[0.0, 0.5, 0.0])

    handler, _ = _fdr_handler(fit_predict)
    features_df, candidates_df = _fdr_inputs()
    fragments_df = pd.DataFrame({"precursor_idx": [1, 3], "mz_observed": [1.0, 2.0]})

    # When: the handler performs FDR without given fragments
    with patch.object(
        handler, "quantify_candidates", return_value=(None, fragments_df)
    ) as mock_quantify:
        candidates_filtered, precursor_fdr_df = (
            handler.perform_fdr_and_filter_candidates(features_df, candidates_df)
        )

    # Then: the handler quantifies only the competing candidates, the FDR step gets their fragments and the FDR result filters the candidates
    quantified = mock_quantify.call_args.args[0]
    assert quantified[["precursor_idx", "rank"]].values.tolist() == [[1, 0], [3, 1]]
    assert "_candidate_idx" not in quantified.columns
    assert mock_quantify.call_args.args[1] is None
    assert received["fragments"] is fragments_df
    assert candidates_filtered["precursor_idx"].tolist() == [1, 3]
    assert precursor_fdr_df["precursor_idx"].tolist() == [1, 3]


def test_perform_fdr_and_filter_candidates_uses_given_fragments():
    # Given: fragments of all candidates, as the optimization rounds have them
    def fit_predict(features_df, **kwargs):
        return features_df.assign(qval=0.0)

    handler, fdr_manager = _fdr_handler(fit_predict)
    features_df, candidates_df = _fdr_inputs()
    fragments_df = pd.DataFrame({"precursor_idx": [1], "mz_observed": [1.0]})

    # When: the handler performs FDR with these fragments
    handler.perform_fdr_and_filter_candidates(
        features_df,
        candidates_df,
        df_fragments=fragments_df,
    )

    # Then: the FDR step gets them directly and no provider
    kwargs = fdr_manager.fit_predict.call_args.kwargs
    assert kwargs["df_fragments"] is fragments_df
    assert kwargs["fragment_provider"] is None


@pytest.mark.parametrize(
    ("final_round", "excluded"),
    [(False, ()), (True, FINAL_ROUND_EXCLUDED_FEATURES)],
)
def test_perform_fdr_and_filter_candidates_leaves_fwhm_rt_out_of_the_final_round(
    final_round, excluded
):
    # Given: an FDR step that accepts all precursors
    def fit_predict(features_df, **kwargs):
        return features_df.assign(qval=0.0)

    handler, fdr_manager = _fdr_handler(fit_predict)
    features_df, candidates_df = _fdr_inputs()

    # When: the handler performs FDR in the final round or in a calibration round
    handler.perform_fdr_and_filter_candidates(
        features_df,
        candidates_df,
        df_fragments=pd.DataFrame(),
        final_round=final_round,
    )

    # Then: only the final round excludes the final round features
    kwargs = fdr_manager.fit_predict.call_args.kwargs
    assert kwargs["excluded_columns"] == excluded


@pytest.mark.parametrize("train_on_best_candidate", [True, False])
def test_perform_fdr_and_filter_candidates_passes_train_on_best_candidate(
    train_on_best_candidate,
):
    # Given: an FDR step that accepts all precursors
    def fit_predict(features_df, **kwargs):
        return features_df.assign(qval=0.0)

    handler, fdr_manager = _fdr_handler(fit_predict)
    features_df, candidates_df = _fdr_inputs()

    # When: the handler performs FDR with the train on best candidate setting
    handler.perform_fdr_and_filter_candidates(
        features_df,
        candidates_df,
        df_fragments=pd.DataFrame(),
        train_on_best_candidate=train_on_best_candidate,
    )

    # Then: the FDR step gets the setting
    kwargs = fdr_manager.fit_predict.call_args.kwargs
    assert kwargs["train_on_best_candidate"] is train_on_best_candidate
