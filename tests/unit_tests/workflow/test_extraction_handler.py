"""Unit tests for the Rust extraction handler."""

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from alphadia_search_rs import CandidateCollection, FeatureSet, OptimizationContext

from alphadia.raw_data.alpharaw_wrapper import DEFAULT_VALUE_NO_MOBILITY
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
    """Create a handler on mock DIA data without MS1 scans or ion mobility and a mock spectral library."""
    return RustExtractionHandler(
        config,
        optimization_context,
        fdr_manager or MagicMock(),
        MagicMock(),
        MagicMock(),
        MagicMock(name="dia_data", has_ms1=False, has_mobility=False),
        MagicMock(name="spectral_library"),
    )


def test_add_columns_from_library_uses_the_search_columns_of_the_library():
    # Given: a calibrated library view and a handler on it
    spectral_library = MagicMock(name="spectral_library")
    spectral_library.rt_column = "rt_calibrated"
    spectral_library.precursor_mz_column = "mz_library"
    spectral_library.mobility_column = "mobility_library"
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
        {
            "search": {
                "top_k_fragments_selection": 12,
                "quant_window": 3,
                "selection_mobility_matched_filter": False,
            }
        },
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


@patch("alphadia.workflow.peptidecentric.rust.extraction_handler.PeakGroupSelection")
def test_select_candidates_passes_the_identified_precursors(mock_selection):
    # Given: a handler and the precursors that the calibration identified
    handler = _create_handler(
        {
            "search": {
                "top_k_fragments_selection": 12,
                "quant_window": 3,
                "selection_mobility_matched_filter": False,
            }
        }
    )
    identified_precursor_idx = np.array([3, 5])

    # When: the handler selects the candidates with a score cutoff and the identified precursors
    handler.select_candidates(
        score_cutoff=1.5, identified_precursor_idx=identified_precursor_idx
    )

    # Then: the selection gets the cutoff as a parameter and the identified precursors with the search
    assert mock_selection.call_args.args[0].score_cutoff == 1.5
    mock_selection.return_value.search.assert_called_once_with(
        handler._dia_data, handler._spectral_library.speclib, identified_precursor_idx
    )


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


@pytest.mark.parametrize("fragment_isotopes", [False, True])
def test_quantify_candidates_sets_the_fragment_isotopes_of_the_quantification(
    fragment_isotopes,
):
    # Given: a handler whose Rust quantification is patched
    handler = _create_handler({})
    module = "alphadia.workflow.peptidecentric.rust.extraction_handler"
    with (
        patch(f"{module}.QuantificationParameters") as mock_params_cls,
        patch(f"{module}.PeakGroupQuantification"),
        patch(
            f"{module}.parse_quantification", return_value=(MagicMock(), MagicMock())
        ),
        patch(f"{module}.CandidateScoring.merge_candidate_data"),
        patch.object(handler, "add_columns_from_library"),
    ):
        # When: the handler quantifies candidates with or without the fragment isotopes
        handler.quantify_candidates(
            MagicMock(), None, fragment_isotopes=fragment_isotopes
        )

    # Then: the quantification parameters get the value
    mock_params_cls.return_value.update.assert_any_call(
        {"fragment_isotopes": fragment_isotopes}
    )


HANDLER = "alphadia.workflow.peptidecentric.rust.extraction_handler"


class _RecordingScoringParameters:
    """Stands in for alphadia_search_rs.ScoringParameters, which needs a release with the MS1 parameters."""

    def __init__(self):
        self.params = {}

    def update(self, params):
        self.params.update(params)


def _ms1_handler():
    """A handler on DIA data with MS1 scans and a library with isotopes."""
    handler = _create_handler({"search": {"top_k_fragments_scoring": 12}})
    handler._dia_data.has_ms1 = True
    handler._spectral_library.has_isotopes = True
    return handler


@patch(f"{HANDLER}.ScoringParameters", _RecordingScoringParameters)
@patch(f"{HANDLER}.to_features_df")
@patch(f"{HANDLER}.PeakGroupScoring")
def test_score_candidates_extracts_the_ms1_at_the_ms1_error(
    mock_scoring, mock_to_features_df
):
    # Given: a handler whose optimization context has an MS1 error of 30 ppm
    handler = _ms1_handler()

    # When: the final round scores the candidates
    handler.score_candidates(MagicMock(name="candidates"), FeatureSet.Full)

    # Then: the MS1 tolerance is the MS1 error of the optimization context, and no warning is logged
    scoring_params = mock_scoring.call_args.args[0].params
    assert scoring_params["ms1_mass_tolerance"] == 30.0
    assert scoring_params["mass_tolerance"] == 7.5
    handler._reporter.log_string.assert_not_called()


@pytest.mark.parametrize(
    ("has_ms1", "has_isotopes", "reason"),
    [(False, True, "no MS1 scans"), (True, False, "no isotope abundances")],
)
@patch(f"{HANDLER}.ScoringParameters", _RecordingScoringParameters)
@patch(f"{HANDLER}.to_features_df")
@patch(f"{HANDLER}.PeakGroupScoring")
def test_ms1_features_are_0_with_a_warning_when_they_cannot_be_scored(
    mock_scoring, mock_to_features_df, has_ms1, has_isotopes, reason
):
    # Given: a handler on DIA data or a library that the MS1 features cannot use
    handler = _ms1_handler()
    handler._dia_data.has_ms1 = has_ms1
    handler._spectral_library.has_isotopes = has_isotopes

    # When: the final round scores the candidates
    handler.score_candidates(MagicMock(name="candidates"), FeatureSet.Full)

    # Then: a warning says why
    message = handler._reporter.log_string.call_args.args[0]
    assert reason in message


def _mobility_handler(
    *, has_mobility: bool, peak_tolerance: float = 0.0
) -> RustExtractionHandler:
    """A handler on DIA data with or without ion mobility."""
    handler = _create_handler(
        {
            "search": {
                "top_k_fragments_selection": 12,
                "top_k_fragments_scoring": 12,
                "quant_window": 3,
                "target_mobility_peak_tolerance": peak_tolerance,
                "selection_mobility_matched_filter": False,
            }
        }
    )
    handler._dia_data.has_mobility = has_mobility
    return handler


@pytest.mark.parametrize(
    ("has_mobility", "mobility_tolerance"), [(True, 0.1), (False, float("inf"))]
)
@patch(f"{HANDLER}.SelectionParameters", _RecordingScoringParameters)
@patch(f"{HANDLER}.ScoringParameters", _RecordingScoringParameters)
@patch(f"{HANDLER}.QuantificationParameters", _RecordingScoringParameters)
@patch(f"{HANDLER}.to_features_df")
@patch(f"{HANDLER}.PeakGroupQuantification")
@patch(f"{HANDLER}.PeakGroupScoring")
@patch(f"{HANDLER}.PeakGroupSelection")
def test_the_search_uses_the_mobility_error_only_for_data_with_mobility(
    mock_selection,
    mock_scoring,
    mock_quantification,
    _to_features_df,
    has_mobility,
    mobility_tolerance,
):
    # Given: a handler whose optimization context has a mobility error of 0.1
    handler = _mobility_handler(has_mobility=has_mobility)

    # When: the handler selects, scores and quantifies candidates
    handler.select_candidates(score_cutoff=None)
    handler.score_candidates(MagicMock(name="candidates"), FeatureSet.Full)
    with (
        patch(f"{HANDLER}.parse_quantification", return_value=(MagicMock(), None)),
        patch.object(handler, "add_columns_from_library"),
    ):
        handler.quantify_candidates(MagicMock(name="candidates"), None)

    # Then: each step gets the mobility error as mobility tolerance, and no mobility restriction without mobility
    for mock_step in [mock_selection, mock_scoring, mock_quantification]:
        params = mock_step.call_args.args[0].params
        assert params["mobility_tolerance"] == mobility_tolerance


@pytest.mark.parametrize(
    ("has_mobility", "peak_tolerance", "fwhm_mobility", "expected"),
    [
        (True, 0.015, 0.02, 0.015),
        (True, 0.0, 0.02, 0.01),
        (True, -1.0, -1.0, float("inf")),
        (False, 0.015, 0.02, float("inf")),
    ],
)
@patch(f"{HANDLER}.SelectionParameters", _RecordingScoringParameters)
@patch(f"{HANDLER}.PeakGroupSelection")
def test_selection_scores_mobility_windows_of_the_peak_tolerance_only_for_data_with_mobility(
    mock_selection, has_mobility, peak_tolerance, fwhm_mobility, expected
):
    # Given: a handler with a mobility peak tolerance in the config and a mobility peak width from calibration
    handler = _mobility_handler(
        has_mobility=has_mobility, peak_tolerance=peak_tolerance
    )
    handler._optimization_context = OptimizationContext(
        **{**OPTIMIZATION_CONTEXT_PARAMS, "fwhm_mobility": fwhm_mobility}
    )

    # When: the handler selects candidates
    handler.select_candidates(score_cutoff=None)

    # Then: selection gets the fixed tolerance, half the peak width for automatic optimization, and one window
    # without a peak width or without mobility
    params = mock_selection.call_args.args[0].params
    assert params["mobility_peak_tolerance"] == expected


@pytest.mark.parametrize("has_mobility", [True, False])
def test_add_columns_from_library_keeps_the_observed_mobility_of_data_with_mobility(
    has_mobility,
):
    # Given: scored precursors with an observed mobility
    handler = _mobility_handler(has_mobility=has_mobility)
    precursor_df = pd.DataFrame(
        {"precursor_idx": [1], "rank": [0], "mobility_observed": [0.85]}
    )

    # When: the handler adds the library columns
    with patch(
        f"{HANDLER}.CandidateScoring.merge_precursor_data",
        side_effect=lambda df, *args, **kwargs: df.assign(mz_library=500.0),
    ):
        precursor_df = handler.add_columns_from_library(precursor_df)

    # Then: data with mobility keeps the observed mobility, other data gets the placeholder
    expected = 0.85 if has_mobility else DEFAULT_VALUE_NO_MOBILITY
    assert precursor_df["mobility_observed"].tolist() == [expected]


def test_quantify_candidates_takes_the_observed_mobility_of_the_scoring():
    # Given: post-FDR precursors with an observed mobility and peak width, and data with mobility
    handler = _mobility_handler(has_mobility=True)
    precursor_fdr_df = pd.DataFrame(
        {
            "precursor_idx": [1],
            "rank": [0],
            "qval": [0.001],
            "proba": [0.01],
            "fwhm_rt": [3.0],
            "mobility_observed": [0.85],
            "mobility_fwhm_observed": [0.02],
        }
    )
    quantified_df = pd.DataFrame({"precursor_idx": [1], "rank": [0]})

    # When: the candidates are quantified
    with (
        patch(f"{HANDLER}.QuantificationParameters"),
        patch(f"{HANDLER}.PeakGroupQuantification"),
        patch(f"{HANDLER}.parse_quantification", return_value=(quantified_df, None)),
        patch.object(handler, "add_columns_from_library", side_effect=lambda df: df),
    ):
        precursor_df, _ = handler.quantify_candidates(
            MagicMock(name="candidates"), precursor_fdr_df
        )

    # Then: the quantified precursor has the observed mobility and peak width of its scoring
    assert precursor_df["mobility_observed"].tolist() == [0.85]
    assert precursor_df["fwhm_mobility"].tolist() == [0.02]


@pytest.mark.parametrize(
    ("has_mobility", "expected"), [(True, [0.02]), (False, [-1.0])]
)
def test_the_observed_mobility_peak_width_is_the_fwhm_mobility_only_for_data_with_mobility(
    has_mobility, expected
):
    # Given: calibration precursors with the placeholder width and the observed width of scoring
    handler = _mobility_handler(has_mobility=has_mobility)
    precursor_df = pd.DataFrame(
        {"fwhm_mobility": [-1.0], "mobility_fwhm_observed": [0.02]}
    )

    # When: the observed width is taken
    result = handler.with_observed_mobility_peak_width(precursor_df)

    # Then: data with mobility has the observed width, other data keeps the placeholder
    assert result["fwhm_mobility"].tolist() == expected


@pytest.mark.parametrize("configured", [True, False])
@patch(f"{HANDLER}.SelectionParameters", _RecordingScoringParameters)
@patch(f"{HANDLER}.PeakGroupSelection")
def test_selection_gets_the_mobility_matched_filter_setting(mock_selection, configured):
    # Given: a handler with the matched filter setting in the config
    handler = _mobility_handler(has_mobility=True)
    handler._config["search"]["selection_mobility_matched_filter"] = configured

    # When: the handler selects candidates
    handler.select_candidates(score_cutoff=None)

    # Then: selection gets the setting
    assert (
        mock_selection.call_args.args[0].params["mobility_matched_filter"] is configured
    )


@pytest.mark.parametrize(
    ("has_mobility", "expected"), [(True, 0.0075), (False, float("inf"))]
)
@patch(f"{HANDLER}.ScoringParameters", _RecordingScoringParameters)
@patch(f"{HANDLER}.QuantificationParameters", _RecordingScoringParameters)
@patch(f"{HANDLER}.to_features_df")
@patch(f"{HANDLER}.PeakGroupQuantification")
@patch(f"{HANDLER}.PeakGroupScoring")
def test_scoring_and_quantification_refine_the_mobility_window_by_the_peak_tolerance(
    mock_scoring, mock_quantification, _to_features_df, has_mobility, expected
):
    # Given: a handler with a mobility peak tolerance of 0.0075, on data with or without mobility
    handler = _mobility_handler(has_mobility=has_mobility, peak_tolerance=0.0075)

    # When: the handler scores and quantifies candidates
    handler.score_candidates(MagicMock(name="candidates"), FeatureSet.Full)
    with (
        patch(f"{HANDLER}.parse_quantification", return_value=(MagicMock(), None)),
        patch.object(handler, "add_columns_from_library"),
    ):
        handler.quantify_candidates(MagicMock(name="candidates"), None)

    # Then: both steps refine the mobility window by the peak tolerance, and not at all without mobility
    for mock_step in [mock_scoring, mock_quantification]:
        assert (
            mock_step.call_args.args[0].params["mobility_refine_tolerance"] == expected
        )


@pytest.mark.parametrize(
    ("feature_set", "trims_the_heap"),
    [(FeatureSet.Calibration, False), (FeatureSet.Full, True)],
)
@patch(f"{HANDLER}.release_memory")
@patch(f"{HANDLER}.trim_heap")
@patch(f"{HANDLER}.to_features_df")
@patch(f"{HANDLER}.PeakGroupScoring")
def test_score_candidates_trims_the_heap_only_after_the_full_scoring(  # noqa: PLR0913 # the patched functions
    mock_scoring,
    mock_to_features_df,
    mock_trim_heap,
    mock_release_memory,
    feature_set,
    trims_the_heap,
):
    # Given: a handler
    handler = _create_handler({"search": {"top_k_fragments_scoring": 12}})

    # When: the handler scores the candidates with the feature set
    handler.score_candidates(MagicMock(name="candidates"), feature_set)

    # Then: only the full scoring gives the free heap memory back, before and after the features table is built
    assert mock_trim_heap.called == trims_the_heap
    assert mock_release_memory.called == trims_the_heap
