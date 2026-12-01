"""Unit tests for the Rust extraction handler."""

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from alphadia_search_rs import CandidateCollection, FeatureSet, OptimizationContext

from alphadia.calibration.ms1_calibration import (
    FALLBACK_TOLERANCE_PPM,
    MS1_PREPASS_TOLERANCE_PPM,
)
from alphadia.workflow.peptidecentric.rust.extraction_handler import (
    RustExtractionHandler,
)
from alphadia.workflow.peptidecentric.rust.mapper import (
    FINAL_ROUND_EXCLUDED_FEATURES,
    MS1_ISOTOPE_COLUMNS,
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
    """Create a handler on mock DIA data and a mock spectral library."""
    return RustExtractionHandler(
        config,
        optimization_context,
        fdr_manager or MagicMock(),
        MagicMock(),
        MagicMock(),
        MagicMock(name="dia_data"),
        MagicMock(name="spectral_library"),
        raw_data_has_ms1=True,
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
        raw_data_has_ms1=True,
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
    config = {
        "search": {
            "top_k_fragments_scoring": 12,
            "ms1_features": False,
            "detection_features": False,
        }
    }
    handler = _create_handler(config)

    candidates = MagicMock(name="candidates")

    # When: the handler scores the candidates with the feature set
    features_df = handler.score_candidates(candidates, feature_set)

    # Then: the scoring parameters use the config, the feature set and the optimization context
    scoring_params = mock_scoring.call_args.args[0]
    assert scoring_params.top_k_fragments == 12
    assert scoring_params.feature_set == feature_set
    assert scoring_params.mass_tolerance == 7.5
    assert scoring_params.detection_features is False
    mock_scoring.return_value.score.assert_called_once_with(
        handler._dia_data,
        handler._spectral_library.speclib,
        candidates,
    )
    mock_to_features_df.assert_called_once_with(
        mock_scoring.return_value.score.return_value,
        handler._spectral_library,
        unscored_feature_groups=["ms1_features", "detection_features"],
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


# The MS1 and detection features of the final round

HANDLER = "alphadia.workflow.peptidecentric.rust.extraction_handler"


def _precursor_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "precursor_idx": [0, 1, 2],
            "elution_group_idx": [5, 5, 9],
            "decoy": [0, 1, 1],
            "charge": [2, 2, 3],
            "mz_library": [500.0, 507.0, 610.0],
            "rt": [10.0, 10.0, 20.0],
            "i_0": [1.0, 1.0, 1.0],
            "i_1": [0.6, 0.7, 0.8],
            "i_2": [0.2, 0.3, 0.4],
            "i_3": [0.05, 0.1, 0.1],
            "channel": 0,
            "proteins": "P",
        }
    )


class _RecordingScoringParameters:
    """Stands in for alphadia_search_rs.ScoringParameters, which needs a release with the MS1 parameters."""

    def __init__(self):
        self.params = {}

    def update(self, params):
        self.params.update(params)


class _FakeRustSpectralLibrary:
    """Stands in for a `RustSpectralLibrary` view with the precursors of `precursor_df`."""

    def __init__(self, precursor_df: pd.DataFrame):
        self._precursor_df = precursor_df
        self.speclib = MagicMock(name="speclib")
        self.precursor_mz_column = "mz_library"
        self.rt_column = "rt"

    @property
    def columns(self) -> list[str]:
        return list(self._precursor_df.columns)

    def get_precursor_df(self, precursor_idx=None, columns=None) -> pd.DataFrame:
        df = self._precursor_df
        if precursor_idx is not None:
            df = df[df["precursor_idx"].isin(precursor_idx)]
        return df[["precursor_idx", *(columns or [])]]


def _handler(
    ms1_features: bool = True,  # noqa: FBT001, FBT002
    detection_features: bool = False,  # noqa: FBT001, FBT002
    *,
    has_ms1: bool = True,
    precursor_df: pd.DataFrame | None = None,
    reporter: MagicMock | None = None,
) -> RustExtractionHandler:
    config = {
        "search": {
            "top_k_fragments_scoring": 12,
            "ms1_features": ms1_features,
            "detection_features": detection_features,
        }
    }
    return RustExtractionHandler(
        config,
        OPTIMIZATION_CONTEXT,
        MagicMock(),
        reporter or MagicMock(),
        MagicMock(name="column_name_handler"),
        MagicMock(name="dia_data"),
        _FakeRustSpectralLibrary(
            _precursor_df() if precursor_df is None else precursor_df
        ),
        raw_data_has_ms1=has_ms1,
    )


def _candidates() -> CandidateCollection:
    n = 4
    return CandidateCollection.from_arrays(
        [0, 1, 2, 0],
        [0, 0, 0, 1],
        [3.0, 9.0, 8.0, 7.0],
        *([[0] * n] * 3),
        *([[1] * n] * 3),
    )


@patch(f"{HANDLER}.ScoringParameters", _RecordingScoringParameters)
@patch(f"{HANDLER}.to_features_df")
@patch(f"{HANDLER}.with_ms1_isotopes")
@patch(f"{HANDLER}.PeakGroupScoring")
def test_score_candidates_calibrates_ms1_once_on_target_candidates(
    mock_scoring,
    mock_with_ms1_isotopes,
    mock_to_features_df,
):
    # given: the pre-pass finds no strict candidates, so the calibration falls back to no correction
    handler = _handler()
    mock_scoring.return_value.score_ms1_calibration.return_value = {
        "precursor_idx": np.array([0]),
        "rank": np.array([0]),
        "ms1_ppm_signed": np.array([0.0]),
        "ms1_n_isotopes": np.array([0.0]),
        "ms1_log_m0_apex": np.array([0.0]),
        "ms1_iso_cosine": np.array([0.0]),
    }

    # when
    for _ in range(2):
        handler.score_candidates(_candidates(), FeatureSet.Full)

    # then: the pre-pass extracts the MS1 of the rank-0 targets only, once, on the view with uncalibrated isotopes
    mock_scoring.return_value.score_ms1_calibration.assert_called_once()
    prepass_args = mock_scoring.return_value.score_ms1_calibration.call_args.args
    precursor_idx, rank, *_ = prepass_args[2].to_arrays()
    assert (precursor_idx.tolist(), rank.tolist()) == ([0], [0])
    assert mock_with_ms1_isotopes.call_count == 2
    assert prepass_args[1] is mock_with_ms1_isotopes.return_value.speclib
    # and the extraction scores the view with the calibrated isotopes
    assert all(
        c.args[1] is mock_with_ms1_isotopes.return_value.speclib
        for c in mock_scoring.return_value.score.call_args_list
    )
    # and the extraction uses the fallback tolerance, with the MS1 features kept
    params = [c.args[0].params for c in mock_scoring.call_args_list]
    assert [p["ms1_mass_tolerance"] for p in params] == [
        MS1_PREPASS_TOLERANCE_PPM,
        FALLBACK_TOLERANCE_PPM,
        FALLBACK_TOLERANCE_PPM,
    ]
    assert [p["detection_features"] for p in params] == [False, False, False]
    assert [p["feature_set"] for p in params] == [
        FeatureSet.Calibration,
        FeatureSet.Full,
        FeatureSet.Full,
    ]
    assert mock_to_features_df.call_args.kwargs == {
        "unscored_feature_groups": ["detection_features"]
    }


@pytest.mark.parametrize("ms1_features", [True, False])
@patch(f"{HANDLER}.ScoringParameters", _RecordingScoringParameters)
@patch(f"{HANDLER}.to_features_df")
@patch(f"{HANDLER}.with_ms1_isotopes")
@patch(f"{HANDLER}.PeakGroupScoring")
def test_calibration_rounds_and_runs_without_the_flags_score_no_ms1_or_detection(
    mock_scoring,
    mock_with_ms1_isotopes,
    mock_to_features_df,
    ms1_features,
):
    # given: the flags on for the calibration round, off for the final round
    handler = _handler(ms1_features=ms1_features, detection_features=ms1_features)
    feature_set = FeatureSet.Calibration if ms1_features else FeatureSet.Full

    # when
    handler.score_candidates(_candidates(), feature_set)

    # then: no pre-pass, no isotopes, no MS1 tolerance, no detection and no MS1 or detection columns
    mock_with_ms1_isotopes.assert_not_called()
    assert mock_scoring.call_count == 1
    params = mock_scoring.call_args.args[0].params
    assert "ms1_mass_tolerance" not in params
    assert params["detection_features"] is False
    assert mock_to_features_df.call_args.kwargs == {
        "unscored_feature_groups": ["ms1_features", "detection_features"]
    }


@patch(f"{HANDLER}.ScoringParameters", _RecordingScoringParameters)
@patch(f"{HANDLER}.to_features_df")
@patch(f"{HANDLER}.with_ms1_isotopes")
@patch(f"{HANDLER}.PeakGroupScoring")
def test_score_candidates_asks_for_the_detection_features_in_the_final_round(
    mock_scoring,
    mock_with_ms1_isotopes,
    mock_to_features_df,
):
    # given
    handler = _handler(ms1_features=False, detection_features=True)

    # when
    handler.score_candidates(_candidates(), FeatureSet.Full)

    # then
    mock_with_ms1_isotopes.assert_not_called()
    assert mock_scoring.call_args.args[0].params["detection_features"] is True
    assert mock_to_features_df.call_args.kwargs == {
        "unscored_feature_groups": ["ms1_features"]
    }


@pytest.mark.parametrize(
    ("has_ms1", "drop_isotopes", "reason"),
    [
        (False, False, "the raw file has no MS1 scans"),
        (True, True, "the library has no isotope abundances"),
    ],
)
@patch(f"{HANDLER}.ScoringParameters", _RecordingScoringParameters)
@patch(f"{HANDLER}.to_features_df")
@patch(f"{HANDLER}.with_ms1_isotopes")
@patch(f"{HANDLER}.PeakGroupScoring")
def test_ms1_features_are_skipped_with_a_warning_when_they_cannot_be_scored(
    mock_scoring,
    mock_with_ms1_isotopes,
    mock_to_features_df,
    has_ms1,
    drop_isotopes,
    reason,
):
    # given: ms1_features on, but no MS1 scans or no isotope abundances in the library
    precursor_df = _precursor_df()
    if drop_isotopes:
        precursor_df = precursor_df.drop(columns=MS1_ISOTOPE_COLUMNS, errors="ignore")
    reporter = MagicMock()
    handler = _handler(has_ms1=has_ms1, precursor_df=precursor_df, reporter=reporter)

    # when
    handler.score_candidates(_candidates(), FeatureSet.Full)

    # then: no pre-pass, no MS1 tolerance, no MS1 columns, and a warning that says why
    mock_scoring.return_value.score_ms1_calibration.assert_not_called()
    mock_with_ms1_isotopes.assert_not_called()
    assert "ms1_mass_tolerance" not in mock_scoring.call_args.args[0].params
    assert (
        "ms1_features"
        in mock_to_features_df.call_args.kwargs["unscored_feature_groups"]
    )
    message = reporter.log_string.call_args.args[0]
    assert message.startswith("search.ms1_features is skipped") and reason in message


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
        patch(f"{module}.candidates_to_rust"),
        patch(
            f"{module}.parse_quantification", return_value=(MagicMock(), MagicMock())
        ),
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
