"""Unit tests for the Rust extraction handler."""

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from alphadia_search_rs import FeatureSet, OptimizationContext

from alphadia.fdr import riding
from alphadia.workflow.peptidecentric import (
    extraction_handler as base_extraction_handler,
)
from alphadia.workflow.peptidecentric.rust import extraction_handler
from alphadia.workflow.peptidecentric.rust.extraction_handler import (
    RustExtractionHandler,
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


@pytest.mark.parametrize("remove_riding", [True, False])
def test_perform_fdr_and_filter_candidates_provides_riding_fragments_if_asked(
    remove_riding,
):
    # Given: precursors 1 and 3 are charge states of one peptide
    received = {}

    def fit_predict(features_df, **kwargs):
        received["features_df"] = features_df.copy()
        received["kwargs"] = kwargs
        if kwargs["riding_provider"] is not None:
            # the provider is asked for the PSMs in a different order than the candidates; only the second needs
            # its fragments quantified
            received["riding"] = kwargs["riding_provider"](
                features_df.iloc[[2, 0]], lambda mz: np.array([False, True])
            )
        return features_df.assign(qval=0.0)

    handler, _ = _fdr_handler(fit_predict)
    features_df, candidates_df = _fdr_inputs()
    for column in extraction_handler._RUST_CANDIDATE_COLUMNS:
        if column not in candidates_df.columns:
            candidates_df[column] = 0
    handler._spectral_library.precursor_df = pd.DataFrame(
        {"precursor_idx": [3, 2, 1], "sequence": ["PEPTIDEK", "SAMPLER", "PEPTIDEK"]}
    )
    fragments_df = pd.DataFrame()
    k = riding.TOP_K_FRAGMENTS
    library_fragments = tuple(
        np.full((2, k), i + 1, dtype=np.float32) for i in range(2)
    )
    observed_fragments = tuple(
        np.full((1, k), i + 3, dtype=np.float32) for i in range(2)
    )

    # When: the handler performs FDR with or without the riding removal
    with (
        patch.object(
            handler, "_quantify_fragments", return_value=fragments_df
        ) as mock_quantify,
        patch.object(
            extraction_handler,
            "_riding_library_fragments",
            return_value=library_fragments,
        ),
        patch.object(
            extraction_handler,
            "_riding_observed_fragments",
            return_value=observed_fragments,
        ) as mock_observed,
    ):
        handler.perform_fdr_and_filter_candidates(
            features_df,
            candidates_df,
            df_fragments=pd.DataFrame(),
            remove_riding=remove_riding,
        )

    # Then: the FDR step gets the calibrated MS2 tolerance, and a provider only if asked
    kwargs = received["kwargs"]
    assert kwargs["ms2_tolerance_ppm"] == OPTIMIZATION_CONTEXT_PARAMS["ms2_error"]
    if not remove_riding:
        assert kwargs["riding_provider"] is None
        assert riding.SEQUENCE_ID_COLUMN not in received["features_df"].columns
        return
    # charge states of one peptide share a sequence id, so they never explain each other's fragments
    sequence_id = received["features_df"][riding.SEQUENCE_ID_COLUMN].tolist()
    assert sequence_id[0] == sequence_id[2] != sequence_id[1]
    # only the PSM asked for is quantified, with the riding fragments at the calibrated tolerance
    quantified = mock_quantify.call_args.args[0]
    assert quantified[["precursor_idx", "rank"]].values.tolist() == [[1, 0]]
    assert mock_quantify.call_args.kwargs == {
        "top_k_fragments": riding.TOP_K_FRAGMENTS,
        "tolerance_ppm": OPTIMIZATION_CONTEXT_PARAMS["ms2_error"],
    }
    assert mock_observed.call_args.args[0] is fragments_df
    mz, library, observed, correlation = received["riding"]
    np.testing.assert_array_equal(mz, library_fragments[0])
    np.testing.assert_array_equal(library, library_fragments[1])
    # the PSM not quantified carries no signal
    assert (observed[0] == 0).all() and (correlation[0] == 0).all()
    np.testing.assert_array_equal(observed[1], observed_fragments[0][0])
    np.testing.assert_array_equal(correlation[1], observed_fragments[1][0])


def test_riding_fragments_selects_top_library_fragments_and_fills_missing():
    # Given: precursor 7 with five library fragments (one y1, one without intensity), quantified at rank 0 and 1
    spectral_library = MagicMock(name="spectral_library")
    spectral_library.precursor_df = pd.DataFrame(
        {
            "precursor_idx": [9, 7],
            "flat_frag_start_idx": [5, 0],
            "flat_frag_stop_idx": [6, 5],
        }
    )
    spectral_library.fragment_df = pd.DataFrame(
        {
            "mz_library": [200.0, 300.0, 400.0, 500.0, 600.0, 700.0],
            "intensity": [0.5, 1.0, 0.0, 0.9, 0.2, 1.0],
            "type": [ord("b"), ord("y"), ord("b"), ord("y"), ord("b"), ord("b")],
            "number": [2, 1, 3, 4, 5, 2],
        }
    )
    candidates_df = pd.DataFrame({"precursor_idx": [7, 7], "rank": [1, 0]})
    fragments_df = pd.DataFrame(
        {
            "precursor_idx": [7, 7],
            "rank": [0, 1],
            "mz_library": [500.0, 200.0],
            "intensity": [90.0, 40.0],
            "correlation": [0.9, 0.4],
        }
    )

    # When: the library fragments are selected and the quantified ones filled in
    mz, library = extraction_handler._riding_library_fragments(
        candidates_df, spectral_library
    )
    observed, correlation = extraction_handler._riding_observed_fragments(
        fragments_df, candidates_df, mz
    )

    # Then: most intense first, y1 and zero-intensity fragments left out, unquantified fragments carry no signal
    k = riding.TOP_K_FRAGMENTS
    assert mz.shape == (2, k)
    assert mz[:, :3].tolist() == [[500.0, 200.0, 600.0]] * 2
    assert (mz[:, 3:] == 0).all()
    np.testing.assert_allclose(library[0, :3], [0.9, 0.5, 0.2])
    assert observed[:, :3].tolist() == [[0.0, 40.0, 0.0], [90.0, 0.0, 0.0]]
    np.testing.assert_allclose(correlation[:, :3], [[0.0, 0.4, 0.0], [0.9, 0.0, 0.0]])


def _scored_candidates(true_scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """2000 decoys and 2000 false targets with scores 0 to 1999, and true targets with `true_scores`."""
    noise = np.arange(2000, dtype=float)
    score = np.concatenate([noise, noise, true_scores])
    is_decoy = np.concatenate(
        [np.ones(2000, bool), np.zeros(2000 + len(true_scores), bool)]
    )
    return score, is_decoy


def test_true_match_score_cutoff_is_a_share_of_the_median_score_of_the_clear_true_matches():
    # Given: 101 true targets with scores 3000 to 3100. Above the score of the 10th best decoy are 9 decoys and
    # 9 false targets, so the excess is the 101 true targets.
    score, is_decoy = _scored_candidates(np.arange(3000.0, 3101.0))

    # When
    cutoff = base_extraction_handler.true_match_score_cutoff(score, is_decoy, 0.5)

    # Then: the 51st best true target is the first with half of the excess at or above it
    assert cutoff == 0.5 * 3050.0


def test_true_match_score_cutoff_does_not_depend_on_the_size_of_the_library():
    # Given: the same true targets among the noise of a library, and of a library twice as large
    true_scores = np.arange(3000.0, 3101.0)
    score, is_decoy = _scored_candidates(true_scores)
    noise = score[:4000]
    twice = np.concatenate([noise, score])
    twice_is_decoy = np.concatenate([is_decoy[:4000], is_decoy])

    # When
    cutoff = base_extraction_handler.true_match_score_cutoff(score, is_decoy, 0.5)
    cutoff_twice = base_extraction_handler.true_match_score_cutoff(
        twice, twice_is_decoy, 0.5
    )

    # Then
    assert cutoff == cutoff_twice


def test_true_match_score_cutoff_is_none_without_an_excess():
    # Given: targets that score like the decoys
    score, is_decoy = _scored_candidates(np.array([]))

    # When / then
    assert base_extraction_handler.true_match_score_cutoff(score, is_decoy, 0.5) is None


def _admission_candidates(n_noise: int, n_true: int) -> pd.DataFrame:
    """`n_noise` decoys and false targets with one random evidence column, and `n_true` true targets whose evidence
    is 3 higher. The selection score is random for all, with 50 strong true targets that give the excess."""
    rng = np.random.default_rng(0)
    n = 2 * n_noise + n_true
    is_true = np.arange(n) >= 2 * n_noise
    score = rng.normal(size=n)
    score[-50:] += 10
    return pd.DataFrame(
        {
            "precursor_idx": np.arange(n),
            "elution_group_idx": np.arange(n),
            "decoy": (np.arange(n) < n_noise).astype(int),
            "score": score,
            "selection_apex_coincidence": rng.normal(size=n) + 3 * is_true,
            "is_true": is_true,
        }
    )


def test_linear_admission_score_ranks_the_true_targets_first():
    # Given: 5000 decoys, 5000 false targets and 500 true targets with higher evidence
    candidates = _admission_candidates(n_noise=5000, n_true=500)

    # When
    score = base_extraction_handler.linear_admission_score(
        candidates[["score", "selection_apex_coincidence"]].to_numpy(),
        candidates["decoy"].to_numpy() == 1,
        candidates["elution_group_idx"].to_numpy(),
    )

    # Then: most of the 500 best candidates are true targets
    best = np.argsort(score)[-500:]
    assert candidates["is_true"].to_numpy()[best].mean() > 0.7


def test_score_cutoff_keeps_the_best_of_the_pool_by_the_selection_evidence(
    monkeypatch,
):
    # Given: 50 clear true targets with a score near 10, a cutoff at a tenth of that, and evidence that marks 500
    # true targets
    monkeypatch.setenv(base_extraction_handler.CUTOFF_SHARE_ENV, "0.1")
    monkeypatch.setenv(
        base_extraction_handler.CUTOFF_SOURCE_ENV,
        base_extraction_handler.CUTOFF_SOURCE_TRUE_MATCHES,
    )
    candidates = _admission_candidates(n_noise=5000, n_true=500)
    handler = _create_handler({"search": {}})

    # When: the cutoff is applied with and without the linear admission
    linear = handler._apply_score_cutoff(candidates)
    monkeypatch.setenv(
        base_extraction_handler.ADMISSION_ENV, base_extraction_handler.ADMISSION_RAW
    )
    raw = handler._apply_score_cutoff(candidates)

    # Then: both keep the same number of candidates, the linear admission more of the true targets
    assert len(linear) == len(raw)
    assert linear["is_true"].sum() > 1.2 * raw["is_true"].sum()


def test_score_cutoff_of_the_calibration_sets_how_many_candidates_the_linear_admission_keeps(
    monkeypatch,
):
    # Given: a calibration cutoff of 1 on random selection scores, and evidence that marks 500 true targets
    candidates = _admission_candidates(n_noise=5000, n_true=500)
    handler = _create_handler(
        {"search": {}},
        optimization_context=OptimizationContext(
            **(OPTIMIZATION_CONTEXT_PARAMS | {"score_cutoff": 1.0})
        ),
    )

    # When: the cutoff is applied with and without the linear admission
    linear = handler._apply_score_cutoff(candidates)
    monkeypatch.setenv(
        base_extraction_handler.ADMISSION_ENV, base_extraction_handler.ADMISSION_RAW
    )
    raw = handler._apply_score_cutoff(candidates)

    # Then: the raw admission keeps the candidates at or above the cutoff, the linear admission as many candidates
    # with more of the true targets
    assert (raw["score"] >= 1.0).all()
    assert len(raw) == (candidates["score"] >= 1.0).sum()
    assert len(linear) == len(raw)
    assert linear["is_true"].sum() > 1.2 * raw["is_true"].sum()
