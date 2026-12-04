"""Unit tests for the Rust extraction handler."""

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from alphadia_search_rs import FeatureSet, OptimizationContext

from alphadia.fdr import riding
from alphadia.workflow.peptidecentric.extraction_handler import evidence_weight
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


def _admission_candidates(
    num_groups: int = 4000, num_identified: int = 400
) -> tuple[pd.DataFrame, np.ndarray]:
    """One target and one decoy candidate per elution group; the first targets carry evidence, the rest do not."""
    rng = np.random.default_rng(1)
    group = np.repeat(np.arange(num_groups), 2)
    is_decoy = np.tile([0, 1], num_groups)
    is_true = (group < num_identified) & (is_decoy == 0)
    evidence = rng.normal(0, 1, 2 * num_groups) + 6 * is_true
    candidates_df = pd.DataFrame(
        {
            "precursor_idx": np.arange(2 * num_groups),
            "rank": 0,
            "elution_group_idx": group,
            "decoy": is_decoy,
            "score": 10 + evidence,
            "selection_evidence": evidence,
        }
    )
    return candidates_df, np.flatnonzero(is_true)


def test_evidence_weight_is_zero_where_evidence_is_as_typical_of_a_decoy_as_of_an_identification():
    # Given: decoy candidates with evidence around 0 and identified candidates around 6, with the same spread
    candidates_df, identified = _admission_candidates()
    is_identified = np.isin(candidates_df["precursor_idx"], identified)
    candidates_df.loc[len(candidates_df)] = [-1, 0, 0, 1, 10.0, 3.0]
    is_identified = np.append(is_identified, False)

    # When: the weight of evidence is computed
    weight = evidence_weight(
        candidates_df[["selection_evidence"]].to_numpy(),
        candidates_df["decoy"].to_numpy() == 1,
        is_identified,
        candidates_df["elution_group_idx"].to_numpy(),
    )

    # Then: identified candidates weigh above zero, decoys below, and the candidate halfway between them about zero
    is_decoy = candidates_df["decoy"].to_numpy() == 1
    assert np.median(weight[is_identified]) > 5
    assert np.median(weight[is_decoy]) < -5
    assert abs(weight[-1]) < 2


def test_cutoff_keeps_the_count_of_the_score_cutoff_by_evidence_weight():
    # Given: candidates whose selection score does not follow their evidence, a score cutoff, and the precursors
    # identified in calibration
    handler = _create_handler(
        {},
        optimization_context=OptimizationContext(
            **(OPTIMIZATION_CONTEXT_PARAMS | {"score_cutoff": 10.0})
        ),
    )
    candidates_df, identified = _admission_candidates()
    candidates_df["score"] = np.random.default_rng(2).permutation(
        candidates_df["score"].to_numpy()
    )

    # When: the cutoff is applied
    kept = handler._apply_score_cutoff(candidates_df, identified)

    # Then: as many candidates stay as are above the score cutoff, and they are those with the most evidence
    num_above = int((candidates_df["score"] > 10.0).sum())
    assert len(kept) == num_above
    most_evidence = candidates_df["selection_evidence"].nlargest(num_above)
    assert kept["selection_evidence"].min() >= most_evidence.min() - 0.5


def test_cutoff_falls_back_to_the_score_cutoff_without_identified_precursors():
    # Given: a handler with a score cutoff of 10 and candidates, but no precursors identified in calibration
    handler = _create_handler(
        {},
        optimization_context=OptimizationContext(
            **(OPTIMIZATION_CONTEXT_PARAMS | {"score_cutoff": 10.0})
        ),
    )
    candidates_df, _ = _admission_candidates()

    # When: the cutoff is applied
    kept = handler._apply_score_cutoff(candidates_df, None)

    # Then: the candidates above the score cutoff are kept
    assert kept["score"].min() > 10.0
    assert len(kept) == (candidates_df["score"] > 10.0).sum()
