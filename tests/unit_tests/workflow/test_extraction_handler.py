"""Unit tests for the Rust extraction handler."""

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from alphadia_search_rs import (
    CandidateCollection,
    FeatureSet,
    OptimizationContext,
    QValueSelection,
    SignalSplit,
)

from alphadia.constants.settings import CandidateSelection
from alphadia.fdr.fdr import CALIBRATION_CROSS_FIT_FOLDS, CROSS_FIT_FOLDS
from alphadia.raw_data.alpharaw_wrapper import DEFAULT_VALUE_NO_MOBILITY
from alphadia.workflow.peptidecentric.rust.extraction_handler import (
    RustExtractionHandler,
)
from alphadia.workflow.peptidecentric.rust.mapper import (
    FINAL_ROUND_EXCLUDED_FEATURES,
)
from alphadia.workflow.peptidecentric.rust.workflow import main_search_selection

HANDLER = "alphadia.workflow.peptidecentric.rust.extraction_handler"

OPTIMIZATION_CONTEXT_PARAMS = {
    "rt_error": 120.0,
    "ms1_error": 30.0,
    "ms2_error": 7.5,
    "mobility_error": 0.1,
    "fwhm_rt": 5.0,
    "fwhm_mobility": 0.01,
    "num_candidates": 3,
    "score_cutoff": 0.0,
}
OPTIMIZATION_CONTEXT = OptimizationContext(**OPTIMIZATION_CONTEXT_PARAMS)


def _create_handler(
    config,
    fdr_manager=None,
    optimization_context=OPTIMIZATION_CONTEXT,
    has_mobility=False,
):
    """Create a handler on mock DIA data without MS1 scans and a mock spectral library."""
    return RustExtractionHandler(
        config,
        optimization_context,
        fdr_manager or MagicMock(),
        MagicMock(),
        MagicMock(),
        MagicMock(name="dia_data", has_ms1=False, has_mobility=has_mobility),
        MagicMock(name="spectral_library"),
    )


def _library_view() -> MagicMock:
    """A library view with the calibrated RT, the library m/z and the library mobility as search columns."""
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
    return spectral_library


def test_add_columns_from_library_uses_the_search_columns_of_the_library():
    # Given: a calibrated library view and a handler on it
    spectral_library = _library_view()
    handler = RustExtractionHandler(
        {},
        OPTIMIZATION_CONTEXT,
        MagicMock(),
        MagicMock(),
        MagicMock(),
        MagicMock(name="dia_data", has_mobility=False),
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
    assert precursor_df["mobility_library"].tolist() == [0.0, 0.0]
    assert spectral_library.get_precursor_df.call_args.args[0].tolist() == [2, 1]
    requested_columns = spectral_library.get_precursor_df.call_args.kwargs["columns"]
    assert {"i_0", "rt_calibrated", "elution_group_idx"} <= set(requested_columns)
    assert "score_library" not in requested_columns


@pytest.mark.parametrize(
    ("has_mobility", "mobility_observed", "fwhm_mobility"),
    [(False, DEFAULT_VALUE_NO_MOBILITY, -1.0), (True, 0.9, 0.02)],
)
def test_add_columns_from_library_keeps_the_scored_mobility_of_a_run_with_ion_mobility(
    has_mobility, mobility_observed, fwhm_mobility
):
    # Given: scored precursors with an observed mobility and peak width, on a run with or without ion mobility
    handler = RustExtractionHandler(
        {},
        OPTIMIZATION_CONTEXT,
        MagicMock(),
        MagicMock(),
        MagicMock(),
        MagicMock(name="dia_data", has_mobility=has_mobility),
        _library_view(),
    )
    scored = pd.DataFrame(
        {
            "precursor_idx": [1],
            "rank": [0],
            "mobility_observed": [0.9],
            "fwhm_mobility": [0.02],
        }
    )

    # When: the handler adds the library columns
    precursor_df = handler.add_columns_from_library(scored)

    # Then: a run with ion mobility keeps what scoring measured, a run without gets the placeholders
    assert precursor_df["mobility_observed"].tolist() == [
        pytest.approx(mobility_observed)
    ]
    assert precursor_df["fwhm_mobility"].tolist() == [pytest.approx(fwhm_mobility)]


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


@patch("alphadia.workflow.peptidecentric.rust.extraction_handler.PeakGroupSelection")
def test_select_candidates_passes_the_rt_prior(mock_selection):
    # Given: a handler whose optimization context has an RT prior
    handler = _create_handler(
        {"search": {"top_k_fragments_selection": 12, "quant_window": 3}},
        optimization_context=OptimizationContext(
            **OPTIMIZATION_CONTEXT_PARAMS, rt_prior=(20.0, 5.0)
        ),
    )

    # When: the handler selects all candidates
    candidates = handler.select_candidates(q_value_selection=None)

    # Then: the selection uses the RT prior and keeps all candidates
    selection_params = mock_selection.call_args.args[0]
    assert selection_params.rt_prior == (20.0, 5.0)
    assert selection_params.mobility_prior is None
    mock_selection.return_value.search.assert_called_once_with(
        handler._dia_data, handler._spectral_library.speclib, None
    )
    assert candidates is mock_selection.return_value.search.return_value


@patch("alphadia.workflow.peptidecentric.rust.extraction_handler.PeakGroupSelection")
def test_select_candidates_passes_the_q_value_selection(mock_selection):
    # Given: a handler and a q-value selection for the precursors that the calibration identified
    handler = _create_handler(
        {"search": {"top_k_fragments_selection": 12, "quant_window": 3}}
    )
    q_value_selection = QValueSelection([3, 5], 0.95)

    # When: the handler selects the candidates with it
    handler.select_candidates(q_value_selection=q_value_selection)

    # Then: the selection gets it with the search
    mock_selection.return_value.search.assert_called_once_with(
        handler._dia_data,
        handler._spectral_library.speclib,
        q_value_selection,
    )


@pytest.mark.parametrize(
    ("memory_saving", "max_q_value", "max_share_of_candidates"),
    [
        (False, CandidateSelection.MAX_Q_VALUE, None),
        (
            True,
            CandidateSelection.MEMORY_SAVING_MAX_Q_VALUE,
            CandidateSelection.MEMORY_SAVING_MAX_SHARE_OF_CANDIDATES,
        ),
    ],
)
def test_main_search_selection_takes_the_limits_of_the_memory_saving_mode(
    memory_saving, max_q_value, max_share_of_candidates
):
    # Given / When: the selection of the main search for two high-confidence precursors
    selection = main_search_selection(np.array([3, 5]), memory_saving)

    # Then: it keeps the precursors and takes the limits of the mode
    assert selection.high_confidence_precursor_idx == [3, 5]
    assert selection.max_q_value == max_q_value
    assert selection.max_share_of_candidates == max_share_of_candidates


def _fdr_handler(fit_predict, has_mobility=False):
    config = {
        "fdr": {
            "competitive_scoring": True,
            "fdr": 0.01,
        },
        "search": {"compete_for_fragments": True},
    }
    fdr_manager = MagicMock(name="fdr_manager")
    fdr_manager.cross_fit_predict.side_effect = fit_predict
    handler = _create_handler(
        config, fdr_manager=fdr_manager, has_mobility=has_mobility
    )
    return handler, fdr_manager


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


@patch(f"{HANDLER}.SignalDeconvolution")
def test_perform_fdr_scores_the_divided_signal_in_the_final_round(
    mock_deconvolution,
):
    # Given: a first FDR of four PSMs, of which precursor 4 is too poor to take part in the split and precursor 3 to
    # claim signal of others, and a second FDR that resolves its PSMs best first
    names = SignalSplit.feature_names()
    signal_split = mock_deconvolution.return_value.split.return_value
    signal_split.features.return_value = np.arange(3.0 * len(names)).reshape(3, -1)
    signal_split.resolve.return_value = (
        np.array([True, False, True]),
        np.array([True, False, True]),
    )
    own_evidence = mock_deconvolution.return_value.own_evidence
    own_evidence.return_value = np.array([0.8, 0.5])
    calls = []

    def fit_predict(psm_df, **kwargs):
        calls.append((psm_df, kwargs))
        if len(calls) == 1:
            psm_df = psm_df.assign(
                proba=[0.1, 0.2, 0.3, 0.9], qval=[0.0, 0.1, 0.5, 0.6]
            )
            return psm_df[psm_df["qval"] <= kwargs["max_qval"]]
        return kwargs["resolve_shared_signal"](
            psm_df.iloc[[2, 0, 1]].assign(proba=[0.2, 0.3, 0.4])
        ).assign(qval=0.0)

    handler, _ = _fdr_handler(fit_predict)
    handler._spectral_library.get_precursor_df.return_value = pd.DataFrame(
        {
            "precursor_idx": [1, 2, 3],
            "sequence": ["PEPTMIDE", "PEPTMIDE", "PEPTIDE"],
            "charge": [2, 2, 2],
            "mods": ["A@M;B@T", "B@T;A@M", ""],
            "mod_sites": ["5;4", "4;5", ""],
        }
    )
    features_df = pd.DataFrame(
        {"precursor_idx": [1, 2, 3, 4], "rank": [0, 0, 1, 0], "rt_observed": 60.0}
    )
    candidates = MagicMock(name="candidates")

    # When: the handler performs the FDR of the final round
    precursor_fdr_df = handler.perform_fdr(features_df, candidates, final_round=True)

    # Then: the first FDR has neither target-decoy competition nor fragment competition
    (_, first), (split_df, second) = calls
    assert not first["competitive"]
    assert first["fragment_provider"] is None
    # the split gets the best PSM of each precursor up to a q-value of 50 %
    _, _, given_candidates, precursor_idx, rank, proba, claims = (
        mock_deconvolution.return_value.split.call_args.args
    )
    assert given_candidates is candidates
    assert precursor_idx.tolist() == [1, 2, 3]
    assert rank.tolist() == [0, 0, 1]
    assert proba.tolist() == [0.1, 0.2, 0.3]
    assert claims.tolist() == [True, True, False]
    # the signal is read with the tolerance and the peak width of the search, and peptides at any mobility compete
    assert mock_deconvolution.call_args.args == (
        OPTIMIZATION_CONTEXT.ms2_error,
        OPTIMIZATION_CONTEXT.fwhm_rt,
        None,
    )
    # the second FDR corrects the score of the first one with the features of the split, with target-decoy competition
    assert second["earlier_logit_column"] in names
    assert second["competitive"]
    assert second["feature_columns"] == names
    np.testing.assert_array_equal(split_df[names], signal_split.features.return_value)
    # the twins are resolved by their rows, sequences and forms, where the order of the modifications is not relevant
    rows, sequence, form = signal_split.resolve.call_args.args
    assert rows.tolist() == [2, 0, 1]
    assert sequence.tolist() == [0, 1, 1]
    assert form.tolist() == [0, 1, 1]
    # of the others, one has too little evidence of its own, and the odds of 1 / 4 of the other one rise by 1 / 0.8^2
    assert own_evidence.call_args.args[3].tolist() == [3, 2]
    assert precursor_fdr_df["precursor_idx"].tolist() == [3]
    odds = 0.25 / 0.8**2
    np.testing.assert_allclose(precursor_fdr_df["proba"], odds / (1 + odds))


@patch(f"{HANDLER}.SignalDeconvolution")
def test_perform_fdr_keeps_psms_without_own_evidence_with_ion_mobility(
    mock_deconvolution,
):
    # Given: a run with ion mobility and two PSMs, of which one is a twin
    names = SignalSplit.feature_names()
    signal_split = mock_deconvolution.return_value.split.return_value
    signal_split.features.return_value = np.zeros((2, len(names)))
    signal_split.resolve.return_value = (
        np.array([True, False]),
        np.array([True, True]),
    )

    def fit_predict(psm_df, **kwargs):
        psm_df = psm_df.assign(proba=[0.1, 0.2], qval=0.0)
        resolve = kwargs.get("resolve_shared_signal")
        return psm_df if resolve is None else resolve(psm_df)

    handler, _ = _fdr_handler(fit_predict, has_mobility=True)
    handler._spectral_library.get_precursor_df.return_value = pd.DataFrame(
        {
            "precursor_idx": [1, 2],
            "sequence": ["A", "B"],
            "charge": 2,
            "mods": "",
            "mod_sites": "",
        }
    )
    features_df = pd.DataFrame({"precursor_idx": [1, 2], "rank": 0, "rt_observed": 1.0})

    # When: the handler performs the FDR of the final round
    precursor_fdr_df = handler.perform_fdr(features_df, MagicMock(), final_round=True)

    # Then: only peptides at the same mobility compete, the twin is removed, and the own evidence is not used
    assert mock_deconvolution.call_args.args[2] == OPTIMIZATION_CONTEXT.fwhm_mobility
    assert precursor_fdr_df["precursor_idx"].tolist() == [1]
    assert precursor_fdr_df["proba"].tolist() == [0.1]
    mock_deconvolution.return_value.own_evidence.assert_not_called()


@patch(f"{HANDLER}.SignalDeconvolution")
def test_perform_fdr_keeps_undecided_twins_as_competitors(mock_deconvolution):
    # Given: two twins that the signal does not tell apart, and a worse PSM whose signal they explain
    names = SignalSplit.feature_names()
    signal_split = mock_deconvolution.return_value.split.return_value
    signal_split.features.return_value = np.zeros((4, len(names)))
    signal_split.resolve.return_value = (
        np.array([False, False, True, True]),
        np.array([True, True, True, True]),
    )
    own_evidence = mock_deconvolution.return_value.own_evidence
    own_evidence.return_value = np.array([1.0, 0.1, 0.1, 1.0])

    def fit_predict(psm_df, **kwargs):
        psm_df = psm_df.assign(proba=[0.1, 0.2, 0.3, 0.4], qval=0.0)
        resolve = kwargs.get("resolve_shared_signal")
        return psm_df if resolve is None else resolve(psm_df)

    handler, _ = _fdr_handler(fit_predict)
    handler._spectral_library.get_precursor_df.return_value = pd.DataFrame(
        {
            "precursor_idx": [1, 2, 3, 4],
            "sequence": ["A", "B", "C", "D"],
            "charge": 2,
            "mods": "",
            "mod_sites": "",
        }
    )
    features_df = pd.DataFrame(
        {"precursor_idx": [1, 2, 3, 4], "rank": 0, "rt_observed": 1.0}
    )

    # When: the handler performs the FDR of the final round
    precursor_fdr_df = handler.perform_fdr(features_df, MagicMock(), final_round=True)

    # Then: the twins are competitors, but only the PSM with signal of its own is reported
    assert own_evidence.call_args.args[3].tolist() == [1, 2, 3, 4]
    assert precursor_fdr_df["precursor_idx"].tolist() == [4]


def test_best_of_same_ions_keeps_one_of_the_leucine_and_isoleucine_variants():
    # Given: PSMs that differ from the best one, precursor 5, only by I / L at the same time (1) and at another time (2),
    # by the charge (3), by the site of the modification (4) and by another amino acid (6)
    handler, _ = _fdr_handler(None)
    handler._spectral_library.get_precursor_df.return_value = pd.DataFrame(
        {
            "precursor_idx": [1, 2, 3, 4, 5, 6],
            "sequence": ["MIMK", "MIMK", "MIMK", "MIMK", "MLMK", "MVMK"],
            "charge": [2, 2, 3, 2, 2, 2],
            "mods": "Oxidation@M",
            "mod_sites": ["1", "1", "1", "3", "1", "1"],
        }
    )
    psm_df = pd.DataFrame(
        {
            "precursor_idx": [1, 2, 3, 4, 5, 6],
            "proba": [0.2, 0.3, 0.2, 0.2, 0.1, 0.2],
            "rt_observed": [62.9, 63.1, 60.0, 60.0, 60.0, 60.0],
        },
        index=[9, 8, 7, 6, 5, 4],
    )

    # When
    best_df = handler._best_of_same_ions(psm_df)

    # Then: only the variant on the same peak goes, and the rows are numbered
    assert best_df["precursor_idx"].tolist() == [2, 3, 4, 5, 6]
    assert best_df.index.tolist() == [0, 1, 2, 3, 4]


def test_perform_fdr_uses_given_fragments():
    # Given: fragments of all candidates, as the optimization rounds have them
    def fit_predict(features_df, **kwargs):
        return features_df.assign(qval=0.0)

    handler, fdr_manager = _fdr_handler(fit_predict)
    features_df, _ = _fdr_inputs()
    fragments_df = pd.DataFrame({"precursor_idx": [1], "mz_observed": [1.0]})

    # When: the handler performs FDR with these fragments
    handler.perform_fdr(features_df, fragments_df)

    # Then: the FDR step gets them for any PSMs
    kwargs = fdr_manager.cross_fit_predict.call_args.kwargs
    assert kwargs["fragment_provider"](features_df) is fragments_df


@pytest.mark.parametrize(
    ("final_round", "excluded", "n_folds"),
    [
        (False, (), CALIBRATION_CROSS_FIT_FOLDS),
        (True, FINAL_ROUND_EXCLUDED_FEATURES, CROSS_FIT_FOLDS),
    ],
)
def test_perform_fdr_sets_the_features_and_folds_of_the_round(
    final_round, excluded, n_folds
):
    # Given: an FDR step that accepts all precursors
    def fit_predict(features_df, **kwargs):
        return features_df.assign(qval=0.0)

    handler, fdr_manager = _fdr_handler(fit_predict)
    features_df, _ = _fdr_inputs()

    # When: the handler performs FDR in the final round or in a calibration round
    with patch.object(
        handler, "_perform_fdr_on_split_signal", side_effect=lambda psm_df, _: psm_df
    ) as mock_split:
        handler.perform_fdr(features_df, pd.DataFrame(), final_round=final_round)

    # Then: only the final round excludes the final round features, and each round has its number of folds
    kwargs = fdr_manager.cross_fit_predict.call_args.kwargs
    assert kwargs["excluded_columns"] == excluded
    assert kwargs["n_folds"] == n_folds
    assert kwargs["train_on_best_candidate"] is final_round
    # and only the final round divides the shared signal
    assert mock_split.called == final_round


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
