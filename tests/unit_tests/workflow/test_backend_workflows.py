"""Unit tests for the backend-specific parts of the Python and Rust workflows."""

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from alphadia_search_rs import FeatureSet

from alphadia.constants.keys import SearchTolerance
from alphadia.exceptions import GenericUserError
from alphadia.fdr.classifiers import BinaryClassifierLegacyNewBatching
from alphadia.fdr.rust_classifier import RustMLPClassifier
from alphadia.raw_data.bruker import TimsTOFTranspose
from alphadia.workflow.managers.calibration_manager import CalibrationManager
from alphadia.workflow.managers.optimization_manager import OptimizationManager
from alphadia.workflow.peptidecentric.optimization_handler import (
    CalibrationResult,
    LockSearch,
)
from alphadia.workflow.peptidecentric.python.extraction_handler import (
    PythonExtractionHandler,
)
from alphadia.workflow.peptidecentric.python.utils import feature_columns
from alphadia.workflow.peptidecentric.python.workflow import (
    PythonPeptideCentricWorkflow,
)
from alphadia.workflow.peptidecentric.rust.extraction_handler import (
    RustExtractionHandler,
)
from alphadia.workflow.peptidecentric.rust.mapper import get_feature_names
from alphadia.workflow.peptidecentric.rust.optimization_handler import (
    RustOptimizationHandler,
)
from alphadia.workflow.peptidecentric.rust.workflow import RustPeptideCentricWorkflow

THREAD_COUNT = 3

OPTIMIZATION_CONFIG = {
    "search_initial": {
        "ms1_tolerance": 4,
        "ms2_tolerance": 7,
        "rt_tolerance": 200,
        "mobility_tolerance": 0.04,
        "num_candidates": 1,
    },
    "optimization_manager": {"fwhm_rt": 5, "fwhm_mobility": 0.01, "score_cutoff": 50},
}


def _create_workflow(workflow_class, tmp_path):
    config = {
        "general": {
            "save_figures": False,
            "thread_count": THREAD_COUNT,
        },
        "output_directory": str(tmp_path),
        "search": {
            "target_num_candidates": 3,
            "top_k_fragments_selection": 12,
            "exclude_shared_ions": True,
            "quant_window": 3,
            "quant_all": True,
            "experimental_xic": False,
        },
        "fdr": {
            "enable_nn_hyperparameter_tuning": True,
        },
    }
    workflow = workflow_class("raw1", config)
    workflow.reporter = MagicMock()
    workflow._optimization_manager = OptimizationManager(OPTIMIZATION_CONFIG)
    workflow._calibration_manager = MagicMock()
    workflow._dia_data = MagicMock(has_ms1=True, has_mobility=False)
    return workflow


@pytest.mark.parametrize(
    ("workflow_class", "expected_columns"),
    [
        (PythonPeptideCentricWorkflow, feature_columns),
        (RustPeptideCentricWorkflow, get_feature_names(FeatureSet.Full)),
    ],
)
def test_classifier_feature_columns_match_backend(
    workflow_class, expected_columns, tmp_path
):
    # given
    workflow = _create_workflow(workflow_class, tmp_path)

    # when
    columns = workflow._classifier_feature_columns()

    # then
    assert columns == expected_columns


@pytest.mark.parametrize(
    ("workflow_class", "classifier_class"),
    [
        (PythonPeptideCentricWorkflow, BinaryClassifierLegacyNewBatching),
        (RustPeptideCentricWorkflow, RustMLPClassifier),
    ],
)
def test_workflow_creates_classifier_of_its_backend(
    workflow_class, classifier_class, tmp_path
):
    # Given: a workflow of a backend
    workflow = _create_workflow(workflow_class, tmp_path)

    # When: the FDR classifier is created
    classifier = workflow._create_classifier_base()

    # Then: it is the classifier of the backend
    assert isinstance(classifier, classifier_class)


@pytest.mark.parametrize(
    ("workflow_class", "extraction_handler_class"),
    [
        (PythonPeptideCentricWorkflow, PythonExtractionHandler),
        (RustPeptideCentricWorkflow, RustExtractionHandler),
    ],
)
def test_workflow_creates_extraction_handler_of_its_backend(
    workflow_class, extraction_handler_class, tmp_path
):
    # Given: a workflow of a backend and a spectral library
    workflow = _create_workflow(workflow_class, tmp_path)
    spectral_library = MagicMock(name="spectral_library")

    # When: the workflow creates an extraction handler for the library
    extraction_handler = workflow._create_extraction_handler(spectral_library)

    # Then: the handler is of the backend and works on the DIA data, the library and the current optimization context
    assert type(extraction_handler) is extraction_handler_class
    assert extraction_handler._dia_data is workflow.dia_data
    expected_library = (
        spectral_library.calibrated.return_value
        if workflow_class is RustPeptideCentricWorkflow
        else spectral_library
    )
    assert extraction_handler._spectral_library is expected_library
    assert (
        extraction_handler._optimization_context
        == workflow.optimization_manager.get_optimization_context()
    )


@patch("alphadia.workflow.peptidecentric.optimization_handler.log_precursor_df")
@patch(
    "alphadia.workflow.peptidecentric.rust.optimization_handler.RustOptimizationLock"
)
def test_process_batch_collects_extraction_before_fdr(mock_optlock_cls, _):
    # Given: an optimization handler whose extraction handler selects candidates for one batch
    candidates = MagicMock(name="candidates")
    extraction_handler = MagicMock()
    extraction_handler.select_candidates.return_value = candidates
    extraction_handler.score_candidates.return_value = pd.DataFrame(
        {"precursor_idx": [1], "rank": [0], "feature": [0.5]}
    )
    fragments_df = pd.DataFrame({"precursor_idx": [1]})
    extraction_handler.quantify_candidates.return_value = (
        pd.DataFrame({"precursor_idx": [1], "rank": [0], "intensity": [10.0]}),
        fragments_df,
    )
    precursor_fdr_df = pd.DataFrame({"precursor_idx": [1], "qval": [0.0]})
    extraction_handler.perform_fdr.return_value = precursor_fdr_df
    optlock = mock_optlock_cls.return_value
    optlock.features_df = pd.DataFrame({"precursor_idx": [1]})
    optlock.fragments_df = fragments_df
    optlock.prune_qval = None
    calls = MagicMock()
    calls.attach_mock(optlock.update_with_extraction, "update_with_extraction")
    calls.attach_mock(extraction_handler.perform_fdr, "perform_fdr")
    create_extraction_handler = MagicMock(return_value=extraction_handler)
    handler = RustOptimizationHandler(
        {},
        MagicMock(),
        MagicMock(),
        MagicMock(),
        MagicMock(),
        MagicMock(),
        MagicMock(),
        create_extraction_handler=create_extraction_handler,
    )

    # When: the handler processes a batch
    search = handler._process_batch()

    # Then: the lock gets the batch before FDR runs on all batches so far, and each step uses the candidates
    create_extraction_handler.assert_called_once_with(optlock.batch_library)
    assert [c[0] for c in calls.mock_calls] == ["update_with_extraction", "perform_fdr"]
    precursors_with_features_df = optlock.update_with_extraction.call_args.args[0]
    assert list(precursors_with_features_df.columns) == [
        "precursor_idx",
        "rank",
        "intensity",
        "feature",
    ]
    extraction_handler.select_candidates.assert_called_once_with(q_value_selection=None)
    assert extraction_handler.score_candidates.call_args.args[0] is candidates
    assert extraction_handler.quantify_candidates.call_args.args[0] is candidates
    assert search.batch.candidates is candidates
    optlock.update_with_fdr.assert_called_once_with(precursor_fdr_df)
    pd.testing.assert_frame_equal(search.precursor_df, precursor_fdr_df)


def test_python_workflow_keeps_dia_data(tmp_path):
    # given
    workflow = _create_workflow(PythonPeptideCentricWorkflow, tmp_path)
    dia_data = MagicMock(name="dia_data")

    # when
    prepared = workflow._convert_dia_data(dia_data)

    # then
    assert prepared is dia_data


@patch("alphadia.workflow.peptidecentric.rust.workflow.set_thread_count")
@patch("alphadia.workflow.peptidecentric.rust.workflow.dia_data_to_rust")
def test_rust_workflow_converts_dia_data(
    mock_dia_data_to_rust, mock_set_thread_count, tmp_path
):
    # given
    workflow = _create_workflow(RustPeptideCentricWorkflow, tmp_path)
    dia_data = MagicMock(
        name="dia_data", cycle=np.zeros((1, 4)), rt_values=np.arange(3)
    )
    mock_dia_data_to_rust.return_value = MagicMock(
        cycle=dia_data.cycle, rt_values=dia_data.rt_values
    )

    # when
    prepared = workflow._convert_dia_data(dia_data)

    # then
    mock_set_thread_count.assert_called_once_with(THREAD_COUNT)
    mock_dia_data_to_rust.assert_called_once_with(dia_data)
    assert prepared is mock_dia_data_to_rust.return_value


def test_rust_workflow_rejects_timstof_data(tmp_path):
    # given
    workflow = _create_workflow(RustPeptideCentricWorkflow, tmp_path)

    # when / then
    with pytest.raises(GenericUserError):
        workflow._convert_dia_data(MagicMock(spec=TimsTOFTranspose))


def test_rust_workflow_does_not_support_multiplexing(tmp_path):
    # given
    workflow = _create_workflow(RustPeptideCentricWorkflow, tmp_path)

    # when / then
    with pytest.raises(NotImplementedError):
        workflow.requantify(MagicMock())


def test_search_parameter_optimization_applies_the_calibration_result(tmp_path):
    """Test that the workflow takes the tolerances and the spectral library that the calibration returns."""
    # Given: a workflow whose calibration returns an MS2 tolerance of 9
    workflow = _create_workflow(RustPeptideCentricWorkflow, tmp_path)
    workflow._fdr_manager = MagicMock()
    workflow._spectral_library = MagicMock()
    adapted_library = MagicMock()
    result = CalibrationResult({SearchTolerance.MS2_ERROR: 9.0}, adapted_library)

    # When: the workflow runs the search parameter optimization
    with (
        patch.object(
            RustPeptideCentricWorkflow, "OPTIMIZATION_HANDLER_CLASS"
        ) as handler,
        patch.object(RustPeptideCentricWorkflow, "_save_managers"),
    ):
        handler.return_value.search_parameter_optimization.return_value = result
        workflow.search_parameter_optimization()

    # Then: the optimization manager holds the result for the main search
    assert workflow.optimization_manager.ms2_error == 9.0
    assert workflow.spectral_library is adapted_library


@patch(
    "alphadia.workflow.peptidecentric.rust.optimization_handler.RustOptimizationLock"
)
def test_rust_fdr_records_prune_candidates_and_returns_identifications(
    mock_optlock_cls,
):
    # Given: an optimization lock with a pending pruning at the prune q-value 0.1
    optlock = mock_optlock_cls.return_value
    optlock.prune_qval = 0.1
    extraction_handler = MagicMock()
    precursor_df = pd.DataFrame({"precursor_idx": [1, 2, 3], "qval": [0.0, 0.05, 0.09]})
    extraction_handler.perform_fdr.return_value = precursor_df
    handler = RustOptimizationHandler(
        {"fdr": {"fdr": 0.01}},
        MagicMock(),
        MagicMock(),
        MagicMock(),
        MagicMock(),
        MagicMock(),
        MagicMock(),
        create_extraction_handler=MagicMock(),
    )

    # When: the handler performs FDR
    result = handler._perform_fdr(extraction_handler, MagicMock())

    # Then: the FDR gives q-values up to the prune q-value to the lock and returns only the precursors up to fdr.fdr
    call = extraction_handler.perform_fdr.call_args
    assert call.kwargs["max_qval"] == 0.1
    optlock.record_prune_candidates.assert_called_once_with(precursor_df)
    assert result["precursor_idx"].tolist() == [1]


def test_rust_workflow_calibrates_the_extraction_library(tmp_path):
    # Given: a Rust workflow and a view of the library of its raw file
    workflow = _create_workflow(RustPeptideCentricWorkflow, tmp_path)
    spectral_library = MagicMock(name="spectral_library")

    # When: the workflow creates an extraction handler for the view
    extraction_handler = workflow._create_extraction_handler(spectral_library)

    # Then: the handler searches the view with the current calibration
    calibration_manager, column_name_handler = (
        spectral_library.calibrated.call_args.args
    )
    assert calibration_manager is workflow.calibration_manager
    assert column_name_handler is extraction_handler._column_name_handler
    assert (
        extraction_handler._spectral_library is spectral_library.calibrated.return_value
    )


@patch("alphadia.workflow.peptidecentric.rust.workflow.RustSpectralLibrary")
def test_rust_workflow_converts_and_calibrates_the_requantification_library(
    mock_library_cls, tmp_path
):
    # Given: a Rust workflow and an alphabase library that is not a part of the searched library
    workflow = _create_workflow(RustPeptideCentricWorkflow, tmp_path)
    spectral_library = MagicMock(name="transfer_candidates")

    # When: the workflow creates the extraction handler for the requantification
    extraction_handler = workflow._create_requantification_extraction_handler(
        spectral_library
    )

    # Then: the handler searches the converted library with the current calibration
    mock_library_cls.from_speclib.assert_called_once_with(spectral_library)
    converted = mock_library_cls.from_speclib.return_value
    assert converted.calibrated.call_args.args[0] is workflow.calibration_manager
    assert extraction_handler._spectral_library is converted.calibrated.return_value
    workflow.calibration_manager.predict.assert_not_called()


def test_python_workflow_calibrates_the_requantification_library(tmp_path):
    # Given: a Python workflow and an alphabase library that is not a part of the searched library
    workflow = _create_workflow(PythonPeptideCentricWorkflow, tmp_path)
    spectral_library = MagicMock(name="transfer_candidates")

    # When: the workflow creates the extraction handler for the requantification
    workflow._create_requantification_extraction_handler(spectral_library)

    # Then: the library gets the calibrated precursor and fragment columns first
    predicted = [c.args[0] for c in workflow.calibration_manager.predict.call_args_list]
    assert predicted == [spectral_library.precursor_df, spectral_library.fragment_df]


@pytest.mark.parametrize(
    ("channel_filter", "expected_channels"), [("", None), ("1,2", [1, 2])]
)
def test_rust_workflow_prepares_the_library_for_the_run(
    channel_filter, expected_channels, tmp_path
):
    # Given: a Rust workflow with the library of the search step
    workflow = _create_workflow(RustPeptideCentricWorkflow, tmp_path)
    workflow.config["search"]["channel_filter"] = channel_filter
    spectral_library = MagicMock(name="spectral_library", num_targets=10)
    spectral_library.for_run.return_value.num_targets = 8
    spectral_library.for_run.return_value.num_precursors = 16

    # When: the workflow stores and prepares the library
    workflow._set_spectral_library(spectral_library)
    workflow._init_spectral_library()

    # Then: the library is not copied, and the workflow keeps the view for its DIA data and channels
    spectral_library.copy.assert_not_called()
    spectral_library.for_run.assert_called_once_with(
        workflow.dia_data, expected_channels
    )
    assert workflow.spectral_library is spectral_library.for_run.return_value


@pytest.mark.parametrize(
    "workflow_class", [PythonPeptideCentricWorkflow, RustPeptideCentricWorkflow]
)
def test_requantification_candidates_are_the_candidates_of_the_extraction(
    workflow_class, tmp_path
):
    # Given: a workflow after the extraction; only the Rust workflow keeps the candidates
    workflow = _create_workflow(workflow_class, tmp_path)
    candidates = MagicMock(name="candidates")
    workflow._identified_candidates = candidates

    # When: the workflow gives the candidates for the transfer library requantification
    requantification_candidates = workflow._requantification_candidates()

    # Then: the Rust workflow gives its candidates, the Python workflow None to quantify the PSMs themselves
    expected = candidates if workflow_class is RustPeptideCentricWorkflow else None
    assert requantification_candidates is expected


def _rt_adaptation_handler(sequence_effect: float, *, transfer_library: bool = False):
    """Handler and last search of 600 targets and 100 decoys, whose RT is `sequence_effect` seconds late for each F."""
    rng = np.random.default_rng(0)
    n = 700
    sequences = np.array(["".join(rng.choice(list("ACDEFK"), 8)) for _ in range(n)])
    rt = rng.uniform(0, 600, n)
    late = sequence_effect * np.array([s.count("F") for s in sequences])
    precursor_df = pd.DataFrame(
        {
            "precursor_idx": rng.permutation(n),
            "sequence": sequences,
            "rt_library": rt,
            "rt_observed": rt + late + rng.normal(0, 0.5, n),
            "decoy": (np.arange(n) >= 600).astype(int),
            "qval": 0.001,
        }
    )
    library = MagicMock(columns=["sequence"])
    adapted_library = library.with_adapted_rt.return_value
    adapted_library.get_precursor_df.return_value = pd.DataFrame(
        {"precursor_idx": precursor_df["precursor_idx"], "rt_library": rt + late}
    ).sort_values("precursor_idx")
    calibration_manager = CalibrationManager(has_ms1=False, has_mobility=False)
    calibration_manager.fit(precursor_df[:600], "precursor")
    with patch(
        "alphadia.workflow.peptidecentric.rust.optimization_handler.RustOptimizationLock"
    ):
        handler = RustOptimizationHandler(
            {"transfer_library": {"enabled": transfer_library}},
            MagicMock(),
            calibration_manager,
            MagicMock(),
            MagicMock(),
            library,
            MagicMock(),
            create_extraction_handler=MagicMock(),
        )
    handler._update_rt_prior = MagicMock()
    search = LockSearch(MagicMock(), MagicMock(), precursor_df, 60.0, 0.1)
    return handler, search, library


def test_adapt_library_rt_corrects_the_rt_for_the_sequence():
    """Test that the main search gets the adapted library, and that the RT estimator and prior are fitted on it."""
    # Given
    handler, search, library = _rt_adaptation_handler(sequence_effect=3.0)

    # When
    adapted = handler._adapt_library_rt(search)

    # Then: targets and decoys are corrected, and the calibrated RT is close to the observed RT
    assert handler._spectral_library is library.with_adapted_rt.return_value
    estimator = handler._calibration_manager.get_estimator("precursor", "rt")
    residuals = estimator.calc_deviation(adapted.precursor_df)[:, 2]
    assert np.median(np.abs(residuals[:600])) < 0.6
    assert np.median(np.abs(residuals[600:])) < 0.6
    handler._update_rt_prior.assert_called_once_with(adapted)


@pytest.mark.parametrize(
    ("sequence_effect", "transfer_library", "columns"),
    [(0.0, False, []), (3.0, True, []), (3.0, False, ["pg_qval"])],
)
def test_adapt_library_rt_keeps_the_library(sequence_effect, transfer_library, columns):
    """Test that the library stays without an effect of the sequence, with a transfer library, and for an MBR library."""
    # Given
    handler, search, library = _rt_adaptation_handler(
        sequence_effect, transfer_library=transfer_library
    )
    library.columns = columns

    # When / Then
    assert handler._adapt_library_rt(search) is search
    assert handler._spectral_library is library
    handler._update_rt_prior.assert_not_called()
