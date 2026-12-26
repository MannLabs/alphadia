"""Unit test for the peptidecentric module."""

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from alphadia_search_rs import FeatureSet
from scipy import stats

from alphadia.calibration.tolerance import TrueMatchDistribution
from alphadia.constants.keys import SearchTolerance
from alphadia.constants.settings import CalibrationLoop
from alphadia.exceptions import NoOptimizationLockTargetError
from alphadia.workflow.managers.calibration_manager import CalibrationEstimators
from alphadia.workflow.managers.optimization_manager import OptimizationManager
from alphadia.workflow.peptidecentric.optimization_handler import (
    CalibrationCheckpoint,
    CalibrationResult,
    LockSearch,
    OptimizationHandler,
)
from alphadia.workflow.peptidecentric.rust.optimization_handler import (
    RustOptimizationHandler,
)
from alphadia.workflow.peptidecentric.rust.workflow import RustPeptideCentricWorkflow


@pytest.fixture
def mock_config():
    return {
        "general": {"save_figures": True},
        "output_directory": "",
        "calibration": {"min_correlation": 0.55, "max_fragments": 3},
    }


def test_filters_precursors_and_fragments_correctly(mock_config):
    # Given: precursors and fragments of a calibration round and a handler with the filter settings
    precursor_df = pd.DataFrame(
        {"qval": [0.005, 0.005, 0.011], "decoy": [0, 1, 0], "precursor_idx": [1, 2, 3]}
    )
    fragments_df = pd.DataFrame(
        {
            "precursor_idx": [1, 1, 1, 2, 1, 1],
            "mass_error": [1, 3, -2, 5, -201, 1],
            "correlation": [0.7, 0.5, 0.8, 0.6, 0.9, 0.95],
        }
    )
    instance = RustPeptideCentricWorkflow("test_instance", mock_config)
    instance.reporter = MagicMock()
    with patch(
        "alphadia.workflow.peptidecentric.rust.optimization_handler.RustOptimizationLock"
    ):
        instance._optimization_handler = RustOptimizationHandler(
            mock_config,
            MagicMock(),
            MagicMock(),
            MagicMock(),
            MagicMock(),
            MagicMock(),
            MagicMock(),
            MagicMock(),
        )

    # When: the handler filters the precursors and the fragments
    filtered_precursors, filtered_fragments = (
        instance._optimization_handler._filter_dfs(precursor_df, fragments_df)
    )

    # Then: only the confident target precursors and their best fragments remain
    pd.testing.assert_frame_equal(
        filtered_precursors,
        pd.DataFrame(
            {
                "qval": [0.005],
                "decoy": [0],
                "precursor_idx": [1],
            }
        ),
    )

    pd.testing.assert_frame_equal(
        filtered_fragments.reset_index(drop=True),
        pd.DataFrame(
            {
                "precursor_idx": [1, 1, 1],
                "mass_error": [1, -2, 1],
                "correlation": [0.95, 0.8, 0.7],
            }
        ),
        check_like=True,
    )


def _create_optimization_manager(
    ms2_error: float, rt_error: float
) -> OptimizationManager:
    """Make an optimization manager whose initial MS2 and RT tolerances are `ms2_error` and `rt_error` seconds."""
    return OptimizationManager(
        {
            "search_initial": {
                "ms1_tolerance": 5.0,
                "ms2_tolerance": ms2_error,
                "rt_tolerance": rt_error,
                "mobility_tolerance": 0.04,
                "num_candidates": 1,
            },
            "optimization_manager": {
                "fwhm_rt": 5.0,
                "fwhm_mobility": 0.01,
                "score_cutoff": 0.0,
            },
        }
    )


def _lock_search(handler, precursor_df: pd.DataFrame) -> LockSearch:
    """Make the search of the optimization lock that `_process_batch` of `handler` returns for `precursor_df`."""
    return LockSearch(
        extraction_handler=MagicMock(),
        batch=MagicMock(),
        precursor_df=precursor_df,
        rt_tolerance=handler._optimization_manager.rt_error,
        mobility_tolerance=handler._optimization_manager.mobility_error,
    )


def _create_handler_that_exhausts_the_batch_plan(total_elution_groups: int):
    """Make a handler whose optimization lock runs out of batches before the target."""
    optimization_manager = _create_optimization_manager(100.0, 800.0)
    with patch(
        "alphadia.workflow.peptidecentric.rust.optimization_handler.RustOptimizationLock"
    ):
        handler = RustOptimizationHandler(
            {
                "search_initial": {"num_candidates": 1},
                "search": {
                    "target_ms2_tolerance": 0.0,
                    "target_rt_tolerance": 0.0,
                },
                "calibration": {"max_steps": 20},
            },
            optimization_manager,
            MagicMock(),
            MagicMock(),
            MagicMock(),
            MagicMock(),
            MagicMock(has_ms1=False, has_mobility=False),
            create_extraction_handler=MagicMock(),
        )
    handler._optlock.has_target_num_precursors = False
    handler._optlock.batches_remaining.return_value = False
    handler._optlock.total_elution_groups = total_elution_groups
    handler._optlock.batch_plan = [(0, 1000)]
    handler._process_batch = MagicMock(
        side_effect=lambda: _lock_search(handler, pd.DataFrame())
    )
    handler._filter_dfs = MagicMock(return_value=(pd.DataFrame(), pd.DataFrame()))
    return handler, optimization_manager


def test_search_parameter_optimization_raises_without_candidates():
    """Test that a raw file without a single candidate fails instead of running unoptimized."""
    # given
    handler, _ = _create_handler_that_exhausts_the_batch_plan(total_elution_groups=0)

    # when / then
    with (
        patch(
            "alphadia.workflow.peptidecentric.optimization_handler.RecalibrationHandler"
        ),
        pytest.raises(NoOptimizationLockTargetError),
    ):
        handler.search_parameter_optimization()


def test_search_parameter_optimization_keeps_the_initial_tolerances_without_a_checkpoint():
    """Test that a raw file with candidates but too few identifications to calibrate keeps the initial tolerances."""
    # Given: a raw file with candidates and an optimization lock without batches left before the target
    handler, optimization_manager = _create_handler_that_exhausts_the_batch_plan(
        total_elution_groups=2000
    )

    # When: the handler runs the calibration loop
    with patch(
        "alphadia.workflow.peptidecentric.optimization_handler.RecalibrationHandler"
    ) as recalibration_handler:
        result = handler.search_parameter_optimization()

    # Then: the handler does not calibrate and keeps the initial tolerances
    recalibration_handler.return_value.recalibrate.assert_not_called()
    assert result.tolerances[SearchTolerance.MS2_ERROR] == 100.0
    assert result.tolerances[SearchTolerance.RT_ERROR] == 800.0


def _identifications(n_identified: int) -> pd.DataFrame:
    return pd.DataFrame({"precursor_idx": range(n_identified)})


def _create_calibration_loop_handler(
    identifications_per_round,
    rt_residual_intervals,
    *,
    target_ms2=10.0,
    identifications_per_refit=(),
    warm_up_rounds=0,
):
    """Make a handler whose searches find `identifications_per_round` identifications on a lock of 1000 elution
    groups. Its RT estimator gives one value of `rt_residual_intervals` per calibration. Refits of the classifier
    on the last search find `identifications_per_refit` identifications, then none. The lock reaches its target after
    `warm_up_rounds` grows."""
    config = {
        "search_initial": {"num_candidates": 1},
        "search": {
            "target_num_candidates": 1,
            "target_ms2_tolerance": target_ms2,
            "target_rt_tolerance": 0.0,
            "target_ms1_tolerance": 5.0,
            "target_mobility_tolerance": 0.0,
        },
        "calibration": {
            "max_steps": 10,
        },
    }
    optimization_manager = _create_optimization_manager(30.0, 800.0)
    with patch(
        "alphadia.workflow.peptidecentric.rust.optimization_handler.RustOptimizationLock"
    ):
        handler = RustOptimizationHandler(
            config,
            optimization_manager,
            MagicMock(),
            MagicMock(),
            MagicMock(),
            MagicMock(),
            MagicMock(has_ms1=False, has_mobility=False),
            create_extraction_handler=MagicMock(),
        )
    handler._optlock.has_target_num_precursors = warm_up_rounds == 0
    handler._optlock.batches_remaining.return_value = True
    n_grown = []

    def grow(_):
        n_grown.append(1)
        handler._optlock.has_target_num_precursors = len(n_grown) >= warm_up_rounds

    handler._optlock.grow.side_effect = grow
    handler._optlock.total_elution_groups = 1000
    handler._optlock.start_idx, handler._optlock.stop_idx = 0, 1000
    remaining_identifications = iter(identifications_per_round)

    def search():
        return _lock_search(handler, _identifications(next(remaining_identifications)))

    handler._process_batch = MagicMock(side_effect=search)
    remaining_refits = iter(identifications_per_refit)

    def refit(_search):
        return _identifications(next(remaining_refits, 0))

    handler._refit_classifier = MagicMock(side_effect=refit)
    handler._true_match_rt_distribution = MagicMock(return_value=None)
    handler._dia_data.rt_values = np.arange(0, 600, 0.5)
    handler._dia_data.cycle = np.zeros((1, 4, 1, 2))
    handler._filter_dfs = lambda precursor_df, _: (precursor_df, pd.DataFrame())
    remaining_rt_intervals = iter(rt_residual_intervals)
    handler._calibration_manager.get_estimator.return_value.ci.side_effect = (
        lambda df, quantile: next(remaining_rt_intervals)
    )
    return handler, optimization_manager


RT_TOLERANCE_FACTOR = CalibrationLoop.TOLERANCE_FACTOR[SearchTolerance.RT_ERROR]


def _rt_distribution(interval: float) -> MagicMock:
    """Make a fitted RT distribution of the true matches whose central interval is `interval`."""
    distribution = MagicMock(
        spec=TrueMatchDistribution, scale=20.0, df=5.0, window=200.0
    )
    distribution.interval.return_value = interval
    return distribution


@pytest.fixture(autouse=True)
def warm_up_min_identifications(monkeypatch):
    # Keeps the identification counts of the calibration loop tests small.
    monkeypatch.setattr(CalibrationLoop, "WARM_UP_MIN_IDENTIFICATIONS", 10)


def test_calibration_stops_when_tolerances_settle():
    """Test that the loop stops when no tolerance changes by more than the convergence threshold."""
    # Given: RT residual intervals of 100, 70 and 68 s
    handler, optimization_manager = _create_calibration_loop_handler(
        identifications_per_round=[20, 40, 41],
        rt_residual_intervals=[100.0, 70.0, 68.0],
    )

    # When: the handler runs the calibration loop
    with patch(
        "alphadia.workflow.peptidecentric.optimization_handler.RecalibrationHandler"
    ):
        result = handler.search_parameter_optimization()

    # Then: the third proposal changes by less than 10% and the handler keeps the second
    assert handler._process_batch.call_count == 3
    assert result.tolerances[SearchTolerance.RT_ERROR] == pytest.approx(
        RT_TOLERANCE_FACTOR * 70.0
    )
    assert result.tolerances[SearchTolerance.MS2_ERROR] == 10.0


def test_calibration_refits_the_classifier_until_identifications_stop_increasing():
    """Test that after the tolerances converge, the classifier is refit on the last search while it identifies more
    precursors, and the main search is calibrated on the identifications of the best refit."""
    # Given: tolerances that settle on the third round and refits that find 45, 50 and then 48 identifications
    handler, optimization_manager = _create_calibration_loop_handler(
        identifications_per_round=[20, 40, 41],
        rt_residual_intervals=[100.0, 70.0, 68.0],
        identifications_per_refit=[45, 50, 48],
    )

    # When: the handler runs the calibration loop
    with patch(
        "alphadia.workflow.peptidecentric.optimization_handler.RecalibrationHandler"
    ) as recalibration_handler:
        result = handler.search_parameter_optimization()

    # Then: the third refit stops the refits and the last calibration uses the 50 identifications of the second. The
    # main search gets them as its identified precursors.
    assert handler._process_batch.call_count == 3
    assert handler._refit_classifier.call_count == 3
    last_call = recalibration_handler.return_value.recalibrate.call_args_list[-1]
    assert len(last_call.args[0]) == 50
    assert list(optimization_manager.high_confidence_precursor_idx) == list(range(50))
    assert result.tolerances[SearchTolerance.RT_ERROR] == pytest.approx(
        RT_TOLERANCE_FACTOR * 70.0
    )


def test_calibration_discards_a_rejected_refit():
    """Test that a refit that identifies fewer precursors leaves the last search and the lock unchanged."""
    # Given: refits that find 45, 50 and then 48 identifications
    handler, _ = _create_calibration_loop_handler(
        identifications_per_round=[20, 40, 41],
        rt_residual_intervals=[100.0, 70.0, 68.0],
        identifications_per_refit=[45, 50, 48],
    )

    # When: the handler runs the calibration loop
    with patch(
        "alphadia.workflow.peptidecentric.optimization_handler.RecalibrationHandler"
    ):
        handler.search_parameter_optimization()

    # Then: the main search tolerances and the lock use the 50 identifications of the best refit
    searched = handler._true_match_rt_distribution.call_args.args[0]
    assert len(searched.precursor_df) == 50
    last_fdr = handler._optlock.update_with_fdr.call_args_list[-1]
    assert len(last_fdr.args[0]) == 50


def test_calibration_keeps_its_calibration_when_a_refit_finds_no_more_identifications():
    """Test that a refit that does not identify more precursors leaves the calibration of the converged round."""
    # Given: tolerances that settle on the third round and a refit that finds fewer identifications
    handler, _ = _create_calibration_loop_handler(
        identifications_per_round=[20, 40, 41],
        rt_residual_intervals=[100.0, 70.0, 68.0],
        identifications_per_refit=[39],
    )

    # When: the handler runs the calibration loop
    with patch(
        "alphadia.workflow.peptidecentric.optimization_handler.RecalibrationHandler"
    ) as recalibration_handler:
        handler.search_parameter_optimization()

    # Then: the handler refits once and the last calibration uses the 41 identifications of the converged round
    assert handler._refit_classifier.call_count == 1
    last_call = recalibration_handler.return_value.recalibrate.call_args_list[-1]
    assert len(last_call.args[0]) == 41


def test_searches_after_a_calibration_use_the_rt_prior_of_the_true_matches():
    """Test that the first search has no RT prior, a calibration sets it from the true matches, and a calibration
    whose true matches cannot be fitted keeps the RT prior of the calibration before."""
    # Given: three rounds, and true matches that can be fitted only in the first round
    handler, optimization_manager = _create_calibration_loop_handler(
        identifications_per_round=[20, 40, 41],
        rt_residual_intervals=[100.0, 70.0, 68.0],
    )
    handler._true_match_rt_distribution.side_effect = [_rt_distribution(55.0)] + [
        None
    ] * 10
    priors = []
    process_batch = handler._process_batch.side_effect

    def search():
        priors.append(optimization_manager.rt_prior)
        return process_batch()

    handler._process_batch.side_effect = search

    # When: the handler runs the calibration loop
    with patch(
        "alphadia.workflow.peptidecentric.optimization_handler.RecalibrationHandler"
    ):
        handler.search_parameter_optimization()

    # Then: only the first search is without the prior, and the main search keeps it
    assert priors == [None, (20.0, 5.0), (20.0, 5.0)]
    assert optimization_manager.rt_prior == (20.0, 5.0)


@pytest.mark.parametrize("has_mobility", [True, False])
def test_calibration_sets_the_mobility_prior_of_the_true_matches_of_a_run_with_ion_mobility(
    has_mobility,
):
    """Test that a calibration fits the mobility residuals of the true matches in the searched mobility tolerance,
    and sets the mobility prior from them, on a run with ion mobility only."""
    # Given: a search whose true matches can be fitted in mobility, on a run with or without ion mobility
    handler, optimization_manager = _create_calibration_loop_handler(
        identifications_per_round=[], rt_residual_intervals=[]
    )
    handler._dia_data.has_mobility = has_mobility
    handler._true_match_distribution = MagicMock(
        return_value=TrueMatchDistribution(scale=0.01, df=4.0, window=0.04)
    )
    search = _lock_search(handler, _identifications(20))

    # When: the handler calibrates on the search
    handler._calibrate(MagicMock(), search, MagicMock(), MagicMock())

    # Then: with ion mobility, the mobility residuals are fitted within the searched tolerance and give the prior
    if has_mobility:
        handler._true_match_distribution.assert_called_once_with(
            search, CalibrationEstimators.MOBILITY, search.mobility_tolerance
        )
        assert optimization_manager.mobility_prior == (0.01, 4.0)
    else:
        handler._true_match_distribution.assert_not_called()
        assert optimization_manager.mobility_prior is None


def test_main_search_takes_the_true_match_interval_of_an_automatic_rt_tolerance():
    """Test that an automatic RT tolerance is set from the true matches of the last calibration round."""
    # Given: tolerances that settle on the third round, and true matches whose 99% RT interval is 55 s
    handler, optimization_manager = _create_calibration_loop_handler(
        identifications_per_round=[20, 40, 41],
        rt_residual_intervals=[100.0, 70.0, 68.0],
    )
    distribution = _rt_distribution(55.0)
    handler._true_match_rt_distribution.return_value = distribution

    # When: the handler runs the calibration loop
    with patch(
        "alphadia.workflow.peptidecentric.optimization_handler.RecalibrationHandler"
    ):
        result = handler.search_parameter_optimization()

    # Then: the main search uses the true match interval for RT and the target for the targeted ms2 tolerance
    distribution.interval.assert_called_with(CalibrationLoop.TOLERANCE_QUANTILE)
    assert result.tolerances[SearchTolerance.RT_ERROR] == 55.0
    assert result.tolerances[SearchTolerance.MS2_ERROR] == 10.0


def test_main_search_rt_tolerance_is_at_least_ten_cycles():
    """Test that the RT tolerance of the main search does not fall below the minimum number of DIA cycles."""
    # Given: true matches with a 99% RT interval of 5 s, and the handler's DIA cycle of 4 spectra 0.5 s apart (2 s)
    handler, optimization_manager = _create_calibration_loop_handler(
        identifications_per_round=[20, 40, 41],
        rt_residual_intervals=[100.0, 70.0, 68.0],
    )
    handler._true_match_rt_distribution.return_value = _rt_distribution(5.0)

    # When: the handler runs the calibration loop
    with patch(
        "alphadia.workflow.peptidecentric.optimization_handler.RecalibrationHandler"
    ):
        result = handler.search_parameter_optimization()

    # Then: the main search uses the minimum of 10 cycles
    assert result.tolerances[SearchTolerance.RT_ERROR] == pytest.approx(
        CalibrationLoop.MIN_RT_TOLERANCE_CYCLES * 2.0
    )


def test_main_search_keeps_the_rt_tolerance_without_a_true_match_interval():
    """Test that the RT tolerance of the loop is kept when the true matches give no interval."""
    # Given: tolerances that settle on the third round and too few true matches for an interval
    handler, optimization_manager = _create_calibration_loop_handler(
        identifications_per_round=[20, 40, 41],
        rt_residual_intervals=[100.0, 70.0, 68.0],
    )

    # When: the handler runs the calibration loop
    with patch(
        "alphadia.workflow.peptidecentric.optimization_handler.RecalibrationHandler"
    ):
        result = handler.search_parameter_optimization()

    # Then: the RT tolerance stays at the converged value of the loop
    assert result.tolerances[SearchTolerance.RT_ERROR] == pytest.approx(
        RT_TOLERANCE_FACTOR * 70.0
    )


def test_main_search_keeps_a_targeted_rt_tolerance():
    """Test that a targeted RT tolerance is not replaced by the true match interval."""
    # Given: an RT target of 150 s
    handler, optimization_manager = _create_calibration_loop_handler(
        identifications_per_round=[20, 40],
        rt_residual_intervals=[100.0, 70.0],
    )
    handler._config["search"]["target_rt_tolerance"] = 150.0
    distribution = _rt_distribution(55.0)
    handler._true_match_rt_distribution.return_value = distribution

    # When: the handler runs the calibration loop
    with patch(
        "alphadia.workflow.peptidecentric.optimization_handler.RecalibrationHandler"
    ):
        result = handler.search_parameter_optimization()

    # Then: the main search uses the target
    distribution.interval.assert_not_called()
    assert result.tolerances[SearchTolerance.RT_ERROR] == 150.0


def test_calibration_restores_the_best_checkpoint_on_identification_loss():
    """Test that a round that loses identifications ends the loop with the tolerances of the best checkpoint and the
    latest calibration."""
    # Given: the third round loses more than half of the identifications of the second round
    handler, optimization_manager = _create_calibration_loop_handler(
        identifications_per_round=[20, 40, 15],
        rt_residual_intervals=[100.0, 40.0, 40.0],
    )

    # When: the handler runs the calibration loop
    with patch(
        "alphadia.workflow.peptidecentric.optimization_handler.RecalibrationHandler"
    ) as recalibration_handler:
        result = handler.search_parameter_optimization()

    # Then: the handler restores the tolerance of the second round and the last calibration used its 40 identifications
    assert result.tolerances[SearchTolerance.RT_ERROR] == pytest.approx(
        RT_TOLERANCE_FACTOR * 100.0
    )
    last_call = recalibration_handler.return_value.recalibrate.call_args_list[-1]
    assert len(last_call.args[0]) == 40


@pytest.mark.parametrize(
    ("n_identifications", "n_best", "n_elution_groups", "expected"),
    [(1000, 1100, 100_000, False), (10_000, 11_000, 1_000_000, True)],
)
def test_identification_loss_needs_more_than_the_counting_noise(
    n_identifications, n_best, n_elution_groups, expected
):
    """Test that the same loss of 9% in the identification rate counts only when the identifications are many enough
    to tell it from counting noise."""
    # Given: a checkpoint with 9% fewer identifications than the best checkpoint on the same number of elution groups
    best = CalibrationCheckpoint(n_best, n_elution_groups, tolerances={})
    checkpoint = CalibrationCheckpoint(
        n_identifications, n_elution_groups, tolerances={}
    )

    # When: the checkpoint is compared with the best checkpoint
    has_lost_identifications = checkpoint.has_lost_identifications(best)

    # Then: only the loss on ten times the identifications exceeds the noise
    assert has_lost_identifications == expected


def test_calibration_goes_on_when_the_identification_loss_is_within_the_counting_noise():
    """Test that a round with fewer identifications does not end the loop when the difference is counting noise."""
    # Given: the third round has 25% fewer identifications than the second, 30 instead of 40, and the RT residual
    # intervals settle in the fourth round
    handler, _ = _create_calibration_loop_handler(
        identifications_per_round=[20, 40, 30, 41],
        rt_residual_intervals=[100.0, 40.0, 30.0, 29.0],
    )

    # When: the handler runs the calibration loop
    with patch(
        "alphadia.workflow.peptidecentric.optimization_handler.RecalibrationHandler"
    ):
        result = handler.search_parameter_optimization()

    # Then: the loop goes on to the fourth round and converges there
    assert handler._process_batch.call_count == 4
    assert result.tolerances[SearchTolerance.RT_ERROR] == pytest.approx(
        RT_TOLERANCE_FACTOR * 30.0
    )


def test_converged_tolerances_go_forward_when_an_earlier_round_had_a_higher_rate():
    """Test that the main search takes the tolerances of the converged round, not those of an earlier round whose
    identification rate is higher within the noise."""
    # Given: the second round has 40 identifications, the third 38 and the tolerances converge in the third
    handler, _ = _create_calibration_loop_handler(
        identifications_per_round=[20, 40, 38],
        rt_residual_intervals=[100.0, 70.0, 68.0],
    )

    # When: the handler runs the calibration loop
    with patch(
        "alphadia.workflow.peptidecentric.optimization_handler.RecalibrationHandler"
    ):
        result = handler.search_parameter_optimization()

    # Then: the main search takes the tolerance that the converged round searched with
    assert result.tolerances[SearchTolerance.RT_ERROR] == pytest.approx(
        RT_TOLERANCE_FACTOR * 70.0
    )


def test_identification_loss_is_measured_per_elution_group():
    """Test that fewer identifications on a smaller lock do not count as a loss when the identification rate holds."""
    # Given: the lock shrinks to 500 elution groups after the second round and finds 30 instead of 40 identifications
    handler, optimization_manager = _create_calibration_loop_handler(
        identifications_per_round=[], rt_residual_intervals=[100.0, 40.0, 40.0]
    )
    rounds = iter([(20, 1000), (40, 1000), (30, 500)])

    def next_round():
        n_identified, n_elution_groups = next(rounds)
        handler._optlock.total_elution_groups = n_elution_groups
        return _lock_search(handler, _identifications(n_identified))

    handler._process_batch = MagicMock(side_effect=next_round)

    # When: the handler runs the calibration loop
    with patch(
        "alphadia.workflow.peptidecentric.optimization_handler.RecalibrationHandler"
    ):
        result = handler.search_parameter_optimization()

    # Then: the handler restores no checkpoint and the loop converges at the smaller tolerance
    assert result.tolerances[SearchTolerance.RT_ERROR] == pytest.approx(
        RT_TOLERANCE_FACTOR * 40.0
    )


def test_last_search_is_checked_before_the_loop_ends():
    """Test that the loop checks the round that searched with the last calibration for an identification loss."""
    # Given: two calibrations allowed, and the round that searched with the second calibration loses half the
    # identifications
    handler, optimization_manager = _create_calibration_loop_handler(
        identifications_per_round=[20, 40, 20], rt_residual_intervals=[100.0, 40.0]
    )
    handler._config["calibration"]["max_steps"] = 2

    # When: the handler runs the calibration loop
    with patch(
        "alphadia.workflow.peptidecentric.optimization_handler.RecalibrationHandler"
    ):
        result = handler.search_parameter_optimization()

    # Then: the handler takes the tolerance of the best checkpoint and not the tolerance of the last calibration
    assert result.tolerances[SearchTolerance.RT_ERROR] == pytest.approx(
        RT_TOLERANCE_FACTOR * 100.0
    )


def test_unfitted_estimator_keeps_the_current_tolerance():
    """Test that a tolerance whose estimator could not be fitted keeps its value and does not become 0."""
    # Given: the RT estimator fails to fit in every round
    handler, optimization_manager = _create_calibration_loop_handler(
        identifications_per_round=[20, 20], rt_residual_intervals=[None, None]
    )

    # When: the handler runs the calibration loop
    with patch(
        "alphadia.workflow.peptidecentric.optimization_handler.RecalibrationHandler"
    ):
        result = handler.search_parameter_optimization()

    # Then: RT keeps its initial tolerance and the handler still sets the targeted MS2 tolerance
    assert result.tolerances[SearchTolerance.RT_ERROR] == 800.0
    assert result.tolerances[SearchTolerance.MS2_ERROR] == 10.0


def test_expand_extends_the_lock_until_it_can_calibrate():
    """Test that the handler extends a lock with too few identifications to calibrate at the current tolerances."""
    # Given: 1 identification in the first batch and 20 after the lock extends
    handler, optimization_manager = _create_calibration_loop_handler(
        identifications_per_round=[1, 20, 20], rt_residual_intervals=[40.0, 40.0]
    )
    handler._optlock.has_target_num_precursors = False
    handler._optlock.batches_remaining.return_value = True

    def reach_target(_):
        handler._optlock.has_target_num_precursors = True

    handler._optlock.extend.side_effect = reach_target

    # When: the handler runs the calibration loop
    with patch(
        "alphadia.workflow.peptidecentric.optimization_handler.RecalibrationHandler"
    ) as recalibration_handler:
        result = handler.search_parameter_optimization()

    # Then: the first round only extends the lock and the calibration starts on the second round
    first_recalibration = recalibration_handler.return_value.recalibrate.call_args_list[
        0
    ]
    assert len(first_recalibration.args[0]) == 20
    assert result.tolerances[SearchTolerance.RT_ERROR] == pytest.approx(
        RT_TOLERANCE_FACTOR * 40.0
    )


def test_warm_up_calibrates_and_grows_the_lock():
    """Test that the handler calibrates a lock below its target as soon as it holds enough identifications. The lock
    then grows with the calibrated tolerances."""
    # Given: 15 identifications (enough to calibrate, below the target) and a lock that can grow
    handler, optimization_manager = _create_calibration_loop_handler(
        identifications_per_round=[15, 30, 30], rt_residual_intervals=[10.0, 60.0, 60.0]
    )
    handler._optlock.has_target_num_precursors = False
    handler._optlock.batches_remaining.return_value = True

    def reach_target(_):
        handler._optlock.has_target_num_precursors = True

    handler._optlock.grow.side_effect = reach_target

    # When: the handler runs the calibration loop
    with patch(
        "alphadia.workflow.peptidecentric.optimization_handler.RecalibrationHandler"
    ):
        result = handler.search_parameter_optimization()

    # Then: the warm-up round shrinks RT by at most half (800 -> 400), the lock grows and RT converges
    handler._optlock.grow.assert_called_once()
    assert result.tolerances[SearchTolerance.RT_ERROR] == pytest.approx(
        RT_TOLERANCE_FACTOR * 60.0
    )


def _create_handler_on_run(*, has_mobility: bool, target_ms2: float):
    """A handler for a run with or without ion mobility and the MS2 target `target_ms2`."""
    config = {
        "search": {
            "target_ms2_tolerance": target_ms2,
            "target_rt_tolerance": 0.0,
            "target_ms1_tolerance": 5.0,
            "target_mobility_tolerance": 0.0,
        },
    }
    with patch(
        "alphadia.workflow.peptidecentric.rust.optimization_handler.RustOptimizationLock"
    ):
        return RustOptimizationHandler(
            config,
            _create_optimization_manager(30.0, 800.0),
            MagicMock(),
            MagicMock(),
            MagicMock(),
            MagicMock(),
            MagicMock(has_ms1=True, has_mobility=has_mobility),
            create_extraction_handler=MagicMock(),
        )


def _warnings(handler) -> list[str]:
    return [
        call.args[0]
        for call in handler._reporter.log_string.call_args_list
        if call.kwargs.get("verbosity") == "warning"
    ]


@pytest.mark.parametrize("configured_target", [10.0, -1.0])
def test_timstof_ms2_tolerance_is_fixed_and_a_different_setting_warns(
    configured_target,
):
    # Given: timsTOF data with an MS2 target other than 15 ppm
    handler = _create_handler_on_run(has_mobility=True, target_ms2=configured_target)

    # When: calibration starts
    handler._warn_of_timstof_ms2_tolerance()
    target = handler._target_tolerance(SearchTolerance.MS2_ERROR)

    # Then: the MS2 target is 15 ppm, and one warning names the setting
    assert target == CalibrationLoop.TIMSTOF_MS2_TOLERANCE
    warnings = _warnings(handler)
    assert len(warnings) == 1
    assert "target_ms2_tolerance" in warnings[0]


def test_timstof_ms2_tolerance_of_the_same_setting_does_not_warn():
    # Given: timsTOF data with an MS2 target of 15 ppm
    handler = _create_handler_on_run(
        has_mobility=True, target_ms2=CalibrationLoop.TIMSTOF_MS2_TOLERANCE
    )

    # When: calibration starts
    handler._warn_of_timstof_ms2_tolerance()
    target = handler._target_tolerance(SearchTolerance.MS2_ERROR)

    # Then: the MS2 target is 15 ppm, and there is no warning
    assert target == CalibrationLoop.TIMSTOF_MS2_TOLERANCE
    assert _warnings(handler) == []


def test_ms2_tolerance_without_ion_mobility_follows_the_setting():
    # Given: data without ion mobility and an MS2 target of 10 ppm
    handler = _create_handler_on_run(has_mobility=False, target_ms2=10.0)

    # When: calibration starts
    handler._warn_of_timstof_ms2_tolerance()
    target = handler._target_tolerance(SearchTolerance.MS2_ERROR)

    # Then: the MS2 target is 10 ppm, and there is no warning
    assert target == 10.0
    assert _warnings(handler) == []


def test_targeted_tolerance_reaches_its_target_after_warm_up():
    """Test that the loop does not converge before the main search tolerance of a targeted parameter is its target.

    Warm-up halves MS2 per round (30 -> 15 -> 7.5). The step from 7.5 to the target of 7 is below the convergence
    threshold, but the lock was never searched at 7 (regression: the main search used 7.5 ppm)."""
    # Given: an MS2 target of 7 ppm, two warm-up rounds and then the lock target
    handler, optimization_manager = _create_calibration_loop_handler(
        identifications_per_round=[15, 15, 30, 30, 30],
        rt_residual_intervals=[60.0] * 5,
        target_ms2=7.0,
        warm_up_rounds=2,
    )
    searched_ms2 = []
    search = handler._process_batch.side_effect

    def search_and_record():
        searched_ms2.append(optimization_manager.ms2_error)
        return search()

    handler._process_batch.side_effect = search_and_record

    # When: the handler runs the calibration loop
    with patch(
        "alphadia.workflow.peptidecentric.optimization_handler.RecalibrationHandler"
    ):
        result = handler.search_parameter_optimization()

    # Then: the lock is searched at 7 ppm and the main search uses the target
    assert searched_ms2[:3] == [30.0, 15.0, 7.5]
    assert searched_ms2[-1] == 7.0
    assert result.tolerances[SearchTolerance.MS2_ERROR] == 7.0


def test_restored_checkpoint_keeps_the_target_of_a_targeted_tolerance():
    """Test that restoring a warm-up checkpoint does not bring back a targeted tolerance short of its target."""
    # Given: an MS2 target of 7 ppm; the warm-up round at 7.5 ppm is the best checkpoint and the round at 7 ppm loses
    # identifications
    handler, optimization_manager = _create_calibration_loop_handler(
        identifications_per_round=[15, 15, 40, 20],
        rt_residual_intervals=[60.0] * 4,
        target_ms2=7.0,
        warm_up_rounds=2,
    )

    # When: the handler runs the calibration loop
    with patch(
        "alphadia.workflow.peptidecentric.optimization_handler.RecalibrationHandler"
    ):
        result = handler.search_parameter_optimization()

    # Then: the RT tolerance of the best checkpoint is restored, MS2 keeps its target
    assert result.tolerances[SearchTolerance.RT_ERROR] == pytest.approx(200.0)
    assert result.tolerances[SearchTolerance.MS2_ERROR] == 7.0


def test_expand_after_warm_up_extends_with_the_calibration():
    """Test that a lock that goes back to expand after a warm-up round extends with the calibrated columns. The next
    extraction needs these columns (regression: KeyError 'rt_calibrated')."""
    # Given: 15 identifications (warm-up), then 5 (expand, below the threshold of 10), then the target
    handler, _ = _create_calibration_loop_handler(
        identifications_per_round=[15, 5, 30, 30], rt_residual_intervals=[100.0] * 4
    )
    handler._optlock.has_target_num_precursors = False
    handler._optlock.batches_remaining.return_value = True
    calls = []

    def extend(calibration_manager):
        calls.append(("extend", calibration_manager))
        handler._optlock.has_target_num_precursors = True

    handler._optlock.extend.side_effect = extend
    handler._optlock.grow.side_effect = lambda _: calls.append(("grow",))

    # When: the handler runs the calibration loop
    with patch(
        "alphadia.workflow.peptidecentric.optimization_handler.RecalibrationHandler"
    ):
        handler.search_parameter_optimization()

    # Then: the batch that expand adds gets the calibration of the warm-up round
    assert calls[:2] == [("grow",), ("extend", handler._calibration_manager)]


def test_search_parameter_optimization_sets_the_number_of_candidates_for_the_main_search(
    mock_config,
):
    """Test that the main search scores target_num_candidates peak groups after a calibration with one."""
    # given
    config = {**mock_config, "search": {"target_num_candidates": 3}}
    workflow = RustPeptideCentricWorkflow("test_instance", config)
    workflow._optimization_manager = MagicMock()
    workflow._calibration_manager = MagicMock()
    workflow._fdr_manager = MagicMock()
    workflow._spectral_library = MagicMock()
    workflow._dia_data = MagicMock()
    workflow.reporter = MagicMock()

    # when
    with (
        patch.object(
            RustPeptideCentricWorkflow, "OPTIMIZATION_HANDLER_CLASS"
        ) as handler_class,
        patch.object(RustPeptideCentricWorkflow, "_save_managers"),
    ):
        handler_class.return_value.search_parameter_optimization.return_value = (
            CalibrationResult({})
        )
        workflow.search_parameter_optimization()

    # then
    workflow.optimization_manager.update.assert_called_once_with(num_candidates=3)


def test_true_match_rt_distribution_fits_the_targets_of_the_search():
    """Test that the true match RT distribution is fitted on the target residuals of the search, weighted by the PEP
    from the target probability, within the RT tolerance that search used."""
    # Given: a last search with two targets and one decoy, searched with an RT tolerance of 120 s
    handler, _ = _create_calibration_loop_handler(
        identifications_per_round=[], rt_residual_intervals=[]
    )
    del handler._true_match_rt_distribution
    precursor_df = pd.DataFrame({"decoy": [0, 1, 0], "proba": [0.1, 0.8, 0.3]})
    search = LockSearch(
        extraction_handler=MagicMock(),
        batch=MagicMock(),
        precursor_df=precursor_df,
        rt_tolerance=120.0,
        mobility_tolerance=0.04,
    )
    estimator = handler._calibration_manager.get_estimator.return_value
    estimator.is_fitted = True
    estimator.calc_deviation.return_value = np.array(
        [[0, 0, 4.0, 0], [0, 0, 50.0, 0], [0, 0, -7.0, 0]]
    )
    module = "alphadia.workflow.peptidecentric.optimization_handler"

    fitted = TrueMatchDistribution(scale=10.0, df=5.0, window=120.0)

    # When: the handler fits the RT distribution of the true matches
    with (
        patch(
            f"{module}.posterior_error_probability",
            return_value=np.array([0.01, 0.9, 0.2]),
        ) as pep,
        patch.object(TrueMatchDistribution, "fit", return_value=fitted) as fit,
    ):
        distribution = handler._true_match_rt_distribution(search)

    # Then: the PEP uses the target probabilities and the fit gets the targets only, within the searched window
    assert distribution is fitted
    np.testing.assert_allclose(pep.call_args.args[0], [0.9, 0.2, 0.7])
    np.testing.assert_array_equal(pep.call_args.args[1], [False, True, False])
    residuals, target_pep, window = fit.call_args.args
    np.testing.assert_allclose(residuals, [4.0, -7.0])
    np.testing.assert_allclose(target_pep, [0.01, 0.2])
    assert window == 120.0


def test_rust_backend_calibrates_the_ms1_after_the_calibration_loop():
    """Test that on the Rust backend the calibration rounds leave the precursor m/z out, and the MS1 calibration after
    the loop sets the MS1 tolerance of the main search."""
    # Given: a raw file with MS1 scans and a calibration loop that converges on its third search
    handler, optimization_manager = _create_calibration_loop_handler(
        identifications_per_round=[20, 40, 41],
        rt_residual_intervals=[100.0, 70.0, 68.0],
    )
    handler._dia_data.has_ms1 = True
    handler._calibration_manager.estimator_groups = {
        "precursor": {"mz": MagicMock(), "rt": MagicMock()}
    }
    handler._calibrate_ms1 = MagicMock(return_value=3.0)

    # When: the handler runs the calibration loop
    with patch(
        "alphadia.workflow.peptidecentric.optimization_handler.RecalibrationHandler"
    ) as recalibration_handler:
        result = handler.search_parameter_optimization()

    # Then: the rounds fit the precursor RT only and the MS1 calibration of the last search sets the MS1 tolerance
    assert recalibration_handler.call_args.kwargs["precursor_estimators"] == ["rt"]
    assert handler._loop_tolerances() == [
        SearchTolerance.MS2_ERROR,
        SearchTolerance.RT_ERROR,
    ]
    handler._calibrate_ms1.assert_called_once()
    last_search = handler._calibrate_ms1.call_args.args[0]
    assert len(last_search.precursor_df) == 41
    assert result.tolerances[SearchTolerance.MS1_ERROR] == 3.0


def _ms1_calibration_handler(ms1_tolerances, *, target_ms1=0.0):
    """Make a handler whose MS1 calibration rounds find five identifications with an M0 peak and one without, and
    which proposes one automatic MS1 tolerance of `ms1_tolerances` per round."""
    handler, optimization_manager = _create_calibration_loop_handler(
        identifications_per_round=[], rt_residual_intervals=[]
    )
    handler._config["search"]["target_ms1_tolerance"] = target_ms1
    optimization_manager.ms1_error = 30.0
    handler._score_ms1 = MagicMock(
        return_value=pd.DataFrame(
            {
                "precursor_idx": range(6),
                "ms1_ppm_signed": [1.0, -0.5, 2.0, 0.3, -1.2, 0.0],
            }
        )
    )
    remaining_tolerances = iter(ms1_tolerances)
    propose = handler._propose_ms1_tolerance
    handler._propose_ms1_tolerance = MagicMock(
        side_effect=lambda df, window: (
            propose(df, window) if target_ms1 > 0 else next(remaining_tolerances)
        )
    )
    search = _lock_search(
        handler,
        pd.DataFrame({"precursor_idx": range(7), "qval": 0.0, "decoy": [0] * 6 + [1]}),
    )
    return handler, optimization_manager, search


MS1_TOLERANCE_FACTOR = CalibrationLoop.TOLERANCE_FACTOR[SearchTolerance.MS1_ERROR]


def test_ms1_calibration_fits_the_precursor_mz_until_the_tolerance_converges():
    # Given: proposed MS1 tolerances of 12, 4.8 and 4.7 ppm
    handler, optimization_manager, search = _ms1_calibration_handler([12.0, 4.8, 4.7])

    # When: the handler calibrates the MS1
    tolerance = handler._calibrate_ms1(search)

    # Then: each round scores the target identifications and fits the precursor m/z on those with an M0 peak
    assert handler._score_ms1.call_count == 3
    identifications = handler._score_ms1.call_args.args[1]
    assert identifications["precursor_idx"].tolist() == list(range(6))
    fit = handler._calibration_manager.fit.call_args
    assert fit.args[0]["precursor_idx"].tolist() == list(range(5))
    assert fit.kwargs["estimator_names"] == ["mz"]
    # and each round searches at the proposal before it, until the third changes by less than 10%
    windows = [call.args[1] for call in handler._propose_ms1_tolerance.call_args_list]
    assert windows == [30.0, 12.0, 4.8]
    assert optimization_manager.ms1_error == 4.8
    assert tolerance == 4.7


def test_ms1_calibration_reaches_a_targeted_ms1_tolerance():
    # Given: a targeted MS1 tolerance of 5 ppm
    handler, optimization_manager, search = _ms1_calibration_handler([], target_ms1=5.0)

    # When: the handler calibrates the MS1
    tolerance = handler._calibrate_ms1(search)

    # Then: the second round searches at the target and the MS1 tolerance is the target
    assert handler._score_ms1.call_count == 2
    assert tolerance == 5.0
    assert handler._calibration_manager.fit.call_count == 2


def test_ms1_calibration_keeps_the_tolerance_without_an_m0_peak():
    # Given: identifications without an M0 peak
    handler, optimization_manager, search = _ms1_calibration_handler([])
    handler._score_ms1.return_value = handler._score_ms1.return_value.assign(
        ms1_ppm_signed=0.0
    )

    # When: the handler calibrates the MS1
    tolerance = handler._calibrate_ms1(search)

    # Then: the precursor m/z is not calibrated and the MS1 tolerance stays
    handler._calibration_manager.fit.assert_not_called()
    assert tolerance == 30.0


@pytest.mark.skipif(
    not hasattr(FeatureSet, "Ms1Calibration"),
    reason="needs an alphadia-search-rs release with FeatureSet.Ms1Calibration",
)
@patch("alphadia.workflow.peptidecentric.rust.optimization_handler.observed_ms1_mz")
def test_rust_ms1_scoring_scores_the_extracted_identifications(
    mock_observed_ms1_mz,
):
    # Given: a last search that extracted two of three identifications
    handler, _, _ = _ms1_calibration_handler([])
    search = _lock_search(handler, pd.DataFrame())
    search.batch.candidates.to_arrays.return_value = (
        np.array([1, 2, 2], dtype=np.uint64),
        np.array([0, 0, 1], dtype=np.uint64),
    )
    identifications = pd.DataFrame(
        {"precursor_idx": [1, 2, 3], "rank": [0, 1, 0], "qval": 0.0}
    )

    # When: the MS1 of the identifications is scored
    features_df = RustOptimizationHandler._score_ms1(handler, search, identifications)

    # Then: a handler on these precursors scores their candidates with the MS1 calibration features, which get the
    # observed MS1 m/z of the m/z that the handler searched, not of the uncalibrated subset
    subset_idx = handler._spectral_library.subset.call_args.args[0]
    assert subset_idx.tolist() == [1, 2]
    selected_idx, selected_rank = search.batch.candidates.select.call_args.args
    assert selected_idx.tolist() == [1, 2]
    assert selected_rank.tolist() == [0, 1]
    handler._create_extraction_handler.assert_called_once_with(
        handler._spectral_library.subset.return_value
    )
    score_candidates = handler._create_extraction_handler.return_value.score_candidates
    score_candidates.assert_called_once_with(
        search.batch.candidates.select.return_value, FeatureSet.Ms1Calibration
    )
    mock_observed_ms1_mz.assert_called_once_with(
        score_candidates.return_value,
        handler._create_extraction_handler.return_value.spectral_library,
    )
    assert features_df is score_candidates.return_value
    score_candidates.return_value.__setitem__.assert_called_once_with(
        "mz_observed", mock_observed_ms1_mz.return_value
    )


def test_ms1_tolerance_shrinks_below_the_window():
    """Test that the MS1 tolerance shrinks with other precursors' MS1 peaks in the window, where the interval of all
    residuals, as the MS2 calibration takes it, stays close to the window."""
    # Given: MS1 residuals at 30 ppm, 85% true matches with a spread of 1.5 ppm and 15% other peaks over the window
    handler, _, _ = _ms1_calibration_handler([])
    rng = np.random.default_rng(0)
    residuals = np.concatenate([rng.normal(0, 1.5, 850), rng.uniform(-30, 30, 150)])
    estimator = handler._calibration_manager.get_estimator.return_value
    estimator.is_fitted = True
    estimator.calc_deviation.return_value = np.stack(
        [residuals, np.zeros_like(residuals), residuals], axis=1
    )

    # When: the MS1 tolerance is proposed
    tolerance = OptimizationHandler._propose_ms1_tolerance(
        handler, pd.DataFrame(), 30.0
    )

    # Then: the interval of all residuals is close to the window, the tolerance well below it
    assert np.percentile(np.abs(residuals), 99) > 20.0
    expected = MS1_TOLERANCE_FACTOR * stats.norm.ppf(0.995) * 1.5
    assert tolerance == pytest.approx(expected, rel=0.15)


@pytest.mark.parametrize(
    ("true_match_interval", "expected_interval"),
    [
        (30.0, 30.0),
        (0.9, CalibrationLoop.MIN_RT_TOLERANCE_CYCLES * 2.0),  # cycles of 2 s
        (None, 50.0),
    ],
)
def test_calibration_searches_rt_wider_than_the_main_search_would(
    true_match_interval, expected_interval
):
    # Given: identifications whose residuals span 50 s, chance matches included
    handler, _ = _create_calibration_loop_handler(
        identifications_per_round=[], rt_residual_intervals=[50.0]
    )
    handler._true_match_rt_distribution.return_value = _rt_distribution(
        true_match_interval
    )

    # When: the RT tolerance of the next round is proposed
    tolerance = handler._propose_tolerance(
        SearchTolerance.RT_ERROR, None, None, MagicMock()
    )

    # Then: it is a multiple of the main search tolerance, or of all residuals without a true match interval
    assert tolerance == RT_TOLERANCE_FACTOR * expected_interval


@pytest.mark.parametrize("current_ms2_error", [30.0, 4.0])
def test_ms2_tolerance_does_not_depend_on_the_current_tolerance(current_ms2_error):
    # Given: a search at the current tolerance, and fragment centroids that spread by 2 ppm in the initial tolerance
    handler, optimization_manager, search = _ms1_calibration_handler([])
    handler._config["search"]["target_ms2_tolerance"] = 0.0
    handler._config["search_initial"]["ms2_tolerance"] = 30.0
    handler._config["calibration"]["min_correlation"] = 0.7
    optimization_manager.update(ms2_error=current_ms2_error)
    search.batch.candidates.to_arrays.return_value = (
        np.array([1], dtype=np.uint64),
        np.array([0], dtype=np.uint64),
    )
    residuals = np.random.default_rng(0).normal(0, 2.0, 2000)
    estimator = handler._calibration_manager.get_estimator.return_value
    estimator.is_fitted = True
    estimator.calc_deviation.return_value = np.stack([residuals] * 3, axis=1)

    # When: the MS2 tolerance is proposed
    identifications = pd.DataFrame({"precursor_idx": [1], "rank": [0]})
    tolerance = handler._propose_tolerance(
        SearchTolerance.MS2_ERROR, identifications, pd.DataFrame(), search
    )

    # Then: it covers the centroids, which were extracted within the initial tolerance
    search.extraction_handler.fragment_centroids.assert_called_once_with(
        search.batch.candidates.select.return_value, 30.0, 0.7
    )
    factor = CalibrationLoop.TOLERANCE_FACTOR[SearchTolerance.MS2_ERROR]
    assert tolerance == pytest.approx(factor * stats.norm.ppf(0.995) * 2.0, rel=0.1)


@pytest.mark.parametrize(
    ("proposed", "expected"), [(5.0, 5.0), (None, 7.5)], ids=["fitted", "not fitted"]
)
def test_rust_main_search_takes_the_ms2_tolerance_of_the_last_search(
    proposed, expected
):
    # Given: a checkpoint at 7.5 ppm before the last search
    handler = MagicMock(spec=RustOptimizationHandler)
    handler._optlock = MagicMock()
    handler._target_tolerance.side_effect = lambda name: (
        None if name == SearchTolerance.MS2_ERROR else 1.0
    )
    handler._filter_dfs.return_value = (MagicMock(), MagicMock())
    handler._propose_tolerance.return_value = proposed
    checkpoint = CalibrationCheckpoint(
        n_identifications=1,
        n_elution_groups=1,
        tolerances={SearchTolerance.MS2_ERROR: 7.5},
    )

    # When: the tolerances of the main search are set
    tolerances = RustOptimizationHandler._main_search_tolerances(
        handler, checkpoint, MagicMock()
    )

    # Then: the last search gives the MS2 tolerance, or the checkpoint when it could not be fitted
    assert tolerances[SearchTolerance.MS2_ERROR] == expected
