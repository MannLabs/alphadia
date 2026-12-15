from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Generic, TypeVar

import numpy as np
import pandas as pd
from alphabase.spectral_library.flat import SpecLibFlat

from alphadia.calibration.estimator import CalibrationEstimator
from alphadia.calibration.tolerance import (
    TrueMatchDistribution,
    main_search_mobility_tolerance,
    main_search_rt_tolerance,
    posterior_error_probability,
)
from alphadia.constants.keys import CalibrationPhase, SearchTolerance
from alphadia.constants.settings import (
    MAX_FRAGMENT_MZ_TOLERANCE,
    CalibrationLoop,
)
from alphadia.exceptions import NoOptimizationLockTargetError
from alphadia.fdr.utils import is_identification
from alphadia.raw_data import DiaData
from alphadia.reporting.reporting import Pipeline
from alphadia.workflow.config import Config
from alphadia.workflow.managers.calibration_manager import (
    CalibrationEstimators,
    CalibrationGroups,
    CalibrationManager,
)
from alphadia.workflow.managers.fdr_manager import FDRManager
from alphadia.workflow.managers.optimization_manager import (
    OptimizationManager,
    rt_tolerance_in_seconds,
)
from alphadia.workflow.optimizers.optimization_lock import OptimizationLock
from alphadia.workflow.peptidecentric.extraction_handler import ExtractionHandler
from alphadia.workflow.peptidecentric.recalibration_handler import RecalibrationHandler
from alphadia.workflow.peptidecentric.utils import log_precursor_df

ExtractionHandlerT = TypeVar("ExtractionHandlerT", bound=ExtractionHandler)

# Maps each tolerance name to its calibration group, its estimator and the config key of its target in `search`.
_TOLERANCES = {
    SearchTolerance.MS2_ERROR: (
        CalibrationGroups.FRAGMENT,
        CalibrationEstimators.MZ,
        "target_ms2_tolerance",
    ),
    SearchTolerance.MS1_ERROR: (
        CalibrationGroups.PRECURSOR,
        CalibrationEstimators.MZ,
        "target_ms1_tolerance",
    ),
    SearchTolerance.RT_ERROR: (
        CalibrationGroups.PRECURSOR,
        CalibrationEstimators.RT,
        "target_rt_tolerance",
    ),
    SearchTolerance.MOBILITY_ERROR: (
        CalibrationGroups.PRECURSOR,
        CalibrationEstimators.MOBILITY,
        "target_mobility_tolerance",
    ),
}


@dataclass
class CalibrationCheckpoint:
    """The tolerances that a calibrated round searched with, and the identification rate of the round."""

    identification_rate: float
    tolerances: dict[str, float]


@dataclass
class ExtractedBatch:
    """Extraction results for one batch of the optimization lock.

    `candidates` is a DataFrame for the Python backend and a `CandidateCollection` for the Rust backend.
    """

    candidates: "pd.DataFrame | CandidateCollection"  # noqa: F821
    precursors_df: pd.DataFrame
    fragments_df: pd.DataFrame


@dataclass
class LockSearch(Generic[ExtractionHandlerT]):
    """A search of the optimization lock, its FDR result and the RT tolerance it used.

    A refit of the classifier scores the same search again and replaces `precursor_df`.
    """

    extraction_handler: ExtractionHandlerT
    batch: ExtractedBatch
    precursor_df: pd.DataFrame
    rt_tolerance: float
    mobility_tolerance: float


@dataclass(frozen=True)
class CalibrationResult:
    """The tolerances that the main search takes from the calibration loop.

    The main search takes the calibration and the peak parameters of the last calibration, which the loop applies
    to the calibration and optimization managers.
    """

    tolerances: dict[str, float]


@dataclass(frozen=True)
class Refit(Generic[ExtractionHandlerT]):
    """A refit of the classifier that identified more precursors than the search before it.

    `search` is the refit search, `identifications` and `fragments` are its calibration data, see `_filter_dfs`.
    """

    search: LockSearch[ExtractionHandlerT]
    identifications: pd.DataFrame
    fragments: pd.DataFrame


class OptimizationHandler(ABC, Generic[ExtractionHandlerT]):
    """
    Handles the optimization of peptide-centric workflows.

    Each extraction backend has its own subclass, which extracts the batches of the optimization lock and performs FDR on them.
    """

    # Whether the precursor m/z is calibrated after the calibration loop, in an MS1 calibration of its own, see
    # `_calibrate_ms1`. Otherwise the calibration rounds calibrate it with the other values.
    CALIBRATES_MS1_AFTER_LOOP = False

    def __init__(
        self,
        config: Config,
        optimization_manager: OptimizationManager,
        calibration_manager: CalibrationManager,
        fdr_manager: FDRManager,
        reporter: Pipeline,
        spectral_library: SpecLibFlat,
        dia_data: "DiaData | DiaDataRust",  # noqa: F821
        create_extraction_handler: Callable[[SpecLibFlat], ExtractionHandlerT],
        figure_path: str | None = None,
    ):
        self._config = config
        self._optimization_manager = optimization_manager
        self._calibration_manager = calibration_manager
        self._fdr_manager = fdr_manager

        self._reporter = reporter
        self._spectral_library = spectral_library
        self._dia_data: DiaData | DiaDataRust = dia_data  # noqa: F821
        self._figure_path = figure_path
        self._create_extraction_handler = create_extraction_handler

        self._optlock: OptimizationLock = self._create_optimization_lock()

    def _create_optimization_lock(self) -> OptimizationLock:
        """Create the optimization lock on the spectral library."""
        return OptimizationLock(self._spectral_library, self._config)

    def _active_tolerances(self) -> list[str]:
        """Return the names of the tolerances that the raw file has data for."""
        names = [SearchTolerance.MS2_ERROR, SearchTolerance.RT_ERROR]
        if self._dia_data.has_ms1:
            names.append(SearchTolerance.MS1_ERROR)
        if self._dia_data.has_mobility:
            names.append(SearchTolerance.MOBILITY_ERROR)
        return names

    def _loop_tolerances(self) -> list[str]:
        """Return the names of the tolerances that the calibration rounds set."""
        return [
            name
            for name in self._active_tolerances()
            if not (
                self.CALIBRATES_MS1_AFTER_LOOP and name == SearchTolerance.MS1_ERROR
            )
        ]

    def _loop_precursor_estimators(self) -> list[str] | None:
        """Return the names of the precursor estimators that the calibration rounds fit, None for all."""
        if not self.CALIBRATES_MS1_AFTER_LOOP:
            return None
        return [
            name
            for name in self._calibration_manager.estimator_groups[
                CalibrationGroups.PRECURSOR
            ]
            if name != CalibrationEstimators.MZ
        ]

    def _target_tolerance(self, name: str) -> float | None:
        """Return the target of a targeted parameter, or None for an automatic parameter.

        The MS2 tolerance of timsTOF data is always `TIMSTOF_MS2_TOLERANCE`.
        """
        if name == SearchTolerance.MS2_ERROR and self._dia_data.has_mobility:
            return CalibrationLoop.TIMSTOF_MS2_TOLERANCE
        target = self._config["search"][_TOLERANCES[name][2]]
        if target <= 0:
            return None
        if name == SearchTolerance.RT_ERROR:
            return rt_tolerance_in_seconds(target, self._dia_data.rt_values.max())
        return target

    def _propose_tolerance(
        self, name: str, precursor_df: pd.DataFrame, fragments_df: pd.DataFrame
    ) -> float | None:
        """Propose a tolerance that covers the calibrated residuals of the identifications.

        A targeted parameter takes its target. An automatic parameter gets `TOLERANCE_FACTOR` times the
        `TOLERANCE_QUANTILE` interval of the residuals. The tolerance thus follows the spread of the true
        identifications and not the tail of chance matches in the current window. Return None when the estimator
        could not be fitted.
        """
        target = self._target_tolerance(name)
        if target is not None:
            return target
        group, estimator_name, _ = _TOLERANCES[name]
        df = fragments_df if group == CalibrationGroups.FRAGMENT else precursor_df
        estimator = self._calibration_manager.get_estimator(group, estimator_name)
        if name == SearchTolerance.MS2_ERROR:
            return self._propose_ms2_tolerance(estimator, fragments_df)
        interval = estimator.ci(df, CalibrationLoop.TOLERANCE_QUANTILE)
        if interval is None:
            return None
        return CalibrationLoop.TOLERANCE_FACTOR[name] * interval

    def _propose_ms2_tolerance(
        self, estimator: CalibrationEstimator, fragments_df: pd.DataFrame
    ) -> float | None:
        """Propose the MS2 tolerance from the calibrated fragment residuals of the identifications.

        The fragment peak closest to the m/z of a fragment is another ion's when its own is missing, and the search sees
        the residuals only within the current MS2 tolerance. The tolerance is therefore `TOLERANCE_FACTOR` times the
        `TOLERANCE_QUANTILE` interval of the true matches, see `TrueMatchDistribution.fit_with_background`, as for the
        MS1 tolerance. Returns None when it could not be fitted.
        """
        if not estimator.is_fitted:
            return None
        window = self._optimization_manager.ms2_error
        fit = TrueMatchDistribution.fit_with_background(
            estimator.calc_deviation(fragments_df)[:, 2], window
        )
        if fit is None:
            return None
        distribution, background_share = fit
        interval = distribution.interval(CalibrationLoop.TOLERANCE_QUANTILE)
        self._reporter.log_string(
            f"MS2 residuals at {window:.2f} ppm: true matches scale {distribution.scale:.2f} ppm, background share "
            f"{background_share:.2f}, {CalibrationLoop.TOLERANCE_QUANTILE:.0%} interval {'-' if interval is None else f'{interval:.2f}'} ppm",
            verbosity="progress",
        )
        return (
            None
            if interval is None
            else CalibrationLoop.TOLERANCE_FACTOR[SearchTolerance.MS2_ERROR] * interval
        )

    def _get_phase(self, n_identified: int) -> str:
        """Return the calibration phase of the current round, see `search_parameter_optimization`."""
        if self._optlock.has_target_num_precursors:
            return CalibrationPhase.CONVERGE
        if n_identified < CalibrationLoop.WARM_UP_MIN_IDENTIFICATIONS:
            return CalibrationPhase.EXPAND
        return CalibrationPhase.WARM_UP

    def _propose_tolerances(
        self, names: list[str], precursor_df: pd.DataFrame, fragments_df: pd.DataFrame
    ) -> dict[str, float]:
        """Propose every tolerance. A tolerance whose estimator could not be fitted keeps its current value."""
        next_tolerances = {}
        for name in names:
            tolerance = self._propose_tolerance(name, precursor_df, fragments_df)
            if tolerance is None:
                tolerance = self._optimization_manager.__dict__[name]
                self._reporter.log_string(
                    f"Calibration of {name} could not be fitted, keeping {tolerance:.2f}.",
                    verbosity="warning",
                )
            next_tolerances[name] = tolerance
        return next_tolerances

    def _has_converged(
        self,
        name: str,
        current_tolerances: dict[str, float],
        next_tolerances: dict[str, float],
    ) -> bool:
        """Return True when the round searched with a tolerance that the next round would keep.

        An automatic tolerance converged when it changes by at most `CONVERGENCE_THRESHOLD`. A targeted tolerance
        converged only when the round searched at its target, since warm-up can leave it short of the target by less
        than the threshold.
        """
        if self._target_tolerance(name) is not None:
            return current_tolerances[name] == next_tolerances[name]
        return (
            abs(next_tolerances[name] - current_tolerances[name])
            / max(current_tolerances[name], 1e-9)
            <= CalibrationLoop.CONVERGENCE_THRESHOLD
        )

    @staticmethod
    def _limit_warm_up_shrink(
        next_tolerances: dict[str, float], current_tolerances: dict[str, float]
    ) -> dict[str, float]:
        """Shrink each tolerance by at most the factor `WARM_UP_MAX_SHRINK`.

        The few identifications of a warm-up round give a noisy residual interval.
        """
        return {
            name: max(
                tolerance,
                current_tolerances[name] / CalibrationLoop.WARM_UP_MAX_SHRINK,
            )
            for name, tolerance in next_tolerances.items()
        }

    def search_parameter_optimization(self) -> CalibrationResult:
        """Calibrate the library and set the tolerances in one loop.

        An identification is a precursor at 1% FDR. Each round searches the optimization lock and scores the result.
        The number of identifications then selects one of three phases:

        - Expand (fewer than `WARM_UP_MIN_IDENTIFICATIONS`): too few identifications to calibrate. Extend the lock by the
          next batch of the plan and keep the earlier batches.
        - Warm-up (fewer than `optimization_lock_target`): calibrate and set every tolerance from the residuals, see
          `_propose_tolerance`. Each tolerance shrinks by at most `WARM_UP_MAX_SHRINK`. Grow the lock by the next
          batch and search it again from its first elution group.
        - Converge (at least `optimization_lock_target`): calibrate and set every tolerance from the residuals.
          Resize the lock to the smallest batch that is expected to hold the target and search it again.

        Each round that searched with a calibration is a checkpoint. Its identifications per extracted elution group
        give its identification rate, which compares across lock sizes. The loop stops in these cases:

        - In converge, no tolerance changes by more than `CONVERGENCE_THRESHOLD`.
        - The identification rate falls more than `MAX_IDENTIFICATION_LOSS` below the best checkpoint.
        - The loop did `max_steps` calibrations.
        - The plan has no batches left before the target.

        When the tolerances converged, the loop refits the classifier on the last search while the classifier
        identifies more precursors and calibrates on the best refit, see `_converge_classifier`. The best refit is a
        checkpoint with the tolerances of the converged round.

        In every case, the main search uses the tolerances of the best checkpoint and the latest calibration. An automatic RT tolerance holds `TOLERANCE_QUANTILE` of the true matches of the last search,
        weighted by the classifier, see `_main_search_tolerances`.

        With `CALIBRATES_MS1_AFTER_LOOP`, the rounds leave the precursor m/z and the MS1 tolerance out, and an MS1
        calibration on the identifications of the last search sets them after the loop, see `_calibrate_ms1`.

        Each calibration applies its peak parameters and the RT prior of its search to the optimization manager, see
        `_calibrate`. Searches before the first calibration have no RT prior. Returns the tolerances of the main
        search, which the caller applies.
        """
        log_string = self._reporter.log_string
        max_calibrations = self._config["calibration"]["max_steps"]
        names = self._loop_tolerances()

        recalibration_handler = RecalibrationHandler(
            self._config,
            self._calibration_manager,
            self._reporter,
            self._figure_path,
            precursor_estimators=self._loop_precursor_estimators(),
        )

        log_string("Starting initial search for precursors.", verbosity="progress")
        search = self._process_batch()
        best_checkpoint: CalibrationCheckpoint | None = None
        n_calibrations = 0
        while True:
            precursor_df_filtered, fragments_df_filtered = self._filter_dfs(
                search.precursor_df, self._optlock.fragments_df
            )
            n_identified = len(precursor_df_filtered)
            current_tolerances = {
                name: self._optimization_manager.__dict__[name] for name in names
            }

            # Score each search before the next decision, so that the loop checks every search.
            searched_calibrated = n_calibrations > 0
            if searched_calibrated:
                checkpoint = CalibrationCheckpoint(
                    identification_rate=n_identified
                    / self._optlock.total_elution_groups,
                    tolerances=current_tolerances,
                )
                if best_checkpoint is not None and checkpoint.identification_rate < (
                    (1 - CalibrationLoop.MAX_IDENTIFICATION_LOSS)
                    * best_checkpoint.identification_rate
                ):
                    log_string(
                        f"Identification rate dropped from {best_checkpoint.identification_rate:.4f} to {checkpoint.identification_rate:.4f}.",
                        verbosity="progress",
                    )
                    break
                if (
                    best_checkpoint is None
                    or checkpoint.identification_rate
                    >= best_checkpoint.identification_rate
                ):
                    best_checkpoint = checkpoint
                if n_calibrations >= max_calibrations:
                    log_string(
                        f"Tolerances did not converge within {max_calibrations} calibrations.",
                        verbosity="warning",
                    )
                    break

            if (
                not self._optlock.has_target_num_precursors
                and not self._optlock.batches_remaining()
            ):
                if self._optlock.total_elution_groups == 0:
                    raise NoOptimizationLockTargetError(
                        "The search extracted no candidate from the raw file."
                    )
                log_string(
                    "Insufficient number of precursors to continue optimization.",
                    verbosity="warning",
                )
                break

            phase = self._get_phase(n_identified)

            if phase == CalibrationPhase.EXPAND:
                log_string(
                    f"Calibration round [{phase}]: {n_identified} identifications "
                    f"on {self._optlock.total_elution_groups} elution groups, too few to calibrate."
                )
                # After a calibration, the new batch needs the calibrated columns that the earlier rounds use.
                self._optlock.extend(
                    self._calibration_manager if searched_calibrated else None
                )
                search = self._process_batch()
                continue

            self._calibrate(
                recalibration_handler,
                search,
                precursor_df_filtered,
                fragments_df_filtered,
            )
            n_calibrations += 1
            next_tolerances = self._propose_tolerances(
                names, precursor_df_filtered, fragments_df_filtered
            )
            if phase == CalibrationPhase.WARM_UP:
                next_tolerances = self._limit_warm_up_shrink(
                    next_tolerances, current_tolerances
                )
            log_string(
                f"Calibration round {n_calibrations} [{phase}]: {n_identified} identifications "
                f"on {self._optlock.total_elution_groups} elution groups; "
                + ", ".join(
                    f"{name} {current_tolerances[name]:.2f} -> {next_tolerances[name]:.2f}"
                    for name in names
                ),
                verbosity="progress",
            )

            # A tolerance can only converge after a search with a calibration.
            if (
                phase == CalibrationPhase.CONVERGE
                and searched_calibrated
                and all(
                    self._has_converged(name, current_tolerances, next_tolerances)
                    for name in names
                )
            ):
                log_string("Tolerances converged.", verbosity="progress")
                refit = self._converge_classifier(search, n_identified)
                if refit is not None:
                    search = refit.search
                    self._calibrate(
                        recalibration_handler,
                        refit.search,
                        refit.identifications,
                        refit.fragments,
                    )
                    refit_checkpoint = CalibrationCheckpoint(
                        identification_rate=len(refit.identifications)
                        / self._optlock.total_elution_groups,
                        tolerances=current_tolerances,
                    )
                    if (
                        refit_checkpoint.identification_rate
                        >= best_checkpoint.identification_rate
                    ):
                        best_checkpoint = refit_checkpoint
                break

            self._optimization_manager.update(**next_tolerances)
            if phase == CalibrationPhase.CONVERGE:
                if prune_summary := self._optlock.resize(self._calibration_manager):
                    log_string(prune_summary, verbosity="progress")
            else:
                self._optlock.grow(self._calibration_manager)
            search = self._process_batch()

        if best_checkpoint is None:
            log_string(
                "No checkpoint to take forward, keeping the initial tolerances.",
                verbosity="warning",
            )
            tolerances = self._optimization_manager.tolerances(names)
        else:
            tolerances = self._main_search_tolerances(best_checkpoint, search)
        if (
            self.CALIBRATES_MS1_AFTER_LOOP
            and SearchTolerance.MS1_ERROR in self._active_tolerances()
        ):
            tolerances[SearchTolerance.MS1_ERROR] = self._calibrate_ms1(search)
        result = CalibrationResult(tolerances)
        log_string(
            "Search parameter optimization finished. Values taken forward for search are:",
            verbosity="progress",
        )
        for name, tolerance in result.tolerances.items():
            log_string(f"{name:<15}: {tolerance:.4f}", verbosity="progress")
        return result

    def _calibrate(
        self,
        recalibration_handler: RecalibrationHandler,
        search: LockSearch[ExtractionHandlerT],
        identifications: pd.DataFrame,
        fragments: pd.DataFrame,
    ) -> None:
        """Calibrate on the identifications of `search` and apply the parameters that the next search selects with.

        These are the peak parameters of the identifications, the identified precursors and the RT prior: the
        distribution of the RT residuals of the true matches of the search, see `_true_match_rt_distribution`. When that
        distribution cannot be fitted, the RT prior of the calibration before stays.
        """
        parameters = recalibration_handler.recalibrate(identifications, fragments)
        self._optimization_manager.update(
            fwhm_rt=parameters.fwhm_rt,
            fwhm_mobility=parameters.fwhm_mobility,
            score_cutoff=parameters.score_cutoff,
            identified_precursor_idx=identifications["precursor_idx"].to_numpy(),
        )
        rt_distribution = self._true_match_rt_distribution(search)
        if rt_distribution is not None:
            self._optimization_manager.update(
                rt_prior=(rt_distribution.scale, rt_distribution.df)
            )
        mobility_distribution = self._true_match_mobility_distribution(search)
        if mobility_distribution is not None:
            self._optimization_manager.update(
                mobility_prior=(mobility_distribution.scale, mobility_distribution.df)
            )

    def _calibrate_ms1(self, search: LockSearch[ExtractionHandlerT]) -> float:
        """Calibrate the precursor m/z on the MS1 of the identifications of `search` and return the MS1 tolerance.

        This MS1 calibration follows the calibration loop, see `CALIBRATES_MS1_AFTER_LOOP`. Each round scores the MS1
        of the identifications at the current MS1 tolerance and precursor m/z calibration, see `_score_ms1`, fits the
        precursor m/z estimator on those with an M0 peak and proposes the MS1 tolerance from them, see
        `_propose_ms1_tolerance`. The rounds stop when the tolerance converged, see `_has_converged`, or after
        `calibration.max_steps` rounds.

        Returns the proposed tolerance of the last round, or the current tolerance when there are no identifications
        with an M0 peak or the tolerance could not be fitted.
        """
        name = SearchTolerance.MS1_ERROR
        identifications = search.precursor_df[is_identification(search.precursor_df)]
        tolerance = self._optimization_manager.ms1_error
        for n_round in range(1, self._config["calibration"]["max_steps"] + 1):
            ms1_identifications = identifications
            if len(identifications) > 0:
                ms1_df = self._score_ms1(search, identifications)
                ms1_identifications = ms1_df[ms1_df["ms1_ppm_signed"] != 0]
            proposed = None
            if len(ms1_identifications) > 0:
                self._calibration_manager.fit(
                    ms1_identifications,
                    CalibrationGroups.PRECURSOR,
                    figure_path=self._figure_path,
                    estimator_names=[CalibrationEstimators.MZ],
                )
                proposed = self._propose_ms1_tolerance(ms1_identifications, tolerance)
            if proposed is None:
                reason = (
                    "could not be fitted"
                    if len(ms1_identifications) > 0
                    else "found no identification with an M0 peak"
                )
                self._reporter.log_string(
                    f"MS1 calibration {reason}, keeping {name} {tolerance:.2f}.",
                    verbosity="warning",
                )
                return tolerance
            self._reporter.log_string(
                f"MS1 calibration round {n_round}: {len(ms1_identifications)} of {len(identifications)} "
                f"identifications with an M0 peak; {name} {tolerance:.2f} -> {proposed:.2f}",
                verbosity="progress",
            )
            converged = self._has_converged(name, {name: tolerance}, {name: proposed})
            tolerance = proposed
            if converged:
                break
            self._optimization_manager.update(ms1_error=tolerance)
        return tolerance

    def _propose_ms1_tolerance(
        self, ms1_identifications: pd.DataFrame, window: float
    ) -> float | None:
        """Propose the MS1 tolerance from the calibrated MS1 residuals of the identifications, searched at `window`.

        A targeted MS1 tolerance takes its target. The MS1 peak closest to an identified precursor is another
        precursor's when its own is missing, so the residuals spread over the whole window and their
        `TOLERANCE_QUANTILE` interval, which `_propose_tolerance` takes, could not shrink. The tolerance is therefore
        `TOLERANCE_FACTOR` times the `TOLERANCE_QUANTILE` interval of the true matches, see
        `TrueMatchDistribution.fit_with_background`. Returns None when it could not be fitted.
        """
        name = SearchTolerance.MS1_ERROR
        target = self._target_tolerance(name)
        if target is not None:
            return target
        estimator = self._calibration_manager.get_estimator(
            CalibrationGroups.PRECURSOR, CalibrationEstimators.MZ
        )
        if not estimator.is_fitted:
            return None
        fit = TrueMatchDistribution.fit_with_background(
            estimator.calc_deviation(ms1_identifications)[:, 2], window
        )
        if fit is None:
            return None
        distribution, background_share = fit
        interval = distribution.interval(CalibrationLoop.TOLERANCE_QUANTILE)
        self._reporter.log_string(
            f"MS1 residuals at {window:.2f} ppm: true matches scale {distribution.scale:.2f} ppm, background share "
            f"{background_share:.2f}, {CalibrationLoop.TOLERANCE_QUANTILE:.0%} interval {'-' if interval is None else f'{interval:.2f}'} ppm",
            verbosity="progress",
        )
        return (
            None
            if interval is None
            else CalibrationLoop.TOLERANCE_FACTOR[name] * interval
        )

    def _score_ms1(
        self, search: LockSearch[ExtractionHandlerT], identifications: pd.DataFrame
    ) -> pd.DataFrame:
        """Score the MS1 of the `identifications` of `search` with the current MS1 tolerance and calibration.

        Returns one row per identification that `search` extracted, with `mz_library`, the observed MS1 m/z
        `mz_observed` and its mass error `ms1_ppm_signed`, which is 0 without an M0 peak at the apex. Only the
        backends with `CALIBRATES_MS1_AFTER_LOOP` implement it.
        """
        raise NotImplementedError(
            f"{type(self).__name__} calibrates the MS1 in the calibration rounds."
        )

    def _main_search_tolerances(
        self, checkpoint: CalibrationCheckpoint, search: LockSearch[ExtractionHandlerT]
    ) -> dict[str, float]:
        """Return the tolerances of the main search.

        They are the tolerances of `checkpoint`, except that a targeted tolerance takes its target and an automatic RT
        tolerance comes from the true matches of `search`, the last search, see `main_search_rt_tolerance`.
        """
        # A targeted tolerance is not searched for, so it keeps its target even when warm-up left the checkpoint short
        # of it.
        tolerances = checkpoint.tolerances | {
            name: target
            for name in checkpoint.tolerances
            if (target := self._target_tolerance(name)) is not None
        }
        if self._target_tolerance(SearchTolerance.RT_ERROR) is None:
            rt_distribution = self._true_match_rt_distribution(search)
            interval = (
                None
                if rt_distribution is None
                else rt_distribution.interval(CalibrationLoop.TOLERANCE_QUANTILE)
            )
            if interval is not None:
                self._reporter.log_string(
                    f"RT interval of the true matches: {interval:.2f} (searched {rt_distribution.window:.2f}).",
                    verbosity="progress",
                )
            tolerances[SearchTolerance.RT_ERROR] = main_search_rt_tolerance(
                interval,
                tolerances[SearchTolerance.RT_ERROR],
                self._cycle_duration(),
            )
        if (
            SearchTolerance.MOBILITY_ERROR in tolerances
            and self._target_tolerance(SearchTolerance.MOBILITY_ERROR) is None
        ):
            mobility_distribution = self._true_match_mobility_distribution(search)
            interval = (
                None
                if mobility_distribution is None
                else mobility_distribution.interval(CalibrationLoop.TOLERANCE_QUANTILE)
            )
            if interval is not None:
                self._reporter.log_string(
                    f"Mobility interval of the true matches: {interval:.4f} (searched {mobility_distribution.window:.4f}).",
                    verbosity="progress",
                )
            tolerances[SearchTolerance.MOBILITY_ERROR] = main_search_mobility_tolerance(
                interval,
                tolerances[SearchTolerance.MOBILITY_ERROR],
                self._mobility_scan_step(),
            )
        return tolerances

    def _converge_classifier(
        self, search: LockSearch[ExtractionHandlerT], n_identified: int
    ) -> Refit[ExtractionHandlerT] | None:
        """Refit the classifier on `search` while it identifies more precursors.

        Each fit continues the training of the previous classifier, so the identifications of a round depend on how
        many rounds came before it. The score cutoff and the calibration of the main search come from the
        identifications of the last calibration. Converging the classifier on the last search makes them independent
        of the number of rounds the tolerances needed.

        Only a refit that identifies more precursors updates the lock. Every refit trains the one classifier of the
        FDR manager further, including the last refit that the loop rejects. Returns the best refit, or None when no
        refit identified more precursors.
        """
        best_refit = None
        for _ in range(CalibrationLoop.MAX_CLASSIFIER_REFITS):
            precursor_df = self._refit_classifier(search)
            identifications, fragments = self._filter_dfs(
                precursor_df, self._optlock.fragments_df
            )
            self._reporter.log_string(
                f"Classifier refit: {len(identifications)} identifications, before {n_identified}.",
                verbosity="progress",
            )
            if len(identifications) <= n_identified:
                break
            n_identified = len(identifications)
            search = replace(search, precursor_df=precursor_df)
            best_refit = Refit(search, identifications, fragments)
            self._optlock.update_with_fdr(precursor_df)
        return best_refit

    def _cycle_duration(self) -> float:
        """Return the mean duration of a DIA cycle in seconds."""
        cycle_length = self._dia_data.cycle.shape[1]
        return float(np.diff(self._dia_data.rt_values[::cycle_length]).mean())

    def _mobility_scan_step(self) -> float:
        """Return the mean 1/K0 step between neighbouring TIMS scans."""
        mobility = np.asarray(self._dia_data.mobility_values, dtype=np.float64)
        if len(mobility) < 2:
            return 0.0
        return float(np.abs(np.diff(mobility)).mean())

    def _true_match_mobility_distribution(
        self, search: LockSearch[ExtractionHandlerT]
    ) -> TrueMatchDistribution | None:
        """Fit the mobility residuals of the true matches of `search`, in the same way as `_true_match_rt_distribution`.

        Returns None for data without ion mobility.
        """
        if not self._dia_data.has_mobility:
            return None
        estimator = self._calibration_manager.get_estimator(
            CalibrationGroups.PRECURSOR, CalibrationEstimators.MOBILITY
        )
        if estimator is None or not estimator.is_fitted:
            return None
        precursor_df = search.precursor_df
        residuals = estimator.calc_deviation(precursor_df)[:, 2]
        is_decoy = precursor_df["decoy"].to_numpy() == 1
        pep = posterior_error_probability(
            1 - precursor_df["proba"].to_numpy(), is_decoy
        )
        valid = ~is_decoy & np.isfinite(residuals)
        return TrueMatchDistribution.fit(
            residuals[valid], pep[valid], search.mobility_tolerance
        )

    def _true_match_rt_distribution(
        self, search: LockSearch[ExtractionHandlerT]
    ) -> TrueMatchDistribution | None:
        """Fit the RT residuals of the true matches of `search`, see `TrueMatchDistribution.fit`.

        The calibration rounds search wider than the residuals of the true matches, so the search shows their tail.
        Its candidates are weighted by their posterior error probability. Returns None when the estimator is not
        fitted or the search holds too few likely true matches.
        """
        estimator = self._calibration_manager.get_estimator(
            CalibrationGroups.PRECURSOR, CalibrationEstimators.RT
        )
        if not estimator.is_fitted:
            return None
        precursor_df = search.precursor_df
        # The residuals use the calibration just fitted on this search, while the search was centred on the
        # calibration before it. After a few rounds both agree, so the shift is small against the searched tolerance
        # of 3 times the interval.
        residuals = estimator.calc_deviation(precursor_df)[:, 2]
        is_decoy = precursor_df["decoy"].to_numpy() == 1
        # The classifier probability `proba` is the probability of a decoy.
        pep = posterior_error_probability(
            1 - precursor_df["proba"].to_numpy(), is_decoy
        )
        return TrueMatchDistribution.fit(
            residuals[~is_decoy], pep[~is_decoy], search.rt_tolerance
        )

    def _refit_classifier(self, search: LockSearch[ExtractionHandlerT]) -> pd.DataFrame:
        """Perform FDR on `search` again, with the classifier trained further."""
        precursor_df = self._perform_fdr(search.extraction_handler, search.batch)
        log_precursor_df(self._reporter, precursor_df)
        return precursor_df

    def _process_batch(self) -> LockSearch[ExtractionHandlerT]:
        """Search the optimization lock: extract the current batch library and perform FDR on the whole lock."""
        self._reporter.log_string(
            f"=== Extracting elution groups {self._optlock.start_idx} to {self._optlock.stop_idx} ===",
            verbosity="progress",
        )

        extraction_handler = self._create_extraction_handler(
            self._optlock.batch_library
        )

        batch = self._extract_batch(extraction_handler)
        self._optlock.update_with_extraction(batch.precursors_df, batch.fragments_df)

        self._reporter.log_string(
            f"=== Extracted {len(self._optlock.features_df)} precursors and {len(self._optlock.fragments_df)} fragments ===",
            verbosity="progress",
        )

        precursor_df = self._perform_fdr(extraction_handler, batch)
        search = LockSearch(
            extraction_handler=extraction_handler,
            batch=batch,
            precursor_df=precursor_df,
            rt_tolerance=self._optimization_manager.rt_error,
            mobility_tolerance=self._optimization_manager.mobility_error,
        )

        self._optlock.update_with_fdr(precursor_df)

        log_precursor_df(self._reporter, precursor_df)

        return search

    @abstractmethod
    def _extract_batch(self, extraction_handler: ExtractionHandlerT) -> ExtractedBatch:
        """Select, score and quantify the candidates of the current batch library."""

    @abstractmethod
    def _perform_fdr(
        self, extraction_handler: ExtractionHandlerT, batch: ExtractedBatch
    ) -> pd.DataFrame:
        """Perform FDR on all precursors the optimization lock has collected so far.

        Returns
        -------
        pd.DataFrame
            Precursors with FDR results
        """

    def _filter_dfs(self, precursor_df: pd.DataFrame, fragments_df: pd.DataFrame):
        """Filters precursor and fragment dataframes to extract the most reliable examples for calibration.

        Parameters
        ----------
        precursor_df : pd.DataFrame
            Precursor dataframe after FDR correction.

        fragments_df : pd.DataFrame
            Fragment dataframe.

        Returns
        -------
        precursor_df_filtered : pd.DataFrame
            Filtered precursor dataframe, the identifications, see `is_identification`.

        fragments_df_filtered : pd.DataFrame
            Filtered fragment dataframe. Retained fragments belong to a retained precursor, have abs(mass_error) of at
            most MAX_FRAGMENT_MZ_TOLERANCE, a correlation above `calibration.min_correlation`, and are among the
            `calibration.max_fragments` fragments with the highest correlation.
        """
        precursor_df_filtered = precursor_df[is_identification(precursor_df)]

        precursor_idx_mask = fragments_df["precursor_idx"].isin(
            precursor_df_filtered["precursor_idx"]
        )
        mass_error_mask = (
            np.abs(fragments_df["mass_error"]) <= MAX_FRAGMENT_MZ_TOLERANCE
        )

        fragments_df_filtered = fragments_df[
            precursor_idx_mask & mass_error_mask
        ].sort_values(
            by=["correlation", "precursor_idx"], ascending=False
        )  # last sort to break ties

        # Determine the number of fragments to keep
        high_corr_count = (
            fragments_df_filtered["correlation"]
            > self._config["calibration"]["min_correlation"]
        ).sum()
        stop_rank = min(
            high_corr_count,
            self._config["calibration"]["max_fragments"],
        )

        # Select top fragments
        fragments_df_filtered = fragments_df_filtered.head(stop_rank)

        self._reporter.log_string(
            f"fragments_df: keeping {len(fragments_df_filtered)} of {len(fragments_df)} [{sum(precursor_idx_mask)=} {sum(mass_error_mask)=} {stop_rank=}"
        )

        return precursor_df_filtered, fragments_df_filtered
