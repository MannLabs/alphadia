import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm

from alphadia.constants.settings import PeakGroupScoreCutoff
from alphadia.reporting.reporting import Pipeline
from alphadia.workflow.config import Config
from alphadia.workflow.managers.calibration_manager import (
    CalibrationGroups,
    CalibrationManager,
)

# Experiment only: a fixed minimum peak group score instead of the one derived from the identifications.
SCORE_CUTOFF_ENV = "ALPHADIA_EXP_SCORE_CUTOFF"
# Experiment only: "lognormal" estimates the low score percentile from the core of the score distribution, see
# `low_score_percentile`.
CUTOFF_ESTIMATE_ENV = "ALPHADIA_EXP_CUTOFF_ESTIMATE"
CUTOFF_ESTIMATE_LOGNORMAL = "lognormal"
CORE_LOW_PERCENTILE = 10
CORE_MEDIAN_PERCENTILE = 50
# Experiment only: percentiles of the identification scores that every recalibration logs.
SCORE_STATISTICS_PERCENTILES = (1, 3, 5, 10, 25, 50, 75)


@dataclass(frozen=True)
class PeakParameters:
    """Peak widths and the minimum peak group score that candidate selection takes from the identifications."""

    fwhm_rt: float
    fwhm_mobility: float
    score_cutoff: float


def peak_parameters(
    identifications: pd.DataFrame, memory_saving: bool
) -> PeakParameters:
    """Return the median peak widths of the identifications and the minimum peak group score.

    The score cutoff is a factor times a low percentile of the peak group scores of the identifications, see
    `PeakGroupScoreCutoff`. `memory_saving` takes the higher cutoff of `search.optimized_peak_group_score`.
    """
    if memory_saving:
        factor = PeakGroupScoreCutoff.MEMORY_SAVING_FACTOR
        percentile = PeakGroupScoreCutoff.MEMORY_SAVING_PERCENTILE
    else:
        factor = PeakGroupScoreCutoff.FACTOR
        percentile = PeakGroupScoreCutoff.PERCENTILE
    return PeakParameters(
        fwhm_rt=identifications["fwhm_rt"].median(),
        fwhm_mobility=identifications["fwhm_mobility"].median(),
        score_cutoff=float(os.environ[SCORE_CUTOFF_ENV])
        if SCORE_CUTOFF_ENV in os.environ
        else factor * low_score_percentile(identifications["score"], percentile),
    )


def low_score_percentile(scores: pd.Series, percentile: float) -> float:
    """Return a low percentile of the scores.

    With the experiment variable set to "lognormal", the percentile is that of a log-normal distribution through the
    10th and the 50th percentile of the scores. The lowest scores of one to two thousand identifications differ
    between runs and fall with every calibration round; the core of the distribution does so half as much.
    """
    if os.environ.get(CUTOFF_ESTIMATE_ENV) != CUTOFF_ESTIMATE_LOGNORMAL:
        return float(np.percentile(scores, percentile))
    low, median = np.percentile(scores, [CORE_LOW_PERCENTILE, CORE_MEDIAN_PERCENTILE])
    tail_exponent = norm.ppf(percentile / 100) / norm.ppf(CORE_LOW_PERCENTILE / 100)
    return float(median * (low / median) ** tail_exponent)


class RecalibrationHandler:
    """Calibrates the library on identifications and derives the peak parameters of the next search."""

    def __init__(
        self,
        config: Config,
        calibration_manager: CalibrationManager,
        reporter: Pipeline,
        figure_path: str,
    ):
        self._config = config
        self._calibration_manager = calibration_manager
        self._reporter = reporter
        self._figure_path = figure_path

    def recalibrate(
        self, identifications: pd.DataFrame, fragments: pd.DataFrame
    ) -> PeakParameters:
        """Fit the MS1, MS2, RT and mobility calibration on the identifications and return their peak parameters.

        Parameters
        ----------
        identifications : pd.DataFrame
            Identified precursors, see `OptimizationHandler._filter_dfs`.

        fragments : pd.DataFrame
            Fragments of the identifications used for calibration, see `OptimizationHandler._filter_dfs`.

        """
        self._calibration_manager.fit(
            identifications,
            CalibrationGroups.PRECURSOR,
            figure_path=self._figure_path,
        )
        self._calibration_manager.fit(
            fragments,
            CalibrationGroups.FRAGMENT,
            figure_path=self._figure_path,
        )
        parameters = peak_parameters(
            identifications, self._config["search"]["optimized_peak_group_score"]
        )
        self._reporter.log_string(f"Using score_cutoff {parameters.score_cutoff}")
        quantiles = np.percentile(
            identifications["score"], SCORE_STATISTICS_PERCENTILES
        )
        self._reporter.log_string(
            f"Experiment: scores of {len(identifications)} identifications at percentiles "
            f"{SCORE_STATISTICS_PERCENTILES}: {np.round(quantiles, 3).tolist()}"
        )
        return parameters
