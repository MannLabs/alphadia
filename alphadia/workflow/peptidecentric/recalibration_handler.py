from dataclasses import dataclass

import numpy as np
import pandas as pd

from alphadia.constants.settings import PeakGroupScoreCutoff
from alphadia.reporting.reporting import Pipeline
from alphadia.workflow.config import Config
from alphadia.workflow.managers.calibration_manager import (
    CalibrationGroups,
    CalibrationManager,
)


@dataclass(frozen=True)
class PeakParameters:
    """Peak widths and the minimum peak group score that candidate selection takes from the identifications.

    Only the python backend selects with `score_cutoff`. The rust backend keeps the candidates down to a q-value, see
    `CandidateSelection`.
    """

    fwhm_rt: float
    #: None for a run without ion mobility, which has no mobility peak to measure.
    fwhm_mobility: float | None
    score_cutoff: float


def peak_parameters(
    identifications: pd.DataFrame, memory_saving: bool, has_mobility: bool
) -> PeakParameters:
    """Return the median peak widths of the identifications and the minimum peak group score.

    The mobility peak width is measured only on a run with ion mobility (`has_mobility`). The score cutoff is a factor
    times a low percentile of the peak group scores of the identifications, see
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
        fwhm_mobility=identifications["fwhm_mobility"].median()
        if has_mobility
        else None,
        score_cutoff=factor * np.percentile(identifications["score"], percentile),
    )


class RecalibrationHandler:
    """Calibrates the library on identifications and derives the peak parameters of the next search."""

    def __init__(
        self,
        config: Config,
        calibration_manager: CalibrationManager,
        reporter: Pipeline,
        figure_path: str,
        *,
        has_mobility: bool,
        precursor_estimators: list[str] | None = None,
    ):
        """`precursor_estimators` are the names of the precursor estimators that `recalibrate` fits, all if None.

        `has_mobility` is whether the run has ion mobility, and so a mobility peak width.
        """
        self._config = config
        self._has_mobility = has_mobility
        self._calibration_manager = calibration_manager
        self._reporter = reporter
        self._figure_path = figure_path
        self._precursor_estimators = precursor_estimators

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
            estimator_names=self._precursor_estimators,
        )
        self._calibration_manager.fit(
            fragments,
            CalibrationGroups.FRAGMENT,
            figure_path=self._figure_path,
        )
        parameters = peak_parameters(
            identifications,
            self._config["search"]["optimized_peak_group_score"],
            self._has_mobility,
        )
        self._reporter.log_string(f"Using score_cutoff {parameters.score_cutoff}")
        return parameters
