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
    """Peak widths and the minimum peak group score that candidate selection takes from a calibration search."""

    fwhm_rt: float
    fwhm_mobility: float
    score_cutoff: float


def signal_count_score_cutoff(
    candidates: pd.DataFrame, group_qval: pd.Series
) -> float | None:
    """Return the peak group score above which all but a small share of the signal among the `candidates` lies.

    A precursor can have several candidates, and an elution group is a target and its decoy. Of each elution group
    only the candidate with the highest score counts, its winner. Where no true peak group is present, the target and
    the decoy win equally often at every score. So the number of target winners above a score minus the number of
    decoy winners above it, the excess, estimates the number of true peak groups above that score. Going down from
    the highest score, the cutoff is the first score at which the excess reaches the share
    1 - `PeakGroupScoreCutoff.MAX_SIGNAL_LOSS` of the excess over all scores.

    Only the elution groups with a q-value below `PeakGroupScoreCutoff.MAX_GROUP_QVAL` are counted. Among all
    elution groups, the chance difference between the target and the decoy winners can exceed the share of the signal
    that may be lost, and the cutoff then falls far into the noise. A loose q-value removes most elution groups
    without a true peak group, targets as often as decoys.

    Unlike a percentile of the scores of the identifications, the count does not depend on which candidates the
    classifier accepts at the FDR threshold, so it varies less between random seeds.

    Parameters
    ----------
    candidates : pd.DataFrame
        All scored candidates of a search, targets and decoys, with the columns `elution_group_idx`, `decoy` and
        `score`.

    group_qval : pd.Series
        The lowest q-value of each elution group among all candidates of the FDR of the search, indexed by
        `elution_group_idx`, see `FDRManager.last_group_qval`.

    Returns
    -------
    float | None
        The score cutoff. None when the signal cannot be counted: no elution group is below the q-value, the counted
        candidates hold no decoy, or the target winners do not outnumber the decoy winners.

    """
    counted_groups = group_qval.index[
        group_qval.to_numpy() < PeakGroupScoreCutoff.MAX_GROUP_QVAL
    ]
    candidates = candidates[candidates["elution_group_idx"].isin(counted_groups)]
    if not (candidates["decoy"] == 1).any():
        return None
    winners = candidates.sort_values(
        "score", ascending=False, kind="stable"
    ).drop_duplicates("elution_group_idx")
    excess = np.cumsum(np.where(winners["decoy"].to_numpy() == 1, -1, 1))
    total_excess = excess[-1]
    if total_excess <= 0:
        return None
    n_above_cutoff = np.argmax(
        excess >= (1 - PeakGroupScoreCutoff.MAX_SIGNAL_LOSS) * total_excess
    )
    return float(winners["score"].to_numpy()[n_above_cutoff])


def score_cutoff_after_fall(
    count_cutoff: float,
    previous_count_cutoff: float,
    identification_scores: np.ndarray,
) -> float:
    """Return the score cutoff of a calibration search whose count is lower than the count of the search before.

    The count of the last calibration search can fall far below the counts of the searches before it, in one
    replicate and not in the others. The main search then scores many more candidates, which costs time and memory,
    for few more identifications. So the cutoff falls to the new count only if the fall is worth it: more than the
    share `PeakGroupScoreCutoff.MIN_IDENTIFICATION_GAIN` of the identifications of this search must have a score
    from the new count up to the count of the search before. Otherwise the count of the search before stays.

    Parameters
    ----------
    count_cutoff : float
        The count of this calibration search, see `signal_count_score_cutoff`.

    previous_count_cutoff : float
        The count of the calibration search before, higher than `count_cutoff`.

    identification_scores : np.ndarray
        The peak group scores of the identifications of this calibration search.

    Returns
    -------
    float
        `count_cutoff` if enough identifications lie between the two counts or there is no identification,
        `previous_count_cutoff` otherwise.

    """
    if len(identification_scores) == 0:
        return count_cutoff
    identification_gain = np.mean(
        (identification_scores >= count_cutoff)
        & (identification_scores < previous_count_cutoff)
    )
    if identification_gain > PeakGroupScoreCutoff.MIN_IDENTIFICATION_GAIN:
        return count_cutoff
    return previous_count_cutoff


class RecalibrationHandler:
    """Calibrates the library on identifications and derives the peak parameters of the next search."""

    def __init__(
        self,
        config: Config,
        calibration_manager: CalibrationManager,
        reporter: Pipeline,
        figure_path: str,
        precursor_estimators: list[str] | None = None,
    ):
        """`precursor_estimators` are the names of the precursor estimators that `recalibrate` fits, all if None."""
        self._config = config
        self._calibration_manager = calibration_manager
        self._reporter = reporter
        self._figure_path = figure_path
        self._precursor_estimators = precursor_estimators
        # the count of the calibration search before, see `_limit_fall_of_score_cutoff`
        self._previous_count_cutoff: float | None = None

    def recalibrate(
        self,
        identifications: pd.DataFrame,
        fragments: pd.DataFrame,
        candidates: pd.DataFrame,
        group_qval: pd.Series,
    ) -> PeakParameters:
        """Fit the MS1, MS2, RT and mobility calibration on the identifications and return their peak parameters.

        Parameters
        ----------
        identifications : pd.DataFrame
            Identified precursors, see `OptimizationHandler._filter_dfs`.

        fragments : pd.DataFrame
            Fragments of the identifications used for calibration, see `OptimizationHandler._filter_dfs`.

        candidates : pd.DataFrame
            All scored candidates of the search of the identifications, targets and decoys.

        group_qval : pd.Series
            The lowest q-value of each elution group in the FDR of that search. With `candidates` it gives the score
            cutoff, see `signal_count_score_cutoff`.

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
        score_cutoff = signal_count_score_cutoff(candidates, group_qval)
        if score_cutoff is None:
            # Without a count of the signal, no score is known to be free of it. The lowest score of the candidates
            # stands for no cutoff.
            score_cutoff = float(candidates["score"].min())
            self._reporter.log_string(
                "The signal of the calibration search could not be counted, the score cutoff is the lowest score of "
                "its candidates.",
                verbosity="warning",
            )
        else:
            score_cutoff = self._limit_fall_of_score_cutoff(
                score_cutoff, candidates, identifications
            )
        self._reporter.log_string(f"Using score_cutoff {score_cutoff}")
        return PeakParameters(
            fwhm_rt=identifications["fwhm_rt"].median(),
            fwhm_mobility=identifications["fwhm_mobility"].median(),
            score_cutoff=score_cutoff,
        )

    def _limit_fall_of_score_cutoff(
        self,
        count_cutoff: float,
        candidates: pd.DataFrame,
        identifications: pd.DataFrame,
    ) -> float:
        """Return the score cutoff for the count of this calibration search, see `score_cutoff_after_fall`.

        The count is compared with the count of the calibration search before, also when that search did not use its
        count as cutoff. The first counted search and a count that did not fall use the count.
        """
        previous_count_cutoff = self._previous_count_cutoff
        self._previous_count_cutoff = count_cutoff
        if previous_count_cutoff is None or count_cutoff >= previous_count_cutoff:
            return count_cutoff

        # the peak group scores of the identifications are read from their rows in the candidates
        keys = [
            key
            for key in ("precursor_idx", "rank")
            if key in identifications.columns and key in candidates.columns
        ]
        is_identified = pd.MultiIndex.from_frame(candidates[keys]).isin(
            pd.MultiIndex.from_frame(identifications[keys])
        )
        score_cutoff = score_cutoff_after_fall(
            count_cutoff,
            previous_count_cutoff,
            candidates["score"].to_numpy()[is_identified],
        )
        if score_cutoff > count_cutoff:
            self._reporter.log_string(
                f"The counted score cutoff {count_cutoff:.3f} gains too few identifications, the count of the "
                f"calibration before stays: {score_cutoff:.3f}"
            )
        return score_cutoff
