import os
from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
from alphabase.spectral_library.flat import SpecLibFlat
from alphadia_search_rs import OptimizationContext
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from alphadia.raw_data import DiaData
from alphadia.reporting.reporting import Pipeline
from alphadia.workflow.config import Config
from alphadia.workflow.managers.fdr_manager import FDRManager
from alphadia.workflow.peptidecentric.column_name_handler import ColumnNameHandler

# Experiment only: the scores at these numbers of best candidates are logged before the score cutoff.
CANDIDATE_ROW_STATISTICS = (
    250_000,
    500_000,
    750_000,
    1_000_000,
    1_500_000,
    2_000_000,
    3_000_000,
)

# The score cutoff of the main search keeps this number of the best candidates per excess target, see
# `excess_score_cutoff`. 24 keeps as many candidates as the cutoff from the calibration identifications did on average
# at 5 ng (HeLa, 2 min).
ROWS_PER_EXCESS_TARGET = 24
# Experiment only: another number of candidates per excess target.
ROWS_PER_EXCESS_TARGET_ENV = "ALPHADIA_EXP_ROWS_PER_EXCESS_TARGET"
# The excess targets are counted above the score that this share of the decoy candidates exceeds.
EXCESS_DECOY_SHARE = 0.005


def excess_score_cutoff(
    score: np.ndarray, is_decoy: np.ndarray, rows_per_excess_target: float
) -> float | None:
    """Return the score cutoff that keeps `rows_per_excess_target` of the best candidates per excess target.

    The excess targets are the target candidates above the score that `EXCESS_DECOY_SHARE` of the decoy candidates
    exceed, minus the decoys above it. A false target is as likely as a decoy to score that high, so the excess
    estimates the true matches with a clear signal. It comes from all candidates of the search and from no classifier,
    so it does not depend on how the calibration ran. Returns None when there is no excess, and the lowest score when
    the candidates are fewer than the rows to keep.
    """
    decoy_score = np.sort(score[is_decoy])[::-1]
    decoys_above = int(EXCESS_DECOY_SHARE * len(decoy_score))
    if decoys_above == 0:
        return None
    threshold = decoy_score[decoys_above - 1]
    excess = int((score[~is_decoy] > threshold).sum()) - decoys_above
    if excess <= 0:
        return None
    rows = int(rows_per_excess_target * excess)
    if rows >= len(score):
        return float(score.min())
    return float(np.partition(score, len(score) - rows)[len(score) - rows])


# Candidate selection reports evidence that does not scale with intensity in columns with this prefix.
SELECTION_EVIDENCE_PREFIX = "selection_"
# The linear admission ranks this multiple of the candidates to keep, the best by selection score.
LINEAR_ADMISSION_POOL_FACTOR = 3
LINEAR_ADMISSION_FOLDS = 2
# Experiment only: "raw" keeps the best candidates by selection score although selection evidence is present.
ADMISSION_ENV = "ALPHADIA_EXP_ADMISSION"
ADMISSION_RAW = "raw"


def linear_admission_score(
    evidence: np.ndarray, is_decoy: np.ndarray, elution_group_idx: np.ndarray
) -> np.ndarray:
    """Return the log odds of a target for each candidate from a logistic regression on `evidence`.

    The regression separates the target from the decoy candidates. A false target is as likely as a decoy at every
    evidence, so the log odds rise only where true matches are. Each candidate is scored by a regression fitted
    without its elution group, which holds its decoy or target.
    """
    fold = elution_group_idx % LINEAR_ADMISSION_FOLDS
    score = np.empty(len(evidence))
    for held_out in range(LINEAR_ADMISSION_FOLDS):
        model = make_pipeline(StandardScaler(), LogisticRegression())
        model.fit(evidence[fold != held_out], ~is_decoy[fold != held_out])
        score[fold == held_out] = model.decision_function(evidence[fold == held_out])
    return score


class ExtractionHandler(ABC):
    """Base class for managing precursor and fragment extraction operations.

    A handler extracts from one DIA data object and one spectral library, both fixed at construction.
    """

    def __init__(
        self,
        config: Config,
        optimization_context: OptimizationContext,
        fdr_manager: FDRManager,
        reporter: Pipeline,
        column_name_handler: ColumnNameHandler,
        dia_data: "DiaData | DiaDataRust",  # noqa: F821
        spectral_library: SpecLibFlat,
    ):
        """
        Parameters
        ----------
        config : Config
            Workflow configuration
        optimization_context : OptimizationContext
            Search parameters of the current optimization state
        fdr_manager: FDRManager
            FDR manager
        reporter : Pipeline
            Reporter for logging
        column_name_handler : ColumnNameHandler
            Column name handler for data access
        dia_data : DiaData | DiaDataRust
            DIA data to extract from, in the format of the backend
        spectral_library : SpecLibFlat
            Spectral library containing precursors and fragments
        """
        self._config: Config = config
        self._optimization_context: OptimizationContext = optimization_context
        self._fdr_manager: FDRManager = fdr_manager
        self._reporter: Pipeline = reporter

        self._column_name_handler: ColumnNameHandler = column_name_handler
        self._dia_data = dia_data
        self._spectral_library: SpecLibFlat = spectral_library

    def select_candidates(self, apply_cutoff: bool = False) -> pd.DataFrame:
        """Select candidates from the DIA data based on the spectral library and apply cutoff if requested.

        Parameters
        ----------
        apply_cutoff : bool
            Whether to apply score cutoff filtering

        Returns
        -------
        pd.DataFrame
            Candidates dataframe
        """
        self._reporter.log_string(
            f"Extracting batch of {len(self._spectral_library.precursor_df)} precursors",
            verbosity="progress",
        )
        candidates_df = self._select_candidates()

        # plt.hist(candidates_df["score"], bins=100)

        if apply_cutoff:
            candidates_df = self._apply_score_cutoff(candidates_df)

        return candidates_df

    @abstractmethod
    def _select_candidates(self) -> pd.DataFrame:
        """Select candidates from the DIA data based on the spectral library.

        Returns
        -------
        pd.DataFrame
            DataFrame with selected candidates
        """

    def _apply_score_cutoff(self, candidates_df: pd.DataFrame) -> pd.DataFrame:
        """Keep the best candidates, see `excess_score_cutoff` and `linear_admission_score`.

        Without selection evidence the best by selection score are kept. With it, three times as many are ranked by a
        linear model on the selection score and the evidence, and the best third is kept.

        Parameters
        ----------
        candidates_df : pd.DataFrame
            DataFrame containing candidate matches

        Returns
        -------
        pd.DataFrame
            Filtered DataFrame with only candidates above score cutoff
        """
        # This is filter 1
        num_before = len(candidates_df)
        scores = np.sort(candidates_df["score"].to_numpy())[::-1]
        self._reporter.log_string(
            f"Experiment: score of the candidate at rows {CANDIDATE_ROW_STATISTICS} of {num_before}: "
            f"{[round(float(scores[min(row, num_before) - 1]), 3) for row in CANDIDATE_ROW_STATISTICS]}"
        )
        rows_per_excess_target = float(
            os.environ.get(ROWS_PER_EXCESS_TARGET_ENV, ROWS_PER_EXCESS_TARGET)
        )
        evidence_columns = [
            column
            for column in candidates_df.columns
            if column.startswith(SELECTION_EVIDENCE_PREFIX)
        ]
        is_linear = (
            len(evidence_columns) > 0 and os.environ.get(ADMISSION_ENV) != ADMISSION_RAW
        )
        score_cutoff = excess_score_cutoff(
            candidates_df["score"].to_numpy(),
            candidates_df["decoy"].to_numpy() == 1,
            rows_per_excess_target * (LINEAR_ADMISSION_POOL_FACTOR if is_linear else 1),
        )
        if score_cutoff is None:
            # no excess of targets: the cutoff from the calibration identifications
            is_linear = False
            score_cutoff = self._optimization_context.score_cutoff
        candidates_df = candidates_df[candidates_df["score"] >= score_cutoff]
        if is_linear:
            admission_score = linear_admission_score(
                candidates_df[["score", *evidence_columns]].to_numpy(dtype=np.float64),
                candidates_df["decoy"].to_numpy() == 1,
                candidates_df["elution_group_idx"].to_numpy(),
            )
            rows = len(candidates_df) // LINEAR_ADMISSION_POOL_FACTOR
            candidates_df = candidates_df.iloc[
                np.sort(np.argsort(admission_score)[len(candidates_df) - rows :])
            ]
        num_after = len(candidates_df)
        num_removed = num_before - num_after
        self._reporter.log_string(
            f"Removed {num_removed} precursors with score below cutoff {score_cutoff} "
            f"(from the calibration: {self._optimization_context.score_cutoff}, "
            f"{rows_per_excess_target} candidates per excess target"
            + (
                f", the best third by a linear model on {len(evidence_columns)} selection evidence columns)"
                if is_linear
                else ")"
            ),
        )
        return candidates_df

    def _log_parameters(self) -> None:
        """Log current extraction parameters."""
        for log_line in [
            "=== Search parameters used ===",
            f"{'rt_error':<15}: {self._optimization_context.rt_error}",
            f"{'mobility_error':<15}: {self._optimization_context.mobility_error}",
            f"{'num_candidates':<15}: {self._optimization_context.num_candidates}",
            f"{'ms1_error':<15}: {self._optimization_context.ms1_error}",
            f"{'ms2_error':<15}: {self._optimization_context.ms2_error}",
            f"{'fwhm_rt':<15}: {self._optimization_context.fwhm_rt}",
            f"{'quant_window':<15}: {self._config['search']['quant_window']}",
            "==============================================",
        ]:
            self._reporter.log_string(log_line, verbosity="info")

    @abstractmethod
    def quantify_candidates(
        self,
        candidates_filtered: pd.DataFrame,
        precursor_fdr_df: pd.DataFrame | None,
        top_k_fragments: int | None = None,
    ) -> tuple[pd.DataFrame | None, pd.DataFrame]:
        """Quantify candidates.

        Parameters
        ----------
        candidates_filtered : pd.DataFrame
            DataFrame with filtered candidates
        precursor_fdr_df : pd.DataFrame | None
            DataFrame with post-FDR precursor results. If given, FDR-related columns will be merged into the precursor results.
        top_k_fragments : int, optional
            top k fragments to use for quantification (only for the Python backend, None means default from config)
        Returns
        -------
        tuple[pd.DataFrame | None, pd.DataFrame]
            precursor dataframe incl. quantification (only Rust backend, None otherwise) and fragments dataframe

        """
