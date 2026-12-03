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

# The score cutoff of the main search is this share of the median selection score of the clear true matches, see
# `true_match_score_cutoff`. With 0.5 the cutoff is on average the one from the first percentile of the calibration
# identifications (HeLa 5 ng on libraries of 1.8 to 4.7 million precursors: 0.49 to 0.51).
CUTOFF_SHARE_OF_TRUE_MATCH_SCORE = 0.5
# Experiment only: another share.
CUTOFF_SHARE_ENV = "ALPHADIA_EXP_CUTOFF_SHARE"
# Experiment only: "true_matches" takes the score cutoff from `true_match_score_cutoff` instead of the calibration
# identifications. The share that reproduces the calibration cutoff is not the same for every sample: 0.5 for HeLa
# 5 ng on a 2 min gradient, 0.39 for HeLa on a long gradient, 0.24 for plasma, where the fixed share of 0.5 removed
# a fifth of the precursors.
CUTOFF_SOURCE_ENV = "ALPHADIA_EXP_CUTOFF_SOURCE"
CUTOFF_SOURCE_TRUE_MATCHES = "true_matches"
# Experiment only: write the selection score, the decoy flag and the selection evidence of every candidate of the
# main search to this parquet file, before any candidate is removed.
CANDIDATE_DUMP_ENV = "ALPHADIA_EXP_CANDIDATE_DUMP"
CANDIDATE_DUMP_COLUMNS = [
    "precursor_idx",
    "rank",
    "elution_group_idx",
    "decoy",
    "score",
]
# Experiment only: keep this number of the best candidates by selection score, whatever the cutoff.
KEEP_ROWS_ENV = "ALPHADIA_EXP_KEEP_ROWS"
# The clear true matches are counted above the score that this share of the decoy candidates exceeds.
CLEAR_DECOY_SHARE = 0.005


def true_match_score_cutoff(
    score: np.ndarray, is_decoy: np.ndarray, share: float
) -> float | None:
    """Return `share` times the median selection score of the clear true matches among the candidates.

    The clear true matches are the excess of the target over the decoy candidates above the score that
    `CLEAR_DECOY_SHARE` of the decoys exceed: a false target is as likely as a decoy to score that high. Their median
    score is where half of this excess lies above. It measures how high the true matches of this run score, from all
    candidates of the search and without a classifier, so it does not depend on how the calibration ran, and not on
    the size of the library. Returns None when there is no excess.
    """
    decoy_score = np.sort(score[is_decoy])[::-1]
    decoys_above = int(CLEAR_DECOY_SHARE * len(decoy_score))
    if decoys_above == 0:
        return None
    clear = score > decoy_score[decoys_above - 1]
    order = np.argsort(score[clear])[::-1]
    # the excess above each clear candidate, from the best down
    excess = np.cumsum(np.where(is_decoy[clear][order], -1, 1))
    if excess[-1] <= 0:
        return None
    median = score[clear][order][np.argmax(excess >= excess[-1] / 2)]
    return float(share * median)


# Candidate selection reports evidence that does not scale with intensity in columns with this prefix.
SELECTION_EVIDENCE_PREFIX = "selection_"
# The linear admission ranks the candidates above this share of the score cutoff and keeps as many as are above the
# cutoff. At 5 ng about three times as many candidates are above 0.68 times the cutoff as above the cutoff.
LINEAR_ADMISSION_POOL_SHARE = 0.68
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
        """Keep the best candidates above the score cutoff of the calibration, see `linear_admission_score`.

        Without selection evidence the candidates above the score cutoff are kept. With it, the candidates above
        `LINEAR_ADMISSION_POOL_SHARE` of the cutoff are ranked by a linear model on the selection score and the
        evidence, and as many of the best are kept as there are candidates above the cutoff.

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
        share = float(
            os.environ.get(CUTOFF_SHARE_ENV, CUTOFF_SHARE_OF_TRUE_MATCH_SCORE)
        )
        evidence_columns = [
            column
            for column in candidates_df.columns
            if column.startswith(SELECTION_EVIDENCE_PREFIX)
        ]
        is_linear = (
            len(evidence_columns) > 0 and os.environ.get(ADMISSION_ENV) != ADMISSION_RAW
        )
        if CANDIDATE_DUMP_ENV in os.environ:
            candidates_df[[*CANDIDATE_DUMP_COLUMNS, *evidence_columns]].to_parquet(
                os.environ[CANDIDATE_DUMP_ENV]
            )
        score = candidates_df["score"].to_numpy()
        score_cutoff = self._optimization_context.score_cutoff
        if KEEP_ROWS_ENV in os.environ:
            is_linear = False
            rows = min(int(os.environ[KEEP_ROWS_ENV]), num_before)
            score_cutoff = float(
                np.partition(score, num_before - rows)[num_before - rows]
            )
        if os.environ.get(CUTOFF_SOURCE_ENV) == CUTOFF_SOURCE_TRUE_MATCHES:
            true_match_cutoff = true_match_score_cutoff(
                score, candidates_df["decoy"].to_numpy() == 1, share
            )
            if true_match_cutoff is not None:
                score_cutoff = true_match_cutoff
        if is_linear:
            rows = int((score >= score_cutoff).sum())
            candidates_df = candidates_df[
                score >= LINEAR_ADMISSION_POOL_SHARE * score_cutoff
            ]
            admission_score = linear_admission_score(
                candidates_df[["score", *evidence_columns]].to_numpy(dtype=np.float64),
                candidates_df["decoy"].to_numpy() == 1,
                candidates_df["elution_group_idx"].to_numpy(),
            )
            num_ranked = len(candidates_df)
            candidates_df = candidates_df.iloc[
                np.sort(np.argsort(admission_score)[num_ranked - rows :])
            ]
        else:
            candidates_df = candidates_df[score >= score_cutoff]
        num_after = len(candidates_df)
        num_removed = num_before - num_after
        self._reporter.log_string(
            f"Removed {num_removed} precursors with score below cutoff {score_cutoff} "
            f"(from the calibration: {self._optimization_context.score_cutoff}"
            + (
                f"; kept the best {num_after} of {num_ranked} by a linear model on "
                f"{len(evidence_columns)} selection evidence columns)"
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
