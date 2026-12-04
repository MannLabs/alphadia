from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
from alphabase.spectral_library.flat import SpecLibFlat
from alphadia_search_rs import OptimizationContext
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from alphadia.constants.settings import CandidateAdmission
from alphadia.raw_data import DiaData
from alphadia.reporting.reporting import Pipeline
from alphadia.workflow.config import Config
from alphadia.workflow.managers.fdr_manager import FDRManager
from alphadia.workflow.peptidecentric.column_name_handler import ColumnNameHandler

# Candidate selection reports evidence that does not scale with intensity in columns with this prefix.
SELECTION_EVIDENCE_PREFIX = "selection_"


def evidence_weight(
    evidence: np.ndarray,
    is_decoy: np.ndarray,
    is_identified: np.ndarray,
    elution_group_idx: np.ndarray,
) -> np.ndarray:
    """Return for each candidate the weight of its evidence for an identifiable precursor against a decoy, in nats.

    A logistic regression separates the candidates of the identified precursors (`is_identified`) from decoy
    candidates, both classes weighted equally. Its log odds are then the log of how much more typical the evidence of
    a candidate is of an identified precursor than of a decoy: zero where it is as typical of one as of the other. The
    weight says how informative the evidence of this run is: where it separates the two well, the mass of the false
    candidates lies far below zero, and where it does not, all weights stay near zero.
    Each candidate is scored by a regression fitted without its elution group, which holds its decoy or target.
    """
    decoy_rows = np.flatnonzero(is_decoy)
    stride = max(1, -(-len(decoy_rows) // CandidateAdmission.MAX_DECOYS))
    is_reference = is_identified.copy()
    is_reference[decoy_rows[::stride]] = True
    fold = elution_group_idx % CandidateAdmission.FOLDS
    weight = np.empty(len(evidence))
    for held_out in range(CandidateAdmission.FOLDS):
        is_fitted = is_reference & (fold != held_out)
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                class_weight="balanced", max_iter=CandidateAdmission.MAX_ITERATIONS
            ),
        )
        model.fit(evidence[is_fitted], is_identified[is_fitted])
        weight[fold == held_out] = model.decision_function(evidence[fold == held_out])
    return weight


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

    def select_candidates(
        self,
        apply_cutoff: bool = False,
        identified_precursor_idx: np.ndarray | None = None,
    ) -> pd.DataFrame:
        """Select candidates from the DIA data based on the spectral library and apply cutoff if requested.

        Parameters
        ----------
        apply_cutoff : bool
            Whether to apply score cutoff filtering
        identified_precursor_idx : np.ndarray | None
            Precursors identified in the calibration, which the cutoff takes as examples of identifiable candidates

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
            candidates_df = self._apply_score_cutoff(
                candidates_df, identified_precursor_idx
            )

        return candidates_df

    @abstractmethod
    def _select_candidates(self) -> pd.DataFrame:
        """Select candidates from the DIA data based on the spectral library.

        Returns
        -------
        pd.DataFrame
            DataFrame with selected candidates
        """

    def _apply_score_cutoff(
        self, candidates_df: pd.DataFrame, identified_precursor_idx: np.ndarray | None
    ) -> pd.DataFrame:
        """Keep as many candidates as are above the score cutoff, chosen by `evidence_weight`.

        The score cutoff of the optimization context says how many candidates are kept; which ones is decided by
        their evidence weight, not by their selection score. The best candidate by selection score of each precursor
        in `identified_precursor_idx` is an example of an identifiable candidate. Without selection evidence or with
        fewer than `CandidateAdmission.MIN_IDENTIFICATIONS` examples, the candidates above the score cutoff are kept.

        Parameters
        ----------
        candidates_df : pd.DataFrame
            DataFrame containing candidate matches
        identified_precursor_idx : np.ndarray | None
            Precursors identified in the calibration

        Returns
        -------
        pd.DataFrame
            Filtered DataFrame with only the kept candidates
        """
        # This is filter 1
        num_before = len(candidates_df)
        evidence_columns = [
            column
            for column in candidates_df.columns
            if column.startswith(SELECTION_EVIDENCE_PREFIX)
        ]
        score = candidates_df["score"].to_numpy()
        is_identified = np.zeros(num_before, dtype=bool)
        if identified_precursor_idx is not None and len(evidence_columns) > 0:
            best_score = candidates_df.groupby("precursor_idx")["score"].transform(
                "max"
            )
            is_identified = (score == best_score.to_numpy()) & candidates_df[
                "precursor_idx"
            ].isin(identified_precursor_idx).to_numpy()
        if is_identified.sum() < CandidateAdmission.MIN_IDENTIFICATIONS:
            candidates_df = candidates_df[
                score > self._optimization_context.score_cutoff
            ]
            self._reporter.log_string(
                f"Removed {num_before - len(candidates_df)} precursors with score below cutoff "
                f"{self._optimization_context.score_cutoff}",
            )
            return candidates_df

        is_decoy = candidates_df["decoy"].to_numpy() == 1
        weight = evidence_weight(
            candidates_df[["score", *evidence_columns]].to_numpy(dtype=np.float64),
            is_decoy,
            is_identified,
            candidates_df["elution_group_idx"].to_numpy(),
        )
        num_kept = int((score > self._optimization_context.score_cutoff).sum())
        is_kept = np.zeros(num_before, dtype=bool)
        is_kept[np.argsort(weight)[num_before - num_kept :]] = True
        self._reporter.log_string(
            f"Removed {num_before - num_kept} of {num_before} candidates: kept as many as are above the score cutoff "
            f"{self._optimization_context.score_cutoff}, those with the highest evidence weight "
            f"({int(is_identified.sum())} identified precursors as examples; kept {is_kept[is_decoy].mean():.4f} of "
            f"the decoy and {is_kept[is_identified].mean():.4f} of the example candidates)",
        )
        return candidates_df[is_kept]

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
