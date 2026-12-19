from abc import ABC, abstractmethod

import pandas as pd
from alphabase.spectral_library.flat import SpecLibFlat
from alphadia_search_rs import CandidateCollection, OptimizationContext

from alphadia.raw_data import DiaData
from alphadia.reporting.reporting import Pipeline
from alphadia.workflow.config import Config
from alphadia.workflow.managers.fdr_manager import FDRManager
from alphadia.workflow.peptidecentric.column_name_handler import ColumnNameHandler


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
        candidates_filtered: pd.DataFrame | CandidateCollection,
        precursor_fdr_df: pd.DataFrame | None,
        top_k_fragments: int | None = None,
    ) -> tuple[pd.DataFrame | None, pd.DataFrame]:
        """Quantify candidates.

        Parameters
        ----------
        candidates_filtered : pd.DataFrame | CandidateCollection
            The filtered candidates: a DataFrame for the Python backend, a CandidateCollection for the Rust backend
        precursor_fdr_df : pd.DataFrame | None
            DataFrame with post-FDR precursor results. If given, FDR-related columns will be merged into the precursor results.
        top_k_fragments : int, optional
            top k fragments to use for quantification (only for the Python backend, None means default from config)
        Returns
        -------
        tuple[pd.DataFrame | None, pd.DataFrame]
            precursor dataframe incl. quantification (only Rust backend, None otherwise) and fragments dataframe

        """
