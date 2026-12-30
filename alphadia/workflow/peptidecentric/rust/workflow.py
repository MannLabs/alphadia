"""Peptide-centric workflow on the Rust (alphadia-search-rs) extraction backend."""

import time

import numpy as np
import pandas as pd
from alphabase.spectral_library.flat import SpecLibFlat
from alphadia_search_rs import (
    CandidateCollection,
    FeatureSet,
    QValueSelection,
    TimsDIAData,
)
from alphadia_search_rs import DIAData as DiaDataRust

from alphadia.constants.settings import CandidateSelection
from alphadia.exceptions import GenericUserError
from alphadia.fdr.rust_classifier import RustMLPClassifier
from alphadia.raw_data import DiaData
from alphadia.raw_data.bruker import TimsTOFTranspose
from alphadia.workflow.config import MULTIPLEXING_CHANNELS_DELIM
from alphadia.workflow.peptidecentric.peptidecentric import PeptideCentricWorkflow
from alphadia.workflow.peptidecentric.rust.extraction_handler import (
    RustExtractionHandler,
)
from alphadia.workflow.peptidecentric.rust.library import RustSpectralLibrary
from alphadia.workflow.peptidecentric.rust.mapper import (
    candidates_of,
    dia_data_to_rust,
    get_feature_names,
    set_thread_count,
)
from alphadia.workflow.peptidecentric.rust.optimization_handler import (
    RustOptimizationHandler,
)
from alphadia.workflow.peptidecentric.utils import (
    log_precursor_df,
    use_timing_manager,
)


def main_search_selection(
    high_confidence_precursor_idx: np.ndarray, memory_saving: bool
) -> QValueSelection:
    """Keep the candidates of the main search down to a q-value of the selection score, see `CandidateSelection`.

    `high_confidence_precursor_idx` are the precursors that the calibration identified. `memory_saving` takes the
    stricter q-value and the cap of `search.optimized_peak_group_score`.
    """
    if memory_saving:
        return QValueSelection(
            high_confidence_precursor_idx,
            CandidateSelection.MEMORY_SAVING_MAX_Q_VALUE,
            CandidateSelection.MEMORY_SAVING_MAX_SHARE_OF_CANDIDATES,
        )
    return QValueSelection(
        high_confidence_precursor_idx, CandidateSelection.MAX_Q_VALUE
    )


class RustPeptideCentricWorkflow(PeptideCentricWorkflow):
    """Workflow for `search.extraction_backend: rust`.

    Candidates are scored and FDR-filtered first; only the confident ones are quantified.

    The spectral library is a `RustSpectralLibrary`. `load` makes the view of the library for this raw file. The
    optimization batches and the extraction use views of this view.
    """

    OPTIMIZATION_HANDLER_CLASS = RustOptimizationHandler

    # The candidates of the precursors that `extraction` returns. The transfer library requantification uses them.
    _identified_candidates: CandidateCollection | None = None

    @property
    def spectral_library(self) -> RustSpectralLibrary | None:
        """The view of the spectral library for this raw file."""
        return self._spectral_library

    def _set_spectral_library(self, spectral_library: RustSpectralLibrary) -> None:
        """Store the spectral library of the search step. The workflow only makes new views of it."""
        self._spectral_library = spectral_library

    def _corrects_rt_sequences(self) -> bool:
        """Correct a predicted library RT for the sequence, but not in two cases.

        The RTs of an MBR library are measured. A transfer library learns the RT of a sequence from its deviation from
        the calibrated RT, so the calibration must leave that deviation.
        """
        is_mbr_library = "pg_qval" in self._spectral_library.columns
        return not (is_mbr_library or self.config["transfer_library"]["enabled"])

    def _init_spectral_library(self) -> None:
        """Make the view of the library for this raw file, see `RustSpectralLibrary.for_run`."""
        time_start = time.time()
        channel_filter = self.config["search"]["channel_filter"]
        channels = (
            [int(c) for c in channel_filter.split(MULTIPLEXING_CHANNELS_DELIM)]
            if channel_filter
            else None
        )

        n_targets_before = self._spectral_library.num_targets
        self._spectral_library = self._spectral_library.for_run(self.dia_data, channels)
        n_targets_after = self._spectral_library.num_targets
        self.reporter.log_string(
            f"Initializing spectral library: {n_targets_after:,} target precursors potentially observable "
            f"({n_targets_before - n_targets_after:,} removed)",
            verbosity="progress",
        )
        if channels is not None:
            self.reporter.log_string(
                f"Initializing spectral library: applied channel filter using only {channels}, "
                f"{self._spectral_library.num_precursors:,} precursors left",
            )
        self.reporter.log_string(
            f"Preparing the spectral library for alphadia-search-rs took: {time.time() - time_start}"
        )

    def _calibrate_spectral_library(self) -> None:
        """Keep the library values in the spectral library. Each extraction handler applies the current calibration to its library."""

    def _classifier_feature_columns(self) -> list[str]:
        return get_feature_names(FeatureSet.Full)

    def _requantification_candidates(self) -> CandidateCollection | None:
        """The candidates of the PSMs of `extraction`. The transfer library requantification gets exactly these PSMs."""
        return self._identified_candidates

    def _fragment_competition_dia_data(self) -> DiaDataRust | None:
        """The DIA data for fragment competition, None for timsTOF data, which has none, as in the Python backend."""
        if isinstance(self.dia_data, TimsDIAData):
            return None
        return self.dia_data

    def _create_classifier_base(self) -> RustMLPClassifier:
        return RustMLPClassifier(
            hyperparameter_tuning=self.config["fdr"]["enable_nn_hyperparameter_tuning"],
            random_state=self._random_state_fdr_classifier,
        )

    def _create_extraction_handler(
        self, spectral_library: RustSpectralLibrary
    ) -> RustExtractionHandler:
        """Create an extraction handler for `spectral_library`, a view of the library of this raw file.

        The handler searches the view with the search values of the current calibration.
        """
        column_name_handler = self._create_column_name_handler()
        return RustExtractionHandler(
            self.config,
            self.optimization_manager.get_optimization_context(),
            self._fdr_manager,
            self.reporter,
            column_name_handler,
            self.dia_data,
            spectral_library.calibrated(self.calibration_manager, column_name_handler),
        )

    def _create_requantification_extraction_handler(
        self, spectral_library: SpecLibFlat
    ) -> RustExtractionHandler:
        """Create an extraction handler for `spectral_library`, which is not a part of the searched library.

        The library RT of `spectral_library` must be scaled to this raw file, as the library RT of the searched
        precursors is.
        """
        column_name_handler = self._create_column_name_handler()
        return RustExtractionHandler(
            self.config,
            self.optimization_manager.get_optimization_context(),
            self._fdr_manager,
            self.reporter,
            column_name_handler,
            self.dia_data,
            RustSpectralLibrary.from_speclib(spectral_library).calibrated(
                self.calibration_manager, column_name_handler
            ),
        )

    def _convert_dia_data(
        self, dia_data: DiaData | TimsDIAData
    ) -> DiaDataRust | TimsDIAData:
        if isinstance(dia_data, TimsDIAData):
            return dia_data

        if isinstance(dia_data, TimsTOFTranspose):
            raise GenericUserError(
                "NOT_SUPPORTED_BY_RUST",
                "Rust backend does not support TimsTOF data yet. Please use extraction_backend='python'.",
            )

        time_start = time.time()

        # needs to be the first call to alphadia-search-rs
        set_thread_count(self.config["general"]["thread_count"])

        dia_data_rust = dia_data_to_rust(dia_data)

        self.reporter.log_string(
            f"Converting DIA data for alphadia-search-rs took: {time.time() - time_start}"
        )
        rt_min, rt_max = dia_data_rust.rt_range
        mz_min, mz_max = dia_data_rust.mz_range
        self.reporter.log_string(
            f"DIA cycle: RT {rt_min / 60:.2f} - {rt_max / 60:.2f} min, m/z {mz_min:.1f} - {mz_max:.1f}, "
            f"{dia_data_rust.num_cycles} cycles of {dia_data_rust.cycle_duration:.3f} s, pattern of "
            f"{dia_data_rust.pattern_len} MS2 spectra in {dia_data_rust.cycles_per_pattern} cycle(s)"
        )

        return dia_data_rust

    @use_timing_manager("extraction")
    def extraction(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        extraction_handler = self._create_extraction_handler(self.spectral_library)

        candidates = extraction_handler.select_candidates(
            q_value_selection=main_search_selection(
                self.optimization_manager.high_confidence_precursor_idx,
                self.config["search"]["optimized_peak_group_score"],
            )
        )

        precursor_w_features_df = extraction_handler.score_candidates(
            candidates, FeatureSet.Full
        )

        # The calibration rounds train on `FeatureSet.Calibration`, the main search on `FeatureSet.Full` without
        # `FINAL_ROUND_EXCLUDED_FEATURES`. The FDR manager stores classifiers per feature columns, so no calibration
        # classifier fits the main search and its FDR starts from the base classifier.
        precursor_fdr_df = extraction_handler.perform_fdr(
            precursor_w_features_df,
            candidates,
            final_round=True,
        )

        self._identified_candidates = candidates_of(candidates, precursor_fdr_df)
        precursor_df, fragments_df = extraction_handler.quantify_candidates(
            self._identified_candidates,
            precursor_fdr_df,
            fragment_isotopes=self.config["search"]["quant_fragment_isotopes"],
        )

        log_precursor_df(self.reporter, precursor_df)

        return precursor_df, fragments_df
