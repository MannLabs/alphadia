"""Peptide-centric workflow on the Rust (alphadia-search-rs) extraction backend."""

import os
import time

import pandas as pd
from alphabase.spectral_library.flat import SpecLibFlat
from alphadia_search_rs import CandidateCollection, FeatureSet
from alphadia_search_rs import DIAData as DiaDataRust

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
from alphadia.workflow.peptidecentric.rust.trace_dump import dump_folder, dump_traces
from alphadia.workflow.peptidecentric.utils import (
    log_precursor_df,
    use_timing_manager,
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

    def _fragment_competition_dia_data(self) -> DiaDataRust:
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

    def _convert_dia_data(self, dia_data: DiaData) -> DiaDataRust:
        if isinstance(dia_data, TimsTOFTranspose):
            raise GenericUserError(
                "NOT_SUPPORTED_BY_RUST",
                "Rust backend does not support TimsTOF data yet. Please use extraction_backend='python'.",
            )

        time_start = time.time()

        # needs to be the first call to alphadia-search-rs
        set_thread_count(self.config["general"]["thread_count"])

        dia_data_rust = dia_data_to_rust(dia_data)

        # TODO: remove these asserts
        assert dia_data.cycle.shape[1] == dia_data_rust.cycle.shape[1]
        assert all(dia_data.rt_values == dia_data_rust.rt_values)

        self.reporter.log_string(
            f"Converting DIA data for alphadia-search-rs took: {time.time() - time_start}"
        )

        return dia_data_rust

    @use_timing_manager("extraction")
    def extraction(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        extraction_handler = self._create_extraction_handler(self.spectral_library)

        candidates = extraction_handler.select_candidates(
            score_cutoff=self.optimization_manager.score_cutoff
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
            train_on_best_candidate=True,
        )

        trace_dump_folder = dump_folder(self.path)
        if trace_dump_folder is not None:
            context = self.optimization_manager.get_optimization_context()
            dump_traces(
                trace_dump_folder,
                precursor_w_features_df,
                candidates,
                self.dia_data,
                extraction_handler._spectral_library.speclib,
                {
                    "top_k_fragments": self.config["search"]["top_k_fragments_scoring"],
                    "mass_tolerance": context.ms2_error,
                },
                {
                    "ms2_error": context.ms2_error,
                    "ms1_error": context.ms1_error,
                    "rt_error": context.rt_error,
                    "fwhm_rt": context.fwhm_rt,
                    "score_cutoff": self.optimization_manager.score_cutoff,
                },
            )
            precursor_fdr_df.to_parquet(
                os.path.join(trace_dump_folder, "precursor_fdr.parquet")
            )

        self._identified_candidates = candidates_of(candidates, precursor_fdr_df)
        precursor_df, fragments_df = extraction_handler.quantify_candidates(
            self._identified_candidates,
            precursor_fdr_df,
            fragment_isotopes=self.config["search"]["quant_fragment_isotopes"],
        )

        log_precursor_df(self.reporter, precursor_df)

        return precursor_df, fragments_df
