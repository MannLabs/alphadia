"""Peptide-centric workflow on the Rust (alphadia-search-rs) extraction backend."""

import time

import pandas as pd
from alphabase.spectral_library.flat import SpecLibFlat
from alphadia_search_rs import DIAData as DiaDataRust
from alphadia_search_rs import FeatureSet

from alphadia.exceptions import GenericUserError
from alphadia.fdr.rust_classifier import RustMLPClassifier
from alphadia.raw_data import DiaData
from alphadia.raw_data.bruker import TimsTOFTranspose
from alphadia.workflow.config import MULTIPLEXING_CHANNELS_DELIM, Config
from alphadia.workflow.peptidecentric.peptidecentric import PeptideCentricWorkflow
from alphadia.workflow.peptidecentric.rust.extraction_handler import (
    RustExtractionHandler,
)
from alphadia.workflow.peptidecentric.rust.library import RustSpectralLibrary
from alphadia.workflow.peptidecentric.rust.mapper import (
    candidates_of,
    dia_data_to_rust,
    get_classifier_feature_columns,
    get_enabled_feature_groups,
    set_thread_count,
)
from alphadia.workflow.peptidecentric.rust.optimization_handler import (
    RustOptimizationHandler,
)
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

    def __init__(
        self,
        instance_name: str,
        config: Config,
        quant_path: str | None = None,
        random_state: int | None = None,
    ) -> None:
        super().__init__(instance_name, config, quant_path, random_state)
        # Whether the raw file has MS1 scans, set by `_convert_dia_data`: the converted alphadia-search-rs DIA data
        # always reports has_ms1 False.
        self._raw_data_has_ms1: bool = False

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
        return get_classifier_feature_columns(
            get_enabled_feature_groups(self.config["search"])
        )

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
            raw_data_has_ms1=self._raw_data_has_ms1,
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
            raw_data_has_ms1=self._raw_data_has_ms1,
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
        self._raw_data_has_ms1 = dia_data.has_ms1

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

        precursor_df, fragments_df = extraction_handler.quantify_candidates(
            candidates_of(candidates, precursor_fdr_df),
            precursor_fdr_df,
            fragment_isotopes=self.config["search"]["quant_fragment_isotopes"],
        )

        log_precursor_df(self.reporter, precursor_df)

        return precursor_df, fragments_df
