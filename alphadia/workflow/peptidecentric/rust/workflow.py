"""Peptide-centric workflow on the Rust (alphadia-search-rs) extraction backend."""

import json
import os
import time

import numpy as np
import pandas as pd
from alphabase.spectral_library.flat import SpecLibFlat
from alphadia_search_rs import DIAData as DiaDataRust
from alphadia_search_rs import FeatureSet

from alphadia.exceptions import GenericUserError
from alphadia.raw_data import DiaData
from alphadia.raw_data.bruker import TimsTOFTranspose
from alphadia.workflow.peptidecentric.peptidecentric import PeptideCentricWorkflow
from alphadia.workflow.peptidecentric.rust.extraction_handler import (
    RustExtractionHandler,
)
from alphadia.workflow.peptidecentric.rust.mapper import (
    FINAL_ROUND_EXCLUDED_FEATURES,
    dia_data_to_rust,
    get_feature_names,
    set_thread_count,
)
from alphadia.workflow.peptidecentric.rust.optimization_handler import (
    RustOptimizationHandler,
)
from alphadia.workflow.peptidecentric.utils import (
    add_library_fragment_intensity,
    log_precursor_df,
    use_timing_manager,
)

# Experiment only: writes the final round's candidates, features, fragments and library precursors
# into <quant folder>/final_dump for offline replays of the final FDR round.
FINAL_DUMP_ENV = "ALPHADIA_EXP_FINAL_DUMP"


class RustPeptideCentricWorkflow(PeptideCentricWorkflow):
    """Workflow for `search.extraction_backend: rust`.

    Candidates are scored and FDR-filtered first; only the confident ones are quantified.
    """

    OPTIMIZATION_HANDLER_CLASS = RustOptimizationHandler

    def _classifier_feature_columns(self) -> list[str]:
        return get_feature_names(FeatureSet.Full)

    def _create_extraction_handler(
        self, spectral_library: SpecLibFlat
    ) -> RustExtractionHandler:
        return RustExtractionHandler(
            self.config,
            self.optimization_manager.get_optimization_context(),
            self._fdr_manager,
            self.reporter,
            self._create_column_name_handler(),
            self.dia_data,
            spectral_library,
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

    def _dump_final_round(
        self,
        extraction_handler: RustExtractionHandler,
        candidates_df: pd.DataFrame,
        features_df: pd.DataFrame,
    ) -> None:
        dump_dir = os.path.join(self.path, "final_dump")
        os.makedirs(dump_dir, exist_ok=True)
        features_df.to_parquet(os.path.join(dump_dir, "features.parquet"))
        candidates_df.to_parquet(os.path.join(dump_dir, "candidates.parquet"))
        _, fragments_df = extraction_handler.quantify_candidates(candidates_df, None)
        fragments_df.to_parquet(os.path.join(dump_dir, "fragments.parquet"))
        # only the elution groups with a candidate, target and decoy alike: the whole library is ~0.6 GB per raw
        # file, and a replay needs the target of every decoy
        library = self.spectral_library.precursor_df
        library[
            library["elution_group_idx"].isin(features_df["elution_group_idx"])
        ].to_parquet(os.path.join(dump_dir, "library_precursors.parquet"))
        np.save(os.path.join(dump_dir, "dia_cycle.npy"), self.dia_data.cycle)
        available = sorted(
            set(features_df.columns)
            .intersection(self._classifier_feature_columns())
            .difference(FINAL_ROUND_EXCLUDED_FEATURES)
        )
        with open(os.path.join(dump_dir, "meta.json"), "w") as f:
            json.dump(
                {
                    "available_columns": available,
                    "competitive": self.config["fdr"]["competitive_scoring"],
                    "compete_for_fragments": self.config["search"][
                        "compete_for_fragments"
                    ],
                    "cross_fit_folds": self.config["fdr"]["cross_fit_folds"],
                    "cross_fit_repeats": self.config["fdr"]["cross_fit_repeats"],
                    "fdr": self.config["fdr"]["fdr"],
                },
                f,
            )
        self.reporter.log_string(f"final round dumped to {dump_dir}")

    @use_timing_manager("extraction")
    def extraction(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        extraction_handler = self._create_extraction_handler(self.spectral_library)

        candidates_df = extraction_handler.select_candidates(
            apply_cutoff=True,
            identified_precursor_idx=self.optimization_manager.identified_precursor_idx,
        )

        precursor_w_features_df = extraction_handler.score_candidates(
            candidates_df, FeatureSet.Full
        )

        if os.environ.get(FINAL_DUMP_ENV):
            self._dump_final_round(
                extraction_handler, candidates_df, precursor_w_features_df
            )
            extraction_handler.final_dump_dir = os.path.join(self.path, "final_dump")

        # The calibration rounds train on `FeatureSet.Calibration`, the main search on `FeatureSet.Full` without
        # `FINAL_ROUND_EXCLUDED_FEATURES`. The FDR manager stores classifiers per feature columns, so no calibration
        # classifier fits the main search and its FDR starts from the base classifier.
        candidates_fdr_df, precursor_fdr_df = (
            extraction_handler.perform_fdr_and_filter_candidates(
                precursor_w_features_df,
                candidates_df,
                final_round=True,
                train_on_best_candidate=True,
                remove_riding=self.config["fdr"]["interference_removal"],
            )
        )

        precursor_df, fragments_df = extraction_handler.quantify_candidates(
            candidates_fdr_df, precursor_fdr_df
        )

        fragments_df = add_library_fragment_intensity(
            fragments_df, self.spectral_library
        )

        log_precursor_df(self.reporter, precursor_df)

        return precursor_df, fragments_df
