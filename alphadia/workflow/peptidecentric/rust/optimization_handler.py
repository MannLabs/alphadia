"""Optimization handler of the Rust (alphadia-search-rs) backend."""

import pandas as pd
from alphadia_search_rs import FeatureSet

from alphadia.constants.keys import CalibCols
from alphadia.workflow.peptidecentric.optimization_handler import (
    ExtractedBatch,
    LockSearch,
    OptimizationHandler,
)
from alphadia.workflow.peptidecentric.rust.extraction_handler import (
    RustExtractionHandler,
)
from alphadia.workflow.peptidecentric.rust.mapper import (
    candidates_from_quantification,
    candidates_of,
    observed_ms1_mz,
)
from alphadia.workflow.peptidecentric.rust.optimization_lock import (
    RustOptimizationLock,
)


class RustOptimizationHandler(OptimizationHandler[RustExtractionHandler]):
    """Optimization on the Rust backend: each batch is scored and quantified separately, then FDR-filtered.

    The calibration rounds score `FeatureSet.Calibration`, which has no MS1 features. The precursor m/z and the MS1
    tolerance are calibrated after the rounds, on the MS1 apex statistics of `FeatureSet.Ms1Calibration`.
    """

    CALIBRATES_MS1_AFTER_LOOP = True

    def _create_optimization_lock(self) -> RustOptimizationLock:
        return RustOptimizationLock(self._spectral_library, self._config)

    def _extract_batch(
        self, extraction_handler: RustExtractionHandler
    ) -> ExtractedBatch:
        # The calibration rounds use all candidates. Only the main search applies the score cutoff.
        candidates = extraction_handler.select_candidates(score_cutoff=None)

        precursor_w_features_df = extraction_handler.score_candidates(
            candidates, FeatureSet.Calibration
        )

        precursor_quantified_df, fragments_df = extraction_handler.quantify_candidates(
            candidates, None
        )

        # in order to keep the relation between precursor_quantified_df and fragments_df, we keep the former, but merge the features from scoring
        precursor_quantified_w_features_df = precursor_quantified_df.merge(
            precursor_w_features_df,
            how="left",
            on=["precursor_idx", "rank"],
            suffixes=("", "__y"),
            validate="one_to_one",
        )
        precursor_quantified_w_features_df.drop(
            columns=[
                col
                for col in precursor_quantified_w_features_df.columns
                if col.endswith("__y")
            ],
            inplace=True,
        )

        return ExtractedBatch(
            candidates, precursor_quantified_w_features_df, fragments_df
        )

    def _perform_fdr(
        self, extraction_handler: RustExtractionHandler, batch: ExtractedBatch
    ) -> pd.DataFrame:
        features_df = self._optlock.features_df
        # The lock can hold several batches, while the library of `extraction_handler` has only the last one.
        lock_library = self._spectral_library.subset(
            features_df["precursor_idx"].unique()
        )
        # Pruning the lock needs the q-values above the FDR threshold.
        prune_qval = self._optlock.prune_qval
        precursor_df = self._create_extraction_handler(lock_library).perform_fdr(
            features_df,
            candidates_from_quantification(features_df, self._dia_data.cycle_len),
            max_qval=prune_qval,
        )
        if prune_qval is None:
            return precursor_df
        self._optlock.record_prune_candidates(precursor_df)
        return precursor_df[precursor_df["qval"] <= self._config["fdr"]["fdr"]]

    def _score_ms1(
        self, search: LockSearch[RustExtractionHandler], identifications: pd.DataFrame
    ) -> pd.DataFrame:
        keys = ["precursor_idx", "rank"]
        precursor_idx, rank, *_ = search.batch.candidates.to_arrays()
        extracted = pd.DataFrame({"precursor_idx": precursor_idx, "rank": rank})
        identifications = identifications[keys].merge(
            extracted.astype(identifications[keys].dtypes), on=keys
        )
        spectral_library = self._spectral_library.subset(
            identifications["precursor_idx"].to_numpy()
        )
        extraction_handler = self._create_extraction_handler(spectral_library)
        features_df = extraction_handler.score_candidates(
            candidates_of(search.batch.candidates, identifications),
            FeatureSet.Ms1Calibration,
        )
        # `ms1_ppm_signed` is relative to the m/z that was searched, which is calibrated from the second round on.
        # Shifting the uncalibrated library m/z by it would leave only the residual error for the next fit.
        features_df[CalibCols.MZ_OBSERVED] = observed_ms1_mz(
            features_df, extraction_handler.spectral_library
        )
        return features_df
