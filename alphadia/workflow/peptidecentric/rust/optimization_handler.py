"""Optimization handler of the Rust (alphadia-search-rs) backend."""

from dataclasses import replace

import numpy as np
import pandas as pd
from alphadia_search_rs import FeatureSet, RtAdaptation

from alphadia.constants.keys import CalibCols
from alphadia.fdr.utils import is_identification
from alphadia.workflow.managers.calibration_manager import (
    CalibrationEstimators,
    CalibrationGroups,
)
from alphadia.workflow.peptidecentric.optimization_handler import (
    ExtractedBatch,
    LockSearch,
    OptimizationHandler,
)
from alphadia.workflow.peptidecentric.rust.extraction_handler import (
    RustExtractionHandler,
)
from alphadia.workflow.peptidecentric.rust.library import encode_sequences
from alphadia.workflow.peptidecentric.rust.mapper import (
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
        # The calibration rounds use all candidates. Only the main search keeps them down to a q-value.
        candidates = extraction_handler.select_candidates(q_value_selection=None)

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
        # Pruning the lock needs the q-values above the FDR threshold.
        prune_qval = self._optlock.prune_qval
        precursor_df = extraction_handler.perform_fdr(
            self._optlock.features_df,
            self._optlock.fragments_df,
            max_qval=prune_qval,
        )
        if prune_qval is None:
            return precursor_df
        self._optlock.record_prune_candidates(precursor_df)
        return precursor_df[precursor_df["qval"] <= self._config["fdr"]["fdr"]]

    def _adapt_library_rt(
        self, search: LockSearch[RustExtractionHandler]
    ) -> LockSearch[RustExtractionHandler]:
        """Correct the errors of the library RT that depend on the peptide sequence, see `RtAdaptation`.

        The adaptation learns from the identifications of `search`. The RT estimator and the RT prior are then fitted on
        the adapted library RT. In the returned search, each identification has the RT of a fit without its sequence, so
        that the RT tolerance fits peptides that the adaptation has not seen.

        There is no adaptation of an MBR library, whose RTs are measured, nor with a transfer library, whose training RTs
        come from the library RT.
        """
        rt_estimator = self._calibration_manager.get_estimator(
            CalibrationGroups.PRECURSOR, CalibrationEstimators.RT
        )
        is_mbr_library = "pg_qval" in self._spectral_library.columns
        if (
            is_mbr_library
            or self._config["transfer_library"]["enabled"]
            or not rt_estimator.is_fitted
        ):
            return search
        is_identified = is_identification(search.precursor_df).to_numpy()
        identifications = search.precursor_df[is_identified]
        rt = rt_estimator.predict(identifications, inplace=False).astype(np.float32)
        rt_observed = identifications[CalibCols.RT_OBSERVED].to_numpy(dtype=np.float32)
        adaptation = RtAdaptation.fit(
            encode_sequences(identifications["sequence"]), rt, rt_observed
        )
        if adaptation is None:
            self._reporter.log_string("The library RT is not adapted to the run.")
            return search

        self._spectral_library = self._spectral_library.with_adapted_rt(
            rt_estimator, adaptation
        )
        precursor_idx = search.precursor_df["precursor_idx"].to_numpy()
        library_df = self._spectral_library.get_precursor_df(
            precursor_idx, columns=[CalibCols.RT_LIBRARY]
        ).set_index("precursor_idx")
        adapted_rt = library_df[CalibCols.RT_LIBRARY].reindex(precursor_idx).to_numpy()
        out_of_fold_rt = adaptation.out_of_fold_rt()
        precursor_df = search.precursor_df.assign(**{CalibCols.RT_LIBRARY: adapted_rt})
        precursor_df.loc[is_identified, CalibCols.RT_LIBRARY] = out_of_fold_rt
        search = replace(search, precursor_df=precursor_df)
        self._calibration_manager.fit(
            precursor_df[is_identified],
            CalibrationGroups.PRECURSOR,
            figure_path=self._figure_path,
            estimator_names=[CalibrationEstimators.RT],
        )
        self._update_rt_prior(search)
        before, after = (
            np.median(np.abs(rt_observed - values)) for values in (rt, out_of_fold_rt)
        )
        self._reporter.log_string(
            f"Library RT adapted to the run on {len(identifications)} identifications: "
            f"median absolute RT error {before:.2f} -> {after:.2f} s",
            verbosity="progress",
        )
        return search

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
