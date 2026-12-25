"""Optimization handler of the Rust (alphadia-search-rs) backend."""

import pandas as pd
from alphadia_search_rs import FeatureSet

from alphadia.constants.keys import CalibCols, SearchTolerance
from alphadia.workflow.managers.calibration_manager import CalibrationGroups
from alphadia.workflow.peptidecentric.optimization_handler import (
    CalibrationCheckpoint,
    ExtractedBatch,
    LockSearch,
    OptimizationHandler,
)
from alphadia.workflow.peptidecentric.rust.extraction_handler import (
    RustExtractionHandler,
)
from alphadia.workflow.peptidecentric.rust.mapper import (
    candidates_of,
    observed_ms1_mz,
)
from alphadia.workflow.peptidecentric.rust.optimization_lock import (
    RustOptimizationLock,
)


def _extracted_identifications(
    search: LockSearch[RustExtractionHandler], identifications: pd.DataFrame
) -> pd.DataFrame:
    """Return the `precursor_idx` and `rank` of the `identifications` in the last batch, which `search` extracted."""
    keys = ["precursor_idx", "rank"]
    precursor_idx, rank, *_ = search.batch.candidates.to_arrays()
    extracted = pd.DataFrame({"precursor_idx": precursor_idx, "rank": rank})
    return identifications[keys].merge(
        extracted.astype(identifications[keys].dtypes), on=keys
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

    def _residual_interval(
        self,
        name: str,
        precursor_df: pd.DataFrame,
        fragments_df: pd.DataFrame,
        search: LockSearch[RustExtractionHandler],
    ) -> float | None:
        """Return the interval of the residuals, see `OptimizationHandler._residual_interval`.

        The MS2 interval is that of the single fragment peaks, which the search compares with the tolerance. They are
        always extracted within the initial tolerance: within the current one, the interval would shrink every round.
        """
        if name != SearchTolerance.MS2_ERROR:
            return super()._residual_interval(name, precursor_df, fragments_df, search)
        window = self._config["search_initial"]["ms2_tolerance"]
        identifications = _extracted_identifications(search, precursor_df)
        centroids_df = search.extraction_handler.fragment_centroids(
            candidates_of(search.batch.candidates, identifications),
            window,
            self._config["calibration"]["min_correlation"],
        )
        return self._true_match_interval(
            CalibrationGroups.FRAGMENT, centroids_df, window
        )

    def _main_search_tolerances(
        self,
        checkpoint: CalibrationCheckpoint,
        search: LockSearch[RustExtractionHandler],
    ) -> dict[str, float]:
        """Return the tolerances of the main search, see `OptimizationHandler._main_search_tolerances`.

        An automatic MS2 tolerance comes from the last search, as the RT tolerance does, since it does not depend on
        the tolerance of that search.
        """
        tolerances = super()._main_search_tolerances(checkpoint, search)
        name = SearchTolerance.MS2_ERROR
        if self._target_tolerance(name) is None:
            tolerance = self._propose_tolerance(
                name,
                *self._filter_dfs(search.precursor_df, self._optlock.fragments_df),
                search,
            )
            if tolerance is not None:
                tolerances[name] = tolerance
        return tolerances

    def _score_ms1(
        self, search: LockSearch[RustExtractionHandler], identifications: pd.DataFrame
    ) -> pd.DataFrame:
        identifications = _extracted_identifications(search, identifications)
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
