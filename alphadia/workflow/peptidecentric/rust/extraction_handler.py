"""Extraction handler of the Rust (alphadia-search-rs) backend."""

import numpy as np
import pandas as pd
from alphadia_search_rs import (
    CandidateCollection,
    FeatureSet,
    OptimizationContext,
    PeakGroupQuantification,
    PeakGroupScoring,
    PeakGroupSelection,
    QuantificationParameters,
    ScoringParameters,
    SelectionParameters,
)
from alphadia_search_rs import DIAData as DiaDataRust

from alphadia.constants.keys import CalibCols
from alphadia.raw_data.alpharaw_wrapper import DEFAULT_VALUE_NO_MOBILITY
from alphadia.reporting.reporting import Pipeline
from alphadia.search.python.scoring.scoring import (
    DEFAULT_PRECURSOR_COLUMNS,
    CandidateScoring,
)
from alphadia.utils import release_memory, trim_heap
from alphadia.workflow.config import Config
from alphadia.workflow.managers.fdr_manager import FDRManager
from alphadia.workflow.peptidecentric.column_name_handler import ColumnNameHandler
from alphadia.workflow.peptidecentric.extraction_handler import ExtractionHandler
from alphadia.workflow.peptidecentric.rust.library import RustSpectralLibrary
from alphadia.workflow.peptidecentric.rust.mapper import (
    FINAL_ROUND_EXCLUDED_FEATURES,
    candidates_of,
    parse_quantification,
    to_features_df,
)

# Column of the scored candidates with the observed mobility peak width, see `fwhm_mobility`.
MOBILITY_FWHM_OBSERVED = "mobility_fwhm_observed"
# The mobility window of selection in units of the mobility peak width. On ProteoBench diaPASEF, windows narrower
# than the peak width gave more identifications.
MOBILITY_PEAK_TOLERANCE_PER_FWHM = 0.5


class RustExtractionHandler(ExtractionHandler):
    """Extraction handler using the Rust (alphadia-search-rs) backend.

    The candidates are a `CandidateCollection` from the selection to the quantification. Only the scored features for
    the FDR and the quantified precursors and fragments are DataFrames.
    """

    def __init__(
        self,
        config: Config,
        optimization_context: OptimizationContext,
        fdr_manager: FDRManager,
        reporter: Pipeline,
        column_name_handler: ColumnNameHandler,
        dia_data: DiaDataRust,
        spectral_library: RustSpectralLibrary,
    ):
        """Initialize the handler.

        `spectral_library` holds the search values of the current calibration, see `RustSpectralLibrary.calibrated`.
        """
        super().__init__(
            config,
            optimization_context,
            fdr_manager,
            reporter,
            column_name_handler,
            dia_data,
            spectral_library,
        )
        self._spectral_library: RustSpectralLibrary = spectral_library

    def select_candidates(
        self,
        *,
        score_cutoff: float | None,
        identified_precursor_idx: np.ndarray | None = None,
    ) -> CandidateCollection:
        """Select the candidates of the library.

        Parameters
        ----------
        score_cutoff : float | None
            If given, only the candidates with a score above it are selected. None selects all candidates.
        identified_precursor_idx : np.ndarray | None
            Precursors that the calibration identified. If given with `score_cutoff`, about as many candidates are
            selected as have a score above the cutoff, chosen by their selection score and selection evidence together:
            those that are most typical of the best candidates of the identified precursors and least typical of decoy
            candidates. With too few identified precursors, the candidates above the cutoff are selected.
        """
        self._reporter.log_string(
            f"Extracting batch of {self._spectral_library.num_precursors} precursors",
            verbosity="progress",
        )
        self._log_parameters()

        selection_params = SelectionParameters()
        selection_params.update(
            {
                "fwhm_rt": self._optimization_context.fwhm_rt,
                "top_k_fragments": self._config["search"]["top_k_fragments_selection"],
                "peak_length": self._config["search"]["quant_window"],
                "mass_tolerance": self._optimization_context.ms2_error,
                "rt_tolerance": self._optimization_context.rt_error,
                "candidate_count": self._optimization_context.num_candidates,
                "rt_prior": self._optimization_context.rt_prior,
                "mobility_prior": self._optimization_context.mobility_prior,
                "score_cutoff": score_cutoff,
                "mobility_tolerance": self._mobility_tolerance(),
                "mobility_peak_tolerance": self._mobility_peak_tolerance(),
                "mobility_matched_filter": self._config["search"][
                    "selection_mobility_matched_filter"
                ],
            }
        )

        candidates = PeakGroupSelection(selection_params).search(
            self._dia_data, self._spectral_library.speclib, identified_precursor_idx
        )
        if score_cutoff is None:
            selected_by = ""
        elif identified_precursor_idx is None:
            selected_by = f" with a score above {score_cutoff}"
        else:
            selected_by = (
                f" for the score cutoff {score_cutoff} and {len(identified_precursor_idx):,} "
                f"identified precursors"
            )
        self._reporter.log_string(
            f"Selected {len(candidates):,} candidates{selected_by}"
        )
        return candidates

    def score_candidates(
        self,
        candidates: CandidateCollection,
        feature_set: FeatureSet,
    ) -> pd.DataFrame:
        """Score candidates.

        Parameters
        ----------
        candidates : CandidateCollection
            Selected candidates
        feature_set : FeatureSet
            `FeatureSet.Calibration` for the calibration rounds, `FeatureSet.Ms1Calibration` for the MS1 calibration
            after them, `FeatureSet.Full` for the final round

        Returns
        -------
        pd.DataFrame
            precursors dataframe with results from scoring (= features)
        """
        if feature_set == FeatureSet.Full:
            self._log_missing_ms1()

        scoring_params = ScoringParameters()
        scoring_params.update(
            {
                "top_k_fragments": self._config["search"]["top_k_fragments_scoring"],
                "mass_tolerance": self._optimization_context.ms2_error,
                "ms1_mass_tolerance": self._optimization_context.ms1_error,
                "feature_set": feature_set,
                "mobility_tolerance": self._mobility_tolerance(),
                "mobility_refine_tolerance": self._mobility_peak_tolerance(),
            }
        )
        candidate_features = PeakGroupScoring(scoring_params).score(
            self._dia_data, self._spectral_library.speclib, candidates
        )
        if feature_set == FeatureSet.Full:
            # the scoring threads leave free memory in the heap, which the next steps would otherwise add to
            trim_heap()
        features_df = to_features_df(candidate_features, self._spectral_library)
        del candidate_features
        if feature_set == FeatureSet.Full:
            release_memory()
        return features_df

    def _mobility_tolerance(self) -> float:
        """The ion mobility tolerance of the search in 1/K0, infinite for data without ion mobility."""
        if not self._dia_data.has_mobility:
            return float("inf")
        return self._optimization_context.mobility_error

    def _mobility_peak_tolerance(self) -> float:
        """The half width in 1/K0 of the mobility windows of selection, scoring and quantification, infinite for one window.

        A configured value of 0 or less is a factor times the mobility peak width of the last calibration, see
        `MOBILITY_PEAK_TOLERANCE_PER_FWHM`.
        """
        if not self._dia_data.has_mobility:
            return float("inf")
        peak_tolerance = self._config["search"]["target_mobility_peak_tolerance"]
        if peak_tolerance > 0:
            return peak_tolerance
        fwhm_mobility = self._optimization_context.fwhm_mobility
        if not fwhm_mobility > 0:
            return float("inf")
        return MOBILITY_PEAK_TOLERANCE_PER_FWHM * fwhm_mobility

    def _log_missing_ms1(self) -> None:
        """Log why the MS1 features are 0, if the raw file has no MS1 scans or the library no isotope abundances."""
        if not self._dia_data.has_ms1:
            reason = "the raw file has no MS1 scans"
        elif not self._spectral_library.has_isotopes:
            reason = "the library has no isotope abundances (i_0, i_1, ...)"
        else:
            return
        self._reporter.log_string(
            f"The MS1 features are 0 for this raw file: {reason}.", verbosity="warning"
        )

    def quantify_candidates(
        self,
        candidates: CandidateCollection,
        precursor_fdr_df: pd.DataFrame | None,
        top_k_fragments: int | None = None,
        *,
        fragment_isotopes: bool = False,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Quantify candidates using the Rust backend.

        Parameters
        ----------
        candidates : CandidateCollection
            The candidates to quantify. Their precursors must be in the spectral library of this handler.
        precursor_fdr_df : pd.DataFrame | None
            Post-FDR precursors. If given, the quantified precursors get their FDR columns.
        top_k_fragments : int, optional
            Number of fragments to quantify per precursor. If None, the quantification uses its default.
        fragment_isotopes : bool
            If True, each fragment whose M+1 peak cannot overlap a peak of a different ion gets one more fragment row
            for its M+1 peak. The `isotope` column tells the rows apart.

        Returns
        -------
        tuple[pd.DataFrame, pd.DataFrame]
            The quantified precursors and fragments. Each precursor has the selection score and the peak group of its
            candidate.
        """
        quant_params = QuantificationParameters()
        if top_k_fragments is not None:
            quant_params.update({"top_k_fragments": top_k_fragments})
        quant_params.update({"fragment_isotopes": fragment_isotopes})
        quant_params.update(
            {
                "mobility_tolerance": self._mobility_tolerance(),
                "mobility_refine_tolerance": self._mobility_peak_tolerance(),
                "tolerance_ppm": self._config.get("search", {}).get(
                    "quant_tolerance_ppm", 0
                )
                or self._optimization_context.ms2_error,
                "background": self._config.get("search", {}).get("quant_background", 0),
                "background_share": self._config.get("search", {}).get(
                    "quant_background_share", 1.0
                ),
            }
        )

        quantified_lib = PeakGroupQuantification(quant_params).quantify(
            self._dia_data, self._spectral_library.speclib, candidates
        )
        precursor_df, fragments_df = parse_quantification(
            quantified_lib, self._dia_data
        )

        precursor_df = self.add_columns_from_library(precursor_df)

        if precursor_fdr_df is not None:
            # fwhm_rt and the observed mobility come from scoring (not from quantification), so they are
            # carried over from the post-FDR precursors into the quantified output.
            precursor_df = precursor_df.merge(
                precursor_fdr_df[
                    ["precursor_idx", "rank", "qval", "proba", "fwhm_rt"]
                    + (
                        [CalibCols.MOBILITY_OBSERVED, MOBILITY_FWHM_OBSERVED]
                        if self._dia_data.has_mobility
                        else []
                    )
                ],
                on=["precursor_idx", "rank"],
                how="left",
            )
            precursor_df = self.with_observed_mobility_peak_width(precursor_df)

        return precursor_df, fragments_df

    def with_observed_mobility_peak_width(
        self, precursor_df: pd.DataFrame
    ) -> pd.DataFrame:
        """Take the observed mobility peak width of scoring as `fwhm_mobility`, for data with ion mobility."""
        if self._dia_data.has_mobility and MOBILITY_FWHM_OBSERVED in precursor_df:
            precursor_df["fwhm_mobility"] = precursor_df.pop(MOBILITY_FWHM_OBSERVED)
        return precursor_df

    def add_columns_from_library(
        self, features_or_precursor_df: pd.DataFrame
    ) -> pd.DataFrame:
        """Add relevant columns from spectral library to features or precursor dataframe.

        Parameters
        ----------
        features_or_precursor_df : pd.DataFrame
            DataFrame with features or precursors to add columns to

        Returns
        -------
        pd.DataFrame
            DataFrame with added columns
        """
        library = self._spectral_library
        rt_column = library.rt_column
        mobility_column = library.mobility_column
        precursor_mz_column = library.precursor_mz_column
        precursor_df_columns = DEFAULT_PRECURSOR_COLUMNS + ["elution_group_idx"]
        isotope_columns = [c for c in library.columns if c.startswith("i_")]
        library_columns = list(
            dict.fromkeys(
                precursor_df_columns
                + isotope_columns
                + [rt_column, mobility_column, precursor_mz_column]
            )
        )
        features_or_precursor_df = CandidateScoring.merge_precursor_data(
            features_or_precursor_df,
            library.get_precursor_df(
                features_or_precursor_df["precursor_idx"].to_numpy(),
                columns=library_columns,
            ),
            rt_column=rt_column,
            mobility_column=mobility_column,
            precursor_mz_column=precursor_mz_column,
            precursor_df_columns=precursor_df_columns,
        )

        features_or_precursor_df[CalibCols.MZ_OBSERVED] = features_or_precursor_df[
            CalibCols.MZ_LIBRARY
        ]  # required for transfer library building

        # dummy values required to satisfy some downstream calculations
        features_or_precursor_df["fwhm_mobility"] = -1
        if not self._dia_data.has_mobility:
            features_or_precursor_df[CalibCols.MOBILITY_OBSERVED] = (
                DEFAULT_VALUE_NO_MOBILITY
            )

        return features_or_precursor_df

    def perform_fdr(
        self,
        features_df: pd.DataFrame,
        fragments: pd.DataFrame | CandidateCollection,
        *,
        final_round: bool = False,
        train_on_best_candidate: bool = False,
        max_qval: float | None = None,
    ) -> pd.DataFrame:
        """Perform FDR on the scored candidates.

        Parameters
        ----------
        features_df : pd.DataFrame
            DataFrame with features (scored candidates)
        fragments : pd.DataFrame | CandidateCollection
            The quantified fragments of all candidates of `features_df`, or these candidates. For candidates, only
            the candidates that enter fragment competition are quantified.
        final_round : bool, default=False
            Whether this is the FDR of the final search, which leaves `FINAL_ROUND_EXCLUDED_FEATURES` out.
        train_on_best_candidate : bool, optional
            Train the classifier only on the most target-like candidate of each precursor.
        max_qval : float, optional
            Keep the precursors up to this q-value instead of `fdr.fdr`.

        Returns
        -------
        pd.DataFrame
            Post-FDR precursors up to the q-value threshold. Use `candidates_of` to select their candidates.
        """

        def quantified_fragments(psm_df: pd.DataFrame) -> pd.DataFrame:
            # Fragment competition needs observed fragments, which scoring does not return.
            # Quantifying only the PSMs that enter competition avoids quantifying every candidate.
            _, fragments_df = self.quantify_candidates(
                candidates_of(fragments, psm_df), None
            )
            return fragments_df

        fragments_given = isinstance(fragments, pd.DataFrame)
        precursor_fdr_df = self._fdr_manager.fit_predict(
            features_df,
            decoy_strategy="precursor",  # TODO support channel_wise, raise error for now
            competitive=self._config["fdr"]["competitive_scoring"],
            df_fragments=fragments if fragments_given else None,
            fragment_provider=None if fragments_given else quantified_fragments,
            excluded_columns=FINAL_ROUND_EXCLUDED_FEATURES if final_round else (),
            train_on_best_candidate=train_on_best_candidate,
        )
        return precursor_fdr_df[
            precursor_fdr_df["qval"]
            <= (self._config["fdr"]["fdr"] if max_qval is None else max_qval)
        ]
