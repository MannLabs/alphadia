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

from alphadia.calibration.ms1_calibration import (
    MS1_PREPASS_TOLERANCE_PPM,
    Ms1Calibration,
    Ms1PrepassMatches,
    fit_ms1_calibration,
)
from alphadia.constants.keys import CalibCols
from alphadia.raw_data.alpharaw_wrapper import DEFAULT_VALUE_NO_MOBILITY
from alphadia.reporting.reporting import Pipeline
from alphadia.search.python.scoring.scoring import (
    DEFAULT_PRECURSOR_COLUMNS,
    CandidateScoring,
)
from alphadia.workflow.config import Config
from alphadia.workflow.managers.fdr_manager import FDRManager
from alphadia.workflow.peptidecentric.column_name_handler import ColumnNameHandler
from alphadia.workflow.peptidecentric.extraction_handler import ExtractionHandler
from alphadia.workflow.peptidecentric.rust.library import RustSpectralLibrary
from alphadia.workflow.peptidecentric.rust.mapper import (
    FINAL_ROUND_EXCLUDED_FEATURES,
    MS1_ISOTOPE_COLUMNS,
    candidates_of,
    candidates_to_rust,
    parse_quantification,
    to_features_df,
    with_ms1_isotopes,
)

# alphadia-search-rs never calibrates the precursor m/z, so before the MS1 features are scored (search.ms1_features,
# final round only), a pre-pass extracts the MS1 of the best-scoring target candidates at a wide tolerance and fits the
# MS1 mass calibration on them (alphadia/calibration/ms1_calibration.py).
MS1_PREPASS_CANDIDATES = 10_000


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
        *,
        raw_data_has_ms1: bool,
    ):
        """Initialize the handler.

        Parameters
        ----------
        spectral_library : RustSpectralLibrary
            The library with the search values of the current calibration, see `RustSpectralLibrary.calibrated`.
        raw_data_has_ms1 : bool
            Whether the raw file has MS1 scans. `dia_data.has_ms1` cannot tell: alphadia-search-rs always reports False.

        See superclass documentation for the other parameters.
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

        self._raw_data_has_ms1 = raw_data_has_ms1
        # MS1 extraction tolerance (ppm) from the MS1 calibration pre-pass; None until the MS1 isotopes are set
        self._ms1_tolerance_ppm: float | None = None
        # view of the library with the MS1 isotopes at the calibrated MS1 m/z; None until the MS1 isotopes are set
        self._ms1_spectral_library: RustSpectralLibrary | None = None
        # whether the final round can score the MS1 features, see `_can_score_ms1`; None until the final round asks
        self._ms1_scorable: bool | None = None

    def _can_score_ms1(self) -> bool:
        """Check whether the MS1 features can be scored, and log why search.ms1_features is skipped if not.

        Returns
        -------
        bool
            Whether the raw file has MS1 scans and the library the isotope abundances (`MS1_ISOTOPE_COLUMNS`).
        """
        if not self._raw_data_has_ms1:
            reason = "the raw file has no MS1 scans"
        elif MS1_ISOTOPE_COLUMNS[0] not in self._spectral_library.columns:
            reason = (
                f"the library has no isotope abundances ({MS1_ISOTOPE_COLUMNS[0]}..)"
            )
        else:
            return True
        self._reporter.log_string(
            f"search.ms1_features is skipped: {reason}.", verbosity="warning"
        )
        return False

    def select_candidates(self, *, score_cutoff: float | None) -> CandidateCollection:
        """Select the candidates of the library.

        Parameters
        ----------
        score_cutoff : float | None
            If given, only the candidates with a score above it are selected. None selects all candidates.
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
                "score_cutoff": score_cutoff,
            }
        )

        candidates = PeakGroupSelection(selection_params).search(
            self._dia_data, self._spectral_library.speclib
        )
        self._reporter.log_string(
            f"Selected {len(candidates):,} candidates"
            + ("" if score_cutoff is None else f" with a score above {score_cutoff}")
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
            `FeatureSet.Calibration` for the calibration rounds, `FeatureSet.Full` for the final round
        Returns
        -------
        pd.DataFrame
            precursors dataframe with results from scoring (= features)
        """
        # The MS1 and detection features are in the full feature set only, i.e. in the final round: the calibration
        # rounds set the score cutoff from their identifications, and a strong new feature there would lower the
        # cutoff of the final extraction.
        final_round = feature_set == FeatureSet.Full
        score_ms1 = final_round and self._config["search"]["ms1_features"]
        if score_ms1:
            if self._ms1_scorable is None:
                self._ms1_scorable = self._can_score_ms1()
            score_ms1 = self._ms1_scorable
        score_detection = final_round and self._config["search"]["detection_features"]
        if score_ms1 and self._ms1_tolerance_ppm is None:
            self._ms1_tolerance_ppm = self._prepare_ms1(candidates)
        scoring_library = (
            self._ms1_spectral_library if score_ms1 else self._spectral_library
        )

        candidate_features = PeakGroupScoring(
            self._scoring_parameters(
                feature_set,
                ms1_tolerance_ppm=self._ms1_tolerance_ppm if score_ms1 else None,
                detection_features=score_detection,
            )
        ).score(self._dia_data, scoring_library.speclib, candidates)

        scored_groups = {
            "ms1_features": score_ms1,
            "detection_features": score_detection,
        }
        return to_features_df(
            candidate_features,
            self._spectral_library,
            unscored_feature_groups=[
                group for group, scored in scored_groups.items() if not scored
            ],
        )

    def _scoring_parameters(
        self,
        feature_set: FeatureSet,
        *,
        detection_features: bool,
        ms1_tolerance_ppm: float | None = None,
    ) -> ScoringParameters:
        """Get the scoring parameters of alphadia-search-rs.

        Parameters
        ----------
        feature_set : FeatureSet
            Feature set to score.
        detection_features : bool
            Whether to score the detection features. Always passed on, so that the default of the installed
            alphadia-search-rs release does not matter.
        ms1_tolerance_ppm : float | None, default=None
            MS1 extraction tolerance (ppm); the MS1 features are scored only if it is given.

        Returns
        -------
        ScoringParameters
            Parameters for `PeakGroupScoring`.
        """
        params = {
            "top_k_fragments": self._config["search"]["top_k_fragments_scoring"],
            "mass_tolerance": self._optimization_context.ms2_error,
            "feature_set": feature_set,
            "detection_features": detection_features,
        }
        if ms1_tolerance_ppm is not None:
            params["ms1_mass_tolerance"] = ms1_tolerance_ppm
        scoring_params = ScoringParameters()
        scoring_params.update(params)
        return scoring_params

    def _prepare_ms1(self, candidates: CandidateCollection) -> float:
        """Make the view of the library with the MS1 isotopes at the calibrated MS1 m/z and return the MS1 extraction
        tolerance (ppm).

        The pre-pass extracts the MS1 of the `MS1_PREPASS_CANDIDATES` best rank-0 target candidates at
        `MS1_PREPASS_TOLERANCE_PPM` around the uncalibrated m/z, and the calibration is fitted on them. Targets only,
        so the calibration carries no decoy information.
        """
        library = self._spectral_library
        precursor_mz_column = library.precursor_mz_column
        rt_column = library.rt_column

        precursor_idx, rank, score = candidates.to_arrays()[:3]
        candidates_df = pd.DataFrame(
            {"precursor_idx": precursor_idx, "rank": rank, "score": score}
        ).merge(
            library.get_precursor_df(np.unique(precursor_idx), columns=["decoy"]),
            on="precursor_idx",
            how="left",
        )
        best = candidates_df[
            (candidates_df["decoy"] == 0) & (candidates_df["rank"] == 0)
        ].nlargest(MS1_PREPASS_CANDIDATES, "score")
        prepass_params = self._scoring_parameters(
            FeatureSet.Calibration,
            detection_features=False,
            ms1_tolerance_ppm=MS1_PREPASS_TOLERANCE_PPM,
        )
        prepass = PeakGroupScoring(prepass_params).score_ms1_calibration(
            self._dia_data,
            with_ms1_isotopes(library, Ms1Calibration.identity()).speclib,
            candidates_of(candidates, best),
        )
        prepass_library = library.get_precursor_df(
            prepass["precursor_idx"], columns=[precursor_mz_column, rt_column]
        ).set_index("precursor_idx")
        prepass_idx = prepass["precursor_idx"]
        calibration = fit_ms1_calibration(
            Ms1PrepassMatches(
                mz=prepass_library[precursor_mz_column]
                .reindex(prepass_idx)
                .to_numpy(np.float64),
                rt=prepass_library[rt_column].reindex(prepass_idx).to_numpy(np.float64),
                ppm_signed=prepass["ms1_ppm_signed"],
                n_isotopes=prepass["ms1_n_isotopes"],
                log_m0_apex=prepass["ms1_log_m0_apex"],
                iso_cosine=prepass["ms1_iso_cosine"],
            )
        )
        self._reporter.log_string(
            f"MS1 calibration from the pre-pass on the {len(best)} best target candidates "
            f"(precursor m/z column {precursor_mz_column}, RT column {rt_column}): {calibration.describe()}",
            verbosity="info",
        )
        self._ms1_spectral_library = with_ms1_isotopes(library, calibration)
        return calibration.tolerance_ppm

    def quantify_candidates(
        self,
        candidates: CandidateCollection | pd.DataFrame,
        precursor_fdr_df: pd.DataFrame | None,
        top_k_fragments: int | None = None,
        *,
        fragment_isotopes: bool = False,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Quantify candidates using the Rust backend.

        With `fragment_isotopes`, the M+1 isotope peak of each fragment adds to its intensity, except for fragments
        whose M+1 peak can overlap a peak of a different ion.

        Parameters
        ----------
        candidates : CandidateCollection | pd.DataFrame
            The candidates of the search, or a DataFrame of candidates from outside the search. An example is the
            transfer library requantification.
        precursor_fdr_df : pd.DataFrame | None
            Post-FDR precursors. If given, the quantified precursors get their FDR columns.
        top_k_fragments : int, optional
            Number of fragments to quantify per precursor. If None, the quantification uses its default.
        fragment_isotopes : bool, default=False
            Whether to add the M+1 XIC of each isotope-eligible fragment to its intensity.

        Returns
        -------
        tuple[pd.DataFrame, pd.DataFrame]
            The quantified precursors and fragments. Each precursor has the selection score and the peak group of its
            candidate.
        """
        if isinstance(candidates, pd.DataFrame):
            candidates = candidates_to_rust(candidates, self._dia_data)

        quant_params = QuantificationParameters()
        if top_k_fragments is not None:
            quant_params.update({"top_k_fragments": top_k_fragments})
        quant_params.update({"fragment_isotopes": fragment_isotopes})

        quantified_lib = PeakGroupQuantification(quant_params).quantify(
            self._dia_data, self._spectral_library.speclib, candidates
        )
        precursor_df, fragments_df = parse_quantification(
            quantified_lib, self._dia_data
        )

        precursor_df = self.add_columns_from_library(precursor_df)

        if precursor_fdr_df is not None:
            # fwhm_rt is a scoring feature (not produced by quantification), so it is
            # carried over from the post-FDR precursors into the quantified output.
            precursor_df = precursor_df.merge(
                precursor_fdr_df[["precursor_idx", "rank", "qval", "proba", "fwhm_rt"]],
                on=["precursor_idx", "rank"],
                how="left",
            )

        return precursor_df, fragments_df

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
        mobility_column = self._column_name_handler.get_mobility_column()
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
