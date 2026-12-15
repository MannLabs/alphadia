"""Extraction handler of the Rust (alphadia-search-rs) backend."""

import numpy as np
import pandas as pd
from alphabase.spectral_library.flat import SpecLibFlat
from alphadia_search_rs import DIAData as DiaDataRust
from alphadia_search_rs import (
    FeatureSet,
    OptimizationContext,
    PeakGroupQuantification,
    PeakGroupScoring,
    PeakGroupSelection,
    QuantificationParameters,
    ScoringParameters,
    SelectionParameters,
)
from alphadia_search_rs import SpecLibFlat as SpecLibFlatRust

from alphadia.constants.keys import CalibCols
from alphadia.fragcomp.utils import candidate_hash
from alphadia.raw_data.alpharaw_wrapper import DEFAULT_VALUE_NO_MOBILITY
from alphadia.raw_data.ztscan_ms1 import Ms1Survey
from alphadia.reporting.reporting import Pipeline
from alphadia.search.python.scoring.scoring import CandidateScoring
from alphadia.workflow.config import Config
from alphadia.workflow.managers.fdr_manager import FDRManager
from alphadia.workflow.peptidecentric.column_name_handler import ColumnNameHandler
from alphadia.workflow.peptidecentric.extraction_handler import ExtractionHandler
from alphadia.workflow.peptidecentric.rust.mapper import (
    FINAL_ROUND_EXCLUDED_FEATURES,
    candidates_to_rust,
    parse_candidates,
    parse_quantification,
    speclib_to_rust,
    to_features_df,
)


# precursors on which the elution peak width of a run is measured, and the fewest measurable ones that make a width
ELUTION_FWHM_SAMPLE = 5000
ELUTION_FWHM_MIN_PRECURSORS = 50
# cycles on each side of the summed range from which the off-peak level is taken (as many as the fixed 5 to 20)
BACKGROUND_CYCLES = 16


def quantification_cycles(fwhm_cycles: float, factor: float) -> dict[str, float | int]:
    """Return the cycles of the fragment quantification for an elution peak width.

    The sum covers `factor` x `fwhm_cycles` around the apex cycle (at least 3 cycles). The width is NOT rounded to
    whole cycles: the edge cycles count with the remaining fraction (`quant_half_width`, the range is
    2 x `quant_half_width` + 1 cycles). With few cycles per peak, rounding gave 3 cycles in some runs of an
    experiment and 5 in others (H032_E378: FWHM 1.57 and 1.64 cycles), which is a difference between runs that the
    sample does not have. The off-peak level comes from the `BACKGROUND_CYCLES` cycles beyond the range on each
    side. Keys are those of the backend's `QuantificationParameters`.
    """
    half_width = max(1.0, (factor * fwhm_cycles - 1) / 2)
    inner = int(np.ceil(half_width)) + 1
    return {
        "quant_half_width": float(half_width),
        "background_inner_cycles": inner,
        "background_outer_cycles": inner + BACKGROUND_CYCLES - 1,
    }


class RustExtractionHandler(ExtractionHandler):
    """Extraction handler using the Rust (alphadia-search-rs) backend."""

    def __init__(
        self,
        config: Config,
        optimization_context: OptimizationContext,
        fdr_manager: FDRManager,
        reporter: Pipeline,
        column_name_handler: ColumnNameHandler,
        dia_data: DiaDataRust,
        spectral_library: SpecLibFlat,
        quant_tolerance_ppm: float | None = None,
        ms1_survey: Ms1Survey | None = None,
        quant_isolation_margin: float = 0.0,
        quant_isolation_flank: float = 0.0,
        quant_rt_fwhm_factor: float | None = None,
    ):
        """
        Parameters
        ----------
        quant_rt_fwhm_factor : float, optional
            Retention time range of the fragment intensity of the reported precursors in elution peak widths (FWHM)
            of the run, where the raw data type sets it (`ztscan.quant_rt_fwhm_factor`). None:
            `search.quant_rt_fwhm_factor`. 0: the fixed cycles.
        quant_isolation_margin : float
            m/z by which every isolation window is widened on each side for the fragment intensity of the reported
            precursors (scanning quadrupole data, `ztscan.quant_q1_fwhm_factor`). 0: the windows of the search.
        quant_isolation_flank : float
            m/z beyond the widened windows, on each side, from which the Q1 baseline of that intensity is taken
            (`ztscan.quant_q1_baseline_fwhm`). 0: no Q1 baseline.
        quant_tolerance_ppm : float, optional
            m/z window (+- ppm) of the fragment quantification, derived from the peak width measured on the raw
            file. None: `search.quant_tolerance_factor` times the MS2 tolerance of the search.
        ms1_survey : Ms1Survey, optional
            MS1 survey spectra of the run. If given, the final scoring gets the precursor evidence in them as
            additional classifier inputs.

        See superclass documentation for the other parameters.
        """
        self._quant_tolerance_ppm = quant_tolerance_ppm
        self._quant_isolation_margin = quant_isolation_margin
        self._quant_isolation_flank = quant_isolation_flank
        self._quant_rt_fwhm_factor = quant_rt_fwhm_factor
        self._ms1_survey = ms1_survey
        super().__init__(
            config,
            optimization_context,
            fdr_manager,
            reporter,
            column_name_handler,
            dia_data,
            spectral_library,
        )

        fragment_mz_column = column_name_handler.get_fragment_mz_column()
        if fragment_mz_column not in spectral_library.fragment_df.columns:
            # a library built during the search (requantification) has no initial fragment m/z of its own
            fragment_mz_column = CalibCols.MZ_LIBRARY
        self._speclib_rust: SpecLibFlatRust = speclib_to_rust(
            spectral_library,
            rt_column=column_name_handler.get_rt_column(),
            precursor_mz_column=column_name_handler.get_precursor_mz_column(),
            fragment_mz_column=fragment_mz_column,
        )

    def _select_candidates(self) -> pd.DataFrame:
        """Select candidates using the Rust backend.

        See superclass documentation for interface details.
        """
        self._log_parameters()

        selection_params = SelectionParameters()
        selection_params.update(
            {
                "fwhm_rt": self._optimization_context.fwhm_rt,
                # 'kernel_size': 20,  # 15?
                "top_k_fragments": self._config["search"]["top_k_fragments_selection"],
                "peak_length": self._config["search"]["quant_window"],
                "mass_tolerance": self._optimization_context.ms2_error,
                "rt_tolerance": self._optimization_context.rt_error,
                "candidate_count": self._optimization_context.num_candidates,
                "rt_prior": self._optimization_context.rt_prior,
            }
        )

        candidates = PeakGroupSelection(selection_params).search(
            self._dia_data, self._speclib_rust
        )

        return parse_candidates(candidates, self._spectral_library, self._dia_data)

    def score_candidates(
        self,
        candidates_df: pd.DataFrame,
        feature_set: FeatureSet,
    ) -> pd.DataFrame:
        """Score candidates.

        Parameters
        ----------
        candidates_df : pd.DataFrame
            DataFrame with selected candidates
        feature_set : FeatureSet
            `FeatureSet.Calibration` for the calibration rounds, `FeatureSet.Full` for the final round
        Returns
        -------
        pd.DataFrame
            precursors dataframe with results from scoring (= features)
        """
        candidates = candidates_to_rust(candidates_df, self._dia_data)

        scoring_params = ScoringParameters()
        scoring_params.update(
            {
                "top_k_fragments": self._config["search"]["top_k_fragments_scoring"],
                "mass_tolerance": self._optimization_context.ms2_error,
                "feature_set": feature_set,
            }
        )

        candidate_features = PeakGroupScoring(scoring_params).score(
            self._dia_data, self._speclib_rust, candidates
        )

        features_df = to_features_df(candidate_features, self._spectral_library)
        if self._ms1_survey is not None and feature_set == FeatureSet.Full:
            features_df = self._add_ms1_features(features_df)
        return features_df

    def _add_ms1_features(self, features_df: pd.DataFrame) -> pd.DataFrame:
        """Add the precursor evidence of the MS1 survey spectra to scored candidates.

        The sums are taken within the MS2 tolerance of the search around the library m/z of the precursor: MS1 and
        MS2 peaks come from the same analyser.
        """
        precursor_df = self._spectral_library.precursor_df
        from_library = precursor_df.set_index("precursor_idx").loc[
            features_df["precursor_idx"].to_numpy(),
            [c for c in ("charge", "i_0", "i_1") if c in precursor_df.columns],
        ]
        library_isotope_ratio = (
            (
                (from_library["i_1"].to_numpy() + 1e-3)
                / (from_library["i_0"].to_numpy() + 1e-3)
            )
            if "i_1" in from_library.columns
            else None
        )
        ms1_features_df = self._ms1_survey.precursor_features(
            features_df[CalibCols.MZ_LIBRARY].to_numpy(),
            from_library["charge"].to_numpy(),
            features_df["rt_observed"].to_numpy(),
            self._optimization_context.ms2_error,
            library_isotope_ratio,
        )
        ms1_features_df.index = features_df.index
        return pd.concat([features_df, ms1_features_df], axis=1)

    def quantify_candidates(
        self,
        candidates_df: pd.DataFrame,
        precursor_fdr_df: pd.DataFrame | None,
        top_k_fragments: int | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Quantify candidates using the Rust backend.

        See superclass documentation for interface details.
        """
        candidates_collection = candidates_to_rust(candidates_df, self._dia_data)

        # run quantification
        quant_params = QuantificationParameters()
        # Fragment intensity = the trace around the apex minus its off-peak level, read within a window as wide as
        # the peak (SCIEX_8600.md, 3.9): derived from the peak width measured on the file, or, for a file without
        # that measurement, a multiple of the MS2 tolerance of the search. A backend without these parameters
        # ignores them and keeps its plain sum within its built-in 7 ppm.
        search_config = self._config["search"]
        quant_tolerance_ppm = (
            self._quant_tolerance_ppm
            if self._quant_tolerance_ppm is not None
            else search_config["quant_tolerance_factor"]
            * self._optimization_context.ms2_error
        )
        quant_params.update(
            {
                "background_subtraction": search_config["quant_background_subtraction"],
                "intensity_tolerance_ppm": quant_tolerance_ppm,
            }
        )
        if top_k_fragments is not None:
            quant_params.update({"top_k_fragments": top_k_fragments})
        # The ranges below apply to the reported precursors only (the call after the final FDR): the quantification
        # inside the calibration rounds and for fragment competition keeps the ranges of the search, so the
        # identifications cannot depend on them.
        if precursor_fdr_df is not None:
            if self._quant_isolation_margin > 0:
                # the intensity is read from a wider Q1 range than the search used (ztscan.quant_q1_fwhm_factor)
                quant_params.update(
                    {
                        "intensity_isolation_margin_lower": self._quant_isolation_margin,
                        "intensity_isolation_margin_upper": self._quant_isolation_margin,
                    }
                )
            if self._quant_isolation_flank > 0:
                quant_params.update(
                    {"intensity_isolation_flank": self._quant_isolation_flank}
                )
            rt_factor = (
                self._quant_rt_fwhm_factor
                if self._quant_rt_fwhm_factor is not None
                else search_config["quant_rt_fwhm_factor"]
            )
            if rt_factor > 0:
                fwhm = self._elution_fwhm_cycles(
                    candidates_df, precursor_fdr_df, quant_params
                )
                if fwhm is not None:
                    cycles = quantification_cycles(fwhm, rt_factor)
                    quant_params.update(cycles)
                    n_sum = 2 * cycles["quant_half_width"] + 1
                    self._reporter.log_string(
                        f"fragment quantification over {n_sum:.2f} cycles = {n_sum / fwhm:.2f} x the elution FWHM of "
                        f"this file ({fwhm:.2f} cycles; asked for {rt_factor:g} x), off-peak level from the cycles "
                        f"{cycles['background_inner_cycles']} to {cycles['background_outer_cycles']} from the apex",
                        verbosity="progress",
                    )

        peak_group_quantification = PeakGroupQuantification(quant_params)
        quantified_lib = peak_group_quantification.quantify(
            self._dia_data, self._speclib_rust, candidates_collection
        )
        precursor_df, fragments_df = parse_quantification(quantified_lib)

        # merge in missing columns
        precursor_df = CandidateScoring.merge_candidate_data(
            precursor_df, candidates_df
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

    def _elution_fwhm_cycles(
        self,
        candidates_df: pd.DataFrame,
        precursor_fdr_df: pd.DataFrame,
        quant_params: QuantificationParameters,
    ) -> float | None:
        """Return the elution peak width (FWHM, in cycles) of the run, or None where it cannot be measured.

        The median over the most confident target precursors at 1% FDR (at most `ELUTION_FWHM_SAMPLE`, lowest decoy
        probability first) of the width of their summed fragment trace. None with fewer than
        `ELUTION_FWHM_MIN_PRECURSORS` measurable widths or with a backend without the measurement.
        """
        quantification = PeakGroupQuantification(quant_params)
        if not hasattr(quantification, "elution_fwhm") or not hasattr(
            quant_params, "quant_half_width"
        ):
            self._reporter.log_string(
                "quant_rt_fwhm_factor is set but the backend cannot measure the elution peak width: "
                "fragment quantification keeps its fixed cycles",
                verbosity="warning",
            )
            return None
        confident = precursor_fdr_df[precursor_fdr_df["qval"] <= 0.01]  # noqa: PLR2004
        if "decoy" in confident.columns:
            confident = confident[confident["decoy"] == 0]
        confident = confident.nsmallest(ELUTION_FWHM_SAMPLE, "proba")
        sample = candidates_df.merge(
            confident[["precursor_idx", "rank"]], on=["precursor_idx", "rank"]
        )
        widths = (
            np.asarray(
                quantification.elution_fwhm(
                    self._dia_data,
                    self._speclib_rust,
                    candidates_to_rust(sample, self._dia_data),
                )
            )
            if len(sample) > 0
            else np.zeros(0)
        )
        widths = widths[widths > 0]
        if len(widths) < ELUTION_FWHM_MIN_PRECURSORS:
            self._reporter.log_string(
                f"elution peak width measurable on only {len(widths)} of {len(sample)} confident precursors: "
                "fragment quantification keeps its fixed cycles",
                verbosity="warning",
            )
            return None
        return float(np.median(widths))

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
        features_or_precursor_df = CandidateScoring.merge_precursor_data(
            features_or_precursor_df,
            self._spectral_library.precursor_df,
            rt_column=self._column_name_handler.get_rt_column(),
            mobility_column=self._column_name_handler.get_mobility_column(),
            precursor_mz_column=self._column_name_handler.get_precursor_mz_column(),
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

    def perform_fdr_and_filter_candidates(
        self,
        features_df: pd.DataFrame,
        candidates_df: pd.DataFrame,
        df_fragments: pd.DataFrame | None = None,
        final_round: bool = False,
        train_on_best_candidate: bool = False,
        max_qval: float | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Perform FDR on features and filter candidates accordingly.

        Parameters
        ----------
        features_df : pd.DataFrame
            DataFrame with features (scored candidates)

        candidates_df : pd.DataFrame
            DataFrame with candidates

        df_fragments : pd.DataFrame, optional
            Quantified fragments of all candidates. If not given, the fragments of the
            candidates that enter fragment competition are quantified on demand.

        final_round : bool, default=False
            Whether this is the FDR of the final search, which leaves `FINAL_ROUND_EXCLUDED_FEATURES` out.
        train_on_best_candidate : bool, optional
            Train the classifier only on the most target-like candidate of each precursor.
        max_qval : float, optional
            Keep the precursors up to this q-value instead of `fdr.fdr`.

        Returns
        -------
        tuple[pd.DataFrame, pd.DataFrame]
            Filtered candidates dataframe and post-FDR precursor dataframe
        """

        features_df["_candidate_idx"] = candidate_hash(
            features_df["precursor_idx"].values, features_df["rank"].values
        )
        candidates_df["_candidate_idx"] = candidate_hash(
            candidates_df["precursor_idx"].values, candidates_df["rank"].values
        )

        def quantified_fragments(psm_df: pd.DataFrame) -> pd.DataFrame:
            # Fragment competition needs observed fragments, which scoring does not return.
            # Quantifying only the PSMs that enter competition avoids quantifying every candidate.
            competing = candidates_df[
                candidates_df["_candidate_idx"].isin(psm_df["_candidate_idx"])
            ].drop(columns="_candidate_idx")
            _, fragments_df = self.quantify_candidates(competing, None)
            return fragments_df

        # apply FDR to PSMs
        precursor_fdr_df = self._fdr_manager.fit_predict(
            features_df,
            decoy_strategy="precursor",  # TODO support channel_wise, raise error for now
            competitive=self._config["fdr"]["competitive_scoring"],
            df_fragments=df_fragments,
            fragment_provider=quantified_fragments if df_fragments is None else None,
            excluded_columns=FINAL_ROUND_EXCLUDED_FEATURES if final_round else (),
            train_on_best_candidate=train_on_best_candidate,
            # the calibration rounds only need confident precursors to calibrate on
            single_classifier=not final_round,
        )
        precursor_fdr_df = precursor_fdr_df[
            precursor_fdr_df["qval"]
            <= (self._config["fdr"]["fdr"] if max_qval is None else max_qval)
        ]

        # filter2: candidates by precursors
        candidates_filtered = candidates_df[
            candidates_df["_candidate_idx"].isin(precursor_fdr_df["_candidate_idx"])
        ].copy()
        del candidates_filtered["_candidate_idx"]

        return candidates_filtered, precursor_fdr_df
