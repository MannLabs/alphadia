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
    QValueSelection,
    ScoringParameters,
    SelectionParameters,
    SignalDeconvolution,
    SignalSplit,
)
from alphadia_search_rs import DIAData as DiaDataRust

from alphadia.constants.keys import CalibCols
from alphadia.constants.settings import (
    QUANT_MS2_TOLERANCE,
    QUANT_MS2_TOLERANCE_MOBILITY,
)
from alphadia.fdr.fdr import CALIBRATION_CROSS_FIT_FOLDS, CROSS_FIT_FOLDS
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

# A PSM of the main search needs more than this share of its fragment evidence next to the better PSMs.
MIN_OWN_EVIDENCE = 0.5
# The log odds of a PSM fall by this weight times the logarithm of its share, so shared signal needs a better score.
OWN_EVIDENCE_WEIGHT = 2.0

# The best candidate of each precursor up to this q-value takes part in the split of shared signal.
SPLIT_MAX_QVAL = 0.5
# Up to this q-value, it claims signal of others.
SPLIT_CLAIM_MAX_QVAL = 0.1
# The feature of the split with the decoy logit of the first FDR.
SPLIT_LOGIT = "split_logit"
# PSMs of the same ions are on the same peak if their retention times are less than this many seconds apart.
SAME_PEAK_SECONDS = 3.0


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

    @property
    def spectral_library(self) -> RustSpectralLibrary:
        """The library view this handler searches, with the search values of its calibration."""
        return self._spectral_library

    def select_candidates(
        self, *, q_value_selection: QValueSelection | None
    ) -> CandidateCollection:
        """Select the candidates of the library.

        Parameters
        ----------
        q_value_selection : QValueSelection | None
            If given, the selection fits the selection score of this run on its high-confidence precursors and keeps the
            candidates down to its maximum q-value, see `alphadia_search_rs.QValueSelection`. None selects all
            candidates.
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
                "fwhm_mobility": self._optimization_context.fwhm_mobility,
                "top_k_fragments": self._config["search"]["top_k_fragments_selection"],
                "peak_length": self._config["search"]["quant_window"],
                "mass_tolerance": self._optimization_context.ms2_error,
                "rt_tolerance": self._optimization_context.rt_error,
                "mobility_tolerance": self._optimization_context.mobility_error,
                "candidate_count": self._optimization_context.num_candidates,
                "rt_prior": self._optimization_context.rt_prior,
                "mobility_prior": self._optimization_context.mobility_prior,
            }
        )

        candidates = PeakGroupSelection(selection_params).search(
            self._dia_data,
            self._spectral_library.speclib,
            q_value_selection,
        )
        if q_value_selection is None:
            selected_by = ""
        else:
            selected_by = (
                f" within a q-value of {q_value_selection.max_q_value} for "
                f"{len(q_value_selection.high_confidence_precursor_idx):,} high-confidence precursors"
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
                "mobility_tolerance": self._optimization_context.mobility_error,
                "ms1_mass_tolerance": self._optimization_context.ms1_error,
                "feature_set": feature_set,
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
                "tolerance_ppm": QUANT_MS2_TOLERANCE_MOBILITY
                if self._dia_data.has_mobility
                else QUANT_MS2_TOLERANCE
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
            # The peak widths and the observed mobility come from scoring, not from quantification, so they are
            # carried over from the post-FDR precursors into the quantified output.
            scoring_columns = ["fwhm_rt"]
            if self._dia_data.has_mobility:
                scoring_columns += ["fwhm_mobility", CalibCols.MOBILITY_OBSERVED]
            precursor_df = precursor_df.merge(
                precursor_fdr_df[
                    ["precursor_idx", "rank", "qval", "proba", *scoring_columns]
                ],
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

        if not self._dia_data.has_mobility:
            # Data without ion mobility has no mobility peak. Later steps need these columns, so they get placeholder
            # values.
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
        max_qval: float | None = None,
    ) -> pd.DataFrame:
        """Perform FDR on the scored candidates.

        Parameters
        ----------
        features_df : pd.DataFrame
            DataFrame with features (scored candidates)
        fragments : pd.DataFrame | CandidateCollection
            The quantified fragments of all candidates of `features_df`, or these candidates. For candidates, only
            the candidates that enter fragment competition are quantified. The main search needs the candidates.
        final_round : bool, default=False
            Whether this is the FDR of the final search. It leaves `FINAL_ROUND_EXCLUDED_FEATURES` out, trains only on the
            most target-like candidate of each precursor and is cross-fitted in `CROSS_FIT_FOLDS` folds. Instead of
            fragment competition, it divides the shared signal, see `_perform_fdr_on_split_signal`. A calibration round
            trains on all candidates, in `CALIBRATION_CROSS_FIT_FOLDS` folds.
        max_qval : float, optional
            Keep the precursors up to this q-value instead of `fdr.fdr`.

        Returns
        -------
        pd.DataFrame
            Post-FDR precursors up to the q-value threshold. Use `candidates_of` to select their candidates.
        """

        def fragments_of(psm_df: pd.DataFrame) -> pd.DataFrame:
            if isinstance(fragments, pd.DataFrame):
                return fragments
            # Fragment competition needs observed fragments, which scoring does not return.
            # Quantifying only the PSMs that enter competition avoids quantifying every candidate.
            _, fragments_df = self.quantify_candidates(
                candidates_of(fragments, psm_df), None
            )
            return fragments_df

        # The PSMs of a calibration round come from several batches, whose candidates no handler has together.
        is_split = final_round and self._config["search"]["compete_for_fragments"]
        precursor_fdr_df = self._fdr_manager.cross_fit_predict(
            features_df,
            n_folds=CROSS_FIT_FOLDS if final_round else CALIBRATION_CROSS_FIT_FOLDS,
            # The split needs the best candidate of each precursor. Its FDR lets targets and decoys compete.
            competitive=self._config["fdr"]["competitive_scoring"] and not is_split,
            fragment_provider=None if is_split else fragments_of,
            excluded_columns=FINAL_ROUND_EXCLUDED_FEATURES if final_round else (),
            train_on_best_candidate=final_round,
            max_qval=SPLIT_MAX_QVAL if is_split else None,
        )
        if is_split:
            precursor_fdr_df = self._perform_fdr_on_split_signal(
                precursor_fdr_df, fragments
            )
        return precursor_fdr_df[
            precursor_fdr_df["qval"]
            <= (self._config["fdr"]["fdr"] if max_qval is None else max_qval)
        ]

    def _perform_fdr_on_split_signal(
        self, psm_df: pd.DataFrame, candidates: CandidateCollection
    ) -> pd.DataFrame:
        """Divide the signal of shared fragments between the PSMs, and perform FDR on the parts.

        `psm_df` holds the best PSM of each precursor up to `SPLIT_MAX_QVAL`. The classifier of this FDR corrects the
        score of the first one by how well the part of each PSM fits its library spectrum, see
        `alphadia_search_rs.SignalSplit`.
        """
        psm_df = self._best_of_same_ions(psm_df)
        signal_split = self._signal_deconvolution().split(
            self._dia_data,
            self._spectral_library.speclib,
            candidates,
            psm_df["precursor_idx"].to_numpy(dtype=np.uint64),
            psm_df["rank"].to_numpy(dtype=np.uint64),
            psm_df["proba"].to_numpy(dtype=np.float64),
            (psm_df["qval"] <= SPLIT_CLAIM_MAX_QVAL).to_numpy(),
        )
        feature_names = SignalSplit.feature_names()
        psm_df[feature_names] = signal_split.features()

        def resolve(psm_df: pd.DataFrame) -> pd.DataFrame:
            stays, explains = self._resolve_twins(signal_split, psm_df)
            # The limits of the own evidence were set on data without ion mobility. On diaPASEF data they remove mostly
            # confident targets: 4 % of the precursors of an MBR step.
            if self._dia_data.has_mobility:
                return psm_df[stays]
            return self._resolve_shared_signal(
                candidates, psm_df[explains], stays[explains]
            )

        return self._fdr_manager.cross_fit_predict(
            psm_df,
            n_folds=CROSS_FIT_FOLDS,
            competitive=self._config["fdr"]["competitive_scoring"],
            fragment_provider=None,
            feature_columns=feature_names,
            resolve_shared_signal=resolve,
            earlier_logit_column=SPLIT_LOGIT,
        )

    def _signal_deconvolution(self) -> SignalDeconvolution:
        """Return the signal deconvolution with the tolerance and the peak widths of the search."""
        return SignalDeconvolution(
            self._optimization_context.ms2_error,
            self._optimization_context.fwhm_rt,
            # The library has mobilities for any run. Without ion mobility, they do not separate the peptides.
            self._optimization_context.fwhm_mobility
            if self._dia_data.has_mobility
            else None,
        )

    def _peptides_of(self, psm_df: pd.DataFrame) -> pd.DataFrame:
        """Return the sequence, charge and modifications of each PSM, with leucine in place of isoleucine.

        Both have the same mass, so peptides that differ only by them have the same ions.
        """
        library_df = (
            self._spectral_library.get_precursor_df(
                psm_df["precursor_idx"].to_numpy(),
                columns=["sequence", "charge", "mods", "mod_sites"],
            )
            .set_index("precursor_idx")
            .loc[psm_df["precursor_idx"]]
        )
        return library_df.assign(sequence=library_df["sequence"].str.replace("I", "L"))

    def _best_of_same_ions(self, psm_df: pd.DataFrame) -> pd.DataFrame:
        """Keep the best one of the PSMs that have the same ions on the same peak, and number the rows.

        The split would give each of them a part of the signal, and find no evidence for any.
        """
        psm_df = psm_df.reset_index(drop=True)
        peptide = self._peptides_of(psm_df).groupby(
            ["sequence", "charge", "mods", "mod_sites"], sort=False, dropna=False
        )
        ranked_df = (
            psm_df[["proba", "precursor_idx", "rt_observed"]]
            .assign(peptide=peptide.ngroup().to_numpy())
            .sort_values(["proba", "precursor_idx"])
        )
        best_rt = ranked_df.groupby("peptide")["rt_observed"].transform("first")
        is_worse = ranked_df.duplicated("peptide") & (
            (ranked_df["rt_observed"] - best_rt).abs() < SAME_PEAK_SECONDS
        )
        self._reporter.log_string(
            f"Removed {is_worse.sum():,} of {len(psm_df):,} PSMs that differ from a better PSM only by I and L"
        )
        return psm_df[~is_worse.sort_index()].reset_index(drop=True)

    def _resolve_twins(
        self, signal_split: SignalSplit, psm_df: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return which PSMs can be told from the others, and which can explain signal of others.

        See `alphadia_search_rs.SignalSplit.resolve`. The index of `psm_df` holds the rows of `signal_split`.
        """
        library_df = self._peptides_of(psm_df)
        mods = library_df["mods"].fillna("").astype(str)
        library_df["mods"] = mods.map(
            {m: ";".join(sorted(m.split(";"))) for m in mods.unique()}
        )
        form = library_df.groupby(["sequence", "charge", "mods"], sort=False).ngroup()
        stays, explains = signal_split.resolve(
            psm_df.index.to_numpy(dtype=np.uint64),
            pd.factorize(library_df["sequence"])[0].astype(np.uint64),
            form.to_numpy(dtype=np.uint64),
        )
        self._reporter.log_string(
            f"Removed {(~stays).sum():,} of {len(psm_df):,} PSMs that share their signal with another PSM"
        )
        return stays, explains

    def _resolve_shared_signal(
        self, candidates: CandidateCollection, psm_df: pd.DataFrame, stays: np.ndarray
    ) -> pd.DataFrame:
        """Keep the PSMs with fragment signal of their own next to the PSMs with a lower `proba`, and raise the `proba`
        of those that share part of it.

        `candidates` holds at least the candidates of the PSMs. PSMs that are not in the mask `stays` only explain signal
        of the others. See `alphadia_search_rs.SignalDeconvolution`.
        """
        share = self._signal_deconvolution().own_evidence(
            self._dia_data,
            self._spectral_library.speclib,
            candidates,
            psm_df["precursor_idx"].to_numpy(dtype=np.uint64),
            psm_df["rank"].to_numpy(dtype=np.uint64),
            psm_df["proba"].to_numpy(dtype=np.float64),
        )
        is_kept = stays & (share > MIN_OWN_EVIDENCE)
        self._reporter.log_string(
            f"Removed {stays.sum() - is_kept.sum():,} of {stays.sum():,} PSMs whose signal better PSMs explain"
        )
        proba = psm_df["proba"].to_numpy()
        odds_factor = np.minimum(share, 1.0)[is_kept] ** -OWN_EVIDENCE_WEIGHT
        proba = proba[is_kept] * odds_factor / (1 - proba[is_kept] * (1 - odds_factor))
        return psm_df[is_kept].assign(proba=proba)
