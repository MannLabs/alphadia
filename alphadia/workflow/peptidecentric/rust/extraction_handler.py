"""Extraction handler of the Rust (alphadia-search-rs) backend."""

from collections.abc import Callable

import numba as nb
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
from alphadia.fdr import riding
from alphadia.fragcomp.utils import candidate_hash
from alphadia.raw_data.alpharaw_wrapper import DEFAULT_VALUE_NO_MOBILITY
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

# fragment type code of y ions in the flat library (ASCII); the backend leaves y1 out of its fragment selection
_Y_ION_TYPE = ord("y")
# candidates whose riding fragments are quantified at once: the backend's per-candidate results and their conversion
# to arrays take ~100 bytes per fragment, so quantifying all 40 M candidates of a 200 ng entrapment file at once
# peaked at ~80 GB above the search
_RIDING_QUANT_CHUNK = 2_000_000
# the candidate columns the backend needs (see candidates_to_rust)
_RUST_CANDIDATE_COLUMNS = [
    "precursor_idx",
    "rank",
    "score",
    "scan_center",
    "scan_start",
    "scan_stop",
    "frame_center",
    "frame_start",
    "frame_stop",
]


@nb.njit(cache=True)
def _top_library_fragments(  # noqa: PLR0913 # one array per library fragment attribute
    start: np.ndarray,
    stop: np.ndarray,
    mz_library: np.ndarray,
    intensity: np.ndarray,
    fragment_type: np.ndarray,
    fragment_number: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """(len(start), k) m/z and intensity of each precursor's k most intense fragments (no y1, intensity > 0).

    Equal intensities keep their library order, as a stable sort does.
    """
    n = len(start)
    top_mz = np.zeros((n, k), dtype=np.float32)
    top_intensity = np.zeros((n, k), dtype=np.float32)
    for i in range(n):
        filled = 0
        for j in range(start[i], stop[i]):
            value = intensity[j]
            if not value > 0 or (
                fragment_type[j] == _Y_ION_TYPE and fragment_number[j] == 1
            ):
                continue
            pos = filled
            while pos > 0 and top_intensity[i, pos - 1] < value:
                pos -= 1
            if pos >= k:
                continue
            for m in range(min(filled, k - 1), pos, -1):
                top_mz[i, m] = top_mz[i, m - 1]
                top_intensity[i, m] = top_intensity[i, m - 1]
            top_mz[i, pos] = mz_library[j]
            top_intensity[i, pos] = value
            filled = min(filled + 1, k)
    return top_mz, top_intensity


@nb.njit(cache=True)
def _fill_slots(  # noqa: PLR0913 # one array per quantified fragment attribute
    row: np.ndarray,
    fragment_mz: np.ndarray,
    fragment_intensity: np.ndarray,
    fragment_correlation: np.ndarray,
    mz: np.ndarray,
    observed: np.ndarray,
    correlation: np.ndarray,
) -> None:
    """Write each quantified fragment into the first slot of its row with the same library m/z."""
    for i in range(len(row)):
        r = row[i]
        if r < 0:
            continue
        for s in range(mz.shape[1]):
            if mz[r, s] == fragment_mz[i]:
                observed[r, s] = fragment_intensity[i]
                correlation[r, s] = fragment_correlation[i]
                break


def _riding_library_fragments(
    candidates_df: pd.DataFrame,
    spectral_library: SpecLibFlat,
) -> tuple[np.ndarray, np.ndarray]:
    """(len(candidates_df), riding.TOP_K_FRAGMENTS) library m/z and intensity of the fragments the backend selects for
    quantification (non-zero library intensity, no y1, the most intense); empty slots have m/z 0. float32, the
    precision of the library.
    """
    precursor_df = spectral_library.precursor_df
    library_idx = precursor_df["precursor_idx"].to_numpy()
    by_idx = np.argsort(library_idx)
    precursors, inverse = np.unique(
        candidates_df["precursor_idx"].to_numpy(), return_inverse=True
    )
    position = by_idx[np.searchsorted(library_idx[by_idx], precursors)]
    fragment_df = spectral_library.fragment_df
    library_mz, library_intensity = _top_library_fragments(
        precursor_df["flat_frag_start_idx"].to_numpy(np.int64)[position],
        precursor_df["flat_frag_stop_idx"].to_numpy(np.int64)[position],
        fragment_df["mz_library"].to_numpy(np.float32),
        fragment_df["intensity"].to_numpy(np.float32),
        fragment_df["type"].to_numpy(),
        fragment_df["number"].to_numpy(),
        riding.TOP_K_FRAGMENTS,
    )
    return library_mz[inverse], library_intensity[inverse]


def _riding_observed_fragments(
    fragments_df: pd.DataFrame,
    candidates_df: pd.DataFrame,
    mz: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Observed intensity and correlation of the library fragments `mz` of each candidate (rows as `candidates_df`),
    from the quantified `fragments_df`; 0 where the backend found no signal. float32, the precision of the backend.
    """
    observed = np.zeros(mz.shape, dtype=np.float32)
    correlation = np.zeros(mz.shape, dtype=np.float32)
    row = pd.Index(
        candidate_hash(
            candidates_df["precursor_idx"].to_numpy(), candidates_df["rank"].to_numpy()
        )
    ).get_indexer(
        candidate_hash(
            fragments_df["precursor_idx"].to_numpy(), fragments_df["rank"].to_numpy()
        )
    )
    _fill_slots(
        row,
        fragments_df["mz_library"].to_numpy(np.float32),
        fragments_df["intensity"].to_numpy(np.float32),
        fragments_df["correlation"].to_numpy(np.float32),
        mz,
        observed,
        correlation,
    )
    return observed, correlation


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
    ):
        super().__init__(
            config,
            optimization_context,
            fdr_manager,
            reporter,
            column_name_handler,
            dia_data,
            spectral_library,
        )

        self._speclib_rust: SpecLibFlatRust = speclib_to_rust(
            spectral_library,
            rt_column=column_name_handler.get_rt_column(),
            precursor_mz_column=column_name_handler.get_precursor_mz_column(),
            fragment_mz_column=column_name_handler.get_fragment_mz_column(),
        )
        # experiment only: where the final round writes its FDR table, see `ALPHADIA_EXP_FINAL_DUMP`
        self.final_dump_dir: str | None = None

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

        return to_features_df(candidate_features, self._spectral_library)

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
        if top_k_fragments is not None:
            quant_params.update({"top_k_fragments": top_k_fragments})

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

    def _quantify_fragments(
        self,
        candidates_df: pd.DataFrame,
        top_k_fragments: int,
        tolerance_ppm: float,
    ) -> pd.DataFrame:
        """Quantified fragments (precursor_idx, rank, mz_library, intensity, correlation) of `candidates_df`.

        Unlike `quantify_candidates`, no precursor table is built and nothing is merged from the candidates or the
        library.
        """
        quant_params = QuantificationParameters()
        quant_params.update(
            {"top_k_fragments": top_k_fragments, "tolerance_ppm": tolerance_ppm}
        )
        quantified_lib = PeakGroupQuantification(quant_params).quantify(
            self._dia_data,
            self._speclib_rust,
            candidates_to_rust(candidates_df, self._dia_data),
        )
        _, fragment_dict = quantified_lib.to_dict_arrays()
        del quantified_lib
        return pd.DataFrame(
            {
                "precursor_idx": fragment_dict["precursor_idx"],
                "rank": fragment_dict["rank"],
                "mz_library": fragment_dict["mz_library"],
                "intensity": fragment_dict["intensity"],
                "correlation": fragment_dict["correlation_observed"],
            }
        )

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
        remove_riding: bool = False,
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
        remove_riding : bool, optional
            Remove the PSMs that ride on the fragment signal of a better co-eluting PSM before the classifier is
            fitted.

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

        if remove_riding:
            library_precursors = self._spectral_library.precursor_df.set_index(
                "precursor_idx"
            )
            sequence_id = pd.Series(
                pd.factorize(library_precursors["sequence"])[0],
                index=library_precursors.index,
            )
            features_df[riding.SEQUENCE_ID_COLUMN] = (
                features_df["precursor_idx"].map(sequence_id).to_numpy()
            )

        def riding_fragments(
            psm_df: pd.DataFrame,
            to_quantify: Callable[[np.ndarray], np.ndarray],
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            # in the row order of psm_df, which the dense fragment arrays follow; quantified in chunks, because the
            # backend's results of all candidates at once take several times the dense arrays
            position = pd.Index(candidates_df["_candidate_idx"]).get_indexer(
                psm_df["_candidate_idx"].to_numpy()
            )
            competing = candidates_df[_RUST_CANDIDATE_COLUMNS].take(position)
            mz, library = _riding_library_fragments(competing, self._spectral_library)
            observed = np.zeros(mz.shape, dtype=np.float32)
            correlation = np.zeros(mz.shape, dtype=np.float32)
            quantified = np.flatnonzero(to_quantify(mz))
            for start in range(0, len(quantified), _RIDING_QUANT_CHUNK):
                rows = quantified[start : start + _RIDING_QUANT_CHUNK]
                part = competing.iloc[rows]
                fragments_df = self._quantify_fragments(
                    part,
                    top_k_fragments=riding.TOP_K_FRAGMENTS,
                    tolerance_ppm=self._optimization_context.ms2_error,
                )
                observed[rows], correlation[rows] = _riding_observed_fragments(
                    fragments_df, part, mz[rows]
                )
            return mz, library, observed, correlation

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
            riding_provider=riding_fragments if remove_riding else None,
            ms2_tolerance_ppm=self._optimization_context.ms2_error,
        )
        # experiment only: the final round's FDR table before the q-value filter
        if final_round and self.final_dump_dir is not None:
            precursor_fdr_df.to_parquet(f"{self.final_dump_dir}/fdr_all.parquet")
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
