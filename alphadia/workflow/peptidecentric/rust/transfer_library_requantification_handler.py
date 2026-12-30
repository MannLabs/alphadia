"""Handles the requantification of fragments for transfer library building with the Rust backend."""

from collections.abc import Callable

import pandas as pd
from alphabase.peptide.fragment import get_charged_frag_types
from alphadia_search_rs import CandidateCollection

from alphadia.constants.keys import CalibCols
from alphadia.libtransform.fragments import calc_fragment_mz_df, flatten_fragments
from alphadia.reporting.reporting import Pipeline
from alphadia.workflow.config import Config
from alphadia.workflow.peptidecentric.rust.extraction_handler import (
    RustExtractionHandler,
)
from alphadia.workflow.peptidecentric.rust.library import RustSpectralLibrary

ALL_FRAGMENTS = 9999


class RustTransferLibraryRequantificationHandler:
    """Handles the requantification of fragments for transfer library building."""

    def __init__(
        self,
        config: Config,
        reporter: Pipeline,
        create_extraction_handler: Callable[
            [RustSpectralLibrary], RustExtractionHandler
        ],
    ):
        self._config = config
        self._reporter = reporter
        self._create_extraction_handler = create_extraction_handler

    def requantify(
        self, psm_df: pd.DataFrame, candidates: CandidateCollection
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Return `psm_df` and all quantified fragments of its `candidates`."""
        self._reporter.log_string(
            "=== Transfer learning quantification ===", verbosity="progress"
        )
        charged_frag_types = get_charged_frag_types(
            self._config["transfer_library"]["fragment_types"],
            self._config["transfer_library"]["max_charge"],
        )
        candidate_speclib = _build_candidate_speclib(psm_df, charged_frag_types)
        self._reporter.log_string(
            f"quantifying {candidate_speclib.num_precursors:,} precursors with "
            f"{candidate_speclib.num_fragments:,} fragments of the types {charged_frag_types}"
        )
        extraction_handler = self._create_extraction_handler(candidate_speclib)
        _, fragment_df = extraction_handler.quantify_candidates(
            candidates, None, top_k_fragments=ALL_FRAGMENTS
        )
        return psm_df, fragment_df


def _build_candidate_speclib(
    psm_df: pd.DataFrame, charged_frag_types: list[str]
) -> RustSpectralLibrary:
    """Build a library with all fragments of the identified precursors."""
    precursor_df = psm_df.assign(nAA=psm_df["sequence"].str.len())
    precursor_df, fragment_df = flatten_fragments(
        precursor_df, calc_fragment_mz_df(precursor_df, charged_frag_types)
    )
    fragment_df = fragment_df.rename(columns={"mz": CalibCols.MZ_LIBRARY})
    return RustSpectralLibrary.from_dfs(
        precursor_df, fragment_df.assign(intensity=1.0, cardinality=0)
    )
