"""Builds the transfer library from the search outputs of all raw files.

The library is built in Rust. This module reads the search outputs and converts the result to an alphabase library.
"""

import logging
import os

import numpy as np
import pandas as pd
from alphabase.constants.aa import AA_ASCII_MASS
from alphabase.constants.atom import MASS_H2O, MASS_PROTON
from alphabase.constants.modification import MOD_LOSS_MASS, MOD_MASS
from alphabase.spectral_library.base import SpecLibBase
from alphadia_search_rs import build_transfer_library as build_transfer_library_rust

from alphadia.constants.keys import CalibCols, SearchStepFiles
from alphadia.libtransform.fragments import annotate_charged_frag_types

logger = logging.getLogger()

MANDATORY_PRECURSOR_COLUMNS = [
    "precursor_idx",
    "sequence",
    "charge",
    CalibCols.RT_LIBRARY,
    CalibCols.RT_OBSERVED,
    CalibCols.MOBILITY_LIBRARY,
    CalibCols.MOBILITY_OBSERVED,
    CalibCols.MZ_LIBRARY,
    CalibCols.MZ_OBSERVED,
    "proteins",
    "genes",
    "mods",
    "mod_sites",
    "proba",
    "decoy",
]
OPTIONAL_PRECURSOR_COLUMNS = [CalibCols.RT_CALIBRATED, CalibCols.MZ_CALIBRATED]

# The columns that the Rust backend takes, with their types
PSM_DTYPES = {
    "precursor_idx": np.int64,
    "charge": np.uint8,
    "proba": np.float64,
    CalibCols.RT_LIBRARY: np.float64,
    CalibCols.RT_OBSERVED: np.float64,
}
PSM_STRING_COLUMNS = ["sequence", "mods", "mod_sites"]
FRAGMENT_DTYPES = {
    "precursor_idx": np.int64,
    "type": np.uint8,
    "loss_type": np.uint8,
    "charge": np.uint8,
    "position": np.uint8,
    "intensity": np.float32,
    "correlation": np.float32,
}


def build_transfer_library(  # noqa: PLR0913
    folder_list: list[str],
    charged_frag_types: list[str],
    *,
    keep_top: int = 3,
    norm_delta_max: bool = True,
    precursor_correlation_cutoff: float = 0.5,
    fragment_correlation_ratio: float = 0.75,
) -> SpecLibBase:
    """Build the transfer library from the search outputs in `folder_list`.

    The other parameters are those of `transfer_library` in the config.
    """
    psm_dfs = [_read_precursors(folder) for folder in folder_list]
    psm_df = pd.concat(psm_dfs, ignore_index=True)

    if norm_delta_max and CalibCols.RT_CALIBRATED not in psm_df.columns:
        logger.warning(
            f"Column '{CalibCols.RT_CALIBRATED}' not found in the precursor_df, delta-max normalization will not be performed"
        )
        norm_delta_max = False

    logger.info("Performing quality control for transfer learning.")
    logger.info(f"Normalize by delta: {norm_delta_max}")
    logger.info(f"Precursor correlation cutoff: {precursor_correlation_cutoff}")
    logger.info(f"Fragment correlation cutoff: {fragment_correlation_ratio}")

    psms = _to_arrays(psm_df, PSM_DTYPES) | {
        column: psm_df[column].tolist() for column in PSM_STRING_COLUMNS
    }
    psms["run"] = np.repeat(
        np.arange(len(psm_dfs), dtype=np.uint32), [len(df) for df in psm_dfs]
    )
    if norm_delta_max:
        psms["rt_calibrated"] = psm_df[CalibCols.RT_CALIBRATED].to_numpy(np.float64)

    library = build_transfer_library_rust(
        psms,
        (_read_fragments(folder) for folder in folder_list),
        annotate_charged_frag_types(charged_frag_types),
        MOD_MASS,
        MOD_LOSS_MASS,
        AA_ASCII_MASS,
        MASS_PROTON,
        MASS_H2O,
        keep_top=keep_top,
        precursor_correlation_cutoff=precursor_correlation_cutoff,
        fragment_correlation_ratio=fragment_correlation_ratio,
    )
    return _to_alphabase(library, psm_df, charged_frag_types)


def _read_precursors(folder: str) -> pd.DataFrame:
    """Read the target PSMs of one raw file."""
    psm_df = pd.read_parquet(os.path.join(folder, SearchStepFiles.PSM_FILE_NAME))
    missing_columns = set(MANDATORY_PRECURSOR_COLUMNS) - set(psm_df.columns)
    if missing_columns:
        raise ValueError(f"The PSMs of {folder} have no columns {missing_columns}")

    columns = MANDATORY_PRECURSOR_COLUMNS + [
        c for c in OPTIONAL_PRECURSOR_COLUMNS if c in psm_df.columns
    ]
    return psm_df.loc[psm_df["decoy"] == 0, columns].assign(
        raw_name=os.path.basename(folder),
        decoy=0,
        mods=lambda df: df["mods"].fillna("").astype(str),
        mod_sites=lambda df: df["mod_sites"].fillna("").astype(str),
        nAA=lambda df: df["sequence"].str.len(),
        rt=lambda df: df[CalibCols.RT_OBSERVED],
        mz=lambda df: df[CalibCols.MZ_OBSERVED],
        mobility=lambda df: df[CalibCols.MOBILITY_OBSERVED],
    )


def _read_fragments(folder: str) -> dict[str, np.ndarray]:
    """Read the fragments of one raw file."""
    fragment_df = pd.read_parquet(
        os.path.join(folder, SearchStepFiles.FRAG_TRANSFER_FILE_NAME),
        columns=list(FRAGMENT_DTYPES),
    )
    return _to_arrays(fragment_df, FRAGMENT_DTYPES)


def _to_arrays(df: pd.DataFrame, dtypes: dict[str, type]) -> dict[str, np.ndarray]:
    return {
        column: np.ascontiguousarray(df[column], dtype=dtype)
        for column, dtype in dtypes.items()
    }


def _to_alphabase(
    library: dict[str, np.ndarray], psm_df: pd.DataFrame, charged_frag_types: list[str]
) -> SpecLibBase:
    """Convert the library of the Rust backend, which has the precursors `library["psm"]` of `psm_df`."""
    speclib = SpecLibBase(charged_frag_types)
    speclib._precursor_df = psm_df.iloc[library["psm"]].reset_index(drop=True)
    for column in ("frag_start_idx", "frag_stop_idx"):
        speclib._precursor_df[column] = library[column].astype(np.int64)
    for column in ("rt_norm", "use_for_ms2"):
        speclib._precursor_df[column] = library[column]
    speclib.calc_precursor_mz()
    speclib.hash_precursor_df()
    for table in ("fragment_mz", "fragment_intensity", "fragment_correlation"):
        df = pd.DataFrame(library[table], columns=charged_frag_types, copy=False)
        setattr(speclib, f"_{table}_df", df)
    return speclib
