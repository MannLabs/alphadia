"""Builds the transfer library from the search outputs of all raw files."""

import logging
import os

import numpy as np
import pandas as pd
from alphabase.spectral_library import base
from alphadia_search_rs import ms2_quality_control as ms2_quality_control_rust

from alphadia.constants.keys import CalibCols, SearchStepFiles
from alphadia.libtransform.fragments import (
    annotate_charged_frag_types,
    calc_fragment_mz_df,
)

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

FRAGMENT_COLUMNS = [
    "precursor_idx",
    "intensity",
    "correlation",
    "type",
    "loss_type",
    "charge",
    "position",
]


def build_transfer_library(  # noqa: PLR0913
    folder_list: list[str],
    charged_frag_types: list[str],
    *,
    keep_top: int = 3,
    norm_delta_max: bool = True,
    precursor_correlation_cutoff: float = 0.5,
    fragment_correlation_ratio: float = 0.75,
) -> base.SpecLibBase:
    """Build the transfer library from the search outputs in `folder_list`.

    The other parameters are those of `transfer_library` in the config.
    """
    precursor_df = _select_top_precursors(
        pd.concat([_read_precursors(folder) for folder in folder_list]), keep_top
    )
    frag_stop_idx = (precursor_df["nAA"] - 1).cumsum()
    precursor_df["frag_start_idx"] = frag_stop_idx - (precursor_df["nAA"] - 1)
    precursor_df["frag_stop_idx"] = frag_stop_idx

    speclib = base.SpecLibBase(charged_frag_types)
    speclib._precursor_df = precursor_df
    speclib.calc_precursor_mz()
    speclib.hash_precursor_df()

    speclib._fragment_mz_df = calc_fragment_mz_df(precursor_df, charged_frag_types)
    speclib._fragment_intensity_df, speclib._fragment_correlation_df = (
        _create_dense_matrices(folder_list, precursor_df, charged_frag_types)
    )

    if norm_delta_max and CalibCols.RT_CALIBRATED not in precursor_df.columns:
        logger.warning(
            f"Column '{CalibCols.RT_CALIBRATED}' not found in the precursor_df, delta-max normalization will not be performed"
        )
        norm_delta_max = False

    logger.info("Performing quality control for transfer learning.")
    logger.info(f"Normalize by delta: {norm_delta_max}")
    logger.info(f"Precursor correlation cutoff: {precursor_correlation_cutoff}")
    logger.info(f"Fragment correlation cutoff: {fragment_correlation_ratio}")

    speclib = (normalize_rt_delta_max if norm_delta_max else normalize_rt_max)(speclib)
    return ms2_quality_control(
        speclib, precursor_correlation_cutoff, fragment_correlation_ratio
    )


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


def _select_top_precursors(precursor_df: pd.DataFrame, keep_top: int) -> pd.DataFrame:
    """Keep the `keep_top` PSMs with the lowest `proba` of each modified sequence."""
    peptide = ["sequence", "mods", "mod_sites"]
    return (
        precursor_df.sort_values(
            [*peptide, "proba", "precursor_idx", "raw_name"], ignore_index=True
        )
        .groupby(peptide, sort=False)
        .head(keep_top)
        .reset_index(drop=True)
    )


def _create_dense_matrices(
    folder_list: list[str], precursor_df: pd.DataFrame, charged_frag_types: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the dense fragment intensities and correlations of `precursor_df`."""
    n_rows = precursor_df["frag_stop_idx"].iloc[-1]
    intensity, correlation = np.zeros(
        (2, n_rows, len(charged_frag_types)), dtype=np.float32
    )
    types = annotate_charged_frag_types(charged_frag_types)

    for folder in folder_list:
        run_df = precursor_df[precursor_df["raw_name"] == os.path.basename(folder)]
        fragment_df = pd.read_parquet(
            os.path.join(folder, SearchStepFiles.FRAG_TRANSFER_FILE_NAME),
            columns=FRAGMENT_COLUMNS,
        )
        precursor = pd.Index(run_df["precursor_idx"]).get_indexer(
            fragment_df["precursor_idx"]
        )
        column_indices = np.full(len(fragment_df), -1)
        for i in range(len(charged_frag_types)):
            is_type = np.logical_and.reduce(
                [fragment_df[c] == types[c][i] for c in ("type", "loss_type", "charge")]
            )
            column_indices[is_type] = i

        is_used = (precursor >= 0) & (column_indices >= 0)
        fragment_df, column_indices = fragment_df[is_used], column_indices[is_used]
        row_indices = (
            run_df["frag_start_idx"].to_numpy()[precursor[is_used]]
            + fragment_df["position"].to_numpy()
        )
        intensity[row_indices, column_indices] = fragment_df["intensity"]
        correlation[row_indices, column_indices] = fragment_df["correlation"]
    return (
        pd.DataFrame(intensity, columns=charged_frag_types, copy=False),
        pd.DataFrame(correlation, columns=charged_frag_types, copy=False),
    )


def normalize_rt_max(spec_lib_base: base.SpecLibBase) -> base.SpecLibBase:
    """
    Normalize the retention times of the precursors in the SpecLibBase object using max normalization.

    Parameters
    ----------

    spec_lib_base : SpecLibBase
        The SpecLibBase object to be normalized.

    Returns
    -------

    SpecLibBase
        The SpecLibBase object with the retention times normalized using max normalization.

    """

    spec_lib_base.precursor_df["rt_norm"] = (
        spec_lib_base.precursor_df[CalibCols.RT_OBSERVED]
        / spec_lib_base.precursor_df[CalibCols.RT_OBSERVED].max()
    )

    return spec_lib_base


def normalize_rt_delta_max(spec_lib_base: base.SpecLibBase) -> base.SpecLibBase:
    """
    Normalize the retention times of the precursors in the SpecLibBase object using delta max normalization.

    Parameters
    ----------

    spec_lib_base : SpecLibBase
        The SpecLibBase object to be normalized.

    Returns
    -------

    SpecLibBase
        The SpecLibBase object with the retention times normalized using delta max normalization.

    """

    # instead of a simple max normalization, we want to use a weighted average of the two normalizations
    # At the start of the retention time we will normalize using the calibrated deviation from the library
    # At the end of the retention time we will normalize using the max normalization

    precursor_df = spec_lib_base.precursor_df

    # calculate max normalization
    max_norm = precursor_df[CalibCols.RT_OBSERVED].values / np.max(
        precursor_df[CalibCols.RT_OBSERVED].values
    )

    # calculate calibrated normalization
    deviation_from_calib = (
        precursor_df[CalibCols.RT_OBSERVED].values
        - precursor_df[CalibCols.RT_CALIBRATED].values
    ) / precursor_df[CalibCols.RT_CALIBRATED].values
    calibrated_norm = precursor_df[CalibCols.RT_LIBRARY].values * (
        1 + deviation_from_calib
    )
    calibrated_norm = calibrated_norm / calibrated_norm.max()

    # use max norm as weight and combine the two normalizations
    spec_lib_base.precursor_df["rt_norm"] = (
        1 - max_norm
    ) * calibrated_norm + max_norm * max_norm

    return spec_lib_base


def ms2_quality_control(
    spec_lib_base: base.SpecLibBase,
    precursor_correlation_cutoff: float = 0.5,
    fragment_correlation_ratio: float = 0.75,
) -> base.SpecLibBase:
    """Set `use_for_ms2` of the precursors and remove the intensity of fragments with a low correlation."""
    precursor_df = spec_lib_base.precursor_df
    intensity_df = spec_lib_base._fragment_intensity_df
    intensity = intensity_df.to_numpy(dtype=np.float32).copy(order="C")
    precursor_df["use_for_ms2"] = ms2_quality_control_rust(
        intensity,
        np.ascontiguousarray(spec_lib_base._fragment_correlation_df, dtype=np.float32),
        precursor_df["frag_start_idx"].to_numpy(dtype=np.int64),
        precursor_df["frag_stop_idx"].to_numpy(dtype=np.int64),
        precursor_correlation_cutoff,
        fragment_correlation_ratio,
    )
    spec_lib_base._fragment_intensity_df = pd.DataFrame(
        intensity, columns=intensity_df.columns
    )
    return spec_lib_base
