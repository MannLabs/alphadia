import copy
import logging

import numpy as np
import pandas as pd
from alphabase.peptide.precursor import update_precursor_mz
from alphabase.spectral_library.base import SpecLibBase
from alphadia_search_rs import decoy_rt as decoy_rt_rust
from alphadia_search_rs import decoy_sequences as decoy_sequences_rust

logger = logging.getLogger()

# the columns with the library retention time, of which the search uses the first that a library has
LIBRARY_RT_COLUMNS = ["rt_library", "rt", "rt_norm", "rt_pred", "rt_norm_pred", "irt"]


def sequence_matrix(sequences: pd.Series) -> np.ndarray:
    """Return the ASCII codes of `sequences`, one row per sequence, padded with zeros."""
    values = sequences.to_numpy().astype("S")
    return values.view(np.uint8).reshape(len(values), values.dtype.itemsize)


def decoy_sequences(
    sequences: pd.Series, decoy_type: str
) -> tuple[np.ndarray, np.ndarray]:
    """Return the decoy of each target sequence, and whether it is kept: a decoy that is a target is removed."""
    matrix = sequence_matrix(sequences)
    decoys, keep = decoy_sequences_rust(
        matrix, sequences.str.len().to_numpy(dtype=np.uint8), decoy_type
    )
    return decoys.view(f"S{matrix.shape[1]}").ravel().astype("U").astype(object), keep


def library_rt_column(precursor_df: pd.DataFrame) -> str:
    """Return the name of the column with the library retention time that the search uses."""
    return next(c for c in LIBRARY_RT_COLUMNS if c in precursor_df.columns)


def make_decoys(
    precursor_df: pd.DataFrame, decoy_type: str, *, predict_rt: bool = False
) -> pd.DataFrame:
    """Return the values in which the decoys differ from their targets.

    The search library and the MBR library take the decoys from this table with `decoy_rows` or `add_decoys`.

    Parameters
    ----------
    precursor_df : pd.DataFrame
        The target precursors, with the index 0, 1, ...
    decoy_type : str
        Type of the decoys, a value of `DecoyType`.
    predict_rt : bool
        Whether a decoy gets a retention time of its own, from a model that is fit on the targets.

    Returns
    -------
    pd.DataFrame
        One row per decoy, with the index of its target. Targets whose decoy is a target have no row. The table is empty
        if `precursor_df` already has decoys.

    """
    if precursor_df["decoy"].any():
        logger.info("Decoys already present, skipping decoy generation")
        return pd.DataFrame()

    sequences, keep = decoy_sequences(precursor_df["sequence"], decoy_type)
    decoy_df = precursor_df.assign(sequence=sequences)
    if predict_rt:
        rt_column = library_rt_column(precursor_df)
        decoy_df[rt_column] = _predict_decoy_rt(precursor_df, sequences, rt_column)
    update_precursor_mz(decoy_df)
    columns = ["sequence", "precursor_mz"] + ([rt_column] if predict_rt else [])
    return decoy_df.loc[keep, columns]


def _predict_decoy_rt(
    precursor_df: pd.DataFrame, sequences: np.ndarray, rt_column: str
) -> np.ndarray:
    """Return the retention time of the decoy of each target of `precursor_df`."""
    target_rt = precursor_df[rt_column].to_numpy(np.float32)
    mods = precursor_df["mods"].fillna("")
    decoy_rt = decoy_rt_rust(
        sequence_matrix(precursor_df["sequence"]),
        sequence_matrix(pd.Series(sequences)),
        precursor_df["sequence"].str.len().to_numpy(dtype=np.uint8),
        mods.str.count("Oxidation@").to_numpy(dtype=np.uint8),
        mods.str.count("Acetyl@").to_numpy(dtype=np.uint8),
        target_rt,
    )
    logger.info(
        f"Median distance of the decoys to their target: {np.nanmedian(np.abs(decoy_rt - target_rt)):.4g} of a "
        f"library retention time range of {np.nanmax(target_rt) - np.nanmin(target_rt):.4g}"
    )
    return decoy_rt


def decoy_rows(target_df: pd.DataFrame, decoys: pd.DataFrame) -> pd.DataFrame:
    """Return the precursors of `decoys`, a table of `make_decoys`: the rows of their targets with its values."""
    return target_df.loc[decoys.index].assign(decoy=1, **decoys)


def add_decoys(library: SpecLibBase, decoys: pd.DataFrame) -> None:
    """Add the precursors and the fragments of `decoys`, a table of `make_decoys`, to `library`, in place.

    A decoy has the fragment intensities of its target.
    """
    if decoys.empty:
        return
    decoy_library = copy.copy(library)
    decoy_library._precursor_df = decoy_rows(library.precursor_df, decoys)
    decoy_library.remove_unused_fragments()
    decoy_library.calc_fragment_mz_df()

    library.append(decoy_library)
    library._precursor_df = library.precursor_df.sort_values(
        "elution_group_idx", ignore_index=True
    )
    library._precursor_df["precursor_idx"] = np.arange(len(library.precursor_df))
