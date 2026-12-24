import copy
import logging

import numpy as np
import pandas as pd
from alphabase.spectral_library.base import SpecLibBase
from alphadia_search_rs import decoy_rt, decoy_sequences

logger = logging.getLogger()

# alphadia-search-rs makes no decoys of shorter sequences and stores `nAA` as u8
MIN_SEQUENCE_LENGTH = 4
MAX_SEQUENCE_LENGTH = 255

# the columns with the library retention time, of which the search uses the first that a library has
LIBRARY_RT_COLUMNS = ["rt_library", "rt", "rt_norm", "rt_pred", "rt_norm_pred", "irt"]


def sequence_matrix(sequences: pd.Series) -> np.ndarray:
    """Return the ASCII codes of `sequences`, one row per sequence, padded with zeros."""
    values = sequences.to_numpy().astype("S")
    return values.view(np.uint8).reshape(len(values), values.dtype.itemsize)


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
        The sequence, and the predicted retention time, of each decoy, with the index of its target. Targets whose decoy
        is a target, or whose length is not supported, have no row. The table is empty if `precursor_df` already has
        decoys.

    """
    if precursor_df["decoy"].any():
        logger.info("Decoys already present, skipping decoy generation")
        return pd.DataFrame()

    supported = precursor_df["nAA"].between(MIN_SEQUENCE_LENGTH, MAX_SEQUENCE_LENGTH)
    if not supported.all():
        logger.warning(
            f"{(~supported).sum():,} precursors get no decoy, because they do not have {MIN_SEQUENCE_LENGTH} to "
            f"{MAX_SEQUENCE_LENGTH} amino acids"
        )
        precursor_df = precursor_df[supported]

    sequence = sequence_matrix(precursor_df["sequence"])
    naa = precursor_df["nAA"].to_numpy(dtype=np.uint8)
    decoy_sequence, keep = decoy_sequences(sequence, naa, decoy_type)
    strings = decoy_sequence.view(f"S{sequence.shape[1]}").ravel().astype("U")
    decoys = pd.DataFrame(
        {"sequence": strings.astype(object)}, index=precursor_df.index
    )
    if predict_rt:
        rt_column = library_rt_column(precursor_df)
        target_rt = precursor_df[rt_column].to_numpy(dtype=np.float32)
        mods = precursor_df["mods"].fillna("")
        decoys[rt_column] = decoy_rt(
            sequence,
            decoy_sequence,
            naa,
            mods.str.count("Oxidation@").to_numpy(dtype=np.uint8),
            mods.str.count("Acetyl@").to_numpy(dtype=np.uint8),
            target_rt,
        )
        logger.info(
            f"Median distance of the decoys to their target: {(decoys[rt_column] - target_rt).abs().median():.4g} of a "
            f"library retention time range of {np.nanmax(target_rt) - np.nanmin(target_rt):.4g}"
        )
    return decoys[keep]


def decoy_rows(target_df: pd.DataFrame, decoys: pd.DataFrame) -> pd.DataFrame:
    """Return the precursors of `decoys`, a table of `make_decoys`: the rows of their targets with its values.

    The m/z is that of the targets.
    """
    return target_df.loc[decoys.index].assign(decoy=1, **decoys)


def add_decoys(library: SpecLibBase, decoys: pd.DataFrame) -> None:
    """Add the precursors and the fragments of `decoys`, a table of `make_decoys`, to `library`, in place.

    A decoy has the fragment intensities of its target.
    """
    if decoys.empty:
        return
    decoy_library = copy.copy(library)
    # `calc_precursor_mz` needs the index 0, 1, ...
    decoy_df = decoy_rows(library.precursor_df, decoys).reset_index(drop=True)
    decoy_library._precursor_df = decoy_df
    decoy_library.calc_precursor_mz()
    decoy_library.remove_unused_fragments()
    decoy_library.calc_fragment_mz_df()

    library.append(decoy_library)
    library._precursor_df = library.precursor_df.sort_values(
        "elution_group_idx", ignore_index=True
    )
    library._precursor_df["precursor_idx"] = np.arange(len(library.precursor_df))
