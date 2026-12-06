"""Utility methods for fragment competition."""

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def add_frag_start_stop_idx(
    psm_df: pd.DataFrame, frag_df: pd.DataFrame
) -> pd.DataFrame:
    """The fragment dataframe is indexed by the precursor index.

    This function adds the start and stop indices of the fragments to the PSM dataframe.

    Parameters
    ----------
    psm_df: pd.DataFrame
        The PSM dataframe.

    frag_df: pd.DataFrame
        The fragment dataframe.

    Returns
    -------
    pd.DataFrame
        The PSM dataframe with the start and stop indices of the fragments.

    """
    if "_frag_start_idx" in psm_df.columns and "_frag_stop_idx" in psm_df.columns:
        logger.warning(
            "Fragment start and stop indices already present in PSM dataframe. Skipping."
        )
        return psm_df

    frag_df["frag_idx"] = np.arange(len(frag_df))

    # The fragments of a candidate are usually one contiguous block, so the groupby runs on the blocks, not the rows.
    frag_candidates = frag_df["_candidate_idx"].to_numpy()
    is_block_start = np.ones(len(frag_candidates), dtype=bool)
    is_block_start[1:] = frag_candidates[1:] != frag_candidates[:-1]
    block_start = np.flatnonzero(is_block_start)
    block_stop = np.append(block_start[1:], len(frag_candidates))
    block_candidates = frag_candidates[block_start]
    order = np.argsort(block_candidates, kind="stable")
    index_candidates = block_candidates[order]
    frag_start_idx, frag_stop_idx = block_start[order], block_stop[order]
    if (index_candidates[1:] == index_candidates[:-1]).any():
        # a candidate with several blocks spans from its first to its last fragment
        index_df = (
            pd.DataFrame(
                {
                    "_candidate_idx": index_candidates,
                    "_frag_start_idx": frag_start_idx,
                    "_frag_stop_idx": frag_stop_idx,
                }
            )
            .groupby("_candidate_idx", sort=True)
            .agg({"_frag_start_idx": "min", "_frag_stop_idx": "max"})
        )
        index_candidates = index_df.index.to_numpy()
        frag_start_idx = index_df["_frag_start_idx"].to_numpy()
        frag_stop_idx = index_df["_frag_stop_idx"].to_numpy()

    # an inner merge on the candidate: keeps the PSM order and drops the PSMs without fragments
    psm_candidates = psm_df["_candidate_idx"].to_numpy()
    position = np.searchsorted(index_candidates, psm_candidates)
    position[position == len(index_candidates)] = 0
    has_fragments = (
        index_candidates[position] == psm_candidates
        if len(index_candidates)
        else np.zeros(len(psm_candidates), dtype=bool)
    )
    position = position[has_fragments]

    psm_df = psm_df[has_fragments].reset_index(drop=True)
    psm_df["_frag_start_idx"] = frag_start_idx[position]
    psm_df["_frag_stop_idx"] = frag_stop_idx[position]
    return psm_df


def candidate_hash(precursor_idx: np.ndarray, rank: np.ndarray) -> np.ndarray:
    """Create a 64 bit hash (np.ndarray[np.uint64]) from precursor_idx and rank.

    The precursor_idx is the lower 32 bits.
    The rank is the next 8 bits.

    Note: the explicit casting is important to ensure it returns a 64-bit integer.
    """
    return (precursor_idx.astype(np.int64) + (rank.astype(np.int64) << 32)).astype(
        np.uint64
    )
