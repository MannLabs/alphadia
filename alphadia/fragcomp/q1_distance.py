"""Fragment competition between candidates that are close in precursor m/z, for overlapping isolation windows.

`alphadia.fragcomp.fragcomp.compete_for_fragments` lets the candidates of one isolation window compete. With overlapping
windows a precursor lies in several of them, and the window it is assigned to is arbitrary. In a Sciex ZT Scan run
every Q1 step is its own window of about 2.8 Th, 0.6 Th from the next one. Here the competitors of a candidate are
therefore all candidates within a precursor m/z distance, whatever window they were assigned to.
"""

import logging

import numba
import numpy as np
import pandas as pd

from alphadia.constants.keys import CalibCols
from alphadia.fragcomp.utils import add_frag_start_stop_idx, candidate_hash

logger = logging.getLogger(__name__)

# Number of fragment m/z two candidates need to have in common to compete, as in the Rust sweep.
MIN_SHARED_FRAGMENTS = 3


@numba.njit(cache=True)
def _sweep(  # noqa: PLR0913 # too many arguments
    order: np.ndarray,
    precursor_mz: np.ndarray,
    rt: np.ndarray,
    frag_start_idx: np.ndarray,
    frag_stop_idx: np.ndarray,
    fragment_mz: np.ndarray,
    q1_distance: float,
    rt_tol_seconds: float,
    mass_tol_ppm: float,
    min_shared_fragments: int,
) -> np.ndarray:
    """Return which candidates keep their fragments.

    The candidates are sorted by precursor m/z and `order` holds their indices, best first. Going through `order`, a
    candidate that is still valid removes every worse candidate within `q1_distance` and `rt_tol_seconds` that has at
    least `min_shared_fragments` fragment m/z in common with it.
    """
    n = len(precursor_mz)
    valid = np.ones(n, np.bool_)
    rank = np.empty(n, np.int64)
    for r in range(n):
        rank[order[r]] = r
    for r in range(n):
        i = order[r]
        if not valid[i]:
            continue
        for direction in (-1, 1):
            j = i + direction
            while 0 <= j < n and abs(precursor_mz[j] - precursor_mz[i]) <= q1_distance:
                if valid[j] and rank[j] > r and abs(rt[i] - rt[j]) < rt_tol_seconds:
                    n_shared = 0
                    for a in range(frag_start_idx[i], frag_stop_idx[i]):
                        for b in range(frag_start_idx[j], frag_stop_idx[j]):
                            if (
                                abs(fragment_mz[a] - fragment_mz[b])
                                / fragment_mz[a]
                                * 1e6
                                < mass_tol_ppm
                            ):
                                n_shared += 1
                    if n_shared >= min_shared_fragments:
                        valid[j] = False
                j += direction
    return valid


def compete_for_fragments_by_q1_distance(
    psm_df: pd.DataFrame,
    frag_df: pd.DataFrame,
    q1_distance: float,
    rt_tol_seconds: float,
    mass_tol_ppm: float,
) -> pd.DataFrame:
    """Remove PSMs that share fragments with a better PSM close in precursor m/z and retention time.

    Parameters
    ----------
    psm_df
        The PSM dataframe with the columns `precursor_idx`, `rank`, `proba`, `mz_observed` and `rt_observed`.
    frag_df
        The fragment dataframe with the columns `precursor_idx`, `rank` and `mz_observed`.
    q1_distance
        Largest precursor m/z distance in Th at which two PSMs compete.
    rt_tol_seconds
        The retention time tolerance in seconds.
    mass_tol_ppm
        The fragment m/z tolerance in ppm.

    Returns
    -------
    pd.DataFrame
        The PSM dataframe, reduced to the PSMs that won their fragments. Row order is preserved.
    """
    psm_df = psm_df.copy()
    psm_df["_candidate_idx"] = candidate_hash(
        psm_df["precursor_idx"].to_numpy(), psm_df["rank"].to_numpy()
    )
    frag_df["_candidate_idx"] = candidate_hash(
        frag_df["precursor_idx"].to_numpy(), frag_df["rank"].to_numpy()
    )
    psm_df = add_frag_start_stop_idx(psm_df, frag_df).reset_index(drop=True)

    by_mz = np.argsort(
        psm_df[CalibCols.MZ_OBSERVED].to_numpy(dtype=np.float64), kind="stable"
    )
    # best first: lowest decoy probability, ties broken by the precursor index
    best_first = np.lexsort(
        (
            psm_df["precursor_idx"].to_numpy()[by_mz],
            psm_df["proba"].to_numpy()[by_mz],
        )
    ).astype(np.int64)
    valid_by_mz = _sweep(
        best_first,
        psm_df[CalibCols.MZ_OBSERVED].to_numpy(dtype=np.float64)[by_mz],
        psm_df[CalibCols.RT_OBSERVED].to_numpy(dtype=np.float32)[by_mz],
        psm_df["_frag_start_idx"].to_numpy(dtype=np.int64)[by_mz],
        psm_df["_frag_stop_idx"].to_numpy(dtype=np.int64)[by_mz],
        frag_df[CalibCols.MZ_OBSERVED].to_numpy(dtype=np.float32),
        q1_distance,
        rt_tol_seconds,
        mass_tol_ppm,
        MIN_SHARED_FRAGMENTS,
    )
    valid = np.empty(len(by_mz), dtype=np.bool_)
    valid[by_mz] = valid_by_mz

    return psm_df.drop(columns=["_frag_start_idx", "_frag_stop_idx"])[valid]
