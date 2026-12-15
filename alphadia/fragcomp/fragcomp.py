"""The fragment competition module contains functionality to maintain the exclusive assignment of signal to identifications.

The sweep itself lives in Rust (`alphadia_search_rs.FragmentCompetition`); what is
left here is the dataframe bookkeeping it needs.
"""

import logging
import warnings
from collections.abc import Callable

import numpy as np
import pandas as pd
from alphadia_search_rs import DIAData as DiaDataRust
from alphadia_search_rs import FragmentCompetition
from pandas.errors import SettingWithCopyWarning

from alphadia.constants.keys import CalibCols
from alphadia.fragcomp.utils import add_frag_start_stop_idx, candidate_hash

logger = logging.getLogger(__name__)

DEFAULT_RT_TOLERANCE_SECONDS = 3.0
DEFAULT_MASS_TOLERANCE_PPM = 15.0
# Near ties: a winner whose classifier probability is less than this many times that of a PSM it removes is removed as
# well, because the scores cannot decide which of the two is correct. 1.0 would keep every winner.
TIE_RATIO = 5.0


def compete_for_fragments(  # noqa: PLR0913 # too many arguments
    psm_df: pd.DataFrame,
    frag_df: pd.DataFrame,
    dia_data: DiaDataRust,
    rt_tol_seconds: float = DEFAULT_RT_TOLERANCE_SECONDS,
    mass_tol_ppm: float = DEFAULT_MASS_TOLERANCE_PPM,
    tie_ratio: float = 1.0,
    tie_group_of: Callable[[np.ndarray], np.ndarray] | None = None,
) -> pd.DataFrame:
    """Remove PSMs that share fragments with other PSMs.

    PSMs only compete against others in the same DIA window and within
    `rt_tol_seconds`, and the lower `proba` wins. Row order does not matter and is
    preserved.

    Parameters
    ----------
    psm_df: pd.DataFrame
        The PSM dataframe.

    frag_df: pd.DataFrame
        The fragment dataframe.

    dia_data: DiaDataRust
        The DIA data of the run. It gives the isolation windows.

    rt_tol_seconds: float
        The retention time tolerance in seconds.

    mass_tol_ppm: float
        The mass tolerance in ppm.

    tie_ratio: float
        A winner whose `proba` is less than this many times the `proba` of a PSM it removes is removed as well: the
        scores cannot decide such a near tie, so neither PSM is trustworthy. Values up to 1 keep every winner.

    tie_group_of: Callable[[np.ndarray], np.ndarray], optional
        Gives an integer group for each `precursor_idx`. Two PSMs of the same group are never a near tie, the better
        one stays. Use the peptide sequence as group, so that two localizations of a modification on one sequence
        do not remove each other. Without it every near tie removes both PSMs. Only called if `tie_ratio` is above 1.

    Returns
    -------
    pd.DataFrame
        The PSM dataframe, reduced to the PSMs that won their fragments.

    """
    # TODO: this method raises SettingWithCopyWarning. Resolve without increasing memory usage.

    warnings.simplefilter(action="ignore", category=(SettingWithCopyWarning))

    psm_df["_candidate_idx"] = candidate_hash(
        psm_df["precursor_idx"].values, psm_df["rank"].values
    )
    frag_df["_candidate_idx"] = candidate_hash(
        frag_df["precursor_idx"].values, frag_df["rank"].values
    )

    psm_df = add_frag_start_stop_idx(psm_df, frag_df)

    tie_group = (
        np.ascontiguousarray(
            tie_group_of(psm_df["precursor_idx"].to_numpy()), dtype=np.int64
        )
        if tie_group_of is not None and tie_ratio > 1
        else None
    )

    valid = FragmentCompetition(rt_tol_seconds, mass_tol_ppm, tie_ratio).compete(
        psm_df[CalibCols.MZ_OBSERVED].to_numpy(dtype=np.float32),
        psm_df["precursor_idx"].to_numpy(dtype=np.int64),
        psm_df["proba"].to_numpy(dtype=np.float64),
        psm_df[CalibCols.RT_OBSERVED].to_numpy(dtype=np.float32),
        psm_df["_frag_start_idx"].to_numpy(dtype=np.int64),
        psm_df["_frag_stop_idx"].to_numpy(dtype=np.int64),
        frag_df[CalibCols.MZ_OBSERVED].to_numpy(dtype=np.float32),
        dia_data,
        tie_group,
    )

    # these only exist to point the Rust sweep at each PSM's fragments
    psm_df.drop(columns=["_frag_start_idx", "_frag_stop_idx"], inplace=True)

    warnings.simplefilter(action="default", category=(SettingWithCopyWarning))
    return psm_df[valid]
