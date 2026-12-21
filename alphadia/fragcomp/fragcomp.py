"""The fragment competition module contains functionality to maintain the exclusive assignment of signal to identifications.

The sweep itself lives in Rust (`alphadia_search_rs.FragmentCompetition`); what is
left here is the dataframe bookkeeping it needs.
"""

import logging
import warnings

import numpy as np
import pandas as pd
from alphadia_search_rs import DIAData as DiaDataRust
from alphadia_search_rs import FragmentCompetition
from pandas.errors import SettingWithCopyWarning

from alphadia.constants.keys import CalibCols
from alphadia.fragcomp.utils import add_frag_start_stop_idx, candidate_hash

logger = logging.getLogger(__name__)

# The apex RT of a PSM is the start of its apex cycle, so RT distances are whole cycles. 1.5 cycles reach the
# neighbouring cycle on every instrument; a fixed tolerance in seconds would reach a different number of cycles per
# method.
DEFAULT_RT_TOLERANCE_SECONDS = 0.0
DEFAULT_RT_TOLERANCE_CYCLES = 1.5
# Where a peak spans many cycles (4 on a Lumos), candidates of the same peak have apexes further apart than one cycle.
# The workflow therefore passes this many calibrated FWHM as `rt_tol_seconds`; 1.5 cycles remain the minimum.
RT_TOLERANCE_FWHM = 1.0
DEFAULT_MASS_TOLERANCE_PPM = 15.0


def compete_for_fragments(
    psm_df: pd.DataFrame,
    frag_df: pd.DataFrame,
    dia_data: DiaDataRust,
    rt_tol_seconds: float = DEFAULT_RT_TOLERANCE_SECONDS,
    rt_tol_cycles: float = DEFAULT_RT_TOLERANCE_CYCLES,
    mass_tol_ppm: float = DEFAULT_MASS_TOLERANCE_PPM,
) -> pd.DataFrame:
    """Remove PSMs that share fragments with other PSMs.

    Two PSMs compete if one DIA window holds both, from the monoisotopic peak to the second
    isotope, and if their retention times are closer than `rt_tol_seconds` or `rt_tol_cycles`
    DIA cycles, whichever is longer. The lower `proba` wins. Row order does not matter and is
    preserved.

    Parameters
    ----------
    psm_df: pd.DataFrame
        The PSM dataframe. It needs the precursor charge.

    frag_df: pd.DataFrame
        The fragment dataframe.

    dia_data: DiaDataRust
        The DIA data of the run. It gives the isolation windows and the cycle time.

    rt_tol_seconds: float
        The retention time tolerance in seconds.

    rt_tol_cycles: float
        The retention time tolerance in DIA cycles.

    mass_tol_ppm: float
        The mass tolerance in ppm.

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

    valid = FragmentCompetition(rt_tol_seconds, rt_tol_cycles, mass_tol_ppm).compete(
        psm_df[CalibCols.MZ_OBSERVED].to_numpy(dtype=np.float32),
        psm_df["charge"].to_numpy(dtype=np.uint8),
        psm_df["precursor_idx"].to_numpy(dtype=np.int64),
        psm_df["proba"].to_numpy(dtype=np.float64),
        psm_df[CalibCols.RT_OBSERVED].to_numpy(dtype=np.float32),
        psm_df["_frag_start_idx"].to_numpy(dtype=np.int64),
        psm_df["_frag_stop_idx"].to_numpy(dtype=np.int64),
        frag_df[CalibCols.MZ_OBSERVED].to_numpy(dtype=np.float32),
        dia_data,
    )

    # these only exist to point the Rust sweep at each PSM's fragments
    psm_df.drop(columns=["_frag_start_idx", "_frag_stop_idx"], inplace=True)

    warnings.simplefilter(action="default", category=(SettingWithCopyWarning))
    return psm_df[valid]
