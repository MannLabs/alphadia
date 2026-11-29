"""Intensity drift correction of the precursor table along the retention time (RT) and the neutral precursor mass.

Converts the dataframes to the one-row-per-run matrices of
`alphadia_search_rs.PrecursorDriftCorrection`, which defines the correction and its thresholds.
"""

import logging

import numpy as np
import pandas as pd
from alphabase.constants.atom import MASS_PROTON
from alphadia_search_rs import PrecursorDriftCorrection

from alphadia.constants.keys import CalibCols, QuantificationLevelKey
from alphadia.outputtransform.quantification.quant_builder import get_run_columns

logger = logging.getLogger(__name__)

_RUN_COLUMN = "run"
_CHARGE_COLUMN = "charge"
_PRECURSOR_REQUIRED_PSM_COLUMNS = [
    QuantificationLevelKey.PRECURSOR,
    _RUN_COLUMN,
    CalibCols.RT_OBSERVED,
    CalibCols.MZ_LIBRARY,
    _CHARGE_COLUMN,
]
# fields of the summary returned by PrecursorDriftCorrection.correct
_SUMMARY_CORRECTED = "corrected"
_SUMMARY_MAX_ABS_CORRECTION = "max_abs_correction"
_SUMMARY_N_MASS_BINS = "n_mass_bins"
_SUMMARY_REFERENCE_RUNS = "reference_runs"

# a single run has nothing to be corrected against, so it is not worth a warning
_MIN_RUNS_TO_WARN = 2


def _validate_psm_columns(psm_df: pd.DataFrame) -> None:
    """Raise a ValueError if `psm_df` lacks one of the required psm columns."""
    missing_columns = set(_PRECURSOR_REQUIRED_PSM_COLUMNS) - set(psm_df.columns)
    if missing_columns:
        raise ValueError(
            f"Intensity drift correction needs the psm columns {sorted(missing_columns)}"
        )


def correct_precursor_intensity_drift(
    precursor_df: pd.DataFrame, psm_df: pd.DataFrame
) -> pd.DataFrame:
    """Return `precursor_df` with the RT and neutral precursor mass dependent intensity drift of every run column removed.

    Parameters
    ----------
    precursor_df : pd.DataFrame
        Linear precursor intensities, one row per precursor, with mod_seq_charge_hash, the other
        quantification level columns and one column per run. 0 or NaN marks a missing value.
    psm_df : pd.DataFrame
        PSM table with mod_seq_charge_hash, run, rt_observed, mz_library and charge. Of several
        psms of a precursor in a run, the first is used.

    Returns
    -------
    pd.DataFrame
        Copy of precursor_df with corrected float64 run columns. The inputs are not changed.

    Raises
    ------
    ValueError
        If `psm_df` lacks one of the required columns.
    """
    _validate_psm_columns(psm_df)
    run_columns = get_run_columns(precursor_df)
    precursor_keys = precursor_df[QuantificationLevelKey.PRECURSOR].to_numpy()
    intensity_matrix = _runs_as_rows(precursor_df[run_columns])
    # one psm per (precursor, run), so that the RT and the mass come from the same psm
    unique_psm_df = psm_df.drop_duplicates(
        [QuantificationLevelKey.PRECURSOR, _RUN_COLUMN]
    )

    # correct() overwrites intensity_matrix in place, the corrected values are read back from it
    summary = PrecursorDriftCorrection().correct(
        intensity_matrix,
        _rt_by_run(unique_psm_df, precursor_keys, run_columns),
        _neutral_precursor_mass(unique_psm_df, precursor_keys),
    )
    _log_summary(run_columns, summary)

    corrected_df = precursor_df.copy(deep=False)
    corrected_df[run_columns] = intensity_matrix.T
    return corrected_df


def _neutral_precursor_mass(
    psm_df: pd.DataFrame, precursor_keys: np.ndarray
) -> np.ndarray:
    """Neutral mass from the library m/z and the charge of every precursor key, NaN for a key without a psm."""
    first_psm_df = psm_df.drop_duplicates(QuantificationLevelKey.PRECURSOR)
    charge = first_psm_df[_CHARGE_COLUMN].to_numpy(np.float64)
    neutral_mass = (
        first_psm_df[CalibCols.MZ_LIBRARY].to_numpy(np.float64) - MASS_PROTON
    ) * charge
    mass_by_key = pd.Series(
        neutral_mass, index=first_psm_df[QuantificationLevelKey.PRECURSOR].to_numpy()
    )
    return np.ascontiguousarray(
        mass_by_key.reindex(precursor_keys).to_numpy(np.float64)
    )


def _runs_as_rows(df: pd.DataFrame) -> np.ndarray:
    """Return `df` as a C-contiguous float64 matrix of shape `(n_columns, n_rows)`."""
    return np.ascontiguousarray(df.to_numpy(dtype=np.float64).T)


def _rt_by_run(
    psm_df: pd.DataFrame, precursor_keys: np.ndarray, run_columns: list[str]
) -> np.ndarray:
    """Observed RT of shape `(n_runs, len(precursor_keys))`, NaN where the run has no psm of the precursor."""
    rt = np.full((len(run_columns), len(precursor_keys)), np.nan, dtype=np.float64)
    psm_run_codes = pd.Index(run_columns).get_indexer(psm_df[_RUN_COLUMN])
    psm_key_codes = pd.Index(precursor_keys).get_indexer(
        psm_df[QuantificationLevelKey.PRECURSOR].to_numpy()
    )
    # psms of runs or precursors outside the intensity table have no cell
    found_mask = (psm_run_codes >= 0) & (psm_key_codes >= 0)
    rt[psm_run_codes[found_mask], psm_key_codes[found_mask]] = psm_df[
        CalibCols.RT_OBSERVED
    ].to_numpy(np.float64)[found_mask]
    return rt


def _log_summary(run_columns: list[str], summary: dict[str, np.ndarray]) -> None:
    """Log how many runs were corrected, and warn about the runs left uncorrected."""
    corrected_mask = summary[_SUMMARY_CORRECTED]
    max_abs_correction = summary[_SUMMARY_MAX_ABS_CORRECTION]
    reference = (
        f", reference: precursors quantified in at least {summary[_SUMMARY_REFERENCE_RUNS]} of {len(run_columns)} runs"
        if summary[_SUMMARY_REFERENCE_RUNS] > 0
        else ""
    )
    logger.info(
        f"Corrected the RT and precursor mass dependent intensity drift of {corrected_mask.sum()} of "
        f"{len(run_columns)} runs in {summary[_SUMMARY_N_MASS_BINS]} mass bins{reference}, "
        f"largest correction {max_abs_correction.max(initial=0.0):.3f} log2"
    )
    uncorrected_runs = [
        run
        for run, is_run_corrected in zip(run_columns, corrected_mask, strict=True)
        if not is_run_corrected
    ]
    if uncorrected_runs and len(run_columns) >= _MIN_RUNS_TO_WARN:
        logger.warning(
            f"The RT and precursor mass dependent intensity drift of {len(uncorrected_runs)} runs is not corrected, "
            f"too few precursors shared with the other runs: {', '.join(uncorrected_runs)}"
        )
    for run, is_run_corrected, run_max_abs_correction in zip(
        run_columns, corrected_mask, max_abs_correction, strict=True
    ):
        if is_run_corrected:
            logger.debug(
                f"Run {run}: largest correction {run_max_abs_correction:.3f} log2"
            )
