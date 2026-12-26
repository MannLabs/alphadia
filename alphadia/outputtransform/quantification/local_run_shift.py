"""Correct run shifts of the precursor intensities that change within seconds of retention time.

The intensity drift correction divides the gradient into about ten parts per run for a small data set, so shifts within
seconds stay. Here the shift at an RT is the median deviation of the precursors around it.

A shift that is shorter than the window of the neighbours stays: its precursors vary between the runs, so they count less
than the unshifted neighbours in the same window.
"""

import logging

import numba as nb
import numpy as np
import pandas as pd

from alphadia.constants.keys import QuantificationLevelKey
from alphadia.outputtransform.quantification.intensity_drift_correction import (
    _rt_by_run,
)
from alphadia.outputtransform.quantification.quant_builder import get_run_columns

logger = logging.getLogger()

# neighbours are the reference precursors within this number of peak widths (FWHM)
HALF_WINDOW_FWHM = 4.0
# distance of the positions at which the shift is estimated, in peak widths; linear between them
GRID_STEP_FWHM = 1.0
MIN_RUNS = 3
MIN_REFERENCE_PRECURSORS = 2000
MIN_NEIGHBOURS = 5
# parts of the gradient in which the size of the real shifts is estimated
N_PARTS = 10
N_ROUNDS = 2
# added to the variance of a reference precursor over the runs, in log2 squared
VARIANCE_FLOOR = 0.02


@nb.njit(parallel=True)
def _neighbour_medians(rt, deviation, weight, half_window, at):
    """Weighted median deviation of the neighbours of each position, its squared standard error, and their number."""
    n = len(at)
    median, variance, count = np.zeros(n), np.zeros(n), np.zeros(n)
    for i in nb.prange(n):
        start = np.searchsorted(rt, at[i] - half_window)
        stop = np.searchsorted(rt, at[i] + half_window, side="right")
        values = deviation[start:stop]
        weights = weight[start:stop]
        count[i] = len(values)
        if len(values) < MIN_NEIGHBOURS:
            continue
        order = np.argsort(values)
        cumulative = np.cumsum(weights[order])
        middle = min(np.searchsorted(cumulative, cumulative[-1] / 2), len(values) - 1)
        median[i] = values[order[middle]]
        spread = 1.2533 * 1.4826 * np.median(np.abs(values - np.median(values)))
        variance[i] = spread**2 * (weights**2).sum() / weights.sum() ** 2
    return median, variance, count


def _correct(log_intensity: np.ndarray, rt: np.ndarray, fwhm: float) -> None:
    """Subtract the local shifts of each run (column) in place.

    Each shift is shrunken by the share of its variance that is not explained by its standard error, estimated in parts
    of the gradient. Where the runs have no real local shifts, nothing is corrected.
    """
    n_runs = log_intensity.shape[1]
    n_quantified = np.isfinite(log_intensity).sum(axis=1)
    min_runs = n_runs
    while (n_quantified >= min_runs).sum() < MIN_REFERENCE_PRECURSORS and min_runs > 2:  # noqa: PLR2004
        min_runs -= 1
    is_reference = n_quantified >= min_runs
    for _ in range(N_ROUNDS):
        with np.errstate(all="ignore"):
            deviation = log_intensity - np.nanmean(log_intensity, axis=1, keepdims=True)
            weight = 1 / (np.nanvar(deviation, axis=1, ddof=1) + VARIANCE_FLOOR)
        for run in range(n_runs):
            has_value = np.isfinite(log_intensity[:, run]) & np.isfinite(rt[:, run])
            rows = np.flatnonzero(has_value)
            reference = np.flatnonzero(is_reference & has_value)
            if len(reference) < MIN_NEIGHBOURS:
                continue
            reference = reference[np.argsort(rt[reference, run], kind="stable")]
            position = rt[rows, run]
            grid = np.arange(
                position.min(),
                position.max() + GRID_STEP_FWHM * fwhm,
                GRID_STEP_FWHM * fwhm,
            )
            grid_shift, grid_variance, count = _neighbour_medians(
                rt[reference, run],
                deviation[reference, run],
                weight[reference],
                HALF_WINDOW_FWHM * fwhm,
                grid,
            )
            has_neighbours = count >= MIN_NEIGHBOURS
            if not has_neighbours.any():
                continue
            shift = np.interp(
                position, grid[has_neighbours], grid_shift[has_neighbours]
            )
            variance = np.interp(
                position, grid[has_neighbours], grid_variance[has_neighbours]
            )
            is_known = has_neighbours[np.searchsorted(grid, position)]
            part = np.empty(len(rows), dtype=np.int64)
            order = np.argsort(rt[rows, run], kind="stable")
            part[order] = np.arange(len(rows)) * N_PARTS // len(rows)
            real_variance = np.zeros(N_PARTS)
            for p in range(N_PARTS):
                in_part = is_known & (part == p)
                if in_part.any():
                    excess = np.mean(shift[in_part] ** 2 - variance[in_part])
                    real_variance[p] = max(0.0, excess)
            total = real_variance[part] + variance
            shrinkage = np.divide(
                real_variance[part], total, out=np.zeros(len(rows)), where=total > 0
            )
            correction = np.where(is_known, shrinkage * shift, 0.0)
            log_intensity[rows, run] -= correction - np.median(correction)


def correct_local_run_shifts(
    precursor_df: pd.DataFrame, psm_df: pd.DataFrame
) -> pd.DataFrame:
    """Return the precursor table without the local run shifts. Fewer than `MIN_RUNS` runs stay as they are."""
    run_columns = get_run_columns(precursor_df)
    if len(run_columns) < MIN_RUNS:
        return precursor_df
    key = QuantificationLevelKey.PRECURSOR
    rt = _rt_by_run(
        psm_df.drop_duplicates([key, "run"]), precursor_df[key].to_numpy(), run_columns
    ).T
    with np.errstate(all="ignore"):
        rt = np.where(np.isfinite(rt), rt, np.nanmean(rt, axis=1, keepdims=True))
        intensity = precursor_df[run_columns].to_numpy(dtype=float)
        log_intensity = np.log2(np.where(intensity > 0, intensity, np.nan))
    before = log_intensity.copy()
    _correct(log_intensity, rt, float(psm_df["fwhm_rt"].median()))
    logger.info(
        "Local run shift correction: standard deviation of the correction per run "
        f"{np.round(np.nanstd(log_intensity - before, axis=0), 3)} log2"
    )
    corrected = np.nan_to_num(2.0**log_intensity)
    return precursor_df.assign(**dict(zip(run_columns, corrected.T, strict=True)))
