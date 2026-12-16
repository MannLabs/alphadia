"""Sciex ZT Scan (scanning quadrupole DIA) raw data, read from the de-summed HDF of `alpharaw.sciex_ztscan`.

In a ZT Scan run the quadrupole moves continuously. The de-summed file holds, per cycle and per Q1 step (about 0.6 Th),
the ions of that step alone as a profile spectrum; one spectrum is one Q1 step of one cycle. To the search this is a
DIA run with one isolation window per Q1 step. Three things are measured on every run when it is read, none of them
with identifications:

- **Q1 calibration** (`calibrate_q1`): the file labels a step with its step width, but a step transmits about 2.8 Th,
  and the transmission is not centred on the labelled position. Where and how wide a step transmits is measured from
  the unfragmented precursor peaks in the MS2 spectra, and the isolation window of every step is set to the
  half-maximum range of the transmission profile (1 FWHM). A precursor is then read from every step that transmits it.
- **TOF peak width** (`measure_tof_peak_fwhm_ppm`): the FWHM of a fragment peak in ppm, used as fragment extraction
  window (`ztscan.ms2_tolerance_fwhm_factor`).
- **Q1 step**: the distance between neighbouring Q1 positions, the unit of the Q1 distance in fragment competition
  (`ztscan.fragment_competition_q1_steps`).
"""

import logging
import time

import h5py
import numpy as np
import pandas as pd

from alphadia.exceptions import NotValidDiaDataError
from alphadia.raw_data.alpharaw_wrapper import ALPHARAW_HDF_GROUP, AlphaRaw

logger = logging.getLogger()

# Dataset that only a de-summed ZT Scan file holds: the ions per Q1 step.
ZTSCAN_ION_COUNT_DATASET = f"{ALPHARAW_HDF_GROUP}/peak_df/ion_count"

# --- Q1 calibration ---
# Q1 positions used: `_N_BLOCKS` blocks of consecutive steps, spread over the Q1 range. A block has at least `_BLOCK`
# steps and is long enough to leave `_BLOCK_MZ_RANGE_TH` of m/z between the ranges at its two ends.
_N_BLOCKS = 24
_BLOCK = 26
_BLOCK_MZ_RANGE_TH = 5.6
# Range either side of a peak's m/z that must lie inside its block of Q1 positions: at least this many Th and this many
# Q1 steps. Methods differ in step and transmission width (0.6 Th steps with a 3 Th profile, 1.4 Th steps with a 7 Th
# profile), so every range below is derived from the run and none is a fixed number of Th.
_MIN_RANGE_TH = 5.0
_RANGE_STEPS = 8
# The profile of a peak is taken within this many rough FWHM of the centre (the base of a profile is about 1.5 FWHM wide).
_HALF_RANGE_FWHM = 0.85
# The pooled profile beyond this many FWHM from the centre is baseline: chance signal at the m/z of the peak.
_BASELINE_FROM_FWHM = 1.13
# For the rough profile, before the FWHM is known, the outer part of the range from this share on is baseline.
_ROUGH_BASELINE_FROM = 0.78
# Peaks whose centre is further than this many robust standard deviations from the calibration curve are left out
# and the curve is fitted again: a peak that overlaps with another ion at its m/z has its centre pulled away.
_OUTLIER_SD = 3.0
# A peak needs this many ions in total: the first value that gives enough peaks is taken. No step may hold more than
# `_MAX_IONS_PER_STEP`, because above that the vendor's count ceiling distorts the de-summed profile.
_MIN_IONS_LADDER = (150, 75, 40)
_MAX_IONS_PER_STEP = 150
# Every n-th cycle is used.
_CYCLE_STEP = 4
# A run with little signal (5 ng without Zeno pulsing: 107 peaks of 40 ions in the sampling above, which reads about
# 6% of the run) is read again in full: blocks side by side over the whole Q1 range, every cycle, and weaker peaks.
# On that run this gives 4,782 peaks of at least 20 ions and the transmission width of the method (2.55 Th).
_DENSE_CYCLE_STEP = 1
_DENSE_MIN_IONS_LADDER = (40, 20)
# LOESS: share of the points in each local fit.
_LOESS_SPAN = 0.3
# Th, bin width of the pooled transmission profile.
_PROFILE_BIN = 0.1
# Peaks needed for a calibration: a LOESS over the Q1 range and a pooled profile.
MIN_PEAKS_FOR_Q1_CALIBRATION = 2000

# --- TOF peak width ---
# Spectra the width is measured on, as `_FWHM_N_RUNS` runs of consecutive cycles of one Q1 position.
_FWHM_N_SPECTRA = 6000
_FWHM_N_RUNS = 60
_FWHM_MIN_SAMPLES_PER_SPECTRUM = 50
# Edges of the ion-count classes the peaks are pooled in. Below the first edge a peak is too close to noise.
_FWHM_ION_CLASSES = np.array([30.0, 100.0, 300.0, 1000.0, np.inf])
# The peak width is reported at this m/z (it scales with 1 / sqrt(m/z) in ppm).
_FWHM_REFERENCE_MZ = 500.0
_FWHM_MIN_SAMPLES_PER_PEAK = 2
# Peaks needed for the pooled profile.
_FWHM_MIN_PEAKS = 200
# FWHM and interquartile range of a Gaussian in units of its standard deviation.
_FWHM_PER_SIGMA = 2.355
_IQR_PER_SIGMA = 1.349
# Neighbouring samples belong to one peak when they are at most this many TOF sampling steps apart.
_FWHM_MAX_GAP_STEPS = 1.6
# A run with little signal has too few such peaks in that sample (5 ng without Zeno pulsing: its spectra hold fewer
# than `_FWHM_MIN_SAMPLES_PER_SPECTRUM` samples). It is read again over up to `_FWHM_DENSE_N_SPECTRA` spectra of any
# size, with the ion classes below, before the instrument spec is taken. Measured on 5 ng HEK without Zeno pulsing
# (840,000 spectra, 20 s): 1,141 peaks of 100 to 300 ions, 16.6 ppm; the 250 ng run of that method reads 19.1 ppm in
# the same class and 14.7 ppm in the class it is measured on (300 to 1000 ions). So the width of a weak run comes out
# up to a quarter too wide, against the 30.7 ppm of the instrument spec that was taken before. Peaks of 10 to 30
# ions read 22 to 23 ppm in every run and are not used.
_FWHM_DENSE_N_SPECTRA = 2_000_000
_FWHM_DENSE_ION_CLASSES = np.array([30.0, 100.0, 300.0, 1000.0, np.inf])

# --- fragment mass offset of the run, measured before the search ---
# Reference ions (name, m/z, m/z of the precursor that has to be transmitted or None for every spectrum). The y1 ions
# of lysine and arginine are in almost every MS2 spectrum of a tryptic digest. The polysiloxanes [(CH3)2SiO]n + H+
# are ambient background ions, present in blanks as well; in MS2 they are read in the spectra of the Q1 steps that
# transmit them: the precursor that survives fragmentation (n = 5, 6) and its fragment after the loss of CH4
# (n = 5, 6, 7), which is the stronger of the two. Five of them, measured on a HeLa run, a HEK run and a blank: the
# surviving precursors of n = 7 to 9 hold too few ions, and their strongest neighbour is another species.
MASS_REFERENCE_IONS = (
    ("y1 K", 147.11280, None),
    ("y1 R", 175.11895, None),
    ("siloxane n=5", 371.10124, 371.10124),
    ("siloxane n=6", 445.12003, 445.12003),
    ("siloxane n=5 - CH4", 355.06994, 371.10124),
    ("siloxane n=6 - CH4", 429.08873, 445.12003),
    ("siloxane n=7 - CH4", 503.10752, 519.13882),
)
# ppm, range around a reference ion that is searched and the bin width of the histogram its peak is found in.
_MASS_RANGE_PPM = 150.0
_MASS_BIN_PPM = 2.5
# Spectra read per reference ion: for an ion of every spectrum as runs of consecutive cycles spread over the Q1
# range, for a transmitted precursor every `_MASS_CYCLE_STEP`-th cycle of its Q1 steps.
_MASS_N_SPECTRA = 12000
_MASS_N_RUNS = 60
_MASS_CYCLE_STEP = 2
# A reference ion counts when its peak holds this many ions above the flat level and stands this many times above it.
_MASS_MIN_IONS = 300.0
_MASS_MIN_PROMINENCE = 5.0
# Reference ions agree when they lie within this distance of their median (the offset of a TOF changes smoothly with
# m/z; an ion further away is an interfering species), and at least this many have to agree for an offset.
_MASS_MAX_SPREAD_PPM = 25.0
_MASS_MIN_AGREEING = 3


def is_ztscan_hdf(hdf_path: str) -> bool:
    """Return whether an HDF file is a de-summed ZT Scan run."""
    with h5py.File(hdf_path, "r") as hdf:
        return ZTSCAN_ION_COUNT_DATASET in hdf


def _loess(
    x: np.ndarray, y: np.ndarray, x_eval: np.ndarray, span: float = _LOESS_SPAN
) -> np.ndarray:
    """Local linear regression with tricube weights on the `span` share of the points nearest to each `x_eval`."""
    order = np.argsort(x)
    x, y = x[order], y[order]
    k = max(int(span * len(x)), 10)
    out = np.empty(len(x_eval))
    for i, x0 in enumerate(x_eval):
        j = np.searchsorted(x, x0)
        a = max(0, min(j - k // 2, len(x) - k))
        xs, ys = x[a : a + k], y[a : a + k]
        d = np.abs(xs - x0)
        w = (1 - (d / max(d.max(), 1e-9)) ** 3) ** 3
        sw = w.sum()
        mx = (w * xs).sum() / sw
        my = (w * ys).sum() / sw
        var = (w * (xs - mx) ** 2).sum()
        slope = (w * (xs - mx) * (ys - my)).sum() / var if var > 0 else 0.0
        out[i] = my + slope * (x0 - mx)
    return out


def _half_max_edges(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Interpolated positions where the profile `y(x)` crosses half its maximum, left and right of the maximum."""
    half = y.max() / 2
    i = int(np.argmax(y))
    left_idx = i
    while left_idx > 0 and y[left_idx - 1] >= half:
        left_idx -= 1
    right_idx = i
    while right_idx < len(y) - 1 and y[right_idx + 1] >= half:
        right_idx += 1
    if left_idx == 0 or right_idx == len(y) - 1:
        raise NotValidDiaDataError(
            "The Q1 transmission profile does not fall to half its maximum inside the measured range."
        )
    left = x[left_idx - 1] + (half - y[left_idx - 1]) / (
        y[left_idx] - y[left_idx - 1]
    ) * (x[left_idx] - x[left_idx - 1])
    right = x[right_idx] + (y[right_idx] - half) / (
        y[right_idx] - y[right_idx + 1]
    ) * (x[right_idx + 1] - x[right_idx])
    return float(left), float(right)


def _robust_sd(values: np.ndarray) -> float:
    """Standard deviation estimated from the median absolute deviation."""
    return float(1.4826 * np.median(np.abs(values - np.median(values))))


def _pooled_profile(
    relative_offsets: np.ndarray,
    shares: np.ndarray,
    max_offset: float,
    baseline_from: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Mean share of a peak's ions against its offset from the centre, in bins of `_PROFILE_BIN`, baseline removed.

    The baseline is the median of the profile from `baseline_from` outwards. Returns the bin centres and the profile.
    """
    inside = np.abs(relative_offsets) <= max_offset
    profile = (
        pd.DataFrame(
            {
                "bin": np.round(relative_offsets[inside] / _PROFILE_BIN).astype(int),
                "share": shares[inside],
            }
        )
        .groupby("bin")["share"]
        .mean()
    )
    x = profile.index.to_numpy() * _PROFILE_BIN
    y = profile.to_numpy()
    return x, np.clip(y - np.median(y[np.abs(x) >= baseline_from]), 0, None)


def block_length(step: float) -> int:
    """Number of consecutive Q1 steps in a block of the calibration for a run with this Q1 step."""
    offset_range = max(_MIN_RANGE_TH, _RANGE_STEPS * step)
    return max(_BLOCK, int(np.ceil((2 * offset_range + _BLOCK_MZ_RANGE_TH) / step)) + 1)


def calibrate_q1(  # noqa: PLR0915 # too many statements
    spectrum_df: pd.DataFrame,
    mz_values: np.ndarray,
    ion_counts: np.ndarray,
    positions: np.ndarray,
) -> dict:
    """Measure where and how wide a Q1 step transmits, from the unfragmented precursor peaks of the run.

    An MS2 peak whose own m/z lies in the Q1 range being scanned is an unfragmented precursor isotope peak. It appears
    in exactly the Q1 steps that transmit its m/z. For each such peak (one cycle, one TOF sample):

    1. The centre is the ion-weighted mean of (Q1 position of a step - m/z of the peak) over its steps. The centre
       against m/z is fitted by LOESS, which gives where the instrument transmits an m/z as a function of m/z.
    2. All profiles are shifted by their calibrated centre and pooled. The peaks sit anywhere between two steps, so the
       pooled profile is sampled far finer than the step. Its half-maximum crossings give the FWHM.
    3. A step at position p is read for a precursor of m/z m when p lies within the half-maximum range of the
       transmission profile of m.

    Parameters
    ----------
    spectrum_df
        MS2 spectra sorted by Q1 position, then cycle, holding every cycle for every position. Needs the columns
        `cycle`, `rt`, `peak_start_idx` and `peak_stop_idx`.
    mz_values, ion_counts
        Peak arrays the spectra point into.
    positions
        The Q1 positions, ascending.

    Returns
    -------
    dict
        `window_lower` and `window_upper` (per Q1 position, the offsets of its isolation window from the position),
        `centre` (per position), `fwhm`, `step`, `n_peaks`, `residual_sd` and the drift of the centre over the run
        (`drift_rt` in minutes, `drift` in Th).

    Raises
    ------
    NotValidDiaDataError
        If the run holds fewer than `MIN_PEAKS_FOR_Q1_CALIBRATION` usable peaks.
    """
    n_cycles = spectrum_df["cycle"].nunique()
    if len(spectrum_df) != len(positions) * n_cycles:
        raise NotValidDiaDataError(
            "The ZT Scan run does not hold every Q1 position in every cycle."
        )
    start = spectrum_df["peak_start_idx"].to_numpy()
    stop = spectrum_df["peak_stop_idx"].to_numpy()
    cycle_rt = spectrum_df["rt"].to_numpy()[:n_cycles]
    cycle_rank = pd.factorize(spectrum_df["cycle"].to_numpy()[:n_cycles], sort=True)[0]

    step = float(np.median(np.diff(positions)))
    offset_range = max(_MIN_RANGE_TH, _RANGE_STEPS * step)

    n_block = block_length(step)
    # blocks side by side: as many as fit without two of them reading the same m/z
    block_mz_range = (n_block - 1) * step - 2 * offset_range
    n_dense_blocks = max(
        _N_BLOCKS,
        int((len(positions) - n_block - 10) * step / block_mz_range) + 1,
    )

    error: NotValidDiaDataError | None = None
    for n_blocks, cycle_step, ladder in (
        (_N_BLOCKS, _CYCLE_STEP, _MIN_IONS_LADDER),
        (n_dense_blocks, _DENSE_CYCLE_STEP, _DENSE_MIN_IONS_LADDER),
    ):
        is_dense = cycle_step == _DENSE_CYCLE_STEP
        if is_dense:
            logger.info(
                f"ZT Scan: too few unfragmented precursor peaks in the standard sampling ({error}) - reading the "
                f"whole Q1 range in every cycle"
            )
        peaks = _precursor_peaks(
            start,
            stop,
            mz_values,
            ion_counts,
            positions,
            cycle_rank,
            n_cycles,
            n_block,
            offset_range,
            n_blocks,
            cycle_step,
            min(ladder),
        )
        if peaks is None:
            error = error or NotValidDiaDataError(
                "No unfragmented precursor peaks found to calibrate Q1 on."
            )
            continue
        mz_of_peak, cycle_of_peak, profiles, offsets = peaks
        rt_of_peak = cycle_rt[cycle_of_peak]
        ions_of_peak = profiles.sum(1)
        # Strong peaks first. A run with little signal (a single cell, a 0.25 ng injection) has too few of them, and
        # weaker peaks are taken: their profiles are noisier one by one, but the calibration pools thousands of them.
        for min_ions in ladder:
            is_strong = ions_of_peak >= min_ions
            try:
                calibration = _calibrate_on_peaks(
                    mz_of_peak[is_strong],
                    rt_of_peak[is_strong],
                    profiles[is_strong],
                    offsets[is_strong],
                    positions,
                    step,
                    offset_range,
                    min_ions,
                )
            except NotValidDiaDataError as e:
                error = e
            else:
                calibration["sampling"] = "dense" if is_dense else "standard"
                return calibration
    raise error


def _precursor_peaks(  # noqa: PLR0913 # too many arguments
    start: np.ndarray,
    stop: np.ndarray,
    mz_values: np.ndarray,
    ion_counts: np.ndarray,
    positions: np.ndarray,
    cycle_rank: np.ndarray,
    n_cycles: int,
    n_block: int,
    offset_range: float,
    n_blocks: int,
    cycle_step: int,
    min_ions: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Collect the unfragmented precursor peaks of `n_blocks` blocks of Q1 steps in every `cycle_step`-th cycle.

    A peak is one TOF sample of one cycle, taken over the Q1 steps of its block. Returns its m/z, its cycle (rank),
    its ions per Q1 step of the block and the Q1 position of these steps minus its m/z, or None without any peak.
    """
    peak_mz, peak_cycle, peak_offsets, peak_profiles = [], [], [], []
    for q0 in np.linspace(5, len(positions) - n_block - 5, n_blocks).astype(int):
        block_positions = positions[q0 : q0 + n_block]
        mz_lower, mz_upper = (
            block_positions[0] + offset_range,
            block_positions[-1] - offset_range,
        )
        cycles, steps, ions, mzs = [], [], [], []
        for j in range(n_block):
            first_row = (q0 + j) * n_cycles
            for c in range(0, n_cycles, cycle_step):
                a, e = start[first_row + c], stop[first_row + c]
                m = mz_values[a:e]
                i0 = np.searchsorted(m, mz_lower)
                i1 = np.searchsorted(m, mz_upper, side="right")
                if i1 > i0:
                    mzs.append(m[i0:i1])
                    ions.append(ion_counts[a + i0 : a + i1])
                    cycles.append(np.full(i1 - i0, cycle_rank[c], np.int64))
                    steps.append(np.full(i1 - i0, j, np.int16))
        if not mzs:
            continue
        m = np.concatenate(mzs)
        x = np.concatenate(ions).astype(np.float32)
        k = np.concatenate(cycles)
        j = np.concatenate(steps)
        # the spectra of a cycle share the TOF sampling grid, so a peak is one (cycle, m/z sample) across the steps
        key = k * (1 << 32) + m.astype(np.float32).view(np.uint32).astype(np.int64)
        unique_keys, inverse = np.unique(key, return_inverse=True)
        profiles = np.zeros((len(unique_keys), n_block), np.float32)
        np.add.at(profiles, (inverse, j), x)
        mz_of_peak = np.zeros(len(unique_keys))
        mz_of_peak[inverse] = m
        cycle_of_peak = np.zeros(len(unique_keys), np.int64)
        cycle_of_peak[inverse] = k
        keep = (profiles.sum(1) >= min_ions) & (profiles.max(1) <= _MAX_IONS_PER_STEP)
        peak_mz.append(mz_of_peak[keep])
        peak_cycle.append(cycle_of_peak[keep])
        peak_profiles.append(profiles[keep])
        peak_offsets.append(block_positions[None, :] - mz_of_peak[keep, None])

    if not peak_mz:
        return None
    return (
        np.concatenate(peak_mz),
        np.concatenate(peak_cycle),
        np.concatenate(peak_profiles),
        np.concatenate(peak_offsets),
    )


def _calibrate_on_peaks(  # noqa: PLR0913 # too many arguments
    mz_of_peak: np.ndarray,
    rt_of_peak: np.ndarray,
    profiles: np.ndarray,
    offsets: np.ndarray,
    positions: np.ndarray,
    step: float,
    offset_range: float,
    min_ions: float,
) -> dict:
    """Calibrate Q1 on the given peaks, see `calibrate_q1`.

    `profiles` holds the ions of every peak in the Q1 steps of its block and `offsets` the Q1 position of these steps
    minus the m/z of the peak.
    """
    if len(mz_of_peak) < MIN_PEAKS_FOR_Q1_CALIBRATION:
        raise NotValidDiaDataError(
            f"Only {len(mz_of_peak):,} unfragmented precursor peaks with at least {min_ions:g} ions: too few to "
            f"calibrate Q1 on this run (minimum {MIN_PEAKS_FOR_Q1_CALIBRATION:,}). Calibrate on a run of the same "
            "method with more signal by setting `ztscan.q1_calibration_from`."
        )
    profile_range = offset_range - 0.5

    # Rough pass: how wide is the transmission in this run? All peaks around their median centre, pooled.
    weights = profiles * (np.abs(offsets) <= offset_range)
    totals = np.maximum(weights.sum(1), 1)
    rough_centre = float(np.median((weights * offsets).sum(1) / totals))
    rough_x, rough_y = _pooled_profile(
        offsets - rough_centre,
        profiles / totals[:, None],
        profile_range,
        _ROUGH_BASELINE_FROM * profile_range,
    )
    # smoothed over one Q1 step: with few peaks a single bin of the rough profile can be the highest point
    n_smooth = max(1, int(round(step / _PROFILE_BIN)))
    rough_y = np.convolve(rough_y, np.ones(n_smooth) / n_smooth, mode="same")
    rough_left, rough_right = _half_max_edges(rough_x, rough_y)
    rough_fwhm = rough_right - rough_left
    rough_centre += 0.5 * (rough_left + rough_right)

    weights = profiles * (
        np.abs(offsets - rough_centre) <= _HALF_RANGE_FWHM * rough_fwhm
    )
    has_profile = weights.sum(1) >= 0.5 * min_ions
    mz_of_peak, rt_of_peak = mz_of_peak[has_profile], rt_of_peak[has_profile]
    profiles, offsets, weights = (
        profiles[has_profile],
        offsets[has_profile],
        weights[has_profile],
    )
    centre_of_peak = (weights * offsets).sum(1) / weights.sum(1)

    centre = _loess(mz_of_peak, centre_of_peak, positions)
    residual = centre_of_peak - np.interp(mz_of_peak, positions, centre)
    residual_sd = _robust_sd(residual)
    # A peak that shares its m/z with another ion has its centre pulled away from the curve. Such peaks are left out
    # and the curve is fitted again.
    is_consistent = np.abs(residual - np.median(residual)) <= _OUTLIER_SD * residual_sd
    n_outliers = int((~is_consistent).sum())
    mz_of_peak, rt_of_peak = mz_of_peak[is_consistent], rt_of_peak[is_consistent]
    profiles, offsets, weights = (
        profiles[is_consistent],
        offsets[is_consistent],
        weights[is_consistent],
    )
    centre_of_peak = centre_of_peak[is_consistent]
    if len(mz_of_peak) < MIN_PEAKS_FOR_Q1_CALIBRATION:
        raise NotValidDiaDataError(
            f"Only {len(mz_of_peak):,} unfragmented precursor peaks have a profile around the transmission centre: too "
            f"few to calibrate Q1 on this run (minimum {MIN_PEAKS_FOR_Q1_CALIBRATION:,}). Calibrate on a run of the "
            "same method with more signal by setting `ztscan.q1_calibration_from`."
        )
    centre = _loess(mz_of_peak, centre_of_peak, positions)
    calibrated_centre_of_peak = np.interp(mz_of_peak, positions, centre)
    residual = centre_of_peak - calibrated_centre_of_peak
    # The centre also drifts over the run. A window per Q1 position cannot follow that, so it is only reported.
    drift_rt = np.linspace(
        np.quantile(rt_of_peak, 0.01), np.quantile(rt_of_peak, 0.99), 25
    )
    drift = _loess(rt_of_peak, residual, drift_rt)

    profile_x, profile_y = _pooled_profile(
        offsets - calibrated_centre_of_peak[:, None],
        profiles / weights.sum(1)[:, None],
        profile_range,
        min(_BASELINE_FROM_FWHM * rough_fwhm, _ROUGH_BASELINE_FROM * profile_range),
    )
    left, right = _half_max_edges(profile_x, profile_y)

    return {
        "positions": np.asarray(positions, dtype=np.float64),
        "centre": centre,
        "window_lower": -centre - right,
        "window_upper": -centre - left,
        "left": left,
        "right": right,
        "fwhm": right - left,
        "step": step,
        "n_peaks": int(len(mz_of_peak)),
        "n_outliers": n_outliers,
        "min_ions": min_ions,
        "residual_sd": _robust_sd(residual),
        "drift_rt": drift_rt,
        "drift": drift,
        "profile_x": profile_x,
        "profile_y": profile_y,
    }


def measure_tof_peak_fwhm_ppm(
    spectrum_df: pd.DataFrame, mz_values: np.ndarray, ion_counts: np.ndarray
) -> tuple[float, int]:
    """Measure the FWHM of a TOF peak of the run in ppm at m/z `_FWHM_REFERENCE_MZ` from the pooled profile of its peaks.

    A peak is a run of neighbouring profile samples with a single local maximum. Every peak contributes its samples at
    their offset from its own ion-weighted centre, with a total weight of 1. The centres fall anywhere relative to the
    sampling lattice, so the pooled offsets sample the peak shape far finer than one peak does (a peak holds 2 to 4
    samples), and the width does not depend on how many peaks or samples a run offers. The width is
    `2.355 x IQR / 1.349` of the pooled offsets, the FWHM of a Gaussian with the same central half; it is the width as
    stored, including the sampling step, which is what an extraction window has to cover (simulated peaks of 8 to 26
    ppm on the 8.75 ppm lattice read 0 to 1.4 ppm above their true width).

    The peaks are pooled per class of their ion count (`_FWHM_ION_CLASSES`), and the narrowest class with at least
    `_FWHM_MIN_PEAKS` peaks is returned. Weak peaks pick up neighbouring ions in crowded spectra (30 to 100 ions:
    12.8 ppm with 1.0 Th Q1 windows, 21.6 ppm with 7.2 Th), and the strongest peaks are widened by the detector; both
    only widen a peak, so the narrowest class is the peak itself (12 to 14 ppm for one method at every load and
    gradient length, where the classes range from 12.6 to 20 ppm).

    The width of a TOF peak is constant in flight time, so in ppm it falls with the square root of m/z (ZenoTOF 8600,
    ZT Scan: 28 ppm below m/z 200, 12 ppm at m/z 800 to 1000). Every offset is therefore scaled to the reference m/z.

    Parameters
    ----------
    spectrum_df
        MS2 spectra sorted by Q1 position, then cycle, with the columns `peak_start_idx` and `peak_stop_idx`.
    mz_values, ion_counts
        Peak arrays the spectra point into.

    Returns
    -------
    tuple[float, int]
        The FWHM in ppm at the reference m/z and the number of peaks it was measured on.
    """
    start = spectrum_df["peak_start_idx"].to_numpy()
    stop = spectrum_df["peak_stop_idx"].to_numpy()
    run_length = _FWHM_N_SPECTRA // _FWHM_N_RUNS
    error: NotValidDiaDataError | None = None
    for n_runs, min_samples, ion_classes in (
        (_FWHM_N_RUNS, _FWHM_MIN_SAMPLES_PER_SPECTRUM, _FWHM_ION_CLASSES),
        (
            min(len(start), _FWHM_DENSE_N_SPECTRA) // run_length,
            _FWHM_MIN_SAMPLES_PER_PEAK,
            _FWHM_DENSE_ION_CLASSES,
        ),
    ):
        try:
            widths = [
                (width, n_peaks)
                for width, n_peaks in _tof_peak_widths(
                    start,
                    stop,
                    mz_values,
                    ion_counts,
                    n_runs,
                    run_length,
                    min_samples,
                    ion_classes,
                )
                if n_peaks >= _FWHM_MIN_PEAKS
            ]
        except NotValidDiaDataError as e:
            error = e
            continue
        if widths:
            return min(widths)
        error = NotValidDiaDataError(
            f"No ion class with {_FWHM_MIN_PEAKS} isolated TOF peaks, too few to measure the peak width on."
        )
    raise error


def _tof_peak_widths(  # noqa: PLR0913 # too many arguments
    start: np.ndarray,
    stop: np.ndarray,
    mz_values: np.ndarray,
    ion_counts: np.ndarray,
    n_runs: int,
    run_length: int,
    min_samples_per_spectrum: int,
    ion_classes: np.ndarray,
) -> list[tuple[float, int]]:
    """Return the pooled peak width (ppm at the reference m/z) and the number of peaks per ion-count class.

    The peaks are read from `n_runs` runs of `run_length` consecutive spectra, spread over the run; spectra with
    fewer than `min_samples_per_spectrum` samples are left out. A class without peaks has the width NaN.
    """
    spectra = []
    for s0 in np.linspace(0, len(start) - run_length - 1, n_runs).astype(int):
        for i in range(s0, s0 + run_length):
            if stop[i] - start[i] >= min_samples_per_spectrum:
                spectra.append(
                    (
                        mz_values[start[i] : stop[i]].astype(np.float64),
                        ion_counts[start[i] : stop[i]].astype(np.float64),
                    )
                )
    if not spectra:
        raise NotValidDiaDataError(
            "No MS2 spectrum with enough samples to measure the TOF peak width."
        )
    spectra = [(m[order], y[order]) for m, y in spectra for order in [np.argsort(m)]]
    sampling_step = _tof_sampling_step(spectra)

    n_classes = len(ion_classes) - 1
    offsets = [[] for _ in range(n_classes)]
    weights = [[] for _ in range(n_classes)]
    for m, y in spectra:
        cuts = np.flatnonzero(
            np.r_[
                True,
                np.diff(m) > _FWHM_MAX_GAP_STEPS * sampling_step * np.sqrt(m[1:]),
                True,
            ]
        )
        ions = np.add.reduceat(y, cuts[:-1])
        ion_class = np.searchsorted(ion_classes, ions, side="right") - 1
        is_peak = (
            (ion_class >= 0)
            & (ion_class < n_classes)
            & (np.diff(cuts) >= _FWHM_MIN_SAMPLES_PER_PEAK)
        )
        for i in np.flatnonzero(is_peak):
            yy, mm = y[cuts[i] : cuts[i + 1]], m[cuts[i] : cuts[i + 1]]
            if ((yy[1:-1] > yy[:-2]) & (yy[1:-1] >= yy[2:])).sum() > 1:
                continue  # two maxima: two peaks
            centre = (mm * yy).sum() / ions[i]
            offsets[ion_class[i]].append(
                (mm - centre) / centre * 1e6 * np.sqrt(centre / _FWHM_REFERENCE_MZ)
            )
            weights[ion_class[i]].append(yy / ions[i])

    return [
        (
            _pooled_width(np.concatenate(o), np.concatenate(w)) if o else float("nan"),
            len(o),
        )
        for o, w in zip(offsets, weights, strict=True)
    ]


def fwhm_ppm_from_resolution(resolution: float, at_mz: float) -> float:
    """Return the FWHM of a TOF peak in ppm at `_FWHM_REFERENCE_MZ` from a resolving power specified at one m/z.

    Resolving power R = m / FWHM gives the FWHM at the spec m/z as 1e6 / R ppm; the width is constant in flight time,
    so in ppm it scales with 1 / sqrt(m/z) (as in `measure_tof_peak_fwhm_ppm`). ZenoTOF 8600, 42,000 at m/z 829:
    23.8 ppm there, 30.7 ppm at m/z 500.
    """
    return float(1e6 / resolution * np.sqrt(at_mz / _FWHM_REFERENCE_MZ))


def measure_mass_offset_ppm(
    ms2_df: pd.DataFrame,
    mz_values: np.ndarray,
    ion_counts: np.ndarray,
    tof_peak_fwhm_ppm: float,
    reference_ions: tuple = MASS_REFERENCE_IONS,
) -> tuple[float | None, pd.DataFrame]:
    """Measure the offset of the fragment m/z scale of a run from ions of known mass, without identifications.

    The search starts with a fixed fragment window around the library m/z and calibrates the mass scale on what it
    identifies there. A run whose mass scale is off by more than that window is searched on the edge of its peaks:
    few precursors are found, and the offset the search reports is that of the edge (HeLa QC of 2026-12-15, ZenoTOF
    8600: fragments at -45 ppm, 18k instead of about 100k precursors, reported offset -2 ppm). This measurement does
    not depend on the window.

    For every reference ion all ions within `_MASS_RANGE_PPM` of its m/z are collected from a sample of the spectra
    that can hold it. Its offset is the ion-weighted centre of the strongest peak of that histogram, taken within one
    TOF peak width; unrelated ions spread evenly over the range. The reference ions have to agree: those further than
    `_MASS_MAX_SPREAD_PPM` from the median are dropped as interfering species (the strongest signal near y1 R of a
    5 ng run was an unrelated ion at -127 ppm), and fewer than `_MASS_MIN_AGREEING` agreeing ions give no offset.

    The offset of a TOF depends on m/z (same QC run: -27 ppm at m/z 147, -37 at 175, -45 for typical fragments), so
    the median over the reference ions only places the first window of the search; the calibration of the search then
    fits the dependence on m/z.

    Parameters
    ----------
    ms2_df
        MS2 spectra sorted by Q1 position, then cycle, with `peak_start_idx`, `peak_stop_idx`, `isolation_lower_mz`
        and `isolation_upper_mz` (the calibrated isolation windows).
    mz_values, ion_counts
        Peak arrays the spectra point into.
    tof_peak_fwhm_ppm
        FWHM of a TOF peak at `_FWHM_REFERENCE_MZ`, see `measure_tof_peak_fwhm_ppm`.
    reference_ions
        (name, m/z, m/z of the precursor that has to be transmitted or None) per ion.

    Returns
    -------
    tuple[float | None, pd.DataFrame]
        The offset in ppm (measured - true; None when the reference ions do not agree), and one row per reference ion
        with its offset, the ions in its peak, the flat level per bin and whether it was used.
    """
    start = ms2_df["peak_start_idx"].to_numpy()
    stop = ms2_df["peak_stop_idx"].to_numpy()
    lower = ms2_df["isolation_lower_mz"].to_numpy()
    upper = ms2_df["isolation_upper_mz"].to_numpy()
    run_length = max(_MASS_N_SPECTRA // _MASS_N_RUNS, 1)
    run_starts = np.linspace(
        0, max(len(start) - run_length - 1, 0), _MASS_N_RUNS
    ).astype(int)
    every_spectrum = np.unique(
        np.concatenate([np.arange(s, min(s + run_length, len(start))) for s in run_starts])
    )
    edges = np.arange(-_MASS_RANGE_PPM, _MASS_RANGE_PPM + _MASS_BIN_PPM, _MASS_BIN_PPM)
    centres = edges[:-1] + _MASS_BIN_PPM / 2

    # the spectra of every reference ion, then one pass over all of them: a spectrum is read once
    ions_of_spectrum: dict[int, list[int]] = {}
    n_spectra = []
    for k, (_, _, transmitted_mz) in enumerate(reference_ions):
        if transmitted_mz is None:
            spectra = every_spectrum
        else:
            spectra = np.flatnonzero((lower <= transmitted_mz) & (transmitted_mz <= upper))[
                ::_MASS_CYCLE_STEP
            ]
        n_spectra.append(len(spectra))
        for i in spectra:
            ions_of_spectrum.setdefault(int(i), []).append(k)
    collected = [([], []) for _ in reference_ions]
    for i in sorted(ions_of_spectrum):
        if stop[i] <= start[i]:
            continue
        spectrum_mz = mz_values[start[i] : stop[i]]
        spectrum_ions = ion_counts[start[i] : stop[i]]
        for k in ions_of_spectrum[i]:
            mz = reference_ions[k][1]
            near = np.abs(spectrum_mz - mz) < mz * _MASS_RANGE_PPM * 1e-6
            if near.any():
                collected[k][0].append((spectrum_mz[near].astype(np.float64) - mz) / mz * 1e6)
                collected[k][1].append(spectrum_ions[near].astype(np.float64))

    rows = []
    for k, (name, mz, _) in enumerate(reference_ions):
        deviations, weights = collected[k]
        row = {"ion": name, "mz": mz, "n_spectra": n_spectra[k], "offset_ppm": np.nan,
               "peak_ions": 0.0, "flat_ions_per_bin": 0.0, "used": False}  # fmt: skip
        if deviations:
            deviations, weights = np.concatenate(deviations), np.concatenate(weights)
            histogram = np.histogram(deviations, edges, weights=weights)[0]
            smoothed = np.convolve(histogram, np.ones(3), mode="same")
            peak = centres[int(np.argmax(smoothed))]
            # the width of a TOF peak is constant in flight time: in ppm it falls with the square root of m/z
            half_width = max(
                tof_peak_fwhm_ppm * np.sqrt(_FWHM_REFERENCE_MZ / mz) * 0.75, _MASS_BIN_PPM
            )
            in_peak = np.abs(deviations - peak) <= half_width
            flat = float(np.median(histogram[np.abs(centres - peak) > 2 * half_width]))
            n_bins = 2 * half_width / _MASS_BIN_PPM
            peak_ions = float(weights[in_peak].sum() - flat * n_bins)
            row |= {"peak_ions": peak_ions, "flat_ions_per_bin": flat}
            # a maximum at the end of the range is the flank of something outside it
            inside = abs(peak) + half_width < _MASS_RANGE_PPM
            if (
                inside
                and peak_ions >= _MASS_MIN_IONS
                and peak_ions >= _MASS_MIN_PROMINENCE * flat * n_bins
            ):
                row["offset_ppm"] = float(np.average(deviations[in_peak], weights=weights[in_peak]))
        rows.append(row)
    table = pd.DataFrame(rows)

    offsets = table["offset_ppm"].to_numpy()
    found = np.isfinite(offsets)
    if found.sum() < _MASS_MIN_AGREEING:
        return None, table
    agreeing = found & (np.abs(offsets - np.median(offsets[found])) <= _MASS_MAX_SPREAD_PPM)
    if agreeing.sum() < _MASS_MIN_AGREEING:
        return None, table
    table["used"] = agreeing
    return float(np.median(offsets[agreeing])), table


def _pooled_width(offsets: np.ndarray, weights: np.ndarray) -> float:
    """Return `2.355 x IQR / 1.349` of weighted offsets: the FWHM of a Gaussian with the same central half."""
    order = np.argsort(offsets)
    cumulative = np.cumsum(weights[order])
    lower, upper = np.interp([0.25, 0.75], cumulative / cumulative[-1], offsets[order])
    return float(_FWHM_PER_SIGMA * (upper - lower) / _IQR_PER_SIGMA)


def _tof_sampling_step(spectra: list[tuple[np.ndarray, np.ndarray]]) -> float:
    """Return the TOF sampling step of the spectra as m/z step / sqrt(m/z).

    Profile data hold samples only where there is signal, so most distances between stored samples span several
    steps. The step is the median of the smallest distances: those within 1.5 times the 0.5th percentile. A fixed
    percentile of all distances reads a multiple of the step on sparse spectra (the 10th percentile gave 2 steps on
    2 to 6 min gradients and 3 steps at 0.25 ng), which merges neighbouring peaks.
    """
    relative_steps = np.concatenate(
        [(np.diff(m) / np.sqrt(m[1:]))[np.diff(m) > 0] for m, _ in spectra]
    )
    smallest = np.percentile(relative_steps, 0.5)
    return float(np.median(relative_steps[relative_steps < 1.5 * smallest]))  # noqa: PLR2004


def _ms2_by_position(spectrum_df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Return the MS2 spectra sorted by Q1 position, then cycle, and the Q1 positions."""
    ms2_df = spectrum_df[spectrum_df["ms_level"] == 2].sort_values(  # noqa: PLR2004
        ["precursor_mz", "cycle"], kind="stable"
    )
    return ms2_df, np.sort(ms2_df["precursor_mz"].unique())


class SciexZTScan(AlphaRaw):
    """De-summed Sciex ZT Scan run with its Q1 calibration applied to the isolation windows."""

    def __init__(
        self,
        raw_file_path: str,
        q1_window: str | list[float] = "auto",
        q1_calibration_from: str | None = None,
        tof_resolution: list[float] | None = None,
    ):
        """Load and calibrate a de-summed ZT Scan run.

        Parameters
        ----------
        raw_file_path
            The de-summed HDF, as written by `alpharaw.sciex_ztscan.convert_wiff_to_desummed_hdf`.
        q1_window
            "auto" calibrates the isolation window of the Q1 steps on the run, see `calibrate_q1`.
            "lower,upper" (the form a config can hold) or [lower, upper] sets it to the Q1 position of a step plus
            these offsets in Th.
            "file" keeps the windows as the file labels them (the step width).
        q1_calibration_from
            De-summed HDF of another run of the same method. Its Q1 calibration is taken when this run has too few
            peaks to be calibrated on itself, e.g. a weak single cell. Only used with `q1_window="auto"`.
        tof_resolution
            [resolving power (m / FWHM), m/z it is specified at] of the instrument, the manufacturer's spec. Taken as
            the TOF peak width when the run has too few isolated TOF peaks to measure its own (a near-empty blank),
            see `fwhm_ppm_from_resolution`. None = such a run is an error.
        """
        super().__init__(centroided=False)
        self.q1_calibration: dict | None = None
        self.q1_step: float | None = None
        self.tof_peak_fwhm_ppm: float | None = None
        self.ms2_mass_offset_ppm: float | None = None
        self.ms2_mass_offset_table: pd.DataFrame | None = None

        self.spectrum_df, self.peak_df = self._read(raw_file_path)
        self._set_isolation_windows(q1_window, q1_calibration_from, tof_resolution)
        self._measure_mass_offset()
        self._preprocess_raw_data()

    def _measure_mass_offset(self) -> None:
        """Measure the offset of the fragment m/z scale on reference ions, see `measure_mass_offset_ppm`."""
        time_start = time.time()
        ms2_df, _ = _ms2_by_position(self.spectrum_df)
        self.ms2_mass_offset_ppm, self.ms2_mass_offset_table = measure_mass_offset_ppm(
            ms2_df,
            self.peak_df["mz"].to_numpy(),
            self.peak_df["intensity"].to_numpy(),
            self.tof_peak_fwhm_ppm,
        )
        table = self.ms2_mass_offset_table
        per_ion = ", ".join(
            f"{row.ion} {row.offset_ppm:+.1f}{'' if row.used else ' (not used)'}"
            for row in table[np.isfinite(table["offset_ppm"])].itertuples()
        )
        if self.ms2_mass_offset_ppm is None:
            logger.info(
                "ZT Scan: fragment mass offset not measured, fewer than "
                f"{_MASS_MIN_AGREEING} reference ions agree ({per_ion or 'none found'})"
            )
        else:
            logger.info(
                f"ZT Scan: fragment mass offset {self.ms2_mass_offset_ppm:+.1f} ppm (median of "
                f"{int(table['used'].sum())} reference ions: {per_ion}), measured in {time.time() - time_start:.0f} s"
            )

    @staticmethod
    def _read(raw_file_path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        try:
            from alpharaw.sciex_ztscan import ZTScanData
        except ImportError as e:
            raise NotValidDiaDataError(
                f"{raw_file_path} is a de-summed Sciex ZT Scan file. Reading it needs an alpharaw version with the "
                "`alpharaw.sciex_ztscan` module."
            ) from e
        ztscan_data = ZTScanData()
        ztscan_data.import_raw(raw_file_path)
        return ztscan_data.spectrum_df, ztscan_data.peak_df

    def _set_isolation_windows(
        self,
        q1_window: str | list[float],
        q1_calibration_from: str | None,
        tof_resolution: list[float] | None = None,
    ) -> None:
        time_start = time.time()
        ms2_df, positions = _ms2_by_position(self.spectrum_df)
        mz_values = self.peak_df["mz"].to_numpy()
        ion_counts = self.peak_df["intensity"].to_numpy()
        self.q1_step = float(np.median(np.diff(positions)))

        try:
            self.tof_peak_fwhm_ppm, n_tof_peaks = measure_tof_peak_fwhm_ppm(
                ms2_df, mz_values, ion_counts
            )
            logger.info(
                f"ZT Scan: FWHM of a TOF peak {self.tof_peak_fwhm_ppm:.2f} ppm (median of {n_tof_peaks:,} peaks)"
            )
        except NotValidDiaDataError as e:
            if not tof_resolution:
                raise
            resolution, at_mz = tof_resolution
            self.tof_peak_fwhm_ppm = fwhm_ppm_from_resolution(resolution, at_mz)
            logger.warning(
                f"ZT Scan: the TOF peak width cannot be measured on this run ({e}) - taking the instrument spec, "
                f"resolving power {resolution:,.0f} at m/z {at_mz:g}: FWHM {self.tof_peak_fwhm_ppm:.2f} ppm at m/z "
                f"{_FWHM_REFERENCE_MZ:g}"
            )

        if isinstance(q1_window, str) and q1_window == "file":
            logger.info("ZT Scan: isolation windows as labelled in the file")
            return

        if isinstance(q1_window, str) and q1_window == "auto":
            try:
                calibration = calibrate_q1(ms2_df, mz_values, ion_counts, positions)
            except NotValidDiaDataError as e:
                if not q1_calibration_from:
                    raise
                logger.info(
                    f"ZT Scan: the run cannot be calibrated on itself ({e}) - taking the Q1 calibration of "
                    f"{q1_calibration_from}"
                )
                reference_spectrum_df, reference_peak_df = self._read(
                    q1_calibration_from
                )
                reference_ms2_df, reference_positions = _ms2_by_position(
                    reference_spectrum_df
                )
                calibration = calibrate_q1(
                    reference_ms2_df,
                    reference_peak_df["mz"].to_numpy(),
                    reference_peak_df["intensity"].to_numpy(),
                    reference_positions,
                )
                del reference_spectrum_df, reference_peak_df, reference_ms2_df
            self.q1_calibration = calibration
            window_lower = np.interp(
                positions, calibration["positions"], calibration["window_lower"]
            )
            window_upper = np.interp(
                positions, calibration["positions"], calibration["window_upper"]
            )
            logger.info(
                f"ZT Scan: Q1 calibration on {calibration['n_peaks']:,} unfragmented precursor peaks of at least "
                f"{calibration['min_ions']:g} ions: transmission "
                f"centre (Q1 position - m/z) {calibration['centre'].min():+.2f} to {calibration['centre'].max():+.2f} Th "
                f"over the Q1 range, per-peak residual {calibration['residual_sd']:.2f} Th, drift over the run "
                f"{calibration['drift'].min():+.2f} to {calibration['drift'].max():+.2f} Th"
            )
            logger.info(
                f"ZT Scan: transmission profile FWHM {calibration['fwhm']:.2f} Th "
                f"({calibration['fwhm'] / self.q1_step:.1f} steps of {self.q1_step:.4f} Th); isolation window of a step: "
                f"position {np.median(window_lower):+.2f} to {np.median(window_upper):+.2f} Th (median)"
            )
        else:
            if isinstance(q1_window, str):
                q1_window = q1_window.split(",")
            lower, upper = (float(v) for v in q1_window)
            window_lower = np.full(len(positions), lower)
            window_upper = np.full(len(positions), upper)
            logger.info(
                f"ZT Scan: isolation window of a step set to its position {lower:+.2f} to {upper:+.2f} Th"
            )

        is_ms2 = (self.spectrum_df["ms_level"] == 2).to_numpy()  # noqa: PLR2004
        position_idx = np.searchsorted(
            positions, self.spectrum_df["precursor_mz"].to_numpy()[is_ms2]
        )
        precursor_mz = self.spectrum_df["precursor_mz"].to_numpy()[is_ms2]
        isolation_lower = self.spectrum_df["isolation_lower_mz"].to_numpy().copy()
        isolation_upper = self.spectrum_df["isolation_upper_mz"].to_numpy().copy()
        isolation_lower[is_ms2] = precursor_mz + window_lower[position_idx]
        isolation_upper[is_ms2] = precursor_mz + window_upper[position_idx]
        self.spectrum_df["isolation_lower_mz"] = isolation_lower
        self.spectrum_df["isolation_upper_mz"] = isolation_upper
        logger.info(
            f"ZT Scan: Q1 windows set in {time.time() - time_start:.0f} s"
        )

    def plot_q1_calibration(self, figure_path: str) -> None:
        """Save the Q1 calibration curve and the transmission profile as a figure, if the run was calibrated."""
        if self.q1_calibration is None:
            return
        import matplotlib.pyplot as plt

        calibration = self.q1_calibration
        fig, axes = plt.subplots(1, 2, figsize=(8, 4))
        axes[0].plot(calibration["positions"], calibration["centre"], color="black")
        axes[0].set(xlabel="Q1 position [Th]", ylabel="Q1 position - m/z [Th]")
        axes[0].set_title("Q1 calibration")
        axes[1].plot(calibration["profile_x"], calibration["profile_y"], color="black")
        for edge in (calibration["left"], calibration["right"]):
            axes[1].axvline(edge, color="0.3", linestyle="--", linewidth=0.8)
        axes[1].set(
            xlabel="Q1 position - calibrated centre [Th]",
            ylabel="share of ions per bin",
            xlim=(-4, 4),
        )
        axes[1].set_title(f"transmission profile (FWHM {calibration['fwhm']:.2f} Th)")
        fig.tight_layout()
        fig.savefig(figure_path, dpi=300)
        plt.close(fig)
