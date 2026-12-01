"""Precursor evidence from the MS1 survey spectra of a de-summed Sciex ZT Scan run, as classifier inputs.

The search itself does not use the survey spectra of a ZT Scan run: the candidates are selected and scored on the
MS2 spectra alone. This module reads the survey spectra beside the search and, for every scored candidate, sums the
signal at the m/z of its precursor (M, M+1, M+2) around the apex, together with the signal halfway between M and M+1
as the level that chance gives at that place. Targets and decoys are treated alike: a decoy has its own precursor
m/z.

Offline, on the candidates of one first pass of a 0.25 ng run, these inputs gave 7% more precursors at 1% FDR
(cross-fitted, same random state). The MS1 of the ZenoTOF 8600 is far less sensitive than its MS2, so the gain is
expected at low load, where the fragment evidence of a precursor is a few ions, and not at high load.

Switched on with `ztscan.ms1_features`.
"""

import logging
import time

import h5py
import numba as nb
import numpy as np
import pandas as pd

try:  # the converter writes blosc2-compressed datasets
    import hdf5plugin  # noqa: F401
except ImportError:  # pragma: no cover
    hdf5plugin = None

logger = logging.getLogger()

ISOTOPE_DISTANCE = 1.003355
_N_ISOTOPES = 3
# survey spectra summed on either side of the one closest to the apex
_CYCLES_AROUND_APEX = 1

MS1_FEATURE_NAMES = [
    "ms1_ln_m0",
    "ms1_ln_m1",
    "ms1_ln_m2",
    "ms1_ln_off",
    "ms1_excess",
    "ms1_isotope_ratio",
]


@nb.njit(cache=True)
def _window_sum(  # noqa: PLR0913
    mz: np.ndarray,
    intensity: np.ndarray,
    start: int,
    stop: int,
    lower: float,
    upper: float,
) -> float:
    """Return the summed intensity of one spectrum (peaks start..stop, ascending m/z) within lower..upper."""
    left, right = start, stop
    while left < right:
        middle = (left + right) >> 1
        if mz[middle] < lower:
            left = middle + 1
        else:
            right = middle
    total = 0.0
    while left < stop and mz[left] <= upper:
        total += intensity[left]
        left += 1
    return total


@nb.njit(cache=True)
def _nearest(values: np.ndarray, x: float) -> int:
    """Return the index of the value of an ascending array closest to x."""
    k = np.searchsorted(values, x)
    if k <= 0:
        return 0
    if k >= len(values):
        return len(values) - 1
    return k if values[k] - x < x - values[k - 1] else k - 1


@nb.njit(parallel=True, cache=True)
def _precursor_sums(  # noqa: PLR0913
    mz: np.ndarray,
    intensity: np.ndarray,
    starts: np.ndarray,
    stops: np.ndarray,
    rt_seconds: np.ndarray,
    precursor_mz: np.ndarray,
    charge: np.ndarray,
    rt_observed: np.ndarray,
    tolerance: float,
) -> np.ndarray:
    """Return per candidate the signal at M, M+1, M+2 and halfway between M and M+1 around its apex."""
    sums = np.zeros((len(precursor_mz), _N_ISOTOPES + 1), dtype=np.float32)
    n_spectra = len(rt_seconds)
    for i in nb.prange(len(precursor_mz)):
        apex = _nearest(rt_seconds, rt_observed[i])
        spacing = ISOTOPE_DISTANCE / charge[i]
        for k in range(
            max(apex - _CYCLES_AROUND_APEX, 0),
            min(apex + _CYCLES_AROUND_APEX + 1, n_spectra),
        ):
            for j in range(_N_ISOTOPES):
                m = precursor_mz[i] + j * spacing
                sums[i, j] += _window_sum(
                    mz,
                    intensity,
                    starts[k],
                    stops[k],
                    m * (1 - tolerance),
                    m * (1 + tolerance),
                )
            m = precursor_mz[i] + 0.5 * spacing
            sums[i, _N_ISOTOPES] += _window_sum(
                mz,
                intensity,
                starts[k],
                stops[k],
                m * (1 - tolerance),
                m * (1 + tolerance),
            )
    return sums


class Ms1Survey:
    """The MS1 survey spectra of a de-summed ZT Scan run, in the vendor's intensity unit."""

    def __init__(
        self,
        mz: np.ndarray,
        intensity: np.ndarray,
        starts: np.ndarray,
        stops: np.ndarray,
        rt_seconds: np.ndarray,
    ):
        """
        Parameters
        ----------
        mz, intensity
            Peaks of all survey spectra; within a spectrum ascending in m/z.
        starts, stops
            Slice of each spectrum in the peak arrays.
        rt_seconds
            Retention time of each spectrum, ascending.
        """
        self.mz = mz
        self.intensity = intensity
        self.starts = starts
        self.stops = stops
        self.rt_seconds = rt_seconds

    @classmethod
    def from_desummed_hdf(cls, raw_file_path: str) -> "Ms1Survey | None":
        """Read the survey spectra of a de-summed ZT Scan HDF; None if the file holds none."""
        time_start = time.time()
        with h5py.File(raw_file_path, "r") as f:
            if "ms_data/ms1" not in f:
                return None
            group = f["ms_data/ms1"]
            spectrum_df = pd.DataFrame(
                {
                    key: group[f"spectrum_df/{key}"][:]
                    for key in ("peak_start_idx", "peak_stop_idx", "rt")
                }
            ).sort_values("rt")
            mz = group["peak_df/mz"][:].astype(np.float64)
            intensity = group["peak_df/Intensity"][:].astype(np.float32)
        survey = cls(
            mz,
            intensity,
            spectrum_df["peak_start_idx"].to_numpy(np.int64),
            spectrum_df["peak_stop_idx"].to_numpy(np.int64),
            spectrum_df["rt"].to_numpy(np.float64) * 60.0,  # stored in minutes
        )
        logger.info(
            f"ZT Scan: {len(survey.rt_seconds):,} MS1 survey spectra with {len(mz):,} peaks read in "
            f"{time.time() - time_start:.0f} s"
        )
        return survey

    def precursor_features(
        self,
        precursor_mz: np.ndarray,
        charge: np.ndarray,
        rt_observed: np.ndarray,
        tolerance_ppm: float,
        library_isotope_ratio: np.ndarray | None = None,
    ) -> pd.DataFrame:
        """Return the MS1 classifier inputs of candidates.

        Parameters
        ----------
        precursor_mz, charge
            Monoisotopic m/z and charge of each candidate's precursor.
        rt_observed
            Apex retention time of each candidate in seconds.
        tolerance_ppm
            m/z window (+-) of a sum.
        library_isotope_ratio
            Intensity of M+1 over M of each precursor in the library. None: the measured ratio is given as it is.

        Returns
        -------
        pd.DataFrame
            `MS1_FEATURE_NAMES`: ln(1 + signal) at M, M+1, M+2 and halfway between M and M+1 (the chance level),
            the excess of the three isotopes over three times the chance level in units of its Poisson-like spread,
            and ln(M+1 / M) minus the same of the library.
        """
        sums = _precursor_sums(
            self.mz,
            self.intensity,
            self.starts,
            self.stops,
            self.rt_seconds,
            np.asarray(precursor_mz, dtype=np.float64),
            np.asarray(charge, dtype=np.float64),
            np.asarray(rt_observed, dtype=np.float64),
            tolerance_ppm * 1e-6,
        ).astype(np.float64)
        isotopes, chance = sums[:, :_N_ISOTOPES], sums[:, _N_ISOTOPES]
        total = isotopes.sum(axis=1)
        ratio = np.log((isotopes[:, 1] + 0.5) / (isotopes[:, 0] + 0.5))
        if library_isotope_ratio is not None:
            ratio = ratio - np.log(np.asarray(library_isotope_ratio, dtype=np.float64))
        features = {
            f"ms1_ln_m{j}": np.log1p(isotopes[:, j]) for j in range(_N_ISOTOPES)
        }
        features["ms1_ln_off"] = np.log1p(chance)
        features["ms1_excess"] = (total - _N_ISOTOPES * chance) / np.sqrt(
            total + _N_ISOTOPES * chance + 1
        )
        features["ms1_isotope_ratio"] = ratio
        return pd.DataFrame(features, dtype=np.float32)[MS1_FEATURE_NAMES]
