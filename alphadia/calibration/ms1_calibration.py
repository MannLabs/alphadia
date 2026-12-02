"""MS1 mass calibration for the final-round MS1 features, fitted on confident target candidates only.

The MS1 isotopes are extracted at the MS1 m/z of the Rust library view: the search precursor m/z, or, after
`RustSpectralLibrary.ms1_calibrated`, the prediction of the MS1 m/z estimator fitted here for it. A pre-pass extracts
the MS1 isotopes of the best-scoring target candidates at the search precursor m/z and `MS1_PREPASS_TOLERANCE_PPM`;
the candidates whose apex isotope pattern matches the library (STRICT_* rules) give the observed MS1 m/z. The mass
error is fitted with the same `CalibrationEstimator` (LOESS in alphadia-search-rs, ppm deviation) and the same
configuration as the precursor m/z estimator of the calibration manager, from the search precursor m/z to the observed
MS1 m/z. The robust spread of the residuals after the correction sets the extraction tolerance.
"""

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from alphadia.calibration.estimator import CalibrationEstimator
from alphadia.constants.keys import CalibCols

# MS1 extraction tolerance of the pre-pass, around the uncalibrated m/z
MS1_PREPASS_TOLERANCE_PPM = 15.0
# pre-pass candidates count if their apex carries the monoisotope, this many isotopes and this isotope cosine
STRICT_MIN_ISOTOPES = 3
STRICT_MIN_ISO_COSINE = 0.9
# errors further than this from the median of the strict candidates are other peaks in the wide window
TRIM_PPM = 4.0
MIN_CANDIDATES = 200
# as the precursor m/z estimator of the calibration manager
MS1_N_KERNELS = 2
PPM_TRANSFORM = 1e6
# the tolerance is TOLERANCE_SIGMAS robust sd (CalibrationEstimator.robust_sd) of the residual deviation; the strict
# candidates keep some wrong matches up to TRIM_PPM, which would widen an interval-based tolerance
TOLERANCE_SIGMAS = 4.0
TOLERANCE_MIN_PPM = 3.0
# the pre-pass never saw errors beyond its own window, so the fitted tolerance is not allowed to exceed it
TOLERANCE_MAX_PPM = MS1_PREPASS_TOLERANCE_PPM
FALLBACK_TOLERANCE_PPM = 10.0


@dataclass
class Ms1PrepassMatches:
    """MS1 matches of the pre-pass candidates (`PeakGroupScoring.score_ms1_calibration`), one entry per candidate.

    Attributes
    ----------
    mz : np.ndarray
        Search precursor m/z the candidate was extracted at.
    ppm_signed : np.ndarray
        Signed MS1 mass error of the monoisotope (ppm).
    n_isotopes : np.ndarray
        Number of isotopes found at the apex.
    log_m0_apex : np.ndarray
        Log intensity of the monoisotope at the apex, 0 if absent.
    iso_cosine : np.ndarray
        Cosine between the observed and the library isotope pattern at the apex.

    """

    mz: np.ndarray
    ppm_signed: np.ndarray
    n_isotopes: np.ndarray
    log_m0_apex: np.ndarray
    iso_cosine: np.ndarray


@dataclass
class Ms1Calibration:
    """The fitted MS1 m/z estimator (None: no correction) and the extraction tolerance."""

    estimator: CalibrationEstimator | None
    tolerance_ppm: float
    num_candidates: int
    # robust sd of the residual deviation after the correction (ppm), None without an estimator
    robust_sd_ppm: float | None = None

    @classmethod
    def identity(cls) -> "Ms1Calibration":
        """Get the calibration that corrects nothing, with the fallback tolerance.

        Returns
        -------
        Ms1Calibration
            No estimator, `FALLBACK_TOLERANCE_PPM` tolerance, no candidates.

        """
        return cls(None, FALLBACK_TOLERANCE_PPM, 0)

    def calibrated_mz(self, mz: np.ndarray) -> np.ndarray:
        """Get the m/z at which the MS1 isotopes of precursors at library m/z `mz` are expected.

        Parameters
        ----------
        mz : np.ndarray
            Precursor m/z.

        Returns
        -------
        np.ndarray
            The calibrated m/z, `mz` itself without an estimator.

        """
        mz = np.asarray(mz, dtype=np.float64)
        if self.estimator is None:
            return mz
        return np.asarray(
            self.estimator.predict(
                pd.DataFrame({CalibCols.MZ_LIBRARY: mz}), inplace=False
            ),
            dtype=np.float64,
        )

    def describe(self) -> str:
        """Describe the calibration for the log.

        Returns
        -------
        str
            Number of candidates, the residual spread after the correction and the tolerance.

        """
        if self.estimator is None:
            return f"no correction ({self.num_candidates} strict target candidates), tolerance {self.tolerance_ppm:.2f} ppm"
        return (
            f"{self.num_candidates} strict target candidates, residual robust sd {self.robust_sd_ppm:.2f} ppm, "
            f"tolerance {self.tolerance_ppm:.2f} ppm"
        )


def fit_ms1_calibration(matches: Ms1PrepassMatches) -> Ms1Calibration:
    """Fit the MS1 mass calibration on the pre-pass candidates, all of them targets.

    Only the strict candidates (monoisotope at the apex, at least `STRICT_MIN_ISOTOPES` isotopes, isotope cosine at
    least `STRICT_MIN_ISO_COSINE`) within `TRIM_PPM` of their median error are used. The estimator maps their library
    m/z to their observed MS1 m/z; the extraction tolerance is `TOLERANCE_SIGMAS` robust sd of the residual deviation,
    clipped to `TOLERANCE_MIN_PPM` .. `TOLERANCE_MAX_PPM`.

    Parameters
    ----------
    matches : Ms1PrepassMatches
        MS1 matches of the pre-pass candidates.

    Returns
    -------
    Ms1Calibration
        The fitted calibration, or `Ms1Calibration.identity()` if fewer than `MIN_CANDIDATES` candidates are left or
        the fit fails.

    """
    strict = (
        (matches.log_m0_apex > 0)
        & (matches.n_isotopes >= STRICT_MIN_ISOTOPES)
        & (matches.iso_cosine >= STRICT_MIN_ISO_COSINE)
    )
    error = matches.ppm_signed[strict].astype(np.float64)
    keep = np.abs(error - np.median(error)) < TRIM_PPM if strict.any() else strict[:0]
    num_candidates = int(keep.sum())
    if num_candidates < MIN_CANDIDATES:
        return Ms1Calibration(None, FALLBACK_TOLERANCE_PPM, num_candidates)
    mz = matches.mz[strict][keep].astype(np.float64)
    df = pd.DataFrame(
        {
            CalibCols.MZ_LIBRARY: mz,
            CalibCols.MZ_OBSERVED: mz * (1 + error[keep] * 1e-6),
        }
    )

    estimator = CalibrationEstimator(
        name="ms1_mz",
        n_kernels=MS1_N_KERNELS,
        transform_deviation=PPM_TRANSFORM,
        input_column=CalibCols.MZ_LIBRARY,
        target_column=CalibCols.MZ_OBSERVED,
        output_column=CalibCols.MZ_CALIBRATED,
    )
    estimator.fit(df, plot=False)
    sigma = estimator.robust_sd(df) if estimator.is_fitted else None
    if sigma is None:
        logging.warning("MS1 calibration: the estimator could not be fitted")
        return Ms1Calibration(None, FALLBACK_TOLERANCE_PPM, num_candidates)
    tolerance = float(
        np.clip(TOLERANCE_SIGMAS * sigma, TOLERANCE_MIN_PPM, TOLERANCE_MAX_PPM)
    )
    return Ms1Calibration(estimator, tolerance, num_candidates, sigma)
