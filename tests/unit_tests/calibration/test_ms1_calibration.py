"""Unit tests for the MS1 mass calibration of the final-round MS1 features."""

import numpy as np
import pytest
from alphadia_search_rs import CalibrationEstimator as RustCalibrationEstimator

from alphadia.calibration.ms1_calibration import (
    FALLBACK_TOLERANCE_PPM,
    TOLERANCE_MAX_PPM,
    TOLERANCE_MIN_PPM,
    Ms1Calibration,
    Ms1PrepassMatches,
    fit_ms1_calibration,
)

# The fit sets the tolerance with CalibrationEstimator.robust_sd, which alphadia-search-rs has from
# MannLabs/alphadia-search-rs#184 on; until a release has it, these tests run only against a build of it.
needs_robust_sd = pytest.mark.skipif(
    not hasattr(RustCalibrationEstimator, "robust_sd"),
    reason="the installed alphadia-search-rs has no CalibrationEstimator.robust_sd",
)


def _matches(mz, ppm_signed, n_isotopes, log_m0_apex, iso_cosine):
    return Ms1PrepassMatches(
        mz=mz,
        ppm_signed=ppm_signed,
        n_isotopes=n_isotopes,
        log_m0_apex=log_m0_apex,
        iso_cosine=iso_cosine,
    )


@needs_robust_sd
def test_fit_ms1_calibration_recovers_an_mz_trend_and_the_spread():
    # given: an m/z-dependent error with 0.8 ppm noise
    rng = np.random.default_rng(0)
    n = 5000
    mz = rng.uniform(400, 900, n)
    true_offset = 1.5 - 0.002 * (mz - 400)
    ppm = true_offset + rng.normal(0, 0.8, n)
    # a quarter of the candidates match another peak in the wide window, or fail the strict rules
    ppm[: n // 4] = rng.uniform(-15, 15, n // 4)
    iso_cosine = np.where(np.arange(n) < n // 8, 0.5, 0.97)

    # when
    calibration = fit_ms1_calibration(
        _matches(mz, ppm, np.full(n, 4.0), np.full(n, 5.0), iso_cosine)
    )

    # then: the calibrated m/z carries the trend, and the tolerance is about 4 sd of the 0.8 ppm noise
    test_mz = np.array([450.0, 650.0, 850.0])
    calibrated_ppm = (calibration.calibrated_mz(test_mz) / test_mz - 1) * 1e6
    np.testing.assert_allclose(calibrated_ppm, 1.5 - 0.002 * (test_mz - 400), atol=0.3)
    assert 2.8 < calibration.tolerance_ppm < 3.6
    assert calibration.num_candidates > 3000
    assert "strict target candidates" in calibration.describe()


@needs_robust_sd
def test_fit_ms1_calibration_keeps_the_tolerance_within_its_limits():
    # given: a very narrow spread
    rng = np.random.default_rng(1)
    n = 2000
    mz = rng.uniform(400, 900, n)
    ppm = rng.normal(0, 0.1, n)

    # when
    calibration = fit_ms1_calibration(
        _matches(mz, ppm, np.full(n, 4.0), np.full(n, 5.0), np.full(n, 0.97))
    )

    # then
    assert calibration.tolerance_ppm == TOLERANCE_MIN_PPM
    assert TOLERANCE_MIN_PPM <= TOLERANCE_MAX_PPM


@needs_robust_sd
def test_fit_ms1_calibration_tolerance_ignores_the_wrong_matches_in_the_tails():
    # given: 0.6 ppm noise, and a fifth of the strict candidates spread over the whole trim window
    rng = np.random.default_rng(2)
    n = 5000
    mz = rng.uniform(400, 900, n)
    ppm = rng.normal(0, 0.6, n)
    ppm[: n // 5] = rng.uniform(-3.9, 3.9, n // 5)

    # when
    calibration = fit_ms1_calibration(
        _matches(mz, ppm, np.full(n, 4.0), np.full(n, 5.0), np.full(n, 0.97))
    )

    # then: the tolerance follows the robust spread of the core, not the tails
    assert calibration.tolerance_ppm < 3.6


def test_fit_ms1_calibration_falls_back_without_enough_strict_candidates():
    # when
    calibration = fit_ms1_calibration(
        _matches(
            np.full(10, 500.0),
            np.zeros(10),
            np.full(10, 4.0),
            np.full(10, 5.0),
            np.full(10, 0.97),
        )
    )

    # then: no correction, fallback tolerance
    assert calibration.estimator is None
    assert calibration.tolerance_ppm == FALLBACK_TOLERANCE_PPM
    assert calibration.calibrated_mz(np.array([500.0]))[0] == 500.0


def test_fit_ms1_calibration_falls_back_without_candidates():
    # when
    empty = np.zeros(0)
    calibration = fit_ms1_calibration(_matches(empty, empty, empty, empty, empty))

    # then
    assert calibration.num_candidates == 0
    assert calibration.estimator is None


def test_identity_calibration_corrects_nothing():
    calibration = Ms1Calibration.identity()
    np.testing.assert_array_equal(
        calibration.calibrated_mz(np.array([400.0, 800.0])), [400.0, 800.0]
    )
    assert calibration.tolerance_ppm == FALLBACK_TOLERANCE_PPM
