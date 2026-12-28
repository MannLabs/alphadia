import numpy as np
import pandas as pd

from alphadia.calibration.estimator import CalibrationEstimator, encode_sequences


def _mz_testdata(n: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    library_mz = np.linspace(100, 1000, n)
    observed_mz = library_mz * (1 + 1e-5) + rng.normal(0, 1e-3, n)
    return pd.DataFrame({"library_mz": library_mz, "observed_mz": observed_mz})


def test_fit_predict_ppm():
    mz_df = _mz_testdata()

    mz_calibration = CalibrationEstimator(
        name="mz",
        n_kernels=2,
        transform_deviation=1e6,
        input_column="library_mz",
        target_column="observed_mz",
        output_column="calibrated_mz",
    )

    assert mz_calibration.is_fitted is False
    assert mz_calibration.transform_deviation == 1e6

    mz_calibration.fit(mz_df, plot=False)
    mz_calibration.predict(mz_df)

    assert mz_calibration.is_fitted is True
    assert "calibrated_mz" in mz_df.columns
    assert mz_calibration.metrics.median_bias >= 0
    assert mz_calibration.metrics.median_variance >= 0

    # calibration should bring the predicted values closer to the observed ones
    raw_err = np.median(np.abs(mz_df["observed_mz"] - mz_df["library_mz"]))
    cal_err = np.median(np.abs(mz_df["observed_mz"] - mz_df["calibrated_mz"]))
    assert cal_err < raw_err


def test_fit_predict_rt_absolute():
    rng = np.random.default_rng(0)
    rt_library = np.linspace(0, 100, 500)
    rt_observed = rt_library + np.sin(rt_library * 0.05) + rng.normal(0, 0.1, 500)
    rt_df = pd.DataFrame({"rt_library": rt_library, "rt_observed": rt_observed})

    rt_calibration = CalibrationEstimator(
        name="rt",
        n_kernels=6,
        transform_deviation=None,
        input_column="rt_library",
        target_column="rt_observed",
        output_column="rt_calibrated",
    )

    assert rt_calibration.transform_deviation is None

    rt_calibration.fit(rt_df, plot=False)
    predicted = rt_calibration.predict(rt_df, inplace=False)

    assert predicted is not None
    assert len(predicted) == len(rt_df)
    # the nonlinear warp should be captured well
    assert np.median(np.abs(predicted - rt_observed)) < 0.5


def test_predict_before_fit_returns_none():
    mz_calibration = CalibrationEstimator(
        name="mz",
        n_kernels=2,
        transform_deviation=1e6,
        input_column="library_mz",
        target_column="observed_mz",
        output_column="calibrated_mz",
    )
    assert mz_calibration.predict(_mz_testdata()) is None


def test_ci():
    mz_df = _mz_testdata()
    mz_calibration = CalibrationEstimator(
        name="mz",
        n_kernels=2,
        transform_deviation=1e6,
        input_column="library_mz",
        target_column="observed_mz",
        output_column="calibrated_mz",
    )
    assert mz_calibration.ci(mz_df) is None  # not fitted

    mz_calibration.fit(mz_df, plot=False)
    ci = mz_calibration.ci(mz_df, 0.95)
    assert ci > 0


def test_failed_refit_leaves_the_estimator_unfitted():
    """Test that a failed fit after a successful fit does not keep the earlier model."""
    # Given: an estimator with a successful fit
    mz_df = _mz_testdata()
    mz_calibration = CalibrationEstimator(
        name="mz",
        n_kernels=2,
        transform_deviation=1e6,
        input_column="library_mz",
        target_column="observed_mz",
        output_column="calibrated_mz",
    )
    mz_calibration.fit(mz_df, plot=False)

    # When: the estimator fits again on too few data points
    mz_calibration.fit(mz_df.head(1), plot=False)

    # Then: the estimator is not fitted and gives no metrics and no confidence interval
    assert mz_calibration.is_fitted is False
    assert mz_calibration.metrics is None
    assert mz_calibration.ci(mz_df) is None


def test_estimator_with_sequences_corrects_the_deviation_of_the_sequence():
    """Test that only an estimator with a sequence column removes an RT error that depends on the sequence."""
    # Given: peptides that elute 3 s later for each F, of which 400 are not used for the fit
    rng = np.random.default_rng(0)
    sequences = [
        "".join(rng.choice(list("ACDEFK"), rng.integers(7, 12))) for _ in range(1000)
    ]
    rt_library = rng.uniform(0, 600, 1000)
    late = 3.0 * np.array([sequence.count("F") for sequence in sequences])
    df = pd.DataFrame(
        {
            "sequence": sequences,
            "rt_library": rt_library,
            "rt_observed": rt_library + late + rng.normal(0, 0.5, 1000),
        }
    )
    columns = ("rt_library", "rt_observed", "rt_calibrated")
    estimator = CalibrationEstimator("rt", 6, None, *columns, "sequence")
    curve = CalibrationEstimator("rt", 6, None, *columns)

    # When
    estimator.fit(df[:600], plot=False)
    curve.fit(df[:600], plot=False)

    # Then
    def error(calibration: CalibrationEstimator, rows: slice) -> float:
        return np.median(np.abs(calibration.calc_deviation(df[rows])[:, 2]))

    assert estimator.corrects_sequences
    assert not curve.corrects_sequences
    unseen = slice(600, None)
    assert error(estimator, unseen) < 0.6
    assert error(curve, unseen) > 1.0
    # the deviations of the peptides of the fit are not too small
    np.testing.assert_allclose(
        error(estimator, slice(600)), error(estimator, unseen), rtol=0.2
    )


def test_encode_sequences_pads_with_zeros():
    encoded = encode_sequences(pd.Series(["AC", "ACD"]))

    np.testing.assert_array_equal(encoded, [[65, 67, 0], [65, 67, 68]])
