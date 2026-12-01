//! Calibration: LOESS-based per-run calibration of m/z, RT and mobility.
//!
//! The numeric algorithm (LOESS fit/predict, deviation transform, metrics) lives
//! here in Rust. Python keeps only a thin array-passing manager and the plotting
//! code. The set of estimators and their configuration is hardcoded (see
//! [`EstimatorKind`]); Python selects one by its string identifier.

pub mod estimator;
pub mod loess;

#[cfg(test)]
mod tests;

use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::calibration::estimator::CalibrationEstimator as CalibrationEstimatorInner;

/// The `(observed, calibrated, residual)` deviation arrays handed back to Python.
type DeviationArrays<'py> = (
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<f32>>,
);

/// Python-facing calibration estimator (thin arrays-in / arrays-out interface).
#[pyclass]
pub struct CalibrationEstimator {
    inner: CalibrationEstimatorInner,
}

impl CalibrationEstimator {
    /// Predicts calibrated values from `input`, for use from Rust.
    ///
    /// Returns `Err` if the estimator is not fitted.
    pub fn predict_values(&self, input: &[f32]) -> Result<Vec<f32>, String> {
        self.inner.predict(input)
    }

    /// Returns an estimator fitted on `input` and `target`, for tests.
    #[cfg(test)]
    pub(crate) fn fitted(n_kernels: usize, input: &[f32], target: &[f32]) -> Self {
        let mut inner = CalibrationEstimatorInner::new(n_kernels, None);
        inner.fit(input, target).unwrap();
        Self { inner }
    }
}

#[pymethods]
impl CalibrationEstimator {
    /// Create an estimator.
    ///
    /// * `n_kernels` — number of LOESS kernels.
    /// * `transform_deviation` — deviation transform factor (e.g. `1e6` for ppm),
    ///   or `None` for absolute deviations.
    #[new]
    #[pyo3(signature = (n_kernels, transform_deviation=None))]
    fn new(n_kernels: usize, transform_deviation: Option<f32>) -> Self {
        Self {
            inner: CalibrationEstimatorInner::new(n_kernels, transform_deviation),
        }
    }

    #[getter]
    fn is_fitted(&self) -> bool {
        self.inner.is_fitted()
    }

    /// Deviation transform factor (`1e6` for ppm) or `None` for absolute.
    #[getter]
    fn transform_deviation(&self) -> Option<f32> {
        self.inner.transform_deviation()
    }

    /// Fit on `input` (uncalibrated property) and `target` (observed property).
    /// Raises `ValueError` on degenerate input and leaves the estimator unfitted.
    fn fit(&mut self, input: Vec<f32>, target: Vec<f32>) -> PyResult<()> {
        self.inner
            .fit(&input, &target)
            .map_err(PyValueError::new_err)
    }

    /// Predict calibrated values from `input`.
    ///
    /// Raises `ValueError` if the estimator is not fitted.
    fn predict<'py>(
        &self,
        py: Python<'py>,
        input: Vec<f32>,
    ) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let predicted = self.inner.predict(&input).map_err(PyValueError::new_err)?;
        Ok(predicted.into_pyarray(py))
    }

    /// Return `(observed, calibrated, residual)` deviation arrays for plotting.
    ///
    /// Raises `ValueError` if the estimator is not fitted or the lengths differ.
    fn deviation<'py>(
        &self,
        py: Python<'py>,
        input: Vec<f32>,
        target: Vec<f32>,
    ) -> PyResult<DeviationArrays<'py>> {
        let dev = self
            .inner
            .deviation(&input, &target)
            .map_err(PyValueError::new_err)?;
        Ok((
            dev.observed.into_pyarray(py),
            dev.calibrated.into_pyarray(py),
            dev.residual.into_pyarray(py),
        ))
    }

    /// `(median_bias, median_variance)` if fitted, else `None`.
    fn metrics(&self) -> Option<(f32, f32)> {
        self.inner.metrics()
    }

    /// Robust standard deviation (1.4826 x median absolute deviation) of the residual
    /// deviation, `None` if the estimator is not fitted.
    ///
    /// Raises `ValueError` for empty input or mismatched lengths.
    fn robust_sd(&self, input: Vec<f32>, target: Vec<f32>) -> PyResult<Option<f32>> {
        self.inner
            .robust_sd(&input, &target)
            .map_err(PyValueError::new_err)
    }

    /// Residual deviation at the given confidence interval (e.g. `0.95`), `None` if
    /// the estimator is not fitted.
    ///
    /// Raises `ValueError` for a `ci` outside `[0, 1]` or mismatched lengths.
    fn ci(&self, input: Vec<f32>, target: Vec<f32>, ci: f32) -> PyResult<Option<f32>> {
        self.inner
            .ci(&input, &target, ci)
            .map_err(PyValueError::new_err)
    }
}
