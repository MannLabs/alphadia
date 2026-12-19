//! The search parameters a search runs with, as found by the optimization of a raw file.
//!
//! An immutable snapshot: the search parameter optimization produces a new one whenever it changes a parameter.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Search parameters for selecting and scoring peak groups.
///
/// Values are `f64` so that a snapshot reproduces the values it was created from exactly; the search casts them to
/// the precision it computes in.
#[pyclass(frozen, eq, from_py_object)]
#[derive(Clone, Debug, PartialEq)]
pub struct OptimizationContext {
    /// Retention time tolerance in seconds.
    #[pyo3(get)]
    pub rt_error: f64,
    /// Precursor mass tolerance in ppm.
    #[pyo3(get)]
    pub ms1_error: f64,
    /// Fragment mass tolerance in ppm.
    #[pyo3(get)]
    pub ms2_error: f64,
    /// Ion mobility tolerance in 1/K0. A placeholder for data without ion mobility.
    #[pyo3(get)]
    pub mobility_error: f64,
    /// Full width at half maximum of the retention time peak in seconds.
    #[pyo3(get)]
    pub fwhm_rt: f64,
    /// Full width at half maximum of the ion mobility peak in 1/K0, as `fwhm_rt`.
    ///
    /// None for a run without ion mobility, which has no peak to measure. Unlike retention time, which every
    /// run has, ion mobility is a dimension a run may not have at all.
    #[pyo3(get)]
    pub fwhm_mobility: Option<f64>,
    /// Maximum number of peak group candidates per precursor.
    #[pyo3(get)]
    pub num_candidates: usize,
    /// Minimum selection score for a candidate to be kept.
    #[pyo3(get)]
    pub score_cutoff: f64,
    /// Student-t prior on the deviation of a peak from the predicted retention time, as `(scale, df)`:
    /// - `scale`: width of the distribution in seconds.
    /// - `df`: degrees of freedom. A low value gives heavy tails, a high value approaches a normal distribution.
    ///
    /// None before the calibration has fitted the prior.
    #[pyo3(get)]
    pub rt_prior: Option<(f64, f64)>,

    /// Prior on the ion mobility deviation of a candidate from the library value, as `(scale, df)` of a
    /// Student's t distribution, with `scale` in 1/K0. None before the calibration has fitted it, and for
    /// data without ion mobility.
    #[pyo3(get)]
    pub mobility_prior: Option<(f64, f64)>,
}

impl OptimizationContext {
    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        rt_error: f64,
        ms1_error: f64,
        ms2_error: f64,
        mobility_error: f64,
        fwhm_rt: f64,
        fwhm_mobility: Option<f64>,
        num_candidates: usize,
        score_cutoff: f64,
        rt_prior: Option<(f64, f64)>,
        mobility_prior: Option<(f64, f64)>,
    ) -> Result<Self, String> {
        for (name, value) in [
            ("rt_error", rt_error),
            ("ms1_error", ms1_error),
            ("ms2_error", ms2_error),
            ("fwhm_rt", fwhm_rt),
        ] {
            if !(value.is_finite() && value > 0.0) {
                return Err(format!("{name} must be a positive number, got {value}"));
            }
        }
        // A run without ion mobility still reports a mobility tolerance, which it does not use.
        for (name, value) in [
            ("mobility_error", mobility_error),
            ("score_cutoff", score_cutoff),
        ] {
            if !value.is_finite() {
                return Err(format!("{name} must be a finite number, got {value}"));
            }
        }
        // A run with ion mobility has a real peak width; a run without has none at all.
        if let Some(value) = fwhm_mobility {
            if !(value.is_finite() && value > 0.0) {
                return Err(format!(
                    "fwhm_mobility must be a positive number or None, got {value}"
                ));
            }
        }
        if num_candidates == 0 {
            return Err("num_candidates must be at least 1".to_string());
        }
        for (prior, prior_name) in [(rt_prior, "rt_prior"), (mobility_prior, "mobility_prior")] {
            if let Some((scale, df)) = prior {
                for (name, value) in [("scale", scale), ("df", df)] {
                    if !(value.is_finite() && value > 0.0) {
                        return Err(format!(
                            "{prior_name} {name} must be a positive number, got {value}"
                        ));
                    }
                }
            }
        }

        Ok(Self {
            rt_error,
            ms1_error,
            ms2_error,
            mobility_error,
            fwhm_rt,
            fwhm_mobility,
            num_candidates,
            score_cutoff,
            rt_prior,
            mobility_prior,
        })
    }
}

#[pymethods]
impl OptimizationContext {
    #[new]
    #[pyo3(signature = (
        *,
        rt_error,
        ms1_error,
        ms2_error,
        mobility_error,
        fwhm_rt,
        fwhm_mobility,
        num_candidates,
        score_cutoff,
        rt_prior = None,
        mobility_prior = None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        rt_error: f64,
        ms1_error: f64,
        ms2_error: f64,
        mobility_error: f64,
        fwhm_rt: f64,
        fwhm_mobility: Option<f64>,
        num_candidates: usize,
        score_cutoff: f64,
        rt_prior: Option<(f64, f64)>,
        mobility_prior: Option<(f64, f64)>,
    ) -> PyResult<Self> {
        Self::try_new(
            rt_error,
            ms1_error,
            ms2_error,
            mobility_error,
            fwhm_rt,
            fwhm_mobility,
            num_candidates,
            score_cutoff,
            rt_prior,
            mobility_prior,
        )
        .map_err(PyValueError::new_err)
    }

    fn __repr__(&self) -> String {
        format!(
            "OptimizationContext(rt_error={}, ms1_error={}, ms2_error={}, mobility_error={}, fwhm_rt={}, \
             fwhm_mobility={:?}, num_candidates={}, score_cutoff={}, rt_prior={:?}, mobility_prior={:?})",
            self.rt_error,
            self.ms1_error,
            self.ms2_error,
            self.mobility_error,
            self.fwhm_rt,
            self.fwhm_mobility,
            self.num_candidates,
            self.score_cutoff,
            self.rt_prior,
            self.mobility_prior,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid() -> OptimizationContext {
        OptimizationContext::try_new(120.0, 30.0, 15.0, 0.1, 5.0, Some(0.01), 3, 0.0, None, None)
            .unwrap()
    }

    fn with(modify: impl FnOnce(&mut OptimizationContext)) -> Result<OptimizationContext, String> {
        let mut t = valid();
        modify(&mut t);
        OptimizationContext::try_new(
            t.rt_error,
            t.ms1_error,
            t.ms2_error,
            t.mobility_error,
            t.fwhm_rt,
            t.fwhm_mobility,
            t.num_candidates,
            t.score_cutoff,
            t.rt_prior,
            t.mobility_prior,
        )
    }

    #[test]
    fn test_rt_prior_is_off_by_default() {
        assert_eq!(valid().rt_prior, None);
    }

    #[test]
    fn test_try_new_keeps_the_rt_prior() {
        let context = with(|t| t.rt_prior = Some((20.0, 5.0))).unwrap();
        assert_eq!(context.rt_prior, Some((20.0, 5.0)));
    }

    #[test]
    fn test_try_new_rejects_an_rt_prior_that_is_not_positive() {
        for prior in [
            (0.0, 5.0),
            (20.0, 0.0),
            (-1.0, 5.0),
            (f64::INFINITY, 5.0),
            (20.0, f64::NAN),
        ] {
            let error = with(|t| t.rt_prior = Some(prior)).expect_err("invalid prior");
            assert!(error.contains("rt_prior"), "{error}");
        }
    }

    #[test]
    fn test_try_new_keeps_the_values() {
        // given / when
        let context = valid();

        // then
        assert_eq!(context.rt_error, 120.0);
        assert_eq!(context.ms1_error, 30.0);
        assert_eq!(context.ms2_error, 15.0);
        assert_eq!(context.mobility_error, 0.1);
        assert_eq!(context.fwhm_rt, 5.0);
        assert_eq!(context.fwhm_mobility, Some(0.01));
        assert_eq!(context.num_candidates, 3);
        assert_eq!(context.score_cutoff, 0.0);
    }

    #[test]
    fn test_try_new_rejects_non_positive_tolerances() {
        let cases: [(&str, fn(&mut OptimizationContext)); 4] = [
            ("rt_error", |t| t.rt_error = 0.0),
            ("ms1_error", |t| t.ms1_error = -1.0),
            ("ms2_error", |t| t.ms2_error = 0.0),
            ("fwhm_rt", |t| t.fwhm_rt = 0.0),
        ];
        for (name, modify) in cases {
            // when
            let result = with(modify);

            // then
            let error = result.expect_err(name);
            assert!(error.contains(name), "{error}");
        }
    }

    #[test]
    fn test_try_new_rejects_non_finite_values() {
        // when
        let rt = with(|t| t.rt_error = f64::NAN);
        let cutoff = with(|t| t.score_cutoff = f64::INFINITY);

        // then
        assert!(rt.unwrap_err().contains("rt_error"));
        assert!(cutoff.unwrap_err().contains("score_cutoff"));
    }

    #[test]
    fn test_try_new_takes_a_run_without_ion_mobility() {
        // given: a run without ion mobility, which has no mobility peak to measure
        // when
        let result = with(|t| {
            t.mobility_error = 0.0;
            t.fwhm_mobility = None;
        });

        // then
        assert!(result.is_ok());
    }

    #[test]
    fn test_try_new_rejects_a_mobility_peak_width_that_is_not_positive() {
        for width in [0.0, -1.0] {
            let error = with(|t| t.fwhm_mobility = Some(width)).expect_err("invalid width");
            assert!(error.contains("fwhm_mobility"), "{error}");
        }
    }

    #[test]
    fn test_try_new_rejects_non_finite_mobility_values() {
        // when
        let result = with(|t| t.fwhm_mobility = Some(f64::NAN));

        // then
        assert!(result.unwrap_err().contains("fwhm_mobility"));
    }

    #[test]
    fn test_try_new_rejects_zero_candidates() {
        // when
        let result = with(|t| t.num_candidates = 0);

        // then
        assert!(result.unwrap_err().contains("num_candidates"));
    }

    #[test]
    fn test_try_new_accepts_any_finite_score_cutoff() {
        // when / then
        assert!(with(|t| t.score_cutoff = -2.5).is_ok());
    }
    #[test]
    fn test_mobility_prior_is_off_by_default() {
        assert_eq!(valid().mobility_prior, None);
    }

    #[test]
    fn test_try_new_keeps_the_mobility_prior() {
        let context = with(|t| t.mobility_prior = Some((0.02, 4.0))).unwrap();
        assert_eq!(context.mobility_prior, Some((0.02, 4.0)));
    }

    #[test]
    fn test_try_new_rejects_a_mobility_prior_that_is_not_positive() {
        for prior in [(0.0, 4.0), (-0.01, 4.0), (0.02, 0.0), (0.02, f64::NAN)] {
            let error = with(|t| t.mobility_prior = Some(prior)).expect_err("invalid prior");
            assert!(error.contains("mobility_prior"), "{error}");
        }
    }

}
