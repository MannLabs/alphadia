use crate::dia_data::Ms1Data;
use crate::mz_index::MZIndex;
use crate::rt_index::RTIndex;
use numpy::ndarray::ArrayViewMut1;

/// Default for the `mobility_tolerance` parameter of selection, scoring and quantification.
pub const DEFAULT_MOBILITY_TOLERANCE: f32 = 0.04;

/// Checks a `mobility_tolerance` parameter: not NaN and not negative (infinite means no
/// mobility restriction).
pub fn check_mobility_tolerance(tolerance: f32) -> Result<f32, String> {
    if tolerance.is_nan() || tolerance < 0.0 {
        Err(format!(
            "mobility_tolerance must not be NaN or negative, got {tolerance}"
        ))
    } else {
        Ok(tolerance)
    }
}

/// Checks a library ion mobility (1/K0): NaN (the library has none) or finite and positive.
pub fn check_mobility(mobility: f32) -> Result<f32, String> {
    if mobility.is_nan() || (mobility.is_finite() && mobility > 0.0) {
        Ok(mobility)
    } else {
        Err(format!(
            "mobility must be NaN (none) or finite and positive, got {mobility}"
        ))
    }
}

/// Which ion mobility (1/K0) range a precursor's peaks may come from.
///
/// Data without an ion mobility dimension ignores it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MobilityFilter {
    /// No mobility restriction: every scan that isolated the precursor counts.
    Any,
    /// Only peaks whose scan lies within `mobility ± tolerance`.
    Window { mobility: f32, tolerance: f32 },
}

impl MobilityFilter {
    /// The filter for a library mobility: `Any` when the library has none (NaN) or the tolerance
    /// is infinite, otherwise a window of `tolerance` around it.
    ///
    /// A NaN or negative tolerance, or a mobility that is infinite or not positive, is an error
    /// rather than a silently dropped restriction.
    pub fn from_library(mobility: f32, tolerance: f32) -> Result<Self, String> {
        check_mobility_tolerance(tolerance)?;
        if check_mobility(mobility)?.is_nan() || tolerance == f32::INFINITY {
            return Ok(Self::Any);
        }
        Ok(Self::Window {
            mobility,
            tolerance,
        })
    }
}

/// The scan restriction of one quadrupole observation for one precursor.
pub type ScanFilterOf<T> =
    <<T as DIADataTrait>::QuadrupoleObservation as QuadrupoleObservationTrait>::ScanFilter;

/// Trait for DIA data structures that support peak group scoring
pub trait DIADataTrait {
    type QuadrupoleObservation: QuadrupoleObservationTrait;

    /// Observations that isolated the precursor, each with the scan restriction to apply while filling XICs.
    fn select_observations(
        &self,
        precursor_mz: f32,
        mobility: MobilityFilter,
    ) -> Vec<(usize, ScanFilterOf<Self>)>;

    fn mz_index(&self) -> &MZIndex;
    fn rt_index(&self) -> &RTIndex;
    fn quadrupole_observations(&self) -> &[Self::QuadrupoleObservation];

    // Common functionality that both implementations have
    fn num_observations(&self) -> usize {
        self.quadrupole_observations().len()
    }

    fn memory_footprint_bytes(&self) -> usize;

    /// The MS1 scans of the run and the scan filter of a precursor in `mobility`. None if the run has no MS1 scans.
    fn ms1(
        &self,
        _mobility: MobilityFilter,
    ) -> Option<(&Ms1Data<Self::QuadrupoleObservation>, ScanFilterOf<Self>)> {
        None
    }

    fn memory_footprint_mb(&self) -> f64 {
        self.memory_footprint_bytes() as f64 / (1024.0 * 1024.0)
    }
}

/// Trait for quadrupole observation types that support XIC slice filling
pub trait QuadrupoleObservationTrait {
    /// Which peaks of the observation belong to the precursor, `()` when all of them do.
    type ScanFilter;

    /// The m/z index of the peak of `cycle_idx` closest to `mz` within the mass tolerance, or `None` without a peak
    fn closest_peak_in_cycle(
        &self,
        mz_index: &MZIndex,
        scan_filter: &Self::ScanFilter,
        cycle_idx: usize,
        mass_tolerance: f32,
        mz: f32,
    ) -> Option<usize>;

    fn fill_xic_slice(
        &self,
        mz_index: &MZIndex,
        scan_filter: &Self::ScanFilter,
        dense_xic: &mut ArrayViewMut1<f32>,
        cycle_start_idx: usize,
        cycle_stop_idx: usize,
        mass_tolerance: f32,
        mz: f32,
    );

    #[allow(clippy::too_many_arguments)]
    fn fill_xic_and_mz_slice(
        &self,
        mz_index: &MZIndex,
        scan_filter: &Self::ScanFilter,
        dense_xic: &mut ArrayViewMut1<f32>,
        dense_mz: &mut ArrayViewMut1<f32>,
        cycle_start_idx: usize,
        cycle_stop_idx: usize,
        mass_tolerance: f32,
        mz: f32,
    );

    /// For each cycle in `cycle_start_idx..cycle_stop_idx`, the m/z of the peak closest to `mz` within
    /// `mass_tolerance` (ppm), into `closest_mz`. A cycle without a peak gets 0.
    #[allow(clippy::too_many_arguments)]
    fn fill_closest_mz_slice(
        &self,
        mz_index: &MZIndex,
        scan_filter: &Self::ScanFilter,
        closest_mz: &mut ArrayViewMut1<f32>,
        cycle_start_idx: usize,
        cycle_stop_idx: usize,
        mass_tolerance: f32,
        mz: f32,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mobility_tolerance_must_not_be_nan_or_negative() {
        assert_eq!(check_mobility_tolerance(0.0), Ok(0.0));
        assert_eq!(check_mobility_tolerance(f32::INFINITY), Ok(f32::INFINITY));
        assert!(check_mobility_tolerance(-0.01).is_err());
        assert!(check_mobility_tolerance(f32::NAN).is_err());
    }

    #[test]
    fn test_mobility_must_be_nan_or_finite_and_positive() {
        assert_eq!(check_mobility(0.9), Ok(0.9));
        assert!(check_mobility(f32::NAN).unwrap().is_nan());
        for mobility in [0.0, -1.0, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(check_mobility(mobility).is_err());
        }
    }

    #[test]
    fn test_from_library_without_mobility_is_any() {
        assert_eq!(
            MobilityFilter::from_library(f32::NAN, 0.05),
            Ok(MobilityFilter::Any)
        );
    }

    #[test]
    fn test_from_library_makes_a_window() {
        assert_eq!(
            MobilityFilter::from_library(1.0, 0.05),
            Ok(MobilityFilter::Window {
                mobility: 1.0,
                tolerance: 0.05
            })
        );
        assert!(MobilityFilter::from_library(1.0, 0.0).is_ok());
    }

    #[test]
    fn test_from_library_with_an_infinite_tolerance_is_any() {
        assert_eq!(
            MobilityFilter::from_library(1.0, f32::INFINITY),
            Ok(MobilityFilter::Any)
        );
    }

    #[test]
    fn test_from_library_rejects_a_bad_tolerance_even_without_mobility() {
        for tolerance in [-0.05, f32::NAN] {
            assert!(MobilityFilter::from_library(1.0, tolerance).is_err());
            assert!(MobilityFilter::from_library(f32::NAN, tolerance).is_err());
        }
    }

    #[test]
    fn test_from_library_rejects_a_bad_mobility() {
        for mobility in [0.0, -1.0, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(MobilityFilter::from_library(mobility, 0.05).is_err());
        }
    }
}
