use crate::dia_data::Ms1Data;
use crate::mz_index::MZIndex;
use crate::rt_index::RTIndex;
use numpy::ndarray::{Array2, Array3, ArrayViewMut1};
use std::ops::Range;

/// Default for the `mobility_tolerance` parameter of selection, scoring and quantification.
/// Default maximum ion mobility (1/K0) deviation from the precursor's library value.
///
/// As `rt_tolerance`, the search replaces it with the calibrated value once the calibration has one.
pub const DEFAULT_MOBILITY_TOLERANCE: f32 = 0.04;

/// Refined window half width in units of the ion mobility peak width (FWHM).
///
/// The search window has to hold the peak even when the calibrated library mobility is off by about
/// the width of the peak. Once a candidate has a peak group its observed mobility is known, so the
/// window can close to the peak itself and leave out the signal of co-isolated ions.
pub const MOBILITY_PEAK_TOLERANCE_PER_FWHM: f32 = 0.5;

/// The refined window half width in 1/K0 for an ion mobility peak width of `fwhm_mobility`.
pub fn mobility_peak_tolerance(fwhm_mobility: f32) -> f32 {
    MOBILITY_PEAK_TOLERANCE_PER_FWHM * fwhm_mobility
}


/// Checks a mobility window half width: finite and positive.
///
/// Zero matches no scan and infinity is no restriction at all; neither is a window, and a run either
/// has ion mobility, and then a width, or it has none and no window is built.
pub fn check_mobility_tolerance(tolerance: f32) -> Result<f32, String> {
    if !(tolerance.is_finite() && tolerance > 0.0) {
        Err(format!(
            "a mobility window half width must be finite and positive, got {tolerance}"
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
    /// The filter for a library mobility: a window of `tolerance` around it, `Any` only when the
    /// library has no mobility for the precursor (NaN).
    ///
    /// A tolerance that is not a window, or a mobility that is infinite or not positive, is an error
    /// rather than a silently dropped restriction.
    pub fn from_library(mobility: f32, tolerance: f32) -> Result<Self, String> {
        check_mobility_tolerance(tolerance)?;
        if check_mobility(mobility)?.is_nan() {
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

/// The intensity of a precursor's fragments and MS1 peak on every scan of a mobility window.
#[derive(Debug, Clone, PartialEq)]
pub struct Mobilograms {
    /// 1/K0 of every scan of the window
    pub mobility: Vec<f32>,
    /// fragments x scans
    pub fragments: Array2<f32>,
    /// the MS1 peak of the precursor on every scan; empty without MS1 peaks
    pub ms1: Vec<f32>,
}

/// XICs in consecutive ion mobility bins.
#[derive(Debug, Clone, PartialEq)]
pub struct MobilityBinnedXics {
    /// bins x fragments x cycles
    pub xics: Array3<f32>,
    /// the scans of every bin
    pub scans: Vec<Range<usize>>,
}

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
    /// The intensity-weighted mean ion mobility (1/K0) of the peaks of `fragment_mz` in the cycles
    /// `cycle_start..cycle_stop`, from the observations that isolated the precursor within `mobility`.
    /// Without peaks, the centre of the `mobility` window. None for data without ion mobility.
    #[allow(clippy::too_many_arguments)]
    fn observed_mobility(
        &self,
        _precursor_mz: f32,
        _mobility: MobilityFilter,
        _fragment_mz: &[f32],
        _cycle_start: usize,
        _cycle_stop: usize,
        _mass_tolerance: f32,
    ) -> Option<f32> {
        None
    }

    /// The mobilograms of `fragment_mz` and of the MS1 peak at `precursor_mz`: their intensity on every scan
    /// within `mobility`, summed over the cycles `cycle_start..cycle_stop`. None for data without ion mobility.
    #[allow(clippy::too_many_arguments)]
    fn mobilograms(
        &self,
        _precursor_mz: f32,
        _mobility: MobilityFilter,
        _fragment_mz: &[f32],
        _cycle_start: usize,
        _cycle_stop: usize,
        _mass_tolerance: f32,
        _ms1_mass_tolerance: f32,
    ) -> Option<Mobilograms> {
        None
    }

    /// The XICs of `fragment_mz` in consecutive ion mobility bins of `bin_width` 1/K0 over the scans within
    /// `mobility`, in the cycles `cycle_start..cycle_stop`. None for data without ion mobility.
    #[allow(clippy::too_many_arguments)]
    fn mobility_binned_xics(
        &self,
        _precursor_mz: f32,
        _mobility: MobilityFilter,
        _bin_width: f32,
        _fragment_mz: &[f32],
        _cycle_start: usize,
        _cycle_stop: usize,
        _mass_tolerance: f32,
    ) -> Option<MobilityBinnedXics> {
        None
    }

    /// The mobility filter of exactly the scans `scans`. None for data without ion mobility or without scans.
    fn scans_mobility_filter(&self, _scans: Range<usize>) -> Option<MobilityFilter> {
        None
    }

}

/// Trait for quadrupole observation types that give the peaks of a range of m/z indices and cycles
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

    /// Calls `add_peak(cycle - cycle_start_idx, intensity, mz_idx)` for every peak of the m/z indices `mz_indices`
    /// that `scan_filter` keeps, in the cycles from `cycle_start_idx` to `cycle_stop_idx` (exclusive).
    fn for_each_peak(
        &self,
        scan_filter: &Self::ScanFilter,
        mz_indices: Range<usize>,
        cycle_start_idx: usize,
        cycle_stop_idx: usize,
        add_peak: impl FnMut(usize, f32, usize),
    );

    /// For each cycle in `cycle_start_idx..cycle_stop_idx`, the m/z of the peak closest to `mz` within
    /// `mass_tolerance` (ppm), into `closest_mz`. A cycle without a peak gets 0. The m/z is the m/z of the bin of the
    /// peak. Unlike the intensity-weighted m/z of `add_peak_with_mz`, another peak in the tolerance does not shift it.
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
    ) {
        self.for_each_peak(
            scan_filter,
            mz_index.tolerance_range(mz, mass_tolerance),
            cycle_start_idx,
            cycle_stop_idx,
            |cycle, intensity, mz_idx| {
                let actual_mz = mz_index.mz[mz_idx];
                let current = &mut closest_mz[cycle];
                if intensity > 0.0
                    && (*current == 0.0 || (actual_mz - mz).abs() < (*current - mz).abs())
                {
                    *current = actual_mz;
                }
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_a_mobility_window_half_width_must_be_finite_and_positive() {
        assert_eq!(check_mobility_tolerance(0.05), Ok(0.05));
        // Zero matches no scan and infinity is no window at all.
        for tolerance in [0.0, f32::INFINITY, -0.01, f32::NAN] {
            assert!(check_mobility_tolerance(tolerance).is_err());
        }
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
    }

    #[test]
    fn test_from_library_rejects_an_infinite_tolerance() {
        // A run either has ion mobility, and then a window, or it has none and the library mobility
        // is NaN. An infinite window is neither.
        assert!(MobilityFilter::from_library(1.0, f32::INFINITY).is_err());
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
