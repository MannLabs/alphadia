use super::*;
use crate::mz_index::MZIndex;
use crate::quadrupole_observation::QuadrupoleObservation;
use crate::rt_index::RTIndex;
use crate::traits::ScanFilterOf;

/// DIA data whose observed mobility is the intensity-weighted mean of fixed (mobility, intensity) peaks in the filter.
struct PeaksAtMobility {
    peaks: Vec<(f32, f32)>,
}

impl DIADataTrait for PeaksAtMobility {
    type QuadrupoleObservation = QuadrupoleObservation;

    fn select_observations(
        &self,
        _precursor_mz: f32,
        _mobility: MobilityFilter,
    ) -> Vec<(usize, ScanFilterOf<Self>)> {
        unimplemented!()
    }

    fn mz_index(&self) -> &MZIndex {
        unimplemented!()
    }

    fn rt_index(&self) -> &RTIndex {
        unimplemented!()
    }

    fn quadrupole_observations(&self) -> &[QuadrupoleObservation] {
        unimplemented!()
    }

    fn memory_footprint_bytes(&self) -> usize {
        0
    }

    fn observed_mobility(
        &self,
        _precursor_mz: f32,
        mobility: MobilityFilter,
        _fragment_mz: &[f32],
        _cycle_start: usize,
        _cycle_stop: usize,
        _mass_tolerance: f32,
    ) -> Option<f32> {
        let inside = |m: f32| match mobility {
            MobilityFilter::Any => true,
            MobilityFilter::Window {
                mobility,
                tolerance,
            } => (m - mobility).abs() <= tolerance,
        };
        let (weight, sum) = self
            .peaks
            .iter()
            .filter(|(m, _)| inside(*m))
            .fold((0.0, 0.0), |(w, s), (m, i)| (w + i, s + m * i));
        (weight > 0.0).then(|| sum / weight)
    }
}

fn refine(data: &PeaksAtMobility, search: MobilityFilter, refine_tolerance: f32) -> MobilityFilter {
    refined_mobility_filter(data, 500.0, search, &[600.0], 0, 10, 10.0, refine_tolerance)
}

fn search_window() -> MobilityFilter {
    MobilityFilter::Window {
        mobility: 1.0,
        tolerance: 0.04,
    }
}

#[test]
fn test_refined_window_is_centered_on_the_main_peak() {
    // Given: the main peak at 1.02 and a weaker interfering peak at 0.97 in the search window around 1.0
    let data = PeaksAtMobility {
        peaks: vec![(1.02, 100.0), (1.025, 50.0), (0.97, 30.0)],
    };

    // When: the window is refined to 0.015
    let refined = refine(&data, search_window(), 0.015);

    // Then: the refined window holds the main peak only
    let MobilityFilter::Window {
        mobility,
        tolerance,
    } = refined
    else {
        panic!("expected a window, got {refined:?}");
    };
    assert_eq!(tolerance, 0.015);
    assert!((mobility - (1.02 * 100.0 + 1.025 * 50.0) / 150.0).abs() < 1e-5);
}

#[test]
fn test_an_infinite_refine_tolerance_keeps_the_search_window() {
    // Given: peaks in the search window
    let data = PeaksAtMobility {
        peaks: vec![(1.02, 100.0)],
    };

    // When: the refine tolerance is infinite
    let refined = refine(&data, search_window(), f32::INFINITY);

    // Then: the search window is kept
    assert_eq!(refined, search_window());
}

#[test]
fn test_without_peaks_or_without_mobility_restriction_the_search_window_is_kept() {
    // Given: data without peaks in the search window, and data with peaks
    let empty = PeaksAtMobility { peaks: vec![] };
    let with_peaks = PeaksAtMobility {
        peaks: vec![(1.02, 100.0)],
    };

    // When: the windows are refined from a search window and from no mobility restriction
    let from_empty = refine(&empty, search_window(), 0.015);
    let from_any = refine(&with_peaks, MobilityFilter::Any, 0.015);

    // Then: both keep their search window
    assert_eq!(from_empty, search_window());
    assert_eq!(from_any, MobilityFilter::Any);
}
