//! The mobility window of a candidate around its observed ion mobility.
//!
//! The library mobility, even after calibration, misses the observed mobility by more than the width of the mobility
//! peak. The search window around it is thus wider than the peak, and holds signal of other co-isolated ions. Once a
//! candidate has a peak group, its observed mobility is known, and a window of the peak width around it holds the
//! signal of the candidate with less interference.

use crate::candidate::Candidate;
use crate::traits::{DIADataTrait, MobilityFilter};

#[cfg(test)]
mod tests;

/// Number of mean-shift steps from the search window to the refined window.
const MEAN_SHIFT_STEPS: usize = 2;

/// The mobility window of `refine_tolerance` around the observed mobility of the fragments `fragment_mz` in the cycles
/// `cycle_start..cycle_stop`.
///
/// The observed mobility is the intensity-weighted mean mobility of the peaks in the search window `search`, followed
/// by `MEAN_SHIFT_STEPS` means in the window of `refine_tolerance` around the last mean. This keeps the window on the
/// main peak when other ions fall into the search window. The result is `search` for data without ion mobility, for a
/// precursor without a library mobility, or when the search window has no peaks.
#[allow(clippy::too_many_arguments)]
pub fn refined_mobility_filter<T: DIADataTrait>(
    dia_data: &T,
    precursor_mz: f32,
    search: MobilityFilter,
    fragment_mz: &[f32],
    cycle_start: usize,
    cycle_stop: usize,
    mass_tolerance: f32,
    refine_tolerance: f32,
) -> MobilityFilter {
    if search == MobilityFilter::Any {
        // The library has no mobility for this precursor, so there is nothing to refine around.
        return search;
    }
    let observed = |filter| {
        dia_data.observed_mobility(
            precursor_mz,
            filter,
            fragment_mz,
            cycle_start,
            cycle_stop,
            mass_tolerance,
        )
    };
    let Some(mut mobility) = observed(search) else {
        return search;
    };
    for _ in 0..MEAN_SHIFT_STEPS {
        match observed(MobilityFilter::Window {
            mobility,
            tolerance: refine_tolerance,
        }) {
            Some(shifted) => mobility = shifted,
            None => break,
        }
    }
    MobilityFilter::Window {
        mobility,
        tolerance: refine_tolerance,
    }
}

/// The mobility window that selection chose for `candidate`, or `search` if selection chose none.
pub fn candidate_mobility_filter<T: DIADataTrait>(
    dia_data: &T,
    candidate: &Candidate,
    search: MobilityFilter,
) -> MobilityFilter {
    if candidate.scan_stop <= candidate.scan_start {
        return search;
    }
    dia_data
        .scans_mobility_filter(candidate.scan_start..candidate.scan_stop)
        .unwrap_or(search)
}
