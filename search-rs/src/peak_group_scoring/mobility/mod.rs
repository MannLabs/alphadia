//! The ion mobility that scoring reports of a candidate on data with ion mobility: where its fragments are, and how
//! wide their mobility peak is. The calibration fits the library mobility and the selection window on them.

use numpy::ndarray::{Array1, Axis};

use crate::traits::Mobilograms;

#[cfg(test)]
mod tests;

/// Cycles on each side of the apex that the mobilograms sum.
pub const APEX_HALF_WIDTH: usize = 1;
/// Standard deviation in scans of the Gaussian that smooths the mobilograms. A scan holds only a few ions.
const SMOOTHING_SIGMA_SCANS: f32 = 2.0;

/// The cycles of the mobilograms: the apex and `APEX_HALF_WIDTH` cycles on each side, within the candidate.
pub fn apex_cycles(cycle_start: usize, cycle_center: usize, cycle_stop: usize) -> (usize, usize) {
    (
        cycle_center
            .saturating_sub(APEX_HALF_WIDTH)
            .max(cycle_start),
        (cycle_center + APEX_HALF_WIDTH + 1).min(cycle_stop),
    )
}

/// The width in 1/K0 of the scans at or above half the maximum of the smoothed, summed fragment mobilogram. None with
/// fewer than two scans or without fragment signal.
pub fn observed_fwhm(mobilograms: &Mobilograms) -> Option<f32> {
    let num_scans = mobilograms.mobility.len();
    if num_scans < 2 {
        return None;
    }
    let summed = smooth(&mobilograms.fragments.sum_axis(Axis(0)));
    let maximum = summed.iter().copied().fold(0.0, f32::max);
    if maximum <= 0.0 {
        return None;
    }
    let above = summed
        .iter()
        .filter(|&&value| value >= 0.5 * maximum)
        .count();
    let scan_width = (mobilograms.mobility[0] - mobilograms.mobility[num_scans - 1]).abs()
        / (num_scans - 1) as f32;
    Some(above as f32 * scan_width)
}

/// `values` convolved with a Gaussian of `SMOOTHING_SIGMA_SCANS`, with the same length. Scans outside count as 0.
fn smooth(values: &Array1<f32>) -> Array1<f32> {
    let radius = (3.0 * SMOOTHING_SIGMA_SCANS).ceil() as isize;
    let kernel: Vec<f32> = (-radius..=radius)
        .map(|x| (-0.5 * (x as f32 / SMOOTHING_SIGMA_SCANS).powi(2)).exp())
        .collect();
    let kernel_sum: f32 = kernel.iter().sum();
    let len = values.len() as isize;
    (0..len)
        .map(|i| {
            kernel
                .iter()
                .zip(i - radius..)
                .filter(|(_, j)| (0..len).contains(j))
                .map(|(weight, j)| weight * values[j as usize])
                .sum::<f32>()
                / kernel_sum
        })
        .collect()
}
