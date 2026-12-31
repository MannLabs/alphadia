//! The ion mobility features of the selection ranker, for data with ion mobility.
//!
//! Selection extracts the fragment traces of a precursor in ion mobility bins, and gives every peak the mobility
//! window that scores best at its apex (`algorithm::best_window_score`). The features say how well that window holds
//! the signal of the peak: how far the signal is from the library mobility, how much of it lies in the window, how
//! many fragments are strongest there, and how wide the mobility peak is.
//!
//! The pretrained ranker has no inputs for them. The fit to the run learns their weights from zero (`ranker`).

use std::ops::Range;

use numpy::ndarray::{s, Array3, Axis};

/// Cycles on each side of the apex whose signal is summed.
const APEX_HALF_WIDTH: usize = 1;
/// The mobility peak is as wide as the bins with at least this share of the signal of the strongest bin.
const WIDTH_HEIGHT: f32 = 0.5;

/// The names of the features in the order of `MobilityFeatures`.
pub const NAMES: [&str; 4] = [
    "mobility_error",
    "mobility_share",
    "mobility_agreement",
    "mobility_width",
];
/// The position of `mobility_error` (1/K0) in `NAMES`, from which the ranker derives its mobility error inputs.
pub const MOBILITY_ERROR: usize = 0;

/// The mobility features of one peak, see `NAMES`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MobilityFeatures(pub [f32; NAMES.len()]);

/// The mobility features of the peak with its apex at cycle `apex` of `xics` in the mobility bins `window`.
///
/// `xics` holds the fragment traces per mobility bin (bins x fragments x cycles), and `bin_mobility` the mobility of
/// the centre of every bin in 1/K0, NaN for a bin without scans. The signal of a bin is the sum of its fragment traces
/// around the apex, weighted by `library_intensity`. A precursor without a library mobility (NaN) has no mobility
/// error.
pub fn mobility_features(
    xics: &Array3<f32>,
    bin_mobility: &[f32],
    window: &Range<usize>,
    apex: usize,
    library_intensity: &[f32],
    library_mobility: f32,
) -> MobilityFeatures {
    let (num_bins, _, num_cycles) = xics.dim();
    let cycles = apex.saturating_sub(APEX_HALF_WIDTH)..(apex + APEX_HALF_WIDTH + 1).min(num_cycles);
    // bins x fragments
    let at_apex = xics.slice(s![.., .., cycles]).sum_axis(Axis(2));
    let mut signal = vec![0f32; num_bins];
    let (mut agreeing, mut seen) = (0.0, 0.0);
    for (fragment, &weight) in library_intensity.iter().enumerate() {
        let heights = at_apex.column(fragment);
        let (mut strongest, mut highest) = (0, 0.0);
        for (bin, &height) in heights.iter().enumerate() {
            signal[bin] += weight * height;
            if height > highest {
                (strongest, highest) = (bin, height);
            }
        }
        if highest > 0.0 {
            seen += weight;
            if window.contains(&strongest) {
                agreeing += weight;
            }
        }
    }
    let total: f32 = signal.iter().sum();
    let highest = signal.iter().copied().fold(0.0, f32::max);
    if total <= 0.0 {
        return MobilityFeatures([0.0; NAMES.len()]);
    }

    // The window moves in steps of a bin. The centre of the signal in the window and the bins next to it locates the
    // peak more finely.
    let near = window.start.saturating_sub(1)..(window.end + 1).min(num_bins);
    let (mut weighted_mobility, mut weight) = (0.0, 0.0);
    for bin in near {
        if !bin_mobility[bin].is_nan() {
            weighted_mobility += signal[bin] * bin_mobility[bin];
            weight += signal[bin];
        }
    }
    let error = if weight > 0.0 && !library_mobility.is_nan() {
        (weighted_mobility / weight - library_mobility).abs()
    } else {
        0.0
    };
    let width = signal
        .iter()
        .filter(|&&height| height >= WIDTH_HEIGHT * highest)
        .count();
    MobilityFeatures([
        error,
        signal[window.clone()].iter().sum::<f32>() / total,
        if seen > 0.0 { agreeing / seen } else { 0.0 },
        width as f32,
    ])
}

#[cfg(test)]
mod tests;
