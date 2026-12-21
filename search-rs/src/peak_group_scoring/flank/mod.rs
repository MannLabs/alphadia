//! The context window of a candidate and its flank cycles.
//!
//! The detection block and the apex-coincidence block compare the signal at the apex with the signal away from the
//! peak. Both read the fragment XICs over one context window around the apex. The cycles of the window at least the
//! flank distance from the apex are flank cycles. They are outside the peak and give the background hit rate of each
//! fragment.
//!
//! With the calibrated peak width of the run, the widths follow the peaks of the run, so short and long gradients get
//! the same share of their peaks as flank.

use numpy::ndarray::Array2;

/// Cycles on each side of the apex in the context window, without a calibrated peak width
pub const HALF_WIDTH: usize = 10;
/// The flank distance in cycles, without a calibrated peak width
pub const FLANK_MIN_DISTANCE: usize = 3;
/// With a calibrated peak width: the half width in FWHM. With an FWHM of 2.5 cycles, this gives HALF_WIDTH.
const HALF_WIDTH_FWHM: f32 = 4.0;
/// With a calibrated peak width: the flank distance in FWHM. 1.2 FWHM (about 2.8 sigma) is below 2 % of the apex of
/// a Gaussian peak. With an FWHM of 2.5 cycles, this gives FLANK_MIN_DISTANCE.
const FLANK_MIN_DISTANCE_FWHM: f32 = 1.2;

/// The peak width in cycles (`fwhm_rt` and `cycle_time` in seconds). None keeps the fixed widths.
/// Panics on an infinite width, which only a cycle time of 0 gives.
pub fn fwhm_cycles(fwhm_rt: Option<f32>, cycle_time: f32) -> Option<f32> {
    let fwhm_cycles = fwhm_rt? / cycle_time;
    assert!(
        fwhm_cycles.is_finite(),
        "the peak width of {fwhm_rt:?} s gives {fwhm_cycles} cycles at a cycle time of {cycle_time} s"
    );
    (fwhm_cycles > 0.0).then_some(fwhm_cycles)
}

/// The flank distance; at least 1, so that each side of the apex has a flank.
pub fn flank_min_distance(fwhm_cycles: Option<f32>) -> usize {
    fwhm_cycles.map_or(FLANK_MIN_DISTANCE, |fwhm_cycles| {
        ((FLANK_MIN_DISTANCE_FWHM * fwhm_cycles).round() as usize).max(1)
    })
}

/// The half width; at least the flank distance, so that the context window holds flank cycles.
pub fn half_width(fwhm_cycles: Option<f32>) -> usize {
    fwhm_cycles.map_or(HALF_WIDTH, |fwhm_cycles| {
        ((HALF_WIDTH_FWHM * fwhm_cycles).round() as usize)
            .max(flank_min_distance(Some(fwhm_cycles)))
    })
}

/// The context window of a candidate: the cycles [start, stop) around its apex, for `fwhm_cycles`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContextWindow {
    pub start: usize,
    pub stop: usize,
    pub flank_min_distance: usize,
}

impl ContextWindow {
    /// The context window around `cycle_center` in a run of `num_cycles` cycles.
    pub fn around(cycle_center: usize, fwhm_cycles: Option<f32>, num_cycles: usize) -> Self {
        debug_assert!(cycle_center < num_cycles, "the apex is outside the run");
        let half_width = half_width(fwhm_cycles);
        // a very wide peak gives a half width near usize::MAX
        let stop = cycle_center
            .saturating_add(half_width)
            .saturating_add(1)
            .min(num_cycles);
        Self {
            start: cycle_center.saturating_sub(half_width).min(stop),
            stop,
            flank_min_distance: flank_min_distance(fwhm_cycles),
        }
    }
}

/// The fragment XICs of a candidate over its context window, and the flank hits of each fragment.
pub struct ContextXic {
    /// fragment XICs: fragments x cycles
    pub dense_xic: Array2<f32>,
    /// the column of the apex cycle
    pub apex: usize,
    flank_min_distance: usize,
    /// flank cycles with signal, per fragment
    pub flank_hits: Vec<u32>,
}

impl ContextXic {
    /// The context XIC `dense_xic` with the apex at column `apex`.
    pub fn new(dense_xic: Array2<f32>, apex: usize, flank_min_distance: usize) -> Self {
        let mut context = Self {
            dense_xic,
            apex,
            flank_min_distance,
            flank_hits: Vec::new(),
        };
        context.flank_hits = (context.dense_xic.rows().into_iter())
            .map(|row| context.flank_cols().filter(|&col| row[col] > 0.0).count() as u32)
            .collect();
        context
    }

    /// The columns at least the flank distance from the apex.
    fn flank_cols(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.dense_xic.ncols()).filter(|col| col.abs_diff(self.apex) >= self.flank_min_distance)
    }

    /// The number of flank cycles.
    pub fn flank_cycles(&self) -> u32 {
        self.flank_cols().count() as u32
    }

    /// The intensities of all flank hits.
    pub fn flank_hit_intensities(&self) -> Vec<f32> {
        self.flank_cols()
            .flat_map(|col| {
                self.dense_xic
                    .column(col)
                    .into_iter()
                    .copied()
                    .filter(|&v| v > 0.0)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests;
