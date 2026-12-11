//! Whether the fragments of a candidate have signal in its apex cycle more often than chance explains.
//!
//! The peak of a weak precursor is one cycle wide, and most of its fragments have no signal. The co-elution features
//! then have no traces to correlate. The evidence that remains is the number of fragments with signal in the apex
//! cycle. That number favours fragments at crowded m/z. Each fragment thus gets its own chance rate: the share of the
//! cycles away from the peak in which its m/z has signal.
//!
//! The features are made for narrow peaks. A peak wider than the flank distance (`Widths`) has signal in its own
//! flank cycles, which raises its chance rates, so the features give it less evidence than it has. The other blocks
//! score such peaks. With the calibrated peak width of the run, the flank distance follows the peaks of the run, so
//! short and long gradients get the same share of their peaks as flank.
//!
//! The features depend on the candidate alone. They use no labels.

use numpy::ndarray::Array2;

use crate::peak_group_scoring::feature_block::feature_block;
use crate::peak_group_scoring::utils::shares;

/// Cycles on each side of the apex in the XICs of this block, without a calibrated peak width
pub const HALF_WIDTH: usize = 10;
/// Cycles at least this far from the apex are flank cycles, without a calibrated peak width. They are outside the peak
/// and give the chance rates.
pub const FLANK_MIN_DISTANCE: usize = 3;
/// With a calibrated peak width: the half width in FWHM. With an FWHM of 2.5 cycles, this gives HALF_WIDTH.
const HALF_WIDTH_FWHM: f32 = 4.0;
/// With a calibrated peak width: the flank distance in FWHM. 1.2 FWHM is about 2.8 sigma of a Gaussian peak, where it
/// is below 2 % of its apex, so a peak of that width has almost no signal in the flank. With an FWHM of 2.5 cycles,
/// this gives FLANK_MIN_DISTANCE.
const FLANK_MIN_DISTANCE_FWHM: f32 = 1.2;
/// Added to the flank hits of a fragment, so that its chance rate is neither 0 nor 1
const CHANCE_PSEUDO_HITS: f64 = 0.5;
/// Lower limit of the tail probability of the apex hits before the log10
const MIN_TAIL_PROBABILITY: f64 = 1e-30;

feature_block! {
    /// The apex-coincidence features of one candidate.
    pub struct ApexCoincidenceFeatures {
        /// -log10 of the probability that at least the observed number of fragments have signal in the apex cycle
        /// by chance
        pub apex_coincidence: f32,
        /// share of the library intensity in fragments with signal in the apex cycle, minus the share that the
        /// chance rates predict
        pub apex_lib_excess: f32,
        /// mean chance rate of the fragments
        pub flank_hit_rate: f32,
    }
}

/// The cycles that this block reads around the apex of a candidate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Widths {
    /// cycles on each side of the apex in the XICs of this block
    pub half_width: usize,
    /// cycles at least this far from the apex are flank cycles, which give the chance rates
    pub flank_min_distance: usize,
}

impl Default for Widths {
    fn default() -> Self {
        Self {
            half_width: HALF_WIDTH,
            flank_min_distance: FLANK_MIN_DISTANCE,
        }
    }
}

impl Widths {
    /// The widths for the calibrated peak width `fwhm_rt` and the mean cycle time `cycle_time`, both in seconds.
    /// The widths are rounded to whole cycles. The fixed widths (`Default`) without `fwhm_rt`, or if a value is not
    /// positive. There is at least one flank cycle on each side of the apex.
    pub fn new(fwhm_rt: Option<f32>, cycle_time: f32) -> Self {
        match fwhm_rt {
            Some(fwhm_rt) if fwhm_rt > 0.0 && cycle_time > 0.0 => {
                let fwhm_cycles = fwhm_rt / cycle_time;
                let flank_min_distance =
                    ((FLANK_MIN_DISTANCE_FWHM * fwhm_cycles).round() as usize).max(1);
                let half_width =
                    ((HALF_WIDTH_FWHM * fwhm_cycles).round() as usize).max(flank_min_distance);
                Self {
                    half_width,
                    flank_min_distance,
                }
            }
            _ => Self::default(),
        }
    }

    /// The cycle range [start, stop) of the XICs of this block for a candidate with its apex at `cycle_center`.
    pub fn cycle_range(&self, cycle_center: usize, num_cycles: usize) -> (usize, usize) {
        debug_assert!(cycle_center < num_cycles, "the apex is outside the run");
        let stop = (cycle_center + self.half_width + 1).min(num_cycles);
        (cycle_center.saturating_sub(self.half_width).min(stop), stop)
    }
}

/// The apex-coincidence features of one candidate.
///
/// `dense_xic` holds the fragment XICs (fragments x cycles) over `Widths::cycle_range`. `apex` is the column of the
/// apex cycle. `library_intensities` holds one value per fragment. Cycles at least `flank_min_distance` from the apex
/// give the chance rates.
pub fn calculate_apex_coincidence_features(
    dense_xic: &Array2<f32>,
    apex: usize,
    library_intensities: &[f32],
    flank_min_distance: usize,
) -> ApexCoincidenceFeatures {
    let (n, n_cycles) = dense_xic.dim();
    if n == 0 || apex >= n_cycles || library_intensities.len() != n {
        return ApexCoincidenceFeatures::default();
    }
    let flank: Vec<usize> = (0..n_cycles)
        .filter(|&cycle| cycle.abs_diff(apex) >= flank_min_distance)
        .collect();
    let chance: Vec<f64> = (0..n)
        .map(|i| {
            let hits = flank
                .iter()
                .filter(|&&cycle| dense_xic[[i, cycle]] > 0.0)
                .count();
            (hits as f64 + CHANCE_PSEUDO_HITS) / (flank.len() as f64 + 2.0 * CHANCE_PSEUDO_HITS)
        })
        .collect();
    let at_apex: Vec<bool> = (0..n).map(|i| dense_xic[[i, apex]] > 0.0).collect();
    let num_at_apex = at_apex.iter().filter(|&&hit| hit).count();

    let library: Vec<f64> = library_intensities.iter().map(|&x| x as f64).collect();
    let library_share = shares(&library);
    let share_at_apex: f64 = (0..n)
        .filter(|&i| at_apex[i])
        .map(|i| library_share[i])
        .sum();
    let share_by_chance: f64 = (0..n).map(|i| library_share[i] * chance[i]).sum();

    ApexCoincidenceFeatures {
        apex_coincidence: -tail_probability(&chance, num_at_apex)
            .clamp(MIN_TAIL_PROBABILITY, 1.0)
            .log10() as f32,
        apex_lib_excess: (share_at_apex - share_by_chance) as f32,
        flank_hit_rate: (chance.iter().sum::<f64>() / n as f64) as f32,
    }
}

/// Probability of at least `min_hits` hits among independent fragments with the hit probabilities `chance`
/// (the upper tail of the Poisson binomial distribution).
fn tail_probability(chance: &[f64], min_hits: usize) -> f64 {
    let mut probability_of_hits = vec![0.0f64; chance.len() + 1];
    probability_of_hits[0] = 1.0;
    for (seen, &p) in chance.iter().enumerate() {
        for k in (1..=seen + 1).rev() {
            probability_of_hits[k] =
                probability_of_hits[k] * (1.0 - p) + probability_of_hits[k - 1] * p;
        }
        probability_of_hits[0] *= 1.0 - p;
    }
    probability_of_hits.iter().skip(min_hits).sum()
}

#[cfg(test)]
mod tests;
