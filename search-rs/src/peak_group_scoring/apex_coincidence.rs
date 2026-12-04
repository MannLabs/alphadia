//! Whether the fragments of a candidate have signal in its apex cycle more often than chance explains.
//!
//! The peak of a weak precursor is one cycle wide, and most of its fragments have no signal. The co-elution features
//! then have no traces to correlate. The evidence that remains is the number of fragments with signal in the apex
//! cycle. That number favours fragments at crowded m/z. Each fragment thus gets its own chance rate: the share of the
//! cycles away from the peak in which its m/z has signal.
//!
//! The features are made for narrow peaks. A peak wider than FLANK_MIN_DISTANCE cycles has signal in its own flank
//! cycles, which raises its chance rates, so the features give it less evidence than it has. The other blocks score
//! such peaks.
//!
//! The features depend on the candidate alone. They use no labels.

use numpy::ndarray::Array2;

use crate::peak_group_scoring::feature_block::feature_block;
use crate::peak_group_scoring::utils::shares;

/// Cycles on each side of the apex in the XICs of this block
pub const HALF_WIDTH: usize = 10;
/// Cycles at least this far from the apex are flank cycles. They are outside the peak and give the chance rates.
pub const FLANK_MIN_DISTANCE: usize = 3;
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

/// The cycle range [start, stop) of the XICs of this block for a candidate with its apex at `cycle_center`.
pub fn cycle_range(cycle_center: usize, num_cycles: usize) -> (usize, usize) {
    debug_assert!(cycle_center < num_cycles, "the apex is outside the run");
    let stop = (cycle_center + HALF_WIDTH + 1).min(num_cycles);
    (cycle_center.saturating_sub(HALF_WIDTH).min(stop), stop)
}

/// The apex-coincidence features of one candidate.
///
/// `dense_xic` holds the fragment XICs (fragments x cycles) over `cycle_range`. `apex` is the column of the apex
/// cycle. `library_intensities` holds one value per fragment.
pub fn calculate_apex_coincidence_features(
    dense_xic: &Array2<f32>,
    apex: usize,
    library_intensities: &[f32],
) -> ApexCoincidenceFeatures {
    let (n, n_cycles) = dense_xic.dim();
    if n == 0 || apex >= n_cycles || library_intensities.len() != n {
        return ApexCoincidenceFeatures::default();
    }
    let flank: Vec<usize> = (0..n_cycles)
        .filter(|&cycle| cycle.abs_diff(apex) >= FLANK_MIN_DISTANCE)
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
mod tests {
    use super::*;
    use crate::peak_group_scoring::feature_block::FeatureBlock;

    /// XICs without signal over the full cycle range, and the column of the apex
    fn empty_xic(n_fragments: usize) -> (Array2<f32>, usize) {
        (Array2::zeros((n_fragments, 2 * HALF_WIDTH + 1)), HALF_WIDTH)
    }

    #[test]
    fn test_tail_probability_is_the_binomial_tail_for_equal_chances() {
        // Given: three fragments with a chance rate of one half
        let chance = [0.5; 3];

        // When: the probability of at least 0, 2 and 3 hits is calculated
        let at_least_0 = tail_probability(&chance, 0);
        let at_least_2 = tail_probability(&chance, 2);
        let at_least_3 = tail_probability(&chance, 3);

        // Then: the probabilities are those of the binomial distribution
        assert!((at_least_0 - 1.0).abs() < 1e-12);
        assert!((at_least_2 - 0.5).abs() < 1e-12);
        assert!((at_least_3 - 0.125).abs() < 1e-12);
    }

    #[test]
    fn test_apex_hits_on_quiet_traces_are_stronger_evidence_than_on_busy_traces() {
        // Given: 4 of 6 fragments with signal in the apex cycle, on traces without and with signal in every flank cycle
        let (mut quiet_xic, apex) = empty_xic(6);
        for i in 0..4 {
            quiet_xic[[i, apex]] = 100.0;
        }
        let mut busy_xic = quiet_xic.clone();
        for i in 0..6 {
            for cycle in (0..2 * HALF_WIDTH + 1).filter(|c| c.abs_diff(apex) >= FLANK_MIN_DISTANCE)
            {
                busy_xic[[i, cycle]] = 100.0;
            }
        }
        let library = [1.0f32; 6];

        // When: the features of the two candidates are calculated
        let quiet = calculate_apex_coincidence_features(&quiet_xic, apex, &library);
        let busy = calculate_apex_coincidence_features(&busy_xic, apex, &library);

        // Then: only the quiet traces give evidence
        assert!(quiet.apex_coincidence > 4.0);
        assert!(busy.apex_coincidence < 0.1);
        assert!(quiet.apex_lib_excess > 0.6);
        assert!(busy.apex_lib_excess < 0.0);
        assert!(quiet.flank_hit_rate < 0.05);
        assert!(busy.flank_hit_rate > 0.95);
    }

    #[test]
    fn test_apex_lib_excess_weights_the_fragments_by_library_intensity() {
        // Given: the two fragments of highest library intensity with signal in the apex cycle only
        let (mut xic, apex) = empty_xic(4);
        xic[[0, apex]] = 1.0;
        xic[[1, apex]] = 1.0;
        let library = [4.0f32, 3.0, 2.0, 1.0];

        // When: the features are calculated
        let features = calculate_apex_coincidence_features(&xic, apex, &library);

        // Then: the excess is the library share of the two fragments minus the share that chance predicts
        let chance = CHANCE_PSEUDO_HITS / (16.0 + 2.0 * CHANCE_PSEUDO_HITS);
        assert!((features.apex_lib_excess as f64 - (0.7 - chance)).abs() < 1e-6);
        assert!((features.flank_hit_rate as f64 - chance).abs() < 1e-6);
    }

    #[test]
    fn test_an_apex_in_the_first_cycle_of_the_run_gives_finite_features() {
        // Given: XICs without signal that start at the apex
        let (cycle_start, cycle_stop) = cycle_range(0, 100);
        let xic = Array2::<f32>::zeros((3, cycle_stop - cycle_start));

        // When: the features are calculated
        let features = calculate_apex_coincidence_features(&xic, 0, &[1.0, 1.0, 1.0]);

        // Then: no hits give no evidence, and every feature is finite
        assert_eq!((cycle_start, cycle_stop), (0, HALF_WIDTH + 1));
        assert!(features.apex_coincidence.abs() < 1e-6);
        assert!(features.values().iter().all(|value| value.is_finite()));
    }

    #[test]
    fn test_inputs_that_do_not_match_give_the_default() {
        // Given: XICs of two fragments
        let (xic, apex) = empty_xic(2);

        // When: the library intensities have a different length, or the apex is outside the XICs
        let wrong_length = calculate_apex_coincidence_features(&xic, apex, &[1.0]);
        let apex_outside =
            calculate_apex_coincidence_features(&xic, 2 * HALF_WIDTH + 1, &[1.0, 1.0]);

        // Then: the features are the default
        assert_eq!(wrong_length, ApexCoincidenceFeatures::default());
        assert_eq!(apex_outside, ApexCoincidenceFeatures::default());
    }
}
