//! Whether a candidate's fragments have signal in its apex cycle more often than chance explains.
//!
//! The peak of a weak precursor is one cycle wide and most of its fragments have no signal at all. What is left is
//! the number of library fragments with signal in the apex cycle. That number alone favours fragments at crowded m/z,
//! so each fragment gets its own chance rate: the share of the cycles away from the peak in which its m/z has signal.
//! The features measure the apex hits against these rates. They do not scale with intensity and use no labels.

use numpy::ndarray::Array2;

use crate::peak_group_scoring::feature_block::feature_block;
use crate::peak_group_scoring::utils::shares;

/// Cycles on each side of the apex in the XICs of this block
pub const HALF_WIDTH: usize = 10;
/// Cycles at least this far from the apex are flank cycles: they are outside the peak and give the chance rates
pub const FLANK_MIN_DISTANCE: usize = 3;
/// Added to the flank hits of a fragment, so that its chance rate is neither 0 nor 1
const CHANCE_PSEUDO_HITS: f64 = 0.5;
/// The tail probability of the apex hits is floored here before the log10
const MIN_TAIL_PROBABILITY: f64 = 1e-30;

feature_block! {
    /// The apex-coincidence features of one candidate.
    pub struct ApexCoincidenceFeatures {
        /// -log10 of the probability that at least the observed number of fragments hit the apex cycle by chance
        pub apex_coincidence: f32,
        /// summed -ln(chance rate) of the fragments with signal in the apex cycle
        pub apex_surprise: f32,
        /// share of the fragments with signal in the apex cycle
        pub apex_fraction: f32,
        /// share of the library intensity in fragments with signal in the apex cycle
        pub apex_lib_share: f32,
        /// `apex_lib_share` minus the share that the chance rates predict
        pub apex_lib_excess: f32,
        /// fragments with signal in the apex cycle and in a cycle next to it
        pub apex_num_persistent: f32,
        /// fragments with signal in the apex cycle or in a cycle next to it
        pub apex_num_near: f32,
        /// mean chance rate of the fragments
        pub flank_hit_rate: f32,
    }
}

/// The cycle range [start, stop) of the XICs of this block for a candidate with its apex at `cycle_center`.
pub fn cycle_range(cycle_center: usize, num_cycles: usize) -> (usize, usize) {
    (
        cycle_center.saturating_sub(HALF_WIDTH),
        (cycle_center + HALF_WIDTH + 1).min(num_cycles),
    )
}

/// The apex-coincidence features of one candidate.
///
/// `dense_xic` holds the fragment XICs (fragments x cycles) over `cycle_range`, `apex` is the column of the apex
/// cycle and `library_intensities` holds one value per fragment.
pub fn calculate_apex_coincidence_features(
    dense_xic: &Array2<f32>,
    apex: usize,
    library_intensities: &[f32],
) -> ApexCoincidenceFeatures {
    let (n, n_cycles) = dense_xic.dim();
    if n == 0 || apex >= n_cycles || library_intensities.len() != n {
        return ApexCoincidenceFeatures::default();
    }
    let hit = |fragment: usize, cycle: usize| dense_xic[[fragment, cycle]] > 0.0;
    let flank: Vec<usize> = (0..n_cycles)
        .filter(|&cycle| cycle.abs_diff(apex) >= FLANK_MIN_DISTANCE)
        .collect();
    let chance: Vec<f64> = (0..n)
        .map(|i| {
            let hits = flank.iter().filter(|&&cycle| hit(i, cycle)).count();
            (hits as f64 + CHANCE_PSEUDO_HITS) / (flank.len() as f64 + 2.0 * CHANCE_PSEUDO_HITS)
        })
        .collect();
    let at_apex: Vec<bool> = (0..n).map(|i| hit(i, apex)).collect();
    let next_to_apex: Vec<bool> = (0..n)
        .map(|i| (apex > 0 && hit(i, apex - 1)) || (apex + 1 < n_cycles && hit(i, apex + 1)))
        .collect();
    let num_at_apex = at_apex.iter().filter(|&&hit| hit).count();

    let library: Vec<f64> = library_intensities.iter().map(|&x| x as f64).collect();
    let library_share = shares(&library);
    let share_where = |weight: &dyn Fn(usize) -> f64| -> f64 {
        (0..n).map(|i| library_share[i] * weight(i)).sum()
    };
    let apex_lib_share = share_where(&|i| at_apex[i] as u8 as f64);

    ApexCoincidenceFeatures {
        apex_coincidence: -tail_probability(&chance, num_at_apex)
            .clamp(MIN_TAIL_PROBABILITY, 1.0)
            .log10() as f32,
        apex_surprise: (0..n)
            .filter(|&i| at_apex[i])
            .map(|i| -chance[i].ln())
            .sum::<f64>() as f32,
        apex_fraction: num_at_apex as f32 / n as f32,
        apex_lib_share: apex_lib_share as f32,
        apex_lib_excess: (apex_lib_share - share_where(&|i| chance[i])) as f32,
        apex_num_persistent: (0..n).filter(|&i| at_apex[i] && next_to_apex[i]).count() as f32,
        apex_num_near: (0..n).filter(|&i| at_apex[i] || next_to_apex[i]).count() as f32,
        flank_hit_rate: (chance.iter().sum::<f64>() / n as f64) as f32,
    }
}

/// Probability of at least `min_hits` hits among independent fragments with the hit probabilities `chance`
/// (the upper tail of the Poisson binomial distribution).
fn tail_probability(chance: &[f64], min_hits: usize) -> f64 {
    // distribution[k]: probability of k hits among the fragments seen so far
    let mut distribution = vec![0.0f64; chance.len() + 1];
    distribution[0] = 1.0;
    for (seen, &p) in chance.iter().enumerate() {
        for k in (1..=seen + 1).rev() {
            distribution[k] = distribution[k] * (1.0 - p) + distribution[k - 1] * p;
        }
        distribution[0] *= 1.0 - p;
    }
    distribution.iter().skip(min_hits).sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::peak_group_scoring::feature_block::FeatureBlock;

    /// XICs of `n_fragments` fragments over the full cycle range, apex in the middle, without signal
    fn empty_xic(n_fragments: usize) -> (Array2<f32>, usize) {
        (Array2::zeros((n_fragments, 2 * HALF_WIDTH + 1)), HALF_WIDTH)
    }

    #[test]
    fn test_tail_probability_is_the_binomial_tail_for_equal_chances() {
        // given
        let chance = [0.5; 3];

        // when / then
        assert!((tail_probability(&chance, 0) - 1.0).abs() < 1e-12);
        assert!((tail_probability(&chance, 2) - 0.5).abs() < 1e-12);
        assert!((tail_probability(&chance, 3) - 0.125).abs() < 1e-12);
    }

    #[test]
    fn test_apex_hits_on_quiet_traces_are_more_surprising_than_on_busy_traces() {
        // given: 4 of 6 fragments hit the apex cycle, once on quiet and once on busy traces
        let (mut quiet, apex) = empty_xic(6);
        for i in 0..4 {
            quiet[[i, apex]] = 100.0;
        }
        let mut busy = quiet.clone();
        for i in 0..6 {
            for cycle in (0..2 * HALF_WIDTH + 1).filter(|c| c.abs_diff(apex) >= FLANK_MIN_DISTANCE)
            {
                busy[[i, cycle]] = 100.0;
            }
        }
        let library = [1.0f32; 6];

        // when
        let quiet = calculate_apex_coincidence_features(&quiet, apex, &library);
        let busy = calculate_apex_coincidence_features(&busy, apex, &library);

        // then
        assert_eq!(quiet.apex_fraction, busy.apex_fraction);
        assert!(quiet.apex_coincidence > 4.0);
        assert!(busy.apex_coincidence < 0.1);
        assert!(quiet.apex_surprise > busy.apex_surprise);
        assert!(quiet.apex_lib_excess > 0.6);
        assert!(busy.apex_lib_excess < 0.0);
        assert!(quiet.flank_hit_rate < 0.05);
        assert!(busy.flank_hit_rate > 0.95);
    }

    #[test]
    fn test_counts_and_library_share_of_the_apex_fragments() {
        // given: fragment 0 at the apex only, fragment 1 at the apex and next to it, fragment 2 next to it only
        let (mut xic, apex) = empty_xic(4);
        xic[[0, apex]] = 1.0;
        xic[[1, apex]] = 1.0;
        xic[[1, apex + 1]] = 1.0;
        xic[[2, apex - 1]] = 1.0;
        let library = [4.0f32, 3.0, 2.0, 1.0];

        // when
        let features = calculate_apex_coincidence_features(&xic, apex, &library);

        // then
        assert_eq!(features.apex_fraction, 0.5);
        assert!((features.apex_lib_share - 0.7).abs() < 1e-6);
        assert_eq!(features.apex_num_persistent, 1.0);
        assert_eq!(features.apex_num_near, 3.0);
    }

    #[test]
    fn test_no_signal_and_an_apex_at_the_run_start_give_finite_features() {
        // given: an apex in the first cycle of the run, so that the XICs start at the apex
        let (start, stop) = cycle_range(0, 100);
        let xic = Array2::<f32>::zeros((3, stop - start));

        // when
        let features = calculate_apex_coincidence_features(&xic, 0, &[1.0, 1.0, 1.0]);

        // then
        assert_eq!((start, stop), (0, HALF_WIDTH + 1));
        assert!(features.apex_coincidence.abs() < 1e-6);
        assert_eq!(features.apex_fraction, 0.0);
        assert!(features.values().iter().all(|value| value.is_finite()));
    }

    #[test]
    fn test_mismatched_inputs_give_the_default() {
        // given
        let (xic, apex) = empty_xic(2);

        // when / then
        assert_eq!(
            calculate_apex_coincidence_features(&xic, apex, &[1.0]),
            ApexCoincidenceFeatures::default()
        );
        assert_eq!(
            calculate_apex_coincidence_features(&xic, 2 * HALF_WIDTH + 1, &[1.0, 1.0]),
            ApexCoincidenceFeatures::default()
        );
    }
}
