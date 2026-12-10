//! How far down the ranking by evidence weight the targets still outnumber the decoys.
//!
//! Among the precursors with the highest evidence weights there are far more targets than decoys. Further down
//! their numbers become alike, and from there on a precursor is as likely noise as a decoy is. The q-value says
//! how far that is: the share of noise among the targets down to a weight, estimated by the decoys.

/// The highest evidence weight among the candidates of a precursor.
pub struct PrecursorWeight {
    pub weight: f64,
    pub is_decoy: bool,
}

/// The lowest weight down to which the q-value is at most `max_q_value`, or None if it is nowhere.
///
/// The q-value down to a weight is the number of decoys with at least that weight divided by the number of
/// targets, relative to their numbers among all `precursors`: a ranking that tells nothing has a q-value of 1.
pub fn lowest_weight_within(mut precursors: Vec<PrecursorWeight>, max_q_value: f64) -> Option<f64> {
    // Of precursors with the same weight the decoys come first, so that a tie never lowers the q-value.
    precursors.sort_unstable_by(|a, b| {
        b.weight
            .total_cmp(&a.weight)
            .then(b.is_decoy.cmp(&a.is_decoy))
    });
    let num_all_decoys = precursors.iter().filter(|p| p.is_decoy).count();
    let num_all_targets = precursors.len() - num_all_decoys;

    let mut num_targets = 0;
    let mut num_decoys = 0;
    let mut lowest_weight = None;
    for precursor in &precursors {
        if precursor.is_decoy {
            num_decoys += 1;
        } else {
            num_targets += 1;
        }
        // decoys / targets <= max_q_value * all decoys / all targets, without a division by zero
        if (num_decoys * num_all_targets) as f64
            <= max_q_value * (num_targets * num_all_decoys) as f64
        {
            lowest_weight = Some(precursor.weight);
        }
    }
    lowest_weight
}

#[cfg(test)]
mod tests {
    use super::{lowest_weight_within, PrecursorWeight};

    fn precursors(weights_and_decoy_flags: &[(f64, bool)]) -> Vec<PrecursorWeight> {
        weights_and_decoy_flags
            .iter()
            .map(|&(weight, is_decoy)| PrecursorWeight { weight, is_decoy })
            .collect()
    }

    #[test]
    fn test_lowest_weight_is_where_the_decoys_reach_the_allowed_share() {
        // given: 4 targets above the first decoy, then targets and decoys in turn
        let precursors = precursors(&[
            (9.0, false),
            (8.0, false),
            (7.0, false),
            (6.0, false),
            (5.0, true),
            (4.0, false),
            (3.0, true),
            (2.0, true),
            (1.0, true),
        ]);

        // when: 5 targets and 4 decoys, so a q-value of 0.4 allows 0.32 decoys for each target
        let lowest_weight = lowest_weight_within(precursors, 0.4);

        // then: down to weight 4 there is 1 decoy for 5 targets, below there are 2
        assert_eq!(lowest_weight, Some(4.0));
    }

    #[test]
    fn test_lowest_weight_is_none_when_the_decoys_lead() {
        // given
        let precursors = precursors(&[(2.0, true), (1.0, false), (0.0, true)]);

        // when / then: 1 target and 2 decoys, so a q-value of 0.4 allows 0.8 decoys for the target
        assert_eq!(lowest_weight_within(precursors, 0.4), None);
    }

    #[test]
    fn test_lowest_weight_puts_a_decoy_before_a_target_of_the_same_weight() {
        // given
        let precursors = precursors(&[(2.0, false), (1.0, false), (1.0, true), (0.0, true)]);

        // when / then: at weight 1 the decoy counts before the target
        assert_eq!(lowest_weight_within(precursors, 0.4), Some(2.0));
    }
}
