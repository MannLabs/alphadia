//! The cutoff of the selection score: how far down the ranking the targets still outnumber the decoys.
//!
//! Among the precursors with the highest selection scores there are far more targets than decoys. Further down
//! their numbers become alike, and from there on a target is as likely noise as a decoy is. The q-value says how
//! far that is: the share of noise among the targets down to a score, estimated by the decoys. Selection keeps the
//! candidates down to the score at which the q-value reaches a maximum.
//!
//! The cutoff rests on all precursors above it, so it is nearly the same in every search of a file, unlike a cutoff
//! taken from the weakest precursors that the calibration identified.

use std::collections::HashMap;
use std::fmt;

/// A cutoff holds only if at least this share of the best peaks of the high-confidence precursors is above it. It
/// is not asked to keep all of them: about 1 % of the high-confidence precursors are false, and those are anywhere in
/// the ranking.
const MIN_SHARE_OF_HIGH_CONFIDENCE: f64 = 0.98;

/// A peak of a precursor of the sample, with its selection score.
#[derive(Clone, Copy, Debug)]
pub struct SampledScore {
    pub score: f32,
    /// the index of the precursor in the library
    pub precursor: usize,
    pub is_decoy: bool,
}

/// How far down the ranking selection keeps candidates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CutoffLimits {
    /// the candidates are kept down to the score at which the q-value of the precursors reaches this value
    pub max_q_value: f64,
    /// at most this share of the sampled peaks is kept, or None for no limit
    pub max_share_of_peaks: Option<f64>,
}

/// The cutoff of the selection score, with the numbers of sampled peaks it was chosen from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QValueCutoff {
    /// a kept candidate has a score above it; None keeps every candidate
    pub cutoff: Option<f32>,
    pub num_sampled: usize,
    /// the number of sampled peaks down to the maximum q-value
    pub num_within_q_value: usize,
    /// the number of sampled peaks down to `MIN_SHARE_OF_HIGH_CONFIDENCE` of the high-confidence precursors
    pub num_for_high_confidence: usize,
    pub num_kept: usize,
}

impl fmt::Display for QValueCutoff {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let cutoff = self
            .cutoff
            .map_or("none".to_string(), |cutoff| format!("{cutoff:.3}"));
        write!(
            f,
            "{} sampled candidates are within the q-value, {} hold {MIN_SHARE_OF_HIGH_CONFIDENCE} of the \
             high-confidence precursors; the cutoff {cutoff} keeps {} of {} sampled candidates",
            self.num_within_q_value, self.num_for_high_confidence, self.num_kept, self.num_sampled
        )
    }
}

/// The cutoff that keeps the sampled peaks down to the lowest score at which the q-value is at most
/// `limits.max_q_value`.
///
/// `sampled` are the peaks of precursors sampled whatever they are, and the q-value is counted on the best peak of
/// each of them. `high_confidence_scores` are the scores of the best peaks of the high-confidence precursors. If the
/// q-value is above the maximum from the top on, or the cutoff keeps less than `MIN_SHARE_OF_HIGH_CONFIDENCE` of the
/// high-confidence precursors, the score cannot tell which peaks of this run can be identified, and every peak is
/// kept. In both cases at most `limits.max_share_of_peaks` of the sampled peaks are kept.
pub fn q_value_cutoff(
    sampled: &[SampledScore],
    high_confidence_scores: &[f32],
    limits: CutoffLimits,
) -> QValueCutoff {
    let mut descending: Vec<f32> = sampled
        .iter()
        .map(|peak| peak.score)
        .filter(|score| !score.is_nan())
        .collect();
    descending.sort_unstable_by(|a, b| b.total_cmp(a));
    let num_at_least = |score: f32| {
        if score.is_nan() {
            descending.len()
        } else {
            descending.partition_point(|&other| other >= score)
        }
    };

    let num_within_q_value = lowest_score_within(best_of_precursors(sampled), limits.max_q_value)
        .map_or(0, num_at_least);
    let mut depths: Vec<usize> = high_confidence_scores
        .iter()
        .map(|&score| num_at_least(score))
        .collect();
    depths.sort_unstable();
    let num_for_high_confidence = match depths.len() {
        0 => 0,
        len => {
            let num_to_hold = (MIN_SHARE_OF_HIGH_CONFIDENCE * len as f64).ceil() as usize;
            depths[num_to_hold.clamp(1, len) - 1]
        }
    };

    let holds = num_within_q_value > 0 && num_within_q_value >= num_for_high_confidence;
    let num_wanted = if holds {
        num_within_q_value
    } else {
        descending.len()
    };
    let num_kept = limits.max_share_of_peaks.map_or(num_wanted, |share| {
        num_wanted.min((share * descending.len() as f64).floor() as usize)
    });
    // A candidate is kept with a score above the cutoff, so the cutoff is the next lower score.
    let cutoff = match num_kept {
        0 => Some(f32::INFINITY),
        num if num >= descending.len() => None,
        num => Some(descending[num]),
    };
    QValueCutoff {
        cutoff,
        num_sampled: descending.len(),
        num_within_q_value,
        num_for_high_confidence,
        num_kept,
    }
}

/// The highest score among the peaks of a precursor, and whether the precursor is a decoy.
#[derive(Clone, Copy, Debug)]
struct PrecursorScore {
    score: f32,
    is_decoy: bool,
}

fn best_of_precursors(sampled: &[SampledScore]) -> Vec<PrecursorScore> {
    let mut best: HashMap<usize, PrecursorScore> = HashMap::new();
    for peak in sampled {
        best.entry(peak.precursor)
            .and_modify(|precursor| precursor.score = precursor.score.max(peak.score))
            .or_insert(PrecursorScore {
                score: peak.score,
                is_decoy: peak.is_decoy,
            });
    }
    best.into_values()
        .filter(|precursor| !precursor.score.is_nan())
        .collect()
}

/// The lowest score down to which the q-value is at most `max_q_value`, or None if it is nowhere.
///
/// The q-value down to a score is the number of decoys with at least that score divided by the number of targets,
/// relative to their numbers among all `precursors`: a ranking that tells nothing has a q-value of 1.
fn lowest_score_within(mut precursors: Vec<PrecursorScore>, max_q_value: f64) -> Option<f32> {
    // Of precursors with the same score the decoys come first, so that a tie never lowers the q-value.
    precursors.sort_unstable_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then(b.is_decoy.cmp(&a.is_decoy))
    });
    let num_all_decoys = precursors.iter().filter(|p| p.is_decoy).count();
    let num_all_targets = precursors.len() - num_all_decoys;

    let mut num_targets = 0;
    let mut num_decoys = 0;
    let mut lowest_score = None;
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
            lowest_score = Some(precursor.score);
        }
    }
    lowest_score
}

#[cfg(test)]
mod tests;
