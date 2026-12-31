//! The cutoff of the selection score: how far down the ranking the kept targets are still real often enough.
//!
//! Among the precursors with the highest selection scores there are far more targets than decoys. Further down
//! their numbers become alike, and from there on a target is as likely noise as a decoy is. The q-value says how
//! far that is: the share of noise among the targets down to a score, estimated by the decoys. Selection keeps the
//! candidates down to the score at which the q-value reaches a maximum, so that at least the remaining share of the
//! kept targets is real.
//!
//! That share is what the scoring and the FDR after selection need. Nearly all precursors that they identify lie
//! above a q-value of 0.9, in runs of different instruments, loads and gradients. Keeping more adds almost only
//! targets that are noise, and with many of those the entrapment error of the search can rise.
//!
//! The cutoff rests on all precursors above it, so it is nearly the same in every search of a file and in the
//! replicates of a sample. A cutoff taken from the weakest precursors that the calibration identified is not: it
//! differs several-fold between replicates.

use std::collections::HashMap;
use std::fmt;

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
    pub num_kept: usize,
}

impl fmt::Display for QValueCutoff {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let cutoff = self
            .cutoff
            .map_or("none".to_string(), |cutoff| format!("{cutoff:.3}"));
        write!(
            f,
            "{} sampled candidates are within the q-value; the cutoff {cutoff} keeps {} of {} sampled candidates",
            self.num_within_q_value, self.num_kept, self.num_sampled
        )
    }
}

/// The cutoff that keeps the sampled peaks down to the lowest score at which the q-value is at most
/// `limits.max_q_value`.
///
/// `sampled` are the peaks of precursors sampled whatever they are, and the q-value is counted on the best peak of
/// each of them. If the q-value is above the maximum from the top on, the score cannot tell which peaks of this run
/// can be identified, and every peak is kept. In all cases at most `limits.max_share_of_peaks` of the sampled peaks
/// are kept.
pub fn q_value_cutoff(sampled: &[SampledScore], limits: CutoffLimits) -> QValueCutoff {
    let mut descending: Vec<f32> = sampled
        .iter()
        .map(|peak| peak.score)
        .filter(|score| !score.is_nan())
        .collect();
    descending.sort_unstable_by(|a, b| b.total_cmp(a));

    let num_within_q_value = lowest_score_within(best_of_precursors(sampled), limits.max_q_value)
        .map_or(0, |score| {
            descending.partition_point(|&other| other >= score)
        });
    let num_wanted = if num_within_q_value > 0 {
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
