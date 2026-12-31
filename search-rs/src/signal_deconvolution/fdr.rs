//! The FDR on the divided signal. `DOCS.md` gives the steps.

use std::collections::hash_map::Entry;

use rustc_hash::{FxHashMap, FxHashSet};

use super::peptide::Peptide;
use super::split::{resolve, Resolved, SAME_TIME};
use super::SignalDeconvolution;
use crate::candidate::Candidate;
use crate::fdr_classifier::{q_values::q_values, score_correction};
use crate::numeric::functions::logit;
use crate::traits::DIADataTrait;
use crate::SpecLibFlat;

/// PSMs below this q-value are compared with each other.
const MAX_COMPARED_Q_VALUE: f64 = 0.1;
/// A PSM needs more than this share of its evidence next to the better PSMs.
const MIN_OWN_EVIDENCE: f64 = 0.5;
/// The log odds of a PSM fall by this weight times the logarithm of its share, so shared signal needs a better score.
const OWN_EVIDENCE_WEIGHT: f64 = 2.0;
/// Limits of a probability that keep its logit finite
const PROBA_LIMITS: [f64; 2] = [1e-300, 1.0 - f64::EPSILON / 2.0];

/// The best candidate of a precursor in the first FDR.
pub struct Psm<'a> {
    /// Row in the arrays of the caller
    pub row: usize,
    pub candidate: &'a Candidate,
    /// Decoy probability of the first FDR
    pub proba: f64,
    /// Whether the PSM claims signal of others
    pub is_plausible: bool,
    pub is_decoy: bool,
    pub elution_group: i64,
    pub channel: i64,
    pub peptide: Peptide,
}

impl Psm<'_> {
    pub fn precursor_idx(&self) -> usize {
        self.candidate.precursor_idx
    }

    pub fn logit(&self) -> f32 {
        logit(self.proba.clamp(PROBA_LIMITS[0], PROBA_LIMITS[1])) as f32
    }
}

/// A PSM with its result of the second FDR.
#[derive(Clone, Debug)]
pub struct ScoredPsm {
    /// Position in the PSMs of the FDR
    pub psm: usize,
    /// Decoy logit
    pub logit: f64,
    pub q_value: f64,
}

/// How many PSMs each step removes.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Removed {
    pub same_ions: usize,
    pub twins: usize,
    pub explained: usize,
}

impl SignalDeconvolution {
    /// The PSMs that stay, with the positions in the returned `psms`. The PSMs come from the best to the worst.
    ///
    /// With `test_own_evidence`, a PSM needs evidence of its own next to the better ones. With `competitive`, only the
    /// best PSM of each elution group and channel stays.
    pub fn second_fdr<'a, T: DIADataTrait + Sync>(
        &self,
        dia_data: &T,
        lib: &SpecLibFlat,
        psms: Vec<Psm<'a>>,
        test_own_evidence: bool,
        competitive: bool,
        seed: u64,
    ) -> Result<(Vec<Psm<'a>>, Vec<ScoredPsm>, Removed), String> {
        let num_psms = psms.len();
        let rt = &dia_data.rt_index().rt;
        let psms = best_of_same_ions(psms, |psm| rt[psm.candidate.cycle_center]);
        let mut removed = Removed {
            same_ions: num_psms - psms.len(),
            ..Default::default()
        };

        let split = self.signal_split(dia_data, lib, &psms)?;
        let logits: Vec<f32> = psms.iter().map(Psm::logit).collect();
        let is_decoy: Vec<bool> = psms.iter().map(|psm| psm.is_decoy).collect();
        let groups: Vec<i64> = psms.iter().map(|psm| psm.elution_group).collect();
        let logits = score_correction::correct(&logits, &split.features, &is_decoy, &groups, seed)?;
        let mut scored: Vec<ScoredPsm> = (logits.into_iter().enumerate())
            .map(|(psm, logit)| ScoredPsm {
                psm,
                logit: logit.into(),
                q_value: 0.0,
            })
            .collect();
        rank(&mut scored, &psms);

        let num_compared = scored.partition_point(|psm| psm.q_value < MAX_COMPARED_Q_VALUE);
        // If no PSM is below this q-value, there is nothing to identify and all PSMs stay.
        if num_compared > 0 {
            scored.truncate(num_compared);
            let rows: Vec<usize> = scored.iter().map(|scored| scored.psm).collect();
            let peptides: Vec<Peptide> = rows.iter().map(|&row| psms[row].peptide).collect();
            let resolved = resolve(&split.twins, &split.apex, &rows, &peptides);
            removed.twins = resolved.stays.iter().filter(|&&stays| !stays).count();
            let num_resolved = scored.len() - removed.twins;
            scored = if test_own_evidence {
                self.keep_own_evidence(dia_data, lib, &psms, scored, resolved)?
            } else {
                select(scored, &resolved.stays)
            };
            removed.explained = num_resolved - scored.len();
        }
        if competitive {
            rank(&mut scored, &psms);
            let mut seen = FxHashSet::default();
            scored.retain(|scored| {
                let psm = &psms[scored.psm];
                seen.insert((psm.elution_group, psm.channel))
            });
        }
        rank(&mut scored, &psms);
        Ok((psms, scored, removed))
    }

    /// The PSMs of `scored` that stay in `resolved` and have evidence of their own next to the better ones that can
    /// explain signal. The logit of a PSM rises if others explain a part of its signal.
    fn keep_own_evidence<T: DIADataTrait + Sync>(
        &self,
        dia_data: &T,
        lib: &SpecLibFlat,
        psms: &[Psm],
        scored: Vec<ScoredPsm>,
        resolved: Resolved,
    ) -> Result<Vec<ScoredPsm>, String> {
        let stays = select(resolved.stays, &resolved.explains);
        let explaining = select(scored, &resolved.explains);
        let candidates: Vec<&Candidate> = (explaining.iter())
            .map(|scored| psms[scored.psm].candidate)
            .collect();
        let shares = self.own_evidence(dia_data, lib, &candidates)?;
        Ok((explaining.into_iter().zip(stays).zip(shares))
            .filter(|&((_, stays), share)| stays && share > MIN_OWN_EVIDENCE)
            .map(|((scored, _), share)| ScoredPsm {
                logit: scored.logit - OWN_EVIDENCE_WEIGHT * share.min(1.0).ln(),
                ..scored
            })
            .collect())
    }
}

/// The PSMs without those that have the same ions at the same time as the best PSM with these ions.
///
/// The split would give each of them a part of the signal, and find no evidence for any. `psms` has the best PSM first.
pub fn best_of_same_ions<'a>(psms: Vec<Psm<'a>>, time: impl Fn(&Psm) -> f32) -> Vec<Psm<'a>> {
    let mut best_time = FxHashMap::default();
    (psms.into_iter())
        .filter(|psm| match best_time.entry(psm.peptide.ions) {
            Entry::Occupied(best) => {
                let best: f32 = *best.get();
                (time(psm) - best).abs() >= SAME_TIME
            }
            Entry::Vacant(entry) => {
                entry.insert(time(psm));
                true
            }
        })
        .collect()
}

/// Sorts `scored` from the best to the worst and sets the q-values.
///
/// Of PSMs with the same score, the decoys come first, so that a tie never lowers the q-value.
pub fn rank(scored: &mut [ScoredPsm], psms: &[Psm]) {
    scored.sort_unstable_by(|a, b| {
        let [psm_a, psm_b] = [a, b].map(|scored| &psms[scored.psm]);
        (a.logit.total_cmp(&b.logit))
            .then(psm_b.is_decoy.cmp(&psm_a.is_decoy))
            .then(psm_a.precursor_idx().cmp(&psm_b.precursor_idx()))
    });
    let q_values = q_values(scored.iter().map(|scored| psms[scored.psm].is_decoy));
    for (scored, q_value) in scored.iter_mut().zip(q_values) {
        scored.q_value = q_value;
    }
}

fn select<T>(values: Vec<T>, is_selected: &[bool]) -> Vec<T> {
    (values.into_iter().zip(is_selected))
        .filter_map(|(value, &is_selected)| is_selected.then_some(value))
        .collect()
}
