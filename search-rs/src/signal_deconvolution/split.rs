//! Divides the signal of shared ions between the peptides that can explain it. `SPLIT.md` gives the model.

use std::collections::HashMap;

use rayon::prelude::*;

use super::algorithm::{
    elution_profile, mobility_overlap, observed_ions, CandidatePeak, MIN_OVERLAP,
};
use super::fit::NoiseModel;
use super::ion_index::{pairs_in_tolerance, IonIndex};
use super::signal::LibraryIons;
use crate::peak_group_scoring::feature_block::feature_block;
use crate::peak_group_scoring::utils::shares;
use crate::traits::DIADataTrait;

/// An ion counts as shared if the competitors explain at least this share of its signal.
const SHARED_ION: f64 = 0.2;
/// The apexes of twins, and of two forms of one peptide, are less than this many seconds apart.
const SAME_TIME: f32 = 3.0;
/// The ions that twins share have at least this part of the library intensity of both.
const TWIN_SHARED_INTENSITY: f64 = 0.5;
/// Upper bound of the rounding error of a sum of library intensities
const ROUNDING_ERROR: f64 = 1e-9;
/// Unshared evidence at which both twins stay
const TWIN_BOTH: f64 = 0.8;
/// The better twin stays if its unshared evidence is higher by this margin. Otherwise neither stays.
const TWIN_MARGIN: f64 = 0.8;

feature_block! {
    /// The classifier features of a peptide after the split.
    pub struct SplitFeatures {
        /// decoy logit of the first FDR
        pub split_logit: f32,
        /// log10 of the abundance + 1
        pub split_log_abundance: f32,
        /// cosine of the square roots of the signal that stays with the peptide and of its library intensities
        pub split_cosine: f32,
        /// this cosine minus that of the whole signal
        pub split_cosine_gain: f32,
        /// how much the abundance of the peptide improves the fit of the signal that stays, relative to the whole signal
        pub split_gain: f32,
        /// what remains of the signal after this fit, relative to the whole signal
        pub split_misfit: f32,
        /// number of ions with signal that the competitors explain by less than SHARED_ION
        pub split_num_unique: f32,
    }
}

/// The part of an ion that another peptide claims.
struct Claim {
    ion: usize,
    /// Index of the other peptide
    by: usize,
    /// Expected intensity for an abundance of 1 of the other peptide
    expected: f64,
}

/// The observed signal of each peptide, divided between the peptide and its competitors.
pub struct Split {
    /// The peptides. `elution` holds the weight of each cycle in `observed`.
    peaks: Vec<CandidatePeak>,
    /// Observed intensity of each ion
    observed: Vec<Vec<f64>>,
    mass_tolerance: f32,
    noise: NoiseModel,
    /// Retention time of each apex in seconds
    apex: Vec<f32>,
    /// The later peptides that can be twins of each peptide
    twin_candidates: Vec<Vec<usize>>,
    /// Library intensity of each ion, with sum 1 over the ions of a peptide
    library: Vec<Vec<f64>>,
    claims: Vec<Vec<Claim>>,
    /// Abundance in the joint fit with the competitors
    abundance: Vec<f64>,
}

/// Two peptides that share most of their ions and elute together, with the evidence for each on its unshared ions.
pub struct Twins {
    pub pair: [usize; 2],
    unshared_evidence: [f64; 2],
}

impl Split {
    /// Only the peptides with `is_plausible` claim signal of others.
    pub fn new<T: DIADataTrait + Sync>(
        dia_data: &T,
        peaks: Vec<CandidatePeak>,
        is_plausible: &[bool],
        fwhm_rt: f32,
        fwhm_mobility: f32,
        mass_tolerance: f32,
    ) -> Self {
        let rt = &dia_data.rt_index().rt;
        let apex: Vec<f32> = peaks.iter().map(|peak| rt[peak.apex_cycle]).collect();
        // the signal of peptide `of` in the peak window of peptide `window`, for an apex intensity of 1
        let elution = |window: usize, of: usize| -> f64 {
            let peak: &CandidatePeak = &peaks[window];
            let weights = peak.elution.iter().zip(peak.first_cycle..);
            weights
                .map(|(weight, cycle)| weight * elution_profile(rt[cycle] - apex[of], fwhm_rt))
                .sum()
        };
        let own_elution: Vec<f64> = (0..peaks.len())
            .into_par_iter()
            .map(|c| elution(c, c))
            .collect();
        let library: Vec<Vec<f64>> = (peaks.par_iter())
            .map(|peak| shares(&peak.ions.intensity_f64()).into_vec())
            .collect();
        let plausible = IonIndex::new(dia_data, &peaks, 0, fwhm_mobility, |c| {
            0..if is_plausible[c] { library[c].len() } else { 0 }
        });
        let strong_ions = IonIndex::new(dia_data, &peaks, 0, fwhm_mobility, |c| {
            strongest_ions(&library[c])
        });
        let (twin_candidates, claims): (Vec<Vec<usize>>, Vec<Vec<Claim>>) = (0..peaks.len())
            .into_par_iter()
            .map(|c| {
                let twin_candidates = strong_ions.matches(dia_data, &peaks, c, mass_tolerance);
                let mut twin_candidates: Vec<usize> = (twin_candidates.iter())
                    .map(|found| found.other)
                    .filter(|&other| other > c && (apex[c] - apex[other]).abs() < SAME_TIME)
                    .collect();
                twin_candidates.dedup();
                let mut claims = Vec::new();
                let matches = plausible.matches(dia_data, &peaks, c, mass_tolerance);
                for matches in matches.chunk_by(|a, b| a.other == b.other) {
                    let by = matches[0].other;
                    let overlap = (elution(c, by) / own_elution[by]).min(1.0)
                        * mobility_overlap(peaks[c].mobility, peaks[by].mobility, fwhm_mobility);
                    if overlap < MIN_OVERLAP {
                        continue;
                    }
                    claims.extend(matches.iter().map(|found| Claim {
                        ion: found.ion,
                        by,
                        expected: library[by][found.other_ion] * overlap,
                    }));
                }
                (twin_candidates, claims)
            })
            .unzip();
        let (observed, noise) = observed_ions(dia_data, &peaks, mass_tolerance);
        let abundance = (peaks.par_iter().zip(&claims))
            .map(|(peak, claims)| {
                let by_competitor = claims.chunk_by(|a, b| a.by == b.by);
                let competitors = by_competitor.map(|claims| &peaks[claims[0].by].ions);
                let columns: Vec<&LibraryIons> =
                    std::iter::once(&peak.ions).chain(competitors).collect();
                let window = peak.window(dia_data, mass_tolerance);
                let total: f64 = peak.ions.intensity_f64().iter().sum();
                window.mixed_spectrum(&columns).abundance(&noise) * total
            })
            .collect();
        Self {
            peaks,
            observed,
            mass_tolerance,
            noise,
            apex,
            twin_candidates,
            library,
            claims,
            abundance,
        }
    }

    /// The part of the signal of each ion that stays with peptide `c`.
    pub fn own_share(&self, c: usize) -> Vec<f64> {
        let mut other = vec![0.0; self.library[c].len()];
        for claim in &self.claims[c] {
            other[claim.ion] += self.abundance[claim.by] * claim.expected;
        }
        let own = self.library[c].iter().map(|l| self.abundance[c] * l);
        own.zip(other)
            .map(|(own, other)| {
                if other > 0.0 {
                    own / (own + other)
                } else {
                    1.0
                }
            })
            .collect()
    }

    /// The features of peptide `c`, which has the decoy logit `logit` from the first FDR.
    pub fn features(&self, c: usize, logit: f32) -> SplitFeatures {
        let (observed, library, abundance) =
            (&self.observed[c], &self.library[c], self.abundance[c]);
        let total: f64 = observed.iter().sum();
        if total <= 0.0 {
            return SplitFeatures {
                split_logit: logit,
                ..Default::default()
            };
        }
        let (mut taken, mut unique) = (0.0, 0.0);
        let (mut signal, mut misfit_without, mut misfit) = (0.0, 0.0, 0.0);
        let (mut left_product, mut product) = (0.0, 0.0);
        for ((&y, &l), share) in observed.iter().zip(library).zip(self.own_share(c)) {
            let (left, other, weight) = (y * share, y * (1.0 - share), self.noise.weight(y, 0.0));
            // a shared ion is divided completely, so only the unshared ones can differ from the fit
            let own = if other > 0.0 { left } else { abundance * l };
            taken += other;
            unique += f64::from(y > 0.0 && other < SHARED_ION * y);
            signal += weight * y * y;
            misfit_without += weight * left * left;
            misfit += weight * (left - own) * (left - own);
            left_product += (left * l).sqrt();
            product += (y * l).sqrt();
        }
        let left = (total - taken).max(f64::MIN_POSITIVE);
        let cosine = (left_product / left.sqrt()).min(1.0);
        SplitFeatures {
            split_logit: logit,
            split_log_abundance: (abundance + 1.0).log10() as f32,
            split_cosine: cosine as f32,
            split_cosine_gain: (cosine - product / total.sqrt()) as f32,
            split_gain: ((misfit_without - misfit) / signal) as f32,
            split_misfit: (misfit / signal) as f32,
            split_num_unique: unique as f32,
        }
    }

    /// All twins among the peptides.
    pub fn twins(&self) -> Vec<Twins> {
        let twins_of = |a: usize| {
            self.twin_candidates[a].iter().filter_map(move |&b| {
                let mz = |c: usize| &self.peaks[c].ions.mz;
                let (of_a, of_b): (Vec<usize>, Vec<usize>) =
                    pairs_in_tolerance(mz(a), mz(b), |&mz| mz, self.mass_tolerance).unzip();
                Some(Twins {
                    pair: [a, b],
                    unshared_evidence: [
                        self.unshared_evidence(a, b, &of_a)?,
                        self.unshared_evidence(b, a, &of_b)?,
                    ],
                })
            })
        };
        (0..self.apex.len())
            .into_par_iter()
            .flat_map_iter(twins_of)
            .collect()
    }

    /// The evidence for `c` on the ions that it does not share with `twin`: 1 if they are as strong as predicted from
    /// all ions of `c`, 0 without such ions, down to -1 if they are absent. The signal that the other competitors
    /// explain is taken away first. None if the ions `shared` hold too little of the library intensity of `c`.
    fn unshared_evidence(&self, c: usize, twin: usize, shared: &[usize]) -> Option<f64> {
        let library = &self.library[c];
        let mut is_shared = vec![false; library.len()];
        shared.iter().for_each(|&ion| is_shared[ion] = true);
        let unshared = || (0..library.len()).filter(|&ion| !is_shared[ion]);
        if unshared().map(|ion| library[ion]).sum::<f64>() > 1.0 - TWIN_SHARED_INTENSITY {
            return None;
        }
        let mut left = self.observed[c].clone();
        for claim in self.claims[c].iter().filter(|claim| claim.by != twin) {
            left[claim.ion] =
                (left[claim.ion] - self.abundance[claim.by] * claim.expected).max(0.0);
        }
        let abundance = self.fitted_abundance(&left, library)?;
        let (mut gain, mut expected) = (0.0, 0.0);
        for ion in unshared() {
            let (y, m) = (left[ion], abundance * library[ion]);
            let weight = self.noise.weight(y, m);
            gain += weight * (y * y - (y - m) * (y - m));
            expected += weight * m * m;
        }
        Some(if expected > 0.0 {
            (gain / expected).clamp(-1.0, 1.0)
        } else {
            0.0
        })
    }

    /// The weighted least squares abundance of one peptide. None without library intensity.
    fn fitted_abundance(&self, observed: &[f64], library: &[f64]) -> Option<f64> {
        let (mut numerator, mut denominator) = (0.0, 0.0);
        for (&y, l) in observed.iter().zip(library) {
            let weight = self.noise.weight(y, 0.0);
            numerator += weight * l * y;
            denominator += weight * l * l;
        }
        (denominator > 0.0).then(|| numerator / denominator)
    }

    pub fn into_apex(self) -> Vec<f32> {
        // One thread takes longer to free the small vectors of all peptides than all threads need for the features.
        self.peaks.into_par_iter().for_each(drop);
        self.claims.into_par_iter().for_each(drop);
        self.observed.into_par_iter().for_each(drop);
        self.library.into_par_iter().for_each(drop);
        self.twin_candidates.into_par_iter().for_each(drop);
        self.apex
    }
}

/// What `resolve` decides about each peptide, in the order of its input.
#[derive(Debug, PartialEq, Eq)]
pub struct Resolved {
    /// The peptides that stay
    pub stays: Vec<bool>,
    /// The peptides whose signal can be there: those that stay, and the twins that the signal does not tell apart.
    pub explains: Vec<bool>,
}

/// Which of the peptides `best_first` stay. `sequence` and `form` hold their peptide sequence, and their sequence,
/// charge and modifications without the sites, as numbers. `apex` has all peptides of the split.
///
/// - Of two twins with different sequences, both stay if both have unshared evidence. Otherwise the one with the clearly
///   higher unshared evidence stays, or none.
/// - Of one form with several modification sites at the same time, the best one stays.
pub fn resolve(
    twins: &[Twins],
    apex: &[f32],
    best_first: &[usize],
    sequence: &[u64],
    form: &[u64],
) -> Resolved {
    let mut position = vec![None; apex.len()];
    for (i, &c) in best_first.iter().enumerate() {
        position[c] = Some(i);
    }
    let mut stays = vec![true; best_first.len()];
    let mut explains = stays.clone();
    for twins in twins {
        let [Some(a), Some(b)] = twins.pair.map(|c| position[c]) else {
            continue;
        };
        let [of_a, of_b] = twins.unshared_evidence;
        if sequence[a] != sequence[b] && of_a.min(of_b) < TWIN_BOTH {
            let a_wins = of_a - of_b >= TWIN_MARGIN;
            let b_wins = of_b - of_a >= TWIN_MARGIN;
            stays[a] &= a_wins;
            stays[b] &= b_wins;
            explains[a] &= !b_wins;
            explains[b] &= !a_wins;
        }
    }
    let mut kept: HashMap<u64, Vec<f32>> = HashMap::new();
    for (i, &c) in best_first.iter().enumerate() {
        let times = kept.entry(form[i]).or_default();
        let is_best = times.iter().all(|time| (time - apex[c]).abs() >= SAME_TIME);
        stays[i] &= is_best;
        explains[i] &= is_best;
        if stays[i] {
            times.push(apex[c]);
        }
    }
    Resolved { stays, explains }
}

/// The strongest ions that together have more than the part of the library intensity that twins may leave unshared. Of
/// these ions, a twin shares at least one.
fn strongest_ions(library: &[f64]) -> Vec<usize> {
    let mut ions: Vec<usize> = (0..library.len()).collect();
    ions.sort_unstable_by(|&a, &b| library[b].total_cmp(&library[a]));
    let mut sum = 0.0;
    let is_enough = |&ion: &usize| {
        sum += library[ion];
        sum > 1.0 - TWIN_SHARED_INTENSITY + ROUNDING_ERROR
    };
    let count = ions.iter().position(is_enough);
    ions.truncate(count.map_or(ions.len(), |last| last + 1));
    ions
}
