//! Finds the ions of other candidates at the m/z of the ions of a candidate, in the same spectra.

use rayon::prelude::*;
use rustc_hash::FxHashMap;

use super::algorithm::{mobility_overlap, CandidatePeak, MIN_OVERLAP};
use crate::constants::PPM;
use crate::isotope::{isotope_mz, IsotopeOffset};
use crate::traits::DIADataTrait;

/// The ions that start to elute in one quadrupole observation and one block of cycles.
type Key = (usize, usize);

struct IndexedIon {
    mz: f32,
    candidate: u32,
    ion: u32,
}

/// An ion of a candidate and one of another candidate at the same m/z.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Match {
    pub other: usize,
    pub ion: usize,
    pub other_ion: usize,
}

/// The ions of all candidates by quadrupole observation, block of cycles and m/z. Most pairs of candidates in the same
/// spectra share no ion, and a search by m/z does not touch these pairs.
pub struct IonIndex {
    /// Sorted by m/z. A candidate is in each observation that isolates one of its isotopes up to the last one of the
    /// index, and in the block of its first cycle.
    ions: FxHashMap<Key, Vec<IndexedIon>>,
    /// Cycles of a block, the largest number of cycles of a peak
    block: usize,
    fwhm_mobility: f32,
}

impl IonIndex {
    /// `ions_of(c)` gives the ions of candidate `c` that can be found.
    pub fn new<T: DIADataTrait + Sync, I: IntoIterator<Item = usize>>(
        dia_data: &T,
        peaks: &[CandidatePeak],
        last_isotope: IsotopeOffset,
        fwhm_mobility: f32,
        ions_of: impl Fn(usize) -> I + Sync,
    ) -> Self {
        let longest_peak = peaks.iter().map(|peak| peak.elution.len()).max();
        let block = longest_peak.unwrap_or(0).max(1);
        let keys_of = |(c, peak): (usize, &CandidatePeak)| {
            let mut keys: Vec<(Key, usize)> = (0..=last_isotope)
                .map(|isotope| isotope_mz(peak.precursor_mz, peak.precursor_charge, isotope))
                .flat_map(|mz| dia_data.select_observations(mz, peak.mobility))
                .map(|(observation, _)| ((observation, peak.first_cycle / block), c))
                .collect();
            keys.sort_unstable();
            keys.dedup();
            keys
        };
        let mut members: Vec<(Key, usize)> =
            (peaks.par_iter().enumerate().flat_map_iter(keys_of)).collect();
        members.par_sort_unstable();
        let ions = members
            .par_chunk_by(|a, b| a.0 == b.0)
            .map(|members| {
                let mut ions: Vec<IndexedIon> = members
                    .iter()
                    .flat_map(|&(_, c)| {
                        ions_of(c).into_iter().map(move |ion| IndexedIon {
                            mz: peaks[c].ions.mz[ion],
                            candidate: c as u32,
                            ion: ion as u32,
                        })
                    })
                    .collect();
                ions.sort_unstable_by(|a, b| a.mz.total_cmp(&b.mz));
                (members[0].0, ions)
            })
            .collect();
        Self {
            ions,
            block,
            fwhm_mobility,
        }
    }

    /// The ions within `mass_tolerance` (ppm) of an ion of `c`, of the other candidates whose fragments are in an
    /// observation that `c` is read from and whose peaks overlap with its peak in time. Sorted, each pair of ions once.
    pub fn matches<T: DIADataTrait>(
        &self,
        dia_data: &T,
        peaks: &[CandidatePeak],
        c: usize,
        mass_tolerance: f32,
    ) -> Vec<Match> {
        let peak = &peaks[c];
        let blocks = (peak.first_cycle + 1).saturating_sub(self.block) / self.block
            ..=(peak.cycle_stop().max(1) - 1) / self.block;
        let mut matches = Vec::new();
        for (observation, _) in dia_data.select_observations(peak.precursor_mz, peak.mobility) {
            for block in blocks.clone() {
                let Some(others) = self.ions.get(&(observation, block)) else {
                    continue;
                };
                let pairs =
                    pairs_in_tolerance(&peak.ions.mz, others, |other| other.mz, mass_tolerance);
                matches.extend(pairs.map(|(ion, k)| Match {
                    other: others[k].candidate as usize,
                    ion,
                    other_ion: others[k].ion as usize,
                }));
            }
        }
        matches.retain(|found| found.other != c && self.overlap(peak, &peaks[found.other]));
        matches.sort_unstable();
        matches.dedup();
        matches
    }

    /// Whether two peaks have signal at the same time and ion mobility.
    fn overlap(&self, a: &CandidatePeak, b: &CandidatePeak) -> bool {
        a.first_cycle < b.cycle_stop()
            && b.first_cycle < a.cycle_stop()
            && mobility_overlap(a.mobility, b.mobility, self.fwhm_mobility) >= MIN_OVERLAP
    }
}

/// The index pairs of the ions `mz` and `others` that are within `mass_tolerance` (ppm). Both are sorted by m/z.
pub fn pairs_in_tolerance<'a, T>(
    mz: &'a [f32],
    others: &'a [T],
    mz_of: impl Fn(&T) -> f32 + Copy + 'a,
    mass_tolerance: f32,
) -> impl Iterator<Item = (usize, usize)> + 'a {
    let mut start = 0;
    mz.iter().enumerate().flat_map(move |(i, &mz)| {
        let tolerance = mass_tolerance * PPM * mz;
        start += others[start..].partition_point(|other| mz_of(other) < mz - tolerance);
        (start..others.len())
            .take_while(move |&k| mz_of(&others[k]) <= mz + tolerance)
            .map(move |k| (i, k))
    })
}
