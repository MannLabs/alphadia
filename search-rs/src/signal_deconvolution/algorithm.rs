//! Finds how much of the signal of each candidate is its own. `DOCS.md` gives the model and an example.

use rayon::prelude::*;

use super::fit::NoiseModel;
use super::ion_index::IonIndex;
use super::signal::{LibraryIons, PeakWindow};
use crate::constants::FWHM_PER_SIGMA;
use crate::dense_xic_observation::XicExtractor;
use crate::isotope::IsotopeOffset;
use crate::numeric::functions::{normal_cdf, quantile};
use crate::traits::{DIADataTrait, MobilityFilter};

/// The quadrupole isolates the isotopes of a precursor too, so its fragments are also in the windows that hold its
/// first isotopes.
const LAST_ISOTOPE: IsotopeOffset = 2;
/// The detection limit is this quantile of the raw peaks that the candidates pick up. The faintest peaks of a run are at
/// its detection limit, and the quantile does not depend on a single peak.
const DETECTION_LIMIT_QUANTILE: f64 = 0.05;
/// A competitor has at least this share of its signal in the peak window of the candidate.
pub const MIN_OVERLAP: f64 = 0.01;

/// One candidate: its precursor, the cycles of its peak and its library ions.
#[derive(Debug, Clone)]
pub struct CandidatePeak {
    pub precursor_mz: f32,
    pub precursor_charge: u8,
    pub mobility: MobilityFilter,
    pub apex_cycle: usize,
    /// Weight of each cycle of the peak, from the first cycle on
    pub first_cycle: usize,
    pub elution: Vec<f64>,
    pub ions: LibraryIons,
}

impl CandidatePeak {
    pub fn cycle_stop(&self) -> usize {
        self.first_cycle + self.elution.len()
    }

    pub fn window<'a, T: DIADataTrait>(
        &'a self,
        dia_data: &'a T,
        mass_tolerance: f32,
    ) -> PeakWindow<'a, T> {
        PeakWindow {
            signal: XicExtractor::new(
                dia_data,
                self.precursor_mz,
                self.mobility,
                self.first_cycle,
                self.cycle_stop(),
                mass_tolerance,
            ),
            elution: &self.elution,
        }
    }
}

/// Gives for each candidate the share of its evidence that remains next to the better candidates.
///
/// `peaks` has the best candidate first. Each candidate is tested against all better candidates, so the shares do not
/// depend on each other. A better candidate that is dropped itself has almost no abundance in the joint fit next to the
/// candidates that explain its signal.
pub fn own_evidence<T: DIADataTrait + Sync>(
    dia_data: &T,
    peaks: &[CandidatePeak],
    mass_tolerance: f32,
    fwhm_mobility: f32,
) -> Vec<f64> {
    let (_, noise) = observed_ions(dia_data, peaks, mass_tolerance);
    let index = IonIndex::new(dia_data, peaks, LAST_ISOTOPE, fwhm_mobility, |c| {
        0..peaks[c].ions.mz.len()
    });
    (0..peaks.len())
        .into_par_iter()
        .map(|c| {
            // the tolerance ranges of both ions overlap, so both can pick up the same raw peak
            let matches = index.matches(dia_data, peaks, c, 2.0 * mass_tolerance);
            let mut competitors: Vec<usize> = (matches.iter())
                .map(|found| found.other)
                .filter(|&other| other < c)
                .collect();
            competitors.dedup();
            if competitors.is_empty() {
                return 1.0;
            }
            let columns: Vec<&LibraryIons> = std::iter::once(c)
                .chain(competitors)
                .map(|k| &peaks[k].ions)
                .collect();
            peaks[c]
                .window(dia_data, mass_tolerance)
                .mixed_spectrum(&columns)
                .own_evidence(&noise)
        })
        .collect()
}

/// The observed intensity of each ion of each candidate, and the noise of these intensities.
pub fn observed_ions<T: DIADataTrait + Sync>(
    dia_data: &T,
    peaks: &[CandidatePeak],
    mass_tolerance: f32,
) -> (Vec<Vec<f64>>, NoiseModel) {
    let (observed, raw): (Vec<Vec<f64>>, Vec<Vec<f64>>) = peaks
        .par_iter()
        .map(|peak| {
            peak.window(dia_data, mass_tolerance)
                .intensities(&peak.ions)
        })
        .unzip();
    let mut raw = raw.concat();
    let detection_limit = if raw.is_empty() {
        0.0
    } else {
        quantile(&mut raw, DETECTION_LIMIT_QUANTILE)
    };
    (observed, NoiseModel::new(detection_limit))
}

/// The elution profile of a peptide `distance` seconds from its apex, relative to its apex: a Gaussian with the full
/// width at half maximum `fwhm_rt`.
pub fn elution_profile(distance: f32, fwhm_rt: f32) -> f64 {
    let z = f64::from(distance * FWHM_PER_SIGMA / fwhm_rt);
    (-0.5 * z * z).exp()
}

/// The signal of a peptide with the mobility window `of` in the mobility window `window`, relative to that in its own
/// window. Its mobility peak is a Gaussian at the centre of its window. 1 without ion mobility.
pub fn mobility_overlap(window: MobilityFilter, of: MobilityFilter, fwhm_mobility: f32) -> f64 {
    let (
        MobilityFilter::Window {
            mobility,
            tolerance,
        },
        MobilityFilter::Window {
            mobility: centre,
            tolerance: own_tolerance,
        },
    ) = (window, of)
    else {
        return 1.0;
    };
    let sigma = f64::from(fwhm_mobility / FWHM_PER_SIGMA);
    let share = |distance: f32, tolerance: f32| {
        let (distance, tolerance) = (f64::from(distance), f64::from(tolerance));
        normal_cdf((distance + tolerance) / sigma) - normal_cdf((distance - tolerance) / sigma)
    };
    (share(mobility - centre, tolerance) / share(0.0, own_tolerance)).min(1.0)
}
