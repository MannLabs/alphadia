//! The expected fragment signal of a precursor in each isolation window.
//!
//! The peaks of a precursor isotope envelope (M0, M+1, …) are 1.00336 / z apart in m/z. With narrow isolation
//! windows, the M+1 and M+2 peaks often fall into the next window. Their fragments then appear in the MS2 scans of
//! that window, not in the window of M0.
//!
//! A fragment of the precursor peak M+k carries 0 to k of its extra neutrons. The complementary part of the precursor
//! carries the others. The averagine isotope patterns of both parts give the split (see `isotope_pattern`):
//!
//! - The expected signal of fragment peak M+j in a window is a sum over the precursor peaks M+k (k ≥ j) that the
//!   window isolates.
//! - Each term is the fragment pattern at j times the complementary pattern at k − j.
//!
//! All expected signals are relative to the M0 fragment signal of a fully isolated precursor. A fragment in a window
//! that isolates the whole envelope thus has an expected M0 signal of 1. A window isolates a precursor peak if the
//! peak m/z is inside the window limits.
//!
//! The model uses only the m/z and charge of the precursor and its fragments. A decoy has the m/z and charge of its
//! target, so targets and decoys get the same windows. Without a charge, the precursor envelope is unknown. The model
//! then uses only the window of the precursor m/z and takes the precursor as fully isolated in it.

use numpy::ndarray::Array2;

use crate::constants::{AVERAGINE_MPLUS1_RATIO_PER_DA, ISOTOPE_SPACING, PROTON_MASS};
use crate::dense_xic_observation::XicExtractor;
use crate::isotope::{isotope_mz, IsotopeOffset, MONOISOTOPIC, MPLUS1};
use crate::precursor::Precursor;
use crate::traits::{DIADataTrait, MobilityFilter, ScanFilterOf};

/// Precursor isotope peaks in the model: M0 to M+4. Above M+4, a 3 kDa peptide has less than 2 % of its signal.
pub const N_PRECURSOR_ISOTOPES: usize = 5;
/// Index of the window of the precursor M0 peak in `IsolatedPrecursor::windows`
pub const OWN_WINDOW: usize = 0;
/// Expected number of atoms with two more neutrons (18O, 34S) per Da of an averagine peptide:
/// (1.4773 O × 0.00205 + 0.0417 S × 0.0425) / 111.1254 Da.
const AVERAGINE_PLUS2_ATOMS_PER_DA: f64 = 4.32e-5;

type IsotopePattern = [f64; N_PRECURSOR_ISOTOPES];

/// An isolation window that isolates at least one isotope peak of a precursor.
pub struct IsolatedWindow<T: DIADataTrait> {
    /// the quadrupole observations of the window, each with its scan filter
    pub observations: Vec<(usize, ScanFilterOf<T>)>,
    /// which precursor isotope peaks the window isolates
    pub isolates: [bool; N_PRECURSOR_ISOTOPES],
}

/// One fragment isotope peak in one window, with its expected signal.
#[derive(Clone, Copy, Debug)]
pub struct SignalRow {
    /// index into `IsolatedPrecursor::windows`
    pub window: usize,
    /// index of the fragment in the precursor
    pub fragment: usize,
    pub isotope: IsotopeOffset,
    /// expected signal, relative to the M0 fragment signal of the fully isolated precursor
    pub expected: f64,
}

impl SignalRow {
    pub fn mz(&self, precursor: &Precursor) -> f32 {
        isotope_mz(
            precursor.fragment_mz[self.fragment],
            precursor.fragment_charge[self.fragment],
            self.isotope,
        )
    }
}

/// The windows that isolate at least one isotope peak of a precursor. The window of the M0 peak is first
/// (`OWN_WINDOW`).
pub struct IsolatedPrecursor<T: DIADataTrait> {
    /// neutral monoisotopic mass, None without a charge
    mass: Option<f32>,
    pub windows: Vec<IsolatedWindow<T>>,
}

impl<T: DIADataTrait> IsolatedPrecursor<T> {
    /// None if no window isolates the precursor m/z.
    ///
    /// Two isotope peaks share a window only if the same scans of the same quadrupole observations isolate them. The
    /// ion mobility filter then selects the same scans for all peaks of a window.
    pub fn new(
        dia_data: &T,
        precursor_mz: f32,
        charge: u8,
        mobility: MobilityFilter,
    ) -> Option<Self> {
        if charge == 0 {
            let observations = dia_data.select_observations(precursor_mz, mobility);
            return (!observations.is_empty()).then(|| Self {
                mass: None,
                windows: vec![IsolatedWindow {
                    observations,
                    isolates: [true; N_PRECURSOR_ISOTOPES],
                }],
            });
        }
        let mut windows: Vec<IsolatedWindow<T>> = Vec::new();
        for k in 0..N_PRECURSOR_ISOTOPES {
            let observations = dia_data.select_observations(
                precursor_mz + k as f32 * ISOTOPE_SPACING / charge as f32,
                mobility,
            );
            if observations.is_empty() {
                if k == 0 {
                    return None;
                }
                continue;
            }
            match windows
                .iter_mut()
                .find(|window| window.observations == observations)
            {
                Some(window) => window.isolates[k] = true,
                None => {
                    let mut isolates = [false; N_PRECURSOR_ISOTOPES];
                    isolates[k] = true;
                    windows.push(IsolatedWindow {
                        observations,
                        isolates,
                    });
                }
            }
        }
        Some(Self {
            mass: Some((precursor_mz - PROTON_MASS) * charge as f32),
            windows,
        })
    }

    /// Expected signal of the fragment isotope peak `isotope` in `window`, relative to the M0 fragment signal of the
    /// fully isolated precursor.
    pub fn expected(
        &self,
        window: usize,
        fragment_mz: f32,
        fragment_charge: u8,
        isotope: IsotopeOffset,
    ) -> f64 {
        self.expected_of_split(window, &self.split(fragment_mz, fragment_charge), isotope)
    }

    fn expected_of_split(
        &self,
        window: usize,
        (fragment, complementary): &(IsotopePattern, IsotopePattern),
        isotope: IsotopeOffset,
    ) -> f64 {
        let j = isotope.max(0) as usize;
        if j >= N_PRECURSOR_ISOTOPES {
            return 0.0;
        }
        fragment[j]
            * (j..N_PRECURSOR_ISOTOPES)
                .filter(|&k| self.windows[window].isolates[k])
                .map(|k| complementary[k - j])
                .sum::<f64>()
    }

    /// The isotope patterns of a fragment and of its complementary part. The complementary pattern sums to 1, so that
    /// the M0 fragment signal of the fully isolated precursor is 1.
    fn split(&self, fragment_mz: f32, fragment_charge: u8) -> (IsotopePattern, IsotopePattern) {
        let fragment_mass = ((fragment_mz - PROTON_MASS) * fragment_charge.max(1) as f32).max(0.0);
        let Some(mass) = self.mass else {
            return (isotope_pattern(fragment_mass), [1.0, 0.0, 0.0, 0.0, 0.0]);
        };
        let fragment_mass = fragment_mass.min(mass);
        let complementary = isotope_pattern(mass - fragment_mass);
        let total: f64 = complementary.iter().sum();
        (
            isotope_pattern(fragment_mass),
            complementary.map(|abundance| abundance / total),
        )
    }

    /// The M0 and M+1 peaks of the fragments of `precursor` in each window. The own window gives every peak with an
    /// expected signal. Another window gives only the peaks with an expected signal of at least `min_expected`.
    ///
    /// Only the fragments that `isotope_eligible` marks get M+1 rows (see `isotope_eligible_fragments`). The own
    /// window always gives the M0 rows, because the own window holds the precursor M0 peak.
    pub fn signal_rows(
        &self,
        precursor: &Precursor,
        isotope_eligible: &[bool],
        min_expected: f64,
    ) -> Vec<SignalRow> {
        let mut rows = Vec::new();
        for fragment in 0..precursor.fragment_mz.len() {
            let split = self.split(
                precursor.fragment_mz[fragment],
                precursor.fragment_charge[fragment],
            );
            let top_isotope = if isotope_eligible[fragment] {
                MPLUS1
            } else {
                MONOISOTOPIC
            };
            for window in 0..self.windows.len() {
                for isotope in MONOISOTOPIC..=top_isotope {
                    let expected = self.expected_of_split(window, &split, isotope);
                    let threshold_met = if window == OWN_WINDOW {
                        expected > 0.0
                    } else {
                        expected >= min_expected
                    };
                    if threshold_met {
                        rows.push(SignalRow {
                            window,
                            fragment,
                            isotope,
                            expected,
                        });
                    }
                }
            }
        }
        rows
    }

    /// The XIC and the observed m/z of each row, as rows × cycles.
    pub fn extract(
        &self,
        dia_data: &T,
        precursor: &Precursor,
        rows: &[SignalRow],
        cycle_start: usize,
        cycle_stop: usize,
        mass_tolerance: f32,
    ) -> (Array2<f32>, Array2<f32>) {
        let shape = (rows.len(), cycle_stop - cycle_start);
        let mut xic = Array2::zeros(shape);
        let mut mz = Array2::zeros(shape);
        for (window_index, window) in self.windows.iter().enumerate() {
            let window_rows: Vec<(usize, f32)> = rows
                .iter()
                .enumerate()
                .filter(|(_, row)| row.window == window_index)
                .map(|(index, row)| (index, row.mz(precursor)))
                .collect();
            if window_rows.is_empty() {
                continue;
            }
            XicExtractor::for_observations(
                dia_data,
                window.observations.clone(),
                cycle_start,
                cycle_stop,
                mass_tolerance,
            )
            .fill_rows_with_mz(&mut xic, &mut mz, window_rows.iter().copied());
        }
        (xic, mz)
    }
}

/// Averagine isotope pattern M0 to M+4 of a peptide part of `mass`, relative to M0.
///
/// The counts of atoms with one extra neutron (13C, 15N, 2H, 17O, 33S) and with two extra neutrons (18O, 34S) are
/// Poisson distributed. Their means are proportional to the mass. Peak M+n holds all combinations of a one-neutron
/// atoms and b two-neutron atoms with a + 2b = n. Because both counts are Poisson, the precursor pattern is the
/// convolution of the fragment pattern and the complementary pattern.
pub(crate) fn isotope_pattern(mass: f32) -> IsotopePattern {
    let one = AVERAGINE_MPLUS1_RATIO_PER_DA as f64 * mass.max(0.0) as f64;
    let two = AVERAGINE_PLUS2_ATOMS_PER_DA * mass.max(0.0) as f64;
    [
        1.0,
        one,
        one * one / 2.0 + two,
        one.powi(3) / 6.0 + one * two,
        one.powi(4) / 24.0 + one * one * two / 2.0 + two * two / 2.0,
    ]
}

#[cfg(test)]
mod tests;
