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
//! target, so targets and decoys get the same windows.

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

/// One fragment isotope peak, summed over the windows that hold its signal.
#[derive(Clone, Debug)]
pub struct FragmentRow {
    /// index of the fragment in the precursor
    pub fragment: usize,
    pub isotope: IsotopeOffset,
    /// the windows that the row sums, as indices into `IsolatedPrecursor::windows`
    pub windows: Vec<usize>,
    /// summed expected signal of these windows, relative to the M0 fragment signal of the fully isolated precursor
    pub expected: f64,
}

impl FragmentRow {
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
    /// neutral monoisotopic mass
    mass: f32,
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
            mass: (precursor_mz - PROTON_MASS) * charge as f32,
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
        let fragment_mass =
            ((fragment_mz - PROTON_MASS) * fragment_charge.max(1) as f32).clamp(0.0, self.mass);
        let complementary = isotope_pattern(self.mass - fragment_mass);
        let total: f64 = complementary.iter().sum();
        (
            isotope_pattern(fragment_mass),
            complementary.map(|abundance| abundance / total),
        )
    }

    /// The M0 row of each fragment of `precursor`, then the M+1 row of each fragment that `isotope_eligible` marks
    /// (see `isotope_eligible_fragments`).
    ///
    /// A row sums the own window if the window holds any of its signal, and each other window with an expected signal
    /// of at least `min_expected`. A row without such a window is left out. The own window holds every M0 row.
    pub fn fragment_rows(
        &self,
        precursor: &Precursor,
        isotope_eligible: &[bool],
        min_expected: f64,
    ) -> Vec<FragmentRow> {
        let splits: Vec<_> = (0..precursor.fragment_mz.len())
            .map(|f| self.split(precursor.fragment_mz[f], precursor.fragment_charge[f]))
            .collect();
        let mut rows = Vec::new();
        for isotope in [MONOISOTOPIC, MPLUS1] {
            for (fragment, split) in splits.iter().enumerate() {
                if isotope != MONOISOTOPIC && !isotope_eligible[fragment] {
                    continue;
                }
                let mut row = FragmentRow {
                    fragment,
                    isotope,
                    windows: Vec::new(),
                    expected: 0.0,
                };
                for window in 0..self.windows.len() {
                    let expected = self.expected_of_split(window, split, isotope);
                    let limit_met = if window == OWN_WINDOW {
                        expected > 0.0
                    } else {
                        expected >= min_expected
                    };
                    if limit_met {
                        row.windows.push(window);
                        row.expected += expected;
                    }
                }
                if !row.windows.is_empty() {
                    rows.push(row);
                }
            }
        }
        rows
    }

    /// The XIC of each row, summed over its windows, and the intensity-weighted mean observed m/z, as rows × cycles.
    pub fn extract(
        &self,
        dia_data: &T,
        precursor: &Precursor,
        rows: &[FragmentRow],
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
                .filter(|(_, row)| row.windows.contains(&window_index))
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
            .fill_rows_with_mz(&mut xic, &mut mz, window_rows);
        }
        (xic, mz)
    }
}

/// Averagine isotope pattern of a peptide part of `mass`, relative to M0.
///
/// The counts of atoms with one extra neutron (13C, 15N, 2H, 17O, 33S) and with two extra neutrons (18O, 34S) are
/// Poisson distributed. Their means are proportional to the mass. Peak M+n holds all combinations of a one-neutron
/// atoms and b two-neutron atoms with a + 2b = n. Because both counts are Poisson, the precursor pattern is the
/// convolution of the fragment pattern and the complementary pattern.
pub(crate) fn isotope_pattern(mass: f32) -> IsotopePattern {
    let one_neutron = AVERAGINE_MPLUS1_RATIO_PER_DA as f64 * mass.max(0.0) as f64;
    let two_neutrons = AVERAGINE_PLUS2_ATOMS_PER_DA * mass.max(0.0) as f64;
    std::array::from_fn(|n| {
        (0..=n / 2)
            .map(|b| poisson_weight(one_neutron, n - 2 * b) * poisson_weight(two_neutrons, b))
            .sum()
    })
}

/// λ^k / k!: the Poisson probability of k relative to the probability of 0.
fn poisson_weight(lambda: f64, k: usize) -> f64 {
    (1..=k).fold(1.0, |weight, i| weight * lambda / i as f64)
}

#[cfg(test)]
mod tests;
