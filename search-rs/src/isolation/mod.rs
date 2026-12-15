//! Which isolation windows hold the fragment signal of a precursor.
//!
//! A precursor has the isotope peaks k = 0, 1, .. at `m/z + k * 1.00336 / z`. With narrow isolation windows, the
//! peaks of one precursor are isolated by different windows, so that the scans of the window of the monoisotopic
//! peak hold only a part of the fragment signal. The heavy atoms of the precursor are on the fragment or on the
//! rest of the precursor, in proportion to the masses of the two parts. With `p_n(m)` the abundance of the isotope
//! peak n of a peptide part of mass m relative to its monoisotopic peak (see `isotope_pattern`), the expected signal
//! of the isotope peak j of fragment f in the scans of window w, relative to the monoisotopic signal of the fully
//! isolated precursor, is
//!
//! ```text
//! E(w, f, j) = p_j(m_f) * sum of p_(k-j)(m_precursor - m_f) over the precursor peaks k >= j that w isolates
//! ```
//!
//! A window isolates a peak if the m/z of the peak is inside the window limits.
//!
//! The model uses the precursor m/z and charge, the fragment m/z and charge, and the isolation windows. A decoy has
//! the precursor m/z and charge of its target, so the model selects the same windows for targets and decoys.

use numpy::ndarray::Array2;

use crate::constants::{AVERAGINE_MPLUS1_RATIO_PER_DA, ISOTOPE_SPACING, PROTON_MASS};
use crate::dense_xic_observation::XicExtractor;
use crate::isotope::{isotope_mz, IsotopeOffset, MONOISOTOPIC};
use crate::precursor::Precursor;
use crate::traits::{DIADataTrait, MobilityFilter, ScanFilterOf};

/// Precursor isotope peaks in the model: M0 to M+4. The peaks above M+4 hold less than 2 % of a 3 kDa peptide.
pub const N_PRECURSOR_ISOTOPES: usize = 5;
/// Index of the window of the monoisotopic precursor peak in `IsolatedPrecursor::windows`
pub const OWN_WINDOW: usize = 0;
/// Expected number of atoms with two more neutrons (18O, 34S) per Da of an averagine peptide:
/// (1.4773 O * 0.00205 + 0.0417 S * 0.0425) / 111.1254 Da.
const AVERAGINE_PLUS2_ATOMS_PER_DA: f64 = 4.32e-5;
/// Smallest expected signal that is kept as a number, so that a library intensity stays above 0
const MIN_EXPECTED: f64 = 1e-4;

/// One isolation window that isolates a part of a precursor.
pub struct IsolatedWindow<T: DIADataTrait> {
    /// the quadrupole observations of the window, each with its scan restriction
    pub observations: Vec<(usize, ScanFilterOf<T>)>,
    /// whether the window isolates each precursor isotope peak
    pub isolates: [bool; N_PRECURSOR_ISOTOPES],
}

/// One (window, fragment, fragment isotope peak) with expected signal.
#[derive(Clone, Copy, Debug)]
pub struct SignalRow {
    /// index into `IsolatedPrecursor::windows`
    pub window: usize,
    /// index of the fragment in the precursor
    pub fragment: usize,
    pub isotope: IsotopeOffset,
    /// expected signal relative to the monoisotopic signal of the fragment of the fully isolated precursor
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

/// The isolation of one precursor: the windows that isolate at least one of its isotope peaks. The window of the
/// monoisotopic peak is first (`OWN_WINDOW`).
pub struct IsolatedPrecursor<T: DIADataTrait> {
    /// neutral monoisotopic mass
    mass: f32,
    pub windows: Vec<IsolatedWindow<T>>,
}

impl<T: DIADataTrait> IsolatedPrecursor<T> {
    /// None if no window isolates the precursor m/z or the charge is unknown (0).
    ///
    /// Two isotope peaks share a window only if they are isolated by the same scans of the same observations, so
    /// that the mobility filter restricts the scans of every isotope peak like those of the monoisotopic peak.
    pub fn new(
        dia_data: &T,
        precursor_mz: f32,
        charge: u8,
        mobility: MobilityFilter,
    ) -> Option<Self> {
        if charge == 0 {
            return None;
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
            mass: (precursor_mz - PROTON_MASS) * charge as f32,
            windows,
        })
    }

    /// Expected signal of the isotope peak `isotope` of a fragment in the scans of `window`, relative to the
    /// monoisotopic signal of the fragment of the fully isolated precursor.
    pub fn expected(
        &self,
        window: usize,
        fragment_mz: f32,
        fragment_charge: u8,
        isotope: IsotopeOffset,
    ) -> f64 {
        let fragment_mass =
            ((fragment_mz - PROTON_MASS) * fragment_charge.max(1) as f32).clamp(0.0, self.mass);
        let fragment = isotope_pattern(fragment_mass);
        let rest = isotope_pattern(self.mass - fragment_mass);
        let j = (isotope.max(0) as usize).min(N_PRECURSOR_ISOTOPES - 1);
        fragment[j]
            * (j..N_PRECURSOR_ISOTOPES)
                .filter(|&k| self.windows[window].isolates[k])
                .map(|k| rest[k - j])
                .sum::<f64>()
    }

    /// The signal rows of the fragments of `precursor` with an expected signal of at least `min_expected`.
    ///
    /// The monoisotopic rows of the own window are always rows: they are the fragments of the library. Rows of the
    /// isotope peaks above M0 exist only for the fragments that `isotope_eligible` marks (see
    /// `isotope_eligible_fragments`).
    pub fn signal_rows(
        &self,
        precursor: &Precursor,
        isotope_eligible: &[bool],
        max_fragment_isotope: IsotopeOffset,
        min_expected: f64,
    ) -> Vec<SignalRow> {
        let mut rows = Vec::new();
        for window in 0..self.windows.len() {
            for fragment in 0..precursor.fragment_mz.len() {
                for isotope in MONOISOTOPIC..=max_fragment_isotope {
                    if isotope > MONOISOTOPIC && !isotope_eligible[fragment] {
                        continue;
                    }
                    let expected = self.expected(
                        window,
                        precursor.fragment_mz[fragment],
                        precursor.fragment_charge[fragment],
                        isotope,
                    );
                    let is_library_row = window == OWN_WINDOW && isotope == MONOISOTOPIC;
                    if expected >= min_expected || is_library_row {
                        rows.push(SignalRow {
                            window,
                            fragment,
                            isotope,
                            expected: expected.max(MIN_EXPECTED),
                        });
                    }
                }
            }
        }
        rows
    }

    /// The XIC and the observed m/z of each row: rows x cycles.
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

/// Abundance of the isotope peaks 0 to 4 of an averagine peptide part of `mass`, relative to its monoisotopic peak.
///
/// The number of atoms with one more neutron (13C, 15N, 2H, 17O, 33S) and the number with two more (18O, 34S) are
/// Poisson distributed with means in proportion to the mass. The isotope peak n holds all combinations of a
/// one-neutron atoms and b two-neutron atoms with a + 2 b = n. Because both numbers are Poisson, the pattern of a
/// precursor is the convolution of the patterns of its fragment and of the rest.
pub(crate) fn isotope_pattern(mass: f32) -> [f64; N_PRECURSOR_ISOTOPES] {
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
