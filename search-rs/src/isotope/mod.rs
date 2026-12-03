//! Fragment isotope peaks: their m/z, and the fragments whose isotope XICs can give isotope evidence. Scoring and
//! quantification both use these rules.
//!
//! The M+1 XIC of a fragment is at +1.00336 Da / z from the fragment m/z, and its M-1 XIC is at -1.00336 Da / z.
//!
//! Decoys must not get isotope evidence that false targets cannot get. The fragments at which a decoy can pick up the
//! signal of its target give no isotope evidence. The rules use only the library and the elution groups and are the
//! same for targets and decoys.

use crate::constants::PPM;
use crate::precursor::Precursor;
use crate::speclib_flat::PrecursorView;

/// Mass difference between the monoisotopic peak and the first 13C isotope peak (Da)
pub const ISOTOPE_SPACING: f32 = 1.003_354_8;

/// Isotope peak of an ion, counted from its monoisotopic peak in isotope spacings.
pub type IsotopeOffset = i8;
/// The isotope peak one spacing below the monoisotopic peak
pub const MMINUS1: IsotopeOffset = -1;
/// The monoisotopic peak
pub const MONOISOTOPIC: IsotopeOffset = 0;
/// The first 13C isotope peak
pub const MPLUS1: IsotopeOffset = 1;
/// Isotope peaks of an ion, from M0, that the rules treat as real peaks: M0, M+1 and M+2.
///
/// The value comes from the averagine model, not from a fit. For fragments up to 1500 Da, M+2 has up to a third of
/// the M0 intensity and M+3 has less than 10 %. A value of 2 misses the M+2 peak. A value of 4 excludes fragments
/// because of M+3 peaks that are too small to change an XIC.
const COLLIDING_ISOTOPE_PEAKS: IsotopeOffset = 3;
/// Largest isotope shift between the same ion of two precursors at which an isotope XIC of one ion overlaps a real
/// peak of the other.
///
/// The XICs of an ion cover M-1 to M+1, and the real peaks of the other ion are M0 to M+2. Thus the largest shift
/// is the distance from M-1 to M+2, which is 3.
const MAX_PAIR_ISOTOPE_SHIFT: IsotopeOffset = (COLLIDING_ISOTOPE_PEAKS - 1) - MMINUS1;
/// Proton mass (Da)
const PROTON_MASS: f32 = 1.007_276;
/// Expected M+1 / M0 intensity ratio per Da of fragment mass (averagine, Poisson approximation)
const MPLUS1_RATIO_PER_DA: f32 = 0.000_54;
/// The expected M+1 / M0 ratio is at least this value, so that the log ratio of very light fragments stays finite
const MIN_EXPECTED_MPLUS1_RATIO: f32 = 1e-3;

/// Distance between the M0 peak and the M+1 peak of an ion of `charge` (Th).
pub fn isotope_spacing(charge: u8) -> f32 {
    ISOTOPE_SPACING / charge.max(1) as f32
}

/// The m/z of the isotope peak `offset` of an ion at `mz` with `charge`.
pub fn isotope_mz(mz: f32, charge: u8, offset: IsotopeOffset) -> f32 {
    mz + offset as f32 * isotope_spacing(charge)
}

/// The expected M+1 / M0 intensity ratio of a fragment.
pub fn expected_mplus1_ratio(fragment_mz: f32, fragment_charge: u8) -> f32 {
    let charge = fragment_charge.max(1) as f32;
    let fragment_mass = (fragment_mz - PROTON_MASS) * charge;
    (MPLUS1_RATIO_PER_DA * fragment_mass).max(MIN_EXPECTED_MPLUS1_RATIO)
}

/// The m/z distance at which two m/z windows of `mass_tolerance` ppm overlap. It does not depend on the order of the
/// two m/z values.
fn pair_tolerance(mz_a: f32, mz_b: f32, mass_tolerance: f32) -> f32 {
    (mz_a + mz_b) * mass_tolerance * PPM
}

/// Whether two m/z windows of `mass_tolerance` ppm overlap.
fn windows_overlap(mz_a: f32, mz_b: f32, mass_tolerance: f32) -> bool {
    (mz_a - mz_b).abs() <= pair_tolerance(mz_a, mz_b, mass_tolerance)
}

/// Whether the same ion of two precursors is shifted by 1 to MAX_PAIR_ISOTOPE_SHIFT isotope spacings. The result does
/// not depend on the order of the two ions, so that both precursors exclude the ion.
fn is_isotope_shift(mz_a: f32, mz_b: f32, charge: u8, mass_tolerance: f32) -> bool {
    let tolerance = pair_tolerance(mz_a, mz_b, mass_tolerance);
    let difference = (mz_a - mz_b).abs();
    if difference <= tolerance {
        return false;
    }
    let spacing = isotope_spacing(charge);
    (1..=MAX_PAIR_ISOTOPE_SHIFT).any(|k| (difference - k as f32 * spacing).abs() <= tolerance)
}

/// Whether each fragment of a precursor can give isotope evidence for its candidates.
///
/// `elution_group` holds the library ions of the precursors of the precursor's elution group. It can include the
/// precursor itself: an ion at its own m/z is no isotope shift. Two kinds of fragments are not eligible:
/// - Fragments whose isotope XICs can overlap the isotope peaks of the same ion of a different precursor of the
///   elution group. A decoy is in the elution group of its target, so a decoy isotope XIC that overlaps a peak of its
///   target picks up real signal. The XICs of an ion cover its M-1, M0 and M+1 m/z, and the other precursor's ion has
///   real peaks at M0, M+1 and M+2, so the XICs overlap if the two ions are 1 to MAX_PAIR_ISOTOPE_SHIFT isotope
///   spacings apart. The relation is symmetric, so both precursors exclude the ion, and it does not use decoy labels.
///   The same ion at the same m/z belongs to a different charge state of the same peptide and does not count.
/// - Fragments whose M+1 or M-1 XIC overlaps the M0, M+1 or M+2 peak of a different fragment of the same precursor.
///   For a real peptide, such an XIC shows the peptide's own signal and not the isotope evidence of the fragment.
pub fn isotope_eligible_fragments<'a>(
    precursor: &Precursor,
    elution_group: impl IntoIterator<Item = PrecursorView<'a>>,
    mass_tolerance: f32,
) -> Vec<bool> {
    let elution_group: Vec<PrecursorView> = elution_group.into_iter().collect();
    let fragment_mz = &precursor.fragment_mz;
    let fragment_charge = &precursor.fragment_charge;

    let shifted_in_group = |i: usize| {
        elution_group.iter().any(|other| {
            (0..other.fragment_mz_library.len()).any(|j| {
                other.fragment_intensity[j] > 0.0
                    && other.fragment_number[j] == precursor.fragment_number[i]
                    && other.fragment_type[j] == precursor.fragment_type[i]
                    && other.fragment_charge[j] == precursor.fragment_charge[i]
                    && other.fragment_loss_type[j] == precursor.fragment_loss_type[i]
                    && is_isotope_shift(
                        precursor.fragment_mz_library[i],
                        other.fragment_mz_library[j],
                        fragment_charge[i],
                        mass_tolerance,
                    )
            })
        })
    };

    let collides_with_own_fragment = |i: usize| {
        let neighbours =
            [MPLUS1, MMINUS1].map(|offset| isotope_mz(fragment_mz[i], fragment_charge[i], offset));
        (0..fragment_mz.len()).filter(|&j| j != i).any(|j| {
            (0..COLLIDING_ISOTOPE_PEAKS).any(|k| {
                let peak = isotope_mz(fragment_mz[j], fragment_charge[j], k);
                neighbours
                    .iter()
                    .any(|&neighbour| windows_overlap(neighbour, peak, mass_tolerance))
            })
        })
    };

    (0..fragment_mz.len())
        .map(|i| !shifted_in_group(i) && !collides_with_own_fragment(i))
        .collect()
}

#[cfg(test)]
mod tests;
