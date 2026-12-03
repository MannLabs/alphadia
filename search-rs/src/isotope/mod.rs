//! Fragment isotope peaks: their m/z, and the fragments whose isotope XICs can give isotope evidence. Scoring and
//! quantification both use these rules.
//!
//! The M+1 XIC of a fragment is at +1.00336 Da / z from the fragment m/z, and its M-1 XIC is at -1.00336 Da / z.
//!
//! Decoys must not get isotope evidence that false targets cannot get. The fragments at which a decoy can pick up the
//! signal of its target give no isotope evidence. The rules use only the library and the elution groups and are the
//! same for targets and decoys.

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
/// Isotope peaks of a fragment, from M0, that can overlap the M+1 or M-1 XIC of a different fragment
const COLLIDING_ISOTOPE_PEAKS: IsotopeOffset = 3;
/// Largest isotope shift between the same ion of two precursors at which the M-1..M+1 XICs of one ion overlap the
/// M0..M+2 peaks of the other
const MAX_PAIR_ISOTOPE_SHIFT: u8 = 3;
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
    (mz_a + mz_b) * mass_tolerance * 1e-6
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
mod tests {
    use super::*;

    use crate::constants::{FragmentType, Loss};
    use crate::speclib_flat::{LibraryColumns, SpecLibFlat};

    const PRECURSOR_IDX: usize = 3;

    /// A precursor with singly charged y ions at `fragment_mz` and the given charges, numbered from 2
    fn precursor(fragment_mz: &[f32], fragment_charge: &[u8]) -> Precursor {
        let n = fragment_mz.len();
        Precursor {
            precursor_idx: PRECURSOR_IDX,
            mz: 500.0,
            mz_library: 500.0,
            rt: 10.0,
            rt_library: 10.0,
            naa: 20,
            fragment_mz: fragment_mz.to_vec(),
            fragment_mz_library: fragment_mz.to_vec(),
            fragment_intensity: vec![1.0; n],
            fragment_cardinality: vec![1; n],
            fragment_charge: fragment_charge.to_vec(),
            fragment_loss_type: vec![Loss::NONE; n],
            fragment_number: (2..2 + n as u8).collect(),
            fragment_position: (2..2 + n as u8).collect(),
            fragment_type: vec![FragmentType::Y; n],
            fragment_isotope: vec![MONOISOTOPIC; n],
        }
    }

    /// A library with one precursor per entry of `fragment_mz`, each with the same y ions 2, 3, .. at its m/z values,
    /// in the given elution groups
    fn library(fragment_mz: &[Vec<f32>], elution_groups: &[usize]) -> SpecLibFlat {
        let num_precursors = fragment_mz.len();
        let n = fragment_mz[0].len();
        SpecLibFlat::new(
            LibraryColumns {
                precursor_idx: (0..num_precursors).collect(),
                precursor_mz_library: vec![500.0; num_precursors],
                precursor_rt_library: vec![10.0; num_precursors],
                precursor_naa: vec![20; num_precursors],
                precursor_elution_group_idx: elution_groups.to_vec(),
                flat_frag_start_idx: (0..num_precursors).map(|p| p * n).collect(),
                flat_frag_stop_idx: (0..num_precursors).map(|p| (p + 1) * n).collect(),
                fragment_mz_library: fragment_mz.concat(),
                fragment_intensity: vec![1.0; num_precursors * n],
                fragment_cardinality: vec![1; num_precursors * n],
                fragment_charge: vec![1; num_precursors * n],
                fragment_loss_type: vec![Loss::NONE; num_precursors * n],
                fragment_number: (0..num_precursors).flat_map(|_| 2..2 + n as u8).collect(),
                fragment_position: (0..num_precursors).flat_map(|_| 2..2 + n as u8).collect(),
                fragment_type: vec![FragmentType::Y; num_precursors * n],
                ..LibraryColumns::default()
            }
            .with_default_annotations(),
        )
        .unwrap()
    }

    /// The eligibility of every precursor of `lib`, with its elution group
    fn eligibility(lib: &SpecLibFlat) -> Vec<Vec<bool>> {
        (0..lib.num_precursors())
            .map(|i| {
                isotope_eligible_fragments(&lib.get_precursor(i), lib.elution_group_members(i), 7.0)
            })
            .collect()
    }

    #[test]
    fn test_ions_two_isotope_spacings_from_the_same_ion_in_the_elution_group_are_not_eligible() {
        // Given: an elution group with a precursor, a second charge state with the same ions and a precursor whose y3
        // is two isotope spacings heavier
        let lib = library(
            &[
                vec![400.0, 1500.0],
                vec![400.0, 1500.0],
                vec![414.0, 1500.0 + 2.0 * ISOTOPE_SPACING],
            ],
            &[7, 7, 7],
        );

        // When: the eligibility of each precursor is calculated
        let eligible = eligibility(&lib);

        // Then: the y3 ion of every precursor is not eligible, and the y2 ions and the identical ions are
        assert_eq!(eligible, vec![vec![true, false]; 3]);
    }

    #[test]
    fn test_ions_of_different_elution_groups_are_not_compared() {
        // Given: two precursors whose y3 ions are one isotope spacing apart, in different elution groups
        let lib = library(
            &[vec![400.0, 1500.0], vec![414.0, 1500.0 + ISOTOPE_SPACING]],
            &[7, 8],
        );

        // When: the eligibility of each precursor is calculated
        let eligible = eligibility(&lib);

        // Then: every ion is eligible
        assert_eq!(eligible, vec![vec![true, true]; 2]);
    }

    #[test]
    fn test_fragments_whose_isotope_xic_overlaps_a_peak_of_another_fragment_are_not_eligible() {
        // Given: a fragment at 500, a fragment at its M+1 m/z, a doubly charged fragment two isotope spacings below
        // 800 and a distant fragment
        let precursor = precursor(
            &[
                500.0,
                500.0 + ISOTOPE_SPACING,
                800.0 - ISOTOPE_SPACING,
                800.0,
                1100.0,
            ],
            &[1, 1, 2, 1, 1],
        );

        // When: the eligibility is calculated
        let eligible = isotope_eligible_fragments(&precursor, [], 7.0);

        // Then: the first two fragments overlap each other, the 800 fragment's M-1 overlaps the M+2 peak of the
        // doubly charged fragment, and the distant fragment is eligible
        assert_eq!(eligible, vec![false, false, true, false, true]);
    }

    #[test]
    fn test_isotope_mz_moves_by_one_spacing_per_isotope_peak() {
        // Given: a doubly charged ion at 500 Th
        let (mz, charge) = (500.0, 2);

        // When: the m/z of its M-1, M0 and M+1 peaks are calculated
        let peaks = [MMINUS1, MONOISOTOPIC, MPLUS1].map(|offset| isotope_mz(mz, charge, offset));

        // Then: the peaks are half an isotope spacing apart, around the M0 m/z
        let half_spacing = ISOTOPE_SPACING / 2.0;
        assert_eq!(peaks, [mz - half_spacing, mz, mz + half_spacing]);
    }

    #[test]
    fn test_isotope_shift_does_not_depend_on_the_order_of_the_ions() {
        // Given: pairs of ions near the edge of the tolerance window of one and two isotope spacings
        let pairs: Vec<(f32, f32)> = (0..2000)
            .map(|i| {
                let mz = 300.0 + i as f32 * 0.7;
                let offset = (i % 7) as f32 * 0.002 - 0.006;
                (mz, mz + (1 + i % 2) as f32 * ISOTOPE_SPACING + offset)
            })
            .collect();

        // When: each pair is checked in both orders
        let results: Vec<(bool, bool)> = pairs
            .iter()
            .map(|&(a, b)| {
                (
                    is_isotope_shift(a, b, 1, 7.0),
                    is_isotope_shift(b, a, 1, 7.0),
                )
            })
            .collect();

        // Then: both orders give the same result
        for ((a, b), (forward, backward)) in pairs.iter().zip(&results) {
            assert_eq!(forward, backward, "{a} {b}");
        }
    }
}
