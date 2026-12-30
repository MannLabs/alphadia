use super::*;
use crate::constants::PROTON_MASS;
use crate::dia_data::DIAData;
use crate::isotope::MPLUS1;

fn isolated(windows: &[[bool; N_PRECURSOR_ISOTOPES]], mass: f32) -> IsolatedPrecursor<DIAData> {
    IsolatedPrecursor {
        mass,
        windows: windows
            .iter()
            .enumerate()
            .map(|(index, &isolates)| IsolatedWindow {
                observations: vec![(index, ())],
                isolates,
            })
            .collect(),
    }
}

#[test]
fn test_isotope_pattern_of_a_precursor_is_the_convolution_of_its_parts() {
    // Given: a precursor of 1500 Da and a fragment of 600 Da
    let (whole, fragment, rest) = (
        isotope_pattern(1500.0),
        isotope_pattern(600.0),
        isotope_pattern(900.0),
    );

    // When: the fragment pattern and the complementary pattern are convolved
    let convolution: Vec<f64> = (0..N_PRECURSOR_ISOTOPES)
        .map(|k| (0..=k).map(|j| fragment[j] * rest[k - j]).sum())
        .collect();

    // Then: the convolution equals the precursor pattern
    for (k, &convolved) in convolution.iter().enumerate() {
        assert!(
            (convolved - whole[k]).abs() < 1e-9 * whole[k].max(1.0),
            "{k}: {convolved} vs {}",
            whole[k]
        );
    }
}

#[test]
fn test_isotope_pattern_matches_averagine() {
    // Given: an averagine peptide of 1500 Da
    let peptide_mass = 1500.0;

    // When: its isotope pattern is calculated
    let pattern = isotope_pattern(peptide_mass);

    // Then: M+1 / M0 = 0.83, M+2 / M0 = 0.40 and M+3 / M0 = 0.14
    assert!((pattern[1] - 0.83).abs() < 0.03, "{}", pattern[1]);
    assert!((pattern[2] - 0.40).abs() < 0.03, "{}", pattern[2]);
    assert!((pattern[3] - 0.14).abs() < 0.02, "{}", pattern[3]);
}

#[test]
fn test_expected_signal_adds_up_over_windows_and_fragment_isotopes() {
    // Given: a precursor with M0 and M+1 in the own window and M+2 in the next window
    let isolation = isolated(
        &[
            [true, true, false, false, false],
            [false, false, true, false, false],
        ],
        1500.0,
    );

    // When: the expected fragment signal is summed over both windows and the fragment peaks M0 to M+2
    let fragment_mz = 600.0 + PROTON_MASS;
    let total: f64 = (0..2)
        .flat_map(|window| (0..=2).map(move |j| (window, j)))
        .map(|(window, j)| isolation.expected(window, fragment_mz, 1, j))
        .sum();

    // Then: the sum is the share of the precursor peaks M0 to M+2 in the complementary envelope
    let complementary_total: f64 = isotope_pattern(900.0).iter().sum();
    let isolated_total: f64 =
        isotope_pattern(1500.0)[..3].iter().sum::<f64>() / complementary_total;
    assert!(
        (total - isolated_total).abs() < 1e-6,
        "{total} vs {isolated_total}"
    );
}

#[test]
fn test_monoisotopic_fragment_in_the_next_window_comes_from_heavy_atoms_off_the_fragment() {
    // Given: a window that isolates only the precursor M+1 peak, and a fragment with 40 % of the precursor mass
    let isolation = isolated(
        &[
            [true, false, false, false, false],
            [false, true, false, false, false],
        ],
        1000.0,
    );
    let fragment_mz = 400.0 + PROTON_MASS;
    let precursor_mplus1 = isotope_pattern(1000.0)[1] / isotope_pattern(600.0).iter().sum::<f64>();

    // When: the expected signals of fragment M0 and fragment M+1 in that window are calculated
    let monoisotopic = isolation.expected(1, fragment_mz, 1, MONOISOTOPIC);
    let mplus1 = isolation.expected(1, fragment_mz, 1, MPLUS1);

    // Then: fragment M0 gets 60 % (extra neutron on the complementary part) and fragment M+1 gets 40 %
    assert!((monoisotopic - 0.6 * precursor_mplus1).abs() < 1e-6);
    assert!((mplus1 - 0.4 * precursor_mplus1).abs() < 1e-6);
}

#[test]
fn test_new_groups_the_precursor_peaks_by_the_window_that_isolates_them() {
    // Given: a run with the windows 499 to 500.3 and 500.3 to 502, and a precursor at m/z 500 with charge 2
    let run = DIAData::from_spectra(
        &[[499.0, 500.3], [500.3, 502.0]],
        &[(0.0, vec![]), (1.0, vec![])],
    );

    // When: the precursor and a precursor outside both windows are isolated
    let isolation = IsolatedPrecursor::new(&run, 500.0, 2, MobilityFilter::Any).unwrap();
    let outside = IsolatedPrecursor::new(&run, 450.0, 2, MobilityFilter::Any);

    // Then: the first window isolates M0, the second M+1 to M+3, and no window M+4 (m/z 502.007).
    // A precursor whose M0 peak is in no window is not isolated.
    let isolates: Vec<_> = isolation.windows.iter().map(|w| w.isolates).collect();
    assert_eq!(
        isolates,
        vec![
            [true, false, false, false, false],
            [false, true, true, true, false],
        ]
    );
    assert_eq!(isolation.mass, neutral_mass(500.0, 2));
    assert!(outside.is_none());
}

#[test]
fn test_fragment_rows_sum_the_own_window_and_each_other_window_that_reaches_the_limit() {
    // Given: a precursor of 1000 Da with M0 in the own window and M+1 and M+2 in the next window, and two
    // isotope-eligible fragments of 200 Da and 800 Da
    let isolation = isolated(
        &[
            [true, false, false, false, false],
            [false, true, true, false, false],
        ],
        1000.0,
    );
    let precursor = Precursor {
        fragment_mz: vec![200.0 + PROTON_MASS, 800.0 + PROTON_MASS],
        fragment_charge: vec![1, 1],
        ..Precursor::default()
    };
    let rows = |limit| -> Vec<_> {
        isolation
            .fragment_rows(&precursor, &[true, true], limit)
            .into_iter()
            .map(|row| (row.fragment, row.isotope, row.windows))
            .collect()
    };

    // When / Then: with the limit 0.2, the M0 rows come first. The M0 row of the 200 Da fragment also sums the next
    // window (0.35), the M0 row of the 800 Da fragment does not (0.11). The M+1 row of the 200 Da fragment has too
    // little signal for any window (0.10) and is left out.
    assert_eq!(
        rows(0.2),
        vec![
            (0, MONOISOTOPIC, vec![0, 1]),
            (1, MONOISOTOPIC, vec![0]),
            (1, MPLUS1, vec![1]),
        ]
    );
    // When / Then: with the limit 0.9, the own window still holds the M0 rows (0.63 and 0.89)
    assert_eq!(
        rows(0.9),
        vec![(0, MONOISOTOPIC, vec![0]), (1, MONOISOTOPIC, vec![0])]
    );
}
