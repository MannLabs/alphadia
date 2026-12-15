use super::*;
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
    // Given a precursor of 1500 Da and a fragment of 600 Da
    let (whole, fragment, rest) = (
        isotope_pattern(1500.0),
        isotope_pattern(600.0),
        isotope_pattern(900.0),
    );

    // When / Then each isotope peak of the precursor is the sum over the splits between fragment and rest
    for k in 0..N_PRECURSOR_ISOTOPES {
        let convolved: f64 = (0..=k).map(|j| fragment[j] * rest[k - j]).sum();
        assert!(
            (convolved - whole[k]).abs() < 1e-9 * whole[k].max(1.0),
            "{k}: {convolved} vs {}",
            whole[k]
        );
    }
}

#[test]
fn test_isotope_pattern_matches_averagine() {
    // Given an averagine peptide of 1500 Da: M+1 / M0 = 0.83, M+2 / M0 = 0.40, M+3 / M0 = 0.14
    let pattern = isotope_pattern(1500.0);

    assert!((pattern[1] - 0.83).abs() < 0.03, "{}", pattern[1]);
    assert!((pattern[2] - 0.40).abs() < 0.03, "{}", pattern[2]);
    assert!((pattern[3] - 0.14).abs() < 0.02, "{}", pattern[3]);
}

#[test]
fn test_expected_signal_adds_up_over_windows_and_fragment_isotopes() {
    // Given a precursor whose M0 and M+1 are in the own window and whose M+2 is in the next window
    let isolation = isolated(
        &[
            [true, true, false, false, false],
            [false, false, true, false, false],
        ],
        1500.0,
    );

    // When the expected signal of a fragment is added over the windows and the fragment isotope peaks
    let fragment_mz = 600.0 + PROTON_MASS;
    let total: f64 = (0..2)
        .flat_map(|window| (0..=2).map(move |j| (window, j)))
        .map(|(window, j)| isolation.expected(window, fragment_mz, 1, j))
        .sum();

    // Then nothing of the isolated precursor peaks M0 to M+2 is lost
    let isolated_total: f64 = isotope_pattern(1500.0)[..3].iter().sum();
    assert!(
        (total - isolated_total).abs() < 1e-6,
        "{total} vs {isolated_total}"
    );
}

#[test]
fn test_monoisotopic_fragment_in_the_next_window_comes_from_heavy_atoms_off_the_fragment() {
    // Given a window that isolates only the M+1 precursor peak, and a fragment with 40 % of the precursor mass
    let isolation = isolated(
        &[
            [true, false, false, false, false],
            [false, true, false, false, false],
        ],
        1000.0,
    );
    let fragment_mz = 400.0 + PROTON_MASS;
    let precursor_mplus1 = isotope_pattern(1000.0)[1];

    // When / Then the monoisotopic fragment gets the share with the heavy atom off the fragment, the M+1 peak the rest
    assert!(
        (isolation.expected(1, fragment_mz, 1, MONOISOTOPIC) - 0.6 * precursor_mplus1).abs() < 1e-6
    );
    assert!((isolation.expected(1, fragment_mz, 1, MPLUS1) - 0.4 * precursor_mplus1).abs() < 1e-6);
}
