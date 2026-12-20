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
    // Given: a precursor of 1500 Da and a fragment of 600 Da
    let (whole, fragment, rest) = (
        isotope_pattern(1500.0),
        isotope_pattern(600.0),
        isotope_pattern(900.0),
    );

    // When: the patterns of the fragment and of the rest are convolved
    let convolution: Vec<f64> = (0..N_PRECURSOR_ISOTOPES)
        .map(|k| (0..=k).map(|j| fragment[j] * rest[k - j]).sum())
        .collect();

    // Then: each isotope peak of the convolution equals that of the precursor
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

    // When: the expected signal of a fragment is added over the windows and the fragment isotope peaks
    let fragment_mz = 600.0 + PROTON_MASS;
    let total: f64 = (0..2)
        .flat_map(|window| (0..=2).map(move |j| (window, j)))
        .map(|(window, j)| isolation.expected(window, fragment_mz, 1, j))
        .sum();

    // Then: the total equals the signal of the isolated precursor peaks M0 to M+2
    let isolated_total: f64 = isotope_pattern(1500.0)[..3].iter().sum();
    assert!(
        (total - isolated_total).abs() < 1e-6,
        "{total} vs {isolated_total}"
    );
}

#[test]
fn test_monoisotopic_fragment_in_the_next_window_comes_from_heavy_atoms_off_the_fragment() {
    // Given: a window that isolates only the M+1 precursor peak, and a fragment with 40 % of the precursor mass
    let isolation = isolated(
        &[
            [true, false, false, false, false],
            [false, true, false, false, false],
        ],
        1000.0,
    );
    let fragment_mz = 400.0 + PROTON_MASS;
    let precursor_mplus1 = isotope_pattern(1000.0)[1];

    // When: the expected signals of the fragment M0 and M+1 peaks in that window are calculated
    let monoisotopic = isolation.expected(1, fragment_mz, 1, MONOISOTOPIC);
    let mplus1 = isolation.expected(1, fragment_mz, 1, MPLUS1);

    // Then: M0 gets the 60 % with the heavy atom on the rest, and M+1 the 40 % with the heavy atom on the fragment
    assert!((monoisotopic - 0.6 * precursor_mplus1).abs() < 1e-6);
    assert!((mplus1 - 0.4 * precursor_mplus1).abs() < 1e-6);
}
