use super::*;
use crate::dia_data::DIAData;
use crate::isotope::MPLUS1;
use crate::traits::MobilityFilter;

fn isolated(windows: &[[bool; N_PRECURSOR_ISOTOPES]], mass: f32) -> IsolatedPrecursor<DIAData> {
    IsolatedPrecursor {
        mass: Some(mass),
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
fn test_a_fully_isolating_window_gives_the_m0_fragment_an_expected_signal_of_1() {
    // Given: a precursor of 1500 Da in one window that isolates its whole envelope
    let isolation = isolated(&[[true; N_PRECURSOR_ISOTOPES]], 1500.0);
    let fragment_mz = 600.0 + PROTON_MASS;

    // When: the expected signal of the M0 fragment peak is calculated
    let monoisotopic = isolation.expected(OWN_WINDOW, fragment_mz, 1, MONOISOTOPIC);

    // Then: it is the signal of the fully isolated precursor
    assert!((monoisotopic - 1.0).abs() < 1e-9, "{monoisotopic}");
}

#[test]
fn test_without_a_charge_the_fragment_keeps_its_own_isotope_pattern() {
    // Given: a precursor without a charge in a run with one window
    let run = DIAData::from_spectra(&[[400.0, 600.0]], &[(0.0, vec![(300.0, 1.0)])]);
    let isolation = IsolatedPrecursor::new(&run, 500.0, 0, MobilityFilter::Any).unwrap();
    let fragment_mz = 600.0 + PROTON_MASS;

    // When: the expected signals of the fragment M0 and M+1 peaks are calculated
    let monoisotopic = isolation.expected(OWN_WINDOW, fragment_mz, 1, MONOISOTOPIC);
    let mplus1 = isolation.expected(OWN_WINDOW, fragment_mz, 1, MPLUS1);

    // Then: they are the averagine pattern of the fragment, in the one window of the precursor m/z
    let fragment = isotope_pattern(600.0);
    assert_eq!(isolation.windows.len(), 1);
    assert!((monoisotopic - fragment[0]).abs() < 1e-9);
    assert!((mplus1 - fragment[1]).abs() < 1e-9);
}
