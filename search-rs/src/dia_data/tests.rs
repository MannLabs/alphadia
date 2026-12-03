use super::*;
use numpy::ndarray::{array, Array4};
use numpy::{PyArrayMethods, PyUntypedArrayMethods};
use pyo3::Python;

const WINDOWS: [[f32; 2]; 3] = [[400.0, 425.0], [500.0, 525.0], [600.0, 625.0]];

/// Two cycles of the three WINDOWS. Spectrum `i` has the peaks `base + 10` and `base + 15` with the
/// intensity `1000 * (i + 1)`, where `base` is the lower limit of its window.
fn two_cycles() -> DIAData {
    let spectra: Vec<(f32, Vec<(f32, f32)>)> = (0..6)
        .map(|i| {
            let base = WINDOWS[i % 3][0];
            let intensity = 1000.0 * (i + 1) as f32;
            (
                i as f32,
                vec![(base + 10.0, intensity), (base + 15.0, intensity)],
            )
        })
        .collect();
    DIAData::from_spectra(&WINDOWS, &spectra)
}

#[test]
fn test_new_is_empty() {
    let dia_data = DIAData::new();
    assert_eq!(dia_data.num_observations(), 0);
    assert!(dia_data.rt_index.is_empty());
    assert_eq!(dia_data.get_valid_observations(100.0), Vec::<usize>::new());
    assert_eq!(dia_data.rt_range(), (0.0, 0.0));
    assert_eq!(dia_data.mz_range(), (0.0, 0.0));
}

#[test]
fn test_build_makes_one_observation_per_scan_with_the_window_of_the_cycle() {
    let dia_data = two_cycles();

    assert_eq!(dia_data.num_observations(), 3);
    for (observation, window) in dia_data.quadrupole_observations.iter().zip(WINDOWS) {
        assert_eq!(observation.isolation_window, window);
        assert_eq!(observation.num_cycles, 2);
    }
}

#[test]
fn test_build_assigns_spectrum_i_to_scan_i_mod_cycle_len_and_cycle_i_div_cycle_len() {
    let dia_data = two_cycles();

    // Spectrum 4 is scan 1 of cycle 1: the window 500-525, intensity 5000.
    let bin = MZIndex::global().find_closest_index(510.0);
    let (cycles, intensities) = dia_data.quadrupole_observations[1].get_slice_data(bin);
    assert_eq!(cycles, [0, 1]);
    assert_eq!(intensities, [2000.0, 5000.0]);
}

#[test]
fn test_build_sorts_the_peaks_of_a_bin_by_cycle() {
    let spectra: Vec<(f32, Vec<(f32, f32)>)> = (0..3)
        .map(|i| {
            (
                i as f32,
                vec![(520.0, 1000.0 * (i + 1) as f32), (510.0, 1.0)],
            )
        })
        .collect();
    let dia_data = DIAData::from_spectra(&[[500.0, 550.0]], &spectra);

    let bin = MZIndex::global().find_closest_index(520.0);
    let (cycles, intensities) = dia_data.quadrupole_observations[0].get_slice_data(bin);
    assert_eq!(cycles, [0, 1, 2]);
    assert_eq!(intensities, [1000.0, 2000.0, 3000.0]);
}

#[test]
fn test_build_counts_the_spectra_of_an_incomplete_last_cycle() {
    let spectra: Vec<(f32, Vec<(f32, f32)>)> = (0..5).map(|i| (i as f32, vec![])).collect();
    let dia_data = DIAData::from_spectra(&WINDOWS, &spectra);

    let num_cycles: Vec<usize> = dia_data
        .quadrupole_observations
        .iter()
        .map(|observation| observation.num_cycles)
        .collect();
    assert_eq!(num_cycles, [2, 2, 1]);
}

#[test]
fn test_build_keeps_the_rt_of_the_first_spectrum_of_each_cycle() {
    let dia_data = two_cycles();

    assert_eq!(dia_data.rt_values.to_vec(), [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
    assert_eq!(dia_data.rt_index.rt.to_vec(), [0.0, 3.0]);
}

#[test]
fn test_build_is_deterministic() {
    let (first, second) = (two_cycles(), two_cycles());

    for (a, b) in first
        .quadrupole_observations
        .iter()
        .zip(&second.quadrupole_observations)
    {
        assert_eq!(a.slice_starts, b.slice_starts);
        assert_eq!(a.cycle_indices, b.cycle_indices);
        assert_eq!(a.intensities, b.intensities);
    }
}

#[test]
fn test_build_rejects_invalid_input() {
    let cycle = || Array4::from_elem((1, 1, 1, 2), 100.0f32);
    let rt = || array![1.0f32, 2.0];
    let mz = [110.0f32, 120.0];

    let empty_cycle = DIAData::build(
        Array4::zeros((1, 0, 1, 2)),
        rt(),
        &[0, 1],
        &[1, 2],
        &mz,
        &mz,
    );
    let no_limits = DIAData::build(
        Array4::zeros((1, 1, 1, 1)),
        rt(),
        &[0, 1],
        &[1, 2],
        &mz,
        &mz,
    );
    let spectrum_lengths = DIAData::build(cycle(), rt(), &[0], &[1], &mz, &mz);
    let peak_lengths = DIAData::build(cycle(), rt(), &[0, 1], &[1, 2], &mz, &mz[..1]);
    let peak_range = DIAData::build(cycle(), rt(), &[0, 1], &[1, 3], &mz, &mz);

    for result in [
        empty_cycle,
        no_limits,
        spectrum_lengths,
        peak_lengths,
        peak_range,
    ] {
        assert!(result.is_err());
    }
}

#[test]
fn test_get_valid_observations_has_an_inclusive_lower_and_exclusive_upper_limit() {
    let dia_data = two_cycles();

    assert_eq!(dia_data.get_valid_observations(412.0), vec![0]);
    assert_eq!(dia_data.get_valid_observations(512.0), vec![1]);
    assert_eq!(dia_data.get_valid_observations(612.0), vec![2]);
    assert_eq!(dia_data.get_valid_observations(400.0), vec![0]);
    assert_eq!(dia_data.get_valid_observations(425.0), Vec::<usize>::new());
    assert_eq!(dia_data.get_valid_observations(475.0), Vec::<usize>::new());
}

#[test]
fn test_geometry_getters() {
    let dia_data = two_cycles();

    assert_eq!(dia_data.cycle_len(), 3);
    assert_eq!(dia_data.rt_range(), (0.0, 5.0));
    assert_eq!(dia_data.mz_range(), (400.0, 625.0));
}

#[test]
fn test_constant_getters() {
    let dia_data = DIAData::new();
    assert!(!dia_data.has_mobility());
    assert!(!dia_data.has_ms1());
    assert_eq!(dia_data.mobility_values(), vec![1e-6, 0.0]);
}

#[test]
fn test_array_getters() {
    let dia_data = two_cycles();
    Python::initialize();
    Python::attach(|py| {
        assert_eq!(
            dia_data.rt_values(py).to_vec().unwrap(),
            [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
        );
        assert_eq!(dia_data.cycle(py).shape(), [1, 3, 1, 2]);
    });
}
