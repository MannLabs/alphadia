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
    let ms1_window = DIAData::build(
        Array4::from_elem((1, 1, 1, 2), -1.0f32),
        rt(),
        &[0, 1],
        &[1, 2],
        &mz,
        &mz,
    );

    for result in [
        empty_cycle,
        no_limits,
        spectrum_lengths,
        peak_lengths,
        peak_range,
        ms1_window,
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

#[test]
fn test_ms1_scans_become_ms1_data_on_their_own_time_axis() {
    // Given: an MS1 survey scan (isolation [-1, -1]) before the one MS2 window of each of two cycles
    let lower = [-1.0f32, 400.0, -1.0, 400.0];
    let upper = [-1.0f32, 600.0, -1.0, 600.0];
    let peak_mz = [500.0f32, 500.5017, 300.0, 500.0, 500.5017, 300.0];
    let peak_intensity = [100.0f32, 60.0, 5.0, 200.0, 120.0, 7.0];
    let cycle = Array4::from_shape_vec((1, 1, 1, 2), vec![400.0, 600.0]).unwrap();

    // When
    let dia_data = DIAData::build_from_run(
        cycle,
        array![1.0f32, 1.1, 2.0, 2.1],
        &lower,
        &upper,
        &[0, 2, 3, 5],
        &[2, 3, 5, 6],
        &peak_mz,
        &peak_intensity,
    )
    .unwrap();

    // Then: the MS1 scans are not an MS2 window, and the cycle RT is that of the cycle's MS2 spectrum
    assert!(dia_data.has_ms1());
    assert_eq!(dia_data.quadrupole_observations.len(), 1);
    assert_eq!(dia_data.get_valid_observations(500.0), vec![0]);
    assert_eq!(dia_data.rt_index.rt.to_vec(), vec![1.1, 2.1]);
    let ms1 = dia_data.ms1.as_ref().unwrap();
    assert_eq!(ms1.rt_values.to_vec(), vec![1.0, 2.0]);
    assert_eq!(ms1.scan_range(1.5, 10.0), (1, 2));
    let mut m0 = numpy::ndarray::Array1::<f32>::zeros(2);
    let mut m1 = numpy::ndarray::Array1::<f32>::zeros(2);
    ms1.quadrupole_observation.fill_xic_slice(
        crate::mz_index::MZIndex::global(),
        &mut m0.view_mut(),
        0,
        2,
        5.0,
        500.0,
    );
    ms1.quadrupole_observation.fill_xic_slice(
        crate::mz_index::MZIndex::global(),
        &mut m1.view_mut(),
        0,
        2,
        5.0,
        500.5017,
    );
    assert_eq!(m0.to_vec(), vec![100.0, 200.0]);
    assert_eq!(m1.to_vec(), vec![60.0, 120.0]);
}

#[test]
fn test_ms1_data_needs_one_ascending_retention_time_per_scan() {
    use crate::dia_data::{build_ms1, Ms1Data};
    use numpy::ndarray::Array1;

    // Given: two peaks, one per MS1 scan
    let (peak_mz, peak_intensity) = ([500.0f32, 500.0], [1.0f32, 2.0]);

    // When / Then: ascending retention times build, no scans give no MS1 data, descending ones fail
    let built = build_ms1(&[1.0, 2.0], &[0, 1], &[1, 2], &peak_mz, &peak_intensity)
        .unwrap()
        .unwrap();
    assert_eq!(built.rt_values.to_vec(), vec![1.0, 2.0]);
    assert!(build_ms1(&[], &[], &[], &peak_mz, &peak_intensity)
        .unwrap()
        .is_none());
    assert_eq!(
        build_ms1(&[2.0, 1.0], &[0, 1], &[1, 2], &peak_mz, &peak_intensity).err(),
        Some("MS1 retention times must be ascending".to_string())
    );

    let observation = built.quadrupole_observation;
    assert!(Ms1Data::new(observation, Array1::from(vec![2.0f32, 1.0])).is_err());
}

#[test]
fn test_build_from_run_keeps_ms1_scans_off_the_ms2_cycle() {
    // Given: the three WINDOWS and an MS1 scan (isolation [-1, -1]) every third spectrum, so two MS2 scans lie
    // between two MS1 scans and the MS1 scans do not follow the MS2 cycle. Spectrum i has a peak at 500 m/z with
    // the intensity i.
    //   spectrum: 0    1   2   3    4   5   6    7   8
    //   window:   MS1  W0  W1  MS1  W2  W0  MS1  W1  W2
    let windows = [
        None,
        Some(0),
        Some(1),
        None,
        Some(2),
        Some(0),
        None,
        Some(1),
        Some(2),
    ];
    let window_limit = |side: usize| -> Vec<f32> {
        windows
            .iter()
            .map(|w| w.map_or(-1.0, |w| WINDOWS[w][side]))
            .collect()
    };
    let num_spectra = windows.len();
    let spectra: Vec<i64> = (0..num_spectra as i64).collect();
    let intensity: Vec<f32> = (0..num_spectra).map(|i| i as f32).collect();
    let mut cycle = Array4::zeros((1, 3, 1, 2));
    for (scan, &[lower, upper]) in WINDOWS.iter().enumerate() {
        cycle[[0, scan, 0, 0]] = lower;
        cycle[[0, scan, 0, 1]] = upper;
    }

    // When
    let dia_data = DIAData::build_from_run(
        cycle,
        intensity.iter().copied().collect(),
        &window_limit(0),
        &window_limit(1),
        &spectra,
        &spectra.iter().map(|i| i + 1).collect::<Vec<_>>(),
        &vec![500.0; num_spectra],
        &intensity,
    )
    .unwrap();

    // Then: the MS2 cycles start at the spectra 1 and 5, and W1 holds the spectra 2 and 7 as cycles 0 and 1
    assert_eq!(dia_data.rt_index.rt.to_vec(), vec![1.0, 5.0]);
    assert_eq!(
        dia_data.rt_values.to_vec(),
        vec![1.0, 2.0, 4.0, 5.0, 7.0, 8.0]
    );
    let mut w1 = numpy::ndarray::Array1::<f32>::zeros(2);
    dia_data.quadrupole_observations[1].fill_xic_slice(
        MZIndex::global(),
        &mut w1.view_mut(),
        0,
        2,
        5.0,
        500.0,
    );
    assert_eq!(w1.to_vec(), vec![2.0, 7.0]);
    // every MS1 scan is in the MS1 data at its own RT
    assert_eq!(
        dia_data.ms1.as_ref().unwrap().rt_values.to_vec(),
        vec![0.0, 3.0, 6.0]
    );
}

#[test]
fn test_build_from_run_rejects_an_ms2_spectrum_outside_its_scan() {
    // Given: the second MS2 spectrum has the window of the first scan of the cycle
    let lower = [400.0f32, 400.0];
    let upper = [425.0f32, 425.0];
    let cycle = Array4::from_shape_vec((1, 2, 1, 2), vec![400.0, 425.0, 500.0, 525.0]).unwrap();

    // When
    let result = DIAData::build_from_run(
        cycle,
        array![0.0f32, 1.0],
        &lower,
        &upper,
        &[0, 0],
        &[0, 0],
        &[],
        &[],
    );

    // Then
    assert_eq!(
        result.err(),
        Some("MS2 spectrum 1 has the isolation window [400.0, 425.0], but its scan 1 of the cycle has [500.0, 525.0]".to_string())
    );
}

#[test]
fn test_select_observations_ignores_the_mobility_filter_without_a_mobility_dimension() {
    use crate::traits::{DIADataTrait, MobilityFilter};

    // Given: DIA data without an ion mobility dimension and a narrow mobility window
    let dia_data = two_cycles();
    let narrow = MobilityFilter::Window {
        mobility: 1.0,
        tolerance: 0.0,
    };

    for mz in [350.0, 400.0, 412.0, 425.0, 512.0, 612.0, 700.0] {
        // When: the observations of a precursor m/z are selected with and without the window
        let expected: Vec<(usize, ())> = dia_data
            .get_valid_observations(mz)
            .into_iter()
            .map(|obs_idx| (obs_idx, ()))
            .collect();

        // Then: both give the observations of the isolation window
        assert_eq!(
            dia_data.select_observations(mz, MobilityFilter::Any),
            expected
        );
        assert_eq!(dia_data.select_observations(mz, narrow), expected);
    }
}
