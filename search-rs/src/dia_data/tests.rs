use super::*;
use numpy::PyArrayMethods;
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
    assert_eq!(intensities, qs(&[2000.0, 5000.0]));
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
    assert_eq!(intensities, qs(&[1000.0, 2000.0, 3000.0]));
}

#[test]
fn test_every_observation_has_the_cycles_of_the_run_also_with_an_incomplete_last_cycle() {
    let spectra: Vec<(f32, Vec<(f32, f32)>)> = (0..5).map(|i| (i as f32, vec![])).collect();
    let dia_data = DIAData::from_spectra(&WINDOWS, &spectra);

    let num_cycles: Vec<usize> = dia_data
        .quadrupole_observations
        .iter()
        .map(|observation| observation.num_cycles)
        .collect();
    assert_eq!(num_cycles, [2, 2, 2]);
    assert_eq!(dia_data.num_cycles(), 2);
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
        assert_eq!(a, b);
    }
}

#[test]
fn test_from_cycle_rejects_invalid_input() {
    let fixture = || {
        RunFixture::new(
            &[[100.0, 200.0]],
            &[(1.0, vec![(110.0, 1.0)]), (2.0, vec![(120.0, 1.0)])],
        )
    };
    let build = |fixture: &RunFixture| DIAData::from_cycle(&fixture.run(), &fixture.cycle_idx);

    let mut spectrum_lengths = fixture();
    spectrum_lengths.start.pop();
    let mut peak_lengths = fixture();
    peak_lengths.intensity.pop();
    let mut peak_range = fixture();
    peak_range.stop[1] = 3;
    let mut window_lengths = fixture();
    window_lengths.lower.pop();
    let mut cycle_lengths = fixture();
    cycle_lengths.cycle_idx.pop();
    let mut gap = fixture();
    gap.cycle_idx[1] = Some(2);
    let mut descending = fixture();
    descending.cycle_idx = vec![Some(1), Some(0)];

    for (name, invalid) in [
        ("spectrum lengths", spectrum_lengths),
        ("peak lengths", peak_lengths),
        ("peak range", peak_range),
        ("window lengths", window_lengths),
        ("cycle lengths", cycle_lengths),
        ("gap", gap),
        ("descending", descending),
    ] {
        assert!(build(&invalid).is_err(), "{name}");
    }
    assert!(build(&fixture()).is_ok());
}

#[test]
fn test_from_cycle_rejects_more_cycles_than_u16_can_index() {
    // Given: one spectrum without peaks per cycle
    let num_cycles = u16::MAX as usize + 2;
    let spectra: Vec<(f32, Vec<(f32, f32)>)> =
        (0..num_cycles).map(|i| (i as f32, vec![])).collect();
    let fixture = RunFixture::new(&[[400.0, 425.0]], &spectra);

    // When
    let result = DIAData::from_cycle(&fixture.run(), &fixture.cycle_idx);

    // Then
    assert_eq!(
        result.err(),
        Some("65537 DIA cycles are more than the 65536 an observation can index".to_string())
    );
    let fits = DIAData::from_cycle(
        &fixture.run(),
        &fixture.cycle_idx[..num_cycles - 1]
            .iter()
            .copied()
            .chain([None])
            .collect::<Vec<_>>(),
    );
    assert_eq!(fits.unwrap().num_cycles(), 65536);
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

    assert_eq!(dia_data.num_cycles(), 2);
    assert_eq!(dia_data.cycle_duration(), 3.0);
    assert_eq!(dia_data.pattern_len(), 3);
    assert_eq!(dia_data.cycles_per_pattern(), 1);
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
    });
}

#[test]
fn test_ms1_scans_become_ms1_data_on_their_own_time_axis() {
    // Given: one MS1 survey scan (isolation [-1, -1]) and one MS2 window per cycle, two cycles
    let windows = [[-1.0f32, -1.0], [400.0, 600.0]];
    let spectra = [
        (1.0, vec![(500.0, 100.0), (500.5017, 60.0)]),
        (1.1, vec![(300.0, 5.0)]),
        (2.0, vec![(500.0, 200.0), (500.5017, 120.0)]),
        (2.1, vec![(300.0, 7.0)]),
    ];

    // When
    let dia_data = DIAData::from_spectra(&windows, &spectra);

    // Then: the MS1 scans are not an MS2 window; the MS2 window is the first MS2 spectrum of its cycle
    assert!(dia_data.has_ms1());
    assert_eq!(dia_data.quadrupole_observations.len(), 1);
    assert_eq!(dia_data.observation_positions, vec![0.0]);
    assert_eq!(dia_data.get_valid_observations(500.0), vec![0]);
    // the cycle RT is that of the cycle's first MS2 spectrum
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
    assert_eq!(m0.to_vec(), qs(&[100.0, 200.0]));
    assert_eq!(m1.to_vec(), qs(&[60.0, 120.0]));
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
fn test_from_cycle_keeps_ms1_scans_off_the_ms2_cycle() {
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
    let fixture = run_of(&windows, &[0, 0, 0, 1, 1, 1]);

    // When
    let dia_data = DIAData::from_cycle(&fixture.run(), &fixture.cycle_idx).unwrap();

    // Then: the MS2 cycles start at the spectra 1 and 5, and W1 holds the spectra 2 and 7 as cycles 0 and 1
    assert_eq!(dia_data.rt_index.rt.to_vec(), vec![1.0, 5.0]);
    assert_eq!(
        dia_data.rt_values.to_vec(),
        vec![1.0, 2.0, 4.0, 5.0, 7.0, 8.0]
    );
    assert_eq!(xic(&dia_data, 1, 2), qs(&[2.0, 7.0]));
    assert_eq!(
        dia_data.observation_positions,
        vec![0.0, 1.0 / 3.0, 2.0 / 3.0]
    );
    // every MS1 scan is in the MS1 data at its own RT
    assert_eq!(
        dia_data.ms1.as_ref().unwrap().rt_values.to_vec(),
        vec![0.0, 3.0, 6.0]
    );
}

/// A run with the window `WINDOWS[w]` for `Some(w)` and an MS1 scan for `None`, and `cycles[k]` as the cycle of
/// the k-th MS2 spectrum (`u32::MAX` for padding). Spectrum i has the RT i and one peak at 500 m/z with the
/// intensity i.
fn run_of(windows: &[Option<usize>], cycles: &[u32]) -> RunFixture {
    let num_spectra = windows.len();
    let limit = |side: usize| -> Vec<f32> {
        windows
            .iter()
            .map(|w| w.map_or(-1.0, |w| WINDOWS[w][side]))
            .collect()
    };
    let spectra: Vec<i64> = (0..num_spectra as i64).collect();
    RunFixture {
        rt: (0..num_spectra).map(|i| i as f32).collect(),
        lower: limit(0),
        upper: limit(1),
        start: spectra.clone(),
        stop: spectra.iter().map(|i| i + 1).collect(),
        mz: vec![500.0; num_spectra],
        intensity: (0..num_spectra).map(|i| i as f32).collect(),
        cycle_idx: cycles
            .iter()
            .map(|&c| (c != u32::MAX).then_some(c))
            .collect(),
    }
}

/// The XIC at 500 m/z of observation `observation` over the cycles `0..num_cycles`.
fn xic(dia_data: &DIAData, observation: usize, num_cycles: usize) -> Vec<f32> {
    let mut xic = numpy::ndarray::Array1::<f32>::zeros(num_cycles);
    dia_data.quadrupole_observations[observation].fill_xic_slice(
        MZIndex::global(),
        &mut xic.view_mut(),
        0,
        num_cycles,
        5.0,
        500.0,
    );
    xic.to_vec()
}

#[test]
fn test_from_cycle_drops_padding_and_ends_the_rt_index_at_the_trailing_padding() {
    // Given: a padding spectrum (W1) before and after two cycles of W0 W2, and MS1 scans in between
    //   spectrum: 0   1    2   3   4    5   6   7    8   9
    //   window:   W1  MS1  W0  W2  MS1  W0  W2  MS1  W1  MS1
    //   cycle:    -        0   0        1   1        -
    let windows = [
        Some(1),
        None,
        Some(0),
        Some(2),
        None,
        Some(0),
        Some(2),
        None,
        Some(1),
        None,
    ];
    let padding = u32::MAX;
    let fixture = run_of(&windows, &[padding, 0, 0, 1, 1, padding]);

    // When
    let dia_data = DIAData::from_cycle(&fixture.run(), &fixture.cycle_idx).unwrap();

    // Then: no padding spectrum is in an observation, and W1 is no observation
    assert_eq!(dia_data.num_observations(), 2);
    assert_eq!(dia_data.mz_range(), (400.0, 625.0));
    assert_eq!(dia_data.rt_values.to_vec(), vec![2.0, 3.0, 5.0, 6.0]);
    assert_eq!(xic(&dia_data, 0, 2), qs(&[2.0, 5.0]));
    // the last cycle ends at the trailing padding spectrum 8, so the MS1 scan 9 is never read
    assert_eq!(dia_data.rt_index.rt.to_vec(), vec![2.0, 5.0]);
    assert_eq!(dia_data.rt_index.cycle_start_rt(2), 8.0);
    let ms1 = dia_data.ms1.as_ref().unwrap();
    let (start, stop) = ms1.scan_range(
        dia_data.rt_index.cycle_start_rt(0),
        dia_data.rt_index.cycle_start_rt(2),
    );
    assert_eq!(
        ms1.rt_values
            .slice(numpy::ndarray::s![start..stop])
            .to_vec(),
        vec![4.0, 7.0]
    );
}

#[test]
fn test_without_trailing_padding_the_rt_index_has_no_end() {
    let dia_data = two_cycles();
    assert_eq!(dia_data.rt_index.cycle_start_rt(2), f32::INFINITY);
}

#[test]
fn test_from_cycle_makes_one_observation_per_window_of_several_cycles_per_pattern() {
    // Given: two alternating schemes W0 W1 and W2 W0, one spectrum of each window per cycle; W0 is in both schemes
    //   spectrum: 0   1   2   3   4   5   6   7
    //   window:   W0  W1  W2  W0  W0  W1  W2  W0
    //   cycle:    0   0   1   1   2   2   3   3
    let windows = [0, 1, 2, 0, 0, 1, 2, 0].map(Some);
    let fixture = run_of(&windows, &[0, 0, 1, 1, 2, 2, 3, 3]);

    // When
    let dia_data = DIAData::from_cycle(&fixture.run(), &fixture.cycle_idx).unwrap();

    // Then: W0 is one observation with a spectrum in every cycle; W1 and W2 in every other cycle
    assert_eq!(dia_data.num_observations(), 3);
    assert_eq!(dia_data.num_cycles(), 4);
    assert_eq!(xic(&dia_data, 0, 4), qs(&[0.0, 3.0, 4.0, 7.0]));
    assert_eq!(xic(&dia_data, 1, 4), qs(&[1.0, 0.0, 5.0, 0.0]));
    assert_eq!(xic(&dia_data, 2, 4), qs(&[0.0, 2.0, 0.0, 6.0]));
    assert_eq!(dia_data.observation_positions, vec![0.0, 0.5, 0.0]);
    assert_eq!(dia_data.rt_index.rt.to_vec(), vec![0.0, 2.0, 4.0, 6.0]);
}

#[test]
fn test_two_spectra_of_one_window_in_one_cycle_add_up() {
    // Given: a priority window W0 measured twice per cycle
    let windows = [0, 1, 0, 2, 0, 1, 0, 2].map(Some);
    let fixture = run_of(&windows, &[0, 0, 0, 0, 1, 1, 1, 1]);

    // When
    let dia_data = DIAData::from_cycle(&fixture.run(), &fixture.cycle_idx).unwrap();

    // Then
    assert_eq!(
        xic(&dia_data, 0, 2),
        vec![qs(&[0.0])[0] + qs(&[2.0])[0], qs(&[4.0])[0] + qs(&[6.0])[0]]
    );
}

#[test]
fn test_from_run_detects_the_cycle() {
    // Given: constant padding (W1), then 6 cycles W0 W2 with an MS1 scan before each cycle
    let mut windows = vec![Some(1); 3];
    for _ in 0..6 {
        windows.extend([None, Some(0), Some(2)]);
    }
    let fixture = run_of(&windows, &[]);

    // When
    let dia_data = DIAData::from_run(&fixture.run()).unwrap();

    // Then
    assert_eq!(dia_data.num_cycles(), 6);
    assert_eq!(dia_data.pattern_len(), 2);
    assert_eq!(dia_data.cycles_per_pattern(), 1);
    assert_eq!(dia_data.num_observations(), 2);
    assert_eq!(
        dia_data.rt_index.rt.to_vec(),
        vec![4.0, 7.0, 10.0, 13.0, 16.0, 19.0]
    );
    assert_eq!(dia_data.ms1.as_ref().unwrap().rt_values.len(), 6);
}

#[test]
fn test_from_run_fails_without_a_cycle() {
    let fixture = run_of(&[Some(0), Some(1), Some(2)], &[]);
    let error = DIAData::from_run(&fixture.run()).err().unwrap();
    assert!(error.contains("step 1"), "{error}");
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

/// The intensities as the packed store keeps them.
fn qs(intensities: &[f32]) -> Vec<f32> {
    use crate::packed_observation::{decode_intensity, encode_intensity};
    intensities
        .iter()
        .map(|&i| decode_intensity(encode_intensity(i)))
        .collect()
}
