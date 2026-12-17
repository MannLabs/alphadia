use super::*;
use numpy::ndarray::Array1;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

const TOLERANCE_PPM: f32 = 15.0;

/// A random observation: `num_spectra` spectra over `num_cycles` cycles (some cycles with two spectra, some with
/// none) and peaks at m/z bins around `center_mz`, several per bin and spectrum.
fn random_observation(
    seed: u64,
    num_spectra: usize,
    num_cycles: usize,
    center_mz: f32,
    peaks_per_spectrum: usize,
) -> (PackedObservation, Vec<u16>, Vec<Vec<(u32, f32)>>) {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut cycles: Vec<u16> = (0..num_spectra)
        .map(|_| rng.random_range(0..num_cycles) as u16)
        .collect();
    cycles.sort_unstable();
    let center = MZIndex::global().find_closest_index(center_mz) as i64;
    let peaks: Vec<Vec<(u32, f32)>> = (0..num_spectra)
        .map(|_| {
            (0..peaks_per_spectrum)
                .map(|_| {
                    let bin = (center + rng.random_range(-60..60)) as u32;
                    let intensity = match rng.random_range(0..10) {
                        0 => 0.0,
                        _ => 10f32.powf(rng.random_range(0.0..9.0)),
                    };
                    (bin, intensity)
                })
                .collect()
        })
        .collect();
    let observation =
        PackedObservation::new([400.0, 425.0], num_cycles, cycles.clone(), &peaks).unwrap();
    (observation, cycles, peaks)
}

/// The peaks `(bin, k, intensity)` in the order of the dense layout: by bin, then spectrum, then input order.
fn reference_order(peaks: &[Vec<(u32, f32)>]) -> Vec<(u32, usize, f32)> {
    let mut all: Vec<(u32, usize, f32)> = peaks
        .iter()
        .enumerate()
        .flat_map(|(k, spectrum)| spectrum.iter().map(move |&(bin, i)| (bin, k, i)))
        .collect();
    all.sort_by_key(|&(bin, k, _)| (bin, k));
    all
}

fn reference_xic(
    cycles: &[u16],
    peaks: &[Vec<(u32, f32)>],
    cycle_start: usize,
    cycle_stop: usize,
    mz: f32,
) -> Vec<f32> {
    let delta = mz * TOLERANCE_PPM * PPM;
    let bins = MZIndex::global().mz_range_indices(mz - delta, mz + delta);
    let mut xic = vec![0.0f32; cycle_stop - cycle_start];
    for (bin, k, intensity) in reference_order(peaks) {
        let cycle = cycles[k] as usize;
        if bins.contains(&(bin as usize)) && (cycle_start..cycle_stop).contains(&cycle) {
            xic[cycle - cycle_start] += decode_intensity(encode_intensity(intensity));
        }
    }
    xic
}

#[test]
fn test_the_intensity_code_is_within_0_018_percent_from_1_to_1e10() {
    let mut worst = 0.0f64;
    for i in 0..200_000 {
        let intensity = 10f64.powf(i as f64 / 200_000.0 * 10.0) as f32;
        let decoded = decode_intensity(encode_intensity(intensity));
        worst = worst.max(((decoded - intensity) / intensity).abs() as f64);
    }
    assert!(worst < 1.8e-4, "{worst}");
}

#[test]
fn test_the_intensity_code_keeps_zero_and_clamps() {
    assert_eq!(encode_intensity(0.0), 0);
    assert_eq!(decode_intensity(0), 0.0);
    assert_eq!(encode_intensity(-1.0), 0);
    assert_eq!(encode_intensity(f32::NAN), 0);
    assert_eq!(decode_intensity(encode_intensity(1.0)), 1.0);
    assert_eq!(decode_intensity(encode_intensity(0.25)), 1.0);
    assert_eq!(encode_intensity(1e12), u16::MAX);
    assert!((decode_intensity(u16::MAX) / 1e10 - 1.0).abs() < 1e-5);
}

#[test]
fn test_fill_xic_sums_like_the_dense_layout_in_its_order() {
    // given: few peaks per bin (short runs) and many (long runs), at m/z in the middle of a block and at a block
    // edge
    for (seed, peaks_per_spectrum) in [(1, 1), (2, 4), (3, 40)] {
        let (observation, cycles, peaks) =
            random_observation(seed, 300, 120, 650.0, peaks_per_spectrum);
        for mz in [650.0f32, 650.003, 649.98, 650.02] {
            for (start, stop) in [(0, 120), (10, 11), (37, 90), (119, 120), (50, 50)] {
                // when
                let mut xic = Array1::<f32>::zeros(stop - start);
                observation.fill_xic_slice(
                    MZIndex::global(),
                    &mut xic.view_mut(),
                    start,
                    stop,
                    TOLERANCE_PPM,
                    mz,
                );

                // then: equal, not only close, because the peaks are added in the same order
                assert_eq!(
                    xic.to_vec(),
                    reference_xic(&cycles, &peaks, start, stop, mz),
                    "seed {seed}, mz {mz}, cycles {start}..{stop}"
                );
            }
        }
    }
}

#[test]
fn test_fill_xic_crosses_a_block_edge() {
    // given: two peaks in the bins on both sides of a block edge, in one spectrum
    let edge = 64 * 20_000;
    let peaks = vec![vec![(edge - 1, 10.0), (edge, 100.0)]];
    let observation = PackedObservation::new([0.0, 1.0], 1, vec![0], &peaks).unwrap();
    let mz = 0.5 * (MZIndex::global().mz[edge as usize - 1] + MZIndex::global().mz[edge as usize]);

    // when
    let mut xic = Array1::<f32>::zeros(1);
    observation.fill_xic_slice(MZIndex::global(), &mut xic.view_mut(), 0, 1, 2.0, mz);

    // then
    assert_eq!(
        xic[0],
        decode_intensity(encode_intensity(10.0)) + decode_intensity(encode_intensity(100.0))
    );
}

#[test]
fn test_fill_xic_and_mz_gives_the_xic_and_the_weighted_mean_mz() {
    let (observation, cycles, peaks) = random_observation(4, 200, 80, 800.0, 6);
    let mz = 800.0f32;
    let mut xic = Array1::<f32>::zeros(80);
    let mut mean_mz = Array1::<f32>::zeros(80);
    observation.fill_xic_and_mz_slice(
        MZIndex::global(),
        &mut xic.view_mut(),
        &mut mean_mz.view_mut(),
        0,
        80,
        TOLERANCE_PPM,
        mz,
    );

    assert_eq!(xic.to_vec(), reference_xic(&cycles, &peaks, 0, 80, mz));
    for (cycle, &m) in mean_mz.iter().enumerate() {
        if xic[cycle] > 0.0 {
            assert!((m - mz).abs() <= mz * TOLERANCE_PPM * PPM * 1.01, "{m}");
        } else {
            assert_eq!(m, 0.0);
        }
    }
}

#[test]
fn test_fill_xic_and_mz_of_two_observations_gives_the_mean_mz_of_all_peaks() {
    // given: two observations with a peak in cycle 0, at different m/z bins and intensities
    let index = MZIndex::global();
    let low = index.find_closest_index(600.0 - 0.002);
    let high = index.find_closest_index(600.0 + 0.002);
    let first =
        PackedObservation::new([0.0, 1.0], 1, vec![0], &[vec![(low as u32, 100.0)]]).unwrap();
    let second =
        PackedObservation::new([0.0, 1.0], 1, vec![0], &[vec![(high as u32, 300.0)]]).unwrap();

    // when: both fill the same row
    let mut xic = Array1::<f32>::zeros(1);
    let mut mean_mz = Array1::<f32>::zeros(1);
    for observation in [&first, &second] {
        observation.fill_xic_and_mz_slice(
            index,
            &mut xic.view_mut(),
            &mut mean_mz.view_mut(),
            0,
            1,
            20.0,
            600.0,
        );
    }

    // then: the m/z is the mean of both peaks, weighted by their intensities
    let (i_low, i_high) = (
        decode_intensity(encode_intensity(100.0)),
        decode_intensity(encode_intensity(300.0)),
    );
    let expected = (index.mz[low] * i_low + index.mz[high] * i_high) / (i_low + i_high);
    assert_eq!(xic[0], i_low + i_high);
    assert!(
        (mean_mz[0] - expected).abs() < 1e-4,
        "{} vs {expected}",
        mean_mz[0]
    );
}

#[test]
fn test_two_spectra_of_one_cycle_add_up() {
    let bin = MZIndex::global().find_closest_index(500.0) as u32;
    let peaks = vec![vec![(bin, 1.0)], vec![(bin, 1.0)], vec![(bin, 1.0)]];
    let observation = PackedObservation::new([0.0, 1.0], 2, vec![0, 0, 1], &peaks).unwrap();

    let mut xic = Array1::<f32>::zeros(2);
    observation.fill_xic_slice(MZIndex::global(), &mut xic.view_mut(), 0, 2, 5.0, 500.0);

    assert_eq!(xic.to_vec(), vec![2.0, 1.0]);
    assert_eq!(observation.cycle_intensity_sums(), vec![2.0, 1.0]);
    assert_eq!(
        observation.get_slice_data(bin as usize),
        (vec![0, 0, 1], vec![1.0; 3])
    );
}

#[test]
fn test_closest_peak_and_closest_mz_count_the_peaks_of_the_cycle() {
    // given: cycle 0 has a peak at 500.002 with intensity 0 and one at 500.004; cycle 1 has none near 500
    let index = MZIndex::global();
    let near = index.find_closest_index(500.002);
    let far = index.find_closest_index(500.004);
    let other = index.find_closest_index(700.0);
    let peaks = vec![
        vec![(near as u32, 0.0), (far as u32, 50.0)],
        vec![(other as u32, 50.0)],
    ];
    let observation = PackedObservation::new([0.0, 1.0], 2, vec![0, 1], &peaks).unwrap();

    // when / then: the closest peak counts the peak without intensity, the closest m/z does not
    assert_eq!(
        observation.closest_peak_in_cycle(index, 0, 20.0, 500.0),
        Some(near)
    );
    assert_eq!(
        observation.closest_peak_in_cycle(index, 1, 20.0, 500.0),
        None
    );
    let mut closest = Array1::<f32>::zeros(2);
    observation.fill_closest_mz_slice(index, &mut closest.view_mut(), 0, 2, 20.0, 500.0);
    assert_eq!(closest.to_vec(), vec![index.mz[far], 0.0]);
}

#[test]
fn test_new_rejects_invalid_input() {
    let bin = |mz: f32| MZIndex::global().find_closest_index(mz) as u32;
    let peaks = vec![vec![(bin(500.0), 1.0)], vec![]];
    assert!(PackedObservation::new([0.0, 1.0], 2, vec![1, 0], &peaks).is_err());
    assert!(PackedObservation::new([0.0, 1.0], 1, vec![0, 1], &peaks).is_err());
    assert!(PackedObservation::new([0.0, 1.0], 2, vec![0], &peaks).is_err());
    let outside = vec![vec![(MZIndex::global().len() as u32, 1.0)]];
    assert!(PackedObservation::new([0.0, 1.0], 1, vec![0], &outside).is_err());
    assert!(PackedObservation::new([0.0, 1.0], 2, vec![0, 1], &peaks).is_ok());
}

#[test]
fn test_memory_is_6_bytes_per_peak_plus_the_block_index() {
    let (observation, _, _) = random_observation(5, 100, 50, 600.0, 10);
    let blocks = MZIndex::global().len().div_ceil(64) + 1;
    assert_eq!(
        observation.memory_footprint_bytes(),
        std::mem::size_of::<PackedObservation>() + 1000 * 6 + blocks * 4 + 100 * 2
    );
}
