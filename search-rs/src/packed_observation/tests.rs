use super::*;
use crate::constants::PPM;
use crate::traits::QuadrupoleObservationTrait;
use numpy::ndarray::Array1;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

const TOLERANCE_PPM: f32 = 15.0;

/// The intensity that the store returns for `intensity`.
pub(crate) fn stored_intensity(intensity: f32) -> f32 {
    decode_intensity(encode_intensity(intensity))
}

/// Memory footprint of `observation` in bytes.
fn memory_footprint_bytes(observation: &PackedObservation) -> usize {
    std::mem::size_of::<PackedObservation>()
        + std::mem::size_of_val(observation.peaks.as_slice())
        + std::mem::size_of_val(observation.intensities.as_slice())
        + std::mem::size_of_val(observation.block_starts.as_slice())
        + std::mem::size_of_val(observation.spectrum_cycle_idx.as_slice())
}

/// A random observation with several peaks per bin around `center_mz`, and the cycles and peaks it holds. A cycle has
/// zero, one or more spectra.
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

/// The XIC of `peaks` at `mz`, summed by bin and then by spectrum like the store.
fn reference_xic(
    cycles: &[u16],
    peaks: &[Vec<(u32, f32)>],
    cycle_start: usize,
    cycle_stop: usize,
    mz: f32,
) -> Vec<f32> {
    let delta = mz * TOLERANCE_PPM * PPM;
    let mut xic = vec![0.0f32; cycle_stop - cycle_start];
    for bin in MZIndex::global().mz_range_indices(mz - delta, mz + delta) {
        for (&cycle, spectrum) in cycles.iter().zip(peaks) {
            if !(cycle_start..cycle_stop).contains(&(cycle as usize)) {
                continue;
            }
            for &(_, intensity) in spectrum.iter().filter(|&&(b, _)| b as usize == bin) {
                xic[cycle as usize - cycle_start] += stored_intensity(intensity);
            }
        }
    }
    xic
}

/// The XIC of `observation` at `mz` over the cycles `cycle_start..cycle_stop`.
fn xic(
    observation: &PackedObservation,
    cycle_start: usize,
    cycle_stop: usize,
    tolerance: f32,
    mz: f32,
) -> Vec<f32> {
    let mut xic = vec![0.0; cycle_stop - cycle_start];
    observation.for_each_peak(
        MZIndex::global().tolerance_range(mz, tolerance),
        cycle_start,
        cycle_stop,
        |cycle, intensity, _| xic[cycle] += intensity,
    );
    xic
}

/// Adds the peaks of `observation` within `tolerance` (ppm) of `mz` to `xic` and `mean_mz`, one element per cycle.
fn add_xic_and_mz(
    observation: &PackedObservation,
    xic: &mut [f32],
    mean_mz: &mut [f32],
    tolerance: f32,
    mz: f32,
) {
    let index = MZIndex::global();
    observation.for_each_peak(
        index.tolerance_range(mz, tolerance),
        0,
        xic.len(),
        |cycle, intensity, mz_idx| {
            add_peak_with_mz(
                &mut xic[cycle],
                &mut mean_mz[cycle],
                intensity,
                index.mz[mz_idx],
            )
        },
    );
}

#[test]
fn test_for_each_peak_gives_the_peaks_of_the_mz_indices_and_cycles() {
    // Given: three m/z indices with peaks before, in and after the cycles 10 to 20
    let cycles = vec![5, 10, 12, 19, 20];
    let peaks = [
        vec![(0, 1.0)],
        vec![(0, 2.0)],
        vec![(2, 5.0)],
        vec![(0, 3.0)],
        vec![(0, 4.0)],
    ];
    let observation = PackedObservation::new([0.0, 1.0], 100, cycles, &peaks).unwrap();

    // When: the peaks of the m/z indices 0 to 2 in the cycles 10 to 20 are read
    let mut read = Vec::new();
    observation.for_each_peak(0..3, 10, 20, |cycle, intensity, mz_idx| {
        read.push((cycle, intensity, mz_idx))
    });

    // Then: each peak has its cycle from the first cycle, its intensity and its m/z index
    let expected = [(0, 2.0, 0), (9, 3.0, 0), (2, 5.0, 2)];
    assert_eq!(
        read,
        expected.map(|(cycle, intensity, mz_idx)| (cycle, stored_intensity(intensity), mz_idx))
    );
}

#[test]
fn test_the_intensity_code_is_within_0_018_percent_from_1_to_1e10() {
    let mut worst = 0.0f64;
    for i in 0..200_000 {
        let intensity = 10f64.powf(i as f64 / 200_000.0 * 10.0) as f32;
        let decoded = stored_intensity(intensity);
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
    assert_eq!(stored_intensity(1.0), 1.0);
    assert_eq!(stored_intensity(0.25), 1.0);
    assert_eq!(encode_intensity(1e12), u16::MAX);
    assert!((decode_intensity(u16::MAX) / 1e10 - 1.0).abs() < 1e-5);
}

#[test]
fn test_fill_xic_sums_the_peaks_in_the_order_of_the_store() {
    // Given: observations on both sides of MAX_SCANNED_WORDS, because the two sides read the words differently
    for (seed, peaks_per_spectrum) in [(1, 1), (2, 4), (3, 40)] {
        let (observation, cycles, peaks) =
            random_observation(seed, 300, 120, 650.0, peaks_per_spectrum);
        for mz in [650.0f32, 650.003, 649.98, 650.02] {
            for (start, stop) in [(0, 120), (10, 11), (37, 90), (119, 120), (50, 50)] {
                // When
                let sums = xic(&observation, start, stop, TOLERANCE_PPM, mz);

                // Then: exactly equal, because the order of the float sum is part of the contract
                assert_eq!(
                    sums,
                    reference_xic(&cycles, &peaks, start, stop, mz),
                    "seed {seed}, mz {mz}, cycles {start}..{stop}"
                );
            }
        }
    }
}

#[test]
fn test_fill_xic_crosses_a_block_edge() {
    // Given: two peaks in the bins on both sides of a block edge, in one spectrum
    let edge = 64 * 20_000;
    let peaks = vec![vec![(edge - 1, 10.0), (edge, 100.0)]];
    let observation = PackedObservation::new([0.0, 1.0], 1, vec![0], &peaks).unwrap();
    let mz = 0.5 * (MZIndex::global().mz[edge as usize - 1] + MZIndex::global().mz[edge as usize]);

    // When
    let sums = xic(&observation, 0, 1, 2.0, mz);

    // Then
    assert_eq!(sums, [stored_intensity(10.0) + stored_intensity(100.0)]);
}

#[test]
fn test_fill_xic_and_mz_gives_the_xic_and_the_weighted_mean_mz() {
    // Given
    let (observation, cycles, peaks) = random_observation(4, 200, 80, 800.0, 6);
    let mz = 800.0f32;
    let mut xic = vec![0.0; 80];
    let mut mean_mz = vec![0.0; 80];

    // When
    add_xic_and_mz(&observation, &mut xic, &mut mean_mz, TOLERANCE_PPM, mz);

    // Then
    assert_eq!(xic, reference_xic(&cycles, &peaks, 0, 80, mz));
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
    // Given: two observations with a peak in cycle 0, at different m/z bins and intensities
    let index = MZIndex::global();
    let low = index.find_closest_index(600.0 - 0.002);
    let high = index.find_closest_index(600.0 + 0.002);
    let first =
        PackedObservation::new([0.0, 1.0], 1, vec![0], &[vec![(low as u32, 100.0)]]).unwrap();
    let second =
        PackedObservation::new([0.0, 1.0], 1, vec![0], &[vec![(high as u32, 300.0)]]).unwrap();

    // When: both fill the same row
    let mut xic = [0.0];
    let mut mean_mz = [0.0];
    for observation in [&first, &second] {
        add_xic_and_mz(observation, &mut xic, &mut mean_mz, 20.0, 600.0);
    }

    // Then: the m/z is the mean of both peaks, weighted by their intensities
    let (i_low, i_high) = (stored_intensity(100.0), stored_intensity(300.0));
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
    // Given
    let bin = MZIndex::global().find_closest_index(500.0) as u32;
    let peaks = vec![vec![(bin, 1.0)], vec![(bin, 1.0)], vec![(bin, 1.0)]];
    let observation = PackedObservation::new([0.0, 1.0], 2, vec![0, 0, 1], &peaks).unwrap();

    // When
    let sums = xic(&observation, 0, 2, 5.0, 500.0);

    // Then
    assert_eq!(sums, [2.0, 1.0]);
    assert_eq!(observation.cycle_intensity_sums(), vec![2.0, 1.0]);
    assert_eq!(
        observation.get_slice_data(bin as usize),
        (vec![0, 0, 1], vec![1.0; 3])
    );
}

#[test]
fn test_closest_peak_and_closest_mz_count_the_peaks_of_the_cycle() {
    // Given: cycle 0 has a peak at 500.002 with intensity 0 and one at 500.004; cycle 1 has none near 500
    let index = MZIndex::global();
    let near = index.find_closest_index(500.002);
    let far = index.find_closest_index(500.004);
    let other = index.find_closest_index(700.0);
    let peaks = vec![
        vec![(near as u32, 0.0), (far as u32, 50.0)],
        vec![(other as u32, 50.0)],
    ];
    let observation = PackedObservation::new([0.0, 1.0], 2, vec![0, 1], &peaks).unwrap();

    // When / Then: the closest peak counts the peak without intensity, the closest m/z does not
    assert_eq!(
        observation.closest_peak_in_cycle(index, 0, 20.0, 500.0),
        Some(near)
    );
    assert_eq!(
        observation.closest_peak_in_cycle(index, 1, 20.0, 500.0),
        None
    );
    let mut closest = Array1::<f32>::zeros(2);
    observation.fill_closest_mz_slice(index, &(), &mut closest.view_mut(), 0, 2, 20.0, 500.0);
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
        memory_footprint_bytes(&observation),
        std::mem::size_of::<PackedObservation>() + 1000 * 6 + blocks * 4 + 100 * 2
    );
}
