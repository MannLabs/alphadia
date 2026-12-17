use super::*;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

/// One sweep of `n` windows of `width` from `lower`, overlapping by `overlap`.
fn sweep(lower: f32, width: f32, n: usize, overlap: f32) -> Vec<[f32; 2]> {
    (0..n)
        .map(|i| {
            let lo = lower + i as f32 * width;
            [lo - overlap, lo + width + overlap]
        })
        .collect()
}

/// `num_schemes` sweeps of 100 windows of 10 m/z, each shifted by 10 / num_schemes m/z.
fn schemes(num_schemes: usize, overlap: f32) -> Vec<[f32; 2]> {
    (0..num_schemes)
        .flat_map(|s| {
            sweep(
                400.0 + s as f32 * 10.0 / num_schemes as f32,
                10.0,
                100,
                overlap,
            )
        })
        .collect()
}

fn repeat(pattern: &[[f32; 2]], num: usize) -> Vec<[f32; 2]> {
    pattern
        .iter()
        .copied()
        .cycle()
        .take(pattern.len() * num)
        .collect()
}

fn detect(windows: &[[f32; 2]]) -> Result<DiaCycle, String> {
    let lower: Vec<f32> = windows.iter().map(|w| w[0]).collect();
    let upper: Vec<f32> = windows.iter().map(|w| w[1]).collect();
    detect_dia_cycle(&lower, &upper)
}

fn random_windows(rng: &mut StdRng, n: usize) -> Vec<[f32; 2]> {
    (0..n)
        .map(|_| {
            let lo = rng.random_range(300.0f32..1200.0).round();
            [lo, lo + rng.random_range(2.0f32..30.0).round()]
        })
        .collect()
}

/// The cycle starts of `cycle`: the positions where the cycle index changes, padding excluded.
fn boundaries(cycle: &DiaCycle) -> Vec<usize> {
    let mut previous = None;
    let mut result = vec![];
    for (i, &c) in cycle.cycle_idx.iter().enumerate() {
        if c.is_some() && c != previous {
            result.push(i);
        }
        if c.is_some() {
            previous = c;
        }
    }
    result
}

#[test]
fn test_standard_dia_with_constant_padding_before() {
    // given: the cases of the Python cycle detection, constant padding (0) before a repeating cycle
    for (start, len, num_cycles) in [(0, 5, 10), (3, 5, 4), (17, 7, 12), (99, 9, 49), (50, 6, 30)] {
        let mut windows = vec![[0.0, 0.0]; start];
        windows.extend(repeat(&sweep(400.0, 25.0, len, 0.0), num_cycles));

        // when
        let cycle = detect(&windows).unwrap();

        // then
        assert_eq!(cycle.pattern_len, len);
        assert_eq!(cycle.cycles_per_pattern, 1);
        assert_eq!(cycle.start, start);
        assert_eq!(cycle.stop, windows.len());
        assert_eq!(cycle.num_cycles(), num_cycles);
        let expected: Vec<Option<u32>> = (0..windows.len())
            .map(|i| (i >= start).then(|| ((i - start) / len) as u32))
            .collect();
        assert_eq!(cycle.cycle_idx, expected);
    }
}

#[test]
fn test_a_constant_signature_is_an_error() {
    let error = detect(&[[1.0, 2.0]; 12]).unwrap_err();
    assert!(error.contains("step 1"), "{error}");
}

#[test]
fn test_a_signature_without_repeat_is_an_error() {
    let mut rng = StdRng::seed_from_u64(1);
    let error = detect(&random_windows(&mut rng, 200)).unwrap_err();
    assert!(error.contains("step 1"), "{error}");
}

#[test]
fn test_four_alternating_schemes_are_one_pattern_of_four_cycles() {
    for overlap in [0.0, 1.0] {
        // given
        let windows = repeat(&schemes(4, overlap), 20);

        // when
        let cycle = detect(&windows).unwrap();

        // then
        assert_eq!(cycle.pattern_len, 400);
        assert_eq!(cycle.cycles_per_pattern, 4);
        assert_eq!(cycle.num_cycles(), 80);
        assert_eq!(
            boundaries(&cycle),
            (0..80).map(|c| c * 100).collect::<Vec<_>>()
        );
    }
}

#[test]
fn test_a_priority_window_twice_per_sweep_does_not_start_a_cycle() {
    // given: a priority window in the middle of the m/z range and one below it, each inserted twice per sweep
    for priority in [[650.0, 652.0], [380.0, 382.0]] {
        let mut pattern = vec![];
        for s in 0..4 {
            let mut one_sweep = sweep(400.0 + s as f32 * 2.5, 10.0, 100, 1.0);
            one_sweep.insert(70, priority);
            one_sweep.insert(20, priority);
            pattern.extend(one_sweep);
        }
        let windows = repeat(&pattern, 10);

        // when
        let cycle = detect(&windows).unwrap();

        // then
        assert_eq!(cycle.pattern_len, 408);
        assert_eq!(cycle.cycles_per_pattern, 4);
        assert_eq!(
            boundaries(&cycle),
            (0..40).map(|c| c * 102).collect::<Vec<_>>()
        );
    }
}

#[test]
fn test_padding_before_and_after_and_a_start_mid_sweep_are_dropped() {
    // given: constant and random padding, then the method starting mid-sweep, then random padding
    let mut rng = StdRng::seed_from_u64(1);
    let pattern = schemes(4, 1.0);
    let mut windows = vec![[0.0, 0.0]; 300];
    windows.extend(random_windows(&mut rng, 1500));
    let method_start = windows.len();
    windows.extend(repeat(&pattern, 30).into_iter().skip(163));
    let method_stop = windows.len();
    windows.extend(random_windows(&mut rng, 300));

    // when
    let cycle = detect(&windows).unwrap();

    // then: the incomplete sweep at the start (37 spectra) is padding
    assert_eq!(cycle.pattern_len, 400);
    assert_eq!(cycle.cycles_per_pattern, 4);
    assert_eq!(cycle.start, method_start + 37);
    assert_eq!(cycle.stop, method_stop);
    assert!(cycle.cycle_idx[..cycle.start].iter().all(Option::is_none));
    assert!(cycle.cycle_idx[cycle.stop..].iter().all(Option::is_none));
    // 120 sweeps minus the incomplete first one
    assert_eq!(cycle.num_cycles(), 118);
    let expected: Vec<usize> = (0..118).map(|c| cycle.start + c * 100).collect();
    assert_eq!(boundaries(&cycle), expected);
}

#[test]
fn test_the_incomplete_last_cycle_is_kept() {
    // given
    let pattern = sweep(400.0, 25.0, 10, 0.0);
    let mut windows = repeat(&pattern, 5);
    windows.extend_from_slice(&pattern[..4]);

    // when
    let cycle = detect(&windows).unwrap();

    // then
    assert_eq!(cycle.stop, 54);
    assert_eq!(cycle.num_cycles(), 6);
    assert_eq!(cycle.cycle_idx[53], Some(5));
}

#[test]
fn test_an_interruption_in_the_middle_is_an_error() {
    // given
    let mut rng = StdRng::seed_from_u64(1);
    let pattern = sweep(400.0, 25.0, 10, 0.0);
    let mut windows = repeat(&pattern, 30);
    windows.extend(random_windows(&mut rng, 7));
    windows.extend(repeat(&pattern, 10));

    // when
    let error = detect(&windows).unwrap_err();

    // then
    assert!(error.contains("step 1"), "{error}");
}

#[test]
fn test_scheduled_windows_are_an_error() {
    // given: the windows move by 1 m/z every 10 cycles
    let windows: Vec<[f32; 2]> = (0..10)
        .flat_map(|block| repeat(&sweep(400.0 + block as f32, 10.0, 31, 0.0), 10))
        .collect();

    // when / then
    assert!(detect(&windows).is_err());
}

#[test]
fn test_padding_that_repeats_with_a_shorter_lag_is_an_error() {
    // given: the method changes from a sweep of 5 windows to a sweep of 8 windows in the second quarter
    let mut windows = repeat(&sweep(300.0, 10.0, 5, 0.0), 20);
    windows.extend(repeat(&sweep(400.0, 25.0, 8, 0.0), 40));

    // when
    let error = detect(&windows).unwrap_err();

    // then
    assert!(error.contains("step 2"), "{error}");
    assert!(error.contains("lag 5"), "{error}");
}

#[test]
fn test_lengths_must_agree() {
    assert!(detect_dia_cycle(&[1.0], &[]).is_err());
}

#[test]
fn test_detection_is_fast_on_a_whole_run() {
    // given: 4 schemes with overlaps over 1,546 passes, as the simulated run
    let windows = repeat(&schemes(4, 1.0), 1546 / 4);

    // when
    let time = std::time::Instant::now();
    let cycle = detect(&windows).unwrap();

    // then
    assert_eq!(cycle.num_cycles(), 1544);
    assert!(time.elapsed().as_secs_f32() < 2.0);
}

#[test]
fn test_half_sweeps_that_each_cover_part_of_the_range_are_one_cycle() {
    // given: 300 windows of 2 m/z that tile 380 to 980, measured as two rising half-sweeps of alternating windows,
    // as on an Orbitrap Astral method
    let tiles = sweep(380.0, 2.0, 300, 0.0);
    let pattern: Vec<[f32; 2]> = tiles
        .iter()
        .step_by(2)
        .chain(tiles.iter().skip(1).step_by(2))
        .copied()
        .collect();
    let windows = repeat(&pattern, 10);

    // when
    let cycle = detect(&windows).unwrap();

    // then: a cycle is the whole pattern, so every window is measured once per cycle
    assert_eq!(cycle.pattern_len, 300);
    assert_eq!(cycle.cycles_per_pattern, 1);
    assert_eq!(cycle.start, 0);
    assert_eq!(cycle.num_cycles(), 10);
}

#[test]
fn test_partial_sweeps_are_merged_until_they_cover_the_range() {
    // given: a full sweep, then the upper and the lower half of the range as two sweeps, then a full sweep
    let full = sweep(400.0, 10.0, 60, 0.0);
    let mut pattern = full.clone();
    pattern.extend(sweep(700.0, 10.0, 30, 0.0));
    pattern.extend(sweep(400.0, 10.0, 30, 0.0));
    pattern.extend(sweep(400.5, 10.0, 60, 0.0));
    let windows = repeat(&pattern, 8);

    // when
    let cycle = detect(&windows).unwrap();

    // then: three cycles per pattern, the half sweeps one cycle
    assert_eq!(cycle.pattern_len, 180);
    assert_eq!(cycle.cycles_per_pattern, 3);
    assert_eq!(&boundaries(&cycle)[..4], &[0, 60, 120, 180]);
}

#[test]
fn test_covered_length_merges_overlapping_windows() {
    assert_eq!(covered_length(&[(0.0, 2.0), (1.0, 3.0), (5.0, 6.0)]), 4.0);
    assert_eq!(covered_length(&[]), 0.0);
}
