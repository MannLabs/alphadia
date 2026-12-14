use super::*;
use crate::dense_xic_observation::DenseXICObservation;
use crate::traits::{DIADataTrait, MobilityFilter};

const FRAGMENT_MZ: f32 = 600.0;

/// Two window groups over 4 scans (1/K0 1.5, 1.25, 1.0, 0.75, exact in f32 so a mobility
/// window can end exactly on a scan). Every scan of both groups has one peak at `FRAGMENT_MZ`.
/// - group 0: scans 0-2 isolate 400-500, scan 3 isolates 900-1000; peaks in cycle 1 with
///   intensity 10^scan, so each scan's contribution is visible in the sum.
/// - group 1: every scan isolates 700-800; peaks in cycle 2 with intensity 2 * 10^scan.
fn tims_data() -> TimsDIAData {
    let group_0 = observation(
        vec![
            Some([400.0, 500.0]),
            Some([400.0, 500.0]),
            Some([400.0, 500.0]),
            Some([900.0, 1000.0]),
        ],
        1,
        [1.0, 10.0, 100.0, 1000.0],
    );
    let group_1 = observation(vec![Some([700.0, 800.0]); 4], 2, [2.0, 20.0, 200.0, 2000.0]);

    TimsDIAData {
        rt_index: RTIndex::from_rt(Array1::from_vec(vec![0.0, 1.0, 2.0]).view(), 1),
        quadrupole_observations: vec![group_0, group_1],
        ms1: observation(vec![None; 4], 1, [3.0, 30.0, 300.0, 3000.0]),
        scan_mobility: vec![1.5, 1.25, 1.0, 0.75],
        rt_values: Array1::zeros(0),
        cycle: Array4::zeros((0, 0, 0, 0)),
    }
}

/// One window group with one peak at `FRAGMENT_MZ` on each of its 4 scans, all in `cycle`.
fn observation(
    scan_windows: Vec<Option<[f32; 2]>>,
    cycle: u16,
    intensities: [f32; 4],
) -> TimsQuadrupoleObservation {
    let mz_index = MZIndex::global();
    let mut obs = TimsQuadrupoleObservation::new(scan_windows);
    let bin = mz_index.find_closest_index(FRAGMENT_MZ);
    obs.slice_starts = (0..=mz_index.len())
        .map(|i| if i <= bin { 0 } else { 4 })
        .collect();
    obs.cycle_indices = vec![cycle; 4];
    obs.scan_indices = vec![0, 1, 2, 3];
    obs.intensities = vec![0; 4];
    for (peak, intensity) in intensities.into_iter().enumerate() {
        obs.set_intensity(peak, intensity);
    }
    obs
}

/// The XIC of `FRAGMENT_MZ` over all 3 cycles.
fn xic(data: &TimsDIAData, precursor_mz: f32, mobility: MobilityFilter) -> Vec<f32> {
    xic_cycles(data, precursor_mz, mobility, 0, 3)
}

fn xic_cycles(
    data: &TimsDIAData,
    precursor_mz: f32,
    mobility: MobilityFilter,
    cycle_start: usize,
    cycle_stop: usize,
) -> Vec<f32> {
    DenseXICObservation::new(
        data,
        precursor_mz,
        mobility,
        cycle_start,
        cycle_stop,
        10.0,
        &[FRAGMENT_MZ],
    )
    .dense_xic
    .row(0)
    .to_vec()
}

#[test]
fn test_without_mobility_all_isolating_scans_count() {
    let data = tims_data();
    assert_eq!(
        xic(&data, 450.0, MobilityFilter::Any),
        vec![0.0, 111.0, 0.0]
    );
}

#[test]
fn test_mobility_filter_keeps_only_scans_in_range() {
    let data = tims_data();
    let mobility = MobilityFilter::Window {
        mobility: 1.25,
        tolerance: 0.05,
    };
    assert_eq!(xic(&data, 450.0, mobility), vec![0.0, 10.0, 0.0]);
}

#[test]
fn test_scans_not_isolating_the_precursor_are_ignored() {
    let data = tims_data();
    let mobility = MobilityFilter::Window {
        mobility: 0.75,
        tolerance: 0.05,
    };
    // scan 3 is in mobility range but isolates 900-1000, not 450
    assert_eq!(xic(&data, 450.0, mobility), vec![0.0, 0.0, 0.0]);
    assert_eq!(xic(&data, 950.0, mobility), vec![0.0, 1000.0, 0.0]);
}

#[test]
fn test_precursor_outside_all_windows_has_no_observation() {
    let data = tims_data();
    assert!(data
        .select_observations(600.0, MobilityFilter::Any)
        .is_empty());
    let selected = data.select_observations(450.0, MobilityFilter::Any);
    assert_eq!(selected.len(), 1);
    assert_eq!(selected[0].0, 0);
}

#[test]
fn test_no_library_mobility_or_an_infinite_tolerance_does_not_restrict_scans() {
    let data = tims_data();
    for (mobility, tolerance) in [(f32::NAN, 0.05), (1.25, f32::INFINITY)] {
        let filter = MobilityFilter::from_library(mobility, tolerance).unwrap();
        assert_eq!(xic(&data, 450.0, filter), vec![0.0, 111.0, 0.0]);
    }
}

#[test]
fn test_each_observation_reads_its_own_peaks() {
    let data = tims_data();
    let selected = data.select_observations(750.0, MobilityFilter::Any);
    assert_eq!(selected.len(), 1);
    assert_eq!(selected[0].0, 1);
    assert_eq!(
        xic(&data, 750.0, MobilityFilter::Any),
        vec![0.0, 0.0, 2222.0]
    );
}

#[test]
fn test_xic_cycles_are_relative_to_cycle_start() {
    let data = tims_data();
    assert_eq!(
        xic_cycles(&data, 450.0, MobilityFilter::Any, 1, 3),
        vec![111.0, 0.0]
    );
    assert_eq!(
        xic_cycles(&data, 750.0, MobilityFilter::Any, 1, 3),
        vec![0.0, 2222.0]
    );
    assert_eq!(
        xic_cycles(&data, 750.0, MobilityFilter::Any, 2, 3),
        vec![2222.0]
    );
}

#[test]
fn test_mobility_window_edges_are_inclusive() {
    let data = tims_data();
    // 1.25 ± 0.25 is exactly [1.0, 1.5]: scans 0 and 2 sit on its edges
    let upper = MobilityFilter::Window {
        mobility: 1.25,
        tolerance: 0.25,
    };
    assert_eq!(xic(&data, 750.0, upper), vec![0.0, 0.0, 222.0]);
    // 0.875 ± 0.125 is exactly [0.75, 1.0]: scans 2 and 3, the last scan
    let lower = MobilityFilter::Window {
        mobility: 0.875,
        tolerance: 0.125,
    };
    assert_eq!(xic(&data, 750.0, lower), vec![0.0, 0.0, 2200.0]);
}

#[test]
fn test_panic_message_keeps_the_panic_text() {
    let payload: Box<dyn std::any::Any + Send> = Box::new("bad metadata");
    assert_eq!(panic_message(payload.as_ref()), "bad metadata");
    let payload: Box<dyn std::any::Any + Send> = Box::new(String::from("bad frame"));
    assert_eq!(panic_message(payload.as_ref()), "bad frame");
    let payload: Box<dyn std::any::Any + Send> = Box::new(42);
    assert_eq!(panic_message(payload.as_ref()), "no panic message");
}

mod empty_frames {
    use super::super::builder::empty_frame_as_none;
    use timsrust::core::{FrameIons, FrameReaderError};

    #[test]
    fn test_an_empty_blob_is_an_empty_frame() {
        let result = empty_frame_as_none(Err(FrameReaderError::new("No binary data")));
        assert_eq!(result, Ok(None));
    }

    #[test]
    fn test_frames_read_without_error_are_kept() {
        let ions = FrameIons::new(vec![0, 0], vec![], vec![]);
        let result = empty_frame_as_none(Ok(ions.clone()));
        assert_eq!(result, Ok(Some(ions)));
    }

    #[test]
    fn test_other_read_errors_are_still_errors() {
        let result = empty_frame_as_none(Err(FrameReaderError::new("Corrupt Frame")));
        assert!(result.unwrap_err().contains("Corrupt Frame"));
    }
}

mod fill_observation {
    use super::super::builder::{fill_observation, sum_same_bin_and_scan, FramePeaks};
    use super::*;

    const NUM_BINS: usize = 3;

    /// Reads frame `i` as `frames[i]`.
    fn reader(frames: Vec<FramePeaks>) -> impl Fn(usize) -> Result<FramePeaks, String> + Sync {
        move |i| Ok(frames[i].clone())
    }

    fn intensities(obs: &TimsQuadrupoleObservation) -> Vec<f32> {
        (0..obs.num_peaks())
            .map(|peak| obs.intensity(peak))
            .collect()
    }

    #[test]
    fn test_peaks_are_sorted_by_bin_cycle_and_scan() {
        // Given: frame 0 (cycle 0) with peaks on bins 0 and 2, frame 1 (cycle 1) with two peaks on bin 0
        let frames = vec![
            vec![(0, 0, 4.0), (2, 3, 0.5)],
            vec![(0, 0, 4.0), (0, 1, 2.0)],
        ];
        let mut obs = TimsQuadrupoleObservation::new(vec![Some([400.0, 500.0]); 4]);

        // When
        fill_observation(&mut obs, &[(0, 0), (1, 1)], NUM_BINS, reader(frames)).unwrap();

        // Then
        assert_eq!(obs.slice_starts, vec![0, 3, 3, 4]);
        assert_eq!(obs.cycle_indices, vec![0, 1, 1, 0]);
        assert_eq!(obs.scan_indices, vec![0, 0, 1, 3]);
        assert_eq!(intensities(&obs), vec![4.0, 4.0, 2.0, 0.5]);
    }

    #[test]
    fn test_intensities_beyond_u16_and_fractions_are_kept_exactly() {
        // Given: one frame with an intensity above u16::MAX, one at u16::MAX and a fraction
        let frames = vec![vec![
            (0, 0, 70_000.0),
            (0, 1, 65_535.0),
            (1, 0, 2.5),
            (2, 0, 7.0),
        ]];
        let mut obs = TimsQuadrupoleObservation::new(vec![Some([400.0, 500.0]); 4]);

        // When
        fill_observation(&mut obs, &[(0, 0)], NUM_BINS, reader(frames)).unwrap();

        // Then
        assert_eq!(intensities(&obs), vec![70_000.0, 65_535.0, 2.5, 7.0]);
        assert_eq!(obs.overflow.len(), 3);
    }

    #[test]
    fn test_frames_out_of_cycle_order_are_an_error() {
        // Given: the frame of cycle 1 before the frame of cycle 0, on the same bin and scan
        let frames = vec![vec![(0, 0, 1.0)], vec![(0, 0, 1.0)]];
        let mut obs = TimsQuadrupoleObservation::new(vec![Some([400.0, 500.0]); 4]);

        // When
        let result = fill_observation(&mut obs, &[(0, 1), (1, 0)], NUM_BINS, reader(frames));

        // Then
        assert!(result.is_err());
    }

    #[test]
    fn test_many_frames_and_bins_give_the_peaks_sorted_by_bin_cycle_and_scan() {
        // Given: 300 frames, one per cycle, each with peaks spread over 1,000 bins
        let num_bins = 1000;
        let frames: Vec<FramePeaks> = (0..300u32)
            .map(|frame| {
                let mut peaks: FramePeaks = (0..50u32)
                    .map(|k| {
                        let bin = (frame * 37 + k * 101) % num_bins as u32;
                        (bin, (k % 4) as u16, (frame + k + 1) as f32)
                    })
                    .collect();
                sum_same_bin_and_scan(&mut peaks);
                peaks
            })
            .collect();
        let mut expected: Vec<(u32, u16, u16, f32)> = frames
            .iter()
            .enumerate()
            .flat_map(|(cycle, peaks)| {
                peaks
                    .iter()
                    .map(move |&(bin, scan, intensity)| (bin, cycle as u16, scan, intensity))
            })
            .collect();
        expected.sort_by_key(|&(bin, cycle, scan, _)| (bin, cycle, scan));
        let order: Vec<(usize, u16)> = (0..300).map(|i| (i, i as u16)).collect();
        let mut obs = TimsQuadrupoleObservation::new(vec![Some([400.0, 500.0]); 4]);

        // When
        fill_observation(&mut obs, &order, num_bins, reader(frames)).unwrap();

        // Then: every peak is in its place
        assert_eq!(obs.slice_starts[num_bins] as usize, expected.len());
        let actual: Vec<(u32, u16, u16, f32)> = (0..num_bins)
            .flat_map(|bin| {
                (obs.slice_starts[bin] as usize..obs.slice_starts[bin + 1] as usize)
                    .map(move |peak| (bin as u32, peak))
            })
            .map(|(bin, peak)| {
                (
                    bin,
                    obs.cycle_indices[peak],
                    obs.scan_indices[peak],
                    obs.intensity(peak),
                )
            })
            .collect();
        assert_eq!(actual, expected);
    }

    #[test]
    fn test_a_frame_with_more_peaks_when_read_again_is_an_error() {
        // Given: a frame that has one peak when read first and two peaks after that
        let reads = std::sync::atomic::AtomicUsize::new(0);
        let read = |_| {
            let first = reads.fetch_add(1, std::sync::atomic::Ordering::SeqCst) == 0;
            Ok(if first {
                vec![(0, 0, 1.0)]
            } else {
                vec![(0, 0, 1.0), (0, 1, 1.0)]
            })
        };
        let mut obs = TimsQuadrupoleObservation::new(vec![Some([400.0, 500.0]); 4]);

        // When
        let result = fill_observation(&mut obs, &[(0, 0)], NUM_BINS, read);

        // Then
        assert!(result.is_err());
    }

    #[test]
    fn test_peaks_of_a_frame_on_the_same_bin_and_scan_are_summed() {
        // Given: two raw events on (bin 0, scan 0) and one on (bin 0, scan 1)
        let mut peaks = vec![(0, 1, 2.0), (0, 0, 1.0), (0, 0, 3.0)];

        // When
        sum_same_bin_and_scan(&mut peaks);

        // Then
        assert_eq!(peaks, vec![(0, 0, 4.0), (0, 1, 2.0)]);
    }
}

#[test]
fn test_zero_mobility_tolerance_keeps_the_matching_scan() {
    let data = tims_data();
    let mobility = MobilityFilter::Window {
        mobility: 1.25,
        tolerance: 0.0,
    };
    assert_eq!(xic(&data, 450.0, mobility), vec![0.0, 10.0, 0.0]);
}

#[test]
fn test_mobility_outside_the_scan_range_has_no_observation() {
    let data = tims_data();
    let mobility = MobilityFilter::Window {
        mobility: 2.0,
        tolerance: 0.05,
    };
    assert!(data.select_observations(450.0, mobility).is_empty());
}

mod layout {
    use super::super::layout::{assign_cycles, frame_rt_seconds, window_per_scan, FrameMeta};
    use timsrust::core::{IsolationWindow, Mz, QuadrupoleSettings};

    fn ms1(frame_index: usize, rt_seconds: f32) -> FrameMeta {
        FrameMeta {
            frame_index,
            is_ms1: true,
            settings_id: 0,
            rt_seconds,
        }
    }

    fn ms2(frame_index: usize, settings_id: usize, rt_seconds: f32) -> FrameMeta {
        FrameMeta {
            frame_index,
            is_ms1: false,
            settings_id,
            rt_seconds,
        }
    }

    #[test]
    fn test_frames_are_assigned_to_cycles_and_groups() {
        // an MS2 frame before the first MS1 frame, then two cycles; group ids 7 and 3
        // become groups 0 and 1 in order of first appearance, and cycle 1 lacks group 3
        let frames = vec![
            ms2(1, 3, 0.5),
            ms1(2, 1.0),
            ms2(3, 7, 1.1),
            ms2(4, 3, 1.2),
            ms1(5, 2.0),
            ms2(6, 7, 2.1),
        ];
        let cycles = assign_cycles(frames).unwrap();
        assert_eq!(cycles.cycle_rt_seconds, vec![1.0, 2.0]);
        assert_eq!(cycles.ms1_frames, vec![2, 5]);
        assert_eq!(cycles.settings_ids, vec![7, 3]);
        let placed: Vec<_> = cycles
            .ms2_frames
            .iter()
            .map(|f| (f.frame_index, f.cycle, f.group))
            .collect();
        assert_eq!(placed, vec![(3, 0, 0), (4, 0, 1), (6, 1, 0)]);
        // the missing frame slot keeps its cycle's MS1 RT
        assert_eq!(
            frame_rt_seconds(&cycles),
            vec![1.0, 1.1, 1.2, 2.0, 2.1, 2.0]
        );
    }

    #[test]
    fn test_two_ms1_frames_per_cycle_are_rejected() {
        let frames = vec![
            ms1(1, 1.0),
            ms2(2, 1, 1.1),
            ms2(3, 2, 1.2),
            ms1(4, 1.3),
            ms2(5, 3, 1.4),
            ms2(6, 4, 1.5),
            ms1(7, 2.0),
            ms2(8, 1, 2.1),
            ms2(9, 2, 2.2),
            ms1(10, 2.3),
            ms2(11, 3, 2.4),
            ms2(12, 4, 2.5),
        ];
        let error = assign_cycles(frames).err().unwrap();
        assert!(
            error.contains("cycle 0 is missing a window group"),
            "{error}"
        );
    }

    #[test]
    fn test_a_group_twice_in_one_cycle_is_rejected() {
        let frames = vec![
            ms1(1, 1.0),
            ms2(2, 7, 1.1),
            ms2(3, 3, 1.2),
            ms1(4, 2.0),
            ms2(5, 7, 2.1),
            ms2(6, 3, 2.2),
            ms2(7, 7, 2.3),
            ms1(8, 3.0),
            ms2(9, 7, 3.1),
            ms2(10, 3, 3.2),
        ];
        let error = assign_cycles(frames).err().unwrap();
        assert!(
            error.contains("window group 7 appears more than once in cycle 1"),
            "{error}"
        );
    }

    #[test]
    fn test_only_the_last_cycle_may_be_incomplete() {
        let last_cut_off = vec![
            ms1(1, 1.0),
            ms2(2, 7, 1.1),
            ms2(3, 3, 1.2),
            ms1(4, 2.0),
            ms2(5, 7, 2.1),
        ];
        assert!(assign_cycles(last_cut_off).is_ok());

        let middle_cut_off = vec![
            ms1(1, 1.0),
            ms2(2, 7, 1.1),
            ms2(3, 3, 1.2),
            ms1(4, 2.0),
            ms2(5, 7, 2.1),
            ms1(6, 3.0),
            ms2(7, 7, 3.1),
            ms2(8, 3, 3.2),
        ];
        let error = assign_cycles(middle_cut_off).err().unwrap();
        assert!(
            error.contains("cycle 1 is missing a window group"),
            "{error}"
        );
    }

    #[test]
    fn test_runs_without_cycles_or_windows_are_rejected() {
        assert!(assign_cycles(vec![ms1(1, 1.0), ms1(2, 2.0)]).is_err());
        assert!(assign_cycles(vec![ms2(1, 1, 1.0)]).is_err());
    }

    #[test]
    fn test_more_cycles_than_u16_is_an_error() {
        let mut frames: Vec<_> = (0..=u16::MAX as usize + 1)
            .map(|i| ms1(i, i as f32))
            .collect();
        frames.push(ms2(frames.len(), 1, 0.0));
        assert!(assign_cycles(frames).is_err());
    }

    #[test]
    fn test_scan_ends_are_exclusive_and_clamped() {
        let window =
            |lo: f64, hi: f64| IsolationWindow::new_from_bounds(Mz::from(lo), Mz::from(hi), 0.0);
        let settings = QuadrupoleSettings {
            index: 1,
            scan_starts: vec![1, 3],
            scan_ends: vec![3, 9],
            isolation_windows: vec![window(800.0, 825.0), window(600.0, 625.0)],
        };
        let windows = window_per_scan(&settings, 5);
        assert_eq!(
            windows,
            vec![
                None,
                Some([800.0, 825.0]),
                Some([800.0, 825.0]),
                Some([600.0, 625.0]),
                Some([600.0, 625.0]),
            ]
        );
    }

    #[test]
    fn test_settings_without_windows_isolate_nothing() {
        let windows = window_per_scan(&QuadrupoleSettings::default(), 3);
        assert_eq!(windows, vec![None; 3]);
    }
}

#[test]
fn test_closest_peak_in_cycle_counts_only_scans_in_the_scan_filter() {
    use crate::traits::QuadrupoleObservationTrait;

    // Given: window group 0, with a peak at FRAGMENT_MZ on each scan in cycle 1
    let data = tims_data();
    let group_0 = &data.quadrupole_observations[0];
    let mz_index = MZIndex::global();
    let bin = mz_index.find_closest_index(FRAGMENT_MZ);
    let closest = |scan_filter: Vec<bool>, cycle: usize| {
        group_0.closest_peak_in_cycle(mz_index, &scan_filter, cycle, 10.0, FRAGMENT_MZ)
    };

    // When / Then: the peak is found on an allowed scan in its cycle only
    assert_eq!(closest(vec![false, true, false, false], 1), Some(bin));
    assert_eq!(closest(vec![false; 4], 1), None);
    assert_eq!(closest(vec![true; 4], 2), None);
}

#[test]
fn test_mz_range_spans_the_isolation_windows_of_all_scans() {
    // Given: window groups that isolate 400-500, 700-800 and 900-1000
    let data = tims_data();

    // When: the m/z range is read
    let mz_range = data.mz_range();

    // Then: it spans from the lowest to the highest isolated m/z
    assert_eq!(mz_range, (400.0, 1000.0));
}

#[test]
fn test_rt_range_without_frames_is_zero() {
    // Given: data without frames
    let data = tims_data();

    // When: the RT range is read
    let rt_range = data.rt_range();

    // Then: the range is (0, 0)
    assert_eq!(rt_range, (0.0, 0.0));
}

mod ms1 {
    use super::*;
    use crate::candidate::Candidate;
    use crate::peak_group_scoring::ms1::ISOTOPES_BELOW;
    use crate::peak_group_scoring::observation::{Ms1Observation, Ms1Source};
    use crate::precursor::PrecursorIsotopes;

    /// The MS1 slice of a precursor whose monoisotopic m/z is the m/z of the MS1 peaks, over cycles 0-2.
    fn ms1_slice(data: &TimsDIAData, mobility: MobilityFilter) -> Ms1Observation {
        let isotopes = PrecursorIsotopes {
            charge: 2,
            abundance: vec![1.0, 0.5],
        };
        let candidate = Candidate::new(0, 0, 1.0, 0, 1, 3);
        Ms1Observation::new(
            Ms1Source::Tims(data),
            FRAGMENT_MZ,
            &isotopes,
            &candidate,
            &data.rt_index.rt,
            10.0,
            mobility,
            true,
            true,
        )
    }

    #[test]
    fn test_ms1_xic_of_timstof_data_reads_only_the_scans_in_the_mobility_window() {
        // Given: MS1 peaks at the monoisotopic m/z in cycle 1 on all 4 scans, and a window over scans 1 and 2
        let data = tims_data();
        let window = MobilityFilter::Window {
            mobility: 1.125,
            tolerance: 0.125,
        };

        // When: the MS1 slice is extracted in the window and without a window
        let in_window = ms1_slice(&data, window);
        let all_scans = ms1_slice(&data, MobilityFilter::Any);

        // Then: the M0 trace has the sum of the scans in the window in cycle 1, on the cycle RT axis
        assert_eq!(in_window.scan_rt, vec![0.0, 1.0, 2.0]);
        assert_eq!(
            in_window.dense_xic.row(ISOTOPES_BELOW).to_vec(),
            vec![0.0, 330.0, 0.0]
        );
        assert_eq!(
            in_window.dense_xic_accurate.row(0).to_vec(),
            vec![0.0, 330.0, 0.0]
        );
        assert_eq!(
            all_scans.dense_xic.row(ISOTOPES_BELOW).to_vec(),
            vec![0.0, 3333.0, 0.0]
        );
        assert_eq!(
            in_window.dense_xic.row(ISOTOPES_BELOW + 1).to_vec(),
            vec![0.0; 3]
        );
        let bin_mz = MZIndex::global().mz[MZIndex::global().find_closest_index(FRAGMENT_MZ)];
        assert_eq!(in_window.m0_closest_mz, vec![0.0, bin_mz, 0.0]);
    }

    #[test]
    fn test_ms1_closest_mz_of_timstof_data_is_zero_without_peaks_in_the_window() {
        // Given: a mobility window without scans that have MS1 peaks
        let data = tims_data();
        let empty_window = MobilityFilter::Window {
            mobility: 0.1,
            tolerance: 0.01,
        };

        // When: the MS1 slice is extracted in that window
        let slice = ms1_slice(&data, empty_window);

        // Then: the traces are empty and no peak is closest
        assert_eq!(slice.dense_xic.row(ISOTOPES_BELOW).to_vec(), vec![0.0; 3]);
        assert_eq!(slice.m0_closest_mz, vec![0.0; 3]);
    }

    #[test]
    fn test_timstof_data_has_ms1_only_with_ms1_peaks() {
        // Given: data with MS1 peaks, and the same data without
        let with_ms1 = tims_data();
        let mut without_ms1 = tims_data();
        without_ms1.ms1 = TimsQuadrupoleObservation::new(vec![None; 4]);

        // When
        let has_ms1 = (with_ms1.has_ms1(), without_ms1.has_ms1());

        // Then
        assert_eq!(has_ms1, (true, false));
    }
}
