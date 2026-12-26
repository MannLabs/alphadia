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
        ms1: Some(Ms1Data {
            quadrupole_observation: observation(vec![None; 4], 1, [3.0, 30.0, 300.0, 3000.0]),
            rt_values: Array1::from_vec(vec![0.0, 1.0, 2.0]),
        }),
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
    obs.intensities = intensities.to_vec();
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
fn test_no_library_mobility_does_not_restrict_scans() {
    let data = tims_data();
    let filter = MobilityFilter::from_library(f32::NAN, 0.05).unwrap();
    assert_eq!(xic(&data, 450.0, filter), vec![0.0, 111.0, 0.0]);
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

    /// Reads every frame as `first` on its first read and as `again` after that.
    fn changing_reader(
        first: FramePeaks,
        again: FramePeaks,
    ) -> impl Fn(usize) -> Result<FramePeaks, String> + Sync {
        let reads = std::sync::atomic::AtomicUsize::new(0);
        move |_| {
            let is_first = reads.fetch_add(1, std::sync::atomic::Ordering::SeqCst) == 0;
            Ok(if is_first {
                first.clone()
            } else {
                again.clone()
            })
        }
    }

    #[test]
    fn test_peaks_are_sorted_by_bin_cycle_and_scan() {
        // Given: frame 0 (cycle 0) with peaks on bins 0 and 2, frame 1 (cycle 1) with two peaks on bin 0
        let frames = vec![
            vec![(0, 0, 4.0), (2, 3, 0.5)],
            vec![(0, 0, 4.0), (0, 1, 2.0)],
        ];
        let mut obs = TimsQuadrupoleObservation::new(vec![Some([400.0, 500.0]); 4]);

        // When: the frames fill one observation
        fill_observation(&mut obs, &[0, 1], NUM_BINS, reader(frames)).unwrap();

        // Then: the peaks of each bin are in order of cycle and scan
        assert_eq!(obs.slice_starts, vec![0, 3, 3, 4]);
        assert_eq!(obs.cycle_indices, vec![0, 1, 1, 0]);
        assert_eq!(obs.scan_indices, vec![0, 0, 1, 3]);
        assert_eq!(obs.intensities, vec![4.0, 4.0, 2.0, 0.5]);
    }

    #[test]
    fn test_the_cycle_of_a_frame_is_its_position() {
        // Given: frames 5 and 2 of the run, in this order
        let mut frames = vec![Vec::new(); 6];
        frames[5] = vec![(1, 0, 1.0)];
        frames[2] = vec![(1, 0, 2.0)];
        let mut obs = TimsQuadrupoleObservation::new(vec![Some([400.0, 500.0]); 4]);

        // When: the frames fill one observation
        fill_observation(&mut obs, &[5, 2], NUM_BINS, reader(frames)).unwrap();

        // Then: frame 5 is cycle 0 and frame 2 cycle 1
        assert_eq!(obs.cycle_indices, vec![0, 1]);
        assert_eq!(obs.intensities, vec![1.0, 2.0]);
    }

    #[test]
    fn test_many_frames_and_bins_give_the_peaks_sorted_by_bin_cycle_and_scan() {
        // Given: 300 frames, more than one chunk, each with peaks spread over 1,000 bins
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
        let order: Vec<usize> = (0..300).collect();
        let mut obs = TimsQuadrupoleObservation::new(vec![Some([400.0, 500.0]); 4]);

        // When: the frames fill one observation
        fill_observation(&mut obs, &order, num_bins, reader(frames)).unwrap();

        // Then: every peak is in its place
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
                    obs.intensities[peak],
                )
            })
            .collect();
        assert_eq!(actual, expected);
    }

    #[test]
    fn test_a_frame_with_more_peaks_when_read_again_is_an_error() {
        // Given: a frame with one peak on its first read and two after that
        let read = changing_reader(vec![(0, 0, 1.0)], vec![(0, 0, 1.0), (0, 1, 1.0)]);
        let mut obs = TimsQuadrupoleObservation::new(vec![Some([400.0, 500.0]); 4]);

        // When: the frame fills an observation
        let result = fill_observation(&mut obs, &[0], NUM_BINS, read);

        // Then: the build fails
        assert!(result.is_err());
    }

    #[test]
    fn test_a_frame_with_fewer_peaks_when_read_again_is_an_error() {
        // Given: a frame with two peaks on its first read and one after that
        let read = changing_reader(vec![(0, 0, 1.0), (0, 1, 1.0)], vec![(0, 0, 1.0)]);
        let mut obs = TimsQuadrupoleObservation::new(vec![Some([400.0, 500.0]); 4]);

        // When: the frame fills an observation
        let result = fill_observation(&mut obs, &[0], NUM_BINS, read);

        // Then: the build fails
        assert!(result.is_err());
    }

    #[test]
    fn test_peaks_of_a_frame_on_the_same_bin_and_scan_are_summed() {
        // Given: two raw events on (bin 0, scan 0) and one on (bin 0, scan 1)
        let mut peaks = vec![(0, 1, 2.0), (0, 0, 1.0), (0, 0, 3.0)];

        // When: the peaks of the frame are summed
        sum_same_bin_and_scan(&mut peaks);

        // Then: each bin and scan has one peak with the sum of its events
        assert_eq!(peaks, vec![(0, 0, 4.0), (0, 1, 2.0)]);
    }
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
    fn test_more_cycles_than_u16_indexes_are_rejected() {
        // Given: 65,537 MS1 frames, the first with one MS2 frame
        let frames = std::iter::once(ms1(0, 0.0))
            .chain(std::iter::once(ms2(1, 7, 0.1)))
            .chain((2..65_538).map(|i| ms1(i, i as f32)));

        // When: the frames are put in cycles
        let result = assign_cycles(frames);

        // Then: the run is rejected
        assert!(result.is_err());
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

mod ms1 {
    use super::*;
    use crate::candidate::Candidate;
    use crate::peak_group_scoring::ms1::ISOTOPES_BELOW;
    use crate::peak_group_scoring::observation::Ms1Observation;

    /// The MS1 slice of a precursor whose monoisotopic m/z is the m/z of the MS1 peaks, over cycles 0-2.
    fn ms1_slice(data: &TimsDIAData, mobility: MobilityFilter) -> Ms1Observation {
        let candidate = Candidate::new(0, 0, 1.0, 0, 1, 3);
        let (ms1, scan_filter) = data.ms1(mobility).unwrap();
        Ms1Observation::new(
            ms1,
            &scan_filter,
            FRAGMENT_MZ,
            2,
            2,
            &candidate,
            &data.rt_index.rt,
            10.0,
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
}

/// The precursor m/z that scans 0-2 of window group 0 isolate.
const PRECURSOR_MZ: f32 = 450.0;

#[test]
fn test_observed_mobility_is_the_intensity_weighted_mean_of_the_scans() {
    // Given peaks of intensity 1, 10 and 100 on scans of 1/K0 1.5, 1.25 and 1.0
    let data = tims_data();

    // When the observed mobility is taken over all scans
    let observed = data
        .observed_mobility(
            PRECURSOR_MZ,
            MobilityFilter::Any,
            &[FRAGMENT_MZ],
            0,
            3,
            10.0,
        )
        .unwrap();

    // Then it is their intensity-weighted mean
    let expected = (1.0 * 1.5 + 10.0 * 1.25 + 100.0 * 1.0) / 111.0;
    assert!((observed - expected).abs() < 1e-6, "{observed}");
}

#[test]
fn test_mobilograms_hold_the_intensity_of_every_scan() {
    // Given peaks on the three scans that isolate the precursor
    let data = tims_data();

    // When the mobilograms are taken over all scans
    let mobilograms = data
        .mobilograms(
            PRECURSOR_MZ,
            MobilityFilter::Any,
            &[FRAGMENT_MZ],
            0,
            3,
            10.0,
            10.0,
        )
        .unwrap();

    // Then each scan holds its peak, and the scan that does not isolate the precursor holds none
    assert_eq!(mobilograms.mobility, vec![1.5, 1.25, 1.0, 0.75]);
    assert_eq!(
        mobilograms.fragments.row(0).to_vec(),
        vec![1.0, 10.0, 100.0, 0.0]
    );
}

#[test]
fn test_mobility_binned_xics_put_each_scan_in_its_bin() {
    // Given a mobility window over the scans of 1/K0 1.5, 1.25 and 1.0
    let data = tims_data();
    let window = MobilityFilter::Window {
        mobility: 1.25,
        tolerance: 0.25,
    };

    // When the XICs are binned with one scan per bin
    let binned = data
        .mobility_binned_xics(PRECURSOR_MZ, window, 0.25, &[FRAGMENT_MZ], 0, 3, 10.0)
        .unwrap();

    // Then every bin holds the peak of its scan in cycle 1
    assert_eq!(binned.scans, vec![0..1, 1..2, 2..3]);
    let in_cycle_1: Vec<f32> = (0..3).map(|bin| binned.xics[[bin, 0, 1]]).collect();
    assert_eq!(in_cycle_1, vec![1.0, 10.0, 100.0]);
}

#[test]
fn test_scans_mobility_filter_holds_exactly_the_scans() {
    // Given scans 1 and 2, of 1/K0 1.25 and 1.0
    let data = tims_data();

    // When their mobility filter is taken
    let filter = data.scans_mobility_filter(1..3).unwrap();

    // Then it is centred between them, and keeps them but not their neighbours
    assert_eq!(
        filter,
        MobilityFilter::Window {
            mobility: 1.125,
            tolerance: 0.25,
        }
    );
    assert_eq!(xic(&data, PRECURSOR_MZ, filter), vec![0.0, 110.0, 0.0]);
    assert_eq!(data.scans_mobility_filter(2..2), None);
}

#[test]
fn test_candidate_mobility_filter_is_the_window_of_its_scans() {
    // Given a candidate that selection gave scans 1 and 2, and one without scans
    let data = tims_data();
    let search = MobilityFilter::Window {
        mobility: 1.25,
        tolerance: 0.5,
    };
    let candidate = || crate::candidate::Candidate::new(0, 0, 1.0, 0, 1, 3);

    // When their mobility filters are taken
    let with_scans = candidate().with_scans(1..3).mobility_filter(&data, search);
    let without_scans = candidate().mobility_filter(&data, search);

    // Then the first is the window of its scans and the second the search window
    assert_eq!(with_scans, data.scans_mobility_filter(1..3).unwrap());
    assert_eq!(without_scans, search);
}

#[test]
fn test_mobilograms_hold_the_ms1_peak_of_every_scan() {
    // Given: MS1 peaks of intensity 3, 30, 300 and 3000 at the m/z of a precursor
    let data = tims_data();
    let precursor_mz = FRAGMENT_MZ;

    // When: the mobilograms of the precursor are taken over all scans
    let mobilograms = data
        .mobilograms(precursor_mz, MobilityFilter::Any, &[], 0, 3, 10.0, 10.0)
        .unwrap();

    // Then: the MS1 mobilogram holds the MS1 peak of each scan
    assert_eq!(mobilograms.ms1, vec![3.0, 30.0, 300.0, 3000.0]);
}

/// A precursor at `PRECURSOR_MZ` with one fragment at `FRAGMENT_MZ`.
fn precursor_with_one_fragment() -> crate::precursor::Precursor {
    crate::precursor::Precursor {
        mz: PRECURSOR_MZ,
        fragment_mz: vec![FRAGMENT_MZ],
        ..Default::default()
    }
}

#[test]
fn test_centred_mobility_filter_moves_the_window_to_the_observed_mobility() {
    // Given: a candidate with the window of scans 1 and 2 (1/K0 1.25 and 1.0), whose peaks have intensity 10 and 100
    let data = tims_data();
    let candidate = crate::candidate::Candidate::new(0, 0, 1.0, 0, 1, 3).with_scans(1..3);
    let window = candidate.mobility_filter(&data, MobilityFilter::Any);

    // When: the window is centred on the observed mobility
    let centred = candidate.centred_mobility_filter(
        &data,
        &precursor_with_one_fragment(),
        MobilityFilter::Any,
        10.0,
    );

    // Then: the window keeps its width, and its centre moves to the intensity-weighted mean mobility of the peaks
    let MobilityFilter::Window { tolerance, .. } = window else {
        panic!("a candidate with scans has a mobility window");
    };
    let expected_mobility = (10.0 * 1.25 + 100.0 * 1.0) / 110.0;
    match centred {
        MobilityFilter::Window {
            mobility,
            tolerance: centred_tolerance,
        } => {
            assert!((mobility - expected_mobility).abs() < 1e-6, "{mobility}");
            assert_eq!(centred_tolerance, tolerance);
        }
        MobilityFilter::Any => panic!("the centred window is a window"),
    }
}

#[test]
fn test_centred_mobility_filter_without_a_window_is_the_search_filter() {
    // Given: a candidate without scans and a search without a mobility restriction
    let data = tims_data();
    let candidate = crate::candidate::Candidate::new(0, 0, 1.0, 0, 1, 3);

    // When: the window is centred on the observed mobility
    let centred = candidate.centred_mobility_filter(
        &data,
        &precursor_with_one_fragment(),
        MobilityFilter::Any,
        10.0,
    );

    // Then: there is no window to move
    assert_eq!(centred, MobilityFilter::Any);
}
