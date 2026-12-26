use super::*;
use crate::dia_data::DIAData;
use crate::packed_observation::stored_intensity;

/// One isolation window, 199-201, and 11 cycles. Only cycle 10 has peaks: 200.0 and 200.1.
fn simple_dia_data() -> DIAData {
    single_peak_cycle_dia_data([199.0, 201.0], 10, vec![(200.0, 1000.0), (200.1, 2000.0)])
}

/// One isolation window and cycles 0 to `cycle`, of which only `cycle` has peaks.
fn single_peak_cycle_dia_data(window: [f32; 2], cycle: usize, peaks: Vec<(f32, f32)>) -> DIAData {
    let spectra: Vec<(f32, Vec<(f32, f32)>)> = (0..=cycle)
        .map(|c| {
            (
                c as f32 * 10.0,
                if c == cycle { peaks.clone() } else { vec![] },
            )
        })
        .collect();
    DIAData::from_spectra(&[window], &spectra)
}

#[test]
fn test_basic_creation() {
    // Given: DIA data with a single spectrum and one fragment m/z
    let dia_data = simple_dia_data();
    let fragment_mz = vec![200.0];

    // When: Creating a DenseXICObservation for cycles 10-12
    let obs = DenseXICObservation::new(
        &dia_data,
        200.0,
        MobilityFilter::Any,
        10,
        12,
        20.0,
        &fragment_mz,
    );

    // Then: The matrix should have 1 fragment row and 2 cycle columns
    assert_eq!(obs.dense_xic.nrows(), 1);
    assert_eq!(obs.dense_xic.ncols(), 2);
}

#[test]
fn test_optimized_data_creation() {
    // Given: DIA data with a single spectrum and one fragment m/z
    let dia_data = simple_dia_data();
    let fragment_mz = vec![200.0];

    // When: Creating a DenseXICObservation for a single cycle (10-11)
    let obs = DenseXICObservation::new(
        &dia_data,
        200.0,
        MobilityFilter::Any,
        10,
        11,
        20.0,
        &fragment_mz,
    );

    // Then: The matrix should have 1 fragment row and 1 cycle column
    assert_eq!(obs.dense_xic.nrows(), 1);
    assert_eq!(obs.dense_xic.ncols(), 1);
}

#[test]
fn test_empty_fragments() {
    // Given: DIA data with a single spectrum and an empty fragment list
    let dia_data = simple_dia_data();
    let fragment_mz: Vec<f32> = vec![];

    // When: Creating a DenseXICObservation with no fragments
    let obs = DenseXICObservation::new(
        &dia_data,
        200.0,
        MobilityFilter::Any,
        10,
        12,
        20.0,
        &fragment_mz,
    );

    // Then: The matrix should have 0 fragment rows but still 2 cycle columns
    assert_eq!(obs.dense_xic.nrows(), 0);
    assert_eq!(obs.dense_xic.ncols(), 2);
}

#[test]
fn test_metadata_storage() {
    // Given: DIA data and specific extraction parameters
    let dia_data = simple_dia_data();
    let fragment_mz = vec![200.0];

    // When: Creating a DenseXICObservation with specific parameters
    let obs = DenseXICObservation::new(
        &dia_data,
        200.0,
        MobilityFilter::Any,
        10,
        15,
        50.0,
        &fragment_mz,
    );

    // Then: The metadata should be correctly stored
    assert_eq!(obs.cycle_start_idx, 10);
    assert_eq!(obs.cycle_stop_idx, 15);
    assert_eq!(obs.mass_tolerance, 50.0);
    assert!(!obs.contributing_obs_indices.is_empty());
}

#[test]
fn test_multiple_fragments() {
    // Given: DIA data and multiple fragment m/z values
    let dia_data = simple_dia_data();
    let fragment_mz = vec![200.0, 200.1, 205.0];

    // When: Creating a DenseXICObservation with 3 fragments
    let obs = DenseXICObservation::new(
        &dia_data,
        200.0,
        MobilityFilter::Any,
        10,
        12,
        20.0,
        &fragment_mz,
    );

    // Then: The matrix should have 3 fragment rows and 2 cycle columns
    assert_eq!(obs.dense_xic.nrows(), 3);
    assert_eq!(obs.dense_xic.ncols(), 2);
}

#[test]
fn test_dense_xic_mz_basic_creation() {
    // Given: DIA data with a single spectrum and one fragment m/z
    let dia_data = simple_dia_data();
    let fragment_mz = vec![200.0];

    // When: Creating a DenseXICMZObservation for cycles 10-12
    let obs = DenseXICMZObservation::new(
        &dia_data,
        200.0,
        MobilityFilter::Any,
        10,
        12,
        20.0,
        &fragment_mz,
    );

    // Then: Both XIC and m/z matrices should have 1 fragment row and 2 cycle columns
    assert_eq!(obs.dense_xic.nrows(), 1);
    assert_eq!(obs.dense_xic.ncols(), 2);
    assert_eq!(obs.dense_mz.nrows(), 1);
    assert_eq!(obs.dense_mz.ncols(), 2);
}

#[test]
fn test_dense_xic_mz_intensity_values() {
    // Given: DIA data with two peaks at 200.0 and 200.1 m/z
    // and a fragment m/z of 200.05 that should match both peaks
    let dia_data = simple_dia_data();
    let fragment_mz = vec![200.05]; // Target m/z between the two peaks

    // When: Creating a DenseXICMZObservation with high tolerance (1000 ppm)
    let obs = DenseXICMZObservation::new(
        &dia_data,
        200.0,
        MobilityFilter::Any,
        10,
        11,
        1000.0,
        &fragment_mz,
    );

    // Then: Intensities should be summed and m/z should be the weighted average
    assert_eq!(
        obs.dense_xic[[0, 0]],
        stored_intensity(1000.0) + stored_intensity(2000.0)
    );

    let expected_mz = (200.0 * 1000.0 + 200.1 * 2000.0) / 3000.0;
    // The weighted average will be close but affected by grid discretization
    assert!((obs.dense_mz[[0, 0]] - expected_mz).abs() < 1e-4);
}

#[test]
fn test_dense_xic_mz_weighted_average() {
    // Given: DIA data with three peaks of different intensities
    let dia_data = single_peak_cycle_dia_data(
        [249.0, 251.0],
        5,
        vec![(249.9, 500.0), (250.0, 1000.0), (250.1, 1500.0)],
    );
    let fragment_mz = vec![250.0];

    // When: Creating a DenseXICMZObservation that matches all three peaks
    let obs = DenseXICMZObservation::new(
        &dia_data,
        250.0,
        MobilityFilter::Any,
        5,
        6,
        2000.0,
        &fragment_mz,
    );

    // Then: Total intensity should be the sum and m/z should be weighted average
    assert_eq!(
        obs.dense_xic[[0, 0]],
        stored_intensity(500.0) + stored_intensity(1000.0) + stored_intensity(1500.0)
    );

    let expected_mz = (249.9 * 500.0 + 250.0 * 1000.0 + 250.1 * 1500.0) / 3000.0;
    // The weighted average will be close but affected by grid discretization
    assert!((obs.dense_mz[[0, 0]] - expected_mz).abs() < 1e-4);
}

#[test]
fn test_dense_xic_mz_zero_intensity_handling() {
    // Given: DIA data with peaks that have zero intensities mixed with non-zero
    let dia_data = DIAData::from_spectra(
        &[[299.0, 301.0]],
        &[
            (10.0, vec![(300.0, 1000.0), (300.1, 0.0)]),
            (20.0, vec![(300.0, 0.0), (300.1, 2000.0)]),
        ],
    );
    let fragment_mz = vec![300.05];

    // When: Creating a DenseXICMZObservation for both cycles
    let obs = DenseXICMZObservation::new(
        &dia_data,
        300.0,
        MobilityFilter::Any,
        0,
        2,
        2000.0,
        &fragment_mz,
    );

    // Then: Zero-intensity peaks should not contribute to weighted m/z average
    // First cycle: only 300.0 with intensity 1000 (300.1 has 0 intensity)
    assert_eq!(obs.dense_xic[[0, 0]], stored_intensity(1000.0));
    assert!((obs.dense_mz[[0, 0]] - 300.0).abs() < 2e-4);

    // Second cycle: only 300.1 with intensity 2000 (300.0 has 0 intensity)
    assert_eq!(obs.dense_xic[[0, 1]], stored_intensity(2000.0));
    assert!((obs.dense_mz[[0, 1]] - 300.1).abs() < 2e-4);
}

#[test]
fn test_dense_xic_mz_no_matching_fragments() {
    // Given: DIA data with peaks around 200 m/z and a fragment far away
    let dia_data = simple_dia_data();
    let fragment_mz = vec![300.0]; // Fragment m/z far from any peaks

    // When: Creating a DenseXICMZObservation with non-matching fragment
    let obs = DenseXICMZObservation::new(
        &dia_data,
        200.0,
        MobilityFilter::Any,
        10,
        12,
        20.0,
        &fragment_mz,
    );

    // Then: Both intensity and m/z matrices should contain zeros
    assert_eq!(obs.dense_xic[[0, 0]], 0.0);
    assert_eq!(obs.dense_xic[[0, 1]], 0.0);
    assert_eq!(obs.dense_mz[[0, 0]], 0.0);
    assert_eq!(obs.dense_mz[[0, 1]], 0.0);
}

#[test]
fn test_dense_xic_mz_multiple_fragments() {
    // Given: DIA data with peaks at 200.0 and 200.1 m/z
    // and three fragments: two matching and one non-matching
    let dia_data = simple_dia_data();
    let fragment_mz = vec![200.0, 200.1, 300.0]; // Two matching, one not

    // When: Creating a DenseXICMZObservation with low tolerance (20 ppm)
    let obs = DenseXICMZObservation::new(
        &dia_data,
        200.0,
        MobilityFilter::Any,
        10,
        11,
        20.0,
        &fragment_mz,
    );

    // Then: Each fragment should match its corresponding peak or remain zero
    // Fragment 0: should match only the 200.0 peak
    assert_eq!(obs.dense_xic[[0, 0]], stored_intensity(1000.0));
    assert!((obs.dense_mz[[0, 0]] - 200.0).abs() < 1e-4);

    // Fragment 1: should match only the 200.1 peak
    assert_eq!(obs.dense_xic[[1, 0]], stored_intensity(2000.0));
    assert!((obs.dense_mz[[1, 0]] - 200.1).abs() < 1e-4);

    // Fragment 2: should not match any peaks
    assert_eq!(obs.dense_xic[[2, 0]], 0.0);
    assert_eq!(obs.dense_mz[[2, 0]], 0.0);
}

#[test]
fn test_dense_xic_mz_single_cycle_single_fragment() {
    // Given: Minimal setup with one fragment and one cycle
    let dia_data = simple_dia_data();

    // When: Extracting a single cycle with a single fragment
    let obs = DenseXICMZObservation::new(
        &dia_data,
        200.0,
        MobilityFilter::Any,
        10,
        11,
        20.0,
        &[200.0],
    );

    // Then: Should produce 1x1 matrices with correct values
    assert_eq!(obs.dense_xic.shape(), &[1, 1]);
    assert_eq!(obs.dense_mz.shape(), &[1, 1]);
    assert_eq!(obs.dense_xic[[0, 0]], stored_intensity(1000.0));
}

#[test]
fn test_dense_xic_mz_overlapping_tolerance_windows() {
    // Given: Two fragments with overlapping tolerance windows
    let dia_data = simple_dia_data();

    // When: Using high tolerance that causes both fragments to see both peaks
    let obs = DenseXICMZObservation::new(
        &dia_data,
        200.0,
        MobilityFilter::Any,
        10,
        11,
        1000.0,
        &[200.0, 200.05],
    );

    // Then: Both fragments should see all peaks within tolerance
    assert_eq!(
        obs.dense_xic[[0, 0]],
        stored_intensity(1000.0) + stored_intensity(2000.0)
    ); // Sees both peaks
    assert_eq!(
        obs.dense_xic[[1, 0]],
        stored_intensity(1000.0) + stored_intensity(2000.0)
    ); // Also sees both peaks
}

#[test]
fn test_dense_xic_mz_out_of_mz_index_range() {
    // Given: Fragment m/z below the MZIndex start (150.0)
    let dia_data = simple_dia_data();

    // When: Requesting a fragment below m/z 150
    let obs = DenseXICMZObservation::new(
        &dia_data,
        200.0,
        MobilityFilter::Any,
        10,
        11,
        20.0,
        &[100.0],
    );

    // Then: Should return zeros (no data in that range)
    assert_eq!(obs.dense_xic[[0, 0]], 0.0);
    assert_eq!(obs.dense_mz[[0, 0]], 0.0);
}

#[test]
fn test_dense_xic_mz_exact_tolerance_boundary() {
    // Given: Fragment at exact midpoint between two peaks
    let dia_data = simple_dia_data();

    // When: Using 400 ppm tolerance to match 200.0 but not 200.1
    // 200.05 ± 400ppm = 200.05 ± 0.08 = [199.97, 200.13]
    let obs = DenseXICMZObservation::new(
        &dia_data,
        200.0,
        MobilityFilter::Any,
        10,
        11,
        400.0,
        &[200.05],
    );

    // Then: Should match both peaks within tolerance
    assert_eq!(
        obs.dense_xic[[0, 0]],
        stored_intensity(1000.0) + stored_intensity(2000.0)
    );
}

#[test]
fn test_extractor_fills_only_the_given_rows() {
    // Given: DIA data with peaks at 200.0 and 200.1 m/z, and an extractor for one cycle
    let dia_data = simple_dia_data();
    let extractor = XicExtractor::new(&dia_data, 200.0, MobilityFilter::Any, 10, 11, 20.0);
    let mut xic = Array2::zeros((3, extractor.num_cycles()));

    // When: the XIC at 200.1 is filled into row 2
    extractor.fill_rows(&mut xic, [(2, 200.1)]);

    // Then: only row 2 has signal, with the intensity of the 200.1 peak
    assert_eq!(xic[[0, 0]], 0.0);
    assert_eq!(xic[[1, 0]], 0.0);
    assert_eq!(xic[[2, 0]], stored_intensity(2000.0));
}

mod scan_filter {
    use super::*;
    use crate::mz_index::MZIndex;
    use crate::rt_index::RTIndex;
    use crate::traits::{DIADataTrait, QuadrupoleObservationTrait};
    use numpy::ndarray::ArrayViewMut1;

    /// Adds its own value plus its scan filter to the first cycle, so a test can see which
    /// observation was read and which filter reached it.
    struct FilterEcho(f32);

    impl QuadrupoleObservationTrait for FilterEcho {
        type ScanFilter = f32;

        fn closest_peak_in_cycle(
            &self,
            _mz_index: &MZIndex,
            _scan_filter: &f32,
            _cycle_idx: usize,
            _mass_tolerance: f32,
            _mz: f32,
        ) -> Option<usize> {
            None
        }

        fn fill_xic_slice(
            &self,
            _mz_index: &MZIndex,
            scan_filter: &f32,
            dense_xic: &mut ArrayViewMut1<f32>,
            _cycle_start_idx: usize,
            _cycle_stop_idx: usize,
            _mass_tolerance: f32,
            _mz: f32,
        ) {
            dense_xic[0] += self.0 + *scan_filter;
        }

        fn fill_xic_and_mz_slice(
            &self,
            _mz_index: &MZIndex,
            scan_filter: &f32,
            dense_xic: &mut ArrayViewMut1<f32>,
            dense_mz: &mut ArrayViewMut1<f32>,
            _cycle_start_idx: usize,
            _cycle_stop_idx: usize,
            _mass_tolerance: f32,
            _mz: f32,
        ) {
            dense_xic[0] += self.0 + *scan_filter;
            dense_mz[0] += self.0 + *scan_filter;
        }
    }

    /// Two different observations, both selected: the first with the mobility tolerance as its
    /// filter, the second with the mobility itself.
    struct MobilityEcho {
        observations: Vec<FilterEcho>,
        rt_index: RTIndex,
    }

    impl MobilityEcho {
        fn new() -> Self {
            Self {
                observations: vec![FilterEcho(10.0), FilterEcho(20.0)],
                rt_index: RTIndex::new(),
            }
        }
    }

    impl DIADataTrait for MobilityEcho {
        type QuadrupoleObservation = FilterEcho;

        fn select_observations(
            &self,
            _precursor_mz: f32,
            mobility: MobilityFilter,
        ) -> Vec<(usize, f32)> {
            match mobility {
                MobilityFilter::Window {
                    mobility,
                    tolerance,
                } => vec![(0, tolerance), (1, mobility)],
                MobilityFilter::Any => panic!("the tests pass a window"),
            }
        }

        fn mz_index(&self) -> &MZIndex {
            MZIndex::global()
        }

        fn rt_index(&self) -> &RTIndex {
            &self.rt_index
        }

        fn quadrupole_observations(&self) -> &[FilterEcho] {
            &self.observations
        }

        fn memory_footprint_bytes(&self) -> usize {
            0
        }
    }

    const MOBILITY: MobilityFilter = MobilityFilter::Window {
        mobility: 1.0,
        tolerance: 0.25,
    };

    // (10.0 + 0.25) + (20.0 + 1.0). Reading observation 0 twice gives 21.25, and reusing the
    // first filter for both observations gives 30.5.
    const EXPECTED: f32 = 31.25;

    #[test]
    fn test_xic_gets_the_scan_filter_of_each_selected_observation() {
        let obs = DenseXICObservation::new(
            &MobilityEcho::new(),
            500.0,
            MOBILITY,
            0,
            2,
            10.0,
            &[300.0, 400.0],
        );
        assert_eq!(obs.contributing_obs_indices, vec![0, 1]);
        assert_eq!(obs.dense_xic.column(0).to_vec(), vec![EXPECTED, EXPECTED]);
        assert_eq!(obs.dense_xic.column(1).to_vec(), vec![0.0, 0.0]);
    }

    #[test]
    fn test_xic_mz_gets_the_scan_filter_of_each_selected_observation() {
        let obs =
            DenseXICMZObservation::new(&MobilityEcho::new(), 500.0, MOBILITY, 0, 2, 10.0, &[300.0]);
        assert_eq!(obs.contributing_obs_indices, vec![0, 1]);
        assert_eq!(obs.dense_xic[[0, 0]], EXPECTED);
        assert_eq!(obs.dense_mz[[0, 0]], EXPECTED);
    }
}
