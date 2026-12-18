use crate::isotope::ISOTOPE_SPACING;
use crate::peak_group_scoring::feature_block::FeatureBlock;
use crate::peak_group_scoring::ms1::accuracy::set_accuracy_features;
use crate::peak_group_scoring::ms1::fine::set_fine_features;
use crate::peak_group_scoring::ms1::*;
use crate::peak_group_scoring::utils::{apex_window, profile_apex};
use numpy::ndarray::{arr2, Array2};

/// The apex block of `xic` / `mz` ([trace, cycle]) with one MS1 scan per cycle, so that the scans are the cycles.
fn apex_features(
    xic: &Array2<f32>,
    mz: &Array2<f32>,
    mono_mz: f32,
    isotope_intensity: &[f32],
    fragment_profile: &[f32],
) -> Ms1ApexFeatures {
    let rt: Vec<f32> = (0..xic.ncols()).map(|c| c as f32).collect();
    calculate_ms1_apex_features(
        xic,
        mz,
        &[],
        &rt,
        &rt,
        mono_mz,
        isotope_intensity,
        profile_apex(fragment_profile, 0),
    )
}

mod apex {
    use super::*;

    #[test]
    fn isotope_trace_mz_starts_one_isotope_below_and_uses_charge_spacing() {
        let mz = isotope_trace_mz(500.0, 2, 3);
        assert_eq!(mz.len(), 4);
        assert!((mz[0] - (500.0 - ISOTOPE_SPACING / 2.0)).abs() < 1e-4);
        assert!((mz[1] - 500.0).abs() < 1e-4);
        assert!((mz[3] - (500.0 + ISOTOPE_SPACING)).abs() < 1e-4);
    }

    #[test]
    fn coeluting_envelope_at_the_apex_scores_well() {
        let abundance = [1.0, 0.6, 0.2];
        let profile = [0.0, 0.0, 1.0, 3.0, 1.0, 0.0, 0.0];
        let xic = arr2(&[
            [5.0, 5.0, 0.0, 0.0, 0.0, 5.0, 5.0],
            [1.0, 1.0, 10.0, 30.0, 10.0, 1.0, 1.0],
            [0.0, 0.0, 6.0, 18.0, 6.0, 0.0, 0.0],
            [0.0, 0.0, 2.0, 6.0, 2.0, 0.0, 0.0],
        ]);
        let mz = xic.mapv(|x| if x > 0.0 { 500.001 } else { 0.0 });

        let f = apex_features(&xic, &mz, 500.0, &abundance, &profile);
        let iso_m1_err = apex_isotope_ratio_error(&xic, &abundance, profile_apex(&profile, 0));

        assert!(f.ms1_iso_cosine > 0.99);
        assert_eq!(f.ms1_n_isotopes, 3.0);
        assert!((f.ms1_log_m0_apex - 51.0f32.log10()).abs() < 1e-5);
        assert!(iso_m1_err.abs() < 0.05);
        assert!((f.ms1_ppm_signed - 2.0).abs() < 0.1);
    }

    #[test]
    fn too_intense_m1_gives_a_positive_isotope_error() {
        let profile = [1.0, 3.0, 1.0];
        let xic = arr2(&[[0.0; 3], [10.0, 30.0, 10.0], [20.0, 60.0, 20.0]]);

        let iso_m1_err = apex_isotope_ratio_error(&xic, &[1.0, 0.5], profile_apex(&profile, 0));

        // observed M+1/M0 about 2, library 0.5: log2(2) - log2(0.5) = 2
        assert!((iso_m1_err - 2.0).abs() < 0.05);
    }

    #[test]
    fn signal_away_from_the_apex_does_not_count() {
        let profile = [0.0, 1.0, 3.0, 1.0, 0.0, 0.0, 0.0];
        let xic = arr2(&[
            [0.0; 7],
            [0.0, 0.0, 0.0, 0.0, 0.0, 20.0, 40.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 12.0, 24.0],
        ]);
        let mz = Array2::<f32>::zeros((3, 7));

        let f = apex_features(&xic, &mz, 500.0, &[1.0, 0.6], &profile);
        let iso_m1_err = apex_isotope_ratio_error(&xic, &[1.0, 0.6], profile_apex(&profile, 0));

        assert_eq!(f.ms1_n_isotopes, 0.0);
        assert_eq!(f.ms1_log_m0_apex, 0.0);
        assert_eq!(iso_m1_err, 0.0);
        assert_eq!(f.ms1_ppm_signed, 0.0);
    }

    #[test]
    fn no_isotopes_mismatched_or_empty_traces_give_zero() {
        let xic = Array2::<f32>::zeros((1, 3));
        let mz = Array2::<f32>::zeros((1, 3));
        let zero = Ms1ApexFeatures::default();
        let profile = [1.0, 2.0, 1.0];
        assert_eq!(apex_features(&xic, &mz, 500.0, &[], &profile), zero);
        assert_eq!(
            apex_isotope_ratio_error(&xic, &[], profile_apex(&profile, 0)),
            0.0
        );
        assert_eq!(apex_features(&xic, &mz, 500.0, &[1.0, 0.5], &profile), zero);
        assert_eq!(
            apex_isotope_ratio_error(&xic, &[1.0, 0.5], profile_apex(&profile, 0)),
            0.0
        );
        let empty = Array2::<f32>::zeros((3, 5));
        let empty_mz = Array2::<f32>::zeros((3, 5));
        assert_eq!(
            apex_features(&empty, &empty_mz, 500.0, &[1.0, 0.5], &[0.0; 5]),
            zero
        );
        assert_eq!(
            apex_isotope_ratio_error(&empty, &[1.0, 0.5], profile_apex(&[0.0; 5], 0)),
            0.0
        );
    }

    #[test]
    fn apex_feature_names_are_the_calibration_columns() {
        assert_eq!(
            Ms1ApexFeatures::NAMES,
            &[
                "ms1_iso_cosine",
                "ms1_n_isotopes",
                "ms1_log_m0_apex",
                "ms1_ppm_signed"
            ]
        );
    }

    #[test]
    fn missing_values_are_all_zero() {
        assert!(Ms1Features::default().values().iter().all(|&v| v == 0.0));
        assert_eq!(Ms1Features::NAMES.len(), 10);
    }
}

mod profile {
    use super::*;
    use crate::peak_group_scoring::ms1::profile::set_profile_features;

    fn profile_features(
        xic: &Array2<f32>,
        abundance: &[f32],
        profile: &[f32],
        apex: usize,
    ) -> Ms1Features {
        let mut features = Ms1Features::default();
        set_profile_features(&mut features, xic, abundance, profile, apex);
        features
    }

    /// M-1, M0..M+3 traces of a co-eluting envelope with library abundances 1, 0.6, 0.2, 0.05
    fn coeluting() -> (Array2<f32>, [f32; 4], [f32; 7]) {
        let profile = [0.0, 0.0, 1.0, 3.0, 1.0, 0.0, 0.0];
        let xic = arr2(&[
            [0.0; 7],
            [0.0, 0.0, 10.0, 30.0, 10.0, 0.0, 0.0],
            [0.0, 0.0, 6.0, 18.0, 6.0, 0.0, 0.0],
            [0.0, 0.0, 2.0, 6.0, 2.0, 0.0, 0.0],
            [0.0, 0.0, 0.5, 1.5, 0.5, 0.0, 0.0],
        ]);
        (xic, [1.0, 0.6, 0.2, 0.05], profile)
    }

    #[test]
    fn coeluting_envelope_scores_well() {
        let (xic, abundance, profile) = coeluting();

        let f = profile_features(&xic, &abundance, &profile, 3);

        assert_eq!(f.ms1_signal_at_apex, 1.0);
        assert!(f.ms1_isotope_correlation > 0.999);
        assert!(f.ms1_isotope_cosine > 0.999);
        assert_eq!(f.ms1_m_minus_1_frac, 0.0);
        // M0 = 10 x profile, profile maximum 3
        assert!((f.ms1_log_intensity - 31.0f32.log10()).abs() < 1e-5);
    }

    #[test]
    fn only_m0_to_m2_enter_the_cosine() {
        let (mut xic, abundance, profile) = coeluting();
        // an M+3 far off the library abundance changes nothing
        xic.row_mut(4).assign(&numpy::ndarray::arr1(&[
            0.0, 0.0, 50.0, 150.0, 50.0, 0.0, 0.0,
        ]));

        let f = profile_features(&xic, &abundance, &profile, 3);

        assert!(f.ms1_isotope_cosine > 0.999);
    }

    #[test]
    fn signal_off_the_profile_does_not_count() {
        let profile = [0.0, 1.0, 3.0, 1.0, 0.0, 0.0, 0.0];
        let xic = arr2(&[
            [0.0; 7],
            [0.0, 0.0, 0.0, 0.0, 0.0, 20.0, 40.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 12.0, 24.0],
        ]);

        let f = profile_features(&xic, &[1.0, 0.6], &profile, 2);

        assert_eq!(f.ms1_signal_at_apex, 0.0);
        assert!(f.ms1_isotope_correlation < 0.0);
        assert_eq!(f.ms1_isotope_cosine, 0.0);
        assert_eq!(f.ms1_log_intensity, 0.0);
    }

    #[test]
    fn another_precursors_isotope_raises_the_m_minus_1_frac() {
        let profile = [1.0, 3.0, 1.0];
        let xic = arr2(&[[30.0, 90.0, 30.0], [10.0, 30.0, 10.0], [6.0, 18.0, 6.0]]);

        let f = profile_features(&xic, &[1.0, 0.6], &profile, 1);

        assert!((f.ms1_m_minus_1_frac - 0.75).abs() < 1e-5);
    }

    #[test]
    fn no_isotopes_mismatched_or_empty_traces_give_zero() {
        let xic = Array2::<f32>::zeros((1, 3));
        let profile = [1.0, 2.0, 1.0];
        let zero = Ms1Features::default();
        assert_eq!(profile_features(&xic, &[], &profile, 1), zero);
        assert_eq!(profile_features(&xic, &[1.0, 0.5], &profile, 1), zero);
        let empty = Array2::<f32>::zeros((3, 5));
        assert_eq!(profile_features(&empty, &[1.0, 0.5], &[0.0; 5], 0), zero);
    }
}

mod accuracy {
    use super::*;

    /// Two MS1 scans per cycle, `scan_a` and `scan_b` ([2, cycle] each), as [2, scan] with the cycle of each scan.
    fn per_scan(scan_a: &Array2<f32>, scan_b: &Array2<f32>) -> (Array2<f32>, Vec<usize>) {
        let n_cycles = scan_a.ncols();
        let xic = Array2::from_shape_fn((2, 2 * n_cycles), |(k, scan)| {
            let source = if scan % 2 == 0 { scan_a } else { scan_b };
            source[[k, scan / 2]]
        });
        (xic, (0..2 * n_cycles).map(|scan| scan / 2).collect())
    }

    fn accuracy_features(xic: &Array2<f32>, scan_cycle: &[usize], profile: &[f32]) -> Ms1Features {
        let mut features = Ms1Features::default();
        set_accuracy_features(
            &mut features,
            xic,
            scan_cycle,
            apex_window(profile_apex(profile, 0), APEX_HALF_WIDTH, profile.len()),
        );
        features
    }

    #[test]
    fn accurate_shares_count_apex_scans_with_signal() {
        let profile = [0.0, 1.0, 3.0, 1.0, 0.0];
        let scan_a = arr2(&[[0.0, 5.0, 5.0, 0.0, 9.0], [0.0, 0.0, 2.0, 0.0, 0.0]]);
        let scan_b = arr2(&[[0.0, 0.0, 5.0, 5.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0]]);
        let (xic, scan_cycle) = per_scan(&scan_a, &scan_b);

        let f = accuracy_features(&xic, &scan_cycle, &profile);

        // apex cycle 2, apex window cycles 1..=3: M0 in 4 of 6 points, M+1 in 1 of 6; cycle 4 is outside
        assert!((f.ms1_m0_accurate_share - 4.0 / 6.0).abs() < 1e-6);
        assert!((f.ms1_m1_accurate_share - 1.0 / 6.0).abs() < 1e-6);
    }

    #[test]
    fn accurate_shares_without_accurate_traces_are_zero() {
        let empty = Array2::<f32>::zeros((0, 2));
        assert_eq!(
            accuracy_features(&empty, &[0, 1], &[1.0, 2.0]),
            Ms1Features::default()
        );
    }
}

mod fine {
    use super::*;

    fn gaussian(t: f32, centre: f32, sigma: f32) -> f32 {
        (-0.5 * ((t - centre) / sigma).powi(2)).exp()
    }

    fn fine_features(
        m0: &[f32],
        m1: &[f32],
        scan_rt: &[f32],
        cycle_rt: &[f32],
        profile: &[f32],
        fwhm: f32,
    ) -> Ms1Features {
        let mut features = Ms1Features::default();
        set_fine_features(
            &mut features,
            m0,
            m1,
            scan_rt,
            cycle_rt,
            0.5,
            profile,
            profile_apex(profile, 0),
            fwhm,
        );
        features
    }

    /// 3 MS1 scans per 1.5 s cycle at 0, 0.5 and 1 s into the cycle; the precursor's MS2 window at 0.75 s.
    fn traces(centre: f32, sigma: f32, cycle_rt: &[f32]) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let scan_rt: Vec<f32> = cycle_rt
            .iter()
            .flat_map(|&t| [t, t + 0.5, t + 1.0])
            .collect();
        let m0 = scan_rt
            .iter()
            .map(|&t| 100.0 * gaussian(t, centre, sigma))
            .collect();
        let profile = cycle_rt
            .iter()
            .map(|&t| gaussian(t + 0.75, centre, sigma))
            .collect();
        (m0, scan_rt, profile)
    }

    #[test]
    fn coeluting_ms1_peak_scores_well() {
        let cycle_rt: Vec<f32> = (0..7).map(|c| 100.0 + 1.5 * c as f32).collect();
        let (m0, scan_rt, profile) = traces(104.6, 1.3, &cycle_rt);
        let m1: Vec<f32> = m0.iter().map(|v| 0.6 * v).collect();

        let f = fine_features(&m0, &m1, &scan_rt, &cycle_rt, &profile, 3.0);

        assert!(f.ms1_fine_shape > 0.95);
        assert!(f.ms1_fine_iso_corr > 0.99);
    }

    #[test]
    fn ms1_peak_off_the_fragment_apex_does_not_fit_the_shape() {
        let cycle_rt: Vec<f32> = (0..7).map(|c| 100.0 + 1.5 * c as f32).collect();
        let (_, scan_rt, profile) = traces(103.0, 1.0, &cycle_rt);
        let (m0, _, _) = traces(109.0, 1.0, &cycle_rt);

        let f = fine_features(&m0, &m0, &scan_rt, &cycle_rt, &profile, 2.4);

        assert!(f.ms1_fine_shape < 0.2);
    }

    #[test]
    fn no_signal_or_mismatched_lengths_give_zero() {
        let cycle_rt: Vec<f32> = (0..5).map(|c| 1.5 * c as f32).collect();
        let scan_rt: Vec<f32> = (0..15).map(|s| 0.5 * s as f32).collect();
        let profile = [0.0, 1.0, 3.0, 1.0, 0.0];
        let empty = vec![0.0; 15];
        let f = fine_features(&empty, &empty, &scan_rt, &cycle_rt, &profile, 2.0);
        assert_eq!(f, Ms1Features::default());

        let wrong = vec![1.0; 14];
        assert_eq!(
            fine_features(&wrong, &wrong, &scan_rt, &cycle_rt, &profile, 2.0),
            Ms1Features::default()
        );
    }
}

mod scans {
    use super::*;

    #[test]
    fn each_scan_belongs_to_the_last_cycle_starting_at_or_before_it() {
        let cycle_rt = [10.0, 11.5, 13.0];

        let scan_cycle = scan_cycles(&[10.0, 10.5, 11.5, 12.9, 13.0, 20.0], &cycle_rt);

        assert_eq!(scan_cycle, vec![0, 0, 1, 1, 2, 2]);
    }

    #[test]
    fn sum_to_cycles_adds_the_scans_and_weights_the_mz() {
        let xic = arr2(&[[1.0, 3.0, 2.0], [0.0, 0.0, 4.0]]);
        let mz = arr2(&[[500.0, 500.004, 500.002], [0.0, 0.0, 501.0]]);

        let (cycle_xic, cycle_mz) = sum_to_cycles(&xic, &mz, &[0, 0, 1], 2);

        assert_eq!(cycle_xic, arr2(&[[4.0, 2.0], [0.0, 4.0]]));
        assert!((cycle_mz[[0, 0]] - 500.003).abs() < 1e-4);
        assert_eq!(cycle_mz[[1, 0]], 0.0);
        assert!((cycle_mz[[1, 1]] - 501.0).abs() < 1e-4);
    }

    #[test]
    fn fragment_position_is_the_mean_position_of_the_fragment_observations() {
        let positions = [0.0, 0.25, 0.75];

        assert_eq!(fragment_position(&[1, 2], &positions), 0.5);
        assert_eq!(fragment_position(&[], &positions), 0.0);
    }

    #[test]
    fn features_without_ms1_scans_are_zero() {
        let empty = crate::peak_group_scoring::observation::Ms1Observation::default();

        let features = calculate_ms1_features(
            &empty.dense_xic,
            &empty.dense_mz,
            &empty.dense_xic_accurate,
            &empty.scan_rt,
            &[0.0, 1.0],
            &[1.0, 0.5],
            &[1.0, 2.0],
            1,
            0.5,
            1.0,
        );

        assert_eq!(features, Ms1Features::default());
    }
}

#[test]
fn test_apex_mass_error_ignores_another_peak_in_the_tolerance() {
    // given: M0 at 500 in 3 scans of 3 cycles, whose intensity-weighted m/z is pulled 10 ppm up by another peak
    let mono_mz = 500.0f32;
    let isotope_intensity = [1.0f32, 0.5];
    let n_traces = ISOTOPES_BELOW + isotope_intensity.len();
    let dense_xic = Array2::from_elem((n_traces, 3), 100.0f32);
    let mut dense_mz = Array2::zeros((n_traces, 3));
    for (k, &mz) in isotope_trace_mz(mono_mz, 2, isotope_intensity.len())
        .iter()
        .enumerate()
    {
        dense_mz.row_mut(k).fill(mz);
    }
    dense_mz
        .row_mut(ISOTOPES_BELOW)
        .fill(mono_mz * (1.0 + 10e-6));
    let closest = vec![mono_mz * (1.0 + 1e-6); 3];
    let scan_rt = [1.0f32, 2.0, 3.0];
    let profile = [0.5f32, 1.0, 0.5];

    // when
    let weighted = calculate_ms1_apex_features(
        &dense_xic,
        &dense_mz,
        &[],
        &scan_rt,
        &scan_rt,
        mono_mz,
        &isotope_intensity,
        profile_apex(&profile, 0),
    );
    let with_closest = calculate_ms1_apex_features(
        &dense_xic,
        &dense_mz,
        &closest,
        &scan_rt,
        &scan_rt,
        mono_mz,
        &isotope_intensity,
        profile_apex(&profile, 0),
    );

    // then
    assert!((weighted.ms1_ppm_signed - 10.0).abs() < 0.1);
    assert!((with_closest.ms1_ppm_signed - 1.0).abs() < 0.1);
}
