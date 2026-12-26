use super::*;
use crate::peak_group_scoring::mobility::MobilityFeatures;
use pyo3::types::PyDict;

/// Core fields hold their 1-based column position, so that a column at the wrong position shows its own value.
fn numbered_core() -> CoreFeatures {
    CoreFeatures {
        score: 1.0,
        mean_correlation: 2.0,
        median_correlation: 3.0,
        correlation_std: 4.0,
        num_over_80: 5.0,
        num_over_0_rank_0_5: 6.0,
        hyperscore_intensity_observation: 7.0,
        hyperscore_intensity_library: 8.0,
        hyperscore_inverse_mass_error: 9.0,
        rt_observed: 10.0,
        delta_rt: 11.0,
        longest_b_series: 12.0,
        longest_y_series: 13.0,
        naa: 14.0,
        weighted_mass_error: 15.0,
        log10_b_ion_intensity: 16.0,
        log10_y_ion_intensity: 17.0,
        fwhm_rt: 18.0,
        median_profile_sum: 19.0,
        num_profiles_filtered: 20.0,
    }
}

/// A calibration feature whose fields hold their 1-based column position
fn numbered_calibration_feature() -> CandidateFeature {
    CandidateFeature {
        precursor_idx: 5,
        rank: 2,
        mobility_observed: 0.9,
        fwhm_mobility: 0.02,
        core: numbered_core(),
        ion_coverage: None,
        library_agreement: None,
        window_share: None,
        fragment_isotope: None,
        ms1: None,
        detection: None,
        ms1_apex: None,
        apex_coincidence: None,
        scan_context: None,
        mobility: None,
        mass_accuracy: None,
    }
}

/// A full feature whose fields hold their 1-based column position
fn numbered_full_feature() -> CandidateFeature {
    CandidateFeature {
        precursor_idx: 5,
        rank: 2,
        mobility_observed: 0.9,
        fwhm_mobility: 0.02,
        core: numbered_core(),
        ms1_apex: None,
        ion_coverage: Some(IonCoverageFeatures {
            ion_position_mean: 21.0,
            short_ion_intensity_share: 22.0,
            num_over_50_b_short: 23.0,
            num_over_50_b_long: 24.0,
            num_over_50_y_short: 25.0,
            num_over_50_y_mid: 26.0,
            num_over_50_y_long: 27.0,
            num_over_50_z2: 28.0,
            lib_share_over_50: 29.0,
            xic_libweighted: 30.0,
            xic_obsweighted: 31.0,
            ion_fisher_lib: 32.0,
        }),
        library_agreement: Some(LibraryAgreementFeatures {
            log_ratio_std: 33.0,
            y_intensity_correlation: 34.0,
            lib_cosine_over_50: 35.0,
            ent_sim: 36.0,
            ent_sim_corrweighted: 37.0,
            fit_intensity_abs_diff_mean: 38.0,
            fit_intensity_abs_diff_std: 39.0,
            fit_intensity_abs_diff_max: 40.0,
            fit_y_intensity_abs_diff_std: 41.0,
        }),
        window_share: Some(WindowShareFeatures {
            apex_window_signal_frac: 42.0,
            apex_window_signal_frac_rank: 43.0,
            apex_window_signal_frac_zscore: 44.0,
        }),
        fragment_isotope: Some(FragmentIsotopeFeatures {
            mplus1_correlation: 45.0,
            mplus1_lib_share: 46.0,
            mplus1_count: 47.0,
            mplus1_ratio_error: 48.0,
            mminus1_correlation: 49.0,
            mminus1_lib_share: 50.0,
            mminus1_count: 51.0,
            mminus1_intensity_share: 52.0,
        }),
        ms1: Some(Ms1Features {
            ms1_signal_at_apex: 53.0,
            ms1_isotope_correlation: 54.0,
            ms1_isotope_cosine: 55.0,
            ms1_m_minus_1_frac: 56.0,
            ms1_log_intensity: 57.0,
            ms1_iso_m1_err: 58.0,
            ms1_m0_accurate_share: 59.0,
            ms1_m1_accurate_share: 60.0,
            ms1_fine_shape: 61.0,
            ms1_fine_iso_corr: 62.0,
        }),
        detection: Some(DetectionFeatures {
            shadow_lib_share: 63.0,
            det_faint_hits: 64.0,
            det_faint_miss: 65.0,
        }),
        apex_coincidence: Some(ApexCoincidenceFeatures {
            apex_coincidence: 66.0,
            apex_lib_excess: 67.0,
            flank_hit_rate: 68.0,
        }),
        scan_context: Some(ScanContextFeatures {
            scan_log_candidates: 69.0,
            claim_rarity: 70.0,
        }),
        mobility: Some(MobilityFeatures {
            mobility_corr: 71.0,
            mobility_comobile_share: 72.0,
            mobility_fwhm: 73.0,
            mobility_apex_delta: 74.0,
            mobility_apex_spread: 75.0,
            mobility_ms1_corr: 76.0,
        }),
        mass_accuracy: Some(MassAccuracyFeatures {
            mass_llr_apex: 77.0,
            mass_llr_expected: 78.0,
            mass_llr_z: 79.0,
            mass_near_misses: 80.0,
            mass_side_density: 81.0,
            mass_hit_excess: 82.0,
            mass_hit_surprise: 83.0,
        }),
    }
}

fn assert_unique_without_candidate_keys(names: &[&str]) {
    let mut unique = names.to_vec();
    unique.sort();
    unique.dedup();
    assert_eq!(unique.len(), names.len());
    assert!(!names.contains(&"precursor_idx"));
    assert!(!names.contains(&"rank"));
    assert!(!names.contains(&"mobility_observed"));
    assert!(!names.contains(&"fwhm_mobility"));
}

/// Checks that the dict of a one-feature collection holds the keys, the observed mobility and every feature column at
/// its position.
fn assert_every_column_at_its_position(collection: &CandidateFeatureCollection) {
    pyo3::Python::initialize();
    Python::attach(|py| {
        let obj = collection.to_dict_arrays(py).unwrap();
        let dict = obj.cast_bound::<PyDict>(py).unwrap();

        let precursor_idx: Vec<u64> = dict
            .get_item("precursor_idx")
            .unwrap()
            .unwrap()
            .extract()
            .unwrap();
        let rank: Vec<u64> = dict.get_item("rank").unwrap().unwrap().extract().unwrap();
        let column =
            |name: &str| -> Vec<f32> { dict.get_item(name).unwrap().unwrap().extract().unwrap() };
        assert_eq!(precursor_idx, vec![5]);
        assert_eq!(rank, vec![2]);
        assert_eq!(column("mobility_observed"), vec![0.9]);
        assert_eq!(column("fwhm_mobility"), vec![0.02]);
        let names = collection.feature_set().feature_names();
        assert_eq!(dict.len(), names.len() + 4);
        for (position, name) in names.iter().enumerate() {
            assert_eq!(column(name), vec![(position + 1) as f32], "{name}");
        }
    });
}

#[test]
fn test_calibration_feature_names_are_the_core_block() {
    // given / when
    let names = FeatureSet::Calibration.feature_names();

    // then
    assert_eq!(names, CoreFeatures::NAMES);
    assert_unique_without_candidate_keys(&names);
}

#[test]
fn test_full_feature_names_are_the_names_of_its_blocks_in_order() {
    // given / when
    let names = FeatureSet::Full.feature_names();

    // then
    assert_eq!(
        names,
        [
            CoreFeatures::NAMES,
            IonCoverageFeatures::NAMES,
            LibraryAgreementFeatures::NAMES,
            WindowShareFeatures::NAMES,
            FragmentIsotopeFeatures::NAMES,
            Ms1Features::NAMES,
            DetectionFeatures::NAMES,
            ApexCoincidenceFeatures::NAMES,
            ScanContextFeatures::NAMES,
            MobilityFeatures::NAMES,
            MassAccuracyFeatures::NAMES
        ]
        .concat()
    );
    assert_unique_without_candidate_keys(&names);
}

#[test]
fn test_calibration_leaves_out_the_features_of_the_other_blocks() {
    // given / when
    let names = FeatureSet::Calibration.feature_names();

    // then
    for name in [
        IonCoverageFeatures::NAMES,
        LibraryAgreementFeatures::NAMES,
        WindowShareFeatures::NAMES,
        FragmentIsotopeFeatures::NAMES,
        Ms1Features::NAMES,
        DetectionFeatures::NAMES,
        ApexCoincidenceFeatures::NAMES,
        ScanContextFeatures::NAMES,
        MassAccuracyFeatures::NAMES,
    ]
    .concat()
    {
        assert!(!names.contains(&name), "{name}");
    }
}

#[test]
fn test_block_column_names_are_the_field_names() {
    // given
    let feature = numbered_full_feature();

    // when
    let names = FeatureSet::Full.feature_names();
    let values = feature.values(FeatureSet::Full).unwrap();

    // then
    let value_of = |name: &str| values[names.iter().position(|n| *n == name).unwrap()];
    assert_eq!(value_of("fwhm_rt"), feature.core.fwhm_rt);
    assert_eq!(
        value_of("ion_fisher_lib"),
        feature.ion_coverage.unwrap().ion_fisher_lib
    );
    assert_eq!(
        value_of("ent_sim_corrweighted"),
        feature.library_agreement.unwrap().ent_sim_corrweighted
    );
    assert_eq!(
        value_of("fit_y_intensity_abs_diff_std"),
        feature
            .library_agreement
            .unwrap()
            .fit_y_intensity_abs_diff_std
    );
    assert_eq!(
        value_of("apex_window_signal_frac_zscore"),
        feature.window_share.unwrap().apex_window_signal_frac_zscore
    );
    assert_eq!(
        value_of("mminus1_intensity_share"),
        feature.fragment_isotope.unwrap().mminus1_intensity_share
    );
    assert_eq!(
        value_of("ms1_fine_iso_corr"),
        feature.ms1.unwrap().ms1_fine_iso_corr
    );
    assert_eq!(
        value_of("det_faint_miss"),
        feature.detection.unwrap().det_faint_miss
    );
}

#[test]
fn test_full_appends_the_ms1_and_detection_blocks_after_the_fragment_isotope_block() {
    // given / when
    let names = FeatureSet::Full.feature_names();

    // then: the columns before them keep their positions, and the apex-coincidence, scan-context, mobility and
    // mass-accuracy blocks follow them
    let num_after = ApexCoincidenceFeatures::NAMES.len()
        + ScanContextFeatures::NAMES.len()
        + MobilityFeatures::NAMES.len()
        + MassAccuracyFeatures::NAMES.len();
    let num_before = names.len() - 13 - num_after;
    assert_eq!(names[num_before - 1], "mminus1_intensity_share");
    assert_eq!(
        names[names.len() - num_after..],
        [
            ApexCoincidenceFeatures::NAMES,
            ScanContextFeatures::NAMES,
            MobilityFeatures::NAMES,
            MassAccuracyFeatures::NAMES
        ]
        .concat()
    );
    assert_eq!(
        names[num_before..names.len() - num_after],
        [
            "ms1_signal_at_apex",
            "ms1_isotope_correlation",
            "ms1_isotope_cosine",
            "ms1_m_minus_1_frac",
            "ms1_log_intensity",
            "ms1_iso_m1_err",
            "ms1_m0_accurate_share",
            "ms1_m1_accurate_share",
            "ms1_fine_shape",
            "ms1_fine_iso_corr",
            "shadow_lib_share",
            "det_faint_hits",
            "det_faint_miss",
        ]
    );
}

#[test]
fn test_calibration_to_dict_arrays_puts_every_value_in_its_column() {
    // given
    let collection = CandidateFeatureCollection::from_vec(
        FeatureSet::Calibration,
        vec![numbered_calibration_feature()],
    );

    // when / then
    assert_every_column_at_its_position(&collection);
}

#[test]
fn test_full_to_dict_arrays_puts_every_value_in_its_column() {
    // given
    let collection =
        CandidateFeatureCollection::from_vec(FeatureSet::Full, vec![numbered_full_feature()]);

    // when / then
    assert_every_column_at_its_position(&collection);
}

#[test]
fn test_full_values_are_none_if_a_block_is_missing() {
    // given
    let calibration_feature = numbered_calibration_feature();

    // when
    let values = calibration_feature.values(FeatureSet::Full);

    // then
    assert_eq!(values, None);
}

#[test]
fn test_to_dict_arrays_rejects_a_candidate_missing_a_block_of_the_set() {
    pyo3::Python::initialize();

    // given
    let collection = CandidateFeatureCollection::from_vec(
        FeatureSet::Full,
        vec![numbered_calibration_feature()],
    );

    Python::attach(|py| {
        // when
        let result = collection.to_dict_arrays(py);

        // then
        assert!(result.is_err());
    });
}
