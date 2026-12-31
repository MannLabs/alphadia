use super::*;
use crate::peak_group_scoring::feature_block::FeatureBlock;
use numpy::ndarray::array;

const TOLERANCE: f32 = 7.5;
/// Hits per simulated candidate.
const HITS: usize = 8;
const LONG_ION: u8 = 2;

/// A deterministic value in [0, 1) per (seed, index): the tests need spread-out values, not randomness.
fn unit(seed: u64, index: u64) -> f32 {
    let mut x = seed
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(index.wrapping_mul(0xBF58_476D_1CE4_E5B9));
    x ^= x >> 31;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 29;
    (x >> 40) as f32 / (1u64 << 24) as f32
}

/// A long-ion hit `error_ppm` off its m/z at `log10_intensity`.
fn hit(error_ppm: f32, log10_intensity: f32) -> MassHit {
    MassHit {
        error_bin: error_bin(error_ppm, TOLERANCE),
        intensity_level: intensity_level(10f32.powf(log10_intensity)),
        ion_class: LONG_ION,
    }
}

/// A candidate with `HITS` long-ion hits whose errors spread over +-`spread` ppm.
fn candidate(seed: u64, spread: f32, selection_score: f32) -> MassEvidence {
    MassEvidence {
        hits: (0..HITS as u64)
            .map(|i| {
                hit(
                    (2.0 * unit(seed, i) - 1.0) * spread,
                    2.0 + 2.0 * unit(seed, i + 100),
                )
            })
            .collect(),
        selection_score,
    }
}

/// 500 accurate candidates with high selection scores among 10,000 whose hits fall anywhere in the tolerance.
fn run() -> Vec<MassEvidence> {
    (0..10_000u64)
        .map(|i| {
            if i < 500 {
                candidate(i, 1.0, 100.0)
            } else {
                candidate(i, TOLERANCE, 10.0)
            }
        })
        .collect()
}

/// The model of a run in which every candidate is the best-ranked one of its precursor.
fn fit(evidence: &[MassEvidence]) -> Option<MassModel> {
    let evidence: Vec<&MassEvidence> = evidence.iter().collect();
    MassModel::fit(&evidence, &vec![true; evidence.len()])
}

/// The block of a candidate with one cycle, whose fragments have the given intensities and observed m/z at the apex.
fn features_at_apex(
    apex_intensity: [f32; 3],
    apex_mz: [f32; 3],
    wide_peaks: [u32; 3],
) -> (MassAccuracyFeatures, MassEvidence) {
    calculate_mass_accuracy_features(
        &array![
            [apex_intensity[0]],
            [apex_intensity[1]],
            [apex_intensity[2]]
        ],
        &array![[apex_mz[0]], [apex_mz[1]], [apex_mz[2]]],
        0,
        &wide_peaks,
        &[500.0, 600.0, 1000.0],
        &[2, 5, 9],
        TOLERANCE,
        7.0,
    )
}

#[test]
fn test_ion_class_splits_short_mid_and_long_ions() {
    // Given / When / Then: ions up to 3 residues are short, up to 7 mid, longer ones long
    assert_eq!([1, 3].map(ion_class), [0, 0]);
    assert_eq!([4, 7].map(ion_class), [1, 1]);
    assert_eq!([8, 30].map(ion_class), [2, 2]);
}

#[test]
fn test_error_bin_divides_the_tolerance_window_into_equal_bins() {
    // Given / When / Then: the window edges are the outer bins, and errors beyond them stay in these
    let last = NUM_ERROR_BINS as u8 - 1;
    assert_eq!(error_bin(-TOLERANCE, TOLERANCE), 0);
    assert_eq!(error_bin(0.0, TOLERANCE), NUM_ERROR_BINS as u8 / 2);
    assert_eq!(error_bin(TOLERANCE, TOLERANCE), last);
    assert_eq!(error_bin(-2.0 * TOLERANCE, TOLERANCE), 0);
    assert_eq!(error_bin(2.0 * TOLERANCE, TOLERANCE), last);
}

#[test]
fn test_intensity_level_counts_steps_of_log10_intensity() {
    // Given / When / Then: 25 levels per factor 10, level 0 up to intensity 1, and the largest level beyond the scale
    assert_eq!(intensity_level(0.5), 0);
    assert_eq!(intensity_level(1.0), 0);
    assert_eq!(intensity_level(10.0), 25);
    assert_eq!(intensity_level(1e4), 100);
    assert_eq!(intensity_level(1e30), u8::MAX);
}

#[test]
fn test_evidence_holds_the_fragments_with_signal_at_the_apex() {
    // Given: three fragments, the second without signal, the third 5 ppm above its m/z
    // When: the block is calculated
    let (_, evidence) = features_at_apex([100.0, 0.0, 1000.0], [500.0, 0.0, 1000.005], [1, 0, 1]);

    // Then: the evidence holds the two hits with their error bin, intensity level and ion class
    assert_eq!(evidence.selection_score, 7.0);
    assert_eq!(
        evidence.hits,
        [
            MassHit {
                error_bin: error_bin(0.0, TOLERANCE),
                intensity_level: 50,
                ion_class: 0
            },
            MassHit {
                error_bin: error_bin(5.0, TOLERANCE),
                intensity_level: 75,
                ion_class: 2
            }
        ]
    );
}

#[test]
fn test_side_peaks_set_the_chance_level_of_the_hits() {
    // Given: three fragments, all hit; without and with many peaks beside the tolerance window
    let (intensity, mz) = ([100.0; 3], [500.0, 600.0, 1000.0]);

    // When: the block is calculated
    let (quiet, _) = features_at_apex(intensity, mz, [1; 3]);
    let (crowded, _) = features_at_apex(intensity, mz, [11; 3]);

    // Then: the crowded candidate has the higher density and fewer hits above chance; neither has a near miss
    assert_eq!(quiet.mass_near_misses, 0.0);
    assert_eq!(crowded.mass_near_misses, 0.0);
    assert!(crowded.mass_side_density > quiet.mass_side_density);
    assert!(quiet.mass_hit_excess > crowded.mass_hit_excess);
    assert!(quiet.mass_hit_surprise > crowded.mass_hit_surprise);
    assert!(crowded.mass_hit_excess > 0.0 && quiet.mass_hit_excess < 3.0);
}

#[test]
fn test_near_misses_are_the_fragments_with_peaks_only_beside_the_tolerance() {
    // Given: a hit fragment, a fragment with two peaks beside the tolerance window, and one without any peak
    // When: the block is calculated
    let (features, _) = features_at_apex([100.0, 0.0, 0.0], [500.0, 0.0, 0.0], [1, 2, 0]);

    // Then: one fragment is a near miss
    assert_eq!(features.mass_near_misses, 1.0);
}

#[test]
fn test_model_values_stay_zero_until_the_cross_candidate_step() {
    // Given / When: the block of a candidate with hits
    let (features, _) = features_at_apex([100.0; 3], [500.0, 600.0, 1000.0], [1; 3]);

    // Then: the model values are 0
    assert_eq!(features.mass_llr_apex, 0.0);
    assert_eq!(features.mass_llr_expected, 0.0);
    assert_eq!(features.mass_llr_z, 0.0);
}

#[test]
fn test_a_candidate_without_fragments_or_apex_column_has_finite_values() {
    // Given / When: the block without fragments, and the block of an apex column outside the XICs
    let (empty, empty_evidence) = calculate_mass_accuracy_features(
        &Array2::zeros((0, 1)),
        &Array2::zeros((0, 1)),
        0,
        &[],
        &[],
        &[],
        TOLERANCE,
        0.0,
    );
    let (outside, outside_evidence) = calculate_mass_accuracy_features(
        &array![[100.0]],
        &array![[500.0]],
        1,
        &[1],
        &[500.0],
        &[2],
        TOLERANCE,
        0.0,
    );

    // Then: every value is finite and there are no hits
    assert!(empty.values().iter().all(|value| value.is_finite()));
    assert!(outside.values().iter().all(|value| value.is_finite()));
    assert!(empty_evidence.hits.is_empty());
    assert!(outside_evidence.hits.is_empty());
}

#[test]
fn test_accurate_hits_score_above_hits_anywhere_in_the_tolerance() {
    // Given: a model of a run whose best candidates are accurate
    let model = fit(&run()).unwrap();

    // When: an accurate and a chance candidate that the model was not fitted on are scored
    let (accurate, accurate_expected, accurate_z) = model.score(&candidate(20_001, 1.0, 0.0));
    let (chance, chance_expected, chance_z) = model.score(&candidate(20_002, TOLERANCE, 0.0));

    // Then: the accurate one gains about what a real peptide is expected to, the chance one loses
    assert!(accurate > 4.0, "{accurate}");
    assert!(chance < 0.0, "{chance}");
    assert!((accurate - accurate_expected).abs() < 0.5 * accurate_expected);
    assert!(accurate_z.abs() < 2.0, "{accurate_z}");
    assert!(chance_z < -3.0, "{chance_z}");
    assert!(chance_expected > 0.0);
}

#[test]
fn test_a_hit_counts_by_what_real_hits_of_its_intensity_show() {
    // Given: a run whose best candidates are accurate to 0.5 ppm when bright and to 4 ppm when faint
    let evidence: Vec<MassEvidence> = (0..20_000u64)
        .map(|i| {
            let reference = i < 1_000;
            MassEvidence {
                hits: (0..HITS as u64)
                    .map(|k| {
                        let log10_intensity = 2.0 + 2.0 * unit(i, k + 100);
                        let spread = match (reference, log10_intensity > 3.0) {
                            (false, _) => TOLERANCE,
                            (true, true) => 0.5,
                            (true, false) => 4.0,
                        };
                        hit((2.0 * unit(i, k) - 1.0) * spread, log10_intensity)
                    })
                    .collect(),
                selection_score: if reference { 100.0 } else { 10.0 },
            }
        })
        .collect();
    let model = fit(&evidence).unwrap();
    let single = |error_ppm, log10_intensity| MassEvidence {
        hits: vec![hit(error_ppm, log10_intensity)],
        selection_score: 0.0,
    };

    // When: a hit 3 ppm off is scored as a bright and as a faint hit
    let (bright, _, _) = model.score(&single(3.0, 3.8));
    let (faint, _, _) = model.score(&single(3.0, 2.2));

    // Then: it speaks against a bright fragment and for a faint one
    assert!(bright < -1.0, "{bright}");
    assert!(faint > 0.0, "{faint}");
}

#[test]
fn test_a_candidate_without_hits_scores_zero() {
    // Given: a fitted model
    let model = fit(&run()).unwrap();

    // When / Then: a candidate without hits has no evidence for or against it
    assert_eq!(model.score(&MassEvidence::default()), (0.0, 0.0, 0.0));
}

#[test]
fn test_too_few_reference_hits_give_no_model() {
    // Given: a run of 100 candidates: 3 reference candidates with 8 hits each
    let evidence: Vec<MassEvidence> = run().into_iter().take(100).collect();

    // When / Then: no model is fitted
    assert!(fit(&evidence).is_none());
}

#[test]
fn test_only_best_ranked_candidates_are_reference() {
    // Given: the accurate candidates marked as lower ranks
    let evidence = run();
    let references: Vec<&MassEvidence> = evidence.iter().collect();
    let best_rank: Vec<bool> = (0..evidence.len()).map(|i| i >= 500).collect();

    // When: the model is fitted and an accurate candidate scored
    let model = MassModel::fit(&references, &best_rank).unwrap();
    let (accurate, _, _) = model.score(&candidate(20_001, 1.0, 0.0));

    // Then: the reference holds no accurate hits, so accuracy earns nothing
    assert!(accurate <= 0.0, "{accurate}");
}
