use super::cross_fit;
use super::network::{self, TrainConfig};
use super::q_values;
use super::quantile::{self, test_access};
use super::score_correction;
use super::sklearn_fixture as sklearn;
use crate::simd::SimdBackend;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use statrs::distribution::{ContinuousCDF, Normal};

fn heavy_tailed(rng: &mut StdRng, n_rows: usize, n_features: usize) -> Vec<f32> {
    (0..n_rows * n_features)
        .map(|i| {
            let v: f32 = rng.random_range(-3.0..3.0);
            if i % n_features == 0 {
                v.exp()
            } else if i % n_features == 1 {
                v.round()
            } else {
                v
            }
        })
        .collect()
}

#[test]
fn test_quantile_fit_matches_numpy_linear_percentiles() {
    // Given the values 0..=100 in one feature
    let x: Vec<f32> = (0..=100).map(|v| v as f32).collect();

    // When fitting 5 quantiles
    let q = quantile::fit(&x, 101, 1, 5, None, 0).unwrap();

    // Then they are the 0/25/50/75/100th percentiles
    assert_eq!(q, vec![0.0, 25.0, 50.0, 75.0, 100.0]);
}

#[test]
fn test_quantile_transform_matches_exact_scores() {
    // Given heavy-tailed, discrete and uniform features
    let mut rng = StdRng::seed_from_u64(1);
    let (n_rows, n_features, n_quantiles) = (5_000, 3, 1001);
    let x = heavy_tailed(&mut rng, n_rows, n_features);

    // When transforming with the lookup and with sklearn's exact formula
    let q = quantile::fit(&x, n_rows, n_features, n_quantiles, None, 0).unwrap();
    let fast = quantile::transform(&x, n_rows, n_features, &q, n_quantiles, false).unwrap();

    // Then the scores agree closely, and the extremes hit sklearn's clip values
    for f in 0..n_features {
        let column: Vec<f32> = (0..n_rows).map(|r| x[r * n_features + f]).collect();
        let exact = test_access::exact_scores(&column, &q[f * n_quantiles..(f + 1) * n_quantiles]);
        let mut sum = 0.0f64;
        for r in 0..n_rows {
            let diff = (fast[r * n_features + f] - exact[r]).abs();
            assert!(
                diff < 2e-2,
                "feature {f} row {r}: {} vs {}",
                fast[r * n_features + f],
                exact[r]
            );
            sum += diff as f64;
        }
        assert!(sum / (n_rows as f64) < 1e-3);
    }
    let max = fast.iter().cloned().fold(f32::MIN, f32::max);
    assert!((max - 5.199_337_6).abs() < 1e-4);
}

#[test]
fn test_quantile_transform_is_identical_on_every_simd_backend() {
    // Given quantiles of heavy-tailed, discrete and uniform features fitted on a subsample, and
    // rows with values outside the fitted range and at the knots
    let mut rng = StdRng::seed_from_u64(4);
    let (n_rows, n_features, n_quantiles) = (10_007, 3, 101);
    let mut x = heavy_tailed(&mut rng, n_rows, n_features);
    let q = quantile::fit(&x, n_rows, n_features, n_quantiles, Some(500), 0).unwrap();
    x[..n_features].copy_from_slice(&[q[0] as f32 - 1.0, 1e9, -1e9]);
    x[n_features..2 * n_features].copy_from_slice(&[q[0] as f32, q[150] as f32, q[252] as f32]);

    for mid_rank_bounds in [false, true] {
        // When transforming with every SIMD backend
        let transform = |backend| {
            quantile::transform_with_backend(
                backend,
                &x,
                n_rows,
                n_features,
                &q,
                n_quantiles,
                mid_rank_bounds,
            )
            .unwrap()
        };
        let backends = crate::simd::available_backends();
        let (scalar, others) = backends.split_first().unwrap();
        assert_eq!(scalar.name(), "scalar");
        let reference = transform(*scalar);
        for &backend in others {
            // Then the scores are bit for bit those of the scalar code
            let same = transform(backend)
                .iter()
                .zip(&reference)
                .all(|(a, b)| a.to_bits() == b.to_bits());
            assert!(
                same,
                "{}, mid_rank_bounds {mid_rank_bounds}",
                backend.name()
            );
        }
    }
}

#[test]
fn test_quantile_transform_rejects_non_finite_values_and_shape_mismatch() {
    // Given fitted quantiles
    let x: Vec<f32> = (0..1000).map(|v| v as f32).collect();
    let q = quantile::fit(&x, 1000, 1, 11, None, 0).unwrap();

    // When transforming a NaN, an infinite value and a matrix of the wrong width
    let cases = [
        quantile::transform(&[f32::NAN], 1, 1, &q, 11, false),
        quantile::transform(&[f32::INFINITY], 1, 1, &q, 11, false),
        quantile::transform(&[f32::NEG_INFINITY], 1, 1, &q, 11, true),
        quantile::transform(&[0.0, 0.0], 1, 2, &q, 11, false),
    ];

    // Then every transform fails
    for (i, transformed) in cases.iter().enumerate() {
        assert!(transformed.is_err(), "case {i}");
    }
}

#[test]
fn test_quantile_fit_rejects_invalid_input() {
    // Given a NaN value, infinite values, an empty matrix, too few quantiles and an empty subsample
    let x = [0.0, 1.0, f32::NAN, 3.0];
    let cases = [
        quantile::fit(&x, 4, 1, 3, None, 0),
        quantile::fit(&[0.0, 1.0, 2.0, f32::INFINITY], 4, 1, 3, None, 0),
        quantile::fit(&[0.0, f32::NEG_INFINITY], 2, 1, 3, None, 0),
        quantile::fit(&[], 0, 1, 3, None, 0),
        quantile::fit(&x[..2], 2, 1, 1, None, 0),
        quantile::fit(&x[..2], 2, 1, 3, Some(0), 0),
    ];

    // When / Then every fit fails
    for (i, fitted) in cases.iter().enumerate() {
        assert!(fitted.is_err(), "case {i}");
    }
}

#[test]
fn test_quantile_subsample_is_close_to_full_fit() {
    // Given many rows from a uniform distribution
    let mut rng = StdRng::seed_from_u64(2);
    let n_rows = 50_000;
    let x: Vec<f32> = (0..n_rows).map(|_| rng.random_range(0.0..1.0)).collect();

    // When fitting on all rows, on a subsample and on a "subsample" of all rows
    let full = quantile::fit(&x, n_rows, 1, 101, None, 0).unwrap();
    let sub = quantile::fit(&x, n_rows, 1, 101, Some(10_000), 0).unwrap();
    let all = quantile::fit(&x, n_rows, 1, 101, Some(n_rows), 0).unwrap();

    // Then the subsample gives different but close inner quantiles, and the subsample of all rows
    // gives the full fit
    assert_ne!(sub, full);
    for (a, b) in full[1..100].iter().zip(&sub[1..100]) {
        assert!((a - b).abs() < 0.02, "{a} vs {b}");
    }
    assert_eq!(all, full);
}

#[test]
fn test_quantile_transform_matches_sklearn() {
    // Given a heavy-tailed feature, a count feature with 40 % zeros and a uniform feature, with
    // sklearn's QuantileTransformer(n_quantiles=101, output_distribution="normal") fitted on them
    let (n_features, n_quantiles) = (sklearn::N_FEATURES, sklearn::N_QUANTILES);
    let n_rows = sklearn::X.len() / n_features;
    let fit_rows = &sklearn::X[..sklearn::N_ROWS * n_features];

    // When fitting and transforming the same rows, and rows outside the fitted range
    let q = quantile::fit(fit_rows, sklearn::N_ROWS, n_features, n_quantiles, None, 0).unwrap();
    let fast =
        quantile::transform(&sklearn::X, n_rows, n_features, &q, n_quantiles, false).unwrap();

    // Then the quantiles are sklearn's, the exact scores are sklearn's up to float32 rounding,
    // and the interpolated scores are within the interpolation error of the 101 knots
    for (rust, sklearn) in q.iter().zip(&sklearn::QUANTILES) {
        assert!(
            (rust - sklearn).abs() < 1e-12,
            "quantile {rust} vs {sklearn}"
        );
    }
    let mut sum = 0.0;
    for f in 0..n_features {
        let column: Vec<f32> = (0..n_rows)
            .map(|r| sklearn::X[r * n_features + f])
            .collect();
        let exact = test_access::exact_scores(&column, &q[f * n_quantiles..(f + 1) * n_quantiles]);
        for (r, exact) in exact.iter().enumerate() {
            let sklearn = sklearn::SCORES[r * n_features + f];
            let fast = f64::from(fast[r * n_features + f]);
            assert!(
                (f64::from(*exact) - sklearn).abs() < 1e-6,
                "row {r} feature {f}: exact {exact} vs {sklearn}"
            );
            assert!(
                (fast - sklearn).abs() < 2.5e-2,
                "row {r} feature {f}: {fast} vs {sklearn}"
            );
            sum += (fast - sklearn).abs();
        }
    }
    let mean = sum / sklearn::SCORES.len() as f64;
    assert!(mean < 1e-3, "mean deviation {mean}");
}

fn separable(rng: &mut StdRng, n_rows: usize, n_features: usize) -> (Vec<f32>, Vec<f32>) {
    let y: Vec<f32> = (0..n_rows).map(|r| (r % 2) as f32).collect();
    let x = (0..n_rows * n_features)
        .map(|i| {
            let shift = if y[i / n_features] > 0.5 && i % n_features < 4 {
                1.5
            } else {
                0.0
            };
            rng.random_range(-1.0f32..1.0) + shift
        })
        .collect();
    (x, y)
}

fn accuracy(logits: &[f32], y: &[f32]) -> f64 {
    let correct = logits
        .iter()
        .zip(y)
        .filter(|(l, y)| (**l > 0.0) == (**y > 0.5))
        .count();
    correct as f64 / y.len() as f64
}

fn config() -> TrainConfig {
    TrainConfig {
        hidden_layers: vec![32, 16],
        epochs: 3,
        batch_size: 256,
        learning_rate: 0.005,
        weight_decay: 1e-5,
        seed: 7,
        cosine_schedule: false,
        average_last_epoch: false,
    }
}

/// One fixed SIMD backend of this machine. Tests that compare two trainings bit for bit pass it
/// explicitly, so a test that changes the selected backend cannot change it between the two.
fn fixed_backend() -> &'static dyn SimdBackend {
    crate::simd::available_backends().pop().unwrap()
}

#[test]
fn test_training_gives_the_same_parameters_with_any_thread_count() {
    // Given a batch of several row units
    let mut rng = StdRng::seed_from_u64(5);
    let (n_rows, n_features) = (2048, 12);
    let (x, y) = separable(&mut rng, n_rows, n_features);
    let config = TrainConfig {
        batch_size: 1000,
        ..config()
    };

    // When training on one thread and on five threads
    let train_on = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            network::train_with_backend(
                fixed_backend(),
                &x,
                n_rows,
                n_features,
                &y,
                None,
                &config,
                None,
            )
        })
        .unwrap()
    };

    // Then the parameters are bit-identical
    assert_eq!(train_on(1), train_on(5));
}

#[test]
fn test_warm_start_continues_from_given_parameters() {
    // Given parameters from a first fit
    let mut rng = StdRng::seed_from_u64(5);
    let (n_rows, n_features) = (1024, 12);
    let (x, y) = separable(&mut rng, n_rows, n_features);
    let first = network::train(&x, n_rows, n_features, &y, &config(), None).unwrap();

    // When training again from them, with the same seed
    let second =
        network::train(&x, n_rows, n_features, &y, &config(), Some(first.clone())).unwrap();

    // Then the second fit changes the parameters of the first fit. A fresh start with the same
    // seed would repeat the first fit.
    assert_eq!(second.len(), first.len());
    assert_ne!(second, first);
}

#[test]
fn test_train_rejects_invalid_input() {
    // Given a valid problem
    let mut rng = StdRng::seed_from_u64(6);
    let (x, y) = separable(&mut rng, 64, 12);
    let train = |y: &[f32], config: TrainConfig, init: Option<Vec<f32>>| {
        network::train(&x, 64, 12, y, &config, init)
    };

    // When training with initial parameters of the wrong length, too few labels, no epochs, a
    // batch size of 0 and no hidden layers
    let cases = [
        train(&y, config(), Some(vec![0.0; 3])),
        train(&y[..63], config(), None),
        train(
            &y,
            TrainConfig {
                epochs: 0,
                ..config()
            },
            None,
        ),
        train(
            &y,
            TrainConfig {
                batch_size: 0,
                ..config()
            },
            None,
        ),
        train(
            &y,
            TrainConfig {
                hidden_layers: vec![],
                ..config()
            },
            None,
        ),
    ];

    // Then every fit fails
    for (i, trained) in cases.iter().enumerate() {
        assert!(trained.is_err(), "case {i}");
    }
}

#[test]
fn test_training_with_fewer_rows_than_a_batch() {
    // Given fewer rows than the batch size
    let mut rng = StdRng::seed_from_u64(6);
    let (x, y) = separable(&mut rng, 50, 12);

    // When training
    let params = network::train(&x, 50, 12, &y, &config(), None);

    // Then it trains on one batch of all rows
    assert!(params.is_ok(), "{params:?}");
}

#[test]
fn test_cosine_schedule_and_averaging_change_the_fit_and_still_learn() {
    // Given a separable problem and the default (constant, last parameters) fit
    let mut rng = StdRng::seed_from_u64(8);
    let (n_rows, n_features) = (4096, 12);
    let (x, y) = separable(&mut rng, n_rows, n_features);
    let plain = network::train(&x, n_rows, n_features, &y, &config(), None).unwrap();

    for (cosine_schedule, average_last_epoch) in [(true, false), (false, true), (true, true)] {
        // When training with the cosine schedule and/or the last-epoch average
        let smoothed_config = TrainConfig {
            cosine_schedule,
            average_last_epoch,
            ..config()
        };
        let params = network::train(&x, n_rows, n_features, &y, &smoothed_config, None).unwrap();
        let logits = network::predict(&x, n_rows, n_features, &[32, 16], &params).unwrap();

        // Then the parameters differ from the plain fit and the classes still separate
        assert_ne!(params, plain);
        assert!(accuracy(&logits, &y) > 0.95, "{}", accuracy(&logits, &y));
    }
}

#[test]
fn test_average_over_the_last_epoch_of_one_minibatch_is_the_last_parameters() {
    // Given two epochs of one minibatch each
    let mut rng = StdRng::seed_from_u64(9);
    let (x, y) = separable(&mut rng, 128, 12);
    let one_step_per_epoch = TrainConfig {
        epochs: 2,
        batch_size: 128,
        ..config()
    };

    // When averaging the last epoch
    let plain = network::train_with_backend(
        fixed_backend(),
        &x,
        128,
        12,
        &y,
        None,
        &one_step_per_epoch,
        None,
    )
    .unwrap();
    let averaged = network::train_with_backend(
        fixed_backend(),
        &x,
        128,
        12,
        &y,
        None,
        &TrainConfig {
            average_last_epoch: true,
            ..one_step_per_epoch
        },
        None,
    )
    .unwrap();

    // Then the mean over the last epoch is its single step, because the average does not include
    // the first epoch
    assert_eq!(plain, averaged);
}

#[test]
fn test_mid_rank_bounds_maps_ties_at_the_lowest_quantile_to_their_middle() {
    // Given a feature that is 0 in 90 % of rows, then rising values
    let n_rows = 1000;
    let x: Vec<f32> = (0..n_rows)
        .map(|r| if r < 900 { 0.0 } else { (r - 899) as f32 })
        .collect();
    let q = quantile::fit(&x, n_rows, 1, 101, None, 0).unwrap();

    // When transforming with and without mid-ranked bounds
    let clamped = quantile::transform(&x, n_rows, 1, &q, 101, false).unwrap();
    let mid = quantile::transform(&x, n_rows, 1, &q, 101, true).unwrap();

    // Then sklearn's rule clamps the zeros to the clip value, and the mid rank puts them at the
    // middle of their group (quantile 0.45, normal score about -0.13)
    assert!(clamped[0] < -5.0, "{}", clamped[0]);
    assert!(
        (mid[0] - Normal::standard().inverse_cdf(0.45) as f32).abs() < 0.02,
        "{}",
        mid[0]
    );
    // and values above the tie group are unchanged
    for r in 905..995 {
        assert!(
            (clamped[r] - mid[r]).abs() < 1e-6,
            "row {r}: {} vs {}",
            clamped[r],
            mid[r]
        );
    }
}

#[test]
fn test_mid_rank_bounds_clips_values_beyond_the_fitted_range() {
    // Given quantiles of distinct values 1..=100
    let x: Vec<f32> = (1..=100).map(|v| v as f32).collect();
    let q = quantile::fit(&x, 100, 1, 101, None, 0).unwrap();

    // When transforming values below and above the training range
    let out = quantile::transform(&[-50.0, 500.0], 2, 1, &q, 101, true).unwrap();

    // Then they map to the clip values
    assert!(out[0] < -5.0 && out[1] > 5.0, "{out:?}");
}

#[test]
fn test_mid_rank_bounds_maps_ties_at_the_highest_quantile_to_their_middle() {
    // Given a feature at its maximum 6 in the top 20 % of rows
    let n_rows = 1000;
    let x: Vec<f32> = (0..n_rows)
        .map(|r| if r >= 800 { 6.0 } else { r as f32 / 200.0 })
        .collect();
    let q = quantile::fit(&x, n_rows, 1, 101, None, 0).unwrap();

    // When transforming with mid-ranked bounds
    let mid = quantile::transform(&[6.0], 1, 1, &q, 101, true).unwrap();

    // Then the maximum maps to the middle of its group as np.interp ranks it. The group starts
    // between knots 80 and 81, and the mean of the ranks 0.81 and 1.0 is 0.905.
    assert!(
        (mid[0] - Normal::standard().inverse_cdf(0.905) as f32).abs() < 1e-4,
        "{}",
        mid[0]
    );
}

/// The rows `rows` of `x`.
fn rows_of(x: &[f32], n_features: usize, rows: &[usize]) -> Vec<f32> {
    rows.iter()
        .flat_map(|&r| x[r * n_features..(r + 1) * n_features].to_vec())
        .collect()
}

/// The logits of `score_rows` and the parameters of one network fit on `fit_rows`.
fn fit_and_predict(
    x: &[f32],
    n_features: usize,
    y: &[f32],
    fit_rows: &[usize],
    score_rows: &[usize],
    init: Option<Vec<f32>>,
) -> (Vec<f32>, Vec<f32>) {
    let y_fit: Vec<f32> = fit_rows.iter().map(|&r| y[r]).collect();
    let x_fit = rows_of(x, n_features, fit_rows);
    let params =
        network::train(&x_fit, fit_rows.len(), n_features, &y_fit, &config(), init).unwrap();
    let x_score = rows_of(x, n_features, score_rows);
    let hidden_layers = config().hidden_layers;
    let logits = network::predict(
        &x_score,
        score_rows.len(),
        n_features,
        &hidden_layers,
        &params,
    )
    .unwrap();
    (logits, params)
}

#[test]
fn test_folds_of_groups_are_even_and_do_not_depend_on_the_other_rows() {
    // Given 10,000 groups with two rows each, and a part of them in another order
    let groups: Vec<i64> = (0..20_000).map(|r| r / 2).collect();
    let part: Vec<i64> = (0..500).rev().map(|g| g * 7).collect();

    // When assigning 5 folds
    let folds = cross_fit::folds_of_groups(&groups, 5).unwrap();
    let folds_of_part = cross_fit::folds_of_groups(&part, 5).unwrap();

    // Then the rows of a group share a fold, each fold has about a fifth of the groups, and a
    // group has the same fold in both calls
    assert!(folds.chunks(2).all(|rows| rows[0] == rows[1]));
    for fold in 0..5 {
        let n_groups = folds.iter().filter(|&&f| f == fold).count() / 2;
        assert!((1_850..=2_150).contains(&n_groups), "{n_groups} groups");
    }
    for (&group, &fold) in part.iter().zip(&folds_of_part) {
        assert_eq!(fold, folds[2 * group as usize]);
    }
    assert!(cross_fit::folds_of_groups(&groups, 0).is_err());
}

#[test]
fn test_cross_fit_matches_a_fit_per_fold_on_the_other_folds() {
    // Given a separable problem in 3 folds, a fit mask without every fourth pair of rows, and
    // the parameters of an earlier cross-fit
    let mut rng = StdRng::seed_from_u64(10);
    let (n_rows, n_features, n_folds) = (600, 12, 3);
    let (x, y) = separable(&mut rng, n_rows, n_features);
    let folds: Vec<usize> = (0..n_rows).map(|r| (r / 2) % n_folds).collect();
    let fit_mask: Vec<bool> = (0..n_rows).map(|r| (r / 2) % 4 != 0).collect();
    let cross_fit = |init: Option<&[f32]>| {
        cross_fit::cross_fit(
            &x,
            n_features,
            &y,
            None,
            &folds,
            n_folds,
            &fit_mask,
            &config(),
            init,
        )
        .unwrap()
    };
    let (_, first_params) = cross_fit(None);
    let n_params = first_params.len() / n_folds;

    for init in [None, Some(first_params.as_slice())] {
        // When cross-fitting from random weights and from these parameters
        let (logits, params) = cross_fit(init);

        // Then each fold has the logits and the parameters of a network fit without the fold
        for fold in 0..n_folds {
            let fit_rows: Vec<usize> = (0..n_rows)
                .filter(|&r| folds[r] != fold && fit_mask[r])
                .collect();
            let score_rows: Vec<usize> = (0..n_rows).filter(|&r| folds[r] == fold).collect();
            let of_fold = fold * n_params..(fold + 1) * n_params;
            let (expected, expected_params) = fit_and_predict(
                &x,
                n_features,
                &y,
                &fit_rows,
                &score_rows,
                init.map(|p| p[of_fold.clone()].to_vec()),
            );
            let of_rows: Vec<f32> = score_rows.iter().map(|&r| logits[r]).collect();
            assert_eq!(of_rows, expected, "fold {fold}");
            assert_eq!(params[of_fold], expected_params, "fold {fold}");
        }
    }
}

#[test]
fn test_cross_fit_with_one_fold_fits_and_scores_all_rows() {
    // Given more rows than one score chunk, of which the first 512 are fit on
    let mut rng = StdRng::seed_from_u64(13);
    let (n_rows, n_features) = (70_000, 4);
    let (x, y) = separable(&mut rng, n_rows, n_features);
    let fit_mask: Vec<bool> = (0..n_rows).map(|r| r < 512).collect();

    // When cross-fitting in one fold
    let (logits, params) = cross_fit::cross_fit(
        &x,
        n_features,
        &y,
        None,
        &vec![0; n_rows],
        1,
        &fit_mask,
        &config(),
        None,
    )
    .unwrap();

    // Then all rows have the logits of one network, also the rows it was fit on
    let all_rows: Vec<usize> = (0..n_rows).collect();
    let expected = fit_and_predict(&x, n_features, &y, &all_rows[..512], &all_rows, None);
    assert_eq!((logits, params), expected);
}

#[test]
fn test_cross_fit_rejects_invalid_input() {
    // Given 8 rows in 2 folds
    let mut rng = StdRng::seed_from_u64(14);
    let (n_rows, n_features) = (8, 12);
    let (x, y) = separable(&mut rng, n_rows, n_features);
    let folds = [0, 0, 0, 0, 1, 1, 1, 1];
    let all = [true; 8];
    let cross_fit = |y: &[f32], folds: &[usize], mask: &[bool], init: Option<&[f32]>| {
        cross_fit::cross_fit(&x, n_features, y, None, folds, 2, mask, &config(), init)
    };
    assert!(cross_fit(&y, &folds, &all, None).is_ok());

    // When a fold has no rows, a fold has only targets to fit on, a fold does not exist, the labels or the mask miss a row, or the initial parameters have the wrong size
    let only_targets_in_fold_1 = [true, true, true, true, true, false, true, false];
    let cases = [
        cross_fit(&y, &[0; 8], &all, None),
        cross_fit(&y, &folds, &only_targets_in_fold_1, None),
        cross_fit(&y, &[0, 0, 0, 0, 1, 1, 1, 2], &all, None),
        cross_fit(&y[1..], &folds, &all, None),
        cross_fit(&y, &folds, &all[1..], None),
        cross_fit(&y, &folds, &all, Some(&[0.0; 3])),
    ];

    // Then every cross-fit fails
    for (i, result) in cases.iter().enumerate() {
        assert!(result.is_err(), "case {i}");
    }
}

#[test]
fn test_cross_fit_adds_the_network_to_the_offset() {
    // Given a separable problem in two folds and an offset for each row
    let mut rng = StdRng::seed_from_u64(15);
    let (n_rows, n_features, n_folds) = (2_000, 6, 2);
    let (x, y) = separable(&mut rng, n_rows, n_features);
    let folds: Vec<usize> = (0..n_rows).map(|r| (r / 2) % n_folds).collect();
    let offset: Vec<f32> = (0..n_rows).map(|_| rng.random_range(-3.0..3.0)).collect();
    let fit = |offset: Option<&[f32]>| {
        let fit_mask = vec![true; n_rows];
        let config = config();
        cross_fit::cross_fit(
            &x, n_features, &y, offset, &folds, n_folds, &fit_mask, &config, None,
        )
    };

    // When fitting with it
    let (logits, params) = fit(Some(&offset)).unwrap();

    // Then a logit is the offset plus the output of the network of the fold
    let hidden_layers = config().hidden_layers;
    for (fold, params) in params.chunks(params.len() / n_folds).enumerate() {
        let output = network::predict(&x, n_rows, n_features, &hidden_layers, params).unwrap();
        for r in (0..n_rows).filter(|&r| folds[r] == fold) {
            assert!((logits[r] - offset[r] - output[r]).abs() < 1e-5, "row {r}");
        }
    }
    // and the training takes the offset into account
    assert_ne!(params, fit(None).unwrap().1);
    // and an offset that misses a row is an error
    assert!(fit(Some(&offset[1..])).is_err());
}

#[test]
fn test_zero_output_params_give_the_output_zero() {
    let mut rng = StdRng::seed_from_u64(16);
    let (x, _) = separable(&mut rng, 100, 5);

    let params = network::zero_output_params(5, &[8, 4], 3).unwrap();

    let logits = network::predict(&x, 100, 5, &[8, 4], &params).unwrap();
    assert_eq!(logits, vec![0.0; 100]);
    assert!(params.iter().filter(|&&w| w != 0.0).count() > 50);
}

/// Share of the pairs of a decoy and a target in which the decoy has the higher logit.
fn auc(logits: &[f32], is_decoy: &[bool]) -> f64 {
    let of = |label: bool| (logits.iter().zip(is_decoy)).filter(move |(_, &d)| d == label);
    let (mut wins, mut pairs) = (0, 0);
    for (decoy, _) in of(true) {
        for (target, _) in of(false) {
            wins += usize::from(decoy > target);
            pairs += 1;
        }
    }
    wins as f64 / pairs as f64
}

/// Labels, the logit of an earlier classifier, and a feature matrix with this logit and a value that is `informative`.
fn earlier_score(n_rows: usize, informative: bool) -> (Vec<bool>, Vec<f32>, Vec<f32>) {
    let mut rng = StdRng::seed_from_u64(17);
    let is_decoy: Vec<bool> = (0..n_rows).map(|r| r % 2 == 1).collect();
    let mut noisy = |r: usize, shift: f32| {
        let label = if is_decoy[r] { shift } else { -shift };
        rng.random_range(-2.0f32..2.0) + label
    };
    let logit: Vec<f32> = (0..n_rows).map(|r| noisy(r, 0.5)).collect();
    let shift = if informative { 0.5 } else { 0.0 };
    let x = (0..n_rows)
        .flat_map(|r| [logit[r], noisy(r, shift)])
        .collect();
    (is_decoy, logit, x)
}

#[test]
fn test_score_correction_uses_the_features_that_tell_more() {
    let n_rows = 6_000;
    let groups: Vec<i64> = (0..n_rows as i64).map(|r| r / 2).collect();
    for informative in [true, false] {
        // Given an earlier score, and a feature with or without further information
        let (is_decoy, logit, x) = earlier_score(n_rows, informative);

        // When correcting the score
        let corrected = score_correction::correct(&logit, &x, &is_decoy, &groups, 0).unwrap();

        // Then it separates better, or as well as before
        let gain = auc(&corrected, &is_decoy) - auc(&logit, &is_decoy);
        if informative {
            assert!(gain > 0.05, "{gain}");
        } else {
            assert!(gain.abs() < 0.01, "{gain}");
        }
    }
}

#[test]
fn test_score_correction_leaves_a_score_with_few_rows() {
    let (is_decoy, logit, x) = earlier_score(100, true);
    let groups: Vec<i64> = (0..100).collect();

    let corrected = score_correction::correct(&logit, &x, &is_decoy, &groups, 0).unwrap();

    assert_eq!(corrected, logit);
}

#[test]
fn test_q_values_are_the_lowest_fdr_at_which_a_psm_is_accepted() {
    // Given target, decoy, target, target, decoy: the FDR is 0, 1, 1 / 2, 1 / 3 and 2 / 3
    let q_values = q_values::q_values([false, true, false, false, true]);

    assert_eq!(q_values, [0.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 2.0 / 3.0]);
    assert!(q_values::q_values([]).is_empty());
    assert_eq!(q_values::q_values([true, false]), [1.0, 1.0]);
}
