use super::cross_fit::{self, QuantileConfig};
use super::network::{self, TrainConfig};
use super::quantile::{self, test_access};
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
            network::train_with_backend(fixed_backend(), &x, n_rows, n_features, &y, &config, None)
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
    let plain =
        network::train_with_backend(fixed_backend(), &x, 128, 12, &y, &one_step_per_epoch, None)
            .unwrap();
    let averaged = network::train_with_backend(
        fixed_backend(),
        &x,
        128,
        12,
        &y,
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

/// The fold of each of the groups `0..n_groups`, with `rows_per_group` rows per group.
fn folds_of_groups(n_groups: i64, rows_per_group: usize, n_folds: usize) -> Vec<usize> {
    let groups: Vec<i64> = (0..n_groups)
        .flat_map(|g| std::iter::repeat_n(g, rows_per_group))
        .collect();
    cross_fit::assign_folds(&groups, n_folds, 3).unwrap()
}

/// The logits of `score_rows` from the quantiles and the network fit on `fit_rows`, through the
/// functions behind `fdr_quantile_fit`, `fdr_quantile_transform`, `fdr_mlp_fit` and
/// `fdr_mlp_predict`.
fn fit_and_predict(
    x: &[f32],
    n_features: usize,
    y: &[f32],
    fit_rows: &[usize],
    score_rows: &[usize],
    quantiles: &QuantileConfig,
    config: &TrainConfig,
) -> Vec<f32> {
    let gather = |rows: &[usize]| -> Vec<f32> {
        rows.iter()
            .flat_map(|&r| x[r * n_features..(r + 1) * n_features].to_vec())
            .collect()
    };
    let (n_fit, n_quantiles) = (fit_rows.len(), quantiles.n_quantiles);
    let x_fit = gather(fit_rows);
    let y_fit: Vec<f32> = fit_rows.iter().map(|&r| y[r]).collect();
    let q = quantile::fit(&x_fit, n_fit, n_features, n_quantiles, None, config.seed).unwrap();
    let transform = |x: &[f32]| {
        quantile::transform_with_backend(
            fixed_backend(),
            x,
            x.len() / n_features,
            n_features,
            &q,
            n_quantiles,
            quantiles.mid_rank_bounds,
        )
        .unwrap()
    };
    let x_fit = transform(&x_fit);
    let params = network::train_with_backend(
        fixed_backend(),
        &x_fit,
        n_fit,
        n_features,
        &y_fit,
        config,
        None,
    )
    .unwrap();
    network::predict_with_backend(
        fixed_backend(),
        &transform(&gather(score_rows)),
        score_rows.len(),
        n_features,
        &config.hidden_layers,
        &params,
    )
    .unwrap()
}

#[test]
fn test_assign_folds_keeps_groups_together_and_spreads_them_evenly() {
    // Given 7 groups with 1 to 3 rows each, in mixed row order
    let groups: Vec<i64> = vec![40, -7, 12, 40, 3, 99, 12, 40, 5, 3, 21, -7];

    // When assigning 3 folds
    let folds = cross_fit::assign_folds(&groups, 3, 1).unwrap();

    // Then the rows of a group share a fold, and the folds hold 3, 2 and 2 groups
    let mut fold_of_group = std::collections::BTreeMap::new();
    for (group, &fold) in groups.iter().zip(&folds) {
        assert_eq!(*fold_of_group.entry(group).or_insert(fold), fold);
    }
    let mut groups_per_fold = [0; 3];
    for &fold in fold_of_group.values() {
        groups_per_fold[fold] += 1;
    }
    groups_per_fold.sort_unstable();
    assert_eq!(groups_per_fold, [2, 2, 3]);
}

#[test]
fn test_assign_folds_depends_on_the_groups_and_the_seed_only() {
    // Given 30 groups, once with one row each and once with two rows each in reverse order
    let groups: Vec<i64> = (0..30).collect();
    let doubled_reversed: Vec<i64> = (0..30).rev().flat_map(|g| [g, g]).collect();

    // When assigning folds with the same seed and with another seed
    let folds = cross_fit::assign_folds(&groups, 3, 1).unwrap();
    let folds_doubled_reversed = cross_fit::assign_folds(&doubled_reversed, 3, 1).unwrap();
    let folds_other_seed = cross_fit::assign_folds(&groups, 3, 2).unwrap();

    // Then a group keeps its fold with the same seed, and the other seed gives other folds
    for (row, &group) in doubled_reversed.iter().enumerate() {
        assert_eq!(folds_doubled_reversed[row], folds[group as usize]);
    }
    assert_ne!(folds, folds_other_seed);
}

#[test]
fn test_assign_folds_rejects_one_fold_and_fewer_groups_than_folds() {
    // Given rows of 2 groups
    let groups: Vec<i64> = vec![1, 1, 2];

    // When asking for 1 fold and for 3 folds, then both fail
    assert!(cross_fit::assign_folds(&groups, 1, 0).is_err());
    assert!(cross_fit::assign_folds(&groups, 3, 0).is_err());
}

#[test]
fn test_cross_fit_matches_a_fit_per_fold_on_the_other_folds() {
    // Given a separable problem in 3 folds of groups of two rows
    let mut rng = StdRng::seed_from_u64(10);
    let (n_rows, n_features, n_folds) = (600, 12, 3);
    let (x, y) = separable(&mut rng, n_rows, n_features);
    let folds = folds_of_groups(n_rows as i64 / 2, 2, n_folds);
    let quantiles = QuantileConfig {
        n_quantiles: 21,
        mid_rank_bounds: true,
    };
    let config = TrainConfig {
        epochs: 10,
        batch_size: 32,
        ..config()
    };
    let rows_where = |keep: &dyn Fn(usize, usize) -> bool| -> Vec<usize> {
        (0..n_rows).filter(|&r| keep(r, folds[r])).collect()
    };
    // all rows of the other folds, or only every second pair of them (a pair has both labels)
    let all_rows: Vec<Vec<usize>> = (0..n_folds)
        .map(|fold| rows_where(&|_, f| f != fold))
        .collect();
    let half_of_rows: Vec<Vec<usize>> = (0..n_folds)
        .map(|fold| rows_where(&|r, f| f != fold && r % 4 < 2))
        .collect();

    for (fit_rows, expected_fit_rows) in [(None, &all_rows), (Some(&half_of_rows), &half_of_rows)] {
        // When cross-fitting
        let logits = cross_fit::cross_fit_with_backend(
            fixed_backend(),
            &x,
            n_features,
            &y,
            &folds,
            fit_rows.map(Vec::as_slice),
            Some(&quantiles),
            &config,
        )
        .unwrap();

        // Then the rows of each fold have bit for bit the logits of quantiles and a network that
        // were fit on the fit rows of the fold alone
        for (fold, fit_rows) in expected_fit_rows.iter().enumerate() {
            let score_rows = rows_where(&|_, f| f == fold);
            let expected = fit_and_predict(
                &x,
                n_features,
                &y,
                fit_rows,
                &score_rows,
                &quantiles,
                &config,
            );
            let cross_fitted: Vec<f32> = score_rows.iter().map(|&r| logits[r]).collect();
            assert_eq!(cross_fitted, expected, "fold {fold}");
        }
        assert!(accuracy(&logits, &y) > 0.95, "{}", accuracy(&logits, &y));
    }
}

#[test]
fn test_cross_fit_without_quantiles_trains_on_the_raw_features() {
    // Given a separable problem in 2 folds
    let mut rng = StdRng::seed_from_u64(11);
    let (n_rows, n_features) = (512, 12);
    let (x, y) = separable(&mut rng, n_rows, n_features);
    let folds = folds_of_groups(n_rows as i64, 1, 2);

    // When cross-fitting without a quantile transform
    let logits = cross_fit::cross_fit_with_backend(
        fixed_backend(),
        &x,
        n_features,
        &y,
        &folds,
        None,
        None,
        &config(),
    )
    .unwrap();

    // Then the rows of fold 0 have the logits of a network trained on the raw rows of fold 1
    let rows_of =
        |fold: usize| -> Vec<usize> { (0..n_rows).filter(|&r| folds[r] == fold).collect() };
    let gather = |rows: &[usize]| -> Vec<f32> {
        rows.iter()
            .flat_map(|&r| x[r * n_features..(r + 1) * n_features].to_vec())
            .collect()
    };
    let (score_rows, fit_rows) = (rows_of(0), rows_of(1));
    let y_fit: Vec<f32> = fit_rows.iter().map(|&r| y[r]).collect();
    let params = network::train_with_backend(
        fixed_backend(),
        &gather(&fit_rows),
        fit_rows.len(),
        n_features,
        &y_fit,
        &config(),
        None,
    )
    .unwrap();
    let expected = network::predict_with_backend(
        fixed_backend(),
        &gather(&score_rows),
        score_rows.len(),
        n_features,
        &[32, 16],
        &params,
    )
    .unwrap();
    let cross_fitted: Vec<f32> = score_rows.iter().map(|&r| logits[r]).collect();
    assert_eq!(cross_fitted, expected);
}

#[test]
fn test_cross_fit_gives_the_same_logits_with_any_thread_count() {
    // Given a separable problem in 3 folds, with batches of several row units
    let mut rng = StdRng::seed_from_u64(12);
    let (n_rows, n_features) = (3072, 12);
    let (x, y) = separable(&mut rng, n_rows, n_features);
    let folds = folds_of_groups(n_rows as i64 / 2, 2, 3);
    let quantiles = QuantileConfig {
        n_quantiles: 21,
        mid_rank_bounds: true,
    };
    let config = TrainConfig {
        batch_size: 1000,
        ..config()
    };

    // When cross-fitting on one thread and on five threads
    let cross_fit_on = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            cross_fit::cross_fit_with_backend(
                fixed_backend(),
                &x,
                n_features,
                &y,
                &folds,
                None,
                Some(&quantiles),
                &config,
            )
        })
        .unwrap()
    };

    // Then the logits are bit-identical
    assert_eq!(cross_fit_on(1), cross_fit_on(5));
}

#[test]
fn test_cross_fit_scores_a_fold_in_several_chunks() {
    // Given a fold of more rows than one score chunk, and few fit rows
    let mut rng = StdRng::seed_from_u64(13);
    let (n_rows, n_features, n_fit) = (140_000, 4, 512);
    let (x, y) = separable(&mut rng, n_rows, n_features);
    let folds: Vec<usize> = (0..n_rows).map(|r| r % 2).collect();
    let fit_rows: Vec<Vec<usize>> = (0..2)
        .map(|fold| (0..n_fit).map(|i| 2 * i + 1 - fold).collect())
        .collect();
    let quantiles = QuantileConfig {
        n_quantiles: 11,
        mid_rank_bounds: true,
    };
    let config = TrainConfig {
        hidden_layers: vec![4],
        epochs: 1,
        ..config()
    };

    // When cross-fitting
    let logits = cross_fit::cross_fit_with_backend(
        fixed_backend(),
        &x,
        n_features,
        &y,
        &folds,
        Some(&fit_rows),
        Some(&quantiles),
        &config,
    )
    .unwrap();

    // Then the logits are those of scoring each fold at once
    for (fold, fit_rows) in fit_rows.iter().enumerate() {
        let score_rows: Vec<usize> = (0..n_rows).filter(|&r| folds[r] == fold).collect();
        let expected = fit_and_predict(
            &x,
            n_features,
            &y,
            fit_rows,
            &score_rows,
            &quantiles,
            &config,
        );
        let cross_fitted: Vec<f32> = score_rows.iter().map(|&r| logits[r]).collect();
        assert_eq!(cross_fitted, expected, "fold {fold}");
    }
}

#[test]
fn test_cross_fit_rejects_invalid_input() {
    // Given 8 rows in 2 folds
    let mut rng = StdRng::seed_from_u64(14);
    let (n_rows, n_features) = (8, 12);
    let (x, y) = separable(&mut rng, n_rows, n_features);
    let folds = [0, 0, 0, 0, 1, 1, 1, 1];
    let cross_fit = |y: &[f32], folds: &[usize], fit_rows: Option<&[Vec<usize>]>| {
        cross_fit::cross_fit(&x, n_features, y, folds, fit_rows, None, &config())
    };

    // When a fold is fit on one of its own rows, a fit row does not exist, a fold has no fit
    // rows, the fit rows miss a fold, all rows are in one fold or the labels miss a row
    let cases = [
        cross_fit(&y, &folds, Some(&[vec![4, 5, 0], vec![0, 1]])),
        cross_fit(&y, &folds, Some(&[vec![4, 8], vec![0, 1]])),
        cross_fit(&y, &folds, Some(&[vec![4, 5], vec![]])),
        cross_fit(&y, &folds, Some(&[vec![4, 5]])),
        cross_fit(&y, &[0; 8], None),
        cross_fit(&y[1..], &folds, None),
    ];

    // Then every cross-fit fails
    for (i, logits) in cases.iter().enumerate() {
        assert!(logits.is_err(), "case {i}");
    }
}
