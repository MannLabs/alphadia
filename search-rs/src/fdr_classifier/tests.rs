use super::network::{self, TrainConfig};
use super::quantile::{self, test_access};
use super::sklearn_fixture as sklearn;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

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
    let fast = quantile::transform(&x, n_rows, n_features, &q, n_quantiles).unwrap();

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
#[serial_test::serial]
fn test_quantile_transform_is_identical_on_every_simd_backend() {
    // Given quantiles of heavy-tailed, discrete and uniform features fitted on a subsample, and
    // rows with values outside the fitted range and at the knots
    let mut rng = StdRng::seed_from_u64(4);
    let (n_rows, n_features, n_quantiles) = (10_007, 3, 101);
    let mut x = heavy_tailed(&mut rng, n_rows, n_features);
    let q = quantile::fit(&x, n_rows, n_features, n_quantiles, Some(500), 0).unwrap();
    x[..n_features].copy_from_slice(&[q[0] as f32 - 1.0, 1e9, -1e9]);
    x[n_features..2 * n_features].copy_from_slice(&[q[0] as f32, q[150] as f32, q[252] as f32]);

    // When transforming with every SIMD backend
    let transform = |backend: &str| {
        crate::simd::set_backend(backend).ok()?;
        quantile::transform(&x, n_rows, n_features, &q, n_quantiles).ok()
    };
    let reference = transform("scalar").unwrap();
    for backend in ["avx2", "avx512", "neon"] {
        // Then the scores are bit for bit those of the scalar code
        if let Some(scores) = transform(backend) {
            let same = scores
                .iter()
                .zip(&reference)
                .all(|(a, b)| a.to_bits() == b.to_bits());
            assert!(same, "{backend}");
        }
    }
    crate::simd::clear_backend();
}

#[test]
fn test_quantile_transform_rejects_non_finite_values_and_shape_mismatch() {
    // Given fitted quantiles
    let x: Vec<f32> = (0..1000).map(|v| v as f32).collect();
    let q = quantile::fit(&x, 1000, 1, 11, None, 0).unwrap();

    // When transforming a NaN, an infinite value and a matrix of the wrong width
    let cases = [
        quantile::transform(&[f32::NAN], 1, 1, &q, 11),
        quantile::transform(&[f32::INFINITY], 1, 1, &q, 11),
        quantile::transform(&[f32::NEG_INFINITY], 1, 1, &q, 11),
        quantile::transform(&[0.0, 0.0], 1, 2, &q, 11),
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
    let fast = quantile::transform(&sklearn::X, n_rows, n_features, &q, n_quantiles).unwrap();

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
    }
}

/// Runs `check` once with every SIMD backend this machine supports selected.
fn for_each_backend(mut check: impl FnMut(&str)) {
    for name in ["scalar", "neon", "avx2", "avx512"] {
        if crate::simd::set_backend(name).is_ok() {
            check(name);
        }
    }
    crate::simd::clear_backend();
}

#[test]
#[serial_test::serial]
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
        pool.install(|| network::train(&x, n_rows, n_features, &y, &config, None))
            .unwrap()
    };

    // Then the parameters are bit-identical
    assert_eq!(train_on(1), train_on(5));
}

#[test]
#[serial_test::serial]
fn test_network_learns_a_separable_problem_on_every_backend() {
    // Given two classes shifted apart in four features
    let mut rng = StdRng::seed_from_u64(3);
    let (n_rows, n_features) = (4096, 12);
    let (x, y) = separable(&mut rng, n_rows, n_features);

    for_each_backend(|backend| {
        // When training and predicting
        let params = network::train(&x, n_rows, n_features, &y, &config(), None).unwrap();
        let logits = network::predict(&x, n_rows, n_features, &[32, 16], &params).unwrap();

        // Then nearly every row is classified correctly
        let accuracy = accuracy(&logits, &y);
        assert!(accuracy > 0.95, "{backend}: accuracy {accuracy}");
    });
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
