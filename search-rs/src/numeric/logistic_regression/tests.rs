use super::*;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

/// Examples of a regression with the log odds `intercept + coefficients * features`, features uniform in
/// [-2, 2].
fn examples_of<const N: usize>(
    coefficients: [f64; N],
    intercept: f64,
    num_examples: usize,
) -> (Vec<[f64; N]>, Vec<bool>) {
    let mut rng = StdRng::seed_from_u64(1);
    (0..num_examples)
        .map(|_| {
            let features: [f64; N] = std::array::from_fn(|_| rng.random_range(-2.0..2.0));
            let log_odds: f64 = intercept
                + coefficients
                    .iter()
                    .zip(&features)
                    .map(|(c, x)| c * x)
                    .sum::<f64>();
            let is_positive = rng.random_bool(1.0 / (1.0 + (-log_odds).exp()));
            (features, is_positive)
        })
        .unzip()
}

#[test]
fn test_fit_recovers_the_coefficients_of_the_examples() {
    // Given: examples of a known regression with classes of equal size
    let coefficients = [1.5, -0.7];
    let (features, is_positive) = examples_of(coefficients, 0.0, 50_000);

    // When
    let model = LogisticRegression::fit(features, &is_positive);

    // Then
    for (fitted, expected) in model.coefficients.iter().zip(coefficients) {
        assert!((fitted - expected).abs() < 0.05);
    }
    assert!(model.intercept.abs() < 0.05);
}

#[test]
fn test_fit_weighs_both_classes_the_same() {
    // Given: examples of a regression whose intercept makes the positive class about 7 times smaller
    let (features, is_positive) = examples_of([1.5], -2.5, 50_000);
    let num_positive = is_positive.iter().filter(|&&p| p).count();
    assert!(num_positive * 5 < is_positive.len());

    // When
    let model = LogisticRegression::fit(features, &is_positive);

    // Then: the coefficient is that of the examples. The intercept is the one of classes of equal size:
    // higher by the log of the class size ratio.
    let size_ratio = (is_positive.len() - num_positive) as f64 / num_positive as f64;
    assert!((model.coefficients[0] - 1.5).abs() < 0.05);
    assert!((model.intercept - (-2.5 + size_ratio.ln())).abs() < 0.1);
}

#[test]
fn test_log_odds_do_not_depend_on_the_unit_of_a_feature() {
    // Given: the same examples with the second feature in another unit
    let (features, is_positive) = examples_of([1.0, -1.0], 0.3, 5_000);
    let rescaled: Vec<[f64; 2]> = features
        .iter()
        .map(|&[first, second]| [first, 1000.0 * second + 50.0])
        .collect();

    // When
    let model = LogisticRegression::fit(features.clone(), &is_positive);
    let rescaled_model = LogisticRegression::fit(rescaled.clone(), &is_positive);

    // Then
    for (row, rescaled_row) in features.iter().zip(&rescaled) {
        assert!((model.log_odds(row) - rescaled_model.log_odds(rescaled_row)).abs() < 1e-6);
    }
}

#[test]
fn test_fit_of_separable_classes_is_finite_and_ranks_them() {
    // Given: every positive example is above every negative example, and a second feature is constant
    let features: Vec<[f64; 2]> = (0..200).map(|i| [i as f64, 3.0]).collect();
    let is_positive: Vec<bool> = (0..200).map(|i| i >= 150).collect();

    // When
    let model = LogisticRegression::fit(features.clone(), &is_positive);

    // Then
    let log_odds: Vec<f64> = features.iter().map(|row| model.log_odds(row)).collect();
    assert!(log_odds.iter().all(|value| value.is_finite()));
    assert!(log_odds.windows(2).all(|pair| pair[0] < pair[1]));
}
