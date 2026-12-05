//! Logistic regression of two classes of equal weight, fitted by Newton's method.

/// Strength of the L2 penalty on the coefficients of the standardised features. It keeps the coefficients finite
/// when the classes are separable, and is small next to the summed weight of the examples.
const L2_PENALTY: f64 = 1.0;
const MAX_NEWTON_STEPS: usize = 100;
/// The fit has converged when a Newton step lowers the loss by less than this share of the loss.
const RELATIVE_LOSS_TOLERANCE: f64 = 1e-10;
/// A Newton step that does not lower the loss is halved at most this often.
const MAX_STEP_HALVINGS: usize = 30;

/// A logistic regression on `N` features.
pub struct LogisticRegression<const N: usize> {
    coefficients: [f64; N],
    intercept: f64,
}

impl<const N: usize> LogisticRegression<N> {
    /// Fits the regression that separates the positive examples from the negative ones.
    ///
    /// `features[i]` and `is_positive[i]` are one example. The two classes get the same summed weight, whatever
    /// their sizes are. The features are standardised for the fit, so their units do not matter.
    pub fn fit(mut features: Vec<[f64; N]>, is_positive: &[bool]) -> Self {
        let (mean, scale) = standardise(&mut features);
        let example_weights = balanced_weights(is_positive);
        let loss_at = |parameters: &[f64]| {
            LossWithDerivatives::new(&features, is_positive, &example_weights, parameters)
        };

        // The parameters are the coefficients of the standardised features, then the intercept.
        let mut parameters = vec![0.0; N + 1];
        let mut loss = loss_at(&parameters);
        for _ in 0..MAX_NEWTON_STEPS {
            let newton_step = solve_positive_definite(&loss.hessian, &loss.gradient);
            // A full Newton step can overshoot when the classes are almost separable. A shorter step in the same
            // direction then lowers the loss.
            let lower = (0..MAX_STEP_HALVINGS).find_map(|halvings| {
                let step_size = 0.5f64.powi(halvings as i32);
                let stepped: Vec<f64> = parameters
                    .iter()
                    .zip(&newton_step)
                    .map(|(parameter, step)| parameter - step_size * step)
                    .collect();
                let stepped_loss = loss_at(&stepped);
                (stepped_loss.value < loss.value).then_some((stepped, stepped_loss))
            });
            let Some((stepped, stepped_loss)) = lower else {
                break;
            };
            let has_converged =
                loss.value - stepped_loss.value < RELATIVE_LOSS_TOLERANCE * loss.value;
            (parameters, loss) = (stepped, stepped_loss);
            if has_converged {
                break;
            }
        }

        let mut coefficients = [0.0; N];
        let mut intercept = parameters[N];
        for feature in 0..N {
            coefficients[feature] = parameters[feature] / scale[feature];
            intercept -= coefficients[feature] * mean[feature];
        }
        Self {
            coefficients,
            intercept,
        }
    }

    /// The log odds that an example with `features` is positive, for classes of equal size.
    pub fn log_odds(&self, features: &[f64; N]) -> f64 {
        self.intercept
            + self
                .coefficients
                .iter()
                .zip(features)
                .map(|(coefficient, value)| coefficient * value)
                .sum::<f64>()
    }
}

/// Standardises each feature to mean 0 and standard deviation 1 and returns the mean and the standard deviation
/// that it had. A constant feature is only centred, and its returned standard deviation is 1.
fn standardise<const N: usize>(features: &mut [[f64; N]]) -> ([f64; N], [f64; N]) {
    let num_examples = features.len() as f64;
    let mut mean = [0.0; N];
    let mut scale = [0.0; N];
    for feature in 0..N {
        mean[feature] = features.iter().map(|row| row[feature]).sum::<f64>() / num_examples;
        let variance = features
            .iter()
            .map(|row| (row[feature] - mean[feature]).powi(2))
            .sum::<f64>()
            / num_examples;
        scale[feature] = if variance > 0.0 { variance.sqrt() } else { 1.0 };
        for row in features.iter_mut() {
            row[feature] = (row[feature] - mean[feature]) / scale[feature];
        }
    }
    (mean, scale)
}

/// The weight of each example, such that each class has half of the summed weight and the summed weight is the
/// number of examples.
fn balanced_weights(is_positive: &[bool]) -> Vec<f64> {
    let num_positive = is_positive.iter().filter(|&&positive| positive).count();
    let half = is_positive.len() as f64 / 2.0;
    let positive_weight = half / num_positive as f64;
    let negative_weight = half / (is_positive.len() - num_positive) as f64;
    is_positive
        .iter()
        .map(|&positive| {
            if positive {
                positive_weight
            } else {
                negative_weight
            }
        })
        .collect()
}

/// The penalised loss of the regression at given parameters, with its first and second derivatives.
struct LossWithDerivatives {
    /// weighted log loss of the examples plus the L2 penalty of the coefficients
    value: f64,
    /// derivative of `value` by each parameter
    gradient: Vec<f64>,
    /// second derivatives of `value`, row-major
    hessian: Vec<f64>,
}

impl LossWithDerivatives {
    fn new<const N: usize>(
        features: &[[f64; N]],
        is_positive: &[bool],
        example_weights: &[f64],
        parameters: &[f64],
    ) -> Self {
        let num_parameters = N + 1;
        let mut value = 0.0;
        let mut gradient = vec![0.0; num_parameters];
        let mut hessian = vec![0.0; num_parameters * num_parameters];
        // The intercept multiplies a constant 1.
        let mut inputs = vec![1.0; num_parameters];
        for ((row, &positive), &weight) in features.iter().zip(is_positive).zip(example_weights) {
            inputs[..N].copy_from_slice(row);
            let log_odds: f64 = inputs.iter().zip(parameters).map(|(x, p)| x * p).sum();
            let probability = 1.0 / (1.0 + (-log_odds).exp());
            value += weight * softplus(if positive { -log_odds } else { log_odds });
            let residual = weight * (probability - positive as u8 as f64);
            let curvature = weight * probability * (1.0 - probability);
            for i in 0..num_parameters {
                gradient[i] += residual * inputs[i];
                // only the lower triangle, mirrored below
                for j in 0..=i {
                    hessian[i * num_parameters + j] += curvature * inputs[i] * inputs[j];
                }
            }
        }
        for i in 0..N {
            value += 0.5 * L2_PENALTY * parameters[i].powi(2);
            gradient[i] += L2_PENALTY * parameters[i];
            hessian[i * num_parameters + i] += L2_PENALTY;
        }
        for i in 0..num_parameters {
            for j in 0..i {
                hessian[j * num_parameters + i] = hessian[i * num_parameters + j];
            }
        }
        Self {
            value,
            gradient,
            hessian,
        }
    }
}

/// ln(1 + exp(x)) without overflow for large x
fn softplus(x: f64) -> f64 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

/// Solves `matrix * x = right_hand_side` for a symmetric positive definite `matrix` (row-major) by its Cholesky
/// decomposition.
fn solve_positive_definite(matrix: &[f64], right_hand_side: &[f64]) -> Vec<f64> {
    let size = right_hand_side.len();
    // lower[i * size + j]: the lower triangular factor L of matrix = L * L^T
    let mut lower = vec![0.0; size * size];
    for i in 0..size {
        for j in 0..=i {
            let explained: f64 = (0..j)
                .map(|k| lower[i * size + k] * lower[j * size + k])
                .sum();
            let rest = matrix[i * size + j] - explained;
            lower[i * size + j] = if i == j {
                rest.sqrt()
            } else {
                rest / lower[j * size + j]
            };
        }
    }
    // L * y = right_hand_side, then L^T * x = y
    let mut solution = right_hand_side.to_vec();
    for i in 0..size {
        let known: f64 = (0..i).map(|k| lower[i * size + k] * solution[k]).sum();
        solution[i] = (solution[i] - known) / lower[i * size + i];
    }
    for i in (0..size).rev() {
        let known: f64 = (i + 1..size)
            .map(|k| lower[k * size + i] * solution[k])
            .sum();
        solution[i] = (solution[i] - known) / lower[i * size + i];
    }
    solution
}

#[cfg(test)]
mod tests {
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
    fn test_solve_positive_definite_solves_a_known_system() {
        // given: a symmetric positive definite matrix and the product with x = (1, -2, 3)
        let matrix = [4.0, 2.0, 0.0, 2.0, 5.0, 1.0, 0.0, 1.0, 3.0];
        let right_hand_side = [0.0, -5.0, 7.0];

        // when
        let solution = solve_positive_definite(&matrix, &right_hand_side);

        // then
        for (value, expected) in solution.iter().zip([1.0, -2.0, 3.0]) {
            assert!((value - expected).abs() < 1e-12);
        }
    }

    #[test]
    fn test_fit_recovers_the_coefficients_of_the_examples() {
        // given: examples of a known regression with classes of equal size
        let coefficients = [1.5, -0.7];
        let (features, is_positive) = examples_of(coefficients, 0.0, 50_000);

        // when
        let model = LogisticRegression::fit(features, &is_positive);

        // then
        for (fitted, expected) in model.coefficients.iter().zip(coefficients) {
            assert!((fitted - expected).abs() < 0.05);
        }
        assert!(model.intercept.abs() < 0.05);
    }

    #[test]
    fn test_fit_weighs_both_classes_the_same() {
        // given: examples of a regression whose intercept makes the positive class about 7 times smaller
        let (features, is_positive) = examples_of([1.5], -2.5, 50_000);
        let num_positive = is_positive.iter().filter(|&&p| p).count();
        assert!(num_positive * 5 < is_positive.len());

        // when
        let model = LogisticRegression::fit(features, &is_positive);

        // then: the coefficient is that of the examples. The intercept is the one of classes of equal size:
        // higher by the log of the class size ratio.
        let size_ratio = (is_positive.len() - num_positive) as f64 / num_positive as f64;
        assert!((model.coefficients[0] - 1.5).abs() < 0.05);
        assert!((model.intercept - (-2.5 + size_ratio.ln())).abs() < 0.1);
    }

    #[test]
    fn test_log_odds_do_not_depend_on_the_unit_of_a_feature() {
        // given: the same examples with the second feature in another unit
        let (features, is_positive) = examples_of([1.0, -1.0], 0.3, 5_000);
        let rescaled: Vec<[f64; 2]> = features
            .iter()
            .map(|&[first, second]| [first, 1000.0 * second + 50.0])
            .collect();

        // when
        let model = LogisticRegression::fit(features.clone(), &is_positive);
        let rescaled_model = LogisticRegression::fit(rescaled.clone(), &is_positive);

        // then
        for (row, rescaled_row) in features.iter().zip(&rescaled) {
            assert!((model.log_odds(row) - rescaled_model.log_odds(rescaled_row)).abs() < 1e-6);
        }
    }

    #[test]
    fn test_fit_of_separable_classes_is_finite_and_ranks_them() {
        // given: every positive example is above every negative example, and a second feature is constant
        let features: Vec<[f64; 2]> = (0..200).map(|i| [i as f64, 3.0]).collect();
        let is_positive: Vec<bool> = (0..200).map(|i| i >= 150).collect();

        // when
        let model = LogisticRegression::fit(features.clone(), &is_positive);

        // then
        let log_odds: Vec<f64> = features.iter().map(|row| model.log_odds(row)).collect();
        assert!(log_odds.iter().all(|value| value.is_finite()));
        assert!(log_odds.windows(2).all(|pair| pair[0] < pair[1]));
    }
}
