//! Corrects the score of an earlier classifier by further features.
//!
//! The output of a small cross-fitted network is added to the decoy logit of the earlier classifier. It is 0 before
//! training, so the fit starts from the ranking of the earlier classifier and leaves it only where the features give a
//! reason to. A network that gets the earlier logit only as a feature has to learn that ranking again. With the ~10,000
//! PSMs of a plasma run it does not, and it ranks worse than the earlier classifier.

use super::cross_fit::{cross_fit, folds_of_groups};
use super::network::{zero_output_params, TrainConfig};
use super::{quantile, DEFAULT_N_QUANTILES};

const N_FOLDS: usize = 5;
const HIDDEN_LAYERS: [usize; 2] = [32, 16];
const EPOCHS: usize = 10;
/// The network is so small that the overhead of a step takes most of the time, so few large steps are fast. A high start
/// rate that decays makes up for their number.
const MAX_BATCH_SIZE: usize = 4096;
const START_LEARNING_RATE: f32 = 0.02;
/// Beyond this logit a PSM is certain. The bound keeps the loss finite.
const MAX_ABS_LOGIT: f32 = 30.0;
/// With fewer rows, there is too little to learn a correction from, and the earlier score stays.
const MIN_ROWS: usize = 2000;

/// The decoy logits `logit` of an earlier classifier, corrected by the features `x [logit.len() x n_features]`.
///
/// `is_decoy` are the labels. The rows of one of the `groups` are in the same fold, see `folds_of_groups`.
pub fn correct(
    logit: &[f32],
    x: &[f32],
    is_decoy: &[bool],
    groups: &[i64],
    seed: u64,
) -> Result<Vec<f32>, String> {
    let n_rows = logit.len();
    if n_rows < MIN_ROWS {
        return Ok(logit.to_vec());
    }
    let logit: Vec<f32> = (logit.iter())
        .map(|logit| logit.clamp(-MAX_ABS_LOGIT, MAX_ABS_LOGIT))
        .collect();
    let n_features = x.len() / n_rows;
    let folds = folds_of_groups(groups, N_FOLDS)?;
    let y: Vec<f32> = is_decoy
        .iter()
        .map(|&is_decoy| f32::from(is_decoy))
        .collect();
    let quantiles = quantile::fit(x, n_rows, n_features, DEFAULT_N_QUANTILES, None, seed)?;
    let x = quantile::transform(x, n_rows, n_features, &quantiles, DEFAULT_N_QUANTILES, true)?;

    let mut fold_sizes = [0; N_FOLDS];
    folds.iter().for_each(|&fold| fold_sizes[fold] += 1);
    let fewest_fit_rows = n_rows - fold_sizes.iter().max().unwrap();
    let config = TrainConfig {
        hidden_layers: HIDDEN_LAYERS.to_vec(),
        epochs: EPOCHS,
        // The training leaves out the rows that do not fill a batch, so the batches are as large as needed for all rows.
        batch_size: fewest_fit_rows / fewest_fit_rows.div_ceil(MAX_BATCH_SIZE),
        learning_rate: START_LEARNING_RATE,
        weight_decay: 0.0,
        seed,
        cosine_schedule: true,
        average_last_epoch: false,
    };
    let start = zero_output_params(n_features, &HIDDEN_LAYERS, seed)?.repeat(N_FOLDS);
    let fit_mask = vec![true; n_rows];
    let (logit, _) = cross_fit(
        &x,
        n_features,
        &y,
        Some(&logit),
        &folds,
        N_FOLDS,
        &fit_mask,
        &config,
        Some(&start),
    )?;
    Ok(logit)
}
