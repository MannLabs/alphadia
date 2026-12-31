//! Cross-fitting: every row gets the logit of a network that was not fit on it.
//!
//! A network scores the rows it was fit on in favour of their labels: a false target that was
//! fit as a target scores better than a decoy that was fit as a decoy, so the decoys
//! underestimate the false targets. Thus the rows are split into folds, and the rows of a fold
//! are scored by a network fit on the other folds. With one fold there are no other folds: one
//! network is fit on the rows of the fit mask and scores all rows.
//!
//! The folds run one after the other. The training of a network is parallel already, and only
//! one fold at a time holds a copy of its rows.

use super::network::{self, TrainConfig};
use rayon::prelude::*;

/// Rows of a fold that are scored at a time (13 MB at 50 features), so that the copies of the
/// scored rows stay small next to the copy of the fit rows.
const SCORE_CHUNK_ROWS: usize = 1 << 16;
/// Rows per task of the parallel row copy.
const GATHER_ROWS: usize = 8192;

/// The fold of every row, from a hash of its group (the splitmix64 finalizer).
///
/// The fold depends on the group and on `n_folds` only, not on the other rows. A group that comes
/// back in a later call, with more rows around it, thus stays in its fold, and a network that is
/// trained further never sees the rows it scores.
pub fn folds_of_groups(groups: &[i64], n_folds: usize) -> Result<Vec<usize>, String> {
    if n_folds == 0 {
        return Err("cross-fitting needs at least one fold".to_string());
    }
    Ok(groups
        .par_iter()
        .map(|&group| {
            let mut hash = (group as u64).wrapping_add(0x9e37_79b9_7f4a_7c15);
            hash = (hash ^ (hash >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            hash = (hash ^ (hash >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            ((hash ^ (hash >> 31)) % n_folds as u64) as usize
        })
        .collect())
}

/// The logit of every row of `x [folds.len() x n_features]` from the network of its fold, and the
/// parameters of the networks, fold after fold.
///
/// The network of a fold is fit on the rows of the other folds that are in `fit_mask`, or on all
/// rows in `fit_mask` with one fold. It continues from the parameters of the fold in `init`, or
/// starts from random weights. Every fold uses the seed of `config`. With `offset`, a value for each
/// row, the logit of a row is its offset plus the output of the network. A fold without rows, or
/// without targets or decoys to fit on, is an error.
#[allow(clippy::too_many_arguments)]
pub fn cross_fit(
    x: &[f32],
    n_features: usize,
    y: &[f32],
    offset: Option<&[f32]>,
    folds: &[usize],
    n_folds: usize,
    fit_mask: &[bool],
    config: &TrainConfig,
    init: Option<&[f32]>,
) -> Result<(Vec<f32>, Vec<f32>), String> {
    let n_rows = folds.len();
    if x.len() != n_rows * n_features || y.len() != n_rows || fit_mask.len() != n_rows {
        return Err(format!(
            "x has {} values, y {} and the fit mask {} for {n_rows} rows x {n_features} features",
            x.len(),
            y.len(),
            fit_mask.len()
        ));
    }
    if let Some(offset) = offset.filter(|offset| offset.len() != n_rows) {
        return Err(format!(
            "the offset has {} values for {n_rows} rows",
            offset.len()
        ));
    }
    if let Some(fold) = folds.iter().find(|&&fold| fold >= n_folds) {
        return Err(format!("fold {fold} is out of range for {n_folds} folds"));
    }
    let n_params = network::Layout::new(n_features, &config.hidden_layers)?.size;
    if let Some(init) = init.filter(|init| init.len() != n_folds * n_params) {
        return Err(format!(
            "initial parameters have {} values, {n_folds} networks need {}",
            init.len(),
            n_folds * n_params
        ));
    }

    let mut logits = vec![0.0f32; n_rows];
    let mut params_of_folds = Vec::with_capacity(n_folds * n_params);
    for fold in 0..n_folds {
        let score_rows: Vec<usize> = (0..n_rows).filter(|&row| folds[row] == fold).collect();
        if score_rows.is_empty() {
            return Err(format!("fold {fold} of {n_folds} has no rows"));
        }
        let fit_rows: Vec<usize> = (0..n_rows)
            .filter(|&row| fit_mask[row] && (n_folds == 1 || folds[row] != fold))
            .collect();
        let y_fit: Vec<f32> = fit_rows.iter().map(|&row| y[row]).collect();
        if !y_fit.contains(&0.0) || !y_fit.contains(&1.0) {
            return Err(format!(
                "fold {fold} of {n_folds} has no targets or no decoys to fit on"
            ));
        }
        let x_fit = gather(x, n_features, &fit_rows);
        let init = init.map(|init| init[fold * n_params..(fold + 1) * n_params].to_vec());
        let offset_fit: Option<Vec<f32>> =
            offset.map(|offset| fit_rows.iter().map(|&row| offset[row]).collect());
        let params = network::train_with_backend(
            crate::simd::get_backend(),
            &x_fit,
            fit_rows.len(),
            n_features,
            &y_fit,
            offset_fit.as_deref(),
            config,
            init,
        )?;
        drop(x_fit);

        for rows in score_rows.chunks(SCORE_CHUNK_ROWS) {
            let x_score = gather(x, n_features, rows);
            let scored = network::predict(
                &x_score,
                rows.len(),
                n_features,
                &config.hidden_layers,
                &params,
            )?;
            for (&row, logit) in rows.iter().zip(scored) {
                logits[row] = logit + offset.map_or(0.0, |offset| offset[row]);
            }
        }
        params_of_folds.extend(params);
    }
    Ok((logits, params_of_folds))
}

/// A copy of `rows` of `x [.. x n_features]`.
fn gather(x: &[f32], n_features: usize, rows: &[usize]) -> Vec<f32> {
    let mut out = vec![0.0f32; rows.len() * n_features];
    out.par_chunks_mut(GATHER_ROWS * n_features)
        .zip(rows.par_chunks(GATHER_ROWS))
        .for_each(|(out_rows, rows)| {
            for (out_row, &row) in out_rows.chunks_exact_mut(n_features).zip(rows) {
                out_row.copy_from_slice(&x[row * n_features..(row + 1) * n_features]);
            }
        });
    out
}
