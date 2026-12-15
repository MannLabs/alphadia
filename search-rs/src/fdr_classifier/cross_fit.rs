//! Cross-fitting: every row gets the logit of a network that was not fit on it.
//!
//! A network scores the rows it was fit on in favour of their labels: a false target that was
//! fit as a target scores better than a decoy that was fit as a decoy, so the decoys
//! underestimate the false targets. Thus the rows are split into folds, and the rows of a fold
//! are scored by a network fit on rows of the other folds only.
//!
//! The folds are fit in parallel. Every fold has its own rows, quantiles and network, and each
//! fit is independent of the thread count, so the logits do not depend on the scheduling.

use super::network::{self, TrainConfig};
use super::quantile;
use crate::simd::SimdBackend;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use rayon::prelude::*;

/// Rows of a fold that are transformed and scored at a time (13 MB at 50 features), so that the
/// copies of the scored rows stay small next to the copies of the fit rows.
const SCORE_CHUNK_ROWS: usize = 1 << 16;
/// Rows per task of the parallel row copy.
const GATHER_ROWS: usize = 8192;

/// The quantile transform of the features (`quantile::fit`, `quantile::transform`). Each fold
/// fits its own quantiles on its fit rows.
pub struct QuantileConfig {
    pub n_quantiles: usize,
    pub mid_rank_bounds: bool,
}

/// The fold of every row. All rows of a group get the same fold.
///
/// The groups are spread at random (`seed`) and evenly over the folds: the number of groups per
/// fold differs by one at most. The fold of a group depends on the set of groups and the seed
/// only, not on the order or the number of its rows.
pub fn assign_folds(groups: &[i64], n_folds: usize, seed: u64) -> Result<Vec<usize>, String> {
    if n_folds < 2 {
        return Err(format!(
            "cross-fitting needs at least 2 folds, got {n_folds}"
        ));
    }
    let mut unique_groups = groups.to_vec();
    unique_groups.par_sort_unstable();
    unique_groups.dedup();
    if unique_groups.len() < n_folds {
        return Err(format!(
            "{} groups cannot fill {n_folds} folds",
            unique_groups.len()
        ));
    }
    let mut fold_of_group: Vec<usize> = (0..unique_groups.len()).map(|g| g % n_folds).collect();
    fold_of_group.shuffle(&mut StdRng::seed_from_u64(seed));
    Ok(groups
        .par_iter()
        .map(|group| fold_of_group[unique_groups.partition_point(|g| g < group)])
        .collect())
}

/// The logit of every row of `x [folds.len() x n_features]` from a network that was fit without
/// the fold of the row.
///
/// One network per fold is trained from scratch with `config`, every fold with the same seed.
/// It is fit on `fit_rows[fold]`, which must be rows of other folds, or on all rows of the other
/// folds without `fit_rows`. With `quantiles`, the features of a fold are mapped to normal scores
/// by quantiles of its fit rows.
pub fn cross_fit(
    x: &[f32],
    n_features: usize,
    y: &[f32],
    folds: &[usize],
    fit_rows: Option<&[Vec<usize>]>,
    quantiles: Option<&QuantileConfig>,
    config: &TrainConfig,
) -> Result<Vec<f32>, String> {
    cross_fit_with_backend(
        crate::simd::get_backend(),
        x,
        n_features,
        y,
        folds,
        fit_rows,
        quantiles,
        config,
    )
}

/// `cross_fit` with the kernels of `backend` instead of the selected SIMD backend.
#[allow(clippy::too_many_arguments)]
pub(crate) fn cross_fit_with_backend(
    backend: &dyn SimdBackend,
    x: &[f32],
    n_features: usize,
    y: &[f32],
    folds: &[usize],
    fit_rows: Option<&[Vec<usize>]>,
    quantiles: Option<&QuantileConfig>,
    config: &TrainConfig,
) -> Result<Vec<f32>, String> {
    let n_rows = folds.len();
    if x.len() != n_rows * n_features || y.len() != n_rows {
        return Err(format!(
            "x has {} values and y {} for {n_rows} rows x {n_features} features",
            x.len(),
            y.len()
        ));
    }
    let n_folds = folds.iter().max().map_or(0, |&last| last + 1);
    let rows_of_other_folds: Vec<Vec<usize>>;
    let fit_rows = match fit_rows {
        Some(fit_rows) => {
            require_rows_of_other_folds(fit_rows, folds, n_folds)?;
            fit_rows
        }
        None => {
            rows_of_other_folds = (0..n_folds)
                .map(|fold| rows_where(folds, |f| f != fold))
                .collect();
            &rows_of_other_folds
        }
    };
    let logits_of_folds: Vec<(Vec<usize>, Vec<f32>)> = fit_rows
        .par_iter()
        .enumerate()
        .map(|(fold, fit_rows)| {
            let score_rows = rows_where(folds, |f| f == fold);
            let fold_data = FoldData {
                x,
                n_features,
                y,
                fit_rows,
                score_rows: &score_rows,
            };
            let logits = fit_and_score_fold(backend, &fold_data, quantiles, config)
                .map_err(|e| format!("fold {fold}: {e}"))?;
            Ok((score_rows, logits))
        })
        .collect::<Result<_, String>>()?;

    let mut logits = vec![0.0f32; n_rows];
    for (score_rows, fold_logits) in &logits_of_folds {
        for (&row, &logit) in score_rows.iter().zip(fold_logits) {
            logits[row] = logit;
        }
    }
    Ok(logits)
}

/// The rows whose fold satisfies `keep`, in ascending order.
fn rows_where(folds: &[usize], keep: impl Fn(usize) -> bool) -> Vec<usize> {
    (0..folds.len()).filter(|&row| keep(folds[row])).collect()
}

/// Fails unless there is one list of fit rows per fold and no fold is fit on its own rows. A row
/// that is fit and scored by the same network would undo the cross-fitting without an error.
fn require_rows_of_other_folds(
    fit_rows: &[Vec<usize>],
    folds: &[usize],
    n_folds: usize,
) -> Result<(), String> {
    if fit_rows.len() != n_folds {
        return Err(format!(
            "fit rows are given for {} folds, the rows have {n_folds} folds",
            fit_rows.len()
        ));
    }
    for (fold, fit_rows) in fit_rows.iter().enumerate() {
        if let Some(&row) = fit_rows.iter().find(|&&row| row >= folds.len()) {
            return Err(format!(
                "fit row {row} of fold {fold} is out of range for {} rows",
                folds.len()
            ));
        }
        if let Some(&row) = fit_rows.iter().find(|&&row| folds[row] == fold) {
            return Err(format!("fit row {row} of fold {fold} is in this fold"));
        }
    }
    Ok(())
}

/// The matrix `x [.. x n_features]` with labels `y`, the rows a fold is fit on and the rows it
/// scores.
struct FoldData<'a> {
    x: &'a [f32],
    n_features: usize,
    y: &'a [f32],
    fit_rows: &'a [usize],
    score_rows: &'a [usize],
}

impl FoldData<'_> {
    /// A copy of `rows` of `x`.
    fn gather(&self, rows: &[usize]) -> Vec<f32> {
        let n_features = self.n_features;
        let mut out = vec![0.0f32; rows.len() * n_features];
        out.par_chunks_mut(GATHER_ROWS * n_features)
            .zip(rows.par_chunks(GATHER_ROWS))
            .for_each(|(out_rows, rows)| {
                for (out_row, &r) in out_rows.chunks_exact_mut(n_features).zip(rows) {
                    out_row.copy_from_slice(&self.x[r * n_features..(r + 1) * n_features]);
                }
            });
        out
    }
}

/// Fits the quantiles and the network of a fold on its fit rows and returns the logits of its
/// score rows, in their order.
fn fit_and_score_fold(
    backend: &dyn SimdBackend,
    data: &FoldData,
    quantiles: Option<&QuantileConfig>,
    config: &TrainConfig,
) -> Result<Vec<f32>, String> {
    let n_features = data.n_features;
    let n_fit = data.fit_rows.len();
    let x_fit = data.gather(data.fit_rows);
    let y_fit: Vec<f32> = data.fit_rows.iter().map(|&r| data.y[r]).collect();

    let fitted = quantiles
        .map(|q| {
            quantile::fit(&x_fit, n_fit, n_features, q.n_quantiles, None, config.seed)
                .map(|fitted| (fitted, q))
        })
        .transpose()?;
    let transform = |x: Vec<f32>| match &fitted {
        Some((fitted, q)) => quantile::transform_with_backend(
            backend,
            &x,
            x.len() / n_features,
            n_features,
            fitted,
            q.n_quantiles,
            q.mid_rank_bounds,
        ),
        None => Ok(x),
    };

    let x_fit = transform(x_fit)?;
    let params =
        network::train_with_backend(backend, &x_fit, n_fit, n_features, &y_fit, config, None)?;
    drop(x_fit);

    let mut logits = Vec::with_capacity(data.score_rows.len());
    for rows in data.score_rows.chunks(SCORE_CHUNK_ROWS) {
        let x_score = transform(data.gather(rows))?;
        logits.extend(network::predict_with_backend(
            backend,
            &x_score,
            rows.len(),
            n_features,
            &config.hidden_layers,
            &params,
        )?);
    }
    Ok(logits)
}
