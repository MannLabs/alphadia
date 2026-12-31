//! FDR classifier: quantile feature transform and a small fully connected network.
//!
//! The Python side keeps all state as numpy arrays (quantiles, flat network parameters), so the
//! functions here are stateless. Thus the classifiers pickle and deep-copy like any Python
//! object, and a warm start gives the previous parameters back to the training. Computation runs
//! on the rayon thread pool (`set_num_threads`) with the GIL released.

mod cross_fit;
mod network;
pub mod q_values;
pub(crate) mod quantile;
pub mod score_correction;
#[cfg(test)]
#[rustfmt::skip]
mod sklearn_fixture;
#[cfg(test)]
mod tests;

use crate::utils::require_c_contiguous;
use numpy::ndarray::Array2;
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// The default of alphaDIA's torch classifier (`_N_QUANTILES` in `alphadia/fdr/classifiers.py`),
/// so that both classifiers get the same transform. 1001 knots give 1000 equal steps, so the
/// knots are at every 0.1th percentile: the median and 0.1 %, 1 %, ... are knots. sklearn's
/// default of 1000 gives steps of 1/999 instead.
const DEFAULT_N_QUANTILES: usize = 1001;
const DEFAULT_EPOCHS: usize = 10;
const DEFAULT_BATCH_SIZE: usize = 4096;
const DEFAULT_LEARNING_RATE: f32 = 0.001;
const DEFAULT_WEIGHT_DECAY: f32 = 1e-5;

fn matrix<'a>(x: &'a PyReadonlyArray2<'_, f32>, name: &str) -> PyResult<(&'a [f32], usize, usize)> {
    require_c_contiguous(&**x, name)?;
    let shape = x.shape();
    Ok((x.as_slice()?, shape[0], shape[1]))
}

/// Fits a quantile transform with a standard normal output, like sklearn's
/// `QuantileTransformer(output_distribution="normal")`.
///
/// Returns the quantiles as `[n_features, n_quantiles]` (float64). With `subsample`, the
/// quantiles come from that many randomly chosen rows. Raises `ValueError` if `x` has a NaN or
/// infinite value.
#[pyfunction]
#[pyo3(signature = (x, n_quantiles = DEFAULT_N_QUANTILES, subsample = None, seed = 0))]
pub fn fdr_quantile_fit<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f32>,
    n_quantiles: usize,
    subsample: Option<usize>,
    seed: u64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (values, n_rows, n_features) = matrix(&x, "x")?;
    let quantiles = py
        .detach(|| quantile::fit(values, n_rows, n_features, n_quantiles, subsample, seed))
        .map_err(PyValueError::new_err)?;
    let quantiles = Array2::from_shape_vec((n_features, n_quantiles), quantiles)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(quantiles.into_pyarray(py))
}

/// Applies fitted quantiles (from `fdr_quantile_fit`) to `x` and returns float32 normal scores.
/// Raises `ValueError` if `x` has a NaN or infinite value.
///
/// `mid_rank_bounds` maps ties at the lowest / highest quantile to the middle of their tie group
/// instead of clamping them to the clip value as sklearn does (see `quantile::transform`).
#[pyfunction]
#[pyo3(signature = (x, quantiles, mid_rank_bounds = false))]
pub fn fdr_quantile_transform<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f32>,
    quantiles: PyReadonlyArray2<'py, f64>,
    mid_rank_bounds: bool,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let (values, n_rows, n_features) = matrix(&x, "x")?;
    require_c_contiguous(&*quantiles, "quantiles")?;
    if quantiles.shape()[0] != n_features {
        return Err(PyValueError::new_err(format!(
            "quantiles are fitted for {} features, x has {n_features}",
            quantiles.shape()[0]
        )));
    }
    let n_quantiles = quantiles.shape()[1];
    let quantiles = quantiles.as_slice()?;
    let out = py
        .detach(|| {
            quantile::transform(
                values,
                n_rows,
                n_features,
                quantiles,
                n_quantiles,
                mid_rank_bounds,
            )
        })
        .map_err(PyValueError::new_err)?;
    let out = Array2::from_shape_vec((n_rows, n_features), out)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(out.into_pyarray(py))
}

/// Trains the FDR network on `x` (float32 `[rows, features]`) and binary labels `y` (float32).
///
/// Returns the flat float32 parameter vector. With `params`, training continues from earlier
/// parameters (warm start). The kernels are those of the selected SIMD backend
/// (`set_simd_backend`).
#[pyfunction]
#[pyo3(signature = (
    x,
    y,
    hidden_layers,
    epochs = DEFAULT_EPOCHS,
    batch_size = DEFAULT_BATCH_SIZE,
    learning_rate = DEFAULT_LEARNING_RATE,
    weight_decay = DEFAULT_WEIGHT_DECAY,
    seed = 0,
    params = None,
    cosine_schedule = false,
    average_last_epoch = false,
))]
#[allow(clippy::too_many_arguments)]
pub fn fdr_mlp_fit<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f32>,
    y: PyReadonlyArray1<'py, f32>,
    hidden_layers: Vec<usize>,
    epochs: usize,
    batch_size: usize,
    learning_rate: f32,
    weight_decay: f32,
    seed: u64,
    params: Option<PyReadonlyArray1<'py, f32>>,
    cosine_schedule: bool,
    average_last_epoch: bool,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let (values, n_rows, n_features) = matrix(&x, "x")?;
    let labels = y.as_slice()?;
    let init = params
        .map(|p| p.as_slice().map(<[f32]>::to_vec))
        .transpose()?;
    let config = network::TrainConfig {
        hidden_layers,
        epochs,
        batch_size,
        learning_rate,
        weight_decay,
        seed,
        cosine_schedule,
        average_last_epoch,
    };
    let trained = py
        .detach(|| network::train(values, n_rows, n_features, labels, &config, init))
        .map_err(PyValueError::new_err)?;
    Ok(trained.into_pyarray(py))
}

/// The output logits (float32) of the network with `params` for every row of `x`.
#[pyfunction]
#[pyo3(signature = (x, hidden_layers, params))]
pub fn fdr_mlp_predict<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f32>,
    hidden_layers: Vec<usize>,
    params: PyReadonlyArray1<'py, f32>,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let (values, n_rows, n_features) = matrix(&x, "x")?;
    let params = params.as_slice()?;
    let logits = py
        .detach(|| network::predict(values, n_rows, n_features, &hidden_layers, params))
        .map_err(PyValueError::new_err)?;
    Ok(logits.into_pyarray(py))
}

/// The cross-fit fold (int64) of every row from its group id `groups` (int64). All rows of a
/// group get the same fold, so rows that are too similar to count as unseen for each other
/// belong in one group (for alphaDIA an elution group: a target, its decoy and all their
/// candidates). A group has the same fold in every call with the same `n_folds`.
#[pyfunction]
pub fn fdr_cross_fit_folds<'py>(
    py: Python<'py>,
    groups: PyReadonlyArray1<'py, i64>,
    n_folds: usize,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let groups = groups.as_slice()?;
    let folds = py
        .detach(|| cross_fit::folds_of_groups(groups, n_folds))
        .map_err(PyValueError::new_err)?;
    let folds: Vec<i64> = folds.into_iter().map(|fold| fold as i64).collect();
    Ok(folds.into_pyarray(py))
}

/// Fits one FDR network per fold and scores every row with the network that was not fit on its
/// fold.
///
/// Returns the output logits (float32) and the parameters of the networks (float32
/// `[n_folds, parameters]`). The network of a fold is trained as by `fdr_mlp_fit` on the rows in
/// `fit_mask` (bool) of the other `folds` (int64, from `fdr_cross_fit_folds`). With one fold, one
/// network is trained on all rows in `fit_mask` and scores all rows. With `params` from an earlier
/// call, every network is trained further. Raises `ValueError` if a fold has no rows, or no targets
/// or no decoys to fit on.
#[pyfunction]
#[pyo3(signature = (
    x,
    y,
    folds,
    n_folds,
    fit_mask,
    hidden_layers,
    epochs = DEFAULT_EPOCHS,
    batch_size = DEFAULT_BATCH_SIZE,
    learning_rate = DEFAULT_LEARNING_RATE,
    weight_decay = DEFAULT_WEIGHT_DECAY,
    seed = 0,
    params = None,
    cosine_schedule = false,
    average_last_epoch = false,
))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn fdr_mlp_cross_fit<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f32>,
    y: PyReadonlyArray1<'py, f32>,
    folds: PyReadonlyArray1<'py, i64>,
    n_folds: usize,
    fit_mask: PyReadonlyArray1<'py, bool>,
    hidden_layers: Vec<usize>,
    epochs: usize,
    batch_size: usize,
    learning_rate: f32,
    weight_decay: f32,
    seed: u64,
    params: Option<PyReadonlyArray2<'py, f32>>,
    cosine_schedule: bool,
    average_last_epoch: bool,
) -> PyResult<(Bound<'py, PyArray1<f32>>, Bound<'py, PyArray2<f32>>)> {
    let (values, n_rows, n_features) = matrix(&x, "x")?;
    let (labels, fit_mask) = (y.as_slice()?, fit_mask.as_slice()?);
    let folds: Vec<usize> = folds
        .as_slice()?
        .iter()
        .map(|&fold| usize::try_from(fold))
        .collect::<Result<_, _>>()
        .map_err(|_| PyValueError::new_err("folds must not be negative"))?;
    if folds.len() != n_rows {
        return Err(PyValueError::new_err(format!(
            "folds are given for {} rows, x has {n_rows}",
            folds.len()
        )));
    }
    let init = params.as_ref().map(|p| p.as_slice()).transpose()?;
    let config = network::TrainConfig {
        hidden_layers,
        epochs,
        batch_size,
        learning_rate,
        weight_decay,
        seed,
        cosine_schedule,
        average_last_epoch,
    };
    let (logits, params) = py
        .detach(|| {
            cross_fit::cross_fit(
                values, n_features, labels, None, &folds, n_folds, fit_mask, &config, init,
            )
        })
        .map_err(PyValueError::new_err)?;
    let params = Array2::from_shape_vec((n_folds, params.len() / n_folds), params)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((logits.into_pyarray(py), params.into_pyarray(py)))
}
