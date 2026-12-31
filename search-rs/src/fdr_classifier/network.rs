//! The FDR classifier network: fully connected ReLU layers and one output logit, trained with
//! BCE-with-logits and Adam (torch semantics: L2 weight decay added to the gradient).
//!
//! Parameters live in one flat vector, layer by layer: hidden weights transposed (`[in x out]`)
//! followed by their bias, then the output weights `[last hidden]` and the output bias.
//! Each batch is split into units of rows. The units run forward and backward in parallel, and
//! their gradients are summed in a fixed order.

use crate::mlp::{AlignedBuf, Network, TrainWorkspace, TRAIN_ROW_BLOCK};
use crate::simd::SimdBackend;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use std::sync::Mutex;

const ADAM_BETA_1: f32 = 0.9;
const ADAM_BETA_2: f32 = 0.999;
const ADAM_EPS: f32 = 1e-8;
/// Rows per task of the parallel row shuffle.
const GATHER_ROWS: usize = 8192;
/// Rows of a unit of parallel gradient work. Small units balance the load on cores of different
/// speed. One unit is one row block of the network kernels.
const UNIT_ROWS: usize = TRAIN_ROW_BLOCK;
/// Parameters per task of the parallel gradient sum.
const REDUCE_PARAMS: usize = 1024;

pub struct TrainConfig {
    pub hidden_layers: Vec<usize>,
    pub epochs: usize,
    pub batch_size: usize,
    pub learning_rate: f32,
    pub weight_decay: f32,
    pub seed: u64,
    /// Decay the learning rate along a half cosine from `learning_rate` to zero over all
    /// minibatches of the fit (as torch `CosineAnnealingLR(T_max = steps, eta_min = 0)`, stepped
    /// once per minibatch).
    pub cosine_schedule: bool,
    /// Return the mean of the parameters over the minibatches of the last epoch, not the last
    /// parameters.
    pub average_last_epoch: bool,
}

/// The flat parameter vector of the network ([`Network`]).
pub struct Layout {
    dims: Vec<usize>, // input, hidden..., 1
    pub size: usize,
}

impl Layout {
    pub fn new(n_features: usize, hidden_layers: &[usize]) -> Result<Self, String> {
        if n_features == 0 {
            return Err("the network needs at least one input feature".to_string());
        }
        if hidden_layers.is_empty() || hidden_layers.contains(&0) {
            return Err(format!(
                "hidden layers must be non-empty and positive, got {hidden_layers:?}"
            ));
        }
        let mut dims = vec![n_features];
        dims.extend_from_slice(hidden_layers);
        dims.push(1);
        let size = Network::param_count(&dims);
        Ok(Layout { dims, size })
    }

    /// torch nn.Linear default: U(-1/sqrt(fan_in), 1/sqrt(fan_in)) for weights and biases.
    fn init_params(&self, rng: &mut StdRng) -> Vec<f32> {
        let mut params = vec![0.0f32; self.size];
        let mut offset = 0;
        for d in self.dims.windows(2) {
            let bound = 1.0 / (d[0] as f32).sqrt();
            let len = d[0] * d[1] + d[1];
            for p in &mut params[offset..offset + len] {
                *p = rng.random_range(-bound..bound);
            }
            offset += len;
        }
        params
    }
}

/// Random start weights like those of [`train`], but with an output layer of zeros: the output of the network is 0 for
/// every row.
pub fn zero_output_params(
    n_features: usize,
    hidden_layers: &[usize],
    seed: u64,
) -> Result<Vec<f32>, String> {
    let layout = Layout::new(n_features, hidden_layers)?;
    let mut params = layout.init_params(&mut StdRng::seed_from_u64(seed));
    let output_layer = layout.dims[layout.dims.len() - 2] + 1;
    params[layout.size - output_layer..].fill(0.0);
    Ok(params)
}

/// Adam with torch semantics: L2 weight decay added to the gradient.
struct Adam {
    m: Vec<f32>,
    v: Vec<f32>,
    steps: i32,
    weight_decay: f32,
}

impl Adam {
    fn new(n_params: usize, weight_decay: f32) -> Self {
        Adam {
            m: vec![0.0; n_params],
            v: vec![0.0; n_params],
            steps: 0,
            weight_decay,
        }
    }

    /// One step with `learning_rate` on `params` with their gradient `grad`.
    fn step(&mut self, learning_rate: f32, params: &mut [f32], grad: &[f32]) {
        self.steps += 1;
        let step_size = learning_rate / (1.0 - ADAM_BETA_1.powi(self.steps));
        let inv_bias_c2_sqrt = 1.0 / (1.0 - ADAM_BETA_2.powi(self.steps)).sqrt();
        let moments = self.m.iter_mut().zip(self.v.iter_mut());
        for ((p, (m, v)), &g) in params.iter_mut().zip(moments).zip(grad) {
            let g = g + self.weight_decay * *p;
            *m = ADAM_BETA_1 * *m + (1.0 - ADAM_BETA_1) * g;
            *v = ADAM_BETA_2 * *v + (1.0 - ADAM_BETA_2) * g * g;
            *p -= step_size * *m / (v.sqrt() * inv_bias_c2_sqrt + ADAM_EPS);
        }
    }
}

/// The rows `order` of `x [n_rows x n_features]` and `y`.
fn take_rows(x: &[f32], y: &[f32], n_features: usize, order: &[usize]) -> (Vec<f32>, Vec<f32>) {
    let mut x_shuffled = vec![0.0f32; x.len()];
    let mut y_shuffled = vec![0.0f32; y.len()];
    x_shuffled
        .par_chunks_mut(GATHER_ROWS * n_features)
        .zip(y_shuffled.par_chunks_mut(GATHER_ROWS))
        .zip(order.par_chunks(GATHER_ROWS))
        .for_each(|((x_rows, y_rows), rows)| {
            for ((x_row, y_row), &r) in x_rows.chunks_exact_mut(n_features).zip(y_rows).zip(rows) {
                x_row.copy_from_slice(&x[r * n_features..(r + 1) * n_features]);
                *y_row = y[r];
            }
        });
    (x_shuffled, y_shuffled)
}

/// A batch split into units of [`UNIT_ROWS`] rows. Rayon hands the units to the threads as they
/// become free, so faster cores take more units (e.g. performance and efficiency cores). Every
/// unit has its own gradient buffer, and the buffers are summed in a fixed order. Thus the
/// gradient does not depend on the thread count or the scheduling.
struct Chunks {
    /// The gradient of the network parameters of each unit, allocated once per fit.
    grads: Vec<AlignedBuf>,
    /// The scratch buffers of each rayon thread, by thread index. A thread only locks its own,
    /// so the locks never wait. `Network::train_chunk` must not use rayon: a thread that steals a
    /// unit while it holds its lock would wait on itself.
    workspaces: Vec<Mutex<TrainWorkspace>>,
}

impl Chunks {
    fn new(net: &Network, n_params: usize, batch_size: usize) -> Self {
        let grads = (0..batch_size.div_ceil(UNIT_ROWS))
            .map(|_| AlignedBuf::zeros(n_params))
            .collect();
        let workspaces = (0..rayon::current_num_threads().max(1))
            .map(|_| Mutex::new(TrainWorkspace::new(net)))
            .collect();
        Chunks { grads, workspaces }
    }

    /// The gradient of the mean loss over the batch `x`, `y`, `offset` into `grad`.
    fn gradient(
        &mut self,
        backend: &dyn SimdBackend,
        net: &Network,
        x: &[f32],
        y: &[f32],
        offset: Option<&[f32]>,
        grad: &mut [f32],
    ) {
        let (inputs, loss_scale) = (net.dims()[0], 1.0 / y.len() as f32);
        let workspaces = &self.workspaces;
        let grads = &mut self.grads[..y.len().div_ceil(UNIT_ROWS)];
        grads
            .par_iter_mut()
            .with_max_len(1)
            .zip(x.par_chunks(UNIT_ROWS * inputs))
            .zip(y.par_chunks(UNIT_ROWS))
            .enumerate()
            .for_each(|(unit, ((unit_grad, x), y))| {
                let thread = rayon::current_thread_index().unwrap_or(0) % workspaces.len();
                let mut ws = workspaces[thread].lock().unwrap();
                unit_grad.fill(0.0);
                let offset = offset.map(|offset| &offset[unit * UNIT_ROWS..]);
                net.train_chunk(backend, x, y, offset, loss_scale, &mut ws, unit_grad);
            });
        let grads = &*grads;
        grad.par_chunks_mut(REDUCE_PARAMS)
            .enumerate()
            .for_each(|(c, grad)| {
                let range = c * REDUCE_PARAMS..c * REDUCE_PARAMS + grad.len();
                grad.copy_from_slice(&grads[0][range.clone()]);
                for unit_grad in &grads[1..] {
                    for (g, u) in grad.iter_mut().zip(&unit_grad[range.clone()]) {
                        *g += u;
                    }
                }
            });
    }
}

/// The learning rate of minibatch `step` (counting from 0) of `steps`. It is constant, or with
/// `cosine_schedule` it follows a half cosine from `learning_rate` to zero (torch
/// `CosineAnnealingLR(T_max = steps, eta_min = 0)`, stepped once per minibatch).
fn learning_rate(config: &TrainConfig, step: usize, steps: usize) -> f32 {
    if !config.cosine_schedule {
        return config.learning_rate;
    }
    let progress = step as f64 / steps as f64;
    (f64::from(config.learning_rate) * 0.5 * (1.0 + (std::f64::consts::PI * progress).cos())) as f32
}

/// The running mean of parameter vectors.
#[derive(Default)]
struct ParameterAverage {
    mean: Option<Vec<f32>>,
    count: usize,
}

impl ParameterAverage {
    fn add(&mut self, params: &[f32]) {
        self.count += 1;
        match self.mean.as_mut() {
            None => self.mean = Some(params.to_vec()),
            Some(mean) => {
                let weight = 1.0 / self.count as f32;
                for (a, &p) in mean.iter_mut().zip(params) {
                    *a += (p - *a) * weight;
                }
            }
        }
    }
}

/// Train on `x [n_rows x n_features]` with binary labels `y`, starting from `init` if given
/// (warm start) and from torch-style random weights otherwise. Returns the parameters.
pub fn train(
    x: &[f32],
    n_rows: usize,
    n_features: usize,
    y: &[f32],
    config: &TrainConfig,
    init: Option<Vec<f32>>,
) -> Result<Vec<f32>, String> {
    train_with_backend(
        crate::simd::get_backend(),
        x,
        n_rows,
        n_features,
        y,
        None,
        config,
        init,
    )
}

/// `train` with the kernels of `backend` instead of the selected SIMD backend. With `offset`, a value for each row, the
/// network learns what to add to it to get the logit of the row.
#[allow(clippy::too_many_arguments)]
pub(crate) fn train_with_backend(
    backend: &dyn SimdBackend,
    x: &[f32],
    n_rows: usize,
    n_features: usize,
    y: &[f32],
    offset: Option<&[f32]>,
    config: &TrainConfig,
    init: Option<Vec<f32>>,
) -> Result<Vec<f32>, String> {
    let layout = Layout::new(n_features, &config.hidden_layers)?;
    if x.len() != n_rows * n_features || y.len() != n_rows {
        return Err(format!(
            "x has {} values and y {} for {n_rows} rows x {n_features} features",
            x.len(),
            y.len()
        ));
    }
    if n_rows == 0 || config.batch_size == 0 || config.epochs == 0 {
        return Err(
            "training needs rows, a positive batch size and at least one epoch".to_string(),
        );
    }
    let mut rng = StdRng::seed_from_u64(config.seed);
    let params = match init {
        Some(params) if params.len() == layout.size => params,
        Some(params) => {
            return Err(format!(
                "initial parameters have {} values, the network needs {}",
                params.len(),
                layout.size
            ))
        }
        None => layout.init_params(&mut rng),
    };
    let mut net = Network::new(&layout.dims, &params);

    // The rows are shuffled once. Every epoch then takes the contiguous batches in a new random
    // order.
    let mut order: Vec<usize> = (0..n_rows).collect();
    order.shuffle(&mut rng);
    let (x, y) = take_rows(x, y, n_features, &order);
    let offset: Option<Vec<f32>> = offset.map(|offset| order.iter().map(|&r| offset[r]).collect());
    let batch_size = config.batch_size.min(n_rows);
    let mut batch_starts: Vec<usize> = (0..(n_rows / batch_size).max(1))
        .map(|b| b * batch_size)
        .collect();
    let mut chunks = Chunks::new(&net, layout.size, batch_size);
    let mut adam = Adam::new(layout.size, config.weight_decay);
    let mut grad = vec![0.0f32; layout.size];
    let mut average = ParameterAverage::default();
    let steps = batch_starts.len() * config.epochs;
    let mut step = 0;
    for epoch in 0..config.epochs {
        batch_starts.shuffle(&mut rng);
        for &start in &batch_starts {
            let rows = start..start + batch_size;
            let x_batch = &x[rows.start * n_features..rows.end * n_features];
            let offset = offset.as_ref().map(|offset| &offset[rows.clone()]);
            chunks.gradient(backend, &net, x_batch, &y[rows], offset, &mut grad);
            let learning_rate = learning_rate(config, step, steps);
            step += 1;
            net.update(|params| adam.step(learning_rate, params, &grad));
            if config.average_last_epoch && epoch + 1 == config.epochs {
                average.add(net.params());
            }
        }
    }
    Ok(average.mean.unwrap_or_else(|| net.params().to_vec()))
}

/// The output logit of every row of `x`.
pub fn predict(
    x: &[f32],
    n_rows: usize,
    n_features: usize,
    hidden_layers: &[usize],
    params: &[f32],
) -> Result<Vec<f32>, String> {
    let layout = Layout::new(n_features, hidden_layers)?;
    if params.len() != layout.size {
        return Err(format!(
            "parameters have {} values, a network with {n_features} inputs and layers {hidden_layers:?} needs {}",
            params.len(),
            layout.size
        ));
    }
    if x.len() != n_rows * n_features {
        return Err(format!(
            "x has {} values, expected {n_rows} x {n_features}",
            x.len()
        ));
    }
    let net = Network::new(&layout.dims, params);
    let mut logits = vec![0.0f32; n_rows];
    net.logits(crate::simd::get_backend(), x, &mut logits);
    Ok(logits)
}
