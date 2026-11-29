//! Single-threaded throughput of the layer kernels on the FDR network shapes and of the whole
//! network, for every SIMD backend that this machine supports. Run it with
//!
//! `cargo test --release --lib mlp::bench -- --ignored --nocapture`
//!
//! The output is GFLOP/s per kernel and shape, and ns per row for the network (best of several
//! repeats). Change the three constants below to benchmark other shapes.

use super::{Activation, Network, TrainWorkspace};
use crate::simd::{get_backend, SimdBackend};
use std::hint::black_box;
use std::time::Instant;

/// Input features, then the width of each hidden layer. The output layer of width 1 is added.
const DIMS: [usize; 4] = [40, 128, 64, 32];
/// Rows of a training chunk
const TRAIN_ROWS: usize = 625;
/// Rows of a prediction call
const PREDICT_ROWS: usize = 4096;

/// (k, n) of each hidden layer
fn layers() -> impl Iterator<Item = (usize, usize)> {
    DIMS.windows(2).map(|w| (w[0], w[1]))
}

fn data(len: usize, seed: u32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2654435761).wrapping_add(12345);
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s as f32 / u32::MAX as f32) - 0.5
        })
        .collect()
}

/// Best-of-repeats seconds per call of `f`.
fn time(flops: f64, mut f: impl FnMut()) -> f64 {
    let calls = ((2e7 / flops) as usize).max(1);
    let mut best = f64::INFINITY;
    for _ in 0..50 {
        let t = Instant::now();
        for _ in 0..calls {
            f();
        }
        best = best.min(t.elapsed().as_secs_f64() / calls as f64);
    }
    best
}

fn report(name: &str, flops: f64, secs: f64) {
    println!(
        "{name:<28} {:>8.1} GFLOP/s  {:>8.2} us",
        flops / secs * 1e-9,
        secs * 1e6
    );
}

fn kernels(kn: &dyn SimdBackend) {
    for (rows, label) in [(TRAIN_ROWS, "train"), (PREDICT_ROWS, "pred")] {
        for (k, n) in layers() {
            let (x, wt, bias) = (data(rows * k, 1), data(k * n, 2), data(n, 3));
            let mut out = vec![0.0; rows * n];
            let flops = 2.0 * (rows * k * n) as f64;
            let s = time(flops, || {
                kn.mlp_dense_forward(
                    black_box(&x),
                    rows,
                    k,
                    &wt,
                    n,
                    &bias,
                    Activation::Relu,
                    &mut out,
                )
            });
            report(&format!("{label} forward {k}x{n}"), flops, s);
        }
    }
    let rows = TRAIN_ROWS;
    for (k, n) in layers().skip(1) {
        let (dz, w, a_prev) = (data(rows * n, 4), data(n * k, 5), data(rows * k, 6));
        let mut d_prev = vec![0.0; rows * k];
        let flops = 2.0 * (rows * k * n) as f64;
        let s = time(flops, || {
            kn.mlp_dense_backward_input(black_box(&dz), rows, n, &w, k, &a_prev, &mut d_prev)
        });
        report(&format!("train backward_in {n}->{k}"), flops, s);
    }
    for (k, n) in layers() {
        let (a_prev, dz) = (data(rows * k, 7), data(rows * n, 8));
        let (mut gw, mut gb) = (vec![0.0; k * n], vec![0.0; n]);
        let flops = 2.0 * (rows * k * n) as f64;
        let s = time(flops, || {
            kn.mlp_dense_weight_grad(black_box(&a_prev), rows, k, &dz, n, &mut gw, &mut gb)
        });
        report(&format!("train weight_grad {k}x{n}"), flops, s);
    }
    let k = DIMS[DIMS.len() - 1];
    let (a, w) = (data(rows * k, 9), data(k, 10));
    let y: Vec<f32> = (0..rows).map(|r| (r % 2) as f32).collect();
    let (mut dz, mut gw, mut gb) = (vec![0.0; rows * k], vec![0.0; k], 0.0);
    let flops = 4.0 * (rows * k) as f64;
    let s = time(flops, || {
        kn.mlp_output_layer_train(
            black_box(&a),
            rows,
            k,
            &w,
            0.1,
            &y,
            1.0,
            &mut dz,
            &mut gw,
            &mut gb,
        )
    });
    report(&format!("train output_train {k}"), flops, s);
    let a = data(PREDICT_ROWS * k, 11);
    let mut logits = vec![0.0; PREDICT_ROWS];
    let flops = 2.0 * (PREDICT_ROWS * k) as f64;
    let s = time(flops, || {
        kn.mlp_output_layer_logits(black_box(&a), PREDICT_ROWS, k, &w, 0.1, &mut logits)
    });
    report(&format!("pred output_logits {k}"), flops, s);
}

fn network(kn: &dyn SimdBackend) {
    let dims = [&DIMS[..], &[1]].concat();
    let params: Vec<f32> = data(Network::param_count(&dims), 12)
        .iter()
        .map(|v| v * 0.3)
        .collect();
    let net = Network::new(&dims, &params);
    let x = data(TRAIN_ROWS * dims[0], 13);
    let y: Vec<f32> = (0..TRAIN_ROWS).map(|r| (r % 3 == 0) as u8 as f32).collect();
    let mut ws = TrainWorkspace::new(&net);
    let mut grad = vec![0.0f32; params.len()];
    // The flops of the forward pass and the weight gradient of every layer, and of the input
    // gradient of every layer but the first.
    let products: Vec<usize> = dims.windows(2).map(|d| d[0] * d[1]).collect();
    let per_row = 4 * products.iter().sum::<usize>() + 2 * products[1..].iter().sum::<usize>();
    let flops = (per_row * TRAIN_ROWS) as f64;
    let s = time(flops, || {
        net.train_chunk(kn, black_box(&x), &y, 1e-3, &mut ws, &mut grad, None)
    });
    println!(
        "{:<28} {:>8.1} GFLOP/s  {:>8.1} ns/row",
        format!("network train_chunk {TRAIN_ROWS}"),
        flops / s * 1e-9,
        s * 1e9 / TRAIN_ROWS as f64
    );
    let rows = PREDICT_ROWS;
    let x = data(rows * dims[0], 14);
    let mut logits = vec![0.0f32; rows];
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let flops = (2 * products.iter().sum::<usize>() * rows) as f64;
    let s = pool.install(|| time(flops, || net.logits(kn, black_box(&x), &mut logits)));
    println!(
        "{:<28} {:>8.1} GFLOP/s  {:>8.1} ns/row",
        format!("network logits {rows}"),
        flops / s * 1e-9,
        s * 1e9 / rows as f64
    );
}

#[test]
#[ignore = "benchmark"]
#[serial_test::serial]
fn bench_mlp_kernels() {
    for name in ["scalar", "neon", "avx2", "avx512"] {
        if crate::simd::set_backend(name).is_err() {
            continue;
        }
        println!("=== backend {name}, dims {DIMS:?}, train rows {TRAIN_ROWS}, predict rows {PREDICT_ROWS}");
        kernels(get_backend());
        network(get_backend());
    }
    crate::simd::clear_backend();
}
