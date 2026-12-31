//! The selection score of a run with high-confidence precursors: a small network pretrained on these features of
//! precursors that alphaDIA identified in many runs, against decoys, and fitted to the run.
//!
//! The network scores every peak from its apex features (`apex_features`) and two retention time inputs, the
//! distance of the apex to the precursor RT in units of the run's RT spread and its square. The features are put on
//! the scale of the peaks of the run's decoys, as in the training. From the pretrained weights the network is then
//! fitted to the run on the high-confidence precursors against the decoys: each precursor is represented by its peak
//! that the network scores best, both classes weigh the same, and a penalty holds the weights near the pretrained
//! ones. A peak is scored by a network that was fitted without its elution group.
//!
//! On data with ion mobility the network has more inputs, the mobility features of a peak (`mobility_features`) with
//! the mobility error in units of the run's mobility spread and its square. The pretrained network has no weights for
//! them: they start at zero, so the network first scores as without them, and the fit to the run learns them.

use rayon::prelude::*;

use crate::mlp::{AlignedBuf, Network, TrainWorkspace};
use crate::simd::get_backend;

use super::apex_features::{ApexFeatures, NAMES, RT_ERROR};
use super::mobility_features::{self, MobilityFeatures, MOBILITY_ERROR};

const WEIGHTS: &[u8] = include_bytes!("../../../resources/selection_ranker.f32");
const INPUTS: &str = include_str!("../../../resources/selection_ranker.inputs");
const NUM_PRETRAINED_INPUTS: usize = NAMES.len() + 2;
/// The mobility inputs: the mobility error in spreads, its square, and the other mobility features.
const NUM_MOBILITY_INPUTS: usize = mobility_features::NAMES.len() + 1;
const MAX_INPUTS: usize = NUM_PRETRAINED_INPUTS + NUM_MOBILITY_INPUTS;
// the mobility inputs are laid out as the error inputs followed by the features after the error
const _: () = assert!(MOBILITY_ERROR == 0);

/// The elution groups are split into this many folds. A peak is scored by a network that was fitted without its fold.
const NUM_FOLDS: usize = 2;
/// The network is fitted only with at least this many precursors of each class in the other folds.
const MIN_EXAMPLES_PER_CLASS: usize = 50;
/// Adam steps of a fit, each over all its examples.
const STEPS: usize = 60;
const LEARNING_RATE: f32 = 2e-3;
/// Weight of the squared distance from the pretrained weights.
const PENALTY: f32 = 1e-3;
const ADAM_BETA_1: f32 = 0.9;
const ADAM_BETA_2: f32 = 0.999;
const ADAM_EPS: f32 = 1e-8;
/// The decoys of a fit: those the pretrained network scores best, and as many at random.
const HARD_DECOYS: usize = 50_000;
const RANDOM_DECOYS: usize = 50_000;
/// Standardised inputs are clipped to this many spreads, as in the training.
const CLIP: f32 = 6.0;
const MIN_SPREAD: f32 = 1e-6;
/// The retention time error is capped in seconds and in spreads, as in the training.
const RT_CAP_SECONDS: f32 = 120.0;
const RT_CAP_SIGMAS: f32 = 6.0;
const MIN_RT_SIGMA: f32 = 0.1;
/// The mobility error is capped in spreads, as the retention time error.
const MOBILITY_CAP_SIGMAS: f32 = 6.0;
const MIN_MOBILITY_SIGMA: f32 = 1e-4;
/// Examples per task of a gradient; the sums of the tasks are added in order, so a fit does not depend on the threads.
const CHUNK: usize = 1024;
const SEED: u64 = 0x9E37_79B9_7F4A_7C15;

/// The fold of the precursors of an elution group. A target and its decoy share the elution group, and thus the fold.
pub fn fold_of(elution_group_idx: usize) -> usize {
    elution_group_idx % NUM_FOLDS
}

/// What the ranker learns from a precursor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Label {
    HighConfidence,
    Decoy,
    Unlabelled,
}

/// The features of one peak. The mobility features are None for data without ion mobility.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PeakFeatures {
    pub apex: ApexFeatures,
    pub mobility: Option<MobilityFeatures>,
}

/// The peaks of precursors: precursor `p` has the peaks `first[p]..first[p + 1]`.
pub struct Peaks<'a> {
    pub features: &'a [PeakFeatures],
    pub first: &'a [usize],
    pub labels: &'a [Label],
    pub folds: &'a [usize],
}

/// The pretrained ranker, fitted to a run.
pub struct Ranker {
    /// `networks[fold]` was fitted without the precursors of `fold`
    networks: Vec<Network>,
    /// mean and spread of each input among the peaks of decoys
    scale: Vec<(f32, f32)>,
    rt_sigma: f32,
    /// the mobility spread of the run in 1/K0. None for a ranker without mobility inputs.
    mobility_sigma: Option<f32>,
}

/// The number of inputs of a ranker with or without mobility inputs.
fn num_inputs(with_mobility: bool) -> usize {
    NUM_PRETRAINED_INPUTS
        + if with_mobility {
            NUM_MOBILITY_INPUTS
        } else {
            0
        }
}

/// The pretrained network, with mobility inputs of weight zero behind its own inputs if `with_mobility`.
fn pretrained(with_mobility: bool) -> Network {
    let names: Vec<&str> = INPUTS.lines().collect();
    let expected: Vec<&str> = NAMES
        .iter()
        .copied()
        .chain(["rt_sigmas", "rt_sigmas_squared"])
        .collect();
    assert_eq!(names, expected, "the ranker was trained on other inputs");
    let params: Vec<f32> = WEIGHTS
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&bytes| f32::from_le_bytes(bytes))
        .collect();
    let hidden = (params.len() - 1) / (NUM_PRETRAINED_INPUTS + 2);
    assert_eq!(
        params.len(),
        Network::param_count(&[NUM_PRETRAINED_INPUTS, hidden, 1])
    );
    // The weights of the first layer are stored input by input, so the weights of more inputs follow them.
    let first_layer = NUM_PRETRAINED_INPUTS * hidden;
    let num_inputs = num_inputs(with_mobility);
    let mut extended = params[..first_layer].to_vec();
    extended.resize(num_inputs * hidden, 0.0);
    extended.extend_from_slice(&params[first_layer..]);
    Network::new(&[num_inputs, hidden, 1], &extended)
}

/// A small deterministic generator for the random decoys of a fit.
struct Random(u64);

impl Random {
    fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

impl Ranker {
    /// The inputs of a peak before standardisation. With a mobility spread, the mobility inputs follow the pretrained
    /// ones; the rest of the array is zero.
    fn raw_inputs(
        features: &PeakFeatures,
        rt_sigma: f32,
        mobility_sigma: Option<f32>,
    ) -> [f32; MAX_INPUTS] {
        let mut inputs = [0f32; MAX_INPUTS];
        inputs[..NAMES.len()].copy_from_slice(&features.apex.0);
        let rt_error = features.apex.0[RT_ERROR];
        inputs[RT_ERROR] = rt_error.min(RT_CAP_SECONDS);
        let sigmas = (rt_error / rt_sigma).min(RT_CAP_SIGMAS);
        inputs[NAMES.len()] = sigmas;
        inputs[NAMES.len() + 1] = sigmas * sigmas;
        if let (Some(mobility_sigma), Some(mobility)) = (mobility_sigma, features.mobility) {
            let own = &mut inputs[NUM_PRETRAINED_INPUTS..];
            let sigmas = (mobility.0[MOBILITY_ERROR] / mobility_sigma).min(MOBILITY_CAP_SIGMAS);
            own[0] = sigmas;
            own[1] = sigmas * sigmas;
            own[2..].copy_from_slice(&mobility.0[MOBILITY_ERROR + 1..]);
        }
        inputs
    }

    fn num_inputs(&self) -> usize {
        num_inputs(self.mobility_sigma.is_some())
    }

    /// The standardised inputs of a peak, in the first `num_inputs` values.
    fn inputs(&self, features: &PeakFeatures) -> [f32; MAX_INPUTS] {
        let mut inputs = Self::raw_inputs(features, self.rt_sigma, self.mobility_sigma);
        for (value, (mean, spread)) in inputs.iter_mut().zip(&self.scale) {
            *value = ((*value - mean) / spread).clamp(-CLIP, CLIP);
        }
        inputs
    }

    /// The ranker fitted to the peaks of a sample of precursors, or None if the other folds of a fold have fewer than
    /// MIN_EXAMPLES_PER_CLASS precursors of a class. `rt_sigma` is the RT spread of the run in seconds, and
    /// `mobility_sigma` its mobility spread in 1/K0. With a mobility spread the ranker has the mobility inputs, and
    /// every peak needs mobility features.
    pub fn fit(peaks: &Peaks, rt_sigma: f32, mobility_sigma: Option<f32>) -> Option<Self> {
        let rt_sigma = rt_sigma.max(MIN_RT_SIGMA);
        let mobility_sigma = mobility_sigma.map(|sigma| sigma.max(MIN_MOBILITY_SIGMA));
        let num_inputs = num_inputs(mobility_sigma.is_some());
        let num_precursors = peaks.labels.len();
        let decoy_rows: Vec<usize> = (0..num_precursors)
            .filter(|&p| peaks.labels[p] == Label::Decoy)
            .flat_map(|p| peaks.first[p]..peaks.first[p + 1])
            .collect();
        let n = decoy_rows.len().max(1) as f64;
        let scale: Vec<(f32, f32)> = (0..num_inputs)
            .map(|column| {
                let values = || {
                    decoy_rows.iter().map(|&row| {
                        Self::raw_inputs(&peaks.features[row], rt_sigma, mobility_sigma)[column]
                            as f64
                    })
                };
                let mean = values().sum::<f64>() / n;
                let spread = (values().map(|v| (v - mean).powi(2)).sum::<f64>() / n).sqrt();
                (mean as f32, (spread as f32).max(MIN_SPREAD))
            })
            .collect();
        let start = pretrained(mobility_sigma.is_some());
        let mut ranker = Self {
            networks: vec![start.clone(); NUM_FOLDS],
            scale,
            rt_sigma,
            mobility_sigma,
        };
        let inputs: Vec<f32> = peaks
            .features
            .par_iter()
            .flat_map_iter(|f| ranker.inputs(f).into_iter().take(num_inputs))
            .collect();
        let pretrained_value = best_values(&start, &inputs, peaks.first);
        let mut random = Random(SEED);
        for held_out in 0..NUM_FOLDS {
            let fitted =
                |p: &usize| peaks.folds[*p] != held_out && peaks.first[*p + 1] > peaks.first[*p];
            let positives: Vec<usize> = (0..num_precursors)
                .filter(fitted)
                .filter(|&p| peaks.labels[p] == Label::HighConfidence)
                .collect();
            let mut decoys: Vec<usize> = (0..num_precursors)
                .filter(fitted)
                .filter(|&p| peaks.labels[p] == Label::Decoy)
                .collect();
            if positives.len().min(decoys.len()) < MIN_EXAMPLES_PER_CLASS {
                return None;
            }
            decoys.sort_unstable_by(|&a, &b| {
                pretrained_value[b]
                    .total_cmp(&pretrained_value[a])
                    .then(a.cmp(&b))
            });
            let easy = decoys.split_off(HARD_DECOYS.min(decoys.len()));
            let share = RANDOM_DECOYS as f64 / easy.len().max(1) as f64;
            decoys.extend(easy.into_iter().filter(|_| random.uniform() <= share));
            let network = &mut ranker.networks[held_out];
            fit_network(
                network,
                start.params(),
                &Examples::of(&inputs, num_inputs, peaks.first, &positives),
                &Examples::of(&inputs, num_inputs, peaks.first, &decoys),
            );
            println!(
                "Selection ranker, fold {held_out}: fitted on {} high-confidence precursors and {} decoys",
                positives.len(),
                decoys.len(),
            );
        }
        Some(ranker)
    }

    /// The selection scores of peaks of `fold`.
    pub fn scores(&self, features: &[PeakFeatures], fold: usize) -> Vec<f32> {
        let num_inputs = self.num_inputs();
        let inputs: Vec<f32> = features
            .iter()
            .flat_map(|f| self.inputs(f).into_iter().take(num_inputs))
            .collect();
        let mut values = vec![0f32; features.len()];
        self.networks[fold].logits(get_backend(), &inputs, &mut values);
        values
    }
}

/// Per precursor the value of its best peak under `network` (negative infinity without peaks).
fn best_values(network: &Network, inputs: &[f32], first: &[usize]) -> Vec<f32> {
    let mut values = vec![0f32; inputs.len() / network.dims()[0]];
    network.logits(get_backend(), inputs, &mut values);
    first
        .windows(2)
        .map(|rows| {
            values[rows[0]..rows[1]]
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max)
        })
        .collect()
}

/// The peaks of some precursors, precursor `i` with the rows `first[i]..first[i + 1]` of `inputs`.
struct Examples {
    inputs: Vec<f32>,
    num_inputs: usize,
    first: Vec<usize>,
}

impl Examples {
    fn of(inputs: &[f32], num_inputs: usize, first: &[usize], precursors: &[usize]) -> Self {
        let mut rows = Vec::new();
        let mut starts = vec![0];
        for &p in precursors {
            rows.extend_from_slice(&inputs[first[p] * num_inputs..first[p + 1] * num_inputs]);
            starts.push(rows.len() / num_inputs);
        }
        Self {
            inputs: rows,
            num_inputs,
            first: starts,
        }
    }

    /// The inputs of the best peak of each precursor under `network`.
    fn best(&self, network: &Network) -> Vec<f32> {
        let num_inputs = self.num_inputs;
        let mut values = vec![0f32; self.inputs.len() / num_inputs];
        network.logits(get_backend(), &self.inputs, &mut values);
        let mut best = vec![0f32; (self.first.len() - 1) * num_inputs];
        best.par_chunks_mut(num_inputs)
            .zip(self.first.par_windows(2))
            .for_each(|(out, rows)| {
                let row = (rows[0]..rows[1])
                    .max_by(|&a, &b| values[a].total_cmp(&values[b]))
                    .expect("only precursors with peaks are examples");
                out.copy_from_slice(&self.inputs[row * num_inputs..(row + 1) * num_inputs]);
            });
        best
    }
}

/// Adds the gradient of the mean cross entropy of rows that all have one label, times `weight`.
fn add_gradient(network: &Network, rows: &[f32], label: f32, weight: f32, gradient: &mut [f32]) {
    let num_inputs = network.dims()[0];
    let scale = weight / (rows.len() / num_inputs) as f32;
    let parts: Vec<AlignedBuf> = rows
        .par_chunks(CHUNK * num_inputs)
        .map_init(
            || TrainWorkspace::new(network),
            |workspace, rows| {
                let mut part = AlignedBuf::zeros(gradient.len());
                let labels = vec![label; rows.len() / num_inputs];
                network.train_chunk(get_backend(), rows, &labels, scale, workspace, &mut part);
                part
            },
        )
        .collect();
    for part in parts {
        gradient
            .iter_mut()
            .zip(part.iter())
            .for_each(|(g, p)| *g += p);
    }
}

/// The network fitted on from its present weights by Adam, both classes weighing the same, and held near `start`.
fn fit_network(network: &mut Network, start: &[f32], positives: &Examples, negatives: &Examples) {
    let (mut m, mut v) = (vec![0f32; start.len()], vec![0f32; start.len()]);
    for step in 1..=STEPS as i32 {
        // the gradient of a precursor's best peak is that peak's: the other peaks do not move its value
        let mut gradient = vec![0f32; start.len()];
        for (examples, label) in [(positives, 1.0), (negatives, 0.0)] {
            add_gradient(network, &examples.best(network), label, 0.5, &mut gradient);
        }
        let rate = LEARNING_RATE / (1.0 - ADAM_BETA_1.powi(step));
        let correction = (1.0 - ADAM_BETA_2.powi(step)).sqrt();
        network.update(|params| {
            for (i, p) in params.iter_mut().enumerate() {
                let g = gradient[i] + 2.0 * PENALTY * (*p - start[i]);
                m[i] = ADAM_BETA_1 * m[i] + (1.0 - ADAM_BETA_1) * g;
                v[i] = ADAM_BETA_2 * v[i] + (1.0 - ADAM_BETA_2) * g * g;
                *p -= rate * m[i] / (v[i].sqrt() / correction + ADAM_EPS);
            }
        });
    }
}

#[cfg(test)]
mod tests;
