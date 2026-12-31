//! The apex features of the selection ranker, ported from the second stage of alphadiafast (`refine.rs`).
//!
//! A peak is described by measures of its apex cycle: how well the observed fragment intensities agree with the
//! library, how the fragments co-elute, their mass errors, the b and y ladders, the MS1 isotopes and how crowded the
//! scan is. Unlike the dot-product score, most of them do not grow with the intensity of the fragments.
//!
//! They are measured on the fragments that selection extracts, with their library intensities. The ranker was trained
//! on these values, so a change to a feature needs a new training.

use std::sync::{Arc, OnceLock, RwLock};

use numpy::ndarray::Array2;

use crate::constants::{FragmentType, ISOTOPE_SPACING, PROTON_MASS};
use crate::dia_data::Ms1Data;
use crate::packed_observation::add_peak_with_mz;
use crate::precursor::Precursor;
use crate::traits::{DIADataTrait, MobilityFilter, QuadrupoleObservationTrait, ScanFilterOf};

/// The mass error of a fragment is read where it is highest within this many cycles of the apex. The m/z of the
/// traces is not read elsewhere.
pub const MZ_REACH: usize = 1;
/// Cycles on each side of the apex that the elution profile of a peak spans.
const SHAPE: usize = 3;
/// The strongest fragments by library intensity, whose presence and co-elution are counted apart.
const TOP_IONS: usize = 6;
/// A fragment co-elutes with the others where its trace correlates with theirs at least this well.
const COELUTING: f32 = 0.7;
/// The averagine M+1 and M+2 abundances per Dalton of neutral mass, relative to the monoisotopic peak.
const M1_PER_DA: f32 = 0.000536;
const M2_PER_DA: f32 = 0.0000439;
const PPM: f32 = 1e6;

/// The names of the features in the order of `ApexFeatures::values`, as the ranker's inputs name them.
pub const NAMES: [&str; 38] = [
    "apex_rank",
    "ions",
    "cosine",
    "coverage",
    "matched",
    "seen_top",
    "log_intensity",
    "explained",
    "coelution",
    "apex_agreement",
    "centred",
    "contrast",
    "mass_error",
    "ladder_y",
    "ladder_b",
    "rt_error",
    "ms1_mono",
    "ms1_log_intensity",
    "ms1_isotopes",
    "ms1_coelution",
    "ms1_mass_error",
    "length",
    "charge",
    "cosine_apex",
    "cosine_linear",
    "cosine_y",
    "cosine_b",
    "coeluting",
    "coelution_top",
    "mass_bias",
    "mass_spread",
    "signal_to_mean",
    "width_seconds",
    "edge",
    "cosine_gap",
    "ms1_before",
    "log_scan_peaks",
    "log_scan_total",
];
/// The position of `rt_error` (seconds) in `NAMES`, from which the ranker derives its retention time inputs.
pub const RT_ERROR: usize = 15;

/// The apex features of one peak, see `NAMES`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ApexFeatures(pub [f32; NAMES.len()]);

/// Per cycle of a quadrupole observation, the total intensity and the number of the peaks that a scan filter keeps.
type CycleTotals = Arc<OnceLock<Vec<(f32, u32)>>>;

/// The total intensity and the number of peaks of the cycles of the quadrupole observations, each computed once, when
/// a precursor first reads it.
///
/// On data with ion mobility, the peaks of an observation that belong to a precursor depend on its scan filter, so
/// the totals are kept per scan filter. An observation has few of them: one per set of its isolation windows that
/// hold a precursor.
pub struct ScanTotals<T: DIADataTrait> {
    /// per observation, the totals of the scan filters that were read
    observations: Vec<RwLock<Vec<(ScanFilterOf<T>, CycleTotals)>>>,
}

impl<T: DIADataTrait> ScanTotals<T> {
    pub fn new(dia_data: &T) -> Self {
        Self {
            observations: (0..dia_data.quadrupole_observations().len())
                .map(|_| RwLock::new(Vec::new()))
                .collect(),
        }
    }

    /// The totals of the cycles of observation `obs_idx` within `scan_filter`.
    fn of(&self, dia_data: &T, obs_idx: usize, scan_filter: &ScanFilterOf<T>) -> CycleTotals {
        let find = |known: &[(ScanFilterOf<T>, CycleTotals)]| {
            known
                .iter()
                .find(|(filter, _)| filter == scan_filter)
                .map(|(_, totals)| totals.clone())
        };
        let known = find(&self.observations[obs_idx].read().expect("no thread panics"));
        let totals = known.unwrap_or_else(|| {
            let mut known = self.observations[obs_idx]
                .write()
                .expect("no thread panics");
            find(&known).unwrap_or_else(|| {
                known.push((scan_filter.clone(), CycleTotals::default()));
                known[known.len() - 1].1.clone()
            })
        });
        // outside the lock of the observation: other scan filters are not held up by the pass over its peaks
        totals.get_or_init(|| {
            let num_cycles = dia_data.rt_index().len();
            let mut totals = vec![(0.0, 0); num_cycles];
            dia_data.quadrupole_observations()[obs_idx].for_each_peak(
                scan_filter,
                0..dia_data.mz_index().len(),
                0,
                num_cycles,
                |cycle, intensity, _| {
                    totals[cycle].0 += intensity;
                    totals[cycle].1 += 1;
                },
            );
            totals
        });
        totals
    }
}

/// What the features of the peaks of one precursor are measured on.
pub struct PrecursorTraces<'a> {
    pub precursor: &'a Precursor,
    /// the precursor's charge
    pub charge: u8,
    /// fragment traces: [fragment, cycle], the cycles of the run from `cycle_start`
    pub xic: &'a Array2<f32>,
    /// intensity-weighted m/z of `xic`, needed within MZ_REACH cycles of the apexes only
    pub mz: &'a Array2<f32>,
    pub cycle_start: usize,
    /// the ion mobility range of `xic`, in which the MS1 peaks are read too
    pub mobility: MobilityFilter,
    /// MS2 and MS1 mass tolerances in ppm; a feature of a missing mass error is the tolerance
    pub mass_tolerance: f32,
    pub ms1_mass_tolerance: f32,
}

/// Per cycle of the traces, the cosine of the square roots of the library and observed intensities of the fragments
/// summed over the cycle and its neighbours, and the observed sum. Elution peaks are two to three cycles wide.
struct Cosines {
    cosine: Vec<f32>,
    observed: Vec<f32>,
    mean: f32,
    spread: f32,
    mean_observed: f32,
}

fn summed(trace: &[f32], t: usize) -> f32 {
    trace[t.saturating_sub(1)..(t + 2).min(trace.len())]
        .iter()
        .sum()
}

fn cosines(xic: &Array2<f32>, predicted: &[f32], weight: f32) -> Cosines {
    let width = xic.ncols();
    let mut cosine = vec![0f32; width];
    let mut observed = vec![0f32; width];
    for (i, &p) in predicted.iter().enumerate() {
        let trace = xic.row(i);
        let trace = trace
            .as_slice()
            .expect("a row of an owned standard-layout array");
        for t in 0..width {
            let seen = summed(trace, t);
            cosine[t] += (p * seen).sqrt();
            observed[t] += seen;
        }
    }
    for t in 0..width {
        cosine[t] = if observed[t] > 0.0 {
            cosine[t] / (weight * observed[t]).sqrt()
        } else {
            0.0
        };
    }
    let n = width.max(1) as f32;
    let mean = cosine.iter().sum::<f32>() / n;
    let spread = (cosine.iter().map(|c| (c - mean) * (c - mean)).sum::<f32>() / n).sqrt();
    let mean_observed = observed.iter().sum::<f32>() / n;
    Cosines {
        cosine,
        observed,
        mean,
        spread,
        mean_observed,
    }
}

fn correlation(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len() as f32;
    let (mean_a, mean_b) = (a.iter().sum::<f32>() / n, b.iter().sum::<f32>() / n);
    let (mut ab, mut aa, mut bb) = (0.0, 0.0, 0.0);
    for (x, y) in a.iter().zip(b) {
        ab += (x - mean_a) * (y - mean_b);
        aa += (x - mean_a) * (x - mean_a);
        bb += (y - mean_b) * (y - mean_b);
    }
    if aa > 0.0 && bb > 0.0 {
        ab / (aa * bb).sqrt()
    } else {
        0.0
    }
}

/// The longest stretch of consecutive fragment numbers seen.
fn longest_run(seen: &[bool]) -> f32 {
    let (mut best, mut current) = (0, 0);
    for &s in seen {
        current = if s { current + 1 } else { 0 };
        best = best.max(current);
    }
    best as f32
}

/// The MS1 traces of the precursor at M-1, M0, M+1 and M+2 over the MS1 scans around `rt`: the nearest scan and
/// SHAPE scans on each side, clipped to the run. Returns the traces, their m/z and the position of the nearest scan.
fn ms1_traces<O: QuadrupoleObservationTrait>(
    ms1: &Ms1Data<O>,
    scan_filter: &O::ScanFilter,
    mz_index: &crate::mz_index::MZIndex,
    mono_mz: f32,
    charge: u8,
    rt: f32,
    tolerance: f32,
) -> (
    [[f32; 2 * SHAPE + 1]; 4],
    [[f32; 2 * SHAPE + 1]; 4],
    usize,
    usize,
) {
    let scans = ms1.rt_values.len();
    let after = ms1
        .rt_values
        .as_slice()
        .expect("an owned Array1 is contiguous")
        .partition_point(|&t| t < rt);
    let nearest = if after == 0 {
        0
    } else if after == scans || (rt - ms1.rt_values[after - 1]) < (ms1.rt_values[after] - rt) {
        after - 1
    } else {
        after
    };
    let start = nearest.saturating_sub(SHAPE);
    let stop = (nearest + SHAPE + 1).min(scans);
    let mut traces = [[0f32; 2 * SHAPE + 1]; 4];
    let mut mzs = [[0f32; 2 * SHAPE + 1]; 4];
    let spacing = ISOTOPE_SPACING / charge.max(1) as f32;
    for (k, (trace, trace_mz)) in traces.iter_mut().zip(mzs.iter_mut()).enumerate() {
        let mz = mono_mz + (k as f32 - 1.0) * spacing;
        ms1.quadrupole_observation.for_each_peak(
            scan_filter,
            mz_index.tolerance_range(mz, tolerance),
            start,
            stop,
            |scan, intensity, mz_idx| {
                add_peak_with_mz(
                    &mut trace[scan],
                    &mut trace_mz[scan],
                    intensity,
                    mz_index.mz[mz_idx],
                )
            },
        );
    }
    (traces, mzs, nearest - start, stop - start)
}

/// The apex features of the peaks of one precursor with their apexes at the columns `apexes` of the traces, in
/// descending dot-product score.
pub fn apex_features<T: DIADataTrait>(
    dia_data: &T,
    scan_totals: &ScanTotals<T>,
    traces: &PrecursorTraces,
    apexes: &[usize],
) -> Vec<ApexFeatures> {
    let precursor = traces.precursor;
    let predicted = &precursor.fragment_intensity;
    let xic = traces.xic;
    let width = xic.ncols();
    let num_ions = predicted.len();
    let weight: f32 = predicted.iter().sum();
    if num_ions == 0 || weight <= 0.0 || width == 0 {
        return Vec::new();
    }
    let trace = |i: usize| {
        xic.row(i)
            .to_slice()
            .expect("a row of an owned standard-layout array")
    };
    let mut strongest: Vec<usize> = (0..num_ions).collect();
    strongest.sort_unstable_by(|&a, &b| predicted[b].total_cmp(&predicted[a]));
    strongest.truncate(TOP_IONS);
    let Cosines {
        cosine,
        observed,
        mean,
        spread,
        mean_observed,
    } = cosines(xic, predicted, weight);
    let rt = &dia_data.rt_index().rt;
    let cycle_seconds = dia_data.rt_index().delta_t();
    let totals: Vec<CycleTotals> = dia_data
        .select_observations(precursor.mz, MobilityFilter::Any)
        .iter()
        .map(|(obs_idx, scan_filter)| scan_totals.of(dia_data, *obs_idx, scan_filter))
        .collect();
    let ms1 = dia_data.ms1(traces.mobility);
    let mz_index = dia_data.mz_index();
    let neutral = (precursor.mz - PROTON_MASS) * traces.charge as f32;
    let ladder_len = precursor.naa as usize + 1;

    apexes
        .iter()
        .enumerate()
        .map(|(rank, &t)| {
            let around = t.saturating_sub(SHAPE)..(t + SHAPE + 1).min(width);
            let (mut covered, mut matched, mut intensity, mut at_apex) = (0.0, 0usize, 0.0, 0.0);
            let (mut together, mut agreeing, mut together_weight) = (0.0, 0.0, 0.0);
            let mut deviations: Vec<f32> = Vec::with_capacity(num_ions);
            let (mut coeluting, mut together_top) = (0usize, 0.0);
            let (mut bias, mut square) = (0.0, 0.0);
            // library, observed and the root of their product, summed per series (b, y) for cosines of square roots
            let mut series = [[0f32; 3]; 2];
            let (mut apex_product, mut product, mut predicted_square, mut observed_square) =
                (0.0, 0.0, 0.0, 0.0);
            let (mut seen_y, mut seen_b) = (vec![false; ladder_len], vec![false; ladder_len]);
            // the elution profile of the peak: the fragment traces weighted by their library intensities
            let mut profile = [0f32; 2 * SHAPE + 1];
            for (i, &p) in predicted.iter().enumerate() {
                for (slot, &height) in profile.iter_mut().zip(&trace(i)[around.clone()]) {
                    *slot += p * height;
                }
            }
            let local = &profile[..around.len()];
            for (i, &p) in predicted.iter().enumerate() {
                let seen = summed(trace(i), t);
                at_apex += trace(i)[t];
                let fragment_type = precursor.fragment_type[i];
                let is_y = fragment_type == FragmentType::Y;
                if is_y || fragment_type == FragmentType::B {
                    let sums = &mut series[is_y as usize];
                    sums[0] += p;
                    sums[1] += seen;
                    sums[2] += (p * seen).sqrt();
                }
                apex_product += (p * trace(i)[t]).sqrt();
                product += p * seen;
                predicted_square += p * p;
                observed_square += seen * seen;
                if seen <= 0.0 {
                    continue;
                }
                matched += 1;
                covered += p;
                intensity += seen;
                let number = precursor.fragment_number[i] as usize;
                if precursor.fragment_charge[i] == 1 && number < ladder_len {
                    if is_y {
                        seen_y[number] = true;
                    } else if fragment_type == FragmentType::B {
                        seen_b[number] = true;
                    }
                }
                let own = &trace(i)[around.clone()];
                // the fragment against the profile of the others, and whether it is highest where they are
                let others: Vec<f32> = local
                    .iter()
                    .zip(own)
                    .map(|(all, height)| all - p * height)
                    .collect();
                let correlated = correlation(own, &others);
                together += p * correlated;
                coeluting += (correlated >= COELUTING) as usize;
                if strongest.contains(&i) {
                    together_top += correlated;
                }
                together_weight += p;
                let top = (0..own.len())
                    .max_by(|&a, &b| own[a].total_cmp(&own[b]))
                    .expect("the profile spans the apex");
                agreeing += if (around.start + top).abs_diff(t) <= 1 {
                    p
                } else {
                    0.0
                };
                let nearest = (t.saturating_sub(MZ_REACH)..(t + MZ_REACH + 1).min(width))
                    .max_by(|&a, &b| trace(i)[a].total_cmp(&trace(i)[b]))
                    .expect("the apex is a column of the traces");
                let target = precursor.fragment_mz[i];
                let deviation = (traces.mz[[i, nearest]] - target) / target * PPM;
                bias += deviation;
                square += deviation * deviation;
                deviations.push(deviation.abs());
            }
            deviations.sort_unstable_by(|a, b| a.total_cmp(b));
            let cycle = traces.cycle_start + t;
            let (scan_total, scan_peaks) = totals
                .iter()
                .map(|totals| totals.get().expect("the totals are computed when read")[cycle])
                .fold((0.0, 0), |(a, b), (c, d)| (a + c, b + d));
            let series_cosine = |[p, seen, both]: [f32; 3]| {
                if p > 0.0 && seen > 0.0 {
                    both / (p * seen).sqrt()
                } else {
                    0.0
                }
            };
            let mean_deviation = if matched > 0 {
                bias / matched as f32
            } else {
                0.0
            };
            let centre_height = profile[t - around.start];
            let half = local
                .iter()
                .filter(|&&height| height > 0.0 && height >= centre_height / 2.0)
                .count();
            let other = apexes
                .iter()
                .filter(|&&a| a.abs_diff(t) > 1)
                .map(|&a| cosine[a])
                .fold(0.0, f32::max);
            let highest = local.iter().copied().fold(0.0, f32::max);

            // MS1: the monoisotopic peak and two isotopes around the apex, and a peak one isotope below
            let (mut ms1_found, mut ms1_before, mut ms1_isotopes, mut ms1_coelution) =
                ([0f32; 3], 0.0, 0.0, 0.0);
            let mut ms1_mass_error = traces.ms1_mass_tolerance;
            if let Some((ms1, scan_filter)) = &ms1 {
                let (envelope, envelope_mz, centre, ms1_width) = ms1_traces(
                    ms1,
                    scan_filter,
                    mz_index,
                    precursor.mz,
                    traces.charge,
                    rt[cycle],
                    traces.ms1_mass_tolerance,
                );
                let near = centre.saturating_sub(1)..(centre + 2).min(ms1_width);
                ms1_before = envelope[0][near.clone()].iter().sum();
                ms1_found = [1, 2, 3].map(|k| envelope[k][near.clone()].iter().sum());
                let m1 = M1_PER_DA * neutral;
                let averagine = [1.0, m1, m1 * m1 / 2.0 + M2_PER_DA * neutral];
                let norm = |v: &[f32; 3]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
                if ms1_found[0] > 0.0 {
                    ms1_isotopes = ms1_found
                        .iter()
                        .zip(&averagine)
                        .map(|(a, b)| a * b)
                        .sum::<f32>()
                        / (norm(&ms1_found) * norm(&averagine));
                    let mono_at = near
                        .clone()
                        .max_by(|&a, &b| envelope[1][a].total_cmp(&envelope[1][b]))
                        .expect("the MS1 slice holds the nearest scan");
                    ms1_mass_error =
                        ((envelope_mz[1][mono_at] - precursor.mz) / precursor.mz * PPM).abs();
                }
                // where the fragment traces are cut by the run's start or end, the MS1 trace is cut alike
                if ms1_width == around.len() {
                    ms1_coelution = correlation(&envelope[1][..ms1_width], local);
                }
            }

            let num_ions = num_ions as f32;
            ApexFeatures([
                rank as f32,
                num_ions,
                cosine[t],
                covered / weight,
                matched as f32 / num_ions,
                strongest
                    .iter()
                    .filter(|&&i| summed(trace(i), t) > 0.0)
                    .count() as f32
                    / strongest.len() as f32,
                (1.0 + intensity).log10(),
                if scan_total > 0.0 {
                    at_apex / scan_total
                } else {
                    0.0
                },
                if together_weight > 0.0 {
                    together / together_weight
                } else {
                    0.0
                },
                if together_weight > 0.0 {
                    agreeing / together_weight
                } else {
                    0.0
                },
                if highest > 0.0 {
                    centre_height / highest
                } else {
                    0.0
                },
                if spread > 0.0 {
                    (cosine[t] - mean) / spread
                } else {
                    0.0
                },
                if deviations.is_empty() {
                    traces.mass_tolerance
                } else {
                    deviations[deviations.len() / 2]
                },
                longest_run(&seen_y),
                longest_run(&seen_b),
                (rt[cycle] - precursor.rt).abs(),
                (ms1_found[0] > 0.0) as u8 as f32,
                (1.0 + ms1_found[0]).log10(),
                ms1_isotopes,
                ms1_coelution,
                ms1_mass_error,
                precursor.naa as f32,
                traces.charge as f32,
                if at_apex > 0.0 {
                    apex_product / (weight * at_apex).sqrt()
                } else {
                    0.0
                },
                if observed_square > 0.0 {
                    product / (predicted_square * observed_square).sqrt()
                } else {
                    0.0
                },
                series_cosine(series[1]),
                series_cosine(series[0]),
                coeluting as f32 / num_ions,
                together_top / strongest.len() as f32,
                mean_deviation,
                if matched > 0 {
                    (square / matched as f32 - mean_deviation * mean_deviation)
                        .max(0.0)
                        .sqrt()
                } else {
                    traces.mass_tolerance
                },
                if mean_observed > 0.0 {
                    (observed[t] / mean_observed + 1.0).ln()
                } else {
                    0.0
                },
                half as f32 * cycle_seconds,
                if highest > 0.0 {
                    local[0].max(local[local.len() - 1]) / highest
                } else {
                    0.0
                },
                cosine[t] - other,
                if ms1_before + ms1_found[0] > 0.0 {
                    ms1_before / (ms1_before + ms1_found[0])
                } else {
                    0.0
                },
                (1.0 + scan_peaks as f32).log10(),
                (1.0 + scan_total).log10(),
            ])
        })
        .collect()
}

#[cfg(test)]
mod tests;
