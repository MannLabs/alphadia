//! Non-negative least squares of one mixed spectrum with an intensity-dependent noise model, and the gain in fit of one
//! candidate given its competitors. `OWN_EVIDENCE.md` gives the model.

use std::ops::Range;

/// Reweighting steps of the fit. The weights depend on the fitted intensities, which settle within a few steps.
const MAX_REWEIGHTINGS: usize = 12;
/// Coordinate-descent sweeps between two reweightings.
const SWEEPS: usize = 4;
/// The fit stops when no abundance changes by more than this share of itself.
const RELATIVE_CONVERGENCE: f64 = 1e-3;

/// Relative error of the predicted library intensities, about the spread of strong ions around their prediction in
/// confident peptides without competitors.
const LIBRARY_ERROR: f64 = 0.3;

/// Variance of an observed ion intensity `x`: `limit^2 + limit x + (LIBRARY_ERROR x)^2`, for the detection limit, the
/// ion counting and the library. The faintest peaks are a few ions, so the detection limit is also the scale of the
/// counting noise.
#[derive(Debug, Clone, Copy)]
pub struct NoiseModel {
    detection_limit: f64,
}

impl NoiseModel {
    pub fn new(detection_limit: f64) -> Self {
        Self { detection_limit }
    }

    /// The inverse variance at the larger of both intensities. The cost of a row is thus at most `1 / LIBRARY_ERROR^2`,
    /// for foreign signal on an ion as well as for a predicted ion that is absent.
    pub fn weight(&self, observed: f64, fitted: f64) -> f64 {
        let (limit, x) = (self.detection_limit, observed.max(fitted));
        1.0 / (limit * limit + limit * x + LIBRARY_ERROR * LIBRARY_ERROR * x * x)
    }
}

/// The library intensity of a spectrum in a row.
#[derive(Debug, Clone, Copy)]
struct Ion {
    row: usize,
    library: f64,
}

/// The observed ions around one candidate and the library spectra that can explain them.
///
/// A row is one ion signal, observed or not. Column 0 is the candidate, the other columns are its competitors. Most rows
/// have an ion of one or two columns only, so each column holds just its own ions.
#[derive(Debug, Clone)]
pub struct MixedSpectrum {
    /// Observed intensity of each row, 0 for an ion without signal
    observed: Vec<f64>,
    /// The ions with library intensity, by column and then by row
    ions: Vec<Ion>,
    /// The ions of column `k` are `ions[starts[k]..starts[k + 1]]`.
    starts: Vec<usize>,
}

impl MixedSpectrum {
    /// `ions` holds the (row, column, library intensity) of each ion, by row. The ions of one column in one row add up.
    pub fn new(observed: Vec<f64>, ions: &[(usize, usize, f64)], num_columns: usize) -> Self {
        let mut sizes = vec![0; num_columns];
        ions.iter().for_each(|&(_, k, _)| sizes[k] += 1);
        let mut columns: Vec<Vec<Ion>> = sizes.into_iter().map(Vec::with_capacity).collect();
        for &(row, k, library) in ions.iter().filter(|(_, _, library)| *library > 0.0) {
            match columns[k].last_mut() {
                Some(last) if last.row == row => last.library += library,
                _ => columns[k].push(Ion { row, library }),
            }
        }
        let mut starts = vec![0];
        starts.extend(columns.iter().scan(0, |stop, column| {
            *stop += column.len();
            Some(*stop)
        }));
        Self {
            observed,
            ions: columns.concat(),
            starts,
        }
    }

    fn num_columns(&self) -> usize {
        self.starts.len() - 1
    }

    fn range(&self, column: usize) -> Range<usize> {
        self.starts[column]..self.starts[column + 1]
    }

    /// The share of the evidence for the candidate that remains next to its competitors, from 0 (the competitors
    /// explain its signal) to about 1 (they do not). 1 if there is no evidence that they could take.
    pub fn own_evidence(&self, noise: &NoiseModel) -> f64 {
        let start = self.median_abundances();
        let alone = self.evidence(1, noise, &start);
        if alone <= 0.0 {
            return 1.0;
        }
        self.evidence(self.num_columns(), noise, &start) / alone
    }

    /// The abundance of the candidate in the fit with all competitors.
    pub fn abundance(&self, noise: &NoiseModel) -> f64 {
        let mut abundance = self.median_abundances();
        self.fit(0..self.num_columns(), noise, &mut abundance);
        abundance[0]
    }

    /// The evidence for the candidate next to the other columns before `stop`: how much it improves the fit, in units of
    /// the noise variance (twice the log likelihood ratio). It is the cost of the best fit without the candidate minus
    /// the cost of the best fit with it.
    fn evidence(&self, stop: usize, noise: &NoiseModel, start: &[f64]) -> f64 {
        let mut without = start.to_vec();
        let cost_without = self.fit(1..stop, noise, &mut without);

        // The weights depend on the fit, so the cost can have two minima. One start gives the signal to the
        // competitors, the other one to each spectrum by its own ions.
        without[0] = 0.0;
        let cost_from_competitors = self.fit(0..stop, noise, &mut without);
        let cost_from_medians = self.fit(0..stop, noise, &mut start.to_vec());

        cost_without - cost_from_competitors.min(cost_from_medians)
    }

    /// Fits the abundances of the columns `active` in place and returns the cost of the fit.
    fn fit(&self, active: Range<usize>, noise: &NoiseModel, abundance: &mut [f64]) -> f64 {
        let mut fitted = vec![0.0; self.observed.len()];
        for k in active.clone() {
            for ion in &self.ions[self.range(k)] {
                fitted[ion.row] += abundance[k] * ion.library;
            }
        }
        let mut weights = vec![0.0; self.observed.len()];
        // weight times library intensity of each ion, and the sum of its product with the library intensity by column
        let mut weighted = vec![0.0; self.ions.len()];
        let mut squares = vec![0.0; self.num_columns()];
        for _ in 0..MAX_REWEIGHTINGS {
            for (weight, (&y, &m)) in weights.iter_mut().zip(self.observed.iter().zip(&fitted)) {
                *weight = noise.weight(y, m);
            }
            for k in active.clone() {
                let ions = self.ions[self.range(k)].iter();
                squares[k] = 0.0;
                for (ion, weighted) in ions.zip(&mut weighted[self.range(k)]) {
                    *weighted = weights[ion.row] * ion.library;
                    squares[k] += *weighted * ion.library;
                }
            }
            let mut largest_change = 0.0f64;
            for _ in 0..SWEEPS {
                for k in active.clone() {
                    let ions = &self.ions[self.range(k)];
                    let numerator: f64 = (ions.iter().zip(&weighted[self.range(k)]))
                        .map(|(ion, weighted)| {
                            let own = abundance[k] * ion.library;
                            weighted * (self.observed[ion.row] - fitted[ion.row] + own)
                        })
                        .sum();
                    let updated = if squares[k] > 0.0 {
                        (numerator / squares[k]).max(0.0)
                    } else {
                        0.0
                    };
                    let change = updated - abundance[k];
                    if change != 0.0 {
                        for ion in ions {
                            fitted[ion.row] += change * ion.library;
                        }
                        largest_change = largest_change
                            .max(change.abs() / (updated + abundance[k] + noise.detection_limit));
                        abundance[k] = updated;
                    }
                }
            }
            if largest_change < RELATIVE_CONVERGENCE {
                break;
            }
        }
        self.observed
            .iter()
            .zip(&fitted)
            .map(|(&y, &m)| {
                let m = m.max(0.0);
                (y - m) * (y - m) * noise.weight(y, m)
            })
            .sum()
    }

    /// The library-weighted median of `observed / library` of each column.
    fn median_abundances(&self) -> Vec<f64> {
        let mut ratios: Vec<(f64, f64)> = Vec::new();
        (0..self.num_columns())
            .map(|k| {
                let ions = self.ions[self.range(k)].iter();
                ratios.clear();
                ratios.extend(ions.map(|ion| (self.observed[ion.row] / ion.library, ion.library)));
                ratios.sort_by(|a, b| a.0.total_cmp(&b.0));
                let half = ratios.iter().map(|(_, s)| s).sum::<f64>() / 2.0;
                let mut below = 0.0;
                ratios
                    .iter()
                    .find(|(_, s)| {
                        below += s;
                        below >= half
                    })
                    .map_or(0.0, |&(ratio, _)| ratio)
            })
            .collect()
    }
}
