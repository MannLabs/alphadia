use super::precursor::{
    correct_precursor_drift, correct_precursor_drift_in_rounds, fill_missing, half_sample_mode,
    reference_runs, PrecursorDriftParameters, PrecursorDriftSummary, QuantileBins,
    REFERENCE_LEVEL_ROUNDS,
};

/// The tests use a table ten times smaller than a real study and parameters scaled to it: the
/// same grid of 8 mass bins by 10 RT bins as the defaults, with 12 instead of 125 reference
/// precursors per cell. `bench_corrects_a_study_of_realistic_size` runs the default parameters on
/// 30,000 precursors.
const N_PRECURSORS: usize = 3_000;
const PARAMETERS: PrecursorDriftParameters = PrecursorDriftParameters {
    points_per_cell: 12,
    n_mass_bins: 8,
    min_rt_bins_per_mass_bin: 10,
    sigma_rt: 1.0,
    sigma_mass: 1.0,
    min_points_per_cell: 3,
    min_reference_per_run: 20,
    // fills every mass bin, as the default
    min_reference_precursors: 8 * 10 * 12,
};
const GRADIENT_SECONDS: f64 = 1500.0;
const MASS_LOW: f64 = 800.0;
const MASS_HIGH: f64 = 4000.0;
const LEVEL_LOW_LOG2: f64 = 10.0;
const LEVEL_SPREAD_LOG2: f64 = 10.0;
/// Noise of every cell, in log2. Lower than between replicate runs of a low-input sample (0.4),
/// so that the 12 precursors of a cell locate the drift better than 125 do at 0.4 and few draws
/// give a stable mean.
const NOISE_SD_LOG2: f64 = 0.08;
/// Noise of the benchmark of realistic size.
const REALISTIC_NOISE_SD_LOG2: f64 = 0.4;
const REALISTIC_N_PRECURSORS: usize = 30_000;
/// Drift between the two conditions at the end of the gradient for the heaviest precursors.
const DRIFT_LOG2: f64 = 0.8;
/// Minimum share of the drift removed, averaged over `N_SEEDS` draws of the noise. Over 48 draws
/// the mean is 0.95 with complete tables and 0.92 with cells missing; the average measures the
/// bias of the estimate.
const MIN_REMOVED_SHARE: f64 = 0.9;
const N_SEEDS: u64 = 4;
/// Maximum root mean square difference between the applied correction and the drift, in log2.
const MAX_CORRECTION_ERROR_LOG2: f64 = 0.05;
/// Runs of the partial-reference tests: three per condition, as in a small study.
const N_PARTIAL_RUNS: usize = 6;
/// Quantified precursors of the near-blank run, fewer than `min_reference_per_run`.
const N_BLANK_RUN_PRECURSORS: usize = 10;
const MISSING_SHARE: f64 = 0.4;
/// The tests of rows missing at random require more reference precursors than the ~1,630 of
/// `N_PRECURSORS` quantified in four of six runs at `MISSING_SHARE` and fewer than the ~2,460 in
/// three, so that the reference holds the precursors quantified in half of the runs, most of them
/// partial rows, and the reference-level rounds are exercised.
const PARTIAL_ROW_MIN_REFERENCE_PRECURSORS: usize = 2_000;
const PARTIAL_ROW_REFERENCE_RUNS: usize = 3;
/// Missing cells of the test with a share of complete rows that is too small: of `N_PRECURSORS`
/// at this share ~140 are quantified in every run and ~700 in five of six.
const SPARSE_MISSING_SHARE: f64 = 0.4;
/// Missing cells that leave fewer than the default reference precursors complete when they are
/// spread over many runs: ~365 of `N_PRECURSORS` are quantified in all `N_COHORT_RUNS`.
const COHORT_MISSING_SHARE: f64 = 0.1;
const N_COHORT_RUNS: usize = 20;
/// Runs of the realistic cohort of the benchmark: ~440 of `REALISTIC_N_PRECURSORS` are
/// quantified in all of them.
const REALISTIC_N_COHORT_RUNS: usize = 40;
/// Missing cells of the complete-row test: ~1,590 of `N_PRECURSORS` stay complete.
const FEW_MISSING_SHARE: f64 = 0.1;
/// With no minimum, the reference always holds the precursors quantified in every run.
const COMPLETE_ROWS_ONLY: usize = 0;
/// Draws of the tests with missing cells; their shares scatter more than those of complete
/// tables.
const N_MISSING_SEEDS: u64 = 8;
/// Maximum shortfall of the mean removed share with missing cells against the complete tables of
/// the same draws. Over 48 draws the shortfall is 0.015: the half-sample mode under-corrects a
/// little on the deviations of incomplete rows.
const MAX_MISSING_SHORTFALL: f64 = 0.05;
/// Minimum gain of the alternating estimate over a single round with missing cells. A single
/// round measures the deviations of incomplete rows from biased reference levels: 0.85 against 0.93
/// over 48 draws.
const MIN_ROUNDS_GAIN: f64 = 0.04;
/// The rounds of the alternating estimate never stop early.
const NEVER_STOP: f64 = -1.0;
/// Agreement of between-run log2 ratios of two estimates that must be equal.
const RATIO_TOLERANCE_LOG2: f64 = 1e-9;

/// SplitMix64 with Box-Muller normal draws.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }

    /// Uniform in `(0, 1)`.
    fn uniform(&mut self) -> f64 {
        ((self.next() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        (-2.0 * self.uniform().ln()).sqrt() * (std::f64::consts::TAU * self.uniform()).cos()
    }
}

/// Run-major precursor tables of `n_runs` runs. The even runs drift up along the RT, the odd
/// runs down, in proportion to the relative mass of the precursor: a drift confounded with the
/// condition that one factor per run cannot remove.
struct Tables {
    n_runs: usize,
    n_precursors: usize,
    intensity: Vec<f64>,
    rt: Vec<f64>,
    mass: Vec<f64>,
    /// Log2 drift of every cell.
    drift: Vec<f64>,
    parameters: PrecursorDriftParameters,
}

impl Tables {
    fn new(n_runs: usize, n_precursors: usize, seed: u64) -> Self {
        Self::generate(n_runs, n_precursors, seed, NOISE_SD_LOG2, PARAMETERS)
    }

    fn generate(
        n_runs: usize,
        n_precursors: usize,
        seed: u64,
        noise_sd_log2: f64,
        parameters: PrecursorDriftParameters,
    ) -> Self {
        let mut random = Random(seed);
        let rt: Vec<f64> = (0..n_precursors)
            .map(|_| random.uniform() * GRADIENT_SECONDS)
            .collect();
        let mass: Vec<f64> = (0..n_precursors)
            .map(|_| MASS_LOW + random.uniform() * (MASS_HIGH - MASS_LOW))
            .collect();
        let level: Vec<f64> = (0..n_precursors)
            .map(|_| LEVEL_LOW_LOG2 + random.uniform() * LEVEL_SPREAD_LOG2)
            .collect();
        let mut intensity = Vec::with_capacity(n_runs * n_precursors);
        let mut drift = Vec::with_capacity(n_runs * n_precursors);
        for run in 0..n_runs {
            let sign = if run % 2 == 0 { 0.5 } else { -0.5 };
            for precursor in 0..n_precursors {
                let cell_drift = sign
                    * DRIFT_LOG2
                    * (rt[precursor] / GRADIENT_SECONDS)
                    * ((mass[precursor] - MASS_LOW) / (MASS_HIGH - MASS_LOW));
                drift.push(cell_drift);
                intensity
                    .push((level[precursor] + cell_drift + random.normal() * noise_sd_log2).exp2());
            }
        }
        Self {
            n_runs,
            n_precursors,
            intensity,
            rt: rt.repeat(n_runs),
            mass,
            drift,
            parameters,
        }
    }

    fn with_min_reference_precursors(mut self, min_reference_precursors: usize) -> Self {
        self.parameters.min_reference_precursors = min_reference_precursors;
        self
    }

    fn correct(&self) -> (Vec<f64>, PrecursorDriftSummary) {
        self.correct_with(&self.intensity, &self.rt)
    }

    fn correct_with(&self, intensity: &[f64], rt: &[f64]) -> (Vec<f64>, PrecursorDriftSummary) {
        let mut corrected = intensity.to_vec();
        let summary = correct_precursor_drift(
            &mut corrected,
            rt,
            &self.mass,
            self.n_runs,
            &self.parameters,
        );
        (corrected, summary)
    }

    fn correct_in_rounds(&self, rounds: usize, tolerance: f64) -> Vec<f64> {
        let mut corrected = self.intensity.clone();
        correct_precursor_drift_in_rounds(
            &mut corrected,
            &self.rt,
            &self.mass,
            self.n_runs,
            &self.parameters,
            rounds,
            tolerance,
        );
        corrected
    }

    /// Marks `share` of the cells, drawn at random, as missing.
    fn drop_at_random(&mut self, share: f64, seed: u64) {
        let mut random = Random(seed);
        for value in self.intensity.iter_mut() {
            if random.uniform() < share {
                *value = 0.0;
            }
        }
    }

    /// Log2 correction of every cell, NaN where the cell is missing.
    fn applied(&self, corrected: &[f64]) -> Vec<f64> {
        self.intensity
            .iter()
            .zip(corrected)
            .map(|(before, after)| (before / after).log2())
            .collect()
    }

    /// Applied correction and the drift visible against `runs`, over the quantified cells of
    /// `runs`, both centred per run. The visible drift of a cell is its drift minus the mean drift
    /// of its precursor over `runs`.
    fn applied_and_drift(&self, corrected: &[f64], runs: &[usize]) -> (Vec<f64>, Vec<f64>) {
        let n = self.n_precursors;
        let applied = self.applied(corrected);
        let mean_drift: Vec<f64> = (0..n)
            .map(|precursor| {
                runs.iter()
                    .map(|&run| self.drift[run * n + precursor])
                    .sum::<f64>()
                    / runs.len() as f64
            })
            .collect();
        let (mut all_applied, mut all_drift) = (Vec::new(), Vec::new());
        for &run in runs {
            let cells: Vec<usize> = (run * n..(run + 1) * n)
                .filter(|&cell| applied[cell].is_finite())
                .collect();
            let run_applied: Vec<f64> = cells.iter().map(|&cell| applied[cell]).collect();
            let run_drift: Vec<f64> = cells
                .iter()
                .map(|&cell| self.drift[cell] - mean_drift[cell % n])
                .collect();
            all_applied.extend(centred(&run_applied));
            all_drift.extend(centred(&run_drift));
        }
        (all_applied, all_drift)
    }

    /// Share of the drift that is removed in `runs`: the least squares coefficient of the applied
    /// correction on the visible drift, over the quantified cells.
    fn removed_share(&self, corrected: &[f64], runs: &[usize]) -> f64 {
        let (applied, truth) = self.applied_and_drift(corrected, runs);
        let along: f64 = applied.iter().zip(&truth).map(|(a, t)| a * t).sum();
        along / truth.iter().map(|t| t * t).sum::<f64>()
    }

    /// Root mean square difference between the applied correction and the visible drift in
    /// `runs`.
    fn correction_error(&self, corrected: &[f64], runs: &[usize]) -> f64 {
        let (applied, truth) = self.applied_and_drift(corrected, runs);
        let squared: f64 = applied
            .iter()
            .zip(&truth)
            .map(|(a, t)| (a - t).powi(2))
            .sum();
        (squared / truth.len() as f64).sqrt()
    }

    fn all_runs(&self) -> Vec<usize> {
        (0..self.n_runs).collect()
    }

    fn mean_log2(&self, values: &[f64], run: usize) -> f64 {
        let run_values: Vec<f64> = values[run * self.n_precursors..(run + 1) * self.n_precursors]
            .iter()
            .filter(|value| **value > 0.0)
            .map(|value| value.log2())
            .collect();
        run_values.iter().sum::<f64>() / run_values.len() as f64
    }
}

fn centred(values: &[f64]) -> Vec<f64> {
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    values.iter().map(|value| value - mean).collect()
}

/// Mean removed share over `N_SEEDS` draws of `n_runs` runs; asserts the correction error of
/// every draw.
fn mean_removed_share(n_runs: usize) -> f64 {
    let mut total = 0.0;
    for seed in 0..N_SEEDS {
        let tables = Tables::new(n_runs, N_PRECURSORS, seed);

        let (corrected, summary) = tables.correct();

        assert!(summary.corrected.iter().all(|&corrected| corrected));
        let runs = tables.all_runs();
        let error = tables.correction_error(&corrected, &runs);
        assert!(
            error < MAX_CORRECTION_ERROR_LOG2,
            "{n_runs} runs, seed {seed}: error {error:.3}"
        );
        total += tables.removed_share(&corrected, &runs);
    }
    total / N_SEEDS as f64
}

#[test]
fn test_removes_the_rt_and_mass_dependent_drift_of_three_and_five_runs() {
    for n_runs in [3, 5] {
        let share = mean_removed_share(n_runs);

        assert!(
            share >= MIN_REMOVED_SHARE,
            "{n_runs} runs: removed {share:.3}"
        );
    }
}

#[test]
fn test_corrects_two_runs() {
    let share = mean_removed_share(2);

    assert!(share >= MIN_REMOVED_SHARE, "removed {share:.3}");
}

#[test]
fn test_uses_all_mass_bins_for_a_large_reference() {
    let tables = Tables::new(3, N_PRECURSORS, 0);

    let (_, summary) = tables.correct();

    assert_eq!(summary.n_mass_bins, PARAMETERS.n_mass_bins);
}

#[test]
fn test_leaves_a_single_run_unchanged() {
    let tables = Tables::new(1, N_PRECURSORS, 0);

    let (corrected, summary) = tables.correct();

    assert_eq!(summary.corrected, vec![false]);
    assert_eq!(summary.max_abs_correction, vec![0.0]);
    assert_eq!(corrected, tables.intensity);
}

#[test]
fn test_leaves_runs_with_too_few_reference_precursors_unchanged() {
    let tables = Tables::new(3, PARAMETERS.min_reference_per_run - 1, 0);

    let (corrected, summary) = tables.correct();

    assert!(summary.corrected.iter().all(|&corrected| !corrected));
    assert_eq!(corrected, tables.intensity);
}

#[test]
fn test_uses_fewer_mass_bins_when_the_reference_is_small() {
    // 500 references fill 10 RT bins of 12 precursors in 4 mass bins only
    let tables = Tables::new(3, 500, 0);

    let (_, summary) = tables.correct();

    assert_eq!(summary.n_mass_bins, 4);
}

#[test]
fn test_keeps_missing_cells_missing_and_the_level_of_every_run() {
    let mut tables = Tables::new(3, N_PRECURSORS, 0);
    for precursor in (0..N_PRECURSORS).step_by(5) {
        tables.intensity[precursor] = 0.0;
    }
    tables.intensity[1] = f64::NAN;

    let (corrected, _) = tables.correct();

    for precursor in (0..N_PRECURSORS).step_by(5) {
        assert_eq!(corrected[precursor], 0.0);
    }
    assert!(corrected[1].is_nan());
    for run in 0..tables.n_runs {
        let before = tables.mean_log2(&tables.intensity, run);
        let after = tables.mean_log2(&corrected, run);
        assert!(
            (before - after).abs() < 1e-9,
            "run {run}: {before} vs {after}"
        );
    }
}

#[test]
fn test_places_a_precursor_without_rt_at_its_mean_rt() {
    // the RT is the same in every run, so the mean RT over the other runs is the RT itself
    let tables = Tables::new(3, N_PRECURSORS, 0);
    let mut rt = tables.rt.clone();
    rt[N_PRECURSORS - 1] = f64::NAN;

    let (with_rt, _) = tables.correct();
    let (without_rt, _) = tables.correct_with(&tables.intensity, &rt);

    assert_eq!(with_rt, without_rt);
}

#[test]
fn test_complete_data_gives_the_between_run_ratios_of_a_single_round() {
    let tables = Tables::new(N_PARTIAL_RUNS, N_PRECURSORS, 0);

    let single_round = tables.correct_in_rounds(1, NEVER_STOP);
    let all_rounds = tables.correct_in_rounds(REFERENCE_LEVEL_ROUNDS, NEVER_STOP);

    // a function of the precursor common to all runs leaves every between-run ratio unchanged
    let difference: Vec<f64> = tables
        .applied(&all_rounds)
        .iter()
        .zip(tables.applied(&single_round))
        .map(|(all, single)| all - single)
        .collect();
    for (cell, value) in difference.iter().enumerate() {
        let first_run = difference[cell % tables.n_precursors];
        assert!(
            (value - first_run).abs() < RATIO_TOLERANCE_LOG2,
            "cell {cell}: {value} vs {first_run}"
        );
    }
}

#[test]
fn test_leaves_a_near_blank_run_uncorrected_and_corrects_the_others() {
    let other_runs: Vec<usize> = (1..N_PARTIAL_RUNS).collect();
    let mut total = 0.0;
    for seed in 0..N_SEEDS {
        let mut tables = Tables::new(N_PARTIAL_RUNS, N_PRECURSORS, seed);
        tables.intensity[N_BLANK_RUN_PRECURSORS..N_PRECURSORS].fill(0.0);

        let (corrected, summary) = tables.correct();

        assert_eq!(summary.reference_runs, N_PARTIAL_RUNS - 1);
        assert!(!summary.corrected[0]);
        assert_eq!(summary.max_abs_correction[0], 0.0);
        assert_eq!(corrected[..N_PRECURSORS], tables.intensity[..N_PRECURSORS]);
        assert!(summary.corrected[1..].iter().all(|&corrected| corrected));
        let error = tables.correction_error(&corrected, &other_runs);
        assert!(
            error < MAX_CORRECTION_ERROR_LOG2,
            "seed {seed}: error {error:.3}"
        );
        total += tables.removed_share(&corrected, &other_runs);
    }
    let share = total / N_SEEDS as f64;

    assert!(share >= MIN_REMOVED_SHARE, "removed {share:.3}");
}

#[test]
fn test_removes_the_drift_with_cells_missing_at_random_as_from_complete_data() {
    let mut complete_total = 0.0;
    let mut missing_total = 0.0;
    for seed in 0..N_MISSING_SEEDS {
        let complete = Tables::new(N_PARTIAL_RUNS, N_PRECURSORS, seed)
            .with_min_reference_precursors(PARTIAL_ROW_MIN_REFERENCE_PRECURSORS);
        let mut missing = Tables::new(N_PARTIAL_RUNS, N_PRECURSORS, seed)
            .with_min_reference_precursors(PARTIAL_ROW_MIN_REFERENCE_PRECURSORS);
        missing.drop_at_random(MISSING_SHARE, seed + N_MISSING_SEEDS);
        let runs = complete.all_runs();

        let (complete_corrected, _) = complete.correct();
        let (missing_corrected, summary) = missing.correct();

        assert_eq!(summary.reference_runs, PARTIAL_ROW_REFERENCE_RUNS);
        assert!(summary.corrected.iter().all(|&corrected| corrected));
        let error = missing.correction_error(&missing_corrected, &runs);
        assert!(
            error < MAX_CORRECTION_ERROR_LOG2,
            "seed {seed}: error {error:.3}"
        );
        complete_total += complete.removed_share(&complete_corrected, &runs);
        missing_total += missing.removed_share(&missing_corrected, &runs);
    }
    let complete_share = complete_total / N_MISSING_SEEDS as f64;
    let missing_share = missing_total / N_MISSING_SEEDS as f64;

    assert!(
        missing_share >= MIN_REMOVED_SHARE,
        "removed {missing_share:.3}"
    );
    assert!(
        complete_share - missing_share < MAX_MISSING_SHORTFALL,
        "removed {missing_share:.3} with missing cells, {complete_share:.3} without"
    );
}

#[test]
fn test_the_rounds_remove_the_bias_of_rows_missing_in_some_runs() {
    let mut single_total = 0.0;
    let mut rounds_total = 0.0;
    for seed in 0..N_MISSING_SEEDS {
        let mut tables = Tables::new(N_PARTIAL_RUNS, N_PRECURSORS, seed)
            .with_min_reference_precursors(PARTIAL_ROW_MIN_REFERENCE_PRECURSORS);
        tables.drop_at_random(MISSING_SHARE, seed + N_MISSING_SEEDS);
        let runs = tables.all_runs();

        let single_round = tables.correct_in_rounds(1, NEVER_STOP);
        let (all_rounds, _) = tables.correct();

        single_total += tables.removed_share(&single_round, &runs);
        rounds_total += tables.removed_share(&all_rounds, &runs);
    }
    let gain = (rounds_total - single_total) / N_MISSING_SEEDS as f64;

    assert!(gain >= MIN_ROUNDS_GAIN, "gain {gain:.3}");
}

#[test]
fn test_uses_the_complete_rows_when_enough_precursors_are_complete() {
    let mut tables = Tables::new(N_PARTIAL_RUNS, N_PRECURSORS, 0);
    tables.drop_at_random(FEW_MISSING_SHARE, N_SEEDS);

    let (corrected, summary) = tables.correct();
    let (complete_rows_corrected, complete_rows_summary) = tables
        .with_min_reference_precursors(COMPLETE_ROWS_ONLY)
        .correct();

    assert_eq!(summary.reference_runs, N_PARTIAL_RUNS);
    assert_eq!(complete_rows_summary.reference_runs, N_PARTIAL_RUNS);
    assert_eq!(corrected, complete_rows_corrected);
}

/// Mean removed share over `n_seeds` draws of `n_runs` runs with `missing_share` of the cells
/// missing at random and the default reference; asserts that fewer runs than all are required,
/// that every run is corrected and the correction error of every draw.
fn mean_removed_share_with_too_few_complete_rows(
    n_runs: usize,
    missing_share: f64,
    n_seeds: u64,
) -> f64 {
    let mut total = 0.0;
    for seed in 0..n_seeds {
        let mut tables = Tables::new(n_runs, N_PRECURSORS, seed);
        tables.drop_at_random(missing_share, seed + n_seeds);
        let runs = tables.all_runs();

        let (corrected, summary) = tables.correct();

        assert!(
            summary.reference_runs < n_runs,
            "seed {seed}: {} of {n_runs} runs",
            summary.reference_runs
        );
        assert!(summary.corrected.iter().all(|&corrected| corrected));
        let error = tables.correction_error(&corrected, &runs);
        assert!(
            error < MAX_CORRECTION_ERROR_LOG2,
            "seed {seed}: error {error:.3}"
        );
        total += tables.removed_share(&corrected, &runs);
    }
    total / n_seeds as f64
}

#[test]
fn test_requires_fewer_runs_when_too_few_precursors_are_complete() {
    let share = mean_removed_share_with_too_few_complete_rows(
        N_PARTIAL_RUNS,
        SPARSE_MISSING_SHARE,
        N_MISSING_SEEDS,
    );

    assert!(share >= MIN_REMOVED_SHARE, "removed {share:.3}");
}

#[test]
fn test_corrects_a_large_cohort_without_enough_complete_rows() {
    let share =
        mean_removed_share_with_too_few_complete_rows(N_COHORT_RUNS, COHORT_MISSING_SHARE, N_SEEDS);

    assert!(share >= MIN_REMOVED_SHARE, "removed {share:.3}");
}

#[test]
fn test_half_sample_mode_finds_the_densest_half() {
    let mut values = vec![0.0, 0.01, 0.02, 0.03, 0.04, 5.0, 6.0, 7.0];
    assert!(half_sample_mode(&mut values) < 0.05);
}

#[test]
fn test_quantile_bins_collapse_tied_edges_and_keep_every_bin_occupied() {
    let values = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 3.0];

    let bins = QuantileBins::new(&values, 4);

    assert_eq!(bins.centres, vec![1.0, 2.5]);
    assert_eq!(bins.assign(1.0), 0);
    assert_eq!(bins.assign(3.0), 1);
    assert_eq!(bins.assign(-10.0), 0);
}

/// Number of runs every precursor is quantified in, `count` precursors per entry.
fn quantified_runs(counts: &[(usize, usize)]) -> Vec<usize> {
    counts
        .iter()
        .flat_map(|&(runs, count)| std::iter::repeat_n(runs, count))
        .collect()
}

#[test]
fn test_reference_runs_are_all_runs_when_enough_precursors_are_complete() {
    let quantified = quantified_runs(&[(6, 3000), (5, 5000), (0, 100)]);

    assert_eq!(reference_runs(&quantified, 6, 3000), 6);
}

#[test]
fn test_reference_runs_are_the_most_runs_that_enough_precursors_reach() {
    let quantified = quantified_runs(&[(6, 1000), (5, 1000), (4, 1000), (3, 5000)]);

    assert_eq!(reference_runs(&quantified, 6, 2500), 4);
    assert_eq!(reference_runs(&quantified, 6, 2000), 5);
}

#[test]
fn test_reference_runs_are_at_least_two() {
    let quantified = quantified_runs(&[(6, 10), (2, 10), (1, 5000), (0, 5000)]);

    assert_eq!(reference_runs(&quantified, 6, 2500), 2);
    assert_eq!(
        reference_runs(&quantified_runs(&[(2, 10), (1, 5000)]), 2, 2500),
        2
    );
}

#[test]
fn test_fill_missing_interpolates_along_rows_then_columns() {
    let nan = f64::NAN;
    let grid = [0.0, nan, nan, nan, 2.0, nan];

    let filled = fill_missing(&grid, (3, 2));

    assert_eq!(filled, vec![0.0, 0.0, 1.0, 1.0, 2.0, 2.0]);
}

/// Runs the default parameters on a study of realistic size: 30,000 precursors in 6 and in 40
/// runs, with the noise of replicate runs of a low-input sample. Gives the time and the removed
/// share; 10,000 reference precursors in eight mass bins remove ~90 % of the drift.
#[test]
#[ignore = "benchmark"]
fn bench_corrects_a_study_of_realistic_size() {
    for (n_runs, missing_share) in [
        (6, 0.0),
        (6, MISSING_SHARE),
        (REALISTIC_N_COHORT_RUNS, COHORT_MISSING_SHARE),
    ] {
        let mut tables = Tables::generate(
            n_runs,
            REALISTIC_N_PRECURSORS,
            0,
            REALISTIC_NOISE_SD_LOG2,
            PrecursorDriftParameters::DEFAULT,
        );
        tables.drop_at_random(missing_share, 1);
        let runs = tables.all_runs();

        let start = std::time::Instant::now();
        let (corrected, summary) = tables.correct();
        let elapsed = start.elapsed();

        let share = tables.removed_share(&corrected, &runs);
        println!(
            "{n_runs} runs, {missing_share} missing: {elapsed:?}, {} reference runs, removed {share:.3}",
            summary.reference_runs
        );
        assert!(share >= MIN_REMOVED_SHARE, "removed {share:.3}");
    }
}
