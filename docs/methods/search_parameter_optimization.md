# Search Parameter Optimization and Calibration

In peptide-centric DIA search, calibration of the library and optimization of search parameters is required to maximize the number of confident identifications. AlphaDIA performs both calibration and optimization iteratively. Calibration removes the systematic deviation of observed and library values to account for technical variation from the LC or MS instrument. Optimization reduces the search space to improve the confidence in identifications and to accelerate search.

:::{note}
Calibration and optimization are different but both connected to transfer learning. In [transfer learning](./transfer-learning.md) the residual (non-systematic) variation is learned and thereby reduced. This usually leads to better performance if used with optimization and calibration.
:::

## Search Space Optimization
AlphaDIA supports two optimization strategies:
1. Fixed target optimization (e.g., 7ppm mass tolerance)
2. Automatic optimization for optimal search results

### Initial Parameters
AlphaDIA starts with the following default search parameters:
- MS1 tolerance: 30 ppm
- MS2 tolerance: 30 ppm
- Ion mobility tolerance: 0.1 1/K0
- Retention time tolerance: 50% of gradient length

### Optimization Algorithm

AlphaDIA searches a random subset of the library, the optimization lock. The lock starts with the first 8000 precursors and grows exponentially (16,000, 32,000, 64,000, ...). Each round searches the lock and then runs one of three phases. The number of precursors identified at 1% FDR selects the phase:

1. **Expand** (fewer than 100): too few precursors to calibrate. AlphaDIA adds the next batch to the lock.
2. **Warm-up** (fewer than the lock target of 200): AlphaDIA calibrates the library on the identified precursors and sets every tolerance from them. A tolerance shrinks by at most half per round. The lock grows by the next batch, and AlphaDIA searches the whole lock again with the new calibration and tolerances.
3. **Converge** (at least 200): AlphaDIA calibrates the library and sets every tolerance in one step. It then resizes the lock to the smallest batch that is expected to reach the target and searches the lock again.

AlphaDIA sets the tolerances as follows:
- targeted parameters take their target value
- automatic parameters get a fixed multiple of the 99% interval of the calibrated residuals. For RT, this is the interval of the true matches, weighted by the classifier, with a minimum of 10 DIA cycles, as in the main search

Each round that searched with a calibration is a checkpoint. The identification rate of a checkpoint is its number of precursors at 1% FDR per searched elution group. This rate compares across lock sizes. Optimization stops in these cases:
- no tolerance changes by more than 10% between converge rounds
- the identification rate of a round is more than 5% below the best checkpoint, by more than two standard deviations of the counting noise of the two rates
- the loop reaches the maximum number of calibrations
- the library has no batches left before the target

A round whose tolerances converged becomes the best checkpoint. In every case, the main search uses the tolerances and the classifier of the best checkpoint, and the latest calibration. If no checkpoint exists, AlphaDIA keeps the initial tolerances.

With the `rust` extraction backend, an automatic MS2 tolerance comes from the single peaks of the identified fragments in each cycle, because the search compares single peaks with it. Every round extracts them within the initial MS2 tolerance, so the tolerance does not shrink from round to round. It is a fixed multiple of the 99% interval of the true matches: a normal distribution fitted together with a uniform background of false matches. The main search takes the MS2 tolerance of the last search. The final quantification has no hard limit at this tolerance. It weights each peak with a normal distribution of its mass error, with the tolerance as the standard deviation, up to twice the tolerance.

With the `rust` extraction backend, the rounds do not calibrate the precursor m/z or set the MS1 tolerance. After the loop, an MS1 calibration does both on the precursors identified in the last search. It scores their MS1 at the current tolerance, calibrates the precursor m/z on those with a monoisotopic peak and sets the MS1 tolerance, and repeats until the tolerance changes by less than 10%. The MS1 peak closest to an identified precursor can belong to another precursor, so the residuals spread over the whole tolerance window. An automatic MS1 tolerance is therefore a fixed multiple of the 99% interval of the true matches only: a normal distribution fitted together with a uniform background of false matches.

<img src="../_static/images/methods_optimization.png" width="100%" height="auto">

AlphaDIA iteratively performs calibration and optimization based on a subset of the spectral library used for search. The size of this subset is adjusted according to an exponential batch plan to balance accuracy and efficiency. A defined number of precursors, set by the ``optimization_lock_target`` (default: 200), need to be identified at 1% FDR before calibration and optimization are performed. If fewer precursors than the target number are identified using a given step of the batch plan, AlphaDIA will search for precursors from the next step of the batch plan in addition to those already searched. If more precursors than the target number are identified, AlphaDIA will check if any previous step of the batch plan is also likely to yield at least the target number, in which case it will use the smallest such step of the batch plan for the next iteration of calibration and optimization. In this way, AlphaDIA ensures that calibration is always performed on sufficient precursors to be reliable, while calibrating on the smallest-possible subset of the library to maximize efficiency.

The process of choosing the best batch step for calibration and optimization is illustrated in the figure below, which shows optimization and calibration over seven iterations; the batch size is increased in the first iteration until sufficient precursors are detected, and subsequently reduced when the proportion is sufficiently high that a previous step should reach the target as well; if, however, fluctuations in the number of identifications mean that not enough precursors are actually identified, the next step in the batch plan will be searched as well to ensure that calibration is always performed on at least the target number of precursors.

<img src="../_static/images/methods_optimization_calibration.png" width="100%" height="auto">

### Targeted Optimization

To activate targeted optimization for a parameter, set its target value:
- For fragment m/z tolerance: `search.target_ms2_tolerance = 10` (10 ppm)
- For retention time:
  - Absolute value: `search.target_rt_tolerance = 300` (300 seconds)
  - Relative value: `search.target_rt_tolerance = 0.3` (30% of gradient length)

### Automatic Optimization

To activate automatic optimization, set the target value to 0.0:
- Example: `search.target_rt_tolerance = 0.0`

:::{tip}
We recommend using automatic optimization for retention time and ion mobility (default setting). For mass tolerances, use optimization in the first pass and then apply the optimized values in the second pass.
:::

## Calibration

Calibration of systematic deviations occurs in parallel based on confident precursors identified at 1% FDR. Library values are calibrated to match the dataset distribution using locally estimated scatterplot smoothing (LOESS) regression.

### LOESS Calibration Model

The calibration process uses:
- For fragment m/z: Up to 5000 (minimum 500) of the best fragments based on XIC correlation
- For precursors: All precursors passing 1% FDR

The LOESS regression architecture:
- Uses uniformly distributed kernels
- Applies first and second degree polynomial basis functions
- For m/z and ion mobility: Two local estimators with tricubic kernels
- For retention time: Six estimators with tricubic kernels

The model is built on scikit-learn and can be configured with different hyperparameters and predictors.

Individual properties like the retention time deviate from their library values and need to be calibrated (a). As a nonlinear but stable method, locally estimated scatterplot smoothing (LOESS) using both density and uniformly distributed kernels is used. (b) A collection of polynomial kernels is fitted to uniformly distributed subregions of the data. These consist of first and second degree polynomials basis functions of the calibratable property. (c) The individual functions are combined and smoothed using tricubic weights. (d) Combining the kernels with their weighting functions allows to approximate the systematic deviation of the data locally. (e), The sum of the weighted kernels can then be used for continuous approximation and calibration of retention times.

<img src="../_static/images/methods_loess.png" width="100%" height="auto">

### Configuring the LOESS Model

The type of model, hyperparameters, and columns used for calibration can be configured in the `calibration_manager` section of the configuration file.
