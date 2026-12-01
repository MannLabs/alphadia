# alphaDIA for the SCIEX ZenoTOF 8600: branch `sciex-8600-ztscan`

This branch makes alphaDIA search **ZT Scan** data (scanning quadrupole DIA) of the ZenoTOF 8600 and changes a number
of defaults that were found to matter on 8600 data, ZT Scan and conventional DIA alike. This file lists every change
against stock alphaDIA (2.6.1-dev0, commit `f81826d2`), why it was made, and what it did on our benchmark data.
The comparison throughout is PEAKS on the same runs.

**State of validation (2026-11-29).** The changes were developed as runtime patches around alphaDIA and then ported
into this branch. The branch with its defaults and no patch gives, on four ZT Scan runs (H032_E384, paired entrapment
library), a first pass that is identical to the patched prototype row by row (205,086 to 209,845 candidates per run,
equal probabilities), and a final result of 152.2 to 153.1k target sequences per run at 0.88 to 0.92% protein-group
false discoveries (prototype: 152.2 to 152.9k, 0.88 to 0.91%). The Q1 calibration was made independent of the Q1 step
after that port (section 3.2); the numbers in section 5 say which code they were made with.

Contents

1. [What you need](#1-what-you-need)
2. [Changes at a glance](#2-changes-at-a-glance)
3. [The changes in detail](#3-the-changes-in-detail)
4. [One cluster job per file](#4-one-cluster-job-per-file)
5. [Benchmarks](#5-benchmarks)
6. [How the FDR was checked](#6-how-the-fdr-was-checked)
7. [What is not in this branch](#7-what-is-not-in-this-branch)
8. [New settings](#8-new-settings)
9. [Tests](#9-tests)

## 1. What you need

| part | where | state |
|---|---|---|
| alphaDIA | this branch | all changes below |
| alpharaw | branch `sciex-ztscan-reader` | adds `alpharaw.sciex_ztscan`: converts a ZT Scan `.wiff2` to a de-summed HDF and reads it. Needs the SCIEX data access server and its licence, neither of which is in a repository (see `docs/sciex_ztscan.md` there) |
| Rust backend `alphadia-search-rs` | development build `bg3` (v1.13.0 + local changes; `q1a` before the quantification change of 3.9) | **not in a repository yet.** The numbers in this file were made with it. The branch also runs with the released backend 1.13.0, but that was not benchmarked, and the quantification of 3.9 needs `bg3` |
| spectral library | predicted with a PeptDeep model trained on 8600 data | external to alphaDIA, see [section 7](#7-what-is-not-in-this-branch) |

The input of a ZT Scan search is the **de-summed HDF**, not the `.wiff`. Convert once with alpharaw
(`alpharaw.sciex_ztscan.convert_wiff_to_desummed_hdf`, about 4.5 minutes for a 38 GB run on 32 CPUs), then give the
HDF as raw path. alphaDIA recognises the file by its `ms_data/peak_df/ion_count` dataset.

A ZT Scan search with all defaults of this branch needs nothing but the usual settings:

```yaml
raw_paths: [run1.hdf, run2.hdf]
library_path: predicted_library.hdf
general:
  mbr_step_enabled: true
```

## 2. Changes at a glance

"Default" says whether a search behaves differently from stock alphaDIA without any setting being changed.

| # | change | applies to | default | effect on our data |
|---|---|---|---|---|
| 1 | Reader for de-summed ZT Scan runs | ZT Scan | new input format | makes the search possible; no window binning |
| 2 | Q1 calibration per run, isolation window of a step = 1 FWHM of the measured transmission | ZT Scan | on | +2.9% sequences over a fixed, off-centre window |
| 3 | Fragment window = 1 FWHM of a TOF peak, measured per run | ZT Scan | on | 15.7 to 23.9 ppm depending on the run; about +1% over ±20 ppm, +5% over ±31 ppm |
| 4 | Fragment competition by precursor m/z distance (2 Q1 steps), tolerances measured per run | ZT Scan | on | no loss of sequences; replaces an arbitrary window assignment |
| 5 | Fragment competition within 1 elution FWHM of the run instead of 3 s | all data | on | DIA protein-group entrapment 1.08% to 0.87% |
| 6 | Decoys go through the prediction like targets | predicted libraries | on | precursor entrapment 4.2% to 1.4% (with 7) |
| 7 | Decoy type `diann_inner` instead of `diann` | all data | on | precursor entrapment 4.2% to 1.6% on its own |
| 8 | Second-pass library from the first pass at 5% FDR instead of 1% | two-step searches | on | +6% sequences (ZT Scan), +8% (DIA), result still at 1% |
| 9 | RT tolerance of a calibration round from the true matches | all data | on | fixes second passes that collapsed (1 run in 4) |
| 10 | Cross-fitted target-decoy classifier | all data | **off** (option) | lower entrapment at 4% fewer sequences; not needed with 6 and 7 |
| 11 | A two-step search can be split into one job per file | all data | off (option) | 94 to 120 min down to 50 to 70 min for four ZT Scan runs |
| 12 | Quantile transform of the classifier inputs in threads | all data | on | identical output; final FDR step of a first pass 9.6 to 4.4 min |
| 13 | Fragment intensity = trace minus its off-peak level, read within 1.5 times the MS2 tolerance instead of 7 ppm | all data (backend `bg3`) | on | mixed species, 24 runs: ratio error of the spiked species 24.6% to 9.9% (ZT Scan), 21.7% to 14.0% (DIA); slope 0.93 to 1.04 and 0.70 to 0.94; identifications unchanged |

The Q1 dimension enters the scoring through the backend build `q1a` (classifier inputs from the Q1 profile of the
fragments), which is outside this repository: +5.9% sequences on a single ZT Scan run.

## 3. The changes in detail

### 3.1 Reading ZT Scan (`alphadia/raw_data/ztscan.py`)

In a ZT Scan run the quadrupole moves continuously and SCIEX stores a moving sum along Q1. alpharaw's converter
inverts that sum and stores, per cycle and Q1 step (0.6 to 0.7 Th), the ions of that step alone, as profile spectra in
ion counts. `SciexZTScan` loads this file and presents it to the search as a DIA run with one isolation window per
Q1 step: 861 to 1,005 windows per cycle on our methods, cycle 0.6 to 1.6 s. Nothing is binned or summed.
The intensities are ions. The MS1 survey scans are not used.

Dispatch is in `RawFileManager`: an `.hdf` with `ms_data/peak_df/ion_count` is a ZT Scan run.

### 3.2 Q1 calibration (`calibrate_q1`, `ztscan.q1_window: "auto"`)

The file labels a Q1 step with its step width. What a step transmits is about 2.8 Th, and the transmission is not
centred on the labelled position. Both are measured on every run when it is read, without identifications:

- An MS2 peak whose own m/z lies in the Q1 range being scanned is an unfragmented precursor. It appears in exactly
  the Q1 steps that transmit it. Peaks with at least 150 ions and at most 150 ions in any step are used, from
  24 blocks of Q1 steps and every fourth cycle (15,000 to 56,000 peaks per run on 0.6 Th methods). With too few
  such peaks the threshold is lowered to 75 and then 40 ions (low loads). A block has at least 26 steps and is long
  enough for the method's step: with 0.25 Th steps (1 Th method) 26 steps left no room and no peak was found.
- The centre of each peak's profile (Q1 position minus m/z) is fitted against m/z by LOESS. Peaks further than
  3 robust standard deviations from the curve are left out and the curve is fitted again: a peak that shares its
  m/z with another ion has its centre pulled away (2% of the peaks on our runs).
- All profiles, shifted by their calibrated centre, are pooled. The half-maximum crossings of the pooled profile give
  the window: a step is read for a precursor when the precursor lies within the half-maximum range of the step's
  transmission (1 FWHM).
- No range of the measurement is a fixed number of Th. They are set from the Q1 step of the run and from a rough
  first measurement of the profile width.

That last point was a defect of the first version, whose ranges were tuned on 0.6 Th methods. On the single-cell
method of H032_E388 (1.44 Th steps) it cut the profile off and read 5.5 Th, 0.4 Th off-centre.

| run | Q1 step | precursor read from steps at (position - m/z) | FWHM | the same from fragments of identified precursors |
|---|---|---|---|---|
| H032_E384 A2 | 0.60 Th | -3.19 to -0.12 Th | 3.07 Th | -2.82 to -0.07 Th (2.74 Th) |
| H032_E386 E10 | 0.70 Th | -2.46 to +0.39 Th | 2.85 Th | -2.20 to +0.32 Th (2.51 Th) |
| H032_E388 5 ng HeLa | 1.44 Th | -6.95 to -0.39 Th | 6.56 Th | -7.24 to -0.18 Th (7.06 Th) |
| H032_E388 single cell A4 | 1.44 Th | -6.95 to -0.29 Th | 6.66 Th | -7.16 to -0.18 Th (6.98 Th) |

The last column is an independent measurement on the same runs (the Q1 profile of the fragment signal of precursors
identified at 1%, charge 2) and is not used by the search.

Drift over the run: -0.18 to +0.08 Th on E384 A2, -0.09 to +0.24 Th on the E388 run. It is reported in the log but
not applied, because a window per Q1 step cannot follow it.

Why 1 FWHM (single run A2, human library, sequences at 1% FDR): half-maximum range 137.1k, range holding 90% of the
ions 134.5k, whole profile (4.5 Th) 130.4k, the fixed off-centre window used before 133.3k.

The same measurement on other methods and loads, one run each (HEK, 32.8 min, section 5.5):

| method (Q1 window) | Q1 step | load | transmission FWHM | in steps |
|---|---|---|---|---|
| 1.0 Th | 0.25 Th | 250 ng | 1.33 Th | 5.3 |
| 2.8 Th | 0.56 Th | 250 ng | 2.91 Th | 5.2 |
| 4.3 Th | 0.86 Th | 250 ng | 4.37 Th | 5.1 |
| 5.7 Th | 1.14 Th | 250 ng | 5.79 Th | 5.1 |
| 7.2 Th | 1.44 Th | 250 ng | 7.33 Th | 5.1 |
| 5.7 / 7.2 / 10.1 Th | 1.14 / 1.44 / 2.02 Th | 0.25 ng | 5.14 / 6.68 / 9.42 Th | 4.5 / 4.6 / 4.7 |
| 2.8 Th, dilution series | 0.56 Th | 0.25 / 2.5 / 25 / 250 / 1,000 ng | 2.36 / 2.52 / 2.52 / 2.80 / 3.00 Th | 4.2 to 5.3 |

The measured width grows with the load on one method. It is not the count ceiling: limiting the measurement to
weaker peaks makes the width larger, not smaller (E384 A2: 3.07 Th from peaks of at least 150 ions, 3.28 to 4.07 Th
from weaker ones). At high load the measured width is the right window: fixed windows of 3.07 / 2.57 / 2.27 Th on
E384 A2 gave 135.3k / 133.0k / 130.2k sequences in the first pass (calibrated window 134.2k). At 0.25 ng fixed
windows of 2.4 to 4.5 Th gave 12.1k to 13.6k without a trend. The cause of the load dependence is open.

The 14.5 Th method of H032_E382 is not covered: the converter does not de-sum its files (its check for the length
of the vendor's moving sum fails on them).

A run with fewer than 2,000 usable peaks stops with a message, unless `ztscan.q1_calibration_from` names the
de-summed HDF of a run of the same method and batch: its calibration is then taken. A run that can be calibrated on
itself always is (the single cell above had 7,800 peaks).
A figure of the calibration is written to the run's `figures/q1_calibration.pdf`.

### 3.3 Fragment extraction window per run (`ztscan.ms2_tolerance_fwhm_factor`)

The fragment window is `factor` (default 1) times the FWHM of a TOF peak of the run, on each side of the fragment
m/z. The FWHM is the median over isolated peaks of at least 50 ions, between interpolated half-maximum crossings.
It replaces `search.target_ms2_tolerance` for ZT Scan runs, in both passes; set the factor to 0 to use the
configured tolerance.

The measured width differs between experiments, which is the reason for measuring it:

| experiment | runs | FWHM of a TOF peak, median (range) |
|---|---|---|
| H032_E384, 32.8 min | 4 | 15.7 ppm (15.7 to 15.8) |
| H032_E378, 32.8 min | 24 | 16.3 ppm (16.2 to 16.4) |
| H032_E388, 32.8 min, single cells | 23 | 18.4 ppm (17.9 to 19.6) |
| H032_E386, 2.3 to 6.4 min | 36 | 22.3 ppm (20.8 to 23.9) |

Single run A2 (two seeds each), sequences: ±16 ppm (1 FWHM) 118.0k, ±20 ppm 117.0k, ±26 ppm 115.1k, ±31 ppm 112.2k.
On four runs with the paired entrapment library the measured window gave 152.2 to 152.9k target sequences at
0.88 to 0.91% protein-group entrapment.

### 3.4 Fragment competition (`alphadia/fragcomp/q1_distance.py`, `fdr.fragment_competition_rt_tolerance`)

Stock alphaDIA lets the candidates of one isolation window compete for fragments when they elute within 3 s and have
3 or more fragment m/z within 15 ppm in common.

- **All data:** the retention-time neighbourhood is one elution peak FWHM of the run, the median over the measured
  widths of the competing candidates, instead of a fixed 3 s (`fragment_competition_rt_tolerance: "fwhm"`, or a
  number of seconds). Two precursors closer than one peak width are not resolved in time. On DIA (H032_E384 A5,
  3.32 s) protein-group entrapment went from 1.08% to 0.87%.
- **ZT Scan:** the windows of neighbouring Q1 steps overlap, so "the same window" is the arbitrary first step that
  contains a precursor. Candidates compete when their precursor m/z differ by at most
  `ztscan.fragment_competition_q1_steps` steps (default 2, about 1.2 Th). The fragment m/z tolerance is 2.5 robust
  standard deviations (IQR / 1.349) of the fragment mass errors of the targets at 1% FDR. A2: 1.20 Th, 3.30 s,
  5.7 ppm. A screen of the Q1 distance from 0.3 to 2.8 Th was flat in sequences; no competition was worse on
  sequences and on entrapment.

Until a round has 200 peak widths and 200 fragment mass errors (the first calibration rounds), the stock rule applies.

### 3.5 Decoys (`fdr.predict_decoys`, `fdr.decoy_type`)

Two causes of an undercounting decoy model were found with entrapment (single run A2; precursors after precursor FDR
only, lower bound / combined / paired estimate, see [section 6](#6-how-the-fdr-was-checked)):

| configuration | precursors | protein groups, final list | human sequences |
|---|---|---|---|
| stock alphaDIA | 2.18 / 4.36 / 4.17% | 2.59 / 5.18 / 3.58% | 125,708 |
| `diann_inner` decoys | 0.85 / 1.71 / 1.60% | 1.08 / 2.17 / 1.49% | 126,750 |
| cross-fitted classifier | 0.86 / 1.71 / 1.60% | 1.26 / 2.52% | 123,729 |
| `diann_inner` + cross-fitted | 0.65 / 1.31 / 1.22% | 0.75 / 1.50 / 1.01% | 121,989 |
| decoys predicted like targets | 0.73 / 1.46 / 1.39% | 0.71 / 1.41 / 1.02% | 121,293 |
| predicted decoys + cross-fitted | 0.60 / 1.20 / 1.15% | 0.61 / 1.23 / 0.86% | 116,060 |

- **Decoys inherit their target's prediction.** `DecoyGenerator` runs after the prediction, so a decoy keeps the
  fragment intensities, the retention time and the isotope pattern predicted for its target and only gets new masses.
  A false target carries a prediction for its own sequence. `DecoysBeforePrediction`
  (`alphadia/libtransform/decoy.py`) adds the decoy sequences before the prediction, in the elution group of their
  target, so that both go through the prediction. The targets are annotated with the FASTA first, and the decoys take
  the proteins of their targets. It only acts when alphaDIA predicts the library
  (`library_prediction.enabled`); a library that already holds decoys is used as it is.
- **Decoy type.** `diann_inner` (the mutation on the third and third-to-last residue) is the default instead of
  `diann`. `pseudo_reverse` undercounts 12-fold on this data and should not be used.

The final lists of precursors and sequences held 1% in every arm but the first (paired estimate 0.09 to 0.23%).

### 3.6 Cross-fitted classifier (`fdr.classifier_cross_fit_folds`, off)

Stock alphaDIA trains the target-decoy classifier on 80% of the candidates and scores all of them, so most candidates
are scored by a network that has seen their label. With `classifier_cross_fit_folds: 2` the elution groups are split
into folds and each fold is scored by a classifier trained on the others (as in Percolator). A target, its decoy and
all their candidates share a fold.

It lowers the entrapment estimate further (table above) at about 4% fewer sequences. With decoys predicted like
targets the result holds 1% without it, so it is off by default:

| four runs, 5% second-pass library | cross-fit | sequences per run | protein groups | paired entrapment prec / seq / PG |
|---|---|---|---|---|
| ZT Scan | no | 154.4 to 157.2k | 10,701 to 10,714 | 0.19 to 0.22 / 0.24 to 0.28 / 0.86 to 0.88% |
| ZT Scan | yes | 148.5 to 150.3k | 10,439 to 10,449 | 0.09 to 0.11 / 0.11 to 0.14 / 0.58 to 0.60% |
| DIA | no | 109.5 to 110.7k | 8,785 to 8,792 | 0.18 to 0.20 / 0.22 to 0.24 / 0.88 to 0.91% |
| DIA | yes | 103.4 to 105.1k | 8,569 to 8,584 | 0.09 to 0.11 / 0.11 to 0.13 / 0.48 to 0.54% |

### 3.7 Second-pass library at 5% (`fdr.mbr_library_fdr`)

Stock alphaDIA builds the library of the second (MBR) pass from the first-pass identifications at 1%, a constant.
Here the first pass keeps its identifications up to `fdr.mbr_library_fdr` (5%) and the library is built from them,
decoys included. The second pass and the reported result stay at `fdr.fdr`. A precursor that is weak in every run
gets its second chance.

| four runs, no cross-fit | second-pass library | sequences per run | paired entrapment prec / seq / PG |
|---|---|---|---|
| ZT Scan | 1% | 146.1 to 147.9k | 0.10 to 0.11 / 0.13 to 0.14 / 0.79 to 0.84% |
| ZT Scan | 5% | 154.4 to 157.2k | 0.19 to 0.22 / 0.24 to 0.28 / 0.86 to 0.88% |
| DIA | 1% | 101.1 to 101.5k | 0.07 to 0.08 / 0.08 to 0.09 / 0.58 to 0.61% |
| DIA | 5% | 109.5 to 110.7k | 0.18 to 0.20 / 0.22 to 0.24 / 0.88 to 0.91% |

A 10% library was worse than 5% on DIA in both seeds tried (110.0 to 111.5k against 117.6 to 118.6k, with the FDR
handling of that day).

### 3.8 RT tolerance from the true matches (`optimization_handler.py`)

Two failures of the calibration loop, both seen in second passes, where nearly every target is real:

- The main search fell back to the RT tolerance of the best checkpoint, which can be the first calibrated round, still
  searching half the gradient (494 s instead of 17 s; a run lost 20% of its identifications). The main search now
  takes the true-match interval of the latest calibration that gave one.
- A round proposes its next RT tolerance from the residuals of all identifications. A round searched over ±492 s
  places part of the precursors on a wrong peak, their residuals keep the interval wide, two rounds agree and the loop
  converges there (one ZT Scan run of four ended at 36 to 44k sequences instead of 145k). The proposal now takes the
  interval of the round's true matches when it is the narrower one. The rounds then step down
  492, 20, 4, 3 s.

Runs that did not fail are not affected by the first change. The second changes the path of the calibration rounds
whenever the true-match interval is narrower than the residual interval.

### 3.9 Fragment quantification: background and window (`search.quant_background_subtraction`, `search.quant_tolerance_factor`)

Two defects of the fragment intensity, both in how the backend's quantification is called, both found on the mixed-
species runs (H032_E378) by re-quantifying the same identifications from the raw files.

**Background.** The fragment intensity was the plain sum of the fragment trace over the cycles of the peak group.
Under most fragments there is signal that does not elute with the peptide: on conventional DIA the typical fragment
carries about 20 units per cycle off the peak against about 74 at the apex, and a third of all MS2 signal of an
isolation window sits on m/z points that are present in at least half of 60 consecutive cycles. That constant term
compresses every ratio. It is not removed by centroiding (our Poisson-fit centroids, summed in the same window, are
as compressed as the profile sum: slope 0.90 against 0.88) and it is not the wings of m/z neighbours. The intensity
is now

    sum of the trace over the apex ± 2 cycles  −  5 × median of the cycles 5 to 20 from the apex (both sides)

A fragment whose result is not positive is left unquantified. Other estimators of the level (median of the nearest
off-peak cycles, mean of the medians before and after) give the same; a 25th percentile under-subtracts. Subtracting
in m/z instead (flanks, or a deconvolution with the TOF peak shape) also removes the compression but at twice the
replicate CV. Subtracting from the spectra when the file is read was not tried: with a few ions per sample it would
have to clip at zero.

**Window.** alphaDIA called the quantification with the backend's built-in fragment tolerance of 7 ppm, whatever the
tolerance of the search. A TOF peak of the 8600 is 16 to 24 ppm wide (ZT Scan) and wider in the DIA profile spectra,
so only the centre of every peak was collected, and the share collected depended on the intensity of the peak. Same
identifications and fragments, level subtracted, 16 ZT Scan runs / 8 DIA runs:

| half window | ZT Scan: slope / ratio error of the spiked species / replicate CV | DIA: slope / ratio error / replicate CV |
|---|---|---|
| ±8 ppm (ZT Scan), ±10 ppm (DIA) | 1.15 / 25.6% / 5.2% | 1.03 / 22.3% / 7.6% |
| ±16, ±20 ppm | 1.09 / 19.6% / 3.7% | 1.02 / 21.0% / 5.4% |
| ±24, ±30 ppm | 1.04 / 18.5% / 3.5% | 1.00 / 21.1% / 5.1% |
| ±32 ppm | 1.02 / 18.6% / 3.5% | |
| ±40 ppm | 1.00 / 19.1% / 3.4% | 0.99 / 23.7% / 5.1% |

The intensity trace is now read within `quant_tolerance_factor` (1.5) times the MS2 tolerance of the search: ±24 ppm
on a ZT Scan run with 16 ppm wide peaks (the search tolerance there is one peak width, 3.3), ±30 ppm on DIA searched
at ±20 ppm. The observed m/z, the mass error and the trace correlation of a fragment keep the 7 ppm window, so the
MS2 calibration and the fragment competition are untouched, and a fragment without signal inside 7 ppm stays
unquantified as before.

Both need the backend build `bg3` (`QuantificationParameters.background_subtraction`, `.intensity_tolerance_ppm`);
an older backend ignores the two parameters. Result on all 24 runs per acquisition mode in 5.4. Identifications do
not change beyond the precursors that lose their last fragment (ZT Scan 171.2k to 170.6k sequences per run, DIA
134.6k to 134.9k, four HEK ZT Scan runs 156.4k to 155.5k). The second pass of a run takes as long as before
(ZT Scan 8 min 11 s against 8 min 39 s, DIA 3 min 10 s against 4 min 25 s).

## 4. One cluster job per file

Within one run alphaDIA searches the raw files one after the other, in both steps. Four ZT Scan runs took 94 to
120 minutes that way, 70 of them four first passes in a row. Four settings in `general` split a two-step search:

| job | settings | does |
|---|---|---|
| per file | `multistep_steps: [library]`, that file as only raw path | first pass of the file |
| once | `multistep_steps: [library]`, all raw paths, `library_step_reuse_quant_from: [<first pass>/library/quant, ...]` | protein FDR and second-pass library. Nothing is searched |
| per file | `multistep_steps: [mbr]`, that file, `library_step_directory: <library job>/library` | second pass of the file |
| once | `multistep_steps: [mbr]`, all raw paths, the same `library_step_directory`, `mbr_step_reuse_quant_from: [<second pass>/quant, ...]` | result and quantification. Nothing is searched |

All jobs set `mbr_step_enabled: true`. The split search gives the identifications of the unsplit one within the seed
spread (146.6 to 147.2k sequences, four ZT Scan runs at a 1% library).

Run times with 16 CPUs per job, human library (3.8 M target precursors):

| data | first pass | library job | second pass | final job | memory, first pass |
|---|---|---|---|---|---|
| ZT Scan 32.8 min (E384) | 30 min | 28 min | 12 min | 2 min | 114 GB |
| ZT Scan 6.4 min (E386, 200 SPD) | 19 min | 5 min | 3 min | 4 min | 86 GB |
| ZT Scan 2.3 min (E386, 500 SPD) | 16 min | 5 min | 1.5 min | 2 min | 65 GB |
| DIA 6.4 min (E386, 200 SPD) | 15 min | 4 min | 1.5 min | 2 min | 71 GB |

A first pass is not yet faster than the gradient on short gradients. Of the 19 minutes of a 6.4 min ZT Scan run,
2.0 were loading the library, 1.6 reading the file, 1.1 the calibration rounds, 2.0 extraction and scoring of
7.5 M candidates and 9.6 the final FDR step, of which the network trains for 1.75. Most of the rest was the quantile
transform of the classifier inputs (9 M candidates x 175 inputs) on one thread; more torch threads did not help
(9.8 min with 16).

**Quantile transform in threads (`alphadia/fdr/classifiers.py`).** The transform treats every input on its own, so
the inputs are split into blocks that are fitted and transformed in up to 16 threads. The output is identical to the
single call (unit test). On the same 6.4 min run the final FDR step went from 9.6 to 4.4 minutes and the job from 19.3 to 16.2 minutes, with a first-pass result identical row by row (103,978 candidates, equal probabilities and q-values).

## 5. Benchmarks

All counts per run at 1% precursor FDR, targets only; protein groups at 1% protein-group FDR with alphaDIA's own
grouping. PEAKS: a precursor or protein group counts for a run when its area there is above zero. Libraries are
predicted, 355 to 960 Th, charge 2 to 4, one missed cleavage. Backend `q1a` for ZT Scan, `frag1` for DIA.

### 5.1 HEK digest, 32.8 min, four runs each (H032_E384)

PEAKS per run: ZT Scan 142.2 to 142.8k sequences, 201.9 to 203.0k precursors, 9,105 to 9,113 protein groups;
DIA 115.9 to 116.4k, 157.9 to 158.6k, 8,140 to 8,144.

| data | library | sequences per run | precursors | protein groups | paired entrapment prec / seq / PG |
|---|---|---|---|---|---|
| ZT Scan, prototype, 5% library, fragment window 20 ppm | human | 154.4 to 157.2k (108 to 110% of PEAKS) | 208.9 to 212.9k | 10,701 to 10,714 | |
| ZT Scan, prototype, final settings | paired | 152.2 to 152.9k targets | 205.1 to 206.4k | 10,193 to 10,197 | 0.16 to 0.18 / 0.21 to 0.23 / 0.88 to 0.91% |
| ZT Scan, this branch, first validation run | paired | 152.2 to 153.1k targets | 205.5 to 206.7k | 10,192 to 10,197 | 0.17 to 0.18 / 0.21 to 0.23 / 0.88 to 0.92% |
| ZT Scan, this branch as committed (70f43b13) | human | 155.2 to 157.0k (109 to 110% of PEAKS) | 209.4 to 212.2k | 10,761 to 10,771 | |
| ZT Scan, this branch as committed (70f43b13) | paired | 142.4 to 151.1k targets | 188.5 to 203.5k | 10,335 to 10,378 | 0.16 to 0.25 / 0.21 to 0.31 / 0.92 to 1.03% |
| ZT Scan, alphaDIA 2.6.1 as released | human | 130.3 to 131.4k (92% of PEAKS) | 169.6 to 171.4k | 10,381 to 10,387 | |
| ZT Scan, alphaDIA 2.6.1 as released | paired | 122.3 to 124.0k targets | 159.2 to 162.5k | 9,814 to 9,821 | 0.16 to 0.18 / 0.21 to 0.22 / 1.34 to 1.42% |
| DIA, alphaDIA 2.6.1 as released | human | 99.6 to 99.9k (86% of PEAKS) | 124.7 to 125.2k | 8,792 to 8,797 | |
| DIA, alphaDIA 2.6.1 as released | paired | 93.2 to 93.3k targets | 116.6 to 116.7k | 8,421 to 8,425 | 0.18 / 0.21 to 0.22 / 1.31 to 1.36% |
| DIA, prototype reader, 5% library, 20 ppm | human | 109.5 to 110.7k (95%) | 140.7 to 142.0k | 8,785 to 8,792 | |
| DIA, prototype reader, 5% library, 20 ppm | paired | 104.1 to 105.5k targets | 133.0 to 135.1k | 8,407 to 8,413 | 0.16 to 0.18 / 0.20 to 0.22 / 0.86 to 0.91% |
| DIA, fragment window = 1 TOF FWHM of the file (31 ppm) | paired | 100.7 to 101.2k targets | 127.8 to 128.8k | 8,182 to 8,187 | 0.20 to 0.22 / 0.25 to 0.28 / 0.90 to 0.92% |

Target counts on the paired library are lower than on the human library because the library is twice as large.

In the paired search of the committed branch two of the four second passes (A1, A3) ended 6% lower than the other
two (188.5 and 189.6k precursors against 202.6 and 203.5k). Cause: the classifier of one calibration round fitted
badly on about 4,700 candidates (held-out AUC 0.77 against 0.95 on the neighbouring run), only the strongest
precursors were identified in that round, and the peak group score cutoff that alphaDIA takes from a round's
identifications is applied to all later rounds, so it stays high (1.7 to 1.9 instead of 0.1 to 0.9; 930,000
candidates removed from the final search instead of 8,000 to 38,000). This is behaviour of alphaDIA itself. It is
rare: the same two second passes repeated with three other random states gave 207.0 to 210.7k precursors in all six.
Among 285 jobs of the benchmark one more clear case was found (a first pass of 200 SPD DIA). A run whose final
score cutoff stands apart from its replicates should be repeated with another `general.random_state`.
The per-file fragment window is a ZT Scan setting: on the DIA profile spectra a TOF peak is 31 ppm wide (16 ppm in
the ZT Scan export of the same instrument) and a window of 1 FWHM finds 4% fewer sequences than 20 ppm.

### 5.2 Throughput methods, three species, four runs each (H032_E386)

Median over the four runs of an arm. Gradients: 200 SPD 6.4 min, 300 SPD 4.0 min, 500 SPD 2.3 min; cycle 0.6 s.

Prototype, final settings. alphaDIA / PEAKS:

| arm | sequences | precursors | protein groups |
|---|---|---|---|
| 200 SPD ZT Scan, human | 81,914 / 77,765 (105%) | 104,256 / 101,992 (102%) | 7,503 / 6,899 (109%) |
| 300 SPD ZT Scan, human | 70,218 / 65,884 (107%) | 87,962 / 85,202 (103%) | 6,837 / 6,384 (107%) |
| 500 SPD ZT Scan, human | 53,978 / 50,352 (107%) | 66,443 / 63,754 (104%) | 6,030 / 5,646 (107%) |
| 200 SPD ZT Scan, yeast | 43,840 / 44,522 (98%) | 56,232 / 60,635 (93%) | 4,451 / 4,312 (103%) |
| 300 SPD ZT Scan, yeast | 40,259 / 40,080 (100%) | 51,310 / 54,004 (95%) | 4,252 / 4,146 (103%) |
| 500 SPD ZT Scan, yeast | 31,440 / 32,721 (96%) | 39,260 / 43,148 (91%) | 3,895 / 3,898 (100%) |
| 200 SPD ZT Scan, E. coli | 27,834 / 27,759 (100%) | 40,814 / 44,040 (93%) | 2,418 / 2,424 (100%) |
| 300 SPD ZT Scan, E. coli | 25,551 / 25,528 (100%) | 36,661 / 39,674 (92%) | 2,281 / 2,342 (97%) |
| 500 SPD ZT Scan, E. coli | 22,670 / 22,652 (100%) | 32,065 / 34,260 (94%) | 2,160 / 2,236 (97%) |
| 200 SPD DIA, human | 54,140 / 56,756 (95%) | 66,256 / 72,764 (91%) | 5,902 / 5,718 (103%) |
| 300 SPD DIA, human | 44,569 / 46,746 (95%) | 54,099 / 58,802 (92%) | 5,245 / 5,205 (101%) |
| 500 SPD DIA, human | 35,036 / 35,572 (98%) | 42,144 / 44,078 (96%) | 4,414 / 4,284 (103%) |
| 200 SPD DIA, yeast | 33,114 / 33,904 (98%) | 41,568 / 45,190 (92%) | 3,948 / 3,960 (100%) |
| 300 SPD DIA, yeast | 29,423 / 30,188 (97%) | 36,612 / 39,916 (92%) | 3,640 / 3,692 (99%) |
| 500 SPD DIA, yeast | 21,962 / 23,494 (93%) | 27,065 / 30,301 (89%) | 3,222 / 3,218 (100%) |
| 200 SPD DIA, E. coli | 23,356 / 23,556 (99%) | 33,148 / 36,278 (91%) | 2,178 / 2,244 (97%) |
| 500 SPD DIA, E. coli | 17,508 / 18,205 (96%) | 23,578 / 26,498 (89%) | 1,924 / 1,966 (98%) |

The 300 SPD DIA E. coli arm could not be searched: its raw files are not in the experiment folder. Relative to PEAKS,
alphaDIA is stronger in sequences than in precursors in every arm.

### 5.3 Single cells (H032_E388, ZT Scan, 32.8 min)

19 single HeLa cells, two 20-cell pools and two 5 ng HeLa runs, searched together. The Q1 calibration of every run is
taken from the first 5 ng run.

This branch as committed (70f43b13). Mean per run, alphaDIA / PEAKS (PEAKS: one search of all runs with match
between runs):

| | runs | sequences | precursors | protein groups |
|---|---|---|---|---|
| single cell, each run searched alone | 19 | 10.3k / 24.4k (42%) | 12.2k / 30.4k (40%) | 1.9k / 4.3k (44%) |
| single cell, second pass over all 23 runs | 19 | 17.6k / 24.4k (72%) | 21.5k / 30.4k (71%) | 3.8k / 4.3k (88%) |
| 20-cell pool, each run alone | 2 | 30.1k / 46.0k (66%) | 37.9k / 61.5k (62%) | 4.4k / 5.6k (78%) |
| 20-cell pool, second pass | 2 | 43.8k / 46.0k (95%) | 56.6k / 61.5k (92%) | 5.9k / 5.6k (106%) |
| 5 ng HeLa, each run alone | 2 | 47.8k / 47.8k (100%) | 64.1k / 66.8k (96%) | 6.1k / 5.8k (105%) |
| 5 ng HeLa, second pass | 2 | 60.2k / 47.8k (126%) | 81.9k / 66.8k (123%) | 6.3k / 5.8k (108%) |

With the first version of the Q1 calibration (cut off on this method, section 3.2) the single cells had 16.8k
sequences in the second pass. The lower the load, the further alphaDIA falls behind PEAKS; see 5.5. Open.

Paired entrapment of the same search on the paired library (22 runs; one single cell left out because its first
pass finds too little on the doubled library and stops in the protein FDR step): at most 0.03% of precursors,
0.04% of sequences and 0.16% of protein groups in any run.

### 5.4 Mixed species, quantification (H032_E378, 24 runs)

Human, yeast and E. coli mixed at six known ratios, four replicates each. Only precursors quantified in all 8 runs of
a compared pair are used, for both engines; no quality score is applied. Slope = measured against designed log2 ratio
(1 = no compression); ratio error = spread between proteins of one species, non-human.

With the fragment quantification of 3.9 (second passes repeated with backend `bg3`, same second-pass library, all 24
runs per acquisition mode; protein = DirectLFQ on the precursors found in all 8 runs of a pair):

| | slope | ratio error, yeast and E. coli | ratio error, human | replicate CV |
|---|---|---|---|---|
| ZT Scan, alphaDIA before | 0.93 | 24.6% | 5.9% | 4.7% |
| ZT Scan, alphaDIA with 3.9 | 1.04 | 9.9% | 4.6% | 3.4% |
| ZT Scan, PEAKS | 0.92 | 13.6% | 4.2% | 4.2% |
| DIA, alphaDIA before | 0.70 | 21.7% | 5.1% | 5.3% |
| DIA, alphaDIA with 3.9 | 0.94 | 14.0% | 5.0% | 4.4% |
| DIA, PEAKS | 0.84 | 16.4% | 4.8% | 4.7% |

As sum of precursors: ZT Scan 0.93 / 26.9% / 6.7% / 3.9% before, 1.03 / 11.6% / 5.1% / 2.9% after (PEAKS 0.90 /
19.4% / 5.0% / 3.4%); DIA 0.70 / 25.9% / 5.5% / 4.9% before, 0.93 / 17.3% / 5.7% / 4.0% after (PEAKS 0.83 / 21.9% /
5.7% / 4.5%).

The rest of this section is the record of how the two defects were found, on the search before the change.

| engine, protein quantity | slope | ratio error, yeast and E. coli | ratio error, human | replicate CV |
|---|---|---|---|---|
| alphaDIA, sum of precursors | 0.93 | 26.9% | 6.7% | 3.9% |
| alphaDIA, DirectLFQ | 0.93 | 24.6% | 5.9% | 4.7% |
| PEAKS, sum of precursors | 0.90 | 19.4% | 5.0% | 3.4% |
| PEAKS, DirectLFQ | 0.92 | 13.6% | 4.2% | 4.2% |

Quantification settings, final job repeated on the same search (alphaDIA sum of precursors / DirectLFQ):

| `search_output` setting | slope | ratio error, yeast and E. coli | replicate CV |
|---|---|---|---|
| default (12 fragments per precursor) | 0.93 / 0.93 | 26.9 / 24.6% | 3.9 / 4.7% |
| `min_k_fragments: 6` | 1.03 / 1.03 | 22.5 / 20.7% | 4.4 / 5.2% |
| `min_k_fragments: 3` | 1.09 / 1.09 | 20.3 / 17.6% | 5.0 / 5.9% |
| `min_k_fragments: 3`, `min_correlation: 0.5` | 0.99 / 0.98 | 22.3 / 20.3% | 4.2 / 4.9% |
| `normalization_method: directlfq` | 0.87 / 0.86 | 32.2 / 29.4% | 4.9 / 5.3% |
| `fragment_censoring_correction: false` | 0.89 / 0.89 | 29.9 / 27.2% | 4.0 / 4.7% |
| `intensity_drift_correction: false` | 0.94 / 0.93 | 26.9 / 24.3% | 3.9 / 4.6% |

Which fragments enter a precursor matters most: the fewer and better correlated, the smaller the ratio error and the
larger the replicate CV. The designed ratios are not exact in this experiment (an earlier measurement found the low
loads more dilute than designed), so a slope above 1 is not by itself an error. No default was changed.

Quantifying the same identifications again from the raw file with a fixed box closes most of the gap. For every
precursor alphaDIA identified: the signal at the apex cycle and one cycle either side, in the Q1 steps inside the
half maximum of the run's transmission profile, within ±24 ppm, summed over the 3 fragments that correlate best
across the 24 runs (the same fragments in every run):

| quantity (sum of precursors / DirectLFQ) | slope | ratio error, yeast and E. coli | ratio error, human | replicate CV |
|---|---|---|---|---|
| alphaDIA as above | 0.93 / 0.93 | 26.9 / 24.6% | 6.7 / 5.9% | 3.9 / 4.7% |
| fixed box, 3 fragments, apex ±1 cycle | 0.99 / 0.97 | 14.7 / 14.2% | 6.1 / 5.9% | 3.9 / 4.7% |
| fixed box, 3 fragments, apex ±2 cycles | | 16.6 / 16.4% | | 3.5 / 4.4% |
| fixed box, 6 fragments | | 18.4 / 17.6% | | |
| alphaDIA's fragment intensities, the same 3 fragments | | 22.6 / 24.7% | | 5.6 / 7.1% |
| PEAKS | 0.90 / 0.92 | 19.4 / 13.6% | 5.0 / 4.2% | 3.4 / 4.2% |

So both the choice of fragments and the integration matter. Fits of the peak shape along RT and Q1 (least squares,
with a background term, Poisson) did not beat the box. This is a script outside alphaDIA
(`quant_requant_extract.py`, `quant_requant_build.py` in the work folder), not part of the branch.

### 5.5 Other Q1 windows and loads (H032_E376, E382, E377; HEK, 32.8 min, ZT Scan)

One run per condition, searched alone with the defaults of the branch (both passes on the single run). PEAKS
searched the four replicates of a condition together with match between runs; its count for the same run is given.

| condition | sequences alphaDIA / PEAKS | protein groups alphaDIA / PEAKS |
|---|---|---|
| 250 ng, 1.0 Th method | 159.8k / 165.0k (97%) | 10,757 / 9,554 |
| 250 ng, 2.8 Th | 157.8k / 150.1k (105%) | 10,729 / 9,287 |
| 250 ng, 4.3 Th | 143.8k / 133.8k (107%) | 10,380 / 8,974 |
| 250 ng, 5.7 Th | 125.6k / 119.0k (106%) | 9,803 / 8,633 |
| 250 ng, 7.2 Th | 117.2k / 105.0k (112%) | 9,467 / 8,216 |
| 0.25 ng, 5.7 Th | 18.4k / 30.4k (61%) | 2,774 / 3,691 |
| 0.25 ng, 7.2 Th | 22.2k / 32.5k (68%) | 3,241 / 3,789 |
| 0.25 ng, 10.1 Th | 23.4k / 31.1k (75%) | 3,108 / 3,469 |
| 2.8 Th method, 1,000 ng | 152.7k / 146.2k (104%) | 10,556 / 9,398 |
| 2.8 Th method, 500 ng | 158.4k / 150.5k (105%) | 10,600 / 9,387 |
| 2.8 Th method, 250 ng | 154.8k / 148.4k (104%) | 10,525 / 9,211 |
| 2.8 Th method, 83 ng | 143.3k / 142.9k (100%) | 10,017 / 8,940 |
| 2.8 Th method, 25 ng | 120.8k / 129.6k (93%) | 9,179 / 8,436 |
| 2.8 Th method, 8.3 ng | 92.0k / 107.5k (86%) | 7,714 / 7,602 |
| 2.8 Th method, 2.5 ng | 53.7k / 75.3k (71%) | 5,852 / 6,367 |
| 2.8 Th method, 0.83 ng | 34.8k / 55.6k (63%) | 4,286 / 5,204 |
| 2.8 Th method, 0.25 ng | 10.8k / 29.7k (36%) | 2,076 / 3,487 |

Like for like at 0.25 ng (alphaDIA on the same four replicates, both passes): 2.8 Th method 17.9k / 29.7k (60%),
7.2 Th method 27.7k / 32.5k (85%).

The second-pass library matters most at low load. The four 0.25 ng replicates of the 2.8 Th method searched
together with one 25 ng and one 250 ng run of the same series reach 24.6k to 28.9k sequences per run (81 to 94% of
PEAKS, which searched the four replicates only) and 5.0k to 5.4k protein groups (PEAKS about 3.5k). The paired
entrapment estimate of the 0.25 ng runs in that search is 0.04 to 0.06% of precursors, 0.04 to 0.07% of sequences
and 0.22 to 0.35% of protein groups.

The procedure holds across Q1 windows from 1 to 7.2 Th at 250 ng without a method-specific setting. Below about
25 ng alphaDIA falls behind PEAKS, more so with narrow windows. Not the cause, as far as measured: the Q1 window
(section 3.2), and the agreement of the library with the measured fragment intensities, which is the same at all
loads (median cosine 0.87 to 0.90 over the precursors identified at 1%). The slope of measured over predicted
intensity against fragment m/z does change with the ion load (+0.29 log2 per 1,000 Th at 0.25 ng, -0.25 at
1,000 ng, -0.89 with the 7.2 Th window at 250 ng). Of the PEAKS sequences of the 0.25 ng run alphaDIA has 29% at
1% FDR and 35% at 5%, so they are not waiting just above the threshold. Open.

## 6. How the FDR was checked

Entrapment, read out as in Wen et al., Nat Methods 2025. The entrapment library pairs every target peptide with one
shuffled twin of the same composition (no sequence shared with the target proteome, ratio of entrapment to target
r = 1). Reported are

- the lower bound N_E / (N_T + N_E),
- the combined estimate N_E (1 + 1/r) / (N_T + N_E), an upper bound,
- the paired estimate (N_E + N_{E>=s>T} + 2 N_{E>T>=s}) / (N_T + N_E), which uses which member of a pair was found.

alphaDIA's own decoys are never counted as entrapment. Protein groups are paired by accession, which is our extension
of the paired estimate. The criterion for this branch was a paired estimate of at most 1.0% (to the first decimal) at
every level in every run.

## 7. What is not in this branch

- **The backend build.** `q1a` = alphadia-search-rs v1.13.0 with local changes: intensities in ions, per-fragment
  classifier inputs, and the Q1 profile of the fragments as classifier inputs (flank and half-footprint intensities,
  Q1 contrast and balance). `frag1` is the same without the Q1 inputs. `bg3` = `q1a` plus the fragment quantification
  of 3.9 (`src/peak_group_quantification`, 3 unit tests); `bg3f` the same on `frag1`. The source is not committed
  anywhere yet.
- **Conventional DIA of the 8600 at the numbers above.** They were made from profile spectra exported through the
  SCIEX API without the 2,000-peak limit of alpharaw's Sciex reader, with intensities converted to ions, and a fixed
  ±20 ppm fragment window. That reader is a prototype script and is not part of this branch. With alphaDIA's own
  `.wiff` reader the changes 5 to 11 apply, but 96% of the MS2 spectra of such a run are at the 2,000-peak limit and lose samples.
- **The library.** Predicted outside alphaDIA with a PeptDeep model trained on PEAKS identifications of 8600 runs, at
  the collision energy of the method (a line over precursor m/z). alphaDIA's own prediction takes one energy per
  library.
- **Quantification beyond 3.9.** Which fragments enter a precursor is still alphaDIA's own choice per run; a fixed
  set of the best-correlated fragments across runs did better in the re-quantification tests (5.4).
- **MS1.** Not used for ZT Scan.

## 8. New settings

```yaml
general:
  multistep_steps: null                 # null = all, or a list of "transfer", "library", "mbr"
  library_step_directory: null          # library step of another run, for runs that only do the MBR step
  library_step_reuse_quant_from: []     # quant directories of other runs, for the library step
  mbr_step_reuse_quant_from: []         # the same for the MBR step

ztscan:
  q1_window: "auto"                     # "auto" | "lower,upper" offsets in Th | "file"
  q1_calibration_from: null             # de-summed HDF to take the Q1 calibration from
  ms2_tolerance_fwhm_factor: 1.0        # fragment window in TOF peak FWHM of the run; 0 = search.target_ms2_tolerance
  fragment_competition_q1_steps: 2      # 0 = competition within an isolation window

fdr:
  decoy_type: "diann_inner"             # was "diann"
  predict_decoys: true                  # new
  mbr_library_fdr: 0.05                 # new; stock alphaDIA: a constant 0.01
  classifier_cross_fit_folds: 0         # new; 2 or more = cross-fitting
  fragment_competition_rt_tolerance: "fwhm"   # new; stock alphaDIA: 3 (seconds)

search:
  quant_background_subtraction: true    # new; fragment intensity minus the off-peak level of its trace (backend bg3)
  quant_tolerance_factor: 1.5           # new; m/z window of the intensity trace in MS2 tolerances of the search
```

To get stock behaviour back on other data: `decoy_type: "diann"`, `predict_decoys: false`, `mbr_library_fdr: 0.01`,
`fragment_competition_rt_tolerance: 3`, `quant_background_subtraction: false` (the intensity is then the plain sum
within the backend's 7 ppm again).

## 9. Tests

New unit tests: `tests/unit_tests/raw_data/test_ztscan.py` (Q1 calibration and TOF peak width on simulated runs),
`fragcomp/test_q1_distance.py`, `fdr/test_fdr_competition_and_cross_fit.py`, `libtransform/test_decoys_before_prediction.py`,
`test_search_plan_split.py`, and additions to `workflow/test_peptidecentric.py`. The unit test suite passes
(466 passed, 5 skipped; `workflow/test_extraction_handler.py` covers the quantification parameters of 3.9).

## 10. Changes after 2026-11-29

Sections 1 to 9 describe the branch up to `f87c87b7`. This section is the record of the later commits. Decisions of
2026-12-01 on the defaults: no cross-fitting, no ensemble, no run-specific protein filter, no first-pass anchor; the
evidence for a later filter is written as columns.

### 10.1 Windows from the measured peak width (`f9b1078a`)

`ztscan.ms2_tolerance_fwhm_factor` 1.5 (was 1.0, section 3.3): window scans on first passes put the best fragment
window at +-16 to 20 ppm at 250 ng and wider where the signal per precursor is low (+-20 to 26 ppm on a 6.4 min
gradient and at 0.25 ng); 1.5 x the TOF peak width is within about 1% of the best on every 250 ng set and loses the
least at low load. `ztscan.quant_tolerance_fwhm_factor` 2.1: the quantification window of 3.9 as a multiple of the
same width (ratio error lowest and flat from +-24 to 32 ppm). `search_output.min_k_fragments` 5,
`pg_precursor_completeness` 0.

### 10.2 Classifier: ensemble, parallel fits, seeds (`f9b1078a`, `7eb33cb5`, `062cfa19`, `71900675`)

- `fdr.classifier_ensemble_size` (1): mean of several classifiers. Without cross-fitting it memorises its training
  labels (entrapment 2% with 10 members at 0.25 ng) and must not be used alone.
- The copies of a cross-fit or ensemble are fitted in parallel processes of two threads
  (`fdr.classifier_fit_workers`, 0 = threads / 2, limited by the memory the job may use, read from its control
  group; 16 bytes per value of the training table, measured 14.8). Every copy has its own seed drawn from the random
  state of the call, so the result does not depend on the number of workers. The feature transform of a fold is
  fitted once and handed to its fits.
- Calibration rounds fit one classifier without cross-fitting; only the final scoring uses the full setting. With
  cross-fitting this changes the candidates of the final round (one 500 SPD file: 79,285 to 83,325 PSMs).
- `fdr.save_classifier_table` (off): every candidate of the final scoring with its inputs, label and score.
- `general.random_state`: a number = reproducible, -1 = random and logged, null = none.
- A second pass with 5 folds x 5 members: 4.6 min in parallel against 8.6 min, bit-identical. One classifier without
  cross-fitting, the default, is unchanged by all of this.

Cross-fitting + ensemble (+ the run-specific protein filter of 10.3) as a candidate default, mean per run, sequences /
protein groups in % of PEAKS:

| set | default | cross-fit + ensemble | + run-specific protein filter |
|---|---|---|---|
| 250 ng, 4 replicates | 110.0 / 117.4 | 107.3 / 115.2 | 106.9 / 110.5 |
| 0.25 ng, 4 replicates | 72.9 / 91.4 | 73.6 / 89.0 | 73.1 / 81.7 |
| 200 SPD human | 108.4 / 110.4 | | 98.8 / 99.0 |
| 500 SPD human | 106.7 / 106.7 | 102.3 / 104.6 | 100.7 / 95.2 |

Paired protein-group entrapment 0.83 / 0.52 / 0.19% at 250 ng and 1.01 / 0.49 / 0.17% at 0.25 ng. Not adopted: it
costs identifications everywhere and does not close the low-input gap.

### 10.3 False transfers in the second pass (`f9b1078a`, `5a5300dc`)

Two-proteome test: single-species runs of H032_E386 (human, yeast, E. coli) searched together with a three-species
library. Per run, the default second pass reports 1.7 to 4.3% precursors and 16 to 37% protein groups of a species
that is not in the sample (lower bounds). It is not carry-over, and a second-pass library at 1% instead of 5% is no
better. The protein-level number is structural: the protein q-value of the MBR step is experiment-wide.

| configuration | foreign precursors | foreign protein groups |
|---|---|---|
| default | 1.7 to 4.3% | 16 to 37% |
| cross-fitted classifier | about halved (human runs 1.05%) | 10 to 20% |
| cross-fitted + `fdr.mbr_run_protein_fdr` | human 0.10% | human 0.67%, yeast 1.15%, E. coli 1.5% |
| `fdr.mbr_first_pass_anchor` | 0.2 to 0.6% | 2 to 6.5% |

Columns written by every two-step search: `precursor.first_pass`, `pg.first_pass` (the precursor / a precursor of the
group passed `fdr.fdr` in the first pass of the same run) and `pg.qval_run` (protein-group q-value from the
precursors of that run alone). The two filters are options and off: the run-specific filter costs replicates 4 to 7%
of their protein groups and single cells searched with larger runs 20%; the anchor 1% (250 ng), 10% (0.25 ng) and
36% (single cells). `fdr.mbr_decoy_rt_shift_fwhm` (decoys of the MBR library as the targets at a shifted retention
time) was tested and rejected: no better than sequence decoys once cross-fitted, and second passes that start from a
wide RT window cannot calibrate. A foreign target beats its decoy in 66% of the pairs even with cross-fitting; this
is not understood.

### 10.4 Library outputs (`f9b1078a`, `33c06250`)

The MBR step writes no library unless asked. A library step run alone can switch its MBR library off
(`general.save_mbr_library: false`), and with it the copy of the input library. The library step keeps the input
library in memory instead of writing `speclib.hdf` and reading it back; `speclib.hdf` is only written with
`general.save_library`. Identical identifications and MBR library; 500 SPD first pass 11.5 to 8.2 min (with the
dictionary text columns of alphabase, branch `faster-hdf-text-columns`), library step over four runs 3.3 to 1.9 min.

### 10.5 Settings added after section 8

```yaml
ztscan:
  ms2_tolerance_fwhm_factor: 1.5        # was 1.0
  quant_tolerance_fwhm_factor: 2.1      # new
fdr:
  classifier_ensemble_size: 1           # new
  classifier_fit_workers: 0             # new
  save_classifier_table: false          # new
  mbr_first_pass_anchor: false          # new
  mbr_run_protein_fdr: false            # new
  mbr_decoy_rt_shift_fwhm: 0            # new, rejected
search_output:
  min_k_fragments: 5
```

Unit tests at `33c06250`: 491 passed, 5 skipped.
