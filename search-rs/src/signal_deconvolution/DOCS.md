# Problem

In data-independent acquisition, the instrument fragments all precursors in an isolation window together. The spectra of
peptides that elute together add up. The search scores each candidate as if it were alone, so one fragment signal can
support many candidates. A candidate that only has signal on the ions of another peptide is a *rider*:

```text
  m/z            a    b    c    d    e    f    g    h
  observed       █    █    █    █    █
  peptide A      █    █    █    █    █                    explains everything
  rider R             █    █         █    █    █    █     b, c, e are the signal of A; f, g, h are absent
```

A peptide B that really elutes together with A can share the same ions. The number of shared ions does not tell R from
B. What tells them apart is what is left of the evidence for the candidate once A has explained its part of the signal.

# Input

| input | meaning |
|---|---|
| `dia_data` | the run, `DIAData` or `TimsDIAData` |
| `lib` | the library with the search m/z of the run. All fragments of a precursor count, also those without signal |
| `candidates` | the candidates with their peak windows in cycles |
| `precursor_idx`, `rank` | the candidate of each PSM |
| `proba` | the score of each PSM. A **lower** value is better |
| `mass_tolerance` | the calibrated MS2 tolerance of the search in ppm |
| `fwhm_rt` | the calibrated FWHM of the elution peaks in seconds |
| `fwhm_mobility` | the calibrated FWHM of the mobility peaks. Data without ion mobility ignores it |

# Output

The share of the evidence for each PSM that remains next to the better PSMs, in the order of the PSMs.

# Model

The observed intensity `y` of ion `i` is the sum over the peptides `p` with their abundance `a` and their library
spectrum `s`, plus noise:

```text
y_i = Σ_p a_p s_ip + noise_i        a_p ≥ 0
```

The abundances minimise the squared residuals in units of the noise variance, a non-negative weighted least squares fit:

```text
cost = Σ_i (y_i − m_i)² / v(max(y_i, m_i))        m_i = Σ_p a_p s_ip
v(x) = d² + d x + (0.3 x)²
```

`d` is the detection limit. The three terms are the background, the counting of ions, and the error of the predicted
library intensity. The last term limits the cost of one ion to `1 / 0.3²`. This holds for signal that no spectrum
explains and for a predicted ion that is absent, so one bad ion cannot decide the fit.

The evidence for a candidate `c` next to a set of other peptides is the improvement of the fit when `c` joins them. It is
twice the log likelihood ratio of the two fits:

```text
evidence(c | others) = cost(best fit of the others) − cost(best fit of the others and c)
```

The result is the share that is its own:

```text
evidence(c | better candidates) / evidence(c | nothing)
```

- **Rider**: the better candidates already explain its ions. Adding it does not improve the fit. The share is about 0.
- **Co-eluting peptide**: its other ions stay unexplained without it. The share stays high, also if it shares many ions
  and if the other peptide is much stronger.
- **No competitor on its ions**: both fits are the same. The share is 1.

The share does not depend on the total evidence, so a weak candidate without competitors is never removed. How much
evidence is enough is the task of the FDR, not of this step.

# Algorithm

**1. Measure the detection limit** `d`: the 5th percentile of the raw peaks that the candidates pick up.

**2. Find the competitors** of each candidate: all candidates with a better `proba` that can have put signal into its
peak. There is no RT tolerance and no minimum number of shared ions:

- the quadrupole isolated M0, M+1 or M+2 of the competitor in an isolation window that the candidate is read from,
- the peak windows of both overlap in time,
- with ion mobility, at least 1 % of the mobility peak of the competitor is in the mobility window of the candidate,
- an ion of each can pick up the same raw peak.

A competitor whose ions have no signal in this peak gets the abundance 0 in the fit. A peptide at another mobility must
not be a competitor: its ions can match the signal of the candidate by chance, and the fit would explain that signal
twice.

**3. Read the mixed spectrum** in the peak window of the candidate, and with ion mobility in the mobility window that
scoring reads (`Candidate::centred_mobility_filter`). The intensity of an ion is the sum over the cycles,
weighted by a Gaussian with the FWHM of the run at the apex of the candidate. A peptide at the edge of the peak window
therefore counts little. Two ions are one row of the fit only if they pick up the same raw peak. An ion without a peak is
a row with the intensity 0, which counts against each spectrum that predicts it.

**4. Fit** the abundances with and without the candidate, by coordinate descent. The weights follow the fitted
intensities (iterative reweighting). The cost can have two minima, so the fit starts from two points and the better one
counts.

# Contract

- The PSMs are tested independently and against better ones only. The result for a PSM therefore does not change if worse
  PSMs are added or removed, or if the rows have a different order. `precursor_idx` and then `rank` break a tie.
- Targets and decoys are treated the same; the method does not know which is which.
- The share of evidence must not become a classifier feature: it describes how crowded the library is around a
  candidate, which differs between targets and decoys.
- A PSM that is repeated, not in `candidates` or not in `lib` is an error, as is a NaN `proba`.
