# Splitting shared signal

In a DIA spectrum, one fragment peak can come from several co-eluting peptides. The split divides such a peak between
the peptides that can explain it. The input is the best candidate of each
precursor with a first decoy probability. The output is a set of classifier features on the part of each peptide, and
the pairs of near-identical peptides ("twins").

# Model

A peptide `c` has ions `i` with a library intensity `l(c, i)`, the M0 peaks and the M+1 peaks that cannot overlap
another ion of the peptide or of its decoy pair. The library intensity includes the share of the isotope that the
quadrupole window lets through. The observed intensity `y(c, i)` is the sum over the cycles of the peak, weighted by a
Gaussian at the apex of `c`.

**1. Find the claims.** A competitor `q` claims an ion of `c` if

- `q` is plausible (the caller decides this by its first score),
- its precursor is in the isolation window that `c` is read from, and the peak windows of both overlap in time,
- an ion of `q` is within the mass tolerance.

Its expected share of an ion in the peak window of `c` follows the overlap `o(c, q)`: the elution Gaussian of `q` in the
peak window of `c`, relative to that in its own window. With ion mobility, the same ratio of its mobility peak is a factor of
`o(c, q)`, so a peptide at another mobility claims nothing.

**2. Fit the abundances.** The abundance `a(c)` comes from the non-negative least squares fit of `DOCS.md`: all ions of `c`
together with those of the competitors that claim one of them.

**3. Divide the claimed ions** in proportion to the expected intensities:

```text
other(c, i) = y(c, i) · Σ_q a(q) l(q, i) o(c, q) / (a(c) l(c, i) + Σ_q a(q) l(q, i) o(c, q))
```

# Features

The first score, and for the part that stays with the peptide: the abundance, the cosine with the library, the change of
the cosine, the improvement of the fit, the remaining misfit, and the number of ions that others explain by less than
20 %.

The number of claimed ions and the similarity to a competitor are not features. They describe how crowded the library is
around a peptide, which differs between targets and decoys.

# Twins

Two peptides with different sequences are twins if their apexes are less than 3 s apart and the ions they share hold
at least half of the library intensity of both. Only the ions that they do not share can tell them apart. The unshared
evidence `e` of a twin compares these ions with the prediction from all its ions, after the signal of the other
competitors is taken away: 1 if they are as strong as predicted, 0 if there is no such ion, -1 if they are absent.

- Both stay if both have `e ≥ 0.8`.
- Otherwise the one with the higher `e` stays if the difference is at least 0.8.
- Otherwise neither stays, since the signal does not tell which of them is there.

One of two twins that both go is there, and its signal is too. Both therefore stay competitors in the test of the own
evidence (`DOCS.md`). Without them, a rider on their ions would have this signal for itself. A twin that loses against a
clearly better one does not explain anything.

Peptides that differ only by isoleucine and leucine have the same ions. They are one peptide for this method: the caller
gives only the best one of them at one time, and the same `sequence` and `form` for all of them.

# Contract

- Targets and decoys are treated the same; the method does not know which is which.
- The result does not depend on the order of the PSMs.
