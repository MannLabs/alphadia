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

# Steps

The input is the best candidate of each precursor with its score in a first FDR.

| step | what it does | details |
|---|---|---|
| 1. Same ions | Of the PSMs that differ only by isoleucine and leucine, less than 3 s apart, the best one stays. | `peptide.rs` |
| 2. Split | Divides the signal of shared ions between the PSMs, and describes how well the part of each PSM fits its library spectrum. | `SPLIT.md` |
| 3. Score correction | A small cross-fitted network corrects the score of the first FDR by these features. | `score_correction.rs` |
| 4. Twins | Of two PSMs that share most of their ions, both stay only if both have signal on their other ions. Of the forms of one peptide that differ by the modification sites, the best one stays. | `SPLIT.md` |
| 5. Own evidence | A PSM stays if more than half of its evidence is its own. The decoy odds of the others rise by 1 / share². | `OWN_EVIDENCE.md` |
| 6. Competition | Of the target and the decoys of an elution group, the best one stays. | |

Steps 4 and 5 compare the PSMs with a q-value below 10 % after step 3. The others are removed. Data with ion mobility
skips step 5. The limit of the evidence was set on data without ion mobility, and with it the step removes confident
targets.

The q-values are the target-decoy q-values after step 6.

# Contract

- Targets and decoys are treated the same. Only the training of step 3, the competition and the q-values know the labels.
- The result does not depend on the order of the PSMs.
- Equal input and an equal seed give the same result.
