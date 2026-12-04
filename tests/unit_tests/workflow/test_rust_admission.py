"""Unit tests for the admission of selected candidates to scoring."""

from unittest.mock import MagicMock

import numpy as np
import pandas as pd

from alphadia.workflow.peptidecentric.rust.admission import (
    admit_candidates,
    evidence_weight,
)

NUM_GROUPS = 4000
NUM_IDENTIFIED = 400


class _Candidates:
    """One target and one decoy candidate per elution group; the first targets carry evidence, the rest do not.

    The selection score is shuffled, so it does not follow the evidence.
    """

    def __init__(self):
        rng = np.random.default_rng(1)
        self.precursor_idx = np.arange(2 * NUM_GROUPS, dtype=np.uint64)
        self.rank = np.zeros(2 * NUM_GROUPS, dtype=np.uint64)
        self.is_decoy = np.tile([0, 1], NUM_GROUPS)
        self.elution_group_idx = np.repeat(np.arange(NUM_GROUPS), 2)
        is_true = (self.elution_group_idx < NUM_IDENTIFIED) & (self.is_decoy == 0)
        self.evidence = (rng.normal(0, 1, 2 * NUM_GROUPS) + 6 * is_true).astype(
            np.float32
        )
        self.score = rng.permutation(10 + self.evidence)
        self.identified = self.precursor_idx[is_true]
        self.selected = None

    def to_arrays(self):
        return (self.precursor_idx, self.rank, self.score)

    def selection_evidence_arrays(self):
        return {"selection_evidence": self.evidence}

    def select(self, precursor_idx, rank):
        self.selected = precursor_idx
        return self

    def library(self):
        library = MagicMock()
        library.get_precursor_df.return_value = pd.DataFrame(
            {
                "precursor_idx": self.precursor_idx,
                "decoy": self.is_decoy,
                "elution_group_idx": self.elution_group_idx,
            }
        )
        return library


def test_evidence_weight_ranks_identified_like_candidates_above_decoy_like_ones():
    # Given: decoy candidates with evidence around 0 and identified candidates around 6
    candidates = _Candidates()
    is_identified = np.isin(candidates.precursor_idx, candidates.identified)

    # When: the weight of evidence is computed
    weight = evidence_weight(
        candidates.evidence[:, None].astype(np.float64),
        candidates.is_decoy == 1,
        is_identified,
        candidates.elution_group_idx,
    )

    # Then: the weight follows the evidence, and identified candidates weigh more than decoys
    assert np.corrcoef(weight, candidates.evidence)[0, 1] > 0.99
    assert np.median(weight[is_identified]) > np.median(
        weight[candidates.is_decoy == 1]
    )


def test_admission_keeps_the_count_of_the_score_cutoff_by_evidence_weight():
    # Given: candidates whose selection score does not follow their evidence, and the precursors identified in
    # calibration
    candidates = _Candidates()

    # When: the candidates are admitted with a score cutoff of 10
    admit_candidates(
        candidates, candidates.library(), 10.0, candidates.identified, MagicMock()
    )

    # Then: as many candidates are kept as are above the score cutoff, and they are those with the most evidence
    num_above = int((candidates.score > 10.0).sum())
    assert len(candidates.selected) == num_above
    kept_evidence = candidates.evidence[candidates.selected.astype(int)]
    assert kept_evidence.min() >= np.sort(candidates.evidence)[-num_above] - 0.5
    assert set(candidates.identified) <= set(candidates.selected)


def test_admission_keeps_the_candidates_above_the_score_cutoff_without_examples():
    # Given: candidates, but no precursors identified in calibration
    candidates = _Candidates()

    # When: the candidates are admitted with a score cutoff of 10
    admit_candidates(candidates, candidates.library(), 10.0, None, MagicMock())

    # Then: the candidates above the score cutoff are kept
    assert set(candidates.selected) == set(
        candidates.precursor_idx[candidates.score > 10.0]
    )
