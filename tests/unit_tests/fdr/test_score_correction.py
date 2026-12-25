"""Unit tests for the score correction classifier."""

from unittest.mock import patch

import numpy as np
import pytest

from alphadia.fdr.score_correction import ScoreCorrectionClassifier

N_ROWS = 6_000
N_FOLDS = 3


def _psms(n_rows: int = N_ROWS) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Features, labels and folds. Both the earlier logit (column 1) and column 0 tell decoys from targets."""
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, n_rows)
    x = rng.normal(size=(n_rows, 3)).astype(np.float32)
    x[:, 0] += 2 * y
    x[:, 1] += 2 * y - 1
    return x, y, np.arange(n_rows) % N_FOLDS


def _cross_fit(x, y, folds, n_folds=N_FOLDS, random_state=0):
    classifier = ScoreCorrectionClassifier(logit_column=1, random_state=random_state)
    return classifier.cross_fit(x, y, folds, n_folds, np.ones(len(y), dtype=bool))


def _auc(proba: np.ndarray, y: np.ndarray) -> float:
    """The share of the pairs of a decoy and a target in which the decoy has the higher probability."""
    rank = proba.argsort().argsort()
    n_decoys = y.sum()
    return (rank[y == 1].sum() - n_decoys * (n_decoys - 1) / 2) / (
        n_decoys * (len(y) - n_decoys)
    )


def test_score_correction_starts_at_the_earlier_score():
    # Given: PSMs with an earlier logit, of which one is far beyond the bound
    x, y, folds = _psms()
    x[0, 1] = 1e6

    # When: the networks are not trained
    with patch("alphadia.fdr.score_correction._EPOCHS", 0):
        proba = _cross_fit(x, y, folds)

    # Then: the probabilities are those of the earlier logit
    np.testing.assert_allclose(proba[1:], 1 / (1 + np.exp(-x[1:, 1].astype(float))))
    assert np.isfinite(np.log(proba[0]))


@pytest.mark.parametrize("n_folds", [1, N_FOLDS])
def test_score_correction_uses_the_other_features(n_folds):
    # Given: PSMs with a feature that adds information to the earlier logit
    x, y, folds = _psms()

    # When: the score is corrected
    proba = _cross_fit(x, y, folds if n_folds > 1 else np.zeros(len(y)), n_folds)

    # Then: it separates targets and decoys better than the earlier logit
    assert _auc(proba, y) > _auc(x[:, 1], y) + 0.03


def test_score_correction_does_not_score_a_psm_by_its_own_label():
    # Given: the labels of one fold are exchanged
    x, y, folds = _psms()
    is_first_fold = folds == 0
    y_exchanged = np.where(is_first_fold, 1 - y, y)

    # When: the score is corrected with both sets of labels
    proba, proba_exchanged = _cross_fit(x, y, folds), _cross_fit(x, y_exchanged, folds)

    # Then: the scores of this fold are the same, those of the others are not
    np.testing.assert_array_equal(proba[is_first_fold], proba_exchanged[is_first_fold])
    assert not np.allclose(proba[~is_first_fold], proba_exchanged[~is_first_fold])


def test_score_correction_is_reproducible():
    # Given: the same PSMs
    x, y, folds = _psms()

    # When: the score is corrected with the same and with another random state
    first, second, other = (_cross_fit(x, y, folds, random_state=s) for s in (1, 1, 2))

    # Then: only the same random state gives the same result
    np.testing.assert_array_equal(first, second)
    assert not np.array_equal(first, other)
