"""Retention time of each peptide, learned in a run from its own confident identifications.

The library RT, even after the LOESS calibration of the search, misses what is specific to a peptide on this column:
its composition and its ends. A model of the confident identifications corrects the library RT by these.
"""

import logging

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import SplineTransformer

logger = logging.getLogger()

RESIDUES = "ACDEFGHIKLMNPQRSTVWY"
# Residues from each end, one-hot: the ends change the retention most.
END_RESIDUES = 5
FOLDS = 3
SPLINE_KNOTS = 12
RIDGE_ALPHAS = np.logspace(-2, 4, 7)
TREE_ITERATIONS = 400
TREE_LEARNING_RATE = 0.05
TREE_MIN_SAMPLES_LEAF = 40
# The fold of a sequence and the trees do not depend on the run's random state, so a run always gets the same times.
RANDOM_STATE = 0
# Fewer confident peptides cannot fill the spline and the trees.
MIN_CONFIDENT_PEPTIDES = 200
# Residue counts, length and oxidations: the columns that also interact with the library RT.
N_COMPOSITION_COLUMNS = len(RESIDUES) + 2


def _composition(sequence: pd.Series, mods: pd.Series) -> np.ndarray:
    """Residue counts, length, oxidations, and the residues at both ends one-hot."""
    n = len(sequence)
    codes = np.full((n, sequence.str.len().max()), -1)
    for row, residues in enumerate(sequence):
        codes[row, : len(residues)] = [RESIDUES.find(r) for r in residues]
    length = (codes >= 0).sum(1)
    counts = np.stack([(codes == r).sum(1) for r in range(len(RESIDUES))], 1)
    ends = [codes[:, k] for k in range(END_RESIDUES)] + [
        codes[np.arange(n), length - 1 - k] for k in range(END_RESIDUES)
    ]
    one_hot = np.concatenate(
        [e[:, None] == np.arange(len(RESIDUES))[None] for e in ends], 1
    )
    oxidations = mods.str.count("Oxidation").to_numpy()
    return np.concatenate(
        [counts, length[:, None], oxidations[:, None], one_hot], 1
    ).astype(np.float32)


def expected_rt(
    sequence: pd.Series,
    mods: pd.Series,
    library_rt: np.ndarray,
    observed_rt: np.ndarray,
) -> np.ndarray | None:
    """Expected RT of each peptide, from a model of the peptides with an `observed_rt`.

    The model is a spline of the library RT and a ridge regression on the composition, corrected by boosted trees.
    Each peptide's RT comes from a model trained without its sequence, so its own observation never enters it.

    Parameters
    ----------
    sequence : pd.Series
        The sequence of each peptide.
    mods : pd.Series
        The modifications of each peptide, as in the library.
    library_rt : np.ndarray
        The library RT of each peptide.
    observed_rt : np.ndarray
        The observed RT of the confident peptides, NaN for all others.

    Returns
    -------
    np.ndarray | None
        The expected RT of each peptide, in the unit of `observed_rt`. None with fewer than `MIN_CONFIDENT_PEPTIDES`
        confident peptides.
    """
    known = ~np.isnan(observed_rt)
    if known.sum() < MIN_CONFIDENT_PEPTIDES:
        return None

    _, sequence_number = np.unique(sequence.to_numpy(), return_inverse=True)
    fold = (
        np.random.default_rng(RANDOM_STATE).permutation(sequence_number.max() + 1)[
            sequence_number
        ]
        % FOLDS
    )
    composition = _composition(sequence, mods)
    span = max(library_rt.max() - library_rt.min(), np.finfo(np.float32).eps)
    library = ((library_rt - library_rt.min()) / span).astype(np.float64)[:, None]

    expected = np.zeros(len(library))
    for f in range(FOLDS):
        train, predict = known & (fold != f), fold == f
        spline = SplineTransformer(n_knots=SPLINE_KNOTS).fit(library[train])
        x = np.concatenate(
            [
                spline.transform(library),
                composition,
                # The effect of the composition changes along the gradient.
                composition[:, :N_COMPOSITION_COLUMNS] * (library - 0.5),
            ],
            1,
        )
        ridge = RidgeCV(alphas=RIDGE_ALPHAS).fit(x[train], observed_rt[train])
        line = ridge.predict(x)
        x_trees = np.concatenate([library, line[:, None], composition], 1)
        trees = HistGradientBoostingRegressor(
            loss="absolute_error",
            max_iter=TREE_ITERATIONS,
            learning_rate=TREE_LEARNING_RATE,
            min_samples_leaf=TREE_MIN_SAMPLES_LEAF,
            random_state=RANDOM_STATE,
        ).fit(x_trees[train], (observed_rt - line)[train])
        expected[predict] = line[predict] + trees.predict(x_trees[predict])

    error = np.abs(expected - observed_rt)[known]
    logger.info(
        f"peptide RT model on {known.sum():,} confident peptides: absolute error median "
        f"{np.median(error):.1f}, 90 % {np.percentile(error, 90):.1f}"
    )
    return expected
