"""Module performing False Discovery Rate (FDR) control."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
from alphadia_search_rs import fdr_cross_fit_folds
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from alphadia.exceptions import TooFewPSMError
from alphadia.fdr.plotting import plot_fdr
from alphadia.fdr.utils import manage_torch_threads, train_test_split_indices

if TYPE_CHECKING:
    import pandas as pd

    from alphadia.fdr.classifiers import Classifier

logger = logging.getLogger()

# Below this standard deviation the probability is almost constant. The classifier then
# cannot separate targets from decoys, and the FDR filter keeps all PSMs.
_PROBA_COLLAPSE_STD_THRESHOLD = 1e-4

# The classifier can also collapse only partially: it assigns the same, best probability to a large share of
# PSMs, while the remaining probabilities stay spread out. The standard deviation check does not detect this, but
# the PSMs sharing the best probability can no longer be ranked against each other. In a healthy fit, only a few
# PSMs share the best probability.
_MAX_NUM_PSMS_AT_BEST_PROBA = 500

_MAX_FDR_CLASSIFIER_REINITS = 3

# With `train_on_best_candidate`, the classifier trains on the best candidate of each of these groups.
BEST_CANDIDATE_GROUP_COLUMN = "precursor_idx"
_BEST_CANDIDATE_MAX_ITER = 100
# With cross-fitting, the logistic regression that picks the best candidates of a fold is fit on at most this many rows.
# It has only one weight per feature, and its fit on all training rows of every fold was the main cost of cross-fitting.
_BEST_CANDIDATE_MAX_FIT_ROWS = 500_000
# The logistic regression scores this many rows at a time, to keep the copies of the features small.
_BEST_CANDIDATE_CHUNK_ROWS = 2_000_000

# Cross-fitting keeps the rows of each of these groups in one fold. An elution group holds a target, its decoy and all
# their candidates, which share the peak group and are too similar to count as unseen for each other.
CROSS_FIT_GROUP_COLUMN = "elution_group_idx"
# The final FDR round of the Rust backend splits the elution groups into this many folds. More folds give each fit more
# PSMs, but every fold costs one more fit.
CROSS_FIT_FOLDS = 5
_MIN_CROSS_FIT_FOLDS = 2

# A PSM needs more than this share of its evidence next to the better PSMs to keep its signal.
MIN_OWN_EVIDENCE = 0.5


def _fit_best_candidate_model(
    x: np.ndarray, y: np.ndarray, random_state: int | None
) -> Pipeline:
    """Fit the logistic regression that ranks the candidates of a group by their decoy logit."""
    logistic_regression = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=_BEST_CANDIDATE_MAX_ITER, random_state=random_state
        ),
    )
    logistic_regression.fit(x, y)
    return logistic_regression


def _lowest_logit_positions(decoy_logit: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Sorted positions of each group's row with the lowest decoy logit."""
    order = np.lexsort((decoy_logit, groups))
    is_first_of_group = np.ones(len(order), dtype=bool)
    is_first_of_group[1:] = groups[order][1:] != groups[order][:-1]
    return np.sort(order[is_first_of_group])


def _best_candidate_positions(
    x: np.ndarray, y: np.ndarray, groups: np.ndarray, random_state: int | None
) -> np.ndarray:
    """Sorted positions of each group's row with the lowest decoy logit of a logistic regression fit on all rows."""
    logistic_regression = _fit_best_candidate_model(x, y, random_state)
    return _lowest_logit_positions(logistic_regression.decision_function(x), groups)


def _best_candidate_idxs_from_subsample(
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    idxs: np.ndarray,
    random_state: int | None,
) -> np.ndarray:
    """The rows among `idxs` with the lowest decoy logit of their group, in the order of `idxs`.

    As `_best_candidate_positions` for the rows `idxs`, but the logistic regression is fit on at most
    `_BEST_CANDIDATE_MAX_FIT_ROWS` of them, drawn at random with `random_state`, and scores all of them in chunks.
    """
    idxs_model = idxs
    if len(idxs) > _BEST_CANDIDATE_MAX_FIT_ROWS:
        idxs_model = np.sort(
            np.random.default_rng(random_state).choice(
                idxs, _BEST_CANDIDATE_MAX_FIT_ROWS, replace=False
            )
        )
    logistic_regression = _fit_best_candidate_model(
        x[idxs_model], y[idxs_model], random_state
    )

    decoy_logit = np.empty(len(idxs), dtype=np.float64)
    for start in range(0, len(idxs), _BEST_CANDIDATE_CHUNK_ROWS):
        chunk = slice(start, start + _BEST_CANDIDATE_CHUNK_ROWS)
        decoy_logit[chunk] = logistic_regression.decision_function(x[idxs[chunk]])
    return idxs[_lowest_logit_positions(decoy_logit, groups[idxs])]


def _is_collapsed(proba: np.ndarray) -> bool:
    """Whether the probabilities are near-constant, or too many PSMs share the best probability."""
    return (
        float(np.std(proba)) < _PROBA_COLLAPSE_STD_THRESHOLD
        or int(np.sum(proba == proba.min())) > _MAX_NUM_PSMS_AT_BEST_PROBA
    )


def _fit_and_score(
    classifier: Classifier, x: np.ndarray, y: np.ndarray, idxs_fit: np.ndarray
) -> np.ndarray:
    """Fit `classifier` on the rows `idxs_fit` and return the decoy probability of all rows.

    A collapse is usually an unlucky set of start weights, so a new fit from scratch recovers it. The fit is repeated
    up to `_MAX_FDR_CLASSIFIER_REINITS` times.
    """
    classifier.fit(x[idxs_fit], y[idxs_fit])
    proba = classifier.predict_proba(x)[:, 1]

    n_reinit = 0
    while _is_collapsed(proba) and n_reinit < _MAX_FDR_CLASSIFIER_REINITS:
        n_reinit += 1
        logger.warning(
            f"FDR classifier collapsed ({np.unique(proba).size:,} unique "
            f"value(s) over {len(proba):,} PSMs, "
            f"{int(np.sum(proba == proba.min())):,} at the best "
            f"one); reinitializing from scratch and retrying "
            f"({n_reinit}/{_MAX_FDR_CLASSIFIER_REINITS})."
        )
        classifier.reset()
        classifier.fit(x[idxs_fit], y[idxs_fit])
        proba = classifier.predict_proba(x)[:, 1]
    return proba


def _assign_folds(
    groups: np.ndarray, n_folds: int, random_state: int | None
) -> np.ndarray:
    """Return the fold of every row. All rows of a group get the same fold.

    The groups are spread at random and evenly over the folds: the number of groups per fold differs by one at most.
    """
    seed = int(np.random.default_rng(random_state).integers(2**63))
    return fdr_cross_fit_folds(
        np.ascontiguousarray(groups, dtype=np.int64), n_folds, seed=seed
    )


def _penalize_shared_signal(
    proba: np.ndarray, share: np.ndarray, weight: float
) -> np.ndarray:
    """The decoy probabilities with `weight * -log(share)` added to their log odds; `share` can be a bit above 1."""
    odds_factor = np.minimum(share, 1.0) ** -weight
    return proba * odds_factor / (1 - proba + proba * odds_factor)


def _cross_fit_folds(
    groups: np.ndarray | None,
    y: np.ndarray,
    n_folds: int,
    random_state: int | None,
) -> np.ndarray | None:
    """Return the cross-fit fold of every PSM, or None if the PSMs cannot be cross-fitted.

    `groups` is the elution group of every PSM, in the order of `y`. Cross-fitting needs the elution groups, at least
    `n_folds` of them, and targets and decoys outside of every fold to fit on. Otherwise the caller falls back to one
    fit for all PSMs.
    """
    if groups is None:
        logger.warning(
            f"no cross-fitting of the FDR classifier: column {CROSS_FIT_GROUP_COLUMN} is missing"
        )
        return None

    n_groups = len(np.unique(groups))
    if n_groups < n_folds:
        logger.warning(
            f"no cross-fitting of the FDR classifier: {n_groups} elution groups for {n_folds} folds"
        )
        return None

    folds = _assign_folds(groups, n_folds, random_state)
    n_decoys_outside = y.sum() - np.bincount(folds, weights=y)
    n_targets_outside = (1 - y).sum() - np.bincount(folds, weights=1 - y)
    if n_decoys_outside.min() == 0 or n_targets_outside.min() == 0:
        logger.warning(
            "no cross-fitting of the FDR classifier: a fold has no targets or no decoys to fit on"
        )
        return None
    return folds


def _cross_fit_and_score(  # noqa: PLR0913 # too many arguments
    classifier: Classifier,
    x: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    best_candidate_groups: np.ndarray | None,
    random_state: int | None,
) -> np.ndarray:
    """Return the decoy probability of every row from a classifier that was fit without the fold of the row.

    The classifier cross-fits itself, see `Classifier.cross_fit_predict_proba`: `classifier` is not fit. With
    `best_candidate_groups`, the fit of each fold uses only the best candidate of each of these groups among the rows
    of the other folds, see `_best_candidate_idxs_from_subsample`.

    If the probabilities of a fold collapse, all folds are fit again, up to `_MAX_FDR_CLASSIFIER_REINITS` times.
    """
    n_folds = int(folds.max()) + 1
    fit_rows = None
    if best_candidate_groups is not None:
        fit_rows = [
            _best_candidate_idxs_from_subsample(
                x, y, best_candidate_groups, np.flatnonzero(folds != fold), random_state
            )
            for fold in range(n_folds)
        ]
        logger.info(
            f"cross-fitting on the best candidate of each precursor: "
            f"{', '.join(f'{len(rows):,}' for rows in fit_rows)} rows for the {n_folds} folds"
        )

    def is_collapsed_fold(proba: np.ndarray) -> bool:
        return any(_is_collapsed(proba[folds == fold]) for fold in range(n_folds))

    logger.info(f"cross-fitting {len(x):,} rows in {n_folds} folds")
    proba = classifier.cross_fit_predict_proba(x, y, folds, fit_rows)[:, 1]
    n_reinit = 0
    while is_collapsed_fold(proba) and n_reinit < _MAX_FDR_CLASSIFIER_REINITS:
        n_reinit += 1
        logger.warning(
            f"FDR classifier collapsed in a cross-fit fold; cross-fitting again from scratch "
            f"({n_reinit}/{_MAX_FDR_CLASSIFIER_REINITS})."
        )
        proba = classifier.cross_fit_predict_proba(x, y, folds, fit_rows)[:, 1]
    return proba


@manage_torch_threads(max_threads=2)
def perform_fdr(  # noqa: C901, PLR0912, PLR0913, PLR0915 # too complex, too many branches, too many statements, too many arguments
    classifier: Classifier,
    available_columns: list[str],
    psm_df: pd.DataFrame,
    decoy_mask: np.ndarray,
    *,
    competitive: bool = False,
    group_channels: bool = True,
    figure_path: str | None = None,
    own_evidence: Callable[[pd.DataFrame], np.ndarray] | None = None,
    evidence_weight: float = 0.0,
    train_on_best_candidate: bool = False,
    fdr_heuristic: float = 0.1,
    random_state: int | None = None,
    cross_fit_folds: int = 0,
) -> pd.DataFrame:
    """Performs FDR calculation on a dataframe of target and decoy PSMs.

     Currently, it does not scale above 2 threads also for large problems, so thread number is limited to 2.
     `psm_df` is not modified: the PSMs are copied once, the targets ahead of the decoys.

    Parameters
    ----------
    classifier : Classifier
        A classifier that implements the fit and predict_proba methods

    available_columns : list[str]
        A list of column names that are available for the classifier

    psm_df : pd.DataFrame
        A dataframe of target and decoy PSMs

    decoy_mask : np.ndarray, dtype=bool
        Whether each row of `psm_df` is a decoy of the target-decoy competition

    competitive : bool
        Whether to perform competitive FDR calculation where only the highest scoring PSM in a target-decoy pair is retained

    group_channels : bool
        Whether to group PSMs by channel before performing competitive FDR calculation

    figure_path : str, default=None
        The path to save the FDR plot to

    own_evidence : Callable[[pd.DataFrame], np.ndarray], default=None
        Returns for each of the PSMs it is given the share of its fragment evidence that remains next to the PSMs with
        a lower `proba`. The PSMs with a share of at most `MIN_OWN_EVIDENCE` are removed. None keeps all PSMs.

    evidence_weight : float, default=0
        The log odds of the remaining PSMs fall by this weight times the logarithm of their share, so a PSM that shares
        part of its signal needs a better score. 0 leaves `proba` as it is.

    train_on_best_candidate : bool, default=False
        Train the classifier only on the most target-like candidate of each precursor, as picked by a logistic
        regression on all training rows. With `cross_fit`, the logistic regression of a fold is fit on at most
        `_BEST_CANDIDATE_MAX_FIT_ROWS` random training rows of the fold. All rows are still scored.

    fdr_heuristic : float, default=0.1
        Only the PSMs up to this q-value are tested with `own_evidence` and kept. The test of a PSM depends only on
        the PSMs with a lower `proba`, so this value limits the run time and does not change the tests.

    random_state : int, optional
        The random state for train-test split reproducibility.

    cross_fit_folds : int, default=0
        With 2 or more folds, score every PSM with a classifier that was not fit on it. The elution groups (a target,
        its decoy and all their candidates) are split into this many folds, and the PSMs of a fold get the probability
        of a classifier fit on the other folds. A classifier scores the rows it was fit on in favour of their labels:
        a false target that was fit as a target scores better than a decoy that was fit as a decoy. The decoys then
        underestimate the false targets. Scores from a classifier that has not seen the row do not have this bias.
        More folds give each fit more rows, but every fold costs one more fit. The classifier cross-fits itself, see
        `Classifier.cross_fit_predict_proba`, and `classifier` itself is not fit. Without cross-fitting, one fit on
        80% of the PSMs scores all PSMs. This is also the fallback if the PSMs cannot be cross-fitted, see
        `_cross_fit_folds`.

    Returns
    -------
    psm_df : pd.DataFrame
        A dataframe of PSMs with q-values and probabilities.
        The columns `qval` and `proba` are added.

    """
    complete = psm_df[available_columns].notna().all(axis=1).to_numpy()
    target_rows = np.flatnonzero(~decoy_mask & complete)
    decoy_rows = np.flatnonzero(decoy_mask & complete)
    target_dropped = int((~decoy_mask).sum()) - len(target_rows)
    decoy_dropped = int(decoy_mask.sum()) - len(decoy_rows)

    if target_dropped > 0:
        logger.warning(f"dropped {target_dropped} target PSMs due to missing features")

    if decoy_dropped > 0:
        logger.warning(f"dropped {decoy_dropped} decoy PSMs due to missing features")

    n_target, n_decoy = len(target_rows), len(decoy_rows)
    if np.abs(n_target - n_decoy) / ((n_target + n_decoy) / 2) > 0.1:  # noqa: PLR2004
        logger.warning(
            f"FDR calculation for {n_target} target and {n_decoy} decoy PSMs"
        )
        logger.warning(
            "FDR calculation may be inaccurate as there is more than 10% difference in the number of target and decoy PSMs"
        )

    if random_state is not None:
        logger.info(f"Using random state {random_state} for FDR calculation")

    # X and y hold the targets first and the decoys after them. The groups of the rows are read here in that order
    # from the table as it came in, so that they belong to the rows of X whether or not the table is reordered too.
    row_order = np.concatenate([target_rows, decoy_rows])
    cross_fit_groups = (
        psm_df[CROSS_FIT_GROUP_COLUMN].to_numpy()[row_order]
        if CROSS_FIT_GROUP_COLUMN in psm_df.columns
        else None
    )
    best_candidate_groups = (
        psm_df[BEST_CANDIDATE_GROUP_COLUMN].to_numpy()[row_order]
        if train_on_best_candidate
        else None
    )
    psm_df = psm_df.take(row_order)
    X = psm_df[available_columns].to_numpy()
    y = np.concatenate([np.zeros(n_target), np.ones(n_decoy)])

    try:
        idxs_train, idxs_test = train_test_split_indices(
            len(X), test_size=0.2, random_state=random_state
        )
    except TooFewPSMError:
        logger.warning(
            "Too few PSMs for FDR classification, assigning qval=1.0 and proba=1.0 to all PSMs."
        )
        psm_df["qval"] = 1.0
        psm_df["proba"] = 1.0
        return psm_df

    y_train, y_test = y[idxs_train], y[idxs_test]
    # The other candidates of a precursor are mostly noise peaks whose target label is wrong.
    idxs_fit = idxs_train
    # With cross-fitting, each fold picks its training rows from the other folds.
    folds = (
        _cross_fit_folds(cross_fit_groups, y, cross_fit_folds, random_state)
        if cross_fit_folds >= _MIN_CROSS_FIT_FOLDS
        else None
    )
    if train_on_best_candidate and folds is None:
        idxs_fit = idxs_train[
            _best_candidate_positions(
                X[idxs_train],
                y_train,
                best_candidate_groups[idxs_train],
                random_state,
            )
        ]
        logger.info(
            f"training on the best candidate of each precursor: {len(idxs_fit):,} of {len(idxs_train):,} rows"
        )

    psm_df["_decoy"] = y

    if competitive:
        group_columns = (
            ["elution_group_idx", "channel"]
            if group_channels
            else ["elution_group_idx"]
        )
    else:
        group_columns = ["precursor_idx"]

    if folds is not None:
        predicted_proba = _cross_fit_and_score(
            classifier,
            X,
            y,
            folds,
            best_candidate_groups,
            random_state,
        )
    else:
        predicted_proba = _fit_and_score(classifier, X, y, idxs_fit)
    del X

    if _is_collapsed(predicted_proba):
        logger.warning(
            "FDR classifier still collapsed after the retries; target/decoy "
            "separation failed and q-values may not filter PSMs."
        )

    psm_df["proba"] = predicted_proba
    psm_df.sort_values(
        ["proba", "precursor_idx"], ascending=True, inplace=True
    )  # last sort to break ties

    psm_df = get_q_values(psm_df, "proba", "_decoy")

    if own_evidence is not None:
        # If no PSM is below this q-value, there is nothing to identify and all PSMs stay.
        stop_idx = psm_df["qval"].searchsorted(fdr_heuristic, side="left")
        if stop_idx > 0:
            psm_df = psm_df.iloc[:stop_idx]
            share = own_evidence(psm_df)
            is_kept = share > MIN_OWN_EVIDENCE
            logger.info(
                f"Removed {(~is_kept).sum():,} of {len(psm_df):,} PSMs whose signal better PSMs explain"
            )
            psm_df = psm_df[is_kept]
            if evidence_weight > 0:
                proba = _penalize_shared_signal(
                    psm_df["proba"].to_numpy(), share[is_kept], evidence_weight
                )
                psm_df = psm_df.assign(proba=proba).sort_values(
                    ["proba", "precursor_idx"]
                )

    psm_df = keep_best(psm_df, group_columns=group_columns)
    psm_df = get_q_values(psm_df, "proba", "_decoy")

    if figure_path is not None:
        plot_fdr(
            y_train,
            y_test,
            predicted_proba[idxs_train],
            predicted_proba[idxs_test],
            psm_df["qval"],
            figure_path=figure_path,
        )

    return psm_df


def keep_best(
    psm_df: pd.DataFrame,
    score_column: str = "proba",
    group_columns: list[str] | None = None,
) -> pd.DataFrame:
    """Keep the best PSM for each group of PSMs with the same precursor_idx.

    This function is used to select the best candidate PSM for each precursor.
    if the group_columns is set to ['channel', 'elution_group_idx'] then its used for target decoy competition.

    Parameters
    ----------
    psm_df : pd.DataFrame
        The dataframe containing the PSMs.

    score_column : str
        The name of the column containing the score to use for the selection.

    group_columns : list[str], default=['channel', 'precursor_idx']
        The columns to use for the grouping.

    Returns
    -------
    pd.DataFrame
        The dataframe containing the best PSM for each group.

    """
    if group_columns is None:
        group_columns = ["channel", "precursor_idx"]
    psm_df = psm_df.reset_index(drop=True)
    psm_df = psm_df.sort_values(
        [score_column, *group_columns], ascending=True
    )  # last sort to break ties
    psm_df = psm_df.groupby(group_columns).head(1)
    return psm_df.sort_index().reset_index(drop=True)


def _fdr_to_q_values(fdr_values: np.ndarray) -> np.ndarray:
    """Converts FDR values to q-values.

    Takes a ascending sorted array of FDR values and converts them to q-values.
    for every element the lowest FDR where it would be accepted is used as q-value.

    Parameters
    ----------
    fdr_values : np.ndarray
        The FDR values to convert.

    Returns
    -------
    np.ndarray
        The q-values.

    """
    fdr_values_flipped = np.flip(fdr_values)
    q_values_flipped = np.minimum.accumulate(fdr_values_flipped)
    return np.flip(q_values_flipped)


def get_q_values(
    psm_df: pd.DataFrame,
    score_column: str = "proba",
    decoy_column: str = "_decoy",
    qval_column: str = "qval",
    extra_sort_columns: list[str] | None = None,
) -> pd.DataFrame:
    """Calculates q-values for a dataframe containing PSMs.

    Parameters
    ----------
    psm_df : pd.DataFrame
        The dataframe containing the PSMs.

    score_column : str, default='proba'
        The name of the column containing the score to use for the selection.
        Ascending sorted values are expected.

    decoy_column : str, default='_decoy'
        The name of the column containing the decoy information.
        Decoys are expected to be 1 and targets 0.

    qval_column : str, default='qval'
        The name of the column to store the q-values in.

    extra_sort_columns : list[str], default=['precursor_idx']
        Additional columns to sort by after score_column and decoy_column to break ties.

    Returns
    -------
    pd.DataFrame
        The dataframe containing the q-values in column qval.

    """
    if extra_sort_columns is None:
        extra_sort_columns = ["precursor_idx"]

    # Decoys sort before targets on tied scores. q-values come from a running decoy count,
    # so targets first would let a block of tied scores pass as decoy-free.
    sort_order = [True, False, *[True] * len(extra_sort_columns)]
    psm_df = psm_df.sort_values(
        [score_column, decoy_column, *extra_sort_columns], ascending=sort_order
    )
    target_values = 1 - psm_df[decoy_column].to_numpy()
    decoy_cumsum = np.cumsum(psm_df[decoy_column].to_numpy())
    target_cumsum = np.cumsum(target_values)
    fdr_values = (
        decoy_cumsum / target_cumsum
    )  # TODO: RuntimeWarning: divide by zero encountered in divide
    psm_df[qval_column] = _fdr_to_q_values(fdr_values)
    return psm_df
