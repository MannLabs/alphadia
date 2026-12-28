"""Module performing False Discovery Rate (FDR) control."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
from alphadia_search_rs import fdr_cross_fit_folds
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from alphadia.exceptions import TooFewPSMError
from alphadia.fdr.plotting import plot_fdr
from alphadia.fdr.utils import manage_torch_threads, train_test_split_indices
from alphadia.fragcomp.fragcomp import compete_for_fragments
from alphadia.utils import release_memory

if TYPE_CHECKING:
    import pandas as pd
    from alphadia_search_rs import DIAData as DiaDataRust

    from alphadia.fdr.classifiers import Classifier
    from alphadia.fdr.rust_classifier import RustMLPClassifier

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
_SCALER_CHUNK_ROWS = 500_000

# Cross-fitting keeps the rows of each of these groups in one fold. An elution group holds a target, its decoy and all
# their candidates, which share the peak group and are too similar to count as unseen for each other.
CROSS_FIT_GROUP_COLUMN = "elution_group_idx"
# Folds of the main search. More folds give each network more rows to fit on, but every fold costs one more fit.
CROSS_FIT_FOLDS = 5
# Folds of the calibration rounds. With one fold, one network is fit on `1 - SINGLE_FOLD_TEST_SIZE` of the PSMs and scores
# all of them.
CALIBRATION_CROSS_FIT_FOLDS = 1
SINGLE_FOLD_TEST_SIZE = 0.2


def _best_candidate_mask(
    x: np.ndarray, y: np.ndarray, groups: np.ndarray, random_state: int | None
) -> np.ndarray:
    """Whether a row has the lowest decoy logit of its group, from a logistic regression fit on all rows."""
    # Fit on all rows at once, the scaler holds a float64 copy of the features.
    scaler = StandardScaler()
    for start in range(0, len(x), _SCALER_CHUNK_ROWS):
        scaler.partial_fit(x[start : start + _SCALER_CHUNK_ROWS])
    x_scaled = scaler.transform(x)

    logistic_regression = LogisticRegression(
        max_iter=_BEST_CANDIDATE_MAX_ITER, random_state=random_state
    )
    logistic_regression.fit(x_scaled, y)
    decoy_logit = logistic_regression.decision_function(x_scaled)
    # The optimizer leaves a reference cycle that keeps the scaled features in memory.
    del x_scaled, logistic_regression
    release_memory()

    order = np.lexsort((decoy_logit, groups))
    is_first_of_group = np.ones(len(order), dtype=bool)
    is_first_of_group[1:] = groups[order][1:] != groups[order][:-1]
    mask = np.empty(len(order), dtype=bool)
    mask[order] = is_first_of_group
    return mask


def _is_collapsed(proba: np.ndarray) -> bool:
    """Whether the probabilities are near-constant, or too many PSMs share the best probability."""
    return (
        float(np.std(proba)) < _PROBA_COLLAPSE_STD_THRESHOLD
        or int(np.sum(proba == proba.min())) > _MAX_NUM_PSMS_AT_BEST_PROBA
    )


def _target_decoy_order(
    psm_df: pd.DataFrame, available_columns: list[str], decoy_mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The positions of the PSMs with all features, the targets ahead of the decoys, and whether each is a decoy."""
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

    row_order = np.concatenate([target_rows, decoy_rows])
    y = np.concatenate([np.zeros(n_target), np.ones(n_decoy)])
    return row_order, y


def _feature_matrix(
    psm_df: pd.DataFrame, available_columns: list[str], row_order: np.ndarray
) -> np.ndarray:
    """The features of the PSMs in `row_order`, of shape (n_samples, n_features).

    The rows are contiguous, as the classifiers need them. `DataFrame.to_numpy` returns contiguous columns, so every
    classifier would hold a second copy of the features: 21 GB for the 63 million candidates of a large search.
    """
    x = np.empty((len(row_order), len(available_columns)), dtype=np.float32)
    for i, column in enumerate(available_columns):
        x[:, i] = psm_df[column].to_numpy()[row_order]
    return x


def _assign_q_values(  # noqa: PLR0913 # too many arguments
    psm_df: pd.DataFrame,
    row_order: np.ndarray,
    proba: np.ndarray,
    y: np.ndarray,
    *,
    group_columns: list[str],
    fragment_provider: Callable[[pd.DataFrame], pd.DataFrame] | None,
    dia_data: DiaDataRust | None,
    fdr_heuristic: float,
    resolve_shared_signal: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
    max_qval: float | None = None,
) -> pd.DataFrame:
    """Compete the scored PSMs for fragments, keep the best PSM of each group and add the columns `proba` and `qval`.

    `proba` and `y` belong to the rows `row_order` of `psm_df`, which is not modified. `fragment_provider` returns the
    fragments of the PSMs that enter fragment competition, those below `fdr_heuristic`. Without it or without `dia_data`,
    there is no fragment competition. `resolve_shared_signal` takes its place if given: it gets the PSMs below
    `fdr_heuristic`, best first, and returns those with signal of their own. PSMs above `max_qval` are not returned.
    """
    # Only the key columns are sorted and grouped. A copy of all feature columns of every candidate can take more
    # memory than the classifier fit.
    ranked_df = psm_df[list(dict.fromkeys(["precursor_idx", *group_columns]))].take(
        row_order
    )
    ranked_df["_decoy"] = y
    ranked_df["proba"] = proba
    ranked_df["_row"] = row_order
    ranked_df = ranked_df.sort_values(
        ["proba", "precursor_idx"], ascending=True
    )  # last sort to break ties
    ranked_df = get_q_values(ranked_df, "proba", "_decoy")

    def with_all_columns(ranked_df: pd.DataFrame) -> pd.DataFrame:
        result_df = psm_df.take(ranked_df["_row"].to_numpy())
        for column in ("_decoy", "proba", "qval"):
            result_df[column] = ranked_df[column].to_numpy()
        return result_df

    has_all_columns = False
    stop_idx = ranked_df["qval"].searchsorted(fdr_heuristic, side="left")
    # If no PSM is below this q-value, there is nothing to identify and all PSMs stay.
    if resolve_shared_signal is not None and stop_idx > 0:
        ranked_df = resolve_shared_signal(with_all_columns(ranked_df.iloc[:stop_idx]))
        has_all_columns = True
    elif (
        resolve_shared_signal is None
        and dia_data is not None
        and fragment_provider is not None
    ):
        # use a FDR of 10% as starting point
        # if there are no PSMs with a FDR < 10% use all PSMs
        # make sure fragments are not reused
        competing_df = with_all_columns(ranked_df.iloc[: stop_idx or len(ranked_df)])
        ranked_df = compete_for_fragments(
            competing_df, fragment_provider(competing_df), dia_data
        )
        has_all_columns = True

    ranked_df = keep_best(ranked_df, group_columns=group_columns)
    ranked_df = get_q_values(ranked_df, "proba", "_decoy")
    if max_qval is not None:
        ranked_df = ranked_df[ranked_df["qval"] <= max_qval]
    return ranked_df if has_all_columns else with_all_columns(ranked_df)


@manage_torch_threads(max_threads=2)
def perform_fdr(  # noqa: PLR0913 # too many arguments
    classifier: Classifier,
    available_columns: list[str],
    psm_df: pd.DataFrame,
    decoy_mask: np.ndarray,
    *,
    competitive: bool = False,
    group_channels: bool = True,
    figure_path: str | None = None,
    df_fragments: pd.DataFrame | None = None,
    dia_data: DiaDataRust | None = None,
    fdr_heuristic: float = 0.1,
    random_state: int | None = None,
) -> pd.DataFrame:
    """Performs FDR calculation on a dataframe of target and decoy PSMs. `perform_cross_fit_fdr` is for the Rust backend.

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

    df_fragments : pd.DataFrame, default=None
        The fragment dataframe.

    dia_data : DiaDataRust, default=None
        The DIA data of the run. Without it, there is no fragment competition.

    fdr_heuristic : float, default=0.1
        The FDR heuristic to use for the initial selection of PSMs before fragment competition

    random_state : int, optional
        The random state for train-test split reproducibility.

    Returns
    -------
    psm_df : pd.DataFrame
        A dataframe of PSMs with q-values and probabilities.
        The columns `qval` and `proba` are added.

    """
    row_order, y = _target_decoy_order(psm_df, available_columns, decoy_mask)

    if random_state is not None:
        logger.info(f"Using random state {random_state} for FDR calculation")

    # The full table is reordered after the classifier is fit, so it is not held together with X.
    X = psm_df[available_columns].take(row_order).to_numpy()

    try:
        idxs_train, idxs_test = train_test_split_indices(
            len(X), test_size=0.2, random_state=random_state
        )
    except TooFewPSMError:
        logger.warning(
            "Too few PSMs for FDR classification, assigning qval=1.0 and proba=1.0 to all PSMs."
        )
        psm_df = psm_df.take(row_order)
        psm_df["qval"] = 1.0
        psm_df["proba"] = 1.0
        return psm_df

    y_train, y_test = y[idxs_train], y[idxs_test]
    classifier.fit(X[idxs_train], y_train)

    if competitive:
        group_columns = (
            ["elution_group_idx", "channel"]
            if group_channels
            else ["elution_group_idx"]
        )
    else:
        group_columns = ["precursor_idx"]

    predicted_proba = classifier.predict_proba(X)[:, 1]

    # A collapse is usually an unlucky set of start weights, so a new fit recovers it.
    n_reinit = 0
    while _is_collapsed(predicted_proba) and n_reinit < _MAX_FDR_CLASSIFIER_REINITS:
        n_reinit += 1
        logger.warning(
            f"FDR classifier collapsed ({np.unique(predicted_proba).size:,} unique "
            f"value(s) over {len(predicted_proba):,} PSMs, "
            f"{int(np.sum(predicted_proba == predicted_proba.min())):,} at the best "
            f"one); reinitializing from scratch and retrying "
            f"({n_reinit}/{_MAX_FDR_CLASSIFIER_REINITS})."
        )
        classifier.reset()
        classifier.fit(X[idxs_train], y_train)
        predicted_proba = classifier.predict_proba(X)[:, 1]
    del X

    if _is_collapsed(predicted_proba):
        logger.warning(
            "FDR classifier still collapsed after the retries; target/decoy "
            "separation failed and q-values may not filter PSMs."
        )

    psm_df = _assign_q_values(
        psm_df,
        row_order,
        predicted_proba,
        y,
        group_columns=group_columns,
        fragment_provider=None if df_fragments is None else lambda _: df_fragments,
        dia_data=dia_data,
        fdr_heuristic=fdr_heuristic,
    )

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


def perform_cross_fit_fdr(  # noqa: PLR0913 # too many arguments
    classifier: RustMLPClassifier,
    available_columns: list[str],
    psm_df: pd.DataFrame,
    *,
    n_folds: int,
    competitive: bool,
    train_on_best_candidate: bool = False,
    fragment_provider: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
    dia_data: DiaDataRust | None = None,
    resolve_shared_signal: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
    max_qval: float | None = None,
    figure_path: str | None = None,
    fdr_heuristic: float = 0.1,
    random_state: int | None = None,
) -> pd.DataFrame:
    """Performs FDR calculation of the Rust backend: every PSM is scored by a network that was not fit on it.

    A classifier scores the rows it was fit on in favour of their labels: a false target that was fit as a target
    scores better than a decoy that was fit as a decoy, so the decoys underestimate the false targets. Thus the elution
    groups are split into `n_folds` folds, and the PSMs of a fold are scored by a network fit on the other folds. With
    one fold, one network is fit on a random `1 - SINGLE_FOLD_TEST_SIZE` of the PSMs and scores all of them.

    `psm_df` is not modified: the PSMs are copied once, the targets ahead of the decoys.

    Parameters
    ----------
    classifier : RustMLPClassifier
        The networks of the folds. A classifier that was fit before is trained further.

    available_columns : list[str]
        The features of the classifier.

    psm_df : pd.DataFrame
        The PSMs, with the columns `decoy`, `precursor_idx` and `elution_group_idx`.

    n_folds : int
        The number of folds.

    competitive : bool
        Whether to keep only the best PSM of each elution group and channel, instead of each precursor.

    train_on_best_candidate : bool, default=False
        Fit only on the most target-like candidate of each precursor, as picked by a logistic regression on all PSMs.
        All PSMs are still scored.

    fragment_provider : Callable[[pd.DataFrame], pd.DataFrame], optional
        Returns the fragments of the PSMs that enter fragment competition, see `_assign_q_values`.

    dia_data : DiaDataRust, optional
        The DIA data of the run. Without it, there is no fragment competition.

    resolve_shared_signal : Callable[[pd.DataFrame], pd.DataFrame], optional
        Takes the place of the fragment competition, see `_assign_q_values`.

    max_qval : float, optional
        PSMs above this q-value are not returned. All PSMs if None.

    figure_path : str, optional
        The path to save the FDR plot to.

    fdr_heuristic : float, default=0.1
        The q-value up to which PSMs enter fragment competition.

    random_state : int, optional
        The random state of the logistic regression and of the split with one fold.

    Returns
    -------
    psm_df : pd.DataFrame
        The best PSMs with the columns `qval` and `proba`.

    """
    row_order, y = _target_decoy_order(
        psm_df, available_columns, psm_df["decoy"].to_numpy() == 1
    )
    fit_mask = np.ones(len(y), dtype=bool)
    if n_folds == 1:
        try:
            idxs_train, idxs_test = train_test_split_indices(
                len(y), test_size=SINGLE_FOLD_TEST_SIZE, random_state=random_state
            )
        except TooFewPSMError:
            logger.warning(
                "Too few PSMs for FDR classification, assigning qval=1.0 and proba=1.0 to all PSMs."
            )
            return psm_df.take(row_order).assign(qval=1.0, proba=1.0)
        # the rows to fit on come first, in the random order of the split
        order = np.concatenate([idxs_train, idxs_test])
        row_order, y = row_order[order], y[order]
        fit_mask[len(idxs_train) :] = False

    # The full table is reordered after the classifier is fit, so it is not held together with X.
    X = _feature_matrix(psm_df, available_columns, row_order)
    folds = fdr_cross_fit_folds(
        psm_df[CROSS_FIT_GROUP_COLUMN].to_numpy(dtype=np.int64)[row_order], n_folds
    )

    if train_on_best_candidate:
        # The other candidates of a precursor are mostly noise peaks whose target label is wrong.
        groups = psm_df[BEST_CANDIDATE_GROUP_COLUMN].to_numpy()[row_order]
        fit_mask &= _best_candidate_mask(X, y, groups, random_state)
    logger.info(
        f"fitting the FDR classifier in {n_folds} fold(s) on {fit_mask.sum():,} of {len(X):,} rows"
    )

    for n_retry in range(_MAX_FDR_CLASSIFIER_REINITS + 1):
        if n_retry > 0:
            classifier.reset()
        proba = classifier.cross_fit(X, y, folds, n_folds, fit_mask)
        if not any(_is_collapsed(proba[folds == fold]) for fold in range(n_folds)):
            break
        # A collapse is usually an unlucky set of start weights, so a new fit recovers it.
        logger.warning(
            f"FDR classifier collapsed in at least one fold (fit {n_retry + 1} of {_MAX_FDR_CLASSIFIER_REINITS + 1})."
        )
    else:
        logger.warning(
            "FDR classifier still collapsed after the retries; target/decoy "
            "separation failed and q-values may not filter PSMs."
        )
    del X

    psm_df = _assign_q_values(
        psm_df,
        row_order,
        proba,
        y,
        group_columns=["elution_group_idx", "channel"]
        if competitive
        else ["precursor_idx"],
        fragment_provider=fragment_provider,
        dia_data=dia_data,
        fdr_heuristic=fdr_heuristic,
        resolve_shared_signal=resolve_shared_signal,
        max_qval=max_qval,
    )

    if figure_path is not None:
        # with more folds, no PSM is scored by a network that was fit on it
        is_train = fit_mask if n_folds == 1 else np.ones(len(y), dtype=bool)
        is_test = ~fit_mask if n_folds == 1 else is_train
        plot_fdr(
            y[is_train],
            y[is_test],
            proba[is_train],
            proba[is_test],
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
