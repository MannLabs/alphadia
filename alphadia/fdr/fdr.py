"""Module performing False Discovery Rate (FDR) control."""

from __future__ import annotations

import copy
import logging
from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from alphadia.exceptions import TooFewPSMError
from alphadia.fdr import riding
from alphadia.fdr.classifiers import CrossFitClassifier
from alphadia.fdr.plotting import plot_fdr
from alphadia.fdr.utils import manage_torch_threads, train_test_split_indices
from alphadia.fragcomp.fragcomp import compete_for_fragments

if TYPE_CHECKING:
    import pandas as pd

    from alphadia.fdr.classifiers import Classifier

max_dia_cycle_shape = 2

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


def _best_candidate_positions(
    x: np.ndarray, y: np.ndarray, groups: np.ndarray, random_state: int | None
) -> np.ndarray:
    """Sorted positions of each group's row with the lowest decoy logit of a logistic regression fit on all rows."""
    logistic_regression = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=_BEST_CANDIDATE_MAX_ITER, random_state=random_state
        ),
    )
    logistic_regression.fit(x, y)
    decoy_logit = logistic_regression.decision_function(x)
    order = np.lexsort((decoy_logit, groups))
    is_first_of_group = np.ones(len(order), dtype=bool)
    is_first_of_group[1:] = groups[order][1:] != groups[order][:-1]
    return np.sort(order[is_first_of_group])


def _is_collapsed(proba: np.ndarray) -> bool:
    """Whether the probabilities are near-constant, or too many PSMs share the best probability."""
    return (
        float(np.std(proba)) < _PROBA_COLLAPSE_STD_THRESHOLD
        or int(np.sum(proba == proba.min())) > _MAX_NUM_PSMS_AT_BEST_PROBA
    )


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
    df_fragments: pd.DataFrame | None = None,
    fragment_provider: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
    riding_provider: Callable[[pd.DataFrame, Callable], tuple] | None = None,
    ms2_tolerance_ppm: float | None = None,
    dia_cycle: np.ndarray | None = None,
    train_on_best_candidate: bool = False,
    fdr_heuristic: float = 0.1,
    random_state: int | None = None,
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

    df_fragments : pd.DataFrame, default=None
        The fragment dataframe.

    fragment_provider : Callable[[pd.DataFrame], pd.DataFrame], default=None
        Returns the fragment dataframe of the PSMs it is given. Used instead of
        `df_fragments` when the fragments are only quantified on demand; it is called
        with the PSMs that enter fragment competition.

    riding_provider : Callable[[pd.DataFrame, Callable], tuple], default=None
        Returns, in the row order of the PSMs it is given, their top library fragments as (rows, fragments) arrays of
        library m/z, library intensity, observed intensity and correlation (see `riding.find_riding`). Its second
        argument maps the library m/z array to the rows whose fragments have to be quantified; the others carry no
        signal. If given, PSMs whose fragment evidence a better co-eluting PSM of their own class explains are removed
        before the classifier is fitted; which PSM is better, and which are confident enough to explain others, comes
        from a fit of the classifier on a sample of the rows.

    ms2_tolerance_ppm : float, default=None
        The calibrated MS2 tolerance, from which the fragment sharing tolerance of the riding removal is derived.

    dia_cycle : np.ndarray, default=None
        The DIA cycle. Required if df_fragments is provided.

    train_on_best_candidate : bool, default=False
        Train the classifier only on the most target-like candidate of each precursor, as picked by a logistic
        regression on all training rows. All rows are still scored.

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

    psm_df = psm_df.take(np.concatenate([target_rows, decoy_rows]))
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

    psm_df["_decoy"] = y

    if competitive:
        group_columns = (
            ["elution_group_idx", "channel"]
            if group_channels
            else ["elution_group_idx"]
        )
    else:
        group_columns = ["precursor_idx"]

    groups = (
        psm_df[BEST_CANDIDATE_GROUP_COLUMN].to_numpy()
        if train_on_best_candidate
        else None
    )
    remove_riding = (
        riding_provider is not None
        and ms2_tolerance_ppm is not None
        and dia_cycle is not None
        and dia_cycle.shape[2] == 1
    )
    if remove_riding:
        # the removal only needs a ranking of the candidates: a fit on a sample of the rows ranks them alike
        keep = _without_riding(
            psm_df,
            _prescore_proba(classifier, X, y, random_state, groups),
            group_columns,
            riding_provider,
            dia_cycle,
            ms2_tolerance_ppm,
        )
        if keep is not None:
            psm_df, X, y = psm_df.iloc[keep], X[keep], y[keep]
            groups = None if groups is None else groups[keep]
            idxs_train, idxs_test = train_test_split_indices(
                len(X), test_size=0.2, random_state=random_state
            )

    y_train, y_test = y[idxs_train], y[idxs_test]
    # Cross-fitting already scores every row with a network that did not see it, so a held-out
    # share would only take rows away from every fold's fit.
    if isinstance(classifier, CrossFitClassifier):
        idxs_train = np.arange(len(X))
        y_train = y
    idxs_fit = _fit_rows(X, y, idxs_train, groups, random_state)
    if groups is not None:
        logger.info(
            f"training on the best candidate of each precursor: {len(idxs_fit):,} of {len(idxs_train):,} rows"
        )
    predicted_proba = _fit_predict(classifier, X, y, idxs_fit)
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

    if dia_cycle is not None and dia_cycle.shape[2] <= max_dia_cycle_shape:
        # use a FDR of 10% as starting point
        # if there are no PSMs with a FDR < 10% use all PSMs
        start_idx = psm_df["qval"].searchsorted(fdr_heuristic, side="left")
        if start_idx == 0:
            start_idx = len(psm_df)

        if df_fragments is None and fragment_provider is not None:
            df_fragments = fragment_provider(psm_df.iloc[:start_idx])

        # make sure fragments are not reused
        if df_fragments is not None:
            if dia_cycle is None:
                raise ValueError(
                    "dia_cycle must be provided if df_fragments is provided"
                )
            psm_df = compete_for_fragments(
                psm_df.iloc[:start_idx], df_fragments, dia_cycle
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


def _fit_rows(
    X: np.ndarray,  # noqa: N803
    y: np.ndarray,
    idxs_train: np.ndarray,
    groups: np.ndarray | None,
    random_state: int | None,
) -> np.ndarray:
    """The rows of `idxs_train` to fit on: with `groups` (per row of X), the best candidate of each group among them."""
    if groups is None:
        return idxs_train
    # The other candidates of a precursor are mostly noise peaks whose target label is wrong.
    return idxs_train[
        _best_candidate_positions(
            X[idxs_train], y[idxs_train], groups[idxs_train], random_state
        )
    ]


def _fit_predict(
    classifier: Classifier,
    X: np.ndarray,  # noqa: N803
    y: np.ndarray,
    idxs_fit: np.ndarray,
) -> np.ndarray:
    """Fit `classifier` on `idxs_fit` and predict all rows; a collapsed fit is repeated from new start weights."""
    classifier.fit(X[idxs_fit], y[idxs_fit])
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
        classifier.fit(X[idxs_fit], y[idxs_fit])
        predicted_proba = classifier.predict_proba(X)[:, 1]
    return predicted_proba


def _prescore_proba(
    classifier: Classifier,
    X: np.ndarray,  # noqa: N803
    y: np.ndarray,
    random_state: int | None,
    groups: np.ndarray | None = None,
) -> np.ndarray:
    """P(decoy) of every row from one fit of a copy of `classifier` on at most riding.PRESCORE_ROWS rows.

    With `groups` (per row of X), the fit trains on the best candidate of each group among the sampled rows.
    """
    rows = np.arange(len(X))
    if len(X) > riding.PRESCORE_ROWS:
        rng = np.random.default_rng(random_state)
        rows = np.sort(rng.choice(len(X), riding.PRESCORE_ROWS, replace=False))
    return _fit_predict(
        copy.deepcopy(classifier),
        X,
        y,
        _fit_rows(X, y, rows, groups, random_state),
    )


def _without_riding(  # noqa: PLR0913 # the fragment source, the cycle and the tolerance come from the caller
    psm_df: pd.DataFrame,
    predicted_proba: np.ndarray,
    group_columns: list[str],
    riding_provider: Callable[[pd.DataFrame, Callable], tuple],
    dia_cycle: np.ndarray,
    ms2_tolerance_ppm: float,
) -> np.ndarray | None:
    """Positions of `psm_df` to keep after removing the PSMs that ride on a better co-eluting PSM.

    Unless riding.CLASS_BLIND, a PSM is only explained by partners of its own class: a class-blind rule removes more
    decoys than false targets and so inflates the identifications. Returns None if nothing is removed or the columns
    needed are missing.
    """
    columns = list(dict.fromkeys([*riding.REQUIRED_COLUMNS, *group_columns]))
    missing = [c for c in columns if c not in psm_df.columns]
    if missing:
        logger.warning(f"riding PSMs not removed: missing columns {missing}")
        return None

    rows = psm_df[columns].reset_index(drop=True)
    rows["proba"] = predicted_proba
    rows["_decoy"] = psm_df["_decoy"].to_numpy()
    rows["_row"] = np.arange(len(rows))

    competed = get_q_values(
        keep_best(rows, group_columns=group_columns), "proba", "_decoy"
    )
    confident = competed[
        (competed["_decoy"] == 0) & (competed["qval"] <= riding.WINNER_QVAL)
    ]
    if len(confident) == 0:
        return None
    partner = np.zeros(len(rows), dtype=bool)
    best = competed["_row"].to_numpy()
    partner[best[competed["proba"].to_numpy() <= confident["proba"].max()]] = True

    loser = np.ones(len(rows), dtype=bool)
    if riding.LOSER_POOLED_QVAL is not None:
        pooled = get_q_values(rows, "proba", "_decoy")
        loser[pooled["_row"].to_numpy()] = (
            pooled["qval"].to_numpy() <= riding.LOSER_POOLED_QVAL
        )
    needed = np.flatnonzero(loser | partner)
    # without a loser bound every row is needed: no copy of the PSMs (all their columns) for the provider
    every_row = len(needed) == len(rows)
    needed_rows = rows if every_row else rows.iloc[needed].reset_index(drop=True)

    def to_quantify(mz: np.ndarray) -> np.ndarray:
        # a row no partner shares a library fragment with keeps a riding share of 0, whatever its signal
        can = riding.can_ride(
            needed_rows, mz, partner[needed], dia_cycle, ms2_tolerance_ppm
        )
        quantify = (can & loser[needed]) | partner[needed]
        logger.info(
            f"riding fragments quantified for {int(quantify.sum()):,} of {len(rows):,} PSMs"
        )
        return quantify

    fragments = riding_provider(
        psm_df if every_row else psm_df.iloc[needed], to_quantify
    )
    riding_share, own_support = riding.find_riding(
        needed_rows,
        fragments,
        partner[needed],
        dia_cycle,
        ms2_tolerance_ppm,
    )
    removed = np.zeros(len(rows), dtype=bool)
    removed[needed] = (
        (riding_share >= riding.MIN_RIDING)
        & (own_support <= riding.MAX_OWN_SUPPORT)
        & loser[needed]
    )
    is_decoy = rows["_decoy"].to_numpy() == 1
    logger.info(
        f"removed {int((removed & ~is_decoy).sum()):,} target and {int((removed & is_decoy).sum()):,} decoy PSMs "
        f"riding on {int(partner.sum()):,} co-eluting partners"
    )
    if not removed.any():
        return None
    return np.flatnonzero(~removed)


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
