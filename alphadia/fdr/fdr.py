"""Module performing False Discovery Rate (FDR) control."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from alphadia.exceptions import TooFewPSMError
from alphadia.fdr.plotting import plot_fdr
from alphadia.fdr.utils import manage_torch_threads, train_test_split_indices
from alphadia.fragcomp.fragcomp import (
    DEFAULT_MASS_TOLERANCE_PPM,
    DEFAULT_RT_TOLERANCE_SECONDS,
    compete_for_fragments,
)
from alphadia.fragcomp.q1_distance import compete_for_fragments_by_q1_distance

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

# With cross-fitting, a target, its decoy and all their candidates are in the same fold.
CROSS_FIT_GROUP_COLUMN = "elution_group_idx"

# Fits of a cross-fitted classifier or an ensemble that run at the same time, see `_run_fits`.
# Threads of one fit: the classifier limits itself to 2, it does not scale above.
_THREADS_PER_FIT = 2
# Memory of one fit per value of its training table (rows x inputs). Measured on a first pass with 1.72 M training
# rows and 175 float32 inputs: 8 fits at the same time took 31.2 GB more than one after the other (peak memory of the
# job 82.7 against 51.5 GB), 4.5 GB or 14.8 bytes per value for each further fit, its Python process included.
_BYTES_PER_VALUE_OF_A_FIT = 16
# Share of the memory still free that parallel fits may take together.
_MEMORY_SHARE_FOR_FITS = 0.8
# Where the control groups (cgroup v2) of the machine are mounted.
_CGROUP_ROOT = "/sys/fs/cgroup"
# Seeds of the classifier copies are drawn below this.
_MAX_SEED = 2**31 - 1

# Peak widths and fragment mass errors needed to measure a fragment competition tolerance on the raw file. The first
# calibration rounds have fewer and use the fixed tolerances.
_MIN_VALUES_FOR_COMPETITION_TOLERANCE = 200
# PSMs up to this q-value give the fragment mass errors that the fragment m/z tolerance is measured on.
_COMPETITION_TOLERANCE_MAX_QVAL = 0.01
# The fragment m/z tolerance is this factor times the robust standard deviation (IQR / 1.349) of the mass errors.
_COMPETITION_MASS_TOLERANCE_FACTOR = 2.5


@dataclass(frozen=True)
class FragmentCompetitionSettings:
    """How close two candidates need to be to compete for fragments.

    Attributes
    ----------
    rt_tolerance
        Retention time tolerance in seconds, or "fwhm" for one elution peak FWHM of the raw file: the median of the
        `fwhm_rt` of the competing PSMs. Two precursors closer than one peak width are not resolved in time.
    q1_distance
        None lets the PSMs of one isolation window compete. A value lets PSMs compete whose precursor m/z differ by
        at most this many Th, for raw data whose isolation windows overlap (Sciex ZT Scan). The fragment m/z
        tolerance is then also measured on the raw file.
    """

    rt_tolerance: float | Literal["fwhm"] = DEFAULT_RT_TOLERANCE_SECONDS
    q1_distance: float | None = None


def _robust_std(values: np.ndarray) -> float:
    """Standard deviation estimated from the interquartile range, which the tails of a distribution do not move."""
    q25, q75 = np.percentile(values, [25, 75])
    return float((q75 - q25) / 1.349)


def _measured_competition_tolerances(
    psm_df: pd.DataFrame, df_fragments: pd.DataFrame
) -> tuple[float | None, float | None]:
    """Measure the retention time and the fragment m/z tolerance of fragment competition on the competing PSMs.

    Returns
    -------
    rt_tolerance, mass_tolerance : float | None
        One elution peak FWHM in seconds, the median over the PSMs with a measured width, and
        `_COMPETITION_MASS_TOLERANCE_FACTOR` times the robust standard deviation of the fragment mass errors of the
        targets up to `_COMPETITION_TOLERANCE_MAX_QVAL`, in ppm. None for a tolerance with too few values to measure
        it on.
    """
    rt_tolerance = None
    if "fwhm_rt" in psm_df.columns:
        widths = psm_df["fwhm_rt"].to_numpy(dtype=np.float64)
        widths = widths[np.isfinite(widths) & (widths > 0)]
        if len(widths) >= _MIN_VALUES_FOR_COMPETITION_TOLERANCE:
            rt_tolerance = float(np.median(widths))

    mass_tolerance = None
    if "mass_error" in df_fragments.columns:
        confident_df = psm_df[
            (psm_df["qval"].to_numpy() <= _COMPETITION_TOLERANCE_MAX_QVAL)
            & (psm_df["_decoy"].to_numpy() == 0)
        ]
        confident = set(
            zip(
                confident_df["precursor_idx"].to_numpy(),
                confident_df["rank"].to_numpy(),
                strict=True,
            )
        )
        is_confident = np.fromiter(
            (
                key in confident
                for key in zip(
                    df_fragments["precursor_idx"].to_numpy(),
                    df_fragments["rank"].to_numpy(),
                    strict=True,
                )
            ),
            dtype=bool,
            count=len(df_fragments),
        )
        mass_errors = df_fragments["mass_error"].to_numpy()[is_confident]
        mass_errors = mass_errors[np.isfinite(mass_errors) & (mass_errors != 0)]
        if len(mass_errors) >= _MIN_VALUES_FOR_COMPETITION_TOLERANCE:
            mass_tolerance = _COMPETITION_MASS_TOLERANCE_FACTOR * _robust_std(
                mass_errors
            )
    return rt_tolerance, mass_tolerance


def _compete_for_fragments(
    psm_df: pd.DataFrame,
    df_fragments: pd.DataFrame,
    dia_cycle: np.ndarray,
    settings: FragmentCompetitionSettings,
) -> pd.DataFrame:
    """Run fragment competition with the tolerances of `settings`, measuring those that are taken from the raw file.

    Until the PSMs give enough values to measure a tolerance, the fixed tolerances apply. In `q1_distance` mode the
    PSMs of one isolation window then compete, as without it.
    """
    measured_rt_tolerance, measured_mass_tolerance = _measured_competition_tolerances(
        psm_df, df_fragments
    )
    rt_tolerance = settings.rt_tolerance
    if rt_tolerance == "fwhm":
        rt_tolerance = measured_rt_tolerance
    n_before = len(psm_df)

    if settings.q1_distance is None:
        if rt_tolerance is None:
            rt_tolerance = DEFAULT_RT_TOLERANCE_SECONDS
        psm_df = compete_for_fragments(
            psm_df, df_fragments, dia_cycle, rt_tol_seconds=rt_tolerance
        )
        logger.info(
            f"fragment competition within an isolation window, {rt_tolerance:.2f} s and "
            f"{DEFAULT_MASS_TOLERANCE_PPM:.1f} ppm: {len(psm_df):,} of {n_before:,} PSMs kept"
        )
        return psm_df

    if rt_tolerance is None or measured_mass_tolerance is None:
        psm_df = compete_for_fragments(psm_df, df_fragments, dia_cycle)
        logger.info(
            f"fragment competition: too few PSMs to measure its tolerances, within an isolation window, "
            f"{DEFAULT_RT_TOLERANCE_SECONDS:.2f} s and {DEFAULT_MASS_TOLERANCE_PPM:.1f} ppm: "
            f"{len(psm_df):,} of {n_before:,} PSMs kept"
        )
        return psm_df

    psm_df = compete_for_fragments_by_q1_distance(
        psm_df,
        df_fragments,
        settings.q1_distance,
        rt_tolerance,
        measured_mass_tolerance,
    )
    logger.info(
        f"fragment competition within {settings.q1_distance:.2f} Th precursor m/z, {rt_tolerance:.2f} s and "
        f"{measured_mass_tolerance:.1f} ppm: {len(psm_df):,} of {n_before:,} PSMs kept"
    )
    return psm_df


def _cross_fit_folds(
    groups: np.ndarray, n_folds: int, random_state: int | None
) -> np.ndarray:
    """Assign every row to one of `n_folds` folds by a hash of its group, so that a group is never split."""
    seed = np.uint64(0 if random_state is None else random_state)
    hashed = (groups.astype(np.uint64) + seed) * np.uint64(0x9E3779B97F4A7C15)
    return ((hashed >> np.uint64(40)) % np.uint64(n_folds)).astype(np.int64)


def _cross_fit_tasks(
    x: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    best_candidate_groups: np.ndarray | None,
    random_state: int | None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return per fold the rows a classifier is trained on (the other folds) and the rows it scores (the fold).

    With `best_candidate_groups`, the training rows are the best candidate of each of these groups within the
    training folds, see `_best_candidate_positions`.
    """
    tasks = []
    for fold in np.unique(folds):
        idxs_fit = np.flatnonzero(folds != fold)
        if best_candidate_groups is not None:
            idxs_fit = idxs_fit[
                _best_candidate_positions(
                    x[idxs_fit],
                    y[idxs_fit],
                    best_candidate_groups[idxs_fit],
                    random_state,
                )
            ]
        idxs_score = np.flatnonzero(folds == fold)
        logger.info(
            f"cross-fitting: fold {fold} trains on {len(idxs_fit):,} rows, scores {len(idxs_score):,}"
        )
        tasks.append((idxs_fit, idxs_score))
    return tasks


def _fit_and_score(  # noqa: PLR0913 # too many arguments
    classifier: Classifier,
    x: np.ndarray,
    y: np.ndarray,
    idxs_fit: np.ndarray,
    idxs_score: np.ndarray,
    seed: int,
    feature_transform: tuple | None = None,
    thread_limit: int | None = None,
) -> np.ndarray:
    """Return the decoy probability of the rows `idxs_score` from a copy of `classifier` trained on `idxs_fit`.

    The copy starts from new weights and takes all its random numbers from `seed`, so the result does not depend on
    what was fitted before it or next to it. `classifier` itself is not changed. `feature_transform` holds the
    transform already fitted on the rows `idxs_fit`, see `_run_fits`. `thread_limit` is given in a worker process that
    shares the CPUs with other fits.
    """
    if thread_limit is not None:
        import torch  # noqa: PLC0415 # only needed in a worker process

        from alphadia.fdr import classifiers  # noqa: PLC0415

        torch.set_num_threads(thread_limit)
        classifiers.set_quantile_transform_threads(thread_limit)
    member = deepcopy(classifier)
    member.reset()
    member.reseed(seed)
    if feature_transform is not None:
        member.use_feature_transform(feature_transform[0])
    member.fit(x[idxs_fit], y[idxs_fit])
    return member.predict_proba(x[idxs_score])[:, 1].astype(np.float64)


def _memory_headroom_bytes() -> float:
    """Memory this process may still take: what is free, and no more than the control groups it is in allow.

    A cluster job runs in a control group with a memory limit (cgroup v2: `memory.max` of the group named in
    /proc/self/cgroup or of one of its parents). The memory free on the node says nothing about that limit.
    What the group holds as file cache that is not in use (`inactive_file`: the raw file and the library just read)
    is given back by the kernel when needed, so it does not count as taken.
    """
    import psutil  # noqa: PLC0415

    headroom = float(psutil.virtual_memory().available)
    try:
        with open("/proc/self/cgroup") as f:
            own = next(line for line in f if line.startswith("0::")).split("::", 1)[1]
    except (OSError, StopIteration):
        return headroom
    root = _CGROUP_ROOT
    node = os.path.normpath(os.path.join(root, own.strip().lstrip("/")))
    while node.startswith(root):
        try:
            with open(os.path.join(node, "memory.max")) as f:
                limit = f.read().strip()
            with open(os.path.join(node, "memory.current")) as f:
                usage = float(f.read().strip())
            try:
                with open(os.path.join(node, "memory.stat")) as f:
                    stat = dict(line.split()[:2] for line in f if line.strip())
                usage -= float(stat.get("inactive_file", 0))
            except (OSError, ValueError):
                pass
            if limit.isdigit():
                headroom = min(headroom, float(limit) - usage)
        except (OSError, ValueError):
            pass
        if node == root:
            break
        node = os.path.dirname(node)
    return headroom


def _n_fit_workers(
    fit_workers: int, tasks: list[tuple[np.ndarray, np.ndarray]], n_features: int
) -> int:
    """Number of fits to run at the same time: as asked, but no more than there are fits or than memory allows."""
    if fit_workers <= 1 or len(tasks) <= 1:
        return 1
    largest_fit = max(len(idxs_fit) for idxs_fit, _ in tasks)
    bytes_per_fit = largest_fit * n_features * _BYTES_PER_VALUE_OF_A_FIT
    by_memory = int(_MEMORY_SHARE_FOR_FITS * _memory_headroom_bytes() / bytes_per_fit)
    return max(1, min(fit_workers, len(tasks), by_memory))


def _run_fits(  # noqa: PLR0913 # too many arguments
    classifier: Classifier,
    x: np.ndarray,
    y: np.ndarray,
    tasks: list[tuple[np.ndarray, np.ndarray]],
    seeds: np.ndarray,
    fit_workers: int,
) -> list[np.ndarray]:
    """Run `_fit_and_score` for every task (training rows, scored rows), several at the same time if allowed.

    The fits of a cross-fitted classifier and of an ensemble are independent of each other, and one fit uses two
    threads (it does not scale above), so on a job with 16 CPUs they ran one after the other on an eighth of it.
    Every fit has its own seed, so the result is the same for any number of workers.

    The feature transform of a classifier depends only on its training rows. The members of an ensemble share them,
    so the transform is fitted once per set of training rows, here with all threads, and handed to the fits.
    """
    transforms: dict[int, tuple] = {}
    for idxs_fit, _ in tasks:
        if id(idxs_fit) not in transforms:
            transforms[id(idxs_fit)] = (classifier.fit_feature_transform(x[idxs_fit]),)
    n_workers = _n_fit_workers(fit_workers, tasks, x.shape[1])
    if n_workers == 1:
        return [
            _fit_and_score(
                classifier, x, y, idxs_fit, idxs_score, int(seed), transforms[id(idxs_fit)]
            )
            for (idxs_fit, idxs_score), seed in zip(tasks, seeds, strict=True)
        ]
    logger.info(
        f"fitting {len(tasks)} classifiers in {n_workers} processes of {_THREADS_PER_FIT} threads"
    )
    from joblib import Parallel, delayed  # noqa: PLC0415

    return Parallel(n_jobs=n_workers, backend="loky")(
        delayed(_fit_and_score)(
            classifier,
            x,
            y,
            idxs_fit,
            idxs_score,
            int(seed),
            transforms[id(idxs_fit)],
            _THREADS_PER_FIT,
        )
        for (idxs_fit, idxs_score), seed in zip(tasks, seeds, strict=True)
    )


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
    dia_cycle: np.ndarray | None = None,
    train_on_best_candidate: bool = False,
    fdr_heuristic: float = 0.1,
    random_state: int | None = None,
    fragment_competition: FragmentCompetitionSettings | None = None,
    cross_fit_folds: int = 0,
    ensemble_size: int = 1,
    fit_workers: int = 1,
    classifier_table_path: str | None = None,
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

    dia_cycle : np.ndarray, default=None
        The DIA cycle. Required if df_fragments is provided.

    train_on_best_candidate : bool, default=False
        Train the classifier only on the most target-like candidate of each precursor, as picked by a logistic
        regression on all training rows. All rows are still scored.

    fdr_heuristic : float, default=0.1
        The FDR heuristic to use for the initial selection of PSMs before fragment competition

    random_state : int, optional
        The random state for train-test split reproducibility.

    fragment_competition : FragmentCompetitionSettings, optional
        How close two PSMs need to be to compete for fragments. Defaults to the PSMs of one isolation window within
        `DEFAULT_RT_TOLERANCE_SECONDS`.

    cross_fit_folds : int, default=0
        With 2 or more, every PSM is scored by a classifier that was not trained on it: the elution groups are split
        into this many folds, and each fold is scored by a copy of `classifier` trained on the other folds.
        `classifier` itself is then not trained. Otherwise `classifier` is trained on 80% of the PSMs and scores all
        of them, so it scores most PSMs with the labels it has seen for them.

    ensemble_size : int, default=1
        With 2 or more, the decoy probability of a PSM is the mean over this many classifiers that differ only in
        their random start weights and train-validation split. `classifier` is the first of them; the others are
        discarded after scoring. Takes the fit-to-fit spread out of the score, which matters when a file holds few
        true matches.

    fit_workers : int, default=1
        How many of the classifier copies of a cross-fit or an ensemble are fitted at the same time, each in its own
        process with two threads. Limited by the number of copies and by the memory that is free. Every copy has its
        own seed, so the probabilities do not depend on this number.

    classifier_table_path : str, optional
        If given, all scored PSMs are written there as parquet with the classifier inputs, the decoy label `_decoy`
        and the probability, before any competition. For diagnostics; every call overwrites the file.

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

    y_train, y_test = y[idxs_train], y[idxs_test]
    # seeds of the classifier copies of a cross-fit or an ensemble; a retry after a collapsed fit draws new ones
    seed_rng = np.random.default_rng(random_state)
    # The other candidates of a precursor are mostly noise peaks whose target label is wrong.
    idxs_fit = idxs_train
    if train_on_best_candidate:
        idxs_fit = idxs_train[
            _best_candidate_positions(
                X[idxs_train],
                y_train,
                psm_df[BEST_CANDIDATE_GROUP_COLUMN].to_numpy()[idxs_train],
                random_state,
            )
        ]
        logger.info(
            f"training on the best candidate of each precursor: {len(idxs_fit):,} of {len(idxs_train):,} rows"
        )
    if cross_fit_folds >= 2:  # noqa: PLR2004
        folds = _cross_fit_folds(
            psm_df[CROSS_FIT_GROUP_COLUMN].to_numpy(), cross_fit_folds, random_state
        )
        best_candidate_groups = (
            psm_df[BEST_CANDIDATE_GROUP_COLUMN].to_numpy()
            if train_on_best_candidate
            else None
        )

        # every member of the ensemble fits every fold from its own seed
        cross_fit_tasks = _cross_fit_tasks(
            X, y, folds, best_candidate_groups, random_state
        ) * max(ensemble_size, 1)

        def fit_and_score() -> np.ndarray:
            seeds = seed_rng.integers(0, _MAX_SEED, size=len(cross_fit_tasks))
            proba = np.zeros(len(X), dtype=np.float64)
            for (_, idxs_score), fold_proba in zip(
                cross_fit_tasks,
                _run_fits(classifier, X, y, cross_fit_tasks, seeds, fit_workers),
                strict=True,
            ):
                proba[idxs_score] += fold_proba
            return proba / max(ensemble_size, 1)
    else:

        def fit_and_score() -> np.ndarray:
            classifier.fit(X[idxs_fit], y[idxs_fit])
            proba = classifier.predict_proba(X)[:, 1].astype(np.float64)
            if ensemble_size > 1:
                # the further members: copies of the classifier, each fitted from its own seed
                tasks = [(idxs_fit, np.arange(len(X)))] * (ensemble_size - 1)
                seeds = seed_rng.integers(0, _MAX_SEED, size=len(tasks))
                for member_proba in _run_fits(
                    classifier, X, y, tasks, seeds, fit_workers
                ):
                    proba += member_proba
                logger.info(f"decoy probability: mean of {ensemble_size} classifiers")
            return proba / max(ensemble_size, 1)

    psm_df["_decoy"] = y

    if competitive:
        group_columns = (
            ["elution_group_idx", "channel"]
            if group_channels
            else ["elution_group_idx"]
        )
    else:
        group_columns = ["precursor_idx"]

    predicted_proba = fit_and_score()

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
        predicted_proba = fit_and_score()
    del X

    if _is_collapsed(predicted_proba):
        logger.warning(
            "FDR classifier still collapsed after the retries; target/decoy "
            "separation failed and q-values may not filter PSMs."
        )

    psm_df["proba"] = predicted_proba
    if classifier_table_path is not None:
        # every candidate as the classifier saw it: its inputs, its label and its decoy probability, before the
        # target-decoy and the fragment competition remove any
        psm_df.to_parquet(classifier_table_path, index=False)
        logger.info(f"classifier table written to {classifier_table_path}")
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
            psm_df = _compete_for_fragments(
                psm_df.iloc[:start_idx],
                df_fragments,
                dia_cycle,
                fragment_competition or FragmentCompetitionSettings(),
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
