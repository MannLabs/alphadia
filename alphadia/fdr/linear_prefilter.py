"""Linear prefilter of the FDR step: a semi-supervised linear model removes the clearly false PSMs before the classifier.

The prefilter has four stages. Each stage has a fixed contract, and each failure leads to the same safe result: no
prefilter. The prefilter can make the FDR step faster, but it must never make the FDR step fail.

1. `sanitize_features`: replaces non-finite values. Output: finite features.
2. `scale_features`: centers and scales each feature in the precision of the input, then maps it to a standard normal
   score through its quantiles (or clips the robust z-score for small inputs). Output: finite float32 features of
   order 1. For float64 input, the centering keeps the spread of a feature with a large offset in the float32 cast. The Rust discriminant computes its
   class statistics from raw sums of squares, and features of order 1 keep the cancellation error small.
3. `linear_decoy_score`: fits the semi-supervised linear discriminant (Rust) and scores all rows. Output: finite
   scores, or None if the fit is not possible.
4. `select_rows`: selects the rows that go to the classifier.

Invariants of `select_rows` when it returns a mask:
- The kept rows are exactly the rows with a score at or below one threshold. The threshold is the same for targets
  and decoys, so the target-decoy competition of the kept rows stays valid; tied rows are kept or removed together.
- At least `min_keep_fraction` of the rows and at least `min_kept_rows` rows are kept.
- The kept rows contain targets and decoys.
- The score ranks the targets before the decoys: the one-sided rank-sum (Mann-Whitney) z-score is at least
  `min_rank_z`. A score without ranking signal would remove true PSMs at random.

What the invariants do not give: a bound on the true PSMs that are removed. Under the linear score, false targets
score better than decoys, so a target-decoy count cannot estimate the removed true PSMs (on real data it overestimates
the true PSMs by a factor of 2 to 100). The recall must be measured against the classifier result. On HeLa data,
the 50 % cut of the calibration rounds keeps 98-99 % of the precursors that the classifier finds at 1 % FDR, and
70-92 % in the first warm-up rounds with fewer than 400 identifications (doc 29).
"""

import logging
from dataclasses import dataclass

import numpy as np
from alphadia_search_rs import (
    fdr_linear_fit,
    fdr_linear_score,
    fdr_quantile_fit,
    fdr_quantile_transform,
)

from alphadia.fdr.classifiers import _MIN_ROWS_FOR_QUANTILE_TRANSFORM, _N_QUANTILES

logger = logging.getLogger()

# The Rust discriminant needs at least two rows of each class to compute a class covariance.
_MIN_FIT_ROWS_PER_CLASS = 2

# Robust z-scores are clipped to this absolute value, so that one extreme row cannot dominate the class statistics.
# The quantile-normal transform has a similar bound (about 3.3 for 1001 quantiles).
_ROBUST_Z_CLIP = 10.0

# Ratio of the interquartile range to the standard deviation of a normal distribution.
_IQR_TO_STD = 1.349

# The median and the interquartile range of a feature come from at most this number of random fit rows. They only
# center and scale the features, so their sampling error does not change the quantile transform.
_MAX_SCALE_ROWS = 100_000


@dataclass(frozen=True)
class LinearPrefilterConfig:
    """Settings of the linear prefilter.

    Attributes
    ----------
    max_qval : float
        Keep the rows up to this row-level q-value of the linear score.
    min_keep_fraction : float
        Keep at least this share of the rows. When the true PSMs are a small share, the q-value of the linear model
        is only below `max_qval` at the very top, and a cut by q-value alone removes many true PSMs.
    min_kept_rows : int
        Do not filter if fewer rows remain. The classifier needs enough rows to train.
    min_rank_z : float
        Do not filter if the rank-sum z-score of the decoys against the targets is lower: the score has no reliable
        ranking signal. Under no signal, the z-score is standard normal, so 5 gives a false pass rate below 1e-6.
    n_iterations : int
        Number of refits on the decoys and the confident targets of the previous fit (as in Percolator).
    confident_qval : float
        A refit uses the targets up to this row-level q-value as the positive class.
    min_confident_targets : int
        A refit needs this number of confident targets. With fewer, the previous fit is kept.
    ridge : float
        Ridge term added to the within-class covariance of the standardized features. It makes the covariance
        positive definite for constant and collinear features.

    """

    max_qval: float = 0.9
    min_keep_fraction: float = 0.5
    min_kept_rows: int = 1000
    min_rank_z: float = 5.0
    n_iterations: int = 2
    confident_qval: float = 0.05
    min_confident_targets: int = 50
    ridge: float = 1e-3

    def __post_init__(self) -> None:
        """Reject settings outside their valid range."""
        if not 0.0 < self.max_qval <= 1.0:
            raise ValueError(f"max_qval must be in (0, 1], got {self.max_qval}")
        if not 0.0 <= self.min_keep_fraction <= 1.0:
            raise ValueError(
                f"min_keep_fraction must be in [0, 1], got {self.min_keep_fraction}"
            )
        if not 0.0 < self.confident_qval <= 1.0:
            raise ValueError(
                f"confident_qval must be in (0, 1], got {self.confident_qval}"
            )
        if self.ridge <= 0.0:
            raise ValueError(f"ridge must be positive, got {self.ridge}")
        if self.min_kept_rows < 1 or self.min_confident_targets < 1:
            raise ValueError("min_kept_rows and min_confident_targets must be >= 1")
        if self.n_iterations < 0:
            raise ValueError(f"n_iterations must be >= 0, got {self.n_iterations}")


@dataclass(frozen=True)
class PrefilterSelection:
    """Result of `select_rows`.

    Attributes
    ----------
    keep : np.ndarray | None
        Boolean mask of the kept rows, or None if the prefilter does not filter.
    reason : str
        Why the rows are kept, or why the prefilter does not filter.
    n_rows : int
        Number of input rows.
    n_kept : int
        Number of kept rows (all rows if `keep` is None).
    rank_z : float
        Rank-sum z-score of the decoys against the targets (NaN if not computed).

    """

    keep: np.ndarray | None
    reason: str
    n_rows: int
    n_kept: int
    rank_z: float = float("nan")

    def log_message(self) -> str:
        """Return a one-line description for the log."""
        if self.keep is None:
            return f"linear prefilter keeps all {self.n_rows:,} PSMs: {self.reason}"
        return (
            f"linear prefilter keeps {self.n_kept:,} of {self.n_rows:,} PSMs ({self.reason}; "
            f"rank z-score {self.rank_z:.1f})"
        )


def _decoys_first_order(decoy_score: np.ndarray, is_decoy: np.ndarray) -> np.ndarray:
    """Return the positions that sort by ascending `decoy_score`, with decoys before targets on tied scores."""
    return np.lexsort((-is_decoy, decoy_score))


def row_q_values(
    decoy_score: np.ndarray, is_decoy: np.ndarray, order: np.ndarray | None = None
) -> np.ndarray:
    """Return the q-value of each row, with rows ranked by ascending `decoy_score`.

    On tied scores, decoys rank before targets, so a block of tied scores does not pass as free of decoys.

    Parameters
    ----------
    decoy_score : np.ndarray, dtype=float
        Finite score of each row. A lower score is more target-like.
    is_decoy : np.ndarray, dtype=float
        1 for a decoy row, 0 for a target row.
    order : np.ndarray, optional
        The result of `_decoys_first_order` for these inputs, if already computed.

    Returns
    -------
    np.ndarray, dtype=float
        The q-value of each row, in the order of the input.

    """
    is_decoy = np.asarray(is_decoy, dtype=np.float64)
    if order is None:
        order = _decoys_first_order(decoy_score, is_decoy)
    decoy_cumsum = np.cumsum(is_decoy[order])
    target_cumsum = np.cumsum(1 - is_decoy[order])
    fdr = decoy_cumsum / np.maximum(target_cumsum, 1)
    q_values_sorted = np.minimum.accumulate(fdr[::-1])[::-1]
    q_values = np.empty_like(q_values_sorted)
    q_values[order] = q_values_sorted
    return q_values


def rank_z_score(
    decoy_score: np.ndarray, is_decoy: np.ndarray, order: np.ndarray | None = None
) -> float:
    """Return the one-sided rank-sum (Mann-Whitney) z-score that the decoys score higher than the targets.

    The ranks follow `_decoys_first_order`: on tied scores, decoys get the lower ranks. This makes the z-score lower
    (conservative) than with mean ranks, and a constant score gets a z-score below 0.

    Parameters
    ----------
    decoy_score : np.ndarray, dtype=float
        Finite score of each row. A lower score is more target-like.
    is_decoy : np.ndarray
        1 for a decoy row, 0 for a target row.
    order : np.ndarray, optional
        The result of `_decoys_first_order` for these inputs, if already computed.

    Returns
    -------
    float
        The z-score; about standard normal if the score does not separate the classes. 0 if a class is empty.

    """
    is_decoy = np.asarray(is_decoy, dtype=np.float64)
    n_decoys = int(is_decoy.sum())
    n_targets = len(is_decoy) - n_decoys
    if n_decoys == 0 or n_targets == 0:
        return 0.0
    if order is None:
        order = _decoys_first_order(decoy_score, is_decoy)
    # rank r + 1 at sorted position r
    decoy_rank_sum = float(np.flatnonzero(is_decoy[order] == 1).sum()) + n_decoys
    u_decoys = decoy_rank_sum - n_decoys * (n_decoys + 1) / 2
    mean = n_decoys * n_targets / 2
    std = np.sqrt(n_decoys * n_targets * (n_decoys + n_targets + 1) / 12)
    return float((u_decoys - mean) / std)


def sanitize_features(x: np.ndarray, fit_rows: np.ndarray) -> np.ndarray:
    """Return finite float features (float32 input stays float32, other input becomes float64).

    The replacement values come from the finite values of the fit rows of the same feature: +inf becomes the maximum,
    -inf the minimum and NaN the median. A feature without finite fit values becomes 0, so it carries no information.

    Parameters
    ----------
    x : np.ndarray
        Features of shape (n_samples, n_features).
    fit_rows : np.ndarray, dtype=int
        The rows that give the replacement values.

    Returns
    -------
    np.ndarray, dtype=float32 or float64
        A finite copy of `x`, or `x` itself if all values are finite.

    """
    x = np.asarray(x)
    if x.dtype not in (np.float32, np.float64):
        x = x.astype(np.float64)
    finite = np.isfinite(x)
    if finite.all():
        return x
    x = x.copy()
    for column in np.flatnonzero(~finite.all(axis=0)):
        values = x[fit_rows, column]
        finite_values = values[np.isfinite(values)]
        if len(finite_values) == 0:
            x[:, column] = 0.0
            continue
        x[:, column] = np.nan_to_num(
            x[:, column],
            nan=float(np.median(finite_values)),
            posinf=float(finite_values.max()),
            neginf=float(finite_values.min()),
        )
    return x


def _robust_center_scale(
    x: np.ndarray, fit_rows: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Return the median and the robust scale (interquartile range / 1.349) of each feature over the fit rows.

    The statistics come from at most `_MAX_SCALE_ROWS` random fit rows. A feature without interquartile range (most
    values tied) gets its standard deviation, a constant feature gets 1.
    """
    if len(fit_rows) > _MAX_SCALE_ROWS:
        fit_rows = np.sort(rng.choice(fit_rows, _MAX_SCALE_ROWS, replace=False))
    fit = x[fit_rows].astype(np.float64)
    q25, center, q75 = np.percentile(fit, [25, 50, 75], axis=0)
    scale = (q75 - q25) / _IQR_TO_STD
    with np.errstate(over="ignore", invalid="ignore"):
        std = fit.std(axis=0)
    scale = np.where(scale > 0, scale, std)
    scale = np.where((scale > 0) & np.isfinite(scale), scale, 1.0)
    return center, scale


def scale_features(
    x: np.ndarray, fit_rows: np.ndarray, random_state: int | None = None
) -> np.ndarray:
    """Return finite float32 features on a scale of order 1.

    Each feature is first centered and scaled with the median and the interquartile range of the fit rows, in the
    precision of the input.
    With enough fit rows, each feature is then mapped to a standard normal score through its empirical quantiles, as
    in the classifier. With fewer rows, the robust z-score is clipped to `_ROBUST_Z_CLIP`. Both results do not depend
    on the unit or the offset of a feature.

    Parameters
    ----------
    x : np.ndarray
        Finite features of shape (n_samples, n_features), see `sanitize_features`.
    fit_rows : np.ndarray, dtype=int
        The rows that give the quantiles, the location and the scale.
    random_state : int, optional
        Seed for the row samples of the location, the scale and the quantiles.

    Returns
    -------
    np.ndarray, dtype=float32
        C-contiguous scaled features.

    """
    rng = np.random.default_rng(random_state)
    center, scale = _robust_center_scale(x, fit_rows, rng)
    # In the precision of the input: float64 input keeps its spread through the centering, float32 input has no
    # more precision to keep.
    with np.errstate(over="ignore", invalid="ignore"):
        z = (x - center.astype(x.dtype)) / scale.astype(x.dtype)

    if len(fit_rows) >= _MIN_ROWS_FOR_QUANTILE_TRANSFORM:
        # The quantile transform does not change for a monotone map of a feature, so the scaling only changes the
        # rounding. float64 values beyond the float32 range would become infinite in the cast.
        if z.dtype != np.float32:
            limit = float(np.finfo(np.float32).max)
            z = np.clip(z, -limit, limit)
        z32 = np.ascontiguousarray(z, dtype=np.float32)
        quantiles = fdr_quantile_fit(
            np.ascontiguousarray(z32[fit_rows]),
            n_quantiles=_N_QUANTILES,
            seed=int(rng.integers(0, 2**31)),
        )
        return np.ascontiguousarray(
            fdr_quantile_transform(z32, quantiles, mid_rank_bounds=True)
        )

    return np.ascontiguousarray(
        np.clip(z, -_ROBUST_Z_CLIP, _ROBUST_Z_CLIP), dtype=np.float32
    )


def linear_decoy_score(
    x: np.ndarray,
    y: np.ndarray,
    fit_rows: np.ndarray,
    config: LinearPrefilterConfig | None = None,
    random_state: int | None = None,
) -> np.ndarray | None:
    """Return the decoy score of a semi-supervised linear model for every row of `x`, or None if no fit is possible.

    A linear discriminant separates the targets from the decoys. Most targets are false, so the discriminant is fit
    again on the decoys and only the targets that are confident with the previous fit, as in Percolator.

    Parameters
    ----------
    x : np.ndarray
        Features of shape (n_samples, n_features). Non-finite values are allowed, see `sanitize_features`.
    y : np.ndarray
        1 for a decoy row, 0 for a target row.
    fit_rows : np.ndarray, dtype=int
        The rows the model is fit on.
    config : LinearPrefilterConfig, optional
        Settings of the fit. Default: `LinearPrefilterConfig()`.
    random_state : int, optional
        Seed for the row samples of the feature scaling.

    Returns
    -------
    np.ndarray | None, dtype=float32
        The finite decoy score of each row (a lower score is more target-like), or None if a class has fewer than
        `_MIN_FIT_ROWS_PER_CLASS` fit rows, the fit fails or a score is not finite.

    """
    config = config or LinearPrefilterConfig()
    y = np.asarray(y, dtype=np.float32)
    fit_rows = np.asarray(fit_rows, dtype=np.int64)
    n_fit_decoys = int(y[fit_rows].sum())
    n_fit_targets = len(fit_rows) - n_fit_decoys
    if min(n_fit_decoys, n_fit_targets) < _MIN_FIT_ROWS_PER_CLASS:
        logger.info(
            f"linear model not fit: {n_fit_targets:,} target and {n_fit_decoys:,} decoy fit rows"
        )
        return None

    x_scaled = scale_features(sanitize_features(x, fit_rows), fit_rows, random_state)
    try:
        weights, offset = fdr_linear_fit(
            x_scaled,
            np.ascontiguousarray(y),
            np.ascontiguousarray(fit_rows),
            iterations=config.n_iterations,
            confident_qval=config.confident_qval,
            min_confident_targets=config.min_confident_targets,
            ridge=config.ridge,
        )
    except ValueError as error:
        logger.warning(f"linear model fit failed: {error}")
        return None

    score = np.asarray(fdr_linear_score(x_scaled, weights, offset))
    if not np.isfinite(score).all():
        logger.warning("linear model gives non-finite scores")
        return None
    return score


def _input_skip_reason(
    decoy_score: np.ndarray, y: np.ndarray, config: LinearPrefilterConfig
) -> str | None:
    """Return why the input cannot be filtered, or None."""
    n_decoys = int(y.sum())
    if len(y) < config.min_kept_rows:
        return f"fewer than {config.min_kept_rows:,} PSMs"
    if n_decoys in (0, len(y)):
        return "no decoys or no targets"
    if not np.isfinite(decoy_score).all():
        return "non-finite linear scores"
    return None


def _keep_threshold(
    decoy_score: np.ndarray, q_values: np.ndarray, config: LinearPrefilterConfig
) -> tuple[float, str]:
    """Return the score threshold of the kept rows and its reason: the q-value cut, or the minimum share if higher."""
    passing = q_values <= config.max_qval
    # The highest passing score is the threshold, so that tied rows are kept or removed together.
    threshold = decoy_score[passing].max() if passing.any() else -np.inf
    reason = f"up to a linear q-value of {config.max_qval}"
    # The k-th smallest score is the lowest threshold that keeps at least k rows.
    min_keep = int(np.ceil(config.min_keep_fraction * len(decoy_score)))
    if min_keep > 0:
        min_threshold = np.partition(decoy_score, min_keep - 1)[min_keep - 1]
        if min_threshold > threshold:
            threshold = min_threshold
            reason = f"minimum share {config.min_keep_fraction} of the PSMs"
    return float(threshold), reason


def _kept_rows_skip_reason(
    keep: np.ndarray, y: np.ndarray, config: LinearPrefilterConfig
) -> str | None:
    """Return why the kept rows are not a valid selection, or None."""
    n_kept = int(keep.sum())
    n_decoys_kept = int(y[keep].sum())
    if n_kept < config.min_kept_rows:
        return f"only {n_kept:,} PSMs pass"
    if n_decoys_kept in (0, n_kept):
        return "the kept PSMs have no decoys or no targets"
    if n_kept == len(y):
        return "all PSMs pass"
    return None


def select_rows(
    decoy_score: np.ndarray, y: np.ndarray, config: LinearPrefilterConfig
) -> PrefilterSelection:
    """Select the rows that go to the classifier, see the invariants in the module docstring.

    Parameters
    ----------
    decoy_score : np.ndarray, dtype=float
        Finite linear decoy score of each row. A lower score is more target-like.
    y : np.ndarray
        1 for a decoy row, 0 for a target row.
    config : LinearPrefilterConfig
        Settings of the selection.

    Returns
    -------
    PrefilterSelection
        The mask of the kept rows (None: no filter) and the reason.

    """
    y = np.asarray(y, dtype=np.float64)
    n_rows = len(y)
    skip_reason = _input_skip_reason(decoy_score, y, config)
    if skip_reason is not None:
        return PrefilterSelection(None, skip_reason, n_rows, n_rows)

    order = _decoys_first_order(decoy_score, y)
    rank_z = rank_z_score(decoy_score, y, order)
    if rank_z < config.min_rank_z:
        reason = f"the linear score does not rank targets before decoys (rank z-score {rank_z:.1f})"
        return PrefilterSelection(None, reason, n_rows, n_rows, rank_z)

    threshold, reason = _keep_threshold(
        decoy_score, row_q_values(decoy_score, y, order), config
    )
    keep = decoy_score <= threshold
    skip_reason = _kept_rows_skip_reason(keep, y, config)
    if skip_reason is not None:
        return PrefilterSelection(None, skip_reason, n_rows, n_rows, rank_z)
    return PrefilterSelection(keep, reason, n_rows, int(keep.sum()), rank_z)
