"""Search tolerances from the calibrated residuals of true matches, weighted by the classifier."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from scipy import optimize, special, stats
from sklearn.linear_model import LogisticRegression

from alphadia.constants.settings import CalibrationLoop

# Inverse regularisation strength of the PEP model. Its two parameters need no shrinkage, so it is effectively off.
PEP_MODEL_INVERSE_REGULARISATION = 1e6
# Start of the degrees of freedom of the t distribution, between the heavy tail of df=1 and the near normal of df>30.
INITIAL_DEGREES_OF_FREEDOM = 5.0
# Lower bound of the start of the scale, as a share of the window, so that its logarithm stays finite.
MIN_INITIAL_SCALE_SHARE_OF_WINDOW = 1e-6
# Bounds the PEP away from 0 and 1, so that every candidate keeps a share of both the true and the false density.
PEP_EPSILON = 1e-6
# Added to the likelihood of each residual, so that its logarithm stays finite when both densities underflow to zero.
LIKELIHOOD_EPSILON = 1e-300


def posterior_error_probability(score: np.ndarray, is_decoy: np.ndarray) -> np.ndarray:
    """Estimate the posterior error probability of each candidate from its classifier score.

    Target-decoy competition makes a false target as likely as a decoy at every score. With p(s) the probability that
    a candidate at score s is a decoy, the share of false targets among the targets at s is p / (1 - p). p(s) is a
    logistic function of the logit of the score, fitted to the decoy labels. It is smooth, never rises with the score
    and has two parameters, so it holds with the few decoys of a low-input search.

    Parameters
    ----------
    score : np.ndarray
        Classifier probability of each candidate being a target.
    is_decoy : np.ndarray
        Whether each candidate is a decoy.

    Returns
    -------
    np.ndarray
        PEP of each candidate in [0, 1]. Zero for every candidate when there are no decoys or no targets.

    """
    is_decoy = np.asarray(is_decoy, dtype=bool)
    if is_decoy.all() or not is_decoy.any():
        return np.zeros(len(is_decoy))
    score = np.clip(np.asarray(score, dtype=np.float64), 1e-9, 1 - 1e-9)
    logit = np.log(score / (1 - score)).reshape(-1, 1)
    model = LogisticRegression(C=PEP_MODEL_INVERSE_REGULARISATION).fit(logit, is_decoy)
    if model.coef_[0, 0] > 0:
        # Decoys that score higher than targets give no evidence on the error rate.
        return np.ones(len(is_decoy))
    p_decoy = model.predict_proba(logit)[:, 1]
    return np.clip(p_decoy / np.maximum(1 - p_decoy, 1e-12), 0, 1)


def _minimize_negative_log_likelihood(
    negative_log_likelihood: Callable[[np.ndarray], float], start: Sequence[float]
) -> optimize.OptimizeResult:
    """Minimise a likelihood of the true matches with Nelder-Mead, see `MAX_FIT_EVALUATIONS`.

    A fit that did not converge starts once more from where it ended: the new simplex often leaves the flat region
    that held the first one.
    """
    options = {
        "maxiter": CalibrationLoop.MAX_FIT_EVALUATIONS,
        "maxfev": CalibrationLoop.MAX_FIT_EVALUATIONS,
    }
    fit = optimize.minimize(
        negative_log_likelihood, start, method="Nelder-Mead", options=options
    )
    if not fit.success:
        fit = optimize.minimize(
            negative_log_likelihood, fit.x, method="Nelder-Mead", options=options
        )
    return fit


@dataclass(frozen=True)
class TrueMatchDistribution:
    """Distribution of the calibrated residuals of the true matches in one search dimension.

    A true match deviates from its calibrated prediction by a Student-t with `scale` and `df` degrees of freedom,
    centred on zero. It is fitted on a search with tolerance `window`, which shows the true matches only within the
    window. The calibration fits it after each calibration and uses it for the tolerance of the main search, see
    `interval`, and as a prior of the selection score, see `OptimizationContext.rt_prior`.
    """

    scale: float
    df: float
    window: float

    @classmethod
    def fit(
        cls, residuals: np.ndarray, pep: np.ndarray, window: float
    ) -> "TrueMatchDistribution | None":
        """Fit the distribution to the residuals of the target candidates of a search.

        Each residual is a true match with probability 1 - PEP and then follows the Student-t. Otherwise it is a false
        match, spread uniformly over the searched window. The scale and the degrees of freedom are fitted by maximum
        likelihood, with the t distribution normalised to the window. The fit thus uses every candidate, weighted by
        the classifier, and does not shrink when the window cuts the tail.

        Parameters
        ----------
        residuals : np.ndarray
            Calibrated residuals of the target candidates.
        pep : np.ndarray
            Posterior error probability of each target candidate.
        window : float
            Tolerance that the residuals were searched with.

        Returns
        -------
        TrueMatchDistribution | None
            The fitted distribution, or None when the residuals hold too few likely true matches or the fit does not
            converge.

        """
        residuals = np.abs(np.asarray(residuals, dtype=np.float64))
        pep = np.clip(np.asarray(pep, dtype=np.float64), PEP_EPSILON, 1 - PEP_EPSILON)
        inside = residuals < window
        residuals, pep = residuals[inside], pep[inside]
        if np.sum(1 - pep) < CalibrationLoop.MIN_EXPECTED_TRUE_MATCHES:
            return None

        def negative_log_likelihood(params: np.ndarray) -> float:
            scale, df = np.exp(params)
            distribution = stats.t(df, scale=scale)
            true_density = (
                2 * distribution.pdf(residuals) / (2 * distribution.cdf(window) - 1)
            )
            return -np.sum(
                np.log((1 - pep) * true_density + pep / window + LIKELIHOOD_EPSILON)
            )

        order = np.argsort(residuals)
        cumulative_weight = np.cumsum(1 - pep[order])
        weighted_median = residuals[order][
            np.searchsorted(cumulative_weight, cumulative_weight[-1] / 2)
        ]
        start = np.log(
            [
                max(weighted_median, window * MIN_INITIAL_SCALE_SHARE_OF_WINDOW),
                INITIAL_DEGREES_OF_FREEDOM,
            ]
        )
        fit = _minimize_negative_log_likelihood(negative_log_likelihood, start)
        if not fit.success:
            return None
        scale, df = np.exp(fit.x)
        return cls(scale=float(scale), df=float(df), window=float(window))

    @classmethod
    def fit_with_background(
        cls, residuals: np.ndarray, window: float
    ) -> "tuple[TrueMatchDistribution, float] | None":
        """Fit normal true matches and the share of false matches to the residuals of the identifications of a search.

        Each residual is a false match with the same probability, the background share, and then spreads uniformly over
        the window, as in `fit`. Otherwise it follows a normal distribution centred on zero. The scale and the
        background share are fitted by maximum likelihood. This is for a dimension whose false matches the classifier
        does not see: the MS1 peak closest to an identified precursor in the MS1 tolerance can be another precursor's.
        The true matches are normal, since a heavy tail could not be told apart from the background.

        Parameters
        ----------
        residuals : np.ndarray
            Calibrated residuals of the identifications.
        window : float
            Tolerance that the residuals were searched with.

        Returns
        -------
        tuple[TrueMatchDistribution, float] | None
            The fitted distribution, with infinite degrees of freedom, and the background share, or None when there are
            too few residuals in the window or the fit does not converge.

        """
        residuals = np.abs(np.asarray(residuals, dtype=np.float64))
        residuals = residuals[residuals < window]
        if len(residuals) < CalibrationLoop.MIN_EXPECTED_TRUE_MATCHES:
            return None

        def negative_log_likelihood(params: np.ndarray) -> float:
            distribution = stats.norm(scale=np.exp(params[0]))
            true_density = (
                2 * distribution.pdf(residuals) / (2 * distribution.cdf(window) - 1)
            )
            background_share = special.expit(params[1])
            return -np.sum(
                np.log(
                    (1 - background_share) * true_density
                    + background_share / window
                    + LIKELIHOOD_EPSILON
                )
            )

        start_scale = max(
            float(np.median(residuals)), window * MIN_INITIAL_SCALE_SHARE_OF_WINDOW
        )
        fit = _minimize_negative_log_likelihood(
            negative_log_likelihood, [np.log(start_scale), 0.0]
        )
        if not fit.success:
            return None
        return (
            cls(scale=float(np.exp(fit.x[0])), df=np.inf, window=float(window)),
            float(special.expit(fit.x[1])),
        )

    def interval(self, quantile: float) -> float | None:
        """Return the half width of the central interval that holds `quantile` of the true matches.

        None when the interval is wider than the window: the fit saw the true matches only within it.
        """
        interval = float(stats.t(self.df, scale=self.scale).ppf(0.5 + quantile / 2))
        return interval if interval <= self.window else None

    def core_interval(self, scales: float) -> float | None:
        """Return `scales` times the scale of the true matches, an interval that does not depend on the fitted tail.

        None when the interval is wider than the window: the fit saw the true matches only within it.
        """
        interval = scales * self.scale
        return interval if interval <= self.window else None


def main_search_rt_tolerance(
    interval: float | None, loop_tolerance: float, cycle_duration: float
) -> float:
    """Return the automatic RT tolerance of the main search.

    The main search takes `interval`, the RT interval of the true matches, or the tolerance of the calibration loop when the true
    matches give no interval. It spans at least `MIN_RT_TOLERANCE_CYCLES` DIA cycles, so that it covers the sampling of
    the elution peak even when the RT prediction is near perfect.
    """
    tolerance = interval if interval is not None else loop_tolerance
    return max(tolerance, CalibrationLoop.MIN_RT_TOLERANCE_CYCLES * cycle_duration)
