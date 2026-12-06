"""Search tolerances from the calibrated residuals of true matches, weighted by the classifier."""

from dataclasses import dataclass

import numpy as np
from scipy import optimize, stats
from sklearn.linear_model import LogisticRegression

from alphadia.constants.settings import CalibrationLoop

# Inverse regularisation strength of the PEP model. Its two parameters need no shrinkage, so it is effectively off.
PEP_MODEL_INVERSE_REGULARISATION = 1e6
# Start of the degrees of freedom of the t distribution, between the heavy tail of df=1 and the near normal of df>30.
INITIAL_DEGREES_OF_FREEDOM = 5.0
# Start of the share of matches on a wrong peak of their own precursor, see `TrueMatchDistribution.fit`.
INITIAL_WRONG_PEAK_SHARE = 0.05
# The wrong-peak share is kept only up to this share and with at least this gain in log likelihood.
MAX_WRONG_PEAK_SHARE = 0.5
MIN_WRONG_PEAK_GAIN = 10.0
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
    # The distribution the interval is taken from, when it differs from the prior, see `fit`.
    interval_scale: float | None = None
    interval_df: float | None = None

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

        # A candidate the classifier calls true can still sit on a wrong peak of its own precursor: in a second pass
        # every target is real and a wrong peak of it still beats its decoy, so its PEP is low. Such matches are
        # uniform over the window like false ones. Without a share of its own for them, the t distribution took them
        # as its tail (E414 D1 second pass, 2026-12-06: ~20% wrong peaks, df 0.46, no interval, RT tolerance 572 s).
        # The share `wrong` is fitted with the scale and the degrees of freedom, and kept only when it explains the
        # residuals decisively better and covers at most `MAX_WRONG_PEAK_SHARE` of them; otherwise the fit without it
        # stands. Residuals spread evenly over the whole window (a search as narrow as its true matches) are then not
        # read as a narrow true peak among wrong ones: simulated D1 gain 389, uniform residuals 1.4 at share 0.98.
        def negative_log_likelihood(params: np.ndarray) -> float:
            scale, df = np.exp(params[:2])
            wrong = 1 / (1 + np.exp(-params[2])) if len(params) > 2 else 0.0
            distribution = stats.t(df, scale=scale)
            true_density = (
                2 * distribution.pdf(residuals) / (2 * distribution.cdf(window) - 1)
            )
            return -np.sum(
                np.log(
                    (1 - pep) * ((1 - wrong) * true_density + wrong / window)
                    + pep / window
                    + LIKELIHOOD_EPSILON
                )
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
        fit = optimize.minimize(negative_log_likelihood, start, method="Nelder-Mead")
        fit_wrong = optimize.minimize(
            negative_log_likelihood,
            np.r_[
                start,
                np.log(INITIAL_WRONG_PEAK_SHARE / (1 - INITIAL_WRONG_PEAK_SHARE)),
            ],
            method="Nelder-Mead",
            options={"maxiter": 2000, "maxfev": 4000},
        )
        use_wrong = (
            fit_wrong.success
            and 1 / (1 + np.exp(-fit_wrong.x[2])) <= MAX_WRONG_PEAK_SHARE
            and (not fit.success or fit.fun - fit_wrong.fun >= MIN_WRONG_PEAK_GAIN)
        )
        # The wrong-peak share sets only the interval (the RT tolerance). The prior of the selection score stays the
        # fit without it, as before: with the share in the prior too (code final9, 2026-12-06), single-run searches of
        # E414 D4 and Evosep E384 A1 lost 12% and 4% of their precursors at unchanged tolerances.
        if not fit.success:
            if not use_wrong:
                return None
            fit = fit_wrong
        scale, df = np.exp(fit.x[:2])
        interval_scale, interval_df = (
            np.exp(fit_wrong.x[:2]) if use_wrong else (scale, df)
        )
        return cls(
            scale=float(scale),
            df=float(df),
            window=float(window),
            interval_scale=float(interval_scale),
            interval_df=float(interval_df),
        )

    def interval(self, quantile: float) -> float | None:
        """Return the half width of the central interval that holds `quantile` of the true matches.

        None when the interval is wider than the window: the fit saw the true matches only within it.
        """
        df = self.df if self.interval_df is None else self.interval_df
        scale = self.scale if self.interval_scale is None else self.interval_scale
        interval = float(stats.t(df, scale=scale).ppf(0.5 + quantile / 2))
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
