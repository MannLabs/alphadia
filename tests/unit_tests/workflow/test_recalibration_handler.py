"""Unit tests for the recalibration handler."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from alphadia.constants.settings import PeakGroupScoreCutoff
from alphadia.workflow.peptidecentric import recalibration_handler
from alphadia.workflow.peptidecentric.recalibration_handler import peak_parameters


@pytest.mark.parametrize(
    ("memory_saving", "factor", "percentile"),
    [
        (False, PeakGroupScoreCutoff.FACTOR, PeakGroupScoreCutoff.PERCENTILE),
        (
            True,
            PeakGroupScoreCutoff.MEMORY_SAVING_FACTOR,
            PeakGroupScoreCutoff.MEMORY_SAVING_PERCENTILE,
        ),
    ],
)
def test_peak_parameters_take_the_median_widths_and_a_low_score_percentile(
    memory_saving, factor, percentile, monkeypatch
):
    """Test that the peak widths are the medians of the identifications and the score cutoff a factor times a low
    percentile of their scores, higher when saving memory."""
    # Given: 101 identifications with scores 0 to 100
    identifications = pd.DataFrame(
        {
            "fwhm_rt": [4.0] * 50 + [6.0] * 51,
            "fwhm_mobility": [0.01] * 101,
            "score": [float(score) for score in range(101)],
        }
    )

    # When: the peak parameters are derived with the direct percentile
    monkeypatch.setenv(
        recalibration_handler.CUTOFF_ESTIMATE_ENV,
        recalibration_handler.CUTOFF_ESTIMATE_PERCENTILE,
    )
    parameters = peak_parameters(identifications, memory_saving)

    # Then: the widths are the medians and the cutoff the factor times the percentile score
    assert parameters.fwhm_rt == 6.0
    assert parameters.fwhm_mobility == 0.01
    assert parameters.score_cutoff == pytest.approx(factor * percentile)


def test_low_score_percentile_from_the_core_of_a_log_normal_distribution(monkeypatch):
    """Test that the log-normal estimate recovers the first percentile from the 10th and the 50th percentile."""
    # Given: 100,000 log-normal scores, and the 2 % lowest of them replaced by far lower scores
    rng = np.random.default_rng(0)
    scores = np.exp(rng.normal(3.0, 0.4, 100_000))
    expected = np.exp(3.0 + norm.ppf(0.01) * 0.4)
    with_low_tail = np.sort(scores)
    with_low_tail[:2000] *= 0.2

    # When: the first percentile is taken from the core and directly
    from_core = recalibration_handler.low_score_percentile(pd.Series(scores), 1)
    from_core_with_low_tail = recalibration_handler.low_score_percentile(
        pd.Series(with_low_tail), 1
    )
    monkeypatch.setenv(
        recalibration_handler.CUTOFF_ESTIMATE_ENV,
        recalibration_handler.CUTOFF_ESTIMATE_PERCENTILE,
    )
    direct_with_low_tail = recalibration_handler.low_score_percentile(
        pd.Series(with_low_tail), 1
    )

    # Then: the estimate from the core is the percentile of the distribution and ignores the low tail, the direct
    # percentile follows the tail
    assert from_core == pytest.approx(expected, rel=0.02)
    assert from_core_with_low_tail == pytest.approx(expected, rel=0.02)
    assert direct_with_low_tail < 0.5 * expected
