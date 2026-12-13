"""Unit tests for the recalibration handler."""

from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from alphadia.constants.settings import PeakGroupScoreCutoff
from alphadia.workflow.peptidecentric.recalibration_handler import (
    RecalibrationHandler,
    score_cutoff_after_fall,
    signal_count_score_cutoff,
)


def _winners(target_scores, decoy_scores) -> pd.DataFrame:
    """Make one elution group per score, with a single target or decoy candidate."""
    return pd.DataFrame(
        {
            "elution_group_idx": np.arange(len(target_scores) + len(decoy_scores)),
            "decoy": [0] * len(target_scores) + [1] * len(decoy_scores),
            "score": [float(score) for score in [*target_scores, *decoy_scores]],
        }
    )


def _all_groups_counted(candidates: pd.DataFrame) -> pd.Series:
    """Give every elution group of `candidates` a q-value below the limit."""
    return pd.Series(0.0, index=candidates["elution_group_idx"].unique())


def test_signal_count_score_cutoff_is_where_the_excess_of_target_winners_reaches_its_share():
    """Test that the cutoff is the first score, from the top, at which the target winners minus the decoy winners
    reach all but the lost share of their total."""
    # Given: 300 target winners with the scores 1 to 300 and 100 decoy winners with scores below 1, an excess of 200
    candidates = _winners(range(1, 301), np.linspace(0.1, 0.9, 100))

    # When: the cutoff is counted
    cutoff = signal_count_score_cutoff(candidates, _all_groups_counted(candidates))

    # Then: 99 % of the excess are 198 winners, which the 198 highest targets reach at the score 103
    assert PeakGroupScoreCutoff.MAX_SIGNAL_LOSS == 0.01
    assert cutoff == 103.0


def test_signal_count_score_cutoff_counts_only_the_best_candidate_of_an_elution_group():
    """Test that a target and its decoy compete: only the candidate with the highest score of both counts."""
    # Given: 300 target and 100 decoy winners, and in every elution group losing candidates of the target and of
    # the decoy with scores below the winner
    winners = _winners(range(1, 301), np.linspace(0.1, 0.9, 100))
    losers = pd.concat(
        [winners.assign(decoy=decoy, score=winners["score"] / 2) for decoy in (0, 1)]
    )
    candidates = pd.concat([losers, winners], ignore_index=True)

    # When: the cutoff is counted
    cutoff = signal_count_score_cutoff(candidates, _all_groups_counted(candidates))

    # Then: it is the cutoff of the winners alone
    assert cutoff == 103.0


def test_signal_count_score_cutoff_counts_only_elution_groups_below_the_q_value():
    """Test that elution groups at or above the q-value limit, or without a q-value, are not counted."""
    # Given: 300 target and 100 decoy winners with a low q-value, and more winners of both kinds with high scores
    # that have a q-value at the limit or none
    counted = _winners(range(1, 301), np.linspace(0.1, 0.9, 100))
    at_limit = _winners([1000.0] * 50, [1000.0] * 150)
    at_limit["elution_group_idx"] += 1000
    no_qval = at_limit.assign(elution_group_idx=at_limit["elution_group_idx"] + 1000)
    candidates = pd.concat([counted, at_limit, no_qval], ignore_index=True)
    group_qval = pd.concat(
        [
            _all_groups_counted(counted),
            pd.Series(
                PeakGroupScoreCutoff.MAX_GROUP_QVAL,
                index=at_limit["elution_group_idx"],
            ),
        ]
    )

    # When: the cutoff is counted
    cutoff = signal_count_score_cutoff(candidates, group_qval)

    # Then: it is the cutoff of the elution groups below the limit alone
    assert cutoff == 103.0


def test_signal_count_score_cutoff_keeps_the_signal_of_noisy_candidates():
    """Test that on random candidates few true peak groups are below the cutoff and much of the noise is."""
    # Given: 20000 elution groups with three noise candidates per target and per decoy, where a true peak group with
    # a higher score replaces one target candidate of the first 5000 groups
    rng = np.random.default_rng(0)
    n_groups, n_true = 20000, 5000
    candidates = pd.DataFrame(
        {
            "elution_group_idx": np.repeat(np.arange(n_groups), 6),
            "decoy": np.tile([0, 0, 0, 1, 1, 1], n_groups),
            "score": rng.gamma(4, 1.5, size=6 * n_groups),
        }
    )
    signal = rng.normal(20, 4, size=n_true).clip(1)
    candidates.loc[np.arange(n_true) * 6, "score"] = signal

    # When: the cutoff is counted
    cutoff = signal_count_score_cutoff(candidates, _all_groups_counted(candidates))

    # Then: few true peak groups are below the cutoff and more than half of the candidates are
    assert (signal < cutoff).mean() < 0.05
    assert (candidates["score"] < cutoff).mean() > 0.5


@pytest.mark.parametrize(
    ("target_scores", "decoy_scores", "qval"),
    [
        ([3.0, 2.0, 1.0], [], 0.0),  # no decoys
        ([3.0], [2.0, 1.0], 0.0),  # more decoy than target winners
        ([3.0], [2.0], 0.0),  # as many decoy as target winners
        ([3.0, 2.0], [1.0], PeakGroupScoreCutoff.MAX_GROUP_QVAL),  # no group counted
    ],
)
def test_signal_count_score_cutoff_is_none_when_the_signal_cannot_be_counted(
    target_scores, decoy_scores, qval
):
    """Test that there is no cutoff without decoys, without an excess of target winners, and without an elution
    group below the q-value limit."""
    # Given: candidates whose signal cannot be counted
    candidates = _winners(target_scores, decoy_scores)
    group_qval = pd.Series(qval, index=candidates["elution_group_idx"])

    # When / Then: no cutoff is returned
    assert signal_count_score_cutoff(candidates, group_qval) is None


def test_signal_count_score_cutoff_is_none_without_q_values():
    """Test that there is no cutoff when the FDR gave no q-value of the elution groups."""
    # Given: candidates with signal, and no q-values
    candidates = _winners(range(1, 301), np.linspace(0.1, 0.9, 100))

    # When / Then: no cutoff is returned
    assert signal_count_score_cutoff(candidates, pd.Series(dtype="float64")) is None


def _identifications() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "fwhm_rt": [4.0, 6.0, 6.0],
            "fwhm_mobility": [0.01] * 3,
            "score": [50.0] * 3,
        }
    )


def test_recalibrate_takes_the_median_widths_and_the_counted_score_cutoff():
    """Test that the peak widths are the medians of the identifications and the score cutoff is counted on the
    candidates, whatever the scores of the identifications are."""
    # Given: identifications with the score 50 and candidates whose counted cutoff is 103
    candidates = _winners(range(1, 301), np.linspace(0.1, 0.9, 100))
    reporter = MagicMock()
    handler = RecalibrationHandler({}, MagicMock(), reporter, "")

    # When: the handler calibrates
    parameters = handler.recalibrate(
        _identifications(),
        pd.DataFrame(),
        candidates,
        _all_groups_counted(candidates),
    )

    # Then: the widths are the medians, the cutoff is the counted one and no warning is logged
    assert parameters.fwhm_rt == 6.0
    assert parameters.fwhm_mobility == 0.01
    assert parameters.score_cutoff == 103.0
    assert all(
        call.kwargs.get("verbosity") != "warning"
        for call in reporter.log_string.call_args_list
    )


def test_recalibrate_takes_the_lowest_score_when_the_signal_cannot_be_counted():
    """Test that without a counted cutoff the score cutoff is the lowest score of the candidates, with a warning."""
    # Given: candidates without q-values of their elution groups
    candidates = _winners(range(1, 301), np.linspace(0.1, 0.9, 100))
    reporter = MagicMock()
    handler = RecalibrationHandler({}, MagicMock(), reporter, "")

    # When: the handler calibrates
    parameters = handler.recalibrate(
        _identifications(), pd.DataFrame(), candidates, pd.Series(dtype="float64")
    )

    # Then: the cutoff is the lowest score of the candidates and a warning is logged
    assert parameters.score_cutoff == pytest.approx(0.1)
    assert any(
        call.kwargs.get("verbosity") == "warning"
        for call in reporter.log_string.call_args_list
    )


def test_score_cutoff_after_fall_falls_for_enough_identifications():
    """Test that the cutoff falls to the new count when more than the share of the identifications lies between
    the two counts."""
    # Given: 1000 identifications, 6 of them with a score from the new count 40 up to the count before 100
    assert PeakGroupScoreCutoff.MIN_IDENTIFICATION_GAIN == 0.005
    scores = np.array([40.0] * 3 + [99.0] * 3 + [100.0] * 994)

    # When / Then: 0.6 % is more than 0.5 %, the cutoff falls
    assert score_cutoff_after_fall(40.0, 100.0, scores) == 40.0


def test_score_cutoff_after_fall_keeps_the_count_before_for_too_few_identifications():
    """Test that the count of the search before stays when the share of the identifications between the two counts
    is at the limit, and that identifications below the new count do not count."""
    # Given: 1000 identifications, 5 of them between the counts and 100 below the new count
    scores = np.array([40.0] * 5 + [39.0] * 100 + [100.0] * 895)

    # When / Then: 0.5 % is not more than 0.5 %, the count before stays
    assert score_cutoff_after_fall(40.0, 100.0, scores) == 100.0


def test_score_cutoff_after_fall_falls_without_identifications():
    """Test that the cutoff falls to the new count when there is no identification to judge the fall by."""
    assert score_cutoff_after_fall(40.0, 100.0, np.array([])) == 40.0


def _search(
    lowest_target_score: int, n_identified: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Make the candidates and identifications of a calibration search with the count `lowest_target_score` + 102.

    The candidates are 300 target winners with consecutive scores from `lowest_target_score` and 100 decoy winners
    below 1, so the 198 highest targets reach 99 % of the excess. The identifications are the `n_identified` targets
    with the highest scores.
    """
    candidates = _winners(
        range(lowest_target_score, lowest_target_score + 300),
        np.linspace(0.1, 0.9, 100),
    )
    candidates["precursor_idx"] = candidates["elution_group_idx"]
    candidates["rank"] = 0
    identified = candidates[candidates["decoy"] == 0].nlargest(n_identified, "score")
    identifications = identified[["precursor_idx", "rank"]].assign(
        fwhm_rt=5.0, fwhm_mobility=0.01
    )
    return candidates, identifications


def _recalibrate(
    handler: RecalibrationHandler,
    candidates: pd.DataFrame,
    identifications: pd.DataFrame,
    group_qval: pd.Series | None = None,
) -> float:
    if group_qval is None:
        group_qval = _all_groups_counted(candidates)
    return handler.recalibrate(
        identifications, pd.DataFrame(), candidates, group_qval
    ).score_cutoff


def test_recalibrate_uses_the_count_of_the_first_search_and_of_a_count_that_rises():
    """Test that the first counted search and a search with a higher count use their count."""
    handler = RecalibrationHandler({}, MagicMock(), MagicMock(), "")

    # When / Then: the first search has the count 103, the second the higher count 203
    assert _recalibrate(handler, *_search(1, 250)) == 103.0
    assert _recalibrate(handler, *_search(101, 250)) == 203.0


def test_recalibrate_keeps_the_count_before_when_the_fall_gains_too_few_identifications():
    """Test that a lower count is not used when too few identifications lie between it and the count before."""
    # Given: a search with the count 203
    reporter = MagicMock()
    handler = RecalibrationHandler({}, MagicMock(), reporter, "")
    assert _recalibrate(handler, *_search(101, 250)) == 203.0

    # When: the next search has the count 103, and none of its 98 identifications (scores 203 to 300) lies between
    # the two counts
    score_cutoff = _recalibrate(handler, *_search(1, 98))

    # Then: the count before stays and this is logged
    assert score_cutoff == 203.0
    assert any(
        "too few identifications" in call.args[0]
        for call in reporter.log_string.call_args_list
    )


def test_recalibrate_falls_to_the_count_when_the_fall_gains_enough_identifications():
    """Test that a lower count is used when enough identifications lie between it and the count before."""
    # Given: a search with the count 203
    handler = RecalibrationHandler({}, MagicMock(), MagicMock(), "")
    assert _recalibrate(handler, *_search(101, 250)) == 203.0

    # When / Then: the next search has the count 103, and 100 of its 198 identifications (scores 103 to 300) lie
    # between the two counts
    assert _recalibrate(handler, *_search(1, 198)) == 103.0


def test_recalibrate_compares_with_the_count_before_also_when_it_was_not_used():
    """Test that a count is compared with the count of the search before, not with the cutoff of that search."""
    # Given: the counts 203 and then 103, where the cutoff stayed at 203
    handler = RecalibrationHandler({}, MagicMock(), MagicMock(), "")
    assert _recalibrate(handler, *_search(101, 250)) == 203.0
    assert _recalibrate(handler, *_search(1, 98)) == 203.0

    # When / Then: a third search with the count 103 did not fall against the count before and uses its count
    assert _recalibrate(handler, *_search(1, 98)) == 103.0


def test_recalibrate_keeps_the_count_before_over_a_search_that_cannot_be_counted():
    """Test that a search without a count takes the lowest score and leaves the count before in place for the
    search after it."""
    # Given: a search with the count 203
    handler = RecalibrationHandler({}, MagicMock(), MagicMock(), "")
    assert _recalibrate(handler, *_search(101, 250)) == 203.0

    # When: the signal of the next search cannot be counted
    uncounted = _recalibrate(
        handler, *_search(1, 98), group_qval=pd.Series(dtype="float64")
    )

    # Then: its cutoff is the lowest score, and the search after it is still compared with the count 203
    assert uncounted == pytest.approx(0.1)
    assert _recalibrate(handler, *_search(1, 98)) == 203.0
