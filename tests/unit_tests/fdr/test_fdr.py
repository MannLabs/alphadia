import os
import tempfile

import numpy as np
import pandas as pd
import pytest
import torch

from alphadia.constants.keys import FeatureTransform
from alphadia.fdr import fdr
from alphadia.fdr.classifiers import BinaryClassifierLegacyNewBatching, Classifier
from alphadia.fdr.utils import train_test_split_indices


def test_keep_best():
    test_df = pd.DataFrame(
        {
            "precursor_idx": [0, 0, 0, 1, 1, 1, 2, 2, 2],
            "channel": [0, 0, 1, 0, 1, 1, 0, 0, 1],
            "proba": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
        }
    )

    best_df = fdr.keep_best(
        test_df, score_column="proba", group_columns=["precursor_idx"]
    )

    assert best_df.shape[0] == 3
    assert np.allclose(best_df["proba"].values, np.array([0.1, 0.4, 0.7]))

    best_df = fdr.keep_best(
        test_df, score_column="proba", group_columns=["channel", "precursor_idx"]
    )

    assert best_df.shape[0] == 6
    assert np.allclose(
        best_df["proba"].values, np.array([0.1, 0.3, 0.4, 0.5, 0.7, 0.9])
    )


def test_keep_best_2():
    test_df = pd.DataFrame(
        {
            "channel": [0, 0, 0, 4, 4, 4, 8, 8, 8],
            "elution_group_idx": [0, 1, 2, 0, 1, 2, 0, 1, 2],
            "proba": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.1, 0.2, 0.3],
        }
    )

    result_df = fdr.keep_best(test_df, group_columns=["channel", "elution_group_idx"])
    pd.testing.assert_frame_equal(result_df, test_df)

    test_df = pd.DataFrame(
        {
            "channel": [0, 0, 0, 4, 4, 4, 8, 8, 8],
            "elution_group_idx": [0, 0, 1, 0, 0, 1, 0, 0, 1],
            "proba": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.1, 0.2, 0.3],
        }
    )
    result_df = fdr.keep_best(test_df, group_columns=["channel", "elution_group_idx"])
    result_expected = pd.DataFrame(
        {
            "channel": [0, 0, 4, 4, 8, 8],
            "elution_group_idx": [0, 1, 0, 1, 0, 1],
            "proba": [0.1, 0.3, 0.4, 0.6, 0.1, 0.3],
        }
    )
    pd.testing.assert_frame_equal(result_df, result_expected)

    test_df = pd.DataFrame(
        {
            "channel": [0, 0, 0, 4, 4, 4, 8, 8, 8],
            "precursor_idx": [0, 0, 1, 0, 0, 1, 0, 0, 1],
            "proba": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.1, 0.2, 0.3],
        }
    )
    result_df = fdr.keep_best(test_df, group_columns=["channel", "precursor_idx"])
    result_expected = pd.DataFrame(
        {
            "channel": [0, 0, 4, 4, 8, 8],
            "precursor_idx": [0, 1, 0, 1, 0, 1],
            "proba": [0.1, 0.3, 0.4, 0.6, 0.1, 0.3],
        }
    )
    pd.testing.assert_frame_equal(result_df, result_expected)


def test_fdr_to_q_values():
    test_fdr = np.array([0.2, 0.1, 0.05, 0.3, 0.26, 0.25, 0.5])

    test_q_values = fdr._fdr_to_q_values(test_fdr)

    assert np.allclose(
        test_q_values, np.array([0.05, 0.05, 0.05, 0.25, 0.25, 0.25, 0.5])
    )


def test_get_q_values():
    test_df = pd.DataFrame(
        {
            "precursor_idx": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            "proba": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
            "_decoy": [0, 0, 0, 1, 0, 0, 1, 1, 1, 1],
        }
    )

    test_df = fdr.get_q_values(test_df, "proba", "_decoy")

    assert np.allclose(
        test_df["qval"].values,
        np.array([0.0, 0.0, 0.0, 0.2, 0.2, 0.2, 0.4, 0.6, 0.8, 1.0]),
    )


def test_get_q_values_all_tied_scores_are_conservative():
    # Given: an uninformative classifier assigning every PSM the same probability
    n_per_class = 500
    test_df = pd.DataFrame(
        {
            "precursor_idx": np.arange(2 * n_per_class),
            "proba": np.full(2 * n_per_class, 0.1),
            "_decoy": np.repeat([0, 1], n_per_class),
        }
    )

    # When
    test_df = fdr.get_q_values(test_df, "proba", "_decoy")

    # Then: the tied block carries its decoy fraction, so nothing is accepted
    assert np.allclose(test_df["qval"].values, 1.0)
    assert (test_df["qval"].values < 0.01).sum() == 0


def test_get_q_values_tied_best_score_block_does_not_pass():
    # Given: 600 targets and 300 decoys tied at the best score, the rest at a worse one
    best_score_decoys, best_score_targets = 300, 600
    worst_score_decoys, worst_score_targets = 200, 100
    test_df = pd.DataFrame(
        {
            "precursor_idx": np.arange(
                best_score_decoys
                + best_score_targets
                + worst_score_decoys
                + worst_score_targets
            ),
            "proba": np.repeat(
                [0.1, 0.9],
                [
                    best_score_decoys + best_score_targets,
                    worst_score_decoys + worst_score_targets,
                ],
            ),
            "_decoy": np.repeat(
                [1, 0, 1, 0],
                [
                    best_score_decoys,
                    best_score_targets,
                    worst_score_decoys,
                    worst_score_targets,
                ],
            ),
        }
    )

    # When
    test_df = fdr.get_q_values(test_df, "proba", "_decoy")

    # Then: no PSM passes 1% FDR and q-values stay monotone along the sorted output
    assert (test_df["qval"].values < 0.01).sum() == 0
    assert np.allclose(
        test_df["qval"].values[: best_score_decoys + best_score_targets],
        best_score_decoys / best_score_targets,
    )
    assert np.all(np.diff(test_df["qval"].values) >= 0)


def gen_data_np(
    n_features=10,
    n_samples=10000,
    max_mean=100,
    max_var=0.1,
):
    mean = np.random.random(n_features * 2) * max_mean
    var = np.random.random(n_features * 2) * max_var
    data = np.random.multivariate_normal(
        mean, np.eye(n_features * 2) * var, size=n_samples
    )
    return data.reshape(-1, n_features), np.tile([0, 1], n_samples)


def test_feed_forward():
    x, y = gen_data_np()

    classifier = BinaryClassifierLegacyNewBatching(
        batch_size=100,
    )

    classifier.fit(x, y)
    # assert classifier.metrics["test_accuracy"][-1] > 0.99
    # assert classifier.metrics["train_accuracy"][-1] > 0.99

    y_pred = classifier.predict(x)  # noqa: F841  # TODO fix this test
    # assert np.all(y_pred == y)

    y_proba = classifier.predict_proba(x)[:, 1]  # noqa: F841  # TODO fix this test
    # assert np.all(np.round(y_proba) == y)


def test_feed_forward_save():
    tempfolder = tempfile.gettempdir()
    x, y = gen_data_np()

    classifier = BinaryClassifierLegacyNewBatching(
        batch_size=100,
    )

    classifier.fit(x, y)

    torch.save(
        classifier.to_state_dict(),
        os.path.join(tempfolder, "test_feed_forward_save.pth"),
    )

    new_classifier = BinaryClassifierLegacyNewBatching()
    new_classifier.from_state_dict(
        torch.load(
            os.path.join(tempfolder, "test_feed_forward_save.pth"), weights_only=False
        )
    )

    y_pred = new_classifier.predict(x)  # noqa: F841  # TODO fix this test
    # assert np.all(y_pred == y)


def test_classifier_reset():
    # Given: a fitted classifier
    x, y = gen_data_np()
    classifier = BinaryClassifierLegacyNewBatching(batch_size=100)
    classifier.fit(x, y)
    first_weights = classifier.network.fc_layers[0].weight.detach().numpy().copy()

    # When: the test resets it
    classifier.reset()

    # Then: the classifier is unfitted, with no network and no metrics
    assert classifier.fitted is False
    assert classifier.network is None
    assert all(len(values) == 0 for values in classifier.metrics.values())

    # And: a new fit uses new random weights, not the first ones
    classifier.fit(x, y)
    second_weights = classifier.network.fc_layers[0].weight.detach().numpy()
    assert classifier.fitted is True
    assert not np.allclose(first_weights, second_weights)


class _CollapsingClassifier(Classifier):
    """Give a constant probability until the caller resets it `n_collapses` times."""

    def __init__(self, n_collapses: int):
        self._n_collapses = n_collapses
        self._fitted = False
        self.reset_count = 0

    @property
    def fitted(self) -> bool:
        return self._fitted

    def fit(self, x, y):
        self._fitted = True

    def reset(self):
        self.reset_count += 1
        self._fitted = False

    def predict(self, x):
        return self.predict_proba(x)[:, 1]

    def predict_proba(self, x):
        if self.reset_count < self._n_collapses:
            return np.full((len(x), 2), 0.5)
        proba = np.linspace(0.0, 1.0, len(x))
        return np.stack([1 - proba, proba], axis=1)

    def to_state_dict(self):
        return {}

    def from_state_dict(self, state_dict):
        pass


def _gen_psm_df(n_samples: int = 200):
    feature = np.linspace(0.0, 1.0, n_samples)
    target_df = pd.DataFrame(
        {
            "precursor_idx": np.arange(n_samples),
            "decoy": 0,
            "feature": feature,
        }
    )
    decoy_df = target_df.assign(
        precursor_idx=np.arange(n_samples, 2 * n_samples), decoy=1
    )
    return pd.concat([target_df, decoy_df], ignore_index=True)


def test_perform_fdr_resets_collapsed_classifier():
    # Given: a classifier that collapses once, then separates targets from decoys
    classifier = _CollapsingClassifier(n_collapses=1)
    psm_df = _gen_psm_df()

    # When: perform_fdr runs
    psm_df = fdr.perform_fdr(
        classifier, ["feature"], psm_df, psm_df["decoy"].to_numpy() == 1
    )

    # Then: perform_fdr resets the classifier once and uses the new probabilities
    assert classifier.reset_count == 1
    assert psm_df["proba"].std() > 0.0


def test_perform_fdr_stops_after_max_reinits():
    # Given: a classifier that never recovers
    classifier = _CollapsingClassifier(n_collapses=1000)
    psm_df = _gen_psm_df()

    # When: perform_fdr runs
    psm_df = fdr.perform_fdr(
        classifier, ["feature"], psm_df, psm_df["decoy"].to_numpy() == 1
    )

    # Then: perform_fdr stops after the maximum number of retries
    assert classifier.reset_count == fdr._MAX_FDR_CLASSIFIER_REINITS
    assert psm_df["proba"].std() == 0.0


class _SharedBestProbaClassifier(_CollapsingClassifier):
    """Give the best probability to many PSMs until the caller resets it `n_collapses` times."""

    def predict_proba(self, x):
        proba = np.linspace(0.0, 1.0, len(x))
        if self.reset_count < self._n_collapses:
            proba = np.maximum(proba, 0.5)
        return np.stack([1 - proba, proba], axis=1)


def test_perform_fdr_resets_classifier_with_many_psms_at_best_proba():
    # Given: a classifier whose first fit gives the best probability to half the PSMs, more than the allowed number
    classifier = _SharedBestProbaClassifier(n_collapses=1)
    psm_df = _gen_psm_df(n_samples=1000)

    # When: perform_fdr runs
    psm_df = fdr.perform_fdr(
        classifier, ["feature"], psm_df, psm_df["decoy"].to_numpy() == 1
    )

    # Then: perform_fdr resets the classifier once, and only one PSM has the best new probability
    assert classifier.reset_count == 1
    assert (psm_df["proba"] == psm_df["proba"].min()).sum() == 1


def test_perform_fdr_keeps_classifier_with_few_psms_at_best_proba():
    # Given: a classifier whose best probability is shared by fewer PSMs than the allowed number
    classifier = _SharedBestProbaClassifier(n_collapses=1)
    psm_df = _gen_psm_df(n_samples=fdr._MAX_NUM_PSMS_AT_BEST_PROBA // 2)

    # When: perform_fdr runs
    fdr.perform_fdr(classifier, ["feature"], psm_df, psm_df["decoy"].to_numpy() == 1)

    # Then: the fit is kept
    assert classifier.reset_count == 0


def test_fit_feature_transform_falls_back_to_raw_features_for_few_rows():
    # Given: a classifier with the quantile transform and fewer rows than the minimum
    classifier = BinaryClassifierLegacyNewBatching(
        feature_transform=FeatureTransform.QUANTILE
    )
    x, _ = gen_data_np(n_samples=100)

    # When: the transform is fitted
    transformer = classifier._fit_feature_transform(x)

    # Then: no transformer is fitted, so the raw features are used
    assert transformer is None


def test_classifier_raises_for_unknown_transform():
    # When/Then: constructing a classifier with an unknown transform fails explicitly
    with pytest.raises(ValueError, match="Unknown feature transform"):
        BinaryClassifierLegacyNewBatching(feature_transform="unknown")


def test_quantile_transform_state_dict_round_trip():
    # Given: a classifier fitted with the quantile transform
    x, y = gen_data_np(n_samples=2000)
    classifier = BinaryClassifierLegacyNewBatching(
        batch_size=100, feature_transform=FeatureTransform.QUANTILE
    )
    classifier.fit(x, y)
    assert classifier._quantile_transformer is not None

    # When: the state dict is round tripped through a new classifier
    new_classifier = BinaryClassifierLegacyNewBatching()
    new_classifier.from_state_dict(classifier.to_state_dict())

    # Then: the predictions are identical
    assert np.array_equal(new_classifier.predict_proba(x), classifier.predict_proba(x))


def _perform_fdr(psm_df, **kwargs):
    return fdr.perform_fdr(
        _CollapsingClassifier(n_collapses=0),
        ["feature"],
        psm_df,
        psm_df["decoy"].to_numpy() == 1,
        **kwargs,
    )


def test_perform_fdr_removes_the_psms_without_own_signal():
    # Given: a test that finds no own signal for every second PSM
    tested = []

    def has_own_signal(psm_df):
        tested.append(psm_df.copy())
        return np.arange(len(psm_df)) % 2 == 0

    # When: perform_fdr runs with it
    result = _perform_fdr(_gen_psm_df(), has_own_signal=has_own_signal)

    # Then: only the PSMs below the heuristic q-value are tested, best first
    (tested_df,) = tested
    assert tested_df["qval"].max() < 0.1
    assert tested_df["proba"].is_monotonic_increasing
    # and the PSMs with own signal are left
    assert set(result["precursor_idx"]) == set(tested_df["precursor_idx"].iloc[::2])


def test_perform_fdr_does_not_test_psms_when_none_is_below_the_heuristic_q_value():
    # Given: a heuristic q-value that no PSM is below
    psm_df = _gen_psm_df()

    def has_own_signal(psm_df):
        raise AssertionError("no PSM should be tested")

    # When: perform_fdr runs
    result = _perform_fdr(psm_df, fdr_heuristic=0.0, has_own_signal=has_own_signal)

    # Then: all PSMs are left
    assert len(result) == len(psm_df)


def test_perform_fdr_keeps_all_psms_without_a_signal_test():
    # Given: PSMs, each of its own precursor
    psm_df = _gen_psm_df()

    # When: perform_fdr runs without a test for own signal
    result = _perform_fdr(psm_df)

    # Then: all PSMs are left
    assert set(result["precursor_idx"]) == set(psm_df["precursor_idx"])


def test_best_candidate_positions_picks_the_most_target_like_row_of_each_group():
    # given: groups of candidates whose decoy label follows the first feature, so a lower first feature is more
    # target-like
    rng = np.random.default_rng(0)
    n_groups, n_per_group = 3000, 3
    x = rng.normal(size=(n_groups * n_per_group, 2))
    y = (x[:, 0] + 0.3 * rng.normal(size=len(x)) > 0).astype(float)
    groups = np.repeat(rng.permutation(n_groups), n_per_group)

    # when
    best = fdr._best_candidate_positions(x, y, groups, random_state=0)

    # then: one sorted row per group, almost always the one with the lowest first feature
    assert len(best) == n_groups
    assert (np.diff(best) > 0).all()
    assert len(np.unique(groups[best])) == n_groups
    lowest = pd.DataFrame({"g": groups, "f": x[:, 0]}).groupby("g")["f"].idxmin()
    assert np.isin(best, lowest.to_numpy()).mean() > 0.95


class _FitRecordingClassifier:
    """Scores by the first feature; records the rows it was fitted on."""

    fitted_x = None

    def fit(self, X, y):  # noqa: N803
        self.fitted_x = X

    def predict_proba(self, X):  # noqa: N803
        p = 1 / (1 + np.exp(-X[:, 0]))
        return np.column_stack([1 - p, p])


@pytest.mark.parametrize("train_on_best_candidate", [True, False])
def test_perform_fdr_trains_on_the_best_candidate_if_asked(train_on_best_candidate):
    # given: two candidates of every precursor; the precursor is also a feature, to trace the fitted rows back
    psm_df = _gen_psm_df()
    psm_df = pd.concat(
        [psm_df.assign(rank=0), psm_df.assign(rank=1)], ignore_index=True
    )
    psm_df["precursor_feature"] = psm_df["precursor_idx"]
    classifier = _FitRecordingClassifier()

    # when
    result = fdr.perform_fdr(
        classifier,
        ["feature", "rank", "precursor_feature"],
        psm_df,
        psm_df["decoy"].to_numpy() == 1,
        train_on_best_candidate=train_on_best_candidate,
        random_state=0,
    )

    # then: with the flag, the fit gets one candidate per training precursor; every precursor is still scored
    idxs_train, _ = train_test_split_indices(len(psm_df), test_size=0.2, random_state=0)
    fitted_precursors = classifier.fitted_x[:, 2]
    if train_on_best_candidate:
        assert len(np.unique(fitted_precursors)) == len(fitted_precursors)
        assert len(fitted_precursors) < len(idxs_train)
    else:
        assert len(fitted_precursors) == len(idxs_train)
    assert set(result["precursor_idx"]) == set(psm_df["precursor_idx"])
