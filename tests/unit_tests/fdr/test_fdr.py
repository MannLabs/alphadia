import os
import tempfile
import weakref
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
import torch
from alphadia_search_rs import (
    fdr_cross_fit_folds,
    fdr_mlp_fit,
    fdr_mlp_predict,
    fdr_quantile_fit,
    fdr_quantile_transform,
)
from sklearn.preprocessing import StandardScaler

from alphadia.constants.keys import FeatureTransform
from alphadia.fdr import fdr
from alphadia.fdr.classifiers import (
    _MIN_ROWS_FOR_QUANTILE_TRANSFORM,
    _N_QUANTILES,
    BinaryClassifierLegacyNewBatching,
    Classifier,
)
from alphadia.fdr.rust_classifier import RustMLPClassifier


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


class _InputRecordingClassifier(_CollapsingClassifier):
    """Record the features that the classifier scores."""

    def predict_proba(self, x):
        self.scored_x = x.copy()
        return super().predict_proba(x)


@pytest.mark.parametrize("n_samples", [200, 2])
def test_perform_fdr_scores_the_complete_rows_with_the_targets_first(n_samples):
    # Given: targets and decoys in alternate rows, a decoy without a feature value, and a column that is no feature
    psm_df = _gen_psm_df(n_samples=n_samples)
    psm_df = psm_df.iloc[
        np.ravel(
            np.column_stack([np.arange(n_samples), np.arange(n_samples, 2 * n_samples)])
        )
    ].reset_index(drop=True)
    psm_df.loc[1, "feature"] = np.nan
    psm_df["annotation"] = "P" + psm_df["precursor_idx"].astype(str)
    classifier = _InputRecordingClassifier(n_collapses=0)
    decoy_mask = psm_df["decoy"].to_numpy() == 1

    # When: perform_fdr runs, with enough PSMs for a classifier and with too few
    result = fdr.perform_fdr(classifier, ["feature"], psm_df, decoy_mask)

    # Then: the rows with all features are kept, the targets first, with all columns
    expected_order = np.concatenate(
        [np.flatnonzero(~decoy_mask), np.flatnonzero(decoy_mask)[1:]]
    )
    if n_samples > 2:  # noqa: PLR2004 # the smallest table with a classifier
        np.testing.assert_array_equal(
            classifier.scored_x[:, 0], psm_df["feature"].to_numpy()[expected_order]
        )
        assert set(result["_decoy"]) == {0.0, 1.0}
        assert (result["_decoy"] == result["decoy"]).all()
    else:
        assert (
            result["precursor_idx"].tolist()
            == psm_df["precursor_idx"].to_numpy()[expected_order].tolist()
        )
    assert (result["annotation"] == "P" + result["precursor_idx"].astype(str)).all()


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


# fragment competition runs only with DIA data; the mock below never reads it
_DIA_DATA = MagicMock(name="dia_data")


def _run_perform_fdr_with_mocked_competition(**fragment_kwargs):
    """Run perform_fdr with compete_for_fragments replaced by a pass-through mock.

    The competition itself is tested in alphadia-search-rs; this only checks which
    fragments perform_fdr hands to it.
    """
    psm_df = _gen_psm_df()
    with patch.object(
        fdr, "compete_for_fragments", side_effect=lambda psm_df, *_: psm_df
    ) as mock_compete:
        fdr.perform_fdr(
            _CollapsingClassifier(n_collapses=0),
            ["feature"],
            psm_df,
            psm_df["decoy"].to_numpy() == 1,
            dia_data=_DIA_DATA,
            **fragment_kwargs,
        )
    return mock_compete


def test_perform_fdr_competes_for_the_given_fragments():
    # Given: fragments
    df_fragments = pd.DataFrame()

    # When: perform_fdr runs
    mock_compete = _run_perform_fdr_with_mocked_competition(df_fragments=df_fragments)

    # Then: they go to the competition
    assert mock_compete.call_args.args[1] is df_fragments


def test_feature_matrix_has_contiguous_rows_in_the_given_order():
    psm_df = pd.DataFrame(
        {"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0], "other": ["x", "y", "z"]}
    )

    x = fdr._feature_matrix(psm_df, ["b", "a"], np.array([2, 0]))

    np.testing.assert_array_equal(x, np.array([[6, 3], [4, 1]], dtype=np.float32))
    assert x.dtype == np.float32
    assert x.flags.c_contiguous


def test_best_candidate_mask_does_not_keep_the_scaled_features():
    scaled = []

    class Scaler(StandardScaler):
        def transform(self, x):
            x_scaled = super().transform(x)
            scaled.append(weakref.ref(x_scaled))
            return x_scaled

    rng = np.random.default_rng(0)
    y = np.repeat([0.0, 1.0], 100)
    x = (rng.normal(size=(200, 3)) + y[:, None]).astype(np.float32)

    with patch.object(fdr, "StandardScaler", Scaler):
        fdr._best_candidate_mask(x, y, np.arange(200) // 2, random_state=0)

    assert [copy() for copy in scaled] == [None]


def test_best_candidate_mask_picks_the_most_target_like_row_of_each_group():
    # given: groups of candidates whose decoy label follows the first feature, so a lower first feature is more
    # target-like
    rng = np.random.default_rng(0)
    n_groups, n_per_group = 3000, 3
    x = rng.normal(size=(n_groups * n_per_group, 2))
    y = (x[:, 0] + 0.3 * rng.normal(size=len(x)) > 0).astype(float)
    groups = np.repeat(rng.permutation(n_groups), n_per_group)

    # when
    mask = fdr._best_candidate_mask(x, y, groups, random_state=0)

    # then: one row per group, almost always the one with the lowest first feature
    assert len(np.unique(groups[mask])) == mask.sum() == n_groups
    lowest = pd.DataFrame({"g": groups, "f": x[:, 0]}).groupby("g")["f"].idxmin()
    assert mask[lowest.to_numpy()].mean() > 0.95


class _CrossFitRecorder:
    """Scores by the first feature, after `n_collapses` collapsed cross-fits; records the arguments of the last one."""

    def __init__(self, n_collapses: int = 0):
        self.n_collapses = n_collapses
        self.reset_count = 0

    def cross_fit(self, x, y, folds, n_folds, fit_mask):
        self.x, self.y, self.folds, self.fit_mask = x.copy(), y, folds, fit_mask
        proba = 1 / (1 + np.exp(-x[:, 0]))
        # only one fold collapses
        return np.where(folds == 0, 0.5, proba) if self._collapses() else proba

    def _collapses(self):
        return self.reset_count < self.n_collapses

    def reset(self):
        self.reset_count += 1


def _gen_candidate_df() -> pd.DataFrame:
    """Two candidates of every precursor, in mixed order; the precursor is also a feature, to trace the rows back."""
    psm_df = _gen_psm_df()
    psm_df["elution_group_idx"] = psm_df["precursor_idx"] % (len(psm_df) // 2)
    psm_df["channel"] = 0
    psm_df = pd.concat(
        [psm_df.assign(rank=0), psm_df.assign(rank=1)], ignore_index=True
    ).sample(frac=1, random_state=0)
    return psm_df.assign(precursor_feature=psm_df["precursor_idx"])


def _run_cross_fit_fdr(classifier, psm_df, **kwargs):
    kwargs = {"n_folds": 5, "competitive": True, "random_state": 0} | kwargs
    return fdr.perform_cross_fit_fdr(
        classifier, ["feature", "rank", "precursor_feature"], psm_df, **kwargs
    )


@pytest.mark.parametrize("train_on_best_candidate", [True, False])
@pytest.mark.parametrize("n_folds", [1, 5])
def test_perform_cross_fit_fdr_keeps_elution_groups_in_a_fold_and_masks_the_rows_to_fit(
    n_folds, train_on_best_candidate
):
    # Given: a target and a decoy precursor per elution group, with two candidates each
    psm_df = _gen_candidate_df()
    classifier = _CrossFitRecorder()

    # When: the FDR is cross-fitted
    result = _run_cross_fit_fdr(
        classifier,
        psm_df,
        n_folds=n_folds,
        train_on_best_candidate=train_on_best_candidate,
    )

    # Then: labels and folds belong to the rows of x, and all rows of an elution group are in one of the folds
    precursor_idx = classifier.x[:, 2].astype(int)
    n_groups = psm_df["elution_group_idx"].nunique()
    np.testing.assert_array_equal(classifier.y, precursor_idx >= n_groups)
    folds = pd.Series(classifier.folds).groupby(precursor_idx % n_groups)
    assert (folds.nunique() == 1).all()
    assert set(classifier.folds) == set(range(n_folds))
    # and the fit gets all candidates or one per precursor, with one fold among 80 % of the rows
    fitted = precursor_idx[classifier.fit_mask]
    if train_on_best_candidate:
        assert len(set(fitted)) == len(fitted)
    if n_folds > 1:
        assert len(fitted) == len(psm_df) // (2 if train_on_best_candidate else 1)
        assert set(fitted) == set(psm_df["precursor_idx"])
    elif not train_on_best_candidate:
        assert len(fitted) == int(0.8 * len(psm_df))

    # and the best PSM of every elution group is returned
    assert sorted(result["elution_group_idx"]) == list(range(n_groups))


@pytest.mark.parametrize(
    ("n_collapses", "n_resets"),
    [(0, 0), (1, 1), (9, fdr._MAX_FDR_CLASSIFIER_REINITS)],
)
def test_perform_cross_fit_fdr_starts_again_if_a_fold_collapses(n_collapses, n_resets):
    # Given: a classifier with a collapsed fold in its first cross-fits
    classifier = _CrossFitRecorder(n_collapses)

    # When: the FDR is cross-fitted
    _run_cross_fit_fdr(classifier, _gen_candidate_df())

    # Then: it starts again from scratch until no fold collapses, up to the maximum number of retries
    assert classifier.reset_count == n_resets


def test_perform_cross_fit_fdr_gets_the_fragments_of_the_competing_psms():
    # Given: a provider of fragments
    provider = MagicMock(name="provider")

    # When: the FDR is cross-fitted with fragment competition
    with patch.object(
        fdr, "compete_for_fragments", side_effect=lambda psm_df, *_: psm_df
    ) as mock_compete:
        _run_cross_fit_fdr(
            _CrossFitRecorder(),
            _gen_candidate_df(),
            fragment_provider=provider,
            dia_data=_DIA_DATA,
        )

    # Then: the provider is asked once, only for the PSMs that compete, and its fragments go to the competition
    provider.assert_called_once()
    assert provider.call_args.args[0] is mock_compete.call_args.args[0]
    assert mock_compete.call_args.args[1] is provider.return_value


def test_perform_cross_fit_fdr_keeps_the_psms_with_own_signal():
    # Given: a test for own signal that keeps every second PSM
    tested = []

    def resolve_shared_signal(psm_df):
        tested.append(psm_df)
        return psm_df.iloc[::2]

    # When: the FDR is cross-fitted with it, and with the inputs of the fragment competition
    with patch.object(fdr, "compete_for_fragments") as mock_compete:
        result = _run_cross_fit_fdr(
            _CrossFitRecorder(),
            _gen_candidate_df(),
            fragment_provider=MagicMock(),
            dia_data=_DIA_DATA,
            resolve_shared_signal=resolve_shared_signal,
            fdr_heuristic=np.inf,
        )

    # Then: it takes the place of the competition, gets the PSMs best first, and only the PSMs it returns are left
    mock_compete.assert_not_called()
    (tested_df,) = tested
    assert tested_df["proba"].is_monotonic_increasing
    kept = set(tested_df.iloc[::2]["precursor_idx"])
    assert set(result["precursor_idx"]) <= kept


def test_perform_cross_fit_fdr_with_one_fold_matches_perform_fdr():
    # Given: the candidates of three calibration rounds, each with more PSMs than the last, and a network per path
    psm_df = _gen_candidate_df()
    columns = ["feature", "rank"]
    by_split, by_fold = _SingleFit(random_state=1), RustMLPClassifier(random_state=1)

    for n_rows in (600, 1200, len(psm_df)):
        # When: both paths perform the FDR, training their network further
        batch = psm_df.iloc[:n_rows]
        kwargs = {"competitive": True, "random_state": n_rows}
        expected = fdr.perform_fdr(
            by_split, columns, batch, batch["decoy"].to_numpy() == 1, **kwargs
        )
        result = fdr.perform_cross_fit_fdr(by_fold, columns, batch, n_folds=1, **kwargs)

        # Then: the PSMs, probabilities and q-values are identical
        pd.testing.assert_frame_equal(
            result.reset_index(drop=True), expected.reset_index(drop=True)
        )


class _SingleFit(RustMLPClassifier):
    """The separate fit and prediction that `perform_fdr` calls, from the functions of a single network."""

    def fit(self, x, y):
        x = np.ascontiguousarray(x, dtype=np.float32)
        seed = int(self._np_rng.integers(0, 2**31))
        self._quantiles = (
            fdr_quantile_fit(x, n_quantiles=_N_QUANTILES, seed=seed)
            if len(x) >= _MIN_ROWS_FOR_QUANTILE_TRANSFORM
            else None
        )
        self._params = fdr_mlp_fit(
            self._transform(x),
            np.ascontiguousarray(y, dtype=np.float32),
            hidden_layers=self.layers,
            epochs=self.epochs,
            batch_size=self.batch_size,
            learning_rate=self.learning_rate,
            weight_decay=self.weight_decay,
            seed=seed,
            params=self._params,
            cosine_schedule=False,
            average_last_epoch=True,
        )

    def predict_proba(self, x):
        x = self._transform(np.ascontiguousarray(x, dtype=np.float32))
        logit = fdr_mlp_predict(x, hidden_layers=self.layers, params=self._params)
        proba = 1 / (1 + np.exp(-logit.astype(np.float64)))
        return np.stack([1 - proba, proba], axis=1)

    def _transform(self, x):
        if self._quantiles is None:
            return x
        return fdr_quantile_transform(x, self._quantiles, mid_rank_bounds=True)


def _gen_cross_fit_rows(n_rows: int = 6000):
    """Two separable classes with one group per pair of rows, in 3 folds."""
    x, y = gen_data_np(n_samples=n_rows // 2)
    # int64 on every platform: the default integer of numpy 1 is int32 on Windows
    groups = np.arange(len(x), dtype=np.int64) // 2
    folds = fdr_cross_fit_folds(groups, 3)
    return x, y, folds


@pytest.mark.parametrize("n_rows", [6000, 600])  # with and without quantile transform
def test_rust_classifier_does_not_fit_on_the_fold_it_scores(n_rows):
    # Given: rows in 3 folds, and the same rows with the labels of fold 0 swapped
    x, y, folds = _gen_cross_fit_rows(n_rows)
    y_swapped = np.where(folds == 0, 1 - y, y)
    fit_mask = np.ones(len(x), dtype=bool)

    # When: both are cross-fitted twice, so that the second call trains the networks of the first further
    first, second = (
        [classifier.cross_fit(x, labels, folds, 3, fit_mask) for _ in range(2)]
        for classifier, labels in (
            (RustMLPClassifier(random_state=1), y),
            (RustMLPClassifier(random_state=1), y_swapped),
        )
    )

    # Then: the probabilities of fold 0 do not depend on its labels, those of the other folds do
    for proba, proba_swapped in zip(first, second, strict=True):
        np.testing.assert_array_equal(proba[folds == 0], proba_swapped[folds == 0])
        assert not np.array_equal(proba[folds == 1], proba_swapped[folds == 1])
    assert not np.array_equal(first[0], first[1])


def test_rust_classifier_starts_from_scratch_after_a_reset():
    # Given: a fitted classifier
    x, y, folds = _gen_cross_fit_rows()
    fit_mask = np.ones(len(x), dtype=bool)
    classifier = RustMLPClassifier(random_state=1)
    classifier.cross_fit(x, y, folds, 3, fit_mask)

    # When: it is reset
    classifier.reset()

    # Then: it can be fit in another number of folds
    proba = classifier.cross_fit(x, y, np.zeros_like(folds), 1, fit_mask)
    assert proba.shape == (len(x),)


def test_assign_q_values_returns_the_best_psms_up_to_the_maximum_q_value():
    # Given: two candidates of precursor 1, a decoy and a poor target, in another row order than their scores
    psm_df = pd.DataFrame(
        {
            "precursor_idx": [3, 1, 1, 2],
            "feature": [30.0, 10.0, 11.0, 20.0],
            "proba": 0.5,
        },
        index=[5, 6, 7, 8],
    )
    row_order = np.array([1, 2, 0, 3])
    kwargs = {
        "group_columns": ["precursor_idx"],
        "fragment_provider": None,
        "dia_data": None,
        "fdr_heuristic": 0.1,
    }
    proba, is_decoy = np.array([0.2, 0.1, 0.9, 0.4]), np.array([0, 0, 0, 1])

    # When: the q-values are assigned with and without a maximum
    all_df = fdr._assign_q_values(psm_df, row_order, proba, is_decoy, **kwargs)
    best_df = fdr._assign_q_values(
        psm_df, row_order, proba, is_decoy, max_qval=0.4, **kwargs
    )

    # Then: the best candidate of each precursor stays with its features, and the input is unchanged
    assert all_df["precursor_idx"].tolist() == [1, 2, 3]
    assert all_df["feature"].tolist() == [11.0, 20.0, 30.0]
    assert all_df["proba"].tolist() == [0.1, 0.4, 0.9]
    assert all_df["qval"].tolist() == [0.0, 0.5, 0.5]
    pd.testing.assert_frame_equal(best_df, all_df.iloc[:1])
    assert psm_df["proba"].eq(0.5).all()
