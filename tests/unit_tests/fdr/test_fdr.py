import os
import tempfile
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
import torch

from alphadia.constants.keys import FeatureTransform
from alphadia.fdr import fdr
from alphadia.fdr.classifiers import BinaryClassifierLegacyNewBatching, Classifier
from alphadia.fdr.rust_classifier import RustMLPClassifier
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
        fdr, "compete_for_fragments", side_effect=lambda psm_df, *_, **__: psm_df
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


def test_perform_fdr_quantifies_fragments_on_demand_for_the_competing_psms():
    # Given: a provider instead of fragments
    provider = MagicMock(name="provider")

    # When: perform_fdr runs
    mock_compete = _run_perform_fdr_with_mocked_competition(fragment_provider=provider)

    # Then: the provider is asked once, only for the PSMs below the heuristic q-value
    provider.assert_called_once()
    requested_psms = provider.call_args.args[0]
    assert len(requested_psms) > 0
    assert requested_psms["qval"].max() < 0.1
    # and its fragments go to the competition
    assert mock_compete.call_args.args[1] is provider.return_value


def test_perform_fdr_prefers_given_fragments_over_the_provider():
    # Given: fragments up front, and a provider
    df_fragments = pd.DataFrame()
    provider = MagicMock(name="provider")

    # When: perform_fdr runs with both
    mock_compete = _run_perform_fdr_with_mocked_competition(
        df_fragments=df_fragments, fragment_provider=provider
    )

    # Then: the given fragments go to the competition, and the provider is not asked
    provider.assert_not_called()
    assert mock_compete.call_args.args[1] is df_fragments


def test_perform_fdr_passes_the_near_tie_settings_to_the_competition():
    # Given: a near-tie ratio and a group lookup
    tie_group_of = MagicMock(name="tie_group_of")

    # When: perform_fdr runs with fragments
    mock_compete = _run_perform_fdr_with_mocked_competition(
        df_fragments=pd.DataFrame(),
        competition_tie_ratio=5.0,
        competition_tie_group_of=tie_group_of,
    )

    # Then: the competition gets both
    assert mock_compete.call_args.kwargs == {
        "tie_ratio": 5.0,
        "tie_group_of": tie_group_of,
    }


def test_perform_fdr_has_no_near_tie_rule_without_near_tie_settings():
    # When: perform_fdr runs with fragments and without near-tie settings (the ratio of a search is in the config)
    mock_compete = _run_perform_fdr_with_mocked_competition(df_fragments=pd.DataFrame())

    # Then: the competition keeps every winner
    assert mock_compete.call_args.kwargs == {"tie_ratio": 1.0, "tie_group_of": None}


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


def _gen_candidates(n_groups: int = 3000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Three candidates per group in random group order; the decoy label follows the first feature."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(n_groups * 3, 2))
    y = (x[:, 0] + 0.3 * rng.normal(size=len(x)) > 0).astype(float)
    groups = np.repeat(rng.permutation(n_groups), 3)
    return x, y, groups


def _every_second_group(groups: np.ndarray) -> np.ndarray:
    """The rows of the groups with an even number, as an example of the training rows of a fold."""
    return np.flatnonzero(groups % 2 == 0)


def test_best_candidate_idxs_from_subsample_fits_on_all_rows_if_they_are_few():
    # given: fewer rows than the logistic regression may be fit on
    x, y, groups = _gen_candidates()
    idxs = _every_second_group(groups)
    assert len(idxs) < fdr._BEST_CANDIDATE_MAX_FIT_ROWS

    # when
    best = fdr._best_candidate_idxs_from_subsample(x, y, groups, idxs, random_state=0)

    # then: the same rows as from a logistic regression on a copy of these rows
    expected = idxs[
        fdr._best_candidate_positions(x[idxs], y[idxs], groups[idxs], random_state=0)
    ]
    np.testing.assert_array_equal(best, expected)


def test_best_candidate_idxs_from_subsample_fits_on_a_subsample_of_many_rows():
    # given: more rows than the logistic regression may be fit on
    x, y, groups = _gen_candidates()
    idxs = _every_second_group(groups)

    # when
    with (
        patch.object(fdr, "_BEST_CANDIDATE_MAX_FIT_ROWS", 500),
        patch.object(
            fdr, "_fit_best_candidate_model", wraps=fdr._fit_best_candidate_model
        ) as mock_fit,
    ):
        best = fdr._best_candidate_idxs_from_subsample(
            x, y, groups, idxs, random_state=0
        )
        fitted_x = mock_fit.call_args.args[0]

    # then: the fit gets 500 different rows, all of them among the given rows
    fitted_rows = np.flatnonzero((x[:, None] == fitted_x[None]).all(axis=2).any(axis=1))
    assert len(fitted_x) == len(fitted_rows) == 500
    assert np.isin(fitted_rows, idxs).all()
    # and every group of the given rows gets one row, almost always the one with the lowest first feature
    assert (np.diff(best) > 0).all()
    np.testing.assert_array_equal(np.sort(groups[best]), np.unique(groups[idxs]))
    lowest = pd.DataFrame({"g": groups, "f": x[:, 0]}).groupby("g")["f"].idxmin()
    assert np.isin(best, lowest.to_numpy()).mean() > 0.95


def test_best_candidate_idxs_from_subsample_draws_the_subsample_from_the_random_state():
    # given
    x, y, groups = _gen_candidates()
    idxs = _every_second_group(groups)

    def _fitted_x_and_best(random_state: int) -> tuple[np.ndarray, np.ndarray]:
        with (
            patch.object(fdr, "_BEST_CANDIDATE_MAX_FIT_ROWS", 500),
            patch.object(
                fdr, "_fit_best_candidate_model", wraps=fdr._fit_best_candidate_model
            ) as mock_fit,
        ):
            best = fdr._best_candidate_idxs_from_subsample(
                x, y, groups, idxs, random_state
            )
        return mock_fit.call_args.args[0], best

    # when
    fitted_x, best = _fitted_x_and_best(random_state=0)
    fitted_x_again, best_again = _fitted_x_and_best(random_state=0)
    fitted_x_other, _ = _fitted_x_and_best(random_state=1)

    # then: the same random state gives the same subsample and the same best candidates, another one another subsample
    np.testing.assert_array_equal(fitted_x, fitted_x_again)
    np.testing.assert_array_equal(best, best_again)
    assert not np.array_equal(fitted_x, fitted_x_other)


@pytest.mark.parametrize("chunk_rows", [1, 7, 1500, 4499, 4500, 4501])
def test_best_candidate_idxs_from_subsample_does_not_depend_on_the_chunks(chunk_rows):
    # given: 4500 rows, scored in chunks that divide them, leave a rest, or hold all of them
    x, y, groups = _gen_candidates()
    idxs = _every_second_group(groups)
    assert len(idxs) == 4500
    in_one_chunk = fdr._best_candidate_idxs_from_subsample(
        x, y, groups, idxs, random_state=0
    )

    # when
    with patch.object(fdr, "_BEST_CANDIDATE_CHUNK_ROWS", chunk_rows):
        best = fdr._best_candidate_idxs_from_subsample(
            x, y, groups, idxs, random_state=0
        )

    # then
    np.testing.assert_array_equal(best, in_one_chunk)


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


def test_assign_folds_keeps_groups_together_and_balances_the_folds():
    # given: 300 groups of 1 to 4 rows in random row order
    rng = np.random.default_rng(0)
    groups = rng.permutation(np.repeat(np.arange(300), rng.integers(1, 5, size=300)))

    # when
    folds = fdr._assign_folds(groups, n_folds=3, random_state=0)

    # then: every group lies in one fold and every fold has a third of the groups
    fold_of_group = pd.DataFrame({"group": groups, "fold": folds}).groupby("group")
    assert (fold_of_group["fold"].nunique() == 1).all()
    assert fold_of_group["fold"].first().value_counts().to_dict() == {
        0: 100,
        1: 100,
        2: 100,
    }


def test_assign_folds_depends_only_on_the_random_state():
    # given
    groups = np.repeat(np.arange(300), 2)

    # when
    folds = fdr._assign_folds(groups, n_folds=3, random_state=0)

    # then
    np.testing.assert_array_equal(
        folds, fdr._assign_folds(groups, n_folds=3, random_state=0)
    )
    assert (folds != fdr._assign_folds(groups, n_folds=3, random_state=1)).any()


@pytest.mark.parametrize("n_folds", [2, 5])
def test_assign_folds_spreads_the_groups_over_the_given_number_of_folds(n_folds):
    # given
    groups = np.repeat(np.arange(300), 2)

    # when
    folds = fdr._assign_folds(groups, n_folds=n_folds, random_state=0)

    # then: every fold has the same number of groups
    np.testing.assert_array_equal(
        np.bincount(folds[::2]), np.full(n_folds, 300 // n_folds)
    )


class _RowRecordingClassifier(Classifier):
    """Scores by the first feature. Records the last feature of the rows of each fit and of the rows it scored then.

    The copies of a classifier record into the same list, so the classifier that is passed to `perform_fdr` holds the
    calls of all folds.
    """

    def __init__(self):
        self.calls = []
        self._fitted_rows = None

    def __deepcopy__(self, memo):
        copy = type(self)()
        copy.calls = self.calls
        return copy

    @property
    def fitted(self) -> bool:
        return self._fitted_rows is not None

    def fit(self, x, y):
        self._fitted_rows = x[:, -1]

    def reset(self):
        self._fitted_rows = None

    def predict(self, x):
        return self.predict_proba(x)[:, 1] > 0.5

    def predict_proba(self, x):
        self.calls.append((self._fitted_rows, x[:, -1]))
        p = 1 / (1 + np.exp(-x[:, 0]))
        return np.column_stack([1 - p, p])

    def to_state_dict(self):
        return {}

    def from_state_dict(self, state_dict):
        pass


def _gen_elution_group_psm_df(n_elution_groups: int = 300) -> pd.DataFrame:
    """Two candidates of a target and of its decoy per elution group, the targets with the lower feature."""
    rng = np.random.default_rng(0)
    psm_df = pd.DataFrame(
        {
            "elution_group_idx": np.repeat(np.arange(n_elution_groups), 4),
            "decoy": np.tile([0, 0, 1, 1], n_elution_groups),
            "rank": np.tile([0, 1, 0, 1], n_elution_groups),
        }
    )
    psm_df["precursor_idx"] = 2 * psm_df["elution_group_idx"] + psm_df["decoy"]
    psm_df["feature"] = rng.normal(size=len(psm_df)) + 2 * psm_df["decoy"]
    psm_df["elution_group_feature"] = psm_df["elution_group_idx"].astype(float)
    psm_df["precursor_feature"] = psm_df["precursor_idx"].astype(float)
    return psm_df


def test_perform_fdr_cross_fit_scores_every_elution_group_without_fitting_on_it():
    # given: the elution group is the last feature, to trace the rows of each fit and each scoring back
    psm_df = _gen_elution_group_psm_df()
    classifier = _RowRecordingClassifier()

    # when
    result = fdr.perform_fdr(
        classifier,
        ["feature", "elution_group_feature"],
        psm_df,
        psm_df["decoy"].to_numpy() == 1,
        cross_fit_folds=3,
        random_state=0,
    )

    # then: three fits, each on two thirds of the elution groups, score the remaining third
    assert len(classifier.calls) == 3
    for fitted, scored in classifier.calls:
        assert len(np.unique(fitted)) == 200
        assert len(np.unique(scored)) == 100
        assert not np.isin(scored, fitted).any()
    # and every row is scored once, the target and the decoy of an elution group by the same fit
    all_scored = np.concatenate([scored for _, scored in classifier.calls])
    np.testing.assert_array_equal(
        np.sort(all_scored), np.sort(psm_df["elution_group_feature"])
    )
    # and the classifier that was passed in is not fit: the folds fit copies of it
    assert not classifier.fitted
    assert set(result["precursor_idx"]) == set(psm_df["precursor_idx"])


def test_perform_fdr_cross_fit_trains_on_the_best_candidate_of_the_other_folds():
    # given: the precursor is the last feature
    psm_df = _gen_elution_group_psm_df()
    classifier = _RowRecordingClassifier()

    # when
    fdr.perform_fdr(
        classifier,
        ["feature", "precursor_feature"],
        psm_df,
        psm_df["decoy"].to_numpy() == 1,
        train_on_best_candidate=True,
        cross_fit_folds=3,
        random_state=0,
    )

    # then: each fit gets one candidate of every precursor of its two folds, and no precursor that it scores
    assert len(classifier.calls) == 3
    for fitted, scored in classifier.calls:
        assert len(fitted) == len(np.unique(fitted)) == 400
        assert not np.isin(scored, fitted).any()


def _assert_fits_once_on_the_training_rows(classifier, psm_df):
    """One fit of `classifier` itself on the 80% training rows scored all rows."""
    idxs_train, _ = train_test_split_indices(len(psm_df), test_size=0.2, random_state=0)
    ((fitted, scored),) = classifier.calls
    assert classifier.fitted
    assert len(fitted) == len(idxs_train)
    assert len(scored) == len(psm_df)


def test_perform_fdr_fits_once_on_the_training_rows_without_cross_fit():
    # given
    psm_df = _gen_elution_group_psm_df()
    classifier = _RowRecordingClassifier()

    # when
    fdr.perform_fdr(
        classifier,
        ["feature", "elution_group_feature"],
        psm_df,
        psm_df["decoy"].to_numpy() == 1,
        random_state=0,
    )

    # then
    _assert_fits_once_on_the_training_rows(classifier, psm_df)


def _without_elution_groups(psm_df: pd.DataFrame) -> pd.DataFrame:
    return psm_df.drop(columns="elution_group_idx")


def _with_two_elution_groups(psm_df: pd.DataFrame) -> pd.DataFrame:
    return psm_df.assign(elution_group_idx=psm_df["elution_group_idx"] % 2)


def _with_decoys_in_one_elution_group(psm_df: pd.DataFrame) -> pd.DataFrame:
    # the fold of this elution group has no decoys to fit on
    return psm_df.assign(
        elution_group_idx=np.where(psm_df["decoy"] == 1, 0, psm_df["elution_group_idx"])
    )


@pytest.mark.parametrize(
    "make_psm_df",
    [
        _without_elution_groups,
        _with_two_elution_groups,
        _with_decoys_in_one_elution_group,
    ],
)
def test_perform_fdr_falls_back_to_one_fit_if_it_cannot_cross_fit(make_psm_df):
    # given: PSMs that cannot be split into three folds with targets and decoys to fit on
    psm_df = make_psm_df(_gen_elution_group_psm_df())
    classifier = _RowRecordingClassifier()

    # when
    result = fdr.perform_fdr(
        classifier,
        ["feature", "precursor_feature"],
        psm_df,
        psm_df["decoy"].to_numpy() == 1,
        cross_fit_folds=3,
        random_state=0,
    )

    # then: no error, one fit as without cross-fitting
    _assert_fits_once_on_the_training_rows(classifier, psm_df)
    assert set(result["precursor_idx"]) == set(psm_df["precursor_idx"])


@pytest.mark.parametrize("cross_fit_folds", [0, 1])
def test_perform_fdr_fits_once_with_fewer_than_two_cross_fit_folds(cross_fit_folds):
    # given
    psm_df = _gen_elution_group_psm_df()
    classifier = _RowRecordingClassifier()

    # when
    fdr.perform_fdr(
        classifier,
        ["feature", "elution_group_feature"],
        psm_df,
        psm_df["decoy"].to_numpy() == 1,
        cross_fit_folds=cross_fit_folds,
        random_state=0,
    )

    # then
    _assert_fits_once_on_the_training_rows(classifier, psm_df)


def test_perform_fdr_cross_fits_in_the_given_number_of_folds():
    # given: the elution group is the last feature
    psm_df = _gen_elution_group_psm_df()
    classifier = _RowRecordingClassifier()

    # when
    fdr.perform_fdr(
        classifier,
        ["feature", "elution_group_feature"],
        psm_df,
        psm_df["decoy"].to_numpy() == 1,
        cross_fit_folds=5,
        random_state=0,
    )

    # then: five fits, each on four fifths of the elution groups, score the remaining fifth
    assert len(classifier.calls) == 5
    for fitted, scored in classifier.calls:
        assert len(np.unique(fitted)) == 240
        assert len(np.unique(scored)) == 60
        assert not np.isin(scored, fitted).any()


class _CollapsingCrossFitClassifier(_RowRecordingClassifier):
    """Gives all rows the same probability in the first `n_collapsed` cross-fits."""

    def __init__(self, n_collapsed: int = 0):
        super().__init__()
        self.n_collapsed = n_collapsed
        self.n_cross_fits = 0

    def cross_fit_predict_proba(self, x, y, folds, fit_rows=None):
        self.n_cross_fits += 1
        if self.n_cross_fits <= self.n_collapsed:
            return np.full((len(x), 2), 0.5)
        return super().cross_fit_predict_proba(x, y, folds, fit_rows)


@pytest.mark.parametrize(("n_collapsed", "n_cross_fits"), [(0, 1), (2, 3), (9, 4)])
def test_perform_fdr_cross_fits_again_after_a_collapse(n_collapsed, n_cross_fits):
    # given: a classifier whose first cross-fits collapse
    psm_df = _gen_elution_group_psm_df()
    classifier = _CollapsingCrossFitClassifier(n_collapsed)

    # when
    fdr.perform_fdr(
        classifier,
        ["feature", "elution_group_feature"],
        psm_df,
        psm_df["decoy"].to_numpy() == 1,
        cross_fit_folds=3,
        random_state=0,
    )

    # then: it cross-fits until the probabilities are spread, but at most three more times
    assert classifier.n_cross_fits == n_cross_fits


def _gen_cross_fit_rows() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Features, decoy labels and folds of 3000 elution groups with a target and a decoy row each."""
    rng = np.random.default_rng(0)
    y = np.tile([0.0, 1.0], 3000)
    x = rng.normal(size=(len(y), 3)) + y[:, None]
    folds = fdr._assign_folds(np.repeat(np.arange(3000), 2), 3, random_state=0)
    return x, y, folds


@pytest.mark.parametrize("fit_on_a_subset", [False, True])
@pytest.mark.parametrize("hyperparameter_tuning", [False, True])
def test_rust_classifier_cross_fit_matches_a_copy_fit_for_each_fold(
    fit_on_a_subset, hyperparameter_tuning
):
    # given: folds of the same size, so that every fold has the batch size and learning rate of its own fit
    x, y, folds = _gen_cross_fit_rows()
    fit_rows = None
    if fit_on_a_subset:
        fit_rows = [np.flatnonzero(folds != fold)[:3000] for fold in range(3)]
    classifier = RustMLPClassifier(
        batch_size=100, hyperparameter_tuning=hyperparameter_tuning, random_state=0
    )

    # when
    proba = classifier.cross_fit_predict_proba(x, y, folds, fit_rows)

    # then: the same probabilities as from a copy of the classifier that is fit and predicts for each fold
    expected = Classifier.cross_fit_predict_proba(
        RustMLPClassifier(
            batch_size=100, hyperparameter_tuning=hyperparameter_tuning, random_state=0
        ),
        x,
        y,
        folds,
        fit_rows,
    )
    np.testing.assert_array_equal(proba, expected)
    assert not classifier.fitted
    assert np.median(proba[y == 1, 1]) > np.median(proba[y == 0, 1]) + 0.1


def test_rust_classifier_cross_fit_starts_every_call_from_another_seed():
    # given
    x, y, folds = _gen_cross_fit_rows()
    classifier = RustMLPClassifier(batch_size=100, random_state=0)

    # when: the classifier cross-fits twice, as after a collapse
    first = classifier.cross_fit_predict_proba(x, y, folds)
    second = classifier.cross_fit_predict_proba(x, y, folds)

    # then
    assert not np.array_equal(first, second)


def test_rust_classifier_cross_fit_uses_the_raw_features_for_few_rows():
    # given: fewer rows to fit on than the quantile transform needs
    x, y, folds = _gen_cross_fit_rows()
    x, y, folds = x[:1500], y[:1500], folds[:1500]
    classifier = RustMLPClassifier(batch_size=100, random_state=0)

    # when
    proba = classifier.cross_fit_predict_proba(x, y, folds)

    # then: as the fit of a copy for each fold, which also uses the raw features
    expected = Classifier.cross_fit_predict_proba(
        RustMLPClassifier(batch_size=100, random_state=0), x, y, folds
    )
    np.testing.assert_array_equal(proba, expected)


def _cross_fit_proba(random_state: int) -> pd.Series:
    """Cross-fitted probabilities of the Rust classifier, in the order of the input rows."""
    rng = np.random.default_rng(0)
    psm_df = _gen_elution_group_psm_df(n_elution_groups=1500)
    psm_df["feature_2"] = rng.normal(size=len(psm_df)) + psm_df["decoy"]
    psm_df["row"] = np.arange(len(psm_df))
    result = fdr.perform_fdr(
        RustMLPClassifier(batch_size=100, random_state=random_state),
        ["feature", "feature_2"],
        psm_df,
        psm_df["decoy"].to_numpy() == 1,
        cross_fit_folds=3,
        random_state=random_state,
    )
    return result.set_index("row").sort_index()


def test_perform_fdr_cross_fit_is_reproducible_for_a_random_state():
    # when: the same cross-fit runs twice from the same random state, and once from another
    first = _cross_fit_proba(random_state=0)
    second = _cross_fit_proba(random_state=0)
    other = _cross_fit_proba(random_state=1)

    # then: the same random state gives the same probabilities
    pd.testing.assert_series_equal(first["proba"], second["proba"])
    assert not np.array_equal(first["proba"], other["proba"])
    # and the classifiers separate targets from decoys that they were not fit on
    is_decoy = first["decoy"] == 1
    assert first["proba"][is_decoy].median() > first["proba"][~is_decoy].median() + 0.1
