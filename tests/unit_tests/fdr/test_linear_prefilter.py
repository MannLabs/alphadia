import numpy as np
import pandas as pd
import pytest

from alphadia.fdr import fdr, linear_prefilter
from alphadia.fdr.linear_prefilter import (
    LinearPrefilterConfig,
    linear_decoy_score,
    row_q_values,
    sanitize_features,
    scale_features,
    select_rows,
)


def _gen_separable(n_targets: int = 20_000, n_decoys: int = 20_000, seed: int = 0):
    """Targets: 20% true (shifted in the first two features), 80% decoy-like. Decoys: unshifted."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n_targets + n_decoys, 5))
    is_true = np.zeros(len(x), dtype=bool)
    is_true[: n_targets // 5] = True
    x[is_true, 0] -= 3.0
    x[is_true, 1] -= 2.0
    y = np.concatenate([np.zeros(n_targets), np.ones(n_decoys)])
    return x, y, is_true


def test_row_q_values_ranks_decoys_before_targets_on_ties():
    # given: one target and one decoy with the same score, then one target with a worse score
    score = np.array([0.0, 0.0, 1.0])
    is_decoy = np.array([0.0, 1.0, 0.0])

    # when
    q = row_q_values(score, is_decoy)

    # then: the tied target does not pass as decoy-free
    np.testing.assert_allclose(q, [0.5, 0.5, 0.5])


def test_row_q_values_matches_get_q_values():
    # given
    rng = np.random.default_rng(1)
    score = rng.normal(size=500)
    is_decoy = (rng.random(500) < 0.4).astype(float)
    df = pd.DataFrame(
        {"proba": score, "_decoy": is_decoy, "precursor_idx": np.arange(500)}
    )

    # when
    q = row_q_values(score, is_decoy)
    expected = fdr.get_q_values(df).sort_index()["qval"].to_numpy()

    # then
    np.testing.assert_allclose(q, expected)


def test_linear_decoy_score_ranks_true_targets_first():
    # given
    x, y, is_true = _gen_separable()

    # when
    score = linear_decoy_score(x, y, np.arange(len(x)), random_state=0)

    # then: the top rows are mostly true targets (the classes overlap, so not all of them)
    top = np.argsort(score)[: is_true.sum()]
    assert is_true[top].mean() > 0.85


def test_linear_decoy_score_is_reproducible():
    # given
    x, y, _ = _gen_separable()

    # when
    a = linear_decoy_score(x, y, np.arange(len(x)), random_state=3)
    b = linear_decoy_score(x, y, np.arange(len(x)), random_state=3)

    # then
    np.testing.assert_array_equal(a, b)


class _FitRecordingClassifier:
    """Scores by the first feature; records the rows it was fitted on and scored."""

    fitted_x = None
    predicted_x = None

    def fit(self, X, y):  # noqa: N803
        self.fitted_x = X

    def predict_proba(self, X):  # noqa: N803
        self.predicted_x = X
        p = 1 / (1 + np.exp(-X[:, 0]))
        return np.column_stack([1 - p, p])


@pytest.mark.parametrize("train_on_best_candidate", [True, False])
def test_perform_fdr_with_linear_prefilter_scores_only_the_kept_psms(
    train_on_best_candidate,
):
    # given: two candidates of every precursor, most of them clearly false
    x, y, is_true = _gen_separable(n_targets=10_000, n_decoys=10_000)
    psm_df = pd.DataFrame(x, columns=[f"f{i}" for i in range(x.shape[1])])
    psm_df["precursor_idx"] = np.arange(len(psm_df)) // 2
    psm_df["rank"] = np.arange(len(psm_df)) % 2
    classifier = _FitRecordingClassifier()

    # when
    result = fdr.perform_fdr(
        classifier,
        list(psm_df.columns[: x.shape[1]]),
        psm_df,
        y == 1,
        train_on_best_candidate=train_on_best_candidate,
        linear_prefilter_qval=0.5,
        random_state=0,
    )

    # then: the classifier only sees the kept rows, at least half of them, which hold almost all true targets
    n_kept = len(classifier.predicted_x)
    assert len(psm_df) / 2 <= n_kept < len(psm_df)
    assert len(classifier.fitted_x) < n_kept
    kept_targets = result[result["_decoy"] == 0]
    assert len(kept_targets) <= n_kept
    true_precursors = set(psm_df["precursor_idx"][is_true])
    assert len(true_precursors & set(result["precursor_idx"])) > 0.95 * len(
        true_precursors
    )


def test_perform_fdr_keeps_all_psms_if_the_linear_model_is_not_informative():
    # given: features without any signal
    rng = np.random.default_rng(0)
    n = 4000
    psm_df = pd.DataFrame({"f0": rng.normal(size=n), "f1": rng.normal(size=n)})
    psm_df["precursor_idx"] = np.arange(n)
    is_decoy = np.arange(n) >= n // 2
    classifier = _FitRecordingClassifier()

    # when
    fdr.perform_fdr(
        classifier,
        ["f0", "f1"],
        psm_df,
        is_decoy,
        linear_prefilter_qval=0.5,
        random_state=0,
    )

    # then: a cut by the minimum share would remove true PSMs at random, so all PSMs go to the classifier
    assert len(classifier.predicted_x) == n


def test_perform_fdr_keeps_all_psms_if_the_linear_fit_fails(monkeypatch):
    # given: the Rust fit raises
    def failing_fit(*args, **kwargs):
        raise ValueError(
            "linear discriminant: the class covariance is not positive definite"
        )

    monkeypatch.setattr(linear_prefilter, "fdr_linear_fit", failing_fit)
    x, y, _ = _gen_separable(n_targets=3000, n_decoys=3000)
    psm_df = pd.DataFrame(x, columns=[f"f{i}" for i in range(x.shape[1])])
    psm_df["precursor_idx"] = np.arange(len(psm_df)) // 2
    classifier = _FitRecordingClassifier()

    # when
    fdr.perform_fdr(
        classifier,
        list(psm_df.columns[: x.shape[1]]),
        psm_df,
        y == 1,
        train_on_best_candidate=True,
        linear_prefilter_qval=0.5,
        random_state=0,
    )

    # then: no prefilter, and the logistic regression still picks one best candidate per precursor of the training rows
    assert len(classifier.predicted_x) == len(psm_df)
    assert len(classifier.fitted_x) < 0.8 * len(psm_df)


def test_perform_fdr_rejects_an_invalid_prefilter_q_value():
    # given
    x, y, _ = _gen_separable(n_targets=1000, n_decoys=1000)
    psm_df = pd.DataFrame(x, columns=[f"f{i}" for i in range(x.shape[1])])
    psm_df["precursor_idx"] = np.arange(len(psm_df))

    # when / then
    with pytest.raises(ValueError, match="max_qval"):
        fdr.perform_fdr(
            _FitRecordingClassifier(),
            list(psm_df.columns[: x.shape[1]]),
            psm_df,
            y == 1,
            linear_prefilter_qval=0.0,
            random_state=0,
        )


# --- stage 1: sanitize_features ---


def test_sanitize_features_replaces_non_finite_values_from_the_fit_rows():
    # given: +inf, -inf and NaN in the first feature; the last row is not a fit row and has the largest value
    x = np.array(
        [
            [1.0, 0.0],
            [2.0, 0.0],
            [3.0, 0.0],
            [np.inf, 0.0],
            [-np.inf, 0.0],
            [np.nan, 0.0],
            [100.0, 0.0],
        ]
    )
    fit_rows = np.arange(6)

    # when
    result = sanitize_features(x, fit_rows)

    # then: max, min and median of the finite fit values; the input is not changed
    np.testing.assert_array_equal(result[:, 0], [1, 2, 3, 3, 1, 2, 100])
    assert np.isinf(x[3, 0])


def test_sanitize_features_sets_a_feature_without_finite_fit_values_to_zero():
    # given
    x = np.array([[np.nan, 1.0], [np.inf, 2.0], [5.0, 3.0]])

    # when
    result = sanitize_features(x, np.array([0, 1]))

    # then
    np.testing.assert_array_equal(result[:, 0], [0, 0, 0])
    np.testing.assert_array_equal(result[:, 1], [1, 2, 3])


# --- stage 2: scale_features ---


@pytest.mark.parametrize("n_rows", [500, 5000])
def test_scale_features_does_not_depend_on_the_unit_and_offset_of_a_feature(n_rows):
    # given: the same features in two units, one with a large offset (robust z-score below 2000 rows, quantiles above)
    rng = np.random.default_rng(0)
    x = rng.normal(size=(n_rows, 3))
    x_other_unit = x * np.array([1e-6, 1e6, 1.0]) + np.array([0.0, 0.0, 1e9])
    fit_rows = np.arange(n_rows)

    # when
    a = scale_features(x, fit_rows, random_state=0)
    b = scale_features(x_other_unit, fit_rows, random_state=0)

    # then
    np.testing.assert_allclose(a, b, atol=1e-3)
    assert a.dtype == np.float32
    assert a.flags["C_CONTIGUOUS"]


def test_scale_features_bounds_the_robust_z_score_and_handles_constant_features():
    # given: a constant feature, a feature with one extreme value and a feature with most values tied
    n = 200
    x = np.zeros((n, 3))
    x[:, 1] = np.arange(n)
    x[0, 1] = 1e30
    x[: n - 10, 2] = 1.0

    # when
    z = scale_features(x, np.arange(n))

    # then: finite, the constant feature is 0, the extreme value is clipped, the tied feature has a scale
    assert np.isfinite(z).all()
    np.testing.assert_array_equal(z[:, 0], 0)
    assert z[0, 1] == linear_prefilter._ROBUST_Z_CLIP
    assert z[:, 2].std() > 0


def test_scale_features_keeps_values_beyond_the_float32_range_finite():
    # given: values that overflow float32
    rng = np.random.default_rng(0)
    x = rng.normal(size=(3000, 2))
    x[0, 0] = 1e300
    x[1, 0] = -1e300

    # when
    z = scale_features(x, np.arange(3000), random_state=0)

    # then
    assert np.isfinite(z).all()
    assert z[0, 0] == z[:, 0].max()
    assert z[1, 0] == z[:, 0].min()


# --- stage 3: linear_decoy_score ---


@pytest.mark.parametrize("n_fit_decoys", [0, 1])
def test_linear_decoy_score_is_none_with_fewer_than_two_fit_rows_of_a_class(
    n_fit_decoys,
):
    # given
    x, _, _ = _gen_separable(n_targets=2000, n_decoys=0)
    y = np.zeros(len(x))
    y[:n_fit_decoys] = 1

    # when
    score = linear_decoy_score(x, y, np.arange(len(x)), random_state=0)

    # then
    assert score is None


def test_linear_decoy_score_handles_non_finite_constant_and_collinear_features():
    # given: a constant feature, a copy of a feature, and +inf, -inf, NaN values
    x, y, is_true = _gen_separable()
    x = np.column_stack([x, np.full(len(x), 7.0), x[:, 0]])
    x[0, 0], x[1, 1], x[2, 2] = np.inf, -np.inf, np.nan

    # when
    score = linear_decoy_score(x, y, np.arange(len(x)), random_state=0)

    # then: finite scores that still rank the true targets first
    assert np.isfinite(score).all()
    top = np.argsort(score)[: is_true.sum()]
    assert is_true[top].mean() > 0.85


def test_linear_decoy_score_ranks_true_targets_first_with_few_rows():
    # given: below the row count of the quantile transform, with a feature in a large unit
    x, y, is_true = _gen_separable(n_targets=900, n_decoys=900)
    x[:, 0] *= 1e8

    # when
    score = linear_decoy_score(x, y, np.arange(len(x)), random_state=0)

    # then
    top = np.argsort(score)[: is_true.sum()]
    assert is_true[top].mean() > 0.8


# --- stage 4: select_rows ---


def _signal_scores(n: int = 20_000, true_share: float = 0.3, seed: int = 0):
    """Decoys and false targets with score N(0, 1); true targets with score N(-4, 1).

    Equal numbers of decoy and target rows, so the decoys outnumber the false targets, as for the candidates of a search.
    """
    rng = np.random.default_rng(seed)
    y = (np.arange(n) % 2).astype(float)
    is_true = (y == 0) & (rng.random(n) < true_share * 2)
    score = rng.normal(size=n)
    score[is_true] -= 4.0
    return score, y, is_true


def test_select_rows_is_a_single_score_threshold_for_targets_and_decoys():
    # given: many tied scores
    score, y, _ = _signal_scores()
    score = np.round(score, 1)

    # when
    selection = select_rows(score, y, LinearPrefilterConfig(max_qval=0.5))

    # then: every kept row scores at most every removed row; tied rows are kept or removed together
    keep = selection.keep
    assert keep is not None
    assert score[keep].max() < score[~keep].min()


def test_select_rows_keeps_at_least_the_minimum_share():
    # given: a strict q-value that only the top rows pass
    score, y, _ = _signal_scores()

    # when
    selection = select_rows(
        score, y, LinearPrefilterConfig(max_qval=0.01, min_keep_fraction=0.6)
    )

    # then
    assert selection.n_kept >= 0.6 * len(score)
    assert "minimum share" in selection.reason


def test_rank_z_score_is_large_for_separated_classes_and_small_without_signal():
    # given
    score, y, _ = _signal_scores()
    random_score = np.random.default_rng(1).normal(size=len(y))

    # when
    z_signal = linear_prefilter.rank_z_score(score, y)
    z_random = linear_prefilter.rank_z_score(random_score, y)

    # then
    assert z_signal > 50
    assert abs(z_random) < 4


def test_rank_z_score_is_negative_for_constant_scores_and_zero_for_an_empty_class():
    # given: decoys rank first on tied scores, so a constant score looks like perfect decoys-first separation
    y = (np.arange(1000) % 2).astype(float)

    # when / then
    assert linear_prefilter.rank_z_score(np.zeros(1000), y) < -10
    assert linear_prefilter.rank_z_score(np.arange(1000.0), np.zeros(1000)) == 0.0


def test_select_rows_logs_the_kept_share_and_the_rank_z_score():
    # given
    score, y, _ = _signal_scores()

    # when
    selection = select_rows(score, y, LinearPrefilterConfig(max_qval=0.5))

    # then
    assert "rank z-score" in selection.log_message()
    assert selection.rank_z > 50


@pytest.mark.parametrize(
    ("case", "reason"),
    [
        ("too_few_rows", "fewer than"),
        ("no_decoys", "no decoys or no targets"),
        ("no_targets", "no decoys or no targets"),
        ("not_informative", "does not rank targets before decoys"),
        ("non_finite", "non-finite"),
        ("all_pass", "all PSMs pass"),
    ],
)
def test_select_rows_does_not_filter_in_edge_cases(case, reason):
    # given
    score, y, _ = _signal_scores()
    config = LinearPrefilterConfig(max_qval=0.5)
    if case == "too_few_rows":
        score, y = score[:999], y[:999]
    elif case == "no_decoys":
        y = np.zeros_like(y)
    elif case == "no_targets":
        y = np.ones_like(y)
    elif case == "not_informative":
        score = np.random.default_rng(1).normal(size=len(y))
    elif case == "non_finite":
        score = score.copy()
        score[0] = np.nan
    elif case == "all_pass":
        config = LinearPrefilterConfig(max_qval=1.0)

    # when
    selection = select_rows(score, y, config)

    # then
    assert selection.keep is None
    assert reason in selection.reason
    assert selection.n_kept == len(y)


def test_select_rows_does_not_filter_if_the_kept_rows_have_no_decoys():
    # given: all decoys score worse than all targets, and the minimum share is small
    n = 4000
    y = (np.arange(n) >= n // 2).astype(float)
    score = np.where(y == 1, 10.0, 0.0) + np.random.default_rng(0).normal(size=n) * 0.1

    # when
    selection = select_rows(
        score, y, LinearPrefilterConfig(max_qval=1e-4, min_keep_fraction=0.1)
    )

    # then
    assert selection.keep is None
    assert "no decoys or no targets" in selection.reason


def test_select_rows_with_constant_scores_keeps_all_rows_together():
    # given: one tied score for every row; the model is not informative
    y = (np.arange(4000) % 2).astype(float)

    # when
    selection = select_rows(np.zeros(4000), y, LinearPrefilterConfig())

    # then
    assert selection.keep is None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_qval": 0.0},
        {"max_qval": 1.5},
        {"min_keep_fraction": -0.1},
        {"ridge": 0.0},
        {"confident_qval": 0.0},
        {"min_kept_rows": 0},
        {"n_iterations": -1},
    ],
)
def test_linear_prefilter_config_rejects_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        LinearPrefilterConfig(**kwargs)


def test_apply_linear_prefilter_keeps_all_rows_if_the_kept_test_rows_lack_a_class():
    # given: a prefilter that keeps rows, but the test rows are all removed decoys or kept targets
    score, y, _ = _signal_scores()
    keep = select_rows(score, y, LinearPrefilterConfig(max_qval=0.5)).keep
    idxs_test = np.flatnonzero((y == 0) & keep)[:100]
    idxs_train = np.setdiff1d(np.arange(len(y)), idxs_test)
    psm_df = pd.DataFrame({"precursor_idx": np.arange(len(y))})

    # when
    result = fdr._apply_linear_prefilter(
        psm_df,
        score[:, None],
        y,
        score,
        idxs_train,
        idxs_test,
        LinearPrefilterConfig(max_qval=0.5),
    )

    # then: unchanged
    assert len(result[0]) == len(y)
    np.testing.assert_array_equal(result[5], idxs_test)


def test_apply_linear_prefilter_maps_the_train_and_test_rows_to_the_kept_rows():
    # given
    score, y, _ = _signal_scores()
    rng = np.random.default_rng(0)
    idxs_test = np.sort(rng.choice(len(y), 4000, replace=False))
    idxs_train = np.setdiff1d(np.arange(len(y)), idxs_test)
    psm_df = pd.DataFrame({"precursor_idx": np.arange(len(y))})
    config = LinearPrefilterConfig(max_qval=0.5)

    # when
    kept_df, _, kept_y, kept_score, kept_train, kept_test = fdr._apply_linear_prefilter(
        psm_df, score[:, None], y, score, idxs_train, idxs_test, config
    )

    # then: the kept train and test rows are the original rows that pass, in the same order
    keep = select_rows(score, y, config).keep
    original = kept_df["precursor_idx"].to_numpy()
    np.testing.assert_array_equal(original[kept_train], idxs_train[keep[idxs_train]])
    np.testing.assert_array_equal(original[kept_test], idxs_test[keep[idxs_test]])
    np.testing.assert_array_equal(kept_y, y[original])
    np.testing.assert_array_equal(kept_score, score[original])
