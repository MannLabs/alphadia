from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from alphadia.fdr import fdr
from alphadia.fdr.classifiers import Classifier
from alphadia.fdr.fdr import FragmentCompetitionSettings

_DIA_CYCLE = np.array([[[[400.0, 600.0]]]])


def _gen_competing_dfs(
    n_psms: int = 400, fwhm_rt: float = 4.0, mass_error_sd: float = 2.0
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Make PSMs as fragment competition gets them, targets at 1% FDR with a peak width, and their fragments."""
    rng = np.random.default_rng(0)
    psm_df = pd.DataFrame(
        {
            "precursor_idx": np.arange(n_psms),
            "rank": 0,
            "proba": np.linspace(0.0, 0.5, n_psms),
            "qval": 0.001,
            "_decoy": 0.0,
            "mz_observed": np.linspace(400.0, 600.0, n_psms),
            "rt_observed": np.linspace(0.0, 1000.0, n_psms),
            "fwhm_rt": fwhm_rt,
        }
    )
    frag_df = pd.DataFrame(
        {
            "precursor_idx": np.repeat(np.arange(n_psms), 3),
            "rank": 0,
            "mz_observed": 500.0,
            "mass_error": rng.normal(0.0, mass_error_sd, 3 * n_psms),
        }
    )
    return psm_df, frag_df


def test_measured_competition_tolerances_are_the_peak_width_and_the_mass_error_spread():
    """Test that the tolerances are one elution FWHM and 2.5 robust standard deviations of the fragment mass errors."""
    # Given: PSMs with 4 s wide peaks and fragment mass errors with a standard deviation of 2 ppm
    psm_df, frag_df = _gen_competing_dfs(fwhm_rt=4.0, mass_error_sd=2.0)

    # When: the tolerances are measured
    rt_tolerance, mass_tolerance = fdr._measured_competition_tolerances(psm_df, frag_df)

    # Then
    assert rt_tolerance == 4.0
    assert mass_tolerance == pytest.approx(2.5 * 2.0, rel=0.15)


def test_measured_competition_tolerances_use_only_confident_targets_for_the_mass_error():
    """Test that fragments of decoys and of PSMs above 1% FDR do not enter the fragment m/z tolerance."""
    # Given: PSMs of which the second half are decoys or above 1% FDR, with 10x wider fragment mass errors
    psm_df, frag_df = _gen_competing_dfs(n_psms=800, mass_error_sd=2.0)
    psm_df.loc[400:599, "_decoy"] = 1.0
    psm_df.loc[600:, "qval"] = 0.05
    frag_df.loc[frag_df["precursor_idx"] >= 400, "mass_error"] *= 10

    # When: the tolerances are measured
    _, mass_tolerance = fdr._measured_competition_tolerances(psm_df, frag_df)

    # Then: the wide errors do not count
    assert mass_tolerance == pytest.approx(2.5 * 2.0, rel=0.15)


def test_measured_competition_tolerances_are_none_with_too_few_values():
    """Test that a tolerance is not measured on fewer values than the minimum."""
    # Given: fewer PSMs than the minimum number of peak widths, with enough fragments for the mass error
    n_psms = fdr._MIN_VALUES_FOR_COMPETITION_TOLERANCE - 1
    psm_df, frag_df = _gen_competing_dfs(n_psms=n_psms)

    # When: the tolerances are measured
    rt_tolerance, mass_tolerance = fdr._measured_competition_tolerances(psm_df, frag_df)

    # Then: only the fragment m/z tolerance is measured
    assert rt_tolerance is None
    assert mass_tolerance is not None


@pytest.mark.parametrize(
    ("rt_tolerance", "fwhm_rt", "expected_rt_tolerance"),
    [
        ("fwhm", 4.0, 4.0),
        (7.0, 4.0, 7.0),
    ],
)
def test_competition_within_a_window_uses_the_configured_rt_tolerance(
    rt_tolerance, fwhm_rt, expected_rt_tolerance
):
    """Test that the window competition gets one elution FWHM for "fwhm", and a number of seconds as it is."""
    # Given: PSMs with 4 s wide peaks
    psm_df, frag_df = _gen_competing_dfs(fwhm_rt=fwhm_rt)

    # When: fragment competition runs without a Q1 distance
    with patch.object(
        fdr, "compete_for_fragments", side_effect=lambda psm_df, *_, **__: psm_df
    ) as mock_compete:
        fdr._compete_for_fragments(
            psm_df,
            frag_df,
            _DIA_CYCLE,
            FragmentCompetitionSettings(rt_tolerance=rt_tolerance),
        )

    # Then: the PSMs of an isolation window compete within that tolerance
    assert mock_compete.call_args.kwargs == {"rt_tol_seconds": expected_rt_tolerance}


def test_competition_within_a_window_falls_back_to_the_fixed_rt_tolerance():
    """Test that "fwhm" uses the fixed tolerance while there are too few peak widths to measure it."""
    # Given: fewer PSMs than the minimum number of peak widths
    psm_df, frag_df = _gen_competing_dfs(n_psms=50)

    # When: fragment competition runs
    with patch.object(
        fdr, "compete_for_fragments", side_effect=lambda psm_df, *_, **__: psm_df
    ) as mock_compete:
        fdr._compete_for_fragments(
            psm_df, frag_df, _DIA_CYCLE, FragmentCompetitionSettings(rt_tolerance="fwhm")
        )

    # Then
    assert mock_compete.call_args.kwargs == {
        "rt_tol_seconds": fdr.DEFAULT_RT_TOLERANCE_SECONDS
    }


def test_competition_by_q1_distance_uses_the_measured_tolerances():
    """Test that a Q1 distance lets PSMs compete by precursor m/z, with tolerances measured on the PSMs."""
    # Given: PSMs with 4 s wide peaks and fragment mass errors with a standard deviation of 2 ppm
    psm_df, frag_df = _gen_competing_dfs(fwhm_rt=4.0, mass_error_sd=2.0)

    # When: fragment competition runs with a Q1 distance
    with (
        patch.object(
            fdr,
            "compete_for_fragments_by_q1_distance",
            side_effect=lambda psm_df, *_: psm_df,
        ) as mock_compete_q1,
        patch.object(fdr, "compete_for_fragments") as mock_compete,
    ):
        fdr._compete_for_fragments(
            psm_df,
            frag_df,
            _DIA_CYCLE,
            FragmentCompetitionSettings(rt_tolerance="fwhm", q1_distance=1.2),
        )

    # Then: the competition by Q1 distance gets 1.2 Th, one elution FWHM and the measured fragment m/z tolerance
    mock_compete.assert_not_called()
    q1_distance, rt_tol_seconds, mass_tol_ppm = mock_compete_q1.call_args.args[2:]
    assert q1_distance == 1.2
    assert rt_tol_seconds == 4.0
    assert mass_tol_ppm == pytest.approx(5.0, rel=0.15)


def test_competition_by_q1_distance_falls_back_to_the_window_with_too_few_psms():
    """Test that the PSMs of a window compete with the fixed tolerances until the tolerances can be measured."""
    # Given: too few PSMs to measure the tolerances on
    psm_df, frag_df = _gen_competing_dfs(n_psms=20)

    # When: fragment competition runs with a Q1 distance
    with (
        patch.object(fdr, "compete_for_fragments_by_q1_distance") as mock_compete_q1,
        patch.object(
            fdr, "compete_for_fragments", side_effect=lambda psm_df, *_: psm_df
        ) as mock_compete,
    ):
        fdr._compete_for_fragments(
            psm_df,
            frag_df,
            _DIA_CYCLE,
            FragmentCompetitionSettings(rt_tolerance="fwhm", q1_distance=1.2),
        )

    # Then
    mock_compete_q1.assert_not_called()
    mock_compete.assert_called_once()
    assert mock_compete.call_args.kwargs == {}


def test_cross_fit_folds_keep_groups_together_and_use_every_fold():
    """Test that all rows of a group are in the same fold and that the folds have similar sizes."""
    # Given: 5000 groups of two rows each
    groups = np.repeat(np.arange(5000), 2)

    # When: the rows are assigned to 2 folds
    folds = fdr._cross_fit_folds(groups, 2, random_state=42)

    # Then
    assert np.array_equal(folds[0::2], folds[1::2])
    assert set(folds) == {0, 1}
    assert 0.45 < np.mean(folds == 0) < 0.55


class _RecordingClassifier(Classifier):
    """Logistic regression that records the features of every row it was fitted on and asked to score."""

    fitted_on: list[np.ndarray] = []
    scored: list[np.ndarray] = []

    def __init__(self):
        self._model = None

    @property
    def fitted(self) -> bool:
        return self._model is not None

    def fit(self, x, y):
        type(self).fitted_on.append(x[:, 0].copy())
        self._model = LogisticRegression().fit(x, y)

    def reset(self):
        self._model = None

    def predict(self, x):
        return self.predict_proba(x)[:, 1]

    def predict_proba(self, x):
        type(self).scored.append(x[:, 0].copy())
        return self._model.predict_proba(x)

    def to_state_dict(self):
        return {}

    def from_state_dict(self, state_dict):
        pass


def _gen_psm_df(n_samples: int = 500) -> pd.DataFrame:
    """Make targets and decoys with one feature that separates them, every row with its own feature value."""
    rng = np.random.default_rng(0)
    target_df = pd.DataFrame(
        {
            "precursor_idx": np.arange(n_samples),
            "elution_group_idx": np.arange(n_samples),
            "decoy": 0,
            "feature": rng.normal(-1.0, 1.0, n_samples),
        }
    )
    decoy_df = target_df.assign(
        precursor_idx=np.arange(n_samples, 2 * n_samples),
        decoy=1,
        feature=rng.normal(1.0, 1.0, n_samples),
    )
    return pd.concat([target_df, decoy_df], ignore_index=True)


def test_perform_fdr_cross_fit_scores_every_psm_with_a_classifier_not_trained_on_it():
    """Test that with cross-fitting no row is scored by a classifier that was fitted on it or on its group."""
    # Given: targets and decoys in pairs of one elution group, and a classifier that records its rows
    psm_df = _gen_psm_df()
    _RecordingClassifier.fitted_on, _RecordingClassifier.scored = [], []
    classifier = _RecordingClassifier()
    group_of_feature = dict(
        zip(psm_df["feature"], psm_df["elution_group_idx"], strict=True)
    )

    # When: perform_fdr runs with 2 folds
    result_df = fdr.perform_fdr(
        classifier,
        ["feature"],
        psm_df,
        psm_df["decoy"].to_numpy() == 1,
        cross_fit_folds=2,
        random_state=42,
    )

    # Then: two classifiers were fitted, each scored the rows the other one was fitted on, and no group is in both
    assert len(_RecordingClassifier.fitted_on) == len(_RecordingClassifier.scored) == 2
    for fitted_on, scored in zip(
        _RecordingClassifier.fitted_on, _RecordingClassifier.scored, strict=True
    ):
        fitted_groups = {group_of_feature[feature] for feature in fitted_on}
        scored_groups = {group_of_feature[feature] for feature in scored}
        assert fitted_groups.isdisjoint(scored_groups)
        assert len(fitted_on) + len(scored) == len(psm_df)
    # the classifier that was passed in is left untrained
    assert not classifier.fitted
    # and targets and decoys are still separated
    assert (result_df["qval"] <= 0.05).sum() > 100


def test_perform_fdr_without_cross_fit_trains_the_given_classifier():
    """Test that without cross-fitting the classifier that was passed in is trained and scores all rows."""
    # Given
    psm_df = _gen_psm_df()
    _RecordingClassifier.fitted_on, _RecordingClassifier.scored = [], []
    classifier = _RecordingClassifier()

    # When: perform_fdr runs without cross-fitting
    fdr.perform_fdr(
        classifier, ["feature"], psm_df, psm_df["decoy"].to_numpy() == 1, random_state=42
    )

    # Then
    assert classifier.fitted
    assert len(_RecordingClassifier.scored) == 1
    assert len(_RecordingClassifier.scored[0]) == len(psm_df)


def test_perform_fdr_with_an_ensemble_fits_and_scores_that_many_classifiers():
    """Test that with an ensemble every member is fitted on the same rows and scores all rows, and the given classifier is one of them."""
    # Given
    psm_df = _gen_psm_df()
    _RecordingClassifier.fitted_on, _RecordingClassifier.scored = [], []
    classifier = _RecordingClassifier()

    # When: perform_fdr averages 3 classifiers
    result_df = fdr.perform_fdr(
        classifier,
        ["feature"],
        psm_df,
        psm_df["decoy"].to_numpy() == 1,
        ensemble_size=3,
        random_state=42,
    )

    # Then
    assert classifier.fitted
    assert len(_RecordingClassifier.fitted_on) == len(_RecordingClassifier.scored) == 3
    assert all(
        set(fitted_on) == set(_RecordingClassifier.fitted_on[0])
        for fitted_on in _RecordingClassifier.fitted_on
    )
    assert all(len(scored) == len(psm_df) for scored in _RecordingClassifier.scored)
    assert (result_df["qval"] <= 0.05).sum() > 100


def _gen_feature_psm_df(n_samples: int = 3000, n_features: int = 6) -> pd.DataFrame:
    """Targets, a third of them true, and decoys with several noisy features."""
    rng = np.random.default_rng(1)
    decoy = np.repeat([0, 1], n_samples // 2)
    is_true = (decoy == 0) & (rng.random(n_samples) < 1 / 3)
    features = rng.normal(size=(n_samples, n_features)) + 1.5 * is_true[:, None]
    psm_df = pd.DataFrame(features, columns=[f"f{i}" for i in range(n_features)])
    psm_df["decoy"] = decoy
    psm_df["precursor_idx"] = np.arange(n_samples)
    psm_df["elution_group_idx"] = np.tile(np.arange(n_samples // 2), 2)
    psm_df["channel"] = 0
    return psm_df


@pytest.mark.parametrize(
    ("cross_fit_folds", "ensemble_size"), [(3, 1), (3, 2), (0, 3)]
)
def test_perform_fdr_gives_the_same_probabilities_for_any_number_of_fit_workers(
    cross_fit_folds, ensemble_size
):
    """Test that fitting the classifier copies in parallel processes changes nothing: every copy has its own seed."""
    # Given: the real classifier, small and with two epochs
    from alphadia.fdr.classifiers import BinaryClassifierLegacyNewBatching

    psm_df = _gen_feature_psm_df()
    columns = [c for c in psm_df.columns if c.startswith("f")]

    def run(fit_workers: int) -> pd.DataFrame:
        classifier = BinaryClassifierLegacyNewBatching(
            test_size=0.2, batch_size=100, epochs=2, learning_rate=0.001, random_state=7
        )
        return fdr.perform_fdr(
            classifier,
            columns,
            psm_df,
            psm_df["decoy"].to_numpy() == 1,
            random_state=42,
            cross_fit_folds=cross_fit_folds,
            ensemble_size=ensemble_size,
            fit_workers=fit_workers,
        ).sort_values("precursor_idx")

    # When
    with patch("alphadia.fdr.fdr._memory_headroom_bytes", return_value=1e12):
        sequential, parallel = run(1), run(3)

    # Then
    np.testing.assert_allclose(
        parallel["proba"].to_numpy(), sequential["proba"].to_numpy(), rtol=0, atol=1e-6
    )
    assert sequential["proba"].std() > 0.01


@pytest.mark.parametrize(
    ("fit_workers", "n_tasks", "headroom", "expected"),
    [
        (8, 25, 1e12, 8),  # as asked
        (8, 3, 1e12, 3),  # not more than there are fits
        (8, 25, 16e6 * 4.5 / 0.8, 4),  # memory for 4 fits of 1000 rows x 1000 features
        (8, 25, 0.0, 1),  # no memory to spare: one after the other
        (1, 25, 1e12, 1),
        (8, 1, 1e12, 1),
    ],
)
def test_number_of_fit_workers_is_limited_by_the_fits_and_the_memory(
    fit_workers, n_tasks, headroom, expected
):
    """Test that no more fits run at once than asked for, than there are, and than the free memory holds."""
    tasks = [(np.arange(1000), np.arange(10))] * n_tasks
    with patch("alphadia.fdr.fdr._memory_headroom_bytes", return_value=headroom):
        assert fdr._n_fit_workers(fit_workers, tasks, n_features=1000) == expected


def test_memory_headroom_is_limited_by_the_control_group_of_the_process(tmp_path):
    """Test that the smallest limit among the control group of the process and its parents counts, not the free memory of the machine."""
    # Given: a job group with 100 GB limit and 30 GB used, inside a parent without a limit
    job = tmp_path / "system.slice" / "job_1" / "step_batch"
    job.mkdir(parents=True)
    (tmp_path / "system.slice" / "memory.max").write_text("max\n")
    (tmp_path / "system.slice" / "memory.current").write_text("1\n")
    (tmp_path / "system.slice" / "job_1" / "memory.max").write_text(f"{100 * 2**30}\n")
    (tmp_path / "system.slice" / "job_1" / "memory.current").write_text(f"{30 * 2**30}\n")
    cgroup_file = tmp_path / "proc_self_cgroup"
    cgroup_file.write_text("0::/system.slice/job_1/step_batch\n")
    real_open = open

    def fake_open(path, *args, **kwargs):
        return real_open(cgroup_file if path == "/proc/self/cgroup" else path, *args, **kwargs)

    # When
    with (
        patch("alphadia.fdr.fdr._CGROUP_ROOT", str(tmp_path)),
        patch("builtins.open", fake_open),
        patch("psutil.virtual_memory") as virtual_memory,
    ):
        virtual_memory.return_value.available = 500 * 2**30
        headroom = fdr._memory_headroom_bytes()

    # Then
    assert headroom == 70 * 2**30


def test_memory_headroom_does_not_count_unused_file_cache_as_taken(tmp_path):
    """Test that file cache the kernel can give back (inactive_file) is not part of the memory in use."""
    # Given: 100 GB limit, 60 GB charged to the group, 25 GB of it file cache that is not in use
    job = tmp_path / "job_1"
    job.mkdir()
    (job / "memory.max").write_text(f"{100 * 2**30}\n")
    (job / "memory.current").write_text(f"{60 * 2**30}\n")
    (job / "memory.stat").write_text(f"anon {30 * 2**30}\ninactive_file {25 * 2**30}\nactive_file {5 * 2**30}\n")
    cgroup_file = tmp_path / "proc_self_cgroup"
    cgroup_file.write_text("0::/job_1\n")
    real_open = open

    def fake_open(path, *args, **kwargs):
        return real_open(cgroup_file if path == "/proc/self/cgroup" else path, *args, **kwargs)

    # When
    with (
        patch("alphadia.fdr.fdr._CGROUP_ROOT", str(tmp_path)),
        patch("builtins.open", fake_open),
        patch("psutil.virtual_memory") as virtual_memory,
    ):
        virtual_memory.return_value.available = 500 * 2**30
        headroom = fdr._memory_headroom_bytes()

    # Then
    assert headroom == 65 * 2**30
