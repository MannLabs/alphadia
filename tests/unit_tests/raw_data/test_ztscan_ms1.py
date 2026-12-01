"""Tests of the MS1 classifier inputs of ZT Scan runs."""

import h5py
import numpy as np
import pytest

from alphadia.raw_data.ztscan_ms1 import (
    ISOTOPE_DISTANCE,
    MS1_FEATURE_NAMES,
    Ms1Survey,
)


def _survey(spectra: list[tuple[float, list[tuple[float, float]]]]) -> Ms1Survey:
    """Build a survey from (rt in seconds, [(m/z, intensity), ...]) per spectrum."""
    mz, intensity, starts, stops, rt = [], [], [], [], []
    for rt_seconds, peaks in spectra:
        starts.append(len(mz))
        for m, i in sorted(peaks):
            mz.append(m)
            intensity.append(i)
        stops.append(len(mz))
        rt.append(rt_seconds)
    return Ms1Survey(
        np.array(mz, dtype=np.float64),
        np.array(intensity, dtype=np.float32),
        np.array(starts, dtype=np.int64),
        np.array(stops, dtype=np.int64),
        np.array(rt, dtype=np.float64),
    )


def test_precursor_features_should_sum_isotopes_around_the_apex():
    # given a doubly charged precursor at m/z 500 present in the spectra at 10, 11 and 12 s, not at 20 s
    spacing = ISOTOPE_DISTANCE / 2
    isotope_peaks = [(500.0, 100.0), (500.0 + spacing, 50.0), (500.0 + 2 * spacing, 10.0)]
    survey = _survey(
        [
            (9.0, []),
            (10.0, isotope_peaks),
            (11.0, isotope_peaks),
            (12.0, isotope_peaks),
            (20.0, [(500.0, 7.0)]),
        ]
    )

    # when the apex is at 11 s
    features = survey.precursor_features(
        np.array([500.0]),
        np.array([2]),
        np.array([11.2]),
        tolerance_ppm=20.0,
        library_isotope_ratio=np.array([0.5]),
    )

    # then the three spectra around the apex are summed and the spectrum at 20 s is not
    assert list(features.columns) == MS1_FEATURE_NAMES
    row = features.iloc[0]
    assert row["ms1_ln_m0"] == pytest.approx(np.log1p(300.0), rel=1e-5)
    assert row["ms1_ln_m1"] == pytest.approx(np.log1p(150.0), rel=1e-5)
    assert row["ms1_ln_m2"] == pytest.approx(np.log1p(30.0), rel=1e-5)
    assert row["ms1_ln_off"] == 0.0
    assert row["ms1_excess"] == pytest.approx(480.0 / np.sqrt(481.0), rel=1e-5)
    assert row["ms1_isotope_ratio"] == pytest.approx(
        np.log(150.5 / 300.5) - np.log(0.5), abs=1e-5
    )


def test_precursor_features_should_respect_tolerance_and_chance_level():
    # given signal 100 ppm away from the precursor and signal halfway between M and M+1
    spacing = ISOTOPE_DISTANCE / 2
    survey = _survey([(5.0, [(500.05, 40.0), (500.0 + 0.5 * spacing, 9.0)])])

    # when
    features = survey.precursor_features(
        np.array([500.0]), np.array([2]), np.array([5.0]), tolerance_ppm=20.0
    )

    # then nothing counts as the precursor, and the halfway signal is the chance level
    row = features.iloc[0]
    assert row["ms1_ln_m0"] == 0.0
    assert row["ms1_ln_off"] == pytest.approx(np.log1p(9.0), rel=1e-5)
    assert row["ms1_excess"] < 0


def test_precursor_features_should_treat_every_candidate_on_its_own_charge():
    # given the same m/z as charge 2 and charge 3: the M+1 peak of charge 3 is not the M+1 of charge 2
    survey = _survey([(1.0, [(600.0, 10.0), (600.0 + ISOTOPE_DISTANCE / 3, 20.0)])])

    # when
    features = survey.precursor_features(
        np.array([600.0, 600.0]),
        np.array([2, 3]),
        np.array([1.0, 1.0]),
        tolerance_ppm=20.0,
    )

    # then
    assert features["ms1_ln_m1"].iloc[0] == 0.0
    assert features["ms1_ln_m1"].iloc[1] == pytest.approx(np.log1p(20.0), rel=1e-5)


def test_from_desummed_hdf_should_read_spectra_in_retention_time_order(tmp_path):
    # given a de-summed file whose survey spectra are stored out of order, retention time in minutes
    path = str(tmp_path / "run.hdf")
    with h5py.File(path, "w") as f:
        group = f.create_group("ms_data/ms1")
        group["peak_df/mz"] = np.array([400.0, 401.0, 500.0], dtype=np.float32)
        group["peak_df/Intensity"] = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        group["spectrum_df/peak_start_idx"] = np.array([2, 0])
        group["spectrum_df/peak_stop_idx"] = np.array([3, 2])
        group["spectrum_df/rt"] = np.array([0.2, 0.1])

    # when
    survey = Ms1Survey.from_desummed_hdf(path)

    # then
    np.testing.assert_allclose(survey.rt_seconds, [6.0, 12.0])
    np.testing.assert_array_equal(survey.starts, [0, 2])
    np.testing.assert_array_equal(survey.stops, [2, 3])


def test_from_desummed_hdf_should_return_none_without_survey_spectra(tmp_path):
    # given
    path = str(tmp_path / "run.hdf")
    with h5py.File(path, "w") as f:
        f.create_group("ms_data/peak_df")

    # when / then
    assert Ms1Survey.from_desummed_hdf(path) is None
