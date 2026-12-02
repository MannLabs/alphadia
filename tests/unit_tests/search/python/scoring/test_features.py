import numba as nb
import numpy as np
import pytest

from alphadia.constants.settings import NUM_FEATURES
from alphadia.search.python.scoring.features.fragment_features import center_envelope_1d
from alphadia.search.python.scoring.features.profile_features import profile_features


@pytest.mark.parametrize(
    "input_array, expected_output",
    [
        (
            np.array([[1, 1, 1, 1, 1, 1, 1]], dtype=np.float64),
            np.array(
                [
                    [1, 1, 1, 1, 1, 1, 1],
                ],
                dtype=np.float64,
            ),
        ),
        (
            np.array([[100, 10, 1, 1, 1, 10, 100]], dtype=np.float64),
            np.array([[1, 1, 1, 1, 1, 1, 1]], dtype=np.float64),
        ),
        (
            np.array([[100, 0, 0, 1, 0, 0, 100]], dtype=np.float64),
            np.array([[0, 0, 0, 1, 0, 0, 0]], dtype=np.float64),
        ),
        (
            np.array([[1, 1, 1, 1, 1, 1, 1, 1]], dtype=np.float64),
            np.array(
                [
                    [1, 1, 1, 1, 1, 1, 1, 1],
                ],
                dtype=np.float64,
            ),
        ),
        (
            np.array([[100, 10, 1, 1, 1, 1, 10, 100]], dtype=np.float64),
            np.array([[1, 1, 1, 1, 1, 1, 1, 1]], dtype=np.float64),
        ),
        (
            np.array([[100, 0, 0, 1, 1, 0, 0, 100]], dtype=np.float64),
            np.array([[0, 0, 0, 1, 1, 0, 0, 0]], dtype=np.float64),
        ),
    ],
)
def test_center_envelope_1d_simple(input_array, expected_output):
    # given

    # when
    center_envelope_1d(input_array)

    # then
    np.testing.assert_array_almost_equal(input_array, expected_output)


def test_center_envelope_1d_multiple_rows():
    # given
    shape = (10, 11)

    input_array = np.random.rand(*shape)
    output_array = input_array.copy()
    # when
    center_envelope_1d(input_array)

    # then
    assert output_array.shape == input_array.shape
    assert np.all(input_array[:, 0] <= output_array[:, 0])
    assert np.all(input_array[:, -1] <= output_array[:, -1])


def test_center_envelope_1d_empty_array():
    # given
    x = np.array([[]], dtype=np.float64)

    # when
    center_envelope_1d(x)

    # then
    assert x.shape == (1, 0)


@nb.experimental.jitclass(
    [
        ("rt_values", nb.float32[::1]),
        ("mobility_values", nb.float32[::1]),
        ("has_mobility", nb.boolean),
    ]
)
class _MockDiaData:
    def __init__(self, rt_values, mobility_values, has_mobility):
        self.rt_values = rt_values
        self.mobility_values = mobility_values
        self.has_mobility = has_mobility


@pytest.mark.parametrize("experimental_xic", [True, False])
def test_profile_features_top3_b_and_y_ion_correlations(experimental_xic: bool):
    """top3_b_ion_correlation and top3_y_ion_correlation must select top-3 ions within each ion type after intensity sorting."""
    # Fragments ordered by m/z (not intensity):
    # idx 0: b-ion (98), low intensity, poor XIC correlation (anti-correlated profile)
    # idx 1: b-ion (98), high intensity, strong XIC correlation
    # idx 2: y-ion (121), low intensity, poor XIC correlation (anti-correlated profile)
    # idx 3: y-ion (121), high intensity, strong XIC correlation
    # idx 4: y-ion (121), medium intensity, strong XIC correlation
    # idx 5: y-ion (121), highest intensity, strong XIC correlation
    # idx 6: b-ion (98), second-highest intensity among b-ions, strong XIC correlation
    # idx 7: b-ion (98), third-highest intensity among b-ions, strong XIC correlation
    raw_intensity = np.array(
        [0.05, 0.25, 0.04, 0.30, 0.18, 0.40, 0.20, 0.15], dtype=np.float32
    )
    fragment_intensity = raw_intensity / np.sum(raw_intensity)
    fragment_type = np.array([98, 98, 121, 121, 121, 121, 98, 98], dtype=np.uint8)

    good_xic = np.array([0.0, 1.0, 5.0, 10.0, 5.0, 1.0, 0.0], dtype=np.float32)
    bad_xic = np.array([10.0, 5.0, 1.0, 0.0, 1.0, 5.0, 10.0], dtype=np.float32)
    profiles = np.stack(
        [bad_xic, good_xic, bad_xic, good_xic, good_xic, good_xic, good_xic, good_xic]
    )
    fragments_frame_profile = profiles[:, np.newaxis, :].copy()
    fragments_scan_profile = np.ones((8, 1, 2), dtype=np.float32)
    template_frame_profile = good_xic[np.newaxis, :].copy()
    template_scan_profile = np.ones((1, 2), dtype=np.float32)
    observation_importance = np.array([1.0], dtype=np.float32)

    dia_data = _MockDiaData(
        np.arange(20, dtype=np.float32),
        np.array([1e-6, 0.0], dtype=np.float32),
        False,
    )
    feature_array = np.zeros(NUM_FEATURES, dtype=np.float32)

    corr_list = profile_features(
        dia_data,
        fragment_intensity,
        fragment_type,
        observation_importance,
        fragments_scan_profile,
        fragments_frame_profile,
        template_scan_profile,
        template_frame_profile,
        0,
        2,
        0,
        7,
        feature_array,
        experimental_xic,
    )

    # Independent oracle: sort by descending library intensity, then filter by ion type
    order = np.argsort(fragment_intensity)[::-1]
    expected_top3_b = [i for i in order if fragment_type[i] == 98][:3]
    expected_top3_y = [i for i in order if fragment_type[i] == 121][:3]
    assert expected_top3_b == [1, 6, 7]
    assert expected_top3_y == [5, 3, 4]

    expected_b_corr = float(np.mean(corr_list[expected_top3_b]))
    expected_y_corr = float(np.mean(corr_list[expected_top3_y]))

    np.testing.assert_allclose(feature_array[34], expected_b_corr, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(feature_array[36], expected_y_corr, rtol=1e-5, atol=1e-6)
    assert feature_array[35] == 4.0
    assert feature_array[37] == 4.0
