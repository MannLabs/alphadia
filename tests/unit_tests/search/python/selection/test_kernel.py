import numpy as np
import pytest
from scipy.stats import multivariate_normal as scipy_multivariate_normal

from alphadia.search.python.selection.kernel import GaussianKernel, multivariate_normal


def test_multivariate_normal():
    x1_values = np.random.uniform(0, 100, size=100).astype(np.float32)
    x2_values = np.random.uniform(0, 100, size=100).astype(np.float32)

    x = np.stack([x1_values, x2_values], axis=1)

    mu = np.mean(x, axis=0, keepdims=True)
    cov = np.array([[1000, 0], [0, 1000]], dtype=np.float32)

    y = multivariate_normal(x, mu, cov)

    assert y.ndim == 1
    assert y.shape[0] == 100

    assert np.all(y >= 0)

    max_idx = np.argmin(np.sum((x - mu) ** 2, axis=1))
    assert max_idx == np.argmax(y)


class FakeDiaData:
    def __init__(self, has_mobility, rt_values, mobility_values, cycle):
        self.has_mobility = has_mobility
        self.rt_values = rt_values
        self.mobility_values = mobility_values
        self.cycle = cycle


@pytest.mark.parametrize(
    "has_mobility, kernel_height, kernel_width, cycle_shape",
    [
        (False, 11, 11, (1, 4, 1, 2)),
        (True, 11, 11, (1, 4, 1, 2)),
        (False, 10, 10, (1, 4, 1, 2)),
        (True, 10, 10, (1, 4, 1, 2)),
        (False, 11, 11, (1, 4, 10, 2)),
        (True, 11, 11, (1, 4, 10, 2)),
        (False, 10, 10, (1, 4, 10, 2)),
        (True, 10, 10, (1, 4, 10, 2)),
    ],
)
def test_gaussian_kernel(has_mobility, kernel_height, kernel_width, cycle_shape):
    kernel = GaussianKernel(
        FakeDiaData(
            has_mobility,
            np.arange(0, 1000, 1).astype(np.float32),
            np.linspace(0.1, 0, 10).astype(np.float32),
            cycle=np.ones(cycle_shape, dtype=np.float32),
        ),
        kernel_height=kernel_height,
        kernel_width=kernel_width,
    )

    mat = kernel.get_dense_matrix()

    # assert all dims even
    assert all([i % 2 == 0 for i in mat.shape])
    # assert all values non nan
    assert np.all(~np.isnan(mat))

    assert mat.dtype == np.float32


def test_multivariate_normal_matches_scipy_pdf():
    """multivariate_normal must match scipy.stats.multivariate_normal.pdf for D=2 and D=3."""
    rng = np.random.default_rng(0)
    for dim in (2, 3):
        x = rng.normal(size=(50, dim)).astype(np.float64)
        mu = rng.normal(size=(1, dim)).astype(np.float64)
        cov = np.diag(np.arange(1, dim + 1, dtype=np.float64) ** 2)

        observed = multivariate_normal(x, mu, cov)
        expected = scipy_multivariate_normal.pdf(x, mean=mu[0], cov=cov)

        np.testing.assert_allclose(observed, expected, rtol=1e-6, atol=1e-8)


def test_gaussian_kernel_2d_uses_standard_deviation_squared_as_variance():
    """GaussianKernel.gaussian_kernel_2d must treat sigma_x and sigma_y as standard deviations, not variances."""
    size_x, size_y = 30, 30
    sigma_x, sigma_y = 4.0, 2.0

    kernel = GaussianKernel.gaussian_kernel_2d(size_x, size_y, sigma_x, sigma_y)

    x, y = np.meshgrid(
        np.arange(-size_x // 2, size_x // 2), np.arange(-size_y // 2, size_y // 2)
    )
    xy = np.column_stack((x.flatten(), y.flatten())).astype(np.float64)
    expected = scipy_multivariate_normal.pdf(
        xy, mean=[0.0, 0.0], cov=np.diag([sigma_x**2, sigma_y**2])
    ).reshape(size_y, size_x)

    np.testing.assert_allclose(kernel, expected, rtol=1e-5, atol=1e-6)
    # At x = sigma_x, y = 0, a 2D Gaussian decays by exp(-0.5) relative to the origin
    center_y, center_x = size_y // 2, size_x // 2
    np.testing.assert_allclose(
        kernel[center_y, center_x + int(sigma_x)] / kernel[center_y, center_x],
        np.exp(-0.5),
        rtol=1e-5,
    )
