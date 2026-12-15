"""Tests for the MS2 quality control of the transfer learning library."""

import numpy as np
import pandas as pd
from alphabase.spectral_library.base import SpecLibBase

from alphadia.outputtransform.outputaccumulator import ms2_quality_control

CHARGED_FRAG_TYPES = ["b_z1", "y_z1"]


def _spec_lib(intensities: np.ndarray, correlations: np.ndarray) -> SpecLibBase:
    """A library of one precursor that owns all the given fragment rows."""
    spec_lib = SpecLibBase()
    spec_lib.charged_frag_types = CHARGED_FRAG_TYPES
    spec_lib._precursor_df = pd.DataFrame(
        {"frag_start_idx": [0], "frag_stop_idx": [len(intensities)]}
    )
    spec_lib._fragment_intensity_df = pd.DataFrame(
        intensities, columns=CHARGED_FRAG_TYPES
    )
    spec_lib._fragment_correlation_df = pd.DataFrame(
        correlations, columns=CHARGED_FRAG_TYPES
    )
    return spec_lib


def test_precursor_with_well_correlated_fragments_is_used_for_ms2():
    # Given: a precursor whose fragments all correlate well with its elution profile
    spec_lib = _spec_lib(
        np.array([[1.0, 1.0], [1.0, 1.0]], dtype=np.float32),
        np.array([[0.9, 0.9], [0.9, 0.9]], dtype=np.float32),
    )

    # When: the quality control runs with a cutoff below that correlation
    result = ms2_quality_control(spec_lib, precursor_correlation_cutoff=0.5)

    # Then: the precursor trains the MS2 model
    assert bool(result.precursor_df["use_for_ms2"][0])


def test_precursor_with_poorly_correlated_fragments_is_not_used_for_ms2():
    # Given: a precursor whose fragments correlate poorly with its elution profile
    spec_lib = _spec_lib(
        np.array([[1.0, 1.0], [1.0, 1.0]], dtype=np.float32),
        np.array([[0.2, 0.2], [0.2, 0.2]], dtype=np.float32),
    )

    # When: the quality control runs with a cutoff above that correlation
    result = ms2_quality_control(spec_lib, precursor_correlation_cutoff=0.5)

    # Then: the precursor does not train the MS2 model
    assert not bool(result.precursor_df["use_for_ms2"][0])


def test_intensity_of_a_fragment_below_the_correlation_ratio_is_removed():
    # Given: a precursor with three well correlated fragments and one that correlates much less
    intensities = np.array([[1.0, 1.0], [1.0, 2.0]], dtype=np.float32)
    correlations = np.array([[0.9, 0.9], [0.9, 0.1]], dtype=np.float32)
    spec_lib = _spec_lib(intensities, correlations)

    # When: the quality control runs
    result = ms2_quality_control(
        spec_lib, precursor_correlation_cutoff=0.5, fragment_correlation_ratio=0.75
    )

    # Then: only the poorly correlated fragment loses its intensity
    np.testing.assert_array_equal(
        result.fragment_intensity_df.to_numpy(),
        np.array([[1.0, 1.0], [1.0, 0.0]], dtype=np.float32),
    )


def test_fragments_without_intensity_do_not_count_towards_the_median():
    # Given: a precursor whose fragments without intensity have a high correlation
    intensities = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.float32)
    correlations = np.array([[0.2, 1.0], [1.0, 1.0]], dtype=np.float32)
    spec_lib = _spec_lib(intensities, correlations)

    # When: the quality control runs
    result = ms2_quality_control(spec_lib, precursor_correlation_cutoff=0.5)

    # Then: the median is the correlation of the one fragment with intensity, which is below the cutoff
    assert not bool(result.precursor_df["use_for_ms2"][0])
