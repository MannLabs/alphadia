"""Unit tests for the peptidecentric workflow utils."""

import numpy as np
import pandas as pd
from alphabase.spectral_library.flat import SpecLibFlat

from alphadia.outputtransform.quantification.quant_builder import (
    INTENSITY_LIBRARY_COLUMN,
)
from alphadia.workflow.peptidecentric.utils import (
    AVERAGINE_MPLUS1_PER_DALTON,
    add_library_fragment_intensity,
)


def _flat_library():
    library = SpecLibFlat()
    library._precursor_df = pd.DataFrame(
        {
            "precursor_idx": [5, 7],
            "flat_frag_start_idx": [0, 2],
            "flat_frag_stop_idx": [2, 5],
        }
    )
    library._fragment_df = pd.DataFrame(
        {
            "number": [1, 2, 1, 2, 3],
            "type": [121, 121, 98, 121, 121],
            "charge": [1, 1, 1, 1, 2],
            "loss_type": [0, 0, 0, 0, 0],
            "intensity": [1.0, 0.5, 0.2, 1.0, 0.7],
        }
    )
    return library


def test_add_library_fragment_intensity_matches_fragments_by_ion():
    # given quantified fragments in a different order than the library, one of them unknown to it
    fragments_df = pd.DataFrame(
        {
            "precursor_idx": np.array([7, 5, 7, 5], dtype=np.uint32),
            "number": np.array([3, 2, 1, 9], dtype=np.uint8),
            "type": np.array([121, 121, 98, 121], dtype=np.uint8),
            "charge": np.array([2, 1, 1, 1], dtype=np.uint8),
            "loss_type": np.array([0, 0, 0, 0], dtype=np.uint8),
            "intensity": [10.0, 20.0, 30.0, 40.0],
        }
    )

    # when
    result = add_library_fragment_intensity(fragments_df, _flat_library())

    # then
    np.testing.assert_allclose(result[INTENSITY_LIBRARY_COLUMN], [0.7, 0.5, 0.2, 0.0])
    np.testing.assert_allclose(result["intensity"], fragments_df["intensity"])


def test_add_library_fragment_intensity_scales_mplus1_rows_by_the_expected_isotope_ratio():
    # Given: the monoisotopic row and the M+1 row of one library fragment with a mass of 1000 Da
    fragments_df = pd.DataFrame(
        {
            "precursor_idx": np.array([7, 7], dtype=np.uint32),
            "number": np.array([3, 3], dtype=np.uint8),
            "type": np.array([121, 121], dtype=np.uint8),
            "charge": np.array([2, 2], dtype=np.uint8),
            "loss_type": np.array([0, 0], dtype=np.uint8),
            "isotope": np.array([0, 1], dtype=np.uint8),
            "mz": np.array([500.0, 500.0], dtype=np.float32),
            "intensity": [10.0, 5.0],
        }
    )

    # When: the library intensity is added
    result = add_library_fragment_intensity(fragments_df, _flat_library())

    # Then: the M+1 row has the library intensity of its fragment times the expected M+1 to monoisotopic ratio
    expected_mplus1_ratio = AVERAGINE_MPLUS1_PER_DALTON * 1000.0
    np.testing.assert_allclose(
        result[INTENSITY_LIBRARY_COLUMN], [0.7, 0.7 * expected_mplus1_ratio], rtol=1e-6
    )
