from unittest.mock import MagicMock

import pytest

from alphadia.constants.keys import CalibCols
from alphadia.workflow.managers.calibration_manager import (
    CalibrationEstimators,
    CalibrationGroups,
)
from alphadia.workflow.peptidecentric.column_name_handler import ColumnNameHandler


def _handler(*, fragment_mz_fitted: bool, initial_column: str | None) -> ColumnNameHandler:
    estimator = MagicMock(is_fitted=fragment_mz_fitted)
    calibration_manager = MagicMock()
    calibration_manager.estimator_groups = {
        CalibrationGroups.FRAGMENT: {CalibrationEstimators.MZ: estimator}
    }
    return ColumnNameHandler(
        calibration_manager,
        dia_data_has_ms1=False,
        dia_data_has_mobility=False,
        fragment_mz_initial_column=initial_column,
    )


@pytest.mark.parametrize(
    ("fragment_mz_fitted", "initial_column", "expected"),
    [
        (False, None, CalibCols.MZ_LIBRARY),
        (False, CalibCols.MZ_INITIAL, CalibCols.MZ_INITIAL),
        (True, None, CalibCols.MZ_CALIBRATED),
        (True, CalibCols.MZ_INITIAL, CalibCols.MZ_CALIBRATED),
    ],
)
def test_fragment_mz_column_starts_at_the_initial_column_until_calibrated(
    fragment_mz_fitted, initial_column, expected
):
    """Test that the initial fragment m/z is searched only while the fragment m/z calibration is not fitted."""
    # Given / When
    handler = _handler(
        fragment_mz_fitted=fragment_mz_fitted, initial_column=initial_column
    )

    # Then
    assert handler.get_fragment_mz_column() == expected
