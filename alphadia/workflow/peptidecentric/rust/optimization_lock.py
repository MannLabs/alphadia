"""Optimization lock of the Rust (alphadia-search-rs) backend."""

from functools import cached_property

import numpy as np
import pandas as pd

from alphadia.workflow.optimizers.optimization_lock import OptimizationLock
from alphadia.workflow.peptidecentric.rust.library import RustSpectralLibrary


class RustOptimizationLock(OptimizationLock):
    """Optimization lock on a `RustSpectralLibrary`.

    A batch is a view of the run library and shares its fragments. The search values of a batch are the library
    values. The extraction handler of a batch calibrates it, see `RustSpectralLibrary.calibrated`.
    """

    _library: RustSpectralLibrary
    batch_library: RustSpectralLibrary | None

    @cached_property
    def _precursor_elution_groups(self) -> pd.DataFrame:
        """The `precursor_idx` and `elution_group_idx` of the library, ordered by `precursor_idx`."""
        return self._library.get_precursor_df(columns=["elution_group_idx"])

    def _library_elution_groups(self) -> np.ndarray:
        # The table is ordered by precursor_idx, so the elution groups are in the order of their first precursor.
        return self._precursor_elution_groups["elution_group_idx"].unique()

    def _batch_library(self, eg_idxes: np.ndarray) -> RustSpectralLibrary:
        table = self._precursor_elution_groups
        return self._library.subset(
            table.loc[table["elution_group_idx"].isin(eg_idxes), "precursor_idx"]
        )

    def update_with_calibration(self, calibration_manager) -> None:
        """Keep the library values in the batch library. The extraction handler of a batch applies the current calibration."""
