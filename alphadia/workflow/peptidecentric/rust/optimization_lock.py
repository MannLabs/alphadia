"""Optimization lock of the Rust (alphadia-search-rs) backend."""

import numpy as np
import pandas as pd

from alphadia.workflow.optimizers.optimization_lock import OptimizationLock
from alphadia.workflow.peptidecentric.rust.library import RustSpectralLibrary


class RustOptimizationLock(OptimizationLock):
    """Optimization lock on a `RustSpectralLibrary`.

    A batch is a view of the run library, so a batch does not copy the fragments. The batch keeps the library values
    as search values: the extraction handler of a batch calibrates it, see `RustSpectralLibrary.calibrated`.
    """

    _library: RustSpectralLibrary
    batch_library: RustSpectralLibrary | None

    def _library_elution_groups(self) -> np.ndarray:
        # The Rust library is sorted by precursor_idx, so the elution groups are in the order of their first precursor.
        return pd.unique(self._library.elution_group_idx)

    def _batch_library(self, eg_idxes: np.ndarray) -> RustSpectralLibrary:
        is_in_batch = np.isin(self._library.elution_group_idx, eg_idxes)
        return self._library.subset(self._library.precursor_idx[is_in_batch])

    def update_with_calibration(self, calibration_manager) -> None:
        """Do nothing: the extraction handler of a batch applies the current calibration."""
