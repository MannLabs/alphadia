"""Spectral library of the Rust (alphadia-search-rs) backend."""

import logging

import numpy as np
import pandas as pd
from alphabase.io.hdf import HDF_File
from alphabase.spectral_library.flat import SpecLibFlat
from alphadia_search_rs import DIAData as DiaDataRust
from alphadia_search_rs import SpecLibFlat as SpecLibFlatRust

from alphadia.constants.keys import CalibCols
from alphadia.workflow.managers.calibration_manager import (
    CalibrationEstimators,
    CalibrationGroups,
    CalibrationManager,
)
from alphadia.workflow.peptidecentric.column_name_handler import ColumnNameHandler

logger = logging.getLogger()

# Precursor columns that the Rust library holds. The annotations hold the other precursor columns.
RUST_PRECURSOR_COLUMNS = [
    "precursor_idx",
    CalibCols.MZ_LIBRARY,
    CalibCols.RT_LIBRARY,
    "nAA",
    "charge",
    "decoy",
    "elution_group_idx",
    "channel",
    "flat_frag_start_idx",
    "flat_frag_stop_idx",
]

# Annotation columns that the Rust library also reads, as optional precursor annotations.
_RUST_ANNOTATION_COLUMNS = {
    "charge": np.uint8,
    "decoy": np.uint8,
    "elution_group_idx": np.uint64,
    "channel": np.int64,
}


class RustSpectralLibrary:
    """A view of the Rust spectral library and the precursor annotations that only alphaDIA uses.

    The Rust library holds the fragments, the precursor columns of `RUST_PRECURSOR_COLUMNS` and the search values.
    The annotations hold the other precursor columns, e.g. `sequence`, `mods` and `proteins`. All views of a library
    share the same annotations and do not change them. A view is not changed after it is made: the methods that
    select precursors or set search values return a new view.
    """

    def __init__(self, speclib: SpecLibFlatRust, annotations: pd.DataFrame) -> None:
        """Initialize the library.

        Parameters
        ----------
        speclib : SpecLibFlatRust
            View of the Rust library
        annotations : pd.DataFrame
            Precursor columns that the Rust library does not hold, with the index `precursor_idx`.
            It holds at least the precursors of `speclib`.
        """
        self._speclib = speclib
        self._annotations = annotations

    @classmethod
    def from_hdf(cls, path: str) -> "RustSpectralLibrary":
        """Read the flat library that alphabase `SpecLibFlat.save_hdf` wrote to `path`.

        The fragments are read only by the Rust library. The library values are the search values.
        """
        speclib = SpecLibFlatRust.from_hdf(path)
        precursor_df = HDF_File(path).library.precursor_df.values
        return cls(speclib, _annotations(precursor_df))

    @classmethod
    def from_speclib(
        cls,
        speclib: SpecLibFlat,
        *,
        rt_column: str = CalibCols.RT_LIBRARY,
        precursor_mz_column: str = CalibCols.MZ_LIBRARY,
        fragment_mz_column: str = CalibCols.MZ_LIBRARY,
    ) -> "RustSpectralLibrary":
        """Convert an alphabase flat library. The given columns are the search values.

        The result does not refer to `speclib`, so `speclib` can be deleted after the conversion.
        """
        precursor_df = speclib.precursor_df
        fragment_df = speclib.fragment_df

        annotation_kwargs = {
            f"precursor_{column}": precursor_df[column].to_numpy(dtype=dtype)
            for column, dtype in _RUST_ANNOTATION_COLUMNS.items()
            if column in precursor_df.columns
        }
        speclib_rust = SpecLibFlatRust.from_arrays(
            precursor_df["precursor_idx"].to_numpy(dtype=np.uint64),
            precursor_df[CalibCols.MZ_LIBRARY].to_numpy(dtype=np.float32),
            precursor_df[precursor_mz_column].to_numpy(dtype=np.float32),
            precursor_df[CalibCols.RT_LIBRARY].to_numpy(dtype=np.float32),
            precursor_df[rt_column].to_numpy(dtype=np.float32),
            precursor_df["nAA"].to_numpy(dtype=np.uint8),
            precursor_df["flat_frag_start_idx"].to_numpy(dtype=np.uint64),
            precursor_df["flat_frag_stop_idx"].to_numpy(dtype=np.uint64),
            fragment_df[CalibCols.MZ_LIBRARY].to_numpy(dtype=np.float32),
            fragment_df[fragment_mz_column].to_numpy(dtype=np.float32),
            fragment_df["intensity"].to_numpy(dtype=np.float32),
            fragment_df["cardinality"].to_numpy(dtype=np.uint8),
            fragment_df["charge"].to_numpy(dtype=np.uint8),
            fragment_df["loss_type"].to_numpy(dtype=np.uint8),
            fragment_df["number"].to_numpy(dtype=np.uint8),
            fragment_df["position"].to_numpy(dtype=np.uint8),
            fragment_df["type"].to_numpy(dtype=np.uint8),
            **annotation_kwargs,
        )
        return cls(speclib_rust, _annotations(precursor_df))

    @property
    def speclib(self) -> SpecLibFlatRust:
        """The Rust library, which the alphadia-search-rs search functions take."""
        return self._speclib

    @property
    def num_precursors(self) -> int:
        """Number of precursors of this view."""
        return self._speclib.num_precursors

    @property
    def num_targets(self) -> int:
        """Number of target precursors of this view."""
        return self._speclib.num_targets

    @property
    def num_fragments(self) -> int:
        """Number of fragments of the precursors of this view."""
        return self._speclib.num_fragments

    @property
    def precursor_idx(self) -> np.ndarray:
        """The `precursor_idx` values of this view, ascending."""
        return self._speclib.precursor_idx

    @property
    def elution_group_idx(self) -> np.ndarray:
        """The `elution_group_idx` values of this view, in the order of `precursor_idx`."""
        return self._speclib.elution_group_idx

    def _view(self, speclib: SpecLibFlatRust) -> "RustSpectralLibrary":
        return RustSpectralLibrary(speclib, self._annotations)

    def for_run(
        self, dia_data: DiaDataRust, channels: list[int] | None = None
    ) -> "RustSpectralLibrary":
        """Return the view for the search of `dia_data`, see `SpecLibFlatRust.for_run`.

        The library RT is scaled to the RT range of `dia_data`, the precursors outside the m/z range of the DIA cycle
        are removed and, if `channels` is given, only the precursors of `channels` are kept.
        """
        return self._view(self._speclib.for_run(dia_data, channels))

    def subset(self, precursor_idx: np.ndarray) -> "RustSpectralLibrary":
        """Return the view with only the precursors in `precursor_idx`. The search values are kept."""
        return self._view(
            self._speclib.subset(np.asarray(precursor_idx, dtype=np.uint64))
        )

    def calibrated(
        self,
        calibration_manager: CalibrationManager,
        column_name_handler: ColumnNameHandler,
    ) -> "RustSpectralLibrary":
        """Return the view with the search values of the current calibration.

        A calibrated value is used only if `column_name_handler` selects the calibrated column, as for the Python
        library.
        """

        def estimator_if(is_calibrated: bool, group: str, name: str):  # noqa: FBT001
            if not is_calibrated:
                return None
            return calibration_manager.get_estimator(group, name).rust_estimator

        return self._view(
            self._speclib.calibrated(
                rt=estimator_if(
                    column_name_handler.get_rt_column() == CalibCols.RT_CALIBRATED,
                    CalibrationGroups.PRECURSOR,
                    CalibrationEstimators.RT,
                ),
                precursor_mz=estimator_if(
                    column_name_handler.get_precursor_mz_column()
                    == CalibCols.MZ_CALIBRATED,
                    CalibrationGroups.PRECURSOR,
                    CalibrationEstimators.MZ,
                ),
                fragment_mz=estimator_if(
                    column_name_handler.get_fragment_mz_column()
                    == CalibCols.MZ_CALIBRATED,
                    CalibrationGroups.FRAGMENT,
                    CalibrationEstimators.MZ,
                ),
            )
        )

    @property
    def precursor_df(self) -> pd.DataFrame:
        """All precursor columns of this view, with the library values. Made on each call."""
        return self.get_precursor_df()

    def get_precursor_df(
        self,
        precursor_idx: np.ndarray | None = None,
        *,
        rt_column: str = CalibCols.RT_LIBRARY,
        precursor_mz_column: str = CalibCols.MZ_LIBRARY,
        columns: list[str] | None = None,
    ) -> pd.DataFrame:
        """Return the precursor columns of the Rust library and the annotations as one table.

        Parameters
        ----------
        precursor_idx : np.ndarray, optional
            The precursors of the table. All precursors of this view if None.
        rt_column : str
            The column that gets the search RT. `CalibCols.RT_LIBRARY` leaves the search RT out.
        precursor_mz_column : str
            The column that gets the search m/z. `CalibCols.MZ_LIBRARY` leaves the search m/z out.
        columns : list[str], optional
            The columns of the table in addition to `precursor_idx`. All columns if None.

        Returns
        -------
        pd.DataFrame
            One row per precursor, in the order of `precursor_idx`, with `RUST_PRECURSOR_COLUMNS`, the search columns
            and the annotation columns. The integer columns are int64 as in alphabase libraries.
        """
        speclib = (
            self._speclib
            if precursor_idx is None
            else self.subset(np.unique(precursor_idx)).speclib
        )
        table = speclib.precursor_table()
        search_columns = {"rt": rt_column, "mz": precursor_mz_column}

        precursor_df = pd.DataFrame(
            {
                column: values.astype(np.int64)
                if np.issubdtype(values.dtype, np.integer)
                else values.astype(np.float64)
                for column, values in table.items()
                if column not in search_columns
            }
        )
        for column, name in search_columns.items():
            if name not in RUST_PRECURSOR_COLUMNS:
                precursor_df[name] = table[column].astype(np.float64)

        annotation_columns = [
            column
            for column in self._annotations.columns
            if column not in precursor_df.columns
            and (columns is None or column in columns)
        ]
        if annotation_columns:
            annotations = self._annotations[annotation_columns].reindex(
                precursor_df["precursor_idx"].values
            )
            for column in annotation_columns:
                precursor_df[column] = annotations[column].values

        if columns is not None:
            precursor_df = precursor_df[
                ["precursor_idx"]
                + [c for c in columns if c in precursor_df.columns and c != "precursor_idx"]
            ]
        return precursor_df

    def get_fragment_df(self, precursor_idx: np.ndarray) -> pd.DataFrame:
        """Return the library fragments of the precursors in `precursor_idx`.

        The columns are `precursor_idx`, `mz_library`, `mz`, `intensity`, `cardinality`, `charge`, `loss_type`,
        `number`, `position` and `type`. `mz` is the search m/z.
        """
        return pd.DataFrame(
            self.subset(np.unique(precursor_idx)).speclib.fragment_table()
        )

    def log_stats(self) -> None:
        """Log basic statistics of the library, as `LogFlatLibraryStats` does for alphabase libraries."""
        logger.info("============ Library Stats ============")
        logger.info(f"Number of precursors: {self.num_precursors:,}")
        logger.info(f"\tthereof targets:{self.num_targets:,}")
        logger.info(f"\tthereof decoys: {self.num_precursors - self.num_targets:,}")
        n_elution_groups = len(np.unique(self.elution_group_idx))
        logger.info(f"Number of elution groups: {n_elution_groups:,}")
        logger.info(f"Number of fragments: {self.num_fragments:,}")
        logger.info("=======================================")


def _annotations(precursor_df: pd.DataFrame) -> pd.DataFrame:
    """Return the precursor columns that the Rust library does not hold, with the index `precursor_idx`."""
    columns = [c for c in precursor_df.columns if c not in RUST_PRECURSOR_COLUMNS]
    annotations = precursor_df[columns].copy()
    annotations.index = pd.Index(
        precursor_df["precursor_idx"].to_numpy(dtype=np.int64), name="precursor_idx"
    )
    return annotations
