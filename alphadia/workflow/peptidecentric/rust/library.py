"""Spectral library of the Rust (alphadia-search-rs) backend."""

import logging

import numpy as np
import pandas as pd
from alphabase.io.hdf import HDF_File
from alphabase.spectral_library.flat import SpecLibFlat
from alphadia_search_rs import DIAData as DiaDataRust
from alphadia_search_rs import SpecLibFlat as SpecLibFlatRust

from alphadia.calibration.estimator import CalibrationEstimator
from alphadia.constants.keys import CalibCols
from alphadia.workflow.managers.calibration_manager import (
    CalibrationEstimators,
    CalibrationGroups,
    CalibrationManager,
)
from alphadia.workflow.peptidecentric.column_name_handler import ColumnNameHandler

logger = logging.getLogger()

# Precursor columns of the Rust library, with the types that `SpecLibFlatRust.from_columns` takes.
# The annotations of `RustSpectralLibrary` hold all other precursor columns.
RUST_PRECURSOR_COLUMNS = {
    "precursor_idx": np.uint64,
    CalibCols.MZ_LIBRARY: np.float32,
    CalibCols.RT_LIBRARY: np.float32,
    "nAA": np.uint8,
    "charge": np.uint8,
    "decoy": np.uint8,
    "elution_group_idx": np.uint64,
    "channel": np.int64,
    "flat_frag_start_idx": np.uint64,
    "flat_frag_stop_idx": np.uint64,
}

# Library isotope abundances M0, M+1, ... (alphabase `IsotopeGenerator`) for the MS1 features: the precursor columns
# `i_0`, `i_1`, ... up to the first that is missing. Optional: without them the MS1 features are 0.
ISOTOPE_COLUMN_PREFIX = "i_"

# Fragment columns of the Rust library, with the types that `SpecLibFlatRust.from_columns` takes.
RUST_FRAGMENT_COLUMNS = {
    CalibCols.MZ_LIBRARY: np.float32,
    "intensity": np.float32,
    "cardinality": np.uint8,
    "charge": np.uint8,
    "loss_type": np.uint8,
    "number": np.uint8,
    "position": np.uint8,
    "type": np.uint8,
}


class RustSpectralLibrary:
    """A view of the Rust spectral library and the precursor annotations that only alphaDIA uses.

    The Rust library holds the fragments, the precursor columns of `RUST_PRECURSOR_COLUMNS` and the search values.
    The annotations hold the other precursor columns, for example `sequence`, `mods` and `proteins`. All views of a
    library share the same annotations. A view does not change. `for_run`, `subset` and `calibrated` return a new
    view.
    """

    def __init__(
        self,
        speclib: SpecLibFlatRust,
        annotations: pd.DataFrame,
    ) -> None:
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

        The annotations have the precursor values that alphabase `SpecLibFlat.load_hdf` reads.
        """
        precursor_df = HDF_File(path).library.precursor_df.values
        return cls(SpecLibFlatRust.from_hdf(path), _annotations(precursor_df))

    @classmethod
    def from_speclib(cls, speclib: SpecLibFlat) -> "RustSpectralLibrary":
        """Convert an alphabase flat library. Later changes to `speclib` do not change the result."""
        precursor_df = speclib.precursor_df
        fragment_df = speclib.fragment_df
        speclib_rust = SpecLibFlatRust.from_columns(
            {
                **{
                    column: precursor_df[column].to_numpy(dtype=dtype)
                    for column, dtype in RUST_PRECURSOR_COLUMNS.items()
                },
                **{
                    column: precursor_df[column].to_numpy(dtype=np.float32)
                    for column in isotope_columns(precursor_df.columns)
                },
            },
            {
                column: fragment_df[column].to_numpy(dtype=dtype)
                for column, dtype in RUST_FRAGMENT_COLUMNS.items()
            },
        )
        return cls(speclib_rust, _annotations(precursor_df))

    @property
    def speclib(self) -> SpecLibFlatRust:
        """The Rust library for the search functions of alphadia-search-rs."""
        return self._speclib

    @property
    def rt_column(self) -> str:
        """Name of the search RT column.

        It is `CalibCols.RT_CALIBRATED` if `calibrated` calibrated the RT, else `CalibCols.RT_LIBRARY`.
        """
        return (
            CalibCols.RT_CALIBRATED
            if self._speclib.is_rt_calibrated
            else CalibCols.RT_LIBRARY
        )

    @property
    def precursor_mz_column(self) -> str:
        """Name of the search precursor m/z column.

        It is `CalibCols.MZ_CALIBRATED` if `calibrated` calibrated the precursor m/z, else `CalibCols.MZ_LIBRARY`.
        """
        return (
            CalibCols.MZ_CALIBRATED
            if self._speclib.is_precursor_mz_calibrated
            else CalibCols.MZ_LIBRARY
        )

    @property
    def columns(self) -> list[str]:
        """Names of the precursor columns that `get_precursor_df` can return."""
        search_columns = [
            c
            for c in [self.rt_column, self.precursor_mz_column]
            if c not in RUST_PRECURSOR_COLUMNS
        ]
        return [*RUST_PRECURSOR_COLUMNS, *search_columns, *self._annotations.columns]

    @property
    def has_isotopes(self) -> bool:
        """Whether the library has isotope abundances, which the MS1 features need."""
        return self._speclib.has_isotopes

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

    def _view(self, speclib: SpecLibFlatRust) -> "RustSpectralLibrary":
        return RustSpectralLibrary(speclib, self._annotations)

    def for_run(
        self, dia_data: DiaDataRust, channels: list[int] | None = None
    ) -> "RustSpectralLibrary":
        """Return the view for the search of `dia_data`, see `SpecLibFlatRust.for_run`.

        The view keeps the precursors in the m/z range of the isolation windows of the DIA cycle, as
        `init_spectral_library` does. If `channels` is given, the view keeps only the precursors of `channels`. The
        library RT is scaled to the range from the first to the last RT of `dia_data`. The search values are the
        library values.
        """
        cycle_mz = dia_data.cycle[dia_data.cycle > 0]
        return self._view(
            self._speclib.for_run(
                (float(dia_data.rt_values[0]), float(dia_data.rt_values[-1])),
                (float(cycle_mz.min()), float(cycle_mz.max())),
                channels,
            )
        )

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

        A value is calibrated only if `column_name_handler` selects the calibrated column, as for the Python library.
        `rt_column` and `precursor_mz_column` of the view give the names of the search columns.
        """

        def estimator_if(is_calibrated: bool, group: str, name: str):  # noqa: FBT001
            if not is_calibrated:
                return None
            return calibration_manager.get_estimator(group, name).rust_estimator

        speclib = self._speclib.calibrated(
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
                column_name_handler.get_fragment_mz_column() == CalibCols.MZ_CALIBRATED,
                CalibrationGroups.FRAGMENT,
                CalibrationEstimators.MZ,
            ),
        )
        return self._view(speclib)

    def ms1_calibrated(self, ms1_mz: CalibrationEstimator) -> "RustSpectralLibrary":
        """Return the view whose MS1 m/z is the prediction of `ms1_mz` for the search precursor m/z.

        See `SpecLibFlatRust.ms1_calibrated`. `ms1_mz` is fitted on the search precursor m/z of this view, so
        `calibrated` and `for_run` return views without it.
        """
        return self._view(self._speclib.ms1_calibrated(ms1_mz.rust_estimator))

    def get_precursor_df(
        self,
        precursor_idx: np.ndarray | None = None,
        columns: list[str] | None = None,
    ) -> pd.DataFrame:
        """Return precursor columns of the Rust library and the annotations as one table.

        Parameters
        ----------
        precursor_idx : np.ndarray, optional
            The precursors of the table. All precursors of this view if None.
        columns : list[str], optional
            The columns of the table in addition to `precursor_idx`, from `columns`. All columns if None.

        Returns
        -------
        pd.DataFrame
            One row per precursor, ordered by `precursor_idx`. The columns are the columns of `RUST_PRECURSOR_COLUMNS`
            and the annotation columns. If the search RT and m/z are calibrated, the table also has the columns
            `rt_column` and `precursor_mz_column`. The integer Rust columns are int64.

        Raises
        ------
        KeyError
            If the library does not have a column of `columns`.
        """
        if columns is not None:
            missing_columns = [c for c in columns if c not in self.columns]
            if missing_columns:
                raise KeyError(
                    f"The spectral library does not have the columns {missing_columns}"
                )
        view = self if precursor_idx is None else self.subset(np.unique(precursor_idx))
        search_columns = {
            name: rust_name
            for name, rust_name in [
                (self.rt_column, "rt"),
                (self.precursor_mz_column, "mz"),
            ]
            if name not in RUST_PRECURSOR_COLUMNS
        }

        def is_requested(column: str) -> bool:
            return columns is None or column in columns

        rust_columns = [
            c
            for c in RUST_PRECURSOR_COLUMNS
            if c != "precursor_idx" and is_requested(c)
        ]
        rust_columns += [
            rust_name
            for name, rust_name in search_columns.items()
            if is_requested(name)
        ]
        table = view.speclib.precursor_table(rust_columns)

        precursor_df = pd.DataFrame(
            {
                column: values.astype(np.int64)
                if np.issubdtype(values.dtype, np.integer)
                else values.astype(np.float64)
                for column, values in table.items()
            }
        ).rename(columns={v: k for k, v in search_columns.items()})

        annotation_columns = [
            c
            for c in self._annotations.columns
            if c not in precursor_df.columns and is_requested(c)
        ]
        if annotation_columns:
            annotations = self._annotations[annotation_columns].reindex(
                precursor_df["precursor_idx"].to_numpy()
            )
            for column in annotation_columns:
                precursor_df[column] = annotations[column].to_numpy()
        return precursor_df

    def log_stats(self) -> None:
        """Log basic statistics of the library, as `LogFlatLibraryStats` does for alphabase libraries."""
        elution_group_idx = self.get_precursor_df(columns=["elution_group_idx"])[
            "elution_group_idx"
        ]
        logger.info("============ Library Stats ============")
        logger.info(f"Number of precursors: {self.num_precursors:,}")
        logger.info(f"\tthereof targets:{self.num_targets:,}")
        logger.info(f"\tthereof decoys: {self.num_precursors - self.num_targets:,}")
        logger.info(f"Number of elution groups: {elution_group_idx.nunique():,}")
        logger.info(f"Number of fragments: {self.num_fragments:,}")
        logger.info("=======================================")


def _annotations(precursor_df: pd.DataFrame) -> pd.DataFrame:
    """Return the precursor columns that the Rust library does not hold, with the index `precursor_idx`.

    The calibrated columns of an earlier search are left out, because the Rust library computes them for each view.
    """
    columns = [
        c
        for c in precursor_df.columns
        if c not in RUST_PRECURSOR_COLUMNS
        and c not in (CalibCols.RT_CALIBRATED, CalibCols.MZ_CALIBRATED)
    ]
    annotations = precursor_df[columns].copy()
    annotations.index = pd.Index(
        precursor_df["precursor_idx"].to_numpy(dtype=np.int64), name="precursor_idx"
    )
    return annotations


def isotope_columns(columns: "pd.Index | list[str]") -> list[str]:
    """Return the isotope abundance columns `i_0`, `i_1`, ... of `columns`, up to the first that is missing."""
    present = set(columns)
    result = []
    while f"{ISOTOPE_COLUMN_PREFIX}{len(result)}" in present:
        result.append(f"{ISOTOPE_COLUMN_PREFIX}{len(result)}")
    return result
