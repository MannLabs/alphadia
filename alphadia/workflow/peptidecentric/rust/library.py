"""Spectral library of the Rust (alphadia-search-rs) backend."""

import logging

import numpy as np
import pandas as pd
from alphabase.io.hdf import HDF_File
from alphabase.spectral_library.flat import SpecLibFlat
from alphadia_search_rs import DIAData as DiaDataRust
from alphadia_search_rs import RtAdaptation, TimsDIAData
from alphadia_search_rs import SpecLibFlat as SpecLibFlatRust

from alphadia.calibration.estimator import CalibrationEstimator
from alphadia.constants.keys import CalibCols
from alphadia.utils import get_isotope_columns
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

# The calibrated search columns, which the Rust library computes for each view.
CALIBRATED_SEARCH_COLUMNS = (
    CalibCols.RT_CALIBRATED,
    CalibCols.MZ_CALIBRATED,
    CalibCols.MOBILITY_CALIBRATED,
)


def build_rust_precursor_columns(precursor_df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Return the precursor columns of `precursor_df` that `SpecLibFlatRust.from_columns` takes.

    These are the columns of `RUST_PRECURSOR_COLUMNS`, the optional library ion mobility, and the optional isotope
    abundances `i_0`, `i_1`, ... for the MS1 features, which are 0 without them.
    """
    dtypes = {
        **RUST_PRECURSOR_COLUMNS,
        **(
            {CalibCols.MOBILITY_LIBRARY: np.float32}
            if CalibCols.MOBILITY_LIBRARY in precursor_df.columns
            else {}
        ),
        **{f"i_{i}": np.float32 for i in get_isotope_columns(precursor_df.columns)},
    }
    return {
        column: precursor_df[column].to_numpy(dtype=dtype)
        for column, dtype in dtypes.items()
    }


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
    library share the same annotations. A view does not change. `for_run`, `subset`, `with_adapted_rt` and `calibrated`
    return a new view.
    """

    def __init__(
        self,
        speclib: SpecLibFlatRust,
        annotations: pd.DataFrame,
        sequences: np.ndarray,
    ) -> None:
        """Initialize the library.

        Parameters
        ----------
        speclib : SpecLibFlatRust
            View of the Rust library
        annotations : pd.DataFrame
            Precursor columns that the Rust library does not hold, with the index `precursor_idx`.
            It holds at least the precursors of `speclib`.
        sequences : np.ndarray
            The sequences of all precursors of the library in the order of `precursor_idx`, see `encode_sequences`.
        """
        self._speclib = speclib
        self._annotations = annotations
        self._sequences = sequences

    @classmethod
    def from_hdf(cls, path: str) -> "RustSpectralLibrary":
        """Read the flat library that alphabase `SpecLibFlat.save_hdf` wrote to `path`.

        The annotations have the precursor values that alphabase `SpecLibFlat.load_hdf` reads.
        """
        precursor_df = HDF_File(path).library.precursor_df.values
        return cls(
            SpecLibFlatRust.from_hdf(path),
            _annotations(precursor_df),
            _library_sequences(precursor_df),
        )

    @classmethod
    def from_speclib(cls, speclib: SpecLibFlat) -> "RustSpectralLibrary":
        """Convert an alphabase flat library. Later changes to `speclib` do not change the result."""
        precursor_df = speclib.precursor_df
        fragment_df = speclib.fragment_df
        speclib_rust = SpecLibFlatRust.from_columns(
            build_rust_precursor_columns(precursor_df),
            {
                column: fragment_df[column].to_numpy(dtype=dtype)
                for column, dtype in RUST_FRAGMENT_COLUMNS.items()
            },
        )
        return cls(
            speclib_rust, _annotations(precursor_df), _library_sequences(precursor_df)
        )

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
    def mobility_column(self) -> str:
        """Name of the search ion mobility column.

        It is `CalibCols.MOBILITY_CALIBRATED` if `calibrated` calibrated the mobility, else
        `CalibCols.MOBILITY_LIBRARY`.
        """
        return (
            CalibCols.MOBILITY_CALIBRATED
            if self._speclib.is_mobility_calibrated
            else CalibCols.MOBILITY_LIBRARY
        )

    def _search_columns(self) -> dict[str, str]:
        """The calibrated search columns of the view, with the names of their Rust search values."""
        return {
            name: rust_name
            for name, rust_name in [
                (self.rt_column, "rt"),
                (self.precursor_mz_column, "mz"),
                (self.mobility_column, "mobility"),
            ]
            if name in CALIBRATED_SEARCH_COLUMNS
        }

    @property
    def columns(self) -> list[str]:
        """Names of the precursor columns that `get_precursor_df` can return."""
        search_columns = list(self._search_columns())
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
        return RustSpectralLibrary(speclib, self._annotations, self._sequences)

    def for_run(
        self, dia_data: DiaDataRust, channels: list[int] | None = None
    ) -> "RustSpectralLibrary":
        """Return the view for the search of `dia_data`, see `SpecLibFlatRust.for_run`.

        The view keeps the precursors in the m/z range of the isolation windows of the DIA cycle, as
        `init_spectral_library` does. If `channels` is given, the view keeps only the precursors of `channels`. The
        library RT is scaled to the range from the first to the last RT of `dia_data`. The search values are the
        library values.
        """
        rt_range, mz_range = _run_ranges(dia_data)
        return self._view(self._speclib.for_run(rt_range, mz_range, channels))

    def subset(self, precursor_idx: np.ndarray) -> "RustSpectralLibrary":
        """Return the view with only the precursors in `precursor_idx`. The search values are kept."""
        return self._view(
            self._speclib.subset(np.asarray(precursor_idx, dtype=np.uint64))
        )

    def with_adapted_rt(
        self, rt_estimator: CalibrationEstimator, adaptation: RtAdaptation
    ) -> "RustSpectralLibrary":
        """Return the view with the library RT that `rt_estimator` calibrates and `adaptation` adapts to the sequences.

        The search values are the library values. The RT estimator must be fitted again on the new library RT.
        """
        return self._view(
            self._speclib.with_adapted_rt(
                rt_estimator.rust_estimator, adaptation, self._sequences
            )
        )

    def calibrated(
        self,
        calibration_manager: CalibrationManager,
        column_name_handler: ColumnNameHandler,
    ) -> "RustSpectralLibrary":
        """Return the view with the search values of the current calibration.

        A value is calibrated only if `column_name_handler` selects the calibrated column, as for the Python library.
        `rt_column`, `precursor_mz_column` and `mobility_column` of the view give the names of the search columns.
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
            mobility=estimator_if(
                column_name_handler.get_mobility_column()
                == CalibCols.MOBILITY_CALIBRATED,
                CalibrationGroups.PRECURSOR,
                CalibrationEstimators.MOBILITY,
            ),
        )
        return self._view(speclib)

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
            and the annotation columns. If the search RT, m/z or mobility is calibrated, the table also has its column
            `rt_column`, `precursor_mz_column` or `mobility_column`. The integer Rust columns are int64.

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
        search_columns = self._search_columns()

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


def encode_sequences(sequences: pd.Series) -> np.ndarray:
    """Return the ASCII letters of `sequences` for `RtAdaptation`, one row per sequence, padded with zeros."""
    letters = sequences.to_numpy(dtype=bytes)
    return letters.view(np.uint8).reshape(len(letters), letters.itemsize)


def _library_sequences(precursor_df: pd.DataFrame) -> np.ndarray:
    """Return the encoded sequences in the order of `precursor_idx`, which is the order of the Rust library."""
    sequences = encode_sequences(precursor_df["sequence"])
    precursor_idx = precursor_df["precursor_idx"]
    if precursor_idx.is_monotonic_increasing:
        return sequences
    return sequences[np.argsort(precursor_idx.to_numpy())]


def _annotations(precursor_df: pd.DataFrame) -> pd.DataFrame:
    """Return the precursor columns that the Rust library does not hold, with the index `precursor_idx`.

    The calibrated columns of an earlier search are left out, because the Rust library computes them for each view.
    """
    columns = [
        c
        for c in precursor_df.columns
        if c not in RUST_PRECURSOR_COLUMNS and c not in CALIBRATED_SEARCH_COLUMNS
    ]
    annotations = precursor_df[columns].copy()
    annotations.index = pd.Index(
        precursor_df["precursor_idx"].to_numpy(dtype=np.int64), name="precursor_idx"
    )
    return annotations


def _run_ranges(
    dia_data: "DiaDataRust | TimsDIAData",
) -> tuple[tuple[float, float], tuple[float, float]]:
    """The retention time and precursor m/z range of a run, for `SpecLibFlatRust.for_run`.

    `TimsDIAData` does not carry the two ranges, so they are taken from its RT values and from the
    isolation windows of its cycle, where an upper limit above the lower limit marks an MS2 window.
    """
    if not isinstance(dia_data, TimsDIAData):
        return dia_data.rt_range, dia_data.mz_range

    rt_values = np.asarray(dia_data.rt_values)
    cycle = np.asarray(dia_data.cycle)
    lower, upper = cycle[..., 0], cycle[..., 1]
    is_ms2_window = upper > lower
    return (
        (float(rt_values[0]), float(rt_values[-1])),
        (float(lower[is_ms2_window].min()), float(upper[is_ms2_window].max())),
    )
