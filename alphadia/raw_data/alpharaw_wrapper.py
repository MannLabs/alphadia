"""Module providing methods to read and process raw data in the following formats: Thermo, Sciex, MzML, AlphaRawBase."""

import logging
from abc import ABC

import numpy as np
from alpharaw.ms_data_base import MSData_Base
from alpharaw.mzml import MzMLReader
from alpharaw.sciex import SciexWiffData
from alpharaw.thermo import ThermoRawData

from alphadia.raw_data.dia_cycle import determine_dia_cycle
from alphadia.search.python.jitclasses.alpharaw_jit import AlphaRawJIT

DEFAULT_VALUE_NO_MOBILITY = 1e-6

# Root group name under which alpharaw stores an MSData_Base object.
ALPHARAW_HDF_GROUP = "ms_data"

logger = logging.getLogger()


class AlphaRaw(MSData_Base, ABC):
    def __init__(
        self, centroided: bool = True, save_as_hdf: bool = False, keep_ms1: bool = True
    ):
        """Abstract class providing data structures and methods for reading and pre-processing raw data.

        Parameters
        ----------
        centroided : bool, optional
            If peaks will be centroided after loading, by default True
        save_as_hdf : bool, optional
            If automatically save the data into HDF5 format, by default False
        keep_ms1 : bool, optional
            If the MS1 scans are kept in `spectrum_df`, by default True. The Python backend reads the MS2 cycle only.
        """
        super().__init__(centroided, save_as_hdf)
        self._keep_ms1 = keep_ms1

        self.has_mobility: bool = False
        self.has_ms1: bool = True
        self._zeroth_frame: int = 0
        self._scan_max_index: int = 1
        self.mobility_values: np.ndarray[tuple[int], np.dtype[np.float32]] = np.array(
            [DEFAULT_VALUE_NO_MOBILITY, 0], dtype=np.float32
        )

        self._mz_values: np.ndarray[tuple[int], np.dtype[np.float32]] | None = None
        self.rt_values: np.ndarray[tuple[int], np.dtype[np.float32]] | None = None
        self._intensity_values: np.ndarray[tuple[int], np.dtype[np.float32]] | None = (
            None
        )

        self.cycle: (
            np.ndarray[tuple[int, int, int, int], np.dtype[np.float64]] | None
        ) = None
        self._cycle_start: int | None = None
        self._cycle_length: int | None = None
        self._precursor_cycle_max_index: int | None = None

        self._max_mz_value: np.float32 | None = None
        self._min_mz_value: np.float32 | None = None

        self._quad_max_mz_value: np.ndarray[tuple[int], np.dtype[np.float32]] | None = (
            None
        )
        self._quad_min_mz_value: np.ndarray[tuple[int], np.dtype[np.float32]] | None = (
            None
        )

        self._peak_start_idx_list: np.ndarray[tuple[int], np.dtype[np.int64]] | None = (
            None
        )
        self._peak_stop_idx_list: np.ndarray[tuple[int], np.dtype[np.int64]] | None = (
            None
        )
        self.frame_max_index: int | None = None

    def _preprocess_raw_data(self):
        """Process the raw data to extract relevant information.

        The DIA cycle is the cycle of the MS2 scans only, so the MS1 scans do not need to follow it. With `keep_ms1`,
        `spectrum_df` keeps the MS1 scans between the MS2 scans; the arrays of the cycle (`rt_values`, the peak index
        lists) hold the MS2 scans only.
        """
        is_ms1 = self.spectrum_df["ms_level"] == 1
        if not self._keep_ms1:
            self.spectrum_df = self.spectrum_df[~is_ms1]
            is_ms1 = is_ms1[~is_ms1]
        self.has_ms1 = bool(is_ms1.any())

        ms2_df = self.spectrum_df[~is_ms1]
        self.cycle, self._cycle_start, self._cycle_length = determine_dia_cycle(ms2_df)

        # the MS1 scans before the first MS2 cycle are dropped with the MS2 scans before it
        first_cycle_position = np.flatnonzero(~is_ms1.to_numpy())[self._cycle_start]
        self.spectrum_df = self.spectrum_df.iloc[first_cycle_position:]
        ms2_df = ms2_df.iloc[self._cycle_start :]

        self.rt_values = ms2_df["rt"].values.astype(np.float32) * 60

        self._precursor_cycle_max_index = len(self.rt_values) // self.cycle.shape[1]

        self._max_mz_value = ms2_df["precursor_mz"].max().astype(np.float32)
        self._min_mz_value = ms2_df["precursor_mz"].min().astype(np.float32)

        self._quad_max_mz_value = ms2_df["isolation_upper_mz"].max().astype(np.float32)
        self._quad_min_mz_value = ms2_df["isolation_lower_mz"].min().astype(np.float32)

        self._peak_start_idx_list = ms2_df["peak_start_idx"].values.astype(np.int64)
        self._peak_stop_idx_list = ms2_df["peak_stop_idx"].values.astype(np.int64)
        self._mz_values = self.peak_df["mz"].values.astype(np.float32)
        self._intensity_values = self.peak_df["intensity"].values.astype(np.float32)

        self.frame_max_index = len(self.rt_values) - 1

    def to_jitclass(self) -> AlphaRawJIT:
        """Create a AlphaRawJIT with the current state of this class."""
        return AlphaRawJIT(
            self.cycle,
            self.rt_values,
            self.mobility_values,
            self._zeroth_frame,
            self._max_mz_value,
            self._min_mz_value,
            self._quad_max_mz_value,
            self._quad_min_mz_value,
            self._precursor_cycle_max_index,
            self._peak_start_idx_list,
            self._peak_stop_idx_list,
            self._mz_values,
            self._intensity_values,
            self._scan_max_index,
            self.frame_max_index,
        )


class AlphaRawBase(AlphaRaw, MSData_Base):
    """Class holding pre-processed raw data in AlphaBase format."""

    def __init__(self, raw_file_path: str, keep_ms1: bool = True):
        super().__init__(keep_ms1=keep_ms1)
        self.load_hdf(raw_file_path)
        self._preprocess_raw_data()


class MzML(AlphaRaw, MzMLReader):
    """Class holding pre-processed MzML raw data."""

    def __init__(self, raw_file_path: str, keep_ms1: bool = True):
        super().__init__(keep_ms1=keep_ms1)
        self.load_raw(raw_file_path)
        self._preprocess_raw_data()


class Sciex(AlphaRaw, SciexWiffData):
    """Class holding pre-processed Sciex raw data."""

    def __init__(self, raw_file_path: str, keep_ms1: bool = True):
        super().__init__(keep_ms1=keep_ms1)
        self.load_raw(raw_file_path)
        self._preprocess_raw_data()


class Thermo(AlphaRaw, ThermoRawData):
    """Class holding pre-processed Thermo raw data."""

    def __init__(
        self, raw_file_path: str, process_count: int = 10, keep_ms1: bool = True
    ):
        AlphaRaw.__init__(self, keep_ms1=keep_ms1)
        ThermoRawData.__init__(self, process_count=process_count)
        self.load_raw(raw_file_path)
        self._preprocess_raw_data()
