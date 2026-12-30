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
        self,
        centroided: bool = True,
        save_as_hdf: bool = False,
        preprocess: bool = True,
    ):
        """Abstract class providing data structures and methods for reading and pre-processing raw data.

        Parameters
        ----------
        centroided : bool, optional
            If peaks will be centroided after loading, by default True
        save_as_hdf : bool, optional
            If automatically save the data into HDF5 format, by default False
        preprocess : bool, optional
            If the raw data is pre-processed for the Python backend, by default True: the MS1 scans are dropped, the
            DIA cycle is determined and the data before it is cut off. Without, `spectrum_df` and `peak_df` stay as
            alpharaw reads them, and the cycle attributes stay None. The Rust backend detects the cycle itself.
        """
        super().__init__(centroided, save_as_hdf)
        self._preprocess = preprocess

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
        """Process the raw data for the Python backend, if `preprocess` is set; see `__init__`.

        The MS1 scans are dropped and the DIA cycle of the MS2 scans is determined.
        """
        if not self._preprocess:
            return

        self.spectrum_df = self.spectrum_df[self.spectrum_df["ms_level"] > 1]
        self.has_ms1 = False

        ms2_df = self.spectrum_df
        self.cycle, self._cycle_start, self._cycle_length = determine_dia_cycle(ms2_df)

        self.spectrum_df = self.spectrum_df.iloc[self._cycle_start :]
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

    def __init__(self, raw_file_path: str, preprocess: bool = True):
        super().__init__(preprocess=preprocess)
        self.load_hdf(raw_file_path)
        self._preprocess_raw_data()


class MzML(AlphaRaw, MzMLReader):
    """Class holding pre-processed MzML raw data."""

    def __init__(self, raw_file_path: str, preprocess: bool = True):
        super().__init__(preprocess=preprocess)
        self.load_raw(raw_file_path)
        self._preprocess_raw_data()


class Sciex(AlphaRaw, SciexWiffData):
    """Class holding pre-processed Sciex raw data."""

    def __init__(self, raw_file_path: str, preprocess: bool = True):
        super().__init__(preprocess=preprocess)
        self.load_raw(raw_file_path)
        self._preprocess_raw_data()


class Thermo(AlphaRaw, ThermoRawData):
    """Class holding pre-processed Thermo raw data."""

    def __init__(
        self, raw_file_path: str, process_count: int = 10, preprocess: bool = True
    ):
        AlphaRaw.__init__(self, preprocess=preprocess)
        ThermoRawData.__init__(self, process_count=process_count)
        self.load_raw(raw_file_path)
        self._preprocess_raw_data()
