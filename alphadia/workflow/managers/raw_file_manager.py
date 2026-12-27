"""Manager handling the raw data file and its statistics."""

import logging
import os

import h5py
import numpy as np
from alphadia_search_rs import DIAData as DiaDataRust
from alphadia_search_rs import TimsDIAData

from alphadia.constants.keys import ExtractionBackend
from alphadia.exceptions import NotValidDiaDataError
from alphadia.raw_data import DiaData
from alphadia.raw_data.alpharaw_wrapper import (
    ALPHARAW_HDF_GROUP,
    AlphaRawBase,
    MzML,
    Sciex,
    Thermo,
)
from alphadia.raw_data.bruker import TimsTOFTranspose
from alphadia.raw_data.bruker_hdf import ALPHATIMS_HDF_GROUP, HDF_FILE_EXTENSION
from alphadia.workflow.config import Config
from alphadia.workflow.managers.base import BaseManager

logger = logging.getLogger()


def _is_alphatims_hdf(hdf_path: str) -> bool:
    """Return whether an HDF file holds an alphatims-serialized TimsTOF object.

    alphatims writes a top-level `raw` group, whereas alpharaw's HDF format
    (read by AlphaRawBase) uses a `ms_data` group instead.

    Raises
    ------
    NotValidDiaDataError
        If the file holds neither group.
    """
    with h5py.File(hdf_path, "r") as hdf:
        if ALPHATIMS_HDF_GROUP in hdf:
            return True
        if ALPHARAW_HDF_GROUP in hdf:
            return False

    raise NotValidDiaDataError(
        f"HDF file {hdf_path} holds neither an alphatims `{ALPHATIMS_HDF_GROUP}` "
        f"group nor an alpharaw `{ALPHARAW_HDF_GROUP}` group."
    )


class RawFileManager(BaseManager):
    def __init__(
        self,
        config: None | Config = None,
        path: None | str = None,
        load_from_file: bool = False,
        **kwargs,
    ):
        """Handles raw file loading and contains information on the raw file."""
        self.stats = {}  # needs to be before super().__init__ to avoid overwriting loaded values

        super().__init__(path=path, load_from_file=load_from_file, **kwargs)

        self._config: Config = config

        # deliberately not storing the dia_data object as an instance variable to avoid the saved manager file being too large

    def get_dia_data_object(self, dia_data_path: str) -> DiaData | TimsDIAData:
        """Get the correct data class depending on the file extension of the DIA data file.

        Parameters
        ----------

        dia_data_path: str
            Path to the DIA data file

        Returns
        -------
        DiaData
            object containing the DIA data

        """
        file_extension = os.path.splitext(dia_data_path)[1]
        # the Python backend reads the MS2 cycle that the pre-processing determines; the Rust backend reads the whole
        # run as alpharaw gives it and detects the cycle itself
        preprocess = (
            self._config["search"]["extraction_backend"] != ExtractionBackend.RUST
        )

        if file_extension.lower() == ".d" and not preprocess:
            # The Rust backend reads Bruker data with alphadia-search-rs, which keeps the MS1 frames on their own time
            # axis, as for the other formats.
            raw_data_type = "bruker"
            dia_data = TimsDIAData.from_bruker(dia_data_path)

        elif file_extension.lower() == ".d":
            raw_data_type = "bruker"
            dia_data = TimsTOFTranspose(
                dia_data_path,
            )

        elif file_extension.lower() == HDF_FILE_EXTENSION:
            if _is_alphatims_hdf(dia_data_path):
                raw_data_type = "alphatims"
                dia_data = TimsTOFTranspose(dia_data_path)
            else:
                raw_data_type = "alpharaw"
                dia_data = AlphaRawBase(dia_data_path, preprocess=preprocess)

        elif file_extension.lower() == ".raw":
            raw_data_type = "thermo"

            dia_data = Thermo(
                dia_data_path,
                process_count=self._config["general"]["thread_count"],
                preprocess=preprocess,
            )

        elif file_extension.lower() == ".mzml":
            raw_data_type = "mzml"

            dia_data = MzML(dia_data_path, preprocess=preprocess)

        elif file_extension.lower() == ".wiff":
            raw_data_type = "sciex"

            dia_data = Sciex(dia_data_path, preprocess=preprocess)

        else:
            raise ValueError(
                f"Unknown file extension {file_extension} for file at {dia_data_path}"
            )

        self.reporter.log_metric("raw_data_type", raw_data_type)

        return dia_data

    def calc_stats(self, dia_data: "DiaData | DiaDataRust | TimsDIAData") -> None:
        """Calculate and log the statistics of the DIA data, after it is converted for the extraction backend."""
        if isinstance(dia_data, DiaDataRust):
            self._calc_stats_rust(dia_data)
        else:
            self._calc_stats(dia_data)

        self._log_stats()

    def _calc_stats_rust(self, dia_data: "DiaDataRust") -> None:
        """Calculate statistics from the alphadia-search-rs DIA data, which detects the DIA cycle itself."""
        rt_min, rt_max = dia_data.rt_range
        mz_min, mz_max = dia_data.mz_range
        self.stats = {
            "rt_limit_min": rt_min,
            "rt_limit_max": rt_max,
            # the number of MS2 spectra can differ between the cycles of a pattern, so this is their mean
            "cycle_length": dia_data.pattern_len / dia_data.cycles_per_pattern,
            "cycle_duration": dia_data.cycle_duration,
            "cycle_number": dia_data.num_cycles,
            "ms2_range_min": mz_min,
            "ms2_range_max": mz_max,
        }
        logger.info(f"{'Cycles per pattern':<20}: {dia_data.cycles_per_pattern}")

    def _calc_stats(self, dia_data: DiaData | TimsDIAData):
        """Calculate statistics from DIA data that carries its cycle: the Python backend and timsTOF data."""
        rt_values = dia_data.rt_values
        cycle = dia_data.cycle

        stats = {}
        stats["rt_limit_min"] = rt_values.min()
        stats["rt_limit_max"] = rt_values.max()

        cycle_length = cycle.shape[1]
        stats["cycle_length"] = cycle_length
        stats["cycle_duration"] = np.diff(rt_values[::cycle_length]).mean()
        stats["cycle_number"] = len(rt_values) // cycle_length

        flat_cycle = cycle.flatten()
        flat_cycle = flat_cycle[flat_cycle > 0]

        stats["ms2_range_min"] = flat_cycle.min()
        stats["ms2_range_max"] = flat_cycle.max()

        self.stats = stats

    def _log_stats(self):
        """Log the statistics calculated from the DIA data."""
        rt_duration = self.stats["rt_limit_max"] - self.stats["rt_limit_min"]

        logger.info(
            f"{'RT (min)':<20}: {self.stats['rt_limit_min']/60:.1f} - {self.stats['rt_limit_max']/60:.1f}"
        )
        logger.info(f"{'RT duration (sec)':<20}: {rt_duration:.1f}")
        logger.info(f"{'RT duration (min)':<20}: {rt_duration/60:.1f}")

        logger.info(f"{'Cycle len (scans)':<20}: {self.stats['cycle_length']:.0f}")
        logger.info(f"{'Cycle len (sec)':<20}: {self.stats['cycle_duration']:.2f}")
        logger.info(f"{'Number of cycles':<20}: {self.stats['cycle_number']:.0f}")

        logger.info(
            f"{'MS2 range (m/z)':<20}: {self.stats['ms2_range_min']:.1f} - {self.stats['ms2_range_max']:.1f}"
        )
