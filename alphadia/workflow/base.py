import logging
import os
import time
from abc import ABC, abstractmethod

import numpy as np
from alphabase.spectral_library.flat import SpecLibFlat
from alphadia_search_rs import DIAData as DiaDataRust

from alphadia.constants.keys import ConfigKeys, SearchTolerance
from alphadia.constants.settings import FIGURES_FOLDER_NAME
from alphadia.raw_data import DiaData
from alphadia.raw_data.ztscan import SciexZTScan
from alphadia.raw_data.ztscan_ms1 import Ms1Survey
from alphadia.reporting import reporting
from alphadia.workflow.config import Config
from alphadia.workflow.managers.calibration_manager import CalibrationManager
from alphadia.workflow.managers.optimization_manager import OptimizationManager
from alphadia.workflow.managers.raw_file_manager import RawFileManager
from alphadia.workflow.managers.timing_manager import TimingManager

logger = logging.getLogger()

QUANT_FOLDER_NAME = "quant"


def get_quant_path(config: Config, quant_path: str | None = None) -> str:
    """Get the directory holding the quant folders of all raw files."""
    return quant_path or os.path.join(
        config[ConfigKeys.OUTPUT_DIRECTORY], QUANT_FOLDER_NAME
    )


class WorkflowBase(ABC):
    """Base class for all workflows. This class is responsible for creating the workflow folder.
    It also initializes the calibration_manager and fdr_manager for the workflow.
    """

    RAW_FILE_MANAGER_PKL_NAME = "raw_file_manager.pkl"
    CALIBRATION_STATS_FILE_NAME = "calibration.stats.json"
    OPTIMIZATION_MANAGER_PKL_NAME = "optimization_manager.pkl"
    TIMING_MANAGER_PKL_NAME = "timing_manager.pkl"

    def __init__(
        self,
        instance_name: str,
        config: Config,
        quant_path: str = None,
    ) -> None:
        """
        Parameters
        ----------

        instance_name: str
            Name for the particular workflow instance, e.g. the name of the raw file

        config: Config
            Configuration for the workflow.

        quant_path: str
            path to directory holding quant folders, relevant for distributed searches

        """
        self.instance_name: str = instance_name

        quant_path_ = get_quant_path(config, quant_path)

        logger.info(f"Quantification results path: {quant_path_}")

        self._path = os.path.join(quant_path_, self.instance_name)

        self._figure_path: str = (
            os.path.join(self.path, FIGURES_FOLDER_NAME)
            if config[ConfigKeys.GENERAL][ConfigKeys.GENERAL.SAVE_FIGURES]
            else None
        )

        self._config: Config = config
        self.reporter: reporting.Pipeline | None = None
        self._dia_data: DiaData | DiaDataRust | None = None
        # Targets of search tolerances that were measured on the raw file. They replace the targets of the config.
        self._target_tolerance_overrides: dict[str, float] = {}
        # Largest precursor m/z distance, in Th, at which two candidates compete for fragments. None = the candidates
        # of one isolation window compete. Set for raw data whose isolation windows overlap.
        self._fragment_competition_q1_distance: float | None = None
        # m/z window (+- ppm) of the fragment quantification, where it was derived from the peak width measured on
        # the raw file. None = derived from the MS2 tolerance of the search.
        self._quant_tolerance_ppm: float | None = None
        # Offset (ppm, measured - true) of the fragment m/z scale, measured on the raw file before the search, where it
        # is large enough to move the first fragment window of the search. None = the search starts at the library m/z.
        self._initial_fragment_mass_offset_ppm: float | None = None
        # m/z by which the isolation windows are widened on each side for the fragment quantification (ZT Scan,
        # ztscan.quant_q1_fwhm_factor). 0 = the windows of the search.
        self._quant_isolation_margin: float = 0.0
        # m/z beyond the widened windows, on each side, from which the Q1 baseline of the fragment quantification is
        # taken (ZT Scan, ztscan.quant_q1_baseline_fwhm). 0 = no Q1 baseline.
        self._quant_isolation_flank: float = 0.0
        # retention time range of the fragment quantification in elution peak widths, where the raw data type sets
        # it (ZT Scan, ztscan.quant_rt_fwhm_factor). None = search.quant_rt_fwhm_factor.
        self._quant_rt_fwhm_factor: float | None = None
        # MS1 survey spectra of a ZT Scan run, read beside the search for classifier inputs (ztscan.ms1_features)
        self._ms1_survey: Ms1Survey | None = None
        self._spectral_library: SpecLibFlat | None = None
        self._calibration_manager: CalibrationManager | None = None
        self._optimization_manager: OptimizationManager | None = None
        self._timing_manager: TimingManager | None = None

        for path in [self._figure_path, self.path]:
            if path and not os.path.exists(path):
                logger.info(f"Creating folder {path}")
                os.makedirs(
                    path,
                    exist_ok=True,
                )

    def load(
        self,
        dia_data_path: str,
        spectral_library: SpecLibFlat,
    ) -> None:
        self.reporter = reporting.Pipeline(
            backends=[
                reporting.LogBackend(),
                reporting.JSONLBackend(path=self.path),
            ]
        )
        self.reporter.__enter__()
        self.reporter.log_event("section_start", {"name": "Initialize Workflow"})

        # load the raw data
        self.reporter.log_event("loading_data", {"progress": 0})
        raw_file_manager = RawFileManager(
            self.config,
            path=os.path.join(self.path, self.RAW_FILE_MANAGER_PKL_NAME),
            reporter=self.reporter,
        )

        time_start = time.time()
        self._dia_data = raw_file_manager.get_dia_data_object(dia_data_path)
        self.reporter.log_string(
            f"Creating DIA data object took: {time.time() - time_start}"
        )

        if isinstance(self._dia_data, SciexZTScan):
            self._apply_ztscan_measurements(self._dia_data)
            if self.config["ztscan"]["ms1_features"]:
                self._ms1_survey = Ms1Survey.from_desummed_hdf(dia_data_path)
                if self._ms1_survey is None:
                    self.reporter.log_string(
                        "ZT Scan: the file holds no MS1 survey spectra - no MS1 classifier inputs",
                        verbosity="warning",
                    )

        self._dia_data = self._convert_dia_data(self._dia_data)

        raw_file_manager.save()

        self.reporter.log_event("loading_data", {"progress": 1})

        self._spectral_library: SpecLibFlat = spectral_library.copy()

        self._calibration_manager = CalibrationManager(
            has_ms1=self._dia_data.has_ms1,
            has_mobility=self._dia_data.has_mobility,
            reporter=self.reporter,
        )

        self._optimization_manager = OptimizationManager(
            self.config,
            gradient_length=self.dia_data.rt_values.max(),
            path=os.path.join(self.path, self.OPTIMIZATION_MANAGER_PKL_NAME),
            load_from_file=False,
            figure_path=self._figure_path,
            reporter=self.reporter,
        )
        if (
            ms2_target := self._target_tolerance_overrides.get(
                SearchTolerance.MS2_ERROR
            )
        ) is not None and ms2_target > self._optimization_manager.ms2_error:
            # the calibration loop must not start narrower than its target
            self._optimization_manager.update(ms2_error=ms2_target)
        self.reporter.log_event("section_stop", {})

    def _apply_ztscan_measurements(self, dia_data: SciexZTScan) -> None:
        """Take the fragment tolerance and the Q1 distance of fragment competition from a ZT Scan run.

        Both are measured when the run is read, see `alphadia.raw_data.ztscan`.
        """
        config_ztscan = self.config["ztscan"]
        quant_factor = config_ztscan["quant_tolerance_fwhm_factor"]
        self._quant_tolerance_ppm = quant_factor * dia_data.tof_peak_fwhm_ppm
        self.reporter.log_string(
            f"ZT Scan: fragment quantification within +-{self._quant_tolerance_ppm:.2f} ppm = {quant_factor:g} x the "
            "FWHM of a TOF peak of this file",
            verbosity="progress",
        )
        self._quant_rt_fwhm_factor = float(config_ztscan["quant_rt_fwhm_factor"])
        q1_factor = config_ztscan["quant_q1_fwhm_factor"]
        q1_baseline = config_ztscan["quant_q1_baseline_fwhm"]
        if q1_factor > 1 or q1_baseline > 0:
            is_ms2 = (dia_data.spectrum_df["ms_level"] == 2).to_numpy()  # noqa: PLR2004
            # the isolation window of a step is the half-maximum range of the transmission measured on this run
            q1_fwhm = float(
                np.median(
                    dia_data.spectrum_df["isolation_upper_mz"].to_numpy()[is_ms2]
                    - dia_data.spectrum_df["isolation_lower_mz"].to_numpy()[is_ms2]
                )
            )
            self._quant_isolation_margin = max(q1_factor - 1, 0) / 2 * q1_fwhm
            self._quant_isolation_flank = q1_baseline * q1_fwhm
            self.reporter.log_string(
                f"ZT Scan: fragment quantification over a Q1 range of {max(q1_factor, 1) * q1_fwhm:.2f} Th = "
                f"{max(q1_factor, 1):g} x the Q1 FWHM of this file ({q1_fwhm:.2f} Th): windows widened by "
                f"{self._quant_isolation_margin:.2f} Th on each side for the intensity of the reported precursors; "
                f"Q1 baseline from {self._quant_isolation_flank:.2f} Th beyond it on each side",
                verbosity="progress",
            )
        if (factor := config_ztscan["ms2_tolerance_fwhm_factor"]) > 0:
            ms2_target = factor * dia_data.tof_peak_fwhm_ppm
            self._target_tolerance_overrides[SearchTolerance.MS2_ERROR] = ms2_target
            self.reporter.log_string(
                f"ZT Scan: target MS2 tolerance {ms2_target:.2f} ppm = {factor:g} x the FWHM of a TOF peak of this file",
                verbosity="progress",
            )
        offset = dia_data.ms2_mass_offset_ppm
        if offset is not None:
            if abs(offset) >= config_ztscan["mass_offset_warning_ppm"]:
                self.reporter.log_string(
                    f"!!! ZT Scan: THE FRAGMENT MASS SCALE OF THIS RUN IS OFF BY {offset:+.1f} ppm (reference ions, "
                    "before the search). The instrument needs a mass calibration.",
                    verbosity="warning",
                )
            if abs(offset) >= config_ztscan["initial_mass_offset_min_ppm"]:
                self._initial_fragment_mass_offset_ppm = float(offset)
                self.reporter.log_string(
                    f"ZT Scan: the search starts with its fragment window centred at {offset:+.1f} ppm from the "
                    "library m/z, until the fragment m/z calibration is fitted",
                    verbosity="progress",
                )
        if (q1_steps := config_ztscan["fragment_competition_q1_steps"]) > 0:
            self._fragment_competition_q1_distance = q1_steps * dia_data.q1_step
            self.reporter.log_string(
                f"ZT Scan: fragment competition between precursors within {self._fragment_competition_q1_distance:.2f} Th "
                f"({q1_steps:g} Q1 steps)",
                verbosity="progress",
            )
        if self._figure_path is not None:
            dia_data.plot_q1_calibration(
                os.path.join(self._figure_path, "q1_calibration.pdf")
            )

    @abstractmethod
    def _convert_dia_data(self, dia_data: DiaData) -> DiaData | DiaDataRust:
        """Convert the loaded DIA data into the representation the extraction backend works on."""

    @property
    def path(self) -> str:
        """Path to the workflow folder, e.g. `first_search/quant/raw_file_xyz.raw`"""
        return self._path

    @property
    def config(self) -> Config:
        """Configuration for the workflow."""
        return self._config

    @property
    def calibration_manager(self) -> CalibrationManager:
        """Calibration manager for the workflow. Owns the RT, IM, MZ calibration and the calibration data"""
        return self._calibration_manager

    @property
    def optimization_manager(self) -> OptimizationManager:
        """Optimization manager for the workflow. Owns the optimization data"""
        return self._optimization_manager

    @property
    def timing_manager(self) -> TimingManager:
        """Optimization manager for the workflow. Owns the timing data"""
        return self._timing_manager

    @property
    def spectral_library(self) -> SpecLibFlat | None:
        """Spectral library for the workflow. Owns the spectral library data"""
        return self._spectral_library

    @property
    def dia_data(
        self,
    ) -> DiaData | DiaDataRust:
        """DIA data for the workflow. Owns the DIA data"""
        return self._dia_data
