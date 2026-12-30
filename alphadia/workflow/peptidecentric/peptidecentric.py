import os
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from alphabase.spectral_library.flat import SpecLibFlat

from alphadia.constants.keys import FeatureTransform
from alphadia.fdr.classifiers import (
    BATCH_SIZE_WITHOUT_HYPERPARAMETER_TUNING,
    BinaryClassifierLegacyNewBatching,
    Classifier,
)
from alphadia.fdr.mbr import add_transfer_q_values
from alphadia.workflow import base
from alphadia.workflow.config import Config
from alphadia.workflow.managers.calibration_manager import CalibrationGroups
from alphadia.workflow.managers.fdr_manager import FDRManager
from alphadia.workflow.managers.timing_manager import TimingManager
from alphadia.workflow.peptidecentric.column_name_handler import ColumnNameHandler
from alphadia.workflow.peptidecentric.extraction_handler import ExtractionHandler
from alphadia.workflow.peptidecentric.library_init import init_spectral_library
from alphadia.workflow.peptidecentric.optimization_handler import OptimizationHandler
from alphadia.workflow.peptidecentric.transfer_library_requantification_handler import (
    TransferLibraryRequantificationHandler,
)
from alphadia.workflow.peptidecentric.utils import (
    use_timing_manager,
)

if TYPE_CHECKING:
    from alphadia_search_rs import CandidateCollection
    from alphadia_search_rs import DIAData as DiaDataRust


def _get_classifier_base(
    enable_nn_hyperparameter_tuning: bool = False,
    random_state: int | None = None,
) -> BinaryClassifierLegacyNewBatching:
    """Creates and returns a classifier base instance.

    The classifier applies the quantile feature transform, which keeps extreme values inside the range the network was trained on.

    Parameters
    ----------
    enable_nn_hyperparameter_tuning: bool, optional
        If True, uses hyperparameter tuning for the neural network.
        If False (default), uses default hyperparameters for the neural network.

    random_state : int | None, optional
        Random state for reproducibility. Default is None.

    Returns
    -------
    BinaryClassifierLegacyNewBatching
        Neural network
    """
    return BinaryClassifierLegacyNewBatching(
        test_size=0.001,
        batch_size=BATCH_SIZE_WITHOUT_HYPERPARAMETER_TUNING,
        learning_rate=0.001,
        epochs=10,
        experimental_hyperparameter_tuning=enable_nn_hyperparameter_tuning,
        feature_transform=FeatureTransform.QUANTILE,
        random_state=random_state,
    )


class PeptideCentricWorkflow(base.WorkflowBase, ABC):
    """Peptide-centric workflow for a single raw file.

    Each extraction backend has its own subclass, chosen via `search_step.WORKFLOW_CLASSES`.
    """

    OPTIMIZATION_HANDLER_CLASS: type[OptimizationHandler]
    SUPPORTS_MULTIPLEXING: bool = False

    def __init__(
        self,
        instance_name: str,
        config: Config,
        quant_path: str = None,
        random_state: int | None = None,
    ) -> None:
        super().__init__(
            instance_name,
            config,
            quant_path,
        )
        self._fdr_manager: FDRManager | None = None

        self._timing_manager: TimingManager = TimingManager(
            path=os.path.join(self.path, self.TIMING_MANAGER_PKL_NAME),
            load_from_file=False,
        )

        if random_state is not None:
            rng = np.random.default_rng(seed=random_state)
            self._random_state_fdr_classifier, self._random_state_fdr_manager = (
                rng.integers(0, 1_000_000, size=(2,))
            )
        else:
            self._random_state_fdr_classifier, self._random_state_fdr_manager = (
                None,
                None,
            )

    @use_timing_manager("load")
    def load(
        self,
        dia_data_path: str,
        spectral_library: SpecLibFlat,
    ) -> None:
        super().load(
            dia_data_path,
            spectral_library,
        )

        self.reporter.log_string(
            f"Initializing {type(self).__name__} {self.instance_name}",
            verbosity="progress",
        )
        self._fdr_manager = FDRManager(
            feature_columns=self._classifier_feature_columns(),
            classifier_base=self._create_classifier_base(),
            dia_data=self._fragment_competition_dia_data(),
            config=self.config,
            figure_path=self._figure_path,
            random_state=self._random_state_fdr_manager,
        )

        self._init_spectral_library()

    def _init_spectral_library(self) -> None:
        """Prepare the spectral library for the search of this raw file, see `init_spectral_library`."""
        init_spectral_library(
            self.dia_data.cycle,
            self.dia_data.rt_values,
            self.reporter,
            self.spectral_library,
            self.config["search"]["channel_filter"],
        )

    @abstractmethod
    def _classifier_feature_columns(self) -> list[str]:
        """Feature columns the FDR classifier is trained on."""

    @abstractmethod
    def _create_classifier_base(self) -> Classifier:
        """Create the FDR classifier of this backend. Each set of feature columns trains a copy of it."""

    def _requantification_candidates(self) -> "CandidateCollection | None":
        """The candidates of the PSMs of `extraction` for the transfer library requantification. None quantifies the PSMs themselves."""
        return None

    def _fragment_competition_dia_data(self) -> "DiaDataRust | None":
        """DIA data for fragment competition in the FDR. None, because only the Rust backend competes for fragments."""
        return None

    @abstractmethod
    def _create_extraction_handler(
        self, spectral_library: SpecLibFlat
    ) -> ExtractionHandler:
        """Create an extraction handler of this backend for the given spectral library and the current calibration state."""

    def _create_requantification_extraction_handler(
        self, spectral_library: SpecLibFlat
    ) -> ExtractionHandler:
        """Create an extraction handler for a library that is not a part of the searched library.

        An example is the library of the transfer library candidates. The handler searches the library with the
        calibrated columns of the current calibration.
        """
        self.calibration_manager.predict(
            spectral_library.precursor_df, CalibrationGroups.PRECURSOR
        )
        self.calibration_manager.predict(
            spectral_library.fragment_df, CalibrationGroups.FRAGMENT
        )
        return self._create_extraction_handler(spectral_library)

    def _create_column_name_handler(self) -> ColumnNameHandler:
        return ColumnNameHandler(
            self.calibration_manager,
            dia_data_has_ms1=self.dia_data.has_ms1,
            dia_data_has_mobility=self.dia_data.has_mobility,
        )

    def _save_managers(self):
        """Saves the optimization manager to disk so that it can be reused if needed.
        Note the timing manager is not saved at this point as it is saved with every call to it.
        The FDR manager is not saved because it is not used in subsequent parts of the workflow.
        The calibration metrics are written out as JSON for the output statistics.
        """
        self.calibration_manager.save_stats(
            os.path.join(self.path, self.CALIBRATION_STATS_FILE_NAME)
        )
        self.optimization_manager.save()  # this replaces the .save() call when the optimization manager is fitted, since there seems little point in saving an intermediate optimization manager.

    @use_timing_manager("optimization")
    def search_parameter_optimization(self):
        """Performs optimization of the search parameters.

        Delegates the actual optimization to the OptimizationHandler.search_parameter_optimization(), see docstring there for more details.
        """
        optimization_handler = self.OPTIMIZATION_HANDLER_CLASS(
            self.config,
            self.optimization_manager,
            self.calibration_manager,
            self._fdr_manager,
            self.reporter,
            self.spectral_library,
            self.dia_data,
            self._create_extraction_handler,
            self._figure_path,
        )

        result = optimization_handler.search_parameter_optimization()
        # Calibration scores only the best peak group of each precursor. The main search scores the configured number.
        self.optimization_manager.update(
            **result.tolerances,
            num_candidates=self.config["search"]["target_num_candidates"],
        )

        self._save_managers()

        self._calibrate_spectral_library()

    def _calibrate_spectral_library(self) -> None:
        """Add the calibrated columns of the final calibration to the spectral library."""
        self.calibration_manager.predict(
            self.spectral_library.precursor_df, CalibrationGroups.PRECURSOR
        )
        self.calibration_manager.predict(
            self.spectral_library.fragment_df, CalibrationGroups.FRAGMENT
        )

    @abstractmethod
    def extraction(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Extract, score, FDR-filter and quantify the precursors of the whole library.

        Returns
        -------
        tuple[pd.DataFrame, pd.DataFrame]
            Precursors below the FDR threshold and their quantified fragments.
        """

    def _filter_by_q_value(self, precursor_df: pd.DataFrame) -> pd.DataFrame:
        """Keep the precursors with a q-value <= `fdr.fdr`. In the MBR step, the transfers first get their own q-values."""
        fdr_config = self.config["fdr"]
        if fdr_config["mbr_first_step_folder"] is not None:
            precursor_df = add_transfer_q_values(
                precursor_df, fdr_config["mbr_first_step_folder"], self.instance_name
            )
        return precursor_df[precursor_df["qval"] <= fdr_config["fdr"]]

    def requantify(self, psm_df: pd.DataFrame) -> pd.DataFrame:
        """Requantify the precursors across multiplexing channels.

        Only called for workflows with `SUPPORTS_MULTIPLEXING`.
        """
        raise NotImplementedError(
            f"Multiplexing is not supported by {type(self).__name__}."
        )

    @use_timing_manager("requantify_fragments")
    def requantify_fragments(
        self, psm_df: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Requantify confident precursor identifications for transfer learning.

        Delegates to TransferLibraryRequantificationHandler.requantify(), see docstring there for more details.
        """

        requantification_handler = TransferLibraryRequantificationHandler(
            self.config,
            self.reporter,
            self._create_requantification_extraction_handler,
        )

        return requantification_handler.requantify(
            psm_df, self._requantification_candidates()
        )
