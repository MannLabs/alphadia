import logging
import os
import sys
from collections.abc import Generator
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import torch
from alphabase.constants import modification
from alphabase.spectral_library.base import SpecLibBase
from alphabase.spectral_library.flat import SpecLibFlat

from alphadia import __version__ as alphadia_version
from alphadia.constants.keys import (
    ConfigKeys,
    ExtractionBackend,
    SearchStepFiles,
)
from alphadia.exceptions import (
    ConfigError,
    CustomError,
    GenericUserError,
    NoLibraryAvailableError,
)
from alphadia.libtransform.base import ProcessingPipeline
from alphadia.libtransform.decoy import DecoyGenerator
from alphadia.libtransform.fasta_digest import FastaDigest
from alphadia.libtransform.flatten import (
    FlattenLibrary,
    InitFlatColumns,
    LogFlatLibraryStats,
)
from alphadia.libtransform.harmonize import (
    AnnotateFasta,
    DropPredictedProperties,
    IsotopeGenerator,
    PrecursorInitializer,
    RTNormalization,
)
from alphadia.libtransform.loader import DynamicLoader
from alphadia.libtransform.multiplex import MultiplexLibrary
from alphadia.outputtransform.grouping import (
    count_library_peptides_per_annotation,
)
from alphadia.outputtransform.search_plan_output import SearchPlanOutput
from alphadia.reporting.reporting import init_logging, move_existing_file
from alphadia.utils import expand_path, release_memory
from alphadia.workflow.base import WorkflowBase, get_quant_path
from alphadia.workflow.config import (
    MODIFICATIONS_DELIM,
    MULTIPLEXING_CHANNELS_DELIM,
    MULTISTEP_SEARCH,
    USER_DEFINED,
    USER_DEFINED_CLI_PARAM,
    Config,
)
from alphadia.workflow.peptidecentric.peptidecentric import PeptideCentricWorkflow
from alphadia.workflow.peptidecentric.python.workflow import (
    PythonPeptideCentricWorkflow,
)
from alphadia.workflow.peptidecentric.rust.library import RustSpectralLibrary
from alphadia.workflow.peptidecentric.rust.workflow import RustPeptideCentricWorkflow

PREDICTION_FRAMEWORK_PEPTDEEP_KONTEXT = "peptdeep_kontext"

SPECLIB_FILE_NAME = "speclib.hdf"
SPECLIB_FLAT_FILE_NAME = "speclib_flat.hdf"

WORKFLOW_CLASSES: dict[str, type[PeptideCentricWorkflow]] = {
    ExtractionBackend.PYTHON: PythonPeptideCentricWorkflow,
    ExtractionBackend.RUST: RustPeptideCentricWorkflow,
}

# On Windows with Python < 3.13, multiprocessing pools fail with "need at most 63 handles" for more than
# 61 worker processes (cf. concurrent.futures.process._MAX_WINDOWS_WORKERS), fixed in CPython by gh-89240
MAX_WINDOWS_PROCESS_COUNT = 61

# Type stub for extended Logger with progress method
# The progress method is added in reporting.py at module load time
if TYPE_CHECKING:

    class _ExtendedLogger(logging.Logger):
        def progress(self, message: str, *args: Any, **kws: Any) -> None: ...

    logger: _ExtendedLogger = logging.getLogger()  # type: ignore[assignment]
else:
    logger = logging.getLogger()


class SearchStep:
    def __init__(
        self,
        output_folder: str,
        config: dict | Config | None = None,
        cli_config: dict | None = None,
        extra_config: dict | None = None,
        step_name: str | None = None,
    ) -> None:
        """Highest level class to plan a DIA search step.

        Owns the input file list, speclib and the config.
        Performs required manipulation of the spectral library like transforming RT scales and adding columns.

        Parameters
        ----------
        output_folder : str
            output folder to save the results

        config : dict, optional
            values to update the default config. Overrides values in `default.yaml`.

        cli_config : dict, optional
            additional config values (parameters from the command line). Overrides values in `config`.

        extra_config : dict, optional
            additional config values (parameters to orchestrate multistep searches). Overrides values in `config` and `cli_config`.

        """
        self.output_folder = expand_path(output_folder)
        os.makedirs(self.output_folder, exist_ok=True)
        init_logging(self.output_folder)

        self._step_name = step_name
        self._config = self._init_config(
            config, cli_config, extra_config, self.output_folder
        )
        self._validate_config()
        self._save_config(self.output_folder)

        logger.setLevel(logging.getLevelName(self._config["general"]["log_level"]))

        self.raw_path_list = self._config[ConfigKeys.RAW_PATHS]
        self.library_path = self._config[ConfigKeys.LIBRARY_PATH]
        self.fasta_path_list = self._config[ConfigKeys.FASTA_PATHS]

        self.spectral_library: SpecLibFlat | RustSpectralLibrary | None = None

        self._init_alphabase()

        torch.set_num_threads(self._config["general"]["thread_count"])

        self._np_rng = self._get_random_number_generator()

        self._log_inputs()

    def _save_config(self, output_folder: str) -> None:
        """Save the config to a file in the output folder, moving an existing file if necessary."""
        file_path = os.path.join(output_folder, "frozen_config.yaml")
        moved_path = move_existing_file(file_path)
        self._config.to_yaml(file_path)
        if moved_path != file_path:
            logging.info(f"Moved existing config file {file_path} to {moved_path}")

    @staticmethod
    def _init_config(
        user_config: dict | Config | None,
        cli_config: dict | None,
        extra_config: dict | None,
        output_folder: str,
    ) -> Config:
        """Initialize the config with default values and update with user defined values."""
        config = SearchStep._load_default_config()

        config_updates = []

        if user_config:
            logger.info("loading additional config provided via CLI")
            # load update config from dict
            if isinstance(user_config, Config):
                config_updates.append(user_config)
            else:
                user_config_update = Config(user_config, name=USER_DEFINED)
                config_updates.append(user_config_update)

        if cli_config:
            logger.info("loading additional config provided via CLI parameters")
            cli_config_update = Config(cli_config, name=USER_DEFINED_CLI_PARAM)
            config_updates.append(cli_config_update)

        if not SearchStep._is_rust_backend(config, config_updates):
            python_default_config = SearchStep._load_default_config(
                file_name="default_python.yaml"
            )
            python_default_config.name = "default_python"
            config_updates.insert(0, python_default_config)

        # the update done for multi-step search needs to be last in order to overwrite any user-defined output folder
        if extra_config:
            extra_config_update = Config(extra_config, name=MULTISTEP_SEARCH)
            # need to overwrite user-defined output folder here to have correct value in config dump
            extra_config_update.set_value(ConfigKeys.OUTPUT_DIRECTORY, output_folder)
            config_updates.append(extra_config_update)

        if config_updates:
            logger.info(f"updating config with user defined values: {config_updates}")
            config.update(config_updates, do_print=True)

        # Note: if not provided by CLI, output_folder is set to the value in config in cli.py
        if (
            current_config_output_folder := config.get(ConfigKeys.OUTPUT_DIRECTORY)
        ) is not None and current_config_output_folder != output_folder:
            logger.warning(
                f"Using output directory '{output_folder}' provided via CLI, the value specified in config ('{current_config_output_folder}') will be ignored."
            )

        SearchStep._expand_config_paths(config)

        config.set_value(ConfigKeys.OUTPUT_DIRECTORY, output_folder)
        config.set_value(ConfigKeys.VERSION, alphadia_version)

        return config

    @staticmethod
    def _load_default_config(file_name="default.yaml") -> Config:
        """Load default config from file."""
        default_config_path = os.path.join(
            os.path.dirname(__file__), "constants", file_name
        )
        logger.info(f"loading default config from {default_config_path}")
        config = Config()
        config.from_yaml(default_config_path)
        return config

    @staticmethod
    def _is_rust_backend(config: Config, config_updates: list[Config]) -> bool:
        """Decide if the extraction backend is 'rust'.

        If no updates are provided, the decision is based on the default config.
        If updates are provided, they are applied in order to be able to decide based on the final config.
        """
        if config_updates:
            config = deepcopy(config)
            config.update(config_updates)

        return config["search"]["extraction_backend"] == ExtractionBackend.RUST

    def _get_random_number_generator(self) -> np.random.Generator | None:
        """Get numpy random number generator if random state is set."""
        if (random_state := self._config["general"]["random_state"]) == -1:
            random_state = np.random.randint(0, 1_000_000)

        if random_state is not None:
            logging.info(f"Setting random state to {random_state}")
            return np.random.default_rng(random_state)

        return None

    @property
    def config(self) -> Config:
        """Dict with all configuration parameters for the extraction."""
        return self._config

    @property
    def spectral_library(self) -> SpecLibFlat | RustSpectralLibrary | None:
        """Flattened spectral library.

        It is an alphabase `SpecLibFlat` for the Python backend and a `RustSpectralLibrary` for the Rust backend.
        """
        return self._spectral_library

    @spectral_library.setter
    def spectral_library(
        self, spectral_library: SpecLibFlat | RustSpectralLibrary | None
    ) -> None:
        self._spectral_library = spectral_library

    def _init_alphabase(self):
        """Init alphabase by registering custom modifications."""
        new_modifications = {}
        for mod in self.config["custom_modifications"]:
            new_modifications[mod["name"]] = {"composition": mod["composition"]}

        if new_modifications:
            logging.info(f"Registering {len(new_modifications)} custom modifications")

            modification.add_new_modifications(new_modifications)

    def load_library(self):
        """Load or build spectral library as configured.

        Steps 1 to 3 are performed depending on the quality and information in the spectral library.
        Step 4 is always performed to prepare the library for search.
        """

        def _parse_modifications(mod_str: str) -> list[str]:
            """Parse modification string."""
            return [] if mod_str == "" else mod_str.split(MODIFICATIONS_DELIM)

        # 1. Check if library exists, else perform fasta digest
        general_config = self.config["general"]
        prediction_config = self.config[ConfigKeys.LIBRARY_PREDICTION]

        if self.library_path is None:
            if not prediction_config["enabled"]:
                raise NoLibraryAvailableError()
            logger.progress("No library provided. Building library from fasta files.")

            fasta_digest = FastaDigest(
                enzyme=prediction_config["enzyme"],
                fixed_modifications=_parse_modifications(
                    prediction_config["fixed_modifications"]
                ),
                variable_modifications=_parse_modifications(
                    prediction_config["variable_modifications"]
                ),
                max_var_mod_num=prediction_config["max_var_mod_num"],
                missed_cleavages=prediction_config["missed_cleavages"],
                precursor_len=prediction_config["precursor_len"],
                precursor_charge=prediction_config["precursor_charge"],
                precursor_mz=prediction_config["precursor_mz"],
            )
            spectral_library = fasta_digest(self.fasta_path_list)
        elif general_config["input_library_type"] == "flat":
            if general_config["save_mbr_library"]:
                # TODO gather such checks in a ConfigValidator class
                raise ConfigError(
                    "general.save_mbr_library",
                    "True",
                    "",
                    "Settings general.save_mbr_library = 'True' and general.input_library_type = 'flat' are incompatible.",
                )

            logger.progress("Loading library (type: flat) from disk..")
            if self._is_rust_backend(self.config, []):
                self.spectral_library = RustSpectralLibrary.from_hdf(self.library_path)
                self.spectral_library.log_stats()
                return

            speclib_flat = SpecLibFlat()
            speclib_flat.load_hdf(self.library_path)
            LogFlatLibraryStats()(speclib_flat)
            self.spectral_library = speclib_flat
            return

        else:
            logger.progress("Loading library (type: base) from disk..")
            dynamic_loader = DynamicLoader()
            spectral_library = dynamic_loader(self.library_path)

        # 2. Check if properties should be predicted

        thread_count = general_config["thread_count"]

        if prediction_config["enabled"]:
            logger.progress("Predicting library properties.")

            spectral_library = DropPredictedProperties()(spectral_library)

            framework = prediction_config[
                ConfigKeys.LIBRARY_PREDICTION.PREDICTION_FRAMEWORK
            ]

            if framework == PREDICTION_FRAMEWORK_PEPTDEEP_KONTEXT:
                logger.info("Using peptdeep_kontext for library prediction.")
                spectral_library = self._predict_with_peptdeep_kontext(spectral_library)
            else:
                logger.info("Using PeptDeep for library prediction.")
                # imported here so that searches without prediction do not import peptdeep
                from alphadia.libtransform.prediction import PeptDeepPrediction

                pept_deep_prediction = PeptDeepPrediction(
                    use_gpu=general_config["use_gpu"],
                    fragment_mz=prediction_config["fragment_mz"],
                    nce=prediction_config["nce"],
                    instrument=prediction_config["instrument"],
                    mp_process_num=thread_count,
                    peptdeep_model_path=prediction_config[
                        ConfigKeys.LIBRARY_PREDICTION.PEPTDEEP_MODEL_PATH
                    ],
                    peptdeep_model_type=prediction_config["peptdeep_model_type"],
                    fragment_types=prediction_config["fragment_types"],
                    max_fragment_charge=prediction_config["max_fragment_charge"],
                    predict_charge=prediction_config["predict_charge"],
                    min_charge_probability=prediction_config["min_charge_probability"],
                )

                spectral_library = pept_deep_prediction(spectral_library)

        # 3. import library and harmonize
        harmonize_pipeline = ProcessingPipeline(
            [
                PrecursorInitializer(
                    drop_decoys=self.config["library_loading"]["drop_decoys"],
                ),
                AnnotateFasta(self.fasta_path_list),
                IsotopeGenerator(n_isotopes=4, mp_process_num=thread_count),
                RTNormalization(),
            ]
        )
        spectral_library = harmonize_pipeline(spectral_library)

        multiplexing_config = self.config["library_multiplexing"]
        if multiplexing_config["enabled"]:
            multiplexing = MultiplexLibrary(
                multiplex_mapping=multiplexing_config["multiplex_mapping"],
                input_channel=multiplexing_config["input_channel"],
            )
            spectral_library = multiplexing(spectral_library)

        if general_config["save_library"] or general_config["save_mbr_library"]:
            library_path = os.path.join(self.output_folder, SPECLIB_FILE_NAME)
            logger.info(f"Saving library to {library_path}")
            spectral_library.save_hdf(library_path)

        # 4. prepare library for search
        # This part is always performed, even if a fully compliant library is provided
        flatten_pipeline = ProcessingPipeline(
            [
                DecoyGenerator(
                    decoy_type=self.config["fdr"]["decoy_type"],
                    mp_process_num=thread_count,
                ),
                FlattenLibrary(
                    max(
                        self.config["search"]["top_k_fragments_selection"],
                        self.config["search"]["top_k_fragments_scoring"],
                    ),
                    self.config["search"]["min_fragment_intensity"],
                ),
            ]
        )
        flat_library = flatten_pipeline(spectral_library)
        # the flat library holds all values that the search needs, so the dense fragment tables are released
        spectral_library = None
        release_memory()

        prepare_pipeline = ProcessingPipeline(
            [InitFlatColumns(), LogFlatLibraryStats()]
        )
        self.spectral_library = prepare_pipeline(flat_library)
        flat_library = None

        if self.config["multiplexing"]["enabled"]:
            self._validate_multiplexing()

        if general_config["save_flat_library"]:
            library_path = os.path.join(self.output_folder, SPECLIB_FLAT_FILE_NAME)
            logger.info(f"Saving flat library to {library_path}")
            self.spectral_library.save_hdf(library_path)

        if self._is_rust_backend(self.config, []):
            logger.progress("Converting spectral library for alphadia-search-rs")
            self.spectral_library = RustSpectralLibrary.from_speclib(
                self.spectral_library
            )
            release_memory()

    def _predict_with_peptdeep_kontext(
        self, spectral_library: SpecLibBase
    ) -> SpecLibBase:
        """Predict the library properties with peptdeep_kontext."""
        # imported here so that peptdeep_kontext is only required if it is used
        from alphadia.libtransform.peptdeep_kontext_prediction import (
            PeptDeepKontextPrediction,
        )
        from alphadia.transferlearning import kontext

        prediction_config = self.config[ConfigKeys.LIBRARY_PREDICTION]
        kontext_config = self.config[ConfigKeys.PEPTDEEP_KONTEXT]

        model_path = prediction_config[
            ConfigKeys.LIBRARY_PREDICTION.PEPTDEEP_KONTEXT_MODEL_PATH
        ] or os.path.join(
            kontext.resolve_model_dir(kontext_config), kontext.DOWNSTREAM_MODEL
        )

        kontext_prediction = PeptDeepKontextPrediction(
            model_path=expand_path(model_path),
            context_path=expand_path(
                prediction_config[ConfigKeys.LIBRARY_PREDICTION.CONTEXT_PATH]
            ),
            use_gpu=self.config["general"]["use_gpu"],
            fragment_types=prediction_config["fragment_types"],
            max_fragment_charge=prediction_config["max_fragment_charge"],
            predict_charge=prediction_config["predict_charge"],
            min_charge_probability=prediction_config["min_charge_probability"],
            prediction_batch_size=kontext_config["prediction_batch_size"],
            config_path=kontext_config["config_path"],
        )
        return kontext_prediction(spectral_library)

    def _validate_multiplexing(self):
        """Validate that the spectral library contains the required channels for multiplexing."""
        library_channels = set(self.spectral_library.precursor_df["channel"].unique())
        target_channels = [
            int(c)
            for c in self.config["multiplexing"]["target_channels"].split(
                MULTIPLEXING_CHANNELS_DELIM
            )
        ]
        decoy_channel = self.config["multiplexing"]["decoy_channel"]
        reference_channel = self.config["multiplexing"]["reference_channel"]
        required_channels = set(target_channels + [decoy_channel, reference_channel])
        missing_channels = required_channels - library_channels
        if missing_channels:
            raise ValueError(
                f"Multiplexing channels {missing_channels} are not present in "
                f"spectral library (channels: {library_channels}). "
                f"Add the missing channels with appropriate modifications "
                f"to library_multiplexing.multiplex_mapping and recreate the library. "
            )

    def _get_run_data(
        self,
    ) -> Generator[tuple[str, str, SpecLibFlat | RustSpectralLibrary]]:
        """Generator for raw data and spectral library."""
        # iterate over raw files and yield raw data and spectral library
        for raw_location in self.raw_path_list:
            raw_name = Path(raw_location).stem
            yield raw_name, raw_location, self.spectral_library

    def _has_quant_results(self, folder: str) -> bool:
        """Check if `folder` holds all quantification files required for reusing it."""
        required_files = [
            SearchStepFiles.PSM_FILE_NAME,
            SearchStepFiles.FRAG_FILE_NAME,
        ]
        if self.config["transfer_library"]["enabled"]:
            required_files.append(SearchStepFiles.FRAG_TRANSFER_FILE_NAME)

        return all(
            os.path.exists(os.path.join(folder, file_name))
            for file_name in required_files
        )

    def _get_raw_names_with_quant_results(
        self, quant_directory: str, raw_names: list[str]
    ) -> list[str]:
        """Get the names of those `raw_names` for which `quant_directory` holds quantification results."""
        matched_raw_names = [
            raw_name
            for raw_name in raw_names
            if self._has_quant_results(os.path.join(quant_directory, raw_name))
        ]

        logger.progress(
            f"Found quantification results for {len(matched_raw_names)}/{len(raw_names)} raw files in {quant_directory}"
        )

        return matched_raw_names

    def _get_reusable_quant_folders(self) -> dict[str, str]:
        """Map the name of each raw file with reusable quantification results to the folder holding them.

        Returns an empty mapping unless `general.reuse_quant` is set. Considers the directories given in
        `general.reuse_quant_from`, or the quant directory of the current search step if there are none.
        """
        general_config = self.config[ConfigKeys.GENERAL]
        if not general_config[ConfigKeys.GENERAL.REUSE_QUANT]:
            return {}

        raw_names = [Path(raw_location).stem for raw_location in self.raw_path_list]

        folder_by_raw_name = {}
        if reuse_quant_from := general_config[ConfigKeys.GENERAL.REUSE_QUANT_FROM]:
            for quant_directory in reuse_quant_from:
                matched_raw_names = self._get_raw_names_with_quant_results(
                    quant_directory, raw_names
                )

                if not matched_raw_names:
                    raise ConfigError(
                        f"{ConfigKeys.GENERAL}.{ConfigKeys.GENERAL.REUSE_QUANT_FROM}",
                        quant_directory,
                        "final",
                        "No quantification results found for any of the raw files. This directory needs to "
                        f"hold one folder per raw file, e.g. '{os.path.join(quant_directory, raw_names[0], SearchStepFiles.PSM_FILE_NAME)}'.",
                    )

                for raw_name in matched_raw_names:
                    if raw_name in folder_by_raw_name:
                        raise ConfigError(
                            f"{ConfigKeys.GENERAL}.{ConfigKeys.GENERAL.REUSE_QUANT_FROM}",
                            str(reuse_quant_from),
                            "final",
                            f"Found quantification results for {raw_name} in more than one directory: "
                            f"{folder_by_raw_name[raw_name]} and {quant_directory}",
                        )

                    folder_by_raw_name[raw_name] = os.path.join(
                        quant_directory, raw_name
                    )

        else:
            current_step_quant_dir = get_quant_path(
                self.config, self.config[ConfigKeys.QUANT_DIRECTORY]
            )
            for raw_name in self._get_raw_names_with_quant_results(
                current_step_quant_dir, raw_names
            ):
                folder_by_raw_name[raw_name] = os.path.join(
                    current_step_quant_dir, raw_name
                )

        if missing_raw_names := [
            raw_name for raw_name in raw_names if raw_name not in folder_by_raw_name
        ]:
            msg = f"Found no quantification results for {len(missing_raw_names)}/{len(raw_names)} raw files"
            if general_config[ConfigKeys.GENERAL.FAIL_FAST]:
                raise GenericUserError(
                    f"{msg}: {missing_raw_names}",
                    f"Set '{ConfigKeys.GENERAL}.{ConfigKeys.GENERAL.FAIL_FAST}' to false to process them instead.",
                )
            logger.warning(f"{msg}, they will be processed: {missing_raw_names}")

        return folder_by_raw_name

    def run(
        self,
    ) -> list[tuple[str, str]]:
        """Run the search step.

        This has three main parts:
        1. Load or build the spectral library
        2. Iterate over all raw files and perform the search workflow
        3. Collect and summarize the results

        Returns
        -------
        list of tuples
            List of tuples containing (step_name, raw_file_name) for files that encountered errors during processing.
        """
        if self.spectral_library is None:
            logger.progress("Loading spectral library")
            self.load_library()

        if not self.raw_path_list:
            logger.warning("No raw files provided, nothing to search.")
            return []

        logger.progress(
            f"=================== Starting Search Workflows for step {self._step_name} ==================="
        )

        reusable_quant_folders = self._get_reusable_quant_folders()
        workflow_class = WORKFLOW_CLASSES[self.config["search"]["extraction_backend"]]

        workflow_folder_list = []
        raw_files_with_errors = []

        for i, (raw_name, dia_path, speclib) in enumerate(self._get_run_data()):
            workflow = None
            random_state = (
                None if self._np_rng is None else self._np_rng.integers(0, 1_000_000)
            )

            msg = f" (random_state: {random_state})" if random_state is not None else ""
            logger.progress(
                f"Loading raw file {i + 1}/{len(self.raw_path_list)}: {raw_name} {msg}"
            )

            try:
                # no workflow is created for reused results to make sure their folder is not written to
                if (reused_folder := reusable_quant_folders.get(raw_name)) is not None:
                    logger.info(
                        f"Reusing quantification results from {reused_folder}, skipping processing .."
                    )
                    workflow_folder_list.append(reused_folder)
                    continue

                workflow = workflow_class(
                    raw_name,
                    self.config,
                    quant_path=self.config[ConfigKeys.QUANT_DIRECTORY],
                    random_state=random_state,
                )

                self._process_raw_file(workflow, dia_path, speclib)

                workflow_folder_list.append(workflow.path)

            except Exception as e:
                _log_exception_event(e, raw_name, workflow)
                raw_files_with_errors.append((self._step_name, raw_name))

                if self.config[ConfigKeys.GENERAL][ConfigKeys.GENERAL.FAIL_FAST]:
                    raise e

                continue

            finally:
                if workflow and workflow.reporter:
                    workflow.reporter.log_string(f"Finished workflow for {raw_name}")
                    workflow.reporter.__exit__(None, None, None)
                del workflow

        # the loop variable keeps the library alive, `_build_search_output` releases it
        speclib = None

        try:
            if self.config["search_output"]["enabled"]:
                self._build_search_output(workflow_folder_list)
            else:
                logger.info("Skipping the search output")

        except Exception as e:
            _log_exception_event(e)
            raise e
        finally:
            self._clean()

        logger.progress(
            f"=================== Search step '{self._step_name}' finished ==================="
        )

        return raw_files_with_errors

    def _build_search_output(self, workflow_folder_list: list[str]) -> None:
        """Combine the per-run results of all raw files into the search output.

        The output does not search the library again. The library is released before the output is built, so that it
        is not in memory together with the base library and the quantification tables.
        """
        library_precursor_df = self._library_precursor_df()
        annotation_count_df = self._annotation_count_df()
        self.spectral_library = None
        release_memory()

        output = SearchPlanOutput(self.config, self.output_folder)
        output.build(
            workflow_folder_list,
            # the output loads the library only for the MBR library, and releases it before the quantification
            self._load_base_spec_lib
            if self.config["general"]["save_mbr_library"]
            else None,
            library_precursor_df,
            annotation_count_df,
        )

    def _load_base_spec_lib(self) -> SpecLibBase:
        """Load the base library that `load_library` saved before it added the decoys."""
        # TODO: find a way to avoid loading the library again from disk
        base_spec_lib = SpecLibBase()
        base_spec_lib.load_hdf(
            os.path.join(self.output_folder, SPECLIB_FILE_NAME),
            load_mod_seq=True,
        )
        return base_spec_lib

    def _library_precursor_df(self) -> pd.DataFrame | None:
        """Return the library precursors with at least the columns that `SearchPlanOutput.build` uses.

        `SearchPlanOutput.build` uses the table only if it has the column `pg_qval`. For a Rust library without
        `pg_qval`, the result is None.
        """
        if isinstance(self.spectral_library, RustSpectralLibrary):
            if "pg_qval" not in self.spectral_library.columns:
                return None
            return self.spectral_library.get_precursor_df(
                columns=["proteins", "decoy", "pg_qval"]
            )
        return self.spectral_library.precursor_df

    def _annotation_count_df(self) -> pd.DataFrame | None:
        """Count the library peptides of each protein annotation for the protein FDR.

        An MBR library has protein q-values, so there is no protein FDR and the result is None.
        """
        group_level = self.config["fdr"]["group_level"]
        if isinstance(self.spectral_library, RustSpectralLibrary):
            if "pg_qval" in self.spectral_library.columns:
                return None
            precursor_df = self.spectral_library.get_precursor_df(
                columns=["decoy", "sequence", group_level]
            )
        else:
            precursor_df = self.spectral_library.precursor_df
            if "pg_qval" in precursor_df.columns:
                return None
        return count_library_peptides_per_annotation(precursor_df, group_level)

    def _process_raw_file(
        self,
        workflow: PeptideCentricWorkflow,
        dia_path: str,
        speclib: SpecLibFlat | RustSpectralLibrary,
    ) -> None:
        """Process a single raw file, storing the results on disk."""
        workflow.timing_manager.set_start_time("total")

        workflow.load(dia_path, speclib)

        workflow.search_parameter_optimization()

        psm_df, frag_df = workflow.extraction()

        if self.config["multiplexing"]["enabled"]:
            psm_df = workflow.requantify(psm_df)

        if self.config["transfer_library"]["enabled"]:
            psm_df, frag_transfer_df = workflow.requantify_fragments(psm_df)
        else:
            frag_transfer_df = None

        workflow_path = Path(workflow.path)
        psm_df["run"] = workflow.instance_name

        for file_name, df in {
            SearchStepFiles.PSM_FILE_NAME: psm_df,
            SearchStepFiles.FRAG_FILE_NAME: frag_df,
            SearchStepFiles.FRAG_TRANSFER_FILE_NAME: frag_transfer_df,
        }.items():
            if df is not None:
                file_path = workflow_path / file_name
                workflow.reporter.log_string(f"Saving results to {file_path}")
                df.to_parquet(file_path, index=False)

        workflow.timing_manager.set_end_time("total")
        workflow.timing_manager.save()

    def _clean(self):
        if not self.config["general"]["save_library"]:
            library_path = Path(self.output_folder) / SPECLIB_FILE_NAME
            try:
                library_path.unlink(missing_ok=True)
            except Exception as e:
                logger.exception(f"Error removing library {library_path}: {e}")

    def _log_inputs(self):
        """Log all relevant inputs."""
        logger.info(f"Searching {len(self.raw_path_list)} files:")
        for f in self.raw_path_list:
            logger.info(f"  {os.path.basename(f)}")

        logger.info(f"Using {len(self.fasta_path_list)} fasta files:")
        for f in self.fasta_path_list:
            logger.info(f"  {f}")

        logger.info(f"Using library: {self.library_path}")
        logger.info(f"Saving output to: {self.output_folder}")

    @staticmethod
    def _expand_config_paths(config: Config) -> None:
        """Expand ~ in all user-provided path config values."""

        for key in [
            ConfigKeys.OUTPUT_DIRECTORY,
            ConfigKeys.LIBRARY_PATH,
            ConfigKeys.QUANT_DIRECTORY,
            ConfigKeys.RAW_PATHS,
            ConfigKeys.FASTA_PATHS,
        ]:
            value = config.get(key)
            if isinstance(value, list):
                paths = []
                for p in value:
                    paths.append(expand_path(p))

                config.set_value(key, paths)

            elif value is not None:
                config.set_value(key, expand_path(value))

        # these cannot be treated in above loop easily
        config.set_value(
            (ConfigKeys.GENERAL, ConfigKeys.GENERAL.REUSE_QUANT_FROM),
            [
                expand_path(path)
                for path in config.get(ConfigKeys.GENERAL, {}).get(
                    ConfigKeys.GENERAL.REUSE_QUANT_FROM, []
                )
            ],
        )

        config.set_value(
            (
                ConfigKeys.LIBRARY_PREDICTION,
                ConfigKeys.LIBRARY_PREDICTION.PEPTDEEP_MODEL_PATH,
            ),
            expand_path(
                config.get(ConfigKeys.LIBRARY_PREDICTION, {}).get(
                    ConfigKeys.LIBRARY_PREDICTION.PEPTDEEP_MODEL_PATH
                )
            ),
        )

    def _validate_config(self):
        """Validate the config for required parameters and combinations.

        TODO move this to a dedicated class.
        """
        extraction_backend = self._config["search"]["extraction_backend"]
        if extraction_backend not in WORKFLOW_CLASSES:
            raise ConfigError(
                "search.extraction_backend",
                extraction_backend,
                "final",
                f"Supported backends are: {ExtractionBackend.get_values()}",
            )

        if (
            self._config["multiplexing"]["enabled"]
            and not WORKFLOW_CLASSES[extraction_backend].SUPPORTS_MULTIPLEXING
        ):
            raise ConfigError(
                "multiplexing.enabled",
                "True",
                "final",
                f"Multiplexing is not yet supported with the '{extraction_backend}' extraction backend.",
            )

        general_config = self._config[ConfigKeys.GENERAL]

        if not self._config["search_output"]["enabled"] and (
            general_config["transfer_step_enabled"]
            or general_config["mbr_step_enabled"]
        ):
            raise ConfigError(
                "search_output.enabled",
                "False",
                "final",
                "Multistep search needs the search output of each step.",
            )

        reuse_quant_from = general_config[ConfigKeys.GENERAL.REUSE_QUANT_FROM]

        # silently ignoring the directories would lead to re-searching all raw files
        if reuse_quant_from and not general_config[ConfigKeys.GENERAL.REUSE_QUANT]:
            raise ConfigError(
                f"{ConfigKeys.GENERAL}.{ConfigKeys.GENERAL.REUSE_QUANT_FROM}",
                str(reuse_quant_from),
                "final",
                f"Requires '{ConfigKeys.GENERAL}.{ConfigKeys.GENERAL.REUSE_QUANT}' to be set.",
            )

        thread_count = general_config[ConfigKeys.GENERAL.THREAD_COUNT]
        if (
            sys.platform == "win32"
            and sys.version_info < (3, 13)
            and thread_count > MAX_WINDOWS_PROCESS_COUNT
        ):
            raise ConfigError(
                f"{ConfigKeys.GENERAL}.{ConfigKeys.GENERAL.THREAD_COUNT}",
                str(thread_count),
                "final",
                f"At most {MAX_WINDOWS_PROCESS_COUNT} threads are supported on Windows with Python < 3.13.",
            )


def _log_exception_event(
    e: Exception, raw_name: str | None = None, workflow: WorkflowBase | None = None
) -> None:
    """Log exception and emit event to reporter if available."""
    prefix = (
        "Error:" if raw_name is None else f"Search for {raw_name} failed with error:"
    )

    if isinstance(e, CustomError):
        logger.error(f"{prefix} {e.error_code} {e.msg}")
        logger.error(e.detail_msg)
    else:
        logger.error(f"{prefix} {e}", exc_info=True)

    if workflow is not None and workflow.reporter:
        workflow.reporter.log_string(
            value=str(e),
            verbosity="error",
        )
        workflow.reporter.log_event(name="exception", value=str(e), exception=e)
