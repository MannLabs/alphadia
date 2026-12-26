import logging
import os
from collections.abc import Callable
from typing import TYPE_CHECKING

import pandas as pd
from alphabase.peptide import fragment
from alphabase.spectral_library import base
from alphabase.spectral_library.base import SpecLibBase

from alphadia import utils
from alphadia.constants.keys import (
    INTERNAL_TO_OUTPUT_MAPPING,
    NormalizationMethods,
    SearchPlanFiles,
)
from alphadia.exceptions import NoPSMFilesFoundError, NoPSMFoundError
from alphadia.fdr.mbr import filter_transfers
from alphadia.libtransform.mbr import MbrLibraryBuilder
from alphadia.outputtransform.df_builders import (
    build_run_internal_df,
    build_run_stat_df,
    log_stat_df,
    transfer_library_stat_df,
)
from alphadia.outputtransform.grouping import count_library_peptides_per_group
from alphadia.outputtransform.outputaccumulator import (
    AccumulationBroadcaster,
    TransferLearningAccumulator,
)
from alphadia.outputtransform.protein_fdr import (
    add_global_precursor_q,
    apply_library_global_q,
    apply_library_pg_qval,
    filter_groups_by_global_precursor_q,
    perform_protein_fdr,
)
from alphadia.outputtransform.quantification import (
    QuantOutputBuilder,
    get_requested_quant_level_names,
)
from alphadia.outputtransform.utils import (
    apply_output_column_names,
    apply_protein_inference,
    get_channels_from_config,
    load_psm_files_from_folders,
    log_protein_fdr_summary,
    prepare_psm_dataframe,
    write_table,
)
from alphadia.workflow.config import Config

if TYPE_CHECKING:
    from alphadia.transferlearning.train import FinetuneManager

logger = logging.getLogger()

# precursor and protein group FDR of the identifications the MBR library is built from, independent of fdr.fdr
MBR_LIBRARY_FDR = 0.01


class SearchPlanOutput:
    def __init__(self, config: Config, output_folder: str):
        """Combine individual searches into and build combined outputs

        In alphaDIA the search plan orchestrates the library building preparation,
        schedules the individual searches and combines the individual outputs into a single output.

        The SearchPlanOutput class is responsible for combining the individual search outputs into a single output.

        This includes:
        - combining the individual precursor tables
        - building the output stat table
        - performing protein grouping
        - performing protein FDR
        - performin label-free quantification
        - building the spectral library

        Parameters
        ----------

        config: Config
            Configuration object

        output_folder: str
            Output folder
        """
        self.config = config
        self.output_folder = output_folder

    def build(
        self,
        folder_list: list[str],
        base_spec_lib: base.SpecLibBase | Callable[[], base.SpecLibBase] | None,
        library_precursor_df: pd.DataFrame | None = None,
        annotation_count_df: pd.DataFrame | None = None,
    ):
        """Build output from a list of search outputs.

        The following files are written to the output folder:
        - precursors
        - stat.tsv
        - internal.tsv
        - speclib.mbr.hdf, if enabled
        - speclib.transfer.hdf, peptdeep.transfer and stats.transfer.tsv, if enabled
        - one quantification matrix per level, if label-free quantification is enabled

        Parameters
        ----------

        folder_list: List[str]
            List of folders containing the search outputs

        base_spec_lib: base.SpecLibBase | Callable[[], base.SpecLibBase], optional
            Base spectral library, or a function that loads it. A loaded library is released after the MBR library is
            built, so that it is not in memory during the label-free quantification.

        library_precursor_df: pd.DataFrame, optional
            Precursor table of the searched library. If it has the column `pg_qval` (an MBR library), the protein
            groups take their q-values from it instead of from a protein FDR.

        annotation_count_df: pd.DataFrame, optional
            Library peptides of each protein annotation of the targets and of the decoys, from
            `count_library_peptides_per_annotation`. The protein FDR needs it.

        """
        logger.progress("Processing search outputs")
        # the decoys stay in until the precursor table is written: the MBR library takes the first search's accepted
        # decoys whether the outputs keep decoys or not
        psm_df = self._build_precursor_table(
            folder_list, library_precursor_df, annotation_count_df
        )

        # every output is written as soon as it is built, so a later failure does not
        # discard the outputs already on disk
        self._write_table(
            self._build_stat_df(folder_list, psm_df), SearchPlanFiles.STAT_FILE_NAME
        )
        self._write_table(
            self._build_internal_df(folder_list), SearchPlanFiles.INTERNAL_FILE_NAME
        )

        if self.config["general"]["save_mbr_library"]:
            if base_spec_lib is None:
                raise ValueError(
                    "Passing base spectral library is required for MBR library building."
                )
            if callable(base_spec_lib):
                base_spec_lib = base_spec_lib()
            mbr_spec_lib = self._build_mbr_library(base_spec_lib, psm_df)
            if mbr_spec_lib is not None:
                self._write_library(mbr_spec_lib, SearchPlanFiles.MBR_LIBRARY_FILE_NAME)
            del mbr_spec_lib
        base_spec_lib = None
        utils.release_memory()

        if self.config["transfer_library"]["enabled"]:
            self._write_library(
                self._build_transfer_library(folder_list),
                SearchPlanFiles.TRANSFER_LIBRARY_FILE_NAME,
            )

        if self.config["transfer_learning"]["enabled"]:
            tune_mgr, transfer_stats_df = self._build_transfer_model()
            self._write_model(tune_mgr)
            self._write_table(
                transfer_stats_df, SearchPlanFiles.TRANSFER_STATS_FILE_NAME
            )

        # LFQ is the most memory-intensive step and runs last, so an OOM kill here
        # does not discard the MBR library and transfer model already on disk
        # Assumption: no step upfront mutates psm_df in place
        lfq_method = self.config["search_output"]["normalization_method"].lower()
        quant_level_names = get_requested_quant_level_names(self.config)
        if lfq_method != NormalizationMethods.NONE and quant_level_names:
            lfq_results, psm_df_with_quant = QuantOutputBuilder(
                psm_df, self.config
            ).build(folder_list)

            self._write_precursor_table(psm_df_with_quant)
            self._write_quant_tables(lfq_results)
        else:
            logger.info("Skipping label free quantification")
            self._write_precursor_table(psm_df)

    def _write_precursor_table(self, psm_df: pd.DataFrame) -> None:
        if not self.config["fdr"]["keep_decoys"]:
            psm_df = psm_df[psm_df["decoy"] == 0]
        file_format = self.config["search_output"]["file_format"]
        self._write_table(
            apply_output_column_names(psm_df),
            f"{SearchPlanFiles.PRECURSORS_FILE_STEM}.{file_format}",
        )

    def _write_quant_tables(self, lfq_results: dict[str, pd.DataFrame]) -> None:
        file_format = self.config["search_output"]["file_format"]
        for level_name, lfq_df in lfq_results.items():
            # a plain rename, as the run columns are not part of the output mapping
            self._write_table(
                lfq_df.rename(columns=INTERNAL_TO_OUTPUT_MAPPING),
                f"{level_name}{SearchPlanFiles.QUANT_MATRIX_SUFFIX}.{file_format}",
            )

    def _write_table(self, df: pd.DataFrame, file_name: str) -> None:
        write_table(df, os.path.join(self.output_folder, file_name))

    def _write_library(self, spec_lib: base.SpecLibBase, file_name: str) -> None:
        library_path = os.path.join(self.output_folder, file_name)
        logger.info(f"Writing spectral library to {library_path}")
        spec_lib.save_hdf(library_path)

    def _write_model(self, tune_mgr: "FinetuneManager") -> None:
        tune_mgr.save_models(
            os.path.join(self.output_folder, SearchPlanFiles.TRANSFER_MODEL_FOLDER_NAME)
        )

    def _build_transfer_model(self) -> tuple["FinetuneManager", pd.DataFrame]:
        """Finetune PeptDeep models using the transfer library on disk.

        Returns
        -------
        tuple[FinetuneManager, pd.DataFrame]
            The manager holding the finetuned models and the combined finetuning statistics
        """
        # imported here so that searches without transfer learning do not import peptdeep
        from alphadia.transferlearning.train import FinetuneManager

        logger.progress("Train PeptDeep Models")

        transfer_lib_path = os.path.join(
            self.output_folder, SearchPlanFiles.TRANSFER_LIBRARY_FILE_NAME
        )
        if not os.path.exists(transfer_lib_path):
            raise ValueError(
                f"Transfer library not found at {transfer_lib_path}, did you enable library generation?"
            )

        transfer_lib = SpecLibBase()
        transfer_lib.load_hdf(
            transfer_lib_path,
            load_mod_seq=True,
        )

        device = utils.get_torch_device(self.config["general"]["use_gpu"])

        tune_mgr = FinetuneManager(
            device=device,
            lr_patience=self.config["transfer_learning"]["lr_patience"],
            test_interval=self.config["transfer_learning"]["test_interval"],
            train_fraction=self.config["transfer_learning"]["train_fraction"],
            validation_fraction=self.config["transfer_learning"]["validation_fraction"],
            test_fraction=self.config["transfer_learning"]["test_fraction"],
            epochs=self.config["transfer_learning"]["epochs"],
            warmup_epochs=self.config["transfer_learning"]["warmup_epochs"],
            batch_size=self.config["transfer_learning"]["batch_size"],
            max_lr=self.config["transfer_learning"]["max_lr"],
            nce=self.config["transfer_learning"]["nce"],
            instrument=self.config["transfer_learning"]["instrument"],
            charged_frag_types=fragment.get_charged_frag_types(
                self.config["transfer_library"]["fragment_types"],
                self.config["transfer_library"]["max_charge"],
            ),
        )
        rt_stats = tune_mgr.finetune_rt(transfer_lib.precursor_df)
        charge_stats = tune_mgr.finetune_charge(transfer_lib.precursor_df)
        ms2_stats = tune_mgr.finetune_ms2(
            transfer_lib.precursor_df.copy(), transfer_lib.fragment_intensity_df.copy()
        )

        return tune_mgr, pd.concat([rt_stats, charge_stats, ms2_stats])

    def _build_transfer_library(
        self,
        folder_list: list[str],
        # TODO: derive from general.thread_count; fixed since the accumulator was added,
        # each process loads the psm and fragment files of one run into memory
        number_of_processes: int = 4,
    ) -> base.SpecLibBase:
        """Accumulate the transfer learning library from the search outputs.

        Parameters
        ----------
        folder_list : List[str]
            The list of output folders.

        number_of_processes : int, optional
            The number of processes to use, by default 4

        Returns
        -------
        base.SpecLibBase
            The transfer Learning library
        """
        logger.progress("======== Building transfer library ========")
        transferAccumulator = TransferLearningAccumulator(
            keep_top=self.config["transfer_library"]["top_k_samples"],
            norm_delta_max=self.config["transfer_library"]["norm_delta_max"],
            precursor_correlation_cutoff=self.config["transfer_library"][
                "precursor_correlation_cutoff"
            ],
            fragment_correlation_ratio=self.config["transfer_library"][
                "fragment_correlation_ratio"
            ],
        )
        accumulationBroadcaster = AccumulationBroadcaster(
            folder_list=folder_list,
            number_of_processes=number_of_processes,
            processing_kwargs={
                "charged_frag_types": fragment.get_charged_frag_types(
                    self.config["transfer_library"]["fragment_types"],
                    self.config["transfer_library"]["max_charge"],
                )
            },
        )

        accumulationBroadcaster.subscribe(transferAccumulator)
        accumulationBroadcaster.run()
        logger.info(
            f"Built transfer library using {len(folder_list)} folders and {number_of_processes} processes"
        )
        log_stat_df(transfer_library_stat_df(transferAccumulator.consensus_speclibase))

        return transferAccumulator.consensus_speclibase

    def _build_precursor_table(
        self,
        folder_list: list[str],
        library_precursor_df: pd.DataFrame | None = None,
        annotation_count_df: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Build precursor table from a list of search outputs

        Parameters
        ----------

        folder_list: List[str]
            List of folders containing the search outputs

        library_precursor_df: pd.DataFrame, optional
            Precursor table of the searched library. If it has the column `pg_qval` (an MBR library), the protein
            groups take their q-values from it instead of from a protein FDR.

        annotation_count_df: pd.DataFrame, optional
            Library peptides of each protein annotation of the targets and of the decoys, from
            `count_library_peptides_per_annotation`. The protein FDR needs it.

        Returns
        -------

        psm_df: pd.DataFrame
            Precursor table, decoys included
        """
        logger.progress("=== Performing protein grouping and FDR ===")

        psm_df_list = load_psm_files_from_folders(folder_list)

        if len(psm_df_list) == 0:
            raise NoPSMFilesFoundError()

        psm_df = pd.concat(psm_df_list)

        if len(psm_df) == 0:
            raise NoPSMFoundError()

        logger.info("Performing protein inference")

        psm_df = prepare_psm_dataframe(psm_df)

        psm_df = apply_protein_inference(
            psm_df,
            self.config["fdr"]["inference_strategy"],
            self.config["fdr"]["group_level"],
        )

        # before the filters, which remove most decoys
        psm_df = (
            apply_library_global_q(psm_df, library_precursor_df)
            if library_precursor_df is not None
            and "global_qval" in library_precursor_df.columns
            else add_global_precursor_q(psm_df)
        )

        if self.config["fdr"]["mbr_first_step_folder"] is not None:
            psm_df = filter_transfers(
                psm_df,
                self.config["fdr"]["fdr"],
                self.config["fdr"]["mbr_run_protein_fdr"],
            )

        if (
            library_precursor_df is not None
            and "pg_qval" in library_precursor_df.columns
        ):
            # An MBR library holds only the groups that passed the protein FDR of the search that built it, which
            # counted the false groups among them, so each group keeps the q-value it got there.
            logger.info("Taking the protein q-values from the MBR library")
            psm_df = apply_library_pg_qval(
                psm_df,
                library_precursor_df[["proteins", "decoy", "pg_qval"]].rename(
                    columns={"proteins": "pg"}
                ),
            )
        else:
            logger.info("Performing protein FDR")
            if annotation_count_df is None:
                raise ValueError(
                    "The protein FDR needs the peptide counts of the searched library."
                )
            group_size_df = count_library_peptides_per_group(
                psm_df,
                annotation_count_df,
                self.config["fdr"]["inference_strategy"],
            )
            psm_df = perform_protein_fdr(psm_df, group_size_df)
        psm_df = psm_df[psm_df["pg_qval"] <= self.config["fdr"]["fdr"]]
        psm_df = filter_groups_by_global_precursor_q(psm_df, self.config["fdr"]["fdr"])

        log_protein_fdr_summary(psm_df)

        return psm_df

    def _build_stat_df(
        self,
        folder_list: list[str],
        psm_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Build stat table from a list of search outputs

        Parameters
        ----------

        folder_list: List[str]
            List of folders containing the search outputs

        psm_df: pd.DataFrame
            Combined precursor table

        Returns
        -------

        stat_df: pd.DataFrame
            Stat table with one row per run and channel
        """
        logger.progress("Building search statistics")

        all_channels = get_channels_from_config(self.config)

        psm_df = psm_df[psm_df["decoy"] == 0]

        stat_df_list = []
        for folder in folder_list:
            raw_name = os.path.basename(folder)
            stat_df_list.append(
                build_run_stat_df(
                    folder,
                    raw_name,
                    psm_df[psm_df["run"] == raw_name],
                    all_channels,
                )
            )

        return pd.concat(stat_df_list)

    def _build_internal_df(self, folder_list: list[str]) -> pd.DataFrame:
        """Build internal data table from a list of search outputs

        Parameters
        ----------

        folder_list: List[str]
            List of folders containing the search outputs

        Returns
        -------

        internal_df: pd.DataFrame
            Internal table with one row per run
        """
        logger.progress("Building internal statistics")

        internal_df_list = []
        for folder in folder_list:
            internal_df_list.append(
                build_run_internal_df(
                    folder,
                )
            )

        return pd.concat(internal_df_list)

    def _build_mbr_library(
        self,
        base_spec_lib: base.SpecLibBase,
        psm_df: pd.DataFrame,
    ) -> SpecLibBase | None:
        """Build MBR spectral library.

        Parameters
        ----------

        base_spec_lib: base.SpecLibBase
            Base spectral library

        psm_df: pd.DataFrame
            Combined precursor table

        Returns
        -------

        SpecLibBase | None
            MBR spectral library, None if there are no precursors
        """
        logger.progress("Building MBR spectral library")

        if len(psm_df) == 0:
            logger.warning("No precursors found, skipping MBR library building")
            return None

        libbuilder = MbrLibraryBuilder(
            fdr=MBR_LIBRARY_FDR,
            keep_decoys=self.config["fdr"]["keep_decoys_in_mbr_library"],
            decoy_type=self.config["fdr"]["decoy_type"],
        )
        mbr_spec_lib = libbuilder(psm_df, base_spec_lib)

        precursor_number = len(mbr_spec_lib.precursor_df)
        protein_number = mbr_spec_lib.precursor_df["proteins"].nunique()

        logger.info(
            f"MBR spectral library contains {precursor_number:,} precursors, {protein_number:,} proteins"
        )

        return mbr_spec_lib
