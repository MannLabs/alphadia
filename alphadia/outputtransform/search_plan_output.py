import logging
import os

import numpy as np
import pandas as pd
from alphabase.peptide import fragment
from alphabase.spectral_library import base
from alphabase.spectral_library.base import SpecLibBase

from alphadia import utils
from alphadia.constants.keys import (
    INTERNAL_TO_OUTPUT_MAPPING,
    ConfigKeys,
    NormalizationMethods,
    SearchPlanFiles,
)
from alphadia.constants.settings import FIGURES_FOLDER_NAME
from alphadia.exceptions import (
    NoPSMFilesFoundError,
    NoPSMFoundError,
    TooFewProteinsError,
)
from alphadia.libtransform.mbr import MbrLibraryBuilder
from alphadia.outputtransform.df_builders import (
    build_run_internal_df,
    build_run_stat_df,
    log_stat_df,
    transfer_library_stat_df,
)
from alphadia.outputtransform.grouping import (
    parsimony_groups,
    perform_unique_peptide_grouping,
)
from alphadia.outputtransform.outputaccumulator import (
    AccumulationBroadcaster,
    TransferLearningAccumulator,
)
from alphadia.outputtransform.protein_fdr import (
    apply_library_pg_qval,
    perform_protein_fdr,
)
from alphadia.outputtransform.quantification import QuantOutputBuilder
from alphadia.outputtransform.utils import (
    apply_output_column_names,
    apply_protein_inference,
    get_channels_from_config,
    load_psm_files_from_folders,
    log_protein_fdr_summary,
    prepare_psm_dataframe,
    write_table,
)
from alphadia.transferlearning.train import FinetuneManager
from alphadia.workflow.config import Config

logger = logging.getLogger()

# The precursor and protein group FDR of the identifications the MBR library is built from is `fdr.mbr_library_fdr`,
# independent of fdr.fdr. `SearchPlan` runs the library step at that FDR so that these identifications are kept.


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

        self._figure_path = (
            os.path.join(self.output_folder, FIGURES_FOLDER_NAME)
            if self.config[ConfigKeys.GENERAL][ConfigKeys.GENERAL.SAVE_FIGURES]
            else None
        )
        if self._figure_path and not os.path.exists(self._figure_path):
            os.makedirs(self._figure_path)

    def build(
        self,
        folder_list: list[str],
        base_spec_lib: base.SpecLibBase | None,
        library_precursor_df: pd.DataFrame | None = None,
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

        base_spec_lib: base.SpecLibBase, optional
            Base spectral library

        library_precursor_df: pd.DataFrame, optional
            Precursor table of the searched library. If it has the column `pg_qval` (an MBR library), the protein
            groups take their q-values from it instead of from a protein FDR.

        """
        logger.progress("Processing search outputs")
        # the decoys stay in until the precursor table is written: the MBR library takes the first search's accepted
        # decoys whether the outputs keep decoys or not
        psm_df = self._build_precursor_table(folder_list, library_precursor_df)

        # The MBR library keeps the groups the protein FDR ran on: the MBR step reads its protein q-values from them
        # by name, and infers its own groups from the proteins they list.
        fdr_groups_psm_df = psm_df
        if self.config["fdr"].get("unique_peptide_groups", False):
            psm_df = self._regroup_by_unique_peptides(psm_df)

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
            mbr_spec_lib = self._build_mbr_library(base_spec_lib, fdr_groups_psm_df)
            if mbr_spec_lib is not None:
                self._write_library(mbr_spec_lib, SearchPlanFiles.MBR_LIBRARY_FILE_NAME)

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
        if (
            self.config["search_output"]["normalization_method"].lower()
            != NormalizationMethods.NONE
        ):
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

    def _write_model(self, tune_mgr: FinetuneManager) -> None:
        tune_mgr.save_models(
            os.path.join(self.output_folder, SearchPlanFiles.TRANSFER_MODEL_FOLDER_NAME)
        )

    def _build_transfer_model(self) -> tuple[FinetuneManager, pd.DataFrame]:
        """Finetune PeptDeep models using the transfer library on disk.

        Returns
        -------
        tuple[FinetuneManager, pd.DataFrame]
            The manager holding the finetuned models and the combined finetuning statistics
        """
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
    ) -> pd.DataFrame:
        """Build precursor table from a list of search outputs

        Parameters
        ----------

        folder_list: List[str]
            List of folders containing the search outputs

        library_precursor_df: pd.DataFrame, optional
            Precursor table of the searched library. If it has the column `pg_qval` (an MBR library), the protein
            groups take their q-values from it instead of from a protein FDR.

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
            psm_df = self._flag_first_pass(psm_df)
            psm_df = self._run_protein_fdr(psm_df)
        else:
            logger.info("Performing protein FDR")
            psm_df = perform_protein_fdr(
                psm_df,
                self._figure_path,
                self.config["fdr"].get("protein_fdr_exclude_prefixes", []),
            )
        psm_df = psm_df[psm_df["pg_qval"] <= self.config["fdr"]["fdr"]]

        # protein groups for COUNTING (DIA-NN-comparable): maximum parsimony over the reported precursors
        psm_df = psm_df.copy()
        psm_df["pg_parsimony"] = parsimony_groups(
            psm_df["pg"].to_numpy(),
            psm_df["precursor_idx"].to_numpy(),
            ((psm_df["decoy"] == 0) & (psm_df["qval"] <= self.config["fdr"]["fdr"])).to_numpy(),
        )
        logger.info(
            f"Protein groups: {psm_df.loc[psm_df['decoy'] == 0, 'pg'].nunique():,} as inferred, "
            f"{psm_df.loc[psm_df['pg_parsimony'] != '', 'pg_parsimony'].nunique():,} by maximum parsimony "
            "(pg.parsimony, for counting)"
        )

        log_protein_fdr_summary(psm_df)

        return psm_df

    def _regroup_by_unique_peptides(self, psm_df: pd.DataFrame) -> pd.DataFrame:
        """Replace the heuristic protein groups of the reported precursors by groups as PEAKS reports them.

        The heuristic inference writes a peptide shared by the proteins A and B as a group "A;B" of its own next to
        "A" and "B": three quantified rows for two proteins, and 14% more groups than there are (HEK, H032_E384).
        PEAKS reports two groups, lists the shared peptide under one of them and takes the quantity of each group
        from its unique peptides only (three-species mix H032_E378, 24 runs: the protein area follows the unique
        peptides in 249 of 249 groups whose unique and shared peptides differ between the runs). The same is done
        here, see `grouping._unique_peptide_groups`:

        - `pg`, `pg_master`: the group of the precursor; every precursor in exactly one group, a group has at least
          one precursor of its own. The number of groups is that of maximum parsimony (`pg_parsimony`), or one or
          two below it when a parsimony group has no precursor of its own.
        - `pg_unique`: False for a precursor that several reported groups hold. It is listed under one of them and
          left out of the protein group quantities.
        - `pg_qval`, `pg_qval_run`, `pg_first_pass`: the best value among the heuristic groups that went into the
          group. The protein FDR itself is unchanged: it ran on the heuristic groups, and only precursors of groups
          that passed it are here.
        """
        n_before = psm_df.loc[psm_df["decoy"] == 0, "pg"].nunique()
        # the table is a concatenation of the runs, so its index repeats
        psm_df = perform_unique_peptide_grouping(
            psm_df.reset_index(drop=True), holder_column="pg"
        )
        psm_df["pg_qval"] = psm_df.groupby(["pg", "decoy"])["pg_qval"].transform("min")
        if "pg_qval_run" in psm_df.columns:
            psm_df["pg_qval_run"] = psm_df.groupby(["run", "pg", "decoy"])[
                "pg_qval_run"
            ].transform("min")
        if "pg_first_pass" in psm_df.columns:
            psm_df["pg_first_pass"] = psm_df.groupby(["run", "pg", "decoy"])[
                "pg_first_pass"
            ].transform("any")
        targets = psm_df[psm_df["decoy"] == 0].drop_duplicates("precursor_idx")
        logger.info(
            f"Protein groups by unique peptides: {targets['pg'].nunique():,} groups from {n_before:,} heuristic "
            f"ones; {int((~targets['pg_unique']).sum()):,} of {len(targets):,} precursors are shared between "
            "reported groups and left out of the protein group quantities"
        )
        return psm_df

    def _run_protein_fdr(self, psm_df: pd.DataFrame) -> pd.DataFrame:
        """Give every protein group a q-value from the precursors of each run alone, and filter on it if configured.

        The protein q-value of the MBR step is that of the whole experiment: it says the group is real somewhere. A
        group that is real in other runs is then reported in a run as soon as one of its precursors is accepted there
        by chance (two-proteome test, H032_E386: 16-37% of the protein groups of a run were of a species not in the
        sample). Here the protein FDR is run on the precursors of each run separately, targets and decoys alike, and
        the result is written to `pg_qval_run`. With `fdr.mbr_run_protein_fdr`, protein groups above `fdr.fdr` in a
        run are removed from that run (same test with a cross-fitted classifier: 0.7-1.5% foreign groups left at 94-97%
        of the sample's own; replicates lose 4-7% of their protein groups, single cells searched with larger runs 20%).
        A run too small for its own protein FDR keeps all its groups.
        """
        # the table is a concatenation of the runs, so its index repeats
        psm_df = psm_df.reset_index(drop=True)
        psm_df["pg_qval_run"] = np.nan
        fdr = self.config["fdr"]["fdr"]
        for run, run_df in psm_df.groupby("run"):
            confident = run_df.loc[run_df["qval"] <= fdr, ["pg", "decoy", "proba", "qval"]]
            try:
                scored = perform_protein_fdr(
                    confident,
                    None,
                    self.config["fdr"].get("protein_fdr_exclude_prefixes", []),
                )
            except TooFewProteinsError:
                logger.warning(
                    f"{run}: too few protein groups for a protein FDR of this run alone, all its groups are kept"
                )
                psm_df.loc[run_df.index, "pg_qval_run"] = 0.0
                continue
            run_qval = scored.groupby(["pg", "decoy"])["pg_qval"].min()
            psm_df.loc[run_df.index, "pg_qval_run"] = run_qval.reindex(
                pd.MultiIndex.from_arrays([run_df["pg"], run_df["decoy"]])
            ).to_numpy()
        # a group without a confident precursor in the run has no evidence there
        psm_df["pg_qval_run"] = psm_df["pg_qval_run"].fillna(1.0)
        targets = psm_df["decoy"] == 0
        logger.info(
            f"Run-specific protein FDR: {int((targets & (psm_df['pg_qval_run'] > fdr)).sum()):,} of "
            f"{int(targets.sum()):,} target precursors are in protein groups above {fdr:.0%} in their run"
        )
        if self.config["fdr"]["mbr_run_protein_fdr"]:
            psm_df = psm_df[psm_df["pg_qval_run"] <= fdr]
        return psm_df

    def _flag_first_pass(self, psm_df: pd.DataFrame) -> pd.DataFrame:
        """Mark what the first pass found in the same run, and anchor the MBR result on it.

        The MBR step searches every run with the identifications of all runs, and its protein q-values are those of
        the whole experiment. A peptide that is real in another run can then be reported in a run that does not hold
        it (two-proteome test, H032_E386: up to 4% of the precursors and 37% of the protein groups of a run). The
        first pass of a run used nothing from the other runs. Two columns are added from the precursor table the
        library step wrote next to the MBR library:

        - `first_pass`: the precursor passed `fdr.fdr` in the first pass of this run
        - `pg_first_pass`: at least one precursor of the protein group did

        With `fdr.mbr_first_pass_anchor`, target precursors of protein groups without `pg_first_pass` in a run are
        removed from that run. If the table of the library step is not found, nothing is marked or removed.
        """
        psm_df = psm_df.reset_index(drop=True)
        psm_df["first_pass"] = False
        psm_df["pg_first_pass"] = False
        file_format = self.config["search_output"]["file_format"]
        path = os.path.join(
            os.path.dirname(str(self.config[ConfigKeys.LIBRARY_PATH])),
            f"{SearchPlanFiles.PRECURSORS_FILE_STEM}.{file_format}",
        )
        if not os.path.exists(path):
            logger.warning(
                f"No precursor table of the library step at {path}: first-pass evidence is not marked"
            )
            return psm_df
        run, hash_, qval, decoy = (
            INTERNAL_TO_OUTPUT_MAPPING[c]
            for c in ("run", "mod_seq_charge_hash", "qval", "decoy")
        )
        first = (
            pd.read_parquet(path, columns=[run, hash_, qval, decoy])
            if file_format == "parquet"
            else pd.read_csv(path, sep="\t", usecols=[run, hash_, qval, decoy])
        )
        first = first[(first[qval] <= self.config["fdr"]["fdr"]) & (first[decoy] == 0)]
        # the hash is read back as written (uint64 in parquet, text in a tsv), so both sides are compared as uint64
        found = pd.MultiIndex.from_arrays(
            [first[run].astype(str), first[hash_].astype("uint64")]
        )
        psm_df["first_pass"] = pd.MultiIndex.from_arrays(
            [psm_df["run"].astype(str), psm_df["mod_seq_charge_hash"].astype("uint64")]
        ).isin(found) & (psm_df["decoy"] == 0).to_numpy()
        psm_df["pg_first_pass"] = psm_df.groupby(["run", "pg", "decoy"])[
            "first_pass"
        ].transform("any")
        targets = psm_df["decoy"] == 0
        logger.info(
            f"First-pass evidence in the same run: {int(psm_df.loc[targets, 'first_pass'].sum()):,} of "
            f"{int(targets.sum()):,} target precursors; {int((targets & ~psm_df['pg_first_pass']).sum()):,} are in "
            "protein groups without any"
        )
        if self.config["fdr"]["mbr_first_pass_anchor"]:
            psm_df = psm_df[psm_df["pg_first_pass"] | ~targets]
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
            fdr=self.config["fdr"]["mbr_library_fdr"],
            keep_decoys=self.config["fdr"]["keep_decoys_in_mbr_library"],
            decoy_type=self.config["fdr"]["decoy_type"],
            decoy_rt_shift_fwhm=self.config["fdr"]["mbr_decoy_rt_shift_fwhm"],
        )
        mbr_spec_lib = libbuilder(psm_df, base_spec_lib)

        precursor_number = len(mbr_spec_lib.precursor_df)
        protein_number = mbr_spec_lib.precursor_df["proteins"].nunique()

        logger.info(
            f"MBR spectral library contains {precursor_number:,} precursors, {protein_number:,} proteins"
        )

        return mbr_spec_lib
