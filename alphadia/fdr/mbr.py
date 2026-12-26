"""Filters of the MBR step.

The MBR step searches every run again for the elution groups that the first search identified in at least one run. A
transfer is a precursor whose elution group the first search did not identify in the same run. Nearly all false
identifications of the MBR step are transfers, but one q-value over all precursors of a run hides them among the many
true precursors. The filters therefore calculate q-values among the transfers. `fdr.mbr_first_step_folder`, the output
folder of the first search, switches them on.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from alphadia.constants.keys import SearchStepFiles
from alphadia.fdr.fdr import get_q_values
from alphadia.workflow.base import QUANT_FOLDER_NAME

logger = logging.getLogger()

# The same precursor in both searches. `precursor_idx` cannot be used, as the decoy generation numbers the precursors
# of each library anew.
_PRECURSOR_KEY = ["elution_group_idx", "decoy", "channel", "sequence", "charge"]
_PROTEIN_COLUMNS = ["proteins", "genes"]
LIBRARY_COLUMNS = [*_PRECURSOR_KEY, *_PROTEIN_COLUMNS]

# Lower limit of `proba` in the protein group score, so that one peptide does not decide the score.
MIN_PROBA = 1e-12


def first_search_psm_paths(first_step_folder: str) -> list[Path]:
    """The precursor files of all runs of the first search."""
    return list(
        Path(first_step_folder, QUANT_FOLDER_NAME).glob(
            f"*/{SearchStepFiles.PSM_FILE_NAME}"
        )
    )


def add_transfer_q_values(
    psm_df: pd.DataFrame, first_step_folder: str, raw_name: str
) -> pd.DataFrame:
    """Give each transfer in run `raw_name` its q-value among the transfers with the same number of first-search runs.

    A transfer from one other run is far more often false than one from many runs. The number of runs counts the
    identifications of the target and of the decoy of an elution group alike. Otherwise the decoys would not be in the
    same class as the false targets that they stand for. The other precursors keep their q-value.
    """
    elution_groups = {
        psm_path.parent.name: pd.read_parquet(psm_path, columns=["elution_group_idx"])[
            "elution_group_idx"
        ].unique()
        for psm_path in first_search_psm_paths(first_step_folder)
    }
    n_runs = pd.Series(np.concatenate(list(elution_groups.values()))).value_counts()

    psm_df = psm_df.reset_index(drop=True)
    transfers = psm_df[
        ~psm_df["elution_group_idx"].isin(elution_groups.get(raw_name, []))
    ]
    for _, same_n_runs in transfers.groupby(
        transfers["elution_group_idx"].map(n_runs), dropna=False
    ):
        psm_df.loc[same_n_runs.index, "qval"] = get_q_values(same_n_runs)["qval"]
    return psm_df


def add_first_search(
    psm_df: pd.DataFrame,
    frag_df: pd.DataFrame,
    library_df: pd.DataFrame,
    first_step_folder: str,
    raw_name: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add the first-search identifications of run `raw_name` that the MBR step did not find again.

    Parameters
    ----------
    psm_df : pd.DataFrame
        Precursors of the run in the MBR step.
    frag_df : pd.DataFrame
        Their fragments.
    library_df : pd.DataFrame
        The precursors of the MBR library with `precursor_idx` and `LIBRARY_COLUMNS`. An identification that is not in
        the library did not pass the protein FDR of the first search and is not added.
    first_step_folder : str
        Output folder of the first search.
    raw_name : str
        Name of the run.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        The precursors with the new column `is_transfer`, and the fragments. The added precursors have the index and
        the protein group of the MBR library.

    """
    run_folder = Path(first_step_folder, QUANT_FOLDER_NAME, raw_name)
    if not (run_folder / SearchStepFiles.PSM_FILE_NAME).exists():
        logger.warning(f"No first search of {raw_name}, all precursors are transfers")
        return psm_df.assign(is_transfer=True), frag_df

    # the library of the Rust backend gives int64, and pandas makes floats of a mix of uint64 and int64
    library_df = library_df[["precursor_idx", *LIBRARY_COLUMNS]].astype(
        {"precursor_idx": psm_df["precursor_idx"].dtype}
    )
    first_psm_df = pd.read_parquet(run_folder / SearchStepFiles.PSM_FILE_NAME)
    is_transfer = ~psm_df["elution_group_idx"].isin(first_psm_df["elution_group_idx"])
    is_lost = ~first_psm_df["elution_group_idx"].isin(psm_df["elution_group_idx"])
    lost_psm_df = (
        first_psm_df[is_lost]
        .drop(columns=_PROTEIN_COLUMNS)
        .rename(columns={"precursor_idx": "first_precursor_idx"})
        .merge(library_df, on=_PRECURSOR_KEY, validate="many_to_one")
    )

    first_frag_df = pd.read_parquet(run_folder / SearchStepFiles.FRAG_FILE_NAME)
    lost_frag_df = (
        first_frag_df.rename(columns={"precursor_idx": "first_precursor_idx"})
        .merge(lost_psm_df[["first_precursor_idx", "precursor_idx"]])
        .drop(columns="first_precursor_idx")
    )

    logger.info(
        f"MBR step: {is_transfer.sum():,} of {len(psm_df):,} precursors are transfers, "
        f"{len(lost_psm_df):,} identifications added from the first search"
    )
    return (
        pd.concat(
            [
                psm_df.assign(is_transfer=is_transfer),
                lost_psm_df.drop(columns="first_precursor_idx").assign(
                    is_transfer=False
                ),
            ],
            ignore_index=True,
        ),
        pd.concat([frag_df, lost_frag_df], ignore_index=True),
    )


def _passing(df: pd.DataFrame, fdr: float) -> pd.DataFrame:
    """The rows of `df` with a q-value of at most `fdr` among all rows, from the columns `proba` and `decoy`."""
    df = get_q_values(df, decoy_column="decoy", extra_sort_columns=[])
    return df[df["qval"] <= fdr]


def filter_transfers(
    psm_df: pd.DataFrame, fdr: float, run_protein_fdr: float
) -> pd.DataFrame:
    """Filter the transfers of all runs by precursor, and then all precursors by the protein groups of their run.

    1. A transferred precursor needs a q-value <= `fdr` among the transferred precursors of all runs. The best `proba`
       over the runs is its score.
    2. A protein group needs a q-value <= `run_protein_fdr` among the groups of the run. Its score is the sum of the
       logarithms of the best `proba` of each peptide in the run.
    3. A protein group that has only transfers in a run also needs a q-value <= `fdr` among all such groups of all runs.

    Parameters
    ----------
    psm_df : pd.DataFrame
        Precursors of all runs, targets and decoys, with the protein group `pg` and `is_transfer`.
    fdr : float
        The q-value threshold of the filters over all runs.
    run_protein_fdr : float
        The q-value threshold of the protein groups of a run.

    Returns
    -------
    pd.DataFrame
        The rows of `psm_df` that pass, with the q-value of the protein group in its run in the column `pg_run_qval`.

    """
    n_before = len(psm_df)
    transfers = psm_df[psm_df["is_transfer"]]
    precursors = transfers.groupby(["precursor_idx", "decoy"], as_index=False)[
        "proba"
    ].min()
    passing_idx = _passing(precursors, fdr)["precursor_idx"]
    psm_df = psm_df[~psm_df["is_transfer"] | psm_df["precursor_idx"].isin(passing_idx)]
    n_precursor_filter = len(psm_df)

    group_key = ["run", "pg", "decoy"]
    peptides = psm_df.groupby([*group_key, "sequence"], as_index=False).agg(
        proba=("proba", "min"), is_transfer=("is_transfer", "all")
    )
    peptides["proba"] = np.log(peptides["proba"].clip(lower=MIN_PROBA))
    groups = peptides.groupby(group_key, as_index=False).agg(
        proba=("proba", "sum"), is_transfer=("is_transfer", "all")
    )
    new_groups = groups[groups["is_transfer"]]
    failing_new_groups = new_groups.index.difference(_passing(new_groups, fdr).index)
    groups = pd.concat(
        get_q_values(
            run_df,
            decoy_column="decoy",
            qval_column="pg_run_qval",
            extra_sort_columns=[],
        )
        for _, run_df in groups.groupby("run")
    ).drop(index=failing_new_groups)
    passing_groups = groups[groups["pg_run_qval"] <= run_protein_fdr]
    psm_df = psm_df.merge(passing_groups[[*group_key, "pg_run_qval"]], on=group_key)

    logger.info(
        f"MBR step: {n_before:,} precursors over all runs, {n_precursor_filter:,} after the q-value of the transferred "
        f"precursors, {len(psm_df):,} after the protein group q-values"
    )
    return psm_df
