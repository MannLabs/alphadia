import logging

import numpy as np
import pandas as pd

from alphadia.exceptions import TooFewProteinsError
from alphadia.fdr import fdr

logger = logging.getLogger()

# Only precursors at or below this q-value contribute to the score of their protein group, and a group without any of
# them gets NO_EVIDENCE_QVAL. Precursors above it but within fdr.fdr stay in the output if their group passes.
# The cutoff is fixed instead of following fdr.fdr: it only has an effect when fdr.fdr is set higher (e.g. 10 %),
# and the precursors this adds are then mostly false at low input.
MAX_PRECURSOR_QVAL_FOR_PROTEIN_SCORING = 0.01
NO_EVIDENCE_QVAL = 1.0

# The score takes the logarithm of the precursor probability.
MIN_PROBA = 1e-300
# Weight of the coverage term of the protein group score. With 1, the identified peptides and the coverage count the
# same.
COVERAGE_WEIGHT = 1.0
# A group with a lower coverage, or with no protein in the library, is scored with this coverage.
MIN_COVERAGE = 1e-4


def _score_protein_groups(
    confident: pd.DataFrame, group_size_df: pd.DataFrame
) -> pd.DataFrame:
    """Score each protein group, target or decoy, from its confident precursors. Lower is better.

    score = log(best precursor) - log(peptides) - COVERAGE_WEIGHT * log(coverage)

    - best precursor: the lowest decoy probability (`proba`) of the precursors of the group. It is the strongest
      evidence for the group.
    - peptides: the number of identified peptides (unique sequences) of the group, over all runs. The best precursor
      alone ranks a protein with one good precursor like one with twenty.
    - coverage: peptides over the number of library peptides that can belong to the group, clipped to MIN_COVERAGE
      and 1. A large group collects more false peptides by chance, so the same number of peptides counts less for it.

    The score has no fitted parameter and no random state.

    Parameters
    ----------
    confident : pd.DataFrame
        Confident precursors with the columns `pg`, `decoy`, `proba` and `sequence`.
    group_size_df : pd.DataFrame
        The library peptides of each group, with the columns `pg`, `decoy` and `library_peptides`, see
        `grouping.count_library_peptides_per_group`. A group that is missing is scored with MIN_COVERAGE.

    Returns
    -------
    pd.DataFrame
        One row per group with the columns `pg`, `decoy` and `proba` (the score).
    """
    groups = (
        confident.assign(log_proba=np.log(confident["proba"].clip(lower=MIN_PROBA)))
        .groupby(["pg", "decoy"])
        .agg(best=("log_proba", "min"), n_peptides=("sequence", "nunique"))
        .reset_index()
    )
    if (groups["decoy"] == 0).sum() == 0 or (groups["decoy"] == 1).sum() == 0:
        raise TooFewProteinsError("protein FDR needs target and decoy groups")

    group_library_peptides = groups.merge(
        group_size_df, on=["pg", "decoy"], how="left"
    )["library_peptides"]
    coverage = (
        (groups["n_peptides"] / group_library_peptides).fillna(0).clip(MIN_COVERAGE, 1)
    )

    score = (
        groups["best"]
        - np.log(groups["n_peptides"])
        - COVERAGE_WEIGHT * np.log(coverage)
    )
    return groups.assign(proba=score)[["pg", "decoy", "proba"]]


def perform_protein_fdr(
    psm_df: pd.DataFrame, group_size_df: pd.DataFrame
) -> pd.DataFrame:
    """Perform protein FDR on PSM dataframe.

    The protein groups are scored with `_score_protein_groups` and get their q-value from the target-decoy ratio.
    Groups without a confident precursor get NO_EVIDENCE_QVAL.

    Parameters
    ----------
    psm_df : pd.DataFrame
        Precursors of all runs with the columns `pg`, `decoy`, `proba`, `qval` and `sequence`.
    group_size_df : pd.DataFrame
        The library peptides of each group, with the columns `pg`, `decoy` and `library_peptides`, for the coverage
        of the groups.

    Returns
    -------
    pd.DataFrame
        `psm_df` with the column `pg_qval`.
    """
    confident = psm_df.loc[
        psm_df["qval"] <= MAX_PRECURSOR_QVAL_FOR_PROTEIN_SCORING,
        ["pg", "decoy", "proba", "sequence"],
    ]
    protein_features = _score_protein_groups(confident, group_size_df)

    protein_features = fdr.get_q_values(
        protein_features,
        score_column="proba",
        decoy_column="decoy",
        qval_column="pg_qval",
        extra_sort_columns=["pg"],
    )

    n_targets = (protein_features["decoy"] == 0).sum()
    n_decoys = (protein_features["decoy"] == 1).sum()

    logger.info(f"Protein FDR over {n_targets:,} target and {n_decoys:,} decoy groups")

    scored = psm_df.merge(
        protein_features[["pg", "decoy", "pg_qval"]], on=["pg", "decoy"], how="left"
    )
    scored["pg_qval"] = scored["pg_qval"].fillna(NO_EVIDENCE_QVAL)
    return scored


def apply_library_pg_qval(
    psm_df: pd.DataFrame, library_pg_qval_df: pd.DataFrame
) -> pd.DataFrame:
    """Give each protein group, target or decoy, its q-value from `library_pg_qval_df` (columns `pg`, `decoy` and
    `pg_qval`), and every group without one there NO_EVIDENCE_QVAL.
    """
    # a decoy group carries the protein names of its target group, so the groups are told apart by `pg` and `decoy`
    group_columns = ["pg", "decoy"]
    library_pg_qval = (
        library_pg_qval_df.groupby(group_columns)["pg_qval"].max().reset_index()
    )
    pg_qval = (
        psm_df[group_columns]
        .merge(library_pg_qval, on=group_columns, how="left")["pg_qval"]
        .fillna(NO_EVIDENCE_QVAL)
        .to_numpy()
    )
    return psm_df.assign(pg_qval=pg_qval)


def add_global_precursor_q(psm_df: pd.DataFrame) -> pd.DataFrame:
    """Add the column `global_qval`, the q-value of each row's precursor over all runs, from its best `proba`."""
    precursor_columns = ["precursor_idx", "decoy"]
    best = psm_df.groupby(precursor_columns, as_index=False)["proba"].min()
    best = fdr.get_q_values(
        best, decoy_column="decoy", qval_column="global_qval", extra_sort_columns=[]
    )
    return psm_df.merge(
        best[[*precursor_columns, "global_qval"]], on=precursor_columns, how="left"
    )


def apply_library_global_q(
    psm_df: pd.DataFrame, library_precursor_df: pd.DataFrame
) -> pd.DataFrame:
    """Add the column `global_qval` from the MBR library: the q-value that `add_global_precursor_q` gave the precursor in
    the first search, NaN if the first search did not identify it.

    Nearly all precursors of the MBR library are true, so the MBR step cannot calculate a q-value that tells more.
    """
    return psm_df.merge(
        library_precursor_df[["precursor_idx", "global_qval"]].astype(
            {"precursor_idx": psm_df["precursor_idx"].dtype}
        ),
        on="precursor_idx",
        how="left",
    )


def filter_groups_by_global_precursor_q(
    psm_df: pd.DataFrame, fdr_threshold: float
) -> pd.DataFrame:
    """Keep a protein group in a run if one of its precursors there has a `global_qval` <= `fdr_threshold`, or if the
    group is in more than half of the runs.

    Every run adds its own false precursors, while the true ones repeat. A group that a run has only from a precursor
    that fails over all runs is therefore often false, although the group itself is in the experiment. A group that most
    runs have is not such a case.
    """
    group_columns = ["pg", "decoy"]
    has_confident_precursor = (
        (psm_df["global_qval"] <= fdr_threshold)
        .groupby([psm_df["run"], psm_df["pg"], psm_df["decoy"]])
        .transform("any")
    )
    n_runs = psm_df.groupby(group_columns)["run"].transform("nunique")
    is_kept = has_confident_precursor | (n_runs > psm_df["run"].nunique() / 2)
    logger.info(
        f"Protein groups with a precursor at a q-value <= {fdr_threshold} over all runs, or in more than half of the "
        f"runs: {is_kept.sum():,} of {len(psm_df):,} precursors stay"
    )
    return psm_df[is_kept]
