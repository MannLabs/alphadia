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

PROTEIN_DELIMITER = ";"
# The score takes the logarithm of the precursor probability.
MIN_PROBA = 1e-300
# Weight of the coverage term of the protein group score. With 1, the identified peptides and the coverage count the
# same.
COVERAGE_WEIGHT = 1.0
# A group with a lower coverage, or with no protein in the library, is scored with this coverage.
MIN_COVERAGE = 1e-4


def _library_peptides_per_protein(library_peptide_df: pd.DataFrame) -> pd.Series:
    """Count the target peptides (unique sequences) that the library holds for each protein."""
    targets = library_peptide_df.loc[
        library_peptide_df["decoy"] == 0, ["pg", "sequence"]
    ].drop_duplicates()
    by_protein = targets.assign(
        protein=targets["pg"].str.split(PROTEIN_DELIMITER)
    ).explode("protein")
    return by_protein.groupby("protein")["sequence"].nunique()


def _score_protein_groups(
    confident: pd.DataFrame, library_peptide_df: pd.DataFrame
) -> pd.DataFrame:
    """Score each protein group, target or decoy, from its confident precursors. Lower is better.

    score = log(best precursor) - log(peptides) - COVERAGE_WEIGHT * log(coverage)

    - best precursor: the lowest decoy probability (`proba`) of the precursors of the group. It is the strongest
      evidence for the group.
    - peptides: the number of identified peptides (unique sequences) of the group, over all runs. The best precursor
      alone ranks a protein with one good precursor like one with twenty.
    - coverage: peptides over the number of target peptides that the library holds for the protein, clipped to
      MIN_COVERAGE and 1. A large protein collects more false peptides by chance, so the same number of peptides counts
      less for it. For a group of several proteins, the library peptide counts of its proteins are averaged.

    A decoy group carries the protein names of its targets, so it is held against the same library peptide count.
    The score has no fitted parameter and no random state.

    Parameters
    ----------
    confident : pd.DataFrame
        Confident precursors with the columns `pg`, `decoy`, `proba` and `sequence`.
    library_peptide_df : pd.DataFrame
        Library precursors with the columns `pg` (the proteins of the precursor, separated by PROTEIN_DELIMITER),
        `decoy` and `sequence`.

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

    library_peptides = _library_peptides_per_protein(library_peptide_df)
    pg = groups["pg"].drop_duplicates()
    by_protein = pd.DataFrame(
        {"pg": pg, "protein": pg.str.split(PROTEIN_DELIMITER)}
    ).explode("protein")
    by_protein["library_peptides"] = by_protein["protein"].map(library_peptides)
    group_library_peptides = groups["pg"].map(
        by_protein.groupby("pg")["library_peptides"].mean()
    )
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
    psm_df: pd.DataFrame, library_peptide_df: pd.DataFrame
) -> pd.DataFrame:
    """Perform protein FDR on PSM dataframe.

    The protein groups are scored with `_score_protein_groups` and get their q-value from the target-decoy ratio.
    Groups without a confident precursor get NO_EVIDENCE_QVAL.

    Parameters
    ----------
    psm_df : pd.DataFrame
        Precursors of all runs with the columns `pg`, `decoy`, `proba`, `qval` and `sequence`.
    library_peptide_df : pd.DataFrame
        Library precursors with the columns `pg`, `decoy` and `sequence`, for the coverage of the groups.

    Returns
    -------
    pd.DataFrame
        `psm_df` with the column `pg_qval`.
    """
    confident = psm_df.loc[
        psm_df["qval"] <= MAX_PRECURSOR_QVAL_FOR_PROTEIN_SCORING,
        ["pg", "decoy", "proba", "sequence"],
    ]
    protein_features = _score_protein_groups(confident, library_peptide_df)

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
