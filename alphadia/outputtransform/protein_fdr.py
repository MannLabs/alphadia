import logging

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from alphadia.exceptions import TooFewProteinsError
from alphadia.fdr import fdr
from alphadia.fdr.plotting import plot_fdr

logger = logging.getLogger()

# Only precursors at or below this q-value contribute to the score of their protein group, and a group without any of
# them gets NO_EVIDENCE_QVAL. Precursors above it but within fdr.fdr stay in the output if their group passes.
# The cutoff is fixed instead of following fdr.fdr: it only has an effect when fdr.fdr is set higher (e.g. 10 %),
# and the precursors this adds are then mostly false at low input.
MAX_PRECURSOR_QVAL_FOR_PROTEIN_SCORING = 0.01
NO_EVIDENCE_QVAL = 1.0

# count features (precursors, peptides, runs per group) reward the false targets that pile up in large groups.
FEATURE_COLUMNS = ["mean_score", "best_score", "worst_score"]
MAX_ITER = 1000
# The features are taken on the logit of the precursor probability.
MIN_PROBA = 1e-300
MAX_PROBA = 1 - 1e-16


def excluded_groups(pg: pd.Series, prefixes) -> np.ndarray:
    """True for every protein group whose proteins ALL start with one of `prefixes` (fdr.protein_fdr_exclude_prefixes)"""
    prefixes = tuple(prefixes or ())
    if not prefixes:
        return np.zeros(len(pg), dtype=bool)
    names = pd.Series(pg.unique())
    flag = names.map(lambda g: all(p.startswith(prefixes) for p in str(g).split(";")))
    return pg.map(dict(zip(names, flag))).to_numpy(dtype=bool)


def perform_protein_fdr(
    psm_df: pd.DataFrame, figure_path: str, exclude_prefixes=()
) -> pd.DataFrame:
    """Perform protein FDR on PSM dataframe.

    Groups made only of proteins named with one of `exclude_prefixes` get a protein FDR of their OWN (their targets
    against their decoys, own classifier), and the other groups one without them. A class too small for that (no decoy
    or no target group) gets the best precursor q-value of each group instead.
    Why separate and not just left out: giving the class only its precursor q-values (2026-12-02, HEK / HeLa + 30k
    de novo entries) let 13x more shuffled twins through (class error ~4.5% instead of 0.4%) - one 1% FDR over all
    precursors does not control a small class, the class's own protein-level competition does.
    """
    out = excluded_groups(psm_df["pg"], exclude_prefixes)
    if out.any():
        rest = perform_protein_fdr(psm_df[~out], figure_path)
        side = psm_df[out]
        try:
            side = perform_protein_fdr(side, None)
            how = "a protein FDR of their own"
        except TooFewProteinsError:
            side = side.assign(
                pg_qval=side.groupby(["pg", "decoy"])["qval"].transform("min").to_numpy()
            )
            how = "too few for their own protein FDR: precursor q-values"
        logger.info(
            f"Protein FDR: {side.loc[side['decoy'] == 0, 'pg'].nunique():,} target groups of "
            f"{', '.join(exclude_prefixes)} kept apart, {how}"
        )
        return pd.concat([rest, side], ignore_index=True)

    confident = psm_df.loc[
        psm_df["qval"] <= MAX_PRECURSOR_QVAL_FOR_PROTEIN_SCORING,
        ["pg", "decoy", "proba"],
    ]
    proba = confident["proba"].clip(MIN_PROBA, MAX_PROBA)
    confident = confident.assign(logit=np.log(proba) - np.log1p(-proba))
    protein_features = (
        confident.groupby(["pg", "decoy"])["logit"]
        .agg(mean_score="mean", best_score="min", worst_score="max")
        .reset_index()
    )

    y = protein_features["decoy"].values
    if len(set(y)) < 2:
        raise TooFewProteinsError("protein FDR needs target and decoy groups")

    X_scaled = StandardScaler().fit_transform(protein_features[FEATURE_COLUMNS].values)
    classifier = LogisticRegression(max_iter=MAX_ITER).fit(X_scaled, y)
    protein_features["proba"] = classifier.predict_proba(X_scaled)[:, 1]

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

    if figure_path is not None:
        # get_q_values sorts the groups, so the labels are taken from the sorted frame, not from `y`
        sorted_y = protein_features["decoy"].to_numpy()
        plot_fdr(
            sorted_y,
            sorted_y,
            protein_features["proba"].values,
            protein_features["proba"].values,
            protein_features["pg_qval"],
            figure_path,
        )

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
