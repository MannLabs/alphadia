import heapq
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from alphadia.constants.keys import InferenceStrategy

PROTEIN_DELIMITER = ";"


def _group_and_parsimony(
    precursor_idx: NDArray[np.int64],
    precursor_ids: NDArray[Any],
    return_parsimony_groups: bool = False,
):
    """Function to group ids based on precursor indices and return groups & master ids as lists

    Parameters
    ----------
    precursor_idx : np.array[int]
        Array containing unique integer indices corresponding to each peptide precursor
    precursor_ids : np.array[str]
        Array of variable length semicolon separated str belonging to a given peptide precursor id

    Returns
    -------
    tuple
        Tuple containing two lists: ids and groups. Each list is ordered by precursor_idx

    """

    # reshape precursor indices and ids into a dictionary of ids linked to sets of precursors
    id_dict = {}
    for precursor, ids in zip(precursor_idx, precursor_ids, strict=True):
        for id in ids.split(";"):
            if id not in id_dict:
                id_dict[id] = set()
            id_dict[id].add(precursor)

    # perform greedy set cover on protein_dict: the id with the most precursors is the next master protein and takes
    # its precursors from all other ids. An id that loses all its precursors this way can join the group of the master.
    # The ids wait in a heap, the largest first and on a tie the one that came first in the input. An id only ever
    # loses precursors, so its entry in the heap can be too large but never too small: an entry that is out of date
    # goes back with its current size, and the first entry that is up to date is the largest id.
    position = {id: i for i, id in enumerate(id_dict)}
    ids_of_precursor = {}
    for id, precursors in id_dict.items():
        for precursor in precursors:
            ids_of_precursor.setdefault(precursor, []).append(id)
    heap = [(-len(precursors), position[id], id) for id, precursors in id_dict.items()]
    heapq.heapify(heap)

    id_group = []
    id_master = []
    precursor_set = []

    while heap:
        negative_size, _, query_id = heapq.heappop(heap)
        query_peptides = id_dict[query_id]
        if len(query_peptides) != -negative_size:
            if query_peptides:
                heapq.heappush(
                    heap, (-len(query_peptides), position[query_id], query_id)
                )
            continue
        del id_dict[query_id]

        # remove the query's precursors from all other ids
        depleted = []
        for precursor in query_peptides:
            for subject_protein in ids_of_precursor[precursor]:
                if subject_protein == query_id:
                    continue
                subject_peptides = id_dict[subject_protein]
                subject_peptides.discard(precursor)
                if not subject_peptides:
                    depleted.append(subject_protein)

        query_group = [query_id]
        if return_parsimony_groups:
            query_group += sorted(depleted, key=position.get)

        # save query to output lists
        id_group.append(query_group)
        id_master.append(query_id)
        precursor_set.append(query_peptides)

    # convert id_group sublists to semicolon separated strings
    id_group = [";".join(x) for x in id_group]

    # reshape output data and align with precursor dataframe input. Use dictionary for efficient ordering
    # TODO consider iterating over precursor_idx directly
    return_dict = {}
    for i, peptide_set in enumerate(precursor_set):
        for key in peptide_set:
            return_dict[key] = (id_master[i], id_group[i])

    # check that all precursors are found again
    if len(return_dict) != len(precursor_idx):
        raise ValueError(
            f"""Not all precursors were found in the output of the grouping function. {len(return_dict)} precursors were found, but {len(precursor_idx)} were expected."""
        )

    # check that all return_dict keys are unique. Assume same length and unique keys constitutes match to precursor_idx
    if len(return_dict) != len(set(return_dict.keys())):
        raise ValueError(
            """Not all precursors were found in the output of the grouping function.
            Duplicate precursors were found."""
        )

    # order by precursor index and return as lists
    # TODO look above, order by precursor_idx directly?
    return_dict_ordered = {key: return_dict[key] for key in precursor_idx}
    ids, groups = zip(*return_dict_ordered.values(), strict=True)

    return ids, groups


def _restrict_to_masters(annotation: str, masters: set[str]) -> str:
    """Drop the proteins of a protein annotation that are no master protein."""
    return PROTEIN_DELIMITER.join(
        sorted(set(annotation.split(PROTEIN_DELIMITER)) & masters)
    )


def _name_indistinguishable(annotations: pd.Series) -> dict[str, str]:
    """Map each protein to the sorted names of all proteins with exactly the same precursors, itself included."""
    precursors_of_protein = {}
    for i, annotation in enumerate(annotations):
        for protein in set(annotation.split(PROTEIN_DELIMITER)):
            precursors_of_protein.setdefault(protein, []).append(i)

    proteins_of_precursors = {}
    for protein, precursors in precursors_of_protein.items():
        proteins_of_precursors.setdefault(tuple(precursors), []).append(protein)

    return {
        protein: PROTEIN_DELIMITER.join(sorted(proteins))
        for proteins in proteins_of_precursors.values()
        for protein in proteins
    }


def _group_decoy_class(
    unique_psm_df: pd.DataFrame,
    genes_or_proteins: str,
    group: bool,
    return_parsimony_groups: bool,
) -> pd.DataFrame:
    """Perform parsimony and optional heuristic grouping within a single decoy class."""
    grouped_df = unique_psm_df.copy()
    grouped_df["pg_master"], grouped_df["pg"] = _group_and_parsimony(
        grouped_df["precursor_idx"].values,
        grouped_df[genes_or_proteins].values,
        return_parsimony_groups,
    )

    # heuristic grouping: from each initial precursor's protein ID set, filter out proteins that
    # are never master proteins within this decoy class
    if group:
        masters = set(grouped_df["pg_master"])
        grouped_df["pg"] = grouped_df[genes_or_proteins].apply(
            _restrict_to_masters, masters=masters
        )
    elif not return_parsimony_groups:
        grouped_df["pg"] = grouped_df["pg_master"].map(
            _name_indistinguishable(grouped_df[genes_or_proteins])
        )

    return grouped_df[["precursor_idx", "pg_master", "pg"]]


def perform_grouping(
    psm_df: pd.DataFrame,
    genes_or_proteins: str = "proteins",
    decoy_column: str = "decoy",
    group: bool = True,
    return_parsimony_groups: bool = False,
):
    """Highest level function for grouping proteins in precursor table

    Parameters
    ----------
    psm_df : pd.DataFrame
        Precursor table with columns "precursor_idx" and protein & decoy columns.
    genes_or_proteins : str
        Column to group proteins by. Defaults to "proteins".
    decoy_column : str
        Column to use for decoy annotation. Defaults to "decoy".
    group : bool
        Whether the peptides that several master proteins share form a group of their own. If False, each peptide belongs
        to the group of its master protein, which names all proteins with the same peptides. Defaults to True.

    Returns
    -------
    pd.DataFrame :
        Precursor table with grouped proteins

    """

    if genes_or_proteins not in ["genes", "proteins"]:
        raise ValueError("Selected column must be 'genes' or 'proteins'")

    # create non-duplicated view of precursor table
    unique_mask = ~psm_df.duplicated(subset=["precursor_idx"], keep="first")

    # make sure column is string and subset to relevant columns
    psm_df[genes_or_proteins] = psm_df[genes_or_proteins].astype(str)
    unique_psm_df = psm_df.loc[
        unique_mask, ["precursor_idx", genes_or_proteins, decoy_column]
    ]

    # group each decoy class independently so master proteins from targets and decoys
    # never leak into each other's heuristic protein groups
    unique_decoys = unique_psm_df[decoy_column].unique()
    if len(unique_decoys) == 1:
        unique_psm_df = _group_decoy_class(
            unique_psm_df,
            genes_or_proteins,
            group,
            return_parsimony_groups,
        )
    else:
        # handle case with multiple decoy classes
        target_mask = unique_psm_df[decoy_column] == 0
        decoy_mask = unique_psm_df[decoy_column] == 1

        target_df = _group_decoy_class(
            unique_psm_df[target_mask],
            genes_or_proteins,
            group,
            return_parsimony_groups,
        )
        decoy_df = _group_decoy_class(
            unique_psm_df[decoy_mask],
            genes_or_proteins,
            group,
            return_parsimony_groups,
        )

        unique_psm_df = pd.concat([target_df, decoy_df])

    return psm_df.merge(unique_psm_df, on="precursor_idx", how="left")


def count_library_peptides_per_annotation(
    library_precursor_df: pd.DataFrame, group_level: str
) -> pd.DataFrame:
    """Count the peptides of the library for each protein annotation, the targets and the decoys apart.

    The protein FDR needs only these counts, so the library does not stay in memory during the output.

    The decoys are counted under their own annotation. Decoys that alphaDIA generates keep the annotation of their
    target, but the decoys of a library that brings its own can be annotated differently, for example with the
    proteins of a reversed proteome.

    Parameters
    ----------
    library_precursor_df : pd.DataFrame
        Library precursors with the columns `decoy`, `sequence` and `group_level`.
    group_level : str
        Column of the protein annotation, `proteins` or `genes`.

    Returns
    -------
    pd.DataFrame
        One row per annotation of the targets and of the decoys, with the columns `annotation`, `decoy` and
        `library_peptides`.
    """
    return (
        library_precursor_df.groupby([group_level, "decoy"], observed=True)["sequence"]
        .nunique()
        .rename_axis(["annotation", "decoy"])
        .rename("library_peptides")
        .reset_index()
        .astype({"annotation": str})
    )


def count_library_peptides_per_group(
    psm_df: pd.DataFrame,
    annotation_count_df: pd.DataFrame,
    inference_strategy: str,
) -> pd.DataFrame:
    """Count for each protein group of `psm_df` the library peptides of its class that can belong to it.

    A library peptide is given its group by the rule that formed the groups of `psm_df`, so the identified peptides of
    a group and its library peptides count the same thing:

    - library: the peptides with the protein annotation of the group.
    - maximum_parsimony: the peptides of any protein of the group.
    - heuristic: the peptides whose proteins, restricted to the master proteins, are the proteins of the group. The
      group A;B of the peptides shared by A and B holds the shared peptides only, not all peptides of A and of B.

    Targets and decoys are grouped apart, so they have their own master proteins. A target group is held against
    the target peptides of the library and a decoy group against the decoy peptides, so the decoys of a library need
    not carry the protein names of the targets.

    Parameters
    ----------
    psm_df : pd.DataFrame
        Precursors after `apply_protein_inference`, with the columns `pg`, `pg_master` and `decoy`.
    annotation_count_df : pd.DataFrame
        Result of `count_library_peptides_per_annotation`.
    inference_strategy : str
        The `InferenceStrategy` that formed the groups of `psm_df`.

    Returns
    -------
    pd.DataFrame
        The columns `pg`, `decoy` and `library_peptides`. It can hold groups that are not in `psm_df`.
    """
    counts = []
    for decoy, class_df in psm_df.groupby("decoy"):
        # library strategy: the annotation is the group
        members = annotation_count_df.loc[
            annotation_count_df["decoy"] == decoy, ["annotation", "library_peptides"]
        ]
        if inference_strategy == InferenceStrategy.HEURISTIC:
            members = members.assign(
                annotation=members["annotation"].apply(
                    _restrict_to_masters, masters=set(class_df["pg_master"])
                )
            )
        elif inference_strategy == InferenceStrategy.MAXIMUM_PARSIMONY:
            group_of_protein = {
                protein: pg
                for pg in class_df["pg"].unique()
                for protein in pg.split(PROTEIN_DELIMITER)
            }
            # a peptide counts once for a group, also if several proteins of the group have it
            members = members.assign(
                annotation=[
                    {group_of_protein.get(protein) for protein in annotation}
                    for annotation in members["annotation"].str.split(PROTEIN_DELIMITER)
                ]
            ).explode("annotation")
        counts.append(
            members.groupby("annotation")["library_peptides"]
            .sum()
            .rename_axis("pg")
            .reset_index()
            .assign(decoy=decoy)
        )
    return pd.concat(counts, ignore_index=True)
