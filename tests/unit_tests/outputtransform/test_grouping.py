import time

import numpy as np
import pandas as pd
import pytest

from alphadia.outputtransform import grouping


# helper function to construct test cases
def construct_test_cases():
    # define test cases as outlined in Nesvizhskii, Alexey I., and Ruedi Aebersold. "Interpretation of shotgun proteomic data." Molecular & cellular proteomics 4.10 (2005): 1419-1440. Figure 5
    # additional cases: complex case with multiple proteins, circular case with multiple proteins

    distinct_proteins_input = {
        "precursor_idx": [1, 2, 3, 4],
        "proteins": ["A", "A", "B", "B"],
        "decoy": [0, 0, 0, 0],
    }
    distinct_proteins_expected = {
        "precursor_idx": [1, 2, 3, 4],
        "proteins": ["A", "A", "B", "B"],
        "decoy": [0, 0, 0, 0],
        "pg_master": ["A", "A", "B", "B"],
        "pg": ["A", "A", "B", "B"],  # heuristic grouping
    }

    differentiable_proteins_input = {
        "precursor_idx": [1, 2, 3, 4],
        "proteins": ["A", "A;B", "A;B", "B"],
        "decoy": [0, 0, 0, 0],
    }
    differentiable_proteins_expected = {
        "precursor_idx": [1, 2, 3, 4],
        "proteins": ["A", "A;B", "A;B", "B"],
        "decoy": [0, 0, 0, 0],
        "pg_master": ["A", "A", "A", "B"],
        "pg": ["A", "A;B", "A;B", "B"],  # heuristic grouping
    }

    indistinguishable_proteins_input = {
        "precursor_idx": [1, 2, 3, 4],
        "proteins": ["A;B", "A;B", "A;B", "A;B"],
        "decoy": [0, 0, 0, 0],
    }
    indistinguishable_proteins_expected = {
        "precursor_idx": [1, 2, 3, 4],
        "proteins": ["A;B", "A;B", "A;B", "A;B"],
        "decoy": [0, 0, 0, 0],
        "pg_master": ["A", "A", "A", "A"],
        "pg": ["A", "A", "A", "A"],  # heuristic grouping
    }

    subset_proteins_input = {
        "precursor_idx": [1, 2, 3, 4],
        "proteins": ["A", "A;B", "A;B", "A;B"],
        "decoy": [0, 0, 0, 0],
    }
    subset_proteins_expected = {
        "precursor_idx": [1, 2, 3, 4],
        "proteins": ["A", "A;B", "A;B", "A;B"],
        "decoy": [0, 0, 0, 0],
        "pg_master": ["A", "A", "A", "A"],
        "pg": ["A", "A", "A", "A"],  # heuristic grouping
    }

    subsumable_proteins_input = {
        "precursor_idx": [1, 2, 3, 4],
        "proteins": ["A", "A;B", "B;C", "C"],
        "decoy": [0, 0, 0, 0],  # heuristic grouping
    }
    subsumable_proteins_expected = {
        "precursor_idx": [1, 2, 3, 4],
        "proteins": ["A", "A;B", "B;C", "C"],
        "decoy": [0, 0, 0, 0],
        "pg_master": ["A", "A", "C", "C"],
        "pg": ["A", "A", "C", "C"],  # heuristic grouping
    }

    shared_only_proteins_input = {
        "precursor_idx": [1, 2, 3, 4],
        "proteins": ["A;B", "A;B;C", "A;B;C", "A;C"],
        "decoy": [0, 0, 0, 0],  # heuristic grouping
    }
    shared_only_proteins_expected = {
        "precursor_idx": [1, 2, 3, 4],
        "proteins": ["A;B", "A;B;C", "A;B;C", "A;C"],
        "decoy": [0, 0, 0, 0],
        "pg_master": ["A", "A", "A", "A"],
        "pg": ["A", "A", "A", "A"],  # heuristic grouping
    }

    circular_proteins_input = {
        "precursor_idx": [1, 2, 3, 4],
        "proteins": ["A;B;C", "B;C;D", "C;D;E", "D;E;A"],
        "decoy": [0, 0, 0, 0],
    }
    circular_proteins_expected = {
        "precursor_idx": [1, 2, 3, 4],
        "proteins": ["A;B;C", "B;C;D", "C;D;E", "D;E;A"],
        "decoy": [0, 0, 0, 0],
        "pg_master": ["C", "C", "C", "A"],
        "pg": ["A;C", "C", "C", "A"],  # heuristic grouping
    }

    complex_example_proteins_input = {
        "precursor_idx": [0, 1, 2, 3],
        "proteins": ["P1;P2;P3;P4", "P1;P4", "P2", "P2;P5"],
        "decoy": [0, 0, 0, 0],
    }
    complex_example_proteins_expected = {
        "precursor_idx": [0, 1, 2, 3],
        "proteins": ["P1;P2;P3;P4", "P1;P4", "P2", "P2;P5"],
        "decoy": [0, 0, 0, 0],
        "pg_master": ["P2", "P1", "P2", "P2"],
        "pg": ["P1;P2", "P1", "P2", "P2"],  # heuristic grouping
    }

    test_cases = [
        ("distinct_proteins", distinct_proteins_input, distinct_proteins_expected),
        (
            "differentiable proteins",
            differentiable_proteins_input,
            differentiable_proteins_expected,
        ),
        (
            "indistinguishable proteins",
            indistinguishable_proteins_input,
            indistinguishable_proteins_expected,
        ),
        ("subset proteins", subset_proteins_input, subset_proteins_expected),
        (
            "subsumable proteins",
            subsumable_proteins_input,
            subsumable_proteins_expected,
        ),
        ("shared only", shared_only_proteins_input, shared_only_proteins_expected),
        ("circular", circular_proteins_input, circular_proteins_expected),
        (
            "complex example",
            complex_example_proteins_input,
            complex_example_proteins_expected,
        ),
    ]

    return test_cases


# parametrized function to evaluate test case correctness
@pytest.mark.parametrize("type, input_dict, expected_dict", construct_test_cases())
def test_grouping(
    type: str,
    input_dict: dict,
    expected_dict: dict,
):
    assert (
        grouping.perform_grouping(
            pd.DataFrame(input_dict), genes_or_proteins="proteins"
        ).to_dict(orient="list")
        == expected_dict
    )


# Perform grouping on a large dataset
def test_grouping_fuzz(expected_time: int = 10):
    # test grouping performance with dummy dataset
    n_precursors = 4000

    # generate precursor index and randomize sequence
    precursor_idx = np.random.choice(
        np.array(range(n_precursors)), n_precursors, replace=False
    )

    # generate 7500 random uniprot-like protein IDs
    fake_ids = np.array(
        [
            "P" + str(i)
            for i in np.random.choice(
                np.array(range(10000, 100000, 1)), 5000, replace=False
            )
        ]
    )

    # simulate distribution of IDs per precursor, roughly equivalent to exponential distribution observed in real data
    counts = np.int64(np.ceil(np.random.exponential(scale=10.0, size=n_precursors)))
    proteins = [";".join(np.random.choice(fake_ids, i, replace=True)) for i in counts]

    # decoys
    decoys = [
        np.random.choice(np.array([0, 1]), 1, replace=True)[0]
        for _ in range(n_precursors)
    ]

    # build dummy dataframe
    simulated_psm_data = pd.DataFrame(
        {"precursor_idx": precursor_idx, "proteins": proteins, "decoy": decoys}
    )

    _ = grouping.perform_grouping(simulated_psm_data, genes_or_proteins="proteins")
    assert True  # TODO fix this test


def _greedy_set_cover(
    precursor_idx: list[int], precursor_ids: list[str], return_parsimony_groups: bool
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The greedy set cover spelled out, as the reference for `_group_and_parsimony`.

    The id with the most precursors left takes them, on a tie the id that comes first in the input. With
    `return_parsimony_groups`, the ids that this leaves without precursors join its group.
    """
    precursors_of_id = {}
    for precursor, ids in zip(precursor_idx, precursor_ids, strict=True):
        for id in ids.split(";"):
            precursors_of_id.setdefault(id, set()).add(precursor)

    master_of_precursor, group_of_precursor = {}, {}
    while any(precursors_of_id.values()):
        master = max(precursors_of_id, key=lambda id: len(precursors_of_id[id]))
        taken = precursors_of_id.pop(master)
        group = [master]
        for id, precursors in precursors_of_id.items():
            if precursors and not precursors - taken:
                group.append(id)
            precursors_of_id[id] = precursors - taken
        for precursor in taken:
            master_of_precursor[precursor] = master
            group_of_precursor[precursor] = (
                ";".join(group) if return_parsimony_groups else master
            )
    return (
        tuple(master_of_precursor[precursor] for precursor in precursor_idx),
        tuple(group_of_precursor[precursor] for precursor in precursor_idx),
    )


@pytest.mark.parametrize("return_parsimony_groups", [False, True])
@pytest.mark.parametrize("seed", range(20))
def test_group_and_parsimony_is_the_greedy_set_cover(seed, return_parsimony_groups):
    """Test the masters, the groups and the ties on random precursors of few proteins, where ties are common."""
    # given
    rng = np.random.default_rng(seed)
    n_precursors, n_proteins, max_proteins_per_precursor = 60, 15, 4
    precursor_idx = rng.permutation(n_precursors).tolist()
    precursor_ids = [
        ";".join(
            f"P{protein}"
            for protein in rng.choice(
                n_proteins, rng.integers(1, max_proteins_per_precursor + 1)
            )
        )
        for _ in range(n_precursors)
    ]

    # when
    masters, groups = grouping._group_and_parsimony(
        np.array(precursor_idx), np.array(precursor_ids), return_parsimony_groups
    )

    # then
    expected_masters, expected_groups = _greedy_set_cover(
        precursor_idx, precursor_ids, return_parsimony_groups
    )
    assert masters == expected_masters
    assert groups == expected_groups


def test_group_and_parsimony_groups_many_proteins_fast():
    """Test the grouping of as many proteins as a proteome run has does not take minutes."""
    # given: every precursor belongs to a protein and its two neighbours
    n_proteins, precursors_per_protein, max_seconds = 30000, 5, 20
    precursor_ids = np.array(
        [
            f"P{protein};P{protein + 1};P{protein + 2}"
            for protein in range(n_proteins)
            for _ in range(precursors_per_protein)
        ]
    )
    precursor_idx = np.arange(len(precursor_ids))

    # when
    start = time.perf_counter()
    masters, _ = grouping._group_and_parsimony(precursor_idx, precursor_ids)

    # then
    assert time.perf_counter() - start < max_seconds
    assert len(masters) == len(precursor_ids)


def test_heuristic_grouping_no_decoy_to_target_leakage():
    """Decoy master proteins must not leak into target heuristic protein groups."""
    psm_df = pd.DataFrame(
        {
            "precursor_idx": [1, 2, 3],
            "proteins": ["P1", "P1;P2", "P2"],
            "decoy": [0, 0, 1],
        }
    )

    combined = grouping.perform_grouping(
        psm_df.copy(), genes_or_proteins="proteins", group=True
    )
    targets_only = grouping.perform_grouping(
        psm_df[psm_df["decoy"] == 0].copy(), genes_or_proteins="proteins", group=True
    )

    combined_targets = combined[combined["decoy"] == 0].reset_index(drop=True)
    pd.testing.assert_frame_equal(combined_targets, targets_only.reset_index(drop=True))
    assert combined_targets["pg"].tolist() == ["P1", "P1"]


def test_heuristic_grouping_no_target_to_decoy_leakage():
    """Target master proteins must not leak into decoy heuristic protein groups."""
    psm_df = pd.DataFrame(
        {
            "precursor_idx": [1, 4, 5],
            "proteins": ["P1", "P3", "P3;P1"],
            "decoy": [0, 1, 1],
        }
    )

    combined = grouping.perform_grouping(
        psm_df.copy(), genes_or_proteins="proteins", group=True
    )
    decoys_only = grouping.perform_grouping(
        psm_df[psm_df["decoy"] == 1].copy(), genes_or_proteins="proteins", group=True
    )

    combined_decoys = combined[combined["decoy"] == 1].reset_index(drop=True)
    pd.testing.assert_frame_equal(combined_decoys, decoys_only.reset_index(drop=True))
    assert combined_decoys["pg"].tolist() == ["P3", "P3"]


@pytest.mark.parametrize("genes_or_proteins", ["proteins", "genes"])
@pytest.mark.parametrize("return_parsimony_groups", [False, True])
def test_heuristic_grouping_target_decoy_independence(
    genes_or_proteins: str, return_parsimony_groups: bool
):
    """Heuristic grouping on targets+decoys must match grouping each class alone."""
    psm_df = pd.DataFrame(
        {
            "precursor_idx": [1, 2, 3, 4, 5],
            genes_or_proteins: ["A", "A;B", "B", "C", "C;A"],
            "decoy": [0, 0, 1, 1, 1],
        }
    )

    combined = grouping.perform_grouping(
        psm_df.copy(),
        genes_or_proteins=genes_or_proteins,
        group=True,
        return_parsimony_groups=return_parsimony_groups,
    )
    targets_only = grouping.perform_grouping(
        psm_df[psm_df["decoy"] == 0].copy(),
        genes_or_proteins=genes_or_proteins,
        group=True,
        return_parsimony_groups=return_parsimony_groups,
    )
    decoys_only = grouping.perform_grouping(
        psm_df[psm_df["decoy"] == 1].copy(),
        genes_or_proteins=genes_or_proteins,
        group=True,
        return_parsimony_groups=return_parsimony_groups,
    )

    assert combined["pg"].tolist() == ["A", "A", "B", "C", "C"]
    pd.testing.assert_frame_equal(
        combined[combined["decoy"] == 0].reset_index(drop=True),
        targets_only.reset_index(drop=True),
    )
    pd.testing.assert_frame_equal(
        combined[combined["decoy"] == 1].reset_index(drop=True),
        decoys_only.reset_index(drop=True),
    )


def _library_peptides(annotations: list[str]) -> pd.DataFrame:
    """One target and one decoy library peptide for each protein annotation."""
    return pd.DataFrame(
        {
            "proteins": annotations * 2,
            "sequence": [f"T{i}" for i in range(len(annotations))]
            + [f"D{i}" for i in range(len(annotations))],
            "decoy": [0] * len(annotations) + [1] * len(annotations),
        }
    )


def test_library_peptides_of_a_heuristic_group_are_the_peptides_that_can_belong_to_it():
    """Test the group of the peptides shared by two proteins is held against the shared library peptides only."""
    # given: A has 4 own library peptides, B has 2, and 1 peptide is shared. All three groups are identified as
    # targets. Among the decoys only A is a master protein, so the shared decoy peptide belongs to the decoy group A.
    library_peptide_df = _library_peptides(["A"] * 4 + ["B"] * 2 + ["A;B"])
    psm_df = pd.DataFrame(
        {
            "pg": ["A", "B", "A;B", "A"],
            "pg_master": ["A", "B", "A", "A"],
            "decoy": [0, 0, 0, 1],
        }
    )

    # when
    counts = grouping.count_library_peptides_per_group(
        psm_df,
        grouping.count_library_peptides_per_annotation(library_peptide_df, "proteins"),
        "heuristic",
    )

    # then
    library_peptides = counts.set_index(["pg", "decoy"])["library_peptides"].to_dict()
    assert (
        library_peptides.items()
        >= {("A", 0): 4, ("B", 0): 2, ("A;B", 0): 1, ("A", 1): 5}.items()
    )


def test_library_peptides_of_a_parsimony_group_are_the_peptides_of_its_protein():
    # given: the shared peptide can go to A or to B, and its annotation repeats A as for two isoforms of a gene
    library_peptide_df = _library_peptides(["A"] * 4 + ["B"] * 2 + ["A;A;B"])
    psm_df = pd.DataFrame(
        {"pg": ["A", "B", "A"], "pg_master": ["A", "B", "A"], "decoy": [0, 0, 1]}
    )

    # when
    counts = grouping.count_library_peptides_per_group(
        psm_df,
        grouping.count_library_peptides_per_annotation(library_peptide_df, "proteins"),
        "maximum_parsimony",
    )

    # then
    library_peptides = counts.set_index(["pg", "decoy"])["library_peptides"].to_dict()
    assert library_peptides.items() >= {("A", 0): 5, ("B", 0): 3, ("A", 1): 5}.items()


def test_library_peptides_are_counted_once_per_annotation_and_class():
    """Test a peptide with several precursors counts once, and the decoys are counted apart from the targets."""
    # given
    library_precursor_df = pd.DataFrame(
        {
            "genes": ["A", "A", "A", "A;B", "A", "A"],
            "sequence": ["PEPA", "PEPA", "PEPC", "PEPD", "DECOY", "DECOY"],
            "decoy": [0, 0, 0, 0, 1, 1],
        }
    )

    # when
    counts = grouping.count_library_peptides_per_annotation(
        library_precursor_df, "genes"
    )

    # then
    assert counts.set_index(["annotation", "decoy"])["library_peptides"].to_dict() == {
        ("A", 0): 2,
        ("A;B", 0): 1,
        ("A", 1): 1,
    }


@pytest.mark.parametrize(
    "inference_strategy", ["library", "maximum_parsimony", "heuristic"]
)
def test_library_peptides_of_a_decoy_group_with_its_own_annotation_are_the_decoy_peptides(
    inference_strategy,
):
    """Test the decoys of a library that are not named after the targets are held against the decoy peptides."""
    # given: a library with its own decoys, the peptides of a reversed proteome
    library_precursor_df = pd.DataFrame(
        {
            "proteins": ["A"] * 4 + ["rev_A"] * 3 + ["rev_B"],
            "sequence": [f"T{i}" for i in range(4)] + [f"D{i}" for i in range(4)],
            "decoy": [0] * 4 + [1] * 4,
        }
    )
    psm_df = pd.DataFrame(
        {"pg": ["A", "rev_A"], "pg_master": ["A", "rev_A"], "decoy": [0, 1]}
    )

    # when
    counts = grouping.count_library_peptides_per_group(
        psm_df,
        grouping.count_library_peptides_per_annotation(
            library_precursor_df, "proteins"
        ),
        inference_strategy,
    )

    # then: no group of one class takes the peptides of the other
    library_peptides = counts.set_index(["pg", "decoy"])["library_peptides"].to_dict()
    assert library_peptides.items() >= {("A", 0): 4, ("rev_A", 1): 3}.items()
    assert ("rev_A", 0) not in library_peptides
    assert ("A", 1) not in library_peptides


def test_library_peptides_of_a_library_group_are_the_peptides_with_its_annotation():
    # given: with the library strategy the annotation is the group, as in a library with frozen groups
    library_peptide_df = _library_peptides(["A"] * 4 + ["B"] * 2 + ["A;B"])
    psm_df = pd.DataFrame(
        {"pg": ["A", "A;B"], "pg_master": ["A", "A;B"], "decoy": [0, 0]}
    )

    # when
    counts = grouping.count_library_peptides_per_group(
        psm_df,
        grouping.count_library_peptides_per_annotation(library_peptide_df, "proteins"),
        "library",
    )

    # then
    library_peptides = counts.set_index(["pg", "decoy"])["library_peptides"].to_dict()
    assert library_peptides.items() >= {("A", 0): 4, ("A;B", 0): 1}.items()


@pytest.mark.parametrize(
    ("proteins", "expected"),
    [
        # no protein can be told apart from the other
        (["A;B", "B;A"], ["A;B", "A;B"]),
        # B has a peptide less, so it is not as good an explanation as A
        (["A", "A;B", "A;B"], ["A", "A", "A"]),
        # both have an own peptide, the shared one goes to the larger protein
        (["A", "A;B", "A", "B"], ["A", "A", "A", "B"]),
        # the shared peptide goes to the pair B;C, which has more peptides than A
        (["A", "A;B;C", "B;C", "C;B"], ["A", "B;C", "B;C", "B;C"]),
        # the example of the documentation
        (
            ["A", "A", "A;B", "A;B", "B", "C;D", "D;C"],
            ["A", "A", "A", "A", "B", "C;D", "C;D"],
        ),
        # two isoforms with one gene name
        (["G;G", "G"], ["G", "G"]),
    ],
)
def test_maximum_parsimony_names_the_indistinguishable_proteins(proteins, expected):
    """Each peptide is in one group, and proteins with the same peptides are named together."""
    psm_df = pd.DataFrame(
        {"precursor_idx": range(len(proteins)), "proteins": proteins, "decoy": 0}
    )

    result = grouping.perform_grouping(psm_df, group=False)

    assert result["pg"].tolist() == expected


def test_maximum_parsimony_groups_share_no_protein():
    """No protein is in two groups, and each master protein has one group."""
    rng = np.random.default_rng(0)
    proteins = [
        ";".join(rng.choice([f"P{i}" for i in range(60)], rng.integers(1, 5)))
        for _ in range(300)
    ]
    psm_df = pd.DataFrame(
        {"precursor_idx": range(300), "proteins": proteins, "decoy": [0, 1] * 150}
    )

    result = grouping.perform_grouping(psm_df, group=False)

    for _, class_df in result.groupby("decoy"):
        groups = class_df["pg"].unique()
        members = [protein for pg in groups for protein in pg.split(";")]
        assert len(members) == len(set(members))
        assert class_df.groupby("pg")["pg_master"].nunique().eq(1).all()
        assert class_df["pg_master"].nunique() == len(groups)


def test_library_peptides_of_a_parsimony_group_are_the_peptides_of_all_its_proteins():
    """A library peptide counts once for a group, also if several proteins of the group have it."""
    psm_df = pd.DataFrame(
        {"pg": ["A;B", "C"], "pg_master": ["A", "C"], "decoy": [0, 0]}
    )
    annotation_count_df = pd.DataFrame(
        {
            "annotation": ["A;B", "A", "B;C", "D"],
            "decoy": 0,
            "library_peptides": [5, 2, 1, 7],
        }
    )

    counts = grouping.count_library_peptides_per_group(
        psm_df, annotation_count_df, "maximum_parsimony"
    )

    assert counts.set_index("pg")["library_peptides"].to_dict() == {"A;B": 8, "C": 1}
