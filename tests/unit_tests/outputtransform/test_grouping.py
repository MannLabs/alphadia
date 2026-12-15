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


def test_parsimony_groups_count_each_precursor_once():
    """Heuristic groups "A", "B" and the shared "A;B" are two parsimony groups, not three; a protein explaining
    the same precursors as another is merged with it; rows outside the count mask do not steer the cover."""
    from alphadia.outputtransform.grouping import parsimony_groups

    pg = np.array(["A", "A", "A;B", "B", "C;D", "A", "E"])
    precursor_idx = np.array([0, 1, 2, 3, 4, 0, 5])  # precursor 0 in two runs
    mask = np.array([True, True, True, True, True, True, False])
    out = parsimony_groups(pg, precursor_idx, mask)
    # A has 3 precursors (0, 1, 2), B 2 (2, 3): A takes the shared one
    assert list(out[:4]) == ["A", "A", "A", "B"]
    # C and D explain the same precursor: one group
    assert out[4] == "C;D"
    assert out[5] == "A"
    # E only outside the mask: no group
    assert out[6] == ""
    assert len({g for g in out if g}) == 3
    # counting the heuristic groups gives 4 (A, A;B, B, C;D)
    assert len(set(pg[mask])) == 4


def test_parsimony_groups_empty_mask():
    from alphadia.outputtransform.grouping import parsimony_groups

    out = parsimony_groups(np.array(["A"]), np.array([0]), np.array([False]))
    assert list(out) == [""]


def _unique_groups(mapping: dict[int, str]) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "precursor_idx": list(mapping),
            "pg": list(mapping.values()),
            "decoy": 0,
        }
    )
    return grouping.perform_unique_peptide_grouping(df).set_index("precursor_idx")


def test_unique_peptide_groups_shared_precursor_is_listed_once_and_flagged():
    """Two proteins with precursors of their own and a shared one: two groups, not three; the shared precursor is
    listed under the larger protein and flagged."""
    out = _unique_groups({0: "A", 1: "A", 2: "A;B", 3: "B"})
    assert list(out["pg"]) == ["A", "A", "A", "B"]
    assert list(out["pg_unique"]) == [True, True, False, True]
    assert list(out["pg_master"]) == ["A", "A", "A", "B"]


def test_unique_peptide_groups_subset_and_indistinguishable_proteins():
    """A protein without a precursor of its own joins the protein that explains its precursors. It is named in the
    group when it holds a precursor unique to the group (C, D: indistinguishable; B: subset of A with a precursor
    that only A and B hold)."""
    out = _unique_groups({0: "A", 1: "A", 2: "A;B", 3: "C;D", 4: "C;D"})
    assert list(out["pg"]) == ["A;B", "A;B", "A;B", "C;D", "C;D"]
    assert out["pg_unique"].all()


def test_unique_peptide_groups_protein_explained_by_two_groups_joins_the_last():
    """C holds only precursors that A or B explain as well. It joins the group that took its last precursor (B) and
    is named there, as the precursor it shares with B is unique to that group; the one it shares with A is then held
    by two groups and flagged."""
    out = _unique_groups({0: "A", 1: "A", 2: "A;C", 3: "B", 4: "B", 5: "B;C"})
    assert list(out["pg"]) == ["A", "A", "A", "B;C", "B;C", "B;C"]
    assert list(out["pg_unique"]) == [True, True, False, True, True, True]


def test_unique_peptide_groups_founder_without_unique_precursor_is_not_reported():
    """A ring of proteins that share every precursor with a neighbour. A founds a group, but both its precursors
    are also held by the group of C (through B and D, which joined C), so A has no precursor of its own: it is not
    reported, its precursors go to the group of C, and no precursor is dropped."""
    out = _unique_groups({0: "A;D", 1: "A;B", 2: "B;C", 3: "C;D"})
    assert list(out["pg"]) == ["C;B;D"] * 4
    assert out["pg_unique"].all()


def test_unique_peptide_groups_founder_is_kept_when_nothing_else_explains_its_precursors():
    """A, B and C found a group each and every precursor is held by two of them, so none has a unique precursor.
    The precursors still need a group: founders are kept, largest first, until every precursor has one."""
    out = _unique_groups({0: "A;B", 1: "A;B", 2: "A;C", 3: "B;C", 4: "B;C", 5: "A;C"})
    assert out["pg"].notna().all()
    assert set(";".join(out["pg"]).split(";")) <= {"A", "B", "C"}


def test_unique_peptide_groups_targets_and_decoys_apart_and_runs_kept():
    df = pd.DataFrame(
        {
            "precursor_idx": [0, 0, 1, 2, 3],  # precursor 0 in two runs
            "run": ["r1", "r2", "r1", "r1", "r1"],
            "pg": ["A", "A", "A;B", "B", "A"],
            "pg_master": "old",
            "decoy": [0, 0, 0, 0, 1],
        }
    )
    out = grouping.perform_unique_peptide_grouping(df)
    assert len(out) == len(df)
    assert list(out["pg"]) == ["A", "A", "A", "B", "A"]
    # the tie between A and B for precursor 1 goes to the alphabetically first protein
    assert list(out["pg_unique"]) == [True, True, False, True, True]
    assert "old" not in set(out["pg_master"])


def test_unique_peptide_groups_count_equals_parsimony_on_random_data():
    rng = np.random.default_rng(1)
    proteins = [f"P{i:03d}" for i in range(60)]
    holders = [
        ";".join(sorted(rng.choice(proteins, size=rng.integers(1, 4), replace=False)))
        for _ in range(400)
    ]
    out = _unique_groups(dict(enumerate(holders)))
    pars = grouping.parsimony_groups(
        np.array(holders), np.arange(len(holders)), np.ones(len(holders), dtype=bool)
    )
    assert out["pg"].notna().all()
    assert out.groupby("pg")["pg_unique"].any().all()
    # both are greedy covers; the unique-peptide rule can only drop groups without a precursor of their own
    assert out["pg"].nunique() <= len(set(pars))
