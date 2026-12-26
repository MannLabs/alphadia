import numpy as np
import pandas as pd
import pytest

from alphadia.fdr.mbr import add_first_search, add_transfer_q_values, filter_transfers


def _write_run(folder, run, psm_df, frag_df=None):
    run_folder = folder / "quant" / run
    run_folder.mkdir(parents=True)
    psm_df.to_parquet(run_folder / "psm.parquet")
    if frag_df is not None:
        frag_df.to_parquet(run_folder / "frag.parquet")


def test_transfer_q_values_use_the_transfers_with_the_same_number_of_runs(tmp_path):
    # Given: elution groups 0 and 1 are identified in run r1, 2 to 4 in one other run and 5 in two other runs
    for run, elution_groups in (("r1", [0, 1]), ("r2", [2, 3, 5]), ("r3", [4, 5])):
        _write_run(tmp_path, run, pd.DataFrame({"elution_group_idx": elution_groups}))
    psm_df = pd.DataFrame(
        {
            "precursor_idx": [10, 11, 12, 13, 14, 15],
            "elution_group_idx": [0, 1, 2, 3, 4, 5],
            "proba": [0.01, 0.02, 0.03, 0.04, 0.05, 0.06],
            "_decoy": [0, 0, 0, 1, 0, 0],
            "qval": [0.0, 0.0, 0.0, 0.25, 0.2, 0.2],
        },
        index=[7, 7, 8, 8, 9, 9],
    )

    # When: the q-values of the transfers are calculated
    result = add_transfer_q_values(psm_df, str(tmp_path), "r1")

    # Then: the first two keep their q-value, the transfers from one run compete with the decoy among them, and the
    # transfer from two runs has no decoy in its class
    np.testing.assert_allclose(result["qval"], [0.0, 0.0, 0.0, 0.5, 0.5, 0.0])


def test_transfer_q_values_of_a_run_without_first_search(tmp_path):
    # Given: a run that failed in the first search
    _write_run(tmp_path, "r2", pd.DataFrame({"elution_group_idx": [0, 1]}))
    psm_df = pd.DataFrame(
        {
            "precursor_idx": [0, 1],
            "elution_group_idx": [0, 1],
            "proba": [0.1, 0.2],
            "_decoy": [1, 0],
            "qval": [0.0, 0.0],
        }
    )

    # When: the q-values of the transfers are calculated
    result = add_transfer_q_values(psm_df, str(tmp_path), "r1")

    # Then: all precursors are transfers and get a new q-value
    np.testing.assert_allclose(result["qval"], [1.0, 1.0])


def _precursors(precursor_idx, elution_group_idx, decoy, sequence, protein):
    n = len(precursor_idx)
    return pd.DataFrame(
        {
            "precursor_idx": np.array(precursor_idx, dtype=np.uint64),
            "elution_group_idx": elution_group_idx,
            "decoy": decoy,
            "channel": [0] * n,
            "sequence": sequence,
            "charge": [2] * n,
            "proteins": protein,
            "genes": protein,
        }
    )


@pytest.fixture
def library_df():
    """MBR library of the elution groups 0 to 2. Its index is signed, as in the library of the Rust backend."""
    return _precursors(
        [0, 1, 2, 3, 4, 5],
        [0, 0, 1, 1, 2, 2],
        [0, 1, 0, 1, 0, 1],
        ["AAK", "ALK", "CCK", "CLK", "DDK", "DLK"],
        ["P1;P2"] * 6,
    ).astype({"precursor_idx": "int64"})


def test_add_first_search_keeps_the_identifications_that_are_not_found_again(
    tmp_path, library_df
):
    # Given: the first search identified the target of elution group 0, the target of 1, and 9, which is not in the MBR
    # library. Its library had other precursor indices. The MBR step found the decoy of 0 and the transfer 2.
    first_psm_df = _precursors(
        [100, 0, 104], [0, 1, 9], [0, 0, 0], ["AAK", "CCK", "EEK"], ["P1", "P1", "P9"]
    )
    first_frag_df = pd.DataFrame(
        {
            "precursor_idx": np.array([100, 0, 0, 104], dtype=np.uint64),
            "intensity": [1.0, 2.0, 3.0, 4.0],
        }
    )
    _write_run(tmp_path, "r1", first_psm_df, first_frag_df)
    psm_df = library_df.iloc[[1, 4]].astype({"precursor_idx": "uint64"})
    frag_df = pd.DataFrame(
        {
            "precursor_idx": np.array([1, 4], dtype=np.uint64),
            "intensity": [10.0, 40.0],
        }
    )

    # When: the first search is added
    new_psm_df, new_frag_df = add_first_search(
        psm_df, frag_df, library_df, str(tmp_path), "r1"
    )

    # Then: only elution group 1 is added, with the index and the protein group of the MBR library
    assert new_psm_df["precursor_idx"].tolist() == [1, 4, 2]
    assert new_psm_df["is_transfer"].tolist() == [False, True, False]
    assert new_psm_df["proteins"].tolist() == ["P1;P2"] * 3
    assert new_frag_df["precursor_idx"].tolist() == [1, 4, 2, 2]
    assert new_frag_df["intensity"].tolist() == [10.0, 40.0, 2.0, 3.0]
    assert new_psm_df["precursor_idx"].dtype == np.uint64
    assert new_frag_df["precursor_idx"].dtype == np.uint64


def test_add_first_search_of_a_run_without_first_search(tmp_path, library_df):
    # Given: a run that failed in the first search
    psm_df = library_df.iloc[[0, 2]]
    frag_df = pd.DataFrame({"precursor_idx": [0, 2]})

    # When: the first search is added
    new_psm_df, new_frag_df = add_first_search(
        psm_df, frag_df, library_df, str(tmp_path), "r1"
    )

    # Then: nothing is added and all precursors are transfers
    assert new_psm_df["is_transfer"].tolist() == [True, True]
    assert new_frag_df is frag_df


def _psms(rows):
    psm_df = pd.DataFrame(
        rows, columns=["run", "pg", "decoy", "precursor_idx", "proba", "is_transfer"]
    )
    return psm_df.assign(sequence=[f"PEPTIDE{i}" for i in psm_df["precursor_idx"]])


def test_filter_transfers_by_the_precursor_q_value_over_the_runs():
    # Given: one protein with a transferred target (1) that is better than the transferred decoy in one of two runs, and
    # one (2) that is worse in its only run; the worst score belongs to an identification of the first search (0)
    psm_df = _psms(
        [
            ("r1", "P1", 0, 0, 0.9, False),
            ("r1", "P1", 0, 1, 0.5, True),
            ("r2", "P1", 0, 1, 0.01, True),
            ("r2", "P1", 0, 2, 0.4, True),
            ("r2", "P1", 1, 3, 0.1, True),
        ]
    )

    # When: the transfers are filtered
    result = filter_transfers(psm_df, 0.01, 0.01)

    # Then: precursor 1 stays in both runs, 2 and the decoy are dropped, and the first search is not touched
    assert list(zip(result["run"], result["precursor_idx"])) == [
        ("r1", 0),
        ("r1", 1),
        ("r2", 1),
    ]


def test_filter_transfers_by_the_protein_groups_of_each_run():
    # Given: only identifications of the first search. P2 has one weak precursor in r1, worse than the decoy group of
    # P1, and two good ones in r2
    psm_df = _psms(
        [
            ("r1", "P1", 0, 0, 0.001, False),
            ("r1", "P2", 0, 1, 0.5, False),
            ("r1", "P1", 1, 2, 0.1, False),
            ("r2", "P2", 0, 1, 0.01, False),
            ("r2", "P2", 0, 3, 0.01, False),
        ]
    )

    # When: the transfers are filtered
    result = filter_transfers(psm_df, 0.01, 0.01)

    # Then: P2 is dropped in r1 only
    assert list(zip(result["run"], result["pg"])) == [
        ("r1", "P1"),
        ("r2", "P2"),
        ("r2", "P2"),
    ]


def test_filter_transfers_scores_a_protein_group_by_its_peptides():
    # Given: in r1, P1 has two peptides and P2 one peptide with two charges, all worse than the only peptide of the decoy
    # group. In r2, the only peptide of the decoy group has an extreme score, P1 has two good peptides.
    psm_df = _psms(
        [
            ("r1", "P1", 0, 0, 0.1, False),
            ("r1", "P1", 0, 1, 0.1, False),
            ("r1", "P2", 0, 2, 0.2, False),
            ("r1", "P2", 0, 3, 0.2, False),
            ("r1", "P3", 1, 4, 0.05, False),
            ("r2", "P1", 0, 0, 1e-10, False),
            ("r2", "P1", 0, 1, 1e-10, False),
            ("r2", "P3", 1, 4, 1e-40, False),
        ]
    ).replace({"sequence": {"PEPTIDE3": "PEPTIDE2"}})

    # When: the transfers are filtered
    result = filter_transfers(psm_df, 0.01, 0.01)

    # Then: the peptides of P1 add up, the charges of P2 do not, and the extreme score is limited
    assert (
        list(zip(result["run"], result["pg"]))
        == [("r1", "P1")] * 2 + [("r2", "P1")] * 2
    )


def test_filter_transfers_by_the_protein_groups_that_a_run_has_only_by_transfer():
    # Given: P2 and P3 are in run r1 only by transfer. In P1, one of the two charges of the only peptide is transferred,
    # in P4 one of the two peptides. r1 has no decoy group, so all its groups pass there. Of the groups of all runs that
    # are only there by transfer, the decoy group P5 is better than P3.
    psm_df = _psms(
        [
            ("r1", "P1", 0, 0, 0.9, False),
            ("r1", "P1", 0, 1, 0.0001, True),
            ("r1", "P2", 0, 2, 0.001, True),
            ("r1", "P3", 0, 3, 0.6, True),
            ("r2", "P4", 0, 5, 0.001, False),
            ("r2", "P4", 0, 6, 0.0001, True),
            ("r2", "P5", 1, 4, 0.02, True),
        ]
    ).replace({"sequence": {"PEPTIDE1": "PEPTIDE0"}})

    # When: the transfers are filtered at a threshold that all transferred precursors pass (1 decoy, 4 targets)
    result = filter_transfers(psm_df, 0.4, 0.4)

    # Then: P3 and P5 are dropped (1 decoy, 2 targets)
    assert result["pg"].tolist() == ["P1", "P1", "P2", "P4", "P4"]


def test_filter_transfers_has_an_own_threshold_for_the_protein_groups_of_a_run():
    # Given: 30 good groups, a decoy group and two weaker groups. The first search identified P31, P32 is a transfer that
    # is worse than the transferred decoy P33
    psm_df = _psms(
        [("r1", f"P{i}", 0, i, 1e-6, False) for i in range(30)]
        + [
            ("r1", "P30", 1, 30, 0.001, False),
            ("r1", "P31", 0, 31, 0.002, False),
            ("r1", "P33", 1, 33, 0.003, True),
            ("r1", "P32", 0, 32, 0.004, True),
        ]
    )

    # When: the groups of the run are filtered at 1 % and at 5 %
    strict = filter_transfers(psm_df, 0.01, 0.01)
    loose = filter_transfers(psm_df, 0.01, 0.05)

    # Then: P31 and the decoy group before it are added, with the q-value in the run
    assert set(loose["pg"]) - set(strict["pg"]) == {"P30", "P31"}
    assert loose.set_index("pg")["pg_run_qval"]["P31"] == pytest.approx(1 / 31)


def test_filter_transfers_without_transfers():
    # Given: one run without transfers and without decoys
    psm_df = _psms([("r1", "P1", 0, 0, 0.001, False)])

    # When / Then: nothing is dropped
    assert len(filter_transfers(psm_df, 0.01, 0.01)) == 1
