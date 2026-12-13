import numpy as np
import pandas as pd
import pytest

from alphadia.exceptions import TooFewProteinsError
from alphadia.outputtransform.protein_fdr import (
    COVERAGE_WEIGHT,
    MAX_PRECURSOR_QVAL_FOR_PROTEIN_SCORING,
    MIN_COVERAGE,
    NO_EVIDENCE_QVAL,
    _score_protein_groups,
    apply_library_pg_qval,
    perform_protein_fdr,
)

N_TRUE_TARGET_GROUPS = 1800
# the false targets and the decoys are drawn from one distribution, so the decoys stand in for
# them one for one and the target-decoy ratio is a meaningful estimate
N_FALSE_TARGET_GROUPS = 200
N_DECOY_GROUPS = 200
FDR_THRESHOLD = 0.05
RANDOM_STATE = 7  # i know tests with random states are kind of bad, but this should test it nicely nonetheless
# plasma: a few hundred target groups against a few dozen decoy groups
N_SMALL_TRUE_TARGET_GROUPS = 400
N_SMALL_DECOY_GROUPS = 25
CONFIDENT_QVAL = 0.0
WEAK_QVAL = 0.05
N_LIBRARY_PEPTIDES = 10


def _groups(
    prefix: str,
    n: int,
    decoy: int,
    rng: np.random.Generator,
    true_protein: bool,
    qval: float = CONFIDENT_QVAL,
):
    rows = []
    for i in range(n):
        n_precursors = rng.integers(3, 9) if true_protein else rng.integers(1, 3)
        proba = (
            rng.uniform(0.0, 0.05, n_precursors)
            if true_protein
            else rng.uniform(0.2, 1.0, n_precursors)
        )
        for j in range(n_precursors):
            rows.append(
                {
                    "pg": f"{prefix}{i}",
                    "genes": f"{prefix}{i}",
                    "proteins": f"{prefix}{i}",
                    "decoy": decoy,
                    "precursor_idx": len(rows),
                    "sequence": f"{prefix}{i}_{j}",
                    "run": "run_0",
                    "proba": proba[j],
                    "qval": qval,
                }
            )
    return rows


def _library(peptides_per_protein: dict[str, int]) -> pd.DataFrame:
    """Library with the given number of target peptides per protein and one decoy for each of them."""
    rows = [
        {"pg": protein, "sequence": f"{protein}_{i}", "decoy": decoy}
        for protein, n in peptides_per_protein.items()
        for i in range(n)
        for decoy in (0, 1)
    ]
    return pd.DataFrame(rows)


def _library_of(psm_df: pd.DataFrame) -> pd.DataFrame:
    """Library with the same number of peptides for every protein group of `psm_df`."""
    return _library(dict.fromkeys(psm_df["pg"].unique(), N_LIBRARY_PEPTIDES))


def test_protein_q_values_are_the_plain_target_decoy_ratio():
    # given
    rng = np.random.default_rng(RANDOM_STATE)
    psm_df = pd.DataFrame(
        _groups("T", N_TRUE_TARGET_GROUPS, 0, rng, True)
        + _groups("F", N_FALSE_TARGET_GROUPS, 0, rng, False)
        + _groups("D", N_DECOY_GROUPS, 1, rng, False)
    )

    # when
    scored = perform_protein_fdr(psm_df, _library_of(psm_df))

    # then
    groups = scored.drop_duplicates(["pg", "decoy"])
    accepted = groups[groups["pg_qval"] <= FDR_THRESHOLD]
    n_targets = int((accepted["decoy"] == 0).sum())
    n_decoys = int((accepted["decoy"] == 1).sum())

    assert 0 < len(accepted) < len(groups)
    # the q-value of the last accepted group is the decoy-to-target ratio at that cut, so the
    # accepted set can never exceed the threshold
    assert n_decoys / n_targets <= FDR_THRESHOLD
    # and it is the largest such set: one more decoy would push the ratio over the threshold,
    # so the realised ratio sits within one decoy of it. Any factor applied to the q-values after
    # the fact breaks this.
    assert n_decoys / n_targets >= FDR_THRESHOLD - 2 / n_targets


def test_groups_without_a_confident_precursor_are_not_accepted():
    # given
    rng = np.random.default_rng(RANDOM_STATE)
    psm_df = pd.DataFrame(
        _groups("T", N_TRUE_TARGET_GROUPS, 0, rng, True)
        + _groups("W", N_FALSE_TARGET_GROUPS, 0, rng, True, qval=WEAK_QVAL)
        + _groups("D", N_DECOY_GROUPS, 1, rng, False)
    )
    assert WEAK_QVAL > MAX_PRECURSOR_QVAL_FOR_PROTEIN_SCORING

    # when
    scored = perform_protein_fdr(psm_df, _library_of(psm_df))

    # then
    weak = scored[scored["pg"].str.startswith("W")]
    assert (weak["pg_qval"] == NO_EVIDENCE_QVAL).all()
    assert (scored[scored["pg"].str.startswith("T")]["pg_qval"] < FDR_THRESHOLD).all()


def test_few_decoy_groups_still_give_accepted_groups():
    # given
    rng = np.random.default_rng(RANDOM_STATE)
    psm_df = pd.DataFrame(
        _groups("T", N_SMALL_TRUE_TARGET_GROUPS, 0, rng, True)
        + _groups("D", N_SMALL_DECOY_GROUPS, 1, rng, False)
    )

    # when
    scored = perform_protein_fdr(psm_df, _library_of(psm_df))

    # then
    groups = scored.drop_duplicates(["pg", "decoy"])
    accepted = groups[(groups["pg_qval"] <= 0.01) & (groups["decoy"] == 0)]
    assert len(accepted) == N_SMALL_TRUE_TARGET_GROUPS


def test_protein_score_ranks_by_best_precursor_peptide_count_and_coverage():
    """Test equal best precursors are told apart by the peptide count and the coverage of the group."""
    # given: BEST has the best precursor. The other groups share one best precursor: TWO has two peptides, ONE_SMALL
    # and ONE_LARGE have one each, of 2 and of 20 library peptides. The decoy group carries the name of ONE_LARGE,
    # ties with it and sorts before it.
    psm_df = pd.DataFrame(
        {
            "pg": ["BEST", "TWO", "TWO", "ONE_SMALL", "ONE_LARGE", "ONE_LARGE"],
            "decoy": [0, 0, 0, 0, 0, 1],
            "sequence": ["a", "b", "c", "d", "e", "f"],
            "proba": [1e-6, 0.01, 0.5, 0.01, 0.01, 0.01],
            "qval": CONFIDENT_QVAL,
        }
    )
    library_df = _library({"BEST": 2, "TWO": 4, "ONE_SMALL": 2, "ONE_LARGE": 20})

    # when
    scored = perform_protein_fdr(psm_df, library_df)

    # then: TWO and ONE_SMALL both cover half of their protein and TWO has more peptides, ONE_LARGE comes last
    pg_qval = scored[scored["decoy"] == 0].groupby("pg")["pg_qval"].first()
    assert pg_qval["BEST"] == 0.0
    assert pg_qval["TWO"] == 0.0
    assert pg_qval["ONE_SMALL"] == 0.0
    assert pg_qval["ONE_LARGE"] == 1 / 4


def test_protein_score_is_the_documented_formula():
    """Test score = log(best precursor) - log(peptides) - COVERAGE_WEIGHT * log(coverage), lower is better."""
    # given: A has 2 of 8 library peptides, three precursors of two peptides. The group A;B averages the 8 and 4
    # library peptides of A and B. The proteins of the decoy group are not in the library.
    confident = pd.DataFrame(
        {
            "pg": ["A", "A", "A", "A;B", "X"],
            "decoy": [0, 0, 0, 0, 1],
            "sequence": ["a", "a", "b", "c", "d"],
            "proba": [0.02, 0.001, 0.3, 0.05, 0.04],
        }
    )
    library_df = _library({"A": 8, "B": 4})

    # when
    scores = _score_protein_groups(confident, library_df).set_index("pg")["proba"]

    # then
    expected = {
        "A": np.log(0.001) - np.log(2) - COVERAGE_WEIGHT * np.log(2 / 8),
        "A;B": np.log(0.05) - np.log(1) - COVERAGE_WEIGHT * np.log(1 / 6),
        "X": np.log(0.04) - np.log(1) - COVERAGE_WEIGHT * np.log(MIN_COVERAGE),
    }
    for pg, score in expected.items():
        np.testing.assert_allclose(scores[pg], score)


def test_protein_score_counts_shared_library_peptides_for_each_protein():
    # given: one library peptide is shared by A and B, the coverage is clipped to 1
    confident = pd.DataFrame(
        {
            "pg": ["A", "A", "B", "B"],
            "decoy": [0, 0, 0, 1],
            "sequence": ["a", "shared", "shared", "d"],
            "proba": [0.01, 0.01, 0.01, 0.01],
        }
    )
    library_df = pd.DataFrame(
        {
            "pg": ["A", "A;B", "B", "B", "B"],
            "sequence": ["a", "shared", "b1", "b2", "decoy_of_b"],
            "decoy": [0, 0, 0, 0, 1],
        }
    )

    # when
    scores = _score_protein_groups(confident, library_df)

    # then: A has 2 of 2 library peptides, B has 1 of 3 as target and as decoy
    np.testing.assert_allclose(
        scores["proba"],
        [
            np.log(0.01) - np.log(2),
            np.log(0.01) - COVERAGE_WEIGHT * np.log(1 / 3),
            np.log(0.01) - COVERAGE_WEIGHT * np.log(1 / 3),
        ],
    )


def test_protein_fdr_raises_without_decoy_groups():
    # given
    rng = np.random.default_rng(RANDOM_STATE)
    psm_df = pd.DataFrame(_groups("T", 5, 0, rng, True))

    # when / then
    with pytest.raises(TooFewProteinsError):
        perform_protein_fdr(psm_df, _library_of(psm_df))


def test_apply_library_pg_qval():
    """Test target and decoy groups take the library q-value of their own kind, groups not in the library get none."""
    # given
    psm_df = pd.DataFrame(
        {
            "pg": ["A", "A", "B", "C", "A", "C"],
            "decoy": [0, 0, 0, 0, 1, 1],
        }
    )
    # one row per library precursor, so a group can appear more than once; the decoy group carries C's name
    library_pg_qval_df = pd.DataFrame(
        {
            "pg": ["A", "A", "B", "C"],
            "decoy": [0, 0, 0, 1],
            "pg_qval": [0.002, 0.002, 0.003, 0.001],
        }
    )

    # when
    result = apply_library_pg_qval(psm_df, library_pg_qval_df)

    # then: the C target and the A decoy are not in the library, the C decoy is
    np.testing.assert_array_equal(
        result["pg_qval"].values,
        [0.002, 0.002, 0.003, NO_EVIDENCE_QVAL, NO_EVIDENCE_QVAL, 0.001],
    )
