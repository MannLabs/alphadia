import numpy as np
import pandas as pd

from alphadia.outputtransform.protein_fdr import (
    MAX_PRECURSOR_QVAL_FOR_PROTEIN_SCORING,
    NO_EVIDENCE_QVAL,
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


def test_protein_q_values_are_the_plain_target_decoy_ratio():
    # given
    rng = np.random.default_rng(RANDOM_STATE)
    psm_df = pd.DataFrame(
        _groups("T", N_TRUE_TARGET_GROUPS, 0, rng, True)
        + _groups("F", N_FALSE_TARGET_GROUPS, 0, rng, False)
        + _groups("D", N_DECOY_GROUPS, 1, rng, False)
    )

    # when
    scored = perform_protein_fdr(psm_df, figure_path=None)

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
    scored = perform_protein_fdr(psm_df, figure_path=None)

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
    scored = perform_protein_fdr(psm_df, figure_path=None)

    # then
    groups = scored.drop_duplicates(["pg", "decoy"])
    accepted = groups[(groups["pg_qval"] <= 0.01) & (groups["decoy"] == 0)]
    assert len(accepted) == N_SMALL_TRUE_TARGET_GROUPS


def test_excluded_groups_get_a_protein_fdr_of_their_own():
    # given: the proteome groups of the first test, plus a class of excluded entries (de novo sequences and their twins)
    # with its own true and false targets and decoys
    rng = np.random.default_rng(RANDOM_STATE)
    proteome = (
        _groups("T", N_TRUE_TARGET_GROUPS, 0, rng, True)
        + _groups("F", N_FALSE_TARGET_GROUPS, 0, rng, False)
        + _groups("D", N_DECOY_GROUPS, 1, rng, False)
    )
    excluded = (
        _groups("ENTRAP_DNV_", 1000, 0, rng, True)
        + _groups("ENTRAP_DNT_", 100, 0, rng, False)
        + _groups("ENTRAP_DNV_D", 100, 1, rng, False)
    )
    alone = perform_protein_fdr(pd.DataFrame(proteome), figure_path=None)

    # when
    scored = perform_protein_fdr(
        pd.DataFrame(proteome + excluded),
        figure_path=None,
        exclude_prefixes=["ENTRAP_DNV", "ENTRAP_DNT"],
    )

    # then: the proteome groups get exactly the q-values they get without the excluded entries
    key = ["pg", "decoy"]
    a = alone.drop_duplicates(key).set_index(key)["pg_qval"]
    b = scored[~scored["pg"].str.startswith("ENTRAP")].drop_duplicates(key).set_index(key)["pg_qval"]
    pd.testing.assert_series_equal(a.sort_index(), b.sort_index())
    # and the excluded class is controlled by its own target-decoy competition
    side = scored[scored["pg"].str.startswith("ENTRAP")].drop_duplicates(key)
    accepted = side[side["pg_qval"] <= FDR_THRESHOLD]
    n_t, n_d = int((accepted["decoy"] == 0).sum()), int((accepted["decoy"] == 1).sum())
    assert n_t > 0 and n_d / n_t <= FDR_THRESHOLD
    assert accepted["pg"].str.startswith("ENTRAP_DNV_").sum() >= 900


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
