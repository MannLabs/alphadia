import numpy as np
import pandas as pd

from alphadia.fragcomp.q1_distance import compete_for_fragments_by_q1_distance

FRAGMENT_MZ = [200.0, 300.0, 400.0, 500.0]


def _gen_dfs(
    precursor_mz: list[float], rt: list[float], proba: list[float]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Make PSMs that all have the same four fragment m/z, and their fragments."""
    n = len(precursor_mz)
    psm_df = pd.DataFrame(
        {
            "precursor_idx": np.arange(n),
            "rank": np.zeros(n, dtype=np.int64),
            "proba": proba,
            "mz_observed": precursor_mz,
            "rt_observed": rt,
        }
    )
    frag_df = pd.DataFrame(
        {
            "precursor_idx": np.repeat(np.arange(n), len(FRAGMENT_MZ)),
            "rank": 0,
            "mz_observed": np.tile(FRAGMENT_MZ, n),
        }
    )
    return psm_df, frag_df


def test_better_psm_removes_the_psms_close_in_precursor_mz_and_rt():
    """Test that a PSM loses its fragments only to a better PSM within the Q1 distance and the RT tolerance."""
    # Given: the best PSM at 500.0 m/z and 100 s, and four PSMs that share its fragments
    psm_df, frag_df = _gen_dfs(
        precursor_mz=[500.0, 501.0, 498.9, 501.5, 500.5],
        rt=[100.0, 101.0, 99.0, 100.0, 110.0],
        proba=[0.01, 0.2, 0.3, 0.4, 0.5],
    )

    # When: PSMs within 1.2 Th and 3 s compete
    result_df = compete_for_fragments_by_q1_distance(
        psm_df, frag_df, q1_distance=1.2, rt_tol_seconds=3.0, mass_tol_ppm=15.0
    )

    # Then: the PSMs within 1.2 Th and 3 s of the best one are removed (1 and 2). PSM 3 is 1.5 Th from it. Its
    # only neighbour within 1.2 Th and 3 s is PSM 1, which was removed and no longer competes. PSM 4 elutes 10 s later.
    assert result_df["precursor_idx"].tolist() == [0, 3, 4]


def test_psms_without_enough_common_fragments_do_not_compete():
    """Test that two PSMs with fewer than three fragment m/z in common both keep their fragments."""
    # Given: two PSMs at the same precursor m/z and RT that have two of four fragment m/z in common
    psm_df, frag_df = _gen_dfs(
        precursor_mz=[500.0, 500.0], rt=[100.0, 100.0], proba=[0.01, 0.2]
    )
    frag_df.loc[frag_df["precursor_idx"] == 1, "mz_observed"] = [
        200.0,
        300.0,
        410.0,
        510.0,
    ]

    # When: they compete
    result_df = compete_for_fragments_by_q1_distance(
        psm_df, frag_df, q1_distance=1.2, rt_tol_seconds=3.0, mass_tol_ppm=15.0
    )

    # Then: both are kept
    assert result_df["precursor_idx"].tolist() == [0, 1]


def test_fragment_mz_tolerance_decides_what_is_a_common_fragment():
    """Test that fragment m/z further apart than the tolerance are not common fragments."""
    # Given: two PSMs whose fragment m/z differ by 20 ppm
    psm_df, frag_df = _gen_dfs(
        precursor_mz=[500.0, 500.0], rt=[100.0, 100.0], proba=[0.01, 0.2]
    )
    is_second = frag_df["precursor_idx"] == 1
    frag_df.loc[is_second, "mz_observed"] *= 1 + 20e-6

    # When: they compete with a tolerance of 15 ppm and of 25 ppm
    narrow_df = compete_for_fragments_by_q1_distance(
        psm_df, frag_df.copy(), q1_distance=1.2, rt_tol_seconds=3.0, mass_tol_ppm=15.0
    )
    wide_df = compete_for_fragments_by_q1_distance(
        psm_df, frag_df.copy(), q1_distance=1.2, rt_tol_seconds=3.0, mass_tol_ppm=25.0
    )

    # Then: only the wider tolerance removes the worse PSM
    assert narrow_df["precursor_idx"].tolist() == [0, 1]
    assert wide_df["precursor_idx"].tolist() == [0]


def test_row_order_is_preserved_and_input_is_not_modified():
    """Test that the kept PSMs come back in their input order and that the input PSMs are left as they were."""
    # Given: PSMs that are not sorted by precursor m/z or score, far apart in precursor m/z
    psm_df, frag_df = _gen_dfs(
        precursor_mz=[700.0, 400.0, 550.0],
        rt=[100.0, 100.0, 100.0],
        proba=[0.3, 0.1, 0.2],
    )
    columns_before = list(psm_df.columns)

    # When: they compete
    result_df = compete_for_fragments_by_q1_distance(
        psm_df, frag_df, q1_distance=1.2, rt_tol_seconds=3.0, mass_tol_ppm=15.0
    )

    # Then: all are kept, in input order
    assert result_df["precursor_idx"].tolist() == [0, 1, 2]
    assert list(psm_df.columns) == columns_before
