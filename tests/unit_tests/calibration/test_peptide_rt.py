"""Unit tests for the RT model of the peptides of a run."""

import numpy as np
import pandas as pd

from alphadia.calibration.peptide_rt import MIN_CONFIDENT_PEPTIDES, expected_rt

RESIDUES = list("ACDEFGHIKLMNPQRSTVWY")
N_PEPTIDES = 3000
GRADIENT_SECONDS = 1000.0
SECONDS_PER_TRYPTOPHAN = 40.0


def _peptides(
    n: int = N_PEPTIDES,
) -> tuple[pd.Series, pd.Series, np.ndarray, np.ndarray]:
    """Random peptides whose true RT is the library RT plus a shift per tryptophan, which the library misses."""
    rng = np.random.default_rng(1)
    sequence = pd.Series(
        ["".join(rng.choice(RESIDUES, rng.integers(7, 20))) + "K" for _ in range(n)]
    )
    mods = pd.Series([""] * n)
    library_rt = rng.uniform(0, 1, n)
    true_rt = (
        library_rt * GRADIENT_SECONDS
        + SECONDS_PER_TRYPTOPHAN * sequence.str.count("W").to_numpy()
    )
    return sequence, mods, library_rt, true_rt


def test_expected_rt_learns_what_the_library_misses():
    # Given: peptides whose RT shifts with their tryptophans, observed for the first half
    sequence, mods, library_rt, true_rt = _peptides()
    observed_rt = np.where(np.arange(N_PEPTIDES) < N_PEPTIDES // 2, true_rt, np.nan)

    # When: the RT of all peptides is expected from the observed ones
    expected = expected_rt(sequence, mods, library_rt, observed_rt)

    # Then: the RT of the peptides never observed is close to the truth, closer than the library alone gets
    unseen = slice(N_PEPTIDES // 2, None)
    error = np.abs(expected[unseen] - true_rt[unseen])
    library_error = np.abs(library_rt[unseen] * GRADIENT_SECONDS - true_rt[unseen])
    assert np.median(error) < SECONDS_PER_TRYPTOPHAN / 4
    assert error.mean() < library_error.mean() / 2


def test_expected_rt_of_a_peptide_does_not_use_its_own_observation():
    # Given: peptides observed at their true RT, except one observed far off
    sequence, mods, library_rt, true_rt = _peptides()
    observed_rt = true_rt.copy()
    observed_rt[0] += GRADIENT_SECONDS / 2

    # When: the RT is expected
    expected = expected_rt(sequence, mods, library_rt, observed_rt)

    # Then: the peptide observed off is expected near its true RT
    assert abs(expected[0] - true_rt[0]) < SECONDS_PER_TRYPTOPHAN


def test_expected_rt_needs_enough_confident_peptides():
    # Given: fewer observed peptides than the model needs
    sequence, mods, library_rt, true_rt = _peptides()
    observed_rt = np.where(
        np.arange(N_PEPTIDES) < MIN_CONFIDENT_PEPTIDES - 1, true_rt, np.nan
    )

    # When: the RT is expected
    expected = expected_rt(sequence, mods, library_rt, observed_rt)

    # Then: there is no model
    assert expected is None
