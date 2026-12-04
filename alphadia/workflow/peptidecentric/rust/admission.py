"""Which of the selected candidates of the main search are scored."""

import numpy as np
import pandas as pd
from alphadia_search_rs import CandidateCollection
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from alphadia.constants.settings import CandidateAdmission
from alphadia.reporting.reporting import Pipeline
from alphadia.workflow.peptidecentric.rust.library import RustSpectralLibrary


def evidence_weight(
    evidence: np.ndarray,
    is_decoy: np.ndarray,
    is_identified: np.ndarray,
    elution_group_idx: np.ndarray,
) -> np.ndarray:
    """Return for each candidate the weight of its evidence for an identifiable precursor against a decoy.

    A logistic regression separates the candidates of the identified precursors (`is_identified`) from decoy
    candidates, both classes weighted equally. Its log odds rank the candidates by how typical their evidence is of an
    identified precursor and not of a decoy. Only the order is used: the scale depends on the fit.
    Each candidate is scored by a regression fitted without its elution group, which holds its decoy or target.
    """
    decoy_rows = np.flatnonzero(is_decoy)
    stride = max(1, -(-len(decoy_rows) // CandidateAdmission.MAX_DECOYS))
    is_reference = is_identified.copy()
    is_reference[decoy_rows[::stride]] = True
    fold = elution_group_idx % CandidateAdmission.FOLDS
    weight = np.empty(len(evidence))
    for held_out in range(CandidateAdmission.FOLDS):
        is_fitted = is_reference & (fold != held_out)
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                class_weight="balanced", max_iter=CandidateAdmission.MAX_ITERATIONS
            ),
        )
        model.fit(evidence[is_fitted], is_identified[is_fitted])
        weight[fold == held_out] = model.decision_function(evidence[fold == held_out])
    return weight


def admit_candidates(
    candidates: CandidateCollection,
    spectral_library: RustSpectralLibrary,
    score_cutoff: float,
    identified_precursor_idx: np.ndarray | None,
    reporter: Pipeline,
) -> CandidateCollection:
    """Keep as many candidates as have a score above `score_cutoff`, chosen by `evidence_weight`.

    The score cutoff says how many candidates are kept; which ones is decided by their evidence weight, not by their
    selection score. The best candidate by selection score of each precursor in `identified_precursor_idx` is an
    example of an identifiable candidate. With fewer than `CandidateAdmission.MIN_IDENTIFICATIONS` examples the
    candidates above the score cutoff are kept.

    Parameters
    ----------
    candidates : CandidateCollection
        All selected candidates, without a score cutoff
    spectral_library : RustSpectralLibrary
        Library of the candidates
    score_cutoff : float
        Minimum selection score of the calibration
    identified_precursor_idx : np.ndarray | None
        Precursors identified in the calibration
    reporter : Pipeline
        Reporter for logging
    """
    precursor_idx, rank, score, *_ = candidates.to_arrays()
    num_kept = int((score > score_cutoff).sum())
    is_identified = np.zeros(len(score), dtype=bool)
    if identified_precursor_idx is not None:
        best_score = pd.Series(score).groupby(precursor_idx).transform("max")
        is_identified = (score == best_score.to_numpy()) & np.isin(
            precursor_idx, identified_precursor_idx
        )

    if is_identified.sum() < CandidateAdmission.MIN_IDENTIFICATIONS:
        is_kept = score > score_cutoff
        reporter.log_string(
            f"Kept the {num_kept:,} of {len(score):,} candidates with a score above {score_cutoff}"
        )
    else:
        library = spectral_library.get_precursor_df(
            np.unique(precursor_idx), columns=["decoy", "elution_group_idx"]
        ).set_index("precursor_idx")
        is_decoy = library["decoy"].reindex(precursor_idx).to_numpy() == 1
        evidence = np.column_stack(
            [score, *candidates.selection_evidence_arrays().values()]
        ).astype(np.float64)
        weight = evidence_weight(
            evidence,
            is_decoy,
            is_identified,
            library["elution_group_idx"].reindex(precursor_idx).to_numpy(),
        )
        is_kept = np.zeros(len(score), dtype=bool)
        is_kept[np.argsort(weight)[len(score) - num_kept :]] = True
        reporter.log_string(
            f"Kept {num_kept:,} of {len(score):,} candidates: as many as have a score above {score_cutoff}, those "
            f"with the highest evidence weight ({int(is_identified.sum()):,} identified precursors as examples; "
            f"kept {is_kept[is_decoy].mean():.4f} of the decoy and {is_kept[is_identified].mean():.4f} of the "
            f"example candidates)"
        )
    return candidates.select(
        precursor_idx[is_kept].astype(np.uint64), rank[is_kept].astype(np.uint64)
    )
