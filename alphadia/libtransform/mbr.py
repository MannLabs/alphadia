import logging
from collections.abc import Callable

import numpy as np
import pandas as pd
from alphabase.spectral_library.base import SpecLibBase, hash_precursor_df

from alphadia.constants.keys import CalibCols, DecoyType
from alphadia.libtransform.base import ProcessingStep
from alphadia.libtransform.decoy import (
    DECOY_RT_PREFIX,
    DecoyGenerator,
    library_rt_column,
    pop_decoy_rt,
)

logger = logging.getLogger()


def _passing_fdr(psm_df: pd.DataFrame, fdr: float) -> pd.DataFrame:
    """Return the PSMs whose precursor and protein group both pass `fdr`."""
    # The precursor table is filtered at the configured fdr.fdr, which entrapment and other diagnostic runs raise
    # above 1 %. Protein groups that only passed at that looser level would enter the MBR library, where the MBR
    # step cannot reject them any more.
    return psm_df[(psm_df["qval"] <= fdr) & (psm_df["pg_qval"] <= fdr)]


# number of points per bin of the map from predicted to observed retention time, and the most bins
_RT_MAP_POINTS_PER_BIN = 20
_RT_MAP_MAX_BINS = 100


def _predicted_to_observed_rt(
    predicted: np.ndarray, observed: np.ndarray
) -> Callable[[np.ndarray], np.ndarray]:
    """Map from the library's predicted retention time to the observed one.

    The medians of both in quantile bins of the predicted retention time, interpolated linearly (and held constant
    beyond the outer bins), so that a nonlinear relation of the two scales is followed; a line fit with fewer than two
    bins.
    """
    n_bins = min(_RT_MAP_MAX_BINS, len(predicted) // _RT_MAP_POINTS_PER_BIN)
    if n_bins < 2:
        slope, intercept = np.polyfit(predicted, observed, 1)
        return lambda x: slope * np.asarray(x) + intercept
    bins = pd.qcut(predicted, n_bins, labels=False, duplicates="drop")
    medians = (
        pd.DataFrame({"bin": bins, "predicted": predicted, "observed": observed})
        .groupby("bin")[["predicted", "observed"]]
        .median()
    )
    return lambda x: np.interp(x, medians["predicted"], medians["observed"])


def _shift_decoys_by_predicted_rt(
    precursor_df: pd.DataFrame, predicted_rt: np.ndarray, identified: np.ndarray
) -> None:
    """Move each decoy that the first search did not identify by its predicted distance to its target.

    Such a decoy has the observed retention time of its elution group, i.e. of its target. At this time, a decoy is
    matched where the signal of its target is, unlike a target that is transferred to a run without it. The predicted
    distance is converted to the observed scale with the identified targets.

    Parameters
    ----------
    precursor_df : pd.DataFrame
        MBR library precursors with the observed `rt`, which is changed in place.
    predicted_rt : np.ndarray
        The library retention time of each precursor.
    identified : np.ndarray
        Whether the first search identified the precursor itself, which then has its own observed retention time.

    """
    is_decoy = precursor_df["decoy"].to_numpy() == 1
    reference = ~is_decoy & identified & np.isfinite(predicted_rt)
    if reference.sum() < 2:  # noqa: PLR2004
        return
    rt = precursor_df["rt"].to_numpy()
    to_observed = _predicted_to_observed_rt(predicted_rt[reference], rt[reference])

    target_predicted_rt = pd.Series(
        predicted_rt[~is_decoy], index=precursor_df["elution_group_idx"][~is_decoy]
    )
    target_predicted_rt = target_predicted_rt.groupby(level=0).mean()
    distance = to_observed(predicted_rt) - to_observed(
        precursor_df["elution_group_idx"].map(target_predicted_rt).to_numpy()
    )
    moved = is_decoy & ~identified & np.isfinite(distance)
    precursor_df.loc[moved, "rt"] = np.clip(
        rt[moved] + distance[moved], rt[reference].min(), rt[reference].max()
    )
    if moved.any():
        logger.info(
            f"Moved {moved.sum():,} decoys of the MBR library by their predicted distance to the target, median "
            f"{np.median(np.abs(distance[moved])):.1f} s"
        )


class IndexBuilder:
    """Build and apply lookup indices with fallback and specific matching.

    This class computes indices that map each target to a value in a lookup table.
    It uses a two-level lookup strategy:
    1. Fallback: Every target gets an index based on its fallback key (elution_group_idx)
    2. Specific: Targets whose primary key (mod_seq_charge_hash) exists in the specific
       lookup table get marked for override

    Both lookups use pandas hash-based indexing for O(n) average case complexity.

    Parameters
    ----------
    target_keys : np.ndarray
        Primary keys for specific lookup (e.g., lib mod_seq_charge_hash).
    target_fallback_keys : np.ndarray
        Fallback keys for each target (e.g., lib elution_group_idx).
    fallback_lookup_keys : np.ndarray
        Keys in fallback lookup table (e.g., PSM elution_group_idx).
    specific_lookup_keys : np.ndarray
        Keys in specific lookup table (e.g., PSM mod_seq_charge_hash).

    """

    def __init__(
        self,
        target_keys: np.ndarray,
        target_fallback_keys: np.ndarray,
        fallback_lookup_keys: np.ndarray,
        specific_lookup_keys: np.ndarray,
    ) -> None:
        fallback_key_to_idx = pd.Series(
            np.arange(len(fallback_lookup_keys)), index=fallback_lookup_keys
        )
        self._fallback_indices = fallback_key_to_idx.reindex(
            target_fallback_keys
        ).values.astype(np.int64)

        if len(specific_lookup_keys) > 0:
            specific_key_to_idx = pd.Series(
                np.arange(len(specific_lookup_keys)), index=specific_lookup_keys
            )
            specific_lookup = specific_key_to_idx.reindex(target_keys)
            self._specific_index_mask = ~pd.isna(specific_lookup.values)
            self._specific_indices = np.where(
                self._specific_index_mask, specific_lookup.values, 0
            ).astype(np.int64)
        else:
            n_targets = len(target_keys)
            self._specific_index_mask = np.zeros(n_targets, dtype=bool)
            self._specific_indices = np.zeros(n_targets, dtype=np.int64)

    def apply(
        self, fallback_values: np.ndarray, specific_values: np.ndarray
    ) -> np.ndarray:
        """Apply precomputed indices to get values.

        Parameters
        ----------
        fallback_values : np.ndarray
            Values from the fallback lookup table.
        specific_values : np.ndarray
            Values from the specific lookup table.

        Returns
        -------
        np.ndarray
            Result array with fallback values, overridden by specific values where available.

        """
        assert len(fallback_values) > self._fallback_indices.max(), (
            f"fallback_values length {len(fallback_values)} must be greater than "
            f"max fallback index {self._fallback_indices.max()}"
        )
        result = fallback_values[self._fallback_indices]
        if self._specific_index_mask.any():
            max_specific_idx = self._specific_indices[self._specific_index_mask].max()
            assert len(specific_values) > max_specific_idx, (
                f"specific_values length {len(specific_values)} must be greater than "
                f"max specific index {max_specific_idx}"
            )
            result[self._specific_index_mask] = specific_values[
                self._specific_indices[self._specific_index_mask]
            ]
        return result


class MbrLibraryBuilder(ProcessingStep):
    def __init__(
        self,
        fdr: float = 0.01,
        keep_decoys: bool = False,
        decoy_type: str = DecoyType.DIANN,
    ) -> None:
        super().__init__()
        self.fdr = fdr
        self.keep_decoys = keep_decoys
        self.decoy_type = decoy_type

    def validate(self, psm_df: pd.DataFrame, base_library: SpecLibBase) -> bool:
        """Validate the input object. It is expected that the input is a `SpecLibFlat` object."""
        return True

    def _assign_rt_and_protein_groups(
        self,
        mbr_speclib: SpecLibBase,
        agg_by_eg: pd.DataFrame,
        agg_by_hash: pd.DataFrame,
    ) -> None:
        """Assign RT and protein groups to MBR library precursors.

        Parameters
        ----------
        mbr_speclib : SpecLibBase
            MBR library to update in-place.
        agg_by_eg : pd.DataFrame
            Aggregated PSM data by elution_group_idx with columns: elution_group_idx, rt, pg.
        agg_by_hash : pd.DataFrame
            Aggregated PSM data by mod_seq_charge_hash with columns: mod_seq_charge_hash, rt, pg.

        """
        index_builder = IndexBuilder(
            target_keys=mbr_speclib._precursor_df["mod_seq_charge_hash"].values,
            target_fallback_keys=mbr_speclib._precursor_df["elution_group_idx"].values,
            fallback_lookup_keys=agg_by_eg["elution_group_idx"].values,
            specific_lookup_keys=agg_by_hash["mod_seq_charge_hash"].values,
        )

        rt_values = index_builder.apply(
            fallback_values=agg_by_eg["rt"].values,
            specific_values=agg_by_hash["rt"].values,
        )
        pg_values = index_builder.apply(
            fallback_values=agg_by_eg["pg"].values,
            specific_values=agg_by_hash["pg"].values,
        )

        mbr_speclib._precursor_df["rt"] = rt_values
        mbr_speclib._precursor_df["genes"] = pg_values
        mbr_speclib._precursor_df["proteins"] = pg_values

    def forward(self, psm_df: pd.DataFrame, base_library: SpecLibBase) -> SpecLibBase:
        """Build MBR library from PSM results and base library.

        Parameters
        ----------
        psm_df : pd.DataFrame
            PSM results with columns: elution_group_idx, decoy, qval, rt_observed,
            pg, mod_seq_charge_hash.
        base_library : SpecLibBase
            Base spectral library containing target precursors.

        Returns
        -------
        SpecLibBase
            MBR library with RT and protein group assignments, and in the column `pg_qval` the q-value each precursor's
            protein group, target or decoy, had in `psm_df` (NaN if it did not pass the FDR threshold).

        Notes
        -----
        MBR library generation procedure:
        1. Filter PSMs by FDR threshold, of the precursor and of its protein group
        2. Get elution groups that passed FDR (targets only, or targets+decoys)
        3. Filter base library to those elution groups
        4. Generate decoys if keep_decoys=True, then rehash so each
           precursor has a unique mod_seq_charge_hash
        5. Assign RT, protein groups and protein group q-values to each precursor

        RT and protein group assignment strategy:
        - If a precursor's mod_seq_charge_hash was identified in PSM, use its specific RT/pg
        - Otherwise, fall back to the mean RT / first pg of its elution group
        - If the library has predicted decoy RTs (`DecoyRTPrediction`), a decoy that falls back is moved by its
          predicted distance to its target

        This ensures identified precursors get their observed values while unidentified
        precursors (e.g., decoys after rehashing) inherit sensible defaults from their
        elution group.

        """
        psm_df = _passing_fdr(psm_df, self.fdr)

        if self.keep_decoys:
            elution_groups = psm_df["elution_group_idx"].unique()
        else:
            elution_groups = psm_df[psm_df["decoy"] == 0]["elution_group_idx"].unique()

        mbr_speclib = base_library.copy()
        mbr_speclib._precursor_df = mbr_speclib._precursor_df[
            mbr_speclib._precursor_df["elution_group_idx"].isin(elution_groups)
        ].copy()
        mbr_speclib.remove_unused_fragments()

        has_decoy_rt = (
            self.keep_decoys
            and DECOY_RT_PREFIX + self.decoy_type in base_library.precursor_df.columns
        )
        if self.keep_decoys:
            decoy_generator = DecoyGenerator(decoy_type=self.decoy_type)
            mbr_speclib = decoy_generator(mbr_speclib)
            # Decoys inherit target hashes from DecoyGenerator, rehash to get unique hashes
            mbr_speclib._precursor_df = hash_precursor_df(mbr_speclib._precursor_df)
        else:
            pop_decoy_rt(mbr_speclib._precursor_df, self.decoy_type)

        # The mean over the runs, not the median: the median of an odd number of runs is the RT of one of them, which
        # that run would find again with no RT error at all.
        agg_by_eg = psm_df.groupby("elution_group_idx", as_index=False).agg(
            rt=pd.NamedAgg(column=CalibCols.RT_OBSERVED, aggfunc="mean"),
            pg=pd.NamedAgg(column="pg", aggfunc="first"),
        )
        agg_by_hash = psm_df.groupby("mod_seq_charge_hash", as_index=False).agg(
            rt=pd.NamedAgg(column=CalibCols.RT_OBSERVED, aggfunc="mean"),
            pg=pd.NamedAgg(column="pg", aggfunc="first"),
        )

        precursor_df = mbr_speclib._precursor_df
        if has_decoy_rt:
            predicted_rt = precursor_df[library_rt_column(precursor_df)].to_numpy(
                dtype=float, copy=True
            )
        self._assign_rt_and_protein_groups(mbr_speclib, agg_by_eg, agg_by_hash)
        if has_decoy_rt:
            identified = precursor_df["mod_seq_charge_hash"].isin(
                agg_by_hash["mod_seq_charge_hash"]
            )
            _shift_decoys_by_predicted_rt(
                precursor_df, predicted_rt, identified.to_numpy()
            )

        # a decoy group carries the protein names of its target group, so the groups are told apart by `decoy`
        pg_qval = psm_df.groupby(["pg", "decoy"])["pg_qval"].max()
        precursor_df["pg_qval"] = pg_qval.reindex(
            pd.MultiIndex.from_arrays([precursor_df["proteins"], precursor_df["decoy"]])
        ).to_numpy()

        return mbr_speclib
