"""Quantities of the MBR step for the precursors that the library step identified."""

from pathlib import Path

import pandas as pd

from alphadia.constants.keys import SearchStepFiles

PRECURSOR_KEY = ["sequence", "mods", "mod_sites", "charge"]


def take_first_pass_quantities(
    psm_df: pd.DataFrame,
    frag_df: pd.DataFrame,
    first_pass_psm_df: pd.DataFrame,
    first_pass_frag_df: pd.DataFrame,
) -> pd.DataFrame:
    """Return the fragment quantities of a raw file, with those of the library step for the precursors it identified.

    The MBR step searches the precursors of the library step again and can find an apex next to the first one, which
    makes the quantities less precise. The target precursors that both steps identified in the raw file keep the
    fragment quantities of the library step. The fragment quantities of all other precursors do not change.
    """
    targets = psm_df.loc[psm_df["decoy"] == 0, ["precursor_idx", *PRECURSOR_KEY]]
    first_pass_targets = first_pass_psm_df.loc[
        first_pass_psm_df["decoy"] == 0, ["precursor_idx", *PRECURSOR_KEY]
    ]
    pairs = (
        targets.merge(
            first_pass_targets, on=PRECURSOR_KEY, suffixes=("", "_first_pass")
        )[["precursor_idx", "precursor_idx_first_pass"]]
        .drop_duplicates("precursor_idx")
        .drop_duplicates("precursor_idx_first_pass")
    )
    first_pass_frag = (
        first_pass_frag_df.rename(columns={"precursor_idx": "precursor_idx_first_pass"})
        .merge(pairs, on="precursor_idx_first_pass")
        .drop(columns="precursor_idx_first_pass")[frag_df.columns]
    )
    return pd.concat(
        [
            frag_df[~frag_df["precursor_idx"].isin(pairs["precursor_idx"])],
            first_pass_frag,
        ],
        ignore_index=True,
    )


def take_first_pass_quantities_from(
    first_pass_quant_directory: str,
    raw_name: str,
    psm_df: pd.DataFrame,
    frag_df: pd.DataFrame,
) -> pd.DataFrame:
    """Return the fragment quantities of a raw file, with those of the library step in `first_pass_quant_directory`.

    A raw file without results of the library step keeps its own fragment quantities.
    """
    folder = Path(first_pass_quant_directory) / raw_name
    psm_path = folder / SearchStepFiles.PSM_FILE_NAME
    frag_path = folder / SearchStepFiles.FRAG_FILE_NAME
    if not (psm_path.exists() and frag_path.exists()):
        return frag_df
    return take_first_pass_quantities(
        psm_df,
        frag_df,
        pd.read_parquet(psm_path, columns=["precursor_idx", "decoy", *PRECURSOR_KEY]),
        pd.read_parquet(frag_path),
    )
