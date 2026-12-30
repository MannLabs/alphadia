"""Fragment calculation of alphabase, with the Rust backend."""

import numpy as np
import pandas as pd
from alphabase.constants.aa import AA_ASCII_MASS
from alphabase.constants.atom import MASS_H2O, MASS_PROTON
from alphabase.constants.modification import MOD_LOSS_MASS, MOD_MASS, ModificationKeys
from alphabase.peptide.fragment import FRAGMENT_TYPES, parse_charged_frag_type
from alphadia_search_rs import calc_fragment_mz


def calc_fragment_mz_df(
    precursor_df: pd.DataFrame, charged_frag_types: list[str]
) -> pd.DataFrame:
    """Return the dense `fragment_mz_df`, as alphabase `create_fragment_mz_dataframe`, in the order of `precursor_df`."""
    modification, modifications = _modification_patterns(precursor_df)
    sequences = precursor_df["sequence"].to_numpy().astype("S")
    fragment_mz = calc_fragment_mz(
        {
            "sequence": sequences.view(np.uint8).reshape(len(sequences), -1),
            "nAA": precursor_df["nAA"].to_numpy(dtype=np.uint8),
            "charge": precursor_df["charge"].to_numpy(dtype=np.uint8),
            "modification": modification,
        },
        modifications,
        annotate_charged_frag_types(charged_frag_types),
        AA_ASCII_MASS,
        MASS_PROTON,
        MASS_H2O,
    )
    return pd.DataFrame(fragment_mz, columns=charged_frag_types, copy=False)


def flatten_fragments(
    precursor_df: pd.DataFrame, fragment_mz_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return `precursor_df` with its flat fragment indices and the flat `fragment_df`, as alphabase `flatten_fragments`."""
    fragment_mz = fragment_mz_df.to_numpy()
    row_indices, column_indices = np.nonzero(fragment_mz)

    n_rows = precursor_df["nAA"].to_numpy() - 1
    precursor = np.repeat(np.arange(len(precursor_df)), n_rows)[row_indices]
    position = row_indices - (np.cumsum(n_rows) - n_rows)[precursor]

    types = annotate_charged_frag_types(fragment_mz_df.columns)
    fragment_df = pd.DataFrame(
        {
            "mz": fragment_mz[row_indices, column_indices],
            "charge": types["charge"][column_indices],
            "type": types["type"][column_indices],
            "loss_type": types["loss_type"][column_indices],
            "position": position,
            "number": np.where(
                types["direction"][column_indices] > 0,
                position + 1,
                n_rows[precursor] - position,
            ),
        }
    )
    n_fragments = np.bincount(precursor, minlength=len(precursor_df))
    flat_frag_stop_idx = np.cumsum(n_fragments)
    return precursor_df.assign(
        flat_frag_start_idx=flat_frag_stop_idx - n_fragments,
        flat_frag_stop_idx=flat_frag_stop_idx,
    ), fragment_df


def annotate_charged_frag_types(charged_frag_types: list[str]) -> dict[str, np.ndarray]:
    """Return the properties of each charged fragment type."""
    names, charges = zip(
        *(parse_charged_frag_type(name) for name in charged_frag_types), strict=True
    )
    types = [FRAGMENT_TYPES[name] for name in names]
    return {
        "from_b": np.array([t.ref_ion == "b" for t in types], dtype=np.uint8),
        "charge": np.array(charges, dtype=np.uint8),
        "delta_mass": np.array(
            [np.nan if t.name in ("b", "y") else t.delta_mass for t in types],
            dtype=np.float64,
        ),
        "type": np.array([t.series_id for t in types], dtype=np.uint8),
        "loss_type": np.array([t.loss_id for t in types], dtype=np.uint8),
        "direction": np.array([t.direction_id for t in types], dtype=np.int8),
    }


def _modification_patterns(
    precursor_df: pd.DataFrame,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Return the pattern of each precursor, and the distinct patterns of `mods` and `mod_sites`."""
    groups = precursor_df.groupby(["mods", "mod_sites"], sort=False)
    mods, sites, offsets, mass_sum = [], [], [0], []
    for pattern_mods, pattern_sites in groups.size().index:
        names = [m for m in pattern_mods.split(ModificationKeys.SEPARATOR) if m]
        mods += names
        sites += [int(s) for s in pattern_sites.split(ModificationKeys.SEPARATOR) if s]
        offsets.append(len(mods))
        mass_sum.append(sum(MOD_MASS[m] for m in names))
    return groups.ngroup().to_numpy(dtype=np.uint32), {
        "offsets": np.array(offsets, dtype=np.uint64),
        "sites": np.array(sites, dtype=np.int64),
        "masses": np.array([MOD_MASS[m] for m in mods], dtype=np.float64),
        "modloss": np.array([MOD_LOSS_MASS[m] for m in mods], dtype=np.float64),
        "mass_sum": np.array(mass_sum, dtype=np.float64),
    }
