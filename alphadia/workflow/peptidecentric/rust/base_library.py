"""Build the search library of the Rust backend, with decoys, from an alphabase base library."""

import numpy as np
import pandas as pd
from alphabase.constants.aa import AA_ASCII_MASS
from alphabase.constants.atom import MASS_H2O, MASS_PROTON
from alphabase.constants.modification import MOD_MASS
from alphabase.peptide.fragment import FRAGMENT_TYPES, parse_charged_frag_type
from alphabase.spectral_library.base import SpecLibBase
from alphadia_search_rs import SpecLibFlat as SpecLibFlatRust
from alphadia_search_rs import decoy_precursors

from alphadia.libtransform.decoy import (
    MAX_SEQUENCE_LENGTH,
    MIN_SEQUENCE_LENGTH,
    decoy_rows,
    sequence_matrix,
)
from alphadia.libtransform.flatten import init_flat_precursor_columns
from alphadia.workflow.peptidecentric.rust.library import (
    RustSpectralLibrary,
    _annotations,
    build_rust_precursor_columns,
)


def can_build_rust_library(library: SpecLibBase) -> bool:
    """Whether alphadia-search-rs can add decoys to `library` and flatten it."""
    precursor_df = library.precursor_df
    return (
        not precursor_df["decoy"].any()
        and "aa_mass_diffs" not in precursor_df.columns
        and precursor_df["nAA"].between(MIN_SEQUENCE_LENGTH, MAX_SEQUENCE_LENGTH).all()
        and all(_is_supported_fragment_type(c) for c in library.fragment_mz_df.columns)
    )


def _is_supported_fragment_type(name: str) -> bool:
    frag_type, _ = parse_charged_frag_type(name)
    return (
        "modloss" not in frag_type
        and frag_type in FRAGMENT_TYPES
        and (frag_type in ("b", "y") or FRAGMENT_TYPES[frag_type].ref_ion in ("b", "y"))
    )


def build_rust_library(
    library: SpecLibBase,
    decoys: pd.DataFrame,
    *,
    decoy_type: str,
    top_k_fragments: int,
    min_fragment_intensity: float,
) -> RustSpectralLibrary:
    """Build the library that `add_decoys`, `FlattenLibrary` and `InitFlatColumns` build with alphabase.

    `can_build_rust_library` must be true for `library`. `decoys` are its decoys of the type `decoy_type`, from
    `make_decoys`.
    """
    target_df = library.precursor_df
    modification, modifications = _modification_patterns(target_df)
    targets = {
        "sequence": sequence_matrix(target_df["sequence"]),
        "nAA": target_df["nAA"].to_numpy(dtype=np.uint8),
        "charge": target_df["charge"].to_numpy(dtype=np.uint8),
        "modification": modification,
        "frag_start_idx": target_df["frag_start_idx"].to_numpy(dtype=np.uint64),
        "frag_stop_idx": target_df["frag_stop_idx"].to_numpy(dtype=np.uint64),
    }
    _, decoy_mz = decoy_precursors(
        targets, modifications, AA_ASCII_MASS, MASS_PROTON, MASS_H2O, decoy_type
    )
    decoys = decoys.assign(precursor_mz=decoy_mz[decoys.index])
    precursor_df, source = _with_decoys(target_df, decoys)

    fragment_mz_df = library.fragment_mz_df
    speclib = SpecLibFlatRust.from_base_library(
        build_rust_precursor_columns(precursor_df),
        source,
        targets,
        modifications,
        _fragment_types(fragment_mz_df.columns),
        np.ascontiguousarray(fragment_mz_df.to_numpy(dtype=np.float32)),
        np.ascontiguousarray(
            library.fragment_intensity_df[fragment_mz_df.columns].to_numpy(
                dtype=np.float32
            )
        ),
        AA_ASCII_MASS,
        MASS_PROTON,
        MASS_H2O,
        decoy_type,
        top_k_fragments,
        min_fragment_intensity,
    )
    return RustSpectralLibrary(speclib, _annotations(precursor_df))


def _with_decoys(
    target_df: pd.DataFrame, decoys: pd.DataFrame
) -> tuple[pd.DataFrame, np.ndarray]:
    """Return the flat precursors in the order of `add_decoys`, and the row of the target of each precursor."""
    target_df = target_df.drop(columns=["frag_start_idx", "frag_stop_idx"])
    precursor_df = pd.concat([target_df, decoy_rows(target_df, decoys)])
    precursor_df = precursor_df.sort_values("elution_group_idx")
    source = precursor_df.index.to_numpy(dtype=np.uint32)
    precursor_df.reset_index(drop=True, inplace=True)
    precursor_df["precursor_idx"] = np.arange(len(precursor_df))
    # placeholders for the schema, alphadia-search-rs computes the fragment rows
    precursor_df[["flat_frag_start_idx", "flat_frag_stop_idx"]] = 0
    init_flat_precursor_columns(precursor_df)
    return precursor_df, source


def _modification_patterns(
    precursor_df: pd.DataFrame,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Return the pattern of each precursor, and the sites and masses of each distinct `mods` and `mod_sites`."""
    groups = precursor_df.groupby(["mods", "mod_sites"], sort=False, dropna=False)
    offsets, sites, masses, mass_sum = [0], [], [], []
    for mods, mod_sites in groups.size().index:
        pattern_masses = [MOD_MASS[m] for m in mods.split(";") if m]
        masses += pattern_masses
        sites += [int(s) for s in mod_sites.split(";") if s]
        offsets.append(len(masses))
        mass_sum.append(np.sum(pattern_masses))
    return groups.ngroup().to_numpy(dtype=np.uint32), {
        "offsets": np.array(offsets, dtype=np.uint64),
        "sites": np.array(sites, dtype=np.int64),
        "masses": np.array(masses, dtype=np.float64),
        "mass_sum": np.array(mass_sum, dtype=np.float64),
    }


def _fragment_types(names: pd.Index) -> dict[str, np.ndarray]:
    """Return the properties of the charged fragment types `names`, one value per type."""
    parsed = [parse_charged_frag_type(name) for name in names]
    types = [FRAGMENT_TYPES[frag_type] for frag_type, _ in parsed]
    is_b_or_y = [frag_type in ("b", "y") for frag_type, _ in parsed]
    return {
        "from_b": np.array(
            [name == "b" or t.ref_ion == "b" for (name, _), t in zip(parsed, types)],
            dtype=np.uint8,
        ),
        "charge": np.array([charge for _, charge in parsed], dtype=np.uint8),
        "delta_mass": np.array(
            [np.nan if by else t.delta_mass for by, t in zip(is_b_or_y, types)],
            dtype=np.float64,
        ),
        "type": np.array([t.series_id for t in types], dtype=np.uint8),
        "loss_type": np.array([t.loss_id for t in types], dtype=np.uint8),
        "direction": np.array([t.direction_id for t in types], dtype=np.int8),
    }
