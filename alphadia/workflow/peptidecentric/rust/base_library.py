"""The search library of the Rust backend, built with decoys from an alphabase base library.

`build_rust_library` gives the same library as `DecoyGenerator`, `FlattenLibrary`, `InitFlatColumns` and
`RustSpectralLibrary.from_speclib`. alphadia-search-rs makes the decoys and the flat fragments from the dense
fragment tables of the targets, without the dense tables of the decoys and without the alphabase flat library.
The precursor annotations, for example the sequences, are not held in memory: they are written to a file, and
read from it by the target of each precursor. The sequence of a decoy is made again from that of its target.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from alphabase.constants.aa import AA_ASCII_MASS
from alphabase.constants.atom import MASS_H2O, MASS_PROTON
from alphabase.constants.modification import MOD_MASS, calc_modification_mass_sum
from alphabase.peptide.fragment import FRAGMENT_TYPES, parse_charged_frag_type
from alphabase.spectral_library.base import SpecLibBase
from alphabase.spectral_library.decoy import decoy_lib_provider
from alphadia_search_rs import SpecLibFlat as SpecLibFlatRust
from alphadia_search_rs import decoy_precursors

from alphadia.constants.keys import CalibCols
from alphadia.utils import get_isotope_columns
from alphadia.validation.schemas import precursors_flat_schema
from alphadia.workflow.peptidecentric.rust.library import (
    RUST_PRECURSOR_COLUMNS,
    RustSpectralLibrary,
)

logger = logging.getLogger()

# The decoy types that alphadia-search-rs makes, with the names of `decoy_lib_provider`
SUPPORTED_DECOY_TYPES = ["pseudo_reverse", "diann", "diann_keep_proline", "diann_inner"]

# The shortest sequence that alphadia-search-rs makes a decoy of
MIN_DECOY_LENGTH = 4

# The columns that `InitFlatColumns` renames: the first column of the list that the library has is renamed
INIT_FLAT_PRECURSOR_COLUMNS = {
    CalibCols.MZ_LIBRARY: ["mz_library", "mz", "precursor_mz"],
    CalibCols.RT_LIBRARY: [
        "rt_library",
        "rt",
        "rt_norm",
        "rt_pred",
        "rt_norm_pred",
        "irt",
    ],
    CalibCols.MOBILITY_LIBRARY: ["mobility_library", "mobility", "mobility_pred"],
}

# The column types of `precursors_flat_schema`, which `InitFlatColumns` casts the columns to
_FLAT_SCHEMA_TYPES = {
    prop.name: np.dtype(prop.type) for prop in precursors_flat_schema.schema
}

# The dense fragment rows of the base library, which the flat library does not use
_DENSE_COLUMNS = ["frag_start_idx", "frag_stop_idx"]


# The precursor columns that `build_rust_library` needs. `InitFlatColumns` requires `proteins` and `genes`.
_REQUIRED_COLUMNS = [
    "sequence",
    "mods",
    "mod_sites",
    "charge",
    "nAA",
    "elution_group_idx",
    "channel",
    "proteins",
    "genes",
    *_DENSE_COLUMNS,
]

# The longest sequence that alphadia-search-rs takes, its `nAA` is u8
MAX_SEQUENCE_LENGTH = 255


def unsupported_reason(library: SpecLibBase, decoy_type: str) -> str | None:
    """Return why `build_rust_library` cannot build the library of `library`, or None if it can.

    Each check runs only if the checks before it pass.
    """
    precursor_df = library.precursor_df
    columns = precursor_df.columns

    def missing_columns() -> list[str]:
        return [c for c in _REQUIRED_COLUMNS if c not in columns]

    def has_search_columns() -> bool:
        return all(
            any(c in columns for c in candidates)
            for name, candidates in INIT_FLAT_PRECURSOR_COLUMNS.items()
            if name != CalibCols.MOBILITY_LIBRARY
        )

    def has_fragment_types() -> bool:
        mz_columns = list(library.fragment_mz_df.columns)
        return mz_columns == list(library.fragment_intensity_df.columns) and set(
            mz_columns
        ) == set(library.charged_frag_types)

    def naa() -> np.ndarray:
        return precursor_df["nAA"].to_numpy()

    def rows() -> np.ndarray:
        return (
            precursor_df["frag_stop_idx"].to_numpy()
            - precursor_df["frag_start_idx"].to_numpy()
        )

    checks = [
        (
            lambda: decoy_type in SUPPORTED_DECOY_TYPES,
            f"the decoy type {decoy_type} is not supported",
        ),
        (
            lambda: len(precursor_df) > 0 and len(library.fragment_intensity_df) > 0,
            "the library has no precursors or no fragment intensities",
        ),
        (
            lambda: "decoy" not in columns or (precursor_df["decoy"] == 0).all(),
            "the library has decoys",
        ),
        (
            lambda: not missing_columns(),
            f"the library does not have the columns {missing_columns()}",
        ),
        (
            lambda: "aa_mass_diffs" not in columns,
            "the library has mass differences of modifications",
        ),
        (has_search_columns, "the library has no precursor m/z or RT column"),
        (
            has_fragment_types,
            "the fragment tables do not have the fragment types of the library",
        ),
        (
            lambda: all(
                _fragment_type(name) is not None
                for name in library.fragment_mz_df.columns
            ),
            "a fragment type is not supported",
        ),
        (
            lambda: naa().min() >= MIN_DECOY_LENGTH
            and naa().max() <= MAX_SEQUENCE_LENGTH,
            "a sequence is too short or too long",
        ),
        (
            lambda: np.array_equal(rows(), naa() - 1),
            "a precursor does not have one fragment row per b/y position",
        ),
        (
            lambda: np.array_equal(
                precursor_df["sequence"].str.len().to_numpy(), naa()
            ),
            "a sequence does not have nAA amino acids",
        ),
        (
            lambda: all(
                m in MOD_MASS for m in _modification_names(precursor_df["mods"])
            ),
            "a modification has no mass",
        ),
    ]
    return next((reason for check, reason in checks if not check()), None)


def _modification_names(mods: pd.Series) -> set[str]:
    return {m for value in mods.unique() for m in str(value).split(";") if m}


def _fragment_type(name: str) -> dict | None:
    """Return the values of the charged fragment type `name` for `SpecLibFlatRust.from_base_library`.

    The result is None if alphadia-search-rs does not compute the m/z of the type.
    """
    frag_type, charge = parse_charged_frag_type(name)
    if "modloss" in frag_type or frag_type not in FRAGMENT_TYPES:
        return None
    fragment_type = FRAGMENT_TYPES[frag_type]
    if frag_type in ("b", "y"):
        ref_ion, delta_mass = frag_type, np.nan
    else:
        ref_ion, delta_mass = fragment_type.ref_ion, fragment_type.delta_mass
    if ref_ion not in ("b", "y"):
        return None
    return {
        "from_b": int(ref_ion == "b"),
        "charge": charge,
        "delta_mass": delta_mass,
        "type": fragment_type.series_id,
        "loss_type": fragment_type.loss_id,
        "direction": fragment_type.direction_id,
    }


def _modification_patterns(precursor_df: pd.DataFrame) -> tuple[np.ndarray, dict]:
    """Return the modification pattern of each precursor and the patterns, see `SpecLibFlatRust.from_base_library`.

    A pattern is a distinct pair of `mods` and `mod_sites`. Its modifications are those that alphabase
    `calc_fragment_mz_values_for_same_nAA` adds, and its mass sum is that of `update_precursor_mz`.
    """
    mods_codes, mods_values = pd.factorize(precursor_df["mods"])
    sites_codes, sites_values = pd.factorize(precursor_df["mod_sites"])
    if (mods_codes < 0).any() or (sites_codes < 0).any():
        raise ValueError("A precursor has no modification value")
    pair_codes, pairs = pd.factorize(
        mods_codes.astype(np.int64) * len(sites_values) + sites_codes
    )
    offsets, sites, masses, mass_sum = [0], [], [], []
    for pair in pairs:
        mods = mods_values[pair // len(sites_values)]
        mod_sites = sites_values[pair % len(sites_values)]
        names = [m for m in mods.split(";") if len(m) > 0]
        positions = [int(s) for s in mod_sites.split(";") if len(s) > 0]
        for name, site in zip(names, positions, strict=False):
            sites.append(site)
            masses.append(MOD_MASS[name])
        offsets.append(len(sites))
        mass_sum.append(
            float(calc_modification_mass_sum(mods.split(";"))) if len(mods) > 0 else 0.0
        )
    patterns = {
        "offsets": np.array(offsets, dtype=np.uint64),
        "sites": np.array(sites, dtype=np.int64),
        "masses": np.array(masses, dtype=np.float64),
        "mass_sum": np.array(mass_sum, dtype=np.float64),
    }
    return pair_codes.astype(np.uint32), patterns


def _sequence_matrix(sequences: pd.Series) -> np.ndarray:
    """Return the ASCII codes of `sequences`, one row per sequence, padded with zeros."""
    values = sequences.to_numpy().astype("S")
    return values.view(np.uint8).reshape(len(values), values.dtype.itemsize)


def _first_column(columns: pd.Index, candidates: list[str]) -> str | None:
    return next((c for c in candidates if c in columns), None)


def build_rust_library(
    library: SpecLibBase,
    *,
    decoy_type: str,
    top_k_fragments: int,
    min_fragment_intensity: float,
    annotation_path: str,
) -> RustSpectralLibrary:
    """Build the search library with decoys from the base library `library`, see the module.

    The fragment tables of `library` are removed, to free their memory before the flat fragments are made.
    The precursor annotations are written to `annotation_path`. `unsupported_reason` must return None for
    `library`.
    """
    precursor_df = library.precursor_df
    num_targets = len(precursor_df)
    logger.info(f"Building the search library with {decoy_type} decoys")

    modification, modifications = _modification_patterns(precursor_df)
    targets = {
        "sequence": _sequence_matrix(precursor_df["sequence"]),
        "nAA": precursor_df["nAA"].to_numpy(dtype=np.uint8),
        "charge": precursor_df["charge"].to_numpy(dtype=np.uint8),
        "modification": modification,
    }
    keep, decoy_mz = decoy_precursors(
        targets, modifications, AA_ASCII_MASS, MASS_PROTON, MASS_H2O, decoy_type
    )
    decoy_sources = np.flatnonzero(keep)

    # the order of `DecoyGenerator`: the decoys after the targets, sorted by elution group as pandas sorts
    elution_group_idx = precursor_df["elution_group_idx"].to_numpy(dtype=np.int64)
    sources = np.concatenate([np.arange(num_targets), decoy_sources])
    order = np.argsort(elution_group_idx[sources], kind="quicksort")
    source = sources[order].astype(np.uint32)
    decoy = (order >= num_targets).astype(np.uint8)
    del sources

    # `DecoyGenerator` computes the precursor m/z of the decoys, the targets keep theirs
    precursor_mz = None
    if "precursor_mz" in precursor_df.columns:
        precursor_mz = precursor_df["precursor_mz"].to_numpy(dtype=np.float64)[source]
        precursor_mz[decoy == 1] = decoy_mz[source[decoy == 1]]
    del decoy_mz

    def column(name: str, dtype: type) -> np.ndarray:
        """Return the values of the target column `name` for the precursors.

        A decoy has the value of its target, except for the precursor m/z, which `DecoyGenerator` computes again.
        """
        if name == "precursor_mz":
            return precursor_mz.astype(dtype)
        return precursor_df[name].to_numpy(dtype=dtype)[source]

    columns = precursor_df.columns
    precursors = {
        "precursor_idx": np.arange(len(order), dtype=np.uint64),
        CalibCols.MZ_LIBRARY: column(
            _first_column(columns, INIT_FLAT_PRECURSOR_COLUMNS[CalibCols.MZ_LIBRARY]),
            np.float32,
        ),
        CalibCols.RT_LIBRARY: column(
            _first_column(columns, INIT_FLAT_PRECURSOR_COLUMNS[CalibCols.RT_LIBRARY]),
            np.float32,
        ),
        "nAA": column("nAA", np.uint8),
        "charge": column("charge", np.uint8),
        "decoy": decoy,
        "elution_group_idx": column("elution_group_idx", np.uint64),
        "channel": column("channel", np.int64),
        **{
            f"i_{i}": column(f"i_{i}", np.float32) for i in get_isotope_columns(columns)
        },
    }
    targets["frag_start_idx"] = precursor_df["frag_start_idx"].to_numpy(dtype=np.uint64)
    targets["frag_stop_idx"] = precursor_df["frag_stop_idx"].to_numpy(dtype=np.uint64)
    fragment_types = pd.DataFrame(
        [_fragment_type(name) for name in library.fragment_mz_df.columns]
    )

    annotations = _StoredAnnotations.write(
        precursor_df,
        annotation_path,
        source=source,
        decoy=decoy,
        decoy_precursor_mz=precursor_mz,
        decoy_type=decoy_type,
    )

    # each dense table is copied to rows of fragments, and its column table is freed before the next
    fragment_mz = np.ascontiguousarray(
        library.fragment_mz_df.to_numpy(dtype=np.float32)
    )
    del library._fragment_mz_df  # noqa: SLF001 # alphabase has no method to remove a fragment table
    fragment_intensity = np.ascontiguousarray(
        library.fragment_intensity_df.to_numpy(dtype=np.float32)
    )
    del library._fragment_intensity_df  # noqa: SLF001 # as above

    speclib = SpecLibFlatRust.from_base_library(
        precursors,
        source,
        targets,
        modifications,
        {
            "from_b": fragment_types["from_b"].to_numpy(dtype=np.uint8),
            "charge": fragment_types["charge"].to_numpy(dtype=np.uint8),
            "delta_mass": fragment_types["delta_mass"].to_numpy(dtype=np.float64),
            "type": fragment_types["type"].to_numpy(dtype=np.uint8),
            "loss_type": fragment_types["loss_type"].to_numpy(dtype=np.uint8),
            "direction": fragment_types["direction"].to_numpy(dtype=np.int8),
        },
        fragment_mz,
        fragment_intensity,
        AA_ASCII_MASS.astype(np.float64),
        MASS_PROTON,
        MASS_H2O,
        decoy_type,
        top_k_fragments,
        min_fragment_intensity,
    )
    return RustSpectralLibrary(speclib, annotations)


class _StoredAnnotations:
    """The annotations of the precursors of a library built by `build_rust_library`, read from a file.

    The file holds the annotation columns of the targets of the base library, with the names of the flat
    library. A precursor has the values of its target, except the values that differ for a decoy: its
    sequence is the decoy sequence of its target, and its precursor m/z is that of the decoy. Columns that a
    file cannot hold are kept in memory. The values have the types of the base library.
    """

    def __init__(  # noqa: PLR0913 # the parts of the annotations, see `write`
        self,
        path: str,
        file_columns: list[str],
        memory_columns: dict[str, pd.api.extensions.ExtensionArray],
        dtypes: dict[str, np.dtype],
        source: np.ndarray,
        decoy: np.ndarray,
        decoy_precursor_mz: np.ndarray | None,
        decoy_type: str,
    ) -> None:
        self._path = path
        self._file_columns = file_columns
        self._memory_columns = memory_columns
        self._dtypes = dtypes
        self._source = source
        self._decoy = decoy.astype(bool)
        self._decoy_precursor_mz = decoy_precursor_mz
        self._decoy_type = decoy_type

    @classmethod
    def write(  # noqa: PLR0913 # the precursors of the library and their targets
        cls,
        precursor_df: pd.DataFrame,
        path: str,
        *,
        source: np.ndarray,
        decoy: np.ndarray,
        decoy_precursor_mz: np.ndarray,
        decoy_type: str,
    ) -> "_StoredAnnotations":
        """Write the annotation columns of the targets `precursor_df` to `path`.

        The columns are those of the flat library that `RustSpectralLibrary.from_speclib` keeps as annotations,
        without the dense fragment rows.
        """
        renames = {}
        for name, candidates in INIT_FLAT_PRECURSOR_COLUMNS.items():
            if (first := _first_column(precursor_df.columns, candidates)) is not None:
                renames[first] = name
        file_columns, memory_columns, dtypes = {}, {}, {}
        for column in precursor_df.columns:
            name = renames.get(column, column)
            if (
                name in RUST_PRECURSOR_COLUMNS
                or name in _DENSE_COLUMNS
                or name in (CalibCols.RT_CALIBRATED, CalibCols.MZ_CALIBRATED)
            ):
                continue
            values = precursor_df[column]
            # the types that `InitFlatColumns` gives the columns of the flat library
            if name in _FLAT_SCHEMA_TYPES and values.dtype != _FLAT_SCHEMA_TYPES[name]:
                values = values.astype(_FLAT_SCHEMA_TYPES[name])
            dtypes[name] = values.dtype
            if isinstance(values.dtype, np.dtype) and (
                values.dtype.kind in "iufb"
                or (
                    values.dtype == object
                    and pd.api.types.infer_dtype(values, skipna=False) == "string"
                )
            ):
                file_columns[name] = pa.array(values.to_numpy())
            else:
                memory_columns[name] = values.array.copy()
        if CalibCols.MOBILITY_LIBRARY not in dtypes:
            logger.warning("Library contains no ion mobility annotations")
            mobility_type = _FLAT_SCHEMA_TYPES[CalibCols.MOBILITY_LIBRARY]
            file_columns[CalibCols.MOBILITY_LIBRARY] = pa.array(
                np.zeros(len(precursor_df), dtype=mobility_type)
            )
            dtypes[CalibCols.MOBILITY_LIBRARY] = np.dtype(mobility_type)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table(file_columns), path)
        return cls(
            path,
            list(file_columns),
            memory_columns,
            dtypes,
            source,
            decoy,
            decoy_precursor_mz if "precursor_mz" in dtypes else None,
            decoy_type,
        )

    @property
    def columns(self) -> list[str]:
        """Names of the columns."""
        return list(self._dtypes)

    def values(
        self, precursor_idx: np.ndarray, columns: list[str]
    ) -> dict[str, np.ndarray]:
        """Return the values of `columns` for the precursors `precursor_idx` as numpy arrays.

        A precursor that the library does not have has a missing value, as in `DataFrame.reindex`.
        """
        precursor_idx = np.asarray(precursor_idx, dtype=np.int64)
        valid = (precursor_idx >= 0) & (precursor_idx < len(self._source))
        positions = precursor_idx[valid]
        targets = self._source[positions]
        decoy = self._decoy[positions]
        file_columns = [c for c in columns if c in self._file_columns]
        table = (
            pq.read_table(
                self._path,
                columns=file_columns,
                read_dictionary=[
                    c for c in file_columns if self._dtypes[c].kind == "O"
                ],
            )
            if file_columns
            else None
        )
        indices = pa.array(targets)
        result = {}
        for column in columns:
            if column in self._memory_columns:
                values = pd.Series(
                    self._memory_columns[column].take(targets)
                ).to_numpy()
            else:
                array = table.column(column).take(indices)
                if pa.types.is_dictionary(array.type):
                    array = array.cast(array.type.value_type)
                values = array.to_numpy(zero_copy_only=False)
                if self._dtypes[column].kind == "O":
                    values = np.where(pd.isna(values), np.nan, values).astype(object)
                else:
                    values = values.astype(self._dtypes[column], copy=False)
            if column == "sequence" and decoy.any():
                values = values.copy()
                generator = decoy_lib_provider.decoy_dict[self._decoy_type]()
                values[decoy] = generator(pd.Series(values[decoy])).to_numpy()
            if column == "precursor_mz" and self._decoy_precursor_mz is not None:
                values = values.astype(np.float64)
                values[decoy] = self._decoy_precursor_mz[positions[decoy]]
            if not valid.all():
                values = (
                    pd.Series(values, index=positions).reindex(precursor_idx).to_numpy()
                )
            result[column] = values
        return result
