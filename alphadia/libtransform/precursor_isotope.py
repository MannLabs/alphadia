"""Isotope distribution of the precursors of a library, with the Rust backend.

alphaBase owns the chemical constants. This module hands them to Rust in the layout that
`PrecursorIsotopes` expects, and writes the result back into the precursor dataframe.
"""

import numpy as np
import pandas as pd
from alphabase.constants.aa import AA_Composition
from alphabase.constants.atom import CHEM_ISOTOPE_DIST, CHEM_MONO_IDX, MAX_ISOTOPE_LEN
from alphabase.constants.modification import MOD_Composition
from alphadia_search_rs import PrecursorIsotopes

#: Largest atom count of an element that gets a pre-built distribution. The values of alphaBase.
MAX_ELEMENT_COUNT = {"C": 2000, "H": 5000, "N": 1000, "O": 1000, "S": 200, "P": 200}

#: Default atom count for an element without an entry in `MAX_ELEMENT_COUNT`.
DEFAULT_MAX_ELEMENT_COUNT = 2

#: Amino acids are indexed by their ASCII code.
NUM_AMINO_ACID_CODES = 128

_MODIFICATION_SEPARATOR = ";"


def _composition_row(composition: dict, element_index: dict[str, int]) -> np.ndarray:
    """The atom counts of one amino acid or modification, as one row of the composition table."""
    row = np.zeros(len(element_index), dtype=np.int32)
    for element, count in composition.items():
        row[element_index[element]] = count
    return row


def _build_isotopes(modification_names: list[str]) -> PrecursorIsotopes:
    """Build the Rust isotope tables for the given modifications."""
    element_index = {element: index for index, element in enumerate(CHEM_ISOTOPE_DIST)}
    num_elements = len(element_index)

    element_distribution = np.zeros((num_elements, MAX_ISOTOPE_LEN), dtype=np.float64)
    element_mono = np.zeros(num_elements, dtype=np.int64)
    max_element_count = np.full(num_elements, DEFAULT_MAX_ELEMENT_COUNT, dtype=np.int64)
    for element, index in element_index.items():
        element_distribution[index] = CHEM_ISOTOPE_DIST[element][:MAX_ISOTOPE_LEN]
        element_mono[index] = CHEM_MONO_IDX[element]
        if element in MAX_ELEMENT_COUNT:
            max_element_count[index] = MAX_ELEMENT_COUNT[element]

    amino_acid_composition = np.zeros(
        (NUM_AMINO_ACID_CODES, num_elements), dtype=np.int32
    )
    for amino_acid, composition in AA_Composition.items():
        code = ord(amino_acid)
        if code < NUM_AMINO_ACID_CODES:
            amino_acid_composition[code] = _composition_row(composition, element_index)

    modification_composition = np.zeros(
        (max(len(modification_names), 1), num_elements), dtype=np.int32
    )
    for index, name in enumerate(modification_names):
        modification_composition[index] = _composition_row(
            MOD_Composition[name], element_index
        )

    return PrecursorIsotopes(
        element_distribution,
        element_mono,
        max_element_count,
        amino_acid_composition,
        modification_composition,
    )


def _flatten_sequences(sequences: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """The amino acid codes of all precursors, and the start of each sequence."""
    lengths = sequences.str.len().to_numpy(dtype=np.int64)
    offsets = np.zeros(len(lengths) + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])
    codes = np.frombuffer("".join(sequences).encode("ascii"), dtype=np.uint8)
    return codes, offsets


def _flatten_modifications(
    modifications: pd.Series,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """The modifications of all precursors as indices into the table of names."""
    split = modifications.fillna("").str.split(_MODIFICATION_SEPARATOR)
    names: dict[str, int] = {}
    indices: list[int] = []
    offsets = np.zeros(len(split) + 1, dtype=np.int64)
    for position, modification_names in enumerate(split):
        for name in modification_names:
            if name:
                indices.append(names.setdefault(name, len(names)))
        offsets[position + 1] = len(indices)
    return (
        np.array(indices, dtype=np.int32),
        offsets,
        list(names),
    )


def calc_precursor_isotope_intensity(
    precursor_df: pd.DataFrame,
    max_isotope: int = 6,
    min_right_most_intensity: float = 0.001,
    normalize: str = "sum",
) -> pd.DataFrame:
    """Add the isotope intensities of each precursor to the dataframe.

    The columns `i_0` to `i_{max_isotope-1}` hold the intensities, and `mono_isotope_idx` holds the position of the
    monoisotopic peak among them. This is the Rust backend of `alphabase.peptide.precursor`.
    """
    codes, sequence_offsets = _flatten_sequences(precursor_df["sequence"])
    modification_indices, modification_offsets, modification_names = (
        _flatten_modifications(precursor_df["mods"])
    )
    isotopes = _build_isotopes(modification_names)
    intensities, mono_isotope_idx = isotopes.calculate(
        codes,
        sequence_offsets,
        modification_indices,
        modification_offsets,
        max_isotope,
        min_right_most_intensity,
        normalize == "sum",
    )
    precursor_df[[f"i_{index}" for index in range(max_isotope)]] = intensities
    precursor_df["mono_isotope_idx"] = mono_isotope_idx
    return precursor_df
