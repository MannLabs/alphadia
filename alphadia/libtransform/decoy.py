import logging

import numpy as np
import pandas as pd
from alphabase.spectral_library.base import SpecLibBase
from alphadia_search_rs import decoy_sequences as decoy_sequences_rust

from alphadia.constants.keys import DecoyType
from alphadia.libtransform.base import ProcessingStep

logger = logging.getLogger()


def sequence_matrix(sequences: pd.Series) -> np.ndarray:
    """Return the ASCII codes of `sequences`, one row per sequence, padded with zeros."""
    values = sequences.to_numpy().astype("S")
    return values.view(np.uint8).reshape(len(values), values.dtype.itemsize)


def decoy_sequences(
    sequences: pd.Series, decoy_type: str
) -> tuple[np.ndarray, np.ndarray]:
    """Return the decoy of each target sequence, and whether it is kept: a decoy that is a target is removed."""
    matrix = sequence_matrix(sequences)
    decoys, keep = decoy_sequences_rust(
        matrix, sequences.str.len().to_numpy(dtype=np.uint8), decoy_type
    )
    return decoys.view(f"S{matrix.shape[1]}").ravel().astype("U").astype(object), keep


class DecoyGenerator(ProcessingStep):
    def __init__(
        self, decoy_type: str = DecoyType.DIANN, mp_process_num: int = 8
    ) -> None:
        """Generate decoys for the spectral library.
        Expects a `SpecLibBase` object as input and will return a `SpecLibBase` object.

        Parameters
        ----------
        decoy_type : str, optional
            Type of decoys to generate, a value of `DecoyType`. Default is `diann`.

        """
        super().__init__()
        if decoy_type not in DecoyType.get_values():
            raise ValueError(
                f"Unknown decoy_type: {decoy_type}. Valid options are {DecoyType.get_values()}"
            )
        self.decoy_type = decoy_type
        self.mp_process_num = mp_process_num

    def validate(self, input: SpecLibBase) -> bool:
        """Validate the input object. It is expected that the input is a `SpecLibBase` object."""
        return isinstance(input, SpecLibBase)

    def forward(self, input: SpecLibBase) -> SpecLibBase:
        """Generate decoys for the spectral library."""
        if "decoy" not in input.precursor_df.columns:
            input.precursor_df["decoy"] = 0

        decoy_values = input.precursor_df["decoy"].unique()
        if len(decoy_values) > 1:
            logger.info("Decoys already present, skipping decoy generation")
            return input

        decoy_lib = input.copy()
        sequences, keep = decoy_sequences(
            decoy_lib.precursor_df["sequence"], self.decoy_type
        )
        decoy_lib._precursor_df = decoy_lib.precursor_df.assign(sequence=sequences)[
            keep
        ]
        decoy_lib.calc_precursor_mz()
        decoy_lib.remove_unused_fragments()
        decoy_lib.calc_fragment_mz_df()
        decoy_lib._precursor_df["decoy"] = 1

        # keep original precursor_idx and only create new ones for decoys
        start_precursor_idx = input.precursor_df["precursor_idx"].max() + 1
        decoy_lib._precursor_df["precursor_idx"] = np.arange(
            start_precursor_idx, start_precursor_idx + len(decoy_lib.precursor_df)
        )

        input.append(decoy_lib)
        input._precursor_df.sort_values("elution_group_idx", inplace=True)
        input._precursor_df.reset_index(drop=True, inplace=True)
        input.precursor_df["precursor_idx"] = np.arange(len(input.precursor_df))
        input.remove_unused_fragments()

        return input
