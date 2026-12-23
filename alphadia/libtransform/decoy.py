import logging

import numpy as np
import pandas as pd
from alphabase.spectral_library.base import SpecLibBase
from alphadia_search_rs import decoy_rt as decoy_rt_rust
from alphadia_search_rs import decoy_sequences as decoy_sequences_rust

from alphadia.constants.keys import DecoyType
from alphadia.libtransform.base import ProcessingStep

logger = logging.getLogger()

# the columns with the library retention time, of which the search uses the first that a library has
LIBRARY_RT_COLUMNS = ["rt_library", "rt", "rt_norm", "rt_pred", "rt_norm_pred", "irt"]
# prefix of the column of the targets with the retention time of their decoy, see `DecoyRTPrediction`
DECOY_RT_PREFIX = "decoy_rt_"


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


def library_rt_column(precursor_df: pd.DataFrame) -> str:
    """Return the name of the column with the library retention time that the search uses."""
    return next(c for c in LIBRARY_RT_COLUMNS if c in precursor_df.columns)


def pop_decoy_rt(precursor_df: pd.DataFrame, decoy_type: str) -> pd.Series | None:
    """Remove the columns of `DecoyRTPrediction`, and return the one for `decoy_type`, None if there is none."""
    decoy_rt = precursor_df.get(DECOY_RT_PREFIX + decoy_type)
    columns = [c for c in precursor_df.columns if c.startswith(DECOY_RT_PREFIX)]
    precursor_df.drop(columns=columns, inplace=True)
    return decoy_rt


class DecoyRTPrediction(ProcessingStep):
    def __init__(self, decoy_type: str) -> None:
        """Predict the retention time of the decoy of each target, with a model that is fit on the targets.

        The prediction is a column of the targets, because it is saved with the library before the decoys are made. So
        the decoys of the MBR library, which has a part of the targets, have the same retention time as in the first
        search, and the model is fit once. The column has the name of the decoy type, because it is not valid for the
        decoys of another type.

        Parameters
        ----------
        decoy_type : str
            Type of the decoys, a value of `DecoyType`.

        """
        super().__init__()
        self.decoy_type = decoy_type

    def validate(self, input: SpecLibBase) -> bool:
        """Validate the input object. It is expected that the input is a `SpecLibBase` object."""
        return isinstance(input, SpecLibBase)

    def forward(self, input: SpecLibBase) -> SpecLibBase:
        """Add the column to the precursors of `input`."""
        precursor_df = input.precursor_df
        column = DECOY_RT_PREFIX + self.decoy_type
        if precursor_df["decoy"].any() or column in precursor_df.columns:
            return input

        decoys, _ = decoy_sequences(precursor_df["sequence"], self.decoy_type)
        target_rt = precursor_df[library_rt_column(precursor_df)].to_numpy(np.float32)
        mods = precursor_df["mods"].fillna("")
        decoy_rt = decoy_rt_rust(
            sequence_matrix(precursor_df["sequence"]),
            sequence_matrix(pd.Series(decoys)),
            precursor_df["sequence"].str.len().to_numpy(dtype=np.uint8),
            mods.str.count("Oxidation@").to_numpy(dtype=np.uint8),
            mods.str.count("Acetyl@").to_numpy(dtype=np.uint8),
            target_rt,
        )
        precursor_df[column] = decoy_rt
        shift = np.nanmedian(np.abs(decoy_rt - target_rt))
        rt_range = np.nanmax(target_rt) - np.nanmin(target_rt)
        logger.info(
            f"Median distance of the decoys to their target: {shift:.4g} of a library retention time range of "
            f"{rt_range:.4g}"
        )
        return input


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

        decoy_rt = pop_decoy_rt(input._precursor_df, self.decoy_type)

        decoy_values = input.precursor_df["decoy"].unique()
        if len(decoy_values) > 1:
            logger.info("Decoys already present, skipping decoy generation")
            return input

        decoy_lib = input.copy()
        sequences, keep = decoy_sequences(
            decoy_lib.precursor_df["sequence"], self.decoy_type
        )
        decoy_columns = {"sequence": sequences}
        if decoy_rt is not None:
            decoy_columns[library_rt_column(decoy_lib.precursor_df)] = decoy_rt
        decoy_lib._precursor_df = decoy_lib.precursor_df.assign(**decoy_columns)[keep]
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
