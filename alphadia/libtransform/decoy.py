import logging

import numpy as np
import pandas as pd
from alphabase.spectral_library.base import SpecLibBase
from alphabase.spectral_library.decoy import decoy_lib_provider

from alphadia.constants.keys import DecoyType
from alphadia.libtransform.base import ProcessingStep

logger = logging.getLogger()


class DecoyGenerator(ProcessingStep):
    def __init__(
        self, decoy_type: str = DecoyType.DIANN, mp_process_num: int = 8
    ) -> None:
        """Generate decoys for the spectral library.
        Expects a `SpecLibBase` object as input and will return a `SpecLibBase` object.

        Parameters
        ----------
        decoy_type : str, optional
            Type of decoys to generate. Currently only `pseudo_reverse` and `diann` are supported. Default is `diann`.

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

        decoy_lib = decoy_lib_provider.get_decoy_lib(self.decoy_type, input.copy())

        decoy_lib.charged_frag_types = input.charged_frag_types
        decoy_lib.decoy_sequence(mp_process_num=self.mp_process_num)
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


class DecoysBeforePrediction(ProcessingStep):
    def __init__(self, decoy_type: str = DecoyType.DIANN_INNER) -> None:
        """Add the decoy precursors to a library that has not been predicted yet.

        `DecoyGenerator` runs after the prediction: a decoy then keeps the fragment intensities, the retention time
        and the isotope pattern that were predicted for its target and only gets its masses recalculated. A false
        target, in contrast, carries a prediction for its own sequence. Decoys made here go through the prediction
        like every target, so the two are treated alike. `DecoyGenerator` later finds the decoys present and does
        nothing.

        Each decoy is in the elution group of its target, so that the target-decoy competition pairs them as before.
        Modifications and their sites stay as they are, as in `DecoyGenerator`.

        Parameters
        ----------
        decoy_type : str, optional
            Type of decoys to generate, see `DecoyGenerator`. Default is `diann_inner`.

        """
        super().__init__()
        if decoy_type not in DecoyType.get_values():
            raise ValueError(
                f"Unknown decoy_type: {decoy_type}. Valid options are {DecoyType.get_values()}"
            )
        self.decoy_type = decoy_type

    def validate(self, input: SpecLibBase) -> bool:
        """Validate the input object. It is expected that the input is a `SpecLibBase` object."""
        return isinstance(input, SpecLibBase)

    def forward(self, input: SpecLibBase) -> SpecLibBase:
        """Append one decoy precursor per target precursor to the precursor table."""
        precursor_df = input.precursor_df.reset_index(drop=True)
        if "decoy" in precursor_df.columns and (precursor_df["decoy"] != 0).any():
            logger.info("Decoys already present, skipping decoy generation")
            return input

        precursor_df["decoy"] = 0
        if "elution_group_idx" not in precursor_df.columns:
            precursor_df["elution_group_idx"] = np.arange(len(precursor_df))

        decoy_generator = decoy_lib_provider.decoy_dict[self.decoy_type]()
        sequences = precursor_df["sequence"].unique()
        decoy_sequence = dict(
            zip(
                sequences,
                (decoy_generator._decoy(sequence) for sequence in sequences),
                strict=True,
            )
        )
        decoy_df = precursor_df.copy()
        decoy_df["sequence"] = decoy_df["sequence"].map(decoy_sequence)
        decoy_df["decoy"] = 1
        # a decoy that is itself a target sequence is not a decoy (as alphabase's `_remove_target_seqs`)
        decoy_df = decoy_df[~decoy_df["sequence"].isin(set(sequences))]

        precursor_df = pd.concat([precursor_df, decoy_df], ignore_index=True)
        # these describe the target sequence and are calculated again in the prediction
        precursor_df = precursor_df.drop(
            columns=[
                column
                for column in (
                    "precursor_mz",
                    "mod_seq_hash",
                    "mod_seq_charge_hash",
                    "precursor_idx",
                )
                if column in precursor_df.columns
            ]
        )
        input._precursor_df = precursor_df
        logger.info(
            f"Added {len(decoy_df):,} decoys ({self.decoy_type}) before the prediction"
        )
        return input
