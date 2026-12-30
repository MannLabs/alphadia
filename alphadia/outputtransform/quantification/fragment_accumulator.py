import logging
import os
from collections.abc import Iterator

import pandas as pd
import pyarrow.parquet as pq

from alphadia.constants.keys import QuantificationLevelKey, SearchStepFiles
from alphadia.outputtransform.quantification.quant_builder import (
    DEFAULT_FEATURE_COLUMNS,
    ION_COLUMN,
    ION_HASH_COLUMNS,
    ISOTOPE_COLUMN,
    precursor_idx_from_ion,
    prepare_df,
)

logger = logging.getLogger()


class FragmentQuantLoader:
    """Load and accumulate fragment quantification data from multiple runs.

    This class handles reading fragment files from folders and accumulating
    them into unified intensity and correlation matrices.

    Parameters
    ----------
    psm_df : pd.DataFrame
        PSM dataframe to filter the fragments of each run by precursor_idx
    columns : list[str] | None, default=None
        Columns to extract from fragment data. Defaults to ["intensity", "correlation"]
    constant_feature_columns : list[str] | None, default=None
        Fragment features that are constant across runs, such as the library intensity, which every
        run copies from the same spectral library. They are added as metadata columns of every
        matrix instead of one column per run.
    """

    def __init__(
        self,
        psm_df: pd.DataFrame,
        columns: list[str] | None = None,
        constant_feature_columns: list[str] | None = None,
    ):
        self.psm_df = psm_df
        self.columns = DEFAULT_FEATURE_COLUMNS if columns is None else columns
        self.constant_feature_columns = (
            [] if constant_feature_columns is None else constant_feature_columns
        )
        # the remaining columns of the fragment files are never used downstream,
        # reading them would roughly double the bytes read per file
        self._read_columns = list(
            dict.fromkeys(
                ION_HASH_COLUMNS
                + [ISOTOPE_COLUMN]
                + self.columns
                + self.constant_feature_columns
            )
        )

    def accumulate_from_folders(
        self, folder_list: list[str]
    ) -> dict[str, pd.DataFrame]:
        """Accumulate fragment data from a list of folders.

        Parameters
        ----------
        folder_list : list[str]
            List of folders containing frag.parquet files

        Returns
        -------
        dict[str, pd.DataFrame] | None
            Dictionary with column name as key and dataframe as value, where each dataframe
            has columns: precursor_idx, ion, run1, run2, ..., pg, mod_seq_hash, mod_seq_charge_hash
            and the `constant_feature_columns`

        Raises
        ------
        ValueError
            If the folder list is empty
        FileNotFoundError
            If a folder holds no fragment file
        """
        df_iterable = self._get_frag_df_generator(folder_list)
        return self.accumulate(df_iterable)

    def accumulate(
        self, df_iterable: Iterator[tuple[str, pd.DataFrame]]
    ) -> dict[str, pd.DataFrame]:
        """Accumulate fragment data from an iterator of (run_name, dataframe) tuples.

        Parameters
        ----------
        df_iterable : Iterator[tuple[str, pd.DataFrame]]
            Iterator yielding (run_name, fragment_df) tuples

        Returns
        -------
        dict[str, pd.DataFrame] | None
            Dictionary with column name as key and dataframe as value, where each dataframe
            has columns: precursor_idx, ion, run1, run2, ..., pg, mod_seq_hash, mod_seq_charge_hash
            and the `constant_feature_columns`

        Raises
        ------
        ValueError
            If the iterator is empty
        """
        logger.info("Accumulating fragment data")

        first_run = next(df_iterable, None)
        if first_run is None:
            raise ValueError("No fragment data to accumulate")
        raw_name, run_df = first_run

        run_df = prepare_df(
            run_df,
            self._psms_of_run(raw_name),
            columns=self.columns + self.constant_feature_columns,
        )
        constant_feature_df = run_df[[ION_COLUMN, *self.constant_feature_columns]]

        # the ion hash already encodes the precursor_idx, so it is the only join key
        # needed here; precursor_idx is recovered once all runs are merged
        per_run_feature_dfs = {
            col: run_df[[ION_COLUMN, col]].rename(columns={col: raw_name})
            for col in self.columns
        }

        for raw_name, run_df in df_iterable:
            run_df = prepare_df(
                run_df,
                self._psms_of_run(raw_name),
                columns=self.columns + self.constant_feature_columns,
            )
            # constant features are kept from the first run an ion appears in; only ions unseen
            # so far are appended, so the final merge onto the matrices stays one row per ion
            is_unseen_ion = ~run_df[ION_COLUMN].isin(constant_feature_df[ION_COLUMN])
            constant_feature_df = pd.concat(
                [
                    constant_feature_df,
                    run_df.loc[
                        is_unseen_ion, [ION_COLUMN, *self.constant_feature_columns]
                    ],
                ]
            )

            for col, feature_df in per_run_feature_dfs.items():
                per_run_feature_dfs[col] = feature_df.merge(
                    run_df[[ION_COLUMN, col]].rename(columns={col: raw_name}),
                    on=ION_COLUMN,
                    how="outer",
                )

        precursor_metadata_df = self.psm_df.groupby(
            "precursor_idx", as_index=False
        ).agg(
            {
                QuantificationLevelKey.PROTEIN: "first",
                QuantificationLevelKey.PEPTIDE: "first",
                QuantificationLevelKey.PRECURSOR: "first",
            }
        )

        return {
            col: self._add_precursor_idx(feature_df, precursor_metadata_df).merge(
                constant_feature_df, on=ION_COLUMN, how="left"
            )
            for col, feature_df in per_run_feature_dfs.items()
        }

    def _psms_of_run(self, raw_name: str) -> pd.DataFrame:
        """The precursors of one run. A run can have fragments of a precursor that was only accepted in other runs."""
        return self.psm_df[self.psm_df["run"] == raw_name]

    def _get_frag_df_generator(
        self, folder_list: list[str]
    ) -> Iterator[tuple[str, pd.DataFrame]]:
        """Generate (run_name, fragment_df) tuples from a list of folders.

        Parameters
        ----------
        folder_list : list[str]
            List of folders containing frag.parquet files

        Yields
        ------
        tuple[str, pd.DataFrame]
            Tuple of (run_name, fragment_dataframe)
        """
        for folder in folder_list:
            raw_name = os.path.basename(folder)
            frag_path = os.path.join(folder, SearchStepFiles.FRAG_FILE_NAME)

            # the folder list only holds runs that were searched successfully, so a missing
            # file is an error and skipping the run would silently drop it from the quantities
            if not os.path.exists(frag_path):
                raise FileNotFoundError(f"No fragment file found for {raw_name}")
            self._check_read_columns(frag_path)

            logger.info(f"reading frag file for {raw_name}")
            yield raw_name, pd.read_parquet(frag_path, columns=self._read_columns)

    def _check_read_columns(self, frag_path: str) -> None:
        """Raise if the fragment file does not contain all required columns."""
        missing_columns = set(self._read_columns) - set(pq.read_schema(frag_path).names)
        if missing_columns:
            raise ValueError(
                f"Fragment file {frag_path} is missing required columns: {sorted(missing_columns)}"
            )

    @staticmethod
    def _add_precursor_idx(
        df: pd.DataFrame, precursor_metadata_df: pd.DataFrame
    ) -> pd.DataFrame:
        """Add precursor index and its metadata to fragment data.

        Parameters
        ----------
        df : pd.DataFrame
            Fragment data with ion
        precursor_metadata_df : pd.DataFrame
            Precursor metadata with precursor_idx, pg, mod_seq_hash, mod_seq_charge_hash

        Returns
        -------
        pd.DataFrame
            Fragment data with precursor_idx and precursor metadata columns added
        """
        df.fillna(0, inplace=True)
        df.insert(0, "precursor_idx", precursor_idx_from_ion(df["ion"].values))
        df = df.merge(precursor_metadata_df, on="precursor_idx", how="left")
        return df
