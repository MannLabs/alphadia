import os
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import pytest

from alphadia.outputtransform.quantification import FragmentQuantLoader
from alphadia.outputtransform.quantification.quant_builder import get_run_columns

READ_COLUMNS = [
    "precursor_idx",
    "number",
    "type",
    "charge",
    "loss_type",
    "intensity",
    "correlation",
]


@pytest.fixture
def psm_df():
    """PSM DataFrame with precursor information."""
    return pd.DataFrame(
        {
            "precursor_idx": [0, 1, 2],
            "pg": ["PG001", "PG002", "PG003"],
            "mod_seq_hash": [1, 2, 3],
            "mod_seq_charge_hash": [10, 20, 30],
        }
    )


@pytest.fixture
def fragment_df():
    """Fragment DataFrame with all required columns."""
    return pd.DataFrame(
        {
            "precursor_idx": [0, 1, 2],
            "mz": [500.1, 600.2, 700.3],
            "charge": np.array([1, 2, 1], dtype=np.uint8),
            "number": np.array([1, 1, 1], dtype=np.uint8),
            "type": np.array([98, 121, 98], dtype=np.uint8),
            "position": np.array([0, 0, 0], dtype=np.uint8),
            "height": [100.0, 200.0, 300.0],
            "intensity": [110.0, 220.0, 330.0],
            "correlation": [0.8, 0.9, 0.7],
            "loss_type": np.array([1, 1, 1], dtype=np.uint8),
        }
    )


class TestFragmentQuantLoaderAccumulate:
    """Test cases for FragmentQuantLoader.accumulate() method."""

    def test_accumulate_single_run(self, psm_df, fragment_df):
        """Test accumulate with single run."""
        # given
        loader = FragmentQuantLoader(psm_df)
        df_iterable = iter([("run1", fragment_df)])

        # when
        result = loader.accumulate(df_iterable)

        # then
        assert result["intensity"].shape == (3, 6)
        assert list(result["intensity"].columns) == [
            "precursor_idx",
            "ion",
            "run1",
            "pg",
            "mod_seq_hash",
            "mod_seq_charge_hash",
        ]
        assert result["intensity"]["precursor_idx"].dtype == np.uint32
        assert result["intensity"]["precursor_idx"].tolist() == [0, 1, 2]
        assert result["intensity"]["run1"].tolist() == [110.0, 220.0, 330.0]
        assert result["correlation"]["run1"].tolist() == [0.8, 0.9, 0.7]

    def test_accumulate_multiple_runs(self, psm_df, fragment_df):
        """Test accumulate merges multiple runs correctly."""
        # given
        loader = FragmentQuantLoader(psm_df)
        frag_df2 = fragment_df.copy()
        frag_df2["intensity"] = [120.0, 240.0, 360.0]
        frag_df2["correlation"] = [0.75, 0.85, 0.65]
        df_iterable = iter([("run1", fragment_df), ("run2", frag_df2)])

        # when
        result = loader.accumulate(df_iterable)

        # then
        assert "run1" in result["intensity"].columns
        assert "run2" in result["intensity"].columns
        assert result["intensity"].shape[0] == 3

    def test_accumulate_keeps_the_isotope_peaks_of_a_fragment_as_separate_ions(
        self, psm_df, fragment_df
    ):
        # Given: two runs in which the first fragment has its M0 and its M+1 peak
        mplus1_row = fragment_df.iloc[[0]].assign(intensity=55.0, correlation=0.6)
        run_df = pd.concat([fragment_df, mplus1_row], ignore_index=True)
        run_df["isotope"] = np.array([0, 0, 0, 1], dtype=np.uint8)
        run2_df = run_df.copy()
        run2_df["intensity"] = run_df["intensity"] * 2
        loader = FragmentQuantLoader(psm_df)

        # When: the runs are accumulated
        result = loader.accumulate(iter([("run1", run_df), ("run2", run2_df)]))

        # Then: each peak is one ion with its own intensity in each run
        intensity = result["intensity"].sort_values(["precursor_idx", "ion"])
        assert intensity.shape[0] == 4
        assert intensity["ion"].is_unique
        assert intensity["precursor_idx"].tolist() == [0, 0, 1, 2]
        assert intensity["run1"].tolist() == [110.0, 55.0, 220.0, 330.0]
        assert intensity["run2"].tolist() == [220.0, 110.0, 440.0, 660.0]

    def test_accumulate_adds_a_constant_feature_to_every_matrix(
        self, psm_df, fragment_df
    ):
        # Given a constant ion feature and an ion only in run2
        fragment_df["intensity_library"] = [1.0, 0.5, 0.25]
        frag_df2 = fragment_df.copy()
        frag_df2["precursor_idx"] = [0, 1, 1]
        frag_df2["number"] = np.array([1, 1, 2], dtype=np.uint8)
        frag_df2["intensity_library"] = [1.0, 0.5, 0.125]
        loader = FragmentQuantLoader(
            psm_df, constant_feature_columns=["intensity_library"]
        )

        # When
        result = loader.accumulate(iter([("run1", fragment_df), ("run2", frag_df2)]))

        # Then every matrix carries the feature as ion metadata, not as a run
        assert set(result) == {"intensity", "correlation"}
        for df in result.values():
            assert get_run_columns(df) == ["run1", "run2"]
            assert sorted(df["intensity_library"]) == [0.125, 0.25, 0.5, 1.0]

    def test_accumulate_empty_iterator_raises(self, psm_df):
        """Test accumulate raises for an empty iterator."""
        # given
        loader = FragmentQuantLoader(psm_df)
        df_iterable = iter([])

        # when / then
        with pytest.raises(ValueError, match="No fragment data"):
            loader.accumulate(df_iterable)

    def test_accumulate_fills_missing_values(self, psm_df, fragment_df):
        """Test accumulate fills missing values with zeros."""
        # given
        loader = FragmentQuantLoader(psm_df)
        frag_df1 = fragment_df[fragment_df["precursor_idx"] != 2].copy()
        df_iterable = iter([("run1", frag_df1), ("run2", fragment_df)])

        # when
        result = loader.accumulate(df_iterable)

        # then
        assert (
            result["intensity"]
            .loc[result["intensity"]["precursor_idx"] == 2, "run1"]
            .iloc[0]
            == 0.0
        )
        assert (
            result["correlation"]
            .loc[result["correlation"]["precursor_idx"] == 2, "run1"]
            .iloc[0]
            == 0.0
        )

    def test_accumulate_filters_by_psm_precursor_idx(self, psm_df, fragment_df):
        """Test accumulate only includes fragments for precursors in PSM data."""
        # given
        loader = FragmentQuantLoader(psm_df)
        frag_df_extra = pd.concat(
            [
                fragment_df,
                pd.DataFrame(
                    {
                        "precursor_idx": [3, 4],
                        "mz": [800.4, 900.5],
                        "charge": np.array([2, 1], dtype=np.uint8),
                        "number": np.array([1, 1], dtype=np.uint8),
                        "type": np.array([121, 98], dtype=np.uint8),
                        "position": np.array([0, 0], dtype=np.uint8),
                        "height": [400.0, 500.0],
                        "intensity": [440.0, 550.0],
                        "correlation": [0.6, 0.5],
                        "loss_type": np.array([1, 1], dtype=np.uint8),
                    }
                ),
            ]
        )
        df_iterable = iter([("run1", frag_df_extra)])

        # when
        result = loader.accumulate(df_iterable)

        # then
        assert result["intensity"].shape[0] == 3
        assert result["intensity"]["precursor_idx"].max() == 2


class TestFragmentQuantLoaderAccumulateFromFolders:
    """Test cases for FragmentQuantLoader.accumulate_from_folders() method."""

    @patch("pyarrow.parquet.read_schema")
    @patch("os.path.exists")
    @patch("pandas.read_parquet")
    def test_accumulate_from_folders_success(
        self, mock_read_parquet, mock_exists, mock_read_schema, psm_df, fragment_df
    ):
        """Test accumulate_from_folders reads only the needed columns and uses folder basename."""
        # given
        mock_exists.return_value = True
        mock_read_schema.return_value = Mock(names=list(fragment_df.columns))
        mock_read_parquet.return_value = fragment_df[READ_COLUMNS]
        loader = FragmentQuantLoader(psm_df)
        folders = ["/path/to/run1", "/path/to/run2"]

        # when
        result = loader.accumulate_from_folders(folders)

        # then
        assert mock_read_parquet.call_count == 2
        mock_read_parquet.assert_called_with(
            os.path.join("/path/to/run2", "frag.parquet"), columns=READ_COLUMNS
        )
        assert "run1" in result["intensity"].columns
        assert "run2" in result["intensity"].columns
        assert result["intensity"].shape[0] == 3

    @patch("pyarrow.parquet.read_schema")
    @patch("os.path.exists")
    @patch("pandas.read_parquet")
    def test_accumulate_from_folders_reads_the_isotope_column_if_the_file_has_it(
        self, mock_read_parquet, mock_exists, mock_read_schema, psm_df, fragment_df
    ):
        # Given: a fragment file with an isotope column
        fragment_df["isotope"] = np.array([0, 0, 1], dtype=np.uint8)
        mock_exists.return_value = True
        mock_read_schema.return_value = Mock(names=list(fragment_df.columns))
        mock_read_parquet.return_value = fragment_df[[*READ_COLUMNS, "isotope"]]
        loader = FragmentQuantLoader(psm_df)

        # When: the folder is read
        loader.accumulate_from_folders(["/path/to/run1"])

        # Then: the isotope column is read with the other columns
        mock_read_parquet.assert_called_with(
            os.path.join("/path/to/run1", "frag.parquet"),
            columns=[*READ_COLUMNS, "isotope"],
        )

    @patch("os.path.exists")
    def test_accumulate_from_folders_missing_file_raises(self, mock_exists, psm_df):
        """Test accumulate_from_folders raises on a missing file instead of skipping the run."""
        # given
        mock_exists.return_value = False
        loader = FragmentQuantLoader(psm_df)

        # when / then
        with pytest.raises(FileNotFoundError, match="missing_folder"):
            loader.accumulate_from_folders(["missing_folder"])

    @patch("pyarrow.parquet.read_schema")
    @patch("os.path.exists")
    @patch("pandas.read_parquet")
    def test_accumulate_from_folders_read_error_raises(
        self, mock_read_parquet, mock_exists, mock_read_schema, psm_df, fragment_df
    ):
        """Test accumulate_from_folders raises on a read error instead of skipping the run."""
        # given
        mock_exists.return_value = True
        mock_read_schema.return_value = Mock(names=list(fragment_df.columns))
        mock_read_parquet.side_effect = OSError("Read error")
        loader = FragmentQuantLoader(psm_df)

        # when / then
        with pytest.raises(OSError, match="Read error"):
            loader.accumulate_from_folders(["error_folder"])

    @patch("pyarrow.parquet.read_schema")
    @patch("os.path.exists")
    @patch("pandas.read_parquet")
    def test_accumulate_from_folders_missing_column_raises(
        self, mock_read_parquet, mock_exists, mock_read_schema, psm_df
    ):
        """Test accumulate_from_folders raises on a missing column instead of skipping the file."""
        # given
        mock_exists.return_value = True
        mock_read_schema.return_value = Mock(names=["precursor_idx", "intensity"])
        loader = FragmentQuantLoader(psm_df)

        # when / then
        with pytest.raises(ValueError, match="missing required columns"):
            loader.accumulate_from_folders(["some_folder"])
        mock_read_parquet.assert_not_called()
