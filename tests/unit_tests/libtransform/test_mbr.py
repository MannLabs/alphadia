from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from alphabase.spectral_library.base import SpecLibBase, hash_precursor_df

from alphadia.libtransform.decoy import DecoyGenerator
from alphadia.libtransform.mbr import IndexBuilder, MbrLibraryBuilder


class TestIndexBuilder:
    """Tests for IndexBuilder class."""

    def test_fallback_and_specific_lookup(self):
        """Test fallback lookup with partial specific overrides."""
        # given
        target_keys = np.array([100, 200, 300, 400])
        target_fallback_keys = np.array([0, 0, 1, 1])
        fallback_lookup_keys = np.array([0, 1])
        specific_lookup_keys = np.array([200, 400])

        fallback_values = np.array([10.0, 20.0])
        specific_values = np.array([100.0, 200.0])

        # when
        index_builder = IndexBuilder(
            target_keys,
            target_fallback_keys,
            fallback_lookup_keys,
            specific_lookup_keys,
        )
        result = index_builder.apply(fallback_values, specific_values)

        # then - targets 100, 300 get fallback; 200, 400 get specific
        np.testing.assert_array_equal(result, [10.0, 100.0, 20.0, 200.0])

    def test_empty_specific_keys(self):
        """Test with no specific keys (all fallback)."""
        # given
        target_keys = np.array([100, 200, 300])
        target_fallback_keys = np.array([0, 1, 2])
        fallback_lookup_keys = np.array([0, 1, 2])

        fallback_values = np.array([10.0, 20.0, 30.0])
        specific_values = np.array([])

        # when
        index_builder = IndexBuilder(
            target_keys, target_fallback_keys, fallback_lookup_keys, np.array([])
        )
        result = index_builder.apply(fallback_values, specific_values)

        # then
        np.testing.assert_array_equal(result, [10.0, 20.0, 30.0])

    def test_unsorted_lookup_keys(self):
        """Test with unsorted fallback lookup keys."""
        # given
        target_keys = np.array([100, 200, 300])
        target_fallback_keys = np.array([2, 0, 1])
        fallback_lookup_keys = np.array([1, 2, 0])

        fallback_values = np.array([10.0, 20.0, 30.0])
        specific_values = np.array([])

        # when
        index_builder = IndexBuilder(
            target_keys, target_fallback_keys, fallback_lookup_keys, np.array([])
        )
        result = index_builder.apply(fallback_values, specific_values)

        # then - target_fallback_keys [2,0,1] map to indices [1,2,0] in fallback_lookup_keys
        np.testing.assert_array_equal(result, [20.0, 30.0, 10.0])

    def test_numeric_and_string_values(self):
        """Test applying indices to both numeric and string arrays."""
        # given
        target_keys = np.array([100, 200, 300, 400])
        target_fallback_keys = np.array([0, 1, 2, 0])
        fallback_lookup_keys = np.array([0, 1, 2])
        specific_lookup_keys = np.array([200, 300])

        # when
        index_builder = IndexBuilder(
            target_keys,
            target_fallback_keys,
            fallback_lookup_keys,
            specific_lookup_keys,
        )

        # then - numeric
        result_num = index_builder.apply(
            np.array([10.0, 20.0, 30.0]),
            np.array([100.0, 200.0]),
        )
        np.testing.assert_array_equal(result_num, [10.0, 100.0, 200.0, 10.0])

        # then - string
        result_str = index_builder.apply(
            np.array(["A", "B", "C"]),
            np.array(["X", "Y"]),
        )
        np.testing.assert_array_equal(result_str, ["A", "X", "Y", "A"])

    def test_no_specific_matches(self):
        """Test when no specific matches exist (all fallback)."""
        # given
        target_keys = np.array([100, 200, 300, 400])
        target_fallback_keys = np.array([0, 1, 0, 1])
        fallback_lookup_keys = np.array([0, 1])
        specific_lookup_keys = np.array([999])

        fallback_values = np.array([10.0, 20.0])
        specific_values = np.array([100.0])

        # when
        index_builder = IndexBuilder(
            target_keys,
            target_fallback_keys,
            fallback_lookup_keys,
            specific_lookup_keys,
        )
        result = index_builder.apply(fallback_values, specific_values)

        # then
        np.testing.assert_array_equal(result, [10.0, 20.0, 10.0, 20.0])


class TestMbrLibraryBuilder:
    """Tests for the MbrLibraryBuilder class."""

    @pytest.fixture
    def base_library(self):
        """Create a minimal base library with 3 elution groups."""
        lib = SpecLibBase()
        lib._precursor_df = pd.DataFrame(
            {
                "sequence": ["PEPTIDER", "PEPTIDEK", "PEPTIDEA"],
                "charge": [2, 2, 2],
                "mods": ["", "", ""],
                "mod_sites": ["", "", ""],
            }
        )
        lib._precursor_df["nAA"] = lib._precursor_df["sequence"].str.len()
        lib.calc_precursor_mz()
        lib.calc_fragment_mz_df()
        lib._precursor_df["elution_group_idx"] = np.arange(len(lib._precursor_df))
        lib._precursor_df["precursor_idx"] = np.arange(len(lib._precursor_df))
        lib._precursor_df["decoy"] = 0
        lib._precursor_df["channel"] = 0
        lib._precursor_df = hash_precursor_df(lib._precursor_df)
        return lib

    @pytest.fixture
    def psm_df(self, base_library):
        """Create PSM dataframe with mixed FDR and identification scenarios."""
        lib_hashes = base_library.precursor_df["mod_seq_charge_hash"].values
        return pd.DataFrame(
            {
                "elution_group_idx": [0, 0, 1, 2],
                "decoy": [0, 1, 0, 0],
                "qval": [0.001, 0.005, 0.002, 0.5],
                "pg_qval": [0.001, 0.001, 0.001, 0.001],
                "run": ["run_a", "run_a", "run_b", "run_b"],
                "rt_observed": [10.0, 11.0, 20.0, 30.0],
                "pg": ["PG_A", "PG_A", "PG_B", "PG_C"],
                "mod_seq_charge_hash": [
                    lib_hashes[0],
                    -1,
                    lib_hashes[1],
                    lib_hashes[2],
                ],
            }
        )

    def test_fdr_filtering_and_decoy_generation(self, base_library, psm_df):
        """Test FDR filtering excludes high qval groups, decoy generation adds decoys."""
        # when - with decoys
        builder = MbrLibraryBuilder(fdr=0.01, keep_decoys=True)
        result = builder(psm_df, base_library)

        # then - check exact elution groups included
        df = result.precursor_df.sort_values(
            ["elution_group_idx", "decoy"]
        ).reset_index(drop=True)
        np.testing.assert_array_equal(df["elution_group_idx"].values, [0, 0, 1, 1])
        np.testing.assert_array_equal(df["decoy"].values, [0, 1, 0, 1])

        # when - without decoys
        builder_no_decoy = MbrLibraryBuilder(fdr=0.01, keep_decoys=False)
        result_no_decoy = builder_no_decoy(psm_df, base_library)

        # then - only targets
        df_no_decoy = result_no_decoy.precursor_df.sort_values(
            "elution_group_idx"
        ).reset_index(drop=True)
        np.testing.assert_array_equal(df_no_decoy["elution_group_idx"].values, [0, 1])
        np.testing.assert_array_equal(df_no_decoy["decoy"].values, [0, 0])

    def test_precursors_carry_the_q_value_of_their_protein_group(
        self, base_library, psm_df
    ):
        """Test each precursor gets the q-value of its own protein group, a decoy that of the decoy group."""
        # given
        psm_df["pg_qval"] = [0.001, 0.004, 0.002, 0.001]

        # when
        result = MbrLibraryBuilder(fdr=0.01, keep_decoys=True)(psm_df, base_library)

        # then: the decoy group of PG_B did not pass
        df = result.precursor_df.sort_values(["elution_group_idx", "decoy"])
        np.testing.assert_array_equal(
            df["pg_qval"].values, [0.001, 0.004, 0.002, np.nan]
        )

    def test_rt_is_the_mean_over_the_runs(self, base_library, psm_df):
        """Test a precursor identified in several runs gets the mean of its observed RTs, not the median."""
        # given: precursor 0 also identified in run_b and run_c
        psm_df = pd.concat(
            [
                psm_df,
                psm_df.iloc[[0, 0]].assign(
                    run=["run_b", "run_c"], rt_observed=[12.0, 20.0]
                ),
            ],
            ignore_index=True,
        )

        # when
        result = MbrLibraryBuilder(fdr=0.01, keep_decoys=False)(psm_df, base_library)

        # then
        df = result.precursor_df.sort_values("elution_group_idx")
        np.testing.assert_allclose(df["rt"].values, [14.0, 20.0])

    def test_decoy_type_is_passed_to_decoy_generator(self, base_library, psm_df):
        """Test that the configured decoy_type is used for MBR decoy generation."""
        # when
        with patch(
            "alphadia.libtransform.mbr.DecoyGenerator", wraps=DecoyGenerator
        ) as mock_decoy_generator:
            result = MbrLibraryBuilder(
                fdr=0.01, keep_decoys=True, decoy_type="pseudo_reverse"
            )(psm_df, base_library)

        # then
        mock_decoy_generator.assert_called_once_with(decoy_type="pseudo_reverse")
        assert result.precursor_df["decoy"].sum() == 2

    def test_rt_and_pg_assignment(self, base_library, psm_df):
        """Test RT and protein group assignment with fallback and specific values."""
        # when
        builder = MbrLibraryBuilder(fdr=0.01, keep_decoys=True)
        result = builder(psm_df, base_library)

        # then - group 0: target=10.0 (specific), decoy=10.5 (fallback median)
        group_0 = result.precursor_df[result.precursor_df["elution_group_idx"] == 0]
        target_0 = group_0[group_0["decoy"] == 0].iloc[0]
        decoy_0 = group_0[group_0["decoy"] == 1].iloc[0]

        assert target_0["rt"] == 10.0
        assert decoy_0["rt"] == 10.5
        assert target_0["genes"] == "PG_A"
        assert target_0["proteins"] == "PG_A"
        assert decoy_0["genes"] == "PG_A"
        assert decoy_0["proteins"] == "PG_A"

        # then - group 1: only target in PSM, both get RT=20.0
        group_1 = result.precursor_df[result.precursor_df["elution_group_idx"] == 1]
        target_1 = group_1[group_1["decoy"] == 0].iloc[0]
        decoy_1 = group_1[group_1["decoy"] == 1].iloc[0]

        assert target_1["rt"] == 20.0
        assert decoy_1["rt"] == 20.0
        assert target_1["genes"] == "PG_B"
        assert decoy_1["genes"] == "PG_B"

    def test_decoy_only_elution_groups(self, base_library):
        """Test elution groups identified only by decoys are handled correctly."""
        # given
        lib_hashes = base_library.precursor_df["mod_seq_charge_hash"].values
        psm_df = pd.DataFrame(
            {
                "elution_group_idx": [0, 1],
                "decoy": [0, 1],
                "qval": [0.001, 0.005],
                "pg_qval": [0.001, 0.001],
                "run": ["run_a", "run_a"],
                "rt_observed": [10.0, 20.0],
                "pg": ["PG_A", "PG_B"],
                "mod_seq_charge_hash": [lib_hashes[0], -1],
            }
        )

        # when - with keep_decoys=True: include decoy-only groups
        builder_keep = MbrLibraryBuilder(fdr=0.01, keep_decoys=True)
        result_keep = builder_keep(psm_df, base_library)

        # then
        df_keep = result_keep.precursor_df.sort_values(
            ["elution_group_idx", "decoy"]
        ).reset_index(drop=True)
        np.testing.assert_array_equal(df_keep["elution_group_idx"].values, [0, 0, 1, 1])
        np.testing.assert_array_equal(df_keep["decoy"].values, [0, 1, 0, 1])
        np.testing.assert_array_equal(df_keep["rt"].values, [10.0, 10.0, 20.0, 20.0])
        np.testing.assert_array_equal(
            df_keep["genes"].values, ["PG_A", "PG_A", "PG_B", "PG_B"]
        )

        # when - with keep_decoys=False: exclude decoy-only groups
        builder_exclude = MbrLibraryBuilder(fdr=0.01, keep_decoys=False)
        result_exclude = builder_exclude(psm_df, base_library)

        # then
        df_exclude = result_exclude.precursor_df.sort_values(
            "elution_group_idx"
        ).reset_index(drop=True)
        np.testing.assert_array_equal(df_exclude["elution_group_idx"].values, [0])
        np.testing.assert_array_equal(df_exclude["decoy"].values, [0])
        assert df_exclude["rt"].values[0] == 10.0
        assert df_exclude["genes"].values[0] == "PG_A"

    def test_protein_groups_above_fdr_are_excluded(self, base_library, psm_df):
        """Test a group whose protein group only passed above the MBR library FDR stays out."""
        # given
        psm_df.loc[psm_df["elution_group_idx"] == 1, "pg_qval"] = 0.05

        # when
        result = MbrLibraryBuilder(fdr=0.01, keep_decoys=False)(psm_df, base_library)

        # then
        np.testing.assert_array_equal(
            result.precursor_df["elution_group_idx"].values, [0]
        )

    def test_decoys_are_moved_by_their_predicted_distance_to_the_target(
        self, base_library, psm_df
    ):
        """Test a decoy that was not identified gets the RT of its target plus its predicted distance to it."""
        # given: 1 unit of the library RT is 100 s, only the target of elution group 1 is identified
        base_library._precursor_df["rt_pred"] = [0.1, 0.2, 0.3]
        base_library._precursor_df["decoy_rt_diann"] = [0.1, 0.15, 0.3]
        psm_df = psm_df[psm_df["decoy"] == 0].assign(qval=0.001)

        # when
        result = MbrLibraryBuilder(fdr=0.01, keep_decoys=True)(psm_df, base_library)

        # then
        df = result.precursor_df.sort_values(["elution_group_idx", "decoy"])
        np.testing.assert_allclose(
            df["rt"].values, [10.0, 10.0, 20.0, 15.0, 30.0, 30.0]
        )
        assert "decoy_rt_diann" not in df.columns

    @pytest.mark.parametrize("keep_decoys", [True, False])
    def test_predicted_decoy_rts_of_another_decoy_type_are_not_used(
        self, base_library, psm_df, keep_decoys
    ):
        """Test the columns of `DecoyRTPrediction` for other decoys change nothing and are removed."""
        # given
        builder = MbrLibraryBuilder(fdr=0.01, keep_decoys=keep_decoys)
        base_library._precursor_df["rt_pred"] = [0.1, 0.2, 0.3]
        expected = builder(psm_df, base_library).precursor_df

        # when
        base_library._precursor_df["decoy_rt_pseudo_reverse"] = [0.5, 0.6, 0.7]
        result = builder(psm_df, base_library).precursor_df

        # then
        pd.testing.assert_frame_equal(result, expected)
