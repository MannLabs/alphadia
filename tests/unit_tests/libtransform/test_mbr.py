import numpy as np
import pandas as pd
import pytest
from alphabase.spectral_library.base import SpecLibBase, hash_precursor_df

from alphadia.constants.keys import DecoyType
from alphadia.libtransform.decoy import add_decoys, make_decoys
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
        lib._precursor_df["rt_pred"] = [0.1, 0.2, 0.3]
        lib._precursor_df = hash_precursor_df(lib._precursor_df)
        return lib

    @pytest.fixture
    def decoys(self, base_library):
        """The decoys that the first search added to the base library."""
        return make_decoys(base_library.precursor_df, "diann")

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

    def test_fdr_filtering_and_decoy_generation(self, base_library, decoys, psm_df):
        """Test FDR filtering excludes high qval groups, decoy generation adds decoys."""
        # when - with decoys
        builder = MbrLibraryBuilder(fdr=0.01, keep_decoys=True)
        result = builder(psm_df, base_library, decoys)

        # then - check exact elution groups included
        df = result.precursor_df.sort_values(
            ["elution_group_idx", "decoy"]
        ).reset_index(drop=True)
        np.testing.assert_array_equal(df["elution_group_idx"].values, [0, 0, 1, 1])
        np.testing.assert_array_equal(df["decoy"].values, [0, 1, 0, 1])

        # when - without decoys
        builder_no_decoy = MbrLibraryBuilder(fdr=0.01, keep_decoys=False)
        result_no_decoy = builder_no_decoy(psm_df, base_library, decoys)

        # then - only targets
        df_no_decoy = result_no_decoy.precursor_df.sort_values(
            "elution_group_idx"
        ).reset_index(drop=True)
        np.testing.assert_array_equal(df_no_decoy["elution_group_idx"].values, [0, 1])
        np.testing.assert_array_equal(df_no_decoy["decoy"].values, [0, 0])

    def test_precursors_carry_the_q_value_of_their_protein_group(
        self, base_library, decoys, psm_df
    ):
        """Test each precursor gets the q-value of its own protein group, a decoy that of the decoy group."""
        # given
        psm_df["pg_qval"] = [0.001, 0.004, 0.002, 0.001]

        # when
        result = MbrLibraryBuilder(fdr=0.01, keep_decoys=True)(
            psm_df, base_library, decoys
        )

        # then: the decoy group of PG_B did not pass
        df = result.precursor_df.sort_values(["elution_group_idx", "decoy"])
        np.testing.assert_array_equal(
            df["pg_qval"].values, [0.001, 0.004, 0.002, np.nan]
        )

    def test_rt_is_the_mean_over_the_runs(self, base_library, decoys, psm_df):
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
        result = MbrLibraryBuilder(fdr=0.01, keep_decoys=False)(
            psm_df, base_library, decoys
        )

        # then
        df = result.precursor_df.sort_values("elution_group_idx")
        np.testing.assert_allclose(df["rt"].values, [14.0, 20.0])

    def test_rt_and_pg_assignment(self, base_library, decoys, psm_df):
        """Test RT and protein group assignment with fallback and specific values."""
        # when
        builder = MbrLibraryBuilder(fdr=0.01, keep_decoys=True)
        result = builder(psm_df, base_library, decoys)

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

    def test_decoy_only_elution_groups(self, base_library, decoys):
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
        result_keep = builder_keep(psm_df, base_library, decoys)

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
        result_exclude = builder_exclude(psm_df, base_library, decoys)

        # then
        df_exclude = result_exclude.precursor_df.sort_values(
            "elution_group_idx"
        ).reset_index(drop=True)
        np.testing.assert_array_equal(df_exclude["elution_group_idx"].values, [0])
        np.testing.assert_array_equal(df_exclude["decoy"].values, [0])
        assert df_exclude["rt"].values[0] == 10.0
        assert df_exclude["genes"].values[0] == "PG_A"

    def test_protein_groups_above_fdr_are_excluded(self, base_library, decoys, psm_df):
        """Test a group whose protein group only passed above the MBR library FDR stays out."""
        # given
        psm_df.loc[psm_df["elution_group_idx"] == 1, "pg_qval"] = 0.05

        # when
        result = MbrLibraryBuilder(fdr=0.01, keep_decoys=False)(
            psm_df, base_library, decoys
        )

        # then
        np.testing.assert_array_equal(
            result.precursor_df["elution_group_idx"].values, [0]
        )

    def test_decoys_are_moved_by_their_library_distance_to_the_target(
        self, base_library, decoys, psm_df
    ):
        """Test a decoy that was not identified gets the RT of its target plus its library distance to it."""
        # given: 1 unit of the library RT is 100 s, only the target of elution group 1 is identified
        decoys["rt_pred"] = [0.1, 0.15, 0.3]
        psm_df = psm_df[psm_df["decoy"] == 0].assign(qval=0.001)

        # when
        result = MbrLibraryBuilder(fdr=0.01, keep_decoys=True)(
            psm_df, base_library, decoys
        )

        # then
        df = result.precursor_df.sort_values(["elution_group_idx", "decoy"])
        np.testing.assert_allclose(
            df["rt"].values, [10.0, 10.0, 20.0, 15.0, 30.0, 30.0]
        )

    @pytest.mark.parametrize("library_has_decoys", [True, False])
    @pytest.mark.parametrize("decoy_type", DecoyType.get_values())
    def test_decoys_are_the_decoys_of_the_first_search(
        self, decoy_type, library_has_decoys
    ):
        """Test the MBR library takes its decoys from the first search and makes no decoys."""
        # given: a library in which GLKLLR is the DIA-NN decoy of GAKLKR, and all charges have another library RT
        base_library = SpecLibBase(["b_z1", "y_z1"])
        sequences = ["GAKLKR", "GLKLLR", "PEPTIDEK", "SAMPLERK", "ELVISGGK"]
        base_library._precursor_df = pd.DataFrame(
            {
                "sequence": np.repeat(sequences, 2),
                "charge": np.tile([2, 3], 5),
                "mods": "",
                "mod_sites": "",
                "elution_group_idx": np.repeat(np.arange(5), 2),
                "precursor_idx": np.arange(10),
                "decoy": 0,
                "channel": 0,
                "rt_pred": np.linspace(0, 1, 10),
            }
        )
        base_library._precursor_df["nAA"] = base_library._precursor_df[
            "sequence"
        ].str.len()
        base_library.calc_precursor_mz()
        base_library.calc_fragment_mz_df()
        base_library._fragment_intensity_df = pd.DataFrame(
            np.random.default_rng(0).random(base_library.fragment_mz_df.shape),
            columns=base_library.fragment_mz_df.columns,
        )
        base_library._precursor_df = hash_precursor_df(base_library._precursor_df)
        decoys = make_decoys(base_library.precursor_df, decoy_type)
        first_library = base_library.copy()
        add_decoys(first_library, decoys)
        if library_has_decoys:
            base_library, decoys = first_library.copy(), pd.DataFrame()

        # and: the elution groups 0, 2 and 4 pass, not the target GLKLLR of group 1
        psm_df = pd.DataFrame(
            {
                "elution_group_idx": [0, 2, 4],
                "decoy": 0,
                "qval": 0.001,
                "pg_qval": 0.001,
                "run": "run_a",
                "rt_observed": [10.0, 20.0, 30.0],
                "pg": ["PG_A", "PG_B", "PG_C"],
                "mod_seq_charge_hash": first_library.precursor_df.query("decoy == 0")
                .set_index(["elution_group_idx", "charge"])["mod_seq_charge_hash"]
                .loc[[(0, 2), (2, 2), (4, 2)]]
                .to_numpy(),
            }
        )

        # when
        result = MbrLibraryBuilder(fdr=0.01, keep_decoys=True)(
            psm_df, base_library, decoys
        )

        # then: the precursors and fragments are those of the first search, also a decoy that was removed there
        expected = self._fragments(first_library)
        expected = {
            key: value for key, value in expected.items() if key[0] in (0, 2, 4)
        }
        fragments = self._fragments(result)
        assert fragments.keys() == expected.keys()
        for key, value in expected.items():
            np.testing.assert_array_equal(fragments[key], value)
        if decoy_type == "diann":
            assert (0, 1, 2, "GLKLLR") not in fragments
        assert result.precursor_df["mod_seq_charge_hash"].is_unique
        # and: the decoys have the library RT of their target, so they are where their target is
        rts = result.precursor_df.groupby("elution_group_idx")["rt"].unique()
        assert [list(rt) for rt in rts] == [[10.0], [20.0], [30.0]]

    @staticmethod
    def _fragments(library: SpecLibBase) -> dict:
        """Return the fragment m/z and intensities of each precursor."""
        return {
            (row.elution_group_idx, row.decoy, row.charge, row.sequence): np.hstack(
                [
                    df.iloc[row.frag_start_idx : row.frag_stop_idx].to_numpy()
                    for df in (library.fragment_mz_df, library.fragment_intensity_df)
                ]
            )
            for row in library.precursor_df.itertuples()
        }
