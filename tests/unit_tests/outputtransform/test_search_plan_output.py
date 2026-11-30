import os

import numpy as np
import pandas as pd
import pytest
from conftest import mock_fragment_df, mock_precursor_df

from alphadia.constants.keys import (
    InferenceStrategy,
    NormalizationMethods,
    OutputRawCols,
    PeptideOutputCols,
    PrecursorOutputCols,
    ProteinGroupOutputCols,
    QuantificationLevelName,
    SearchPlanFiles,
    StatSearchCols,
)
from alphadia.outputtransform.quantification.quant_builder import (
    INTENSITY_LIBRARY_COLUMN,
)
from alphadia.outputtransform.search_plan_output import SearchPlanOutput
from alphadia.workflow.base import QUANT_FOLDER_NAME
from alphadia.workflow.managers.optimization_manager import OptimizationManager
from alphadia.workflow.managers.timing_manager import TimingManager
from alphadia.workflow.peptidecentric.peptidecentric import PeptideCentricWorkflow


@pytest.mark.parametrize(
    "normalization_method",
    [
        NormalizationMethods.VARMODEL_DIRECTLFQ,
        NormalizationMethods.DIRECTLFQ,
        NormalizationMethods.NONE,
    ],
)
def test_search_plan_output_integration(normalization_method, tmp_path):
    """Integration test for SearchPlanOutput.build() covering end-to-end workflow.

    Tests that SearchPlanOutput.build() correctly orchestrates:
    - Protein grouping and FDR
    - Label-free quantification
    - Statistics collection from manager files
    - Output file generation (precursors, proteins, stat, internal)
    """
    # given
    run_columns = ["run_0", "run_1", "run_2"]

    config = {
        "general": {
            "thread_count": 8,
            "save_figures": False,
            "save_mbr_library": False,
        },
        "transfer_library": {"enabled": False},
        "transfer_learning": {"enabled": False},
        "search": {"channel_filter": "0"},
        "fdr": {
            "fdr": 0.01,
            "inference_strategy": InferenceStrategy.HEURISTIC,
            "group_level": "proteins",
            "keep_decoys": False,
        },
        "search_output": {
            "precursor_level_lfq": True,
            "peptide_level_lfq": True,
            "min_k_fragments": 3,
            "fragment_censoring_correction": False,
            "min_correlation": 0.25,
            "num_samples_quadratic": 50,
            "min_nonnan": 1,
            "file_format": "parquet",
            "normalization_method": normalization_method,
            "normalize_directlfq": True,
            "intensity_drift_correction": True,
            "pg_precursor_completeness": 0,
        },
        "multiplexing": {"enabled": False},
        "search_initial": {
            "ms1_tolerance": 4,
            "ms2_tolerance": 7,
            "rt_tolerance": 200,
            "mobility_tolerance": 0.04,
            "num_candidates": 1,
        },
        "optimization_manager": {
            "fwhm_rt": 2.75,
            "fwhm_mobility": 2,
            "score_cutoff": 50,
        },
    }

    temp_folder = str(tmp_path)
    quant_path = os.path.join(temp_folder, QUANT_FOLDER_NAME)
    os.makedirs(quant_path, exist_ok=True)
    raw_folders = [os.path.join(quant_path, run) for run in run_columns]

    psm_base_df = mock_precursor_df(n_precursor=100)
    fragment_base_df = mock_fragment_df(n_precursor=200)
    fragment_base_df[INTENSITY_LIBRARY_COLUMN] = np.random.default_rng(0).uniform(
        0.1, 1.0, len(fragment_base_df)
    )

    for i, raw_folder in enumerate(raw_folders):
        os.makedirs(raw_folder, exist_ok=True)

        psm_df = psm_base_df.sample(50)
        psm_df["run"] = os.path.basename(raw_folder)
        frag_df = fragment_base_df[
            fragment_base_df["precursor_idx"].isin(psm_df["precursor_idx"])
        ]

        frag_df.to_parquet(os.path.join(raw_folder, "frag.parquet"), index=False)
        psm_df.to_parquet(os.path.join(raw_folder, "psm.parquet"), index=False)

        optimization_manager = OptimizationManager(
            config,
            path=os.path.join(
                raw_folder, PeptideCentricWorkflow.OPTIMIZATION_MANAGER_PKL_NAME
            ),
        )
        timing_manager = TimingManager(
            path=os.path.join(
                raw_folder, PeptideCentricWorkflow.TIMING_MANAGER_PKL_NAME
            )
        )

        if i == 2:
            pass
        else:
            optimization_manager.update(ms2_error=6)
            optimization_manager.save()
            timing_manager.set_start_time("extraction")
            timing_manager.set_end_time("extraction")
            timing_manager.save()

    # when
    SearchPlanOutput(config, temp_folder).build(raw_folders, None)

    # then
    psm_df = pd.read_parquet(
        os.path.join(temp_folder, f"{SearchPlanFiles.PRECURSORS_FILE_STEM}.parquet")
    )
    assert psm_df["raw.name"].nunique() == 3
    assert all(
        col in psm_df.columns
        for col in [
            "pg.name",
            "precursor.idx",
            "precursor.decoy",
            "precursor.mz.library",
            "precursor.charge",
            "pg.proteins",
            "pg.genes",
            "precursor.proba",
            "precursor.qval",
            "raw.name",
        ]
    )

    stat_df = pd.read_csv(
        os.path.join(temp_folder, SearchPlanFiles.STAT_FILE_NAME), sep="\t"
    )
    assert len(stat_df) == 3
    assert stat_df["optimization.ms2_error"][0] == 6
    assert stat_df["optimization.rt_error"][0] == 200
    assert all(
        col in stat_df.columns
        for col in [
            "raw.name",
            "search.channel",
            "search.precursors",
            "search.proteins",
            "search.fwhm_rt",
            "search.fwhm_mobility",
            "optimization.ms2_error",
            "optimization.ms1_error",
            "optimization.rt_error",
            "optimization.mobility_error",
            "calibration.ms2_bias",
            "calibration.ms2_variance",
            "calibration.ms1_bias",
            "calibration.ms1_variance",
            "raw.gradient_length",
            "raw.cycle_length",
            "raw.cycle_duration",
            "raw.cycle_number",
            "raw.ms2_range_min",
            "raw.ms2_range_max",
        ]
    )

    internal_df = pd.read_csv(
        os.path.join(temp_folder, SearchPlanFiles.INTERNAL_FILE_NAME), sep="\t"
    )
    assert isinstance(internal_df["duration_extraction"][0], float)

    lfq_enabled = normalization_method != NormalizationMethods.NONE
    for level_name in [
        QuantificationLevelName.PRECURSOR,
        QuantificationLevelName.PEPTIDE,
        QuantificationLevelName.PROTEIN,
    ]:
        matrix_path = os.path.join(temp_folder, f"{level_name}.matrix.parquet")
        assert os.path.exists(matrix_path) == lfq_enabled
        if lfq_enabled:
            matrix_df = pd.read_parquet(matrix_path)
            assert all(col in matrix_df.columns for col in run_columns)

    lfq_intensity_columns = [
        PrecursorOutputCols.INTENSITY,
        PeptideOutputCols.INTENSITY,
        ProteinGroupOutputCols.INTENSITY,
    ]
    assert all((col in psm_df.columns) == lfq_enabled for col in lfq_intensity_columns)


def test_build_stat_df_returns_stats_without_writing(tmp_path):
    # given
    config = {
        "general": {"save_figures": False},
        "search": {"channel_filter": "0"},
        "multiplexing": {"enabled": False},
    }
    raw_folder = tmp_path / "run_0"
    raw_folder.mkdir()
    psm_df = pd.DataFrame(
        {"run": ["run_0"] * 2, "decoy": [0, 1], "channel": [0, 0], "pg": ["A", "B"]}
    )

    # when
    stat_df = SearchPlanOutput(config, str(tmp_path))._build_stat_df(
        [str(raw_folder)], psm_df
    )

    # then
    assert stat_df[StatSearchCols.PRECURSORS].tolist() == [1]
    assert not (tmp_path / SearchPlanFiles.STAT_FILE_NAME).exists()


def test_build_precursor_table_takes_the_protein_q_values_of_an_mbr_library(tmp_path):
    """Test the protein groups take their q-values from a library with the column pg_qval, groups outside it fail."""
    # given
    config = {
        "general": {"thread_count": 1, "save_figures": False},
        "fdr": {
            "fdr": 0.01,
            "inference_strategy": InferenceStrategy.LIBRARY,
            "group_level": "proteins",
            "keep_decoys": False,
            "mbr_first_pass_anchor": True,
            # the run has no decoys, so it is too small for a protein FDR of its own and keeps its groups
            "mbr_run_protein_fdr": True,
        },
        "search_output": {"file_format": "parquet"},
        # no precursor table of a library step next to it: nothing is marked or removed
        "library_path": str(tmp_path / "library" / "speclib.mbr.hdf"),
    }
    raw_folder = tmp_path / "run_0"
    raw_folder.mkdir()
    mock_precursor_df(n_precursor=100, with_decoy=False).assign(run="run_0").to_parquet(
        raw_folder / "psm.parquet", index=False
    )
    library_pg_qval = {"APROT": 0.002, "CPROT": 0.005}
    library_precursor_df = pd.DataFrame(
        {
            "proteins": list(library_pg_qval),
            "decoy": [0, 0],
            "pg_qval": list(library_pg_qval.values()),
        }
    )

    # when
    psm_df = SearchPlanOutput(config, str(tmp_path))._build_precursor_table(
        [str(raw_folder)], library_precursor_df
    )

    # then
    assert set(psm_df["pg"]) == set(library_pg_qval)
    np.testing.assert_array_equal(
        psm_df["pg_qval"].to_numpy(), psm_df["pg"].map(library_pg_qval).to_numpy()
    )


@pytest.mark.parametrize("anchor", [True, False])
def test_flag_first_pass_marks_and_anchors_on_the_first_pass_of_the_same_run(
    anchor, tmp_path
):
    """Test a precursor is marked by the first pass of its own run, and a protein group without any is removed there."""
    # given: P1 was found in the first pass of run_a only, P2 and P3 nowhere; PG_A = P1 + P2, PG_B = P3
    library_folder = tmp_path / "library"
    library_folder.mkdir()
    pd.DataFrame(
        {
            OutputRawCols.NAME: ["run_a", "run_a", "run_b"],
            PrecursorOutputCols.MOD_SEQ_CHARGE_HASH: np.array([1, 3, 2], dtype="uint64"),
            # P3 in run_a only passed above fdr.fdr, P2 in run_b was a decoy
            PrecursorOutputCols.QVAL: [0.001, 0.03, 0.001],
            PrecursorOutputCols.DECOY: [0, 0, 1],
        }
    ).to_parquet(library_folder / "precursors.parquet", index=False)
    config = {
        "general": {"thread_count": 1, "save_figures": False},
        "fdr": {"fdr": 0.01, "mbr_first_pass_anchor": anchor},
        "search_output": {"file_format": "parquet"},
        "library_path": str(library_folder / "speclib.mbr.hdf"),
    }
    psm_df = pd.DataFrame(
        {
            "run": ["run_a", "run_a", "run_a", "run_b", "run_b", "run_b"],
            "mod_seq_charge_hash": np.array([1, 2, 3, 1, 2, 9], dtype="uint64"),
            "pg": ["PG_A", "PG_A", "PG_B", "PG_A", "PG_A", "PG_A"],
            "decoy": [0, 0, 0, 0, 0, 1],
        }
    )

    # when
    result = SearchPlanOutput(config, str(tmp_path))._flag_first_pass(psm_df)

    # then: in run_a P2 is kept through P1 of its group; PG_B and run_b's PG_A have no first-pass evidence
    if anchor:
        assert result["run"].tolist() == ["run_a", "run_a", "run_b"]
        assert result["mod_seq_charge_hash"].tolist() == [1, 2, 9]
        assert result["first_pass"].tolist() == [True, False, False]
        assert result["decoy"].tolist() == [0, 0, 1]  # decoys are not anchored
    else:
        assert len(result) == len(psm_df)
        assert result["first_pass"].tolist() == [True, False, False, False, False, False]
        assert result["pg_first_pass"].tolist() == [True, True, False, False, False, False]


@pytest.mark.parametrize("filter_on_run", [True, False])
def test_run_protein_fdr_scores_a_protein_group_from_the_precursors_of_each_run(
    filter_on_run, tmp_path
):
    """Test a group with strong precursors in one run and a chance match in another passes in the first run only."""
    # given: per run 300 target groups with confident precursors and 300 decoy groups with poor ones; the group
    # TRANSFER is confident in run_a and looks like a decoy in run_b
    rng = np.random.default_rng(0)
    frames = []
    for run in ("run_a", "run_b"):
        n = 300
        frames.append(
            pd.DataFrame(
                {
                    "run": run,
                    "pg": [f"T{i}" for i in range(n)] + [f"D{i}" for i in range(n)],
                    "decoy": [0] * n + [1] * n,
                    "proba": np.concatenate(
                        [rng.uniform(1e-6, 1e-3, n), rng.uniform(0.2, 0.5, n)]
                    ),
                    "qval": 0.005,
                }
            )
        )
    transfer = pd.DataFrame(
        {
            "run": ["run_a", "run_b"],
            "pg": "TRANSFER",
            "decoy": 0,
            "proba": [1e-5, 0.45],
            "qval": 0.005,
        }
    )
    psm_df = pd.concat([*frames, transfer])  # the index repeats, as in the concatenated table of a search
    config = {
        "general": {"thread_count": 1, "save_figures": False},
        "fdr": {"fdr": 0.01, "mbr_run_protein_fdr": filter_on_run},
    }

    # when
    result = SearchPlanOutput(config, str(tmp_path))._run_protein_fdr(psm_df)

    # then
    transfer_q = result[result["pg"] == "TRANSFER"].set_index("run")["pg_qval_run"]
    assert transfer_q["run_a"] <= 0.01
    if filter_on_run:
        assert "run_b" not in transfer_q.index
        assert (result["pg_qval_run"] <= 0.01).all()
    else:
        assert transfer_q["run_b"] > 0.01
        assert len(result) == len(psm_df)
    # the confident target groups of both runs stay
    assert set(result.loc[result["pg"].str.startswith("T"), "run"]) == {"run_a", "run_b"}
    assert (result["pg"].str.match(r"T\d").sum()) == 600
