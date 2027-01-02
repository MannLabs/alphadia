import os
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from conftest import mock_fragment_df, mock_precursor_df

from alphadia.constants.keys import (
    InferenceStrategy,
    NormalizationMethods,
    PeptideOutputCols,
    PrecursorOutputCols,
    ProteinGroupOutputCols,
    QuantificationLevelName,
    SearchPlanFiles,
    StatSearchCols,
)
from alphadia.outputtransform.grouping import (
    count_library_peptides_per_annotation,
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
            "protein_level_lfq": True,
            "min_k_fragments": 3,
            "fragment_censoring_correction": False,
            "min_correlation": 0.25,
            "num_samples_quadratic": 50,
            "min_nonnan": 1,
            "file_format": "parquet",
            "normalization_method": normalization_method,
            "normalize_directlfq": True,
            "intensity_drift_correction": True,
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
    SearchPlanOutput(config, temp_folder).build(
        raw_folders,
        None,
        annotation_count_df=count_library_peptides_per_annotation(
            psm_base_df, "proteins"
        ),
    )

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
        },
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


def _protein_fdr_config(group_level: str) -> dict:
    return {
        "general": {"thread_count": 1, "save_figures": False},
        "fdr": {
            "fdr": 0.01,
            "inference_strategy": InferenceStrategy.LIBRARY,
            "group_level": group_level,
            "keep_decoys": False,
        },
    }


@patch("alphadia.outputtransform.search_plan_output.perform_protein_fdr")
def test_build_precursor_table_gives_the_protein_fdr_the_library_peptides_of_the_group_level(
    mock_perform_protein_fdr, tmp_path
):
    """Test without an MBR library the protein FDR gets the library peptides of each group at the group level."""
    # given: two precursors of the gene AGENE, which has three target peptides in the library
    raw_folder = tmp_path / "run_0"
    raw_folder.mkdir()
    psm_df = mock_precursor_df(n_precursor=2).assign(
        run="run_0", genes="AGENE", proteins="APROT", decoy=0
    )
    psm_df.to_parquet(raw_folder / "psm.parquet", index=False)
    mock_perform_protein_fdr.side_effect = lambda psm_df, _: psm_df.assign(pg_qval=0.0)
    annotation_count_df = pd.DataFrame(
        {
            "annotation": ["AGENE", "BGENE", "AGENE"],
            "decoy": [0, 0, 1],
            "library_peptides": [3, 1, 2],
        }
    )

    # when
    SearchPlanOutput(
        _protein_fdr_config("genes"), str(tmp_path)
    )._build_precursor_table([str(raw_folder)], None, annotation_count_df)

    # then
    pd.testing.assert_frame_equal(
        mock_perform_protein_fdr.call_args.args[1],
        pd.DataFrame(
            {"pg": ["AGENE", "BGENE"], "library_peptides": [3, 1], "decoy": [0, 0]}
        ),
    )


def test_build_precursor_table_raises_if_the_protein_fdr_has_no_library(tmp_path):
    # given
    raw_folder = tmp_path / "run_0"
    raw_folder.mkdir()
    mock_precursor_df(n_precursor=100).assign(run="run_0").to_parquet(
        raw_folder / "psm.parquet", index=False
    )

    # when / then
    with pytest.raises(ValueError, match="needs the peptide counts"):
        SearchPlanOutput(
            _protein_fdr_config("proteins"), str(tmp_path)
        )._build_precursor_table([str(raw_folder)], None)


def test_build_loads_the_base_library_only_for_the_mbr_library(tmp_path):
    # Given: an output that builds an MBR library and no quantification, and a function that loads the base library
    config = {
        "general": {"save_mbr_library": True, "save_figures": False},
        "transfer_library": {"enabled": False},
        "transfer_learning": {"enabled": False},
        "search_output": {
            "normalization_method": "none",
            "precursor_level_lfq": False,
            "peptide_level_lfq": False,
            "protein_level_lfq": False,
        },
    }
    output = SearchPlanOutput(config, str(tmp_path))
    psm_df = pd.DataFrame({"precursor_idx": [0]})
    base_spec_lib = MagicMock()
    load_base_spec_lib = MagicMock(return_value=base_spec_lib)

    # When: the output is built
    with (
        patch.object(output, "_build_precursor_table", return_value=psm_df),
        patch.object(output, "_build_stat_df"),
        patch.object(output, "_build_internal_df"),
        patch.object(output, "_write_table"),
        patch.object(output, "_write_precursor_table"),
        patch.object(output, "_build_mbr_library") as mock_build_mbr_library,
        patch.object(output, "_write_library") as mock_write_library,
    ):
        output.build(["/quant/raw1"], load_base_spec_lib)

    # Then: the library is loaded once and the MBR library is built from it
    load_base_spec_lib.assert_called_once_with()
    mock_build_mbr_library.assert_called_once_with(base_spec_lib, psm_df)
    mock_write_library.assert_called_once_with(
        mock_build_mbr_library.return_value, SearchPlanFiles.MBR_LIBRARY_FILE_NAME
    )


@pytest.mark.parametrize(
    ("enabled", "framework", "expected_peptdeep_calls", "expected_kontext_calls"),
    [
        (True, "peptdeep", 1, 0),
        (True, "peptdeep_kontext", 0, 1),
        (False, "peptdeep", 0, 0),
        (False, "peptdeep_kontext", 0, 0),
    ],
)
def test_build_adapts_the_models_of_the_configured_framework(
    tmp_path, enabled, framework, expected_peptdeep_calls, expected_kontext_calls
):
    # Given: an output without an MBR library and without quantification
    config = {
        "general": {"save_mbr_library": False, "framework": framework},
        "transfer_library": {"enabled": False},
        "transfer_learning": {"enabled": enabled},
        "peptdeep_kontext": {"adaptation": "tto"},
        "search_output": {
            "normalization_method": "none",
            "precursor_level_lfq": False,
            "peptide_level_lfq": False,
            "protein_level_lfq": False,
        },
    }
    output = SearchPlanOutput(config, str(tmp_path))

    # When: the output is built
    with (
        patch.object(output, "_build_precursor_table"),
        patch.object(output, "_build_stat_df"),
        patch.object(output, "_build_internal_df"),
        patch.object(output, "_write_table"),
        patch.object(output, "_write_precursor_table"),
        patch.object(output, "_write_model"),
        patch.object(
            output, "_build_transfer_model", return_value=(MagicMock(), MagicMock())
        ) as mock_peptdeep,
        patch.object(output, "_run_kontext_adaptation") as mock_kontext,
    ):
        output.build(["/quant/raw1"], None)

    # Then: only the configured framework adapts its models, and only if transfer learning is enabled
    assert mock_peptdeep.call_count == expected_peptdeep_calls
    assert mock_kontext.call_count == expected_kontext_calls
