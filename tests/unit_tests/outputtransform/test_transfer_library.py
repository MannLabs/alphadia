import os
import shutil
import tempfile

import numpy as np
import pandas as pd
import pytest
from alphabase.peptide.fragment import create_dense_matrices, get_charged_frag_types
from conftest import mock_fragment_df, mock_precursor_df

from alphadia.constants.keys import (
    InferenceStrategy,
    NormalizationMethods,
    SearchPlanFiles,
    SearchStepFiles,
)
from alphadia.outputtransform.search_plan_output import SearchPlanOutput
from alphadia.outputtransform.transfer_library import build_transfer_library
from alphadia.workflow.base import QUANT_FOLDER_NAME


def prepare_input_data():
    """
    Create a mock precursor and fragment dataframes for 3 runs and save them in the temp_folder

    Returns
    -------
    Config : dict
        A dictionary with the configuration for the outputtransform
    temp_folder : str
        The path to the temp folder where the dataframes are saved
    raw_folders : list
        A list with the paths to the raw folders
    psm_dfs : list
        A list with the precursor dataframes (Original dataframes)
        )
    fragment_dfs : list
        A list with the fragment dataframes (Original dataframes)

    """
    run_columns = ["run_0", "run_1", "run_2"]

    config = {
        "general": {
            "thread_count": 8,
            "save_figures": True,
        },
        "fdr": {
            "fdr": 0.01,
            "inference_strategy": InferenceStrategy.HEURISTIC,
            "group_level": "proteins",
            "keep_decoys": False,
        },
        "search_output": {
            "min_k_fragments": 3,
            "min_correlation": 0.25,
            "num_samples_quadratic": 50,
            "min_nonnan": 1,
            "normalization_method": NormalizationMethods.DIRECTLFQ,
            "normalize_directlfq": True,
        },
        "transfer_library": {
            "enabled": True,
            "fragment_types": ["b", "y"],
            "max_charge": 2,
            "top_k_samples": 3,
            "norm_delta_max": True,
            "precursor_correlation_cutoff": 0.5,
            "fragment_correlation_ratio": 0.75,
        },
    }

    temp_folder = os.path.join(tempfile.gettempdir(), "alphadia")
    os.makedirs(temp_folder, exist_ok=True)

    quant_path = os.path.join(temp_folder, QUANT_FOLDER_NAME)
    os.makedirs(quant_path, exist_ok=True)

    # setup raw folders
    raw_folders = [os.path.join(quant_path, run) for run in run_columns]

    psm_base_df = mock_precursor_df(n_precursor=100, with_decoy=True)
    fragment_base_df = mock_fragment_df(n_precursor=200, n_fragments=10)

    psm_dfs = []
    fragment_dfs = []

    for i in range(len(run_columns)):
        psm_df = psm_base_df.sample(50)
        psm_df["run"] = run_columns[i]
        # Multiply all proba by a random constant  between  0.5 and 1.5
        psm_df["proba"] = psm_df["proba"] * np.random.rand(len(psm_df)) + 0.5
        frag_df = fragment_base_df[
            fragment_base_df["precursor_idx"].isin(psm_df["precursor_idx"])
        ]

        # sort the fragment_df, and precursors_df by precursor_idx
        psm_df = psm_df.sort_values(by="precursor_idx")
        frag_df = frag_df.sort_values(by="precursor_idx")

        # Add to the precursor_df both columns flat_frag_start_idx and flat_frag_stop_idx
        psm_df["flat_frag_start_idx"] = np.arange(0, len(psm_df) * 10, 10)
        psm_df["flat_frag_stop_idx"] = np.arange(0, len(psm_df) * 10, 10) + 9

        # Add frag_idx to the fragment_df
        frag_df["frag_idx"] = np.arange(0, len(frag_df))
        psm_dfs.append(psm_df)
        fragment_dfs.append(frag_df)

    for i, raw_folder in enumerate(raw_folders):
        os.makedirs(raw_folder, exist_ok=True)
        psm_dfs[i].to_parquet(
            os.path.join(raw_folder, SearchStepFiles.PSM_FILE_NAME), index=False
        )
        fragment_dfs[i].to_parquet(
            os.path.join(raw_folder, SearchStepFiles.FRAG_TRANSFER_FILE_NAME),
            index=False,
        )

    return config, temp_folder, raw_folders, psm_dfs, fragment_dfs


def test_complete_output_accumulation():
    """
    Test that the accumulation process is complete by making sure no unique precursor is missing

    """
    # Given:
    config, temp_folder, raw_folders, psm_dfs, fragment_dfs = prepare_input_data()
    config["transfer_library"]["top_k_samples"] = 2

    # When:
    output = SearchPlanOutput(config, temp_folder)
    built_lib = output._build_transfer_library(raw_folders)

    # Then: all unique none decoy precursors should be in the built library
    union_psm_df = pd.concat(psm_dfs)
    union_psm_df = union_psm_df[union_psm_df["decoy"] == 0]
    number_of_unique_precursors = len(np.unique(union_psm_df["precursor_idx"]))

    assert (
        len(np.unique(built_lib.precursor_df["precursor_idx"]))
        == number_of_unique_precursors
    ), f"{len(np.unique(built_lib.precursor_df['precursor_idx']))} != {number_of_unique_precursors}"

    shutil.rmtree(temp_folder)


def test_selection_of_precursors():
    """
    Test that the selection of precursors is done correctly by checking for
    1. No precursors with proba lower than the smallest proba in the library was not added
    2. The selected keep_top precursors are the ones with the lowest proba
    """
    # Given:
    config, temp_folder, raw_folders, psm_dfs, fragment_dfs = prepare_input_data()
    keep_top = 2
    config["transfer_library"]["top_k_samples"] = keep_top
    # When:
    output = SearchPlanOutput(config, temp_folder)
    built_lib = output._build_transfer_library(raw_folders)

    # Then: The selceted keep_top precursors should be the ones with the lowest proba in the original dataframes
    for precursor_idx in np.unique(built_lib.precursor_df["precursor_idx"]):
        selected_probas = built_lib.precursor_df[
            built_lib.precursor_df["precursor_idx"] == precursor_idx
        ]["proba"].values
        selected_probas = np.sort(selected_probas)
        all_probas = np.concatenate(
            [
                psm_df[psm_df["precursor_idx"] == precursor_idx]["proba"].values
                for psm_df in psm_dfs
                if precursor_idx in psm_df["precursor_idx"].values
            ]
        )
        target_kept_probas = np.sort(all_probas)[:keep_top]
        (
            np.testing.assert_almost_equal(
                selected_probas, target_kept_probas, decimal=5
            ),
            f"{selected_probas} != {target_kept_probas}",
        )

    shutil.rmtree(temp_folder)


def test_keep_top_constraint():
    """
    Test that the built library adheres to the keep top constraint by checking that the number of samples of a precursor is not more than keep_top
    """

    # Given:
    config, temp_folder, raw_folders, psm_dfs, fragment_dfs = prepare_input_data()
    keep_top = 2
    config["transfer_library"]["top_k_samples"] = keep_top

    # When:
    output = SearchPlanOutput(config, temp_folder)
    built_lib = output._build_transfer_library(raw_folders)

    # Then: there should be maximum keep_top precursors for each precursor
    for precursor_idx in np.unique(built_lib.precursor_df["precursor_idx"]):
        assert (
            len(
                built_lib.precursor_df[
                    built_lib.precursor_df["precursor_idx"] == precursor_idx
                ]
            )
            <= keep_top
        ), f"{len(built_lib.precursor_df[built_lib.precursor_df['precursor_idx'] == precursor_idx])} != {keep_top}"

    shutil.rmtree(temp_folder)


def test_default_column_assignment():
    """
    Test that col [rt,mobility,mz] columns are correctly assigned where:
    col = col_observed if col_observed is in columns
    col = col_calibrated if col_observed is not in columns
    col = col_library if col_observed is not in columns and col_calibrated is not in columns
    """
    # Given:
    config, temp_folder, raw_folders, psm_dfs, fragment_dfs = prepare_input_data()
    keep_top = 2
    config["transfer_library"]["top_k_samples"] = keep_top

    # When:
    output = SearchPlanOutput(config, temp_folder)
    built_lib = output._build_transfer_library(raw_folders)

    # Then: The columns rt, mobility, mz should be correctly assigned
    for col in ["rt", "mobility", "mz"]:
        if f"{col}_observed" in built_lib.precursor_df.columns:
            assert built_lib.precursor_df[f"{col}"].equals(
                built_lib.precursor_df[f"{col}_observed"]
            ), f"{col} != {col}_observed"
        elif f"{col}_calibrated" in built_lib.precursor_df.columns:
            assert built_lib.precursor_df[f"{col}"].equals(
                built_lib.precursor_df[f"{col}_calibrated"]
            ), f"{col} != {col}_calibrated"
        else:
            assert built_lib.precursor_df[f"{col}"].equals(
                built_lib.precursor_df[f"{col}_library"]
            ), f"{col} != {col}_library"


def test_non_nan_fragments():
    """
    Test that the accumulated fragments data frame has no nan values
    """
    # Given:
    config, temp_folder, raw_folders, psm_dfs, fragment_dfs = prepare_input_data()
    keep_top = 2
    config["transfer_library"]["top_k_samples"] = keep_top

    # When:
    output = SearchPlanOutput(config, temp_folder)
    built_lib = output._build_transfer_library(raw_folders)

    # Then: The fragment dataframe should have no nan values
    assert (
        not built_lib.fragment_intensity_df.isnull().values.any()
    ), "There are nan values in the fragment dataframe"


def test_build_transfer_library_returns_library_without_writing():
    # given
    config, temp_folder, raw_folders, psm_dfs, fragment_dfs = prepare_input_data()

    # when
    transfer_lib = SearchPlanOutput(config, temp_folder)._build_transfer_library(
        raw_folders
    )

    # then
    assert len(transfer_lib.precursor_df) > 0
    assert not os.path.exists(
        os.path.join(temp_folder, SearchPlanFiles.TRANSFER_LIBRARY_FILE_NAME)
    )

    shutil.rmtree(temp_folder)


def _write_run(folder, psms: list[tuple], fragments: list[tuple]) -> str:
    folder.mkdir()
    psm_df = pd.DataFrame(
        psms,
        columns=[
            "precursor_idx",
            "sequence",
            "charge",
            "proba",
            "decoy",
            "rt_observed",
        ],
    )
    psm_df[["rt_library", "mz_library", "mz_observed"]] = 1.0
    psm_df[["mobility_library", "mobility_observed"]] = 0.0
    psm_df[["mods", "mod_sites", "proteins", "genes"]] = ""
    psm_df.to_parquet(folder / SearchStepFiles.PSM_FILE_NAME)
    fragment_df = pd.DataFrame(
        fragments,
        columns=[
            "precursor_idx",
            "type",
            "charge",
            "position",
            "intensity",
            "correlation",
        ],
    )
    fragment_df["loss_type"] = 0
    fragment_df.to_parquet(folder / SearchStepFiles.FRAG_TRANSFER_FILE_NAME)
    return str(folder)


def test_build_transfer_library_puts_the_fragments_of_each_run_in_the_dense_tables(
    tmp_path,
):
    # Given: AGK is best in run_1
    b, y = ord("b"), ord("y")
    folders = [
        _write_run(
            tmp_path / "run_0",
            [
                (0, "AGK", 2, 0.2, 0, 10.0),
                (1, "PEK", 2, 0.1, 0, 20.0),
                (2, "LLK", 2, 0.0, 1, 5.0),
            ],
            [
                (0, b, 1, 0, 99.0, 0.9),
                (1, y, 1, 1, 5.0, 0.8),
                (1, b, 1, 0, 6.0, 0.2),
                (2, b, 1, 0, 99.0, 0.9),
            ],
        ),
        _write_run(
            tmp_path / "run_1",
            [(0, "AGK", 2, 0.1, 0, 12.0)],
            # b_z3 is not in the library
            [(0, b, 1, 1, 7.0, 0.9), (0, b, 3, 0, 99.0, 0.9)],
        ),
    ]

    # When
    library = build_transfer_library(folders, ["b_z1", "y_z1"], keep_top=1)

    # Then
    precursor_df = library.precursor_df
    assert precursor_df["sequence"].tolist() == ["AGK", "PEK"]
    assert precursor_df["raw_name"].tolist() == ["run_1", "run_0"]
    assert precursor_df["use_for_ms2"].tolist() == [True, False]
    np.testing.assert_allclose(precursor_df["rt_norm"], [0.6, 1.0])
    np.testing.assert_array_equal(
        library.fragment_intensity_df, [[0, 0], [7, 0], [0, 0], [0, 5]]
    )
    assert (library.fragment_mz_df > 0).all(axis=None)


@pytest.mark.parametrize(
    "frag_types",
    [
        ["b", "y"],
        ["a", "c", "x", "z", "b_H2O", "y_NH3", "c_lossH", "z_addH"],
        ["b", "y", "b_modloss", "y_modloss"],
    ],
)
def test_build_transfer_library_has_the_dense_tables_of_alphabase(tmp_path, frag_types):
    # Given: peptides with modifications at the termini, and all their b, y and b_modloss fragments
    folder = _write_run(
        tmp_path / "run_0",
        [
            (3, "PEPTMDEK", 1, 0.1, 0, 10.0),
            (1, "AMSCDEFGHIK", 2, 0.1, 0, 20.0),
            (7, "SSTTK", 3, 0.1, 0, 30.0),
            (5, "ACK", 2, 0.1, 0, 40.0),
        ],
        [
            (idx, ord(series), charge, position, 1.0 + position + charge, 0.9)
            for idx, n in [(3, 7), (1, 10), (7, 4), (5, 2)]
            for series in "by"
            for charge in (1, 2, 3)
            for position in range(n)
        ],
    )
    psm_path = tmp_path / "run_0" / SearchStepFiles.PSM_FILE_NAME
    psm_df = pd.read_parquet(psm_path).assign(
        mods=[
            "",
            "mTRAQ@Any_N-term;Oxidation@M;Phospho@S",
            "Phospho@S;Phospho@T;mTRAQ@K",
            "Acetyl@Protein_N-term;Carbamidomethyl@C",
        ],
        mod_sites=["", "0;2;3", "1;4;5", "0;2"],
    )
    psm_df.to_parquet(psm_path)
    fragment_path = tmp_path / "run_0" / SearchStepFiles.FRAG_TRANSFER_FILE_NAME
    fragment_df = pd.read_parquet(fragment_path)
    fragment_df = pd.concat(
        [fragment_df, fragment_df[fragment_df["type"] == ord("b")].assign(loss_type=98)]
    )
    fragment_df.to_parquet(fragment_path)
    charged_frag_types = get_charged_frag_types(frag_types, 2)

    # When: all fragments pass the quality control
    library = build_transfer_library(
        [folder],
        charged_frag_types,
        norm_delta_max=False,
        fragment_correlation_ratio=0.5,
    )

    # Then
    expected, _, _ = create_dense_matrices(
        library.precursor_df, fragment_df, charged_frag_types, ["intensity"]
    )
    pd.testing.assert_frame_equal(library.fragment_mz_df, expected["mz"], rtol=1e-6)
    pd.testing.assert_frame_equal(library.fragment_intensity_df, expected["intensity"])
