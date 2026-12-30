import tempfile
import weakref
from copy import deepcopy
from pathlib import Path
from unittest.mock import MagicMock, call, patch

import pandas as pd
import pytest
from alphabase.constants.modification import MOD_DF

from alphadia import __version__ as alphadia_version
from alphadia import search_step
from alphadia.constants.keys import ExtractionBackend
from alphadia.exceptions import ConfigError, GenericUserError
from alphadia.search_step import SearchStep
from alphadia.workflow.config import Config
from alphadia.workflow.peptidecentric.python.workflow import (
    PythonPeptideCentricWorkflow,
)
from alphadia.workflow.peptidecentric.rust.library import RustSpectralLibrary
from alphadia.workflow.peptidecentric.rust.workflow import RustPeptideCentricWorkflow

QUANT_FILE_NAMES = ("psm.parquet", "frag.parquet")
RAW_PATHS = ["/raw_files/raw1.raw"]


def test_custom_modifications():
    temp_directory = tempfile.gettempdir()

    config = {
        "custom_modifications": [
            {
                "name": "ThisModDoesNotExists@K",
                "composition": "H(10)",
            },
        ]
    }

    step = search_step.SearchStep(temp_directory, config=config)  # noqa F841

    assert "ThisModDoesNotExists@K" in MOD_DF["mod_name"].values


@patch("alphadia.search_step.SearchStep._load_default_config")
def test_initializes_with_default_config(mock_load_default_config):
    """Test that the config is initialized with default values."""
    default_config = Config(
        {
            "key1": "value1",
            "key2": "value2",
            "search": {"extraction_backend": "rust"},
            "library_prediction": {"peptdeep_model_path": None},
            "general": {"reuse_quant_from": []},
        },
        "default",
    )  # not using a mock here as working with the real object is much simpler
    mock_load_default_config.return_value = deepcopy(
        default_config
    )  # copy required here as we want to compare changes to a mutable object below

    # when
    result = SearchStep._init_config(None, None, None, "/output")

    mock_load_default_config.assert_called_once()
    assert result == default_config | {
        "output_directory": "/output",
        "version": alphadia_version,
    }


@patch("alphadia.search_step.SearchStep._load_default_config")
def test_updates_with_user_config_object(mock_load_default_config):
    """Test that the config is updated with user config object."""
    default_config = Config(
        {
            "key1": "value1",
            "key2": "value2",
            "search": {"extraction_backend": "rust"},
            "library_prediction": {"peptdeep_model_path": None},
            "general": {"reuse_quant_from": []},
        }
    )
    mock_load_default_config.return_value = deepcopy(default_config)

    user_config = Config({"key2": "NEW_value2"})
    # when
    result = SearchStep._init_config(user_config, None, None, "/output")

    assert result == {
        "key1": "value1",
        "key2": "NEW_value2",
        "output_directory": "/output",
        "search": {"extraction_backend": "rust"},
        "version": alphadia_version,
        "library_prediction": {"peptdeep_model_path": None},
        "general": {"reuse_quant_from": []},
    }


@patch("alphadia.search_step.SearchStep._load_default_config")
def test_updates_with_user_and_cli_and_extra_config_dicts(
    mock_load_default_config,
):
    """Test that the config is updated with user, cli and extra config dicts."""
    default_config = Config(
        {
            "key1": "value1",
            "key2": "value2",
            "key3": "value3",
            "key4": "value4",
            "output_directory": None,
            "search": {"extraction_backend": "rust"},
            "library_prediction": {"peptdeep_model_path": None},
            "general": {"reuse_quant_from": []},
        }
    )
    mock_load_default_config.return_value = deepcopy(default_config)

    user_config = {
        "key2": "NEW_value2",
        "key3": "GET_OVERWRITTEN_value3",
        "key4": "GETS_OVERWRITTEN_value4",
    }
    cli_config = {"key3": "NEW_value3", "key4": "GETS_OVERWRITTEN_value4"}
    extra_config = {"key4": "NEW_value4"}
    # when
    result = SearchStep._init_config(user_config, cli_config, extra_config, "/output")

    mock_load_default_config.assert_called_once()

    assert result == {
        "key1": "value1",
        "key2": "NEW_value2",
        "key3": "NEW_value3",
        "key4": "NEW_value4",
        "output_directory": "/output",
        "search": {"extraction_backend": "rust"},
        "version": alphadia_version,
        "library_prediction": {"peptdeep_model_path": None},
        "general": {"reuse_quant_from": []},
    }


@patch("alphadia.search_step.SearchStep._load_default_config")
def test_updates_with_cli_config_overwrite_output_path(
    mock_load_default_config,
):
    """Test that the output directory is not overwritten if provided by config."""
    default_config = Config(
        {
            "key1": "value1",
            "output_directory": None,
            "search": {"extraction_backend": "rust"},
            "library_prediction": {"peptdeep_model_path": None},
            "general": {"reuse_quant_from": []},
        }
    )
    mock_load_default_config.return_value = deepcopy(default_config)

    user_config = {"key1": "NEW_value1", "output_directory": "/output"}

    # when
    result = SearchStep._init_config(
        user_config, None, None, "/actual_output_directory"
    )

    mock_load_default_config.assert_called_once()

    assert result == {
        "key1": "NEW_value1",
        "output_directory": "/actual_output_directory",
        "search": {"extraction_backend": "rust"},
        "version": alphadia_version,
        "library_prediction": {"peptdeep_model_path": None},
        "general": {"reuse_quant_from": []},
    }


@patch("alphadia.search_step.SearchStep._load_default_config")
def test_updates_with_extra_config_overwrite_output_path(
    mock_load_default_config,
):
    """Test that the output directory is overwritten by extra_config."""
    default_config = Config(
        {
            "key1": "value1",
            "output_directory": "/default_output",
            "search": {"extraction_backend": "rust"},
            "library_prediction": {"peptdeep_model_path": None},
            "general": {"reuse_quant_from": []},
        }
    )
    mock_load_default_config.return_value = deepcopy(default_config)

    extra_config = {"key1": "NEW_value1"}
    # when
    result = SearchStep._init_config(None, None, extra_config, "/extra_output")

    mock_load_default_config.assert_called_once()

    assert result == {
        "key1": "NEW_value1",
        "output_directory": "/extra_output",
        "search": {"extraction_backend": "rust"},
        "version": alphadia_version,
        "library_prediction": {"peptdeep_model_path": None},
        "general": {"reuse_quant_from": []},
    }


@patch("alphadia.search_step.SearchStep._load_default_config")
def test_updates_with_user_config_object_python_backend(mock_load_default_config):
    """Test that the correct defaults are loaded if extraction backend is "python"."""
    default_config = Config(
        {
            "key1": "value1",
            "key2": "value2",
            "key3": "value3",
            "search": {"extraction_backend": "rust"},
            "library_prediction": {"peptdeep_model_path": None},
            "general": {"reuse_quant_from": []},
        }
    )
    default_config_python = Config(
        {
            "key1": "NEW_PYTHON_DEFAULT1",
            "key2": "NEW_PYTHON_DEFAULT2",
        }
    )
    mock_load_default_config.side_effect = [
        deepcopy(default_config),
        deepcopy(default_config_python),
    ]

    user_config = Config(
        {"search": {"extraction_backend": "python"}, "key2": "some_user_value"}
    )

    # when
    result = SearchStep._init_config(user_config, None, None, "/output")

    assert result == {
        "key1": "NEW_PYTHON_DEFAULT1",  # taken from python default
        "key2": "some_user_value",  # overwritten by user although python default exists
        "key3": "value3",
        "output_directory": "/output",
        "search": {"extraction_backend": "python"},
        "version": alphadia_version,
        "library_prediction": {"peptdeep_model_path": None},
        "general": {"reuse_quant_from": []},
    }
    mock_load_default_config.assert_has_calls(
        [call(), call(file_name="default_python.yaml")]
    )


def _create_quant_folder(
    quant_directory: Path, raw_name: str, file_names: tuple[str, ...] = QUANT_FILE_NAMES
) -> Path:
    """Create a quant folder for `raw_name` holding empty `file_names`."""
    folder = quant_directory / raw_name
    folder.mkdir(parents=True)
    for file_name in file_names:
        (folder / file_name).touch()

    return folder


def test_get_reusable_quant_folders_returns_empty_if_reuse_not_configured(tmp_path):
    """Test that no quant folder is reused if reuse is not configured."""
    _create_quant_folder(tmp_path / "output" / "quant", "raw1")
    step = SearchStep(str(tmp_path / "output"), config={"raw_paths": RAW_PATHS})

    # when
    assert step._get_reusable_quant_folders() == {}


def test_get_reusable_quant_folders_from_own_quant_directory(tmp_path):
    """Test that the quant folder of the step itself is reused if `reuse_quant` is set."""
    folder = _create_quant_folder(tmp_path / "output" / "quant", "raw1")
    step = SearchStep(
        str(tmp_path / "output"),
        config={"raw_paths": RAW_PATHS, "general": {"reuse_quant": True}},
    )

    # when
    assert step._get_reusable_quant_folders() == {"raw1": str(folder)}


def test_get_reusable_quant_folders_from_other_quant_directory(tmp_path):
    """Test that `reuse_quant_from` replaces the quant directory of the current step."""
    folder = _create_quant_folder(tmp_path / "previous_run" / "quant", "raw1")
    step = SearchStep(
        str(tmp_path / "output"),
        config={
            "raw_paths": RAW_PATHS,
            "general": {
                "reuse_quant": True,
                "reuse_quant_from": [str(tmp_path / "previous_run/quant")],
            },
        },
    )

    # when
    assert step._get_reusable_quant_folders() == {"raw1": str(folder)}
    assert sorted(p.name for p in folder.iterdir()) == sorted(QUANT_FILE_NAMES)


def test_get_reusable_quant_folders_ignores_incomplete_folder(tmp_path):
    """Test that an incomplete quant folder is not reused."""
    quant_directory = tmp_path / "previous_run" / "quant"
    folder = _create_quant_folder(quant_directory, "raw1")
    _create_quant_folder(quant_directory, "raw2", file_names=("psm.parquet",))
    step = SearchStep(
        str(tmp_path / "output"),
        config={
            "raw_paths": ["/raw_files/raw1.raw", "/raw_files/raw2.raw"],
            "general": {
                "reuse_quant": True,
                "reuse_quant_from": [str(quant_directory)],
            },
        },
    )

    # when
    assert step._get_reusable_quant_folders() == {"raw1": str(folder)}


def test_get_reusable_quant_folders_raises_for_missing_results_if_fail_fast(
    tmp_path,
):
    """Test that raw files without reusable results raise if `fail_fast` is set."""
    quant_directory = tmp_path / "previous_run" / "quant"
    _create_quant_folder(quant_directory, "raw1")
    step = SearchStep(
        str(tmp_path / "output"),
        config={
            "raw_paths": ["/raw_files/raw1.raw", "/raw_files/raw2.raw"],
            "general": {
                "reuse_quant": True,
                "reuse_quant_from": [str(quant_directory)],
                "fail_fast": True,
            },
        },
    )

    with pytest.raises(GenericUserError, match="raw2"):
        # when
        step._get_reusable_quant_folders()


def test_get_reusable_quant_folders_requires_transfer_file(tmp_path):
    """Test that the transfer fragment file is required if the transfer library is enabled."""
    quant_directory = tmp_path / "previous_run" / "quant"
    folder = _create_quant_folder(
        quant_directory, "raw1", file_names=(*QUANT_FILE_NAMES, "frag.transfer.parquet")
    )
    _create_quant_folder(quant_directory, "raw2")
    step = SearchStep(
        str(tmp_path / "output"),
        config={
            "raw_paths": ["/raw_files/raw1.raw", "/raw_files/raw2.raw"],
            "general": {
                "reuse_quant": True,
                "reuse_quant_from": [str(quant_directory)],
            },
            "transfer_library": {"enabled": True},
        },
    )

    # when
    assert step._get_reusable_quant_folders() == {"raw1": str(folder)}


def test_get_reusable_quant_folders_raises_for_directory_without_results(tmp_path):
    """Test that a directory holding no results for any raw file raises."""
    _create_quant_folder(tmp_path / "previous_run" / "quant", "raw1")
    step = SearchStep(
        str(tmp_path / "output"),
        config={
            "raw_paths": RAW_PATHS,
            # pointing to the run folder instead of the quant directory therein
            "general": {
                "reuse_quant": True,
                "reuse_quant_from": [str(tmp_path / "previous_run")],
            },
        },
    )

    with pytest.raises(ConfigError, match="CONFIG_ERROR"):
        # when
        step._get_reusable_quant_folders()


def test_get_reusable_quant_folders_raises_on_duplicate_raw_file(tmp_path):
    """Test that a raw file found in more than one quant directory raises."""
    _create_quant_folder(tmp_path / "previous_run_1" / "quant", "raw1")
    _create_quant_folder(tmp_path / "previous_run_2" / "quant", "raw1")
    step = SearchStep(
        str(tmp_path / "output"),
        config={
            "raw_paths": RAW_PATHS,
            "general": {
                "reuse_quant": True,
                "reuse_quant_from": [
                    str(tmp_path / "previous_run_1/quant"),
                    str(tmp_path / "previous_run_2/quant"),
                ],
            },
        },
    )

    with pytest.raises(ConfigError, match="CONFIG_ERROR"):
        # when
        step._get_reusable_quant_folders()


@pytest.mark.parametrize(
    ("platform", "version_info", "thread_count"),
    [
        ("win32", (3, 11), 61),
        ("win32", (3, 13), 64),
        ("linux", (3, 11), 64),
    ],
)
def test_accepts_thread_count(
    platform, version_info, thread_count, tmp_path, monkeypatch
):
    """Test that `thread_count` is accepted where the multiprocessing handle limit does not apply."""
    monkeypatch.setattr(search_step.sys, "platform", platform)
    monkeypatch.setattr(search_step.sys, "version_info", version_info)

    # when
    step = SearchStep(
        str(tmp_path / "output"),
        config={"general": {"thread_count": thread_count}},
    )

    assert step.config["general"]["thread_count"] == thread_count


def test_raises_if_thread_count_exceeds_windows_limit(tmp_path, monkeypatch):
    """Test that `thread_count` above the multiprocessing handle limit on Windows with Python < 3.13 raises."""
    monkeypatch.setattr(search_step.sys, "platform", "win32")
    monkeypatch.setattr(search_step.sys, "version_info", (3, 11))

    with pytest.raises(ConfigError, match="CONFIG_ERROR"):
        # when
        SearchStep(
            str(tmp_path / "output"),
            config={"general": {"thread_count": 64}},
        )


def test_raises_if_reuse_quant_from_is_set_without_reuse_quant(tmp_path):
    """Test that `reuse_quant_from` requires `reuse_quant`."""
    with pytest.raises(ConfigError, match="CONFIG_ERROR"):
        # when
        SearchStep(
            str(tmp_path / "output"),
            config={
                "general": {"reuse_quant_from": [str(tmp_path / "previous_run/quant")]}
            },
        )


def test_expands_reuse_quant_from_paths(tmp_path, monkeypatch):
    """Test that `~` is expanded in `reuse_quant_from` paths."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))  # Windows
    (tmp_path / "previous_run" / "quant").mkdir(parents=True)

    # when
    step = SearchStep(
        str(tmp_path / "output"),
        config={
            "general": {
                "reuse_quant": True,
                "reuse_quant_from": ["~/previous_run/quant"],
            }
        },
    )

    assert step.config["general"]["reuse_quant_from"] == [
        str(tmp_path / "previous_run" / "quant")
    ]


@patch("alphadia.search_step.SearchPlanOutput")
def test_run_creates_no_workflow_for_reused_folder(mock_output_cls, tmp_path):
    """Test that a reused quant folder is passed on as-is and never gets a workflow (which would write to it)."""
    reused_folder = _create_quant_folder(tmp_path / "previous_run" / "quant", "raw1")
    mock_workflow_cls = MagicMock()
    mock_workflow_cls.return_value.path = str(tmp_path / "output" / "quant" / "raw2")
    step = SearchStep(
        str(tmp_path / "output"),
        config={
            "raw_paths": ["/raw_files/raw1.raw", "/raw_files/raw2.raw"],
            "general": {
                "reuse_quant": True,
                "reuse_quant_from": [str(tmp_path / "previous_run/quant")],
                "save_mbr_library": False,
            },
            "fdr": {"group_level": "proteins"},
        },
    )
    step.spectral_library = library = MagicMock()
    library.precursor_df = pd.DataFrame(columns=["proteins", "decoy", "pg_qval"])

    with (
        patch.object(step, "_process_raw_file"),
        patch.dict(
            "alphadia.search_step.WORKFLOW_CLASSES",
            {ExtractionBackend.RUST: mock_workflow_cls},
        ),
    ):
        # when
        step.run()

    mock_workflow_cls.assert_called_once()
    assert mock_workflow_cls.call_args.args[0] == "raw2"
    mock_output_cls.return_value.build.assert_called_once_with(
        [str(reused_folder), mock_workflow_cls.return_value.path],
        None,
        library.precursor_df,
        None,
    )


@pytest.mark.parametrize(
    ("config1", "config2", "config3"),
    [
        ("not_dict_nor_config_object", None, None),
        (None, "not_dict_nor_config_object", None),
        (None, None, "not_dict_nor_config_object"),
    ],
)
@patch("alphadia.search_step.SearchStep._load_default_config")
def test_raises_value_error_for_invalid_config(
    mock_load_default_config, config1, config2, config3
):
    """Test that a TypeError is raised if the config is not a dict or Config object."""
    mock_load_default_config.return_value = MagicMock(spec=Config)

    with pytest.raises(TypeError, match="'str' object is not a mapping"):
        # when
        SearchStep._init_config(config1, config2, config3, "/output")


@patch("alphadia.search_step.SearchPlanOutput")
def test_run_creates_workflow_of_configured_backend(mock_output_cls, tmp_path):
    """Test that each raw file gets the workflow class of the configured extraction backend."""
    # given
    step = SearchStep(
        str(tmp_path / "output"),
        config={
            "raw_paths": ["/raw_files/raw1.raw"],
            "search": {"extraction_backend": "python"},
            "general": {"save_mbr_library": False},
        },
    )
    step.spectral_library = MagicMock()

    # when
    with patch.object(step, "_process_raw_file") as mock_process_raw_file:
        step.run()

    # then
    workflow = mock_process_raw_file.call_args.args[0]
    assert isinstance(workflow, PythonPeptideCentricWorkflow)


def test_raises_if_multiplexing_with_backend_without_multiplexing(tmp_path):
    """Test that multiplexing is rejected up front for a backend that does not support it."""
    with pytest.raises(ConfigError, match="CONFIG_ERROR"):
        # when
        SearchStep(
            str(tmp_path / "output"),
            config={
                "search": {"extraction_backend": "rust"},
                "multiplexing": {"enabled": True},
            },
        )


def test_raises_if_extraction_backend_is_unknown(tmp_path):
    """Test that an unknown extraction backend is rejected up front."""
    with pytest.raises(ConfigError, match="CONFIG_ERROR"):
        # when
        SearchStep(
            str(tmp_path / "output"),
            config={"search": {"extraction_backend": "fortran"}},
        )


@pytest.mark.parametrize(("backend", "expected"), [("rust", True), ("python", False)])
def test_is_rust_backend(backend, expected):
    # given
    config = Config({"search": {"extraction_backend": backend}})

    # when / then
    assert SearchStep._is_rust_backend(config, []) is expected


@patch("alphadia.search_step.SearchPlanOutput")
def test_run_passes_the_rust_library_to_the_rust_workflow(mock_output_cls, tmp_path):
    # Given: a step with the Rust backend and a Rust library
    step = SearchStep(
        str(tmp_path / "output"),
        config={
            "raw_paths": ["/raw_files/raw1.raw", "/raw_files/raw2.raw"],
            "search": {"extraction_backend": "rust"},
            "general": {"save_mbr_library": False},
        },
    )
    step.spectral_library = library = MagicMock(spec=RustSpectralLibrary)
    library.columns = ["proteins", "decoy", "pg_qval"]
    mock_workflow = MagicMock(spec=RustPeptideCentricWorkflow)
    mock_workflow.path = str(tmp_path / "output" / "quant" / "raw")
    mock_workflow.instance_name = "raw"
    mock_workflow.reporter = MagicMock()
    mock_workflow.extraction.return_value = (MagicMock(), MagicMock())

    # When: the step runs its Rust workflows
    with patch.dict(
        "alphadia.search_step.WORKFLOW_CLASSES",
        {ExtractionBackend.RUST: MagicMock(return_value=mock_workflow)},
    ):
        step.run()

    # Then: each workflow loads the Rust library, and the output gets only the library columns that it uses
    assert mock_workflow.load.call_count == 2
    for load_call in mock_workflow.load.call_args_list:
        assert load_call.args[1] is library
    library.get_precursor_df.assert_called_once_with(
        columns=["proteins", "decoy", "pg_qval"]
    )
    assert (
        mock_output_cls.return_value.build.call_args.args[2]
        is library.get_precursor_df.return_value
    )


@patch("alphadia.search_step.SearchPlanOutput")
def test_build_search_output_releases_the_library(mock_output_cls, tmp_path):
    # Given: a step with a Rust library without protein q-values
    step = SearchStep(
        str(tmp_path / "output"),
        config={
            "search": {"extraction_backend": "rust"},
            "general": {"save_mbr_library": False},
            "fdr": {"group_level": "genes"},
        },
    )
    step.spectral_library = library = MagicMock(spec=RustSpectralLibrary)
    library.columns = ["genes", "proteins", "decoy", "sequence"]
    library.get_precursor_df.return_value = pd.DataFrame(
        {"genes": ["A", "A", "B"], "sequence": ["P1", "P2", "P3"], "decoy": [0, 0, 1]}
    )

    # When: the step builds the search output
    step._build_search_output(["/quant/raw1"])

    # Then: the output gets only the peptide counts of the library, and the step does not keep the library
    library.get_precursor_df.assert_called_once_with(
        columns=["decoy", "sequence", "genes"]
    )
    *args, annotation_count_df = mock_output_cls.return_value.build.call_args.args
    assert args == [["/quant/raw1"], None, None]
    assert annotation_count_df.to_dict("list") == {
        "annotation": ["A", "B"],
        "decoy": [0, 1],
        "library_peptides": [2, 1],
    }
    assert step.spectral_library is None


@patch("alphadia.search_step.SearchPlanOutput")
def test_build_search_output_lets_the_output_load_the_base_library(
    mock_output_cls, tmp_path
):
    # Given: a step that saves an MBR library
    step = SearchStep(
        str(tmp_path / "output"),
        config={
            "search": {"extraction_backend": "rust"},
            "general": {"save_mbr_library": True},
            "fdr": {"group_level": "proteins"},
        },
    )
    step.spectral_library = library = MagicMock(spec=RustSpectralLibrary)
    library.columns = ["proteins", "decoy", "pg_qval"]

    # When: the step builds the search output
    step._build_search_output(["/quant/raw1"])

    # Then: the output gets the function that loads the base library, not the loaded library
    mock_output_cls.return_value.build.assert_called_once_with(
        ["/quant/raw1"],
        step._load_base_spec_lib,
        library.get_precursor_df.return_value,
        None,
    )


@pytest.mark.parametrize("backend", ["rust", "python"])
@patch("alphadia.search_step.LogFlatLibraryStats")
@patch("alphadia.search_step.SpecLibFlat")
@patch("alphadia.search_step.RustSpectralLibrary")
def test_load_library_reads_a_flat_library_for_the_backend(
    mock_rust_library_cls, mock_speclib_cls, _, backend, tmp_path
):
    # Given: a step with a flat input library
    step = SearchStep(
        str(tmp_path / "output"),
        config={
            "library_path": "/libraries/speclib_flat.hdf",
            "search": {"extraction_backend": backend},
            "general": {"input_library_type": "flat", "save_mbr_library": False},
        },
    )

    # When: the step loads the library
    step.load_library()

    # Then: the Rust backend reads the flat library file only into the Rust library
    if backend == "rust":
        # the config path goes through Path(), which uses backslashes on Windows
        mock_rust_library_cls.from_hdf.assert_called_once_with(
            str(Path("/libraries/speclib_flat.hdf"))
        )
        assert step.spectral_library is mock_rust_library_cls.from_hdf.return_value
        mock_speclib_cls.assert_not_called()
    else:
        mock_rust_library_cls.from_hdf.assert_not_called()
        assert step.spectral_library is mock_speclib_cls.return_value


@patch("alphadia.search_step.SearchPlanOutput")
def test_run_skips_search_output_if_disabled(mock_output_cls, tmp_path):
    # Given: a search step with the search output disabled
    step = SearchStep(
        str(tmp_path / "output"),
        config={
            "raw_paths": ["/raw_files/raw1.raw"],
            "search_output": {"enabled": False},
        },
    )
    step.spectral_library = MagicMock()

    # When: the search step runs
    with patch.object(step, "_process_raw_file") as mock_process_raw_file:
        raw_files_with_errors = step.run()

    # Then: the step searches the raw file and builds no search output
    mock_process_raw_file.assert_called_once()
    mock_output_cls.assert_not_called()
    assert raw_files_with_errors == []


@pytest.mark.parametrize("multistep_key", ["transfer_step_enabled", "mbr_step_enabled"])
def test_raises_if_search_output_is_disabled_with_multistep(multistep_key, tmp_path):
    # Given: a multistep config with the search output disabled
    multistep_config = {
        "search_output": {"enabled": False},
        "general": {multistep_key: True},
    }

    # When: a search step starts with this config
    # Then: the config validation raises a config error
    with pytest.raises(ConfigError, match="CONFIG_ERROR"):
        SearchStep(str(tmp_path / "output"), config=multistep_config)


@pytest.mark.parametrize(
    ("backend", "can_build", "builds_rust_library"),
    [
        ("rust", True, True),
        ("rust", False, False),
        ("python", True, False),
    ],
)
@patch("alphadia.search_step.set_thread_count")
@patch("alphadia.search_step.build_rust_library")
@patch("alphadia.search_step.can_build_rust_library")
@patch("alphadia.search_step.ProcessingPipeline")
@patch("alphadia.search_step.FlattenLibrary")
@patch("alphadia.search_step.add_decoys")
@patch("alphadia.search_step.make_decoys")
@patch("alphadia.search_step.DynamicLoader")
@patch("alphadia.search_step.RustSpectralLibrary")
def test_load_library_builds_the_rust_library_from_a_supported_base_library(  # noqa: PLR0913 # the patched classes
    mock_rust_library_cls,
    _,
    mock_make_decoys,
    mock_add_decoys,
    mock_flatten_cls,
    mock_pipeline_cls,
    mock_can_build,
    mock_build_rust_library,
    mock_set_thread_count,
    backend,
    can_build,
    builds_rust_library,
    tmp_path,
):
    # Given: a step with a base library that `can_build_rust_library` rates
    step = SearchStep(
        str(tmp_path / "output"),
        config={
            "library_path": "/libraries/speclib.hdf",
            "search": {"extraction_backend": backend},
            "general": {"input_library_type": "base", "save_mbr_library": False},
        },
    )
    mock_can_build.return_value = can_build

    # When: the step loads the library
    step.load_library()

    # Then: the decoys are made once
    mock_set_thread_count.assert_called_once_with(
        step.config["general"]["thread_count"]
    )
    mock_make_decoys.assert_called_once()
    # and alphadia-search-rs builds the library with decoys directly, else the alphabase steps build it
    if builds_rust_library:
        mock_build_rust_library.assert_called_once()
        assert (
            mock_build_rust_library.call_args.args[1] is mock_make_decoys.return_value
        )
        kwargs = mock_build_rust_library.call_args.kwargs
        assert kwargs["decoy_type"] == step.config["fdr"]["decoy_type"]
        assert step.spectral_library is mock_build_rust_library.return_value
        mock_add_decoys.assert_not_called()
    else:
        mock_build_rust_library.assert_not_called()
        mock_add_decoys.assert_called_once()
        mock_flatten_cls.assert_called_once()


class _Library:
    """A spectral library that only can be saved."""

    def __init__(self) -> None:
        self._precursor_df = self.precursor_df = pd.DataFrame()

    def save_hdf(self, path: str) -> None:
        pass


def _unchanged_step(*args, **kwargs):
    """Return a library step that returns its input."""
    return lambda library: library


def test_load_library_releases_the_base_library_before_the_flat_library_is_prepared(
    tmp_path,
):
    # Given: a step that loads a base library, which only the loader holds
    loaded_libraries = [_Library()]
    base_library = weakref.ref(loaded_libraries[0])
    step = SearchStep(
        str(tmp_path / "output"),
        config={
            "library_path": "/libraries/speclib.hdf",
            "search": {"extraction_backend": "python"},
            "general": {"input_library_type": "base", "save_mbr_library": False},
        },
    )
    base_library_alive_during_preparation = []

    def init_flat_columns():
        def record(library):
            base_library_alive_during_preparation.append(base_library() is not None)
            return library

        return record

    flat_library = _Library()
    library_steps = {
        name: _unchanged_step
        for name in [
            "PrecursorInitializer",
            "AnnotateFasta",
            "IsotopeGenerator",
            "RTNormalization",
            "LogFlatLibraryStats",
        ]
    }
    with (
        patch.multiple("alphadia.search_step", **library_steps),
        patch("alphadia.search_step.set_thread_count"),
        patch("alphadia.search_step.make_decoys", return_value=pd.DataFrame()),
        patch("alphadia.search_step.add_decoys", lambda library, decoys: None),
        patch(
            "alphadia.search_step.DynamicLoader",
            return_value=lambda path: loaded_libraries.pop(),
        ),
        patch(
            "alphadia.search_step.FlattenLibrary",
            return_value=lambda library: flat_library,
        ),
        patch("alphadia.search_step.InitFlatColumns", init_flat_columns),
    ):
        # When: the step loads the library
        step.load_library()

    # Then: the base library with its dense fragment tables is released before the flat library is prepared
    assert base_library_alive_during_preparation == [False]
    assert step.spectral_library is flat_library


@pytest.mark.parametrize("save_mbr_library", [True, False])
@patch("alphadia.search_step.set_thread_count")
@patch("alphadia.search_step.build_rust_library")
@patch("alphadia.search_step.can_build_rust_library", return_value=True)
@patch("alphadia.search_step.ProcessingPipeline")
@patch("alphadia.search_step.make_decoys")
@patch("alphadia.search_step.DynamicLoader")
def test_load_library_saves_the_decoys_for_the_mbr_library(  # noqa: PLR0913 # the patched classes
    _,
    mock_make_decoys,
    mock_pipeline_cls,
    mock_can_build,
    mock_build_rust_library,
    mock_set_thread_count,
    save_mbr_library,
    tmp_path,
):
    # Given: a step that saves the library for another reason than the MBR library, or for it
    step = SearchStep(
        str(tmp_path),
        config={
            "library_path": "/libraries/speclib.hdf",
            "general": {
                "input_library_type": "base",
                "save_library": True,
                "save_mbr_library": save_mbr_library,
            },
        },
    )
    decoys = pd.DataFrame(
        {"sequence": ["PELTIDSK"], "precursor_mz": [450.0]}, index=[3]
    )
    mock_make_decoys.return_value = decoys

    # When: the step loads the library
    step.load_library()

    # Then: the decoys are saved with the row of their target
    path = tmp_path / "speclib.decoys.parquet"
    assert path.exists() == save_mbr_library
    if save_mbr_library:
        pd.testing.assert_frame_equal(pd.read_parquet(path), decoys)
        # and they are removed at the end of the step
        step._clean()
        assert not path.exists()
