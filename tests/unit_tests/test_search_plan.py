from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
import yaml

from alphadia.constants.keys import ConfigKeys
from alphadia.exceptions import GenericUserError
from alphadia.search_plan import SearchPlan

MULTISTEP_CONFIG_PATH = (
    Path(__file__).parents[2] / "alphadia" / "constants" / "multistep.yaml"
)

MOCK_DEFAULT_CONFIG = {
    "general": {
        "transfer_step_enabled": False,
        "mbr_step_enabled": False,
        "framework": "peptdeep",
    },
    "peptdeep_kontext": {"adaptation": "hybrid"},
}

MOCK_MULTISTEP_CONFIG = {
    "transfer": {"some_transfer_config_key": "some_transfer_config_value"},
    "library": {"some_library_config_key": "some_library_config_value"},
    "mbr": {"some_mbr_config_key": "some_mbr_config_value"},
}

BASE_USER_CONFIG = {
    "some_user_config_key": "some_user_config_value",
}

BASE_CLI_PARAMS_CONFIG = {
    "raw_paths": ["/raw1"],
    "library_path": "/user_provided_library_path",
    "fasta_paths": ["/fasta1"],
    "quant_directory": "/user_provided_quant_path",
}


def _convert_path(path_str: str) -> str:
    """Conversion to and back from Path necessary for Windows compatibility."""
    return str(Path(path_str))


def get_search_plan(
    config,
    cli_params_config=BASE_CLI_PARAMS_CONFIG,  # noqa: B006
    configs=[MOCK_DEFAULT_CONFIG, MOCK_MULTISTEP_CONFIG],  # noqa: B006
):
    """Helper function to create a SearchPlan object with a given config."""
    with patch("alphadia.search_plan.yaml") as mock_yaml:
        mock_yaml.safe_load.side_effect = configs
        return SearchPlan(
            output_directory="/user_provided_output_path",
            config=config,
            cli_params_config=cli_params_config,
        )


@patch("alphadia.search_plan.reporting.init_logging")
@patch("alphadia.search_plan.SearchStep")
def test_runs_plan_without_transfer_and_mbr_steps(mock_plan, mock_init_logging):
    """Test that the SearchPlan object runs the plan correctly without transfer and mbr steps."""
    search_plan = get_search_plan(BASE_USER_CONFIG)

    # when
    search_plan.run_plan()

    mock_init_logging.assert_called_once_with("/user_provided_output_path")

    # could use `mock_plan.assert_has_calls([call(..)])` pattern here but it is harder to read in case of error
    assert mock_plan.call_args_list[0].kwargs == {
        "output_folder": str(Path("/user_provided_output_path")),
        "config": BASE_USER_CONFIG,
        "extra_config": {},
        "cli_config": BASE_CLI_PARAMS_CONFIG,
        "step_name": "library",
    }

    mock_plan.return_value.run.assert_called_once_with()


@patch("alphadia.search_plan.reporting.init_logging")
@patch("alphadia.search_plan.SearchStep")
def test_runs_plan_without_transfer_and_mbr_steps_none_dirs(
    mock_plan, mock_init_logging
):
    """Test that the SearchPlan object runs the plan correctly without transfer and mbr steps when all parameters are none or empty."""

    search_plan = get_search_plan({}, {})

    # when
    search_plan.run_plan()

    mock_init_logging.assert_called_once_with("/user_provided_output_path")

    # could use `mock_plan.assert_has_calls([call(..)])` pattern here but it is harder to read in case of error
    assert mock_plan.call_args_list[0].kwargs == {
        "output_folder": _convert_path("/user_provided_output_path"),
        "config": {},
        "extra_config": {},
        "cli_config": {},
        "step_name": "library",
    }

    mock_plan.return_value.run.assert_called_once_with()


def test_multistep_config_resets_step_specific_user_options():
    """Test that every step resets options whose user-defined value would apply to all steps."""
    with MULTISTEP_CONFIG_PATH.open() as file:
        multistep_config = yaml.safe_load(file)

    for step_config in multistep_config.values():
        assert step_config[ConfigKeys.QUANT_DIRECTORY] is None
        assert (
            step_config[ConfigKeys.GENERAL][ConfigKeys.GENERAL.REUSE_QUANT_FROM] == []
        )


@pytest.mark.parametrize(
    ("transfer_step_enabled", "mbr_step_enabled"),
    [
        (True, True),
        (False, True),
        (True, False),
        (False, False),
    ],
)
@patch("alphadia.search_plan.reporting.init_logging")
def test_default_correctly_read(
    mock_init_logging,
    transfer_step_enabled,
    mbr_step_enabled,
):
    """Test that the defualts are correctly propagated to the class internals."""

    search_plan = get_search_plan(
        {},
        {},
        [
            {
                "general": {
                    "transfer_step_enabled": transfer_step_enabled,
                    "mbr_step_enabled": mbr_step_enabled,
                    "framework": "peptdeep",
                },
                "peptdeep_kontext": {"adaptation": "hybrid"},
            },
            {},
        ],
    )

    # when
    assert search_plan._transfer_step_enabled == transfer_step_enabled
    assert search_plan._mbr_step_enabled == mbr_step_enabled


@patch("alphadia.search_plan.reporting.init_logging")
@patch("alphadia.search_plan.SearchStep")
@patch("alphadia.search_plan.SearchPlan._get_optimized_values_config")
def test_runs_plan_with_transfer_step(
    mock_get_dyn_config, mock_plan, mock_init_logging
):
    """Test that the SearchPlan object runs the plan correctly with the transfer step enabled."""
    additional_user_config = {
        "general": {
            "transfer_step_enabled": True,
            "mbr_step_enabled": False,
        }
    }

    search_plan = get_search_plan(BASE_USER_CONFIG | additional_user_config)

    dynamic_config = {"some_dynamic_config_key": "some_dynamic_config_value"}
    mock_get_dyn_config.return_value = dynamic_config

    # when
    search_plan.run_plan()

    mock_init_logging.assert_called_once_with("/user_provided_output_path")

    # transfer_step
    assert mock_plan.call_args_list[0].kwargs == {
        "output_folder": _convert_path("/user_provided_output_path/transfer"),
        "config": BASE_USER_CONFIG | additional_user_config,
        "extra_config": MOCK_MULTISTEP_CONFIG["transfer"],
        "cli_config": BASE_CLI_PARAMS_CONFIG,
        "step_name": "transfer",
    }

    # library_step
    assert mock_plan.call_args_list[1].kwargs == {
        "output_folder": _convert_path("/user_provided_output_path"),
        "config": BASE_USER_CONFIG | additional_user_config,
        "extra_config": MOCK_MULTISTEP_CONFIG["library"]
        | {
            "library_prediction": {
                "enabled": True,
                "peptdeep_model_path": _convert_path(
                    "/user_provided_output_path/transfer/peptdeep.transfer"
                ),
            },
        }
        | dynamic_config,
        "cli_config": BASE_CLI_PARAMS_CONFIG,
        "step_name": "library",
    }

    assert mock_plan.return_value.run.call_count == 2
    mock_get_dyn_config.assert_called_once_with(
        Path("/user_provided_output_path/transfer")
    )


@patch("alphadia.search_plan.reporting.init_logging")
@patch("alphadia.search_plan.SearchStep")
@patch("alphadia.search_plan.SearchPlan._get_optimized_values_config")
def test_runs_plan_with_mbr_step(mock_get_dyn_config, mock_plan, mock_init_logging):
    """Test that the SearchPlan object runs the plan correctly with the mbr step enabled."""
    additional_user_config = {
        "general": {
            "transfer_step_enabled": False,
            "mbr_step_enabled": True,
        }
    }

    search_plan = get_search_plan(BASE_USER_CONFIG | additional_user_config)

    dynamic_config = {"some_dynamic_config_key": "some_dynamic_config_value"}
    mock_get_dyn_config.return_value = dynamic_config

    # when
    search_plan.run_plan()

    mock_init_logging.assert_called_once_with("/user_provided_output_path")

    # library_step
    assert mock_plan.call_args_list[0].kwargs == {
        "output_folder": _convert_path("/user_provided_output_path/library"),
        "config": BASE_USER_CONFIG | additional_user_config,
        "extra_config": MOCK_MULTISTEP_CONFIG["library"],
        "cli_config": BASE_CLI_PARAMS_CONFIG,
        "step_name": "library",
    }

    # mbr_step
    assert mock_plan.call_args_list[1].kwargs == {
        "output_folder": _convert_path("/user_provided_output_path"),
        "config": BASE_USER_CONFIG | additional_user_config,
        "extra_config": MOCK_MULTISTEP_CONFIG["mbr"]
        | dynamic_config
        | {
            "library_path": str(
                Path("/user_provided_output_path/library/speclib.mbr.hdf")
            )
        },
        "cli_config": BASE_CLI_PARAMS_CONFIG,
        "step_name": "mbr",
    }

    assert mock_plan.return_value.run.call_count == 2
    mock_get_dyn_config.assert_called_once_with(
        Path("/user_provided_output_path/library")
    )


@patch("alphadia.search_plan.reporting.init_logging")
@patch("alphadia.search_plan.SearchStep")
@patch("alphadia.search_plan.SearchPlan._get_optimized_values_config")
def test_runs_plan_with_transfer_and_mbr_steps(
    mock_get_dyn_config, mock_plan, mock_init_logging
):
    """Test that the SearchPlan object runs the plan correctly with both the transfer and mbr steps enabled."""
    additional_user_config = {
        "general": {
            "transfer_step_enabled": True,
            "mbr_step_enabled": True,
        }
    }

    search_plan = get_search_plan(BASE_USER_CONFIG | additional_user_config)

    dynamic_config = {"some_dynamic_config_key": "some_dynamic_config_value"}
    mock_get_dyn_config.return_value = dynamic_config

    # when
    search_plan.run_plan()

    mock_init_logging.assert_called_once_with("/user_provided_output_path")

    # transfer_step
    assert mock_plan.call_args_list[0].kwargs == {
        "output_folder": _convert_path("/user_provided_output_path/transfer"),
        "config": BASE_USER_CONFIG | additional_user_config,
        "extra_config": MOCK_MULTISTEP_CONFIG["transfer"],
        "cli_config": BASE_CLI_PARAMS_CONFIG,
        "step_name": "transfer",
    }

    # library_step
    assert mock_plan.call_args_list[1].kwargs == {
        "output_folder": _convert_path("/user_provided_output_path/library"),
        "config": BASE_USER_CONFIG | additional_user_config,
        "extra_config": MOCK_MULTISTEP_CONFIG["library"]
        | {
            "library_prediction": {
                "enabled": True,
                "peptdeep_model_path": str(
                    Path("/user_provided_output_path/transfer/peptdeep.transfer")
                ),
            },
        }
        | dynamic_config,
        "cli_config": BASE_CLI_PARAMS_CONFIG,
        "step_name": "library",
    }

    # mbr_step
    assert mock_plan.call_args_list[2].kwargs == {
        "output_folder": _convert_path("/user_provided_output_path"),
        "config": BASE_USER_CONFIG | additional_user_config,
        "extra_config": MOCK_MULTISTEP_CONFIG["mbr"]
        | dynamic_config
        | {
            "library_path": str(
                Path("/user_provided_output_path/library/speclib.mbr.hdf")
            ),
        },
        "cli_config": BASE_CLI_PARAMS_CONFIG,
        "step_name": "mbr",
    }

    assert mock_plan.return_value.run.call_count == 3
    mock_get_dyn_config.assert_called_once_with(
        Path("/user_provided_output_path/transfer")
    )


@pytest.mark.parametrize(
    ("input_data", "expected_output"),
    [
        (
            ([10, 20, np.nan], [20, np.nan, 30]),
            {"search": {"target_ms1_tolerance": 15.0, "target_ms2_tolerance": 25.0}},
        ),
        (
            ([np.nan, np.nan, np.nan], [20, np.nan, 30]),
            {"search": {"target_ms2_tolerance": 25.0}},
        ),
        (
            ([10, 20, np.nan], [np.nan, np.nan, np.nan]),
            {"search": {"target_ms1_tolerance": 15.0}},
        ),
        (
            ([np.nan, np.nan, np.nan], [np.nan, np.nan, np.nan]),
            {},
        ),
    ],
)
def test_get_optimized_values_config(input_data, expected_output):
    """Test that the SearchPlan object updates the config correct data, incl. handling NaNs."""

    df = pd.DataFrame(
        {
            "optimization.ms1_error": input_data[0],
            "optimization.ms2_error": input_data[1],
        }
    )

    output_dir = MagicMock(wraps=Path)

    # when
    with patch("alphadia.search_plan.pd.read_csv", return_value=df) as mock_read_csv:
        extra_config = SearchPlan._get_optimized_values_config(output_dir)

    assert extra_config == expected_output
    mock_read_csv.assert_called_once_with(output_dir / "stat_output.tsv", sep="\t")


ADAPTATION_DIR = "/user_provided_output_path/transfer/peptdeep_kontext.adaptation"


@pytest.mark.parametrize(
    ("user_config", "expected_key"),
    [
        ({"general": {"framework": "some_framework"}}, "general.framework"),
        (
            {"peptdeep_kontext": {"adaptation": "some_method"}},
            "peptdeep_kontext.adaptation",
        ),
        ({"peptdeep_kontext": {"adaptation": None}}, "peptdeep_kontext.adaptation"),
    ],
)
@patch("alphadia.search_plan.reporting.init_logging")
def test_raises_on_invalid_framework_or_adaptation(
    mock_init_logging, user_config, expected_key
):
    """An unsupported framework or adaptation fails before the search."""
    # Given: a user config with an unsupported value
    # When: the search plan is created
    with pytest.raises(GenericUserError) as error:
        get_search_plan(user_config)

    # Then: the error names the config key
    assert f"Invalid {expected_key}" in str(error.value)


@pytest.mark.parametrize("transfer_step_enabled", [True, False])
@patch("alphadia.search_plan.importlib.util.find_spec", return_value=None)
@patch("alphadia.search_plan.reporting.init_logging")
def test_raises_if_peptdeep_kontext_is_missing(
    mock_init_logging, mock_find_spec, transfer_step_enabled
):
    """The peptdeep_kontext framework fails before the search if it is not installed."""
    # Given: a user config with the peptdeep_kontext framework
    user_config = {
        "general": {
            "transfer_step_enabled": transfer_step_enabled,
            "framework": "peptdeep_kontext",
        }
    }

    # When: the search plan is created without peptdeep_kontext
    with pytest.raises(GenericUserError) as error:
        get_search_plan(user_config)

    # Then: the error names the missing package
    assert "requires peptdeep_kontext" in str(error.value)


def test_multistep_config_adapts_the_models_only_in_the_transfer_step():
    """Only the transfer step adapts the models."""
    # Given: the multistep config
    multistep_config = yaml.safe_load(MULTISTEP_CONFIG_PATH.read_text())

    # When: the steps that adapt the models are selected
    adapting_steps = [
        step
        for step, step_config in multistep_config.items()
        if step_config["transfer_learning"]["enabled"]
    ]

    # Then: only the transfer step is selected
    assert adapting_steps == ["transfer"]


@pytest.mark.parametrize(
    ("adaptation", "expected_model_path"),
    [
        ("tto", {}),
        (
            "hybrid",
            {
                "peptdeep_kontext_model_path": _convert_path(
                    f"{ADAPTATION_DIR}/transfer_learning/ContextDownstream"
                )
            },
        ),
    ],
)
@patch("alphadia.search_plan.importlib.util.find_spec", new=MagicMock())
@patch("alphadia.search_plan.reporting.init_logging")
@patch("alphadia.search_plan.SearchStep")
@patch("alphadia.search_plan.SearchPlan._get_optimized_values_config")
def test_runs_plan_with_kontext_adaptation_step(
    mock_get_dyn_config,
    mock_plan,
    mock_init_logging,
    adaptation,
    expected_model_path,
):
    """Test that the SearchPlan object runs the plan correctly with a peptdeep_kontext adaptation step."""
    additional_user_config = {
        "general": {
            "transfer_step_enabled": True,
            "framework": "peptdeep_kontext",
            "mbr_step_enabled": False,
        },
        "peptdeep_kontext": {"adaptation": adaptation},
    }

    search_plan = get_search_plan(BASE_USER_CONFIG | additional_user_config)

    dynamic_config = {"some_dynamic_config_key": "some_dynamic_config_value"}
    mock_get_dyn_config.return_value = dynamic_config

    # when
    search_plan.run_plan()

    # transfer_step
    assert mock_plan.call_args_list[0].kwargs == {
        "output_folder": _convert_path("/user_provided_output_path/transfer"),
        "config": BASE_USER_CONFIG | additional_user_config,
        "extra_config": MOCK_MULTISTEP_CONFIG["transfer"],
        "cli_config": BASE_CLI_PARAMS_CONFIG,
        "step_name": "transfer",
    }

    # library_step
    assert mock_plan.call_args_list[1].kwargs == {
        "output_folder": _convert_path("/user_provided_output_path"),
        "config": BASE_USER_CONFIG | additional_user_config,
        "extra_config": MOCK_MULTISTEP_CONFIG["library"]
        | {
            "library_prediction": {
                "enabled": True,
                "context_path": _convert_path(f"{ADAPTATION_DIR}/context.json"),
            }
            | expected_model_path,
        }
        | dynamic_config,
        "cli_config": BASE_CLI_PARAMS_CONFIG,
        "step_name": "library",
    }

    assert mock_plan.return_value.run.call_count == 2
