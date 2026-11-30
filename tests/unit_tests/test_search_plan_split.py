"""Tests for the settings of `SearchPlan` that split a two-step search over several runs."""

from pathlib import Path
from unittest.mock import patch

import pytest

from alphadia.search_plan import SearchPlan

MBR_USER_CONFIG = {"general": {"mbr_step_enabled": True}}


def _get_search_plan(user_config: dict, default_fdr: dict | None = None) -> SearchPlan:
    """Make a SearchPlan with mocked default and multistep configs."""
    default_config = {
        "general": {"transfer_step_enabled": False, "mbr_step_enabled": False},
        "fdr": default_fdr if default_fdr is not None else {},
    }
    multistep_config = {"transfer": {}, "library": {}, "mbr": {}}
    with (
        patch("alphadia.search_plan.yaml") as mock_yaml,
        patch("alphadia.search_plan.reporting.init_logging"),
    ):
        mock_yaml.safe_load.side_effect = [default_config, multistep_config]
        return SearchPlan(output_directory="/output", config=user_config)


def _step_names(mock_search_step) -> list[str]:
    return [call.kwargs["step_name"] for call in mock_search_step.call_args_list]


@pytest.mark.parametrize(
    ("user_fdr", "expected_library_fdr", "expected_mbr_fdr"),
    [
        ({}, 0.05, 0.01),
        ({"fdr": 0.02}, 0.05, 0.02),
        ({"mbr_library_fdr": 0.1}, 0.1, 0.01),
        # the library step never runs stricter than the result
        ({"fdr": 0.05, "mbr_library_fdr": 0.01}, 0.05, 0.05),
    ],
)
def test_library_step_runs_at_the_mbr_library_fdr(
    user_fdr, expected_library_fdr, expected_mbr_fdr
):
    """Test that the library step keeps its identifications up to `mbr_library_fdr` and the MBR step up to `fdr`."""
    # Given / When: a two-step search with defaults of 1% FDR and 5% MBR library FDR
    search_plan = _get_search_plan(
        MBR_USER_CONFIG | {"fdr": user_fdr},
        default_fdr={"fdr": 0.01, "mbr_library_fdr": 0.05},
    )

    # Then
    assert search_plan._multistep_config["library"]["fdr"]["fdr"] == expected_library_fdr
    assert search_plan._multistep_config["mbr"]["fdr"]["fdr"] == expected_mbr_fdr


@patch("alphadia.search_plan.SearchPlan._get_optimized_values_config", return_value={})
@patch("alphadia.search_plan.SearchStep")
def test_multistep_steps_library_runs_only_the_library_step(
    mock_search_step, mock_get_optimized_values_config
):
    """Test that a run restricted to the library step does not perform the MBR step."""
    # Given: a two-step search restricted to the library step
    search_plan = _get_search_plan(
        {"general": {"mbr_step_enabled": True, "multistep_steps": ["library"]}}
    )
    mock_search_step.return_value.run.return_value = []

    # When
    search_plan.run_plan()

    # Then
    assert _step_names(mock_search_step) == ["library"]
    assert mock_search_step.call_args.kwargs["output_folder"] == str(
        Path("/output/library")
    )


@patch("alphadia.search_plan.SearchPlan._get_optimized_values_config", return_value={})
@patch("alphadia.search_plan.SearchStep")
def test_multistep_steps_mbr_takes_the_library_of_another_run(
    mock_search_step, mock_get_optimized_values_config
):
    """Test that a run restricted to the MBR step reads the MBR library and the tolerances of another run."""
    # Given: a two-step search restricted to the MBR step, with the library step of another run
    search_plan = _get_search_plan(
        {
            "general": {
                "mbr_step_enabled": True,
                "multistep_steps": ["mbr"],
                "library_step_directory": "/other_run/library",
            }
        }
    )
    mock_search_step.return_value.run.return_value = []

    # When
    search_plan.run_plan()

    # Then: only the MBR step runs, with the library and the optimized tolerances of the other run
    assert _step_names(mock_search_step) == ["mbr"]
    assert mock_search_step.call_args.kwargs["extra_config"]["library_path"] == str(
        Path("/other_run/library/speclib.mbr.hdf")
    )
    mock_get_optimized_values_config.assert_called_once_with(
        Path("/other_run/library")
    )
    assert mock_search_step.call_args.kwargs["output_folder"] == str(Path("/output"))


def test_step_reuse_quant_from_is_set_for_its_step_only():
    """Test that the quant directories of other runs are reused by the step they are given for."""
    # Given / When: a two-step search whose library step reuses the results of two other runs
    search_plan = _get_search_plan(
        {
            "general": {
                "mbr_step_enabled": True,
                "library_step_reuse_quant_from": ["/run1/quant", "/run2/quant"],
            }
        }
    )

    # Then
    assert search_plan._multistep_config["library"]["general"] == {
        "reuse_quant": True,
        "reuse_quant_from": ["/run1/quant", "/run2/quant"],
    }
    assert "reuse_quant_from" not in search_plan._multistep_config["mbr"]["general"]


@pytest.mark.parametrize(
    ("user_general", "expected_library", "expected_mbr"),
    [
        # nothing asked for: the MBR step writes no library, the library step is left as multistep.yaml has it
        ({}, None, {"save_library": False, "save_mbr_library": False}),
        # libraries of the MBR step only on explicit request
        (
            {"save_library": True, "save_mbr_library": True},
            None,
            {"save_library": True, "save_mbr_library": True},
        ),
        # a two-step run needs the MBR library of its library step whatever the user says
        ({"save_mbr_library": False}, None, {"save_library": False, "save_mbr_library": False}),
        # the library step alone (first pass of one file) can go without
        (
            {"save_mbr_library": False, "multistep_steps": ["library"]},
            False,
            {"save_library": False, "save_mbr_library": False},
        ),
    ],
)
def test_libraries_are_written_only_where_a_later_step_reads_them(
    user_general, expected_library, expected_mbr
):
    """Test that the MBR step writes no library unless asked, and a lone library step can skip its MBR library."""
    # Given / When
    search_plan = _get_search_plan(
        {"general": {"mbr_step_enabled": True} | user_general}
    )

    # Then
    library_general = search_plan._multistep_config["library"].get("general", {})
    assert library_general.get("save_mbr_library") == expected_library
    assert search_plan._multistep_config["mbr"]["general"] == expected_mbr


def test_multistep_steps_requires_a_multistep_search():
    """Test that restricting the steps of a single-step search is an error."""
    with pytest.raises(ValueError, match="multistep_steps requires"):
        _get_search_plan({"general": {"multistep_steps": ["library"]}})
