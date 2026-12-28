#!python -m unittest tests.test_utils
"""This module provides unit tests for alphadia.cli."""

from unittest.mock import patch

import pytest

from alphadia.utils import (
    get_torch_device,
    release_memory,
    trim_heap,
)


@pytest.mark.parametrize("use_gpu", [True, False])
def test_get_torch_device(use_gpu):
    # given

    # when
    device = get_torch_device(use_gpu)

    # then
    assert device in ["gpu", "mps", "cpu"]


@patch("alphadia.utils.trim_heap")
@patch("alphadia.utils.gc.collect")
def test_release_memory_collects_garbage_and_trims_the_heap(mock_collect, mock_trim):
    # Given: the garbage collection and the heap trim are replaced by mocks
    # When: the memory is released
    release_memory()

    # Then: both run once
    mock_collect.assert_called_once()
    mock_trim.assert_called_once()


@pytest.mark.parametrize(("platform", "trims"), [("linux", True), ("darwin", False)])
@patch("alphadia.utils.ctypes.CDLL")
def test_trim_heap_calls_malloc_trim_only_on_linux(mock_cdll, platform, trims):
    # Given: the platform
    with patch("alphadia.utils.sys.platform", platform):
        # When: the heap is trimmed
        trim_heap()

    # Then: only on Linux, glibc gives the free heap memory back
    assert mock_cdll.called == trims
    if trims:
        mock_cdll.return_value.malloc_trim.assert_called_once_with(0)
