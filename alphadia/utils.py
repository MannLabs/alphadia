"""Some utility functions for the whole alphadia package."""

import contextlib
import ctypes
import gc
import logging
import os
import platform
import sys
from pathlib import Path

import numpy as np

logger = logging.getLogger()


USE_NUMBA_CACHING = os.environ.get("USE_NUMBA_CACHING", "0") == "1"


def expand_path(path: str) -> str | None:
    """Expand ~ in a path to the user's home directory."""

    if path is None:
        return path

    return str(Path(path).expanduser())


def get_torch_device(use_gpu: bool = False):
    """Get the torch device to be used.

    Parameters
    ----------

    use_gpu : bool, optional
        If True, use GPU if available, by default False

    Returns
    -------
    str
        Device to be used, either 'cpu', 'gpu' or 'mps'

    """
    import torch  # deliberately importing lazily to decouple utils from the heavy torch dependency

    device = "cpu"
    if use_gpu:
        if platform.system() == "Darwin":
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        else:
            device = "gpu" if torch.cuda.is_available() else "cpu"

    logger.info(f"Device set to {device}")

    return device


# TODO find a better place for this
def get_isotope_columns(colnames):
    isotopes = []
    for col in colnames:
        if col[:2] == "i_":
            try:
                isotopes.append(int(col[2:]))
            except Exception:
                logging.warning(
                    f"Column {col} does not seem to be a valid isotope column"
                )

    isotopes = np.array(sorted(isotopes))

    if not np.all(np.diff(isotopes) == 1):
        logging.warning("Isotopes are not consecutive")

    return isotopes


def release_memory() -> None:
    """Free unreachable Python objects and give free heap memory back to the operating system.

    glibc keeps the memory of freed small objects, for example the strings of a large DataFrame, in its heap. Without
    `malloc_trim`, the process keeps this memory after a large table is released. On other platforms only the garbage
    collection runs.
    """
    gc.collect()
    trim_heap()


def trim_heap() -> None:
    """Give free heap memory back to the operating system, see `release_memory`. On other platforms it does nothing."""
    if sys.platform.startswith("linux"):
        with contextlib.suppress(OSError, AttributeError):
            ctypes.CDLL("libc.so.6").malloc_trim(0)
