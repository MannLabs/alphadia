"""Research dump, not part of the search: the scored features and the fragment traces of every candidate of the
main search, for offline prototypes of mass-error features. Off unless the environment variable is set."""

import json
import os

import numpy as np
import pandas as pd
from alphadia_search_rs import (
    CandidateCollection,
    PeakGroupScoring,
    ScoringParameters,
    SpecLibFlat,
)
from alphadia_search_rs import DIAData as DiaDataRust

from alphadia.workflow.peptidecentric.rust.mapper import candidates_of

DUMP_ENVIRONMENT_VARIABLE = "ALPHADIA_TRACE_DUMP"
FEATURES_FILE_NAME = "features.parquet"
PARAMETERS_FILE_NAME = "parameters.json"
CHUNK_FOLDER_PATTERN = "traces_{:04d}"
CHUNK_ROWS = 250_000
# cycles on each side of the apex at the scoring tolerance: the candidate's cycles and its flanks
HALF_WIDTH = 9
# cycles on each side of the apex and mass window (ppm) of the closest-peak search
WIDE_HALF_WIDTH = 2
WIDE_TOLERANCE_PPM = 25.0


def dump_folder(workflow_path: str) -> str | None:
    """The folder the dump of this raw file goes to, or None if the dump is off."""
    return (
        os.path.join(workflow_path, "trace_dump")
        if os.environ.get(DUMP_ENVIRONMENT_VARIABLE)
        else None
    )


def dump_traces(
    folder: str,
    features_df: pd.DataFrame,
    candidates: CandidateCollection,
    dia_data: DiaDataRust,
    speclib: SpecLibFlat,
    scoring_parameters: dict,
    run_parameters: dict,
) -> None:
    """Write the features and, in chunks of candidates, the arrays of `PeakGroupScoring.export_fragment_traces`."""
    os.makedirs(folder, exist_ok=True)
    features_df.to_parquet(os.path.join(folder, FEATURES_FILE_NAME))
    with open(os.path.join(folder, PARAMETERS_FILE_NAME), "w") as file:
        json.dump(
            {
                **run_parameters,
                "half_width": HALF_WIDTH,
                "wide_half_width": WIDE_HALF_WIDTH,
                "wide_tolerance": WIDE_TOLERANCE_PPM,
            },
            file,
        )

    params = ScoringParameters()
    params.update(scoring_parameters)
    scoring = PeakGroupScoring(params)
    keys = features_df[["precursor_idx", "rank"]]
    for chunk, start in enumerate(range(0, len(keys), CHUNK_ROWS)):
        arrays = scoring.export_fragment_traces(
            dia_data,
            speclib,
            candidates_of(candidates, keys.iloc[start : start + CHUNK_ROWS]),
            HALF_WIDTH,
            WIDE_HALF_WIDTH,
            WIDE_TOLERANCE_PPM,
        )
        chunk_folder = os.path.join(folder, CHUNK_FOLDER_PATTERN.format(chunk))
        os.makedirs(chunk_folder, exist_ok=True)
        for name, array in arrays.items():
            np.save(os.path.join(chunk_folder, f"{name}.npy"), array)
