"""Conversion between alphaDIA and alphadia-search-rs data structures."""

import numpy as np
import pandas as pd
from alphadia_search_rs import (
    CandidateCollection,
    CandidateFeatureCollection,
    FeatureSet,
    set_num_threads,
)
from alphadia_search_rs import (
    DIAData as DiaDataRust,
)

from alphadia.constants.keys import CalibCols
from alphadia.raw_data import DiaData
from alphadia.workflow.peptidecentric.rust.library import RustSpectralLibrary


def set_thread_count(thread_count: int) -> None:
    """Set the number of threads used by alphadia-search-rs."""
    set_num_threads(thread_count)


def dia_data_to_rust(dia_data: DiaData) -> "DiaDataRust":  # noqa: F821
    """Convert DIA data to the alphadia-search-rs format.

    MS1 scans in the DIA cycle are found by alphadia-search-rs by their isolation window. MS1 scans that do not follow
    the cycle (`ms1_spectrum_df` of the raw data, see `AlphaRaw._preprocess_raw_data`) are passed apart, on their own
    time axis.
    """

    spectrum_df = dia_data.spectrum_df
    peak_df = dia_data.peak_df

    cycle_len = dia_data.cycle.shape[1]
    spectrum_df_len = len(dia_data.spectrum_df)

    delta_scan_idx = np.tile(
        np.arange(cycle_len), int(spectrum_df_len / cycle_len + 1)
    )[:spectrum_df_len]
    cycle_idx = np.repeat(np.arange(int(spectrum_df_len / cycle_len + 1)), cycle_len)[
        :spectrum_df_len
    ]

    # the MS1 scans outside the cycle read the same peaks
    peak_mz = peak_df["mz"].values.astype(np.float32)
    peak_intensity = peak_df["intensity"].values.astype(np.float32)
    dia_data_rust = DiaDataRust.from_arrays(
        delta_scan_idx.astype(np.int64),
        spectrum_df["isolation_lower_mz"].values.astype(np.float32),
        spectrum_df["isolation_upper_mz"].values.astype(np.float32),
        spectrum_df["peak_start_idx"].values.astype(np.int64),
        spectrum_df["peak_stop_idx"].values.astype(np.int64),
        cycle_idx.astype(np.int64),
        spectrum_df["rt"].values.astype(np.float32) * 60,
        peak_mz,
        peak_intensity,
        dia_data.cycle.astype(np.float32),
    )
    ms1_spectrum_df = dia_data.ms1_spectrum_df
    if ms1_spectrum_df is not None:
        dia_data_rust.set_ms1_scans(
            ms1_spectrum_df["rt"].values.astype(np.float32) * 60,
            ms1_spectrum_df["peak_start_idx"].values.astype(np.int64),
            ms1_spectrum_df["peak_stop_idx"].values.astype(np.int64),
            peak_mz,
            peak_intensity,
        )
    return dia_data_rust


def get_feature_names(feature_set: FeatureSet) -> list[str]:
    """Get the names of the features alphadia-search-rs computes with `feature_set`."""
    return list(CandidateFeatureCollection.get_feature_names(feature_set))


# The final-round classifier leaves fwhm_rt out: permuting it in offline replays of the final round moved the real
# identifications by less than 1 %. It is still scored, because the precursor output reports it as the peak width.
FINAL_ROUND_EXCLUDED_FEATURES = ("fwhm_rt",)


def candidates_of(
    candidates: CandidateCollection, psm_df: pd.DataFrame
) -> CandidateCollection:
    """Select the candidates of the PSMs in `psm_df`. The columns `precursor_idx` and `rank` identify a candidate."""
    return candidates.select(
        psm_df["precursor_idx"].to_numpy(dtype=np.uint64),
        psm_df["rank"].to_numpy(dtype=np.uint64),
    )


def candidates_to_rust(
    candidates_df: pd.DataFrame, dia_data: DiaDataRust
) -> CandidateCollection:
    """Convert a candidates DataFrame to the alphadia-search-rs format."""

    cycle_len = dia_data.cycle.shape[1]

    candidates = CandidateCollection.from_arrays(
        candidates_df["precursor_idx"].values.astype(np.uint64),
        candidates_df["rank"].values.astype(np.uint64),
        candidates_df["score"].values.astype(np.float32),
        candidates_df["scan_center"].values.astype(np.uint64),
        candidates_df["scan_start"].values.astype(np.uint64),
        candidates_df["scan_stop"].values.astype(np.uint64),
        candidates_df["frame_center"].values.astype(np.uint64) // cycle_len,
        candidates_df["frame_start"].values.astype(np.uint64) // cycle_len,
        candidates_df["frame_stop"].values.astype(np.uint64) // cycle_len,
    )
    return candidates


def to_features_df(
    candidate_features: CandidateFeatureCollection,
    spectral_library: RustSpectralLibrary,
) -> pd.DataFrame:
    """Convert alphadia-search-rs candidate features into a DataFrame."""

    features_dict = candidate_features.to_dict_arrays()

    features_df = pd.DataFrame(features_dict)

    features_df = features_df.merge(
        spectral_library.get_precursor_df(
            features_df["precursor_idx"].to_numpy(),
            columns=[
                "decoy",
                "elution_group_idx",
                "channel",
                "proteins",
                CalibCols.MZ_LIBRARY,
            ],
        ),
        on="precursor_idx",
        how="left",
    )
    # As in the quantified precursors: fragment competition assigns each PSM to its
    # isolation window by this m/z, so scored and quantified PSMs must use the same one.
    # TODO change logic together with RustExtractionHandler.add_columns_from_library:
    # https://github.com/MannLabs/alphadia/blob/d12dd6b918f450e6e55447e1dd40335aedd31d6b/alphadia/workflow/peptidecentric/extraction_handler.py#L669-L671
    features_df[CalibCols.MZ_OBSERVED] = features_df[CalibCols.MZ_LIBRARY]

    return features_df


def add_observed_ms1_mz(
    features_df: pd.DataFrame, spectral_library: RustSpectralLibrary
) -> pd.DataFrame:
    """Set `mz_observed` to the observed MS1 m/z of each candidate.

    It is the search precursor m/z of `spectral_library` shifted by `ms1_ppm_signed`, the mass error of M0 at the apex
    of `FeatureSet.Ms1Calibration`. Without M0 signal at the apex it is the search m/z.
    """
    search_mz = (
        spectral_library.get_precursor_df(
            features_df["precursor_idx"].to_numpy(),
            columns=[spectral_library.precursor_mz_column],
        )
        .set_index("precursor_idx")[spectral_library.precursor_mz_column]
        .reindex(features_df["precursor_idx"].to_numpy())
        .to_numpy()
    )
    features_df[CalibCols.MZ_OBSERVED] = search_mz * (
        1 + features_df["ms1_ppm_signed"].to_numpy() * 1e-6
    )
    return features_df


def parse_quantification(
    quantified_speclib: "SpecLibFlatQuantified",  # noqa: F821
    dia_data: DiaDataRust,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convert the alphadia-search-rs quantified spectral library into precursor and fragments DataFrames.

    The quantified peak group of each candidate is in cycles. The returned precursors have the peak group in frames.
    A frame is the cycle times the cycle length. The scan columns are constant, because the data has no scan
    dimension.
    """

    precursor_dict, fragment_dict = quantified_speclib.to_dict_arrays()

    precursor_df = pd.DataFrame(precursor_dict).rename(
        columns={"idx": "precursor_idx"}
    )  # TODO: remove when #96 is merged
    cycle_len = dia_data.cycle.shape[1]
    for bound in ["start", "center", "stop"]:
        precursor_df[f"frame_{bound}"] = (
            precursor_df.pop(f"cycle_{bound}").astype(np.int64) * cycle_len
        )
    precursor_df["scan_start"] = 0
    precursor_df["scan_stop"] = 1
    precursor_df["scan_center"] = 0

    fragments_df = pd.DataFrame(fragment_dict).rename(
        columns={
            "correlation_observed": "correlation",
            "mass_error_observed": "mass_error",
        }
    )

    return precursor_df, fragments_df
