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

from alphadia.calibration.peptide_rt import expected_rt
from alphadia.constants.keys import CalibCols
from alphadia.raw_data import DiaData
from alphadia.workflow.peptidecentric.rust.library import RustSpectralLibrary


def set_thread_count(thread_count: int) -> None:
    """Set the number of threads used by alphadia-search-rs."""
    set_num_threads(thread_count)


# Spectrum and peak columns of alpharaw that `DiaDataRust.from_alpharaw` reads, with their types. `rt` is in minutes.
RUST_SPECTRUM_COLUMNS = {
    "rt": np.float32,
    "isolation_lower_mz": np.float32,
    "isolation_upper_mz": np.float32,
    "peak_start_idx": np.int64,
    "peak_stop_idx": np.int64,
}
RUST_PEAK_COLUMNS = {"mz": np.float32, "intensity": np.float32}


def dia_data_to_rust(dia_data: DiaData) -> "DiaDataRust":  # noqa: F821
    """Convert DIA data to the alphadia-search-rs format, see `DiaDataRust.from_alpharaw`.

    All spectra go to alphadia-search-rs, MS1 scans included. alphadia-search-rs keeps the MS1 scans on their own time
    axis, apart from the MS2 cycle.
    """
    return DiaDataRust.from_alpharaw(
        {
            column: dia_data.spectrum_df[column].to_numpy(dtype=dtype)
            for column, dtype in RUST_SPECTRUM_COLUMNS.items()
        },
        {
            column: dia_data.peak_df[column].to_numpy(dtype=dtype)
            for column, dtype in RUST_PEAK_COLUMNS.items()
        },
        dia_data.cycle.astype(np.float32),
    )


def get_feature_names(feature_set: FeatureSet) -> list[str]:
    """Get the names of the features alphadia-search-rs computes with `feature_set`."""
    return list(CandidateFeatureCollection.get_feature_names(feature_set))


# The final-round classifier leaves fwhm_rt out: permuting it in offline replays of the final round moved the real
# identifications by less than 1 %. It is still scored, because the precursor output reports it as the peak width.
FINAL_ROUND_EXCLUDED_FEATURES = ("fwhm_rt",)

# The observed RT less the expected RT of the peptide, see `with_peptide_rt_features`, and its absolute value.
PEPTIDE_RT_FEATURES = ("delta_rt_peptide", "abs_delta_rt_peptide")


def candidates_of(
    candidates: CandidateCollection, psm_df: pd.DataFrame
) -> CandidateCollection:
    """Select the candidates of the PSMs in `psm_df`. The columns `precursor_idx` and `rank` identify a candidate."""
    return candidates.select(
        psm_df["precursor_idx"].to_numpy(dtype=np.uint64),
        psm_df["rank"].to_numpy(dtype=np.uint64),
    )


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
                # fragment competition places the isotopes in the isolation windows
                "charge",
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


def with_peptide_rt_features(
    features_df: pd.DataFrame,
    confident_df: pd.DataFrame,
    spectral_library: RustSpectralLibrary,
) -> pd.DataFrame | None:
    """Add `PEPTIDE_RT_FEATURES` to the candidates `features_df`, from the RT of the confident identifications.

    The expected RT of a peptide comes from `expected_rt`, trained on the targets of `confident_df`. A decoy is
    expected at the RT of the target of its elution group, as in the library.

    Parameters
    ----------
    features_df : pd.DataFrame
        The candidates, with the columns `elution_group_idx` and `rt_observed`.
    confident_df : pd.DataFrame
        The confident precursors, with the columns `elution_group_idx`, `decoy`, `proba` and `rt_observed`.
    spectral_library : RustSpectralLibrary
        The library of the candidates, with the columns `sequence` and `mods`.

    Returns
    -------
    pd.DataFrame | None
        `features_df` with the feature columns, or None with too few confident targets for the model.
    """
    precursors = spectral_library.get_precursor_df(
        columns=["elution_group_idx", "decoy", "sequence", "mods", CalibCols.RT_LIBRARY]
    )
    peptides = (
        precursors[
            (precursors["decoy"] == 0)
            & precursors["elution_group_idx"].isin(features_df["elution_group_idx"])
        ]
        .drop_duplicates("elution_group_idx")
        .reset_index(drop=True)
    )
    confident_rt = (
        confident_df[confident_df["decoy"] == 0]
        .sort_values("proba")
        .drop_duplicates("elution_group_idx")
        .set_index("elution_group_idx")["rt_observed"]
    )
    expected = expected_rt(
        peptides["sequence"],
        peptides["mods"],
        peptides[CalibCols.RT_LIBRARY].to_numpy(),
        confident_rt.reindex(peptides["elution_group_idx"]).to_numpy(dtype=np.float64),
    )
    if expected is None:
        return None

    delta = (
        features_df["rt_observed"].to_numpy()
        - pd.Series(expected, index=peptides["elution_group_idx"])
        .reindex(features_df["elution_group_idx"])
        .to_numpy()
    )
    return features_df.assign(
        **{PEPTIDE_RT_FEATURES[0]: delta, PEPTIDE_RT_FEATURES[1]: np.abs(delta)}
    )


def observed_ms1_mz(
    features_df: pd.DataFrame, spectral_library: RustSpectralLibrary
) -> np.ndarray:
    """Return the observed MS1 m/z of each candidate.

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
    return search_mz * (1 + features_df["ms1_ppm_signed"].to_numpy() * 1e-6)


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
    cycle_len = dia_data.cycle_len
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
