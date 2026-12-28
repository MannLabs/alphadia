import logging
from dataclasses import dataclass

import directlfq.config as lfqconfig
import directlfq.normalization as lfqnorm
import directlfq.protein_intensity_estimation as lfqprot_estimation
import directlfq.utils as lfqutils
import numba as nb
import numpy as np
import pandas as pd
from alphadia_search_rs import VarModelQuantification
from quantselect.output import run_quantselect

from alphadia.constants.keys import QuantificationLevelKey
from alphadia.utils import USE_NUMBA_CACHING
from alphadia.workflow.config import Config

logger = logging.getLogger()

PRECURSOR_IDX_COLUMN = "precursor_idx"
# directLFQ's name for the lowest quantified unit, fragments here
ION_COLUMN = "ion"
INTENSITY_LIBRARY_COLUMN = "intensity_library"
# Run columns of the accumulated fragment matrices are everything not listed here
FRAGMENT_METADATA_COLUMNS = [
    PRECURSOR_IDX_COLUMN,
    ION_COLUMN,
    *QuantificationLevelKey.get_values(),
    INTENSITY_LIBRARY_COLUMN,
]

PRECURSOR_IDX_MASK = 0xFFFFFFFF

# per-run fragment features accumulated for directLFQ and the variance model
DEFAULT_FEATURE_COLUMNS = ["intensity", "correlation"]

# the fragment censoring correction estimates its dropout curves and quality weights from fragments seen in several
# runs; with fewer runs there are no ratios to protect and the plain fit is used
MIN_RUNS_FOR_FRAGMENT_CENSORING_CORRECTION = 2

# fragment columns consumed by `_ion_hash`, in the order of its signature
ION_HASH_COLUMNS = [PRECURSOR_IDX_COLUMN, "number", "type", "charge", "loss_type"]
# isotope peak of a fragment row: 0 is the monoisotopic peak, 1 is the M+1 peak
ISOTOPE_COLUMN = "isotope"
MONOISOTOPIC = 0
# The ion hash keeps the isotope peak in bits 52 to 55, the upper half of the charge byte (bits 48 to 55).
# Fragment charges are below 16, so the lower half of the byte is enough for the charge.
ISOTOPE_SHIFT = 52
# the 4 bits of the isotope peak after the shift, for isotope peaks 0 to 15
ISOTOPE_MASK = 0xF


def get_run_columns(df: pd.DataFrame) -> list[str]:
    """Run columns of an accumulated fragment matrix."""
    return [c for c in df.columns if c not in FRAGMENT_METADATA_COLUMNS]


@dataclass
class LFQOutputConfig:
    """Configuration for label-free quantification output at a specific level.

    Parameters
    ----------
    quant_level : str
        Column name to use for grouping quantification (e.g., 'mod_seq_charge_hash', 'mod_seq_hash', 'pg')
    level_name : str
        Descriptive name for this quantification level (e.g., 'precursor', 'peptide', 'pg')
    intensity_column : str
        Name of the intensity column in the output
    aggregation_components : list[str]
        Columns which are shared within a group by quant level.
        e.g. if the quant level is precursor, all rows will have the same pg, sequence, mods, mod_sites and charge.
    """

    quant_level: str
    level_name: str
    intensity_column: str
    aggregation_components: list[str]


# explicit signature: a uint64 precursor_idx would make numba promote the hash
# to float64, silently rounding away the lower bits for large hashes.
@nb.njit(
    "int64[:](int64[:], int64[:], int64[:], int64[:], int64[:], int64[:])",
    cache=USE_NUMBA_CACHING,
)
def _ion_hash(precursor_idx, number, type, charge, loss_type, isotope):
    """Create a 64-bit hash from fragment ion characteristics.

    The hash is only injective if every field stays within its bit range; a field
    exceeding it aliases into the next one. Ranges are not enforced.

    Parameters
    ----------
    precursor_idx : array-like
        Precursor indices (lower 32 bits, < 2**32)
    number : array-like
        Fragment number (next 8 bits, < 256)
    type : array-like
        Fragment type (next 8 bits, < 256)
    charge : array-like
        Fragment charge (next 4 bits, < 16)
    isotope : array-like
        Isotope peak of the fragment (next 4 bits, < 16)
    loss_type : array-like
        Loss type (last 8 bits, < 256; >= 128 yields a negative hash)

    Returns
    -------
    int64
        64-bit hash value
    """
    return (
        precursor_idx
        + (number << 32)
        + (type << 40)
        + (charge << 48)
        + (isotope << ISOTOPE_SHIFT)
        + (loss_type << 56)
    )


def precursor_idx_from_ion(ion: np.ndarray) -> np.ndarray:
    """Recover the precursor index from the lower 32 bits of the ion hash.

    Assumes `precursor_idx < 2**32` and that `_ion_hash` is injective, i.e. that no
    field overflows into a neighbouring one. Neither is enforced.

    Parameters
    ----------
    ion : np.ndarray
        Ion hashes as created by `_ion_hash`

    Returns
    -------
    np.ndarray
        Precursor indices as uint32
    """
    return (ion & PRECURSOR_IDX_MASK).astype(np.uint32)


def isotope_from_ion(ion: np.ndarray) -> np.ndarray:
    """Recover the isotope peak from the ion hash created by `_ion_hash`."""
    return ((ion >> ISOTOPE_SHIFT) & ISOTOPE_MASK).astype(np.uint8)


def prepare_df(
    df: pd.DataFrame, psm_df: pd.DataFrame, columns: list[str]
) -> pd.DataFrame:
    """Prepare fragment dataframe by filtering and adding ion hash.

    Parameters
    ----------
    df : pd.DataFrame
        Fragment dataframe
    psm_df : pd.DataFrame
        PSM dataframe with precursor_idx column
    columns : list[str]
        Columns to keep from fragment data

    Returns
    -------
    pd.DataFrame
        Filtered fragment dataframe with ion hash
    """
    df = df[df[PRECURSOR_IDX_COLUMN].isin(psm_df[PRECURSOR_IDX_COLUMN])].copy()
    df[ION_COLUMN] = _ion_hash(
        df[PRECURSOR_IDX_COLUMN].values.astype(np.int64),
        df["number"].values.astype(np.int64),
        df["type"].values.astype(np.int64),
        df["charge"].values.astype(np.int64),
        df["loss_type"].values.astype(np.int64),
        df[ISOTOPE_COLUMN].values.astype(np.int64),
    )
    return df[[PRECURSOR_IDX_COLUMN, ION_COLUMN] + columns]


def filter_frag_df(
    intensity_df: pd.DataFrame,
    correlation_df: pd.DataFrame,
    *,
    min_correlation: float,
    top_n: int,
    group_column: str,
) -> pd.DataFrame:
    """Filter fragment intensities by cross-run correlation.

    Keeps fragments that meet either of these criteria:
    - Among top N fragments per group and isotope peak (by mean correlation across runs)
    - Mean correlation above min_correlation threshold

    The top N are counted per isotope peak, so that M+1 rows add to the monoisotopic rows of a group.

    Parameters
    ----------
    intensity_df : pd.DataFrame
        Fragment intensity data with columns: precursor_idx, ion, run1, run2, ..., pg, mod_seq_hash, mod_seq_charge_hash
    correlation_df : pd.DataFrame
        Fragment correlation data with the same rows and structure as intensity_df
    min_correlation : float
        Minimum mean correlation to keep fragment (if not in top N)
    top_n : int
        Number of top fragments to keep per group and isotope peak
    group_column : str
        Column to group fragments by (pg, mod_seq_hash, mod_seq_charge_hash)

    Returns
    -------
    pd.DataFrame
        Rows of intensity_df that pass the filter
    """
    logger.info("Filtering fragments by correlation")

    run_columns = get_run_columns(intensity_df)

    mean_correlation = pd.Series(
        np.mean(correlation_df[run_columns].values, axis=1),
        index=correlation_df.index,
    )
    isotope = isotope_from_ion(correlation_df[ION_COLUMN].to_numpy())
    rank = mean_correlation.groupby([correlation_df[group_column], isotope]).rank(
        ascending=False, method="first"
    )
    mask = (rank.values <= top_n) | (mean_correlation.values > min_correlation)
    return intensity_df[mask]


def direct_lfq(
    intensity_df: pd.DataFrame,
    lfq_config: LFQOutputConfig,
    config: Config,
    min_nonan: int | None = None,
) -> pd.DataFrame:
    """Perform label-free quantification using directLFQ.

    Parameters
    ----------
    intensity_df: pd.DataFrame
        Fragment intensity dataframe with columns: precursor_idx, ion, run1, run2, ..., pg, mod_seq_hash, mod_seq_charge_hash
    lfq_config: LFQOutputConfig
        Configuration for this quantification level
    config: Config
        Global configuration object
    min_nonan: int | None
        Minimum number of ions per group and run, if None, `search_output.min_nonnan` is taken

    Returns
    -------
    pd.DataFrame
        Protein/peptide quantification results with columns: group_column, run1, run2, ...
    """
    logger.info("Performing label-free quantification with directLFQ")

    lfq_df = _prepare_ion_table(intensity_df, lfq_config.quant_level)
    # directLFQ's normalization divides by the number of ions, so an empty ion
    # table must return before it runs.
    if lfq_df.empty:
        return pd.DataFrame(
            columns=[lfq_config.quant_level, *get_run_columns(intensity_df)]
        )
    if config["search_output"]["normalize_directlfq"]:
        lfq_df = _normalize_ion_table(lfq_df, config)

    protein_df, _ = lfqprot_estimation.estimate_protein_intensities(
        lfq_df,
        min_nonan=config["search_output"]["min_nonnan"]
        if min_nonan is None
        else min_nonan,
        num_samples_quadratic=config["search_output"]["num_samples_quadratic"],
        num_cores=config["general"]["thread_count"],
    )
    return protein_df


def varmodel_precursor_table(
    intensity_df: pd.DataFrame,
    correlation_df: pd.DataFrame,
    fragment_censoring_correction: bool,
    ms1_psm_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Estimate the precursor quantities with the variance-model fit.

    Every precursor becomes one ion. The model, including the fragment censoring correction, is documented in
    `alphadia_search_rs.VarModelQuantification`.

    Parameters
    ----------
    intensity_df: pd.DataFrame
        Fragment intensity dataframe with columns: precursor_idx, ion, run1, run2, ..., pg, mod_seq_hash, mod_seq_charge_hash, intensity_library
    correlation_df: pd.DataFrame
        XIC correlations aligned row by row with intensity_df; missing values count as 0
    fragment_censoring_correction: bool
        With at least two runs, a fragment missing in a run where its precursor is quantified counts as below that
        run's detection limit instead of being dropped, and fragment values are weighted by their XIC correlation
    ms1_psm_df: pd.DataFrame | None
        If given, the PSMs whose MS1 signal is additional evidence for the quantities

    Returns
    -------
    pd.DataFrame
        Precursor table with columns: ion, pg, mod_seq_hash, mod_seq_charge_hash, run1, run2, ...
        where ion is the precursor key and missing quantities are 0
    """
    precursor_column = QuantificationLevelKey.PRECURSOR
    run_columns = get_run_columns(intensity_df)

    intensity_library = np.nan_to_num(
        intensity_df[INTENSITY_LIBRARY_COLUMN].to_numpy(dtype=np.float32)
    )
    n_without_library = int((intensity_library <= 0).sum())
    if n_without_library:
        logger.warning(
            f"{n_without_library:,} fragment ions without library intensity are ignored"
        )
    fragment_precursor_index, precursor_hashes = pd.factorize(
        intensity_df[precursor_column], sort=True
    )
    intensity = np.nan_to_num(intensity_df[run_columns].to_numpy(dtype=np.float32))
    correlation = np.clip(
        np.nan_to_num(correlation_df[run_columns].to_numpy(dtype=np.float32)),
        0.0,
        1.0,
    )

    result = VarModelQuantification().fit(
        np.ascontiguousarray(intensity.T),
        intensity_library,
        fragment_precursor_index.astype(np.uintp),
        len(precursor_hashes),
        np.ascontiguousarray(correlation.T),
        fragment_censoring_correction=fragment_censoring_correction
        and len(run_columns) >= MIN_RUNS_FOR_FRAGMENT_CENSORING_CORRECTION,
        ms1=None
        if ms1_psm_df is None
        else _ms1_signal(ms1_psm_df, run_columns, precursor_hashes),
    )
    logger.info(
        f"Variance-model fit: residual scale {result['residual_scale']:.3f} log2, "
        f"loss scale {result['loss_scale']:.2f}, "
        f"offset shrinkage {result['offset_shrinkage']:.2f}"
    )
    if "detection_limit" in result:
        logger.info(
            f"Fragment censoring correction: detection limit {np.round(result['detection_limit'], 2)} log2, width "
            f"{np.round(result['dropout_width'], 2)}, abundance-independent dropout "
            f"{np.round(result['dropout_plateau'], 4)}"
        )

    # the sorted groupby rows line up with the sorted precursor_hashes of the fit
    precursor_df = (
        intensity_df.groupby(precursor_column)[
            [QuantificationLevelKey.PROTEIN, QuantificationLevelKey.PEPTIDE]
        ]
        .first()
        .reset_index()
    )
    precursor_df.insert(0, ION_COLUMN, precursor_hashes)
    precursor_df[run_columns] = np.nan_to_num(np.power(2.0, result["quantity"].T))
    return precursor_df


def _ms1_signal(
    psm_df: pd.DataFrame, runs: list[str], precursor_hashes: np.ndarray
) -> np.ndarray | None:
    """MS1 signal of the precursors per run, `(runs, precursors, VarModelQuantification.ms1_columns)`, 0 where there is none.

    None if the search did not quantify the MS1 signal, e.g. with the Python backend.
    """
    columns = VarModelQuantification.ms1_columns()
    if not set(columns).issubset(psm_df.columns):
        logger.warning(
            "The search results have no MS1 signal, the fragments alone give the quantities"
        )
        return None
    run = pd.Index(runs).get_indexer(psm_df["run"])
    precursor = pd.Index(precursor_hashes).get_indexer(
        psm_df[QuantificationLevelKey.PRECURSOR]
    )
    is_quantified = (run >= 0) & (precursor >= 0)
    ms1 = np.zeros((len(runs), len(precursor_hashes), len(columns)), dtype=np.float32)
    ms1[run[is_quantified], precursor[is_quantified]] = np.nan_to_num(
        psm_df.loc[is_quantified, columns].to_numpy(dtype=np.float32)
    )
    return ms1


def quantselect_lfq(
    psm_df: pd.DataFrame,
    feature_dfs_dict: dict[str, pd.DataFrame],
    lfq_config: LFQOutputConfig,
) -> pd.DataFrame:
    """Perform label-free quantification using QuantSelect.

    Parameters
    ----------
    psm_df: pd.DataFrame
        Target PSMs the fragments belong to
    feature_dfs_dict: dict[str, pd.DataFrame]
        Dictionary with feature name as key and a df as value, where df is a feature dataframe with the columns precursor_idx, ion, raw_name1, raw_name2, ...
    lfq_config: LFQOutputConfig
        Configuration for this quantification level

    Returns
    -------
    pd.DataFrame
        Protein/peptide quantification results with columns: group_column, run1, run2, ...
    """
    logger.info("Performing label-free quantification with QuantSelect")

    return run_quantselect(
        seed=42,
        psm_df=psm_df,
        feature_dfs_dict=feature_dfs_dict,
        lfq_config=lfq_config,
    )


def _prepare_ion_table(intensity_df: pd.DataFrame, quant_level: str) -> pd.DataFrame:
    """Build the log2 ion table directLFQ operates on.

    Parameters
    ----------
    intensity_df: pd.DataFrame
        Ion table with an ion column, the quant_level column and one column per run.
        Other metadata columns are dropped.
    quant_level: str
        Column to group ions by (pg, mod_seq_hash, mod_seq_charge_hash)

    Returns
    -------
    pd.DataFrame
        Log2 intensities indexed by (quant_level, ion) with one column per run.
        Missing values are NaN and ions missing in every run are dropped.
    """
    # directLFQ treats every column except the group and ion id as a sample
    columns_to_drop = [
        c
        for c in intensity_df.columns
        if c in FRAGMENT_METADATA_COLUMNS and c not in (ION_COLUMN, quant_level)
    ]
    intensity_df = intensity_df.drop(columns=columns_to_drop)

    lfqconfig.set_global_protein_and_ion_id(protein_id=quant_level, quant_id=ION_COLUMN)
    lfqconfig.set_compile_normalized_ion_table(compile_normalized_ion_table=False)
    lfqconfig.check_wether_to_copy_numpy_arrays_derived_from_pandas()
    lfqconfig.set_log_processed_proteins(log_processed_proteins=True)

    intensity_df.sort_values(by=quant_level, inplace=True, ignore_index=True)

    lfq_df = lfqutils.index_and_log_transform_input_df(intensity_df)
    return lfqutils.remove_allnan_rows_input_df(lfq_df)


def _normalize_ion_table(lfq_df: pd.DataFrame, config: Config) -> pd.DataFrame:
    """Apply directLFQ sample normalization to a log2 ion table.

    Parameters
    ----------
    lfq_df: pd.DataFrame
        Log2 ion table as returned by _prepare_ion_table
    config: Config
        Global configuration object

    Returns
    -------
    pd.DataFrame
        Ion table with per-sample shifts removed
    """
    logger.info("Applying directLFQ normalization")
    return lfqnorm.NormalizationManagerSamplesOnSelectedProteins(
        lfq_df,
        num_samples_quadratic=config["search_output"]["num_samples_quadratic"],
        selected_proteins_file=None,
    ).complete_dataframe
