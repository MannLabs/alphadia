"""String constants for accessing keys, e.g. in the config and output files and in tables."""


class ConstantsClass(type):
    """A metaclass for classes that should only contain string constants."""

    def __setattr__(self, name, value):
        raise TypeError("Constants class cannot be modified")

    def get_values(cls):
        """Get all user-defined string values of the class."""
        return [
            value
            for key, value in cls.__dict__.items()
            if not key.startswith("__") and isinstance(value, str)
        ]


class ConstantNamespace(str):
    """A string that can also hold child constants as attributes."""

    def __new__(cls, value, **children):
        instance = super().__new__(cls, value)
        for k, v in children.items():
            object.__setattr__(instance, k, v)
        return instance

    def __setattr__(self, name, value):
        raise TypeError("Constants cannot be modified")


class StatOutputCols(metaclass=ConstantsClass):
    """String constants for reading and writing output columns for the `stat` file."""

    # optimization
    OPTIMIZATION_PREFIX = "optimization."
    MS1_ERROR = "ms1_error"
    MS2_ERROR = "ms2_error"
    RT_ERROR = "rt_error"
    MOBILITY_ERROR = "mobility_error"


class ConfigKeys(metaclass=ConstantsClass):
    """String constants for accessing the config."""

    # level 0, no child elements
    VERSION = "version"
    OUTPUT_DIRECTORY = "output_directory"
    LIBRARY_PATH = "library_path"
    RAW_PATHS = "raw_paths"
    FASTA_PATHS = "fasta_paths"
    QUANT_DIRECTORY = "quant_directory"

    # level 0, with child elements
    GENERAL = ConstantNamespace(
        "general",
        SAVE_FIGURES="save_figures",
        REUSE_QUANT="reuse_quant",
        REUSE_QUANT_FROM="reuse_quant_from",
        FAIL_FAST="fail_fast",
        THREAD_COUNT="thread_count",
    )

    LIBRARY_PREDICTION = ConstantNamespace(
        "library_prediction", PEPTDEEP_MODEL_PATH="peptdeep_model_path"
    )


class CalibCols(metaclass=ConstantsClass):
    """String constants for accessing (mz, rt, or mobility) columns in the context of calibration."""

    MZ_OBSERVED = "mz_observed"
    MZ_LIBRARY = "mz_library"
    MZ_CALIBRATED = "mz_calibrated"
    # fragment m/z the search starts at when the mass scale of the run was measured to be off before the search
    MZ_INITIAL = "mz_initial"

    RT_OBSERVED = "rt_observed"
    RT_LIBRARY = "rt_library"
    RT_CALIBRATED = "rt_calibrated"

    MOBILITY_OBSERVED = "mobility_observed"
    MOBILITY_LIBRARY = "mobility_library"
    MOBILITY_CALIBRATED = "mobility_calibrated"


class SearchStepFiles(metaclass=ConstantsClass):
    PSM_FILE_NAME = "psm.parquet"
    FRAG_FILE_NAME = "frag.parquet"
    FRAG_TRANSFER_FILE_NAME = "frag.transfer.parquet"


class SearchPlanFiles(metaclass=ConstantsClass):
    """File names written by `SearchPlanOutput` into the output folder of a search step.

    Tables written in the configurable `search_output.file_format` are given as stems,
    as their extension depends on that format.
    """

    PRECURSORS_FILE_STEM = "precursors"
    STAT_FILE_NAME = "stat.tsv"
    INTERNAL_FILE_NAME = "internal.tsv"
    TRANSFER_STATS_FILE_NAME = "stats.transfer.tsv"
    # appended to the quantification level name, e.g. `pg.matrix`
    QUANT_MATRIX_SUFFIX = ".matrix"

    MBR_LIBRARY_FILE_NAME = "speclib.mbr.hdf"
    TRANSFER_LIBRARY_FILE_NAME = "speclib.transfer.hdf"
    TRANSFER_MODEL_FOLDER_NAME = "peptdeep.transfer"


class TableFormats(metaclass=ConstantsClass):
    """String constants for the formats tables can be read from and written to."""

    PARQUET = "parquet"
    TSV = "tsv"


class InferenceStrategy(metaclass=ConstantsClass):
    """String constants for protein inference strategies."""

    LIBRARY = "library"
    MAXIMUM_PARSIMONY = "maximum_parsimony"
    HEURISTIC = "heuristic"


class ExtractionBackend(metaclass=ConstantsClass):
    """String constants for the `search.extraction_backend` config value."""

    PYTHON = "python"
    RUST = "rust"


class FeatureTransform(metaclass=ConstantsClass):
    """String constants for the feature transform applied before FDR classification."""

    NONE = "none"
    QUANTILE = "quantile"


class SearchTolerance(metaclass=ConstantsClass):
    """Names of the search tolerances. Each name is also an attribute of `OptimizationManager`."""

    MS2_ERROR = "ms2_error"
    MS1_ERROR = "ms1_error"
    RT_ERROR = "rt_error"
    MOBILITY_ERROR = "mobility_error"


class CalibrationPhase(metaclass=ConstantsClass):
    """Phases of the calibration loop, see `OptimizationHandler.search_parameter_optimization`."""

    # Too few identifications to calibrate. Extend the lock by the next batch.
    EXPAND = "expand"
    # Calibrate with a limit on the shrink of the tolerances. Grow the lock until it holds its target.
    WARM_UP = "warm-up"
    # Calibrate on a lock that holds its target until the tolerances converge.
    CONVERGE = "converge"


class DecoyType(metaclass=ConstantsClass):
    """String constants for decoy generation schemes."""

    DIANN = "diann"
    DIANN_INNER = "diann_inner"
    PSEUDO_REVERSE = "pseudo_reverse"


class QuantificationLevelName(metaclass=ConstantsClass):
    """String constants for accessing the quantification level."""

    PRECURSOR = "precursor"
    PEPTIDE = "peptide"
    PROTEIN = "pg"


class QuantificationLevelKey(metaclass=ConstantsClass):
    """String constants for accessing the quantification level key."""

    PRECURSOR = "mod_seq_charge_hash"
    PEPTIDE = "mod_seq_hash"
    PROTEIN = "pg"


class NormalizationMethods(metaclass=ConstantsClass):
    """String constants for LFQ methods."""

    DIRECTLFQ: str = "directlfq"
    VARMODEL_DIRECTLFQ: str = "varmodel_directlfq"
    QUANTSELECT: str = "quantselect"
    NONE: str = "none"


class PrecursorOutputCols(metaclass=ConstantsClass):
    """String constants for accessing the precursor output columns."""

    # Core identification
    IDX = "precursor.idx"
    ELUTION_GROUP_IDX = "precursor.elution_group_idx"
    SEQUENCE = "precursor.sequence"
    CHARGE = "precursor.charge"
    MODS = "precursor.mods"
    MOD_SITES = "precursor.mod_sites"
    MOD_SEQ_HASH = "precursor.mod_seq_hash"
    MOD_SEQ_CHARGE_HASH = "precursor.mod_seq_charge_hash"

    RANK = "precursor.rank"
    NAA = "precursor.naa"

    # Mass measurements
    MZ_LIBRARY = "precursor.mz.library"
    MZ_OBSERVED = "precursor.mz.observed"
    MZ_CALIBRATED = "precursor.mz.calibrated"

    # Retention time measurements
    RT_LIBRARY = "precursor.rt.library"
    RT_OBSERVED = "precursor.rt.observed"
    RT_CALIBRATED = "precursor.rt.calibrated"
    RT_FWHM = "precursor.rt.fwhm"

    # Mobility measurements
    MOBILITY_LIBRARY = "precursor.mobility.library"
    MOBILITY_OBSERVED = "precursor.mobility.observed"
    MOBILITY_CALIBRATED = "precursor.mobility.calibrated"
    MOBILITY_FWHM = "precursor.mobility.fwhm"

    # Quantification
    INTENSITY = "precursor.intensity"

    # Quality scores
    QVAL = "precursor.qval"
    PROBA = "precursor.proba"
    SCORE = "precursor.score"
    # MBR step: the precursor passed the FDR in the first pass of the same run
    FIRST_PASS = "precursor.first_pass"

    # Experimental metadata
    CHANNEL = "precursor.channel"
    DECOY = "precursor.decoy"


class PeptideOutputCols(metaclass=ConstantsClass):
    """String constants for accessing the peptide output columns."""

    INTENSITY = "peptide.intensity"


class ProteinGroupOutputCols(metaclass=ConstantsClass):
    """String constants for accessing the protein group output columns."""

    NAME = "pg.name"
    PROTEINS = "pg.proteins"
    GENES = "pg.genes"
    MASTER_PROTEIN = "pg.master_protein"
    QVAL = "pg.qval"
    # MBR step: q-value of the group from the precursors of this run alone
    QVAL_RUN = "pg.qval_run"
    # maximum-parsimony group of the precursor, for counting protein groups (DIA-NN-comparable)
    PARSIMONY = "pg.parsimony"
    # fdr.unique_peptide_groups: the precursor is held by this reported group only (shared precursors are listed
    # under one group and left out of the protein group quantities)
    UNIQUE = "pg.unique"
    # MBR step: at least one precursor of the group passed the FDR in the first pass of the same run
    FIRST_PASS = "pg.first_pass"
    INTENSITY = "pg.intensity"


class OutputRawCols(metaclass=ConstantsClass):
    """String constants for experiment metadata columns.

    These keys represent experimental/run-level metadata that are not
    specific to precursors, peptides, or protein groups.
    """

    NAME = "raw.name"


class StatSearchCols(metaclass=ConstantsClass):
    """String constants for search statistics columns."""

    CHANNEL = "search.channel"
    PRECURSORS = "search.precursors"
    PROTEINS = "search.proteins"
    # maximum-parsimony protein groups (pg.parsimony), the DIA-NN-comparable count
    PROTEINS_PARSIMONY = "search.proteins_parsimony"
    FWHM_RT = "search.fwhm_rt"
    FWHM_MOBILITY = "search.fwhm_mobility"


class StatCalibrationCols(metaclass=ConstantsClass):
    """String constants for calibration statistics columns."""

    MS2_BIAS = "calibration.ms2_bias"
    MS2_VARIANCE = "calibration.ms2_variance"
    MS1_BIAS = "calibration.ms1_bias"
    MS1_VARIANCE = "calibration.ms1_variance"


# this mapping is also used to filter the output columns, so only its values are kept
INTERNAL_TO_OUTPUT_MAPPING = {
    "peptide_lfq_intensity": PeptideOutputCols.INTENSITY,
    "precursor_lfq_intensity": PrecursorOutputCols.INTENSITY,
    "precursor_idx": PrecursorOutputCols.IDX,
    "elution_group_idx": PrecursorOutputCols.ELUTION_GROUP_IDX,
    "rank": PrecursorOutputCols.RANK,
    "naa": PrecursorOutputCols.NAA,
    "sequence": PrecursorOutputCols.SEQUENCE,
    "charge": PrecursorOutputCols.CHARGE,
    "mods": PrecursorOutputCols.MODS,
    "mod_sites": PrecursorOutputCols.MOD_SITES,
    "mod_seq_hash": PrecursorOutputCols.MOD_SEQ_HASH,
    "mod_seq_charge_hash": PrecursorOutputCols.MOD_SEQ_CHARGE_HASH,
    "mz_library": PrecursorOutputCols.MZ_LIBRARY,
    "mz_observed": PrecursorOutputCols.MZ_OBSERVED,
    "mz_calibrated": PrecursorOutputCols.MZ_CALIBRATED,
    "rt_library": PrecursorOutputCols.RT_LIBRARY,
    "rt_observed": PrecursorOutputCols.RT_OBSERVED,
    "rt_calibrated": PrecursorOutputCols.RT_CALIBRATED,
    "mobility_library": PrecursorOutputCols.MOBILITY_LIBRARY,
    "mobility_observed": PrecursorOutputCols.MOBILITY_OBSERVED,
    "mobility_calibrated": PrecursorOutputCols.MOBILITY_CALIBRATED,
    "qval": PrecursorOutputCols.QVAL,
    "proba": PrecursorOutputCols.PROBA,
    "score": PrecursorOutputCols.SCORE,
    "fwhm_rt": PrecursorOutputCols.RT_FWHM,
    "fwhm_mobility": PrecursorOutputCols.MOBILITY_FWHM,
    "channel": PrecursorOutputCols.CHANNEL,
    "decoy": PrecursorOutputCols.DECOY,
    "pg": ProteinGroupOutputCols.NAME,
    "pg_lfq_intensity": ProteinGroupOutputCols.INTENSITY,
    "proteins": ProteinGroupOutputCols.PROTEINS,
    "genes": ProteinGroupOutputCols.GENES,
    "pg_master": ProteinGroupOutputCols.MASTER_PROTEIN,
    "pg_qval": ProteinGroupOutputCols.QVAL,
    "pg_qval_run": ProteinGroupOutputCols.QVAL_RUN,
    "pg_parsimony": ProteinGroupOutputCols.PARSIMONY,
    "pg_unique": ProteinGroupOutputCols.UNIQUE,
    "first_pass": PrecursorOutputCols.FIRST_PASS,
    "pg_first_pass": ProteinGroupOutputCols.FIRST_PASS,
    "run": OutputRawCols.NAME,
}
