"""Internal constants."""

from alphadia.constants.keys import SearchTolerance

FIGURES_FOLDER_NAME = "figures"

NUM_FEATURES = 46
MAX_FRAGMENT_MZ_TOLERANCE = 200


class CalibrationLoop:
    """Constants of the calibration loop and its phases, see `OptimizationHandler.search_parameter_optimization`."""

    # An identification is a target precursor below this q-value.
    IDENTIFICATION_FDR = 0.01
    # Warm-up: calibrate as soon as the lock holds this number of identifications. Then grow the lock with the
    # calibrated tolerances until it reaches calibration.optimization_lock_target.
    WARM_UP_MIN_IDENTIFICATIONS = 100
    # Warm-up: a tolerance shrinks by at most this factor per round.
    WARM_UP_MAX_SHRINK = 2
    # The tolerances cover this central interval of the calibrated residuals of the identifications ...
    TOLERANCE_QUANTILE = 0.99
    # ... times this factor. Only automatic parameters use the factor. Targeted parameters take their target.
    # The calibration rounds search RT 3 times wider than the identifications, so that the last search shows the tail of
    # the true matches. The main search takes `RT_TOLERANCE_SCALES` times the scale of the true matches.
    TOLERANCE_FACTOR = {
        SearchTolerance.MS2_ERROR: 1.2,
        SearchTolerance.MS1_ERROR: 1.2,
        SearchTolerance.RT_ERROR: 3.0,
        SearchTolerance.MOBILITY_ERROR: 1.2,
    }
    # The RT tolerance of the main search is this multiple of the scale of the RT distribution of the true matches, see
    # `TrueMatchDistribution.core_interval`. The scale is stable between replicates. A quantile of the fitted
    # distribution is not, because it follows the fitted degrees of freedom. The median ratio of the 99% interval to
    # the scale was 3.1 on the benchmark sets, but 3.1 lost about 2% of the identifications on 22 min gradients, whose
    # tail holds true matches, and 4 still lost about 1% on the runs with the heaviest tails.
    RT_TOLERANCE_SCALES = 5.0
    # MS2 tolerance in ppm for timsTOF data. It replaces `search.target_ms2_tolerance`. timsTOF fragment peaks are not
    # centroided, so calibration measures the peak width and sets the tolerance too small.
    TIMSTOF_MS2_TOLERANCE = 15.0
    # The RT tolerance of the main search spans at least this number of DIA cycles, so that it covers the sampling of
    # the elution peak even when the RT prediction is near perfect, as in an MBR step.
    MIN_RT_TOLERANCE_CYCLES = 10
    # The true match interval needs at least this expected number of true matches, the sum of 1 - PEP.
    MIN_EXPECTED_TRUE_MATCHES = 3
    # The classifier is refit on the last search at most this number of times, see `_converge_classifier`.
    MAX_CLASSIFIER_REFITS = 10
    # Converge: the tolerances converged when no tolerance changes by more than this share between rounds.
    CONVERGENCE_THRESHOLD = 0.1
    # Stop when the identification rate of a round is more than this share below the best checkpoint.
    MAX_IDENTIFICATION_LOSS = 0.05
    # The loss must exceed `MAX_IDENTIFICATION_LOSS` by this number of standard deviations of the counting noise of the
    # two rates. A warm-up round holds a few hundred identifications, whose count alone varies by several percent.
    IDENTIFICATION_LOSS_SIGMAS = 2.0
    # Function evaluations of a likelihood fit of the true matches. The default of scipy, 200 per parameter, ends
    # about one fit in ten of the MS1 residuals before it converged.
    MAX_FIT_EVALUATIONS = 4000


class PeakGroupScoreCutoff:
    """The minimum peak group score of the main search of the python backend is a factor times a low percentile of the
    scores of the calibration identifications, see `peak_parameters`. The rust backend uses `CandidateSelection`."""

    FACTOR = 0.99
    PERCENTILE = 1
    # With `search.optimized_peak_group_score`, a higher cutoff saves memory and runtime at a small loss of precursors.
    MEMORY_SAVING_FACTOR = 0.95
    MEMORY_SAVING_PERCENTILE = 3


class CandidateSelection:
    """The main search of the rust backend keeps the candidates down to a q-value of the selection score, see
    `alphadia_search_rs.QValueSelection`."""

    MAX_Q_VALUE = 0.95
    # With `search.optimized_peak_group_score`, a stricter q-value and a cap on the share of kept candidates save memory
    # and runtime at a small loss of precursors. The q-value 0.90 keeps about half the candidates of 0.95 on HeLa at the
    # same precursors. The cap bounds the files where every candidate is kept (plasma: 0.6 lost 2 % of the precursors
    # for 28 % less memory, 0.4 lost 8 %).
    MEMORY_SAVING_MAX_Q_VALUE = 0.90
    MEMORY_SAVING_MAX_SHARE_OF_CANDIDATES = 0.6
