"""Unit tests for the spectral library of the Rust backend."""

from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from alphabase.spectral_library.flat import SpecLibFlat
from alphadia_search_rs import DIAData, RtAdaptation
from alphadia_search_rs import SpecLibFlat as SpecLibFlatRust

from alphadia.calibration.estimator import CalibrationEstimator
from alphadia.constants.keys import CalibCols
from alphadia.workflow.peptidecentric.library_init import init_spectral_library
from alphadia.workflow.peptidecentric.rust.library import (
    RustSpectralLibrary,
    encode_sequences,
)

needs_ms1_library = pytest.mark.skipif(
    not hasattr(SpecLibFlatRust, "has_isotopes"),
    reason="needs an alphadia-search-rs release with the MS1 isotopes of the library",
)


def _flat_library(n_precursors: int = 40, n_fragments: int = 5) -> SpecLibFlat:
    """Flat library in memory with library columns only, in a random precursor order."""
    rng = np.random.default_rng(0)
    order = rng.permutation(n_precursors)
    precursor_df = pd.DataFrame(
        {
            "precursor_idx": order,
            "mz_library": rng.uniform(400.0, 1000.0, n_precursors),
            "rt_library": rng.uniform(0.0, 1.0, n_precursors),
            "nAA": rng.integers(7, 30, n_precursors),
            "charge": rng.integers(1, 4, n_precursors).astype(np.int8),
            "decoy": rng.integers(0, 2, n_precursors).astype(np.int8),
            "elution_group_idx": order // 2,
            "channel": np.where(order % 4 == 0, 4, 0),
            "flat_frag_start_idx": np.arange(n_precursors) * n_fragments,
            "flat_frag_stop_idx": np.arange(1, n_precursors + 1) * n_fragments,
            "sequence": [f"PEPTIDE{i}" for i in order],
            "proteins": [f"P{i % 7}" for i in order],
            "mods": [""] * n_precursors,
            "mod_sites": [""] * n_precursors,
        }
    )
    n = n_precursors * n_fragments
    fragment_df = pd.DataFrame(
        {
            "mz_library": rng.uniform(150.0, 1500.0, n).astype(np.float32),
            "intensity": rng.uniform(0.0, 1.0, n).astype(np.float32),
            "cardinality": np.ones(n, dtype=np.uint8),
            "charge": rng.integers(1, 3, n).astype(np.int8),
            "loss_type": np.zeros(n, dtype=np.int16),
            "number": rng.integers(1, 20, n).astype(np.uint32),
            "position": rng.integers(0, 20, n).astype(np.uint32),
            "type": rng.choice([98, 121], n).astype(np.int8),
        }
    )
    speclib = SpecLibFlat()
    speclib._precursor_df = precursor_df
    speclib._fragment_df = fragment_df
    speclib._protein_df = pd.DataFrame()
    return speclib


def _dia_data(rt_start: float, rt_stop: float, windows: list[tuple[float, float]]):
    """DIA data in the alphadia-search-rs format with one spectrum per window and cycle, RT in seconds."""
    n_windows = len(windows)
    n_cycles = 10
    n_spectra = n_windows * n_cycles
    cycle = np.zeros((1, n_windows, 1, 2), dtype=np.float32)
    cycle[0, :, 0, :] = windows
    rt_minutes = np.repeat(np.linspace(rt_start, rt_stop, n_cycles) / 60, n_windows)
    return DIAData.from_alpharaw(
        {
            "rt": rt_minutes.astype(np.float32),
            "isolation_lower_mz": np.tile(cycle[0, :, 0, 0], n_cycles),
            "isolation_upper_mz": np.tile(cycle[0, :, 0, 1], n_cycles),
            "peak_start_idx": np.arange(n_spectra, dtype=np.int64),
            "peak_stop_idx": np.arange(1, n_spectra + 1, dtype=np.int64),
        },
        {
            "mz": np.tile(cycle[0, :, 0, 0], n_cycles) + 1.0,
            "intensity": np.ones(n_spectra, dtype=np.float32),
        },
        cycle,
    )


def _fitted_estimators(batch: pd.DataFrame) -> dict[str, CalibrationEstimator]:
    """RT and m/z estimators fitted on simulated deviations of the precursors of `batch`."""
    rng = np.random.default_rng(1)
    estimators = {}
    for name, input_column, n_kernels, transform, deviation in [
        (
            "rt",
            "rt_library",
            6,
            None,
            lambda x: 0.01 * x + 5 + rng.normal(0, 3, len(x)),
        ),
        (
            "mz",
            "mz_library",
            2,
            1e6,
            lambda x: x * (3e-6 + rng.normal(0, 2e-6, len(x))),
        ),
    ]:
        estimator = CalibrationEstimator(
            name,
            n_kernels,
            transform,
            input_column,
            "observed",
            input_column.replace("library", "calibrated"),
        )
        values = batch[input_column].to_numpy()
        estimator.fit(
            pd.DataFrame(
                {input_column: values, "observed": values + deviation(values)}
            ),
            plot=False,
        )
        estimators[name] = estimator
    return estimators


def test_from_speclib_keeps_the_library_columns_and_the_annotations():
    # Given: an alphabase flat library
    speclib = _flat_library()

    # When: the library is converted
    library = RustSpectralLibrary.from_speclib(speclib)

    # Then: all precursor columns come back, ordered by precursor_idx, with the library values
    expected = speclib.precursor_df.sort_values("precursor_idx").reset_index(drop=True)
    precursor_df = library.get_precursor_df()
    assert sorted(precursor_df.columns) == sorted(expected.columns)
    pd.testing.assert_frame_equal(
        precursor_df[expected.columns], expected, check_dtype=False
    )
    assert library.rt_column == CalibCols.RT_LIBRARY
    assert library.num_targets == int((expected["decoy"] == 0).sum())


def test_from_speclib_without_channel_raises():
    # Given: a library without the precursor channels
    speclib = _flat_library()
    speclib._precursor_df = speclib.precursor_df.drop(columns="channel")

    # When: the library is converted
    with pytest.raises(KeyError) as missing_column_error:
        RustSpectralLibrary.from_speclib(speclib)

    # Then: the error names the channel column
    assert missing_column_error.match("channel")


def test_from_hdf_is_the_same_as_from_speclib(tmp_path):
    # Given: a flat library written by alphabase
    speclib = _flat_library()
    path = str(tmp_path / "speclib_flat.hdf")
    speclib.save_hdf(path)

    # When: the library is read from the file and converted from memory
    from_hdf = RustSpectralLibrary.from_hdf(path)
    from_speclib = RustSpectralLibrary.from_speclib(speclib)

    # Then: both libraries have the same precursors and the same number of fragments
    pd.testing.assert_frame_equal(
        from_hdf.get_precursor_df(), from_speclib.get_precursor_df(), check_like=True
    )
    assert from_hdf.num_fragments == from_speclib.num_fragments == 200


def test_get_precursor_df_returns_only_the_given_precursors_and_columns():
    # Given: a Rust library
    library = RustSpectralLibrary.from_speclib(_flat_library())

    # When: the table of some precursors and columns is requested
    precursor_df = library.get_precursor_df(
        np.array([7, 3, 7]), columns=["decoy", "sequence"]
    )

    # Then: the table has the unique precursors in ascending order and the requested columns
    assert precursor_df["precursor_idx"].tolist() == [3, 7]
    assert list(precursor_df.columns) == ["precursor_idx", "decoy", "sequence"]
    assert precursor_df["sequence"].tolist() == ["PEPTIDE3", "PEPTIDE7"]


def test_get_precursor_df_with_a_column_that_the_library_does_not_have_raises():
    # Given: a Rust library without the column pg_qval
    library = RustSpectralLibrary.from_speclib(_flat_library())

    # When: the table with the column pg_qval is requested
    # Then: the library raises a KeyError
    assert "pg_qval" not in library.columns
    with pytest.raises(KeyError, match="pg_qval"):
        library.get_precursor_df(columns=["decoy", "pg_qval"])


def test_uncalibrated_view_has_no_calibrated_columns_of_the_input_library():
    # Given: an input library with calibrated RT and m/z from an earlier search
    speclib = _flat_library()
    speclib._precursor_df[CalibCols.RT_CALIBRATED] = 1.0
    speclib._precursor_df[CalibCols.MZ_CALIBRATED] = 1.0

    # When: the Rust library is made from it
    library = RustSpectralLibrary.from_speclib(speclib)

    # Then: the uncalibrated view has no calibrated columns
    assert CalibCols.RT_CALIBRATED not in library.columns
    assert CalibCols.MZ_CALIBRATED not in library.columns


@pytest.mark.parametrize("channel_filter", [None, "4"])
def test_for_run_is_the_same_as_init_spectral_library(channel_filter):
    # Given: a library and DIA data that isolate only a part of the precursor m/z range
    speclib = _flat_library()
    dia_data = _dia_data(30.0, 1800.0, [(500.0, 650.0), (650.0, 800.5)])
    library = RustSpectralLibrary.from_speclib(speclib)
    channels = None if channel_filter is None else [int(channel_filter)]

    # When: the Python library and the Rust library are prepared for the run
    run_library = library.for_run(dia_data, channels)
    init_spectral_library(
        dia_data.cycle, dia_data.rt_values, MagicMock(), speclib, channel_filter
    )

    # Then: both have the same precursors with the same RT, and the library is not changed
    expected_df = speclib.precursor_df.sort_values("precursor_idx")
    precursor_df = run_library.get_precursor_df()
    assert 0 < len(expected_df) < library.num_precursors
    np.testing.assert_array_equal(
        precursor_df["precursor_idx"], expected_df["precursor_idx"]
    )
    np.testing.assert_allclose(
        precursor_df["rt_library"], expected_df["rt_library"], rtol=1e-6
    )
    assert library.num_precursors == 40


@pytest.mark.parametrize("is_calibrated", [True, False])
def test_calibrated_is_the_same_as_the_python_calibration(is_calibrated):
    # Given: a run library, a batch of it and calibration estimators fitted on the batch
    speclib = _flat_library(n_precursors=400)
    dia_data = _dia_data(30.0, 1800.0, [(400.0, 1000.0)])
    run_library = RustSpectralLibrary.from_speclib(speclib).for_run(dia_data)
    init_spectral_library(dia_data.cycle, dia_data.rt_values, MagicMock(), speclib)
    batch = speclib.precursor_df.sample(100, random_state=0).copy()
    estimators = _fitted_estimators(batch)

    suffix = "calibrated" if is_calibrated else "library"
    column_name_handler = MagicMock()
    column_name_handler.get_rt_column.return_value = f"rt_{suffix}"
    column_name_handler.get_precursor_mz_column.return_value = f"mz_{suffix}"
    column_name_handler.get_fragment_mz_column.return_value = f"mz_{suffix}"
    calibration_manager = MagicMock()
    calibration_manager.get_estimator.side_effect = lambda group, name: estimators[name]

    # When: the batch is calibrated
    calibrated = run_library.subset(batch["precursor_idx"].to_numpy()).calibrated(
        calibration_manager, column_name_handler
    )

    # Then: the search values are the values that the calibration manager writes to the Python library
    assert calibrated.num_precursors == 100
    assert calibrated.rt_column == f"rt_{suffix}"
    precursor_df = calibrated.get_precursor_df(columns=[f"rt_{suffix}", f"mz_{suffix}"])
    expected_df = batch.sort_values("precursor_idx")
    if is_calibrated:
        estimators["rt"].predict(expected_df)
        estimators["mz"].predict(expected_df)
    for column in [f"rt_{suffix}", f"mz_{suffix}"]:
        np.testing.assert_allclose(
            precursor_df[column], expected_df[column], rtol=1e-6, err_msg=column
        )


def test_rust_optimization_lock_batches_whole_elution_groups():
    from alphadia.workflow.peptidecentric.rust.optimization_lock import (
        RustOptimizationLock,
    )

    # Given: a library of 40 precursors in 20 elution groups of 2
    library = RustSpectralLibrary.from_speclib(_flat_library())
    config = {"calibration": {"optimization_lock_target": 5, "batch_size": 3}}

    # When: the optimization lock is created
    lock = RustOptimizationLock(library, config)

    # Then: the first batch holds both precursors of each of its 3 elution groups
    batch_df = lock.batch_library.get_precursor_df(columns=["elution_group_idx"])
    assert len(lock._elution_group_order) == 20
    assert set(batch_df["elution_group_idx"]) == set(lock._elution_group_order[:3])
    assert len(batch_df) == 6


def _with_isotopes(speclib: SpecLibFlat) -> SpecLibFlat:
    """`speclib` with three isotope abundances per precursor."""
    for k, abundance in enumerate([1.0, 0.5, 0.2]):
        speclib._precursor_df[f"i_{k}"] = abundance
    return speclib


@needs_ms1_library
def test_from_speclib_and_from_hdf_take_the_isotope_abundances(tmp_path):
    # Given: alphabase flat libraries with and without isotope abundances
    with_isotopes = _with_isotopes(_flat_library())
    path = str(tmp_path / "speclib_flat.hdf")
    with_isotopes.save_hdf(path)

    # When: the libraries are converted
    # Then: only the library with isotopes has them, from memory and from the file
    assert RustSpectralLibrary.from_speclib(with_isotopes).has_isotopes
    assert RustSpectralLibrary.from_hdf(path).has_isotopes
    assert not RustSpectralLibrary.from_speclib(_flat_library()).has_isotopes


def test_calibrated_mobility_is_the_python_calibration_of_the_library_mobility():
    # Given: a library with ion mobility and a mobility estimator fitted on simulated deviations
    rng = np.random.default_rng(2)
    speclib = _flat_library(n_precursors=200)
    speclib._precursor_df[CalibCols.MOBILITY_LIBRARY] = rng.uniform(
        0.7, 1.3, len(speclib.precursor_df)
    )
    library = RustSpectralLibrary.from_speclib(speclib)
    estimator = CalibrationEstimator(
        "mobility",
        2,
        None,
        CalibCols.MOBILITY_LIBRARY,
        "observed",
        CalibCols.MOBILITY_CALIBRATED,
    )
    mobility = speclib.precursor_df[CalibCols.MOBILITY_LIBRARY].to_numpy()
    estimator.fit(
        pd.DataFrame(
            {
                CalibCols.MOBILITY_LIBRARY: mobility,
                "observed": mobility + 0.02 + rng.normal(0, 0.005, len(mobility)),
            }
        ),
        plot=False,
    )
    column_name_handler = MagicMock()
    column_name_handler.get_rt_column.return_value = CalibCols.RT_LIBRARY
    column_name_handler.get_precursor_mz_column.return_value = CalibCols.MZ_LIBRARY
    column_name_handler.get_fragment_mz_column.return_value = CalibCols.MZ_LIBRARY
    column_name_handler.get_mobility_column.return_value = CalibCols.MOBILITY_CALIBRATED
    calibration_manager = MagicMock()
    calibration_manager.get_estimator.return_value = estimator

    # When: the library mobility is calibrated
    calibrated = library.calibrated(calibration_manager, column_name_handler)

    # Then: the search mobility is the value that the calibration manager writes to the Python library
    assert library.mobility_column == CalibCols.MOBILITY_LIBRARY
    assert calibrated.mobility_column == CalibCols.MOBILITY_CALIBRATED
    precursor_df = calibrated.get_precursor_df(columns=[CalibCols.MOBILITY_CALIBRATED])
    expected_df = speclib.precursor_df.sort_values("precursor_idx").copy()
    estimator.predict(expected_df)
    np.testing.assert_allclose(
        precursor_df[CalibCols.MOBILITY_CALIBRATED],
        expected_df[CalibCols.MOBILITY_CALIBRATED],
        rtol=1e-5,
    )


def _identifications(n: int) -> pd.DataFrame:
    """Identifications whose library RT is 3 s too early for each F in the sequence."""
    rng = np.random.default_rng(0)
    sequences = ["".join(rng.choice(list("ACDEFK"), 8)) for _ in range(n)]
    rt = np.linspace(0, 600, n)
    return pd.DataFrame(
        {
            "sequence": sequences,
            "rt_library": rt,
            "rt_observed": rt + 3.0 * np.array([s.count("F") for s in sequences]),
        }
    )


def test_encode_sequences_pads_with_zeros():
    # When
    encoded = encode_sequences(pd.Series(["AC", "ACD"]))

    # Then
    np.testing.assert_array_equal(encoded, [[65, 67, 0], [65, 67, 68]])


def test_with_adapted_rt_adapts_each_precursor_to_its_sequence():
    """Test that every precursor of a view gets the adaptation of its own sequence, also when the library is not
    sorted and the view does not hold all precursors."""
    # Given: an adaptation, and a view without the first precursors of an unsorted library
    df = _identifications(600)
    estimator = CalibrationEstimator(
        "rt", 6, None, "rt_library", "rt_observed", "rt_calibrated"
    )
    estimator.fit(df, plot=False)
    adaptation = RtAdaptation.fit(
        encode_sequences(df["sequence"]),
        estimator.predict(df, inplace=False).astype(np.float32),
        df["rt_observed"].to_numpy(np.float32),
    )
    speclib = _flat_library()
    phenylalanines = speclib.precursor_df["precursor_idx"].to_numpy() % 4
    speclib._precursor_df["sequence"] = [
        "A" * (8 - n) + "F" * n for n in phenylalanines
    ]
    speclib._precursor_df["rt_library"] = 300.0
    library = RustSpectralLibrary.from_speclib(speclib).subset(np.arange(10, 40))

    # When
    adapted = library.with_adapted_rt(estimator, adaptation)

    # Then: the RT follows the sequence, for targets and decoys, and is not calibrated yet
    table = adapted.get_precursor_df()
    first = table["rt_library"][table["precursor_idx"] % 4 == 0].iloc[0]
    expected = first + 3.0 * (table["precursor_idx"] % 4)
    np.testing.assert_allclose(table["rt_library"], expected, atol=0.7)
    assert adapted.rt_column == CalibCols.RT_LIBRARY
    assert (library.get_precursor_df()["rt_library"] == 300.0).all()
