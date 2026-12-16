from unittest.mock import patch

import h5py
import numpy as np
import pandas as pd
import pytest

from alphadia.exceptions import NotValidDiaDataError
from alphadia.raw_data import ztscan
from alphadia.raw_data.ztscan import (
    SciexZTScan,
    calibrate_q1,
    fwhm_ppm_from_resolution,
    is_ztscan_hdf,
    measure_mass_offset_ppm,
    measure_tof_peak_fwhm_ppm,
)

Q1_STEP = 0.6
N_POSITIONS = 700
N_CYCLES = 40
TRANSMISSION_FWHM = 2.8


def _transmission_centre(mz: np.ndarray | float) -> np.ndarray | float:
    """Q1 position at which the simulated quadrupole transmits `mz` best, minus `mz`."""
    return -1.6 + 0.0005 * (mz - 600.0)


def _simulate_run(
    n_peaks_per_block_and_cycle: int = 10,
    ions_per_peak: float = 400.0,
    q1_step: float = Q1_STEP,
    transmission_fwhm: float = TRANSMISSION_FWHM,
    everywhere: bool = False,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Simulate the MS2 spectra of a ZT Scan run that holds only unfragmented precursor peaks.

    The peaks lie where the standard sampling of the calibration reads them, or with `everywhere` over the whole Q1
    range and in every cycle.

    Every peak has a Gaussian transmission profile of `transmission_fwhm` along Q1, centred on its m/z plus
    `_transmission_centre`. Returns the spectra sorted by Q1 position then cycle, the peak arrays and the Q1 positions.
    """
    rng = np.random.default_rng(0)
    n_positions = int(N_POSITIONS * Q1_STEP / q1_step)
    n_block = ztscan.block_length(q1_step)
    positions = 400.0 + q1_step * np.arange(n_positions)
    sigma = transmission_fwhm / 2.3548
    offset_range = max(ztscan._MIN_RANGE_TH, ztscan._RANGE_STEPS * q1_step)
    peaks_by_spectrum: dict[tuple[int, int], list[tuple[float, float]]] = {}
    n_blocks, cycle_step = ztscan._N_BLOCKS, ztscan._CYCLE_STEP
    if everywhere:
        block_mz_range = (n_block - 1) * q1_step - 2 * offset_range
        n_blocks = int((n_positions - n_block - 10) * q1_step / block_mz_range) + 1
        cycle_step = 1
    block_starts = np.linspace(5, n_positions - n_block - 5, n_blocks).astype(int)
    for q0 in block_starts:
        mz_lower = positions[q0] + offset_range
        mz_upper = positions[q0 + n_block - 1] - offset_range
        for cycle in range(0, N_CYCLES, cycle_step):
            peak_mzs = np.float32(
                rng.uniform(mz_lower, mz_upper, n_peaks_per_block_and_cycle)
            )
            for peak_mz in peak_mzs:
                centre_position = peak_mz + _transmission_centre(peak_mz)
                for q in range(q0, q0 + n_block):
                    ions = (
                        ions_per_peak
                        * q1_step
                        / (sigma * np.sqrt(2 * np.pi))
                        * np.exp(-0.5 * ((positions[q] - centre_position) / sigma) ** 2)
                    )
                    if ions >= 0.01:
                        peaks_by_spectrum.setdefault((q, cycle), []).append(
                            (float(peak_mz), ions)
                        )

    rows, mz_values, ion_counts = [], [], []
    for q in range(n_positions):
        for cycle in range(N_CYCLES):
            peaks = sorted(peaks_by_spectrum.get((q, cycle), []))
            rows.append(
                {
                    "cycle": cycle,
                    "rt": cycle * 0.03,
                    "precursor_mz": positions[q],
                    "isolation_lower_mz": positions[q] - q1_step / 2,
                    "isolation_upper_mz": positions[q] + q1_step / 2,
                    "ms_level": 2,
                    "peak_start_idx": len(mz_values),
                    "peak_stop_idx": len(mz_values) + len(peaks),
                }
            )
            mz_values.extend(mz for mz, _ in peaks)
            ion_counts.extend(ions for _, ions in peaks)
    return (
        pd.DataFrame(rows),
        np.array(mz_values, dtype=np.float32),
        np.array(ion_counts, dtype=np.float32),
        positions,
    )


@pytest.fixture(scope="module")
def simulated_run():
    return _simulate_run()


def test_calibrate_q1_recovers_the_transmission_centre_and_width(simulated_run):
    """Test that the Q1 calibration recovers the centre against m/z and the FWHM of the transmission profile."""
    # Given: a run whose steps transmit a Gaussian of 2.8 Th FWHM around a centre that moves with m/z
    spectrum_df, mz_values, ion_counts, positions = simulated_run

    # When: Q1 is calibrated
    calibration = calibrate_q1(spectrum_df, mz_values, ion_counts, positions)

    # Then: the centre follows the simulated one. Away from the ends of the Q1 range, where the LOESS extrapolates.
    inner = slice(40, -40)
    # the centre of a step is the position that transmits m/z = position - centre, so it is evaluated there
    expected_centre = _transmission_centre(positions - calibration["centre"])
    np.testing.assert_allclose(
        calibration["centre"][inner], expected_centre[inner], atol=0.05
    )
    # and the profile has the simulated width, and the window of a step is its half-maximum range
    assert calibration["fwhm"] == pytest.approx(TRANSMISSION_FWHM, abs=0.15)
    assert calibration["step"] == pytest.approx(Q1_STEP)
    np.testing.assert_allclose(
        calibration["window_upper"] - calibration["window_lower"], calibration["fwhm"]
    )
    # a precursor at m/z m is transmitted best by the step at m + centre, which lies inside that step's window
    position = positions[350]
    mz = position - calibration["centre"][350]
    assert (
        position + calibration["window_lower"][350]
        < mz
        < position + calibration["window_upper"][350]
    )


def test_calibrate_q1_adapts_to_a_method_with_coarse_steps_and_a_wide_transmission():
    """Test that the calibration measures a transmission that is wider than its ranges would be for a 0.6 Th method."""
    # Given: a run with 1.44 Th steps whose steps transmit 7 Th (the single-cell method of H032_E388)
    spectrum_df, mz_values, ion_counts, positions = _simulate_run(
        q1_step=1.44, transmission_fwhm=7.0
    )

    # When: Q1 is calibrated
    calibration = calibrate_q1(spectrum_df, mz_values, ion_counts, positions)

    # Then: the full width is found, not a profile cut off at a fixed number of Th
    assert calibration["fwhm"] == pytest.approx(7.0, abs=0.35)
    inner = slice(40, -40)
    expected_centre = _transmission_centre(positions - calibration["centre"])
    np.testing.assert_allclose(
        calibration["centre"][inner], expected_centre[inner], atol=0.1
    )


def test_calibrate_q1_leaves_out_peaks_with_interference():
    """Test that peaks whose profile is pulled away by another ion at their m/z do not move the calibration."""
    # Given: a run in which one peak in ten has a second, displaced profile from another ion
    spectrum_df, mz_values, ion_counts, positions = _simulate_run()
    clean = calibrate_q1(spectrum_df, mz_values, ion_counts, positions)
    start = spectrum_df["peak_start_idx"].to_numpy()
    stop = spectrum_df["peak_stop_idx"].to_numpy()
    n_cycles = spectrum_df["cycle"].nunique()
    contaminated = ion_counts.copy()
    rng = np.random.default_rng(1)
    interfered_mz = set(rng.choice(np.unique(mz_values), len(np.unique(mz_values)) // 10, replace=False))
    for row in range(len(start) - 3 * n_cycles):
        for i in range(start[row], stop[row]):
            if mz_values[i] in interfered_mz:
                # the same m/z, three Q1 steps further on, gets a copy of the signal
                later = row + 3 * n_cycles
                hit = np.flatnonzero(mz_values[start[later] : stop[later]] == mz_values[i])
                if len(hit):
                    contaminated[start[later] + hit[0]] += 0.8 * ion_counts[i]

    # When: Q1 is calibrated on the contaminated run
    calibration = calibrate_q1(spectrum_df, mz_values, contaminated, positions)

    # Then: peaks were left out and the centre stays where it is without the interference
    assert calibration["n_outliers"] > 0
    inner = slice(40, -40)
    np.testing.assert_allclose(
        calibration["centre"][inner], clean["centre"][inner], atol=0.08
    )


def test_calibrate_q1_raises_with_too_few_peaks():
    """Test that a run with too few unfragmented precursor peaks is not calibrated."""
    # Given: a run with a tenth of the peaks a calibration needs
    spectrum_df, mz_values, ion_counts, positions = _simulate_run(
        n_peaks_per_block_and_cycle=1
    )

    # When / Then
    with pytest.raises(NotValidDiaDataError, match="too few to calibrate Q1"):
        calibrate_q1(spectrum_df, mz_values, ion_counts, positions)


def test_measure_tof_peak_fwhm_ppm_recovers_the_peak_width():
    """Test that the TOF peak width is read from the pooled profile of moderate peaks, at m/z 500."""
    # Given: profile spectra of Gaussian peaks of about 60 ions that are 20 ppm wide at m/z 500 and constant in flight
    # time (their width in ppm falls with sqrt(m/z)), on a grid whose step grows with sqrt(m/z)
    fwhm_ppm = 20.0
    peak_mzs = np.array([300.0, 450.0, 600.0, 750.0, 900.0, 1050.0])
    grid = (np.sqrt(250.0) + 2.0e-5 * np.arange(1_000_000)) ** 2
    spectrum_mz, spectrum_ions = [], []
    for peak_mz in peak_mzs:
        sigma = peak_mz * fwhm_ppm * np.sqrt(500.0 / peak_mz) * 1e-6 / 2.3548
        near = grid[np.abs(grid - peak_mz) < 4 * sigma]
        ions = 5.0 * np.exp(-0.5 * ((near - peak_mz) / sigma) ** 2)
        spectrum_mz.append(near[ions >= 0.05])
        spectrum_ions.append(ions[ions >= 0.05])
    spectrum_mz = np.concatenate(spectrum_mz).astype(np.float32)
    spectrum_ions = np.concatenate(spectrum_ions).astype(np.float32)
    n_spectra = 150
    n = len(spectrum_mz)
    spectrum_df = pd.DataFrame(
        {
            "peak_start_idx": n * np.arange(n_spectra),
            "peak_stop_idx": n * (np.arange(n_spectra) + 1),
        }
    )

    # When: the width is measured
    measured, n_peaks = measure_tof_peak_fwhm_ppm(
        spectrum_df, np.tile(spectrum_mz, n_spectra), np.tile(spectrum_ions, n_spectra)
    )

    # Then: it is the simulated width at m/z 500
    assert n_peaks > 0
    assert measured == pytest.approx(fwhm_ppm, rel=0.08)


def test_measure_tof_peak_fwhm_ppm_reads_a_sparse_run_in_full():
    """Test that a run whose spectra hold too few samples for the standard sample is measured on all its spectra."""
    # Given: 3,000 spectra with a single peak of 20 ppm FWHM each, far fewer samples than a spectrum of the standard
    # sample needs
    fwhm_ppm = 20.0
    peak_mzs = np.array([300.0, 450.0, 600.0, 750.0, 900.0, 1050.0])
    grid = (np.sqrt(250.0) + 2.0e-5 * np.arange(1_000_000)) ** 2
    rng = np.random.default_rng(0)
    mz_values, ion_counts, start = [], [], [0]
    for i in range(3000):
        peak_mz = peak_mzs[i % len(peak_mzs)] * (1 + rng.uniform(-2e-5, 2e-5))
        sigma = peak_mz * fwhm_ppm * np.sqrt(500.0 / peak_mz) * 1e-6 / 2.3548
        near = grid[np.abs(grid - peak_mz) < 4 * sigma]
        ions = 20.0 * np.exp(-0.5 * ((near - peak_mz) / sigma) ** 2)
        mz_values.append(near[ions >= 0.05])
        ion_counts.append(ions[ions >= 0.05])
        start.append(start[-1] + len(mz_values[-1]))
    assert max(len(m) for m in mz_values) < ztscan._FWHM_MIN_SAMPLES_PER_SPECTRUM
    spectrum_df = pd.DataFrame({"peak_start_idx": start[:-1], "peak_stop_idx": start[1:]})

    # When: the width is measured
    measured, n_peaks = measure_tof_peak_fwhm_ppm(
        spectrum_df,
        np.concatenate(mz_values).astype(np.float32),
        np.concatenate(ion_counts).astype(np.float32),
    )

    # Then: it is the simulated width, from the peaks of the whole run
    assert n_peaks >= ztscan._FWHM_MIN_PEAKS
    assert measured == pytest.approx(fwhm_ppm, rel=0.08)


def test_is_ztscan_hdf_detects_the_ion_count_dataset(tmp_path):
    """Test that only an HDF with ions per Q1 step counts as a ZT Scan file."""
    # Given: an alpharaw HDF with intensities and a de-summed ZT Scan HDF with ion counts
    alpharaw_path, ztscan_path = tmp_path / "alpharaw.hdf", tmp_path / "ztscan.hdf"
    with h5py.File(alpharaw_path, "w") as hdf:
        hdf["ms_data/peak_df/intensity"] = np.zeros(3, dtype=np.float32)
    with h5py.File(ztscan_path, "w") as hdf:
        hdf["ms_data/peak_df/ion_count"] = np.zeros(3, dtype=np.float32)

    # When / Then
    assert not is_ztscan_hdf(str(alpharaw_path))
    assert is_ztscan_hdf(str(ztscan_path))


@pytest.mark.parametrize(
    ("q1_window", "expected_lower", "expected_upper"),
    [
        ([-0.5, 2.5], -0.5, 2.5),
        ("-0.5,2.5", -0.5, 2.5),
        ("file", -Q1_STEP / 2, Q1_STEP / 2),
    ],
)
def test_sciex_ztscan_sets_the_isolation_windows_of_the_steps(
    simulated_run, q1_window, expected_lower, expected_upper
):
    """Test that fixed offsets replace the isolation windows of the file, and that "file" keeps them."""
    # Given: a run in acquisition order
    spectrum_df, mz_values, ion_counts, _ = simulated_run
    spectrum_df = spectrum_df.sort_values(["cycle", "precursor_mz"]).reset_index(
        drop=True
    )
    peak_df = pd.DataFrame({"mz": mz_values, "intensity": ion_counts})

    # When: the run is loaded
    with (
        patch.object(SciexZTScan, "_read", return_value=(spectrum_df.copy(), peak_df)),
        patch.object(ztscan, "measure_tof_peak_fwhm_ppm", return_value=(16.0, 100)),
        patch.object(SciexZTScan, "_preprocess_raw_data"),
    ):
        dia_data = SciexZTScan("run.hdf", q1_window=q1_window)

    # Then: every step has the requested window around its Q1 position
    np.testing.assert_allclose(
        dia_data.spectrum_df["isolation_lower_mz"] - dia_data.spectrum_df["precursor_mz"],
        expected_lower,
    )
    np.testing.assert_allclose(
        dia_data.spectrum_df["isolation_upper_mz"] - dia_data.spectrum_df["precursor_mz"],
        expected_upper,
    )
    assert dia_data.q1_step == pytest.approx(Q1_STEP)
    assert dia_data.tof_peak_fwhm_ppm == 16.0
    assert dia_data.q1_calibration is None


def test_sciex_ztscan_calibrates_the_isolation_windows_on_the_run(simulated_run):
    """Test that "auto" sets the window of every step to the half-maximum range of its transmission profile."""
    # Given: a run in acquisition order
    spectrum_df, mz_values, ion_counts, positions = simulated_run
    spectrum_df = spectrum_df.sort_values(["cycle", "precursor_mz"]).reset_index(
        drop=True
    )
    peak_df = pd.DataFrame({"mz": mz_values, "intensity": ion_counts})

    # When: the run is loaded
    with (
        patch.object(SciexZTScan, "_read", return_value=(spectrum_df.copy(), peak_df)),
        patch.object(ztscan, "measure_tof_peak_fwhm_ppm", return_value=(16.0, 100)),
        patch.object(SciexZTScan, "_preprocess_raw_data"),
    ):
        dia_data = SciexZTScan("run.hdf", q1_window="auto")

    # Then: the windows are as wide as the transmission profile and contain the m/z the step transmits best
    calibration = dia_data.q1_calibration
    width = (
        dia_data.spectrum_df["isolation_upper_mz"]
        - dia_data.spectrum_df["isolation_lower_mz"]
    )
    np.testing.assert_allclose(width, calibration["fwhm"])
    middle_step = dia_data.spectrum_df[
        dia_data.spectrum_df["precursor_mz"] == positions[350]
    ].iloc[0]
    best_transmitted_mz = positions[350] - calibration["centre"][350]
    assert (
        middle_step["isolation_lower_mz"]
        < best_transmitted_mz
        < middle_step["isolation_upper_mz"]
    )


def test_sciex_ztscan_takes_the_reference_calibration_only_when_it_cannot_calibrate_itself(
    simulated_run,
):
    """Test that a run with too few peaks takes the calibration of the reference run, and a run with enough does not."""
    spectrum_df, mz_values, ion_counts, positions = simulated_run
    spectrum_df = spectrum_df.sort_values(["cycle", "precursor_mz"]).reset_index(
        drop=True
    )
    peak_df = pd.DataFrame({"mz": mz_values, "intensity": ion_counts})
    # a run of the same method with hardly any signal: a hundredth of the ions
    weak_peak_df = pd.DataFrame({"mz": mz_values, "intensity": ion_counts / 100})

    def read(path):
        return (spectrum_df.copy(), weak_peak_df if path == "weak.hdf" else peak_df)

    with (
        patch.object(SciexZTScan, "_read", side_effect=read) as mock_read,
        patch.object(ztscan, "measure_tof_peak_fwhm_ppm", return_value=(16.0, 100)),
        patch.object(SciexZTScan, "_preprocess_raw_data"),
    ):
        # When: a weak run and a strong run are loaded with a reference
        weak = SciexZTScan("weak.hdf", q1_calibration_from="reference.hdf")
        n_reads_weak = mock_read.call_count
        strong = SciexZTScan("strong.hdf", q1_calibration_from="reference.hdf")
        n_reads_strong = mock_read.call_count - n_reads_weak
        # and without a reference the weak run is an error
        with pytest.raises(NotValidDiaDataError, match="too few to calibrate Q1"):
            SciexZTScan("weak.hdf")

    # Then: only the weak run read the reference, and both have the same window
    assert n_reads_weak == 2
    assert n_reads_strong == 1
    np.testing.assert_allclose(
        weak.q1_calibration["window_lower"], strong.q1_calibration["window_lower"]
    )


def test_fwhm_ppm_from_resolution_scales_to_the_reference_mz():
    """Test that a resolving power at one m/z gives 1e6 / R ppm there, scaled with 1 / sqrt(m/z) to m/z 500."""
    # Given / When: the ZenoTOF 8600 spec and a spec quoted at the reference m/z itself
    at_829 = fwhm_ppm_from_resolution(42000, 829)
    at_500 = fwhm_ppm_from_resolution(50000, 500)

    # Then
    assert at_829 == pytest.approx(1e6 / 42000 * np.sqrt(829 / 500))
    assert at_829 == pytest.approx(30.66, abs=0.01)
    assert at_500 == pytest.approx(20.0)


def test_sciex_ztscan_takes_the_instrument_resolution_only_when_the_width_cannot_be_measured(
    simulated_run,
):
    """Test that a run without enough isolated TOF peaks takes the spec width, a measurable run its own width, and
    that without a spec the unmeasurable run is an error."""
    spectrum_df, mz_values, ion_counts, _ = simulated_run
    spectrum_df = spectrum_df.sort_values(["cycle", "precursor_mz"]).reset_index(
        drop=True
    )
    peak_df = pd.DataFrame({"mz": mz_values, "intensity": ion_counts})
    too_few = NotValidDiaDataError("No ion class with 200 isolated TOF peaks")

    def load(measure, **kwargs):
        with (
            patch.object(
                SciexZTScan, "_read", return_value=(spectrum_df.copy(), peak_df)
            ),
            patch.object(ztscan, "measure_tof_peak_fwhm_ppm", **measure),
            patch.object(SciexZTScan, "_preprocess_raw_data"),
        ):
            return SciexZTScan("run.hdf", q1_window="file", **kwargs)

    # When: an unmeasurable and a measurable run are loaded with the 8600 spec
    blank = load({"side_effect": too_few}, tof_resolution=[42000, 829])
    sample = load({"return_value": (13.0, 5000)}, tof_resolution=[42000, 829])

    # Then: the blank has the spec width, the sample its own
    assert blank.tof_peak_fwhm_ppm == pytest.approx(
        fwhm_ppm_from_resolution(42000, 829)
    )
    assert sample.tof_peak_fwhm_ppm == 13.0
    # and without a spec the blank stops
    with pytest.raises(NotValidDiaDataError, match="isolated TOF peaks"):
        load({"side_effect": too_few})


def test_calibrate_q1_takes_weaker_peaks_when_strong_ones_are_too_few():
    """Test that a run without enough peaks of 150 ions is calibrated on peaks of fewer ions."""
    # Given: a run whose peaks hold about 100 ions each
    spectrum_df, mz_values, ion_counts, positions = _simulate_run(ions_per_peak=100.0)

    # When: Q1 is calibrated
    calibration = calibrate_q1(spectrum_df, mz_values, ion_counts, positions)

    # Then: the next ion threshold is used and the transmission is still measured
    assert calibration["min_ions"] == 75
    assert calibration["fwhm"] == pytest.approx(TRANSMISSION_FWHM, abs=0.15)


def test_calibrate_q1_on_a_method_with_fine_steps_and_a_narrow_transmission():
    """Test that a 1 Th method with 0.25 Th steps is calibrated: its blocks of Q1 steps have to be longer in steps."""
    # Given: a run with 0.25 Th steps whose steps transmit 1.2 Th
    spectrum_df, mz_values, ion_counts, positions = _simulate_run(
        q1_step=0.25, transmission_fwhm=1.2, n_peaks_per_block_and_cycle=10
    )

    # When: Q1 is calibrated
    calibration = calibrate_q1(spectrum_df, mz_values, ion_counts, positions)

    # Then
    assert calibration["fwhm"] == pytest.approx(1.2, abs=0.1)
    assert ztscan.block_length(0.25) > ztscan._BLOCK



def _reference_ion_run(
    offset_ppm: float,
    ions_per_spectrum: float = 2.0,
    interferer: tuple[str, float] | None = None,
    n_cycles: int = 60,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Simulate MS2 spectra holding the reference ions of `ztscan.MASS_REFERENCE_IONS`, shifted by `offset_ppm`.

    Every ion is a Gaussian TOF peak (13 ppm FWHM at m/z 500) in the spectra that can hold it, on top of ions spread
    evenly over +-150 ppm. `interferer` = (ion name, ppm): a stronger unrelated peak next to that ion.
    """
    rng = np.random.default_rng(1)
    positions = 360.0 + 0.8 * np.arange(250)
    rows, mzs, ions = [], [], []
    n_peaks = 0
    for position in positions:
        for cycle in range(n_cycles):
            spectrum_mz = []
            for name, mz, transmitted_mz in ztscan.MASS_REFERENCE_IONS:
                if transmitted_mz is not None and not (
                    position - 1.5 <= transmitted_mz <= position + 1.5
                ):
                    continue
                sigma_ppm = 13.0 * np.sqrt(500.0 / mz) / 2.3548
                n_ions = rng.poisson(ions_per_spectrum * (1 if transmitted_mz is None else 20))
                deviations = [rng.normal(offset_ppm, sigma_ppm, n_ions)]
                deviations.append(rng.uniform(-150, 150, rng.poisson(0.2)))
                if interferer is not None and interferer[0] == name:
                    deviations.append(rng.normal(interferer[1], sigma_ppm, 5 * n_ions))
                spectrum_mz.append(mz * (1 + np.concatenate(deviations) * 1e-6))
            spectrum_mz = np.sort(np.concatenate(spectrum_mz))
            rows.append((position, cycle, position - 1.5, position + 1.5, n_peaks, n_peaks + len(spectrum_mz)))
            n_peaks += len(spectrum_mz)
            mzs.append(spectrum_mz)
            ions.append(np.ones(len(spectrum_mz)))
    spectrum_df = pd.DataFrame(
        rows,
        columns=["precursor_mz", "cycle", "isolation_lower_mz", "isolation_upper_mz",
                 "peak_start_idx", "peak_stop_idx"],
    )  # fmt: skip
    return spectrum_df, np.concatenate(mzs), np.concatenate(ions).astype(np.float32)


@pytest.mark.parametrize("offset_ppm", [-45.0, 0.0, 30.0])
def test_measure_mass_offset_ppm_recovers_the_offset_of_the_run(offset_ppm):
    """Test that the offset of the fragment m/z scale is read from the reference ions, far outside a 30 ppm window too."""
    # Given: a run whose reference ions all lie `offset_ppm` from their true m/z
    spectrum_df, mz_values, ion_counts = _reference_ion_run(offset_ppm)

    # When
    offset, table = measure_mass_offset_ppm(spectrum_df, mz_values, ion_counts, 13.0)

    # Then: every reference ion is found at the offset
    assert offset == pytest.approx(offset_ppm, abs=1.5)
    assert table["used"].all()
    np.testing.assert_allclose(table["offset_ppm"], offset_ppm, atol=3.0)


def test_measure_mass_offset_ppm_drops_a_reference_ion_with_an_interfering_species():
    """Test that an ion whose strongest neighbour is another species does not move the offset."""
    # Given: a run at -40 ppm with a five times stronger unrelated peak 90 ppm above y1 R
    spectrum_df, mz_values, ion_counts = _reference_ion_run(-40.0, interferer=("y1 R", 50.0))

    # When
    offset, table = measure_mass_offset_ppm(spectrum_df, mz_values, ion_counts, 13.0)

    # Then: y1 R reads the interferer and is not used; the others give the offset
    y1_r = table.set_index("ion").loc["y1 R"]
    assert y1_r["offset_ppm"] == pytest.approx(50.0, abs=3.0)
    assert not y1_r["used"]
    assert table["used"].sum() == len(table) - 1
    assert offset == pytest.approx(-40.0, abs=1.5)


def test_measure_mass_offset_ppm_gives_no_offset_without_enough_reference_ions():
    """Test that a run with too few ions of the reference species gives no offset rather than a guess."""
    # Given: a near-empty run
    spectrum_df, mz_values, ion_counts = _reference_ion_run(-40.0, ions_per_spectrum=0.002, n_cycles=10)

    # When
    offset, table = measure_mass_offset_ppm(spectrum_df, mz_values, ion_counts, 13.0)

    # Then
    assert offset is None
    assert not table["used"].any()


def test_calibrate_q1_reads_a_weak_run_in_full():
    """Test that a run with too few peaks in the standard sampling is calibrated on all its Q1 range and cycles."""
    # Given: a run whose peaks hold about 25 ions each, two per block and cycle over the whole run
    spectrum_df, mz_values, ion_counts, positions = _simulate_run(
        n_peaks_per_block_and_cycle=2, ions_per_peak=25.0, everywhere=True
    )

    # When: Q1 is calibrated
    calibration = calibrate_q1(spectrum_df, mz_values, ion_counts, positions)

    # Then: the dense sampling with the lowest ion threshold is used and the transmission is still measured
    assert calibration["sampling"] == "dense"
    assert calibration["min_ions"] == 20
    assert calibration["n_peaks"] >= ztscan.MIN_PEAKS_FOR_Q1_CALIBRATION
    assert calibration["fwhm"] == pytest.approx(TRANSMISSION_FWHM, abs=0.2)
    inner = slice(60, -60)
    np.testing.assert_allclose(
        calibration["centre"][inner], _transmission_centre(positions[inner] - calibration["centre"][inner]), atol=0.1
    )


def test_calibrate_q1_keeps_the_standard_sampling_when_it_is_enough(simulated_run):
    """Test that a run with enough peaks is not read in full."""
    # Given / When
    calibration = calibrate_q1(*simulated_run)

    # Then
    assert calibration["sampling"] == "standard"

