use numpy::ndarray::{Array1, Array4, Axis};
use numpy::{PyArray1, PyArray4, PyReadonlyArray4};
use pyo3::exceptions::PyValueError;
use pyo3::types::PyDict;
use pyo3::{prelude::*, Bound};
use rayon::prelude::*;

mod ms1_data;
use crate::mz_index::MZIndex;
use crate::quadrupole_observation::QuadrupoleObservation;
use crate::rt_index::RTIndex;
use crate::traits::MobilityFilter;
use crate::utils::dict_array;
pub use ms1_data::Ms1Data;

const SECONDS_PER_MINUTE: f32 = 60.0;

/// DIAData structure using optimized memory layout for peptide-centric querying.
///
/// The walkthrough below — terminology, the spectrum-centric to m/z-centric transformation and a
/// traced example — is maintained in `src/dia_data/DOCS.md` and included from there.
#[doc = include_str!("DOCS.md")]
#[pyclass]
pub struct DIAData {
    /// retention time of each DIA cycle (of its first spectrum) and the mean cycle time
    pub rt_index: RTIndex,
    /// one observation per MS2 isolation window, in the order of the scans of the DIA cycle, with peaks indexed by cycle
    pub quadrupole_observations: Vec<QuadrupoleObservation>,
    /// retention time of each MS2 spectrum in seconds, [n_spectra]
    pub rt_values: Array1<f32>,
    /// MS2 isolation windows of the scans of the DIA cycle, (1, cycle_len, n, 2), as alphaDIA passes it
    pub cycle: Array4<f32>,
    /// MS1 survey scans on their own time axis; None if the run has none
    pub ms1: Option<Ms1Data>,
}

impl Default for DIAData {
    fn default() -> Self {
        Self::new()
    }
}

#[pymethods]
impl DIAData {
    #[new]
    pub fn new() -> Self {
        Self {
            rt_index: RTIndex::new(),
            quadrupole_observations: Vec::new(),
            rt_values: Array1::zeros((0,)),
            cycle: Array4::zeros((0, 0, 0, 0)),
            ms1: None,
        }
    }

    /// Builds the DIA data from the columns of the alpharaw `spectrum_df` and `peak_df`, see `build_from_run`.
    ///
    /// `spectra` holds `rt` in minutes, `isolation_lower_mz` and `isolation_upper_mz` as float32 and
    /// `peak_start_idx` and `peak_stop_idx` as int64. `peaks` holds `mz` and `intensity` as float32. Other keys are
    /// ignored. The columns are only read during the call, so the caller can drop them afterwards.
    ///
    /// Raises `ValueError` if a column is missing or has another type, or if `build_from_run` fails. Raises
    /// `TypeError` if a column is not contiguous.
    #[staticmethod]
    pub fn from_alpharaw(
        spectra: &Bound<'_, PyDict>,
        peaks: &Bound<'_, PyDict>,
        cycle: PyReadonlyArray4<'_, f32>,
    ) -> PyResult<Self> {
        let (s, p) = ("spectrum", "peak");
        let rt_minutes = dict_array::<f32>(spectra, s, "rt")?;
        let isolation_lower = dict_array::<f32>(spectra, s, "isolation_lower_mz")?;
        let isolation_upper = dict_array::<f32>(spectra, s, "isolation_upper_mz")?;
        let peak_start = dict_array::<i64>(spectra, s, "peak_start_idx")?;
        let peak_stop = dict_array::<i64>(spectra, s, "peak_stop_idx")?;
        let mz = dict_array::<f32>(peaks, p, "mz")?;
        let intensity = dict_array::<f32>(peaks, p, "intensity")?;
        Self::build_from_run(
            cycle.as_array().to_owned(),
            rt_minutes.as_array().mapv(|rt| rt * SECONDS_PER_MINUTE),
            isolation_lower.as_slice()?,
            isolation_upper.as_slice()?,
            peak_start.as_slice()?,
            peak_stop.as_slice()?,
            mz.as_slice()?,
            intensity.as_slice()?,
        )
        .map_err(PyValueError::new_err)
    }

    #[getter]
    pub fn num_observations(&self) -> usize {
        self.quadrupole_observations.len()
    }

    pub fn get_valid_observations(&self, precursor_mz: f32) -> Vec<usize> {
        let mut valid_observations = Vec::new();
        for (i, obs) in self.quadrupole_observations.iter().enumerate() {
            if obs.isolation_window[0] <= precursor_mz && obs.isolation_window[1] > precursor_mz {
                valid_observations.push(i);
            }
        }
        valid_observations
    }

    /// Returns the memory footprint of the optimized DIAData structure in bytes.
    pub fn memory_footprint_bytes(&self) -> usize {
        let mut total_size = 0;

        // Size of RTIndex (MZIndex is global and not owned by this struct)
        total_size += self.rt_index.rt.len() * std::mem::size_of::<f32>();

        // Size of quadrupole_observations Vec overhead
        total_size += std::mem::size_of::<Vec<QuadrupoleObservation>>();

        // Size of each optimized QuadrupoleObservation
        for obs in &self.quadrupole_observations {
            total_size += obs.memory_footprint_bytes();
        }

        total_size += self
            .ms1
            .as_ref()
            .map_or(0, |ms1| ms1.memory_footprint_bytes());

        total_size
    }

    /// Returns the memory footprint in megabytes for easier reading.
    pub fn memory_footprint_mb(&self) -> f64 {
        self.memory_footprint_bytes() as f64 / (1024.0 * 1024.0)
    }

    #[getter]
    pub fn has_mobility(&self) -> bool {
        false
    }

    #[getter]
    pub fn has_ms1(&self) -> bool {
        self.ms1.is_some()
    }

    #[getter]
    pub fn mobility_values(&self) -> Vec<f32> {
        vec![1e-6, 0.0]
    }

    #[getter]
    pub fn rt_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        PyArray1::from_array(py, &self.rt_values)
    }

    #[getter]
    pub fn cycle<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray4<f32>> {
        PyArray4::from_array(py, &self.cycle)
    }

    /// Number of MS2 spectra per cycle.
    #[getter]
    pub fn cycle_len(&self) -> usize {
        self.cycle.shape()[1]
    }

    /// First and last RT of the run in seconds, (0, 0) without spectra.
    #[getter]
    pub fn rt_range(&self) -> (f32, f32) {
        match (self.rt_values.first(), self.rt_values.last()) {
            (Some(&first), Some(&last)) => (first, last),
            _ => (0.0, 0.0),
        }
    }

    /// Smallest and largest isolation window limit of the cycle; zeros are no limits. (0, 0) without limits.
    #[getter]
    pub fn mz_range(&self) -> (f32, f32) {
        self.cycle
            .iter()
            .copied()
            .filter(|&mz| mz > 0.0)
            .fold(None, |range: Option<(f32, f32)>, mz| {
                Some(range.map_or((mz, mz), |(lo, hi)| (lo.min(mz), hi.max(mz))))
            })
            .unwrap_or_default()
    }
}

impl DIAData {
    /// Builds the DIA data from MS2 spectra in acquisition order, without MS1 data.
    ///
    /// `cycle` has the shape `(1, cycle_len, n, 2)`: the MS2 isolation window `[lower, upper)` of
    /// each of the `cycle_len` spectra of a cycle. Spectrum `i` is scan `i % cycle_len` of cycle
    /// `i / cycle_len`. The last cycle can be incomplete. `rt_values` is the RT of each spectrum in
    /// seconds. The peaks of spectrum `i` are `peak_start_idx[i]..peak_stop_idx[i]` in `peak_mz` and
    /// `peak_intensity`. Use `build_from_run` for a run with MS1 scans.
    ///
    /// Returns `Err` if `cycle` is not a cycle of MS2 isolation windows, or if the peak columns do not
    /// agree with the spectra.
    pub fn build(
        cycle: Array4<f32>,
        rt_values: Array1<f32>,
        peak_start_idx: &[i64],
        peak_stop_idx: &[i64],
        peak_mz: &[f32],
        peak_intensity: &[f32],
    ) -> Result<Self, String> {
        check_cycle(&cycle)?;
        let num_spectra = rt_values.len();
        check_peak_ranges(
            num_spectra,
            peak_start_idx,
            peak_stop_idx,
            peak_mz.len(),
            peak_intensity.len(),
        )?;

        let cycle_len = cycle.shape()[1];
        let mz_index = MZIndex::global();
        let quadrupole_observations = (0..cycle_len)
            .into_par_iter()
            .map(|scan| {
                // Sorted by m/z bin, and by cycle within a bin, because a sort by bin is stable and
                // the spectra of a scan are visited cycle by cycle.
                let mut peaks: Vec<(usize, u16, f32)> = (scan..num_spectra)
                    .step_by(cycle_len)
                    .enumerate()
                    .flat_map(|(cycle_idx, spectrum)| {
                        (peak_start_idx[spectrum] as usize..peak_stop_idx[spectrum] as usize).map(
                            move |peak| {
                                let bin = mz_index.find_closest_index(peak_mz[peak]);
                                (bin, cycle_idx as u16, peak_intensity[peak])
                            },
                        )
                    })
                    .collect();
                peaks.sort_by_key(|&(bin, _, _)| bin);
                observation(
                    [cycle[[0, scan, 0, 0]], cycle[[0, scan, 0, 1]]],
                    (scan..num_spectra).step_by(cycle_len).len(),
                    &peaks,
                )
            })
            .collect();

        Ok(Self {
            rt_index: RTIndex::from_rt(rt_values.view(), cycle_len),
            quadrupole_observations,
            rt_values,
            cycle,
            ms1: None,
        })
    }

    /// Builds the DIA data from all spectra of a run in acquisition order, MS1 and MS2 scans mixed.
    ///
    /// `cycle` holds the MS2 scans of a cycle only. The k-th MS2 spectrum is scan `k % cycle_len` of cycle
    /// `k / cycle_len`, see `build`. The MS1 spectra (isolation window [-1, -1] in alpharaw) become `Ms1Data` on
    /// their own time axis, so their spacing does not need to fit the MS2 cycle.
    ///
    /// Returns `Err` if an MS2 spectrum has another isolation window than its scan of the cycle, or for the
    /// input errors of `build`.
    #[allow(clippy::too_many_arguments)]
    pub fn build_from_run(
        cycle: Array4<f32>,
        rt_values: Array1<f32>,
        isolation_lower_mz: &[f32],
        isolation_upper_mz: &[f32],
        peak_start_idx: &[i64],
        peak_stop_idx: &[i64],
        peak_mz: &[f32],
        peak_intensity: &[f32],
    ) -> Result<Self, String> {
        let num_spectra = rt_values.len();
        if isolation_lower_mz.len() != num_spectra || isolation_upper_mz.len() != num_spectra {
            return Err(format!(
                "rt and the isolation limits must have one length, got {num_spectra}, {} and {}",
                isolation_lower_mz.len(),
                isolation_upper_mz.len()
            ));
        }
        check_peak_ranges(
            num_spectra,
            peak_start_idx,
            peak_stop_idx,
            peak_mz.len(),
            peak_intensity.len(),
        )?;
        check_cycle(&cycle)?;
        let cycle_len = cycle.shape()[1];

        let (ms1_spectra, ms2_spectra): (Vec<usize>, Vec<usize>) =
            (0..num_spectra).partition(|&i| is_ms1_window(isolation_upper_mz[i]));
        for (k, &spectrum) in ms2_spectra.iter().enumerate() {
            let scan = k % cycle_len;
            let window = [isolation_lower_mz[spectrum], isolation_upper_mz[spectrum]];
            let scan_window = [cycle[[0, scan, 0, 0]], cycle[[0, scan, 0, 1]]];
            if window != scan_window {
                return Err(format!(
                    "MS2 spectrum {spectrum} has the isolation window {window:?}, but its scan {scan} of the cycle has {scan_window:?}"
                ));
            }
        }

        let rt_of =
            |spectra: &[usize]| -> Vec<f32> { spectra.iter().map(|&i| rt_values[i]).collect() };
        let column = |values: &[i64], spectra: &[usize]| -> Vec<i64> {
            spectra.iter().map(|&i| values[i]).collect()
        };
        let mut dia_data = Self::build(
            cycle,
            Array1::from_vec(rt_of(&ms2_spectra)),
            &column(peak_start_idx, &ms2_spectra),
            &column(peak_stop_idx, &ms2_spectra),
            peak_mz,
            peak_intensity,
        )?;
        dia_data.ms1 = build_ms1(
            &rt_of(&ms1_spectra),
            &column(peak_start_idx, &ms1_spectra),
            &column(peak_stop_idx, &ms1_spectra),
            peak_mz,
            peak_intensity,
        )?;
        Ok(dia_data)
    }

    /// Builds the DIA data from one isolation window per scan of the cycle and the RT in seconds and
    /// `(mz, intensity)` peaks of each spectrum, in acquisition order.
    #[cfg(test)]
    pub(crate) fn from_spectra(windows: &[[f32; 2]], spectra: &[(f32, Vec<(f32, f32)>)]) -> Self {
        let peaks = TestPeaks::new(spectra.iter().map(|(_, peaks)| peaks));
        let rt = spectra.iter().map(|&(rt, _)| rt).collect();
        Self::build(
            test_cycle(windows),
            rt,
            &peaks.start,
            &peaks.stop,
            &peaks.mz,
            &peaks.intensity,
        )
        .unwrap()
    }

    /// Like `from_spectra`, for a run with MS1 scans: each spectrum has its own isolation window, with
    /// `[-1, -1]` for an MS1 scan. `windows` are the MS2 windows of the cycle.
    #[cfg(test)]
    pub(crate) fn from_run_spectra(windows: &[[f32; 2]], spectra: &[TestRunSpectrum]) -> Self {
        let peaks = TestPeaks::new(spectra.iter().map(|(_, _, peaks)| peaks));
        let limit = |side: usize| -> Vec<f32> {
            spectra.iter().map(|(window, _, _)| window[side]).collect()
        };
        Self::build_from_run(
            test_cycle(windows),
            spectra.iter().map(|&(_, rt, _)| rt).collect(),
            &limit(0),
            &limit(1),
            &peaks.start,
            &peaks.stop,
            &peaks.mz,
            &peaks.intensity,
        )
        .unwrap()
    }
}

/// Returns `Err` unless there are `num_spectra` peak ranges in `peak_start_idx` and `peak_stop_idx`, one intensity
/// per m/z, and each range `[start, stop)` is in the `num_peaks` peaks.
fn check_peak_ranges(
    num_spectra: usize,
    peak_start_idx: &[i64],
    peak_stop_idx: &[i64],
    num_peaks: usize,
    num_intensities: usize,
) -> Result<(), String> {
    if peak_start_idx.len() != num_spectra || peak_stop_idx.len() != num_spectra {
        return Err(format!(
            "rt, peak_start_idx and peak_stop_idx must have one length, got {num_spectra}, {} and {}",
            peak_start_idx.len(),
            peak_stop_idx.len()
        ));
    }
    if num_peaks != num_intensities {
        return Err(format!(
            "peak mz and intensity must have one length, got {num_peaks} and {num_intensities}"
        ));
    }
    if let Some(i) = (0..num_spectra).find(|&i| {
        !(0 <= peak_start_idx[i]
            && peak_start_idx[i] <= peak_stop_idx[i]
            && peak_stop_idx[i] as usize <= num_peaks)
    }) {
        return Err(format!(
            "the peaks [{}, {}) of spectrum {i} are not in the {num_peaks} peaks",
            peak_start_idx[i], peak_stop_idx[i]
        ));
    }
    Ok(())
}

/// Whether an isolation window is an MS1 survey scan, which alpharaw marks with the window [-1, -1].
pub(crate) fn is_ms1_window(upper_mz: f32) -> bool {
    upper_mz < 0.0
}

/// Returns `Err` unless `cycle` has the shape `(1, cycle_len, n, 2)` and holds MS2 isolation windows only.
fn check_cycle(cycle: &Array4<f32>) -> Result<(), String> {
    if cycle.is_empty() || cycle.shape()[3] != 2 {
        return Err(format!(
            "cycle must have the shape (1, cycle_len, n, 2) without empty axes, got {:?}",
            cycle.shape()
        ));
    }
    if cycle
        .index_axis(Axis(3), 1)
        .iter()
        .any(|&upper_mz| is_ms1_window(upper_mz))
    {
        return Err("cycle must hold MS2 isolation windows only, got an MS1 window".to_string());
    }
    Ok(())
}

/// The isolation window, the RT in seconds and the `(mz, intensity)` peaks of a spectrum.
#[cfg(test)]
pub(crate) type TestRunSpectrum = ([f32; 2], f32, Vec<(f32, f32)>);

/// The cycle with one isolation window per scan.
#[cfg(test)]
pub(crate) fn test_cycle(windows: &[[f32; 2]]) -> Array4<f32> {
    let mut cycle = Array4::zeros((1, windows.len(), 1, 2));
    for (scan, &[lower, upper]) in windows.iter().enumerate() {
        cycle[[0, scan, 0, 0]] = lower;
        cycle[[0, scan, 0, 1]] = upper;
    }
    cycle
}

/// The peak columns of spectra given as `(mz, intensity)` peaks.
#[cfg(test)]
struct TestPeaks {
    start: Vec<i64>,
    stop: Vec<i64>,
    mz: Vec<f32>,
    intensity: Vec<f32>,
}

#[cfg(test)]
impl TestPeaks {
    fn new<'a>(spectra: impl Iterator<Item = &'a Vec<(f32, f32)>>) -> Self {
        let mut peaks = Self {
            start: Vec::new(),
            stop: Vec::new(),
            mz: Vec::new(),
            intensity: Vec::new(),
        };
        for spectrum in spectra {
            peaks.start.push(peaks.mz.len() as i64);
            for &(mz, intensity) in spectrum {
                peaks.mz.push(mz);
                peaks.intensity.push(intensity);
            }
            peaks.stop.push(peaks.mz.len() as i64);
        }
        peaks
    }
}

/// The MS1 data of the MS1 scans with retention times `rt` (ascending) and peaks `peak_start..peak_stop`, which
/// must be in the peaks (see `check_peak_ranges`). None without scans, or with more scans than an observation can
/// index (u16), which is reported; an error if the retention times are not ascending.
fn build_ms1(
    rt: &[f32],
    peak_start: &[i64],
    peak_stop: &[i64],
    peak_mz: &[f32],
    peak_intensity: &[f32],
) -> Result<Option<Ms1Data>, String> {
    if rt.is_empty() {
        return Ok(None);
    }
    if rt.len() > u16::MAX as usize + 1 {
        eprintln!(
            "Warning: {} MS1 scans are more than the {} an observation can index; the MS1 scans are not used",
            rt.len(),
            u16::MAX as usize + 1
        );
        return Ok(None);
    }
    let mz_index = MZIndex::global();
    let mut peaks: Vec<(usize, u16, f32)> = (0..rt.len())
        .flat_map(|scan| {
            (peak_start[scan] as usize..peak_stop[scan] as usize).map(move |peak| {
                let bin = mz_index.find_closest_index(peak_mz[peak]);
                (bin, scan as u16, peak_intensity[peak])
            })
        })
        .collect();
    peaks.sort_by_key(|&(bin, _, _)| bin);
    let observation = observation([-1.0, -1.0], rt.len(), &peaks);
    Ms1Data::new(observation, Array1::from_vec(rt.to_vec())).map(Some)
}

/// The observation of one isolation window, from its `(m/z bin, cycle, intensity)` peaks sorted
/// by bin and cycle.
fn observation(
    isolation_window: [f32; 2],
    num_cycles: usize,
    peaks: &[(usize, u16, f32)],
) -> QuadrupoleObservation {
    let num_bins = MZIndex::global().len();
    let mut observation = QuadrupoleObservation::new_with_capacity(
        isolation_window,
        num_cycles,
        num_bins,
        peaks.len(),
    );
    let mut peaks = peaks.iter().peekable();
    for bin in 0..num_bins {
        while let Some(&(_, cycle_idx, intensity)) = peaks.next_if(|&&(b, _, _)| b == bin) {
            observation.add_peak_data(cycle_idx, intensity);
        }
        observation.finalize_slice();
    }
    observation
}

// Implement the DIADataTrait for DIAData
impl crate::traits::DIADataTrait for DIAData {
    type QuadrupoleObservation = crate::quadrupole_observation::QuadrupoleObservation;

    fn select_observations(
        &self,
        precursor_mz: f32,
        _mobility: crate::traits::MobilityFilter,
    ) -> Vec<(usize, ())> {
        self.get_valid_observations(precursor_mz)
            .into_iter()
            .map(|obs_idx| (obs_idx, ()))
            .collect()
    }

    fn mz_index(&self) -> &crate::mz_index::MZIndex {
        MZIndex::global()
    }

    fn rt_index(&self) -> &crate::rt_index::RTIndex {
        &self.rt_index
    }

    fn quadrupole_observations(&self) -> &[Self::QuadrupoleObservation] {
        &self.quadrupole_observations
    }

    fn memory_footprint_bytes(&self) -> usize {
        self.memory_footprint_bytes()
    }

    fn ms1(&self, _mobility: MobilityFilter) -> Option<(&Ms1Data, ())> {
        self.ms1.as_ref().map(|ms1| (ms1, ()))
    }
}

#[cfg(test)]
mod tests;
