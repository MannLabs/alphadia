use numpy::ndarray::Array1;
use numpy::PyArray1;
use pyo3::exceptions::PyValueError;
use pyo3::types::PyDict;
use pyo3::{prelude::*, Bound};
use rayon::prelude::*;

mod ms1_data;
use crate::dia_cycle::detect_dia_cycle;
use crate::mz_index::MZIndex;
use crate::quadrupole_observation::QuadrupoleObservation;
use crate::rt_index::RTIndex;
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
    /// one observation per distinct MS2 isolation window, in order of first appearance; peaks indexed by cycle
    pub quadrupole_observations: Vec<QuadrupoleObservation>,
    /// position of each quadrupole observation within its DIA cycle: the offset of its first spectrum in its cycle
    /// over the number of MS2 spectra of that cycle
    pub observation_positions: Vec<f32>,
    /// retention time of each regular MS2 spectrum in seconds, in acquisition order, [n_regular_ms2]
    pub rt_values: Array1<f32>,
    /// number of MS2 spectra in one repeat of the acquisition pattern
    pub pattern_len: usize,
    /// number of cycles in one repeat of the acquisition pattern
    pub cycles_per_pattern: usize,
    /// MS1 survey scans on their own time axis; None if the run has none
    pub ms1: Option<Ms1Data>,
}

/// The spectra of a run in acquisition order, MS1 and MS2 mixed, and their peaks.
pub(crate) struct RunSpectra<'a> {
    /// retention time of each spectrum in seconds
    pub rt: &'a [f32],
    /// isolation window of each spectrum; an upper limit below 0 marks an MS1 spectrum
    pub isolation_lower: &'a [f32],
    pub isolation_upper: &'a [f32],
    /// the peaks of spectrum `i` are `peak_start_idx[i]..peak_stop_idx[i]` in `mz` and `intensity`
    pub peak_start_idx: &'a [i64],
    pub peak_stop_idx: &'a [i64],
    pub mz: &'a [f32],
    pub intensity: &'a [f32],
}

impl RunSpectra<'_> {
    fn is_ms1(&self, spectrum: usize) -> bool {
        self.isolation_upper[spectrum] < 0.0
    }

    fn check(&self) -> Result<(), String> {
        let num_spectra = self.rt.len();
        if self.isolation_lower.len() != num_spectra || self.isolation_upper.len() != num_spectra {
            return Err(format!(
                "rt and the isolation limits must have one length, got {num_spectra}, {} and {}",
                self.isolation_lower.len(),
                self.isolation_upper.len()
            ));
        }
        check_peak_ranges(
            num_spectra,
            self.peak_start_idx,
            self.peak_stop_idx,
            self.mz.len(),
            self.intensity.len(),
        )
    }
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
            observation_positions: Vec::new(),
            rt_values: Array1::zeros((0,)),
            pattern_len: 0,
            cycles_per_pattern: 0,
            ms1: None,
        }
    }

    /// Builds the DIA data from the columns of the alpharaw `spectrum_df` and `peak_df` of a whole run, MS1 and
    /// MS2 spectra mixed, padding included.
    ///
    /// The DIA cycle is detected from the isolation windows of the MS2 spectra (`detect_dia_cycle`); MS2 spectra
    /// outside its regular region are dropped. MS1 spectra have the isolation window [-1, -1] and become `Ms1Data`.
    ///
    /// `spectra` holds `rt` in minutes, `isolation_lower_mz` and `isolation_upper_mz` as float32 and
    /// `peak_start_idx` and `peak_stop_idx` as int64. `peaks` holds `mz` and `intensity` as float32. Other keys are
    /// ignored. The columns are only read during the call, so the caller can drop them afterwards.
    ///
    /// Raises `ValueError` if a column is missing or has another type, if the cycle is not detected, or if the
    /// data does not fit (see `from_cycle`). Raises `TypeError` if a column is not contiguous.
    #[staticmethod]
    pub fn from_alpharaw(spectra: &Bound<'_, PyDict>, peaks: &Bound<'_, PyDict>) -> PyResult<Self> {
        let (s, p) = ("spectrum", "peak");
        let rt_minutes = dict_array::<f32>(spectra, s, "rt")?;
        let isolation_lower = dict_array::<f32>(spectra, s, "isolation_lower_mz")?;
        let isolation_upper = dict_array::<f32>(spectra, s, "isolation_upper_mz")?;
        let peak_start = dict_array::<i64>(spectra, s, "peak_start_idx")?;
        let peak_stop = dict_array::<i64>(spectra, s, "peak_stop_idx")?;
        let mz = dict_array::<f32>(peaks, p, "mz")?;
        let intensity = dict_array::<f32>(peaks, p, "intensity")?;
        let rt: Vec<f32> = rt_minutes
            .as_array()
            .iter()
            .map(|rt| rt * SECONDS_PER_MINUTE)
            .collect();
        let run = RunSpectra {
            rt: &rt,
            isolation_lower: isolation_lower.as_slice()?,
            isolation_upper: isolation_upper.as_slice()?,
            peak_start_idx: peak_start.as_slice()?,
            peak_stop_idx: peak_stop.as_slice()?,
            mz: mz.as_slice()?,
            intensity: intensity.as_slice()?,
        };
        Self::from_run(&run).map_err(PyValueError::new_err)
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

    /// Number of DIA cycles of the run.
    #[getter]
    pub fn num_cycles(&self) -> usize {
        self.rt_index.len()
    }

    /// Mean duration of a DIA cycle in seconds.
    #[getter]
    pub fn cycle_duration(&self) -> f32 {
        self.rt_index.delta_t()
    }

    /// Number of MS2 spectra in one repeat of the acquisition pattern.
    #[getter]
    pub fn pattern_len(&self) -> usize {
        self.pattern_len
    }

    /// Number of DIA cycles in one repeat of the acquisition pattern.
    #[getter]
    pub fn cycles_per_pattern(&self) -> usize {
        self.cycles_per_pattern
    }

    /// First and last RT of the run in seconds, (0, 0) without spectra.
    #[getter]
    pub fn rt_range(&self) -> (f32, f32) {
        match (self.rt_values.first(), self.rt_values.last()) {
            (Some(&first), Some(&last)) => (first, last),
            _ => (0.0, 0.0),
        }
    }

    /// Smallest and largest isolation window limit of the observations; zeros are no limits. (0, 0) without limits.
    #[getter]
    pub fn mz_range(&self) -> (f32, f32) {
        self.quadrupole_observations
            .iter()
            .flat_map(|observation| observation.isolation_window)
            .filter(|&mz| mz > 0.0)
            .fold(None, |range: Option<(f32, f32)>, mz| {
                Some(range.map_or((mz, mz), |(lo, hi)| (lo.min(mz), hi.max(mz))))
            })
            .unwrap_or_default()
    }
}

impl DIAData {
    /// Builds the DIA data from all spectra of a run: detects the DIA cycle from the MS2 spectra and builds the data
    /// with it, see `from_cycle`.
    pub(crate) fn from_run(run: &RunSpectra) -> Result<Self, String> {
        run.check()?;
        let ms2_spectra: Vec<usize> = (0..run.rt.len()).filter(|&i| !run.is_ms1(i)).collect();
        let lower: Vec<f32> = ms2_spectra
            .iter()
            .map(|&i| run.isolation_lower[i])
            .collect();
        let upper: Vec<f32> = ms2_spectra
            .iter()
            .map(|&i| run.isolation_upper[i])
            .collect();
        let cycle = detect_dia_cycle(&lower, &upper)?;
        let mut dia_data = Self::from_cycle(run, &cycle.cycle_idx)?;
        dia_data.pattern_len = cycle.pattern_len;
        dia_data.cycles_per_pattern = cycle.cycles_per_pattern;
        Ok(dia_data)
    }

    /// Builds the DIA data from all spectra of a run and the cycle index of each MS2 spectrum (in the order of the
    /// MS2 spectra, None for padding). Does no cycle detection.
    ///
    /// MS2 spectra with `cycle_idx` None are dropped. Each distinct isolation window of the other MS2 spectra
    /// becomes one observation, in order of first appearance, with the peaks of its spectra indexed by their cycle.
    /// The RT of a cycle is the RT of its first MS2 spectrum. The MS1 spectra become `Ms1Data`; the RT index ends at
    /// the RT of the first padding MS2 spectrum after the cycles, so that the MS1 scans of the trailing padding are
    /// never read.
    ///
    /// `pattern_len` is set to the number of MS2 spectra of cycle 0 and `cycles_per_pattern` to 1; `from_run` sets
    /// the detected values.
    ///
    /// Returns `Err` if the input does not agree (see `RunSpectra`), if the cycle indices are not ascending from 0
    /// without gaps, or if there are more cycles than an observation can index (u16).
    pub(crate) fn from_cycle(run: &RunSpectra, cycle_idx: &[Option<u32>]) -> Result<Self, String> {
        run.check()?;
        let (ms1_spectra, ms2_spectra): (Vec<usize>, Vec<usize>) =
            (0..run.rt.len()).partition(|&i| run.is_ms1(i));
        if cycle_idx.len() != ms2_spectra.len() {
            return Err(format!(
                "there must be one cycle index per MS2 spectrum, got {} for {}",
                cycle_idx.len(),
                ms2_spectra.len()
            ));
        }
        // the regular MS2 spectra and their cycles, in acquisition order
        let regular: Vec<(usize, u32)> = ms2_spectra
            .iter()
            .zip(cycle_idx)
            .filter_map(|(&spectrum, &cycle)| Some((spectrum, cycle?)))
            .collect();
        let mut expected = 0;
        for &(spectrum, cycle) in &regular {
            if cycle != expected && cycle + 1 != expected {
                return Err(format!(
                    "the cycle indices must ascend from 0 without gaps, but spectrum {spectrum} has cycle {cycle} \
                     after cycle {}",
                    expected.saturating_sub(1)
                ));
            }
            expected = cycle + 1;
        }
        let num_cycles = expected as usize;
        if num_cycles > u16::MAX as usize + 1 {
            return Err(format!(
                "{num_cycles} DIA cycles are more than the {} an observation can index",
                u16::MAX as usize + 1
            ));
        }

        // one observation per distinct isolation window, in order of first appearance
        let mut windows: Vec<[f32; 2]> = Vec::new();
        let mut window_spectra: Vec<Vec<(usize, u16)>> = Vec::new();
        // position in `regular` of the first spectrum of each window
        let mut window_first: Vec<usize> = Vec::new();
        let mut window_index = std::collections::HashMap::new();
        for (k, &(spectrum, cycle)) in regular.iter().enumerate() {
            let window = [run.isolation_lower[spectrum], run.isolation_upper[spectrum]];
            let key = (window[0].to_bits(), window[1].to_bits());
            let o = *window_index.entry(key).or_insert_with(|| {
                windows.push(window);
                window_spectra.push(Vec::new());
                window_first.push(k);
                windows.len() - 1
            });
            window_spectra[o].push((spectrum, cycle as u16));
        }

        // first regular MS2 spectrum (its position in `regular`) and number of MS2 spectra of each cycle
        let mut cycle_first = vec![0usize; num_cycles];
        let mut cycle_count = vec![0usize; num_cycles];
        for (k, &(_, cycle)) in regular.iter().enumerate() {
            if cycle_count[cycle as usize] == 0 {
                cycle_first[cycle as usize] = k;
            }
            cycle_count[cycle as usize] += 1;
        }
        let observation_positions = window_first
            .iter()
            .map(|&k| {
                let cycle = regular[k].1 as usize;
                (k - cycle_first[cycle]) as f32 / cycle_count[cycle] as f32
            })
            .collect();

        let mz_index = MZIndex::global();
        let quadrupole_observations = windows
            .par_iter()
            .zip(window_spectra.par_iter())
            .map(|(&window, spectra)| {
                // Sorted by m/z bin, and by cycle within a bin, because a sort by bin is stable and the spectra of a
                // window are visited in acquisition order.
                let mut peaks: Vec<(usize, u16, f32)> = spectra
                    .iter()
                    .flat_map(|&(spectrum, cycle)| {
                        (run.peak_start_idx[spectrum] as usize
                            ..run.peak_stop_idx[spectrum] as usize)
                            .map(move |peak| {
                                let bin = mz_index.find_closest_index(run.mz[peak]);
                                (bin, cycle, run.intensity[peak])
                            })
                    })
                    .collect();
                peaks.sort_by_key(|&(bin, _, _)| bin);
                observation(window, num_cycles, &peaks)
            })
            .collect();

        let cycle_start_rt: Vec<f32> = cycle_first.iter().map(|&k| run.rt[regular[k].0]).collect();
        // RT of the first padding MS2 spectrum after the last regular one
        let last_regular = regular.last().map(|&(spectrum, _)| spectrum);
        let rt_end = ms2_spectra
            .iter()
            .zip(cycle_idx)
            .find(|&(&spectrum, cycle)| cycle.is_none() && Some(spectrum) > last_regular)
            .map_or(f32::INFINITY, |(&spectrum, _)| run.rt[spectrum]);

        let column = |values: &[i64], spectra: &[usize]| -> Vec<i64> {
            spectra.iter().map(|&i| values[i]).collect()
        };
        let ms1_rt: Vec<f32> = ms1_spectra.iter().map(|&i| run.rt[i]).collect();
        let ms1 = build_ms1(
            &ms1_rt,
            &column(run.peak_start_idx, &ms1_spectra),
            &column(run.peak_stop_idx, &ms1_spectra),
            run.mz,
            run.intensity,
        )?;

        Ok(Self {
            rt_index: RTIndex::from_rt(Array1::from_vec(cycle_start_rt).view(), 1)
                .with_rt_end(rt_end),
            quadrupole_observations,
            observation_positions,
            rt_values: regular
                .iter()
                .map(|&(spectrum, _)| run.rt[spectrum])
                .collect(),
            pattern_len: cycle_count.first().copied().unwrap_or(0),
            cycles_per_pattern: 1,
            ms1,
        })
    }

    /// Builds the DIA data from one isolation window per scan of the cycle and the RT in seconds and
    /// `(mz, intensity)` peaks of each spectrum, in acquisition order: spectrum `i` has the window
    /// `windows[i % windows.len()]` and is in cycle `i / windows.len()`. A window with an upper limit below 0 is an
    /// MS1 scan.
    #[cfg(test)]
    pub(crate) fn from_spectra(windows: &[[f32; 2]], spectra: &[(f32, Vec<(f32, f32)>)]) -> Self {
        let fixture = RunFixture::new(windows, spectra);
        Self::from_cycle(&fixture.run(), &fixture.cycle_idx).unwrap()
    }
}

/// The columns of a run from one isolation window per scan of the cycle and the spectra, see `from_spectra`.
#[cfg(test)]
pub(crate) struct RunFixture {
    pub rt: Vec<f32>,
    pub lower: Vec<f32>,
    pub upper: Vec<f32>,
    pub start: Vec<i64>,
    pub stop: Vec<i64>,
    pub mz: Vec<f32>,
    pub intensity: Vec<f32>,
    /// cycle of each MS2 spectrum
    pub cycle_idx: Vec<Option<u32>>,
}

#[cfg(test)]
impl RunFixture {
    pub fn new(windows: &[[f32; 2]], spectra: &[(f32, Vec<(f32, f32)>)]) -> Self {
        let mut fixture = Self {
            rt: vec![],
            lower: vec![],
            upper: vec![],
            start: vec![],
            stop: vec![],
            mz: vec![],
            intensity: vec![],
            cycle_idx: vec![],
        };
        for (i, (rt, peaks)) in spectra.iter().enumerate() {
            let [lower, upper] = windows[i % windows.len()];
            fixture.rt.push(*rt);
            fixture.lower.push(lower);
            fixture.upper.push(upper);
            if upper >= 0.0 {
                fixture.cycle_idx.push(Some((i / windows.len()) as u32));
            }
            fixture.start.push(fixture.mz.len() as i64);
            for &(mz, intensity) in peaks {
                fixture.mz.push(mz);
                fixture.intensity.push(intensity);
            }
            fixture.stop.push(fixture.mz.len() as i64);
        }
        fixture
    }

    pub fn run(&self) -> RunSpectra<'_> {
        RunSpectra {
            rt: &self.rt,
            isolation_lower: &self.lower,
            isolation_upper: &self.upper,
            peak_start_idx: &self.start,
            peak_stop_idx: &self.stop,
            mz: &self.mz,
            intensity: &self.intensity,
        }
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

/// The MS1 data of the MS1 scans with retention times `rt` (ascending) and peaks `peak_start..peak_stop`, which
/// must be in the peaks (see `check_peak_ranges`). None without scans, or with more scans than an observation can
/// index (u16), which is reported; an error if the retention times are not ascending.
pub(crate) fn build_ms1(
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
}

#[cfg(test)]
mod tests;
