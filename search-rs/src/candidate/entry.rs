use numpy::{ndarray::Array1, IntoPyArray};
use pyo3::prelude::*;
use rayon::prelude::*;
use std::collections::HashSet;
use std::ops::Range;

use crate::precursor::Precursor;
use crate::speclib_flat::SpecLibFlat;
use crate::traits::{DIADataTrait, MobilityFilter};

/// What `CandidateCollection::check_precursors_in` makes sure of before the scoring and the quantification.
pub(crate) const PRECURSOR_IN_LIBRARY: &str = "the library has the precursor of every candidate";

/// Steps by which the mobility window of a candidate moves to the observed mobility of its fragments.
const CENTRING_STEPS: usize = 2;

#[derive(Clone, Debug)]
pub struct Candidate {
    pub precursor_idx: usize,
    pub rank: usize,
    pub score: f32,
    pub scan_center: usize,
    pub scan_start: usize,
    pub scan_stop: usize,
    pub cycle_center: usize,
    pub cycle_start: usize,
    pub cycle_stop: usize,
}

impl Candidate {
    pub fn new(
        precursor_idx: usize,
        rank: usize,
        score: f32,
        cycle_start: usize,
        cycle_center: usize,
        cycle_stop: usize,
    ) -> Self {
        Self {
            precursor_idx,
            rank,
            score,
            scan_center: 0,
            scan_start: 0,
            scan_stop: 0,
            cycle_start,
            cycle_center,
            cycle_stop,
        }
    }

    /// The candidate with the ion mobility window of the scans `scans`, which selection chose for it.
    pub fn with_scans(mut self, scans: Range<usize>) -> Self {
        self.scan_center = (scans.start + scans.end) / 2;
        self.scan_start = scans.start;
        self.scan_stop = scans.end;
        self
    }

    /// The ion mobility window of the candidate: that of its scans, or `search` if it has none.
    ///
    /// Selection chooses the scans of a candidate on data with ion mobility. Their window is about one mobility peak
    /// wide. It thus holds less signal of co-isolated ions than the search window around the library mobility.
    pub fn mobility_filter<T: DIADataTrait>(
        &self,
        dia_data: &T,
        search: MobilityFilter,
    ) -> MobilityFilter {
        dia_data
            .scans_mobility_filter(self.scan_start..self.scan_stop)
            .unwrap_or(search)
    }

    /// The mobility window of the candidate, see `mobility_filter`, moved to the observed mobility of `precursor`.
    ///
    /// Selection places the window on the mobility bins, so it can cut the mobility peak. The window keeps its width.
    /// Its centre moves `CENTRING_STEPS` times to the intensity-weighted mean mobility of the fragment peaks in the
    /// cycles of the candidate.
    pub fn centred_mobility_filter<T: DIADataTrait>(
        &self,
        dia_data: &T,
        precursor: &Precursor,
        search: MobilityFilter,
        mass_tolerance: f32,
    ) -> MobilityFilter {
        let mut window = self.mobility_filter(dia_data, search);
        let MobilityFilter::Window { tolerance, .. } = window else {
            return window;
        };
        for _ in 0..CENTRING_STEPS {
            match dia_data.observed_mobility(
                precursor.mz,
                window,
                &precursor.fragment_mz,
                self.cycle_start,
                self.cycle_stop,
                mass_tolerance,
            ) {
                Some(mobility) => {
                    window = MobilityFilter::Window {
                        mobility,
                        tolerance,
                    }
                }
                None => break,
            }
        }
        window
    }
}

#[pyclass]
#[derive(Debug)]
pub struct CandidateCollection {
    candidates: Vec<Candidate>,
}

impl Default for CandidateCollection {
    fn default() -> Self {
        Self::new()
    }
}

#[pymethods]
impl CandidateCollection {
    #[new]
    pub fn new() -> Self {
        Self {
            candidates: Vec::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.candidates.len()
    }

    pub fn is_empty(&self) -> bool {
        self.candidates.is_empty()
    }

    fn __len__(&self) -> usize {
        self.candidates.len()
    }

    /// Returns the candidates with the keys (`precursor_idx[i]`, `rank[i]`), in the order of this collection.
    ///
    /// Raises `ValueError` if `precursor_idx` and `rank` have different lengths, or if a key is not in
    /// this collection.
    pub fn select(&self, precursor_idx: Vec<u64>, rank: Vec<u64>) -> PyResult<Self> {
        if precursor_idx.len() != rank.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "precursor_idx and rank must have the same length",
            ));
        }
        let keys: HashSet<(usize, usize)> = precursor_idx
            .iter()
            .zip(&rank)
            .map(|(&p, &r)| (p as usize, r as usize))
            .collect();
        let candidates: Vec<Candidate> = self
            .candidates
            .iter()
            .filter(|c| keys.contains(&(c.precursor_idx, c.rank)))
            .cloned()
            .collect();
        let found: HashSet<(usize, usize)> = candidates
            .iter()
            .map(|c| (c.precursor_idx, c.rank))
            .collect();
        if found.len() < keys.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "{} of {} candidates are not in the collection",
                keys.len() - found.len(),
                keys.len()
            )));
        }
        Ok(Self { candidates })
    }

    /// Create a CandidateCollection from separate arrays
    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    pub fn from_arrays(
        precursor_idxs: Vec<u64>,
        ranks: Vec<u64>,
        scores: Vec<f32>,
        scan_center: Vec<u64>,
        scan_start: Vec<u64>,
        scan_stop: Vec<u64>,
        cycle_center: Vec<u64>,
        cycle_start: Vec<u64>,
        cycle_stop: Vec<u64>,
    ) -> PyResult<Self> {
        let n = precursor_idxs.len();

        // Validate all arrays have the same length
        if ![
            ranks.len(),
            scores.len(),
            scan_center.len(),
            scan_start.len(),
            scan_stop.len(),
            cycle_center.len(),
            cycle_start.len(),
            cycle_stop.len(),
        ]
        .iter()
        .all(|&len| len == n)
        {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "All input arrays must have the same length",
            ));
        }

        let mut candidates = Vec::with_capacity(n);
        for i in 0..n {
            candidates.push(Candidate {
                precursor_idx: precursor_idxs[i] as usize,
                rank: ranks[i] as usize,
                score: scores[i],
                scan_center: scan_center[i] as usize,
                scan_start: scan_start[i] as usize,
                scan_stop: scan_stop[i] as usize,
                cycle_center: cycle_center[i] as usize,
                cycle_start: cycle_start[i] as usize,
                cycle_stop: cycle_stop[i] as usize,
            });
        }

        Ok(Self { candidates })
    }

    /// Convert the collection to separate arrays for all fields
    #[allow(clippy::type_complexity)]
    pub fn to_arrays(
        &self,
        py: Python,
    ) -> PyResult<(
        Py<PyAny>,
        Py<PyAny>,
        Py<PyAny>,
        Py<PyAny>,
        Py<PyAny>,
        Py<PyAny>,
        Py<PyAny>,
        Py<PyAny>,
        Py<PyAny>,
    )> {
        let n = self.candidates.len();
        let mut precursor_idxs = Array1::<u64>::zeros(n);
        let mut ranks = Array1::<u64>::zeros(n);
        let mut scores = Array1::<f32>::zeros(n);
        let mut scan_center = Array1::<u64>::zeros(n);
        let mut scan_start = Array1::<u64>::zeros(n);
        let mut scan_stop = Array1::<u64>::zeros(n);
        let mut cycle_start = Array1::<u64>::zeros(n);
        let mut cycle_center = Array1::<u64>::zeros(n);
        let mut cycle_stop = Array1::<u64>::zeros(n);

        for (i, candidate) in self.candidates.iter().enumerate() {
            precursor_idxs[i] = candidate.precursor_idx as u64;
            ranks[i] = candidate.rank as u64;
            scores[i] = candidate.score;
            scan_center[i] = candidate.scan_center as u64;
            scan_start[i] = candidate.scan_start as u64;
            scan_stop[i] = candidate.scan_stop as u64;

            cycle_start[i] = candidate.cycle_start as u64;
            cycle_center[i] = candidate.cycle_center as u64;
            cycle_stop[i] = candidate.cycle_stop as u64;
        }

        Ok((
            precursor_idxs.into_pyarray(py).into(),
            ranks.into_pyarray(py).into(),
            scores.into_pyarray(py).into(),
            scan_center.into_pyarray(py).into(),
            scan_start.into_pyarray(py).into(),
            scan_stop.into_pyarray(py).into(),
            cycle_center.into_pyarray(py).into(),
            cycle_start.into_pyarray(py).into(),
            cycle_stop.into_pyarray(py).into(),
        ))
    }
}

impl CandidateCollection {
    pub fn from_vec(candidates: Vec<Candidate>) -> Self {
        Self { candidates }
    }

    /// Check that `lib` has the precursor of every candidate. The error gives the number of missing precursors.
    pub fn check_precursors_in(&self, lib: &SpecLibFlat) -> Result<(), String> {
        let missing: Vec<usize> = self
            .candidates
            .par_iter()
            .map(|candidate| candidate.precursor_idx)
            .filter(|&precursor_idx| lib.position_of(precursor_idx).is_none())
            .collect();
        match missing.first() {
            None => Ok(()),
            Some(first) => Err(format!(
                "the spectral library does not have the precursors of {} of {} candidates, the first is precursor_idx {first}",
                missing.len(),
                self.candidates.len()
            )),
        }
    }

    pub fn as_slice(&self) -> &[Candidate] {
        &self.candidates
    }

    pub fn iter(&self) -> std::slice::Iter<'_, Candidate> {
        self.candidates.iter()
    }
}

impl<'a> IntoParallelRefIterator<'a> for CandidateCollection {
    type Iter = rayon::slice::Iter<'a, Candidate>;
    type Item = &'a Candidate;

    fn par_iter(&'a self) -> Self::Iter {
        self.candidates.par_iter()
    }
}
