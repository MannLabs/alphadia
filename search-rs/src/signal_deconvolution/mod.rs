//! Signal deconvolution. Divides fragment signal between the candidates that can explain it, and finds how much of the
//! evidence for a candidate is its own.

mod algorithm;
mod fit;
mod ion_index;
mod signal;
mod split;
#[cfg(test)]
mod split_tests;
#[cfg(test)]
mod tests;

use numpy::ndarray::{Array1, Array2};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;
use rustc_hash::FxHashMap;

use crate::any_dia_data::{with_dia_data, AnyDIAData};
use crate::candidate::{Candidate, CandidateCollection};
use crate::fragment_competition::algorithm::validate_no_nan;
use crate::isolation::IsolatedPrecursor;
use crate::isotope::isotope_eligible_fragments;
use crate::numeric::functions::logit;
use crate::peak_group_scoring::feature_block::FeatureBlock;
use crate::peak_group_scoring::utils::shares;
use crate::precursor::Precursor;
use crate::speclib_flat::{check_lengths, ShortIons};
use crate::traits::{DIADataTrait, MobilityFilter};
use crate::SpecLibFlat;
use algorithm::{elution_profile, own_evidence, CandidatePeak};
use signal::LibraryIons;
use split::{Split, SplitFeatures, Twins};

/// Limits of a probability that keep its logit finite
const PROBA_LIMITS: [f64; 2] = [1e-300, 1.0 - f64::EPSILON / 2.0];
/// Minimum expected signal of `IsolatedPrecursor::fragment_rows` that no other window than the own one reaches
const OWN_WINDOW_ONLY: f64 = f64::INFINITY;

/// The description below comes from `src/signal_deconvolution/DOCS.md`. It gives the problem and the model.
#[doc = include_str!("DOCS.md")]
#[pyclass]
pub struct SignalDeconvolution {
    mass_tolerance: f32,
    fwhm_rt: f32,
    fwhm_mobility: f32,
}

#[pymethods]
impl SignalDeconvolution {
    /// * `mass_tolerance` - the mass tolerance of the search in ppm.
    /// * `fwhm_rt` - the full width at half maximum of the elution peaks in seconds.
    /// * `fwhm_mobility` - the full width at half maximum of the mobility peaks. Data without ion mobility ignores it.
    #[new]
    fn new(mass_tolerance: f32, fwhm_rt: f32, fwhm_mobility: f32) -> PyResult<Self> {
        let widths = [
            ("mass_tolerance", mass_tolerance),
            ("fwhm_rt", fwhm_rt),
            ("fwhm_mobility", fwhm_mobility),
        ];
        for (name, value) in widths {
            if !(value.is_finite() && value > 0.0) {
                return Err(PyValueError::new_err(format!(
                    "{name} must be a positive number, got {value}"
                )));
            }
        }
        Ok(Self {
            mass_tolerance,
            fwhm_rt,
            fwhm_mobility,
        })
    }

    /// Gives for each PSM the share of its evidence that remains next to the candidates of the better PSMs, about 0 to 1.
    ///
    /// `precursor_idx[i]` and `rank[i]` identify the candidate of PSM `i` in `candidates`, and a lower `proba[i]` is
    /// better. `precursor_idx` and then `rank` break a tie, so the order of the PSMs has no effect.
    ///
    /// Raises `ValueError` if the arrays have different lengths, `proba` contains NaN, a PSM is repeated or not in
    /// `candidates`, or its precursor is not in `lib`.
    #[allow(clippy::too_many_arguments)]
    fn own_evidence<'py>(
        &self,
        py: Python<'py>,
        dia_data: AnyDIAData<'_>,
        lib: &SpecLibFlat,
        candidates: &CandidateCollection,
        precursor_idx: PyReadonlyArray1<'_, u64>,
        rank: PyReadonlyArray1<'_, u64>,
        proba: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let order = best_first(
            precursor_idx.as_slice()?,
            rank.as_slice()?,
            proba.as_slice()?,
        )
        .map_err(PyValueError::new_err)?;
        let candidates = find_candidates(candidates, &order).map_err(PyValueError::new_err)?;
        let share = with_dia_data!(dia_data, |data| self
            .candidate_peaks(data, lib, &candidates, false)
            .map(|peaks| own_evidence(data, &peaks, self.mass_tolerance, self.fwhm_mobility)))
        .map_err(PyValueError::new_err)?;
        let mut in_order = vec![1.0; order.len()];
        for (&(row, _), share) in order.iter().zip(share) {
            in_order[row] = share;
        }
        Ok(in_order.into_pyarray(py))
    }

    /// Divides the signal of shared ions between the PSMs that can explain it, see `SignalSplit`.
    ///
    /// The arrays have one row per PSM, at most one PSM per precursor. `proba[i]` is the decoy probability of PSM `i`.
    /// Only the PSMs with `is_plausible[i]` claim signal of others.
    ///
    /// Raises `ValueError` as `own_evidence`.
    #[allow(clippy::too_many_arguments)]
    fn split(
        &self,
        dia_data: AnyDIAData<'_>,
        lib: &SpecLibFlat,
        candidates: &CandidateCollection,
        precursor_idx: PyReadonlyArray1<'_, u64>,
        rank: PyReadonlyArray1<'_, u64>,
        proba: PyReadonlyArray1<'_, f64>,
        is_plausible: PyReadonlyArray1<'_, bool>,
    ) -> PyResult<SignalSplit> {
        let (proba, is_plausible) = (proba.as_slice()?, is_plausible.as_slice()?);
        check_lengths("PSM", proba.len(), &[("is_plausible", is_plausible.len())])
            .map_err(PyValueError::new_err)?;
        let psms = best_first(precursor_idx.as_slice()?, rank.as_slice()?, proba)
            .map_err(PyValueError::new_err)?;
        with_dia_data!(dia_data, |data| self.signal_split(
            data,
            lib,
            candidates,
            &psms,
            proba,
            is_plausible
        ))
        .map_err(PyValueError::new_err)
    }
}

/// The signal of the PSMs of a run, with the signal of shared ions divided between them.
///
/// The description below comes from `src/signal_deconvolution/SPLIT.md`.
#[doc = include_str!("SPLIT.md")]
#[pyclass]
pub struct SignalSplit {
    features: Array2<f32>,
    apex: Vec<f32>,
    twins: Vec<Twins>,
}

#[pymethods]
impl SignalSplit {
    /// The names of the columns of `features`.
    #[staticmethod]
    fn feature_names() -> Vec<&'static str> {
        SplitFeatures::NAMES.to_vec()
    }

    /// The classifier features, one row per PSM.
    fn features<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f32>> {
        self.features.clone().into_pyarray(py)
    }

    /// Whether each of the PSMs `rows` stays, and whether it can explain signal of other PSMs. `rows` holds rows of
    /// `features`, the best PSM first.
    ///
    /// Of two PSMs with different `sequence` that share most of their ions, both stay only if both have signal on their
    /// other ions. Of the PSMs with the same `form` (sequence, charge and modifications without the sites) at the same
    /// time, the best one stays.
    ///
    /// If the signal does not tell two PSMs apart, neither stays, but one of them is there. Both can thus explain signal
    /// of others, and belong to the PSMs that `SignalDeconvolution.own_evidence` gets.
    #[allow(clippy::type_complexity)]
    fn resolve<'py>(
        &self,
        py: Python<'py>,
        rows: PyReadonlyArray1<'_, u64>,
        sequence: PyReadonlyArray1<'_, u64>,
        form: PyReadonlyArray1<'_, u64>,
    ) -> PyResult<(Bound<'py, PyArray1<bool>>, Bound<'py, PyArray1<bool>>)> {
        let rows: Vec<usize> = rows.as_slice()?.iter().map(|&row| row as usize).collect();
        let (sequence, form) = (sequence.as_slice()?, form.as_slice()?);
        let lengths = [("sequence", sequence.len()), ("form", form.len())];
        check_lengths("PSM", rows.len(), &lengths).map_err(PyValueError::new_err)?;
        if rows.iter().any(|&row| row >= self.apex.len()) {
            return Err(PyValueError::new_err("a row is not a row of `features`"));
        }
        let resolved = split::resolve(&self.twins, &self.apex, &rows, sequence, form);
        Ok((
            resolved.stays.into_pyarray(py),
            resolved.explains.into_pyarray(py),
        ))
    }
}

/// A PSM: its row in the arrays of the caller and the (precursor index, rank) of its candidate.
type Psm = (usize, (usize, usize));

/// The PSMs from the best to the worst.
fn best_first(precursor_idx: &[u64], rank: &[u64], proba: &[f64]) -> Result<Vec<Psm>, String> {
    let lengths = [("precursor_idx", precursor_idx.len()), ("rank", rank.len())];
    check_lengths("PSM", proba.len(), &lengths)?;
    validate_no_nan("proba", proba.iter().copied())?;
    let mut psms: Vec<Psm> = precursor_idx
        .iter()
        .zip(rank)
        .map(|(&precursor_idx, &rank)| (precursor_idx as usize, rank as usize))
        .enumerate()
        .collect();
    psms.sort_unstable_by(|(a, key_a), (b, key_b)| {
        proba[*a].total_cmp(&proba[*b]).then(key_a.cmp(key_b))
    });
    Ok(psms)
}

/// The candidate of each of `psms`.
fn find_candidates<'a>(
    candidates: &'a CandidateCollection,
    psms: &[Psm],
) -> Result<Vec<&'a Candidate>, String> {
    let mut candidate_of: FxHashMap<(usize, usize), Option<&Candidate>> =
        psms.iter().map(|&(_, key)| (key, None)).collect();
    if candidate_of.len() < psms.len() {
        return Err("a candidate is given more than once".to_string());
    }
    for candidate in candidates.iter() {
        if let Some(slot) = candidate_of.get_mut(&(candidate.precursor_idx, candidate.rank)) {
            *slot = Some(candidate);
        }
    }
    (psms.iter())
        .map(|(_, key)| {
            candidate_of[key].ok_or_else(|| {
                format!("precursor {} with rank {} is not a candidate", key.0, key.1)
            })
        })
        .collect()
}

impl SignalDeconvolution {
    fn signal_split<T: DIADataTrait + Sync>(
        &self,
        dia_data: &T,
        lib: &SpecLibFlat,
        candidates: &CandidateCollection,
        psms: &[Psm],
        proba: &[f64],
        is_plausible: &[bool],
    ) -> Result<SignalSplit, String> {
        let candidates = find_candidates(candidates, psms)?;
        let peaks = self.candidate_peaks(dia_data, lib, &candidates, true)?;
        // Neighbours in time compete for the same raw peaks. If they follow each other, these peaks are still in the
        // cache of the processor.
        let mut in_window_order: Vec<(usize, &Candidate, CandidatePeak)> = (psms.iter())
            .zip(candidates)
            .zip(peaks)
            .map(|((&(row, _), candidate), peak)| (row, candidate, peak))
            .collect();
        in_window_order.par_sort_by_cached_key(|(_, candidate, peak)| {
            let observations = dia_data.select_observations(peak.precursor_mz, MobilityFilter::Any);
            (
                observations.first().map(|&(observation, _)| observation),
                candidate.cycle_start,
                candidate.precursor_idx,
                candidate.rank,
            )
        });
        let (rows, peaks): (Vec<usize>, Vec<CandidatePeak>) = (in_window_order.into_iter())
            .map(|(row, _, peak)| (row, peak))
            .unzip();
        let is_plausible: Vec<bool> = rows.iter().map(|&row| is_plausible[row]).collect();
        let split = Split::new(
            dia_data,
            peaks,
            &is_plausible,
            self.fwhm_rt,
            self.fwhm_mobility,
            self.mass_tolerance,
        );
        let split_features: Vec<SplitFeatures> = (rows.par_iter().enumerate())
            .map(|(c, &row)| {
                let proba = proba[row].clamp(PROBA_LIMITS[0], PROBA_LIMITS[1]);
                split.features(c, logit(proba) as f32)
            })
            .collect();
        let mut twins = split.twins();
        (twins.iter_mut()).for_each(|twins| twins.pair = twins.pair.map(|c| rows[c]));
        let mut features = Array2::zeros((rows.len(), SplitFeatures::NAMES.len()));
        let mut apex = vec![0.0; rows.len()];
        for ((&row, of_row), time) in rows.iter().zip(split_features).zip(split.into_apex()) {
            features
                .row_mut(row)
                .assign(&Array1::from_vec(of_row.values()));
            apex[row] = time;
        }
        Ok(SignalSplit {
            features,
            twins,
            apex,
        })
    }

    /// The m/z and intensity of the M0 and M+1 peaks of the fragments, of the M+1 peaks only the eligible ones. The
    /// intensity is the signal that the quadrupole window of the precursor lets through, see `crate::isolation`. None
    /// if no window isolates the precursor.
    fn isotope_ions<T: DIADataTrait>(
        &self,
        dia_data: &T,
        lib: &SpecLibFlat,
        precursor: &Precursor,
        mobility: MobilityFilter,
    ) -> Option<(Vec<f32>, Vec<f32>)> {
        let isolated = IsolatedPrecursor::new(dia_data, precursor.mz, precursor.charge, mobility)?;
        let group = lib.elution_group_members(precursor.precursor_idx);
        let eligible = isotope_eligible_fragments(precursor, group, self.mass_tolerance);
        let mut ions: Vec<(f32, f32)> = isolated
            .fragment_rows(precursor, &eligible, OWN_WINDOW_ONLY)
            .iter()
            .map(|row| {
                let intensity = precursor.fragment_intensity[row.fragment] * row.expected as f32;
                (row.mz(precursor), intensity)
            })
            .collect();
        ions.sort_by(|a, b| a.0.total_cmp(&b.0));
        Some(ions.into_iter().unzip())
    }

    /// The peaks of `candidates`. With `with_mplus1`, their ions are `isotope_ions`.
    fn candidate_peaks<T: DIADataTrait + Sync>(
        &self,
        dia_data: &T,
        lib: &SpecLibFlat,
        candidates: &[&Candidate],
        with_mplus1: bool,
    ) -> Result<Vec<CandidatePeak>, String> {
        candidates
            .par_iter()
            .map(|candidate| self.candidate_peak(dia_data, lib, candidate, with_mplus1))
            .collect()
    }

    fn candidate_peak<T: DIADataTrait>(
        &self,
        dia_data: &T,
        lib: &SpecLibFlat,
        candidate: &Candidate,
        with_mplus1: bool,
    ) -> Result<CandidatePeak, String> {
        let idx = candidate.precursor_idx;
        let precursor = lib
            .get_precursor_by_idx_filtered(idx, ShortIons::Keep, usize::MAX)
            .ok_or_else(|| format!("precursor {idx} is not in the spectral library"))?;
        let rt = &dia_data.rt_index().rt;
        let elution: Vec<f64> = (candidate.cycle_start..candidate.cycle_stop)
            .map(|cycle| elution_profile(rt[cycle] - rt[candidate.cycle_center], self.fwhm_rt))
            .collect();
        // Selection gives each candidate its own mobility window on data with ion mobility.
        let mobility = candidate.centred_mobility_filter(
            dia_data,
            &precursor,
            MobilityFilter::Any,
            self.mass_tolerance,
        );
        let isotope_ions = with_mplus1
            .then(|| self.isotope_ions(dia_data, lib, &precursor, mobility))
            .flatten();
        let (mz, intensity) =
            isotope_ions.unwrap_or((precursor.fragment_mz, precursor.fragment_intensity));
        Ok(CandidatePeak {
            precursor_mz: precursor.mz,
            precursor_charge: precursor.charge,
            mobility,
            first_cycle: candidate.cycle_start,
            apex_cycle: candidate.cycle_center,
            elution: shares(&elution).into_vec(),
            ions: LibraryIons::new(mz, intensity, dia_data.mz_index(), self.mass_tolerance),
        })
    }
}
