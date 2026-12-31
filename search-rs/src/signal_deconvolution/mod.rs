//! Signal deconvolution. Divides fragment signal between the PSMs that can explain it, and performs the FDR on the parts.

mod algorithm;
mod fdr;
#[cfg(test)]
mod fdr_tests;
mod fit;
mod ion_index;
mod peptide;
mod signal;
mod split;
#[cfg(test)]
mod split_tests;
#[cfg(test)]
mod tests;

use std::collections::HashMap;

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedStr;
use rayon::prelude::*;
use rustc_hash::FxHashMap;

use crate::any_dia_data::{with_dia_data, AnyDIAData};
use crate::candidate::{Candidate, CandidateCollection};
use crate::fragment_competition::algorithm::validate_no_nan;
use crate::isolation::IsolatedPrecursor;
use crate::isotope::isotope_eligible_fragments;
use crate::numeric::functions::expit;
use crate::peak_group_scoring::feature_block::FeatureBlock;
use crate::peak_group_scoring::utils::shares;
use crate::precursor::Precursor;
use crate::speclib_flat::{check_lengths, ShortIons};
use crate::traits::{DIADataTrait, MobilityFilter};
use crate::SpecLibFlat;
use algorithm::{elution_profile, own_evidence, CandidatePeak};
use fdr::Psm;
use peptide::number_peptides;
use signal::LibraryIons;
use split::{Split, SplitFeatures, Twins};

/// PSMs up to this q-value in the first FDR claim signal of others.
const MAX_CLAIM_Q_VALUE: f64 = 0.1;
/// Minimum expected signal of `IsolatedPrecursor::fragment_rows` that no other window than the own one reaches
const OWN_WINDOW_ONLY: f64 = f64::INFINITY;

/// The description below comes from `src/signal_deconvolution/DOCS.md`. It gives the problem and the steps.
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

    /// The FDR on the divided signal of the PSMs of a run, see above.
    ///
    /// The arrays and lists have one value per PSM, at most one PSM per precursor. `precursor_idx[i]` and `rank[i]`
    /// identify its candidate in `candidates`. `proba[i]` and `q_value[i]` are its decoy probability and its q-value in
    /// the first FDR. `sequence[i]`, `mods[i]` and `mod_sites[i]` describe its peptide as in the library.
    ///
    /// With `competitive`, only the best PSM of each elution group and channel stays. Without a `seed`, each call uses
    /// another one.
    ///
    /// Returns the rows of the PSMs that stay, from the best to the worst, their decoy probabilities and their q-values.
    /// The last value is the number of PSMs that were removed by the steps 1 (`same_ions`), 4 (`twins`) and 5
    /// (`explained`).
    ///
    /// Raises `ValueError` if the inputs have different lengths, `proba` contains NaN, a precursor is repeated or not in
    /// `lib`, or a PSM is not in `candidates`.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    #[pyo3(signature = (dia_data, lib, candidates, precursor_idx, rank, proba, q_value, sequence, mods, mod_sites, *, competitive, seed))]
    fn perform_fdr<'py>(
        &self,
        py: Python<'py>,
        dia_data: AnyDIAData<'_>,
        lib: &SpecLibFlat,
        candidates: &CandidateCollection,
        precursor_idx: PyReadonlyArray1<'_, u64>,
        rank: PyReadonlyArray1<'_, u64>,
        proba: PyReadonlyArray1<'_, f64>,
        q_value: PyReadonlyArray1<'_, f64>,
        sequence: Vec<PyBackedStr>,
        mods: Vec<PyBackedStr>,
        mod_sites: Vec<PyBackedStr>,
        competitive: bool,
        seed: Option<u64>,
    ) -> PyResult<(
        Bound<'py, PyArray1<u64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
        HashMap<&'static str, usize>,
    )> {
        let (precursor_idx, rank) = (precursor_idx.as_slice()?, rank.as_slice()?);
        let (proba, q_value) = (proba.as_slice()?, q_value.as_slice()?);
        let lengths = [
            ("rank", rank.len()),
            ("proba", proba.len()),
            ("q_value", q_value.len()),
            ("sequence", sequence.len()),
            ("mods", mods.len()),
            ("mod_sites", mod_sites.len()),
        ];
        check_lengths("PSM", precursor_idx.len(), &lengths).map_err(PyValueError::new_err)?;
        let positions = positions_in(lib, precursor_idx).map_err(PyValueError::new_err)?;
        let charge: Vec<u8> = positions.iter().map(|&at| lib.charge_at(at)).collect();
        let peptides = number_peptides(&charge, &sequence, &mods, &mod_sites);
        let candidates = candidates.select(precursor_idx.to_vec(), rank.to_vec())?;
        let candidate_of: FxHashMap<u64, &Candidate> = (candidates.iter())
            .map(|candidate| (candidate.precursor_idx as u64, candidate))
            .collect();
        if candidate_of.len() < precursor_idx.len() {
            return Err(PyValueError::new_err("a precursor is given more than once"));
        }
        let mut psms: Vec<Psm> = (0..precursor_idx.len())
            .map(|row| Psm {
                row,
                candidate: candidate_of[&precursor_idx[row]],
                proba: proba[row],
                is_plausible: q_value[row] <= MAX_CLAIM_Q_VALUE,
                is_decoy: lib.is_decoy_at(positions[row]),
                elution_group: lib.elution_group_idx_at(positions[row]) as i64,
                channel: lib.channel_at(positions[row]),
                peptide: peptides[row],
            })
            .collect();
        sort_best_first(&mut psms).map_err(PyValueError::new_err)?;
        let seed = seed.unwrap_or_else(rand::random);
        let (psms, scored, removed) = with_dia_data!(dia_data, |data| self.second_fdr(
            data,
            lib,
            psms,
            // The limits of the own evidence were set on data without ion mobility. On diaPASEF data they remove mostly
            // confident targets: 4 % of the precursors of an MBR step.
            !data.has_mobility(),
            competitive,
            seed
        ))
        .map_err(PyValueError::new_err)?;
        let rows: Vec<u64> = (scored.iter())
            .map(|scored| psms[scored.psm].row as u64)
            .collect();
        let proba: Vec<f64> = scored.iter().map(|scored| expit(scored.logit)).collect();
        let q_values: Vec<f64> = scored.iter().map(|scored| scored.q_value).collect();
        Ok((
            rows.into_pyarray(py),
            proba.into_pyarray(py),
            q_values.into_pyarray(py),
            HashMap::from([
                ("same_ions", removed.same_ions),
                ("twins", removed.twins),
                ("explained", removed.explained),
            ]),
        ))
    }
}

/// The position of each precursor in `lib`.
fn positions_in(lib: &SpecLibFlat, precursor_idx: &[u64]) -> Result<Vec<usize>, String> {
    (precursor_idx.iter())
        .map(|&idx| {
            lib.position_of(idx as usize)
                .ok_or_else(|| format!("precursor {idx} is not in the spectral library"))
        })
        .collect()
}

/// Sorts the PSMs from the best to the worst. The precursor breaks a tie.
fn sort_best_first(psms: &mut [Psm]) -> Result<(), String> {
    validate_no_nan("proba", psms.iter().map(|psm| psm.proba))?;
    psms.sort_unstable_by(|a, b| {
        (a.proba.total_cmp(&b.proba)).then(a.precursor_idx().cmp(&b.precursor_idx()))
    });
    Ok(())
}

/// The signal of PSMs, divided between them.
struct SignalSplit {
    /// The values of `SplitFeatures`, PSM after PSM
    features: Vec<f32>,
    /// Retention time of each apex in seconds
    apex: Vec<f32>,
    twins: Vec<Twins>,
}

impl SignalDeconvolution {
    fn signal_split<T: DIADataTrait + Sync>(
        &self,
        dia_data: &T,
        lib: &SpecLibFlat,
        psms: &[Psm],
    ) -> Result<SignalSplit, String> {
        let candidates: Vec<&Candidate> = psms.iter().map(|psm| psm.candidate).collect();
        let peaks = self.candidate_peaks(dia_data, lib, &candidates, true)?;
        // Neighbours in time compete for the same raw peaks. If they follow each other, these peaks are still in the
        // cache of the processor.
        let mut in_window_order: Vec<(usize, &Candidate, CandidatePeak)> =
            (candidates.into_iter().zip(peaks).enumerate())
                .map(|(row, (candidate, peak))| (row, candidate, peak))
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
        let is_plausible: Vec<bool> = rows.iter().map(|&row| psms[row].is_plausible).collect();
        let split = Split::new(
            dia_data,
            peaks,
            &is_plausible,
            self.fwhm_rt,
            self.fwhm_mobility,
            self.mass_tolerance,
        );
        let split_features: Vec<SplitFeatures> = (rows.par_iter().enumerate())
            .map(|(c, &row)| split.features(c, psms[row].logit()))
            .collect();
        let mut twins = split.twins();
        (twins.iter_mut()).for_each(|twins| twins.pair = twins.pair.map(|c| rows[c]));
        let num_features = SplitFeatures::NAMES.len();
        let mut features = vec![0.0; rows.len() * num_features];
        let mut apex = vec![0.0; rows.len()];
        for ((&row, of_row), time) in rows.iter().zip(split_features).zip(split.into_apex()) {
            features[row * num_features..][..num_features].copy_from_slice(&of_row.values());
            apex[row] = time;
        }
        Ok(SignalSplit {
            features,
            twins,
            apex,
        })
    }

    /// The share of the evidence for each of `best_first` that remains next to the better ones, about 0 to 1.
    fn own_evidence<T: DIADataTrait + Sync>(
        &self,
        dia_data: &T,
        lib: &SpecLibFlat,
        best_first: &[&Candidate],
    ) -> Result<Vec<f64>, String> {
        let peaks = self.candidate_peaks(dia_data, lib, best_first, false)?;
        Ok(own_evidence(
            dia_data,
            &peaks,
            self.mass_tolerance,
            self.fwhm_mobility,
        ))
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
