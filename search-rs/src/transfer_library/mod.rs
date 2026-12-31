//! Builds the transfer library from the PSMs and fragments of all runs.

use std::collections::HashMap;

use alphabase_core::constants::modification::{ModificationMasses, ModificationPatterns};
use alphabase_core::spectral_library::base::{BasePrecursors, FlatFragmentColumns, SpecLibBase};
use numpy::{IntoPyArray, PyArrayMethods, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyIterator};
use rayon::prelude::*;

use crate::alphabase::{fragment_type_list, mass_constants};
use crate::utils::{check_lengths, dict_array, dict_column};

#[cfg(test)]
mod tests;

/// The PSMs of all runs. Value `i` of each column is PSM `i`.
#[derive(Default)]
struct Psms {
    /// The position of the run of each PSM
    run: Vec<u32>,
    precursor_idx: Vec<i64>,
    sequence: Vec<String>,
    mods: Vec<String>,
    mod_sites: Vec<String>,
    charge: Vec<u8>,
    proba: Vec<f64>,
    rt_library: Vec<f64>,
    rt_observed: Vec<f64>,
    /// None for the max normalization of the retention time
    rt_calibrated: Option<Vec<f64>>,
}

impl Psms {
    fn read(psms: &Bound<'_, PyDict>) -> PyResult<Self> {
        let p = "PSM";
        let strings = |name: &str| -> PyResult<Vec<String>> {
            psms.get_item(name)?
                .ok_or_else(|| {
                    PyValueError::new_err(format!("The {p} column '{name}' is missing"))
                })?
                .extract()
        };
        let psms = Self {
            run: dict_column(psms, p, "run")?,
            precursor_idx: dict_column(psms, p, "precursor_idx")?,
            sequence: strings("sequence")?,
            mods: strings("mods")?,
            mod_sites: strings("mod_sites")?,
            charge: dict_column(psms, p, "charge")?,
            proba: dict_column(psms, p, "proba")?,
            rt_library: dict_column(psms, p, "rt_library")?,
            rt_observed: dict_column(psms, p, "rt_observed")?,
            rt_calibrated: if psms.contains("rt_calibrated")? {
                Some(dict_column(psms, p, "rt_calibrated")?)
            } else {
                None
            },
        };
        let n = psms.run.len();
        check_lengths(
            p,
            n,
            &[
                ("precursor_idx", psms.precursor_idx.len()),
                ("sequence", psms.sequence.len()),
                ("mods", psms.mods.len()),
                ("mod_sites", psms.mod_sites.len()),
                ("charge", psms.charge.len()),
                ("proba", psms.proba.len()),
                ("rt_library", psms.rt_library.len()),
                ("rt_observed", psms.rt_observed.len()),
                (
                    "rt_calibrated",
                    psms.rt_calibrated.as_ref().map_or(n, Vec::len),
                ),
            ],
        )
        .map_err(PyValueError::new_err)?;
        Ok(psms)
    }

    /// The PSMs with the lowest `proba` of each modified sequence, at most `keep_top`, sorted by modified sequence.
    fn select_top(&self, keep_top: usize) -> Vec<usize> {
        let peptide = |i: usize| (&self.sequence[i], &self.mods[i], &self.mod_sites[i]);
        let mut order: Vec<usize> = (0..self.run.len()).collect();
        order.par_sort_unstable_by(|&a, &b| {
            peptide(a)
                .cmp(&peptide(b))
                .then(self.proba[a].total_cmp(&self.proba[b]))
                .then(self.precursor_idx[a].cmp(&self.precursor_idx[b]))
                .then(self.run[a].cmp(&self.run[b]))
        });
        order
            .chunk_by(|&a, &b| peptide(a) == peptide(b))
            .flat_map(|psms| &psms[..psms.len().min(keep_top)])
            .copied()
            .collect()
    }

    /// The normalized retention time of the PSMs `selected`.
    ///
    /// With a calibrated RT, the start of the gradient has the library RT, corrected by the deviation from the calibration.
    /// The end of the gradient has the observed RT. The observed RT is the weight between the two.
    fn normalize_rt(&self, selected: &[usize]) -> Vec<f64> {
        let normalize = |rt: Vec<f64>| -> Vec<f64> {
            let max = rt.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            rt.into_iter().map(|rt| rt / max).collect()
        };
        let max_norm = normalize(selected.iter().map(|&i| self.rt_observed[i]).collect());
        let Some(rt_calibrated) = &self.rt_calibrated else {
            return max_norm;
        };
        let calibrated_norm = normalize(
            selected
                .iter()
                .map(|&i| {
                    let deviation = (self.rt_observed[i] - rt_calibrated[i]) / rt_calibrated[i];
                    self.rt_library[i] * (1.0 + deviation)
                })
                .collect(),
        );
        max_norm
            .iter()
            .zip(calibrated_norm)
            .map(|(max, calibrated)| (1.0 - max) * calibrated + max * max)
            .collect()
    }
}

/// Builds the transfer library, and returns the columns of its precursors and its dense fragment tables.
///
/// - `psms`: `run` (u32), `precursor_idx` (i64), the lists `sequence`, `mods` and `mod_sites`, `charge` (u8), and `proba`,
///   `rt_library`, `rt_observed` and optional `rt_calibrated` (f64). Without `rt_calibrated`, the RT is divided by its maximum.
/// - `fragments`: an iterator with the fragments of each run, so that only one run is in memory: `precursor_idx` (i64),
///   `type`, `loss_type`, `charge` and `position` (u8), `intensity` and `correlation` (f32).
/// - `fragment_types`, `aa_mass`, `proton_mass`, `h2o_mass`: as in `SpecLibFlat.from_base_library`.
/// - `mod_mass`, `mod_loss_mass`: alphabase `MOD_MASS` and `MOD_LOSS_MASS`.
///
/// The precursor columns are `psm` (the position in `psms`), `frag_start_idx`, `frag_stop_idx`, `rt_norm` and `use_for_ms2`.
/// The tables are `fragment_mz`, `fragment_intensity` and `fragment_correlation`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (psms, fragments, fragment_types, mod_mass, mod_loss_mass, aa_mass, proton_mass, h2o_mass, *, keep_top, precursor_correlation_cutoff, fragment_correlation_ratio))]
pub fn build_transfer_library<'py>(
    py: Python<'py>,
    psms: &Bound<'py, PyDict>,
    fragments: &Bound<'py, PyIterator>,
    fragment_types: &Bound<'py, PyDict>,
    mod_mass: HashMap<String, f64>,
    mod_loss_mass: HashMap<String, f64>,
    aa_mass: PyReadonlyArray1<'py, f64>,
    proton_mass: f64,
    h2o_mass: f64,
    keep_top: usize,
    precursor_correlation_cutoff: f32,
    fragment_correlation_ratio: f32,
) -> PyResult<Bound<'py, PyDict>> {
    let psms = Psms::read(psms)?;
    let constants = mass_constants(aa_mass, proton_mass, h2o_mass)?;
    let types = fragment_type_list(fragment_types)?;
    let masses = ModificationMasses {
        mass: mod_mass,
        modloss: mod_loss_mass,
    };
    let (selected, mut library) = py
        .detach(|| {
            let selected = psms.select_top(keep_top);
            let strings = |column: &[String]| -> Vec<String> {
                selected.iter().map(|&i| column[i].clone()).collect()
            };
            let (patterns, modification) = ModificationPatterns::parse(
                &strings(&psms.mods),
                &strings(&psms.mod_sites),
                &masses,
            )?;
            let precursors = BasePrecursors {
                sequence: strings(&psms.sequence),
                charge: selected.iter().map(|&i| psms.charge[i]).collect(),
                modification,
                patterns,
            };
            let mut library = SpecLibBase::new(precursors, types)?;
            library.calc_fragment_mz(&constants)?;
            Ok((selected, library))
        })
        .map_err(|e: String| PyValueError::new_err(e))?;

    let mut num_runs = 0;
    for fragments in fragments.try_iter()? {
        add_run(
            &mut library,
            &precursor_rows(&psms, &selected, num_runs).map_err(PyValueError::new_err)?,
            fragments?.cast::<PyDict>()?,
        )?;
        num_runs += 1;
    }
    if psms.run.iter().any(|&run| run >= num_runs) {
        return Err(PyValueError::new_err("A run with PSMs has no fragments"));
    }

    let (use_for_ms2, rt_norm) = py.detach(|| {
        let use_for_ms2: Vec<bool> = library
            .precursor_fragments_mut()
            .into_par_iter()
            .map(|(intensity, correlation)| {
                filter_precursor(
                    intensity,
                    correlation,
                    precursor_correlation_cutoff,
                    fragment_correlation_ratio,
                )
            })
            .collect();
        (use_for_ms2, psms.normalize_rt(&selected))
    });

    let result = PyDict::new(py);
    result.set_item("psm", selected.into_pyarray(py))?;
    result.set_item("rt_norm", rt_norm.into_pyarray(py))?;
    result.set_item("use_for_ms2", use_for_ms2.into_pyarray(py))?;
    let num_types = library.charged_frag_types.len();
    for (name, table) in [
        ("fragment_mz", library.fragment_mz),
        ("fragment_intensity", library.fragment_intensity),
        ("fragment_correlation", library.fragment_correlation),
    ] {
        let shape = [table.len() / num_types, num_types];
        result.set_item(name, table.into_pyarray(py).reshape(shape)?)?;
    }
    result.set_item("frag_start_idx", library.frag_start_idx.into_pyarray(py))?;
    result.set_item("frag_stop_idx", library.frag_stop_idx.into_pyarray(py))?;
    Ok(result)
}

/// The precursor of the library for each `precursor_idx` of `run`, which is only unique within a run.
fn precursor_rows(
    psms: &Psms,
    selected: &[usize],
    run: u32,
) -> Result<HashMap<i64, usize>, String> {
    let mut rows = HashMap::new();
    for (row, &psm) in selected.iter().enumerate() {
        if psms.run[psm] == run && rows.insert(psms.precursor_idx[psm], row).is_some() {
            return Err("The precursor_idx of a run is not unique".to_string());
        }
    }
    Ok(rows)
}

/// Adds the `fragments` of one run to `library`.
fn add_run(
    library: &mut SpecLibBase,
    precursor_rows: &HashMap<i64, usize>,
    fragments: &Bound<'_, PyDict>,
) -> PyResult<()> {
    let f = "fragment";
    let precursor_idx = dict_array::<i64>(fragments, f, "precursor_idx")?;
    let fragment_type = dict_array::<u8>(fragments, f, "type")?;
    let loss_type = dict_array::<u8>(fragments, f, "loss_type")?;
    let charge = dict_array::<u8>(fragments, f, "charge")?;
    let position = dict_array::<u8>(fragments, f, "position")?;
    let intensity = dict_array::<f32>(fragments, f, "intensity")?;
    let correlation = dict_array::<f32>(fragments, f, "correlation")?;
    library
        .update_dense_matrices(
            &FlatFragmentColumns {
                precursor_idx: precursor_idx.as_slice()?,
                fragment_type: fragment_type.as_slice()?,
                loss_type: loss_type.as_slice()?,
                charge: charge.as_slice()?,
                position: position.as_slice()?,
                intensity: intensity.as_slice()?,
                correlation: correlation.as_slice()?,
            },
            precursor_rows,
        )
        .map_err(PyValueError::new_err)
}

/// Removes the intensity where the correlation is not above `fragment_correlation_ratio` times the median correlation of
/// the precursor. Returns whether this median is above `precursor_correlation_cutoff`.
fn filter_precursor(
    intensity: &mut [f32],
    correlation: &[f32],
    precursor_correlation_cutoff: f32,
    fragment_correlation_ratio: f32,
) -> bool {
    let mut observed: Vec<f32> = intensity
        .iter()
        .zip(correlation)
        .filter(|(&intensity, _)| intensity > 0.0)
        .map(|(_, &correlation)| correlation)
        .collect();
    let median = median(&mut observed);
    let cutoff = median * fragment_correlation_ratio;
    for (intensity, &correlation) in intensity.iter_mut().zip(correlation) {
        let is_kept = correlation > cutoff;
        if !is_kept {
            *intensity = 0.0;
        }
    }
    median > precursor_correlation_cutoff
}

/// The median as in numpy, 0 without values.
fn median(values: &mut [f32]) -> f32 {
    values.sort_unstable_by(f32::total_cmp);
    let middle = values.len() / 2;
    match values.len() {
        0 => 0.0,
        n if n % 2 == 1 => values[middle],
        _ => (values[middle - 1] + values[middle]) / 2.0,
    }
}
