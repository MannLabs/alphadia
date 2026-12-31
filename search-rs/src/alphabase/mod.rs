//! Python bindings of the `alphabase_core` functions, and the conversion of their inputs.

use crate::utils::{check_lengths, dict_array, dict_column, require_c_contiguous};
use alphabase_core::constants::modification::ModificationPatterns;
use alphabase_core::peptide::fragment::FragmentType;
use alphabase_core::peptide::mass_calc::MassConstants;
use alphabase_core::spectral_library::decoy::{self, DecoyType};
use alphabase_core::spectral_library::Targets;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

pub(crate) fn mass_constants(
    aa_mass: PyReadonlyArray1<'_, f64>,
    proton: f64,
    h2o: f64,
) -> PyResult<MassConstants> {
    Ok(MassConstants {
        aa_mass: aa_mass.as_array().to_vec(),
        proton,
        h2o,
    })
}

pub(crate) fn modification_patterns(
    modifications: &Bound<'_, PyDict>,
) -> PyResult<ModificationPatterns> {
    let m = "modification";
    Ok(ModificationPatterns {
        offsets: dict_column(modifications, m, "offsets")?,
        sites: dict_column(modifications, m, "sites")?,
        masses: dict_column(modifications, m, "masses")?,
        modloss: dict_column(modifications, m, "modloss")?,
        mass_sum: dict_column(modifications, m, "mass_sum")?,
    })
}

pub(crate) fn fragment_type_list(
    fragment_types: &Bound<'_, PyDict>,
) -> PyResult<Vec<FragmentType>> {
    let f = "fragment type";
    let ref_ion: Vec<u8> = dict_column(fragment_types, f, "ref_ion")?;
    let charge: Vec<u8> = dict_column(fragment_types, f, "charge")?;
    let delta_mass: Vec<f64> = dict_column(fragment_types, f, "delta_mass")?;
    let series_id: Vec<u8> = dict_column(fragment_types, f, "series_id")?;
    let loss_id: Vec<u8> = dict_column(fragment_types, f, "loss_id")?;
    let direction_id: Vec<i8> = dict_column(fragment_types, f, "direction_id")?;
    check_lengths(
        f,
        ref_ion.len(),
        &[
            ("charge", charge.len()),
            ("delta_mass", delta_mass.len()),
            ("series_id", series_id.len()),
            ("loss_id", loss_id.len()),
            ("direction_id", direction_id.len()),
        ],
    )
    .map_err(PyValueError::new_err)?;
    if ref_ion.iter().any(|ion| !matches!(ion, b'b' | b'y')) {
        return Err(PyValueError::new_err("The ref_ion must be b or y"));
    }
    Ok((0..ref_ion.len())
        .map(|i| FragmentType {
            ref_ion: ref_ion[i],
            charge: charge[i],
            delta_mass: (!delta_mass[i].is_nan()).then_some(delta_mass[i]),
            series_id: series_id[i],
            loss_id: loss_id[i],
            direction_id: direction_id[i],
        })
        .collect())
}

/// The precursor columns that the functions of `alphabase_core` take, borrowed from numpy.
pub(crate) struct TargetColumns<'py> {
    sequence: PyReadonlyArray2<'py, u8>,
    naa: PyReadonlyArray1<'py, u8>,
    charge: PyReadonlyArray1<'py, u8>,
    modification: PyReadonlyArray1<'py, u32>,
}

impl<'py> TargetColumns<'py> {
    pub(crate) fn read(targets: &Bound<'py, PyDict>) -> PyResult<Self> {
        let t = "target";
        let sequence: PyReadonlyArray2<'py, u8> = targets
            .get_item("sequence")?
            .ok_or_else(|| PyValueError::new_err("The target column 'sequence' is missing"))?
            .extract()
            .map_err(|e| {
                PyValueError::new_err(format!(
                    "The target column 'sequence' must be a 2-dimensional u8 array: {e}"
                ))
            })?;
        require_c_contiguous(&*sequence, "sequence")?;
        Ok(Self {
            sequence,
            naa: dict_array(targets, t, "nAA")?,
            charge: dict_array(targets, t, "charge")?,
            modification: dict_array(targets, t, "modification")?,
        })
    }

    pub(crate) fn targets(&self) -> PyResult<Targets<'_>> {
        Ok(Targets {
            sequences: self.sequence.as_slice()?,
            sequence_width: self.sequence.shape()[1],
            naa: self.naa.as_slice()?,
            charge: self.charge.as_slice()?,
            modification: self.modification.as_slice()?,
        })
    }
}

/// For each target, whether alphaDIA `DecoyGenerator` keeps its decoy, and the precursor m/z of the decoy.
///
/// The arguments are those of `SpecLibFlat.from_base_library`, `targets` without the fragment rows. A
/// decoy is removed if its sequence is the sequence of a target.
#[pyfunction]
pub fn decoy_precursors<'py>(
    py: Python<'py>,
    targets: &Bound<'py, PyDict>,
    modifications: &Bound<'py, PyDict>,
    aa_mass: PyReadonlyArray1<'py, f64>,
    proton_mass: f64,
    h2o_mass: f64,
    decoy_type: &str,
) -> PyResult<(Bound<'py, PyArray1<bool>>, Bound<'py, PyArray1<f64>>)> {
    let decoy_type = DecoyType::parse(decoy_type).map_err(PyValueError::new_err)?;
    let constants = mass_constants(aa_mass, proton_mass, h2o_mass)?;
    let patterns = modification_patterns(modifications)?;
    let columns = TargetColumns::read(targets)?;
    let targets = columns.targets()?;
    let (keep, mz) = py
        .detach(|| decoy::decoy_precursors(&targets, &patterns, &constants, decoy_type))
        .map_err(PyValueError::new_err)?;
    Ok((keep.into_pyarray(py), mz.into_pyarray(py)))
}
