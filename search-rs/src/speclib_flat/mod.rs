//! The flat spectral library of the search.
//!
//! A library is built once from [`LibraryColumns`], which hold the library values. The columns do not
//! change after that. A [`SpecLibFlat`] is a view of these columns that selects precursors. A view also
//! holds the values that change for each raw file and calibration: the library RT scaled to the run,
//! and the search RT and m/z. `for_run`, `subset` and `calibrated` return a new view. All views share
//! the library columns and do not copy them.

use crate::calibration::CalibrationEstimator;
use crate::isotope::MONOISOTOPIC;
use crate::precursor::Precursor;
use crate::utils::{dict_array, require_c_contiguous};
use alphabase_core::peptide::fragment::{self, FragmentType};
use alphabase_core::peptide::mass_calc::{MassConstants, ModificationPatterns};
use alphabase_core::spectral_library::decoy::{self, DecoyType};
use alphabase_core::spectral_library::flat::{
    self, DenseFragments, FlatPrecursors, FlattenParameters,
};
use alphabase_core::spectral_library::Targets;
use numpy::{
    Element, IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::path::PathBuf;
use std::sync::Arc;

mod compact;
mod hdf;
use compact::{gather_rows, gather_usize, LibraryData};
pub use hdf::read_flat_hdf;

/// The columns of a flat spectral library, with the library values.
///
/// The precursor columns have one value per precursor, in any order. The fragments of a precursor are
/// `flat_frag_start_idx..flat_frag_stop_idx` in the fragment columns. The field names follow the column
/// names of the alphabase flat library.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LibraryColumns {
    pub precursor_idx: Vec<usize>,
    pub precursor_mz_library: Vec<f32>,
    /// Normalized library RT
    pub precursor_rt_library: Vec<f32>,
    pub precursor_naa: Vec<u8>,
    pub precursor_charge: Vec<u8>,
    /// 1 for a decoy, 0 for a target
    pub precursor_decoy: Vec<u8>,
    /// Targets and their decoys share the elution group.
    pub precursor_elution_group_idx: Vec<usize>,
    /// Multiplexing channel
    pub precursor_channel: Vec<i64>,
    pub flat_frag_start_idx: Vec<usize>,
    pub flat_frag_stop_idx: Vec<usize>,
    pub fragment_mz_library: Vec<f32>,
    pub fragment_intensity: Vec<f32>,
    pub fragment_cardinality: Vec<u8>,
    pub fragment_charge: Vec<u8>,
    pub fragment_loss_type: Vec<u8>,
    pub fragment_number: Vec<u8>,
    pub fragment_position: Vec<u8>,
    pub fragment_type: Vec<u8>,
    /// Library isotope abundances M0, M+1, .. of the precursors for the MS1 features, `num_isotopes` per
    /// precursor, row-major [precursor, isotope]: the alphabase columns `i_0`, `i_1`, ... Empty if the
    /// library has none.
    pub precursor_isotope_intensity: Vec<f32>,
    /// Number of isotope abundances per precursor in `precursor_isotope_intensity`, 0 if the library has none.
    pub num_isotopes: usize,
    /// Library ion mobility (1/K0) of the precursors: the alphabase column `mobility_library`. Empty if the
    /// library has none. 0 or NaN means that the precursor has none.
    pub precursor_mobility_library: Vec<f32>,
}

/// Search fragment m/z values that differ from the library values.
///
/// The values of the precursors of the view are stored back to back.
/// The values of precursor `i` of the view are `values[offsets[i]..offsets[i + 1]]`.
#[derive(Clone, Debug)]
struct FragmentMz {
    offsets: Vec<u32>,
    values: Vec<f32>,
}

/// A view of a flat spectral library: a selection of precursors and their search values.
///
/// A view does not change. `for_run`, `subset` and `calibrated` return a new view.
#[pyclass(frozen, skip_from_py_object)]
#[derive(Clone, Debug)]
pub struct SpecLibFlat {
    /// The library columns, sorted by `precursor_idx`. The fragment columns keep their order.
    data: Arc<LibraryData>,

    /// Positions in `data` of the precursors of this view, ascending.
    /// Because `data` is sorted by `precursor_idx`, the precursors of the view are also sorted.
    rows: Vec<u32>,

    /// Library RT of the precursors in `rows`. For a view made by `for_run`, the RT is scaled to the run.
    /// A calibration model learns `rt_observed` as a function of this value.
    precursor_rt_library: Vec<f32>,

    /// Search RT of the precursors in `rows`: the library RT or the calibrated RT.
    precursor_rt: Vec<f32>,

    /// Search m/z of the precursors in `rows`: the library m/z or the calibrated m/z.
    precursor_mz: Vec<f32>,

    /// Search ion mobility of the precursors in `rows`: the library mobility or the calibrated mobility.
    /// NaN for a precursor without a library mobility.
    precursor_mobility: Vec<f32>,

    /// Search m/z of the fragments of the precursors in `rows`. None if they are the library m/z.
    fragment_mz: Option<FragmentMz>,

    /// Whether `precursor_rt` is the calibrated RT, see `calibrated`.
    rt_calibrated: bool,

    /// Whether `precursor_mz` is the calibrated m/z, see `calibrated`.
    precursor_mz_calibrated: bool,

    /// Whether `precursor_mobility` is the calibrated mobility, see `calibrated`.
    mobility_calibrated: bool,

    /// The precursors of each elution group, as positions in `data`. All views of a library share it.
    elution_groups: Arc<ElutionGroupIndex>,
}

/// The precursors of each elution group, as positions in the library columns.
#[derive(Debug)]
struct ElutionGroupIndex {
    /// positions, grouped by elution group
    order: Vec<u32>,
    /// start of each group in `order`, and the end of the last group
    group_start: Vec<u32>,
    /// group of each position, as a position in `group_start`
    group_of: Vec<u32>,
}

impl ElutionGroupIndex {
    fn new(elution_group: &[u32]) -> Self {
        let mut order: Vec<u32> = (0..elution_group.len() as u32).collect();
        order.sort_unstable_by_key(|&i| (elution_group[i as usize], i));
        let mut group_start = Vec::new();
        let mut group_of = vec![0u32; elution_group.len()];
        for (position, &i) in order.iter().enumerate() {
            let is_new_group = position == 0
                || elution_group[i as usize] != elution_group[order[position - 1] as usize];
            if is_new_group {
                group_start.push(position as u32);
            }
            group_of[i as usize] = (group_start.len() - 1) as u32;
        }
        group_start.push(order.len() as u32);
        Self {
            order,
            group_start,
            group_of,
        }
    }

    fn members(&self, row: usize) -> &[u32] {
        let group = self.group_of[row] as usize;
        &self.order[self.group_start[group] as usize..self.group_start[group + 1] as usize]
    }
}

/// Names of the columns that `precursor_table` can return.
const PRECURSOR_TABLE_COLUMNS: [&str; 13] = [
    "precursor_idx",
    "mz_library",
    "mz",
    "rt_library",
    "rt",
    "mobility",
    "nAA",
    "charge",
    "decoy",
    "elution_group_idx",
    "channel",
    "flat_frag_start_idx",
    "flat_frag_stop_idx",
];

/// Returns the isotope abundances `i_0`, `i_1`, ... of `precursors`, up to the first that is missing.
fn isotope_columns(precursors: &Bound<'_, PyDict>) -> PyResult<Vec<Vec<f32>>> {
    let mut isotopes: Vec<Vec<f32>> = Vec::new();
    while precursors.contains(format!("i_{}", isotopes.len()))? {
        isotopes.push(dict_column(
            precursors,
            "precursor",
            &format!("i_{}", isotopes.len()),
        )?);
    }
    Ok(isotopes)
}

fn mass_constants(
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

fn modification_patterns(modifications: &Bound<'_, PyDict>) -> PyResult<ModificationPatterns> {
    let m = "modification";
    let masses: Vec<f64> = dict_column(modifications, m, "masses")?;
    Ok(ModificationPatterns {
        offsets: dict_column(modifications, m, "offsets")?,
        sites: dict_column(modifications, m, "sites")?,
        modloss: if modifications.contains("modloss")? {
            dict_column(modifications, m, "modloss")?
        } else {
            vec![0.0; masses.len()]
        },
        masses,
        mass_sum: dict_column(modifications, m, "mass_sum")?,
    })
}

fn fragment_type_list(fragment_types: &Bound<'_, PyDict>) -> PyResult<Vec<FragmentType>> {
    let f = "fragment type";
    let from_b: Vec<u8> = dict_column(fragment_types, f, "from_b")?;
    let charge: Vec<u8> = dict_column(fragment_types, f, "charge")?;
    let delta_mass: Vec<f64> = dict_column(fragment_types, f, "delta_mass")?;
    let series: Vec<u8> = dict_column(fragment_types, f, "type")?;
    let loss_type: Vec<u8> = dict_column(fragment_types, f, "loss_type")?;
    let direction: Vec<i8> = dict_column(fragment_types, f, "direction")?;
    check_lengths(
        f,
        from_b.len(),
        &[
            ("charge", charge.len()),
            ("delta_mass", delta_mass.len()),
            ("type", series.len()),
            ("loss_type", loss_type.len()),
            ("direction", direction.len()),
        ],
    )
    .map_err(PyValueError::new_err)?;
    Ok((0..from_b.len())
        .map(|i| FragmentType {
            from_b: from_b[i] != 0,
            charge: charge[i],
            delta_mass: (!delta_mass[i].is_nan()).then_some(delta_mass[i]),
            series: series[i],
            loss_type: loss_type[i],
            direction: direction[i],
        })
        .collect())
}

/// The target columns that `from_base_library` and `decoy_precursors` take, borrowed from numpy.
struct TargetColumns<'py> {
    sequence: PyReadonlyArray2<'py, u8>,
    naa: PyReadonlyArray1<'py, u8>,
    charge: PyReadonlyArray1<'py, u8>,
    modification: PyReadonlyArray1<'py, u32>,
}

impl<'py> TargetColumns<'py> {
    fn read(targets: &Bound<'py, PyDict>) -> PyResult<Self> {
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

    fn targets(&self) -> PyResult<Targets<'_>> {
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

/// The dense fragment m/z values of `precursors`, as alphabase `create_fragment_mz_dataframe`.
///
/// The arguments are those of `SpecLibFlat.from_base_library`, `precursors` as `targets` without the fragment rows.
#[pyfunction]
pub fn calc_fragment_mz<'py>(
    py: Python<'py>,
    precursors: &Bound<'py, PyDict>,
    modifications: &Bound<'py, PyDict>,
    fragment_types: &Bound<'py, PyDict>,
    aa_mass: PyReadonlyArray1<'py, f64>,
    proton_mass: f64,
    h2o_mass: f64,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let constants = mass_constants(aa_mass, proton_mass, h2o_mass)?;
    let patterns = modification_patterns(modifications)?;
    let types = fragment_type_list(fragment_types)?;
    let columns = TargetColumns::read(precursors)?;
    let precursors = columns.targets()?;
    let mz = py
        .detach(|| fragment::calc_fragment_mz(&precursors, &patterns, &types, &constants))
        .map_err(PyValueError::new_err)?;
    let num_rows = mz.len().checked_div(types.len()).unwrap_or(0);
    mz.into_pyarray(py).reshape([num_rows, types.len()])
}

/// Returns a copy of the column `name` of `dict`, see `dict_array`. A contiguous column is one memcpy.
fn dict_column<T: Element + Copy>(
    dict: &Bound<'_, PyDict>,
    group: &str,
    name: &str,
) -> PyResult<Vec<T>> {
    Ok(dict_array::<T>(dict, group, name)?.as_array().to_vec())
}

/// The library ions of one precursor, borrowed from `SpecLibFlat` and unfiltered. A subset of the fields of
/// `Precursor`.
pub struct PrecursorView<'a> {
    pub precursor_idx: usize,
    pub fragment_mz_library: &'a [f32],
    pub fragment_intensity: &'a [f32],
    data: &'a LibraryData,
    fragment_start: usize,
}

impl PrecursorView<'_> {
    #[inline]
    fn annotation(&self, j: usize) -> &compact::FragmentAnnotation {
        self.data.fragment_annotations.get(self.fragment_start + j)
    }

    /// Charge of fragment `j`.
    #[inline]
    pub fn fragment_charge(&self, j: usize) -> u8 {
        self.annotation(j).charge
    }

    /// Loss type of fragment `j`.
    #[inline]
    pub fn fragment_loss_type(&self, j: usize) -> u8 {
        self.annotation(j).loss_type
    }

    /// Ion number of fragment `j`.
    #[inline]
    pub fn fragment_number(&self, j: usize) -> u8 {
        self.annotation(j).number
    }

    /// Ion type of fragment `j`.
    #[inline]
    pub fn fragment_type(&self, j: usize) -> u8 {
        self.annotation(j).fragment_type
    }
}

#[pymethods]
impl SpecLibFlat {
    /// Creates a library from the columns of an alphabase flat library.
    ///
    /// `precursors` and `fragments` hold the alphabase columns as 1-dimensional numpy arrays. Each field
    /// of `LibraryColumns` needs its column, with the same element type, except the isotope abundances:
    /// the precursor columns `i_0`, `i_1`, ... (f32) are read up to the first that is missing; without
    /// `i_0` the library has none. The precursor column `mobility_library` (f32) is optional. Other keys are ignored. The library values are the search values.
    ///
    /// Raises `ValueError` if a column is missing or has another type, or if the columns do not form a
    /// valid library, see `LibraryColumns`.
    #[staticmethod]
    fn from_columns(
        precursors: &Bound<'_, PyDict>,
        fragments: &Bound<'_, PyDict>,
    ) -> PyResult<Self> {
        let (p, f) = ("precursor", "fragment");
        let columns = LibraryColumns {
            precursor_idx: dict_column(precursors, p, "precursor_idx")?,
            precursor_mz_library: dict_column(precursors, p, "mz_library")?,
            precursor_rt_library: dict_column(precursors, p, "rt_library")?,
            precursor_naa: dict_column(precursors, p, "nAA")?,
            precursor_charge: dict_column(precursors, p, "charge")?,
            precursor_decoy: dict_column(precursors, p, "decoy")?,
            precursor_elution_group_idx: dict_column(precursors, p, "elution_group_idx")?,
            precursor_channel: dict_column(precursors, p, "channel")?,
            flat_frag_start_idx: dict_column(precursors, p, "flat_frag_start_idx")?,
            flat_frag_stop_idx: dict_column(precursors, p, "flat_frag_stop_idx")?,
            fragment_mz_library: dict_column(fragments, f, "mz_library")?,
            fragment_intensity: dict_column(fragments, f, "intensity")?,
            fragment_cardinality: dict_column(fragments, f, "cardinality")?,
            fragment_charge: dict_column(fragments, f, "charge")?,
            fragment_loss_type: dict_column(fragments, f, "loss_type")?,
            fragment_number: dict_column(fragments, f, "number")?,
            fragment_position: dict_column(fragments, f, "position")?,
            fragment_type: dict_column(fragments, f, "type")?,
            precursor_isotope_intensity: Vec::new(),
            num_isotopes: 0,
            precursor_mobility_library: if precursors.contains("mobility_library")? {
                dict_column(precursors, p, "mobility_library")?
            } else {
                Vec::new()
            },
        };
        let columns = columns
            .with_isotopes(&isotope_columns(precursors)?)
            .map_err(PyValueError::new_err)?;
        Self::new(columns).map_err(PyValueError::new_err)
    }

    /// Builds the flat library with decoys from the dense fragment tables of an alphabase base library.
    ///
    /// The result is the library that alphaDIA `DecoyGenerator`, `FlattenLibrary` and `InitFlatColumns`
    /// build with alphabase, see `alphabase_core::spectral_library::flat`. The decoys are not stored as dense tables.
    ///
    /// - `precursors`: the precursor columns of the flat library, as in `from_columns` but without
    ///   `flat_frag_start_idx` and `flat_frag_stop_idx`, sorted by `elution_group_idx`.
    /// - `source`: for each precursor, the row of its target in `targets` (u32). A decoy has the row of
    ///   the target it is made from.
    /// - `targets`: the target columns `sequence` (u8 matrix, one row per target, padded with zeros),
    ///   `nAA` (u8), `charge` (u8), `modification` (u32, the pattern in `modifications`),
    ///   `frag_start_idx` and `frag_stop_idx` (u64, the rows in the dense tables).
    /// - `modifications`: the modification patterns, the arrays `offsets` (u64), `sites` (i64),
    ///   `masses` (f64), `mass_sum` (f64) and optional `modloss` (f64), see `ModificationPatterns`.
    /// - `fragment_types`: one value per dense column: `from_b` (u8), `charge` (u8), `delta_mass` (f64,
    ///   NaN for the b and y types), `type` (u8), `loss_type` (u8), `direction` (i8).
    /// - `fragment_mz`, `fragment_intensity`: the dense tables of the targets (f32, C-contiguous).
    /// - `aa_mass` (f64), `proton_mass`, `h2o_mass`: the alphabase masses.
    ///
    /// Raises `ValueError` if the inputs do not form a library.
    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (precursors, source, targets, modifications, fragment_types, fragment_mz, fragment_intensity, aa_mass, proton_mass, h2o_mass, decoy_type, top_k, min_fragment_intensity))]
    fn from_base_library(
        py: Python<'_>,
        precursors: &Bound<'_, PyDict>,
        source: PyReadonlyArray1<'_, u32>,
        targets: &Bound<'_, PyDict>,
        modifications: &Bound<'_, PyDict>,
        fragment_types: &Bound<'_, PyDict>,
        fragment_mz: PyReadonlyArray2<'_, f32>,
        fragment_intensity: PyReadonlyArray2<'_, f32>,
        aa_mass: PyReadonlyArray1<'_, f64>,
        proton_mass: f64,
        h2o_mass: f64,
        decoy_type: &str,
        top_k: usize,
        min_fragment_intensity: f32,
    ) -> PyResult<Self> {
        let p = "precursor";
        let decoy_type = DecoyType::parse(decoy_type).map_err(PyValueError::new_err)?;
        let constants = mass_constants(aa_mass, proton_mass, h2o_mass)?;
        let patterns = modification_patterns(modifications)?;
        let types = fragment_type_list(fragment_types)?;
        let target_columns = TargetColumns::read(targets)?;
        let dense_columns = (
            dict_array::<usize>(targets, "target", "frag_start_idx")?,
            dict_array::<usize>(targets, "target", "frag_stop_idx")?,
        );
        for (array, name) in [
            (&fragment_mz, "fragment_mz"),
            (&fragment_intensity, "fragment_intensity"),
        ] {
            require_c_contiguous(&**array, name)?;
        }
        let precursor_decoy: Vec<u8> = dict_column(precursors, p, "decoy")?;
        let precursor_elution_group_idx: Vec<usize> =
            dict_column(precursors, p, "elution_group_idx")?;
        let flat = {
            let targets = target_columns.targets()?;
            let dense = DenseFragments {
                mz: fragment_mz.as_slice()?,
                intensity: fragment_intensity.as_slice()?,
                num_types: fragment_mz.shape()[1],
                frag_start_idx: dense_columns.0.as_slice()?,
                frag_stop_idx: dense_columns.1.as_slice()?,
            };
            if fragment_intensity.shape() != fragment_mz.shape() {
                return Err(PyValueError::new_err(
                    "fragment_mz and fragment_intensity have different shapes",
                ));
            }
            let flat_precursors = FlatPrecursors {
                source: source.as_slice()?,
                decoy: &precursor_decoy,
                elution_group_idx: &precursor_elution_group_idx,
            };
            let parameters = FlattenParameters {
                top_k,
                min_fragment_intensity,
                decoy_type,
            };
            py.detach(|| {
                flat::flatten(
                    &flat_precursors,
                    &targets,
                    &patterns,
                    &types,
                    &dense,
                    &constants,
                    parameters,
                )
            })
            .map_err(PyValueError::new_err)?
        };
        let columns = LibraryColumns {
            precursor_idx: dict_column(precursors, p, "precursor_idx")?,
            precursor_mz_library: dict_column(precursors, p, "mz_library")?,
            precursor_rt_library: dict_column(precursors, p, "rt_library")?,
            precursor_naa: dict_column(precursors, p, "nAA")?,
            precursor_charge: dict_column(precursors, p, "charge")?,
            precursor_decoy,
            precursor_elution_group_idx,
            precursor_channel: dict_column(precursors, p, "channel")?,
            flat_frag_start_idx: flat.flat_frag_start_idx,
            flat_frag_stop_idx: flat.flat_frag_stop_idx,
            fragment_mz_library: flat.mz,
            fragment_intensity: flat.intensity,
            fragment_cardinality: flat.cardinality,
            fragment_charge: flat.charge,
            fragment_loss_type: flat.loss_type,
            fragment_number: flat.number,
            fragment_position: flat.position,
            fragment_type: flat.fragment_type,
            precursor_isotope_intensity: Vec::new(),
            num_isotopes: 0,
            precursor_mobility_library: if precursors.contains("mobility_library")? {
                dict_column(precursors, p, "mobility_library")?
            } else {
                Vec::new()
            },
        };
        let columns = columns
            .with_isotopes(&isotope_columns(precursors)?)
            .map_err(PyValueError::new_err)?;
        py.detach(|| Self::new(columns))
            .map_err(PyValueError::new_err)
    }

    /// Reads the flat library that alphabase `SpecLibFlat.save_hdf` wrote to `path`.
    ///
    /// The library values are the search values.
    #[staticmethod]
    fn from_hdf(path: PathBuf) -> PyResult<Self> {
        read_flat_hdf(&path).map_err(PyValueError::new_err)
    }

    /// Returns the view for the search of a raw file.
    ///
    /// The view keeps only the precursors in `mz_range` and in `channels`, and has the library RT in
    /// `rt_range`. The search values are the library values.
    #[pyo3(signature = (rt_range, mz_range, channels = None))]
    fn for_run(
        &self,
        rt_range: (f32, f32),
        mz_range: (f32, f32),
        channels: Option<Vec<i64>>,
    ) -> Self {
        let data = &self.data;
        // The limits of `mz_range` are included. Without `channels`, the view keeps all channels.
        let rows: Vec<u32> = self
            .rows
            .iter()
            .copied()
            .filter(|&r| {
                let r = r as usize;
                let mz = data.precursor_mz_library[r];
                mz >= mz_range.0
                    && mz <= mz_range.1
                    && channels
                        .as_ref()
                        .is_none_or(|channels| channels.contains(&data.precursor_channel[r]))
            })
            .collect();

        // The minimum and the maximum library RT of the whole library become `rt_range`, not those of
        // this view. Thus all views get the same scaling, and the values are equal to alphaDIA
        // `_norm_to_rt`.
        let (rt_min, rt_max) = data
            .precursor_rt_library
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(min, max), &rt| {
                (min.min(rt as f64), max.max(rt as f64))
            });
        let (rt_start, rt_stop) = (rt_range.0 as f64, rt_range.1 as f64);
        let precursor_rt_library: Vec<f32> = rows
            .iter()
            .map(|&r| {
                let rt_norm = interp(
                    data.precursor_rt_library[r as usize] as f64,
                    rt_min,
                    rt_max,
                    0.0,
                    1.0,
                );
                interp(rt_norm, 0.0, 1.0, rt_start, rt_stop) as f32
            })
            .collect();

        Self {
            data: Arc::clone(data),
            precursor_rt: precursor_rt_library.clone(),
            precursor_rt_library,
            precursor_mz: gather_rows(&rows, &data.precursor_mz_library),
            precursor_mobility: rows
                .iter()
                .map(|&row| mobility_of(data, row as usize))
                .collect(),
            fragment_mz: None,
            rt_calibrated: false,
            precursor_mz_calibrated: false,
            mobility_calibrated: false,
            elution_groups: Arc::clone(&self.elution_groups),
            rows,
        }
    }

    /// Returns a view with only the precursors in `precursor_idx`. The search values are kept.
    ///
    /// Raises `ValueError` if a precursor is not in this view.
    fn subset(&self, precursor_idx: PyReadonlyArray1<'_, usize>) -> PyResult<Self> {
        let precursor_idx: Vec<usize> = precursor_idx.as_array().iter().copied().collect();
        self.subset_by_idx(&precursor_idx)
            .map_err(PyValueError::new_err)
    }

    /// Returns a view with the search values of a calibration.
    ///
    /// A calibration sets all search values, so each estimator must be given, also as `None`.
    /// For each estimator, the search value is the prediction of the estimator for the library
    /// value. For each estimator that is `None`, the search value is the library value. The input of
    /// the RT estimator is the library RT of this view. Thus this view must come from `for_run`.
    ///
    /// Raises `ValueError` if an estimator is not fitted, or if a calibrated mobility is not finite and positive.
    #[pyo3(signature = (rt, precursor_mz, fragment_mz, mobility = None))]
    fn calibrated(
        &self,
        rt: Option<PyRef<'_, CalibrationEstimator>>,
        precursor_mz: Option<PyRef<'_, CalibrationEstimator>>,
        fragment_mz: Option<PyRef<'_, CalibrationEstimator>>,
        mobility: Option<PyRef<'_, CalibrationEstimator>>,
    ) -> PyResult<Self> {
        self.with_calibration(
            rt.as_deref(),
            precursor_mz.as_deref(),
            fragment_mz.as_deref(),
            mobility.as_deref(),
        )
        .map_err(PyValueError::new_err)
    }

    /// Returns precursor columns of this view as a dict of numpy arrays, in the order of `precursor_idx`.
    ///
    /// The dict has `precursor_idx` and the `columns`. If `columns` is None, the dict has all columns of
    /// `PRECURSOR_TABLE_COLUMNS`. `mz`, `rt` and `mobility` are the search values. `mobility` is NaN for a precursor
    /// without a library mobility.
    /// `flat_frag_start_idx` and `flat_frag_stop_idx` are the fragment positions in the library.
    ///
    /// Raises `ValueError` for an unknown column.
    #[pyo3(signature = (columns = None))]
    fn precursor_table<'py>(
        &self,
        py: Python<'py>,
        columns: Option<Vec<String>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let columns: Vec<String> = match columns {
            Some(columns) => {
                if let Some(unknown) = columns
                    .iter()
                    .find(|c| !PRECURSOR_TABLE_COLUMNS.contains(&c.as_str()))
                {
                    return Err(PyValueError::new_err(format!(
                        "Unknown precursor column '{unknown}'"
                    )));
                }
                columns
            }
            None => PRECURSOR_TABLE_COLUMNS
                .iter()
                .map(|c| c.to_string())
                .collect(),
        };

        let data = &self.data;
        let rows = &self.rows;
        let table = PyDict::new(py);
        table.set_item(
            "precursor_idx",
            gather_usize(rows, &data.precursor_idx).into_pyarray(py),
        )?;
        for column in &columns {
            let array = match column.as_str() {
                "precursor_idx" => continue,
                "mz_library" => gather_rows(rows, &data.precursor_mz_library)
                    .into_pyarray(py)
                    .into_any(),
                "mz" => self.precursor_mz.clone().into_pyarray(py).into_any(),
                "rt_library" => self
                    .precursor_rt_library
                    .clone()
                    .into_pyarray(py)
                    .into_any(),
                "rt" => self.precursor_rt.clone().into_pyarray(py).into_any(),
                "mobility" => self.precursor_mobility.clone().into_pyarray(py).into_any(),
                "nAA" => gather_rows(rows, &data.precursor_naa)
                    .into_pyarray(py)
                    .into_any(),
                "charge" => gather_rows(rows, &data.precursor_charge)
                    .into_pyarray(py)
                    .into_any(),
                "decoy" => gather_rows(rows, &data.precursor_decoy)
                    .into_pyarray(py)
                    .into_any(),
                "elution_group_idx" => gather_usize(rows, &data.precursor_elution_group_idx)
                    .into_pyarray(py)
                    .into_any(),
                "channel" => gather_rows(rows, &data.precursor_channel)
                    .into_pyarray(py)
                    .into_any(),
                "flat_frag_start_idx" => gather_usize(rows, &data.flat_frag_start_idx)
                    .into_pyarray(py)
                    .into_any(),
                "flat_frag_stop_idx" => gather_usize(rows, &data.flat_frag_stop_idx)
                    .into_pyarray(py)
                    .into_any(),
                _ => unreachable!("the column names are checked above"),
            };
            table.set_item(column, array)?;
        }
        Ok(table)
    }

    /// Returns the library fragment columns of all fragments of the library, in their storage order, as a dict of
    /// numpy arrays: `mz_library`, `intensity`, `cardinality`, `charge`, `loss_type`, `number`, `position` and
    /// `type`. The fragments of precursor `i` are `flat_frag_start_idx..flat_frag_stop_idx` of `precursor_table`.
    fn fragment_table<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let data = &self.data;
        let table = PyDict::new(py);
        table.set_item(
            "mz_library",
            data.fragment_mz_library.clone().into_pyarray(py),
        )?;
        table.set_item(
            "intensity",
            data.fragment_intensity.clone().into_pyarray(py),
        )?;
        let num_fragments = data.fragment_mz_library.len();
        let annotation_column = |field: fn(&compact::FragmentAnnotation) -> u8| -> Vec<u8> {
            (0..num_fragments)
                .map(|i| field(data.annotation(i)))
                .collect()
        };
        for (name, column) in [
            ("cardinality", annotation_column(|a| a.cardinality)),
            ("charge", annotation_column(|a| a.charge)),
            ("loss_type", annotation_column(|a| a.loss_type)),
            ("number", annotation_column(|a| a.number)),
            ("position", annotation_column(|a| a.position)),
            ("type", annotation_column(|a| a.fragment_type)),
        ] {
            table.set_item(name, column.into_pyarray(py))?;
        }
        Ok(table)
    }

    /// Returns the library isotope abundances M0, M+1, ... of the precursors of this view, one row per precursor
    /// in the order of `precursor_table`. The array has no columns if the library has no isotope abundances.
    fn isotope_table<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, numpy::PyArray2<f32>>> {
        let n = self.data.num_isotopes;
        let values: Vec<f32> = self
            .rows
            .iter()
            .flat_map(|&r| {
                let r = r as usize;
                self.data.precursor_isotope_intensity[r * n..(r + 1) * n]
                    .iter()
                    .copied()
            })
            .collect();
        numpy::ndarray::Array2::from_shape_vec((self.rows.len(), n), values)
            .map(|a| a.into_pyarray(py))
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// Number of precursors of this view.
    #[getter]
    pub fn num_precursors(&self) -> usize {
        self.rows.len()
    }

    /// Whether the search RT of this view is the calibrated RT.
    #[getter]
    fn is_rt_calibrated(&self) -> bool {
        self.rt_calibrated
    }

    /// Whether the search precursor m/z of this view is the calibrated m/z.
    #[getter]
    fn is_precursor_mz_calibrated(&self) -> bool {
        self.precursor_mz_calibrated
    }

    /// Whether the search ion mobility is the calibrated mobility.
    #[getter]
    fn is_mobility_calibrated(&self) -> bool {
        self.mobility_calibrated
    }

    /// Whether the library has isotope abundances, i.e. whether the MS1 features are extracted.
    #[getter]
    pub fn has_isotopes(&self) -> bool {
        self.data.num_isotopes > 0
    }

    /// Number of target precursors of this view.
    #[getter]
    pub fn num_targets(&self) -> usize {
        self.rows
            .iter()
            .filter(|&&r| self.data.precursor_decoy[r as usize] == 0)
            .count()
    }

    /// Number of fragments of the precursors of this view.
    #[getter]
    pub fn num_fragments(&self) -> usize {
        (0..self.rows.len())
            .map(|i| self.fragment_range(i).len())
            .sum()
    }
}

/// Highest ion number of the b and y ions that `ShortIons::Drop` drops.
const SHORT_ION_MAX_NUMBER: u8 = 2;

/// Whether the fragment choice uses the b1, b2 and y2 ions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShortIons {
    Keep,
    /// they add signal at many wrong retention times, which harms the candidate selection
    Drop,
}

/// Whether the fragment is a b or y ion of at most `SHORT_ION_MAX_NUMBER` residues.
fn is_short_ion(fragment_type: u8, number: u8) -> bool {
    (fragment_type == crate::constants::FragmentType::B
        || fragment_type == crate::constants::FragmentType::Y)
        && number <= SHORT_ION_MAX_NUMBER
}

/// The positions of the fragments that a search step uses, ordered by fragment m/z: the `top_k_fragments` of highest
/// intensity, without fragments of zero intensity, y1 ions and, with `ShortIons::Drop`, the other short ions.
pub(crate) fn selected_fragments(
    fragment_mz: &[f32],
    fragment_intensity: &[f32],
    type_and_number: impl Fn(usize) -> (u8, u8),
    short_ions: ShortIons,
    top_k_fragments: usize,
) -> Vec<usize> {
    let mut selected: Vec<usize> = (0..fragment_mz.len())
        .filter(|&i| fragment_intensity[i] > 0.0)
        .filter(|&i| {
            let (fragment_type, number) = type_and_number(i);
            let is_y1 = fragment_type == crate::constants::FragmentType::Y && number == 1;
            !is_y1 && (short_ions == ShortIons::Keep || !is_short_ion(fragment_type, number))
        })
        .collect();

    let k = top_k_fragments.min(selected.len());
    if k < selected.len() {
        selected.select_nth_unstable_by(k, |&a, &b| {
            fragment_intensity[b]
                .partial_cmp(&fragment_intensity[a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        selected.truncate(k);
    }
    selected.sort_by(|&a, &b| {
        fragment_mz[a]
            .partial_cmp(&fragment_mz[b])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    selected
}

/// Writes the annotations of the fragments `start + i`, for each `i` in `local`, into `precursor`.
fn fill_annotations(
    data: &LibraryData,
    start: usize,
    local: impl Iterator<Item = usize> + Clone,
    precursor: &mut Precursor,
) {
    macro_rules! fill {
        ($($column:ident => $field:ident),* $(,)?) => {$(
            precursor.$column.clear();
            precursor
                .$column
                .extend(local.clone().map(|i| data.annotation(start + i).$field));
        )*};
    }
    fill!(
        fragment_cardinality => cardinality,
        fragment_charge => charge,
        fragment_loss_type => loss_type,
        fragment_number => number,
        fragment_position => position,
        fragment_type => fragment_type,
    );
}

/// Like `gather`, but writes into `target` so that its memory is used again.
fn gather_into<T: Copy>(indices: &[usize], values: &[T], target: &mut Vec<T>) {
    target.clear();
    target.extend(indices.iter().map(|&i| values[i]));
}

/// Returns `values[i]` for each `i` in `indices`.
pub(crate) fn gather<T: Copy>(indices: &[usize], values: &[T]) -> Vec<T> {
    indices.iter().map(|&i| values[i]).collect()
}

/// Returns `offset` as `u32`, or `Err` if it is too large.
fn fragment_offset(offset: usize) -> Result<u32, String> {
    u32::try_from(offset).map_err(|_| format!("A view has more than {} fragments", u32::MAX))
}

/// Returns `Err` if a column of `group` does not have `expected` values.
fn check_lengths(group: &str, expected: usize, lengths: &[(&str, usize)]) -> Result<(), String> {
    match lengths.iter().find(|(_, length)| *length != expected) {
        Some((name, length)) => Err(format!(
            "The {group} column '{name}' has {length} values, expected {expected}"
        )),
        None => Ok(()),
    }
}

impl LibraryColumns {
    /// Returns `Err` if two precursor columns or two fragment columns have different lengths, if a precursor has no
    /// charge, or if a fragment range is not in the fragment columns.
    fn validate(&self) -> Result<(), String> {
        let num_precursors = self.precursor_idx.len();
        check_lengths(
            "precursor",
            num_precursors,
            &[
                ("mz_library", self.precursor_mz_library.len()),
                ("rt_library", self.precursor_rt_library.len()),
                ("nAA", self.precursor_naa.len()),
                ("charge", self.precursor_charge.len()),
                ("decoy", self.precursor_decoy.len()),
                ("elution_group_idx", self.precursor_elution_group_idx.len()),
                ("channel", self.precursor_channel.len()),
                ("flat_frag_start_idx", self.flat_frag_start_idx.len()),
                ("flat_frag_stop_idx", self.flat_frag_stop_idx.len()),
            ],
        )?;
        if let Some(index) = self.precursor_charge.iter().position(|&charge| charge == 0) {
            return Err(format!(
                "precursor charge must be at least 1, found 0 at precursor {index}"
            ));
        }
        if !self.precursor_mobility_library.is_empty() {
            check_lengths(
                "precursor",
                num_precursors,
                &[("mobility_library", self.precursor_mobility_library.len())],
            )?;
            if let Some(&mobility) = self
                .precursor_mobility_library
                .iter()
                .find(|&&m| m != 0.0 && crate::traits::check_mobility(m).is_err())
            {
                return Err(format!(
                    "mobility_library must be 0 or NaN (none) or finite and positive, got {mobility}"
                ));
            }
        }
        if self.precursor_isotope_intensity.len() != num_precursors * self.num_isotopes {
            return Err(format!(
                "expected {} isotope abundances for {} precursors with {} isotopes, got {}",
                num_precursors * self.num_isotopes,
                num_precursors,
                self.num_isotopes,
                self.precursor_isotope_intensity.len()
            ));
        }
        let num_fragments = self.fragment_mz_library.len();
        check_lengths(
            "fragment",
            num_fragments,
            &[
                ("intensity", self.fragment_intensity.len()),
                ("cardinality", self.fragment_cardinality.len()),
                ("charge", self.fragment_charge.len()),
                ("loss_type", self.fragment_loss_type.len()),
                ("number", self.fragment_number.len()),
                ("position", self.fragment_position.len()),
                ("type", self.fragment_type.len()),
            ],
        )?;
        for (&start, &stop) in self
            .flat_frag_start_idx
            .iter()
            .zip(&self.flat_frag_stop_idx)
        {
            if start > stop {
                return Err(format!(
                    "flat_frag_start_idx {start} is larger than flat_frag_stop_idx {stop}"
                ));
            }
            if stop > num_fragments {
                return Err(format!(
                    "flat_frag_stop_idx {stop} is larger than the number of fragments {num_fragments}"
                ));
            }
        }
        Ok(())
    }

    /// Returns the columns with the precursors sorted by `precursor_idx`, or `Err` if a
    /// `precursor_idx` value is not unique. The fragment columns keep their order.
    fn sorted_by_precursor_idx(self) -> Result<Self, String> {
        let mut order: Vec<usize> = (0..self.precursor_idx.len()).collect();
        order.sort_by_key(|&i| self.precursor_idx[i]);
        if let Some(pair) = order
            .windows(2)
            .find(|pair| self.precursor_idx[pair[0]] == self.precursor_idx[pair[1]])
        {
            return Err(format!(
                "precursor_idx {} is not unique",
                self.precursor_idx[pair[0]]
            ));
        }
        Ok(Self {
            precursor_idx: gather(&order, &self.precursor_idx),
            precursor_mz_library: gather(&order, &self.precursor_mz_library),
            precursor_rt_library: gather(&order, &self.precursor_rt_library),
            precursor_naa: gather(&order, &self.precursor_naa),
            precursor_charge: gather(&order, &self.precursor_charge),
            precursor_decoy: gather(&order, &self.precursor_decoy),
            precursor_elution_group_idx: gather(&order, &self.precursor_elution_group_idx),
            precursor_channel: gather(&order, &self.precursor_channel),
            flat_frag_start_idx: gather(&order, &self.flat_frag_start_idx),
            flat_frag_stop_idx: gather(&order, &self.flat_frag_stop_idx),
            precursor_mobility_library: if self.precursor_mobility_library.is_empty() {
                Vec::new()
            } else {
                gather(&order, &self.precursor_mobility_library)
            },
            precursor_isotope_intensity: order
                .iter()
                .flat_map(|&i| {
                    self.precursor_isotope_intensity
                        [i * self.num_isotopes..(i + 1) * self.num_isotopes]
                        .iter()
                        .copied()
                })
                .collect(),
            ..self
        })
    }

    /// Returns the columns with the isotope abundances `isotopes`, one column per isotope (M0, M+1, ..)
    /// with one value per precursor, or `Err` if a column has another length.
    pub fn with_isotopes(self, isotopes: &[Vec<f32>]) -> Result<Self, String> {
        let num_precursors = self.precursor_idx.len();
        for (isotope, column) in isotopes.iter().enumerate() {
            if column.len() != num_precursors {
                return Err(format!(
                    "The precursor column 'i_{isotope}' has {} values, expected {num_precursors}",
                    column.len()
                ));
            }
        }
        let precursor_isotope_intensity = (0..num_precursors)
            .flat_map(|precursor| isotopes.iter().map(move |column| column[precursor]))
            .collect();
        Ok(Self {
            precursor_isotope_intensity,
            num_isotopes: isotopes.len(),
            ..self
        })
    }
}

#[cfg(test)]
impl LibraryColumns {
    /// Fills the empty annotation columns: charge 2, target, own elution group, channel 0.
    pub(crate) fn with_default_annotations(mut self) -> Self {
        let n = self.precursor_idx.len();
        if self.precursor_charge.is_empty() {
            self.precursor_charge = vec![2; n];
        }
        if self.precursor_decoy.is_empty() {
            self.precursor_decoy = vec![0; n];
        }
        if self.precursor_elution_group_idx.is_empty() {
            self.precursor_elution_group_idx = self.precursor_idx.clone();
        }
        if self.precursor_channel.is_empty() {
            self.precursor_channel = vec![0; n];
        }
        self
    }
}

// Regular Rust implementation (not exposed to Python)
impl SpecLibFlat {
    /// Builds the library from `columns`. The search values are the library values.
    ///
    /// Returns `Err` if the columns are not valid, see `LibraryColumns`.
    pub fn new(columns: LibraryColumns) -> Result<Self, String> {
        columns.validate()?;
        let data = LibraryData::new(columns.sorted_by_precursor_idx()?)?;
        let num_precursors = u32::try_from(data.precursor_idx.len())
            .map_err(|_| format!("The library has more than {} precursors", u32::MAX))?;
        Ok(Self {
            rows: (0..num_precursors).collect(),
            precursor_rt_library: data.precursor_rt_library.clone(),
            precursor_rt: data.precursor_rt_library.clone(),
            precursor_mz: data.precursor_mz_library.clone(),
            precursor_mobility: (0..num_precursors as usize)
                .map(|row| mobility_of(&data, row))
                .collect(),
            fragment_mz: None,
            rt_calibrated: false,
            precursor_mz_calibrated: false,
            mobility_calibrated: false,
            elution_groups: Arc::new(ElutionGroupIndex::new(&data.precursor_elution_group_idx)),
            data: Arc::new(data),
        })
    }

    /// Fragment positions in `data` of precursor `index` of this view.
    fn fragment_range(&self, index: usize) -> std::ops::Range<usize> {
        self.data.fragment_range(self.rows[index] as usize)
    }

    /// Search fragment m/z values of precursor `index` of this view.
    fn fragment_mz_of(&self, index: usize) -> &[f32] {
        match &self.fragment_mz {
            Some(fragment_mz) => {
                &fragment_mz.values
                    [fragment_mz.offsets[index] as usize..fragment_mz.offsets[index + 1] as usize]
            }
            None => &self.data.fragment_mz_library[self.fragment_range(index)],
        }
    }

    /// The library ions of the precursors in the elution group of `precursor_idx`, including itself.
    ///
    /// The members come from the whole library, also those that are not in this view: the peaks of a
    /// target are in the raw data, whether the target is searched with its decoy or not. An unknown
    /// `precursor_idx` has no members.
    pub fn elution_group_members(
        &self,
        precursor_idx: usize,
    ) -> impl Iterator<Item = PrecursorView<'_>> {
        let members = match u32::try_from(precursor_idx)
            .ok()
            .and_then(|idx| self.data.precursor_idx.binary_search(&idx).ok())
        {
            Some(row) => self.elution_groups.members(row),
            None => &[],
        };
        members.iter().map(|&m| self.precursor_view(m as usize))
    }

    /// The library ions of the precursor at position `row` in `data`, without filters.
    fn precursor_view(&self, row: usize) -> PrecursorView<'_> {
        let data = &self.data;
        let fragments = data.fragment_range(row);
        PrecursorView {
            precursor_idx: data.precursor_idx[row] as usize,
            fragment_mz_library: &data.fragment_mz_library[fragments.clone()],
            fragment_intensity: &data.fragment_intensity[fragments.clone()],
            data,
            fragment_start: fragments.start,
        }
    }

    /// Returns a view with only the precursors in `precursor_idx`. The search values are kept.
    ///
    /// Returns `Err` if a precursor is not in this view.
    fn subset_by_idx(&self, precursor_idx: &[usize]) -> Result<Self, String> {
        let mut indices = Vec::with_capacity(precursor_idx.len());
        let mut num_missing = 0usize;
        for &idx in precursor_idx {
            match self.position_of(idx) {
                Some(index) => indices.push(index),
                None => num_missing += 1,
            }
        }
        if num_missing > 0 {
            return Err(format!(
                "{num_missing} of {} precursors are not in the spectral library",
                precursor_idx.len()
            ));
        }
        indices.sort_unstable();
        indices.dedup();
        Ok(self.select(&indices))
    }

    /// Returns a view with the search values of a calibration, see `calibrated`.
    ///
    /// Returns `Err` if an estimator is not fitted, or if a calibrated mobility is not finite and positive.
    fn with_calibration(
        &self,
        rt: Option<&CalibrationEstimator>,
        precursor_mz: Option<&CalibrationEstimator>,
        fragment_mz: Option<&CalibrationEstimator>,
        mobility: Option<&CalibrationEstimator>,
    ) -> Result<Self, String> {
        let precursor_mz_library = gather_rows(&self.rows, &self.data.precursor_mz_library);
        let precursor_rt = match rt {
            Some(estimator) => estimator.predict_values(&self.precursor_rt_library)?,
            None => self.precursor_rt_library.clone(),
        };
        let mobility_library: Vec<f32> = (0..self.rows.len())
            .map(|index| self.mobility_at(self.rows[index] as usize))
            .collect();
        let mobility_estimator_given = mobility.is_some();
        let precursor_mobility = match mobility {
            // A precursor without a library mobility stays NaN. The estimator has no value to calibrate.
            Some(estimator) => {
                let predicted = estimator.predict_values(&mobility_library)?;
                predicted
                    .iter()
                    .zip(&mobility_library)
                    .map(|(&p, &l)| {
                        if l.is_nan() {
                            Ok(f32::NAN)
                        } else if p.is_finite() && p > 0.0 {
                            Ok(p)
                        } else {
                            Err(format!(
                                "the calibrated mobility must be finite and positive, got {p} for the library mobility {l}"
                            ))
                        }
                    })
                    .collect::<Result<_, _>>()?
            }
            None => mobility_library,
        };
        let precursor_mz_estimator_given = precursor_mz.is_some();
        let precursor_mz = match precursor_mz {
            Some(estimator) => estimator.predict_values(&precursor_mz_library)?,
            None => precursor_mz_library,
        };
        let fragment_mz = match fragment_mz {
            Some(estimator) => {
                let mut offsets = Vec::with_capacity(self.rows.len() + 1);
                let mut library_mz = Vec::with_capacity(self.num_fragments());
                offsets.push(0);
                for index in 0..self.rows.len() {
                    library_mz.extend_from_slice(
                        &self.data.fragment_mz_library[self.fragment_range(index)],
                    );
                    offsets.push(fragment_offset(library_mz.len())?);
                }
                Some(FragmentMz {
                    values: estimator.predict_values(&library_mz)?,
                    offsets,
                })
            }
            None => None,
        };
        Ok(Self {
            precursor_rt,
            precursor_mz,
            fragment_mz,
            precursor_mobility,
            rt_calibrated: rt.is_some(),
            precursor_mz_calibrated: precursor_mz_estimator_given,
            mobility_calibrated: mobility_estimator_given,
            data: Arc::clone(&self.data),
            rows: self.rows.clone(),
            precursor_rt_library: self.precursor_rt_library.clone(),
            elution_groups: Arc::clone(&self.elution_groups),
        })
    }

    /// The library ion mobility of the precursor in row `row`, NaN if it has none.
    fn mobility_at(&self, row: usize) -> f32 {
        mobility_of(&self.data, row)
    }

    /// The library isotope abundances of precursor `index` of this view. None if the library has none.
    fn isotope_abundance_at(&self, index: usize) -> Option<Vec<f32>> {
        let data = &self.data;
        if data.num_isotopes == 0 {
            return None;
        }
        let start = self.rows[index] as usize * data.num_isotopes;
        Some(data.precursor_isotope_intensity[start..start + data.num_isotopes].to_vec())
    }

    /// Position in this view of the precursor `precursor_idx`, or None if it is not in this view.
    pub(crate) fn position_of(&self, precursor_idx: usize) -> Option<usize> {
        self.rows
            .binary_search_by_key(&precursor_idx, |&row| {
                self.data.precursor_idx[row as usize] as usize
            })
            .ok()
    }

    /// Returns a view with the precursors at the ascending positions `indices` of this view.
    ///
    /// The shared columns are not copied. Search fragment m/z values that differ from the library
    /// values are copied for the selected precursors.
    fn select(&self, indices: &[usize]) -> Self {
        let fragment_mz = self.fragment_mz.as_ref().map(|fragment_mz| {
            let mut offsets = Vec::with_capacity(indices.len() + 1);
            let mut values = Vec::new();
            offsets.push(0);
            for &i in indices {
                values.extend_from_slice(
                    &fragment_mz.values
                        [fragment_mz.offsets[i] as usize..fragment_mz.offsets[i + 1] as usize],
                );
                offsets.push(values.len() as u32);
            }
            FragmentMz { offsets, values }
        });
        Self {
            data: Arc::clone(&self.data),
            rows: gather(indices, &self.rows),
            precursor_rt_library: gather(indices, &self.precursor_rt_library),
            precursor_rt: gather(indices, &self.precursor_rt),
            precursor_mz: gather(indices, &self.precursor_mz),
            precursor_mobility: gather(indices, &self.precursor_mobility),
            fragment_mz,
            rt_calibrated: self.rt_calibrated,
            precursor_mz_calibrated: self.precursor_mz_calibrated,
            mobility_calibrated: self.mobility_calibrated,
            elution_groups: Arc::clone(&self.elution_groups),
        }
    }

    /// Returns precursor `index` of this view with all fragments in library order.
    #[cfg(test)]
    pub(crate) fn get_precursor(&self, index: usize) -> Precursor {
        let data = &self.data;
        let row = self.rows[index] as usize;
        let range = self.fragment_range(index);
        let mut precursor = Precursor {
            precursor_idx: data.precursor_idx[row] as usize,
            mz: self.precursor_mz[index],
            mz_library: data.precursor_mz_library[row],
            rt: self.precursor_rt[index],
            rt_library: self.precursor_rt_library[index],
            mobility: self.precursor_mobility[index],
            naa: data.precursor_naa[row],
            charge: data.precursor_charge[row],
            fragment_mz: self.fragment_mz_of(index).to_vec(),
            fragment_mz_library: data.fragment_mz_library[range.clone()].to_vec(),
            fragment_intensity: data.fragment_intensity[range.clone()].to_vec(),
            fragment_cardinality: Vec::new(),
            fragment_charge: Vec::new(),
            fragment_loss_type: Vec::new(),
            fragment_number: Vec::new(),
            fragment_position: Vec::new(),
            fragment_type: Vec::new(),
            fragment_isotope: vec![MONOISOTOPIC; range.len()],
            isotope_abundance: self.isotope_abundance_at(index),
        };
        fill_annotations(data, range.start, 0..range.len(), &mut precursor);
        precursor
    }

    /// Like `get_precursor_by_idx_filtered`, but by position and writing into `precursor`, so that a search over
    /// many precursors uses the same memory again.
    pub fn fill_precursor_filtered(
        &self,
        index: usize,
        short_ions: ShortIons,
        top_k_fragments: usize,
        precursor: &mut Precursor,
    ) {
        let data = &self.data;
        let row = self.rows[index] as usize;
        let range = self.fragment_range(index);
        let fragment_mz = self.fragment_mz_of(index);

        let selected = selected_fragments(
            fragment_mz,
            &data.fragment_intensity[range.clone()],
            |i| {
                let annotation = data.annotation(range.start + i);
                (annotation.fragment_type, annotation.number)
            },
            short_ions,
            top_k_fragments,
        );

        precursor.precursor_idx = data.precursor_idx[row] as usize;
        precursor.mz = self.precursor_mz[index];
        precursor.mz_library = data.precursor_mz_library[row];
        precursor.rt = self.precursor_rt[index];
        precursor.rt_library = self.precursor_rt_library[index];
        precursor.mobility = self.precursor_mobility[index];
        precursor.naa = data.precursor_naa[row];
        precursor.charge = data.precursor_charge[row];
        gather_into(&selected, fragment_mz, &mut precursor.fragment_mz);
        gather_into(
            &selected,
            &data.fragment_mz_library[range.clone()],
            &mut precursor.fragment_mz_library,
        );
        gather_into(
            &selected,
            &data.fragment_intensity[range.clone()],
            &mut precursor.fragment_intensity,
        );
        fill_annotations(data, range.start, selected.iter().copied(), precursor);
        precursor.fragment_isotope.clear();
        precursor
            .fragment_isotope
            .resize(selected.len(), MONOISOTOPIC);
        precursor.isotope_abundance = self.isotope_abundance_at(index);
    }

    /// The `precursor_idx` of precursor `index` of this view.
    pub(crate) fn precursor_idx_at(&self, index: usize) -> usize {
        self.data.precursor_idx[self.rows[index] as usize] as usize
    }

    /// Whether precursor `index` of this view is a decoy.
    pub(crate) fn is_decoy_at(&self, index: usize) -> bool {
        self.data.precursor_decoy[self.rows[index] as usize] == 1
    }

    /// The elution group of precursor `index` of this view.
    pub(crate) fn elution_group_idx_at(&self, index: usize) -> usize {
        self.data.precursor_elution_group_idx[self.rows[index] as usize] as usize
    }

    /// The precursor with `precursor_idx` and the fragments that `selected_fragments` chooses.
    pub fn get_precursor_by_idx_filtered(
        &self,
        precursor_idx: usize,
        short_ions: ShortIons,
        top_k_fragments: usize,
    ) -> Option<Precursor> {
        self.position_of(precursor_idx).map(|index| {
            let mut precursor = Precursor::default();
            self.fill_precursor_filtered(index, short_ions, top_k_fragments, &mut precursor);
            precursor
        })
    }
}

/// Interpolates linearly from `[x_start, x_stop]` to `[y_start, y_stop]`, the same as `np.interp` with two points.
///
/// Values outside the range are clipped. A value at or above `x_stop` gives `y_stop`, also if the range is empty.
fn interp(x: f64, x_start: f64, x_stop: f64, y_start: f64, y_stop: f64) -> f64 {
    if x >= x_stop {
        y_stop
    } else if x <= x_start {
        y_start
    } else {
        (y_stop - y_start) / (x_stop - x_start) * (x - x_start) + y_start
    }
}

/// The library ion mobility of the precursor in row `row` of `data`, NaN if it has none.
///
/// A library without ion mobility has no column at all, and a precursor without one has 0 in it.
fn mobility_of(data: &LibraryData, row: usize) -> f32 {
    match data.precursor_mobility_library.get(row) {
        Some(&mobility) if mobility != 0.0 => mobility,
        _ => f32::NAN,
    }
}

#[cfg(test)]
mod tests;
