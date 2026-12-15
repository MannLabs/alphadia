//! The flat spectral library of the search.
//!
//! A library is built once from [`LibraryColumns`], which hold the library values. The columns do not
//! change after that. A [`SpecLibFlat`] is a view of these columns that selects precursors. A view also
//! holds the values that change for each raw file and calibration: the library RT scaled to the run,
//! and the search RT and m/z. `for_run`, `subset` and `calibrated` return a new view. All views share
//! the library columns and do not copy them.

use crate::calibration::CalibrationEstimator;
use crate::isotope::MONOISOTOPIC;
use crate::precursor::{Precursor, PrecursorIsotopes};
use crate::utils::dict_array;
use numpy::{Element, IntoPyArray, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::path::PathBuf;
use std::sync::Arc;

mod compact;
mod hdf;
use compact::{gather_rows, LibraryData};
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

    /// Search m/z of the fragments of the precursors in `rows`. None if they are the library m/z.
    fragment_mz: Option<FragmentMz>,

    /// Whether `precursor_rt` is the calibrated RT, see `calibrated`.
    rt_calibrated: bool,

    /// Whether `precursor_mz` is the calibrated m/z, see `calibrated`.
    precursor_mz_calibrated: bool,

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
const PRECURSOR_TABLE_COLUMNS: [&str; 12] = [
    "precursor_idx",
    "mz_library",
    "mz",
    "rt_library",
    "rt",
    "nAA",
    "charge",
    "decoy",
    "elution_group_idx",
    "channel",
    "flat_frag_start_idx",
    "flat_frag_stop_idx",
];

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
        let mut isotopes: Vec<Vec<f32>> = Vec::new();
        while precursors.contains(format!("i_{}", isotopes.len()))? {
            isotopes.push(dict_column(
                precursors,
                p,
                &format!("i_{}", isotopes.len()),
            )?);
        }
        let columns = columns
            .with_isotopes(&isotopes)
            .map_err(PyValueError::new_err)?;
        Self::new(columns).map_err(PyValueError::new_err)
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
            fragment_mz: None,
            rt_calibrated: false,
            precursor_mz_calibrated: false,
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
    /// Raises `ValueError` if an estimator is not fitted.
    #[pyo3(signature = (rt, precursor_mz, fragment_mz))]
    fn calibrated(
        &self,
        rt: Option<PyRef<'_, CalibrationEstimator>>,
        precursor_mz: Option<PyRef<'_, CalibrationEstimator>>,
        fragment_mz: Option<PyRef<'_, CalibrationEstimator>>,
    ) -> PyResult<Self> {
        self.with_calibration(
            rt.as_deref(),
            precursor_mz.as_deref(),
            fragment_mz.as_deref(),
        )
        .map_err(PyValueError::new_err)
    }

    /// Returns precursor columns of this view as a dict of numpy arrays, in the order of `precursor_idx`.
    ///
    /// The dict has `precursor_idx` and the `columns`. If `columns` is None, the dict has all columns of
    /// `PRECURSOR_TABLE_COLUMNS`. `mz` and `rt` are the search values.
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
            LibraryData::gather_usize(rows, &data.precursor_idx).into_pyarray(py),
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
                "nAA" => gather_rows(rows, &data.precursor_naa)
                    .into_pyarray(py)
                    .into_any(),
                "charge" => gather_rows(rows, &data.precursor_charge)
                    .into_pyarray(py)
                    .into_any(),
                "decoy" => gather_rows(rows, &data.precursor_decoy)
                    .into_pyarray(py)
                    .into_any(),
                "elution_group_idx" => {
                    LibraryData::gather_usize(rows, &data.precursor_elution_group_idx)
                        .into_pyarray(py)
                        .into_any()
                }
                "channel" => gather_rows(rows, &data.precursor_channel)
                    .into_pyarray(py)
                    .into_any(),
                "flat_frag_start_idx" => LibraryData::gather_usize(rows, &data.flat_frag_start_idx)
                    .into_pyarray(py)
                    .into_any(),
                "flat_frag_stop_idx" => LibraryData::gather_usize(rows, &data.flat_frag_stop_idx)
                    .into_pyarray(py)
                    .into_any(),
                _ => unreachable!("the column names are checked above"),
            };
            table.set_item(column, array)?;
        }
        Ok(table)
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

/// Apply fragment filtering and return filtered fragment vectors
type FragmentData = (
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
    Vec<u8>,
    Vec<u8>,
    Vec<u8>,
    Vec<u8>,
    Vec<u8>,
    Vec<u8>,
);

/// Highest ion number of the b and y ions that `filter_short_ions` drops.
const SHORT_ION_MAX_NUMBER: u8 = 2;

/// b1, b2, y1 and y2 are shared by many precursors and decoys, so they add selection signal at many wrong retention times.
fn is_short_ion(fragment_type: u8, number: u8) -> bool {
    (fragment_type == crate::constants::FragmentType::B
        || fragment_type == crate::constants::FragmentType::Y)
        && number <= SHORT_ION_MAX_NUMBER
}

/// Filters and sorts fragments based on intensity and fragment m/z.
///
/// This function performs the following operations:
/// 1. Optionally filters out fragments with zero intensity (if `non_zero` is true)
/// 2. Optionally filters out y1 ions and the short b1, b2, y1 and y2 ions
/// 3. Selects the top-k fragments by intensity using partial sorting
/// 4. Sorts the selected fragments by fragment_mz in ascending order
///
/// # Arguments
///
/// * `fragment_mz` - Fragment m/z values
/// * `fragment_mz_library` - Library fragment m/z values
/// * `fragment_intensity` - Fragment intensities
/// * `fragment_cardinality` - Fragment cardinality values
/// * `fragment_charge` - Fragment charge states
/// * `fragment_loss_type` - Fragment loss type annotations
/// * `fragment_number` - Fragment number annotations
/// * `fragment_position` - Fragment position annotations
/// * `fragment_type` - Fragment type annotations
/// * `non_zero` - If true, filters out fragments with zero intensity
/// * `filter_y1_ions` - If true, filters out y1 ions
/// * `filter_short_ions` - If true, filters out b1, b2, y1 and y2 before the top-k choice
/// * `top_k_fragments` - Maximum number of fragments to return (top-k by intensity)
///
/// # Returns
///
/// Returns a tuple of filtered and sorted fragment data vectors, ordered by fragment_mz ascending
#[allow(clippy::too_many_arguments)]
#[allow(clippy::type_complexity)]
pub fn filter_sort_fragments(
    fragment_mz: &[f32],
    fragment_mz_library: &[f32],
    fragment_intensity: &[f32],
    fragment_cardinality: &[u8],
    fragment_charge: &[u8],
    fragment_loss_type: &[u8],
    fragment_number: &[u8],
    fragment_position: &[u8],
    fragment_type: &[u8],
    non_zero: bool,
    filter_y1_ions: bool,
    filter_short_ions: bool,
    top_k_fragments: usize,
) -> FragmentData {
    let mut fragment_data: Vec<(f32, f32, f32, u8, u8, u8, u8, u8, u8, usize)> = (0..fragment_mz
        .len())
        .map(|idx| {
            (
                fragment_mz[idx],
                fragment_mz_library[idx],
                fragment_intensity[idx],
                fragment_cardinality[idx],
                fragment_charge[idx],
                fragment_loss_type[idx],
                fragment_number[idx],
                fragment_position[idx],
                fragment_type[idx],
                idx,
            )
        })
        .collect();

    // Filter non-zero intensities if requested
    if non_zero {
        fragment_data.retain(|(_, _, intensity, _, _, _, _, _, _, _)| *intensity > 0.0);
    }

    // Filter out y1 ions if requested (fragment_type = Y (121) AND fragment_number = 1)
    if filter_y1_ions {
        fragment_data.retain(|(_, _, _, _, _, _, number, _, fragment_type, _)| {
            !(*fragment_type == crate::constants::FragmentType::Y && *number == 1)
        });
    }

    if filter_short_ions {
        fragment_data.retain(|(_, _, _, _, _, _, number, _, fragment_type, _)| {
            !is_short_ion(*fragment_type, *number)
        });
    }

    // Use partial sorting for top-k selection - much faster than full sort
    let k = top_k_fragments.min(fragment_data.len());
    if k < fragment_data.len() {
        // Partial sort: only sort the k-th element and everything before it
        fragment_data.select_nth_unstable_by(k, |a, b| {
            b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal)
        });
        fragment_data.truncate(k);
    }
    // Sort by fragment_mz in ascending order
    fragment_data.sort_by(
        |(a, _, _, _, _, _, _, _, _, _), (b, _, _, _, _, _, _, _, _, _)| {
            a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)
        },
    );

    let mut mz_vec = Vec::new();
    let mut mz_library_vec = Vec::new();
    let mut intensity_vec = Vec::new();
    let mut cardinality_vec = Vec::new();
    let mut charge_vec = Vec::new();
    let mut loss_type_vec = Vec::new();
    let mut number_vec = Vec::new();
    let mut position_vec = Vec::new();
    let mut type_vec = Vec::new();

    for (
        mz,
        mz_library,
        intensity,
        cardinality,
        charge,
        loss_type,
        number,
        position,
        frag_type,
        _,
    ) in fragment_data
    {
        mz_vec.push(mz);
        mz_library_vec.push(mz_library);
        intensity_vec.push(intensity);
        cardinality_vec.push(cardinality);
        charge_vec.push(charge);
        loss_type_vec.push(loss_type);
        number_vec.push(number);
        position_vec.push(position);
        type_vec.push(frag_type);
    }

    (
        mz_vec,
        mz_library_vec,
        intensity_vec,
        cardinality_vec,
        charge_vec,
        loss_type_vec,
        number_vec,
        position_vec,
        type_vec,
    )
}

/// Returns `values[i]` for each `i` in `indices`.
fn gather<T: Copy>(indices: &[usize], values: &[T]) -> Vec<T> {
    indices.iter().map(|&i| values[i]).collect()
}

/// Returns the fragment offset `offset` as `u32`, or `Err` if it is larger than `u32::MAX`.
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
    /// Returns `Err` if two precursor columns or two fragment columns have different lengths, or if a
    /// fragment range is not in the fragment columns.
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
    /// Fills the empty annotation columns: charge 0, target, own elution group, channel 0.
    pub(crate) fn with_default_annotations(mut self) -> Self {
        let n = self.precursor_idx.len();
        if self.precursor_charge.is_empty() {
            self.precursor_charge = vec![0; n];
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
            fragment_mz: None,
            rt_calibrated: false,
            precursor_mz_calibrated: false,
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
    /// Returns `Err` if an estimator is not fitted.
    fn with_calibration(
        &self,
        rt: Option<&CalibrationEstimator>,
        precursor_mz: Option<&CalibrationEstimator>,
        fragment_mz: Option<&CalibrationEstimator>,
    ) -> Result<Self, String> {
        let precursor_mz_library = gather_rows(&self.rows, &self.data.precursor_mz_library);
        let precursor_rt = match rt {
            Some(estimator) => estimator.predict_values(&self.precursor_rt_library)?,
            None => self.precursor_rt_library.clone(),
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
            rt_calibrated: rt.is_some(),
            precursor_mz_calibrated: precursor_mz_estimator_given,
            data: Arc::clone(&self.data),
            rows: self.rows.clone(),
            precursor_rt_library: self.precursor_rt_library.clone(),
            elution_groups: Arc::clone(&self.elution_groups),
        })
    }

    /// The library ion mobility of the precursor in row `row`, NaN if it has none.
    fn mobility_at(&self, row: usize) -> f32 {
        match self.data.precursor_mobility_library.get(row) {
            Some(&mobility) if mobility != 0.0 => mobility,
            _ => f32::NAN,
        }
    }

    /// The MS1 isotopes of precursor `index` of this view. None if the library has no isotope abundances or the
    /// precursor no charge.
    fn isotopes_at(&self, index: usize) -> Option<PrecursorIsotopes> {
        let data = &self.data;
        let row = self.rows[index] as usize;
        let charge = data.precursor_charge[row];
        if data.num_isotopes == 0 || charge == 0 {
            return None;
        }
        let start = row * data.num_isotopes;
        Some(PrecursorIsotopes {
            charge,
            abundance: data.precursor_isotope_intensity[start..start + data.num_isotopes].to_vec(),
        })
    }

    /// Position in this view of the precursor `precursor_idx`, or None if it is not in this view.
    fn position_of(&self, precursor_idx: usize) -> Option<usize> {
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
                // no more values than in `fragment_mz`, whose offsets are u32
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
            fragment_mz,
            rt_calibrated: self.rt_calibrated,
            precursor_mz_calibrated: self.precursor_mz_calibrated,
            elution_groups: Arc::clone(&self.elution_groups),
        }
    }

    /// Returns precursor `index` of this view with all fragments in library order.
    #[cfg(test)]
    pub(crate) fn get_precursor(&self, index: usize) -> Precursor {
        let data = &self.data;
        let row = self.rows[index] as usize;
        let range = self.fragment_range(index);
        Precursor {
            precursor_idx: data.precursor_idx[row] as usize,
            mz: self.precursor_mz[index],
            mz_library: data.precursor_mz_library[row],
            rt: self.precursor_rt[index],
            rt_library: self.precursor_rt_library[index],
            mobility: self.mobility_at(row),
            naa: data.precursor_naa[row],
            fragment_mz: self.fragment_mz_of(index).to_vec(),
            fragment_mz_library: data.fragment_mz_library[range.clone()].to_vec(),
            fragment_intensity: data.fragment_intensity[range.clone()].to_vec(),
            fragment_cardinality: data.annotation_column(range.clone(), |a| a.cardinality),
            fragment_charge: data.annotation_column(range.clone(), |a| a.charge),
            fragment_loss_type: data.annotation_column(range.clone(), |a| a.loss_type),
            fragment_number: data.annotation_column(range.clone(), |a| a.number),
            fragment_position: data.annotation_column(range.clone(), |a| a.position),
            fragment_type: data.annotation_column(range.clone(), |a| a.fragment_type),
            fragment_isotope: vec![MONOISOTOPIC; range.len()],
            isotopes: self.isotopes_at(index),
        }
    }

    pub fn get_precursor_filtered(
        &self,
        index: usize,
        non_zero: bool,
        filter_y1_ions: bool,
        filter_short_ions: bool,
        top_k_fragments: usize,
    ) -> Precursor {
        let data = &self.data;
        let row = self.rows[index] as usize;
        let range = self.fragment_range(index);

        let (
            fragment_mz,
            fragment_mz_library,
            fragment_intensity,
            fragment_cardinality,
            fragment_charge,
            fragment_loss_type,
            fragment_number,
            fragment_position,
            fragment_type,
        ) = filter_sort_fragments(
            self.fragment_mz_of(index),
            &data.fragment_mz_library[range.clone()],
            &data.fragment_intensity[range.clone()],
            &data.annotation_column(range.clone(), |a| a.cardinality),
            &data.annotation_column(range.clone(), |a| a.charge),
            &data.annotation_column(range.clone(), |a| a.loss_type),
            &data.annotation_column(range.clone(), |a| a.number),
            &data.annotation_column(range.clone(), |a| a.position),
            &data.annotation_column(range, |a| a.fragment_type),
            non_zero,
            filter_y1_ions,
            filter_short_ions,
            top_k_fragments,
        );

        Precursor {
            precursor_idx: data.precursor_idx[row] as usize,
            mz: self.precursor_mz[index],
            mz_library: data.precursor_mz_library[row],
            rt: self.precursor_rt[index],
            rt_library: self.precursor_rt_library[index],
            mobility: self.mobility_at(row),
            naa: data.precursor_naa[row],
            fragment_mz,
            fragment_mz_library,
            fragment_intensity,
            fragment_cardinality,
            fragment_charge,
            fragment_loss_type,
            fragment_number,
            fragment_position,
            fragment_isotope: vec![MONOISOTOPIC; fragment_type.len()],
            fragment_type,
            isotopes: self.isotopes_at(index),
        }
    }

    pub fn get_precursor_by_idx_filtered(
        &self,
        precursor_idx: usize,
        non_zero: bool,
        filter_y1_ions: bool,
        filter_short_ions: bool,
        top_k_fragments: usize,
    ) -> Option<Precursor> {
        self.position_of(precursor_idx).map(|index| {
            self.get_precursor_filtered(
                index,
                non_zero,
                filter_y1_ions,
                filter_short_ions,
                top_k_fragments,
            )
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

#[cfg(test)]
mod tests;
