use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::PyErr;

pub mod any_dia_data;
pub mod benchmark;
pub mod calibration;
pub mod candidate;
pub mod constants;
pub mod convolution;
mod dense_xic_observation;
pub mod dia_cycle;
pub mod dia_data;
mod fdr_classifier;
pub mod fragment_competition;
pub mod intensity_drift;
pub mod isolation;
mod isotope;
mod kernel;
mod mlp;
mod mz_index;
mod numeric;
pub mod optimization_context;
mod packed_observation;
pub mod peak_group_quantification;
pub mod peak_group_scoring;
pub mod peak_group_selection;
mod precursor;
mod precursor_quantified;
mod rt_index;
pub mod score;
mod simd;
pub mod speclib_flat;
pub mod speclib_flat_quantified;
mod threadpool;
pub mod tims_dia_data;
pub mod traits;
mod transfer_library;
pub mod utils;
pub mod varmodel_quantification;
pub mod window_groups;

use crate::calibration::CalibrationEstimator;
use crate::candidate::CandidateCollection;
use crate::dia_data::DIAData;
use crate::fragment_competition::FragmentCompetition;
use crate::intensity_drift::PrecursorDriftCorrection;
pub use crate::kernel::GaussianKernel;
use crate::optimization_context::OptimizationContext;
use crate::peak_group_quantification::{PeakGroupQuantification, QuantificationParameters};
use crate::peak_group_scoring::features::CandidateFeatureCollection;
use crate::peak_group_scoring::{FeatureSet, PeakGroupScoring, ScoringParameters};
use crate::peak_group_selection::{PeakGroupSelection, QValueSelection, SelectionParameters};
use crate::speclib_flat::SpecLibFlat;
use crate::speclib_flat_quantified::SpecLibFlatQuantified;
use crate::tims_dia_data::TimsDIAData;
use crate::varmodel_quantification::VarModelQuantification;

#[pyfunction]
fn get_optimal_simd_backend() -> PyResult<String> {
    Ok(simd::get_optimal_simd_backend())
}

#[pyfunction]
fn set_simd_backend(backend_name: String) -> PyResult<()> {
    simd::set_backend(&backend_name).map_err(PyErr::new::<PyValueError, _>)
}

#[pyfunction]
fn clear_simd_backend() -> PyResult<()> {
    simd::clear_backend();
    Ok(())
}

#[pyfunction]
fn get_current_simd_backend() -> PyResult<String> {
    Ok(simd::get_current_backend())
}

#[pyfunction]
fn set_num_threads(num_threads: Option<usize>) -> PyResult<()> {
    // Rayon's global thread pool initializes on first use and cannot be changed afterward.
    // If anything triggers a parallel operation before calling set_num_threads(), it will fail
    // Decision: use the global thread pool for now (simplicity!).
    threadpool::set_num_threads(num_threads).map_err(PyErr::new::<PyValueError, _>)
}

#[pyfunction]
fn get_num_threads() -> PyResult<usize> {
    Ok(threadpool::get_num_threads())
}

#[pymodule]
fn alphadia_search_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<DIAData>()?;
    m.add_class::<TimsDIAData>()?;
    m.add_class::<SpecLibFlat>()?;
    m.add_class::<SpecLibFlatQuantified>()?;
    m.add_class::<PeakGroupScoring>()?;
    m.add_class::<ScoringParameters>()?;
    m.add_class::<FeatureSet>()?;
    m.add_class::<PeakGroupSelection>()?;
    m.add_class::<QValueSelection>()?;
    m.add_class::<SelectionParameters>()?;
    m.add_class::<OptimizationContext>()?;
    m.add_class::<PeakGroupQuantification>()?;
    m.add_class::<QuantificationParameters>()?;
    m.add_class::<CandidateCollection>()?;
    m.add_class::<CandidateFeatureCollection>()?;
    m.add_class::<CalibrationEstimator>()?;
    m.add_class::<FragmentCompetition>()?;
    m.add_class::<PrecursorDriftCorrection>()?;
    m.add_class::<VarModelQuantification>()?;
    m.add_function(wrap_pyfunction!(speclib_flat::decoy_precursors, m)?)?;
    m.add_function(wrap_pyfunction!(speclib_flat::calc_fragment_mz, m)?)?;
    m.add_function(wrap_pyfunction!(transfer_library::ms2_quality_control, m)?)?;
    m.add_function(wrap_pyfunction!(get_optimal_simd_backend, m)?)?;
    m.add_function(wrap_pyfunction!(set_simd_backend, m)?)?;
    m.add_function(wrap_pyfunction!(clear_simd_backend, m)?)?;
    m.add_function(wrap_pyfunction!(get_current_simd_backend, m)?)?;
    m.add_function(wrap_pyfunction!(set_num_threads, m)?)?;
    m.add_function(wrap_pyfunction!(get_num_threads, m)?)?;
    m.add_function(wrap_pyfunction!(fdr_classifier::fdr_quantile_fit, m)?)?;
    m.add_function(wrap_pyfunction!(fdr_classifier::fdr_quantile_transform, m)?)?;
    m.add_function(wrap_pyfunction!(fdr_classifier::fdr_mlp_fit, m)?)?;
    m.add_function(wrap_pyfunction!(fdr_classifier::fdr_mlp_predict, m)?)?;
    m.add_function(wrap_pyfunction!(fdr_classifier::fdr_cross_fit_folds, m)?)?;
    m.add_function(wrap_pyfunction!(fdr_classifier::fdr_mlp_cross_fit, m)?)?;
    Ok(())
}
