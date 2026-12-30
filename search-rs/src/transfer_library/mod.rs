//! MS2 quality control of the transfer library.

use numpy::{
    IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyReadwriteArray2,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::utils::require_c_contiguous;

#[cfg(test)]
mod tests;

/// Returns whether the median fragment correlation of each precursor is above `precursor_correlation_cutoff`.
///
/// Sets `intensity` to 0 where the correlation is not above `fragment_correlation_ratio` times this median. The
/// fragment rows of the precursors must be ascending and without overlap.
#[pyfunction]
pub fn ms2_quality_control<'py>(
    py: Python<'py>,
    mut intensity: PyReadwriteArray2<'py, f32>,
    correlation: PyReadonlyArray2<'py, f32>,
    frag_start_idx: PyReadonlyArray1<'py, i64>,
    frag_stop_idx: PyReadonlyArray1<'py, i64>,
    precursor_correlation_cutoff: f32,
    fragment_correlation_ratio: f32,
) -> PyResult<Bound<'py, PyArray1<bool>>> {
    require_c_contiguous(&**intensity, "intensity")?;
    require_c_contiguous(&*correlation, "correlation")?;
    if intensity.shape() != correlation.shape() {
        return Err(PyValueError::new_err(
            "intensity and correlation have different shapes",
        ));
    }
    let num_types = intensity.shape()[1];
    let intensity = intensity.as_slice_mut()?;
    let correlation = correlation.as_slice()?;
    let (start, stop) = (frag_start_idx.as_slice()?, frag_stop_idx.as_slice()?);
    let use_for_ms2 = py
        .detach(|| {
            Ok(precursor_blocks(intensity, start, stop, num_types)?
                .into_par_iter()
                .map(|(first, intensity)| {
                    filter_precursor(
                        intensity,
                        &correlation[first..first + intensity.len()],
                        precursor_correlation_cutoff,
                        fragment_correlation_ratio,
                    )
                })
                .collect::<Vec<bool>>())
        })
        .map_err(|e: String| PyValueError::new_err(e))?;
    Ok(use_for_ms2.into_pyarray(py))
}

/// The values of each precursor in `table`, with the position of the first.
fn precursor_blocks<'a>(
    table: &'a mut [f32],
    start: &[i64],
    stop: &[i64],
    num_types: usize,
) -> Result<Vec<(usize, &'a mut [f32])>, String> {
    if start.len() != stop.len() {
        return Err("frag_start_idx and frag_stop_idx have different lengths".to_string());
    }
    let num_rows = table.len().checked_div(num_types).unwrap_or(0) as i64;
    let mut blocks = Vec::with_capacity(start.len());
    let mut rest = table;
    let mut row = 0;
    for (&start, &stop) in start.iter().zip(stop) {
        if start < row || stop < start || stop > num_rows {
            return Err(
                "The fragment rows of the precursors must be ascending, without overlap and in the table"
                    .to_string(),
            );
        }
        let (_, tail) = rest.split_at_mut((start - row) as usize * num_types);
        let (block, tail) = tail.split_at_mut((stop - start) as usize * num_types);
        blocks.push((start as usize * num_types, block));
        rest = tail;
        row = stop;
    }
    Ok(blocks)
}

/// `ms2_quality_control` of one precursor.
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
