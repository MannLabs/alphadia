use crate::packed_observation::add_peak_with_mz;
use crate::traits::{DIADataTrait, MobilityFilter, QuadrupoleObservationTrait, ScanFilterOf};
use numpy::ndarray::Array2;
use std::ops::Range;

/// The quadrupole observations of one precursor m/z and the cycles of one candidate, for the XICs of any list of m/z.
pub struct XicExtractor<'a, T: DIADataTrait> {
    dia_data: &'a T,
    /// the quadrupole observations that isolated the precursor, each with its scan restriction
    observations: Vec<(usize, ScanFilterOf<T>)>,
    cycle_start_idx: usize,
    cycle_stop_idx: usize,
    mass_tolerance: f32,
}

impl<'a, T: DIADataTrait> XicExtractor<'a, T> {
    pub fn new(
        dia_data: &'a T,
        precursor_mz: f32,
        mobility: MobilityFilter,
        cycle_start_idx: usize,
        cycle_stop_idx: usize,
        mass_tolerance: f32,
    ) -> Self {
        Self {
            dia_data,
            observations: dia_data.select_observations(precursor_mz, mobility),
            cycle_start_idx,
            cycle_stop_idx,
            mass_tolerance,
        }
    }

    /// The extractor for the given quadrupole observations.
    pub fn for_observations(
        dia_data: &'a T,
        observations: Vec<(usize, ScanFilterOf<T>)>,
        cycle_start_idx: usize,
        cycle_stop_idx: usize,
        mass_tolerance: f32,
    ) -> Self {
        Self {
            dia_data,
            observations,
            cycle_start_idx,
            cycle_stop_idx,
            mass_tolerance,
        }
    }

    /// The same extractor for other cycles.
    pub fn with_cycles(self, cycle_start_idx: usize, cycle_stop_idx: usize) -> Self {
        Self {
            cycle_start_idx,
            cycle_stop_idx,
            ..self
        }
    }

    pub fn num_cycles(&self) -> usize {
        self.cycle_stop_idx - self.cycle_start_idx
    }

    /// The quadrupole observations that the XICs come from.
    pub fn into_obs_indices(self) -> Vec<usize> {
        self.observations
            .into_iter()
            .map(|(obs_idx, _)| obs_idx)
            .collect()
    }

    /// Adds the XIC at each (row, m/z) pair of `rows` to that row of `xic` (rows x cycles).
    pub fn fill_rows<I>(&self, xic: &mut Array2<f32>, rows: I)
    where
        I: IntoIterator<Item = (usize, f32)>,
    {
        self.for_each_row_peak(rows, |row, cycle, intensity, _| {
            xic[[row, cycle]] += intensity;
        });
    }

    /// Like `fill_rows`, and also sets `dense_mz` to the intensity-weighted mean m/z of the peaks of each cycle.
    pub fn fill_rows_with_mz<I>(&self, xic: &mut Array2<f32>, dense_mz: &mut Array2<f32>, rows: I)
    where
        I: IntoIterator<Item = (usize, f32)>,
    {
        let mz_values = &self.dia_data.mz_index().mz;
        self.for_each_row_peak(rows, |row, cycle, intensity, mz_idx| {
            add_peak_with_mz(
                &mut xic[[row, cycle]],
                &mut dense_mz[[row, cycle]],
                intensity,
                mz_values[mz_idx],
            );
        });
    }

    /// The number of peaks within the mass tolerance of each m/z, over the cycles and quadrupole observations of the
    /// extractor.
    pub fn count_peaks(&self, mz: &[f32]) -> Vec<u32> {
        let mut num_peaks = vec![0; mz.len()];
        self.for_each_row_peak(mz.iter().copied().enumerate(), |row, _, _, _| {
            num_peaks[row] += 1
        });
        num_peaks
    }

    /// Calls `add_peak(row, cycle - cycle_start_idx, intensity, mz_idx)` for every peak within the mass tolerance of
    /// each (row, m/z) pair of `rows`, in the cycles and quadrupole observations of the extractor.
    fn for_each_row_peak<I>(&self, rows: I, mut add_peak: impl FnMut(usize, usize, f32, usize))
    where
        I: IntoIterator<Item = (usize, f32)>,
    {
        let mz_index = self.dia_data.mz_index();
        for (row, mz) in rows {
            let mz_indices = mz_index.tolerance_range(mz, self.mass_tolerance);
            self.for_each_peak(mz_indices, |cycle, intensity, mz_idx| {
                add_peak(row, cycle, intensity, mz_idx)
            });
        }
    }

    /// Calls `add_peak(cycle - cycle_start_idx, intensity, mz_idx)` for every peak of the m/z indices `mz_indices`, in
    /// the cycles and quadrupole observations of the extractor.
    #[inline]
    pub fn for_each_peak(
        &self,
        mz_indices: Range<usize>,
        mut add_peak: impl FnMut(usize, f32, usize),
    ) {
        if mz_indices.is_empty() {
            return;
        }
        for (obs_idx, scan_filter) in &self.observations {
            self.dia_data.quadrupole_observations()[*obs_idx].for_each_peak(
                scan_filter,
                mz_indices.clone(),
                self.cycle_start_idx,
                self.cycle_stop_idx,
                &mut add_peak,
            );
        }
    }
}

/// A dense XIC matrix
pub struct DenseXICObservation {
    /// Dense XIC matrix: [fragment_index, cycle_index] -> intensity
    pub dense_xic: Array2<f32>,
}

impl DenseXICObservation {
    /// Create a new DenseXICObservation from DIA data and parameters
    ///
    /// This constructor pattern allows for zero-cost abstractions and full
    /// compiler optimization through monomorphization.
    #[inline]
    pub fn new<T: DIADataTrait>(
        dia_data: &T,
        precursor_mz: f32,
        mobility: MobilityFilter,
        cycle_start_idx: usize,
        cycle_stop_idx: usize,
        mass_tolerance: f32,
        fragment_mz: &[f32], // Use slice for better performance
    ) -> Self {
        let extractor = XicExtractor::new(
            dia_data,
            precursor_mz,
            mobility,
            cycle_start_idx,
            cycle_stop_idx,
            mass_tolerance,
        );
        let mut dense_xic = Array2::zeros((fragment_mz.len(), extractor.num_cycles()));
        extractor.fill_rows(&mut dense_xic, fragment_mz.iter().copied().enumerate());

        Self { dense_xic }
    }
}

#[cfg(test)]
mod tests;
