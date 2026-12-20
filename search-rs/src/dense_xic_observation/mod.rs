use crate::quadrupole_observation::add_peak_with_mz;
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

    /// Calls `add_peak(row, cycle - cycle_start_idx, intensity, mz_idx)` for every peak within the mass tolerance of
    /// each (row, m/z) pair of `rows`, in the cycles and quadrupole observations of the extractor.
    fn for_each_row_peak<I>(&self, rows: I, mut add_peak: impl FnMut(usize, usize, f32, usize))
    where
        I: IntoIterator<Item = (usize, f32)>,
    {
        let mz_index = self.dia_data.mz_index();
        let rows: Vec<(usize, Range<usize>)> = rows
            .into_iter()
            .map(|(row, mz)| (row, mz_index.tolerance_range(mz, self.mass_tolerance)))
            .collect();
        for (obs_idx, scan_filter) in &self.observations {
            let obs = &self.dia_data.quadrupole_observations()[*obs_idx];
            for (row, mz_indices) in &rows {
                let row = *row;
                obs.for_each_peak(
                    scan_filter,
                    mz_indices.clone(),
                    self.cycle_start_idx,
                    self.cycle_stop_idx,
                    |cycle, intensity, mz_idx| add_peak(row, cycle, intensity, mz_idx),
                );
            }
        }
    }
}

/// Encapsulates a dense XIC matrix with metadata about its construction
pub struct DenseXICObservation {
    /// Dense XIC matrix: [fragment_index, cycle_index] -> intensity
    pub dense_xic: Array2<f32>,

    /// Indices of observations that contributed to this dense XIC
    #[allow(dead_code)] // Metadata for debugging/analysis
    pub contributing_obs_indices: Vec<usize>,

    /// Cycle range metadata
    #[allow(dead_code)] // Metadata for debugging/analysis
    pub cycle_start_idx: usize,
    #[allow(dead_code)] // Metadata for debugging/analysis
    pub cycle_stop_idx: usize,

    /// Mass tolerance used for extraction
    #[allow(dead_code)] // Metadata for debugging/analysis
    pub mass_tolerance: f32,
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

        Self {
            dense_xic,
            contributing_obs_indices: extractor.into_obs_indices(),
            cycle_start_idx,
            cycle_stop_idx,
            mass_tolerance,
        }
    }
}

/// Encapsulates dense XIC and m/z matrices with metadata about their construction
#[allow(dead_code)]
pub struct DenseXICMZObservation {
    /// Dense XIC matrix: [fragment_index, cycle_index] -> intensity
    pub dense_xic: Array2<f32>,

    /// Dense m/z matrix: [fragment_index, cycle_index] -> m/z
    pub dense_mz: Array2<f32>,

    /// Indices of observations that contributed to this dense XIC
    #[allow(dead_code)] // Metadata for debugging/analysis
    pub contributing_obs_indices: Vec<usize>,

    /// Cycle range metadata
    #[allow(dead_code)] // Metadata for debugging/analysis
    pub cycle_start_idx: usize,
    #[allow(dead_code)] // Metadata for debugging/analysis
    pub cycle_stop_idx: usize,

    /// Mass tolerance used for extraction
    #[allow(dead_code)] // Metadata for debugging/analysis
    pub mass_tolerance: f32,
}

impl DenseXICMZObservation {
    /// Create a new DenseXICMZObservation from DIA data and parameters
    ///
    /// This constructor pattern allows for zero-cost abstractions and full
    /// compiler optimization through monomorphization.
    #[inline]
    #[allow(dead_code)]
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
        let shape = (fragment_mz.len(), extractor.num_cycles());
        let mut dense_xic = Array2::zeros(shape);
        let mut dense_mz = Array2::zeros(shape);
        extractor.fill_rows_with_mz(
            &mut dense_xic,
            &mut dense_mz,
            fragment_mz.iter().copied().enumerate(),
        );

        Self {
            dense_xic,
            dense_mz,
            contributing_obs_indices: extractor.into_obs_indices(),
            cycle_start_idx,
            cycle_stop_idx,
            mass_tolerance,
        }
    }
}

#[cfg(test)]
mod tests;
