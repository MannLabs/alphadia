use crate::traits::QuadrupoleObservationTrait;
use std::ops::Range;

#[cfg(test)]
mod tests;

/// Number of peaks of one m/z index up to which the first peak of a cycle range is searched from the start
const MAX_PEAKS_FOR_LINEAR_SEARCH: usize = 16;

/// Optimized QuadrupoleObservation structure
///
/// Instead of millions of objects with individual Vec allocations,
/// this uses consolidated arrays with index-based slicing.
#[derive(Debug, Clone)]
pub struct QuadrupoleObservation {
    pub isolation_window: [f32; 2],
    pub num_cycles: usize,

    /// Start indices for each mz_index slice. Length = mz_index.len() + 1
    /// The stop index for slice[i] is slice_starts[i+1]
    pub slice_starts: Vec<u32>,

    /// All cycle indices concatenated from all slices
    pub cycle_indices: Vec<u16>,

    /// All intensities concatenated from all slices
    pub intensities: Vec<f32>,
}

impl QuadrupoleObservation {
    /// Create a new empty observation with exact pre-allocation
    pub fn new_with_capacity(
        isolation_window: [f32; 2],
        num_cycles: usize,
        mz_index_len: usize,
        total_peaks: usize,
    ) -> Self {
        let mut slice_starts = Vec::with_capacity(mz_index_len + 1);
        slice_starts.push(0); // First slice starts at 0

        Self {
            isolation_window,
            num_cycles,
            slice_starts,
            cycle_indices: Vec::with_capacity(total_peaks),
            intensities: Vec::with_capacity(total_peaks),
        }
    }

    /// Get the cycle indices and intensities for a specific mz_index
    pub fn get_slice_data(&self, mz_idx: usize) -> (&[u16], &[f32]) {
        let start = self.slice_starts[mz_idx] as usize;
        let stop = self.slice_starts[mz_idx + 1] as usize;

        (
            &self.cycle_indices[start..stop],
            &self.intensities[start..stop],
        )
    }

    /// Add peak data for a specific mz_index (used during building)
    pub fn add_peak_data(&mut self, cycle_idx: u16, intensity: f32) {
        self.cycle_indices.push(cycle_idx);
        self.intensities.push(intensity);
    }

    /// Finalize a slice by recording its end position
    pub fn finalize_slice(&mut self) {
        self.slice_starts.push(self.cycle_indices.len() as u32);
    }

    /// Calls `add_peak(cycle - cycle_start_idx, intensity, mz_idx)` for every peak of the m/z indices `mz_indices`
    /// in the cycles from `cycle_start_idx` to `cycle_stop_idx` (exclusive).
    #[inline(always)]
    pub fn for_each_peak(
        &self,
        mz_indices: Range<usize>,
        cycle_start_idx: usize,
        cycle_stop_idx: usize,
        mut add_peak: impl FnMut(usize, f32, usize),
    ) {
        if mz_indices.is_empty() {
            return;
        }
        // The peaks of consecutive m/z indices are consecutive, and the peaks of one m/z index are in cycle order.
        let slice_starts = &self.slice_starts[mz_indices.start..=mz_indices.end];
        if slice_starts[0] == slice_starts[slice_starts.len() - 1] {
            return;
        }
        let cycle_start = cycle_start_idx as u16;
        for (offset, limits) in slice_starts.windows(2).enumerate() {
            let (start, stop) = (limits[0] as usize, limits[1] as usize);
            let cycle_indices = &self.cycle_indices[start..stop];
            // Most m/z indices have few peaks, for which a search from the start is the fastest.
            let first = if cycle_indices.len() <= MAX_PEAKS_FOR_LINEAR_SEARCH {
                cycle_indices
                    .iter()
                    .position(|&cycle| cycle >= cycle_start)
                    .unwrap_or(cycle_indices.len())
            } else {
                cycle_indices.partition_point(|&cycle| cycle < cycle_start)
            };
            for (&cycle, &intensity) in cycle_indices[first..]
                .iter()
                .zip(&self.intensities[start + first..stop])
            {
                let cycle = cycle as usize;
                if cycle >= cycle_stop_idx {
                    break;
                }
                add_peak(
                    cycle - cycle_start_idx,
                    intensity,
                    mz_indices.start + offset,
                );
            }
        }
    }

    /// Calculate memory footprint of this optimized observation
    pub fn memory_footprint_bytes(&self) -> usize {
        let mut total_size = 0;

        // Fixed size components
        total_size += std::mem::size_of::<[f32; 2]>(); // isolation_window
        total_size += std::mem::size_of::<usize>(); // num_cycles

        // Vec overheads - only 3 total!
        total_size += std::mem::size_of::<Vec<u32>>(); // slice_starts
        total_size += std::mem::size_of::<Vec<u16>>(); // cycle_indices
        total_size += std::mem::size_of::<Vec<f32>>(); // intensities

        // Actual data
        total_size += self.slice_starts.len() * std::mem::size_of::<u32>();
        total_size += self.cycle_indices.len() * std::mem::size_of::<u16>();
        total_size += self.intensities.len() * std::mem::size_of::<f32>();

        total_size
    }
}

impl QuadrupoleObservationTrait for QuadrupoleObservation {
    #[inline(always)]
    fn for_each_peak(
        &self,
        mz_indices: Range<usize>,
        cycle_start_idx: usize,
        cycle_stop_idx: usize,
        add_peak: impl FnMut(usize, f32, usize),
    ) {
        self.for_each_peak(mz_indices, cycle_start_idx, cycle_stop_idx, add_peak)
    }
}
