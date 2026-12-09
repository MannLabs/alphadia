use crate::mz_index::MZIndex;
use crate::rt_index::RTIndex;
use std::ops::Range;

/// Trait for DIA data structures that support peak group scoring
pub trait DIADataTrait {
    type QuadrupoleObservation: QuadrupoleObservationTrait;

    fn get_valid_observations(&self, precursor_mz: f32) -> Vec<usize>;
    fn mz_index(&self) -> &MZIndex;
    fn rt_index(&self) -> &RTIndex;
    fn quadrupole_observations(&self) -> &[Self::QuadrupoleObservation];

    // Common functionality that both implementations have
    fn num_observations(&self) -> usize {
        self.quadrupole_observations().len()
    }

    fn memory_footprint_bytes(&self) -> usize;

    fn memory_footprint_mb(&self) -> f64 {
        self.memory_footprint_bytes() as f64 / (1024.0 * 1024.0)
    }
}

/// Trait for quadrupole observation types that give the peaks of a range of m/z indices and cycles
pub trait QuadrupoleObservationTrait {
    /// Calls `add_peak(cycle - cycle_start_idx, intensity, mz_idx)` for every peak of the m/z indices `mz_indices`
    /// in the cycles from `cycle_start_idx` to `cycle_stop_idx` (exclusive).
    fn for_each_peak(
        &self,
        mz_indices: Range<usize>,
        cycle_start_idx: usize,
        cycle_stop_idx: usize,
        add_peak: impl FnMut(usize, f32, usize),
    );
}
