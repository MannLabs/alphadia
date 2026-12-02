//! The MS1 survey scans of a run, on their own time axis.

use numpy::ndarray::Array1;

use crate::quadrupole_observation::QuadrupoleObservation;
use crate::rt_index::RTIndex;

/// The MS1 survey scans of a run, on their own time axis, so they do not need to follow the MS2 cycle.
pub struct Ms1Data {
    /// all MS1 scans in one observation; peaks indexed by MS1 scan, not by MS2 cycle
    pub quadrupole_observation: QuadrupoleObservation,
    /// retention time of each MS1 scan in seconds, ascending, [n_ms1_scans]
    pub rt_values: Array1<f32>,
    /// built from `rt_values`: RT per MS1 scan and the mean MS1 interval
    pub rt_index: RTIndex,
}

impl Ms1Data {
    /// Fails if the observation and the RT values do not cover the same MS1 scans, or if the RT values are not
    /// ascending.
    pub fn new(
        quadrupole_observation: QuadrupoleObservation,
        rt_values: Array1<f32>,
    ) -> Result<Self, String> {
        if quadrupole_observation.num_cycles != rt_values.len() {
            return Err(format!(
                "MS1 observation has {} scans but {} retention times",
                quadrupole_observation.num_cycles,
                rt_values.len()
            ));
        }
        if rt_values.windows(2).into_iter().any(|w| w[1] < w[0]) {
            return Err("MS1 retention times must be ascending".to_string());
        }
        let rt_index = RTIndex::from_rt(rt_values.clone());
        Ok(Self {
            quadrupole_observation,
            rt_values,
            rt_index,
        })
    }

    /// The MS1 scans `[start, stop)` acquired at `rt_start <= rt < rt_stop`.
    pub fn scan_range(&self, rt_start: f32, rt_stop: f32) -> (usize, usize) {
        let rt = self
            .rt_values
            .as_slice()
            .expect("an owned Array1 is contiguous");
        (
            rt.partition_point(|&t| t < rt_start),
            rt.partition_point(|&t| t < rt_stop),
        )
    }

    pub fn memory_footprint_bytes(&self) -> usize {
        self.quadrupole_observation.memory_footprint_bytes()
            + 2 * self.rt_values.len() * std::mem::size_of::<f32>()
    }
}
