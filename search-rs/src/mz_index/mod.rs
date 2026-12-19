use crate::constants::PPM;
use numpy::ndarray::Array1;
use once_cell::sync::Lazy;
use std::ops::Range;

pub const RESOLUTION_PPM: f32 = 1.0;
pub const MZ_START: f32 = 150.0;
pub const MZ_END: f32 = 2000.0;

pub fn ppm_index(resolution_ppm: f32, mz_start: f32, mz_end: f32) -> Array1<f32> {
    let mz_start_safe = mz_start.max(50.0);

    // Estimate final size based on geometric series: n ≈ ln(mz_end/mz_start) / ln(1 + resolution_ppm/1e6)
    let growth_factor = 1.0 + (resolution_ppm / 1e6);
    let estimated_size = ((mz_end / mz_start_safe).ln() / growth_factor.ln()) as usize + 1;

    let mut index: Vec<f32> = Vec::with_capacity(estimated_size);
    index.push(mz_start_safe);
    let mut current_mz = mz_start_safe;

    while current_mz < mz_end {
        current_mz += current_mz * (resolution_ppm / 1e6);
        index.push(current_mz);
    }

    Array1::from_vec(index)
}

static GLOBAL_MZ_INDEX: Lazy<MZIndex> = Lazy::new(MZIndex::new);

#[derive(Clone)]
pub struct MZIndex {
    pub mz: Array1<f32>,
}

impl Default for MZIndex {
    fn default() -> Self {
        Self::new()
    }
}

impl MZIndex {
    pub fn new() -> Self {
        Self {
            mz: ppm_index(RESOLUTION_PPM, MZ_START, MZ_END),
        }
    }

    pub fn global() -> &'static MZIndex {
        &GLOBAL_MZ_INDEX
    }

    pub fn len(&self) -> usize {
        self.mz.len()
    }

    pub fn find_closest_index(&self, mz: f32) -> usize {
        let mut left = 0;
        let mut right = self.mz.len();

        while left < right {
            let mid = left + (right - left) / 2;

            if self.mz[mid] == mz {
                return mid;
            }

            if self.mz[mid] < mz {
                left = mid + 1;
            } else {
                right = mid;
            }
        }

        // After the loop, left is the insertion point
        // We need to check which of the adjacent indices is closer
        if left == 0 {
            return 0;
        }
        if left == self.mz.len() {
            return self.mz.len() - 1;
        }

        let left_diff = (self.mz[left] - mz).abs();
        let right_diff = (self.mz[left - 1] - mz).abs();

        if left_diff < right_diff {
            left
        } else {
            left - 1
        }
    }

    /// The indices of the m/z values in the range [lower_mz, upper_mz].
    pub fn mz_range_indices(&self, lower_mz: f32, upper_mz: f32) -> Range<usize> {
        let values = self.mz.as_slice().expect("the m/z values are contiguous");
        let start_idx = values.partition_point(|&value| value < lower_mz);
        let mut end_idx = start_idx;
        while end_idx < values.len() && values[end_idx] <= upper_mz {
            end_idx += 1;
        }
        start_idx..end_idx
    }

    /// The indices of the m/z values within `mass_tolerance` (ppm) of `mz`.
    pub fn tolerance_range(&self, mz: f32, mass_tolerance: f32) -> Range<usize> {
        let delta_mz = mz * mass_tolerance * PPM;
        self.mz_range_indices(mz - delta_mz, mz + delta_mz)
    }
}

#[cfg(test)]
mod tests;
