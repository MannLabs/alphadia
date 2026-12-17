use numpy::ndarray::Array1;
use once_cell::sync::Lazy;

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

/// Buckets of the bucket table per Th.
const BUCKETS_PER_TH: f32 = 16.0;

#[derive(Clone)]
pub struct MZIndex {
    pub mz: Array1<f32>,
    /// first index whose m/z is at least `bucket_edge(b)`, for each bucket `b` and the end of the last bucket: a
    /// search for an m/z only reads the entries around its bucket
    bucket_start: Vec<u32>,
}

impl Default for MZIndex {
    fn default() -> Self {
        Self::new()
    }
}

impl MZIndex {
    pub fn new() -> Self {
        Self::from_mz(ppm_index(RESOLUTION_PPM, MZ_START, MZ_END))
    }

    /// The index of the ascending m/z values `mz`.
    fn from_mz(mz: Array1<f32>) -> Self {
        let values = mz.as_slice().expect("an owned Array1 is contiguous");
        let num_buckets = match (values.first(), values.last()) {
            (Some(&first), Some(&last)) => ((last - first) * BUCKETS_PER_TH) as usize + 2,
            _ => 0,
        };
        let mut index = Self {
            mz,
            bucket_start: Vec::new(),
        };
        let bucket_start = (0..=num_buckets)
            .map(|b| {
                let edge = index.bucket_edge(b);
                index.mz.as_slice().unwrap().partition_point(|&v| v < edge) as u32
            })
            .collect();
        index.bucket_start = bucket_start;
        index
    }

    pub fn global() -> &'static MZIndex {
        &GLOBAL_MZ_INDEX
    }

    pub fn len(&self) -> usize {
        self.mz.len()
    }

    /// The lower m/z of bucket `b`; exact in f32 as the buckets are 1/16 Th.
    #[inline]
    fn bucket_edge(&self, b: usize) -> f32 {
        self.mz[0] + b as f32 / BUCKETS_PER_TH
    }

    /// The first index whose m/z is not below `mz` (the length if there is none), as a binary search over all m/z
    /// values gives it.
    #[inline]
    pub fn lower_bound(&self, mz: f32) -> usize {
        let values = self.mz.as_slice().expect("an owned Array1 is contiguous");
        if mz.is_nan() || mz <= values[0] {
            return 0;
        }
        let last_bucket = self.bucket_start.len() - 2;
        // the bucket of mz, which rounding can move by one: the search covers the buckets on both sides
        let b = (((mz - values[0]) * BUCKETS_PER_TH) as usize).min(last_bucket);
        let lo = self.bucket_start[b.saturating_sub(1)] as usize;
        let hi = self.bucket_start[(b + 2).min(last_bucket + 1)] as usize;
        lo + values[lo..hi].partition_point(|&v| v < mz)
    }

    pub fn find_closest_index(&self, mz: f32) -> usize {
        let left = self.lower_bound(mz);
        if left < self.mz.len() && self.mz[left] == mz {
            return left;
        }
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

    /// Returns an iterator over the indices of m/z values in the range [lower_mz, upper_mz]
    ///
    /// This finds the first index with m/z >= lower_mz and iterates until the last index with m/z <= upper_mz
    pub fn mz_range_indices(&self, lower_mz: f32, upper_mz: f32) -> std::ops::Range<usize> {
        let values = self.mz.as_slice().expect("an owned Array1 is contiguous");
        let start_idx = self.lower_bound(lower_mz);
        let end_idx = start_idx
            + values[start_idx..]
                .iter()
                .take_while(|&&v| v <= upper_mz)
                .count();
        start_idx..end_idx
    }
}

#[cfg(test)]
mod tests;
