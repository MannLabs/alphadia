use crate::mz_index::MZIndex;
use crate::traits::QuadrupoleObservationTrait;
use std::ops::Range;

/// One diaPASEF window group: peaks bucketed on the global m/z index like
/// `QuadrupoleObservation`, each slice sorted by cycle, plus the scan of every peak.
pub struct TimsQuadrupoleObservation {
    /// Lowest and highest m/z isolated by any scan of the group.
    pub(crate) isolation_window: [f32; 2],

    /// Isolation window of every scan, `None` where the quadrupole was not set.
    pub(crate) scan_windows: Vec<Option<[f32; 2]>>,

    /// The peaks of m/z index `i` are `slice_starts[i]..slice_starts[i + 1]`.
    pub(crate) slice_starts: Vec<u32>,
    pub(crate) cycle_indices: Vec<u16>,
    pub(crate) scan_indices: Vec<u16>,
    pub(crate) intensities: Vec<f32>,
}

impl TimsQuadrupoleObservation {
    pub fn new(scan_windows: Vec<Option<[f32; 2]>>) -> Self {
        let isolation_window = scan_windows
            .iter()
            .flatten()
            .fold([f32::INFINITY, f32::NEG_INFINITY], |acc, w| {
                [acc[0].min(w[0]), acc[1].max(w[1])]
            });
        Self {
            isolation_window,
            scan_windows,
            slice_starts: Vec::new(),
            cycle_indices: Vec::new(),
            scan_indices: Vec::new(),
            intensities: Vec::new(),
        }
    }

    pub fn isolates(&self, scan: usize, precursor_mz: f32) -> bool {
        matches!(self.scan_windows[scan], Some([lo, hi]) if lo <= precursor_mz && precursor_mz <= hi)
    }

    /// Scans in `scans` that isolated the precursor, as a mask over all scans; `None` if there are none.
    pub fn scan_mask(&self, precursor_mz: f32, scans: std::ops::Range<usize>) -> Option<Vec<bool>> {
        if precursor_mz < self.isolation_window[0] || precursor_mz > self.isolation_window[1] {
            return None;
        }
        let mut mask = vec![false; self.scan_windows.len()];
        let mut any = false;
        for scan in scans {
            if self.isolates(scan, precursor_mz) {
                mask[scan] = true;
                any = true;
            }
        }
        any.then_some(mask)
    }

    /// Like `for_each_peak`, but `add_peak` also gets the scan of the peak.
    ///
    /// The ion mobility of a peak is the mobility of its scan, so every mobility quantity needs the scan. Only
    /// timsTOF data has scans, so this stays beside the trait method instead of widening it.
    #[inline]
    pub(crate) fn for_each_peak_with_scan(
        &self,
        scan_filter: &[bool],
        mz_indices: Range<usize>,
        cycle_start_idx: usize,
        cycle_stop_idx: usize,
        mut add_peak: impl FnMut(usize, f32, usize, usize),
    ) {
        for mz_idx in mz_indices {
            let start = self.slice_starts[mz_idx] as usize;
            let stop = self.slice_starts[mz_idx + 1] as usize;
            let cycle_indices = &self.cycle_indices[start..stop];
            let first = cycle_indices.partition_point(|c| (*c as usize) < cycle_start_idx);
            for i in first..cycle_indices.len() {
                let cycle_idx = cycle_indices[i] as usize;
                if cycle_idx >= cycle_stop_idx {
                    break;
                }
                let peak = start + i;
                let scan = self.scan_indices[peak] as usize;
                if scan_filter[scan] {
                    add_peak(
                        cycle_idx - cycle_start_idx,
                        self.intensities[peak],
                        mz_idx,
                        scan,
                    );
                }
            }
        }
    }

    pub fn num_peaks(&self) -> usize {
        self.intensities.len()
    }

    pub fn memory_footprint_bytes(&self) -> usize {
        self.slice_starts.len() * std::mem::size_of::<u32>()
            + self.num_peaks() * (std::mem::size_of::<u16>() * 2 + std::mem::size_of::<f32>())
            + self.scan_windows.len() * std::mem::size_of::<Option<[f32; 2]>>()
    }
}

impl QuadrupoleObservationTrait for TimsQuadrupoleObservation {
    /// Mask over scans: whether a peak on that scan belongs to the precursor.
    type ScanFilter = Vec<bool>;

    /// Like `QuadrupoleObservation`, but only peaks on a scan set in `scan_filter` count.
    fn closest_peak_in_cycle(
        &self,
        mz_index: &MZIndex,
        scan_filter: &Vec<bool>,
        cycle_idx: usize,
        mass_tolerance: f32,
        mz: f32,
    ) -> Option<usize> {
        let delta_mz = mz * mass_tolerance * 1e-6;
        mz_index
            .mz_range_indices(mz - delta_mz, mz + delta_mz)
            .filter(|&mz_idx| {
                let start = self.slice_starts[mz_idx] as usize;
                let stop = self.slice_starts[mz_idx + 1] as usize;
                let cycle_indices = &self.cycle_indices[start..stop];
                let first = cycle_indices.partition_point(|c| (*c as usize) < cycle_idx);
                (first..cycle_indices.len())
                    .take_while(|&i| cycle_indices[i] as usize == cycle_idx)
                    .any(|i| scan_filter[self.scan_indices[start + i] as usize])
            })
            .min_by(|&a, &b| {
                (mz_index.mz[a] - mz)
                    .abs()
                    .total_cmp(&(mz_index.mz[b] - mz).abs())
            })
    }

    #[inline]
    fn for_each_peak(
        &self,
        scan_filter: &Vec<bool>,
        mz_indices: Range<usize>,
        cycle_start_idx: usize,
        cycle_stop_idx: usize,
        mut add_peak: impl FnMut(usize, f32, usize),
    ) {
        for mz_idx in mz_indices {
            let start = self.slice_starts[mz_idx] as usize;
            let stop = self.slice_starts[mz_idx + 1] as usize;
            let cycle_indices = &self.cycle_indices[start..stop];
            let first = cycle_indices.partition_point(|c| (*c as usize) < cycle_start_idx);
            for i in first..cycle_indices.len() {
                let cycle_idx = cycle_indices[i] as usize;
                if cycle_idx >= cycle_stop_idx {
                    break;
                }
                let peak = start + i;
                if scan_filter[self.scan_indices[peak] as usize] {
                    add_peak(cycle_idx - cycle_start_idx, self.intensities[peak], mz_idx);
                }
            }
        }
    }
}
