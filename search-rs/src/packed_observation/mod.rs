//! A packed, m/z-centric store of the peaks of one isolation window, 6 bytes per peak.
//!
//! Per peak, one `u32` word holds the low 6 bits of its `mz_index` (bits 31–26) and the index `k` of its spectrum
//! within the observation (bits 25–0), and one `u16` holds its intensity as a log code. The words are sorted by
//! (`mz_index`, `k`); `block_starts` gives the first word of each block of 64 `mz_index`, so the block is not in the
//! word. `spectrum_cycle_idx` maps each spectrum to its DIA cycle.
//!
//! An XIC over the cycles `[cycle_start, cycle_stop)` reads one contiguous run of words, and keeps the words of the
//! spectra `[k0, k1)` of these cycles. Peaks are added in the order (`mz_index`, `k`, input order), the order of the
//! dense layout it replaces, so the float sums do not depend on the layout.

use std::sync::LazyLock;

use numpy::ndarray::ArrayViewMut1;

use crate::constants::PPM;
use crate::mz_index::MZIndex;

#[cfg(test)]
mod tests;

/// Bits of the spectrum index `k` in a word.
const K_BITS: u32 = 26;
const K_MASK: u32 = (1 << K_BITS) - 1;
/// `mz_index` per block: the low 6 bits of the `mz_index` are in the word.
const BLOCK_BITS: u32 = 6;
const BLOCK_MASK: usize = (1 << BLOCK_BITS) - 1;
/// Runs of at most this many words are read in one loop without branches.
const SHORT_RUN: usize = 48;

/// Largest intensity the code covers; larger intensities get the largest code.
const MAX_INTENSITY: f64 = 1e10;
const MAX_CODE: u16 = u16::MAX;

/// The intensity of each code: 0 for code 0, `exp((code - 1) / 65_534 * ln(1e10))` for codes 1 to 65_535.
static INTENSITY_OF_CODE: LazyLock<Vec<f32>> = LazyLock::new(|| {
    let step = MAX_INTENSITY.ln() / f64::from(MAX_CODE - 1);
    std::iter::once(0.0)
        .chain((1..=MAX_CODE).map(|code| (f64::from(code - 1) * step).exp() as f32))
        .collect()
});

/// The log code of an intensity: 0 for 0 (and for a negative or NaN intensity), otherwise
/// `1 + round(ln(max(i, 1)) / ln(1e10) * 65_534)`, at most 65_535. The decoded intensity is within 0.018 % of
/// intensities from 1 to 1e10.
pub fn encode_intensity(intensity: f32) -> u16 {
    if intensity.is_nan() || intensity <= 0.0 {
        return 0;
    }
    let scaled = f64::from(intensity.max(1.0)).ln() / MAX_INTENSITY.ln() * f64::from(MAX_CODE - 1);
    (1.0 + scaled.round()).min(f64::from(MAX_CODE)) as u16
}

/// The intensity of a log code, see `encode_intensity`.
#[inline]
pub fn decode_intensity(code: u16) -> f32 {
    INTENSITY_OF_CODE[code as usize]
}

/// The peaks of one isolation window, packed; see the module documentation.
#[derive(Debug, Clone, PartialEq)]
pub struct PackedObservation {
    pub isolation_window: [f32; 2],
    /// number of cycles of the run (for MS1 data: number of MS1 scans)
    pub num_cycles: usize,
    /// `(mz_index & 63) << 26 | k` per peak, sorted
    peaks: Vec<u32>,
    /// log intensity code per peak, in the order of `peaks`
    intensities: Vec<u16>,
    /// first word of each block of 64 `mz_index`, and the end
    block_starts: Vec<u32>,
    /// cycle of each spectrum `k`, ascending
    spectrum_cycle_idx: Vec<u16>,
}

impl PackedObservation {
    /// Builds the observation from its spectra and their peaks.
    ///
    /// `spectrum_cycle_idx` holds the cycle of each spectrum `k` of the observation, ascending. `peaks` holds, per
    /// spectrum in the order of `k`, the `(mz_index, intensity)` of its peaks. The peaks are sorted by `mz_index`
    /// with a stable sort, so peaks of one `mz_index` keep the order of `k` and, within a spectrum, the input order.
    ///
    /// Returns `Err` if the cycles are not ascending or not below `num_cycles`, if there are more spectra than
    /// 26 bits can index, more peaks than `u32` can index, or an `mz_index` outside the global `MZIndex`.
    pub fn new(
        isolation_window: [f32; 2],
        num_cycles: usize,
        spectrum_cycle_idx: Vec<u16>,
        peaks: &[Vec<(u32, f32)>],
    ) -> Result<Self, String> {
        if spectrum_cycle_idx.len() != peaks.len() {
            return Err(format!(
                "there must be one cycle per spectrum, got {} cycles for {} spectra",
                spectrum_cycle_idx.len(),
                peaks.len()
            ));
        }
        if spectrum_cycle_idx.len() > K_MASK as usize + 1 {
            return Err(format!(
                "{} spectra are more than the {} an observation can index",
                spectrum_cycle_idx.len(),
                K_MASK as usize + 1
            ));
        }
        if spectrum_cycle_idx.windows(2).any(|w| w[1] < w[0]) {
            return Err("the cycles of the spectra must be ascending".to_string());
        }
        if let Some(&last) = spectrum_cycle_idx.last() {
            if last as usize >= num_cycles {
                return Err(format!("cycle {last} is not below the {num_cycles} cycles"));
            }
        }
        let num_peaks: usize = peaks.iter().map(Vec::len).sum();
        if num_peaks > u32::MAX as usize {
            return Err(format!(
                "{num_peaks} peaks are more than the {} an observation can index",
                u32::MAX
            ));
        }
        let num_bins = MZIndex::global().len();
        if let Some(&(bin, _)) = peaks
            .iter()
            .flatten()
            .find(|&&(bin, _)| bin as usize >= num_bins)
        {
            return Err(format!(
                "mz_index {bin} is not below the {num_bins} m/z bins"
            ));
        }

        // stable counting sort by mz_index: count, then place in input order
        let mut position = vec![0u32; num_bins + 1];
        for &(bin, _) in peaks.iter().flatten() {
            position[bin as usize + 1] += 1;
        }
        for bin in 0..num_bins {
            position[bin + 1] += position[bin];
        }
        let num_blocks = num_bins.div_ceil(1 << BLOCK_BITS);
        let block_starts: Vec<u32> = (0..=num_blocks)
            .map(|block| position[(block << BLOCK_BITS).min(num_bins)])
            .collect();
        let mut words = vec![0u32; num_peaks];
        let mut codes = vec![0u16; num_peaks];
        for (k, spectrum) in peaks.iter().enumerate() {
            for &(bin, intensity) in spectrum {
                let slot = &mut position[bin as usize];
                words[*slot as usize] = ((bin & BLOCK_MASK as u32) << K_BITS) | k as u32;
                codes[*slot as usize] = encode_intensity(intensity);
                *slot += 1;
            }
        }

        Ok(Self {
            isolation_window,
            num_cycles,
            peaks: words,
            intensities: codes,
            block_starts,
            spectrum_cycle_idx,
        })
    }

    /// Number of peaks.
    pub fn num_peaks(&self) -> usize {
        self.peaks.len()
    }

    /// The spectra `[k0, k1)` of the cycles `[cycle_start, cycle_stop)`.
    #[inline]
    fn spectrum_range(&self, cycle_start: usize, cycle_stop: usize) -> (u32, u32) {
        let below = |cycle: usize| {
            self.spectrum_cycle_idx
                .partition_point(|&c| (c as usize) < cycle) as u32
        };
        (below(cycle_start), below(cycle_stop))
    }

    /// The words of `mz_idx` whose spectrum is in `[k0, k1)`, as a range of word positions.
    #[inline]
    fn word_range(&self, mz_idx: usize, k0: u32, k1: u32) -> std::ops::Range<usize> {
        let block = mz_idx >> BLOCK_BITS;
        let start = self.block_starts[block] as usize;
        let block_words = &self.peaks[start..self.block_starts[block + 1] as usize];
        let base = ((mz_idx & BLOCK_MASK) as u64) << K_BITS;
        let first = block_words.partition_point(|&w| u64::from(w) < base + u64::from(k0));
        let last =
            first + block_words[first..].partition_point(|&w| u64::from(w) < base + u64::from(k1));
        start + first..start + last
    }

    /// Calls `f(mz_idx, j)` for each word `j` of the bins `bins` whose spectrum is in `[k0, k1)`, in the order of the
    /// words. If the blocks of the bins hold few words, all are read; otherwise, per bin, one binary search finds the
    /// first word, from the end of the previous bin, and the words of the bin follow it.
    #[inline(always)]
    fn for_each_word(
        &self,
        bins: std::ops::Range<usize>,
        k0: u32,
        k1: u32,
        mut f: impl FnMut(usize, usize),
    ) {
        if bins.is_empty() || k0 >= k1 {
            return;
        }
        let (first_bin, last_bin) = (bins.start, bins.end - 1);
        let (first_block, last_block) = (first_bin >> BLOCK_BITS, last_bin >> BLOCK_BITS);
        let num_words =
            (self.block_starts[last_block + 1] - self.block_starts[first_block]) as usize;
        if num_words <= SHORT_RUN {
            // few words: read them all and keep those of the bins and spectra
            for j in
                self.block_starts[first_block] as usize..self.block_starts[last_block + 1] as usize
            {
                let word = self.peaks[j];
                let k = word & K_MASK;
                if k < k0 || k >= k1 {
                    continue;
                }
                // the block of word j: the words of a block are contiguous and the blocks ascend
                let mut block = first_block;
                while self.block_starts[block + 1] as usize <= j {
                    block += 1;
                }
                let mz_idx = (block << BLOCK_BITS) | (word >> K_BITS) as usize;
                if (first_bin..=last_bin).contains(&mz_idx) {
                    f(mz_idx, j);
                }
            }
            return;
        }
        let mut block = usize::MAX;
        let mut start = 0;
        let mut words: &[u32] = &[];
        let mut pos = 0;
        for mz_idx in bins {
            if mz_idx >> BLOCK_BITS != block {
                block = mz_idx >> BLOCK_BITS;
                start = self.block_starts[block] as usize;
                words = &self.peaks[start..self.block_starts[block + 1] as usize];
                pos = 0;
            }
            let base = ((mz_idx & BLOCK_MASK) as u64) << K_BITS;
            let (lower, upper) = (base + u64::from(k0), base + u64::from(k1));
            pos += words[pos..].partition_point(|&w| u64::from(w) < lower);
            while pos < words.len() && u64::from(words[pos]) < upper {
                f(mz_idx, start + pos);
                pos += 1;
            }
        }
    }

    /// The `mz_index` range of `mz ± mass_tolerance` (ppm).
    #[inline]
    fn mz_range(mz_index: &MZIndex, mass_tolerance: f32, mz: f32) -> std::ops::Range<usize> {
        let delta_mz = mz * mass_tolerance * PPM;
        mz_index.mz_range_indices(mz - delta_mz, mz + delta_mz)
    }

    /// Adds the intensity of the peaks within `mass_tolerance` (ppm) of `mz` in each cycle of
    /// `cycle_start_idx..cycle_stop_idx` to `dense_xic`, which has one element per cycle of that range.
    pub fn fill_xic_slice(
        &self,
        mz_index: &MZIndex,
        dense_xic: &mut ArrayViewMut1<f32>,
        cycle_start_idx: usize,
        cycle_stop_idx: usize,
        mass_tolerance: f32,
        mz: f32,
    ) {
        let (k0, k1) = self.spectrum_range(cycle_start_idx, cycle_stop_idx);
        let lut = &INTENSITY_OF_CODE;
        let cycles = &self.spectrum_cycle_idx;
        self.for_each_word(
            Self::mz_range(mz_index, mass_tolerance, mz),
            k0,
            k1,
            |_, j| {
                let k = self.peaks[j] & K_MASK;
                dense_xic[cycles[k as usize] as usize - cycle_start_idx] +=
                    lut[self.intensities[j] as usize];
            },
        );
    }

    /// Like `fill_xic_slice`, and the intensity-weighted mean m/z (of the `mz_index` bins) of the peaks of each
    /// cycle into `dense_mz`.
    #[allow(clippy::too_many_arguments)]
    pub fn fill_xic_and_mz_slice(
        &self,
        mz_index: &MZIndex,
        dense_xic: &mut ArrayViewMut1<f32>,
        dense_mz: &mut ArrayViewMut1<f32>,
        cycle_start_idx: usize,
        cycle_stop_idx: usize,
        mass_tolerance: f32,
        mz: f32,
    ) {
        let (k0, k1) = self.spectrum_range(cycle_start_idx, cycle_stop_idx);
        if k0 >= k1 {
            return;
        }
        let lut = &INTENSITY_OF_CODE;
        let cycles = &self.spectrum_cycle_idx;
        self.for_each_word(
            Self::mz_range(mz_index, mass_tolerance, mz),
            k0,
            k1,
            |mz_idx, j| {
                let k = self.peaks[j] & K_MASK;
                let relative_idx = cycles[k as usize] as usize - cycle_start_idx;
                let intensity = lut[self.intensities[j] as usize];
                dense_xic[relative_idx] += intensity;
                // the running mean m/z, over the peaks with intensity
                if intensity > 0.0 {
                    let previous = dense_xic[relative_idx] - intensity;
                    dense_mz[relative_idx] = if previous == 0.0 {
                        mz_index.mz[mz_idx]
                    } else {
                        (dense_mz[relative_idx] * previous + mz_index.mz[mz_idx] * intensity)
                            / dense_xic[relative_idx]
                    };
                }
            },
        );
    }

    /// For each cycle in `cycle_start_idx..cycle_stop_idx`, the m/z of the peak closest to `mz` within
    /// `mass_tolerance` (ppm), into `closest_mz`; 0 where the cycle has no peak. The m/z is that of the peak's
    /// `mz_index` bin.
    pub fn fill_closest_mz_slice(
        &self,
        mz_index: &MZIndex,
        closest_mz: &mut ArrayViewMut1<f32>,
        cycle_start_idx: usize,
        cycle_stop_idx: usize,
        mass_tolerance: f32,
        mz: f32,
    ) {
        let (k0, k1) = self.spectrum_range(cycle_start_idx, cycle_stop_idx);
        if k0 >= k1 {
            return;
        }
        let cycles = &self.spectrum_cycle_idx;
        self.for_each_word(
            Self::mz_range(mz_index, mass_tolerance, mz),
            k0,
            k1,
            |mz_idx, j| {
                let actual_mz = mz_index.mz[mz_idx];
                let current = &mut closest_mz
                    [cycles[(self.peaks[j] & K_MASK) as usize] as usize - cycle_start_idx];
                if self.intensities[j] > 0
                    && (*current == 0.0 || (actual_mz - mz).abs() < (*current - mz).abs())
                {
                    *current = actual_mz;
                }
            },
        );
    }

    /// The m/z index of the peak of `cycle_idx` closest to `mz` within `mass_tolerance` (ppm), or `None` without a
    /// peak.
    pub fn closest_peak_in_cycle(
        &self,
        mz_index: &MZIndex,
        cycle_idx: usize,
        mass_tolerance: f32,
        mz: f32,
    ) -> Option<usize> {
        let (k0, k1) = self.spectrum_range(cycle_idx, cycle_idx + 1);
        if k0 >= k1 {
            return None;
        }
        // the first of equally close bins, as the bins ascend
        let mut closest: Option<(usize, f32)> = None;
        self.for_each_word(
            Self::mz_range(mz_index, mass_tolerance, mz),
            k0,
            k1,
            |mz_idx, _| {
                let distance = (mz_index.mz[mz_idx] - mz).abs();
                if closest.is_none_or(|(_, best)| distance < best) {
                    closest = Some((mz_idx, distance));
                }
            },
        );
        closest.map(|(mz_idx, _)| mz_idx)
    }

    /// Summed intensity of all peaks per cycle, [num_cycles].
    pub fn cycle_intensity_sums(&self) -> Vec<f32> {
        let mut sums = vec![0.0; self.num_cycles];
        for (&word, &code) in self.peaks.iter().zip(&self.intensities) {
            let cycle = self.spectrum_cycle_idx[(word & K_MASK) as usize] as usize;
            if let Some(sum) = sums.get_mut(cycle) {
                *sum += decode_intensity(code);
            }
        }
        sums
    }

    /// The cycles and decoded intensities of the peaks of `mz_idx`, in the order of the store.
    pub fn get_slice_data(&self, mz_idx: usize) -> (Vec<u16>, Vec<f32>) {
        self.word_range(mz_idx, 0, K_MASK + 1)
            .map(|j| {
                let k = self.peaks[j] & K_MASK;
                (
                    self.spectrum_cycle_idx[k as usize],
                    decode_intensity(self.intensities[j]),
                )
            })
            .unzip()
    }

    /// Memory footprint of this observation in bytes.
    pub fn memory_footprint_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.peaks.len() * std::mem::size_of::<u32>()
            + self.intensities.len() * std::mem::size_of::<u16>()
            + self.block_starts.len() * std::mem::size_of::<u32>()
            + self.spectrum_cycle_idx.len() * std::mem::size_of::<u16>()
    }
}

impl crate::traits::QuadrupoleObservationTrait for PackedObservation {
    type ScanFilter = ();

    fn closest_peak_in_cycle(
        &self,
        mz_index: &MZIndex,
        _scan_filter: &(),
        cycle_idx: usize,
        mass_tolerance: f32,
        mz: f32,
    ) -> Option<usize> {
        self.closest_peak_in_cycle(mz_index, cycle_idx, mass_tolerance, mz)
    }

    fn fill_xic_slice(
        &self,
        mz_index: &MZIndex,
        _scan_filter: &(),
        dense_xic: &mut ArrayViewMut1<f32>,
        cycle_start_idx: usize,
        cycle_stop_idx: usize,
        mass_tolerance: f32,
        mz: f32,
    ) {
        self.fill_xic_slice(
            mz_index,
            dense_xic,
            cycle_start_idx,
            cycle_stop_idx,
            mass_tolerance,
            mz,
        )
    }

    fn fill_xic_and_mz_slice(
        &self,
        mz_index: &MZIndex,
        _scan_filter: &(),
        dense_xic: &mut ArrayViewMut1<f32>,
        dense_mz: &mut ArrayViewMut1<f32>,
        cycle_start_idx: usize,
        cycle_stop_idx: usize,
        mass_tolerance: f32,
        mz: f32,
    ) {
        self.fill_xic_and_mz_slice(
            mz_index,
            dense_xic,
            dense_mz,
            cycle_start_idx,
            cycle_stop_idx,
            mass_tolerance,
            mz,
        )
    }
}
