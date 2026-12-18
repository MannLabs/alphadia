use std::ops::Range;

use rayon::prelude::*;
use timsrust::core::{Converter, FrameIons, FrameReaderError, TofIndex};
use timsrust::tdf::TdfFrameReader;
use timsrust::{MzConverter, TimsTofPath};

use super::layout::RunLayout;
use super::observation::TimsQuadrupoleObservation;
use crate::mz_index::{MZIndex, MZ_END, MZ_START};

/// TOF indices below this are binned through a lookup table, the rest one by one.
const TOF_TABLE_LEN: u32 = 1 << 19;
const OUT_OF_RANGE: u32 = u32::MAX;
const EMPTY_FRAME: &str = "No binary data";

/// Maps a TOF index to its closest bin on the global m/z index.
struct TofBinner<'a> {
    mz_converter: &'a MzConverter,
    mz_index: &'a MZIndex,
    table: Vec<u32>,
}

impl<'a> TofBinner<'a> {
    fn new(mz_converter: &'a MzConverter, mz_index: &'a MZIndex) -> Self {
        let mut binner = Self {
            mz_converter,
            mz_index,
            table: Vec::new(),
        };
        binner.table = (0..TOF_TABLE_LEN)
            .into_par_iter()
            .map(|tof| binner.convert(tof))
            .collect();
        binner
    }

    fn convert(&self, tof: u32) -> u32 {
        let Ok(tof) = TofIndex::try_from(tof) else {
            return OUT_OF_RANGE;
        };
        let mz = f64::from(self.mz_converter.convert(tof)) as f32;
        if !(MZ_START..=MZ_END).contains(&mz) {
            return OUT_OF_RANGE;
        }
        self.mz_index.find_closest_index(mz) as u32
    }

    fn bin(&self, tof: u32) -> u32 {
        match self.table.get(tof as usize) {
            Some(bin) => *bin,
            None => self.convert(tof),
        }
    }
}

/// The peaks of one frame: (m/z bin, scan, intensity), sorted by (m/z bin, scan), with the raw events on the same
/// (m/z bin, scan) summed.
pub(super) type FramePeaks = Vec<(u32, u16, f32)>;

/// Frames read at once; a larger chunk uses more memory.
const CHUNK_FRAMES: usize = 128;
/// Number of m/z bin ranges that threads count and place in parallel.
const BIN_RANGES: usize = 256;

/// Builds one observation per window group, then the observation of the MS1 frames, one at a time.
pub fn build_observations(
    path: &TimsTofPath,
    reader: &TdfFrameReader,
    layout: &RunLayout,
) -> Result<(Vec<TimsQuadrupoleObservation>, TimsQuadrupoleObservation), String> {
    let mz_converter = path.mz_converter().ok_or("no m/z converter")?;
    let mz_index = MZIndex::global();
    let binner = TofBinner::new(&mz_converter, mz_index);
    let num_scans = layout.scan_mobility.len();
    let read = |frame_index: usize| frame_peaks(reader, frame_index, &binner, num_scans);
    let build = |scan_windows: Vec<Option<[f32; 2]>>, frames: &[usize]| {
        let mut obs = TimsQuadrupoleObservation::new(scan_windows);
        fill_observation(&mut obs, frames, mz_index.len(), read)?;
        Ok::<_, String>(obs)
    };
    let ms2 = layout
        .scan_windows
        .iter()
        .enumerate()
        .map(|(group, scan_windows)| {
            // assign_cycles checks that every cycle but the last has each group once, so the i-th frame of a
            // group is its frame of cycle i
            let frames: Vec<usize> = layout
                .ms2_frames
                .iter()
                .filter(|f| f.group == group)
                .map(|f| f.frame_index)
                .collect();
            build(scan_windows.clone(), &frames)
        })
        .collect::<Result<Vec<_>, String>>()?;
    let ms1 = build(vec![None; num_scans], &layout.ms1_frames)?;
    Ok((ms2, ms1))
}

/// The peaks of frame `frame_index` on the m/z index. A frame with more scans than `num_scans`, the scan count
/// of the run's first frame with data, is an error rather than peaks silently left out.
fn frame_peaks(
    reader: &TdfFrameReader,
    frame_index: usize,
    binner: &TofBinner,
    num_scans: usize,
) -> Result<FramePeaks, String> {
    let Some(ions) = read_frame_ions(reader, frame_index)? else {
        return Ok(Vec::new());
    };
    if ions.scan_count() > num_scans {
        return Err(format!(
            "frame {frame_index} has {} scans but the run's first frame with data has {num_scans}",
            ions.scan_count()
        ));
    }
    let mut peaks = Vec::with_capacity(ions.tof_indices().len());
    for scan in 0..ions.scan_count() {
        for (tof, intensity) in ions.read_scan(scan) {
            let bin = binner.bin(u32::from(tof));
            if bin != OUT_OF_RANGE {
                // TimsDIAData::read checks that every scan index fits in u16
                peaks.push((bin, scan as u16, u32::from(intensity) as f32));
            }
        }
    }
    sum_same_bin_and_scan(&mut peaks);
    Ok(peaks)
}

/// Sorts the peaks of one frame by (m/z bin, scan) and sums the peaks on the same (m/z bin, scan).
pub(super) fn sum_same_bin_and_scan(peaks: &mut FramePeaks) {
    // the intensity in the key keeps the order, and so the f32 sums, reproducible
    peaks.sort_unstable_by_key(|p| (p.0, p.1, p.2.to_bits()));
    peaks.dedup_by(|peak, kept| {
        let same = (peak.0, peak.1) == (kept.0, kept.1);
        if same {
            kept.2 += peak.2;
        }
        same
    });
}

/// Fills `obs` with the peaks of `frames`, where frame `i` is cycle `i`, sorted by (m/z bin, cycle, scan).
///
/// A counting sort: the first read of the frames counts the peaks of each bin, the second places each peak in its
/// slot. Building so needs little more memory than the finished observation. `read` gives the peaks of a frame and
/// must give the same peaks both times. Threads count and place separate ranges of bins.
pub(super) fn fill_observation(
    obs: &mut TimsQuadrupoleObservation,
    frames: &[usize],
    num_bins: usize,
    read: impl Fn(usize) -> Result<FramePeaks, String> + Sync,
) -> Result<(), String> {
    let bin_ranges = bin_ranges(num_bins);

    // the count of bin b goes to slice_starts[b + 1], which the running sum below turns into the end of bin b
    let mut slice_starts = vec![0u32; num_bins + 1];
    for_each_chunk(frames, &read, |peaks, _| {
        split_by_ranges(&mut slice_starts[1..], &bin_ranges)
            .into_par_iter()
            .zip(&bin_ranges)
            .for_each(|(counts, bins)| {
                for frame in peaks {
                    for &(bin, _, _) in peaks_in_bins(frame, bins) {
                        counts[bin as usize - bins.start] += 1;
                    }
                }
            });
        Ok(())
    })?;
    for bin in 0..num_bins {
        slice_starts[bin + 1] = slice_starts[bin]
            .checked_add(slice_starts[bin + 1])
            .ok_or("more than 4e9 peaks in one observation")?;
    }

    let num_peaks = slice_starts[num_bins] as usize;
    obs.cycle_indices = vec![0; num_peaks];
    obs.scan_indices = vec![0; num_peaks];
    obs.intensities = vec![0.0; num_peaks];
    let mut next = slice_starts[..num_bins].to_vec();
    {
        let peak_ranges: Vec<Range<usize>> = bin_ranges
            .iter()
            .map(|bins| slice_starts[bins.start] as usize..slice_starts[bins.end] as usize)
            .collect();
        let mut parts: Vec<BinRange> = split_by_ranges(&mut next, &bin_ranges)
            .into_iter()
            .zip(split_by_ranges(&mut obs.cycle_indices, &peak_ranges))
            .zip(split_by_ranges(&mut obs.scan_indices, &peak_ranges))
            .zip(split_by_ranges(&mut obs.intensities, &peak_ranges))
            .zip(bin_ranges.iter().zip(&peak_ranges))
            .map(
                |((((next, cycles), scans), intensities), (bins, peaks))| BinRange {
                    bins: bins.clone(),
                    first_peak: peaks.start,
                    ends: &slice_starts[bins.start + 1..bins.end + 1],
                    next,
                    cycles,
                    scans,
                    intensities,
                },
            )
            .collect();
        for_each_chunk(frames, &read, |peaks, first_cycle| {
            parts
                .par_iter_mut()
                .try_for_each(|part| part.place(peaks, first_cycle))
        })?;
    }
    if next[..] != slice_starts[1..] {
        return Err(REREAD_DIFFERS.into());
    }
    obs.slice_starts = slice_starts;
    Ok(())
}

const REREAD_DIFFERS: &str = "a frame gave other peaks when read again";

/// Calls `process` with the peaks of every chunk of `frames`, in order, and the position of its first frame.
fn for_each_chunk(
    frames: &[usize],
    read: &(impl Fn(usize) -> Result<FramePeaks, String> + Sync),
    mut process: impl FnMut(&[FramePeaks], usize) -> Result<(), String>,
) -> Result<(), String> {
    for (chunk_idx, chunk) in frames.chunks(CHUNK_FRAMES).enumerate() {
        let peaks = chunk
            .par_iter()
            .map(|&frame_index| read(frame_index))
            .collect::<Result<Vec<_>, String>>()?;
        process(&peaks, chunk_idx * CHUNK_FRAMES)?;
    }
    Ok(())
}

/// One thread's share of the place pass: the bins `bins`, the end and next free peak of each, and the columns of
/// their peaks, which start at peak `first_peak`.
struct BinRange<'a> {
    bins: Range<usize>,
    first_peak: usize,
    ends: &'a [u32],
    next: &'a mut [u32],
    cycles: &'a mut [u16],
    scans: &'a mut [u16],
    intensities: &'a mut [f32],
}

impl BinRange<'_> {
    fn place(&mut self, peaks: &[FramePeaks], first_cycle: usize) -> Result<(), String> {
        for (k, frame) in peaks.iter().enumerate() {
            // assign_cycles checks that the cycles fit in u16
            let cycle = (first_cycle + k) as u16;
            for &(bin, scan, intensity) in peaks_in_bins(frame, &self.bins) {
                let b = bin as usize - self.bins.start;
                let peak = self.next[b];
                if peak >= self.ends[b] {
                    return Err(REREAD_DIFFERS.into());
                }
                let i = peak as usize - self.first_peak;
                self.cycles[i] = cycle;
                self.scans[i] = scan;
                self.intensities[i] = intensity;
                self.next[b] += 1;
            }
        }
        Ok(())
    }
}

/// The peaks of a frame, sorted by bin, whose m/z bin is in `bins`.
fn peaks_in_bins<'p>(peaks: &'p [(u32, u16, f32)], bins: &Range<usize>) -> &'p [(u32, u16, f32)] {
    let start = peaks.partition_point(|p| (p.0 as usize) < bins.start);
    let stop = peaks.partition_point(|p| (p.0 as usize) < bins.end);
    &peaks[start..stop]
}

/// `BIN_RANGES` adjacent ranges of about the same number of bins over `num_bins` bins.
fn bin_ranges(num_bins: usize) -> Vec<Range<usize>> {
    let size = num_bins.div_ceil(BIN_RANGES).max(1);
    (0..num_bins)
        .step_by(size)
        .map(|start| start..(start + size).min(num_bins))
        .collect()
}

/// Disjoint mutable parts of `values`, one per range of `ranges`, which must be ascending and adjacent.
fn split_by_ranges<'v, V>(values: &'v mut [V], ranges: &[Range<usize>]) -> Vec<&'v mut [V]> {
    let mut parts = Vec::with_capacity(ranges.len());
    let mut rest = values;
    let mut offset = 0;
    for range in ranges {
        let (_, tail) = rest.split_at_mut(range.start - offset);
        let (part, tail) = tail.split_at_mut(range.len());
        parts.push(part);
        rest = tail;
        offset = range.end;
    }
    parts
}

pub(super) fn read_frame_ions(
    reader: &TdfFrameReader,
    index: usize,
) -> Result<Option<FrameIons>, String> {
    empty_frame_as_none(reader.get_ions(index))
}

pub(super) fn empty_frame_as_none(
    ions: Result<FrameIons, FrameReaderError>,
) -> Result<Option<FrameIons>, String> {
    match ions {
        Ok(ions) => Ok(Some(ions)),
        Err(e) if e == FrameReaderError::new(EMPTY_FRAME) => Ok(None),
        Err(e) => Err(e.to_string()),
    }
}

pub(super) fn first_scan_count(reader: &TdfFrameReader) -> Result<usize, String> {
    let mut indices: Vec<usize> = reader.iter_indices().collect();
    indices.sort_unstable();
    for index in indices {
        if let Some(ions) = read_frame_ions(reader, index)? {
            return Ok(ions.scan_count());
        }
    }
    Err("no frame has data".into())
}
