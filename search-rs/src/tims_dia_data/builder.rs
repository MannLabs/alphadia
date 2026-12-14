use rayon::prelude::*;
use timsrust::core::{Converter, FrameIons, FrameReaderError, TofIndex};
use timsrust::tdf::TdfFrameReader;
use timsrust::{MzConverter, TimsTofPath};

use super::layout::RunLayout;
use super::observation::{stored_intensity, TimsQuadrupoleObservation};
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

/// How the raw events of a run become peaks.
#[derive(Clone, Copy, Debug)]
pub struct ReadOptions {
    /// Read the MS1 frames; without, the MS1 observation has no peaks.
    pub read_ms1: bool,
}

/// Frames read at once; a larger chunk uses more memory.
const CHUNK_FRAMES: usize = 128;

/// The raw events of one frame: for every scan, its TOF indices in ascending order with their intensities.
pub(super) struct FrameEvents {
    pub scan_offsets: Vec<usize>,
    pub tof: Vec<u32>,
    pub intensity: Vec<u32>,
}

impl FrameEvents {
    fn read(reader: &TdfFrameReader, frame_index: usize) -> Result<Option<Self>, String> {
        let Some(ions) = read_frame_ions(reader, frame_index)? else {
            return Ok(None);
        };
        let scan_offsets = ions.scan_offsets().clone();
        let mut tof: Vec<u32> = ions.tof_indices().iter().map(|t| u32::from(*t)).collect();
        let mut intensity: Vec<u32> = ions.intensities().iter().map(|i| u32::from(*i)).collect();
        for scan in scan_offsets.windows(2) {
            let range = scan[0]..scan[1];
            if !tof[range.clone()].is_sorted() {
                let mut pairs: Vec<(u32, u32)> = tof[range.clone()]
                    .iter()
                    .copied()
                    .zip(intensity[range.clone()].iter().copied())
                    .collect();
                pairs.sort_unstable();
                for (k, (t, i)) in pairs.into_iter().enumerate() {
                    tof[range.start + k] = t;
                    intensity[range.start + k] = i;
                }
            }
        }
        Ok(Some(Self {
            scan_offsets,
            tof,
            intensity,
        }))
    }

    fn scan_count(&self) -> usize {
        self.scan_offsets.len() - 1
    }
}

/// The peaks of a run: one observation per window group, and the MS1 frames.
pub struct RunPeaks {
    pub ms2: Vec<TimsQuadrupoleObservation>,
    /// All MS1 frames in one observation, with the cycle of each frame as its cycle; no isolation windows.
    pub ms1: TimsQuadrupoleObservation,
}

/// Builds one observation per window group, then the MS1 observation, one at a time. Each observation reads its
/// frames twice, to count its peaks and then to place them, so building needs little more memory than the
/// finished observations.
pub fn build_observations(
    path: &TimsTofPath,
    reader: &TdfFrameReader,
    layout: &RunLayout,
    options: &ReadOptions,
) -> Result<RunPeaks, String> {
    let mz_converter = path.mz_converter().ok_or("no m/z converter")?;
    let mz_index = MZIndex::global();
    let binner = TofBinner::new(&mz_converter, mz_index);
    let num_scans = layout.scan_mobility.len();
    let read = |frame_index: usize| frame_peaks(reader, frame_index, &binner, num_scans);
    let ms2 = layout
        .scan_windows
        .iter()
        .enumerate()
        .map(|(group, scan_windows)| {
            let mut obs = TimsQuadrupoleObservation::new(scan_windows.clone());
            let frames: Vec<(usize, u16)> = layout
                .ms2_frames
                .iter()
                .filter(|f| f.group == group)
                .map(|f| (f.frame_index, f.cycle))
                .collect();
            fill_observation(&mut obs, &frames, mz_index.len(), read)?;
            Ok(obs)
        })
        .collect::<Result<Vec<_>, String>>()?;

    let mut ms1 = TimsQuadrupoleObservation::new(vec![None; num_scans]);
    let ms1_frames = if options.read_ms1 {
        layout
            .ms1_frames
            .iter()
            .enumerate()
            .map(|(cycle, &frame_index)| {
                u16::try_from(cycle)
                    .map(|cycle| (frame_index, cycle))
                    .map_err(|_| "runs with more than 65,536 cycles are not supported".to_string())
            })
            .collect::<Result<Vec<_>, String>>()?
    } else {
        Vec::new()
    };
    fill_observation(&mut ms1, &ms1_frames, mz_index.len(), read)?;
    Ok(RunPeaks { ms2, ms1 })
}

/// The peaks of frame `frame_index` on the m/z index. A frame with more scans than `num_scans`, the scan count
/// of the run's first frame with data, is an error rather than peaks silently left out.
fn frame_peaks(
    reader: &TdfFrameReader,
    frame_index: usize,
    binner: &TofBinner,
    num_scans: usize,
) -> Result<FramePeaks, String> {
    let Some(frame) = FrameEvents::read(reader, frame_index)? else {
        return Ok(Vec::new());
    };
    if frame.scan_count() > num_scans {
        return Err(format!(
            "frame {frame_index} has {} scans but the run's first frame with data has {num_scans}",
            frame.scan_count()
        ));
    }
    let mut peaks = Vec::with_capacity(frame.tof.len());
    for scan in 0..frame.scan_count() {
        for index in frame.scan_offsets[scan]..frame.scan_offsets[scan + 1] {
            let bin = binner.bin(frame.tof[index]);
            if bin != OUT_OF_RANGE {
                // TimsDIAData::read checks that every scan index fits in u16
                peaks.push((bin, scan as u16, frame.intensity[index] as f32));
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

/// Fills `obs` with the peaks of `frames`, (frame index, cycle) in order of cycle, sorted by (m/z bin, cycle,
/// scan). `read` gives the peaks of a frame; it is called twice per frame, to count and to place the peaks, and
/// must give the same peaks both times.
///
/// Each thread counts and places the peaks of its own range of m/z bins, while the next frames are read.
pub(super) fn fill_observation(
    obs: &mut TimsQuadrupoleObservation,
    frames: &[(usize, u16)],
    num_bins: usize,
    read: impl Fn(usize) -> Result<FramePeaks, String> + Sync,
) -> Result<(), String> {
    let read_chunk = |chunk: &[(usize, u16)]| {
        chunk
            .par_iter()
            .map(|&(frame_index, _)| read(frame_index))
            .collect::<Result<Vec<_>, String>>()
    };
    let chunks: Vec<&[(usize, u16)]> = frames.chunks(CHUNK_FRAMES).collect();

    let mut counts = vec![0u32; num_bins];
    let count_ranges = equal_bin_ranges(num_bins);
    for_each_read_chunk(&chunks, &read_chunk, |peaks, _| {
        split_by_ranges(&mut counts, &count_ranges)
            .into_par_iter()
            .zip(&count_ranges)
            .for_each(|(counts, range)| {
                for frame_peaks in peaks {
                    for &(bin, _, _) in peaks_in_bins(frame_peaks, range) {
                        counts[bin as usize - range.start] += 1;
                    }
                }
            });
    })?;
    let num_peaks: u64 = counts.iter().map(|&c| c as u64).sum();
    u32::try_from(num_peaks).map_err(|_| "more than 4e9 peaks in one observation")?;
    let mut slice_starts = vec![0u32; num_bins + 1];
    for bin in 0..num_bins {
        slice_starts[bin + 1] = slice_starts[bin] + counts[bin];
    }
    drop(counts);

    let num_peaks = num_peaks as usize;
    obs.cycle_indices = vec![0; num_peaks];
    obs.scan_indices = vec![0; num_peaks];
    obs.intensities = vec![0; num_peaks];
    let place_ranges = balanced_bin_ranges(&slice_starts);
    let peak_ranges: Vec<std::ops::Range<usize>> = place_ranges
        .iter()
        .map(|r| slice_starts[r.start] as usize..slice_starts[r.end] as usize)
        .collect();
    let mut next: Vec<u32> = slice_starts[..num_bins].to_vec();
    let mut overflow: Vec<Vec<(u32, f32)>> = vec![Vec::new(); place_ranges.len()];
    {
        let mut parts: Vec<PlaceTarget> = split_by_ranges(&mut next, &place_ranges)
            .into_iter()
            .zip(split_by_ranges(&mut obs.cycle_indices, &peak_ranges))
            .zip(split_by_ranges(&mut obs.scan_indices, &peak_ranges))
            .zip(split_by_ranges(&mut obs.intensities, &peak_ranges))
            .zip(overflow.iter_mut())
            .zip(place_ranges.iter().zip(&peak_ranges))
            .map(
                |(((((next, cycles), scans), intensities), overflow), (bins, peaks))| PlaceTarget {
                    bins: bins.clone(),
                    first_peak: peaks.start,
                    slice_starts: &slice_starts,
                    next,
                    cycles,
                    scans,
                    intensities,
                    overflow,
                },
            )
            .collect();
        for_each_read_chunk(&chunks, &read_chunk, |peaks, chunk| {
            parts
                .par_iter_mut()
                .try_for_each(|part| part.place(peaks, chunk))
        })
        .and_then(|results| results.into_iter().collect::<Result<(), String>>())?;
    }
    obs.overflow = overflow.concat();
    obs.overflow.sort_unstable_by_key(|&(peak, _)| peak);
    obs.slice_starts = slice_starts;
    check_peak_order(&obs.slice_starts, &obs.cycle_indices, &obs.scan_indices)
}

/// Number of m/z bin ranges that threads count and place in parallel.
const BIN_RANGES: usize = 256;

/// Calls `process` on the peaks of every chunk in order, and reads the next chunk while it runs.
fn for_each_read_chunk<'a, R, T>(
    chunks: &[&'a [(usize, u16)]],
    read_chunk: &R,
    mut process: impl FnMut(&[FramePeaks], &'a [(usize, u16)]) -> T + Send,
) -> Result<Vec<T>, String>
where
    R: Fn(&[(usize, u16)]) -> Result<Vec<FramePeaks>, String> + Sync,
    T: Send,
{
    let mut results = Vec::with_capacity(chunks.len());
    let Some(first) = chunks.first() else {
        return Ok(results);
    };
    let mut current = read_chunk(first)?;
    for (i, chunk) in chunks.iter().enumerate() {
        let (result, next) = rayon::join(
            || process(&current, chunk),
            || chunks.get(i + 1).map(|next| read_chunk(next)).transpose(),
        );
        results.push(result);
        match next? {
            Some(next) => current = next,
            None => break,
        }
    }
    Ok(results)
}

/// Where one thread places the peaks of its m/z bins: the next position of each bin and the peak columns of the
/// bins, which start at peak `first_peak`. `slice_starts` are the first peaks of all bins.
struct PlaceTarget<'a> {
    bins: std::ops::Range<usize>,
    first_peak: usize,
    slice_starts: &'a [u32],
    next: &'a mut [u32],
    cycles: &'a mut [u16],
    scans: &'a mut [u16],
    intensities: &'a mut [u16],
    overflow: &'a mut Vec<(u32, f32)>,
}

impl PlaceTarget<'_> {
    fn place(&mut self, peaks: &[FramePeaks], chunk: &[(usize, u16)]) -> Result<(), String> {
        for (frame_peaks, &(_, cycle)) in peaks.iter().zip(chunk) {
            for &(bin, scan, intensity) in peaks_in_bins(frame_peaks, &self.bins) {
                let position = &mut self.next[bin as usize - self.bins.start];
                let peak = *position as usize;
                if peak >= self.slice_starts[bin as usize + 1] as usize {
                    return Err("a frame gave more peaks when read again".into());
                }
                let i = peak - self.first_peak;
                self.cycles[i] = cycle;
                self.scans[i] = scan;
                self.intensities[i] = stored_intensity(peak, intensity, self.overflow);
                *position += 1;
            }
        }
        Ok(())
    }
}

/// The peaks of a frame, sorted by bin, whose m/z bin is in `bins`.
fn peaks_in_bins<'p>(
    peaks: &'p [(u32, u16, f32)],
    bins: &std::ops::Range<usize>,
) -> &'p [(u32, u16, f32)] {
    let start = peaks.partition_point(|p| (p.0 as usize) < bins.start);
    let stop = peaks.partition_point(|p| (p.0 as usize) < bins.end);
    &peaks[start..stop]
}

/// `BIN_RANGES` ranges of about the same number of bins over `num_bins` bins.
fn equal_bin_ranges(num_bins: usize) -> Vec<std::ops::Range<usize>> {
    let size = num_bins.div_ceil(BIN_RANGES).max(1);
    (0..num_bins)
        .step_by(size)
        .map(|start| start..(start + size).min(num_bins))
        .collect()
}

/// About `BIN_RANGES` ranges of bins with about the same number of peaks each, from the bin starts `slice_starts`.
fn balanced_bin_ranges(slice_starts: &[u32]) -> Vec<std::ops::Range<usize>> {
    let num_bins = slice_starts.len() - 1;
    let num_peaks = slice_starts[num_bins] as usize;
    let per_range = num_peaks.div_ceil(BIN_RANGES).max(1);
    let mut ranges = Vec::with_capacity(BIN_RANGES);
    let mut start = 0;
    while start < num_bins {
        let target = slice_starts[start] as usize + per_range;
        let stop = slice_starts
            .partition_point(|&s| (s as usize) < target)
            .clamp(start + 1, num_bins);
        ranges.push(start..stop);
        start = stop;
    }
    ranges
}

/// Disjoint mutable parts of `values`, one per range of `ranges`, which must be ascending and adjacent.
fn split_by_ranges<'v, V>(
    values: &'v mut [V],
    ranges: &[std::ops::Range<usize>],
) -> Vec<&'v mut [V]> {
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

/// Fails unless the peaks of every m/z bin are in strict order of (cycle, scan); two frames of one cycle on the
/// same (m/z bin, scan) break it, as an observation has one frame per cycle.
fn check_peak_order(
    slice_starts: &[u32],
    cycle_indices: &[u16],
    scan_indices: &[u16],
) -> Result<(), String> {
    let out_of_order = slice_starts.par_windows(2).any(|w| {
        let (start, stop) = (w[0] as usize, w[1] as usize);
        (start + 1..stop).any(|i| {
            (cycle_indices[i], scan_indices[i]) <= (cycle_indices[i - 1], scan_indices[i - 1])
        })
    });
    if out_of_order {
        return Err("the frames of an observation are not one per cycle in order of cycle".into());
    }
    Ok(())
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
