//! Detection of the DIA cycle from the isolation windows of the MS2 spectra of a whole run.
//!
//! The pattern is the shortest sequence of windows that repeats exactly. The regular region is the part of the run
//! where the pattern repeats without a break. All other MS2 spectra are padding. A cycle is one sweep across the m/z
//! range, and a pattern holds one or more cycles.
//!
//! 1. Find the pattern in the middle of the run and extend it to the regular region.
//! 2. Make sure that the padding does not repeat. A repeat means that the method changes over the run.
//! 3. Split the pattern into cycles that each cover the m/z range. An incomplete cycle at the start is padding.

#[cfg(test)]
mod tests;

/// The DIA cycle of a run, see `detect_dia_cycle`.
#[derive(Debug, Clone, PartialEq)]
pub struct DiaCycle {
    /// cycle index of each MS2 spectrum, None for padding, [num_ms2]
    pub cycle_idx: Vec<Option<u32>>,
    /// number of MS2 spectra in one pattern
    pub pattern_len: usize,
    /// number of cycles in one pattern
    pub cycles_per_pattern: usize,
    /// first MS2 spectrum of the regular region, the first spectrum of cycle 0
    pub start: usize,
    /// end (exclusive) of the regular region
    pub stop: usize,
}

impl DiaCycle {
    /// Number of cycles of the run.
    pub fn num_cycles(&self) -> usize {
        self.cycle_idx
            .iter()
            .flatten()
            .last()
            .map_or(0, |&cycle| cycle as usize + 1)
    }
}

/// Detects the DIA cycle from the isolation window `[lower, upper)` of each MS2 spectrum of a run, in acquisition
/// order.
///
/// Returns `Err` with the failed step of the module documentation if the run has no single regular region.
pub fn detect_dia_cycle(
    isolation_lower: &[f32],
    isolation_upper: &[f32],
) -> Result<DiaCycle, String> {
    if isolation_lower.len() != isolation_upper.len() {
        return Err(format!(
            "isolation_lower and isolation_upper must have one length, got {} and {}",
            isolation_lower.len(),
            isolation_upper.len()
        ));
    }
    let signature: Vec<u64> = isolation_lower
        .iter()
        .zip(isolation_upper)
        .map(|(&lower, &upper)| (u64::from(lower.to_bits()) << 32) | u64::from(upper.to_bits()))
        .collect();
    let centre: Vec<f32> = isolation_lower
        .iter()
        .zip(isolation_upper)
        .map(|(&lower, &upper)| 0.5 * (lower + upper))
        .collect();

    let (pattern_len, region_start, stop) = pattern_and_region(&signature)?;
    check_padding(&signature, region_start, stop, pattern_len)?;

    let pattern = &centre[region_start..region_start + pattern_len];
    let starts = cycle_starts(pattern);
    let first_start = starts.first().copied().unwrap_or(0);
    let start = region_start + first_start;
    let mut offsets: Vec<usize> = starts
        .iter()
        .map(|&s| (s + pattern_len - first_start) % pattern_len)
        .collect();
    offsets.sort_unstable();
    if offsets.is_empty() {
        offsets.push(0);
    }
    let offsets = merge_partial_sweeps(
        &isolation_lower[start..start + pattern_len],
        &isolation_upper[start..start + pattern_len],
        &offsets,
    );
    let cycles_per_pattern = offsets.len();
    let mut cycle_of_offset = vec![0u32; pattern_len];
    let mut cycle = 0u32;
    for (offset, slot) in cycle_of_offset.iter_mut().enumerate() {
        if offsets.get(cycle as usize + 1) == Some(&offset) {
            cycle += 1;
        }
        *slot = cycle;
    }

    let mut cycle_idx = vec![None; signature.len()];
    for (q, slot) in cycle_idx[start..stop].iter_mut().enumerate() {
        let pattern_idx = q / pattern_len;
        let cycle = pattern_idx * cycles_per_pattern + cycle_of_offset[q % pattern_len] as usize;
        *slot = Some(u32::try_from(cycle).map_err(|_| format!("{cycle} cycles do not fit u32"))?);
    }

    Ok(DiaCycle {
        cycle_idx,
        pattern_len,
        cycles_per_pattern,
        start,
        stop,
    })
}

/// Step 1: the pattern length and the regular region `[start, stop)`.
fn pattern_and_region(signature: &[u64]) -> Result<(usize, usize, usize), String> {
    let n = signature.len();
    let middle = n / 2;
    for lag in 1..=n / 4 {
        let block = &signature[middle..middle + lag];
        if block != &signature[middle + lag..middle + 2 * lag] || is_constant(block) {
            continue;
        }
        let mut stop = middle + 2 * lag;
        while stop < n && signature[stop] == signature[stop - lag] {
            stop += 1;
        }
        let mut first_match = middle + lag;
        while first_match > lag && signature[first_match - 1] == signature[first_match - 1 - lag] {
            first_match -= 1;
        }
        let start = first_match - lag;
        if repeat_lag(&signature[..start], lag) || repeat_lag(&signature[stop..], lag) {
            // A repeat outside the region means that an interruption splits the run.
            continue;
        }
        return Ok((lag, start, stop));
    }
    Err(format!(
        "DIA cycle detection, step 1: no lag up to {} repeats in a single regular region of the {n} MS2 spectra",
        n / 4
    ))
}

/// Step 2: returns `Err` if the padding outside `[start, stop)` repeats with a lag of at most `max_lag`.
fn check_padding(
    signature: &[u64],
    start: usize,
    stop: usize,
    max_lag: usize,
) -> Result<(), String> {
    for (name, padding) in [
        ("before", &signature[..start]),
        ("after", &signature[stop..]),
    ] {
        if let Some(lag) = (1..=max_lag).find(|&lag| repeat_lag(padding, lag)) {
            return Err(format!(
                "DIA cycle detection, step 2: the {} MS2 spectra {name} the regular region (pattern length \
                 {max_lag}) repeat with lag {lag}; the acquisition method seems to change over the run",
                padding.len()
            ));
        }
    }
    Ok(())
}

/// Whether `s` holds a sequence of `lag` values that repeats directly after itself. A constant sequence does not count.
fn repeat_lag(s: &[u64], lag: usize) -> bool {
    if s.len() < 2 * lag {
        return false;
    }
    let mut run = 0;
    let mut last_change = 0;
    for i in 1..s.len() {
        if s[i] != s[i - 1] {
            last_change = i;
        }
        if i < lag {
            continue;
        }
        if s[i] == s[i - lag] {
            run += 1;
            if run >= lag && last_change > i + 1 - lag {
                return true;
            }
        } else {
            run = 0;
        }
    }
    false
}

fn is_constant(s: &[u64]) -> bool {
    s.iter().all(|&x| x == s[0])
}

/// Step 3: the ascending offsets in the cyclic pattern of window centres `t` where a sweep starts.
///
/// A sweep starts where the centre falls and stays low. A single window above its neighbours, for example a priority
/// window, does not start a sweep. Of two adjacent starts, only the later one counts.
fn cycle_starts(t: &[f32]) -> Vec<usize> {
    let len = t.len();
    let at = |p: usize, back: usize| t[(p + len - back) % len];
    let is_start: Vec<bool> = (0..len)
        .map(|p| {
            let prev = at(p, 1);
            t[p] < prev && t[(p + 1) % len] < prev && t[p] < at(p, 2)
        })
        .collect();
    (0..len)
        .filter(|&p| is_start[p] && !is_start[(p + 1) % len])
        .collect()
}

/// Share of the m/z range of the pattern that the windows of a cycle must cover.
const MIN_CYCLE_COVERAGE: f64 = 0.9;

/// Merges consecutive sweeps until each cycle covers `MIN_CYCLE_COVERAGE` of the m/z range of the pattern. Some methods
/// measure the range in several partial sweeps, for example as two interleaved half-sweeps.
///
/// `lower` and `upper` are the windows of one pattern. `starts` are the ascending sweep starts, and the first one is 0.
/// Returns the cycle starts in the same form.
fn merge_partial_sweeps(lower: &[f32], upper: &[f32], starts: &[usize]) -> Vec<usize> {
    let all: Vec<(f32, f32)> = lower.iter().copied().zip(upper.iter().copied()).collect();
    let total = covered_length(&all);
    let mut cycle_starts = vec![0];
    let mut cycle_windows: Vec<(f32, f32)> = Vec::new();
    for (i, &sweep_start) in starts.iter().enumerate() {
        let sweep_stop = starts.get(i + 1).copied().unwrap_or(all.len());
        cycle_windows.extend_from_slice(&all[sweep_start..sweep_stop]);
        if covered_length(&cycle_windows) >= MIN_CYCLE_COVERAGE * total {
            cycle_windows.clear();
            if sweep_stop < all.len() {
                cycle_starts.push(sweep_stop);
            }
        }
    }
    if !cycle_windows.is_empty() && cycle_starts.len() > 1 {
        cycle_starts.pop();
    }
    cycle_starts
}

/// The length of the m/z range that the windows `[lower, upper)` cover together.
fn covered_length(windows: &[(f32, f32)]) -> f64 {
    let mut sorted: Vec<(f64, f64)> = windows
        .iter()
        .map(|&(lower, upper)| (f64::from(lower), f64::from(upper)))
        .collect();
    sorted.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut length = 0.0;
    let mut end = f64::NEG_INFINITY;
    for (lower, upper) in sorted {
        let from = lower.max(end);
        if upper > from {
            length += upper - from;
        }
        end = end.max(upper);
    }
    length
}
