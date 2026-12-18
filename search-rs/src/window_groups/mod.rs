//! One rule for "which isolation window is this precursor in", shared by the window-share features and fragment
//! competition.
//!
//! A precursor's **window group** is the set of quadrupole observations with an isolation window `[lower, upper)`
//! that contains its m/z. These are the quadrupole observations its XICs are read from. Every m/z has exactly one group. Without overlap, a group is
//! one isolation window; an overlap is a group of its own, and a nested window splits its outer window into three
//! ranges, of which the outer two share one group:
//!
//! ```text
//!   overlap   0: [400, 425)  1: [424, 450)      nested   0: [400, 450)  1: [420, 430)
//!   m/z →     400     424  425      450                   400   420   430   450
//!   group      │  {0}  │{0,1}│  {1}  │                     │ {0} │{0,1}│ {0} │
//! ```

use std::collections::HashMap;

use crate::traits::QuadrupoleObservationTrait;

/// The window group of an m/z outside all isolation windows (and of NaN).
pub const NO_WINDOW_GROUP: u32 = 0;

#[cfg(test)]
mod tests;

pub struct WindowGroups {
    /// the distinct window limits, ascending
    limits: Vec<f32>,
    /// window group of each range between two neighbouring limits, and of the two ranges outside them
    range_groups: Vec<u32>,
}

impl WindowGroups {
    /// `windows[i]` is the isolation window of quadrupole observation `i`. A window with `lower >= upper` or a NaN
    /// limit (an MS1 scan) contains nothing.
    pub fn new(windows: &[[f32; 2]]) -> Self {
        Self::of_owned_windows(windows.iter().copied().enumerate())
    }

    /// The window groups of the isolation windows of `observations`. An observation can have more than one window.
    pub fn of_observations<O: QuadrupoleObservationTrait>(observations: &[O]) -> Self {
        Self::of_owned_windows(
            observations
                .iter()
                .enumerate()
                .flat_map(|(idx, observation)| {
                    observation
                        .isolation_windows()
                        .into_iter()
                        .map(move |window| (idx, window))
                }),
        )
    }

    /// The window groups of `(observation, isolation window)` pairs.
    fn of_owned_windows(windows: impl Iterator<Item = (usize, [f32; 2])>) -> Self {
        let windows: Vec<(usize, [f32; 2])> = windows
            .filter(|(_, [lower, upper])| lower < upper)
            .collect();
        let mut limits: Vec<f32> = windows.iter().flat_map(|(_, window)| *window).collect();
        limits.sort_by(f32::total_cmp);
        limits.dedup();

        // the same set of windows is the same group; the empty set (outside all windows) is group 0
        let mut group_ids = HashMap::from([(Vec::new(), NO_WINDOW_GROUP)]);
        let range_groups = (0..=limits.len())
            .map(|range| {
                let mut members: Vec<usize> = match (range.checked_sub(1), limits.get(range)) {
                    (Some(start), Some(&stop)) => windows
                        .iter()
                        .filter(|(_, [lower, upper])| *lower <= limits[start] && stop <= *upper)
                        .map(|&(idx, _)| idx)
                        .collect(),
                    _ => Vec::new(),
                };
                members.dedup();
                let next_id = group_ids.len() as u32;
                *group_ids.entry(members).or_insert(next_id)
            })
            .collect();

        Self {
            limits,
            range_groups,
        }
    }

    /// The window group of `mz`; NO_WINDOW_GROUP outside all windows and for NaN.
    pub fn group_of(&self, mz: f32) -> u32 {
        self.range_groups[self.limits.partition_point(|&limit| limit <= mz)]
    }
}
