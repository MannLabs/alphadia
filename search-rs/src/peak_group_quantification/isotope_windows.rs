//! Quantification of a candidate, with each fragment row summed over isolation windows (see `crate::isolation`).

use numpy::ndarray::{Array2, Axis};

use super::QuantificationParameters;
use crate::candidate::Candidate;
use crate::isolation::{IsolatedPrecursor, SignalRow, OWN_WINDOW};
use crate::isotope::{isotope_mz, IsotopeOffset, MONOISOTOPIC, MPLUS1};
use crate::peak_group_scoring::utils::{
    correlation_axis_0, filter_non_zero, median_axis_0, normalize_profiles,
};
use crate::precursor::Precursor;
use crate::precursor_quantified::PrecursorQuantified;
use crate::traits::DIADataTrait;
use crate::utils::calculate_fragment_mz_and_errors;

/// Smallest expected signal of a window in the sum of a fragment row, relative to the M0 fragment signal of the fully
/// isolated precursor. A fragment row leaves out all windows below this limit.
///
/// A window without the precursor still holds interference of about 2 % of that signal. Below this limit, a window
/// adds more interference than useful signal. This compresses fold changes.
const MIN_EXPECTED_SIGNAL: f64 = 0.2;

/// Quantify one candidate with each fragment row summed over isolation windows. The rows are the M0 and M+1 rows of
/// `quantify_precursor`.
///
/// The XIC of a row is the sum over the windows with an expected signal of at least `MIN_EXPECTED_SIGNAL`. The
/// library intensity of a row is the fragment intensity times the summed expected signal, so the library pattern
/// still predicts every row. Each row correlates with the median profile of the M0 rows.
pub(super) fn quantify<T: DIADataTrait>(
    params: &QuantificationParameters,
    dia_data: &T,
    precursor: &Precursor,
    isotope_eligible: &[bool],
    isolation: &IsolatedPrecursor<T>,
    candidate: &Candidate,
) -> Option<PrecursorQuantified> {
    let (cycle_start, cycle_stop, cycle_center) = (
        candidate.cycle_start,
        candidate.cycle_stop,
        candidate.cycle_center,
    );
    if cycle_stop == cycle_start || cycle_center < cycle_start || cycle_center >= cycle_stop {
        return None;
    }
    let window_rows =
        isolation.signal_rows(precursor, isotope_eligible, MPLUS1, MIN_EXPECTED_SIGNAL);
    let (window_xic, window_mz) = isolation.extract(
        dia_data,
        precursor,
        &window_rows,
        cycle_start,
        cycle_stop,
        params.tolerance_ppm,
    );
    let (rows, xic, mz) = sum_over_windows(&window_rows, &window_xic, &window_mz);

    let row_mz: Vec<f32> = rows.iter().map(|row| row.mz(precursor)).collect();
    let (mz_observed, mass_error) = calculate_fragment_mz_and_errors(&mz, &xic, &row_mz);
    let normalized = normalize_profiles(&xic, 1);
    let monoisotopic: Vec<usize> = (0..rows.len())
        .filter(|&r| rows[r].isotope == MONOISOTOPIC)
        .collect();
    let median_profile =
        median_axis_0(&filter_non_zero(&normalized.select(Axis(0), &monoisotopic)));
    let correlation = correlation_axis_0(&median_profile, &normalized);
    let intensity = xic.sum_axis(Axis(1));

    let of_fragment =
        |values: &[u8]| -> Vec<u8> { rows.iter().map(|row| values[row.fragment]).collect() };
    PrecursorQuantified {
        precursor_idx: precursor.precursor_idx,
        mz_library: precursor.mz_library,
        mz: precursor.mz,
        rt_library: precursor.rt_library,
        rt: precursor.rt,
        naa: precursor.naa,
        rank: candidate.rank,
        rt_observed: dia_data.rt_index().rt[cycle_center],
        score: candidate.score,
        cycle_start,
        cycle_center,
        cycle_stop,
        fragment_mz_library: rows
            .iter()
            .map(|row| {
                isotope_mz(
                    precursor.fragment_mz_library[row.fragment],
                    precursor.fragment_charge[row.fragment],
                    row.isotope,
                )
            })
            .collect(),
        fragment_mz: row_mz,
        fragment_intensity: intensity.to_vec(),
        fragment_intensity_library: rows
            .iter()
            .map(|row| (precursor.fragment_intensity[row.fragment] as f64 * row.expected) as f32)
            .collect(),
        fragment_cardinality: of_fragment(&precursor.fragment_cardinality),
        fragment_charge: of_fragment(&precursor.fragment_charge),
        fragment_loss_type: of_fragment(&precursor.fragment_loss_type),
        fragment_number: of_fragment(&precursor.fragment_number),
        fragment_position: of_fragment(&precursor.fragment_position),
        fragment_type: of_fragment(&precursor.fragment_type),
        fragment_isotope: rows.iter().map(|row| row.isotope).collect(),
        fragment_mz_observed: mz_observed,
        fragment_correlation_observed: correlation,
        fragment_mass_error_observed: mass_error,
    }
    .filter_fragments_by_intensity(0.0)
}

/// Sum the rows of all windows into one row per fragment isotope peak, in the row order of `quantify_precursor`. The
/// observed m/z in a cycle comes from the window with the highest intensity in that cycle.
fn sum_over_windows(
    rows: &[SignalRow],
    xic: &Array2<f32>,
    mz: &Array2<f32>,
) -> (Vec<SignalRow>, Array2<f32>, Array2<f32>) {
    let mut keys: Vec<(IsotopeOffset, usize)> =
        rows.iter().map(|row| (row.isotope, row.fragment)).collect();
    keys.sort_unstable();
    keys.dedup();
    let mut summed: Vec<SignalRow> = keys
        .iter()
        .map(|&(isotope, fragment)| SignalRow {
            window: OWN_WINDOW,
            fragment,
            isotope,
            expected: 0.0,
        })
        .collect();
    let shape = (keys.len(), xic.ncols());
    let mut summed_xic = Array2::<f32>::zeros(shape);
    let mut summed_mz = Array2::<f32>::zeros(shape);
    let mut highest = Array2::<f32>::zeros(shape);
    for (index, row) in rows.iter().enumerate() {
        let target = keys
            .binary_search(&(row.isotope, row.fragment))
            .expect("every row has a key");
        summed[target].expected += row.expected;
        for cycle in 0..xic.ncols() {
            let value = xic[[index, cycle]];
            summed_xic[[target, cycle]] += value;
            if value > highest[[target, cycle]] {
                highest[[target, cycle]] = value;
                summed_mz[[target, cycle]] = mz[[index, cycle]];
            }
        }
    }
    (summed, summed_xic, summed_mz)
}
