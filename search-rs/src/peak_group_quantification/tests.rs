use super::{PeakGroupQuantification, QuantificationParameters};
use pyo3::{
    types::{PyDict, PyDictMethods},
    Python,
};

#[test]
fn test_peak_group_quantification_creation() {
    let params = QuantificationParameters::new();
    let _quantifier = PeakGroupQuantification::new(params);
    // Test passes if creation succeeds without panicking
}

#[test]
fn test_parameter_defaults() {
    let params = QuantificationParameters::new();

    // Verify all default values
    assert_eq!(params.tolerance_ppm, 7.0);
    assert_eq!(params.top_k_fragments, 10000);
    assert!(params.fragment_isotopes);
}

#[test]
fn test_parameter_internal_modification() {
    let mut params = QuantificationParameters::new();

    // Test that we can still modify parameters internally in Rust
    // (This is for internal Rust usage, not Python)
    params.tolerance_ppm = 12.0;
    params.top_k_fragments = 50;

    assert_eq!(params.tolerance_ppm, 12.0);
    assert_eq!(params.top_k_fragments, 50);
}

#[test]
fn test_update_method_partial() {
    pyo3::Python::initialize();
    Python::attach(|py| {
        let mut params = QuantificationParameters::new();

        // Update only one parameter
        let dict = PyDict::new(py);
        dict.set_item("tolerance_ppm", 15.0).unwrap();

        params.update(&dict).unwrap();

        // Verify only the updated parameter changed
        assert_eq!(params.tolerance_ppm, 15.0);
        assert_eq!(params.top_k_fragments, 10000); // Should remain unchanged
    });
}

#[test]
fn test_update_method_all_parameters() {
    pyo3::Python::initialize();
    Python::attach(|py| {
        let mut params = QuantificationParameters::new();

        // Update all parameters
        let dict = PyDict::new(py);
        dict.set_item("tolerance_ppm", 20.0).unwrap();
        dict.set_item("top_k_fragments", 200).unwrap();

        params.update(&dict).unwrap();

        // Verify all parameters changed
        assert_eq!(params.tolerance_ppm, 20.0);
        assert_eq!(params.top_k_fragments, 200);
    });
}

#[test]
fn test_update_method_empty_dict() {
    pyo3::Python::initialize();
    Python::attach(|py| {
        let mut params = QuantificationParameters::new();
        let original_tolerance = params.tolerance_ppm;
        let original_fragments = params.top_k_fragments;

        // Update with empty dictionary
        let dict = PyDict::new(py);
        params.update(&dict).unwrap();

        // Verify no parameters changed
        assert_eq!(params.tolerance_ppm, original_tolerance);
        assert_eq!(params.top_k_fragments, original_fragments);
    });
}

#[cfg(test)]
mod fragment_isotopes {
    use super::QuantificationParameters;
    use crate::candidate::Candidate;
    use crate::isotope::{isotope_eligible_fragments, MONOISOTOPIC, MPLUS1};
    use crate::peak_group_quantification::algorithm::quantify_precursor;
    use crate::peak_group_scoring::tests::feature_sets::{
        dia_data, dia_data_with_isotopes, library, APEX_CYCLE, FRAGMENTS,
    };
    use crate::precursor_quantified::PrecursorQuantified;

    /// Quantifies the library precursor at its apex in `run`, with or without the M+1 rows.
    fn quantify(run: &crate::dia_data::DIAData, fragment_isotopes: bool) -> PrecursorQuantified {
        let mut params = QuantificationParameters::new();
        params.fragment_isotopes = fragment_isotopes;
        let lib = library();
        let precursor = lib
            .get_precursor_by_idx_filtered(0, true, true, false, params.top_k_fragments)
            .unwrap();
        let precursor = if fragment_isotopes {
            let eligible = isotope_eligible_fragments(
                &precursor,
                lib.elution_group_members(0),
                params.tolerance_ppm,
            );
            precursor.with_mplus1_rows(&eligible)
        } else {
            precursor
        };
        let apex = Candidate::new(0, 0, 1.0, APEX_CYCLE - 3, APEX_CYCLE, APEX_CYCLE + 3);
        quantify_precursor(&params, run, &precursor, &apex).unwrap()
    }

    #[test]
    fn test_fragment_isotopes_add_one_row_per_mplus1_peak_and_keep_the_monoisotopic_rows() {
        // Given: a run in which every fragment has its M+1 peak at the averagine ratio
        let run = dia_data_with_isotopes();

        // When: the precursor is quantified with and without the M+1 rows
        let monoisotopic = quantify(&run, false);
        let with_isotopes = quantify(&run, true);

        // Then: the monoisotopic rows are the same, and each fragment has one M+1 row with its own values
        let n = monoisotopic.fragment_mz.len();
        assert_eq!(with_isotopes.fragment_mz.len(), 2 * n);
        assert_eq!(
            with_isotopes.fragment_intensity[..n],
            monoisotopic.fragment_intensity[..]
        );
        assert_eq!(
            with_isotopes.fragment_correlation_observed[..n],
            monoisotopic.fragment_correlation_observed[..]
        );
        assert_eq!(
            with_isotopes.fragment_isotope[..n],
            vec![MONOISOTOPIC; n][..]
        );
        assert_eq!(with_isotopes.fragment_isotope[n..], vec![MPLUS1; n][..]);
        for i in 0..n {
            let mplus1 = n + i;
            assert_eq!(
                with_isotopes.fragment_number[mplus1],
                monoisotopic.fragment_number[i]
            );
            assert!(with_isotopes.fragment_mz[mplus1] > monoisotopic.fragment_mz[i]);
            let expected_ratio = 0.000_54 * monoisotopic.fragment_mz[i];
            let ratio =
                with_isotopes.fragment_intensity[mplus1] / monoisotopic.fragment_intensity[i];
            assert!(
                (ratio - expected_ratio).abs() < 1e-3,
                "{ratio} vs {expected_ratio}"
            );
            assert!(with_isotopes.fragment_correlation_observed[mplus1] > 0.99);
            assert!(with_isotopes.fragment_mass_error_observed[mplus1].abs() < 1.0);
        }
    }

    #[test]
    fn test_fragment_isotopes_add_no_rows_in_a_run_without_isotope_peaks() {
        // Given: a run without isotope peaks
        let run = dia_data();

        // When: the precursor is quantified with and without the M+1 rows
        let monoisotopic = quantify(&run, false);
        let with_isotopes = quantify(&run, true);

        // Then: the fragment rows are the same
        assert_eq!(
            with_isotopes.fragment_intensity,
            monoisotopic.fragment_intensity
        );
        assert_eq!(with_isotopes.fragment_mz.len(), FRAGMENTS.len());
    }
}

#[cfg(test)]
mod isotope_windows {
    use super::QuantificationParameters;
    use crate::candidate::Candidate;
    use crate::dia_data::{AlphaRawView, DIAData};
    use crate::dia_data_builder::DIADataBuilder;
    use crate::isolation::IsolatedPrecursor;
    use crate::isotope::{isotope_eligible_fragments, MONOISOTOPIC};
    use crate::peak_group_quantification::algorithm::quantify_precursor;
    use crate::peak_group_quantification::isotope_windows::quantify;
    use crate::peak_group_scoring::tests::feature_sets::{
        dia_data_with_isotopes, library, APEX_CYCLE, FRAGMENTS,
    };
    use crate::precursor::Precursor;
    use numpy::ndarray::{Array1, Array4};

    const NUM_CYCLES: usize = 20;
    /// Fragment signal in the scans of the second window, relative to the first
    const SECOND_WINDOW_SIGNAL: f32 = 0.5;

    /// The library precursor (m/z 500) with charge 2 and its isotope-eligible fragments.
    fn precursor() -> (Precursor, Vec<bool>) {
        let lib = library();
        let mut precursor = lib
            .get_precursor_by_idx_filtered(0, true, true, false, 100)
            .unwrap();
        precursor.charge = 2;
        let eligible = isotope_eligible_fragments(&precursor, lib.elution_group_members(0), 7.0);
        (precursor, eligible)
    }

    fn apex() -> Candidate {
        Candidate::new(0, 0, 1.0, APEX_CYCLE - 3, APEX_CYCLE, APEX_CYCLE + 3)
    }

    /// Two isolation windows per cycle, 499 to 500.3 and 500.3 to 502. The first isolates the M0 peak of the
    /// precursor, the second its M+1 to M+3 peaks. The fragments elute as a triangle in both, in the second with
    /// `SECOND_WINDOW_SIGNAL` of the intensity.
    fn two_window_run() -> DIAData {
        let windows = [(499.0, 500.3, 1.0), (500.3, 502.0, SECOND_WINDOW_SIGNAL)];
        let (mut peak_mz, mut peak_intensity) = (Vec::new(), Vec::new());
        let (mut peak_start, mut peak_stop) = (Vec::new(), Vec::new());
        let (mut lower, mut upper, mut delta_scan, mut cycle_idx, mut rt) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for cycle in 0..NUM_CYCLES {
            let elution = 5.0 - (cycle as f32 - APEX_CYCLE as f32).abs();
            for (scan, &(low, high, signal)) in windows.iter().enumerate() {
                peak_start.push(peak_mz.len() as i64);
                if elution > 0.0 {
                    for (mz, intensity) in FRAGMENTS {
                        peak_mz.push(mz);
                        peak_intensity.push(intensity * elution * 100.0 * signal);
                    }
                }
                peak_stop.push(peak_mz.len() as i64);
                lower.push(low);
                upper.push(high);
                delta_scan.push(scan as i64);
                cycle_idx.push(cycle as i64);
                rt.push(cycle as f32 * 2.0 + scan as f32);
            }
        }
        let mut cycle = Array4::<f32>::zeros((1, 2, 1, 2));
        for (scan, &(low, high, _)) in windows.iter().enumerate() {
            cycle[[0, scan, 0, 0]] = low;
            cycle[[0, scan, 0, 1]] = high;
        }
        let (delta_scan, lower, upper) = (
            Array1::from(delta_scan),
            Array1::from(lower),
            Array1::from(upper),
        );
        let (peak_start, peak_stop) = (Array1::from(peak_start), Array1::from(peak_stop));
        let (cycle_idx, rt) = (Array1::from(cycle_idx), Array1::from(rt));
        let (peak_mz, peak_intensity) = (Array1::from(peak_mz), Array1::from(peak_intensity));
        DIADataBuilder::from_alpha_raw(&AlphaRawView::new(
            delta_scan.view(),
            lower.view(),
            upper.view(),
            peak_start.view(),
            peak_stop.view(),
            cycle_idx.view(),
            rt.view(),
            peak_mz.view(),
            peak_intensity.view(),
            cycle.view(),
        ))
    }

    #[test]
    fn test_one_window_that_isolates_all_isotope_peaks_gives_the_intensities_of_the_mplus1_rows() {
        // Given: a run with one wide isolation window
        let run = dia_data_with_isotopes();
        let params = QuantificationParameters::new();
        let (precursor, eligible) = precursor();

        // When: the precursor is quantified over its isotope windows and with the M+1 rows of the own window
        let isolation = IsolatedPrecursor::new(&run, precursor.mz, precursor.charge).unwrap();
        let over_windows =
            quantify(&params, &run, &precursor, &eligible, &isolation, &apex()).unwrap();
        let (precursor, eligible) = self::precursor();
        let own_window = quantify_precursor(
            &params,
            &run,
            &precursor.with_mplus1_rows(&eligible),
            &apex(),
        )
        .unwrap();

        // Then: the rows and their intensities are the same
        assert_eq!(isolation.windows.len(), 1);
        assert_eq!(over_windows.fragment_isotope, own_window.fragment_isotope);
        assert_eq!(over_windows.fragment_number, own_window.fragment_number);
        assert_eq!(
            over_windows.fragment_intensity,
            own_window.fragment_intensity
        );
    }

    #[test]
    fn test_signal_of_the_next_window_is_added_only_where_the_model_expects_enough_of_it() {
        // Given: a run in which the second window isolates the M+1 to M+3 peaks of the precursor
        let run = two_window_run();
        let params = QuantificationParameters::new();
        let (precursor, eligible) = precursor();
        let isolation = IsolatedPrecursor::new(&run, precursor.mz, precursor.charge).unwrap();

        // When: the precursor is quantified over its isotope windows and in its own window
        let over_windows =
            quantify(&params, &run, &precursor, &eligible, &isolation, &apex()).unwrap();
        let own_window = quantify_precursor(&params, &run, &precursor, &apex()).unwrap();

        // Then: the smallest fragment (300 of 998 Da: most heavy atoms are off the fragment) gets the signal of both
        // windows, and the largest fragment (800 Da) only the signal of the own window
        assert_eq!(isolation.windows.len(), 2);
        let monoisotopic: Vec<usize> = (0..over_windows.fragment_mz.len())
            .filter(|&i| over_windows.fragment_isotope[i] == MONOISOTOPIC)
            .collect();
        let (first, last) = (monoisotopic[0], monoisotopic[FRAGMENTS.len() - 1]);
        let ratio = |row: usize, fragment: usize| {
            over_windows.fragment_intensity[row] / own_window.fragment_intensity[fragment]
        };
        assert!(
            (ratio(first, 0) - (1.0 + SECOND_WINDOW_SIGNAL)).abs() < 1e-4,
            "{}",
            ratio(first, 0)
        );
        assert!(
            (ratio(last, FRAGMENTS.len() - 1) - 1.0).abs() < 1e-4,
            "{}",
            ratio(last, FRAGMENTS.len() - 1)
        );
        // the library intensity of the first fragment grows with its expected signal in the second window
        assert!(
            over_windows.fragment_intensity_library[first]
                / over_windows.fragment_intensity_library[last]
                > own_window.fragment_intensity_library[0]
                    / own_window.fragment_intensity_library[FRAGMENTS.len() - 1]
        );
    }
}
