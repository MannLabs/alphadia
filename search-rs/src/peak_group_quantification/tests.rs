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
    use crate::isotope::{expected_mplus1_ratio, isotope_eligible_fragments, MONOISOTOPIC, MPLUS1};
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
    fn test_fragment_isotopes_default_to_off() {
        // Given: default quantification parameters
        let params = QuantificationParameters::new();

        // When: the fragment isotope setting is read
        let fragment_isotopes = params.fragment_isotopes;

        // Then: no M+1 rows are added
        assert!(!fragment_isotopes);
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
    fn test_the_library_intensity_of_an_mplus1_row_is_scaled_by_the_expected_isotope_ratio() {
        // Given: a run in which every fragment has its M+1 peak
        let run = dia_data_with_isotopes();

        // When: the precursor is quantified with the M+1 rows
        let quantified = quantify(&run, true);

        // Then: each M+1 row has the library intensity of its fragment times the expected M+1 / M0 ratio
        let n = FRAGMENTS.len();
        for i in 0..n {
            let mplus1 = n + i;
            let expected = quantified.fragment_intensity_library[i]
                * expected_mplus1_ratio(quantified.fragment_mz[i], quantified.fragment_charge[i]);
            assert!(
                (quantified.fragment_intensity_library[mplus1] - expected).abs() < 1e-6,
                "{} vs {expected}",
                quantified.fragment_intensity_library[mplus1]
            );
            assert!(
                quantified.fragment_intensity_library[mplus1]
                    < quantified.fragment_intensity_library[i]
            );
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
