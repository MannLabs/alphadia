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

/// Quantifies the library precursor (m/z 500, charge 2) at its apex in `run`, with or without the M+1 rows.
fn quantify(
    run: &crate::dia_data::DIAData,
    fragment_isotopes: bool,
) -> crate::precursor_quantified::PrecursorQuantified {
    use crate::peak_group_scoring::tests::feature_sets::{library, APEX_CYCLE};
    let params = QuantificationParameters::new();
    let lib = library();
    let precursor = lib
        .get_precursor_by_idx_filtered(
            0,
            crate::speclib_flat::ShortIons::Keep,
            params.top_k_fragments,
        )
        .unwrap();
    let eligible = if fragment_isotopes {
        crate::isotope::isotope_eligible_fragments(
            &precursor,
            lib.elution_group_members(0),
            params.tolerance_ppm,
        )
    } else {
        vec![false; precursor.fragment_mz.len()]
    };
    let apex =
        crate::candidate::Candidate::new(0, 0, 1.0, APEX_CYCLE - 3, APEX_CYCLE, APEX_CYCLE + 3);
    super::algorithm::quantify_precursor(&params, run, &precursor, &eligible, &apex).unwrap()
}

#[cfg(test)]
mod fragment_isotopes {
    use super::quantify;
    use crate::isotope::{MONOISOTOPIC, MPLUS1};
    use crate::peak_group_scoring::tests::feature_sets::{
        dia_data, dia_data_with_isotopes, FRAGMENTS,
    };

    #[test]
    fn test_fragment_isotopes_add_one_row_per_mplus1_peak_and_keep_the_monoisotopic_rows() {
        // Given: a run in which every fragment has its M+1 peak at the averagine ratio
        let run = dia_data_with_isotopes();

        // When: the precursor is quantified with and without the M+1 rows
        let monoisotopic = quantify(&run, false);
        let with_isotopes = quantify(&run, true);

        // Then: the monoisotopic rows are the same, and each fragment has one M+1 row with its own values
        let n = monoisotopic.fragment_mz.len();
        assert_eq!(
            with_isotopes.fragment_intensity[..n],
            monoisotopic.fragment_intensity[..]
        );
        assert_eq!(
            with_isotopes.fragment_correlation_observed[..n],
            monoisotopic.fragment_correlation_observed[..]
        );
        assert_eq!(
            with_isotopes.fragment_isotope,
            [vec![MONOISOTOPIC; n], vec![MPLUS1; n]].concat()
        );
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
mod isolation_windows {
    use super::quantify;
    use crate::dia_data::DIAData;
    use crate::peak_group_scoring::tests::feature_sets::{dia_data, APEX_CYCLE, FRAGMENTS};

    /// The window 499 to 500.3 isolates the precursor M0 peak. The window 500.3 to 502 isolates its M+1 to M+3 peaks.
    const OWN_WINDOW: [f32; 2] = [499.0, 500.3];
    const NEXT_WINDOW: [f32; 2] = [500.3, 502.0];

    /// A run with one scan per window and cycle. The fragments elute as a triangle with the same intensity in every
    /// window.
    fn run_with_windows(windows: &[[f32; 2]]) -> DIAData {
        let spectra: Vec<_> = (0..2 * APEX_CYCLE)
            .flat_map(|cycle| {
                let elution = (5.0 - (cycle as f32 - APEX_CYCLE as f32).abs()).max(0.0);
                let peaks: Vec<_> = FRAGMENTS
                    .iter()
                    .map(|&(mz, intensity)| (mz, intensity * elution))
                    .collect();
                (0..windows.len())
                    .map(move |scan| ((cycle * windows.len() + scan) as f32, peaks.clone()))
            })
            .collect();
        DIAData::from_spectra(windows, &spectra)
    }

    #[test]
    fn test_a_window_that_isolates_the_whole_envelope_keeps_the_library_intensities() {
        // Given: a run with one wide isolation window
        // When: the precursor is quantified
        let quantified = quantify(&dia_data(), false);

        // Then: each row has the library intensity of its fragment
        for (&quantified, &(_, library)) in
            quantified.fragment_intensity_library.iter().zip(&FRAGMENTS)
        {
            assert!(
                (quantified - library).abs() < 1e-4 * library,
                "{quantified} vs {library}"
            );
        }
    }

    #[test]
    fn test_signal_of_the_next_window_is_added_only_where_the_model_expects_enough_of_it() {
        // Given: a run in which the next window isolates the M+1 to M+3 peaks of the precursor
        // When: the precursor is quantified in this run and in a run with the own window only
        let both = quantify(&run_with_windows(&[OWN_WINDOW, NEXT_WINDOW]), false);
        let own = quantify(&run_with_windows(&[OWN_WINDOW]), false);

        // Then: the smallest fragment (300 of 998 Da) sums both windows and gets a larger library intensity. The
        // largest fragment (800 Da) gets only the signal of its own window.
        let last = FRAGMENTS.len() - 1;
        assert_eq!(both.fragment_intensity[0], 2.0 * own.fragment_intensity[0]);
        assert_eq!(both.fragment_intensity[last], own.fragment_intensity[last]);
        assert!(both.fragment_intensity_library[0] > own.fragment_intensity_library[0]);
    }
}

#[test]
fn test_fragment_centroids_are_the_peaks_of_each_cycle_of_the_coeluting_fragments() {
    use crate::candidate::{Candidate, CandidateCollection};
    use crate::peak_group_scoring::tests::feature_sets::{library, APEX_CYCLE, FRAGMENTS};

    // Given: a peak group whose fragment peaks alternate between 5 ppm above and below the library m/z, with a last
    // fragment that does not follow the elution profile
    let (interfered, coeluting) = FRAGMENTS.split_last().unwrap();
    let spectra: Vec<_> = (0..2 * APEX_CYCLE)
        .map(|cycle| {
            let shift = if cycle % 2 == 0 { 5e-6 } else { -5e-6 };
            let profile = 1.0 / (1.0 + cycle.abs_diff(APEX_CYCLE) as f32);
            let peaks = coeluting
                .iter()
                .map(|&(mz, intensity)| (mz, intensity * profile))
                .chain([(interfered.0, interfered.1 / profile)])
                .map(|(mz, intensity)| (mz * (1.0 + shift), intensity))
                .collect();
            (cycle as f32, peaks)
        })
        .collect();
    let run = crate::dia_data::DIAData::from_spectra(&[[499.0, 502.0]], &spectra);
    let mut params = QuantificationParameters::new();
    params.tolerance_ppm = 10.0;
    let apex = Candidate::new(0, 0, 1.0, APEX_CYCLE - 2, APEX_CYCLE, APEX_CYCLE + 3);

    // When: the centroids of the candidate are extracted
    let centroids = super::algorithm::fragment_centroids(
        &params,
        &run,
        &library(),
        &CandidateCollection::from_vec(vec![apex]),
        0.7,
    );

    // Then: each coeluting fragment has one centroid per cycle, each 5 ppm from the library m/z
    assert_eq!(centroids.len(), 5 * coeluting.len());
    for (mz_library, mz_observed) in centroids {
        assert_ne!(mz_library, interfered.0);
        let error = (mz_observed - mz_library) / mz_library * 1e6;
        assert!((error.abs() - 5.0).abs() < 1.0, "{error} ppm");
    }
}

#[test]
fn test_quantification_raises_if_the_library_does_not_have_the_precursor_of_a_candidate() {
    use crate::any_dia_data::AnyDIAData;
    use crate::candidate::{Candidate, CandidateCollection};
    use crate::peak_group_scoring::tests::feature_sets::{dia_data, library, APEX_CYCLE};
    use pyo3::exceptions::PyValueError;
    use pyo3::Bound;

    pyo3::Python::initialize();
    // Given: a candidate of a precursor that the library does not have
    let candidates = CandidateCollection::from_vec(vec![Candidate::new(
        7,
        0,
        1.0,
        APEX_CYCLE - 3,
        APEX_CYCLE,
        APEX_CYCLE + 3,
    )]);
    let quantification = PeakGroupQuantification::new(QuantificationParameters::new());
    Python::attach(|py| {
        let run = Bound::new(py, dia_data()).unwrap();
        let data = || AnyDIAData::Dia(run.borrow());

        // When: the candidate is quantified and its centroids are extracted
        let quantified = quantification.quantify(data(), &library(), &candidates);
        let centroids = quantification.fragment_centroids(py, data(), &library(), &candidates, 0.7);

        // Then: both raise a ValueError
        assert!(quantified.err().unwrap().is_instance_of::<PyValueError>(py));
        assert!(centroids.err().unwrap().is_instance_of::<PyValueError>(py));
    });
}
