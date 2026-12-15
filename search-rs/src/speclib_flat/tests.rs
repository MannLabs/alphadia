use super::*;
use crate::constants::{FragmentType, Loss};
use approx::assert_relative_eq;
use pyo3::types::PyDict;

#[test]
fn test_filter_sort_fragments_no_filtering() {
    let fragment_mz = vec![100.0, 200.0, 300.0, 400.0, 500.0];
    let fragment_mz_library = vec![100.1, 200.1, 300.1, 400.1, 500.1];
    let fragment_intensity = vec![0.0, 15.0, 10.0, 20.0, 5.0];
    let fragment_cardinality = vec![1u8; fragment_mz.len()];
    let fragment_charge = vec![1u8; fragment_mz.len()];
    let fragment_loss_type = vec![Loss::NONE; fragment_mz.len()];
    let fragment_number = vec![1u8; fragment_mz.len()];
    let fragment_position = vec![1u8; fragment_mz.len()];
    let fragment_type = vec![FragmentType::B; fragment_mz.len()];
    let (mz, _mz_library, intensity, _, _, _, _, _, _) = filter_sort_fragments(
        &fragment_mz,
        &fragment_mz_library,
        &fragment_intensity,
        &fragment_cardinality,
        &fragment_charge,
        &fragment_loss_type,
        &fragment_number,
        &fragment_position,
        &fragment_type,
        false,
        true, // Filter Y1 ions to broaden test scope
        false,
        usize::MAX,
    );

    assert_eq!(mz, fragment_mz);
    assert_eq!(intensity, fragment_intensity);
}

#[test]
fn test_filter_sort_fragments_non_zero_only() {
    let fragment_mz = vec![100.0, 200.0, 300.0, 400.0, 500.0];
    let fragment_mz_library = vec![100.1; fragment_mz.len()]; // dummy data
    let fragment_intensity = vec![0.0, 15.0, 10.0, 0.0, 5.0];
    let fragment_cardinality = vec![1u8; fragment_mz.len()];
    let fragment_charge = vec![1u8; fragment_mz.len()];
    let fragment_loss_type = vec![Loss::NONE; fragment_mz.len()];
    let fragment_number = vec![1u8; fragment_mz.len()];
    let fragment_position = vec![1u8; fragment_mz.len()];
    let fragment_type = vec![FragmentType::B; fragment_mz.len()];

    let (mz, _mz_library, intensity, _, _, _, _, _, _) = filter_sort_fragments(
        &fragment_mz,
        &fragment_mz_library,
        &fragment_intensity,
        &fragment_cardinality,
        &fragment_charge,
        &fragment_loss_type,
        &fragment_number,
        &fragment_position,
        &fragment_type,
        true,
        true, // Filter Y1 ions to broaden test scope
        false,
        usize::MAX,
    );

    assert_eq!(mz, vec![200.0, 300.0, 500.0]);
    assert_eq!(intensity, vec![15.0, 10.0, 5.0]);
    assert!(intensity.iter().all(|&i| i > 0.0));
}

#[test]
fn test_filter_sort_fragments_top_k_selection() {
    let fragment_mz = vec![100.0, 200.0, 300.0, 400.0, 500.0];
    let fragment_mz_library = vec![100.1; fragment_mz.len()]; // dummy data
    let fragment_intensity = vec![5.0, 15.0, 10.0, 20.0, 8.0];
    let fragment_cardinality = vec![1u8; fragment_mz.len()];
    let fragment_charge = vec![1u8; fragment_mz.len()];
    let fragment_loss_type = vec![Loss::NONE; fragment_mz.len()];
    let fragment_number = vec![1u8; fragment_mz.len()];
    let fragment_position = vec![1u8; fragment_mz.len()];
    let fragment_type = vec![FragmentType::B; fragment_mz.len()];
    let (mz, _mz_library, intensity, _, _, _, _, _, _) = filter_sort_fragments(
        &fragment_mz,
        &fragment_mz_library,
        &fragment_intensity,
        &fragment_cardinality,
        &fragment_charge,
        &fragment_loss_type,
        &fragment_number,
        &fragment_position,
        &fragment_type,
        false,
        false,
        false,
        3,
    );

    // Top 3: 20.0, 15.0, 10.0 sorted by fragment_mz ascending
    assert_eq!(mz, vec![200.0, 300.0, 400.0]);
    assert_eq!(intensity, vec![15.0, 10.0, 20.0]);
}

#[test]
fn test_filter_sort_fragments_combined_non_zero_and_top_k() {
    let fragment_mz = vec![100.0, 200.0, 300.0, 400.0, 500.0];
    let fragment_mz_library = vec![100.1; fragment_mz.len()]; // dummy data
    let fragment_intensity = vec![0.0, 15.0, 10.0, 0.0, 20.0];
    let fragment_cardinality = vec![1u8; fragment_mz.len()];
    let fragment_charge = vec![1u8; fragment_mz.len()];
    let fragment_loss_type = vec![Loss::NONE; fragment_mz.len()];
    let fragment_number = vec![1u8; fragment_mz.len()];
    let fragment_position = vec![1u8; fragment_mz.len()];
    let fragment_type = vec![FragmentType::B; fragment_mz.len()];

    let (mz, _mz_library, intensity, _, _, _, _, _, _) = filter_sort_fragments(
        &fragment_mz,
        &fragment_mz_library,
        &fragment_intensity,
        &fragment_cardinality,
        &fragment_charge,
        &fragment_loss_type,
        &fragment_number,
        &fragment_position,
        &fragment_type,
        true,
        false,
        false,
        2,
    );

    // Non-zero: [15.0, 10.0, 20.0], top 2: [20.0, 15.0] sorted by fragment_mz ascending
    assert_eq!(mz, vec![200.0, 500.0]);
    assert_eq!(intensity, vec![15.0, 20.0]);
    assert!(intensity.iter().all(|&i| i > 0.0));
}

#[test]
fn test_filter_sort_fragments_mz_ascending_order() {
    let fragment_mz = vec![600.0, 200.0, 800.0, 100.0, 400.0];
    let fragment_mz_library = vec![100.1; fragment_mz.len()]; // dummy data
    let fragment_intensity = vec![15.0, 25.0, 5.0, 30.0, 20.0];
    let fragment_cardinality = vec![1u8; fragment_mz.len()];
    let fragment_charge = vec![1u8; fragment_mz.len()];
    let fragment_loss_type = vec![Loss::NONE; fragment_mz.len()];
    let fragment_number = vec![1u8; fragment_mz.len()];
    let fragment_position = vec![1u8; fragment_mz.len()];
    let fragment_type = vec![FragmentType::B; fragment_mz.len()];

    let (mz, _mz_library, intensity, _, _, _, _, _, _) = filter_sort_fragments(
        &fragment_mz,
        &fragment_mz_library,
        &fragment_intensity,
        &fragment_cardinality,
        &fragment_charge,
        &fragment_loss_type,
        &fragment_number,
        &fragment_position,
        &fragment_type,
        false,
        false,
        false,
        3,
    );

    // Top 3: 30.0, 25.0, 20.0 sorted by fragment_mz ascending: 100.0, 200.0, 400.0
    assert_eq!(mz, vec![100.0, 200.0, 400.0]);
    assert_eq!(intensity, vec![30.0, 25.0, 20.0]);

    // Verify fragments are sorted by fragment_mz in ascending order
    assert!(mz.windows(2).all(|w| w[0] <= w[1]));
}

#[test]
fn test_filter_sort_fragments_identical_intensities() {
    let fragment_mz = vec![100.0, 200.0, 300.0, 400.0, 500.0];
    let fragment_mz_library = vec![100.1; fragment_mz.len()]; // dummy data
    let fragment_intensity = vec![10.0, 15.0, 10.0, 10.0, 10.0];
    let fragment_cardinality = vec![1u8; fragment_mz.len()];
    let fragment_charge = vec![1u8; fragment_mz.len()];
    let fragment_loss_type = vec![Loss::NONE; fragment_mz.len()];
    let fragment_number = vec![1u8; fragment_mz.len()];
    let fragment_position = vec![1u8; fragment_mz.len()];
    let fragment_type = vec![FragmentType::B; fragment_mz.len()];

    let (mz, _mz_library, intensity, _, _, _, _, _, _) = filter_sort_fragments(
        &fragment_mz,
        &fragment_mz_library,
        &fragment_intensity,
        &fragment_cardinality,
        &fragment_charge,
        &fragment_loss_type,
        &fragment_number,
        &fragment_position,
        &fragment_type,
        false,
        false,
        false,
        3,
    );

    // Should get highest intensity (15.0) and 2 of the 10.0s sorted by fragment_mz ascending
    assert_eq!(mz.len(), 3);
    assert_eq!(intensity.len(), 3);
    assert!(intensity.contains(&15.0));

    // Count the 10.0s (should be 2)
    let count_tens = intensity.iter().filter(|&&x| x == 10.0).count();
    assert_eq!(count_tens, 2);

    // Verify fragments are sorted by fragment_mz in ascending order
    assert!(mz.windows(2).all(|w| w[0] <= w[1]));
}

#[test]
fn test_filter_sort_fragments_empty_input() {
    let (mz, _mz_library, intensity, _, _, _, _, _, _) = filter_sort_fragments(
        &[],
        &[],
        &[],
        &[],
        &[],
        &[],
        &[],
        &[],
        &[],
        false,
        false,
        false,
        5,
    );

    assert!(mz.is_empty());
    assert!(intensity.is_empty());
}

#[test]
fn test_filter_sort_fragments_single_fragment() {
    // Non-zero single fragment
    let (mz, _mz_library, intensity, _, _, _, _, _, _) = filter_sort_fragments(
        &[500.0],
        &[500.1],
        &[10.0],
        &[1],
        &[1],
        &[Loss::NONE],
        &[1],
        &[1],
        &[FragmentType::B],
        true,
        false,
        false,
        1,
    );
    assert_eq!(mz, vec![500.0]);
    assert_eq!(intensity, vec![10.0]);

    // Zero single fragment with non-zero filter
    let (mz, _mz_library, intensity, _, _, _, _, _, _) = filter_sort_fragments(
        &[500.0],
        &[500.1],
        &[0.0],
        &[1],
        &[1],
        &[Loss::NONE],
        &[1],
        &[1],
        &[FragmentType::B],
        true,
        false,
        false,
        1,
    );
    assert!(mz.is_empty());
    assert!(intensity.is_empty());
}

#[test]
fn test_filter_sort_fragments_all_zero_intensities() {
    let fragment_mz = vec![100.0, 200.0, 300.0];
    let fragment_mz_library = vec![100.1; fragment_mz.len()]; // dummy data
    let fragment_intensity = vec![0.0, 0.0, 0.0];
    let fragment_cardinality = vec![1u8; fragment_mz.len()];
    let fragment_charge = vec![1u8; fragment_mz.len()];
    let fragment_loss_type = vec![Loss::NONE; fragment_mz.len()];
    let fragment_number = vec![1u8; fragment_mz.len()];
    let fragment_position = vec![1u8; fragment_mz.len()];
    let fragment_type = vec![FragmentType::B; fragment_mz.len()];

    let (mz, _mz_library, intensity, _, _, _, _, _, _) = filter_sort_fragments(
        &fragment_mz,
        &fragment_mz_library,
        &fragment_intensity,
        &fragment_cardinality,
        &fragment_charge,
        &fragment_loss_type,
        &fragment_number,
        &fragment_position,
        &fragment_type,
        true,
        true, // Filter Y1 ions to broaden test scope
        false,
        usize::MAX,
    );

    assert!(mz.is_empty());
    assert!(intensity.is_empty());
}

#[test]
fn test_filter_sort_fragments_top_k_zero() {
    let fragment_mz = vec![100.0, 200.0, 300.0];
    let fragment_mz_library = vec![100.1; fragment_mz.len()]; // dummy data
    let fragment_intensity = vec![10.0, 20.0, 15.0];
    let fragment_cardinality = vec![1u8; fragment_mz.len()];
    let fragment_charge = vec![1u8; fragment_mz.len()];
    let fragment_loss_type = vec![Loss::NONE; fragment_mz.len()];
    let fragment_number = vec![1u8; fragment_mz.len()];
    let fragment_position = vec![1u8; fragment_mz.len()];
    let fragment_type = vec![FragmentType::B; fragment_mz.len()];

    let (mz, _mz_library, intensity, _, _, _, _, _, _) = filter_sort_fragments(
        &fragment_mz,
        &fragment_mz_library,
        &fragment_intensity,
        &fragment_cardinality,
        &fragment_charge,
        &fragment_loss_type,
        &fragment_number,
        &fragment_position,
        &fragment_type,
        false,
        false,
        false,
        0,
    );

    assert!(mz.is_empty());
    assert!(intensity.is_empty());
}

#[test]
fn test_filter_sort_fragments_top_k_larger_than_available() {
    let fragment_mz = vec![100.0, 200.0];
    let fragment_mz_library = vec![100.1; fragment_mz.len()]; // dummy data
    let fragment_intensity = vec![10.0, 20.0];
    let fragment_cardinality = vec![1u8; fragment_mz.len()];
    let fragment_charge = vec![1u8; fragment_mz.len()];
    let fragment_loss_type = vec![Loss::NONE; fragment_mz.len()];
    let fragment_number = vec![1u8; fragment_mz.len()];
    let fragment_position = vec![1u8; fragment_mz.len()];
    let fragment_type = vec![FragmentType::B; fragment_mz.len()];

    let (mz, _mz_library, intensity, _, _, _, _, _, _) = filter_sort_fragments(
        &fragment_mz,
        &fragment_mz_library,
        &fragment_intensity,
        &fragment_cardinality,
        &fragment_charge,
        &fragment_loss_type,
        &fragment_number,
        &fragment_position,
        &fragment_type,
        false,
        false,
        false,
        10,
    );

    assert_eq!(mz, fragment_mz);
    assert_eq!(intensity, fragment_intensity);
}

#[test]
fn test_filter_sort_fragments_invariants() {
    // Test that all fundamental invariants hold across various parameter combinations
    let fragment_mz = vec![100.0, 200.0, 300.0, 400.0, 500.0];
    let fragment_intensity = vec![5.0, 0.0, 15.0, 10.0, 20.0];

    for non_zero in [false, true] {
        for k in [0, 1, 2, 3, 10] {
            let fragment_mz_library = vec![100.1; fragment_mz.len()];
            let fragment_cardinality = vec![1u8; fragment_mz.len()];
            let fragment_charge = vec![1u8; fragment_mz.len()];
            let fragment_loss_type = vec![0u8; fragment_mz.len()];
            let fragment_number = vec![1u8; fragment_mz.len()];
            let fragment_position = vec![1u8; fragment_mz.len()];
            let fragment_type = vec![1u8; fragment_mz.len()];

            let (filtered_mz, _filtered_mz_library, filtered_intensity, _, _, _, _, _, _) =
                filter_sort_fragments(
                    &fragment_mz,
                    &fragment_mz_library,
                    &fragment_intensity,
                    &fragment_cardinality,
                    &fragment_charge,
                    &fragment_loss_type,
                    &fragment_number,
                    &fragment_position,
                    &fragment_type,
                    non_zero,
                    false,
                    false,
                    k,
                );

            // Invariant: Output vectors have same length
            assert_eq!(filtered_mz.len(), filtered_intensity.len());

            // Invariant: All fragments come from original set
            for (&mz, &intensity) in filtered_mz.iter().zip(filtered_intensity.iter()) {
                let original_idx = fragment_mz.iter().position(|&x| x == mz).unwrap();
                assert_eq!(fragment_intensity[original_idx], intensity);
            }

            // Invariant: Non-zero filtering works correctly
            if non_zero {
                assert!(filtered_intensity.iter().all(|&x| x > 0.0));
            }

            // Invariant: Top-k constraint is respected
            assert!(filtered_mz.len() <= k);

            // Invariant: Original ordering is preserved
            if filtered_mz.len() > 1 {
                for i in 1..filtered_mz.len() {
                    let idx1 = fragment_mz
                        .iter()
                        .position(|&x| x == filtered_mz[i - 1])
                        .unwrap();
                    let idx2 = fragment_mz
                        .iter()
                        .position(|&x| x == filtered_mz[i])
                        .unwrap();
                    assert!(idx1 < idx2);
                }
            }
        }
    }
}

#[test]
fn test_from_columns_sorts_the_precursors_by_precursor_idx() {
    use numpy::PyArray1;
    use pyo3::Python;

    Python::initialize();
    Python::attach(|py| {
        // Given: precursor columns in the order 3, 1, 4, 2, with 3 fragments each
        let precursors = PyDict::new(py);
        let set = |name: &str, array: Bound<'_, PyAny>| precursors.set_item(name, array).unwrap();
        set(
            "precursor_idx",
            PyArray1::from_slice(py, &[3usize, 1, 4, 2]).into_any(),
        );
        set(
            "mz_library",
            PyArray1::from_slice(py, &[300.0f32, 100.0, 400.0, 200.0]).into_any(),
        );
        set(
            "rt_library",
            PyArray1::from_slice(py, &[30.0f32, 10.0, 40.0, 20.0]).into_any(),
        );
        set(
            "nAA",
            PyArray1::from_slice(py, &[15u8, 10, 20, 12]).into_any(),
        );
        set(
            "charge",
            PyArray1::from_slice(py, &[3u8, 1, 4, 2]).into_any(),
        );
        set("decoy", PyArray1::from_slice(py, &[0u8; 4]).into_any());
        set(
            "elution_group_idx",
            PyArray1::from_slice(py, &[3usize, 1, 4, 2]).into_any(),
        );
        set("channel", PyArray1::from_slice(py, &[0i64; 4]).into_any());
        set(
            "flat_frag_start_idx",
            PyArray1::from_slice(py, &[6usize, 0, 9, 3]).into_any(),
        );
        set(
            "flat_frag_stop_idx",
            PyArray1::from_slice(py, &[9usize, 3, 12, 6]).into_any(),
        );

        let fragments = PyDict::new(py);
        let mz: Vec<f32> = (0..12).map(|i| 100.0 + i as f32).collect();
        fragments
            .set_item("mz_library", PyArray1::from_slice(py, &mz))
            .unwrap();
        fragments
            .set_item("intensity", PyArray1::from_slice(py, &mz))
            .unwrap();
        for name in [
            "cardinality",
            "charge",
            "loss_type",
            "number",
            "position",
            "type",
        ] {
            fragments
                .set_item(name, PyArray1::from_slice(py, &[1u8; 12]))
                .unwrap();
        }

        // When: the library is built
        let library = SpecLibFlat::from_columns(&precursors, &fragments).unwrap();

        // Then: the precursors are sorted with their values and fragments
        let precursors: Vec<_> = (0..4).map(|i| library.get_precursor(i)).collect();
        assert_eq!(
            precursors
                .iter()
                .map(|p| p.precursor_idx)
                .collect::<Vec<_>>(),
            vec![1, 2, 3, 4]
        );
        assert_eq!(
            precursors.iter().map(|p| p.mz).collect::<Vec<_>>(),
            vec![100.0, 200.0, 300.0, 400.0]
        );
        assert_eq!(
            precursors.iter().map(|p| p.rt).collect::<Vec<_>>(),
            vec![10.0, 20.0, 30.0, 40.0]
        );
        assert_eq!(library.data.precursor_charge, vec![1, 2, 3, 4]);
        assert_eq!(precursors[2].fragment_mz, vec![106.0, 107.0, 108.0]);
    });
}

#[test]
fn test_from_columns_with_a_missing_column_is_an_error() {
    use pyo3::Python;

    Python::initialize();
    Python::attach(|py| {
        // Given: empty dicts
        let (precursors, fragments) = (PyDict::new(py), PyDict::new(py));

        // When: the library is built
        let error = SpecLibFlat::from_columns(&precursors, &fragments).unwrap_err();

        // Then: the error names the first missing column
        assert!(error
            .to_string()
            .contains("The precursor column 'precursor_idx' is missing"));
    });
}

#[test]
fn test_speclib_flat_fragment_mz_sorting() {
    // Given: one precursor with unsorted fragment m/z values
    let library = SpecLibFlat::new(
        LibraryColumns {
            precursor_idx: vec![0],
            precursor_mz_library: vec![500.0],
            precursor_rt_library: vec![100.0],
            precursor_naa: vec![10],
            flat_frag_start_idx: vec![0],
            flat_frag_stop_idx: vec![5],
            fragment_mz_library: vec![400.0, 100.0, 300.0, 200.0, 500.0],
            fragment_intensity: vec![20.0, 30.0, 15.0, 25.0, 10.0],
            fragment_cardinality: vec![1; 5],
            fragment_charge: vec![1; 5],
            fragment_loss_type: vec![Loss::NONE; 5],
            fragment_number: vec![1; 5],
            fragment_position: vec![1; 5],
            fragment_type: vec![FragmentType::B; 5],
            ..LibraryColumns::default()
        }
        .with_default_annotations(),
    )
    .unwrap();

    // When: the precursor is read with all fragments, with the top 3 fragments and with the top 2 non-zero fragments
    let precursor = library.get_precursor_filtered(0, false, false, false, usize::MAX);
    let top3 = library.get_precursor_filtered(0, false, false, false, 3);
    let top2 = library.get_precursor_filtered(0, true, false, false, 2);

    // Then: the fragments are sorted by m/z with their intensities. The top k fragments are the most intense fragments.
    assert_eq!(
        precursor.fragment_mz,
        vec![100.0, 200.0, 300.0, 400.0, 500.0]
    );
    assert_eq!(
        precursor.fragment_intensity,
        vec![30.0, 25.0, 15.0, 20.0, 10.0]
    );
    assert_eq!(top3.fragment_mz, vec![100.0, 200.0, 400.0]);
    assert_eq!(top3.fragment_intensity, vec![30.0, 25.0, 20.0]);
    assert_eq!(top2.fragment_mz, vec![100.0, 200.0]);
}

#[test]
fn test_filter_sort_fragments_y1_ion_filtering() {
    // Test that y1 ions (fragment_type = Y and fragment_number = 1) are filtered out
    let fragment_mz = vec![150.0, 200.0, 300.0, 400.0, 500.0];
    let fragment_mz_library = vec![150.1, 200.1, 300.1, 400.1, 500.1];
    let fragment_intensity = vec![10.0, 15.0, 20.0, 25.0, 30.0]; // All non-zero
    let fragment_cardinality = vec![1u8; 5];
    let fragment_charge = vec![1u8; 5];
    let fragment_loss_type = vec![Loss::NONE; 5];

    // Mix of fragment numbers with y1 ion included
    let fragment_number = vec![1, 2, 3, 1, 2]; // Two y1 ions at indices 0 and 3
    let fragment_position = vec![1u8; 5];

    // Mix of fragment types: y1, y2, b3, y1, b2
    let fragment_type = vec![
        FragmentType::Y, // y1 - should be filtered
        FragmentType::Y, // y2 - should be kept
        FragmentType::B, // b3 - should be kept
        FragmentType::Y, // y1 - should be filtered
        FragmentType::B, // b2 - should be kept
    ];

    let (mz, _mz_library, intensity, _, _, _, number, _, frag_type) = filter_sort_fragments(
        &fragment_mz,
        &fragment_mz_library,
        &fragment_intensity,
        &fragment_cardinality,
        &fragment_charge,
        &fragment_loss_type,
        &fragment_number,
        &fragment_position,
        &fragment_type,
        false, // Don't filter zero intensities
        true,  // Filter Y1 ions - this is what we're testing!
        false,
        usize::MAX, // No top-k limit
    );

    // Should have 3 fragments remaining (original 5 minus 2 y1 ions)
    assert_eq!(mz.len(), 3);
    assert_eq!(intensity.len(), 3);

    // Verify no y1 ions remain (no fragments with fragment_type=Y AND fragment_number=1)
    for i in 0..frag_type.len() {
        if frag_type[i] == FragmentType::Y {
            assert_ne!(
                number[i], 1,
                "Found y1 ion that should have been filtered out"
            );
        }
    }

    // Expected remaining fragments (sorted by mz): y2(200.0), b3(300.0), b2(500.0)
    assert_eq!(mz, vec![200.0, 300.0, 500.0]);
    assert_eq!(intensity, vec![15.0, 20.0, 30.0]);

    // Verify the remaining fragments are the expected ones
    assert_eq!(
        frag_type,
        vec![FragmentType::Y, FragmentType::B, FragmentType::B]
    );
    assert_eq!(number, vec![2, 3, 2]); // y2, b3, b2
}

#[test]
fn test_filter_sort_fragments_short_ion_filtering_before_top_k() {
    // Given: b1, b2, y1 and y2 as the most intense fragments, then b3, y3 and a2
    let fragment_mz = vec![100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0];
    let fragment_mz_library = fragment_mz.clone();
    let fragment_intensity = vec![70.0, 60.0, 50.0, 40.0, 30.0, 20.0, 10.0];
    let fragment_cardinality = vec![1u8; 7];
    let fragment_charge = vec![1u8; 7];
    let fragment_loss_type = vec![Loss::NONE; 7];
    let fragment_number = vec![1, 2, 1, 2, 3, 3, 2];
    let fragment_position = vec![1u8; 7];
    let fragment_type = vec![
        FragmentType::B,
        FragmentType::B,
        FragmentType::Y,
        FragmentType::Y,
        FragmentType::B,
        FragmentType::Y,
        FragmentType::A,
    ];

    // When: the short ions are filtered out and the top 3 fragments are kept
    let (mz, _, _, _, _, _, _, _, _) = filter_sort_fragments(
        &fragment_mz,
        &fragment_mz_library,
        &fragment_intensity,
        &fragment_cardinality,
        &fragment_charge,
        &fragment_loss_type,
        &fragment_number,
        &fragment_position,
        &fragment_type,
        false,
        false,
        true,
        3,
    );

    // Then: the top 3 come from b3, y3 and a2, as the short b and y ions are dropped before the top-k choice
    assert_eq!(mz, vec![500.0, 600.0, 700.0]);
}

#[test]
fn test_filter_sort_fragments_keeps_short_ions_without_the_filter() {
    // Given: b1, y2 and b3
    let fragment_mz = vec![100.0, 200.0, 300.0];
    let fragment_type = vec![FragmentType::B, FragmentType::Y, FragmentType::B];

    // When: the fragments are filtered without the short ion filter
    let (mz, _, _, _, _, _, _, _, _) = filter_sort_fragments(
        &fragment_mz,
        &fragment_mz,
        &[30.0, 20.0, 10.0],
        &[1u8; 3],
        &[1u8; 3],
        &[Loss::NONE; 3],
        &[1, 2, 3],
        &[1u8; 3],
        &fragment_type,
        false,
        false,
        false,
        usize::MAX,
    );

    // Then: all fragments are kept
    assert_eq!(mz, vec![100.0, 200.0, 300.0]);
}

/// Columns of 3 precursors, given in the order 30, 10, 20 to test the sorting.
/// Precursor 10 has 2 fragments, precursor 20 has 1 fragment and precursor 30 has 3 fragments.
/// Precursor 30 is a decoy. Precursors 10 and 30 are in channel 0, precursor 20 is in channel 4.
fn three_precursor_columns() -> LibraryColumns {
    LibraryColumns {
        precursor_idx: vec![30, 10, 20],
        precursor_mz_library: vec![700.0, 300.0, 500.0],
        precursor_rt_library: vec![1.0, 0.0, 0.5],
        precursor_naa: vec![7, 8, 9],
        precursor_charge: vec![3, 1, 2],
        precursor_decoy: vec![1, 0, 0],
        precursor_elution_group_idx: vec![5, 5, 6],
        precursor_channel: vec![0, 0, 4],
        flat_frag_start_idx: vec![3, 0, 2],
        flat_frag_stop_idx: vec![6, 2, 3],
        fragment_mz_library: vec![100.0, 110.0, 200.0, 300.0, 310.0, 320.0],
        fragment_intensity: vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        fragment_cardinality: vec![1; 6],
        fragment_charge: vec![1, 1, 2, 1, 1, 2],
        fragment_loss_type: vec![0; 6],
        fragment_number: vec![1, 2, 3, 4, 5, 6],
        fragment_position: vec![0, 1, 2, 3, 4, 5],
        fragment_type: vec![
            FragmentType::B,
            FragmentType::Y,
            FragmentType::B,
            FragmentType::Y,
            FragmentType::B,
            FragmentType::Y,
        ],
        precursor_isotope_intensity: Vec::new(),
        num_isotopes: 0,
        precursor_mobility_library: Vec::new(),
    }
}

fn three_precursor_library() -> SpecLibFlat {
    SpecLibFlat::new(three_precursor_columns()).unwrap()
}

fn precursor_idx(library: &SpecLibFlat) -> Vec<usize> {
    LibraryData::gather_usize(&library.rows, &library.data.precursor_idx)
}

#[test]
fn test_new_sorts_the_precursor_columns() {
    // Given: columns with the precursors in the order 30, 10, 20
    let columns = three_precursor_columns();

    // When: the library is built
    let library = SpecLibFlat::new(columns).unwrap();

    // Then: all precursor columns are sorted by precursor_idx. The search values are the library values.
    let data = &library.data;
    assert_eq!(data.precursor_idx, vec![10, 20, 30]);
    assert_eq!(data.precursor_charge, vec![1, 2, 3]);
    assert_eq!(data.precursor_decoy, vec![0, 0, 1]);
    assert_eq!(data.precursor_elution_group_idx, vec![5, 6, 5]);
    assert_eq!(data.precursor_channel, vec![0, 4, 0]);
    assert_eq!(data.flat_frag_start_idx, vec![0, 2, 3]);
    assert_eq!(library.precursor_mz, vec![300.0, 500.0, 700.0]);
    assert_eq!(library.precursor_rt, vec![0.0, 0.5, 1.0]);
    assert!(library.fragment_mz.is_none());
}

#[test]
fn test_new_with_a_repeated_precursor_idx_is_an_error() {
    // Given: columns in which precursor 10 occurs two times
    let columns = LibraryColumns {
        precursor_idx: vec![30, 10, 10],
        ..three_precursor_columns()
    };

    // When: the library is built
    let result = SpecLibFlat::new(columns);

    // Then: the result is an error that names the repeated precursor_idx
    assert_eq!(result.unwrap_err(), "precursor_idx 10 is not unique");
}

#[test]
fn test_new_with_a_fragment_range_outside_the_fragments_is_an_error() {
    // Given: a precursor whose fragments stop after the last fragment
    let columns = LibraryColumns {
        flat_frag_stop_idx: vec![7, 2, 3],
        ..three_precursor_columns()
    };

    // When: the library is built
    let result = SpecLibFlat::new(columns);

    // Then: the result is an error that names the fragment range
    assert_eq!(
        result.unwrap_err(),
        "flat_frag_stop_idx 7 is larger than the number of fragments 6"
    );
}

#[test]
fn test_new_with_a_short_column_is_an_error() {
    // Given: a channel column with 2 values for 3 precursors
    let columns = LibraryColumns {
        precursor_channel: vec![0, 0],
        ..three_precursor_columns()
    };

    // When: the library is built
    let result = SpecLibFlat::new(columns);

    // Then: the error names the column
    assert_eq!(
        result.unwrap_err(),
        "The precursor column 'channel' has 2 values, expected 3"
    );
}

#[test]
fn test_for_run_scales_rt_and_removes_precursors_outside_the_mz_range() {
    // Given: a library with precursor m/z 300, 500, 700 and normalized RT 0.0, 0.5, 1.0
    let library = three_precursor_library();

    // When: the view for a run from 100 s to 300 s with the m/z range 300 to 500 is made
    let run = library.for_run((100.0, 300.0), (300.0, 500.0), None);

    // Then: the view keeps precursors 10 and 20 at the m/z limits and scales their RT to the run.
    // The view shares the columns of the library and does not change the library.
    assert_eq!(precursor_idx(&run), vec![10, 20]);
    assert_eq!(run.precursor_rt_library, vec![100.0, 200.0]);
    assert_eq!(run.precursor_rt, run.precursor_rt_library);
    assert_eq!(run.num_fragments(), 3);
    assert!(Arc::ptr_eq(&run.data, &library.data));
    assert_eq!(library.precursor_rt_library, vec![0.0, 0.5, 1.0]);
}

#[test]
fn test_for_run_scales_rt_with_the_range_of_the_whole_library() {
    // Given: a view without precursor 10, which has the lowest normalized RT 0.0
    let view = three_precursor_library().subset_by_idx(&[20, 30]).unwrap();

    // When: the view for a run from 100 s to 300 s is made
    let run = view.for_run((100.0, 300.0), (0.0, 1000.0), None);

    // Then: the RT 0.5 of precursor 20 is in the middle of the run
    assert_eq!(run.precursor_rt_library, vec![200.0, 300.0]);
}

#[test]
fn test_for_run_with_one_rt_value_gives_run_stop() {
    // Given: a library in which all precursors have the same RT
    let library = SpecLibFlat::new(LibraryColumns {
        precursor_rt_library: vec![0.3; 3],
        ..three_precursor_columns()
    })
    .unwrap();

    // When: the view for a run is made
    let run = library.for_run((100.0, 300.0), (0.0, 1000.0), None);

    // Then: all RTs are the run stop, as np.interp gives for an empty range
    assert_eq!(run.precursor_rt_library, vec![300.0; 3]);
}

#[test]
fn test_for_run_keeps_the_given_channels() {
    // Given: a library with precursors 10 and 30 in channel 0 and precursor 20 in channel 4
    let library = three_precursor_library();

    // When: the view for channel 4 is made
    let run = library.for_run((100.0, 300.0), (0.0, 1000.0), Some(vec![4]));

    // Then: only precursor 20 is left
    assert_eq!(precursor_idx(&run), vec![20]);
}

#[test]
fn test_num_targets_counts_the_targets_of_the_view() {
    // Given: a library with the decoy 30 and the targets 10 and 20
    let library = three_precursor_library();

    // When: the subset of precursors 20 and 30 is made
    let subset = library.subset_by_idx(&[20, 30]).unwrap();

    // Then: the library has 2 targets and the subset has 1 target
    assert_eq!(library.num_targets(), 2);
    assert_eq!(subset.num_targets(), 1);
}

#[test]
fn test_subset_by_idx_keeps_the_given_precursors() {
    // Given: a library with the precursors 10, 20 and 30
    let library = three_precursor_library();

    // When: the subset of precursors 30 and 10 is made
    let subset = library.subset_by_idx(&[30, 10]).unwrap();

    // Then: the subset has the precursors in ascending order with their fragments
    assert_eq!(precursor_idx(&subset), vec![10, 30]);
    assert_eq!(subset.num_fragments(), 5);
    let precursor = subset.get_precursor(1);
    assert_eq!(precursor.precursor_idx, 30);
    assert_eq!(precursor.fragment_intensity, vec![4.0, 5.0, 6.0]);
    assert!(Arc::ptr_eq(&subset.data, &library.data));
}

#[test]
fn test_subset_by_idx_with_unknown_precursor_is_an_error() {
    // Given: a library with the precursors 10, 20 and 30
    let library = three_precursor_library();

    // When: a subset with precursor 40 is made
    let result = library.subset_by_idx(&[10, 40]);

    // Then: the result is an error
    assert_eq!(
        result.err().unwrap(),
        "1 of 2 precursors are not in the spectral library"
    );
}

#[test]
fn test_subset_by_idx_keeps_the_search_fragment_mz() {
    // Given: a view whose search fragment m/z is the library m/z plus 1
    let library = three_precursor_library();
    let calibrated = SpecLibFlat {
        fragment_mz: Some(FragmentMz {
            offsets: vec![0, 2, 3, 6],
            values: vec![101.0, 111.0, 201.0, 301.0, 311.0, 321.0],
        }),
        ..library
    };

    // When: the subset of precursors 20 and 30 is made
    let subset = calibrated.subset_by_idx(&[20, 30]).unwrap();

    // Then: the precursors keep their search fragment m/z and their library fragment m/z
    assert_eq!(subset.get_precursor(0).fragment_mz, vec![201.0]);
    assert_eq!(
        subset.get_precursor(1).fragment_mz,
        vec![301.0, 311.0, 321.0]
    );
    assert_eq!(
        subset.get_precursor(1).fragment_mz_library,
        vec![300.0, 310.0, 320.0]
    );
}

#[test]
fn test_with_calibration_without_estimators_gives_the_library_values() {
    // Given: a view whose search values differ from the library values
    let library = three_precursor_library();
    let view = SpecLibFlat {
        precursor_rt: vec![9.0; 3],
        precursor_mz: vec![9.0; 3],
        fragment_mz: Some(FragmentMz {
            offsets: vec![0, 2, 3, 6],
            values: vec![1.0; 6],
        }),
        ..library
    };

    // When: the view is calibrated without estimators
    let calibrated = view.with_calibration(None, None, None).unwrap();

    // Then: the search values are the library values
    assert_eq!(calibrated.precursor_rt, vec![0.0, 0.5, 1.0]);
    assert_eq!(calibrated.precursor_mz, vec![300.0, 500.0, 700.0]);
    assert_eq!(calibrated.get_precursor(0).fragment_mz, vec![100.0, 110.0]);
    assert!(!calibrated.is_rt_calibrated() && !calibrated.is_precursor_mz_calibrated());
}

#[test]
fn test_with_calibration_applies_the_estimators_to_the_library_values() {
    // Given: a view of precursors 20 and 30, and an estimator fitted on a shift of 1
    let view = three_precursor_library().subset_by_idx(&[20, 30]).unwrap();
    let input: Vec<f32> = (0..200).map(|i| i as f32 * 5.0).collect();
    let target: Vec<f32> = input.iter().map(|&x| x + 1.0).collect();
    let estimator = crate::calibration::CalibrationEstimator::fitted(2, &input, &target);

    // When: the view is calibrated with the estimator for all search values
    let calibrated = view
        .with_calibration(Some(&estimator), Some(&estimator), Some(&estimator))
        .unwrap();

    // Then: each search value is the prediction for its library value
    let predict = |values: &[f32]| estimator.predict_values(values).unwrap();
    assert_eq!(calibrated.precursor_rt, predict(&[0.5, 1.0]));
    assert_eq!(calibrated.precursor_mz, predict(&[500.0, 700.0]));
    assert_eq!(calibrated.get_precursor(0).fragment_mz, predict(&[200.0]));
    assert_eq!(
        calibrated.get_precursor(1).fragment_mz,
        predict(&[300.0, 310.0, 320.0])
    );
    assert_relative_eq!(calibrated.precursor_mz[0], 501.0, epsilon = 0.1);
    assert!(calibrated.is_rt_calibrated() && calibrated.is_precursor_mz_calibrated());
    assert!(calibrated.subset_by_idx(&[30]).unwrap().is_rt_calibrated());
    assert!(!view.is_rt_calibrated() && !view.is_precursor_mz_calibrated());
}

/// The three precursors with two isotope abundances each: precursor 10 has (0.1, 0.01), 20 has (0.2, 0.02)
/// and 30 has (0.3, 0.03).
fn three_precursor_library_with_isotopes() -> SpecLibFlat {
    let columns = three_precursor_columns()
        .with_isotopes(&[vec![0.3, 0.1, 0.2], vec![0.03, 0.01, 0.02]])
        .unwrap();
    SpecLibFlat::new(columns).unwrap()
}

#[test]
fn test_isotopes_stay_with_their_precursor_when_the_columns_are_sorted() {
    // Given: columns in the order 30, 10, 20 with isotope abundances
    // When: the library is built, which sorts the precursors by precursor_idx
    let library = three_precursor_library_with_isotopes();

    // Then: each precursor has its own abundances and charge
    assert!(library.has_isotopes());
    let isotopes = library.get_precursor(0).isotopes.unwrap();
    assert_eq!(isotopes.abundance, vec![0.1, 0.01]);
    assert_eq!(isotopes.charge, 1);
    assert_eq!(
        library.get_precursor(2).isotopes.unwrap().abundance,
        vec![0.3, 0.03]
    );
}

#[test]
fn test_without_isotope_columns_the_precursors_have_no_isotopes() {
    let library = three_precursor_library();

    assert!(!library.has_isotopes());
    assert!(library.get_precursor(0).isotopes.is_none());
}

#[test]
fn test_with_isotopes_with_a_short_column_is_an_error() {
    let result = three_precursor_columns().with_isotopes(&[vec![1.0, 1.0]]);

    assert_eq!(
        result.unwrap_err(),
        "The precursor column 'i_0' has 2 values, expected 3"
    );
}

#[test]
fn test_isotopes_are_extracted_at_the_calibrated_precursor_mz() {
    // Given: an estimator fitted on a shift of 1
    let input: Vec<f32> = (0..200).map(|i| i as f32 * 5.0).collect();
    let target: Vec<f32> = input.iter().map(|&x| x + 1.0).collect();
    let estimator = crate::calibration::CalibrationEstimator::fitted(2, &input, &target);
    let view = three_precursor_library_with_isotopes();

    // When: the precursor m/z is calibrated
    let calibrated = view.with_calibration(None, Some(&estimator), None).unwrap();

    // Then: the precursor m/z, at which the MS1 isotopes are extracted, is the search m/z
    let ms1_mz = |library: &SpecLibFlat, index: usize| {
        let precursor = library.get_precursor(index);
        assert!(precursor.isotopes.is_some());
        precursor.mz
    };
    assert_eq!(ms1_mz(&view, 1), view.precursor_mz[1]);
    assert_eq!(ms1_mz(&calibrated, 1), calibrated.precursor_mz[1]);
    assert_relative_eq!(
        ms1_mz(&calibrated, 1),
        view.precursor_mz[1] + 1.0,
        epsilon = 0.2
    );
}

/// Path in the temporary directory that is unique for this test process and `name`.
fn temp_hdf_path(name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("speclib_flat_{}_{name}.hdf", std::process::id()))
}

/// The columns of a dataframe group, written like alphabase does: chunked, with shuffle and LZF
/// compression. The column named `skip` is not written.
struct DataframeWriter<'a> {
    group: hdf5_pure::GroupBuilder,
    skip: Option<&'a str>,
}

impl DataframeWriter<'_> {
    fn column<T: hdf5_pure::H5Element>(&mut self, name: &str, values: &[T]) {
        if self.skip == Some(name) {
            return;
        }
        self.group
            .create_dataset(name)
            .with_data(values)
            .with_chunks(&[values.len().max(1) as u64])
            .with_shuffle()
            .with_lzf();
    }
}

/// Writes the columns of `three_precursor_columns` with the column types that alphabase uses.
fn write_three_precursor_hdf(path: &std::path::Path) {
    write_three_precursor_hdf_without(path, None);
}

/// `write_three_precursor_hdf` without the column `skip`.
fn write_three_precursor_hdf_without(path: &std::path::Path, skip: Option<&str>) {
    let mut file = hdf5_pure::FileBuilder::new();
    let mut library = file.create_group("library");
    let mut precursors = DataframeWriter {
        group: library.create_group("precursor_df"),
        skip,
    };
    precursors.column("precursor_idx", &[30i64, 10, 20]);
    precursors.column("mz_library", &[700.0f64, 300.0, 500.0]);
    precursors.column("rt_library", &[1.0f64, 0.0, 0.5]);
    precursors.column("nAA", &[7i64, 8, 9]);
    precursors.column("charge", &[3i64, 1, 2]);
    precursors.column("decoy", &[1i8, 0, 0]);
    precursors.column("elution_group_idx", &[5i64, 5, 6]);
    precursors.column("channel", &[0i64, 0, 4]);
    precursors.column("flat_frag_start_idx", &[3i64, 0, 2]);
    precursors.column("flat_frag_stop_idx", &[6i64, 2, 3]);
    // alphabase writes more columns than a flat library needs
    precursors.column("mobility_library", &[0.0f64; 3]);

    let mut fragments = DataframeWriter {
        group: library.create_group("fragment_df"),
        skip,
    };
    fragments.column("mz_library", &[100.0f64, 110.0, 200.0, 300.0, 310.0, 320.0]);
    fragments.column("intensity", &[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]);
    fragments.column("cardinality", &[1u8; 6]);
    fragments.column("charge", &[1u8, 1, 2, 1, 1, 2]);
    fragments.column("loss_type", &[0i16; 6]);
    fragments.column("number", &[1u32, 2, 3, 4, 5, 6]);
    fragments.column("position", &[0u32, 1, 2, 3, 4, 5]);
    fragments.column(
        "type",
        &[
            FragmentType::B as i8,
            FragmentType::Y as i8,
            FragmentType::B as i8,
            FragmentType::Y as i8,
            FragmentType::B as i8,
            FragmentType::Y as i8,
        ],
    );
    library.add_group(precursors.group.finish());
    library.add_group(fragments.group.finish());
    file.add_group(library.finish());
    file.write(path).unwrap();
}

#[test]
fn test_read_flat_hdf_gives_the_same_library_as_new() {
    // Given: a flat HDF file of the three-precursor columns, written like alphabase writes it
    let path = temp_hdf_path("same_library");
    write_three_precursor_hdf(&path);

    // When: the file is read
    let library = read_flat_hdf(&path).unwrap();
    std::fs::remove_file(&path).unwrap();

    // Then: the library is the same as the library from the columns, with the mobility of 0 (none) that
    // alphabase writes for a library without mobility
    let expected = SpecLibFlat::new(LibraryColumns {
        precursor_mobility_library: vec![0.0; 3],
        ..three_precursor_columns()
    })
    .unwrap();
    assert_eq!(library.data, expected.data);
    assert_eq!(library.precursor_mz, expected.precursor_mz);
    assert_eq!(library.precursor_rt, expected.precursor_rt);
}

#[test]
fn test_read_flat_hdf_with_missing_column_is_an_error() {
    // Given: a flat HDF file without the precursor channels
    let path = temp_hdf_path("missing_column");
    write_three_precursor_hdf_without(&path, Some("channel"));

    // When: the file is read
    let result = read_flat_hdf(&path);
    std::fs::remove_file(&path).unwrap();

    // Then: the error names the missing column
    let error = result.err().unwrap();
    assert!(error.contains("Column 'channel' not found"), "{error}");
}

#[test]
fn test_read_flat_hdf_reads_a_library_written_by_alphabase() {
    // Given: a flat library of 50 precursors with 12 fragments each, written by alphabase `SpecLibFlat.save_hdf`
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/speclib_flat_alphabase.hdf");

    // When: the file is read
    let library = read_flat_hdf(&path).unwrap();

    // Then: all precursors and fragments are read with the values that alphabase loads
    assert_eq!(library.num_precursors(), 50);
    assert_eq!(library.num_fragments(), 600);
    let data = &library.data;
    assert_eq!(data.precursor_idx, (0..50).collect::<Vec<u32>>());

    let precursor = library.get_precursor(0);
    assert_relative_eq!(precursor.mz_library, 365.870_83, epsilon = 1e-3);
    assert_relative_eq!(precursor.rt_library, 0.147_39, epsilon = 1e-5);
    assert_eq!(precursor.naa, 9);
    assert_eq!(precursor.fragment_mz_library.len(), 12);

    assert_relative_eq!(
        data.precursor_mz_library
            .iter()
            .map(|&mz| mz as f64)
            .sum::<f64>(),
        44_003.758,
        epsilon = 1e-2
    );
    assert_relative_eq!(
        data.fragment_intensity
            .iter()
            .map(|&i| i as f64)
            .sum::<f64>(),
        536.216_8,
        epsilon = 1e-3
    );
    assert_eq!(data.fragment_mz_library[0], 58.028_74);
    assert_eq!(data.annotation_column(0..2, |a| a.charge), [1, 2]);
    assert_eq!(
        data.annotation_column(0..3, |a| a.fragment_type),
        [98, 98, 121]
    );
}

#[test]
fn test_precursor_view_is_found_by_precursor_idx_after_sorting() {
    // Given: a library whose precursors are not in precursor_idx order, with two ions each
    let lib = SpecLibFlat::new(
        LibraryColumns {
            precursor_idx: vec![20, 10],
            precursor_mz_library: vec![600.0, 500.0],
            precursor_rt_library: vec![30.0, 20.0],
            precursor_naa: vec![12, 10],
            precursor_elution_group_idx: vec![7, 7],
            flat_frag_start_idx: vec![2, 0],
            flat_frag_stop_idx: vec![4, 2],
            fragment_mz_library: vec![300.0, 400.0, 350.0, 450.0],
            fragment_intensity: vec![1.0, 2.0, 3.0, 4.0],
            fragment_cardinality: vec![1; 4],
            fragment_charge: vec![1, 2, 1, 2],
            fragment_loss_type: vec![Loss::NONE; 4],
            fragment_number: vec![2, 3, 4, 5],
            fragment_position: vec![2, 3, 4, 5],
            fragment_type: vec![
                FragmentType::Y,
                FragmentType::B,
                FragmentType::Y,
                FragmentType::B,
            ],
            ..LibraryColumns::default()
        }
        .with_default_annotations(),
    )
    .unwrap();

    // When: the elution group members of precursor 20 are looked up
    let members: Vec<_> = lib.elution_group_members(20).collect();
    let view = members.iter().find(|m| m.precursor_idx == 20).unwrap();

    // Then: its ions are the last two library ions, and an unknown precursor_idx has no members
    assert_eq!(view.precursor_idx, 20);
    assert_eq!(view.fragment_mz_library, &[350.0, 450.0]);
    assert_eq!(view.fragment_intensity, &[3.0, 4.0]);
    assert_eq!([view.fragment_charge(0), view.fragment_charge(1)], [1, 2]);
    assert_eq!([view.fragment_number(0), view.fragment_number(1)], [4, 5]);
    assert_eq!(
        [view.fragment_type(0), view.fragment_type(1)],
        [FragmentType::Y, FragmentType::B]
    );
    assert_eq!(lib.elution_group_members(15).count(), 0);
}

/// A library of precursors 0, 1 and 2 with one fragment each, in `elution_groups`
fn library_in_elution_groups(elution_groups: Vec<usize>) -> SpecLibFlat {
    SpecLibFlat::new(
        LibraryColumns {
            precursor_idx: vec![0, 1, 2],
            precursor_mz_library: vec![500.0, 600.0, 700.0],
            precursor_rt_library: vec![20.0; 3],
            precursor_naa: vec![10; 3],
            precursor_elution_group_idx: elution_groups,
            flat_frag_start_idx: vec![0, 1, 2],
            flat_frag_stop_idx: vec![1, 2, 3],
            fragment_mz_library: vec![300.0; 3],
            fragment_intensity: vec![1.0; 3],
            fragment_cardinality: vec![1; 3],
            fragment_charge: vec![1; 3],
            fragment_loss_type: vec![Loss::NONE; 3],
            fragment_number: vec![2; 3],
            fragment_position: vec![2; 3],
            fragment_type: vec![FragmentType::Y; 3],
            ..LibraryColumns::default()
        }
        .with_default_annotations(),
    )
    .unwrap()
}

/// The `precursor_idx` of the elution group members of precursors 0, 1 and 2
fn members_of_each(lib: &SpecLibFlat) -> Vec<Vec<usize>> {
    (0..3)
        .map(|i| {
            lib.elution_group_members(i)
                .map(|m| m.precursor_idx)
                .collect()
        })
        .collect()
}

#[test]
fn test_elution_group_members_need_not_be_sorted() {
    // Given: precursors 0 and 2 in elution group 9, and precursor 1 in elution group 4
    let lib = library_in_elution_groups(vec![9, 4, 9]);

    // When: the elution group members of each precursor are looked up
    let members = members_of_each(&lib);

    // Then: precursors 0 and 2 share a group, and precursor 1 is alone in its group
    assert_eq!(members, vec![vec![0, 2], vec![1], vec![0, 2]]);
}

#[test]
fn test_elution_group_members_include_precursors_outside_the_view() {
    // Given: precursors 0 and 2 in one elution group, and a view without precursor 2
    let lib = library_in_elution_groups(vec![9, 4, 9]);
    let view = lib.subset_by_idx(&[0, 1]).unwrap();

    // When: the elution group members are looked up in the view
    let members = members_of_each(&view);

    // Then: the members come from the whole library
    assert_eq!(members, vec![vec![0, 2], vec![1], vec![0, 2]]);
}

mod mobility {
    use super::*;

    /// The library of `three_precursor_columns` with the mobility column `mobility`, given in the column order
    /// of the precursors 30, 10, 20.
    fn library(mobility: Vec<f32>) -> Result<SpecLibFlat, String> {
        SpecLibFlat::new(LibraryColumns {
            precursor_mobility_library: mobility,
            ..three_precursor_columns()
        })
    }

    /// The mobility of the precursors 10, 20 and 30 of `library`.
    fn mobility_by_precursor_idx(library: &SpecLibFlat) -> Vec<f32> {
        (0..3).map(|i| library.get_precursor(i).mobility).collect()
    }

    #[test]
    fn test_mobility_is_matched_to_its_precursor() {
        // Given / When: the mobility column in the column order 30, 10, 20
        let library = library(vec![1.3, 1.1, 1.2]).unwrap();

        // Then: each precursor has its mobility after the sorting by precursor_idx
        assert_eq!(mobility_by_precursor_idx(&library), vec![1.1, 1.2, 1.3]);
        assert_eq!(
            library
                .get_precursor_filtered(0, true, false, false, 10)
                .mobility,
            1.1
        );
    }

    #[test]
    fn test_without_the_column_or_with_zero_or_nan_there_is_no_mobility() {
        // Given / When: a library without the mobility column, and one with 0 and NaN for two precursors
        let without = library(Vec::new()).unwrap();
        let some = library(vec![0.0, f32::NAN, 1.2]).unwrap();

        // Then: those precursors have no mobility (NaN)
        assert!(mobility_by_precursor_idx(&without)
            .iter()
            .all(|m| m.is_nan()));
        let mobility = mobility_by_precursor_idx(&some);
        assert!(mobility[0].is_nan());
        assert_eq!(mobility[1], 1.2);
        assert!(mobility[2].is_nan());
    }

    #[test]
    fn test_invalid_mobility_is_an_error() {
        // Given / When / Then: a negative or infinite mobility, or a column of another length
        for mobility in [
            vec![1.3, -1.0, 1.2],
            vec![1.3, f32::INFINITY, 1.2],
            vec![1.3, 1.1],
        ] {
            assert!(library(mobility).is_err());
        }
    }
}
