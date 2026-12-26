use super::utils::{
    calculate_correlation_safe, calculate_fwhm_rt, calculate_hyperscore,
    calculate_longest_ion_series, correlation_axis_0, intensity_ion_series, median_axis_0,
    normalize_profiles, profile_apex,
};
use crate::constants::FragmentType;
use numpy::ndarray::{arr1, arr2, Array1, Array2};

#[test]
fn test_median_axis_0_basic() {
    let array = arr2(&[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]);

    let result = median_axis_0(&array);
    assert_eq!(result, vec![4.0, 5.0, 6.0]);
}

#[test]
fn test_median_axis_0_even_rows() {
    let array = arr2(&[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]]);

    let result = median_axis_0(&array);
    assert_eq!(result, vec![4.0, 5.0]); // (3+5)/2, (4+6)/2
}

#[test]
fn test_median_axis_0_odd_rows() {
    let array = arr2(&[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]);

    let result = median_axis_0(&array);
    assert_eq!(result, vec![3.0, 4.0]); // middle value
}

#[test]
fn test_normalize_profiles_basic() {
    let array = arr2(&[
        [1.0, 2.0, 3.0, 4.0, 5.0],
        [2.0, 4.0, 6.0, 8.0, 10.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
    ]);

    let result = normalize_profiles(&array, 1);

    // First row: center is 3.0, window [2,3,4] = 3.0, so normalized by 3.0
    assert_eq!(result[[0, 0]], 1.0 / 3.0);
    assert_eq!(result[[0, 1]], 2.0 / 3.0);
    assert_eq!(result[[0, 2]], 3.0 / 3.0);
    assert_eq!(result[[0, 3]], 4.0 / 3.0);
    assert_eq!(result[[0, 4]], 5.0 / 3.0);

    // Second row: center is 6.0, window [4,6,8] = 6.0, so normalized by 6.0
    assert_eq!(result[[1, 0]], 2.0 / 6.0);
    assert_eq!(result[[1, 1]], 4.0 / 6.0);
    assert_eq!(result[[1, 2]], 6.0 / 6.0);
    assert_eq!(result[[1, 3]], 8.0 / 6.0);
    assert_eq!(result[[1, 4]], 10.0 / 6.0);

    // Third row: center intensity is 0, so should remain zeros
    for j in 0..5 {
        assert_eq!(result[[2, j]], 0.0);
    }
}

#[test]
fn test_normalize_profiles_edge_cases() {
    let array = arr2(&[
        [1.0, 2.0], // Only 2 columns, center is 1
        [3.0, 4.0],
    ]);

    let result = normalize_profiles(&array, 1);

    // With center_dilations=1, window should be [1,2] for first row
    // Mean is 1.5, so normalized by 1.5
    assert_eq!(result[[0, 0]], 1.0 / 1.5);
    assert_eq!(result[[0, 1]], 2.0 / 1.5);

    // Second row: window [3,4], mean is 3.5
    assert_eq!(result[[1, 0]], 3.0 / 3.5);
    assert_eq!(result[[1, 1]], 4.0 / 3.5);
}

#[test]
fn test_normalize_profiles_zero_center() {
    let array = arr2(&[
        [1.0, 0.0, 3.0], // Center is 0
        [1.0, 2.0, 3.0], // Center is 2
    ]);

    let result = normalize_profiles(&array, 0); // center_dilations=0, only center point

    // First row: center is 0, so should remain unchanged (all zeros)
    for j in 0..3 {
        assert_eq!(result[[0, j]], 0.0);
    }

    // Second row: center is 2, so normalized by 2
    assert_eq!(result[[1, 0]], 1.0 / 2.0);
    assert_eq!(result[[1, 1]], 2.0 / 2.0);
    assert_eq!(result[[1, 2]], 3.0 / 2.0);
}

#[test]
fn test_correlation_axis_0_basic() {
    let median_profile = vec![1.0, 2.0, 3.0];
    let dense_xic = arr2(&[
        [1.0, 2.0, 3.0], // Perfect correlation
        [2.0, 4.0, 6.0], // Perfect correlation (scaled)
        [3.0, 2.0, 1.0], // Perfect negative correlation
        [0.0, 0.0, 0.0], // All zeros
    ]);

    let result = correlation_axis_0(&median_profile, &dense_xic);

    // First row: perfect positive correlation
    assert!((result[0] - 1.0).abs() < 1e-6);

    // Second row: perfect positive correlation (scaled)
    assert!((result[1] - 1.0).abs() < 1e-6);

    // Third row: perfect negative correlation
    assert!((result[2] - (-1.0)).abs() < 1e-6);

    // Fourth row: all zeros, should return 0
    assert_eq!(result[3], 0.0);
}

#[test]
fn test_correlation_axis_0_edge_cases() {
    let median_profile = vec![1.0, 2.0];
    let dense_xic = arr2(&[
        [1.0, 2.0], // Perfect correlation
        [1.0, 1.0], // Constant values
        [0.0, 0.0], // All zeros
    ]);

    let result = correlation_axis_0(&median_profile, &dense_xic);

    // First row: perfect correlation
    assert!((result[0] - 1.0).abs() < 1e-6);

    // Second row: constant values, should return 0
    assert_eq!(result[1], 0.0);

    // Third row: all zeros, should return 0
    assert_eq!(result[2], 0.0);
}

#[test]
fn test_correlation_axis_0_mismatched_lengths() {
    let median_profile = vec![1.0, 2.0, 3.0];
    let dense_xic = arr2(&[
        [1.0, 2.0], // Different length
    ]);

    let result = correlation_axis_0(&median_profile, &dense_xic);

    // Should return 0 for mismatched lengths
    assert_eq!(result[0], 0.0);
}

#[test]
fn test_correlation_standalone() {
    // Test perfect positive correlation
    let x = vec![1.0, 2.0, 3.0];
    let y = vec![2.0, 4.0, 6.0];
    assert!((calculate_correlation_safe(&x, &y) - 1.0).abs() < 1e-6);

    // Test perfect negative correlation
    let x = vec![1.0, 2.0, 3.0];
    let y = vec![3.0, 2.0, 1.0];
    assert!((calculate_correlation_safe(&x, &y) - (-1.0)).abs() < 1e-6);

    // Test zero correlation
    let x = vec![1.0, 2.0, 3.0];
    let y = vec![1.0, 1.0, 1.0];
    assert_eq!(calculate_correlation_safe(&x, &y), 0.0);

    // Test all zeros
    let x = vec![0.0, 0.0, 0.0];
    let y = vec![1.0, 2.0, 3.0];
    assert_eq!(calculate_correlation_safe(&x, &y), 0.0);

    // Test mismatched lengths
    let x = vec![1.0, 2.0, 3.0];
    let y = vec![1.0, 2.0];
    assert_eq!(calculate_correlation_safe(&x, &y), 0.0);
}

#[test]
fn test_hyperscore_calculation() {
    // Test with simple b and y ions
    let fragment_types = vec![
        FragmentType::B,
        FragmentType::Y,
        FragmentType::B,
        FragmentType::Y,
        FragmentType::A,
    ]; // b, y, b, y, a
    let fragment_intensities = vec![100.0, 200.0, 150.0, 250.0, 50.0];
    let matched_mask = vec![true, true, true, true, false]; // last fragment not matched

    let hyperscore = calculate_hyperscore(&fragment_types, &fragment_intensities, &matched_mask);

    // Should be > 0 since we have matched b and y ions
    assert!(hyperscore > 0.0);
    println!("Hyperscore: {}", hyperscore);
}

#[test]
fn test_hyperscore_no_matches() {
    let fragment_types = vec![
        FragmentType::B,
        FragmentType::Y,
        FragmentType::B,
        FragmentType::Y,
    ];
    let fragment_intensities = vec![100.0, 200.0, 150.0, 250.0];
    let matched_mask = vec![false, false, false, false]; // no matches

    let hyperscore = calculate_hyperscore(&fragment_types, &fragment_intensities, &matched_mask);

    // Should be 0 since no fragments are matched
    assert_eq!(hyperscore, 0.0);
}

#[test]
fn test_hyperscore_only_b_ions() {
    let fragment_types = vec![FragmentType::B, FragmentType::B, FragmentType::B]; // only b ions
    let fragment_intensities = vec![100.0, 200.0, 150.0];
    let matched_mask = vec![true, true, true];

    let hyperscore = calculate_hyperscore(&fragment_types, &fragment_intensities, &matched_mask);

    // Should be > 0 even with only b ions
    assert!(hyperscore > 0.0);
    println!("B-only hyperscore: {}", hyperscore);
}

#[test]
fn test_hyperscore_only_y_ions() {
    let fragment_types = vec![FragmentType::Y, FragmentType::Y, FragmentType::Y]; // only y ions
    let fragment_intensities = vec![100.0, 200.0, 150.0];
    let matched_mask = vec![true, true, true];

    let hyperscore = calculate_hyperscore(&fragment_types, &fragment_intensities, &matched_mask);

    // Should be > 0 even with only y ions
    assert!(hyperscore > 0.0);
    println!("Y-only hyperscore: {}", hyperscore);
}

#[test]
fn test_hyperscore_mixed_fragment_types() {
    let fragment_types = vec![
        FragmentType::B,
        FragmentType::Y,
        FragmentType::C,
        FragmentType::X,
        FragmentType::B,
        FragmentType::Y,
    ]; // b, y, c, x, b, y
    let fragment_intensities = vec![100.0, 200.0, 50.0, 75.0, 150.0, 250.0];
    let matched_mask = vec![true, true, true, true, true, true];

    let hyperscore = calculate_hyperscore(&fragment_types, &fragment_intensities, &matched_mask);

    // Should only count b and y ions, ignoring other fragment types
    assert!(hyperscore > 0.0);
    println!("Mixed types hyperscore: {}", hyperscore);
}

#[test]
fn test_hyperscore_manual_calculation() {
    // Test case with known values to verify MSFragger formula implementation
    // hyperscore = log(Nb! * Ny! * sum(Ib,i) * sum(Iy,i))

    let fragment_types = vec![
        FragmentType::B,
        FragmentType::B,
        FragmentType::Y,
        FragmentType::Y,
    ];
    let fragment_intensities = vec![100.0, 200.0, 150.0, 250.0];
    let matched_mask = vec![true, true, true, true];

    let hyperscore = calculate_hyperscore(&fragment_types, &fragment_intensities, &matched_mask);

    // Manual calculation using Stirling's approximation:
    // Nb = 2 (two b-ions matched)
    // Ny = 2 (two y-ions matched)
    // sum(Ib,i) = 100.0 + 200.0 = 300.0
    // sum(Iy,i) = 150.0 + 250.0 = 400.0
    //
    // hyperscore = log(2!) + log(2!) + log(300.0) + log(400.0)
    // Where log(2!) is calculated using Stirling's approximation

    println!("Manual calculation hyperscore: {}", hyperscore);

    // Verify the calculation follows MSFragger formula structure
    // Should be > 0 since we have matched ions with positive intensities
    assert!(hyperscore > 0.0);

    // Verify it's in a reasonable range for this input
    assert!(
        hyperscore > 10.0 && hyperscore < 20.0,
        "Hyperscore {} is outside expected range",
        hyperscore
    );
}

#[test]
fn test_hyperscore_edge_case_single_ion() {
    // Test with single matched ion of each type
    let fragment_types = vec![FragmentType::B, FragmentType::Y];
    let fragment_intensities = vec![50.0, 75.0];
    let matched_mask = vec![true, true];

    let hyperscore = calculate_hyperscore(&fragment_types, &fragment_intensities, &matched_mask);

    // Manual calculation:
    // Nb = 1, Ny = 1
    // sum(Ib,i) = 50.0, sum(Iy,i) = 75.0
    // hyperscore = log(1!) + log(1!) + log(50.0) + log(75.0)
    // Where log(1!) = 0 (exact for factorial of 1)

    let expected = 0.0 + 0.0 + 50.0_f32.ln() + 75.0_f32.ln();
    println!(
        "Single ion hyperscore: {}, Expected: {}",
        hyperscore, expected
    );

    // For 1!, Stirling's approximation introduces some error compared to exact calculation
    // This is expected behavior when using approximation
    println!("Difference: {}", (hyperscore - expected).abs());
    assert!(hyperscore > 0.0);
    assert!(
        hyperscore > 7.0 && hyperscore < 10.0,
        "Hyperscore {} is outside expected range",
        hyperscore
    );
}

#[test]
fn test_longest_ion_series_basic() {
    // Test with continuous b and y series
    let fragment_types = vec![
        FragmentType::B,
        FragmentType::B,
        FragmentType::B, // b1, b2, b3
        FragmentType::Y,
        FragmentType::Y,
        FragmentType::Y, // y1, y2, y3
    ];
    let fragment_numbers = vec![1, 2, 3, 1, 2, 3];
    let matched_mask = vec![true, true, true, true, true, true];

    let (longest_b, longest_y) =
        calculate_longest_ion_series(&fragment_types, &fragment_numbers, &matched_mask);

    assert_eq!(longest_b, 3); // b1, b2, b3 continuous
    assert_eq!(longest_y, 3); // y1, y2, y3 continuous
}

#[test]
fn test_longest_ion_series_gaps() {
    // Test with gaps in the series
    let fragment_types = vec![
        FragmentType::B,
        FragmentType::B,
        FragmentType::B, // b1, b3, b4 (gap at b2)
        FragmentType::Y,
        FragmentType::Y, // y1, y3 (gap at y2)
    ];
    let fragment_numbers = vec![1, 3, 4, 1, 3];
    let matched_mask = vec![true, true, true, true, true];

    let (longest_b, longest_y) =
        calculate_longest_ion_series(&fragment_types, &fragment_numbers, &matched_mask);

    assert_eq!(longest_b, 2); // b3, b4 continuous (longest sequence)
    assert_eq!(longest_y, 1); // y1 and y3 are not continuous
}

#[test]
fn test_longest_ion_series_partial_matches() {
    // Test with some ions not matched
    let fragment_types = vec![
        FragmentType::B,
        FragmentType::B,
        FragmentType::B,
        FragmentType::B, // b1, b2, b3, b4
        FragmentType::Y,
        FragmentType::Y,
        FragmentType::Y, // y1, y2, y3
    ];
    let fragment_numbers = vec![1, 2, 3, 4, 1, 2, 3];
    let matched_mask = vec![true, false, true, true, true, true, false]; // b2 and y3 not matched

    let (longest_b, longest_y) =
        calculate_longest_ion_series(&fragment_types, &fragment_numbers, &matched_mask);

    assert_eq!(longest_b, 2); // b3, b4 continuous (b2 not matched)
    assert_eq!(longest_y, 2); // y1, y2 continuous (y3 not matched)
}

#[test]
fn test_longest_ion_series_no_matches() {
    let fragment_types = vec![FragmentType::B, FragmentType::Y, FragmentType::B];
    let fragment_numbers = vec![1, 1, 2];
    let matched_mask = vec![false, false, false]; // no matches

    let (longest_b, longest_y) =
        calculate_longest_ion_series(&fragment_types, &fragment_numbers, &matched_mask);

    assert_eq!(longest_b, 0);
    assert_eq!(longest_y, 0);
}

#[test]
fn test_longest_ion_series_only_b_ions() {
    let fragment_types = vec![
        FragmentType::B,
        FragmentType::B,
        FragmentType::B,
        FragmentType::B,
    ];
    let fragment_numbers = vec![1, 2, 4, 5]; // b1, b2, gap, b4, b5
    let matched_mask = vec![true, true, true, true];

    let (longest_b, longest_y) =
        calculate_longest_ion_series(&fragment_types, &fragment_numbers, &matched_mask);

    assert_eq!(longest_b, 2); // either b1,b2 or b4,b5
    assert_eq!(longest_y, 0); // no y ions
}

#[test]
fn test_longest_ion_series_only_y_ions() {
    let fragment_types = vec![FragmentType::Y, FragmentType::Y, FragmentType::Y];
    let fragment_numbers = vec![2, 3, 4]; // y2, y3, y4 continuous
    let matched_mask = vec![true, true, true];

    let (longest_b, longest_y) =
        calculate_longest_ion_series(&fragment_types, &fragment_numbers, &matched_mask);

    assert_eq!(longest_b, 0); // no b ions
    assert_eq!(longest_y, 3); // y2, y3, y4 continuous
}

#[test]
fn test_longest_ion_series_unordered_input() {
    // Test with unordered input (function should sort internally)
    let fragment_types = vec![
        FragmentType::B,
        FragmentType::Y,
        FragmentType::B,
        FragmentType::Y,
        FragmentType::B,
    ];
    let fragment_numbers = vec![3, 2, 1, 3, 2]; // b3, y2, b1, y3, b2
    let matched_mask = vec![true, true, true, true, true];

    let (longest_b, longest_y) =
        calculate_longest_ion_series(&fragment_types, &fragment_numbers, &matched_mask);

    assert_eq!(longest_b, 3); // b1, b2, b3 continuous when sorted
    assert_eq!(longest_y, 2); // y2, y3 continuous when sorted
}

#[test]
fn test_longest_ion_series_empty() {
    let fragment_types: Vec<u8> = vec![];
    let fragment_numbers: Vec<u8> = vec![];
    let matched_mask: Vec<bool> = vec![];

    let (longest_b, longest_y) =
        calculate_longest_ion_series(&fragment_types, &fragment_numbers, &matched_mask);

    assert_eq!(longest_b, 0);
    assert_eq!(longest_y, 0);
}

#[test]
fn test_longest_ion_series_mismatched_lengths() {
    let fragment_types = vec![FragmentType::B, FragmentType::Y];
    let fragment_numbers = vec![1, 2, 3]; // wrong length
    let matched_mask = vec![true, true];

    let (longest_b, longest_y) =
        calculate_longest_ion_series(&fragment_types, &fragment_numbers, &matched_mask);

    assert_eq!(longest_b, 0);
    assert_eq!(longest_y, 0);
}

#[test]
fn test_longest_ion_series_decreasing_fragment_numbers() {
    // Test with decreasing fragment numbers (reverse order)
    let fragment_types = vec![
        FragmentType::B,
        FragmentType::B,
        FragmentType::B, // b3, b2, b1 (decreasing order)
        FragmentType::Y,
        FragmentType::Y, // y3, y2, y1 (decreasing order)
    ];
    let fragment_numbers = vec![3, 2, 1, 3, 2];
    let matched_mask = vec![true, true, true, true, true];

    let (longest_b, longest_y) =
        calculate_longest_ion_series(&fragment_types, &fragment_numbers, &matched_mask);

    assert_eq!(longest_b, 3); // b1, b2, b3 continuous when sorted
    assert_eq!(longest_y, 2); // y2, y3 continuous when sorted
}

#[test]
fn test_longest_ion_series_random_order_with_gaps() {
    // Test with randomly ordered fragment numbers containing gaps
    let fragment_types = vec![
        FragmentType::B,
        FragmentType::B,
        FragmentType::B,
        FragmentType::B, // b4, b1, b3, b6 (random order with gap at b2, b5)
        FragmentType::Y,
        FragmentType::Y,
        FragmentType::Y, // y5, y1, y2 (random order with gaps at y3, y4)
    ];
    let fragment_numbers = vec![4, 1, 3, 6, 5, 1, 2];
    let matched_mask = vec![true, true, true, true, true, true, true];

    let (longest_b, longest_y) =
        calculate_longest_ion_series(&fragment_types, &fragment_numbers, &matched_mask);

    assert_eq!(longest_b, 2); // b1,b3 -> gap -> b4 -> gap -> b6, longest is any 2 consecutive (none exist)
                              // Actually: b1 alone, b3,b4 consecutive, b6 alone. Longest = 2 (b3,b4)
    assert_eq!(longest_y, 2); // y1,y2 consecutive, gap, y5 alone. Longest = 2 (y1,y2)
}

#[test]
fn test_longest_ion_series_all_same_number() {
    // Test with duplicate fragment numbers (edge case)
    let fragment_types = vec![
        FragmentType::B,
        FragmentType::B,
        FragmentType::B, // all b2
        FragmentType::Y,
        FragmentType::Y, // all y3
    ];
    let fragment_numbers = vec![2, 2, 2, 3, 3];
    let matched_mask = vec![true, true, true, true, true];

    let (longest_b, longest_y) =
        calculate_longest_ion_series(&fragment_types, &fragment_numbers, &matched_mask);

    assert_eq!(longest_b, 1); // only one unique number (2), so longest sequence is 1
    assert_eq!(longest_y, 1); // only one unique number (3), so longest sequence is 1
}

#[test]
fn test_longest_ion_series_mixed_order_comprehensive() {
    // Comprehensive test with mixed fragment types and numbers in various orders
    let fragment_types = vec![
        FragmentType::B, // b5
        FragmentType::Y, // y1
        FragmentType::B, // b2
        FragmentType::Y, // y4
        FragmentType::B, // b3
        FragmentType::Y, // y2
        FragmentType::B, // b4
        FragmentType::Y, // y3
        FragmentType::B, // b1
    ];
    let fragment_numbers = vec![5, 1, 2, 4, 3, 2, 4, 3, 1];
    let matched_mask = vec![true, true, true, true, true, true, true, true, true];

    let (longest_b, longest_y) =
        calculate_longest_ion_series(&fragment_types, &fragment_numbers, &matched_mask);

    assert_eq!(longest_b, 5); // b1,b2,b3,b4,b5 all continuous when sorted
    assert_eq!(longest_y, 4); // y1,y2,y3,y4 all continuous when sorted
}

#[test]
fn test_longest_ion_series_mz_sorted_fragments() {
    // Test case simulating fragments sorted by m/z (like after the recent change)
    // where fragment numbers may not be in increasing order
    let fragment_types = vec![
        FragmentType::B, // b1 (low m/z)
        FragmentType::Y, // y5 (low m/z)
        FragmentType::B, // b2 (medium m/z)
        FragmentType::Y, // y4 (medium m/z)
        FragmentType::B, // b3 (high m/z)
        FragmentType::Y, // y3 (high m/z)
        FragmentType::B, // b4 (higher m/z)
        FragmentType::Y, // y2 (higher m/z)
        FragmentType::B, // b5 (highest m/z)
        FragmentType::Y, // y1 (highest m/z)
    ];
    // Fragment numbers in decreasing order for y-ions (typical for m/z sorting)
    let fragment_numbers = vec![1, 5, 2, 4, 3, 3, 4, 2, 5, 1];
    let matched_mask = vec![true, true, true, true, true, true, true, true, true, true];

    let (longest_b, longest_y) =
        calculate_longest_ion_series(&fragment_types, &fragment_numbers, &matched_mask);

    assert_eq!(longest_b, 5); // b1,b2,b3,b4,b5 all continuous
    assert_eq!(longest_y, 5); // y1,y2,y3,y4,y5 all continuous
}

#[test]
fn test_hyperscore_inverse_mass_error_basic() {
    use super::utils::calculate_hyperscore_inverse_mass_error;
    use crate::constants::FragmentType;

    // Given: Fragment data with mass errors
    let fragment_types = vec![
        FragmentType::B,
        FragmentType::B,
        FragmentType::Y,
        FragmentType::Y,
    ];
    let fragment_intensities = vec![100.0, 200.0, 150.0, 250.0];
    let matched_mask = vec![true, true, true, true];
    let mass_errors = vec![1.0, 2.0, 0.5, 3.0]; // ppm errors

    // When: Calculating hyperscore with inverse mass error
    let score = calculate_hyperscore_inverse_mass_error(
        &fragment_types,
        &fragment_intensities,
        &matched_mask,
        &mass_errors,
    );

    // Then: Should get non-zero score
    assert!(score > 0.0);
    assert!(score.is_finite());
}

#[test]
fn test_hyperscore_inverse_mass_error_zero_intensity() {
    use super::utils::calculate_hyperscore_inverse_mass_error;
    use crate::constants::FragmentType;

    // Given: Some fragments with zero intensity
    let fragment_types = vec![
        FragmentType::B,
        FragmentType::B,
        FragmentType::Y,
        FragmentType::Y,
    ];
    let fragment_intensities = vec![100.0, 0.0, 150.0, 0.0]; // Two zeros
    let matched_mask = vec![true, true, true, true];
    let mass_errors = vec![1.0, 2.0, 0.5, 3.0];

    // When: Calculating hyperscore
    let score = calculate_hyperscore_inverse_mass_error(
        &fragment_types,
        &fragment_intensities,
        &matched_mask,
        &mass_errors,
    );

    // Then: Should exclude zero intensity fragments
    assert!(score > 0.0);
    // Score should be based on only 1 b-ion and 1 y-ion
}

#[test]
fn test_hyperscore_inverse_mass_error_all_zero_intensity() {
    use super::utils::calculate_hyperscore_inverse_mass_error;
    use crate::constants::FragmentType;

    // Given: All fragments have zero intensity
    let fragment_types = vec![FragmentType::B, FragmentType::Y];
    let fragment_intensities = vec![0.0, 0.0];
    let matched_mask = vec![true, true];
    let mass_errors = vec![1.0, 2.0];

    // When: Calculating hyperscore
    let score = calculate_hyperscore_inverse_mass_error(
        &fragment_types,
        &fragment_intensities,
        &matched_mask,
        &mass_errors,
    );

    // Then: Should return 0
    assert_eq!(score, 0.0);
}

#[test]
fn test_hyperscore_inverse_mass_error_large_errors() {
    use super::utils::calculate_hyperscore_inverse_mass_error;
    use crate::constants::FragmentType;

    // Given: Fragments with very large mass errors
    let fragment_types = vec![FragmentType::B, FragmentType::Y];
    let fragment_intensities = vec![100.0, 100.0];
    let matched_mask = vec![true, true];
    let mass_errors = vec![1000.0, 2000.0]; // Very large errors

    // When: Calculating hyperscore
    let score = calculate_hyperscore_inverse_mass_error(
        &fragment_types,
        &fragment_intensities,
        &matched_mask,
        &mass_errors,
    );

    // Then: Should still produce valid score (weight approaches 1/|error|)
    // Even with very large errors, should produce non-zero score
    assert!(score != 0.0);
    assert!(score.is_finite());
}

#[test]
fn test_hyperscore_inverse_mass_error_small_errors() {
    use super::utils::calculate_hyperscore_inverse_mass_error;
    use crate::constants::FragmentType;

    // Given: Fragments with very small mass errors
    let fragment_types = vec![FragmentType::B, FragmentType::Y];
    let fragment_intensities = vec![100.0, 100.0];
    let matched_mask = vec![true, true];
    let mass_errors = vec![0.01, 0.02]; // Very small errors

    // When: Calculating hyperscore
    let score_small = calculate_hyperscore_inverse_mass_error(
        &fragment_types,
        &fragment_intensities,
        &matched_mask,
        &mass_errors,
    );

    // Compare with large errors
    let mass_errors_large = vec![10.0, 20.0];
    let score_large = calculate_hyperscore_inverse_mass_error(
        &fragment_types,
        &fragment_intensities,
        &matched_mask,
        &mass_errors_large,
    );

    // Then: Small errors should produce higher score
    assert!(score_small > score_large);
}

#[test]
fn test_intensity_ion_series_basic() {
    // Given: Fragment data with mixed types
    let fragment_types = vec![
        FragmentType::B,
        FragmentType::B,
        FragmentType::Y,
        FragmentType::Y,
        FragmentType::A,
    ];
    let fragment_intensities = vec![100.0, 200.0, 150.0, 250.0, 75.0];
    let matched_mask = vec![true, true, true, true, true];

    // When: Calculating intensities for different ion series
    let b_intensity = intensity_ion_series(
        &fragment_types,
        &fragment_intensities,
        &matched_mask,
        FragmentType::B,
    );
    let y_intensity = intensity_ion_series(
        &fragment_types,
        &fragment_intensities,
        &matched_mask,
        FragmentType::Y,
    );

    // Then: Should sum only matching ion types
    assert_eq!(b_intensity, 300.0); // 100.0 + 200.0
    assert_eq!(y_intensity, 400.0); // 150.0 + 250.0
}

#[test]
fn test_intensity_ion_series_edge_cases() {
    let fragment_types = vec![FragmentType::B, FragmentType::Y];
    let fragment_intensities = vec![100.0, 200.0];
    let matched_mask = vec![false, true]; // Only y-ion matched

    // No matches for B-series
    assert_eq!(
        intensity_ion_series(
            &fragment_types,
            &fragment_intensities,
            &matched_mask,
            FragmentType::B
        ),
        0.0
    );
    // Y-series has one match
    assert_eq!(
        intensity_ion_series(
            &fragment_types,
            &fragment_intensities,
            &matched_mask,
            FragmentType::Y
        ),
        200.0
    );

    // Zero intensities should be excluded
    let zero_intensities = vec![0.0, 200.0];
    let all_matched = vec![true, true];
    assert_eq!(
        intensity_ion_series(
            &fragment_types,
            &zero_intensities,
            &all_matched,
            FragmentType::B
        ),
        0.0
    );

    // Empty arrays
    let empty: Vec<u8> = vec![];
    let empty_f32: Vec<f32> = vec![];
    let empty_bool: Vec<bool> = vec![];
    assert_eq!(
        intensity_ion_series(&empty, &empty_f32, &empty_bool, FragmentType::B),
        0.0
    );
}

#[test]
fn test_intensity_ion_series_all_fragment_types() {
    // Given: Fragment data with multiple types
    let fragment_types = vec![
        FragmentType::A,
        FragmentType::B,
        FragmentType::C,
        FragmentType::X,
        FragmentType::Y,
        FragmentType::Z,
    ];
    let fragment_intensities = vec![50.0, 100.0, 75.0, 80.0, 200.0, 60.0];
    let matched_mask = vec![true, true, true, true, true, true];

    // When: Calculating intensity for different fragment types
    let a_intensity = intensity_ion_series(
        &fragment_types,
        &fragment_intensities,
        &matched_mask,
        FragmentType::A,
    );
    let b_intensity = intensity_ion_series(
        &fragment_types,
        &fragment_intensities,
        &matched_mask,
        FragmentType::B,
    );
    let c_intensity = intensity_ion_series(
        &fragment_types,
        &fragment_intensities,
        &matched_mask,
        FragmentType::C,
    );
    let x_intensity = intensity_ion_series(
        &fragment_types,
        &fragment_intensities,
        &matched_mask,
        FragmentType::X,
    );
    let y_intensity = intensity_ion_series(
        &fragment_types,
        &fragment_intensities,
        &matched_mask,
        FragmentType::Y,
    );
    let z_intensity = intensity_ion_series(
        &fragment_types,
        &fragment_intensities,
        &matched_mask,
        FragmentType::Z,
    );

    // Then: Should return correct intensities for each type
    assert_eq!(a_intensity, 50.0);
    assert_eq!(b_intensity, 100.0);
    assert_eq!(c_intensity, 75.0);
    assert_eq!(x_intensity, 80.0);
    assert_eq!(y_intensity, 200.0);
    assert_eq!(z_intensity, 60.0);
}

#[test]
fn test_intensity_ion_series_no_matches() {
    // Given: Fragment data with no matches for target type
    let fragment_types = vec![FragmentType::B, FragmentType::Y, FragmentType::A];
    let fragment_intensities = vec![100.0, 200.0, 50.0];
    let matched_mask = vec![true, true, true];

    // When: Calculating intensity for a type that doesn't exist
    let c_intensity = intensity_ion_series(
        &fragment_types,
        &fragment_intensities,
        &matched_mask,
        FragmentType::C,
    );

    // Then: Should return 0
    assert_eq!(c_intensity, 0.0);
}

/// The FWHM of `profile` at its apex, with the RT of its first cycle at `rt[cycle_start]`
fn fwhm(profile: &[f32], cycle_start: usize, rt: &Array1<f32>) -> f32 {
    calculate_fwhm_rt(
        profile,
        profile_apex(profile, 0),
        &rt.to_vec()[cycle_start..],
    )
}

#[test]
fn test_calculate_fwhm_rt_basic() {
    // Given: Simple XIC profile with clear peak
    let xic_profile = vec![0.0, 50.0, 100.0, 50.0, 0.0]; // Triangular peak
    let cycle_start_idx = 10;
    let rt_values = arr1(&[
        0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0,
    ]);

    // When: Calculating FWHM
    let fwhm = fwhm(&xic_profile, cycle_start_idx, &rt_values);

    // Then: Should return reasonable FWHM value
    assert!(fwhm > 0.0);
    assert!(fwhm < 5.0); // Should be within reasonable range
}

#[test]
fn test_calculate_fwhm_rt_empty_profile() {
    // Given: Empty XIC profile
    let xic_profile = vec![];
    let cycle_start_idx = 0;
    let rt_values = arr1(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);

    // When: Calculating FWHM
    let fwhm = fwhm(&xic_profile, cycle_start_idx, &rt_values);

    // Then: Should return 0
    assert_eq!(fwhm, 0.0);
}

#[test]
fn test_calculate_fwhm_rt_interpolates_between_cycles() {
    // Given: symmetric peak whose half-max (5.0) falls halfway between cycles
    let xic_profile = vec![0.0, 10.0, 0.0];
    let cycle_start_idx = 0;
    let rt_values = arr1(&[0.0, 1.0, 2.0]);

    // When
    let fwhm = fwhm(&xic_profile, cycle_start_idx, &rt_values);

    // Then: crossings interpolated at rt=0.5 and rt=1.5 -> width 1.0
    assert!((fwhm - 1.0).abs() < 1e-6);
}

#[test]
fn test_calculate_fwhm_rt_off_center_apex() {
    // Given: apex is not at the center of the profile
    let xic_profile = vec![0.0, 100.0, 50.0, 0.0, 0.0];
    let cycle_start_idx = 0;
    let rt_values = arr1(&[0.0, 1.0, 2.0, 3.0, 4.0]);

    // When
    let fwhm = fwhm(&xic_profile, cycle_start_idx, &rt_values);

    // Then: half-max 50; left crossing interpolated at rt=0.5, right crossing at rt=2.0
    assert!((fwhm - 1.5).abs() < 1e-6);
}

#[test]
fn test_calculate_fwhm_rt_asymmetric_peak() {
    // Given: sharp rise, slow decay -> flanks measured independently
    let xic_profile = vec![0.0, 100.0, 100.0, 50.0, 0.0];
    let cycle_start_idx = 0;
    let rt_values = arr1(&[0.0, 1.0, 2.0, 3.0, 4.0]);

    // When
    let fwhm = fwhm(&xic_profile, cycle_start_idx, &rt_values);

    // Then: apex at idx 1 (or 2, equal); left crossing at rt=0.5, right crossing at rt=3.0
    assert!((fwhm - 2.5).abs() < 1e-6);
}

#[test]
fn test_calculate_fwhm_rt_no_crossing_clamps_to_window() {
    // Given: profile never falls to half maximum
    let xic_profile = vec![80.0, 100.0, 90.0];
    let cycle_start_idx = 2;
    let rt_values = arr1(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);

    // When
    let fwhm = fwhm(&xic_profile, cycle_start_idx, &rt_values);

    // Then: both flanks clamp to the profile edges -> full window width (rt[4]-rt[2])
    assert!((fwhm - 2.0).abs() < 1e-6);
}

#[test]
fn test_calculate_ion_coverage_features_ion_lengths() {
    use super::ion_coverage::calculate_ion_coverage_features;
    let fragment_numbers = [2u8, 3, 6, 8];
    let correlations = [0.9f32, 0.2, 0.8, 0.6];
    let intensities = [10.0f32, 10.0, 30.0, 50.0];
    let types = [
        FragmentType::B,
        FragmentType::Y,
        FragmentType::Y,
        FragmentType::Y,
    ];

    let (features, _) = calculate_ion_coverage_features(
        &[1.0f32; 4],
        &intensities,
        &correlations,
        &types,
        &fragment_numbers,
        &[1u8; 4],
        10,
        12,
    );

    // co-eluting fragments: numbers 2, 6 and 8 of a 10-residue peptide
    assert!((features.ion_position_mean - (0.2 + 0.6 + 0.8) / 3.0).abs() < 1e-6);
    assert_eq!(features.num_over_50_b_short, 1.0);
    assert_eq!(features.num_over_50_y_mid, 1.0);
    assert_eq!(features.num_over_50_y_long, 1.0);
    // the short ions b2 and y3 carry 20 of 100
    assert!((features.short_ion_intensity_share - 0.2).abs() < 1e-6);
    assert!((features.lib_share_over_50 - 0.75).abs() < 1e-6);
}

#[test]
fn test_calculate_ion_coverage_features_without_signal() {
    use super::ion_coverage::{calculate_ion_coverage_features, IonCoverageFeatures};
    let (features, _) = calculate_ion_coverage_features(
        &[1.0f32, 1.0],
        &[0.0f32, 0.0],
        &[0.0f32, 0.0],
        &[FragmentType::Y; 2],
        &[4u8, 7],
        &[1u8, 1],
        9,
        12,
    );

    assert_eq!(features, IonCoverageFeatures::default());
}

#[test]
fn test_calculate_ion_coverage_features() {
    use super::ion_coverage::calculate_ion_coverage_features;
    let library = [4.0f32, 2.0, 1.0, 1.0];
    let observed = [8.0f32, 4.0, 0.0, 2.0];
    let correlations = [0.75f32, 0.625, 0.0, 0.25];
    let types = [
        FragmentType::Y,
        FragmentType::B,
        FragmentType::Y,
        FragmentType::Y,
    ];
    let numbers = [9u8, 2, 5, 3];
    let charges = [1u8, 1, 2, 2];

    let (features, _) = calculate_ion_coverage_features(
        &library,
        &observed,
        &correlations,
        &types,
        &numbers,
        &charges,
        12,
        12,
    );

    assert!((features.xic_libweighted - 0.5625).abs() < 1e-6);
    assert!((features.xic_obsweighted - 9.0 / 14.0).abs() < 1e-6);
    // co-eluting: the y9 (long) and the b2 (short)
    assert_eq!(features.num_over_50_y_long, 1.0);
    assert_eq!(features.num_over_50_b_short, 1.0);
    assert_eq!(
        features.num_over_50_b_long + features.num_over_50_y_short + features.num_over_50_y_mid,
        0.0
    );
    assert!((features.lib_share_over_50 - 0.75).abs() < 1e-6);
    // neither doubly charged fragment (y5 without signal, y3 at 0.25) co-elutes
    assert_eq!(features.num_over_50_z2, 0.0);
}

#[test]
fn test_calculate_ion_coverage_features_ion_evidence_in_intensity_rank_order() {
    use super::ion_coverage::calculate_ion_coverage_features;
    // scored in m/z order; the library intensity ranks order them by intensity
    let library = [1.0f32, 4.0, 2.0, 1.0];
    let observed = [0.0f32, 8.0, 4.0, 2.0];
    let correlations = [0.0f32, 0.75, 0.625, -0.25];

    let (_, evidence) = calculate_ion_coverage_features(
        &library,
        &observed,
        &correlations,
        &[
            FragmentType::B,
            FragmentType::Y,
            FragmentType::B,
            FragmentType::Y,
        ],
        &[2, 9, 2, 3],
        &[1, 1, 1, 1],
        12,
        12,
    );

    let shares: Vec<f32> = evidence.iter().map(|e| e.library_share).collect();
    assert_eq!(shares, vec![0.5, 0.25, 0.125, 0.125]);
    assert_eq!(evidence[0].bin, 75);
    assert_eq!(evidence[1].bin, 62);
    assert!(evidence[0].positive && evidence[1].positive);
    // a hit with a negative correlation is no positive hit, no signal is no hit
    assert!(evidence[3].hit && !evidence[3].positive);
    assert!(!evidence[2].hit);
    // y9 at rank 0, b2 at rank 1 and the b2 at rank 2 share a rank group: only ion class and rank group count
    assert_ne!(evidence[0].class, evidence[1].class);
    assert_eq!(evidence[1].class, evidence[2].class);
}

#[test]
fn test_ion_noise_model_fisher() {
    use super::ion_coverage::{IonEvidence, IonNoiseModel};
    use rayon::prelude::*;
    let fragment = |bin: u8, hit: bool, positive: bool, library_share: f32| IonEvidence {
        class: 0,
        bin,
        hit,
        positive,
        library_share,
    };
    // class 0: four fragments, two positive hits at bins 10 and 90
    let noise = vec![
        vec![
            fragment(10, true, true, 0.5),
            fragment(0, false, false, 0.5),
        ],
        vec![
            fragment(90, true, true, 0.5),
            fragment(0, false, false, 0.5),
        ],
    ];
    let model = IonNoiseModel::fit(noise.par_iter().map(|e| e.as_slice()), 1);

    // hit rate 0.5 times the share of hits at bin 90 or above (0.5)
    let weighted = model.fisher(&[fragment(90, true, true, 0.5)]);
    assert!((weighted - 0.5 * 4f32.ln()).abs() < 1e-6);

    // no noise hit correlates this well: the chance is floored
    let floored = model.fisher(&[fragment(95, true, true, 1.0)]);
    assert!((floored - 1e4f32.ln()).abs() < 1e-4);

    // only positive hits add surprise
    assert_eq!(
        model.fisher(&[
            fragment(90, true, false, 1.0),
            fragment(0, false, false, 1.0)
        ]),
        0.0
    );
}

#[test]
fn test_calculate_library_agreement_features() {
    use super::library_agreement::calculate_library_agreement_features;
    let types = [
        FragmentType::B,
        FragmentType::Y,
        FragmentType::Y,
        FragmentType::Y,
        FragmentType::B,
        FragmentType::Y,
    ];
    let library = [1.0f32, 4.0, 2.0, 1.0, 1.0, 1.0];
    let correlations = [0.9f32, 0.95, 0.8, 0.1, 0.0, -0.2];
    let observed = [1.0f32, 4.0, 2.0, 1.0, 1.0, 1.0];
    let xic = Array2::from_shape_fn((6, 1), |(i, _)| observed[i]);

    let features = calculate_library_agreement_features(
        &xic,
        &[1.0],
        profile_apex(&[1.0], 0),
        &library,
        &observed,
        &correlations,
        &types,
    );

    assert!(features.log_ratio_std.abs() < 1e-6);
    assert!((features.y_intensity_correlation - 1.0).abs() < 1e-6);
    assert!((features.lib_cosine_over_50 - 1.0).abs() < 1e-5);
    assert!((features.ent_sim - 1.0).abs() < 1e-6);
}

#[test]
fn test_lib_cosine_over_50_uses_only_coeluting_fragments() {
    use super::library_agreement::calculate_library_agreement_features;
    let xic = arr2(&[
        [0.0, 4.0, 8.0, 4.0, 0.0],
        [0.0, 2.0, 4.0, 2.0, 0.0],
        [0.0, 1.0, 2.0, 1.0, 0.0],
        [50.0, 0.0, 0.0, 0.0, 50.0],
    ]);
    let profile = [0.0, 0.5, 1.0, 0.5, 0.0];
    let library = [4.0f32, 2.0, 1.0, 9.0];
    let observed: Vec<f32> = (0..4).map(|i| xic.row(i).sum()).collect();
    let types = [FragmentType::Y; 4];

    let coeluting = calculate_library_agreement_features(
        &xic,
        &profile,
        profile_apex(&profile, 0),
        &library,
        &observed,
        &[0.99, 0.99, 0.99, -0.5],
        &types,
    );
    let too_few = calculate_library_agreement_features(
        &xic,
        &profile,
        profile_apex(&profile, 0),
        &library,
        &observed,
        &[0.99, 0.99, 0.1, -0.5],
        &types,
    );

    assert!((coeluting.lib_cosine_over_50 - 1.0).abs() < 1e-5);
    assert_eq!(too_few.lib_cosine_over_50, 0.0);
}

#[test]
fn test_calculate_library_agreement_features_entropy_similarity() {
    use super::library_agreement::calculate_library_agreement_features;
    let library = [4.0f32, 2.0, 1.0];
    let types = [FragmentType::Y; 3];
    let xic = Array2::<f32>::zeros((3, 1));

    let proportional = calculate_library_agreement_features(
        &xic,
        &[0.0],
        profile_apex(&[0.0], 0),
        &library,
        &[40.0, 20.0, 10.0],
        &[1.0, 1.0, 1.0],
        &types,
    );
    let no_signal = calculate_library_agreement_features(
        &xic,
        &[0.0],
        profile_apex(&[0.0], 0),
        &library,
        &[0.0, 0.0, 0.0],
        &[0.0, 0.0, 0.0],
        &types,
    );

    assert!((proportional.ent_sim - 1.0).abs() < 1e-6);
    assert!((proportional.ent_sim_corrweighted - 1.0).abs() < 1e-6);
    assert_eq!(no_signal.ent_sim, 0.0);
    assert_eq!(no_signal.ent_sim_corrweighted, 0.0);
}

#[cfg(test)]
fn assert_close(actual: f32, expected: f32) {
    assert!(
        (actual - expected).abs() < 1e-5,
        "expected {expected}, got {actual}"
    );
}

#[test]
fn test_fit_to_profile_explains_a_scaled_profile() {
    use super::library_agreement::fit_to_profile;
    let profile = [1.0, 2.0, 1.0];
    let xic = arr2(&[[2.0, 4.0, 2.0], [0.0, 0.0, 0.0]]);

    let fitted = fit_to_profile(&xic, &profile);

    assert_close(fitted[0], 8.0);
    assert_close(fitted[1], 0.0);
}

#[test]
fn test_fit_to_profile_ignores_signal_off_the_profile() {
    use super::library_agreement::fit_to_profile;
    // the first cycle carries an interfering peak the profile does not have
    let profile = [0.0, 1.0, 0.0];
    let xic = arr2(&[[5.0, 2.0, 0.0]]);

    assert_close(fit_to_profile(&xic, &profile)[0], 2.0);
}

#[test]
fn test_fit_to_profile_without_profile_is_zero() {
    use super::library_agreement::fit_to_profile;
    let xic = arr2(&[[1.0, 3.0]]);

    assert_eq!(fit_to_profile(&xic, &[0.0, 0.0]).as_slice(), [0.0]);
}

#[test]
fn test_intensity_abs_diff_stats_is_zero_for_a_perfect_match() {
    use super::library_agreement::intensity_abs_diff_stats;
    let (mean, std, max) = intensity_abs_diff_stats(&[2.0, 4.0, 6.0], &[1.0, 2.0, 3.0], None);

    assert_close(mean, 0.0);
    assert_close(std, 0.0);
    assert_close(max, 0.0);
}

#[test]
fn test_intensity_abs_diff_stats_uses_the_per_fragment_library_value() {
    use super::library_agreement::intensity_abs_diff_stats;
    use crate::utils::calculate_std;
    // observed (0.5, 0.5, 0) vs library (0.25, 0.25, 0.5): diffs 0.25, 0.25, 0.5
    let (mean, std, max) = intensity_abs_diff_stats(&[1.0, 1.0, 0.0], &[1.0, 1.0, 2.0], None);

    assert_close(mean, 1.0 / 3.0);
    assert_close(max, 0.5);
    assert_close(std, calculate_std(&[0.25, 0.25, 0.5]));
}

#[test]
fn test_intensity_abs_diff_stats_masks_after_normalizing_over_all_fragments() {
    use super::library_agreement::intensity_abs_diff_stats;
    let mask = [true, false, true];

    let (mean, _, max) = intensity_abs_diff_stats(&[1.0, 1.0, 0.0], &[1.0, 1.0, 2.0], Some(&mask));

    assert_close(mean, 0.375);
    assert_close(max, 0.5);
}

#[test]
fn test_intensity_abs_diff_stats_is_zero_if_the_lengths_differ() {
    use super::library_agreement::intensity_abs_diff_stats;
    assert_eq!(
        intensity_abs_diff_stats(&[1.0, 2.0], &[1.0, 2.0, 3.0], None),
        (0.0, 0.0, 0.0)
    );
    assert_eq!(
        intensity_abs_diff_stats(&[1.0, 2.0], &[2.0, 1.0], Some(&[true])),
        (0.0, 0.0, 0.0)
    );
}

#[test]
fn test_intensity_abs_diff_stats_without_signal_compares_to_zero() {
    use super::library_agreement::intensity_abs_diff_stats;
    let (mean, _, max) = intensity_abs_diff_stats(&[0.0, 0.0], &[1.0, 3.0], None);

    assert_close(mean, 0.5);
    assert_close(max, 0.75);
}

#[test]
fn test_fitted_spread_is_zero_for_a_clean_candidate() {
    use super::library_agreement::calculate_library_agreement_features;
    let profile = [1.0, 2.0, 1.0];
    let xic = arr2(&[[3.0, 6.0, 3.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]]);
    let library = [3.0f32, 2.0, 1.0];
    let observed: Vec<f32> = (0..3).map(|i| xic.row(i).sum()).collect();
    let types = [FragmentType::Y, FragmentType::Y, FragmentType::B];

    let features = calculate_library_agreement_features(
        &xic,
        &profile,
        profile_apex(&profile, 0),
        &library,
        &observed,
        &[1.0, 1.0, 1.0],
        &types,
    );

    assert_close(features.fit_intensity_abs_diff_mean, 0.0);
    assert_close(features.fit_intensity_abs_diff_max, 0.0);
    assert_close(features.fit_y_intensity_abs_diff_std, 0.0);
}

#[test]
fn test_fitted_spread_drops_a_borrowed_peak() {
    use super::library_agreement::calculate_library_agreement_features;
    // fragment 1 sits on another precursor's peak two cycles earlier and has no co-eluting signal
    let profile = [0.0, 0.0, 1.0, 2.0, 1.0];
    let xic = arr2(&[
        [0.0, 0.0, 2.0, 4.0, 2.0],
        [9.0, 20.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 2.0, 4.0, 2.0],
    ]);
    let library = [1.0f32, 0.0, 1.0];
    let observed: Vec<f32> = (0..3).map(|i| xic.row(i).sum()).collect();

    let features = calculate_library_agreement_features(
        &xic,
        &profile,
        profile_apex(&profile, 0),
        &library,
        &observed,
        &[1.0, -0.5, 1.0],
        &[FragmentType::Y; 3],
    );

    assert_close(features.fit_intensity_abs_diff_max, 0.0);
}

#[test]
fn test_fitted_spread_without_signal_is_finite() {
    use super::feature_block::FeatureBlock;
    use super::library_agreement::calculate_library_agreement_features;
    let xic = Array2::<f32>::zeros((2, 2));

    let features = calculate_library_agreement_features(
        &xic,
        &[0.0, 0.0],
        profile_apex(&[0.0, 0.0], 0),
        &[1.0, 1.0],
        &[0.0, 0.0],
        &[0.0, 0.0],
        &[FragmentType::Y, FragmentType::B],
    );

    for value in features.values() {
        assert!(value.is_finite());
    }
    assert_close(features.fit_intensity_abs_diff_max, 0.5);
}

#[test]
fn test_fitted_spread_is_zero_if_the_xic_rows_do_not_match_the_fragments() {
    use super::library_agreement::calculate_library_agreement_features;
    let xic = arr2(&[[1.0, 1.0]]);

    let features = calculate_library_agreement_features(
        &xic,
        &[1.0, 1.0],
        profile_apex(&[1.0, 1.0], 0),
        &[1.0, 2.0],
        &[1.0, 2.0],
        &[1.0, 1.0],
        &[FragmentType::Y; 2],
    );

    assert_eq!(features.fit_intensity_abs_diff_mean, 0.0);
    assert_eq!(features.fit_intensity_abs_diff_max, 0.0);
}

#[cfg(test)]
fn window_share_entry(
    window_group: u32,
    apex_cycle: u32,
    frac: f32,
) -> super::window_share::WindowShareEntry {
    super::window_share::WindowShareEntry {
        window_group,
        apex_cycle,
        frac,
    }
}

#[test]
fn test_window_share_feature_names() {
    use super::feature_block::FeatureBlock;
    use super::window_share::WindowShareFeatures;
    assert_eq!(
        WindowShareFeatures::NAMES,
        [
            "apex_window_signal_frac",
            "apex_window_signal_frac_rank",
            "apex_window_signal_frac_zscore",
        ]
    );
}

#[test]
fn test_profile_apex_takes_the_profile_maximum() {
    assert_eq!(profile_apex(&[0.1, 0.5, 0.2], 0), 1);
    assert_eq!(profile_apex(&[0.0, 3.0, 1.0, 3.0], 0), 3);
}

#[test]
fn test_profile_apex_without_signal_falls_back() {
    assert_eq!(profile_apex(&[0.0, 0.0, 0.0], 2), 2);
    assert_eq!(profile_apex(&[], 4), 4);
}

#[test]
fn test_apex_window_signal_frac_uses_the_apex_column() {
    use super::window_share::apex_window_signal_frac;
    let xic = arr2(&[[1.0, 4.0], [0.0, 6.0]]);

    assert_close(apex_window_signal_frac(&xic, 1, 40.0), 0.25);
    assert_close(apex_window_signal_frac(&xic, 0, 0.0), 0.0);
    assert_close(apex_window_signal_frac(&xic, 5, 40.0), 0.0);
}

#[test]
fn test_apex_window_signal_frac_is_capped_at_one() {
    use super::window_share::apex_window_signal_frac;
    // a raw peak matched by two fragments is counted twice in the XICs but once in the window intensity
    let xic = arr2(&[[6.0], [6.0]]);

    assert_close(apex_window_signal_frac(&xic, 0, 6.0), 1.0);
}

#[test]
fn test_cycle_intensity_sums_adds_all_slices_per_cycle() {
    use super::window_share::cycle_intensity_sums;
    use crate::packed_observation::PackedObservation;

    // Given: one spectrum per cycle with peaks in the m/z bins 0 and 1
    let peaks = vec![vec![(0, 1.0), (1, 3.0)], vec![(1, 4.0)], vec![(0, 2.0)]];
    let quadrupole_observation =
        PackedObservation::new([100.0, 150.0], 3, vec![0, 1, 2], &peaks).unwrap();

    // When
    let sums = cycle_intensity_sums(&quadrupole_observation);

    // Then: equal within the precision of the intensity code
    for (sum, expected) in sums.iter().zip([4.0, 4.0, 2.0]) {
        assert!((sum - expected).abs() <= expected * 2e-4, "{sums:?}");
    }
}

#[test]
fn test_window_share_entry_reads_the_quadrupole_observations_at_the_apex_cycle() {
    use super::window_share::window_share_entry;
    // XIC columns are cycles 10..13, apex at cycle 11; quadrupole observations 0 and 1 contribute
    let profile = [0.2, 1.0, 0.3];
    let xic = arr2(&[[1.0, 4.0, 1.0], [0.0, 6.0, 0.0]]);
    let mut cycle_intensities = vec![vec![0.0; 20]; 3];
    cycle_intensities[0][11] = 30.0;
    cycle_intensities[1][11] = 10.0;
    cycle_intensities[2][11] = 1000.0;

    let entry = window_share_entry(
        &xic,
        profile_apex(&profile, 2),
        10,
        &[0, 1],
        &cycle_intensities,
        7,
    );

    assert_eq!(entry.window_group, 7);
    assert_eq!(entry.apex_cycle, 11);
    assert_close(entry.frac, 0.25);
}

#[test]
fn test_window_share_features_compare_within_window_group_and_cycle_radius() {
    use super::window_share::window_share_features;
    let entries = [
        window_share_entry(1, 10, 0.1),
        window_share_entry(1, 11, 0.3),
        window_share_entry(1, 12, 0.2),
        // too far in cycles from the first
        window_share_entry(1, 20, 0.9),
        // other window group
        window_share_entry(2, 10, 0.5),
    ];

    let features = window_share_features(&entries, 1);

    for (feature, entry) in features.iter().zip(&entries) {
        assert_eq!(feature.apex_window_signal_frac, entry.frac);
    }
    // first: one neighbour (0.3 at cycle 11), which is higher
    assert_close(features[0].apex_window_signal_frac_rank, 0.0);
    // second: neighbours 0.1 and 0.2, both lower
    assert_close(features[1].apex_window_signal_frac_rank, 1.0);
    // leave-one-out: the others have mean 0.15 and std 0.05
    assert_close(features[1].apex_window_signal_frac_zscore, 3.0);
    // alone in its window group or cycle range
    assert_close(features[3].apex_window_signal_frac_rank, 0.5);
    assert_close(features[3].apex_window_signal_frac_zscore, 0.0);
    assert_close(features[4].apex_window_signal_frac_rank, 0.5);
}

#[test]
fn test_window_share_features_do_not_compare_candidates_outside_every_window() {
    use super::window_share::window_share_features;
    use crate::window_groups::NO_WINDOW_GROUP;
    let features = window_share_features(
        &[
            window_share_entry(NO_WINDOW_GROUP, 5, 0.0),
            window_share_entry(NO_WINDOW_GROUP, 5, 0.0),
            window_share_entry(NO_WINDOW_GROUP, 5, 0.0),
            window_share_entry(1, 5, 0.4),
        ],
        2,
    );

    for feature in &features[..3] {
        assert_close(feature.apex_window_signal_frac_rank, 0.5);
        assert_close(feature.apex_window_signal_frac_zscore, 0.0);
    }
    assert_close(features[3].apex_window_signal_frac_rank, 0.5);
}

#[test]
fn test_window_share_zscore_leaves_the_candidate_out() {
    use super::window_share::window_share_features;
    let features = window_share_features(
        &[
            window_share_entry(1, 5, 0.1),
            window_share_entry(1, 5, 0.2),
            window_share_entry(1, 5, 0.9),
            // two candidates: one other has no spread, so no z-score
            window_share_entry(2, 5, 0.01),
            window_share_entry(2, 5, 0.9),
        ],
        0,
    );

    // others 0.1 and 0.2: mean 0.15, std 0.05; with the candidate included it would be bounded by sqrt(2)
    assert_close(features[2].apex_window_signal_frac_zscore, 15.0);
    assert_close(features[0].apex_window_signal_frac_zscore, -0.45 / 0.35);
    assert_close(features[3].apex_window_signal_frac_zscore, 0.0);
    assert_close(features[4].apex_window_signal_frac_zscore, 0.0);
    assert_close(features[4].apex_window_signal_frac_rank, 1.0);
}

#[test]
fn test_window_share_features_count_ties_half() {
    use super::window_share::window_share_features;
    let features = window_share_features(
        &[
            window_share_entry(1, 5, 0.2),
            window_share_entry(1, 5, 0.2),
            window_share_entry(1, 5, 0.1),
        ],
        0,
    );

    assert_close(features[0].apex_window_signal_frac_rank, 0.75);
    assert_close(features[2].apex_window_signal_frac_rank, 0.0);
}

#[test]
fn test_only_the_full_feature_set_has_cross_candidate_blocks() {
    use super::cross_candidate::has_cross_candidate_blocks;
    use super::feature_set::FeatureSet;
    assert!(has_cross_candidate_blocks(FeatureSet::Full));
    assert!(!has_cross_candidate_blocks(FeatureSet::Calibration));
}

#[test]
fn test_set_cross_candidate_features_sets_the_whole_window_share_block() {
    use super::cross_candidate::{set_cross_candidate_features, CrossCandidateInput};
    use super::feature_set::FeatureSet;
    use super::features::CandidateFeature;
    use super::ion_coverage::IonCoverageFeatures;
    let candidate = || CandidateFeature {
        precursor_idx: 0,
        rank: 0,
        mobility_observed: f32::NAN,
        fwhm_mobility: f32::NAN,
        core: Default::default(),
        ion_coverage: Some(IonCoverageFeatures::default()),
        library_agreement: None,
        window_share: None,
        fragment_isotope: None,
        ms1_apex: None,
        ms1: None,
        detection: Some(Default::default()),
        apex_coincidence: None,
        scan_context: None,
        mobility: None,
        mass_accuracy: None,
    };
    let mut features = vec![candidate(), candidate()];
    let inputs = vec![
        CrossCandidateInput {
            window_share: window_share_entry(1, 5, 0.1),
            detection: detection_evidence(0.0),
            ..Default::default()
        },
        CrossCandidateInput {
            window_share: window_share_entry(1, 5, 0.3),
            detection: detection_evidence(0.0),
            ..Default::default()
        },
    ];

    set_cross_candidate_features(FeatureSet::Full, 12, &mut features, inputs);

    let low = features[0].window_share.unwrap();
    let high = features[1].window_share.unwrap();
    assert_close(low.apex_window_signal_frac, 0.1);
    assert_close(low.apex_window_signal_frac_rank, 0.0);
    assert_close(high.apex_window_signal_frac_rank, 1.0);
}

#[test]
fn test_set_cross_candidate_features_sets_the_whole_scan_context_block() {
    use super::cross_candidate::{set_cross_candidate_features, CrossCandidateInput};
    use super::feature_set::FeatureSet;
    use super::features::CandidateFeature;
    use super::ion_coverage::IonCoverageFeatures;
    // Given: two candidates in the same apex scan and one in another window group of the same cycle
    let candidate = || CandidateFeature {
        precursor_idx: 0,
        rank: 0,
        mobility_observed: f32::NAN,
        fwhm_mobility: f32::NAN,
        core: Default::default(),
        ion_coverage: Some(IonCoverageFeatures::default()),
        library_agreement: None,
        window_share: None,
        fragment_isotope: None,
        ms1: None,
        detection: None,
        ms1_apex: None,
        apex_coincidence: None,
        scan_context: None,
        mobility: None,
        mass_accuracy: None,
    };
    let mut features = vec![candidate(), candidate(), candidate()];
    let inputs = [(1, 5), (1, 5), (2, 5)]
        .into_iter()
        .map(|(window_group, apex_cycle)| CrossCandidateInput {
            window_share: window_share_entry(window_group, apex_cycle, 0.1),
            ..Default::default()
        })
        .collect();

    // When: the cross-candidate features are set
    set_cross_candidate_features(FeatureSet::Full, 12, &mut features, inputs);

    // Then: every candidate has the block, with the count of its own scan
    let scan_log_candidates: Vec<f32> = features
        .iter()
        .map(|feature| feature.scan_context.unwrap().scan_log_candidates)
        .collect();
    assert_close(scan_log_candidates[0], 2.0f32.log10());
    assert_close(scan_log_candidates[1], 2.0f32.log10());
    assert_close(scan_log_candidates[2], 0.0);
}

#[cfg(test)]
/// The detection evidence of a candidate with 12 fragments of falling library intensity, the first six hit at the apex
/// with `apex_intensity` (none hit if 0), no flank hits, sampled for the background.
fn detection_evidence(apex_intensity: f32) -> super::detection::DetectionEvidence {
    use super::detection::{DetectionEvidence, DetectionFragment};
    DetectionEvidence {
        fragments: (0..12)
            .map(|f| DetectionFragment {
                library_intensity: 12.0 - f as f32,
                apex_intensity: if f < 6 { apex_intensity } else { 0.0 },
                flank_hits: 0,
            })
            .collect(),
        flank_scans: 12,
        selection_score: apex_intensity,
        background_sample: true,
        flank_hit_intensities: Vec::new(),
    }
}

#[test]
fn test_set_cross_candidate_features_fills_the_faint_terms_from_the_evidence() {
    use super::cross_candidate::{set_cross_candidate_features, CrossCandidateInput};
    use super::detection::{DetectionFeatures, DetectionModel};
    use super::feature_set::FeatureSet;
    use super::features::CandidateFeature;
    // given: one candidate hit at the apex, one not, both with a shadow share set per candidate
    let candidate = || CandidateFeature {
        precursor_idx: 0,
        rank: 0,
        mobility_observed: f32::NAN,
        fwhm_mobility: f32::NAN,
        core: Default::default(),
        ion_coverage: Some(Default::default()),
        library_agreement: None,
        window_share: None,
        fragment_isotope: None,
        ms1_apex: None,
        ms1: None,
        apex_coincidence: None,
        detection: Some(DetectionFeatures {
            shadow_lib_share: 0.25,
            ..Default::default()
        }),
        scan_context: None,
        mobility: None,
        mass_accuracy: None,
    };
    let evidence = [detection_evidence(1000.0), detection_evidence(0.0)];
    let mut features = vec![candidate(), candidate()];
    let inputs = evidence
        .iter()
        .map(|evidence| CrossCandidateInput {
            window_share: window_share_entry(1, 0, 0.0),
            detection: evidence.clone(),
            ..Default::default()
        })
        .collect();

    // when
    set_cross_candidate_features(FeatureSet::Full, 12, &mut features, inputs);

    // then: the faint terms are those of the model fitted on all evidence, the shadow share is kept
    let model = DetectionModel::fit(&evidence.iter().collect::<Vec<_>>());
    for (feature, evidence) in features.iter().zip(&evidence) {
        let detection = feature.detection.unwrap();
        let faint = model.faint_features(evidence);
        assert_eq!(detection.shadow_lib_share, 0.25);
        assert_eq!(detection.det_faint_hits, faint.det_faint_hits);
        assert_eq!(detection.det_faint_miss, faint.det_faint_miss);
    }
    assert!(features[0].detection.unwrap().det_faint_hits > 0.0);
    assert_eq!(features[1].detection.unwrap().det_faint_hits, 0.0);
}

#[test]
fn test_set_cross_candidate_features_fills_the_mass_error_ratios_from_the_evidence() {
    use super::cross_candidate::{set_cross_candidate_features, CrossCandidateInput};
    use super::feature_set::FeatureSet;
    use super::features::CandidateFeature;
    use super::mass_accuracy::{
        MassAccuracyFeatures, MassEvidence, MassHit, MassModel, NUM_ERROR_BINS,
    };
    // Given: 10,000 candidates with 8 hits each: the 300 with the highest selection scores hit the centre of the
    // tolerance window, the others any error bin; each with a near-miss count set per candidate
    const NUM_CANDIDATES: usize = 10_000;
    const NUM_ACCURATE: usize = 300;
    let evidence: Vec<MassEvidence> = (0..NUM_CANDIDATES)
        .map(|i| MassEvidence {
            hits: (0..8)
                .map(|k| MassHit {
                    error_bin: if i < NUM_ACCURATE {
                        NUM_ERROR_BINS as u8 / 2
                    } else {
                        ((i + k) % NUM_ERROR_BINS) as u8
                    },
                    intensity_level: 50,
                    ion_class: 2,
                })
                .collect(),
            selection_score: if i < NUM_ACCURATE { 100.0 } else { 10.0 },
        })
        .collect();
    let candidate = || CandidateFeature {
        precursor_idx: 0,
        rank: 0,
        mobility_observed: f32::NAN,
        fwhm_mobility: f32::NAN,
        core: Default::default(),
        ion_coverage: Some(Default::default()),
        library_agreement: None,
        window_share: None,
        fragment_isotope: None,
        ms1: None,
        detection: None,
        ms1_apex: None,
        apex_coincidence: None,
        scan_context: None,
        mobility: None,
        mass_accuracy: Some(MassAccuracyFeatures {
            mass_near_misses: 3.0,
            ..Default::default()
        }),
    };
    let mut features: Vec<CandidateFeature> = (0..NUM_CANDIDATES).map(|_| candidate()).collect();
    let inputs = evidence
        .iter()
        .map(|evidence| CrossCandidateInput {
            mass: evidence.clone(),
            ..Default::default()
        })
        .collect();

    // When: the cross-candidate features are set
    set_cross_candidate_features(FeatureSet::Full, 12, &mut features, inputs);

    // Then: the model values are those of the model fitted on all evidence, the near-miss count is kept
    let model = MassModel::fit(
        &evidence.iter().collect::<Vec<_>>(),
        &vec![true; NUM_CANDIDATES],
    )
    .unwrap();
    for (feature, evidence) in features.iter().zip(&evidence) {
        let mass = feature.mass_accuracy.unwrap();
        assert_eq!(
            (mass.mass_llr_apex, mass.mass_llr_expected, mass.mass_llr_z),
            model.score(evidence)
        );
        assert_eq!(mass.mass_near_misses, 3.0);
    }
    let llr = |i: usize| features[i].mass_accuracy.unwrap().mass_llr_apex;
    assert!(llr(0) > 0.0 && llr(NUM_CANDIDATES - 1) < llr(0));
}

#[test]
fn test_apex_window_spans_the_half_width_around_the_apex() {
    use super::utils::apex_window;
    assert_eq!(apex_window(2, 1, 5), (1, 4));
    assert_eq!(apex_window(0, 1, 2), (0, 2));
    assert_eq!(apex_window(3, 1, 4), (2, 4));
    assert_eq!(apex_window(0, 1, 0), (0, 0));
    // a very wide peak gives a half width near usize::MAX
    assert_eq!(apex_window(50, usize::MAX, 100), (0, 100));
}

#[test]
fn test_finite_or_zero_replaces_nan_and_infinity() {
    use super::utils::finite_or_zero;
    assert_eq!(finite_or_zero(1.5), 1.5);
    assert_eq!(finite_or_zero(f32::NAN), 0.0);
    assert_eq!(finite_or_zero(f32::NEG_INFINITY), 0.0);
}

#[cfg(test)]
pub(crate) mod feature_sets {
    use crate::candidate::{Candidate, CandidateCollection};
    use crate::constants::{FragmentType, Loss, PPM};
    use crate::dia_data::DIAData;
    use crate::isotope::ISOTOPE_SPACING;
    use crate::peak_group_scoring::features::CandidateFeatureCollection;
    use crate::peak_group_scoring::flank::{ContextWindow, HALF_WIDTH};
    use crate::peak_group_scoring::ms1::Ms1Features;
    use crate::peak_group_scoring::observation::PeakGroupObservation;
    use crate::peak_group_scoring::utils::apex_window;
    use crate::peak_group_scoring::{FeatureSet, PeakGroupScoring, ScoringParameters};
    use crate::speclib_flat::{LibraryColumns, SpecLibFlat};
    use pyo3::prelude::*;
    use pyo3::types::PyDict;

    const NUM_CYCLES: usize = 20;
    pub(crate) const APEX_CYCLE: usize = 10;
    const PRECURSOR_MZ: f32 = 500.0;
    pub(crate) const FRAGMENTS: [(f32, f32); 6] = [
        (300.0, 6.0),
        (400.0, 5.0),
        (500.0, 4.0),
        (600.0, 3.0),
        (700.0, 2.0),
        (800.0, 1.0),
    ];

    /// One isolation window and one spectrum per cycle, in which the fragments of the library elute as a triangle
    /// around APEX_CYCLE.
    pub(crate) fn dia_data() -> DIAData {
        dia_data_from_spectrum(&FRAGMENTS)
    }

    /// The same run, in which every fragment also has its M+1 peak at the averagine ratio. The first fragment also has
    /// a peak at its M-1 m/z.
    pub(crate) fn dia_data_with_isotopes() -> DIAData {
        let mut spectrum = Vec::new();
        let (first_mz, first_intensity) = FRAGMENTS[0];
        spectrum.push((first_mz - ISOTOPE_SPACING, first_intensity));
        for (mz, intensity) in FRAGMENTS {
            spectrum.push((mz, intensity));
            spectrum.push((mz + ISOTOPE_SPACING, intensity * 0.000_54 * mz));
        }
        dia_data_from_spectrum(&spectrum)
    }

    /// One isolation window and one spectrum per cycle, in which the peaks of `spectrum` (m/z, intensity, in m/z
    /// order) elute as a triangle around APEX_CYCLE.
    fn dia_data_from_spectrum(spectrum: &[(f32, f32)]) -> DIAData {
        dia_data_from_scans(&[(400.0, 600.0, spectrum, 100.0)])
    }

    /// One spectrum per scan of each cycle, 0.1 s apart, in the isolation window (lower, upper) of the scan ([-1, -1]
    /// for MS1), in which the scan's peaks (m/z, intensity, in m/z order) elute as a triangle around APEX_CYCLE,
    /// scaled by the scan's factor. The DIA cycle holds the MS2 scans, and the MS1 scans become the MS1 data.
    fn dia_data_from_scans(scans: &[(f32, f32, &[(f32, f32)], f32)]) -> DIAData {
        let mut rt = Vec::new();
        let mut peak_mz = Vec::new();
        let mut peak_intensity = Vec::new();
        let mut peak_start = Vec::new();
        let mut peak_stop = Vec::new();
        let (mut lower, mut upper, mut cycle_idx) = (Vec::new(), Vec::new(), Vec::new());
        for cycle in 0..NUM_CYCLES {
            let elution = 5.0 - (cycle as f32 - APEX_CYCLE as f32).abs();
            for (scan, &(scan_lower, scan_upper, peaks, factor)) in scans.iter().enumerate() {
                rt.push(cycle as f32 * 2.0 + scan as f32 * 0.1);
                lower.push(scan_lower);
                upper.push(scan_upper);
                if scan_upper >= 0.0 {
                    cycle_idx.push(Some(cycle as u32));
                }
                peak_start.push(peak_mz.len() as i64);
                if elution > 0.0 {
                    for &(mz, intensity) in peaks {
                        peak_mz.push(mz);
                        peak_intensity.push(intensity * elution * factor);
                    }
                }
                peak_stop.push(peak_mz.len() as i64);
            }
        }
        let fixture = crate::dia_data::RunFixture {
            rt,
            lower,
            upper,
            start: peak_start,
            stop: peak_stop,
            mz: peak_mz,
            intensity: peak_intensity,
            cycle_idx,
        };
        DIAData::from_cycle(&fixture.run(), &fixture.cycle_idx).unwrap()
    }

    pub(crate) fn library() -> SpecLibFlat {
        SpecLibFlat::new(library_columns()).unwrap()
    }

    fn library_columns() -> LibraryColumns {
        let n = FRAGMENTS.len();
        let fragment_mz: Vec<f32> = FRAGMENTS.iter().map(|&(mz, _)| mz).collect();
        LibraryColumns {
            precursor_idx: vec![0],
            precursor_mz_library: vec![PRECURSOR_MZ],
            precursor_rt_library: vec![20.0],
            precursor_naa: vec![10],
            flat_frag_start_idx: vec![0],
            flat_frag_stop_idx: vec![n],
            fragment_mz_library: fragment_mz,
            fragment_intensity: FRAGMENTS.iter().map(|&(_, intensity)| intensity).collect(),
            fragment_cardinality: vec![1; n],
            fragment_charge: vec![1; n],
            fragment_loss_type: vec![Loss::NONE; n],
            fragment_number: (2..2 + n as u8).collect(),
            fragment_position: (2..2 + n as u8).collect(),
            fragment_type: vec![FragmentType::Y; n],
            ..LibraryColumns::default()
        }
        .with_default_annotations()
    }

    /// The precursor at its apex (rank 0) and off its apex (rank 1)
    fn candidates() -> CandidateCollection {
        CandidateCollection::from_vec(vec![
            Candidate::new(0, 0, 2.0, APEX_CYCLE - 3, APEX_CYCLE, APEX_CYCLE + 3),
            Candidate::new(0, 1, 1.0, 1, 3, 6),
        ])
    }

    fn score(feature_set: FeatureSet) -> CandidateFeatureCollection {
        score_run(&dia_data(), feature_set)
    }

    fn score_run(dia_data: &DIAData, feature_set: FeatureSet) -> CandidateFeatureCollection {
        let mut params = ScoringParameters::new();
        params.feature_set = feature_set;
        crate::peak_group_scoring::algorithm::score(&params, dia_data, &library(), &candidates())
    }

    #[test]
    fn test_scoring_parameters_update_sets_the_feature_set() {
        pyo3::Python::initialize();
        Python::attach(|py| {
            // given
            let mut params = ScoringParameters::new();
            let config = PyDict::new(py);
            config
                .set_item("feature_set", FeatureSet::Calibration)
                .unwrap();

            // when
            params.update(&config).unwrap();

            // then
            assert_eq!(params.feature_set, FeatureSet::Calibration);
        });
    }

    #[test]
    fn test_scoring_parameters_update_rejects_a_feature_set_name() {
        pyo3::Python::initialize();
        Python::attach(|py| {
            // given
            let mut params = ScoringParameters::new();
            let config = PyDict::new(py);
            config.set_item("feature_set", "calibration").unwrap();

            // when
            let result = params.update(&config);

            // then
            assert!(result.is_err());
        });
    }

    #[test]
    fn test_feature_set_is_hashable_in_python() {
        pyo3::Python::initialize();
        Python::attach(|py| {
            // given
            let full = Bound::new(py, FeatureSet::Full).unwrap();
            let other_full = Bound::new(py, FeatureSet::Full).unwrap();
            let calibration = Bound::new(py, FeatureSet::Calibration).unwrap();

            // when
            let full_hash = full.as_any().hash().unwrap();

            // then
            assert_eq!(full_hash, other_full.as_any().hash().unwrap());
            assert_ne!(full_hash, calibration.as_any().hash().unwrap());
        });
    }

    #[test]
    fn test_scoring_parameters_default_to_the_full_feature_set() {
        // given / when
        let params = ScoringParameters::new();

        // then
        assert_eq!(params.feature_set, FeatureSet::Full);
    }

    #[test]
    fn test_calibration_and_full_share_the_core_block() {
        // given
        let full = score(FeatureSet::Full);

        // when
        let calibration = score(FeatureSet::Calibration);

        // then
        assert_eq!(calibration.feature_set(), FeatureSet::Calibration);
        assert_eq!(full.feature_set(), FeatureSet::Full);
        assert_eq!(calibration.len(), full.len());
        for (calibration_feature, full_feature) in calibration.iter().zip(full.iter()) {
            assert_eq!(calibration_feature.core, full_feature.core);
        }
    }

    #[test]
    fn test_calibration_scores_the_core_block_only() {
        // given / when
        let calibration = score(FeatureSet::Calibration);

        // then
        let apex = calibration.iter().find(|f| f.rank == 0).unwrap();
        assert_eq!(apex.ion_coverage, None);
        assert_eq!(apex.library_agreement, None);
        assert_eq!(apex.window_share, None);
        assert_eq!(apex.fragment_isotope, None);
        assert_eq!(apex.apex_coincidence, None);
        assert_eq!(apex.scan_context, None);
        assert_eq!(apex.mass_accuracy, None);
        assert_eq!(apex.core.num_over_80, FRAGMENTS.len() as f32);
    }

    #[test]
    fn test_full_scores_the_apex_candidate_with_signal_in_every_block() {
        // given / when
        let full = score(FeatureSet::Full);

        // then
        let apex = full.iter().find(|f| f.rank == 0).unwrap();
        let ion_coverage = apex.ion_coverage.unwrap();
        let library_agreement = apex.library_agreement.unwrap();
        assert_eq!(apex.core.num_over_80, FRAGMENTS.len() as f32);
        assert!(ion_coverage.lib_share_over_50 > 0.99);
        assert!(ion_coverage.ion_fisher_lib > 0.0);
        assert!(library_agreement.ent_sim > 0.99);
        assert!(apex.apex_coincidence.unwrap().apex_lib_excess > 0.0);
        // the two candidates have different apex cycles, so each is alone in its apex scan
        assert_eq!(apex.scan_context.unwrap().scan_log_candidates, 0.0);
        assert!(apex.scan_context.unwrap().claim_rarity > 0.0);
        // every fragment is hit and no other peak is near; the run has too few hits for the mass-error model
        let mass_accuracy = apex.mass_accuracy.unwrap();
        assert_eq!(mass_accuracy.mass_near_misses, 0.0);
        assert!(mass_accuracy.mass_hit_excess > 0.0);
        assert_eq!(mass_accuracy.mass_llr_apex, 0.0);
    }

    #[test]
    fn test_observation_counts_the_peaks_around_each_fragment_at_the_apex_scan() {
        // Given: a run in which the first fragment has a second peak beside the mass tolerance window but inside the
        // wide window, and the last fragment has no peak
        const SIDE_PEAK_PPM: f32 = 15.0;
        let (first_mz, first_intensity) = FRAGMENTS[0];
        let side_peak = (first_mz * (1.0 + SIDE_PEAK_PPM * PPM), first_intensity);
        let mut spectrum = vec![FRAGMENTS[0], side_peak];
        spectrum.extend_from_slice(&FRAGMENTS[1..FRAGMENTS.len() - 1]);
        let dia_data = dia_data_from_spectrum(&spectrum);
        let precursor = library()
            .get_precursor_by_idx_filtered(0, crate::speclib_flat::ShortIons::Keep, 100)
            .unwrap();
        let candidates = candidates();
        let apex_candidate = candidates.iter().next().unwrap();
        let mut calibration_params = ScoringParameters::new();
        calibration_params.feature_set = FeatureSet::Calibration;

        // When: the observations of the full and of the calibration feature set are extracted
        let [full, calibration] = [ScoringParameters::new(), calibration_params].map(|params| {
            PeakGroupObservation::for_feature_set(
                &dia_data,
                &precursor,
                apex_candidate,
                &params,
                None,
            )
        });

        // Then: the full set counts the peaks in the wide window of each fragment, the calibration set none
        assert_eq!(full.apex_wide_peaks, Some(vec![2, 1, 1, 1, 1, 0]));
        assert_eq!(calibration.apex_wide_peaks, None);
    }

    #[test]
    fn test_mass_accuracy_reads_the_scan_of_the_profile_apex() {
        // Given: the same cycle limits around the elution apex, once with the cycle center there and once with it at
        // the first cycle, which has no peaks
        let (start, stop) = (APEX_CYCLE - 6, APEX_CYCLE + 3);
        let score_with_center = |cycle_center: usize| {
            let candidate = Candidate::new(0, 0, 2.0, start, cycle_center, stop);
            let scored = crate::peak_group_scoring::algorithm::score(
                &ScoringParameters::new(),
                &dia_data(),
                &library(),
                &CandidateCollection::from_vec(vec![candidate]),
            );
            let feature = scored.iter().next().unwrap();
            feature.mass_accuracy.unwrap()
        };

        // When
        let centered = score_with_center(APEX_CYCLE);
        let off_center = score_with_center(start);

        // Then: both candidates have the hits and the peak counts of the apex scan
        assert!(centered.mass_hit_excess > 0.0);
        assert_eq!(off_center, centered);
    }

    #[test]
    fn test_full_scores_the_fragment_isotopes_of_the_apex_candidate() {
        // Given: a run in which every fragment has its M+1 peak and the first fragment has an M-1 peak
        let run = dia_data_with_isotopes();

        // When: the candidates are scored with the full feature set
        let full = score_run(&run, FeatureSet::Full);

        // Then: the M+1 features confirm every fragment and the M-1 features flag the first fragment only
        let apex = full.iter().find(|f| f.rank == 0).unwrap();
        let fragment_isotope = apex.fragment_isotope.unwrap();
        assert_eq!(fragment_isotope.mplus1_count, FRAGMENTS.len() as f32);
        assert!(fragment_isotope.mplus1_lib_share > 0.99);
        assert!(fragment_isotope.mplus1_correlation > 0.99);
        assert!(fragment_isotope.mplus1_ratio_error < 0.05);
        assert_eq!(fragment_isotope.mminus1_count, 1.0);
        let first_fragment_library_share = FRAGMENTS[0].1
            / FRAGMENTS
                .iter()
                .map(|&(_, intensity)| intensity)
                .sum::<f32>();
        assert!((fragment_isotope.mminus1_lib_share - first_fragment_library_share).abs() < 1e-5);
        assert!(fragment_isotope.mminus1_intensity_share > 0.0);
    }

    /// Ion number, m/z and intensity of the long y ion that contains residues 2 and n-1 in the leakage test
    const LONG_ION: (u8, f32, f32) = (9, 1500.0, 2.0);
    /// Mass shift of a DIA-NN decoy fragment that contains both mutated residues for P->L at residue 2 and L->V at
    /// residue n-1: 16.031 - 14.016 Da, which is 9 mDa from two isotope spacings
    const DOUBLE_MUTATION_SHIFT: f32 = 2.0156;
    /// Mass shift of a DIA-NN decoy fragment that contains one mutated residue (V->L)
    const SINGLE_MUTATION_SHIFT: f32 = 14.0157;

    /// Mass shift of a DIA-NN decoy fragment that contains both mutated residues for K->L at residue 2 and V->L at
    /// residue n-1: -15.011 + 14.016 Da, so that the decoy M+1 is 8 mDa from the target M0
    const SUMMED_INTO_TARGET_SHIFT: f32 = -0.9952;

    /// A target with the fragments of `library` and a long y ion, and its DIA-NN-like decoy in the same elution group.
    /// The decoy long y ion is the target long y ion shifted by `long_ion_shift`.
    fn target_decoy_library_with_long_ion_shift(long_ion_shift: f32) -> SpecLibFlat {
        let (long_number, long_mz, long_intensity) = LONG_ION;
        let mut target_mz: Vec<f32> = FRAGMENTS.iter().map(|&(mz, _)| mz).collect();
        target_mz.push(long_mz);
        let mut decoy_mz: Vec<f32> = FRAGMENTS
            .iter()
            .map(|&(mz, _)| mz + SINGLE_MUTATION_SHIFT)
            .collect();
        decoy_mz.push(long_mz + long_ion_shift);
        let mut intensity: Vec<f32> = FRAGMENTS.iter().map(|&(_, i)| i).collect();
        intensity.push(long_intensity);
        let mut number: Vec<u8> = (2..2 + FRAGMENTS.len() as u8).collect();
        number.push(long_number);
        let n = target_mz.len();
        let fragment_mz = [target_mz, decoy_mz].concat();
        SpecLibFlat::new(
            LibraryColumns {
                precursor_idx: vec![0, 1],
                precursor_mz_library: vec![PRECURSOR_MZ, PRECURSOR_MZ + 1.0],
                precursor_rt_library: vec![20.0, 20.0],
                precursor_naa: vec![10, 10],
                precursor_elution_group_idx: vec![0, 0],
                flat_frag_start_idx: vec![0, n],
                flat_frag_stop_idx: vec![n, 2 * n],
                fragment_mz_library: fragment_mz,
                fragment_intensity: [intensity.clone(), intensity].concat(),
                fragment_cardinality: vec![1; 2 * n],
                fragment_charge: vec![1; 2 * n],
                fragment_loss_type: vec![Loss::NONE; 2 * n],
                fragment_number: [number.clone(), number.clone()].concat(),
                fragment_position: [number.clone(), number].concat(),
                fragment_type: vec![FragmentType::Y; 2 * n],
                ..LibraryColumns::default()
            }
            .with_default_annotations(),
        )
        .unwrap()
    }

    /// A run in which the target of `target_decoy_library_with_long_ion_shift` elutes with the M+1 and M+2 peaks of its fragments.
    fn target_run_with_isotopes() -> DIAData {
        let (_, long_mz, long_intensity) = LONG_ION;
        let mut spectrum = Vec::new();
        for (mz, intensity) in FRAGMENTS.into_iter().chain([(long_mz, long_intensity)]) {
            let mplus1_ratio = 0.000_54 * mz;
            spectrum.push((mz, intensity));
            spectrum.push((mz + ISOTOPE_SPACING, intensity * mplus1_ratio));
            spectrum.push((
                mz + 2.0 * ISOTOPE_SPACING,
                intensity * mplus1_ratio * mplus1_ratio / 2.0,
            ));
        }
        spectrum.sort_by(|a, b| a.0.total_cmp(&b.0));
        dia_data_from_spectrum(&spectrum)
    }

    #[test]
    fn test_a_decoy_gets_no_isotope_evidence_from_the_peaks_of_its_target() {
        // Given: a run with the target and its isotope peaks, and a decoy whose long y ion is the target's long y ion
        // plus about two isotope spacings
        let lib = target_decoy_library_with_long_ion_shift(DOUBLE_MUTATION_SHIFT);

        // When: the decoy is scored at the apex of its target
        let decoy = score_decoy_at_target_apex(&lib, FeatureSet::Full);

        // Then: the decoy has no M+1 or M-1 evidence
        let fragment_isotope = decoy.fragment_isotope.unwrap();
        assert_eq!(fragment_isotope.mplus1_count, 0.0);
        assert_eq!(fragment_isotope.mminus1_count, 0.0);
        assert_eq!(fragment_isotope.mminus1_correlation, 0.0);
        assert_eq!(fragment_isotope.mminus1_intensity_share, 0.0);
    }

    /// Scores the decoy of `target_decoy_library_with_long_ion_shift` at the apex of its target.
    fn score_decoy_at_target_apex(
        lib: &SpecLibFlat,
        feature_set: FeatureSet,
    ) -> crate::peak_group_scoring::features::CandidateFeature {
        let mut params = ScoringParameters::new();
        params.feature_set = feature_set;
        params.mass_tolerance = 10.0;
        let decoy_at_target_apex = CandidateCollection::from_vec(vec![Candidate::new(
            1,
            0,
            1.0,
            APEX_CYCLE - 3,
            APEX_CYCLE,
            APEX_CYCLE + 3,
        )]);
        let scored = crate::peak_group_scoring::algorithm::score(
            &params,
            &target_run_with_isotopes(),
            lib,
            &decoy_at_target_apex,
        );
        scored.iter().next().unwrap().clone()
    }

    #[test]
    fn test_a_decoy_trace_gets_no_signal_from_the_peaks_of_its_target() {
        // Given: a decoy whose long y ion M+1 is at the M0 m/z of its target's long y ion
        let lib = target_decoy_library_with_long_ion_shift(SUMMED_INTO_TARGET_SHIFT);

        // When: the decoy is scored at the apex of its target, with and without the summed isotope traces
        let full = score_decoy_at_target_apex(&lib, FeatureSet::Full);
        let calibration = score_decoy_at_target_apex(&lib, FeatureSet::Calibration);

        // Then: the summed traces add nothing to the decoy
        assert_eq!(full.core, calibration.core);
    }

    #[test]
    fn test_the_context_cycles_leave_the_xics_of_the_candidate_unchanged() {
        use crate::isotope::isotope_eligible_fragments;
        use crate::peak_group_scoring::observation::PeakGroupObservation;

        // Given: a candidate in a run with isotope peaks, and a context range wider than the candidate on both sides
        let run = dia_data_with_isotopes();
        let lib = library();
        let params = ScoringParameters::new();
        let precursor = lib
            .get_precursor_by_idx_filtered(
                0,
                crate::speclib_flat::ShortIons::Keep,
                params.top_k_fragments,
            )
            .unwrap();
        let eligible = isotope_eligible_fragments(
            &precursor,
            lib.elution_group_members(0),
            params.mass_tolerance,
        );
        let candidate = Candidate::new(0, 0, 1.0, APEX_CYCLE - 3, APEX_CYCLE, APEX_CYCLE + 3);
        let observe = |context_window| {
            PeakGroupObservation::extract(
                &run,
                &precursor,
                &candidate,
                params.mass_tolerance,
                crate::traits::MobilityFilter::Any,
                Some(&eligible),
                context_window,
            )
        };

        // When: the candidate is observed with and without the context range
        let without_context = observe(None);
        let with_context = observe(Some(ContextWindow {
            half_width: 5,
            flank_min_distance: 3,
        }));

        // Then: the candidate's XICs are the same, and the context XICs hold them at the candidate's cycles
        assert_eq!(with_context.dense_xic, without_context.dense_xic);
        assert_eq!(with_context.dense_mz, without_context.dense_mz);
        assert_eq!(with_context.correlations, without_context.correlations);
        let (with_isotopes, without_isotopes) = (
            with_context.isotope_xics.unwrap(),
            without_context.isotope_xics.unwrap(),
        );
        assert_eq!(with_isotopes.mplus1, without_isotopes.mplus1);
        assert_eq!(with_isotopes.mminus1, without_isotopes.mminus1);
        let context = with_context.context_xic.unwrap();
        assert_eq!(context.dense_xic.ncols(), 11);
        let context_start = candidate.cycle_start + with_context.apex_col - context.apex;
        let first = candidate.cycle_start - context_start;
        let last = candidate.cycle_stop - context_start;
        assert_eq!(
            context.dense_xic.slice(numpy::ndarray::s![.., first..last]),
            without_context.dense_xic
        );
    }

    #[test]
    fn test_apex_coincidence_counts_the_mplus1_signal_of_the_fragments() {
        // Given: a run in which the fragments have signal in their M+1 peaks only
        let mplus1_only: Vec<(f32, f32)> = FRAGMENTS
            .iter()
            .map(|&(mz, intensity)| (mz + ISOTOPE_SPACING, intensity))
            .collect();
        let run = dia_data_from_spectrum(&mplus1_only);

        // When: the candidates are scored with the full feature set
        let full = score_run(&run, FeatureSet::Full);

        // Then: the fragments have signal in the apex cycle, as in the fragment XICs of the other blocks
        let apex = full.iter().find(|f| f.rank == 0).unwrap();
        assert!(apex.core.num_over_80 > 0.0);
        assert!(apex.apex_coincidence.unwrap().apex_lib_excess > 0.5);
    }

    #[test]
    fn test_full_sums_the_mplus1_trace_into_the_fragment_trace_but_keeps_the_mass_errors() {
        // Given: a run in which every fragment has its M+1 peak
        let run = dia_data_with_isotopes();

        // When: the candidates are scored with and without the summed isotope traces
        let full = score_run(&run, FeatureSet::Full);
        let calibration = score_run(&run, FeatureSet::Calibration);

        // Then: the summed traces raise the observed intensities, and the mass errors stay those of the
        // monoisotopic peaks
        let apex =
            |scored: &CandidateFeatureCollection| scored.iter().find(|f| f.rank == 0).unwrap().core;
        let (full_apex, calibration_apex) = (apex(&full), apex(&calibration));
        assert!(full_apex.log10_y_ion_intensity > calibration_apex.log10_y_ion_intensity);
        assert_eq!(
            full_apex.weighted_mass_error,
            calibration_apex.weighted_mass_error
        );
        assert_eq!(
            full_apex.hyperscore_inverse_mass_error > 0.0,
            calibration_apex.hyperscore_inverse_mass_error > 0.0
        );
    }
    #[test]
    fn test_full_scores_the_fitted_spread_and_window_share() {
        // given / when
        let full = score(FeatureSet::Full);

        // then
        let apex = full.iter().find(|f| f.rank == 0).unwrap();
        let off_apex = full.iter().find(|f| f.rank == 1).unwrap();
        let library_agreement = apex.library_agreement.unwrap();
        let window_share = apex.window_share.unwrap();
        // the fragments follow the library and carry all of the window's signal at the apex
        assert!(library_agreement.fit_intensity_abs_diff_max < 1e-5);
        assert!((window_share.apex_window_signal_frac - 1.0).abs() < 1e-5);
        // the two candidates are more than WINDOW_SHARE_CYCLE_RADIUS cycles apart, so each is alone
        assert_eq!(window_share.apex_window_signal_frac_rank, 0.5);
        assert_eq!(window_share.apex_window_signal_frac_zscore, 0.0);
        for value in off_apex.values(FeatureSet::Full).unwrap() {
            assert!(value.is_finite());
        }
    }

    /// Library abundances of the isotopes M0, M1, M2 of the precursor in `dia_data_with_ms1`
    const ISOTOPE_ABUNDANCE: [f32; 3] = [1.0, 0.55, 0.2];
    const PRECURSOR_CHARGE: u8 = 2;

    /// The precursor's isotopes M0..M2 (m/z, library abundance) as MS1 peaks.
    fn isotope_peaks() -> Vec<(f32, f32)> {
        ISOTOPE_ABUNDANCE
            .iter()
            .enumerate()
            .map(|(k, &abundance)| {
                let delta = k as f32 * ISOTOPE_SPACING;
                (PRECURSOR_MZ + delta / PRECURSOR_CHARGE as f32, abundance)
            })
            .collect()
    }

    /// Like `dia_data`, with an MS1 survey scan after the MS2 window of every cycle. The precursor isotopes M0..M2
    /// elute with the fragments. The MS1 scan follows the start of its cycle, so it belongs to it.
    fn dia_data_with_ms1() -> DIAData {
        dia_data_from_scans(&[
            (400.0, 600.0, &FRAGMENTS, 100.0),
            (-1.0, -1.0, &isotope_peaks(), 1000.0),
        ])
    }

    fn library_with_isotopes() -> SpecLibFlat {
        let isotopes: Vec<Vec<f32>> = ISOTOPE_ABUNDANCE.iter().map(|&a| vec![a]).collect();
        let columns = LibraryColumns {
            precursor_charge: vec![PRECURSOR_CHARGE],
            ..library_columns()
        }
        .with_isotopes(&isotopes)
        .unwrap();
        SpecLibFlat::new(columns).unwrap()
    }

    fn score_with_ms1(feature_set: FeatureSet, lib: &SpecLibFlat) -> CandidateFeatureCollection {
        score_lib(&dia_data_with_ms1(), lib, feature_set)
    }

    fn score_lib(
        dia_data: &DIAData,
        lib: &SpecLibFlat,
        feature_set: FeatureSet,
    ) -> CandidateFeatureCollection {
        let mut params = ScoringParameters::new();
        params.feature_set = feature_set;
        crate::peak_group_scoring::algorithm::score(&params, dia_data, lib, &candidates())
    }

    #[test]
    fn test_full_scores_the_ms1_isotopes_at_the_apex() {
        // given / when
        let full = score_with_ms1(FeatureSet::Full, &library_with_isotopes());

        // then
        let apex = full.iter().find(|f| f.rank == 0).unwrap();
        let ms1 = apex.ms1.unwrap();
        assert_eq!(ms1.ms1_signal_at_apex, 1.0);
        assert!(ms1.ms1_isotope_correlation > 0.9);
        assert!(ms1.ms1_isotope_cosine > 0.99);
        assert_eq!(ms1.ms1_m_minus_1_frac, 0.0);
        assert!(ms1.ms1_log_intensity > 3.0);
        assert!(ms1.ms1_iso_m1_err.abs() < 0.1);
        // the isotopes sit exactly at their m/z, so every apex point of the one MS1 scan has M0 and M+1
        assert_eq!(ms1.ms1_m0_accurate_share, 1.0);
        assert_eq!(ms1.ms1_m1_accurate_share, 1.0);
        assert!(ms1.ms1_fine_shape > 0.5);
        assert!(ms1.ms1_fine_iso_corr > 0.99);
        // the MS1 scan does not change the fragment features
        assert_eq!(apex.core.num_over_80, FRAGMENTS.len() as f32);
        for feature in full.iter() {
            for value in feature.values(FeatureSet::Full).unwrap() {
                assert!(value.is_finite());
            }
        }
    }

    #[test]
    fn test_full_without_isotopes_gives_zero_ms1_features() {
        // given / when
        let full = score_with_ms1(FeatureSet::Full, &library());

        // then
        for feature in full.iter() {
            assert_eq!(feature.ms1, Some(Ms1Features::default()));
        }
    }

    #[test]
    fn test_full_without_ms1_scans_gives_zero_ms1_features() {
        // given / when
        let full = score_lib(&dia_data(), &library_with_isotopes(), FeatureSet::Full);

        // then
        for feature in full.iter() {
            assert_eq!(feature.ms1, Some(Ms1Features::default()));
        }
    }

    #[test]
    fn test_calibration_scores_no_ms1() {
        // given / when
        let calibration = score_with_ms1(FeatureSet::Calibration, &library_with_isotopes());

        // then
        for feature in calibration.iter() {
            assert_eq!(feature.ms1, None);
        }
        assert!(!FeatureSet::Calibration
            .feature_names()
            .iter()
            .any(|name| name.starts_with("ms1_")));
    }

    #[test]
    fn test_scoring_parameters_update_sets_the_ms1_mass_tolerance() {
        pyo3::Python::initialize();
        Python::attach(|py| {
            // given
            let mut params = ScoringParameters::new();
            let config = PyDict::new(py);
            config.set_item("ms1_mass_tolerance", 4.5f32).unwrap();

            // when
            params.update(&config).unwrap();

            // then
            assert_eq!(params.ms1_mass_tolerance, 4.5);
        });
    }

    #[test]
    fn test_full_scores_the_detection_block() {
        // given / when
        let full = score(FeatureSet::Full);

        // then
        let apex = full.iter().find(|f| f.rank == 0).unwrap();
        let detection = apex.detection.unwrap();
        // no peaks one isotope spacing below the fragments: nothing is shadowed
        assert_eq!(detection.shadow_lib_share, 0.0);
        // every fragment is hit at the apex scan
        assert!(detection.det_faint_hits > 0.0);
        assert_eq!(detection.det_faint_miss, 0.0);
        for feature in full.iter() {
            for value in feature.values(FeatureSet::Full).unwrap() {
                assert!(value.is_finite());
            }
        }
    }

    #[test]
    fn test_calibration_scores_no_detection() {
        // given / when
        let calibration = score(FeatureSet::Calibration);

        // then
        for feature in calibration.iter() {
            assert_eq!(feature.detection, None);
        }
    }

    #[test]
    fn test_observation_for_the_full_set_holds_the_same_candidate_xics() {
        // given: the detection block extracts the fragment XICs over the wider context window
        let dia_data = dia_data_with_ms1();
        let lib = library_with_isotopes();
        let params = ScoringParameters::new();
        let mut calibration_params = ScoringParameters::new();
        calibration_params.feature_set = FeatureSet::Calibration;

        for candidate in candidates().iter() {
            let precursor = lib
                .get_precursor_by_idx_filtered(
                    candidate.precursor_idx,
                    crate::speclib_flat::ShortIons::Keep,
                    100,
                )
                .unwrap();

            // when: the candidate's cycles only, and the full set
            let plain = PeakGroupObservation::for_feature_set(
                &dia_data,
                &precursor,
                candidate,
                &calibration_params,
                None,
            );
            let full = PeakGroupObservation::for_feature_set(
                &dia_data, &precursor, candidate, &params, None,
            );

            // then: the blocks see the same XICs over the candidate's cycles as without it
            assert_eq!(full.dense_xic, plain.dense_xic);
            assert_eq!(full.dense_mz, plain.dense_mz);
            assert_eq!(full.correlations, plain.correlations);
            assert_eq!(
                full.quadrupole_observation_indices,
                plain.quadrupole_observation_indices
            );
            let context = full.context_xic.unwrap();
            let apex = candidate.cycle_start + full.apex_col;
            let (start, stop) = apex_window(apex, HALF_WIDTH, NUM_CYCLES);
            assert_eq!(context.apex, apex - start);
            assert_eq!(context.dense_xic.ncols(), stop - start);
            assert_eq!(full.ms1.unwrap().dense_xic_accurate.nrows(), 2);
        }
    }

    #[test]
    fn test_observation_for_the_calibration_set_extracts_no_ms1_or_detection() {
        // given
        let dia_data = dia_data_with_ms1();
        let lib = library_with_isotopes();
        let mut params = ScoringParameters::new();
        params.feature_set = FeatureSet::Calibration;
        let precursor = lib
            .get_precursor_by_idx_filtered(0, crate::speclib_flat::ShortIons::Keep, 100)
            .unwrap();
        let candidates = candidates();

        // when
        let observation = PeakGroupObservation::for_feature_set(
            &dia_data,
            &precursor,
            candidates.iter().next().unwrap(),
            &params,
            None,
        );

        // then
        assert!(observation.ms1.is_none());
        assert!(observation.shadow_xic.is_none());
    }

    #[test]
    fn test_ms1_calibration_scores_the_core_and_the_apex_isotope_statistics() {
        // given
        let mut params = ScoringParameters::new();
        params.ms1_mass_tolerance = 15.0;
        params.feature_set = FeatureSet::Ms1Calibration;
        let scoring = PeakGroupScoring::new(params);

        // when
        let score = |lib: &SpecLibFlat| {
            crate::peak_group_scoring::algorithm::score(
                &scoring.params,
                &dia_data_with_ms1(),
                lib,
                &candidates(),
            )
        };
        let with = score(&library_with_isotopes());
        let without = score(&library());

        // then
        let apex = with.iter().find(|f| f.rank == 0).unwrap();
        assert_eq!(apex.ms1, None);
        assert_eq!(apex.detection, None);
        let ms1_apex = apex.ms1_apex.unwrap();
        assert_eq!(ms1_apex.ms1_n_isotopes, ISOTOPE_ABUNDANCE.len() as f32);
        assert!(ms1_apex.ms1_iso_cosine > 0.99);
        assert!(ms1_apex.ms1_log_m0_apex > 3.0);
        assert!(ms1_apex.ms1_ppm_signed.abs() < 1.0);
        assert!(without.iter().all(
            |f| f.ms1_apex == Some(crate::peak_group_scoring::ms1::Ms1ApexFeatures::default())
        ));
    }
}

#[test]
fn test_set_cross_candidate_features_fits_noise_model_on_non_best_candidates() {
    use super::cross_candidate::{set_cross_candidate_features, CrossCandidateInput};
    use super::feature_set::FeatureSet;
    use super::features::CandidateFeature;
    use super::ion_coverage::{num_ion_classes, IonCoverageFeatures, IonEvidence, IonNoiseModel};
    use rayon::prelude::*;
    let fragment = |bin: u8, hit: bool, positive: bool| IonEvidence {
        class: 0,
        bin,
        hit,
        positive,
        library_share: 0.5,
    };
    let candidate = |rank: usize| CandidateFeature {
        precursor_idx: 0,
        rank,
        mobility_observed: f32::NAN,
        fwhm_mobility: f32::NAN,
        core: Default::default(),
        ion_coverage: Some(IonCoverageFeatures::default()),
        library_agreement: None,
        window_share: None,
        fragment_isotope: None,
        ms1_apex: None,
        ms1: None,
        detection: Some(Default::default()),
        apex_coincidence: None,
        scan_context: None,
        mobility: None,
        mass_accuracy: None,
    };
    let evidence = vec![
        vec![fragment(90, true, true), fragment(0, false, false)],
        vec![fragment(10, true, true), fragment(0, false, false)],
        vec![fragment(90, true, true), fragment(0, false, false)],
    ];
    let mut features = vec![candidate(0), candidate(1), candidate(1)];
    let inputs = evidence
        .iter()
        .map(|ion_evidence| CrossCandidateInput {
            ion_evidence: ion_evidence.clone(),
            window_share: window_share_entry(1, 0, 0.0),
            detection: detection_evidence(0.0),
            ..Default::default()
        })
        .collect();

    set_cross_candidate_features(FeatureSet::Full, 12, &mut features, inputs);

    // the best candidate (rank 0) is scored by the model but not part of its fit
    let model = IonNoiseModel::fit(
        evidence[1..].par_iter().map(|e| e.as_slice()),
        num_ion_classes(12),
    );
    for (feature, ion_evidence) in features.iter().zip(&evidence) {
        let ion_fisher_lib = feature.ion_coverage.unwrap().ion_fisher_lib;
        assert_eq!(ion_fisher_lib, model.fisher(ion_evidence));
    }
    assert!(features[0].ion_coverage.unwrap().ion_fisher_lib > 0.0);
}

#[test]
fn test_scoring_parameters_reject_a_peak_width_that_is_not_finite() {
    use super::ScoringParameters;
    use pyo3::types::PyDictMethods;

    pyo3::Python::initialize();
    pyo3::Python::attach(|py| {
        for fwhm_rt in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            // Given: parameters with a peak width
            let mut params = ScoringParameters::new();
            let dict = pyo3::types::PyDict::new(py);
            dict.set_item("fwhm_rt", 4.5).unwrap();
            params.update(&dict).unwrap();

            // When: the peak width is updated to a value that is not finite
            dict.set_item("fwhm_rt", fwhm_rt).unwrap();
            let result = params.update(&dict);

            // Then: the update raises a ValueError and keeps the previous value
            let error = result.unwrap_err();
            assert!(error.is_instance_of::<pyo3::exceptions::PyValueError>(py));
            assert_eq!(params.fwhm_rt, Some(4.5));
        }
    });
}

#[test]
fn test_scoring_parameters_read_the_calibrated_peak_width() {
    use super::ScoringParameters;
    use pyo3::types::PyDictMethods;

    pyo3::Python::initialize();
    pyo3::Python::attach(|py| {
        // Given: the default parameters
        let mut params = ScoringParameters::new();
        assert_eq!(params.fwhm_rt, None);

        // When: the peak width is set, and then reset with None
        let dict = pyo3::types::PyDict::new(py);
        dict.set_item("fwhm_rt", 4.5).unwrap();
        params.update(&dict).unwrap();
        let set = params.fwhm_rt;
        dict.set_item("fwhm_rt", py.None()).unwrap();
        params.update(&dict).unwrap();

        // Then
        assert_eq!(set, Some(4.5));
        assert_eq!(params.fwhm_rt, None);
    });
}
