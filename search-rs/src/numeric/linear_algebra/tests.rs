use super::*;

#[test]
fn test_solve_positive_definite_solves_a_known_system() {
    // Given: a symmetric positive definite matrix and the product with x = (1, -2, 3)
    let matrix = [4.0, 2.0, 0.0, 2.0, 5.0, 1.0, 0.0, 1.0, 3.0];
    let right_hand_side = [0.0, -5.0, 7.0];

    // When
    let solution = solve_positive_definite(&matrix, &right_hand_side);

    // Then
    for (value, expected) in solution.iter().zip([1.0, -2.0, 3.0]) {
        assert!((value - expected).abs() < 1e-12);
    }
}
