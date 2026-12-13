use super::{numba_argsort, numpy_sum};

#[test]
fn test_numpy_sum_is_the_pairwise_sum_of_numpy() {
    let values = [
        186.29277, 41.43823, 126.01804, 59.63262, 148.35134, 144.43296, 43.74308, 165.97737,
        131.53044, 136.55978, 164.01515,
    ];
    // np.sum of these values. The sum from left to right is 1347.9917799999998.
    assert_eq!(numpy_sum(&values), 1347.99178);
}

#[test]
fn test_numba_argsort_orders_equal_values_as_numba() {
    let mut order = Vec::new();
    // the reference orders are those of `np.argsort` in numba
    let values = [
        0.5, 0.5, 0.1, 0.5, 0.9, 0.5, 0.5, 0.1, 0.0, 0.5, 0.5, 0.3, 0.5, 0.5, 0.7, 0.5, 0.5, 0.5,
        0.2, 0.5f32,
    ];
    numba_argsort(&values, &mut order);
    assert_eq!(
        order,
        [8, 2, 7, 18, 11, 17, 16, 15, 13, 12, 9, 19, 6, 5, 3, 1, 0, 10, 14, 4]
    );
    numba_argsort(&[1.0f32; 18], &mut order);
    assert_eq!(
        order,
        [16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 17]
    );
    numba_argsort(&[3.0, f32::NAN, 1.0, 2.0, f32::NAN, 0.0], &mut order);
    assert_eq!(order, [5, 2, 3, 0, 1, 4]);
}
