//! Linear algebra on small dense matrices.

/// Solves `matrix * x = right_hand_side` for a symmetric positive definite `matrix` (row-major) by its Cholesky
/// decomposition.
pub fn solve_positive_definite(matrix: &[f64], right_hand_side: &[f64]) -> Vec<f64> {
    let size = right_hand_side.len();
    // lower[i * size + j]: the lower triangular factor L of matrix = L * L^T
    let mut lower = vec![0.0; size * size];
    for i in 0..size {
        for j in 0..=i {
            let explained: f64 = (0..j)
                .map(|k| lower[i * size + k] * lower[j * size + k])
                .sum();
            let rest = matrix[i * size + j] - explained;
            lower[i * size + j] = if i == j {
                rest.sqrt()
            } else {
                rest / lower[j * size + j]
            };
        }
    }
    // L * y = right_hand_side, then L^T * x = y
    let mut solution = right_hand_side.to_vec();
    for i in 0..size {
        let known: f64 = (0..i).map(|k| lower[i * size + k] * solution[k]).sum();
        solution[i] = (solution[i] - known) / lower[i * size + i];
    }
    for i in (0..size).rev() {
        let known: f64 = (i + 1..size)
            .map(|k| lower[k * size + i] * solution[k])
            .sum();
        solution[i] = (solution[i] - known) / lower[i * size + i];
    }
    solution
}

#[cfg(test)]
mod tests;
