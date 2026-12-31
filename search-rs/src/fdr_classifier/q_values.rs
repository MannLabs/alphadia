//! Target-decoy q-values.

/// The q-value of each PSM, for the labels of the PSMs from the best to the worst.
///
/// The FDR down to a PSM is the number of decoys divided by the number of targets. The q-value is the lowest FDR at which
/// the PSM is accepted.
pub fn q_values(is_decoy: impl IntoIterator<Item = bool>) -> Vec<f64> {
    let mut count = [0.0; 2];
    let mut q_values: Vec<f64> = (is_decoy.into_iter())
        .map(|is_decoy| {
            count[usize::from(is_decoy)] += 1.0;
            let [targets, decoys] = count;
            decoys / targets
        })
        .collect();
    let mut lowest = f64::INFINITY;
    for q_value in q_values.iter_mut().rev() {
        lowest = lowest.min(*q_value);
        *q_value = lowest;
    }
    q_values
}
