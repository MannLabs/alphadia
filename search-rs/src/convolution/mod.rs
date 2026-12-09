use crate::kernel::GaussianKernel;
use numpy::ndarray::{s, Array2};

// Module declarations
#[cfg(target_arch = "x86_64")]
pub mod avx2;
#[cfg(target_arch = "x86_64")]
pub mod avx512;
pub mod neon;
pub mod scalar;

/// Number of points that every backend convolves in whole SIMD blocks
const SIMD_BLOCK: usize = 16;

/// Main convolution function that uses the SIMD backend for optimization
/// Returns a convolved array with same dimensions as input. Within half a kernel of either end the kernel is
/// truncated to the points that exist and rescaled to the full kernel's weight.
///
/// Zeros there meant that no peak within half a kernel of the start or end could be selected. On a 2 min gradient
/// the RT window spans the whole run, and peptides still elute in its last 10 cycles.
pub fn convolution(kernel: &GaussianKernel, xic: &Array2<f32>) -> Array2<f32> {
    let (n_fragments, n_points) = xic.dim();
    let half_kernel = kernel.kernel_array.len() / 2;
    if n_fragments == 0 || n_points == 0 {
        return Array2::zeros((n_fragments, n_points));
    }

    // The backends convolve the points that are at least half a kernel from both ends, and they are fast for whole
    // SIMD blocks only. Zeros around the XIC put every point of the XIC into whole blocks. A zero adds nothing to a
    // sum, so each sum is over the points that exist.
    let padded_points = n_points.next_multiple_of(SIMD_BLOCK);
    let mut padded = Array2::zeros((n_fragments, padded_points + 2 * half_kernel));
    padded
        .slice_mut(s![.., half_kernel..half_kernel + n_points])
        .assign(xic);
    let mut convolved = crate::simd::get_backend()
        .convolution(kernel, &padded)
        .slice(s![.., half_kernel..half_kernel + n_points])
        .to_owned();
    rescale_edges(kernel, &mut convolved);
    convolved
}

/// Scales each point within half a kernel of either end from the weight of the kernel values at the points that
/// exist to the weight of the full kernel.
fn rescale_edges(kernel: &GaussianKernel, convolved: &mut Array2<f32>) {
    let n_points = convolved.ncols();
    let half_kernel = kernel.kernel_array.len() / 2;

    // The backends apply weight kernel_array[half_kernel - |d|] at offset d, for |d| <= half_kernel.
    let weight = |d: usize| kernel.kernel_array[half_kernel - d];
    let full_weight: f32 = weight(0) + 2.0 * (1..=half_kernel).map(weight).sum::<f32>();

    let is_edge = |i: &usize| *i < half_kernel || *i + half_kernel >= n_points;
    for i in (0..n_points).filter(is_edge) {
        let lo = i.saturating_sub(half_kernel);
        let hi = (i + half_kernel).min(n_points - 1);
        let used_weight: f32 = (lo..=hi).map(|j| weight(i.abs_diff(j))).sum();
        let scale = full_weight / used_weight;
        convolved.column_mut(i).mapv_inplace(|sum| sum * scale);
    }
}

#[cfg(test)]
mod tests;

#[cfg(all(test, target_arch = "x86_64"))]
mod tests_avx2;

#[cfg(all(test, target_arch = "x86_64"))]
mod tests_avx512;
