//! Code that exists only to get results that are identical to numpy and numba.
//!
//! alphabase computes with numpy and numba. To get the same floating point values and the same
//! order of equal values, the functions here copy their algorithms. If alphabase is no longer the
//! reference, these functions can be replaced by a plain sum and a plain sort.

mod numba;
mod numpy;

pub(crate) use numba::numba_argsort;
pub(crate) use numpy::numpy_sum;

#[cfg(test)]
mod tests;
