mod entry;

pub(crate) use entry::PRECURSOR_IN_LIBRARY;
pub use entry::{Candidate, CandidateCollection};

#[cfg(test)]
mod tests;
