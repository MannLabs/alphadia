mod entry;
mod selection_evidence;

pub use entry::{Candidate, CandidateCollection};
pub use selection_evidence::SelectionEvidence;

#[cfg(test)]
mod tests;
