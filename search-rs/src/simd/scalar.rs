use super::{Rank, SimdBackend};

/// The backend that uses the default scalar kernel of every [`SimdBackend`] operation.
pub struct ScalarBackend;

impl SimdBackend for ScalarBackend {
    fn name(&self) -> &'static str {
        "scalar"
    }

    fn is_available(&self) -> bool {
        true // Scalar backend is always available
    }

    fn priority(&self) -> Rank {
        Rank::Scalar
    }
}
