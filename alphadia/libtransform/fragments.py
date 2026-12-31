"""Converts the fragment types of alphabase for the Rust crate `alphabase-core`."""

import numpy as np
from alphabase.peptide.fragment import FRAGMENT_TYPES, parse_charged_frag_type


def annotate_charged_frag_types(charged_frag_types: list[str]) -> dict[str, np.ndarray]:
    """Return the properties of each charged fragment type, with the names of alphabase `FragmentType`."""
    names, charges = zip(
        *(parse_charged_frag_type(name) for name in charged_frag_types), strict=True
    )
    types = [FRAGMENT_TYPES[name] for name in names]
    return {
        "ref_ion": np.array([ord(t.ref_ion) for t in types], dtype=np.uint8),
        "charge": np.array(charges, dtype=np.uint8),
        "delta_mass": np.array(
            [np.nan if t.name in ("b", "y") else t.delta_mass for t in types],
            dtype=np.float64,
        ),
        "series_id": np.array([t.series_id for t in types], dtype=np.uint8),
        "loss_id": np.array([t.loss_id for t in types], dtype=np.uint8),
        "direction_id": np.array([t.direction_id for t in types], dtype=np.int8),
    }
