//! What the feature blocks read of one candidate: its fragment XICs and their agreement with the median profile.

use numpy::ndarray::{s, Array2, Axis};

use crate::candidate::Candidate;
use crate::dense_xic_observation::XicExtractor;
use crate::isotope::{isotope_mz, IsotopeOffset, MMINUS1, MPLUS1};
use crate::peak_group_scoring::fragment_isotope::counts_for_isotope_features;
use crate::peak_group_scoring::utils::{
    correlation_axis_0, filter_non_zero, median_axis_0, normalize_profiles,
};
use crate::precursor::Precursor;
use crate::traits::DIADataTrait;

/// The isotope XICs of a candidate's fragments: fragments x cycles each.
pub struct IsotopeXics {
    /// isotope eligibility of each fragment (see `isotope_eligible_fragments`)
    pub eligible: Vec<bool>,
    /// M+1 XICs of the isotope-eligible fragments, zero in the other rows
    pub mplus1: Array2<f32>,
    /// M-1 XICs of the isotope-eligible fragments that co-elute and have a monoisotopic signal, zero in the other
    /// rows. Only the M-1 XICs of these fragments count in the isotope features.
    pub mminus1: Array2<f32>,
    /// monoisotopic fragment XICs
    pub monoisotopic: Array2<f32>,
    /// monoisotopic intensity per fragment, summed over the candidate's cycles
    pub monoisotopic_intensities: Vec<f32>,
}

/// Fragment XICs over a cycle range around the candidate, for the blocks that read cycles outside the candidate.
pub struct ContextXic {
    /// fragment XICs: fragments x cycles, summed like `PeakGroupObservation::dense_xic`
    pub dense_xic: Array2<f32>,
    /// the cycle of the first column
    pub cycle_start: usize,
}

pub struct PeakGroupObservation {
    /// fragment XICs: fragments x cycles. With isotope XICs, the M+1 XIC of each isotope-eligible fragment is added
    /// to its monoisotopic XIC.
    pub dense_xic: Array2<f32>,
    /// observed m/z of the monoisotopic fragment XICs: fragments x cycles
    pub dense_mz: Array2<f32>,
    /// median of the normalized XICs
    pub median_profile: Vec<f32>,
    /// median of the normalized XICs with signal
    pub median_profile_filtered: Vec<f32>,
    /// number of fragment XICs with signal
    pub num_profiles_filtered: usize,
    /// correlation of each normalized XIC with `median_profile_filtered`
    pub correlations: Vec<f32>,
    /// observed intensity per fragment, summed over the candidate's cycles
    pub observation_intensities: Vec<f32>,
    /// observed intensity > 0 per fragment
    pub matched_mask: Vec<bool>,
    /// None if the observation has no isotope XICs
    pub isotope_xics: Option<IsotopeXics>,
    /// the quadrupole observations the XICs were extracted from: all whose isolation window contains the precursor
    /// m/z, so more than one where isolation windows overlap
    pub quadrupole_observation_indices: Vec<usize>,
    /// None without a context cycle range
    pub context_xic: Option<ContextXic>,
}

impl PeakGroupObservation {
    /// The observation of a candidate.
    ///
    /// With `isotope_eligible` (one value per fragment), the observation also holds the M+1 and M-1 XICs of the
    /// fragments, and the M+1 XIC of each eligible fragment adds to its fragment XIC. The M+1 peak carries a large
    /// part of a fragment's signal, so weak fragments give more signal.
    ///
    /// With `context_cycles` (a cycle range [start, stop)), the observation also holds the summed fragment XICs over
    /// that range. They come from the same extraction as the candidate's XICs, so they cost no second extraction.
    pub fn new<T: DIADataTrait>(
        dia_data: &T,
        precursor: &Precursor,
        candidate: &Candidate,
        mass_tolerance: f32,
        isotope_eligible: Option<&[bool]>,
        context_cycles: Option<(usize, usize)>,
    ) -> Self {
        let (extract_start, extract_stop) = context_cycles.map_or(
            (candidate.cycle_start, candidate.cycle_stop),
            |(start, stop)| {
                (
                    start.min(candidate.cycle_start),
                    stop.max(candidate.cycle_stop),
                )
            },
        );
        let extractor = XicExtractor::new(
            dia_data,
            precursor.mz,
            extract_start,
            extract_stop,
            mass_tolerance,
        );
        let extracted_shape = (precursor.fragment_mz.len(), extractor.num_cycles());
        let candidate_cycles = |xic: Array2<f32>| {
            cycle_columns(
                xic,
                extract_start,
                candidate.cycle_start,
                candidate.cycle_stop,
            )
        };
        let mut monoisotopic = Array2::zeros(extracted_shape);
        let mut dense_mz = Array2::zeros(extracted_shape);
        extractor.fill_rows_with_mz(
            &mut monoisotopic,
            &mut dense_mz,
            precursor.fragment_mz.iter().copied().enumerate(),
        );
        let dense_mz = candidate_cycles(dense_mz);

        let (extracted_xic, isotopes) = match isotope_eligible {
            None => (monoisotopic, None),
            Some(eligible) => {
                let mut mplus1 = Array2::zeros(extracted_shape);
                extractor.fill_rows(&mut mplus1, isotope_rows(precursor, eligible, MPLUS1));
                (
                    &monoisotopic + &mplus1,
                    Some((
                        candidate_cycles(monoisotopic),
                        candidate_cycles(mplus1),
                        eligible.to_vec(),
                    )),
                )
            }
        };
        let context_xic = context_cycles.map(|(start, stop)| ContextXic {
            dense_xic: cycle_columns(extracted_xic.clone(), extract_start, start, stop),
            cycle_start: start,
        });
        let dense_xic = candidate_cycles(extracted_xic);

        let normalized_xic = normalize_profiles(&dense_xic, 1);
        let filtered_xic = filter_non_zero(&normalized_xic);

        let median_profile = median_axis_0(&normalized_xic);
        let median_profile_filtered = median_axis_0(&filtered_xic);
        let correlations = correlation_axis_0(&median_profile_filtered, &normalized_xic);

        let observation_intensities = dense_xic.sum_axis(Axis(1)).to_vec();
        let matched_mask = observation_intensities.iter().map(|&x| x > 0.0).collect();

        let isotope_xics = isotopes.map(|(monoisotopic, mplus1, eligible)| {
            let monoisotopic_intensities = monoisotopic.sum_axis(Axis(1)).to_vec();
            let counting: Vec<bool> = (0..eligible.len())
                .map(|i| {
                    counts_for_isotope_features(
                        eligible[i],
                        correlations[i],
                        monoisotopic_intensities[i],
                    )
                })
                .collect();
            let mut mminus1 = Array2::zeros(extracted_shape);
            extractor.fill_rows(&mut mminus1, isotope_rows(precursor, &counting, MMINUS1));
            let mminus1 = candidate_cycles(mminus1);
            IsotopeXics {
                eligible,
                mplus1,
                mminus1,
                monoisotopic,
                monoisotopic_intensities,
            }
        });

        Self {
            dense_xic,
            dense_mz,
            median_profile,
            median_profile_filtered,
            num_profiles_filtered: filtered_xic.shape()[0],
            correlations,
            observation_intensities,
            matched_mask,
            isotope_xics,
            quadrupole_observation_indices: extractor.into_obs_indices(),
            context_xic,
        }
    }

    /// The monoisotopic fragment XICs, which `dense_mz` belongs to.
    pub fn monoisotopic_xic(&self) -> &Array2<f32> {
        self.isotope_xics
            .as_ref()
            .map_or(&self.dense_xic, |isotopes| &isotopes.monoisotopic)
    }
}

/// The columns of the cycles [start, stop) of `xic`, whose first column is cycle `xic_start`. Returns `xic` itself,
/// without a copy, if it holds exactly these cycles.
fn cycle_columns(xic: Array2<f32>, xic_start: usize, start: usize, stop: usize) -> Array2<f32> {
    let (first, last) = (start - xic_start, stop - xic_start);
    if first == 0 && last == xic.ncols() {
        xic
    } else {
        xic.slice(s![.., first..last]).to_owned()
    }
}

/// The (row, m/z) pairs of the isotope peak `offset` of the fragments that `rows` marks.
fn isotope_rows<'a>(
    precursor: &'a Precursor,
    rows: &'a [bool],
    offset: IsotopeOffset,
) -> impl Iterator<Item = (usize, f32)> + Clone + 'a {
    (0..rows.len()).filter(move |&i| rows[i]).map(move |i| {
        (
            i,
            isotope_mz(
                precursor.fragment_mz[i],
                precursor.fragment_charge[i],
                offset,
            ),
        )
    })
}
