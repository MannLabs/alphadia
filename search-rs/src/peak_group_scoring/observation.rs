//! What the feature blocks read of one candidate: its fragment XICs and their agreement with the median profile,
//! and the MS1 and detection slices of the blocks that need them. Everything is extracted here, once per candidate;
//! the blocks read the observation only.

use numpy::ndarray::{s, Array2, Axis};

use crate::candidate::Candidate;
use crate::dense_xic_observation::XicExtractor;
use crate::dia_data::Ms1Data;
use crate::isotope::{isotope_mz, IsotopeOffset, MMINUS1, MPLUS1};
use crate::peak_group_scoring::detection::{window, DetectionObservation};
use crate::peak_group_scoring::feature_set::FeatureBlockId;
use crate::peak_group_scoring::fragment_isotope::counts_for_isotope_features;
use crate::peak_group_scoring::ms1::Ms1Observation;
use crate::peak_group_scoring::utils::{
    correlation_axis_0, filter_non_zero, median_axis_0, normalize_profiles,
};
use crate::peak_group_scoring::ScoringParameters;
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
    /// MS1 slice: only with the MS1 or the MS1 apex block in the feature set; empty without MS1 scans or library
    /// isotopes
    pub ms1: Option<Ms1Observation>,
    /// detection slice: only with the detection block in the feature set
    pub detection: Option<DetectionObservation>,
}

impl PeakGroupObservation {
    /// The observation of a candidate.
    ///
    /// With `isotope_eligible` (one value per fragment), the observation also holds the M+1 and M-1 XICs of the
    /// fragments, and the M+1 XIC of each eligible fragment adds to its fragment XIC. The M+1 peak carries a large
    /// part of a fragment's signal, so weak fragments give more signal.
    pub fn new<T: DIADataTrait>(
        dia_data: &T,
        precursor: &Precursor,
        candidate: &Candidate,
        mass_tolerance: f32,
        isotope_eligible: Option<&[bool]>,
    ) -> Self {
        Self::extract(
            dia_data,
            precursor,
            candidate,
            mass_tolerance,
            isotope_eligible,
            candidate.cycle_start,
            candidate.cycle_stop,
        )
        .0
    }

    /// What the blocks of `params.feature_set` read of the candidate, see `new` for `isotope_eligible`. With the
    /// detection block, the fragment XICs are extracted once over the detection window (`detection::window`, which
    /// holds the candidate's cycles), and the candidate's cycles are copied out of it, so the other blocks see the
    /// same XICs as without it; the detection block reads the monoisotopic XICs of the window. With the MS1 or the
    /// MS1 apex block, the MS1 slice is extracted from the MS1 scans `ms1` (None: the run has none, or the library no
    /// isotopes); the accurate-mass traces only with the MS1 block.
    pub fn for_feature_set<T: DIADataTrait>(
        dia_data: &T,
        precursor: &Precursor,
        candidate: &Candidate,
        params: &ScoringParameters,
        ms1: Option<&Ms1Data>,
        isotope_eligible: Option<&[bool]>,
    ) -> Self {
        let feature_set = params.feature_set;
        let mut observation = if feature_set.has_block(FeatureBlockId::Detection) {
            let (window_start, window_stop) =
                window(candidate.cycle_center, dia_data.rt_index().rt.len());
            let start = window_start.min(candidate.cycle_start);
            let stop = window_stop.max(candidate.cycle_stop);
            let (mut observation, window_xic) = Self::extract(
                dia_data,
                precursor,
                candidate,
                params.mass_tolerance,
                isotope_eligible,
                start,
                stop,
            );
            observation.detection = Some(DetectionObservation {
                dense_xic: window_xic,
                apex_col: candidate.cycle_center - start,
                shadow_xic: DetectionObservation::shadow_xic(
                    dia_data,
                    precursor,
                    candidate,
                    params.mass_tolerance,
                ),
            });
            observation
        } else {
            Self::new(
                dia_data,
                precursor,
                candidate,
                params.mass_tolerance,
                isotope_eligible,
            )
        };

        let has_ms1_block = feature_set.has_block(FeatureBlockId::Ms1);
        if has_ms1_block || feature_set.has_block(FeatureBlockId::Ms1Apex) {
            observation.ms1 = Some(match (ms1, &precursor.isotopes) {
                (Some(ms1), Some(isotopes)) => Ms1Observation::new(
                    ms1,
                    isotopes,
                    candidate,
                    &dia_data.rt_index().rt,
                    params.ms1_mass_tolerance,
                    has_ms1_block,
                    feature_set.has_block(FeatureBlockId::Ms1Apex),
                ),
                _ => Ms1Observation::empty(),
            });
        }
        observation
    }

    /// The observation of the candidate's cycles, with the XICs extracted over the cycles `start..stop`, which hold
    /// them, and the monoisotopic fragment XICs over `start..stop`.
    #[allow(clippy::too_many_arguments)]
    fn extract<T: DIADataTrait>(
        dia_data: &T,
        precursor: &Precursor,
        candidate: &Candidate,
        mass_tolerance: f32,
        isotope_eligible: Option<&[bool]>,
        start: usize,
        stop: usize,
    ) -> (Self, Array2<f32>) {
        let extractor = XicExtractor::new(dia_data, precursor.mz, start, stop, mass_tolerance);
        let window_shape = (precursor.fragment_mz.len(), extractor.num_cycles());
        let mut window_xic = Array2::zeros(window_shape);
        let mut window_mz = Array2::zeros(window_shape);
        extractor.fill_rows_with_mz(
            &mut window_xic,
            &mut window_mz,
            precursor.fragment_mz.iter().copied().enumerate(),
        );
        let cycles = s![
            ..,
            candidate.cycle_start - start..candidate.cycle_stop - start
        ];
        let candidate_cycles = |xic: &Array2<f32>| xic.slice(cycles).to_owned();
        let monoisotopic = candidate_cycles(&window_xic);
        let dense_mz = candidate_cycles(&window_mz);

        let (dense_xic, isotopes) = match isotope_eligible {
            None => (monoisotopic, None),
            Some(eligible) => {
                let mut mplus1 = Array2::zeros(window_shape);
                extractor.fill_rows(&mut mplus1, isotope_rows(precursor, eligible, MPLUS1));
                let mplus1 = candidate_cycles(&mplus1);
                (
                    &monoisotopic + &mplus1,
                    Some((monoisotopic, mplus1, eligible.to_vec())),
                )
            }
        };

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
            let mut mminus1 = Array2::zeros(window_shape);
            extractor.fill_rows(&mut mminus1, isotope_rows(precursor, &counting, MMINUS1));
            let mminus1 = candidate_cycles(&mminus1);
            IsotopeXics {
                eligible,
                mplus1,
                mminus1,
                monoisotopic,
                monoisotopic_intensities,
            }
        });

        let observation = Self {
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
            ms1: None,
            detection: None,
        };
        (observation, window_xic)
    }

    /// The monoisotopic fragment XICs, which `dense_mz` belongs to.
    pub fn monoisotopic_xic(&self) -> &Array2<f32> {
        self.isotope_xics
            .as_ref()
            .map_or(&self.dense_xic, |isotopes| &isotopes.monoisotopic)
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
