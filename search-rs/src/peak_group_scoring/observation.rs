//! What the feature blocks read of one candidate: its fragment XICs and their agreement with the median profile,
//! and the MS1 and detection slices of the blocks that need them. Everything is extracted here, once per candidate;
//! the blocks read the observation only.

use numpy::ndarray::{s, Array2, Axis};

use crate::candidate::Candidate;
use crate::dense_xic_observation::DenseXICMZObservation;
use crate::dia_data::Ms1Data;
use crate::peak_group_scoring::detection::{window, DetectionObservation};
use crate::peak_group_scoring::feature_set::FeatureBlockId;
use crate::peak_group_scoring::ms1::Ms1Observation;
use crate::peak_group_scoring::utils::{
    correlation_axis_0, filter_non_zero, median_axis_0, normalize_profiles,
};
use crate::peak_group_scoring::ScoringParameters;
use crate::precursor::Precursor;
use crate::traits::DIADataTrait;

pub struct PeakGroupObservation {
    /// fragment XICs: fragments x cycles
    pub dense_xic: Array2<f32>,
    /// observed m/z of the fragment XICs: fragments x cycles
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
    /// The fragment XICs over the candidate's cycles, without the MS1 and detection slices.
    pub fn new<T: DIADataTrait>(
        dia_data: &T,
        precursor: &Precursor,
        candidate: &Candidate,
        mass_tolerance: f32,
    ) -> Self {
        let xic = DenseXICMZObservation::new(
            dia_data,
            precursor.mz,
            candidate.cycle_start,
            candidate.cycle_stop,
            mass_tolerance,
            &precursor.fragment_mz,
        );
        Self::from_xic(xic.dense_xic, xic.dense_mz, xic.contributing_obs_indices)
    }

    /// What the blocks of `params.feature_set` read of the candidate. With the detection block, the fragment XICs are
    /// extracted once over the detection window (`detection::window`, which holds the candidate's cycles), and the
    /// candidate's cycles are copied out of it, so the other blocks see the same XICs as without it. With the MS1 or
    /// the MS1 apex block, the MS1 slice is extracted from the MS1 scans `ms1` (None: the run has none, or the library
    /// no isotopes); the accurate-mass traces only with the MS1 block.
    pub fn for_feature_set<T: DIADataTrait>(
        dia_data: &T,
        precursor: &Precursor,
        candidate: &Candidate,
        params: &ScoringParameters,
        ms1: Option<&Ms1Data>,
    ) -> Self {
        let feature_set = params.feature_set;
        let mut observation = if feature_set.has_block(FeatureBlockId::Detection) {
            let (window_start, window_stop) =
                window(candidate.cycle_center, dia_data.rt_index().rt.len());
            let start = window_start.min(candidate.cycle_start);
            let stop = window_stop.max(candidate.cycle_stop);
            let xic = DenseXICMZObservation::new(
                dia_data,
                precursor.mz,
                start,
                stop,
                params.mass_tolerance,
                &precursor.fragment_mz,
            );
            let cycles = s![
                ..,
                candidate.cycle_start - start..candidate.cycle_stop - start
            ];
            let mut observation = Self::from_xic(
                xic.dense_xic.slice(cycles).to_owned(),
                xic.dense_mz.slice(cycles).to_owned(),
                xic.contributing_obs_indices,
            );
            observation.detection = Some(DetectionObservation {
                dense_xic: xic.dense_xic,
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
            Self::new(dia_data, precursor, candidate, params.mass_tolerance)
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

    fn from_xic(
        dense_xic: Array2<f32>,
        dense_mz: Array2<f32>,
        quadrupole_observation_indices: Vec<usize>,
    ) -> Self {
        let normalized_xic = normalize_profiles(&dense_xic, 1);
        let filtered_xic = filter_non_zero(&normalized_xic);

        let median_profile = median_axis_0(&normalized_xic);
        let median_profile_filtered = median_axis_0(&filtered_xic);
        let correlations = correlation_axis_0(&median_profile_filtered, &normalized_xic);

        let observation_intensities = dense_xic.sum_axis(Axis(1)).to_vec();
        let matched_mask = observation_intensities.iter().map(|&x| x > 0.0).collect();

        Self {
            dense_xic,
            dense_mz,
            median_profile,
            median_profile_filtered,
            num_profiles_filtered: filtered_xic.shape()[0],
            correlations,
            observation_intensities,
            matched_mask,
            quadrupole_observation_indices,
            ms1: None,
            detection: None,
        }
    }
}
