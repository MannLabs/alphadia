//! What the feature blocks read of one candidate: its fragment XICs and their agreement with the median profile,
//! and the MS1 and detection slices of the blocks that need them. Everything is extracted here, once per candidate;
//! the blocks read the observation only.

use numpy::ndarray::{s, Array1, Array2, Axis};

use crate::candidate::Candidate;
use crate::dense_xic_observation::XicExtractor;
use crate::dia_data::Ms1Data;
use crate::isotope::{isotope_mz, IsotopeOffset, MMINUS1, MPLUS1};
use crate::mz_index::MZIndex;
use crate::packed_observation::add_peak_with_mz;
use crate::peak_group_scoring::detection::shadow::{shadow_mz, SHADOW_CHARGES};
use crate::peak_group_scoring::features::FeatureBlockId;
use crate::peak_group_scoring::flank::{fwhm_cycles, ContextWindow, ContextXic};
use crate::peak_group_scoring::fragment_isotope::counts_for_isotope_features;
use crate::peak_group_scoring::library_agreement::fit_to_profile;
use crate::peak_group_scoring::mass_accuracy::WIDE_TOLERANCE_FACTOR;
use crate::peak_group_scoring::ms1::{isotope_trace_mz, ACCURATE_PPM, ISOTOPES_BELOW};
use crate::peak_group_scoring::utils::{
    apex_window, coeluting, correlation_axis_0, filter_non_zero, median_axis_0, normalize_profiles,
    profile_apex, shares, FragmentValues, CENTER_DILATIONS,
};
use crate::peak_group_scoring::ScoringParameters;
use crate::precursor::Precursor;
use crate::rt_index::RTIndex;
use crate::traits::{DIADataTrait, MobilityFilter, QuadrupoleObservationTrait, ScanFilterOf};
use crate::utils::calculate_fragment_mz_and_errors;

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

/// `F` is the scan restriction of a quadrupole observation (`ScanFilterOf`).
#[derive(Default)]
pub struct PeakGroupObservation<F = ()> {
    /// fragment XICs: fragments x cycles. With isotope XICs, the M+1 XIC of each isotope-eligible fragment is added
    /// to its monoisotopic XIC.
    pub dense_xic: Array2<f32>,
    /// observed m/z of the monoisotopic fragment XICs: fragments x cycles
    pub dense_mz: Array2<f32>,
    /// mass error (ppm) of each fragment, `None` without a monoisotopic peak
    pub mass_errors: FragmentValues<Option<f32>>,
    /// median of the normalized XICs
    pub median_profile: Vec<f32>,
    /// median of the normalized XICs with signal
    pub median_profile_filtered: Vec<f32>,
    /// column of the candidate's apex in `dense_xic`: the apex of `median_profile_filtered`, or the candidate's cycle
    /// center if the profile has no signal (`utils::profile_apex`)
    pub apex_col: usize,
    /// number of fragment XICs with signal
    pub num_profiles_filtered: usize,
    /// correlation of each normalized XIC with `median_profile_filtered`
    pub correlations: Vec<f32>,
    /// whether each fragment co-elutes with the peak
    pub coeluting: FragmentValues<bool>,
    /// share of each fragment in the library intensity
    pub library_share: FragmentValues<f64>,
    /// share of each fragment in the observed intensity
    pub observed_share: FragmentValues<f64>,
    /// intensity of each fragment that fits `median_profile_filtered` (`fit_to_profile`)
    pub fitted_intensities: FragmentValues<f32>,
    /// observed intensity per fragment, summed over the candidate's cycles
    pub observation_intensities: Vec<f32>,
    /// observed intensity > 0 per fragment
    pub matched_mask: Vec<bool>,
    /// None if the observation has no isotope XICs
    pub isotope_xics: Option<IsotopeXics>,
    /// the ion mobility window the XICs were extracted in
    pub mobility: MobilityFilter,
    /// the quadrupole observations the XICs were extracted from: all whose isolation window contains the precursor
    /// m/z, so more than one where isolation windows overlap. Each has its scan restriction for `mobility`.
    pub quadrupole_observations: Vec<(usize, F)>,
    /// MS1 slice: only with the MS1 or the MS1 apex block in the feature set, and only with MS1 scans and library
    /// isotopes
    pub ms1: Option<Ms1Observation>,
    /// XICs one 1+ and one 2+ isotope spacing below each fragment (`shadow_mz`), 0 for fragments that do not co-elute:
    /// only with the detection block in the feature set
    pub shadow_xic: Option<Array2<f32>>,
    /// fragment XICs over the context window, with the same isotope sum as `dense_xic`: only with the apex-coincidence
    /// block in the feature set
    pub context_xic: Option<ContextXic>,
    /// number of peaks within `WIDE_TOLERANCE_FACTOR` times the mass tolerance of each fragment at `apex_col`:
    /// only with the mass-accuracy block in the feature set
    pub apex_wide_peaks: Option<Vec<u32>>,
}

impl<F: PartialEq + Clone> PeakGroupObservation<F> {
    /// What the blocks of `params.feature_set` read of the candidate.
    ///
    /// With `isotope_eligible` (one value per fragment), the observation also holds the M+1 and M-1 XICs of the
    /// fragments, and the M+1 XIC of each eligible fragment adds to its fragment XIC. The M+1 peak carries a large
    /// part of a fragment's signal, so weak fragments give more signal.
    ///
    /// With the apex-coincidence block, the observation also holds the fragment XICs over the context window
    /// (`ContextWindow`). This does not change the XICs of the other blocks. With the detection block, it holds the
    /// shadow XICs. With the MS1 or the MS1 apex block, it holds the MS1 slice if the run has MS1 scans and the
    /// precursor has isotopes. Only the MS1 block has the accurate-mass traces.
    pub fn for_feature_set<T: DIADataTrait>(
        dia_data: &T,
        precursor: &Precursor,
        candidate: &Candidate,
        params: &ScoringParameters,
        isotope_eligible: Option<&[bool]>,
    ) -> Self
    where
        T::QuadrupoleObservation: QuadrupoleObservationTrait<ScanFilter = F>,
    {
        let feature_set = params.feature_set;
        let has_detection_block = feature_set.has_block(FeatureBlockId::Detection);
        let context_window = feature_set
            .has_block(FeatureBlockId::ApexCoincidence)
            .then(|| {
                let fwhm_cycles = fwhm_cycles(params.fwhm_rt, dia_data.rt_index().delta_t());
                ContextWindow::new(fwhm_cycles)
            });
        let mobility = candidate.centred_mobility_filter(
            dia_data,
            precursor,
            precursor.mobility_filter(params.mobility_tolerance),
            params.mass_tolerance,
        );
        let mut observation = Self::extract(
            dia_data,
            precursor,
            candidate,
            params.mass_tolerance,
            mobility,
            isotope_eligible,
            context_window,
        );
        if has_detection_block {
            observation.shadow_xic = Some(shadow_xic(
                dia_data,
                &observation.quadrupole_observations,
                precursor,
                candidate,
                params.mass_tolerance,
                &observation.coeluting,
            ));
        }

        if feature_set.has_block(FeatureBlockId::MassAccuracy) {
            let apex = candidate.cycle_start + observation.apex_col;
            let extractor = XicExtractor::for_observations(
                dia_data,
                &observation.quadrupole_observations,
                apex,
                apex + 1,
                WIDE_TOLERANCE_FACTOR * params.mass_tolerance,
            );
            observation.apex_wide_peaks = Some(extractor.count_peaks(&precursor.fragment_mz));
        }

        let has_ms1_block = feature_set.has_block(FeatureBlockId::Ms1);
        let has_ms1_apex_block = feature_set.has_block(FeatureBlockId::Ms1Apex);
        if has_ms1_block || has_ms1_apex_block {
            observation.ms1 = precursor.isotope_abundance.as_ref().and_then(|abundance| {
                let (ms1, scan_filter) = dia_data.ms1(mobility)?;
                Some(Ms1Observation::new(
                    ms1,
                    &scan_filter,
                    precursor.mz,
                    precursor.charge,
                    abundance.len(),
                    candidate,
                    dia_data.rt_index(),
                    params.ms1_mass_tolerance,
                    has_ms1_block,
                    has_ms1_apex_block,
                ))
            });
        }
        observation
    }

    /// The observation of the candidate's cycles, with the XICs extracted over them and the context window.
    pub(crate) fn extract<T: DIADataTrait>(
        dia_data: &T,
        precursor: &Precursor,
        candidate: &Candidate,
        mass_tolerance: f32,
        mobility: MobilityFilter,
        isotope_eligible: Option<&[bool]>,
        context_window: Option<ContextWindow>,
    ) -> Self
    where
        T::QuadrupoleObservation: QuadrupoleObservationTrait<ScanFilter = F>,
    {
        let num_cycles = dia_data.rt_index().rt.len();
        let half_width = context_window.map_or(0, |window| window.half_width);
        let start = candidate.cycle_start.saturating_sub(half_width);
        let stop = candidate
            .cycle_stop
            .saturating_add(half_width)
            .min(num_cycles);
        let extractor = XicExtractor::new(
            dia_data,
            precursor.mz,
            mobility,
            start,
            stop,
            mass_tolerance,
        );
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

        let window_mplus1 = isotope_eligible.map(|eligible| {
            let mut mplus1 = Array2::zeros(window_shape);
            extractor.fill_rows(&mut mplus1, isotope_rows(precursor, eligible, MPLUS1));
            mplus1
        });
        let (dense_xic, isotopes) = match (isotope_eligible, &window_mplus1) {
            (Some(eligible), Some(mplus1)) => {
                let mplus1 = candidate_cycles(mplus1);
                (
                    &monoisotopic + &mplus1,
                    Some((monoisotopic, mplus1, eligible.to_vec())),
                )
            }
            _ => (monoisotopic, None),
        };

        let normalized_xic = normalize_profiles(&dense_xic, CENTER_DILATIONS);
        let filtered_xic = filter_non_zero(&normalized_xic);

        let median_profile = median_axis_0(&normalized_xic);
        let median_profile_filtered = median_axis_0(&filtered_xic);
        let apex_col = profile_apex(
            &median_profile_filtered,
            candidate.cycle_center.saturating_sub(candidate.cycle_start),
        );
        let correlations = correlation_axis_0(&median_profile_filtered, &normalized_xic);

        let context_xic = context_window.map(|window| {
            let apex = candidate.cycle_start + apex_col;
            let (context_start, context_stop) = apex_window(apex, window.half_width, num_cycles);
            let context = s![.., context_start - start..context_stop - start];
            let monoisotopic = window_xic.slice(context);
            let dense_xic = match &window_mplus1 {
                None => monoisotopic.to_owned(),
                Some(mplus1) => &monoisotopic + &mplus1.slice(context),
            };
            ContextXic::new(dense_xic, apex - context_start, window.flank_min_distance)
        });

        let observation_intensities = dense_xic.sum_axis(Axis(1)).to_vec();
        let matched_mask = observation_intensities.iter().map(|&x| x > 0.0).collect();

        let (fragment_mz_observed, errors) = calculate_fragment_mz_and_errors(
            &dense_mz,
            isotopes
                .as_ref()
                .map_or(&dense_xic, |(monoisotopic, ..)| monoisotopic),
            &precursor.fragment_mz,
        );
        let mass_errors = fragment_mz_observed
            .iter()
            .zip(errors)
            .map(|(&mz, error)| (mz > 0.0).then_some(error))
            .collect();

        let coeluting = coeluting(&correlations);
        let extractor = extractor.with_cycles(candidate.cycle_start, candidate.cycle_stop);
        let isotope_xics = isotopes.map(|(monoisotopic, mplus1, eligible)| {
            let monoisotopic_intensities = monoisotopic.sum_axis(Axis(1)).to_vec();
            let counting: Vec<bool> = (0..eligible.len())
                .map(|i| {
                    counts_for_isotope_features(
                        eligible[i],
                        coeluting[i],
                        monoisotopic_intensities[i],
                    )
                })
                .collect();
            let mut mminus1 = Array2::zeros(monoisotopic.dim());
            extractor.fill_rows(&mut mminus1, isotope_rows(precursor, &counting, MMINUS1));
            IsotopeXics {
                eligible,
                mplus1,
                mminus1,
                monoisotopic,
                monoisotopic_intensities,
            }
        });

        Self {
            fitted_intensities: fit_to_profile(&dense_xic, &median_profile_filtered),
            library_share: shares(&precursor.fragment_intensity),
            observed_share: shares(&observation_intensities),
            coeluting,
            mass_errors,
            dense_xic,
            dense_mz,
            median_profile,
            median_profile_filtered,
            apex_col,
            num_profiles_filtered: filtered_xic.shape()[0],
            correlations,
            observation_intensities,
            matched_mask,
            isotope_xics,
            mobility,
            quadrupole_observations: extractor.into_observations(),
            ms1: None,
            shadow_xic: None,
            context_xic,
            apex_wide_peaks: None,
        }
    }

    /// The indices of `quadrupole_observations`.
    pub fn quadrupole_observation_indices(&self) -> Vec<usize> {
        self.quadrupole_observations
            .iter()
            .map(|&(index, _)| index)
            .collect()
    }

    /// The monoisotopic fragment XICs, which `dense_mz` belongs to.
    pub fn monoisotopic_xic(&self) -> &Array2<f32> {
        self.isotope_xics
            .as_ref()
            .map_or(&self.dense_xic, |isotopes| &isotopes.monoisotopic)
    }
}

/// The MS1 slice of one candidate: its isotope XICs over the MS1 scans within the candidate's RT range, from the
/// start of its first cycle up to the start of the cycle after its last. The blocks read the precursor's isotopes from
/// the precursor, not from here.
#[derive(Default)]
pub struct Ms1Observation {
    /// retention time of each MS1 scan of the slice
    pub scan_rt: Vec<f32>,
    /// isotope XICs M-1 .. M+(n-1) (`isotope_trace_mz`) at the MS1 mass tolerance: [isotope, scan]
    pub dense_xic: Array2<f32>,
    /// observed m/z of `dense_xic`: [isotope, scan]
    pub dense_mz: Array2<f32>,
    /// M0 and M+1 at ACCURATE_PPM: [2, scan]; empty with fewer than two library isotopes or without the MS1 block,
    /// which alone reads it
    pub dense_xic_accurate: Array2<f32>,
    /// m/z of the peak closest to M0 at the MS1 mass tolerance in each scan, 0 without a peak: [scan]; empty without
    /// the MS1 apex block, which alone reads it
    pub m0_closest_mz: Vec<f32>,
}

impl Ms1Observation {
    /// The isotope XICs of a precursor at `mono_mz` over the MS1 scans of the cycles of `candidate`, at
    /// `ms1_mass_tolerance`. Only the peaks in `scan_filter` count. With `accurate`, the slice also holds M0 and M+1 at
    /// ACCURATE_PPM. With `closest`, it also holds the m/z of the peak closest to M0 in each scan.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new<O: QuadrupoleObservationTrait>(
        ms1: &Ms1Data<O>,
        scan_filter: &O::ScanFilter,
        mono_mz: f32,
        charge: u8,
        num_isotopes: usize,
        candidate: &Candidate,
        rt_index: &RTIndex,
        ms1_mass_tolerance: f32,
        accurate: bool,
        closest: bool,
    ) -> Self {
        let rt_start = rt_index.rt[candidate.cycle_start];
        let rt_stop = rt_index.cycle_start_rt(candidate.cycle_stop);
        let (scan_start_idx, scan_stop_idx) = ms1.scan_range(rt_start, rt_stop);
        let n_scans = scan_stop_idx - scan_start_idx;
        let observation = &ms1.quadrupole_observation;
        let mz_index = MZIndex::global();

        let traces = isotope_trace_mz(mono_mz, charge, num_isotopes);
        let mut dense_xic = Array2::zeros((traces.len(), n_scans));
        let mut dense_mz = Array2::zeros((traces.len(), n_scans));
        for (k, &mz) in traces.iter().enumerate() {
            observation.for_each_peak(
                scan_filter,
                mz_index.tolerance_range(mz, ms1_mass_tolerance),
                scan_start_idx,
                scan_stop_idx,
                |scan, intensity, mz_idx| {
                    add_peak_with_mz(
                        &mut dense_xic[[k, scan]],
                        &mut dense_mz[[k, scan]],
                        intensity,
                        mz_index.mz[mz_idx],
                    )
                },
            );
        }

        let accurate_mz = &traces[ISOTOPES_BELOW..(ISOTOPES_BELOW + 2).min(traces.len())];
        let mut dense_xic_accurate = Array2::zeros((0, n_scans));
        if accurate && accurate_mz.len() == 2 {
            dense_xic_accurate = Array2::zeros((2, n_scans));
            for (k, &mz) in accurate_mz.iter().enumerate() {
                observation.for_each_peak(
                    scan_filter,
                    mz_index.tolerance_range(mz, ACCURATE_PPM),
                    scan_start_idx,
                    scan_stop_idx,
                    |scan, intensity, _| dense_xic_accurate[[k, scan]] += intensity,
                );
            }
        }

        let mut m0_closest_mz = Vec::new();
        if closest {
            let mut closest_mz = Array1::zeros(n_scans);
            observation.fill_closest_mz_slice(
                mz_index,
                scan_filter,
                &mut closest_mz.view_mut(),
                scan_start_idx,
                scan_stop_idx,
                ms1_mass_tolerance,
                traces[ISOTOPES_BELOW],
            );
            m0_closest_mz = closest_mz.to_vec();
        }

        Self {
            scan_rt: ms1
                .rt_values
                .as_slice()
                .expect("an owned Array1 is contiguous")[scan_start_idx..scan_stop_idx]
                .to_vec(),
            dense_xic,
            dense_mz,
            dense_xic_accurate,
            m0_closest_mz,
        }
    }
}

/// The shadow XICs of the fragments that `coeluting` marks. All other rows are 0.
fn shadow_xic<T: DIADataTrait>(
    dia_data: &T,
    quadrupole_observations: &[(usize, ScanFilterOf<T>)],
    precursor: &Precursor,
    candidate: &Candidate,
    mass_tolerance: f32,
    coeluting: &[bool],
) -> Array2<f32> {
    let extractor = XicExtractor::for_observations(
        dia_data,
        quadrupole_observations,
        candidate.cycle_start,
        candidate.cycle_stop,
        mass_tolerance,
    );
    let num_fragments = coeluting.len();
    let mut xic = Array2::zeros((SHADOW_CHARGES.len() * num_fragments, extractor.num_cycles()));
    extractor.fill_rows(
        &mut xic,
        shadow_mz(&precursor.fragment_mz)
            .into_iter()
            .enumerate()
            .filter(|(row, _)| coeluting[row % num_fragments]),
    );
    xic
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
