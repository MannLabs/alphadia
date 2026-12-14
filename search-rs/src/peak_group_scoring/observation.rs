//! What the feature blocks read of one candidate: its fragment XICs and their agreement with the median profile,
//! and the MS1 and detection slices of the blocks that need them. Everything is extracted here, once per candidate;
//! the blocks read the observation only.

use numpy::ndarray::{s, Array1, Array2, ArrayViewMut1, Axis};

use crate::candidate::Candidate;
use crate::dense_xic_observation::{DenseXICObservation, XicExtractor};
use crate::dia_data::Ms1Data;
use crate::isotope::{isotope_mz, IsotopeOffset, MMINUS1, MPLUS1};
use crate::mz_index::MZIndex;
use crate::peak_group_scoring::apex_coincidence::{cycle_range, fwhm_cycles, half_width};
use crate::peak_group_scoring::detection::shadow::shadow_mz;
use crate::peak_group_scoring::detection::window;
use crate::peak_group_scoring::feature_set::FeatureBlockId;
use crate::peak_group_scoring::fragment_isotope::counts_for_isotope_features;
use crate::peak_group_scoring::ms1::accuracy::ACCURATE_PPM;
use crate::peak_group_scoring::ms1::{isotope_trace_mz, ISOTOPES_BELOW};
use crate::peak_group_scoring::utils::{
    correlation_axis_0, filter_non_zero, median_axis_0, normalize_profiles,
};
use crate::peak_group_scoring::ScoringParameters;
use crate::precursor::{Precursor, PrecursorIsotopes};
use crate::quadrupole_observation::QuadrupoleObservation;
use crate::tims_dia_data::{TimsDIAData, TimsQuadrupoleObservation};
use crate::traits::{DIADataTrait, MobilityFilter, QuadrupoleObservationTrait};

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

/// The fragment XICs of a candidate over a cycle range around it.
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
    /// MS1 slice: only with the MS1 or the MS1 apex block in the feature set, and only with MS1 scans and library
    /// isotopes
    pub ms1: Option<Ms1Observation>,
    /// detection slice: only with the detection block in the feature set
    pub detection: Option<DetectionObservation>,
    /// fragment XICs over the cycles of the apex-coincidence block (`apex_coincidence::cycle_range`): only with that block in
    /// the feature set
    pub context_xic: Option<ContextXic>,
}

impl PeakGroupObservation {
    /// What the blocks of `params.feature_set` read of the candidate.
    ///
    /// With `isotope_eligible` (one value per fragment), the observation also holds the M+1 and M-1 XICs of the
    /// fragments, and the M+1 XIC of each eligible fragment adds to its fragment XIC. The M+1 peak carries a large
    /// part of a fragment's signal, so weak fragments give more signal.
    ///
    /// With the detection block, the fragment XICs are extracted once over the detection window (`detection::window`,
    /// which holds the candidate's cycles), and the candidate's cycles are copied out of it, so the other blocks see
    /// the same XICs as without it; the detection block reads the monoisotopic XICs of the window. With the MS1 or
    /// the MS1 apex block, the MS1 slice is extracted from the MS1 scans `ms1` (None: the run has none, or the
    /// library no isotopes) if the precursor has isotopes; the accurate-mass traces only with the MS1 block. With the
    /// apex-coincidence block, the extraction also covers `apex_coincidence::cycle_range` for `params.fwhm_rt`, and the
    /// observation holds the summed fragment XICs over it.
    pub fn for_feature_set<T: DIADataTrait>(
        dia_data: &T,
        precursor: &Precursor,
        candidate: &Candidate,
        params: &ScoringParameters,
        ms1: Option<Ms1Source>,
        isotope_eligible: Option<&[bool]>,
    ) -> Self {
        let feature_set = params.feature_set;
        let num_cycles = dia_data.rt_index().rt.len();
        let with_candidate = |(start, stop): (usize, usize)| {
            (
                start.min(candidate.cycle_start),
                stop.max(candidate.cycle_stop),
            )
        };
        let detection_cycles = feature_set
            .has_block(FeatureBlockId::Detection)
            .then(|| with_candidate(window(candidate.cycle_center, num_cycles)));
        let context_cycles = feature_set
            .has_block(FeatureBlockId::ApexCoincidence)
            .then(|| {
                let fwhm_cycles = fwhm_cycles(params.fwhm_rt, dia_data.rt_index().delta_t());
                cycle_range(candidate.cycle_center, half_width(fwhm_cycles), num_cycles)
            });
        let (start, stop) = [detection_cycles, context_cycles]
            .into_iter()
            .flatten()
            .fold(
                (candidate.cycle_start, candidate.cycle_stop),
                |range, other| (range.0.min(other.0), range.1.max(other.1)),
            );
        let mobility = precursor.mobility_filter(params.mobility_tolerance);
        let (mut observation, window_xic) = Self::extract(
            dia_data,
            precursor,
            candidate,
            params.mass_tolerance,
            mobility,
            isotope_eligible,
            start,
            stop,
            context_cycles,
        );
        if let Some((detection_start, detection_stop)) = detection_cycles {
            // the extraction can be wider for the other blocks; the detection block reads its own window only
            observation.detection = Some(DetectionObservation {
                dense_xic: window_xic
                    .slice(s![.., detection_start - start..detection_stop - start])
                    .to_owned(),
                apex_col: candidate.cycle_center - detection_start,
                shadow_xic: shadow_xic(
                    dia_data,
                    precursor,
                    candidate,
                    params.mass_tolerance,
                    mobility,
                ),
            });
        }

        let has_ms1_block = feature_set.has_block(FeatureBlockId::Ms1);
        let has_ms1_apex_block = feature_set.has_block(FeatureBlockId::Ms1Apex);
        if has_ms1_block || has_ms1_apex_block {
            observation.ms1 = ms1.zip(precursor.isotopes.as_ref()).map(|(ms1, isotopes)| {
                Ms1Observation::new(
                    ms1,
                    precursor.mz,
                    isotopes,
                    candidate,
                    &dia_data.rt_index().rt,
                    params.ms1_mass_tolerance,
                    mobility,
                    has_ms1_block,
                    has_ms1_apex_block,
                )
            });
        }
        observation
    }

    /// The observation of the candidate's cycles, with the XICs extracted over the cycles `start..stop`, which hold
    /// them and the context cycles of `context` (cycle range, flank distance), and the monoisotopic fragment XICs over
    /// `start..stop`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn extract<T: DIADataTrait>(
        dia_data: &T,
        precursor: &Precursor,
        candidate: &Candidate,
        mass_tolerance: f32,
        mobility: MobilityFilter,
        isotope_eligible: Option<&[bool]>,
        start: usize,
        stop: usize,
        context_cycles: Option<(usize, usize)>,
    ) -> (Self, Array2<f32>) {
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
        let context_xic = context_cycles.map(|(context_start, context_stop)| {
            let context = s![.., context_start - start..context_stop - start];
            let monoisotopic = window_xic.slice(context);
            ContextXic {
                dense_xic: match &window_mplus1 {
                    None => monoisotopic.to_owned(),
                    Some(mplus1) => &monoisotopic + &mplus1.slice(context),
                },
                cycle_start: context_start,
            }
        });
        let (dense_xic, isotopes) = match (isotope_eligible, window_mplus1) {
            (Some(eligible), Some(mplus1)) => {
                let mplus1 = candidate_cycles(&mplus1);
                (
                    &monoisotopic + &mplus1,
                    Some((monoisotopic, mplus1, eligible.to_vec())),
                )
            }
            _ => (monoisotopic, None),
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
            context_xic,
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

/// The MS1 scans of a run: the MS1 spectra on their own time axis, or the MS1 frames of a timsTOF run, one per
/// cycle, of which only the scans in the precursor's mobility window count.
#[derive(Clone, Copy)]
pub enum Ms1Source<'a> {
    Spectra(&'a Ms1Data),
    Tims(&'a TimsDIAData),
}

/// The MS1 peaks of one candidate's slice.
enum Ms1Peaks<'a> {
    Spectra(&'a QuadrupoleObservation),
    Tims(&'a TimsQuadrupoleObservation, Vec<bool>),
}

impl Ms1Peaks<'_> {
    #[allow(clippy::too_many_arguments)]
    fn fill_xic_and_mz(
        &self,
        xic: &mut ArrayViewMut1<f32>,
        mz_out: &mut ArrayViewMut1<f32>,
        start: usize,
        stop: usize,
        tolerance: f32,
        mz: f32,
    ) {
        let mz_index = MZIndex::global();
        match self {
            Ms1Peaks::Spectra(obs) => {
                obs.fill_xic_and_mz_slice(mz_index, &(), xic, mz_out, start, stop, tolerance, mz)
            }
            Ms1Peaks::Tims(obs, mask) => {
                obs.fill_xic_and_mz_slice(mz_index, mask, xic, mz_out, start, stop, tolerance, mz)
            }
        }
    }

    fn fill_xic(
        &self,
        xic: &mut ArrayViewMut1<f32>,
        start: usize,
        stop: usize,
        tolerance: f32,
        mz: f32,
    ) {
        let mz_index = MZIndex::global();
        match self {
            Ms1Peaks::Spectra(obs) => obs.fill_xic_slice(mz_index, xic, start, stop, tolerance, mz),
            Ms1Peaks::Tims(obs, mask) => QuadrupoleObservationTrait::fill_xic_slice(
                *obs, mz_index, mask, xic, start, stop, tolerance, mz,
            ),
        }
    }

    fn fill_closest_mz(
        &self,
        closest_mz: &mut ArrayViewMut1<f32>,
        start: usize,
        stop: usize,
        tolerance: f32,
        mz: f32,
    ) {
        let mz_index = MZIndex::global();
        match self {
            Ms1Peaks::Spectra(obs) => {
                obs.fill_closest_mz_slice(mz_index, closest_mz, start, stop, tolerance, mz)
            }
            Ms1Peaks::Tims(obs, mask) => {
                obs.fill_closest_mz_slice(mz_index, mask, closest_mz, start, stop, tolerance, mz)
            }
        }
    }
}

impl Ms1Observation {
    /// The isotope XICs of a precursor at `mono_mz` with `isotopes` over the MS1 scans of `candidate`'s cycles
    /// (`cycle_rt`: the RT of every cycle of the run), at `ms1_mass_tolerance`; on timsTOF data, only from the scans
    /// within `mobility`. With `accurate`, also M0 and M+1 at ACCURATE_PPM; with `closest`, also the m/z of the peak
    /// closest to M0 in each scan.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        ms1: Ms1Source,
        mono_mz: f32,
        isotopes: &PrecursorIsotopes,
        candidate: &Candidate,
        cycle_rt: &Array1<f32>,
        ms1_mass_tolerance: f32,
        mobility: MobilityFilter,
        accurate: bool,
        closest: bool,
    ) -> Self {
        let (peaks, scan_start_idx, scan_stop_idx, all_scan_rt) = match ms1 {
            Ms1Source::Spectra(ms1) => {
                let rt_start = cycle_rt[candidate.cycle_start];
                let rt_stop = cycle_rt
                    .get(candidate.cycle_stop)
                    .copied()
                    .unwrap_or(f32::INFINITY);
                let (start, stop) = ms1.scan_range(rt_start, rt_stop);
                let peaks = Ms1Peaks::Spectra(&ms1.quadrupole_observation);
                (peaks, start, stop, &ms1.rt_values)
            }
            Ms1Source::Tims(tims) => {
                let peaks =
                    Ms1Peaks::Tims(tims.ms1_observation(), tims.mobility_scan_mask(mobility));
                (peaks, candidate.cycle_start, candidate.cycle_stop, cycle_rt)
            }
        };
        let n_scans = scan_stop_idx - scan_start_idx;

        let traces = isotope_trace_mz(mono_mz, isotopes.charge, isotopes.abundance.len());
        let mut dense_xic = Array2::zeros((traces.len(), n_scans));
        let mut dense_mz = Array2::zeros((traces.len(), n_scans));
        for (k, &mz) in traces.iter().enumerate() {
            peaks.fill_xic_and_mz(
                &mut dense_xic.row_mut(k),
                &mut dense_mz.row_mut(k),
                scan_start_idx,
                scan_stop_idx,
                ms1_mass_tolerance,
                mz,
            );
        }

        let accurate_mz = &traces[ISOTOPES_BELOW..(ISOTOPES_BELOW + 2).min(traces.len())];
        let mut dense_xic_accurate = Array2::zeros((0, n_scans));
        if accurate && accurate_mz.len() == 2 {
            dense_xic_accurate = Array2::zeros((2, n_scans));
            for (k, &mz) in accurate_mz.iter().enumerate() {
                peaks.fill_xic(
                    &mut dense_xic_accurate.row_mut(k),
                    scan_start_idx,
                    scan_stop_idx,
                    ACCURATE_PPM,
                    mz,
                );
            }
        }

        let mut m0_closest_mz = Vec::new();
        if closest {
            let mut closest_mz = Array1::zeros(n_scans);
            peaks.fill_closest_mz(
                &mut closest_mz.view_mut(),
                scan_start_idx,
                scan_stop_idx,
                ms1_mass_tolerance,
                traces[ISOTOPES_BELOW],
            );
            m0_closest_mz = closest_mz.to_vec();
        }

        Self {
            scan_rt: all_scan_rt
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

/// The detection slice of one candidate, extracted with its fragment XICs when the feature set has the detection
/// block.
pub struct DetectionObservation {
    /// fragment XICs over `FLANK_MAX` cycles on both sides of the selection apex (`detection::window`), at least over
    /// the candidate's cycles: fragments x cycles. `PeakGroupObservation::dense_xic` is a copy of its candidate cycles.
    pub dense_xic: Array2<f32>,
    /// column of the selection apex in `dense_xic`
    pub apex_col: usize,
    /// XICs one 1+ and one 2+ isotope spacing below each fragment (`shadow_mz`) over the candidate's cycles
    pub shadow_xic: Array2<f32>,
}

/// The shadow XICs of `DetectionObservation`.
fn shadow_xic<T: DIADataTrait>(
    dia_data: &T,
    precursor: &Precursor,
    candidate: &Candidate,
    mass_tolerance: f32,
    mobility: MobilityFilter,
) -> Array2<f32> {
    DenseXICObservation::new(
        dia_data,
        precursor.mz,
        mobility,
        candidate.cycle_start,
        candidate.cycle_stop,
        mass_tolerance,
        &shadow_mz(&precursor.fragment_mz),
    )
    .dense_xic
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
