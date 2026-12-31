//! These tests cover the fit (known mixtures), the ions that count as one signal, and which candidates have most of their
//! evidence for themselves.

use super::algorithm::{self, CandidatePeak};
use super::fit::{MixedSpectrum, NoiseModel};
use super::ion_index::{IonIndex, Match};
use super::signal::LibraryIons;
use super::{best_first, SignalDeconvolution};
use crate::candidate::Candidate;
use crate::constants::PPM;
use crate::dia_data::DIAData;
use crate::mz_index::MZIndex;
use crate::peak_group_scoring::tests::feature_sets::{dia_data, library_columns, APEX_CYCLE};
use crate::speclib_flat::{LibraryColumns, SpecLibFlat};
use crate::traits::MobilityFilter;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

const TOLERANCE: f32 = 7.0;
const FWHM_MOBILITY: f32 = 0.02;
const WINDOWS: [[f32; 2]; 2] = [[500.0, 502.0], [502.0, 504.0]];
const NUM_CYCLES: usize = 10;
const PEAK_CYCLES: usize = 5;
const INTENSITY: f32 = 1000.0;
/// Relative m/z difference well inside the mass tolerance
const SMALL_MASS_ERROR: f32 = 2e-6;

/// The rows of a candidate (column 0) and a competitor that share the first three ions; each has three other ions.
const THREE_SHARED_IONS: [[f64; 2]; 9] = [
    [1.0, 1.0],
    [1.0, 1.0],
    [1.0, 1.0],
    [0.0, 1.0],
    [0.0, 1.0],
    [0.0, 1.0],
    [1.0, 0.0],
    [1.0, 0.0],
    [1.0, 0.0],
];

fn own_evidence(observed: [f64; 9]) -> f64 {
    let ions: Vec<_> = (THREE_SHARED_IONS.iter().enumerate())
        .flat_map(|(row, library)| [(row, 0, library[0]), (row, 1, library[1])])
        .collect();
    MixedSpectrum::new(observed.to_vec(), &ions, 2).own_evidence(&NoiseModel::new(1.0))
}

/// Whether more than half of the evidence for each candidate is its own.
fn has_own_signal(run: &DIAData, peaks: &[CandidatePeak]) -> Vec<bool> {
    let share = algorithm::own_evidence(run, peaks, TOLERANCE, FWHM_MOBILITY);
    share.into_iter().map(|share| share > 0.5).collect()
}

/// A run with the windows `WINDOWS`. Each `(window, first cycle, ions)` elutes over `PEAK_CYCLES` cycles with
/// `INTENSITY` per ion. The intensities of peptides that share an ion add up, as in a real spectrum.
fn run(peptides: &[(usize, usize, &[f32])]) -> DIAData {
    let spectra: Vec<(f32, Vec<(f32, f32)>)> = (0..NUM_CYCLES * WINDOWS.len())
        .map(|scan| {
            let (cycle, window) = (scan / WINDOWS.len(), scan % WINDOWS.len());
            let mut mz: Vec<f32> = peptides
                .iter()
                .filter(|(w, first, _)| {
                    *w == window && (*first..first + PEAK_CYCLES).contains(&cycle)
                })
                .flat_map(|(_, _, ions)| ions.iter().copied())
                .collect();
            mz.sort_by(f32::total_cmp);
            let peaks = mz
                .chunk_by(|a, b| a == b)
                .map(|ion| (ion[0], INTENSITY * ion.len() as f32))
                .collect();
            (scan as f32, peaks)
        })
        .collect();
    DIAData::from_spectra(&WINDOWS, &spectra)
}

fn candidate(precursor_mz: f32, first_cycle: usize, ions: &[f32]) -> CandidatePeak {
    CandidatePeak {
        precursor_mz,
        precursor_charge: 2,
        mobility: MobilityFilter::Any,
        apex_cycle: first_cycle + PEAK_CYCLES / 2,
        first_cycle,
        elution: vec![1.0 / PEAK_CYCLES as f64; PEAK_CYCLES],
        ions: LibraryIons::new(
            ions.to_vec(),
            vec![1.0; ions.len()],
            MZIndex::global(),
            TOLERANCE,
        ),
    }
}

/// `n` ions at `first, first + 10, ...`
fn ions(first: f32, n: usize) -> Vec<f32> {
    (0..n).map(|i| first + 10.0 * i as f32).collect()
}

/// The first `n` of `shared`, followed by the ions `own`, ordered by m/z.
fn sharing(shared: &[f32], n: usize, own: &[f32]) -> Vec<f32> {
    let mut mz = [&shared[..n], own].concat();
    mz.sort_by(f32::total_cmp);
    mz
}

#[test]
fn test_no_own_evidence_when_the_competitor_explains_all_signal() {
    // given: the three ions that only the candidate has are absent
    let observed = [100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 0.0, 0.0, 0.0];

    // when, then
    let own = own_evidence(observed);
    assert!(own < 0.01, "{own}");
}

#[test]
fn test_own_evidence_of_a_weak_candidate_under_a_strong_competitor() {
    // given: both are present, the competitor is 100 times stronger
    let observed = [
        10_100.0, 10_100.0, 10_100.0, 10_000.0, 10_000.0, 10_000.0, 100.0, 100.0, 100.0,
    ];

    // when, then: the three own ions stay as evidence
    let own = own_evidence(observed);
    assert!(own > 0.5, "{own}");
}

#[test]
fn test_all_evidence_is_own_when_the_competitor_is_absent() {
    // given: only the ions of the candidate have signal
    let observed = [100.0, 100.0, 100.0, 0.0, 0.0, 0.0, 100.0, 100.0, 100.0];

    // when, then
    let own = own_evidence(observed);
    assert!(own > 0.8, "{own}");
}

#[test]
fn test_a_candidate_without_signal_has_nothing_to_lose() {
    assert_eq!(own_evidence([0.0; 9]), 1.0);
}

#[test]
fn test_rider_is_removed_and_co_eluting_peptide_is_kept() {
    // given: a present peptide, a candidate that only has signal on four of its ions, and a present peptide that
    // shares the same four ions
    let present = ions(300.0, 10);
    let rider = sharing(&present, 4, &ions(305.0, 6));
    let co_eluting = sharing(&present, 4, &ions(307.0, 6));
    let data = run(&[(0, 0, &present), (0, 0, &co_eluting)]);
    let peaks = [
        candidate(500.5, 0, &present),
        candidate(500.7, 0, &rider),
        candidate(500.9, 0, &co_eluting),
    ];

    // when
    let kept = has_own_signal(&data, &peaks);

    // then
    assert_eq!(kept, [true, false, true]);
}

#[test]
fn test_only_a_better_candidate_competes() {
    // given: the rider has the better score
    let present = ions(300.0, 10);
    let rider = sharing(&present, 4, &ions(305.0, 6));
    let data = run(&[(0, 0, &present)]);
    let peaks = [candidate(500.7, 0, &rider), candidate(500.5, 0, &present)];

    // when
    let kept = has_own_signal(&data, &peaks);

    // then: the rider explains only four of the ten ions of the present peptide
    assert_eq!(kept, [true, true]);
}

#[test]
fn test_ions_compete_when_they_pick_up_the_same_raw_peak() {
    // given: the library m/z of the rider differs a little from the m/z of the peaks
    let present = ions(300.0, 10);
    let shifted: Vec<f32> = present
        .iter()
        .map(|mz| mz * (1.0 + SMALL_MASS_ERROR))
        .collect();
    let rider = sharing(&shifted, 4, &ions(305.0, 6));
    let data = run(&[(0, 0, &present)]);
    let peaks = [candidate(500.5, 0, &present), candidate(500.7, 0, &rider)];

    // when
    let kept = has_own_signal(&data, &peaks);

    // then
    assert_eq!(kept, [true, false]);
}

#[test]
fn test_no_competition_between_separate_peaks() {
    // given: the same ions elute twice, the second time without the other ions
    let present = ions(300.0, 10);
    let rider = sharing(&present, 4, &ions(305.0, 6));
    let data = run(&[(0, 0, &present), (0, PEAK_CYCLES, &present[..4])]);
    let peaks = [
        candidate(500.5, 0, &present),
        candidate(500.7, PEAK_CYCLES, &rider),
    ];

    // when
    let kept = has_own_signal(&data, &peaks);

    // then
    assert_eq!(kept, [true, true]);
}

#[test]
fn test_competition_through_the_precursor_isotopes() {
    // given: the monoisotopic peak of the better candidate is in window 0, its M+1 peak at 502.3 in window 1
    let present = ions(300.0, 10);
    let rider = sharing(&present, 4, &ions(305.0, 6));
    let data = run(&[(0, 0, &present), (1, 0, &present)]);
    let peaks = [candidate(501.8, 0, &present), candidate(503.0, 0, &rider)];

    // when
    let kept = has_own_signal(&data, &peaks);

    // then
    assert_eq!(kept, [true, false]);
}

#[test]
fn test_no_competition_between_windows() {
    // given: no isotope of the better candidate is in window 1
    let present = ions(300.0, 10);
    let rider = sharing(&present, 4, &ions(305.0, 6));
    let data = run(&[(0, 0, &present), (1, 0, &present[..4])]);
    let peaks = [candidate(500.1, 0, &present), candidate(503.0, 0, &rider)];

    // when
    let kept = has_own_signal(&data, &peaks);

    // then
    assert_eq!(kept, [true, true]);
}

#[test]
fn test_no_candidates() {
    assert!(has_own_signal(&run(&[]), &[]).is_empty());
}

#[test]
fn test_best_first_breaks_ties_by_the_candidate() {
    // given: the rows 0 and 2 have the same score
    let order = best_first(&[7, 3, 5], &[0, 1, 0], &[0.2, 0.1, 0.2]).unwrap();

    // then: each PSM keeps its row
    assert_eq!(order, [(1, (3, 1)), (2, (5, 0)), (0, (7, 0))]);
}

#[test]
fn test_best_first_checks_its_input() {
    assert!(best_first(&[1, 2], &[0], &[0.1, 0.2]).is_err());
    assert!(best_first(&[1], &[0], &[f64::NAN]).is_err());
}

#[test]
fn test_a_candidate_at_another_mobility_is_no_competitor() {
    // given: two candidates with the same ions at the same time, and mobility windows that touch or not
    let shared = ions(300.0, 6);
    let run = run(&[(0, 2, &shared)]);
    let peaks_at = |mobilities: [f32; 2]| {
        mobilities.map(|mobility| CandidatePeak {
            mobility: MobilityFilter::Window {
                mobility,
                tolerance: 0.01,
            },
            ..candidate(501.0, 2, &shared)
        })
    };

    // when / then: only at the same mobility, the better candidate explains the signal of the other one
    let own = |mobilities| {
        algorithm::own_evidence(&run, &peaks_at(mobilities), TOLERANCE, FWHM_MOBILITY)
            .into_iter()
            .map(|share| share > 0.5)
            .collect::<Vec<bool>>()
    };
    assert_eq!(own([1.0, 1.0]), [true, false]);
    assert_eq!(own([1.0, 1.1]), [true, true]);
}

#[test]
fn test_the_ion_index_finds_the_pairs_of_a_full_comparison() {
    // given: candidates in both windows, at all times and with peaks of different lengths, with ions close to each other
    let mut rng = StdRng::seed_from_u64(0);
    let data = run(&[]);
    let peaks: Vec<CandidatePeak> = (0..60)
        .map(|_| {
            let mut mz: Vec<f32> = (0..20).map(|_| rng.random_range(400.0..400.2)).collect();
            mz.sort_by(f32::total_cmp);
            let window = WINDOWS[rng.random_range(0..WINDOWS.len())];
            let length = rng.random_range(1..=PEAK_CYCLES);
            let mut peak = candidate(
                window[0] + 0.5,
                rng.random_range(0..NUM_CYCLES - length),
                &mz,
            );
            peak.elution.truncate(length);
            peak
        })
        .collect();
    let is_strong = |ion: usize| ion.is_multiple_of(3);

    // when
    let index = IonIndex::new(&data, &peaks, 0, FWHM_MOBILITY, |c| {
        (0..peaks[c].ions.mz.len()).filter(|&ion| is_strong(ion))
    });

    // then
    let mut num_matches = 0;
    for (c, peak) in peaks.iter().enumerate() {
        let mut expected = Vec::new();
        for (other, other_peak) in peaks.iter().enumerate() {
            let overlap = other != c
                && other_peak.precursor_mz == peak.precursor_mz
                && other_peak.first_cycle < peak.cycle_stop()
                && peak.first_cycle < other_peak.cycle_stop();
            for (ion, mz) in peak.ions.mz.iter().enumerate().filter(|_| overlap) {
                let tolerance = TOLERANCE * PPM * mz;
                expected.extend(
                    (other_peak.ions.mz.iter().enumerate())
                        .filter(|&(i, m)| {
                            is_strong(i) && (mz - tolerance..=mz + tolerance).contains(m)
                        })
                        .map(|(other_ion, _)| Match {
                            other,
                            ion,
                            other_ion,
                        }),
                );
            }
        }
        num_matches += expected.len();
        assert_eq!(index.matches(&data, &peaks, c, TOLERANCE), expected);
    }
    assert!(num_matches > 1000, "{num_matches}");
}

#[test]
fn test_library_mobilities_have_no_effect_without_ion_mobility() {
    // given: a run without ion mobility and a library with one
    let library = SpecLibFlat::new(LibraryColumns {
        precursor_mobility_library: vec![1.0],
        ..library_columns()
    })
    .unwrap();
    let candidate = Candidate::new(0, 0, 1.0, APEX_CYCLE - 3, APEX_CYCLE, APEX_CYCLE + 3);
    let deconvolution = SignalDeconvolution::new(TOLERANCE, 5.0, FWHM_MOBILITY).unwrap();

    // when
    let peak = deconvolution.candidate_peak(&dia_data(), &library, &candidate, true);

    // then: the peptide competes with those at any mobility
    assert_eq!(peak.unwrap().mobility, MobilityFilter::Any);
}
