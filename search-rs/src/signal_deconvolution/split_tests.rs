//! These tests cover how shared signal is divided, and which twins and forms stay.

use super::algorithm::CandidatePeak;
use super::peptide::Peptide;
use super::signal::LibraryIons;
use super::split::{resolve, Resolved, Split, SplitFeatures};
use crate::dia_data::DIAData;
use crate::mz_index::MZIndex;
use crate::traits::MobilityFilter;

const TOLERANCE: f32 = 7.0;
const FWHM_RT: f32 = 4.0;
const FWHM_MOBILITY: f32 = 0.02;
/// Decoy logit of the first FDR
const LOGIT: f32 = -2.0;
const NUM_CYCLES: usize = 40;
const PEAK_CYCLES: usize = 7;
/// Ions that no other peptide of a test has
const OWN_A: [f32; 2] = [201.0, 211.0];
const OWN_B: [f32; 2] = [301.0, 311.0];
const SHARED: [f32; 2] = [401.0, 411.0];

/// A run with one cycle per second, one window from 500 to 502 and one from 502 to 504. Every spectrum of both has the
/// peaks `OWN_A`, `OWN_B` and `SHARED` with the given intensities.
fn run(own_a: f32, own_b: f32, shared: f32) -> DIAData {
    let ions = [(OWN_A, own_a), (OWN_B, own_b), (SHARED, shared)];
    let peaks: Vec<(f32, f32)> = ions
        .into_iter()
        .filter(|&(_, intensity)| intensity > 0.0)
        .flat_map(|(mz, intensity)| mz.map(|mz| (mz, intensity)))
        .collect();
    let spectra: Vec<(f32, Vec<(f32, f32)>)> = (0..2 * NUM_CYCLES)
        .map(|scan| ((scan / 2) as f32, peaks.clone()))
        .collect();
    DIAData::from_spectra(&[[500.0, 502.0], [502.0, 504.0]], &spectra)
}

/// A peptide with equal library intensities. The ions are ordered by m/z.
fn peptide(precursor_mz: f32, apex_cycle: usize, ions: &[[f32; 2]]) -> CandidatePeak {
    CandidatePeak {
        precursor_mz,
        precursor_charge: 2,
        mobility: MobilityFilter::Any,
        apex_cycle,
        first_cycle: apex_cycle - PEAK_CYCLES / 2,
        elution: vec![1.0 / PEAK_CYCLES as f64; PEAK_CYCLES],
        ions: LibraryIons::new(
            ions.concat(),
            vec![1.0; 2 * ions.len()],
            MZIndex::global(),
            TOLERANCE,
        ),
    }
}

/// The split of A at m/z 501 and cycle 10, and B at `mz_b` and `apex_b`.
fn split(run: &DIAData, mz_b: f32, apex_b: usize, is_plausible: [bool; 2]) -> Split {
    let peaks = vec![
        peptide(501.0, 10, &[OWN_A, SHARED]),
        peptide(mz_b, apex_b, &[OWN_B, SHARED]),
    ];
    Split::new(run, peaks, &is_plausible, FWHM_RT, FWHM_MOBILITY, TOLERANCE)
}

/// A and B in the proportion 3 : 1
fn mixture() -> DIAData {
    run(300.0, 100.0, 400.0)
}

fn assert_shares(split: &Split, c: usize, expected: [f64; 4]) {
    let shares = split.own_share(c);
    for (share, expected) in shares.iter().zip(expected) {
        assert!((share - expected).abs() < 1e-3, "{shares:?} of peptide {c}");
    }
}

#[test]
fn test_shared_ions_are_divided_in_proportion_to_the_abundances() {
    // given / when: two co-eluting peptides in the proportion 3 : 1
    let split = split(&mixture(), 501.5, 10, [true, true]);

    // then: the own ions stay, and each shared ion is divided 3 : 1
    assert_shares(&split, 0, [1.0, 1.0, 0.75, 0.75]);
    assert_shares(&split, 1, [1.0, 1.0, 0.25, 0.25]);
}

#[test]
fn test_no_claim_from_another_window_time_or_an_implausible_peptide() {
    // given: B in the next window, B at another time, and an implausible B
    let run = mixture();
    let splits = [
        split(&run, 503.0, 10, [true, true]),
        split(&run, 501.5, 25, [true, true]),
        split(&run, 501.5, 10, [true, false]),
    ];

    // then: A keeps all its signal
    for split in &splits {
        assert_shares(split, 0, [1.0; 4]);
    }
    // and the plausible A still claims signal of the implausible B
    assert!(splits[2].own_share(1)[2] < 0.5);
}

#[test]
fn test_a_competitor_at_the_edge_of_the_window_takes_less() {
    // given / when: B elutes 4 cycles after A
    let split = split(&mixture(), 501.5, 14, [true, true]);
    let shares = split.own_share(0);

    // then: it takes less than its quarter at the same apex
    assert!(shares[2] > 0.8 && shares[2] < 1.0, "{shares:?}");
}

#[test]
fn test_a_peptide_whose_own_ions_are_absent_gets_nothing() {
    // given / when: only A has signal on its own ions
    let split = split(&run(100.0, 0.0, 100.0), 501.5, 10, [true, true]);

    // then
    assert_shares(&split, 0, [1.0; 4]);
    assert_shares(&split, 1, [1.0, 1.0, 0.0, 0.0]);
}

#[test]
fn test_the_features_describe_the_own_part() {
    // given / when
    let split = split(&mixture(), 501.5, 10, [true, true]);
    let [a, b] = [0, 1].map(|c| split.features(c, LOGIT));

    // then: A keeps 300 on each of its four ions, which fits its equal library intensities
    assert_eq!(a.split_logit, LOGIT);
    assert!((a.split_log_abundance - 1201f32.log10()).abs() < 1e-3);
    assert!((a.split_cosine - 1.0).abs() < 1e-3);
    assert!(a.split_cosine_gain > 0.0);
    assert!(a.split_misfit < 1e-3);
    // and the shared ions are not unique to either
    assert_eq!(a.split_num_unique, 2.0);
    assert_eq!(b.split_num_unique, 2.0);
}

#[test]
fn test_no_signal_gives_finite_features() {
    let peaks = vec![peptide(501.0, 10, &[OWN_A])];
    let split = Split::new(
        &run(0.0, 1.0, 1.0),
        peaks,
        &[true],
        FWHM_RT,
        FWHM_MOBILITY,
        TOLERANCE,
    );
    let expected = SplitFeatures {
        split_logit: LOGIT,
        ..Default::default()
    };
    assert_eq!(split.features(0, LOGIT), expected);
}

/// What happens to B, the best PSM, and A. All ions have the intensity 100, but the own ions of B `own_b`.
fn resolved(own_b: f32, sequence: [u64; 2], form: [u64; 2], apex_b: usize) -> Resolved {
    let split = split(&run(100.0, own_b, 100.0), 501.5, apex_b, [true, true]);
    let twins = split.twins();
    let peptides = [0, 1].map(|i| peptide_of(sequence[i], form[i]));
    resolve(&twins, &split.into_apex(), &[1, 0], &peptides)
}

fn peptide_of(sequence: u64, form: u64) -> Peptide {
    Peptide {
        sequence,
        form,
        ions: form,
    }
}

/// Whether B and A stay. Only the PSMs that stay explain signal of others.
fn stays(own_b: f32, sequence: [u64; 2], form: [u64; 2], apex_b: usize) -> Vec<bool> {
    let resolved = resolved(own_b, sequence, form, apex_b);
    assert_eq!(resolved.stays, resolved.explains);
    resolved.stays
}

#[test]
fn test_twins_stay_by_their_unshared_evidence() {
    // B without its own ions goes, although it has the better score
    assert_eq!(stays(0.0, [0, 1], [0, 1], 10), [false, true]);
    // both stay if both have their own ions
    assert_eq!(stays(100.0, [0, 1], [0, 1], 10), [true, true]);
    // another time or the same sequence: no twins
    assert_eq!(stays(0.0, [0, 1], [0, 1], 14), [true, true]);
    assert_eq!(stays(0.0, [0, 0], [0, 1], 10), [true, true]);
}

#[test]
fn test_neither_twin_stays_if_the_signal_does_not_tell() {
    // given: two peptides whose own ions are both absent
    let split = split(&run(0.0, 0.0, 100.0), 501.5, 10, [true, true]);

    // when / then
    let twins = split.twins();
    let apex = split.into_apex();
    let peptides = [peptide_of(0, 0), peptide_of(1, 1)];
    let resolved = resolve(&twins, &apex, &[0, 1], &peptides);
    assert_eq!(resolved.stays, [false, false]);
    // but the signal is there, so both explain it
    assert_eq!(resolved.explains, [true, true]);
    // and a PSM whose twin is not among the PSMs stays
    assert_eq!(resolve(&twins, &apex, &[1], &peptides[1..]).stays, [true]);
}

#[test]
fn test_the_best_of_one_form_stays_at_the_same_time() {
    // the same form 0 and 14 - 10 = 4 s apart
    assert_eq!(stays(100.0, [0, 0], [0, 0], 10), [true, false]);
    assert_eq!(stays(100.0, [0, 0], [0, 0], 14), [true, true]);
}

#[test]
fn test_only_the_signal_at_the_same_mobility_is_divided() {
    // given: A and B in the proportion 3 : 1, with mobility peaks of the width FWHM_MOBILITY
    let run = mixture();
    let shares_with_b_at = |mobility_b: f32| {
        let at = |mobility: f32| MobilityFilter::Window {
            mobility,
            tolerance: 0.02,
        };
        let mut a = peptide(501.0, 10, &[OWN_A, SHARED]);
        let mut b = peptide(501.5, 10, &[OWN_B, SHARED]);
        (a.mobility, b.mobility) = (at(1.0), at(mobility_b));
        Split::new(
            &run,
            vec![a, b],
            &[true; 2],
            FWHM_RT,
            FWHM_MOBILITY,
            TOLERANCE,
        )
        .own_share(0)
    };

    // when: B is at the mobility of A, at the edge of its window and at another mobility
    let [same, edge, other] = [1.0, 1.02, 1.1].map(shares_with_b_at);

    // then: B claims its full part, about half of it, and nothing
    let expected = |overlap: f64| 3.0 / (3.0 + overlap);
    assert!((same[2] - expected(1.0)).abs() < 1e-3, "{same:?}");
    assert!((edge[2] - expected(0.51)).abs() < 1e-2, "{edge:?}");
    assert_eq!(other, [1.0; 4]);
}
