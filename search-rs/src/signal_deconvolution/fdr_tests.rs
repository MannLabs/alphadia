//! These tests cover which PSMs the second FDR compares, removes and ranks.

use super::fdr::{best_of_same_ions, rank, Psm, Removed, ScoredPsm};
use super::peptide::{number_peptides, Peptide};
use super::{sort_best_first, SignalDeconvolution};
use crate::candidate::Candidate;
use crate::dia_data::DIAData;
use crate::speclib_flat::{LibraryColumns, SpecLibFlat};

const NUM_CYCLES: usize = 20;
const APEX: usize = 10;
const INTENSITY: f32 = 1000.0;
/// Ions of the peptide that is there
const PRESENT: [f32; 6] = [301.0, 311.0, 321.0, 331.0, 341.0, 351.0];
/// Ions without signal
const ABSENT: [f32; 3] = [401.0, 411.0, 421.0];
/// Ions of another peptide that is there
const PRESENT_TOO: [f32; 6] = [501.0, 511.0, 521.0, 531.0, 541.0, 551.0];

/// A run with one cycle per second and one window. Every spectrum has the peaks `PRESENT` and `PRESENT_TOO`.
fn run() -> DIAData {
    let peaks: Vec<(f32, f32)> = (PRESENT.into_iter().chain(PRESENT_TOO))
        .map(|mz| (mz, INTENSITY))
        .collect();
    let spectra: Vec<(f32, Vec<(f32, f32)>)> = (0..NUM_CYCLES)
        .map(|cycle| (cycle as f32, peaks.clone()))
        .collect();
    DIAData::from_spectra(&[[600.0, 602.0]], &spectra)
}

/// A library with one precursor for each of `ions`, and its candidates at `APEX`.
fn library(ions: &[Vec<f32>]) -> (SpecLibFlat, Vec<Candidate>) {
    let stop: Vec<usize> = (1..=ions.len()).map(|n| ions[..n].concat().len()).collect();
    let (num, num_ions) = (ions.len(), ions.concat().len());
    let columns = LibraryColumns {
        precursor_idx: (0..num).collect(),
        precursor_mz_library: vec![601.0; num],
        precursor_rt_library: vec![APEX as f32; num],
        precursor_naa: vec![10; num],
        flat_frag_start_idx: (0..num)
            .map(|p| if p == 0 { 0 } else { stop[p - 1] })
            .collect(),
        flat_frag_stop_idx: stop,
        fragment_mz_library: ions.concat(),
        fragment_intensity: vec![1.0; num_ions],
        fragment_cardinality: vec![1; num_ions],
        fragment_charge: vec![1; num_ions],
        fragment_loss_type: vec![0; num_ions],
        fragment_number: vec![3; num_ions],
        fragment_position: vec![3; num_ions],
        fragment_type: vec![b'y'; num_ions],
        ..LibraryColumns::default()
    }
    .with_default_annotations();
    let candidates = (0..num)
        .map(|p| Candidate::new(p, 0, 1.0, APEX - 3, APEX, APEX + 4))
        .collect();
    (SpecLibFlat::new(columns).unwrap(), candidates)
}

/// Targets with different sequences and elution groups, from the best to the worst.
fn psms(candidates: &[Candidate]) -> Vec<Psm<'_>> {
    (candidates.iter().enumerate())
        .map(|(row, candidate)| Psm {
            row,
            candidate,
            proba: 0.01 * (row + 1) as f64,
            is_plausible: true,
            is_decoy: false,
            elution_group: row as i64,
            channel: 0,
            peptide: Peptide {
                sequence: row as u64,
                form: row as u64,
                ions: row as u64,
            },
        })
        .collect()
}

/// The PSMs that stay, as rows, and what was removed.
fn second_fdr(
    ions: &[Vec<f32>],
    change: impl Fn(&mut [Psm]),
    test_own_evidence: bool,
    competitive: bool,
) -> (Vec<usize>, Vec<ScoredPsm>, Removed) {
    let (library, candidates) = library(ions);
    let mut psms = psms(&candidates);
    change(&mut psms);
    let deconvolution = SignalDeconvolution::new(7.0, 4.0, 0.01).unwrap();
    let (psms, scored, removed) = deconvolution
        .second_fdr(&run(), &library, psms, test_own_evidence, competitive, 0)
        .unwrap();
    let rows = scored.iter().map(|scored| psms[scored.psm].row).collect();
    (rows, scored, removed)
}

/// The peptide that is there, one that only has signal on two of its ions, and another peptide that is there.
fn with_rider() -> [Vec<f32>; 3] {
    [
        PRESENT.to_vec(),
        [&PRESENT[..2], &ABSENT].concat(),
        PRESENT_TOO.to_vec(),
    ]
}

#[test]
fn test_a_psm_without_signal_of_its_own_goes() {
    let (rows, scored, removed) = second_fdr(&with_rider(), |_| {}, true, true);

    assert_eq!(rows, [0, 2]);
    let expected = Removed {
        explained: 1,
        ..Removed::default()
    };
    assert_eq!(removed, expected);
    assert!(scored.iter().all(|scored| scored.q_value == 0.0));
}

#[test]
fn test_without_the_test_of_the_own_evidence_it_stays() {
    let (rows, _, removed) = second_fdr(&with_rider(), |_| {}, false, true);

    assert_eq!(rows, [0, 1, 2]);
    assert_eq!(removed, Removed::default());
}

#[test]
fn test_shared_signal_raises_the_decoy_logit() {
    // given: a PSM that shares one of its ions, which are all there, and the same PSM without a better one
    let sharing = [&PRESENT[..1], &PRESENT_TOO].concat();
    let shared = second_fdr(&[PRESENT.to_vec(), sharing.clone()], |_| {}, true, true).1;
    let alone = second_fdr(&[ABSENT.to_vec(), sharing], |_| {}, true, true).1;

    // then: it stays, with a worse score than alone
    let logit_of = |scored: &[ScoredPsm]| {
        let of_psm = scored.iter().find(|scored| scored.psm == 1);
        of_psm.unwrap().logit
    };
    assert!(logit_of(&shared) > logit_of(&alone) + 0.05);
}

#[test]
fn test_undecided_twins_go_but_explain_the_signal_of_others() {
    // given: two peptides that share the signal and whose other ions are absent, and a rider on this signal
    let twin = |absent: f32| [&PRESENT[..], &[absent]].concat();
    let rider = [&PRESENT[..2], &ABSENT[2..]].concat();
    let ions = [twin(ABSENT[0]), twin(ABSENT[1]), rider];

    // when
    let (rows, _, removed) = second_fdr(&ions, |_| {}, true, true);

    // then: the rider is not left as the only explanation
    assert!(rows.is_empty(), "{rows:?}");
    assert_eq!((removed.twins, removed.explained), (2, 1));
}

#[test]
fn test_only_the_best_of_an_elution_group_and_channel_stays() {
    // given: PSMs with signal of their own in one elution group, of which one is in another channel
    let ions = [PRESENT.to_vec(), PRESENT_TOO.to_vec(), ABSENT.to_vec()];
    let one_group = |psms: &mut [Psm]| {
        psms.iter_mut().for_each(|psm| psm.elution_group = 0);
        psms[2].channel = 4;
    };

    // when / then
    let rows_of = |competitive| second_fdr(&ions, one_group, false, competitive).0;
    assert_eq!(rows_of(true), [0, 2]);
    assert_eq!(rows_of(false), [0, 1, 2]);
}

#[test]
fn test_all_psms_stay_if_none_is_confident() {
    // given: the best PSM is a decoy, so the lowest q-value is 1 / 2
    let (rows, scored, removed) =
        second_fdr(&with_rider(), |psms| psms[0].is_decoy = true, true, true);

    assert_eq!(rows, [0, 1, 2]);
    assert_eq!(removed, Removed::default());
    assert!(scored.iter().all(|scored| scored.q_value == 0.5));
}

#[test]
fn test_no_psms() {
    let (rows, _, removed) = second_fdr(&[], |_| {}, true, true);

    assert!(rows.is_empty());
    assert_eq!(removed, Removed::default());
}

#[test]
fn test_the_best_of_the_same_ions_stays_at_one_time() {
    // given: after the best PSM at 10 s, others with the same ions at 12.9 s and 13.1 s, and with other ions at 10 s
    let ions = vec![Vec::new(); 4];
    let (_, candidates) = library(&ions);
    let mut psms = psms(&candidates);
    for (psm, ions) in psms.iter_mut().zip([0, 0, 0, 1]) {
        psm.peptide.ions = ions;
    }

    // when
    let time = [10.0, 12.9, 13.1, 10.0];
    let best = best_of_same_ions(psms, |psm| time[psm.row]);

    // then
    let rows: Vec<usize> = best.iter().map(|psm| psm.row).collect();
    assert_eq!(rows, [0, 2, 3]);
}

#[test]
fn test_rank_puts_decoys_first_on_a_tie() {
    // given: a target, a tie of two targets and a decoy, and a worse target
    let ions = vec![Vec::new(); 5];
    let (_, candidates) = library(&ions);
    let mut psms = psms(&candidates);
    psms[3].is_decoy = true;
    let mut scored: Vec<ScoredPsm> = [1.0, -1.0, 0.0, 0.0, 0.0]
        .into_iter()
        .enumerate()
        .map(|(psm, logit)| ScoredPsm {
            psm,
            logit,
            q_value: f64::NAN,
        })
        .collect();

    // when
    rank(&mut scored, &psms);

    // then
    let order: Vec<usize> = scored.iter().map(|scored| scored.psm).collect();
    let q_values: Vec<f64> = scored.iter().map(|scored| scored.q_value).collect();
    assert_eq!(order, [1, 3, 2, 4, 0]);
    assert_eq!(q_values, [0.0, 0.25, 0.25, 0.25, 0.25]);
}

#[test]
fn test_sort_best_first_breaks_ties_by_the_precursor_and_rejects_nan() {
    let ions = vec![Vec::new(); 3];
    let (_, candidates) = library(&ions);
    let mut psms = psms(&candidates);
    psms.reverse();
    for (psm, proba) in psms.iter_mut().zip([0.2, 0.1, 0.2]) {
        psm.proba = proba;
    }

    sort_best_first(&mut psms).unwrap();

    let rows: Vec<usize> = psms.iter().map(|psm| psm.row).collect();
    assert_eq!(rows, [1, 0, 2]);
    psms[0].proba = f64::NAN;
    assert!(sort_best_first(&mut psms).is_err());
}

#[test]
fn test_peptides_with_isoleucine_and_leucine_are_the_same() {
    // given: a peptide, and variants of it with another amino acid of the same mass (1), with the modifications in
    // another order (2), at another site (3), with another charge (4) and another sequence (5)
    let peptides = number_peptides(
        &[2, 2, 2, 2, 3, 2],
        &["MIMT", "MLMT", "MIMT", "MIMT", "MIMT", "MVMT"],
        &[
            "A@M;B@T", "A@M;B@T", "B@T;A@M", "A@M;B@T", "A@M;B@T", "A@M;B@T",
        ],
        &["1;4", "1;4", "4;1", "3;4", "1;4", "1;4"],
    );

    let same = |of: fn(&Peptide) -> u64| -> Vec<bool> {
        peptides.iter().map(|p| of(p) == of(&peptides[0])).collect()
    };
    assert_eq!(same(|p| p.sequence), [true, true, true, true, true, false]);
    assert_eq!(same(|p| p.form), [true, true, true, true, false, false]);
    assert_eq!(same(|p| p.ions), [true, true, false, false, false, false]);
}
