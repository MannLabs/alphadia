use super::fragment::{calc_fragment_mz, fragment_mz, FragmentType};
use super::mass_calc::ModificationPatterns;
use crate::test_fixtures::{b_z1, constants, no_modifications, targets, y_z1, A, G, K};

#[test]
fn test_fragment_mz_adds_the_modifications_and_masks_charges_above_the_precursor_charge() {
    // Given: a modification of 10 at the N-terminus and the types b_z1 and y_z2
    let patterns = ModificationPatterns {
        offsets: vec![0, 1],
        sites: vec![0],
        masses: vec![10.0],
        modloss: vec![0.0],
        mass_sum: vec![10.0],
    };
    let y_z2 = FragmentType {
        charge: 2,
        ..y_z1()
    };
    let c = constants();
    let (mut masses, mut mz) = (Vec::new(), Vec::new());

    // When: the precursor has charge 1, so y_z2 is masked
    fragment_mz(
        b"GAK",
        1,
        &patterns,
        0,
        &[b_z1(), y_z2],
        &c,
        &mut masses,
        &mut mz,
    )
    .unwrap();

    // Then: the b fragments have the modification mass, and y_z2 has the m/z 0
    let b1 = G + 10.0;
    let b2 = b1 + A;
    assert_eq!(
        mz,
        [
            (b1 / 1.0 + c.proton) as f32,
            0.0,
            (b2 / 1.0 + c.proton) as f32,
            0.0
        ]
    );
}

#[test]
fn test_fragment_mz_subtracts_the_closest_modloss() {
    // Given: GAK with losses of 1 at G and 2 at A
    let patterns = ModificationPatterns {
        offsets: vec![0, 2],
        sites: vec![1, 2],
        masses: vec![10.0, 20.0],
        modloss: vec![1.0, 2.0],
        mass_sum: vec![30.0],
    };
    let b_loss = FragmentType {
        loss_type: 98,
        ..b_z1()
    };
    let y_loss = FragmentType {
        loss_type: 98,
        ..y_z1()
    };
    let c = constants();
    let (mut masses, mut mz) = (Vec::new(), Vec::new());

    // When
    fragment_mz(
        b"GAK",
        2,
        &patterns,
        0,
        &[b_loss, y_loss],
        &c,
        &mut masses,
        &mut mz,
    )
    .unwrap();

    // Then: b1 loses 1, b2 and y2 lose 2, y1 has no loss
    let expected = [
        G + 10.0 - 1.0 + c.proton,
        A + 20.0 + K + c.h2o - 2.0 + c.proton,
        G + 10.0 + A + 20.0 - 2.0 + c.proton,
        0.0,
    ];
    for (value, expected) in mz.iter().zip(expected) {
        assert!((*value as f64 - expected).abs() < 1e-4);
    }
}

#[test]
fn test_calc_fragment_mz_stores_the_precursors_one_after_another() {
    // Given: peptides of 3 and 2 amino acids
    let precursors = targets(b"GAK\0\0AK\0\0\0", &[3, 2], &[1, 1], &[0, 0]);
    let c = constants();

    // When
    let mz = calc_fragment_mz(&precursors, &no_modifications(), &[b_z1()], &c).unwrap();

    // Then: two rows of GAK, one row of AK
    let expected = [G + c.proton, G + A + c.proton, A + c.proton].map(|mz| mz as f32);
    assert_eq!(mz, expected);
}

#[test]
fn test_calc_fragment_mz_rejects_an_empty_sequence() {
    let precursors = targets(b"\0\0\0\0\0", &[0], &[1], &[0]);
    assert!(calc_fragment_mz(&precursors, &no_modifications(), &[b_z1()], &constants()).is_err());
}
