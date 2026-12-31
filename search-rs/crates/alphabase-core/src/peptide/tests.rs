use super::fragment::{calc_fragment_mz_values, FragmentType};
use crate::constants::modification::ModificationPatterns;
use crate::test_fixtures::{b_z1, constants, y_z1, A, G, K};

#[test]
fn test_calc_fragment_mz_values_adds_the_modifications_and_masks_charges_above_the_precursor_charge(
) {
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
    calc_fragment_mz_values(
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
fn test_calc_fragment_mz_values_subtracts_the_closest_modloss() {
    // Given: GAK with losses of 1 at G and 2 at A
    let patterns = ModificationPatterns {
        offsets: vec![0, 2],
        sites: vec![1, 2],
        masses: vec![10.0, 20.0],
        modloss: vec![1.0, 2.0],
        mass_sum: vec![30.0],
    };
    let b_loss = FragmentType {
        loss_id: 98,
        ..b_z1()
    };
    let y_loss = FragmentType {
        loss_id: 98,
        ..y_z1()
    };
    let c = constants();
    let (mut masses, mut mz) = (Vec::new(), Vec::new());

    // When
    calc_fragment_mz_values(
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
