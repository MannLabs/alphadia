use super::fragment::{calc_fragment_mz_values, FragmentType};
use crate::constants::modification::ModificationPatterns;
use crate::test_fixtures::{b_z1, constants, y_z1, A, G};

#[test]
fn test_calc_fragment_mz_values_adds_the_modifications_and_masks_charges_above_the_precursor_charge(
) {
    // Given: a modification of 10 at the N-terminus and the types b_z1 and y_z2
    let patterns = ModificationPatterns {
        offsets: vec![0, 1],
        sites: vec![0],
        masses: vec![10.0],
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
