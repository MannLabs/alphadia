use super::modification::{calc_modloss_mass, ModificationMasses, ModificationPatterns};
use std::collections::HashMap;

#[test]
fn test_calc_modloss_mass_takes_the_closest_loss() {
    // Given: 4 amino acids with a loss of 1 at site 1, no loss at site 2 and a loss of 3 at the C-terminus
    let patterns = ModificationPatterns {
        offsets: vec![0, 3],
        sites: vec![1, 2, -1],
        masses: vec![10.0, 20.0, 30.0],
        modloss: vec![1.0, 0.0, 3.0],
        mass_sum: vec![60.0],
    };

    // When
    let b = calc_modloss_mass(4, &patterns, 0, true).unwrap();
    let y = calc_modloss_mass(4, &patterns, 0, false).unwrap();

    // Then
    assert_eq!(b, [1.0, 1.0, 1.0]);
    assert_eq!(y, [3.0, 3.0, 3.0]);
}

fn modification_masses() -> ModificationMasses {
    let table = |values: [f64; 2]| -> HashMap<String, f64> {
        ["Oxidation@M", "Phospho@S"]
            .map(String::from)
            .into_iter()
            .zip(values)
            .collect()
    };
    ModificationMasses {
        mass: table([16.0, 80.0]),
        modloss: table([0.0, 98.0]),
    }
}

#[test]
fn test_parse_shares_the_patterns() {
    // Given
    let mods = ["", "Oxidation@M;Phospho@S", ""].map(String::from);
    let mod_sites = ["", "0;-1", ""].map(String::from);

    // When
    let (patterns, pattern_of) =
        ModificationPatterns::parse(&mods, &mod_sites, &modification_masses()).unwrap();

    // Then
    assert_eq!(pattern_of, [0, 1, 0]);
    assert_eq!(patterns.offsets, [0, 0, 2]);
    assert_eq!(patterns.sites, [0, -1]);
    assert_eq!(patterns.masses, [16.0, 80.0]);
    assert_eq!(patterns.modloss, [0.0, 98.0]);
    assert_eq!(patterns.mass_sum, [0.0, 96.0]);
}

#[test]
fn test_parse_rejects_invalid_modifications() {
    for (mods, mod_sites) in [
        ("Unknown@K", "1"),
        ("Oxidation@M", ""),
        ("Oxidation@M", "1;2"),
        ("Oxidation@M", "a"),
    ] {
        let (mods, mod_sites) = ([mods.to_string()], [mod_sites.to_string()]);
        assert!(ModificationPatterns::parse(&mods, &mod_sites, &modification_masses()).is_err());
    }
}
