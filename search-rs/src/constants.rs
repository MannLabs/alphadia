pub struct FragmentType;

impl FragmentType {
    pub const A: u8 = 97; // ascii value for 'a'
    pub const B: u8 = 98; // ascii value for 'b'
    pub const C: u8 = 99; // ascii value for 'c'
    pub const X: u8 = 120; // ascii value for 'x'
    pub const Y: u8 = 121; // ascii value for 'y'
    pub const Z: u8 = 122; // ascii value for 'z'
}

pub struct Loss;

impl Loss {
    pub const MODLOSS: u8 = 98; // similar to molecular weight of phosphate group
    pub const H2O: u8 = 18; // similar to molecular weight of water molecule
    pub const NH3: u8 = 17; // similar to molecular weight of ammonia molecule
    pub const LOSSH: u8 = 1; // similar to molecular weight of hydrogen atom
    pub const ADDH: u8 = 2; // there is no -1 so we use 2
    pub const NONE: u8 = 0;
}

/// One part per million: a mass tolerance in ppm times this factor times an m/z gives the tolerance in m/z
pub const PPM: f32 = 1e-6;

/// Full width at half maximum of a Gaussian in units of its standard deviation
pub const FWHM_PER_SIGMA: f32 = 2.3548;

/// Mass difference between 13C and 12C (Da), the distance between the M0 peak and the M+1 peak of a singly charged
/// ion
pub const ISOTOPE_SPACING: f32 = 1.003_354_8;

/// Proton mass (Da)
pub const PROTON_MASS: f32 = 1.007_276;

/// M+1 / M0 intensity ratio of a peptide ion per Da of its mass, by the averagine model.
///
/// The averagine residue is C4.9384 H7.7583 N1.3577 O1.4773 S0.0417 with 111.1254 Da (Senko et al., 1995). Each atom
/// adds the abundance ratio of its heavy isotope to the M+1 peak: 13C, 2H, 15N, 17O and 33S. The sum is 0.0602 per
/// residue, which is 0.000 54 per Da. The M+1 / M0 ratio of an ion is this value times its mass (Poisson
/// approximation).
pub const AVERAGINE_MPLUS1_RATIO_PER_DA: f32 = 0.000_54;
