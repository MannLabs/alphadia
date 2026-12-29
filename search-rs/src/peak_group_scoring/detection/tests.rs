mod shadow {
    use crate::isotope::ISOTOPE_SPACING;
    use crate::peak_group_scoring::detection::shadow::*;
    use crate::peak_group_scoring::utils::profile_apex;
    use numpy::ndarray::Array2;

    const N: usize = 4;
    const CYCLES: usize = 7;
    const PEAK: [f32; CYCLES] = [0.0, 1.0, 4.0, 10.0, 4.0, 1.0, 0.0];
    const PEAK_APEX: usize = 3;

    fn fragments() -> Array2<f32> {
        let mut xic = Array2::zeros((N, CYCLES));
        for f in 0..N {
            for c in 0..CYCLES {
                xic[[f, c]] = PEAK[c] * 100.0;
            }
        }
        xic
    }

    fn library() -> Vec<f32> {
        vec![1.0, 0.8, 0.6, 0.4]
    }

    fn mz() -> Vec<f32> {
        vec![500.0, 700.0, 900.0, 1100.0]
    }

    fn score(shadow: &Array2<f32>) -> f32 {
        shadow_lib_share(
            &fragments(),
            shadow,
            &PEAK,
            PEAK_APEX,
            &[true; N],
            &library(),
            &mz(),
        )
    }

    #[test]
    fn shadow_mz_lists_1plus_then_2plus_spacings() {
        let out = shadow_mz(&[500.0, 800.0]);
        assert_eq!(out.len(), 4);
        assert!((out[0] - (500.0 - ISOTOPE_SPACING)).abs() < 1e-4);
        assert!((out[1] - (800.0 - ISOTOPE_SPACING)).abs() < 1e-4);
        assert!((out[2] - (500.0 - ISOTOPE_SPACING / 2.0)).abs() < 1e-4);
    }

    #[test]
    fn clean_fragments_are_not_shadowed() {
        assert_eq!(score(&Array2::zeros((2 * N, CYCLES))), 0.0);
    }

    #[test]
    fn a_coeluting_intense_m_minus_1_shadows_the_fragment() {
        let mut shadow = Array2::zeros((2 * N, CYCLES));
        // fragment 0 (500 m/z, library share 0.357): a 1+ ion at M-1 three times as intense
        for c in 0..CYCLES {
            shadow[[0, c]] = PEAK[c] * 300.0;
        }
        assert!((score(&shadow) - 1.0 / 2.8).abs() < 1e-5);
    }

    #[test]
    fn a_weak_or_non_coeluting_shadow_does_not_count() {
        let mut weak = Array2::zeros((2 * N, CYCLES));
        let mut off_peak = Array2::zeros((2 * N, CYCLES));
        for c in 0..CYCLES {
            // M0/M1 of a 500 Da ion is ~3.6, so 0.5 x that needs a shadow of > 1.8 x the fragment
            weak[[0, c]] = PEAK[c] * 100.0;
            off_peak[[0, c]] = PEAK[(c + 3) % CYCLES] * 1000.0;
        }
        assert_eq!(score(&weak), 0.0);
        assert_eq!(score(&off_peak), 0.0);
    }

    #[test]
    fn the_stronger_shadow_charge_is_kept() {
        let mut shadow = Array2::zeros((2 * N, CYCLES));
        for c in 0..CYCLES {
            // fragment 3 (1100 m/z): a weak 1+ shadow and an intense 2+ shadow (a 2+ ion of ~2200 Da: M0/M1 ~0.8)
            shadow[[3, c]] = PEAK[c] * 10.0;
            shadow[[N + 3, c]] = PEAK[c] * 100.0;
        }
        assert!((score(&shadow) - 0.4 / 2.8).abs() < 1e-5);
    }

    #[test]
    fn incoherent_fragments_are_never_shadowed() {
        let mut shadow = Array2::zeros((2 * N, CYCLES));
        for c in 0..CYCLES {
            shadow[[0, c]] = PEAK[c] * 1000.0;
        }
        let share = shadow_lib_share(
            &fragments(),
            &shadow,
            &PEAK,
            PEAK_APEX,
            &[false, true, true, true],
            &library(),
            &mz(),
        );
        assert_eq!(share, 0.0);
    }

    #[test]
    fn mismatched_inputs_give_zero() {
        assert_eq!(score(&Array2::zeros((N, CYCLES))), 0.0);
        assert_eq!(
            shadow_lib_share(
                &fragments(),
                &Array2::zeros((2 * N, CYCLES)),
                &PEAK[..3],
                profile_apex(&PEAK[..3], 0),
                &[true; N],
                &library(),
                &mz(),
            ),
            0.0
        );
    }
}
