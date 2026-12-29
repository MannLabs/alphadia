use super::*;

#[test]
fn test_flank_hit_counts_skip_the_peak_region() {
    // Given: one fragment with hits at the apex, inside the peak and in both flanks
    let mut xic = Array2::zeros((2, 21));
    for col in [10, 12, 13, 0] {
        xic[[0, col]] = 5.0;
    }

    // When: the flank hits are counted with a flank distance of 3
    let context = ContextXic::new(xic, 10, 3);

    // Then: only the hits at distance 3 or more count, out of 8 + 8 flank cycles
    assert_eq!(context.flank_cycles(), 16);
    assert_eq!(context.flank_hits, vec![2, 0]);
}
