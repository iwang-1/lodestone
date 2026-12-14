use lodestone::distance::{DistanceFn, Metric};

#[test]
#[should_panic]
fn mismatched_lengths_panic_instead_of_reading_out_of_bounds() {
    DistanceFn::new(Metric::L2).distance(&[1.0; 64], &[1.0; 3]);
}

/// Every length up to 300 and every start alignment, so each SIMD block and tail path runs.
#[test]
fn simd_matches_scalar_at_every_length_and_offset() {
    let data: Vec<f32> = (0..700)
        .map(|i| ((i * 193 % 257) as f32 - 128.0) / 16.0)
        .collect();
    for metric in [Metric::L2, Metric::Ip] {
        let (simd, scalar) = (DistanceFn::new(metric), DistanceFn::scalar(metric));
        for len in 0..=300 {
            for offset in 0..4 {
                let (a, b) = (&data[offset..][..len], &data[350 + 3 - offset..][..len]);
                // Terms are multiples of 1/256 and sums stay small, so both sides are exact.
                assert_eq!(
                    simd.distance(a, b),
                    scalar.distance(a, b),
                    "{metric:?} len={len} offset={offset}"
                );
            }
        }
    }
}

#[test]
fn extreme_magnitudes_agree() {
    let simd = DistanceFn::new(Metric::L2);
    for x in [0.0, f32::MIN_POSITIVE, 1e-30, 1e18, f32::MAX] {
        let (a, b) = (vec![x; 37], vec![-x; 37]);
        let want = DistanceFn::scalar(Metric::L2).distance(&a, &b);
        let got = simd.distance(&a, &b);
        assert!(
            got == want || (got - want).abs() <= want * 1e-5,
            "x={x}: {got} vs {want}"
        );
    }
}
