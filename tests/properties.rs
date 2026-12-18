//! Randomized properties checked against an independent exact oracle. Every case is seeded, so a failure
//! message names everything needed to replay it.

use lodestone::eval::recall_at_k;
use lodestone::index::{BruteForce, Hnsw, HnswParams, IvfPq};
use lodestone::Metric;
use rand::{Rng, SeedableRng};
use rand_pcg::Pcg64;

fn vectors(rng: &mut Pcg64, n: usize, dim: usize) -> Vec<Vec<f32>> {
    (0..n)
        .map(|_| (0..dim).map(|_| rng.gen_range(-1.0..1.0)).collect())
        .collect()
}

/// The oracle: score everything in plain scalar code and sort. Shares no code with the indexes.
fn oracle(
    data: &[Vec<f32>],
    q: &[f32],
    k: usize,
    metric: Metric,
    keep: impl Fn(u32) -> bool,
) -> Vec<u32> {
    let mut all: Vec<(f64, u32)> = data
        .iter()
        .enumerate()
        .filter(|(i, _)| keep(*i as u32))
        .map(|(i, v)| {
            let pairs = v.iter().zip(q).map(|(&a, &b)| (a as f64, b as f64));
            let d = match metric {
                Metric::L2 => pairs.map(|(a, b)| (a - b) * (a - b)).sum(),
                Metric::Ip => -pairs.map(|(a, b)| a * b).sum::<f64>(),
            };
            (d, i as u32)
        })
        .collect();
    all.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    all.into_iter().take(k).map(|x| x.1).collect()
}

fn ids(hits: &[(u32, f32)]) -> Vec<u32> {
    hits.iter().map(|h| h.0).collect()
}

fn assert_well_formed(hits: &[(u32, f32)], k: usize, n: usize, what: &str) {
    assert!(hits.len() <= k, "{what}: more than k hits");
    assert!(
        hits.windows(2).all(|w| w[0].1 <= w[1].1),
        "{what}: unsorted"
    );
    let mut seen = ids(hits);
    seen.sort_unstable();
    seen.dedup();
    assert_eq!(seen.len(), hits.len(), "{what}: duplicate ids");
    assert!(hits.iter().all(|h| (h.0 as usize) < n), "{what}: bad id");
}

#[test]
fn brute_force_matches_the_oracle() {
    let mut rng = Pcg64::seed_from_u64(1);
    for case in 0..200 {
        let (dim, n) = (rng.gen_range(1..40), rng.gen_range(0..200));
        let metric = if case % 2 == 0 {
            Metric::L2
        } else {
            Metric::Ip
        };
        let data = vectors(&mut rng, n, dim);
        let q = &vectors(&mut rng, 1, dim)[0];
        let k = rng.gen_range(0..n + 3);
        let mut brute = BruteForce::new(dim, metric);
        data.iter().for_each(|v| {
            brute.add(v);
        });
        let got = ids(&brute.search(q, k));
        assert_eq!(got, oracle(&data, q, k, metric, |_| true), "case {case}");
        assert_eq!(
            brute.search_sequential(q, k),
            brute.search(q, k),
            "case {case}"
        );
    }
}

#[test]
fn hnsw_with_an_exhaustive_beam_is_exact() {
    let mut rng = Pcg64::seed_from_u64(2);
    for case in 0..60 {
        let (dim, n) = (rng.gen_range(2..24), rng.gen_range(1..300));
        let data = vectors(&mut rng, n, dim);
        let mut index = Hnsw::new(dim, Metric::L2, HnswParams::new(16));
        data.iter().for_each(|v| {
            index.insert(v);
        });
        for q in vectors(&mut rng, 5, dim) {
            let hits = index.search(&q, 10, n);
            assert_well_formed(&hits, 10, n, "hnsw");
            let want = oracle(&data, &q, 10, Metric::L2, |_| true);
            assert_eq!(ids(&hits), want, "case {case} dim={dim} n={n}");
        }
    }
}

#[test]
fn ivfpq_probing_and_reranking_everything_is_exact() {
    let mut rng = Pcg64::seed_from_u64(3);
    for case in 0..16 {
        let metric = if case % 2 == 0 {
            Metric::L2
        } else {
            Metric::Ip
        };
        let (dim, n) = (4 * rng.gen_range(1..5), rng.gen_range(256..600));
        let data = vectors(&mut rng, n, dim);
        let flat: Vec<f32> = data.concat();
        let train = if case % 4 < 2 {
            IvfPq::train
        } else {
            IvfPq::train_residual
        };
        let mut index = train(dim, 8, 4, &flat, metric, case);
        index.set_rerank_factor(usize::MAX);
        data.iter()
            .enumerate()
            .for_each(|(i, v)| index.add(i as u32, v));
        for q in vectors(&mut rng, 5, dim) {
            let hits = index.search(&q, 10, 8);
            assert_well_formed(&hits, 10, n, "ivfpq");
            let want = oracle(&data, &q, 10, metric, |_| true);
            assert_eq!(ids(&hits), want, "case {case}");
        }
    }
}

#[test]
fn hnsw_filtering_and_deleting_match_the_oracle_and_survive_a_reload() {
    let mut rng = Pcg64::seed_from_u64(5);
    let path = std::env::temp_dir().join(format!("lodestone-del-{}.hnsw", std::process::id()));
    for case in 0..30 {
        let (dim, n) = (rng.gen_range(2..16), rng.gen_range(1..300));
        let metric = Metric::L2;
        let data = vectors(&mut rng, n, dim);
        let mut index = Hnsw::new(dim, metric, HnswParams::new(16));
        data.iter().for_each(|v| {
            index.insert(v);
        });
        let dead: Vec<bool> = (0..n).map(|_| rng.gen_bool(0.4)).collect();
        for i in 0..n as u32 {
            if dead[i as usize] {
                assert!(index.delete(i));
                assert!(!index.delete(i), "second delete of {i}");
            }
        }
        assert!(!index.delete(n as u32), "unknown id");
        assert_eq!(index.len(), dead.iter().filter(|d| !**d).count());

        index.save(&path).unwrap();
        let loaded = Hnsw::load(&path).unwrap();
        assert_eq!(loaded.len(), index.len());
        let live = |i: u32| !dead[i as usize];
        for q in vectors(&mut rng, 5, dim) {
            let want = oracle(&data, &q, 10, metric, live);
            assert_eq!(ids(&index.search(&q, 10, n)), want, "case {case}");
            assert_eq!(ids(&loaded.search(&q, 10, n)), want, "case {case} reloaded");
            let want = oracle(&data, &q, 10, metric, |i| live(i) && i % 3 == 0);
            let got = index.search_filtered(&q, 10, n, |i| i % 3 == 0);
            assert_eq!(ids(&got), want, "case {case} filtered");
            assert!(index.search_filtered(&q, 10, n, |_| false).is_empty());
        }
        // Ids stay stable and growth carries on after deletions.
        assert_eq!(index.insert(&data[0]), n as u32);
    }
}

#[test]
fn recall_of_a_perfect_answer_is_one_even_when_k_exceeds_the_corpus() {
    let exact = vec![vec![(0, 0.0), (1, 1.0)]];
    assert_eq!(recall_at_k(&exact, &exact, 10), 1.0);
}

#[test]
fn degenerate_shapes_answer_without_panicking() {
    let mut one = Hnsw::new(1, Metric::L2, HnswParams::new(2));
    assert!(one.search(&[0.0], 3, 3).is_empty());
    one.insert(&[0.0]);
    assert_eq!(ids(&one.search(&[9.0], 5, 0)), [0]);
    assert!(one.search(&[9.0], 0, 0).is_empty());

    let mut zeros = Hnsw::new(3, Metric::Ip, HnswParams::new(4));
    for _ in 0..3 {
        zeros.insert(&[0.0; 3]);
    }
    assert_eq!(zeros.search(&[0.0; 3], 10, 10).len(), 3);
}

#[test]
#[should_panic(expected = "m must be")]
fn hnsw_rejects_a_fanout_of_one() {
    // ln(1) = 0 makes the level multiplier infinite.
    let params = HnswParams::new(1);
    assert!(params.ml.is_infinite());
    Hnsw::new(2, Metric::L2, params);
}

#[test]
#[should_panic(expected = "finite")]
fn hnsw_rejects_nan_vectors() {
    Hnsw::new(2, Metric::L2, HnswParams::new(4)).insert(&[f32::NAN, 0.0]);
}

#[test]
#[should_panic(expected = "finite")]
fn brute_force_rejects_nan_vectors() {
    BruteForce::new(2, Metric::L2).add(&[f32::NAN, 0.0]);
}

#[test]
#[should_panic(expected = "finite")]
fn ivfpq_rejects_nan_training_data() {
    let mut data = vec![0.5f32; 300 * 4];
    data[7] = f32::NAN;
    IvfPq::train(4, 4, 2, &data, Metric::L2, 1);
}

#[test]
fn residual_codes_rank_better_than_plain_codes_at_the_same_size() {
    for metric in [Metric::L2, Metric::Ip] {
        residual_beats_plain(metric);
    }
}

fn residual_beats_plain(metric: Metric) {
    let (dim, n) = (32, 6_000);
    let (corpus, queries) = lodestone::dataset::clustered(dim, n, 16, 100, 0xBEEF);
    let mut brute = BruteForce::new(dim, metric);
    (0..n).for_each(|i| {
        brute.add(corpus.get(i));
    });
    let truth: Vec<_> = (0..queries.n)
        .map(|q| brute.search(queries.get(q), 10))
        .collect();
    let recall = |train: fn(usize, usize, usize, &[f32], Metric, u64) -> IvfPq| {
        let mut index = train(dim, 16, 8, &corpus.data, metric, 7).into_codes_only();
        (0..n).for_each(|i| index.add(i as u32, corpus.get(i)));
        let found: Vec<_> = (0..queries.n)
            .map(|q| index.search(queries.get(q), 10, 16))
            .collect();
        recall_at_k(&truth, &found, 10)
    };
    let (plain, residual) = (recall(IvfPq::train), recall(IvfPq::train_residual));
    assert!(
        residual > plain + 0.05,
        "plain {plain}, residual {residual}"
    );
}
