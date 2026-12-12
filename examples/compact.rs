//! Measure persisted size and recall on the same training set and query IDs.
use lodestone::dataset;
use lodestone::eval::recall_at_k;
use lodestone::index::{BruteForce, IvfPq};
use lodestone::Metric;
use std::fs;

fn main() {
    let (dim, n, k) = (128, 50_000, 10);
    let (data, queries) = dataset::clustered(dim, n, 64, 1_000, 0xC0FFEE);
    let mut exact = BruteForce::new(dim, Metric::L2);
    let mut index = IvfPq::train(dim, 256, 32, &data.data[..20_000 * dim], Metric::L2, 0x1234);
    for i in 0..n {
        index.add(i as u32, data.get(i));
        exact.add(data.get(i));
    }
    let truth: Vec<_> = (0..queries.n)
        .map(|i| exact.search(queries.get(i), k))
        .collect();
    let path = std::env::temp_dir().join(format!("lodestone-compact-{}.idx", std::process::id()));
    println!(
        "n={n} dim={dim} queries={} k={k} nlist=256 m=32 L2",
        queries.n
    );
    println!("mode bytes nprobe recall@10");
    let mut expected = std::collections::HashMap::new();
    for mode in ["rerank32", "codes-only", "external320"] {
        if mode == "rerank32" {
            index.set_rerank_factor(32);
        } else {
            index = index.into_codes_only();
        }
        index.save(&path).unwrap();
        let bytes = fs::metadata(&path).unwrap().len();
        let loaded = IvfPq::load(&path).unwrap();
        fs::remove_file(&path).unwrap();
        for probes in [1, 4, 8, 16, 32] {
            let actual: Vec<_> = (0..queries.n)
                .map(|i| {
                    let query = queries.get(i);
                    if mode == "external320" {
                        return loaded.search_with_vectors(query, k, probes, 320, |id| {
                            data.get(id as usize)
                        });
                    }
                    let hits = loaded.search(query, k, probes);
                    assert_eq!(index.search(query, k, probes), hits);
                    hits
                })
                .collect();
            if mode == "rerank32" {
                expected.insert(probes, actual.clone());
            } else if mode == "external320" {
                assert_eq!(actual, expected[&probes]);
            }
            println!(
                "{mode} {bytes} {probes} {:.4}",
                recall_at_k(&truth, &actual, k)
            );
        }
    }
}
