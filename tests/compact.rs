use lodestone::{dataset, index::IvfPq, Metric};

fn build(metric: Metric) -> (IvfPq, dataset::Corpus) {
    let (data, queries) = dataset::clustered(16, 600, 8, 8, 919);
    let mut index = IvfPq::train(16, 8, 4, &data.data, metric, 72);
    for i in 0..data.n {
        index.add(i as u32, data.get(i));
    }
    (index, queries)
}

#[test]
fn compact_files_preserve_adc_results_and_support_growth() {
    for metric in [Metric::L2, Metric::Ip] {
        let (mut full, queries) = build(metric);
        let path = std::env::temp_dir().join(format!("compact-{}.idx", std::process::id()));
        full.set_rerank_factor(0);
        assert!(full.stores_vectors());
        full.save(&path).unwrap();
        let bytes = std::fs::metadata(&path).unwrap().len();
        let mut compact = IvfPq::load(&path).unwrap().into_codes_only();
        compact.save(&path).unwrap();
        assert_eq!(
            bytes - std::fs::metadata(&path).unwrap().len(),
            600 * 16 * 4 + 8
        );
        let mut loaded = IvfPq::load(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert!(!loaded.stores_vectors());
        for idx in [&mut full, &mut compact, &mut loaded] {
            idx.add(600, queries.get(0));
        }
        for i in 0..queries.n {
            let q = queries.get(i);
            for (k, p) in [
                (0, 4),
                (10, 0),
                (1, 2),
                (10, 4),
                (200, 8),
                (usize::MAX, 999),
            ] {
                let expected = full.search(q, k, p);
                assert_eq!(compact.search(q, k, p), expected);
                assert_eq!(loaded.search(q, k, p), expected);
            }
        }
    }
}

#[test]
fn filter_applies_before_shortlist_for_both_storage_modes() {
    let (mut index, queries) = build(Metric::L2);
    index.set_rerank_factor(usize::MAX);
    for compact in [false, true] {
        if compact {
            index = index.into_codes_only();
        }
        for q in 0..queries.n {
            let query = queries.get(q);
            // Full probe and unlimited shortlist make the materialized order an oracle.
            let all = index.search(query, index.len(), 8);
            let expected: Vec<_> = all
                .into_iter()
                .filter(|(id, _)| id % 17 == 0)
                .take(7)
                .collect();
            assert_eq!(
                index.search_filtered(query, 7, 8, |id| id % 17 == 0),
                expected
            );
            assert!(index.search_filtered(query, 7, 8, |_| false).is_empty());
        }
    }
}

#[test]
fn compact_from_training_handles_ties_and_empty_lists() {
    let (data, _) = dataset::clustered(16, 400, 4, 1, 19);
    let mut idx = IvfPq::train(16, 8, 4, &data.data, Metric::L2, 20).into_codes_only();
    let v = data.get(0);
    assert!(idx.search(v, 1, 1).is_empty());
    for id in 0..32 {
        idx.add(id, v);
    }
    let ids: Vec<_> = idx
        .search_filtered(v, 4, 8, |id| id >= 9)
        .into_iter()
        .map(|(id, _)| id)
        .collect();
    assert_eq!(ids, [9, 10, 11, 12]);
}

#[test]
#[should_panic(expected = "requires raw vectors")]
fn compact_cannot_silently_enable_exact_reranking() {
    build(Metric::L2).0.into_codes_only().set_rerank_factor(2);
}

#[test]
fn external_fetches_only_the_selected_ids() {
    let (data, queries) = dataset::clustered(16, 600, 8, 8, 919);
    let (mut full, _) = build(Metric::L2);
    let query = queries.get(0);
    full.set_rerank_factor(3);
    let expected = full.search(query, 5, 8);
    let idx = full.into_codes_only();
    let mut seen = std::collections::HashSet::new();
    let hits = idx.search_with_vectors(query, 5, 8, 15, |id| {
        assert!(seen.insert(id));
        data.get(id as usize)
    });
    assert_eq!(seen.len(), 15);
    assert_eq!(hits, expected);
    assert!(idx
        .search_with_vectors(query, 0, 8, 15, |_| panic!())
        .is_empty());
}
