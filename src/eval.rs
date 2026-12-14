//! Recall measurement against the exact oracle.

use std::collections::HashSet;

/// Mean recall@k of `approx` result lists against `exact` result lists. A query whose exact list is
/// shorter than `k` is scored out of that length; an empty one counts as fully recalled.
pub fn recall_at_k(exact: &[Vec<(u32, f32)>], approx: &[Vec<(u32, f32)>], k: usize) -> f64 {
    assert_eq!(exact.len(), approx.len());
    if exact.is_empty() {
        return 0.0;
    }
    let mut total = 0.0f64;
    for (e, a) in exact.iter().zip(approx.iter()) {
        let truth: HashSet<u32> = e.iter().take(k).map(|x| x.0).collect();
        let hit = a.iter().take(k).filter(|x| truth.contains(&x.0)).count();
        total += if truth.is_empty() {
            1.0
        } else {
            hit as f64 / truth.len() as f64
        };
    }
    total / exact.len() as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn perfect_recall() {
        let e = vec![vec![(1, 0.0), (2, 1.0), (3, 2.0)]];
        let a = vec![vec![(1, 0.0), (2, 1.0), (3, 2.0)]];
        assert!((recall_at_k(&e, &a, 3) - 1.0).abs() < 1e-9);
    }

    #[test]
    fn half_recall() {
        let e = vec![vec![(1, 0.0), (2, 1.0)]];
        let a = vec![vec![(1, 0.0), (9, 1.0)]];
        assert!((recall_at_k(&e, &a, 2) - 0.5).abs() < 1e-9);
    }
}
