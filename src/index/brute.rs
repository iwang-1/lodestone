//! Exact brute-force index.

use crate::distance::{assert_finite, DistanceFn, Metric};
use rayon::prelude::*;
use std::cmp::Ordering;
use std::collections::BinaryHeap;

pub struct BruteForce {
    dim: usize,
    dist: DistanceFn,
    vectors: Vec<f32>,
    n: usize,
}

impl BruteForce {
    pub fn new(dim: usize, metric: Metric) -> Self {
        BruteForce {
            dim,
            dist: DistanceFn::new(metric),
            vectors: Vec::new(),
            n: 0,
        }
    }

    pub fn add(&mut self, vector: &[f32]) -> u32 {
        assert_eq!(vector.len(), self.dim);
        assert_finite(vector);
        let id = self.n as u32;
        self.vectors.extend_from_slice(vector);
        self.n += 1;
        id
    }

    pub fn len(&self) -> usize {
        self.n
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// Exact top-k, computed in parallel across the corpus.
    pub fn search(&self, query: &[f32], k: usize) -> Vec<(u32, f32)> {
        assert_eq!(query.len(), self.dim);
        assert_finite(query);
        const CHUNK: usize = 2048;
        let mut best: Vec<(u32, f32)> = (0..self.n.div_ceil(CHUNK))
            .into_par_iter()
            .flat_map_iter(|c| self.top_k(query, k, c * CHUNK..((c + 1) * CHUNK).min(self.n)))
            .collect();
        best.sort_unstable_by(by_distance);
        best.truncate(k);
        best
    }

    /// The same answer on one thread. This is the fair baseline for a one-core index.
    pub fn search_sequential(&self, query: &[f32], k: usize) -> Vec<(u32, f32)> {
        assert_eq!(query.len(), self.dim);
        assert_finite(query);
        self.top_k(query, k, 0..self.n)
    }

    /// Best `k` of the vectors in `range`, nearest first, ties broken by id. Keeps a bounded heap, so the
    /// cost is one distance per vector rather than a sort of all of them.
    fn top_k(&self, query: &[f32], k: usize, range: std::ops::Range<usize>) -> Vec<(u32, f32)> {
        let mut heap: BinaryHeap<Hit> = BinaryHeap::with_capacity(k.min(range.len()) + 1);
        if k == 0 {
            return Vec::new();
        }
        for i in range {
            let v = &self.vectors[i * self.dim..(i + 1) * self.dim];
            let hit = Hit(self.dist.distance(v, query), i as u32);
            if heap.len() < k {
                heap.push(hit);
            } else if hit < *heap.peek().expect("k > 0") {
                heap.pop();
                heap.push(hit);
            }
        }
        let mut out: Vec<(u32, f32)> = heap.into_iter().map(|h| (h.1, h.0)).collect();
        out.sort_unstable_by(by_distance);
        out
    }
}

fn by_distance(a: &(u32, f32), b: &(u32, f32)) -> Ordering {
    a.1.total_cmp(&b.1).then(a.0.cmp(&b.0))
}

/// Max-heap entry: the worst kept hit sits on top.
#[derive(PartialEq)]
struct Hit(f32, u32);
impl Eq for Hit {}
impl PartialOrd for Hit {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Hit {
    fn cmp(&self, o: &Self) -> Ordering {
        self.0.total_cmp(&o.0).then(self.1.cmp(&o.1))
    }
}
