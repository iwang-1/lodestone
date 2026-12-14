//! HNSW (Hierarchical Navigable Small World) graph index.

use crate::distance::{assert_finite, DistanceFn, Metric};
use rand::Rng;
use rand::SeedableRng;
use rand_pcg::Pcg64;
use std::cmp::Ordering;
use std::collections::BinaryHeap;

/// Tunable index-construction and query parameters.
#[derive(Copy, Clone, Debug)]
pub struct HnswParams {
    /// Max out-degree on layers > 0.
    pub m: usize,
    /// Max out-degree on layer 0 (typically 2*m).
    pub m0: usize,
    /// Candidate-list width during construction.
    pub ef_construction: usize,
    /// Level-generation normalization factor (1 / ln(m)).
    pub ml: f64,
    /// PRNG seed - construction is deterministic for a fixed seed + insert order.
    pub seed: u64,
}

impl HnswParams {
    /// Fan-out below 2 has no finite level multiplier; very large values only waste memory.
    fn is_valid(&self) -> bool {
        (2..=1 << 16).contains(&self.m) && self.m0 <= 1 << 17 && (0.0..=2.0).contains(&self.ml)
    }

    pub fn new(m: usize) -> Self {
        HnswParams {
            m,
            m0: m * 2,
            ef_construction: 200,
            ml: 1.0 / (m as f64).ln(),
            seed: 0x5eed_1234,
        }
    }
}

#[derive(Copy, Clone, Debug)]
struct Candidate {
    dist: f32,
    id: u32,
}
impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        self.dist == other.dist && self.id == other.id
    }
}
impl Eq for Candidate {}
impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.dist
            .partial_cmp(&other.dist)
            .unwrap_or(Ordering::Equal)
            .then(self.id.cmp(&other.id))
    }
}

#[derive(Copy, Clone)]
struct MinCand(Candidate);
impl PartialEq for MinCand {
    fn eq(&self, o: &Self) -> bool {
        self.0 == o.0
    }
}
impl Eq for MinCand {}
impl PartialOrd for MinCand {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for MinCand {
    fn cmp(&self, o: &Self) -> Ordering {
        o.0.cmp(&self.0)
    }
}

/// An in-memory HNSW index over `f32` vectors of a fixed dimension.
pub struct Hnsw {
    dim: usize,
    params: HnswParams,
    dist: DistanceFn,
    /// Flat vector store: row `i` is `vectors[i*dim .. (i+1)*dim]`.
    vectors: Vec<f32>,
    /// `links[layer][node]` = neighbor ids of `node` on `layer`.
    links: Vec<Vec<Vec<u32>>>,
    /// Per-node top layer.
    node_levels: Vec<usize>,
    entry_point: Option<u32>,
    max_layer: usize,
    rng: Pcg64,
    /// Tombstones, one per node.
    deleted: Vec<bool>,
    n_deleted: usize,
}

impl Hnsw {
    /// # Panics
    /// If `dim` is 0, `m` is outside 2..=65536, `m0` exceeds 131072 or `ml` is outside 0..=2.
    pub fn new(dim: usize, metric: Metric, params: HnswParams) -> Self {
        assert!(dim > 0, "dim must be at least 1");
        assert!(
            params.is_valid(),
            "m must be in 2..=65536, with m0 <= 131072 and ml in 0..=2"
        );
        Hnsw {
            dim,
            params,
            dist: DistanceFn::new(metric),
            vectors: Vec::new(),
            links: vec![Vec::new()],
            node_levels: Vec::new(),
            entry_point: None,
            max_layer: 0,
            rng: Pcg64::seed_from_u64(params.seed),
            deleted: Vec::new(),
            n_deleted: 0,
        }
    }

    /// Vectors that searches can return: everything inserted minus everything deleted.
    pub fn len(&self) -> usize {
        self.node_levels.len() - self.n_deleted
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn backend_name(&self) -> &'static str {
        self.dist.backend_name()
    }

    #[inline]
    fn vec_of(&self, id: u32) -> &[f32] {
        let i = id as usize * self.dim;
        &self.vectors[i..i + self.dim]
    }

    #[inline]
    fn d(&self, id: u32, query: &[f32]) -> f32 {
        self.dist.distance(self.vec_of(id), query)
    }

    fn random_level(&mut self) -> usize {
        let u: f64 = self.rng.gen_range(f64::MIN_POSITIVE..1.0);
        (-u.ln() * self.params.ml).floor() as usize
    }

    /// Inserts a vector, returning its assigned node id.
    pub fn insert(&mut self, vector: &[f32]) -> u32 {
        assert_eq!(vector.len(), self.dim, "dimension mismatch");
        assert_finite(vector);
        let id = self.node_levels.len() as u32;
        self.vectors.extend_from_slice(vector);

        let level = self.random_level();
        self.node_levels.push(level);
        self.deleted.push(false);
        // Any brand-new upper layer must be backfilled with an (empty) slot for every already-inserted
        // node, or a later descent that indexes links[layer][old_node] goes out of bounds.
        while self.links.len() <= level {
            self.links.push(vec![Vec::new(); id as usize]);
        }
        for l in 0..self.links.len() {
            debug_assert!(self.links[l].len() == id as usize);
            self.links[l].push(Vec::new());
        }

        let entry = match self.entry_point {
            None => {
                self.entry_point = Some(id);
                self.max_layer = level;
                return id;
            }
            Some(e) => e,
        };

        let mut curr = entry;
        let mut l = self.max_layer;
        while l > level {
            curr = self.greedy_descend(curr, vector, l, &mut |_, _| {});
            if l == 0 {
                break;
            }
            l -= 1;
        }

        let start_layer = level.min(self.max_layer);
        let mut ep = vec![curr];
        for l in (0..=start_layer).rev() {
            let mut found = self.search_layer(
                vector,
                &ep,
                self.params.ef_construction,
                l,
                &mut |_, _| {},
                &mut |_| true,
            );
            let max_conn = if l == 0 {
                self.params.m0
            } else {
                self.params.m
            };
            let selected = self.select_neighbors(vector, &found, max_conn);
            self.connect(id, &selected, l, max_conn);
            found.truncate(self.params.ef_construction);
            ep = found.iter().map(|c| c.id).collect();
            if ep.is_empty() {
                ep = vec![curr];
            }
        }

        if level > self.max_layer {
            self.max_layer = level;
            self.entry_point = Some(id);
        }
        id
    }

    fn greedy_descend(
        &self,
        entry: u32,
        query: &[f32],
        layer: usize,
        visit: &mut impl FnMut(usize, u32),
    ) -> u32 {
        let mut curr = entry;
        let mut curr_d = self.d(curr, query);
        loop {
            let mut improved = false;
            for &nb in &self.links[layer][curr as usize] {
                let dd = self.d(nb, query);
                if dd < curr_d {
                    curr_d = dd;
                    curr = nb;
                    improved = true;
                    visit(layer, nb);
                }
            }
            if !improved {
                return curr;
            }
        }
    }

    fn search_layer(
        &self,
        query: &[f32],
        entries: &[u32],
        ef: usize,
        layer: usize,
        visit: &mut impl FnMut(usize, u32),
        keep: &mut impl FnMut(u32) -> bool,
    ) -> Vec<Candidate> {
        // `keep` limits what is returned, not what is walked: rejected nodes still route the search.
        let mut visited = vec![false; self.node_levels.len()];
        let mut candidates: BinaryHeap<MinCand> = BinaryHeap::new();
        let mut results: BinaryHeap<Candidate> = BinaryHeap::new();

        for &e in entries {
            if visited[e as usize] {
                continue;
            }
            visited[e as usize] = true;
            let de = self.d(e, query);
            candidates.push(MinCand(Candidate { dist: de, id: e }));
            if keep(e) {
                results.push(Candidate { dist: de, id: e });
            }
            if results.len() > ef {
                results.pop();
            }
        }

        while let Some(MinCand(c)) = candidates.pop() {
            let worst = results.peek().map(|x| x.dist).unwrap_or(f32::INFINITY);
            if c.dist > worst && results.len() >= ef {
                break;
            }
            for &nb in &self.links[layer][c.id as usize] {
                if visited[nb as usize] {
                    continue;
                }
                visited[nb as usize] = true;
                visit(layer, nb);
                let dd = self.d(nb, query);
                let worst = results.peek().map(|x| x.dist).unwrap_or(f32::INFINITY);
                if dd < worst || results.len() < ef {
                    candidates.push(MinCand(Candidate { dist: dd, id: nb }));
                    if keep(nb) {
                        results.push(Candidate { dist: dd, id: nb });
                    }
                    if results.len() > ef {
                        results.pop();
                    }
                }
            }
        }

        let mut out: Vec<Candidate> = results.into_vec();
        out.sort(); // ascending by distance
        out
    }

    fn select_neighbors(&self, _query: &[f32], candidates: &[Candidate], m: usize) -> Vec<u32> {
        let mut result: Vec<u32> = Vec::with_capacity(m);
        for c in candidates {
            if result.len() >= m {
                break;
            }
            let mut keep = true;
            for &r in &result {
                let d_cr = self.dist.distance(self.vec_of(c.id), self.vec_of(r));
                if d_cr < c.dist {
                    keep = false;
                    break;
                }
            }
            if keep {
                result.push(c.id);
            }
        }
        if result.len() < m {
            for c in candidates {
                if result.len() >= m {
                    break;
                }
                if !result.contains(&c.id) {
                    result.push(c.id);
                }
            }
        }
        result
    }

    fn connect(&mut self, id: u32, neighbors: &[u32], layer: usize, max_conn: usize) {
        self.links[layer][id as usize] = neighbors.to_vec();
        for &nb in neighbors {
            if nb == id {
                continue;
            }
            self.links[layer][nb as usize].push(id);
            if self.links[layer][nb as usize].len() > max_conn {
                let base = nb;
                let base_vec_start = base as usize * self.dim;
                let base_vec: Vec<f32> =
                    self.vectors[base_vec_start..base_vec_start + self.dim].to_vec();
                let mut cands: Vec<Candidate> = self.links[layer][base as usize]
                    .iter()
                    .map(|&x| Candidate {
                        dist: self.dist.distance(self.vec_of(x), &base_vec),
                        id: x,
                    })
                    .collect();
                cands.sort();
                let pruned = self.select_neighbors(&base_vec, &cands, max_conn);
                self.links[layer][base as usize] = pruned;
            }
        }
    }

    /// Approximate k-nearest-neighbor search.
    pub fn search(&self, query: &[f32], k: usize, ef: usize) -> Vec<(u32, f32)> {
        self.search_traced(query, k, ef, |_, _| {})
    }

    /// [`Hnsw::search`] that reports `(layer, id)` as it goes: the entry point, each greedy hop on the
    /// upper layers, then each node whose distance the layer-0 beam evaluates.
    pub fn search_traced(
        &self,
        query: &[f32],
        k: usize,
        ef: usize,
        visit: impl FnMut(usize, u32),
    ) -> Vec<(u32, f32)> {
        self.run(query, k, ef, visit, |_| true)
    }

    /// Like [`Hnsw::search`], but returns only ids that `accept` allows. Rejected nodes are still
    /// traversed, so the more selective the filter, the more of the graph one query walks.
    pub fn search_filtered(
        &self,
        query: &[f32],
        k: usize,
        ef: usize,
        accept: impl FnMut(u32) -> bool,
    ) -> Vec<(u32, f32)> {
        self.run(query, k, ef, |_, _| {}, accept)
    }

    /// Hide a vector from every later search. Returns false if the id is unknown or already deleted.
    ///
    /// The node stays in the graph as a waypoint and keeps its memory; ids are never reused. After
    /// deleting a large share of an index, rebuild it.
    pub fn delete(&mut self, id: u32) -> bool {
        match self.deleted.get_mut(id as usize) {
            Some(slot) if !*slot => {
                *slot = true;
                self.n_deleted += 1;
                true
            }
            _ => false,
        }
    }

    fn run(
        &self,
        query: &[f32],
        k: usize,
        ef: usize,
        mut visit: impl FnMut(usize, u32),
        mut accept: impl FnMut(u32) -> bool,
    ) -> Vec<(u32, f32)> {
        assert_eq!(query.len(), self.dim, "dimension mismatch");
        assert_finite(query);
        if k == 0 || self.is_empty() {
            return Vec::new();
        }
        let entry = match self.entry_point {
            None => return Vec::new(),
            Some(e) => e,
        };
        let mut curr = entry;
        let mut l = self.max_layer;
        visit(l, curr);
        while l > 0 {
            curr = self.greedy_descend(curr, query, l, &mut visit);
            l -= 1;
        }
        let ef = ef.max(k);
        let mut keep = |id: u32| !self.deleted[id as usize] && accept(id);
        let mut found = self.search_layer(query, &[curr], ef, 0, &mut visit, &mut keep);
        found.truncate(k);
        found.into_iter().map(|c| (c.id, c.dist)).collect()
    }
}

const HNSW_MAGIC: &[u8; 8] = b"LDSTHNSW";
/// An index with deletions gets its own magic, so files without any keep the version 1 layout.
const DELETED_MAGIC: &[u8; 8] = b"LDSTHNSD";
const HNSW_FORMAT_VERSION: u32 = 1;

use crate::persist::{metric_from_tag, metric_tag};

impl Hnsw {
    /// Write the index to `path` (atomically: temp file, fsync, rename).
    pub fn save(&self, path: impl AsRef<std::path::Path>) -> crate::persist::Result<()> {
        let magic = if self.n_deleted == 0 {
            HNSW_MAGIC
        } else {
            DELETED_MAGIC
        };
        let mut e = crate::persist::Encoder::new(magic, HNSW_FORMAT_VERSION);
        e.u64(self.dim as u64);
        e.u8(metric_tag(self.dist.metric()));
        e.u64(self.params.m as u64);
        e.u64(self.params.m0 as u64);
        e.u64(self.params.ef_construction as u64);
        e.f64(self.params.ml);
        e.u64(self.params.seed);
        e.f32s(&self.vectors);
        e.u64(self.links.len() as u64);
        for layer in &self.links {
            e.u64(layer.len() as u64);
            for neighbors in layer {
                e.u32s(neighbors);
            }
        }
        let levels: Vec<u32> = self.node_levels.iter().map(|&l| l as u32).collect();
        e.u32s(&levels);
        match self.entry_point {
            Some(ep) => {
                e.u8(1);
                e.u32(ep);
            }
            None => e.u8(0),
        }
        e.u64(self.max_layer as u64);
        if self.n_deleted > 0 {
            let ids: Vec<u32> = (0..self.deleted.len() as u32)
                .filter(|&i| self.deleted[i as usize])
                .collect();
            e.u32s(&ids);
        }
        e.write_atomic(path.as_ref())
    }

    /// Read an index written by [`Hnsw::save`].
    pub fn load(path: impl AsRef<std::path::Path>) -> crate::persist::Result<Hnsw> {
        use crate::persist::{Decoder, PersistError};
        let file = std::fs::read(path.as_ref())?;
        let has_deletions = file.starts_with(DELETED_MAGIC);
        let magic = if has_deletions {
            DELETED_MAGIC
        } else {
            HNSW_MAGIC
        };
        let mut d = Decoder::open(&file, magic, HNSW_FORMAT_VERSION)?;
        let corrupt = |m: String| PersistError::Corrupt(m);

        let dim = d.u64()? as usize;
        if dim == 0 {
            return Err(corrupt("dimension 0".into()));
        }
        let metric = metric_from_tag(d.u8()?)?;
        let params = HnswParams {
            m: d.u64()? as usize,
            m0: d.u64()? as usize,
            ef_construction: d.u64()? as usize,
            ml: d.f64()?,
            seed: d.u64()?,
        };
        if !params.is_valid() {
            return Err(corrupt(format!(
                "parameters m={} m0={} ml={}",
                params.m, params.m0, params.ml
            )));
        }
        let vectors = d.f32s()?;
        if vectors.iter().any(|x| !x.is_finite()) {
            return Err(corrupt("non-finite vector component".into()));
        }
        if vectors.len() % dim != 0 {
            return Err(corrupt(format!(
                "{} floats is not a multiple of dimension {dim}",
                vectors.len()
            )));
        }
        let n = vectors.len() / dim;
        let n_layers = d.u64()? as usize;
        if n_layers == 0 || n_layers > 64 {
            return Err(corrupt(format!("{n_layers} layers")));
        }
        let mut links = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let slots = d.u64()? as usize;
            if slots != n {
                return Err(corrupt(format!(
                    "layer {l} has {slots} slots for {n} nodes"
                )));
            }
            let mut layer = Vec::with_capacity(n);
            for _ in 0..n {
                let neighbors = d.u32s()?;
                if let Some(&bad) = neighbors.iter().find(|&&id| id as usize >= n) {
                    return Err(corrupt(format!("layer {l} links to node {bad} of {n}")));
                }
                layer.push(neighbors);
            }
            links.push(layer);
        }
        let node_levels: Vec<usize> = d.u32s()?.into_iter().map(|l| l as usize).collect();
        if node_levels.len() != n {
            return Err(corrupt(format!(
                "{} levels for {n} nodes",
                node_levels.len()
            )));
        }
        if let Some(&bad) = node_levels.iter().find(|&&l| l >= n_layers) {
            return Err(corrupt(format!("node level {bad} with {n_layers} layers")));
        }
        let entry_point = match d.u8()? {
            0 => None,
            1 => Some(d.u32()?),
            other => return Err(corrupt(format!("entry-point tag {other}"))),
        };
        let max_layer = d.u64()? as usize;
        let deleted_ids = if has_deletions { d.u32s()? } else { Vec::new() };
        d.finish()?;
        let mut deleted = vec![false; n];
        for &id in &deleted_ids {
            match deleted.get_mut(id as usize) {
                Some(slot) if !*slot => *slot = true,
                _ => return Err(corrupt(format!("deleted id {id} of {n}"))),
            }
        }
        match entry_point {
            None if n != 0 => return Err(corrupt("no entry point for a non-empty index".into())),
            Some(ep) if ep as usize >= n => {
                return Err(corrupt(format!("entry point {ep} of {n} nodes")))
            }
            Some(ep) if node_levels[ep as usize] != max_layer => {
                return Err(corrupt("entry point is not on the top layer".into()))
            }
            _ => {}
        }
        if max_layer >= n_layers.max(1) {
            return Err(corrupt(format!("max layer {max_layer} of {n_layers}")));
        }

        let mut index = Hnsw::new(dim, metric, params);
        for _ in 0..n {
            index.random_level();
        }
        index.vectors = vectors;
        index.links = links;
        index.node_levels = node_levels;
        index.entry_point = entry_point;
        index.max_layer = max_layer;
        index.deleted = deleted;
        index.n_deleted = deleted_ids.len();
        Ok(index)
    }
}

#[cfg(test)]
mod persist_tests {
    use super::*;
    use crate::persist::PersistError;

    fn small_index() -> Hnsw {
        let mut idx = Hnsw::new(4, Metric::L2, HnswParams::new(4));
        for i in 0..64 {
            let x = i as f32;
            idx.insert(&[x, x * 0.5, -x, 1.0]);
        }
        idx
    }

    fn assert_rejected(idx: &Hnsw, name: &str) {
        let path =
            std::env::temp_dir().join(format!("lodestone-unit-{}-{name}.hnsw", std::process::id()));
        idx.save(&path).unwrap();
        match Hnsw::load(&path) {
            Err(PersistError::Corrupt(_)) => {}
            other => panic!("{name}: expected Corrupt, got {:?}", other.map(|i| i.len())),
        }
    }

    #[test]
    fn neighbor_out_of_range_is_rejected() {
        let mut idx = small_index();
        idx.links[0][3].push(10_000);
        assert_rejected(&idx, "neighbor");
    }

    #[test]
    fn layer_with_wrong_slot_count_is_rejected() {
        let mut idx = small_index();
        idx.links[0].pop();
        assert_rejected(&idx, "slots");
    }

    #[test]
    fn entry_point_off_the_top_layer_is_rejected() {
        let mut idx = small_index();
        let ep = idx.entry_point.unwrap() as usize;
        let other = (0..idx.len())
            .find(|&i| idx.node_levels[i] < idx.max_layer)
            .unwrap();
        assert_ne!(other, ep);
        idx.entry_point = Some(other as u32);
        assert_rejected(&idx, "entry");
    }

    #[test]
    fn level_above_the_layer_count_is_rejected() {
        let mut idx = small_index();
        idx.node_levels[5] = idx.links.len();
        assert_rejected(&idx, "level");
    }

    #[test]
    fn vectors_not_a_multiple_of_dim_are_rejected() {
        let mut idx = small_index();
        idx.vectors.push(0.0);
        assert_rejected(&idx, "dim");
    }
}
