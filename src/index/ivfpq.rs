//! Ivf-pq index: an inverted file over a coarse k-means quantizer, with each posting list storing PQ codes.

use crate::distance::{assert_finite, DistanceFn, Metric};
use crate::quant::pq::ProductQuantizer;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use rand_pcg::Pcg64;

pub struct IvfPq {
    dim: usize,
    metric: Metric,
    dist: DistanceFn,
    /// Coarse centroids: `nlist * dim`.
    coarse: Vec<f32>,
    nlist: usize,
    pq: ProductQuantizer,
    /// Posting lists: `lists[cell]` = (vector id, pq codes).
    lists: Vec<Vec<(u32, Vec<u8>)>>,
    /// Full-precision vectors kept for optional exact re-ranking of the ADC shortlist (the standard ivfpq+R
    /// recall recovery).
    raw: Option<Vec<f32>>,
    /// Multiplier on k for the ADC shortlist before exact re-ranking.
    rerank_factor: usize,
    n: usize,
    /// Codes describe each vector minus its coarse centroid, not the vector itself.
    residual: bool,
}

impl IvfPq {
    /// Trains the coarse quantizer and PQ codebooks on `training`.
    pub fn train(
        dim: usize,
        nlist: usize,
        m: usize,
        training: &[f32],
        metric: Metric,
        seed: u64,
    ) -> Self {
        Self::train_impl(dim, nlist, m, training, metric, seed, false)
    }

    /// Like [`IvfPq::train`], but the product quantizer encodes each vector's offset from its coarse
    /// centroid. Offsets vary over a smaller range than the vectors, so the same code size ranks more
    /// accurately. The cost is one lookup table per probed cell instead of one per query.
    pub fn train_residual(
        dim: usize,
        nlist: usize,
        m: usize,
        training: &[f32],
        metric: Metric,
        seed: u64,
    ) -> Self {
        Self::train_impl(dim, nlist, m, training, metric, seed, true)
    }

    fn train_impl(
        dim: usize,
        nlist: usize,
        m: usize,
        training: &[f32],
        metric: Metric,
        seed: u64,
        residual: bool,
    ) -> Self {
        let n = training.len() / dim;
        assert!(nlist > 0, "nlist must be at least 1");
        assert_finite(training);
        assert!(n >= nlist, "need >= nlist training vectors");
        let mut rng = Pcg64::seed_from_u64(seed);

        let mut idx: Vec<usize> = (0..n).collect();
        idx.shuffle(&mut rng);
        let mut coarse = vec![0.0f32; nlist * dim];
        for c in 0..nlist {
            let src = idx[c % n] * dim;
            coarse[c * dim..(c + 1) * dim].copy_from_slice(&training[src..src + dim]);
        }
        let dist = DistanceFn::new(metric);
        lloyd_full(&training[..n * dim], dim, &mut coarse, nlist, 10, &dist);

        let offsets: Vec<f32>;
        let pq_data = if residual {
            offsets = training[..n * dim]
                .chunks_exact(dim)
                .flat_map(|v| {
                    let cell = nearest_cell(&coarse, dim, &dist, v);
                    v.iter()
                        .zip(&coarse[cell * dim..(cell + 1) * dim])
                        .map(|(a, b)| a - b)
                })
                .collect();
            &offsets[..]
        } else {
            training
        };
        let pq = ProductQuantizer::train(dim, m, pq_data, metric, seed ^ 0xABCD);

        IvfPq {
            dim,
            metric,
            dist,
            coarse,
            nlist,
            pq,
            lists: vec![Vec::new(); nlist],
            raw: Some(Vec::new()),
            rerank_factor: 8,
            n: 0,
            residual,
        }
    }

    /// Permanently drop the full-precision vectors and rank by approximate
    /// distances alone. Call immediately after training to avoid ever storing
    /// raw vectors, or after indexing to export a smaller deployment copy.
    #[must_use]
    pub fn into_codes_only(mut self) -> Self {
        self.raw = None;
        self.rerank_factor = 0;
        self
    }

    /// Whether this index can re-rank candidates using full-precision vectors.
    pub fn stores_vectors(&self) -> bool {
        self.raw.is_some()
    }

    /// Sets how many ADC candidates (as a multiple of k) are exact-re-ranked. Default 8.
    /// A zero factor disables re-ranking without dropping the vectors.
    ///
    /// # Panics
    /// A codes-only index cannot enable exact re-ranking.
    pub fn set_rerank_factor(&mut self, f: usize) {
        assert!(
            f == 0 || self.stores_vectors(),
            "exact re-ranking requires raw vectors"
        );
        self.rerank_factor = f;
    }

    #[inline]
    fn raw_of(&self, id: u32) -> &[f32] {
        let i = id as usize * self.dim;
        &self.raw.as_ref().expect("raw vectors for exact re-ranking")[i..i + self.dim]
    }

    pub fn len(&self) -> usize {
        self.n
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// Vector payload ratio only. Excludes IDs, metadata, centroids and any raw copy.
    pub fn compression_ratio(&self) -> f32 {
        self.pq.compression_ratio()
    }

    /// `v` minus the centroid of `cell`.
    fn offset_from_cell(&self, v: &[f32], cell: usize) -> Vec<f32> {
        let c = &self.coarse[cell * self.dim..(cell + 1) * self.dim];
        v.iter().zip(c).map(|(a, b)| a - b).collect()
    }

    fn nearest_cell(&self, v: &[f32]) -> usize {
        nearest_cell(&self.coarse, self.dim, &self.dist, v)
    }

    /// Adds a vector: assign to nearest coarse cell, store its PQ code, and
    /// keep the full-precision vector unless this index is codes-only.
    ///
    /// # Panics
    /// IDs must be dense, starting at zero. The vector length must match the index dimension.
    pub fn add(&mut self, id: u32, v: &[f32]) {
        assert_eq!(v.len(), self.dim);
        assert_finite(v);
        assert_eq!(
            id as usize, self.n,
            "expected the next sequential vector ID"
        );
        let cell = self.nearest_cell(v);
        let codes = if self.residual {
            self.pq.encode(&self.offset_from_cell(v, cell))
        } else {
            self.pq.encode(v)
        };
        self.lists[cell].push((id, codes));
        if let Some(raw) = self.raw.as_mut() {
            raw.extend_from_slice(v);
        }
        self.n += 1;
    }

    /// Searches the `nprobe` nearest cells.
    pub fn search(&self, query: &[f32], k: usize, nprobe: usize) -> Vec<(u32, f32)> {
        self.search_filtered(query, k, nprobe, |_| true)
    }

    /// Apply an ID predicate within the probed cells *before* computing
    /// distances or truncating the shortlist. Fewer than k hits are possible
    /// if the probed cells contain too few eligible postings.
    pub fn search_filtered(
        &self,
        query: &[f32],
        k: usize,
        nprobe: usize,
        accept: impl FnMut(u32) -> bool,
    ) -> Vec<(u32, f32)> {
        let limit = self.rerank_factor.max(1).saturating_mul(k);
        let mut hits = self.shortlist(query, limit, nprobe, accept);
        if self.rerank_factor > 0 {
            self.rerank(&mut hits, query, |id| self.raw_of(id));
        }
        hits.sort_unstable_by(hit_order);
        hits.truncate(k);
        hits
    }

    /// Fetch up to `candidates` originals from a separate vector store by ID
    /// and re-rank with this index's metric. Works with either storage mode.
    /// Each vector must correspond to the one used to encode that ID.
    /// Fewer than k hits are returned if the candidate budget is smaller.
    pub fn search_with_vectors<'a>(
        &self,
        query: &[f32],
        k: usize,
        nprobe: usize,
        candidates: usize,
        fetch: impl FnMut(u32) -> &'a [f32],
    ) -> Vec<(u32, f32)> {
        let mut hits = self.shortlist(query, if k == 0 { 0 } else { candidates }, nprobe, |_| true);
        self.rerank(&mut hits, query, fetch);
        hits.sort_unstable_by(hit_order);
        hits.truncate(k);
        hits
    }

    fn rerank<'a>(
        &self,
        hits: &mut [(u32, f32)],
        query: &[f32],
        mut fetch: impl FnMut(u32) -> &'a [f32],
    ) {
        for (id, score) in hits {
            let raw = fetch(*id);
            assert_eq!(raw.len(), self.dim);
            *score = self.dist.distance(raw, query);
        }
    }

    fn shortlist(
        &self,
        query: &[f32],
        limit: usize,
        nprobe: usize,
        mut accept: impl FnMut(u32) -> bool,
    ) -> Vec<(u32, f32)> {
        assert_eq!(query.len(), self.dim);
        assert_finite(query);
        if limit == 0 || nprobe == 0 || self.is_empty() {
            return Vec::new();
        }
        let mut cells: Vec<(usize, f32)> = (0..self.nlist)
            .map(|c| {
                let cent = &self.coarse[c * self.dim..(c + 1) * self.dim];
                (c, self.dist.distance(cent, query))
            })
            .collect();
        cells.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
        let probe = nprobe.min(self.nlist);

        // Plain codes and inner-product residuals share one query table. A squared-L2 residual
        // needs a table per cell, built from the query's offset from that cell's centroid.
        let shared =
            (!self.residual || self.metric == Metric::Ip).then(|| self.pq.adc_table(query));
        let mut scored: Vec<(u32, f32)> = Vec::new();
        for &(cell, cell_dist) in cells.iter().take(probe) {
            let (own, base);
            let table = match &shared {
                Some(t) => t,
                None => {
                    own = self.pq.adc_table(&self.offset_from_cell(query, cell));
                    &own
                }
            };
            // For inner product the centroid's own score is -q.c, which `cell_dist` already holds.
            base = if self.residual && self.metric == Metric::Ip {
                cell_dist
            } else {
                0.0
            };
            for (id, codes) in &self.lists[cell] {
                if accept(*id) {
                    scored.push((*id, base + self.pq.adc_distance(table, codes)));
                }
            }
        }
        // Use the same total order for partitioning and sorting. A tie at
        // the shortlist boundary must select the same IDs after a reload.
        if limit < scored.len() {
            scored.select_nth_unstable_by(limit, hit_order);
            scored.truncate(limit);
        }
        scored
    }

    pub fn metric(&self) -> Metric {
        self.metric
    }
}

fn nearest_cell(coarse: &[f32], dim: usize, dist: &DistanceFn, v: &[f32]) -> usize {
    let mut best = 0usize;
    let mut best_d = f32::INFINITY;
    for (c, cent) in coarse.chunks_exact(dim).enumerate() {
        let d = dist.distance(cent, v);
        if d < best_d {
            best_d = d;
            best = c;
        }
    }
    best
}

fn hit_order(a: &(u32, f32), b: &(u32, f32)) -> std::cmp::Ordering {
    a.1.total_cmp(&b.1).then(a.0.cmp(&b.0))
}

fn lloyd_full(
    data: &[f32],
    dim: usize,
    centroids: &mut [f32],
    k: usize,
    iters: usize,
    dist: &DistanceFn,
) {
    let n = data.len() / dim;
    let mut assign = vec![0usize; n];
    for _ in 0..iters {
        let mut changed = false;
        for i in 0..n {
            let v = &data[i * dim..(i + 1) * dim];
            let mut best = 0usize;
            let mut best_d = f32::INFINITY;
            for c in 0..k {
                let cent = &centroids[c * dim..(c + 1) * dim];
                let d = dist.distance(cent, v);
                if d < best_d {
                    best_d = d;
                    best = c;
                }
            }
            if best != assign[i] {
                assign[i] = best;
                changed = true;
            }
        }
        let mut sums = vec![0.0f32; k * dim];
        let mut counts = vec![0usize; k];
        for i in 0..n {
            let c = assign[i];
            counts[c] += 1;
            let v = &data[i * dim..(i + 1) * dim];
            for j in 0..dim {
                sums[c * dim + j] += v[j];
            }
        }
        for c in 0..k {
            if counts[c] > 0 {
                let inv = 1.0 / counts[c] as f32;
                for j in 0..dim {
                    centroids[c * dim + j] = sums[c * dim + j] * inv;
                }
            }
        }
        if !changed {
            break;
        }
    }
}

const IVFPQ_MAGIC: &[u8; 8] = b"LDSTIVPQ";
const CODES_MAGIC: &[u8; 8] = b"LDSTIVPC";
/// Version 1 files predate residual encoding; version 2 adds one flag byte after the vector count.
const IVFPQ_FORMAT_VERSION: u32 = 1;
const IVFPQ_RESIDUAL_VERSION: u32 = 2;

impl IvfPq {
    /// Write the index to `path` (atomically: temp file, fsync, rename): the coarse centroids, the PQ
    /// codebooks, every posting list, and any retained vectors for re-ranking, so
    /// [`IvfPq::load`] restores an index that answers every query identically.
    pub fn save(&self, path: impl AsRef<std::path::Path>) -> crate::persist::Result<()> {
        let magic = if self.stores_vectors() {
            IVFPQ_MAGIC
        } else {
            CODES_MAGIC
        };
        // Plain indexes keep writing version 1, so their files are byte-for-byte what they were.
        let version = if self.residual {
            IVFPQ_RESIDUAL_VERSION
        } else {
            IVFPQ_FORMAT_VERSION
        };
        let mut e = crate::persist::Encoder::new(magic, version);
        e.u64(self.dim as u64);
        e.u8(crate::persist::metric_tag(self.metric));
        e.u64(self.nlist as u64);
        e.u64(self.rerank_factor as u64);
        e.u64(self.n as u64);
        if self.residual {
            e.u8(1);
        }
        e.f32s(&self.coarse);
        self.pq.encode_into(&mut e);
        for list in &self.lists {
            let ids: Vec<u32> = list.iter().map(|(id, _)| *id).collect();
            e.u32s(&ids);
            let codes: Vec<u8> = list.iter().flat_map(|(_, c)| c.iter().copied()).collect();
            e.bytes(&codes);
        }
        if let Some(raw) = &self.raw {
            e.f32s(raw);
        }
        e.write_atomic(path.as_ref())
    }

    /// Read an index written by [`IvfPq::save`].
    pub fn load(path: impl AsRef<std::path::Path>) -> crate::persist::Result<IvfPq> {
        use crate::persist::{Decoder, PersistError::Corrupt};
        let file = std::fs::read(path.as_ref())?;
        let compact = file.starts_with(CODES_MAGIC);
        let magic = if compact { CODES_MAGIC } else { IVFPQ_MAGIC };
        let mut d =
            Decoder::open_versions(&file, magic, IVFPQ_FORMAT_VERSION..=IVFPQ_RESIDUAL_VERSION)?;
        let dim = d.u64()? as usize;
        let metric = crate::persist::metric_from_tag(d.u8()?)?;
        let nlist = d.u64()? as usize;
        let rerank_factor = d.u64()? as usize;
        let n = d.u64()? as usize;
        let residual = match d.version {
            IVFPQ_RESIDUAL_VERSION => match d.u8()? {
                1 => true,
                other => return Err(Corrupt(format!("residual flag {other}"))),
            },
            _ => false,
        };
        if compact && rerank_factor != 0 {
            return Err(Corrupt("compact index cannot re-rank".into()));
        }
        if dim == 0 || nlist == 0 {
            return Err(Corrupt(format!("dim={dim} nlist={nlist}")));
        }
        let coarse = d.f32s()?;
        if Some(coarse.len()) != nlist.checked_mul(dim) {
            return Err(Corrupt(format!(
                "{} centroid floats for nlist={nlist} dim={dim}",
                coarse.len()
            )));
        }
        let pq = ProductQuantizer::decode_from(&mut d)?;
        if pq.dim() != dim {
            return Err(Corrupt(format!("PQ dim {} for index dim {dim}", pq.dim())));
        }
        let m = pq.m();
        if n > file.len() / (4 + m) {
            return Err(Corrupt("more postings than the file can hold".into()));
        }
        let mut seen = vec![false; n];
        let mut lists = Vec::with_capacity(nlist);
        for cell in 0..nlist {
            let ids = d.u32s()?;
            let codes = d.bytes()?;
            if Some(codes.len()) != ids.len().checked_mul(m) {
                return Err(Corrupt(format!(
                    "cell {cell}: {} code bytes for {} postings of {m} bytes",
                    codes.len(),
                    ids.len()
                )));
            }
            let mut list = Vec::with_capacity(ids.len());
            for (i, &id) in ids.iter().enumerate() {
                let slot = seen
                    .get_mut(id as usize)
                    .ok_or_else(|| Corrupt(format!("cell {cell}: id {id} of {n}")))?;
                if *slot {
                    return Err(Corrupt(format!("id {id} appears in more than one posting")));
                }
                *slot = true;
                list.push((id, codes[i * m..(i + 1) * m].to_vec()));
            }
            lists.push(list);
        }
        if let Some(missing) = seen.iter().position(|s| !s) {
            return Err(Corrupt(format!("id {missing} is in no posting list")));
        }
        let raw = if compact {
            None
        } else {
            let vectors = d.f32s()?;
            if Some(vectors.len()) != n.checked_mul(dim) {
                return Err(Corrupt(format!(
                    "{} raw floats for {n} vectors of dim {dim}",
                    vectors.len()
                )));
            }
            Some(vectors)
        };
        d.finish()?;
        Ok(IvfPq {
            dim,
            metric,
            dist: DistanceFn::new(metric),
            coarse,
            nlist,
            pq,
            lists,
            raw,
            rerank_factor,
            n,
            residual,
        })
    }
}

#[cfg(test)]
mod persist_tests {
    use super::*;
    use crate::persist::PersistError;

    fn small() -> IvfPq {
        let dim = 8;
        let data: Vec<f32> = (0..400 * dim)
            .map(|i| ((i * 37) % 101) as f32 / 10.0)
            .collect();
        let mut idx = IvfPq::train(dim, 8, 4, &data, Metric::L2, 3);
        for i in 0..400 {
            idx.add(i as u32, &data[i * dim..(i + 1) * dim]);
        }
        idx
    }

    fn assert_rejected(idx: &IvfPq, name: &str) {
        let path = std::env::temp_dir().join(format!(
            "lodestone-ivf-unit-{}-{name}.ivfpq",
            std::process::id()
        ));
        idx.save(&path).unwrap();
        match IvfPq::load(&path) {
            Err(PersistError::Corrupt(_)) => {}
            other => panic!("{name}: expected Corrupt, got ok={}", other.is_ok()),
        }
    }

    #[test]
    fn duplicate_posting_is_rejected() {
        let mut idx = small();
        let dup = idx.lists.iter().flatten().next().unwrap().clone();
        idx.lists[0].push(dup);
        assert_rejected(&idx, "dup");
    }

    #[test]
    fn missing_posting_is_rejected() {
        let mut idx = small();
        let cell = idx.lists.iter().position(|l| !l.is_empty()).unwrap();
        idx.lists[cell].pop();
        assert_rejected(&idx, "missing");
    }

    #[test]
    fn wrong_code_length_is_rejected() {
        let mut idx = small();
        let cell = idx.lists.iter().position(|l| !l.is_empty()).unwrap();
        idx.lists[cell][0].1.push(0);
        assert_rejected(&idx, "codelen");
    }

    #[test]
    fn raw_vector_count_mismatch_is_rejected() {
        let mut idx = small();
        let raw = idx.raw.as_mut().unwrap();
        raw.truncate(raw.len() - idx.dim);
        assert_rejected(&idx, "raw");
    }
}
