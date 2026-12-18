# lodestone

[![CI](https://github.com/iwang-1/lodestone/actions/workflows/ci.yml/badge.svg)](https://github.com/iwang-1/lodestone/actions/workflows/ci.yml)
[![clippy: -D warnings](https://img.shields.io/badge/clippy-D_warnings-brightgreen.svg)](.github/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Lodestone is a Rust vector search engine written from scratch: a graph index
(HNSW), a compressed index (IVF-PQ) and an exact search that both are measured
against. It trains its own codebooks, saves both indexes to disk and picks
AVX-512, NEON or scalar distance kernels at runtime.

## Watch a search

![Animation of one HNSW search: it hops from the entry point toward the query, evaluates 73 of 2,000 points and returns the same 10 neighbors as exact search](docs/search-trace.svg)

This is one real query against the library's HNSW index, on 2-d points so it can
be drawn. It computes 73 of 2,000 distances and finds the same 10 neighbors as a
full scan. Regenerate it with:

```sh
cargo run --release --example search_trace > docs/search-trace.svg
```

## Results at a glance

50,000 synthetic 128-d vectors, 1,000 queries, top 10, one core of an Apple M3
Max. Recall is the share of the true nearest neighbors a search returns. Speeds
are the median of three runs on a busy machine, so read them as rough.

- **Graph search:** HNSW finds 97.6% of the true neighbors at about 21,000
  queries per second. Checking every vector on one thread manages about 1,800,
  so HNSW is 10x to 12x faster at that recall (9.7x to 12.5x across the runs).
- **Against FAISS:** on the same data, one thread, FAISS's HNSW at `ef=64`
  reaches 0.9921 recall at 16,654 queries per second. Lodestone at `ef=64`
  reaches 0.9964 at 14,253. Its exact scan runs 1,971 queries per second against
  lodestone's 1,774. [Details](#against-faiss)
- **Compression:** IVF-PQ stores each vector in 32 bytes instead of 512. With
  exact re-ranking it reaches 0.975 recall, or 1.000 with residual codes.
  [Details](#how-much-does-re-ranking-buy)
- **Small files:** dropping the original vectors shrinks the index file 13.4x.
  If the caller supplies them at query time, results are identical to the full
  index.
- **NEON kernels:** 6.0x to 11.7x faster per distance call than scalar code, and
  HNSW builds 3.4x faster. [Details](#apple-silicon-neon)
- **Tested against an exact oracle:** randomized tests, hostile index files and
  edge inputs found six bugs, now fixed. [The list](#bugs-the-tests-found)
- **Persistence:** an HNSW index reloads in about 90 ms instead of being rebuilt.
  [Details](#persistence)

An earlier version of this page claimed HNSW was about 33x faster than an exact
scan. That baseline sorted every distance instead of keeping the best ten, and
ran on a different number of cores. The exact scan now keeps a bounded heap, and
the comparison above uses one thread on each side.

Recall and file sizes reproduce exactly, and CI checks them on every push with
[`scripts/check_results.sh`](scripts/check_results.sh). Speeds are wall-clock
timings and are not checked.

## Architecture

```mermaid
flowchart TD
    Q([query vector])
    Q --> B["BruteForce: scan every vector"]
    Q --> H1["HNSW: greedy descent<br>through upper layers"]
    Q --> I1["IVF-PQ: pick the<br>nprobe nearest cells"]
    H1 --> H2["beam search on<br>layer 0, width ef"]
    I1 --> I2["score PQ codes with<br>a lookup table"]
    I2 --> I3["optional exact re-rank<br>of a shortlist"]
    B --> T([exact top k])
    H2 --> A([approximate top k])
    I3 --> A
    T -. recall@k .- A
```

- **[`distance`](src/distance/)**: L2 and inner product, shared by all three
  searches. The backend is detected
  once at runtime. `LODESTONE_FORCE_SCALAR=1` forces the scalar path.
- **[`index::Hnsw`](src/index/hnsw.rs)**: Malkov and Yashunin (2018), including
  the neighbor-selection heuristic (Algorithm 4) that keeps the graph navigable
  on clustered data. `search_traced` reports every node a query touches.
- **[`index::IvfPq`](src/index/ivfpq.rs)** and
  **[`quant::ProductQuantizer`](src/quant/pq.rs)**: Jégou et al. (2011). A
  k-means coarse quantizer feeds inverted lists of product-quantized codes.

## Quickstart

Requires Rust 1.89 or newer.

```sh
git clone https://github.com/iwang-1/lodestone.git
cd lodestone
cargo test --release
```

Library use:

```rust
use lodestone::index::{Hnsw, HnswParams};
use lodestone::Metric;

let mut index = Hnsw::new(4, Metric::L2, HnswParams::new(16));
for i in 0..100 {
    index.insert(&[i as f32, 0.0, 0.0, 0.0]);
}
// ids and squared distances of the 3 nearest; a larger ef trades speed for recall
let hits = index.search(&[41.9, 0.0, 0.0, 0.0], 3, 64);
assert_eq!(hits[0].0, 42);
```

HNSW also supports deletion and filtered search:

```rust
use lodestone::index::{Hnsw, HnswParams};
use lodestone::Metric;

let mut index = Hnsw::new(1, Metric::L2, HnswParams::new(16));
for i in 0..100 {
    index.insert(&[i as f32]);
}
index.delete(42);
assert_eq!(index.search(&[42.0], 1, 64)[0].0, 41);
let even = index.search_filtered(&[42.0], 2, 64, |id| id % 2 == 0);
assert_eq!((even[0].0, even[1].0), (40, 44));
```

A deleted or rejected node still routes the search, so results stay connected.
The cost: a very selective filter walks much of the graph, and deletion frees no
memory. Rebuild after deleting a large share.

Run the benchmarks, and the same data through FAISS:

```sh
RUSTFLAGS="-C target-cpu=native" cargo run --release --bin lodestone-bench
```

```sh
LODESTONE_FORCE_SCALAR=1 RUSTFLAGS="-C target-cpu=native" cargo run --release --bin lodestone-bench
```

```sh
RUSTFLAGS="-C target-cpu=native" cargo run --release --bin lodestone-kernels
```

```sh
cargo run --release --example export_dataset -- /tmp/lodestone-data
python3 -m venv .venv && .venv/bin/pip install -r benchmarks/compare/requirements.txt
.venv/bin/python benchmarks/compare/faiss_compare.py /tmp/lodestone-data
```

## Throughput and recall

Apple M3 Max, `rustc` 1.100.0, queries on one core, median of three runs
([raw](benchmarks/raw/bench_50k_128d_apple_m3max_neon.txt)). Exact search on
the same data: 1,774 queries per second on one thread, 3,029 on all cores.

![recall@10 against single-core queries per second for lodestone and FAISS](docs/benchmark.svg)

The chart and these tables are produced from the raw files by
[`scripts/plot.py`](scripts/plot.py).

| HNSW `ef` | recall@10 | queries/s | vs exact, one thread |
|---:|---:|---:|---:|
| 16  | 0.8996 | 30,937 | 17x |
| 32  | 0.9759 | 20,970 | 12x |
| 64  | 0.9964 | 14,253 | 8.0x |
| 128 | 1.0000 |  9,550 | 5.4x |
| 256 | 1.0000 |  6,721 | 3.8x |

| IVF-PQ `nprobe` | recall@10 | queries/s |
|---:|---:|---:|
| 1  | 0.4850 | 23,409 |
| 4  | 0.9409 | 16,545 |
| 8  | 0.9748 | 13,260 |
| 16 | 0.9747 |  8,339 |
| 32 | 0.9747 |  5,387 |

- `nprobe=8` is the knee for IVF-PQ. Scanning more cells costs speed and adds no
  recall.
- Parameters: 64 Gaussian clusters; HNSW `m=16`, `ef_construction=200`; IVF-PQ
  `nlist=256`, `m=32`, 20,000 training vectors, shortlist of 320.
- An earlier run on a 48 vCPU Xeon with AVX-512
  ([raw](benchmarks/raw/bench_50k_128d.txt)) shows the same recall columns. Its
  exact baseline predates the heap-based scan, so it is not used for ratios.

### Residual codes

`IvfPq::train_residual` encodes each vector's offset from its coarse centroid
instead of the vector. Offsets span a smaller range, so the same 32 bytes rank
more accurately. The price is one lookup table per probed cell.

| `nprobe` | recall@10 | queries/s |
|---:|---:|---:|
| 1  | 0.4864 | 21,349 |
| 4  | 0.9614 |  9,054 |
| 8  | 1.0000 |  5,571 |
| 16 | 1.0000 |  3,045 |
| 32 | 1.0000 |  1,600 |

Plain codes are the better trade at low recall (0.9748 at 13,260 queries per
second against 0.9614 at 9,054). Residual codes are the only way to reach full
recall. Existing files and the default `train` are unchanged.

### Against FAISS

[`faiss_compare.py`](benchmarks/compare/faiss_compare.py) runs FAISS 1.16.1 on
the same files, written by [`export_dataset`](examples/export_dataset.rs), one
query per call on one thread, with recall measured against FAISS's own exact
search ([raw](benchmarks/raw/faiss_compare_apple_m3max.txt)).

| `ef` | lodestone recall / queries/s | FAISS recall / queries/s |
|---:|---:|---:|
| 16  | 0.8996 / 30,937 | 0.8415 / 36,979 |
| 32  | 0.9759 / 20,970 | 0.9506 / 24,588 |
| 64  | 0.9964 / 14,253 | 0.9921 / 16,654 |
| 128 | 1.0000 /  9,550 | 0.9990 /  9,651 |
| 256 | 1.0000 /  6,721 | 0.9998 /  5,662 |

| IVF-PQ with exact re-ranking, `nprobe` | lodestone plain | lodestone residual | FAISS |
|---:|---:|---:|---:|
| 4 | 0.9409 / 16,545 | 0.9614 /  9,054 | 0.9664 / 10,879 |
| 8 | 0.9748 / 13,260 | 1.0000 /  5,571 | 0.9999 /  9,413 |

At equal `ef`, lodestone returns more of the true neighbors and FAISS runs
faster, so neither dominates. FAISS's IVF-PQ is faster than lodestone's residual
variant at the same recall. FAISS runs one query per call from Python, which
adds overhead the Rust code does not pay. Single machine, shared with other
processes; run the script on a quiet one before relying on the gaps.

## How much does re-ranking buy?

A compact deployment keeps only the quantized index and fetches original vectors
for a shortlist. The [example](examples/compact.rs) builds both file formats,
reloads them and checks each against exact search.

| Search mode | Index file (bytes) | Originals needed per query | Recall@10, 8 probes |
|---|---:|---|---:|
| Raw vectors in index | 27,666,578 | up to 320, from the index | 0.9748 |
| Codes only | 2,066,570 | none | 0.2434 |
| Codes, external re-ranking | 2,066,570 | up to 320, from the caller | 0.9748 |

```sh
cargo run --release --example compact
```

- With external re-ranking, IDs and scores match the full index on every query
  at 1, 4, 8, 16 and 32 probes.
- The originals still have to live somewhere. The example keeps them in memory;
  a real external store adds I/O latency. File size is not process memory.

[Raw results](benchmarks/raw/compact_50k_arm64.txt)

The API:

- `IvfPq::train_residual` encodes offsets from the coarse centroid
  ([residual codes](#residual-codes)).
- `into_codes_only()` drops the original vectors.
- `search_with_vectors(query, 10, 8, 320, |id| corpus.get(id as usize))`
  re-ranks from your own store.
- `search_filtered(query, 10, 8, |id| eligible.contains(&id))` filters before
  scoring. If few IDs qualify, raise the probe count.

## Apple Silicon (NEON)

Apple M3 Max. The first table is the per-call kernel cost (`rustc` 1.94.1). The
second is the end-to-end benchmark on the corpus above, median of three runs
each. The scalar column is the same binary with `LODESTONE_FORCE_SCALAR=1`.

| metric | dim | scalar (ns) | NEON (ns) | speedup |
|---|---:|---:|---:|---:|
| L2 | 128  | 50.8   | 7.5  | 6.8x  |
| L2 | 384  | 203.3  | 21.5 | 9.4x  |
| L2 | 768  | 495.1  | 47.6 | 10.4x |
| L2 | 1536 | 1083.4 | 94.5 | 11.5x |
| IP | 128  | 43.5   | 7.3  | 6.0x  |
| IP | 384  | 185.0  | 20.2 | 9.2x  |
| IP | 768  | 476.8  | 50.0 | 9.5x  |
| IP | 1536 | 1056.3 | 90.2 | 11.7x |

| End to end | scalar | NEON | change |
|---|---:|---:|---:|
| HNSW build | 36.6 s | 10.7 s | 3.4x faster |
| HNSW `ef=32`, queries/s | 10,425 | 20,970 | 2.01x |
| HNSW `ef=128`, queries/s | 6,063 | 9,550 | 1.58x |
| IVF-PQ `nprobe=8`, queries/s | 7,156 | 13,260 | 1.85x |

- Recall is identical on both backends at every setting.
- NEON uses four accumulators, so its lead grows with dimension. End-to-end
  gains are smaller because search also walks the graph and keeps heaps.
- The kernel table was recorded before the exact-scan change; kernels were
  untouched by it.

Raw output:
[kernels](benchmarks/raw/kernels_apple_m3max.txt),
[NEON](benchmarks/raw/bench_50k_128d_apple_m3max_neon.txt),
[scalar](benchmarks/raw/bench_50k_128d_apple_m3max_scalar.txt).

## Persistence

`save` and `load` on both index types. M3 Max, 3 runs
([raw](benchmarks/raw/persistence_apple_m3max.txt)):

| | build | `save` | `load` | file |
|---|---:|---:|---:|---:|
| HNSW | 9.4 s | 108 to 112 ms | 89 to 93 ms | 32.4 MiB |
| IVF-PQ | 3.9 to 4.0 s | 91 to 100 ms | 71 to 75 ms | 26.4 MiB |

The [file format](src/persist.rs) is a magic number, a version, a little-endian
body and a CRC-32. An HNSW file with deletions has its own magic number, so
files without any keep the original layout.

- **Crash safe:** `save` writes a temporary file, fsyncs and renames it, so an
  interrupted save leaves the old index intact. Concurrent saves to one path
  each use their own temporary file.
- **Damaged files fail loudly:** `load` checks the checksum and then the
  structure (link ranges, layer counts, one posting per id).
- **Growth continues exactly:** inserting after a reload produces the same bytes
  as never having saved.

## Correctness evidence

```sh
cargo test --release
```

| What is checked | Where |
|---|---|
| Randomized brute force, HNSW, IVF-PQ, filtering and deletion agree with an independent scalar oracle | [properties.rs](tests/properties.rs) |
| SIMD equals scalar at every length from 0 to 300 and four alignments, plus random pairs and extreme values | [kernels.rs](tests/kernels.rs), [differential.rs](tests/differential.rs) |
| Every truncation and byte flip is rejected; damaged files with a recomputed checksum never panic or abort | [corruption.rs](tests/corruption.rs) |
| Round trips are bit-exact and growth after a reload is identical | [persistence.rs](tests/persistence.rs) |
| HNSW and IVF-PQ stay above loose recall floors | [recall.rs](tests/recall.rs) |
| Codes-only, external re-ranking and filtered IVF-PQ agree with a full-probe oracle | [compact.rs](tests/compact.rs) |
| Published recall, file sizes and both figures still reproduce | [check_results.sh](scripts/check_results.sh) |

[CI](.github/workflows/ci.yml) runs formatting, clippy with warnings denied, the
tests and the reproduction check on Linux x86_64 and Apple Silicon. The
`lodestone-kernels` step prints the backend it used. macOS runs report `neon`.
GitHub's x86_64 runners vary: one run reported `avx512` and a later one
`scalar`, so CI does not reliably cover the AVX-512 kernels. Run the tests on an
AVX-512 host to exercise them.

### Bugs the tests found

| Bug | Effect before the fix |
|---|---|
| `DistanceFn::distance` checked lengths only in debug builds | Out-of-bounds read from safe code in release builds |
| HNSW `load` trusted the stored parameters | A crafted file aborted the process on a 70 TB allocation |
| `m = 1` was accepted | Infinite level multiplier |
| NaN and infinite components were accepted | Distances with no usable order |
| Every save used the same temporary file name | Concurrent saves to one path failed |
| `recall_at_k` divided by `k` even with fewer than `k` true neighbors | A perfect answer scored 0.2 |

The fixes are assertions or load errors. None changed a published number.

## Design boundaries

- Indexes load fully into memory. No mmap, no incremental on-disk update.
- HNSW supports insert and delete; IVF-PQ only insert. Neither updates or
  compacts in place. Writes need `&mut self`, so there are no concurrent
  writers. `IvfPq::add` needs dense, increasing ids.
- Heavy exact duplication hurts HNSW: with `m=16`, only 33 copies of one vector
  are reachable, however many were inserted. Deduplicate first.
- Vector components must be finite; NaN or infinity panics.
- The data is a seeded Gaussian mixture, so runs need no download. Real
  embeddings may behave differently.
- k-means uses random seeding and a fixed iteration budget, which limits IVF-PQ
  recall.
- HNSW is approximate. A recall of 1.0000 on these queries is a measurement, not
  a guarantee.

## Repository map

| Path | Responsibility |
|---|---|
| `src/distance/` | L2 / inner-product kernels: AVX-512, NEON, scalar oracle |
| `src/index/brute.rs` | Exact parallel scan (recall ground truth) |
| `src/index/hnsw.rs` | HNSW graph index |
| `src/index/ivfpq.rs` | IVF-PQ compressed inverted file + re-ranking |
| `src/quant/pq.rs` | Product quantizer, k-means, ADC |
| `src/eval.rs` | recall@k against the oracle |
| `src/dataset.rs` | Seeded reproducible clustered corpora |
| `examples/` | Search animation and compact-index experiment |
| `scripts/` | Chart drawing and result reproduction |
| `src/bin/bench.rs` | Recall-vs-QPS benchmark harness |
| `src/bin/kernels.rs` | Per-call kernel cost, scalar vs SIMD |
| `src/persist.rs` | Index file format: magic, version, CRC-32, atomic write |
| `tests/` | Oracle, corruption, SIMD, recall, persistence and compact-index tests |
| `benchmarks/raw/` | Committed raw benchmark output |

License: [MIT](LICENSE)
