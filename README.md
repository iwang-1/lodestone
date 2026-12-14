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

50,000 synthetic 128-d vectors, 1,000 queries, top 10. Recall is the share of
the true nearest neighbors that a search returns.

- **Graph search:** HNSW finds 97.6% of the true neighbors at about 31,800
  queries per second on one Xeon core. The exact scan, using all 48 vCPU, does
  about 970. [Table](#throughput-and-recall)
- **Compression:** IVF-PQ stores each vector in 32 bytes instead of 512. With
  exact re-ranking it reaches 0.975 recall; without it, 0.243.
  [Details](#how-much-does-re-ranking-buy)
- **Small files:** dropping the original vectors shrinks the index file 13.4x.
  If the caller supplies them at query time, results are identical to the full
  index.
- **NEON kernels:** 6.0x to 11.7x faster per distance call than scalar code on
  an M3 Max, and HNSW builds in 8.9 s instead of 30.3 s.
  [Details](#apple-silicon-neon)
- **Tested against an exact oracle:** randomized tests, hostile index files and
  edge inputs found six bugs, now fixed. [The list](#bugs-the-tests-found)
- **Persistence:** an HNSW index reloads in about 90 ms instead of being rebuilt
  in 9.4 s. [Details](#persistence)

Recall and file sizes reproduce exactly, and CI checks them on every push with
[`scripts/check_results.sh`](scripts/check_results.sh). Speeds are wall-clock
timings from one machine each. They are not a comparison with any production
library.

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

Run the benchmarks:

```sh
RUSTFLAGS="-C target-cpu=native" cargo run --release --bin lodestone-bench
```

```sh
LODESTONE_FORCE_SCALAR=1 RUSTFLAGS="-C target-cpu=native" cargo run --release --bin lodestone-bench
```

```sh
RUSTFLAGS="-C target-cpu=native" cargo run --release --bin lodestone-kernels
```

## Throughput and recall

Intel Xeon Platinum 8488C (48 vCPU, AVX-512), `rustc` 1.95.0. Queries run on one
core; the exact scan runs in parallel on all 48 vCPU at about 970 queries per
second. [Raw output](benchmarks/raw/bench_50k_128d.txt).

![recall@10 against single-core queries per second for HNSW and IVF-PQ](docs/benchmark.svg)

The chart is drawn from that raw file by [`scripts/plot.py`](scripts/plot.py).

| HNSW `ef` | recall@10 | queries/s |
|---:|---:|---:|
| 16  | 0.8996 | 47,335 |
| 32  | 0.9759 | 31,845 |
| 64  | 0.9964 | 20,946 |
| 128 | 1.0000 | 13,514 |
| 256 | 1.0000 |  8,898 |

| IVF-PQ `nprobe` | recall@10 | queries/s |
|---:|---:|---:|
| 1  | 0.4850 | 9,797 |
| 4  | 0.9409 | 6,128 |
| 8  | 0.9748 | 4,110 |
| 16 | 0.9747 | 2,305 |
| 32 | 0.9747 | 1,229 |

- At 90% recall or better, HNSW on one core is 9x to 33x faster than the exact
  scan on all cores.
- `nprobe=8` is the knee for IVF-PQ. Scanning more cells costs speed and adds no
  recall.
- Parameters: 64 Gaussian clusters; HNSW `m=16`, `ef_construction=200`; IVF-PQ
  `nlist=256`, `m=32`, 20,000 training vectors, shortlist of 320.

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

- `into_codes_only()` drops the original vectors.
- `search_with_vectors(query, 10, 8, 320, |id| corpus.get(id as usize))`
  re-ranks from your own store.
- `search_filtered(query, 10, 8, |id| eligible.contains(&id))` filters before
  scoring. If few IDs qualify, raise the probe count.

## Apple Silicon (NEON)

Apple M3 Max, `rustc` 1.94.1. Same corpus and seeds as above. The scalar column
is the same binary with `LODESTONE_FORCE_SCALAR=1`.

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
| HNSW build | 30.3 s | 8.9 s | 3.4x faster |
| HNSW `ef=32`, queries/s | 12,974 | 25,078 | 1.93x |
| HNSW `ef=128`, queries/s | 7,103 | 11,235 | 1.58x |
| IVF-PQ `nprobe=8`, queries/s | 5,555 | 6,934 | 1.25x |

- Recall is identical on both backends at every setting.
- NEON uses four accumulators, so its lead grows with dimension. End-to-end
  gains are smaller because search also walks the graph and keeps heaps.
- These timings predate the compact-storage change to IVF-PQ.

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
tests and the reproduction check on Linux x86_64 and Apple Silicon. GitHub's
x86_64 runners may lack AVX-512, in which case CI covers only the scalar path
there; run the tests on an AVX-512 host to exercise those kernels.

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
