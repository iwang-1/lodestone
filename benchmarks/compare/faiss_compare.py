#!/usr/bin/env python3
"""Run FAISS on the corpus that lodestone-bench uses, one query at a time on one thread.

    cargo run --release --example export_dataset -- /tmp/lodestone-data
    pip install -r benchmarks/compare/requirements.txt
    python3 benchmarks/compare/faiss_compare.py /tmp/lodestone-data

Recall is measured against FAISS's own exact search over the same files.
"""
import sys
import time
import numpy as np
import faiss

faiss.omp_set_num_threads(1)
D, K = 128, 10
root = sys.argv[1]
corpus = np.fromfile(f"{root}/corpus.f32", dtype="<f4").reshape(-1, D)
queries = np.fromfile(f"{root}/queries.f32", dtype="<f4").reshape(-1, D)
print(f"# faiss {faiss.__version__}, numpy {np.__version__}, one thread, one query per call, median of 3 passes")
print(f"# n={len(corpus)} dim={D} queries={len(queries)} k={K}")


def qps(index):
    """Answers and the median QPS of three passes over the queries."""
    rates = []
    for _ in range(3):
        t = time.perf_counter()
        found = np.vstack([index.search(q[None], K)[1] for q in queries])
        rates.append(len(queries) / (time.perf_counter() - t))
    return found, sorted(rates)[1]


def recall(found, truth):
    return float(np.mean([len(set(f) & set(t)) / K for f, t in zip(found, truth)]))


flat = faiss.IndexFlatL2(D)
flat.add(corpus)
truth, flat_qps = qps(flat)
print(f"# exact IndexFlatL2: {flat_qps:.0f} QPS")

hnsw = faiss.IndexHNSWFlat(D, 16)
hnsw.hnsw.efConstruction = 200
t = time.perf_counter()
hnsw.add(corpus)
print(f"hnsw build: {time.perf_counter() - t:.1f}s")
print("\n## faiss IndexHNSWFlat (M=16, efConstruction=200)\n| ef | recall@10 | QPS (1 core) |\n|---:|---:|---:|")
for ef in (16, 32, 64, 128, 256):
    hnsw.hnsw.efSearch = ef
    found, rate = qps(hnsw)
    print(f"| {ef} | {recall(found, truth):.4f} | {rate:.0f} |")

quantizer = faiss.IndexFlatL2(D)
ivf = faiss.IndexIVFPQ(quantizer, D, 256, 32, 8)
ivf.train(corpus[:20_000])
refined = faiss.IndexRefineFlat(ivf)
refined.add(corpus)  # adds to both the quantized index and the exact store
refined.k_factor = 32
print("\n## faiss IndexIVFPQ (nlist=256, m=32) with exact re-ranking of 32*k (IndexRefineFlat)\n| nprobe | recall@10 | QPS (1 core) |\n|---:|---:|---:|")
for nprobe in (1, 4, 8, 16, 32):
    ivf.nprobe = nprobe
    found, rate = qps(refined)
    print(f"| {nprobe} | {recall(found, truth):.4f} | {rate:.0f} |")
