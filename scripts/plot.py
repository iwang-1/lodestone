#!/usr/bin/env python3
"""Draw docs/benchmark.svg and print the README tables from the committed raw output. Standard library only."""
import math
import pathlib
import re
import statistics

root = pathlib.Path(__file__).resolve().parent.parent
ROW = re.compile(r"\| (\d+) \| ([\d.]+) \| (\d+) \|")


def tables(text):
    """Map each '## ' heading to its (knob, recall, qps) rows."""
    out = {}
    for part in re.split(r"^## ", text, flags=re.M)[1:]:
        title, _, body = part.partition("\n")
        rows = [(int(a), float(b), int(c)) for a, b, c in ROW.findall(body.split("\n\n")[0])]
        if rows:
            out[title.split("(")[0].split("  ")[0].strip()] = rows
    return out


def median_of_runs(path):
    """Recall is identical across runs; QPS is the median of the runs."""
    runs = [tables(r) for r in re.split(r"^## run \d+$", path.read_text(), flags=re.M)[1:]]
    return {
        name: [
            (rows[i][0], rows[i][1], int(statistics.median(r[name][i][2] for r in runs)))
            for i in range(len(rows))
        ]
        for name, rows in runs[0].items()
    }


lode = median_of_runs(root / "benchmarks/raw/bench_50k_128d_apple_m3max_neon.txt")
faiss = tables((root / "benchmarks/raw/faiss_compare_apple_m3max.txt").read_text())
series = [
    ("lodestone HNSW", lode["HNSW"], "#38bdf8", ""),
    ("faiss HNSW", faiss["faiss IndexHNSWFlat"], "#38bdf8", "6 4"),
    ("lodestone IVF-PQ", lode["IVF-PQ"], "#fbbf24", ""),
    ("lodestone IVF-PQ residual", lode["IVF-PQ residual codes"], "#4ade80", ""),
]


def x(qps):  # log scale, 1k to 60k
    return 70 + 650 * math.log(qps / 1000) / math.log(60)


def y(recall):  # linear, 0.45 to 1.05
    return 360 - 300 * (recall - 0.45) / 0.6


out = [
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 440" font-family="system-ui,sans-serif" '
    'font-size="13" role="img" aria-label="recall@10 against single-core queries per second for HNSW and IVF-PQ">',
    '<rect width="760" height="440" rx="10" fill="#0b1220"/>',
    '<g fill="#e2e8f0"><text x="70" y="32" font-size="17" font-weight="600">Recall against throughput, '
    "50,000 x 128-d, one M3 Max core</text>",
]
for r in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
    out.append(f'<path d="M70 {y(r):.1f}H720" stroke="#243047"/><text x="35" y="{y(r) + 4:.1f}">{r:.1f}</text>')
for q in (1000, 2000, 5000, 10000, 20000, 50000):
    out.append(f'<text x="{x(q):.1f}" y="380" text-anchor="middle">{q // 1000}k</text>')
out.append('<text x="395" y="404" text-anchor="middle">queries per second (log scale); y axis: recall@10</text>')
for i, (label, rows, color, dash) in enumerate(series):
    path = "L".join(f"{x(q):.1f} {y(r):.1f}" for _, r, q in rows)
    extra = f' stroke-dasharray="{dash}"' if dash else ""
    out.append(f'<path d="M{path}" fill="none" stroke="{color}" stroke-width="3"{extra}/>')
    for _, r, q in rows:
        out.append(f'<circle cx="{x(q):.1f}" cy="{y(r):.1f}" r="4" fill="{color}"/>')
for i, (label, _, color, dash) in enumerate(series):
    lx, ly = 90 + 330 * (i % 2), 300 + 22 * (i // 2)
    extra = f' stroke-dasharray="{dash}"' if dash else ""
    out.append(f'<path d="M{lx} {ly}h24" stroke="{color}" stroke-width="3"{extra}/><text x="{lx + 32}" y="{ly + 4}">{label}</text>')
out.append("</g></svg>")
(root / "docs/benchmark.svg").write_text("\n".join(out) + "\n")

if __name__ == "__main__":
    import sys

    if "--tables" in sys.argv:
        for name, rows in {**lode, **{"faiss " + k: v for k, v in faiss.items()}}.items():
            print(f"\n{name}")
            for knob, recall, qps in rows:
                print(f"| {knob} | {recall:.4f} | {qps:,} |")
