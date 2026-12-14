#!/usr/bin/env python3
"""Draw docs/benchmark.svg from the committed raw benchmark output. Standard library only."""
import math
import pathlib
import re

root = pathlib.Path(__file__).resolve().parent.parent
series, name = {"HNSW": [], "IVF-PQ": []}, None
for line in (root / "benchmarks/raw/bench_50k_128d.txt").read_text().splitlines():
    if line.startswith("## "):
        name = line.split()[1]
    elif m := re.match(r"\| (\d+) \| ([\d.]+) \| (\d+) \|", line):
        series[name].append((int(m[1]), float(m[2]), int(m[3])))


def x(qps):  # log scale, 1k to 60k
    return 70 + 650 * math.log(qps / 1000) / math.log(60)


def y(recall):  # linear, 0.45 to 1.05
    return 360 - 300 * (recall - 0.45) / 0.6


out = [
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 420" font-family="system-ui,sans-serif" '
    'font-size="13" role="img" aria-label="recall@10 against single-core queries per second for HNSW and IVF-PQ">',
    '<rect width="760" height="420" rx="10" fill="#0b1220"/>',
    '<g fill="#e2e8f0"><text x="70" y="32" font-size="17" font-weight="600">Recall against throughput, '
    "50,000 x 128-d, one Xeon 8488C core</text>",
]
for r in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
    out.append(f'<path d="M70 {y(r):.1f}H720" stroke="#243047"/><text x="35" y="{y(r) + 4:.1f}">{r:.1f}</text>')
for q in (1000, 2000, 5000, 10000, 20000, 50000):
    out.append(f'<text x="{x(q):.1f}" y="380" text-anchor="middle">{q // 1000}k</text>')
out.append('<text x="395" y="404" text-anchor="middle">queries per second (log scale); y axis: recall@10</text>')
for (label, points), color, knob, dy, ly in zip(
    series.items(), ("#38bdf8", "#fbbf24"), ("ef", "nprobe"), (-12, 22), (300, 322)
):
    path = "L".join(f"{x(q):.1f} {y(r):.1f}" for _, r, q in points)
    out.append(f'<path d="M{path}" fill="none" stroke="{color}" stroke-width="3"/>')
    for v, r, q in points:
        out.append(
            f'<circle cx="{x(q):.1f}" cy="{y(r):.1f}" r="5" fill="{color}"/>'
            f'<text x="{x(q):.1f}" y="{y(r) + dy:.1f}" text-anchor="middle" font-size="11">{v}</text>'
        )
    out.append(f'<text x="90" y="{ly}" fill="{color}">{label} (point labels: {knob})</text>')
out.append("</g></svg>")
(root / "docs/benchmark.svg").write_text("\n".join(out) + "\n")
