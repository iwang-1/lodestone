//! Draw one real HNSW search over 2-d points as an animated SVG:
//! `cargo run --release --example search_trace > docs/search-trace.svg`
use lodestone::dataset;
use lodestone::index::{BruteForce, Hnsw, HnswParams};
use lodestone::Metric;
use std::collections::HashSet;

const W: f32 = 960.0;
const H: f32 = 560.0;
const TOP: f32 = 90.0;
const LOOP_SECS: f32 = 10.0;
const STEPS: usize = 50;

fn main() {
    let (n, k, ef) = (2_000, 10, 32);
    let (data, queries) = dataset::clustered(2, n, 12, 200, 7);
    let mut hnsw = Hnsw::new(2, Metric::L2, HnswParams::new(8));
    let mut exact = BruteForce::new(2, Metric::L2);
    for i in 0..n {
        hnsw.insert(data.get(i));
        exact.add(data.get(i));
    }

    // Show the query that starts furthest from the entry point, so the descent is visible.
    let travel = |q: usize| {
        let mut entry = None;
        hnsw.search_traced(queries.get(q), k, ef, |_, id| {
            entry.get_or_insert(id);
        });
        let (a, b) = (data.get(entry.unwrap() as usize), queries.get(q));
        (a[0] - b[0]).hypot(a[1] - b[1])
    };
    let best = (0..queries.n)
        .max_by(|&a, &b| travel(a).total_cmp(&travel(b)))
        .unwrap();
    let query = queries.get(best);

    let mut descent = Vec::new();
    let mut beam = Vec::new();
    let hits = hnsw.search_traced(query, k, ef, |layer, id| {
        if layer > 0 {
            descent.push(id)
        } else {
            beam.push(id)
        }
    });
    let truth: HashSet<u32> = exact.search(query, k).iter().map(|h| h.0).collect();
    let matched = hits.iter().filter(|h| truth.contains(&h.0)).count();
    let evaluated: HashSet<u32> = descent.iter().chain(&beam).copied().collect();

    let range = |axis: usize| {
        (0..n)
            .map(|i| data.get(i)[axis])
            .fold((f32::MAX, f32::MIN), |(lo, hi), v| (lo.min(v), hi.max(v)))
    };
    let ((x0, x1), (y0, y1)) = (range(0), range(1));
    let scale = ((W - 40.0) / (x1 - x0)).min((H - TOP - 20.0) / (y1 - y0));
    let xy = |p: &[f32]| {
        (
            (W - (x1 - x0) * scale) / 2.0 + (p[0] - x0) * scale,
            TOP + (p[1] - y0) * scale,
        )
    };
    let dot = |id: u32, r: f32, class: &str| {
        let (x, y) = xy(data.get(id as usize));
        println!(r#"<circle cx="{x:.1}" cy="{y:.1}" r="{r}" class="{class}"/>"#);
    };

    println!(
        r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="system-ui,sans-serif" role="img" aria-label="An HNSW search walking from its entry point to the query and finding the nearest neighbors">"#
    );
    println!(
        "<style>.p{{fill:#3d4b63}}.v{{fill:#38bdf8}}.h{{fill:#fbbf24}}.path{{fill:none;stroke:#f472b6;stroke-width:3}}text{{fill:#e2e8f0;font-size:17px}}"
    );
    for s in 0..STEPS {
        // 70% of the loop reveals the search. The -8s delay makes the first frame the finished picture.
        let at = 2.0 + 68.0 * s as f32 / STEPS as f32;
        println!(
            "@keyframes s{s}{{0%,{at:.1}%{{opacity:0}}{:.1}%,100%{{opacity:1}}}}.s{s}{{animation:s{s} {LOOP_SECS}s linear -8s infinite}}",
            at + 0.5
        );
    }
    println!("</style>");
    println!(r##"<rect width="{W}" height="{H}" rx="10" fill="#0b1220"/>"##);
    println!(
        r#"<text x="20" y="32" style="font-size:21px;font-weight:600">One HNSW search over {n} two-dimensional points (k={k}, ef={ef})</text>"#
    );
    println!(
        r#"<text x="20" y="60"><tspan style="fill:#f472b6">greedy descent</tspan>, then <tspan style="fill:#38bdf8">distances evaluated</tspan>: {} of {n}, then <tspan style="fill:#fbbf24">top {k}</tspan>: {matched} of {k} match exact search</text>"#,
        evaluated.len()
    );
    for i in 0..n as u32 {
        dot(i, 2.2, "p");
    }
    let total = descent.len() + beam.len() + 1;
    let step = |i: usize| i * STEPS / total;
    for (i, &id) in beam.iter().enumerate() {
        dot(id, 3.5, &format!("v s{}", step(descent.len() + i)));
    }
    for (i, pair) in descent.windows(2).enumerate() {
        let ((a, b), (c, d)) = (
            xy(data.get(pair[0] as usize)),
            xy(data.get(pair[1] as usize)),
        );
        println!(
            r#"<path d="M{a:.1} {b:.1}L{c:.1} {d:.1}" class="path s{}"/>"#,
            step(i + 1)
        );
    }
    let (ex, ey) = xy(data.get(descent[0] as usize));
    println!(
        r##"<circle cx="{ex:.1}" cy="{ey:.1}" r="8" fill="none" stroke="#f472b6" stroke-width="3"/><text x="{:.1}" y="{:.1}">entry</text>"##,
        ex + 12.0,
        ey + 5.0
    );
    for &(id, _) in &hits {
        dot(id, 4.5, &format!("h s{}", STEPS - 1));
    }
    let (qx, qy) = xy(query);
    println!(
        r##"<path d="M{:.1} {:.1}l14 14m0 -14l-14 14" stroke="#fff" stroke-width="3"/><text x="{:.1}" y="{:.1}">query</text>"##,
        qx - 7.0,
        qy - 7.0,
        qx + 12.0,
        qy - 10.0
    );
    println!("</svg>");
}
