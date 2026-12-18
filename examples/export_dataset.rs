//! Write the benchmark corpus and queries as raw little-endian f32 so another library can index the same
//! data: `cargo run --release --example export_dataset -- <dir>`
use lodestone::dataset;
use std::{fs, path::PathBuf};

fn main() {
    let dir: PathBuf = std::env::args()
        .nth(1)
        .expect("usage: export_dataset <dir>")
        .into();
    fs::create_dir_all(&dir).unwrap();
    // The same call as lodestone-bench with its defaults.
    let (corpus, queries) = dataset::clustered(128, 50_000, 64, 1_000, 0xC0FFEE);
    for (name, c) in [("corpus.f32", corpus), ("queries.f32", queries)] {
        let bytes: Vec<u8> = c.data.iter().flat_map(|x| x.to_le_bytes()).collect();
        fs::write(dir.join(name), bytes).unwrap();
    }
}
