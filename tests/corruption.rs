//! Hostile index files: every truncation and byte flip, and damaged bodies whose checksum has been
//! recomputed, so the structural checks have to hold on their own.

use lodestone::index::{Hnsw, HnswParams, IvfPq};
use lodestone::persist::crc32;
use lodestone::Metric;
use rand::{Rng, SeedableRng};
use rand_pcg::Pcg64;
use std::path::{Path, PathBuf};

fn tmp(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("lodestone-corrupt-{}-{name}", std::process::id()))
}

fn hnsw_file(deletions: bool) -> Vec<u8> {
    let mut index = Hnsw::new(2, Metric::L2, HnswParams::new(4));
    for i in 0..40 {
        index.insert(&[i as f32, (i * 7 % 11) as f32]);
    }
    if deletions {
        (0..40).step_by(3).for_each(|i| {
            index.delete(i);
        });
    }
    let path = tmp(&format!(
        "seed-{deletions}-{:?}.hnsw",
        std::thread::current().id()
    ));
    index.save(&path).unwrap();
    std::fs::read(path).unwrap()
}

fn ivfpq_file(residual: bool) -> Vec<u8> {
    let data: Vec<f32> = (0..300 * 4).map(|i| (i * 37 % 101) as f32).collect();
    let train = if residual {
        IvfPq::train_residual
    } else {
        IvfPq::train
    };
    let mut index = train(4, 4, 2, &data, Metric::L2, 3);
    for i in 0..40 {
        index.add(i, &data[i as usize * 4..][..4]);
    }
    let path = tmp(&format!(
        "seed-{residual}-{:?}.ivfpq",
        std::thread::current().id()
    ));
    index.save(&path).unwrap();
    std::fs::read(path).unwrap()
}

fn reseal(bytes: &mut Vec<u8>) {
    bytes.truncate(bytes.len() - 4);
    let crc = crc32(bytes);
    bytes.extend_from_slice(&crc.to_le_bytes());
}

/// Load the bytes and, if they are accepted, use the index. Neither may panic or abort.
fn exercise_hnsw(path: &Path, bytes: &[u8]) -> bool {
    std::fs::write(path, bytes).unwrap();
    let Ok(mut index) = Hnsw::load(path) else {
        return false;
    };
    // A flipped dimension may still divide the data; query in whatever shape was loaded.
    let dim = u64::from_le_bytes(bytes[12..20].try_into().unwrap()) as usize;
    index.search(&vec![0.5; dim], 5, 16);
    index.insert(&vec![0.25; dim]);
    true
}

fn exercise_ivfpq(path: &Path, bytes: &[u8]) -> bool {
    std::fs::write(path, bytes).unwrap();
    let Ok(index) = IvfPq::load(path) else {
        return false;
    };
    let dim = u64::from_le_bytes(bytes[12..20].try_into().unwrap()) as usize;
    index.search(&vec![0.5; dim], 5, 4);
    true
}

type Exercise = fn(&Path, &[u8]) -> bool;

fn formats() -> [(&'static str, Vec<u8>, Exercise); 4] {
    [
        ("hnsw", hnsw_file(false), exercise_hnsw),
        ("hnsw-deletions", hnsw_file(true), exercise_hnsw),
        ("ivfpq", ivfpq_file(false), exercise_ivfpq),
        ("ivfpq-residual", ivfpq_file(true), exercise_ivfpq),
    ]
}

#[test]
fn every_truncation_and_byte_flip_is_rejected() {
    for (name, good, exercise) in formats() {
        let path = tmp(&format!("flip.{name}"));
        for len in 0..good.len() {
            assert!(!exercise(&path, &good[..len]), "{name} cut to {len} loaded");
        }
        for pos in 0..good.len() {
            let mut bad = good.clone();
            bad[pos] ^= 1 << (pos % 8);
            assert!(!exercise(&path, &bad), "{name} flip at {pos} loaded");
        }
    }
}

#[test]
fn resealed_damage_never_panics() {
    let mut rng = Pcg64::seed_from_u64(4);
    for (name, good, exercise) in formats() {
        let path = tmp(&format!("reseal.{name}"));
        // Every header and count field: overwrite eight bytes with hostile integers.
        for pos in 12..good.len() - 12 {
            if pos > 160 && rng.gen_range(0..8) != 0 {
                continue;
            }
            for value in [0u64, 1, 2, 255, 1 << 32, 1 << 60, u64::MAX] {
                let mut bad = good.clone();
                bad[pos..pos + 8].copy_from_slice(&value.to_le_bytes());
                reseal(&mut bad);
                let run = std::panic::AssertUnwindSafe(|| exercise(&path, &bad));
                assert!(
                    std::panic::catch_unwind(run).is_ok(),
                    "{name}: panic with {value} at byte {pos}"
                );
            }
        }
    }
}

#[test]
fn concurrent_saves_to_one_path_all_succeed() {
    let mut index = Hnsw::new(8, Metric::L2, HnswParams::new(8));
    for i in 0..500 {
        index.insert(&[i as f32; 8]);
    }
    let path = tmp("shared.hnsw");
    std::thread::scope(|s| {
        for _ in 0..8 {
            s.spawn(|| (0..10).for_each(|_| index.save(&path).expect("save")));
        }
    });
    assert_eq!(Hnsw::load(&path).unwrap().len(), 500);
}
