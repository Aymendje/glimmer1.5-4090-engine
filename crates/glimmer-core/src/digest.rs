//! Fast content hashing of model files.
//!
//! Saved caches are only valid for the exact weights that produced them, so files are hashed in full.
//! Sampling a few blocks would miss a change in the middle of a large file. At several GB/s, hashing
//! costs about as much as reading the files, which are already in the page cache after loading.
//! This detects accidental mismatches; it is not a cryptographic hash.

use anyhow::{Context, Result};
use memmap2::Mmap;
use std::fs::File;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

const P1: u64 = 0x9E37_79B1_85EB_CA87;
const P2: u64 = 0xC2B2_AE3D_27D4_EB4F;
const CHUNK: usize = 32 * 1024 * 1024;

fn round(acc: u64, word: u64) -> u64 {
    acc.wrapping_add(word.wrapping_mul(P2)).rotate_left(31).wrapping_mul(P1)
}

fn finish(mut h: u64) -> u64 {
    h = (h ^ (h >> 33)).wrapping_mul(P2);
    h = (h ^ (h >> 29)).wrapping_mul(P1);
    h ^ (h >> 32)
}

/// Hash `bytes` in four independent lanes, 32 bytes at a time.
pub fn hash_bytes(seed: u64, bytes: &[u8]) -> u64 {
    let word = |b: &[u8]| u64::from_le_bytes(b.try_into().unwrap());
    let mut lanes = [seed.wrapping_add(P1), seed ^ P2, seed, seed.wrapping_sub(P1)];
    let mut blocks = bytes.chunks_exact(32);
    for block in &mut blocks {
        for (lane, w) in lanes.iter_mut().zip(block.chunks_exact(8)) {
            *lane = round(*lane, word(w));
        }
    }
    let mut h = lanes.iter().fold(bytes.len() as u64, |h, &l| round(h, l));
    for rest in blocks.remainder().chunks(8) {
        let mut buf = [0u8; 8];
        buf[..rest.len()].copy_from_slice(rest);
        h = round(h, u64::from_le_bytes(buf));
    }
    finish(h)
}

/// Hash a large buffer with several threads.
pub fn hash_large(bytes: &[u8]) -> u64 {
    let n = bytes.len().div_ceil(CHUNK);
    let threads = std::thread::available_parallelism().map_or(1, |p| p.get()).clamp(1, 8).min(n.max(1));
    let next = AtomicUsize::new(0);
    let mut hashes = vec![0u64; n];
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..threads)
            .map(|_| {
                scope.spawn(|| {
                    let mut done = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= n {
                            return done;
                        }
                        let end = ((i + 1) * CHUNK).min(bytes.len());
                        done.push((i, hash_bytes(i as u64, &bytes[i * CHUNK..end])));
                    }
                })
            })
            .collect();
        for w in workers {
            for (i, h) in w.join().expect("hash worker panicked") {
                hashes[i] = h;
            }
        }
    });
    hashes.iter().fold(bytes.len() as u64, |h, &c| round(h, c))
}

/// Combined hash of every byte of `files`, in order. Fails if any of them can't be read.
pub fn hash_files<'a>(files: impl IntoIterator<Item = &'a Path>) -> Result<u64> {
    let mut h = P1;
    for path in files {
        let file = File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
        let len = file.metadata()?.len();
        // Mapping an empty file is an error on some platforms.
        let content = if len == 0 {
            0
        } else {
            let map = unsafe { Mmap::map(&file) }.with_context(|| format!("failed to map {}", path.display()))?;
            hash_large(&map)
        };
        h = round(round(h, len), content);
    }
    Ok(finish(h))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_byte_matters() {
        let data: Vec<u8> = (0..200u32).map(|i| (i * 7) as u8).collect();
        let base = hash_bytes(1, &data);
        for i in 0..data.len() {
            let mut d = data.clone();
            d[i] ^= 1;
            assert_ne!(hash_bytes(1, &d), base, "byte {i}");
        }
        for len in 0..data.len() {
            assert_ne!(hash_bytes(1, &data[..len]), base, "length {len}");
        }
        assert_ne!(hash_bytes(2, &data), base);
    }

    #[test]
    fn files_are_hashed_in_full_and_in_order() {
        let dir = std::env::temp_dir().join(format!("glimmer-digest-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (a, b) = (dir.join("a"), dir.join("b"));
        let mut big = vec![3u8; CHUNK * 2 + 17];
        std::fs::write(&a, &big).unwrap();
        std::fs::write(&b, b"small").unwrap();
        let base = hash_files([a.as_path(), b.as_path()]).unwrap();
        assert_eq!(base, hash_files([a.as_path(), b.as_path()]).unwrap());
        assert_ne!(base, hash_files([b.as_path(), a.as_path()]).unwrap());
        // The middle of a large file, where three samples would never look.
        big[CHUNK + CHUNK / 3] ^= 1;
        std::fs::write(&a, &big).unwrap();
        assert_ne!(base, hash_files([a.as_path(), b.as_path()]).unwrap());
        assert!(hash_files([dir.join("missing").as_path()]).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
