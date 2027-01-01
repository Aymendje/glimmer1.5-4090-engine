//! `--check-pictures`: the picture encoder borrows the end of the text cache for its layers. Wherever they are at the
//! moment, and whatever text wrote there in between, each picture must come out the same to the last bit, and text
//! must keep what it has.

use anyhow::{ensure, Context, Result};
use glimmer_runtime::{DecodedImage, GlimmerEngine, HybridKvCache, PagedKvPool, PinnedHostBuf};
use std::time::Instant;

const SIZES: [(u32, u32); 3] = [(128, 128), (640, 480), (1280, 720)];

/// Any reproducible bytes.
fn noise(seed: u64, out: &mut [u8]) {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    for chunk in out.chunks_mut(8) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        chunk.copy_from_slice(&x.to_le_bytes()[..chunk.len()]);
    }
}

struct Check<'a> {
    e: &'a mut GlimmerEngine,
    /// Makes every picture a new one for the cache of encoded pictures.
    serial: u128,
    expected: Vec<Vec<f32>>,
}

impl Check<'_> {
    /// The encoded pictures of all sizes, and the median time for each in ms.
    fn encode(&mut self, repeats: usize) -> Result<(Vec<Vec<f32>>, String)> {
        let (mut all, mut times) = (Vec::new(), Vec::new());
        for (i, (width, height)) in SIZES.into_iter().enumerate() {
            let mut rgb = vec![0; (width * height * 3) as usize];
            noise(i as u64 + 1, &mut rgb);
            let mut ms = Vec::new();
            for r in 0..repeats {
                self.serial += 1;
                let picture = DecodedImage { rgb: rgb.clone(), width, height, source_hash: self.serial };
                let t = Instant::now();
                let got = self.e.encode_image(&picture)?.embeddings;
                ms.push(t.elapsed().as_secs_f64() * 1000.0);
                if r == 0 { all.push(got.to_vec()) } else { ensure!(same(&got, &all[i]), "{width}x{height} differs when encoded again") }
            }
            ms.sort_by(f64::total_cmp);
            times.push(format!("{width}x{height} {:.1}", ms[ms.len() / 2]));
        }
        Ok((all, times.join(", ")))
    }

    fn compare(&mut self, what: &str, loaded: usize, repeats: usize) -> Result<()> {
        let there = self.loaded();
        ensure!(there == loaded, "{what}: {there} layers are on the GPU, expected {loaded}");
        let (got, ms) = self.encode(repeats)?;
        for ((got, want), (w, h)) in got.iter().zip(&self.expected).zip(SIZES) {
            ensure!(same(got, want), "{what}: {w}x{h} differs from the picture encoded without the text cache");
        }
        println!("PASS {what}: {loaded} layers on the GPU before, {} after, same results. ms: {ms}", self.loaded());
        Ok(())
    }

    fn loaded(&self) -> usize {
        self.e.vision.as_ref().map_or(0, |v| v.loaded_layers())
    }

    fn load_all(&self) -> usize {
        while self.e.load_vision_layer() {}
        self.loaded()
    }

    /// Overwrite these pages, as text would.
    fn write_text(&self, pages: &[i32], seed: u64) -> Result<PinnedHostBuf> {
        let mut text = PinnedHostBuf::alloc(pages.len() * HybridKvCache::global_page_layer_bytes() * self.e.kv.n_global)?;
        noise(seed, text.as_mut_slice());
        self.e.kv.restore_global_pages(pages, &text, &self.e.stream)?;
        Ok(text)
    }
}

fn same(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

pub fn run(e: &mut GlimmerEngine) -> Result<()> {
    let vision = e.vision.as_ref().context("there is no picture encoder in the model folder")?;
    while vision.keep_layer() {}
    let mut c = Check { e, serial: 0, expected: Vec::new() };
    c.encode(1)?; // warm up
    let (expected, ms) = c.encode(5)?;
    ensure!(expected.iter().flatten().all(|x| x.is_finite()), "the encoder gives numbers that are not finite");
    c.expected = expected;
    println!("Without the text cache, ms: {ms}");

    let mut pool = PagedKvPool::new(c.e.kv.max_ctx, c.e.kv.max_batch);
    c.e.share_cache_with_vision(&mut pool)?;
    c.compare("nothing lent yet", 0, 1)?;
    c.e.lend_to_vision(&mut pool);
    let all = c.load_all();
    ensure!(all > 0, "the text cache is too small to lend anything");
    c.compare("all that fit", all, 5)?;

    // Text up to where the encoder starts must neither move it nor change.
    let mut text = Vec::new();
    while c.loaded() == all {
        let more = pool.alloc_pages(64)?;
        if c.loaded() == all { text.extend(more) } else { pool.release_pages(&more) }
    }
    c.e.lend_to_vision(&mut pool);
    ensure!(c.load_all() == all, "the encoder did not come back after text released its pages");
    let written = c.write_text(&text, 7)?;
    c.compare("next to text", all, 1)?;
    c.e.lend_to_vision(&mut pool);
    let mut kept = c.e.kv.park_global_pages(&text, &c.e.stream)?;
    let mut written = written;
    ensure!(kept.as_mut_slice() == written.as_mut_slice(), "the encoder changed text in the cache");
    println!("PASS {} tokens of text are unchanged", text.len() * 64);

    // More text takes the first step, then the second. It writes to all pages it gets.
    let mut steps = Vec::new();
    while c.loaded() > 0 {
        let before = c.loaded();
        while c.loaded() == before { text.extend(pool.alloc_pages(16)?); }
        c.write_text(&text, 8 + before as u64)?;
        steps.push(text.len() * 64);
        c.e.lend_to_vision(&mut pool);
        let left = c.loaded();
        c.compare(&format!("text of {} tokens", text.len() * 64), left, if left > 0 { 5 } else { 1 })?;
    }
    ensure!(steps.len() == 2 || c.e.kv.max_ctx < 1 << 20, "expected to lose the layers in two steps, not at {steps:?} tokens");
    let rest = pool.free_page_count();
    text.extend(pool.alloc_pages(rest)?);
    c.write_text(&text, 99)?;

    // The text ends. Pictures bring the layers back themselves.
    pool.release_pages(&text);
    c.e.lend_to_vision(&mut pool);
    c.compare("after the text", 0, 1)?;
    c.compare("brought back by pictures", all, 1)?;

    // The comparison must notice text that is written over a layer without asking.
    let end = pool.total_pages as i32;
    c.write_text(&(end - 512..end).collect::<Vec<_>>(), 5)?;
    let (damaged, _) = c.encode(1)?;
    ensure!(damaged.iter().zip(&c.expected).all(|(a, b)| !same(a, b)), "damaged layers went unnoticed, so this check proves nothing");
    println!("PASS damaged layers are noticed");
    println!("ALL PICTURE CHECKS PASSED");
    Ok(())
}
