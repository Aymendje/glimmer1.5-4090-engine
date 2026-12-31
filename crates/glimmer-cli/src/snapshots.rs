//! GPU check of the cache that is saved to disk when the server stops.
//!
//! Three entries are saved, damaged in many ways and loaded again. What comes back must give the same scores as
//! a fresh start, to the last bit, and what is refused must leave no page or buffer behind.

use super::first_difference;
use anyhow::{ensure, Context, Result};
use glimmer_core::tokenizer::{EOS_ID, EOT_ID};
use glimmer_runtime::{init_rng_state, snapshot_sections, GlimmerEngine, OffloadedBuf, PagedKvPool, SampleParams, PAGE_SIZE};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

const REPLY: usize = 32;
const SAVE_LIMIT: Duration = Duration::from_secs(60);
/// What a saved entry consists of, in the order of `snapshot_sections`.
const SECTIONS: [&str; 5] = ["header", "tokens", "global pages", "rings", "drafter's ring"];

/// How a request went: what it could reuse, the scores after its last token, and its reply.
struct Seen { reused: usize, ring: bool, scores: Vec<f32>, reply: Vec<u32> }

/// All pools hand out the same GPU memory, so the entries of one are gone once another is used.
fn new_pool(e: &GlimmerEngine) -> PagedKvPool {
    let mut pool = PagedKvPool::new(e.kv.max_ctx, e.kv.max_batch);
    pool.ring_slack = e.kv.swa_ring - e.weights.hparams.swa_window;
    pool
}

/// Read `prompt` in slot 0 as the server does, from whatever `pool` has of it. Without that, `split` says where a
/// chunk ends, so that the comparison reads the same chunks. Returns the pages, what was reused, and whether
/// the drafter could go on too.
fn read(e: &mut GlimmerEngine, pool: &mut PagedKvPool, prompt: &[u32], split: usize) -> Result<(Vec<i32>, usize, bool)> {
    let window = e.weights.hparams.swa_window;
    let found = pool.match_and_pin_prefix(prompt, e.kv.swa_ring, window);
    let (reused, mut table, key) = found.map_or((0, Vec::new(), None), |(n, pages, key, _)| (n, pages, Some(key)));
    let ring = {
        let df = e.dflash.as_mut().context("this check needs the drafter")?;
        match key.as_ref().and_then(|k| pool.get_dflash_snapshot(k, reused)) {
            Some(buf) => { df.restore_rings_slot(0, buf, &e.stream)?; df.set_slot_valid_start(0, reused.saturating_sub(window)); true }
            None => { df.reset_slot(0, reused, &e.stream)?; false }
        }
    };
    if let Some(key) = &key {
        e.kv.restore_swa_slot(0, pool.get_swa_snapshot(key).context("the entry has no rings")?, &e.stream)?;
    }
    e.stream.sync()?;
    pool.ensure_pages(&mut table, prompt.len())?;
    let mut pos = reused;
    for part in [reused.max(split).min(prompt.len()), prompt.len()] {
        while pos < part {
            let n = (part - pos).min(e.opts.ubatch);
            e.prefill_chunk_paged(0, &table, pos, &prompt[pos..pos + n], None, pos + n == prompt.len(), true, 0, false, false)?;
            pos += n;
        }
    }
    e.stream.sync()?;
    Ok((table, reused, ring))
}

fn ask(e: &mut GlimmerEngine, pool: &mut PagedKvPool, prompt: &[u32], split: usize, max_tokens: usize) -> Result<Seen> {
    let (mut table, reused, ring) = read(e, pool, prompt, split)?;
    let scores = e.last_scores()?.to_vec();
    let (params, empty) = (SampleParams { max_tokens, ..Default::default() }, HashMap::new());
    let mut rng = init_rng_state(params.seed);
    let mut reply = vec![e.sample_from_prefill_logits(&params, &mut rng, &empty, None, None)?.0];
    let mut history = prompt.to_vec();
    while reply.len() < max_tokens && !matches!(reply.last(), Some(&EOS_ID | &EOT_ID)) {
        let offer = (max_tokens - reply.len() - 1).min(15);
        pool.ensure_pages(&mut table, history.len() + 1 + offer)?;
        let last = reply[reply.len() - 1];
        let step = e.dflash_step_paged(0, 0, &table, history.len(), last, offer, &history, &params, &mut rng, &empty, None, None, false)?;
        for id in step.emitted_tokens {
            history.push(reply[reply.len() - 1]);
            reply.push(id);
        }
    }
    pool.release_pages(&table);
    Ok(Seen { reused, ring, scores, reply })
}

/// Read `text` and keep the state after it, as the server does after a prompt.
fn remember(e: &mut GlimmerEngine, pool: &mut PagedKvPool, text: &[u32]) -> Result<()> {
    ensure!(text.len() % PAGE_SIZE == 0, "only whole pages are kept");
    let (table, ..) = read(e, pool, text, 0)?;
    let swa = e.kv.snapshot_swa_slot_pooled(0, &e.stream)?;
    let mut ring = e.kv.acquire_ring_pinned()?;
    e.dflash.as_ref().context("no drafter")?.park_rings_slot_into(0, &mut ring, &e.stream)?;
    e.stream.sync()?;
    let unused = pool.register_prefix_full(text, &table, swa, None, Some(ring), text.len().saturating_sub(e.kv.swa_ring), false, &[]);
    unused.into_iter().for_each(|b| e.kv.recycle_pinned(b));
    pool.release_pages(&table);
    Ok(())
}

/// A pool with an entry for each text. The long chat is used after the short one, so it is saved first, and the
/// short one without its pages.
fn fill(e: &mut GlimmerEngine, cases: &[Case]) -> Result<PagedKvPool> {
    let mut pool = new_pool(e);
    for case in cases { remember(e, &mut pool, &case.text)?; }
    Ok(pool)
}

/// A saved text, a prompt that continues it, and the same prompt from a fresh start.
struct Case { name: &'static str, text: Vec<u32>, prompt: Vec<u32>, fresh: Seen }

/// What must be left of an entry.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Left { All, NoRing, Nothing }

struct Check<'a> { e: &'a mut GlimmerEngine, dir: PathBuf, cases: Vec<Case>, tried: usize, problems: Vec<String> }

impl Check<'_> {
    fn wrong(&mut self, what: String) {
        println!("  WRONG: {what}");
        self.problems.push(what);
    }

    /// Load the saved cache, and compare every case with `left`. Replies too, if `replies`.
    fn load(&mut self, what: &str, left: &[Left], replies: bool) -> Result<()> {
        self.tried += 1;
        let mut pool = new_pool(self.e);
        let (before, all) = (self.e.kv.pinned_in_use(), pool.free_page_count());
        let loaded = self.e.kv.load_paged_radix_from_dir(&mut pool, &self.dir, &self.e.stream).unwrap_or(0);
        let after = self.e.kv.pinned_in_use();
        let count = |f: fn(&Left) -> bool| left.iter().filter(|l| f(l)).count();
        let (entries, rings) = (count(|l| *l != Left::Nothing), count(|l| *l == Left::All));
        if loaded != entries { self.wrong(format!("{what}: {loaded} entries came back, expected {entries}")); }
        if (after.0 - before.0, after.1 - before.1) != (entries, rings) {
            self.wrong(format!("{what}: buffers in use went from {before:?} to {after:?}, expected {entries} and {rings} more"));
        }
        if !pool.can_alloc_pages(all) || pool.free_page_count() + pool.cached_radix_pages() != all {
            self.wrong(format!("{what}: {} pages free and {} cached of {all}, or some still in use", pool.free_page_count(), pool.cached_radix_pages()));
        }
        for i in 0..self.cases.len() {
            let Case { name, text, prompt, .. } = &self.cases[i];
            let (name, len) = (*name, text.len());
            let got = ask(self.e, &mut pool, &prompt.clone(), len, if replies { REPLY } else { 1 })?;
            let expected = match left[i] { Left::All => (len, true), Left::NoRing => (len, false), Left::Nothing => (0, false) };
            let fresh = &self.cases[i].fresh;
            let changed = got.scores.iter().zip(&fresh.scores).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            // Without the drafter's ring there are other drafts, which can tip an almost tied token.
            let part = if replies && left[i] != Left::NoRing { first_difference(&got.reply, &fresh.reply) } else { None };
            if (got.reused, got.ring) != expected { self.wrong(format!("{what}: {name} reused {:?}, expected {expected:?}", (got.reused, got.ring))); }
            if changed > 0 { self.wrong(format!("{what}: {changed} scores of {name} are not those of a fresh start")); }
            if let Some(at) = part { self.wrong(format!("{what}: the reply for {name} differs from token {at}")); }
        }
        Ok(())
    }

    /// The files of the current set, each with the case it belongs to.
    fn files(&self) -> Result<Vec<(PathBuf, usize)>> {
        let set = self.dir.join(fs::read_to_string(self.dir.join("radix.current"))?);
        let mut files = fs::read_dir(set)?.map(|f| Ok(f?.path())).collect::<Result<Vec<_>>>()?;
        files.sort();
        files.into_iter().map(|path| {
            let tokens = &snapshot_sections(&path)?[1];
            let case = self.cases.iter().position(|c| c.text.len() as u64 * 4 == tokens.end - tokens.start);
            Ok((path, case.context("an unknown entry was saved")?))
        }).collect()
    }

    fn save(&mut self, pool: &PagedKvPool, limit: Duration) -> Result<usize> {
        self.e.kv.save_paged_radix_to_dir(pool, &self.dir, 8, limit, &self.e.stream)
    }
}

/// Change the bytes from `at` on and return what was there.
fn overwrite(path: &Path, at: u64, len: usize, new: impl Fn(u8) -> u8) -> Result<Vec<u8>> {
    let mut f = File::options().read(true).write(true).open(path)?;
    let mut old = vec![0; len];
    f.seek(SeekFrom::Start(at))?;
    f.read_exact(&mut old)?;
    f.seek(SeekFrom::Start(at))?;
    f.write_all(&old.iter().map(|&b| new(b)).collect::<Vec<u8>>())?;
    Ok(old)
}

pub(super) fn run(e: &mut GlimmerEngine) -> Result<()> {
    let dir = std::env::temp_dir().join(format!("glimmer-check-snapshots-{}", std::process::id()));
    fs::create_dir(&dir)?;
    let done = check(e, &dir);
    let _ = fs::remove_dir_all(&dir);
    let (tried, problems) = done?;
    ensure!(problems.is_empty(), "{} problems with the saved cache. The first: {}", problems.len(), problems[0]);
    println!("PASS snapshots ({tried} times loaded)");
    Ok(())
}

fn check(e: &mut GlimmerEngine, dir: &Path) -> Result<(usize, Vec<String>)> {
    e.enable_snapshots()?;
    let facts: String = (0..700).map(|i| format!("Box {i} holds {} marbles. ", (i * 7919 + 13) % 997)).collect();
    let facts = e.tokenizer.encode_plain(&facts)?;
    let other = e.tokenizer.encode_plain(&"Seven grey owls sat on a wire. One of them was asleep. ".repeat(80))?;
    ensure!(facts.len() >= 5120 && other.len() >= 576, "the texts are too short for this check");
    let question = e.tokenizer.encode_plain("\nIn short, the text above says that")?;
    let mut cases = Vec::new();
    for (name, text) in [("the short chat", &facts[..4096]), ("the long chat", &facts[..5120]), ("the other text", &other[..576])] {
        let prompt = [text, &question].concat();
        let fresh = ask(e, &mut new_pool(e), &prompt, text.len(), REPLY)?;
        cases.push(Case { name, text: text.to_vec(), prompt, fresh });
    }
    let mut pool = fill(e, &cases)?;
    let mut c = Check { e, dir: dir.to_owned(), cases, tried: 0, problems: Vec::new() };
    use Left::*;
    for case in 0..c.cases.len() {
        let (prompt, len) = (c.cases[case].prompt.clone(), c.cases[case].text.len());
        let (warm, fresh) = (ask(c.e, &mut pool, &prompt, len, REPLY)?, &c.cases[case].fresh);
        ensure!((warm.reused, warm.ring) == (len, true), "the comparison itself reused {} of {len} tokens", warm.reused);
        ensure!(warm.scores == fresh.scores && warm.reply == fresh.reply, "even without the disk, the cache changes {}", c.cases[case].name);
        println!("  {}: {len} tokens, {:?}", c.cases[case].name, c.e.tokenizer.decode(&fresh.reply, true));
    }
    let saved = c.save(&pool, SAVE_LIMIT)?;
    ensure!(saved == 3, "{saved} of 3 entries were saved");
    c.load("undamaged", &[All; 3], true)?;

    let files = c.files()?;
    for (path, case) in &files {
        let name = c.cases[*case].name;
        let mut lost = [All; 3];
        lost[*case] = Nothing;
        // The short chat's pages are in the file of the long one.
        if *case == 1 { lost[0] = Nothing; }
        let mut no_ring = [All; 3];
        no_ring[*case] = NoRing;
        let sections = snapshot_sections(path)?;
        for (part, range) in SECTIONS.iter().zip(&sections) {
            if range.is_empty() { continue; }
            let left = if *part == "drafter's ring" { no_ring } else { lost };
            for (which, at) in [("first", range.start), ("middle", range.start + (range.end - range.start) / 2), ("last", range.end - 1)] {
                overwrite(path, at, 1, |b| b ^ 0x10)?;
                c.load(&format!("{name}, one bit in the {which} byte of the {part}"), &left, false)?;
                overwrite(path, at, 1, |b| b ^ 0x10)?;
            }
            // What a power cut can leave: a block that was never written.
            if range.end - range.start >= 3 * 4096 {
                let at = (range.start + (range.end - range.start) / 3).next_multiple_of(4096);
                let old = overwrite(path, at, 4096, |_| 0)?;
                if old.iter().any(|&b| b != 0) { c.load(&format!("{name}, a block of zeros in the {part}"), &left, false)?; }
                let mut f = File::options().write(true).open(path)?;
                f.seek(SeekFrom::Start(at))?;
                f.write_all(&old)?;
            }
        }
        let whole = fs::read(path)?;
        for (how, content) in [("one byte short", &whole[..whole.len() - 1]), ("cut in half", &whole[..whole.len() / 2]),
                               ("only a header", &whole[..sections[0].end as usize]), ("empty", &whole[..0])] {
            fs::write(path, content)?;
            c.load(&format!("{name}, {how}"), &lost, false)?;
        }
        fs::write(path, [&whole[..], &[0]].concat())?;
        c.load(&format!("{name}, one byte too long"), &lost, false)?;
        fs::remove_file(path)?;
        c.load(&format!("{name}, file missing"), &lost, false)?;
        fs::write(path, &whole)?;
    }
    c.load("everything put back", &[All; 3], true)?;

    // Another model, another drafter, no drafter.
    let (model, drafter) = (c.e.kv.config_fingerprint, c.e.kv.drafter_fingerprint);
    c.e.kv.config_fingerprint = model.map(|h| h ^ 1);
    c.load("another model", &[Nothing; 3], false)?;
    c.e.kv.config_fingerprint = model;
    for (what, other) in [("another drafter", drafter.map(|h| h ^ 1)), ("no drafter", None)] {
        c.e.kv.drafter_fingerprint = other;
        c.load(what, &[NoRing; 3], false)?;
    }
    c.e.kv.drafter_fingerprint = drafter;

    // A save that gets nowhere leaves the previous set, and so does one that was killed half way.
    let current = fs::read(dir.join("radix.current"))?;
    let none = c.save(&pool, Duration::ZERO)?;
    if none != 0 || fs::read(dir.join("radix.current"))? != current { c.wrong(format!("a save without time saved {none} entries, or replaced the set")); }
    let killed = dir.join(format!("radix-{:032x}", 1));
    fs::create_dir(&killed)?;
    fs::write(killed.join("radix_00.part"), &fs::read(&files[0].0)?[..100_000])?;
    c.load("after a killed save", &[All; 3], true)?;
    if killed.exists() { c.wrong("the killed save was not cleaned up".into()); }
    // A damaged pointer gives a cold start, and the next save repairs it.
    fs::write(dir.join("radix.current"), "radix-")?;
    c.load("a damaged pointer", &[Nothing; 3], false)?;
    let pool = fill(c.e, &c.cases)?;
    let again = c.save(&pool, SAVE_LIMIT)?;
    if again != 3 { c.wrong(format!("after a damaged pointer, {again} of 3 entries were saved")); }
    c.load("saved again", &[All; 3], true)?;

    // Paused requests go to the disk as well, when RAM runs short.
    let swa = c.e.kv.snapshot_swa_slot(0, &c.e.stream)?;
    let bytes = unsafe { std::slice::from_raw_parts(swa.as_ptr() as *const u8, swa.len_bytes()) }.to_vec();
    for damaged in [false, true] {
        let path = dir.join("job_1_swa.bin");
        let mut buf = OffloadedBuf::Pinned(c.e.kv.snapshot_swa_slot(0, &c.e.stream)?);
        buf.spill_to_nvme(path.clone())?;
        ensure!(!buf.is_pinned() && path.exists(), "nothing was written");
        if damaged { overwrite(&path, bytes.len() as u64 / 2, 1, |b| b ^ 1)?; }
        let same = buf.into_pinned().ok().map(|mut b| b.as_mut_slice() == bytes);
        if same != (!damaged).then_some(true) || path.exists() { c.wrong(format!("a paused request on disk, damaged: {damaged}, came back: {same:?}")); }
    }
    Ok((c.tried, c.problems))
}
