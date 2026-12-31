//! Checks what the engine draws its tokens from, on the scores of the real model.
//!
//! The engine takes shortcuts: the GPU's 64 best tokens instead of all 202,048 scores, and guards that look
//! at a few tokens only. With [`GlimmerEngine::trace_decisions`] it notes every choice, and
//! [`GlimmerEngine::check_decisions`] works them out again from the complete row, by the definition, for the
//! guards and settings that the caller expects at that point.

use super::{dist_from_top64, target_dist_guarded, GlimmerEngine, JsonChannelGuard, Limits, SampleParams, SamplingGuards};
use anyhow::{ensure, Context, Result};
use crate::dflash::DraftTree;
use glimmer_core::tokenizer::{GlimmerTokenizer, EOS_ID, EOT_ID, MESSAGE_ID};
use crate::paged_kv::PAGE_SIZE;
use glimmer_cuda::runtime::{
    rt_batch_softcap_argmax, rt_batch_top64, rt_logit_softcap_argmax, CudaGraphExec, CudaStream, GpuBuf, PinnedHostBuf, VocabOrder,
};
use std::collections::HashMap;

/// What one row of a step was given. Its scores are for the token after that.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FedRow {
    pub slot: usize,
    pub position: usize,
    pub token: u32,
    /// The row of the same step that holds the token before this one.
    pub parent: Option<usize>,
}

/// One token chosen from row `row` of `logits_m16`.
pub struct Decision {
    /// Row in the packed batch.
    pub row: usize,
    pub token: u32,
    /// What it was drawn from. Empty if the best token was taken.
    dist: Vec<(u32, f32)>,
    /// The GPU's best tokens decided it, without the complete scores.
    pub by_shortlist: bool,
}

/// The rows of the last step, and the choices since the trace was last taken, in the order they were made.
#[derive(Default)]
pub struct Trace {
    pub rows: Vec<FedRow>,
    pub decisions: Vec<Decision>,
}

/// A choice, and what it should have been made with. The caller works that out by itself, so that a wrong
/// state in the engine shows as well.
pub struct Expected<'a> {
    pub decision: &'a Decision,
    pub guards: Option<SamplingGuards>,
    pub params: SampleParams,
}

pub struct CheckedDecision {
    /// How much the guards ruled out here.
    pub guard: &'static str,
    /// What the token has to be drawn from, the most likely one first.
    pub definition: Vec<(u32, f64)>,
    /// The 64 best legal tokens and their scores.
    pub best: Vec<(u32, f64)>,
    /// How the engine's own distribution or choice differs from the definition.
    pub problem: Option<String>,
}

/// The allowed tokens, ranked like on the GPU: the best score first, and equal numbers (also -0 and +0) by
/// ID. Only the first `k` of them, unless `k` is 0.
fn ranked(row: &[f32], k: usize, allowed: impl Fn(u32) -> bool) -> Vec<(u32, f64)> {
    let mut all: Vec<(u32, f64)> =
        (0u32..).zip(row).filter(|(id, _)| allowed(*id)).map(|(id, &v)| (id, f64::from(v))).collect();
    let by_rank = |a: &(u32, f64), b: &(u32, f64)| {
        b.1.partial_cmp(&a.1).expect("a score is not a number").then(a.0.cmp(&b.0))
    };
    if (1..all.len()).contains(&k) {
        all.select_nth_unstable_by(k - 1, by_rank);
        all.truncate(k);
    }
    all.sort_unstable_by(by_rank);
    all
}

/// A sum without any rounding, after Shewchuk, like `fsum` in Python. It is kept as numbers that don't
/// overlap, the largest one last, so that one has the sign of the whole sum.
#[derive(Default)]
struct Exact(Vec<f64>);

impl Exact {
    fn add(&mut self, mut x: f64) {
        let mut kept = 0;
        for i in 0..self.0.len() {
            let y = self.0[i];
            let (large, small) = if x.abs() < y.abs() { (y, x) } else { (x, y) };
            x = large + small;
            let lost = small - (x - large);
            if lost != 0.0 {
                self.0[kept] = lost;
                kept += 1;
            }
        }
        self.0.truncate(kept);
        if x != 0.0 { self.0.push(x); }
    }

    fn add_product(&mut self, a: f64, b: f64) {
        let product = a * b;
        self.add(product);
        self.add(a.mul_add(b, -product));
    }

    fn sign(&self) -> f64 {
        self.0.last().map_or(0.0, |x| x.signum())
    }
}

/// The definition of constrained sampling, written without the engine's shortcuts: tokens that aren't
/// allowed do not exist, and only then come top-k, min-p and top-p. The most likely token comes first.
///
/// It must not share a weakness with the engine, so its sums are exact in another way.
pub(super) fn definition(row: &[f32], p: &SampleParams, allowed: impl Fn(u32) -> bool) -> Vec<(u32, f64)> {
    let mut all = ranked(row, p.top_k, allowed);
    let Some(&(_, best)) = all.first() else { return all };
    // Relative to the best token, which weighs 1.
    let weigh = |score: f64| ((score - best) / f64::from(p.temperature)).exp();
    all.iter_mut().for_each(|x| x.1 = weigh(x.1));
    all.retain(|x| x.1 >= f64::from(p.min_p.min(1.0)));
    if p.top_p < 1.0 {
        // A token counts as long as those before it hold less than `top_p` of everything. The weights are
        // scaled by a power of two, so that products with the smallest ones have no digits below an `f64`.
        let scaled = |w: f64| w * 2f64.powi(900);
        let mut balance = Exact::default();
        all.iter().for_each(|x| balance.add_product(-f64::from(p.top_p), scaled(x.1)));
        // A weight too small for an `f64` is still more than nothing. In a tie, those before hold less.
        let vanished = all.iter().any(|x| x.1 == 0.0);
        let mut first = true;
        all.retain(|x| {
            let keep = std::mem::take(&mut first) || balance.sign() < 0.0 || (balance.sign() == 0.0 && vanished);
            balance.add(scaled(x.1));
            keep
        });
    }
    let sum: f64 = all.iter().rev().map(|x| x.1).sum();
    all.iter_mut().for_each(|x| x.1 /= sum);
    all
}

/// Ask the guards about every token of the vocabulary, one by one.
fn allowed_tokens(vocab: usize, guards: Option<&SamplingGuards>, tok: &GlimmerTokenizer, threads: usize) -> Vec<bool> {
    let mut allowed = vec![true; vocab];
    let Some(guards) = guards else { return allowed };
    let size = vocab.div_ceil(threads);
    std::thread::scope(|s| {
        for (part, slots) in allowed.chunks_mut(size).enumerate() {
            s.spawn(move || {
                for (id, slot) in (part * size..).zip(slots) {
                    *slot = guards.allows_token(id as u32, tok);
                }
            });
        }
    });
    allowed
}

/// Where the engine's distribution differs from the definition, if it does.
pub(super) fn difference(got: &[(u32, f32)], want: &[(u32, f64)]) -> Option<String> {
    if got.len() != want.len() {
        return Some(format!("{} tokens instead of {}", got.len(), want.len()));
    }
    // Both are sorted, so equal sets are equal lists. An `f32` holds 7 digits. Comparing with something
    // that isn't a number is always false, so those are looked for first.
    let differs = |(g, w): (&(u32, f32), &(u32, f64))| {
        !g.1.is_finite() || !w.1.is_finite() || g.0 != w.0 || (f64::from(g.1) - w.1).abs() > 1e-6 * w.1 + 1e-12
    };
    let at = got.iter().zip(want).position(differs)?;
    Some(format!("place {at}: token {} with {} instead of {} with {}", got[at].0, got[at].1, want[at].0, want[at].1))
}

/// Scores by token, each row with ties in a place where the wrong order would show.
fn tied_rows(vocab: usize) -> Vec<(&'static str, Vec<f32>)> {
    let noise = |seed: u64| -> Vec<f32> {
        let mut state = seed;
        (0..vocab).map(|_| {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            ((state >> 33) % 80) as f32 * 0.125 - 30.0
        }).collect()
    };
    let special = 200_000; // the first of the special tokens, which a shortlist moves to the front
    let with = |seed: u64, at: &[(usize, f32)]| { let mut row = noise(seed); at.iter().for_each(|&(id, v)| row[id] = v); row };
    let last_places: Vec<(usize, f32)> = (0..60).map(|i| (1000 + 3301 * i, 5.0 + i as f32 * 0.125))
        .chain([2_048, 2_049, 60_000, 150_000, 199_999, special + 1, special + 8, vocab - 1].map(|id| (id, 4.0))).collect();
    let near: Vec<(usize, f32)> = (0..90).map(|i| (vocab - 1 - 2207 * i, f32::from_bits(4f32.to_bits() + (i % 3) as u32))).collect();
    let zeros: Vec<(usize, f32)> = (0..100).map(|i| (7 + 1999 * i, if i % 2 == 0 { 0.0 } else { -0.0 })).collect();
    vec![
        ("first place: token 2048 and the end of the text", with(1, &[(2_048, 9.0), (EOS_ID as usize, 9.0)])),
        ("first place: both ends of each part", with(2, &[(vocab - 1, 9.0), (special, 9.0), (special - 1, 9.0), (2_047, 9.0)])),
        ("places 61 to 64: ordinary and special tokens", with(3, &last_places)),
        ("many near ties", with(4, &near)),
        ("zeros of both signs", with(5, &zeros)),
        ("all equal", vec![1.5; vocab]),
        ("only the noise", noise(6)),
    ]
}

impl GlimmerEngine {
    /// Put scores with ties where the model writes its own, and compare what the engine chooses from them with the
    /// definition: the best score first, and among equal scores the lower token. Returns how many choices were checked.
    ///
    /// This covers one row and several, with and without CUDA graphs, the short list and complete rows, and logprobs.
    /// With `GLIMMER_DRAFT_VOCAB`, the rows of the output matrix are in another order, which must not show.
    pub fn check_ties(&mut self) -> Result<usize> {
        let vocab = self.weights.hparams.vocab_size;
        let order = self.weights.order;
        let rows = tied_rows(vocab);
        let stored: Vec<f32> = rows.iter().flat_map(|(_, r)| (0..vocab as u32).map(|p| r[order.id(p) as usize])).collect();
        let sampled = SampleParams { temperature: 0.7, top_p: 1.0, min_p: 0.0, ..Default::default() };
        let settings: Vec<SampleParams> = [(1, 1.0), (2, 1.0), (20, 0.9), (61, 1.0), (62, 1.0), (63, 1.0), (64, 1.0), (64, 0.97)]
            .iter().map(|&(top_k, top_p)| SampleParams { top_k, top_p, ..sampled }).collect();
        let mut checked = 0;
        // Several rows, as in a drafted or batched step.
        for (n, graph) in [(1, false), (rows.len(), false), (1, true), (rows.len(), true)] {
            self.ws.logits_m16.copy_from_f32(&stored[..n * vocab], &self.stream)?;
            let ws = &self.ws;
            let rank = || -> Result<()> {
                rt_batch_softcap_argmax(&self.stream, &ws.logits_m16, n as i32, vocab as i32, 1.0, 0.0, true, order,
                    Some(&ws.d_argmax_m16), Some(&ws.ws_top64_tmp))?;
                rt_batch_top64(&self.stream, &ws.logits_m16, n as i32, vocab as i32, order, &ws.d_top64_ids, &ws.d_top64_vals, &ws.ws_top64_tmp)
            };
            if graph {
                self.stream.sync()?;
                CudaGraphExec::capture(&self.stream, rank)?.launch(&self.stream)?;
                self.stream.sync()?;
            } else {
                rank()?;
            }
            let (mut best, mut ids) = (vec![0u8; n * 4], vec![0u8; n * 256]);
            ws.d_argmax_m16.copy_to_host(&mut best, &self.stream)?;
            ws.d_top64_ids.copy_to_host(&mut ids, &self.stream)?;
            ws.d_top64_vals.copy_to_f32(&mut self.host_top64_vals[..n * 64], &self.stream)?;
            self.stream.sync()?;
            let id = |b: &[u8]| u32::from_le_bytes(b.try_into().unwrap());
            self.host_top64_ids.iter_mut().zip(ids.chunks_exact(4)).for_each(|(to, b)| *to = id(b));
            for (r, (name, row)) in rows[..n].iter().enumerate() {
                let what = format!("\"{name}\", row {r} of {n}, graph {graph}");
                let want = ranked(row, 1, |_| true)[0].0;
                let got = [id(&best[r * 4..r * 4 + 4]), self.host_top64_ids[r * 64], self.best_legal(self.host_top64_ids[r * 64], r, None)?];
                ensure!(got == [want; 3], "{what}: the best token is {want}, not {got:?}");
                for p in &settings {
                    let dist = self.row_dist(r, p, None)?.0;
                    if let Some(problem) = difference(&dist, &definition(row, p, |_| true)) {
                        anyhow::bail!("{what}, top-k {}, top-p {}: {problem}", p.top_k, p.top_p);
                    }
                }
                self.fetch_logits_m16_rows(r, 1)?;
                ensure!(self.host_logits_m16_slice()[r * vocab..][..vocab].iter().zip(row).all(|(a, b)| a == b), "{what}: another complete row");
                checked += 2 + settings.len();
            }
        }
        // One row, as after reading a prompt.
        let greedy = SampleParams { temperature: 0.0, ..sampled };
        let empty = HashMap::new();
        for (r, (name, row)) in rows.iter().enumerate() {
            self.ws.logits.copy_from_f32(&stored[r * vocab..(r + 1) * vocab], &self.stream)?;
            rt_logit_softcap_argmax(&self.stream, &self.ws.logits, vocab as i32, 1.0, 0.0, order, Some(&self.ws.d_argmax))?;
            let top_k_100 = SampleParams { top_k: 100, ..sampled }; // more than the short list has
            for p in settings.iter().chain([&greedy, &top_k_100]) {
                for want_logprobs in [false, true] {
                    let p = SampleParams { want_logprobs, top_logprobs: 20, ..*p };
                    let what = format!("\"{name}\", after a prompt, temperature {}, top-k {}, logprobs {want_logprobs}", p.temperature, p.top_k);
                    let mut rng = 0x5EED ^ checked as u64;
                    let (token, logprob) = self.sample_from_prefill_logits(&p, &mut rng, &empty, None, None)?;
                    let list = if p.temperature > 0.0 { definition(row, &p, |_| true) } else { ranked(row, 1, |_| true) };
                    ensure!(list.iter().any(|x| x.0 == token), "{what}: token {token} is none of {} tokens", list.len());
                    if let Some(lp) = logprob {
                        let text = |id: u32| self.tokenizer.decode_token(id);
                        let want: Vec<String> = ranked(row, 20, |_| true).iter().map(|x| text(x.0)).collect();
                        let got: Vec<String> = lp.top_logprobs.into_iter().map(|t| t.token).collect();
                        ensure!(got == want && lp.token == text(token), "{what}: the alternatives are {got:?} and not {want:?}");
                    }
                    checked += 1;
                }
            }
        }
        Ok(checked)
    }

    /// Note every choice from now on, or stop doing so. Not for requests with penalties or a logit bias.
    pub fn trace_decisions(&mut self, on: bool) {
        self.trace = on.then(Trace::default);
    }

    /// Note what the rows of the next step are given.
    pub(super) fn note_rows(&mut self, rows: impl Iterator<Item = FedRow>) {
        if let Some(trace) = &mut self.trace { trace.rows = rows.collect(); }
    }

    pub(super) fn note(&mut self, row: usize, token: u32, dist: Vec<(u32, f32)>, by_shortlist: bool) {
        if let Some(trace) = &mut self.trace { trace.decisions.push(Decision { row, token, dist, by_shortlist }); }
    }

    /// Everything noted since the last call. Take it after every step, and check it before the next one:
    /// the scores have to be on the GPU still.
    pub fn take_trace(&mut self) -> Trace {
        self.trace.as_mut().map(std::mem::take).unwrap_or_default()
    }

    /// Run draft trees like a real step does, and return the complete scores of every node, for each reply.
    /// Nothing is accepted. The cache keeps what the rows wrote after `positions`.
    /// Also returns where each reply's block table starts, for `keep_drafts`.
    pub fn score_drafts(&mut self, slots: &[usize], tables: &[&[i32]], positions: &[usize], trees: &[DraftTree])
        -> Result<(Vec<Vec<Vec<f32>>>, Vec<usize>)> {
        let (first, stride) = if trees.len() == 1 {
            self.run_draft_tree(slots[0], tables[0], positions[0], &trees[0], false)?;
            (vec![0], 0)
        } else {
            let (first, _, stride) = self.run_draft_trees(slots, tables, positions, trees, false)?;
            (first, stride)
        };
        let scores = first.iter().zip(trees).map(|(&r, tree)| self.row_scores(r, tree.nodes.len())).collect::<Result<_>>()?;
        Ok((scores, first.into_iter().map(|r| r * stride * 4).collect()))
    }

    /// The complete scores of some rows of the last step.
    pub fn row_scores(&mut self, first: usize, n: usize) -> Result<Vec<Vec<f32>>> {
        self.fetch_logits_m16_rows(first, n)?;
        let vocab = self.weights.hparams.vocab_size;
        Ok(self.host_logits_m16_slice()[first * vocab..(first + n) * vocab].chunks(vocab).map(<[f32]>::to_vec).collect())
    }

    /// Move the cache entries of an accepted path together, like a real step does after `score_drafts`.
    pub fn keep_drafts(&mut self, slot: usize, table_at: usize, position: usize, path: &[usize]) -> Result<()> {
        self.compact_kv_slot_path(slot, table_at, position, path)
    }

    /// Check choices of the last step, side by side.
    pub fn check_decisions(&mut self, expected: &[Expected]) -> Result<Vec<CheckedDecision>> {
        for x in expected { self.fetch_logits_m16_rows(x.decision.row, 1)?; }
        let vocab = self.weights.hparams.vocab_size;
        let (rows, listed, tok) = (self.host_logits_m16_slice(), &self.host_top64_ids, &*self.tokenizer);
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).div_ceil(expected.len().max(1));
        std::thread::scope(|s| {
            let running: Vec<_> = expected.iter().map(|x| s.spawn(move || {
                let r = x.decision.row;
                check_decision(x, &rows[r * vocab..(r + 1) * vocab], &listed[r * 64..(r + 1) * 64], tok, threads)
            })).collect();
            running.into_iter().map(|t| t.join().expect("a check panicked")).collect()
        })
    }
}

/// Everything a slot has in the cache, copied to the CPU: its sliding-window rings, and its pages of the other layers.
pub struct CacheCopy {
    rings: PinnedHostBuf,
    pages: PinnedHostBuf,
    ring: usize,
    n_pages: usize,
}

/// Keys and values of some positions as numbers, `[position][layer]`: first the sliding-window layers, then the others.
pub type CacheRows = Vec<Vec<Vec<f32>>>;

/// Bytes per position of the 4-bit codes and of their scales, for one head.
const CODES: usize = 4 * 16;
const SCALES: usize = 4 * 2;

fn fp16(bits: u16) -> f32 {
    let (rest, sign) = (u32::from(bits & 0x7FFF), u32::from(bits & 0x8000) << 16);
    if rest >= 0x7C00 {
        return f32::from_bits(0x7F80_0000 | (rest & 0x3FF) << 13 | sign); // infinite, or not a number
    }
    // Multiplying puts the exponent right, for numbers too small for a leading 1 as well.
    f32::from_bits(rest << 13 | sign) * f32::from_bits(0x7780_0000)
}

impl CacheCopy {
    /// The places of a position in `rings`, two heads each of keys and values for every layer. Each is 256 bytes.
    fn ring_places(&self, position: usize) -> impl Iterator<Item = usize> {
        let (half, ring) = (self.ring * 256, self.ring);
        (0..self.rings.len_bytes() / half).map(move |head| head * half + position % ring * 256)
    }

    /// The places of a position in `pages` and their lengths: codes and scales in turn.
    fn page_places(&self, position: usize) -> impl Iterator<Item = (usize, usize)> {
        let plane = self.n_pages * PAGE_SIZE;
        let one = 2 * plane * (CODES + SCALES); // the keys or the values of one layer
        (0..self.pages.len_bytes() / one).flat_map(move |part| (0..2).flat_map(move |head| {
            let codes = part * one + head * plane * CODES + position * CODES;
            let scales = part * one + 2 * plane * CODES + head * plane * SCALES + position * SCALES;
            [(codes, CODES), (scales, SCALES)]
        }))
    }

    /// Do what `keep_drafts` does on the GPU: the rows `path` after `position` move together.
    pub fn keep(&mut self, position: usize, path: &[usize]) {
        for (to, &from) in path.iter().enumerate() {
            let (to, from) = (position + to, position + from);
            let ring: Vec<_> = self.ring_places(from).zip(self.ring_places(to)).collect();
            let page: Vec<_> = self.page_places(from).zip(self.page_places(to)).collect();
            for (a, b) in ring { self.rings.as_mut_slice().copy_within(a..a + 256, b); }
            for ((a, n), (b, _)) in page { self.pages.as_mut_slice().copy_within(a..a + n, b); }
        }
    }

    /// Whether every single byte is the same.
    pub fn same(&mut self, other: &mut CacheCopy) -> bool {
        !self.rings.as_mut_slice().is_empty() && !self.pages.as_mut_slice().is_empty()
            && self.rings.as_mut_slice() == other.rings.as_mut_slice() && self.pages.as_mut_slice() == other.pages.as_mut_slice()
    }

    pub fn rows(&mut self, positions: std::ops::Range<usize>) -> CacheRows {
        let half = |b: &[u8]| fp16(u16::from_le_bytes([b[0], b[1]]));
        positions.map(|at| {
            let (ring, page): (Vec<_>, Vec<_>) = (self.ring_places(at).collect(), self.page_places(at).collect());
            let rings = self.rings.as_mut_slice();
            // Two heads of keys and two of values make a layer.
            let mut layers: Vec<Vec<f32>> = ring.chunks(4)
                .map(|heads| heads.iter().flat_map(|&p| rings[p..p + 256].chunks(2).map(half)).collect()).collect();
            let pages = self.pages.as_mut_slice();
            layers.extend(page.chunks(8).map(|layer| layer.chunks(2).flat_map(|p| {
                let (codes, scales) = (&pages[p[0].0..][..CODES], &pages[p[1].0..][..SCALES]);
                (0..128).map(|d| {
                    let byte = codes[d / 32 * 16 + d % 16];
                    let code = if d % 32 < 16 { byte & 15 } else { byte >> 4 };
                    (f32::from(code) - 8.0) * half(&scales[d / 32 * 2..])
                }).collect::<Vec<_>>()
            }).collect()));
            layers
        }).collect()
    }
}

#[cfg(test)]
mod cache_copy_tests {
    use super::*;

    #[test]
    fn every_fp16_number_is_read_right() {
        for bits in 0..=u16::MAX {
            let (sign, exp, frac) = (if bits >> 15 == 1 { -1.0 } else { 1.0 }, i32::from(bits >> 10 & 31), f64::from(bits & 1023) / 1024.0);
            let got = f64::from(fp16(bits));
            match (exp, frac) {
                (31, 0.0) => assert_eq!(got, sign * f64::INFINITY),
                (31, _) => assert!(got.is_nan(), "{bits:#x}"),
                (0, _) => assert_eq!(got, sign * frac * 2f64.powi(-14)),
                _ => assert_eq!(got, sign * (1.0 + frac) * 2f64.powi(exp - 15), "{bits:#x}"),
            }
        }
    }

    #[test]
    fn every_place_of_a_position_is_found_once() {
        let copy = |ring: usize, n_pages: usize| CacheCopy { rings: PinnedHostBuf::empty_for_test(), pages: PinnedHostBuf::empty_for_test(), ring, n_pages };
        // The buffers are empty here, so there is nothing to find, and two such copies are never taken for equal.
        let (mut a, mut b) = (copy(2560, 3), copy(2560, 3));
        assert_eq!((a.ring_places(5).count(), a.page_places(5).count()), (0, 0));
        assert!(!a.same(&mut b));
    }
}

impl GlimmerEngine {
    /// Copy what slot `slot` has in the cache. `table` lists its pages.
    pub fn copy_cache(&self, slot: usize, table: &[i32]) -> Result<CacheCopy> {
        ensure!(!self.kv.swa_q8, "only for FP16 rings");
        Ok(CacheCopy {
            rings: self.kv.snapshot_swa_slot(slot, &self.stream)?, pages: self.kv.park_global_pages(table, &self.stream)?,
            ring: self.kv.swa_ring, n_pages: table.len(),
        })
    }

    pub fn put_cache(&self, slot: usize, table: &[i32], copy: &CacheCopy) -> Result<()> {
        ensure!(table.len() == copy.n_pages, "another number of pages");
        self.kv.restore_swa_slot(slot, &copy.rings, &self.stream)?;
        self.kv.restore_global_pages(table, &copy.pages, &self.stream)?;
        self.stream.sync()
    }
}

/// Check one choice against the complete scores of its row. `listed` are the GPU's 64 best tokens.
fn check_decision(x: &Expected, row: &[f32], listed: &[u32], tok: &GlimmerTokenizer, threads: usize) -> Result<CheckedDecision> {
    let (d, guards, params) = (x.decision, x.guards.as_ref(), x.params);
    ensure!(!params.has_penalties(), "choices with penalties can't be checked");
    ensure!(row.iter().all(|v| v.is_finite()), "row {} has a score that is not a finite number", d.row);
    let allowed = allowed_tokens(row.len(), guards, tok, threads);
    let best = ranked(row, 64, |id| allowed[id as usize]);
    let greedy = params.temperature <= 0.0;
    let params = if greedy { SampleParams { temperature: 1.0, top_k: 1, ..params } } else { params };
    let definition = definition(row, &params, |id| allowed[id as usize]);

    let mut problem = None;
    if definition.is_empty() {
        // Nothing is legal. The engine ends the reply, and the guard reports it.
        problem = (d.token != EOT_ID).then(|| "a token although none is allowed".to_string());
    } else if greedy {
        problem = (d.token != definition[0].0).then(|| format!("token {} instead of {}", d.token, definition[0].0));
    } else {
        if d.by_shortlist {
            let ranked = ranked(row, 64, |_| true);
            let at = ranked.iter().zip(listed).position(|(want, got)| want.0 != *got);
            problem = at.map(|at| format!("the GPU lists token {} at rank {at}, not {}", listed[at], ranked[at].0));
        }
        problem = problem.or_else(|| difference(&d.dist, &definition));
        if !definition.iter().any(|x| x.0 == d.token) {
            problem.get_or_insert_with(|| format!("token {} has no probability", d.token));
        }
    }
    let guard = match guards.map(SamplingGuards::limits) {
        None | Some(Limits::Nothing) => "none",
        Some(Limits::Ending) => "must not end",
        Some(Limits::Matched) => "matched",
    };
    Ok(CheckedDecision { guard, definition, best, problem })
}

const CUTOFF_VOCAB: usize = 202_048;
const NEAR_TIE: [f32; 5] = [0.0, -1.490_116_1e-8, -18.021_828, -31.841_602, -47.104];

/// A list of scores where one token more or less hangs on very little: a few leaders, and the same score for
/// everything else. The end tokens have the best scores of all, but a reply that owes JSON can't end yet.
pub(super) struct Cutoff {
    what: &'static str,
    leaders: &'static [f32],
    others: f32,
    temperature: f32,
    top_p: f32,
    min_p: f32,
    /// For a `top_k`, how many tokens remain. Worked out by hand.
    kept: &'static [(usize, usize)],
}

pub(super) const CUTOFFS: [Cutoff; 15] = [
    // The leaders weigh 1 and 0.1054, so the first has 90.46% of the two. The other 202,044 add 0.0084.
    Cutoff { what: "a long tail", leaders: &[0.0, -2.25], others: -17.0, temperature: 1.0, top_p: 0.9, min_p: 0.0,
             kept: &[(0, 2), (20, 1), (64, 1)] },
    // The others weigh 8.5e-17 each. An `f64` that holds 2 can't resolve that, neither one of them nor, one
    // at a time, all of them. But they leave each leader less than half.
    Cutoff { what: "two equal leaders", leaders: &[0.0, 0.0], others: -4.625, temperature: 0.125, top_p: 0.5, min_p: 0.0,
             kept: &[(0, 2), (64, 2), (20, 2), (3, 2), (2, 1), (1, 1)] },
    // Without the others, the first leader has exactly half, and that is enough.
    Cutoff { what: "two equal leaders alone", leaders: &[0.0, 0.0], others: -4.625, temperature: 0.125, top_p: 0.5,
             min_p: 0.01, kept: &[(0, 1), (20, 1), (3, 1)] },
    // The others weigh 4e-44, and in the next list 1e-348, which is less than the smallest `f64`.
    Cutoff { what: "a very light tail", leaders: &[0.0, 0.0], others: -12.5, temperature: 0.125, top_p: 0.5, min_p: 0.0,
             kept: &[(0, 2), (20, 2), (3, 2), (2, 1)] },
    Cutoff { what: "a tail below every f64", leaders: &[0.0, 0.0], others: -100.0, temperature: 0.125, top_p: 0.5,
             min_p: 0.0, kept: &[(0, 2), (20, 2), (3, 2), (2, 1)] },
    // The largest `top_p` below a half leaves room for a tail of 1.19209297e-7. This one is 0.0125% more, and
    // the next one 0.0174% less.
    Cutoff { what: "a tail that just matters", leaders: &[0.0, 0.0], others: -28.1585, temperature: 1.0,
             top_p: 0.5 - f32::EPSILON / 4.0, min_p: 0.0, kept: &[(0, 2), (20, 1), (2, 1)] },
    Cutoff { what: "a tail that just does not", leaders: &[0.0, 0.0], others: -28.1588, temperature: 1.0,
             top_p: 0.5 - f32::EPSILON / 4.0, min_p: 0.0, kept: &[(0, 1), (20, 1), (2, 1)] },
    // Each weighs 4.9e-324, the smallest `f64` there is. Half of that has none.
    Cutoff { what: "a tail of the smallest weights", leaders: &[0.0, 0.0], others: -744.5, temperature: 1.0, top_p: 0.5,
             min_p: 0.0, kept: &[(0, 2), (20, 2), (3, 2), (2, 1)] },
    Cutoff { what: "four equal leaders", leaders: &[0.0; 4], others: -4.625, temperature: 0.125, top_p: 0.75, min_p: 0.0,
             kept: &[(0, 4), (20, 4), (5, 4), (4, 3)] },
    // The others are chosen to weigh 1 - 7.5e-24 together. The rest weighs 4e-44 each, far too little to fill
    // that gap: 202,041 of them make 7.5e-39. Rounding them up would.
    Cutoff { what: "a gap that light tokens do not fill", leaders: &NEAR_TIE, others: -100.0, temperature: 1.0, top_p: 0.5,
             min_p: 0.0, kept: &[(0, 1), (5, 1), (15, 1), (16, 1), (20, 1)] },
    Cutoff { what: "the same gap without them", leaders: &NEAR_TIE, others: -100.0, temperature: 1.0, top_p: 0.5,
             min_p: 1e-30, kept: &[(0, 1), (5, 1), (15, 1), (16, 1), (20, 1)] },
    // Exactly half of 202,046 tokens, of 12 and of 64, and more than half of 13.
    Cutoff { what: "all equal", leaders: &[0.0], others: 0.0, temperature: 1.0, top_p: 0.5, min_p: 0.0,
             kept: &[(0, 101_023), (12, 6), (13, 7), (64, 32)] },
    // The largest `top_p` below 1 leaves out 6e-8. The others weigh 1e-14 each, and in the next list 1.1e-7.
    Cutoff { what: "one certain token", leaders: &[0.0], others: -4.0, temperature: 0.125, top_p: 1.0 - f32::EPSILON / 2.0,
             min_p: 0.0, kept: &[(1, 1), (2, 1), (20, 1), (0, 1)] },
    Cutoff { what: "nearly everything", leaders: &[0.0], others: -2.0, temperature: 0.125, top_p: 1.0 - f32::EPSILON / 2.0,
             min_p: 0.0, kept: &[(1, 1), (2, 2), (20, 20), (0, 202_046)] },
    Cutoff { what: "top-p of zero", leaders: &[0.0, 0.0], others: -1.0, temperature: 1.0, top_p: 0.0, min_p: 0.0,
             kept: &[(0, 1), (20, 1)] },
];

impl Cutoff {
    pub(super) fn row(&self) -> Vec<f32> {
        let mut row = vec![self.others; CUTOFF_VOCAB];
        row[..self.leaders.len()].copy_from_slice(self.leaders);
        (row[EOS_ID as usize], row[EOT_ID as usize]) = (1.0, 0.5);
        row
    }

    /// Compare the engine, from its shortlist and from the complete row, with the definition and with the
    /// number worked out by hand. `ids` and `vals` are the 64 best tokens of `row`.
    pub(super) fn check(&self, row: &[f32], ids: &[u32], vals: &[f32]) -> Result<()> {
        let tok = GlimmerTokenizer::from_test_vocab(&[b"a", b"b", b" to=self"]);
        let mut guards = SamplingGuards { json: Some(JsonChannelGuard::new(false, true)), tool: None };
        for id in [2, MESSAGE_ID] { guards.commit_token(id, &tok); }
        let best = ranked(row, 64, |_| true);
        let same = |(want, (id, val)): (&(u32, f64), (&u32, &f32))| want.0 == *id && want.1 == f64::from(*val);
        ensure!(best.iter().zip(ids.iter().zip(vals)).all(same), "{}: wrong ranking: {ids:?}", self.what);
        for &(top_k, kept) in self.kept {
            let p = SampleParams {
                temperature: self.temperature, top_k, top_p: self.top_p, min_p: self.min_p, ..Default::default()
            };
            let what = format!("{}, top-k {top_k}", self.what);
            let want = definition(row, &p, |id| guards.allows_token(id, &tok));
            ensure!(want.len() == kept, "{what}: the definition keeps {} tokens instead of {kept}", want.len());
            let full = target_dist_guarded(row, &p, &guards, &tok);
            if let Some(problem) = difference(&full, &want) { anyhow::bail!("{what}, complete row: {problem}"); }
            if (1..=62).contains(&top_k) {
                let short = dist_from_top64(ids, vals, &p, Some(&guards), &tok)
                    .with_context(|| format!("{what}: the shortlist has enough legal tokens"))?;
                ensure!(short == full, "{what}: the shortlist gives another distribution");
            }
        }
        Ok(())
    }
}

/// Check the engine's sampler on the [`CUTOFFS`], ranked by the GPU. This needs no model.
pub fn check_cutoffs(stream: &CudaStream) -> Result<usize> {
    let (ids, vals, tmp) = (GpuBuf::alloc(256)?, GpuBuf::alloc(256)?, GpuBuf::alloc(16 * 64 * 8)?);
    for case in &CUTOFFS {
        let logits = GpuBuf::from_f32(&case.row(), stream)?;
        rt_batch_top64(stream, &logits, 1, CUTOFF_VOCAB as i32, VocabOrder::plain(CUTOFF_VOCAB), &ids, &vals, &tmp)?;
        let (mut raw, mut best, mut row) = ([0u8; 256], [0.0f32; 64], vec![0.0f32; CUTOFF_VOCAB]);
        ids.copy_to_host(&mut raw, stream)?;
        vals.copy_to_f32(&mut best, stream)?;
        logits.copy_to_f32(&mut row, stream)?;
        stream.sync()?;
        let listed: Vec<u32> = raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        case.check(&row, &listed, &best)?;
    }
    Ok(CUTOFFS.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The checker itself: it accepts the engine's own choice and notices each way of getting it wrong.
    #[test]
    fn a_wrong_choice_is_noticed() {
        let tok = GlimmerTokenizer::from_test_vocab(&[b"a", b"b", b" to=self"]);
        let mut guards = SamplingGuards { json: Some(JsonChannelGuard::new(false, true)), tool: None };
        for id in [2, MESSAGE_ID] { guards.commit_token(id, &tok); }
        let row = CUTOFFS[0].row(); // both end tokens on top, then token 0 and 1
        let listed: Vec<u32> = ranked(&row, 64, |_| true).iter().map(|x| x.0).collect();
        let p = SampleParams { temperature: 1.0, top_k: 20, top_p: 1.0, ..Default::default() };
        let right = target_dist_guarded(&row, &p, &guards, &tok);
        let check = |token, dist: &[(u32, f32)], params, guards: Option<&SamplingGuards>, listed: &[u32]| {
            let decision = Decision { row: 0, token, dist: dist.to_vec(), by_shortlist: true };
            let x = Expected { decision: &decision, guards: guards.cloned(), params };
            check_decision(&x, &row, listed, &tok, 2).unwrap().problem
        };
        let g = Some(&guards);
        assert_eq!(check(0, &right, p, g, &listed), None);
        assert_eq!(check(19, &right, p, g, &listed), None);
        assert!(check(20, &right, p, g, &listed).unwrap().contains("no probability"));
        assert!(check(0, &right, p, None, &listed).is_some(), "drawn with a guard that should not be there");
        assert!(check(0, &right[..19], p, g, &listed).unwrap().contains("19 tokens instead of 20"));
        assert!(check(0, &right, SampleParams { temperature: 1.01, ..p }, g, &listed).is_some(), "another temperature");
        let mut swapped = listed.clone();
        swapped.swap(40, 41);
        assert!(check(0, &right, p, g, &swapped).unwrap().contains("rank 40"));
        let greedy = SampleParams { temperature: 0.0, ..p };
        assert_eq!(check(0, &[], greedy, g, &listed), None);
        assert!(check(1, &[], greedy, g, &listed).is_some());
        assert!(check(EOS_ID, &[], greedy, g, &listed).is_some());
        assert_eq!(check(EOS_ID, &[], greedy, None, &listed), None);
    }
}
