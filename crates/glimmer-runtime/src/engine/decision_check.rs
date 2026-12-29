//! Checks what the engine draws its tokens from, on the scores of the real model.
//!
//! The engine takes shortcuts: the GPU's 64 best tokens instead of all 202,048 scores, and guards that look
//! at a few tokens only. With [`GlimmerEngine::trace_decisions`] it notes every choice, and
//! [`GlimmerEngine::check_decisions`] works each one out again from the complete row, by the definition.

use super::{GlimmerEngine, Limits, SampleParams, SamplingGuards};
use anyhow::{ensure, Result};
use glimmer_core::tokenizer::{GlimmerTokenizer, EOT_ID};
use std::sync::Arc;

/// One token chosen from row `row` of `logits_m16`.
pub(super) struct Decision {
    pub row: usize,
    pub token: u32,
    /// What it was drawn from. Empty if the best token was taken.
    pub dist: Vec<(u32, f32)>,
    pub by_shortlist: bool,
    /// The guards before this token.
    pub guards: Option<SamplingGuards>,
    pub params: SampleParams,
}

pub struct CheckedDecision {
    /// Row in the packed batch.
    pub row: usize,
    pub token: u32,
    /// How much the guards ruled out here.
    pub guard: &'static str,
    /// The GPU's best tokens decided it, without the complete scores.
    pub by_shortlist: bool,
    /// What the token has to be drawn from, the most likely one first.
    pub definition: Vec<(u32, f64)>,
    /// How the engine's own distribution or choice differs from that.
    pub problem: Option<String>,
}

/// The definition of constrained sampling, written without the engine's shortcuts: tokens that aren't
/// allowed do not exist, and only then come top-k, min-p and top-p. The most likely token comes first.
pub(super) fn definition(row: &[f32], p: &SampleParams, allowed: impl Fn(u32) -> bool) -> Vec<(u32, f64)> {
    let mut all: Vec<(u32, f64)> =
        (0u32..).zip(row).filter(|(id, _)| allowed(*id)).map(|(id, &v)| (id, f64::from(v))).collect();
    // The rule of the ranking kernels: equal numbers, also -0 and +0, go by ID.
    let by_rank = |a: &(u32, f64), b: &(u32, f64)| {
        b.1.partial_cmp(&a.1).expect("a score is not a number").then(a.0.cmp(&b.0))
    };
    if (1..all.len()).contains(&p.top_k) {
        all.select_nth_unstable_by(p.top_k - 1, by_rank);
        all.truncate(p.top_k);
    }
    all.sort_unstable_by(by_rank);
    let Some(&(_, best)) = all.first() else { return all };
    let normalize = |d: &mut Vec<(u32, f64)>| {
        let sum: f64 = d.iter().map(|x| x.1).sum();
        d.iter_mut().for_each(|x| x.1 /= sum);
    };
    all.iter_mut().for_each(|x| x.1 = ((x.1 - best) / f64::from(p.temperature)).exp());
    normalize(&mut all);
    let least = all[0].1 * f64::from(p.min_p);
    all.retain(|x| x.1 >= least);
    normalize(&mut all);
    let mut before = 0.0;
    all.retain(|x| {
        let keep = p.top_p >= 1.0 || before < f64::from(p.top_p);
        before += x.1;
        keep
    });
    normalize(&mut all);
    all
}

/// Ask the guards about every token of the vocabulary, one by one.
fn allowed_tokens(vocab: usize, guards: Option<&SamplingGuards>, tok: &GlimmerTokenizer) -> Vec<bool> {
    let mut allowed = vec![true; vocab];
    let Some(guards) = guards else { return allowed };
    let size = vocab.div_ceil(std::thread::available_parallelism().map_or(4, |n| n.get()));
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
    // Both are sorted, so equal sets are equal lists. An `f32` holds 7 digits.
    let at = got.iter().zip(want).position(|(g, w)| g.0 != w.0 || (f64::from(g.1) - w.1).abs() > 1e-6 * w.1 + 1e-12)?;
    Some(format!("place {at}: token {} with {} instead of {} with {}", got[at].0, got[at].1, want[at].0, want[at].1))
}

impl GlimmerEngine {
    /// Note every choice from now on, or stop doing so. Not for requests with penalties or a logit bias.
    pub fn trace_decisions(&mut self, on: bool) {
        self.trace = on.then(Vec::new);
    }

    pub(super) fn note(
        &mut self,
        row: usize,
        token: u32,
        dist: Vec<(u32, f32)>,
        by_shortlist: bool,
        guards: Option<&SamplingGuards>,
        params: &SampleParams,
    ) {
        if let Some(trace) = &mut self.trace {
            trace.push(Decision { row, token, dist, by_shortlist, guards: guards.cloned(), params: *params });
        }
    }

    /// Check the choices noted since the last call, in the order they were made. Call this right after the
    /// step that made them, while its scores are still on the GPU.
    pub fn check_decisions(&mut self) -> Result<Vec<CheckedDecision>> {
        let noted = self.trace.as_mut().map(std::mem::take).unwrap_or_default();
        noted.into_iter().map(|d| self.check_decision(d)).collect()
    }

    fn check_decision(&mut self, d: Decision) -> Result<CheckedDecision> {
        ensure!(!d.params.has_penalties(), "choices with penalties can't be checked");
        self.fetch_logits_m16_rows(d.row, 1)?;
        let vocab = self.weights.hparams.vocab_size;
        let tok = Arc::clone(&self.tokenizer);
        let row = &self.host_logits_m16_slice()[d.row * vocab..(d.row + 1) * vocab];
        let allowed = allowed_tokens(vocab, d.guards.as_ref(), &tok);
        let greedy = d.params.temperature <= 0.0;
        let params = if greedy { SampleParams { temperature: 1.0, top_k: 1, ..d.params } } else { d.params };
        let definition = definition(row, &params, |id| allowed[id as usize]);

        let mut problem = None;
        if definition.is_empty() {
            // Nothing is legal. The engine ends the reply, and the guard reports it.
            problem = (d.token != EOT_ID).then(|| "a token although none is allowed".to_string());
        } else if greedy {
            problem = (d.token != definition[0].0).then(|| format!("token {} instead of {}", d.token, definition[0].0));
        } else {
            if d.by_shortlist {
                let any = SampleParams { temperature: 1.0, top_k: 64, top_p: 1.0, min_p: 0.0, ..d.params };
                let ranked = self::definition(row, &any, |_| true);
                let listed = &self.host_top64_ids[d.row * 64..(d.row + 1) * 64];
                let at = ranked.iter().zip(listed).position(|(want, got)| want.0 != *got);
                problem = at.map(|at| format!("the GPU lists token {} at rank {at}, not {}", listed[at], ranked[at].0));
            }
            problem = problem.or_else(|| difference(&d.dist, &definition));
            if !definition.iter().any(|x| x.0 == d.token) {
                problem.get_or_insert_with(|| format!("token {} has no probability", d.token));
            }
        }
        let guard = match d.guards.as_ref().map(SamplingGuards::limits) {
            None | Some(Limits::Nothing) => "none",
            Some(Limits::Ending) => "must not end",
            Some(Limits::Matched) => "matched",
        };
        Ok(CheckedDecision { row: d.row, token: d.token, guard, by_shortlist: d.by_shortlist, definition, problem })
    }
}
