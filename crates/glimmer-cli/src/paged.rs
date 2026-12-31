//! GPU-only integration and throughput runner using the production paged runtime.
//! Compares token IDs before parsing. No network, server, or on-disk slots involved.
use super::{decisions::{parting, Scored}, first_difference, user_message, Args};
use anyhow::{ensure, Context, Result};
use glimmer_core::tokenizer::{EOS_ID, EOT_ID};
use glimmer_runtime::{init_rng_state, zero_entropy, CacheCopy, Expected, GlimmerEngine, PagedKvPool, SampleParams, MAX_DFLASH_SLOTS, PAGE_SIZE};
use std::collections::HashMap;
use std::time::Instant;

struct Row {
    history: Vec<u32>,
    table: Vec<i32>,
    output: Vec<u32>,
    /// The best scores for each token, if they were asked for.
    best: Vec<Vec<(u32, f64)>>,
    params: SampleParams,
    rng: u64,
}

impl Row {
    fn live(&self) -> bool {
        self.output.len() < self.params.max_tokens
            && !matches!(self.output.last(), Some(&EOS_ID) | Some(&EOT_ID))
    }

    // The last visible token is still waiting to be fed to the target.
    fn emit(&mut self, tokens: Vec<u32>) {
        for id in tokens {
            if !self.live() { break; }
            self.history.push(*self.output.last().unwrap());
            self.output.push(id);
        }
    }
}

fn prompts(e: &GlimmerEngine, args: &Args, b: usize, len: usize) -> Result<Vec<Vec<u32>>> {
    let source = e.tokenizer.encode_plain("fn step(x: usize) -> usize { x.wrapping_mul(3) + 1 }\n")?;
    let instruction = args.chat.as_deref().unwrap_or("Write a Rust function to merge two sorted arrays. Include unit tests.");
    let mut prompts = Vec::new();
    for i in 0..b {
        let text = if b == 1 { instruction.to_string() } else { format!("Task {i}. {instruction}") };
        let (tokens, _) = e.tokenizer.encode_glimmer_chat_prompt(
            &[user_message(&text)], None, Some(&args.reasoning_effort), None, false,
        )?;
        ensure!(len <= e.kv.max_ctx, "prompt exceeds context");
        let mut prefix: Vec<u32> = source.iter().copied().cycle().take(len.saturating_sub(tokens.len())).collect();
        prefix.extend_from_slice(&tokens[tokens.len().saturating_sub(if len == 0 { tokens.len() } else { len })..]);
        ensure!(!prefix.is_empty() && args.max_tokens <= e.kv.max_ctx.saturating_sub(prefix.len()),
                "insufficient context for prompt and output");
        prompts.push(prefix);
    }
    Ok(prompts)
}

pub(super) fn prefill(e: &mut GlimmerEngine, slot: usize, table: &[i32], prompt: &[u32], start: usize,
           logits: bool, taps: bool) -> Result<()> {
    read_in_pieces(e, slot, table, prompt, start, prompt.len(), logits, taps).map(|_| ())
}

/// The same, with the end of a piece at `stop`, wherever that is. Returns the lengths of the pieces.
#[allow(clippy::too_many_arguments)]
fn read_in_pieces(e: &mut GlimmerEngine, slot: usize, table: &[i32], prompt: &[u32], start: usize, stop: usize,
                  logits: bool, taps: bool) -> Result<Vec<usize>> {
    if taps { e.dflash.as_mut().context("DFlash is missing")?.reset_slot(slot, start, &e.stream)?; }
    let pieces = pieces(start, stop, prompt.len(), e.opts.ubatch);
    let mut pos = start;
    for &n in &pieces {
        let last = pos + n == prompt.len();
        e.prefill_chunk_paged(slot, table, pos, &prompt[pos..pos + n], None, logits && last, taps,
                              if taps { slot } else { 0 }, false, false)?;
        pos += n;
    }
    Ok(pieces)
}

fn pieces(start: usize, stop: usize, end: usize, most: usize) -> Vec<usize> {
    let stop = stop.clamp(start, end);
    let up_to = |from: usize, to: usize| (from..to).step_by(most).map(move |at| most.min(to - at));
    up_to(start, stop).chain(up_to(stop, end)).collect()
}

struct Run {
    outputs: Vec<Scored>,
    prefix: usize,
    prefill_ms: f64,
    decode_ms: f64,
    steps: usize,
    verify_ms: f64,
    verify_rows: usize,
    /// How long the pieces were in which each prompt was read. What a shared beginning took comes first.
    pieces: Vec<Vec<usize>>,
    /// The cache right after reading, of the replies that were asked for.
    caches: Vec<CacheCopy>,
}

/// How to write the replies.
#[derive(Clone, Copy, PartialEq)]
enum Mode {
    /// One token at a time, without CUDA graphs and with a private copy of every short prompt.
    Plain,
    /// The same, but prompts share their beginning as in production.
    PlainShared,
    /// Nothing is shared or restored, but the prompt is read in the pieces that sharing leads to.
    PlainPieces,
    /// As in production: drafts, graphs, shared prompts.
    Production,
    /// The same without the drafts.
    NoDrafts,
    /// As in production, through the kernels that check drafts, but nothing is drafted. If drafting is exact, this
    /// gives the same replies. What is left is how the plain kernels round.
    SamePass,
}

/// With `scores`, also check every choice and keep the best scores behind it. That takes longer.
fn execute(e: &mut GlimmerEngine, args: &Args, prompts: &[Vec<u32>], sample: SampleParams,
           mode: Mode, scores: bool, caches_of: &[usize]) -> Result<Run> {
    e.trace_decisions(scores);
    let b = prompts.len();
    let reference = matches!(mode, Mode::Plain | Mode::PlainShared | Mode::PlainPieces);
    let taps = !reference && !args.no_dflash && b <= MAX_DFLASH_SLOTS;
    let draft = taps && matches!(mode, Mode::Production | Mode::SamePass);
    e.draft_nothing = mode == Mode::SamePass;
    e.opts.use_cuda_graphs = !reference && !args.no_cuda_graph;
    e.set_decode_experiments(!reference);
    let mut pool = PagedKvPool::new(e.kv.max_ctx, b);
    let start = Instant::now();
    // Leave a private suffix, including the last page. The long cases exercise
    // page table strides and the short continuation prefill kernels.
    let common = prompts.iter().map(|p| p.iter().zip(&prompts[0]).take_while(|(a,b)| a == b).count()).min().unwrap();
    let max_prefix = common.min(prompts.iter().map(Vec::len).min().unwrap() - 1);
    let prefix = args.paged_prefix_tokens.unwrap_or(max_prefix / PAGE_SIZE * PAGE_SIZE);
    ensure!(prefix <= max_prefix && prefix % PAGE_SIZE == 0,
        "cached prefix must be page aligned, common to all prompts and leave a private suffix");
    let sharing = |mode| if args.paged_prefix_tokens.is_some() {
        prefix > 0
    } else {
        prefix >= 128 && (mode != Mode::Plain || prefix >= 8192)
    };
    let share = sharing(mode) && mode != Mode::PlainPieces;
    let stop = if sharing(mode) { prefix } else { 0 };
    let (mut all_pieces, mut shared_pieces) = (Vec::new(), Vec::new());
    if share {
        let table = pool.alloc_pages(prefix / PAGE_SIZE)?;
        shared_pieces = read_in_pieces(e, 0, &table, &prompts[0][..prefix], 0, prefix, false, false)?;
        let snap = e.kv.snapshot_swa_slot(0, &e.stream)?;
        pool.register_prefix_with_swa(&prompts[0][..prefix], &table, snap);
        pool.release_pages(&table);
    }
    let empty = HashMap::new();
    let mut rows = Vec::new();
    for (i, prompt) in prompts.iter().enumerate() {
        let (offset, mut table) = if share {
            let (pos, pages, key, _) = pool.match_and_pin_prefix(prompt, e.kv.swa_ring, 2048)
                .context("expected the registered prefix")?;
            ensure!(pos == prefix, "unexpected cached prefix");
            e.kv.restore_swa_slot(i, pool.get_swa_snapshot(&key).unwrap(), &e.stream)?;
            (pos, pages)
        } else { (0, Vec::new()) };
        pool.ensure_pages(&mut table, prompt.len())?;
        all_pieces.push([shared_pieces.clone(), read_in_pieces(e, i, &table, prompt, offset, stop, true, taps)?].concat());
        let params = SampleParams {
            seed: sample.seed.wrapping_add(i as u64),
            // Unequal lengths force re-packing and switching back to the solo path.
            max_tokens: if args.paged_parity && i == 1 { sample.max_tokens.div_ceil(2) } else { sample.max_tokens },
            ..sample
        };
        let mut rng = init_rng_state(params.seed);
        let (first, _) = e.sample_from_prefill_logits(&params, &mut rng, &empty, None, None)?;
        // The scores that the first token was chosen from are gone after the next prompt.
        let best = if scores { best_scores(e.last_scores()?) } else { Vec::new() };
        rows.push(Row { history: prompt.clone(), table, output: vec![first], best: vec![best], params, rng });
    }
    let caches = caches_of.iter().map(|&i| e.copy_cache(i, &rows[i].table)).collect::<Result<Vec<_>>>()?;
    e.stream.sync()?;
    let prefill_ms = start.elapsed().as_secs_f64() * 1000.0;
    let start = Instant::now();
    let (mut steps, mut verify_ms, mut verify_rows) = (0, 0.0, 0);
    loop {
        let mut slots: Vec<usize> = (0..b).filter(|&i| rows[i].live()).collect();
        if slots.is_empty() { break; }
        if args.paged_parity && !reference && steps % 2 == 1 { slots.reverse(); }
        steps += 1;
        let n = slots.len();
        let mut offers = Vec::new();
        for &i in &slots {
            let row = &mut rows[i];
            let room = row.params.max_tokens - row.output.len();
            let offer = if draft { (room - 1).min(15) } else { 0 };
            offers.push(offer);
            pool.ensure_pages(&mut row.table, row.history.len() + 1 + offer)?;
            row.params.ze_position = sample.after(row.output.len()).ze_position;
        }
        let tables: Vec<_> = slots.iter().map(|&i| rows[i].table.as_slice()).collect();
        let positions: Vec<_> = slots.iter().map(|&i| rows[i].history.len()).collect();
        let inputs: Vec<_> = slots.iter().map(|&i| *rows[i].output.last().unwrap()).collect();
        let params: Vec<_> = slots.iter().map(|&i| rows[i].params).collect();
        let mut rng: Vec<_> = slots.iter().map(|&i| rows[i].rng).collect();
        let counts = vec![&empty; n];
        let outputs: Vec<Vec<u32>> = if draft {
            let outcomes = if n == 1 {
                let i = slots[0];
                vec![e.dflash_step_paged(i, i, tables[0], positions[0], inputs[0], offers[0],
                    &rows[i].history, &params[0], &mut rng[0], &empty, None, None, false)?]
            } else {
                e.dflash_batched_step_paged(&slots, &slots, &tables, &positions, &inputs, &offers,
                    &params, &mut rng, &counts, &vec![None; n], &vec![None; n], false)?
            };
            outcomes.into_iter().map(|o| {
                verify_ms += o.verify_ms;
                verify_rows += o.n_written_kv;
                o.emitted_tokens
            }).collect()
        } else {
            let ints = |v: &[usize]| v.iter().map(|&x| x as i32).collect::<Vec<_>>();
            e.decode_batched_paged(&ints(&slots), &ints(&positions), &tables, &inputs, &params,
                &mut rng, &counts, &vec![None; n], &vec![None; n], false, None)?
                .into_iter().map(|(id, _)| vec![id]).collect()
        };
        if scores {
            let trace = e.take_trace();
            let tokens = slots.iter().zip(&outputs).zip(&params)
                .flat_map(|((&i, output), p)| output.iter().enumerate().map(move |(depth, &token)| (i, token, p.after(depth))));
            let (mut expected, mut places) = (Vec::new(), Vec::new());
            for ((i, token, params), decision) in tokens.zip(&trace.decisions) {
                ensure!(decision.token == token, "the recorded choices are out of order");
                expected.push(Expected { decision, guards: None, params });
                places.push(i);
            }
            ensure!(expected.len() == outputs.iter().map(Vec::len).sum::<usize>(), "a token without a recorded choice");
            for (i, c) in places.into_iter().zip(e.check_decisions(&expected)?) {
                if let Some(problem) = c.problem { anyhow::bail!("slot {i}, output {}: {problem}", rows[i].best.len()); }
                rows[i].best.push(c.best);
            }
        }
        for ((i, state), output) in slots.into_iter().zip(rng).zip(outputs) {
            ensure!(!output.is_empty(), "empty decode step");
            rows[i].rng = state;
            rows[i].emit(output);
        }
    }
    e.stream.sync()?;
    let decode_ms = start.elapsed().as_secs_f64() * 1000.0;
    e.trace_decisions(false);
    e.draft_nothing = false;
    Ok(Run { outputs: rows.into_iter().map(|r| Scored { tokens: r.output, best: r.best }).collect(),
        prefix: if share { prefix } else { 0 }, prefill_ms, decode_ms, steps, verify_ms, verify_rows, pieces: all_pieces, caches })
}

/// The 64 best scores of a row, best first.
fn best_scores(row: &[f32]) -> Vec<(u32, f64)> {
    let mut ids: Vec<u32> = (0..row.len() as u32).collect();
    let order = |&a: &u32, &b: &u32| row[b as usize].total_cmp(&row[a as usize]).then(a.cmp(&b));
    if ids.len() > 64 {
        ids.select_nth_unstable_by(64, order);
        ids.truncate(64);
    }
    ids.sort_unstable_by(order);
    ids.into_iter().map(|id| (id, f64::from(row[id as usize]))).collect()
}

/// Where two caches part after reading the same prompt: the first position, its first layer, how far that one is
/// off, and how many of the positions differ. Only positions that the rings still hold are compared.
struct Apart { position: usize, layer: usize, gap: f64, positions: usize, of: usize }

fn caches_apart(a: &mut CacheCopy, b: &mut CacheCopy, len: usize) -> Option<Apart> {
    let from = len.saturating_sub(2048);
    let mut found: Option<Apart> = None;
    for at in from..len {
        let (x, y) = (a.rows(at..at + 1).remove(0), b.rows(at..at + 1).remove(0));
        // The rows list the sliding-window layers first, and every fourth layer is of the other kind.
        let sliding = x.len() * 3 / 4;
        let layer = |k: usize| if k < sliding { k + k / 3 } else { (k - sliding) * 4 + 3 };
        let differs = |k: &usize| x[*k].iter().zip(&y[*k]).any(|(p, q)| p.to_bits() != q.to_bits());
        let Some(k) = (0..x.len()).filter(differs).min_by_key(|&k| layer(k)) else { continue };
        if let Some(f) = &mut found { f.positions += 1; continue; }
        let sum = |f: &dyn Fn(f64, f64) -> f64| x[k].iter().zip(&y[k]).map(|(&p, &q)| f(f64::from(p), f64::from(q))).sum::<f64>();
        let gap = (sum(&|p, q| (p - q).powi(2)) / sum(&|p, _| p * p)).sqrt();
        found = Some(Apart { position: at, layer: layer(k), gap, positions: 1, of: len - from });
    }
    found
}

/// The length of the piece that `position` was read in.
fn piece_of(pieces: &[usize], position: usize) -> Option<usize> {
    let mut end = 0;
    pieces.iter().copied().find(|n| { end += n; position < end })
}

/// What makes a reply differ from the plain one. `None` for a run that wasn't needed.
struct Tried<'a> { plain: &'a Scored, candidate: &'a Scored, undrafted: &'a Scored, pieces: Option<&'a Scored>, shared: Option<&'a Scored> }

impl Tried<'_> {
    /// Each run has one thing more in common with the candidate than the one before.
    fn cause(&self) -> &'static str {
        let same = |a: &Scored, b: &Scored| a.tokens == b.tokens;
        if let (Some(p), Some(s)) = (self.pieces, self.shared) {
            if !same(p, s) { return "restoring the shared beginning"; }
            if same(p, self.candidate) && !same(p, self.plain) { return "the pieces in which the prompt is read"; }
        }
        let read_alike = self.shared.unwrap_or(self.plain);
        match (same(self.undrafted, read_alike), same(self.undrafted, self.candidate)) {
            (true, false) if same(read_alike, self.plain) => "drafts",
            (true, false) => "the pieces in which the prompt is read, and drafts",
            (false, true) => "graphs, or how the replies are packed",
            _ => "more than one thing",
        }
    }
}

/// Which of the two compared replies another run wrote as well.
fn same_as(plain: &Scored, candidate: &Scored, other: &Scored) -> &'static str {
    match (other.tokens == plain.tokens, other.tokens == candidate.tokens) {
        (true, true) => "the same reply as both",
        (true, false) => "the same reply as plain",
        (false, true) => "the same reply as the candidate",
        (false, false) => "a third reply",
    }
}

/// The leads for a difference at token `at`, from the runs that were repeated to get scores. Each side is the
/// first run and its repetition. They have to have written the same up to there, or the scores belong to other text.
fn leads_at(at: usize, plain: [&Scored; 2], candidate: [&Scored; 2]) -> std::result::Result<[f64; 2], &'static str> {
    let same = |[first, again]: [&Scored; 2]| first_difference(&first.tokens, &again.tokens).is_none_or(|n| n > at);
    if !same(plain) || !same(candidate) { return Err("a run did not repeat its reply"); }
    leads(plain[1], candidate[1]).ok_or("a reply ends here, or a token is not among the best")
}

/// The leads where two greedy replies part: how far each run had its own token ahead of the other's.
fn leads(plain: &Scored, candidate: &Scored) -> Option<[f64; 2]> {
    let at = first_difference(&plain.tokens, &candidate.tokens)?;
    let (p, c) = (*plain.tokens.get(at)?, *candidate.tokens.get(at)?);
    Some([plain.lead(at, c)?, candidate.lead(at, p)?])
}

/// What the parity check has compared, and what was different.
#[derive(Default)]
struct Parity {
    cases: usize,
    replies: usize,
    different: usize,
    /// The cases with a difference, and in how many of their replies.
    failed: Vec<String>,
    /// The largest lead of a greedy token that the other run did not choose, and where.
    clearest: Option<(f64, String)>,
    /// Replies that came out differently when the same run was repeated to get its scores.
    changed: usize,
    /// What made replies differ, and how often.
    causes: std::collections::BTreeMap<&'static str, usize>,
    /// Replies that differ from the same kernels without drafts.
    drafts_changed: usize,
    /// Replies that were not the same after restoring a beginning as after reading it in the same pieces.
    restored_differently: usize,
    /// Replies where plain and candidate agree, but the candidate without drafts does not (`--paged-controls`).
    control_only: usize,
}

impl Parity {
    /// Compares one case. After a difference it runs again with all scores, and with one thing changed at a time.
    fn case(&mut self, e: &mut GlimmerEngine, args: &Args, prompts: &[Vec<u32>], sample: SampleParams) -> Result<()> {
        let mut run = |mode, scores, caches: &[usize]| execute(e, args, prompts, sample, mode, scores, caches);
        let name = format!("B={} prompt={} T={}", prompts.len(), prompts[0].len(), sample.temperature);
        let (plain, test) = (run(Mode::Plain, false, &[])?, run(Mode::Production, false, &[])?);
        ensure!(prompts.len() > MAX_DFLASH_SLOTS || test.verify_rows > 0, "all rows stopped before verification");
        let apart = differences(&plain.outputs, &test.outputs)?;
        self.note(&name, prompts.len(), apart.len());
        let graphs = if args.no_cuda_graph { "without graphs" } else { "with graphs" };
        if args.paged_controls {
            let undrafted = run(Mode::NoDrafts, false, &[])?.outputs;
            for (i, at) in differences(&plain.outputs, &undrafted)? {
                if apart.iter().any(|a| a.0 == i) { continue; }
                println!("CONTROL {name} slot={i}: only the candidate without drafts ({graphs}) differs, from token {at}");
                self.control_only += 1;
            }
        }
        if apart.is_empty() {
            println!("PASS {name} prefix={} verification_rows={} steps={}", test.prefix, test.verify_rows, test.steps);
            return Ok(());
        }
        println!("DIFFERENT {name}: {} of {} replies. Shared beginning: plain {}, candidate {} tokens, {graphs}",
            apart.len(), prompts.len(), plain.prefix, test.prefix);
        // The choices are checked on the way.
        let slots: Vec<usize> = apart.iter().map(|a| a.0).collect();
        let (mut plain_again, mut test_again) = (run(Mode::Plain, true, &slots)?, run(Mode::Production, true, &slots)?);
        let (scored, again) = (std::mem::take(&mut plain_again.outputs), std::mem::take(&mut test_again.outputs));
        for (run, first, second) in [("plain", &plain.outputs, &scored), ("candidate", &test.outputs, &again)] {
            for (i, at) in differences(first, second)? {
                println!("  slot={i}: {run} wrote something else from token {at} when it ran again");
                self.changed += 1;
            }
        }
        let undrafted = run(Mode::NoDrafts, true, &[])?.outputs;
        // Only if drafts were checked at all.
        let same_pass = if test.verify_rows > 0 { Some(run(Mode::SamePass, true, &[])?.outputs) } else { None };
        let (mut shared, mut pieced) = (None, None);
        if plain.prefix != test.prefix {
            shared = Some(run(Mode::PlainShared, true, &slots)?);
            pieced = Some(run(Mode::PlainPieces, true, &slots)?);
        }
        if let (Some(s), Some(p)) = (&shared, &pieced) {
            ensure!(s.prefix == test.prefix && p.prefix == 0 && s.pieces == test.pieces && p.pieces == test.pieces, "a control was read in another way");
        }
        for (k, (i, at)) in apart.into_iter().enumerate() {
            let (p, c) = (&scored[i], &again[i]);
            println!("  slot={i} token={at} plain={:?} candidate={:?}", plain.outputs[i].tokens.get(at), test.outputs[i].tokens.get(at));
            println!("    Once more: {}", parting(p, c, ["plain", "candidate"], Some(("Candidate without drafts", &undrafted[i])))
                .as_deref().unwrap_or("no difference"));
            if sample.temperature == 0.0 {
                match leads_at(at, [&plain.outputs[i], p], [&test.outputs[i], c]) {
                    Ok(found) => {
                        println!("    Leads: plain {:.3}, candidate {:.3}", found[0], found[1]);
                        self.lead(found, &format!("{name} slot={i}"));
                    }
                    Err(why) => println!("    Leads: unavailable, {why}"),
                }
            }
            println!("    Candidate without drafts: {}", same_as(p, c, &undrafted[i]));
            if let Some(same) = &same_pass {
                println!("    Nothing drafted, but through the kernels that check drafts: {}", same_as(p, c, &same[i]));
                if same[i].tokens != c.tokens { self.drafts_changed += 1; }
            }
            if let (Some(s), Some(w)) = (&mut shared, &mut pieced) {
                println!("    Plain with the same shared beginning: {}", same_as(p, c, &s.outputs[i]));
                println!("    Plain, nothing shared, but read in the same pieces: {}", same_as(p, c, &w.outputs[i]));
                let exact = w.outputs[i] == s.outputs[i] && caches_apart(&mut w.caches[k], &mut s.caches[k], prompts[i].len()).is_none();
                println!("    Restoring the beginning instead of reading it: {}", if exact { "the same cache, scores and reply, to the last bit" } else { "NOT THE SAME" });
                if !exact { self.restored_differently += 1; }
            }
            let (was, now) = (&plain_again.pieces[i], &test_again.pieces[i]);
            println!("    Read in pieces of {was:?}, candidate {now:?}. {}", match caches_apart(&mut plain_again.caches[k], &mut test_again.caches[k], prompts[i].len()) {
                None => "The caches are the same after that".to_string(),
                Some(d) => format!("The caches part at position {}, which was in a piece of {} and of {} tokens, from layer {} on, by {:.1e} of its size. {} of the last {} positions differ",
                    d.position, piece_of(was, d.position).unwrap_or(0), piece_of(now, d.position).unwrap_or(0), d.layer, d.gap, d.positions, d.of),
            });
            let cause = Tried { plain: p, candidate: c, undrafted: &undrafted[i], pieces: pieced.as_ref().map(|r| &r.outputs[i]), shared: shared.as_ref().map(|r| &r.outputs[i]) }.cause();
            println!("    Cause: {cause}");
            *self.causes.entry(cause).or_default() += 1;
            if args.paged_controls {
                let score = |r: &Scored, id: Option<&u32>| id.and_then(|id| r.best.get(at)?.iter().find(|x| x.0 == *id)).map(|x| x.1);
                let tokens = [p.tokens.get(at), c.tokens.get(at)];
                println!("SPLIT {}", serde_json::json!({
                    "case": name, "slot": i, "output": at, "position": prompts[i].len() + at, "tokens": tokens,
                    "plain_scores": tokens.map(|t| score(p, t)), "candidate_scores": tokens.map(|t| score(c, t)),
                    "pieces": was, "candidate_pieces": now, "shared_prefix": test.prefix, "graphs": !args.no_cuda_graph, "verification_rows": test.verify_rows,
                    "cause": cause, "plain_reply": p.tokens, "candidate_reply": c.tokens,
                }));
            }
        }
        Ok(())
    }

    fn note(&mut self, name: &str, replies: usize, different: usize) {
        self.cases += 1;
        self.replies += replies;
        self.different += different;
        if different > 0 { self.failed.push(format!("{name} ({different} of {replies})")); }
    }

    fn lead(&mut self, found: [f64; 2], place: &str) {
        let lead = found[0].max(found[1]);
        if self.clearest.as_ref().is_none_or(|c| lead > c.0) { self.clearest = Some((lead, place.into())); }
    }

    fn finish(&self) -> Result<()> {
        println!("{} of {} cases and {} of {} replies differ", self.failed.len(), self.cases, self.different, self.replies);
        if let Some((lead, place)) = &self.clearest { println!("The clearest greedy difference has a lead of {lead:.3}: {place}"); }
        for (cause, n) in &self.causes { println!("  {n} because of {cause}"); }
        if self.different > 0 { println!("  {} because of the drafts themselves: the others are the same if nothing is drafted in the same kernels", self.drafts_changed); }
        ensure!(self.restored_differently == 0, "restoring a shared beginning changed {} replies or their caches", self.restored_differently);
        if self.changed > 0 { println!("{} replies changed when the same run was repeated", self.changed); }
        if self.control_only > 0 { println!("{} more replies differ only without drafts", self.control_only); }
        ensure!(self.failed.is_empty(), "paged parity failed in {} of {} cases: {}", self.failed.len(), self.cases, self.failed.join(", "));
        Ok(())
    }
}

/// Every reply that differs, and its first different token.
fn differences(plain: &[Scored], candidate: &[Scored]) -> Result<Vec<(usize, usize)>> {
    ensure!(plain.len() == candidate.len(), "{} replies against {}", plain.len(), candidate.len());
    Ok(plain.iter().zip(candidate).enumerate()
        .filter_map(|(i, (a, c))| Some((i, first_difference(&a.tokens, &c.tokens)?))).collect())
}

pub(super) fn run(e: &mut GlimmerEngine, args: &Args) -> Result<()> {
    ensure!(args.paged_batch <= 16, "batch must be 1 to 16");
    ensure!(args.max_tokens >= 2 && args.repeats >= 1, "set max-tokens >= 2 and repeats >= 1");
    ensure!(args.temperature.is_finite() && args.temperature >= 0.0 && args.top_p > 0.0 && args.top_p <= 1.0,
            "invalid temperature or top-p");
    let ze = zero_entropy::enabled();
    let batches = match args.paged_batch {
        0 if args.paged_parity => vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 16],
        n => vec![n.max(1)],
    };
    // Every case runs, also after a difference.
    let mut parity = Parity::default();
    for b in batches {
        let lengths = if args.paged_prompt_tokens > 0 || !args.paged_parity {
            vec![args.paged_prompt_tokens]
        } else {
            match b {
                1 => vec![63, 64, 65, 2047, 2048, 2049, 2559, 2560, 2561],
                16 => vec![65, 513],
                _ => vec![65, 2049, 2561],
            }
        };
        for len in lengths {
            let prompts = prompts(e, args, b, len)?;
            let params = SampleParams {
                seed: args.seed, max_tokens: args.max_tokens, temperature: args.temperature,
                top_k: args.top_k, top_p: args.top_p, ze_position: ze.then_some(0),
                ..SampleParams::default()
            };
            if args.paged_parity {
                let mut modes = vec![SampleParams { temperature: 0.0, ..params }];
                if ze {
                    modes.push(SampleParams {
                        temperature: if args.temperature > 0.0 { args.temperature } else { 0.6 }, ..params
                    });
                }
                for mode in modes { parity.case(e, args, &prompts, mode)?; }
            } else {
                for trial in 0..=args.repeats {
                    let sample = SampleParams { seed: params.seed.wrapping_add(trial.saturating_sub(1) as u64), ..params };
                    let run = execute(e, args, &prompts, sample, Mode::Production, false, &[])?;
                    if trial == 0 { continue; } // Discard graph capture and initial warmup.
                    let tokens: usize = run.outputs.iter().map(|o| o.tokens.len() - 1).sum();
                    ensure!(tokens > 0 && run.steps > 0, "all rows stopped at prefill");
                    println!("{}", serde_json::json!({
                        "trial": trial, "seed": sample.seed, "batch": b, "temperature": sample.temperature,
                        "top_k": sample.top_k, "top_p": sample.top_p, "ze": ze && sample.temperature > 0.0,
                        "graphs": e.opts.use_cuda_graphs, "dflash": b <= MAX_DFLASH_SLOTS && !args.no_dflash,
                        "prompt_tokens": prompts[0].len(), "shared_prefix": run.prefix, "prefill_ms": run.prefill_ms,
                        "decode_tokens": tokens, "decode_ms": run.decode_ms, "steps": run.steps,
                        "verify_ms": run.verify_ms, "verify_rows": run.verify_rows,
                        "aggregate_tokens_per_step": tokens as f64 / run.steps as f64,
                        "decode_tok_s": tokens as f64 * 1000.0 / run.decode_ms,
                    }));
                }
            }
        }
    }
    if args.paged_parity { parity.finish()?; }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reply(tokens: &[u32], best: &[&[(u32, f64)]]) -> Scored {
        Scored { tokens: tokens.to_vec(), best: best.iter().map(|b| b.to_vec()).collect() }
    }

    #[test]
    fn a_prompt_is_read_in_pieces_that_can_end_anywhere() {
        assert_eq!(pieces(0, 0, 513, 512), [512, 1]);
        assert_eq!(pieces(0, 448, 513, 512), [448, 65]);
        assert_eq!(pieces(0, 1984, 2049, 512), [512, 512, 512, 448, 65]);
        assert_eq!(pieces(448, 0, 513, 512), [65], "a stop before the start changes nothing");
        assert_eq!(pieces(0, 513, 513, 512), [512, 1]);
        let read = [448, 65];
        assert_eq!([0, 447, 448, 512, 513].map(|p| piece_of(&read, p)), [Some(448), Some(448), Some(65), Some(65), None]);
    }

    #[test]
    fn the_cause_is_the_first_thing_that_changes_the_reply() {
        let (a, b, c) = (reply(&[1, 2], &[]), reply(&[1, 3], &[]), reply(&[1, 4], &[]));
        let cause = |candidate, undrafted, read: Option<(_, _)>| Tried { plain: &a, candidate, undrafted, pieces: read.map(|r| r.0), shared: read.map(|r| r.1) }.cause();
        assert_eq!(cause(&b, &b, Some((&b, &b))), "the pieces in which the prompt is read");
        assert_eq!(cause(&b, &b, Some((&a, &b))), "restoring the shared beginning");
        assert_eq!(cause(&b, &a, Some((&a, &a))), "drafts");
        assert_eq!(cause(&b, &a, None), "drafts");
        assert_eq!(cause(&b, &c, Some((&c, &c))), "the pieces in which the prompt is read, and drafts");
        assert_eq!(cause(&b, &b, Some((&a, &a))), "graphs, or how the replies are packed");
        assert_eq!(cause(&b, &b, None), "graphs, or how the replies are packed");
        assert_eq!(cause(&b, &c, None), "more than one thing");
    }

    #[test]
    fn the_best_scores_come_in_the_engines_order() {
        let row: Vec<f32> = (0..200).map(|i| (i * 37 % 50) as f32).collect();
        let best = best_scores(&row);
        assert_eq!(best.len(), 64);
        assert!(best.windows(2).all(|w| w[0].1 > w[1].1 || (w[0].1 == w[1].1 && w[0].0 < w[1].0)));
        assert!((0..200u32).all(|id| best.iter().any(|b| b.0 == id) || f64::from(row[id as usize]) <= best[63].1));
    }

    #[test]
    fn every_different_reply_counts() {
        let of = |replies: &[&[u32]]| replies.iter().map(|t| reply(t, &[])).collect::<Vec<_>>();
        let (plain, test) = (of(&[&[1, 2, 3], &[1, 2], &[4, 5], &[6]]), of(&[&[1, 9, 3], &[1, 2], &[4, 5, 6], &[7]]));
        assert_eq!(differences(&plain, &test).unwrap(), [(0, 1), (2, 2), (3, 0)]);
        assert!(differences(&plain, &plain).unwrap().is_empty() && differences(&plain, &test[..3]).is_err());

        let mut parity = Parity::default();
        parity.note("first", 4, 0);
        assert!(parity.finish().is_ok());
        parity.note("second", 4, 3);
        parity.note("third", 8, 1);
        assert_eq!((parity.cases, parity.replies, parity.different), (3, 16, 4));
        assert_eq!(parity.finish().unwrap_err().to_string(),
            "paged parity failed in 2 of 3 cases: second (3 of 4), third (1 of 8)");
    }

    #[test]
    fn the_clearest_lead_of_either_side_is_kept() {
        let a = reply(&[1, 3], &[&[], &[(3, 7.5), (4, 7.25)]]);
        let b = reply(&[1, 4], &[&[], &[(4, 7.5), (3, 7.0)]]);
        assert_eq!((leads(&a, &b), leads(&b, &a), leads(&a, &a)), (Some([0.25, 0.5]), Some([0.5, 0.25]), None));
        // One reply ends where the other goes on.
        assert_eq!(leads(&a, &reply(&[1], &[&[]])), None);
        let mut parity = Parity::default();
        for (found, place) in [([0.1, 0.05], "x"), ([0.01, 0.3], "y"), ([0.2, 0.2], "z")] { parity.lead(found, place); }
        assert_eq!(parity.clearest, Some((0.3, "y".into())));
    }

    #[test]
    fn leads_need_a_repeated_run_that_wrote_the_same() {
        let a = reply(&[1, 3, 8], &[&[], &[(3, 7.5), (4, 7.25)], &[]]);
        let b = reply(&[1, 4, 8], &[&[], &[(4, 7.5), (3, 7.0)], &[]]);
        assert_eq!(leads_at(1, [&a, &a], [&b, &b]), Ok([0.25, 0.5]));
        // A change after the difference doesn't matter, one up to it does.
        assert_eq!(leads_at(1, [&reply(&[1, 3, 9], &[]), &a], [&b, &b]), Ok([0.25, 0.5]));
        for other in [&[1, 5, 8][..], &[2, 3, 8], &[1]] {
            assert!(leads_at(1, [&reply(other, &[]), &a], [&b, &b]).unwrap_err().contains("repeat"));
            assert!(leads_at(1, [&a, &a], [&reply(other, &[]), &b]).unwrap_err().contains("repeat"));
        }
        let (x, y) = (reply(&[1], &[&[]]), reply(&[2], &[&[]]));
        assert!(leads_at(0, [&x, &x], [&y, &y]).unwrap_err().contains("not among the best"), "no scores for the first token");
        let first = |t: u32| reply(&[t], &[&[(1, 5.0), (2, 4.5)]]);
        assert_eq!(leads_at(0, [&first(1), &first(1)], [&first(2), &first(2)]), Ok([0.5, -0.5]));
        assert!(leads_at(1, [&a, &a], [&x, &x]).unwrap_err().contains("ends here"));
    }

    #[test]
    fn a_control_is_named_after_the_reply_it_repeats() {
        let [a, b, c] = [1, 2, 3].map(|t| reply(&[t], &[]));
        assert_eq!([&a, &b, &c].map(|x| same_as(&a, &b, x)),
            ["the same reply as plain", "the same reply as the candidate", "a third reply"]);
        assert_eq!(same_as(&a, &a, &a), "the same reply as both");
    }
}
