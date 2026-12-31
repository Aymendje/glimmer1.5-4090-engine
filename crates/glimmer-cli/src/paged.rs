//! GPU-only integration and throughput runner using the production paged runtime.
//! Compares token IDs before parsing. No network, server, or on-disk slots involved.
use super::{decisions::{parting, Scored}, first_difference, user_message, Args};
use anyhow::{ensure, Context, Result};
use glimmer_core::tokenizer::{EOS_ID, EOT_ID};
use glimmer_runtime::{
    describe_row, init_rng_state, zero_entropy, Apart, CacheCopy, Expected, GlimmerEngine, PagedKvPool, Pass, SampleParams,
    MAX_DFLASH_SLOTS, PAGE_SIZE,
};
use std::collections::{BTreeMap, HashMap};
use std::time::Instant;

struct Row {
    history: Vec<u32>,
    table: Vec<i32>,
    output: Vec<u32>,
    /// The best scores for each token and a hash of all of them, if they were asked for.
    best: Vec<Vec<(u32, f64)>>,
    bits: Vec<u64>,
    /// What the tokens after the first one went through, if drafts were checked.
    passes: Vec<Pass>,
    /// The first token of a control that did not go through what it should have.
    unlike: Option<usize>,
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
    /// Or where it parts from the one of another run.
    apart: Vec<Option<Apart>>,
    /// For every reply, what its tokens after the first one went through, and where a control went another way.
    passes: Vec<Vec<Pass>>,
    unlike: Vec<Option<usize>>,
}

/// What to do with the caches right after reading. A copy has 100 MB and more, so only one side is ever kept.
enum Caches<'a> {
    Ignore,
    Keep(&'a [usize]),
    /// Compare them with those that another run kept.
    Against(&'a [usize], &'a mut [CacheCopy]),
}

/// How to write the replies.
#[derive(Clone, Copy, PartialEq)]
enum Mode<'a> {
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
    /// Nothing is drafted, but every token goes through the kernels and the number of rows that production had for it,
    /// which are listed here. One reply at a time, because the replies of production don't advance together.
    SamePasses(&'a [Vec<Pass>]),
}

/// With `scores`, also check every choice and keep the best scores behind it. That takes longer.
fn execute(e: &mut GlimmerEngine, args: &Args, prompts: &[Vec<u32>], sample: SampleParams,
           mode: Mode, scores: bool, caches: Caches) -> Result<Run> {
    e.trace_decisions(scores);
    let b = prompts.len();
    let reference = matches!(mode, Mode::Plain | Mode::PlainShared | Mode::PlainPieces);
    let taps = !reference && !args.no_dflash && b <= MAX_DFLASH_SLOTS;
    let draft = taps && mode == Mode::Production;
    let calls = |e: &GlimmerEngine| e.dflash.as_ref().map_or(0, |d| d.calls);
    let calls_before = calls(e);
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
        let (best, bits) = if scores { describe_row(e.last_scores()?)? } else { Default::default() };
        rows.push(Row { history: prompt.clone(), table, output: vec![first], best: vec![best], bits: vec![bits], passes: Vec::new(), unlike: None, params, rng });
    }
    let (mut kept, mut apart) = (Vec::new(), Vec::new());
    match caches {
        Caches::Ignore => (),
        Caches::Keep(slots) => for &i in slots { kept.push(e.copy_cache(i, &rows[i].table)?); },
        Caches::Against(slots, others) => {
            ensure!(slots.len() == others.len(), "caches of other replies");
            let window = e.weights.hparams.swa_window;
            for (&i, other) in slots.iter().zip(others) {
                apart.push(other.apart(&mut e.copy_cache(i, &rows[i].table)?, prompts[i].len(), window)?);
            }
        }
    }
    e.stream.sync()?;
    let prefill_ms = start.elapsed().as_secs_f64() * 1000.0;
    let start = Instant::now();
    let (mut steps, mut verify_ms, mut verify_rows) = (0, 0.0, 0);
    loop {
        let mut slots: Vec<usize> = (0..b).filter(|&i| rows[i].live()).collect();
        if slots.is_empty() { break; }
        if args.paged_parity && !reference && steps % 2 == 1 { slots.reverse(); }
        let groups: Vec<Vec<usize>> = if let Mode::SamePasses(_) = mode { slots.into_iter().map(|i| vec![i]).collect() } else { vec![slots] };
        for slots in groups {
            steps += 1;
            let n = slots.len();
            let mut offers = Vec::new();
            // What a control has to repeat. After the end of production's reply, its last pass stands in.
            let like = match mode {
                Mode::SamePasses(all) => {
                    let (passes, at) = (&all[slots[0]], rows[slots[0]].output.len());
                    Some(*passes.get(at - 1).or(passes.last()).context("production has no pass to repeat")?)
                }
                _ => None,
            };
            for &i in &slots {
                let row = &mut rows[i];
                let room = row.params.max_tokens - row.output.len();
                let offer = if draft { (room - 1).min(15) } else { 0 };
                offers.push(offer);
                let filler = like.map_or(0, |p| p.own - 1).min(e.kv.max_ctx - row.history.len() - 1);
                pool.ensure_pages(&mut row.table, row.history.len() + 1 + offer + filler)?;
                row.params.ze_position = sample.after(row.output.len()).ze_position;
            }
            let tables: Vec<_> = slots.iter().map(|&i| rows[i].table.as_slice()).collect();
            let positions: Vec<_> = slots.iter().map(|&i| rows[i].history.len()).collect();
            let inputs: Vec<_> = slots.iter().map(|&i| *rows[i].output.last().unwrap()).collect();
            let params: Vec<_> = slots.iter().map(|&i| rows[i].params).collect();
            let mut rng: Vec<_> = slots.iter().map(|&i| rows[i].rng).collect();
            let counts = vec![&empty; n];
            let mut passes: Vec<Option<Pass>> = vec![None; n];
            let outputs: Vec<Vec<u32>> = if let Some(like) = like {
                let (token, pass) = e.undrafted_step(slots[0], tables[0], positions[0], inputs[0], like, &params[0], &mut rng[0])?;
                passes[0] = Some(pass);
                vec![vec![token]]
            } else if draft {
                let outcomes = if n == 1 {
                    let i = slots[0];
                    vec![e.dflash_step_paged(i, i, tables[0], positions[0], inputs[0], offers[0],
                        &rows[i].history, &params[0], &mut rng[0], &empty, None, None, false)?]
                } else {
                    e.dflash_batched_step_paged(&slots, &slots, &tables, &positions, &inputs, &offers,
                        &params, &mut rng, &counts, &vec![None; n], &vec![None; n], false)?
                };
                outcomes.into_iter().zip(&mut passes).map(|(o, pass)| {
                    verify_ms += o.verify_ms;
                    verify_rows += o.n_written_kv;
                    *pass = Some(o.pass);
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
                    rows[i].bits.push(c.bits);
                }
            }
            for (((i, state), output), pass) in slots.into_iter().zip(rng).zip(outputs).zip(passes) {
                ensure!(!output.is_empty(), "empty decode step");
                let row = &mut rows[i];
                if like != pass && like.is_some() { row.unlike.get_or_insert(row.output.len()); }
                row.rng = state;
                row.emit(output);
                // Every token of a step went through the same pass.
                if let Some(pass) = pass { row.passes.resize(row.output.len() - 1, pass); }
            }
        }
    }
    e.stream.sync()?;
    let decode_ms = start.elapsed().as_secs_f64() * 1000.0;
    e.trace_decisions(false);
    ensure!(draft || calls(e) == calls_before, "a run without drafts asked for some");
    let (passes, unlike) = rows.iter_mut().map(|r| (std::mem::take(&mut r.passes), r.unlike)).unzip();
    Ok(Run { outputs: rows.into_iter().map(|r| Scored { tokens: r.output, best: r.best, bits: r.bits }).collect(),
        prefix: if share { prefix } else { 0 }, prefill_ms, decode_ms, steps, verify_ms, verify_rows, pieces: all_pieces,
        caches: kept, apart, passes, unlike })
}

/// The length of the piece that `position` was read in.
fn piece_of(pieces: &[usize], position: usize) -> Option<usize> {
    let mut end = 0;
    pieces.iter().copied().find(|n| { end += n; position < end })
}

/// What a control wrote, next to the two replies that differ. Only an observation: that a control writes the same as one
/// of them doesn't prove that nothing else is behind the difference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Seen {
    Candidate,
    Plain,
    Third,
    /// The control can't tell, and why.
    Unclear(&'static str),
    /// There is no such control here, and why.
    NotRun(&'static str),
}

impl std::fmt::Display for Seen {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            Seen::Candidate => write!(f, "the same reply as the candidate"),
            Seen::Plain => write!(f, "the same reply as plain"),
            Seen::Third => write!(f, "a third reply"),
            Seen::Unclear(why) => write!(f, "inconclusive, {why}"),
            Seen::NotRun(why) => write!(f, "not run, {why}"),
        }
    }
}

/// How many tokens went through which kernels, and with how many rows.
fn kernels(passes: &[Vec<Pass>]) -> String {
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for p in passes.iter().flatten() {
        let name = format!("{} {} {} of {} rows {}", if p.solo { "solo" } else { "packed" }, if p.tree { "tree" } else { "chain" },
            p.own, p.launched, if p.graph { "in a graph" } else { "without a graph" });
        *counts.entry(name).or_default() += 1;
    }
    if counts.is_empty() { return "no drafts were checked".into(); }
    counts.iter().map(|(name, n)| format!("{n} tokens {name}")).collect::<Vec<_>>().join(", ")
}

/// The names of the controls, in the order of the summary.
const UNDRAFTED: &str = "Candidate without drafts";
const SAME_PASSES: &str = "Nothing drafted, but through the same kernels with as many rows";
const SHARED: &str = "Plain with the same shared beginning";
const PIECES: &str = "Plain, nothing shared, but read in the same pieces";

/// A reply that differs: both runs as they were first, and as they were when repeated with all scores.
struct Split<'a> { at: usize, plain: [&'a Scored; 2], candidate: [&'a Scored; 2] }

impl Split<'_> {
    /// The two tokens where the replies parted at first. Never those of the repetition.
    fn tokens(&self) -> [Option<u32>; 2] {
        [self.plain[0], self.candidate[0]].map(|r| r.tokens.get(self.at).copied())
    }

    /// Where each run wrote something else when it was repeated.
    fn unstable(&self) -> [Option<usize>; 2] {
        [self.plain, self.candidate].map(|[first, again]| first_difference(&first.tokens, &again.tokens))
    }

    /// The scores of the two tokens in both runs. None if a repetition had another text before them.
    fn scores(&self) -> [Option<[Option<f64>; 2]>; 2] {
        let tokens = self.tokens();
        let of = |[_, again]: [&Scored; 2], unstable: Option<usize>| {
            if unstable.is_some_and(|n| n <= self.at) { return None; }
            Some(tokens.map(|t| again.best.get(self.at)?.iter().find(|x| Some(x.0) == t).map(|x| x.1)))
        };
        let [p, c] = self.unstable();
        [of(self.plain, p), of(self.candidate, c)]
    }

    fn leads(&self) -> std::result::Result<[f64; 2], &'static str> { leads_at(self.at, self.plain, self.candidate) }

    /// Which reply a control repeats. `unlike` is its first token that did not go through what it should have.
    fn seen(&self, control: &Scored, unlike: Option<usize>) -> Seen {
        if self.unstable() != [None; 2] { return Seen::Unclear("plain or the candidate wrote something else when it ran again"); }
        let from_candidate = first_difference(&self.candidate[0].tokens, &control.tokens);
        if unlike.is_some_and(|u| from_candidate.is_none_or(|at| u <= at)) { return Seen::Unclear("the same kernels and rows were not possible"); }
        match from_candidate {
            None => Seen::Candidate,
            Some(_) if control.tokens == self.plain[0].tokens => Seen::Plain,
            Some(_) => Seen::Third,
        }
    }

    fn json(&self) -> serde_json::Value {
        let leads = self.leads();
        let [plain_scores, candidate_scores] = self.scores();
        let [plain_unstable, candidate_unstable] = self.unstable();
        serde_json::json!({
            "output": self.at, "tokens": self.tokens(), "plain_reply": self.plain[0].tokens, "candidate_reply": self.candidate[0].tokens,
            "plain_scores": plain_scores, "candidate_scores": candidate_scores,
            "leads": leads.ok(), "no_leads_because": leads.err(),
            "repeated": plain_unstable.is_none() && candidate_unstable.is_none(),
            "plain_changed_at": plain_unstable, "candidate_changed_at": candidate_unstable,
        })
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
    /// Greedy and sampled replies, never added up: they answer different questions.
    replies: [usize; 2],
    different: [usize; 2],
    /// The cases with a difference, and in how many of their replies.
    failed: Vec<String>,
    /// The largest lead of a greedy token that the other run did not choose, and where.
    clearest: Option<(f64, String)>,
    /// Runs of a reply that came out differently when they were repeated to get their scores.
    changed: usize,
    /// What the controls wrote for the replies that differ.
    controls: BTreeMap<(&'static str, Seen), usize>,
    /// How many beginnings were both restored and read, how many of them were not the same afterwards, and how many
    /// replies had none. With `--paged-controls` of all replies, and else of those that differ.
    restored: usize,
    restored_differently: usize,
    nothing_restored: usize,
    /// Replies where plain and candidate agree, but a control does not (`--paged-controls`).
    control_only: BTreeMap<&'static str, usize>,
}

impl Parity {
    /// Compares one case. After a difference it runs again with all scores, and with one thing changed at a time.
    fn case(&mut self, e: &mut GlimmerEngine, args: &Args, prompts: &[Vec<u32>], sample: SampleParams) -> Result<()> {
        let mut run = |mode, scores, caches: Caches| execute(e, args, prompts, sample, mode, scores, caches);
        let name = format!("B={} prompt={} T={}", prompts.len(), prompts[0].len(), sample.temperature);
        let (plain, test) = (run(Mode::Plain, false, Caches::Ignore)?, run(Mode::Production, false, Caches::Ignore)?);
        ensure!(prompts.len() > MAX_DFLASH_SLOTS || test.verify_rows > 0, "all rows stopped before verification");
        let apart = differences(&plain.outputs, &test.outputs)?;
        self.note(&name, sample.temperature > 0.0, prompts.len(), apart.len());
        let graphs = if args.no_cuda_graph { "without graphs" } else { "with graphs" };
        let checked = test.verify_rows > 0;
        // What it wrote is all that counts, so it needs no scores.
        let same_passes = if checked && (args.paged_controls || !apart.is_empty()) {
            Some(run(Mode::SamePasses(&test.passes), false, Caches::Ignore)?)
        } else { None };
        if args.paged_controls {
            println!("KERNELS {name}: {}", kernels(&test.passes));
            let undrafted = run(Mode::NoDrafts, false, Caches::Ignore)?;
            for (control, run) in [(UNDRAFTED, Some(&undrafted)), (SAME_PASSES, same_passes.as_ref())] {
                let Some(run) = run else { continue };
                for i in (0..prompts.len()).filter(|i| apart.iter().all(|a| a.0 != *i)) {
                    if let Some(at) = run.unlike[i] { println!("CONTROL {name} slot={i}: {control}, but not from token {at} on"); }
                    if let Some(at) = first_difference(&plain.outputs[i].tokens, &run.outputs[i].tokens) {
                        println!("CONTROL {name} slot={i}: only this one differs, from token {at}: {control} ({graphs})");
                        *self.control_only.entry(control).or_default() += 1;
                    }
                }
            }
        }
        // Which beginnings to restore and to read, and compare: with `--paged-controls` all, and else of what differs.
        let slots: Vec<usize> = apart.iter().map(|a| a.0).collect();
        let restores: Vec<usize> = if args.paged_controls { (0..prompts.len()).collect() } else { slots.clone() };
        let read = if test.prefix > 0 && !restores.is_empty() {
            let mut shared = run(Mode::PlainShared, true, Caches::Keep(&restores))?;
            let pieced = run(Mode::PlainPieces, true, Caches::Against(&restores, &mut shared.caches))?;
            shared.caches.clear();
            ensure!(shared.prefix == test.prefix && pieced.prefix == 0 && shared.pieces == test.pieces && pieced.pieces == test.pieces, "a control was read in another way");
            Some((shared, pieced))
        } else { None };
        let mut exact = vec![None; prompts.len()];
        for (k, &i) in restores.iter().enumerate() {
            exact[i] = read.as_ref().map(|(shared, pieced)| {
                let scored = |r: &Scored| r.bits.len() == r.tokens.len();
                pieced.apart[k].is_none() && scored(&pieced.outputs[i]) && pieced.outputs[i] == shared.outputs[i]
            });
            match exact[i] {
                None => self.nothing_restored += 1,
                Some(same) => {
                    self.restored += 1;
                    if !same { self.restored_differently += 1; println!("  slot={i}: RESTORING THE BEGINNING CHANGED THE CACHE, THE REPLY OR ITS SCORES"); }
                }
            }
        }
        if apart.is_empty() {
            println!("PASS {name} prefix={} verification_rows={} steps={}", test.prefix, test.verify_rows, test.steps);
            return Ok(());
        }
        println!("DIFFERENT {name}: {} of {} replies. Shared beginning: plain {}, candidate {} tokens, {graphs}",
            apart.len(), prompts.len(), plain.prefix, test.prefix);
        // The choices are checked on the way.
        let mut plain_again = run(Mode::Plain, true, Caches::Keep(&slots))?;
        let test_again = run(Mode::Production, true, Caches::Against(&slots, &mut plain_again.caches))?;
        plain_again.caches.clear();
        for (run, first, second) in [("plain", &plain.outputs, &plain_again.outputs), ("candidate", &test.outputs, &test_again.outputs)] {
            for (i, at) in differences(first, second)? {
                println!("  slot={i}: {run} wrote something else from token {at} when it ran again");
                self.changed += 1;
            }
        }
        let undrafted = run(Mode::NoDrafts, true, Caches::Ignore)?.outputs;
        for (k, (i, at)) in apart.into_iter().enumerate() {
            let split = Split { at, plain: [&plain.outputs[i], &plain_again.outputs[i]], candidate: [&test.outputs[i], &test_again.outputs[i]] };
            println!("  slot={i} token={at} plain={:?} candidate={:?}", split.tokens()[0], split.tokens()[1]);
            println!("    Once more: {}", parting(split.plain[1], split.candidate[1], ["plain", "candidate"], Some((UNDRAFTED, &undrafted[i])))
                .as_deref().unwrap_or("no difference"));
            if sample.temperature == 0.0 {
                match split.leads() {
                    Ok(found) => {
                        println!("    Leads: plain {:.3}, candidate {:.3}", found[0], found[1]);
                        self.lead(found, &format!("{name} slot={i}"));
                    }
                    Err(why) => println!("    Leads: unavailable, {why}"),
                }
            }
            let same_pieces = |r: &(Run, Run)| (split.seen(&r.0.outputs[i], None), split.seen(&r.1.outputs[i], None));
            let nothing = Seen::NotRun("no beginning was shared");
            let (shared, pieces) = read.as_ref().map_or((nothing, nothing), same_pieces);
            let controls = [
                (UNDRAFTED, split.seen(&undrafted[i], None)),
                (SAME_PASSES, match &same_passes {
                    Some(_) if test.passes[i].is_empty() => Seen::NotRun("the reply ended with its first token"),
                    Some(r) => split.seen(&r.outputs[i], r.unlike[i]),
                    None => Seen::NotRun("no drafts were checked"),
                }),
                (SHARED, shared),
                (PIECES, pieces),
            ];
            for (control, seen) in controls {
                println!("    {control}: {seen}");
                *self.controls.entry((control, seen)).or_default() += 1;
            }
            println!("    Restoring the beginning instead of reading it: {}", match exact[i] {
                None => "not compared, no beginning was shared",
                Some(true) => "the same cache byte by byte, the same reply, and scores with the same 64-bit hashes",
                Some(false) => "NOT THE SAME",
            });
            let (was, now) = (&plain_again.pieces[i], &test_again.pieces[i]);
            println!("    Read in pieces of {was:?}, candidate {now:?}. {}", match &test_again.apart[k] {
                None => "The caches are the same after that".to_string(),
                Some(d) => format!("The caches part at position {}, which was in a piece of {} and of {} tokens, from layer {} on, by {:.1e} of its size. {} of {} positions differ",
                    d.position, piece_of(was, d.position).unwrap_or(0), piece_of(now, d.position).unwrap_or(0), d.layer, d.gap, d.positions, d.of),
            });
            if args.paged_controls {
                let mut record = split.json();
                let more = serde_json::json!({
                    "case": name, "slot": i, "position": prompts[i].len() + at, "pieces": was, "candidate_pieces": now, "shared_prefix": test.prefix,
                    "graphs": !args.no_cuda_graph, "verification_rows": test.verify_rows, "restored_exactly": exact[i],
                    "controls": controls.iter().map(|(control, seen)| (control.to_string(), seen.to_string())).collect::<BTreeMap<_, _>>(),
                    // Kernels and rows that this token of the candidate went through. The first one comes from the prompt.
                    "pass": at.checked_sub(1).and_then(|n| test.passes[i].get(n)).map(|p| format!("{p:?}")),
                });
                record.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
                println!("SPLIT {record}");
            }
        }
        Ok(())
    }

    fn note(&mut self, name: &str, sampled: bool, replies: usize, different: usize) {
        self.cases += 1;
        self.replies[usize::from(sampled)] += replies;
        self.different[usize::from(sampled)] += different;
        if different > 0 { self.failed.push(format!("{name} ({different} of {replies})")); }
    }

    fn lead(&mut self, found: [f64; 2], place: &str) {
        let lead = found[0].max(found[1]);
        if self.clearest.as_ref().is_none_or(|c| lead > c.0) { self.clearest = Some((lead, place.into())); }
    }

    fn finish(&self) -> Result<()> {
        println!("{} of {} cases differ: {} of {} greedy replies, {} of {} sampled replies",
            self.failed.len(), self.cases, self.different[0], self.replies[0], self.different[1], self.replies[1]);
        if let Some((lead, place)) = &self.clearest { println!("The clearest greedy difference has a lead of {lead:.3}: {place}"); }
        if !self.failed.is_empty() {
            println!("What the controls wrote. The same reply is not proof of the only cause:");
            for control in [UNDRAFTED, SAME_PASSES, SHARED, PIECES] {
                let seen: Vec<String> = self.controls.iter().filter(|((c, _), _)| *c == control).map(|((_, seen), n)| format!("{n} {seen}")).collect();
                println!("  {control}: {}", seen.join("; "));
            }
        }
        if self.restored + self.nothing_restored > 0 {
            println!("Restored beginnings: {} compared with reading them, {} not the same. {} replies had none", self.restored, self.restored_differently, self.nothing_restored);
        }
        ensure!(self.restored_differently == 0, "restoring a shared beginning changed {} replies or their caches", self.restored_differently);
        if self.changed > 0 { println!("{} replies changed when the same run was repeated", self.changed); }
        for (control, n) in &self.control_only { println!("{n} more replies differ only in a control: {control}"); }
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
                    let run = execute(e, args, &prompts, sample, Mode::Production, false, Caches::Ignore)?;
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
        Scored { tokens: tokens.to_vec(), best: best.iter().map(|b| b.to_vec()).collect(), ..Default::default() }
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
    fn every_different_reply_counts() {
        let of = |replies: &[&[u32]]| replies.iter().map(|t| reply(t, &[])).collect::<Vec<_>>();
        let (plain, test) = (of(&[&[1, 2, 3], &[1, 2], &[4, 5], &[6]]), of(&[&[1, 9, 3], &[1, 2], &[4, 5, 6], &[7]]));
        assert_eq!(differences(&plain, &test).unwrap(), [(0, 1), (2, 2), (3, 0)]);
        assert!(differences(&plain, &plain).unwrap().is_empty() && differences(&plain, &test[..3]).is_err());

        let mut parity = Parity::default();
        parity.note("first", false, 4, 0);
        assert!(parity.finish().is_ok());
        parity.note("second", false, 4, 3);
        parity.note("third", true, 8, 1);
        assert_eq!((parity.cases, parity.replies, parity.different), (3, [8, 8], [3, 1]));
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
    fn a_control_is_an_observation_and_can_be_inconclusive() {
        let [a, b, c] = [&[1, 2, 3][..], &[1, 4, 5], &[1, 4, 6]].map(|t| reply(t, &[]));
        let split = Split { at: 1, plain: [&a, &a], candidate: [&b, &b] };
        assert_eq!([&a, &b, &c].map(|x| split.seen(x, None)), [Seen::Plain, Seen::Candidate, Seen::Third]);
        // Another pass matters up to the token where the control leaves the candidate.
        let unclear = Seen::Unclear("the same kernels and rows were not possible");
        assert_eq!([1, 2].map(|u| split.seen(&a, Some(u))), [unclear, Seen::Plain]);
        assert_eq!([1, 2].map(|u| split.seen(&c, Some(u))), [unclear, unclear]);
        assert_eq!(split.seen(&b, Some(2)), unclear, "all of it has to be alike for the same reply");
        // A run that doesn't repeat its reply, wherever that shows, makes every control useless.
        for other in [&[1, 2, 9][..], &[7], &[1, 2, 3, 4]] {
            let other = reply(other, &[]);
            for split in [Split { at: 1, plain: [&a, &other], candidate: [&b, &b] }, Split { at: 1, plain: [&a, &a], candidate: [&b, &other] }] {
                assert!(matches!(split.seen(&b, None), Seen::Unclear(why) if why.contains("ran again")));
            }
        }
    }

    #[test]
    fn a_report_keeps_the_replies_of_the_first_runs() {
        // Codex's example: 1 against 2 at first, and 1 against 1 when repeated.
        let r = |t| reply(&[t], &[&[(1, 4.0), (2, 3.0)]]);
        let (one, two) = (r(1), r(2));
        let changed = Split { at: 0, plain: [&one, &one], candidate: [&two, &one] };
        assert_eq!((changed.tokens(), changed.unstable()), ([Some(1), Some(2)], [None, Some(0)]));
        assert_eq!(changed.scores(), [Some([Some(4.0), Some(3.0)]), None]);
        let json = changed.json();
        assert_eq!(json["tokens"], serde_json::json!([1, 2]));
        assert_eq!((&json["plain_reply"], &json["candidate_reply"]), (&serde_json::json!([1]), &serde_json::json!([2])));
        assert!(json["leads"].is_null() && json["candidate_scores"].is_null() && json["repeated"] == false && json["candidate_changed_at"] == 0);
        assert!(json["no_leads_because"].as_str().unwrap().contains("did not repeat"));
        // And one that repeats.
        let json = Split { at: 0, plain: [&one, &one], candidate: [&two, &two] }.json();
        assert_eq!((&json["leads"], &json["no_leads_because"]), (&serde_json::json!([1.0, -1.0]), &serde_json::Value::Null));
        assert!(json["repeated"] == true && json["candidate_scores"] == serde_json::json!([4.0, 3.0]));
        // A change after the split leaves the scores alone, but not the controls.
        let (long, longer) = (reply(&[1, 5], &one_best()), reply(&[1, 6], &one_best()));
        let late = Split { at: 0, plain: [&long, &longer], candidate: [&two, &two] };
        assert!(late.leads().is_ok() && late.json()["plain_changed_at"] == 1 && matches!(late.seen(&two, None), Seen::Unclear(_)));
    }

    #[test]
    fn the_kernels_of_a_run_are_counted_by_token() {
        let solo = Pass { solo: true, tree: true, graph: true, own: 16, launched: 16 };
        let packed = Pass { solo: false, graph: false, own: 5, launched: 11, ..solo };
        assert_eq!(kernels(&[vec![packed, packed, solo], vec![packed]]),
            "3 tokens packed tree 5 of 11 rows without a graph, 1 tokens solo tree 16 of 16 rows in a graph");
        assert_eq!(kernels(&[Vec::new()]), "no drafts were checked");
    }

    fn one_best() -> [&'static [(u32, f64)]; 2] { [&[(1, 4.0), (2, 3.0)], &[]] }

    #[test]
    fn a_beginning_that_was_restored_differently_fails_even_if_all_is_well_otherwise() {
        let parity = Parity { restored: 3, restored_differently: 1, ..Default::default() };
        assert!(parity.finish().unwrap_err().to_string().contains("restoring a shared beginning changed 1"));
    }
}
