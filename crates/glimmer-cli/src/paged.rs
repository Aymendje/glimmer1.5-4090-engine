//! GPU-only integration and throughput runner using the production paged runtime.
//! Compares token IDs before parsing. No network, server, or on-disk slots involved.
use super::{decisions::{parting, Scored}, first_difference, user_message, Args};
use anyhow::{ensure, Context, Result};
use glimmer_core::tokenizer::{EOS_ID, EOT_ID};
use glimmer_runtime::{init_rng_state, zero_entropy, Expected, GlimmerEngine, PagedKvPool, SampleParams, MAX_DFLASH_SLOTS, PAGE_SIZE};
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
    if taps { e.dflash.as_mut().context("DFlash is missing")?.reset_slot(slot, start, &e.stream)?; }
    let mut pos = start;
    for chunk in prompt[start..].chunks(e.opts.ubatch) {
        let last = pos + chunk.len() == prompt.len();
        e.prefill_chunk_paged(slot, table, pos, chunk, None, logits && last, taps,
                              if taps { slot } else { 0 }, false, false)?;
        pos += chunk.len();
    }
    Ok(())
}

struct Run {
    outputs: Vec<Scored>,
    prefix: usize,
    prefill_ms: f64,
    decode_ms: f64,
    steps: usize,
    verify_ms: f64,
    verify_rows: usize,
}

/// How to write the replies.
#[derive(Clone, Copy, PartialEq)]
enum Mode {
    /// One token at a time, without CUDA graphs and with a private copy of every short prompt.
    Plain,
    /// As in production: drafts, graphs, shared prompts.
    Production,
    /// The same without the drafts.
    NoDrafts,
}

/// With `scores`, also check every choice and keep the best scores behind it. That takes longer.
fn execute(e: &mut GlimmerEngine, args: &Args, prompts: &[Vec<u32>], sample: SampleParams,
           mode: Mode, scores: bool) -> Result<Run> {
    e.trace_decisions(scores);
    let b = prompts.len();
    let reference = mode == Mode::Plain;
    let taps = !reference && !args.no_dflash && b <= MAX_DFLASH_SLOTS;
    let draft = taps && mode == Mode::Production;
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
    let share = if args.paged_prefix_tokens.is_some() {
        prefix > 0
    } else {
        prefix >= 128 && (!reference || prefix >= 8192)
    };
    if share {
        let table = pool.alloc_pages(prefix / PAGE_SIZE)?;
        prefill(e, 0, &table, &prompts[0][..prefix], 0, false, false)?;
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
        prefill(e, i, &table, prompt, offset, true, taps)?;
        let params = SampleParams {
            seed: sample.seed.wrapping_add(i as u64),
            // Unequal lengths force re-packing and switching back to the solo path.
            max_tokens: if args.paged_parity && i == 1 { sample.max_tokens.div_ceil(2) } else { sample.max_tokens },
            ..sample
        };
        let mut rng = init_rng_state(params.seed);
        let (first, _) = e.sample_from_prefill_logits(&params, &mut rng, &empty, None, None)?;
        rows.push(Row { history: prompt.clone(), table, output: vec![first], best: vec![Vec::new()], params, rng });
    }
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
    Ok(Run { outputs: rows.into_iter().map(|r| Scored { tokens: r.output, best: r.best }).collect(),
        prefix: if share { prefix } else { 0 }, prefill_ms, decode_ms, steps, verify_ms, verify_rows })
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
    let (mut cases, mut differ) = (0, Vec::new());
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
                'mode: for mode in modes {
                    cases += 1;
                    let plain = execute(e, args, &prompts, mode, Mode::Plain, false)?;
                    let test = execute(e, args, &prompts, mode, Mode::Production, false)?;
                    ensure!(b > MAX_DFLASH_SLOTS || test.verify_rows > 0, "all rows stopped before verification");
                    for (i, (a, c)) in plain.outputs.iter().zip(&test.outputs).enumerate() {
                        if let Some(pos) = first_difference(&a.tokens, &c.tokens) {
                            // Once more, to see the scores behind it. The choices are checked on the way.
                            let mut run = |how| Ok::<_, anyhow::Error>(execute(e, args, &prompts, mode, how, true)?.outputs.swap_remove(i));
                            let (plain, test, control) = (run(Mode::Plain)?, run(Mode::Production)?, run(Mode::NoDrafts)?);
                            let again = parting(&plain, &test, ["plain", "candidate"], Some(("Candidate without drafts", &control)));
                            println!("DIFFERENT B={b} prompt={len} T={} slot={i} token={pos} plain={:?} candidate={:?}\n  Once more: {}",
                                mode.temperature, a.tokens.get(pos), c.tokens.get(pos), again.as_deref().unwrap_or("no difference"));
                            differ.push(format!("B={b} prompt={len} T={}", mode.temperature));
                            continue 'mode;
                        }
                    }
                    println!("PASS B={b} prompt={len} T={} prefix={} verification_rows={} steps={}",
                        mode.temperature, test.prefix, test.verify_rows, test.steps);
                }
            } else {
                for trial in 0..=args.repeats {
                    let sample = SampleParams { seed: params.seed.wrapping_add(trial.saturating_sub(1) as u64), ..params };
                    let run = execute(e, args, &prompts, sample, Mode::Production, false)?;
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
    ensure!(differ.is_empty(), "paged parity failed in {} of {cases} cases: {}", differ.len(), differ.join(", "));
    Ok(())
}
