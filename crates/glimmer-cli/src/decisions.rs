//! GPU check of constrained sampling: writes short replies with the real model and works out every choice
//! again from the same scores, by the definition (`GlimmerEngine::check_decisions`).
//!
//! Drafted and plain decoding round scores differently, so comparing their replies can't show whether a
//! token was drawn correctly. This can: both sides use the scores that are on the GPU at that moment.

use super::{first_difference, paged::prefill, user_message, Args};
use anyhow::{ensure, Context, Result};
use glimmer_core::json_schema::CompiledSchema;
use glimmer_core::tokenizer::{EOS_ID, EOT_ID};
use glimmer_runtime::{
    init_rng_state, GlimmerEngine, JsonChannelGuard, PagedKvPool, SampleParams, SamplingGuards, ToolCallChannelGuard,
};
use serde_json::json;
use std::collections::HashMap;

/// A prompt, and the guards the server would use for it.
struct Case {
    prompt: Vec<u32>,
    guards: SamplingGuards,
}

fn cases(e: &GlimmerEngine) -> Result<Vec<Case>> {
    let tool = |name: &str, properties: serde_json::Value| {
        json!({"type": "function", "function": {"name": name, "parameters": {
            "type": "object", "properties": properties, "required": properties.as_object().unwrap().keys().collect::<Vec<_>>()
        }}})
    };
    let home = [
        tool("turn_on", json!({"entity": {"type": "string"}})),
        tool("set_temperature", json!({"room": {"type": "string"}, "celsius": {"type": "number"}})),
    ];
    let city = CompiledSchema::compile(&json!({
        "type": "object", "additionalProperties": false, "required": ["city", "population", "sights"],
        "properties": {"city": {"type": "string"}, "population": {"type": "integer"},
                       "sights": {"type": "array", "items": {"type": "string"}}}
    }))?;
    let tools = |tools: &[serde_json::Value], in_user, must_call| {
        Some(ToolCallChannelGuard::new(tools, None, in_user, must_call, true))
    };
    let prompt = |text: &str, tools: Option<&[serde_json::Value]>, effort: &str, must_call| -> Result<Vec<u32>> {
        Ok(e.tokenizer.encode_glimmer_chat_prompt(&[user_message(text)], tools, Some(effort), None, must_call)?.0)
    };
    Ok(vec![
        // Reasons first, and then owes an answer that follows a schema.
        Case {
            prompt: prompt("Describe Lyon as JSON with city, population and sights. Think in five words at most.", None, "low", false)?,
            guards: SamplingGuards { json: Some(JsonChannelGuard::from_schema(false, city)), tool: tools(&[], false, false) },
        },
        // Owes a call, with free text, numbers and a choice of names.
        Case {
            prompt: prompt("Make the bedroom 19.5 degrees.", Some(&home), "low", true)?,
            guards: SamplingGuards { json: None, tool: tools(&home, false, true) },
        },
        // Would like to call a tool, but has none.
        Case {
            prompt: prompt("Turn on the kitchen light.", None, "low", false)?,
            guards: SamplingGuards { json: None, tool: tools(&[], false, false) },
        },
        // Starts with the answer.
        Case {
            prompt: prompt("Give three facts about otters as a JSON object.", None, "off", false)?,
            guards: SamplingGuards { json: Some(JsonChannelGuard::new(true, true)), tool: tools(&[], true, false) },
        },
    ])
}

struct Row {
    history: Vec<u32>,
    table: Vec<i32>,
    output: Vec<u32>,
    params: SampleParams,
    rng: u64,
    guards: SamplingGuards,
}

impl Row {
    fn live(&self) -> bool {
        self.output.len() < self.params.max_tokens
            && !matches!(self.output.last(), Some(&EOS_ID) | Some(&EOT_ID))
            && self.guards.failure().is_none()
    }
}

/// What the checks have covered, and what they found.
#[derive(Default)]
struct Tally {
    choices: usize,
    wrong: usize,
    limited: usize,
    /// The 64 best tokens could have been enough, but too few of them were legal.
    complete_rows: usize,
    changed_mid_step: usize,
    accepted: usize,
    rejected: usize,
    rng: u64,
    packed: usize,
    raced: usize,
    /// Ordinary draws: how often the most likely token came, against its probability.
    draws: usize,
    surplus: f64,
    variance: f64,
    /// Where each draw fell, with the probabilities laid end to end, in ten equal parts.
    tenths: [usize; 10],
}

/// The token that wins the race for output number `position`, straight from the paper's definition: every
/// token arrives after an exponential time at the rate of its probability, and the first one wins.
fn race_winner(dist: &[(u32, f64)], seed: u64, position: usize) -> Option<u32> {
    let arrival = |&(id, p): &(u32, f64)| {
        let bits = init_rng_state(init_rng_state(seed) ^ ((position as u64) << 32 | u64::from(id)));
        -(((bits >> 12) as f64 + 0.5) / (1u64 << 52) as f64).ln() / p
    };
    dist.iter().min_by(|a, b| arrival(a).total_cmp(&arrival(b))).map(|x| x.0)
}

/// Write `b` replies at once and check every token after the first.
fn write(e: &mut GlimmerEngine, args: &Args, name: &str, sample: SampleParams, b: usize, plain: bool, tally: &mut Tally)
    -> Result<Vec<Vec<u32>>> {
    e.opts.use_cuda_graphs = !plain && !args.no_cuda_graph;
    e.set_decode_experiments(false);
    let draft = !plain && b <= 4;
    let mut pool = PagedKvPool::new(e.kv.max_ctx, b);
    let empty = HashMap::new();
    let cases = cases(e)?;
    let mut rows = Vec::new();
    for i in 0..b {
        let Case { prompt, guards } = &cases[(i + b) % cases.len()];
        let mut table = Vec::new();
        pool.ensure_pages(&mut table, prompt.len())?;
        prefill(e, i, &table, prompt, 0, true, draft)?;
        // Different lengths, so that the batch is packed anew when a reply ends.
        let mut params = SampleParams { max_tokens: args.max_tokens.saturating_sub(7 * i).max(8), ..sample };
        if sample.ze_position.is_none() {
            // The statistics need draws that have nothing to do with each other. Another `--seed` gives new ones.
            params.seed = args.seed * 1_000_000 + sample.seed * 1000 + (b * 16 + i) as u64;
        }
        let mut rng = init_rng_state(params.seed);
        let mut guards = guards.clone();
        let (first, _) = e.sample_from_prefill_logits(&params, &mut rng, &empty, Some(&guards), None)?;
        guards.commit_token(first, &e.tokenizer);
        rows.push(Row { history: prompt.clone(), table, output: vec![first], params, rng, guards });
    }
    for step in 0.. {
        let mut slots: Vec<usize> = (0..b).filter(|&i| rows[i].live()).collect();
        if slots.is_empty() { break; }
        if step % 2 == 1 { slots.reverse(); }
        let mut offers = Vec::new();
        for &i in &slots {
            let row = &mut rows[i];
            let offer = if draft { (row.params.max_tokens - row.output.len() - 1).min(15) } else { 0 };
            offers.push(offer);
            pool.ensure_pages(&mut row.table, row.history.len() + 1 + offer)?;
        }
        let n = slots.len();
        let tables: Vec<_> = slots.iter().map(|&i| rows[i].table.as_slice()).collect();
        let positions: Vec<_> = slots.iter().map(|&i| rows[i].history.len()).collect();
        let inputs: Vec<_> = slots.iter().map(|&i| *rows[i].output.last().unwrap()).collect();
        let params: Vec<_> = slots.iter().map(|&i| rows[i].params.after(rows[i].output.len())).collect();
        let guards: Vec<_> = slots.iter().map(|&i| Some(&rows[i].guards)).collect();
        let mut rng: Vec<_> = slots.iter().map(|&i| rows[i].rng).collect();
        let (counts, bias) = (vec![&empty; n], vec![None; n]);
        let outputs: Vec<Vec<u32>> = if draft {
            let outcomes = if n == 1 {
                let i = slots[0];
                vec![e.dflash_step_paged(i, i, tables[0], positions[0], inputs[0], offers[0],
                    &rows[i].history, &params[0], &mut rng[0], &empty, guards[0], None, false)?]
            } else {
                e.dflash_batched_step_paged(&slots, &slots, &tables, &positions, &inputs, &offers,
                    &params, &mut rng, &counts, &guards, &bias, false)?
            };
            for o in &outcomes {
                tally.accepted += o.accepted;
                tally.rejected += usize::from(o.accepted < o.drafted);
            }
            outcomes.into_iter().map(|o| o.emitted_tokens).collect()
        } else {
            let ints = |v: &[usize]| v.iter().map(|&x| x as i32).collect::<Vec<_>>();
            e.decode_batched_paged(&ints(&slots), &ints(&positions), &tables, &inputs, &params,
                &mut rng, &counts, &guards, &bias, false, None)?
                .into_iter().map(|(id, _)| vec![id]).collect()
        };
        let mut checked = e.check_decisions()?.into_iter();
        for ((&slot, state), output) in slots.iter().zip(rng).zip(outputs) {
            let row = &mut rows[slot];
            row.rng = state;
            let mut guard_before = None;
            for (depth, &token) in output.iter().enumerate() {
                let c = checked.next().context("a token without a recorded choice")?;
                ensure!(c.token == token, "the recorded choices are out of order");
                let position = row.params.ze_position.map(|first| first + row.output.len());
                let mut problem = c.problem;
                if sample.temperature > 0.0 && problem.is_none() {
                    if let Some(position) = position {
                        tally.raced += 1;
                        let want = race_winner(&c.definition, sample.seed, position);
                        problem = (want != Some(token)).then(|| format!("token {token}, but {want:?} wins the race"));
                    } else if let Some(&(best, p)) = c.definition.first() {
                        tally.draws += 1;
                        tally.surplus += f64::from(u8::from(token == best)) - p;
                        tally.variance += p * (1.0 - p);
                        let at = c.definition.iter().position(|x| x.0 == token).context("checked above")?;
                        let before: f64 = c.definition[..at].iter().map(|x| x.1).sum();
                        // Anywhere within the token's own share, by numbers of its own.
                        tally.rng = init_rng_state(tally.rng);
                        let within = (tally.rng >> 11) as f64 / (1u64 << 53) as f64;
                        tally.tenths[((before + within * c.definition[at].1) * 10.0).min(9.0) as usize] += 1;
                    }
                }
                tally.choices += 1;
                tally.limited += usize::from(c.guard != "none");
                tally.complete_rows += usize::from(!c.by_shortlist && !sample.want_logprobs && (1..=64).contains(&sample.top_k));
                tally.packed += usize::from(draft && slots[0] != slot);
                tally.changed_mid_step += usize::from(guard_before.is_some_and(|g| g != c.guard));
                guard_before = Some(c.guard);
                if let Some(problem) = problem {
                    tally.wrong += 1;
                    if tally.wrong <= 10 {
                        println!("  WRONG {name}, batch {b}, step {step}, slot {slot}, row {}, depth {depth}, output {}, \
                                  position {position:?}, guard \"{}\", shortlist {}: {problem}",
                            c.row, row.output.len(), c.guard, c.by_shortlist);
                    }
                }
                if !row.live() { continue; } // the rest of the step is past the end of this reply
                row.guards.commit_token(token, &e.tokenizer);
                row.history.push(*row.output.last().unwrap());
                row.output.push(token);
            }
        }
        ensure!(checked.next().is_none(), "a recorded choice without a token");
    }
    Ok(rows.into_iter().map(|r| r.output).collect())
}

pub(super) fn run(e: &mut GlimmerEngine, args: &Args) -> Result<()> {
    ensure!(e.dflash.is_some(), "this check needs the drafter");
    e.trace_decisions(true);
    let base = SampleParams { max_tokens: args.max_tokens, temperature: 0.8, ..SampleParams::default() };
    let settings = [
        ("greedy", SampleParams { temperature: 0.0, ..base }),
        ("greedy, logprobs", SampleParams { temperature: 0.0, want_logprobs: true, ..base }),
        ("top-k 20", SampleParams { seed: 1, ..base }),
        ("top-k 64", SampleParams { seed: 3, top_k: 64, top_p: 1.0, ..base }),
        ("top-k 20, logprobs", SampleParams { seed: 3, min_p: 0.02, want_logprobs: true, ..base }),
        ("no top-k", SampleParams { seed: 1, top_k: 0, temperature: 1.0, ..base }),
        ("race, seed 1", SampleParams { seed: 1, ze_position: Some(0), ..base }),
        ("race, seed 1, from position 4", SampleParams { seed: 1, ze_position: Some(4), top_k: 64, ..base }),
        ("race, seed 3, from position 4", SampleParams { seed: 3, ze_position: Some(4), want_logprobs: true, ..base }),
    ];
    let mode = format!(
        "{}, graphs {}", if e.opts.dflash_tree { "tree" } else { "chain" }, if args.no_cuda_graph { "off" } else { "on" }
    );
    let mut tally = Tally::default();
    let (mut replies, mut drifted) = (0, Vec::new());
    for (name, sample) in settings {
        let ordinary = sample.temperature > 0.0 && sample.ze_position.is_none();
        for b in [1, 3, 4, 6] {
            let drafted = write(e, args, name, sample, b, false, &mut tally)?;
            if ordinary {
                for more in 1..args.repeats as u64 {
                    write(e, args, name, SampleParams { seed: sample.seed + 100 * more, ..sample }, b, false, &mut tally)?;
                }
            }
            if ordinary || b != 3 { continue; }
            // These depend on the scores alone, so any difference comes from how the kernels round them.
            let plain = write(e, args, name, sample, b, true, &mut tally)?;
            for (slot, (x, y)) in drafted.iter().zip(&plain).enumerate() {
                replies += 1;
                if let Some(at) = first_difference(x, y) {
                    drifted.push(format!("{name}, batch {b}, slot {slot}, output {at}: {:?} and {:?}", x.get(at), y.get(at)));
                }
            }
        }
    }
    e.trace_decisions(false);

    let t = &tally;
    let z = t.surplus / t.variance.sqrt();
    let tenth = t.draws as f64 / 10.0;
    let chi2: f64 = t.tenths.iter().map(|&n| (n as f64 - tenth).powi(2) / tenth).sum();
    println!("[{mode}] {} choices checked, {} wrong", t.choices, t.wrong);
    println!("  {} under a guard, {} decided from the complete row after a short list, {} after the guards changed within a step",
        t.limited, t.complete_rows, t.changed_mid_step);
    println!("  {} drafts accepted, {} steps with a rejection, {} choices in later parts of a packed batch",
        t.accepted, t.rejected, t.packed);
    println!("  {} races, {} ordinary draws: most likely token {z:+.1} standard deviations off, chi-squared {chi2:.1} with 9 expected",
        t.raced, t.draws);
    println!("  Drafted and plain replies that depend on the scores alone: {} of {replies} differ (rounding in the kernels)", drifted.len());
    drifted.iter().take(6).for_each(|d| println!("    {d}"));
    let covered = [t.limited, t.complete_rows, t.changed_mid_step, t.accepted, t.rejected, t.packed, t.raced, t.draws];
    ensure!(covered.iter().all(|&n| n > 0), "some of the cases above did not come up, so nothing is known about them");
    ensure!(t.wrong == 0, "{} choices do not follow the definition", t.wrong);
    // Each of these happens by chance about once in 15,000 runs.
    ensure!(z.abs() < 4.0, "the most likely token comes too often or too rarely");
    ensure!(chi2 < 35.0, "the draws are not spread like the probabilities: {:?}", t.tenths);
    println!("PASS decisions, {mode}");
    Ok(())
}
