//! GPU check of constrained sampling: writes short replies with the real model and works out every choice
//! again from the same scores, by the definition (`GlimmerEngine::check_decisions`).
//!
//! Drafted and plain decoding round scores differently, so comparing their replies can't show whether a
//! token was drawn correctly. This can: both sides use the scores that are on the GPU at that moment.
//!
//! The row, the guards, the settings and the position of each choice are worked out here, from the reply so far
//! and from what the rows were given. Not covered: the first token of a reply, penalties, logit bias, pictures,
//! and pausing or restoring a reply.

use super::{first_difference, paged::prefill, user_message, Args};
use anyhow::{ensure, Context, Result};
use glimmer_core::json_schema::CompiledSchema;
use glimmer_core::tokenizer::{EOS_ID, EOT_ID};
use glimmer_runtime::{
    init_rng_state, Expected, FedRow, GlimmerEngine, JsonChannelGuard, PagedKvPool, SampleParams, SamplingGuards,
    ToolCallChannelGuard, MAX_DFLASH_SLOTS,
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
    reply: Scored,
    params: SampleParams,
    rng: u64,
    guards: SamplingGuards,
}

impl Row {
    fn live(&self) -> bool {
        self.reply.tokens.len() < self.params.max_tokens
            && !matches!(self.reply.tokens.last(), Some(&EOS_ID) | Some(&EOT_ID))
            && self.guards.failure().is_none()
    }
}

/// A reply, and for each of its tokens the best legal ones with their scores. Some runs leave out the first token,
/// which comes from the prompt's scores.
#[derive(Default, PartialEq)]
pub(super) struct Scored {
    pub tokens: Vec<u32>,
    pub best: Vec<Vec<(u32, f64)>>,
    /// Hashes of all scores behind each token, to the last bit. Only the parity check has them.
    pub bits: Vec<u64>,
}

impl Scored {
    /// The scores of some tokens at one place.
    fn scores(&self, at: usize, ids: [Option<u32>; 2]) -> String {
        let of = |id| self.best.get(at)?.iter().find(|x| Some(x.0) == id).map(|x| x.1);
        ids.map(|id| of(id).map_or("no score".to_string(), |v| format!("{v:.5}"))).join(" and ")
    }

    /// How far the token of this reply was ahead of another one at some place.
    pub fn lead(&self, at: usize, over: u32) -> Option<f64> {
        let of = |id| self.best.get(at)?.iter().find(|x| x.0 == id).map(|x| x.1);
        Some(of(*self.tokens.get(at)?)? - of(over)?)
    }

    /// How far the scores of two runs are apart, over the first `n` tokens, which have to be the same.
    fn drift(&self, other: &Scored, n: usize) -> String {
        let gaps: Vec<f64> = self.best.iter().zip(&other.best).take(n)
            .flat_map(|(p, q)| p.iter().take(8).filter_map(|x| q.iter().find(|y| y.0 == x.0).map(|y| (x.1 - y.1).abs())))
            .collect();
        let (sum, most) = gaps.iter().fold((0.0, 0.0f64), |(sum, most), &gap| (sum + gap, most.max(gap)));
        format!("{:.5} on average and {most:.5} at most", sum / gaps.len().max(1) as f64)
    }
}

/// Where two replies to the same prompt part, with both runs' scores for the two tokens. Up to and including
/// that place both runs had read the same text, so this shows how far apart their scores are otherwise.
///
/// `control` is a third run that has something in common with each of them.
pub(super) fn parting(a: &Scored, b: &Scored, names: [&str; 2], control: Option<(&str, &Scored)>) -> Option<String> {
    let at = first_difference(&a.tokens, &b.tokens)?;
    let ids = [a, b].map(|r| r.tokens.get(at).copied());
    let mut text = format!("output {at}: {} {:?}, {} {:?}. Scores {}: {}. Scores {}: {}. Before that, the 8 best scores differ by {}.",
        names[0], ids[0], names[1], ids[1], names[0], a.scores(at, ids), names[1], b.scores(at, ids), a.drift(b, at));
    if let Some((name, c)) = control {
        let same = first_difference(&a.tokens, &c.tokens).map_or(at, |other| other.min(at));
        text += &format!(" {name}: ");
        text += &if same == at { format!("scores {}, ", c.scores(at, ids)) } else { format!("another token at output {same}, ") };
        text += &format!("and before that {} away from {}.", a.drift(c, same), names[0]);
    }
    Some(text)
}

/// Check that the rows of a step continue the replies they belong to. `replies` has the slot, position and last
/// token of each. Returns the row where each reply's step starts.
fn first_rows(rows: &[FedRow], replies: &[(usize, usize, u32)]) -> Result<Vec<usize>> {
    for (r, row) in rows.iter().enumerate() {
        let Some(p) = row.parent else { continue };
        ensure!(p < r && rows[p].slot == row.slot && rows[p].position + 1 == row.position,
            "row {r} {row:?} does not continue row {p} {:?}", rows[p]);
        ensure!(!rows[..r].iter().any(|x| x.parent == row.parent && x.token == row.token),
            "row {r} {row:?} repeats another draft for the same place");
    }
    let first: Vec<usize> = (0..rows.len()).filter(|&r| rows[r].parent.is_none()).collect();
    ensure!(first.len() == replies.len(), "{} replies, but {} starts in {rows:?}", replies.len(), first.len());
    replies.iter().map(|&(slot, position, token)| {
        first.iter().copied().find(|&r| rows[r] == FedRow { slot, position, token, parent: None })
            .with_context(|| format!("no row continues slot {slot} at position {position} after token {token}: {rows:?}"))
    }).collect()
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
    /// Choices where drafts were offered: one of them was right, or none.
    accepted: usize,
    missed: usize,
    /// Choices after the last draft of a branch, where nothing was offered.
    after_drafts: usize,
    /// Choices made after the token that ended the reply. Nobody sees them, so they are not checked.
    past_end: usize,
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
    -> Result<Vec<Scored>> {
    e.opts.use_cuda_graphs = !plain && !args.no_cuda_graph;
    e.set_decode_experiments(false);
    let draft = !plain && b <= MAX_DFLASH_SLOTS;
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
        let reply = Scored { tokens: vec![first], best: vec![Vec::new()], ..Default::default() };
        rows.push(Row { history: prompt.clone(), table, reply, params, rng, guards });
    }
    for step in 0.. {
        let mut slots: Vec<usize> = (0..b).filter(|&i| rows[i].live()).collect();
        if slots.is_empty() { break; }
        if step % 2 == 1 { slots.reverse(); }
        let mut offers = Vec::new();
        for &i in &slots {
            let row = &mut rows[i];
            let offer = if draft { (row.params.max_tokens - row.reply.tokens.len() - 1).min(15) } else { 0 };
            offers.push(offer);
            pool.ensure_pages(&mut row.table, row.history.len() + 1 + offer)?;
        }
        let n = slots.len();
        let tables: Vec<_> = slots.iter().map(|&i| rows[i].table.as_slice()).collect();
        let positions: Vec<_> = slots.iter().map(|&i| rows[i].history.len()).collect();
        let inputs: Vec<_> = slots.iter().map(|&i| *rows[i].reply.tokens.last().unwrap()).collect();
        let params: Vec<_> = slots.iter().map(|&i| rows[i].params.after(rows[i].reply.tokens.len())).collect();
        let guards: Vec<_> = slots.iter().map(|&i| Some(&rows[i].guards)).collect();
        let mut rng: Vec<_> = slots.iter().map(|&i| rows[i].rng).collect();
        let (counts, bias) = (vec![&empty; n], vec![None; n]);
        // The tokens of each reply, and how many of them the engine says were drafted.
        let outputs: Vec<(Vec<u32>, usize)> = if draft {
            let outcomes = if n == 1 {
                let i = slots[0];
                vec![e.dflash_step_paged(i, i, tables[0], positions[0], inputs[0], offers[0],
                    &rows[i].history, &params[0], &mut rng[0], &empty, guards[0], None, false)?]
            } else {
                e.dflash_batched_step_paged(&slots, &slots, &tables, &positions, &inputs, &offers,
                    &params, &mut rng, &counts, &guards, &bias, false)?
            };
            outcomes.into_iter().map(|o| (o.emitted_tokens, o.accepted)).collect()
        } else {
            let ints = |v: &[usize]| v.iter().map(|&x| x as i32).collect::<Vec<_>>();
            e.decode_batched_paged(&ints(&slots), &ints(&positions), &tables, &inputs, &params,
                &mut rng, &counts, &guards, &bias, false, None)?
                .into_iter().map(|(id, _)| (vec![id], 0)).collect()
        };
        let trace = e.take_trace();
        let fed = &trace.rows;
        let replies: Vec<_> = (0..n).map(|s| (slots[s], positions[s], inputs[s])).collect();
        let starts = first_rows(fed, &replies)?;
        // First follow every reply through the step, then check its choices.
        let mut decisions = trace.decisions.iter();
        let (mut expected, mut places) = (Vec::new(), Vec::new());
        for (s, (state, (output, drafted))) in rng.into_iter().zip(outputs).enumerate() {
            let slot = slots[s];
            let row = &mut rows[slot];
            row.rng = state;
            let (mut at, mut accepted) = (Some(starts[s]), 0);
            for (depth, &token) in output.iter().enumerate() {
                let d = decisions.next().context("a token without a recorded choice")?;
                let here = at.with_context(|| format!("slot {slot} goes on after a token that was not drafted"))?;
                ensure!(d.token == token && d.row == here,
                    "slot {slot}, depth {depth}: token {} from row {}, but the reply has {token} from row {here}", d.token, d.row);
                let offered = fed.iter().any(|r| r.parent == Some(here));
                at = fed.iter().position(|r| r.parent == Some(here) && r.token == token);
                accepted += usize::from(at.is_some());
                if !row.live() {
                    tally.past_end += 1;
                    continue;
                }
                if draft {
                    let count = if at.is_some() { &mut tally.accepted } else if offered { &mut tally.missed } else { &mut tally.after_drafts };
                    *count += 1;
                    tally.packed += usize::from(s > 0);
                }
                let output = row.reply.tokens.len();
                expected.push(Expected { decision: d, guards: Some(row.guards.clone()), params: row.params.after(output) });
                places.push((slot, depth, output));
                row.guards.commit_token(token, &e.tokenizer);
                row.history.push(*row.reply.tokens.last().unwrap());
                row.reply.tokens.push(token);
            }
            ensure!(at.is_none(), "slot {slot} stops although its last token was drafted");
            ensure!(accepted == drafted, "slot {slot}: {accepted} tokens were drafted, but the engine reports {drafted}");
        }
        ensure!(decisions.next().is_none(), "a recorded choice without a token");

        let checked = e.check_decisions(&expected)?;
        let mut guard_before = "";
        for ((x, c), (slot, depth, output)) in expected.iter().zip(checked).zip(places) {
            let (token, now) = (x.decision.token, &x.params);
            let mut problem = c.problem;
            if now.temperature > 0.0 && problem.is_none() {
                if let Some(position) = now.ze_position {
                    tally.raced += 1;
                    let want = race_winner(&c.definition, now.seed, position);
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
            tally.complete_rows += usize::from(!x.decision.by_shortlist && !now.want_logprobs && (1..=64).contains(&now.top_k));
            tally.changed_mid_step += usize::from(depth > 0 && guard_before != c.guard);
            guard_before = c.guard;
            if let Some(problem) = problem {
                tally.wrong += 1;
                if tally.wrong <= 10 {
                    println!("  WRONG {name}, batch {b}, step {step}, slot {slot}, row {}, depth {depth}, output {output}, \
                              position {:?}, guard \"{}\", shortlist {}: {problem}",
                        x.decision.row, now.ze_position, c.guard, x.decision.by_shortlist);
                }
            }
            rows[slot].reply.best.push(c.best);
        }
    }
    Ok(rows.into_iter().map(|r| r.reply).collect())
}

pub(super) fn run(e: &mut GlimmerEngine, args: &Args) -> Result<()> {
    ensure!(e.dflash.is_some(), "this check needs the drafter");
    println!("PASS ties: {} choices from scores with ties, output matrix {}", e.check_ties()?,
        if e.weights.is_output_permuted() { "in another order" } else { "in order" });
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
        for b in [1, 3, 5, 8, 9] {
            let drafted = write(e, args, name, sample, b, false, &mut tally)?;
            if ordinary {
                for more in 1..args.repeats as u64 {
                    write(e, args, name, SampleParams { seed: sample.seed + 100 * more, ..sample }, b, false, &mut tally)?;
                }
            }
            if ordinary || b != 3 { continue; }
            // These depend on the scores alone. So where the replies part, the two runs' scores must differ.
            let plain = write(e, args, name, sample, b, true, &mut tally)?;
            for (slot, (x, y)) in drafted.iter().zip(&plain).enumerate() {
                replies += 1;
                if let Some(parting) = parting(x, y, ["drafted", "plain"], None) {
                    drifted.push(format!("{name}, batch {b}, slot {slot}, {parting}"));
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
    println!("  Drafts were offered for {} choices: {} times one was right, {} times none. {} choices came after the last draft",
        t.accepted + t.missed, t.accepted, t.missed, t.after_drafts);
    println!("  {} choices in later parts of a packed batch. {} more came after the end of a reply and were not checked",
        t.packed, t.past_end);
    println!("  {} races, {} ordinary draws: most likely token {z:+.1} standard deviations off, chi-squared {chi2:.1} with 9 expected",
        t.raced, t.draws);
    println!("  Drafted and plain replies that depend on the scores alone: {} of {replies} differ", drifted.len());
    drifted.iter().take(6).for_each(|d| println!("    {d}"));
    let covered = [
        t.limited, t.complete_rows, t.changed_mid_step, t.accepted, t.missed, t.after_drafts, t.packed, t.raced, t.draws,
    ];
    ensure!(covered.iter().all(|&n| n > 0), "some of the cases above did not come up, so nothing is known about them");
    ensure!(t.wrong == 0, "{} choices do not follow the definition", t.wrong);
    // Each of these happens by chance about once in 15,000 runs.
    ensure!(z.abs() < 4.0, "the most likely token comes too often or too rarely");
    ensure!(chi2 < 35.0, "the draws are not spread like the probabilities: {:?}", t.tenths);
    println!("  Not covered: first tokens, penalties, logit bias, pictures, pausing and restoring");
    println!("PASS decisions, {mode}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_have_to_continue_their_replies() {
        let row = |slot, position, token, parent| FedRow { slot, position, token, parent };
        // Slot 2 comes first and has two branches, slot 0 has a chain.
        let rows = [
            row(2, 50, 7, None), row(2, 51, 8, Some(0)), row(2, 51, 9, Some(0)), row(2, 52, 8, Some(2)),
            row(0, 10, 7, None), row(0, 11, 8, Some(4)),
        ];
        let replies = [(2, 50, 7), (0, 10, 7)];
        assert_eq!(first_rows(&rows, &replies).unwrap(), [0, 4]);
        let broken = |at: usize, r: FedRow| {
            let mut rows = rows;
            rows[at] = r;
            first_rows(&rows, &replies).is_err()
        };
        assert!(broken(5, row(0, 11, 8, Some(3))), "continues the other reply");
        assert!(broken(5, row(0, 12, 8, Some(4))), "skips a position");
        assert!(broken(5, row(0, 10, 7, None)), "starts twice");
        assert!(broken(2, row(2, 51, 8, Some(0))), "drafts the same token twice");
        assert!(broken(4, row(0, 10, 6, None)), "starts after another token");
        assert!(broken(4, row(1, 10, 7, None)), "starts in another slot");
    }

    #[test]
    fn a_parting_shows_the_scores_of_both_tokens() {
        let reply = |tokens: &[u32], best: &[&[(u32, f64)]]| Scored {
            tokens: tokens.to_vec(), best: best.iter().map(|b| b.to_vec()).collect(), ..Default::default()
        };
        let a = reply(&[1, 2, 3], &[&[], &[(2, 9.0), (5, 1.0)], &[(3, 7.5), (4, 7.25)]]);
        let b = reply(&[1, 2, 4], &[&[], &[(2, 9.5), (6, 1.0)], &[(4, 7.5), (3, 7.0)]]);
        assert_eq!(parting(&a, &a, ["a", "b"], None), None);
        assert_eq!((a.lead(2, 4), b.lead(2, 3), b.lead(2, 5), b.lead(3, 3)), (Some(0.25), Some(0.5), None, None));
        let text = "output 2: a Some(3), b Some(4). Scores a: 7.50000 and 7.25000. Scores b: 7.00000 and 7.50000. \
            Before that, the 8 best scores differ by 0.50000 on average and 0.50000 at most.";
        assert_eq!(parting(&a, &b, ["a", "b"], None).unwrap(), text);
        // The control goes on like `a`, or leaves it earlier.
        let c = reply(&[1, 2, 3], &[&[], &[(2, 9.25), (5, 1.25)], &[(3, 8.0), (4, 7.0)]]);
        assert_eq!(parting(&a, &b, ["a", "b"], Some(("c", &c))).unwrap(),
            format!("{text} c: scores 8.00000 and 7.00000, and before that 0.25000 on average and 0.25000 at most away from a."));
        let c = reply(&[1, 9], &[&[], &[(9, 9.25)]]);
        assert_eq!(parting(&a, &b, ["a", "b"], Some(("c", &c))).unwrap(),
            format!("{text} c: another token at output 1, and before that 0.00000 on average and 0.00000 at most away from a."));
    }
}
