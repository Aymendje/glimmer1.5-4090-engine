//! GPU check of the cache for single conversations: going back in one, changing to another, and keeping several in RAM.
//!
//! Every reply is compared with the same request where nothing could have gone wrong, token by token and strictly.
//! All parts run, and what failed is listed at the end.

use super::{first_difference, Args};
use anyhow::{ensure, Context, Result};
use glimmer_runtime::{GlimmerEngine, SampleParams};

/// What a request gave: how much it reused, its tokens, and what the drafter proposed first.
#[derive(PartialEq, Debug, Clone)]
struct Seen { reused: usize, reply: Vec<u32>, drafts: Vec<u32> }

fn ask(e: &mut GlimmerEngine, slot: &str, prompt: &[u32], max_tokens: usize) -> Result<(usize, Vec<u32>)> {
    let params = SampleParams { max_tokens, ..Default::default() };
    let (reply, stats) = e.generate(slot, prompt, &params, |_| true)?;
    Ok((stats.cached_tokens, reply))
}

fn start_over(e: &mut GlimmerEngine) {
    e.kv.clear_active();
    e.kv.parked.clear();
}

pub(super) fn run(e: &mut GlimmerEngine, _args: &Args) -> Result<()> {
    let problems = check(e)?;
    ensure!(problems.is_empty(), "{} problems with the cache. The first: {}", problems.len(), problems[0]);
    println!("PASS cache");
    Ok(())
}

/// Returns what is wrong.
pub(super) fn check(e: &mut GlimmerEngine) -> Result<Vec<String>> {
    ensure!(e.dflash.is_some() && e.opts.use_dflash, "this check needs the drafter");
    let facts: String = (0..600).map(|i| format!("Box {i} holds {} marbles. ", (i * 7919 + 13) % 997)).collect();
    let facts = e.tokenizer.encode_plain(&facts)?;
    ensure!(facts.len() >= 4096, "the text is too short for this check");
    let budget = e.kv.max_parked_bytes;
    let mut problems = Vec::new();
    going_back(e, &facts, &mut problems)?;
    other_conversations(e, &facts, &mut problems)?;
    let done = little_room(e, &facts, &mut problems);
    e.kv.max_parked_bytes = budget;
    done?;
    start_over(e);
    problems.iter().for_each(|p| println!("  WRONG: {p}"));
    Ok(problems)
}

/// The first `same` tokens of the facts, then something else.
fn back_to(e: &GlimmerEngine, facts: &[u32], same: usize) -> Result<Vec<u32>> {
    Ok([&facts[..same], &e.tokenizer.encode_plain("\nIn short, the last three boxes above hold")?].concat())
}

/// Going back twice, the second time past what the sliding window still holds.
fn going_back(e: &mut GlimmerEngine, facts: &[u32], problems: &mut Vec<String>) -> Result<()> {
    let (near, far) = (back_to(e, facts, 3696)?, back_to(e, facts, 3296)?);
    start_over(e);
    ask(e, "back", &facts[..4096], 1)?;
    let (first, _) = ask(e, "back", &near, 1)?;
    let (second, warm) = ask(e, "back", &far, 48)?;
    start_over(e);
    let (_, cold) = ask(e, "back", &far, 48)?;
    println!("  Going back twice reused {first} tokens, then {second}: {:?}", e.tokenizer.decode(&cold, true));
    if first != 3696 { problems.push(format!("the first time back still has its rows, but reused {first} of 3696 tokens")); }
    if second != 0 { problems.push(format!("the second time back reused {second} tokens whose rows are gone")); }
    if let Some(at) = first_difference(&warm, &cold) {
        problems.push(format!("after going back twice, token {at} differs from a fresh start: {:?}", e.tokenizer.decode(&warm, true)));
    }
    Ok(())
}

/// The conversation before must not change anything, not even what the drafter proposes.
fn other_conversations(e: &mut GlimmerEngine, facts: &[u32], problems: &mut Vec<String>) -> Result<()> {
    let before = ["Red giraffes gallop over the mountains, ", "const result = await fetch('http://localhost'); "]
        .map(|text| e.tokenizer.encode_plain(&text.repeat(1024)));
    let [red, code] = before;
    let (red, code) = (red?, code?);
    ensure!(red.len() >= 2048 && code.len() >= 2048 && red[0] != facts[0] && code[0] != facts[0], "unsuitable texts");
    let again = back_to(e, facts, 3696)?;
    let mut alone: Option<Seen> = None;
    // The old conversation ends exactly where the drafter starts to read the new one.
    for (name, slot, old) in [("nothing", "", None), ("giraffes", "a", Some(&red)), ("code", "a", Some(&code)),
                              ("giraffes again", "a", Some(&red)), ("code in the same slot", "b", Some(&code))] {
        start_over(e);
        match old {
            Some(old) => { ask(e, slot, &old[..2048], 1)?; }
            None => e.dflash.as_mut().context("no drafter")?.reset_slot(0, 0, &e.stream)?,
        }
        ask(e, "b", &facts[..4096], 1)?;
        let (reused, _) = ask(e, "b", &again, 1)?;
        // Stop within the first draft, to see what it was.
        let mut left = 2;
        e.generate("b", &again, &SampleParams { max_tokens: 16, ..Default::default() }, |_| { left -= 1; left > 0 })?;
        let df = e.dflash.as_ref().context("no drafter")?;
        let drafts: Vec<u32> = (0..14).flat_map(|depth| df.last_solo_top16(depth).to_vec()).collect();
        ensure!(drafts.len() == 14 * 16 && drafts.iter().any(|&id| id != 0), "the drafter proposed nothing");
        let reply = ask(e, "b", &again, 48)?.1;
        let seen = Seen { reused, reply, drafts };
        if reused != 3696 { problems.push(format!("after {name}: reused {reused} of 3696 tokens")); }
        let Some(alone) = &alone else { alone = Some(seen); continue };
        let changed = seen.drafts.iter().zip(&alone.drafts).filter(|(a, b)| a != b).count();
        println!("  After another conversation ({name}): {changed} of {} proposals and {} differ", seen.drafts.len(),
            if seen.reply == alone.reply { "no token of the reply".to_string() } else { format!("the reply from token {:?}", first_difference(&seen.reply, &alone.reply)) });
        if seen != *alone { problems.push(format!("the conversation before ({name}) changes {changed} proposals of the drafter, or the reply")); }
    }
    Ok(())
}

/// With room for no conversation in RAM, for almost one, for one and for two.
fn little_room(e: &mut GlimmerEngine, facts: &[u32], problems: &mut Vec<String>) -> Result<()> {
    let texts: Vec<Vec<u32>> = ["Red giraffes gallop over the mountains, ", "Seven grey owls sat on a wire, "].iter()
        .map(|t| Ok(e.tokenizer.encode_plain(&t.repeat(512))?[..512].to_vec())).collect::<Result<_>>()?;
    let [first, second, third] = [&texts[0][..], &texts[1][..], &facts[..512]];
    // The same requests without anything in between.
    start_over(e);
    let cold = ask(e, "first", first, 24)?;
    start_over(e);
    ask(e, "first", first, 1)?;
    let warm = ask(e, "first", first, 24)?;
    ensure!((cold.0, warm.0) == (0, 511), "the comparison itself reused {} and {} tokens", cold.0, warm.0);
    start_over(e);
    ask(e, "first", first, 1)?;
    ask(e, "second", second, 1)?;
    let one = e.kv.parked.get("first").context("the first conversation was not kept")?.len_bytes();
    for (name, room, others, kept) in [
        ("no conversation", 0, 1, 0), ("almost one", one - 1, 1, 0), ("one", one, 1, 1), ("two", 2 * one, 1, 2),
        // Two are kept when the third is active, and the one that was used longest ago is needed next.
        ("one of three", one, 2, 0), ("two of three", 2 * one, 2, 2), ("three", 3 * one, 2, 3),
    ] {
        start_over(e);
        e.kv.max_parked_bytes = room;
        ask(e, "first", first, 1)?;
        for (slot, text) in [("second", second), ("third", third)].into_iter().take(others) { ask(e, slot, text, 1)?; }
        let had = e.kv.parked.contains_key("first");
        let got = match ask(e, "first", first, 24) {
            Ok(got) => got,
            Err(err) => { problems.push(format!("with room for {name}, the first conversation fails: {err:#}")); continue }
        };
        let bytes: usize = e.kv.parked.values().map(|p| p.len_bytes()).sum();
        println!("  Room for {name}: reused {} tokens, {} kept", got.0, e.kv.parked.len());
        if had != (kept > 0) || got != if had { warm.clone() } else { cold.clone() } {
            problems.push(format!("with room for {name}, the first conversation reused {} tokens, or its reply changed", got.0));
        }
        if had && e.kv.parked.len() != kept || bytes > room { problems.push(format!("with room for {name}, {} conversations are kept ({bytes} bytes)", e.kv.parked.len())); }
    }
    Ok(())
}
