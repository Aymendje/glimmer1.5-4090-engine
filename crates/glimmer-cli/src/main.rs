mod decisions;
mod drafts;
mod paged;
mod prefill;

use anyhow::{ensure, Result};
use clap::Parser;
use glimmer_core::tokenizer::{ChatMessage, GlimmerStreamParser, ParsedGlimmerReply, StreamDelta, EOT_ID};
use glimmer_runtime::{DecodedImage, EngineOptions, GenerationStats, GlimmerEngine, SampleParams};
use std::io::{self, Write};
use std::path::PathBuf;

#[derive(Parser, Debug)]
#[command(name = "glimmer-cli", about = "Muse Glimmer 1.5 sm_89 inference CLI & parity harness")]
struct Args {
    /// Directory containing Muse-Glimmer-1.5 *.gguf, *.exl3/, and tokenizer/
    #[arg(long)]
    model_dir: PathBuf,

    /// Maximum context length to allocate in Global Planar-uint4 KV cache (default 1M)
    #[arg(long, default_value_t = 1_048_576)]
    max_ctx: usize,

    /// Prefill micro-batch size
    #[arg(long, default_value_t = 512)]
    ubatch: usize,

    /// Run built-in parity, CUDA Graph, prefill & DDR4 multi-slot KV parking verification suite
    #[arg(long)]
    parity_suite: bool,

    /// Compare paged serving paths with eager plain token IDs (requires a GPU and DFlash).
    #[arg(long, conflicts_with_all = ["paged_benchmark", "parity_suite", "no_dflash", "swa_q8"])]
    paged_parity: bool,

    /// Write constrained replies with the real model, and check every token choice against the definition.
    #[arg(long, conflicts_with_all = ["paged_parity", "paged_benchmark", "parity_suite", "no_dflash"])]
    check_decisions: bool,

    /// Compare the scores of drafts that are known to be right with plain decoding (needs a GPU)
    #[arg(long, conflicts_with_all = ["check_decisions", "paged_parity", "paged_benchmark", "parity_suite", "no_dflash", "swa_q8"])]
    check_drafts: bool,

    /// Compare what the model predicts in this text with fast (FP16) and with FP32 sums while reading it (needs a GPU)
    #[arg(long, value_name = "FILE", conflicts_with_all = ["check_drafts", "check_decisions", "paged_parity", "paged_benchmark", "parity_suite"])]
    check_prefill: Option<PathBuf>,

    /// Benchmark paged decode with warmup and JSONL measurements.
    #[arg(long, conflicts_with = "parity_suite")]
    paged_benchmark: bool,

    /// 0 runs the parity matrix or a solo benchmark. Otherwise the number of replies, up to 16.
    #[arg(long, default_value_t = 0)]
    paged_batch: usize,

    /// Override prompt length in tokens. Uses repeated source text for padding.
    #[arg(long, default_value_t = 0)]
    paged_prompt_tokens: usize,

    /// Force a restored prefix of this many tokens (a multiple of 64).
    #[arg(long, requires = "paged_prompt_tokens")]
    paged_prefix_tokens: Option<usize>,

    /// Also compare the replies without drafts in every parity case, not only after a difference. Takes half as long again.
    #[arg(long, requires = "paged_parity")]
    paged_controls: bool,

    #[arg(long, default_value_t = 3)]
    repeats: usize,

    #[arg(long, default_value_t = 42)]
    seed: u64,

    #[arg(long, default_value_t = 20)]
    top_k: usize,

    #[arg(long, default_value_t = 0.9)]
    top_p: f32,

    /// Report a DFlash 2 / plain decoding difference in the parity suite instead of failing on it
    #[arg(long)]
    allow_parity_drift: bool,

    /// Single user chat message (rendered with Muse Glimmer 1.5 chat template)
    #[arg(long)]
    chat: Option<String>,

    /// Reasoning effort (off, low, medium, high, xhigh)
    #[arg(long, default_value = "low")]
    reasoning_effort: String,

    /// Max tokens to generate
    #[arg(long, default_value_t = 96)]
    max_tokens: usize,

    /// Sampling temperature (0.0 = greedy argmax)
    #[arg(long, default_value_t = 0.0)]
    temperature: f32,

    /// Disable CUDA Graphs (for A/B timing comparison)
    #[arg(long)]
    no_cuda_graph: bool,

    /// Disable DFlash 2 block speculative decoding
    #[arg(long)]
    no_dflash: bool,

    /// DFlash 2 bilinear selector cumulative probability cutoff (0.0 = offer all 15 draft tokens)
    #[arg(long, default_value_t = 0.0)]
    dflash_min_p: f32,

    /// Keep exact FP16 cuBLAS FFN prefill enabled (default ON; accepted for compatibility)
    #[arg(long)]
    exact_prefill: bool,

    /// Opt in to INT8 cuBLAS FFN prefill (faster long prefill, lower precision)
    #[arg(long)]
    int8_ffn_prefill: bool,

    /// Optional image file(s) to attach to --chat (PNG, JPEG, WebP, GIF, BMP)
    #[arg(long)]
    image: Vec<PathBuf>,

    /// Optional video file(s) to attach to --chat (MP4, WebM, MOV, MKV via ffmpeg)
    #[arg(long)]
    video: Vec<PathBuf>,

    /// Maximum frames to sample per video (default 32, up to 600)
    #[arg(long, default_value_t = 32)]
    video_max_frames: usize,

    /// Target FPS for video sampling (default 1.0)
    #[arg(long, default_value_t = 1.0)]
    video_fps: f32,

    /// Maximum vision tokens per still image (64..=4096; 4096 = max native ~185 DPI Letter OCR)
    #[arg(long, default_value_t = 4096)]
    image_max_tokens: usize,

    /// Optional long-context NIAH + GQA-16 TC decode benchmark (e.g. 40000 to trigger >32K v2 TC graph)
    #[arg(long)]
    bench_long_ctx: Option<usize>,

    /// Quantize SWA KV ring buffers to Q8_0 (51.8 MiB/slot vs 97.5 MiB/slot F16)
    #[arg(long)]
    swa_q8: bool,
}

struct ChatRun {
    reply: ParsedGlimmerReply,
    tokens: Vec<u32>,
    stats: GenerationStats,
}

fn user_message(text: &str) -> ChatMessage {
    ChatMessage {
        role: "user".to_string(),
        content: Some(serde_json::Value::String(text.to_string())),
        reasoning_content: None,
        name: None,
        tool_call_id: None,
        tool_calls: None,
    }
}

/// Generate a reply, using the same prompt renderer and parser as the server.
fn run_chat(
    engine: &mut GlimmerEngine,
    slot: &str,
    messages: &[ChatMessage],
    effort: &str,
    max_tokens: usize,
) -> Result<ChatRun> {
    let (tokens, _) = engine.tokenizer.encode_glimmer_chat_prompt(messages, None, Some(effort), None, false)?;
    let params = SampleParams { temperature: 0.0, max_tokens, ..Default::default() };
    let tokenizer = engine.tokenizer.clone();
    let mut parser = GlimmerStreamParser::new(effort == "off" || effort == "none");
    let (tokens, stats) = engine.generate(slot, &tokens, &params, |tok| {
        parser.push_token_id(tok, &tokenizer);
        true
    })?;
    parser.flush_all();
    Ok(ChatRun { reply: parser.finalize(), tokens, stats })
}

/// How the plain model scores two tokens after a prompt and the start of its reply, decoding token by token and
/// reading the same text at once. Almost equal scores are a tie that rounding decides.
fn print_scores(engine: &mut GlimmerEngine, messages: &[ChatMessage], start: &[u32], ids: [u32; 2]) -> Result<()> {
    let (prompt, _) = engine.tokenizer.encode_glimmer_chat_prompt(messages, None, Some("low"), None, false)?;
    let drafting = std::mem::replace(&mut engine.opts.use_dflash, false);
    for (how, prompt, max_tokens) in
        [("decoding", prompt.clone(), start.len() + 1), ("reading", [&prompt[..], start].concat(), 1)] {
        engine.kv.clear_active();
        let params = SampleParams { temperature: 0.0, max_tokens, ..Default::default() };
        let (reply, _) = engine.generate("scores", &prompt, &params, |_| true)?;
        let same = max_tokens == 1 || reply.get(..start.len()) == Some(start);
        let scores = engine.last_scores()?;
        println!("  Plain scores after the common start, {how}: {} has {:.5}, {} has {:.5}{}", ids[0], scores[ids[0] as usize],
            ids[1], scores[ids[1] as usize], if same { "" } else { " (after another start)" });
    }
    engine.opts.use_dflash = drafting;
    Ok(())
}

/// Position of the first token where two replies differ, or `None` if they are the same.
fn first_difference(a: &[u32], b: &[u32]) -> Option<usize> {
    let common = a.iter().zip(b).take_while(|(x, y)| x == y).count();
    (common < a.len().max(b.len())).then_some(common)
}

/// Print reply text as it arrives: the answer to stdout, reasoning to stderr.
/// The last line of the parity suite. `drifted` lists the differences that `--allow-parity-drift` let pass.
fn suite_result(drifted: &[String]) -> String {
    match drifted.len() {
        0 => "ALL PARITY, PREFILL, CUDA-GRAPH & DDR4 KV PARKING CHECKS PASSED!".into(),
        n => format!("NO STRICT PARITY: {n} allowed difference{} ({}). The other checks passed.", if n == 1 { "" } else { "s" }, drifted.join("; ")),
    }
}

fn print_deltas(deltas: Vec<StreamDelta>) {
    for d in deltas {
        match d {
            StreamDelta::Content(t) => {
                print!("{t}");
                let _ = io::stdout().flush();
            }
            StreamDelta::Reasoning(t) => eprint!("{t}"),
            StreamDelta::ToolCall { arguments, .. } => eprint!("{arguments}"),
        }
    }
}

fn fmt_dflash(s: &glimmer_runtime::GenerationStats) -> String {
    if s.dflash_steps > 0 {
        format!(
            " | dflash: {:.2} tok/step ({}/{} = {:.1}% acc, draft={:.1}ms, verify={:.1}ms)",
            s.dflash_tokens_per_step(),
            s.dflash_accepted,
            s.dflash_drafted,
            s.dflash_accept_rate() * 100.0,
            s.dflash_draft_ms,
            s.dflash_verify_ms
        )
    } else {
        String::new()
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    let paged = args.paged_parity || args.paged_benchmark || args.check_decisions || args.check_drafts || args.check_prefill.is_some();
    let opts = EngineOptions {
        max_batch: if paged { 16 } else { 1 },
        // With a gated sidecar this path never continues from a cache, which the parity suite has to check.
        use_abl: !paged && !args.parity_suite,
        dflash_tree: !std::env::var("GLIMMER_DFLASH_TREE")
            .is_ok_and(|v| v == "0" || v.eq_ignore_ascii_case("false")),
        dflash_tree_branch: std::env::var("GLIMMER_DFLASH_TREE_BRANCH").ok()
            .and_then(|v| v.parse().ok()).unwrap_or(4usize).clamp(1, 16),
        draft_vocab: std::env::var("GLIMMER_DRAFT_VOCAB").ok()
            .and_then(|v| v.parse().ok()).unwrap_or(0),
        max_ctx: args.max_ctx,
        ubatch: args.ubatch,
        int8_ffn_prefill: args.int8_ffn_prefill && !args.exact_prefill,
        use_cuda_graphs: !args.no_cuda_graph,
        use_dflash: !args.no_dflash,
        dflash_min_p: args.dflash_min_p,
        image_max_tokens: args.image_max_tokens,
        swa_q8: args.swa_q8,
        ..EngineOptions::default()
    };

    let mut engine = GlimmerEngine::load(&args.model_dir, opts)?;
    if args.check_decisions { return decisions::run(&mut engine, &args); }
    if args.check_drafts { return drafts::run(&mut engine, &args); }
    if args.check_prefill.is_some() { return prefill::run(&mut engine, &args); }
    if paged { return paged::run(&mut engine, &args); }

    if args.parity_suite {
        let mut drifted = Vec::new();
        println!("\n=== [1/4] Greedy 52-Layer Parity Check ===");
        let m1 = vec![user_message("What is 17 * 23? Answer with just the number.")];
        let ChatRun { reply: r1, stats: s1, .. } = run_chat(&mut engine, "long", &m1, "low", 128)?;
        println!(
            "  Prompt 1 (17*23): content={:?} | reasoning={:?}\n    prompt={} tok, gen={} tok, prefill={:.1} ms ({:.0} tok/s), decode={:.1} ms ({:.1} tok/s){}",
            r1.content.trim(),
            r1.reasoning_content.trim(),
            s1.prompt_tokens,
            s1.generated_tokens,
            s1.prefill_ms,
            s1.prefill_tok_s(),
            s1.decode_ms,
            s1.decode_tok_s(),
            fmt_dflash(&s1)
        );
        ensure!(
            r1.content.contains("391"),
            "PARITY FAIL: expected '391' in content, got {:?}",
            r1.content
        );

        let m2 = vec![user_message("What is the capital of France? One word.")];
        let ChatRun { reply: r2, stats: s2, .. } = run_chat(&mut engine, "short", &m2, "low", 128)?;
        println!(
            "  Prompt 2 (France): content={:?} | reasoning={:?}\n    prompt={} tok, gen={} tok, prefill={:.1} ms ({:.0} tok/s), decode={:.1} ms ({:.1} tok/s){}",
            r2.content.trim(),
            r2.reasoning_content.trim(),
            s2.prompt_tokens,
            s2.generated_tokens,
            s2.prefill_ms,
            s2.prefill_tok_s(),
            s2.decode_ms,
            s2.decode_tok_s(),
            fmt_dflash(&s2)
        );
        ensure!(
            r2.content.contains("Paris"),
            "PARITY FAIL: expected 'Paris' in content, got {:?}",
            r2.content
        );

        if engine.dflash.is_some() {
            println!("\n=== [1b/4] DFlash 2 vs Plain Decode, Token by Token (Code Generation) ===");
            let code_msg = vec![user_message("Write a clean, idiomatic Rust function implementing binary search on a sorted slice of i32 with unit tests.")];
            engine.kv.clear_active();
            engine.opts.use_dflash = true;
            let ChatRun { reply: r_df, stats: s_df, tokens: t_df } = run_chat(&mut engine, "code_df", &code_msg, "low", 256)?;
            println!(
                "  DFlash 2: gen={} tok, decode={:.1} ms ({:.1} tok/s){}",
                s_df.generated_tokens,
                s_df.decode_ms,
                s_df.decode_tok_s(),
                fmt_dflash(&s_df)
            );

            engine.kv.clear_active();
            engine.opts.use_dflash = false;
            let ChatRun { reply: r_pl, stats: s_pl, tokens: t_pl } = run_chat(&mut engine, "code_pl", &code_msg, "low", 256)?;
            engine.opts.use_dflash = !args.no_dflash;
            println!(
                "  Plain   : gen={} tok, decode={:.1} ms ({:.1} tok/s) | speedup = {:.2}x",
                s_pl.generated_tokens,
                s_pl.decode_ms,
                s_pl.decode_tok_s(),
                s_df.decode_tok_s() / s_pl.decode_tok_s().max(1e-6)
            );
            ensure!(
                r_df.content.contains("fn binary_search"),
                "DFLASH 2 CODE FAIL: no binary_search in {:?}",
                r_df.content
            );
            match first_difference(&t_df, &t_pl) {
                None => println!("  -> Identical: all {} tokens match plain decoding", t_pl.len()),
                Some(at) => {
                    let report = format!(
                        "token {at} of {} differs (DFlash 2 {:?}, plain {:?})\nDFlash: {:?}\nPlain : {:?}",
                        t_pl.len(),
                        t_df.get(at),
                        t_pl.get(at),
                        r_df.content,
                        r_pl.content
                    );
                    let ids = [t_df.get(at), t_pl.get(at)].map(|id| id.copied().unwrap_or(EOT_ID));
                    print_scores(&mut engine, &code_msg, &t_pl[..at], ids)?;
                    ensure!(args.allow_parity_drift, "DFLASH 2 PARITY FAIL: {report}");
                    println!("  -> WARNING (--allow-parity-drift): {report}");
                    drifted.push(format!("DFlash 2 against plain decoding, from token {at}"));
                }
            }
        }

        println!("\n=== [2/4] Long-Prompt Prefill (2,048 tokens) + Sustained Decode ===");
        let filler = "The quick brown fox jumps over the lazy dog in a quiet autumn meadow. ".repeat(120);
        let long_msg = vec![user_message(&format!(
                "Remember the secret project codename: OBSIDIAN-742.\n\n{filler}\n\nNow write a 2-sentence summary confirming the exact secret project codename."
            ))];
        let ChatRun { reply: r3, stats: s3, .. } = run_chat(&mut engine, "long", &long_msg, "low", 192)?;
        println!(
            "  Long NIAH reply: content={:?}\n    prompt={} tok (cached={}), gen={} tok, prefill={:.1} ms ({:.0} tok/s), decode={:.1} ms ({:.1} tok/s){}",
            r3.content.trim(),
            s3.prompt_tokens,
            s3.cached_tokens,
            s3.generated_tokens,
            s3.prefill_ms,
            s3.prefill_tok_s(),
            s3.decode_ms,
            s3.decode_tok_s(),
            fmt_dflash(&s3)
        );
        ensure!(
            r3.content.contains("OBSIDIAN-742"),
            "NIAH FAIL: expected OBSIDIAN-742 in reply, got {:?}",
            r3.content
        );

        println!("\n=== [3/4] Multi-Slot DDR4 KV Parking (Long Chat -> Short Chat -> Long Chat Restore!) ===");
        let ChatRun { reply: r_short, stats: s_short, .. } = run_chat(&mut engine, "short", &m2, "low", 96)?;
        println!(
            "  Short chat (parked the long one to DDR4 in {:.2} ms): content={:?} | decode={:.1} tok/s",
            s_short.park_ms,
            r_short.content.trim(),
            s_short.decode_tok_s()
        );
        ensure!(s_short.park_ms > 0.0, "expected the long chat to be parked to DDR4");

        let mut followup = long_msg.clone();
        followup.push(ChatMessage {
            role: "assistant".to_string(),
            content: Some(serde_json::Value::String(r3.content.clone())),
            reasoning_content: if r3.reasoning_content.is_empty() { None } else { Some(r3.reasoning_content.clone()) },
            name: None,
            tool_call_id: None,
            tool_calls: None,
        });
        followup.push(user_message("Repeat just the secret codename again."));
        let ChatRun { reply: r4, stats: s4, .. } = run_chat(&mut engine, "long", &followup, "low", 192)?;
        println!(
            "  Long-chat follow-up (restored from DDR4 in {:.2} ms, cached {}/{} tokens!): content={:?} | reasoning={:?}",
            s4.restore_ms,
            s4.cached_tokens,
            s4.prompt_tokens,
            r4.content.trim(),
            r4.reasoning_content.trim()
        );
        ensure!(s4.restore_ms > 0.0 && s4.cached_tokens > 1000, "expected DDR4 restore + prefix reuse");
        ensure!(
            r4.content.contains("OBSIDIAN-742"),
            "DDR4 RESTORE PARITY FAIL: got content={:?}, reasoning={:?}",
            r4.content,
            r4.reasoning_content
        );

        println!("\n=== [3b/4] Rewinding Twice Past What the Sliding Window Still Holds ===");
        let facts: String = (0..600).map(|i| format!("Box {i} holds {} marbles. ", (i * 7919 + 13) % 997)).collect();
        let facts = engine.tokenizer.encode_plain(&facts)?;
        ensure!(facts.len() >= 4096, "the text is too short for this check");
        let ending = engine.tokenizer.encode_plain("\nIn short, the last three boxes above hold")?;
        let prompt = |same: usize| [&facts[..same], &ending[..]].concat();
        let one = SampleParams { max_tokens: 1, ..Default::default() };
        let some = SampleParams { max_tokens: 48, ..Default::default() };
        engine.kv.clear_active();
        engine.kv.parked.clear();
        engine.generate("rewind", &facts[..4096], &one, |_| true)?;
        let (_, once) = engine.generate("rewind", &prompt(3696), &one, |_| true)?;
        ensure!(once.cached_tokens == 3696, "the first rewind still has its rows, but reused {}", once.cached_tokens);
        let (warm, twice) = engine.generate("rewind", &prompt(3296), &some, |_| true)?;
        // It goes back past what the ring still holds, so nothing may be reused. Allowing drift doesn't allow this.
        ensure!(twice.cached_tokens == 0, "the second rewind reused {} tokens whose rows are gone", twice.cached_tokens);
        engine.kv.clear_active();
        engine.kv.parked.clear();
        let (cold, _) = engine.generate("rewind", &prompt(3296), &some, |_| true)?;
        println!("  Reused {} tokens, then {}: {:?}", once.cached_tokens, twice.cached_tokens, engine.tokenizer.decode(&cold, true));
        if let Some(at) = first_difference(&warm, &cold) {
            let warm = engine.tokenizer.decode(&warm, true);
            ensure!(args.allow_parity_drift, "REWIND FAIL: token {at} differs from a fresh start: {warm:?}");
            println!("  -> WARNING (--allow-parity-drift): token {at} differs from a fresh start: {warm:?}");
            drifted.push(format!("rewinding against a fresh start, from token {at}"));
        }

        println!("\n=== [4/4] {} ===", suite_result(&drifted));
        return Ok(());
    }

    if let Some(target_toks) = args.bench_long_ctx {
        println!("\n=== [Long-Context >32K NIAH + GQA-16 TC v2 Graph Benchmark (target ~{target_toks} tokens)] ===");
        let unit = "In distributed systems, deterministic consensus requires careful quorum intersections and bounded network latency assumptions. ";
        // ~17 tokens per repeat
        let reps = (target_toks / 17).max(100);
        let filler = unit.repeat(reps);
        let msgs = vec![user_message(&format!(
                "Memorize this exact archival code: QUARTZ-8841.\n\n{filler}\n\nWhat is the exact archival code from the very beginning of this message? Answer with only the code."
            ))];
        let ChatRun { reply: r, stats: s, .. } = run_chat(&mut engine, "long_ctx", &msgs, "low", 192)?;
        println!(
            "  Long-ctx NIAH ({} prompt tokens): content={:?}\n    prefill={:.1} ms ({:.0} tok/s) | decode ({} tok)={:.1} ms ({:.1} tok/s){}",
            s.prompt_tokens,
            r.content.trim(),
            s.prefill_ms,
            s.prefill_tok_s(),
            s.generated_tokens,
            s.decode_ms,
            s.decode_tok_s(),
            fmt_dflash(&s)
        );
        ensure!(
            r.content.contains("QUARTZ-8841"),
            "LONG-CTX NIAH FAIL: got content={:?}, reasoning={:?}",
            r.content,
            r.reasoning_content
        );
        let park_ms = engine.kv.park_active("long_ctx", engine.dflash.as_ref(), &engine.stream)?;
        let restore_ms = engine.kv.restore_slot("long_ctx", engine.dflash.as_mut(), &engine.stream)?;
        println!("  DDR4 park ({} tok): {:.1} ms | DDR4 restore: {:.1} ms", engine.kv.seq_len(), park_ms, restore_ms);
    }

    if let Some(prompt) = args.chat {
        let mut parts: Vec<serde_json::Value> = Vec::new();
        let mut media_chunks = Vec::new();

        for img_path in &args.image {
            let bytes = std::fs::read(img_path)?;
            let chunk = engine.encode_image(&DecodedImage::decode(&bytes)?)?;
            media_chunks.push(chunk);
            parts.push(serde_json::json!({"type": "image"}));
        }
        for vid_path in &args.video {
            let bytes = std::fs::read(vid_path)?;
            let vchunks = engine.encode_video_bytes(&bytes, args.video_max_frames, args.video_fps, 0.25)?;
            let n = vchunks.len();
            for (ci, vc) in vchunks.into_iter().enumerate() {
                parts.push(serde_json::json!({
                    "type": "video",
                    "chunk": ci,
                    "chunks": n,
                    "time": format!("{:.1}", vc.time_s)
                }));
                media_chunks.push(vc);
            }
        }
        parts.push(serde_json::json!({"type": "text", "text": prompt}));

        let msgs = vec![ChatMessage {
            role: "user".to_string(),
            content: Some(if media_chunks.is_empty() {
                serde_json::Value::String(prompt)
            } else {
                serde_json::Value::Array(parts)
            }),
            reasoning_content: None,
            name: None,
            tool_call_id: None,
            tool_calls: None,
        }];
        let effort = args.reasoning_effort.as_str();
        let (raw_tokens, _) = engine.tokenizer.encode_glimmer_chat_prompt(&msgs, None, Some(effort), None, false)?;
        let (tokens, vision_map) = GlimmerEngine::expand_multimodal_tokens(&raw_tokens, &media_chunks)?;
        let params = SampleParams {
            temperature: args.temperature,
            seed: args.seed,
            top_k: args.top_k,
            top_p: args.top_p,
            ze_position: glimmer_runtime::zero_entropy::enabled().then_some(0),
            max_tokens: args.max_tokens,
            ..Default::default()
        };
        let tok_arc = engine.tokenizer.clone();
        let mut parser = GlimmerStreamParser::new(effort == "off" || effort == "none");
        let (_gen_ids, stats) = engine.generate_multimodal(
            "cli",
            &tokens,
            if vision_map.is_empty() { None } else { Some(&vision_map) },
            &params,
            |tok| {
                print_deltas(parser.push_token_id(tok, &tok_arc));
                true
            },
        )?;
        print_deltas(parser.flush_all());
        println!();
        eprintln!(
            "\n[stats] prompt={} (cached={}) prefill={:.1}ms ({:.0} tok/s) | gen={} decode={:.1}ms ({:.1} tok/s){}",
            stats.prompt_tokens,
            stats.cached_tokens,
            stats.prefill_ms,
            stats.prefill_tok_s(),
            stats.generated_tokens,
            stats.decode_ms,
            stats.decode_tok_s(),
            fmt_dflash(&stats)
        );
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allowed_drift_shows_in_the_last_line_of_the_suite() {
        assert!(suite_result(&[]).contains("PASSED"));
        let two = suite_result(&["one".into(), "two".into()]);
        assert!(two.contains("NO STRICT PARITY: 2 allowed differences (one; two)") && !two.contains("PASSED"), "{two}");
    }

    #[test]
    fn a_reply_that_stops_early_is_a_difference() {
        assert_eq!(first_difference(&[1, 2, 3], &[1, 2, 3]), None);
        assert_eq!(first_difference(&[1, 2, 3], &[1, 9, 3]), Some(1));
        assert_eq!(first_difference(&[1, 2], &[1, 2, 3]), Some(2));
        assert_eq!(first_difference(&[], &[]), None);
    }
}
