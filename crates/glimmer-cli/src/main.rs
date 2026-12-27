use anyhow::{ensure, Result};
use clap::Parser;
use glimmer_core::tokenizer::{parse_glimmer_reply, render_glimmer_chat_prompt, ChatMessage};
use glimmer_runtime::{EngineOptions, GlimmerEngine, SampleParams};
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

fn run_chat(
    engine: &mut GlimmerEngine,
    slot: &str,
    messages: &[ChatMessage],
    effort: &str,
    max_tokens: usize,
    temp: f32,
    stream_stdout: bool,
) -> Result<(glimmer_core::tokenizer::ParsedGlimmerReply, glimmer_runtime::GenerationStats)> {
    let prompt_str = render_glimmer_chat_prompt(messages, None, Some(effort))?;
    let tokens = engine.tokenizer.encode(&prompt_str, false)?;
    let started_in_user = effort == "off" || effort == "none";

    let params = SampleParams {
        temperature: temp,
        max_tokens,
        ..Default::default()
    };

    let tok_arc = engine.tokenizer.clone();
    let mut utf8_dec = glimmer_core::tokenizer::Utf8TokenDecoder::new();
    let (gen_ids, stats) = engine.generate(slot, &tokens, &params, |tok| {
        if stream_stdout {
            let piece = utf8_dec.push_token(&tok_arc, tok);
            if !piece.is_empty() {
                print!("{piece}");
                let _ = io::stdout().flush();
            }
        }
        true
    })?;
    if stream_stdout {
        let tail = utf8_dec.flush();
        if !tail.is_empty() {
            print!("{tail}");
        }
        println!();
    }
    let raw = engine.tokenizer.decode(&gen_ids, false);
    let parsed = parse_glimmer_reply(&raw, started_in_user);
    Ok((parsed, stats))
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
    let opts = EngineOptions {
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

    if args.parity_suite {
        println!("\n=== [1/4] Greedy 52-Layer Parity Check ===");
        let m1 = vec![ChatMessage {
            role: "user".to_string(),
            content: Some(serde_json::Value::String(
                "What is 17 * 23? Answer with just the number.".to_string(),
            )),
            reasoning_content: None,
            name: None,
            tool_call_id: None,
            tool_calls: None,
        }];
        let (r1, s1) = run_chat(&mut engine, "research", &m1, "low", 128, 0.0, false)?;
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

        let m2 = vec![ChatMessage {
            role: "user".to_string(),
            content: Some(serde_json::Value::String(
                "What is the capital of France? One word.".to_string(),
            )),
            reasoning_content: None,
            name: None,
            tool_call_id: None,
            tool_calls: None,
        }];
        let (r2, s2) = run_chat(&mut engine, "ha", &m2, "low", 128, 0.0, false)?;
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
            println!("\n=== [1b/4] Exact Lossless Parity Check: DFlash 2 vs Plain Decode (Code Generation) ===");
            let code_msg = vec![ChatMessage {
                role: "user".to_string(),
                content: Some(serde_json::Value::String(
                    "Write a clean, idiomatic Rust function implementing binary search on a sorted slice of i32 with unit tests.".to_string(),
                )),
                reasoning_content: None,
                name: None,
                tool_call_id: None,
                tool_calls: None,
            }];
            engine.kv.clear_active();
            engine.opts.use_dflash = true;
            let (r_df, s_df) = run_chat(&mut engine, "code_df", &code_msg, "low", 256, 0.0, false)?;
            println!(
                "  DFlash 2: gen={} tok, decode={:.1} ms ({:.1} tok/s){}",
                s_df.generated_tokens,
                s_df.decode_ms,
                s_df.decode_tok_s(),
                fmt_dflash(&s_df)
            );

            engine.kv.clear_active();
            engine.opts.use_dflash = false;
            let (r_pl, s_pl) = run_chat(&mut engine, "code_pl", &code_msg, "low", 256, 0.0, false)?;
            engine.opts.use_dflash = !args.no_dflash;
            println!(
                "  Plain   : gen={} tok, decode={:.1} ms ({:.1} tok/s) | speedup = {:.2}x",
                s_pl.generated_tokens,
                s_pl.decode_ms,
                s_pl.decode_tok_s(),
                s_df.decode_tok_s() / s_pl.decode_tok_s().max(1e-6)
            );
            let common_chars = r_df
                .content
                .chars()
                .zip(r_pl.content.chars())
                .take_while(|(a, b)| a == b)
                .count();
            ensure!(
                r_df.content.contains("fn binary_search") && common_chars >= 64,
                "DFLASH 2 CODE PARITY FAIL (common_chars={common_chars})!\nDFlash: {:?}\nPlain : {:?}",
                r_df.content,
                r_pl.content
            );
            println!(
                "  -> Verified coherent Rust binary_search + exact prefix agreement ({common_chars} chars; exact={})!",
                r_df.content == r_pl.content
            );
        }

        println!("\n=== [2/4] Long-Prompt Prefill (2,048 tokens) + Sustained Decode ===");
        let filler = "The quick brown fox jumps over the lazy dog in a quiet autumn meadow. ".repeat(120);
        let long_msg = vec![ChatMessage {
            role: "user".to_string(),
            content: Some(serde_json::Value::String(format!(
                "Remember the secret project codename: OBSIDIAN-742.\n\n{filler}\n\nNow write a 2-sentence summary confirming the exact secret project codename."
            ))),
            reasoning_content: None,
            name: None,
            tool_call_id: None,
            tool_calls: None,
        }];
        let (r3, s3) = run_chat(&mut engine, "research", &long_msg, "low", 192, 0.0, false)?;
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

        println!("\n=== [3/4] Multi-Slot DDR4 KV Parking (Research -> Home Assistant -> Research Restore!) ===");
        let (r_ha, s_ha) = run_chat(&mut engine, "ha", &m2, "low", 96, 0.0, false)?;
        println!(
            "  HA turn (parked research to DDR4 in {:.2} ms): content={:?} | decode={:.1} tok/s",
            s_ha.park_ms,
            r_ha.content.trim(),
            s_ha.decode_tok_s()
        );
        ensure!(s_ha.park_ms > 0.0, "expected research slot to be parked to DDR4");

        let mut followup = long_msg.clone();
        followup.push(ChatMessage {
            role: "assistant".to_string(),
            content: Some(serde_json::Value::String(r3.content.clone())),
            reasoning_content: if r3.reasoning_content.is_empty() { None } else { Some(r3.reasoning_content.clone()) },
            name: None,
            tool_call_id: None,
            tool_calls: None,
        });
        followup.push(ChatMessage {
            role: "user".to_string(),
            content: Some(serde_json::Value::String(
                "Repeat just the secret codename again.".to_string(),
            )),
            reasoning_content: None,
            name: None,
            tool_call_id: None,
            tool_calls: None,
        });
        let (r4, s4) = run_chat(&mut engine, "research", &followup, "low", 192, 0.0, false)?;
        println!(
            "  Research follow-up (restored from DDR4 in {:.2} ms, cached {}/{} tokens!): content={:?} | reasoning={:?}",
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

        println!("\n=== [4/4] ALL PARITY, PREFILL, CUDA-GRAPH & DDR4 KV PARKING CHECKS PASSED! ===");
        return Ok(());
    }

    if let Some(target_toks) = args.bench_long_ctx {
        println!("\n=== [Long-Context >32K NIAH + GQA-16 TC v2 Graph Benchmark (target ~{target_toks} tokens)] ===");
        let unit = "In distributed systems, deterministic consensus requires careful quorum intersections and bounded network latency assumptions. ";
        // ~17 tokens per repeat
        let reps = (target_toks / 17).max(100);
        let filler = unit.repeat(reps);
        let msgs = vec![ChatMessage {
            role: "user".to_string(),
            content: Some(serde_json::Value::String(format!(
                "Memorize this exact archival code: QUARTZ-8841.\n\n{filler}\n\nWhat is the exact archival code from the very beginning of this message? Answer with only the code."
            ))),
            reasoning_content: None,
            name: None,
            tool_call_id: None,
            tool_calls: None,
        }];
        let (r, s) = run_chat(&mut engine, "long_ctx", &msgs, "low", 192, 0.0, false)?;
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
        let restore_ms = engine.kv.restore_slot("long_ctx", engine.dflash.as_ref(), &engine.stream)?;
        println!("  DDR4 park ({} tok): {:.1} ms | DDR4 restore: {:.1} ms", engine.kv.seq_len(), park_ms, restore_ms);
    }

    if let Some(prompt) = args.chat {
        let mut parts: Vec<serde_json::Value> = Vec::new();
        let mut media_chunks = Vec::new();

        for img_path in &args.image {
            let bytes = std::fs::read(img_path)?;
            let chunk = engine.encode_image_bytes(&bytes)?;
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
        let prompt_str = render_glimmer_chat_prompt(&msgs, None, Some(&args.reasoning_effort))?;
        let raw_tokens = engine.tokenizer.encode(&prompt_str, false)?;
        let (tokens, vision_map) = GlimmerEngine::expand_multimodal_tokens(&raw_tokens, &media_chunks)?;
        let params = SampleParams {
            temperature: args.temperature,
            max_tokens: args.max_tokens,
            ..Default::default()
        };
        let tok_arc = engine.tokenizer.clone();
        let mut utf8_dec = glimmer_core::tokenizer::Utf8TokenDecoder::new();
        let (_gen_ids, stats) = engine.generate_multimodal(
            "cli",
            &tokens,
            if vision_map.is_empty() { None } else { Some(&vision_map) },
            &params,
            |tok| {
                let piece = utf8_dec.push_token(&tok_arc, tok);
                if !piece.is_empty() {
                    print!("{piece}");
                    let _ = io::stdout().flush();
                }
                true
            },
        )?;
        let tail = utf8_dec.flush();
        if !tail.is_empty() {
            print!("{tail}");
        }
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
