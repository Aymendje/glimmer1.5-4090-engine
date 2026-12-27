use anyhow::{bail, Context, Result};
use base64::Engine as _;
use glimmer_core::json_fsm::SchemaNode;
use glimmer_core::tokenizer::{
    extract_tool_param_types, strip_json_markdown_fence, ChatMessage, GlimmerStreamParser,
    GlimmerTokenizer, ParsedGlimmerReply, StreamDelta, EOS_ID, EOT_ID,
};
use glimmer_runtime::{
    extract_and_transcribe_video_audio, extract_office_document_text, extract_video_frames_cpu,
    hash_bytes_128, init_rng_state, transcribe_audio_bytes, EncodedMediaChunk,
    ExtractedVideoFrames, GenerationStats, GlimmerEngine, GlimmerVisionEncoder, JsonChannelGuard,
    MediaSpanIdentity, OffloadedBuf, PagedKvPool, PdfPageContent, PdfPageRaw, SampleParams,
    SamplingGuards, TokenLogprob, ToolCallChannelGuard, VisionEmbeddingMap, MAX_DFLASH_SLOTS,
    PAGE_SIZE,
};
use serde::Serialize;
use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::{mpsc, oneshot, Semaphore};

pub const SCHED_STATE_IDLE: u8 = 0;
pub const SCHED_STATE_BUSY: u8 = 1;
pub const SCHED_STATE_DEAD: u8 = 2;

fn unix_secs_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[derive(Debug, Clone, Serialize)]
pub struct HealthSnapshot {
    pub status: &'static str,
    pub loaded: bool,
    pub engine: &'static str,
    pub model: String,
    pub max_ctx: usize,
    pub max_batch: usize,
    pub swa_q8: bool,
    pub exact_prefill: bool,
    pub dflash_enabled: bool,
    pub dflash_slots: usize,
    pub dflash_tree: bool,
    pub dflash_tree_branch: usize,
    pub suffix_draft: bool,
    pub draft_vocab: usize,
    pub adaptive_spec: bool,
    pub vision_enabled: bool,
    pub vision_cache_entries: usize,
    pub stt_enabled: bool,
    pub abl_enabled: bool,
    pub slot_idle_ttl_secs: u64,
    pub active_slot: String,
    pub active_tokens: usize,
    pub parked_slots: Vec<String>,
    pub unified_paged_mode: bool,
    pub active_batch_size: usize,
    pub queued_requests: usize,
    pub paused_jobs: usize,
    pub radix_cached_pages: usize,
    pub d2d_swa_forks: u64,
    pub h2d_swa_restores: u64,
    pub total_pauses: u64,
}

#[derive(Debug, Clone)]
pub struct MetricsSnapshot {
    pub requests_total: u64,
    pub requests_errors_total: u64,
    pub prompt_tokens_total: u64,
    pub cached_tokens_total: u64,
    pub generated_tokens_total: u64,
    pub dflash_steps_total: u64,
    pub dflash_drafted_total: u64,
    pub dflash_accepted_total: u64,
    pub prefill_seconds_total: f64,
    pub decode_seconds_total: f64,
    pub start_time: Instant,
}

impl Default for MetricsSnapshot {
    fn default() -> Self {
        Self {
            requests_total: 0,
            requests_errors_total: 0,
            prompt_tokens_total: 0,
            cached_tokens_total: 0,
            generated_tokens_total: 0,
            dflash_steps_total: 0,
            dflash_drafted_total: 0,
            dflash_accepted_total: 0,
            prefill_seconds_total: 0.0,
            decode_seconds_total: 0.0,
            start_time: Instant::now(),
        }
    }
}

pub enum JobEvent {
    Delta {
        delta: StreamDelta,
        logprobs: Vec<TokenLogprob>,
    },
    Finished {
        parsed: ParsedGlimmerReply,
        stats: GenerationStats,
        hit_stop: bool,
        streamed_tool_calls: bool,
        logprobs: Option<Vec<TokenLogprob>>,
    },
    Error(String),
}

/// Preprocessed multimodal payload produced OFF the GPU scheduler thread (`tokio::task::spawn_blocking`)
/// so HTTP fetches, PDF rasterization, video `ffmpeg` extraction, Office unzip, and audio STT never
/// stall active text SSE ITL!
pub enum PreprocessedMedia {
    ImageBytes(Vec<u8>),
    Pdf {
        pdf_hash: u128,
        max_pages: usize,
        dpi: u32,
        pages: Vec<PdfPageRaw>,
    },
    Video {
        video_hash: u128,
        extracted: ExtractedVideoFrames,
        transcript: Option<String>,
    },
}

#[derive(Clone)]
pub struct IngestConfig {
    pub pdf_max_pages: usize,
    pub pdf_dpi: u32,
    pub video_max_frames: usize,
    pub video_fps: f32,
    pub video_scene_threshold: f32,
    pub video_patch_hw: usize,
    pub video_max_frame_tokens: usize,
    pub stt_url: String,
    pub stt_api_key: Option<String>,
    pub stt_model: String,
    pub stt_language: String,
    pub allow_private_media_urls: bool,
    pub tokenizer: Arc<GlimmerTokenizer>,
}

pub struct JobRequest {
    #[allow(dead_code)]
    pub slot_id: String,
    pub priority: u8,
    pub messages: Vec<ChatMessage>,
    pub tools: Option<Vec<serde_json::Value>>,
    pub effort: String,
    pub rf_instruction: Option<String>,
    pub forced_tool_name: Option<String>,
    pub forced_tool_prefix: Option<String>,
    pub require_tool_call: bool,
    pub params: SampleParams,
    pub logit_bias: Option<HashMap<u32, f32>>,
    pub json_schema: Option<Arc<SchemaNode>>,
    pub stop_sequences: Vec<String>,
    pub is_json_mode: bool,
    pub started_in_user: bool,
    pub pre_encoded_chunks: Vec<EncodedMediaChunk>,
    pub preprocessed_media: Vec<PreprocessedMedia>,
    /// Optional off-thread pre-tokenized `(prompt_tokens, sys_end_tok)` produced by `preprocess_job_media`
    /// for large plain-text prompts (Opt 5.4: keeps 100K prompt tokenization off the GPU thread!).
    pub pre_tokenized: Option<(Vec<u32>, usize)>,
    pub cancel: Arc<AtomicBool>,
    pub event_tx: mpsc::UnboundedSender<JobEvent>,
}

pub enum SchedulerCmd {
    Submit(JobRequest),
    EncodeStreamFrame {
        rgb: Vec<u8>,
        prev_rgb: Option<Vec<u8>>,
        width: u32,
        height: u32,
        content_hash: u64,
        max_tokens: usize,
        temporal_pair: bool,
        time_s: f64,
        reply: oneshot::Sender<Result<EncodedMediaChunk>>,
    },
    Shutdown(oneshot::Sender<()>),
}

pub struct SchedulerConfig {
    pub model_name: String,
    pub max_ctx: usize,
    pub max_batch: usize,
    pub video_max_frames: usize,
    pub video_fps: f32,
    pub video_scene_threshold: f32,
    pub pdf_max_pages: usize,
    pub pdf_dpi: u32,
    pub stt_url: String,
    pub stt_api_key: Option<String>,
    pub stt_model: String,
    pub stt_language: String,
    pub slot_snapshot_dir: Option<PathBuf>,
    pub paused_ddr4_budget_bytes: usize,
    pub adaptive_spec: bool,
    pub allow_private_media_urls: bool,
}

pub struct SchedulerHandle {
    pub cmd_tx: mpsc::UnboundedSender<SchedulerCmd>,
    pub health: Arc<RwLock<HealthSnapshot>>,
    pub metrics: Arc<RwLock<MetricsSnapshot>>,
    pub scheduler_state: Arc<AtomicU8>,
    pub last_activity_unix: Arc<AtomicU64>,
}

struct PreparedJob {
    id: u64,
    req: JobRequest,
    prompt_tokens: Vec<u32>,
    /// Page-aligned token boundary right after the system+tools block (0 if < 256 tokens).
    sys_snap_pos: usize,
    vision_map: VisionEmbeddingMap,
    media_spans: Vec<MediaSpanIdentity>,
}

struct ActiveJob {
    id: u64,
    req: JobRequest,
    prompt_tokens: Vec<u32>,
    /// Page-aligned token boundary right after the system+tools block for cross-chat prefix reuse.
    sys_snap_pos: usize,
    /// Exact tokens currently resident in KV (`all_tokens.len() == seq_len` once prefilled!).
    all_tokens: Vec<u32>,
    vision_map: VisionEmbeddingMap,
    media_spans: Vec<MediaSpanIdentity>,
    swa_slot: usize,
    block_table: Vec<i32>,
    /// Number of prompt tokens already prefilled (`== prompt_tokens.len()` once decoding)
    prefill_pos: usize,
    /// Current KV length (increases by 1 per batched decode step, or `accept + 1` per DFlash 2 step)
    seq_len: usize,
    /// Earliest logical position still intact in `swa_slot`'s ring buffer (accounts for rejected verify writes!).
    swa_earliest_valid: usize,
    /// Next sampled token to feed into the next decode/verify step
    next_tok: u32,
    generated_count: usize,
    token_counts: HashMap<u32, u32>,
    guards: Option<SamplingGuards>,
    parser: GlimmerStreamParser,
    rng_state: u64,
    stats: GenerationStats,
    prefill_burst_start: Option<Instant>,
    decode_start: Option<Instant>,
    abl_on: bool,
    /// False if a gated ABL model flipped `abl_on` mid-request (mixed prompt/decode KV must not be cached).
    abl_prefix_clean: bool,
    /// Assigned DFlash 2 drafter ring slot (`0..MAX_DFLASH_SLOTS`), if any!
    dflash_slot: Option<usize>,
    /// True if `dflash_slot` drafter ring is populated & synced for this job's KV prefix.
    dflash_synced: bool,
    /// Adaptive speculation rolling telemetry (`v2.10.0`)
    spec_ema_tok_per_step: f32,
    spec_steps_seen: usize,
    spec_cooldown: usize,
    /// Collected exact `to=user` content token log-probabilities (only populated if `params.want_logprobs`).
    content_logprobs: Vec<TokenLogprob>,
    /// Buffered content logprobs awaiting multi-token UTF-8 / stop-sequence release!
    pending_content_logprobs: VecDeque<TokenLogprob>,
}

struct PausedJob {
    job: ActiveJob,
    was_decoding: bool,
    swa_offload: OffloadedBuf,
    /// `None` if Global KV pages stayed pinned in the 1M VRAM pool (`0 ms` copy!);
    /// `Some((buf, n_pages))` if Global KV pages were also offloaded to DDR4/NVMe!
    global_offload: Option<(OffloadedBuf, usize)>,
    paused_at: Instant,
}

const MAX_MEDIA_BYTES: usize = 104_857_600; // 100 MiB hard cap
const MAX_MEDIA_REDIRECTS: usize = 5;

fn is_forbidden_media_ip(ip: std::net::IpAddr) -> bool {
    match ip {
        std::net::IpAddr::V4(v4) => {
            let o = v4.octets();
            v4.is_loopback()
                || v4.is_private()
                || v4.is_link_local()
                || v4.is_unspecified()
                || v4.is_broadcast()
                || v4.is_multicast()
                || v4.is_documentation()
                || o[0] == 0 // 0.0.0.0/8 "this network"
                || (o[0] == 100 && (o[1] & 0xC0) == 64) // 100.64.0.0/10 CGNAT / Tailscale
                || (o[0] == 198 && (o[1] == 18 || o[1] == 19)) // 198.18.0.0/15 benchmark
                || o[0] >= 240 // 240.0.0.0/4 reserved
        }
        std::net::IpAddr::V6(v6) => {
            if let Some(v4) = v6.to_ipv4_mapped() {
                return is_forbidden_media_ip(std::net::IpAddr::V4(v4));
            }
            let segs = v6.segments();
            // IPv4-compatible deprecated ::a.b.c.d
            if segs[0..6] == [0, 0, 0, 0, 0, 0] && (segs[6] != 0 || segs[7] > 1) {
                let v4 = std::net::Ipv4Addr::new(
                    (segs[6] >> 8) as u8,
                    (segs[6] & 0xff) as u8,
                    (segs[7] >> 8) as u8,
                    (segs[7] & 0xff) as u8,
                );
                return is_forbidden_media_ip(std::net::IpAddr::V4(v4));
            }
            v6.is_loopback()
                || v6.is_unspecified()
                || v6.is_multicast()
                || (segs[0] & 0xfe00) == 0xfc00 // fc00::/7 ULA
                || (segs[0] & 0xffc0) == 0xfe80 // fe80::/10 link-local
                || (segs[0] & 0xffc0) == 0xfec0 // fec0::/10 site-local
        }
    }
}

fn parse_http_url_parts(url: &str) -> Result<(&str, String, u16, String)> {
    if url.bytes().any(|b| b < 0x20 || b == 0x7f) {
        bail!("blocked media URL containing control characters");
    }
    let (scheme, default_port, rest) = if let Some(r) = url.strip_prefix("http://") {
        ("http", 80u16, r)
    } else if let Some(r) = url.strip_prefix("https://") {
        ("https", 443u16, r)
    } else {
        bail!("unsupported media URL scheme (expected http:// or https://)");
    };
    let auth_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let authority = &rest[..auth_end];
    if authority.is_empty() {
        bail!("invalid media URL: empty host");
    }
    if authority.contains('@') {
        bail!("blocked media URL containing userinfo (@)");
    }
    let (host, port) = if let Some(after_lb) = authority.strip_prefix('[') {
        let rb = after_lb
            .find(']')
            .context("invalid IPv6 media URL: missing ']'")?;
        let host_part = &after_lb[..rb];
        let rem = &after_lb[rb + 1..];
        let port = if rem.is_empty() {
            default_port
        } else if let Some(pstr) = rem.strip_prefix(':') {
            pstr.parse::<u16>().context("invalid port in media URL")?
        } else {
            bail!("invalid authority in IPv6 media URL");
        };
        (host_part.to_string(), port)
    } else if let Some((h, pstr)) = authority.rsplit_once(':') {
        let port = pstr.parse::<u16>().context("invalid port in media URL")?;
        (h.to_string(), port)
    } else {
        (authority.to_string(), default_port)
    };
    if host.is_empty() || host.contains(char::is_whitespace) {
        bail!("invalid host in media URL");
    }
    let origin = format!("{scheme}://{authority}");
    Ok((scheme, host, port, origin))
}

fn validate_and_resolve_http_url(url: &str, allow_private: bool) -> Result<(String, u16, std::net::IpAddr, String)> {
    use std::net::ToSocketAddrs as _;
    let (_scheme, host, port, origin) = parse_http_url_parts(url)?;
    let addrs: Vec<std::net::IpAddr> = (host.as_str(), port)
        .to_socket_addrs()
        .with_context(|| format!("failed to resolve media URL host '{host}'"))?
        .map(|sa| sa.ip())
        .collect();
    if addrs.is_empty() {
        bail!("media URL host '{host}' resolved to no IP addresses");
    }
    if !allow_private {
        for &ip in &addrs {
            if is_forbidden_media_ip(ip) {
                bail!(
                    "blocked media URL targeting private/local address ({ip}); set GLIMMER_ALLOW_PRIVATE_MEDIA_URLS=1 to opt in"
                );
            }
        }
    }
    let pinned = addrs
        .iter()
        .copied()
        .find(|ip| ip.is_ipv4())
        .unwrap_or(addrs[0]);
    Ok((host, port, pinned, origin))
}

fn resolve_redirect_url(origin: &str, current_url: &str, location: &str) -> Result<String> {
    let loc = location.trim();
    if loc.starts_with("http://") || loc.starts_with("https://") {
        return Ok(loc.to_string());
    }
    if loc.starts_with("//") {
        let scheme = if current_url.starts_with("https://") { "https:" } else { "http:" };
        return Ok(format!("{scheme}{loc}"));
    }
    if loc.starts_with('/') {
        return Ok(format!("{origin}{loc}"));
    }
    if loc.contains("://") {
        bail!("blocked media redirect to unsupported scheme");
    }
    let base = current_url.rsplit_once('/').map(|(b, _)| b).unwrap_or(origin);
    Ok(format!("{base}/{loc}"))
}

fn fetch_media_bytes(url: &str, allow_private: bool) -> Result<Vec<u8>> {
    if let Some(rest) = url.strip_prefix("data:") {
        let (_meta, b64) = rest.split_once(',').context("invalid data: URI")?;
        let cleaned: String = b64.chars().filter(|c| !c.is_whitespace()).collect();
        if cleaned.len() > (MAX_MEDIA_BYTES / 3) * 4 + 16 {
            bail!("data: media payload exceeds max size ({MAX_MEDIA_BYTES} bytes)");
        }
        let decoded = base64::engine::general_purpose::STANDARD
            .decode(cleaned)
            .context("invalid base64 media payload")?;
        if decoded.len() > MAX_MEDIA_BYTES {
            bail!("data: media payload exceeds max size ({MAX_MEDIA_BYTES} bytes)");
        }
        return Ok(decoded);
    }
    if url.starts_with("http://") || url.starts_with("https://") {
        static FETCH_SEQ: AtomicU64 = AtomicU64::new(1);
        let pid = std::process::id();
        let seq = FETCH_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_dir = std::env::temp_dir().join(format!("glimmer-fetch-{pid}-{seq}"));
        std::fs::create_dir_all(&tmp_dir).context("failed to create temp dir for media fetch")?;
        struct DirGuard(PathBuf);
        impl Drop for DirGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let _guard = DirGuard(tmp_dir.clone());
        let hdr_path = tmp_dir.join("headers.txt");
        let body_path = tmp_dir.join("body.bin");

        let mut current_url = url.to_string();
        for _hop in 0..=MAX_MEDIA_REDIRECTS {
            let (host, port, pinned_ip, origin) =
                validate_and_resolve_http_url(&current_url, allow_private)?;
            let mut cmd = Command::new("curl");
            cmd.args([
                "-sS",
                "--max-redirs",
                "0",
                "--proto",
                "=http,https",
                "--max-time",
                "30",
                "--max-filesize",
                "104857600",
                "-D",
            ]);
            cmd.arg(&hdr_path);
            cmd.args(["-o"]);
            cmd.arg(&body_path);
            cmd.args(["-w", "%{http_code}"]);
            // Pin DNS resolution for hostnames to eliminate DNS-rebinding TOCTOU between check and fetch.
            if host.parse::<std::net::IpAddr>().is_err() {
                let ip_fmt = match pinned_ip {
                    std::net::IpAddr::V4(v4) => v4.to_string(),
                    std::net::IpAddr::V6(v6) => format!("[{v6}]"),
                };
                cmd.args(["--resolve", &format!("{host}:{port}:{ip_fmt}")]);
            }
            cmd.arg("--").arg(&current_url);

            let out = cmd.output().context("failed to execute curl to fetch media URL")?;
            if !out.status.success() {
                bail!("failed to fetch media URL: {}", String::from_utf8_lossy(&out.stderr));
            }
            let status_code: u16 = String::from_utf8_lossy(&out.stdout)
                .trim()
                .parse()
                .unwrap_or(0);
            if matches!(status_code, 301 | 302 | 303 | 307 | 308) {
                let hdrs = std::fs::read_to_string(&hdr_path).unwrap_or_default();
                let loc = hdrs
                    .lines()
                    .find_map(|line| {
                        let (k, v) = line.split_once(':')?;
                        if k.trim().eq_ignore_ascii_case("location") {
                            Some(v.trim().to_string())
                        } else {
                            None
                        }
                    })
                    .context("media URL returned redirect without Location header")?;
                current_url = resolve_redirect_url(&origin, &current_url, &loc)?;
                continue;
            }
            if !(200..=299).contains(&status_code) {
                bail!("failed to fetch media URL: HTTP {status_code}");
            }
            let bytes = std::fs::read(&body_path).context("failed to read fetched media body")?;
            if bytes.len() > MAX_MEDIA_BYTES {
                bail!("fetched media payload exceeds max size ({MAX_MEDIA_BYTES} bytes)");
            }
            return Ok(bytes);
        }
        bail!("media URL exceeded maximum redirect hops ({MAX_MEDIA_REDIRECTS})")
    }
    bail!("unsupported media URL scheme (expected data:...;base64,... or http(s)://...)")
}

fn extract_media_url(part: &serde_json::Value) -> Option<String> {
    for key in ["image_url", "video_url", "audio_url", "pdf_url", "file", "document"] {
        if let Some(v) = part.get(key) {
            if let Some(s) = v.as_str() {
                return Some(s.to_string());
            }
            for sub in ["url", "file_data", "data"] {
                if let Some(s) = v.get(sub).and_then(|u| u.as_str()) {
                    return Some(s.to_string());
                }
            }
        }
    }
    for key in ["url", "file_data"] {
        if let Some(s) = part.get(key).and_then(|u| u.as_str()) {
            return Some(s.to_string());
        }
    }
    None
}

fn extract_filename_hint(part: &serde_json::Value, url: &str) -> String {
    if let Some(f) = part.get("file") {
        if let Some(n) = f.get("filename").and_then(|v| v.as_str()) {
            return n.to_string();
        }
    }
    if let Some(n) = part.get("filename").and_then(|v| v.as_str()) {
        return n.to_string();
    }
    if let Some(rest) = url.strip_prefix("data:") {
        if let Some((mime, _)) = rest.split_once(',') {
            return mime.to_string();
        }
    }
    url.to_string()
}

fn is_office_or_text_doc(bytes: &[u8], hint: &str) -> bool {
    let lower = hint.to_lowercase();
    if bytes.starts_with(b"PK\x03\x04") {
        return true;
    }
    for kw in [
        ".docx", ".xlsx", ".pptx", ".csv", ".tsv", ".txt", ".md", ".json", ".xml", ".html",
        "wordprocessingml", "spreadsheetml", "presentationml", "text/csv", "text/plain",
        "text/markdown", "text/html", "application/json", "application/xml",
    ] {
        if lower.contains(kw) {
            return true;
        }
    }
    false
}

fn request_needs_async_ingest(messages: &[ChatMessage]) -> bool {
    for msg in messages {
        if let Some(serde_json::Value::Array(arr)) = &msg.content {
            for part in arr {
                let ptype = part.get("type").and_then(|x| x.as_str()).unwrap_or("");
                if matches!(
                    ptype,
                    "image"
                        | "input_image"
                        | "image_url"
                        | "file"
                        | "input_file"
                        | "pdf_url"
                        | "document"
                        | "audio"
                        | "input_audio"
                        | "audio_url"
                        | "video"
                        | "input_video"
                        | "video_url"
                ) {
                    return true;
                }
            }
        }
    }
    false
}

fn preprocess_messages_blocking(
    messages: Vec<ChatMessage>,
    cfg: &IngestConfig,
    cancel: &AtomicBool,
) -> Result<(Vec<ChatMessage>, Vec<PreprocessedMedia>)> {
    let mut rewritten = Vec::with_capacity(messages.len());
    let mut media_out: Vec<PreprocessedMedia> = Vec::new();

    for mut msg in messages {
        if cancel.load(Ordering::Relaxed) {
            bail!("request cancelled during media preprocessing");
        }
        if let Some(serde_json::Value::Array(arr)) = &msg.content {
            let mut new_parts = Vec::with_capacity(arr.len());
            for part in arr {
                if cancel.load(Ordering::Relaxed) {
                    bail!("request cancelled during media preprocessing");
                }
                let ptype = part.get("type").and_then(|x| x.as_str()).unwrap_or("");
                match ptype {
                    "image" | "input_image" | "image_url" | "file" | "input_file" | "pdf_url" | "document" => {
                        let url = extract_media_url(part).context("missing media URL in image/file part")?;
                        let hint = extract_filename_hint(part, &url);
                        let bytes = fetch_media_bytes(&url, cfg.allow_private_media_urls)?;
                        let is_pdf = url.starts_with("data:application/pdf")
                            || ptype == "pdf_url"
                            || hint.to_lowercase().ends_with(".pdf")
                            || bytes.starts_with(b"%PDF-");
                        if is_pdf {
                            let pdf_hash = hash_bytes_128(&bytes);
                            let rx = GlimmerVisionEncoder::spawn_pdf_hybrid_pipeline(
                                bytes,
                                cfg.pdf_max_pages,
                                cfg.pdf_dpi,
                            );
                            let mut pages = Vec::new();
                            for item in rx {
                                if cancel.load(Ordering::Relaxed) {
                                    bail!("request cancelled during PDF rasterization");
                                }
                                pages.push(item?);
                            }
                            let idx = media_out.len();
                            media_out.push(PreprocessedMedia::Pdf {
                                pdf_hash,
                                max_pages: cfg.pdf_max_pages,
                                dpi: cfg.pdf_dpi,
                                pages,
                            });
                            new_parts.push(serde_json::json!({
                                "type": "preprocessed_media",
                                "index": idx
                            }));
                        } else if (ptype == "file" || ptype == "input_file" || ptype == "document")
                            && is_office_or_text_doc(&bytes, &hint)
                        {
                            let extracted = extract_office_document_text(&bytes, &hint)?;
                            let label = if hint.len() <= 80 && !hint.starts_with("data:") {
                                hint
                            } else {
                                "attachment".to_string()
                            };
                            new_parts.push(serde_json::json!({
                                "type": "text",
                                "text": format!("\n[Document: {label}]\n{extracted}\n")
                            }));
                        } else {
                            let idx = media_out.len();
                            media_out.push(PreprocessedMedia::ImageBytes(bytes));
                            new_parts.push(serde_json::json!({
                                "type": "preprocessed_media",
                                "index": idx
                            }));
                        }
                    }
                    "audio" | "input_audio" | "audio_url" => {
                        let (bytes, ext_hint) = if let Some(ia) = part.get("input_audio") {
                            let b64 = ia
                                .get("data")
                                .and_then(|v| v.as_str())
                                .context("missing input_audio.data")?;
                            let fmt = ia.get("format").and_then(|v| v.as_str()).unwrap_or("wav");
                            let cleaned: String = b64.chars().filter(|c| !c.is_whitespace()).collect();
                            let decoded = base64::engine::general_purpose::STANDARD
                                .decode(cleaned)
                                .context("invalid base64 input_audio.data")?;
                            (decoded, fmt.to_string())
                        } else {
                            let url = extract_media_url(part).context("missing audio_url in audio part")?;
                            let hint = extract_filename_hint(part, &url);
                            let ext = if hint.contains("mp3") || hint.contains("mpeg") {
                                "mp3"
                            } else if hint.contains("ogg") || hint.contains("opus") {
                                "ogg"
                            } else if hint.contains("m4a") || hint.contains("mp4") {
                                "m4a"
                            } else if hint.contains("flac") {
                                "flac"
                            } else if hint.contains("webm") {
                                "webm"
                            } else {
                                "wav"
                            };
                            (fetch_media_bytes(&url, cfg.allow_private_media_urls)?, ext.to_string())
                        };
                        let transcript = transcribe_audio_bytes(
                            &bytes,
                            &ext_hint,
                            &cfg.stt_url,
                            cfg.stt_api_key.as_deref(),
                            &cfg.stt_model,
                            &cfg.stt_language,
                        )?;
                        new_parts.push(serde_json::json!({
                            "type": "text",
                            "text": format!("\n[Audio Transcript]\n{transcript}\n")
                        }));
                    }
                    "video" | "input_video" | "video_url" => {
                        let url = extract_media_url(part).context("missing video_url.url in video part")?;
                        let bytes = fetch_media_bytes(&url, cfg.allow_private_media_urls)?;
                        let video_hash = hash_bytes_128(&bytes);
                        if cancel.load(Ordering::Relaxed) {
                            bail!("request cancelled during video download");
                        }
                        // Run BOTH ffmpeg frame extraction AND optional audio STT off the GPU thread (Opt 5.4)!
                        let extracted = extract_video_frames_cpu(
                            &bytes,
                            cfg.video_max_frames,
                            cfg.video_fps,
                            cfg.video_scene_threshold,
                            cfg.video_patch_hw,
                            cfg.video_max_frame_tokens,
                        )?;
                        let transcript = if !cfg.stt_url.is_empty() {
                            match extract_and_transcribe_video_audio(
                                &bytes,
                                &cfg.stt_url,
                                cfg.stt_api_key.as_deref(),
                                &cfg.stt_model,
                                &cfg.stt_language,
                            ) {
                                Ok(t) => t,
                                Err(e) => {
                                    eprintln!("[glimmer-audio] Video audio STT skipped (visual frames intact): {e}");
                                    None
                                }
                            }
                        } else {
                            None
                        };
                        let idx = media_out.len();
                        media_out.push(PreprocessedMedia::Video {
                            video_hash,
                            extracted,
                            transcript,
                        });
                        new_parts.push(serde_json::json!({
                            "type": "preprocessed_media",
                            "index": idx
                        }));
                    }
                    _ => new_parts.push(part.clone()),
                }
            }
            msg.content = Some(serde_json::Value::Array(new_parts));
        }
        rewritten.push(msg);
    }
    Ok((rewritten, media_out))
}

fn estimate_messages_text_bytes(messages: &[ChatMessage]) -> usize {
    let mut n = 0usize;
    for m in messages {
        if let Some(c) = &m.content {
            match c {
                serde_json::Value::String(s) => n += s.len(),
                serde_json::Value::Array(arr) => {
                    for p in arr {
                        if let Some(t) = p.get("text").and_then(|v| v.as_str()) {
                            n += t.len();
                        }
                    }
                }
                _ => n += 64,
            }
        }
    }
    n
}

fn apply_rf_instruction(messages: &mut Vec<ChatMessage>, rf_instruction: Option<&str>) {
    let Some(instr) = rf_instruction else { return; };
    if let Some(last_user) = messages.iter_mut().rev().find(|m| m.role == "user") {
        match &mut last_user.content {
            Some(serde_json::Value::String(s)) => {
                s.push_str("\n\n");
                s.push_str(instr);
            }
            Some(serde_json::Value::Array(arr)) => {
                arr.push(serde_json::json!({ "type": "text", "text": format!("\n\n{instr}") }));
            }
            other => {
                *other = Some(serde_json::Value::String(instr.to_string()));
            }
        }
    } else {
        messages.insert(
            0,
            ChatMessage {
                role: "system".to_string(),
                content: Some(serde_json::Value::String(instr.to_string())),
                reasoning_content: None,
                name: None,
                tool_call_id: None,
                tool_calls: None,
            },
        );
    }
}

/// Stage-1 asynchronous multimodal ingest & large-prompt tokenization OFF the GPU scheduler thread!
/// Runs HTTP fetches, base64 decoding, Office `unzip`, `ffmpeg` video frame extraction, audio/video STT,
/// hybrid PDF CPU rasterization, and >= 4 KB plain-text tokenization on a bounded blocking worker pool
/// (`sem`) so slow CPU/network work NEVER stalls active text SSE inter-token latency!
pub async fn preprocess_job_media(
    job: &mut JobRequest,
    cfg: &IngestConfig,
    sem: &Arc<Semaphore>,
) -> Result<()> {
    let has_media = request_needs_async_ingest(&job.messages);
    let large_plain_text =
        !has_media && job.pre_encoded_chunks.is_empty() && estimate_messages_text_bytes(&job.messages) >= 4096;
    if !has_media && !large_plain_text {
        return Ok(());
    }
    let _permit = sem
        .acquire()
        .await
        .map_err(|_| anyhow::anyhow!("ingest semaphore closed"))?;
    let msgs = std::mem::take(&mut job.messages);
    let cfg_owned = cfg.clone();
    let cancel = Arc::clone(&job.cancel);
    if has_media {
        let (rewritten, media) = tokio::task::spawn_blocking(move || {
            preprocess_messages_blocking(msgs, &cfg_owned, &cancel)
        })
        .await
        .context("media preprocessing worker panicked")??;
        job.messages = rewritten;
        job.preprocessed_media = media;
        return Ok(());
    }
    // Large plain-text prompt (>= 4 KB): render & BPE-tokenize completely off the GPU thread (Opt 5.4)!
    let tools = job.tools.clone();
    let effort = job.effort.clone();
    let rf_instr = job.rf_instruction.clone();
    let forced_tool_name = job.forced_tool_name.clone();
    let require_tool_call = job.require_tool_call;
    let (rewritten, tok_pair) = tokio::task::spawn_blocking(move || -> Result<(Vec<ChatMessage>, (Vec<u32>, usize))> {
        if cancel.load(Ordering::Relaxed) {
            bail!("request cancelled during tokenization");
        }
        let mut rw = msgs;
        apply_rf_instruction(&mut rw, rf_instr.as_deref());
        let pair = cfg_owned.tokenizer.encode_glimmer_chat_prompt(
            &rw,
            tools.as_deref(),
            Some(&effort),
            forced_tool_name.as_deref(),
            require_tool_call,
        )?;
        Ok((rw, pair))
    })
    .await
    .context("prompt tokenization worker panicked")??;
    job.messages = rewritten;
    job.pre_tokenized = Some(tok_pair);
    Ok(())
}

fn prepare_multimodal_prompt(
    eng: &mut GlimmerEngine,
    req: &mut JobRequest,
    cfg: &SchedulerConfig,
) -> Result<(Vec<u32>, usize, VisionEmbeddingMap, Vec<MediaSpanIdentity>)> {
    // Fast path (Opt 5.4): already tokenized off-thread on an async CPU worker!
    if let Some((raw_tokens, sys_end_tok)) = req.pre_tokenized.take() {
        let sys_snap_pos = (sys_end_tok / PAGE_SIZE) * PAGE_SIZE;
        return Ok((raw_tokens, sys_snap_pos, VisionEmbeddingMap::new(), Vec::new()));
    }

    let mut rewritten = Vec::with_capacity(req.messages.len() + 1);
    let mut chunks: Vec<EncodedMediaChunk> = Vec::new();
    let mut pre_media: Vec<Option<PreprocessedMedia>> = req
        .preprocessed_media
        .drain(..)
        .map(Some)
        .collect();

    for msg in &req.messages {
        let mut m = msg.clone();
        if let Some(serde_json::Value::Array(arr)) = &msg.content {
            let mut new_parts = Vec::with_capacity(arr.len());
            for part in arr {
                if req.cancel.load(Ordering::Relaxed) {
                    bail!("request cancelled during multimodal GPU encoding");
                }
                let ptype = part.get("type").and_then(|x| x.as_str()).unwrap_or("");
                match ptype {
                    "preprocessed_media" => {
                        let idx = part
                            .get("index")
                            .and_then(|v| v.as_u64())
                            .context("missing index in preprocessed_media")? as usize;
                        let item = pre_media
                            .get_mut(idx)
                            .and_then(|o| o.take())
                            .context("preprocessed_media index out of bounds or already consumed")?;
                        match item {
                            PreprocessedMedia::ImageBytes(bytes) => {
                                chunks.push(eng.encode_image_bytes(&bytes)?);
                                new_parts.push(serde_json::json!({"type": "image"}));
                            }
                            PreprocessedMedia::Pdf { pdf_hash, max_pages, dpi, pages: raw_pages } => {
                                let pages = eng.encode_pdf_raw_pages(
                                    pdf_hash,
                                    max_pages,
                                    dpi,
                                    raw_pages,
                                    Some(&req.cancel),
                                )?;
                                for pg in pages {
                                    match pg {
                                        PdfPageContent::DigitalText { page, text } => {
                                            new_parts.push(serde_json::json!({
                                                "type": "text",
                                                "text": format!("\n[PDF Page {page} (digital text)]\n{text}\n")
                                            }));
                                        }
                                        PdfPageContent::EncodedImage { page, chunk } => {
                                            new_parts.push(serde_json::json!({
                                                "type": "text",
                                                "text": format!("\n[PDF Page {page}]\n")
                                            }));
                                            new_parts.push(serde_json::json!({"type": "image"}));
                                            chunks.push(chunk);
                                        }
                                    }
                                }
                            }
                            PreprocessedMedia::Video { video_hash, extracted, transcript } => {
                                let vchunks = eng.encode_extracted_video_frames(
                                    video_hash,
                                    cfg.video_max_frames,
                                    cfg.video_fps,
                                    cfg.video_scene_threshold,
                                    &extracted,
                                    Some(&req.cancel),
                                )?;
                                let n = vchunks.len();
                                for (ci, vc) in vchunks.into_iter().enumerate() {
                                    new_parts.push(serde_json::json!({
                                        "type": "video",
                                        "chunk": ci,
                                        "chunks": n,
                                        "time": format!("{:.1}", vc.time_s)
                                    }));
                                    chunks.push(vc);
                                }
                                if let Some(t) = transcript {
                                    new_parts.push(serde_json::json!({
                                        "type": "text",
                                        "text": format!("\n[Video Audio Transcript]\n{t}\n")
                                    }));
                                }
                            }
                        }
                    }
                    "pre_encoded_image" => {
                        let idx = part
                            .get("index")
                            .and_then(|v| v.as_u64())
                            .context("missing index in pre_encoded_image")? as usize;
                        let chunk = req
                            .pre_encoded_chunks
                            .get(idx)
                            .context("pre_encoded_image index out of bounds")?
                            .clone();
                        chunks.push(chunk);
                        new_parts.push(serde_json::json!({"type": "image"}));
                    }
                    "pre_encoded_video" => {
                        let idx = part
                            .get("index")
                            .and_then(|v| v.as_u64())
                            .context("missing index in pre_encoded_video")? as usize;
                        let chunk = req
                            .pre_encoded_chunks
                            .get(idx)
                            .context("pre_encoded_video index out of bounds")?
                            .clone();
                        let ci = part.get("chunk").and_then(|v| v.as_u64()).unwrap_or(0);
                        let n = part.get("chunks").and_then(|v| v.as_u64()).unwrap_or(1);
                        let time_str = part
                            .get("time")
                            .and_then(|v| v.as_str())
                            .map(|s| s.to_string())
                            .unwrap_or_else(|| format!("{:.1}", chunk.time_s));
                        chunks.push(chunk);
                        new_parts.push(serde_json::json!({
                            "type": "video",
                            "chunk": ci,
                            "chunks": n,
                            "time": time_str
                        }));
                    }
                    "image" | "input_image" | "image_url" | "file" | "input_file" | "pdf_url" | "document" => {
                        let url = extract_media_url(part).context("missing media URL in image/file part")?;
                        let hint = extract_filename_hint(part, &url);
                        let bytes = fetch_media_bytes(&url, cfg.allow_private_media_urls)?;
                        let is_pdf = url.starts_with("data:application/pdf")
                            || ptype == "pdf_url"
                            || hint.to_lowercase().ends_with(".pdf")
                            || bytes.starts_with(b"%PDF-");
                        if is_pdf {
                            let pages = eng.encode_pdf_hybrid_bytes(&bytes, cfg.pdf_max_pages, cfg.pdf_dpi)?;
                            for pg in pages {
                                match pg {
                                    PdfPageContent::DigitalText { page, text } => {
                                        new_parts.push(serde_json::json!({
                                            "type": "text",
                                            "text": format!("\n[PDF Page {page} (digital text)]\n{text}\n")
                                        }));
                                    }
                                    PdfPageContent::EncodedImage { page, chunk } => {
                                        new_parts.push(serde_json::json!({
                                            "type": "text",
                                            "text": format!("\n[PDF Page {page}]\n")
                                        }));
                                        new_parts.push(serde_json::json!({"type": "image"}));
                                        chunks.push(chunk);
                                    }
                                }
                            }
                        } else if (ptype == "file" || ptype == "input_file" || ptype == "document")
                            && is_office_or_text_doc(&bytes, &hint)
                        {
                            let extracted = extract_office_document_text(&bytes, &hint)?;
                            let label = if hint.len() <= 80 && !hint.starts_with("data:") {
                                hint
                            } else {
                                "attachment".to_string()
                            };
                            new_parts.push(serde_json::json!({
                                "type": "text",
                                "text": format!("\n[Document: {label}]\n{extracted}\n")
                            }));
                        } else {
                            chunks.push(eng.encode_image_bytes(&bytes)?);
                            new_parts.push(serde_json::json!({"type": "image"}));
                        }
                    }
                    "audio" | "input_audio" | "audio_url" => {
                        let (bytes, ext_hint) = if let Some(ia) = part.get("input_audio") {
                            let b64 = ia
                                .get("data")
                                .and_then(|v| v.as_str())
                                .context("missing input_audio.data")?;
                            let fmt = ia.get("format").and_then(|v| v.as_str()).unwrap_or("wav");
                            let cleaned: String = b64.chars().filter(|c| !c.is_whitespace()).collect();
                            let decoded = base64::engine::general_purpose::STANDARD
                                .decode(cleaned)
                                .context("invalid base64 input_audio.data")?;
                            (decoded, fmt.to_string())
                        } else {
                            let url = extract_media_url(part).context("missing audio_url in audio part")?;
                            let hint = extract_filename_hint(part, &url);
                            let ext = if hint.contains("mp3") || hint.contains("mpeg") {
                                "mp3"
                            } else if hint.contains("ogg") || hint.contains("opus") {
                                "ogg"
                            } else if hint.contains("m4a") || hint.contains("mp4") {
                                "m4a"
                            } else if hint.contains("flac") {
                                "flac"
                            } else if hint.contains("webm") {
                                "webm"
                            } else {
                                "wav"
                            };
                            (fetch_media_bytes(&url, cfg.allow_private_media_urls)?, ext.to_string())
                        };
                        let transcript = transcribe_audio_bytes(
                            &bytes,
                            &ext_hint,
                            &cfg.stt_url,
                            cfg.stt_api_key.as_deref(),
                            &cfg.stt_model,
                            &cfg.stt_language,
                        )?;
                        new_parts.push(serde_json::json!({
                            "type": "text",
                            "text": format!("\n[Audio Transcript]\n{transcript}\n")
                        }));
                    }
                    "video" | "input_video" | "video_url" => {
                        let url = extract_media_url(part).context("missing video_url.url in video part")?;
                        let bytes = fetch_media_bytes(&url, cfg.allow_private_media_urls)?;
                        // Overlap video audio-track STT on CPU/network IN PARALLEL with GPU 50L ViT frame encoding!
                        let stt_handle = if !cfg.stt_url.is_empty() {
                            let b_clone = bytes.clone();
                            let s_url = cfg.stt_url.clone();
                            let s_key = cfg.stt_api_key.clone();
                            let s_mod = cfg.stt_model.clone();
                            let s_lang = cfg.stt_language.clone();
                            Some(std::thread::spawn(move || {
                                extract_and_transcribe_video_audio(
                                    &b_clone,
                                    &s_url,
                                    s_key.as_deref(),
                                    &s_mod,
                                    &s_lang,
                                )
                            }))
                        } else {
                            None
                        };
                        let vchunks = eng.encode_video_bytes(
                            &bytes,
                            cfg.video_max_frames,
                            cfg.video_fps,
                            cfg.video_scene_threshold,
                        )?;
                        let n = vchunks.len();
                        for (ci, vc) in vchunks.into_iter().enumerate() {
                            new_parts.push(serde_json::json!({
                                "type": "video",
                                "chunk": ci,
                                "chunks": n,
                                "time": format!("{:.1}", vc.time_s)
                            }));
                            chunks.push(vc);
                        }
                        if let Some(h) = stt_handle {
                            match h.join() {
                                Ok(Ok(Some(transcript))) => {
                                    new_parts.push(serde_json::json!({
                                        "type": "text",
                                        "text": format!("\n[Video Audio Transcript]\n{transcript}\n")
                                    }));
                                }
                                Ok(Ok(None)) => {}
                                Ok(Err(e)) => {
                                    eprintln!("[glimmer-audio] Video audio STT skipped (visual frames intact): {e}");
                                }
                                Err(_) => {}
                            }
                        }
                    }
                    _ => new_parts.push(part.clone()),
                }
            }
            m.content = Some(serde_json::Value::Array(new_parts));
        }
        rewritten.push(m);
    }

    apply_rf_instruction(&mut rewritten, req.rf_instruction.as_deref());

    let (raw_tokens, sys_end_tok) = eng.tokenizer.encode_glimmer_chat_prompt(
        &rewritten,
        req.tools.as_deref(),
        Some(&req.effort),
        req.forced_tool_name.as_deref(),
        req.require_tool_call,
    )?;
    let (expanded, vision_map, media_spans) = GlimmerEngine::expand_multimodal_tokens_ex(&raw_tokens, &chunks)?;
    // System prompt precedes user/media turns, so sys_end_tok is unaffected by media expansion unless
    // a developer/system message somehow contained media placeholders.
    let sys_snap_pos = if media_spans.iter().any(|m| m.start_pos < sys_end_tok) {
        0
    } else {
        (sys_end_tok / PAGE_SIZE) * PAGE_SIZE
    };
    Ok((expanded, sys_snap_pos, vision_map, media_spans))
}

#[allow(clippy::too_many_arguments)]
fn snapshot_health(
    eng: &GlimmerEngine,
    cfg: &SchedulerConfig,
    active_batch_size: usize,
    queued_requests: usize,
    paused_jobs: usize,
    radix_cached_pages: usize,
    d2d_swa_forks: u64,
    h2d_swa_restores: u64,
    total_pauses: u64,
) -> HealthSnapshot {
    HealthSnapshot {
        status: "ok",
        loaded: true,
        engine: "glimmer1.5-4090-engine-v2.15.0",
        model: cfg.model_name.clone(),
        max_ctx: cfg.max_ctx,
        max_batch: cfg.max_batch,
        swa_q8: eng.kv.swa_q8,
        exact_prefill: !eng.opts.int8_ffn_prefill,
        dflash_enabled: eng.dflash.is_some() && eng.opts.use_dflash,
        dflash_slots: if eng.dflash.is_some() && eng.opts.use_dflash { MAX_DFLASH_SLOTS } else { 0 },
        dflash_tree: eng.opts.dflash_tree && !eng.kv.swa_q8,
        dflash_tree_branch: eng.opts.dflash_tree_branch,
        suffix_draft: glimmer_runtime::dflash::suffix_draft_enabled(),
        draft_vocab: eng.weights.draft_vocab,
        adaptive_spec: cfg.adaptive_spec,
        vision_enabled: eng.vision.is_some(),
        vision_cache_entries: eng.vision_cache_len(),
        stt_enabled: !cfg.stt_url.is_empty(),
        abl_enabled: eng.abl.is_some(),
        slot_idle_ttl_secs: eng.opts.slot_idle_ttl_secs,
        active_slot: eng.kv.active_slot_id.clone(),
        active_tokens: eng.kv.seq_len(),
        parked_slots: eng.kv.parked.keys().cloned().collect(),
        unified_paged_mode: true,
        active_batch_size,
        queued_requests,
        paused_jobs,
        radix_cached_pages,
        d2d_swa_forks,
        h2d_swa_restores,
        total_pauses,
    }
}

fn lcp_len(a: &[u32], b: &[u32]) -> usize {
    let lim = a.len().min(b.len());
    let mut i = 0;
    while i < lim && a[i] == b[i] {
        i += 1;
    }
    i
}

/// Find the longest shared page-aligned prefix (`>= 256` tokens) among pending requests so we can
/// prefill it ONCE into the Radix + SWA prefix cache before D2D-forking all concurrent requests!
fn find_shared_prefix_candidate(pending: &VecDeque<PreparedJob>) -> Option<(usize, usize)> {
    if pending.len() < 2 {
        return None;
    }
    let sample = pending.len().min(16);
    let mut best_idx = 0usize;
    let mut best_len = 0usize;
    for i in 0..sample {
        for j in (i + 1)..sample {
            let l = lcp_len(&pending[i].prompt_tokens, &pending[j].prompt_tokens);
            let usable = l
                .min(pending[i].prompt_tokens.len().saturating_sub(1))
                .min(pending[j].prompt_tokens.len().saturating_sub(1));
            let aligned = (usable / PAGE_SIZE) * PAGE_SIZE;
            if aligned <= best_len {
                continue;
            }
            // Ensure media identities match within `0..aligned` so two different images don't share a prewarm!
            let spans_i: Vec<MediaSpanIdentity> = pending[i]
                .media_spans
                .iter()
                .copied()
                .filter(|s| s.start_pos < aligned)
                .collect();
            let spans_j: Vec<MediaSpanIdentity> = pending[j]
                .media_spans
                .iter()
                .copied()
                .filter(|s| s.start_pos < aligned)
                .collect();
            if spans_i == spans_j {
                best_len = aligned;
                best_idx = i;
            }
        }
    }
    if best_len >= 256 {
        Some((best_idx, best_len))
    } else {
        None
    }
}

/// Insert a prepared job respecting priority (high-priority jobs jump ahead of lower-priority ones, FIFO within tier).
fn enqueue_by_priority(pending: &mut VecDeque<PreparedJob>, job: PreparedJob) {
    let prio = job.req.priority;
    if prio == 0 || pending.is_empty() {
        pending.push_back(job);
        return;
    }
    let pos = pending
        .iter()
        .position(|existing| existing.req.priority < prio)
        .unwrap_or(pending.len());
    pending.insert(pos, job);
}

fn build_sampling_guards(req: &JobRequest) -> Option<SamplingGuards> {
    let json = if req.params.json_constrained {
        if let Some(ref schema) = req.json_schema {
            Some(JsonChannelGuard::from_schema(req.started_in_user, Arc::clone(schema)))
        } else {
            Some(JsonChannelGuard::new(
                req.started_in_user,
                req.params.json_require_object,
            ))
        }
    } else {
        None
    };
    let allow_self = req.effort != "off" && req.effort != "none";
    let tool = req.tools.as_deref().and_then(|t| {
        ToolCallChannelGuard::from_tools_opts(
            t,
            req.forced_tool_prefix.as_deref(),
            req.require_tool_call,
            allow_self,
        )
    });
    if json.is_some() || tool.is_some() {
        Some(SamplingGuards { json, tool })
    } else {
        None
    }
}

/// Finalize a completed job:
/// v2.13.0 (Perf #4c): Flushes and emits `JobEvent::Finished` FIRST (< 1 ms client SSE tail!),
/// THEN snapshots SWA into the pre-allocated pinned pool (`snapshot_swa_slot_pooled`, ~3.5 ms,
/// zero `cudaHostAlloc`!) and recycles any evicted/replaced buffer back into `kv.swa_pinned_pool`!
fn finalize_active_job(
    mut job: ActiveJob,
    engine: &mut GlimmerEngine,
    pool: &mut PagedKvPool,
    free_dflash_slots: &mut VecDeque<usize>,
    metrics: &Arc<RwLock<MetricsSnapshot>>,
) {
    if let Some(t0) = job.decode_start {
        job.stats.decode_ms = t0.elapsed().as_secs_f64() * 1000.0;
    }
    job.stats.generated_tokens = job.generated_count;
    // Capture cancel state BEFORE emitting Finished (client close after [DONE] sets cancel=true!).
    let was_cancelled = job.req.cancel.load(Ordering::Relaxed);

    if let Ok(mut m) = metrics.write() {
        m.requests_total += 1;
        m.prompt_tokens_total += job.stats.prompt_tokens as u64;
        m.cached_tokens_total += job.stats.cached_tokens as u64;
        m.generated_tokens_total += job.stats.generated_tokens as u64;
        m.dflash_steps_total += job.stats.dflash_steps as u64;
        m.dflash_drafted_total += job.stats.dflash_drafted as u64;
        m.dflash_accepted_total += job.stats.dflash_accepted as u64;
        m.prefill_seconds_total += job.stats.prefill_ms * 1e-3;
        m.decode_seconds_total += job.stats.decode_ms * 1e-3;
    }

    let hit_stop_pre_flush = job.parser.hit_stop();
    let flushed = job.parser.flush_all();
    let hit_stop = hit_stop_pre_flush || job.parser.hit_stop();
    for delta in flushed {
        let delta_lps = if let StreamDelta::Content(ref s) = delta {
            drain_emitted_logprobs(
                &mut job.pending_content_logprobs,
                s.len(),
                !hit_stop,
                &mut job.content_logprobs,
            )
        } else {
            Vec::new()
        };
        let _ = job.req.event_tx.send(JobEvent::Delta { delta, logprobs: delta_lps });
    }
    if !hit_stop && !job.pending_content_logprobs.is_empty() {
        while let Some(lp) = job.pending_content_logprobs.pop_front() {
            job.content_logprobs.push(lp);
        }
    } else {
        job.pending_content_logprobs.clear();
    }
    let streamed_tool_calls = job.parser.streamed_tool_calls();
    let mut parsed = job.parser.finalize();
    if job.req.is_json_mode && !parsed.content.is_empty() {
        parsed.content = strip_json_markdown_fence(&parsed.content);
    }
    let logprobs = if job.req.params.want_logprobs {
        Some(job.content_logprobs)
    } else {
        None
    };
    let _ = job.req.event_tx.send(JobEvent::Finished {
        parsed,
        stats: job.stats,
        hit_stop,
        streamed_tool_calls,
        logprobs,
    });

    // Register completed conversation's full pages into warm Radix+SWA cache using pooled pinned DDR4!
    if !was_cancelled
        && job.prefill_pos == job.prompt_tokens.len()
        && job.all_tokens.len() >= 128
        && job.abl_prefix_clean
    {
        if let Ok(swa_snap) = engine.kv.snapshot_swa_slot_pooled(job.swa_slot, &engine.stream) {
            let df_snap = if let Some(ds) = job.dflash_slot.filter(|_| job.dflash_synced) {
                engine
                    .dflash
                    .as_ref()
                    .filter(|df| df.slot_valid_start(ds) <= job.all_tokens.len().saturating_sub(df.swa_window))
                    .and_then(|df| df.park_rings_slot(ds, &engine.stream).ok())
                    .inspect(|_| {
                        let _ = engine.stream.sync();
                    })
            } else {
                None
            };
            if let Some(evicted) = pool.register_prefix_full(
                &job.all_tokens,
                &job.block_table,
                swa_snap,
                Some(job.swa_slot),
                df_snap,
                job.swa_earliest_valid,
                job.abl_on,
                &job.media_spans,
            ) {
                engine.kv.recycle_swa_pinned(evicted);
            }
        }
    }
    for orphaned in pool.prune_orphaned_swa_snapshots() {
        engine.kv.recycle_swa_pinned(orphaned);
    }
    if let Some(ds) = job.dflash_slot.take() {
        free_dflash_slots.push_back(ds);
    }
    pool.release_pages(&job.block_table);
    pool.free_swa_slot(job.swa_slot);
}

/// Drain byte-aligned `TokenLogprob` entries corresponding to an emitted `StreamDelta::Content` string.
/// When `drain_all` is true (no stop-sequence holdback and no incomplete UTF-8 tail), flushes the entire
/// pending queue so multi-token UTF-8 characters (e.g. 4-token `🚀`) emit every byte's logprob cleanly!
fn drain_emitted_logprobs(
    pending: &mut VecDeque<TokenLogprob>,
    emitted_bytes: usize,
    drain_all: bool,
    collected: &mut Vec<TokenLogprob>,
) -> Vec<TokenLogprob> {
    if pending.is_empty() || emitted_bytes == 0 {
        return Vec::new();
    }
    let mut out = Vec::new();
    if drain_all {
        while let Some(lp) = pending.pop_front() {
            collected.push(lp.clone());
            out.push(lp);
        }
        return out;
    }
    let mut acc = 0usize;
    while let Some(front) = pending.front() {
        let blen = front.bytes.len().max(1);
        if acc + blen <= emitted_bytes || acc == 0 {
            let lp = pending.pop_front().unwrap();
            acc += blen;
            collected.push(lp.clone());
            out.push(lp);
            if acc >= emitted_bytes {
                break;
            }
        } else {
            break;
        }
    }
    out
}

fn push_and_check_finish(
    job: &mut ActiveJob,
    tok: u32,
    logprob: Option<TokenLogprob>,
    tokenizer: &glimmer_core::tokenizer::GlimmerTokenizer,
) -> bool {
    job.generated_count += 1;
    *job.token_counts.entry(tok).or_insert(0) += 1;
    if let Some(ref mut gd) = job.guards {
        gd.commit_token(tok, tokenizer);
    }
    let was_content = job.parser.is_in_content_channel();
    if was_content && tok < 200_000 {
        if let Some(lp) = logprob {
            job.pending_content_logprobs.push_back(lp);
        }
    }
    let deltas = job.parser.push_token_id(tok, tokenizer);
    let drain_all = job.req.stop_sequences.is_empty() && job.parser.pending_content_bytes() == 0;
    for delta in deltas {
        let delta_lps = if let StreamDelta::Content(ref s) = delta {
            drain_emitted_logprobs(
                &mut job.pending_content_logprobs,
                s.len(),
                drain_all,
                &mut job.content_logprobs,
            )
        } else {
            Vec::new()
        };
        if job
            .req
            .event_tx
            .send(JobEvent::Delta {
                delta,
                logprobs: delta_lps,
            })
            .is_err()
        {
            return true;
        }
    }
    job.parser.hit_stop()
        || tok == EOS_ID
        || tok == EOT_ID
        || job.generated_count >= job.req.params.max_tokens
        || job.req.cancel.load(Ordering::Relaxed)
}

fn paused_ddr4_bytes(paused: &VecDeque<PausedJob>) -> usize {
    paused
        .iter()
        .map(|p| {
            let s = if p.swa_offload.is_pinned() { p.swa_offload.len_bytes() } else { 0 };
            let g = p
                .global_offload
                .as_ref()
                .map(|(b, _)| if b.is_pinned() { b.len_bytes() } else { 0 })
                .unwrap_or(0);
            s + g
        })
        .sum()
}

/// Spill oldest paused DDR4 buffers to NVMe (`<paused_dir>/job_<id>_*.bin`) if DDR4 budget is exceeded!
fn enforce_paused_ddr4_budget(
    paused: &mut VecDeque<PausedJob>,
    budget: usize,
    paused_dir: &PathBuf,
) {
    let mut cur_bytes = paused_ddr4_bytes(paused);
    if cur_bytes <= budget {
        return;
    }
    for pj in paused.iter_mut() {
        if paused_ddr4_bytes_single(pj) == 0 {
            continue;
        }
        let id = pj.job.id;
        if pj.swa_offload.is_pinned() {
            let sz = pj.swa_offload.len_bytes();
            let path = paused_dir.join(format!("job_{id}_swa.bin"));
            if let Err(e) = pj.swa_offload.spill_to_nvme(path) {
                eprintln!("[glimmer-pause] NVMe SWA spill failed for job {id}: {e}");
            } else {
                cur_bytes = cur_bytes.saturating_sub(sz);
                eprintln!("[glimmer-pause] Spilled paused job {id} SWA ({:.1} MiB) to NVMe Tier-2", sz as f64 / (1024.0 * 1024.0));
            }
        }
        if let Some((ref mut gbuf, _)) = pj.global_offload {
            if gbuf.is_pinned() {
                let sz = gbuf.len_bytes();
                let path = paused_dir.join(format!("job_{id}_global.bin"));
                if let Err(e) = gbuf.spill_to_nvme(path) {
                    eprintln!("[glimmer-pause] NVMe Global spill failed for job {id}: {e}");
                } else {
                    cur_bytes = cur_bytes.saturating_sub(sz);
                    eprintln!("[glimmer-pause] Spilled paused job {id} Global KV ({:.1} MiB) to NVMe Tier-2", sz as f64 / (1024.0 * 1024.0));
                }
            }
        }
        if cur_bytes <= budget {
            break;
        }
    }
}

fn paused_ddr4_bytes_single(pj: &PausedJob) -> usize {
    let s = if pj.swa_offload.is_pinned() { pj.swa_offload.len_bytes() } else { 0 };
    let g = pj
        .global_offload
        .as_ref()
        .map(|(b, _)| if b.is_pinned() { b.len_bytes() } else { 0 })
        .unwrap_or(0);
    s + g
}

/// Offload VRAM Global KV pages of paused jobs to DDR4/NVMe on demand if the 1M VRAM pool needs space!
fn free_vram_pages_from_paused(
    paused: &mut VecDeque<PausedJob>,
    needed_pages: usize,
    engine: &GlimmerEngine,
    pool: &mut PagedKvPool,
    budget: usize,
    paused_dir: &PathBuf,
) {
    if pool.can_alloc_pages(needed_pages) {
        return;
    }
    for pj in paused.iter_mut() {
        if pj.global_offload.is_some() || pj.job.block_table.is_empty() {
            continue;
        }
        let n_pages = pj.job.block_table.len();
        let t0 = Instant::now();
        match engine.kv.park_global_pages(&pj.job.block_table, &engine.stream) {
            Ok(g_buf) => {
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                pool.release_pages(&pj.job.block_table);
                pj.job.block_table.clear();
                pj.global_offload = Some((OffloadedBuf::Pinned(g_buf), n_pages));
                eprintln!(
                    "[glimmer-pause] Offloaded paused job {} Global KV ({n_pages} pages / {} tok) to DDR4 in {:.2} ms",
                    pj.job.id,
                    n_pages * PAGE_SIZE,
                    ms
                );
                if pool.can_alloc_pages(needed_pages) {
                    break;
                }
            }
            Err(e) => {
                eprintln!("[glimmer-pause] Failed to offload Global pages for job {}: {e}", pj.job.id);
            }
        }
    }
    enforce_paused_ddr4_budget(paused, budget, paused_dir);
}

/// Spawn the Unified Paged GPU Scheduler thread (`v2.1.0`)!
///
/// Features:
/// - **#1 Bucketed Batched Decode CUDA Graphs** (`B ∈ {2,4,8,12,16}`) + **Short-Prefill Drain**
/// - **#2 Unified Paged DFlash 2** (Zero Mode Switching + Warm Radix across waves + Instant Mid-Stream Join)
/// - **#3 Direct GPU-to-GPU D2D SWA Forking** (`0.11 ms` vs `3.9 ms` H2D)
/// - **#4 Priority Lane with Pause-and-Offload** (DDR4 Tier-1 SWA + on-demand Global KV offload + NVMe Tier-2 spill + seamless resume!)
/// - **#5 Q8_0 SWA Ring** (`--swa-q8`), **#6 Paged v2 TC >32K Batched Decode**, **#7 Full JSON Schema FSM**!
pub fn spawn_scheduler(mut engine: GlimmerEngine, cfg: SchedulerConfig) -> SchedulerHandle {
    let (cmd_tx, mut cmd_rx) = mpsc::unbounded_channel::<SchedulerCmd>();
    let initial_health = snapshot_health(&engine, &cfg, 0, 0, 0, 0, 0, 0, 0);
    let health = Arc::new(RwLock::new(initial_health));
    let health_bg = Arc::clone(&health);
    let metrics = Arc::new(RwLock::new(MetricsSnapshot::default()));
    let metrics_bg = Arc::clone(&metrics);
    let scheduler_state = Arc::new(AtomicU8::new(SCHED_STATE_IDLE));
    let sched_state_bg = Arc::clone(&scheduler_state);
    let last_activity_unix = Arc::new(AtomicU64::new(unix_secs_now()));
    let last_act_bg = Arc::clone(&last_activity_unix);

    std::thread::Builder::new()
        .name("glimmer-gpu-scheduler".to_string())
        .spawn(move || {
            let sched_state_panic = Arc::clone(&sched_state_bg);
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            let mut pool = PagedKvPool::new(cfg.max_ctx, engine.kv.max_batch);
            if let Some(ref snap_dir) = cfg.slot_snapshot_dir {
                let _ = engine.kv.load_paged_radix_from_dir(&mut pool, snap_dir, &engine.stream);
            }
            let paused_dir = cfg
                .slot_snapshot_dir
                .as_ref()
                .map(|d| d.join("paused"))
                .unwrap_or_else(|| PathBuf::from("/tmp/glimmer-paused"));

            let mut next_job_id: u64 = 1;
            let mut pending: VecDeque<PreparedJob> = VecDeque::new();
            let mut active_prefill: VecDeque<ActiveJob> = VecDeque::new();
            let mut active_decode: Vec<ActiveJob> = Vec::new();
            let mut paused: VecDeque<PausedJob> = VecDeque::new();
            let mut free_dflash_slots: VecDeque<usize> = (0..MAX_DFLASH_SLOTS).collect();
            let mut d2d_swa_forks: u64 = 0;
            let mut h2d_swa_restores: u64 = 0;
            let mut total_pauses: u64 = 0;
            let mut shutdown_ack: Option<oneshot::Sender<()>> = None;

            let update_health = |eng: &GlimmerEngine,
                                 act: usize,
                                 q: usize,
                                 pz: usize,
                                 rp: usize,
                                 d2d: u64,
                                 h2d: u64,
                                 tp: u64| {
                last_act_bg.store(unix_secs_now(), Ordering::Relaxed);
                if let Ok(mut h) = health_bg.write() {
                    *h = snapshot_health(eng, &cfg, act, q, pz, rp, d2d, h2d, tp);
                }
            };

            let drain_cmds = |cmd_rx: &mut mpsc::UnboundedReceiver<SchedulerCmd>,
                              eng: &mut GlimmerEngine,
                              pending: &mut VecDeque<PreparedJob>,
                              next_job_id: &mut u64,
                              shutdown_ack: &mut Option<oneshot::Sender<()>>| {
                while let Ok(cmd) = cmd_rx.try_recv() {
                    last_act_bg.store(unix_secs_now(), Ordering::Relaxed);
                    match cmd {
                        SchedulerCmd::Submit(mut req) => {
                            if req.cancel.load(Ordering::Relaxed) {
                                continue;
                            }
                            match prepare_multimodal_prompt(eng, &mut req, &cfg) {
                                Ok((prompt_tokens, sys_snap_pos, vision_map, media_spans)) => {
                                    let id = *next_job_id;
                                    *next_job_id += 1;
                                    enqueue_by_priority(
                                        pending,
                                        PreparedJob {
                                            id,
                                            req,
                                            prompt_tokens,
                                            sys_snap_pos,
                                            vision_map,
                                            media_spans,
                                        },
                                    );
                                }
                                Err(e) => {
                                    if let Ok(mut m) = metrics_bg.write() {
                                        m.requests_total += 1;
                                        m.requests_errors_total += 1;
                                    }
                                    let _ = req.event_tx.send(JobEvent::Error(e.to_string()));
                                }
                            }
                        }
                        SchedulerCmd::EncodeStreamFrame {
                            rgb,
                            prev_rgb,
                            width,
                            height,
                            content_hash,
                            max_tokens,
                            temporal_pair,
                            time_s,
                            reply,
                        } => {
                            let res = eng.encode_stream_rgb(
                                &rgb,
                                prev_rgb.as_deref(),
                                width,
                                height,
                                content_hash,
                                max_tokens,
                                temporal_pair,
                                time_s,
                            );
                            let _ = reply.send(res);
                        }
                        SchedulerCmd::Shutdown(tx) => {
                            *shutdown_ack = Some(tx);
                            break;
                        }
                    }
                }
            };

            loop {
                // Clean up any cancelled paused jobs immediately
                let mut pi = 0;
                while pi < paused.len() {
                    if paused[pi].job.req.cancel.load(Ordering::Relaxed) {
                        if let Some(pj) = paused.remove(pi) {
                            pool.release_pages(&pj.job.block_table);
                        }
                    } else {
                        pi += 1;
                    }
                }

                // 1. Block when completely idle until a command arrives
                if pending.is_empty()
                    && active_prefill.is_empty()
                    && active_decode.is_empty()
                    && paused.is_empty()
                {
                    if shutdown_ack.is_some() {
                        break;
                    }
                    engine.kv.evict_expired();
                    sched_state_bg.store(SCHED_STATE_IDLE, Ordering::Relaxed);
                    update_health(
                        &engine,
                        0,
                        0,
                        0,
                        pool.cached_radix_pages(),
                        d2d_swa_forks,
                        h2d_swa_restores,
                        total_pauses,
                    );

                    let recv_cmd = cmd_rx.blocking_recv();
                    sched_state_bg.store(SCHED_STATE_BUSY, Ordering::Relaxed);
                    last_act_bg.store(unix_secs_now(), Ordering::Relaxed);
                    match recv_cmd {
                        Some(SchedulerCmd::Submit(mut req)) => {
                            if !req.cancel.load(Ordering::Relaxed) {
                                let prio = req.priority;
                                match prepare_multimodal_prompt(&mut engine, &mut req, &cfg) {
                                    Ok((prompt_tokens, sys_snap_pos, vision_map, media_spans)) => {
                                        let id = next_job_id;
                                        next_job_id += 1;
                                        enqueue_by_priority(
                                            &mut pending,
                                            PreparedJob {
                                                id,
                                                req,
                                                prompt_tokens,
                                                sys_snap_pos,
                                                vision_map,
                                                media_spans,
                                            },
                                        );
                                        // Brief 5 ms coalesce ONLY for normal-priority large prompts (>1024 tok)
                                        // so parallel bursts land together without delaying HA!
                                        if prio == 0
                                            && pending.len() == 1
                                            && pending[0].prompt_tokens.len() >= 1024
                                            && engine.kv.max_batch > 1
                                        {
                                            std::thread::sleep(Duration::from_millis(5));
                                        }
                                    }
                                    Err(e) => {
                                        if let Ok(mut m) = metrics_bg.write() {
                                            m.requests_total += 1;
                                            m.requests_errors_total += 1;
                                        }
                                        let _ = req.event_tx.send(JobEvent::Error(e.to_string()));
                                    }
                                }
                            }
                            drain_cmds(&mut cmd_rx, &mut engine, &mut pending, &mut next_job_id, &mut shutdown_ack);
                        }
                        Some(SchedulerCmd::EncodeStreamFrame {
                            rgb,
                            prev_rgb,
                            width,
                            height,
                            content_hash,
                            max_tokens,
                            temporal_pair,
                            time_s,
                            reply,
                        }) => {
                            let res = engine.encode_stream_rgb(
                                &rgb,
                                prev_rgb.as_deref(),
                                width,
                                height,
                                content_hash,
                                max_tokens,
                                temporal_pair,
                                time_s,
                            );
                            let _ = reply.send(res);
                            drain_cmds(&mut cmd_rx, &mut engine, &mut pending, &mut next_job_id, &mut shutdown_ack);
                        }
                        Some(SchedulerCmd::Shutdown(tx)) => {
                            shutdown_ack = Some(tx);
                            break;
                        }
                        None => break,
                    }
                } else {
                    drain_cmds(&mut cmd_rx, &mut engine, &mut pending, &mut next_job_id, &mut shutdown_ack);
                }

                if shutdown_ack.is_some()
                    && active_prefill.is_empty()
                    && active_decode.is_empty()
                    && paused.is_empty()
                {
                    break;
                }

                // 2. #4 Priority Preemption via Pause-and-Offload (NOT discard!)
                // If a high-priority request is waiting and all GPU SWA slots are full with lower-priority jobs,
                // pause ONE victim job to DDR4 (2.1-3.9 ms!) so the high-priority job runs IMMEDIATELY!
                while pending.front().is_some_and(|j| j.req.priority > 0)
                    && pool.free_swa_slot_count() == 0
                {
                    let incoming_prio = pending.front().unwrap().req.priority;
                    let incoming_pages = (pending.front().unwrap().prompt_tokens.len() + PAGE_SIZE - 1) / PAGE_SIZE;

                    // Pick lowest-priority victim from active_decode (smallest seq_len first), else active_prefill
                    let victim_dec_idx = active_decode
                        .iter()
                        .enumerate()
                        .filter(|(_, j)| j.req.priority < incoming_prio)
                        .min_by_key(|(_, j)| (j.req.priority, j.seq_len))
                        .map(|(idx, _)| idx);

                    let victim_opt = if let Some(idx) = victim_dec_idx {
                        Some((active_decode.remove(idx), true))
                    } else {
                        let pf_idx = active_prefill
                            .iter()
                            .enumerate()
                            .filter(|(_, j)| j.req.priority < incoming_prio)
                            .min_by_key(|(_, j)| (j.req.priority, j.prefill_pos))
                            .map(|(idx, _)| idx);
                        pf_idx.and_then(|idx| active_prefill.remove(idx).map(|j| (j, false)))
                    };

                    let Some((mut victim, was_decoding)) = victim_opt else {
                        break; // All active slots are already same or higher priority
                    };

                    let t_pause = Instant::now();
                    match engine.kv.snapshot_swa_slot_pooled(victim.swa_slot, &engine.stream) {
                        Ok(swa_pinned) => {
                            let old_slot = victim.swa_slot;
                            pool.invalidate_live_gpu_slot(old_slot);
                            pool.free_swa_slot(old_slot);
                            if let Some(ds) = victim.dflash_slot.take() {
                                free_dflash_slots.push_back(ds);
                            }
                            victim.dflash_synced = false;

                            // Keep victim's Global KV pages in VRAM unless incoming request needs the pages!
                            let mut global_offload = None;
                            if !pool.can_alloc_pages(incoming_pages) && !victim.block_table.is_empty() {
                                let n_pages = victim.block_table.len();
                                if let Ok(g_pinned) = engine.kv.park_global_pages(&victim.block_table, &engine.stream) {
                                    pool.release_pages(&victim.block_table);
                                    victim.block_table.clear();
                                    global_offload = Some((OffloadedBuf::Pinned(g_pinned), n_pages));
                                }
                            }

                            let pause_ms = t_pause.elapsed().as_secs_f64() * 1000.0;
                            victim.stats.park_ms += pause_ms;
                            total_pauses += 1;
                            eprintln!(
                                "[glimmer-pause] Paused job {} (slot={}, seq_len={}, prio={}) -> DDR4 in {:.2} ms (global_offloaded={}) for priority={} request!",
                                victim.id,
                                old_slot,
                                victim.seq_len,
                                victim.req.priority,
                                pause_ms,
                                global_offload.is_some(),
                                incoming_prio
                            );
                            paused.push_back(PausedJob {
                                job: victim,
                                was_decoding,
                                swa_offload: OffloadedBuf::Pinned(swa_pinned),
                                global_offload,
                                paused_at: Instant::now(),
                            });
                            enforce_paused_ddr4_budget(&mut paused, cfg.paused_ddr4_budget_bytes, &paused_dir);
                        }
                        Err(e) => {
                            eprintln!("[glimmer-pause] Failed to snapshot victim job {}: {e}", victim.id);
                            if was_decoding {
                                active_decode.push(victim);
                            } else {
                                active_prefill.push_back(victim);
                            }
                            break;
                        }
                    }
                }

                // 3. Shared Prefix Pre-Warming (#2 & #3): prefill shared prefix ONCE into Radix+SWA
                //    with live_gpu_slot so all queued requests fork via 0.11 ms GPU-to-GPU D2D!
                if pool.free_swa_slot_count() > 0 && pending.len() >= 2 {
                    if let Some((idx, prefix_len)) = find_shared_prefix_candidate(&pending) {
                        let prewarm_abl = engine.abl.as_ref().is_some_and(|a| !a.has_gate());
                        let prewarm_spans: Vec<MediaSpanIdentity> = pending[idx]
                            .media_spans
                            .iter()
                            .copied()
                            .filter(|s| s.start_pos + s.n_tokens <= prefix_len)
                            .collect();
                        let probe_slice = &pending[idx].prompt_tokens[..prefix_len + 1];
                        let already_cached = pool
                            .match_and_pin_prefix_ex(
                                probe_slice,
                                &prewarm_spans,
                                prewarm_abl,
                                engine.kv.swa_ring,
                                engine.weights.hparams.swa_window,
                            )
                            .map(|(m, pages, _, _, _)| {
                                pool.release_pages(&pages);
                                m >= prefix_len
                            })
                            .unwrap_or(false);
                        if !already_cached {
                            let need_p = (prefix_len + PAGE_SIZE - 1) / PAGE_SIZE;
                            free_vram_pages_from_paused(
                                &mut paused,
                                need_p,
                                &engine,
                                &mut pool,
                                cfg.paused_ddr4_budget_bytes,
                                &paused_dir,
                            );
                            if pool.can_alloc_pages(need_p) {
                                if let Some(tmp_slot) = pool.alloc_swa_slot() {
                                    pool.invalidate_live_gpu_slot(tmp_slot);
                                    let t0 = Instant::now();
                                    let mut tmp_bt = Vec::new();
                                    if pool.ensure_pages(&mut tmp_bt, prefix_len).is_ok() {
                                        let tokens = pending[idx].prompt_tokens[..prefix_len].to_vec();
                                        let vmap = if pending[idx].vision_map.is_empty() {
                                            None
                                        } else {
                                            Some(pending[idx].vision_map.clone())
                                        };
                                        let mut ok = true;
                                        let mut off = 0usize;
                                        while off < prefix_len {
                                            let clen = (prefix_len - off).min(engine.opts.ubatch);
                                            if let Err(e) = engine.prefill_chunk_paged(
                                                tmp_slot,
                                                &tmp_bt,
                                                off,
                                                &tokens[off..off + clen],
                                                vmap.as_ref(),
                                                false,
                                                false,
                                                0,
                                                prewarm_abl,
                                                false,
                                            ) {
                                                eprintln!("[glimmer-batch] shared prefix prefill error: {e}");
                                                ok = false;
                                                break;
                                            }
                                            off += clen;
                                        }
                                        if ok {
                                            if let Ok(swa_snap) = engine.kv.snapshot_swa_slot_pooled(tmp_slot, &engine.stream) {
                                                let prewarm_earliest = prefix_len.saturating_sub(engine.kv.swa_ring);
                                                if let Some(evicted) = pool.register_prefix_full(
                                                    &tokens,
                                                    &tmp_bt,
                                                    swa_snap,
                                                    Some(tmp_slot),
                                                    None,
                                                    prewarm_earliest,
                                                    prewarm_abl,
                                                    &prewarm_spans,
                                                ) {
                                                    engine.kv.recycle_swa_pinned(evicted);
                                                }
                                                eprintln!(
                                                    "[glimmer-batch] Pre-warmed shared Radix+SWA prefix ({prefix_len} tok, live_slot={tmp_slot}, abl={prewarm_abl}, queued={}) in {:.1} ms",
                                                    pending.len(),
                                                    t0.elapsed().as_secs_f64() * 1000.0
                                                );
                                            }
                                        }
                                        pool.release_pages(&tmp_bt);
                                    }
                                    pool.free_swa_slot(tmp_slot);
                                }
                            }
                        }
                    }
                }

                // 4. Admit High-Priority Pending -> Resume Paused Jobs -> Admit Normal Pending!
                while pool.free_swa_slot_count() > 0 {
                    // Decide whether to admit a high-priority pending job, resume a paused job, or admit normal pending!
                    let top_pending_prio = pending.front().map(|j| j.req.priority);
                    let top_paused_prio = paused.front().map(|p| p.job.req.priority);

                    let should_resume_paused = match (top_pending_prio, top_paused_prio) {
                        (Some(pp), Some(zp)) => zp >= pp, // Resume paused before new jobs of same/lower priority!
                        (None, Some(_)) => true,
                        _ => false,
                    };

                    if should_resume_paused {
                        let Some(mut pj) = paused.pop_front() else { break };
                        if pj.job.req.cancel.load(Ordering::Relaxed) {
                            pool.release_pages(&pj.job.block_table);
                            continue;
                        }
                        let Some(swa_slot) = pool.alloc_swa_slot() else {
                            paused.push_front(pj);
                            break;
                        };
                        let t_res = Instant::now();
                        pool.invalidate_live_gpu_slot(swa_slot);

                        // Restore Global KV pages if they were offloaded
                        if let Some((g_off, n_pages)) = pj.global_offload.take() {
                            free_vram_pages_from_paused(
                                &mut paused,
                                n_pages,
                                &engine,
                                &mut pool,
                                cfg.paused_ddr4_budget_bytes,
                                &paused_dir,
                            );
                            let mut new_bt = Vec::with_capacity(n_pages);
                            let mut alloc_ok = true;
                            for _ in 0..n_pages {
                                match pool.alloc_page() {
                                    Ok(pid) => new_bt.push(pid),
                                    Err(e) => {
                                        let _ = pj.job.req.event_tx.send(JobEvent::Error(e.to_string()));
                                        alloc_ok = false;
                                        break;
                                    }
                                }
                            }
                            if !alloc_ok {
                                pool.release_pages(&new_bt);
                                pool.free_swa_slot(swa_slot);
                                continue;
                            }
                            match g_off.into_pinned().and_then(|gb| engine.kv.restore_global_pages(&new_bt, &gb, &engine.stream)) {
                                Ok(()) => {
                                    pj.job.block_table = new_bt;
                                }
                                Err(e) => {
                                    let _ = pj.job.req.event_tx.send(JobEvent::Error(e.to_string()));
                                    pool.release_pages(&new_bt);
                                    pool.free_swa_slot(swa_slot);
                                    continue;
                                }
                            }
                        }

                        match pj.swa_offload.into_pinned().and_then(|sb| {
                            engine.kv.restore_swa_slot(swa_slot, &sb, &engine.stream)?;
                            engine.stream.sync()?;
                            engine.kv.recycle_swa_pinned(sb);
                            Ok(())
                        }) {
                            Ok(()) => {
                                let res_ms = t_res.elapsed().as_secs_f64() * 1000.0;
                                pj.job.swa_slot = swa_slot;
                                pj.job.stats.restore_ms += res_ms;
                                let paused_dur_ms = pj.paused_at.elapsed().as_secs_f64() * 1000.0;
                                eprintln!(
                                    "[glimmer-pause] Resumed job {} into slot={swa_slot} (seq_len={}) in {:.2} ms after {:.0} ms paused!",
                                    pj.job.id, pj.job.seq_len, res_ms, paused_dur_ms
                                );
                                if pj.was_decoding {
                                    active_decode.push(pj.job);
                                } else {
                                    active_prefill.push_front(pj.job);
                                }
                            }
                            Err(e) => {
                                let _ = pj.job.req.event_tx.send(JobEvent::Error(e.to_string()));
                                pool.release_pages(&pj.job.block_table);
                                pool.free_swa_slot(swa_slot);
                            }
                        }
                        continue;
                    }

                    // Otherwise admit from `pending`
                    let Some(job) = pending.pop_front() else { break };
                    if job.req.cancel.load(Ordering::Relaxed) {
                        continue;
                    }
                    let Some(swa_slot) = pool.alloc_swa_slot() else {
                        pending.push_front(job);
                        break;
                    };

                    let mut cached_len = 0usize;
                    let mut swa_earliest_valid = 0usize;
                    let mut block_table = Vec::new();
                    let mut restore_ms = 0.0f64;
                    let initial_abl_on = engine.abl.as_ref().is_some_and(|a| !a.has_gate());
                    let mut dflash_slot = if engine.opts.use_dflash && engine.dflash.is_some() {
                        free_dflash_slots.pop_front()
                    } else {
                        None
                    };
                    let mut restored_dflash_ring = false;

                    if let Some((p_len, pinned_pages, swa_key, live_slot, inherited_earliest)) =
                        pool.match_and_pin_prefix_ex(
                            &job.prompt_tokens,
                            &job.media_spans,
                            initial_abl_on,
                            engine.kv.swa_ring,
                            engine.weights.hparams.swa_window,
                        )
                    {
                        let t_r = Instant::now();
                        let restored = if let Some(src_slot) = live_slot {
                            // #3 Direct GPU-to-GPU D2D SWA Forking (0.11 ms, or 0.00 ms if src == dst!)
                            let ok = if src_slot == swa_slot {
                                true
                            } else {
                                pool.invalidate_live_gpu_slot(swa_slot);
                                engine.kv.copy_swa_slot_d2d(src_slot, swa_slot, &engine.stream).is_ok()
                                    && engine.stream.sync().is_ok()
                            };
                            if ok {
                                d2d_swa_forks += 1;
                            }
                            ok
                        } else {
                            pool.invalidate_live_gpu_slot(swa_slot);
                            if let Some(snap) = pool.get_swa_snapshot(&swa_key) {
                                let ok = engine.kv.restore_swa_slot(swa_slot, snap, &engine.stream).is_ok()
                                    && engine.stream.sync().is_ok();
                                if ok {
                                    h2d_swa_restores += 1;
                                    // Mark this freshly restored slot as live template so any sibling jobs
                                    // admitted in THIS same tick fork via 0.11 ms D2D before we prefill!
                                    pool.set_live_gpu_slot(&swa_key, swa_slot);
                                }
                                ok
                            } else {
                                false
                            }
                        };
                        if restored {
                            restore_ms = t_r.elapsed().as_secs_f64() * 1000.0;
                            cached_len = p_len;
                            swa_earliest_valid = inherited_earliest;
                            block_table = pinned_pages;
                            // Restore cached 13.1 MiB DFlash 2 ring into this job's `dflash_slot` (~0.5 ms)
                            // so Turn 2+ immediately hits full DFlash 2 speed on token #1!
                            if let (Some(ds), Some(df), Some(df_buf)) = (
                                dflash_slot,
                                engine.dflash.as_mut(),
                                pool.get_dflash_snapshot(&swa_key),
                            ) {
                                if df.restore_rings_slot(ds, df_buf, &engine.stream).is_ok() {
                                    let _ = engine.stream.sync();
                                    df.set_slot_valid_start(ds, 0);
                                    restored_dflash_ring = true;
                                }
                            }
                        } else {
                            pool.release_pages(&pinned_pages);
                        }
                    } else {
                        pool.invalidate_live_gpu_slot(swa_slot);
                    }
                    // If we hold a DFlash slot without a restored ring, clear it & set valid_start = cached_len
                    // so drafter attention NEVER reads stale K/V left behind by a previous occupant!
                    if let (Some(ds), Some(ref mut df)) = (dflash_slot, engine.dflash.as_mut()) {
                        if !restored_dflash_ring {
                            let _ = df.reset_slot(ds, cached_len, &engine.stream);
                        }
                    }

                    let need_new_pages = ((job.prompt_tokens.len() + PAGE_SIZE - 1) / PAGE_SIZE)
                        .saturating_sub(block_table.len());
                    free_vram_pages_from_paused(
                        &mut paused,
                        need_new_pages,
                        &engine,
                        &mut pool,
                        cfg.paused_ddr4_budget_bytes,
                        &paused_dir,
                    );

                    if let Err(e) = pool.ensure_pages(&mut block_table, job.prompt_tokens.len()) {
                        if let Some(ds) = dflash_slot.take() {
                            free_dflash_slots.push_back(ds);
                        }
                        pool.release_pages(&block_table);
                        pool.free_swa_slot(swa_slot);
                        let _ = job.req.event_tx.send(JobEvent::Error(e.to_string()));
                        continue;
                    }

                    let rng_state = init_rng_state(job.req.params.seed);
                    let guards = build_sampling_guards(&job.req);
                    let tool_param_types = extract_tool_param_types(job.req.tools.as_deref());
                    let parser = GlimmerStreamParser::with_options_and_types(
                        job.req.started_in_user,
                        job.req.stop_sequences.clone(),
                        job.req.forced_tool_prefix.as_deref(),
                        if tool_param_types.is_empty() {
                            None
                        } else {
                            Some(tool_param_types)
                        },
                    );
                    let stats = GenerationStats {
                        prompt_tokens: job.prompt_tokens.len(),
                        cached_tokens: cached_len,
                        restore_ms,
                        ..Default::default()
                    };
                    let prompt_len = job.prompt_tokens.len();
                    let all_tokens = job.prompt_tokens[..cached_len].to_vec();
                    let prio = job.req.priority;
                    let active = ActiveJob {
                        id: job.id,
                        req: job.req,
                        prompt_tokens: job.prompt_tokens,
                        sys_snap_pos: job.sys_snap_pos,
                        all_tokens,
                        vision_map: job.vision_map,
                        media_spans: job.media_spans,
                        swa_slot,
                        block_table,
                        prefill_pos: cached_len,
                        seq_len: prompt_len,
                        swa_earliest_valid,
                        next_tok: 0,
                        generated_count: 0,
                        token_counts: HashMap::new(),
                        guards,
                        parser,
                        rng_state,
                        stats,
                        prefill_burst_start: None,
                        decode_start: None,
                        abl_on: initial_abl_on,
                        abl_prefix_clean: true,
                        dflash_slot,
                        dflash_synced: restored_dflash_ring && cached_len == prompt_len,
                        spec_ema_tok_per_step: 3.5,
                        spec_steps_seen: 0,
                        spec_cooldown: 0,
                        content_logprobs: Vec::new(),
                        pending_content_logprobs: VecDeque::new(),
                    };
                    if prio > 0 {
                        active_prefill.push_front(active);
                    } else {
                        active_prefill.push_back(active);
                    }
                }

                update_health(
                    &engine,
                    active_prefill.len() + active_decode.len(),
                    pending.len(),
                    paused.len(),
                    pool.cached_radix_pages(),
                    d2d_swa_forks,
                    h2d_swa_restores,
                    total_pauses,
                );

                // 5. #1 Short-Prefill Drain + Chunked Prefill!
                //    - Drains short prefills (`remaining <= ubatch`, up to 2048 tokens/tick) so B=16 hits
                //      full batch CUDA Graph on Tick 1!
                //    - Long prefills (`remaining > ubatch`) advance 1 ubatch (512 tok) per tick to keep ITL smooth!
                let mut prefill_toks_this_tick = 0usize;
                let max_prefill_toks_this_tick = 2048usize;

                while let Some(mut job) = active_prefill.pop_front() {
                    if job.req.cancel.load(Ordering::Relaxed) {
                        if let Some(ds) = job.dflash_slot.take() {
                            free_dflash_slots.push_back(ds);
                        }
                        pool.release_pages(&job.block_table);
                        pool.free_swa_slot(job.swa_slot);
                        continue;
                    }
                    let rem = job.prompt_tokens.len() - job.prefill_pos;
                    let is_short = rem <= engine.opts.ubatch;
                    if prefill_toks_this_tick > 0 && (!is_short || prefill_toks_this_tick + rem > max_prefill_toks_this_tick) {
                        active_prefill.push_front(job);
                        break;
                    }

                    let mut clen = rem.min(engine.opts.ubatch);
                    // Bug 1 (Marconi/FrontierReplay): Split chunk cleanly at the page-aligned system+tools
                    // boundary (`>= 256` tok) so brand-new chats with the same system prompt + tools reuse it!
                    if job.sys_snap_pos >= 256
                        && job.sys_snap_pos > job.prefill_pos
                        && job.sys_snap_pos < job.prefill_pos + clen
                    {
                        clen = job.sys_snap_pos - job.prefill_pos;
                    }
                    let is_last = job.prefill_pos + clen == job.prompt_tokens.len();
                    if job.prefill_burst_start.is_none() {
                        job.prefill_burst_start = Some(Instant::now());
                    }
                    let eval_gate = is_last && engine.abl.as_ref().is_some_and(|a| a.has_gate());
                    last_act_bg.store(unix_secs_now(), Ordering::Relaxed);

                    // Populate this job's dedicated DFlash 2 ring slot (`0..4`) whenever total active <= 4!
                    let total_active_now = active_prefill.len() + active_decode.len() + 1;
                    let df_slot = job.dflash_slot.unwrap_or(0);
                    let record_taps = job.dflash_slot.is_some()
                        && total_active_now <= MAX_DFLASH_SLOTS
                        && engine.opts.use_dflash
                        && engine.dflash.as_ref().is_some_and(|df| {
                            job.prefill_pos + clen > job.prompt_tokens.len().saturating_sub(df.swa_window)
                        });

                    // Writing new tokens to `job.swa_slot` invalidates any D2D template pointing to it!
                    pool.invalidate_live_gpu_slot(job.swa_slot);

                    let res = engine.prefill_chunk_paged(
                        job.swa_slot,
                        &job.block_table,
                        job.prefill_pos,
                        &job.prompt_tokens[job.prefill_pos..job.prefill_pos + clen],
                        if job.vision_map.is_empty() {
                            None
                        } else {
                            Some(&job.vision_map)
                        },
                        is_last,
                        record_taps,
                        df_slot,
                        job.abl_on,
                        eval_gate,
                    );
                    match res {
                        Ok(()) => {
                            job.all_tokens.extend_from_slice(&job.prompt_tokens[job.prefill_pos..job.prefill_pos + clen]);
                            job.prefill_pos += clen;
                            job.swa_earliest_valid = job
                                .swa_earliest_valid
                                .max(job.prefill_pos.saturating_sub(engine.kv.swa_ring));
                            prefill_toks_this_tick += clen;

                            // Bug 1 (System+tools boundary snapshot): Cache the exact SWA ring at `sys_snap_pos`
                            // so future new conversations sharing the same system prompt & tools hit ~95%+ cache!
                            if !is_last
                                && job.sys_snap_pos >= 256
                                && job.prefill_pos == job.sys_snap_pos
                                && job.abl_prefix_clean
                                && !pool.has_exact_swa_snapshot(&job.all_tokens, &job.media_spans, job.abl_on)
                            {
                                if let Ok(swa_snap) =
                                    engine.kv.snapshot_swa_slot_pooled(job.swa_slot, &engine.stream)
                                {
                                    if let Some(evicted) = pool.register_prefix_full(
                                        &job.all_tokens,
                                        &job.block_table,
                                        swa_snap,
                                        None,
                                        None,
                                        job.swa_earliest_valid,
                                        job.abl_on,
                                        &job.media_spans,
                                    ) {
                                        engine.kv.recycle_swa_pinned(evicted);
                                    }
                                }
                            }

                            if is_last {
                                let _ = engine.stream.sync();
                                if let Some(t_b) = job.prefill_burst_start.take() {
                                    job.stats.prefill_ms += t_b.elapsed().as_secs_f64() * 1000.0;
                                }
                                if record_taps {
                                    job.dflash_synced = true;
                                }
                                if eval_gate {
                                    if let Ok(score) = engine.abl.as_ref().unwrap().read_gate_score(&engine.stream) {
                                        job.stats.abl_gate_score = Some(score);
                                        if score > 0.0 {
                                            if !job.abl_on {
                                                job.abl_prefix_clean = false;
                                            }
                                            job.abl_on = true;
                                            job.stats.abl_triggered = true;
                                        }
                                    }
                                }
                                // Bug 1 (Prompt-end snapshot): Save the clean SWA ring BEFORE generation overwrites
                                // the 512-token ring slack — guarantees >90% prefix reuse on multi-turn reasoning chats
                                // even when OpenAI clients drop >512 tokens of `reasoning_content` on the next turn!
                                if job.prompt_tokens.len() >= 128
                                    && job.abl_prefix_clean
                                    && (job.prompt_tokens.len() / PAGE_SIZE) > (job.stats.cached_tokens / PAGE_SIZE)
                                    && !pool.has_exact_swa_snapshot(&job.all_tokens, &job.media_spans, job.abl_on)
                                {
                                    if let Ok(swa_snap) =
                                        engine.kv.snapshot_swa_slot_pooled(job.swa_slot, &engine.stream)
                                    {
                                        if let Some(evicted) = pool.register_prefix_full(
                                            &job.all_tokens,
                                            &job.block_table,
                                            swa_snap,
                                            None,
                                            None,
                                            job.swa_earliest_valid,
                                            job.abl_on,
                                            &job.media_spans,
                                        ) {
                                            engine.kv.recycle_swa_pinned(evicted);
                                        }
                                    }
                                }
                                job.decode_start = Some(Instant::now());
                                match engine.sample_from_prefill_logits(
                                    &job.req.params,
                                    &mut job.rng_state,
                                    &job.token_counts,
                                    job.guards.as_ref(),
                                    job.req.logit_bias.as_ref(),
                                ) {
                                    Ok((tok, lp)) => {
                                        let done = push_and_check_finish(&mut job, tok, lp, &engine.tokenizer);
                                        if done || job.req.params.max_tokens <= 1 {
                                            finalize_active_job(job, &mut engine, &mut pool, &mut free_dflash_slots, &metrics_bg);
                                        } else {
                                            job.next_tok = tok;
                                            active_decode.push(job);
                                        }
                                    }
                                    Err(e) => {
                                        if let Some(ds) = job.dflash_slot.take() {
                                            free_dflash_slots.push_back(ds);
                                        }
                                        if let Ok(mut m) = metrics_bg.write() {
                                            m.requests_total += 1;
                                            m.requests_errors_total += 1;
                                        }
                                        let _ = job.req.event_tx.send(JobEvent::Error(e.to_string()));
                                        pool.release_pages(&job.block_table);
                                        pool.free_swa_slot(job.swa_slot);
                                    }
                                }
                            } else if active_decode.is_empty() && active_prefill.is_empty() {
                                // Bubble-free solo long prefill: keep streaming chunks without host-GPU sync!
                                // Only yield if a high-priority or new pending request arrived.
                                drain_cmds(&mut cmd_rx, &mut engine, &mut pending, &mut next_job_id, &mut shutdown_ack);
                                if pending.is_empty() && !job.req.cancel.load(Ordering::Relaxed) {
                                    active_prefill.push_front(job);
                                    prefill_toks_this_tick = 0; // allow continuous async pipeline!
                                    continue;
                                }
                                let _ = engine.stream.sync();
                                if let Some(t_b) = job.prefill_burst_start.take() {
                                    job.stats.prefill_ms += t_b.elapsed().as_secs_f64() * 1000.0;
                                }
                                active_prefill.push_back(job);
                                break;
                            } else {
                                let _ = engine.stream.sync();
                                if let Some(t_b) = job.prefill_burst_start.take() {
                                    job.stats.prefill_ms += t_b.elapsed().as_secs_f64() * 1000.0;
                                }
                                active_prefill.push_back(job);
                                break;
                            }
                        }
                        Err(e) => {
                            if let Some(ds) = job.dflash_slot.take() {
                                free_dflash_slots.push_back(ds);
                            }
                            let _ = job.req.event_tx.send(JobEvent::Error(e.to_string()));
                            pool.release_pages(&job.block_table);
                            pool.free_swa_slot(job.swa_slot);
                        }
                    }

                    // Check if any high-priority job arrived while draining short prefills
                    drain_cmds(&mut cmd_rx, &mut engine, &mut pending, &mut next_job_id, &mut shutdown_ack);
                    if pending.front().is_some_and(|j| j.req.priority > 0) {
                        break;
                    }
                }

                // 6. Decode Step:
                //    - 6a. Solo Unified Paged DFlash 2 (`B == 1`, offer <= 15)
                //    - 6b. Batched DFlash 2 (`B ∈ 2..=4`, offer = 7/4/3 each, ONE M=16 CUDA Graph verify pass!)
                //    - 6c. Bucketed Batched Decode CUDA Graphs (`B ∈ 5..=16`, or when prefills/pending active)
                if !active_decode.is_empty() {
                    // Remove cancelled / max_ctx jobs first
                    let mut i = 0;
                    while i < active_decode.len() {
                        if active_decode[i].req.cancel.load(Ordering::Relaxed)
                            || active_decode[i].seq_len >= cfg.max_ctx
                        {
                            let job = active_decode.swap_remove(i);
                            finalize_active_job(job, &mut engine, &mut pool, &mut free_dflash_slots, &metrics_bg);
                        } else {
                            i += 1;
                        }
                    }

                    // Opt 5.1: Keep speculative decoding active even while another prompt is chunk-prefilling
                    // in `active_prefill` (gives ~3-4x faster concurrent streaming during 20K-100K prefills!).
                    let need_df_slots = active_decode.iter().filter(|j| j.dflash_slot.is_none()).count();
                    let dflash_eligible = !active_decode.is_empty()
                        && active_decode.len() <= MAX_DFLASH_SLOTS
                        && need_df_slots <= free_dflash_slots.len()
                        && engine.opts.use_dflash
                        && engine.dflash.is_some();

                    if dflash_eligible {
                        // Ensure every active job (B <= 4) owns a dedicated DFlash 2 drafter slot (0..4)
                        for job in &mut active_decode {
                            if job.dflash_slot.is_none() {
                                if let Some(ds) = free_dflash_slots.pop_front() {
                                    job.dflash_slot = Some(ds);
                                    job.dflash_synced = false;
                                }
                            }
                        }
                        // If any active job isn't DFlash-synced yet (e.g. just resumed from pause or dropped from B > 4),
                        // run a 1-token tap-recording sync step for each unsynced job so next tick hits full DFlash 2!
                        let unsynced_idx = active_decode
                            .iter()
                            .position(|j| {
                                j.dflash_slot.is_some()
                                    && !j.dflash_synced
                                    && !(cfg.adaptive_spec && j.spec_cooldown > 0)
                            });
                        if let Some(u_idx) = unsynced_idx {
                            let next_len = active_decode[u_idx].seq_len + 1;
                            let need_p = ((next_len + PAGE_SIZE - 1) / PAGE_SIZE)
                                .saturating_sub(active_decode[u_idx].block_table.len());
                            free_vram_pages_from_paused(
                                &mut paused, need_p, &engine, &mut pool,
                                cfg.paused_ddr4_budget_bytes, &paused_dir,
                            );
                            if let Err(e) = pool.ensure_pages(&mut active_decode[u_idx].block_table, next_len) {
                                let mut job = active_decode.swap_remove(u_idx);
                                if let Some(ds) = job.dflash_slot.take() {
                                    free_dflash_slots.push_back(ds);
                                }
                                let _ = job.req.event_tx.send(JobEvent::Error(e.to_string()));
                                pool.release_pages(&job.block_table);
                                pool.free_swa_slot(job.swa_slot);
                                continue;
                            }
                            pool.invalidate_live_gpu_slot(active_decode[u_idx].swa_slot);
                            let swa_slot = active_decode[u_idx].swa_slot;
                            let df_slot = active_decode[u_idx].dflash_slot.unwrap();
                            let pos = active_decode[u_idx].seq_len;
                            let cur_tok = active_decode[u_idx].next_tok;
                            let abl_on = active_decode[u_idx].abl_on;
                            // Reset DFlash ring slot & set valid_start = pos so drafter attention
                            // NEVER attends over stale K/V left behind by a prior occupant or earlier window!
                            if let Some(ref mut df) = engine.dflash {
                                let _ = df.reset_slot(df_slot, pos, &engine.stream);
                            }
                            let step_res = engine.prefill_chunk_paged(
                                swa_slot, &active_decode[u_idx].block_table, pos, &[cur_tok],
                                None, true, true, df_slot, abl_on, false,
                            );
                            match step_res {
                                Ok(()) => {
                                    let params = active_decode[u_idx].req.params;
                                    let mut rng = active_decode[u_idx].rng_state;
                                    match engine.sample_from_prefill_logits(
                                        &params, &mut rng, &active_decode[u_idx].token_counts,
                                        active_decode[u_idx].guards.as_ref(),
                                        active_decode[u_idx].req.logit_bias.as_ref(),
                                    ) {
                                        Ok((new_tok, new_lp)) => {
                                            let job = &mut active_decode[u_idx];
                                            job.rng_state = rng;
                                            job.all_tokens.push(cur_tok);
                                            job.seq_len += 1;
                                            job.swa_earliest_valid = job
                                                .swa_earliest_valid
                                                .max(job.seq_len.saturating_sub(engine.kv.swa_ring));
                                            job.dflash_synced = true;
                                            if push_and_check_finish(job, new_tok, new_lp, &engine.tokenizer) {
                                                let job = active_decode.swap_remove(u_idx);
                                                finalize_active_job(job, &mut engine, &mut pool, &mut free_dflash_slots, &metrics_bg);
                                            } else {
                                                job.next_tok = new_tok;
                                            }
                                        }
                                        Err(e) => {
                                            let mut job = active_decode.swap_remove(u_idx);
                                            if let Some(ds) = job.dflash_slot.take() {
                                                free_dflash_slots.push_back(ds);
                                            }
                                            let _ = job.req.event_tx.send(JobEvent::Error(e.to_string()));
                                            pool.release_pages(&job.block_table);
                                            pool.free_swa_slot(job.swa_slot);
                                        }
                                    }
                                }
                                Err(e) => {
                                    let mut job = active_decode.swap_remove(u_idx);
                                    if let Some(ds) = job.dflash_slot.take() {
                                        free_dflash_slots.push_back(ds);
                                    }
                                    let _ = job.req.event_tx.send(JobEvent::Error(e.to_string()));
                                    pool.release_pages(&job.block_table);
                                    pool.free_swa_slot(job.swa_slot);
                                }
                            }
                            continue;
                        }
                    }

                    // 6a. Solo Unified Paged DFlash 2 Fast Path (`B == 1`, offer <= 15)
                    //     Adaptive speculation: skip when only <=1 token remains OR rolling yield dropped below target-only break-even!
                    let solo_room_gen = if active_decode.len() == 1 {
                        active_decode[0]
                            .req
                            .params
                            .max_tokens
                            .saturating_sub(active_decode[0].generated_count + 1)
                    } else {
                        0
                    };
                    let solo_cooldown_skip = cfg.adaptive_spec
                        && active_decode.len() == 1
                        && (solo_room_gen <= 1 || active_decode[0].spec_cooldown > 0);
                    let can_solo_dflash = dflash_eligible
                        && active_decode.len() == 1
                        && active_decode[0].dflash_slot.is_some()
                        && active_decode[0].dflash_synced
                        && !solo_cooldown_skip;

                    // 6b. Batched DFlash 2 Fast Path (`B ∈ 2..=4`, ONE captured M=16 CUDA Graph verify pass!)
                    // Only batch together when all active jobs share the same `abl_on` state (zero cross-request ABL leakage!),
                    // and at least one job has non-zero draft budget (skipping drafter when all jobs are near-EOS or in cooldown!).
                    let batch_abl_homogeneous = active_decode.len() >= 2
                        && active_decode.iter().all(|j| j.abl_on == active_decode[0].abl_on);
                    let any_batch_can_draft = active_decode.len() >= 2
                        && active_decode.iter().any(|j| {
                            let room_ctx = cfg.max_ctx.saturating_sub(j.seq_len + 1);
                            let room_gen = j.req.params.max_tokens.saturating_sub(j.generated_count + 1);
                            let in_cd = cfg.adaptive_spec && j.spec_cooldown > 0;
                            !in_cd && room_ctx > 0 && room_gen > 0
                        });
                    let can_batched_dflash = dflash_eligible
                        && batch_abl_homogeneous
                        && active_decode.iter().all(|j| j.dflash_slot.is_some() && j.dflash_synced)
                        && any_batch_can_draft;

                    if can_solo_dflash {
                        let room_ctx = cfg.max_ctx.saturating_sub(active_decode[0].seq_len + 1);
                        let room_gen = active_decode[0]
                            .req
                            .params
                            .max_tokens
                            .saturating_sub(active_decode[0].generated_count + 1);
                        let max_offer = room_ctx.min(room_gen).min(15);
                        let target_len = active_decode[0].seq_len + max_offer + 1;
                        let need_p = ((target_len + PAGE_SIZE - 1) / PAGE_SIZE)
                            .saturating_sub(active_decode[0].block_table.len());
                        free_vram_pages_from_paused(
                            &mut paused,
                            need_p,
                            &engine,
                            &mut pool,
                            cfg.paused_ddr4_budget_bytes,
                            &paused_dir,
                        );
                        if let Err(e) = pool.ensure_pages(&mut active_decode[0].block_table, target_len) {
                            let mut job = active_decode.remove(0);
                            if let Some(ds) = job.dflash_slot.take() {
                                free_dflash_slots.push_back(ds);
                            }
                            let _ = job.req.event_tx.send(JobEvent::Error(e.to_string()));
                            pool.release_pages(&job.block_table);
                            pool.free_swa_slot(job.swa_slot);
                            continue;
                        }
                        pool.invalidate_live_gpu_slot(active_decode[0].swa_slot);

                        let swa_slot = active_decode[0].swa_slot;
                        let df_slot = active_decode[0].dflash_slot.unwrap();
                        let pos = active_decode[0].seq_len;
                        let cur_next = active_decode[0].next_tok;
                        let params = active_decode[0].req.params;
                        let abl_on = active_decode[0].abl_on;
                        let mut rng = active_decode[0].rng_state;

                        let res = engine.dflash_step_paged(
                            swa_slot,
                            df_slot,
                            &active_decode[0].block_table,
                            pos,
                            cur_next,
                            max_offer,
                            &active_decode[0].all_tokens,
                            &params,
                            &mut rng,
                            &active_decode[0].token_counts,
                            active_decode[0].guards.as_ref(),
                            active_decode[0].req.logit_bias.as_ref(),
                            abl_on,
                        );
                        match res {
                            Ok(outcome) => {
                                let job = &mut active_decode[0];
                                job.rng_state = rng;
                                // Tokens committed into KV are [cur_next, accepted_drafts...]
                                job.all_tokens.push(cur_next);
                                for &t in &outcome.emitted_tokens[..outcome.accepted] {
                                    job.all_tokens.push(t);
                                }
                                job.swa_earliest_valid = job
                                    .swa_earliest_valid
                                    .max((pos + outcome.n_written_kv).saturating_sub(engine.kv.swa_ring));
                                job.seq_len += outcome.n_committed_kv;
                                job.stats.dflash_steps += 1;
                                job.stats.dflash_drafted += outcome.drafted;
                                job.stats.dflash_accepted += outcome.accepted;
                                job.stats.dflash_draft_ms += outcome.draft_ms;
                                job.stats.dflash_verify_ms += outcome.verify_ms;
                                for d in 0..outcome.accepted.min(16) {
                                    job.stats.dflash_depth_accepts[d] += 1;
                                }
                                job.spec_steps_seen += 1;
                                job.spec_ema_tok_per_step =
                                    0.75 * job.spec_ema_tok_per_step + 0.25 * (outcome.n_committed_kv as f32);
                                if cfg.adaptive_spec
                                    && job.spec_steps_seen >= 8
                                    && job.spec_ema_tok_per_step < 1.10
                                {
                                    job.spec_cooldown = 16;
                                }

                                let mut stopped = false;
                                let last_tok = *outcome.emitted_tokens.last().unwrap();
                                for (tok, lp) in outcome.emitted_tokens.into_iter().zip(outcome.emitted_logprobs.into_iter()) {
                                    if push_and_check_finish(job, tok, lp, &engine.tokenizer) {
                                        stopped = true;
                                        break;
                                    }
                                }
                                if stopped {
                                    let job = active_decode.remove(0);
                                    finalize_active_job(job, &mut engine, &mut pool, &mut free_dflash_slots, &metrics_bg);
                                } else {
                                    job.next_tok = last_tok;
                                }
                            }
                            Err(e) => {
                                let mut job = active_decode.remove(0);
                                if let Some(ds) = job.dflash_slot.take() {
                                    free_dflash_slots.push_back(ds);
                                }
                                let _ = job.req.event_tx.send(JobEvent::Error(e.to_string()));
                                pool.release_pages(&job.block_table);
                                pool.free_swa_slot(job.swa_slot);
                            }
                        }
                    } else if can_batched_dflash {
                        // Batched DFlash 2 (`B ∈ 2..=4`, Perf #1 Dynamic 16-Row Joint Frontier!):
                        // Sequences in `spec_cooldown` or near-EOS get offer=0 (root only) and donate
                        // all their remaining rows in the 16-row target batch to active peers!
                        let b = active_decode.len();
                        let per_seq_cap = match b {
                            2 => 7usize,
                            3 => 4usize,
                            _ => 3usize,
                        };
                        let mut max_offers = Vec::with_capacity(b);
                        let mut page_ok = true;
                        for idx in 0..b {
                            let room_ctx = cfg.max_ctx.saturating_sub(active_decode[idx].seq_len + 1);
                            let room_gen = active_decode[idx]
                                .req
                                .params
                                .max_tokens
                                .saturating_sub(active_decode[idx].generated_count + 1);
                            let in_cd = cfg.adaptive_spec && active_decode[idx].spec_cooldown > 0;
                            let offer = if in_cd {
                                0
                            } else {
                                room_ctx.min(room_gen).min(per_seq_cap)
                            };
                            // Under dynamic joint-frontier allocation, any active sequence may receive up to
                            // `16 - (b - 1)` total nodes in the 16-row batch; ensure enough pages upfront!
                            let max_alloc_nodes = if offer == 0 {
                                1
                            } else {
                                (16 - (b - 1)).min(cfg.max_ctx.saturating_sub(active_decode[idx].seq_len)).max(1)
                            };
                            let target_len = active_decode[idx].seq_len + max_alloc_nodes;
                            let need_p = ((target_len + PAGE_SIZE - 1) / PAGE_SIZE)
                                .saturating_sub(active_decode[idx].block_table.len());
                            free_vram_pages_from_paused(
                                &mut paused,
                                need_p,
                                &engine,
                                &mut pool,
                                cfg.paused_ddr4_budget_bytes,
                                &paused_dir,
                            );
                            if let Err(e) = pool.ensure_pages(&mut active_decode[idx].block_table, target_len) {
                                let mut job = active_decode.swap_remove(idx);
                                if let Some(ds) = job.dflash_slot.take() {
                                    free_dflash_slots.push_back(ds);
                                }
                                let _ = job.req.event_tx.send(JobEvent::Error(e.to_string()));
                                pool.release_pages(&job.block_table);
                                pool.free_swa_slot(job.swa_slot);
                                page_ok = false;
                                break;
                            }
                            pool.invalidate_live_gpu_slot(active_decode[idx].swa_slot);
                            max_offers.push(offer);
                        }
                        if !page_ok {
                            continue;
                        }

                        let swa_slots: Vec<usize> = active_decode.iter().map(|j| j.swa_slot).collect();
                        let df_slots: Vec<usize> = active_decode.iter().map(|j| j.dflash_slot.unwrap()).collect();
                        let positions: Vec<usize> = active_decode.iter().map(|j| j.seq_len).collect();
                        let next_toks: Vec<u32> = active_decode.iter().map(|j| j.next_tok).collect();
                        let params_list: Vec<SampleParams> = active_decode.iter().map(|j| j.req.params).collect();
                        let mut rng_states: Vec<u64> = active_decode.iter().map(|j| j.rng_state).collect();
                        let batch_abl = active_decode[0].abl_on;

                        let step_res = {
                            let bt_refs: Vec<&[i32]> = active_decode.iter().map(|j| j.block_table.as_slice()).collect();
                            let cnt_refs: Vec<&HashMap<u32, u32>> = active_decode.iter().map(|j| &j.token_counts).collect();
                            let gd_refs: Vec<Option<&SamplingGuards>> = active_decode.iter().map(|j| j.guards.as_ref()).collect();
                            let lb_refs: Vec<Option<&HashMap<u32, f32>>> = active_decode.iter().map(|j| j.req.logit_bias.as_ref()).collect();
                            engine.dflash_batched_step_paged(
                                &swa_slots,
                                &df_slots,
                                &bt_refs,
                                &positions,
                                &next_toks,
                                &max_offers,
                                &params_list,
                                &mut rng_states,
                                &cnt_refs,
                                &gd_refs,
                                &lb_refs,
                                batch_abl,
                            )
                        };

                        match step_res {
                            Ok(outcomes) => {
                                let mut finished_indices = Vec::new();
                                for (idx, outcome) in outcomes.into_iter().enumerate() {
                                    let job = &mut active_decode[idx];
                                    let cur_next = job.next_tok;
                                    job.rng_state = rng_states[idx];
                                    job.all_tokens.push(cur_next);
                                    for &t in &outcome.emitted_tokens[..outcome.accepted] {
                                        job.all_tokens.push(t);
                                    }
                                    job.swa_earliest_valid = job
                                        .swa_earliest_valid
                                        .max((positions[idx] + outcome.n_written_kv).saturating_sub(engine.kv.swa_ring));
                                    job.seq_len += outcome.n_committed_kv;
                                    job.stats.dflash_steps += 1;
                                    job.stats.dflash_drafted += outcome.drafted;
                                    job.stats.dflash_accepted += outcome.accepted;
                                    job.stats.dflash_draft_ms += outcome.draft_ms;
                                    job.stats.dflash_verify_ms += outcome.verify_ms;
                                    for d in 0..outcome.accepted.min(16) {
                                        job.stats.dflash_depth_accepts[d] += 1;
                                    }
                                    if max_offers[idx] == 0 {
                                        if job.spec_cooldown > 0 {
                                            job.spec_cooldown -= 1;
                                            if job.spec_cooldown == 0 {
                                                job.spec_ema_tok_per_step = 2.0;
                                                job.spec_steps_seen = 0;
                                            }
                                        }
                                    } else {
                                        job.spec_steps_seen += 1;
                                        job.spec_ema_tok_per_step =
                                            0.75 * job.spec_ema_tok_per_step + 0.25 * (outcome.n_committed_kv as f32);
                                        if cfg.adaptive_spec
                                            && job.spec_steps_seen >= 8
                                            && job.spec_ema_tok_per_step < 1.10
                                        {
                                            job.spec_cooldown = 16;
                                        }
                                    }

                                    let mut stopped = false;
                                    let last_tok = *outcome.emitted_tokens.last().unwrap();
                                    for (tok, lp) in outcome.emitted_tokens.into_iter().zip(outcome.emitted_logprobs.into_iter()) {
                                        if push_and_check_finish(job, tok, lp, &engine.tokenizer) {
                                            stopped = true;
                                            break;
                                        }
                                    }
                                    if stopped {
                                        finished_indices.push(idx);
                                    } else {
                                        job.next_tok = last_tok;
                                    }
                                }
                                for idx in finished_indices.into_iter().rev() {
                                    let job = active_decode.remove(idx);
                                    finalize_active_job(job, &mut engine, &mut pool, &mut free_dflash_slots, &metrics_bg);
                                }
                            }
                            Err(e) => {
                                let msg = e.to_string();
                                for mut job in active_decode.drain(..) {
                                    if let Some(ds) = job.dflash_slot.take() {
                                        free_dflash_slots.push_back(ds);
                                    }
                                    let _ = job.req.event_tx.send(JobEvent::Error(msg.clone()));
                                    pool.release_pages(&job.block_table);
                                    pool.free_swa_slot(job.swa_slot);
                                }
                            }
                        }
                    } else if !active_decode.is_empty() {
                        // 6c. Bucketed Batched Decode CUDA Graphs (`1 <= B <= 16`)!
                        // Ensure 1 page room for each decoding sequence
                        let mut idx = 0;
                        while idx < active_decode.len() {
                            let next_len = active_decode[idx].seq_len + 1;
                            let need_p = ((next_len + PAGE_SIZE - 1) / PAGE_SIZE)
                                .saturating_sub(active_decode[idx].block_table.len());
                            free_vram_pages_from_paused(
                                &mut paused,
                                need_p,
                                &engine,
                                &mut pool,
                                cfg.paused_ddr4_budget_bytes,
                                &paused_dir,
                            );
                            if let Err(e) = pool.ensure_pages(&mut active_decode[idx].block_table, next_len) {
                                let mut job = active_decode.swap_remove(idx);
                                if let Some(ds) = job.dflash_slot.take() {
                                    free_dflash_slots.push_back(ds);
                                }
                                let _ = job.req.event_tx.send(JobEvent::Error(e.to_string()));
                                pool.release_pages(&job.block_table);
                                pool.free_swa_slot(job.swa_slot);
                                continue;
                            }
                            pool.invalidate_live_gpu_slot(active_decode[idx].swa_slot);
                            idx += 1;
                        }

                        if !active_decode.is_empty() {
                            // Bug 3 fix: Feed DFlash 2 residual taps for every job that ALREADY holds a synced
                            // drafter slot so normal steps (B > 4 or cooldown) NEVER wipe its 2,048-token context!
                            for j in &mut active_decode {
                                if j.spec_cooldown > 0 {
                                    j.spec_cooldown -= 1;
                                    if j.spec_cooldown == 0 {
                                        j.spec_ema_tok_per_step = 2.0; // re-probe speculation cleanly!
                                        j.spec_steps_seen = 0;
                                    }
                                }
                            }
                            // Partition by `abl_on` so mixed batches NEVER contaminate each other!
                            let mut finished_indices = Vec::new();
                            let mut errored_indices: Vec<(usize, String)> = Vec::new();
                            for group_abl in [false, true] {
                                let grp: Vec<usize> = active_decode
                                    .iter()
                                    .enumerate()
                                    .filter(|(_, j)| j.abl_on == group_abl)
                                    .map(|(i, _)| i)
                                    .collect();
                                if grp.is_empty() {
                                    continue;
                                }
                                let slots: Vec<i32> = grp.iter().map(|&i| active_decode[i].swa_slot as i32).collect();
                                let positions: Vec<i32> = grp.iter().map(|&i| active_decode[i].seq_len as i32).collect();
                                let tokens: Vec<u32> = grp.iter().map(|&i| active_decode[i].next_tok).collect();
                                let params_list: Vec<SampleParams> = grp.iter().map(|&i| active_decode[i].req.params).collect();
                                let mut rng_states: Vec<u64> = grp.iter().map(|&i| active_decode[i].rng_state).collect();
                                let df_tap_slots: Vec<i32> = grp
                                    .iter()
                                    .map(|&i| {
                                        let j = &active_decode[i];
                                        if j.dflash_synced {
                                            j.dflash_slot.map(|s| s as i32).unwrap_or(-1)
                                        } else {
                                            -1
                                        }
                                    })
                                    .collect();

                                let step_res = {
                                    let bt_refs: Vec<&[i32]> = grp.iter().map(|&i| active_decode[i].block_table.as_slice()).collect();
                                    let cnt_refs: Vec<&HashMap<u32, u32>> = grp.iter().map(|&i| &active_decode[i].token_counts).collect();
                                    let gd_refs: Vec<Option<&SamplingGuards>> = grp.iter().map(|&i| active_decode[i].guards.as_ref()).collect();
                                    let lb_refs: Vec<Option<&HashMap<u32, f32>>> = grp.iter().map(|&i| active_decode[i].req.logit_bias.as_ref()).collect();
                                    engine.decode_batched_paged(
                                        &slots,
                                        &positions,
                                        &bt_refs,
                                        &tokens,
                                        &params_list,
                                        &mut rng_states,
                                        &cnt_refs,
                                        &gd_refs,
                                        &lb_refs,
                                        group_abl,
                                        Some(&df_tap_slots),
                                    )
                                };

                                match step_res {
                                    Ok(new_tokens) => {
                                        for (gi, (tok, lp)) in new_tokens.into_iter().enumerate() {
                                            let idx = grp[gi];
                                            if df_tap_slots[gi] < 0 {
                                                active_decode[idx].dflash_synced = false;
                                            }
                                            let fed_tok = active_decode[idx].next_tok;
                                            active_decode[idx].all_tokens.push(fed_tok);
                                            active_decode[idx].rng_state = rng_states[gi];
                                            active_decode[idx].seq_len += 1;
                                            active_decode[idx].swa_earliest_valid = active_decode[idx]
                                                .swa_earliest_valid
                                                .max(active_decode[idx].seq_len.saturating_sub(engine.kv.swa_ring));
                                            let done = push_and_check_finish(&mut active_decode[idx], tok, lp, &engine.tokenizer);
                                            if done {
                                                finished_indices.push(idx);
                                            } else {
                                                active_decode[idx].next_tok = tok;
                                            }
                                        }
                                    }
                                    Err(e) => {
                                        let msg = e.to_string();
                                        for &idx in &grp {
                                            errored_indices.push((idx, msg.clone()));
                                        }
                                    }
                                }
                            }
                            if !errored_indices.is_empty() || !finished_indices.is_empty() {
                                let mut to_remove: Vec<(usize, Option<String>)> = finished_indices
                                    .into_iter()
                                    .map(|i| (i, None))
                                    .chain(errored_indices.into_iter().map(|(i, m)| (i, Some(m))))
                                    .collect();
                                to_remove.sort_unstable_by(|a, b| b.0.cmp(&a.0));
                                to_remove.dedup_by_key(|(i, _)| *i);
                                for (idx, err_opt) in to_remove {
                                    let mut job = active_decode.remove(idx);
                                    if let Some(msg) = err_opt {
                                        if let Some(ds) = job.dflash_slot.take() {
                                            free_dflash_slots.push_back(ds);
                                        }
                                        let _ = job.req.event_tx.send(JobEvent::Error(msg));
                                        pool.release_pages(&job.block_table);
                                        pool.free_swa_slot(job.swa_slot);
                                    } else {
                                        finalize_active_job(job, &mut engine, &mut pool, &mut free_dflash_slots, &metrics_bg);
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Graceful SIGTERM shutdown: persist warm Radix+SWA snapshots to NVMe!
            if let Some(ref snap_dir) = cfg.slot_snapshot_dir {
                eprintln!(
                    "[glimmer-server] Graceful shutdown — snapshotting warm Radix+SWA prefixes to {}...",
                    snap_dir.display()
                );
                if let Err(e) = engine
                    .kv
                    .save_paged_radix_to_dir(&pool, snap_dir, 8, &engine.stream)
                {
                    eprintln!("[glimmer-server] Warning: failed to save paged Radix snapshots: {e}");
                }
            }
            if let Some(tx) = shutdown_ack {
                let _ = tx.send(());
            }
            }));
            if let Err(payload) = outcome {
                sched_state_panic.store(SCHED_STATE_DEAD, Ordering::SeqCst);
                let msg = payload
                    .downcast_ref::<&str>()
                    .copied()
                    .or_else(|| payload.downcast_ref::<String>().map(|s| s.as_str()))
                    .unwrap_or("unknown panic payload");
                eprintln!("[glimmer-server] FATAL: glimmer-gpu-scheduler thread panicked ({msg}) — exiting for restart");
                std::process::exit(1);
            }
        })
        .expect("failed to spawn glimmer-gpu-scheduler thread");

    SchedulerHandle {
        cmd_tx,
        health,
        metrics,
        scheduler_state,
        last_activity_unix,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glimmer_core::tokenizer::GlimmerTokenizer;

    #[test]
    fn multitoken_utf8_emoji_preserves_all_four_logprobs() {
        // 4 single-byte tokens spelling 🚀 (F0 9F 9A 80)
        let tok = GlimmerTokenizer::from_test_vocab(&[&[0xF0], &[0x9F], &[0x9A], &[0x80]]);
        let mut parser = GlimmerStreamParser::with_options(true, Vec::new(), None);
        let mut pending: VecDeque<TokenLogprob> = VecDeque::new();
        let mut collected: Vec<TokenLogprob> = Vec::new();
        let mut emitted_deltas: Vec<(String, Vec<TokenLogprob>)> = Vec::new();

        for (tid, byte) in [0xF0u8, 0x9F, 0x9A, 0x80].into_iter().enumerate() {
            assert!(parser.is_in_content_channel());
            pending.push_back(TokenLogprob {
                token: format!("b{tid}"),
                logprob: -(tid as f32) - 0.1,
                bytes: vec![byte],
                top_logprobs: Vec::new(),
            });
            let deltas = parser.push_token_id(tid as u32, &tok);
            let drain_all = parser.pending_content_bytes() == 0;
            for d in deltas {
                if let StreamDelta::Content(s) = d {
                    let lps = drain_emitted_logprobs(&mut pending, s.len(), drain_all, &mut collected);
                    emitted_deltas.push((s, lps));
                }
            }
        }
        assert_eq!(emitted_deltas.len(), 1);
        assert_eq!(emitted_deltas[0].0, "🚀");
        assert_eq!(emitted_deltas[0].1.len(), 4, "SSE delta must include all 4 byte-level logprobs");
        assert_eq!(collected.len(), 4, "Finished logprobs must include all 4 byte-level logprobs");
        assert!(pending.is_empty());
    }

    #[test]
    fn async_ingest_skips_plain_text_and_pre_encoded_stream_frames() {
        let text_msgs = vec![ChatMessage {
            role: "user".to_string(),
            content: Some(serde_json::Value::String("hello".to_string())),
            reasoning_content: None,
            name: None,
            tool_call_id: None,
            tool_calls: None,
        }];
        assert!(!request_needs_async_ingest(&text_msgs));

        let pre_encoded = vec![ChatMessage {
            role: "user".to_string(),
            content: Some(serde_json::json!([
                {"type": "text", "text": "describe"},
                {"type": "pre_encoded_image", "index": 0}
            ])),
            reasoning_content: None,
            name: None,
            tool_call_id: None,
            tool_calls: None,
        }];
        assert!(!request_needs_async_ingest(&pre_encoded));

        let remote_img = vec![ChatMessage {
            role: "user".to_string(),
            content: Some(serde_json::json!([
                {"type": "image_url", "image_url": {"url": "http://127.0.0.1/test.png"}}
            ])),
            reasoning_content: None,
            name: None,
            tool_call_id: None,
            tool_calls: None,
        }];
        assert!(request_needs_async_ingest(&remote_img));
    }

    #[test]
    fn ssrf_blocks_loopback_metadata_private_cgnat_and_ipv4_mapped_v6() {
        for blocked in [
            "http://127.0.0.1/img.png",
            "http://169.254.169.254/latest/meta-data/",
            "http://10.0.0.5/secret.png",
            "http://172.16.0.1/img.png",
            "http://192.168.1.10/img.png",
            "http://100.64.0.1/tailscale.png",
            "http://0.0.0.0/img.png",
            "http://[::1]/img.png",
            "http://[::ffff:127.0.0.1]/img.png",
            "http://[::ffff:169.254.169.254]/latest",
            "http://[fe80::1]/img.png",
            "http://[fc00::1]/img.png",
            "http://user@127.0.0.1/img.png",
            "file:///etc/passwd",
        ] {
            let res = validate_and_resolve_http_url(blocked, false);
            assert!(res.is_err(), "URL must be blocked when allow_private=false: {blocked}");
        }
        // When explicitly opted in, private IP literals are permitted (userinfo still rejected).
        assert!(validate_and_resolve_http_url("http://127.0.0.1:8080/img.png", true).is_ok());
        assert!(validate_and_resolve_http_url("http://user@127.0.0.1/img.png", true).is_err());
    }
}
