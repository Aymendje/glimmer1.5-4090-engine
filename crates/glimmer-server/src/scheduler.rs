use anyhow::{bail, Context, Result};
use base64::Engine as _;
use glimmer_core::json_schema::CompiledSchema;
use glimmer_core::tokenizer::{
    extract_tool_param_types, ChatMessage, GlimmerStreamParser, GlimmerTokenizer,
    ParsedGlimmerReply, StreamDelta, EOS_ID, EOT_ID,
};
use glimmer_runtime::external::{run_tool, Limits};
use glimmer_runtime::{
    draft_depth, extract_and_transcribe_video_audio, extract_office_document_text, extract_video_frames_cpu,
    hash_bytes_128, init_rng_state, transcribe_audio_bytes, DecodedImage, EncodedMediaChunk,
    ExtractedVideoFrames, GenerationStats, GlimmerEngine, GlimmerVisionEncoder, JsonChannelGuard,
    MediaControl, MediaSpanIdentity, OffloadedBuf, PagedKvPool, PdfPageContent, PdfPageRaw,
    SampleParams, SamplingGuards, TokenLogprob, ToolCallChannelGuard, VisionEmbeddingMap,
    DFLASH_RING_SLOTS, FAST_RING_SLOT, MAX_DFLASH_SLOTS, MAX_SWA_SNAPSHOTS, PAGE_SIZE,
};
use serde::Serialize;
use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock, Weak};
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
    pub dflash_verified_total: u64,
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
            dflash_verified_total: 0,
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
        /// OpenAI `finish_reason`.
        finish_reason: &'static str,
        logprobs: Option<Vec<TokenLogprob>>,
    },
    Error(String),
}

/// Preprocessed multimodal payload produced OFF the GPU scheduler thread (`tokio::task::spawn_blocking`)
/// so HTTP fetches, PDF rasterization, video `ffmpeg` extraction, Office unzip, and audio STT never
/// stall active text SSE ITL!
pub enum PreprocessedMedia {
    Image(DecodedImage),
    Pdf(Vec<PdfPageContent>),
    Video {
        video_hash: u128,
        extracted: ExtractedVideoFrames,
        transcript: Option<String>,
    },
}

// Same document/configuration within one engine. A weak flight lives only while
// an ingest worker is still producing or waiting for this document.
type PdfFlight = Mutex<Option<Vec<PdfPageContent>>>;
type PdfFlights = Arc<Mutex<HashMap<(u128, usize, u32), Weak<PdfFlight>>>>;

#[derive(Clone)]
pub struct IngestConfig {
    pub pdf_flights: PdfFlights,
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
    /// The reply may have one tool call at most (`parallel_tool_calls: false`).
    pub single_tool_call: bool,
    pub params: SampleParams,
    pub logit_bias: Option<HashMap<u32, f32>>,
    pub json_schema: Option<Arc<CompiledSchema>>,
    pub stop_sequences: Vec<String>,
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
    PdfLookup { key: (u128, usize, u32), reply: oneshot::Sender<Option<Vec<PdfPageContent>>> },
    PdfPage { page: PdfPageRaw, dpi: u32, cancel: Arc<AtomicBool>, reply: oneshot::Sender<Result<PdfPageContent>> },
    PdfStore { key: (u128, usize, u32), pages: Vec<PdfPageContent> },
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
    pub stt_enabled: bool,
    pub slot_snapshot_dir: Option<PathBuf>,
    pub paused_ddr4_budget_bytes: usize,
    pub adaptive_spec: bool,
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
    /// A shared prefix of this job could not be prewarmed; admit it normally.
    skip_prewarm: bool,
    // A positive gate needs a fresh prefix under the projected model. Preserve first-pass timing.
    replay_gate: Option<(f32, f64)>,
    /// Pages that were available when this job last failed to fit. Retry once there are more.
    blocked_at: Option<usize>,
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
    guards: SamplingGuards,
    parser: GlimmerStreamParser,
    rng_state: u64,
    stats: GenerationStats,
    prefill_burst_start: Option<Instant>,
    decode_start: Option<Instant>,
    abl_on: bool,
    /// Assigned DFlash 2 drafter ring slot (`0..MAX_DFLASH_SLOTS`), if any!
    dflash_slot: Option<usize>,
    /// True if `dflash_slot` drafter ring is populated & synced for this job's KV prefix.
    dflash_synced: bool,
    /// Positions recorded for the drafter without a gap: its ring is good for `taps.0..taps.1`.
    taps: (usize, usize),
    /// The state at the end of the prompt still has to be cached; see `cache_prompt_end`.
    prompt_end_due: bool,
    /// The model ended the reply itself, or a stop sequence matched.
    ended: bool,
    /// Set if the reply must be reported as an error instead of a result.
    failure: Option<String>,
    /// Adaptive speculation rolling telemetry (`v2.10.0`)
    spec_ema_tok_per_step: f32,
    spec_steps_seen: usize,
    spec_cooldown: usize,
    /// Only filled if `params.want_logprobs`.
    logprobs: ContentLogprobs,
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

/// Tokens read per scheduler round for ordinary requests, and shortly after fast-lane work. A new request
/// has to wait for the round in progress. Reading 1,024 at once is 4% faster than 512, but takes 450 ms.
const PREFILL_CHUNK: usize = 512;
const PREFILL_CHUNK_NEAR_FAST: usize = 256;
/// A voice command is often followed by a second request with the result of its tool call.
const FAST_FOLLOW_UP: Duration = Duration::from_secs(10);
/// How long the fast lane may hold back everything else in one go.
const FAST_HOLD: Duration = Duration::from_secs(3);

/// Tracks fast-lane work, which goes first while it runs, though not forever.
#[derive(Default)]
struct FastLane {
    since: Option<Instant>,
    last: Option<Instant>,
}

impl FastLane {
    /// Note whether fast-lane work is running. Returns whether ordinary work has to wait this round.
    fn update(&mut self, running: bool, now: Instant) -> bool {
        if !running {
            self.since = None;
            return false;
        }
        self.last = Some(now);
        now.duration_since(*self.since.get_or_insert(now)) < FAST_HOLD
    }

    /// Tokens to read at once for an ordinary request.
    fn chunk(&self, ubatch: usize, now: Instant) -> usize {
        let near = self.last.is_some_and(|t| now.duration_since(t) < FAST_FOLLOW_UP);
        ubatch.min(if near { PREFILL_CHUNK_NEAR_FAST } else { PREFILL_CHUNK })
    }
}

impl SchedulerCmd {
    /// Whether it keeps the GPU busy for a while, up to a second per picture.
    fn is_slow(&self) -> bool {
        match self {
            Self::EncodeStreamFrame { reply, .. } => !reply.is_closed(),
            Self::PdfPage { cancel, .. } => !cancel.load(Ordering::Relaxed),
            Self::Submit(job) => !job.preprocessed_media.is_empty() && !job.cancel.load(Ordering::Relaxed),
            _ => false,
        }
    }

    fn is_fast_lane(&self) -> bool {
        matches!(self, Self::Submit(job) if job.priority > 0)
    }
}

/// Commands the scheduler has not handled yet. Pictures take long, so everything else overtakes them. The
/// ordinary ones also wait for the fast lane, but one of them gets its turn at least every `FAST_HOLD`.
#[derive(Default)]
struct Inbox {
    waiting: VecDeque<SchedulerCmd>,
    /// Since when ordinary pictures have been waiting for a turn.
    held_since: Option<Instant>,
}

impl Inbox {
    /// The next command that takes no time worth mentioning.
    fn next_quick(&mut self) -> Option<SchedulerCmd> {
        let at = self.waiting.iter().position(|c| !c.is_slow())?;
        self.waiting.remove(at)
    }

    /// The next picture to encode, if one may go now. Take one at a time and let the running requests make a
    /// step in between.
    fn next_slow(&mut self, fast_lane_busy: bool, now: Instant) -> Option<SchedulerCmd> {
        let fast = self.waiting.iter().position(SchedulerCmd::is_fast_lane);
        let Some(ordinary) = self.waiting.iter().position(|c| !c.is_fast_lane()) else {
            self.held_since = None;
            return self.waiting.remove(fast?);
        };
        // Fast-lane pictures that keep coming must not start this wait anew.
        let waited = now.saturating_duration_since(*self.held_since.get_or_insert(now));
        if waited >= FAST_HOLD || (fast.is_none() && !fast_lane_busy) {
            self.held_since = None;
            return self.waiting.remove(ordinary);
        }
        self.waiting.remove(fast?)
    }

    /// Requests that wait here for their pictures to be encoded.
    fn requests(&self) -> usize {
        let live = |c: &&SchedulerCmd| matches!(c, SchedulerCmd::Submit(job) if !job.cancel.load(Ordering::Relaxed));
        self.waiting.iter().filter(live).count()
    }
}

/// Take a drafter ring. One is reserved for the fast lane, which may also use the others.
fn take_ring(free: &mut VecDeque<usize>, fast: bool) -> Option<usize> {
    let reserved = free.iter().position(|&s| s == FAST_RING_SLOT);
    let at = reserved.filter(|_| fast).or_else(|| free.iter().position(|&s| s != FAST_RING_SLOT))?;
    free.remove(at)
}

/// Rings an ordinary (or fast-lane) request could take now.
fn free_rings(free: &VecDeque<usize>, fast: bool) -> usize {
    free.iter().filter(|&&s| fast || s != FAST_RING_SLOT).count()
}

/// A prefix shared by several queued requests, being prefilled once for all of them. It advances one
/// chunk per scheduler tick, so running streams keep going.
struct Prewarm {
    tokens: Vec<u32>,
    media_spans: Vec<MediaSpanIdentity>,
    vision_map: VisionEmbeddingMap,
    swa_slot: usize,
    block_table: Vec<i32>,
    /// Tokens already in the cache.
    pos: usize,
    swa_earliest_valid: usize,
    abl_on: bool,
    started: Instant,
}

impl Prewarm {
    /// Whether `job` is waiting for this prefix.
    fn serves(&self, job: &PreparedJob) -> bool {
        let n = self.tokens.len();
        !job.skip_prewarm
            && job.prompt_tokens.len() > n
            && job.prompt_tokens[..n] == self.tokens[..]
            && spans_before(&job.media_spans, n) == self.media_spans
    }
}

/// Media that starts before token `end`. This must match how the page pool identifies a prefix: media
/// crossing the boundary counts, because its first tokens are inside.
fn spans_before(spans: &[MediaSpanIdentity], end: usize) -> Vec<MediaSpanIdentity> {
    spans.iter().copied().filter(|s| s.start_pos < end).collect()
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
                || (o[0] == 192 && o[1] == 0 && o[2] == 0) // 192.0.0.0/24 protocol assignments
                || (o[0] == 192 && o[1] == 88 && o[2] == 99) // 192.88.99.0/24 6to4 relays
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
            let embedded = |hi: u16, lo: u16| {
                let v4 = std::net::Ipv4Addr::from(u32::from(hi) << 16 | u32::from(lo));
                is_forbidden_media_ip(std::net::IpAddr::V4(v4))
            };
            match segs {
                // Deprecated IPv4-compatible ::a.b.c.d
                [0, 0, 0, 0, 0, 0, hi, lo] if hi != 0 || lo > 1 => return embedded(hi, lo),
                // NAT64 64:ff9b::a.b.c.d, and its local-use range
                [0x64, 0xff9b, 0, 0, 0, 0, hi, lo] => return embedded(hi, lo),
                [0x64, 0xff9b, 1, ..] => return true,
                // 6to4 2002:a.b.c.d::/48
                [0x2002, hi, lo, ..] => return embedded(hi, lo),
                // Teredo 2001::/32 and documentation 2001:db8::/32
                [0x2001, 0, ..] | [0x2001, 0xdb8, ..] => return true,
                _ => {}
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
    // The rest is relative to the current path, without its query.
    let path = current_url.strip_prefix(origin).unwrap_or("");
    let path = &path[..path.find(['?', '#']).unwrap_or(path.len())];
    if loc.starts_with('?') {
        return Ok(format!("{origin}{path}{loc}"));
    }
    let dir = path.rsplit_once('/').map_or("", |(dir, _)| dir);
    Ok(format!("{origin}{dir}/{loc}"))
}

/// Command that fetches exactly `url`, from exactly the address that was checked.
fn curl_fetch_command(
    url: &str,
    resolve: Option<&str>,
    headers: &std::path::Path,
    body: &std::path::Path,
) -> Command {
    let mut cmd = Command::new("curl");
    // `-q` must come first. It skips ~/.curlrc, which, like proxy variables, could send the request
    // somewhere else than the address that was checked. `-g` stops curl from expanding `[1-100]`.
    cmd.args(["-q", "-g", "--noproxy", "*", "-sS", "--max-redirs", "0", "--proto", "=http,https"])
        .args(["--max-time", "30", "--max-filesize", &MAX_MEDIA_BYTES.to_string()])
        .arg("-D")
        .arg(headers)
        .arg("-o")
        .arg(body)
        .args(["-w", "%{http_code}"]);
    if let Some(r) = resolve {
        cmd.args(["--resolve", r]);
    }
    cmd.arg("--").arg(url);
    cmd
}

fn fetch_media_bytes(url: &str, allow_private: bool, cancel: &AtomicBool) -> Result<Vec<u8>> {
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
            // Pin DNS resolution for hostnames to eliminate DNS-rebinding TOCTOU between check and fetch.
            let resolve = host.parse::<std::net::IpAddr>().is_err().then(|| match pinned_ip {
                std::net::IpAddr::V4(v4) => format!("{host}:{port}:{v4}"),
                std::net::IpAddr::V6(v6) => format!("{host}:{port}:[{v6}]"),
            });
            let mut cmd = curl_fetch_command(&current_url, resolve.as_deref(), &hdr_path, &body_path);
            let limits = Limits { cancel: Some(cancel), ..Limits::new(35, 1024) };
            let out = run_tool(&mut cmd, None, &limits)?.require_success("invalid media URL: failed to fetch it")?;
            let status_code: u16 = String::from_utf8_lossy(&out).trim().parse().unwrap_or(0);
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
                bail!("invalid media URL: the server answered HTTP {status_code}");
            }
            let size = std::fs::metadata(&body_path).map_or(0, |m| m.len());
            if size > MAX_MEDIA_BYTES as u64 {
                bail!("fetched media payload exceeds max size ({MAX_MEDIA_BYTES} bytes)");
            }
            return std::fs::read(&body_path).context("failed to read fetched media body");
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

fn preprocess_pdf(
    bytes: Vec<u8>, cfg: &IngestConfig, cancel: &Arc<AtomicBool>,
    tx: &mpsc::UnboundedSender<SchedulerCmd>,
) -> Result<Vec<PdfPageContent>> {
    let key = (hash_bytes_128(&bytes), cfg.pdf_max_pages, cfg.pdf_dpi);
    let flight = {
        let mut flights = cfg.pdf_flights.lock().unwrap();
        flights.retain(|_, f| f.strong_count() != 0);
        let entry = flights.entry(key).or_default();
        entry.upgrade().unwrap_or_else(|| {
            let result = Arc::new(Mutex::new(None));
            *entry = Arc::downgrade(&result);
            result
        })
    };
    let mut result = flight.lock().unwrap();
    if cancel.load(Ordering::Relaxed) { bail!("PDF request cancelled"); }
    if let Some(pages) = &*result { return Ok(pages.clone()); }
    let send = |cmd| tx.send(cmd).map_err(|_| anyhow::anyhow!("PDF scheduler stopped"));
    let (reply, rx) = oneshot::channel();
    send(SchedulerCmd::PdfLookup { key, reply })?;
    if let Some(pages) = rx.blocking_recv().context("PDF cache lookup aborted")? {
        *result = Some(pages.clone());
        return Ok(pages);
    }
    let mut pages = Vec::new();
    // Producer channel is bounded at two. Await each GPU operation on this worker,
    // never on the scheduler, so text can advance while the next raster is prepared.
    for item in GlimmerVisionEncoder::spawn_pdf_hybrid_pipeline(bytes, cfg.pdf_max_pages, cfg.pdf_dpi, Arc::clone(cancel)) {
        if cancel.load(Ordering::Relaxed) { bail!("request cancelled during PDF rasterization"); }
        pages.push(match item? {
            PdfPageRaw::DigitalText { page, text } => PdfPageContent::DigitalText { page, text },
            page => {
                let (reply, rx) = oneshot::channel();
                send(SchedulerCmd::PdfPage { page, dpi: cfg.pdf_dpi, cancel: Arc::clone(cancel), reply })?;
                rx.blocking_recv().context("PDF page encode aborted")??
            }
        });
    }
    if pages.is_empty() || cancel.load(Ordering::Relaxed) { bail!("empty or cancelled PDF"); }
    send(SchedulerCmd::PdfStore { key, pages: pages.clone() })?;
    *result = Some(pages.clone());
    Ok(pages)
}

fn preprocess_messages_blocking(
    messages: Vec<ChatMessage>,
    cfg: &IngestConfig,
    cancel: &Arc<AtomicBool>,
    tx: &mpsc::UnboundedSender<SchedulerCmd>,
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
                        let bytes = fetch_media_bytes(&url, cfg.allow_private_media_urls, cancel)?;
                        let is_pdf = url.starts_with("data:application/pdf")
                            || ptype == "pdf_url"
                            || hint.to_lowercase().ends_with(".pdf")
                            || bytes.starts_with(b"%PDF-");
                        if is_pdf {
                            let pages = preprocess_pdf(bytes, cfg, cancel, tx)?;
                            let idx = media_out.len();
                            media_out.push(PreprocessedMedia::Pdf(pages));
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
                            media_out.push(PreprocessedMedia::Image(DecodedImage::decode(&bytes)?));
                            new_parts.push(serde_json::json!({
                                "type": "preprocessed_media",
                                "index": idx
                            }));
                        }
                    }
                    "audio" | "input_audio" | "audio_url" => {
                        let bytes = if let Some(ia) = part.get("input_audio") {
                            let b64 = ia
                                .get("data")
                                .and_then(|v| v.as_str())
                                .context("missing input_audio.data")?;
                            let cleaned: String = b64.chars().filter(|c| !c.is_whitespace()).collect();
                            base64::engine::general_purpose::STANDARD
                                .decode(cleaned)
                                .context("invalid base64 input_audio.data")?
                        } else {
                            let url = extract_media_url(part).context("missing audio_url in audio part")?;
                            fetch_media_bytes(&url, cfg.allow_private_media_urls, cancel)?
                        };
                        let transcript = transcribe_audio_bytes(
                            &bytes,
                            &cfg.stt_url,
                            cfg.stt_api_key.as_deref(),
                            &cfg.stt_model,
                            &cfg.stt_language,
                            Some(cancel),
                        )?;
                        new_parts.push(serde_json::json!({
                            "type": "text",
                            "text": format!("\n[Audio Transcript]\n{transcript}\n")
                        }));
                    }
                    "video" | "input_video" | "video_url" => {
                        let url = extract_media_url(part).context("missing video_url.url in video part")?;
                        let bytes = fetch_media_bytes(&url, cfg.allow_private_media_urls, cancel)?;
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
                            Some(cancel),
                        )?;
                        let transcript = if !cfg.stt_url.is_empty() {
                            match extract_and_transcribe_video_audio(
                                &bytes,
                                &cfg.stt_url,
                                cfg.stt_api_key.as_deref(),
                                &cfg.stt_model,
                                &cfg.stt_language,
                                Some(cancel),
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
    tx: &mpsc::UnboundedSender<SchedulerCmd>,
) -> Result<()> {
    let has_media = request_needs_async_ingest(&job.messages);
    let large_plain_text =
        !has_media && job.pre_encoded_chunks.is_empty() && estimate_messages_text_bytes(&job.messages) >= 4096;
    if !has_media && !large_plain_text {
        return Ok(());
    }
    // Tokenizing takes milliseconds. It must not queue behind downloads, PDFs and transcriptions.
    static TOKENIZERS: OnceLock<Arc<Semaphore>> = OnceLock::new();
    let sem = if has_media { sem } else { TOKENIZERS.get_or_init(|| Arc::new(Semaphore::new(4))) };
    let permit = Arc::clone(sem)
        .acquire_owned()
        .await
        .map_err(|_| anyhow::anyhow!("ingest semaphore closed"))?;
    let msgs = std::mem::take(&mut job.messages);
    let cfg_owned = cfg.clone();
    let cancel = Arc::clone(&job.cancel);
    if has_media {
        let tx = tx.clone();
        let (rewritten, media) = tokio::task::spawn_blocking(move || {
            let _permit = permit;
            preprocess_messages_blocking(msgs, &cfg_owned, &cancel, &tx)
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
        let _permit = permit;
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
    on_progress: &dyn Fn(),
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
    let ctl = MediaControl { cancel: Some(&req.cancel), on_progress: Some(on_progress) };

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
                            PreprocessedMedia::Image(img) => {
                                on_progress();
                                chunks.push(eng.encode_image(&img)?);
                                new_parts.push(serde_json::json!({"type": "image"}));
                            }
                            PreprocessedMedia::Pdf(pages) => {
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
                                    &ctl,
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
        engine: concat!("glimmer1.5-4090-engine-v", env!("CARGO_PKG_VERSION")),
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
        stt_enabled: cfg.stt_enabled,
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
            if pending[i].skip_prewarm || pending[j].skip_prewarm {
                continue;
            }
            let (a, b) = (&pending[i].prompt_tokens, &pending[j].prompt_tokens);
            let cap = a.len().min(b.len()).saturating_sub(1) / PAGE_SIZE;
            if cap * PAGE_SIZE <= best_len || cap * PAGE_SIZE < 256 {
                continue;
            }
            let aligned = a.chunks_exact(PAGE_SIZE).zip(b.chunks_exact(PAGE_SIZE))
                .take(cap).take_while(|(x, y)| x == y).count() * PAGE_SIZE;
            if aligned <= best_len { continue; }
            // Ensure media identities match within `0..aligned` so two different images don't share a prewarm!
            if spans_before(&pending[i].media_spans, aligned) == spans_before(&pending[j].media_spans, aligned) {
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

fn build_sampling_guards(req: &JobRequest) -> SamplingGuards {
    let json = req.params.json_constrained.then(|| match &req.json_schema {
        Some(schema) => JsonChannelGuard::from_schema(req.started_in_user, Arc::clone(schema)),
        None => JsonChannelGuard::new(req.started_in_user, req.params.json_require_object),
    });
    let tool = ToolCallChannelGuard::new(
        req.tools.as_deref().unwrap_or_default(),
        req.forced_tool_prefix.as_deref(),
        req.started_in_user,
        req.require_tool_call,
        req.effort != "off" && req.effort != "none",
    )
    .allow_single_call(req.single_tool_call, json.is_some());
    SamplingGuards { json, tool: Some(tool) }
}

/// The parser for a reply. It accepts the same tools as `guards`, which keep the model from calling any
/// other in the first place.
fn build_parser(req: &JobRequest, guards: &SamplingGuards) -> GlimmerStreamParser {
    GlimmerStreamParser::with_options_and_types(
        req.started_in_user,
        req.stop_sequences.clone(),
        req.forced_tool_prefix.as_deref(),
        Some(extract_tool_param_types(req.tools.as_deref())),
    )
    .allow_only_tools(guards.tool.iter().flat_map(|t| t.tool_names()).map(str::to_string))
    .allow_single_call(req.single_tool_call)
}

/// OpenAI `finish_reason`. `ended` means the model ended its reply or wrote a stop sequence. Otherwise
/// `max_tokens` or the context limit cut the reply off, and calls made before that don't make it complete.
fn finish_reason(ended: bool, parsed: &ParsedGlimmerReply) -> &'static str {
    if !ended || parsed.truncated_tool_call {
        "length"
    } else if !parsed.tool_calls.is_empty() {
        "tool_calls"
    } else {
        "stop"
    }
}

/// Whether the reply ended without the tool call that the request insists on. The guards keep the model
/// from ending its turn too early, but not from writing a stop sequence in the note before the call.
fn lacks_required_call(req: &JobRequest, ended: bool, parsed: &ParsedGlimmerReply) -> bool {
    let required = req.require_tool_call || req.forced_tool_prefix.is_some();
    required && ended && (parsed.tool_calls.is_empty() || parsed.truncated_tool_call)
}

/// Report a failed request to its client and count it.
fn report_error(req: &JobRequest, metrics: &RwLock<MetricsSnapshot>, msg: impl Into<String>) {
    if let Ok(mut m) = metrics.write() {
        m.requests_total += 1;
        m.requests_errors_total += 1;
    }
    let _ = req.event_tx.send(JobEvent::Error(msg.into()));
}

/// Give back everything a job holds on the GPU.
fn release_job(job: &mut ActiveJob, pool: &mut PagedKvPool, free_dflash_slots: &mut VecDeque<usize>) {
    if let Some(ds) = job.dflash_slot.take() {
        free_dflash_slots.push_back(ds);
    }
    pool.release_pages(&job.block_table);
    job.block_table.clear();
    pool.free_swa_slot(job.swa_slot);
}

fn fail_job(
    mut job: ActiveJob,
    msg: impl Into<String>,
    pool: &mut PagedKvPool,
    free_dflash_slots: &mut VecDeque<usize>,
    metrics: &RwLock<MetricsSnapshot>,
) {
    release_job(&mut job, pool, free_dflash_slots);
    report_error(&job.req, metrics, msg);
}

struct AcquiredPrefix {
    len: usize,
    block_table: Vec<i32>,
    key: (u64, usize),
    earliest_valid: usize,
    /// Copied from another GPU slot rather than from RAM.
    from_gpu: bool,
    ms: f64,
}

/// Pin the longest cached prefix of `tokens` and load its sliding-window state into `swa_slot`.
fn acquire_prefix(
    engine: &GlimmerEngine,
    pool: &mut PagedKvPool,
    tokens: &[u32],
    media_spans: &[MediaSpanIdentity],
    abl_on: bool,
    swa_slot: usize,
) -> Option<AcquiredPrefix> {
    let hit = pool.match_and_pin_prefix_ex(
        tokens,
        media_spans,
        abl_on,
        engine.kv.swa_ring,
        engine.weights.hparams.swa_window,
    );
    let Some((len, block_table, key, live_slot, earliest_valid)) = hit else {
        pool.invalidate_live_gpu_slot(swa_slot);
        return None;
    };
    let t0 = Instant::now();
    if live_slot != Some(swa_slot) {
        pool.invalidate_live_gpu_slot(swa_slot);
        let copied = match live_slot {
            // #3 Direct GPU-to-GPU D2D SWA Forking (0.11 ms)
            Some(src) => engine.kv.copy_swa_slot_d2d(src, swa_slot, &engine.stream).is_ok(),
            None => pool
                .get_swa_snapshot(&key)
                .is_some_and(|snap| engine.kv.restore_swa_slot(swa_slot, snap, &engine.stream).is_ok()),
        };
        if !copied || engine.stream.sync().is_err() {
            pool.release_pages(&block_table);
            return None;
        }
        if live_slot.is_none() {
            // Siblings admitted in this same tick can now fork from this slot instead of from RAM.
            pool.set_live_gpu_slot(&key, swa_slot);
        }
    }
    Some(AcquiredPrefix {
        len,
        block_table,
        key,
        earliest_valid,
        from_gpu: live_slot.is_some(),
        ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

/// Move a job off the GPU so it can continue later. Its global pages move too if `offload_global`.
/// Returns the job unchanged if its state could not be copied.
#[allow(clippy::too_many_arguments)]
fn pause_job(
    mut job: ActiveJob,
    was_decoding: bool,
    offload_global: bool,
    engine: &mut GlimmerEngine,
    pool: &mut PagedKvPool,
    free_dflash_slots: &mut VecDeque<usize>,
    paused: &mut VecDeque<PausedJob>,
) -> std::result::Result<(), Box<ActiveJob>> {
    let t0 = Instant::now();
    let swa_pinned = match engine.kv.snapshot_swa_slot_pooled(job.swa_slot, &engine.stream) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("[glimmer-pause] Failed to snapshot job {}: {e}", job.id);
            return Err(Box::new(job));
        }
    };
    let mut global_offload = None;
    if offload_global && !job.block_table.is_empty() {
        match engine.kv.park_global_pages(&job.block_table, &engine.stream) {
            Ok(buf) => {
                global_offload = Some((OffloadedBuf::Pinned(buf), job.block_table.len()));
                pool.release_pages(&job.block_table);
                job.block_table.clear();
            }
            Err(e) => {
                eprintln!("[glimmer-pause] Failed to offload pages of job {}: {e}", job.id);
                engine.kv.recycle_pinned(swa_pinned);
                return Err(Box::new(job));
            }
        }
    }
    pool.invalidate_live_gpu_slot(job.swa_slot);
    pool.free_swa_slot(job.swa_slot);
    if let Some(ds) = job.dflash_slot.take() {
        free_dflash_slots.push_back(ds);
    }
    job.dflash_synced = false;
    job.taps = (0, 0);
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    job.stats.park_ms += ms;
    eprintln!(
        "[glimmer-pause] Paused job {} (slot={}, seq_len={}, prio={}, global_offloaded={}) in {ms:.2} ms",
        job.id,
        job.swa_slot,
        job.seq_len,
        job.req.priority,
        global_offload.is_some(),
    );
    enqueue_paused(paused, PausedJob {
        job,
        was_decoding,
        swa_offload: OffloadedBuf::Pinned(swa_pinned),
        global_offload,
        paused_at: Instant::now(),
    });
    Ok(())
}

/// The front resumes first: the highest priority, then whoever has waited longest.
fn enqueue_paused(paused: &mut VecDeque<PausedJob>, pj: PausedJob) {
    let index = paused.partition_point(|p| p.job.req.priority >= pj.job.req.priority);
    paused.insert(index, pj);
}

/// Whether to continue with a paused job before the next new one, given their priorities.
fn paused_goes_first(new: Option<u8>, paused: Option<u8>) -> bool {
    paused.is_some_and(|p| new.is_none_or(|n| p >= n))
}

/// Who else wants the GPU while a prompt is being read.
#[derive(Debug, Clone, Copy, Default)]
struct Others {
    running: bool,
    paused: bool,
    /// A prefix that several requests share is being read.
    prewarm: bool,
    /// The priority of the first request in the queue.
    queued: Option<u8>,
}

#[derive(Debug, PartialEq)]
enum NextChunk {
    /// Read on, and start the budget of this round again.
    Alone,
    /// Read on within the budget of this round.
    Same,
    LetOthers,
}

/// What to do after one chunk of a prompt, if there is more of it. `stopped`: its client has given up, or the server is
/// shutting down. Then the round ends here, so that this is dealt with first.
fn next_chunk(others: Others, is_short: bool, stopped: bool) -> NextChunk {
    if stopped {
        return NextChunk::LetOthers;
    }
    let alone = !others.running && !others.paused && !others.prewarm;
    match others.queued {
        None if alone => NextChunk::Alone,
        Some(_) if alone => NextChunk::LetOthers,
        None | Some(0) if is_short => NextChunk::Same,
        _ => NextChunk::LetOthers,
    }
}

/// The next prompt to read a chunk of, and whether its client has given up. Then nothing more of it may be read.
/// While the fast lane may hold up the others (`hold`), only its prompts are read. After that, everyone takes turns.
fn next_prompt(reading: &mut VecDeque<ActiveJob>, hold: bool) -> Option<(ActiveJob, bool)> {
    let next = reading.iter().position(|j| !hold || j.req.priority > 0)?;
    let job = reading.remove(next)?;
    let given_up = job.req.cancel.load(Ordering::Relaxed);
    Some((job, given_up))
}

/// Cache the first `len` tokens of `job` with the state its slot is in now. `len` may lie a little behind
/// the slot's position, as long as the ring still reaches back far enough.
fn cache_state(
    job: &ActiveJob,
    len: usize,
    live_slot: Option<usize>,
    engine: &mut GlimmerEngine,
    pool: &mut PagedKvPool,
) {
    let Ok(swa) = engine.kv.snapshot_swa_slot_pooled(job.swa_slot, &engine.stream) else { return };
    // The drafter's ring is worth keeping only if it covers the whole window before this point.
    let (from, to) = job.taps;
    let whole = to == len && from <= len.saturating_sub(engine.weights.hparams.swa_window);
    let ring = job.dflash_slot.filter(|_| whole).and_then(|slot| {
        let mut buf = engine.kv.acquire_ring_pinned().ok()?;
        let copied = engine.dflash.as_ref()?.park_rings_slot_into(slot, &mut buf, &engine.stream);
        (copied.is_ok() && engine.stream.sync().is_ok()).then_some(buf)
    });
    let unused = pool.register_prefix_full(
        &job.all_tokens[..len],
        &job.block_table,
        swa,
        live_slot,
        ring,
        job.swa_earliest_valid,
        job.abl_on,
        &job.media_spans,
    );
    unused.into_iter().for_each(|b| engine.kv.recycle_pinned(b));
}

/// Prompts with at least this many new tokens are cached as soon as they have been read, so that a second
/// request with the same prompt can use them. Shorter ones wait; see `prompt_end_expires`.
const CACHE_PROMPT_AT_ONCE: usize = 1024;

/// Whether the state at the end of the prompt has to be cached before `rows` more positions are written.
///
/// A client that drops the reasoning from its history continues from the end of the prompt, not of the
/// reply. After a short reply the ring still holds that point, and the entry made at the end of the reply
/// covers both. That saves a voice assistant one 97.5 MiB copy, and a cache entry, per question.
///
/// `slack` is what the ring holds on top of the window. The entry starts at a full page, up to 63 tokens earlier.
fn prompt_end_expires(prompt_len: usize, seq_len: usize, rows: usize, slack: usize) -> bool {
    seq_len + rows > prompt_len + slack.saturating_sub(PAGE_SIZE - 1).min(128)
}

fn cache_prompt_end(job: &mut ActiveJob, engine: &mut GlimmerEngine, pool: &mut PagedKvPool) {
    job.prompt_end_due = false;
    let len = job.prompt_tokens.len();
    if len >= 128 && !pool.has_exact_swa_snapshot(&job.prompt_tokens, &job.media_spans, job.abl_on) {
        cache_state(job, len, None, engine, pool);
    }
}

/// Send the client the rest of its reply and the final result, or the error, and count the request.
fn send_result(job: &mut ActiveJob, metrics: &RwLock<MetricsSnapshot>) {
    if let Some(t0) = job.decode_start {
        job.stats.decode_ms = t0.elapsed().as_secs_f64() * 1000.0;
    }
    job.stats.generated_tokens = job.generated_count;
    if job.failure.is_none() {
        for delta in job.parser.flush_all() {
            let logprobs = job.logprobs.for_delta(&delta);
            let _ = job.req.event_tx.send(JobEvent::Delta { delta, logprobs });
        }
        job.failure = job.parser.refused_tool().map(undeclared_tool);
    }
    let parsed = job.parser.finalize();
    if job.failure.is_none() && lacks_required_call(&job.req, job.ended, &parsed) {
        job.failure = Some("the reply reached a stop sequence before it made the required tool call".to_string());
    }

    if let Ok(mut m) = metrics.write() {
        // `report_error` counts the request itself if it failed.
        m.requests_total += u64::from(job.failure.is_none());
        m.prompt_tokens_total += job.stats.prompt_tokens as u64;
        m.cached_tokens_total += job.stats.cached_tokens as u64;
        m.generated_tokens_total += job.stats.generated_tokens as u64;
        m.dflash_steps_total += job.stats.dflash_steps as u64;
        m.dflash_drafted_total += job.stats.dflash_drafted as u64;
        m.dflash_accepted_total += job.stats.dflash_accepted as u64;
        m.dflash_verified_total += job.stats.dflash_verified as u64;
        m.prefill_seconds_total += job.stats.prefill_ms * 1e-3;
        m.decode_seconds_total += job.stats.decode_ms * 1e-3;
    }

    match job.failure.take() {
        Some(msg) => report_error(&job.req, metrics, msg),
        None => {
            let _ = job.req.event_tx.send(JobEvent::Finished {
                finish_reason: finish_reason(job.ended, &parsed),
                parsed,
                stats: job.stats.clone(),
                logprobs: job.req.params.want_logprobs.then(|| std::mem::take(&mut job.logprobs.all)),
            });
        }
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
    // Capture cancel state BEFORE emitting Finished (client close after [DONE] sets cancel=true!).
    let was_cancelled = job.req.cancel.load(Ordering::Relaxed);
    send_result(&mut job, metrics);

    // Register completed conversation's full pages into warm Radix+SWA cache using pooled pinned DDR4!
    if !was_cancelled
        && job.prefill_pos == job.prompt_tokens.len()
        && job.all_tokens.len() >= 128
    {
        cache_state(&job, job.all_tokens.len(), Some(job.swa_slot), engine, pool);
    } else if job.prompt_end_due {
        // The client left, but may well ask again: at least keep the prompt that was read.
        cache_prompt_end(&mut job, engine, pool);
    }
    for unused in pool.prune_orphaned_swa_snapshots() {
        engine.kv.recycle_pinned(unused);
    }
    release_job(&mut job, pool, free_dflash_slots);
}

/// Logprobs of the visible text. A token's entry goes out with the piece of text that completes the token.
/// So a token that a stop sequence cuts short has none: its bytes would give away hidden text.
#[derive(Default)]
struct ContentLogprobs {
    /// Entries still waiting for the end of their token to be sent, with its position in the text.
    waiting: VecDeque<(usize, TokenLogprob)>,
    sent_text: usize,
    all: Vec<TokenLogprob>,
}

impl ContentLogprobs {
    /// Add the entry of the content token that `parser` has just taken.
    fn add(&mut self, entry: TokenLogprob, parser: &GlimmerStreamParser) {
        // The token that completes a stop sequence always ends in hidden text.
        if !parser.hit_stop() {
            self.waiting.push_back((parser.content_position(), entry));
        }
    }

    /// Entries that go out together with `delta`.
    fn for_delta(&mut self, delta: &StreamDelta) -> Vec<TokenLogprob> {
        let StreamDelta::Content(text) = delta else { return Vec::new() };
        self.sent_text += text.len();
        let mut out = Vec::new();
        while let Some((_, entry)) = self.waiting.pop_front_if(|(end, _)| *end <= self.sent_text) {
            out.push(entry);
        }
        self.all.extend_from_slice(&out);
        out
    }
}

fn undeclared_tool(name: &str) -> String {
    format!("the model tried to make a call to \"{name}\", which this request does not allow")
}

fn push_and_check_finish(
    job: &mut ActiveJob,
    tok: u32,
    logprob: Option<TokenLogprob>,
    tokenizer: &glimmer_core::tokenizer::GlimmerTokenizer,
) -> bool {
    job.generated_count += 1;
    job.req.params = job.req.params.after(1);
    *job.token_counts.entry(tok).or_insert(0) += 1;
    job.guards.commit_token(tok, tokenizer);
    if let Some(why) = job.guards.failure() {
        job.failure = Some(why.to_string());
        return true;
    }
    let was_content = job.parser.is_in_content_channel();
    let deltas = job.parser.push_token_id(tok, tokenizer);
    if let Some(entry) = logprob.filter(|_| was_content && tok < 200_000) {
        job.logprobs.add(entry, &job.parser);
    }
    for delta in deltas {
        let logprobs = job.logprobs.for_delta(&delta);
        if job.req.event_tx.send(JobEvent::Delta { delta, logprobs }).is_err() {
            return true;
        }
    }
    if let Some(name) = job.parser.refused_tool() {
        job.failure = Some(undeclared_tool(name));
        return true;
    }
    job.ended = job.parser.hit_stop() || tok == EOS_ID || tok == EOT_ID;
    job.ended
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

/// Spill paused DDR4 buffers, those that resume last first, to NVMe (`<paused_dir>/job_<id>_*.bin`) if DDR4 budget is exceeded!
fn enforce_paused_ddr4_budget(
    paused: &mut VecDeque<PausedJob>,
    budget: usize,
    paused_dir: &PathBuf,
) {
    let mut cur_bytes = paused_ddr4_bytes(paused);
    if cur_bytes <= budget {
        return;
    }
    for pj in paused.iter_mut().rev() {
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
/// The job at the front resumes next, so its pages go last.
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
    for pj in paused.iter_mut().rev() {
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

/// Bytes that can still be allocated: what the machine has, or what is left of the container's limit if that is less.
/// The arguments are the contents of `/proc/meminfo`, and of the container's `memory.max`, `memory.current` and
/// `memory.stat`.
fn free_memory(meminfo: Option<&str>, limit: Option<&str>, used: Option<&str>, stat: Option<&str>) -> Option<usize> {
    let kb = meminfo?.lines().find_map(|l| l.strip_prefix("MemAvailable:"))?;
    let machine = kb.trim().strip_suffix("kB")?.trim().parse::<usize>().ok()?.checked_mul(1024)?;
    let number = |text: Option<&str>| text?.trim().parse::<usize>().ok();
    // Without a limit it says "max". Then the machine decides.
    // Cached files count as used, such as 20 GB of model files, but make way when memory is needed.
    let files: usize = ["active_file ", "inactive_file "].iter()
        .filter_map(|key| number(stat?.lines().find_map(|l| l.strip_prefix(key)))).sum();
    let container = number(limit).map(|limit| limit.saturating_sub(number(used).unwrap_or(0).saturating_sub(files)));
    Some(machine.min(container.unwrap_or(usize::MAX)))
}

/// What to allocate while the server is idle: the whole prefix cache (about 7 GiB), and the picture encoder's
/// layers (3.5 GiB). Only on a machine with plenty of RAM, otherwise as entries are made or not at all.
fn allocate_ahead(engine: &GlimmerEngine) -> (bool, bool) {
    let cache = (MAX_SWA_SNAPSHOTS + 2) * (engine.kv.swa_slot_total_bytes() + engine.kv.ring_bytes);
    let layers = engine.vision.as_ref().map_or(0, |v| v.kept_bytes());
    let read = |path: &str| std::fs::read_to_string(path).ok();
    let available = free_memory(read("/proc/meminfo").as_deref(), read("/sys/fs/cgroup/memory.max").as_deref(), read("/sys/fs/cgroup/memory.current").as_deref(),
        read("/sys/fs/cgroup/memory.stat").as_deref());
    let plenty = |need: usize| engine.kv.max_batch > 1 && available.is_some_and(|bytes| bytes >= 3 * need);
    let keep_layers = match std::env::var("GLIMMER_VISION_KEEP").as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        _ => plenty(cache + layers),
    };
    (plenty(cache), keep_layers && layers > 0)
}

/// Paused jobs don't survive a restart, but after a crash their files do.
fn remove_stale_pause_files(dir: &std::path::Path) {
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let name = entry.file_name();
        let id = name.to_str().and_then(|n| {
            let n = n.strip_prefix("job_")?;
            n.strip_suffix("_swa.bin").or_else(|| n.strip_suffix("_global.bin"))
        });
        if id.is_some_and(|id| !id.is_empty() && id.bytes().all(|b| b.is_ascii_digit())) {
            let _ = std::fs::remove_file(entry.path());
        }
    }
}

pub const SHUTDOWN_MESSAGE: &str = "the server is shutting down; please retry";

/// First queued job that isn't waiting for the shared prefix now being prewarmed.
fn next_admissible(pending: &VecDeque<PreparedJob>, prewarm: Option<&Prewarm>) -> Option<usize> {
    pending.iter().position(|j| !prewarm.is_some_and(|pw| pw.serves(j)))
}

/// Which of the running jobs `(priority, tokens)` to pause for a request of priority `below` that lacks room
/// for `want` tokens (0 if it only lacks a slot): the lowest priority, then the smallest that makes room.
fn preemption_victim(jobs: impl Iterator<Item = (u8, usize)>, below: u8, want: usize) -> Option<usize> {
    jobs.enumerate()
        .filter(|&(_, (prio, _))| prio < below)
        .min_by_key(|&(_, (prio, tokens))| (prio, tokens < want, if tokens < want { usize::MAX - tokens } else { tokens }))
        .map(|(i, _)| i)
}

/// Which running job to pause when the cache is full: the lowest priority, then the newest.
fn page_victim(jobs: impl Iterator<Item = (u8, u64)>) -> usize {
    jobs.enumerate().min_by_key(|&(_, (prio, id))| (prio, std::cmp::Reverse(id))).map_or(0, |(i, _)| i)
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
            pool.ring_slack = engine.kv.swa_ring - engine.weights.hparams.swa_window;
            let (mut fill_cache, mut keep_layers) = allocate_ahead(&engine);
            if let Some(ref snap_dir) = cfg.slot_snapshot_dir {
                if let Err(e) = engine.kv.load_paged_radix_from_dir(&mut pool, snap_dir, &engine.stream) {
                    eprintln!("[glimmer-server] Warning: could not restore cache snapshots: {e}");
                }
            }
            let load_layers = std::env::var("GLIMMER_VISION_VRAM").as_deref() != Ok("0");
            if load_layers {
                if let Err(e) = engine.share_cache_with_vision(&mut pool) {
                    eprintln!("[glimmer-server] Warning: the picture encoder stays in main memory: {e:#}");
                }
            }
            let mut last_lent = Instant::now();
            let paused_dir = cfg
                .slot_snapshot_dir
                .as_ref()
                .map(|d| d.join("paused"))
                .unwrap_or_else(|| PathBuf::from("/tmp/glimmer-paused"));
            remove_stale_pause_files(&paused_dir);

            let mut next_job_id: u64 = 1;
            let mut pending: VecDeque<PreparedJob> = VecDeque::new();
            let mut active_prefill: VecDeque<ActiveJob> = VecDeque::new();
            let mut active_decode: Vec<ActiveJob> = Vec::new();
            let mut paused: VecDeque<PausedJob> = VecDeque::new();
            let mut prewarm: Option<Prewarm> = None;
            let mut free_dflash_slots: VecDeque<usize> = (0..DFLASH_RING_SLOTS).collect();
            let mut fast_lane = FastLane::default();
            // Ordinary replies that sit out the current decode step in favour of the fast lane.
            let mut held_decode: Vec<ActiveJob> = Vec::new();
            let mut d2d_swa_forks: u64 = 0;
            let mut h2d_swa_restores: u64 = 0;
            let mut total_pauses: u64 = 0;
            let mut shutdown_ack: Option<oneshot::Sender<()>> = None;

            let heartbeat = || last_act_bg.store(unix_secs_now(), Ordering::Relaxed);
            let mut health_written: Option<(Instant, [usize; 3])> = None;
            let mut update_health = |eng: &GlimmerEngine,
                                 now: bool,
                                 act: usize,
                                 q: usize,
                                 pz: usize,
                                 rp: usize,
                                 d2d: u64,
                                 h2d: u64,
                                 tp: u64| {
                heartbeat();
                // Building the report on every decode step would be wasted work. A changed load is always
                // reported, because a lone long prefill passes here only once.
                let load = [act, q, pz];
                if !now && health_written.is_some_and(|(t, l)| l == load && t.elapsed() < Duration::from_millis(200)) {
                    return;
                }
                health_written = Some((Instant::now(), load));
                if let Ok(mut h) = health_bg.write() {
                    *h = snapshot_health(eng, &cfg, act, q, pz, rp, d2d, h2d, tp);
                }
            };

            let handle_cmd = |cmd: SchedulerCmd,
                              eng: &mut GlimmerEngine,
                              pending: &mut VecDeque<PreparedJob>,
                              next_job_id: &mut u64,
                              shutdown_ack: &mut Option<oneshot::Sender<()>>| {
                heartbeat();
                match cmd {
                    SchedulerCmd::PdfLookup { key: (hash, max, dpi), reply } => {
                        if shutdown_ack.is_none() { let _ = reply.send(eng.cached_pdf(hash, max, dpi)); }
                    }
                    SchedulerCmd::PdfStore { key: (hash, max, dpi), pages } => {
                        if shutdown_ack.is_none() { eng.cache_complete_pdf(hash, max, dpi, pages); }
                    }
                    SchedulerCmd::PdfPage { page, dpi, cancel, reply } => {
                        if shutdown_ack.is_none() && !cancel.load(Ordering::Relaxed) && !reply.is_closed() {
                            let _ = reply.send(eng.encode_pdf_page(page, dpi));
                        }
                    }
                    SchedulerCmd::Submit(req) if shutdown_ack.is_some() => {
                        report_error(&req, &metrics_bg, SHUTDOWN_MESSAGE);
                    }
                    SchedulerCmd::Submit(mut req) => {
                        if req.cancel.load(Ordering::Relaxed) {
                            return;
                        }
                        match prepare_multimodal_prompt(eng, &mut req, &cfg, &heartbeat) {
                            Ok((tokens, ..)) if tokens.len() >= cfg.max_ctx => {
                                let msg = format!(
                                    "prompt of {} tokens exceeds the context limit (max_ctx {})",
                                    tokens.len(),
                                    cfg.max_ctx
                                );
                                report_error(&req, &metrics_bg, msg);
                            }
                            Ok((prompt_tokens, sys_snap_pos, vision_map, media_spans)) => {
                                // The next visible token is sampled before its KV entry is written.
                                req.params.max_tokens = req.params.max_tokens.min(cfg.max_ctx - prompt_tokens.len());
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
                                        skip_prewarm: false,
                                        replay_gate: None,
                                        blocked_at: None,
                                    },
                                );
                            }
                            Err(e) => report_error(&req, &metrics_bg, e.to_string()),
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
                        // The connection may have closed while the frame was waiting.
                        if reply.is_closed() {
                            return;
                        }
                        let res = if shutdown_ack.is_some() {
                            Err(anyhow::anyhow!(SHUTDOWN_MESSAGE))
                        } else {
                            eng.encode_stream_rgb(
                                &rgb,
                                prev_rgb.as_deref(),
                                width,
                                height,
                                content_hash,
                                max_tokens,
                                temporal_pair,
                                time_s,
                            )
                        };
                        let _ = reply.send(res);
                    }
                    SchedulerCmd::Shutdown(tx) => *shutdown_ack = Some(tx),
                }
            };
            let mut inbox = Inbox::default();
            // `fast_running`: whether fast-lane work is being read or written at the moment.
            let drain_cmds = |inbox: &mut Inbox,
                              fast_running: bool,
                              cmd_rx: &mut mpsc::UnboundedReceiver<SchedulerCmd>,
                              eng: &mut GlimmerEngine,
                              pending: &mut VecDeque<PreparedJob>,
                              next_job_id: &mut u64,
                              shutdown_ack: &mut Option<oneshot::Sender<()>>| {
                while let Ok(cmd) = cmd_rx.try_recv() {
                    inbox.waiting.push_back(cmd);
                }
                while let Some(cmd) = inbox.next_quick() {
                    handle_cmd(cmd, eng, pending, next_job_id, shutdown_ack);
                }
                if shutdown_ack.is_some() {
                    // These are only refused now, which is quick.
                    for cmd in inbox.waiting.drain(..) {
                        handle_cmd(cmd, eng, pending, next_job_id, shutdown_ack);
                    }
                    return;
                }
                let fast = fast_running || pending.iter().any(|j| j.req.priority > 0);
                if let Some(cmd) = inbox.next_slow(fast, Instant::now()) {
                    handle_cmd(cmd, eng, pending, next_job_id, shutdown_ack);
                }
            };

            loop {
                active_decode.append(&mut held_decode);
                // Clean up cancelled queued and paused jobs immediately
                pending.retain(|j| !j.req.cancel.load(Ordering::Relaxed));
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

                // Shutdown: the server has already given running replies time to finish. Whatever is left
                // ends here, so that saving the cache can start.
                if shutdown_ack.is_some() {
                    for j in pending.drain(..) {
                        report_error(&j.req, &metrics_bg, SHUTDOWN_MESSAGE);
                    }
                    for j in active_prefill.drain(..) {
                        fail_job(j, SHUTDOWN_MESSAGE, &mut pool, &mut free_dflash_slots, &metrics_bg);
                    }
                    for pj in paused.drain(..) {
                        pool.release_pages(&pj.job.block_table);
                        report_error(&pj.job.req, &metrics_bg, SHUTDOWN_MESSAGE);
                    }
                    for mut j in active_decode.drain(..) {
                        // Finalizing keeps the conversation in the cache that is about to be saved.
                        j.failure = Some(SHUTDOWN_MESSAGE.to_string());
                        finalize_active_job(j, &mut engine, &mut pool, &mut free_dflash_slots, &metrics_bg);
                    }
                    break;
                }

                // 1. Block when completely idle until a command arrives
                if pending.is_empty()
                    && inbox.waiting.is_empty()
                    && active_prefill.is_empty()
                    && active_decode.is_empty()
                    && paused.is_empty()
                    && prewarm.is_none()
                {
                    engine.kv.evict_expired();
                    sched_state_bg.store(SCHED_STATE_IDLE, Ordering::Relaxed);
                    update_health(
                        &engine,
                        true,
                        0,
                        0,
                        0,
                        pool.cached_radix_pages(),
                        d2d_swa_forks,
                        h2d_swa_restores,
                        total_pauses,
                    );

                    engine.lend_to_vision(&mut pool);
                    let recv_cmd = loop {
                        if let Ok(cmd) = cmd_rx.try_recv() {
                            break Some(cmd);
                        }
                        // One buffer at a time, so that a request never waits for more than one.
                        fill_cache = fill_cache && engine.kv.allocate_ahead(MAX_SWA_SNAPSHOTS);
                        if !fill_cache {
                            keep_layers = keep_layers && engine.vision.as_ref().is_some_and(|v| v.keep_layer());
                        }
                        if !fill_cache && !keep_layers && !(load_layers && engine.load_vision_layer()) {
                            break cmd_rx.blocking_recv();
                        }
                    };
                    heartbeat();
                    sched_state_bg.store(SCHED_STATE_BUSY, Ordering::Relaxed);
                    let Some(cmd) = recv_cmd else { break };
                    inbox.waiting.push_back(cmd);
                    drain_cmds(&mut inbox, false, &mut cmd_rx, &mut engine, &mut pending, &mut next_job_id, &mut shutdown_ack);
                    // Brief 5 ms coalesce ONLY for normal-priority large prompts (>1024 tok)
                    // so parallel bursts land together without delaying the fast lane!
                    if engine.kv.max_batch > 1
                        && pending.front().is_some_and(|j| j.req.priority == 0 && j.prompt_tokens.len() >= 1024)
                    {
                        std::thread::sleep(Duration::from_millis(5));
                    }
                }
                // Text that ended may have left room for the picture encoder again.
                if last_lent.elapsed() >= Duration::from_secs(1) {
                    engine.lend_to_vision(&mut pool);
                    last_lent = Instant::now();
                }
                let fast_running = active_prefill.iter().chain(&active_decode).any(|j| j.req.priority > 0);
                drain_cmds(&mut inbox, fast_running, &mut cmd_rx, &mut engine, &mut pending, &mut next_job_id, &mut shutdown_ack);
                if shutdown_ack.is_some() {
                    continue;
                }

                // 2. #4 Priority Preemption via Pause-and-Offload (NOT discard!)
                // If a high-priority request is waiting and lower-priority jobs hold every GPU SWA slot, or the
                // pages it needs, pause ONE victim job to DDR4 (2.1-3.9 ms!) so it runs IMMEDIATELY!
                loop {
                    let Some(incoming) = next_admissible(&pending, prewarm.as_ref())
                        .map(|i| &pending[i])
                        .filter(|j| j.req.priority > 0)
                    else {
                        break;
                    };
                    let incoming_prio = incoming.req.priority;
                    let incoming_pages = incoming.prompt_tokens.len().div_ceil(PAGE_SIZE);
                    // It has been tried, and nothing has been freed since.
                    let lacks_pages = incoming.blocked_at.is_some_and(|free| pool.unpinned_page_count() <= free);
                    if pool.free_swa_slot_count() > 0 && !lacks_pages {
                        break;
                    }

                    // Pick the victim from the running replies, else from the prompts being read
                    let want = if lacks_pages { incoming_pages * PAGE_SIZE } else { 0 };
                    let held = |j: &ActiveJob| (j.req.priority, j.block_table.len() * PAGE_SIZE);
                    let victim_opt = if let Some(idx) = preemption_victim(active_decode.iter().map(held), incoming_prio, want) {
                        Some((active_decode.remove(idx), true))
                    } else {
                        preemption_victim(active_prefill.iter().map(held), incoming_prio, want)
                            .and_then(|idx| active_prefill.remove(idx).map(|j| (j, false)))
                    };
                    let Some((victim, was_decoding)) = victim_opt else {
                        break; // All active slots are already same or higher priority
                    };

                    // Keep victim's Global KV pages in VRAM unless incoming request needs the pages!
                    let offload = lacks_pages || !pool.can_alloc_pages(incoming_pages);
                    match pause_job(
                        victim, was_decoding, offload, &mut engine, &mut pool, &mut free_dflash_slots, &mut paused,
                    ) {
                        Ok(()) => {
                            total_pauses += 1;
                            enforce_paused_ddr4_budget(&mut paused, cfg.paused_ddr4_budget_bytes, &paused_dir);
                        }
                        Err(victim) => {
                            if was_decoding {
                                active_decode.push(*victim);
                            } else {
                                active_prefill.push_back(*victim);
                            }
                            break;
                        }
                    }
                }

                // 3. Shared Prefix Pre-Warming (#2 & #3): prefill shared prefix ONCE into Radix+SWA
                //    with live_gpu_slot so all queued requests fork via 0.11 ms GPU-to-GPU D2D!
                //    Requests that share it wait in `pending`; everything else carries on.
                if let Some(pw) = prewarm.take_if(|pw| !pending.iter().any(|j| pw.serves(j))) {
                    // Every request that wanted this prefix has gone away.
                    pool.release_pages(&pw.block_table);
                    pool.free_swa_slot(pw.swa_slot);
                }
                if prewarm.is_none() && pool.free_swa_slot_count() > 0 {
                    if let Some((idx, prefix_len)) = find_shared_prefix_candidate(&pending) {
                        let abl_on = engine.abl.as_ref().is_some_and(|a| !a.has_gate());
                        let tokens = pending[idx].prompt_tokens[..prefix_len].to_vec();
                        let media_spans = spans_before(&pending[idx].media_spans, prefix_len);
                        // One token more than the prefix, because a match always leaves a token to run.
                        let already_cached = pool
                            .match_and_pin_prefix_ex(
                                &pending[idx].prompt_tokens[..prefix_len + 1],
                                &media_spans,
                                abl_on,
                                engine.kv.swa_ring,
                                engine.weights.hparams.swa_window,
                            )
                            .is_some_and(|(len, pages, ..)| {
                                pool.release_pages(&pages);
                                len >= prefix_len
                            });
                        if !already_cached {
                            let mut pw = Prewarm {
                                tokens,
                                media_spans,
                                vision_map: pending[idx].vision_map.clone(),
                                swa_slot: pool.alloc_swa_slot().expect("checked above"),
                                block_table: Vec::new(),
                                pos: 0,
                                swa_earliest_valid: 0,
                                abl_on,
                                started: Instant::now(),
                            };
                            // Start after whatever part of the prefix is already cached.
                            let cached = acquire_prefix(
                                &engine, &mut pool, &pw.tokens, &pw.media_spans, abl_on, pw.swa_slot,
                            );
                            if let Some(c) = cached {
                                pw.pos = c.len;
                                pw.block_table = c.block_table;
                                pw.swa_earliest_valid = c.earliest_valid;
                            }
                            let need_p = prefix_len.div_ceil(PAGE_SIZE) - pw.block_table.len();
                            free_vram_pages_from_paused(
                                &mut paused,
                                need_p,
                                &engine,
                                &mut pool,
                                cfg.paused_ddr4_budget_bytes,
                                &paused_dir,
                            );
                            if pool.ensure_pages(&mut pw.block_table, prefix_len).is_ok() {
                                prewarm = Some(pw);
                            } else {
                                pool.release_pages(&pw.block_table);
                                pool.free_swa_slot(pw.swa_slot);
                            }
                        }
                    }
                }

                // 4. Admit High-Priority Pending -> Resume Paused Jobs -> Admit Normal Pending!
                while pool.free_swa_slot_count() > 0 {
                    let running = !active_prefill.is_empty() || !active_decode.is_empty() || prewarm.is_some();
                    // Decide whether to admit a high-priority pending job, resume a paused job, or admit normal pending!
                    let next_pending = next_admissible(&pending, prewarm.as_ref());
                    let top_pending_prio = next_pending.map(|i| pending[i].req.priority);
                    let top_paused_prio = paused.front().map(|p| p.job.req.priority);

                    if paused_goes_first(top_pending_prio, top_paused_prio) {
                        let Some(mut pj) = paused.pop_front() else { break };
                        // Leave room to generate, or the job would be paused again right away.
                        let want_p = (pj.job.seq_len + PAGE_SIZE * 4).min(cfg.max_ctx).div_ceil(PAGE_SIZE);
                        let need_p = want_p.saturating_sub(pj.job.block_table.len());
                        free_vram_pages_from_paused(
                            &mut paused,
                            need_p,
                            &engine,
                            &mut pool,
                            cfg.paused_ddr4_budget_bytes,
                            &paused_dir,
                        );
                        if running && !pool.can_alloc_pages(need_p) {
                            // Running requests will finish and make room. New ones must not take it first.
                            paused.push_front(pj);
                            break;
                        }
                        let Some(swa_slot) = pool.alloc_swa_slot() else {
                            paused.push_front(pj);
                            break;
                        };
                        let t_res = Instant::now();
                        pool.invalidate_live_gpu_slot(swa_slot);
                        pj.job.swa_slot = swa_slot;

                        // Restore Global KV pages if they were offloaded, then the SWA ring
                        let restored = (|| -> Result<()> {
                            if let Some((g_off, n_pages)) = pj.global_offload.take() {
                                pj.job.block_table = pool.alloc_pages(n_pages)?;
                                let gb = g_off.into_pinned()?;
                                engine.kv.restore_global_pages(&pj.job.block_table, &gb, &engine.stream)?;
                            }
                            let sb = pj.swa_offload.into_pinned()?;
                            engine.kv.restore_swa_slot(swa_slot, &sb, &engine.stream)?;
                            engine.stream.sync()?;
                            engine.kv.recycle_pinned(sb);
                            Ok(())
                        })();
                        if let Err(e) = restored {
                            fail_job(pj.job, e.to_string(), &mut pool, &mut free_dflash_slots, &metrics_bg);
                            continue;
                        }
                        let res_ms = t_res.elapsed().as_secs_f64() * 1000.0;
                        pj.job.stats.restore_ms += res_ms;
                        eprintln!(
                            "[glimmer-pause] Resumed job {} into slot={swa_slot} (seq_len={}) in {res_ms:.2} ms after {:.0} ms paused!",
                            pj.job.id,
                            pj.job.seq_len,
                            pj.paused_at.elapsed().as_secs_f64() * 1000.0
                        );
                        if pj.was_decoding {
                            active_decode.push(pj.job);
                        } else {
                            active_prefill.push_front(pj.job);
                        }
                        continue;
                    }

                    // Otherwise admit from `pending`
                    let Some(idx) = next_pending else { break };
                    if running && pending[idx].blocked_at.is_some_and(|free| pool.unpinned_page_count() <= free) {
                        break; // nothing has been freed since it last failed to fit
                    }
                    let Some(mut job) = pending.remove(idx) else { break };
                    let Some(swa_slot) = pool.alloc_swa_slot() else {
                        pending.insert(idx, job);
                        break;
                    };

                    let initial_abl_on = job.replay_gate.is_some() || engine.abl.as_ref().is_some_and(|a| !a.has_gate());
                    let cached =
                        acquire_prefix(&engine, &mut pool, &job.prompt_tokens, &job.media_spans, initial_abl_on, swa_slot);
                    let fast = job.req.priority > 0;
                    if fast && job.sys_snap_pos >= 256 && cached.as_ref().is_some_and(|c| c.len >= job.sys_snap_pos) {
                        pool.protect_prefix(&job.prompt_tokens[..job.sys_snap_pos], &job.media_spans, initial_abl_on);
                    }
                    let (cached_len, swa_earliest_valid, restore_ms, mut block_table, swa_key) = match cached {
                        Some(c) => {
                            if c.from_gpu {
                                d2d_swa_forks += 1;
                            } else {
                                h2d_swa_restores += 1;
                            }
                            (c.len, c.earliest_valid, c.ms, c.block_table, Some(c.key))
                        }
                        None => (0, 0, 0.0, Vec::new(), None),
                    };

                    let need_new_pages = job.prompt_tokens.len().div_ceil(PAGE_SIZE).saturating_sub(block_table.len());
                    free_vram_pages_from_paused(
                        &mut paused,
                        need_new_pages,
                        &engine,
                        &mut pool,
                        cfg.paused_ddr4_budget_bytes,
                        &paused_dir,
                    );
                    if let Err(e) = pool.ensure_pages(&mut block_table, job.prompt_tokens.len()) {
                        pool.release_pages(&block_table);
                        pool.free_swa_slot(swa_slot);
                        if running {
                            // The pages are held by running requests: wait for one of them to finish.
                            job.blocked_at = Some(pool.unpinned_page_count());
                            pending.insert(idx, job);
                            break;
                        }
                        report_error(&job.req, &metrics_bg, e.to_string());
                        continue;
                    }

                    let dflash_slot = if engine.opts.use_dflash && engine.dflash.is_some() {
                        take_ring(&mut free_dflash_slots, fast)
                    } else {
                        None
                    };
                    let mut restored_dflash_ring = false;
                    let window_start = cached_len.saturating_sub(engine.weights.hparams.swa_window);
                    if let (Some(ds), Some(df)) = (dflash_slot, engine.dflash.as_mut()) {
                        // Restore cached 50 MiB DFlash 2 ring into this job's `dflash_slot` (~2 ms)
                        // so Turn 2+ immediately hits full DFlash 2 speed on token #1!
                        if let Some(df_buf) = swa_key.as_ref().and_then(|k| pool.get_dflash_snapshot(k, cached_len)) {
                            if df.restore_rings_slot(ds, df_buf, &engine.stream).is_ok() {
                                let _ = engine.stream.sync();
                                df.set_slot_valid_start(ds, window_start);
                                restored_dflash_ring = true;
                            }
                        }
                        // If we hold a DFlash slot without a restored ring, clear it & set valid_start = cached_len
                        // so drafter attention NEVER reads stale K/V left behind by a previous occupant!
                        if !restored_dflash_ring {
                            let _ = df.reset_slot(ds, cached_len, &engine.stream);
                        }
                    }

                    let rng_state = init_rng_state(job.req.params.seed);
                    let guards = build_sampling_guards(&job.req);
                    let parser = build_parser(&job.req, &guards);
                    let stats = GenerationStats {
                        prompt_tokens: job.prompt_tokens.len(),
                        cached_tokens: cached_len,
                        abl_triggered: job.replay_gate.is_some(),
                        abl_gate_score: job.replay_gate.map(|(score, _)| score),
                        prefill_ms: job.replay_gate.map_or(0.0, |(_, ms)| ms),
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
                        dflash_slot,
                        dflash_synced: restored_dflash_ring && cached_len == prompt_len,
                        taps: (if restored_dflash_ring { window_start } else { cached_len }, cached_len),
                        prompt_end_due: false,
                        ended: false,
                        failure: None,
                        spec_ema_tok_per_step: 3.5,
                        spec_steps_seen: 0,
                        spec_cooldown: 0,
                        logprobs: ContentLogprobs::default(),
                    };
                    if prio > 0 {
                        active_prefill.push_front(active);
                    } else {
                        active_prefill.push_back(active);
                    }
                }

                update_health(
                    &engine,
                    false,
                    active_prefill.len() + active_decode.len(),
                    pending.len() + inbox.requests(),
                    paused.len(),
                    pool.cached_radix_pages(),
                    d2d_swa_forks,
                    h2d_swa_restores,
                    total_pauses,
                );

                // While the fast lane is busy, everything else waits, up to a limit.
                let fast_running = active_prefill.iter().chain(&active_decode).any(|j| j.req.priority > 0);
                let hold = fast_lane.update(fast_running, Instant::now());
                let chunk = fast_lane.chunk(engine.opts.ubatch, Instant::now());

                // One chunk of the shared prefix per tick, in turn with prefill and decode below.
                let prewarm_is_fast = prewarm
                    .as_ref()
                    .is_some_and(|pw| pending.iter().any(|j| j.req.priority > 0 && pw.serves(j)));
                if let Some(mut pw) = prewarm.take_if(|_| prewarm_is_fast || !hold) {
                    let clen =
                        (pw.tokens.len() - pw.pos).min(if prewarm_is_fast { engine.opts.ubatch } else { chunk });
                    pool.invalidate_live_gpu_slot(pw.swa_slot);
                    let res = engine.prefill_chunk_paged(
                        pw.swa_slot,
                        &pw.block_table,
                        pw.pos,
                        &pw.tokens[pw.pos..pw.pos + clen],
                        Some(&pw.vision_map).filter(|m| !m.is_empty()),
                        false,
                        false,
                        0,
                        pw.abl_on,
                        false,
                    );
                    pw.pos += clen;
                    pw.swa_earliest_valid = pw.swa_earliest_valid.max(pw.pos.saturating_sub(engine.kv.swa_ring));
                    let finished = match res {
                        Ok(()) if pw.pos < pw.tokens.len() => None,
                        Ok(()) => Some(engine.kv.snapshot_swa_slot_pooled(pw.swa_slot, &engine.stream)),
                        Err(e) => Some(Err(e)),
                    };
                    match finished {
                        None => prewarm = Some(pw),
                        Some(outcome) => {
                            match outcome {
                                Ok(swa_snap) => {
                                    let unused = pool.register_prefix_full(
                                        &pw.tokens,
                                        &pw.block_table,
                                        swa_snap,
                                        Some(pw.swa_slot),
                                        None,
                                        pw.swa_earliest_valid,
                                        pw.abl_on,
                                        &pw.media_spans,
                                    );
                                    unused.into_iter().for_each(|b| engine.kv.recycle_pinned(b));
                                    eprintln!(
                                        "[glimmer-batch] Pre-warmed shared Radix+SWA prefix ({} tok, live_slot={}, abl={}, queued={}) in {:.1} ms",
                                        pw.tokens.len(),
                                        pw.swa_slot,
                                        pw.abl_on,
                                        pending.len(),
                                        pw.started.elapsed().as_secs_f64() * 1000.0
                                    );
                                }
                                Err(e) => {
                                    eprintln!("[glimmer-batch] shared prefix prefill error: {e}");
                                    for j in pending.iter_mut().filter(|j| pw.serves(j)) {
                                        j.skip_prewarm = true;
                                    }
                                }
                            }
                            pool.release_pages(&pw.block_table);
                            pool.free_swa_slot(pw.swa_slot);
                        }
                    }
                }

                // 5. #1 Short-Prefill Drain + Chunked Prefill!
                //    - Drains short prefills (`remaining <= ubatch`, up to 2048 tokens/tick) so B=16 hits
                //      full batch CUDA Graph on Tick 1!
                //    - Long prefills (`remaining > ubatch`) advance one chunk (`FastLane::chunk`) per tick.
                let mut prefill_toks_this_tick = 0usize;
                let max_prefill_toks_this_tick = 2048usize;

                while let Some((mut job, given_up)) = next_prompt(&mut active_prefill, hold) {
                    let fast = job.req.priority > 0;
                    if given_up {
                        // A client that gave up on a long prompt often sends it again. Keep what was read.
                        if job.all_tokens.len() >= job.stats.cached_tokens + CACHE_PROMPT_AT_ONCE {
                            cache_state(&job, job.all_tokens.len(), Some(job.swa_slot), &mut engine, &mut pool);
                        }
                        release_job(&mut job, &mut pool, &mut free_dflash_slots);
                        continue;
                    }
                    let rem = job.prompt_tokens.len() - job.prefill_pos;
                    let is_short = rem <= engine.opts.ubatch;
                    if prefill_toks_this_tick > 0 && (!is_short || prefill_toks_this_tick + rem > max_prefill_toks_this_tick) {
                        active_prefill.push_front(job);
                        break;
                    }

                    let mut clen = rem.min(if fast { engine.opts.ubatch } else { chunk });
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
                    let eval_gate = is_last && !job.abl_on && engine.abl.as_ref().is_some_and(|a| a.has_gate());
                    last_act_bg.store(unix_secs_now(), Ordering::Relaxed);

                    // Record what the drafter needs: the window before the end of the prompt, and the one
                    // before the end of the system prompt, so that the next chat with the same system prompt
                    // starts with a drafter that knows it.
                    let on_shared_rings = |j: &&ActiveJob| j.dflash_slot != Some(FAST_RING_SLOT);
                    let sharing = active_prefill.iter().chain(&active_decode).filter(on_shared_rings).count() + 1;
                    let df_slot = job.dflash_slot.unwrap_or(0);
                    let may_record = engine.opts.use_dflash
                        && job.dflash_slot.is_some_and(|s| s == FAST_RING_SLOT || sharing <= MAX_DFLASH_SLOTS);
                    let window = engine.dflash.as_ref().map_or(0, |df| df.swa_window);
                    let (from, to) = (job.prefill_pos, job.prefill_pos + clen);
                    let before = |end: usize| from < end && to > end.saturating_sub(window);
                    let record_taps = may_record
                        && (before(job.prompt_tokens.len())
                            || (job.sys_snap_pos >= 256
                                && before(job.sys_snap_pos)
                                && !pool.has_exact_swa_snapshot(
                                    &job.prompt_tokens[..job.sys_snap_pos],
                                    &job.media_spans,
                                    job.abl_on,
                                )));
                    if record_taps && job.taps.1 != from {
                        // Something in between was not recorded: the drafter may only look back this far.
                        if let Some(ref mut df) = engine.dflash {
                            let _ = df.reset_slot(df_slot, from, &engine.stream);
                        }
                        job.taps = (from, from);
                    }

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
                            if record_taps {
                                job.taps.1 = job.prefill_pos;
                            }

                            // Bug 1 (System+tools boundary snapshot): Cache the exact SWA ring at `sys_snap_pos`
                            // so future new conversations sharing the same system prompt & tools hit ~95%+ cache!
                            if !is_last
                                && job.sys_snap_pos >= 256
                                && job.prefill_pos == job.sys_snap_pos
                                && !pool.has_exact_swa_snapshot(&job.all_tokens, &job.media_spans, job.abl_on)
                            {
                                cache_state(&job, job.all_tokens.len(), None, &mut engine, &mut pool);
                                if fast {
                                    pool.protect_prefix(&job.all_tokens, &job.media_spans, job.abl_on);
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
                                    let score = match engine.abl.as_ref().unwrap().read_gate_score(&engine.stream) {
                                        Ok(score) => score,
                                        Err(e) => {
                                            fail_job(job, e.to_string(), &mut pool, &mut free_dflash_slots, &metrics_bg);
                                            continue;
                                        }
                                    };
                                    job.stats.abl_gate_score = Some(score);
                                    if score > 0.0 {
                                        // The next turn starts with this pass again, so keep what it read.
                                        cache_prompt_end(&mut job, &mut engine, &mut pool);
                                        // Never overwrite shared pages or reuse unprojected logits.
                                        release_job(&mut job, &mut pool, &mut free_dflash_slots);
                                        enqueue_by_priority(&mut pending, PreparedJob {
                                            id: job.id, req: job.req, prompt_tokens: job.prompt_tokens,
                                            sys_snap_pos: job.sys_snap_pos, vision_map: job.vision_map,
                                            media_spans: job.media_spans, skip_prewarm: true, blocked_at: None,
                                            replay_gate: Some((score, job.stats.prefill_ms)),
                                        });
                                        continue;
                                    }
                                }
                                job.decode_start = Some(Instant::now());
                                match engine.sample_from_prefill_logits(
                                    &job.req.params,
                                    &mut job.rng_state,
                                    &job.token_counts,
                                    Some(&job.guards),
                                    job.req.logit_bias.as_ref(),
                                ) {
                                    Ok((tok, lp)) => {
                                        let done = push_and_check_finish(&mut job, tok, lp, &engine.tokenizer);
                                        if done || job.req.params.max_tokens <= 1 {
                                            finalize_active_job(job, &mut engine, &mut pool, &mut free_dflash_slots, &metrics_bg);
                                        } else {
                                            job.next_tok = tok;
                                            // Bug 1 (Prompt-end snapshot): cache the ring as it is before the reply
                                            // overwrites it. The client already has its first token.
                                            let new = job.prompt_tokens.len() - job.stats.cached_tokens;
                                            job.prompt_end_due = true;
                                            if new >= CACHE_PROMPT_AT_ONCE {
                                                cache_prompt_end(&mut job, &mut engine, &mut pool);
                                            }
                                            active_decode.push(job);
                                        }
                                    }
                                    Err(e) => {
                                        fail_job(job, e.to_string(), &mut pool, &mut free_dflash_slots, &metrics_bg);
                                    }
                                }
                            } else {
                                // Let the chunk almost finish, so that a request arriving now is behind this one
                                // and not behind a queue of them.
                                let _ = engine.wait_prefill_tail();
                                let fast_running = fast || active_prefill.iter().chain(&active_decode).any(|j| j.req.priority > 0);
                                drain_cmds(&mut inbox, fast_running, &mut cmd_rx, &mut engine, &mut pending, &mut next_job_id, &mut shutdown_ack);
                                let others = Others {
                                    running: !active_decode.is_empty() || !active_prefill.is_empty(),
                                    paused: !paused.is_empty(),
                                    prewarm: prewarm.is_some(),
                                    queued: pending.front().map(|j| j.req.priority),
                                };
                                let stopped = shutdown_ack.is_some() || job.req.cancel.load(Ordering::Relaxed);
                                let next = next_chunk(others, is_short, stopped);
                                if next != NextChunk::LetOthers {
                                    active_prefill.push_front(job);
                                    if next == NextChunk::Alone {
                                        prefill_toks_this_tick = 0; // nobody else to take turns with
                                    }
                                    continue;
                                }
                                let _ = engine.stream.sync();
                                if let Some(t_b) = job.prefill_burst_start.take() {
                                    job.stats.prefill_ms += t_b.elapsed().as_secs_f64() * 1000.0;
                                }
                                active_prefill.push_back(job);
                                break;
                            }
                        }
                        Err(e) => {
                            fail_job(job, e.to_string(), &mut pool, &mut free_dflash_slots, &metrics_bg);
                        }
                    }

                    // Check if any high-priority job arrived while draining short prefills
                    let fast_running = active_prefill.iter().chain(&active_decode).any(|j| j.req.priority > 0);
                    drain_cmds(&mut inbox, fast_running, &mut cmd_rx, &mut engine, &mut pending, &mut next_job_id, &mut shutdown_ack);
                    if shutdown_ack.is_some() || pending.front().is_some_and(|j| j.req.priority > 0) {
                        break;
                    }
                }

                // 6. Decode Step:
                //    - 6a. Solo Unified Paged DFlash 2 (`B == 1`, offer <= 15)
                //    - 6b. Batched DFlash 2 (`B ∈ 2..=8`, offer = `draft_depth`, ONE M=16 CUDA Graph verify pass!)
                //    - 6c. Bucketed Batched Decode CUDA Graphs (`B ∈ 9..=16`, or when prefills/pending active)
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

                    // Reserve pages for the most rows a step can write (16), so that no path below can run out.
                    // If running requests hold every page, pause one of them instead of failing it.
                    let mut i = 0;
                    while i < active_decode.len() {
                        let target = (active_decode[i].seq_len + 16).min(cfg.max_ctx);
                        let need_p = target.div_ceil(PAGE_SIZE).saturating_sub(active_decode[i].block_table.len());
                        if need_p == 0 {
                            i += 1;
                            continue;
                        }
                        free_vram_pages_from_paused(
                            &mut paused,
                            need_p,
                            &engine,
                            &mut pool,
                            cfg.paused_ddr4_budget_bytes,
                            &paused_dir,
                        );
                        let Err(e) = pool.ensure_pages(&mut active_decode[i].block_table, target) else {
                            i += 1;
                            continue;
                        };
                        let others = active_decode.len() > 1 || !active_prefill.is_empty() || prewarm.is_some();
                        let victim = page_victim(active_decode.iter().map(|j| (j.req.priority, j.id)));
                        let job = active_decode.remove(victim);
                        if !others {
                            fail_job(job, e.to_string(), &mut pool, &mut free_dflash_slots, &metrics_bg);
                            break;
                        }
                        match pause_job(
                            job, true, true, &mut engine, &mut pool, &mut free_dflash_slots, &mut paused,
                        ) {
                            Ok(()) => {
                                total_pauses += 1;
                                enforce_paused_ddr4_budget(&mut paused, cfg.paused_ddr4_budget_bytes, &paused_dir);
                            }
                            Err(job) => {
                                fail_job(*job, e.to_string(), &mut pool, &mut free_dflash_slots, &metrics_bg);
                            }
                        }
                        i = 0;
                    }
                    if active_decode.is_empty() {
                        continue;
                    }
                    if hold && active_decode.iter().any(|j| j.req.priority > 0) {
                        // A short answer alone gets all 16 rows of a step, and the drafter even if nine or
                        // more replies are running.
                        let (now, later) = active_decode.drain(..).partition(|j: &ActiveJob| j.req.priority > 0);
                        active_decode = now;
                        held_decode = later;
                    }
                    for job in &mut active_decode {
                        if job.prompt_end_due && prompt_end_expires(job.prompt_tokens.len(), job.seq_len, 16, pool.ring_slack) {
                            cache_prompt_end(job, &mut engine, &mut pool);
                        }
                    }

                    // Opt 5.1: Keep speculative decoding active even while another prompt is chunk-prefilling
                    // in `active_prefill` (gives ~3-4x faster concurrent streaming during 20K-100K prefills!).
                    let without_ring = |fast: bool| {
                        active_decode.iter().filter(|j| j.dflash_slot.is_none() && (j.req.priority > 0) == fast).count()
                    };
                    let (fast_need, need) = (without_ring(true), without_ring(false));
                    let dflash_eligible = !active_decode.is_empty()
                        && active_decode.len() <= MAX_DFLASH_SLOTS
                        && need <= free_rings(&free_dflash_slots, false)
                        && need + fast_need <= free_rings(&free_dflash_slots, true)
                        && engine.opts.use_dflash
                        && engine.dflash.is_some();

                    if dflash_eligible {
                        // Ensure every active job (B <= 8) owns a dedicated DFlash 2 drafter slot
                        // Ordinary replies choose first, because the fast lane can use the reserved ring too.
                        let mut order: Vec<&mut ActiveJob> = active_decode.iter_mut().collect();
                        order.sort_by_key(|j| j.req.priority);
                        for job in order {
                            if job.dflash_slot.is_none() {
                                if let Some(ds) = take_ring(&mut free_dflash_slots, job.req.priority > 0) {
                                    job.dflash_slot = Some(ds);
                                    job.dflash_synced = false;
                                    job.taps = (0, 0);
                                }
                            }
                        }
                        // If any active job isn't DFlash-synced yet (e.g. just resumed from pause or dropped from B > 8),
                        // run a 1-token tap-recording sync step for each unsynced job so next tick hits full DFlash 2!
                        let unsynced_idx = active_decode
                            .iter()
                            .position(|j| {
                                j.dflash_slot.is_some()
                                    && !j.dflash_synced
                                    && !(cfg.adaptive_spec && j.spec_cooldown > 0)
                            });
                        if let Some(u_idx) = unsynced_idx {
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
                                        Some(&active_decode[u_idx].guards),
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
                                            job.taps = (pos, pos + 1);
                                            if push_and_check_finish(job, new_tok, new_lp, &engine.tokenizer) {
                                                let job = active_decode.swap_remove(u_idx);
                                                finalize_active_job(job, &mut engine, &mut pool, &mut free_dflash_slots, &metrics_bg);
                                            } else {
                                                job.next_tok = new_tok;
                                            }
                                        }
                                        Err(e) => {
                                            let job = active_decode.swap_remove(u_idx);
                                            fail_job(job, e.to_string(), &mut pool, &mut free_dflash_slots, &metrics_bg);
                                        }
                                    }
                                }
                                Err(e) => {
                                    let job = active_decode.swap_remove(u_idx);
                                    fail_job(job, e.to_string(), &mut pool, &mut free_dflash_slots, &metrics_bg);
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

                    // 6b. Batched DFlash 2 Fast Path (`B ∈ 2..=8`, ONE captured M=16 CUDA Graph verify pass!)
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
                            Some(&active_decode[0].guards),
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
                                    job.taps.1 = job.seq_len;
                                job.stats.dflash_steps += 1;
                                job.stats.dflash_drafted += outcome.drafted;
                                job.stats.dflash_verified += outcome.accepted;
                                job.stats.dflash_draft_ms += outcome.draft_ms;
                                job.stats.dflash_verify_ms += outcome.verify_ms;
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
                                for (d, (tok, lp)) in outcome.emitted_tokens.into_iter().zip(outcome.emitted_logprobs).enumerate() {
                                    if d < outcome.accepted {
                                        job.stats.dflash_accepted += 1;
                                        job.stats.dflash_depth_accepts[d] += 1;
                                    }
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
                                let job = active_decode.remove(0);
                                fail_job(job, e.to_string(), &mut pool, &mut free_dflash_slots, &metrics_bg);
                            }
                        }
                    } else if can_batched_dflash {
                        // Batched DFlash 2 (`B ∈ 2..=8`, Perf #1 Dynamic 16-Row Joint Frontier!):
                        // Sequences in `spec_cooldown` or near-EOS get offer=0 (root only) and donate
                        // all their remaining rows in the 16-row target batch to active peers!
                        let b = active_decode.len();
                        let per_seq_cap = draft_depth(b);
                        let mut max_offers = Vec::with_capacity(b);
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
                            pool.invalidate_live_gpu_slot(active_decode[idx].swa_slot);
                            max_offers.push(offer);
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
                            let gd_refs: Vec<Option<&SamplingGuards>> = active_decode.iter().map(|j| Some(&j.guards)).collect();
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
                                    job.taps.1 = job.seq_len;
                                    job.stats.dflash_steps += 1;
                                    job.stats.dflash_drafted += outcome.drafted;
                                    job.stats.dflash_verified += outcome.accepted;
                                    job.stats.dflash_draft_ms += outcome.draft_ms;
                                    job.stats.dflash_verify_ms += outcome.verify_ms;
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
                                    for (d, (tok, lp)) in outcome.emitted_tokens.into_iter().zip(outcome.emitted_logprobs).enumerate() {
                                        if d < outcome.accepted {
                                            job.stats.dflash_accepted += 1;
                                            job.stats.dflash_depth_accepts[d] += 1;
                                        }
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
                                for job in active_decode.drain(..) {
                                    fail_job(job, msg.clone(), &mut pool, &mut free_dflash_slots, &metrics_bg);
                                }
                            }
                        }
                    } else if !active_decode.is_empty() {
                        // 6c. Bucketed Batched Decode CUDA Graphs (`1 <= B <= 16`)!
                        for job in &active_decode {
                            pool.invalidate_live_gpu_slot(job.swa_slot);
                        }
                        // Bug 3 fix: Feed DFlash 2 residual taps for every job that ALREADY holds a synced
                        // drafter slot so normal steps (B > 8 or cooldown) NEVER wipe its 2,048-token context!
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
                                let gd_refs: Vec<Option<&SamplingGuards>> = grp.iter().map(|&i| Some(&active_decode[i].guards)).collect();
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
                                        if df_tap_slots[gi] >= 0 {
                                            active_decode[idx].taps.1 = active_decode[idx].seq_len;
                                        }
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
                                let job = active_decode.remove(idx);
                                if let Some(msg) = err_opt {
                                    fail_job(job, msg, &mut pool, &mut free_dflash_slots, &metrics_bg);
                                } else {
                                    finalize_active_job(job, &mut engine, &mut pool, &mut free_dflash_slots, &metrics_bg);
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
                    .save_paged_radix_to_dir(&pool, snap_dir, 8, crate::SHUTDOWN_SAVE - Duration::from_secs(3), &engine.stream)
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
pub(crate) use tests::write_reply;

#[cfg(test)]
mod tests {
    use super::*;
    use glimmer_core::tokenizer::GlimmerTokenizer;

    #[test]
    fn multitoken_utf8_emoji_preserves_all_four_logprobs() {
        // 4 single-byte tokens spelling 🚀 (F0 9F 9A 80)
        let tok = GlimmerTokenizer::from_test_vocab(&[&[0xF0], &[0x9F], &[0x9A], &[0x80]]);
        let mut parser = GlimmerStreamParser::with_options(true, Vec::new(), None);
        let mut logprobs = ContentLogprobs::default();
        let mut emitted_deltas: Vec<(String, Vec<TokenLogprob>)> = Vec::new();

        for (tid, byte) in [0xF0u8, 0x9F, 0x9A, 0x80].into_iter().enumerate() {
            assert!(parser.is_in_content_channel());
            let deltas = parser.push_token_id(tid as u32, &tok);
            logprobs.add(
                TokenLogprob {
                    token: format!("b{tid}"),
                    logprob: -(tid as f32) - 0.1,
                    bytes: vec![byte],
                    top_logprobs: Vec::new(),
                },
                &parser,
            );
            for d in deltas {
                let lps = logprobs.for_delta(&d);
                if let StreamDelta::Content(s) = d {
                    emitted_deltas.push((s, lps));
                }
            }
        }
        assert_eq!(emitted_deltas.len(), 1);
        assert_eq!(emitted_deltas[0].0, "🚀");
        assert_eq!(emitted_deltas[0].1.len(), 4, "SSE delta must include all 4 byte-level logprobs");
        assert_eq!(logprobs.all.len(), 4, "Finished logprobs must include all 4 byte-level logprobs");
        assert!(logprobs.waiting.is_empty());
    }

    fn test_request(tools: Option<serde_json::Value>) -> (JobRequest, mpsc::UnboundedReceiver<JobEvent>) {
        let (event_tx, events) = mpsc::unbounded_channel();
        let req = JobRequest {
            slot_id: "t".into(),
            priority: 0,
            messages: Vec::new(),
            tools: tools.map(|t| t.as_array().unwrap().clone()),
            effort: "low".into(),
            rf_instruction: None,
            forced_tool_name: None,
            forced_tool_prefix: None,
            require_tool_call: false,
            single_tool_call: false,
            params: SampleParams::default(),
            logit_bias: None,
            json_schema: None,
            stop_sequences: Vec::new(),
            started_in_user: false,
            pre_encoded_chunks: Vec::new(),
            preprocessed_media: Vec::new(),
            pre_tokenized: None,
            cancel: Arc::default(),
            event_tx,
        };
        (req, events)
    }

    #[test]
    fn a_container_limit_counts_when_it_is_lower() {
        let info = Some("MemTotal: 131072 kB\nMemAvailable:   65536 kB\n");
        let mb = 1024 * 1024;
        assert_eq!(free_memory(info, None, None, None), Some(64 * mb));
        assert_eq!(free_memory(info, Some("max\n"), Some("5\n"), None), Some(64 * mb));
        assert_eq!(free_memory(info, Some("33554432\n"), Some("8388608\n"), None), Some(24 * mb));
        let stat = Some("anon 1048576\nfile 7340032\ninactive_file 4194304\nactive_file 2097152\n");
        assert_eq!(free_memory(info, Some("33554432\n"), Some("8388608\n"), stat), Some(30 * mb));
        assert_eq!(free_memory(info, Some("8388608"), Some("33554432"), None), Some(0));
        assert_eq!(free_memory(None, Some("33554432"), Some("0"), None), None);
    }

    #[test]
    fn a_long_prompt_lets_paused_jobs_and_shared_prefixes_have_their_turn() {
        let nobody = Others::default();
        for is_short in [false, true] {
            assert_eq!(next_chunk(nobody, is_short, false), NextChunk::Alone);
            assert_eq!(next_chunk(Others { queued: Some(0), ..nobody }, is_short, false), NextChunk::LetOthers);
        }
        for busy in [
            Others { paused: true, ..nobody },
            Others { prewarm: true, ..nobody },
            Others { running: true, ..nobody },
            Others { paused: true, prewarm: true, running: true, queued: None },
        ] {
            for queued in [None, Some(0), Some(1)] {
                let others = Others { queued, ..busy };
                assert_eq!(next_chunk(others, false, false), NextChunk::LetOthers, "{others:?}");
                // The rest of a short prompt goes first, except before a voice command.
                let expected = if queued == Some(1) { NextChunk::LetOthers } else { NextChunk::Same };
                assert_eq!(next_chunk(others, true, false), expected, "{others:?}");
            }
        }
    }

    #[test]
    fn a_prompt_given_up_between_two_chunks_is_not_read_on() {
        let mut pool = PagedKvPool::new(64 * 64, 3);
        let mut rings = VecDeque::from([7]);
        let pages = pool.free_page_count();
        let mut reading = VecDeque::new();
        for id in 0..3 {
            let (req, _events) = test_request(None);
            let mut job = ActiveJob { id, prompt_tokens: vec![1; 640], swa_slot: pool.alloc_swa_slot().unwrap(), ..test_job(req) };
            pool.ensure_pages(&mut job.block_table, 640).unwrap();
            reading.push_back(job);
        }
        reading[0].dflash_slot = rings.pop_front();
        assert_eq!(pool.free_page_count(), pages - 30);
        // One round after another, as in the scheduler. The first client leaves while its second chunk is computed.
        let mut read = Vec::new();
        while let Some((mut job, given_up)) = next_prompt(&mut reading, false) {
            if given_up {
                release_job(&mut job, &mut pool, &mut rings);
                continue;
            }
            job.prefill_pos += 128;
            read.push(job.id);
            if job.id == 0 && job.prefill_pos == 256 { job.req.cancel.store(true, Ordering::Relaxed); }
            let stopped = job.req.cancel.load(Ordering::Relaxed);
            let others = Others { running: !reading.is_empty(), ..Default::default() };
            if stopped { assert_eq!(next_chunk(others, true, stopped), NextChunk::LetOthers); }
            if job.prefill_pos < 640 { reading.push_back(job) } else { release_job(&mut job, &mut pool, &mut rings) }
        }
        assert_eq!([0, 1, 2].map(|id| read.iter().filter(|&&r| r == id).count()), [2, 5, 5], "{read:?}");
        assert_eq!((pool.free_page_count(), rings), (pages, VecDeque::from([7])), "everything it held is free again");
        for _ in 0..3 { pool.alloc_swa_slot().unwrap(); }

        // Even alone, and even the rest of a short prompt, is not read on. The fast lane's own prompts go first.
        for is_short in [false, true] { assert_eq!(next_chunk(Others::default(), is_short, true), NextChunk::LetOthers); }
        for (id, priority) in [(1, 0), (2, 1)] {
            let (mut req, _events) = test_request(None);
            req.priority = priority;
            reading.push_back(ActiveJob { id, ..test_job(req) });
        }
        assert_eq!(next_prompt(&mut reading, true).map(|(j, _)| j.id), Some(2));
        assert!(next_prompt(&mut reading, true).is_none() && reading.len() == 1);
    }

    #[test]
    fn paused_jobs_resume_by_priority_and_then_in_order() {
        let mut paused = VecDeque::new();
        for (id, priority) in [(1, 0), (2, 1), (3, 0), (4, 2), (5, 1), (6, 0)] {
            let (mut req, _events) = test_request(None);
            req.priority = priority;
            let job = ActiveJob { id, ..test_job(req) };
            enqueue_paused(&mut paused, PausedJob {
                job, was_decoding: true, swa_offload: OffloadedBuf::default(), global_offload: None, paused_at: Instant::now(),
            });
        }
        // Their memory is given up from the back of this list.
        assert_eq!(paused.iter().map(|p| p.job.id).collect::<Vec<_>>(), [4, 2, 5, 1, 3, 6]);

        assert!(paused_goes_first(None, Some(0)) && !paused_goes_first(None, None) && !paused_goes_first(Some(0), None));
        assert!(paused_goes_first(Some(0), Some(0)) && paused_goes_first(Some(0), Some(1)) && !paused_goes_first(Some(1), Some(0)));
    }

    fn test_job(req: JobRequest) -> ActiveJob {
        let guards = build_sampling_guards(&req);
        ActiveJob {
            id: 1,
            parser: build_parser(&req, &guards),
            guards,
            req,
            prompt_tokens: Vec::new(),
            sys_snap_pos: 0,
            all_tokens: Vec::new(),
            vision_map: Default::default(),
            media_spans: Vec::new(),
            swa_slot: 0,
            block_table: Vec::new(),
            prefill_pos: 0,
            seq_len: 0,
            swa_earliest_valid: 0,
            next_tok: 0,
            generated_count: 0,
            token_counts: HashMap::new(),
            rng_state: 1,
            stats: GenerationStats::default(),
            prefill_burst_start: None,
            decode_start: None,
            abl_on: false,
            dflash_slot: None,
            dflash_synced: false,
            taps: (0, 0),
            prompt_end_due: false,
            ended: false,
            failure: None,
            spec_ema_tok_per_step: 0.0,
            spec_steps_seen: 0,
            spec_cooldown: 0,
            logprobs: ContentLogprobs::default(),
        }
    }

    /// Write a reply the way the model would, from the sampler's rules to the result for the client. Each
    /// token is given as its text, and has to be legal. Returns whether the last one ended the reply or
    /// used up `max_tokens`. If not, the reply stops there, as it does at the context limit.
    pub(crate) fn write_reply(req: JobRequest, reply: &[&str]) -> bool {
        use glimmer_core::tokenizer::{EOM_ID, MESSAGE_ID, START_ID};
        let control = |t: &str| match t {
            "<|start|>" => Some(START_ID),
            "<|message|>" => Some(MESSAGE_ID),
            "<|eom|>" => Some(EOM_ID),
            "<|eot|>" => Some(EOT_ID),
            _ => None,
        };
        let vocab: Vec<&[u8]> = reply.iter().map(|t| t.as_bytes()).collect();
        let tok = GlimmerTokenizer::from_test_vocab(&vocab);
        let mut job = test_job(req);
        let mut done = false;
        for (i, t) in reply.iter().enumerate() {
            assert!(!done, "the reply was over before {t:?}");
            let id = control(t).unwrap_or(i as u32);
            assert!(job.guards.allows_token(id, &tok), "{t:?} is not legal here");
            let lp = test_logprob(&job, id, &tok);
            done = push_and_check_finish(&mut job, id, lp, &tok);
        }
        send_result(&mut job, &RwLock::new(MetricsSnapshot::default()));
        done
    }

    fn test_logprob(job: &ActiveJob, id: u32, tok: &GlimmerTokenizer) -> Option<TokenLogprob> {
        job.req.params.want_logprobs.then(|| TokenLogprob {
            token: tok.decode_token(id),
            bytes: tok.token_bytes(id).unwrap_or_default().to_vec(),
            logprob: -(id as f32),
            top_logprobs: Vec::new(),
        })
    }

    /// What the client receives: the deltas as they were streamed, and the result or the error.
    struct Received {
        content: String,
        delta_logprobs: Vec<TokenLogprob>,
        /// `(name, arguments)` put together from the deltas.
        calls: Vec<(String, String)>,
        end: std::result::Result<(ParsedGlimmerReply, &'static str, Option<Vec<TokenLogprob>>), String>,
    }

    /// Run `reply` through everything between the sampler and the client. With `sampler_errs`, the guard
    /// is told nothing, as if the sampler had let a forbidden token through.
    fn deliver(
        (req, mut events): (JobRequest, mpsc::UnboundedReceiver<JobEvent>),
        tok: &GlimmerTokenizer,
        reply: &[u32],
        sampler_errs: bool,
    ) -> Received {
        let mut job = test_job(req);
        if sampler_errs {
            job.guards = SamplingGuards::default();
        }
        for &id in reply {
            let lp = test_logprob(&job, id, tok);
            if push_and_check_finish(&mut job, id, lp, tok) {
                break;
            }
        }
        assert_eq!(job.generated_count, reply.len(), "every token was needed");
        send_result(&mut job, &RwLock::new(MetricsSnapshot::default()));
        let mut got = Received {
            content: String::new(), delta_logprobs: Vec::new(), calls: Vec::new(), end: Err("no result".into()),
        };
        while let Ok(event) = events.try_recv() {
            match event {
                JobEvent::Delta { delta, logprobs } => {
                    got.delta_logprobs.extend(logprobs);
                    match delta {
                        StreamDelta::Content(s) => got.content += &s,
                        StreamDelta::Reasoning(_) => {}
                        StreamDelta::ToolCall { index, name, arguments, .. } => {
                            if let Some(name) = name {
                                got.calls.push((name, String::new()));
                            }
                            got.calls[index].1 += &arguments;
                        }
                    }
                }
                JobEvent::Finished { parsed, finish_reason, logprobs, .. } => {
                    assert_eq!(parsed.content, got.content, "the stream and the result must agree");
                    let whole: Vec<_> =
                        parsed.tool_calls.iter().map(|c| (c.function.name.clone(), c.function.arguments.clone())).collect();
                    assert_eq!(whole, got.calls, "the stream and the result must agree");
                    got.end = Ok((parsed, finish_reason, logprobs));
                }
                JobEvent::Error(e) => got.end = Err(e),
            }
        }
        got
    }

    #[test]
    fn a_call_to_an_undeclared_tool_never_reaches_the_client() {
        use glimmer_core::tokenizer::{EOM_ID, MESSAGE_ID, START_ID};
        let tok = GlimmerTokenizer::from_test_vocab(&[
            b" to=forecast", b" to=unknown", b" to=user", b"{}", b"sunny", b"<atem:invoke name=\"forecast\">",
            b"<atem:invoke name=\"unknown\">", b"<atem:parameter name=\"n\">4</atem:parameter>", b"</atem:invoke>",
            b"assistant", b" to=un", b"known",
        ]);
        let (forecast, unknown, user, empty, words, open, open_other, param, close, assistant, un, known) =
            (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11);
        let tools = |names: &[&str]| {
            let schema = serde_json::json!({"type": "object", "properties": {"n": {"type": "string"}}});
            Some(names.iter().map(|n| serde_json::json!({"function": {"name": n, "parameters": schema}})).collect())
        };
        let call = [forecast, MESSAGE_ID, open, param, close];
        let then = |rest: &[u32]| [&call[..], &[EOM_ID, START_ID, assistant], rest].concat();

        for (declared, reply) in [
            (tools(&["forecast"]), vec![unknown, MESSAGE_ID]),
            (tools(&["forecast"]), vec![un, known, MESSAGE_ID]),
            (tools(&["forecast"]), vec![forecast, MESSAGE_ID, open_other]),
            (tools(&["forecast"]), then(&[unknown, MESSAGE_ID])),
            (tools(&[]), vec![forecast, MESSAGE_ID]),
            (None, vec![forecast, MESSAGE_ID]),
        ] {
            let first_call_is_fine = reply.len() > call.len();
            // Even if the sampler failed to keep the model from it.
            let got = deliver(test_request(declared.clone()), &tok, &reply, true);
            let why = got.end.expect_err("a refused call is an error, not a result");
            assert!(why.contains("does not allow"), "{why}");
            let expected = if first_call_is_fine { vec![("forecast".to_string(), r#"{"n":"4"}"#.to_string())] } else { vec![] };
            assert_eq!(got.calls, expected, "nothing of the refused call may be sent");
            // And the sampler does: the last token of the reply is not legal.
            let guards = build_sampling_guards(&test_request(declared).0);
            let mut guards = guards;
            let illegal = reply.iter().position(|&id| {
                let ok = guards.allows_token(id, &tok);
                guards.commit_token(id, &tok);
                !ok
            });
            assert!(illegal.is_some(), "{reply:?}");
        }

        for sampler_errs in [false, true] {
            let got = deliver(test_request(tools(&["forecast"])), &tok, &[&call[..], &[EOT_ID]].concat(), sampler_errs);
            let (_, reason, _) = got.end.unwrap();
            assert_eq!((got.calls, reason), (vec![("forecast".into(), r#"{"n":"4"}"#.into())], "tool_calls"));
            let got = deliver(test_request(tools(&["forecast"])), &tok, &then(&[user, MESSAGE_ID, words, EOT_ID]), sampler_errs);
            assert_eq!((got.calls.len(), got.content.as_str()), (1, "sunny"));
            let got = deliver(test_request(None), &tok, &[user, MESSAGE_ID, words, EOT_ID], sampler_errs);
            assert_eq!((got.content.as_str(), got.end.unwrap().1), ("sunny", "stop"));
        }
        // A second call, with tags and without. If only one is allowed, nothing of the second may be sent.
        for second in [&[forecast, MESSAGE_ID, open, param, close][..], &[forecast, MESSAGE_ID, empty]] {
            for (single, sampler_errs) in [(false, false), (false, true), (true, true)] {
                if !single && !sampler_errs && second.len() == 3 {
                    continue; // the guard insists on tags
                }
                let (mut req, events) = test_request(tools(&["forecast"]));
                req.single_tool_call = single;
                let reply = then(if single { &second[..2] } else { second });
                let got = deliver((req, events), &tok, &[&reply[..], if single { &[] } else { &[EOT_ID] }].concat(), sampler_errs);
                assert_eq!(got.calls.len(), if single { 1 } else { 2 });
                assert_eq!(got.end.is_err(), single);
            }
        }
        for single in [false, true] {
            let mut req = test_request(tools(&["forecast"])).0;
            req.single_tool_call = single;
            let mut guards = build_sampling_guards(&req);
            call.iter().for_each(|&id| guards.commit_token(id, &tok));
            assert_eq!(guards.allows_token(EOM_ID, &tok), !single, "the sampler must not go on either");
            assert!(guards.allows_token(EOT_ID, &tok));
        }
        // Bodies without tags: plain JSON and nothing at all are calls, if the tool was declared.
        for body in [&[forecast, MESSAGE_ID, empty, EOT_ID][..], &[forecast, MESSAGE_ID, EOT_ID]] {
            let got = deliver(test_request(tools(&["forecast"])), &tok, body, true);
            assert_eq!(got.calls, [("forecast".to_string(), "{}".to_string())]);
        }
        // Cut off inside a call: visible in the stream, but marked.
        let got = deliver(test_request(tools(&["forecast"])), &tok, &call[..4], false);
        let (parsed, reason, _) = got.end.unwrap();
        assert!(parsed.truncated_tool_call && reason == "length");
    }

    #[test]
    fn a_forced_or_required_call_starts_the_parser_and_the_guard_alike() {
        use glimmer_core::tokenizer::{EOM_ID, MESSAGE_ID, START_ID};
        let tok = GlimmerTokenizer::from_test_vocab(&[b"</atem:invoke>", b"assistant", b" to=b", b" to=user", b"ok", b" to=a"]);
        let tools = serde_json::json!([{"function": {"name": "a"}}, {"function": {"name": "b"}}]);
        let forced = || {
            let (mut req, events) = test_request(Some(tools.clone()));
            req.forced_tool_name = Some("a".into());
            req.forced_tool_prefix =
                Some(" to=a<|message|><atem:function_calls>\n<atem:invoke name=\"a\">\n".into());
            (req, events)
        };
        let got = deliver(forced(), &tok, &[0, EOT_ID], false);
        assert_eq!(got.calls, [("a".to_string(), "{}".to_string())]);
        assert_eq!(got.end.unwrap().1, "tool_calls");
        // Another declared tool is no substitute for the one that was named.
        let got = deliver(forced(), &tok, &[0, EOM_ID, START_ID, 1, 2, MESSAGE_ID], true);
        assert!(got.end.is_err() && got.calls.len() == 1);

        // A tool that isn't among the declared ones can't be forced either. Without a matcher for it, the
        // reply would pass for an ordinary answer.
        for (name, declared) in [("user", serde_json::json!([{"function": {"name": "user"}}])), ("c", tools.clone())] {
            let (mut req, events) = test_request(Some(declared));
            req.forced_tool_prefix = Some(format!(" to={name}<|message|>"));
            assert!(deliver((req, events), &tok, &[4], false).end.is_err(), "{name}");
        }
        let (mut req, events) = test_request(None);
        req.require_tool_call = true;
        assert!(deliver((req, events), &tok, &[4], false).end.is_err());

        let (mut req, events) = test_request(Some(tools));
        req.require_tool_call = true;
        let got = deliver((req, events), &tok, &[3, MESSAGE_ID], false);
        assert!(got.end.is_err(), "an answer in place of the required call");
        let (mut req, _events) = test_request(Some(serde_json::json!([{"function": {"name": "a"}}])));
        req.require_tool_call = true;
        let guards = build_sampling_guards(&req);
        assert!(!guards.allows_token(3, &tok) && !guards.allows_token(EOT_ID, &tok) && guards.allows_token(5, &tok));
    }

    #[test]
    fn the_race_position_counts_on_from_where_it_started() {
        let tok = GlimmerTokenizer::from_test_vocab(&[b" to=user", b"a"]);
        for first in [None, Some(0), Some(4)] {
            let (mut req, _events) = test_request(None);
            req.params.ze_position = first;
            let mut job = test_job(req);
            for (n, id) in [0, glimmer_core::tokenizer::MESSAGE_ID, 1, 1].into_iter().enumerate() {
                assert_eq!(job.req.params.ze_position, first.map(|f| f + n));
                push_and_check_finish(&mut job, id, None, &tok);
            }
        }
    }

    #[test]
    fn logprobs_cover_exactly_the_visible_text() {
        use glimmer_core::tokenizer::MESSAGE_ID;
        // Each reply as its tokens, the stop sequences, the visible text, and how many tokens keep an entry.
        let rocket = "🚀".as_bytes();
        let cases: &[(&[&[u8]], &[&str], &str, usize)] = &[
            (&[b"Hi", b"!"], &["!"], "Hi", 1),                   // at a token boundary
            (&[b"Hi!"], &["!"], "Hi", 0),                        // inside a token
            (&[b"ab", b"cS", b"TO", b"Pd"], &["STOP"], "abc", 1), // across several tokens
            (&[b"ab", b"cS", b"TO", b"x", b"y"], &["STOP"], "abcSTOxy", 5), // a false alarm
            (&[b"a", b"ST", b"ST", b"OP"], &["STOP"], "aST", 2), // the alarm starts again
            (&[b"x", b"abc", b"d"], &["cd", "abcd"], "x", 1),    // overlapping stops
            (&[b"x", b"abc"], &["abc", "b"], "xa", 1),           // the inner one is complete first
            (&[b"x", b"ST"], &["STOP"], "xST", 2),               // the reply ends while text is held back
            (&[&rocket[..1], &rocket[1..3], &rocket[3..], b"!"], &[], "🚀!", 4),
            (&[&rocket[..1], &rocket[1..], b"S", b"!"], &["S!"], "🚀", 2),
            (&[b"a\xF0", b"\x9F\x9A", b"\x80b"], &["b"], "a🚀", 2),
            (&[b"a\xFF", b"b", b"cS", b"T"], &["ST"], "a\u{FFFD}bc", 2), // bytes that are not UTF-8
            (&[b"ab", &rocket[..2]], &[], "ab\u{FFFD}", 2),       // cut off inside a character
            (&[b"plain", b" text"], &[], "plain text", 2),
        ];
        for &(tokens, stops, visible, entries) in cases {
            let mut vocab = tokens.to_vec();
            vocab.push(b" to=user");
            let tok = GlimmerTokenizer::from_test_vocab(&vocab);
            let (mut req, events) = test_request(None);
            req.stop_sequences = stops.iter().map(|s| s.to_string()).collect();
            req.params.want_logprobs = true;
            let header = [tokens.len() as u32, MESSAGE_ID];
            let reply: Vec<u32> = header.into_iter().chain(0..tokens.len() as u32).collect();
            let got = deliver((req, events), &tok, &reply, false);
            let (parsed, _, all) = got.end.unwrap();
            assert_eq!(parsed.content, visible);
            let bytes = |lps: &[TokenLogprob]| lps.iter().map(|lp| lp.bytes.clone()).collect::<Vec<_>>();
            let want: Vec<Vec<u8>> = tokens[..entries].iter().map(|t| t.to_vec()).collect();
            assert_eq!(bytes(&all.unwrap()), want, "{visible:?}");
            assert_eq!(bytes(&got.delta_logprobs), want, "{visible:?}: the stream must carry the same entries");
        }
    }

    /// Random text, cut into tokens anywhere, also inside characters, with random stop sequences. The expected result
    /// goes through the text byte by byte, so it can't depend on how it was cut.
    #[test]
    fn stops_and_logprobs_do_not_depend_on_how_text_is_cut_into_tokens() {
        use glimmer_core::tokenizer::MESSAGE_ID;
        let mut state = 0xA07u64;
        let mut below = |n: usize| { state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1); (state >> 33) as usize % n };
        let letters = ["a", "b", "c", "é", "🚀"];
        let (mut stopped, mut cut, mut alarms, mut whole) = (0, 0, 0, 0);
        for _ in 0..6000 {
            let text: String = (0..1 + below(14)).map(|_| letters[below(5)]).collect();
            let stops: Vec<String> = (0..below(4)).map(|_| (0..1 + below(4)).map(|_| letters[below(5)]).collect()).collect();
            let (bytes, mut tokens, mut at) = (text.as_bytes(), Vec::new(), 0);
            while at < bytes.len() {
                let end = (at + 1 + below(5)).min(bytes.len());
                tokens.push((at, end));
                at = end;
            }
            // The first stop sequence that is complete ends the reply. If two end together, the longer one counts.
            let hit = (1..=bytes.len()).find_map(|end| {
                stops.iter().filter(|s| bytes[..end].ends_with(s.as_bytes())).map(|s| end - s.len()).min().map(|start| (start, end))
            });
            let visible = &text[..hit.map_or(text.len(), |h| h.0)];
            let needed: Vec<_> = tokens.iter().copied().take_while(|t| hit.is_none_or(|h| t.0 < h.1)).collect();
            let want: Vec<Vec<u8>> = needed.iter().filter(|t| t.1 <= visible.len()).map(|t| bytes[t.0..t.1].to_vec()).collect();

            let mut vocab: Vec<&[u8]> = needed.iter().map(|t| &bytes[t.0..t.1]).collect();
            vocab.push(b" to=user");
            let tok = GlimmerTokenizer::from_test_vocab(&vocab);
            let (mut req, events) = test_request(None);
            req.stop_sequences = stops.clone();
            req.params.want_logprobs = true;
            let n = needed.len() as u32;
            let got = deliver((req, events), &tok, &[n, MESSAGE_ID].into_iter().chain(0..n).collect::<Vec<_>>(), false);
            let (parsed, _, all) = got.end.unwrap();
            let what = format!("{text:?} as {tokens:?} with {stops:?}");
            assert_eq!(parsed.content, visible, "{what}");
            let sent = |lps: &[TokenLogprob]| lps.iter().map(|lp| lp.bytes.clone()).collect::<Vec<_>>();
            assert_eq!(sent(&all.unwrap()), want, "{what}");
            assert_eq!(sent(&got.delta_logprobs), want, "{what}: the stream must carry the same entries");
            let begun = stops.iter().any(|s| s.len() > 1 && s.char_indices().skip(1).any(|(i, _)| visible.contains(&s[..i])));
            match hit {
                Some(_) => { stopped += 1; cut += usize::from(want.concat().len() < visible.len()); }
                None => { alarms += usize::from(begun); whole += 1; }
            }
        }
        assert!(stopped > 1500 && cut > 500 && alarms > 300 && whole > 1500, "{stopped} {cut} {alarms} {whole}");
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

    #[test]
    fn ssrf_filter_sees_through_ipv6_forms_of_ipv4_addresses() {
        let forbidden = |ip: &str| is_forbidden_media_ip(ip.parse().unwrap());
        for ip in [
            "64:ff9b::127.0.0.1", "64:ff9b::a9fe:a9fe", "64:ff9b:1::1", "2002:7f00:1::", "2002:c0a8:101::1",
            "2001:0:4136:e378:8000:63bf:3fff:fdd2", "2001:db8::1", "::ffff:10.0.0.1", "::7f00:1", "192.0.0.8",
        ] {
            assert!(forbidden(ip), "{ip}");
        }
        for ip in ["64:ff9b::8.8.8.8", "2002:808:808::1", "2606:4700:4700::1111", "2001:4860:4860::8888", "1.1.1.1"] {
            assert!(!forbidden(ip), "{ip}");
        }
    }

    #[test]
    fn relative_redirects_follow_the_path_not_the_query() {
        let go = |current: &str, loc: &str| {
            let (.., origin) = parse_http_url_parts(current).unwrap();
            resolve_redirect_url(&origin, current, loc).unwrap()
        };
        assert_eq!(go("https://a.com", "x.png"), "https://a.com/x.png");
        assert_eq!(go("https://a.com?u=b/c", "x.png"), "https://a.com/x.png");
        assert_eq!(go("https://a.com/d/e.png?u=b/c#f/g", "x.png"), "https://a.com/d/x.png");
        assert_eq!(go("https://a.com/d/e.png", "?v=2"), "https://a.com/d/e.png?v=2");
        assert_eq!(go("https://a.com/d/e", "/x"), "https://a.com/x");
        assert_eq!(go("https://a.com/d/e", "//b.com/x"), "https://b.com/x");
        assert_eq!(go("https://a.com/d/e", "http://b.com/x"), "http://b.com/x");
    }

    #[test]
    fn curl_is_confined_to_the_checked_address() {
        let cmd = curl_fetch_command(
            "http://a.com/[1-5].png",
            Some("a.com:80:1.2.3.4"),
            std::path::Path::new("h"),
            std::path::Path::new("b"),
        );
        let args: Vec<_> = cmd.get_args().map(|a| a.to_str().unwrap()).collect();
        assert_eq!(args[0], "-q", "only honoured as the first option");
        assert!(args.contains(&"-g"));
        assert!(args.windows(2).any(|w| w == ["--noproxy", "*"]));
        assert!(args.windows(2).any(|w| w == ["--resolve", "a.com:80:1.2.3.4"]));
        assert!(args.windows(2).any(|w| w == ["--max-redirs", "0"]));
        assert_eq!(args[args.len() - 2..], ["--", "http://a.com/[1-5].png"]);
    }

    fn queued(id: u64, tokens: Vec<u32>, media_spans: Vec<MediaSpanIdentity>) -> PreparedJob {
        let (event_tx, _) = mpsc::unbounded_channel();
        PreparedJob {
            id,
            req: JobRequest {
                slot_id: String::new(),
                priority: 0,
                messages: Vec::new(),
                tools: None,
                effort: "off".into(),
                rf_instruction: None,
                forced_tool_name: None,
                forced_tool_prefix: None,
                require_tool_call: false,
                single_tool_call: false,
                params: SampleParams::default(),
                logit_bias: None,
                json_schema: None,
                stop_sequences: Vec::new(),
                started_in_user: true,
                pre_encoded_chunks: Vec::new(),
                preprocessed_media: Vec::new(),
                pre_tokenized: None,
                cancel: Arc::new(AtomicBool::new(false)),
                event_tx,
            },
            prompt_tokens: tokens,
            sys_snap_pos: 0,
            vision_map: VisionEmbeddingMap::new(),
            media_spans,
            skip_prewarm: false,
            replay_gate: None,
            blocked_at: None,
        }
    }

    fn prewarm_for(job: &PreparedJob, len: usize) -> Prewarm {
        Prewarm {
            tokens: job.prompt_tokens[..len].to_vec(),
            media_spans: spans_before(&job.media_spans, len),
            vision_map: VisionEmbeddingMap::new(),
            swa_slot: 0,
            block_table: Vec::new(),
            pos: 0,
            swa_earliest_valid: 0,
            abl_on: false,
            started: Instant::now(),
        }
    }

    #[test]
    fn shared_prefix_preserves_first_best_and_reserves_a_token() {
        let mut pending: VecDeque<_> = [512, 513, 513, 513].into_iter().enumerate()
            .map(|(i, len)| queued(i as u64, vec![1; len], vec![])).collect();
        assert_eq!(find_shared_prefix_candidate(&pending), Some((1, 512)));
        pending[1].skip_prewarm = true;
        assert_eq!(find_shared_prefix_candidate(&pending), Some((2, 512)));
        pending[2].prompt_tokens[511] = 2;
        assert_eq!(find_shared_prefix_candidate(&pending), Some((0, 448)));
        pending[0].prompt_tokens.truncate(256);
        pending[2].prompt_tokens[255] = 3;
        assert_eq!(find_shared_prefix_candidate(&pending), None);
    }

    #[test]
    fn pdf_cache_hit_precedes_parsing_and_rasterization() {
        let cfg = IngestConfig {
            pdf_flights: Default::default(), pdf_max_pages: 8, pdf_dpi: 96,
            video_max_frames: 0, video_fps: 1.0, video_scene_threshold: 0.0,
            video_patch_hw: 56, video_max_frame_tokens: 64, stt_url: String::new(),
            stt_api_key: None, stt_model: String::new(), stt_language: String::new(),
            allow_private_media_urls: false, tokenizer: Arc::new(GlimmerTokenizer::from_test_vocab(&[b"a"])),
        };
        let (tx, mut rx) = mpsc::unbounded_channel();
        let bytes = b"%PDF-invalid".to_vec();
        let key = (hash_bytes_128(&bytes), 8, 96);
        let worker = std::thread::spawn(move || {
            preprocess_pdf(bytes, &cfg, &Arc::new(AtomicBool::new(false)), &tx)
        });
        match rx.blocking_recv().unwrap() {
            SchedulerCmd::PdfLookup { key: requested, reply } => {
                assert_eq!(requested, key);
                assert!(reply.send(Some(vec![PdfPageContent::DigitalText { page: 1, text: "cached".into() }])).is_ok());
            }
            _ => panic!("expected lookup before page encoding"),
        }
        assert!(matches!(&worker.join().unwrap().unwrap()[..],
            [PdfPageContent::DigitalText { page: 1, text }] if text == "cached"));
        assert!(rx.blocking_recv().is_none());
    }

    #[test]
    fn a_prewarmed_prefix_matches_the_requests_it_was_made_for() {
        // An image from token 200 to 400, and a shared prefix that ends inside it, at 320.
        let span = MediaSpanIdentity { start_pos: 200, n_tokens: 200, identity: 7 };
        let tokens = |tail: u32| (0..321u32).chain([tail]).collect::<Vec<_>>();
        let mut pending: VecDeque<PreparedJob> =
            [queued(1, tokens(9001), vec![span]), queued(2, tokens(9002), vec![span])].into();
        let (idx, len) = find_shared_prefix_candidate(&pending).unwrap();
        assert_eq!(len, 320);
        let pw = prewarm_for(&pending[idx], len);
        assert_eq!(pw.media_spans, [span], "an image that crosses the boundary is part of the prefix");

        // The pool must find the saved entry again for the real request.
        let mut pool = PagedKvPool::new(64 * 64, 1);
        let mut bt = Vec::new();
        pool.ensure_pages(&mut bt, len).unwrap();
        let buf = glimmer_cuda_buf();
        pool.register_prefix_full(&pw.tokens, &bt, buf, None, None, 0, false, &pw.media_spans);
        let hit = pool.match_and_pin_prefix_ex(&pending[1].prompt_tokens, &[span], false, 2560, 2048);
        assert_eq!(hit.map(|h| h.0), Some(320));

        // Requests that share the prefix wait for it; others don't.
        assert!(pending.iter().all(|j| pw.serves(j)));
        let other_image = MediaSpanIdentity { identity: 8, ..span };
        pending.push_back(queued(3, tokens(9003), vec![other_image]));
        assert_eq!(next_admissible(&pending, Some(&pw)), Some(2));
        assert_eq!(next_admissible(&pending, None), Some(0));
        pending[1].skip_prewarm = true;
        assert_eq!(next_admissible(&pending, Some(&pw)), Some(1));
        assert!(find_shared_prefix_candidate(&pending).is_none());
    }

    fn glimmer_cuda_buf() -> glimmer_runtime::PinnedHostBuf {
        glimmer_runtime::PinnedHostBuf::empty_for_test()
    }

    fn picture(id: u64, priority: u8) -> SchedulerCmd {
        let mut req = queued(id, vec![], vec![]).req;
        req.priority = priority;
        req.params.seed = id;
        req.preprocessed_media = vec![PreprocessedMedia::Pdf(vec![])];
        SchedulerCmd::Submit(req)
    }

    #[test]
    fn a_question_overtakes_waiting_pictures() {
        let id = |c: Option<SchedulerCmd>| match c {
            Some(SchedulerCmd::Submit(req)) => Some(req.params.seed),
            Some(_) => panic!("only submissions here"),
            None => None,
        };
        let text = |n: u64| {
            let mut req = queued(n, vec![], vec![]).req;
            req.params.seed = n;
            SchedulerCmd::Submit(req)
        };
        let (mut inbox, now) = (Inbox::default(), Instant::now());
        inbox.waiting.extend([picture(1, 0), picture(2, 0), text(3), picture(4, 0), text(5)]);
        assert_eq!([id(inbox.next_quick()), id(inbox.next_quick()), id(inbox.next_quick())], [Some(3), Some(5), None]);
        // While the fast lane is busy the pictures wait, but not for ever, and then one at a time.
        assert_eq!(id(inbox.next_slow(true, now)), None);
        assert_eq!(id(inbox.next_slow(true, now + FAST_HOLD / 2)), None);
        assert_eq!(id(inbox.next_slow(true, now + FAST_HOLD)), Some(1));
        assert_eq!(id(inbox.next_slow(true, now + FAST_HOLD)), None);
        assert_eq!(id(inbox.next_slow(false, now + FAST_HOLD)), Some(2));
        // The fast lane's own picture goes first and doesn't wait for itself.
        inbox.waiting.push_back(picture(6, 1));
        assert_eq!(id(inbox.next_slow(true, now)), Some(6));
        // Giving up is quick: nothing is encoded for a client that has left.
        let SchedulerCmd::Submit(req) = &inbox.waiting[0] else { panic!() };
        req.cancel.store(true, Ordering::Relaxed);
        assert_eq!(id(inbox.next_quick()), Some(4));
        assert_eq!(id(inbox.next_slow(false, now)), None);
    }

    #[test]
    fn an_ordinary_picture_gets_its_turn_whatever_the_fast_lane_does() {
        let start = Instant::now();
        // The seeds of the pictures handled within ten seconds, 20 chances a second. A fast-lane picture (from
        // 100 on) arrives every `every` chances.
        let handled = |every: u64, busy: bool| {
            let mut inbox = Inbox::default();
            inbox.waiting.extend([picture(1, 0), picture(2, 0), picture(3, 0)]);
            let mut out = Vec::new();
            for chance in 0..200u64 {
                if chance % every == 0 { inbox.waiting.push_back(picture(100 + chance, 1)); }
                let now = start + Duration::from_millis(50 * chance);
                if let Some(SchedulerCmd::Submit(job)) = inbox.next_slow(busy, now) { out.push((job.params.seed, now - start)); }
            }
            out
        };
        for (every, busy) in [(1, true), (1, false), (7, true), (40, true), (1000, true)] {
            let out = handled(every, busy);
            let ordinary: Vec<_> = out.iter().filter(|x| x.0 < 100).collect();
            assert_eq!(ordinary.iter().map(|x| x.0).collect::<Vec<_>>(), [1, 2, 3], "in order, every {every}");
            for (n, (_, at)) in ordinary.iter().enumerate() {
                assert!(*at <= (FAST_HOLD + Duration::from_millis(50)) * (n as u32 + 1), "every {every}: {ordinary:?}");
            }
            let fast: Vec<_> = out.iter().map(|x| x.0).filter(|&s| s >= 100).collect();
            assert!(fast.is_sorted() && fast.len() + 4 >= 200usize.div_ceil(every as usize), "every {every}: {}", fast.len());
        }
        let alone = handled(1000, false);
        assert!(alone.iter().take(4).all(|x| x.1 <= Duration::from_millis(150)), "nothing to wait for: {alone:?}");

        // The oldest one gives up: the next takes its place, and its wait.
        let mut inbox = Inbox::default();
        inbox.waiting.extend([picture(1, 0), picture(2, 0)]);
        assert!(inbox.next_slow(true, start).is_none());
        assert_eq!(inbox.requests(), 2);
        let SchedulerCmd::Submit(oldest) = &inbox.waiting[0] else { panic!() };
        oldest.cancel.store(true, Ordering::Relaxed);
        assert_eq!(inbox.requests(), 1, "nobody waits for a cancelled one");
        assert!(inbox.next_quick().is_some());
        let Some(SchedulerCmd::Submit(job)) = inbox.next_slow(true, start + FAST_HOLD) else { panic!() };
        assert_eq!(job.params.seed, 2);
        let (ack, _rx) = oneshot::channel();
        inbox.waiting.push_back(SchedulerCmd::Shutdown(ack));
        assert_eq!(inbox.requests(), 0);
    }

    #[test]
    fn a_question_pauses_the_right_job() {
        let victim = |jobs: &[(u8, usize)], want| preemption_victim(jobs.iter().copied(), 1, want);
        let jobs = [(0, 9000), (0, 500), (0, 3000), (1, 100)];
        assert_eq!(victim(&jobs, 0), Some(1), "a slot: the smallest is copied fastest");
        assert_eq!(victim(&jobs, 2000), Some(2), "pages: the smallest that has enough");
        assert_eq!(victim(&jobs, 20_000), Some(0), "nobody has enough: the largest, then the next");
        assert_eq!(victim(&[(1, 9000), (1, 1)], 0), None, "never one of the same priority");
        assert_eq!(victim(&[], 0), None);
    }

    #[test]
    fn the_newest_low_priority_job_makes_room_first() {
        assert_eq!(page_victim([(0, 1), (0, 5), (1, 9)].into_iter()), 1);
        assert_eq!(page_victim([(1, 1), (1, 2)].into_iter()), 1);
        assert_eq!(page_victim([(1, 3)].into_iter()), 0);
    }

    #[test]
    fn finish_reasons_follow_openai() {
        let reply = |calls: usize, truncated_tool_call| ParsedGlimmerReply {
            tool_calls: (0..calls)
                .map(|_| serde_json::from_value(serde_json::json!({"function": {"name": "t", "arguments": "{}"}})).unwrap())
                .collect(),
            truncated_tool_call,
            ..Default::default()
        };
        assert_eq!(finish_reason(true, &reply(0, false)), "stop");
        assert_eq!(finish_reason(false, &reply(0, false)), "length", "including the context limit");
        assert_eq!(finish_reason(true, &reply(1, false)), "tool_calls");
        assert_eq!(finish_reason(false, &reply(1, true)), "length", "half a call must not be executed");
        assert_eq!(finish_reason(false, &reply(1, false)), "length", "a complete call doesn't complete the reply");
        assert_eq!(finish_reason(true, &reply(1, true)), "length");
    }

    #[test]
    fn the_fast_lane_goes_first_but_not_for_ever() {
        let mut lane = FastLane::default();
        let t = Instant::now();
        let at = |ms: u64| t + Duration::from_millis(ms);
        assert!(!lane.update(false, t));
        assert_eq!(lane.chunk(1024, t), 512);
        assert!(lane.update(true, at(10)));
        assert!(lane.update(true, at(2900)));
        assert!(!lane.update(true, at(3100)), "long fast-lane work has to share");
        assert_eq!(lane.chunk(1024, at(3100)), 256);
        assert!(!lane.update(false, at(3200)));
        assert!(lane.update(true, at(3300)), "a new request gets its own turn");
        assert_eq!(lane.chunk(1024, at(12_000)), 256, "the result of a tool call may follow");
        assert_eq!(lane.chunk(1024, at(14_000)), 512);
        assert_eq!(lane.chunk(128, at(14_000)), 128);
    }

    #[test]
    fn one_drafter_ring_is_kept_for_the_fast_lane() {
        let mut free: VecDeque<usize> = (0..DFLASH_RING_SLOTS).collect();
        let normal: Vec<usize> = std::iter::from_fn(|| take_ring(&mut free, false)).collect();
        assert_eq!(normal, (0..MAX_DFLASH_SLOTS).collect::<Vec<_>>());
        assert_eq!((free_rings(&free, false), free_rings(&free, true)), (0, 1));
        assert_eq!(take_ring(&mut free, true), Some(FAST_RING_SLOT));
        assert_eq!(take_ring(&mut free, true), None);
        free.push_back(2);
        assert_eq!(take_ring(&mut free, true), Some(2), "a second fast request may use an ordinary ring");
    }

    #[test]
    fn an_entry_made_after_a_short_reply_covers_the_prompt() {
        // As long as the prompt's own entry is put off, the ring must still hold the 2,048 positions before
        // the last full page of the prompt.
        for prompt in [2561usize, 6640, 85_000, 85_055] {
            let (mut seq, page) = (prompt, prompt / PAGE_SIZE * PAGE_SIZE);
            while !prompt_end_expires(prompt, seq, 16, 512) {
                let earliest = (seq + 16).saturating_sub(2560);
                assert!(earliest <= page + 1 - 2048, "prompt {prompt}, position {seq}");
                seq += 1;
            }
            assert!(seq > prompt + 100, "a short reply must fit");
            // With a small `--ubatch` the ring has less to spare.
            for slack in [64, 128, 256] {
                for seq in (prompt..prompt + 300).filter(|&seq| !prompt_end_expires(prompt, seq, 16, slack)) {
                    let earliest = (seq + 16).saturating_sub(2048 + slack);
                    assert!(earliest <= page + 1 - 2048, "prompt {prompt}, position {seq}, slack {slack}");
                }
            }
        }
    }
}
