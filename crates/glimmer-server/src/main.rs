mod scheduler;
mod stream_vision;
#[cfg(test)]
mod e2e_tests;

use anyhow::Result;
use axum::{
    extract::{rejection::JsonRejection, DefaultBodyLimit, Request, State},
    http::{header, HeaderMap, HeaderValue, StatusCode},
    middleware::{self, Next},
    response::{
        sse::{Event, KeepAlive, Sse},
        IntoResponse, Response,
    },
    routing::{delete, get, post},
    serve::ListenerExt,
    Json, Router,
};
use clap::Parser;
use glimmer_core::json_schema::{CompiledSchema, SchemaOptions};
use glimmer_core::tokenizer::{Channel, ChatMessage, StreamDelta};
use glimmer_runtime::{EngineOptions, GlimmerEngine, SampleParams};
use scheduler::{
    preprocess_job_media, spawn_scheduler, IngestConfig, JobEvent, JobRequest, SchedulerCmd,
    SchedulerConfig, SchedulerHandle, SCHED_STATE_BUSY, SCHED_STATE_DEAD, SHUTDOWN_MESSAGE,
};
use stream_vision::{
    http_config_vision_stream, http_delete_vision_stream, http_list_vision_streams,
    http_push_vision_frame, http_query_vision_stream, ws_vision_stream, StreamRegistry,
};
use serde::Deserialize;
use std::collections::HashMap;
use std::convert::Infallible;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::sync::{mpsc, oneshot, Semaphore};
use tokio_stream::wrappers::ReceiverStream;

static REQ_SEQ: AtomicU64 = AtomicU64::new(1);

/// Sets a cancel flag when dropped, i.e. when the client that wanted the work goes away.
pub(crate) struct CancelOnDrop(Option<Arc<AtomicBool>>);
impl CancelOnDrop {
    pub(crate) fn new(flag: Arc<AtomicBool>) -> Self {
        Self(Some(flag))
    }
    fn defuse(&mut self) {
        self.0 = None;
    }
}
impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        if let Some(ref flag) = self.0 {
            flag.store(true, Ordering::Relaxed);
        }
    }
}

#[derive(Parser, Debug)]
#[command(
    name = "glimmer-server",
    about = "OpenAI-compatible sm_89 HTTP/SSE server for Muse Glimmer 1.5 with Batched DFlash 2, Continuous Batching, Paged Radix Prefix Sharing & Hybrid Multimodal Ingestion"
)]
struct Args {
    #[arg(long)]
    model_dir: PathBuf,

    #[arg(long, default_value = "0.0.0.0")]
    host: String,

    #[arg(long, default_value_t = 8080)]
    port: u16,

    #[arg(long, default_value_t = 1_048_576)]
    max_ctx: usize,

    #[arg(long, default_value_t = 512)]
    ubatch: usize,

    /// Maximum concurrent active continuous-batching slots in VRAM (1..=16; default 16)
    #[arg(long, default_value_t = 16)]
    max_batch: usize,

    /// Keep exact FP16 cuBLAS FFN prefill enabled (default ON; accepted for compatibility)
    #[arg(long)]
    exact_prefill: bool,

    /// Opt in to INT8 cuBLAS FFN prefill (lower precision, faster long prefill; or set GLIMMER_EXACT_PREFILL=0)
    #[arg(long)]
    int8_ffn_prefill: bool,

    #[arg(long)]
    no_cuda_graph: bool,

    #[arg(long)]
    no_dflash: bool,

    /// Disable DDTree 16-row tree verification (linear chain control; or set GLIMMER_DFLASH_TREE=0)
    #[arg(long)]
    no_dflash_tree: bool,

    /// Max children per parent node in DDTree (1=linear, default 4; or GLIMMER_DFLASH_TREE_BRANCH)
    #[arg(long, default_value_t = 4)]
    dflash_tree_branch: usize,

    /// Zero-VRAM permuted draft vocab shortlist size (0=full 202048, e.g. 65536; or GLIMMER_DRAFT_VOCAB)
    #[arg(long, default_value_t = 0)]
    draft_vocab: usize,

    /// Disable rolling EMA adaptive speculation cooldown (or GLIMMER_ADAPTIVE_SPEC=0)
    #[arg(long)]
    no_adaptive_spec: bool,

    /// DDR4 RAM budget in MiB for per-page/image/video vision LRU cache (default 2048; or GLIMMER_VISION_CACHE_MB)
    #[arg(long, default_value_t = 2048)]
    vision_cache_mb: usize,

    #[arg(long, default_value_t = 0.0)]
    dflash_min_p: f32,

    /// Maximum frames to extract per video attachment (default 180, max 600)
    #[arg(long, default_value_t = 180)]
    video_max_frames: usize,

    /// Target sampling FPS for video attachments (default 1.0)
    #[arg(long, default_value_t = 1.0)]
    video_fps: f32,

    /// Scene-change detection threshold for long videos (0.0 disables, default 0.25)
    #[arg(long, default_value_t = 0.25)]
    video_scene_threshold: f32,

    /// Maximum vision tokens per still image (64..=4096; 4096 = max native ~185 DPI OCR)
    #[arg(long, default_value_t = 4096)]
    image_max_tokens: usize,

    /// No effect here. Only `glimmer-cli` parks slots; the server's cache makes room by value instead.
    /// Still accepted, so that existing start commands keep working.
    #[arg(long, default_value_t = 7200)]
    slot_idle_ttl_secs: u64,

    /// Ignore an `.abl2` sidecar even if one is present in model_dir
    #[arg(long)]
    no_abl: bool,

    /// Multiplier for `.abl2` projection strength (default 1.0)
    #[arg(long, default_value_t = 1.0)]
    abl_scale: f32,

    /// Maximum pages to ingest from a single PDF attachment (default 128 via Hybrid Digital+Scanned engine)
    #[arg(long, default_value_t = 128)]
    pdf_max_pages: usize,

    /// Rasterization DPI for scanned/visual PDF pages (default 185)
    #[arg(long, default_value_t = 185)]
    pdf_dpi: u32,

    /// Advertised default model name in /v1/models and /health (or GLIMMER_MODEL_NAME)
    #[arg(long, default_value = "muse-glimmer-1.5")]
    model_name: String,

    /// OpenAI-compatible Speech-to-Text endpoint for audio & video audio tracks (empty disables)
    #[arg(long, default_value = "")]
    stt_url: String,

    /// Model name to pass to the Speech-to-Text endpoint
    #[arg(long, default_value = "whisper-1")]
    stt_model: String,

    /// Default language hint for Speech-to-Text (an ISO 639-1 code, e.g. `en`)
    #[arg(long, default_value = "en")]
    stt_language: String,

    /// Optional directory to snapshot warm KV/Radix slots on graceful SIGTERM & reload on startup
    #[arg(long)]
    slot_snapshot_dir: Option<PathBuf>,

    /// Quantize SWA KV ring buffers to Q8_0 (51.8 MiB/slot vs 97.5 MiB/slot F16 -> saves 731 MiB at B=16!)
    #[arg(long)]
    swa_q8: bool,

    /// Maximum pinned DDR4 RAM in MiB for paused jobs before spilling to NVMe Tier-2 (default 49152 = 48 GiB)
    #[arg(long, default_value_t = 49152)]
    paused_ddr4_max_mb: usize,

    /// Optional Bearer API key protecting /v1/* endpoints (or GLIMMER_API_KEY env var; unset = trusted local/private network)
    #[arg(long)]
    api_key: Option<String>,

    /// Allow fetching http(s):// media URLs that resolve to private/LAN/loopback IPs (or GLIMMER_ALLOW_PRIVATE_MEDIA_URLS=1)
    #[arg(long)]
    allow_private_media_urls: bool,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum StopParam {
    Single(String),
    Multi(Vec<String>),
}

impl StopParam {
    fn into_vec(self) -> Vec<String> {
        match self {
            Self::Single(s) => if s.is_empty() { Vec::new() } else { vec![s] },
            Self::Multi(v) => v.into_iter().filter(|s| !s.is_empty()).take(4).collect(),
        }
    }
}

pub(crate) struct AppState {
    pub(crate) scheduler: SchedulerHandle,
    pub(crate) streams: Arc<StreamRegistry>,
    pub(crate) ingest_cfg: IngestConfig,
    pub(crate) ingest_sem: Arc<Semaphore>,
    pub(crate) max_ctx: usize,
    pub(crate) model_name: String,
    /// Optional Bearer API key for `/v1/chat/completions` and `/v1/models` (`GLIMMER_API_KEY`).
    /// When unset, the server must only be reachable from a trusted network. TLS and rate limiting are
    /// left to a reverse proxy either way.
    pub(crate) api_key: Option<String>,
    /// Set when shutdown begins: running replies may finish, new work is refused.
    pub(crate) shutting_down: AtomicBool,
}

/// How long running replies get to finish on shutdown before they are cut off. Together with the
/// time to save the cache, this must stay under Docker's `stop_grace_period` (30 s).
const SHUTDOWN_GRACE: Duration = Duration::from_secs(6);
const SHUTDOWN_SAVE: Duration = Duration::from_secs(20);

#[derive(Deserialize, Default)]
struct StreamOptions {
    #[serde(default)]
    include_usage: bool,
}

#[derive(Deserialize)]
struct ChatCompletionRequest {
    #[serde(default = "default_model")]
    model: String,
    messages: Vec<ChatMessage>,
    #[serde(default)]
    tools: Option<Vec<serde_json::Value>>,
    #[serde(default)]
    tool_choice: Option<serde_json::Value>,
    /// `false` allows one tool call per reply at most.
    #[serde(default)]
    parallel_tool_calls: Option<bool>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    chat_template_kwargs: Option<serde_json::Value>,
    /// Extension: `true` puts the request in the fast lane, like the `-fast` model name.
    #[serde(default)]
    fast_lane: Option<bool>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    min_p: Option<f32>,
    /// 0 and -1 mean no limit.
    #[serde(default)]
    top_k: Option<i64>,
    #[serde(default)]
    max_tokens: Option<i64>,
    #[serde(default)]
    max_completion_tokens: Option<i64>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    stream_options: Option<StreamOptions>,
    /// A whole number of 64 bits, with or without a sign. -1 means a random seed, like leaving it out.
    #[serde(default)]
    seed: Option<i128>,
    #[serde(default)]
    stop: Option<StopParam>,
    #[serde(default)]
    response_format: Option<serde_json::Value>,
    #[serde(default)]
    presence_penalty: Option<f32>,
    #[serde(default)]
    frequency_penalty: Option<f32>,
    #[serde(default)]
    repetition_penalty: Option<f32>,
    #[serde(default)]
    logit_bias: Option<HashMap<String, f32>>,
    #[serde(default)]
    logprobs: Option<bool>,
    #[serde(default)]
    top_logprobs: Option<usize>,
    #[serde(default)]
    n: Option<usize>,
}

fn default_model() -> String {
    "muse-glimmer-1.5".to_string()
}

fn unix_ts() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn openai_error_response(status: StatusCode, err_type: &str, msg: impl Into<String>) -> Response {
    (status, Json(openai_error_body(err_type, msg))).into_response()
}

/// HTTP status and OpenAI error type for a failure reported by the scheduler.
fn classify_error(msg: &str) -> (StatusCode, &'static str) {
    if msg == SHUTDOWN_MESSAGE {
        return (StatusCode::SERVICE_UNAVAILABLE, "server_error");
    }
    let m = msg.to_ascii_lowercase();
    let client = ["max_ctx", "too long", "exceeds", "invalid", "missing", "unsupported", "blocked", "cancelled"];
    if client.iter().any(|k| m.contains(k)) {
        (StatusCode::BAD_REQUEST, "invalid_request_error")
    } else {
        (StatusCode::INTERNAL_SERVER_ERROR, "server_error")
    }
}

/// The same for a failure while preparing a request's media. Nearly always the client's file or URL is at
/// fault, except for the parts this server depends on.
fn classify_ingest_error(msg: &str) -> (StatusCode, &'static str) {
    let ours = ["speech-to-text request failed", "is it installed?", "panicked", "temp", "aborted", "stopped", "closed"];
    if msg == SHUTDOWN_MESSAGE {
        (StatusCode::SERVICE_UNAVAILABLE, "server_error")
    } else if ours.iter().any(|k| msg.contains(k)) {
        (StatusCode::BAD_GATEWAY, "server_error")
    } else {
        (StatusCode::BAD_REQUEST, "invalid_request_error")
    }
}

fn openai_error_body(err_type: &str, msg: impl Into<String>) -> serde_json::Value {
    serde_json::json!({
        "error": { "message": msg.into(), "type": err_type, "param": null, "code": null }
    })
}

/// A configured secret without stray whitespace, or `None` if it is empty. A newline copied along with
/// a key would otherwise lock everyone out.
fn clean_secret(raw: Option<String>) -> Option<String> {
    raw.map(|s| s.trim().to_string()).filter(|s| !s.is_empty())
}

fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn check_api_auth(expected_key: Option<&str>, headers: &HeaderMap) -> Result<(), Response> {
    let Some(expected) = expected_key else {
        return Ok(());
    };
    let provided = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.strip_prefix("Bearer ").or_else(|| s.strip_prefix("bearer ")))
        .map(str::trim);
    match provided {
        Some(tok) if ct_eq(tok.as_bytes(), expected.as_bytes()) => Ok(()),
        _ => Err(openai_error_response(
            StatusCode::UNAUTHORIZED,
            "authentication_error",
            "Invalid or missing Bearer API key",
        )),
    }
}

/// Check the API key before the body is read, which may be 128 MB.
async fn require_api_key(State(state): State<Arc<AppState>>, req: Request, next: Next) -> Response {
    match check_api_auth(state.api_key.as_deref(), req.headers()) {
        Ok(()) => next.run(req).await,
        Err(refused) => refused,
    }
}

/// The same for the vision streams, which have a key of their own.
async fn require_stream_key(State(state): State<Arc<AppState>>, req: Request, next: Next) -> Response {
    match state.streams.authorize(req.headers(), None) {
        Ok(()) => next.run(req).await,
        Err(refused) => refused,
    }
}

/// Refuse new work once shutdown has begun. Clients on open connections could otherwise keep sending.
async fn drain_middleware(State(state): State<Arc<AppState>>, req: Request, next: Next) -> Response {
    if state.shutting_down.load(Ordering::Relaxed) && req.uri().path().starts_with("/v1/") {
        return openai_error_response(StatusCode::SERVICE_UNAVAILABLE, "server_error", SHUTDOWN_MESSAGE);
    }
    next.run(req).await
}

async fn security_headers_middleware(req: Request, next: Next) -> Response {
    let mut resp = next.run(req).await;
    let h = resp.headers_mut();
    h.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    h.insert(header::X_FRAME_OPTIONS, HeaderValue::from_static("DENY"));
    h.insert(
        header::REFERRER_POLICY,
        HeaderValue::from_static("no-referrer"),
    );
    h.insert(
        header::HeaderName::from_static("permissions-policy"),
        HeaderValue::from_static("camera=(), microphone=(), geolocation=()"),
    );
    h.entry(header::CACHE_CONTROL)
        .or_insert_with(|| HeaderValue::from_static("no-store"));
    resp
}

/// The slot shared by fast-lane requests: short interactive ones, such as a voice assistant's, that may
/// pause longer work. They default to low reasoning effort and shorter replies.
const FAST_SLOT: &str = "fast";

/// Whether a model name asks for the fast lane: `"fast"`, `"*-fast"` or `"*/fast"`, but not ordinary
/// names like `"breakfast"`.
fn is_fast_model(model: &str) -> bool {
    let m = model.trim().to_ascii_lowercase();
    m == "fast" || m.ends_with("-fast") || m.ends_with("/fast")
}

/// Anyone may ask whether the server is up (Docker's health check does). If an API key is set, the
/// details need it.
async fn health(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    let sched_state = state.scheduler.scheduler_state.load(Ordering::Relaxed);
    let last_act = state.scheduler.last_activity_unix.load(Ordering::Relaxed);
    let now = unix_ts();
    let stale_busy = sched_state == SCHED_STATE_BUSY && now.saturating_sub(last_act) > 120;
    let unhealthy = sched_state == SCHED_STATE_DEAD || stale_busy;

    let status = if sched_state == SCHED_STATE_DEAD {
        "dead"
    } else if stale_busy {
        "stalled"
    } else {
        "ok"
    };
    let code = if unhealthy { StatusCode::SERVICE_UNAVAILABLE } else { StatusCode::OK };
    if check_api_auth(state.api_key.as_deref(), &headers).is_err() {
        return (code, Json(serde_json::json!({ "status": status }))).into_response();
    }

    let snap = state.scheduler.health.read().unwrap().clone();
    let mut val = serde_json::to_value(snap).unwrap_or_else(|_| serde_json::json!({"status": "ok"}));
    if let Some(obj) = val.as_object_mut() {
        obj.insert("vision_stream_enabled".to_string(), serde_json::json!(true));
        obj.insert(
            "active_vision_streams".to_string(),
            serde_json::json!(state.streams.active_count()),
        );
        obj.insert("scheduler_heartbeat_age_secs".to_string(), serde_json::json!(now.saturating_sub(last_act)));
        obj.insert("status".to_string(), serde_json::json!(status));
    }
    (code, Json(val)).into_response()
}

async fn prometheus_metrics(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if let Err(resp) = check_api_auth(state.api_key.as_deref(), &headers) {
        return resp;
    }
    let h = state.scheduler.health.read().unwrap().clone();
    let m = state.scheduler.metrics.read().unwrap().clone();
    let uptime_s = m.start_time.elapsed().as_secs_f64();
    let body = format!(
        "# HELP glimmer_up Whether glimmer-engine is healthy and loaded.\n\
         # TYPE glimmer_up gauge\n\
         glimmer_up {}\n\
         # HELP glimmer_uptime_seconds Process uptime in seconds.\n\
         # TYPE glimmer_uptime_seconds gauge\n\
         glimmer_uptime_seconds {:.3}\n\
         # HELP glimmer_requests_total Total completed or errored chat completion requests.\n\
         # TYPE glimmer_requests_total counter\n\
         glimmer_requests_total {}\n\
         # HELP glimmer_requests_errors_total Total failed chat completion requests.\n\
         # TYPE glimmer_requests_errors_total counter\n\
         glimmer_requests_errors_total {}\n\
         # HELP glimmer_prompt_tokens_total Cumulative prompt tokens processed.\n\
         # TYPE glimmer_prompt_tokens_total counter\n\
         glimmer_prompt_tokens_total {}\n\
         # HELP glimmer_cached_tokens_total Cumulative prompt tokens served from Radix+SWA cache.\n\
         # TYPE glimmer_cached_tokens_total counter\n\
         glimmer_cached_tokens_total {}\n\
         # HELP glimmer_generated_tokens_total Cumulative completion tokens generated.\n\
         # TYPE glimmer_generated_tokens_total counter\n\
         glimmer_generated_tokens_total {}\n\
         # HELP glimmer_prefill_seconds_total Cumulative GPU prefill wall time in seconds.\n\
         # TYPE glimmer_prefill_seconds_total counter\n\
         glimmer_prefill_seconds_total {:.6}\n\
         # HELP glimmer_decode_seconds_total Cumulative GPU decode wall time in seconds.\n\
         # TYPE glimmer_decode_seconds_total counter\n\
         glimmer_decode_seconds_total {:.6}\n\
         # HELP glimmer_dflash_steps_total Cumulative DFlash 2 speculative decode steps.\n\
         # TYPE glimmer_dflash_steps_total counter\n\
         glimmer_dflash_steps_total {}\n\
         # HELP glimmer_dflash_drafted_total Cumulative DFlash 2 draft tokens offered.\n\
         # TYPE glimmer_dflash_drafted_total counter\n\
         glimmer_dflash_drafted_total {}\n\
         # HELP glimmer_dflash_verified_total Matched drafts including rows after an early stop.\n\
         # TYPE glimmer_dflash_verified_total counter\n\
         glimmer_dflash_verified_total {}\n\
         # HELP glimmer_dflash_accepted_total Accepted draft tokens consumed by generation.\n\
         # TYPE glimmer_dflash_accepted_total counter\n\
         glimmer_dflash_accepted_total {}\n\
         # HELP glimmer_active_batch_size Current number of active in-flight GPU requests.\n\
         # TYPE glimmer_active_batch_size gauge\n\
         glimmer_active_batch_size {}\n\
         # HELP glimmer_queued_requests Current number of queued pending requests.\n\
         # TYPE glimmer_queued_requests gauge\n\
         glimmer_queued_requests {}\n\
         # HELP glimmer_paused_jobs Current number of paused offloaded jobs.\n\
         # TYPE glimmer_paused_jobs gauge\n\
         glimmer_paused_jobs {}\n\
         # HELP glimmer_radix_cached_pages Current number of warm 64-token Radix Global KV pages.\n\
         # TYPE glimmer_radix_cached_pages gauge\n\
         glimmer_radix_cached_pages {}\n\
         # HELP glimmer_vision_cache_entries Current number of cached encoded vision/video entries.\n\
         # TYPE glimmer_vision_cache_entries gauge\n\
         glimmer_vision_cache_entries {}\n\
         # HELP glimmer_d2d_swa_forks_total Cumulative GPU-to-GPU D2D SWA prefix forks.\n\
         # TYPE glimmer_d2d_swa_forks_total counter\n\
         glimmer_d2d_swa_forks_total {}\n\
         # HELP glimmer_h2d_swa_restores_total Cumulative DDR4-to-GPU H2D SWA prefix restores.\n\
         # TYPE glimmer_h2d_swa_restores_total counter\n\
         glimmer_h2d_swa_restores_total {}\n\
         # HELP glimmer_pauses_total Cumulative priority preemption pauses.\n\
         # TYPE glimmer_pauses_total counter\n\
         glimmer_pauses_total {}\n\
         # HELP glimmer_vision_streams_active Currently active push vision stream sessions.\n\
         # TYPE glimmer_vision_streams_active gauge\n\
         glimmer_vision_streams_active {}\n\
         # HELP glimmer_vision_stream_frames_received_total Cumulative frames pushed to vision streams.\n\
         # TYPE glimmer_vision_stream_frames_received_total counter\n\
         glimmer_vision_stream_frames_received_total {}\n\
         # HELP glimmer_vision_stream_frames_encoded_total Cumulative stream frames encoded by 50L ViT.\n\
         # TYPE glimmer_vision_stream_frames_encoded_total counter\n\
         glimmer_vision_stream_frames_encoded_total {}\n\
         # HELP glimmer_vision_stream_frames_skipped_total Cumulative static stream frames skipped on CPU.\n\
         # TYPE glimmer_vision_stream_frames_skipped_total counter\n\
         glimmer_vision_stream_frames_skipped_total {}\n\
         # HELP glimmer_vision_stream_events_total Cumulative proactive events emitted by vision streams.\n\
         # TYPE glimmer_vision_stream_events_total counter\n\
         glimmer_vision_stream_events_total {}\n\
         # HELP glimmer_vision_stream_queries_total Cumulative live queries answered against vision streams.\n\
         # TYPE glimmer_vision_stream_queries_total counter\n\
         glimmer_vision_stream_queries_total {}\n",
        if h.loaded { 1 } else { 0 },
        uptime_s,
        m.requests_total,
        m.requests_errors_total,
        m.prompt_tokens_total,
        m.cached_tokens_total,
        m.generated_tokens_total,
        m.prefill_seconds_total,
        m.decode_seconds_total,
        m.dflash_steps_total,
        m.dflash_drafted_total,
        m.dflash_verified_total,
        m.dflash_accepted_total,
        h.active_batch_size,
        h.queued_requests,
        h.paused_jobs,
        h.radix_cached_pages,
        h.vision_cache_entries,
        h.d2d_swa_forks,
        h.h2d_swa_restores,
        h.total_pauses,
        state.streams.active_count(),
        state.streams.metrics.frames_received_total.load(Ordering::Relaxed),
        state.streams.metrics.frames_encoded_total.load(Ordering::Relaxed),
        state.streams.metrics.frames_skipped_total.load(Ordering::Relaxed),
        state.streams.metrics.events_emitted_total.load(Ordering::Relaxed),
        state.streams.metrics.queries_total.load(Ordering::Relaxed),
    );
    (
        [(header::CONTENT_TYPE, "text/plain; version=0.0.4; charset=utf-8")],
        body,
    )
        .into_response()
}

async fn list_models(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if let Err(resp) = check_api_auth(state.api_key.as_deref(), &headers) {
        return resp;
    }
    Json(serde_json::json!({
        "object": "list",
        "data": [
            {
                "id": state.model_name,
                "object": "model",
                "owned_by": "glimmer1.5-4090-engine",
                "meta": { "n_ctx": state.max_ctx }
            },
            {
                "id": format!("{}-{FAST_SLOT}", state.model_name),
                "object": "model",
                "owned_by": "glimmer1.5-4090-engine",
                "meta": { "n_ctx": state.max_ctx }
            }
        ]
    }))
    .into_response()
}

fn fnv1a_update(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn choose_slot(
    headers: &HeaderMap,
    model: &str,
    fast_lane: bool,
    messages: &[ChatMessage],
) -> String {
    if let Some(v) = headers.get("x-slot-id").and_then(|h| h.to_str().ok()) {
        if !v.trim().is_empty() {
            return v.trim().to_string();
        }
    }
    if fast_lane || is_fast_model(model) {
        return FAST_SLOT.to_string();
    }
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut saw_any = false;
    if let Some(sys) = messages.first().filter(|m| m.role == "system" || m.role == "developer") {
        if let Some(c) = &sys.content {
            let s = c.to_string();
            h = fnv1a_update(h, b"sys:");
            h = fnv1a_update(h, &s.as_bytes()[..s.len().min(4096)]);
            saw_any = true;
        }
    }
    if let Some(first_user) = messages.iter().find(|m| m.role == "user") {
        if let Some(c) = &first_user.content {
            let s = c.to_string();
            h = fnv1a_update(h, b"|u0:");
            h = fnv1a_update(h, &s.as_bytes()[..s.len().min(8192)]);
            if s.len() > 8192 {
                h = fnv1a_update(h, &s.as_bytes()[s.len() - 512..]);
            }
            saw_any = true;
        }
    }
    if saw_any {
        format!("sess-{:08x}", ((h ^ (h >> 32)) as u32))
    } else {
        "default".to_string()
    }
}

fn resolve_reasoning_effort(req: &ChatCompletionRequest, slot_id: &str) -> String {
    if let Some(ctk) = &req.chat_template_kwargs {
        if ctk.get("enable_thinking").and_then(|v| v.as_bool()) == Some(false) {
            return "off".to_string();
        }
        if let Some(e) = ctk.get("reasoning_effort").and_then(|v| v.as_str()) {
            return normalize_effort(e);
        }
    }
    if let Some(e) = req.reasoning_effort.as_deref() {
        return normalize_effort(e);
    }
    if slot_id == FAST_SLOT {
        "low".to_string()
    } else {
        "high".to_string()
    }
}

fn normalize_effort(raw: &str) -> String {
    match raw.trim().to_lowercase().as_str() {
        "off" | "none" => "off".to_string(),
        "minimal" | "low" => "low".to_string(),
        "medium" => "medium".to_string(),
        "high" => "high".to_string(),
        "xhigh" | "max" => "xhigh".to_string(),
        _ => "high".to_string(),
    }
}

async fn build_response_format_instruction(
    rf: Option<&serde_json::Value>,
) -> Result<(Option<String>, bool, bool, Option<Arc<CompiledSchema>>), String> {
    if rf.and_then(|v| v.get("type")).and_then(|v| v.as_str()) != Some("json_schema") {
        return compile_response_format(rf);
    }
    let owned = rf.cloned();
    tokio::task::spawn_blocking(move || compile_response_format(owned.as_ref()))
        .await.map_err(|e| format!("schema compiler worker failed: {e}"))?
}

fn compile_response_format(
    rf: Option<&serde_json::Value>,
) -> Result<(Option<String>, bool, bool, Option<Arc<CompiledSchema>>), String> {
    let Some(rf) = rf else {
        return Ok((None, false, false, None));
    };
    let kind = rf.get("type").and_then(|v| v.as_str()).unwrap_or("");
    match kind {
        "json_object" => Ok((
            Some(
                "OUTPUT FORMAT REQUIREMENT: Respond ONLY with a single valid JSON object. \
                 Do not wrap the JSON in markdown code fences and do not include any text outside the JSON object."
                    .to_string(),
            ),
            true,
            true,
            None,
        )),
        "json_schema" => {
            let js = rf.get("json_schema").unwrap_or(rf);
            let name = js.get("name").and_then(|v| v.as_str()).unwrap_or("response");
            let schema_val = js.get("schema");
            let req_obj = schema_val
                .and_then(|s| s.get("type"))
                .and_then(|t| t.as_str())
                .map(|t| t == "object")
                .unwrap_or(false);
            let schema_str = schema_val
                .map(|s| s.to_string())
                .unwrap_or_else(|| "{}".to_string());
            // `strict: true` promises that unlisted keys are never generated. Otherwise, follow JSON
            // Schema: they are allowed unless `additionalProperties` says otherwise.
            let opts = SchemaOptions {
                closed_by_default: js.get("strict").and_then(|v| v.as_bool()) == Some(true),
                lenient: false,
            };
            let sv = schema_val.ok_or("json_schema response_format missing schema")?;
            let compiled = Some(CompiledSchema::compile_with(sv, opts).map_err(|e| e.to_string())?);
            Ok((
                Some(format!(
                    "OUTPUT FORMAT REQUIREMENT: Respond ONLY with a single valid JSON value strictly conforming \
                     to the JSON Schema named \"{name}\":\n{schema_str}\n\
                     Do not wrap the JSON in markdown code fences and do not include any text outside the JSON."
                )),
                true,
                req_obj,
                compiled,
            ))
        }
        _ => Ok((None, false, false, None)),
    }
}

fn resolve_priority(headers: &HeaderMap, slot_id: &str, model: &str, fast_lane: bool) -> u8 {
    if let Some(v) = headers.get("x-priority").and_then(|h| h.to_str().ok()) {
        match v.trim().to_lowercase().as_str() {
            "high" | "urgent" | "1" | "2" => return 1,
            "normal" | "low" | "0" => return 0,
            _ => {}
        }
    }
    if slot_id == FAST_SLOT || fast_lane || is_fast_model(model) {
        1
    } else {
        0
    }
}

/// What the request's `tool_choice` asks for.
#[derive(Debug, PartialEq)]
enum ToolChoice {
    Auto,
    None,
    Required,
    Named(String),
}

/// Check the declared tools, and leave out those whose name the model uses for its own messages. Everything
/// else about tools (the prompt, `tool_choice`, the guards) goes by the list this returns.
pub(crate) fn callable_tools(tools: Vec<serde_json::Value>) -> Result<Vec<serde_json::Value>, String> {
    for (at, tool) in tools.iter().enumerate() {
        let Some(name) = tool_name(tool) else {
            return Err(format!("invalid tools: the function of tools[{at}] has no name"));
        };
        if !Channel::is_tool_name(name) && !Channel::is_reserved(name) {
            return Err(format!(
                "invalid tools: the model can't call tools[{at}]. The name {name:?} has spaces around it, or \
                 contains `<|message|>` or `\">`"
            ));
        }
    }
    Ok(tools.into_iter().filter(|t| tool_name(t).is_some_and(Channel::is_tool_name)).collect())
}

/// Read `tool_choice`, and check that the `tools` the model can call satisfy it. A mistake in it is
/// reported, not guessed about: the client relies on it to know which calls it can get.
fn parse_tool_choice(choice: Option<&serde_json::Value>, tools: &[serde_json::Value]) -> Result<ToolChoice, String> {
    let Some(choice) = choice.filter(|c| !c.is_null()) else { return Ok(ToolChoice::Auto) };
    match choice.as_str().or_else(|| choice.get("type")?.as_str()) {
        Some("auto") => Ok(ToolChoice::Auto),
        Some("none") => Ok(ToolChoice::None),
        Some("required") => match tools {
            [] => Err("invalid tool_choice: \"required\" needs at least one tool in `tools` that the model can call. \
                       It can't call tools named self, user or commentary"
                .to_string()),
            [only] => Ok(ToolChoice::Named(tool_name(only).unwrap_or_default().to_string())),
            _ => Ok(ToolChoice::Required),
        },
        Some("function") if choice.is_object() => match tool_name(choice) {
            Some(name) if !Channel::is_tool_name(name) => {
                Err(format!("invalid tool_choice: the model can't call a tool named \"{name}\""))
            }
            Some(name) if !tools.iter().any(|t| tool_name(t) == Some(name)) => {
                Err(format!("invalid tool_choice: \"{name}\" is not declared in `tools`"))
            }
            Some(name) => Ok(ToolChoice::Named(name.to_string())),
            None => Err("invalid tool_choice: the function has no name".to_string()),
        },
        _ => Err(format!(
            "invalid tool_choice: expected \"auto\", \"none\", \"required\" or a function, not {choice}"
        )),
    }
}

fn tool_name(tool: &serde_json::Value) -> Option<&str> {
    tool.get("function").unwrap_or(tool).get("name")?.as_str().filter(|n| !n.trim().is_empty())
}

async fn chat_completions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Result<Json<ChatCompletionRequest>, JsonRejection>,
) -> Response {
    let req = match body {
        Ok(Json(req)) => req,
        Err(e) => {
            // OpenAI answers 400 to a field of the wrong type as well.
            let status = Some(e.status()).filter(|&s| s != StatusCode::UNPROCESSABLE_ENTITY);
            return openai_error_response(status.unwrap_or(StatusCode::BAD_REQUEST), "invalid_request_error", e.body_text());
        }
    };
    if req.top_k.is_some_and(|k| k < -1) {
        return openai_error_response(StatusCode::BAD_REQUEST, "invalid_request_error", "invalid top_k: use 0 or -1 for no limit");
    }
    if req.seed.is_some_and(|seed| !(i128::from(i64::MIN)..=i128::from(u64::MAX)).contains(&seed)) {
        return openai_error_response(StatusCode::BAD_REQUEST, "invalid_request_error", "invalid seed: it must fit into 64 bits");
    }
    if let Some(n) = req.n {
        if n == 0 || n > 1 {
            return openai_error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                format!("unsupported n={n}: only n=1 is supported"),
            );
        }
    }
    let fast_lane = req.fast_lane == Some(true);
    let slot_id = choose_slot(&headers, &req.model, fast_lane, &req.messages);
    let priority = resolve_priority(&headers, &slot_id, &req.model, fast_lane);
    let effort = resolve_reasoning_effort(&req, &slot_id);
    let stop_sequences = req.stop.map(StopParam::into_vec).unwrap_or_default();
    let (mut rf_instruction, is_json_mode, json_require_object, json_schema) =
        match build_response_format_instruction(req.response_format.as_ref()).await {
            Ok(v) => v,
            Err(err) => {
                return openai_error_response(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    format!("invalid response_format json_schema: {err}"),
                );
            }
        };
    if is_json_mode && stop_sequences.iter().any(|stop| !stop.is_empty()) {
        return openai_error_response(
            StatusCode::BAD_REQUEST, "invalid_request_error",
            "stop sequences can truncate a structured JSON response".to_string(),
        );
    }

    let checked = callable_tools(req.tools.unwrap_or_default())
        .and_then(|tools| Ok((parse_tool_choice(req.tool_choice.as_ref(), &tools)?, tools)));
    let (choice, tools) = match checked {
        Ok(checked) => checked,
        Err(msg) => return openai_error_response(StatusCode::BAD_REQUEST, "invalid_request_error", msg),
    };
    let tools = Some(tools).filter(|t| choice != ToolChoice::None && !t.is_empty());
    let require_tool_call = choice == ToolChoice::Required;
    let forced_tool_name = if let ToolChoice::Named(name) = choice { Some(name) } else { None };
    if require_tool_call {
        let req_note = "TOOL USE REQUIREMENT: You MUST invoke one of the declared tools in this turn; do not reply directly to the user without calling a tool.";
        rf_instruction = Some(match rf_instruction {
            Some(prev) => format!("{prev}\n\n{req_note}"),
            None => req_note.to_string(),
        });
    }
    let forced_tool_prefix = forced_tool_name.as_deref().map(|name| {
        format!(" to={name}<|message|><atem:function_calls>\n<atem:invoke name=\"{name}\">\n")
    });
    let started_in_user = (effort == "off" || effort == "none")
        && forced_tool_prefix.is_none()
        && !require_tool_call;

    let want_logprobs = req.logprobs.unwrap_or(false) || req.top_logprobs.is_some();
    let top_logprobs = req.top_logprobs.unwrap_or(0).min(20);
    let include_usage_chunk = req
        .stream_options
        .as_ref()
        .is_some_and(|so| so.include_usage);

    let raw_max = req.max_completion_tokens.or(req.max_tokens).unwrap_or(0);
    let default_max = if slot_id == FAST_SLOT { 8192 } else { 32768 };
    let max_tokens = if raw_max <= 0 {
        default_max
    } else {
        (raw_max as usize).min(state.max_ctx)
    };
    let seq = REQ_SEQ.fetch_add(1, Ordering::Relaxed);
    let created = unix_ts();
    let req_id = format!("chatcmpl-glimmer-{created}-{seq}");
    let model_name = req.model.clone();

    let params = SampleParams {
        ze_position: glimmer_runtime::zero_entropy::enabled().then_some(0),
        temperature: req.temperature.unwrap_or(0.6),
        top_p: req.top_p.unwrap_or(0.9),
        min_p: req.min_p.unwrap_or(0.0).clamp(0.0, 1.0),
        top_k: req.top_k.map_or(20, |k| usize::try_from(k).unwrap_or(0)),
        max_tokens,
        seed: req
            .seed
            .filter(|&seed| seed != -1)
            .map(|seed| seed as u64) // a negative one keeps its 64 bits
            .unwrap_or_else(|| created.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ seq),
        presence_penalty: req.presence_penalty.unwrap_or(0.0),
        frequency_penalty: req.frequency_penalty.unwrap_or(0.0),
        repetition_penalty: req.repetition_penalty.unwrap_or(1.0),
        json_constrained: is_json_mode && forced_tool_prefix.is_none() && !require_tool_call,
        json_require_object,
        started_in_user,
        want_logprobs,
        top_logprobs,
    };
    let logit_bias: Option<HashMap<u32, f32>> = req.logit_bias.and_then(|raw| {
        let mut parsed = HashMap::with_capacity(raw.len());
        for (k, v) in raw {
            if let Ok(tid) = k.trim().parse::<u32>() {
                parsed.insert(tid, v.clamp(-100.0, 100.0));
            }
        }
        if parsed.is_empty() { None } else { Some(parsed) }
    });

    let (event_tx, mut event_rx) = mpsc::unbounded_channel::<JobEvent>();
    let cancel = Arc::new(AtomicBool::new(false));
    let mut job = JobRequest {
        slot_id,
        priority,
        messages: req.messages,
        tools,
        effort,
        rf_instruction,
        forced_tool_name,
        forced_tool_prefix,
        require_tool_call,
        single_tool_call: req.parallel_tool_calls == Some(false),
        params,
        logit_bias,
        json_schema,
        stop_sequences,
        started_in_user,
        pre_encoded_chunks: Vec::new(),
        preprocessed_media: Vec::new(),
        pre_tokenized: None,
        cancel: Arc::clone(&cancel),
        event_tx,
    };

    // v2.13.0–v2.14.0 (Perf #5 + Opt 5.4): Offload HTTP fetches, PDF rasterization, video ffmpeg
    // extraction, Office unzip, STT, and large prompt tokenization onto bounded blocking workers!
    {
        let mut ingest_guard = CancelOnDrop::new(Arc::clone(&cancel));
        let pre_res = preprocess_job_media(&mut job, &state.ingest_cfg, &state.ingest_sem, &state.scheduler.cmd_tx).await;
        ingest_guard.defuse();
        if let Err(e) = pre_res {
            if let Ok(mut m) = state.scheduler.metrics.write() {
                m.requests_total += 1;
                m.requests_errors_total += 1;
            }
            let msg = e.to_string();
            let (status, kind) = classify_ingest_error(&msg);
            return openai_error_response(status, kind, msg);
        }
    }

    if state.scheduler.cmd_tx.send(SchedulerCmd::Submit(job)).is_err() {
        return openai_error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            "scheduler shutting down",
        );
    }

    if !req.stream {
        let _cancel_guard = CancelOnDrop::new(cancel);
        while let Some(ev) = event_rx.recv().await {
            match ev {
                JobEvent::Delta { .. } => {}
                JobEvent::Finished { parsed, stats, finish_reason, logprobs } => {
                    let mut msg = serde_json::json!({
                        "role": "assistant",
                        "content": if parsed.content.is_empty() && !parsed.tool_calls.is_empty() {
                            serde_json::Value::Null
                        } else {
                            serde_json::Value::String(parsed.content)
                        },
                    });
                    if !parsed.reasoning_content.is_empty() {
                        msg["reasoning_content"] = serde_json::Value::String(parsed.reasoning_content);
                    }
                    if !parsed.tool_calls.is_empty() {
                        msg["tool_calls"] = serde_json::to_value(&parsed.tool_calls).unwrap();
                    }
                    let mut choice = serde_json::json!({
                        "index": 0,
                        "message": msg,
                        "finish_reason": finish_reason
                    });
                    if let Some(lps) = logprobs {
                        choice["logprobs"] = serde_json::json!({ "content": lps });
                    }
                    return Json(serde_json::json!({
                        "id": req_id,
                        "object": "chat.completion",
                        "created": created,
                        "model": model_name,
                        "choices": [choice],
                        "usage": {
                            "prompt_tokens": stats.prompt_tokens,
                            "completion_tokens": stats.generated_tokens,
                            "total_tokens": stats.prompt_tokens + stats.generated_tokens,
                            "prompt_tokens_details": { "cached_tokens": stats.cached_tokens }
                        },
                        "timings": {
                            "prefill_ms": stats.prefill_ms,
                            "prefill_tok_s": stats.prefill_tok_s(),
                            "decode_ms": stats.decode_ms,
                            "decode_tok_s": stats.decode_tok_s(),
                            "kv_park_ms": stats.park_ms,
                            "kv_restore_ms": stats.restore_ms,
                            "dflash_steps": stats.dflash_steps,
                            "dflash_draft_ms": stats.dflash_draft_ms,
                            "dflash_verify_ms": stats.dflash_verify_ms,
                            "dflash_tokens_per_step": stats.dflash_tokens_per_step(),
                            "dflash_accept_rate": stats.dflash_accept_rate(),
                            "dflash_depth_accepts": stats.dflash_depth_accepts,
                            "abl_triggered": stats.abl_triggered,
                            "abl_gate_score": stats.abl_gate_score
                        }
                    }))
                    .into_response();
                }
                JobEvent::Error(err) => {
                    let (st, ty) = classify_error(&err);
                    return openai_error_response(st, ty, err);
                }
            }
        }
        return openai_error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            "scheduler closed channel unexpectedly",
        );
    }

    // Streaming SSE path (concurrent, cancellation-safe!)
    let (sse_tx, sse_rx) = mpsc::channel::<Result<Event, Infallible>>(128);
    tokio::spawn(async move {
        let _cancel_guard = CancelOnDrop::new(cancel);
        let mut sent_role = false;
        loop {
            // During a long prefill there is nothing to send, so also watch for the client leaving.
            let ev = tokio::select! {
                ev = event_rx.recv() => ev,
                () = sse_tx.closed() => break,
            };
            let Some(ev) = ev else { break };
            match ev {
                JobEvent::Delta { delta, logprobs } => {
                    let mut delta_json = match delta {
                        StreamDelta::Reasoning(s) => serde_json::json!({ "reasoning_content": s }),
                        StreamDelta::Content(s) => serde_json::json!({ "content": s }),
                        StreamDelta::ToolCall { index, id, name, arguments } => {
                            let tc = if id.is_some() || name.is_some() {
                                serde_json::json!({
                                    "index": index,
                                    "id": id.unwrap_or_default(),
                                    "type": "function",
                                    "function": {
                                        "name": name.unwrap_or_default(),
                                        "arguments": arguments
                                    }
                                })
                            } else {
                                serde_json::json!({
                                    "index": index,
                                    "function": {
                                        "arguments": arguments
                                    }
                                })
                            };
                            serde_json::json!({ "tool_calls": [tc] })
                        }
                    };
                    if !sent_role {
                        if let Some(obj) = delta_json.as_object_mut() {
                            obj.insert("role".to_string(), serde_json::json!("assistant"));
                        }
                        sent_role = true;
                    }
                    let mut choice = serde_json::json!({
                        "index": 0,
                        "delta": delta_json,
                        "finish_reason": null
                    });
                    if !logprobs.is_empty() {
                        choice["logprobs"] = serde_json::json!({ "content": logprobs });
                    }
                    let chunk = serde_json::json!({
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [choice]
                    });
                    if sse_tx.send(Ok(Event::default().data(chunk.to_string()))).await.is_err() {
                        break;
                    }
                }
                JobEvent::Finished { stats, finish_reason, .. } => {
                    // An empty reply still has to say who it is from.
                    let last_delta =
                        if sent_role { serde_json::json!({}) } else { serde_json::json!({ "role": "assistant", "content": "" }) };
                    let usage_val = serde_json::json!({
                        "prompt_tokens": stats.prompt_tokens,
                        "completion_tokens": stats.generated_tokens,
                        "total_tokens": stats.prompt_tokens + stats.generated_tokens,
                        "prompt_tokens_details": { "cached_tokens": stats.cached_tokens }
                    });
                    if include_usage_chunk {
                        let end_chunk = serde_json::json!({
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [{
                                "index": 0,
                                "delta": last_delta,
                                "finish_reason": finish_reason
                            }]
                        });
                        let _ = sse_tx.send(Ok(Event::default().data(end_chunk.to_string()))).await;
                        let usage_chunk = serde_json::json!({
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [],
                            "usage": usage_val
                        });
                        let _ = sse_tx.send(Ok(Event::default().data(usage_chunk.to_string()))).await;
                    } else {
                        let end_chunk = serde_json::json!({
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [{
                                "index": 0,
                                "delta": last_delta,
                                "finish_reason": finish_reason
                            }],
                            "usage": usage_val
                        });
                        let _ = sse_tx.send(Ok(Event::default().data(end_chunk.to_string()))).await;
                    }
                    let _ = sse_tx.send(Ok(Event::default().data("[DONE]"))).await;
                    break;
                }
                JobEvent::Error(err) => {
                    let body = openai_error_body(classify_error(&err).1, err.as_str());
                    let _ = sse_tx.send(Ok(Event::default().data(body.to_string()))).await;
                    break;
                }
            }
        }
    });

    Sse::new(ReceiverStream::new(sse_rx))
        .keep_alive(KeepAlive::default())
        .into_response()
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            sig.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();
    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
}

/// Resolve exact FP16 FFN prefill mode: default ON unless explicitly disabled via
/// `--int8-ffn-prefill` or `GLIMMER_EXACT_PREFILL=0|false`.
fn resolve_exact_prefill(exact_flag: bool, int8_flag: bool, env_val: Option<&str>) -> bool {
    if exact_flag {
        return true;
    }
    if int8_flag {
        return false;
    }
    match env_val {
        Some(v) => !(v.trim() == "0" || v.trim().eq_ignore_ascii_case("false")),
        None => true,
    }
}

fn build_router(state: Arc<AppState>) -> Router {
    let chat = Router::new()
        .route("/v1/chat/completions", post(chat_completions))
        .route_layer(middleware::from_fn_with_state(Arc::clone(&state), require_api_key));
    let streams = Router::new()
        .route("/v1/stream/vision/{session_id}/config", post(http_config_vision_stream))
        .route("/v1/stream/vision/{session_id}/frame", post(http_push_vision_frame))
        .route("/v1/stream/vision/{session_id}/query", post(http_query_vision_stream))
        .route_layer(middleware::from_fn_with_state(Arc::clone(&state), require_stream_key));
    Router::new()
        .merge(chat)
        .merge(streams)
        .route("/health", get(health))
        .route("/metrics", get(prometheus_metrics))
        .route("/v1/models", get(list_models))
        .route("/v1/stream/vision", get(ws_vision_stream))
        .route("/v1/stream/vision/sessions", get(http_list_vision_streams))
        .route("/v1/stream/vision/{session_id}", delete(http_delete_vision_stream))
        .layer(middleware::from_fn_with_state(Arc::clone(&state), drain_middleware))
        .layer(middleware::from_fn(security_headers_middleware))
        .layer(DefaultBodyLimit::max(128 * 1024 * 1024))
        .with_state(state)
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    let max_batch = args.max_batch.clamp(1, 16);
    let swa_q8 = args.swa_q8
        || std::env::var("GLIMMER_SWA_Q8")
            .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    let env_exact = std::env::var("GLIMMER_EXACT_PREFILL").ok();
    let exact_prefill = resolve_exact_prefill(
        args.exact_prefill,
        args.int8_ffn_prefill,
        env_exact.as_deref(),
    );
    let paused_ddr4_budget_bytes = std::env::var("GLIMMER_PAUSED_DDR4_MAX_MB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(args.paused_ddr4_max_mb)
        * 1024
        * 1024;
    let dflash_tree = !args.no_dflash_tree
        && std::env::var("GLIMMER_DFLASH_TREE")
            .map(|v| !(v == "0" || v.eq_ignore_ascii_case("false")))
            .unwrap_or(true);
    let dflash_tree_branch = std::env::var("GLIMMER_DFLASH_TREE_BRANCH")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(args.dflash_tree_branch)
        .clamp(1, 16);
    let draft_vocab = std::env::var("GLIMMER_DRAFT_VOCAB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(args.draft_vocab);
    let adaptive_spec = !args.no_adaptive_spec
        && std::env::var("GLIMMER_ADAPTIVE_SPEC")
            .map(|v| !(v == "0" || v.eq_ignore_ascii_case("false")))
            .unwrap_or(true);
    let vision_cache_mb = std::env::var("GLIMMER_VISION_CACHE_MB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(args.vision_cache_mb);
    let opts = EngineOptions {
        max_ctx: args.max_ctx,
        ubatch: args.ubatch,
        int8_ffn_prefill: !exact_prefill,
        use_cuda_graphs: !args.no_cuda_graph,
        use_dflash: !args.no_dflash,
        dflash_tree,
        dflash_tree_branch,
        draft_vocab,
        vision_cache_mb,
        dflash_min_p: args.dflash_min_p,
        image_max_tokens: args.image_max_tokens,
        slot_idle_ttl_secs: args.slot_idle_ttl_secs,
        use_abl: !args.no_abl,
        abl_scale: args.abl_scale,
        max_batch,
        swa_q8,
    };

    let mut engine = GlimmerEngine::load(&args.model_dir, opts)?;
    let mut slot_snapshot_dir = args.slot_snapshot_dir;
    if slot_snapshot_dir.is_some() {
        if let Err(e) = engine.enable_snapshots() {
            eprintln!("[glimmer-server] Warning: cache snapshots are off, because it is unclear which model files they would belong to: {e:#}");
            slot_snapshot_dir = None;
        }
    }

    let model_name = std::env::var("GLIMMER_MODEL_NAME")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| args.model_name.clone());
    let stt_url = std::env::var("GLIMMER_STT_URL").unwrap_or_else(|_| args.stt_url.clone());
    let stt_model = std::env::var("GLIMMER_STT_MODEL").unwrap_or_else(|_| args.stt_model.clone());
    let stt_language = std::env::var("GLIMMER_STT_LANGUAGE").unwrap_or_else(|_| args.stt_language.clone());
    let stt_api_key = clean_secret(std::env::var("GLIMMER_STT_API_KEY").ok());
    let api_key = clean_secret(args.api_key).or_else(|| clean_secret(std::env::var("GLIMMER_API_KEY").ok()));
    let allow_private_media_urls = args.allow_private_media_urls
        || std::env::var("GLIMMER_ALLOW_PRIVATE_MEDIA_URLS")
            .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));

    let (video_patch_hw, video_max_frame_tokens, video_max_frames_cap) = engine
        .vision
        .as_ref()
        .map(|v| v.video_grid_params())
        .unwrap_or((56, 112, args.video_max_frames));
    let stt_enabled = !stt_url.is_empty();
    let ingest_cfg = IngestConfig {
        pdf_flights: Default::default(),
        pdf_max_pages: args.pdf_max_pages,
        pdf_dpi: args.pdf_dpi,
        video_max_frames: args.video_max_frames.min(video_max_frames_cap),
        video_fps: args.video_fps,
        video_scene_threshold: args.video_scene_threshold,
        video_patch_hw,
        video_max_frame_tokens,
        stt_url,
        stt_api_key,
        stt_model,
        stt_language,
        allow_private_media_urls,
        tokenizer: Arc::clone(&engine.tokenizer),
    };
    let ingest_sem = Arc::new(Semaphore::new(4));

    let scheduler = spawn_scheduler(
        engine,
        SchedulerConfig {
            model_name: model_name.clone(),
            max_ctx: args.max_ctx,
            max_batch,
            video_max_frames: args.video_max_frames,
            video_fps: args.video_fps,
            video_scene_threshold: args.video_scene_threshold,
            stt_enabled,
            slot_snapshot_dir,
            paused_ddr4_budget_bytes,
            adaptive_spec,
        },
    );

    let stream_max_sessions = std::env::var("GLIMMER_STREAM_MAX_SESSIONS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(16);
    let stream_api_key =
        clean_secret(std::env::var("GLIMMER_STREAM_API_KEY").ok()).or_else(|| api_key.clone());
    let allowed_origins = std::env::var("GLIMMER_ALLOWED_ORIGINS")
        .unwrap_or_default()
        .split(',')
        .map(|o| o.trim().trim_end_matches('/').to_ascii_lowercase())
        .filter(|o| !o.is_empty())
        .collect();
    let streams = Arc::new(StreamRegistry::new(stream_max_sessions, stream_api_key, allowed_origins));

    let state = Arc::new(AppState {
        scheduler,
        streams,
        ingest_cfg,
        ingest_sem,
        max_ctx: args.max_ctx,
        model_name,
        api_key,
        shutting_down: AtomicBool::new(false),
    });

    let app = build_router(Arc::clone(&state));
    let addr = format!("{}:{}", args.host, args.port);
    eprintln!(
        "[glimmer-server] Listening on http://{addr} (OpenAI-compatible API + WS/HTTP Push Vision Stream, max_ctx={}, max_batch={max_batch})",
        args.max_ctx
    );
    // Send each piece of text at once instead of waiting to fill a packet.
    let listener = tokio::net::TcpListener::bind(&addr).await?.tap_io(|tcp| {
        let _ = tcp.set_nodelay(true);
    });
    let (stopping_tx, stopping_rx) = oneshot::channel::<()>();
    let on_signal = {
        let state = Arc::clone(&state);
        async move {
            shutdown_signal().await;
            eprintln!("[glimmer-server] Shutting down: refusing new requests, finishing running ones...");
            state.shutting_down.store(true, Ordering::Relaxed);
            state.streams.close_all();
            let _ = stopping_tx.send(());
        }
    };
    let server = axum::serve(listener, app).with_graceful_shutdown(on_signal);
    tokio::select! {
        res = server => res?,
        // A long reply can take minutes. Docker would kill the process before the cache is saved.
        () = async {
            let _ = stopping_rx.await;
            tokio::time::sleep(SHUTDOWN_GRACE).await;
        } => eprintln!("[glimmer-server] Cutting off the remaining replies to save the cache"),
    }

    let (ack_tx, ack_rx) = oneshot::channel();
    let _ = state.scheduler.cmd_tx.send(SchedulerCmd::Shutdown(ack_tx));
    if tokio::time::timeout(SHUTDOWN_SAVE, ack_rx).await.is_err() {
        eprintln!("[glimmer-server] Warning: gave up waiting for the cache to be saved");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bare_server_defaults_to_exact_prefill_enabled() {
        assert!(resolve_exact_prefill(false, false, None));
        assert!(!resolve_exact_prefill(false, true, None));
        assert!(!resolve_exact_prefill(false, false, Some("0")));
        assert!(!resolve_exact_prefill(false, false, Some("false")));
        assert!(resolve_exact_prefill(false, false, Some("1")));
        assert!(resolve_exact_prefill(true, true, Some("0")));
    }

    #[test]
    fn is_fast_model_only_matches_exact_name_or_suffix() {
        assert!(is_fast_model("fast"));
        assert!(is_fast_model("local/fast"));
        assert!(is_fast_model("muse-glimmer-1.5-fast"));
        assert!(is_fast_model("local/Glimmer-FAST"));
        assert!(!is_fast_model("chat"));
        assert!(!is_fast_model("breakfast"));
        assert!(!is_fast_model("fast-model"));
        assert!(!is_fast_model("muse-glimmer-1.5"));
    }

    #[test]
    fn the_fast_lane_can_be_asked_for_by_model_field_or_header() {
        let parse = |body: &str| serde_json::from_str::<ChatCompletionRequest>(body).unwrap();
        let lane = |headers: &HeaderMap, body: &str| {
            let req = parse(body);
            let fast = req.fast_lane == Some(true);
            let slot = choose_slot(headers, &req.model, fast, &req.messages);
            let priority = resolve_priority(headers, &slot, &req.model, fast);
            (priority, resolve_reasoning_effort(&req, &slot))
        };
        let none = HeaderMap::new();
        let msgs = r#""messages":[{"role":"user","content":"hi"}]"#;
        assert_eq!(lane(&none, &format!(r#"{{"model":"m",{msgs}}}"#)), (0, "high".into()));
        assert_eq!(lane(&none, &format!(r#"{{"model":"m-fast",{msgs}}}"#)), (1, "low".into()));
        assert_eq!(lane(&none, &format!(r#"{{"model":"m","fast_lane":true,{msgs}}}"#)), (1, "low".into()));
        assert_eq!(lane(&none, &format!(r#"{{"model":"m","fast_lane":false,{msgs}}}"#)), (0, "high".into()));

        let mut high = HeaderMap::new();
        high.insert("x-priority", HeaderValue::from_static("high"));
        assert_eq!(lane(&high, &format!(r#"{{"model":"m",{msgs}}}"#)), (1, "high".into()));
        let mut low = HeaderMap::new();
        low.insert("x-priority", HeaderValue::from_static("low"));
        assert_eq!(lane(&low, &format!(r#"{{"model":"m-fast",{msgs}}}"#)), (0, "low".into()));
    }

    #[test]
    fn api_key_bearer_auth_enforces_constant_time_match() {
        let mut h = HeaderMap::new();
        assert!(check_api_auth(None, &h).is_ok());
        assert!(check_api_auth(Some("secret-123"), &h).is_err());

        h.insert(header::AUTHORIZATION, HeaderValue::from_static("Bearer wrong-key"));
        assert!(check_api_auth(Some("secret-123"), &h).is_err());

        h.insert(header::AUTHORIZATION, HeaderValue::from_static("Bearer secret-123"));
        assert!(check_api_auth(Some("secret-123"), &h).is_ok());
    }

    #[test]
    fn tool_choice_is_understood_or_refused() {
        use serde_json::json;
        let named = |n: &str| json!({"type": "function", "function": {"name": n}});
        let tools = callable_tools(vec![named("read"), json!({"name": "user"}), named("write")]).unwrap();
        assert_eq!(tools, [named("read"), named("write")]);
        let parse = |c: serde_json::Value| parse_tool_choice(Some(&c), &tools);
        assert_eq!(parse_tool_choice(None, &[]), Ok(ToolChoice::Auto));
        for (choice, want) in [
            (json!(null), ToolChoice::Auto),
            (json!("auto"), ToolChoice::Auto),
            (json!("none"), ToolChoice::None),
            (json!({"type": "none"}), ToolChoice::None),
            (json!("required"), ToolChoice::Required),
            (named("read"), ToolChoice::Named("read".into())),
            (json!({"type": "function", "name": "read"}), ToolChoice::Named("read".into())),
        ] {
            assert_eq!(parse(choice.clone()), Ok(want), "{choice}");
        }
        for bad in [
            named("open"), named(""), named("user"), json!("read"), json!("function"), json!(""), json!(1),
            json!({"type": "function"}), json!({"type": "allowed_tools"}), json!({}), json!(["auto"]),
        ] {
            assert!(parse(bad.clone()).is_err(), "{bad}");
        }
        // With a single tool to choose from, "required" names it.
        let only = callable_tools(vec![named("self"), named("read"), named("commentary")]).unwrap();
        assert_eq!(parse_tool_choice(Some(&json!("required")), &only), Ok(ToolChoice::Named("read".into())));
        assert!(parse_tool_choice(Some(&json!("required")), &[]).is_err());
        for nameless in [json!({"type": "function", "function": {}}), named(""), named(" "), json!({"type": "web_search"})] {
            let why = callable_tools(vec![named("read"), nameless]).unwrap_err();
            assert!(why.contains("tools[1]"), "{why}");
        }
    }

    #[test]
    fn secrets_are_trimmed_and_errors_are_classified() {
        assert_eq!(clean_secret(Some(" key\n".into())).as_deref(), Some("key"));
        assert_eq!(clean_secret(Some(" \n".into())), None);
        assert_eq!(classify_error(SHUTDOWN_MESSAGE).0, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(classify_error("invalid image: failed to decode it").0, StatusCode::BAD_REQUEST);
        assert_eq!(classify_error("internal error: positions 1..2").0, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(classify_ingest_error("speech-to-text request failed").0, StatusCode::BAD_GATEWAY);
        assert_eq!(classify_ingest_error("ffprobe returned no video stream").0, StatusCode::BAD_REQUEST);
    }

    #[test]
    fn shutdown_fits_in_the_container_grace_period() {
        assert!(SHUTDOWN_GRACE + SHUTDOWN_SAVE < Duration::from_secs(30));
    }

    #[tokio::test]
    async fn strict_schemas_are_closed_and_others_follow_the_standard() {
        for (strict, extra_allowed) in [(true, false), (false, true)] {
            let rf = serde_json::json!({
                "type": "json_schema",
                "json_schema": { "name": "x", "strict": strict, "schema": {
                    "type": "object", "properties": { "a": { "type": "integer" } }
                }}
            });
            let schema = build_response_format_instruction(Some(&rf)).await.unwrap().3.unwrap();
            let mut fsm = glimmer_core::json_fsm::JsonFsm::from_schema(schema);
            assert_eq!(fsm.advance_bytes(br#"{"b": 1}"#), extra_allowed, "strict = {strict}");
        }
        // The schema that used to crash the server.
        let looped = serde_json::json!({
            "type": "json_schema",
            "json_schema": { "name": "x", "schema": { "anyOf": [{ "$ref": "#" }, { "type": "string" }] } }
        });
        assert!(build_response_format_instruction(Some(&looped)).await.is_err());
    }

    #[tokio::test]
    async fn invalid_json_schema_returns_err_for_http_400() {
        let impossible = serde_json::json!({
            "type": "json_schema",
            "json_schema": {
                "name": "bad",
                "schema": {
                    "type": "object",
                    "properties": { "a": { "type": "string" } },
                    "required": ["missing_key"],
                    "additionalProperties": false
                }
            }
        });
        let res = build_response_format_instruction(Some(&impossible)).await;
        assert!(res.is_err(), "unsatisfiable schema must return Err -> HTTP 400");
    }
}
