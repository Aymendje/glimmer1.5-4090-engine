use crate::scheduler::{JobEvent, JobRequest, SchedulerCmd, SchedulerHandle};
use crate::CancelOnDrop;
use anyhow::{bail, ensure, Context, Result};
use axum::{
    body::Bytes,
    extract::{
        ws::{Message, WebSocket, WebSocketUpgrade},
        Path, Query, State,
    },
    http::{header, HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use base64::Engine as _;
use futures_util::{SinkExt, StreamExt};
use glimmer_core::json_schema::CompiledSchema;
use glimmer_core::tokenizer::{ChatMessage, StreamDelta};
use glimmer_runtime::{decode_image, EncodedMediaChunk, SampleParams};
use serde::{Deserialize, Deserializer, Serialize};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock, Weak};
use std::time::{Duration, Instant};
use tokio::sync::{mpsc, oneshot, Notify, Semaphore};

const MAX_FRAME_BYTES: usize = 16 * 1024 * 1024; // 16 MiB hard cap per frame
const THUMB_W: usize = 64;
const THUMB_H: usize = 36;
const TILE_COLS: usize = 8;
const TILE_ROWS: usize = 6;
const DEFAULT_SYSTEM_PROMPT: &str = "You are a real-time live vision monitor observing a continuous stream of frames ordered chronologically from oldest to newest. Focus on what changed in the newest frame compared to earlier frames, answer accurately, and be concise.";
const DEFAULT_WATCH_PROMPT: &str = "Inspect the newest live frame in context of prior frames. Return a JSON object with keys: \"detected\" (boolean: true only if a notable event, person, object change, alert, or actionable item is present), \"summary\" (one concise sentence describing the current scene or change), \"objects\" (array of notable objects/elements), and \"actions\" (array of suggested actions, empty if none).";

/// Messages waiting to be sent to one WebSocket client. When it is full, producers wait, so a slow
/// client slows down its own stream instead of using up memory.
const OUTGOING_QUEUE: usize = 256;
/// A client that accepts nothing for this long is treated as gone.
const SEND_TIMEOUT: Duration = Duration::from_secs(30);
/// Queries running or waiting per session. They run one at a time.
const MAX_QUERIES: usize = 4;

static STREAM_SEQ: AtomicU64 = AtomicU64::new(1);
static CONNECTION_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StreamMode {
    /// Encode changed frames into rolling memory AND automatically run watch_prompt on changes.
    Watch,
    /// Encode changed frames silently into rolling DDR4 memory (0 LLM decode until queried!).
    Memory,
    /// Hold only latest raw frame in RAM (0% GPU!) until an explicit query arrives.
    OnDemand,
}

impl Default for StreamMode {
    fn default() -> Self {
        Self::Watch
    }
}

/// Whether the model may call tools. A stream can't make it call one, so there are no other choices.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StreamToolChoice {
    #[default]
    Auto,
    None,
}

impl StreamToolChoice {
    fn read(choice: &serde_json::Value) -> Result<Self> {
        match choice.as_str().or_else(|| choice.get("type")?.as_str()) {
            Some("auto") => Ok(Self::Auto),
            Some("none") => Ok(Self::None),
            _ => bail!("invalid tool_choice: vision streams support \"auto\" and \"none\", not {choice}"),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StreamConfig {
    #[serde(default)]
    pub mode: StreamMode,
    #[serde(default = "default_system_prompt")]
    pub system_prompt: String,
    #[serde(default = "default_watch_prompt")]
    pub watch_prompt: String,
    #[serde(default)]
    pub response_format: Option<serde_json::Value>,
    #[serde(default)]
    pub tools: Option<Vec<serde_json::Value>>,
    /// Applies to the watch prompt, and to every query that doesn't have its own.
    #[serde(default)]
    pub tool_choice: StreamToolChoice,
    /// `false` allows one tool call per reply at most. Queries inherit it like `tool_choice`.
    #[serde(default = "default_parallel_tool_calls")]
    pub parallel_tool_calls: bool,
    /// Vision token budget per encoded frame (`64..=4096`; default `512` for fast camera/screen push).
    #[serde(default = "default_max_vision_tokens")]
    pub max_vision_tokens: usize,
    /// When true, encodes `(prev_rgb, curr_rgb)` via Muse Glimmer's native 2-frame temporal video pool.
    #[serde(default)]
    pub temporal_pair: bool,
    /// Rolling visual history cap (`1..=24`; uses 2-tier hysteresis trim for max Radix KV cache hits!).
    #[serde(default = "default_max_history_frames")]
    pub max_history_frames: usize,
    /// CPU motion/UI tile-diff threshold (`0.0..=1.0`; `0.0` encodes every frame subject to min_interval_ms).
    #[serde(default = "default_change_threshold")]
    pub change_threshold: f32,
    /// Minimum milliseconds between GPU encodes (`0..=60000`; default `500` ms).
    #[serde(default = "default_min_interval_ms")]
    pub min_interval_ms: u64,
    /// Optional forced periodic check interval in ms even on static scenes (`0` = disabled).
    #[serde(default)]
    pub heartbeat_ms: u64,
    /// Optional normalized ROI crop `[x, y, w, h]` in `[0.0, 1.0]`.
    #[serde(default)]
    pub roi: Option<[f32; 4]>,
    #[serde(default = "default_max_tokens")]
    pub max_tokens: usize,
    #[serde(default)]
    pub temperature: f32,
    #[serde(default = "default_effort")]
    pub reasoning_effort: String,
    /// The client has set `reasoning_effort` itself.
    #[serde(skip)]
    effort_chosen: bool,
    #[serde(default)]
    pub emit_skipped: bool,
    /// Seconds to retain session history in DDR4 after WS disconnects or HTTP inactivity (default 60s).
    #[serde(default = "default_keep_alive_secs")]
    pub keep_alive_secs: u64,
}

fn default_system_prompt() -> String {
    DEFAULT_SYSTEM_PROMPT.to_string()
}
fn default_watch_prompt() -> String {
    DEFAULT_WATCH_PROMPT.to_string()
}
fn default_parallel_tool_calls() -> bool {
    true
}
fn default_max_vision_tokens() -> usize {
    512
}
fn default_max_history_frames() -> usize {
    8
}
fn default_change_threshold() -> f32 {
    0.04
}
fn default_min_interval_ms() -> u64 {
    500
}
fn default_max_tokens() -> usize {
    256
}
fn default_effort() -> String {
    "off".to_string()
}
fn default_keep_alive_secs() -> u64 {
    60
}

impl Default for StreamConfig {
    fn default() -> Self {
        Self {
            mode: StreamMode::Watch,
            system_prompt: default_system_prompt(),
            watch_prompt: default_watch_prompt(),
            response_format: Some(serde_json::json!({"type": "json_object"})),
            tools: None,
            tool_choice: StreamToolChoice::Auto,
            parallel_tool_calls: default_parallel_tool_calls(),
            max_vision_tokens: default_max_vision_tokens(),
            temporal_pair: false,
            max_history_frames: default_max_history_frames(),
            change_threshold: default_change_threshold(),
            min_interval_ms: default_min_interval_ms(),
            heartbeat_ms: 0,
            roi: None,
            max_tokens: default_max_tokens(),
            temperature: 0.0,
            reasoning_effort: default_effort(),
            effort_chosen: false,
            emit_skipped: false,
            keep_alive_secs: default_keep_alive_secs(),
        }
    }
}

/// Tells `"roi": null` (clear it) apart from a missing `roi` (leave it alone).
fn present<'de, D, T>(d: D) -> std::result::Result<Option<Option<T>>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    Option::deserialize(d).map(Some)
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct StreamConfigPatch {
    #[allow(dead_code)]
    pub session_id: Option<String>,
    pub mode: Option<StreamMode>,
    pub system_prompt: Option<String>,
    pub watch_prompt: Option<String>,
    #[serde(default, deserialize_with = "present")]
    pub response_format: Option<Option<serde_json::Value>>,
    #[serde(default, deserialize_with = "present")]
    pub tools: Option<Option<Vec<serde_json::Value>>>,
    #[serde(default, deserialize_with = "present")]
    pub tool_choice: Option<Option<serde_json::Value>>,
    pub parallel_tool_calls: Option<bool>,
    pub max_vision_tokens: Option<usize>,
    pub temporal_pair: Option<bool>,
    pub max_history_frames: Option<usize>,
    pub change_threshold: Option<f32>,
    pub min_interval_ms: Option<u64>,
    pub heartbeat_ms: Option<u64>,
    #[serde(default, deserialize_with = "present")]
    pub roi: Option<Option<[f32; 4]>>,
    pub max_tokens: Option<usize>,
    pub temperature: Option<f32>,
    pub reasoning_effort: Option<String>,
    pub emit_skipped: Option<bool>,
    pub keep_alive_secs: Option<u64>,
}

/// Validate and sanitize normalized ROI `[x, y, w, h]` without ever panicking on `min > max`.
pub fn validate_and_sanitize_roi(roi: [f32; 4]) -> Result<[f32; 4]> {
    let [x, y, w, h] = roi;
    ensure!(
        x.is_finite() && y.is_finite() && w.is_finite() && h.is_finite(),
        "roi values must be finite numbers"
    );
    ensure!(
        (0.0..1.0).contains(&x) && (0.0..1.0).contains(&y),
        "roi origin (x={x}, y={y}) must satisfy 0.0 <= x,y < 1.0"
    );
    ensure!(
        w > 0.0 && h > 0.0,
        "roi dimensions (w={w}, h={h}) must be strictly positive"
    );
    let max_w = 1.0 - x;
    let max_h = 1.0 - y;
    let cw = w.min(max_w);
    let ch = h.min(max_h);
    ensure!(
        cw >= 1e-4 && ch >= 1e-4,
        "roi crop area ({cw}x{ch}) is empty"
    );
    Ok([x, y, cw, ch])
}

impl StreamConfig {
    pub fn sanitize(&mut self) {
        self.max_vision_tokens = self.max_vision_tokens.clamp(64, 4096);
        self.max_history_frames = self.max_history_frames.clamp(1, 24);
        self.change_threshold = if self.change_threshold.is_finite() {
            self.change_threshold.clamp(0.0, 1.0)
        } else {
            default_change_threshold()
        };
        self.min_interval_ms = self.min_interval_ms.min(60_000);
        self.max_tokens = self.max_tokens.clamp(16, 2048);
        self.temperature = if self.temperature.is_finite() {
            self.temperature.clamp(0.0, 2.0)
        } else {
            0.0
        };
        self.keep_alive_secs = self.keep_alive_secs.min(3600);
        if let Some(r) = self.roi {
            self.roi = validate_and_sanitize_roi(r).ok();
        }
    }

    pub fn apply_patch(&mut self, p: StreamConfigPatch) -> Result<()> {
        // Validate fallible inputs BEFORE mutating existing config!
        let validated_roi = match p.roi {
            Some(Some(r)) => Some(Some(validate_and_sanitize_roi(r)?)),
            Some(None) => Some(None),
            None => None,
        };
        if let Some(rf) = &p.response_format {
            parse_stream_response_format(rf.as_ref())?;
        }
        let tools = p.tools.map(checked_tools).transpose()?;
        let tool_choice = match p.tool_choice {
            Some(Some(choice)) => Some(StreamToolChoice::read(&choice)?),
            Some(None) => Some(StreamToolChoice::Auto),
            None => None,
        };
        if let Some(v) = p.change_threshold {
            ensure!(v.is_finite(), "change_threshold must be finite");
        }
        if let Some(v) = p.temperature {
            ensure!(v.is_finite(), "temperature must be finite");
        }
        if let Some(v) = p.mode {
            self.mode = v;
        }
        if let Some(v) = p.system_prompt {
            self.system_prompt = v;
        }
        if let Some(v) = p.watch_prompt {
            self.watch_prompt = v;
        }
        if let Some(v) = p.response_format {
            self.response_format = v;
        }
        if let Some(v) = tools {
            self.tools = v;
        }
        if let Some(v) = tool_choice {
            self.tool_choice = v;
        }
        if let Some(v) = p.parallel_tool_calls {
            self.parallel_tool_calls = v;
        }
        if let Some(v) = p.max_vision_tokens {
            self.max_vision_tokens = v;
        }
        if let Some(v) = p.temporal_pair {
            self.temporal_pair = v;
        }
        if let Some(v) = p.max_history_frames {
            self.max_history_frames = v;
        }
        if let Some(v) = p.change_threshold {
            self.change_threshold = v;
        }
        if let Some(v) = p.min_interval_ms {
            self.min_interval_ms = v;
        }
        if let Some(v) = p.heartbeat_ms {
            self.heartbeat_ms = v;
        }
        if let Some(v) = validated_roi {
            self.roi = v;
        }
        if let Some(v) = p.max_tokens {
            self.max_tokens = v;
        }
        if let Some(v) = p.temperature {
            self.temperature = v;
        }
        if let Some(v) = p.reasoning_effort {
            self.reasoning_effort = v;
            self.effort_chosen = true;
        }
        if let Some(v) = p.emit_skipped {
            self.emit_skipped = v;
        }
        if let Some(v) = p.keep_alive_secs {
            self.keep_alive_secs = v;
        }
        self.sanitize();
        Ok(())
    }

    /// Without reasoning the model only claims to have used a tool. So unless the client has chosen, it thinks
    /// briefly if there are any.
    fn effort(&self, tools: Option<&[serde_json::Value]>) -> &str {
        if self.effort_chosen || tools.is_none_or(<[_]>::is_empty) { &self.reasoning_effort } else { "low" }
    }
}

#[derive(Clone)]
struct EncodedFrameEntry {
    frame_index: u64,
    ts_s: f64,
    is_video_pair: bool,
    chunk: EncodedMediaChunk,
}

#[derive(Clone)]
struct RawFrame {
    rgb: Vec<u8>,
    width: u32,
    height: u32,
    thumb: Vec<u8>, // THUMB_W * THUMB_H * 3
    content_hash: u64,
    ts_s: f64,
    force: bool,
    seq: u64,
    clear_gen: u64,
}

struct SessionInner {
    config: StreamConfig,
    created_at: Instant,
    last_activity: Instant,
    last_encode_at: Option<Instant>,
    last_watch_at: Option<Instant>,
    clear_gen: u64,
    query_flags: Vec<Weak<AtomicBool>>,
    next_frame_seq: u64,
    // Set before decode/encode and cleared on publication under the operation lock.
    // A failed submission must not silently fall back to an older image.
    frame_failed: bool,
    history: VecDeque<EncodedFrameEntry>,
    last_encoded_thumb: Option<Vec<u8>>,
    last_encoded_rgb: Option<(Vec<u8>, u32, u32)>,
    /// Freshest decoded raw frame (used by OnDemand mode & flushing before ad-hoc queries).
    latest_unencoded: Option<RawFrame>,
    frames_received: u64,
    frames_encoded: u64,
    frames_skipped: u64,
    events_emitted: u64,
    queries_served: u64,
    last_event: Option<serde_json::Value>,
}

impl SessionInner {
    fn configure(&mut self, patch: StreamConfigPatch) -> Result<StreamConfig> {
        let roi = self.config.roi;
        self.config.apply_patch(patch)?;
        if self.config.roi != roi {
            // The last frame showed a different area, so comparing with it would mean nothing.
            self.last_encoded_thumb = None;
            self.last_encoded_rgb = None;
        }
        self.last_activity = Instant::now();
        Ok(self.config.clone())
    }
}

/// One WebSocket client. Each has its own flag and signals: when a camera reconnects, the server often
/// notices the old connection's end only afterwards, and its cleanup must not touch the new one.
struct Connection {
    id: u64,
    /// Cancels this connection's watch and query jobs.
    cancel: Arc<AtomicBool>,
    frame_ready: Notify,
    /// Asks the connection to close, because its session was deleted or the server is stopping.
    close: Notify,
}

/// Encoded image bytes as they arrived. Base64 is decoded off the network threads.
#[derive(Debug, PartialEq)]
enum FrameData {
    Binary(Vec<u8>),
    Base64(String),
}

impl FrameData {
    fn into_bytes(self) -> Result<Vec<u8>> {
        let text = match self {
            Self::Binary(b) => return Ok(b),
            Self::Base64(t) => t,
        };
        // Accept both plain base64 and `data:image/...;base64,...`.
        let body = text.split_once(',').map_or(text.as_str(), |(_, b)| b);
        ensure!(body.len() <= MAX_FRAME_BYTES / 3 * 4 + 1024, "frame exceeds {} MiB limit", MAX_FRAME_BYTES >> 20);
        let clean: String = body.chars().filter(|c| !c.is_whitespace()).collect();
        base64::engine::general_purpose::STANDARD.decode(clean).context("invalid base64 frame")
    }
}

struct PendingFrame {
    /// Connection that pushed the frame and gets the results.
    connection: u64,
    data: FrameData,
    ts_s: Option<f64>,
    force: bool,
    clear_gen: u64,
}

pub struct StreamSession {
    pub id: String,
    inner: Mutex<SessionInner>,
    /// Latest-frame-wins single pending slot.
    pending_raw: Mutex<Option<PendingFrame>>,
    /// Serializes GPU encode / watch / query operations on this session cleanly.
    op_lock: Semaphore,
    query_slots: Semaphore,
    connections: Mutex<Vec<Arc<Connection>>>,
    /// Cancel flags of all jobs running for this session, including those started over HTTP.
    jobs: Mutex<Vec<Weak<AtomicBool>>>,
}

impl StreamSession {
    /// Atomically clear session history + pending frame and bump `clear_gen` so any in-flight
    /// frame decode/encode/watch from before `clear` is discarded cleanly on completion.
    pub fn clear_history(&self) {
        let mut st = self.inner.lock().unwrap();
        st.clear_gen = st.clear_gen.wrapping_add(1);
        for flag in st.query_flags.drain(..).filter_map(|f| f.upgrade()) {
            flag.store(true, Ordering::Release);
        }
        st.frame_failed = false;
        st.history.clear();
        st.last_encoded_thumb = None;
        st.last_encoded_rgb = None;
        st.latest_unencoded = None;
        st.last_event = None;
        st.last_activity = Instant::now();
        *self.pending_raw.lock().unwrap() = None;
    }

    /// A new cancel flag that is also set when the session is deleted.
    fn new_cancel_flag(&self) -> Arc<AtomicBool> {
        let flag = Arc::new(AtomicBool::new(false));
        let mut jobs = self.jobs.lock().unwrap();
        jobs.retain(|j| j.strong_count() > 0);
        jobs.push(Arc::downgrade(&flag));
        flag
    }

    // Register at receipt, before spawning a query. Clear must also cover queued requests.
    fn query_flag(&self) -> Arc<AtomicBool> {
        let mut state = self.inner.lock().unwrap();
        let flag = self.new_cancel_flag();
        state.query_flags.retain(|f| f.strong_count() > 0);
        state.query_flags.push(Arc::downgrade(&flag));
        flag
    }

    fn connect(&self) -> Arc<Connection> {
        let conn = Arc::new(Connection {
            id: CONNECTION_SEQ.fetch_add(1, Ordering::Relaxed),
            cancel: self.new_cancel_flag(),
            frame_ready: Notify::new(),
            close: Notify::new(),
        });
        self.connections.lock().unwrap().push(Arc::clone(&conn));
        self.inner.lock().unwrap().last_activity = Instant::now();
        conn
    }

    /// Forget `conn` and stop its work. Returns how many connections remain.
    fn disconnect(&self, conn: &Connection) -> usize {
        conn.cancel.store(true, Ordering::Relaxed);
        let remaining = {
            let mut all = self.connections.lock().unwrap();
            all.retain(|c| c.id != conn.id);
            all.len()
        };
        self.inner.lock().unwrap().last_activity = Instant::now();
        remaining
    }

    /// Stop everything: running jobs and open connections.
    fn close(&self) {
        for job in self.jobs.lock().unwrap().iter().filter_map(Weak::upgrade) {
            job.store(true, Ordering::Relaxed);
        }
        for conn in self.connections.lock().unwrap().iter() {
            conn.close.notify_one();
        }
    }

    fn push_frame(&self, conn: &Connection, data: FrameData, ts_s: Option<f64>, force: bool) {
        let st = self.inner.lock().unwrap();
        let clear_gen = st.clear_gen;
        *self.pending_raw.lock().unwrap() =
            Some(PendingFrame { connection: conn.id, data, ts_s, force, clear_gen });
        conn.frame_ready.notify_one();
    }

    /// The waiting frame, if `conn` pushed it.
    fn take_frame(&self, conn: &Connection) -> Option<PendingFrame> {
        self.pending_raw.lock().unwrap().take_if(|f| f.connection == conn.id)
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct StreamSessionSummary {
    pub session_id: String,
    pub mode: StreamMode,
    pub ws_connected: bool,
    pub max_vision_tokens: usize,
    pub temporal_pair: bool,
    pub max_history_frames: usize,
    pub change_threshold: f32,
    pub history_frames: usize,
    pub has_unencoded_frame: bool,
    pub frames_received: u64,
    pub frames_encoded: u64,
    pub frames_skipped: u64,
    pub events_emitted: u64,
    pub queries_served: u64,
    pub idle_ms: u64,
    pub last_event: Option<serde_json::Value>,
}

pub struct StreamMetrics {
    pub frames_received_total: AtomicU64,
    pub frames_encoded_total: AtomicU64,
    pub frames_skipped_total: AtomicU64,
    pub events_emitted_total: AtomicU64,
    pub queries_total: AtomicU64,
}

impl Default for StreamMetrics {
    fn default() -> Self {
        Self {
            frames_received_total: AtomicU64::new(0),
            frames_encoded_total: AtomicU64::new(0),
            frames_skipped_total: AtomicU64::new(0),
            events_emitted_total: AtomicU64::new(0),
            queries_total: AtomicU64::new(0),
        }
    }
}

pub struct StreamRegistry {
    sessions: RwLock<HashMap<String, Arc<StreamSession>>>,
    max_sessions: usize,
    /// Optional Bearer auth key (`GLIMMER_STREAM_API_KEY`).
    /// When unset, endpoints assume trusted local/private network isolation (`127.0.0.1:8080`).
    /// Set `GLIMMER_STREAM_API_KEY` if exposing beyond trusted local harnesses.
    api_key: Option<String>,
    /// Web pages that may use the endpoints without a key (`GLIMMER_ALLOWED_ORIGINS`, `*` for all).
    allowed_origins: Vec<String>,
    pub metrics: StreamMetrics,
}

/// Whether an `Origin` header names a page on this machine. Such pages are the user's own.
fn is_loopback_origin(origin: &str) -> bool {
    let Some((_, authority)) = origin.split_once("://") else { return false };
    let host = match authority.strip_prefix('[') {
        Some(v6) => v6.split(']').next().unwrap_or(""),
        None => authority.split(':').next().unwrap_or(""),
    };
    host == "localhost" || host.parse::<std::net::IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

impl StreamRegistry {
    pub fn new(max_sessions: usize, api_key: Option<String>, allowed_origins: Vec<String>) -> Self {
        Self {
            sessions: RwLock::new(HashMap::new()),
            max_sessions: max_sessions.clamp(1, 64),
            api_key: api_key.filter(|k| !k.trim().is_empty()),
            allowed_origins,
            metrics: StreamMetrics::default(),
        }
    }

    pub fn active_count(&self) -> usize {
        self.reap_expired();
        self.sessions.read().map(|m| m.len()).unwrap_or(0)
    }

    /// Decide whether a request may use the stream endpoints, or build the refusal.
    pub fn authorize(&self, headers: &HeaderMap, query_token: Option<&str>) -> std::result::Result<(), Response> {
        if !self.check_auth(headers, query_token) {
            return Err(error_response(StatusCode::UNAUTHORIZED, "unauthorized"));
        }
        if !self.check_origin(headers) {
            return Err(error_response(
                StatusCode::FORBIDDEN,
                "this web page is not allowed to use vision streams; add its origin to GLIMMER_ALLOWED_ORIGINS",
            ));
        }
        Ok(())
    }

    /// Browsers let any page open a WebSocket to any address, including this machine, and always send
    /// the page's `Origin`. Without a key, that header is the only thing that tells a page the user
    /// happens to visit from their own tools, which don't send one.
    fn check_origin(&self, headers: &HeaderMap) -> bool {
        let Some(origin) = headers.get(header::ORIGIN) else { return true };
        if self.api_key.is_some() {
            return true; // the caller has just proved it knows the key
        }
        let Ok(origin) = origin.to_str() else { return false };
        let origin = origin.trim_end_matches('/').to_ascii_lowercase();
        is_loopback_origin(&origin) || self.allowed_origins.iter().any(|a| a == "*" || *a == origin)
    }

    fn check_auth(&self, headers: &HeaderMap, query_token: Option<&str>) -> bool {
        let Some(ref expected) = self.api_key else {
            return true;
        };
        let header_tok = headers
            .get(header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.strip_prefix("Bearer ").or_else(|| s.strip_prefix("bearer ")))
            .map(str::trim);
        let provided = header_tok.or(query_token);
        match provided {
            Some(tok) => constant_time_eq(tok.as_bytes(), expected.as_bytes()),
            None => false,
        }
    }

    pub fn reap_expired(&self) {
        let now = Instant::now();
        if let Ok(mut map) = self.sessions.write() {
            map.retain(|_, sess| {
                if !sess.connections.lock().unwrap().is_empty() {
                    return true;
                }
                let st = sess.inner.lock().unwrap();
                let ttl = Duration::from_secs(st.config.keep_alive_secs);
                now.saturating_duration_since(st.last_activity) <= ttl
            });
        }
    }

    pub fn get(&self, id: &str) -> Option<Arc<StreamSession>> {
        self.reap_expired();
        self.sessions.read().ok()?.get(id).cloned()
    }

    pub fn get_or_create(&self, requested_id: Option<&str>) -> Result<Arc<StreamSession>> {
        self.reap_expired();
        let id = match requested_id {
            Some(s) if !s.is_empty() => {
                validate_session_id(s)?;
                s.to_string()
            }
            _ => format!("stream-{}", STREAM_SEQ.fetch_add(1, Ordering::Relaxed)),
        };

        let mut map = self.sessions.write().unwrap();
        if let Some(existing) = map.get(&id) {
            existing.inner.lock().unwrap().last_activity = Instant::now();
            return Ok(Arc::clone(existing));
        }

        ensure!(
            map.len() < self.max_sessions,
            "maximum active vision streams reached ({})",
            self.max_sessions
        );
        let now = Instant::now();
        let sess = Arc::new(StreamSession {
            id: id.clone(),
            inner: Mutex::new(SessionInner {
                config: StreamConfig::default(),
                created_at: now,
                last_activity: now,
                last_encode_at: None,
                last_watch_at: None,
                clear_gen: 0,
                query_flags: Vec::new(),
                frame_failed: false,
                next_frame_seq: 1,
                history: VecDeque::with_capacity(16),
                last_encoded_thumb: None,
                last_encoded_rgb: None,
                latest_unencoded: None,
                frames_received: 0,
                frames_encoded: 0,
                frames_skipped: 0,
                events_emitted: 0,
                queries_served: 0,
                last_event: None,
            }),
            pending_raw: Mutex::new(None),
            op_lock: Semaphore::new(1),
            query_slots: Semaphore::new(MAX_QUERIES),
            connections: Mutex::new(Vec::new()),
            jobs: Mutex::new(Vec::new()),
        });
        map.insert(id, Arc::clone(&sess));
        Ok(sess)
    }

    pub fn remove(&self, id: &str) -> bool {
        let removed = self.sessions.write().unwrap().remove(id);
        if let Some(sess) = &removed {
            sess.close();
        }
        removed.is_some()
    }

    /// Remove `sess` unless it has been replaced or reconnected to in the meantime.
    fn remove_if_unused(&self, sess: &Arc<StreamSession>) {
        let mut map = self.sessions.write().unwrap();
        let current = map.get(&sess.id).is_some_and(|s| Arc::ptr_eq(s, sess));
        if current && sess.connections.lock().unwrap().is_empty() {
            map.remove(&sess.id);
        }
    }

    /// Close every session (server shutdown).
    pub fn close_all(&self) {
        for (_, sess) in self.sessions.write().unwrap().drain() {
            sess.close();
        }
    }

    pub fn list_summaries(&self) -> Vec<StreamSessionSummary> {
        self.reap_expired();
        let now = Instant::now();
        let map = self.sessions.read().unwrap();
        let mut out = Vec::with_capacity(map.len());
        for sess in map.values() {
            let st = sess.inner.lock().unwrap();
            out.push(StreamSessionSummary {
                session_id: sess.id.clone(),
                mode: st.config.mode,
                ws_connected: !sess.connections.lock().unwrap().is_empty(),
                max_vision_tokens: st.config.max_vision_tokens,
                temporal_pair: st.config.temporal_pair,
                max_history_frames: st.config.max_history_frames,
                change_threshold: st.config.change_threshold,
                history_frames: st.history.len(),
                has_unencoded_frame: st.latest_unencoded.is_some(),
                frames_received: st.frames_received,
                frames_encoded: st.frames_encoded,
                frames_skipped: st.frames_skipped,
                events_emitted: st.events_emitted,
                queries_served: st.queries_served,
                idle_ms: now.saturating_duration_since(st.last_activity).as_millis() as u64,
                last_event: st.last_event.clone(),
            });
        }
        out.sort_by(|a, b| a.session_id.cmp(&b.session_id));
        out
    }
}

fn error_response(status: StatusCode, msg: impl std::fmt::Display) -> Response {
    (status, Json(serde_json::json!({ "error": msg.to_string() }))).into_response()
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn validate_session_id(id: &str) -> Result<()> {
    ensure!(
        !id.is_empty() && id.len() <= 64,
        "session_id must be 1..=64 characters"
    );
    ensure!(
        id.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_' || b == b'.'),
        "session_id may only contain ASCII letters, digits, '-', '_', '.'"
    );
    ensure!(
        !id.contains(".."),
        "session_id must not contain '..'"
    );
    Ok(())
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Decode JPEG/PNG/WebP/BMP/GIF in-process, apply optional normalized ROI crop,
/// and build a fast 64x36 RGB thumbnail for `< 1 ms` global + 8x6 tile-grid change detection!
fn decode_frame_blocking(
    data: FrameData,
    roi: Option<[f32; 4]>,
    ts_s: f64,
    force: bool,
    seq: u64,
    clear_gen: u64,
) -> Result<RawFrame> {
    let bytes = data.into_bytes()?;
    ensure!(
        !bytes.is_empty() && bytes.len() <= MAX_FRAME_BYTES,
        "frame payload size {} outside 1..={MAX_FRAME_BYTES} bytes",
        bytes.len()
    );
    let mut img = decode_image(&bytes)?;
    ensure!(
        img.width() >= 16 && img.height() >= 16,
        "frame dimensions {}x{} too small",
        img.width(),
        img.height()
    );
    if let Some([rx, ry, rw, rh]) = roi {
        let [rx, ry, rw, rh] = validate_and_sanitize_roi([rx, ry, rw, rh])?;
        let w = img.width();
        let h = img.height();
        let cx = ((rx * w as f32).round() as u32).min(w.saturating_sub(16));
        let cy = ((ry * h as f32).round() as u32).min(h.saturating_sub(16));
        let max_cw = (w - cx).max(16);
        let max_ch = (h - cy).max(16);
        let cw = ((rw * w as f32).round() as u32).clamp(16, max_cw);
        let ch = ((rh * h as f32).round() as u32).clamp(16, max_ch);
        img = img.crop_imm(cx, cy, cw, ch);
    }
    let rgb_img = img.to_rgb8();
    let width = rgb_img.width();
    let height = rgb_img.height();
    ensure!(width >= 16 && height >= 16, "frame dimensions {width}x{height} too small");
    let rgb = rgb_img.into_raw();

    // Fast nearest-neighbor downsample to 64x36 RGB thumbnail (< 0.1 ms on CPU!)
    let mut thumb = vec![0u8; THUMB_W * THUMB_H * 3];
    let w_us = width as usize;
    let h_us = height as usize;
    for ty in 0..THUMB_H {
        let sy = (ty * h_us + h_us / 2) / THUMB_H;
        let sy = sy.min(h_us - 1);
        for tx in 0..THUMB_W {
            let sx = (tx * w_us + w_us / 2) / THUMB_W;
            let sx = sx.min(w_us - 1);
            let src_off = (sy * w_us + sx) * 3;
            let dst_off = (ty * THUMB_W + tx) * 3;
            thumb[dst_off] = rgb[src_off];
            thumb[dst_off + 1] = rgb[src_off + 1];
            thumb[dst_off + 2] = rgb[src_off + 2];
        }
    }

    let content_hash = if roi.is_some() {
        fnv1a_64(&rgb)
    } else {
        fnv1a_64(&bytes)
    };
    Ok(RawFrame {
        rgb,
        width,
        height,
        thumb,
        content_hash,
        ts_s,
        force,
        seq,
        clear_gen,
    })
}

/// Returns `(effective_change, global_mad, tile_max_mad)` in `[0.0, 1.0]`.
/// Tile-grid max catches localized UI popups / terminal errors / porch visitors that global MAD misses!
fn compute_change_scores(prev: &[u8], curr: &[u8]) -> (f32, f32, f32) {
    if prev.len() != curr.len() || prev.len() != THUMB_W * THUMB_H * 3 {
        return (1.0, 1.0, 1.0);
    }
    let mut total_abs: u64 = 0;
    let mut tile_sums = [0u64; TILE_COLS * TILE_ROWS];
    let tile_w = THUMB_W / TILE_COLS; // 8
    let tile_h = THUMB_H / TILE_ROWS; // 6

    for y in 0..THUMB_H {
        let tr = y / tile_h;
        for x in 0..THUMB_W {
            let tc = x / tile_w;
            let off = (y * THUMB_W + x) * 3;
            let d = (prev[off] as i32 - curr[off] as i32).unsigned_abs() as u64
                + (prev[off + 1] as i32 - curr[off + 1] as i32).unsigned_abs() as u64
                + (prev[off + 2] as i32 - curr[off + 2] as i32).unsigned_abs() as u64;
            total_abs += d;
            tile_sums[tr * TILE_COLS + tc] += d;
        }
    }
    let global_mad = (total_abs as f64 / ((THUMB_W * THUMB_H * 3) as f64 * 255.0)) as f32;
    let tile_denom = (tile_w * tile_h * 3) as f64 * 255.0;
    let mut tile_max: f32 = 0.0;
    for &ts in &tile_sums {
        let m = (ts as f64 / tile_denom) as f32;
        if m > tile_max {
            tile_max = m;
        }
    }
    let effective = global_mad.max(tile_max * 0.55);
    (effective, global_mad, tile_max)
}

fn parse_stream_response_format(
    rf: Option<&serde_json::Value>,
) -> Result<(bool, bool, Option<Arc<CompiledSchema>>, Option<String>)> {
    let (instruction, json, object, schema) = crate::compile_response_format(rf)
        .map_err(anyhow::Error::msg)?;
    Ok((json, object, schema, instruction))
}

/// Build an immutable-prefix multimodal conversation from the session's rolling DDR4 frames so
/// `[system, frame_0..frame_(k-2)]` hits our Paged Radix KV Cache cleanly on every step & query!
fn build_stream_prompt_messages(
    system_prompt: &str,
    frames: &[EncodedFrameEntry],
    instruction: &str,
    current_ts_s: f64,
) -> (Vec<ChatMessage>, Vec<EncodedMediaChunk>) {
    let mut messages = Vec::with_capacity(2);
    if !system_prompt.trim().is_empty() {
        messages.push(ChatMessage {
            role: "system".to_string(),
            content: Some(serde_json::Value::String(system_prompt.to_string())),
            reasoning_content: None,
            name: None,
            tool_call_id: None,
            tool_calls: None,
        });
    }

    let mut parts = Vec::with_capacity(frames.len() * 2 + 1);
    let mut chunks = Vec::with_capacity(frames.len());
    let total_video = frames.iter().filter(|f| f.is_video_pair).count() as u64;
    let mut video_ci = 0u64;

    for (idx, f) in frames.iter().enumerate() {
        // Fixed monotonic label per frame -> 100% immutable token prefix -> Radix KV prefix hits!
        parts.push(serde_json::json!({
            "type": "text",
            "text": format!("\n[Frame #{} @ t={:.1}s]\n", f.frame_index, f.ts_s)
        }));
        if f.is_video_pair {
            parts.push(serde_json::json!({
                "type": "pre_encoded_video",
                "index": idx,
                "chunk": video_ci,
                "chunks": total_video.max(1),
                "time": format!("{:.1}", f.ts_s)
            }));
            video_ci += 1;
        } else {
            parts.push(serde_json::json!({
                "type": "pre_encoded_image",
                "index": idx
            }));
        }
        chunks.push(f.chunk.clone());
    }

    parts.push(serde_json::json!({
        "type": "text",
        "text": format!("\n[Live Time: t={current_ts_s:.1}s | {n} frame(s) in window]\n{instruction}", n = frames.len())
    }));

    messages.push(ChatMessage {
        role: "user".to_string(),
        content: Some(serde_json::Value::Array(parts)),
        reasoning_content: None,
        name: None,
        tool_call_id: None,
        tool_calls: None,
    });
    (messages, chunks)
}

#[derive(Debug, Clone, Deserialize)]
pub struct StreamQueryRequest {
    pub id: Option<String>,
    pub prompt: String,
    #[serde(default)]
    pub stream: bool,
    pub max_tokens: Option<usize>,
    pub temperature: Option<f32>,
    pub reasoning_effort: Option<String>,
    pub response_format: Option<serde_json::Value>,
    pub tools: Option<Vec<serde_json::Value>>,
    pub tool_choice: Option<serde_json::Value>,
    pub parallel_tool_calls: Option<bool>,
    pub max_frames: Option<usize>,
    /// Optional per-query vision token override when encoding an unencoded fresh frame (e.g. 1536 for reading small text!).
    pub max_vision_tokens: Option<usize>,
}

#[derive(Debug, Clone, Serialize)]
pub struct StreamInferTimings {
    pub encode_ms: f64,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub total_ms: f64,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub completion_tokens: usize,
    pub decode_tok_s: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct StreamInferOutput {
    pub content: String,
    pub reasoning_content: Option<String>,
    /// `content` as JSON. Missing if the reply was cut off: what is left can be valid JSON by accident.
    pub json: Option<serde_json::Value>,
    /// Missing if the reply was cut off inside a call, as its arguments may be incomplete.
    pub tool_calls: Option<serde_json::Value>,
    /// As in chat completions: `stop`, `tool_calls` or `length`.
    pub finish_reason: &'static str,
    pub truncated_tool_call: bool,
    pub frames_used: usize,
    pub timings: StreamInferTimings,
}

/// Encode a decoded `RawFrame` through the GPU scheduler and append it to the session's rolling
/// DDR4 memory using 2-tier hysteresis trimming so the prefix hits the Radix KV cache cleanly.
/// Returns `Ok(None)` if a `clear` occurred while encoding so stale frames never repopulate cleared state!
async fn encode_and_store_frame(
    session: &Arc<StreamSession>,
    scheduler: &SchedulerHandle,
    registry: &StreamRegistry,
    raw: RawFrame,
    max_tokens_override: Option<usize>,
) -> Result<Option<(EncodedFrameEntry, f64)>> {
    let (prev_rgb, max_toks, temporal_pair, max_hist, next_idx) = {
        let st = session.inner.lock().unwrap();
        if st.clear_gen != raw.clear_gen {
            return Ok(None);
        }
        let prev = if st.config.temporal_pair {
            st.last_encoded_rgb
                .as_ref()
                .filter(|(_, w, h)| *w == raw.width && *h == raw.height)
                .map(|(buf, _, _)| buf.clone())
        } else {
            None
        };
        let mt = max_tokens_override
            .unwrap_or(st.config.max_vision_tokens)
            .clamp(64, 4096);
        (
            prev,
            mt,
            st.config.temporal_pair,
            st.config.max_history_frames.clamp(1, 24),
            st.frames_encoded + 1,
        )
    };

    let use_video_pair = temporal_pair && prev_rgb.is_some();
    let t0 = Instant::now();
    let (reply_tx, reply_rx) = oneshot::channel();
    scheduler
        .cmd_tx
        .send(SchedulerCmd::EncodeStreamFrame {
            rgb: raw.rgb.clone(),
            prev_rgb,
            width: raw.width,
            height: raw.height,
            content_hash: raw.content_hash,
            max_tokens: max_toks,
            temporal_pair: use_video_pair,
            time_s: raw.ts_s,
            reply: reply_tx,
        })
        .map_err(|_| anyhow::anyhow!("scheduler channel closed"))?;
    let chunk = reply_rx
        .await
        .context("scheduler dropped encode reply")??;
    let encode_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let entry = EncodedFrameEntry {
        frame_index: next_idx,
        ts_s: raw.ts_s,
        is_video_pair: use_video_pair,
        chunk,
    };

    {
        let mut st = session.inner.lock().unwrap();
        if st.clear_gen != raw.clear_gen {
            return Ok(None);
        }
        st.frame_failed = false;
        st.frames_encoded += 1;
        st.last_encode_at = Some(Instant::now());
        st.last_activity = Instant::now();
        st.last_encoded_thumb = Some(raw.thumb);
        st.last_encoded_rgb = Some((raw.rgb, raw.width, raw.height));
        // Only clear `latest_unencoded` if it is no newer than the frame we just encoded!
        if st.latest_unencoded.as_ref().is_some_and(|cur| cur.seq <= raw.seq) {
            st.latest_unencoded = None;
        }
        st.history.push_back(entry.clone());
        // 2-tier hysteresis trim: grow cleanly to `max_hist`, then drop oldest half once so
        // consecutive steps reuse the exact same Radix KV prefix instead of shifting every frame!
        if st.history.len() > max_hist {
            let keep = (max_hist / 2).max(1);
            while st.history.len() > keep {
                st.history.pop_front();
            }
        }
    }
    registry
        .metrics
        .frames_encoded_total
        .fetch_add(1, Ordering::Relaxed);

    Ok(Some((entry, encode_ms)))
}

/// The tools of a query or a session, checked like those of a chat request.
fn checked_tools(tools: Option<Vec<serde_json::Value>>) -> Result<Option<Vec<serde_json::Value>>> {
    tools.map(crate::callable_tools).transpose().map_err(anyhow::Error::msg)
}

/// Run an inference pass (proactive watch OR live query) on the session's rolling DDR4 frames.
#[allow(clippy::too_many_arguments)]
async fn run_stream_inference(
    session: &Arc<StreamSession>,
    scheduler: &SchedulerHandle,
    system_prompt: &str,
    instruction: &str,
    frames: Vec<EncodedFrameEntry>,
    current_ts_s: f64,
    response_format: Option<&serde_json::Value>,
    tools: Option<Vec<serde_json::Value>>,
    parallel_tool_calls: bool,
    max_tokens: usize,
    temperature: f32,
    effort: &str,
    encode_ms: f64,
    priority: u8,
    cancel: Arc<AtomicBool>,
    delta_tx: Option<mpsc::UnboundedSender<StreamDelta>>,
) -> Result<StreamInferOutput> {
    let t_total = Instant::now();
    let frames_used = frames.len();
    let (messages, pre_encoded_chunks) =
        build_stream_prompt_messages(system_prompt, &frames, instruction, current_ts_s);
    let format = response_format.cloned();
    let (is_json, req_obj, json_schema, rf_instruction) =
        tokio::task::spawn_blocking(move || parse_stream_response_format(format.as_ref()))
            .await
            .context("schema compiler worker failed")??;

    let started_in_user = effort == "off" || effort == "none";
    // Nanoseconds plus a counter: requests in the same instant still differ.
    static SEED_SEQ: AtomicU64 = AtomicU64::new(0);
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH);
    let seed = now
        .map_or(42, |d| d.as_nanos() as u64)
        .wrapping_add(SEED_SEQ.fetch_add(1, Ordering::Relaxed).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let params = SampleParams {
        ze_position: glimmer_runtime::zero_entropy::enabled().then_some(0),
        temperature: temperature.clamp(0.0, 2.0),
        top_k: if temperature > 0.0 { 64 } else { 1 },
        top_p: 0.95,
        min_p: 0.0,
        max_tokens: max_tokens.clamp(16, 2048),
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
        repetition_penalty: 1.0,
        seed,
        json_constrained: is_json,
        json_require_object: req_obj,
        started_in_user,
        want_logprobs: false,
        top_logprobs: 0,
    };

    let (ev_tx, mut ev_rx) = mpsc::unbounded_channel();
    let job = JobRequest {
        slot_id: format!("stream:{}", session.id),
        priority,
        messages,
        tools,
        effort: effort.to_string(),
        rf_instruction,
        forced_tool_name: None,
        forced_tool_prefix: None,
        require_tool_call: false,
        single_tool_call: !parallel_tool_calls,
        params,
        logit_bias: None,
        json_schema,
        stop_sequences: Vec::new(),
        started_in_user,
        pre_encoded_chunks,
        preprocessed_media: Vec::new(),
        pre_tokenized: None,
        cancel,
        event_tx: ev_tx,
    };

    scheduler
        .cmd_tx
        .send(SchedulerCmd::Submit(job))
        .map_err(|_| anyhow::anyhow!("scheduler channel closed"))?;

    while let Some(ev) = ev_rx.recv().await {
        match ev {
            JobEvent::Delta { delta, .. } => {
                if let Some(ref tx) = delta_tx {
                    let _ = tx.send(delta);
                }
            }
            JobEvent::Finished { parsed, stats, finish_reason, .. } => {
                let content = parsed.content.trim().to_string();
                // Nothing in a reply that was cut off is safe to act on: `12` may have been the start of
                // `123`, and further calls may have been on their way.
                let complete = finish_reason != "length";
                let parsed_json = complete.then(|| serde_json::from_str(&content).ok()).flatten();
                let tool_calls = if parsed.tool_calls.is_empty() || !complete {
                    None
                } else {
                    Some(serde_json::Value::Array(
                        parsed
                            .tool_calls
                            .iter()
                            .enumerate()
                            .map(|(i, tc)| {
                                serde_json::json!({
                                    "id": if tc.id.is_empty() { format!("call_stream_{i}") } else { tc.id.clone() },
                                    "type": tc.kind,
                                    "function": {
                                        "name": tc.function.name,
                                        "arguments": tc.function.arguments
                                    }
                                })
                            })
                            .collect(),
                    ))
                };
                let dec_tok_s = if stats.decode_ms > 0.0 {
                    (stats.generated_tokens as f64) / (stats.decode_ms / 1000.0)
                } else {
                    0.0
                };
                return Ok(StreamInferOutput {
                    content,
                    reasoning_content: if parsed.reasoning_content.trim().is_empty() {
                        None
                    } else {
                        Some(parsed.reasoning_content)
                    },
                    json: parsed_json,
                    tool_calls,
                    finish_reason,
                    truncated_tool_call: parsed.truncated_tool_call,
                    frames_used,
                    timings: StreamInferTimings {
                        encode_ms,
                        prefill_ms: stats.prefill_ms,
                        decode_ms: stats.decode_ms,
                        total_ms: encode_ms + t_total.elapsed().as_secs_f64() * 1000.0,
                        prompt_tokens: stats.prompt_tokens,
                        cached_tokens: stats.cached_tokens,
                        completion_tokens: stats.generated_tokens,
                        decode_tok_s: dec_tok_s,
                    },
                });
            }
            JobEvent::Error(e) => bail!("stream inference failed: {e}"),
        }
    }
    bail!("stream inference aborted before completion")
}

/// Process a single pushed frame (used by BOTH the WS frame worker and HTTP `POST .../frame`).
#[allow(clippy::too_many_arguments)]
async fn process_pushed_frame(
    session: &Arc<StreamSession>,
    scheduler: &SchedulerHandle,
    registry: &StreamRegistry,
    data: FrameData,
    ts_override: Option<f64>,
    force: bool,
    captured_clear_gen: Option<u64>,
    cancel: Arc<AtomicBool>,
) -> Result<Vec<serde_json::Value>> {
    registry
        .metrics
        .frames_received_total
        .fetch_add(1, Ordering::Relaxed);

    let (roi, ts_s, frame_seq, clear_gen) = {
        let mut st = session.inner.lock().unwrap();
        if let Some(cg) = captured_clear_gen {
            if st.clear_gen != cg {
                return Ok(Vec::new());
            }
        }
        st.frame_failed = true;
        st.frames_received += 1;
        st.last_activity = Instant::now();
        let seq = st.next_frame_seq;
        st.next_frame_seq = st.next_frame_seq.wrapping_add(1);
        let ts = ts_override.unwrap_or_else(|| st.created_at.elapsed().as_secs_f64());
        (st.config.roi, ts, seq, st.clear_gen)
    };

    let raw = tokio::task::spawn_blocking(move || {
        decode_frame_blocking(data, roi, ts_s, force, frame_seq, clear_gen)
    })
    .await
    .context("frame decode task panicked")??;

    let (mode, threshold, min_int, heartbeat, emit_skipped, prev_thumb, last_enc_at, last_watch_at, has_hist) = {
        let st = session.inner.lock().unwrap();
        if st.clear_gen != raw.clear_gen {
            return Ok(Vec::new());
        }
        (
            st.config.mode,
            st.config.change_threshold,
            st.config.min_interval_ms,
            st.config.heartbeat_ms,
            st.config.emit_skipped,
            st.last_encoded_thumb.clone(),
            st.last_encode_at,
            st.last_watch_at,
            !st.history.is_empty(),
        )
    };

    // OnDemand mode: keep only latest raw frame in RAM (0% GPU!) until queried
    if mode == StreamMode::OnDemand && !raw.force {
        let mut st = session.inner.lock().unwrap();
        if st.clear_gen == raw.clear_gen
            && st.latest_unencoded.as_ref().is_none_or(|cur| raw.seq >= cur.seq)
        {
            st.latest_unencoded = Some(raw);
            st.frame_failed = false;
        }
        return Ok(Vec::new());
    }

    let (eff_change, global_mad, tile_max) = match prev_thumb.as_deref() {
        Some(pt) => compute_change_scores(pt, &raw.thumb),
        None => (1.0, 1.0, 1.0),
    };

    let now = Instant::now();
    let interval_ok = match last_enc_at {
        Some(t) => now.saturating_duration_since(t).as_millis() as u64 >= min_int,
        None => true,
    };
    // Only watch mode runs the watch prompt; in memory mode the last encode is what counts.
    let last_beat = if mode == StreamMode::Watch { last_watch_at.or(last_enc_at) } else { last_enc_at };
    let heartbeat_due = heartbeat > 0
        && last_beat.is_some_and(|t| now.saturating_duration_since(t).as_millis() as u64 >= heartbeat);

    let should_encode = raw.force
        || !has_hist
        || (interval_ok && (eff_change >= threshold || heartbeat_due));

    if !should_encode {
        {
            let mut st = session.inner.lock().unwrap();
            if st.clear_gen != raw.clear_gen {
                return Ok(Vec::new());
            }
            st.frame_failed = false;
            st.frames_skipped += 1;
            if st.latest_unencoded.as_ref().is_none_or(|cur| raw.seq >= cur.seq) {
                st.latest_unencoded = Some(raw);
            }
        }
        registry
            .metrics
            .frames_skipped_total
            .fetch_add(1, Ordering::Relaxed);
        if emit_skipped {
            return Ok(vec![serde_json::json!({
                "type": "frame_skipped",
                "session_id": session.id,
                "change_score": (eff_change * 10000.0).round() / 10000.0,
                "global_mad": (global_mad * 10000.0).round() / 10000.0,
                "tile_max_diff": (tile_max * 10000.0).round() / 10000.0
            })]);
        }
        return Ok(Vec::new());
    }

    let Some((entry, encode_ms)) = encode_and_store_frame(session, scheduler, registry, raw, None).await? else {
        return Ok(Vec::new());
    };
    let (hist_len, cfg_snapshot, frames_vec) = {
        let st = session.inner.lock().unwrap();
        if st.clear_gen != clear_gen {
            return Ok(Vec::new());
        }
        (
            st.history.len(),
            st.config.clone(),
            st.history.iter().cloned().collect::<Vec<_>>(),
        )
    };

    let mut out_msgs = vec![serde_json::json!({
        "type": "frame_encoded",
        "session_id": session.id,
        "frame_index": entry.frame_index,
        "ts_s": (entry.ts_s * 100.0).round() / 100.0,
        "n_tokens": entry.chunk.n_tokens,
        "temporal_pair": entry.is_video_pair,
        "encode_ms": (encode_ms * 10.0).round() / 10.0,
        "change_score": (eff_change * 10000.0).round() / 10000.0,
        "tile_max_diff": (tile_max * 10000.0).round() / 10000.0,
        "history_frames": hist_len
    })];

    if cfg_snapshot.mode == StreamMode::Watch {
        let tools = cfg_snapshot.tools.clone().filter(|_| cfg_snapshot.tool_choice == StreamToolChoice::Auto);
        let effort = cfg_snapshot.effort(tools.as_deref()).to_string();
        let inf = run_stream_inference(
            session,
            scheduler,
            &cfg_snapshot.system_prompt,
            &cfg_snapshot.watch_prompt,
            frames_vec,
            entry.ts_s,
            cfg_snapshot.response_format.as_ref(),
            tools,
            cfg_snapshot.parallel_tool_calls,
            cfg_snapshot.max_tokens,
            cfg_snapshot.temperature,
            &effort,
            encode_ms,
            0, // Normal priority so the fast lane and chat never starve
            cancel,
            None,
        )
        .await?;

        let ev_msg = serde_json::json!({
            "type": "event",
            "session_id": session.id,
            "frame_index": entry.frame_index,
            "ts_s": (entry.ts_s * 100.0).round() / 100.0,
            "change_score": (eff_change * 10000.0).round() / 10000.0,
            "content": inf.content,
            "reasoning_content": inf.reasoning_content,
            "json": inf.json,
            "tool_calls": inf.tool_calls,
            "finish_reason": inf.finish_reason,
            "truncated_tool_call": inf.truncated_tool_call,
            "frames_used": inf.frames_used,
            "timings": inf.timings
        });
        {
            let mut st = session.inner.lock().unwrap();
            if st.clear_gen != clear_gen {
                return Ok(Vec::new());
            }
            st.events_emitted += 1;
            st.last_watch_at = Some(Instant::now());
            st.last_event = Some(ev_msg.clone());
        }
        registry
            .metrics
            .events_emitted_total
            .fetch_add(1, Ordering::Relaxed);
        out_msgs.push(ev_msg);
    }

    Ok(out_msgs)
}

/// Answer an on-demand query against a stream session's rolling DDR4 visual memory
/// (flushing any fresher unencoded frame first so the model always sees *right now*!).
async fn execute_stream_query(
    session: &Arc<StreamSession>,
    scheduler: &SchedulerHandle,
    registry: &StreamRegistry,
    q: StreamQueryRequest,
    delta_tx: Option<mpsc::UnboundedSender<StreamDelta>>,
    cancel: Arc<AtomicBool>,
) -> Result<StreamInferOutput> {
    let _slot = session
        .query_slots
        .try_acquire()
        .map_err(|_| anyhow::anyhow!("too many queries are waiting on this stream (limit {MAX_QUERIES})"))?;
    let _permit = session
        .op_lock
        .acquire()
        .await
        .map_err(|_| anyhow::anyhow!("session closed"))?;

    ensure!(!cancel.load(Ordering::Relaxed), "query cancelled");
    let tools = checked_tools(q.tools)?;
    let tool_choice = q.tool_choice.as_ref().map(StreamToolChoice::read).transpose()?;

    // 1. If a newer unencoded frame is sitting in `pending_raw` or `latest_unencoded`, encode it first!
    let mut encode_ms = 0.0;
    let waiting = session.pending_raw.lock().unwrap().take();
    if let Some(PendingFrame { data, ts_s: ts_ov, clear_gen: p_gen, .. }) = waiting {
        let maybe_meta = {
            let mut st = session.inner.lock().unwrap();
            if st.clear_gen != p_gen {
                None
            } else {
                st.frame_failed = true;
                let seq = st.next_frame_seq;
                st.next_frame_seq = st.next_frame_seq.wrapping_add(1);
                Some((
                    st.config.roi,
                    ts_ov.unwrap_or_else(|| st.created_at.elapsed().as_secs_f64()),
                    seq,
                    p_gen,
                ))
            }
        };
        if let Some((roi, ts_s, seq, cg)) = maybe_meta {
            let raw = tokio::task::spawn_blocking(move || {
                decode_frame_blocking(data, roi, ts_s, true, seq, cg)
            })
            .await
            .context("query frame decode panicked")??;
            if let Some((_, ms)) =
                encode_and_store_frame(session, scheduler, registry, raw, q.max_vision_tokens).await?
            {
                encode_ms = ms;
            }
        }
    } else {
        let unenc = {
            let mut st = session.inner.lock().unwrap();
            ensure!(!st.frame_failed, "latest frame failed, submit a new frame before querying");
            st.latest_unencoded.take()
        };
        if let Some(raw) = unenc {
            // Only encode unencoded frame if history is empty OR it differs slightly OR caller asked higher resolution
            let need_enc = {
                let st = session.inner.lock().unwrap();
                if st.clear_gen != raw.clear_gen {
                    false
                } else if st.history.is_empty() || q.max_vision_tokens.is_some() {
                    true
                } else if let Some(ref pt) = st.last_encoded_thumb {
                    let (eff, _, _) = compute_change_scores(pt, &raw.thumb);
                    eff >= (st.config.change_threshold * 0.5).min(0.015)
                } else {
                    true
                }
            };
            if need_enc {
                {
                    let mut st = session.inner.lock().unwrap();
                    ensure!(st.clear_gen == raw.clear_gen, "query cancelled");
                    st.frame_failed = true;
                }
                if let Some((_, ms)) =
                    encode_and_store_frame(session, scheduler, registry, raw, q.max_vision_tokens)
                        .await?
                {
                    encode_ms = ms;
                }
            }
        }
    }

    let (cfg, frames, current_ts_s) = {
        let mut st = session.inner.lock().unwrap();
        st.last_activity = Instant::now();
        let cap = q
            .max_frames
            .unwrap_or(st.config.max_history_frames)
            .clamp(1, 24);
        let skip = st.history.len().saturating_sub(cap);
        let fs: Vec<EncodedFrameEntry> = st.history.iter().skip(skip).cloned().collect();
        let ts = st.created_at.elapsed().as_secs_f64();
        (st.config.clone(), fs, ts)
    };
    ensure!(
        !frames.is_empty(),
        "stream '{}' has no frames yet; push at least one frame before querying",
        session.id
    );

    let rf = q.response_format.as_ref();
    let tool_choice = tool_choice.unwrap_or(cfg.tool_choice);
    let tools = tools.or_else(|| cfg.tools.clone()).filter(|_| tool_choice == StreamToolChoice::Auto);
    let max_tokens = q.max_tokens.unwrap_or(cfg.max_tokens);
    let temperature = q.temperature.unwrap_or(cfg.temperature);
    let effort = q.reasoning_effort.unwrap_or_else(|| cfg.effort(tools.as_deref()).to_string());

    let out = run_stream_inference(
        session,
        scheduler,
        &cfg.system_prompt,
        &q.prompt,
        frames,
        current_ts_s,
        rf,
        tools,
        q.parallel_tool_calls.unwrap_or(cfg.parallel_tool_calls),
        max_tokens,
        temperature,
        &effort,
        encode_ms,
        1, // Slightly elevated priority for interactive on-demand queries!
        Arc::clone(&cancel),
        delta_tx,
    )
    .await?;

    {
        let mut st = session.inner.lock().unwrap();
        ensure!(!cancel.load(Ordering::Acquire), "query cancelled");
        st.queries_served += 1;
        st.last_activity = Instant::now();
    }
    registry.metrics.queries_total.fetch_add(1, Ordering::Relaxed);
    Ok(out)
}

// =============================================================================
// Axum Route Handlers: WebSocket Push + Companion HTTP MCP Endpoints
// =============================================================================

#[derive(Debug, Deserialize)]
pub struct WsStreamParams {
    pub session_id: Option<String>,
    pub token: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum WsClientMsg {
    Config(StreamConfigPatch),
    Frame {
        image_base64: String,
        ts_s: Option<f64>,
        #[serde(default)]
        force: bool,
    },
    Query(StreamQueryRequest),
    Clear,
    Ping,
}

pub async fn ws_vision_stream(
    ws: WebSocketUpgrade,
    State(state): State<Arc<crate::AppState>>,
    headers: HeaderMap,
    Query(params): Query<WsStreamParams>,
) -> Response {
    if let Err(refused) = state.streams.authorize(&headers, params.token.as_deref()) {
        return refused;
    }
    let session = match state.streams.get_or_create(params.session_id.as_deref()) {
        Ok(s) => s,
        Err(e) => return error_response(StatusCode::BAD_REQUEST, e),
    };

    // Room for a frame of the maximum size sent as base64.
    ws.max_message_size(MAX_FRAME_BYTES / 3 * 4 + 64 * 1024)
        .on_upgrade(move |socket| handle_ws_socket(socket, state, session))
}

/// Encode frames from `conn` as they arrive, skipping to the newest if the GPU falls behind.
async fn frame_worker(
    state: Arc<crate::AppState>,
    session: Arc<StreamSession>,
    conn: Arc<Connection>,
    out: mpsc::Sender<serde_json::Value>,
) {
    loop {
        conn.frame_ready.notified().await;
        loop {
            // Reserve the operation before removing the pending frame. A query either
            // consumes it itself, or waits until its decode and publication finish.
            let Ok(permit) = session.op_lock.acquire().await else { return };
            let Some(frame) = session.take_frame(&conn) else { break };
            let result = process_pushed_frame(
                &session,
                &state.scheduler,
                &state.streams,
                frame.data,
                frame.ts_s,
                frame.force,
                Some(frame.clear_gen),
                Arc::clone(&conn.cancel),
            )
            .await;
            drop(permit);
            let messages = result.unwrap_or_else(|e| vec![error_message(&session, None, &e)]);
            for m in messages {
                let Ok(slot) = out.reserve().await else { return };
                let st = session.inner.lock().unwrap();
                if st.clear_gen == frame.clear_gen { slot.send(m); }
            }
        }
    }
}

/// Run one query and send its result, and its text as it is generated if the client asked for that.
async fn run_ws_query(
    state: Arc<crate::AppState>,
    session: Arc<StreamSession>,
    cancel: Arc<AtomicBool>,
    out: mpsc::Sender<serde_json::Value>,
    q: StreamQueryRequest,
) {
    let _cancel_on_disconnect = CancelOnDrop::new(Arc::clone(&cancel));
    let id = q.id.clone();
    let (delta_tx, mut deltas) = mpsc::unbounded_channel::<StreamDelta>();
    let delta_tx = q.stream.then_some(delta_tx);
    let forward = async {
        while let Some(d) = deltas.recv().await {
            let (field, text) = match d {
                StreamDelta::Content(c) => ("content", c),
                StreamDelta::Reasoning(r) => ("reasoning_content", r),
                StreamDelta::ToolCall { .. } => continue,
            };
            let mut msg = serde_json::json!({ "type": "query_delta", "id": id, "session_id": session.id });
            msg[field] = text.into();
            let Ok(slot) = out.reserve().await else { break };
            let _state = session.inner.lock().unwrap();
            if cancel.load(Ordering::Acquire) { break; }
            slot.send(msg);
        }
    };
    let query = execute_stream_query(
        &session,
        &state.scheduler,
        &state.streams,
        q,
        delta_tx,
        Arc::clone(&cancel),
    );
    // Both run to the end, so every piece of text is sent before the result.
    let (result, ()) = tokio::join!(query, forward);
    let msg = match result {
        Ok(res) => serde_json::json!({
            "type": "query_result",
            "id": id,
            "session_id": session.id,
            "content": res.content,
            "reasoning_content": res.reasoning_content,
            "json": res.json,
            "tool_calls": res.tool_calls,
            "finish_reason": res.finish_reason,
            "truncated_tool_call": res.truncated_tool_call,
            "frames_used": res.frames_used,
            "timings": res.timings
        }),
        Err(e) => error_message(&session, id.as_deref(), &e),
    };
    let Ok(slot) = out.reserve().await else { return };
    let _state = session.inner.lock().unwrap();
    if !cancel.load(Ordering::Acquire) { slot.send(msg); }
}

fn error_message(session: &StreamSession, id: Option<&str>, e: &anyhow::Error) -> serde_json::Value {
    let mut msg = serde_json::json!({ "type": "error", "session_id": session.id, "message": e.to_string() });
    if let Some(id) = id {
        msg["id"] = id.into();
    }
    msg
}

async fn handle_ws_socket(
    socket: WebSocket,
    state: Arc<crate::AppState>,
    session: Arc<StreamSession>,
) {
    let conn = session.connect();
    let (mut ws_tx, mut ws_rx) = socket.split();
    let (out_tx, mut out_rx) = mpsc::channel::<serde_json::Value>(OUTGOING_QUEUE);

    let config = session.inner.lock().unwrap().config.clone();
    let ready = serde_json::json!({ "type": "ready", "session_id": session.id, "config": config });
    let _ = out_tx.send(ready).await;

    // Writer task: serializes JSON server messages onto WebSocket
    let mut writer = tokio::spawn(async move {
        while let Some(val) = out_rx.recv().await {
            let sent = tokio::time::timeout(SEND_TIMEOUT, ws_tx.send(Message::Text(val.to_string().into()))).await;
            if !matches!(sent, Ok(Ok(()))) {
                break;
            }
        }
    });
    let worker = tokio::spawn(frame_worker(
        Arc::clone(&state),
        Arc::clone(&session),
        Arc::clone(&conn),
        out_tx.clone(),
    ));
    let mut queries = tokio::task::JoinSet::new();

    // Reader loop: handles Binary frames + JSON control/query messages
    loop {
        let msg = tokio::select! {
            m = ws_rx.next() => match m {
                Some(Ok(m)) => m,
                _ => break,
            },
            () = conn.close.notified() => break,
            () = out_tx.closed() => break,
            Some(_) = queries.join_next(), if !queries.is_empty() => continue,
        };
        let reply = match msg {
            Message::Binary(bin) => {
                if bin.len() <= MAX_FRAME_BYTES {
                    session.push_frame(&conn, FrameData::Binary(bin.to_vec()), None, false);
                    continue;
                }
                error_message(
                    &session,
                    None,
                    &anyhow::anyhow!("frame exceeds {} MiB limit", MAX_FRAME_BYTES >> 20),
                )
            }
            Message::Text(txt) => match serde_json::from_str::<WsClientMsg>(&txt) {
                Ok(WsClientMsg::Config(patch)) => {
                    let res = session.inner.lock().unwrap().configure(patch);
                    match res {
                        Ok(cfg) => serde_json::json!({
                            "type": "config_ack",
                            "session_id": session.id,
                            "config": cfg
                        }),
                        Err(e) => error_message(&session, None, &e),
                    }
                }
                Ok(WsClientMsg::Frame { image_base64, ts_s, force }) => {
                    session.push_frame(&conn, FrameData::Base64(image_base64), ts_s, force);
                    continue;
                }
                Ok(WsClientMsg::Query(q)) => {
                    queries.spawn(run_ws_query(
                        Arc::clone(&state),
                        Arc::clone(&session),
                        session.query_flag(),
                        out_tx.clone(),
                        q,
                    ));
                    continue;
                }
                Ok(WsClientMsg::Clear) => {
                    session.clear_history();
                    serde_json::json!({ "type": "cleared", "session_id": session.id })
                }
                Ok(WsClientMsg::Ping) => serde_json::json!({ "type": "pong", "session_id": session.id }),
                Err(e) => error_message(&session, None, &anyhow::anyhow!("invalid ws message: {e}")),
            },
            Message::Close(_) => break,
            Message::Ping(_) | Message::Pong(_) => continue,
        };
        if out_tx.send(reply).await.is_err() {
            break;
        }
    }

    // Stop only what belongs to this connection; another one may already be using the session.
    let remaining = session.disconnect(&conn);
    queries.shutdown().await;
    worker.abort();
    let _ = worker.await;
    if remaining == 0 && session.inner.lock().unwrap().config.keep_alive_secs == 0 {
        state.streams.remove_if_unused(&session);
    }
    drop(out_tx);
    if tokio::time::timeout(Duration::from_secs(2), &mut writer).await.is_err() {
        writer.abort();
    }
}

pub async fn http_list_vision_streams(
    State(state): State<Arc<crate::AppState>>,
    headers: HeaderMap,
) -> Response {
    if let Err(refused) = state.streams.authorize(&headers, None) {
        return refused;
    }
    let sessions = state.streams.list_summaries();
    Json(serde_json::json!({
        "object": "list",
        "data": sessions
    }))
    .into_response()
}

#[derive(Debug, Deserialize)]
struct HttpPushFrameJson {
    image_base64: String,
    ts_s: Option<f64>,
    #[serde(default)]
    force: bool,
    config: Option<StreamConfigPatch>,
}

pub async fn http_push_vision_frame(
    State(state): State<Arc<crate::AppState>>,
    Path(session_id): Path<String>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let session = match state.streams.get_or_create(Some(&session_id)) {
        Ok(s) => s,
        Err(e) => return error_response(StatusCode::BAD_REQUEST, e),
    };
    let cancel = session.new_cancel_flag();
    let _cancel_on_disconnect = CancelOnDrop::new(Arc::clone(&cancel));

    // Base64 takes a third more, and the body may hold settings as well.
    if body.len() > MAX_FRAME_BYTES / 3 * 4 + (1 << 20) {
        return error_response(StatusCode::BAD_REQUEST, format!("frame exceeds {} MiB limit", MAX_FRAME_BYTES >> 20));
    }
    let ct = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let (data, ts_ov, force) = if ct.contains("application/json") {
        let parsed: HttpPushFrameJson = match serde_json::from_slice(&body) {
            Ok(p) => p,
            Err(e) => return error_response(StatusCode::BAD_REQUEST, format!("invalid json frame body: {e}")),
        };
        if let Some(patch) = parsed.config {
            if let Err(e) = session.inner.lock().unwrap().configure(patch) {
                return error_response(StatusCode::BAD_REQUEST, e);
            }
        }
        (FrameData::Base64(parsed.image_base64), parsed.ts_s, parsed.force)
    } else {
        // Raw binary JPEG/PNG/WebP push!
        let force_hdr = headers
            .get("x-glimmer-force")
            .and_then(|v| v.to_str().ok())
            .is_some_and(|s| s == "1" || s.eq_ignore_ascii_case("true"));
        if body.len() > MAX_FRAME_BYTES {
            return error_response(StatusCode::BAD_REQUEST, format!("frame exceeds {} MiB limit", MAX_FRAME_BYTES >> 20));
        }
        (FrameData::Binary(body.into()), None, force_hdr)
    };

    let generation = session.inner.lock().unwrap().clear_gen;
    let _permit = session.op_lock.acquire().await.expect("session semaphore stays open");
    match process_pushed_frame(
        &session,
        &state.scheduler,
        &state.streams,
        data,
        ts_ov,
        force,
        Some(generation),
        cancel,
    )
    .await
    {
        Ok(messages) => Json(serde_json::json!({
            "session_id": session.id,
            "messages": messages
        }))
        .into_response(),
        Err(e) => error_response(StatusCode::BAD_REQUEST, e),
    }
}

pub async fn http_query_vision_stream(
    State(state): State<Arc<crate::AppState>>,
    Path(session_id): Path<String>,
    Json(req): Json<StreamQueryRequest>,
) -> Response {
    let Some(session) = state.streams.get(&session_id) else {
        return error_response(StatusCode::NOT_FOUND, format!("vision stream session '{session_id}' not found"));
    };
    let cancel = session.query_flag();
    let _cancel_on_disconnect = CancelOnDrop::new(Arc::clone(&cancel));
    match execute_stream_query(&session, &state.scheduler, &state.streams, req, None, cancel).await {
        Ok(res) => Json(serde_json::json!({
            "session_id": session.id,
            "content": res.content,
            "reasoning_content": res.reasoning_content,
            "json": res.json,
            "tool_calls": res.tool_calls,
            "finish_reason": res.finish_reason,
            "truncated_tool_call": res.truncated_tool_call,
            "frames_used": res.frames_used,
            "timings": res.timings
        }))
        .into_response(),
        Err(e) => error_response(StatusCode::BAD_REQUEST, e),
    }
}

pub async fn http_config_vision_stream(
    State(state): State<Arc<crate::AppState>>,
    Path(session_id): Path<String>,
    Json(patch): Json<StreamConfigPatch>,
) -> Response {
    let session = match state.streams.get_or_create(Some(&session_id)) {
        Ok(s) => s,
        Err(e) => return error_response(StatusCode::BAD_REQUEST, e),
    };
    let res = session.inner.lock().unwrap().configure(patch);
    let cfg = match res {
        Ok(cfg) => cfg,
        Err(e) => return error_response(StatusCode::BAD_REQUEST, e),
    };
    Json(serde_json::json!({
        "session_id": session.id,
        "config": cfg
    }))
    .into_response()
}

pub async fn http_delete_vision_stream(
    State(state): State<Arc<crate::AppState>>,
    Path(session_id): Path<String>,
    headers: HeaderMap,
) -> Response {
    if let Err(refused) = state.streams.authorize(&headers, None) {
        return refused;
    }
    let removed = state.streams.remove(&session_id);
    Json(serde_json::json!({
        "session_id": session_id,
        "deleted": removed
    }))
    .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roi_validation_handles_boundary_and_rejects_invalid_without_panic() {
        // Boundary [0.99, 0.0, 0.01, 1.0] previously panicked due to f32 1.0 - 0.99 < 0.01!
        let ok = validate_and_sanitize_roi([0.99, 0.0, 0.01, 1.0]).expect("boundary ROI must not panic");
        assert!(ok[2] > 0.0 && ok[2] <= 1.0 - ok[0]);
        assert!((ok[3] - 1.0).abs() < 1e-6);

        let mut cfg = StreamConfig::default();
        cfg.apply_patch(StreamConfigPatch {
            roi: Some(Some([0.1, 0.2, 0.5, 0.5])),
            ..Default::default()
        })
        .unwrap();
        let prev_roi = cfg.roi;

        // Invalid ROIs must error cleanly AND leave existing valid config untouched!
        for bad in [
            [1.0, 0.0, 0.5, 0.5],
            [-0.1, 0.0, 0.5, 0.5],
            [0.0, 0.0, 0.0, 0.5],
            [f32::NAN, 0.0, 0.5, 0.5],
            [0.0, 0.0, f32::INFINITY, 0.5],
        ] {
            assert!(
                cfg.apply_patch(StreamConfigPatch {
                    roi: Some(Some(bad)),
                    ..Default::default()
                })
                .is_err(),
                "invalid ROI {bad:?} must be rejected"
            );
            assert_eq!(cfg.roi, prev_roi, "failed patch must not mutate existing config");
        }
    }

    fn registry(key: Option<&str>, origins: &[&str]) -> StreamRegistry {
        StreamRegistry::new(4, key.map(String::from), origins.iter().map(|o| o.to_string()).collect())
    }

    #[test]
    fn clear_history_bumps_generation_and_clears_pending() {
        let reg = registry(None, &[]);
        let sess = reg.get_or_create(Some("cam1")).unwrap();
        let conn = sess.connect();
        let gen0 = sess.inner.lock().unwrap().clear_gen;
        sess.push_frame(&conn, FrameData::Binary(vec![1, 2, 3]), Some(1.0), true);
        assert!(sess.pending_raw.lock().unwrap().is_some());

        sess.clear_history();
        assert_eq!(sess.inner.lock().unwrap().clear_gen, gen0 + 1);
        assert!(sess.pending_raw.lock().unwrap().is_none());
        assert!(sess.inner.lock().unwrap().history.is_empty());
        assert!(sess.inner.lock().unwrap().latest_unencoded.is_none());
    }

    #[test]
    fn web_pages_need_a_known_origin_but_tools_do_not() {
        let with = |origin: Option<&str>| {
            let mut h = HeaderMap::new();
            if let Some(o) = origin {
                h.insert(header::ORIGIN, o.parse().unwrap());
            }
            h
        };
        let reg = registry(None, &["https://cam.example.com"]);
        assert!(reg.authorize(&with(None), None).is_ok(), "tools send no Origin");
        for ok in [
            "http://localhost:3000", "http://127.0.0.1", "http://[::1]:5173", "https://cam.example.com",
            "https://CAM.example.com/",
        ] {
            assert!(reg.authorize(&with(Some(ok)), None).is_ok(), "{ok}");
        }
        for bad in [
            "https://evil.example", "null", "http://localhost.evil.example", "http://127.0.0.1.evil.example",
            "https://cam.example.com.evil.example", "http://192.168.1.5:8080", "file://", "",
        ] {
            assert!(reg.authorize(&with(Some(bad)), None).is_err(), "{bad}");
        }
        assert!(registry(None, &["*"]).authorize(&with(Some("https://evil.example")), None).is_ok());
        // With a key configured, the key decides.
        let keyed = registry(Some("k"), &[]);
        assert!(keyed.authorize(&with(Some("https://evil.example")), None).is_err());
        assert!(keyed.authorize(&with(Some("https://my.app")), Some("k")).is_ok());
    }

    #[test]
    fn an_old_connection_closing_late_does_not_disturb_the_new_one() {
        let reg = registry(None, &[]);
        let sess = reg.get_or_create(Some("cam")).unwrap();
        sess.inner.lock().unwrap().config.keep_alive_secs = 0;
        let old = sess.connect();
        let new = sess.connect();
        sess.push_frame(&new, FrameData::Binary(vec![1]), None, false);
        assert!(sess.take_frame(&old).is_none(), "a frame belongs to the connection that sent it");

        assert_eq!(sess.disconnect(&old), 1);
        reg.remove_if_unused(&sess);
        assert!(old.cancel.load(Ordering::Relaxed));
        assert!(!new.cancel.load(Ordering::Relaxed), "the new connection must keep working");
        assert!(sess.take_frame(&new).is_some());
        assert!(Arc::ptr_eq(&reg.get("cam").unwrap(), &sess), "a session in use must not be deleted");

        assert_eq!(sess.disconnect(&new), 0);
        reg.remove_if_unused(&sess);
        assert!(reg.get("cam").is_none());
    }

    #[test]
    fn deleting_a_session_cancels_all_of_its_work() {
        let reg = registry(None, &[]);
        let sess = reg.get_or_create(Some("cam")).unwrap();
        let conn = sess.connect();
        let http_job = sess.new_cancel_flag();
        assert!(reg.remove("cam"));
        assert!(conn.cancel.load(Ordering::Relaxed) && http_job.load(Ordering::Relaxed));
        assert!(!reg.remove("cam"));
    }

    #[test]
    fn null_clears_a_setting_and_missing_keeps_it() {
        let patch = |text: &str| match serde_json::from_str::<WsClientMsg>(text).unwrap() {
            WsClientMsg::Config(p) => p,
            other => panic!("{other:?}"),
        };
        let mut cfg = StreamConfig::default();
        cfg.apply_patch(patch(r#"{"type":"config","roi":[0.1,0.1,0.5,0.5],"tools":[]}"#)).unwrap();
        assert!(cfg.roi.is_some() && cfg.tools.is_some() && cfg.response_format.is_some());
        cfg.apply_patch(patch(r#"{"type":"config","max_tokens":99}"#)).unwrap();
        assert!(cfg.roi.is_some() && cfg.tools.is_some() && cfg.response_format.is_some());
        cfg.apply_patch(patch(r#"{"type":"config","roi":null,"tools":null,"response_format":null}"#)).unwrap();
        assert!(cfg.roi.is_none() && cfg.tools.is_none() && cfg.response_format.is_none());
        let bad = r##"{"type":"config","response_format":{"type":"json_schema","schema":{"$ref":"#"}}}"##;
        assert!(cfg.apply_patch(patch(bad)).is_err(), "a bad schema is reported when it is set");
    }

    #[test]
    fn changing_the_region_forgets_the_old_thumbnail() {
        let reg = registry(None, &[]);
        let sess = reg.get_or_create(Some("cam")).unwrap();
        let mut st = sess.inner.lock().unwrap();
        st.last_encoded_thumb = Some(vec![0; 3]);
        st.configure(StreamConfigPatch { max_tokens: Some(99), ..Default::default() }).unwrap();
        assert!(st.last_encoded_thumb.is_some());
        st.configure(StreamConfigPatch { roi: Some(Some([0.0, 0.0, 0.5, 0.5])), ..Default::default() }).unwrap();
        assert!(st.last_encoded_thumb.is_none());
    }

    #[test]
    fn frames_are_decoded_from_both_encodings() {
        let mut png = std::io::Cursor::new(Vec::new());
        image::RgbImage::new(32, 32).write_to(&mut png, image::ImageFormat::Png).unwrap();
        let b64 = base64::engine::general_purpose::STANDARD.encode(png.get_ref());
        for data in [
            FrameData::Binary(png.get_ref().clone()),
            FrameData::Base64(b64.clone()),
            FrameData::Base64(format!("data:image/png;base64,{b64}")),
        ] {
            assert_eq!(decode_frame_blocking(data, None, 0.0, false, 1, 0).unwrap().width, 32);
        }
        assert!(decode_frame_blocking(FrameData::Base64("###".into()), None, 0.0, false, 1, 0).is_err());
    }
}

#[test]
fn strict_vision_schema_forbids_unlisted_properties() {
    let format = serde_json::json!({"type":"json_schema","json_schema":{"strict":true,
        "schema":{"type":"object","properties":{"a":{"type":"integer"}}}}});
    let schema = parse_stream_response_format(Some(&format)).unwrap().2.unwrap();
    let mut guard = glimmer_core::json_fsm::JsonFsm::from_schema(schema);
    assert!(!guard.advance_bytes(br#"{"unlisted":2}"#));
}
