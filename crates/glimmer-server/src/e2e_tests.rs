//! Runs the real router over real sockets, with a scripted stand-in for the GPU scheduler.

use crate::scheduler::{
    HealthSnapshot, IngestConfig, JobEvent, JobRequest, MetricsSnapshot, SchedulerCmd, SchedulerHandle,
    SCHED_STATE_IDLE, SHUTDOWN_MESSAGE,
};
use crate::stream_vision::StreamRegistry;
use crate::{build_router, AppState};
use glimmer_core::tokenizer::{GlimmerTokenizer, ParsedGlimmerReply, StreamDelta};
use glimmer_runtime::{EncodedMediaChunk, GenerationStats};
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, RwLock};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::{mpsc, Semaphore};

struct Server {
    addr: SocketAddr,
    state: Arc<AppState>,
    /// Chat and stream jobs, as the scheduler would receive them.
    jobs: mpsc::UnboundedReceiver<JobRequest>,
}

fn health() -> HealthSnapshot {
    HealthSnapshot {
        status: "ok",
        loaded: true,
        engine: "test",
        model: "secret-model".into(),
        max_ctx: 4096,
        max_batch: 1,
        swa_q8: false,
        exact_prefill: true,
        dflash_enabled: false,
        dflash_slots: 0,
        dflash_tree: false,
        dflash_tree_branch: 1,
        suffix_draft: false,
        draft_vocab: 0,
        adaptive_spec: false,
        vision_enabled: true,
        vision_cache_entries: 0,
        stt_enabled: false,
        abl_enabled: false,
        slot_idle_ttl_secs: 0,
        active_slot: String::new(),
        active_tokens: 0,
        parked_slots: Vec::new(),
        unified_paged_mode: true,
        active_batch_size: 0,
        queued_requests: 0,
        paused_jobs: 0,
        radix_cached_pages: 0,
        d2d_swa_forks: 0,
        h2d_swa_restores: 0,
        total_pauses: 0,
    }
}

async fn start(api_key: Option<&str>) -> Server {
    let (cmd_tx, mut cmd_rx) = mpsc::unbounded_channel();
    let (job_tx, jobs) = mpsc::unbounded_channel();
    tokio::spawn(async move {
        while let Some(cmd) = cmd_rx.recv().await {
            match cmd {
                SchedulerCmd::PdfLookup { reply, .. } => drop(reply.send(None)),
                SchedulerCmd::PdfPage { .. } | SchedulerCmd::PdfStore { .. } => panic!("unexpected PDF"),
                SchedulerCmd::Submit(job) => drop(job_tx.send(job)),
                SchedulerCmd::EncodeStreamFrame { reply, time_s, .. } => {
                    let _ = reply.send(Ok(EncodedMediaChunk {
                        time_s,
                        n_tokens: 1,
                        embeddings: Arc::new(vec![0.0]),
                        content_hash: 0,
                        identity: 0,
                    }));
                }
                SchedulerCmd::Shutdown(ack) => drop(ack.send(())),
            }
        }
    });
    let key = api_key.map(String::from);
    let state = Arc::new(AppState {
        scheduler: SchedulerHandle {
            cmd_tx,
            health: Arc::new(RwLock::new(health())),
            metrics: Arc::new(RwLock::new(MetricsSnapshot::default())),
            scheduler_state: Arc::new(AtomicU8::new(SCHED_STATE_IDLE)),
            last_activity_unix: Arc::new(AtomicU64::new(0)),
        },
        streams: Arc::new(StreamRegistry::new(4, key.clone(), Vec::new())),
        ingest_cfg: IngestConfig {
            pdf_flights: Default::default(),
            pdf_max_pages: 1,
            pdf_dpi: 72,
            video_max_frames: 2,
            video_fps: 1.0,
            video_scene_threshold: 0.0,
            video_patch_hw: 56,
            video_max_frame_tokens: 64,
            stt_url: String::new(),
            stt_api_key: None,
            stt_model: String::new(),
            stt_language: String::new(),
            allow_private_media_urls: false,
            tokenizer: Arc::new(GlimmerTokenizer::from_test_vocab(&[b"a"])),
        },
        ingest_sem: Arc::new(Semaphore::new(1)),
        max_ctx: 4096,
        model_name: "secret-model".into(),
        api_key: key,
        shutting_down: AtomicBool::new(false),
    });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let app = build_router(Arc::clone(&state));
    tokio::spawn(async move { axum::serve(listener, app).await });
    Server { addr, state, jobs }
}

async fn send(addr: SocketAddr, method: &str, path: &str, headers: &str, body: &str) -> TcpStream {
    let mut s = TcpStream::connect(addr).await.unwrap();
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\n{headers}\r\n{body}",
        body.len()
    );
    s.write_all(req.as_bytes()).await.unwrap();
    s
}

/// Whole response of a request sent with `Connection: close`.
async fn request(addr: SocketAddr, method: &str, path: &str, headers: &str, body: &str) -> String {
    let mut s = send(addr, method, path, &format!("Connection: close\r\n{headers}"), body).await;
    let mut out = Vec::new();
    s.read_to_end(&mut out).await.unwrap();
    String::from_utf8_lossy(&out).into_owned()
}

const CHAT: &str = r#"{"model":"m","messages":[{"role":"user","content":"hi"}]"#;

async fn within<T>(what: &str, f: impl std::future::Future<Output = T>) -> T {
    tokio::time::timeout(Duration::from_secs(10), f).await.unwrap_or_else(|_| panic!("timed out: {what}"))
}

async fn until(what: &str, done: impl Fn() -> bool) {
    within(what, async {
        while !done() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await;
}

#[tokio::test]
async fn closing_a_streaming_chat_cancels_it_before_the_first_token() {
    let mut srv = start(None).await;
    let conn = send(srv.addr, "POST", "/v1/chat/completions", "", &format!("{CHAT},\"stream\":true}}")).await;
    let job = within("job", srv.jobs.recv()).await.unwrap();
    assert!(!job.cancel.load(Ordering::Relaxed));
    drop(conn); // still prefilling: the scheduler has sent nothing yet
    until("cancel", || job.cancel.load(Ordering::Relaxed)).await;
}

#[tokio::test]
async fn streams_carry_roles_finish_reasons_and_openai_errors() {
    let mut srv = start(None).await;
    let body = format!("{CHAT},\"stream\":true}}");

    let reply = tokio::spawn({
        let (addr, body) = (srv.addr, body.clone());
        async move { request(addr, "POST", "/v1/chat/completions", "", &body).await }
    });
    let job = within("job", srv.jobs.recv()).await.unwrap();
    let call = StreamDelta::ToolCall {
        index: 0,
        id: Some("call_7".into()),
        name: Some("read".into()),
        arguments: "{}".into(),
    };
    job.event_tx.send(JobEvent::Delta { delta: call, logprobs: Vec::new() }).unwrap();
    job.event_tx
        .send(JobEvent::Finished {
            parsed: ParsedGlimmerReply::default(),
            stats: GenerationStats::default(),
            finish_reason: "length",
            logprobs: None,
        })
        .unwrap();
    let text = within("reply", reply).await.unwrap();
    assert!(text.contains(r#""role":"assistant""#) && text.contains(r#""id":"call_7""#), "{text}");
    assert!(text.contains(r#""finish_reason":"length""#) && text.contains("[DONE]"), "{text}");

    let reply = tokio::spawn({
        let addr = srv.addr;
        async move { request(addr, "POST", "/v1/chat/completions", "", &body).await }
    });
    let job = within("job", srv.jobs.recv()).await.unwrap();
    job.event_tx.send(JobEvent::Error("prompt exceeds the context limit".into())).unwrap();
    let text = within("reply", reply).await.unwrap();
    assert!(text.contains(r#""type":"invalid_request_error""#) && text.contains(r#""code":null"#), "{text}");
}

#[tokio::test]
async fn bad_requests_never_reach_the_scheduler() {
    let mut srv = start(None).await;
    for extra in [
        r#","tool_choice":"required"}"#,
        r#","tools":[{"function":{"name":"a"}}],"tool_choice":{"type":"function","function":{"name":"b"}}}"#,
        r##","response_format":{"type":"json_schema","json_schema":{"name":"x","schema":{"anyOf":[{"$ref":"#"},{"type":"string"}]}}}}"##,
        r#","response_format":{"type":"json_schema","json_schema":{"name":"x","schema":{"enum":[1.5,2],"multipleOf":0.5}}}}"#,
        r#","tools":[{"function":{"name":"a"}}],"tool_choice":"a"}"#,
        r#","tools":[{"function":{"name":"a"}}],"tool_choice":{"type":"function"}}"#,
        r#","tools":[{"function":{"name":"user"}}],"tool_choice":{"type":"function","function":{"name":"user"}}}"#,
    ] {
        let text = request(srv.addr, "POST", "/v1/chat/completions", "", &format!("{CHAT}{extra}")).await;
        assert!(text.starts_with("HTTP/1.1 400"), "{extra}\n{text}");
    }
    assert!(srv.jobs.try_recv().is_err());
}

#[tokio::test]
async fn details_need_the_key_but_liveness_does_not() {
    let srv = start(Some("k")).await;
    let anonymous = request(srv.addr, "GET", "/health", "", "").await;
    assert!(anonymous.starts_with("HTTP/1.1 200") && !anonymous.contains("secret-model"), "{anonymous}");
    let full = request(srv.addr, "GET", "/health", "Authorization: Bearer k\r\n", "").await;
    assert!(full.contains("secret-model"), "{full}");
    assert!(request(srv.addr, "GET", "/metrics", "", "").await.starts_with("HTTP/1.1 401"));
    assert!(request(srv.addr, "GET", "/metrics", "Authorization: Bearer k\r\n", "").await.contains("glimmer_up 1"));
}

#[tokio::test]
async fn new_work_is_refused_while_shutting_down() {
    let srv = start(None).await;
    srv.state.shutting_down.store(true, Ordering::Relaxed);
    let text = request(srv.addr, "POST", "/v1/chat/completions", "", &format!("{CHAT}}}")).await;
    assert!(text.starts_with("HTTP/1.1 503") && text.contains(SHUTDOWN_MESSAGE), "{text}");
    assert!(request(srv.addr, "GET", "/health", "", "").await.starts_with("HTTP/1.1 200"));
}

// ---- WebSocket ----

struct Ws(TcpStream);

async fn upgrade(addr: SocketAddr, session: &str, headers: &str) -> (TcpStream, String) {
    let mut s = TcpStream::connect(addr).await.unwrap();
    let req = format!(
        "GET /v1/stream/vision?session_id={session} HTTP/1.1\r\nHost: x\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n\
         Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n{headers}\r\n"
    );
    s.write_all(req.as_bytes()).await.unwrap();
    let mut head = Vec::new();
    while !head.ends_with(b"\r\n\r\n") {
        head.push(within("handshake", s.read_u8()).await.unwrap());
    }
    (s, String::from_utf8(head).unwrap())
}

impl Ws {
    async fn open(addr: SocketAddr, session: &str) -> Self {
        let (s, head) = upgrade(addr, session, "").await;
        assert!(head.starts_with("HTTP/1.1 101"), "{head}");
        let mut ws = Self(s);
        assert_eq!(ws.read().await["type"], "ready");
        ws
    }

    async fn frame(&mut self, opcode: u8, data: &[u8]) {
        let mut out = vec![0x80 | opcode];
        match data.len() {
            n @ 0..=125 => out.push(0x80 | n as u8),
            n => {
                out.push(0x80 | 126);
                out.extend((n as u16).to_be_bytes());
            }
        }
        out.extend([0; 4]); // a zero mask leaves the payload as it is
        out.extend(data);
        self.0.write_all(&out).await.unwrap();
    }

    async fn text(&mut self, v: serde_json::Value) {
        self.frame(1, v.to_string().as_bytes()).await;
    }

    async fn read(&mut self) -> serde_json::Value {
        within("message", async {
            let _ = self.0.read_u8().await.unwrap();
            let len = match self.0.read_u8().await.unwrap() {
                126 => usize::from(self.0.read_u16().await.unwrap()),
                127 => self.0.read_u64().await.unwrap() as usize,
                n => usize::from(n),
            };
            let mut buf = vec![0; len];
            self.0.read_exact(&mut buf).await.unwrap();
            serde_json::from_slice(&buf).unwrap()
        })
        .await
    }

    async fn read_until(&mut self, kind: &str) -> serde_json::Value {
        loop {
            let m = self.read().await;
            if m["type"] == kind {
                return m;
            }
            assert_ne!(m["type"], "error", "{m}");
        }
    }
}

fn png(shade: u8) -> Vec<u8> {
    let mut out = std::io::Cursor::new(Vec::new());
    let img = image::RgbImage::from_pixel(32, 32, image::Rgb([shade; 3]));
    img.write_to(&mut out, image::ImageFormat::Png).unwrap();
    out.into_inner()
}

fn finish(job: &JobRequest, content: &str) {
    let parsed = ParsedGlimmerReply { content: content.into(), ..Default::default() };
    let _ = job.event_tx.send(JobEvent::Finished {
        parsed,
        stats: GenerationStats::default(),
        finish_reason: "stop",
        logprobs: None,
    });
}

#[tokio::test]
async fn a_foreign_web_page_cannot_open_the_stream() {
    let srv = start(None).await;
    let (_, head) = upgrade(srv.addr, "mac-screen", "Origin: https://evil.example\r\n").await;
    assert!(head.starts_with("HTTP/1.1 403"), "{head}");
    let (_, head) = upgrade(srv.addr, "mac-screen", "Origin: http://localhost:3000\r\n").await;
    assert!(head.starts_with("HTTP/1.1 101"), "{head}");
    let post = request(srv.addr, "POST", "/v1/stream/vision/s/frame", "Origin: https://evil.example\r\n", "{}").await;
    assert!(post.starts_with("HTTP/1.1 403"), "{post}");
}

#[tokio::test]
async fn a_camera_that_reconnects_keeps_working_after_the_old_connection_ends() {
    let mut srv = start(None).await;
    let mut old = Ws::open(srv.addr, "cam").await;
    old.text(serde_json::json!({"type": "config", "min_interval_ms": 0, "keep_alive_secs": 0})).await;
    old.read_until("config_ack").await;
    old.frame(2, &png(0)).await;
    let stuck = within("watch job", srv.jobs.recv()).await.unwrap();

    // The camera comes back before the server has noticed that the old connection is gone.
    let mut new = Ws::open(srv.addr, "cam").await;
    drop(old);
    until("old watch job cancelled", || stuck.cancel.load(Ordering::Relaxed)).await;
    drop(stuck);

    for shade in [120u8, 250] {
        new.frame(2, &png(shade)).await;
        let job = within("watch job after reconnect", srv.jobs.recv()).await.unwrap();
        assert!(!job.cancel.load(Ordering::Relaxed), "new work must not start out cancelled");
        finish(&job, "{\"detected\": true}");
        assert_eq!(new.read_until("event").await["json"]["detected"], true);
    }
}

#[tokio::test]
async fn queries_stream_in_order_and_stop_with_their_connection_or_session() {
    let mut srv = start(None).await;
    let mut ws = Ws::open(srv.addr, "cam").await;
    ws.text(serde_json::json!({"type": "config", "mode": "memory"})).await;
    ws.frame(2, &png(9)).await;
    ws.read_until("frame_encoded").await;

    ws.text(serde_json::json!({"type": "query", "id": "q1", "prompt": "what?", "stream": true})).await;
    let job = within("query", srv.jobs.recv()).await.unwrap();
    for part in ["a ", "red ", "car"] {
        let delta = StreamDelta::Content(part.into());
        job.event_tx.send(JobEvent::Delta { delta, logprobs: Vec::new() }).unwrap();
    }
    finish(&job, "a red car");
    drop(job);
    let mut text = String::new();
    let result = loop {
        let m = ws.read().await;
        match m["type"].as_str().unwrap() {
            "query_delta" => text += m["content"].as_str().unwrap(),
            "query_result" => break m,
            other => panic!("{other}: {m}"),
        }
    };
    assert_eq!((text.as_str(), result["id"].as_str()), ("a red car", Some("q1")));

    // Disconnecting stops a running query.
    ws.text(serde_json::json!({"type": "query", "prompt": "and now?"})).await;
    let job = within("query", srv.jobs.recv()).await.unwrap();
    drop(ws);
    until("query cancelled", || job.cancel.load(Ordering::Relaxed)).await;
    drop(job);

    // So does deleting the session, for a query that came in over HTTP.
    let addr = srv.addr;
    let http = tokio::spawn(async move {
        request(addr, "POST", "/v1/stream/vision/cam/query", "", r#"{"prompt":"over http"}"#).await
    });
    let job = within("query", srv.jobs.recv()).await.unwrap();
    assert!(request(srv.addr, "DELETE", "/v1/stream/vision/cam", "", "").await.contains("\"deleted\":true"));
    until("query cancelled", || job.cancel.load(Ordering::Relaxed)).await;
    drop(job);
    assert!(within("http reply", http).await.unwrap().starts_with("HTTP/1.1 400"));
}

#[tokio::test]
async fn deleting_a_session_closes_its_connections() {
    let srv = start(None).await;
    let mut ws = Ws::open(srv.addr, "cam").await;
    assert!(request(srv.addr, "DELETE", "/v1/stream/vision/cam", "", "").await.contains("\"deleted\":true"));
    let mut rest = Vec::new();
    within("close", ws.0.read_to_end(&mut rest)).await.unwrap();
}

#[tokio::test]
async fn structured_output_rejects_unsafe_stops_and_missing_schema() {
    let srv = start(None).await;
    for opts in [r#""response_format":{"type":"json_object"},"stop":["}"]"#,
                 r#""response_format":{"type":"json_schema","json_schema":{"strict":true}}"#] {
        let body = format!("{CHAT},{opts}}}");
        let response = request(srv.addr, "POST", "/v1/chat/completions", "", &body).await;
        assert!(response.starts_with("HTTP/1.1 400"), "{response}");
    }
}

#[test]
fn a_query_waits_for_frame_decode_and_clear_cancels_the_result() {
    tokio::runtime::Builder::new_current_thread().enable_all().max_blocking_threads(1)
        .build().unwrap().block_on(async {
        let mut srv = start(None).await;
        let mut ws = Ws::open(srv.addr, "cam").await;
        ws.text(serde_json::json!({"type":"config","mode":"on_demand"})).await;
        ws.read_until("config_ack").await;
        let (tx, rx) = std::sync::mpsc::channel::<()>();
        let hold = tokio::task::spawn_blocking(move || rx.recv_timeout(Duration::from_secs(5)));
        ws.frame(2, &png(8)).await;
        until("frame handed to worker", || srv.state.streams.metrics.frames_received_total.load(Ordering::Relaxed) == 1).await;
        ws.text(serde_json::json!({"type":"query","id":"before","prompt":"What is visible?"})).await;
        ws.text(serde_json::json!({"type":"ping"})).await;
        assert_eq!(ws.read().await["type"], "pong");
        tx.send(()).unwrap();
        hold.await.unwrap().unwrap();
        let job = within("query", srv.jobs.recv()).await.unwrap();
        ws.text(serde_json::json!({"type":"clear"})).await;
        ws.read_until("cleared").await;
        assert!(job.cancel.load(Ordering::Acquire));
        finish(&job, "old frame");
        drop(job);
        ws.text(serde_json::json!({"type":"ping"})).await;
        assert_eq!(ws.read().await["type"], "pong");
    });
}

#[tokio::test]
async fn a_failed_frame_does_not_reuse_older_history() {
    let mut srv = start(None).await;
    let mut ws = Ws::open(srv.addr, "cam").await;
    ws.text(serde_json::json!({"type":"config","mode":"on_demand"})).await;
    ws.read_until("config_ack").await;
    ws.frame(2, &png(8)).await;
    ws.text(serde_json::json!({"type":"query","prompt":"first"})).await;
    let job = within("first query", srv.jobs.recv()).await.unwrap();
    finish(&job, "first");
    drop(job);
    ws.read_until("query_result").await;
    ws.frame(2, b"invalid image").await;
    ws.read_until("error").await;
    ws.text(serde_json::json!({"type":"query","prompt":"what changed?"})).await;
    let err = ws.read_until("error").await;
    assert!(err.to_string().contains("latest frame failed"), "{err}");
    ws.frame(2, &png(9)).await;
    ws.text(serde_json::json!({"type":"query","prompt":"try again"})).await;
    let job = within("replacement query", srv.jobs.recv()).await.unwrap();
    finish(&job, "replacement");
    drop(job);
    ws.read_until("query_result").await;
}

/// Slow downloads take all ingest workers. A long text prompt only has to be tokenized and must not wait
/// for them.
#[tokio::test]
async fn slow_media_does_not_hold_up_text() {
    let mut srv = start(None).await;
    let _all = Arc::clone(&srv.state.ingest_sem).acquire_owned().await.unwrap(); // the only worker here
    let body = format!(r#"{{"model":"m","messages":[{{"role":"user","content":"{}"}}]}}"#, "a".repeat(5000));
    let _conn = send(srv.addr, "POST", "/v1/chat/completions", "", &body).await;
    let job = within("a 5 KB text prompt", srv.jobs.recv()).await.unwrap();
    assert!(job.pre_tokenized.is_some());
}

/// A reply as the scheduler reports it, from its text in the model's own format.
fn finish_parsed(job: &JobRequest, text: &[(u32, &str)], finish_reason: &'static str) {
    let mut p = glimmer_core::tokenizer::GlimmerStreamParser::new(job.started_in_user);
    for &(id, piece) in text {
        p.push_token_deltas(id, piece);
    }
    p.flush_all();
    let _ = job.event_tx.send(JobEvent::Finished {
        parsed: p.finalize(),
        stats: GenerationStats::default(),
        finish_reason,
        logprobs: None,
    });
}

/// The same reply through all three ways to get one from a vision stream: a query over WebSocket or HTTP,
/// and the watch prompt. A call that was cut off must not look like one that is ready to run.
#[tokio::test]
async fn vision_results_say_when_a_reply_was_cut_off() {
    use glimmer_core::tokenizer::{EOT_ID, MESSAGE_ID};
    use serde_json::json;
    let call = r#"<atem:function_calls><atem:invoke name="t"><atem:parameter name="a">1</atem:parameter>"#;
    let done = format!(r#"{call}<atem:parameter name="b">2</atem:parameter></atem:invoke></atem:function_calls>"#);
    let to_t = |body: String| vec![(0, " to=t".to_string()), (MESSAGE_ID, String::new()), (0, body)];
    let to_user = |body: &str| vec![(0, " to=user".to_string()), (MESSAGE_ID, String::new()), (0, body.to_string())];
    let ended = |mut r: Vec<(u32, String)>| { r.push((EOT_ID, String::new())); r };
    // Reply, finish reason, then the expected `truncated_tool_call`, arguments, `json` and `content`.
    let cases = [
        (vec![(0, " to=t".to_string())], "length", false, None, json!(null), ""),
        (to_t(String::new()), "length", true, None, json!(null), ""),
        (to_t("<atem:function_calls><atem:invoke name=\"t".into()), "length", true, None, json!(null), ""),
        (to_t(call.into()), "length", true, None, json!(null), ""),
        (to_t(format!("{call}<atem:parameter name=\"b\">2")), "length", true, None, json!(null), ""),
        (to_t(format!("{call}</atem:inv")), "length", true, None, json!(null), ""),
        (ended(to_t(done)), "tool_calls", false, Some(r#"{"a":1,"b":2}"#), json!(null), ""),
        (ended(to_user("a red car")), "stop", false, None, json!(null), "a red car"),
        (ended(to_user(r#"{"n": 12}"#)), "stop", false, None, json!({"n": 12}), r#"{"n": 12}"#),
        (to_user("12"), "length", false, None, json!(null), "12"), // could have become 123
        (to_user(r#"{"n": 1"#), "length", false, None, json!(null), r#"{"n": 1"#),
    ];
    let tools = json!([{"type": "function", "function": {"name": "t", "parameters": {
        "type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}, "required": ["a", "b"]
    }}}]);
    let mut srv = start(None).await;
    let mut ws = Ws::open(srv.addr, "cam").await;
    for (i, (reply, reason, truncated, arguments, parsed, content)) in cases.into_iter().enumerate() {
        let reply: Vec<(u32, &str)> = reply.iter().map(|(id, s)| (*id, s.as_str())).collect();
        ws.text(json!({
            "type": "config", "mode": "watch", "min_interval_ms": 0, "tools": tools, "reasoning_effort": "low"
        })).await;
        ws.read_until("config_ack").await;
        ws.frame(2, &png(if i % 2 == 0 { 0 } else { 250 })).await;
        finish_parsed(&within("watch job", srv.jobs.recv()).await.unwrap(), &reply, reason);
        let event = ws.read_until("event").await;

        let query = json!({"type": "query", "prompt": "call t", "tools": tools, "reasoning_effort": "low"});
        ws.text(query.clone()).await;
        finish_parsed(&within("query", srv.jobs.recv()).await.unwrap(), &reply, reason);
        let over_ws = ws.read_until("query_result").await;

        let (addr, body) = (srv.addr, query.to_string());
        let http = tokio::spawn(async move { request(addr, "POST", "/v1/stream/vision/cam/query", "", &body).await });
        finish_parsed(&within("query", srv.jobs.recv()).await.unwrap(), &reply, reason);
        let http = within("http reply", http).await.unwrap();
        let over_http: serde_json::Value = serde_json::from_str(&http[http.find("\r\n\r\n").unwrap() + 4..]).unwrap();

        for (how, got) in [("watch", event), ("ws", over_ws), ("http", over_http)] {
            let what = format!("case {i} over {how}: {got}");
            assert_eq!(got["finish_reason"], reason, "{what}");
            assert_eq!(got["truncated_tool_call"], truncated, "{what}");
            assert_eq!(got["json"], parsed, "{what}");
            assert_eq!(got["content"], content, "{what}");
            match arguments {
                None => assert!(got["tool_calls"].is_null(), "{what}"),
                Some(a) => {
                    assert_eq!(got["tool_calls"].as_array().unwrap().len(), 1, "{what}");
                    assert_eq!(got["tool_calls"][0]["function"]["arguments"], a, "{what}");
                }
            }
        }
    }
}
