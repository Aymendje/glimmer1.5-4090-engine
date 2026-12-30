//! Runs the real router over real sockets, with a scripted stand-in for the GPU scheduler.

use crate::scheduler::{
    write_reply, HealthSnapshot, IngestConfig, JobEvent, JobRequest, MetricsSnapshot, SchedulerCmd,
    SchedulerHandle, SCHED_STATE_IDLE, SHUTDOWN_MESSAGE,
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
        // None of these can be called.
        r#","tools":[{"function":{"name":"user"}}],"tool_choice":"required"}"#,
        r#","tools":[{"function":{"name":"self"}}],"tool_choice":"required"}"#,
        r#","tools":[{"function":{"name":"user"}},{"function":{"name":"commentary"}}],"tool_choice":"required"}"#,
        r#","tools":[{"type":"function","function":{}}],"tool_choice":"required"}"#,
        r#","tools":[{"function":{"name":""}}],"tool_choice":"required"}"#,
        r#","tools":[{"function":{"name":"a"}},{"type":"web_search"}]}"#,
        // Names that end the message header or the call's first tag too early.
        r#","tools":[{"function":{"name":"t<|message|>x"}}],"tool_choice":"required"}"#,
        r#","tools":[{"function":{"name":"t\">x"}}],"tool_choice":"required"}"#,
        r#","tools":[{"function":{"name":"t<|message|>x"}}],"tool_choice":{"type":"function","function":{"name":"t<|message|>x"}}}"#,
        r#","tools":[{"function":{"name":"t\">x"}}],"tool_choice":{"type":"function","function":{"name":"t\">x"}}}"#,
        r#","tools":[{"function":{"name":"a"}},{"function":{"name":"t\">x"}}]}"#,
        r#","tools":[{"function":{"name":"a "}}]}"#,
        r#","tools":[{"function":{"name":" user "}},{"function":{"name":"a"}}],"tool_choice":"required"}"#,
        r#","tools":[{"function":{"name":"a"}},{"function":{"name":"commentary\t"}}]}"#,
    ] {
        let body = format!("{CHAT}{extra}");
        let text = within(extra, request(srv.addr, "POST", "/v1/chat/completions", "", &body)).await;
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

/// The body may be 128 MB. Nobody has to wait for it to learn that the key is wrong.
#[tokio::test]
async fn a_request_without_the_key_is_refused_before_its_body_arrives() {
    let srv = start(Some("k")).await;
    for path in ["chat/completions", "stream/vision/cam/query", "stream/vision/cam/config", "stream/vision/cam/frame"] {
        for (key, refused) in [("", true), ("Authorization: Bearer wrong\r\n", true), ("Authorization: Bearer k\r\n", false)] {
            let mut s = TcpStream::connect(srv.addr).await.unwrap();
            let head = format!(
                "POST /v1/{path} HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: 1000000\r\n{key}\r\n{{"
            );
            s.write_all(head.as_bytes()).await.unwrap();
            let mut buf = [0u8; 12];
            let answer = tokio::time::timeout(Duration::from_millis(if refused { 5000 } else { 200 }), s.read_exact(&mut buf)).await;
            assert_eq!(answer.is_ok(), refused, "{path} {key:?}");
            if refused { assert_eq!(&buf, b"HTTP/1.1 401", "{path} {key:?}"); }
        }
    }
}

#[tokio::test]
async fn numbers_that_other_servers_accept_work_here_too() {
    let mut srv = start(None).await;
    let post = |extra: &str| {
        let (addr, body) = (srv.addr, format!(r#"{CHAT},"stream":true{extra}}}"#));
        async move { send(addr, "POST", "/v1/chat/completions", "", &body).await }
    };
    for (extra, top_k, seed) in [
        ("", 20, None), (r#","top_k":-1"#, 0, None), (r#","top_k":0"#, 0, None), (r#","top_k":7"#, 7, None),
        (r#","seed":5"#, 20, Some(5)), (r#","seed":-2"#, 20, Some(-2i64 as u64)),
        (r#","seed":18446744073709551615"#, 20, Some(u64::MAX)),
        (r#","seed":-9223372036854775808"#, 20, Some(1 << 63)),
    ] {
        let _open = post(extra).await;
        let job = within(extra, srv.jobs.recv()).await.unwrap();
        assert_eq!(job.params.top_k, top_k, "{extra}");
        if let Some(seed) = seed { assert_eq!(job.params.seed, seed, "{extra}"); }
    }
    // -1 asks for a random seed.
    let mut seeds = Vec::new();
    for _ in 0..2 {
        let _open = post(r#","seed":-1"#).await;
        seeds.push(within("seed", srv.jobs.recv()).await.unwrap().params.seed);
    }
    assert!(seeds[0] != seeds[1] && !seeds.contains(&u64::MAX), "{seeds:?}");
    // What can't be understood is refused in the format that OpenAI clients read.
    for bad in [r#","top_k":-2"#, r#","top_k":"many""#, r#","seed":1.5"#, r#","seed":18446744073709551616"#,
        r#","seed":-9223372036854775809"#, r#","seed":1e30"#, r#","top_logprobs":-1"#, r#","messages":3"#, ",,"] {
        let text = within(bad, request(srv.addr, "POST", "/v1/chat/completions", "", &format!("{CHAT}{bad}}}"))).await;
        assert!(text.starts_with("HTTP/1.1 400") && text.contains("invalid_request_error"), "{bad}\n{text}");
    }
    assert!(srv.jobs.try_recv().is_err());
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
                 r#""response_format":{"type":"json_schema","json_schema":{"strict":true}}"#,
                 // Limits that nothing meets, one the engine can't check exactly, and one that parsing has rounded.
                 r#""response_format":{"type":"json_schema","json_schema":{"name":"n","schema":{"maximum":9007199254740992,"enum":[9007199254740993]}}}"#,
                 r#""response_format":{"type":"json_schema","json_schema":{"name":"n","schema":{"type":"integer","multipleOf":9007199254740993}}}"#,
                 r#""response_format":{"type":"json_schema","json_schema":{"name":"n","schema":{"maximum":9007199254740992.0,"enum":[9007199254740993]}}}"#] {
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

/// Larger than any frame may be, but smaller than what the server reads at all.
#[tokio::test]
async fn frames_that_are_too_large_are_refused() {
    let srv = start(None).await;
    // As a picture, and as JSON, which may be larger because of its base64.
    for (kind, size) in [("image/jpeg", (16 << 20) + 1), ("application/json", 23 << 20)] {
        let mut s = TcpStream::connect(srv.addr).await.unwrap();
        let head = format!("POST /v1/stream/vision/big/frame HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\
            Content-Type: {kind}\r\nContent-Length: {size}\r\n\r\n");
        let mut text = Vec::new();
        within("the answer", async {
            s.write_all(head.as_bytes()).await.unwrap();
            s.write_all(&vec![b'x'; size]).await.unwrap();
            s.read_to_end(&mut text).await.unwrap();
        }).await;
        let text = String::from_utf8_lossy(&text);
        assert!(text.starts_with("HTTP/1.1 400") && text.contains("frame exceeds 16 MiB limit"), "{kind}: {text}");
    }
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

const START: &str = "<|start|>";
const MESSAGE: &str = "<|message|>";
const EOM: &str = "<|eom|>";
const EOT: &str = "<|eot|>";

fn tool(name: &str) -> serde_json::Value {
    serde_json::json!({"type": "function", "function": {"name": name, "parameters": {
        "type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}
    }}})
}

/// Send a chat request with `extra` fields, and let `reply` be written for it.
async fn chat(extra: serde_json::Value, stream: bool, reply: &[&str]) -> String {
    let mut srv = start(None).await;
    let mut body: serde_json::Value = serde_json::from_str(&format!("{CHAT}}}")).unwrap();
    body["stream"] = stream.into();
    body["reasoning_effort"] = "low".into();
    body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
    let addr = srv.addr;
    let http = tokio::spawn(async move { request(addr, "POST", "/v1/chat/completions", "", &body.to_string()).await });
    write_reply(within("job", srv.jobs.recv()).await.unwrap(), reply);
    within("reply", http).await.unwrap()
}

/// The streamed and the collected answer to the same request have the same text and the same logprobs.
#[tokio::test]
async fn streamed_and_collected_logprobs_are_those_of_the_visible_text() {
    let json = |s: &str| serde_json::from_str::<serde_json::Value>(s).unwrap();
    for (reply, stops, text, tokens) in [
        (&["ab", "cS", "TO", "Pd"][..], serde_json::json!(["STOP"]), "abc", &["ab"][..]), // a stop across three tokens
        (&["Hi!"], serde_json::json!("!"), "Hi", &[]),                                     // inside a token
        (&["ab", "cS", "TO", "x", "<|eot|>"], serde_json::json!(["STOP"]), "abcSTOx", &["ab", "cS", "TO", "x"]), // a false alarm
        (&["xa", "bc", "d"], serde_json::json!(["abcd", "cd"]), "x", &[]),                 // overlapping stops
        (&["é", "🚀", "<|eot|>"], serde_json::json!([]), "é🚀", &["é", "🚀"]),
    ] {
        let reply: Vec<&str> = [" to=user", "<|message|>"].into_iter().chain(reply.iter().copied()).collect();
        let extra = serde_json::json!({"stop": stops, "logprobs": true, "stream_options": {"include_usage": true}});
        let names = |lps: &serde_json::Value| -> Vec<(String, Vec<u8>)> {
            lps["content"].as_array().into_iter().flatten()
                .map(|l| (l["token"].as_str().unwrap().to_string(), serde_json::from_value(l["bytes"].clone()).unwrap())).collect()
        };
        let want: Vec<(String, Vec<u8>)> = tokens.iter().map(|t| (t.to_string(), t.as_bytes().to_vec())).collect();

        let mut extra_plain = extra.clone();
        extra_plain.as_object_mut().unwrap().remove("stream_options");
        let whole = chat(extra_plain, false, &reply).await;
        let whole = json(whole.split_once("\r\n\r\n").unwrap().1);
        assert_eq!(whole["choices"][0]["message"]["content"], text, "{whole}");
        assert_eq!(names(&whole["choices"][0]["logprobs"]), want, "{whole}");

        let stream = chat(extra, true, &reply).await;
        let events: Vec<serde_json::Value> = stream.lines().filter_map(|l| l.strip_prefix("data: ")).filter(|l| *l != "[DONE]").map(json).collect();
        let choices: Vec<_> = events.iter().filter_map(|e| e["choices"].get(0)).collect();
        let streamed: String = choices.iter().filter_map(|c| c["delta"]["content"].as_str()).collect();
        assert_eq!(streamed, text, "{stream}");
        assert_eq!(choices.iter().flat_map(|c| names(&c["logprobs"])).collect::<Vec<_>>(), want, "{stream}");
        // Every token that was written counts, also the hidden ones.
        let used = events.iter().find_map(|e| e["usage"]["completion_tokens"].as_u64());
        assert_eq!((used, whole["usage"]["completion_tokens"].as_u64()), (Some(reply.len() as u64), Some(reply.len() as u64)));
    }
}

#[tokio::test]
async fn a_stop_sequence_does_not_replace_a_required_call() {
    use serde_json::json;
    let note = [" to=commentary", MESSAGE, "taking a look"];
    let call = [" to=t", MESSAGE, "<atem:invoke name=\"t\">", "</atem:invoke>"];
    let answer = [EOM, START, " to=user", MESSAGE, "answer", "!"];
    let required = json!({"tools": [tool("t"), tool("other")], "tool_choice": "required", "stop": "!"});
    for stream in [false, true] {
        let text = chat(required.clone(), stream, &[&note[..], &["!"]].concat()).await;
        assert!(text.contains(r#""error":"#) && text.contains("the required tool call"), "{text}");
        assert!(!text.contains(r#""finish_reason":"stop""#) && !text.contains("[DONE]"), "{text}");
        assert!(!text.contains(r#""tool_calls":["#), "{text}");

        // Running out of tokens is not the model's choice, and says so.
        let mut short = required.clone();
        short["max_tokens"] = 3.into();
        let text = chat(short, stream, &note).await;
        assert!(text.contains(r#""finish_reason":"length""#) && !text.contains(r#""error":"#), "{text}");

        // After the call, a stop sequence is as good as anywhere else. The prompt opens the call itself if
        // there is only one tool.
        let mut single = required.clone();
        single["tools"] = json!([tool("t")]);
        for (request, call) in [(&required, &call[..]), (&single, &call[3..])] {
            let text = chat(request.clone(), stream, &[call, &answer].concat()).await;
            assert!(text.contains(r#""finish_reason":"tool_calls""#) && text.contains("answer"), "{text}");
            assert_eq!(text.matches(r#""name":"t""#).count(), 1, "{text}");
        }
        let optional = json!({"tools": [tool("t")], "stop": "!"});
        let text = chat(optional, stream, &answer[2..]).await;
        assert!(text.contains(r#""finish_reason":"stop""#) && text.contains("answer"), "{text}");
    }
}

/// With reasoning off, the default of a stream, the model says that it used a tool instead of calling it.
#[tokio::test]
async fn a_stream_with_tools_thinks_briefly_unless_told_otherwise() {
    use serde_json::json;
    for (config, query, effort) in [
        (json!({}), json!({}), "off"),
        (json!({"tools": [tool("t")]}), json!({}), "low"),
        (json!({}), json!({"tools": [tool("t")]}), "low"),
        (json!({"tools": [tool("t")], "tool_choice": "none"}), json!({}), "off"),
        (json!({"tools": [tool("t")], "reasoning_effort": "off"}), json!({}), "off"),
        (json!({"tools": [tool("t")]}), json!({"reasoning_effort": "off"}), "off"),
        (json!({"reasoning_effort": "high"}), json!({"tools": [tool("t")]}), "high"),
    ] {
        let mut srv = start(None).await;
        let mut ws = Ws::open(srv.addr, "cam").await;
        let with = |mut a: serde_json::Value, b: &serde_json::Value| {
            a.as_object_mut().unwrap().extend(b.as_object().unwrap().clone());
            a
        };
        ws.text(with(json!({"type": "config", "mode": "on_demand"}), &config)).await;
        ws.read_until("config_ack").await;
        ws.frame(2, &png(8)).await;
        ws.text(with(json!({"type": "query", "prompt": "Report the colour."}), &query)).await;
        let job = within("query", srv.jobs.recv()).await.unwrap();
        assert_eq!((job.effort.as_str(), job.started_in_user), (effort, effort == "off"), "{config} {query}");
    }
    // The proactive look at a new frame as well.
    let mut srv = start(None).await;
    let mut ws = Ws::open(srv.addr, "watch").await;
    ws.text(json!({"type": "config", "mode": "watch", "tools": [tool("t")]})).await;
    ws.read_until("config_ack").await;
    ws.frame(2, &png(8)).await;
    assert_eq!(within("watch", srv.jobs.recv()).await.unwrap().effort, "low");
}

#[tokio::test]
async fn only_tools_that_can_be_called_count() {
    use serde_json::json;
    let mut srv = start(None).await;
    for (names, choice, left, forced, must_call) in [
        (&["t"][..], "required", 1, Some("t"), false),
        (&["user", "t"], "required", 1, Some("t"), false),
        (&["t", "other"], "required", 2, None, true),
        (&["t", "self"], "auto", 1, None, false),
        (&["user"], "auto", 0, None, false),
        (&["t"], "none", 0, None, false),
    ] {
        let tools: Vec<_> = names.iter().map(|n| tool(n)).collect();
        let extra = json!({"tools": tools, "tool_choice": choice}).to_string();
        let _conn = send(srv.addr, "POST", "/v1/chat/completions", "", &format!("{CHAT},{}", &extra[1..])).await;
        let job = within("job", srv.jobs.recv()).await.unwrap();
        assert_eq!(job.tools.as_ref().map_or(0, Vec::len), left, "{extra}");
        assert_eq!(job.forced_tool_name.as_deref(), forced, "{extra}");
        assert_eq!((job.forced_tool_prefix.is_some(), job.require_tool_call), (forced.is_some(), must_call), "{extra}");
    }
}

/// `parallel_tool_calls: false` reaches the guard and the parser from every place it can be set.
#[tokio::test]
async fn one_tool_call_at_a_time_if_the_client_asks() {
    use serde_json::json;
    const CALL: &str = "<atem:invoke name=\"t\"></atem:invoke>";
    let twice = [" to=t", MESSAGE, CALL, EOM, START, " to=t", MESSAGE, CALL, EOT];
    let once = [&twice[..3], &[EOT]].concat();
    let number = json!({"type": "json_schema", "json_schema": {"name": "n", "schema": {"type": "integer", "minimum": 100, "maximum": 999}}});
    let then_json = [&twice[..5], &[" to=user", MESSAGE, "123", EOT]].concat();
    for stream in [false, true] {
        for (option, reply, calls) in [
            (json!({}), &twice[..], 2),
            (json!({"parallel_tool_calls": true}), &twice, 2),
            (json!({"parallel_tool_calls": null}), &twice, 2),
            (json!({"parallel_tool_calls": false}), &once, 1),
            // Without the call, the reply is as free as ever. With a schema, the answer still has to follow.
            (json!({"parallel_tool_calls": false}), &[" to=commentary", MESSAGE, "note", EOM, START, " to=t", MESSAGE, CALL, EOT], 1),
            (json!({"parallel_tool_calls": false, "response_format": number}), &then_json, 1),
        ] {
            let mut request = json!({"tools": [tool("t"), tool("other")]});
            request.as_object_mut().unwrap().extend(option.as_object().unwrap().clone());
            let text = chat(request, stream, reply).await;
            assert_eq!(text.matches(r#""name":"t""#).count(), calls, "{option}: {text}");
            assert!(text.contains(r#""finish_reason":"tool_calls""#), "{option}: {text}");
        }
    }

    let mut srv = start(None).await;
    let _conn = send(srv.addr, "POST", "/v1/chat/completions", "", &format!("{CHAT},\"parallel_tool_calls\":false}}")).await;
    assert!(within("chat", srv.jobs.recv()).await.unwrap().single_tool_call);
    let mut ws = Ws::open(srv.addr, "cam").await;
    ws.text(json!({"type": "config", "mode": "on_demand", "tools": [tool("t")], "reasoning_effort": "low"})).await;
    assert_eq!(ws.read_until("config_ack").await["config"]["parallel_tool_calls"], true);
    ws.frame(2, &png(9)).await;
    for (settings, query, single) in [
        (json!({}), json!({}), false),
        (json!({}), json!({"parallel_tool_calls": false}), true),
        (json!({}), json!({}), false), // that was for one query only
        (json!({"parallel_tool_calls": false}), json!({}), true),
        (json!({"max_tokens": 99}), json!({"tools": [tool("t")]}), true),
        (json!({}), json!({"parallel_tool_calls": true}), false),
        (json!({"parallel_tool_calls": true}), json!({}), false),
    ] {
        let what = format!("{settings} then {query}");
        let (mut settings, mut query) = (settings, query);
        settings["type"] = "config".into();
        ws.text(settings).await;
        ws.read_until("config_ack").await;
        query["type"] = "query".into();
        query["prompt"] = "What is this?".into();
        ws.text(query).await;
        let job = within("query", srv.jobs.recv()).await.unwrap();
        assert_eq!(job.single_tool_call, single, "{what}");
        write_reply(job, if single { &once } else { &twice });
        let calls = ws.read_until("query_result").await["tool_calls"].as_array().map_or(0, Vec::len);
        assert_eq!(calls, if single { 1 } else { 2 }, "{what}");
    }
    for (i, parallel) in [false, true].into_iter().enumerate() {
        ws.text(json!({"type": "config", "mode": "watch", "min_interval_ms": 0, "response_format": null, "parallel_tool_calls": parallel})).await;
        ws.read_until("config_ack").await;
        ws.frame(2, &png(120 + 100 * i as u8)).await;
        let job = within("watch", srv.jobs.recv()).await.unwrap();
        assert_eq!(job.single_tool_call, !parallel);
        write_reply(job, if parallel { &twice } else { &once });
        assert_eq!(ws.read_until("event").await["tool_calls"].as_array().unwrap().len(), if parallel { 2 } else { 1 });
    }
}

/// `tool_choice` in a vision stream: for one query, for the session, and through every way to set it.
#[tokio::test]
async fn vision_streams_obey_tool_choice() {
    use base64::Engine;
    use serde_json::json;
    const CALL: [&str; 4] = [" to=t", MESSAGE, "<atem:invoke name=\"t\"></atem:invoke>", EOT];
    const ANSWER: [&str; 4] = [" to=user", MESSAGE, "answer", EOT];
    /// Answer the next job. The model calls the tool if it may, and the result has to show the same.
    async fn answer(srv: &mut Server, allowed: bool, what: &str) {
        let job = within(what, srv.jobs.recv()).await.unwrap();
        assert_eq!(job.tools.as_ref().map_or(0, Vec::len), usize::from(allowed), "{what}");
        write_reply(job, if allowed { &CALL } else { &ANSWER });
    }
    fn check(got: &serde_json::Value, allowed: bool, what: &str) {
        let names: Vec<_> = got["tool_calls"].as_array().into_iter().flatten().map(|c| &c["function"]["name"]).collect();
        assert_eq!(names, if allowed { vec!["t"] } else { vec![] }, "{what}: {got}");
        assert_eq!(got["finish_reason"], if allowed { "tool_calls" } else { "stop" }, "{what}: {got}");
        assert_eq!(got["content"], if allowed { "" } else { "answer" }, "{what}: {got}");
    }
    async fn post(addr: SocketAddr, path: &str, body: &serde_json::Value) -> (bool, serde_json::Value) {
        let path = format!("/v1/stream/vision/cam/{path}");
        let text = within(&path, request(addr, "POST", &path, "", &body.to_string())).await;
        let body = serde_json::from_str(text.split_once("\r\n\r\n").unwrap().1).unwrap();
        assert!(text.starts_with("HTTP/1.1 200") || text.starts_with("HTTP/1.1 400"), "{text}");
        (text.starts_with("HTTP/1.1 200"), body)
    }

    let mut srv = start(None).await;
    let addr = srv.addr;
    let mut ws = Ws::open(addr, "cam").await;
    ws.text(json!({"type": "config", "mode": "on_demand", "tools": [tool("t")], "reasoning_effort": "low"})).await;
    assert_eq!(ws.read_until("config_ack").await["config"]["tool_choice"], "auto");
    ws.frame(2, &png(9)).await;
    let inline = |choice: serde_json::Value| json!({
        "image_base64": base64::engine::general_purpose::STANDARD.encode(png(9)), "config": {"tool_choice": choice}
    });

    // First how the session's settings change, if at all, then the fields of a query, then whether it may call.
    for (route, settings, query, allowed) in [
        ("", json!(null), json!({}), true),
        ("", json!(null), json!({"tool_choice": "none"}), false),
        ("", json!(null), json!({}), true), // that was for one query only
        ("", json!(null), json!({"tool_choice": {"type": "none"}, "tools": [tool("t")]}), false),
        ("", json!(null), json!({"tool_choice": "auto", "tools": []}), false),
        ("", json!(null), json!({"tool_choice": null}), true),
        ("ws", json!({"tool_choice": "none"}), json!({}), false),
        ("", json!(null), json!({"tools": [tool("t")]}), false), // new tools don't lift the session's ban
        ("", json!(null), json!({"tool_choice": "auto"}), true),
        ("ws", json!({"max_tokens": 100, "tools": [tool("t")]}), json!({}), false), // nor do other settings
        ("ws", json!({"tool_choice": null}), json!({}), true),
        ("config", json!({"tool_choice": "none"}), json!({}), false),
        ("config", json!({"tool_choice": "auto"}), json!({}), true),
        ("frame", inline(json!("none")), json!({}), false),
        ("frame", inline(json!("auto")), json!({}), true),
    ] {
        let what = format!("{route} {} then {query}", settings.to_string().chars().take(60).collect::<String>());
        match route {
            "" => {}
            "ws" => {
                let mut message = settings;
                message["type"] = "config".into();
                ws.text(message).await;
                ws.read_until("config_ack").await;
            }
            path => assert!(post(addr, path, &settings).await.0, "{what}"),
        }
        let mut query = query;
        query["prompt"] = "What is this?".into();
        let http = tokio::spawn({
            let query = query.clone();
            async move { post(addr, "query", &query).await }
        });
        answer(&mut srv, allowed, &what).await;
        check(&within("http", http).await.unwrap().1, allowed, &what);
        query["type"] = "query".into();
        ws.text(query).await;
        answer(&mut srv, allowed, &what).await;
        check(&ws.read_until("query_result").await, allowed, &what);
    }

    // A choice that a stream can't follow, or a tool it can't call, is refused before anything changes.
    let before = post(addr, "config", &json!({})).await.1;
    assert!(before["config"]["tool_choice"] == "auto" && before["config"]["reasoning_effort"] == "low", "{before}");
    for (field, value) in [
        ("tool_choice", json!("required")),
        ("tool_choice", json!({"type": "function", "function": {"name": "t"}})),
        ("tool_choice", json!("")),
        ("tool_choice", json!(0)),
        ("tools", json!([tool("t"), tool("t<|message|>x")])),
        ("tools", json!([tool("t"), tool("t\">x")])),
    ] {
        let hint = if field == "tools" { "tools[1]" } else { field };
        let bad = json!({"prompt": "x", "reasoning_effort": "off", field: value});
        let mut bad_frame = inline(json!(null));
        bad_frame["config"] = bad.clone();
        for (path, body) in [("config", &bad), ("query", &bad), ("frame", &bad_frame)] {
            let (ok, answer) = post(addr, path, body).await;
            assert!(!ok && answer.to_string().contains(hint), "{path} {bad}: {answer}");
        }
        for kind in ["config", "query"] {
            let mut message = bad.clone();
            message["type"] = kind.into();
            ws.text(message).await;
            let answer = ws.read().await;
            assert!(answer["type"] == "error" && answer.to_string().contains(hint), "{kind} {bad}: {answer}");
        }
        assert_eq!(post(addr, "config", &json!({})).await.1, before, "{bad}");
    }
    assert!(srv.jobs.try_recv().is_err(), "nothing refused may reach the scheduler");

    // The watch prompt, and the event that is kept for later.
    for (i, (choice, allowed)) in [(json!("none"), false), (json!(null), true), (json!("none"), false)].into_iter().enumerate() {
        ws.text(json!({"type": "config", "mode": "watch", "min_interval_ms": 0, "response_format": null, "tool_choice": choice})).await;
        ws.read_until("config_ack").await;
        for shade in [60, 240] {
            ws.frame(2, &png(shade - 20 * i as u8)).await;
            answer(&mut srv, allowed, "watch").await;
            let event = ws.read_until("event").await;
            check(&event, allowed, "watch");
            let mut stored = srv.state.streams.list_summaries()[0].last_event.clone().unwrap();
            stored["timings"] = event["timings"].clone(); // printed and read back, they may be rounded
            assert_eq!(stored, event);
        }
    }
}

/// The same reply through all three ways to get one from a vision stream: a query over WebSocket or HTTP,
/// and the watch prompt. Nothing in a reply that was cut off may look ready to use.
#[tokio::test]
async fn vision_results_say_when_a_reply_was_cut_off() {
    use serde_json::json;
    const ONE: &str = r#"<atem:function_calls><atem:invoke name="t"><atem:parameter name="a">1</atem:parameter>"#;
    const TWO: &str = r#"<atem:parameter name="b">2</atem:parameter></atem:invoke>"#;
    const CLOSE: &str = "</atem:function_calls>";
    let to_t = |rest: &[&'static str]| [&[" to=t", MESSAGE], rest].concat();
    let to_user = |rest: &[&'static str]| [&[" to=user", MESSAGE], rest].concat();
    let called_then = |rest: Vec<&'static str>| [to_t(&[ONE, TWO, CLOSE, EOM, START]), rest].concat();
    // A number from 100 to 999, or no schema at all.
    let (three_digits, free) = (true, false);
    let args = Some(r#"{"a":1,"b":2}"#);
    // Reply, schema, `finish_reason`, `truncated_tool_call`, arguments of the only call, `json`, `content`.
    let cases = [
        (vec![" to=t"], free, "length", false, None, json!(null), ""),
        (to_t(&[]), free, "length", true, None, json!(null), ""),
        (to_t(&["<atem:function_calls><atem:invoke name=\"t"]), free, "length", true, None, json!(null), ""),
        (to_t(&[ONE]), free, "length", true, None, json!(null), ""),
        (to_t(&[ONE, "<atem:parameter name=\"b\">2"]), free, "length", true, None, json!(null), ""),
        (to_t(&[ONE, "</atem:inv"]), free, "length", true, None, json!(null), ""),
        (to_t(&[ONE, TWO, "</atem:func"]), free, "length", true, None, json!(null), ""),
        // The call is complete here, but the reply isn't: more could have followed.
        (to_t(&[ONE, TWO]), free, "length", false, None, json!(null), ""),
        (to_t(&[ONE, TWO, CLOSE]), free, "length", false, None, json!(null), ""),
        (called_then(vec![" to=t"]), free, "length", false, None, json!(null), ""),
        (called_then(to_t(&[ONE])), free, "length", true, None, json!(null), ""),
        (called_then(to_user(&["12"])), three_digits, "length", false, None, json!(null), "12"),
        (to_user(&["12"]), three_digits, "length", false, None, json!(null), "12"),
        (to_user(&[r#"{"n": 1"#]), free, "length", false, None, json!(null), r#"{"n": 1"#),
        // Complete, also if the last allowed token is the one that ends the reply.
        (to_t(&[ONE, TWO, CLOSE, EOT]), free, "tool_calls", false, args, json!(null), ""),
        (called_then(to_user(&["123", EOT])), three_digits, "tool_calls", false, args, json!(123), "123"),
        (to_user(&["a red car", EOT]), free, "stop", false, None, json!(null), "a red car"),
        (to_user(&[r#"{"n": 12}"#, EOT]), free, "stop", false, None, json!({"n": 12}), r#"{"n": 12}"#),
    ];
    let mut srv = start(None).await;
    let mut ws = Ws::open(srv.addr, "cam").await;
    let mut shade = 0;
    for (reply, schema, reason, truncated, arguments, parsed, content) in cases {
        for at_max_tokens in [true, false] {
            // 16 is the smallest limit a stream takes, so think until the reply ends exactly there.
            let thoughts = 16 - 4 - reply.len();
            let think = [&[" to=self", MESSAGE], &vec!["h"; thoughts][..], &[EOM, START]].concat();
            let reply = if at_max_tokens { [&think[..], &reply].concat() } else { reply.clone() };
            let write = |job: JobRequest| {
                assert_eq!(job.params.max_tokens, if at_max_tokens { 16 } else { 2048 });
                assert_eq!(job.params.json_constrained, schema);
                assert_eq!(write_reply(job, &reply), at_max_tokens || reason != "length", "{reply:?}");
            };
            let format = if schema {
                json!({"type": "json_schema", "json_schema": {"name": "n", "schema": {
                    "type": "integer", "minimum": 100, "maximum": 999
                }}})
            } else {
                json!(null)
            };
            ws.text(json!({
                "type": "config", "mode": "watch", "min_interval_ms": 0, "reasoning_effort": "low",
                "tools": [tool("t")], "response_format": format, "max_tokens": if at_max_tokens { 16 } else { 2048 }
            })).await;
            ws.read_until("config_ack").await;
            shade = 250 - shade;
            ws.frame(2, &png(shade)).await;
            write(within("watch job", srv.jobs.recv()).await.unwrap());
            let event = ws.read_until("event").await;
            let mut stored = srv.state.streams.list_summaries()[0].last_event.clone().unwrap();
            stored["timings"] = event["timings"].clone(); // printed and read back, they may be rounded
            assert_eq!(stored, event);

            let query = json!({"type": "query", "prompt": "call t", "stream": true, "response_format": format});
            ws.text(query.clone()).await;
            write(within("query", srv.jobs.recv()).await.unwrap());
            let over_ws = loop {
                let m = ws.read().await;
                if m["type"] == "query_result" {
                    break m;
                }
                assert!(m["type"] != "error" && m.get("tool_calls").is_none(), "calls only come with the result: {m}");
            };

            let (addr, body) = (srv.addr, query.to_string());
            let http = tokio::spawn(async move { request(addr, "POST", "/v1/stream/vision/cam/query", "", &body).await });
            write(within("query", srv.jobs.recv()).await.unwrap());
            let http = within("http reply", http).await.unwrap();
            let over_http: serde_json::Value = serde_json::from_str(&http[http.find("\r\n\r\n").unwrap() + 4..]).unwrap();

            for (how, got) in [("watch", event), ("ws", over_ws), ("http", over_http)] {
                let what = format!("{reply:?} over {how}: {got}");
                assert_eq!(got["finish_reason"], reason, "{what}");
                assert_eq!(got["truncated_tool_call"], truncated, "{what}");
                assert_eq!(got.get("json"), Some(&parsed), "{what}");
                assert_eq!(got["content"], content, "{what}");
                let calls: Option<Vec<_>> = got["tool_calls"].as_array().map(|calls| {
                    calls.iter().map(|c| c["function"]["arguments"].as_str().unwrap()).collect()
                });
                assert_eq!(calls, arguments.map(|a| vec![a]), "{what}");
            }
        }
    }

    // Tools without a name are refused like in a chat request.
    let nameless = json!([{"type": "function", "function": {}}]);
    for body in [json!({"type": "config", "tools": nameless}), json!({"type": "query", "prompt": "x", "tools": nameless})] {
        ws.text(body).await;
        let m = ws.read().await;
        assert!(m["type"] == "error" && m.to_string().contains("has no name"), "{m}");
    }
    assert!(srv.jobs.try_recv().is_err());
}
