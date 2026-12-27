# `glimmer1.5-4090-engine`

A dedicated, from-scratch **Rust + `sm_89` CUDA** inference engine built specifically for **Meta Muse Glimmer 1.5 30B (EXL3) + DFlash 2 + 50L ViT** on a single **NVIDIA RTX 4090 (`sm_89`, 24 GiB GDDR6X)** with host DDR4 RAM offloading.

No multi-GPU, multi-architecture, or generic backend abstraction layers — every CUDA kernel, hybrid KV layout, speculative drafter op, and PCIe DMA path is tuned specifically for AD102 (`sm_89`) and Muse Glimmer 1.5's exact architecture (`52L = 39 SWA + 13 Global NoPE`, `d=6656`, `ff=19968`, `GQA 32:2`, `D=128`, native **1,048,576-token** context, plus 5-layer DFlash 2 drafter and 50-layer ViT vision/video encoder).

For a complete technical blueprint of every kernel, memory layout, speculative decoding algorithm, KV cache invariant, and security control, see **[ARCHITECTURE.md](ARCHITECTURE.md)**. For the full chronological benchmark ledger, rejected experiments, research paper survey, and audit resolution matrix, see **[OPTIMIZATION_AND_LITERATURE.md](OPTIMIZATION_AND_LITERATURE.md)**.

---

## Key Capabilities (`v2.15.0`)

- **Native 1M Context in 24 GiB VRAM**:
  - 39 Sliding-Window Attention layers in **exact FP16** (`swa_q8=0`, 2,560-token ring per slot) + 13 Global NoPE layers in 128B-aligned **Planar `uint4` (`Q4_0`)** paged blocks (`22,946 / 24,564 MiB` idle VRAM with `max_ctx=1,048,576` and `max_batch=16`).
- **Lossless DFlash 2 + Joint-Frontier DDTree + SWA-Aware Suffix Grafting**:
  - Branching tree drafting (`K=4`, 16-token parallel verification) with exact greedy parity and TVD=0 max-coupling sampling, **dynamic 16-row joint-frontier allocation** across `B=2..4`, **SWA-aware Suffix-Retrieval Grafting** (`GLIMMER_SUFFIX_DRAFT=1`, recovering `+31–36%` decode speed on 8K+ code edits & RAG quotes beyond DFlash 2's 2,048-token SWA window with zero short-JSON/prose regression), **batched DFlash tap recording** so concurrent prefills never starve speculation (`6.3×` faster streaming during 26K cold prefill), **shared Q-tiled Split-K Global Q4 batched attention** (`128 regs`, `0 spill`, 1-wave SM occupancy), and **2-launch fused all-layer KV compaction**.
- **Continuous Batching, Reasoning-Safe Prefix Caching & Paged Radix Sharing (`B=1..16`)**:
  - Unified paged global KV pool with **system+tools boundary + prompt-end pooled SWA snapshots** (`97%–99%` cache reuse across multi-turn reasoning chats even when OpenAI clients drop `reasoning_content`, and `13×` faster cold-chat TTFT with shared system prompts), 128-bit `MediaSpanIdentity` + `abl_on` prefix hashing, weight+tokenizer+ABL content-fingerprinted `GKP5`/`GKP6` atomic snapshots (`glimmer-kv-fp-v2`), non-blocking fast-finish pooled SWA snapshotting (`0.04 ms` median SSE finish tail), and priority preemption with pinned DDR4 + optional NVMe pause/resume.
- **Zero-Extra-VRAM Non-Blocking Multimodal & Document Pipeline**:
  - GPU-streamed 50-layer ViT (`0.00 GiB` permanent VRAM) with **async bounded CPU ingest workers** (`Semaphore(4)` + `spawn_blocking` covering HTTP fetches, PDF rasterization, video `ffmpeg` extraction, Office unzip, audio STT, and `>= 4 KB` plain-text BPE tokenization) supporting images (`data:` & URLs), video (`ffmpeg` + Lanczos + `temporal_pair` 2×2 pooling + scene detection), **Hybrid Digital + Scanned PDF OCR** (up to 128 pages @ 185 DPI with `pdfinfo` count validation and zero-copy `Arc` DDR4 LRU caching), Office documents (`.docx`, `.xlsx`, `.pptx` with zip-slip validation and 16 MiB/entry + 32 MiB archive caps), and optional OpenAI-compatible Speech-to-Text (`GLIMMER_STT_URL`).
- **Real-Time Push Vision Streaming (`WS /v1/stream/vision` + Companion HTTP API)**:
  - Push camera/screen frames into always-active `watch`, `memory`, or `on_demand` sessions with CPU `8×6` tile-diff change gating (`~1.6–2.2 ms`, 0% GPU on static frames), validated ROI cropping, generation-guarded clear/history isolation, and warm rolling visual queries.
- **Hardened OpenAI-Compatible Server, Schema Engine & Exact Tokenizer**:
  - `/v1/chat/completions` (streaming SSE + non-streaming, `reasoning_effort`, `tools`, `tool_choice` including `required` & named ATEM tool calls with schema-aware type preservation & key order preservation, multi-branch `anyOf`/`oneOf` + escaped-string `enum`/`const` + memoized `$ref` DAG `response_format` JSON Schema FSM with O(1) first-byte prefilter and off-thread HTTP 400 validation, exact byte-aligned `logprobs`, `logit_bias`, `stop`, `stream_options.include_usage`), `/v1/models`, heartbeat-monitored `/health` (`503` on dead/stalled scheduler), and Prometheus `/metrics`.
  - Segment-based chat template encoder (immune to `<|eot|>` / control-token injection while preserving literal `<|` text), SplitMix64 RNG seeding across parallel unseeded draws, stateful incremental UTF-8 token decoding (`U+FFFD`-free checkboxes & 4-byte emoji), automatic `LLAMA_VOCAB_PRE_TYPE_GPT4O` (`o200k`) recovery, SSRF-hardened DNS-pinned media fetches (`GLIMMER_ALLOW_PRIVATE_MEDIA_URLS=0` default), optional constant-time `GLIMMER_API_KEY` Bearer auth, and default security headers (`nosniff`, `DENY`, `no-referrer`, `no-store`).

---

## Verified RTX 4090 Benchmarks

Measured on an RTX 4090 (`24 GiB` GDDR6X, PCIe 4.0 x16) + DDR4 host running **Muse-Glimmer-1.5-30B-XQ-EXL3-4.45** + **DFlash2-Q3** + **mmproj-f16** at `1,048,576` KV capacity (`GLIMMER_SWA_Q8=0`, `GLIMMER_EXACT_PREFILL=1`, `GLIMMER_DFLASH_TREE=1`):

| Workload | Measured Throughput / Latency | Notes |
|---|---:|---|
| **Cold startup** | **~2.5 s** | `token_embd`, selector & `mmproj` remain in host RAM |
| **Idle VRAM (`1M` ctx, `B=16`)** | **22,946 / 24,564 MiB** | Exact FP16 SWA + Planar Q4_0 Global + `0 GiB` permanent ViT |
| **Solo `B=1` Greedy Code (256 tok)** | **187.6–376.7 tok/s** | Lossless DDTree (`K=4`) + zero-overhead lazy tool-guard check |
| **8.3K Long-Context Code-Edit (793 tok)** | **580.6–601.6 tok/s** (`14.4–15.0 tok/st`) | **`+31%–+36%`** via SWA-aware Suffix-Retrieval Grafting (`443.5 tok/s` off) |
| **Strict JSON Schema (10 complex items)** | **360.5 tok/s** (`9.44 tok/step`) | O(1) first-byte FSM prefilter + multi-branch `anyOf` + `$ref` DAG |
| **15K Reasoning Chat Turn 2 / New Chat** | **97.4% / 99.1% cached** (`4.8 s` / `0.44 s`) | **`2.2–2.5×`** Turn 2/3 & **`13–15.6×`** shared-sys NewChat (`0%` before) |
| **Stream Decode During 26K Cold Prefill** | **13.2–18.7 tok/s** | **`6.3×`** faster via concurrent prefill DFlash + batched tap recording |
| **Solo `B=1` Sampled Code (`temp=0.6`)** | **173.3 tok/s** (`4.05+ tok/step`) | Exact TVD=0 max-coupling DDTree |
| **Solo `B=1` Greedy Prose (256 tok)** | **117.5 tok/s** (`2.92 tok/step`) | Lossless DDTree (`K=4`) |
| **Solo `B=1` @ 3.9K Full SWA** | **235.3 tok/s** (`5.80 tok/step`) | Full SWA window active |
| **Batched Decode (`B=2 / B=4 / B=16` short)** | **179.9 / 287.3 / 598.9–607.3 tok/s** | Continuous batching + joint-frontier DDTree + fast-finish pooled SWA |
| **Asymmetric `B=3` (2×200 Rust + 1×16 prose)** | **300.9–304.9 tok/s** (`+7.5–9.0%`) | Dynamic 16-row frontier + near-EOS row donation |
| **42K Long-Context Batched (`B=2 / B=4`)** | **180.5 / 215.4 tok/s** (`+14.3%` @ `B=4`) | Shared Q-tiled Split-K Global Q4 (`128 regs`, 1 wave) |
| **100.6K Context Batched (`B=1 / B=2 / B=4`)** | **294.4 / 318.0 / 368.6 tok/s** agg dec | `100,632`-token shared prefix (`512` tok in `2.29 s` @ `B=4`) |
| **Last-Token-to-`Finished` SSE Tail** | **0.04 ms median** (`58.5 ms` before) | Fast-finish before pooled SWA snapshot (`1,463×` reduction) |
| **Text Max ITL during 1.5s Slow Image URL** | **528.8 ms** (`2,044.8 ms` before) | Async CPU ingest workers eliminate 100% of HTTP fetch stall |
| **Cold Short Prefill (`32 / 70 tok`)** | **28.4 ms / 54.2 ms** | Specialized `BM=32` EXL3 GEMM path |
| **Push Vision Stream (static / live query)** | **1.6 ms CPU skip / 54 ms prefill** | Exact `earliest_valid_pos` sub-prefix SWA ring reuse |

---

## Workspace Layout

```text
glimmer1.5-4090-engine/
├── Cargo.toml
├── Dockerfile                          # Multi-stage CUDA 13.5 runtime image
├── docker-compose.yml                  # Standalone RTX 4090 deployment (`stop_grace_period: 30s`)
├── README.md                           # Quickstart, capabilities, and configuration
├── ARCHITECTURE.md                     # Kernels, VRAM/DDR4 layout, KV invariants, and security model
├── OPTIMIZATION_AND_LITERATURE.md      # Chronological A/B ledger, rejected ideas, literature survey & audit tracker
├── scripts/
│   └── glimmer_stream_client.py        # Zero-dependency screen/RTSP push streaming CLI
└── crates/
    ├── glimmer-core/                   # Pure Rust (tokenizer, UTF-8 stream parser, EXL3/GGUF mmap, JSON/ATEM FSMs)
    ├── glimmer-cuda/                   # Hand-tuned sm_89 CUDA kernels + Rust FFI
    ├── glimmer-runtime/                # Engine orchestration, DFlash 2 + DDTree + suffix grafting, paged KV, 50L ViT, ABL2
    ├── glimmer-server/                 # Axum OpenAI HTTP/SSE server + continuous batch scheduler + WS/HTTP vision streams
    ├── glimmer-cli/                    # CLI chat, parity suite, and long-context benchmark runner
    └── glimmer-bench/                  # RTX 4090 roofline and kernel parity microbenchmarks
```

---

## Quickstart

### Model Directory Layout

Place the Muse Glimmer 1.5 EXL3 weights, DFlash 2 drafter, tokenizer files, and optional `mmproj` / `.abl2` sidecars in `./models` (or set `GLIMMER_MODEL_DIR`):

- `vocab.json`, `merges.txt`, `tokenizer.json`
- EXL3 model weights (`dense.exl3`, `index.json`, etc.)
- DFlash 2 drafter GGUF (optional — enables speculative decoding)
- `mmproj` GGUF (optional — enables image/video/PDF vision)
- `.abl2` sidecar (optional — disable via `--no-abl`)

### Build & Run with Docker Compose

```bash
docker compose build
GLIMMER_MODEL_DIR=/path/to/muse-glimmer-1.5 docker compose up -d
curl -s http://127.0.0.1:8080/health | jq .
```

### Run via Docker CLI

```bash
docker build -t glimmer1.5-4090-engine:2.15.0 .

docker run --rm --gpus all --ulimit memlock=-1 -p 8080:8080 \
  -v /path/to/muse-glimmer-1.5:/models:ro \
  glimmer1.5-4090-engine:2.15.0 \
  --model-dir /models --max-ctx 1048576 --ubatch 1024
```

### Push Vision Streaming CLI

```bash
# Stream your screen into passive rolling memory (0% GPU while static)
python3 scripts/glimmer_stream_client.py \
  --url ws://127.0.0.1:8080 \
  --session screen --source screen --mode memory --max-vision-tokens 1024

# Stream an RTSP camera in proactive event watch mode
python3 scripts/glimmer_stream_client.py \
  --url ws://127.0.0.1:8080 \
  --session front-door --source rtsp://user:pass@cam/stream --mode watch --fps 1.0
```

---

## Key Configuration Flags & Env Vars

| Variable / Flag | Default | Purpose |
|---|---:|---|
| `GLIMMER_MODEL_NAME` / `--model-name` | `muse-glimmer-1.5` | Advertised model ID in `/v1/models` and `/health` |
| `GLIMMER_SWA_Q8` / `--swa-q8` | `0` (FP16) | Keep `0` for full FP16 SWA quality; `1` enables Q8_0 SWA rings |
| `GLIMMER_EXACT_PREFILL` / `--exact-prefill` | `1` (FP16) | Exact FP16 FFN prefill (set `0` for INT8 prefill) |
| `GLIMMER_PAUSED_DDR4_MAX_MB` / `--paused-ddr4-max-mb` | `49152` | Pinned DDR4 budget (MiB) for paused jobs before NVMe Tier-2 spill |
| `GLIMMER_DFLASH_TREE` | `1` | Enable DDTree branching speculative decoding |
| `GLIMMER_DFLASH_TREE_BRANCH` | `4` | DDTree branch factor (`1..=16`) |
| `GLIMMER_TREE_GREEDY_SCALE` / `GLIMMER_TREE_SAMPLE_MULT` | `0.50` / `1.0` | DDTree logit calibration for greedy / sampled drafting |
| `GLIMMER_SUFFIX_DRAFT` | `1` | Enable SWA-aware Suffix-Retrieval Grafting (`>= 6` tok outside SWA, `>= 12` inside) |
| `GLIMMER_DRAFT_VOCAB` / `--draft-vocab` | `0` (full) | Optional permuted draft vocab shortlist (`0` = full `202,048` vocab) |
| `GLIMMER_ADAPTIVE_SPEC` | `1` | Auto-throttle speculation when rolling yield drops below `1.10 tok/step` |
| `GLIMMER_LOG_TOP16_COVERAGE` | `0` | Diagnostic logging of rejected-target top-16 drafter coverage |
| `GLIMMER_EXL3_BM32` | `1` | Enable specialized `BM=32` short-prefill EXL3 GEMM |
| `GLIMMER_VISION_CACHE_MB` / `--vision-cache-mb` | `2048` | Host RAM LRU cache for encoded images/PDF pages/video frames |
| `GLIMMER_API_KEY` / `--api-key` | *(unset)* | Optional constant-time Bearer auth key protecting `/v1/*` (and stream fallback) |
| `GLIMMER_ALLOW_PRIVATE_MEDIA_URLS` | `0` | Opt-in to allow fetching private/LAN/loopback HTTP(S) media URLs |
| `GLIMMER_STREAM_MAX_SESSIONS` | `16` | Maximum concurrent active `/v1/stream/vision` sessions (`1..=64`) |
| `GLIMMER_STREAM_API_KEY` | *(unset)* | Optional dedicated Bearer auth token for `/v1/stream/vision` endpoints |
| `GLIMMER_STT_URL` / `GLIMMER_STT_API_KEY` | *(unset)* | Optional OpenAI-compatible Whisper/STT endpoint for audio tracks |

### Security & Operational Defaults (`v2.15.0`)
- **SSRF Protection**: Remote `http(s)://` media URLs are resolved, checked against private/loopback/link-local/metadata/CGNAT/ULA/IPv4-mapped-IPv6 ranges, DNS-pinned via `--resolve`, and manually re-validated across up to 5 redirects unless `GLIMMER_ALLOW_PRIVATE_MEDIA_URLS=1`.
- **Archive & Upload Bounds**: Office `.docx`/`.xlsx`/`.pptx` extraction validates entry paths against zip-slip traversal, caps decompression at `16 MiB`/entry and `32 MiB`/archive, and uses a pure character-level tag stripper (zero DTD/XXE/XInclude surface). Request bodies cap at `128 MiB` and vision stream frames at `16 MiB`.
- **Auth & Default Headers**: Setting `GLIMMER_API_KEY` enforces constant-time Bearer auth across `/v1/chat/completions`, `/v1/models`, and `/v1/stream/vision/*`. All HTTP responses include `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `Permissions-Policy`, and `Cache-Control: no-store`.
- **Liveness & Graceful Shutdown**: `/health` returns `503` if the scheduler thread panics or stalls busy for `>120 s`; SIGTERM waits up to `20 s` for warm KV snapshot persistence inside Compose's `stop_grace_period: 30s`.
- **Verification**: `46/46` workspace unit tests (`glimmer-core` 23, `glimmer-runtime` 14, `glimmer-server` 9) run automatically inside the Docker builder stage with `0` compiler warnings.

---

## License

[MIT](LICENSE)
