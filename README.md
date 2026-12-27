# `glimmer1.5-4090-engine`

A dedicated, from-scratch **Rust + `sm_89` CUDA** inference engine built specifically for **Meta Muse Glimmer 1.5 30B (EXL3) + DFlash 2 + 50L ViT** on a single **NVIDIA RTX 4090 (`sm_89`, 24 GiB GDDR6X)** with host DDR4 RAM offloading.

No multi-GPU, multi-architecture, or generic backend abstraction layers — every CUDA kernel, hybrid KV layout, speculative drafter op, and PCIe DMA path is tuned specifically for AD102 (`sm_89`) and Muse Glimmer 1.5's exact architecture (`52L = 39 SWA + 13 Global NoPE`, `d=6656`, `ff=19968`, `GQA 32:2`, `D=128`, native **1,048,576-token** context, plus 5-layer DFlash 2 drafter and 50-layer ViT vision/video encoder).

For a complete deep-dive into every kernel, VRAM/DDR4 memory layout, DDTree verification algorithm, paged SWA reuse invariant, and rejected experiments, see **[ARCHITECTURE.md](ARCHITECTURE.md)**.

---

## Key Capabilities (`v2.13.0`)

- **Native 1M Context in 24 GiB VRAM**:
  - 39 Sliding-Window Attention layers in **exact FP16** (`swa_q8=0`, 2,560-token ring per slot) + 13 Global NoPE layers in 128B-aligned **Planar `uint4` (`Q4_0`)** paged blocks (`22,946 / 24,564 MiB` idle VRAM with `max_ctx=1,048,576` and `max_batch=16`).
- **Lossless DFlash 2 + Joint-Frontier DDTree Speculative Decoding**:
  - Branching tree drafting (`K=4`, 16-token parallel verification) with exact greedy parity and TVD=0 max-coupling sampling, **dynamic 16-row joint-frontier allocation** across `B=2..4` (reclaiming unused rows and donating rows from cooled-down / near-EOS requests), **shared Q-tiled Split-K Global Q4 batched attention** (`128 regs`, `0 spill`, 1-wave SM occupancy), and **2-launch fused all-layer KV compaction**.
- **Continuous Batching, Coalesced Offload & Paged Radix Prefix Sharing (`B=1..16`)**:
  - Unified paged global KV pool with 128-bit `MediaSpanIdentity` + `abl_on` prefix hashing, exact `earliest_valid_pos` sub-prefix SWA ring reuse, coalesced plane-major page park/restore (`GKP5`/`GKP6` fingerprinted atomic snapshots), non-blocking fast-finish pooled SWA snapshotting (`0.04 ms` median last-token-to-Finished tail), and priority preemption with pinned DDR4 + optional NVMe pause/resume.
- **Zero-Extra-VRAM Non-Blocking Multimodal & Document Pipeline**:
  - GPU-streamed 50-layer ViT (`0.00 GiB` permanent VRAM) with **async bounded CPU ingest workers** (`Semaphore(4)` + `spawn_blocking`, keeping concurrent text decode completely unblocked during HTTP fetches, PDF rasterization, and video demuxing) supporting images (`data:` & URLs), video (`ffmpeg` + Lanczos + `temporal_pair` 2×2 pooling + scene detection), **Hybrid Digital + Scanned PDF OCR** (up to 128 pages @ 185 DPI with zero-copy `Arc` DDR4 LRU vision caching), Office documents (`.docx`, `.xlsx`, `.pptx`), and optional OpenAI-compatible Speech-to-Text (`GLIMMER_STT_URL`).
- **Real-Time Push Vision Streaming (`WS /v1/stream/vision` + Companion HTTP API)**:
  - Push camera/screen frames into always-active `watch`, `memory`, or `on_demand` sessions with CPU `8×6` tile-diff change gating (`~1.6–2.2 ms`, 0% GPU on static frames), validated ROI cropping, generation-guarded clear/history isolation, and warm rolling visual queries.
- **OpenAI-Compatible Server & Exact Tokenizer**:
  - `/v1/chat/completions` (streaming SSE + non-streaming, `reasoning_effort`, `tools`, `tool_choice` including `required` & named ATEM tool calls, strict `response_format` JSON Schema FSM logit masking with nullable unions / `$ref` / `const`, exact byte-aligned `logprobs`, `logit_bias`, `stop`, `stream_options.include_usage`), `/v1/models`, `/health`, and Prometheus `/metrics`.
  - Stateful incremental UTF-8 token decoding across all streaming, non-streaming, FSM, and CLI paths (multi-token checkboxes, emoji, and non-ASCII sequences never split into `U+FFFD`), plus automatic `LLAMA_VOCAB_PRE_TYPE_GPT4O` (`o200k`, `\p{N}{1,3}`) recovery when a `llama4` pack carries a `QWEN35` single-digit fallback regex.

---

## Verified RTX 4090 Benchmarks

Measured on an RTX 4090 (`24 GiB` GDDR6X, PCIe 4.0 x16) + DDR4 host running **Muse-Glimmer-1.5-30B-XQ-EXL3-4.45** + **DFlash2-Q3** + **mmproj-f16** at `1,048,576` KV capacity (`GLIMMER_SWA_Q8=0`, `GLIMMER_EXACT_PREFILL=1`, `GLIMMER_DFLASH_TREE=1`):

| Workload | Measured Throughput / Latency | Notes |
|---|---:|---|
| **Cold startup** | **~2.5 s** | `token_embd`, selector & `mmproj` remain in host RAM |
| **Idle VRAM (`1M` ctx, `B=16`)** | **22,946 / 24,564 MiB** | Exact FP16 SWA + Planar Q4_0 Global + `0 GiB` permanent ViT |
| **Solo `B=1` Greedy Code (256 tok)** | **187.6–201.6 tok/s** (`4.69 tok/step`) | Lossless DDTree (`K=4`) + `GPT4O` (`o200k`) pre-tokenizer |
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
├── docker-compose.yml                  # Standalone RTX 4090 deployment
├── scripts/
│   └── glimmer_stream_client.py        # Zero-dependency screen/RTSP push streaming CLI
└── crates/
    ├── glimmer-core/                   # Pure Rust (tokenizer, UTF-8 stream parser, EXL3/GGUF mmap, JSON/ATEM FSMs)
    ├── glimmer-cuda/                   # Hand-tuned sm_89 CUDA kernels + Rust FFI
    ├── glimmer-runtime/                # Engine orchestration, DFlash 2 + DDTree, paged KV, 50L ViT, ABL2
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
docker build -t glimmer1.5-4090-engine:2.13.0 .

docker run --rm --gpus all --ulimit memlock=-1 -p 8080:8080 \
  -v /path/to/muse-glimmer-1.5:/models:ro \
  glimmer1.5-4090-engine:2.13.0 \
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
| `GLIMMER_DFLASH_TREE` | `1` | Enable DDTree branching speculative decoding |
| `GLIMMER_DFLASH_TREE_BRANCH` | `4` | DDTree branch factor (`1..=16`) |
| `GLIMMER_ADAPTIVE_SPEC` | `1` | Auto-throttle speculation when acceptance drops |
| `GLIMMER_EXL3_BM32` | `1` | Enable specialized `BM=32` short-prefill EXL3 GEMM |
| `GLIMMER_VISION_CACHE_MB` | `2048` | Host RAM LRU cache for encoded images/PDF pages/video frames |
| `GLIMMER_STREAM_API_KEY` | *(unset)* | Optional Bearer auth token for `/v1/stream/vision` endpoints |
| `GLIMMER_STT_URL` / `GLIMMER_STT_API_KEY` | *(unset)* | Optional OpenAI-compatible Whisper/STT endpoint for audio tracks |

---

## License

[MIT](LICENSE)
