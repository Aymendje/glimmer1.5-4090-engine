# `glimmer1.5-4090-engine`

A dedicated, from-scratch **Rust + `sm_89` CUDA** inference engine built specifically for **Meta Muse Glimmer 1.5 30B (EXL3) + DFlash 2 + 50L ViT** on a single **NVIDIA RTX 4090 (`sm_89`, 24 GiB GDDR6X)** with host DDR4 RAM offloading.

No multi-GPU, multi-architecture, or generic backend abstraction layers — every CUDA kernel, hybrid KV layout, speculative drafter op, and PCIe DMA path is tuned specifically for AD102 (`sm_89`) and Muse Glimmer 1.5's exact architecture (`52L = 39 SWA + 13 Global NoPE`, `d=6656`, `ff=19968`, `GQA 32:2`, `D=128`, native **1,048,576-token** context, plus 5-layer DFlash 2 drafter and 50-layer ViT vision/video encoder).

> **Unofficial project.** Not affiliated with or endorsed by Meta or NVIDIA. Model weights are not included and have their own license.

For a complete technical blueprint of every kernel, memory layout, speculative decoding algorithm, KV cache invariant, and security control, see **[ARCHITECTURE.md](ARCHITECTURE.md)**. For the full chronological benchmark ledger, rejected experiments, research paper survey, and audit resolution matrix, see **[OPTIMIZATION_AND_LITERATURE.md](OPTIMIZATION_AND_LITERATURE.md)**.

---

## Key Capabilities

- **Native 1M Context in 24 GiB VRAM**:
  - 39 Sliding-Window Attention layers in **exact FP16** (`swa_q8=0`, 2,560-token ring per slot) + 13 Global NoPE layers in 128B-aligned **Planar `uint4` (`Q4_0`)** paged blocks (about `23,300 / 24,564 MiB` idle VRAM with `max_ctx=1,048,576` and `max_batch=16`).
- **DFlash 2 + Joint-Frontier DDTree + SWA-Aware Suffix Grafting**:
  - Branching tree drafting (`K=4`, 16-token parallel verification) with TVD=0 max-coupling sampling (greedy replies can differ from plain decoding where two tokens have close scores), **dynamic 16-row joint-frontier allocation** across `B=2..8`, **SWA-aware Suffix-Retrieval Grafting** (`GLIMMER_SUFFIX_DRAFT=1`, recovering `+31–36%` decode speed on 8K+ code edits & RAG quotes beyond DFlash 2's 2,048-token SWA window with zero short-JSON/prose regression), **batched DFlash tap recording** so concurrent prefills never starve speculation (`6.3×` faster streaming during 26K cold prefill), **shared Q-tiled Split-K Global Q4 batched attention** (`128 regs`, `0 spill`, 1-wave SM occupancy), and **2-launch fused all-layer KV compaction**.
- **Continuous Batching, Reasoning-Safe Prefix Caching & Paged Radix Sharing (`B=1..16`)**:
  - Unified paged global KV pool with **system+tools boundary + prompt-end pooled SWA snapshots** (`97%–99%` cache reuse across multi-turn reasoning chats even when OpenAI clients drop `reasoning_content`, and `13×` faster cold-chat TTFT with shared system prompts), 128-bit `MediaSpanIdentity` + `abl_on` prefix hashing, checksummed atomic snapshots (`GKPB`/`GKPC`) tied to a full content hash of the weights, tokenizer and ABL sidecar, and separately to the drafter, non-blocking fast-finish pooled SWA snapshotting (`0.04 ms` median SSE finish tail), and priority preemption with pinned DDR4 + optional NVMe pause/resume.
- **Zero-Extra-VRAM Non-Blocking Multimodal & Document Pipeline**:
  - 50-layer ViT that borrows free pages of the text cache (no extra VRAM: 45 layers stay on the GPU next to short chats, 25 next to longer ones, none if text needs it all) with **async bounded CPU ingest workers** (`Semaphore(4)` + `spawn_blocking` covering HTTP fetches, PDF rasterization, video `ffmpeg` extraction, Office extraction, and audio STT, with separate workers for tokenizing long text) supporting images (`data:` & URLs), video (`ffmpeg` + Lanczos + `temporal_pair` 2×2 pooling + scene detection), **Hybrid Digital + Scanned PDF OCR** (up to 128 pages @ 185 DPI with `pdfinfo` count validation and zero-copy `Arc` DDR4 LRU caching), Office documents (`.docx`, `.xlsx`, `.pptx`, read in memory with 16 MiB/entry + 32 MiB archive caps), and optional OpenAI-compatible Speech-to-Text (`GLIMMER_STT_URL`).
- **Real-Time Push Vision Streaming (`WS /v1/stream/vision` + Companion HTTP API)**:
  - Push camera/screen frames into always-active `watch`, `memory`, or `on_demand` sessions with CPU `8×6` tile-diff change gating (`~1.6–2.2 ms`, 0% GPU on static frames), validated ROI cropping, generation-guarded clear/history isolation, and warm rolling visual queries.
- **Hardened OpenAI-Compatible Server, Schema Engine & Exact Tokenizer**:
  - `/v1/chat/completions` (streaming SSE + non-streaming, `reasoning_effort`, `tools`, `tool_choice` including `required` & named ATEM tool calls with schema-aware type preservation & key order preservation, `response_format` JSON Schema that is either enforced exactly or refused with HTTP 400 (see [Structured Output](#structured-output)), exact byte-aligned `logprobs`, `logit_bias`, `stop`, `stream_options.include_usage`), `/v1/models`, heartbeat-monitored `/health` (`503` on dead/stalled scheduler), and Prometheus `/metrics`.
  - Segment-based chat template encoder (immune to `<|eot|>` / control-token injection while preserving literal `<|` text), SplitMix64 RNG seeding across parallel unseeded draws, stateful incremental UTF-8 token decoding (`U+FFFD`-free checkboxes & 4-byte emoji), automatic `LLAMA_VOCAB_PRE_TYPE_GPT4O` (`o200k`) recovery, SSRF-hardened DNS-pinned media fetches (`GLIMMER_ALLOW_PRIVATE_MEDIA_URLS=0` default), optional constant-time `GLIMMER_API_KEY` Bearer auth, and default security headers (`nosniff`, `DENY`, `no-referrer`, `no-store`).

---

## Verified RTX 4090 Benchmarks

> The table was measured on `v2.15.0`. In a side-by-side run, `v2.16.0` had the same speed within 2% on code, edits, JSON, batches and prefill, and plain decoding was 4–5% faster. See [OPTIMIZATION_AND_LITERATURE.md §6](OPTIMIZATION_AND_LITERATURE.md#6-audit-resolution-matrix-v2150-audit--v2160).

Measured on an RTX 4090 (`24 GiB` GDDR6X, PCIe 4.0 x16) + DDR4 host running **Muse-Glimmer-1.5-30B-XQ-EXL3-4.45** + **DFlash2-Q3** + **mmproj-f16** at `1,048,576` KV capacity (`GLIMMER_SWA_Q8=0`, `GLIMMER_EXACT_PREFILL=1`, `GLIMMER_DFLASH_TREE=1`):

| Workload | Measured Throughput / Latency | Notes |
|---|---:|---|
| **Cold startup** | **~2.5 s** | `token_embd`, selector & `mmproj` remain in host RAM |
| **Idle VRAM (`1M` ctx, `B=16`)** | **about 23,300 / 24,564 MiB** | Exact FP16 SWA + Planar Q4_0 Global. The ViT only borrows free pages of the text cache |
| **Solo `B=1` Greedy Code (256 tok)** | **187.6–376.7 tok/s** | DDTree (`K=4`) + zero-overhead lazy tool-guard check |
| **8.3K Long-Context Code-Edit (793 tok)** | **580.6–601.6 tok/s** (`14.4–15.0 tok/st`) | **`+31%–+36%`** via SWA-aware Suffix-Retrieval Grafting (`443.5 tok/s` off) |
| **Strict JSON Schema (10 complex items)** | **360.5 tok/s** (`9.44 tok/step`) | O(1) first-byte FSM prefilter + multi-branch `anyOf` + `$ref` DAG |
| **15K Reasoning Chat Turn 2 / New Chat** | **97.4% / 99.1% cached** (`4.8 s` / `0.44 s`) | **`2.2–2.5×`** Turn 2/3 & **`13–15.6×`** shared-sys NewChat (`0%` before) |
| **Stream Decode During 26K Cold Prefill** | **13.2–18.7 tok/s** | **`6.3×`** faster via concurrent prefill DFlash + batched tap recording |
| **Solo `B=1` Sampled Code (`temp=0.6`)** | **173.3 tok/s** (`4.05+ tok/step`) | Exact TVD=0 max-coupling DDTree |
| **Solo `B=1` Greedy Prose (256 tok)** | **117.5 tok/s** (`2.92 tok/step`) | DDTree (`K=4`) |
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
├── Cargo.lock                          # Exact dependency versions; every build uses them
├── Dockerfile                          # Multi-stage CUDA 13.5 runtime image
├── docker-compose.yml                  # Standalone RTX 4090 deployment (`stop_grace_period: 30s`)
├── README.md                           # Quickstart, capabilities, and configuration
├── ARCHITECTURE.md                     # Kernels, VRAM/DDR4 layout, KV invariants, and security model
├── OPTIMIZATION_AND_LITERATURE.md      # Chronological A/B ledger, rejected ideas, literature survey & audit tracker
├── CONTRIBUTING.md                     # How to test and propose a change
├── SECURITY.md                         # How to report a vulnerability
├── scripts/
│   ├── glimmer_stream_client.py        # Zero-dependency screen/RTSP push streaming CLI
│   ├── test_stream_client.py           # Its tests
│   ├── test-no-gpu.sh                  # Runs every Rust test on Linux without a GPU or CUDA
│   ├── stub-nvcc.sh                    # Stand-in compiler used by test-no-gpu.sh
│   └── docker-entrypoint.sh            # Drops root before starting the server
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

### Requirements

- An **NVIDIA RTX 4090** (24 GiB). The kernels are compiled for `sm_89` only, and no other card has been tested.
- **64–128 GiB of host RAM.** With less, lower `GLIMMER_PAUSED_DDR4_MAX_MB` (48 GiB by default) and `GLIMMER_VISION_CACHE_MB`.
- **Linux** with Docker, the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) and a driver that supports CUDA 13.5.
- The model files, laid out as below.

### Model Directory Layout

Place the Muse Glimmer 1.5 EXL3 weights, DFlash 2 drafter, tokenizer files, and optional `mmproj` / `.abl2` sidecars in `./models` (or set `GLIMMER_MODEL_DIR`):

```text
models/
├── <model>.gguf                # Main model. Exactly one; DFlash and mmproj files don't count
├── <model>.exl3/               # Exactly one folder ending in .exl3
│   ├── dense.exl3
│   └── dense_exl3.txt
├── tokenizer/
│   ├── vocab.json
│   ├── merges.txt
│   └── tokenizer.json
├── <name>-DFlash2.gguf         # Optional drafter: enables speculative decoding
├── mmproj-<name>.gguf          # Optional: enables images, video and scanned PDFs
└── <name>.abl2                 # Optional sidecar (disable with --no-abl)
```

The names are matched without regard to upper or lower case. If two files could be the main model, the server refuses to start and lists them.

### Build & Run with Docker Compose

Each release is also published as a ready-made image, under **Packages** on this repository's page. To build it yourself:

```bash
docker compose build
GLIMMER_MODEL_DIR=/path/to/muse-glimmer-1.5 docker compose up -d
curl -s http://127.0.0.1:8080/health | jq .
```

The server runs as UID 1000. The container starts as root only to make `/slots` writable for that user. Your model files must be readable by it; if they aren't, set `GLIMMER_UID` and `GLIMMER_GID` to their owner.

Compose publishes port 8080 on every network interface, and there is no API key by default. Set `GLIMMER_API_KEY` if other machines can reach yours.

### Send a Request

The API is OpenAI-compatible, so existing clients work with `http://127.0.0.1:8080/v1` as the base URL.

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "muse-glimmer-1.5", "messages": [{"role": "user", "content": "Hello!"}]}' | jq .
```

### Run via Docker CLI

```bash
docker build -t glimmer1.5-4090-engine .

docker run --rm --gpus all --ulimit memlock=-1 -p 8080:8080 \
  -v /path/to/muse-glimmer-1.5:/models:ro \
  glimmer1.5-4090-engine \
  --model-dir /models --max-ctx 1048576 --ubatch 1024
```

### Run the Tests

The tests need neither a GPU nor CUDA. They cover the Rust code, not the kernels.

```bash
scripts/test-no-gpu.sh                    # on Linux
python3 scripts/test_stream_client.py
```

On macOS, run the first one in a container:

```bash
docker run --rm -v "$PWD:/src" -w /src rust:1.100.1-slim-bookworm scripts/test-no-gpu.sh
```

On the RTX 4090:

- `glimmer-bench --check-kernels` compares the ranking kernels, those of the vision encoder with 65,535 and 65,536 patches, the in-place kernels and those of the `.abl2` sidecar with the CPU on difficult inputs, and the sampler with results worked out by hand where one token more or less hangs on very little. It also makes a launch fail, which has to be reported. It takes about 15 seconds, needs no model and prints one expected error.
- `glimmer-cli --model-dir /models --check-decisions` writes short constrained replies and works out every token choice again from the same scores, by the definition of the sampler. Before that, it has the engine choose from made-up scores with ties, where the lower token has to win. It takes about two and a half minutes. `GLIMMER_DFLASH_TREE=0`, `--no-cuda-graph` and `GLIMMER_DRAFT_VOCAB=4096` check the other decoding paths. Where drafted and plain replies part, it prints both runs' scores. It does not cover the first token of a reply, penalties, logit bias, pictures, or pausing and restoring.
- `glimmer-cli --model-dir /models --check-drafts` runs drafts that are known to be right and compares their scores with plain decoding, by position. Other drafts, other replies and leftovers in the cache must not change a bit, and mistakes put in on purpose show how far off a real one would be. A single row of scores too far from plain decoding fails it, and so does a clear favourite that is no longer the best token. Accepted drafts are also moved together by hand on the CPU: the cache has to be the same to the last byte, and so do the scores that follow. It takes about three minutes. The limits are for drafts in chains and trees and for several replies. Reading a text at once is only shown for comparison. A control that can't be measured fails the check. Run it with `GLIMMER_FP16_SUMS=0` as well after a change to the kernels.
- `glimmer-cli --model-dir /models --check-cache` goes back in a conversation, changes to another one, and keeps several with too little room for them. Replies and even the drafter's proposals have to be the same as without all that. It takes half a minute, and `--parity-suite` includes it.
- `glimmer-cli --model-dir /models --check-snapshots` saves three cache entries to the temporary folder (about 500 MB) and loads them about 80 times: undamaged, with single bits changed in every part, with blocks of zeros, cut off, too long, missing, for another model or drafter, after a save that was killed, and with a damaged `radix.current`. What comes back has to give the scores of a fresh start to the last bit, and what is refused must not keep a page or buffer. It also damages the file of a paused request. It takes about two and a half minutes; `--swa-q8` checks the other ring format.
- `glimmer-cli --model-dir /models --check-pictures` encodes pictures with none, half and all of the picture encoder's layers in the text cache. The results have to be the same bit for bit, text next to the layers must not change, and a damaged layer has to be noticed. It takes half a minute.
- `glimmer-cli --model-dir /models --parity-suite` compares drafted and plain decoding token by token. They can differ where two tokens have close scores; add `--allow-parity-drift` to go on after such a difference.
- `glimmer-cli --model-dir /models --check-prefill FILE` reads a text of up to 60,000 tokens with FP32 sums and with FP16 sums, and compares what the model predicts after every 512 tokens. Both chunk sizes are compared with FP32 sums of the same size, and reading in smaller chunks is the control.
- `GLIMMER_ZE=1 glimmer-cli --model-dir /models --paged-parity` compares whole replies as the server writes them (drafts, graphs, shared beginnings) with plain ones, for 1 to 16 replies at once. For every reply that differs it runs controls that change one thing at a time, and says which of the two replies each of them repeats: no drafts, nothing drafted but the same kernels with as many rows, and a prompt read in the same pieces with and without restoring its beginning. That is an observation and not proof of the only cause. A control that can't be run like production is inconclusive. It also shows where the two caches part. A beginning that is restored has to give the same cache as one that is read, byte by byte, the same reply, and for every token scores with the same 64-bit hash. Greedy and sampled replies are counted apart. It fails if any reply differs, which is currently the case (see Next Steps in [ARCHITECTURE.md](ARCHITECTURE.md)). `--paged-batch` and `--paged-prompt-tokens` choose a single case. With `--paged-controls`, the controls also run for replies that don't differ, all shared beginnings are compared, the kernels are listed, and each difference is printed as a line of JSON.

### Push Vision Streaming CLI

```bash
# Stream your screen into passive rolling memory (0% GPU while static)
python3 scripts/glimmer_stream_client.py \
  --url ws://127.0.0.1:8080 \
  --session screen --source screen --mode memory --max-vision-tokens 1024

# Stream an RTSP camera in proactive event watch mode
python3 scripts/glimmer_stream_client.py \
  --url ws://127.0.0.1:8080 \
  --session camera --source rtsp://user:pass@cam/stream --mode watch --fps 1.0
```

---

## Key Configuration Flags & Env Vars

| Variable / Flag | Default | Purpose |
|---|---:|---|
| `GLIMMER_MODEL_NAME` / `--model-name` | `muse-glimmer-1.5` | Advertised model ID in `/v1/models` and `/health` |
| `GLIMMER_SWA_Q8` / `--swa-q8` | `0` (FP16) | Keep `0` for full FP16 SWA quality; `1` enables Q8_0 SWA rings |
| `GLIMMER_EXACT_PREFILL` | `1` (FP16) | Exact FP16 FFN prefill. `0`, or the flag `--int8-ffn-prefill`, selects INT8 |
| `GLIMMER_PAUSED_DDR4_MAX_MB` / `--paused-ddr4-max-mb` | `49152` | Pinned DDR4 budget (MiB) for paused jobs before NVMe Tier-2 spill |
| `GLIMMER_DFLASH_TREE` | `1` | Enable DDTree branching speculative decoding |
| `GLIMMER_DFLASH_TREE_BRANCH` | `4` | DDTree branch factor (`1..=16`) |
| `GLIMMER_TREE_GREEDY_SCALE` / `GLIMMER_TREE_SAMPLE_MULT` | `0.50` / `2.0` | How sharp the draft tree is for greedy / sampled replies |
| `GLIMMER_SUFFIX_DRAFT` | `1` | Enable SWA-aware Suffix-Retrieval Grafting (`>= 6` tok outside SWA, `>= 12` inside) |
| `GLIMMER_SOLO_GRAPH` | `1` | Replay a CUDA graph for single plain decode steps (4–5% faster, same output). `0` turns it off |
| `GLIMMER_DRAFT_VOCAB` / `--draft-vocab` | `0` (full) | Optional permuted draft vocab shortlist (`0` = full `202,048` vocab) |
| `GLIMMER_ADAPTIVE_SPEC` | `1` | Auto-throttle speculation when rolling yield drops below `1.10 tok/step` |
| `GLIMMER_LOG_TOP16_COVERAGE` | `0` | Diagnostic logging of rejected-target top-16 drafter coverage |
| `GLIMMER_EXL3_BM32` | `1` | Which kernels read short prompts: `1` is the fastest, `0`, `2` and `3` are for comparisons. Anything else is refused at the start |
| `GLIMMER_VISION_KEEP` | automatic | `1` keeps the picture encoder ready in 3.5 GiB of pinned host RAM, which saves about 0.4 s per picture, `0` reads it from the model file each time. By default it is kept if there is plenty of RAM |
| `GLIMMER_VISION_VRAM` | `1` | Keeps up to 45 of the picture encoder's 50 layers in free pages of the text cache: a 128x128 picture takes 23 ms instead of 165 ms. Half of them leave once text needs more than about 100,000 tokens, the rest at about 450,000. `0` sends every layer for each picture. |
| `GLIMMER_FP16_SUMS` | `1` | Adds up 32 products at a time in FP16 while long prompts are read. `0` uses FP32 for every sum, which is slower. |
| `GLIMMER_SAME_ROWS` | `0` | `1` makes replies depend less on how a prompt is cut into pieces and on other replies, for 0.5 to 1% less speed. It doesn't make them fully repeatable, and some replies differ that didn't before, see Next Steps in [ARCHITECTURE.md](ARCHITECTURE.md). Changing this, `GLIMMER_FP16_SUMS` or `GLIMMER_EXL3_BM32` starts with an empty saved cache. So does the first start after `v2.22.0` or earlier, because those versions didn't save how a cache was computed. |
| `GLIMMER_VISION_CACHE_MB` / `--vision-cache-mb` | `2048` | Host RAM LRU cache for encoded images/PDF pages/video frames |
| `GLIMMER_API_KEY` / `--api-key` | *(unset)* | Optional constant-time Bearer auth key protecting `/v1/*`, `/metrics` and the details in `/health` (and stream fallback) |
| `GLIMMER_ALLOWED_ORIGINS` | *(unset)* | Web pages that may open vision streams when no key is set, e.g. `https://app.example.com`, separated by commas (`*` for all). Pages on this machine, and programs that aren't browsers, are always allowed |
| `GLIMMER_ALLOW_PRIVATE_MEDIA_URLS` | `0` | Opt-in to allow fetching private/LAN/loopback HTTP(S) media URLs |
| `GLIMMER_STREAM_MAX_SESSIONS` | `16` | Maximum concurrent active `/v1/stream/vision` sessions (`1..=64`) |
| `GLIMMER_STREAM_API_KEY` | *(unset)* | Optional dedicated Bearer auth token for `/v1/stream/vision` endpoints |
| `GLIMMER_STT_URL` / `GLIMMER_STT_API_KEY` | *(unset)* | Optional OpenAI-compatible Whisper/STT endpoint for audio tracks |
| `GLIMMER_STT_MODEL` / `GLIMMER_STT_LANGUAGE` | `whisper-1` / `en` | Model and language sent to that endpoint |
| `GLIMMER_ZE`, `GLIMMER_GREEDY_ARGMAX`, `GLIMMER_LONG_GRAPHS`, `GLIMMER_SOLO_RESIDENT`, `GLIMMER_SPLIT_PREFILL`, `GLIMMER_UNSORTED_SAMPLE`, `GLIMMER_PROFILE_VERIFY` | `0` | Experiments that were not faster in general, and a timer. See [OPTIMIZATION_AND_LITERATURE.md](OPTIMIZATION_AND_LITERATURE.md) |
| `GLIMMER_UID` / `GLIMMER_GID` | `1000` / `1000` | User the container runs the server as (`GLIMMER_UID=0` keeps root) |

### Fast Lane

Short interactive requests, such as a voice assistant's, go ahead of long ones:

- Other prompts and replies wait while one is running, for at most 3 seconds at a time.
- Its system prompt and tools stay cached, however much other work there is.
- When the server is full, a running job of lower priority is paused and resumed later.

| In the request | Effect |
|---|---|
| Model `<name>-fast`, or `"fast_lane": true` | High priority. Defaults to `low` reasoning effort and at most 8,192 new tokens, instead of `high` and 32,768 |
| Header `X-Priority: high` or `low` | Sets only the priority, and overrides the row above |

### Tools and Reasoning

With `reasoning_effort: "off"`, this model rarely calls a tool. It answers directly and may claim to have used one ("The light is on"). Use at least `low` for requests with tools: in our tests it called the right one every time, with replies in about 0.3 s. `tool_choice: "required"` works without reasoning as well. A vision stream uses `low` by default if it has tools, and `off` otherwise.

### Structured Output

`response_format` with a JSON Schema is enforced while the reply is generated: `type`, `enum`, `const`, `properties`, `required`, `additionalProperties`, `items`, `prefixItems`, `anyOf`, `oneOf`, `allOf`, `$ref`, number ranges, whole-number `multipleOf`, and length, item and property counts.

- A schema that can't be enforced exactly gets HTTP 400 and an explanation. This covers `pattern`, `patternProperties`, `uniqueItems`, `contains`, `not`, `if`, a fractional `multipleOf`, a `oneOf` whose options overlap, and schemas that nothing can satisfy.
- Keys that the schema doesn't declare are allowed, as the JSON Schema standard says. Set `strict: true` or `additionalProperties: false` to forbid them.
- A keyword with a value of the wrong type (`"properties": 1`, `"uniqueItems": "yes"`) gets HTTP 400, wherever it is in the schema.
- Number limits are compared digit by digit. Whole limits up to 64 bits are exact, and with `multipleOf` only numbers up to 9,007,199,254,740,992 are written. Other limits are read as a 64-bit float, so write them with at most 15 digits. `9007199254740993.0` counts as the whole number it is, though JavaScript and other clients that use 64-bit floats read it as `9007199254740992`. Keep limits below 9,007,199,254,740,992 if that matters.
- With `unevaluatedProperties: false` next to `anyOf`, a reply has the keys of one alternative only, even if the standard would allow the keys of several.
- A reply cut off by `max_tokens` can still be incomplete JSON. Check that `finish_reason` isn't `length`.

### Tool Calls, Stop Sequences and Cut-Off Replies

- **Tools**: the model can only call tools that the request declares, and with a named `tool_choice` only that one. Without `tools`, or with `tool_choice: "none"`, it can't call any. A `tool_choice` that isn't valid or can't be satisfied gets HTTP 400. So does a tool without a name, or with a name the model can't write in a call: one that contains `<|message|>` or `">`, or has spaces around it. Tools named `self`, `user` or `commentary` are left out: the model uses these names for its own messages and can't call them.
- **Required calls**: with `tool_choice: "required"` or a named tool, a reply that ends without the call is an error. That includes a stop sequence in the text before the call.
- **`parallel_tool_calls`**: `false` allows one tool call per reply at most. The reply ends with that call, unless `response_format` still requires an answer. Vision streams take it in the session's settings and in queries.
- **Cut-off replies**: `finish_reason` is `length` whenever `max_tokens` or the context limit ended the reply, even if it already contains complete tool calls. More could have followed.
- **`logprobs`**: every visible token has one entry, sent with the text that completes the token. If a stop sequence begins inside a token, that token has no entry, because its bytes would show hidden text.
- **Vision streams**: `query_result`, `event` and the HTTP query reply have a `finish_reason` (`stop`, `tool_calls` or `length`), as in chat completions. If it is `length`, `json` and `tool_calls` are null, also for calls that were already complete, and `content` has the text so far. `truncated_tool_call` is true if the reply was cut off inside a call. A cut in the message header before a call doesn't count.
- **`tool_choice` in vision streams**: `auto` (the default) and `none`, in the session's settings, in a query, or both. A query without its own `tool_choice` uses the session's, even if it brings its own `tools`. `null` in the settings means `auto` again. A stream can't force a call, so `required` and named tools are refused: HTTP 400, or an `error` message over WebSocket.

### Security & Operational Defaults
- **SSRF Protection**: Remote `http(s)://` media URLs are resolved, checked against private/loopback/link-local/metadata/CGNAT/ULA ranges (including IPv6 forms that carry an IPv4 address: mapped, NAT64, 6to4 and Teredo), DNS-pinned via `--resolve`, and re-validated across up to 5 redirects unless `GLIMMER_ALLOW_PRIVATE_MEDIA_URLS=1`. Proxy variables and `~/.curlrc` are ignored.
- **Upload Bounds**: Office files are read in memory, capped at `16 MiB`/entry, `32 MiB`/archive and `10,000` entries. Images are capped at 67 megapixels before decoding. `ffmpeg`, `pdftoppm` and the other tools have time limits, and FFmpeg only opens known media formats, never playlists. Request bodies cap at `128 MiB` and vision stream frames at `16 MiB`.
- **Auth & Default Headers**: Setting `GLIMMER_API_KEY` enforces constant-time Bearer auth on `/v1/*`, `/metrics` and the details in `/health`. Without the key, `/health` still reports whether the server is up. All HTTP responses include `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `Permissions-Policy`, and `Cache-Control: no-store`.
- **Large frame pairs**: with `temporal_pair`, two frames take four times the memory of a picture with as many tokens. With the full 1M context, about 870 MiB are free, enough for pairs of about 1,200 tokens. Larger ones are refused with an error that names both numbers, and later requests are not affected. The largest, 4,096 tokens, need 2.6 GB, so lower `--max-ctx` for them.
- **Vision Streams**: Without a key, a web page from another machine can only connect if its address is in `GLIMMER_ALLOWED_ORIGINS`. Each connection can run up to 4 queries at a time, and they stop when it closes.
- **Liveness & Graceful Shutdown**: `/health` returns `503` if the scheduler thread panics or stalls busy for `>120 s`. On SIGTERM, running replies get `6 s` to finish and saving the cache gets `20 s`, inside Compose's `stop_grace_period: 30s`. On a slow disk the most important part is saved first, and every finished file counts.
- **Verification**: The Docker build runs every test. So does CI, on every push.

### Upgrading from `v2.22.0`

- **Saved cache**: isn't used, because it doesn't say how it was computed. The first start reads its prompts again and saves them under a new name. There is nothing to delete.
- **`GLIMMER_EXL3_BM32`**: the server only starts with 0, 1, 2 or 3.
- **Picture encoder**: shares the text cache's memory on the GPU and gives it back when text needs it. `GLIMMER_VISION_VRAM=0` turns that off. Until a few seconds after the start, and after very long texts, pictures take as long as before.

### Upgrading from `v2.21.1`

- **Schemas**: a `oneOf` with number ranges that overlap beyond 2^53 now gets HTTP 400. Before, it was accepted, and a number could match two options. If two stop sequences overlap, the one that is complete first counts.
- **Model folder**: the server checks every tensor's shape, type and place in its file before loading it, and stops with the name of the first one that can't work. That includes the picture encoder and the `.abl2` file. Two drafters, two picture encoders or two `.abl2` files in the folder are an error, as two main models were already; hidden files don't count.
- **Saved cache**: stays valid. If a model file is replaced while the server is starting, saving is off until the next start.

### Upgrading from `v2.19.0`

- **Seeds** have to fit into 64 bits, with or without a sign. Larger ones get HTTP 400. A negative seed other than -1 is the same as that seed plus 2^64.
- **Temperature**: `0` always takes the best token. Every value above it is used as it is; before, anything below 0.00001 was raised to that.

### Upgrading from `v2.18.0`

- **Saved cache**: old snapshots are ignored once, because the new ones carry checksums.
- **Numbers in requests**: `top_k: -1` means no limit and `seed: -1` a random seed, as in other servers. Fields of the wrong type get HTTP 400 with an OpenAI error instead of 422.
- **Tools**: calls to undeclared tools no longer reach the client. An unknown `tool_choice` is an error instead of `auto`, and so is a tool without a name. A stop sequence before a required call is an error instead of a normal reply. `parallel_tool_calls: false` is obeyed.
- **Cut-off replies**: `finish_reason` is `length` instead of `tool_calls` if a reply was cut off after a complete call.
- **Vision streams**: `tool_choice` was ignored. Now `none` is obeyed, and anything but `none` and `auto` is an error.
- **Vision streams**: `json` and `tool_calls` are null in replies that were cut off. See [above](#tool-calls-stop-sequences-and-cut-off-replies).
- **Drafter**: a DFlash file whose shapes don't fit stops the server at startup, with the name of the tensor.

### Upgrading from `v2.15.0`

- **Schemas**: some that were accepted, but not fully enforced, now get HTTP 400. Undeclared keys are allowed unless you forbid them. See [Structured Output](#structured-output).
- **Saved cache**: old snapshots are ignored once, because they may belong to other weights.
- **Startup**: with `--slot-snapshot-dir` set, the server reads every model file once at startup to check that saved cache still matches.
- **Model folder**: two candidates for the main model are now an error.
- **Web pages** from other machines need a key or `GLIMMER_ALLOWED_ORIGINS` to open vision streams.
- **Monitoring**: if you set `GLIMMER_API_KEY`, Prometheus now needs it for `/metrics`.
- **Required tool calls**: with `tool_choice: "required"`, the reply may contain a short text in `content` as well as the tool call.
- **Container user**: the server runs as UID 1000 instead of root.

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). To report a vulnerability, see [SECURITY.md](SECURITY.md).

## License

[MIT](LICENSE)

Parts of the code are translated from, or closely follow, [llama.cpp](https://github.com/ggml-org/llama.cpp), [ExLlamaV3](https://github.com/turboderp-org/exllamav3) and [GPT-2](https://github.com/openai/gpt-2). See [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt) for what was used and their licenses.
