# `glimmer1.5-4090-engine` — Optimization Ledger, Research Literature & Audit Tracker

> **Version**: `v2.23.0`  
> **Companion Documents**: [README.md](README.md) (quickstart & flags) · [ARCHITECTURE.md](ARCHITECTURE.md) (kernels, memory layout & invariants)  
> **Purpose**: Complete, auditable record of every optimization cycle (`v2.5.0 → v2.16.0`), rejected/refined experiments, research literature evaluation, and bug/security/optimization audit resolution status.

---

## 1. Hardware Roofline & Benchmarking Discipline

All measurements were recorded on a single **NVIDIA RTX 4090 (AD102, `sm_89`, 128 SMs, 24,564 MiB GDDR6X @ 1,008 GB/s peak / ~920 GB/s practical, 165.2 TFLOPS FP16→FP32-acc Tensor Core, 72 MiB L2)** paired with **128 GiB DDR4** host RAM over PCIe 4.0 x16 running **Muse-Glimmer-1.5-30B-XQ-EXL3 (4.45 bpw) + DFlash 2 (Q3) + 50L ViT (`mmproj-f16`)** at `max_ctx=1,048,576`, `max_batch=16`, `ubatch=1024`.

### Locked Quality & Safety Invariants
1. **`GLIMMER_SWA_Q8=0`**: Exact FP16 SWA rings (`39L`, `swa_ring=2560`).
2. **`GLIMMER_EXACT_PREFILL=1`**: Exact FP16 inputs + FP32 accumulation on all prefill GEMMs.
3. **Speculation that keeps the model's choices**: The target's own best token (`temp == 0`; rounding can decide between close scores) and proven **TVD = 0** multi-child max-coupling rejection sampling (`temp > 0`).
4. **Cold-DRAM Benchmarking**: Because AD102 has a 72 MiB L2 cache, microbenchmarks require `>= 96 MiB` L2 flushes or a `320 MiB` rotating weight pool, followed by live end-to-end A/B tests on the server.
5. **Hard VRAM Envelope**: Idle VRAM is about **`23,300 / 24,564 MiB`** (`~0.9 GiB` headroom for 185 DPI 4,032-token ViT activations and CUDA runtime overhead).

---

## 2. Chronological Optimization Ledger (`v2.5.0` → `v2.15.0`)

### Cycle 0 — Cold-DRAM Baseline Profiling (`v2.5.0`)
Cold-DRAM micro-profiling (96 MiB L2 flush) identified four major bottlenecks in the initial `v2.5.0` engine (`33.85 ms/step` solo DFlash, `324.3 tok/s` `B=16` e2e, `~155 ms` short TTFT):
1. **K-Quant `df_kquant_tc_m16_kernel`**: `Q2_K 147 GB/s`, `Q3_K 175 GB/s`, `Q4_K 190 GB/s`, `Q6_K 271 GB/s` (~`13.8 ms`/step = 41% of DFlash step time!).
2. **EXL3 `M=32..128` Short-Prefill Cliff**: `136.38 ms` at `M=32` (`11.8×` cliff from 2-pass `EXL3→FP16` writing `114 GB` to `ws_wtmp`).
3. **EXL3 `M=16` Split-K Overhead**: `attn_q/gate/output` at `368–376 GB/s`, `attn_k/v` at `57–58 GB/s`, `ffn` at `590 GB/s`.
4. **39L SWA `M=16` Verify Attention**: `4.83 ms` at full 2,048 window (only 32 CTAs on 128 SMs).

### Cycle 1 (`v2.6.0`) — Repacked K-Quant TC, Fused EXL3 `BM=64` & Split-K SWA Verify
- **Repacked `[nb, N/8, 8]` Direct-Register K-Quant TC (`runtime_dflash.cu`)**: Load-time GPU repack (`+0 MiB` VRAM), L2-resident `X_mma`, direct register dequant → `Q6_K 719`, `Q4_K 621`, `Q3_K 581`, `Q2_K 569 GB/s` (**2.1×–3.8×**).
- **Single-Pass Fused EXL3 `BM=64` TC (`runtime_linear.cu`)**: Eliminated 114 GB 2-pass `ws_wtmp` round-trip, reaching **135–139 TFLOPS** FP32-acc (**84% Ada peak**), cutting short TTFT `~155 → 43 ms` (**3.6×**) and lifting 20K prefill `2,075 → 2,227 tok/s`.
- **Split-K `Br=8` Q-Tiled FP16 SWA `M=16` Verify (`runtime_attn.cu`)**: 39L SWA verify `4.81 → 1.27 ms` (**3.8×**).
- **Result**: Solo DFlash step `33.85 → 24.81 ms` (**1.36×**), `B=16` e2e `324.3 → 435.4 tok/s` (**1.41×**).

### Cycle 2 (`v2.7.0`) — Cold-GDDR6X Wave Tuning, 3-Stream Fork-Join & TC DFlash Attention
- **Cold-GDDR6X `rt_pick_ks_m16` Wave Targets**: `FFN_GATE/UP ks=2` (`865.6 GB/s`), `FFN_DOWN/ATTN_OUT ks=4` (`874.3 GB/s`), `ATTN_Q/GATE ks=8` (`703.9 GB/s`), `ATTN_K/V ks=26` hidden 91% behind `Q` via **3-stream `Q || K || V` CUDA Graph fork-join** (`cudaStreamNonBlocking`).
- **Q-Tiled TC Split-K DFlash Attention + Multi-Stream Drafter Graphs**: Full-2048-SWA draft `4.07 → 3.21 ms` (flat from 0 to 101K ctx).
- **Split-K `Br=8, S=32` Paged Global Verify + `ldmatrix.x4.trans` + `SWIZ=16` L2 Swizzle + 4-Thread Async CPU Embeddings**: Verified exact 101K NIAH (`1,945 tok/s` prefill, `28.61 ms/step` decode).

### Cycle 3 (`v2.8.0`) — 50L ViT Fusion & Full OpenAI API Parity
- Vectorized `float4` ViT norms/epilogues, `ldmatrix` ViT attention, precast QKV reuse (eliminating 100 redundant F32→F16 casts), and zero-stall double-buffered PCIe DMA.
- Added `/metrics` (Prometheus), atomic `req_id`, `tool_choice: "required"`, `stream_options.include_usage`, exact `f64` logsumexp `logprobs`/`top_logprobs`, and consecutive leading system-message merging.

### Cycle 4 (`v2.9.0`) — ViT FlashAttention-2 `Q64`, 2-Stage 6-CTA/SM K-Quant & Single Verify Graph
- **ViT FA2 Warp-Split-Q `Q64` (`runtime_vision.cu`)**: Reuses dead `d_norm` (`+0.00 MiB` VRAM), **2.90×** faster global ViT attention, cutting 185 DPI 4,032-tok OCR from `1,530.4 → 1,191.9 ms` (**1.28×**).
- **Q-in-Registers + `T_TILE=32` Global Prefill**: Bit-identical (`max_diff = 0.0`), **1.33×** faster global prefill at 100K ctx (verified exact `235,210`-token NIAH!).
- **2-Stage High-Occupancy Repacked K-Quant TC (`STAGES=2, __launch_bounds__(128, 6)`)**: Pushed cold `Q6_K` `lm_head` to **`905.0 GB/s`** (**90.5% of 1,008 GB/s theoretical peak**, `max_abs_diff = 0.0`).
- **Single Shared `verify_paged_graphs` via GPU `d_slot`**: Collapsed up to 16 per-slot 52-layer CUDA Graphs into 1 graph, reclaiming **150–450 MiB** VRAM headroom.
- **Roofline Result**: Solo step `24.23 ms` (`draft=3.06 ms`, `verify=21.08 ms`, within `7.55%` of the idealized ~19.6 ms GDDR6X weight-read floor).

### Cycle 5 (`v2.10.0`) — DFlash 2 DDTree (`K=4`), `BM=32` Short Prefill & Exact Top-K Refill
- **DDTree 16-Row Tree Verification (Solo `B=1` + Batched `B=2..4`)**: Logit-scale calibrated tree drafting (`GLIMMER_TREE_GREEDY_SCALE=0.50`, `GLIMMER_TREE_SAMPLE_MULT=1.0`), `depths[16]` + `anc_mask[16]` single-pass verify, exact greedy + proven **TVD = 0** multi-child max-coupling sampling, and register-staged KV/tap compaction:
  - Solo greedy Rust: `131.1 → 187.6 tok/s` (**`+43.1%`**)
  - Solo greedy prose: `93.0 → 117.5 tok/s` (**`+26.3%`**)
  - Sampled Rust (`temp=0.6`): `142.8 → 166.4–173.3 tok/s` (**`+16.5%`**)
  - 101K NIAH decode: `163.9 → 269.2 tok/s` (**`+64.2%`**)
- **4-Warp `BM=32 × BN=128` EXL3 Short Prefill (`GLIMMER_EXL3_BM32=1`)**: Cold short prefill `46.6 → 28.4 ms` (`-39.1%` at `M=32`), `68.7 → 54.2 ms` (`-21.1%` at `M=70`).
- **Exact Register Top-8 + Refill-on-Exhaustion**: 6/6 bit-exact vs `std::partial_sort` across adversarial lane-skew and 200-way tie tests.
- **Adaptive Speculation Cooldown + 2 GiB Vision/PDF LRU Cache**: `-79.1%` vision ingest on repeat scanned PDFs.

### Feature & Hardening Releases (`v2.11.0` – `v2.13.0`)
- **`v2.11.0` (Push Vision Streaming + Sub-Prefix SWA Reuse)**: Bidirectional `WS /v1/stream/vision` + companion HTTP MCP endpoints, CPU `8×6` tile-diff gate (`1.6–2.2 ms`, 0% GPU on static frames), `temporal_pair` 2×2 video pool, and sub-prefix SWA ring reuse cutting live query prefill `429 → 54–61 ms`.
- **`v2.11.1` (Stateful Multi-Token UTF-8 Decoding)**: Flat O(1) `token_bytes` table + `Utf8TokenDecoder` across streaming, `finalize()`, JSON/ATEM FSMs, logprobs, and CLI — eliminating `U+FFFD` corruption on multi-token checkboxes (`☐`, `☑`, `✅`, `⬜`) and 4-byte emoji (`🚀`, `🎉`).
- **`v2.12.0` (Phase 1 Correctness & Safety Hardening)**: Unified exact sampler/verifier (penalties, `logit_bias`, guards applied before `top_k`; `top_k=0` full vocab; intra-step branch-local penalty updates), explicit `earliest_valid_pos` SWA ring invariant, 128-bit `MediaSpanIdentity` + `abl_on` radix hashing, zero-copy `Arc` vision embeddings, DFlash `d_min_pos` slot isolation, byte-aligned multi-token logprobs, `GKP3`/`GKP4` fingerprinted atomic snapshots, and exact prefill default ON.
- **`v2.13.0` (Phase 2 Ranked Performance Upgrades & GPT4O Tokenizer Fix)**:
  - **Shared Q-Tiled Split-K Global Q4 Batched Attention (`128 regs`, `0 spill`, 1 wave)**: 42K `B=4` **`+14.3%`** (`188.4 → 215.4 tok/s`), 100.6K `B=4` **`368.6 tok/s`** agg decode.
  - **Dynamic 16-Row Joint-Frontier Batched DDTree + Cooldown Donation**: Asymmetric `B=3` **`+7.5%–+9.0%`** (`279.8 → 300.9–304.9 tok/s`).
  - **2-Launch All-Layer KV Compaction (`52 → 2` launches) + Plane-Major Coalesced Offload (`GKP5`/`GKP6`) + Fast-Finish Pooled SWA (`swa_pinned_pool` cap 16)**: Last-token-to-`Finished` SSE tail **`1,463×`** (`58.52 → 0.04 ms`), `B=16` greedy/sampled **`+33.0%–+35.8%`** (`450 → 598.9–607.3 tok/s`).
  - **Non-Blocking Async CPU Multimodal Ingest (`Semaphore(4)` + `spawn_blocking`)**: Concurrent text max ITL during a 1.5 s slow HTTP image fetch **`3.87×` lower** (`2,044.8 → 528.8 ms`).
  - **`LLAMA_VOCAB_PRE_TYPE_GPT4O` (`o200k`, `\p{N}{1,3}`) Pre-Tokenizer Recovery**: Auto-overrides mismatched `QWEN35` single-digit regex on `llama4` packs (fixing `TITANIUM-9944` verbatim recall).

### Audit Release 1 (`v2.14.0`) & Release 2 (`v2.15.0`) — Combined Verified A/B Scorecard

| Benchmark / Capability | `v2.13.0` Baseline | **`v2.15.0` Live** | Net Delta |
|---|---:|---:|---|
| **15K Reasoning Chat Turn 2 / Turn 3 (reasoning dropped)** | `0%` (`12.01 s` / `11.28 s`) | **`97.1%` / `97.4%`** (`4.81 s` / `5.03 s`) | **`2.50×` / `2.24×` faster** |
| **NewChat Same 15K System Prompt (`sys_snap_pos`)** | `0%` (`6.88 s`) | **`99.1%` (`0.44 s`)** | **`15.6×` faster** |
| **Tools Declared Penalty (256 tok greedy Rust)** | `328.7 tok/s` (`-12.4%`) | **`337.5–361.4 tok/s`** | **Tool penalty eliminated** |
| **Streaming Decode During 26K Cold Prefill** | `~2.1 tok/s` during PF | **`13.2–18.7 tok/s`** | **`6.3×` faster** |
| **Parallel Unseeded `temp=0.8` Diversity (6 draws)** | `1` unique (`6×` identical) | **`3–5` unique** | **RNG correlation fixed** |
| **String Tool Arg Types & Key Order** | Coerced `dict`/`bool`, sorted | **All `str`, original order** | **100% schema-faithful** |
| **8.3K Long-Context Code-Edit (Suffix Grafting OFF vs ON)** | `443.5 tok/s` (`11.33 tok/st`) | **`580.6–601.6 tok/s` (`14.42–14.96 tok/st`)** | **`+30.9%–+35.6%`** |
| **Strict JSON Schema (10 complex items, Opt 5.3)** | `360.3 tok/s` (suffix off) | **`360.5 tok/s` (`9.44 tok/st`)** | **Zero short-JSON regression** |
| **Multi-Branch `anyOf` + Escaped Enum + Recursive 4-Way `$ref`** | Failed / OOM hang | **Valid JSON (`179–214 ms`) + HTTP `400` (`0.6–4.4 ms`)** | **100% PASS** |
| **SSRF (`169.254.169.254`, `127.0.0.1`, `10.0.0.1`, `[::1]`)** | Unblocked | **HTTP `400` blocked** | **Hardened** |
| **Idle VRAM (`max_ctx=1M`, `B=16`, `swa_q8=0`)** | `22,946 / 24,564 MiB` | **`22,946 MiB` cold (`23,020 MiB` warm graphs)** | **Exact parity** |
| **Workspace Unit Tests / Compiler Warnings** | `35/35` / `0` | **`46/46` / `0`** | **100% PASS** |

---

## 3. Rejected, Skipped & Refined Experiments (Empirical Evidence)

| Experiment | Measured RTX 4090 Outcome | Final Verdict & Root Cause |
|---|---|---|
| **`ks=1` on `FFN_GATE`/`FFN_UP` (`M=16`)** | Regressed live verify by **`+3.48 ms/step`** despite winning an L2-warm 1-layer microbench. | **REJECTED.** Cold GDDR6X (~400-cycle latency) needs `>= 208–256 CTAs` (`>= 2 waves`) to hide latency. |
| **Draft Vocab Shortlist (`GLIMMER_DRAFT_VOCAB=65536`)** | Cut `draft_ms` by `-0.84 ms`, but dropped Rust decode `188.8 → 130.0 tok/s` (`-31%`) and 3.9K `229.4 → 194.2 tok/s`. | **DEFAULT OFF (`0`).** Muse Glimmer 1.5's 200K BPE maps common Rust (`usize=113246`) and French (`modernes=158127`) tokens above 65K. |
| **Hybrid `BM=64 + ks=2` for `M=33..64` (`GLIMMER_EXL3_BM32=2`)** | Slower than pure `BM=32` by `+3.3 ms` (`M=33..64`) and `+1.3 ms` on `B=16 avg_pf`. | **REJECTED (`BM32=1` locked).** `BM=32` fuses Hadamard-128 in smem without `ws_Z` DRAM writes. |
| **SWA `Q8_0` KV (`GLIMMER_SWA_Q8=1`)** | Saves `~731 MiB` at `B=16` with minor quality risk on edge-case prompts. | **DEFAULT OFF (`0`).** `22,946 MiB` already leaves `~1.6 GiB` headroom in exact FP16. |
| **CPU Trigram Fork Reranking (`DForkTree`)** | Measured via `GLIMMER_LOG_TOP16_COVERAGE=1` (`1,536` tok, `407` rejects): Rust **`62.3%`** (`96/154`), Prose **`54.5%`** (`138/253`), Combined **`57.5%`**. | **SKIPPED (DATA-BACKED).** `37.7%–45.5%` of rejects are outside top-16 altogether; reranking existing top-16 candidates cannot clear the `4.98 tok/step` break-even. |
| **Unbounded registers in `rt_global_decode_q4_paged_batched_qtiled`** | Compiled to `135 regs/thread` → `1 CTA/SM` (2 waves at `B=3..4`, `+0.84 ms/step` regression). | **FIXED (`__launch_bounds__(256, 2)` + templated `SPLITS=32`).** Hit exact `128` regs, `0` spills, `2 CTAs/SM` (1 wave), cutting `B=4` verify `-1.76 ms/step`. |
| **Naive `>= 6`-token Suffix Grafting inside DFlash 2's 2K SWA** | Regressed short strict JSON Schema (`360.3 → 348.2 tok/s`, `9.44 → 9.08 tok/st`) when 6-token JSON boilerplate evicted DFlash branches. | **REFINED (SWA-AWARE GATING).** Require `>= 6` tok outside DFlash's 2,048-tok SWA window (where DFlash is blind) and `>= 12` tok inside SWA + protect depth-1 top-1 branch → **`360.5 tok/s`** short JSON parity + **`+31–36%`** at 8.3K. |

---

## 4. Research Literature Survey & Engine Mapping

### 4.1 Foundations & Papers Adopted / Adapted in Production

| Paper / Line of Work | Core Idea | How Adapted in `glimmer1.5-4090-engine` | Measured Impact Here |
|---|---|---|---|
| **FlashAttention-2** (Dao, 2023) & **FlashDecoding** (Dao et al., 2023) | Warp-split-Q online softmax tiling + Split-K parallel reduction across sequence length | `vit_attn_fa2_f16_q64_kernel` (0 MiB extra VRAM via dead `d_norm`), Q-in-registers `T_TILE=32` Global prefill, Shared Q-tiled Split-K Global Q4 (`128` regs, 1 wave) | ViT attn **2.90×**, 185 DPI OCR **1.28×** (`1,192 ms`), 42K `B=4` **`+14.3%`**, 1M Global decode `772 GB/s` |
| **PagedAttention** (Kwon et al., 2023) & **RadixAttention / SGLang** (Zheng et al., 2024) | Fixed-size paged KV blocks + prefix-tree KV sharing across requests | 16,384 × 64-tok Planar `uint4` Global pages (`3.656 GiB` @ 1M ctx) + chained FNV-1a hashes mixing tokens, 128-bit `MediaSpanIdentity`, and `abl_on` | Zero fragmentation, `99.1%` shared-sys reuse, `100.6K` `B=4` `368.6 tok/s` |
| **DFlash / Block Speculative Decoding** + **SpecTree / Medusa / EAGLE-2** + **Multi-Child Max-Coupling** | Non-causal block drafter + single-pass tree attention mask + lossless multi-branch verification | 5L DFlash 2 + `K=4` DDTree (`depths[16]`, `anc_mask[16]`), `B=2..4` dynamic 16-row joint-frontier allocator, exact greedy & TVD=0 max-coupling verification, 2-launch fused compaction | Greedy Rust **`+43.1%`**, sampled Rust **`+16.5%`**, 101K decode **`+64.2%`**, asym `B=3` **`+7.5–9.0%`** |
| **Marconi** ([arXiv:2411.19379](https://arxiv.org/abs/2411.19379)) & **FrontierReplay** ([arXiv:2611.26020](https://arxiv.org/abs/2611.26020)) | Hybrid/stateful-SSM prefix caching via strategic state checkpoints at template/turn/branch boundaries (avoiding lossy approximate partial-ring replay, which lost 13–17% accuracy in FrontierReplay) | **v2.14.0 Bug 1**: Dual-boundary pooled SWA ring snapshots at `sys_snap_pos` (system+tools) and `prompt_tokens.len()` (pre-reasoning) + reply end (`max_swa_snapshots=48`, orphan pruning, exact `earliest_valid_pos` check) | 15K reasoning chat Turn 2/3 **`0% → 97.4%` (`2.2–2.5×`)**; shared-sys NewChat **`0% → 99.1%` (`15.6×`)** |
| **Graft** ([arXiv:2605.20104](https://arxiv.org/abs/2605.20104)), **Hybrid Verified Decoding** ([arXiv:2606.01019](https://arxiv.org/abs/2606.01019)), & **SuffixDecoding** ([arXiv:2411.04975](https://arxiv.org/abs/2411.04975)) | Retrieve matching suffix continuations from prompt/output history and graft them into neural draft trees, target-verified losslessly | **v2.15.0 Research 6.2**: Zero-VRAM 32K bounded suffix matcher with **SWA-aware dual gating** (`>= 6` tok outside DFlash's 2,048-tok SWA, `>= 12` tok inside) + depth-1 top-1 branch protection (`dflash.rs`) | 8.3K code-edit **`+30.9%–+35.6%`** (`443.5 → 580.6–601.6 tok/s`, `14.4–15.0 tok/st`), **`0%`** short-JSON/prose regression |
| **XGrammar-2** ([arXiv:2601.04426](https://arxiv.org/abs/2601.04426)) | Memoized grammar compilation, multi-branch union handling, fast token filtering, speculative rollback | **v2.15.0 Bugs 6–7 & Opt 5.3**: Memoized `$ref` DAG arena (`MAX_SCHEMA_NODES=2048`), multi-branch `anyOf`/`oneOf` + escaped-string FSM, off-thread HTTP `400` validation, O(1) 256-bit `allowed_first_byte_mask()` prefilter | Recursive 4-way `$ref` AST in `214 ms`, strict 10-item JSON Schema **`360.5 tok/s`** (`9.44 tok/st`) |

### 4.2 Candidate Literature Evaluated for Future Cycles

| Paper / Idea | Relevance to `glimmer1.5-4090-engine` | Gate / Precondition Before Implementing |
|---|---|---|
| **SAW-INT4** ([arXiv:2604.19157](https://arxiv.org/abs/2604.19157)) | Hadamard-128 rotation before 4-bit KV quantization to spread outliers. Fits the 13 NoPE Global layers cleanly with `0 MiB` VRAM (reusing existing Hadamard-128 kernels). | Our Planar `Q4_0` already uses 32-element scale groups (not 128) and does not collapse. Benchmark 100K+ recall vs FP16 first; adopt only if measurable recall gap exists. |
| **BASTION** ([arXiv:2605.29727](https://arxiv.org/abs/2605.29727)) | Cost-aware dynamic tree sizing built specifically for DFlash drafters (note: in BASTION's own SGLang test, fixed 16 rows won at `B=1`). | Gate behind **Opt 5.6**: benchmark 32-row verify (`~28.4 ms` vs `~21 ms` for 16) on identical `B=2..3` prompts; proceed only if extra rows add `>30%` accepted tokens. |
| **Continuous Host-RAM SWA Streaming** (extension of 6.1) | Stream all 39L SWA K/V continuously to DDR4 (`~3.7 GiB / 100K tok`), turning every 64-tok page into an exact resume point and enabling tail-first eviction. | Only needed if 1M pool saturation or mid-turn branching exceeds the 48-snapshot DDR4 boundary cache. |
| **XGrammar-2 Full Per-State Token Bitmasks** (extension of 6.5) | Precompute/cache exact 202K token bitmasks per grammar state instead of per-token FSM checks after the first-byte prefilter. | High value if complex strict JSON Schema workloads become CPU-bound during high-concurrency batches. |

### 4.3 Papers Reviewed & Explicitly Deferred / Skipped

| Paper | Reason Skipped |
|---|---|
| **DFlare** ([arXiv:2606.02091](https://arxiv.org/abs/2606.02091)) | Requires retraining the DFlash drafter (~160 GPU-hours on 32 GPUs) for a 5–11% gain. |
| **CompactAttention** ([arXiv:2605.16839](https://arxiv.org/abs/2605.16839)), **FlashPrefill** ([arXiv:2603.06199](https://arxiv.org/abs/2603.06199)) | Approximate attention violating our lossless invariant; only 13/52 layers are global; CompactAttention was slower than dense attention on a single 128K request. |
| **UniVer** ([arXiv:2605.04543](https://arxiv.org/abs/2605.04543)), **Dynamic Delayed Tree Expansion** ([arXiv:2602.16994](https://arxiv.org/abs/2602.16994)) | Benefit sampling-only paths where our TVD=0 max-coupling DDTree already reaches `173.3 tok/s` vs `187.6` greedy. |
| **TALON** ([arXiv:2601.07353](https://arxiv.org/abs/2601.07353)) | Designed for autoregressive layer-by-layer drafters rather than block-parallel DFlash. |
| **Test-Time Speculation** ([arXiv:2605.09329](https://arxiv.org/abs/2605.09329)) | Online drafter fine-tuning requires optimizer/activation VRAM incompatible with a 24 GiB RTX 4090 hosting a 1M KV pool. |

---

## 5. Audit Resolution Matrix (`v2.13.0` Deep Audit → `v2.15.0`)

Every finding from the `v2.13.0` codebase audit is tracked below with its current status, code location, and verification proof:

| Audit Item | Status | Implementation Location | Verification |
|---|---|---|---|
| **Bug 1**: Multi-turn reasoning drops wipe SWA prefix cache | **FIXED (`v2.14.0`)** | `scheduler.rs` (`sys_snap_pos` + prompt-end snapshots), `paged_kv.rs` (`max_swa_snapshots=48`, orphan pruning), `Cargo.toml` (`preserve_order`) | Live 15K chat: Turn 2/3 **`0% → 97.4%`**, NewChat **`99.1%`** (`15.6×`) |
| **Bug 2**: Correlated unseeded first-token draws | **FIXED (`v2.14.0`)** | `engine.rs` (`init_rng_state` SplitMix64), `main.rs` (`REQ_SEQ` mixing) | Unit test + live 6× parallel `temp=0.8`: `1 → 5` unique |
| **Bug 3**: Batched decode breaks DFlash drafter context | **FIXED (`v2.14.0`)** | `engine.rs` (`decode_batched_paged` `dflash_tap_slots` + 6-tuple graph key), `scheduler.rs` | Live concurrent decode+prefill (`6.3×`) |
| **Bug 4**: String tool args coerced to JSON types & sorted | **FIXED (`v2.14.0`)** | `tokenizer.rs` (`ToolParamTypes`, `parse_glimmer_reply_with_types`), `scheduler.rs` | Unit test + live: `zip_code/flag_text/content` all `str`, original order |
| **Bug 5**: Dead/stalled scheduler keeps `/health` at `200` | **FIXED (`v2.14.0`)** | `scheduler.rs` (`SCHED_STATE_*`, heartbeat, `catch_unwind` + `exit(1)`), `main.rs` (`503`) | `/health` exposes `scheduler_heartbeat_age_secs` |
| **Bug 6**: Multi-branch `anyOf`/`oneOf` & escaped `enum`/`const` | **FIXED (`v2.15.0`)** | `json_fsm.rs` (`JsonFsm { branches }`, `unescaped_buf`, `\uXXXX`) | Unit test + live variant 1 & 2 (`'say "hi"'`) PASS |
| **Bug 7**: Recursive `$ref` OOM/hang & silent fallback | **FIXED (`v2.15.0`)** | `json_fsm.rs` (`SchemaNode::Graph`/`Ref`, `MAX_SCHEMA_NODES=2048`), `main.rs` (`spawn_blocking` → HTTP `400`), `stream_vision.rs` | Unit test + live 4-way AST (`214 ms`) + HTTP `400` (`<5 ms`) |
| **Bug 8**: `<|eot|>` prompt injection & `<|` mangling | **FIXED (`v2.14.0`)** | `tokenizer.rs` (`PromptSegment`, `encode_plain`, `encode_glimmer_chat_prompt`) | Unit test (injection blocked, F# pipes & tool names preserved) |
| **Bug 9**: Concurrent temp-path collision & truncated PDFs | **FIXED (`v2.14.0`)** | `vision.rs` (`unique_temp_dir`/`unique_temp_file` × 7 sites, `pdfinfo` page check) | Code audit + PDF regression pass |
| **Bug 10**: Saved KV fingerprint omits weights/tokenizer/ABL | **FIXED (`v2.16.0`)**; the `v2.14.0` fix looked for files under the wrong names, so a change of weights went unnoticed | `digest.rs`, `weights.rs` (`ModelFiles::content_files`), `engine.rs` (`glimmer-kv-fp-v3`, full content of the loaded files) | Unit tests; on the GPU, 0 of 5,372 tokens reused after changing 4 bytes of the weights, 5,312 after a plain restart |
| **Opt 5.1**: Keep speculating during concurrent prefill | **FIXED (`v2.14.0`)** | `scheduler.rs` (`dflash_eligible` allows `active_prefill`, cooldown `1.10`) | Live 26K cold prefill: `~2.1 → 13.2–18.7 tok/s` (**`6.3×`**) |
| **Opt 5.2**: Stop copying full 12.9 MB logits when tools idle | **FIXED (`v2.14.0`)** | `engine.rs` (`host_logits_m16: PinnedHostBuf`, `is_masking_active()`, lazy 808 KB fallback, per-seq fetch) | Live `with_tools`: `328.7 → 361.4 tok/s` (`+10.0%`, 0 penalty) |
| **Opt 5.3**: Fast grammar token filtering | **PARTIAL (`v2.15.0`)** | `json_fsm.rs` + `engine.rs` (O(1) 256-bit `allowed_first_byte_mask()` prefilter); full XGrammar-2 per-state bitmask cache deferred | Live strict 10-item JSON Schema: **`360.5 tok/s`** (`9.44 tok/st`) |
| **Opt 5.4**: Move video `ffmpeg` & prompt tokenization off GPU thread | **FIXED (`v2.14.0`)** | `vision.rs` (`extract_video_frames_cpu`), `scheduler.rs` (`preprocess_job_media` offloads video + `>= 4 KB` plain-text BPE) | Live non-blocking ingest verified |
| **Research 6.1**: Boundary SWA snapshots (Marconi / FrontierReplay) | **FIXED (`v2.14.0`)** | Dual-boundary `sys_snap_pos` + prompt-end snapshots (host-RAM full SWA streaming kept as future option) | Live Turn 2/3 `97.4%`, NewChat `99.1%` |
| **Research 6.2**: Suffix-Retrieval Grafting (Graft / HVD / SuffixDecoding) | **FIXED (`v2.15.0`)** | `dflash.rs` (SWA-aware `find_suffix_continuation` + `graft_suffix_into_tree`), `engine.rs`, `scheduler.rs` | Unit test + live 8.3K edit **`+30.9%–+35.6%`**, 0% short-JSON regression |
| **Smaller Behaviour Fixes** (fast-lane model match, `tool_call_id` name, OpenAI 400 errors, SSE `role`, `n > 1` 400, prewarm `media_spans`, orphan rings, NVMe delete-on-error) | **FIXED (`v2.14.0`)** | `main.rs`, `tokenizer.rs`, `scheduler.rs`, `paged_kv.rs` | Unit tests + live API suites PASS |
| **Security & Deployment** (SSRF blocking + DNS pinning + redirect checks, Office zip-slip & 16/32 MiB caps, optional `GLIMMER_API_KEY`, default security headers, `--ubatch 1024` alignment, `stop_grace_period: 30s` + `20 s` bounded drain) | **FIXED (`v2.15.0`)** | `scheduler.rs`, `vision.rs`, `main.rs`, `Dockerfile`, `docker-compose.yml` | Unit tests + live SSRF HTTP `400` + header checks PASS |
| **Former backlog** (KV OOM pause-instead-of-fail, tail-first page eviction, incremental prewarm, faster BPE, `Cargo.lock`/toolchain pin, non-root container UID) | **FIXED (`v2.16.0`)** | See section 6 | Unit tests |
| **Remaining backlog** (Opt 5.6–5.7, Research 6.3–6.4) | **TRACKED** | [ARCHITECTURE.md §11](ARCHITECTURE.md#11-next-steps) and §4.2 above | Needs GPU measurements |

---

## 6. Audit Resolution Matrix (`v2.15.0` Audit → `v2.16.0`)

Item numbers are those of the `v2.15.0` audit. Checked with unit tests, a differential test of the JSON guard, end-to-end server tests, and on an RTX 4090 against `v2.15.0` (results below).

| Item | Status | Where |
|---|---|---|
| **Bugs 1–2, 22**: suffix drafts write past reserved memory, copy image placeholders, miss usable matches | **FIXED** | `engine.rs` (`ensure_reserved`), `dflash.rs` (`find_suffix_continuation`, `graft_suffix_into_tree`) |
| **Bug 3**: Office uploads fail | **FIXED** | `office.rs` (no external `unzip`) |
| **Bugs 4, 7**: schema crashes the server, JSON guard too strict and too loose | **FIXED** | `json_schema.rs`, `json_fsm.rs` |
| **Bug 5**: saved cache survives a change of weights | **FIXED** | `digest.rs`, `weights.rs`, `engine.rs` |
| **Bugs 6, 8–9**: text becomes a tool call, tool guard gaps, tool history rebuilt wrongly | **FIXED** | `tokenizer.rs`, `tool_fsm.rs`, `engine.rs` |
| **Bug 10**: stream client sends its key unencrypted | **FIXED** | `scripts/glimmer_stream_client.py` |
| **Bugs 11–12, 20–21**: stream `Origin`, reconnects, `null` settings, cancellation | **FIXED** | `stream_vision.rs` |
| **Bugs 13, 16–18, 24–26, 28–29**: shutdown, abandoned prefills, prewarm, page pressure, eviction order, health, drafter state | **FIXED** | `main.rs`, `scheduler.rs`, `paged_kv.rs` |
| **Bugs 14–15, 27**: media limits, FFmpeg playlists, thin images | **FIXED** | `external.rs`, `vision.rs`, `scheduler.rs` |
| **Bugs 19, 23**: layer norm race, drafter loaded as main model | **FIXED** | `runtime_vision.cu`, `weights.rs` |
| **Low and dormant issues** (section 5) | **FIXED** | All crates |
| **Opt 1–2, 5, 8, 10**: one-pass eviction, chunked prewarm, rows on demand, tokenizer, pinned drafter input | **DONE**. No measurable change in the speeds below | `paged_kv.rs`, `scheduler.rs`, `engine.rs`, `tokenizer.rs`, `dflash.rs` |
| **Opt 7**: cheaper JSON guard | **PARTIAL**: free text is no longer stored, and flags settle most tokens. No token mask per grammar state | `json_fsm.rs`, `engine.rs` (`TokenPrefilter`) |
| **Opt 9**: graph for one plain step | **DONE**, on by default: 4–5% faster, scores identical bit for bit | `engine.rs` (`GLIMMER_SOLO_GRAPH`) |
| **Opt 3–4**: skip the drafter on strong copies, suffix drafts for 2–4 requests | **REJECTED** after measuring: 14% slower, and no gain | [ARCHITECTURE.md §9](ARCHITECTURE.md#9-optimization-history--rejected-experiments-do-not-re-try) |
| **Opt 14**: vision encoder | **PARTIAL**: images are decoded off the scheduler thread. The kernel work is open | `vision.rs` |
| **Opt 6, 11–13, 15–16**, research ideas | **OPEN** | Need GPU measurements |

### `v2.16.0` against `v2.15.0` on an RTX 4090

Same machine, model and prompts, one run after the other. Greedy unless stated; medians of 3 runs (batches: mean of 2).

| Workload | `v2.15.0` | `v2.16.0` |
|---|---:|---:|
| Code, 256 tokens | 282.5 tok/s | 281.6 tok/s |
| Code, sampled at 0.6 | 245.6 tok/s | 250.2 tok/s |
| Edit in an 8.5K prompt | 540.7 tok/s | 539.3 tok/s |
| JSON Schema, 10 items | 232.5 tok/s | 237.6 tok/s |
| 12 varied prompts, tokens per step | 3.449 | 3.467 |
| 12 varied prompts, time per step | 24.45 ms | 24.51 ms |
| 16 parallel requests | 585.9 tok/s | 586.2 tok/s |
| First token, 7.1K / 87K prompt | 3.29 s / 44.2 s | 3.30 s / 44.3 s |
| Plain decoding, no drafter | 46.6 tok/s | 48.9 tok/s |
| Right tool with `tool_choice: "required"`, 5 tools | 17 of 24 | 24 of 24 |
| GPU memory after the run | 23,092 MiB | 23,106 MiB |

One story prompt ran at 105.6 against 97.6 tok/s because the two versions wrote different stories. Replies can differ from `v2.15.0` where the top two tokens are almost tied.

---

## 7. Optimization Roadmap of December 2026

17 proposals, checked against the code, the papers and an RTX 4090. "Measured" means on the card with the real model unless stated.

### Adopted

| Change | Measured |
|---|---|
| **FP16 sums for long prompts** (instead of FP8, proposal 5) | 16,385 tokens: `2,118 → 2,900 tok/s`. After every 512 tokens of 45,000 tokens of code and 60,000 of prose, the loss changed by `+0.013` and `-0.022`, and the divergence is about that of reading in chunks of 256. 120 of 120 codes recalled, two needles found in 97,719 tokens |
| **Sharper draft trees for sampled replies** (from proposals 3 and 4) | 16 requests that were not used for tuning: `134.7 → 150.2 tok/s` at 0.6 and `116.5 → 133.4` at 1.0. Greedy replies did not gain and keep their value |
| **Picture encoder kept in pinned RAM** (instead of FP8, proposal 2) | 640x480: `565 → 195 ms`, 1280x720: `545 → 300 ms`, a full page stays at `1.1 s` |
| **Picture encoder in free pages of the text cache** | 128x128: `165 → 23 ms`, 640x480: `169 → 76 ms`, 1280x720: slightly less. No extra VRAM, and text takes the pages back when it needs them |
| **4-bit cache unpacked in FP16** (proposal 12) | The unpacking alone is 3 times as fast, with the same bits for every byte and scale. The recipe in the proposal would have swapped neighbours |
| **Weights leave the L2 cache first** (proposal 13) | One reply: `24.1 → 22.8 ms` a step (`183 → 194 tok/s`), four: `448 → 468 tok/s`, one after 16,385 tokens: `204 → 213 tok/s`. Reading a prompt stays the same. A weight is read once a step, so keeping it only pushes out what is used again |
| **Repeatable drafts** (proposal 17) | The same greedy request 36 times: 1 reply, before 2. The matrix the proposal names splits into two parts and was never affected, the drafter's K, V and convolution matrices were |

### Not adopted

| Proposal | Why |
|---|---|
| 1. Grammar as a drafter | Measured, no gain. See ARCHITECTURE.md, section 9 |
| 2, 5. FP8 weights and inputs | FP8 (E4M3) keeps 4 significant bits. Its rounding error is close to that of the 4.45-bit weights themselves, and larger than that of INT8 for the evenly spread values after the Hadamard transform. Not measured, since FP16 sums give most of the speed without it |
| 3. DICE ([arXiv:2611.27891](https://arxiv.org/abs/2611.27891)) | It needs a verifier that shares its random numbers with the drafter. With the verifier unchanged, as proposed, replies would no longer follow the model's distribution. `GLIMMER_ZE` is such a verifier and still slower |
| 4. 24 or 32 rows per check | Estimate from measured rates: a step costs about 29% more. With 8 replies, 4 rows each instead of 2 give about 46% more tokens, so about 13% more speed. With 4 replies about a tie or a loss. It needs new attention kernels |
| 6. Overlapping scheduler | In the CLI benchmark, drafting and checking are all but about 0.1 ms of a step. The server was not measured |
| 7. Shared attention for shared prefixes | Not measured. Only useful for several long replies with the same beginning at once |
| 8. Drafter's head and top 16 in one kernel | At most 1–2% |
| 9. Phrases from earlier replies | Not measured |
| 10, 11. Rotated cache, SageAttention2 | The first needs a gap in recall, and none is known (see above). The second lowers precision |
| 13. Cache hints | Not measured |
| 14. Prompt and reply in one pass ([arXiv:2403.02310](https://arxiv.org/abs/2403.02310)) | Not built. Measured what it could save: a chunk of 512 tokens takes 177 ms and checking a draft 22 ms, so at best 11% per round, not 20–40%. The 16 rows would have to replace prompt tokens, because 528 rows take 235 ms, more than both apart. That leaves about 9% for the prompt and 12% for the reply (11% and 19% with chunks of 256), and only while both run. Attention and the output layer of the check would still run apart, so less in practice. A reply's rounding would also depend on what others are reading |
| 15. Prefix cache in main memory | The live server used 1,256 of 16,384 pages, so nothing is evicted |
| 16. Fused norm before the weights | Those reads come from the L2 cache, not from memory. Estimated at about 1% |

## 8. Audit Experiments P01–P06 (December 2026)

The rule was to keep a change only if its own workload gets faster, repeatably. All numbers are from an RTX 4090 with the real model, unless stated.

| Experiment | Result | Decision |
|---|---|---|
| **P01. Constrained tokens from the short list** | The short list was already in use (`v2.19.0`). But half of the constrained rows of a sampled JSON reply (`top_k` 20) needed the complete scores, because so few tokens are legal between two strings. Then the CPU asked the matcher about most of the 202,048 tokens: 0.55 ms a row. A prefix tree of the tokens (`token_tree.rs`) lists the legal ones directly | **Kept.** At 0.7: voice commands `346 → 431 tok/s`, a long tool call `252 → 274`, JSON with `top_k: 0` `119 → 162`. JSON at 0.6 and 1.0: `184 → 195` and `195 → 207`. The replies are the same to the last byte |
| P01, first attempt: tokens by first byte | Saved 0.2 of 1.5 ms. JSON allows spaces, and tokens that start with one are a large part of the vocabulary | Replaced by the tree |
| **P02. Skip draft work nobody can use** | Fewer rows save nothing: the drafter takes 3.1 ms a step either way. If only one of 2 or 4 replies drafts, drafting deeper for it gives 13% or 16% more tokens per second. But that was the case in 1% of steps with 2 replies and never with 4. With 4, up to 18% of steps had 2 or 3 that draft | Not built. Estimated at 1% or less over all |
| **P03. Reserve one row before 16** | 12 chats at once in a context of 8,192 tokens, three runs each: `28 → 14` pauses, `236 → 241 tok/s`, the same waiting times. The live server did not pause once in 72 hours | Not kept |
| **P04. One pass over a shared prefix** | With 64K tokens in common, a step takes 26.8 ms for one reply, 27.9 for two and 27.0 for four. Sharing could save the difference at most, about 1 ms | Not built |
| **P05. Faster search for a cached prefix** | Built and compared with the old search on random cases. For a million tokens `4.1 → 3.5 ms`, for a voice command nothing. The rest is hashing | Not kept |
| **P05. Only the best token for greedy batches** | Ranking takes 0.06 ms for the best 64 and 0.02 ms for the best one, of 24 ms | Not built |
| **P06. Zero Entropy** | 8–13% slower with one and with four replies | Stays off |
| **P06. PASTree** | Scoring neighbouring tokens is what the selector does already. Without it: code +4%, a story −4%, reasoning −6%, four replies −1% | Nothing to add |
| **P06. Coda** | Speeds up moving paused replies. There are none | Deferred |

## 9. Rows That Don't Depend on Each Other (December 2026)

`GLIMMER_SAME_ROWS=1`, off by default. See Next Steps in [ARCHITECTURE.md](ARCHITECTURE.md#11-next-steps) for why.

| Measured on an RTX 4090 | cuBLAS | Own kernel |
|---|---|---|
| Values that change with the number of rows (2 to 1,024) | up to 99.8% | none |
| 6,656 x 256, 16 / 512 rows | 6.9 / 17.4 us | 9.5 / 30.3 us |
| 4,096 x 6,656, 16 / 512 rows | 21.4 / 178.9 us | 32.8 / 299.8 us |
| 6,656 x 19,968, 512 rows | 0.87 ms | 1.29 ms |
| Reading 16,385 tokens | 5.63 s | 5.69 s |
| A step with 1, 2 and 4 replies, drafted or not | 24.38, 19.52, 24.01 ms | 24.48, 19.66, 24.17 ms |

Replies that differ from plain decoding in `--paged-parity`, all 35 cases with 173 replies in each row, 1 to 16 at once:

| Prompts | Temperature | Default | Own kernel | Now equal | Newly different |
|---|---|---|---|---|---|
| Code | 0 | 34 | 20 | 16 | 2 |
| Story | 0 | 23 | 18 | 17 | 12 |
| Explanation | 0 | 59 | 55 | 26 | 22 |
| Code, `GLIMMER_ZE=1` | 0.6 | 50 | **59** | 22 | 31 |

Greedy replies differ less often, sampled ones more often. A gain for one set of prompts says little about another, so any change to this has to be measured for all of them, greedy and sampled apart.

The same code prompts through other paths, without the own kernel: chains instead of trees 31 greedy and 48 sampled replies differ, without graphs 34 and 50 (the same ones as with graphs), and with `GLIMMER_DRAFT_VOCAB=4096` 29 greedy ones.
