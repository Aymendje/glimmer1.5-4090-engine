# `glimmer1.5-4090-engine` — Technical Architecture & Engineering Reference

> **Version**: `v2.23.1`  
> **Scope**: Complete technical blueprint of every kernel, memory layout, speculative decoding algorithm, KV cache invariant, streaming subsystem, security model, benchmark methodology, and lessons learned from Cycles 0–5 + `v2.11.x`–`v2.16.0`. See **[OPTIMIZATION_AND_LITERATURE.md](OPTIMIZATION_AND_LITERATURE.md)** for the full chronological A/B ledger, research literature survey, and audit resolution matrix.

---

## 1. Design Philosophy & Hard Invariants

`glimmer1.5-4090-engine` is a single-purpose **Rust + `sm_89` CUDA 13.5** inference engine built exclusively for **Meta Muse Glimmer 1.5 30B (EXL3) + DFlash 2 + 50-layer ViT** on a single **NVIDIA RTX 4090 (AD102, `sm_89`, 24 GiB GDDR6X, PCIe 4.0 x16)** paired with large host **DDR4 RAM** (64–128 GiB).

Every architectural decision obeys four non-negotiable invariants:

1. **Zero Precision Degradation by Default**:
   - `GLIMMER_SWA_Q8=0`: All 39 Sliding-Window Attention layers store KV rings in **exact FP16**.
   - `GLIMMER_EXACT_PREFILL=1`: All prefill matmuls accumulate in **FP32** over exact FP16 activations (no lossy INT8 FFN prefill unless explicitly opted in).
   - **Speculation that keeps the model's choices**: DFlash 2 + DDTree takes the target's own best token when `temp == 0` (its scores are rounded differently than in plain decoding, see Next Steps), and uses proven **TVD = 0** multi-child max-coupling rejection sampling when `temp > 0`.
2. **Hard 24 GiB VRAM Ceiling with Headroom for 185 DPI ViT**:
   - Idle VRAM at `max_ctx=1,048,576`, `max_batch=16`, `ubatch=1024`, `swa_ring=2560`, `swa_q8=0` is about **`23,300 / 24,564 MiB`**, leaving **`~850–930 MiB`** of usable headroom once the CUDA graphs exist, for CUDA runtime overhead and 4,032-token (185 DPI full-page OCR) ViT activations.
   - Zero permanent VRAM is ever allocated for `token_embd`, the 197 MiB DFlash bilinear selector, or the 3.6 GiB 50-layer ViT (`mmproj`). The ViT may borrow free pages of the text cache (§4.5).
3. **Zero Heap/GPU Allocations on the Decode Hot Path**:
   - All activation buffers, linear scratch (`ws_wtmp`), Split-K partial accumulators, and reusable pinned DDR4 SWA buffers (`swa_pinned_pool`) are pre-allocated at startup.
   - Decode and verification paths execute inside captured **CUDA Graphs**.
4. **Cold-DRAM-First Benchmarking**:
   - AD102 has a **72 MiB L2 cache**. Microbenchmarks that touch a single layer fit inside L2 and produce misleading results (notably masking cold GDDR6X wave-latency stalls). All kernel tuning is validated with `>= 96 MiB` L2 flushes or a `320 MiB` rotating weight pool plus end-to-end live measurements.

---

## 2. Target Hardware & Exact Memory Budget

### Hardware Envelope (RTX 4090 AD102, `sm_89`)

| Spec | Value | Practical Roofline |
|---|---:|---|
| SMs / Architecture | `128` SMs (`sm_89`) | `2–6` CTAs/SM depending on registers/smem |
| GDDR6X Capacity & BW | `24,564 MiB` @ `1,008 GB/s` | `~905–920 GB/s` cold DRAM (`865–905 GB/s` achieved) |
| L2 Cache | `72 MiB` | Requires `>= 96 MiB` flush for cold-DRAM tests |
| FP16→FP32-Acc Tensor Core | `165.2 TFLOPS` | `~135–139 TFLOPS` achieved in fused EXL3 `BM=64` |
| Host Bus | PCIe 4.0 x16 (`~24–26 GB/s`) | Parks 1M KV (~3.75 GiB) in ~165 ms; streams 50L ViT live |

### Exact VRAM & Host DDR4 Layout (`max_ctx=1,048,576`, `max_batch=16`, `swa_q8=0`)

| Component | Residency | Size | Notes |
|---|---|---:|---|
| Target 52L EXL3 weights (`372` tensors, `4.45 bpw`) | **VRAM** | `~12.76 GiB` | Loaded from `dense.exl3` via mmap (`exl3.rs`) |
| Target `lm_head` (`202,048 × 6,656`, `Q6_K`) | **VRAM** | `~1.05 GiB` | Load-time repacked `[nb, N/8, 8]` in-place (`+0 MiB`) |
| 13L Global NoPE KV (`Planar uint4 Q4_0`, `1M` ctx) | **VRAM** | `3.656 GiB` | `13 × 2(K/V) × 2(kv_h) × 72 B = 3,744 B/tok`; `16,384` × 64-tok pages |
| 39L SWA KV (`FP16`, `swa_ring=2560`, `B=16`) | **VRAM** | `~1.52 GiB` | `97.5 MiB/slot` (`51.8 MiB/slot` if `swa_q8=1`) |
| 5L DFlash 2 drafter weights + `9` tap/KV slots | **VRAM** | `1.65 GiB` | `Q2_K`/`Q3_K`/`Q4_K`/`Q6_K` repacked; `50 MiB` tap ring/slot |
| Pre-allocated scratch (`Workspace`, `ws_wtmp`, `logits_m16`) | **VRAM** | `~2.3 GiB` | Shared across prefill, verify, and streamed ViT layers |
| CUDA context + shared CUDA Graphs | **VRAM** | `~0.5 GiB` | Single shared `verify_paged_graphs` eliminates graph creep |
| **Total Idle VRAM / Free Headroom** | **VRAM** | **about `23,300 MiB` / `~850–930 MiB` usable** | A photo needs up to `695 MiB`, however many pixels it has |
| `token_embd` (`202,048 × 6,656`) | **Host DDR4** | `~1.05 GiB` | 4-thread zero-HashMap async pinned H2D lookup |
| DFlash 2 bilinear selector | **Host DDR4** | `~197 MiB` | CPU top-16 selection overlapped with GPU `lm_head` |
| 50L ViT (`mmproj` FP16) | **Host DDR4** | `~3.6 GiB` | Up to 45 layers are also in free pages of the text cache, the others go over PCIe into `ws_wtmp` (no extra VRAM) |
| Paged SWA prefix snapshots (`<= 48` slots) | **Host DDR4** | `<= 7 GiB` | Pinned host buffers + `50 MiB` DFlash tap snapshots (orphans auto-pruned) |
| Vision/PDF/Video LRU cache (`GLIMMER_VISION_CACHE_MB`) | **Host DDR4** | `2.0 GiB` | `<= 64` encoded chunks + `pdf_doc_cache` |
| Priority-paused jobs (`GLIMMER_PAUSED_DDR4_MAX_MB`) | **Host DDR4 → NVMe** | `<= 48 GiB` | Tier-1 pinned DDR4; Tier-2 NVMe spill if exceeded |

---

## 3. Target Model Geometry & Core Layer (`crates/glimmer-core`)

### Meta Muse Glimmer 1.5 30B Exact Constants (`config.rs`)

| Parameter | Value | Details |
|---|---:|---|
| Layers (`n_layers`) | `52` | `39` SWA + `13` Global NoPE (`is_global = (layer % 4 == 3)`) |
| Hidden / FFN dim | `d = 6656`, `d_ff = 19968` | All projections are exact multiples of `128` (EXL3 tile aligned) |
| Attention Heads | `32` Q / `2` KV (`GQA 16:1`), `D = 128` | `q_dim = 4096`, `kv_dim = 256` + gated attention (`attn_gate: 6656→4096`) |
| Positional Encoding | SWA: `NORM-RoPE` (`θ = 500,000`, `W = 2048`) | Global layers: **NoPE** (no rotary embedding), native `1,048,576` ctx |
| Normalization | Pre-RMSNorm (`ε = 1e-6`), Post-RMSNorm (`ε = 1e-8`) | QK-Norm applied before RoPE |
| Output Head | `logit_scale = 0.196`, `logit_softcap = 20.0` | `20 * tanh((0.196 * logit) / 20)` |
| Vocabulary | `202,048` (`0..200_000` BPE, `>= 200_000` special) | `BOS=200000`, `EOS=200001`, `EOM=200007`, `EOT=200008`, `START=200022`, `MESSAGE=200023` |
| Vision Special IDs | `IMAGE_START=200080`, `IMAGE_END=200081`, `IMAGE_PATCH=200092` | `VID_START=200082`, `VID_END=200083`, `VID_SEP=200087`, `VIDEO_PATCH=200091` |

### Core Modules (`crates/glimmer-core/src/`)

- **`exl3.rs`**: Zero-copy `memmap2` reader for `dense.exl3` + JSON tensor inventory (`Exl3Inventory`, `Exl3Blob`, `Exl3TensorSlices`: `trellis`, `suh`, `svh`, `mcg`, `mul1`).
- **`gguf.rs`**: Zero-copy `mmap` GGUF v3 parser + exact CPU dequantizers (`Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`, `BF16`, `F16`, `F32`) used for loading embeddings, norms, DFlash 2 selector, and ViT metadata.
- **`tokenizer.rs`**:
  - GPT-2 byte-level BPE encoder (`fancy_regex`) with automatic `LLAMA_VOCAB_PRE_TYPE_GPT4O` (`o200k`, `\p{N}{1,3}`) recovery whenever a `llama4` / `gpt-4o` / `museglimmer` pack's `tokenizer.json` carries a mismatched `QWEN35` single-digit fallback regex + **flat O(1) raw byte pool** (`token_bytes_pool: Vec<u8>`, `id_byte_spans: Vec<(u32, u32)>`) so `token_bytes(id) -> Option<&[u8]>` allocates nothing and takes ~2 ns.
  - **`Utf8TokenDecoder`**: Stateful incremental UTF-8 decoder holding valid incomplete 1–3 byte suffixes across BPE token boundaries until continuation bytes arrive; emits `U+FFFD` only on genuinely ill-formed byte subsequences (`e.error_len().is_some()`) or when explicitly flushed before special tokens / EOF. Prevents multi-token characters (`☐`, `☑`, `✅`, `🚀`, `🎉`) from breaking into ``.
  - **`render_glimmer_chat_segments` & `encode_glimmer_chat_prompt`**: Segment-based (`PromptSegment::Control(u32)` vs `PromptSegment::Plain(String)` via `encode_plain`) Muse Glimmer 1.5 chat template encoder — structurally immune to `<|eot|>` / control-token injection while preserving literal `<|` text (e.g., F# pipes), computing exact `sys_end_tok` system+tools boundaries, and resolving `tool_call_id` → tool name automatically when `msg.name` is omitted.
  - **`GlimmerStreamParser` & Schema-Aware ATEM Parsing**: Owns `Utf8TokenDecoder`, separates `to=self` (`StreamDelta::Reasoning`), `to=user`/`to=commentary` (`StreamDelta::Content`), and `to=<tool>` (live incremental `StreamDelta::ToolCall` JSON argument deltas with `ToolParamTypes` schema hints so string-typed numeric/bool/JSON parameters stay JSON strings while original key order is preserved via `serde_json/preserve_order`), handles UTF-8-boundary-safe stop-sequence holdback (`pending_content`), and guarantees identical output between streaming deltas and `finalize()`.
- **`json_schema.rs`** (`CompiledSchema`): Compiles a JSON Schema into a node arena (`MAX_SCHEMA_NODES=4096`, `MAX_UNION_ALTERNATIVES=256`). A schema is either enforced exactly or refused with HTTP 400 and the reason: unsupported keywords, `$ref` loops that consume nothing, options of a `oneOf` that can overlap, and schemas nothing can satisfy. `allOf` is merged. Tool parameters use the `lenient` mode, where unsupported keywords are hints.
- **`json_fsm.rs`** (`JsonFsm`): Byte-level matcher for a compiled schema (`MAX_JSON_DEPTH=256`). Branches share a linked stack and are deduplicated, and the text of free strings isn't stored, so cost doesn't grow with reply length. `tests/json_guard_differential.rs` compares it with an independent validator on random schemas and documents.
- **`tool_fsm.rs`** (`ToolCallFsm`): Incremental validator for `<atem:parameter name="...">val</atem:parameter>`, enforcing parameter names, required fields and value types.
- **`token_tree.rs`** (`TokenTree`): All tokens as a prefix tree (420,757 nodes, about 6 MB). Between two strings of a JSON answer or tool call, it lists the few legal tokens by following the matcher, and leaves out everything that starts with an illegal byte sequence.
- **`digest.rs`**: Parallel hash over the full content of the model files, for the snapshot fingerprint.
- **`roofline.rs`**: Theoretical RTX 4090 FLOPs/bandwidth ceilings used by `glimmer-bench`.

---

## 4. Hand-Tuned `sm_89` CUDA Kernels (`crates/glimmer-cuda`)

Compiled exclusively for Ada Lovelace (`nvcc -gencode=arch=compute_89,code=sm_89` via `build.rs`).

### 4.1 EXL3 Quantized Linear Kernels (`kernels/runtime_linear.cu`)

EXL3 stores each `[K, N]` weight matrix (`K, N` multiples of `128`) as trellis-coded 16×16 blocks with Hadamard-128 input/output rotations (`suh` pre-rotation, `svh` post-rotation). Rather than dequantizing into global DRAM, all hot paths fuse rotations and epilogues:

| Regime | Kernel | Algorithm & Key Tuning | Measured Perf |
|---|---|---|---|
| **`M = 1`** (Solo decode) | `rt_exl3_gemv_kernel` | 3-stage `cp.async.cg` async tile pipeline + warp-level trellis decode (`mul1`) | `~43.9 tok/s` plain M=1 |
| **`2 <= M <= 16`** (Verify / Batched decode) | `rt_exl3_tc_m16_kernel` | `mma.m16n8k16` Tensor Core + cold-GDDR6X wave-tuned Split-K (`rt_pick_ks_m16`): `FFN_GATE/UP` `ks=2` (`312 CTAs`), `FFN_DOWN/ATTN_OUT` `ks=4` (`208 CTAs`), `ATTN_Q/GATE` `ks=8` (`256 CTAs`), `ATTN_K/V` `ks=26` (`52 CTAs`, hidden behind `Q`). Fused `epilogue_mode=3/4` (`sigmoid_mul`, `SwiGLU`, next-layer H128 pre-rot). | **`865.6–874.3 GB/s`** (91–92% practical peak) |
| **`17 <= M <= 96`** (Short prefill, `GLIMMER_EXL3_BM32=1`) | `rt_exl3_tc_bm32_kernel` | 4-warp `BM=32 × BN=128` (`__launch_bounds__(128, 4)`, `15 KB` smem) + fused in-smem Hadamard-128 (`svh`), avoiding `BM=64` tail waves and `ws_Z` writes. | **`28.4 ms`** @ 32 tok (`-39.1%` vs `BM=64`) |
| **`M > 96`** (Long prefill) | `rt_exl3_tc_f16_sums_kernel` | Adds each 32 products in FP16 and those sums in FP32, because GeForce cards run the tensor cores at half speed with FP32 sums. Weights are divided by 128 meanwhile, so no FP16 input can overflow a sum. Tiles of 128 rows above 256 tokens (2 at a time per SM), otherwise 64 rows (4 at a time). Results differ from the kernel below by 0.03%. | up to **221 TFLOPS**, `2,900 tok/s` on 16K |
| **`M > 96`** with `GLIMMER_FP16_SUMS=0` | `rt_exl3_tc_bm64_kernel` | Single-pass `BM=64` exact FP32-acc TC (`__launch_bounds__(256, 3)`) with 2D L2 tile swizzle (`SWIZ=16`), in-smem Hadamard-128 + `svh` + fused epilogue (`sigmoid_mul`/`SwiGLU`) + next-layer pre-rot into disjoint `ws_wtmp`. Eliminates 114 GB 2-pass `EXL3→FP16+cuBLAS` traffic. | **`135–139 TFLOPS`** (84% Ada FP32-acc peak; `2,310 tok/s` @ 3.9K) |
| **Optional INT8 prefill** (`GLIMMER_EXACT_PREFILL=0`) | `rt_exl3_to_i8` + `cublasGemmEx` | Fused dynamic X→INT8 + single-pass EXL3→INT8 + `CUDA_R_8I→CUDA_R_32I` cuBLAS + fused rescale + H128. Kept opt-in only. | Higher peak prefill, lower precision |

### 4.2 Repacked Direct-Register K-Quant TC & Exact Top-K (`kernels/runtime_dflash.cu`)

Used by the `202,048 × 6,656` `Q6_K` `lm_head` AND all 5 layers of the DFlash 2 drafter (`Q2_K`, `Q3_K`, `Q4_K`, `Q6_K`):

- **Load-time in-place repack (`df_repack_kquant_kernel`)**: Transposes GGUF `[N, nb]` block layout to `[nb, N/8, 8]` so 8 consecutive rows needed by `mma.m16n8k16` load coalesced via `cp.async`. Zero permanent extra VRAM.
- **2-Stage High-Occupancy Direct-Register TC (`df_kquant_xmma_tc_kernel`, `STAGES=2`, `__launch_bounds__(128, 6)`)**: Pre-packs `X` into L2-resident `X_mma` (`df_pack_x_mma_m16_kernel`), eliminates both `smem_X` and `smem_W` dequant staging, dequantizes directly into MMA registers at 50% SM occupancy (6 CTAs/SM):
  - Cold-DRAM `Q6_K` `lm_head`: **`905.0 GB/s`** (**90.5% of theoretical 1,008 GB/s peak**, `max_abs_diff = 0.000000`).
  - Cold-DRAM `Q4_K` / `Q3_K` / `Q2_K`: **`621 / 581 / 569 GB/s`**.
- **Exact Register Top-8 + Refill-on-Exhaustion (`df_batch_top16_stage1_kernel`, `df_batch_softcap_top64_stage1_kernel`, `df_batch_top64_stage1_kernel`)**:
  - Each warp lane keeps an exact descending top-8 buffer; if a lane's buffer exhausts during cross-lane merge (e.g., >8 winners concentrated on one lane), it triggers an exact refill pass from DRAM. Ties break deterministically on smallest token index — verified 100% bit-exact vs `std::partial_sort` across adversarial tie/skew suites.
- **Optional Permuted Draft Vocab (`df_repack_q6k_permuted_kernel`, `glimmer_rt_q6k_gemm_m16_sub`)**: Implemented in-place (`+0 MiB`), default `GLIMMER_DRAFT_VOCAB=0` (see Section 9 for why).

### 4.3 Hybrid Attention & KV Compaction Kernels (`kernels/runtime_attn.cu`)

Muse Glimmer 1.5's `32:2` GQA (`16` query heads per KV head) maps natively onto a single `16 × 128` Tensor Core tile (`mma.m16n8k16`), meaning **even `M = 1` decode and `B = 1` verify use Tensor Cores with 16× KV reuse across the 16 Q heads!**

- **39 SWA Layers (Exact FP16 `swa_ring=2560`, window `2048`)**:
  - `rt_swa_prefill_f16_qtiled_kernel`: Q-tiled FlashAttention prefill.
  - `rt_swa_verify_f16_qtiled_splitk_kernel`: Split-K `Br=8` Q-tiled verify with `ldmatrix.x4.trans`, empty-split `part_O` skip, and **16-bit DDTree ancestor bitmask** (`anc_mask[16]`). Runs all 39L at full 2048 window in **`0.565–1.27 ms`**.
  - `rt_swa_decode_batched_splitk_f16_kernel`: GQA-16 TC batched decode for `B=2..16` with `ldmatrix.x4.trans`, `S=8/16`, empty-split skip.
  - `rt_swa_compact_f16_all_layers_kernel` (and `rt_swa_compact_f16_kernel`): Fused 1-launch all-39-layer register-staged compaction using a 1 KiB static device pointer table (replaces 39 per-layer launches).
  - Optional `*_q8_kernel` equivalents exist if `GLIMMER_SWA_Q8=1` is explicitly enabled.
- **13 Global NoPE Layers (128B-aligned Planar `uint4` `Q4_0`, 64-token pages)**:
  - Storage layout: `k_qs`/`v_qs` `[2, max_ctx, 4]` of `uint4` (16 B = 32 nibbles) + `k_sc`/`v_sc` `[2, max_ctx, 4]` of `fp16` (2 B scale) = `72 B/head` = `3,744 B/tok` across 13 layers = **`3.656 GiB` at `1,048,576` tokens**.
  - `rt_global_prefill_q4_paged_qtiled_kernel`: **Q-in-registers** (32 regs/warp, zero `smem_Q`) + `T_TILE=32` cooperative 256-thread K/V dequant -> bit-identical (`max_diff = 0.0`) and 1.33× faster at 100K ctx.
  - `rt_global_verify_q4_paged_qtiled_splitk_kernel`: Split-K `Br=8, S=32` paged verify with `ldmatrix.x4.trans`, empty-split skip, and DDTree `anc_mask` (`+3.56 ms` at 101K ctx over short ctx).
  - `rt_global_decode_q4_paged_batched_qtiled_kernel<32>`: **Shared Q-tiled Split-K Global Q4 Batched Attention** (`__launch_bounds__(256, 2)`, exact `128` regs, `0` spill, `17,408 B` smem → **2 CTAs/SM = 1 wave** across `B=2..8`, up to `MAX_BATCH_QTILES=9` tiles of `<=8` rows sharing each sequence's Q4 KV scan across all rows of its mini-tree). Unified across all context lengths `1..1M` (cuts batched DFlash graph count in half) and boosts 42K `B=4` throughput by **`+14.3%`** (`188.4 → 215.4 tok/s`).
  - `rt_global_decode_q4_paged_batched_v2_tc_kernel`: GQA-16 `mma.m16n8k16` batched decode across 64-token block tables for non-speculative `B=2..16` (`772.4 GB/s` = 86% GDDR6X peak at 1M ctx!).
  - `rt_global_compact_q4_paged_all_layers_kernel`: Fused 1-launch all-13-layer register-staged compaction across page boundaries (cutting total compaction from 52 launches to **2 launches**).
  - Coalesced plane-major page park/restore (`rt_transfer_pages_plane_coalesced`): coalesces contiguous physical-page runs per KV plane into bulk PCIe 4.0 DMA transfers (reducing 100K-ctx page offload from ~163K micro-copies to ~104 bulk DMAs).

### 4.4 Fused Elementwise & `.abl2` Kernels (`kernels/runtime_ops.cu`, `abl.rs`)

- `rt_rmsnorm_f32_kernel`, `rt_postnorm_res_add_f32_kernel`, `rt_qk_norm_rope_f32_kernel` (supports tree-depth positions for DDTree), `rt_qk_norm_rope_batched_f32_kernel`, `rt_sigmoid_mul_f32_kernel`, `rt_swiglu_f32_kernel`, `rt_logit_softcap_kernel`, `rt_argmax_f32_kernel`.
- **Gated `.abl2` Refusal Switch (`rt_abl_gate_dot_f32_kernel`, `rt_postnorm_abl_res_add_f32_kernel`, `abl.rs`)**:
  - When a `.abl2` sidecar with gate probes is loaded, normal prompts with `mean(w_l · x_l + bias_l) <= 0` take **0 overhead** and run bit-identically on standard CUDA Graphs; only prompts whose gate score `> 0` activate the fused low-rank projection `y -= scale * Q (Q^T y)` inside post-norm residual add.

### 4.5 50-Layer ViT GPU-Streamed Vision Kernels (`kernels/runtime_vision.cu`, `vision.rs`)

- **No VRAM of its own**: The 3.6 GiB FP16 `mmproj` weights stay in host RAM. Layers that aren't in the text cache stream over PCIe 4.0 x16 into the pre-allocated `ws_wtmp` scratch buffer using **async double-buffered DMA** (`copy_stream` synchronized with `compute_stream` via `CudaEvent` pairs).
- **Layers in borrowed pages (`vision_home.rs`, `GLIMMER_VISION_VRAM`)**: The page pool lends its highest pages to the encoder and takes them back in two steps. 45 layers (`70.7 MiB` each) fit next to 102,400 tokens of text, 25 next to 452,736, and none beyond that. All 50 don't fit next to any text. The server fills the pages while it is idle, and any picture brings back what is missing. Measured: 128x128 `165 → 23 ms` with 45 layers and `82 ms` with 25; 640x480 `169 → 76 ms`; 1280x720 only a little faster, because computing takes most of the time there. One picture a second next to a long reply: `222 → 75 ms` until the answer.
- **FlashAttention-2 Warp-Split-Q (`vit_attn_fa2_f16_q64_kernel`)**: `Q_TILE=64, T_TILE=64`, warp Q pinned in 24 registers (`q_reg[6][4]`), `smem.Q` unioned with `smem.kv` (`26.6 KB` smem → 3 CTAs/SM), `cp.async.cg` + `ldmatrix.x4.trans`, reusing dead `d_norm` via 1-launch `float4` `vit_f32_to_f16_pair_kernel` (**+0.00 MiB VRAM**). Encodes a full 185 DPI scanned page (`16,128` raw → `4,032` merged vision tokens) in **`1,191.9 ms`**.
- **GPU Resize + Patchify (`vit_resize_patchify_rgb8_kernel`)**: Bilinear resize, normalization, and patch extraction directly on GPU for both single still frames (`v.patch_embd.weight`) and 2-frame `temporal_pair` video/stream pairs (`v.patch_embd.weight` + `v.patch_embd.weight.1` with native 2×2 temporal pooling = `112` tokens/pair).
- Also includes vectorized `float4` `vit_layernorm_f32`, fused `vit_add_bias_gelu_erf`, `vit_add_bias_residual`, `vit_rope_2d_f32`, `vit_avgpool_2x2_f32`, and `vit_pixel_shuffle_f32`.

---

## 5. Speculative Decoding: DFlash 2 + DDTree (`dflash.rs`, `engine.rs`)

### Drafter Architecture & CUDA Graphs
- 5-layer non-causal SWA drafter (`d_model=6656`, 5 tap layers injected from target hidden states, `MAX_DFLASH_SLOTS=8` resident tap/KV rings, and one for the fast lane, at `50 MiB/slot`).
- Multi-stream CUDA Graph fork-join (`wq || wk || wv`, `ffn_gate || ffn_up`, `lm_head+top16 || sel_h`) + Q-tiled Split-K Tensor Core non-causal attention (`df_attn_noncausal_tc_splitk_kernel` & batched variant) with `ldmatrix.x4.trans` and empty-split skip -> **`3.06–3.23 ms`** draft time flat from 0 to 101K context!

### DDTree 16-Row Tree Construction & Verification (`GLIMMER_DFLASH_TREE=1`)
Instead of drafting only a single linear 15-token chain, DDTree builds a **topological tree of up to 16 nodes** (`parent < node_idx`, branching factor `K = GLIMMER_DFLASH_TREE_BRANCH = 4`) from the drafter's per-position top-16 candidate distributions and host-RAM bilinear predecessor/successor scores:

1. **Logit-scale calibration**: Raw drafter scores are calibrated to target sharpness (`logit_scale / temperature`) with `GLIMMER_TREE_GREEDY_SCALE=0.50` (greedy) and `GLIMMER_TREE_SAMPLE_MULT=2.0` (sampled, `min(0.7, 2 × logit_scale / temperature)`).
2. **Single-pass target verification**: All 16 tree nodes are verified in **one** captured `M=16` target CUDA Graph execution using `depths[16]` (passed to `rt_qk_norm_rope_tree` so RoPE positions match tree depth) and `anc_mask[16]` (16-bit ancestor mask inside SWA & Global verify kernels so every node attends strictly to its ancestors + KV history).
3. **Verification against the target**:
   - **Greedy (`temp == 0`)**: Walks the tree matching exact target `argmax` at each depth; appends 1 exact bonus token from the final matched node.
   - **Sampled (`temp > 0`)**: Performs proven **TVD = 0 multi-child max-coupling** across distinct sibling branches at each tree node — accepting each distinct child $x_j$ with exact target probability $p(x_j)$ and, on a miss, drawing from the target distribution restricted to the complement $V \setminus C$ — guaranteeing the exact same output distribution as plain target sampling.
4. **Dynamic 16-Row Joint-Frontier Batched Mini-DDTree (`B=2..8`, `allocate_joint_trees`)**: Active concurrent slots run a joint-frontier allocator across all `16` verification rows: 1 root per sequence + 1-child fairness floor + global best-first calibrated cumulative probability expansion up to 16 rows. Reclaims the previously wasted 16th row at `B=3`, donates unused rows from near-EOS or `spec_cooldown` requests to active neighbors, dynamically sizes KV pages (`16 - (b - 1)`), and skips the drafter entirely when no active request can draft. Drafting for 5 to 8 replies, `par5` in two passes: 5 replies `233 / 244 → 356 / 393 tok/s`, 6 `275 → 368` (one pass), 8 `355 / 382 → 437 / 506`; 1 to 4 and 12 to 16 unchanged.
5. **Race-free Fused 2-Launch KV & Tap Compaction**: After selecting the winning path of length `L`, `rt_swa_compact_f16_all_layers_kernel` (1 launch for all 39 SWA layers), `rt_global_compact_q4_paged_all_layers_kernel` (1 launch for all 13 Global layers), and `df_compact_taps_kernel` compact the non-contiguous tree node indices into `[pos .. pos + L)` via register staging (safe even when source and destination ranges overlap).
6. **Adaptive Cooldown & Top-16 Coverage Diagnostic (`GLIMMER_ADAPTIVE_SPEC=1`, `GLIMMER_LOG_TOP16_COVERAGE`)**: Tracks per-job rolling EMA `spec_ema_tok_per_step`; enters a 16-step cooldown (`spec_cooldown = 16`) when `spec_steps_seen >= 8` and `spec_ema_tok_per_step < 1.10`, or skips drafting when `room_gen <= 1`. Includes a zero-overhead `OnceLock`-gated diagnostic (`GLIMMER_LOG_TOP16_COVERAGE=1`) measuring how often rejected DDTree targets appear in the drafter's top-16 candidate set.
7. **SWA-Aware Suffix-Retrieval Grafting (`GLIMMER_SUFFIX_DRAFT=1`, `find_suffix_continuation` + `graft_suffix_into_tree`)**:
   - **Motivation**: DFlash 2 uses a `2,048`-token SWA window, so on `> 2,500`-token coding-agent or RAG prompts the source file/document being edited or quoted has scrolled outside DFlash 2's attention window.
   - **Zero-VRAM Retrieval**: Scans up to the last `32,768` tokens of prompt + generated history backward (most-recent tie-break) using a 4-gram anchor extended backward up to `31` tokens.
   - **SWA-Aware Gating**: Triggers at `>= 6` matching tokens when the match lies **outside** DFlash 2's `2,048`-token SWA window (`n - best_pos > 2048`), and requires `>= 12` matching tokens when inside SWA so short repetitive JSON/code boilerplate never evicts useful neural branches.
   - **Hybrid Tree Grafting (100% Target-Verified)**: Walks any prefix already present in the DDTree, protects root `0` and DFlash's primary depth-1 branch `1` (so divergence/edit points verify both paths in the same 16-row pass: `1 root + 1 top-1 + 14 grafted = 16`), evicts only lowest-score unprotected leaves, and rebuilds BFS topological order, `depths[16]`, and `masks[16]`. Delivers **`+30.9%–+35.6%`** decode speedup on 8.3K code edits (`443.5 → 580.6–601.6 tok/s`, `11.33 → 14.42–14.96 tok/step`) with **`0%` regression** on short strict JSON Schema (`360.5 tok/s`) and prose (`93.5 tok/s`).

---

## 6. Hybrid KV Cache, Paged Radix Prefix Sharing & Multi-Tier Offload (`paged_kv.rs`, `kv_cache.rs`)

### Unified Paged Global KV + Radix Table
- The 1M-token Global NoPE pool is divided into **`16,384` physical pages** of **`PAGE_SIZE = 64` tokens** (`0 GiB` extra VRAM over contiguous allocation).
- Free pages are handed out from the lowest number up, so that the highest ones can be lent to the picture encoder. When text runs out of pages, the pool first frees cached pages that nothing can continue from, then takes lent pages back (half, then all), and only then evicts text that is still usable.
- Each full 64-token page is indexed by a chained FNV-1a prefix hash (`compute_page_hashes`) with reference counting (`ref_count`) and LRU eviction when free pages run low.

### Mathematically Exact Sub-Prefix SWA Ring Reuse (`paged_kv.rs`)
Because `swa_ring = 2560` is strictly larger than `swa_window = 2048` (leaving `512` extra positions of non-overwritten ring history), each cached prefix entry explicitly tracks `earliest_valid_pos` (advanced across every prefill chunk, decode step, and **all** `n_written_kv` rows written during speculative verify — including rejected draft rows!). Any 64-token-aligned sub-prefix `p_len` can safely reuse its SWA ring **if and only if** the earliest position still intact in the ring covers the entire needed SWA window:
$$\text{earliest\_valid\_pos} \le \max\bigl(0,\; (p_{\text{len}} + 1) - 2048\bigr)$$
Furthermore, every Radix page hash chains both token IDs, 128-bit `MediaSpanIdentity` spans (covering image/video pixels, temporal previous frame, token budget, and encoder revision), and `abl_on` state so distinct media inputs or ABL modes can never alias in KV cache.

### Dual-Boundary Reasoning-Safe SWA Snapshots (`v2.14.0`)
Standard OpenAI clients drop `reasoning_content` (`to=self`) on subsequent turns, causing reply-end SWA snapshots to miss whenever reasoning + reply length pushes `earliest_valid_pos` past the next turn's prompt boundary. To eliminate cache thrashing:
- **System+Tools Boundary (`sys_snap_pos`)**: During prefill, once `prefill_pos` crosses the page-aligned boundary right after the system prompt and tool declarations (`sys_snap_pos >= 256`), the scheduler captures a pooled SWA snapshot (skipping if `has_exact_swa_snapshot` already holds it), yielding **`99.1%` cache reuse (`15.6×` faster)** on brand-new chats sharing a system prompt.
- **Prompt-End Boundary (`prompt_tokens.len()`)**: Right as prefill completes (before any reasoning tokens are generated), the scheduler captures a second pooled SWA snapshot so Turn `N+1` hits **`97.1%–97.4%` cached tokens (`2.2–2.5×` faster)** even when Turn `N`'s reasoning is dropped.
- **Bounded Pool & Orphan Pruning**: `max_swa_snapshots = 48` (`<= 7 GiB` pinned DDR4 with the drafter's rings), `prune_orphaned_swa_snapshots` drops snapshots whose radix pages were evicted, `serde_json/preserve_order` prevents tool-schema key reordering from breaking prefix hashes, and NVMe paused-job spill deletes temp files on write error.

### Hardened Sampling, Verification & Persistence (`v2.12.0`–`v2.15.0`)
- **Unified Exact Sampler, SplitMix64 RNG & Fast Guarded Decoding**:
  - Unseeded and seeded requests initialize RNG state via SplitMix64 (`init_rng_state(seed)` with `REQ_SEQ` mixing), eliminating correlated first-token draws across parallel requests.
  - Penalties (unbounded host counts), `logit_bias`, and guards always apply across the full unpermuted vocabulary *before* `top_k` / `min_p` / `top_p` truncation; `top_k == 0` evaluates the full vocabulary; the `top_p` cutoff adds the `f64` weights without any rounding (`ExactSum`), so it is exact even where 200,000 tiny weights decide between two equal leaders; ties break deterministically by smallest token ID; and DFlash tree/sequence verifiers update branch-local penalty counts immediately on each emitted token within a step.
  - **Guards and the GPU's shortlist (`dist_from_top64`, `best_legal`)**: the GPU returns each row's 64 best tokens, sorted by score and then by vocabulary ID. If `top_k` of them are legal, they are the best legal ones, and the row is decided without its complete scores. Otherwise the full row (808 KB) is fetched before anything random happens. Greedy rows need the full row only if the best token is illegal.
  - **What a guard rules out (`Limits`)**: nothing, only the end of the reply (it still owes a JSON answer or a tool call), or whatever a matcher or the message header doesn't accept. Never draw first and reject later: a forbidden token in the top k has already pushed out a legal one.
  - **Tie order with a permuted output head (`VocabOrder`)**: `GLIMMER_DRAFT_VOCAB` stores the head's rows in another order. All target ranking kernels compare vocabulary IDs, not rows, and return IDs.
- **Zero-Copy Vision Embeddings & Combined Cache Budget**: `EncodedMediaChunk.embeddings` is `Arc<Vec<f32>>` shared zero-copy across caches, streaming history, and `VisionEmbeddingMap`; `vision_cache` and `pdf_doc_cache` share one deduplicated byte budget and skip oversized entries without evicting warm entries.
- **Checksummed, Content-Fingerprinted Atomic Snapshots (`GKPB`, or `GKPC` with Q8 rings)**: Persisted `.kvpaged` files carry a fingerprint of the model dimensions/KV layout **plus** the full content of the files that were actually loaded (EXL3/GGUF weights, tokenizer, `.abl2` sidecar), `int8_ffn_prefill`, `abl_scale`, and the arithmetic (`GLIMMER_SAME_ROWS`, `GLIMMER_FP16_SUMS`, `GLIMMER_EXL3_BM32`). `v2.22.0` and earlier didn't note the arithmetic, so their caches aren't used. The drafter has a fingerprint of its own. The header and each section (tokens, global pages, sliding-window rings, drafter ring) have a checksum, verified before the GPU or the page pool sees any of it. A damaged entry is reported and skipped. If only the drafter's ring is damaged, or belongs to another drafter, the rest is still used. If a file can't be read, or was replaced or written to since it was loaded (`FileStamp`), snapshots are turned off rather than trusted. Each file becomes visible once it is complete (`fsync` + `rename`), the whole set with its first file.
- **Fast-Finish Pooled SWA Recycling (`swa_pinned_pool`, `ring_pinned_pool`)**: On completion, `finalize_active_job` flushes UTF-8/logprobs and emits `JobEvent::Finished` **before** snapshotting the SWA ring into a pooled pinned DDR4 buffer and recycling any evicted/replaced buffer back into `swa_pinned_pool`, cutting last-token-to-`Finished` SSE tail latency from `58.5 ms → 0.04 ms` (`1,463×`) and boosting `B=16` end-to-end throughput by **`+33–36%`** (`450 → 599–607 tok/s`).
- **DFlash Slot Isolation**: Newly acquired or resynced DFlash 2 drafter slots clear their ring and pass `d_min_pos` / `d_seq_min_pos` into non-causal drafter attention kernels so stale K/V from prior sessions can never be read.

### Multi-Tier Transfer Paths
1. **Live GPU-to-GPU D2D SWA Fork (`~0.11 ms`)**: If a matching prefix snapshot still resides cleanly in an idle GPU SWA slot (`live_gpu_slot`), `cudaMemcpyAsync` D2D forks it without touching PCIe.
2. **Pinned DDR4 SWA + DFlash Tap Restore (`~2.1–3.9 ms`)**: `SwaPrefixSnapshot` stores pinned DDR4 SWA (`97.5 MiB` F16) + optional DFlash tap ring (`50 MiB`), backed by a pre-allocated `swa_pinned_pool` to eliminate `~55 ms` `cudaHostAlloc` stalls on pause/resume.
3. **Priority-Lane Pause & Two-Tier Offload (`OffloadedBuf`)**: High-priority jobs (e.g. the `-fast` model name) can pause low-priority jobs into pinned DDR4 (up to `GLIMMER_PAUSED_DDR4_MAX_MB=48 GiB`); if the DDR4 budget fills, oldest paused buffers automatically spill to Tier-2 NVMe (`/slots/paused/job_<id>_*.bin`) and materialize back on resume.
4. **SIGTERM Snapshots**: With `--slot-snapshot-dir`, up to 8 entries survive a graceful restart: the fast lane's prefixes first, then one per conversation, then up to 2 more of each. Pages that an earlier file has are not written again. An entry that would not fit into the time limit at the disk's speed is skipped. Loading never evicts an entry that was loaded before. Each includes the drafter's ring. Leftovers of killed saves and of versions before 2.17 are deleted at startup.

### Prefix Cache Policy (`paged_kv.rs`)
- **What an entry is**: the sliding-window ring at one point of a conversation (`97.5 MiB`), plus the drafter's ring (`50 MiB`) if it covers the whole window. Up to 48 are kept, about 7 GiB. That memory is allocated while the server is idle, because `cudaHostAlloc` blocks the scheduler for tens of milliseconds.
- **Where entries are made**: at the end of the system prompt, of the prompt, and of the reply. For prompts with fewer than 1,024 new tokens the second is put off until the reply passes 128 tokens. A shorter reply's own entry covers both points.
- **Which entry goes first**: the one that would cost the least to read again, plus an age term (GreedyDual). By age alone, 48 one-line questions would push out an 85,000-token chat.
- **Protected prefixes**: the last 4 system prompts used on the fast lane (up to 32,768 tokens each) are evicted only when nothing else is left. This covers their pages and the last entry that can continue from them.
- **Choosing a match**: any entry whose ring still covers the needed window. Entries with the drafter's ring come first, then entries still in a GPU slot.

---

## 7. CUDA Graph Strategy (`engine.rs`)

- **3-Stream Non-Blocking Fork-Join**: Every target layer runs `Q`, `K`, and `V` projections concurrently on 3 `cudaStreamNonBlocking` streams joined via lightweight `cudaEvent` dependencies inside the graph (`91%` of `K`/`V` latency hidden behind `Q`!).
- **Single Shared `verify_paged_graphs` via GPU `d_slot`**:
  - Earlier versions captured one 52-layer verify graph per SWA slot (`16` graphs × ~25–30 MiB = `~450 MiB` VRAM creep over uptime).
  - `v2.9.0` introduced verify kernels that read the active SWA slot index from a tiny GPU device scalar (`d_slot`), collapsing all 16 slots into **1 shared graph** and reclaiming `150–450 MiB` of permanent VRAM headroom.
- **Graph Families**: Solo `M=1` decode, `M=16` linear/DDTree verify, `B=2..16` batched decode (keyed by `(b, abl_on, use_qtiled_global, record_taps, ...)` so batched decode records DFlash residual taps cleanly when `dflash_tap_slots` are active), and DFlash 2 solo/batched draft graphs.

---

## 8. Continuous Batching Scheduler, Multimodal Pipeline & Push Vision Streaming (`crates/glimmer-server`)

### Continuous Batch Scheduler (`scheduler.rs`)
- **Tick Loop**:
  1. Ingests pending `JobRequest`s and synchronous `EncodeStreamFrame` commands.
  2. Performs Radix + Sub-Prefix SWA prefix matching and priority admission (`priority > 0` for the fast lane and live vision queries).
  3. **Short-Prefill Drain**: Drains short prefills (`remaining <= ubatch`, up to `2,048` tokens/tick) so concurrent batches hit full `B=16` CUDA Graphs on Tick 1; long prefills read one chunk per tick: 512 tokens, or 256 within 10 s of fast-lane work. The scheduler queues a chunk only when the previous one is almost done, so a new request is never behind more than about one.
     - **The fast lane goes first**: while such a request is running, other prompts and replies wait, for at most 3 s at a time. It decodes alone, with all 16 rows of a step and a drafter ring reserved for it.
  4. **Decode Step**: Runs DDTree (`B=1` solo with SWA-aware suffix grafting, or `B=2..8` batched Mini-DDTree) whenever eligible — **including during concurrent `active_prefill`** (`6.3×` faster streaming during 26K cold prefill) — or `B=1..16` batched decode graph (recording and injecting DFlash residual taps via `dflash_tap_slots` so interrupted jobs resume speculation immediately with zero stale-tap penalty).
  5. **Constrained Decoding (`SamplingGuards`)**: `JsonChannelGuard` activates `JsonFsm` *only* on `to=user` (leaving `to=self` reasoning unconstrained!); `ToolCallChannelGuard` activates `ToolCallFsm` *only* on `to=<tool_name>` and enforces `tool_choice: "required"` on channel headers, after at most one note on `to=commentary`. Every request has a `ToolCallChannelGuard`, also without tools: it only lets a message header name `self`, `user`, `commentary` or a declared tool, and `GlimmerStreamParser::allow_only_tools` checks the same list again before the first delta of a call. `TokenPrefilter` settles most tokens from a 256-bit first-byte mask and per-token flags (`TOKEN_PLAIN_JSON`, `TOKEN_NO_TAG`); only the rest run through the FSMs as raw `tok.token_bytes(tok_id)`. A guard that rejects every token fails the request instead of emitting an invalid one.
  6. **Page Pressure**: Each step reserves its 16 rows of KV pages first. If none are left, a request is paused or queued instead of failing.
  7. **Streaming & Finalization**: Feeds every generated token through `job.parser.push_token_id(tok, tokenizer)` (stateful UTF-8) and `job.parser.flush_all()` at finish.

### Multimodal, Document & Security Pipeline (`vision.rs`, `scheduler.rs`, `main.rs`)
- **Non-Blocking Async CPU Ingest (`IngestConfig`, `Semaphore(4)` + `spawn_blocking`)**: Requests requiring network URL fetches, image decoding, PDF text/raster extraction (`pdftotext`/`pdftoppm` with `pdfinfo` count verification), Office text extraction (`office.rs`: in memory, `16 MiB`/entry, `32 MiB`/archive and `10,000` entries, character-level tag stripping — zero DTD/XXE/XInclude surface), video frame demuxing (`ffmpeg`) or STT offload run off the GPU scheduler thread on bounded CPU workers before handing preprocessed payloads to the GPU (`PreprocessedMedia`). Plain text of `>= 4 KB` is tokenized on 4 separate workers (`pre_tokenized`), so that it never waits for a download, while short plain-text chat and pre-encoded stream frames bypass async ingest with zero overhead. External tools run through `external.rs`, which adds a time limit, an output limit and cancellation. FFmpeg may only open local files in known media formats, never playlists. All temporary files/dirs use PID + atomic sequence + hash naming to eliminate concurrent temp-path races.
- **SSRF-Hardened Media Fetching, Auth & Security Headers**: `fetch_media_bytes` parses and resolves HTTP(S) targets before invoking `curl --max-redirs 0`, rejects userinfo (`@`) and private/loopback/link-local/metadata/CGNAT/ULA addresses, including IPv6 forms that carry an IPv4 address (mapped, NAT64, 6to4, Teredo), by default (`GLIMMER_ALLOW_PRIVATE_MEDIA_URLS=0`), pins resolved IPs with `--resolve` to prevent DNS rebinding, and manually re-validates every redirect hop (max 5). Optional constant-time Bearer `GLIMMER_API_KEY` protects `/v1/*`, `/metrics` and the details in `/health` (and serves as fallback for `/v1/stream/vision`), and Axum middleware attaches default `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `Permissions-Policy`, and `Cache-Control: no-store` headers.
- **Scheduler Liveness & Graceful Shutdown**: The scheduler thread tracks `SCHED_STATE_{IDLE,BUSY,DEAD}` and `last_activity_unix` heartbeat timestamps (`/health` returns `503` if dead or busy-stalled `> 120 s`), wraps the main loop in `catch_unwind` with fail-fast exit so container orchestrators restart immediately on fatal errors, and on SIGTERM gives running replies `6 s` to finish and the snapshot save `20 s`, within Compose's `stop_grace_period: 30s`.
- **Images**: Base64 `data:` URIs and HTTP(S) URLs, up to `image_max_tokens=4096` (~185 DPI native OCR).
- **Hybrid Digital + Scanned PDFs (`pdf_max_pages=128`, `pdf_dpi=185`)**: Runs `pdftotext` per page; dense text pages pass directly as zero-vision text tokens, while scanned/sparse/image-heavy pages rasterize via `pdftoppm` and encode via the 50L ViT. Cached at both document level (`pdf_doc_cache`) and per-page vision LRU (`2 GiB` DDR4, keyed by content hash + DPI + max_tokens).
- **Office Documents**: Native `.docx`, `.xlsx`, `.pptx` extraction with the `zip` crate (`extract_office_document_text`).
- **Video & Audio**: `ffmpeg` frame extraction with scene-change gating (`video_scene_threshold=0.25`, `video_max_frames=180`, `2×2` temporal pooling) + optional audio track transcription via OpenAI-compatible STT (`GLIMMER_STT_URL`, `GLIMMER_STT_API_KEY`).

### Real-Time Push Vision Streaming (`stream_vision.rs`, `scripts/glimmer_stream_client.py`)
- **Endpoints**:
  - `WS /v1/stream/vision?session_id=<id>` (binary frame pushes + JSON `config`, `frame`, `query` with token streaming, `clear`, `ping`).
  - Companion HTTP MCP endpoints: `GET /v1/stream/vision/sessions`, `POST /v1/stream/vision/{id}/{config,frame,query}`, `DELETE /v1/stream/vision/{id}`.
- **Modes**:
  - `watch`: Proactive JSON/tool-call event emission when change exceeds threshold + live queries.
  - `memory`: Silent rolling DDR4 frame encoding on change (0 LLM decode until queried).
  - `on_demand`: 0% GPU while pushing; buffers latest frame in RAM and encodes only when queried.
- **CPU `8×6` Tile-Grid Change Gate**: Computes both global mean-abs-diff and worst `8×6` tile diff on CPU, skipping static duplicates in **`1.6–2.2 ms` (0% GPU)** while still catching small localized changes (screen popups, porch packages).
- **Backpressure & Security**: Latest-frame-wins drop queue, optional ROI crop, optional 2-frame `temporal_pair` (`112` tokens/pair), `16 MiB` max frame guard, allow-listed `session_id` characters, optional `GLIMMER_STREAM_API_KEY` Bearer auth, an `Origin` check for browsers when no key is set (`GLIMMER_ALLOWED_ORIGINS`), a bounded outgoing queue, and at most 4 running queries per connection, cancelled when it closes.

---

## 9. Optimization History & Rejected Experiments (Do Not Re-Try)

Recording dead ends and subtle hardware findings saves contributors from re-running fruitless experiments:

| Experiment / Idea | Measured Outcome | Verdict & Root Cause |
|---|---|---|
| **`ks=1` on `FFN_GATE`/`FFN_UP` (`M=16`)** | Regressed live verify by **`+3.48 ms/step`** despite winning a 1-layer microbench! | **REJECTED.** Cold GDDR6X (~400-cycle latency) needs `>= 208–256 CTAs` (`>= 2 waves`) to hide latency (`ks=2` for `nb=156`, `ks=4` for `nb=52`, `ks=8` for `nb=32`). 1-layer L2-warm benchmarks hide this completely. |
| **Permuted Draft Vocab Shortlist (`GLIMMER_DRAFT_VOCAB=65536`)** | Cut `draft_ms` by `-0.84 ms` (`3.10 → 2.26 ms`), but dropped Rust decode `188.8 → 130.0 tok/s` (`-31%`) and 3.9K `229.4 → 194.2 tok/s`. | **DEFAULT OFF (`0`).** Muse Glimmer 1.5's 200K BPE places common Rust (`usize=113246`, `>(),\n=150003`) and French (`modernes=158127`) tokens above 65K. Kept switchable in binary if a different model/vocab is ever used. |
| **Hybrid `BM=64 + ks=2` for `M=33..64` (`GLIMMER_EXL3_BM32=2`)** | Slower than pure `BM=32` by **`+3.3 ms`** (`M=33..64`) and `+1.3 ms` on `B=16 avg_pf`. | **REJECTED (`BM32=1` locked).** `BM=32` keeps fused Hadamard-128 in smem without `ws_Z` DRAM traffic. |
| **SWA `Q8_0` KV (`GLIMMER_SWA_Q8=1`)** | Saves `~731 MiB` VRAM at `B=16`, slight quality risk on edge-case long/needle prompts. | **DEFAULT OFF (`0`).** Quality over VRAM; `22,950 MiB` already leaves `1.6 GiB` headroom in FP16. |
| **Further tuning `SWA M=16 Verify` or `Softcap+Top64`** | Already **`0.565 ms`** across 39L and **`0.039 ms`** respectively. | **AT SILICON ROOFLINE.** No meaningful wall-clock gain remains. |
| **CPU Trigram Fork Reranking (`DForkTree`, Perf #2)** | Measured `GLIMMER_LOG_TOP16_COVERAGE=1`: `62.3%` target-in-top-16 on Rust (`4.69 tok/step`, `96/154` rejects), `54.5%` on prose (`2.92 tok/step`, `138/253` rejects), `57.5%` combined (`234/407`). | **SKIPPED (DATA-BACKED).** Because DFlash 2's bilinear selector already conditions on the immediate parent and `37.7%–45.5%` of rejects are outside top-16 altogether, grandparent trigram reranking cannot realistically reach the `4.98 tok/step` break-even once lookup overhead is counted. Zero-overhead `GLIMMER_LOG_TOP16_COVERAGE=1` diagnostic retained. |
| **Unbounded register count in `rt_global_decode_q4_paged_batched_qtiled`** | Initial build compiled to `135 regs/thread` (7 over 128), capping Ada to `1 CTA/SM` (`2 waves` at `B=3..4`, regressing `B=4` verify by `+0.84 ms/step`). | **FIXED (`__launch_bounds__(256, 2)` + templated `SPLITS=32`).** Brought registers to exact `128`, `0` spills, `17,408 B` smem (`2 CTAs/SM` = 1 wave), cutting `B=4` verify by `-1.76 ms/step` (`+14.3%` at 42K). |
| **Naive `>= 6`-token suffix grafting inside DFlash 2's 2,048-tok SWA window** | Regressed short strict JSON Schema (`360.3 → 348.2 tok/s`, `9.44 → 9.08 tok/st`) when 6-token JSON boilerplate evicted useful DFlash branches even though DFlash already attended to the prompt. | **REFINED (SWA-AWARE GATING).** Require `>= 6` tokens outside DFlash's 2,048-tok SWA window (where DFlash is blind) and `>= 12` tokens inside SWA, plus protect depth-1 top-1 branch `1` → restores **`360.5 tok/s`** short JSON parity while retaining **`+31–36%`** at 8.3K (`443.5 → 580.6–601.6 tok/s`). |
| **Skipping the drafter when copied text matches strongly (`>= 24` tokens, `v2.16.0`)** | 8.5K edit `539 → 464 tok/s` (`-14%`), `13.5 → 11.1 tok/step`. | **REJECTED and removed.** The draft time saved (`~3 ms`) is worth less than the drafter's proposals at the points where the copy diverges. |
| **Suffix grafting for `B=2..4` (`v2.16.0`)** | Two and four parallel 8.5K edits: `339.3 → 340.0` and `355.9 → 356.6 tok/s`. | **REJECTED and removed.** Within noise. |
| **Further tuning `Q6_K lm_head` or `EXL3 M=16`** | `Q6_K`: **`905.0 GB/s`** (90.5% of 1,008 GB/s); `EXL3 M=16`: **`865–874 GB/s`** (91–92% practical); solo verify (`21.08 ms`) is `7.55%` above the idealized GDDR6X weight-read floor (`~19.6 ms`). | **NEAR SILICON ROOFLINE.** Future speedups must come from higher acceptance per step, batched global KV sharing, or launch/ingest overhead reduction rather than single-step weight-bandwidth micro-tweaks. |

| **Zero Entropy Speculation (`GLIMMER_ZE=1`, `v2.17.0`)** | Sampled at 0.6, 6 seeds each: code `231 → 118 tok/s` (`5.62 → 2.88 tok/step`), story `98 → 77 tok/s`. | **DEFAULT OFF.** Fewer drafts are accepted. The cause wasn't found; its weighting may flatten confident drafts into a wide, shallow tree. Measured again after `v2.18.0`, with its position fixed for constrained tokens: `215 → 110 tok/s`. The tree weights were indeed too flat (fourth root). Without that and with sharper scores it reaches `3.0–3.4 tok/step` on code, still below the normal mode with the same sharpness (`3.66`). |
| **Grammar-forced drafts ([arXiv:2611.28349](https://arxiv.org/abs/2611.28349)), checked by the model like any other draft** | Tool calls `11.67 → 11.52 tok/step`, JSON `5.88 → 5.88`. | **REJECTED and removed.** The drafter already predicts keys and punctuation. The paper's large gains come from drafters with 1.3 to 2.1 tokens per step, and from accepting forced tokens without asking the model. |
| **FP16 sums for the picture encoder** | Same speed as cuBLAS, which already reaches 157–162 of 178 TFLOPS there. | **REJECTED and removed.** Both factors come from the L2 cache, which can't deliver faster. |
| **GPU argmax for greedy batches (`GLIMMER_GREEDY_ARGMAX=1`, `v2.17.0`)** | 16 greedy replies: `765 → 768 tok/s`. | **DEFAULT OFF.** Within noise. |
| **Reading long prompts 1,024 tokens at a time** | `4%` faster than 512, but a voice reply took `6.1 s` instead of `0.5 s` while a 21K prompt was read. | **REPLACED** by `FastLane::chunk` (512, or 256 near fast-lane work). |

### Subtle Bugs Already Squashed (Regression Watchlist)
1. **Multi-token UTF-8 splitting (`v2.11.1`)**: Never call `tokenizer.decode_token(tok)` per token on streaming, `raw_full`, CLI, or FSM paths — always use `Utf8TokenDecoder` / `GlimmerStreamParser::push_token_id` / `tokenizer.token_bytes(tok)`.
2. **2-frame `temporal_pair` patchify (`v2.11.0`)**: Frame 1 must convolve with `v.patch_embd.weight.1` (not frame 0's `pairs[0].0`).
3. **Per-slot CUDA Graph VRAM creep (`v2.9.0`)**: Always keep dynamic `d_slot` indirection in `verify_paged_graphs` instead of multiplying 52-layer graph captures per SWA slot.
4. **Top-K lane overflow (`v2.10.0`)**: Never drop refill-on-exhaustion in warp top-K kernels — skewed logits can put >8 global winners on a single lane.
5. **Pack `QWEN35` pre-tokenizer fallback on `llama4` packs (`v2.13.0`)**: Some converted Muse Glimmer 1.5 `tokenizer.json` files set `"pre": "llama4"` while erroneously embedding `QWEN35`'s single-digit `\p{N}` regex, causing multi-digit strings like `TITANIUM-9944` to tokenize out-of-distribution (`9, 9, 4, 4`). `glimmer-core/src/tokenizer.rs` detects this combination and automatically switches to upstream `llama.cpp`'s `LLAMA_VOCAB_PRE_TYPE_GPT4O` (`o200k`, `\p{N}{1,3}`).
6. **Dropped reasoning wiping multi-turn SWA prefix cache (`v2.14.0`)**: Always snapshot SWA rings at both `sys_snap_pos` and `prompt_tokens.len()` (pre-reasoning) in addition to reply end, and keep `serde_json/preserve_order` enabled.
7. **Correlated parallel RNG first draws (`v2.14.0`)**: Always mix seeds through SplitMix64 (`init_rng_state`) and `REQ_SEQ` before the first xorshift draw.
8. **Stale DFlash taps after batched decode interleaving (`v2.14.0`)**: Always pass `dflash_tap_slots` into `decode_batched_paged` so batched decode records and injects DFlash residual taps.
9. **ATEM tool argument type coercion (`v2.14.0`)**: Always parse ATEM `<atem:parameter>` payloads with `ToolParamTypes` schema hints so string-typed numeric/boolean/JSON args remain strings.
10. **Chat-template control-token injection (`v2.14.0`)**: Never concatenate raw user strings with `<|...>` control tags and re-tokenize; always encode via `PromptSegment::Control` + `encode_plain`.
11. **Single-branch `anyOf` & raw escaped `enum`/`const` JSON FSM (`v2.15.0`)**: Maintain multi-branch `JsonFsm` union tracking and decoded string buffers for escaped literals.
12. **Exponential `$ref` schema expansion (`v2.15.0`)**: Always compile schemas through the memoized arena (`CompiledSchema::compile`) and return HTTP `400` on invalid/unsatisfiable schemas.
13. **Speculative rows beyond the reserved pages (`v2.16.0`)**: Reserve pages for every row a step writes, not only for the tokens it may keep (`ensure_reserved`).
14. **Control or image tokens in copied drafts (`v2.16.0`)**: Suffix drafts must stop at token IDs `>= 200,000`.
15. **Half-enforced schemas (`v2.16.0`)**: If a schema keyword can't be enforced, refuse the schema. Never ignore a known keyword.
16. **Streamed and final replies drifting apart (`v2.16.0`)**: Keep one parser. `finalize()` returns what the deltas added up to, and must not parse the text again.
17. **Required tool calls without room for a note (`v2.16.0`)**: Forbidding `to=commentary` before a required call pushed the model straight into a tool name, and it often picked an unrelated one. With one note allowed, the right tool was called in 24 of 24 cases instead of 17.
18. **Rotary phase in single precision (`v2.16.0`)**: Reduce `position × step` in double precision (`rope_angle`), or angles are off by up to 0.05 rad near 1M tokens.
19. **`__shared__` arrays accessed as `uint2`/`uint4` (`v2.16.0`)**: Declare them `__align__(16)`.
20. **Throttled health reports (`v2.16.0`)**: Always report a changed load. A lone long prefill passes the report only once, so a skipped one leaves `/health` at 0 for its whole length.
21. **Calls to tools nobody declared (`v2.19.0`)**: Without tools, the model still tries to call some: 7 of 10 home-control questions with `tool_choice: "none"` came back as calls to invented tools. Restrict message headers in every request, not only in those with tools.
22. **Rewinding does not restore overwritten rows (`v2.19.0`)**: What a ring holds depends on the furthest row ever written, not on the current token count. Use `RingSpan`.
23. **Grid sizes on `y` and `z` end at 65,535 (`v2.19.0`)**: Put tokens or patches on `x`. A failed launch only shows at the next sync.
24. **Whole numbers above 2^53 (`v2.19.0`)**: Compare schema limits and literals as integers (`compare_numbers`), never as `f64`.
25. **Rounding tiny weights (`v2.19.1`)**: Dropping them and rounding them up are both wrong at a cutoff. Add `f64` weights with `ExactSum`, and treat one that is 0 only by underflow as a tie-breaker.
26. **Attention tiles that do not fit**: `pack_batch_qtiles` used to leave out tiles beyond the limit, and their rows went without global attention. It now stops. Raise `MAX_BATCH_QTILES` together with `MAX_DFLASH_SLOTS`.
27. **Greedy replies that change between runs**: Sums that are split into more than two parts and added with `atomicAdd` depend on the order of the parts. In the drafter that changed the draft from time to time, and a different draft can tip a nearly tied token. `df_kquant_xmma_tc_kernel` rounds such parts to multiples of 1/8192, which FP32 adds exactly. One request that gave two different replies in 36 tries then gave the same one 36 times. (An earlier version of this note blamed cuBLAS, but no other stream uses its handle.)
28. **Pictures that take half a second, however small**: Copying the encoder's 3.5 GiB out of the model file took longer than computing. `keep_layer` prepares the layers once, while the server is idle.
29. **Rows of another conversation in the drafter's ring** (`glimmer-cli` only, the server keeps its own account per slot): The drafter reads only the end of a long prompt. If the conversation before ended exactly where that starts, its rows looked like the beginning of the new one, and came back into view after going back. `HybridKvCache::rewind_active` now shortens `active_taps` together with the tokens, so nothing past them is trusted. `--check-cache` compares the drafter's proposals after different conversations.
30. **Giving up the parked slot that is needed next**: Parking the active conversation could evict the one about to be restored. `make_room` never gives up that one, and does not park at all if both don't fit.
31. **Single scores that drafts move by more than some mistakes do**: After accepted drafts, scores of tokens that are never drawn (`p` around 1e-5) were up to 0.9 apart from plain decoding (3.4 on random texts). The cache differs from the second layer on by the last bit of FP16, which grows to about 1% in the later layers and moves 1–5% of the 4-bit codes by one step. In one such row, a few of these steps in a single global layer gave 0.71 of the 0.86, and the sliding-window layers alone 0.77. So `--check-drafts` proves the move itself, byte by byte, and limits the difference in the cache, instead of the limit of 0.8 for single scores after a move. Rows of drafts and chains keep that limit.
32. **Model files that load but can't work**: An EXL3 rate without a kernel (4.5 bits), or embeddings in `Q8_0`, only failed at the first request, and a picture encoder in another format gave wrong descriptions without any error. `ModelSource::open`, `DrafterShape::of`, `VisionShape::of` and `AblFile::parse` check every tensor's shape, type and place in the file before the first upload of their file. Their tests use sparse files of the real size (`test_files.rs`).
33. **A cache saved under the wrong name**: The model files are hashed after loading. A file replaced in between gave the old weights' cache the identity of the new ones, and the next start would have used it. `FileStamp` notes device, inode, size and times before a file is opened, and `hash_loaded` compares them after hashing. The same went for the arithmetic: a cache written with FP32 sums was used with FP16 sums, which moved scores by up to 0.05. `snapshot_settings` names it now, and needs a new version whenever the usual arithmetic changes.
34. **Two page pools at once**: Every `PagedKvPool` hands out the same GPU memory. A second one overwrites the entries of the first.
35. **Text over a borrowed layer**: Pages go back to text at any time between two pictures. `Home::forget_taken` marks their layers as missing before every picture, and `--check-pictures` writes text over them on purpose.

---

## 10. Evolution Timeline (`v1.0` → `v2.23.1`)

| Version | Major Milestone | Key Measurable Result |
|---|---|---|
| `v1.0–v1.1` | Initial from-scratch Rust + `sm_89` CUDA runtime, EXL3 + 1M Planar `Q4_0` Global KV + DFlash 2 + 50L ViT + DDR4 parking | `2.47 s` cold start, `772 GB/s` 1M attention, `0 GiB` ViT VRAM |
| `v2.0–v2.5` | Unified Paged Global KV + Radix prefix sharing + `B=1..16` continuous batching + Priority pause/offload (DDR4→NVMe) + Hybrid PDF/Office/STT | `B=16` `324 tok/s` e2e, `20K` exact FP16 `2,075 tok/s` |
| `v2.6.0` (Cycle 1) | Repacked direct-register K-quant TC (`Q2_K..Q6_K`), fused `BM=64` EXL3 prefill, Split-K Q-tiled SWA verify | Solo step `33.85 → 24.81 ms` (`1.36×`), TTFT `155 → 43 ms` (`3.6×`) |
| `v2.7.0` (Cycle 2) | Cold-GDDR6X `ks=2/4/8` wave tuning, 3-stream `Q\|\|K\|\|V` graphs, TC DFlash attn, paged Global verify `ldmatrix.x4.trans`, `SWIZ=16`, async CPU embd | `3.9K` step `26.25 → 25.12 ms`, `B=16` `454 tok/s`, verified `101K` NIAH |
| `v2.8.0` (Cycle 3) | 50L ViT `ldmatrix` + fused bias/GELU/residual + `/metrics` + `tool_choice: required` + `include_usage` + exact `logprobs` + system merging | Full OpenAI API parity + Prometheus observability |
| `v2.9.0` (Cycle 4) | ViT FlashAttention-2 `Q64` (`2.9×`), Q-in-reg `T32` Global prefill, 2-stage 6-CTA/SM K-quant (`905 GB/s`), TC batched SWA, single shared `d_slot` verify graph | 185 DPI OCR `1,530 → 1,192 ms`, `235K` NIAH exact, `-152 MiB` graph VRAM |
| `v2.10.0` (Cycle 5) | DFlash 2 **DDTree** (`K=4`, exact greedy & TVD=0 sampled, solo + batched Mini-DDTree), `BM=32` short prefill, exact Top-8+refill, adaptive spec, 2 GiB PDF/vision cache | Rust greedy **`+43.1%`** (`187.6 tok/s`), 101K decode **`+64.2%`** (`269.2 tok/s`), short prefill **`-39.1%`** (`28.4 ms`) |
| `v2.11.0` | **Push Vision Streaming** (`WS /v1/stream/vision` + HTTP MCP API), CPU `8×6` tile-diff (`1.6 ms`), `temporal_pair`, **Sub-Prefix SWA Ring Reuse** | Live WS query prefill `429 → 54 ms` (`86 ms` total latency), 4p PDF `3.48 → 2.08 s` |
| `v2.11.1` | Flat O(1) `token_bytes` + stateful `Utf8TokenDecoder` across streaming, `finalize()`, JSON/ATEM FSMs, logprobs, and CLI | Zero `U+FFFD` on multi-token checkboxes & 4-byte emoji (`17/17` unit tests + live 5/5 pass) |
| `v2.12.0` | Phase 1 Correctness & Safety Hardening: unified exact sampler/verifier (intra-step penalties, guards-before-top-k, `top_k=0`, tie-breaking), `earliest_valid_pos` SWA invariant, 128-bit `MediaSpanIdentity`, zero-copy `Arc` vision embeddings, homogeneous ABL batching, DFlash `d_min_pos` slot isolation, nullable/union/`$ref` JSON Schema FSM, byte-aligned multi-token logprobs, non-panicking ROI + `clear_gen`, `GKP3`/`GKP4` fingerprinted atomic snapshots, exact prefill default ON | Full workspace unit test suite (including all 11 regression probes) green + zero precision or VRAM regression |
| `v2.13.0` | Phase 2 Ranked Performance Upgrades & Tokenizer Fix: Shared Q-tiled Split-K Global Q4 batched attention (`128 regs`, `0 spill`, 1 wave), dynamic 16-row joint-frontier batched DDTree + cooldown donation, 2-launch fused all-layer KV compaction, coalesced plane-major page offload (`GKP5`/`GKP6`), fast-finish pooled SWA recycling (`swa_pinned_pool` cap 16), non-blocking async CPU multimodal ingest workers (`Semaphore(4)`), `GLIMMER_LOG_TOP16_COVERAGE` Perf #2 diagnostic, and `LLAMA_VOCAB_PRE_TYPE_GPT4O` (`o200k`) pre-tokenizer recovery for `llama4` packs | `B=16` **`+33–36%`** (`599–607 tok/s`), 42K `B=4` **`+14.3%`** (`215.4 tok/s`), 100.6K `B=4` **`368.6 tok/s`** agg dec, asym `B=3` **`+7.5–9.0%`** (`305 tok/s`), SSE finish tail **`1,463×`** (`58.5 → 0.04 ms`), concurrent image-fetch max ITL **`3.87×`** (`2,045 → 529 ms`), idle VRAM `22,946 MiB` (`35/35` unit tests) |
| `v2.14.0` | Audit Release 1 (Correctness & Speed): Reasoning-safe system+tools & prompt-end pooled SWA snapshots (`max_swa_snapshots=48`, orphan pruning), SplitMix64 RNG + `REQ_SEQ` mixing, batched DFlash tap recording + concurrent prefill speculation, schema-aware ATEM param parsing + `preserve_order`, scheduler heartbeat `/health` `503` + panic exit, segment-based injection-proof chat encoder, atomic temp dirs + `pdfinfo` validation, `glimmer-kv-fp-v2` weight+tokenizer+ABL fingerprint, pinned `host_logits_m16` + lazy per-step tool-guard check + off-thread video/prompt ingest, exact fast-lane model match, OpenAI error JSON & SSE `role` | 15K reasoning chat Turn 2/3 **`0% → 97.4%` cached (`2.2–2.5×` faster)**, NewChat same sys **`0% → 99.1%` (`13–15.6×` faster)**, `with_tools` **`+10%`** (0 penalty), stream during 26K cold prefill **`6.3×`** (`~2.1 → 13.2–18.7 tok/s`), parallel `temp=0.8` diversity `1 → 5` unique, exact string tool arg types (`39/39` unit tests) |
| `v2.15.0` | Audit Release 2 (Schema Engine Overhaul, Security Hardening & Research 6.2): Multi-branch `anyOf`/`oneOf` + escaped-string `enum`/`const` JSON FSM, memoized `$ref` DAG arena compiler (`MAX_SCHEMA_NODES=2048`) with off-thread HTTP 400 validation, O(1) first-byte FSM prefilter, SWA-aware Suffix-Retrieval Grafting (`>= 6` tok outside DFlash 2K SWA, `>= 12` tok inside, depth-1 branch protection), SSRF-pinned media fetch, bounded ZIP extraction (`16/32 MiB`), optional constant-time `GLIMMER_API_KEY`, default security headers, bounded SIGTERM shutdown (`30s` grace) | 8.3K long-context code-edit **`+31–36%`** (`443.5 → 580.6–601.6 tok/s`, `11.33 → 14.42–14.96 tok/st`), strict JSON Schema **`360.5 tok/s`** (`0%` regression), recursive 4-way `$ref` AST in `214 ms`, impossible/oversized schemas HTTP `400` in `<5 ms`, SSRF blocked HTTP `400`, idle VRAM **`22,946 MiB`** (`46/46` unit tests) |
| `v2.16.0` | Audit Release 3: exact-or-refused JSON Schema compiler and rewritten matcher, single reply parser, page reservation for all speculative rows, pause instead of fail when pages run out, one-pass page eviction, chunked prewarm, full-content snapshot fingerprint, in-process Office extraction, limits on every external tool, `Origin` check and cancellation for vision streams, bounded shutdown, double-precision rotary phase, heap BPE tokenizer, non-root container, `Cargo.lock` and CI | Verified on an RTX 4090: 14 functional checks, page pressure, restart during a reply, weight swap, and two needles in 97.7K tokens. Speed equal to `v2.15.0` within 2%; plain decoding **`+4–5%`** (`46.6 → 48.9 tok/s`) from replaying a graph |
| `v2.17.0` | Constrained output checked on every visible channel, exact integer bounds, complete snapshot generations, page-by-page PDFs, opt-in speed experiments. |
| `v2.18.0` | Fast-lane latency and cache policy: other work waits for the fast lane (at most 3 s at a time), 512-token prompt chunks, a drafter ring of its own, protected prefixes, eviction by re-reading cost, drafter state in every kind of cache entry and in saved ones, cache memory allocated while idle. Fixes: text prompts waiting behind downloads, cut-off tool calls that looked complete, JSON replies ending before they began, leftover cache files. Voice-style reply while a 21K prompt is read: **`6.1 s → 0.50 s`**. |
| `v2.19.0` | Audit fixes: only declared tools can be called, forbidden tokens leave the distribution before top-k, weights are counted in whole steps at the `top_p` cutoff, so that a long tail keeps its share with `top_k: 0`, exact integer literals in schemas, `finish_reason` for vision streams, `length` for every reply that was cut off, no success without a required call, `tool_choice: "none"` in vision streams, `parallel_tool_calls: false`, logprobs that match the visible text, checked shapes for model and drafter, checksummed caches, ring bookkeeping for the CLI's slots, 65,536-patch pictures, a cache that is saved file by file, questions that overtake waiting pictures and pause ordinary replies when pages run out, API keys checked before the body is read. Constrained rows are decided from the GPU's Top-64 where that is enough. |
| `v2.19.1` | Corrections to `v2.19.0`: the `top_p` cutoff no longer rounds very light tokens up, ordinary pictures get a turn every 3 s even if fast-lane pictures keep coming, requests that wait for their pictures count as queued, seeds beyond 64 bits are refused, temperatures below 0.00001 are used as they are. |
| `v2.20.0` | Drafting for 5 to 8 replies at once, before only up to 4: about 57% more tokens per second with 5, 34% with 6 and 28% with 8, for about 200 MB more VRAM. `--check-drafts` has a limit for every single row and for a best token that changes, and `--paged-parity` runs every case. |
| `v2.20.1` | Fixes: photos above about 24 megapixels were refused in `v2.20.0`, because the check for free memory counted their pixels twice and at the wrong moment. Password-protected and damaged Office files are refused, spreadsheets with prefixed tags are read, number limits in a schema never lead into a dead end, a damaged `radix.current` no longer stops the cache from being saved, a cancelled request stops its PDF and audio tools, and the job that resumes next is the last to leave the GPU. `--paged-parity` lists every reply that differs. |
| `v2.20.2` | Photos up to 200 megapixels. Vision streams with tools think briefly by default, because without reasoning the model only claims to have used a tool. Malformed schemas and model files are refused, `2` and `2.0` are the same number, schemas with hundreds of alternatives are checked faster, a long prompt gives way to paused jobs, and the saved cache follows a changed `GLIMMER_UID`. `--check-kernels` covers the in-place, ABL and drafter kernels. |
| `v2.21.0` | Long prompts are read 37% faster (`2,118 → 2,900 tok/s` at 16K) by adding 32 products at a time in FP16. Sampled replies are 11–14% faster. The picture encoder stays ready in 3.5 GiB of pinned RAM if there is plenty: `565 → 195 ms` for 640x480. The same greedy request gives the same reply. Schema limits are compared digit by digit, malformed keywords are refused wherever they are, and the entrypoint changes the owner of the server's own files only. `--check-prefill` measures how a way of reading prompts changes the predictions. |
| `v2.21.1` | Fixes for `glimmer-cli`: the drafter no longer reads rows of the conversation before, and parking keeps the slot needed next. Strict schemas are checked everywhere before anything is combined. `docker-compose.yml` no longer turns off the sharper draft trees of `v2.21.0`. New: `--check-cache`, and `--check-drafts` compares moved drafts byte by byte. |
| `v2.22.0` | Sampled tool calls and JSON are faster, with the same replies: voice commands at 0.7 `346 → 431 tok/s`, a long tool call `252 → 274`, JSON without a `top_k` limit `119 → 162`. Every model file is checked completely before it is loaded, the picture encoder and the `.abl2` file included. A saved cache belongs to exactly the files that were loaded. Fixes: overlapping number ranges in `oneOf`, overlapping stop sequences. New: `--check-snapshots`, and checks at the largest picture size and with tied scores. All findings of the December audit are closed. |
| `v2.23.1` | (`v2.23.0` has the same engine, but no image: two of its tests needed a GPU.) Replies are written 5% faster, because weights leave the L2 cache first: `183 → 194 tok/s` for one, `448 → 468` for four. The picture encoder stays on the GPU in free pages of the text cache: a 128x128 picture takes `23 ms` instead of `165`, 640x480 `76` instead of `169`. Saved caches note how they were computed, so those of earlier versions are not used and the first start reads its prompts again. `GLIMMER_EXL3_BM32` takes 0 to 3 only. Fixes: every token ID of a tool call's header is found, and equal scores are ranked by ID. New: `--check-pictures`, controls in `--paged-parity` and `--check-drafts`, and `GLIMMER_SAME_ROWS` (off). |

---

## 11. Next Steps

Since single-step RTX 4090 weight-read kernels are near physical GDDR6X peak (`7.55%` above idealized floor), highest-leverage future work is architectural/algorithmic (see [OPTIMIZATION_AND_LITERATURE.md](OPTIMIZATION_AND_LITERATURE.md) for paper evaluations and priority criteria):

1. **The same reply every time**: A greedy reply can depend on how its prompt was cut into pieces, on what is written at the same time, and on drafts. In `--paged-parity`, 116 of 519 greedy replies differ from plain decoding (`v2.22.0` and later, three sets of prompts), and 50 of 173 sampled ones at temperature 0.6 (one set). Up to the token that differs, the 8 best scores of the greedy ones are 0.02 to 0.19 apart on average, and one of the two replies chose between two tokens at most 0.20 apart, half of the time at most 0.03. What the controls show, which is which reply they repeat and not proof of the only cause:
   - Restoring a beginning from the cache is exact. In all 632 comparisons, with and without the setting below, reading it in the same pieces gave the same cache byte by byte, the same reply, and scores with the same 64-bit hashes. 492 of them are for replies that differ.
   - **Pieces of a prompt.** 1, 2–16, 17–96, 97–256 and more rows go through different kernels. With 9 or 16 replies nothing is drafted, and all 29 replies that differ are repeated by plain decoding that reads the prompt in the same pieces. For 16 replies and 513 tokens these are 512 + 1 tokens against 448 + 65. Above 96 rows the only difference comes from cuBLAS, which chooses its algorithm by the number of rows. 42 small matrices and two large ones go through it, the first in layer 1. That is also why the cache used to part from the second layer on.
   - **Drafts** go through attention kernels that split their sums differently from those of plain decoding. With up to 8 replies, one reply that goes through the same kernels with as many rows, but without any drafts, repeats 67 of 87 replies, and plain decoding in 12. In 8 it gives a third reply. Most of the other 20 seem to come from trees, where rejected drafts can stand in front of an accepted one and move keys to another place in the sums. This control writes one token at a time and doesn't repeat that. With chains instead of trees (`GLIMMER_DFLASH_TREE=0`), which have nothing rejected in front, it repeats 25 of 25 greedy and 32 of 33 sampled replies, against 21 of 28 and 31 of 35 with trees and the same prompts. That fits, but no control moves only the keys, so it isn't proven. For 16 of the 116, none of the controls gives the reply.
   - `GLIMMER_SAME_ROWS=1` replaces cuBLAS by a kernel whose rows don't depend on each other, and splits the sliding window the same way for any number of rows. Pieces of 256, 320, 448 and 512 tokens then agree in all 832 steps of the model. It costs 1% when reading and 0.5% when writing. 93 instead of 116 greedy replies differ (34 → 20, 23 → 18 and 59 → 55), but **59 instead of 50 sampled ones**, and 36 greedy and 31 sampled replies differ that didn't before. Off by default for that reason.
   - The setting doesn't cover pieces below 97 rows, so a cached prompt can still get another reply than a new one. An example has 1,463 tokens: new, it is read as 1,024 + 439. With 1,408 of them in the cache, the last 55 go through the kernels for 17 to 96 rows, and two tokens at -0.692 and -0.735 change places. It happens without drafts too. To go further, these pieces would need the kernels of the long ones, and short prompts would be slower.
2. **Long-Context & Batched Speculation Studies (`Opt 5.6`, `Research 6.1`, `6.3`, `6.4`)**:
   - **32-row small-batch A/B (`Opt 5.6` / BASTION `6.4`)**: Benchmark `M=32` verify (`~28.4 ms` vs `~21 ms` for `M=16`) on identical `B=2..3` prompts to verify whether `>30%` extra accepted tokens clear the latency cost.
   - **SAW-INT4 Global KV Rotation (`Research 6.3`)**: Measure `100K+` recall with and without Hadamard-128 rotation on the 13 NoPE Global Q4_0 layers (zero VRAM cost, reusing existing Hadamard-128 kernels).
   - **Host-RAM Continuous SWA Streaming (`Research 6.1` extension)**: Stream SWA K/V continuously to host RAM (`~3.7 GiB / 100K tok`) if arbitrary mid-turn 64-token resume points or tail-first page eviction become valuable under saturated 1M pools.
3. **Kernel Work That Needs a GPU to Tune**: penalties and bias on the GPU before top-k, split short prefills on long chats, all four warps in the batched drafter, batched graphs beyond 131,072 tokens, merged ViT steps, and fused normalization in the weight kernels.
4. **Continuous Audio + Vision Multimodal Streaming & Hardware Portability**:
   - Extend `/v1/stream/vision` with optional VAD-gated PCM/Opus audio chunks; parameterize `sm_89` vs `sm_120` (Blackwell) PTX targets in `build.rs` and `roofline.rs` to support newer cards.
