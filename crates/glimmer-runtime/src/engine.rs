mod decision_check;
pub use decision_check::{check_cutoffs, describe_row, Apart, CacheCopy, CacheRows, CheckedDecision, Decision, Expected, FedRow, Trace};

use crate::abl::AblSwitch;
use crate::zero_entropy::Race;
use crate::dflash::{
    find_suffix_continuation, graft_suffix_into_tree, suffix_draft_enabled, DFlash2Drafter,
    DraftTree,
};
use crate::kv_cache::{drafter_needs, HybridKvCache, LayerKv, SlotPlan, SwaLayerKv, SwaStorage};
use crate::paged_kv::MediaSpanIdentity;
use crate::vision::{
    compute_media_identity, hash_bytes_128, DecodedImage, EncodedMediaChunk, ExtractedVideoFrames,
    GlimmerVisionEncoder, MediaControl, PdfPageContent, PdfPageRaw,
};
use crate::weights::{hash_loaded, LayerWeights, LinearWeight, ModelWeights, VisionEmbeddingMap};
use anyhow::{bail, ensure, Context, Result};
use glimmer_core::digest::hash_bytes;
use glimmer_core::json_fsm::JsonFsm;
use glimmer_core::json_schema::CompiledSchema;
use glimmer_core::tokenizer::{
    Channel, GlimmerTokenizer, EOM_ID, EOS_ID, EOT_ID, IMAGE_PATCH_ID, MESSAGE_ID, START_ID,
    TOKEN_NO_TAG, TOKEN_PLAIN_JSON, VIDEO_PATCH_ID,
};
use glimmer_core::tool_fsm::{ToolCallFsm, ToolParamSchema};
use glimmer_cuda::runtime::{
    rt_abl_gate_dot, rt_batch_softcap_argmax, rt_batch_softcap_top64,
    rt_batch_top64, rt_exl3_linear, rt_exl3_linear_epilogue, rt_exl3_linear_fused,
    rt_exl3_linear_ks_off, rt_f16_linear, rt_f16_linear_rows, rt_global_attn_q4, rt_global_compact_q4_paged_all_layers,
    rt_global_decode_q4_paged_batched, rt_global_decode_q4_paged_batched_qtiled,
    rt_global_prefill_q4_paged, rt_global_verify_q4_paged, rt_global_verify_q4_paged_tree, rt_logit_softcap_argmax,
    rt_postnorm_abl_res_add, rt_postnorm_res_add, rt_q6k_gemm_m16, rt_q6k_linear,
    rt_arithmetic, rt_qk_norm_rope, rt_same_rows, rt_qk_norm_rope_batched, rt_qk_norm_rope_tree, rt_rmsnorm, rt_sigmoid_mul,
    rt_swa_attn_q8_slot, rt_swa_attn_slot, rt_swa_attn_tree,
    rt_swa_compact_f16_all_layers, rt_swa_decode_batched, rt_swa_decode_batched_q8,
    rt_swa_decode_batched_tree, rt_swiglu, CublasHandle, CudaEvent, CudaGraphExec, CudaStream,
    GpuBuf, PinnedHostBuf,
};
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct VisionCacheKey {
    content_hash: u128,
    is_video: bool,
    param0: u32,
    param1: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct PdfDocCacheKey {
    pdf_hash: u128,
    max_pages: u32,
    dpi: u32,
    max_toks: u32,
}

#[derive(Debug, Clone)]
pub struct EngineOptions {
    pub max_ctx: usize,
    pub ubatch: usize,
    /// Use EXL3 -> INT8 cuBLAS (660 TOPS) on wide FFN matrices during prefill (3,900+ tok/s!).
    pub int8_ffn_prefill: bool,
    /// Capture & replay full 52-layer CUDA Graphs for M=1 decode!
    pub use_cuda_graphs: bool,
    /// Enable DFlash 2 block speculative decoding when a DFlash GGUF is present in model_dir.
    pub use_dflash: bool,
    /// Enable DFlash 2 DDTree 16-row tree verification (`v2.10.0`, default true; switchable via GLIMMER_DFLASH_TREE).
    pub dflash_tree: bool,
    /// Max children per parent node in DDTree (`1` = linear control, default `4`; GLIMMER_DFLASH_TREE_BRANCH).
    pub dflash_tree_branch: usize,
    /// Zero-VRAM permuted draft vocab shortlist size (`0` = full 202048; e.g. `65536`; GLIMMER_DRAFT_VOCAB).
    pub draft_vocab: usize,
    /// DDR4 host RAM budget in MiB for per-page/image/video vision LRU cache (default 2048 = 2 GiB, 0 MiB VRAM).
    pub vision_cache_mb: usize,
    /// Cumulative selector confidence cutoff (0.1 for early stop; 0.0 disables early stop).
    pub dflash_min_p: f32,
    /// Maximum merged vision tokens per still image (up to 4096 = ~1792x1792 / ~185 DPI OCR).
    pub image_max_tokens: usize,
    /// Idle TTL for parked DDR4 KV slots in seconds (0 = never expire; default 7200 = 2 hours).
    pub slot_idle_ttl_secs: u64,
    /// Enable `.abl2` uncensor switch sidecar when present in model_dir (default true).
    pub use_abl: bool,
    /// Multiplier for `.abl2` projection strength (default 1.0).
    pub abl_scale: f32,
    /// Maximum concurrent continuous-batching active SWA slots in VRAM (1..=16; server defaults to 16).
    pub max_batch: usize,
    /// Quantize SWA KV ring buffers to Q8_0 (51.8 MiB/slot vs 97.5 MiB/slot F16 -> saves 731 MiB at B=16!).
    pub swa_q8: bool,
}

impl Default for EngineOptions {
    fn default() -> Self {
        Self {
            max_ctx: 1_048_576,
            ubatch: 512,
            int8_ffn_prefill: false,
            use_cuda_graphs: true,
            use_dflash: true,
            dflash_tree: true,
            dflash_tree_branch: 4,
            draft_vocab: 0,
            vision_cache_mb: 2048,
            dflash_min_p: 0.0,
            image_max_tokens: 4096,
            slot_idle_ttl_secs: 7200,
            use_abl: true,
            abl_scale: 1.0,
            max_batch: 1,
            swa_q8: false,
        }
    }
}

/// Single alternative candidate in OpenAI `top_logprobs`.
#[derive(Debug, Clone, serde::Serialize)]
pub struct TopLogprobItem {
    pub token: String,
    pub logprob: f32,
    pub bytes: Vec<u8>,
}

/// Exact full-vocab log-probability entry for one emitted token (OpenAI `logprobs.content[]`).
#[derive(Debug, Clone, serde::Serialize)]
pub struct TokenLogprob {
    pub token: String,
    pub logprob: f32,
    pub bytes: Vec<u8>,
    pub top_logprobs: Vec<TopLogprobItem>,
}

/// Outcome of a single Unified Paged DFlash 2 step (`dflash_step_paged`).
#[derive(Debug, Clone)]
pub struct DFlashStepOutcome {
    pub emitted_tokens: Vec<u32>,
    pub emitted_logprobs: Vec<Option<TokenLogprob>>,
    pub n_committed_kv: usize,
    /// Total physical KV positions written to the SWA ring during verification (including rejected draft rows).
    pub n_written_kv: usize,
    pub drafted: usize,
    pub accepted: usize,
    pub draft_ms: f64,
    pub verify_ms: f64,
    pub pass: Pass,
}

/// The kernels that checked the drafts of a reply, and for how many rows. Both decide how sums are rounded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pass {
    /// The kernels for a single reply, not those for several.
    pub solo: bool,
    pub tree: bool,
    /// Whether a recorded CUDA graph really ran.
    pub graph: bool,
    /// Rows of this reply.
    pub own: usize,
    /// All rows, with those of other replies and with padding.
    pub launched: usize,
}

/// Several replies in one pass: the first row of each, the length of a block table on the GPU, and what ran.
struct Packed {
    first: Vec<usize>,
    rows: usize,
    table_len: usize,
    launched: usize,
    graph: bool,
}

impl Packed {
    fn pass(&self, tree: bool, own: usize) -> Pass {
        Pass { solo: false, tree, graph: self.graph, own, launched: self.launched }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SampleParams {
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub top_k: usize,
    pub max_tokens: usize,
    pub seed: u64,
    /// Absolute index of the next output, or None for the standard sampler.
    pub ze_position: Option<usize>,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub repetition_penalty: f32,
    /// Enable hard JSON syntax FSM logit masking on the `to=user` output channel!
    pub json_constrained: bool,
    pub json_require_object: bool,
    /// True if prompt ended with `<|start|>assistant to=user<|message|>` (effort=off).
    pub started_in_user: bool,
    /// Compute exact full-vocab log-probabilities (and optional `top_logprobs`) for emitted tokens.
    pub want_logprobs: bool,
    pub top_logprobs: usize,
}

impl SampleParams {
    /// The parameters for the output that comes `emitted` tokens after the one these are for.
    pub fn after(&self, emitted: usize) -> Self {
        Self { ze_position: self.ze_position.map(|first| first + emitted), ..*self }
    }

    fn race(&self) -> Option<Race> {
        if self.temperature <= 0.0 { return None; }
        Some(Race { seed: self.seed, position: self.ze_position? })
    }

    fn draw(&self, dist: &[(u32, f32)], rng: &mut u64) -> u32 {
        match self.race() {
            Some(race) => race.draw(0, dist),
            None => sample_from_dist(dist, rng),
        }
    }

    #[inline]
    pub fn has_penalties(&self) -> bool {
        self.presence_penalty.abs() > 1e-6
            || self.frequency_penalty.abs() > 1e-6
            || (self.repetition_penalty - 1.0).abs() > 1e-5
    }
}

impl Default for SampleParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 0.9,
            min_p: 0.0,
            top_k: 20,
            max_tokens: 256,
            seed: 42,
            ze_position: None,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
            json_constrained: false,
            json_require_object: false,
            started_in_user: false,
            want_logprobs: false,
            top_logprobs: 0,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct GenerationStats {
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub generated_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub park_ms: f64,
    pub restore_ms: f64,
    pub dflash_steps: usize,
    pub dflash_drafted: usize,
    pub dflash_accepted: usize,
    pub dflash_verified: usize,
    pub dflash_draft_ms: f64,
    pub dflash_verify_ms: f64,
    pub dflash_depth_accepts: [u64; 16],
    pub abl_triggered: bool,
    pub abl_gate_score: Option<f32>,
}

impl GenerationStats {
    pub fn prefill_tok_s(&self) -> f64 {
        let new_toks = self.prompt_tokens.saturating_sub(self.cached_tokens);
        if self.prefill_ms > 0.0 {
            new_toks as f64 / (self.prefill_ms * 1e-3)
        } else {
            0.0
        }
    }
    pub fn decode_tok_s(&self) -> f64 {
        if self.decode_ms > 0.0 && self.generated_tokens > 0 {
            self.generated_tokens as f64 / (self.decode_ms * 1e-3)
        } else {
            0.0
        }
    }
    /// Average committed tokens per verify step (accepted drafts + 1 bonus token).
    pub fn dflash_tokens_per_step(&self) -> f64 {
        if self.dflash_steps > 0 {
            (self.dflash_verified + self.dflash_steps) as f64 / self.dflash_steps as f64
        } else {
            0.0
        }
    }
    /// Acceptance rate over offered draft tokens (0.0..1.0).
    pub fn dflash_accept_rate(&self) -> f64 {
        if self.dflash_drafted > 0 {
            self.dflash_accepted as f64 / self.dflash_drafted as f64
        } else {
            0.0
        }
    }
}

/// Reusable pre-allocated GPU activation & linear scratch workspace (ZERO allocations per step!).
struct Workspace {
    x_in: GpuBuf,      // [ubatch, d_model] f32
    x_res: GpuBuf,     // [ubatch, d_model] f32 (main residual stream)
    x_norm: GpuBuf,    // [ubatch, d_model] f32
    q: GpuBuf,         // [ubatch, 4096] f32
    k: GpuBuf,         // [ubatch, 256] f32
    v: GpuBuf,         // [ubatch, 256] f32
    attn_out: GpuBuf,  // [ubatch, 4096] f32
    branch: GpuBuf,    // [ubatch, d_model] f32
    ffn_gate: GpuBuf,  // [ubatch, d_ff] f32
    last_hid: GpuBuf,  // [1, d_model] f32
    logits: GpuBuf,    // [vocab_size] f32
    verify_hids: GpuBuf,  // [16, d_model] f32 (DFlash 2 batched verify final norm)
    logits_m16: GpuBuf,   // [16, vocab_size] f32 (shared by DFlash 2 draft top-16 & verify!)

    // Linear kernel scratch (shared across EXL3, Q6_K, FP16)
    ws_xr: GpuBuf,     // [ubatch, d_ff] fp16
    ws_z: GpuBuf,      // [ubatch, d_ff] f32
    ws_xr_tmp: GpuBuf, // [ubatch, d_ff] f32
    ws_xi8: GpuBuf,    // [ubatch, d_ff] i8
    ws_wtmp: GpuBuf,   // [d_ff, d_model] fp16 (253.5 MiB — covers FP16 & INT8 dequant!)
    ws_sx: GpuBuf,     // [ubatch] f32
    ws_ci32: GpuBuf,   // [ubatch, d_ff] i32

    // Global FlashDecode Split-K scratch (supports up to 128 * 4 = 512 partials!)
    part_o: GpuBuf,    // [32, 512, 128] f32 (8 MiB)
    part_m: GpuBuf,    // [32, 512] f32
    part_l: GpuBuf,    // [32, 512] f32

    // CUDA Graph dynamic parameters + GPU Batched Top-64 sampling scratch (~136 KB total!)
    d_pos: GpuBuf,        // 1 x i32
    d_argmax: GpuBuf,     // 1 x u32
    d_argmax_m16: GpuBuf, // 16 x u32
    d_top64_ids: GpuBuf,  // 16 x 64 x u32 (4 KB)
    d_top64_vals: GpuBuf, // 16 x 64 x f32 (4 KB)
    ws_top64_tmp: GpuBuf, // 16 x 16 x 64 x 8B (128 KB)
    d_batch_slots: GpuBuf,     // 16 x i32 for continuous batching active SWA slots
    d_batch_pos: GpuBuf,       // 16 x i32 for continuous batching per-seq positions
    graph_stride: usize,
    d_batch_bt: GpuBuf,        // 16 x (max_ctx / 64) x i32 (1 MiB) for paged Global KV block tables
    // v2.10.0 DDTree tiny metadata buffers (320 bytes total!)
    d_tree_depths: GpuBuf,     // 16 x i32
    d_tree_masks: GpuBuf,      // 16 x u32
    d_tree_path: GpuBuf,       // 16 x i32
    d_batch_rope_pos: GpuBuf,  // 16 x i32
    d_batch_tree_base: GpuBuf, // 16 x i32
    // v2.13.0 (Perf #3): Shared Q-tile descriptors for batched mini-tree Global Q4 attention (48 B total!)
    d_tile_row_start: GpuBuf,  // MAX_BATCH_QTILES x i32
    d_tile_row_count: GpuBuf,  // MAX_BATCH_QTILES x i32
}

impl Workspace {
    fn new(
        ubatch: usize,
        d_model: usize,
        d_ff: usize,
        vocab_size: usize,
        max_ctx: usize,
        int8_ffn_prefill: bool,
    ) -> Result<Self> {
        let max_k = d_ff.max(d_model);
        let max_pages = (max_ctx / crate::paged_kv::PAGE_SIZE).max(BATCH_GRAPH_BT_STRIDE);
        let ws_xr_bytes = (ubatch * max_k * 2).max(768 * 1024);
        let ws_z_bytes = (ubatch * max_k * 4).max(12 * 1024 * 1024);
        // When `exact_prefill` is active (default), skip allocating unused INT8-only
        // scratch (ws_xr_tmp 40 MiB + ws_xi8 10 MiB + ws_ci32 40 MiB = ~90 MiB reclaimed for VRAM headroom!).
        let i8_f32_bytes = if int8_ffn_prefill { ubatch * max_k * 4 } else { 4 };
        let i8_u8_bytes = if int8_ffn_prefill { ubatch * max_k } else { 4 };
        let i8_sx_bytes = if int8_ffn_prefill { ubatch * 4 } else { 4 };
        Ok(Self {
            x_in: GpuBuf::alloc(ubatch * d_model * 4)?,
            x_res: GpuBuf::alloc(ubatch * d_model * 4)?,
            x_norm: GpuBuf::alloc(ubatch * d_model * 4)?,
            q: GpuBuf::alloc(ubatch * 4096 * 4)?,
            k: GpuBuf::alloc(ubatch * 256 * 4)?,
            v: GpuBuf::alloc(ubatch * 256 * 4)?,
            attn_out: GpuBuf::alloc(ubatch * 4096 * 4)?,
            branch: GpuBuf::alloc(ubatch * d_model * 4)?,
            ffn_gate: GpuBuf::alloc(ubatch * d_ff * 4)?,
            last_hid: GpuBuf::alloc(d_model * 4)?,
            logits: GpuBuf::alloc(vocab_size * 4)?,
            verify_hids: GpuBuf::alloc(16 * d_model * 4)?,
            logits_m16: GpuBuf::alloc(16 * vocab_size * 4)?,

            ws_xr: GpuBuf::alloc(ws_xr_bytes)?,
            ws_z: GpuBuf::alloc(ws_z_bytes)?,
            ws_xr_tmp: GpuBuf::alloc(i8_f32_bytes)?,
            ws_xi8: GpuBuf::alloc(i8_u8_bytes)?,
            ws_wtmp: GpuBuf::alloc(d_ff * d_model * 2)?,
            ws_sx: GpuBuf::alloc(i8_sx_bytes)?,
            ws_ci32: GpuBuf::alloc(i8_f32_bytes)?,

            part_o: GpuBuf::alloc(32 * 512 * 128 * 4)?,
            part_m: GpuBuf::alloc(32 * 512 * 4)?,
            part_l: GpuBuf::alloc(32 * 512 * 4)?,

            d_pos: GpuBuf::alloc(4)?,
            d_argmax: GpuBuf::alloc(4)?,
            d_argmax_m16: GpuBuf::alloc(16 * 4)?,
            d_top64_ids: GpuBuf::alloc(16 * 64 * 4)?,
            d_top64_vals: GpuBuf::alloc(16 * 64 * 4)?,
            ws_top64_tmp: GpuBuf::alloc(16 * 16 * 64 * 8)?,
            d_batch_slots: GpuBuf::alloc(16 * 4)?,
            d_batch_pos: GpuBuf::alloc(16 * 4)?,
            graph_stride: if feature("GLIMMER_LONG_GRAPHS") { max_pages } else { BATCH_GRAPH_BT_STRIDE },
            d_batch_bt: GpuBuf::alloc(16 * max_pages * 4)?,
            d_tree_depths: GpuBuf::alloc(16 * 4)?,
            d_tree_masks: GpuBuf::alloc(16 * 4)?,
            d_tree_path: GpuBuf::alloc(16 * 4)?,
            d_batch_rope_pos: GpuBuf::alloc(16 * 4)?,
            d_batch_tree_base: GpuBuf::alloc(16 * 4)?,
            d_tile_row_start: GpuBuf::alloc(MAX_BATCH_QTILES * 4)?,
            d_tile_row_count: GpuBuf::alloc(MAX_BATCH_QTILES * 4)?,
        })
    }
}

/// Tiles of at most 8 rows of one reply that any split of 16 rows over 2 to 8 replies needs: with 8 replies,
/// 9 rows of one make two tiles, and the others one each.
const MAX_BATCH_QTILES: usize = 9;

/// The GPU trusts the block table completely: a row past its end would be written to whatever page
/// number happens to follow it in memory. So every step checks its rows before upload.
fn ensure_reserved(block_table: &[i32], pos: usize, rows: usize, max_ctx: usize) -> Result<()> {
    let reserved = (block_table.len() * crate::paged_kv::PAGE_SIZE).min(max_ctx);
    ensure!(
        pos + rows <= reserved,
        "internal error: positions {pos}..{} are outside the {reserved} reserved for this request",
        pos + rows
    );
    Ok(())
}

fn pack_batch_qtiles(seq_lens: &[usize]) -> ([i32; MAX_BATCH_QTILES], [i32; MAX_BATCH_QTILES], usize) {
    let mut starts = [0i32; MAX_BATCH_QTILES];
    let mut counts = [0i32; MAX_BATCH_QTILES];
    let mut t = 0usize;
    let mut row = 0usize;
    for &len in seq_lens {
        let mut rem = len;
        let mut off = 0usize;
        while rem > 0 {
            let take = rem.min(8);
            // A tile left out would silently leave its rows without global attention.
            assert!(t < MAX_BATCH_QTILES, "too many attention tiles for {seq_lens:?}");
            starts[t] = (row + off) as i32;
            counts[t] = take as i32;
            t += 1;
            off += take;
            rem -= take;
        }
        row += len;
    }
    (starts, counts, t)
}

pub struct GlimmerEngine {
    pub opts: EngineOptions,
    pub stream: CudaStream,
    pub cublas: CublasHandle,
    pub weights: ModelWeights,
    pub tokenizer: Arc<GlimmerTokenizer>,
    pub kv: HybridKvCache,
    pub dflash: Option<DFlash2Drafter>,
    pub vision: Option<GlimmerVisionEncoder>,
    pub abl: Option<AblSwitch>,
    ws: Workspace,
    aux_streams: [CudaStream; 3],
    ev_fork: CudaEvent,
    ev_j1: CudaEvent,
    ev_j2: CudaEvent,
    #[allow(dead_code)]
    ev_j3: CudaEvent,
    ev_emb_h2d: CudaEvent,
    /// Reached when a prefill chunk has nine tenths of its layers behind it; see `wait_prefill_tail`.
    ev_tail: CudaEvent,
    vision_cache: VecDeque<(VisionCacheKey, Vec<EncodedMediaChunk>)>,
    pdf_doc_cache: VecDeque<(PdfDocCacheKey, Vec<PdfPageContent>)>,
    host_emb_pinned: PinnedHostBuf,
    host_logits_buf: Vec<f32>,
    /// Pinned 16-row logit staging buffer (`16 * vocab * 4` = 12.9 MiB host DDR4, 0 MiB VRAM)
    /// for full-speed PCIe 4.0 DMA when constrained decoding or logprobs require full host logits.
    host_logits_m16: PinnedHostBuf,
    host_logits_unperm_tmp: Vec<f32>,
    host_top64_ids: Vec<u32>,
    host_top64_vals: Vec<f32>,
    decode_graph_short: Option<CudaGraphExec>,
    decode_graph_long: Option<CudaGraphExec>,
    verify_graph_16: Option<CudaGraphExec>,
    verify_graph_16_abl: Option<CudaGraphExec>,
    /// #1: Bucketed Batched Decode CUDA Graphs keyed by `(bucket_b ∈ {2,4,8,12,16}, abl_on, use_tc_v2, record_taps, use_qtiled_global, use_tree)`.
    batched_graphs: HashMap<(usize, bool, bool, bool, bool, bool, bool), CudaGraphExec>,
    /// #2: Unified Paged DFlash 2 M=16 Verify CUDA Graphs keyed by `(swa_slot, abl_on, use_tree)`.
    verify_paged_graphs: HashMap<(usize, bool, bool), CudaGraphExec>,
    /// #5 (v2.2.0): Resident GPU block-table mirror for zero-copy batched decode (0 bytes H2D on 98.4% of steps!).
    resident_bt_cache: Vec<Vec<i32>>,
    resident_bt_valid: bool,
    solo_resident: bool,
    greedy_argmax: bool,
    split_prefill: bool,
    verify_timer: Option<(CudaEvent, CudaEvent)>,
    /// The choices made since the last check. `None` unless they are being checked.
    trace: Option<Trace>,
    /// v2.13.0 (Perf #4a): Static device pointer tables for fused 2-launch 52-layer KV compaction (1 KiB VRAM!).
    d_swa_k_ptrs: Option<GpuBuf>,
    d_swa_v_ptrs: Option<GpuBuf>,
    d_glob_kqs_ptrs: GpuBuf,
    d_glob_ksc_ptrs: GpuBuf,
    d_glob_vqs_ptrs: GpuBuf,
    d_glob_vsc_ptrs: GpuBuf,
}

/// What a snapshot has to agree on with the engine that loads it, besides the model files. The arithmetic is always
/// named: up to `v3` it wasn't, so nobody can tell how those caches were computed, and they are not used.
/// Give it a new version whenever the usual arithmetic changes.
fn snapshot_settings(model: impl std::fmt::Debug, options: impl std::fmt::Debug, arithmetic: u32) -> String {
    format!("glimmer-kv-fp-v4 {model:?} {options:?} arithmetic {arithmetic}")
}

/// The kernels have these modes only, see `rt_bm32_mode`.
fn check_bm32(value: Option<&str>) -> Result<()> {
    ensure!(
        matches!(value, None | Some("" | "0" | "1" | "2" | "3")),
        "GLIMMER_EXL3_BM32 must be 0, 1, 2 or 3, not {:?}",
        value.unwrap_or_default()
    );
    Ok(())
}

fn feature(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
}

const BATCH_GRAPH_BT_STRIDE: usize = 2048; // 2048 * 64 = 131,072 tokens/seq inside batched graphs

/// Whether a single plain decode step replays a recorded graph too, instead of launching its kernels one
/// by one. 4-5% faster on an RTX 4090 with the same kernels. `GLIMMER_SOLO_GRAPH=0` turns it off.
fn solo_graph_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !std::env::var("GLIMMER_SOLO_GRAPH").is_ok_and(|v| v == "0" || v.eq_ignore_ascii_case("false"))
    })
}

#[inline]
fn batch_graph_bucket(b: usize) -> Option<usize> {
    match b {
        1 => solo_graph_enabled().then_some(1),
        2 => Some(2),
        3..=4 => Some(4),
        5..=8 => Some(8),
        9..=12 => Some(12),
        13..=16 => Some(16),
        _ => None,
    }
}

impl GlimmerEngine {
    pub fn load(model_dir: &Path, opts: EngineOptions) -> Result<Self> {
        check_bm32(std::env::var_os("GLIMMER_EXL3_BM32").as_ref().map(|v| v.to_string_lossy()).as_deref())?;
        ensure!(
            opts.max_ctx >= 4096 && opts.max_ctx % crate::paged_kv::PAGE_SIZE == 0,
            "max_ctx ({}) must be >= 4096 and a multiple of PAGE_SIZE ({})",
            opts.max_ctx,
            crate::paged_kv::PAGE_SIZE
        );
        ensure!(opts.ubatch >= 32, "ubatch ({}) must be >= 32", opts.ubatch);
        ensure!(
            opts.max_batch >= 1 && opts.max_batch <= 16,
            "max_batch ({}) must be in 1..=16",
            opts.max_batch
        );
        let stream = CudaStream::new()?;
        let cublas = CublasHandle::new(&stream)?;
        let weights = ModelWeights::load_with_draft_vocab(model_dir, opts.draft_vocab, &stream)?;
        let tokenizer = Arc::new(GlimmerTokenizer::from_dir(&weights.files.tokenizer_dir)?);
        ensure!(
            tokenizer.vocab_size() <= weights.hparams.vocab_size,
            "the tokenizer has {} tokens, but the model only {}",
            tokenizer.vocab_size(),
            weights.hparams.vocab_size
        );

        // Keep swa_ring = 2560 (2048 + 512) even at ubatch=1024+: glimmer_rt_swa_attn sub-chunks >512 safely,
        // saving 312 MiB VRAM across 16 slots and preserving 100% /slots snapshot compatibility!
        let swa_ring = weights.hparams.swa_window + opts.ubatch.min(512);
        let max_batch = opts.max_batch.clamp(1, 16);
        let mut kv = HybridKvCache::new(
            &weights.hparams.swa_pattern,
            opts.max_ctx,
            swa_ring,
            max_batch,
            opts.swa_q8,
        )?;
        kv.slot_idle_ttl = if opts.slot_idle_ttl_secs == 0 {
            None
        } else {
            Some(Duration::from_secs(opts.slot_idle_ttl_secs))
        };
        let dflash = if opts.use_dflash {
            DFlash2Drafter::try_load(model_dir, opts.ubatch, &weights.hparams, &stream)?
        } else {
            None
        };
        kv.ring_bytes = dflash.as_ref().map_or(0, |d| d.ring_total_bytes());
        let mut vision = GlimmerVisionEncoder::try_load(model_dir, weights.hparams.d_model)?;
        if let Some(ref mut v) = vision {
            v.image_max_tokens = opts.image_max_tokens.clamp(64, 4096);
        }
        let abl = if opts.use_abl {
            AblSwitch::try_load(
                model_dir,
                weights.hparams.n_layers,
                weights.hparams.d_model,
                opts.abl_scale,
                &stream,
            )?
        } else {
            None
        };
        let ws = Workspace::new(
            opts.ubatch,
            weights.hparams.d_model,
            weights.hparams.d_ff,
            weights.hparams.vocab_size,
            opts.max_ctx,
            opts.int8_ffn_prefill,
        )?;
        // Initialize split-K partial buffers to "nothing here" (the kernels' own marker for an empty
        // split), so padded dummy rows in bucketed graphs never read NaN.
        ws.part_m.copy_from_f32(&vec![-1e30f32; 32 * 512], &stream)?;
        ws.part_l.copy_from_f32(&vec![0.0f32; 32 * 512], &stream)?;
        let host_emb_pinned = PinnedHostBuf::alloc(opts.ubatch * weights.hparams.d_model * 4)?;
        let host_logits_buf = vec![0.0f32; weights.hparams.vocab_size];
        let host_logits_m16 = PinnedHostBuf::alloc(16 * weights.hparams.vocab_size * 4)?;
        let host_logits_unperm_tmp = if weights.is_output_permuted() {
            vec![0.0f32; weights.hparams.vocab_size]
        } else {
            Vec::new()
        };
        let aux_streams = [CudaStream::new()?, CudaStream::new()?, CudaStream::new()?];
        let ev_fork = CudaEvent::new()?;
        let ev_j1 = CudaEvent::new()?;
        let ev_j2 = CudaEvent::new()?;
        let ev_j3 = CudaEvent::new()?;
        let ev_emb_h2d = CudaEvent::new()?;
        let ev_tail = CudaEvent::new()?;

        // Build static device pointer tables for fused 2-launch all-layer KV compaction (1 KiB total VRAM).
        let mut swa_k_ptrs: Vec<u64> = Vec::with_capacity(kv.n_swa);
        let mut swa_v_ptrs: Vec<u64> = Vec::with_capacity(kv.n_swa);
        let mut glob_kqs_ptrs: Vec<u64> = Vec::with_capacity(kv.n_global);
        let mut glob_ksc_ptrs: Vec<u64> = Vec::with_capacity(kv.n_global);
        let mut glob_vqs_ptrs: Vec<u64> = Vec::with_capacity(kv.n_global);
        let mut glob_vsc_ptrs: Vec<u64> = Vec::with_capacity(kv.n_global);
        for layer_kv in &kv.layers {
            match layer_kv {
                LayerKv::Swa(s) => {
                    if let SwaStorage::F16 { k_ring, v_ring } = &s.storage {
                        swa_k_ptrs.push(k_ring.as_mut_ptr() as usize as u64);
                        swa_v_ptrs.push(v_ring.as_mut_ptr() as usize as u64);
                    }
                }
                LayerKv::Global(g) => {
                    glob_kqs_ptrs.push(g.k_qs.as_mut_ptr() as usize as u64);
                    glob_ksc_ptrs.push(g.k_sc.as_mut_ptr() as usize as u64);
                    glob_vqs_ptrs.push(g.v_qs.as_mut_ptr() as usize as u64);
                    glob_vsc_ptrs.push(g.v_sc.as_mut_ptr() as usize as u64);
                }
            }
        }
        let u64_to_gpu = |v: &[u64]| -> Result<GpuBuf> {
            let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 8) };
            GpuBuf::from_bytes(bytes, &stream)
        };
        let (d_swa_k_ptrs, d_swa_v_ptrs) = if !swa_k_ptrs.is_empty() {
            (Some(u64_to_gpu(&swa_k_ptrs)?), Some(u64_to_gpu(&swa_v_ptrs)?))
        } else {
            (None, None)
        };
        let d_glob_kqs_ptrs = u64_to_gpu(&glob_kqs_ptrs)?;
        let d_glob_ksc_ptrs = u64_to_gpu(&glob_ksc_ptrs)?;
        let d_glob_vqs_ptrs = u64_to_gpu(&glob_vqs_ptrs)?;
        let d_glob_vsc_ptrs = u64_to_gpu(&glob_vsc_ptrs)?;
        stream.sync()?;

        Ok(Self {
            opts,
            stream,
            cublas,
            weights,
            tokenizer,
            kv,
            dflash,
            vision,
            abl,
            ws,
            aux_streams,
            ev_fork,
            ev_j1,
            ev_j2,
            ev_j3,
            ev_emb_h2d,
            ev_tail,
            vision_cache: VecDeque::with_capacity(64),
            pdf_doc_cache: VecDeque::with_capacity(8),
            host_emb_pinned,
            host_logits_buf,
            host_logits_m16,
            host_logits_unperm_tmp,
            host_top64_ids: vec![0u32; 16 * 64],
            host_top64_vals: vec![0.0f32; 16 * 64],
            decode_graph_short: None,
            decode_graph_long: None,
            verify_graph_16: None,
            verify_graph_16_abl: None,
            batched_graphs: HashMap::new(),
            verify_paged_graphs: HashMap::new(),
            resident_bt_cache: vec![Vec::new(); 16],
            resident_bt_valid: false,
            solo_resident: feature("GLIMMER_SOLO_RESIDENT"),
            greedy_argmax: feature("GLIMMER_GREEDY_ARGMAX"),
            split_prefill: feature("GLIMMER_SPLIT_PREFILL"),
            trace: None,
            verify_timer: if feature("GLIMMER_PROFILE_VERIFY") {
                Some((CudaEvent::timing()?, CudaEvent::timing()?))
            } else { None },
            d_swa_k_ptrs,
            d_swa_v_ptrs,
            d_glob_kqs_ptrs,
            d_glob_ksc_ptrs,
            d_glob_vqs_ptrs,
            d_glob_vsc_ptrs,
        })
    }

    /// Compare the same loaded weights against a baseline in the parity harness.
    /// The table stride stays fixed. Reference runs also disable graph replay.
    pub fn set_decode_experiments(&mut self, enabled: bool) {
        self.solo_resident = enabled && feature("GLIMMER_SOLO_RESIDENT");
        self.greedy_argmax = enabled && feature("GLIMMER_GREEDY_ARGMAX");
        self.split_prefill = enabled && feature("GLIMMER_SPLIT_PREFILL");
        self.resident_bt_valid = false;
    }

    /// Allow saving and restoring cache snapshots, which are tied to the exact weights, tokenizer and
    /// settings that produced them. Hashes the model files in full, so call it only if snapshots are used. Fails if
    /// one of the files was replaced since it was loaded.
    pub fn enable_snapshots(&mut self) -> Result<()> {
        let t0 = Instant::now();
        let mut files = self.weights.stamps.clone();
        files.extend(self.abl.as_ref().map(|abl| abl.stamp.clone()));
        let content = hash_loaded(&files)?;
        let hp = &self.weights.hparams;
        let settings = snapshot_settings(
            (hp.n_layers, hp.d_model, hp.d_ff, hp.vocab_size, hp.swa_window, hp.rope_base, hp.rms_eps, &hp.swa_pattern),
            (
                self.opts.max_ctx,
                self.kv.swa_ring,
                self.opts.swa_q8,
                self.opts.int8_ffn_prefill,
                self.abl.as_ref().map(|_| self.opts.abl_scale),
            ),
            rt_arithmetic(),
        );
        self.kv.config_fingerprint = Some(hash_bytes(content, settings.as_bytes()));
        // On its own, so that changing the drafter costs its rings and not the whole cache.
        self.kv.drafter_fingerprint = match &self.dflash {
            Some(df) => Some(hash_loaded(std::slice::from_ref(&df.stamp))?),
            None => None,
        };
        eprintln!(
            "[glimmer-runtime] Hashed {} model files for cache snapshots in {:.2}s",
            files.len(),
            t0.elapsed().as_secs_f64()
        );
        Ok(())
    }

    #[inline]
    fn unpermute_host_logits_buf(&mut self) {
        if self.weights.is_output_permuted() {
            self.weights.unpermute_logits_row(&self.host_logits_buf, &mut self.host_logits_unperm_tmp);
            std::mem::swap(&mut self.host_logits_buf, &mut self.host_logits_unperm_tmp);
        }
    }

    #[inline]
    fn host_logits_m16_slice(&self) -> &[f32] {
        let len = 16 * self.weights.hparams.vocab_size;
        unsafe { std::slice::from_raw_parts(self.host_logits_m16.as_ptr() as *const f32, len) }
    }

    #[inline]
    fn host_logits_m16_mut(&mut self) -> &mut [f32] {
        let len = 16 * self.weights.hparams.vocab_size;
        unsafe { std::slice::from_raw_parts_mut(self.host_logits_m16.as_mut_ptr() as *mut f32, len) }
    }

    #[inline]
    fn unpermute_host_logits_m16_range(&mut self, start_row: usize, n_rows: usize) {
        if self.weights.is_output_permuted() {
            let vocab = self.weights.hparams.vocab_size;
            let base = self.host_logits_m16.as_mut_ptr() as *mut f32;
            for r in start_row..start_row + n_rows {
                let slice = unsafe { std::slice::from_raw_parts_mut(base.add(r * vocab), vocab) };
                self.weights.unpermute_logits_row(slice, &mut self.host_logits_unperm_tmp);
                slice.copy_from_slice(&self.host_logits_unperm_tmp);
            }
        }
    }

    /// Copy ONLY `rows [start_row .. start_row + n_rows)` from GPU `ws.logits_m16` into pinned DDR4
    /// `host_logits_m16`, sync, and unpermute in-place (enables lazy 808 KB single-row fallback!).
    fn fetch_logits_m16_rows(&mut self, start_row: usize, n_rows: usize) -> Result<()> {
        if n_rows == 0 {
            return Ok(());
        }
        let vocab = self.weights.hparams.vocab_size;
        let byte_off = start_row * vocab * 4;
        let byte_len = n_rows * vocab * 4;
        let dst = &mut self.host_logits_m16.as_mut_slice()[byte_off..byte_off + byte_len];
        self.ws.logits_m16.copy_to_host_from_offset(byte_off, dst, &self.stream)?;
        self.stream.sync()?;
        self.unpermute_host_logits_m16_range(start_row, n_rows);
        Ok(())
    }

    /// Compact a sequence's winning DDTree KV path `path[0..n_commit]` into contiguous `[pos..pos+n_commit)`.
    /// v2.13.0 (Perf #4a): Fused 2-launch all-layer compaction (39 SWA + 13 Global -> 2 launches!).
    fn compact_kv_slot_path(
        &self,
        swa_slot: usize,
        bt_byte_off: usize,
        base_pos: usize,
        path: &[usize],
    ) -> Result<()> {
        let n_commit = path.len();
        if n_commit <= 1 || path.iter().enumerate().all(|(j, &p)| p == j) {
            return Ok(());
        }
        let mut path_i32 = [0i32; 16];
        for (j, &p) in path.iter().enumerate() {
            path_i32[j] = p as i32;
        }
        let p_bytes = unsafe { std::slice::from_raw_parts(path_i32.as_ptr() as *const u8, n_commit * 4) };
        self.ws.d_tree_path.copy_from_host(p_bytes, &self.stream)?;
        let swa_ring = self.kv.swa_ring as i32;
        let max_ctx = self.kv.max_ctx as i32;
        if let (Some(ref dk), Some(ref dv)) = (&self.d_swa_k_ptrs, &self.d_swa_v_ptrs) {
            rt_swa_compact_f16_all_layers(
                &self.stream,
                dk,
                dv,
                self.kv.n_swa as i32,
                swa_slot as i32,
                &self.ws.d_tree_path,
                n_commit as i32,
                base_pos as i32,
                swa_ring,
            )?;
        }
        rt_global_compact_q4_paged_all_layers(
            &self.stream,
            &self.d_glob_kqs_ptrs,
            &self.d_glob_ksc_ptrs,
            &self.d_glob_vqs_ptrs,
            &self.d_glob_vsc_ptrs,
            self.kv.n_global as i32,
            &self.ws.d_batch_bt,
            bt_byte_off,
            &self.ws.d_tree_path,
            n_commit as i32,
            base_pos as i32,
            max_ctx,
        )?;
        Ok(())
    }

    #[inline]
    fn dispatch_swa_single_tree(
        &self,
        s: &SwaLayerKv,
        swa_slot: usize,
        start_pos: i32,
        d_pos: Option<&GpuBuf>,
        d_slot: Option<&GpuBuf>,
        d_tree_depths: Option<&GpuBuf>,
        d_tree_masks: Option<&GpuBuf>,
        m: i32,
    ) -> Result<()> {
        let swa_ring = self.kv.swa_ring as i32;
        let window = self.weights.hparams.swa_window as i32;
        match &s.storage {
            SwaStorage::F16 { k_ring, v_ring } => {
                let slot_off = swa_slot * self.kv.swa_slot_half_bytes();
                rt_swa_attn_tree(
                    &self.stream,
                    &self.ws.q,
                    &self.ws.k,
                    &self.ws.v,
                    k_ring,
                    v_ring,
                    slot_off,
                    &self.ws.part_o,
                    &self.ws.part_m,
                    &self.ws.part_l,
                    &self.ws.attn_out,
                    start_pos,
                    d_pos,
                    d_slot,
                    d_tree_depths,
                    d_tree_masks,
                    m,
                    swa_ring,
                    window,
                )
            }
            SwaStorage::Q8 { .. } => self.dispatch_swa_single(s, swa_slot, start_pos, d_pos, m),
        }
    }

    #[inline]
    fn dispatch_swa_single(
        &self,
        s: &SwaLayerKv,
        swa_slot: usize,
        start_pos: i32,
        d_pos: Option<&GpuBuf>,
        m: i32,
    ) -> Result<()> {
        let swa_ring = self.kv.swa_ring as i32;
        let window = self.weights.hparams.swa_window as i32;
        match &s.storage {
            SwaStorage::F16 { k_ring, v_ring } => {
                let slot_off = swa_slot * self.kv.swa_slot_half_bytes();
                rt_swa_attn_slot(
                    &self.stream,
                    &self.ws.q,
                    &self.ws.k,
                    &self.ws.v,
                    k_ring,
                    v_ring,
                    slot_off,
                    &self.ws.part_o,
                    &self.ws.part_m,
                    &self.ws.part_l,
                    &self.ws.attn_out,
                    start_pos,
                    d_pos,
                    m,
                    swa_ring,
                    window,
                )
            }
            SwaStorage::Q8 { k_qs, k_sc, v_qs, v_sc } => {
                let qs_off = swa_slot * self.kv.swa_slot_q8_qs_bytes();
                let sc_off = swa_slot * self.kv.swa_slot_q8_sc_bytes();
                rt_swa_attn_q8_slot(
                    &self.stream,
                    &self.ws.q,
                    &self.ws.k,
                    &self.ws.v,
                    k_qs,
                    k_sc,
                    v_qs,
                    v_sc,
                    qs_off,
                    sc_off,
                    &self.ws.part_o,
                    &self.ws.part_m,
                    &self.ws.part_l,
                    &self.ws.attn_out,
                    start_pos,
                    d_pos,
                    m,
                    swa_ring,
                    window,
                )
            }
        }
    }

    #[inline]
    fn dispatch_swa_batched_tree(&self, s: &SwaLayerKv, batch: i32, use_tree: bool) -> Result<()> {
        if !use_tree {
            return self.dispatch_swa_batched(s, batch);
        }
        let swa_ring = self.kv.swa_ring as i32;
        let window = self.weights.hparams.swa_window as i32;
        match &s.storage {
            SwaStorage::F16 { k_ring, v_ring } => rt_swa_decode_batched_tree(
                &self.stream,
                &self.ws.q,
                &self.ws.k,
                &self.ws.v,
                k_ring,
                v_ring,
                &self.ws.part_o,
                &self.ws.part_m,
                &self.ws.part_l,
                &self.ws.attn_out,
                &self.ws.d_batch_slots,
                &self.ws.d_batch_pos,
                Some(&self.ws.d_batch_rope_pos),
                Some(&self.ws.d_batch_tree_base),
                Some(&self.ws.d_tree_masks),
                batch,
                swa_ring,
                window,
            ),
            SwaStorage::Q8 { .. } => self.dispatch_swa_batched(s, batch),
        }
    }

    #[inline]
    fn dispatch_swa_batched(&self, s: &SwaLayerKv, batch: i32) -> Result<()> {
        let swa_ring = self.kv.swa_ring as i32;
        let window = self.weights.hparams.swa_window as i32;
        match &s.storage {
            SwaStorage::F16 { k_ring, v_ring } => rt_swa_decode_batched(
                &self.stream,
                &self.ws.q,
                &self.ws.k,
                &self.ws.v,
                k_ring,
                v_ring,
                &self.ws.part_o,
                &self.ws.part_m,
                &self.ws.part_l,
                &self.ws.attn_out,
                &self.ws.d_batch_slots,
                &self.ws.d_batch_pos,
                batch,
                swa_ring,
                window,
            ),
            SwaStorage::Q8 { k_qs, k_sc, v_qs, v_sc } => rt_swa_decode_batched_q8(
                &self.stream,
                &self.ws.q,
                &self.ws.k,
                &self.ws.v,
                k_qs,
                k_sc,
                v_qs,
                v_sc,
                &self.ws.part_o,
                &self.ws.part_m,
                &self.ws.part_l,
                &self.ws.attn_out,
                &self.ws.d_batch_slots,
                &self.ws.d_batch_pos,
                batch,
                swa_ring,
                window,
            ),
        }
    }

    pub fn vision_cache_len(&self) -> usize {
        self.vision_cache.len()
    }

    #[inline]
    fn dflash_active(&self) -> bool {
        self.opts.use_dflash && self.dflash.is_some()
    }

    #[inline]
    fn run_linear(
        &self,
        w: &LinearWeight,
        x: &GpuBuf,
        y: &GpuBuf,
        m: i32,
        allow_int8: bool,
    ) -> Result<()> {
        match w {
            LinearWeight::Exl3 { suh, svh, trellis, k, n, k2 } => rt_exl3_linear(
                &self.stream,
                &self.cublas,
                x,
                suh,
                svh,
                trellis,
                y,
                &self.ws.ws_xr,
                &self.ws.ws_z,
                &self.ws.ws_xr_tmp,
                &self.ws.ws_xi8,
                &self.ws.ws_wtmp,
                &self.ws.ws_sx,
                &self.ws.ws_ci32,
                m,
                *k as i32,
                *n as i32,
                *k2,
                allow_int8 && self.opts.int8_ffn_prefill,
            ),
            LinearWeight::Q6K { data, k, n } => rt_q6k_linear(
                &self.stream,
                &self.cublas,
                x,
                data,
                y,
                &self.ws.ws_wtmp,
                &self.ws.ws_xr,
                m,
                *k as i32,
                *n as i32,
            ),
            LinearWeight::Fp16 { data, k, n } if !rt_same_rows() => {
                rt_f16_linear(&self.stream, &self.cublas, x, data, y, &self.ws.ws_xr, m, *k as i32, *n as i32)
            }
            LinearWeight::Fp16 { data, k, n } => rt_f16_linear_rows(
                &self.stream,
                x,
                data,
                y,
                &self.ws.ws_xr,
                &self.ws.ws_z,
                m,
                *k as i32,
                *n as i32,
            ),
        }
    }

    /// Linear projection with optional fused EXL3 epilogue:
    /// - `epilogue_mode == 1`: `y = aux * sigmoid(W @ x)` (fused `attn_gate`)
    /// - `epilogue_mode == 2`: `y = silu(aux) * (W @ x)` (fused `ffn_up` SwiGLU)
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn run_linear_epilogue(
        &self,
        w: &LinearWeight,
        x: &GpuBuf,
        aux: &GpuBuf,
        y: &GpuBuf,
        m: i32,
        allow_int8: bool,
        epilogue_mode: i32,
    ) -> Result<()> {
        match w {
            LinearWeight::Exl3 { suh, svh, trellis, k, n, k2 } => rt_exl3_linear_epilogue(
                &self.stream,
                &self.cublas,
                x,
                suh,
                svh,
                trellis,
                Some(aux),
                y,
                &self.ws.ws_xr,
                &self.ws.ws_z,
                &self.ws.ws_xr_tmp,
                &self.ws.ws_xi8,
                &self.ws.ws_wtmp,
                &self.ws.ws_sx,
                &self.ws.ws_ci32,
                m,
                *k as i32,
                *n as i32,
                *k2,
                allow_int8 && self.opts.int8_ffn_prefill,
                epilogue_mode,
            ),
            _ => {
                if epilogue_mode == 1 {
                    self.run_linear(w, x, &self.ws.ws_z, m, allow_int8)?;
                    rt_sigmoid_mul(&self.stream, aux, &self.ws.ws_z, y, (m as usize) * 4096)
                } else {
                    self.run_linear(w, x, &self.ws.ws_z, m, allow_int8)?;
                    rt_swiglu(
                        &self.stream,
                        aux,
                        &self.ws.ws_z,
                        y,
                        (m as usize) * self.weights.hparams.d_ff,
                    )
                }
            }
        }
    }

    /// Fused two-projection chain (`attn_gate -> attn_output` or `ffn_up -> ffn_down`):
    /// When BOTH weights are EXL3 (and not using INT8 prefill), fuses the epilogue (`sigmoid_mul` or `SwiGLU`)
    /// directly into the next layer's Hadamard-128 pre-rotation (`ws.ws_xr`), eliminating intermediate FP32
    /// VRAM round-trips and 104 `rt_exl3_prerot_kernel` launches per forward pass (bit-exact!).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn run_linear_epilogue_chain(
        &self,
        w_cur: &LinearWeight,
        x_cur: &GpuBuf,
        aux: &GpuBuf,
        y_mid: &GpuBuf,
        w_next: &LinearWeight,
        y_out: &GpuBuf,
        m: i32,
        allow_int8: bool,
        epilogue_mode: i32,
    ) -> Result<()> {
        let use_int8 = allow_int8 && self.opts.int8_ffn_prefill;
        let can_fuse_next = !use_int8 || m <= 16;
        if can_fuse_next {
            if let (
                LinearWeight::Exl3 { suh, svh, trellis, k, n, k2 },
                LinearWeight::Exl3 { suh: n_suh, svh: n_svh, trellis: n_trellis, k: n_k, n: n_n, k2: n_k2 },
            ) = (w_cur, w_next)
            {
                // Write fused next_xr into ws_wtmp (253.5 MiB, 100% disjoint from ws_xr/ws_z & unused by EXL3 TC!),
                // enabling zero-race ks==1 fused Hadamard + epilogue + next_prerot across all M=1..=1024!
                rt_exl3_linear_fused(
                    &self.stream,
                    &self.cublas,
                    x_cur,
                    suh,
                    svh,
                    trellis,
                    Some(aux),
                    y_mid,
                    Some(n_suh),
                    Some(&self.ws.ws_wtmp),
                    &self.ws.ws_xr,
                    &self.ws.ws_z,
                    &self.ws.ws_xr_tmp,
                    &self.ws.ws_xi8,
                    &self.ws.ws_wtmp,
                    &self.ws.ws_sx,
                    &self.ws.ws_ci32,
                    m,
                    *k as i32,
                    *n as i32,
                    *k2,
                    false,
                    epilogue_mode + 2,
                    false,
                )?;
                return rt_exl3_linear_fused(
                    &self.stream,
                    &self.cublas,
                    y_mid,
                    n_suh,
                    n_svh,
                    n_trellis,
                    None,
                    y_out,
                    None,
                    None,
                    &self.ws.ws_wtmp,
                    &self.ws.ws_z,
                    &self.ws.ws_xr_tmp,
                    &self.ws.ws_xi8,
                    &self.ws.ws_wtmp,
                    &self.ws.ws_sx,
                    &self.ws.ws_ci32,
                    m,
                    *n_k as i32,
                    *n_n as i32,
                    *n_k2,
                    false,
                    0,
                    true,
                );
            }
        }
        self.run_linear_epilogue(w_cur, x_cur, aux, y_mid, m, allow_int8, epilogue_mode)?;
        self.run_linear(w_next, y_mid, y_out, m, allow_int8)
    }

    /// Parallel zero-HashMap CPU embedding into pinned DDR4 + 25 GB/s async H2D into `ws.x_in`.
    /// Synchronizes ONLY on `ev_emb_h2d` so CPU dequant overlaps 100% with the previous chunk's GPU layers!
    fn upload_embeddings(
        &mut self,
        tokens: &[u32],
        vision_map: Option<&VisionEmbeddingMap>,
        pad_to: usize,
    ) -> Result<()> {
        self.ev_emb_h2d.sync()?;
        let d_model = self.weights.hparams.d_model;
        let slice = self.host_emb_pinned.as_f32_mut_slice();
        self.weights.embed_tokens_batch_cpu(tokens, vision_map, slice)?;
        let launch_m = pad_to.max(tokens.len());
        if launch_m > tokens.len() {
            slice[tokens.len() * d_model..launch_m * d_model].fill(0.0);
        }
        self.ws.x_in.copy_from_pinned_at(
            0,
            &self.host_emb_pinned,
            launch_m * d_model * 4,
            &self.stream,
        )?;
        self.ev_emb_h2d.record(&self.stream)?;
        Ok(())
    }

    /// v2.7.0 Cold-GDDR6X Multi-Stream CUDA Graph Fork-Join for Attention (`2 <= m <= 16`):
    /// Runs `Q(ks=8, 256 CTAs) || K(ks=26, 52 CTAs) || V(ks=26, 52 CTAs)` concurrently across 3 streams
    /// using disjoint 256 KiB slices of `ws_xr` and 4 MiB slices of `ws_z` (0 extra VRAM, hides 91% of K+V!),
    /// then preserves FULL-occupancy `attn_gate(ks=8) -> attn_output(ks=4)` fused epilogue_mode=3 (0 extra DRAM!).
    fn run_attn_qkv_gate_fork<F: FnOnce() -> Result<()>>(
        &self,
        layer: &LayerWeights,
        m: i32,
        run_attn: F,
    ) -> Result<()> {
        let can_fork = if m >= 2 && m <= 16 {
            self.ws.ws_xr.len_bytes() >= 768 * 1024 && self.ws.ws_z.len_bytes() >= 12 * 1024 * 1024
        } else if m > 16 && m <= 64 {
            self.ws.ws_xr.len_bytes() >= 6 * 1024 * 1024 && self.ws.ws_z.len_bytes() >= 24 * 1024 * 1024
        } else {
            false
        };
        if can_fork {
            let (xr_off_k, xr_off_v, z_off_k, z_off_v) = if m <= 16 {
                (256 * 1024, 512 * 1024, 4 * 1024 * 1024, 8 * 1024 * 1024)
            } else {
                (2 * 1024 * 1024, 4 * 1024 * 1024, 16 * 1024 * 1024, 20 * 1024 * 1024)
            };
            let k_exl3 = matches!(layer.attn_k, LinearWeight::Exl3 { .. });
            let v_exl3 = matches!(layer.attn_v, LinearWeight::Exl3 { .. });
            if k_exl3 || v_exl3 {
                self.ev_fork.record(&self.stream)?;
                if let LinearWeight::Exl3 { suh, svh, trellis, k, n, k2 } = &layer.attn_k {
                    self.aux_streams[0].wait_event(&self.ev_fork)?;
                    rt_exl3_linear_ks_off(
                        &self.aux_streams[0], &self.cublas,
                        &self.ws.x_norm, suh, svh, trellis, None, &self.ws.k,
                        None, None,
                        &self.ws.ws_xr, xr_off_k,
                        &self.ws.ws_z, z_off_k,
                        &self.ws.ws_xr_tmp, &self.ws.ws_xi8, &self.ws.ws_wtmp, &self.ws.ws_sx, &self.ws.ws_ci32,
                        m, *k as i32, *n as i32, *k2, false, 0, false, 0,
                    )?;
                }
                if let LinearWeight::Exl3 { suh, svh, trellis, k, n, k2 } = &layer.attn_v {
                    self.aux_streams[1].wait_event(&self.ev_fork)?;
                    rt_exl3_linear_ks_off(
                        &self.aux_streams[1], &self.cublas,
                        &self.ws.x_norm, suh, svh, trellis, None, &self.ws.v,
                        None, None,
                        &self.ws.ws_xr, xr_off_v,
                        &self.ws.ws_z, z_off_v,
                        &self.ws.ws_xr_tmp, &self.ws.ws_xi8, &self.ws.ws_wtmp, &self.ws.ws_sx, &self.ws.ws_ci32,
                        m, *k as i32, *n as i32, *k2, false, 0, false, 0,
                    )?;
                }
                // Stream 0: attn_q (full auto ks=8 -> 256 CTAs) + any non-EXL3 K/V
                self.run_linear(&layer.attn_q, &self.ws.x_norm, &self.ws.q, m, false)?;
                if !k_exl3 {
                    self.run_linear(&layer.attn_k, &self.ws.x_norm, &self.ws.k, m, false)?;
                }
                if !v_exl3 {
                    self.run_linear(&layer.attn_v, &self.ws.x_norm, &self.ws.v, m, false)?;
                }
                if k_exl3 {
                    self.ev_j1.record(&self.aux_streams[0])?;
                    self.stream.wait_event(&self.ev_j1)?;
                }
                if v_exl3 {
                    self.ev_j2.record(&self.aux_streams[1])?;
                    self.stream.wait_event(&self.ev_j2)?;
                }
                run_attn()?;
                return self.run_linear_epilogue_chain(
                    &layer.attn_gate, &self.ws.x_norm, &self.ws.attn_out, &self.ws.attn_out,
                    &layer.attn_output, &self.ws.branch, m, false, 1,
                );
            }
        }
        self.run_linear(&layer.attn_q, &self.ws.x_norm, &self.ws.q, m, false)?;
        self.run_linear(&layer.attn_k, &self.ws.x_norm, &self.ws.k, m, false)?;
        self.run_linear(&layer.attn_v, &self.ws.x_norm, &self.ws.v, m, false)?;
        run_attn()?;
        self.run_linear_epilogue_chain(
            &layer.attn_gate, &self.ws.x_norm, &self.ws.attn_out, &self.ws.attn_out,
            &layer.attn_output, &self.ws.branch, m, false, 1,
        )
    }

    /// Cold-GDDR6X optimal FFN: `ffn_gate` (ks=2, 865.6 GB/s) + fused `ffn_up(ks=2) -> ffn_down(ks=4, 874.3 GB/s)`
    /// via `epilogue_mode=4` (zero intermediate FP32 round-trip, zero L2 contention, 92% GDDR6X roofline!).
    fn run_ffn_fork(&self, layer: &LayerWeights, m: i32, allow_int8: bool) -> Result<()> {
        self.run_linear(&layer.ffn_gate, &self.ws.x_norm, &self.ws.ffn_gate, m, allow_int8)?;
        self.run_linear_epilogue_chain(
            &layer.ffn_up, &self.ws.x_norm, &self.ws.ffn_gate, &self.ws.ffn_gate,
            &layer.ffn_down, &self.ws.branch, m, allow_int8, 2,
        )
    }

    /// Record the full 52-layer + optional lm_head forward pass onto `self.stream`.
    /// When `use_dpos = true` (M=1 / M=16 CUDA Graph capture), reads `pos` from `ws.d_pos`!
    #[allow(clippy::too_many_arguments)]
    fn record_forward(
        &self,
        m: usize,
        start_pos: usize,
        use_dpos: bool,
        use_tc_v2_global: bool,
        compute_logits: bool,
        record_taps: bool,
        all_rows_logits: bool,
        abl_on: bool,
        eval_abl_gate: bool,
    ) -> Result<()> {
        let hp = &self.weights.hparams;
        let d_model = hp.d_model as i32;
        let m_i32 = m as i32;
        let d_pos_opt = if use_dpos { Some(&self.ws.d_pos) } else { None };

        // 0. Unweighted RMSNorm on input embeddings -> ws.x_res
        rt_rmsnorm(&self.stream, &self.ws.x_in, None, &self.ws.x_res, m_i32, d_model, hp.rms_eps)?;

        // 1. All 52 Transformer Layers
        for (il, layer) in self.weights.layers.iter().enumerate() {
            // DFlash 2 residual stream tap (input entering target layers [2, 14, 26, 38, 50])
            if record_taps {
                if let Some(ref df) = self.dflash {
                    if let Some(tidx) = df.tap_index(il) {
                        df.record_tap(&self.stream, &self.ws.x_res, m, tidx)?;
                    }
                }
            }

            // ABL2 GATE refusal probe on the last prompt token (4 layers, <5 us total!)
            if eval_abl_gate {
                if let Some(ref abl) = self.abl {
                    for (gi, g) in abl.gates.iter().enumerate() {
                        if g.layer == il {
                            rt_abl_gate_dot(
                                &self.stream,
                                &self.ws.x_res,
                                m - 1,
                                &g.w,
                                &abl.d_gate_scores,
                                gi as i32,
                                d_model,
                                g.bias,
                            )?;
                        }
                    }
                }
            }

            // Pre-attention RMSNorm
            rt_rmsnorm(
                &self.stream,
                &self.ws.x_res,
                Some(&layer.attn_norm),
                &self.ws.x_norm,
                m_i32,
                d_model,
                hp.rms_eps,
            )?;

            // Q, K, V, Gate + Hybrid Attention + Output (4-stream fork-join when 2 <= M <= 16!)
            self.run_attn_qkv_gate_fork(layer, m_i32, || {
                rt_qk_norm_rope(
                    &self.stream,
                    &self.ws.q,
                    &self.ws.k,
                    &layer.attn_q_norm,
                    &layer.attn_k_norm,
                    start_pos as i32,
                    d_pos_opt,
                    m_i32,
                    layer.is_swa,
                    hp.rope_base,
                    hp.rms_eps,
                )?;
                match &self.kv.layers[il] {
                    LayerKv::Swa(s) => {
                        self.dispatch_swa_single(s, 0, start_pos as i32, d_pos_opt, m_i32)
                    }
                    LayerKv::Global(g) => rt_global_attn_q4(
                        &self.stream,
                        &self.ws.q,
                        &self.ws.k,
                        &self.ws.v,
                        &g.k_qs,
                        &g.k_sc,
                        &g.v_qs,
                        &g.v_sc,
                        &self.ws.part_o,
                        &self.ws.part_m,
                        &self.ws.part_l,
                        &self.ws.attn_out,
                        start_pos as i32,
                        d_pos_opt,
                        m_i32,
                        self.kv.max_ctx as i32,
                        use_tc_v2_global,
                    ),
                }
            })?;
            let abl_proj = if abl_on {
                self.abl.as_ref().and_then(|a| a.layers.get(il)).and_then(|o| o.as_ref())
            } else {
                None
            };
            if let Some(proj) = abl_proj.filter(|p| p.s0 != 0.0) {
                rt_postnorm_abl_res_add(
                    &self.stream,
                    &self.ws.branch,
                    &layer.post_attn_norm,
                    &self.ws.x_res,
                    &proj.q,
                    &self.ws.x_res,
                    m_i32,
                    d_model,
                    proj.kk as i32,
                    proj.k_stride as i32,
                    proj.s0,
                    hp.post_norm_eps,
                )?;
            } else {
                rt_postnorm_res_add(
                    &self.stream,
                    &self.ws.branch,
                    &layer.post_attn_norm,
                    &self.ws.x_res,
                    &self.ws.x_res,
                    m_i32,
                    d_model,
                    hp.post_norm_eps,
                )?;
            }

            // Pre-FFN RMSNorm
            rt_rmsnorm(
                &self.stream,
                &self.ws.x_res,
                Some(&layer.ffn_norm),
                &self.ws.x_norm,
                m_i32,
                d_model,
                hp.rms_eps,
            )?;

            // Fused SwiGLU FFN + ffn_down EXL3 pre-rotation (2-stream fork-join when 2 <= M <= 16!)
            self.run_ffn_fork(layer, m_i32, true)?;

            // Fused post-FFN RMSNorm (eps=1e-8) [+ optional ABL site 1] + residual add
            if let Some(proj) = abl_proj.filter(|p| p.s1 != 0.0) {
                rt_postnorm_abl_res_add(
                    &self.stream,
                    &self.ws.branch,
                    &layer.post_ffn_norm,
                    &self.ws.x_res,
                    &proj.q,
                    &self.ws.x_res,
                    m_i32,
                    d_model,
                    proj.kk as i32,
                    proj.k_stride as i32,
                    proj.s1,
                    hp.post_norm_eps,
                )?;
            } else {
                rt_postnorm_res_add(
                    &self.stream,
                    &self.ws.branch,
                    &layer.post_ffn_norm,
                    &self.ws.x_res,
                    &self.ws.x_res,
                    m_i32,
                    d_model,
                    hp.post_norm_eps,
                )?;
            }
        }

        // 2. Final RMSNorm + lm_head + logit scale & tanh softcap
        if compute_logits {
            if all_rows_logits {
                ensure!(m >= 1 && m <= 16, "all_rows_logits requires 1 <= m <= 16, got {m}");
                rt_rmsnorm(
                    &self.stream,
                    &self.ws.x_res,
                    Some(&self.weights.output_norm),
                    &self.ws.verify_hids,
                    m_i32,
                    d_model,
                    hp.rms_eps,
                )?;
                match &self.weights.output_head {
                    LinearWeight::Q6K { data, k, n } => {
                        rt_q6k_gemm_m16(
                            &self.stream,
                            &self.ws.verify_hids,
                            data,
                            &self.ws.logits_m16,
                            &self.ws.ws_xr,
                            m_i32,
                            *k as i32,
                            *n as i32,
                        )?;
                    }
                    _ => self.run_linear(
                        &self.weights.output_head,
                        &self.ws.verify_hids,
                        &self.ws.logits_m16,
                        m_i32,
                        false,
                    )?,
                }
                rt_batch_softcap_argmax(
                    &self.stream,
                    &self.ws.logits_m16,
                    m_i32,
                    hp.vocab_size as i32,
                    hp.logit_scale,
                    hp.logit_softcap,
                    true,
                    self.weights.order,
                    Some(&self.ws.d_argmax_m16),
                    Some(&self.ws.ws_top64_tmp),
                )?;
            } else {
                let row_bytes = (d_model as usize) * 4;
                let last_off = (m - 1) * row_bytes;
                self.ws.last_hid.copy_from_device_offset(&self.ws.x_res, last_off, row_bytes, &self.stream)?;
                rt_rmsnorm(
                    &self.stream,
                    &self.ws.last_hid,
                    Some(&self.weights.output_norm),
                    &self.ws.last_hid,
                    1,
                    d_model,
                    hp.rms_eps,
                )?;
                self.run_linear(&self.weights.output_head, &self.ws.last_hid, &self.ws.logits, 1, false)?;
                rt_logit_softcap_argmax(
                    &self.stream,
                    &self.ws.logits,
                    hp.vocab_size as i32,
                    hp.logit_scale,
                    hp.logit_softcap,
                    self.weights.order,
                    Some(&self.ws.d_argmax),
                )?;
            }
        }
        Ok(())
    }

    /// Ensure prefix reuse across BOTH active GPU slot and parked DDR4 slots!
    /// Returns `(cached_prefix_len, park_ms, restore_ms)`.
    pub fn prepare_slot_for_prompt(
        &mut self,
        slot_id: &str,
        prompt_tokens: &[u32],
    ) -> Result<(usize, f64, f64)> {
        self.kv.evict_expired();

        match self.kv.plan(slot_id, prompt_tokens) {
            SlotPlan::Continue(len) => {
                self.kv.rewind_active(len);
                self.kv.active_slot_id = slot_id.to_string();
                Ok((len, 0.0, 0.0))
            }
            SlotPlan::Restore { id, len, park } => {
                let park_ms = if park { self.park_active(Some(&id))? } else { 0.0 };
                let restore_ms = self.kv.restore_slot(&id, self.dflash.as_mut(), &self.stream)?;
                self.kv.rewind_active(len);
                Ok((len, park_ms, restore_ms))
            }
            SlotPlan::ParkAndStart => {
                let park_ms = self.park_active(None)?;
                self.kv.clear_active();
                self.kv.active_slot_id = slot_id.to_string();
                Ok((0, park_ms, 0.0))
            }
        }
    }

    fn park_active(&mut self, keep: Option<&str>) -> Result<f64> {
        let id = self.kv.active_slot_id.clone();
        self.kv.park_active(&id, keep, self.dflash.as_ref(), &self.stream)
    }

    /// Feed the residual streams of the `rows` rows just computed to the drafter. Call it before they are added to the
    /// active tokens: if it fails, neither the drafter nor the next request may count on them.
    fn inject_solo_taps(&mut self, rows: usize) -> Result<()> {
        let Some(df) = self.dflash.as_mut() else { return Ok(()) };
        let first = self.kv.before_taps(rows, df.ring_size);
        df.set_slot_valid_start(0, first);
        let pos = self.kv.seq_len();
        let done = df.inject_taps_slot(0, &self.stream, &self.cublas, pos, rows, &self.ws.ws_wtmp, self.opts.use_cuda_graphs);
        if done.is_err() {
            self.kv.forget_taps();
        }
        done
    }

    fn vision_cache_get(&mut self, key: VisionCacheKey) -> Option<Vec<EncodedMediaChunk>> {
        if let Some(pos) = self.vision_cache.iter().position(|(k, _)| *k == key) {
            let entry = self.vision_cache.remove(pos).unwrap();
            let cloned = entry.1.clone();
            self.vision_cache.push_back(entry);
            return Some(cloned);
        }
        None
    }

    fn combined_vision_cache_bytes(&self) -> usize {
        let mut seen_arcs: HashSet<usize> = HashSet::new();
        let mut total = 0usize;
        for (_, chunks) in &self.vision_cache {
            for c in chunks {
                let ptr = Arc::as_ptr(&c.embeddings) as usize;
                if seen_arcs.insert(ptr) {
                    total += c.embeddings.len() * 4;
                }
            }
        }
        for (_, pages) in &self.pdf_doc_cache {
            for p in pages {
                match p {
                    PdfPageContent::DigitalText { text, .. } => total += text.len(),
                    PdfPageContent::EncodedImage { chunk, .. } => {
                        let ptr = Arc::as_ptr(&chunk.embeddings) as usize;
                        if seen_arcs.insert(ptr) {
                            total += chunk.embeddings.len() * 4;
                        }
                    }
                }
            }
        }
        total
    }

    fn vision_cache_put(&mut self, key: VisionCacheKey, chunks: Vec<EncodedMediaChunk>) {
        const MAX_ENTRIES: usize = 64;
        let max_bytes = self.opts.vision_cache_mb.max(256) * 1024 * 1024;
        let new_bytes: usize = chunks.iter().map(|c| c.embeddings.len() * 4).sum();
        if new_bytes > max_bytes {
            return;
        }
        if let Some(pos) = self.vision_cache.iter().position(|(k, _)| *k == key) {
            self.vision_cache.remove(pos);
        }
        while self.vision_cache.len() >= MAX_ENTRIES
            || self.combined_vision_cache_bytes() + new_bytes > max_bytes
        {
            if self.vision_cache.pop_front().is_some() {
                continue;
            }
            if self.pdf_doc_cache.pop_front().is_none() {
                break;
            }
        }
        self.vision_cache.push_back((key, chunks));
    }

    fn pdf_doc_cache_get(&mut self, key: PdfDocCacheKey) -> Option<Vec<PdfPageContent>> {
        if let Some(pos) = self.pdf_doc_cache.iter().position(|(k, _)| *k == key) {
            let entry = self.pdf_doc_cache.remove(pos).unwrap();
            let cloned = entry.1.clone();
            self.pdf_doc_cache.push_back(entry);
            return Some(cloned);
        }
        None
    }

    fn pdf_doc_cache_put(&mut self, key: PdfDocCacheKey, pages: Vec<PdfPageContent>) {
        const MAX_DOCS: usize = 8;
        let max_bytes = self.opts.vision_cache_mb.max(256) * 1024 * 1024;
        let new_bytes: usize = pages
            .iter()
            .map(|p| match p {
                PdfPageContent::DigitalText { text, .. } => text.len(),
                PdfPageContent::EncodedImage { chunk, .. } => chunk.embeddings.len() * 4,
            })
            .sum();
        if new_bytes > max_bytes {
            return;
        }
        if let Some(pos) = self.pdf_doc_cache.iter().position(|(k, _)| *k == key) {
            self.pdf_doc_cache.remove(pos);
        }
        while self.pdf_doc_cache.len() >= MAX_DOCS
            || self.combined_vision_cache_bytes() + new_bytes > max_bytes
        {
            if self.pdf_doc_cache.pop_front().is_some() {
                continue;
            }
            if self.vision_cache.pop_front().is_none() {
                break;
            }
        }
        self.pdf_doc_cache.push_back((key, pages));
    }

    /// Let the picture encoder keep layers in the part of the text cache that `pool` doesn't need.
    /// Everything else that writes to the cache must then go through `pool`.
    pub fn share_cache_with_vision(&self, pool: &mut crate::paged_kv::PagedKvPool) -> Result<()> {
        self.vision.as_ref().map_or(Ok(()), |v| v.use_text_cache(&self.kv, pool))
    }

    /// Let it borrow what is free now.
    pub fn lend_to_vision(&self, pool: &mut crate::paged_kv::PagedKvPool) {
        if let Some(v) = &self.vision { v.borrow_pages(pool); }
    }

    /// Bring one more of its layers to the GPU ahead of the next picture. Returns false if there is none left.
    pub fn load_vision_layer(&self) -> bool {
        self.vision.as_ref().is_some_and(|v| v.load_layer(&self.kv, &self.stream).unwrap_or_else(|e| {
            eprintln!("[glimmer-vision] Could not bring a layer to the GPU ahead of time: {e:#}");
            false
        }))
    }

    /// Encode a decoded still image with the GPU-streamed 50L ViT, backed by an in-RAM LRU cache
    /// (0 ms on repeat and multi-turn requests).
    pub fn encode_image(&mut self, img: &DecodedImage) -> Result<EncodedMediaChunk> {
        let max_toks = self
            .vision
            .as_ref()
            .context("mmproj vision encoder not loaded in model_dir")?
            .image_max_tokens as u32;
        let key = VisionCacheKey {
            content_hash: img.source_hash,
            is_video: false,
            param0: max_toks,
            param1: 0,
        };
        if let Some(mut hit) = self.vision_cache_get(key) {
            let chunk = hit.remove(0);
            eprintln!(
                "[glimmer-vision] Cache HIT image ({} tokens, 0.0 ms encode)",
                chunk.n_tokens
            );
            return Ok(chunk);
        }
        let vis = self.vision.as_ref().unwrap();
        let chunk = vis.encode_rgb_image(
            &img.rgb,
            img.width,
            img.height,
            img.source_hash as u64,
            &self.stream,
            &self.cublas,
            &self.ws.ws_wtmp,
            &self.kv,
        )?;
        self.vision_cache_put(key, vec![chunk.clone()]);
        Ok(chunk)
    }

    /// Encode a live push-stream RGB8 frame (or 2-frame temporal pair) with an explicit vision token
    /// budget (`64..=4096`), reusing the DDR4 vision LRU cache & GPU-streamed 50L ViT (0 MiB extra VRAM!).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_stream_rgb(
        &mut self,
        raw_rgb: &[u8],
        prev_rgb: Option<&[u8]>,
        orig_w: u32,
        orig_h: u32,
        content_hash: u64,
        max_tokens: usize,
        temporal_pair: bool,
        time_s: f64,
    ) -> Result<EncodedMediaChunk> {
        let vis_max = self
            .vision
            .as_ref()
            .context("mmproj vision encoder not loaded in model_dir")?
            .image_max_tokens;
        let capped = max_tokens.clamp(64, vis_max);
        let use_pair = temporal_pair && prev_rgb.is_some_and(|p| p.len() == raw_rgb.len());
        let pair_prev = if use_pair { prev_rgb } else { None };
        let cur_h128 = hash_bytes_128(raw_rgb);
        let prev_h128 = pair_prev.map(hash_bytes_128).unwrap_or(0);
        let key = VisionCacheKey {
            content_hash: compute_media_identity(
                use_pair, prev_h128, cur_h128, orig_w, orig_h, 0, 0, capped, 0,
            ),
            is_video: use_pair,
            param0: capped as u32,
            param1: (orig_w & 0xFFFF) | ((orig_h & 0xFFFF) << 16),
        };
        if let Some(mut hit) = self.vision_cache_get(key) {
            let mut chunk = hit.remove(0);
            chunk.time_s = time_s;
            return Ok(chunk);
        }
        let vis = self.vision.as_ref().unwrap();
        let chunk = vis.encode_rgb_image_budget(
            raw_rgb,
            pair_prev,
            orig_w,
            orig_h,
            content_hash,
            capped,
            use_pair,
            time_s,
            &self.stream,
            &self.cublas,
            &self.ws.ws_wtmp,
            &self.kv,
        )?;
        self.vision_cache_put(key, vec![chunk.clone()]);
        Ok(chunk)
    }

    /// Encode a video (MP4/WebM/MOV/MKV via ffmpeg) into 2-frame temporal chunks using GPU-streamed ViT,
    /// with optional scene-change + periodic keyframe hybrid sampling for long videos, backed by DDR4 LRU cache!
    pub fn encode_video_bytes(
        &mut self,
        bytes: &[u8],
        max_frames: usize,
        target_fps: f32,
        scene_threshold: f32,
    ) -> Result<Vec<EncodedMediaChunk>> {
        ensure!(self.vision.is_some(), "mmproj vision encoder not loaded in model_dir");
        let key = VisionCacheKey {
            content_hash: hash_bytes_128(bytes),
            is_video: true,
            param0: max_frames as u32,
            param1: ((target_fps * 1000.0).round() as u32)
                ^ (((scene_threshold * 1000.0).round() as u32).wrapping_shl(16)),
        };
        if let Some(hit) = self.vision_cache_get(key) {
            let total_toks: usize = hit.iter().map(|c| c.n_tokens).sum();
            eprintln!(
                "[glimmer-vision] Cache HIT video ({} chunks, {} tokens, 0.0 ms encode)",
                hit.len(),
                total_toks
            );
            return Ok(hit);
        }
        let vis = self.vision.as_ref().unwrap();
        let chunks = vis.encode_video_bytes(
            bytes,
            max_frames,
            target_fps,
            scene_threshold,
            &self.stream,
            &self.cublas,
            &self.ws.ws_wtmp,
            &self.kv,
        )?;
        self.vision_cache_put(key, chunks.clone());
        Ok(chunks)
    }

    /// Encode pre-extracted CPU video frames (`ExtractedVideoFrames`, produced off the GPU scheduler thread)
    /// into 2-frame temporal chunks backed by DDR4 LRU cache, checking `cancel` between ViT batches!
    pub fn encode_extracted_video_frames(
        &mut self,
        video_hash: u128,
        max_frames: usize,
        target_fps: f32,
        scene_threshold: f32,
        extracted: &ExtractedVideoFrames,
        ctl: &MediaControl,
    ) -> Result<Vec<EncodedMediaChunk>> {
        ensure!(self.vision.is_some(), "mmproj vision encoder not loaded in model_dir");
        let key = VisionCacheKey {
            content_hash: video_hash,
            is_video: true,
            param0: max_frames as u32,
            param1: ((target_fps * 1000.0).round() as u32)
                ^ (((scene_threshold * 1000.0).round() as u32).wrapping_shl(16)),
        };
        if let Some(hit) = self.vision_cache_get(key) {
            let total_toks: usize = hit.iter().map(|c| c.n_tokens).sum();
            eprintln!(
                "[glimmer-vision] Cache HIT video ({} chunks, {} tokens, 0.0 ms encode)",
                hit.len(),
                total_toks
            );
            return Ok(hit);
        }
        let vis = self.vision.as_ref().unwrap();
        let chunks = vis.encode_extracted_video_frames(
            extracted,
            &self.stream,
            &self.cublas,
            &self.ws.ws_wtmp,
            &self.kv,
            ctl,
        )?;
        self.vision_cache_put(key, chunks.clone());
        Ok(chunks)
    }

    fn pdf_key(&self, pdf_hash: u128, max_pages: usize, dpi: u32) -> PdfDocCacheKey {
        let max_toks = self
            .vision
            .as_ref()
            .map(|v| v.image_max_tokens as u32)
            .unwrap_or(4096);
        PdfDocCacheKey {
            pdf_hash,
            max_pages: max_pages as u32,
            dpi,
            max_toks,
        }
    }

    pub fn cached_pdf(&mut self, hash: u128, max: usize, dpi: u32) -> Option<Vec<PdfPageContent>> {
        self.pdf_doc_cache_get(self.pdf_key(hash, max, dpi))
    }

    pub fn cache_complete_pdf(&mut self, hash: u128, max: usize, dpi: u32, pages: Vec<PdfPageContent>) {
        self.pdf_doc_cache_put(self.pdf_key(hash, max, dpi), pages);
    }

    // The blocking ingest worker submits one raster at a time. No raw document lives on the GPU queue.
    pub fn encode_pdf_page(&mut self, item: PdfPageRaw, dpi: u32) -> Result<PdfPageContent> {
        let max_toks = self.pdf_key(0, 0, dpi).max_toks;
        match item {
            PdfPageRaw::DigitalText { page, text } => {
                Ok(PdfPageContent::DigitalText { page, text })
            }
            PdfPageRaw::RasterRgb { page, rgb, w, h, hash } => {
                ensure!(self.vision.is_some(), "mmproj vision encoder not loaded for scanned PDF page {page}");
                let key = VisionCacheKey {
                    content_hash: compute_media_identity(
                        false, 0, hash_bytes_128(&rgb), w, h, 0, 0, max_toks as usize, 0,
                    ),
                    is_video: false,
                    param0: max_toks,
                    param1: (w & 0xFFFF) | ((dpi & 0xFFFF) << 16),
                };
                let chunk = if let Some(mut hit) = self.vision_cache_get(key) {
                    let c = hit.remove(0);
                    eprintln!(
                        "[glimmer-vision] Cache HIT PDF page {page} ({} tokens, 0.0 ms encode)",
                        c.n_tokens
                    );
                    c
                } else {
                    let vis = self.vision.as_ref().unwrap();
                    let c = vis.encode_rgb_image(
                        &rgb, w, h, hash, &self.stream, &self.cublas, &self.ws.ws_wtmp, &self.kv,
                    )?;
                    self.vision_cache_put(key, vec![c.clone()]);
                    c
                };
                Ok(PdfPageContent::EncodedImage { page, chunk })
            }
        }
    }

    pub fn encode_pdf_raw_pages(
        &mut self, hash: u128, max: usize, dpi: u32, raw: Vec<PdfPageRaw>, ctl: &MediaControl,
    ) -> Result<Vec<PdfPageContent>> {
        if let Some(hit) = self.cached_pdf(hash, max, dpi) { return Ok(hit); }
        let mut pages = Vec::with_capacity(raw.len());
        for item in raw {
            ctl.checkpoint()?;
            pages.push(self.encode_pdf_page(item, dpi)?);
        }
        ensure!(!pages.is_empty(), "PDF yielded 0 pages");
        self.cache_complete_pdf(hash, max, dpi, pages.clone());
        Ok(pages)
    }

    /// Replace every `<|patch|>` (`200092`) / `<|video|>` (`200091`) placeholder token in `raw_tokens`
    /// with `chunk.n_tokens` deterministic synthetic vision IDs (`>= 0x8000_0000`) mapped zero-copy to
    /// `(Arc<Vec<f32>>, offset)` PLUS exact 128-bit `MediaSpanIdentity` spans for collision-free KV prefix reuse!
    pub fn expand_multimodal_tokens_ex(
        raw_tokens: &[u32],
        chunks: &[EncodedMediaChunk],
    ) -> Result<(Vec<u32>, VisionEmbeddingMap, Vec<MediaSpanIdentity>)> {
        if chunks.is_empty() {
            return Ok((raw_tokens.to_vec(), HashMap::new(), Vec::new()));
        }
        let mut expanded =
            Vec::with_capacity(raw_tokens.len() + chunks.iter().map(|c| c.n_tokens).sum::<usize>());
        let mut vision_map: VisionEmbeddingMap = HashMap::new();
        let mut media_spans: Vec<MediaSpanIdentity> = Vec::with_capacity(chunks.len());
        let mut c_idx = 0usize;

        for &tok in raw_tokens {
            if tok == IMAGE_PATCH_ID || tok == VIDEO_PATCH_ID {
                ensure!(
                    c_idx < chunks.len(),
                    "more media placeholders than encoded chunks ({c_idx} >= {})",
                    chunks.len()
                );
                let chunk = &chunks[c_idx];
                c_idx += 1;
                let start_pos = expanded.len();
                let dim = chunk.embeddings.len() / chunk.n_tokens.max(1);
                let id_lo = chunk.identity as u64;
                let id_hi = (chunk.identity >> 64) as u64;
                let seed32 = (id_lo as u32)
                    ^ ((id_lo >> 32) as u32)
                    ^ (id_hi as u32).rotate_left(7)
                    ^ ((id_hi >> 32) as u32).rotate_left(19);
                media_spans.push(MediaSpanIdentity {
                    start_pos,
                    n_tokens: chunk.n_tokens,
                    identity: chunk.identity,
                });
                for i in 0..chunk.n_tokens {
                    let mut sid = 0x8000_0000u32
                        | ((seed32 ^ (i as u32).wrapping_mul(0x9E37_79B1)) & 0x7FFF_FFFF);
                    while vision_map.contains_key(&sid) {
                        sid = 0x8000_0000u32 | (sid.wrapping_add(1) & 0x7FFF_FFFF);
                    }
                    vision_map.insert(sid, (Arc::clone(&chunk.embeddings), i * dim));
                    expanded.push(sid);
                }
            } else {
                expanded.push(tok);
            }
        }
        if c_idx != chunks.len() {
            bail!(
                "media placeholder count mismatch: consumed {c_idx} chunks, had {}",
                chunks.len()
            );
        }
        Ok((expanded, vision_map, media_spans))
    }

    pub fn expand_multimodal_tokens(
        raw_tokens: &[u32],
        chunks: &[EncodedMediaChunk],
    ) -> Result<(Vec<u32>, VisionEmbeddingMap)> {
        let (expanded, vmap, _) = Self::expand_multimodal_tokens_ex(raw_tokens, chunks)?;
        Ok((expanded, vmap))
    }

    /// Prefill `tokens` starting at `self.kv.seq_len()` in `ubatch` chunks, computing logits on final token.
    pub fn prefill_tokens(&mut self, new_tokens: &[u32]) -> Result<f64> {
        self.prefill_tokens_with_vision(new_tokens, None, false, false, None)
    }

    /// Prefill text and/or synthetic vision tokens (`>= 0x8000_0000` resolved from `vision_map`).
    pub fn prefill_tokens_with_vision(
        &mut self,
        new_tokens: &[u32],
        vision_map: Option<&VisionEmbeddingMap>,
        abl_on: bool,
        eval_abl_gate: bool,
        cancel: Option<&AtomicBool>,
    ) -> Result<f64> {
        ensure!(!new_tokens.is_empty(), "prefill_tokens called with empty slice");
        let total_end = self.kv.seq_len() + new_tokens.len();
        let t0 = Instant::now();

        let mut off = 0usize;
        while off < new_tokens.len() {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                bail!("request cancelled during prefill");
            }
            let chunk_len = (new_tokens.len() - off).min(self.opts.ubatch);
            let is_last = off + chunk_len == new_tokens.len();
            let start_pos = self.kv.seq_len();
            ensure!(
                start_pos + chunk_len <= self.kv.max_ctx,
                "context length {} exceeds max_ctx {}",
                start_pos + chunk_len,
                self.kv.max_ctx
            );

            self.kv.before_write(chunk_len);
            // Parallel CPU embedding into pinned DDR4 + async 25 GB/s H2D (overlaps with previous chunk's GPU layers!)
            self.upload_embeddings(&new_tokens[off..off + chunk_len], vision_map, chunk_len)?;

            let use_tc_v2 = (start_pos + chunk_len) > 32_768;
            // Only tap & inject into DFlash 2 for chunks inside its sliding window of the prompt end!
            let need_taps = self.opts.use_dflash
                && self.dflash.as_ref().is_some_and(|df| drafter_needs(start_pos + chunk_len, total_end, df.swa_window));
            self.record_forward(
                chunk_len,
                start_pos,
                false,
                use_tc_v2,
                is_last,
                need_taps,
                false,
                abl_on,
                is_last && eval_abl_gate,
            )?;
            if need_taps {
                self.inject_solo_taps(chunk_len)?;
            }
            self.kv.active_tokens.extend_from_slice(&new_tokens[off..off + chunk_len]);
            off += chunk_len;
        }
        self.stream.sync()?;
        Ok(t0.elapsed().as_secs_f64() * 1000.0)
    }

    /// Batched target verification step (`1 <= M <= 16`) for DFlash 2 speculative decoding!
    /// Records all 5 residual taps into `df.ws_taps` and computes softcapped logits + argmax for all `M` rows.
    /// Uses a full 52-layer CUDA Graph when `M == 16` (separate graphs for plain vs ABL active!).
    fn verify_batch(&mut self, tokens: &[u32], abl_on: bool) -> Result<()> {
        let m = tokens.len();
        ensure!(m >= 1 && m <= 16, "verify_batch requires 1..=16 tokens, got {m}");
        let pos = self.kv.seq_len();
        ensure!(pos + m <= self.kv.max_ctx, "context length {} exceeds max_ctx {}", pos + m, self.kv.max_ctx);
        self.kv.before_write(m);

        self.upload_embeddings(tokens, None, m)?;
        let use_tc_v2 = (pos + m) > 32_768;

        if self.opts.use_cuda_graphs && m == 16 && self.dflash.is_some() {
            let pos_i32 = pos as i32;
            self.ws.d_pos.copy_from_host(&pos_i32.to_le_bytes(), &self.stream)?;
            if abl_on {
                if self.verify_graph_16_abl.is_none() {
                    self.stream.sync()?;
                    let exec = CudaGraphExec::capture(&self.stream, || {
                        self.record_forward(16, 0, true, false, true, true, true, true, false)
                    })?;
                    self.verify_graph_16_abl = Some(exec);
                }
                self.verify_graph_16_abl.as_ref().unwrap().launch(&self.stream)?;
            } else {
                if self.verify_graph_16.is_none() {
                    self.stream.sync()?;
                    let exec = CudaGraphExec::capture(&self.stream, || {
                        self.record_forward(16, 0, true, false, true, true, true, false, false)
                    })?;
                    self.verify_graph_16 = Some(exec);
                }
                self.verify_graph_16.as_ref().unwrap().launch(&self.stream)?;
            }
        } else {
            self.record_forward(m, pos, false, use_tc_v2, true, self.dflash.is_some(), true, abl_on, false)?;
        }
        Ok(())
    }

    /// Single-token decode step (`M = 1`) using captured full-model CUDA Graphs!
    pub fn decode_one(&mut self, token: u32, abl_on: bool) -> Result<()> {
        let pos = self.kv.seq_len();
        ensure!(pos < self.kv.max_ctx, "context length {pos} reached max_ctx {}", self.kv.max_ctx);
        self.kv.before_write(1);

        // 1. CPU embed single token into pinned DDR4 + write GPU `d_pos` (4 bytes)
        self.upload_embeddings(&[token], None, 1)?;
        let pos_i32 = pos as i32;
        self.ws.d_pos.copy_from_host(&pos_i32.to_le_bytes(), &self.stream)?;

        let use_tc_v2 = (pos + 1) > 32_768;
        if self.opts.use_cuda_graphs && !self.dflash_active() && !abl_on {
            // Lazily capture short (<=32K) or long (>32K) 52-layer CUDA Graph on first call!
            let graph_slot = if use_tc_v2 {
                &mut self.decode_graph_long
            } else {
                &mut self.decode_graph_short
            };
            if graph_slot.is_none() {
                self.stream.sync()?;
                let exec = CudaGraphExec::capture(&self.stream, || {
                    self.record_forward(1, 0, true, use_tc_v2, true, false, false, false, false)
                })?;
                if use_tc_v2 {
                    self.decode_graph_long = Some(exec);
                } else {
                    self.decode_graph_short = Some(exec);
                }
            }
            let exec = if use_tc_v2 {
                self.decode_graph_long.as_ref().unwrap()
            } else {
                self.decode_graph_short.as_ref().unwrap()
            };
            exec.launch(&self.stream)?;
        } else {
            let need_taps = self.dflash_active();
            self.record_forward(1, pos, false, use_tc_v2, true, need_taps, false, abl_on, false)?;
            if need_taps {
                self.inject_solo_taps(1)?;
            }
        }

        self.kv.active_tokens.push(token);
        Ok(())
    }

    /// Sample the next token from `ws.logits`. The GPU's argmax or Top-64 decides if it can; otherwise the
    /// complete scores do, so that penalties, bias and guards always apply before the top-k cut.
    fn sample_next_with_state(
        &mut self,
        params: &SampleParams,
        rng_state: &mut u64,
        counts: &HashMap<u32, u32>,
        guards: Option<&SamplingGuards>,
        logit_bias: Option<&HashMap<u32, f32>>,
    ) -> Result<u32> {
        let vocab = self.weights.hparams.vocab_size;
        let has_pen = params.has_penalties() && !counts.is_empty();
        let has_bias = logit_bias.is_some_and(|b| !b.is_empty());
        let need_full_host = has_pen
            || has_bias
            || (params.temperature > 0.0 && (params.top_k == 0 || params.top_k > 64));

        if !need_full_host {
            if params.temperature <= 0.0 {
                let mut id_bytes = [0u8; 4];
                self.ws.d_argmax.copy_to_host(&mut id_bytes, &self.stream)?;
                self.stream.sync()?;
                let id = u32::from_le_bytes(id_bytes);
                if guards.is_none_or(|g| g.allows_token(id, &self.tokenizer)) {
                    return Ok(id);
                }
                return self.sample_prefill_row(params, rng_state, counts, guards, logit_bias);
            }
            rt_batch_top64(
                &self.stream,
                &self.ws.logits,
                1,
                vocab as i32,
                self.weights.order,
                &self.ws.d_top64_ids,
                &self.ws.d_top64_vals,
                &self.ws.ws_top64_tmp,
            )?;
            let id_bytes = unsafe {
                std::slice::from_raw_parts_mut(self.host_top64_ids.as_mut_ptr() as *mut u8, 64 * 4)
            };
            self.ws.d_top64_ids.copy_to_host(id_bytes, &self.stream)?;
            self.ws.d_top64_vals.copy_to_f32(&mut self.host_top64_vals[..64], &self.stream)?;
            self.stream.sync()?;
            if let Some(dist) =
                dist_from_top64(&self.host_top64_ids[..64], &self.host_top64_vals[..64], params, guards, &self.tokenizer)
            {
                return Ok(params.draw(&dist, rng_state));
            }
        }
        self.sample_prefill_row(params, rng_state, counts, guards, logit_bias)
    }

    /// Sample from the complete scores in `ws.logits`.
    fn sample_prefill_row(
        &mut self,
        params: &SampleParams,
        rng_state: &mut u64,
        counts: &HashMap<u32, u32>,
        guards: Option<&SamplingGuards>,
        logit_bias: Option<&HashMap<u32, f32>>,
    ) -> Result<u32> {
        self.ws.logits.copy_to_f32(&mut self.host_logits_buf, &self.stream)?;
        self.stream.sync()?;
        self.unpermute_host_logits_buf();
        Ok(sample_host_logits_row(
            &mut self.host_logits_buf,
            params,
            rng_state,
            counts,
            guards,
            logit_bias,
            &self.tokenizer,
        ))
    }

    /// The complete scores behind the last token of `generate`, if it decoded without drafts.
    pub fn last_scores(&mut self) -> Result<&[f32]> {
        self.ws.logits.copy_to_f32(&mut self.host_logits_buf, &self.stream)?;
        self.stream.sync()?;
        self.unpermute_host_logits_buf();
        Ok(&self.host_logits_buf)
    }

    pub fn sample_next(&mut self, params: &SampleParams, rng_state: &mut u64) -> Result<u32> {
        let empty = HashMap::new();
        self.sample_next_with_state(params, rng_state, &empty, None, None)
    }

    // -------------------------------------------------------------------------
    // Unified Paged Mode: Continuous Batching (1..=16) + Paged DFlash 2 (B = 1..=4)
    // -------------------------------------------------------------------------

    // Profiling deliberately waits for compaction and tap injection. Normal serving stays asynchronous.
    fn start_verify(&self) -> Result<Instant> {
        if let Some((begin, _)) = &self.verify_timer { begin.record(&self.stream)?; }
        Ok(Instant::now())
    }

    fn verify_ms(&self, start: Instant) -> Result<f64> {
        if let Some((begin, end)) = &self.verify_timer {
            end.record(&self.stream)?;
            return begin.elapsed_ms(end);
        }
        Ok(start.elapsed().as_secs_f64() * 1000.0)
    }

    // Graph stride is fixed at engine creation. Eager packed uploads invalidate every row.
    fn upload_resident_table(&mut self, row: usize, bt: &[i32]) -> Result<()> {
        ensure!(bt.len() <= self.ws.graph_stride && row < 16, "invalid resident block table");
        if !self.resident_bt_valid {
            for c in &mut self.resident_bt_cache { c.clear(); }
            self.resident_bt_valid = true;
        }
        let old = &mut self.resident_bt_cache[row];
        if old.as_slice() == bt { return Ok(()); }
        let start = if bt.starts_with(old) { old.len() } else { 0 };
        let changed = &bt[start..];
        let bytes = unsafe { std::slice::from_raw_parts(changed.as_ptr().cast::<u8>(), std::mem::size_of_val(changed)) };
        let offset = (row * self.ws.graph_stride + start) * 4;
        if let Err(e) = self.ws.d_batch_bt.copy_from_host_at(offset, bytes, &self.stream) {
            self.resident_bt_valid = false;
            return Err(e);
        }
        old.truncate(start);
        old.extend_from_slice(changed);
        Ok(())
    }

    fn upload_solo_table(&mut self, bt: &[i32]) -> Result<()> {
        if self.solo_resident && bt.len() <= self.ws.graph_stride {
            return self.upload_resident_table(0, bt);
        }
        self.resident_bt_valid = false;
        let bytes = unsafe { std::slice::from_raw_parts(bt.as_ptr().cast::<u8>(), std::mem::size_of_val(bt)) };
        self.ws.d_batch_bt.copy_from_host(bytes, &self.stream)
    }

    /// Prefill one chunk (`1..=ubatch` tokens) of a single sequence into its assigned `swa_slot`
    /// and Paged Global KV `block_table` starting at `start_pos`!
    /// When `record_taps = true`, taps the 5 DFlash 2 layers and injects them into `df_slot`!
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_chunk_paged(
        &mut self,
        swa_slot: usize,
        block_table: &[i32],
        start_pos: usize,
        chunk_tokens: &[u32],
        vision_map: Option<&VisionEmbeddingMap>,
        compute_logits: bool,
        record_taps: bool,
        df_slot: usize,
        abl_on: bool,
        eval_abl_gate: bool,
    ) -> Result<()> {
        let m = chunk_tokens.len();
        ensure!(m >= 1 && m <= self.opts.ubatch, "paged chunk len {m} out of range 1..={}", self.opts.ubatch);
        ensure!(swa_slot < self.kv.max_batch, "swa_slot {swa_slot} >= max_batch {}", self.kv.max_batch);
        ensure_reserved(block_table, start_pos, m, self.kv.max_ctx)?;

        self.upload_embeddings(chunk_tokens, vision_map, m)?;
        self.upload_solo_table(block_table)?;

        let hp = &self.weights.hparams;
        let d_model = hp.d_model;
        let d_i32 = d_model as i32;
        let m_i32 = m as i32;

        rt_rmsnorm(&self.stream, &self.ws.x_in, None, &self.ws.x_res, m_i32, d_i32, hp.rms_eps)?;

        for (il, layer) in self.weights.layers.iter().enumerate() {
            if il == hp.n_layers * 9 / 10 {
                self.ev_tail.record(&self.stream)?;
            }
            if record_taps {
                if let Some(ref df) = self.dflash {
                    if let Some(tidx) = df.tap_index(il) {
                        df.record_tap(&self.stream, &self.ws.x_res, m, tidx)?;
                    }
                }
            }
            if eval_abl_gate {
                if let Some(ref abl) = self.abl {
                    for (gi, g) in abl.gates.iter().enumerate() {
                        if g.layer == il {
                            rt_abl_gate_dot(
                                &self.stream, &self.ws.x_res, m - 1, &g.w,
                                &abl.d_gate_scores, gi as i32, d_i32, g.bias,
                            )?;
                        }
                    }
                }
            }

            rt_rmsnorm(&self.stream, &self.ws.x_res, Some(&layer.attn_norm), &self.ws.x_norm, m_i32, d_i32, hp.rms_eps)?;
            self.run_attn_qkv_gate_fork(layer, m_i32, || {
                rt_qk_norm_rope(
                    &self.stream, &self.ws.q, &self.ws.k, &layer.attn_q_norm, &layer.attn_k_norm,
                    start_pos as i32, None, m_i32, layer.is_swa, hp.rope_base, hp.rms_eps,
                )?;
                match &self.kv.layers[il] {
                    LayerKv::Swa(s) => self.dispatch_swa_single(s, swa_slot, start_pos as i32, None, m_i32),
                    LayerKv::Global(g) if self.split_prefill && start_pos >= 8192 && (17..=128).contains(&m) => {
                        rt_global_verify_q4_paged(
                            &self.stream, &self.ws.q, &self.ws.k, &self.ws.v,
                            &g.k_qs, &g.k_sc, &g.v_qs, &g.v_sc, &self.ws.d_batch_bt,
                            &self.ws.part_o, &self.ws.part_m, &self.ws.part_l, &self.ws.attn_out,
                            start_pos as i32, None, m_i32, self.kv.max_ctx as i32,
                        )
                    }
                    LayerKv::Global(g) => rt_global_prefill_q4_paged(
                        &self.stream, &self.ws.q, &self.ws.k, &self.ws.v,
                        &g.k_qs, &g.k_sc, &g.v_qs, &g.v_sc,
                        &self.ws.d_batch_bt, &self.ws.attn_out, start_pos as i32, m_i32, self.kv.max_ctx as i32,
                    ),
                }
            })?;

            let abl_proj = if abl_on {
                self.abl.as_ref().and_then(|a| a.layers.get(il)).and_then(|o| o.as_ref())
            } else {
                None
            };
            if let Some(proj) = abl_proj.filter(|p| p.s0 != 0.0) {
                rt_postnorm_abl_res_add(
                    &self.stream, &self.ws.branch, &layer.post_attn_norm, &self.ws.x_res, &proj.q,
                    &self.ws.x_res, m_i32, d_i32, proj.kk as i32, proj.k_stride as i32, proj.s0, hp.post_norm_eps,
                )?;
            } else {
                rt_postnorm_res_add(
                    &self.stream, &self.ws.branch, &layer.post_attn_norm, &self.ws.x_res,
                    &self.ws.x_res, m_i32, d_i32, hp.post_norm_eps,
                )?;
            }

            rt_rmsnorm(&self.stream, &self.ws.x_res, Some(&layer.ffn_norm), &self.ws.x_norm, m_i32, d_i32, hp.rms_eps)?;
            self.run_ffn_fork(layer, m_i32, true)?;

            if let Some(proj) = abl_proj.filter(|p| p.s1 != 0.0) {
                rt_postnorm_abl_res_add(
                    &self.stream, &self.ws.branch, &layer.post_ffn_norm, &self.ws.x_res, &proj.q,
                    &self.ws.x_res, m_i32, d_i32, proj.kk as i32, proj.k_stride as i32, proj.s1, hp.post_norm_eps,
                )?;
            } else {
                rt_postnorm_res_add(
                    &self.stream, &self.ws.branch, &layer.post_ffn_norm, &self.ws.x_res,
                    &self.ws.x_res, m_i32, d_i32, hp.post_norm_eps,
                )?;
            }
        }

        if record_taps {
            let use_cg = self.opts.use_cuda_graphs;
            if let Some(ref mut df) = self.dflash {
                df.inject_taps_slot(df_slot, &self.stream, &self.cublas, start_pos, m, &self.ws.ws_wtmp, use_cg)?;
            }
        }

        if compute_logits {
            let row_bytes = d_model * 4;
            self.ws.last_hid.copy_from_device_offset(&self.ws.x_res, (m - 1) * row_bytes, row_bytes, &self.stream)?;
            rt_rmsnorm(&self.stream, &self.ws.last_hid, Some(&self.weights.output_norm), &self.ws.last_hid, 1, d_i32, hp.rms_eps)?;
            self.run_linear(&self.weights.output_head, &self.ws.last_hid, &self.ws.logits, 1, false)?;
            rt_logit_softcap_argmax(
                &self.stream, &self.ws.logits, hp.vocab_size as i32, hp.logit_scale, hp.logit_softcap, self.weights.order, Some(&self.ws.d_argmax),
            )?;
        }
        Ok(())
    }

    /// Wait until the last prefill chunk is almost done. Queueing the next one then keeps the GPU busy
    /// without a break, while a request that arrives meanwhile still waits for little more than one chunk.
    pub fn wait_prefill_tail(&self) -> Result<()> {
        self.ev_tail.sync()
    }

    /// Record a 52-layer Paged DFlash 2 verification pass (`1 <= M <= 16`) on `swa_slot` + `ws.d_batch_bt`!
    /// Capturable in a CUDA Graph when `use_dpos = true` (`M == 16`), supporting both linear and DDTree!
    fn record_verify_paged(
        &self,
        swa_slot: usize,
        m: usize,
        start_pos: usize,
        use_dpos: bool,
        abl_on: bool,
        use_tree: bool,
    ) -> Result<()> {
        let hp = &self.weights.hparams;
        let d_model = hp.d_model as i32;
        let m_i32 = m as i32;
        let d_pos_opt = if use_dpos { Some(&self.ws.d_pos) } else { None };
        let d_slot_opt = if use_dpos && !self.kv.swa_q8 { Some(&self.ws.d_batch_slots) } else { None };
        let d_depths_opt = if use_tree { Some(&self.ws.d_tree_depths) } else { None };
        let d_masks_opt = if use_tree { Some(&self.ws.d_tree_masks) } else { None };

        rt_rmsnorm(&self.stream, &self.ws.x_in, None, &self.ws.x_res, m_i32, d_model, hp.rms_eps)?;

        for (il, layer) in self.weights.layers.iter().enumerate() {
            if let Some(ref df) = self.dflash {
                if let Some(tidx) = df.tap_index(il) {
                    df.record_tap(&self.stream, &self.ws.x_res, m, tidx)?;
                }
            }
            rt_rmsnorm(&self.stream, &self.ws.x_res, Some(&layer.attn_norm), &self.ws.x_norm, m_i32, d_model, hp.rms_eps)?;
            self.run_attn_qkv_gate_fork(layer, m_i32, || {
                rt_qk_norm_rope_tree(
                    &self.stream, &self.ws.q, &self.ws.k, &layer.attn_q_norm, &layer.attn_k_norm,
                    start_pos as i32, d_pos_opt, d_depths_opt, m_i32, layer.is_swa, hp.rope_base, hp.rms_eps,
                )?;
                match &self.kv.layers[il] {
                    LayerKv::Swa(s) => self.dispatch_swa_single_tree(
                        s, swa_slot, start_pos as i32, d_pos_opt, d_slot_opt, d_depths_opt, d_masks_opt, m_i32,
                    ),
                    LayerKv::Global(g) => rt_global_verify_q4_paged_tree(
                        &self.stream, &self.ws.q, &self.ws.k, &self.ws.v,
                        &g.k_qs, &g.k_sc, &g.v_qs, &g.v_sc,
                        &self.ws.d_batch_bt, &self.ws.part_o, &self.ws.part_m, &self.ws.part_l,
                        &self.ws.attn_out, start_pos as i32, d_pos_opt, d_masks_opt, m_i32, self.kv.max_ctx as i32,
                    ),
                }
            })?;

            let abl_proj = if abl_on {
                self.abl.as_ref().and_then(|a| a.layers.get(il)).and_then(|o| o.as_ref())
            } else {
                None
            };
            if let Some(proj) = abl_proj.filter(|p| p.s0 != 0.0) {
                rt_postnorm_abl_res_add(
                    &self.stream, &self.ws.branch, &layer.post_attn_norm, &self.ws.x_res, &proj.q,
                    &self.ws.x_res, m_i32, d_model, proj.kk as i32, proj.k_stride as i32, proj.s0, hp.post_norm_eps,
                )?;
            } else {
                rt_postnorm_res_add(
                    &self.stream, &self.ws.branch, &layer.post_attn_norm, &self.ws.x_res,
                    &self.ws.x_res, m_i32, d_model, hp.post_norm_eps,
                )?;
            }

            rt_rmsnorm(&self.stream, &self.ws.x_res, Some(&layer.ffn_norm), &self.ws.x_norm, m_i32, d_model, hp.rms_eps)?;
            self.run_ffn_fork(layer, m_i32, false)?;

            if let Some(proj) = abl_proj.filter(|p| p.s1 != 0.0) {
                rt_postnorm_abl_res_add(
                    &self.stream, &self.ws.branch, &layer.post_ffn_norm, &self.ws.x_res, &proj.q,
                    &self.ws.x_res, m_i32, d_model, proj.kk as i32, proj.k_stride as i32, proj.s1, hp.post_norm_eps,
                )?;
            } else {
                rt_postnorm_res_add(
                    &self.stream, &self.ws.branch, &layer.post_ffn_norm, &self.ws.x_res,
                    &self.ws.x_res, m_i32, d_model, hp.post_norm_eps,
                )?;
            }
        }

        rt_rmsnorm(&self.stream, &self.ws.x_res, Some(&self.weights.output_norm), &self.ws.verify_hids, m_i32, d_model, hp.rms_eps)?;
        match &self.weights.output_head {
            LinearWeight::Q6K { data, k, n } => {
                rt_q6k_gemm_m16(
                    &self.stream, &self.ws.verify_hids, data, &self.ws.logits_m16, &self.ws.ws_xr, m_i32, *k as i32, *n as i32,
                )?;
            }
            _ => self.run_linear(&self.weights.output_head, &self.ws.verify_hids, &self.ws.logits_m16, m_i32, false)?,
        }
        rt_batch_softcap_argmax(
            &self.stream, &self.ws.logits_m16, m_i32, hp.vocab_size as i32,
            hp.logit_scale, hp.logit_softcap, true, self.weights.order, Some(&self.ws.d_argmax_m16), Some(&self.ws.ws_top64_tmp),
        )?;
        Ok(())
    }

    /// Run the model over the draft tree of one reply. Node `j` gets row `j` and is stored at `pos + j`.
    fn run_draft_tree(&mut self, swa_slot: usize, block_table: &[i32], pos: usize, tree: &DraftTree, abl_on: bool) -> Result<Pass> {
        let m = tree.nodes.len();
        ensure_reserved(block_table, pos, m, self.kv.max_ctx)?;
        let batch: Vec<u32> = tree.nodes.iter().map(|n| n.token).collect();
        self.upload_embeddings(&batch, None, m)?;
        self.upload_solo_table(block_table)?;
        let dep_bytes = unsafe { std::slice::from_raw_parts(tree.depths.as_ptr() as *const u8, 16 * 4) };
        let msk_bytes = unsafe { std::slice::from_raw_parts(tree.masks.as_ptr() as *const u8, 16 * 4) };
        self.ws.d_tree_depths.copy_from_host(dep_bytes, &self.stream)?;
        self.ws.d_tree_masks.copy_from_host(msk_bytes, &self.stream)?;
        self.note_rows((0..m).map(|j| FedRow {
            slot: swa_slot, position: pos + tree.depths[j] as usize, token: batch[j], parent: tree_parent(tree.masks[j], j),
        }));

        let graph = self.opts.use_cuda_graphs && m == 16;
        if graph {
            let pos_i32 = pos as i32;
            let slot_i32 = swa_slot as i32;
            self.ws.d_pos.copy_from_host(&pos_i32.to_le_bytes(), &self.stream)?;
            self.ws.d_batch_slots.copy_from_host(&slot_i32.to_le_bytes(), &self.stream)?;
            let key = (0usize, abl_on, true);
            if !self.verify_paged_graphs.contains_key(&key) {
                self.stream.sync()?;
                let exec = CudaGraphExec::capture(&self.stream, || {
                    self.record_verify_paged(swa_slot, 16, 0, true, abl_on, true)
                })?;
                self.verify_paged_graphs.insert(key, exec);
            }
            self.verify_paged_graphs.get(&key).unwrap().launch(&self.stream)?;
        } else {
            self.record_verify_paged(swa_slot, m, pos, false, abl_on, true)?;
        }
        Ok(Pass { solo: true, tree: true, graph, own: m, launched: m })
    }

    /// The same for a chain: `batch` has the token that is due, and the drafts after it.
    fn run_draft_chain(&mut self, swa_slot: usize, block_table: &[i32], pos: usize, batch: &[u32], abl_on: bool) -> Result<Pass> {
        let m = batch.len();
        ensure_reserved(block_table, pos, m, self.kv.max_ctx)?;

        self.upload_embeddings(batch, None, m)?;
        self.upload_solo_table(block_table)?;
        self.note_rows((0..m).map(|j| FedRow { slot: swa_slot, position: pos + j, token: batch[j], parent: j.checked_sub(1) }));

        let graph = self.opts.use_cuda_graphs && m == 16;
        if graph {
            let pos_i32 = pos as i32;
            let slot_i32 = swa_slot as i32;
            self.ws.d_pos.copy_from_host(&pos_i32.to_le_bytes(), &self.stream)?;
            if !self.kv.swa_q8 {
                self.ws.d_batch_slots.copy_from_host(&slot_i32.to_le_bytes(), &self.stream)?;
            }
            let key = (if self.kv.swa_q8 { swa_slot } else { 0 }, abl_on, false);
            if !self.verify_paged_graphs.contains_key(&key) {
                self.stream.sync()?;
                let exec = CudaGraphExec::capture(&self.stream, || {
                    self.record_verify_paged(swa_slot, 16, 0, true, abl_on, false)
                })?;
                self.verify_paged_graphs.insert(key, exec);
            }
            self.verify_paged_graphs.get(&key).unwrap().launch(&self.stream)?;
        } else {
            self.record_verify_paged(swa_slot, m, pos, false, abl_on, false)?;
        }
        Ok(Pass { solo: true, tree: false, graph, own: m, launched: m })
    }

    /// The same for the trees of several replies in one pass. Without a graph, at least `least` rows run; the ones
    /// that nobody needs stay empty.
    fn run_draft_trees(&mut self, swa_slots: &[usize], block_tables: &[&[i32]], positions: &[usize], trees: &[DraftTree], least: usize, abl_on: bool)
        -> Result<Packed> {
        let b = trees.len();
        let mut row_offsets = Vec::with_capacity(b);
        let mut seq_lens = Vec::with_capacity(b);
        let mut pad_slots = [-1i32; 16];
        let mut pad_pos = [-1i32; 16];
        let mut pad_rope_pos = [-1i32; 16];
        let mut pad_tree_base = [0i32; 16];
        let mut pad_tree_masks = [1u32; 16];
        let mut row_bts: Vec<&[i32]> = Vec::with_capacity(16);
        let mut row_tokens = Vec::with_capacity(16);
        let mut total_rows = 0usize;
        let mut max_bt_len = 1usize;

        for s in 0..b {
            let start_r = total_rows;
            let len_s = trees[s].nodes.len();
            ensure!(total_rows + len_s <= 16, "batched dflash tree total rows > 16");
            ensure_reserved(block_tables[s], positions[s], len_s, self.kv.max_ctx)?;
            row_offsets.push(start_r);
            seq_lens.push(len_s);
            max_bt_len = max_bt_len.max(block_tables[s].len());
            for (j, node) in trees[s].nodes.iter().enumerate() {
                let r = start_r + j;
                row_tokens.push(node.token);
                pad_slots[r] = swa_slots[s] as i32;
                let p = (positions[s] + j) as i32;
                pad_pos[r] = p;
                pad_rope_pos[r] = (positions[s] + node.depth as usize) as i32;
                pad_tree_base[r] = positions[s] as i32;
                pad_tree_masks[r] = node.anc_mask;
                row_bts.push(block_tables[s]);
            }
            total_rows += len_s;
        }

        let (tile_starts, tile_counts, _) = pack_batch_qtiles(&seq_lens);
        let use_graph = self.opts.use_cuda_graphs && max_bt_len <= self.ws.graph_stride;
        let launch_b = if use_graph { 16 } else { total_rows.max(least) };
        let bt_stride = if use_graph { self.ws.graph_stride } else { max_bt_len };
        self.upload_embeddings(&row_tokens, None, launch_b)?;
        let slot_bytes = unsafe { std::slice::from_raw_parts(pad_slots.as_ptr() as *const u8, launch_b * 4) };
        let pos_bytes = unsafe { std::slice::from_raw_parts(pad_pos.as_ptr() as *const u8, launch_b * 4) };
        let rpos_bytes = unsafe { std::slice::from_raw_parts(pad_rope_pos.as_ptr() as *const u8, launch_b * 4) };
        let tbase_bytes = unsafe { std::slice::from_raw_parts(pad_tree_base.as_ptr() as *const u8, launch_b * 4) };
        let tmask_bytes = unsafe { std::slice::from_raw_parts(pad_tree_masks.as_ptr() as *const u8, launch_b * 4) };
        let tstart_bytes = unsafe { std::slice::from_raw_parts(tile_starts.as_ptr() as *const u8, MAX_BATCH_QTILES * 4) };
        let tcnt_bytes = unsafe { std::slice::from_raw_parts(tile_counts.as_ptr() as *const u8, MAX_BATCH_QTILES * 4) };
        self.ws.d_batch_slots.copy_from_host(slot_bytes, &self.stream)?;
        self.ws.d_batch_pos.copy_from_host(pos_bytes, &self.stream)?;
        self.ws.d_batch_rope_pos.copy_from_host(rpos_bytes, &self.stream)?;
        self.ws.d_batch_tree_base.copy_from_host(tbase_bytes, &self.stream)?;
        self.ws.d_tree_masks.copy_from_host(tmask_bytes, &self.stream)?;
        self.ws.d_tile_row_start.copy_from_host(tstart_bytes, &self.stream)?;
        self.ws.d_tile_row_count.copy_from_host(tcnt_bytes, &self.stream)?;
        self.note_rows((0..total_rows).map(|r| {
            let first = row_offsets.iter().copied().filter(|&first| first <= r).max().unwrap_or(0);
            FedRow {
                slot: pad_slots[r] as usize, position: pad_rope_pos[r] as usize, token: row_tokens[r],
                parent: tree_parent(pad_tree_masks[r], r - first).map(|p| first + p),
            }
        }));

        if use_graph {
            for (r, bt) in row_bts.iter().enumerate() {
                self.upload_resident_table(r, bt)?;
            }
            let key = (16, abl_on, false, true, true, true, false);
            if !self.batched_graphs.contains_key(&key) {
                self.stream.sync()?;
                let exec = CudaGraphExec::capture(&self.stream, || {
                    self.record_batched_decode_forward(16, self.ws.graph_stride, abl_on, false, true, true, true, false)
                })?;
                self.batched_graphs.insert(key, exec);
            }
            self.batched_graphs.get(&key).unwrap().launch(&self.stream)?;
        } else {
            self.resident_bt_valid = false;
            let mut flat_bt = vec![0i32; launch_b * max_bt_len];
            for (r, bt) in row_bts.iter().enumerate() {
                flat_bt[r * max_bt_len..r * max_bt_len + bt.len()].copy_from_slice(bt);
            }
            let bt_bytes = unsafe { std::slice::from_raw_parts(flat_bt.as_ptr() as *const u8, flat_bt.len() * 4) };
            self.ws.d_batch_bt.copy_from_host(bt_bytes, &self.stream)?;
            self.record_batched_decode_forward(launch_b, max_bt_len, abl_on, false, true, true, true, false)?;
        }
        Ok(Packed { first: row_offsets, rows: total_rows, table_len: bt_stride, launched: launch_b, graph: use_graph })
    }

    /// The same for the chains of several replies.
    fn run_draft_chains(&mut self, swa_slots: &[usize], block_tables: &[&[i32]], positions: &[usize], chains: &[Vec<u32>], least: usize, abl_on: bool)
        -> Result<Packed> {
        let b = chains.len();
        let mut row_offsets = Vec::with_capacity(b);
        let mut row_lens = Vec::with_capacity(b);
        let mut pad_slots = [-1i32; 16];
        let mut pad_pos = [-1i32; 16];
        let mut row_bts: Vec<&[i32]> = Vec::with_capacity(16);
        let mut total_rows = 0usize;
        let mut max_bt_len = 1usize;

        let mut row_tokens = Vec::with_capacity(16);
        for s in 0..b {
            let start_r = total_rows;
            let len_s = chains[s].len();
            ensure!(total_rows + len_s <= 16, "batched dflash total rows {} > 16", total_rows + len_s);
            ensure_reserved(block_tables[s], positions[s], len_s, self.kv.max_ctx)?;
            row_offsets.push(start_r);
            row_lens.push(len_s);
            max_bt_len = max_bt_len.max(block_tables[s].len());

            for j in 0..len_s {
                let r = start_r + j;
                row_tokens.push(chains[s][j]);
                pad_slots[r] = swa_slots[s] as i32;
                pad_pos[r] = (positions[s] + j) as i32;
                row_bts.push(block_tables[s]);
            }
            total_rows += len_s;
        }

        let (tile_starts, tile_counts, _) = pack_batch_qtiles(&row_lens);
        let use_graph = self.opts.use_cuda_graphs && max_bt_len <= self.ws.graph_stride;
        let launch_b = if use_graph { 16 } else { total_rows.max(least) };
        self.upload_embeddings(&row_tokens, None, launch_b)?;
        let slot_bytes = unsafe { std::slice::from_raw_parts(pad_slots.as_ptr() as *const u8, launch_b * 4) };
        let pos_bytes = unsafe { std::slice::from_raw_parts(pad_pos.as_ptr() as *const u8, launch_b * 4) };
        let tstart_bytes = unsafe { std::slice::from_raw_parts(tile_starts.as_ptr() as *const u8, MAX_BATCH_QTILES * 4) };
        let tcnt_bytes = unsafe { std::slice::from_raw_parts(tile_counts.as_ptr() as *const u8, MAX_BATCH_QTILES * 4) };
        self.ws.d_batch_slots.copy_from_host(slot_bytes, &self.stream)?;
        self.ws.d_batch_pos.copy_from_host(pos_bytes, &self.stream)?;
        self.ws.d_tile_row_start.copy_from_host(tstart_bytes, &self.stream)?;
        self.ws.d_tile_row_count.copy_from_host(tcnt_bytes, &self.stream)?;
        self.note_rows((0..total_rows).map(|r| FedRow {
            slot: pad_slots[r] as usize, position: pad_pos[r] as usize, token: row_tokens[r],
            parent: (!row_offsets.contains(&r)).then(|| r - 1),
        }));

        if use_graph {
            for (r, bt) in row_bts.iter().enumerate() {
                self.upload_resident_table(r, bt)?;
            }
            let key = (16, abl_on, false, true, true, false, false);
            if !self.batched_graphs.contains_key(&key) {
                self.stream.sync()?;
                let exec = CudaGraphExec::capture(&self.stream, || {
                    self.record_batched_decode_forward(16, self.ws.graph_stride, abl_on, false, true, true, false, false)
                })?;
                self.batched_graphs.insert(key, exec);
            }
            self.batched_graphs.get(&key).unwrap().launch(&self.stream)?;
        } else {
            self.resident_bt_valid = false;
            let mut flat_bt = vec![0i32; launch_b * max_bt_len];
            for (r, bt) in row_bts.iter().enumerate() {
                flat_bt[r * max_bt_len..r * max_bt_len + bt.len()].copy_from_slice(bt);
            }
            let bt_bytes = unsafe { std::slice::from_raw_parts(flat_bt.as_ptr() as *const u8, flat_bt.len() * 4) };
            self.ws.d_batch_bt.copy_from_host(bt_bytes, &self.stream)?;
            self.record_batched_decode_forward(launch_b, max_bt_len, abl_on, false, true, true, false, false)?;
        }
        let table_len = if use_graph { self.ws.graph_stride } else { max_bt_len };
        Ok(Packed { first: row_offsets, rows: total_rows, table_len, launched: launch_b, graph: use_graph })
    }

    /// Execute one Unified Paged DFlash 2 step (`draft -> verify -> lossless check -> compact -> inject_taps`)!
    /// Supports both DDTree 16-row tree verification (default) and linear chain (`GLIMMER_DFLASH_TREE=0`)!
    #[allow(clippy::too_many_arguments)]
    pub fn dflash_step_paged(
        &mut self,
        swa_slot: usize,
        df_slot: usize,
        block_table: &[i32],
        pos: usize,
        next_tok: u32,
        max_offer: usize,
        history_tokens: &[u32],
        params: &SampleParams,
        rng_state: &mut u64,
        token_counts: &HashMap<u32, u32>,
        guards: Option<&SamplingGuards>,
        logit_bias: Option<&HashMap<u32, f32>>,
        abl_on: bool,
    ) -> Result<DFlashStepOutcome> {
        ensure!(self.dflash.is_some(), "dflash_step_paged called without DFlash 2 drafter");
        let vocab = self.weights.hparams.vocab_size;
        let use_tree = self.opts.dflash_tree && !self.kv.swa_q8 && max_offer > 0;

        if use_tree {
            // --- v2.10.0–v2.15.0 DDTree 16-Row Tree Verification + Suffix Grafting (100% Lossless!) ---
            let t_dr = Instant::now();
            let mut tree = self.dflash.as_mut().unwrap().draft_tree_slot(
                df_slot,
                &self.stream,
                &self.cublas,
                &self.weights,
                next_tok,
                pos,
                max_offer,
                self.opts.dflash_tree_branch,
                &self.ws.ws_wtmp,
                &self.ws.logits_m16,
                &self.ws.part_o,
                &self.ws.part_m,
                &self.ws.part_l,
                self.opts.dflash_min_p,
                self.opts.use_cuda_graphs,
                params.temperature,
                params.race(),
            )?;
            // Research 6.2 (Graft / Hybrid Verified Decoding): text copied from the prompt or the reply so
            // far replaces the drafter's weakest proposals. Everything is verified by the target model.
            if suffix_draft_enabled() && max_offer >= 2 && history_tokens.len() >= 16 {
                if let Some((mlen, chain)) = find_suffix_continuation(history_tokens, next_tok, max_offer.min(15)) {
                    // The scheduler reserved cache pages for `next_tok` plus `max_offer` drafts.
                    graft_suffix_into_tree(&mut tree, &chain, mlen, max_offer + 1);
                }
            }
            let draft_ms = t_dr.elapsed().as_secs_f64() * 1000.0;

            let t_vf = self.start_verify()?;
            let m = tree.nodes.len();
            let pass = self.run_draft_tree(swa_slot, block_table, pos, &tree, abl_on)?;

            let need_full_host = needs_full_host_logits_multi(params, logit_bias);

            let (path, emitted_tokens) = if params.temperature <= 0.0 && !need_full_host {
                let mut argmax_bytes = [0u8; 64];
                self.ws.d_argmax_m16.copy_to_host(&mut argmax_bytes[..m * 4], &self.stream)?;
                self.stream.sync()?;
                let mut argmax_ids = [0u32; 16];
                for i in 0..m {
                    argmax_ids[i] = u32::from_le_bytes(argmax_bytes[i * 4..(i + 1) * 4].try_into().unwrap());
                }
                let mut tmp_guard = guards.filter(|g| g.has_any()).cloned();
                let mut path = Vec::with_capacity(m);
                let mut emitted = Vec::with_capacity(m);
                let mut cur = 0usize;
                loop {
                    path.push(cur);
                    let tid = self.best_legal(argmax_ids[cur], cur, tmp_guard.as_ref())?;
                    emitted.push(tid);
                    if let Some(ref mut g) = tmp_guard {
                        g.commit_token(tid, &self.tokenizer);
                    }
                    if let Some(&child) = tree.nodes[cur].children.iter().find(|&&c| tree.nodes[c].token == tid) {
                        cur = child;
                    } else {
                        break;
                    }
                }
                (path, emitted)
            } else {
                let use_gpu_top64 = !need_full_host;
                if use_gpu_top64 {
                    rt_batch_top64(
                        &self.stream, &self.ws.logits_m16, m as i32, vocab as i32,
                        self.weights.order,
                        &self.ws.d_top64_ids, &self.ws.d_top64_vals, &self.ws.ws_top64_tmp,
                    )?;
                    let id_bytes = unsafe {
                        std::slice::from_raw_parts_mut(self.host_top64_ids.as_mut_ptr() as *mut u8, m * 64 * 4)
                    };
                    self.ws.d_top64_ids.copy_to_host(id_bytes, &self.stream)?;
                    self.ws.d_top64_vals.copy_to_f32(&mut self.host_top64_vals[..m * 64], &self.stream)?;
                    self.stream.sync()?;
                }
                self.verify_tree_rows(
                    0, &tree, params, rng_state, token_counts, guards, logit_bias, use_gpu_top64,
                )?
            };

            let n_commit = path.len();
            let accept = n_commit - 1;
            // Zero-overhead env-gated Perf #2 diagnostic: measure top-16 target-token coverage on DDTree rejections!
            static LOG_TOP16_COV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            if *LOG_TOP16_COV.get_or_init(|| {
                std::env::var("GLIMMER_LOG_TOP16_COVERAGE")
                    .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            }) {
                use std::sync::atomic::AtomicU64;
                static COV_STEPS: AtomicU64 = AtomicU64::new(0);
                static COV_COMMITS: AtomicU64 = AtomicU64::new(0);
                static COV_REJECTS: AtomicU64 = AtomicU64::new(0);
                static COV_IN_TOP16: AtomicU64 = AtomicU64::new(0);
                let st = COV_STEPS.fetch_add(1, Ordering::Relaxed) + 1;
                let cm = COV_COMMITS.fetch_add(n_commit as u64, Ordering::Relaxed) + n_commit as u64;
                let reject_depth = accept; // depth at which tree ended (bonus token is emitted_tokens[accept])
                if reject_depth < max_offer.min(15) {
                    let target_tok = emitted_tokens[accept];
                    let in_top16 = self
                        .dflash
                        .as_ref()
                        .is_some_and(|df| df.last_solo_top16(reject_depth).contains(&target_tok));
                    let rj = COV_REJECTS.fetch_add(1, Ordering::Relaxed) + 1;
                    let ht = if in_top16 {
                        COV_IN_TOP16.fetch_add(1, Ordering::Relaxed) + 1
                    } else {
                        COV_IN_TOP16.load(Ordering::Relaxed)
                    };
                    if st % 16 == 0 {
                        eprintln!(
                            "[glimmer-perf2] steps={st} avg_tok_step={:.2} rejects={rj} target_in_top16={ht}/{rj} ({:.1}%)",
                            cm as f64 / st as f64,
                            100.0 * ht as f64 / rj as f64
                        );
                    }
                }
            }
            let need_compact = n_commit > 1 && !path.iter().enumerate().all(|(j, &p)| p == j);
            if need_compact {
                self.compact_kv_slot_path(swa_slot, 0, pos, &path)?;
                if let Some(ref df) = self.dflash {
                    df.compact_taps(&self.stream, &self.ws.d_tree_path, n_commit)?;
                }
            }

            let use_cg = self.opts.use_cuda_graphs;
            if let Some(ref mut df) = self.dflash {
                df.inject_taps_slot(df_slot, &self.stream, &self.cublas, pos, n_commit, &self.ws.ws_wtmp, use_cg)?;
            }
            let verify_ms = self.verify_ms(t_vf)?;

            let mut emitted_logprobs = Vec::with_capacity(n_commit);
            for (step, &tok) in emitted_tokens.iter().enumerate() {
                if params.want_logprobs {
                    let row_idx = path[step];
                    let row = &self.host_logits_m16_slice()[row_idx * vocab..(row_idx + 1) * vocab];
                    emitted_logprobs.push(Some(compute_token_logprob(
                        row, tok, params.top_logprobs, &self.tokenizer,
                    )));
                } else {
                    emitted_logprobs.push(None);
                }
            }

            return Ok(DFlashStepOutcome {
                emitted_tokens,
                emitted_logprobs,
                n_committed_kv: n_commit,
                n_written_kv: m,
                drafted: m - 1,
                accepted: accept,
                draft_ms,
                verify_ms,
                pass,
            });
        }

        // --- Linear Chain Control Path (`GLIMMER_DFLASH_TREE=0` or `swa_q8=1`) ---
        let t_dr = Instant::now();
        let proposals = if max_offer > 0 {
            let df = self.dflash.as_mut().unwrap();
            df.draft_block_slot(
                df_slot,
                &self.stream,
                &self.cublas,
                &self.weights,
                next_tok,
                pos,
                max_offer,
                &self.ws.ws_wtmp,
                &self.ws.logits_m16,
                &self.ws.part_o,
                &self.ws.part_m,
                &self.ws.part_l,
                self.opts.dflash_min_p,
                self.opts.use_cuda_graphs,
                params.temperature,
                params.top_p,
                rng_state,
            )?
        } else {
            Vec::new()
        };
        let draft_ms = t_dr.elapsed().as_secs_f64() * 1000.0;

        let t_vf = self.start_verify()?;
        let batch: Vec<u32> = std::iter::once(next_tok).chain(proposals.iter().map(|p| p.token)).collect();
        let m = batch.len();
        let pass = self.run_draft_chain(swa_slot, block_table, pos, &batch, abl_on)?;

        let need_full_host = needs_full_host_logits_multi(params, logit_bias);

        let mut accept = 0usize;
        let bonus: u32;
        if params.temperature <= 0.0 && !need_full_host {
            let mut argmax_bytes = [0u8; 64];
            self.ws.d_argmax_m16.copy_to_host(&mut argmax_bytes[..m * 4], &self.stream)?;
            self.stream.sync()?;
            let mut tmp_guard = guards.filter(|g| g.has_any()).cloned();
            let mut chosen = 0u32;
            for i in 0..m {
                let best = u32::from_le_bytes(argmax_bytes[i * 4..(i + 1) * 4].try_into().unwrap());
                let tid = self.best_legal(best, i, tmp_guard.as_ref())?;
                chosen = tid;
                if let Some(ref mut g) = tmp_guard {
                    g.commit_token(tid, &self.tokenizer);
                }
                if i < proposals.len() && tid == proposals[i].token {
                    accept += 1;
                } else {
                    break;
                }
            }
            bonus = chosen;
        } else {
            let use_gpu_top64 = !need_full_host;
            if use_gpu_top64 {
                rt_batch_top64(
                    &self.stream, &self.ws.logits_m16, m as i32, vocab as i32,
                    self.weights.order,
                    &self.ws.d_top64_ids, &self.ws.d_top64_vals, &self.ws.ws_top64_tmp,
                )?;
                let id_bytes = unsafe {
                    std::slice::from_raw_parts_mut(self.host_top64_ids.as_mut_ptr() as *mut u8, m * 64 * 4)
                };
                self.ws.d_top64_ids.copy_to_host(id_bytes, &self.stream)?;
                self.ws.d_top64_vals.copy_to_f32(&mut self.host_top64_vals[..m * 64], &self.stream)?;
                self.stream.sync()?;
            }

            let (acc, bon) = self.verify_sequence_rows(
                0,
                m,
                &proposals,
                params,
                rng_state,
                token_counts,
                guards,
                logit_bias,
                use_gpu_top64,
            )?;
            accept = acc;
            bonus = bon;
        }

        let n_commit = accept + 1;
        let use_cg = self.opts.use_cuda_graphs;
        if let Some(ref mut df) = self.dflash {
            df.inject_taps_slot(df_slot, &self.stream, &self.cublas, pos, n_commit, &self.ws.ws_wtmp, use_cg)?;
        }
        let verify_ms = self.verify_ms(t_vf)?;

        let mut emitted_tokens = Vec::with_capacity(n_commit);
        let mut emitted_logprobs = Vec::with_capacity(n_commit);
        for (i, p) in proposals[..accept].iter().enumerate() {
            emitted_tokens.push(p.token);
            if params.want_logprobs {
                let row = &self.host_logits_m16_slice()[i * vocab..(i + 1) * vocab];
                emitted_logprobs.push(Some(compute_token_logprob(
                    row, p.token, params.top_logprobs, &self.tokenizer,
                )));
            } else {
                emitted_logprobs.push(None);
            }
        }
        emitted_tokens.push(bonus);
        if params.want_logprobs {
            let row = &self.host_logits_m16_slice()[accept * vocab..(accept + 1) * vocab];
            emitted_logprobs.push(Some(compute_token_logprob(
                row, bonus, params.top_logprobs, &self.tokenizer,
            )));
        } else {
            emitted_logprobs.push(None);
        }

        Ok(DFlashStepOutcome {
            emitted_tokens,
            emitted_logprobs,
            n_committed_kv: n_commit,
            n_written_kv: m,
            drafted: proposals.len(),
            accepted: accept,
            draft_ms,
            verify_ms,
            pass,
        })
    }

    /// Batched DFlash 2 Speculative Decoding for `B = 2..=8` concurrent sequences (`total_rows <= 16`)!
    /// Packs all `B` sequences' `[next_tok, drafts...]` into ONE captured `M = 16` target forward pass
    /// (with causal batched SWA + Paged Global attention + residual tap recording!), verifies each
    /// sequence losslessly & independently, and injects each sequence's accepted taps into its own
    /// dedicated DFlash 2 drafter ring slot (`df_slots[s]`)!
    #[allow(clippy::too_many_arguments)]
    pub fn dflash_batched_step_paged(
        &mut self,
        swa_slots: &[usize],
        df_slots: &[usize],
        block_tables: &[&[i32]],
        positions: &[usize],
        next_toks: &[u32],
        max_offers: &[usize],
        params_list: &[SampleParams],
        rng_states: &mut [u64],
        counts_list: &[&HashMap<u32, u32>],
        guards_list: &[Option<&SamplingGuards>],
        logit_biases: &[Option<&HashMap<u32, f32>>],
        abl_on: bool,
    ) -> Result<Vec<DFlashStepOutcome>> {
        let b = swa_slots.len();
        ensure!((2..=crate::dflash::MAX_DFLASH_SLOTS).contains(&b), "cannot draft for {b} replies at once");
        ensure!(self.dflash.is_some(), "dflash_batched_step_paged called without DFlash 2 drafter");
        let vocab = self.weights.hparams.vocab_size;
        let use_tree = self.opts.dflash_tree && !self.kv.swa_q8;

        if use_tree {
            // --- v2.13.0 Dynamic 16-Row Batched Mini-DDTree + Shared Q-Tiled Global Q4 Attention! ---
            let t_dr = Instant::now();
            let temps: Vec<f32> = params_list.iter().map(|p| p.temperature).collect();
            let max_nodes_per_seq: Vec<usize> = (0..b)
                .map(|s| {
                    if max_offers[s] == 0 {
                        1
                    } else {
                        let room_ctx = self.kv.max_ctx.saturating_sub(positions[s]);
                        let room_bt = block_tables[s].len() * crate::paged_kv::PAGE_SIZE
                            - positions[s].min(block_tables[s].len() * crate::paged_kv::PAGE_SIZE);
                        (16 - (b - 1)).min(room_ctx).min(room_bt).max(1)
                    }
                })
                .collect();
            let trees = {
                let df = self.dflash.as_mut().unwrap();
                df.draft_trees_batched(
                    df_slots,
                    &self.stream,
                    &self.cublas,
                    &self.weights,
                    next_toks,
                    positions,
                    max_offers,
                    &max_nodes_per_seq,
                    self.opts.dflash_tree_branch,
                    &self.ws.ws_wtmp,
                    &self.ws.logits_m16,
                    &self.ws.part_o,
                    &self.ws.part_m,
                    &self.ws.part_l,
                    self.opts.dflash_min_p,
                    self.opts.use_cuda_graphs,
                    &temps,
                    &params_list.iter().map(|p| p.race()).collect::<Vec<_>>(),
                )?
            };
            let draft_ms_per = (t_dr.elapsed().as_secs_f64() * 1000.0) / (b as f64);

            let t_vf = self.start_verify()?;
            let packed = self.run_draft_trees(swa_slots, block_tables, positions, &trees, 0, abl_on)?;
            let (total_rows, bt_stride) = (packed.rows, packed.table_len);

            // Copy lightweight GPU Top-64 (<= 8 KiB) for all rows, and ONLY copy full pinned logits for
            // individual sequences that actually need them (so 1 logprobs/masked seq NEVER slows its neighbors!).
            let need_full_seq: Vec<bool> = (0..b)
                .map(|s| needs_full_host_logits_multi(&params_list[s], logit_biases[s]))
                .collect();
            let any_top64 = need_full_seq.iter().any(|&f| !f);
            if any_top64 {
                let id_bytes = unsafe {
                    std::slice::from_raw_parts_mut(self.host_top64_ids.as_mut_ptr() as *mut u8, total_rows * 64 * 4)
                };
                self.ws.d_top64_ids.copy_to_host(id_bytes, &self.stream)?;
                self.ws.d_top64_vals.copy_to_f32(&mut self.host_top64_vals[..total_rows * 64], &self.stream)?;
                self.stream.sync()?;
            }

            let mut outcomes = Vec::with_capacity(b);
            let mut inj_df_slots = [-1i32; 16];
            let mut inj_positions = [-1i32; 16];
            for s in 0..b {
                let r0 = packed.first[s];
                let len_s = trees[s].nodes.len();
                let use_top64_s = !need_full_seq[s];
                let (path, emitted_tokens) = self.verify_tree_rows(
                    r0,
                    &trees[s],
                    &params_list[s],
                    &mut rng_states[s],
                    counts_list[s],
                    guards_list[s],
                    logit_biases[s],
                    use_top64_s,
                )?;
                let n_commit = path.len();
                let accept = n_commit - 1;
                if n_commit > 1 && !path.iter().enumerate().all(|(j, &p)| p == j) {
                    self.compact_kv_slot_path(swa_slots[s], r0 * bt_stride * 4, positions[s], &path)?;
                }
                for (j, &node_idx) in path.iter().enumerate() {
                    inj_df_slots[r0 + node_idx] = df_slots[s] as i32;
                    inj_positions[r0 + node_idx] = (positions[s] + j) as i32;
                }
                let mut emitted_logprobs = Vec::with_capacity(n_commit);
                let want_lp = params_list[s].want_logprobs;
                let top_lp = params_list[s].top_logprobs;
                for (step, &tok) in emitted_tokens.iter().enumerate() {
                    if want_lp {
                        let row = &self.host_logits_m16_slice()[(r0 + path[step]) * vocab..(r0 + path[step] + 1) * vocab];
                        emitted_logprobs.push(Some(compute_token_logprob(row, tok, top_lp, &self.tokenizer)));
                    } else {
                        emitted_logprobs.push(None);
                    }
                }
                outcomes.push(DFlashStepOutcome {
                    emitted_tokens,
                    emitted_logprobs,
                    n_committed_kv: n_commit,
                    n_written_kv: len_s,
                    drafted: len_s - 1,
                    accepted: accept,
                    draft_ms: draft_ms_per,
                    verify_ms: 0.0,
                    pass: packed.pass(true, len_s),
                });
            }
            let use_cg = self.opts.use_cuda_graphs;
            if let Some(ref mut df) = self.dflash {
                df.inject_taps_batched(
                    &inj_df_slots, &inj_positions, &self.stream, &self.cublas, &self.ws.ws_wtmp, use_cg,
                )?;
            }
            let verify_ms_per = (self.verify_ms(t_vf)?) / (b as f64);
            for o in &mut outcomes { o.verify_ms = verify_ms_per; }
            return Ok(outcomes);
        }

        // --- Linear Batched DFlash 2 Control Path ---
        let t_dr = Instant::now();
        let temps: Vec<f32> = params_list.iter().map(|p| p.temperature).collect();
        let top_ps: Vec<f32> = params_list.iter().map(|p| p.top_p).collect();
        let all_proposals = {
            let df = self.dflash.as_mut().unwrap();
            df.draft_block_batched(
                df_slots,
                &self.stream,
                &self.cublas,
                &self.weights,
                next_toks,
                positions,
                max_offers,
                &self.ws.ws_wtmp,
                &self.ws.logits_m16,
                &self.ws.part_o,
                &self.ws.part_m,
                &self.ws.part_l,
                self.opts.dflash_min_p,
                self.opts.use_cuda_graphs,
                &temps,
                &top_ps,
                rng_states,
            )?
        };
        let draft_ms_per = (t_dr.elapsed().as_secs_f64() * 1000.0) / (b as f64);

        // 2. Pack all `total_rows <= 16` into one M=16 batched causal forward pass with tap recording!
        let t_vf = self.start_verify()?;
        let chains: Vec<Vec<u32>> = next_toks.iter().zip(&all_proposals)
            .map(|(&next, drafts)| std::iter::once(next).chain(drafts.iter().map(|p| p.token)).collect()).collect();
        let packed = self.run_draft_chains(swa_slots, block_tables, positions, &chains, 0, abl_on)?;
        let total_rows = packed.rows;

        // 3. Read back lightweight Top-64 for fast sequences, and full pinned logits ONLY for sequences needing them!
        let need_full_seq: Vec<bool> = (0..b)
            .map(|s| needs_full_host_logits_multi(&params_list[s], logit_biases[s]))
            .collect();
        let any_top64 = need_full_seq.iter().any(|&f| !f);
        if any_top64 {
            let id_bytes = unsafe {
                std::slice::from_raw_parts_mut(self.host_top64_ids.as_mut_ptr() as *mut u8, total_rows * 64 * 4)
            };
            self.ws.d_top64_ids.copy_to_host(id_bytes, &self.stream)?;
            self.ws.d_top64_vals.copy_to_f32(&mut self.host_top64_vals[..total_rows * 64], &self.stream)?;
            self.stream.sync()?;
        }

        // 4. Verify each sequence losslessly, then run ONE Single-Pass Batched Tap Injection (`M=16` CUDA Graph)!
        let mut outcomes = Vec::with_capacity(b);
        let mut inj_df_slots = [-1i32; 16];
        let mut inj_positions = [-1i32; 16];
        for s in 0..b {
            let r0 = packed.first[s];
            let m_s = chains[s].len();
            let use_top64_s = !need_full_seq[s];
            let (accept, bonus) = self.verify_sequence_rows(
                r0,
                m_s,
                &all_proposals[s],
                &params_list[s],
                &mut rng_states[s],
                counts_list[s],
                guards_list[s],
                logit_biases[s],
                use_top64_s,
            )?;

            let n_commit = accept + 1;
            for j in 0..n_commit {
                inj_df_slots[r0 + j] = df_slots[s] as i32;
                inj_positions[r0 + j] = (positions[s] + j) as i32;
            }

            let mut emitted_tokens = Vec::with_capacity(n_commit);
            let mut emitted_logprobs = Vec::with_capacity(n_commit);
            let want_lp = params_list[s].want_logprobs;
            let top_lp = params_list[s].top_logprobs;
            for (j, p) in all_proposals[s][..accept].iter().enumerate() {
                emitted_tokens.push(p.token);
                if want_lp {
                    let row = &self.host_logits_m16_slice()[(r0 + j) * vocab..(r0 + j + 1) * vocab];
                    emitted_logprobs.push(Some(compute_token_logprob(row, p.token, top_lp, &self.tokenizer)));
                } else {
                    emitted_logprobs.push(None);
                }
            }
            emitted_tokens.push(bonus);
            if want_lp {
                let row = &self.host_logits_m16_slice()[(r0 + accept) * vocab..(r0 + accept + 1) * vocab];
                emitted_logprobs.push(Some(compute_token_logprob(row, bonus, top_lp, &self.tokenizer)));
            } else {
                emitted_logprobs.push(None);
            }
            outcomes.push(DFlashStepOutcome {
                emitted_tokens,
                emitted_logprobs,
                n_committed_kv: n_commit,
                n_written_kv: m_s,
                drafted: all_proposals[s].len(),
                accepted: accept,
                draft_ms: draft_ms_per,
                verify_ms: 0.0, // filled below once loop finishes
                pass: packed.pass(false, m_s),
            });
        }
        let use_cg = self.opts.use_cuda_graphs;
        if let Some(ref mut df) = self.dflash {
            df.inject_taps_batched(
                &inj_df_slots,
                &inj_positions,
                &self.stream,
                &self.cublas,
                &self.ws.ws_wtmp,
                use_cg,
            )?;
        }
        let verify_ms_per = (self.verify_ms(t_vf)?) / (b as f64);
        for o in &mut outcomes {
            o.verify_ms = verify_ms_per;
        }
        Ok(outcomes)
    }

    /// The best legal token of row `r` of `logits_m16`, whose best token overall is `best`.
    fn best_legal(&mut self, best: u32, r: usize, guard: Option<&SamplingGuards>) -> Result<u32> {
        let mut id = best;
        let rejected_by = guard.filter(|g| !g.allows_token(best, &self.tokenizer));
        if let Some(gd) = rejected_by {
            self.fetch_logits_m16_rows(r, 1)?;
            let vocab = self.weights.hparams.vocab_size;
            let row = &self.host_logits_m16_slice()[r * vocab..(r + 1) * vocab];
            id = pick_best_guarded_token(row, gd, &self.tokenizer);
        }
        self.note(r, id, Vec::new(), rejected_by.is_none());
        Ok(id)
    }

    /// The target distribution of row `r`, and whether its Top-64 settled it or its complete scores.
    /// Nothing random happens before the distribution is final.
    fn row_dist(
        &mut self,
        r: usize,
        p: &SampleParams,
        guard: Option<&SamplingGuards>,
    ) -> Result<(Vec<(u32, f32)>, bool)> {
        let top = r * 64..(r + 1) * 64;
        let (ids, vals) = (&self.host_top64_ids[top.clone()], &self.host_top64_vals[top]);
        if let Some(d) = dist_from_top64(ids, vals, p, guard, &self.tokenizer) {
            return Ok((d, true));
        }
        let gd = guard.context("internal error: Top-64 is too short for this request")?;
        self.fetch_logits_m16_rows(r, 1)?;
        let vocab = self.weights.hparams.vocab_size;
        let row = &self.host_logits_m16_slice()[r * vocab..(r + 1) * vocab];
        Ok((target_dist_guarded(row, p, gd, &self.tokenizer), false))
    }

    /// Exact 100% lossless DDTree verification (greedy exact match OR proven TVD=0 max-coupling sampling!).
    /// Returns `(winning_path_node_indices, emitted_tokens)`.
    /// When `use_gpu_top64 == false`, evaluates full host logits with branch-local intra-step penalty updates!
    #[allow(clippy::too_many_arguments)]
    fn verify_tree_rows(
        &mut self,
        row_off: usize,
        tree: &DraftTree,
        params: &SampleParams,
        rng_state: &mut u64,
        token_counts: &HashMap<u32, u32>,
        guards: Option<&SamplingGuards>,
        logit_bias: Option<&HashMap<u32, f32>>,
        use_gpu_top64: bool,
    ) -> Result<(Vec<usize>, Vec<u32>)> {
        let vocab = self.weights.hparams.vocab_size;
        if !use_gpu_top64 {
            // Fetch rows as the walk reaches them: a constrained reply usually visits a few of the 16.
            let tok_arc = Arc::clone(&self.tokenizer);
            let mut exact = ExactVerifier::new(params, token_counts, guards, logit_bias, &tok_arc);
            let (mut path, mut emitted) = (Vec::new(), Vec::new());
            let mut next = Some(0usize);
            let tracing = self.trace.is_some();
            while let Some(cur) = next {
                let r = row_off + cur;
                self.fetch_logits_m16_rows(r, 1)?;
                let row = &mut self.host_logits_m16_mut()[r * vocab..(r + 1) * vocab];
                let dist = tracing.then(|| exact.drawn_from(row));
                let (tid, child) = exact.tree_step(row, tree, cur, rng_state);
                if let Some(dist) = dist { self.note(r, tid, dist, false); }
                path.push(cur);
                emitted.push(tid);
                next = child;
            }
            return Ok((path, emitted));
        }

        // No penalties, no bias and 1 <= top_k <= 64. A guard may become active within the step.
        let mut guard = guards.filter(|g| g.has_any()).cloned();
        let mut path = Vec::with_capacity(tree.nodes.len());
        let mut emitted = Vec::with_capacity(tree.nodes.len());
        let mut next = Some(0usize);
        while let Some(cur) = next {
            path.push(cur);
            let r = row_off + cur;
            let tid;
            (tid, next) = if params.temperature <= 0.0 {
                let tid = self.best_legal(self.host_top64_ids[r * 64], r, guard.as_ref())?;
                (tid, tree.nodes[cur].children.iter().copied().find(|&c| tree.nodes[c].token == tid))
            } else {
                let (dist, by_shortlist) = self.row_dist(r, params, guard.as_ref())?;
                let chosen = verify_tree_step_stochastic(&dist, tree, cur, params.race(), rng_state);
                self.note(r, chosen.0, dist, by_shortlist);
                chosen
            };
            emitted.push(tid);
            if let Some(gd) = &mut guard {
                gd.commit_token(tid, &self.tokenizer);
            }
        }
        Ok((path, emitted))
    }

    /// Shared lossless verification over rows `row_off .. row_off + m` of `host_top64_*` / `host_logits_m16`.
    /// When `use_gpu_top64 == false`, evaluates full host logits with intra-step penalty updates!
    #[allow(clippy::too_many_arguments)]
    fn verify_sequence_rows(
        &mut self,
        row_off: usize,
        m: usize,
        proposals: &[crate::dflash::DraftProposal],
        params: &SampleParams,
        rng_state: &mut u64,
        token_counts: &HashMap<u32, u32>,
        guards: Option<&SamplingGuards>,
        logit_bias: Option<&HashMap<u32, f32>>,
        use_gpu_top64: bool,
    ) -> Result<(usize, u32)> {
        let vocab = self.weights.hparams.vocab_size;
        if !use_gpu_top64 {
            let tok_arc = Arc::clone(&self.tokenizer);
            let mut exact = ExactVerifier::new(params, token_counts, guards, logit_bias, &tok_arc);
            let tracing = self.trace.is_some();
            for i in 0..m {
                let r = row_off + i;
                self.fetch_logits_m16_rows(r, 1)?;
                let row = &mut self.host_logits_m16_mut()[r * vocab..(r + 1) * vocab];
                let dist = tracing.then(|| exact.drawn_from(row));
                let (tid, accepted) = exact.sequence_step(row, proposals.get(i), rng_state);
                if let Some(dist) = dist { self.note(r, tid, dist, false); }
                if !accepted {
                    return Ok((i, tid));
                }
            }
            bail!("a draft of {m} rows accepted a token it did not propose");
        }

        let mut guard = guards.filter(|g| g.has_any()).cloned();
        for i in 0..m {
            let r = row_off + i;
            let (tid, accepted) = if params.temperature <= 0.0 {
                let tid = self.best_legal(self.host_top64_ids[r * 64], r, guard.as_ref())?;
                (tid, proposals.get(i).is_some_and(|p| p.token == tid))
            } else {
                let (dist, by_shortlist) = self.row_dist(r, params, guard.as_ref())?;
                let chosen = verify_proposal(&dist, proposals.get(i), params.race(), i, rng_state);
                self.note(r, chosen.0, dist, by_shortlist);
                chosen
            };
            if !accepted { return Ok((i, tid)); }
            if let Some(gd) = &mut guard { gd.commit_token(tid, &self.tokenizer); }
        }
        bail!("linear draft missing its final bonus row")
    }

    /// Sample one token from `ws.logits` after a paged prefill finishes (supports penalties, min_p, logit_bias, JSON & Tool FSM, and exact full-vocab logprobs!).
    pub fn sample_from_prefill_logits(
        &mut self,
        params: &SampleParams,
        rng_state: &mut u64,
        counts: &HashMap<u32, u32>,
        guards: Option<&SamplingGuards>,
        logit_bias: Option<&HashMap<u32, f32>>,
    ) -> Result<(u32, Option<TokenLogprob>)> {
        if !params.want_logprobs {
            let tok = self.sample_next_with_state(params, rng_state, counts, guards, logit_bias)?;
            return Ok((tok, None));
        }
        self.ws.logits.copy_to_f32(&mut self.host_logits_buf, &self.stream)?;
        self.stream.sync()?;
        self.unpermute_host_logits_buf();
        let tok = sample_host_logits_row(
            &mut self.host_logits_buf,
            params,
            rng_state,
            counts,
            guards,
            logit_bias,
            &self.tokenizer,
        );
        let lp = compute_token_logprob(&self.host_logits_buf, tok, params.top_logprobs, &self.tokenizer);
        Ok((tok, Some(lp)))
    }

    /// Record full 52-layer Batched Decode + lm_head + softcap + Top-64 (CUDA Graph capturable!).
    /// When `record_taps = true`, also records all 5 DFlash 2 residual stream taps (both for Batched DFlash 2
    /// AND for keeping owned DFlash 2 drafter slots synchronized across normal decode steps!).
    #[allow(clippy::too_many_arguments)]
    fn record_batched_decode_forward(
        &self,
        b: usize,
        bt_stride: usize,
        abl_on: bool,
        use_tc_v2: bool,
        record_taps: bool,
        use_qtiled_global: bool,
        use_tree: bool,
        argmax_only: bool,
    ) -> Result<()> {
        let hp = &self.weights.hparams;
        let d_i32 = hp.d_model as i32;
        let b_i32 = b as i32;
        let vocab = hp.vocab_size;

        rt_rmsnorm(&self.stream, &self.ws.x_in, None, &self.ws.x_res, b_i32, d_i32, hp.rms_eps)?;

        for (il, layer) in self.weights.layers.iter().enumerate() {
            if record_taps {
                if let Some(ref df) = self.dflash {
                    if let Some(tidx) = df.tap_index(il) {
                        df.record_tap(&self.stream, &self.ws.x_res, b, tidx)?;
                    }
                }
            }
            rt_rmsnorm(&self.stream, &self.ws.x_res, Some(&layer.attn_norm), &self.ws.x_norm, b_i32, d_i32, hp.rms_eps)?;
            self.run_attn_qkv_gate_fork(layer, b_i32, || {
                let rope_pos_buf = if use_tree { &self.ws.d_batch_rope_pos } else { &self.ws.d_batch_pos };
                rt_qk_norm_rope_batched(
                    &self.stream, &self.ws.q, &self.ws.k, &layer.attn_q_norm, &layer.attn_k_norm,
                    rope_pos_buf, b_i32, layer.is_swa, hp.rope_base, hp.rms_eps,
                )?;
                match &self.kv.layers[il] {
                    LayerKv::Swa(s) => self.dispatch_swa_batched_tree(s, b_i32, use_tree),
                    LayerKv::Global(g) => {
                        if use_qtiled_global {
                            rt_global_decode_q4_paged_batched_qtiled(
                                &self.stream, &self.ws.q, &self.ws.k, &self.ws.v,
                                &g.k_qs, &g.k_sc, &g.v_qs, &g.v_sc,
                                &self.ws.part_o, &self.ws.part_m, &self.ws.part_l, &self.ws.attn_out,
                                &self.ws.d_batch_bt, bt_stride as i32, &self.ws.d_batch_pos,
                                if use_tree { Some(&self.ws.d_batch_tree_base) } else { None },
                                if use_tree { Some(&self.ws.d_tree_masks) } else { None },
                                &self.ws.d_tile_row_start,
                                &self.ws.d_tile_row_count,
                                MAX_BATCH_QTILES as i32,
                                b_i32, self.kv.max_ctx as i32,
                            )
                        } else {
                            rt_global_decode_q4_paged_batched(
                                &self.stream, &self.ws.q, &self.ws.k, &self.ws.v,
                                &g.k_qs, &g.k_sc, &g.v_qs, &g.v_sc,
                                &self.ws.part_o, &self.ws.part_m, &self.ws.part_l, &self.ws.attn_out,
                                &self.ws.d_batch_bt, bt_stride as i32, &self.ws.d_batch_pos, b_i32,
                                self.kv.max_ctx as i32, use_tc_v2,
                            )
                        }
                    }
                }
            })?;

            let abl_proj = if abl_on {
                self.abl.as_ref().and_then(|a| a.layers.get(il)).and_then(|o| o.as_ref())
            } else {
                None
            };
            if let Some(proj) = abl_proj.filter(|p| p.s0 != 0.0) {
                rt_postnorm_abl_res_add(
                    &self.stream, &self.ws.branch, &layer.post_attn_norm, &self.ws.x_res, &proj.q,
                    &self.ws.x_res, b_i32, d_i32, proj.kk as i32, proj.k_stride as i32, proj.s0, hp.post_norm_eps,
                )?;
            } else {
                rt_postnorm_res_add(
                    &self.stream, &self.ws.branch, &layer.post_attn_norm, &self.ws.x_res,
                    &self.ws.x_res, b_i32, d_i32, hp.post_norm_eps,
                )?;
            }

            rt_rmsnorm(&self.stream, &self.ws.x_res, Some(&layer.ffn_norm), &self.ws.x_norm, b_i32, d_i32, hp.rms_eps)?;
            self.run_ffn_fork(layer, b_i32, false)?;

            if let Some(proj) = abl_proj.filter(|p| p.s1 != 0.0) {
                rt_postnorm_abl_res_add(
                    &self.stream, &self.ws.branch, &layer.post_ffn_norm, &self.ws.x_res, &proj.q,
                    &self.ws.x_res, b_i32, d_i32, proj.kk as i32, proj.k_stride as i32, proj.s1, hp.post_norm_eps,
                )?;
            } else {
                rt_postnorm_res_add(
                    &self.stream, &self.ws.branch, &layer.post_ffn_norm, &self.ws.x_res,
                    &self.ws.x_res, b_i32, d_i32, hp.post_norm_eps,
                )?;
            }
        }

        rt_rmsnorm(&self.stream, &self.ws.x_res, Some(&self.weights.output_norm), &self.ws.verify_hids, b_i32, d_i32, hp.rms_eps)?;
        match &self.weights.output_head {
            LinearWeight::Q6K { data, k, n } => {
                rt_q6k_gemm_m16(
                    &self.stream, &self.ws.verify_hids, data, &self.ws.logits_m16, &self.ws.ws_xr, b_i32, *k as i32, *n as i32,
                )?;
            }
            _ => self.run_linear(&self.weights.output_head, &self.ws.verify_hids, &self.ws.logits_m16, b_i32, false)?,
        }
        if argmax_only {
            return rt_batch_softcap_argmax(
                &self.stream, &self.ws.logits_m16, b_i32, vocab as i32,
                hp.logit_scale, hp.logit_softcap, true, self.weights.order,
                Some(&self.ws.d_argmax_m16), Some(&self.ws.ws_top64_tmp),
            );
        }
        // Fused scale + tanh softcap + Top-64 in ONE single coalesced GDDR6X read pass!
        rt_batch_softcap_top64(
            &self.stream, &self.ws.logits_m16, b_i32, vocab as i32,
            hp.logit_scale, hp.logit_softcap, self.weights.order,
            &self.ws.d_top64_ids, &self.ws.d_top64_vals, &self.ws.ws_top64_tmp,
        )?;
        Ok(())
    }

    /// Run ONE continuous-batched decode step across `B` independent active sequences (`1 <= B <= 16`)!
    /// - #1: Uses Bucketed Batched Decode CUDA Graphs (`B ∈ {2, 4, 8, 12, 16}` with padded dummy slots) -> ~480-600+ tok/s!
    /// - #6: Auto-dispatches Paged v2 GQA-16 Tensor Core Global Decode when `max_pos > 32,768`!
    /// - v2.14.0 (Bug 3): When `dflash_tap_slots` has any slot `>= 0`, records residual taps during this normal decode step
    ///   and injects them via `df.inject_taps_batched` so DFlash 2 NEVER loses its 2,048-token context on normal steps!
    #[allow(clippy::too_many_arguments)]
    pub fn decode_batched_paged(
        &mut self,
        slots: &[i32],
        positions: &[i32],
        block_tables: &[&[i32]],
        tokens: &[u32],
        params_list: &[SampleParams],
        rng_states: &mut [u64],
        counts_list: &[&HashMap<u32, u32>],
        guards_list: &[Option<&SamplingGuards>],
        logit_biases: &[Option<&HashMap<u32, f32>>],
        abl_on: bool,
        dflash_tap_slots: Option<&[i32]>,
    ) -> Result<Vec<(u32, Option<TokenLogprob>)>> {
        let b = tokens.len();
        ensure!(b >= 1 && b <= self.kv.max_batch && b <= 16, "invalid batch size {b}");
        for (bt, &pos) in block_tables.iter().zip(positions) {
            ensure_reserved(bt, pos as usize, 1, self.kv.max_ctx)?;
        }
        let hp = &self.weights.hparams;
        let vocab = hp.vocab_size;

        let max_pos = positions.iter().copied().max().unwrap_or(0);
        let use_tc_v2 = max_pos > 32_768;
        let record_taps = self.dflash.is_some()
            && self.opts.use_dflash
            && dflash_tap_slots.is_some_and(|s| s.iter().any(|&id| id >= 0));
        let max_bt_len = block_tables.iter().map(|t| t.len()).max().unwrap_or(1).max(1);
        let graph_bucket = if self.opts.use_cuda_graphs && max_bt_len <= self.ws.graph_stride {
            batch_graph_bucket(b)
        } else {
            None
        };

        // 1. Embed B tokens into pinned DDR4 + upload per-seq metadata (padding to bucket when graphing!)
        let launch_b = graph_bucket.unwrap_or(b);
        self.upload_embeddings(tokens, None, launch_b)?;

        let mut pad_slots = [-1i32; 16];
        let mut pad_pos = [-1i32; 16];
        pad_slots[..b].copy_from_slice(slots);
        pad_pos[..b].copy_from_slice(positions);
        let slot_bytes = unsafe { std::slice::from_raw_parts(pad_slots.as_ptr() as *const u8, launch_b * 4) };
        let pos_bytes = unsafe { std::slice::from_raw_parts(pad_pos.as_ptr() as *const u8, launch_b * 4) };
        self.ws.d_batch_slots.copy_from_host(slot_bytes, &self.stream)?;
        self.ws.d_batch_pos.copy_from_host(pos_bytes, &self.stream)?;
        self.note_rows((0..b).map(|r| FedRow {
            slot: pad_slots[r] as usize, position: pad_pos[r] as usize, token: tokens[r], parent: None,
        }));

        let bt_stride = if graph_bucket.is_some() { self.ws.graph_stride } else { max_bt_len };
        if graph_bucket.is_some() {
            // Incremental resident GPU block table update: 0 bytes H2D on 98.4% of decode steps,
            // 4 bytes H2D when a sequence crosses a 64-token page boundary!
            for (r, bt) in block_tables.iter().enumerate() {
                self.upload_resident_table(r, bt)?;
            }
        } else {
            self.resident_bt_valid = false;
            let mut flat_bt = vec![0i32; b * bt_stride];
            for (i, bt) in block_tables.iter().enumerate() {
                flat_bt[i * bt_stride..i * bt_stride + bt.len()].copy_from_slice(bt);
            }
            let bt_bytes = unsafe { std::slice::from_raw_parts(flat_bt.as_ptr() as *const u8, flat_bt.len() * 4) };
            self.ws.d_batch_bt.copy_from_host(bt_bytes, &self.stream)?;
        }

        let argmax_only = self.greedy_argmax && (0..b).all(|i| {
            let p = &params_list[i];
            p.temperature <= 0.0 && !needs_full_host_logits_multi(p, logit_biases[i])
        });
        // 2. Launch captured Bucketed Batched Decode CUDA Graph OR eager fallback!
        if let Some(bucket) = graph_bucket {
            let key = (bucket, abl_on, use_tc_v2, record_taps, false, false, argmax_only);
            if !self.batched_graphs.contains_key(&key) {
                self.stream.sync()?;
                let exec = CudaGraphExec::capture(&self.stream, || {
                    self.record_batched_decode_forward(
                        bucket, self.ws.graph_stride, abl_on, use_tc_v2, record_taps, false, false, argmax_only,
                    )
                })?;
                self.batched_graphs.insert(key, exec);
            }
            self.batched_graphs.get(&key).unwrap().launch(&self.stream)?;
        } else {
            self.record_batched_decode_forward(b, bt_stride, abl_on, use_tc_v2, record_taps, false, false, argmax_only)?;
        }

        // Feed recorded residual taps into owned DFlash 2 slots BEFORE sync so drafter context stays 100% live!
        if record_taps {
            if let Some(df_slots) = dflash_tap_slots {
                let mut inj_df_slots = [-1i32; 16];
                let mut inj_positions = [-1i32; 16];
                for i in 0..b {
                    if df_slots[i] >= 0 {
                        inj_df_slots[i] = df_slots[i];
                        inj_positions[i] = positions[i];
                    }
                }
                let use_cg = self.opts.use_cuda_graphs;
                if let Some(ref mut df) = self.dflash {
                    df.inject_taps_batched(
                        &inj_df_slots,
                        &inj_positions,
                        &self.stream,
                        &self.cublas,
                        &self.ws.ws_wtmp,
                        use_cg,
                    )?;
                }
            }
        }

        if argmax_only {
            let mut ids = [0u8; 64];
            self.ws.d_argmax_m16.copy_to_host(&mut ids[..b * 4], &self.stream)?;
            self.stream.sync()?;
            return ids[..b * 4].chunks_exact(4).enumerate().map(|(i, id)| {
                let best = u32::from_le_bytes(id.try_into().unwrap());
                Ok((self.best_legal(best, i, guards_list[i])?, None))
            }).collect();
        }

        // 3. Copy ONLY real rows `0..b` Top-64 IDs & values back to host (b * 512 B)!
        let id_bytes = unsafe {
            std::slice::from_raw_parts_mut(self.host_top64_ids.as_mut_ptr() as *mut u8, b * 64 * 4)
        };
        self.ws.d_top64_ids.copy_to_host(id_bytes, &self.stream)?;
        self.ws.d_top64_vals.copy_to_f32(&mut self.host_top64_vals[..b * 64], &self.stream)?;
        self.stream.sync()?;

        // 4. Sample each sequence row independently using unified exact semantics!
        let mut out = Vec::with_capacity(b);
        for i in 0..b {
            let p = &params_list[i];
            let counts = counts_list[i];
            let gd = guards_list[i];
            let lb = logit_biases[i];
            let has_pen = p.has_penalties() && !counts.is_empty();
            let has_bias = lb.is_some_and(|m| !m.is_empty());
            let need_full = p.want_logprobs
                || has_bias
                || has_pen
                || (p.temperature > 0.0 && (p.top_k == 0 || p.top_k > 64));

            if need_full {
                self.fetch_logits_m16_rows(i, 1)?;
                let tok_arc = Arc::clone(&self.tokenizer);
                let tracing = self.trace.is_some();
                let row = &mut self.host_logits_m16_mut()[i * vocab..(i + 1) * vocab];
                let dist = tracing.then(|| ExactVerifier::new(p, counts, gd, lb, &tok_arc).drawn_from(row));
                let tok = sample_host_logits_row(row, p, &mut rng_states[i], counts, gd, lb, &tok_arc);
                let lp = if p.want_logprobs {
                    Some(compute_token_logprob(row, tok, p.top_logprobs, &tok_arc))
                } else {
                    None
                };
                if let Some(dist) = dist { self.note(i, tok, dist, false); }
                out.push((tok, lp));
                continue;
            }

            let tok = if p.temperature <= 0.0 {
                self.best_legal(self.host_top64_ids[i * 64], i, gd)?
            } else {
                let (dist, by_shortlist) = self.row_dist(i, p, gd)?;
                let tok = p.draw(&dist, &mut rng_states[i]);
                self.note(i, tok, dist, by_shortlist);
                tok
            };
            out.push((tok, None));
        }
        Ok(out)
    }

    /// Full streaming generation helper (text-only convenience wrapper).
    pub fn generate<F>(
        &mut self,
        slot_id: &str,
        prompt_tokens: &[u32],
        params: &SampleParams,
        on_token: F,
    ) -> Result<(Vec<u32>, GenerationStats)>
    where
        F: FnMut(u32) -> bool,
    {
        self.generate_multimodal_cancellable(slot_id, prompt_tokens, None, params, None, on_token)
    }

    /// Full streaming generation helper supporting both text tokens and projected vision/video embeddings!
    pub fn generate_multimodal<F>(
        &mut self,
        slot_id: &str,
        prompt_tokens: &[u32],
        vision_map: Option<&VisionEmbeddingMap>,
        params: &SampleParams,
        on_token: F,
    ) -> Result<(Vec<u32>, GenerationStats)>
    where
        F: FnMut(u32) -> bool,
    {
        self.generate_multimodal_cancellable(slot_id, prompt_tokens, vision_map, params, None, on_token)
    }

    /// Full streaming generation with optional client-disconnect `cancel` flag, penalties, and JSON FSM!
    pub fn generate_multimodal_cancellable<F>(
        &mut self,
        slot_id: &str,
        prompt_tokens: &[u32],
        vision_map: Option<&VisionEmbeddingMap>,
        params: &SampleParams,
        cancel: Option<&AtomicBool>,
        mut on_token: F,
    ) -> Result<(Vec<u32>, GenerationStats)>
    where
        F: FnMut(u32) -> bool,
    {
        let mut stats = GenerationStats {
            prompt_tokens: prompt_tokens.len(),
            ..Default::default()
        };

        ensure!(prompt_tokens.len() < self.kv.max_ctx, "prompt leaves no generation space");
        let params = &SampleParams {
            max_tokens: params.max_tokens.min(self.kv.max_ctx - prompt_tokens.len()), ..*params
        };
        // The legacy CLI slot map has no projection-mode or media key. Avoid unsafe prefix hits.
        let (cached, park_ms, restore_ms) = if self.abl.as_ref().is_some_and(|a| a.has_gate()) || vision_map.is_some() {
            self.kv.clear_active();
            self.kv.active_slot_id = slot_id.to_string();
            if let Some(df) = self.dflash.as_mut() { df.reset_slot(0, 0, &self.stream)?; }
            (0, 0.0, 0.0)
        } else {
            self.prepare_slot_for_prompt(slot_id, prompt_tokens)?
        };
        stats.cached_tokens = cached;
        stats.park_ms = park_ms;
        stats.restore_ms = restore_ms;

        // Prefill + optional .abl2 GATE refusal switch!
        let (has_abl, has_gate) = match &self.abl {
            Some(a) => (true, a.has_gate()),
            None => (false, false),
        };
        let mut abl_active = has_abl && !has_gate;
        stats.prefill_ms = self.prefill_tokens_with_vision(
            &prompt_tokens[cached..],
            vision_map,
            abl_active,
            has_abl && has_gate,
            cancel,
        )?;
        if has_abl && has_gate {
            let score = self.abl.as_ref().unwrap().read_gate_score(&self.stream)?;
            stats.abl_gate_score = Some(score);
            if score > 0.0 {
                abl_active = true;
                stats.abl_triggered = true;
                eprintln!(
                    "[glimmer-abl] Refusal GATE triggered (score={score:+.4} > 0) — re-prefilling {} tokens with ABL2 projection ON",
                    prompt_tokens.len() - cached
                );
                self.kv.clear_active();
                if let Some(df) = self.dflash.as_mut() { df.reset_slot(0, 0, &self.stream)?; }
                stats.prefill_ms += self.prefill_tokens_with_vision(
                    &prompt_tokens[cached..],
                    vision_map,
                    true,
                    false,
                    cancel,
                )?;
            }
        } else if abl_active {
            stats.abl_triggered = true;
        }

        let mut rng_state = init_rng_state(params.seed);
        let mut generated = Vec::with_capacity(params.max_tokens);
        let mut token_counts: HashMap<u32, u32> = HashMap::new();
        let mut json_guard = if params.json_constrained {
            Some(SamplingGuards {
                json: Some(JsonChannelGuard::new(params.started_in_user, params.json_require_object)),
                tool: None,
            })
        } else {
            None
        };

        let t_dec = Instant::now();
        let mut next_tok = self.sample_next_with_state(params, &mut rng_state, &token_counts, json_guard.as_ref(), None)?;
        if params.max_tokens == 0 || cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            stats.decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
            return Ok((generated, stats));
        }

        // Emit first token from prefill logits
        generated.push(next_tok);
        *token_counts.entry(next_tok).or_insert(0) += 1;
        if let Some(ref mut jg) = json_guard {
            jg.commit_token(next_tok, &self.tokenizer);
            if let Some(reason) = jg.failure() { bail!("{reason}"); }
        }
        let mut keep_going = on_token(next_tok);
        if !keep_going
            || next_tok == EOS_ID
            || next_tok == EOT_ID
            || generated.len() >= params.max_tokens
            || cancel.is_some_and(|c| c.load(Ordering::Relaxed))
        {
            stats.decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
            stats.generated_tokens = generated.len();
            return Ok((generated, stats));
        }

        if self.dflash.is_some() && self.opts.use_dflash {
            let vocab = self.weights.hparams.vocab_size;
            let mut batch = Vec::with_capacity(16);
            let mut argmax_bytes = [0u8; 64];

            while generated.len() < params.max_tokens && keep_going {
                if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                    break;
                }
                let params = &params.after(generated.len());
                let pos = self.kv.seq_len();
                let room_ctx = self.kv.max_ctx.saturating_sub(pos + 1);
                let room_gen = params.max_tokens - generated.len() - 1;
                let max_offer = room_ctx.min(room_gen).min(15);

                // 1. Draft 0..=max_offer proposals using DFlash 2 drafter + bilinear selector
                let t_dr = Instant::now();
                let proposals = if max_offer > 0 {
                    let df = self.dflash.as_mut().unwrap();
                    df.draft_block(
                        &self.stream,
                        &self.cublas,
                        &self.weights,
                        next_tok,
                        pos,
                        max_offer,
                        &self.ws.ws_wtmp,
                        &self.ws.logits_m16,
                        &self.ws.part_o,
                        &self.ws.part_m,
                        &self.ws.part_l,
                        self.opts.dflash_min_p,
                        self.opts.use_cuda_graphs,
                        params.temperature,
                        params.top_p,
                        &mut rng_state,
                    )?
                } else {
                    Vec::new()
                };
                stats.dflash_draft_ms += t_dr.elapsed().as_secs_f64() * 1000.0;

                // 2. Verify [next_tok, draft_tokens...] in a single batched target forward pass (M = 1..=16)
                let t_vf = self.start_verify()?;
                batch.clear();
                batch.push(next_tok);
                for p in &proposals {
                    batch.push(p.token);
                }
                let m = batch.len();
                self.verify_batch(&batch, abl_active)?;

                // The greedy shortcut below doesn't watch for a guard that switches on mid-step.
                let need_full_host =
                    json_guard.is_some() || needs_full_host_logits_multi(params, None);

                // 3. Exact lossless verification (shared with paged verify path)!
                let mut accept = 0usize;
                let bonus: u32;
                if params.temperature <= 0.0 && !need_full_host {
                    self.ws.d_argmax_m16.copy_to_host(&mut argmax_bytes[..m * 4], &self.stream)?;
                    self.stream.sync()?;
                    let mut chosen = 0u32;
                    for i in 0..m {
                        let tid = u32::from_le_bytes(argmax_bytes[i * 4..(i + 1) * 4].try_into().unwrap());
                        chosen = tid;
                        if i < proposals.len() && tid == proposals[i].token {
                            accept += 1;
                        } else {
                            break;
                        }
                    }
                    bonus = chosen;
                } else {
                    let use_gpu_top64 = !need_full_host;
                    if use_gpu_top64 {
                        rt_batch_top64(
                            &self.stream,
                            &self.ws.logits_m16,
                            m as i32,
                            vocab as i32,
                            self.weights.order,
                            &self.ws.d_top64_ids,
                            &self.ws.d_top64_vals,
                            &self.ws.ws_top64_tmp,
                        )?;
                        let id_bytes = unsafe {
                            std::slice::from_raw_parts_mut(
                                self.host_top64_ids.as_mut_ptr() as *mut u8,
                                m * 64 * 4,
                            )
                        };
                        self.ws.d_top64_ids.copy_to_host(id_bytes, &self.stream)?;
                        self.ws.d_top64_vals.copy_to_f32(&mut self.host_top64_vals[..m * 64], &self.stream)?;
                        self.stream.sync()?;
                    }
                    let (acc, bon) = self.verify_sequence_rows(
                        0,
                        m,
                        &proposals,
                        params,
                        &mut rng_state,
                        &token_counts,
                        json_guard.as_ref(),
                        None,
                        use_gpu_top64,
                    )?;
                    accept = acc;
                    bonus = bon;
                }

                // 4. Commit [next_tok, drafts[0..accept]] to target KV + inject their residual taps into DFlash 2!
                let n_commit = accept + 1;
                self.inject_solo_taps(n_commit)?;
                self.kv.active_tokens.extend_from_slice(&batch[..n_commit]);
                stats.dflash_verify_ms += self.verify_ms(t_vf)?;
                stats.dflash_steps += 1;
                stats.dflash_drafted += proposals.len();
                stats.dflash_verified += accept;

                // 5. Stream accepted drafts + bonus token
                let mut stopped = false;
                for (d, tok) in proposals[..accept]
                    .iter()
                    .map(|p| p.token)
                    .chain(std::iter::once(bonus)).enumerate()
                {
                    if d < accept {
                        stats.dflash_accepted += 1;
                        stats.dflash_depth_accepts[d] += 1;
                    }
                    generated.push(tok);
                    *token_counts.entry(tok).or_insert(0) += 1;
                    if let Some(ref mut jg) = json_guard {
                        jg.commit_token(tok, &self.tokenizer);
                        if let Some(reason) = jg.failure() { bail!("{reason}"); }
                    }
                    keep_going = on_token(tok);
                    if !keep_going
                        || tok == EOS_ID
                        || tok == EOT_ID
                        || generated.len() >= params.max_tokens
                        || cancel.is_some_and(|c| c.load(Ordering::Relaxed))
                    {
                        stopped = true;
                        break;
                    }
                }
                if stopped {
                    break;
                }
                next_tok = bonus;
            }
        } else {
            while generated.len() < params.max_tokens {
                let params = &params.after(generated.len());
                if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                    break;
                }
                self.decode_one(next_tok, abl_active)?;
                next_tok = self.sample_next_with_state(params, &mut rng_state, &token_counts, json_guard.as_ref(), None)?;
                generated.push(next_tok);
                *token_counts.entry(next_tok).or_insert(0) += 1;
                if let Some(ref mut jg) = json_guard {
                    jg.commit_token(next_tok, &self.tokenizer);
                    if let Some(reason) = jg.failure() { bail!("{reason}"); }
                }
                keep_going = on_token(next_tok);
                if !keep_going || next_tok == EOS_ID || next_tok == EOT_ID {
                    break;
                }
            }
        }

        stats.decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
        stats.generated_tokens = generated.len();
        Ok((generated, stats))
    }
}

/// The recipient in a message header such as ` to=user` or `assistant to=self`.
fn header_recipient(header: &[u8]) -> String {
    let header = String::from_utf8_lossy(header);
    let h = header.trim().trim_start_matches("assistant").trim();
    h.strip_prefix("to=").unwrap_or(h).trim().to_string()
}

/// Apply the JSON FSM to every channel rendered as content by the stream parser
/// (leaving `to=self` private reasoning completely free!).
#[derive(Clone)]
pub struct JsonChannelGuard {
    in_header: bool,
    header_buf: Vec<u8>,
    in_user: bool,
    fsm: JsonFsm,
    failed: bool,
}

impl JsonChannelGuard {
    pub fn new(started_in_user: bool, require_object: bool) -> Self {
        Self::from_schema(started_in_user, CompiledSchema::any(require_object))
    }

    pub fn from_schema(started_in_user: bool, schema: Arc<CompiledSchema>) -> Self {
        Self {
            in_header: !started_in_user,
            header_buf: Vec::new(),
            in_user: started_in_user,
            fsm: JsonFsm::from_schema(schema),
            failed: false,
        }
    }

    pub fn allows_token(&self, tok_id: u32, tok: &GlimmerTokenizer) -> bool {
        if tok_id == EOT_ID || tok_id == EOS_ID {
            return self.fsm.is_complete();
        }
        if !self.in_user {
            return true;
        }
        tok.token_bytes(tok_id).is_some_and(|raw| !raw.is_empty() && self.fsm.can_accept_bytes(raw))
    }

    pub fn commit_token(&mut self, tok_id: u32, tok: &GlimmerTokenizer) {
        match tok_id {
            START_ID | EOM_ID | EOT_ID | EOS_ID => {
                self.failed |= (self.in_user || matches!(tok_id, EOT_ID | EOS_ID)) && !self.fsm.is_complete();
                self.in_header = true;
                self.in_user = false;
                self.header_buf.clear();
            }
            MESSAGE_ID => {
                if !self.in_header { return; }
                self.in_header = false;
                self.in_user = Channel::from_header(&String::from_utf8_lossy(&self.header_buf)) == Channel::Content;
                self.header_buf.clear();
            }
            _ => {
                if let Some(raw) = tok.token_bytes(tok_id) {
                    if self.in_header {
                        self.header_buf.extend_from_slice(raw);
                    } else if self.in_user {
                        self.failed |= !self.fsm.advance_bytes(raw);
                    }
                }
            }
        }
    }
}

/// The channel on which the model usually says what it is about to do before it calls a tool.
const NOTE_CHANNEL: &str = "commentary";

/// The message headers that are legal at some point, sorted.
struct HeaderSet(Vec<String>);

impl HeaderSet {
    fn new<'a>(recipients: impl Iterator<Item = &'a str>, may_omit_recipient: bool) -> Self {
        let mut all: Vec<String> =
            recipients.flat_map(|r| [format!(" to={r}"), format!("assistant to={r}"), format!("to={r}")]).collect();
        if may_omit_recipient {
            all.extend([String::new(), "assistant".to_string()]);
        }
        all.sort_unstable();
        all.dedup();
        Self(all)
    }

    fn starting_with(&self, prefix: &[u8]) -> &[String] {
        let from = &self.0[self.0.partition_point(|h| h.as_bytes() < prefix)..];
        &from[..from.partition_point(|h| h.as_bytes().starts_with(prefix))]
    }

    fn contains(&self, header: &[u8]) -> bool {
        self.starting_with(header).first().is_some_and(|h| h.as_bytes() == header)
    }
}

/// Decides who the model may address, and applies a tool's schema to the messages sent to that tool.
///
/// Every request has one, also without tools: a message to a tool the request did not declare would
/// reach the client as a call it never offered.
#[derive(Clone)]
pub struct ToolCallChannelGuard {
    /// The tools this request may call.
    schemas: Arc<BTreeMap<String, Arc<ToolParamSchema>>>,
    /// Legal headers normally, before a required call, before a required call once there was a note, and
    /// after the only call.
    headers: Arc<[HeaderSet; 4]>,
    in_header: bool,
    header_buf: Vec<u8>,
    active_fsm: Option<ToolCallFsm>,
    require_tool_call: bool,
    single_call: bool,
    /// A JSON answer has to follow the only call.
    answer_due: bool,
    emitted_tool_call: bool,
    /// The model has already written its note on the `commentary` channel.
    noted: bool,
    failed: bool,
}

impl ToolCallChannelGuard {
    /// `started_in_user` means the prompt already opened the answer (`to=user<|message|>`), so the
    /// first tokens are text rather than a message header. With `forced_tool_prefix`, the prompt already
    /// opened a call, and its tool is the only one that may be called.
    pub fn new(
        tools: &[serde_json::Value],
        forced_tool_prefix: Option<&str>,
        started_in_user: bool,
        require_tool_call: bool,
        allow_self_before_tool: bool,
    ) -> Self {
        let mut schemas = ToolParamSchema::compile_tool_map(tools);
        let forced = forced_tool_prefix.and_then(|p| p.split_once("<|message|>"));
        let forced = forced.map(|(header, body)| (header_recipient(header.as_bytes()), body));
        schemas.retain(|name, _| {
            Channel::is_tool_name(name) && forced.as_ref().is_none_or(|(only, _)| only == name)
        });
        let names = || schemas.keys().map(String::as_str);
        let own = allow_self_before_tool.then_some("self");
        let headers = [
            HeaderSet::new(["self", "user", NOTE_CHANNEL].into_iter().chain(names()), true),
            // Without the note, a model that wants to write one is pushed straight into a tool name and
            // may pick an unrelated tool. Only one note, so the call has to follow.
            HeaderSet::new(std::iter::once(NOTE_CHANNEL).chain(own).chain(names()), false),
            HeaderSet::new(own.into_iter().chain(names()), false),
            HeaderSet::new(std::iter::once("user"), true),
        ];
        let mut guard = Self {
            headers: Arc::new(headers),
            schemas: Arc::new(schemas),
            in_header: forced_tool_prefix.is_none() && !started_in_user,
            header_buf: Vec::new(),
            active_fsm: None,
            require_tool_call,
            single_call: false,
            answer_due: false,
            emitted_tool_call: false,
            noted: false,
            failed: false,
        };
        if let Some((name, body)) = forced {
            if let Some(sc) = guard.schemas.get(&name) {
                let mut fsm = ToolCallFsm::new(Arc::clone(sc));
                guard.failed = !fsm.advance_bytes(body.as_bytes());
                guard.active_fsm = Some(fsm);
                guard.emitted_tool_call = true;
            }
        }
        // The call that was asked for can't be made. Any other reply would look like a success.
        guard.failed |= (forced_tool_prefix.is_some() && guard.active_fsm.is_none())
            || (require_tool_call && guard.schemas.is_empty());
        guard
    }

    /// Allow no more than one call. It ends the reply, unless an answer in JSON is due. A model that wanted
    /// to make another call would otherwise go on announcing it until it runs out of tokens.
    pub fn allow_single_call(mut self, single: bool, answer_due: bool) -> Self {
        self.single_call = single;
        self.answer_due = answer_due;
        self
    }

    /// The tools this request may call.
    pub fn tool_names(&self) -> impl Iterator<Item = &str> {
        self.schemas.keys().map(String::as_str)
    }

    fn must_call(&self) -> bool {
        self.require_tool_call && !self.emitted_tool_call
    }

    fn headers(&self) -> &HeaderSet {
        &self.headers[match self.emitted_tool_call {
            false if self.require_tool_call => 1 + usize::from(self.noted),
            true if self.single_call => 3,
            _ => 0,
        }]
    }

    pub fn allows_token(&self, tok_id: u32, tok: &GlimmerTokenizer) -> bool {
        if let Some(ref fsm) = self.active_fsm {
            if tok_id == EOT_ID || tok_id == EOM_ID || tok_id == EOS_ID {
                return fsm.can_end() && (tok_id != EOM_ID || !self.single_call || self.answer_due);
            }
            return tok.token_bytes(tok_id).is_some_and(|raw| !raw.is_empty() && fsm.can_accept_bytes(raw));
        }
        if !self.in_header {
            // Private reasoning, a note or the answer: free text, but a required call must still follow.
            return !(matches!(tok_id, EOT_ID | EOS_ID) && self.must_call());
        }
        match tok_id {
            START_ID => self.header_buf.is_empty(),
            EOT_ID | EOS_ID => self.header_buf.is_empty() && !self.must_call(),
            MESSAGE_ID => self.headers().contains(&self.header_buf),
            _ => tok.token_bytes(tok_id).filter(|raw| !raw.is_empty()).is_some_and(|raw| {
                !self.headers().starting_with(&[self.header_buf.as_slice(), raw].concat()).is_empty()
            }),
        }
    }

    /// Every token with bytes that `allows_token` accepts inside a header, by following the headers through the
    /// tree of tokens.
    fn header_tokens(&self, tok: &GlimmerTokenizer) -> Vec<u32> {
        // The headers that are still possible, and how much of them has been written.
        let start = (self.headers().starting_with(&self.header_buf), self.header_buf.len());
        let write = |(left, at): &mut (&[String], usize), byte: u8| {
            // They are sorted and the same up to here, so those that go on with `byte` are next to each other.
            let from = &left[left.partition_point(|h| h.as_bytes().get(*at) < Some(&byte))..];
            *left = &from[..from.partition_point(|h| h.as_bytes().get(*at) == Some(&byte))];
            *at += 1;
            !left.is_empty()
        };
        tok.tree().accepted(&start, write, usize::MAX).unwrap_or_default()
    }

    pub fn commit_token(&mut self, tok_id: u32, tok: &GlimmerTokenizer) {
        match tok_id {
            START_ID | EOM_ID | EOT_ID | EOS_ID => {
                self.failed |= self.active_fsm.take().is_some_and(|fsm| !fsm.can_end())
                    || (matches!(tok_id, EOT_ID | EOS_ID) && self.must_call());
                self.in_header = true;
                self.header_buf.clear();
            }
            MESSAGE_ID => {
                if self.in_header {
                    self.failed |= !self.headers().contains(&self.header_buf);
                }
                self.in_header = false;
                let recipient = header_recipient(&self.header_buf);
                self.noted |= recipient == NOTE_CHANNEL;
                self.active_fsm = self.schemas.get(&recipient).map(|sc| ToolCallFsm::new(Arc::clone(sc)));
                self.emitted_tool_call |= self.active_fsm.is_some();
                self.header_buf.clear();
            }
            _ => {
                if let Some(raw) = tok.token_bytes(tok_id) {
                    if self.in_header {
                        self.header_buf.extend_from_slice(raw);
                    } else if let Some(ref mut fsm) = self.active_fsm {
                        self.failed |= !fsm.advance_bytes(raw);
                    }
                }
            }
        }
    }
}

/// Combined channel-aware constrained decoding guards (JSON Schema on `to=user` + ATEM Schema on `to=<tool>`).
#[derive(Clone, Default)]
pub struct SamplingGuards {
    pub json: Option<JsonChannelGuard>,
    pub tool: Option<ToolCallChannelGuard>,
}

/// How much the guards rule out at the current position.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Limits {
    Nothing,
    /// Only `EOT_ID` and `EOS_ID`: the reply still owes a JSON answer or a tool call.
    Ending,
    /// Whatever a matcher or the message header doesn't accept.
    Matched,
}

/// Steps in the tree of tokens after which looking at the whole vocabulary is no slower.
const MOST_TREE_STEPS: usize = 4000;

/// Cheap per-token checks for the guards' current state, computed once per sampled token. They decide
/// almost the whole vocabulary without running a matcher.
struct TokenPrefilter {
    /// The complete list of legal tokens, where that is short enough to write down.
    only: Option<Vec<u32>>,
    /// Bytes a legal token may start with, if known.
    first_byte: Option<[u64; 4]>,
    /// Tokens with all of these `TOKEN_*` flags are legal (0 = no shortcut). Set inside free text.
    free_flags: u8,
}

impl TokenPrefilter {
    #[inline]
    fn allows(&self, tid: u32, gd: &SamplingGuards, tok: &GlimmerTokenizer) -> bool {
        // Control tokens have no bytes; the guards decide on them directly.
        if let Some(bytes) = tok.token_bytes(tid) {
            if self.free_flags != 0 && tok.token_flags(tid) & self.free_flags == self.free_flags {
                return true;
            }
            let starts_with = |m: [u64; 4]| bytes.first().is_some_and(|b| m[usize::from(b >> 6)] >> (b & 63) & 1 != 0);
            if self.first_byte.is_some_and(|m| !starts_with(m)) {
                return false;
            }
        }
        gd.allows_token(tid, tok)
    }
}

impl SamplingGuards {
    #[inline]
    pub fn has_any(&self) -> bool {
        self.json.is_some() || self.tool.is_some()
    }

    /// True inside a JSON answer or a tool call, where a matcher follows every token.
    #[inline]
    fn in_matched_text(&self) -> bool {
        self.json.as_ref().is_some_and(|g| g.in_user) || self.tool.as_ref().is_some_and(|g| g.active_fsm.is_some())
    }

    /// Samplers must leave out what the guards forbid *before* they apply top-k, min-p and top-p. A token
    /// that was only rejected afterwards would already have pushed a legal one out of the top k.
    #[inline]
    fn limits(&self) -> Limits {
        if self.in_matched_text() || self.tool.as_ref().is_some_and(|t| t.in_header) {
            return Limits::Matched;
        }
        let json_done = self.tool_terminal(EOT_ID) || self.json.as_ref().is_none_or(|j| j.fsm.is_complete());
        if json_done && !self.tool.as_ref().is_some_and(|t| t.must_call()) {
            Limits::Nothing
        } else {
            Limits::Ending
        }
    }

    /// Set if the reply broke its constraints. That can only happen if no token was legal, in which
    /// case the sampler ends the reply; the client must get an error, not half a JSON document.
    pub fn failure(&self) -> Option<&'static str> {
        if self.json.as_ref().is_some_and(|g| g.failed) {
            Some("no token could continue the JSON output under the requested schema")
        } else if self.tool.as_ref().is_some_and(|g| g.failed) {
            Some("no token could continue the tool call under the tool's schema, or the tool was not declared")
        } else {
            None
        }
    }

    fn prefilter(&self, tok: &GlimmerTokenizer) -> TokenPrefilter {
        if let Some(tool) = self.tool.as_ref().filter(|t| t.in_header) {
            let mut only = tool.header_tokens(tok);
            only.extend([START_ID, MESSAGE_ID, EOM_ID, EOT_ID, EOS_ID]);
            only.retain(|&id| self.allows_token(id, tok));
            only.sort_unstable();
            return TokenPrefilter { only: Some(only), first_byte: None, free_flags: 0 };
        }
        let json = self.json.as_ref().filter(|g| g.in_user);
        let (first_byte, free_flags) = match (json, self.tool.as_ref().and_then(|t| t.active_fsm.as_ref())) {
            (Some(j), None) => {
                (Some(j.fsm.allowed_first_byte_mask()), if j.fsm.in_free_text() { TOKEN_PLAIN_JSON } else { 0 })
            }
            (None, Some(fsm)) => (
                Some(fsm.allowed_first_byte_mask()),
                if fsm.in_free_text() {
                    TOKEN_NO_TAG
                } else if fsm.in_free_json_text() {
                    TOKEN_NO_TAG | TOKEN_PLAIN_JSON
                } else {
                    0
                },
            ),
            _ => (None, 0),
        };
        TokenPrefilter { only: None, first_byte, free_flags }
    }

    /// Every legal token inside a JSON answer or a tool call, or `None` if there are many. Between two strings only
    /// a few can come next. Then this is far cheaper than asking about the whole vocabulary.
    fn few_legal_tokens(&self, pre: &TokenPrefilter, tok: &GlimmerTokenizer) -> Option<Vec<u32>> {
        if pre.free_flags != 0 {
            return None; // inside free text
        }
        let json = self.json.as_ref().filter(|g| g.in_user);
        let mut legal = match (json, self.tool.as_ref().and_then(|t| t.active_fsm.as_ref())) {
            (Some(j), None) => tok.tree().accepted(&j.fsm, |fsm, b| fsm.advance_bytes(&[b]), MOST_TREE_STEPS)?,
            (None, Some(fsm)) => tok.tree().accepted(fsm, |fsm, b| fsm.advance_bytes(&[b]), MOST_TREE_STEPS)?,
            _ => return None,
        };
        // Of the tokens without bytes, only these can be legal here.
        legal.extend([EOM_ID, EOT_ID, EOS_ID].into_iter().filter(|&id| self.allows_token(id, tok)));
        Some(legal)
    }

    // A tool-only turn has its own end condition. A visible JSON reply, once
    // started, must still finish, even if the model changes channels.
    fn tool_terminal(&self, id: u32) -> bool {
        matches!(id, EOT_ID | EOS_ID)
            && self.tool.as_ref().is_some_and(|t| t.emitted_tool_call)
            && self.json.as_ref().is_some_and(|j| !j.in_user)
    }

    pub fn allows_token(&self, tok_id: u32, tok: &GlimmerTokenizer) -> bool {
        (self.tool_terminal(tok_id) || self.json.as_ref().is_none_or(|j| j.allows_token(tok_id, tok)))
            && self.tool.as_ref().is_none_or(|t| t.allows_token(tok_id, tok))
    }

    pub fn commit_token(&mut self, tok_id: u32, tok: &GlimmerTokenizer) {
        if !self.tool_terminal(tok_id) {
            if let Some(ref mut j) = self.json {
                j.commit_token(tok_id, tok);
            }
        }
        if let Some(ref mut t) = self.tool {
            t.commit_token(tok_id, tok);
        }
    }
}

/// Compute exact numerically-stable full-vocab log-probability (`f64` logsumexp) and optional `top_logprobs`!
fn compute_token_logprob(
    logits_row: &[f32],
    chosen: u32,
    top_n: usize,
    tok: &GlimmerTokenizer,
) -> TokenLogprob {
    let mut max_l = f32::NEG_INFINITY;
    for &v in logits_row {
        if v > max_l {
            max_l = v;
        }
    }
    let max_d = max_l as f64;
    let mut sum_exp = 0.0f64;
    for &v in logits_row {
        sum_exp += ((v as f64) - max_d).exp();
    }
    let lse = max_d + sum_exp.ln();
    let chosen_val = logits_row.get(chosen as usize).copied().unwrap_or(max_l);
    let chosen_lp = ((chosen_val as f64) - lse) as f32;
    let chosen_piece = tok.decode_token(chosen);

    let mut top_logprobs = Vec::new();
    let k = top_n.min(20);
    if k > 0 {
        let mut top: Vec<(u32, f32)> = Vec::with_capacity(k * 2 + 1);
        let mut min_v = f32::NEG_INFINITY;
        for (i, &v) in logits_row.iter().enumerate() {
            if top.len() < k || v > min_v {
                top.push((i as u32, v));
                if top.len() > k * 2 {
                    top.sort_unstable_by(cmp_logit_desc_id_asc);
                    top.truncate(k);
                    min_v = top.last().unwrap().1;
                }
            }
        }
        top.sort_unstable_by(cmp_logit_desc_id_asc);
        top.truncate(k);
        top_logprobs.reserve(top.len());
        for (id, v) in top {
            let piece = tok.decode_token(id);
            let bytes = tok
                .token_bytes(id)
                .map(|b| b.to_vec())
                .unwrap_or_else(|| piece.as_bytes().to_vec());
            top_logprobs.push(TopLogprobItem {
                token: piece,
                logprob: ((v as f64) - lse) as f32,
                bytes,
            });
        }
    }

    let bytes = tok
        .token_bytes(chosen)
        .map(|b| b.to_vec())
        .unwrap_or_else(|| chosen_piece.as_bytes().to_vec());
    TokenLogprob {
        token: chosen_piece,
        logprob: chosen_lp,
        bytes,
        top_logprobs,
    }
}

/// Best score first, and the smaller ID first among equal scores, like the ranking kernels (`df_better`).
/// To them -0 and +0 are equal; adding +0 makes them the same number.
#[inline]
fn cmp_logit_desc_id_asc(a: &(u32, f32), b: &(u32, f32)) -> std::cmp::Ordering {
    (b.1 + 0.0).total_cmp(&(a.1 + 0.0)).then_with(|| a.0.cmp(&b.0))
}

#[inline]
fn argmax_smallest_idx(logits: &[f32]) -> u32 {
    let mut best_id = 0u32;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_id = i as u32;
        }
    }
    best_id
}

/// True if the rows of a speculative step have to be decided from their complete scores.
/// Otherwise the GPU's argmax or Top-64 decides them, and only a row that those can't settle (such as one
/// in a message header, or after a guard became active within the step) is fetched in full (808 KB).
#[inline]
fn needs_full_host_logits_multi(
    params: &SampleParams,
    logit_bias: Option<&HashMap<u32, f32>>,
) -> bool {
    params.want_logprobs
        || params.has_penalties()
        || logit_bias.is_some_and(|b| !b.is_empty())
        || (params.temperature > 0.0 && (params.top_k == 0 || params.top_k > 64))
}

fn sample_host_logits_row(
    row: &mut [f32],
    params: &SampleParams,
    rng_state: &mut u64,
    counts: &HashMap<u32, u32>,
    guards: Option<&SamplingGuards>,
    logit_bias: Option<&HashMap<u32, f32>>,
    tok: &GlimmerTokenizer,
) -> u32 {
    if params.has_penalties() && !counts.is_empty() {
        apply_penalties_row(row, counts, params);
    }
    if let Some(lb) = logit_bias {
        apply_logit_bias_row(row, lb);
    }
    if let Some(gd) = guards.filter(|g| g.limits() != Limits::Nothing) {
        if params.temperature <= 0.0 {
            pick_best_guarded_token(row, gd, tok)
        } else {
            params.draw(&target_dist_guarded(row, params, gd, tok), rng_state)
        }
    } else if params.temperature <= 0.0 {
        argmax_smallest_idx(row)
    } else if params.race().is_none() && params.top_k == 0 && params.min_p == 0.0 && params.top_p >= 1.0
        && unrestricted_draw_enabled()
    {
        sample_unsorted(row, params.temperature, rng_state)
    } else {
        let dist = build_target_dist(row, params.temperature, params.top_k, params.min_p, params.top_p);
        params.draw(&dist, rng_state)
    }
}

fn target_dist_guarded(
    row: &[f32],
    p: &SampleParams,
    gd: &SamplingGuards,
    tok: &GlimmerTokenizer,
) -> Vec<(u32, f32)> {
    build_target_dist_guarded(row, p.temperature, p.top_k, p.min_p, p.top_p, gd, tok)
}

/// The target distribution of one row from its 64 best tokens (`1 <= top_k <= 64`), or `None` if it takes
/// the complete scores to know the best `top_k` *legal* tokens.
///
/// The list is sorted by score and then ID, like everywhere else. So if `top_k` of its tokens are legal,
/// they are the best legal ones: a token that isn't listed ranks below all of them.
fn dist_from_top64(
    ids: &[u32],
    vals: &[f32],
    p: &SampleParams,
    guards: Option<&SamplingGuards>,
    tok: &GlimmerTokenizer,
) -> Option<Vec<(u32, f32)>> {
    let Some(gd) = guards.filter(|g| g.limits() != Limits::Nothing) else {
        return Some(build_target_dist_from_topk(ids, vals, p.temperature, p.top_k, p.min_p, p.top_p));
    };
    let pre = gd.prefilter(tok);
    if pre.only.as_ref().is_some_and(|only| only.len() < p.top_k) {
        return None; // not that many legal tokens in the whole vocabulary
    }
    let legal = ids.iter().zip(vals).filter(|(id, _)| pre.allows(**id, gd, tok));
    let (ids, vals): (Vec<u32>, Vec<f32>) = legal.take(p.top_k).unzip();
    (ids.len() == p.top_k)
        .then(|| build_target_dist_from_topk(&ids, &vals, p.temperature, p.top_k, p.min_p, p.top_p))
}

fn verify_tree_step_stochastic(
    p_dist: &[(u32, f32)],
    tree: &DraftTree,
    cur: usize,
    race: Option<Race>,
    rng_state: &mut u64,
) -> (u32, Option<usize>) {
    if let Some(race) = race {
        let node = &tree.nodes[cur];
        let tid = race.draw(node.depth as usize, p_dist);
        let child = node.children.iter().copied().find(|&i| tree.nodes[i].token == tid);
        return (tid, child);
    }
    let children = &tree.nodes[cur].children;
    if children.is_empty() {
        return (sample_from_dist(p_dist, rng_state), None);
    }

    // Exact TVD=0 Multi-Child Max-Coupling:
    // Accept distinct child x_j with exact target probability p(x_j); on miss sample from p restricted to V \ C.
    let mut child_ps = [0.0f32; 16];
    let mut sum_c = 0.0f64;
    let mut last_pos_child: Option<usize> = None;
    for (ci, &c_idx) in children.iter().enumerate() {
        let c_tok = tree.nodes[c_idx].token;
        let p_c = p_dist.iter().find(|(id, _)| *id == c_tok).map(|(_, p)| *p).unwrap_or(0.0);
        child_ps[ci] = p_c;
        sum_c += f64::from(p_c);
        if p_c > 0.0 {
            last_pos_child = Some(c_idx);
        }
    }
    let total: f64 = p_dist.iter().map(|&(_, p)| f64::from(p)).sum();
    let u = xorshift64(rng_state) * total;
    if u < sum_c {
        let mut rem_u = u;
        let mut picked = last_pos_child.unwrap_or(children[0]);
        for (ci, &c_idx) in children.iter().enumerate() {
            rem_u -= f64::from(child_ps[ci]);
            if rem_u < 0.0 {
                picked = c_idx;
                break;
            }
        }
        return (tree.nodes[picked].token, Some(picked));
    }

    let mut rem_dist: Vec<(u32, f32)> = Vec::with_capacity(p_dist.len());
    let mut rem_sum = 0.0f64;
    for &(id, p) in p_dist {
        if !children.iter().any(|&c| tree.nodes[c].token == id) {
            rem_dist.push((id, p));
            rem_sum += f64::from(p);
        }
    }
    if rem_sum > 0.0 {
        (sample_from_dist(&rem_dist, rng_state), None)
    } else if let Some(c_idx) = last_pos_child {
        (tree.nodes[c_idx].token, Some(c_idx))
    } else {
        (sample_from_dist(p_dist, rng_state), None)
    }
}

/// The node before node `j`, from the mask of its ancestors and itself: the last ancestor.
fn tree_parent(mask: u32, j: usize) -> Option<usize> {
    (mask & !(1 << j)).checked_ilog2().map(|p| p as usize)
}

/// Exact sampling from full host logits while walking the rows of one speculative step. Penalties and
/// guards advance with every token, so each row sees the state the accepted path actually reached.
struct ExactVerifier<'a> {
    offset: usize,
    params: &'a SampleParams,
    logit_bias: Option<&'a HashMap<u32, f32>>,
    tok: &'a GlimmerTokenizer,
    counts: Option<HashMap<u32, u32>>,
    guards: Option<SamplingGuards>,
}

impl<'a> ExactVerifier<'a> {
    fn new(
        params: &'a SampleParams,
        counts: &HashMap<u32, u32>,
        guards: Option<&SamplingGuards>,
        logit_bias: Option<&'a HashMap<u32, f32>>,
        tok: &'a GlimmerTokenizer,
    ) -> Self {
        Self {
            params,
            logit_bias,
            tok,
            offset: 0,
            counts: params.has_penalties().then(|| counts.clone()),
            guards: guards.cloned(),
        }
    }

    fn commit(&mut self, tid: u32) {
        self.offset += 1;
        if let Some(ref mut gd) = self.guards {
            gd.commit_token(tid, self.tok);
        }
        if let Some(ref mut counts) = self.counts {
            *counts.entry(tid).or_insert(0) += 1;
        }
    }

    /// Apply penalties and bias to `row` in place.
    fn adjust(&self, row: &mut [f32]) {
        if let Some(counts) = self.counts.as_ref().filter(|c| !c.is_empty()) {
            apply_penalties_row(row, counts, self.params);
        }
        if let Some(lb) = self.logit_bias {
            apply_logit_bias_row(row, lb);
        }
    }

    fn limiting(&self) -> Option<&SamplingGuards> {
        self.guards.as_ref().filter(|g| g.limits() != Limits::Nothing)
    }

    fn greedy(&self, row: &[f32]) -> u32 {
        match self.limiting() {
            Some(gd) => pick_best_guarded_token(row, gd, self.tok),
            None => argmax_smallest_idx(row),
        }
    }

    /// For checks: what the next token will be drawn from, or nothing if the best one is taken.
    fn drawn_from(&self, row: &[f32]) -> Vec<(u32, f32)> {
        if self.params.temperature <= 0.0 { Vec::new() } else { self.distribution(row) }
    }

    fn distribution(&self, row: &[f32]) -> Vec<(u32, f32)> {
        let p = self.params;
        match self.limiting() {
            Some(gd) => target_dist_guarded(row, p, gd, self.tok),
            None => build_target_dist(row, p.temperature, p.top_k, p.min_p, p.top_p),
        }
    }

    /// Choose the token after tree node `cur`, and the child holding it, if it was drafted.
    fn tree_step(
        &mut self,
        row: &mut [f32],
        tree: &DraftTree,
        cur: usize,
        rng_state: &mut u64,
    ) -> (u32, Option<usize>) {
        self.adjust(row);
        let (tid, next) = if self.params.temperature <= 0.0 {
            let tid = self.greedy(row);
            (tid, tree.nodes[cur].children.iter().copied().find(|&c| tree.nodes[c].token == tid))
        } else {
            verify_tree_step_stochastic(&self.distribution(row), tree, cur, self.params.race(), rng_state)
        };
        self.commit(tid);
        (tid, next)
    }

    /// Choose the next token of a linear draft, and whether it accepts `proposal`.
    fn sequence_step(
        &mut self,
        row: &mut [f32],
        proposal: Option<&crate::dflash::DraftProposal>,
        rng_state: &mut u64,
    ) -> (u32, bool) {
        self.adjust(row);
        let (tid, accepted) = if self.params.temperature <= 0.0 {
            let tid = self.greedy(row);
            (tid, proposal.is_some_and(|p| p.token == tid))
        } else {
            verify_proposal(&self.distribution(row), proposal, self.params.race(), self.offset, rng_state)
        };
        self.commit(tid);
        (tid, accepted)
    }
}

fn verify_proposal(dist: &[(u32, f32)], proposal: Option<&crate::dflash::DraftProposal>,
                   race: Option<Race>, offset: usize, rng: &mut u64) -> (u32, bool) {
    if let Some(race) = race {
        let id = race.draw(offset, dist);
        return (id, proposal.is_some_and(|p| p.token == id));
    }
    let Some(prop) = proposal else { return (sample_from_dist(dist, rng), false) };
    // Rounded probabilities don't add up to exactly 1. Both samplers draw in proportion to their own sum,
    // so accepting and rejecting have to use the same shares.
    let p_sum: f64 = dist.iter().map(|&(_, p)| f64::from(p)).sum();
    let q_sum: f64 = prop.q_probs.iter().map(|&q| f64::from(q)).sum();
    let q_share = |id| if q_sum > 0.0 { f64::from(prop.q_prob(id)) / q_sum } else { 0.0 };
    let p = dist.iter().find(|(id, _)| *id == prop.token).map_or(0.0, |&(_, p)| f64::from(p) / p_sum);
    let q = q_share(prop.token);
    if q > 0.0 && xorshift64(rng) * q < p {
        return (prop.token, true);
    }
    let missing: Vec<(u32, f64)> =
        dist.iter().map(|&(id, p)| (id, f64::from(p) / p_sum - q_share(id))).filter(|&(_, w)| w > 0.0).collect();
    let id = if missing.is_empty() { None } else { draw_weighted(missing.into_iter(), rng) };
    (id.unwrap_or_else(|| sample_from_dist(dist, rng)), false)
}

fn apply_logit_bias_row(row: &mut [f32], bias: &HashMap<u32, f32>) {
    for (&tid, &delta) in bias {
        if let Some(slot) = row.get_mut(tid as usize) {
            *slot += delta;
        }
    }
}

fn apply_penalties_row(row: &mut [f32], counts: &HashMap<u32, u32>, p: &SampleParams) {
    for (&tid, &cnt) in counts {
        if let Some(v) = row.get_mut(tid as usize) {
            if p.repetition_penalty != 1.0 && p.repetition_penalty > 0.0 {
                *v = if *v > 0.0 {
                    *v / p.repetition_penalty
                } else {
                    *v * p.repetition_penalty
                };
            }
            *v -= p.presence_penalty + p.frequency_penalty * (cnt as f32);
        }
    }
}

fn scores_of<'a>(ids: &'a [u32], logits: &'a [f32]) -> impl Iterator<Item = (u32, f32)> + 'a {
    ids.iter().filter_map(|&id| Some((id, *logits.get(id as usize)?)))
}

/// Best legal token. Falls back to ending the reply if there is none, which the guard then reports
/// through [`SamplingGuards::failure`].
fn pick_best_guarded_token(logits: &[f32], gd: &SamplingGuards, tok: &GlimmerTokenizer) -> u32 {
    let pre = gd.prefilter(tok);
    if let Some(only) = &pre.only {
        return scores_of(only, logits).min_by(cmp_logit_desc_id_asc).map_or(EOT_ID, |(id, _)| id);
    }
    let mut best_id: Option<u32> = None;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v && pre.allows(i as u32, gd, tok) {
            best_v = v;
            best_id = Some(i as u32);
        }
    }
    best_id.unwrap_or(EOT_ID)
}

fn build_target_dist_guarded(
    logits: &[f32],
    temperature: f32,
    top_k: usize,
    min_p: f32,
    top_p: f32,
    gd: &SamplingGuards,
    tok: &GlimmerTokenizer,
) -> Vec<(u32, f32)> {
    let pre = gd.prefilter(tok);
    let full_vocab = top_k == 0 || top_k >= logits.len();
    let few = if pre.only.is_none() { gd.few_legal_tokens(&pre, tok) } else { None };
    let mut top: Vec<(u32, f32)> = if let Some(only) = pre.only.as_ref().or(few.as_ref()) {
        scores_of(only, logits).collect()
    } else if full_vocab {
        let mut all = Vec::new();
        for (i, &v) in logits.iter().enumerate() {
            if pre.allows(i as u32, gd, tok) {
                all.push((i as u32, v));
            }
        }
        all
    } else {
        let k = top_k;
        let mut heap: Vec<(u32, f32)> = Vec::with_capacity(k * 2 + 1);
        let mut min_val = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if (heap.len() < k || v >= min_val) && pre.allows(i as u32, gd, tok) {
                heap.push((i as u32, v));
                if heap.len() > k * 2 {
                    heap.sort_unstable_by(cmp_logit_desc_id_asc);
                    heap.truncate(k);
                    min_val = heap.last().unwrap().1;
                }
            }
        }
        heap
    };
    if top.is_empty() {
        return vec![(pick_best_guarded_token(logits, gd, tok), 1.0)];
    }
    top.sort_unstable_by(cmp_logit_desc_id_asc);
    if !full_vocab {
        top.truncate(top_k);
    }
    let ids: Vec<u32> = top.iter().map(|(id, _)| *id).collect();
    let vals: Vec<f32> = top.iter().map(|(_, v)| *v).collect();
    build_target_dist_from_topk(&ids, &vals, temperature, ids.len(), min_p, top_p)
}

/// Mix a 64-bit seed via SplitMix64 finalizer so consecutive timestamps or small integer seeds
/// produce uniform, well-distributed first draws from `xorshift64` (never zero!).
#[inline]
pub fn init_rng_state(seed: u64) -> u64 {
    let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (z ^ (z >> 31)).max(1)
}

fn xorshift64(state: &mut u64) -> f64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    (x >> 11) as f64 / ((1u64 << 53) as f64)
}

/// A sum of weights from 0 to 1 without any rounding: a whole number of 2^-1074, the smallest `f64`, with the
/// lowest digits first. There is room for 2^24 weights, times a factor below 2^24.
#[derive(Clone, Copy, PartialEq, Eq)]
struct ExactSum([u64; 18]);

impl ExactSum {
    const ZERO: Self = Self([0; 18]);

    fn add_at(&mut self, digit: usize, value: u128) {
        let mut carry = value;
        for d in &mut self.0[digit..] {
            if carry == 0 { break; }
            let sum = u128::from(*d) + (carry & u128::from(u64::MAX));
            *d = sum as u64;
            carry = (carry >> 64) + (sum >> 64);
        }
    }

    fn add(&mut self, weight: f64) {
        let bits = weight.to_bits();
        let (exponent, fraction) = ((bits >> 52) as usize, bits & ((1 << 52) - 1));
        // Below the smallest normal number there is no hidden leading 1.
        let (whole, shift) = if exponent == 0 { (fraction, 0) } else { (fraction | 1 << 52, exponent - 1) };
        self.add_at(shift / 64, u128::from(whole) << (shift % 64));
    }

    /// The smallest sum that is at least `share` of this one, or more than that if `strictly`.
    fn share(&self, share: f32, strictly: bool) -> Self {
        // An `f32` is a whole number below 2^24, halved a few times.
        let (mut factor, mut halvings) = (f64::from(share), 0);
        while factor.fract() != 0.0 {
            factor *= 2.0;
            halvings += 1;
        }
        let mut product = Self::ZERO;
        for (i, &d) in self.0.iter().enumerate() {
            product.add_at(i, u128::from(d) * factor as u128);
        }
        let (digits, bits) = (halvings / 64, halvings % 64);
        let at = |i: usize| product.0.get(i).copied().unwrap_or(0);
        let rest = product.0[..digits].iter().any(|&d| d != 0) || at(digits) & ((1 << bits) - 1) != 0;
        let mut out = Self(std::array::from_fn(|i| {
            ((u128::from(at(i + digits + 1)) << 64 | u128::from(at(i + digits))) >> bits) as u64
        }));
        if rest || strictly { out.add_at(0, 1); }
        out
    }

    fn reaches(&self, other: &Self) -> bool {
        self.0.iter().rev().ge(other.0.iter().rev())
    }
}

/// How many tokens it takes to hold `top_p` of everything. `weights` starts with the largest one, which is 1.
///
/// One token more or less can hang on almost nothing: two equal leaders hold half each, but any third token
/// leaves them less, and then `top_p: 0.5` takes both. So nothing is rounded here, neither up nor down.
fn nucleus_size(weights: &[f64], top_p: f32) -> usize {
    let mut total = ExactSum::ZERO;
    weights.iter().for_each(|&w| total.add(w));
    // A weight below every `f64` is 0 here, but not in truth: it can't change a sum, only break a tie.
    let more_below = weights.last() == Some(&0.0);
    let enough = total.share(top_p.max(0.0), more_below);
    let mut sum = ExactSum::ZERO;
    let reached = |&w: &f64| {
        sum.add(w);
        sum.reaches(&enough)
    };
    weights.iter().position(reached).map_or(weights.len(), |last| last + 1)
}

/// The distribution to draw from, given the scores of the best tokens, best first.
///
/// With `top_k: 0` the sums run over 200,000 tokens, and most of those weigh next to nothing. Added to the
/// large weights one at a time they would vanish, so the smallest ones come first, in `f64`.
fn build_target_dist_from_topk(
    ids: &[u32],
    vals: &[f32],
    temperature: f32,
    top_k: usize,
    min_p: f32,
    top_p: f32,
) -> Vec<(u32, f32)> {
    if ids.is_empty() {
        return vec![(0, 1.0)];
    }
    // Only a fault of the model or the GPU gives such scores. Nothing can be drawn by them, but they must not
    // stop the server either. (Minus infinity is fine: it marks a forbidden token.)
    let broken = |v: &f32| v.is_nan() || *v == f32::INFINITY;
    if vals.iter().any(broken) {
        eprintln!("[glimmer-runtime] Warning: {} of {} scores are not numbers", vals.iter().filter(|v| broken(v)).count(), vals.len());
        let (ids, vals): (Vec<u32>, Vec<f32>) = ids.iter().zip(vals).filter(|(_, v)| !broken(v)).unzip();
        return build_target_dist_from_topk(&ids, &vals, temperature, top_k, min_p, top_p);
    }
    if vals[0] == f32::NEG_INFINITY {
        return vec![(ids[0], 1.0)];
    }
    let best = f64::from(vals[0]);
    let mut keep = if top_k == 0 { ids.len() } else { top_k.min(ids.len()) };
    // Relative to the best token, which weighs 1.
    let weights: Vec<f64> = vals[..keep].iter().map(|&v| ((f64::from(v) - best) / f64::from(temperature)).exp()).collect();
    if min_p > 0.0 {
        let least = f64::from(min_p.min(1.0));
        keep = weights.partition_point(|&w| w >= least).max(1);
    }
    if top_p < 1.0 {
        keep = nucleus_size(&weights[..keep], top_p); // of what min_p has left
    }
    let sum: f64 = weights[..keep].iter().rev().sum();
    ids.iter().zip(&weights[..keep]).map(|(&id, w)| (id, (w / sum) as f32)).collect()
}

fn build_target_dist(logits: &[f32], temperature: f32, top_k: usize, min_p: f32, top_p: f32) -> Vec<(u32, f32)> {
    let full_vocab = top_k == 0 || top_k >= logits.len();
    let mut top: Vec<(u32, f32)> = if full_vocab {
        logits
            .iter()
            .enumerate()
            .map(|(i, &v)| (i as u32, v))
            .collect()
    } else {
        let k = top_k;
        let mut heap: Vec<(u32, f32)> = Vec::with_capacity(k * 2 + 1);
        let mut min_val = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if heap.len() < k || v >= min_val {
                heap.push((i as u32, v));
                if heap.len() > k * 2 {
                    heap.sort_unstable_by(cmp_logit_desc_id_asc);
                    heap.truncate(k);
                    min_val = heap.last().unwrap().1;
                }
            }
        }
        heap
    };
    top.sort_unstable_by(cmp_logit_desc_id_asc);
    if !full_vocab {
        top.truncate(top_k);
    }
    let ids: Vec<u32> = top.iter().map(|(id, _)| *id).collect();
    let vals: Vec<f32> = top.iter().map(|(_, v)| *v).collect();
    build_target_dist_from_topk(&ids, &vals, temperature, ids.len(), min_p, top_p)
}

/// Draw from weights that need not add up to 1. `None` if none of them is positive.
fn draw_weighted(weights: impl Iterator<Item = (u32, f64)> + Clone, rng_state: &mut u64) -> Option<u32> {
    let mut left = xorshift64(rng_state) * weights.clone().map(|(_, w)| w).sum::<f64>();
    let mut last = None;
    for (id, w) in weights.filter(|&(_, w)| w > 0.0) {
        last = Some(id);
        left -= w;
        if left < 0.0 { break; }
    }
    last
}

fn sample_from_dist(probs: &[(u32, f32)], rng_state: &mut u64) -> u32 {
    draw_weighted(probs.iter().map(|&(id, p)| (id, f64::from(p))), rng_state).unwrap_or(probs[0].0)
}

fn unrestricted_draw_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("GLIMMER_UNSORTED_SAMPLE").is_ok_and(|v| v == "1"))
}

// Direct full-vocabulary sampling in ID order. Opt in because the same seed maps to different IDs.
fn sample_unsorted(logits: &[f32], temperature: f32, rng: &mut u64) -> u32 {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut cdf = Vec::with_capacity(logits.len());
    let mut sum = 0.0;
    for &v in logits {
        sum += ((f64::from(v) - f64::from(max)) / f64::from(temperature)).exp();
        cdf.push(sum);
    }
    let r = xorshift64(rng) * sum;
    cdf.partition_point(|x| *x <= r).min(logits.len() - 1) as u32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dflash::{DraftProposal, DraftTreeNode};

    fn verify_tree(
        logits: &mut [f32],
        vocab: usize,
        tree: &DraftTree,
        mut exact: ExactVerifier,
        rng: &mut u64,
    ) -> (Vec<usize>, Vec<u32>) {
        let (mut path, mut emitted, mut next) = (vec![], vec![], Some(0));
        while let Some(cur) = next {
            let (tid, child) = exact.tree_step(&mut logits[cur * vocab..(cur + 1) * vocab], tree, cur, rng);
            path.push(cur);
            emitted.push(tid);
            next = child;
        }
        (path, emitted)
    }

    fn make_test_tokenizer(n_disallowed: usize) -> GlimmerTokenizer {
        let mut toks: Vec<Vec<u8>> = Vec::with_capacity(n_disallowed + 4);
        for _ in 0..n_disallowed {
            toks.push(b"bad".to_vec());
        }
        toks.push(b"{".to_vec());
        toks.push(b"{}".to_vec());
        let slices: Vec<&[u8]> = toks.iter().map(|v| v.as_slice()).collect();
        GlimmerTokenizer::from_test_vocab(&slices)
    }

    #[test]
    fn json_guard_matches_rendered_content_and_requires_an_answer() {
        use glimmer_core::tokenizer::{GlimmerStreamParser, StreamDelta};
        let tok = GlimmerTokenizer::from_test_vocab(&[
            b" to=commentary", b" to=user", b" to=self", b"Here: ", b"{", b"}", b" to=weather",
            br#"<atem:invoke name="weather"></atem:invoke>"#,
        ]);
        for header in [Some(0), Some(1), None] {
            let mut guard = JsonChannelGuard::new(false, true);
            let mut parser = GlimmerStreamParser::with_options(false, Vec::new(), None);
            let mut content = String::new();
            for id in [2, MESSAGE_ID, 3, EOM_ID, START_ID].into_iter().chain(header).chain([MESSAGE_ID, 4, 5, EOT_ID]) {
                if id == 4 {
                    assert!(!guard.allows_token(3, &tok));
                    assert!(!guard.allows_token(EOS_ID, &tok));
                }
                assert!(guard.allows_token(id, &tok));
                guard.commit_token(id, &tok);
                for d in parser.push_token_id(id, &tok) {
                    if let StreamDelta::Content(s) = d { content.push_str(&s); }
                }
            }
            assert_eq!(content, "{}");
            assert!(!guard.failed);
        }
        let mut guard = JsonChannelGuard::new(false, true);
        guard.commit_token(EOS_ID, &tok);
        assert!(guard.failed);
        let tools = [serde_json::json!({"function":{"name":"weather"}})];
        let mut both = SamplingGuards {
            json: Some(JsonChannelGuard::new(false, true)),
            tool: Some(ToolCallChannelGuard::new(&tools, None, false, false, false)),
        };
        for id in [6, MESSAGE_ID, 7, EOT_ID] {
            assert!(both.allows_token(id, &tok), "tool token {id}");
            both.commit_token(id, &tok);
        }
        assert!(both.failure().is_none());
    }

    #[test]
    fn a_json_reply_cannot_end_before_it_begins() {
        let tok = GlimmerTokenizer::from_test_vocab(&[b" to=self", b"hm", b" to=user", b"{}"]);
        let mut g = SamplingGuards { json: Some(JsonChannelGuard::new(false, true)), tool: None };
        for id in [0, MESSAGE_ID, 1] { g.commit_token(id, &tok); }
        assert_eq!(g.limits(), Limits::Ending, "reasoning stays free");
        // The model would most like to stop here.
        let mut row = vec![-20.0f32; EOT_ID as usize + 1];
        (row[EOT_ID as usize], row[EOS_ID as usize], row[EOM_ID as usize], row[1]) = (9.0, 8.5, 8.0, 7.0);
        let empty = HashMap::new();
        let greedy = SampleParams::default();
        let sampled = SampleParams { temperature: 1.0, top_p: 1.0, ..greedy };
        assert_eq!(sample_host_logits_row(&mut row.clone(), &greedy, &mut 1, &empty, Some(&g), None, &tok), EOM_ID);
        // Sampled: the other tokens keep their relative chances.
        let (mut rng, mut eom) = (7, 0);
        for _ in 0..400 {
            match sample_host_logits_row(&mut row.clone(), &sampled, &mut rng, &empty, Some(&g), None, &tok) {
                EOM_ID => eom += 1,
                1 => {}
                other => panic!("token {other}"),
            }
        }
        assert!((f64::from(eom) / 400.0 - 0.7311).abs() < 0.09, "{eom}");
        // The same holds inside a speculative step, also if the forbidden token was drafted.
        let node = |token, parent, children| DraftTreeNode {
            token, parent, depth: u32::from(parent >= 0), anc_mask: 1, children, score: 1.0,
        };
        let tree = DraftTree {
            nodes: vec![node(1, -1, vec![1, 2]), node(EOT_ID, 0, vec![]), node(EOM_ID, 0, vec![])],
            depths: [0; 16], masks: [1; 16],
        };
        let mut v = ExactVerifier::new(&greedy, &empty, Some(&g), None, &tok);
        assert_eq!(v.tree_step(&mut row.clone(), &tree, 0, &mut rng), (EOM_ID, Some(2)));
        // Once the answer is complete, ending is fine again.
        for id in [EOM_ID, START_ID, 2, MESSAGE_ID, 3, EOM_ID] { g.commit_token(id, &tok); }
        assert_eq!(sample_host_logits_row(&mut row, &greedy, &mut 1, &empty, Some(&g), None, &tok), EOT_ID);
        assert!(g.failure().is_none());
    }

    #[test]
    fn uniform_draw_reaches_the_full_vocabulary_tail() {
        let n = 202_048;
        let seed = (0..100_000).map(init_rng_state)
            .find(|&rng| xorshift64(&mut rng.clone()) > 0.9997).unwrap();
        let expected = (xorshift64(&mut seed.clone()) * n as f64) as u32;
        let probs: Vec<_> = (0..n).map(|i| (i, 1.0 / n as f32)).collect();
        assert_eq!(sample_from_dist(&probs, &mut seed.clone()), expected);
        assert_eq!(sample_unsorted(&vec![0.0; n as usize], 1.0, &mut seed.clone()), expected);
    }

    #[test]
    fn ze_plain_linear_and_branching_agree_after_mask_bias_and_penalties() {
        let tok = GlimmerTokenizer::from_test_vocab(&[b"bad", b"{", b"{}", br#""a":4}"#, br#""b":5}"#, b" "]);
        let bias = HashMap::from([(1, 0.4), (3, 0.2)]);
        let counts = HashMap::from([(1, 1)]);
        let guard = SamplingGuards { json: Some(JsonChannelGuard::new(true, true)), tool: None };
        let node = |token, parent, children| DraftTreeNode {
            token, parent, depth: u32::from(parent >= 0), anc_mask: 1, children, score: 1.0,
        };
        let tree = DraftTree {
            nodes: vec![node(0, -1, vec![1, 2]), node(2, 0, vec![]), node(1, 0, vec![])],
            depths: [0; 16], masks: [1; 16],
        };
        let first = [100.0, 1.2, 1.1, 2.0, 2.0, -4.0];
        let second = [100.0, 2.0, 2.0, 1.0, 0.9, -4.0];
        let mut seen = [false; 2];
        for seed in 0..512 {
            let p = SampleParams { seed, ze_position: Some(73), temperature: 0.7, top_k: 2,
                top_p: 0.92, presence_penalty: 0.3, ..Default::default() };
            let verifier = || ExactVerifier::new(&p, &counts, Some(&guard), Some(&bias), &tok);
            let mut rng = 888;
            let mut linear = verifier();
            let mut branching = verifier();
            let mut plain_guard = guard.clone();
            let mut plain_counts = counts.clone();
            let mut cur = 0;
            for (offset, row) in [first, second].into_iter().enumerate() {
                let plain = SampleParams { ze_position: Some(73 + offset), ..p };
                let expected = sample_host_logits_row(&mut row.clone(), &plain, &mut rng,
                    &plain_counts, Some(&plain_guard), Some(&bias), &tok);
                let (tid, next) = branching.tree_step(&mut row.clone(), &tree, cur, &mut rng);
                assert_eq!(tid, expected);
                let proposal = DraftProposal { token: 1, cand_ids: [1; 16], q_probs: [0.0; 16] };
                assert_eq!(linear.sequence_step(&mut row.clone(), Some(&proposal), &mut rng),
                    (expected, expected == 1));
                assert_eq!(rng, 888, "race sampling must not consume the legacy RNG");
                if offset == 0 {
                    seen[(expected - 1) as usize] = true;
                    if expected == 2 { break; }
                    cur = next.unwrap();
                    plain_guard.commit_token(expected, &tok);
                    *plain_counts.entry(expected).or_insert(0) += 1;
                }
            }
        }
        assert_eq!(seen, [true, true]);
    }

    #[test]
    fn guarded_sampling_filters_before_topk_parity() {
        // 64 disallowed tokens with logit 10.0, followed by allowed `{` (0.01) and `{}` (0.00).
        // Exact guarded distribution MUST include both `{` (~50.25%) and `{}` (~49.75%)!
        let tok = make_test_tokenizer(64);
        let gd = SamplingGuards {
            json: Some(JsonChannelGuard::new(true, true)),
            tool: None,
        };
        let mut logits = vec![10.0f32; 66];
        logits[64] = 0.01;
        logits[65] = 0.00;
        let dist = build_target_dist_guarded(&logits, 1.0, 20, 0.0, 1.0, &gd, &tok);
        assert_eq!(dist.len(), 2, "both allowed JSON tokens must survive filtering");
        assert_eq!(dist[0].0, 64);
        assert_eq!(dist[1].0, 65);
        assert!((dist[0].1 - 0.5025).abs() < 0.002, "expected ~0.5025, got {}", dist[0].1);
        assert!((dist[1].1 - 0.4975).abs() < 0.002, "expected ~0.4975, got {}", dist[1].1);
    }

    #[test]
    fn penalties_applied_before_topk_promote_rank_65() {
        // Top 64 tokens have logit 5.0 with count 1; presence_penalty 6.0 drops them to -1.0.
        // Rank-65 token (id 64) has logit 0.0 and count 0 -> MUST win!
        let tok = make_test_tokenizer(65);
        let mut logits = vec![-10.0f32; 67];
        let mut counts = HashMap::new();
        for i in 0..64 {
            logits[i] = 5.0;
            counts.insert(i as u32, 1);
        }
        logits[64] = 0.0;
        let params = SampleParams {
            temperature: 0.0,
            top_k: 20,
            presence_penalty: 6.0,
            ..Default::default()
        };
        let mut rng = 42u64;
        let picked = sample_host_logits_row(&mut logits, &params, &mut rng, &counts, None, None, &tok);
        assert_eq!(picked, 64, "unpenalized rank-65 token must beat penalized top-64 tokens");
    }

    #[test]
    fn verify_tree_and_sequence_update_penalties_intra_step() {
        // Empty initial counts, presence_penalty = 5.0, greedy:
        // Row 0 prefers token 0 (1.0 vs 0.5) -> emits 0.
        // Row 1 has same raw logits (1.0 vs 0.5), but intra-step penalty drops token 0 to -4.0 -> MUST emit 1!
        let tok = make_test_tokenizer(4);
        let params = SampleParams {
            temperature: 0.0,
            presence_penalty: 5.0,
            ..Default::default()
        };
        let empty_counts = HashMap::new();

        let tree = DraftTree {
            nodes: vec![
                DraftTreeNode { token: 2, parent: -1, depth: 0, anc_mask: 1, children: vec![1], score: 1.0 },
                DraftTreeNode { token: 0, parent: 0, depth: 1, anc_mask: 3, children: vec![2], score: 0.9 },
                DraftTreeNode { token: 0, parent: 1, depth: 2, anc_mask: 7, children: vec![], score: 0.8 },
            ],
            depths: [0; 16],
            masks: [1; 16],
        };
        let vocab = 6;
        let mut logits_tree = vec![-10.0f32; 3 * vocab];
        for r in 0..3 {
            logits_tree[r * vocab + 0] = 1.0;
            logits_tree[r * vocab + 1] = 0.5;
        }
        let mut rng = 1u64;
        let exact = ExactVerifier::new(&params, &empty_counts, None, None, &tok);
        let (path, emitted) = verify_tree(&mut logits_tree, vocab, &tree, exact, &mut rng);
        assert_eq!(emitted, vec![0, 1], "tree verification must apply intra-step presence penalty");
        assert_eq!(path, vec![0, 1]);

        let props = vec![
            DraftProposal { token: 0, cand_ids: [0; 16], q_probs: [0.0; 16] },
            DraftProposal { token: 0, cand_ids: [0; 16], q_probs: [0.0; 16] },
        ];
        let mut logits_seq = vec![-10.0f32; 3 * vocab];
        for r in 0..3 {
            logits_seq[r * vocab + 0] = 1.0;
            logits_seq[r * vocab + 1] = 0.5;
        }
        let mut exact = ExactVerifier::new(&params, &empty_counts, None, None, &tok);
        let mut acc = 0;
        let bonus = loop {
            let row = &mut logits_seq[acc * vocab..(acc + 1) * vocab];
            let (tid, accepted) = exact.sequence_step(row, props.get(acc), &mut rng);
            if !accepted {
                break tid;
            }
            acc += 1;
        };
        assert_eq!(acc, 1, "sequence verification must accept first 0 and reject repeated second 0");
        assert_eq!(bonus, 1);
    }

    #[test]
    fn argmax_tie_breaks_smallest_id_and_topk_zero_is_full_vocab() {
        let mut logits = vec![0.0f32; 100];
        logits[5] = 3.0;
        logits[95] = 3.0;
        assert_eq!(argmax_smallest_idx(&logits), 5);

        let flat = vec![1.0f32; 100];
        // Scores that are no numbers don't count, and never stop the server.
        for bad in [f32::NAN, -f32::NAN, f32::INFINITY] {
            for (top_k, top_p) in [(0, 0.9), (2, 1.0), (0, 1.0)] {
                let dist = build_target_dist(&[1.0, bad, 1.0], 1.0, top_k, 0.0, top_p);
                assert!(dist.iter().all(|x| x.0 != 1 && x.1.is_finite()) && !dist.is_empty(), "{bad}: {dist:?}");
            }
            assert_eq!(build_target_dist(&[bad; 3], 1.0, 0, 0.0, 0.9), [(0, 1.0)]);
        }
        assert_eq!(build_target_dist(&[f32::NEG_INFINITY, 2.0], 1.0, 0, 0.0, 0.9), [(1, 1.0)]);
        assert_eq!(build_target_dist(&[f32::NEG_INFINITY; 2], 1.0, 0, 0.0, 0.9), [(0, 1.0)]);
        let dist = build_target_dist(&flat, 1.0, 0, 0.0, 1.0);
        assert_eq!(dist.len(), 100, "top_k == 0 must keep full vocabulary, not truncate at 64");
        assert_eq!(dist[0].0, 0);
        assert_eq!(dist[99].0, 99);
        assert!((dist[0].1 - 0.01).abs() < 1e-5);
    }

    #[test]
    fn temporal_pair_media_identity_and_zero_copy_expand_work() {
        let frame_a = vec![10u8; 32 * 32 * 3];
        let frame_b = vec![20u8; 32 * 32 * 3];
        let frame_c = vec![30u8; 32 * 32 * 3];
        let id_ab = compute_media_identity(
            true,
            hash_bytes_128(&frame_a),
            hash_bytes_128(&frame_b),
            32,
            32,
            2,
            2,
            512,
            4,
        );
        let id_cb = compute_media_identity(
            true,
            hash_bytes_128(&frame_c),
            hash_bytes_128(&frame_b),
            32,
            32,
            2,
            2,
            512,
            4,
        );
        assert_ne!(id_ab, id_cb, "temporal pair A->B must have distinct identity from C->B");

        let emb = Arc::new(vec![1.5f32; 4 * 8]);
        let chunk = EncodedMediaChunk {
            n_tokens: 4,
            embeddings: Arc::clone(&emb),
            time_s: 1.0,
            content_hash: id_ab as u64,
            identity: id_ab,
        };
        let raw = vec![1u32, VIDEO_PATCH_ID, 2u32];
        let (exp, vmap, spans) = GlimmerEngine::expand_multimodal_tokens_ex(&raw, &[chunk]).unwrap();
        assert_eq!(exp.len(), 6);
        assert_eq!(spans.len(), 1);
        assert_eq!(spans[0].start_pos, 1);
        assert_eq!(spans[0].n_tokens, 4);
        assert_eq!(spans[0].identity, id_ab);
        let (mapped_arc, off) = vmap.get(&exp[1]).unwrap();
        assert!(Arc::ptr_eq(mapped_arc, &emb), "vision_map must share Arc without cloning f32 buffer");
        assert_eq!(*off, 0);
    }

    #[test]
    fn every_row_gets_an_attention_tile() {
        // Every way to split up to 16 rows over 2 to 8 replies.
        fn splits(replies: usize, rows: usize, start: Vec<usize>, out: &mut Vec<Vec<usize>>) {
            if replies == 0 { return out.push(start); }
            for n in 1..=rows + 1 - replies { splits(replies - 1, rows - n, [&start[..], &[n]].concat(), out); }
        }
        let mut all = Vec::new();
        for replies in 2..=crate::dflash::MAX_DFLASH_SLOTS { splits(replies, 16, vec![], &mut all); }
        assert!(all.len() > 10_000 && all.contains(&vec![9, 1, 1, 1, 1, 1, 1, 1]));
        for seq_lens in all {
            let total: usize = seq_lens.iter().sum();
            let (starts, counts, n_tiles) = pack_batch_qtiles(&seq_lens);
            assert!(n_tiles <= MAX_BATCH_QTILES);
            let mut covered = 0usize;
            for i in 0..n_tiles {
                assert_eq!(starts[i] as usize, covered);
                assert!(counts[i] >= 1 && counts[i] <= 8);
                covered += counts[i] as usize;
            }
            for i in n_tiles..MAX_BATCH_QTILES {
                assert_eq!(counts[i], 0);
            }
            assert_eq!(covered, total);
        }
    }

    #[test]
    fn init_rng_state_produces_uniform_first_draws_across_consecutive_seeds() {
        let mut sum = 0.0f64;
        let mut min_u = 1.0f64;
        let mut max_u = 0.0f64;
        let mut seen = std::collections::HashSet::new();
        let base = 1_766_800_000u64;
        let n = 20_000usize;
        for i in 0..n {
            let mut st = init_rng_state(base + i as u64);
            let u = xorshift64(&mut st);
            assert!((0.0..1.0).contains(&u));
            sum += u;
            min_u = min_u.min(u);
            max_u = max_u.max(u);
            seen.insert(u.to_bits());
        }
        let mean = sum / n as f64;
        assert!((mean - 0.5).abs() < 0.02, "first-draw mean={mean} far from 0.5");
        assert!(min_u < 0.01 && max_u > 0.99, "first-draw range [{min_u}, {max_u}] collapsed");
        assert_eq!(seen.len(), n, "consecutive seeds collided on first draw");

        // Small integer seeds 0..5 must also produce distinct well-spread first draws
        let small: Vec<f64> = (0u64..5).map(|s| xorshift64(&mut init_rng_state(s))).collect();
        let spread = small.iter().copied().fold(f64::NEG_INFINITY, f64::max)
            - small.iter().copied().fold(f64::INFINITY, f64::min);
        assert!(spread > 0.3, "small seeds 0..5 had narrow spread: {small:?}");
    }

    #[test]
    fn rows_outside_the_reserved_pages_are_refused() {
        // Position 60 with one page reserved: four rows fit, a fifth would leave the page.
        assert!(ensure_reserved(&[7], 60, 4, 4096).is_ok());
        assert!(ensure_reserved(&[7], 60, 5, 4096).is_err());
        assert!(ensure_reserved(&[7, 8], 60, 16, 4096).is_ok());
        assert!(ensure_reserved(&[7, 8], 127, 1, 127).is_err(), "context limit");
    }

    fn json_guard(schema: serde_json::Value) -> SamplingGuards {
        let schema = CompiledSchema::compile(&schema).unwrap();
        SamplingGuards { json: Some(JsonChannelGuard::from_schema(true, schema)), tool: None }
    }

    #[test]
    fn a_dead_end_is_reported_instead_of_ending_the_reply_quietly() {
        // The vocabulary can open the object but has nothing that could close it.
        let tok = GlimmerTokenizer::from_test_vocab(&[b"{", b"x"]);
        let mut gd = json_guard(serde_json::json!({"type": "object"}));
        let logits = [1.0, 2.0];
        let first = pick_best_guarded_token(&logits, &gd, &tok);
        assert_eq!(first, 0);
        gd.commit_token(first, &tok);
        assert!(gd.failure().is_none());
        let second = pick_best_guarded_token(&logits, &gd, &tok);
        assert_eq!(second, EOT_ID);
        gd.commit_token(second, &tok);
        assert!(gd.failure().is_some());

        let mut done = json_guard(serde_json::json!({"type": "integer"}));
        let digits = GlimmerTokenizer::from_test_vocab(&[b"4"]);
        done.commit_token(0, &digits);
        done.commit_token(EOT_ID, &digits);
        assert!(done.failure().is_none());
    }

    #[test]
    fn prefilter_agrees_with_the_full_check() {
        let pieces: Vec<&[u8]> = vec![
            b"{", b"}", b"{\"k\": \"", b"\"", b"\"}", b" ", b"text", b"a\\", b"\\n", "\u{e9}".as_bytes(), b"\xC3",
            b"\xA9", b"<", b"</atem:parameter>", b"\n", b":", b"\"k\"", b"1", b",", b"", b">",
            b" to", b" to=", b"=", b"t", b"to", b"user", b"self", b"us", b"er", b"x", b"assistant", b" to=t",
        ];
        let tok = GlimmerTokenizer::from_test_vocab(&pieces);
        let tools = [serde_json::json!({"function": {"name": "t", "parameters": {"type": "object", "properties": {
            "s": {"type": "string"}, "o": {"type": "object"}
        }}}})];
        let tool = |body: &str| SamplingGuards {
            json: None,
            tool: Some(ToolCallChannelGuard::new(
                &tools, Some(&format!(" to=t<|message|>{body}")), false, false, false,
            )),
        };
        let in_header = |must_call| SamplingGuards {
            json: None,
            tool: Some(ToolCallChannelGuard::new(&tools, None, false, must_call, true)),
        };
        let open = "<atem:function_calls>\n<atem:invoke name=\"t\">\n";
        let states = [
            json_guard(serde_json::json!({"type": "object"})),
            tool(open),
            tool(&format!("{open}<atem:parameter name=\"s\">")),
            tool(&format!("{open}<atem:parameter name=\"o\">")),
            in_header(false),
            in_header(true),
        ];
        let mut listed = 0;
        for start in states {
            assert!(start.failure().is_none());
            // Walk every reachable state up to four tokens deep.
            let mut frontier = vec![start];
            for _ in 0..4 {
                let mut next = Vec::new();
                for gd in frontier {
                    let pre = gd.prefilter(&tok);
                    if let Some(mut legal) = gd.few_legal_tokens(&pre, &tok) {
                        legal.sort_unstable();
                        let all = (0..pieces.len() as u32).chain([EOS_ID, START_ID, MESSAGE_ID, EOM_ID, EOT_ID]);
                        let mut want: Vec<u32> = all.filter(|&id| gd.allows_token(id, &tok)).collect();
                        want.sort_unstable();
                        assert_eq!(legal, want);
                        listed += 1;
                    }
                    for id in (0..pieces.len() as u32).chain([START_ID, MESSAGE_ID, EOM_ID, EOT_ID, EOS_ID]) {
                        let want = gd.allows_token(id, &tok);
                        match &pre.only {
                            Some(ids) => assert_eq!(ids.contains(&id), want, "token {id}"),
                            None => assert_eq!(pre.allows(id, &gd, &tok), want, "token {id}"),
                        }
                        if want && next.len() < 300 {
                            let mut g = gd.clone();
                            g.commit_token(id, &tok);
                            assert!(g.failure().is_none());
                            next.push(g);
                        }
                    }
                }
                frontier = next;
            }
        }
        assert!(listed > 100, "{listed} states with a list");
    }

    #[test]
    fn a_header_keeps_both_ids_with_the_same_bytes() {
        let tok = GlimmerTokenizer::from_test_vocab(&[b"to=user", b"to=user"]);
        let gd = SamplingGuards {
            json: None,
            tool: Some(ToolCallChannelGuard::new(&[], None, false, false, true)),
        };
        let ids = gd.prefilter(&tok).only.unwrap();
        for id in [0_u32, 1] {
            assert!(gd.allows_token(id, &tok));
            assert!(ids.contains(&id), "missing legal token {id}");
        }
        assert_eq!(pick_best_guarded_token(&[1.0, 2.0], &gd, &tok), 1);
    }

    #[test]
    fn every_way_to_find_legal_tokens_finds_all_of_them() {
        let mut pieces: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
        pieces.extend((10_000..14_500).map(|i| i.to_string().into_bytes()));
        for i in 0..40 {
            pieces.extend([format!("word{i}"), format!(" to=t{i}"), format!("\"k{i}\": "), format!("{i}, ")].map(String::into_bytes));
        }
        let text = [
            " ", "\n", " to", " to=", "to", "=", "t", "t1", "user", "self", "assistant", " to=user", "commentary", "{\"", "\"}", "\"", "\\", "\\n", "\\u00", "e9", "true",
            "[", "]", "}}", "], ", ", \"", "\": ", "</atem:parameter>", "\n</atem:invoke>", "</atem:function_calls>", "<", "\u{e9}", "\u{1F600}", "-", "0", "1",
        ];
        pieces.extend(text.map(|t| t.as_bytes().to_vec()));
        pieces.extend([b"\xC3".to_vec(), b"\xA9".to_vec(), b"\x9F\x98".to_vec(), Vec::new()]);
        // Every tenth token exists twice, with another ID.
        let twice: Vec<Vec<u8>> = pieces.iter().rev().step_by(10).cloned().collect();
        pieces.extend(twice);
        pieces.extend([" to=t1", "to=user", "\"", "}", "1"].map(|t| t.as_bytes().to_vec()));
        let tok = GlimmerTokenizer::from_test_vocab(&pieces.iter().map(Vec::as_slice).collect::<Vec<_>>());

        let json = |schema: serde_json::Value, prefix: &[u8]| {
            let mut gd = json_guard(schema);
            assert!(gd.json.as_mut().unwrap().fsm.advance_bytes(prefix), "{}", String::from_utf8_lossy(prefix));
            gd
        };
        let tools: Vec<_> = (0..40).map(|i| serde_json::json!({"function": {"name": format!("t{i}"), "parameters": {"type": "object", "properties": {
            "s": {"type": "string"}, "n": {"type": "integer"}, "o": {"type": "object"}, "e": {"type": "string", "enum": ["word1", "word12"]}}, "required": ["s"]}}})).collect();
        let tool = |forced: Option<&str>, must, single: bool| {
            let guard = ToolCallChannelGuard::new(&tools, forced, false, must, true);
            SamplingGuards { json: None, tool: Some(if single { guard.allow_single_call(true, false) } else { guard }) }
        };
        let after = |mut gd: SamplingGuards, tokens: &[&str]| {
            for t in tokens {
                let id = match *t {
                    "MESSAGE" => MESSAGE_ID, "EOM" => EOM_ID, "START" => START_ID,
                    t => pieces.iter().position(|p| p == t.as_bytes()).unwrap_or_else(|| panic!("no token {t:?}")) as u32,
                };
                assert!(gd.allows_token(id, &tok), "{t:?} is not legal in {tokens:?}");
                gd.commit_token(id, &tok);
            }
            assert!(gd.failure().is_none());
            gd
        };
        let object = || serde_json::json!({"type": "object"});
        let nested = || serde_json::json!({"type": "object", "properties": {"k1": {"type": "array", "items": {"type": "object", "properties": {"k2": {"type": "integer"}, "k3": {"type": "string"}},
            "required": ["k2"], "additionalProperties": false}, "minItems": 1}}, "required": ["k1"], "additionalProperties": false});
        let open = "<atem:function_calls>\n<atem:invoke name=\"t1\">";
        let call = |rest: &str| format!(" to=t1<|message|>{open}{rest}");
        let states = [
            json(object(), b""), json(object(), b"{"), json(object(), b"{\"x\""), json(object(), b"{\"x\":"), json(object(), b"{\"x\":\"a"),
            json(object(), b"{\"x\":\"a\\"), json(object(), b"{\"x\":\"a\\u00"), json(object(), b"{\"x\":\"\xC3"), json(object(), b"{\"x\":\"\xF0"),
            json(object(), b"{\"x\":true"), json(object(), b"{\"x\":true}"), json(object(), b"{\"x\":[{\"y\":[1"),
            json(nested(), b"{"), json(nested(), b"{\"k1\": ["), json(nested(), b"{\"k1\": [{\"k2\": 1"), json(nested(), b"{\"k1\": [{\"k2\": 1}"), json(nested(), b"{\"k1\": [{\"k2\": 1}]}"),
            json(serde_json::json!({"type": "integer"}), b""), json(serde_json::json!({"type": "integer", "minimum": 5, "maximum": 12_000}), b""),
            // Headers: from the start, required, split into pieces, before the only call and after it.
            tool(None, false, false), tool(None, true, false), after(tool(None, false, false), &[" to"]), after(tool(None, true, false), &[" ", "to", "=", "t"]),
            after(tool(None, false, false), &["assistant"]), after(tool(None, true, false), &[" to=", "commentary", "MESSAGE", "word1", "EOM", "START"]),
            tool(Some(&call("")), false, false), tool(Some(&call("<atem:parameter name=\"s\">")), false, false), tool(Some(&call("<atem:parameter name=\"s\">a</atem:parameter>")), false, false),
            tool(Some(&call("<atem:parameter name=\"n\">")), false, false), tool(Some(&call("<atem:parameter name=\"o\">{\"k\": ")), false, false),
            tool(Some(&call("<atem:parameter name=\"e\">word1")), false, false), tool(Some(&call("<atem:parameter name=\"s\">a</atem:parameter></atem:invoke>")), false, false),
            tool(Some(&call("<atem:parameter name=\"s\">a</atem:parameter></atem:invoke></atem:function_calls>")), false, false),
            tool(Some(&call("<atem:parameter name=\"s\">a</atem:parameter></atem:invoke></atem:function_calls>")), false, true),
        ];
        let controls = [EOS_ID, EOM_ID, EOT_ID, START_ID, MESSAGE_ID];
        let mut rng = init_rng_state(17);
        let (mut header, mut tree, mut too_many, mut free) = (0, 0, 0, 0);
        for (n, gd) in states.iter().enumerate() {
            let ids = || (0..pieces.len() as u32).chain(controls);
            let mut legal: Vec<u32> = ids().filter(|&id| gd.allows_token(id, &tok)).collect();
            legal.sort_unstable();
            assert!(!legal.is_empty(), "state {n}");
            let pre = gd.prefilter(&tok);
            let list = match (&pre.only, gd.few_legal_tokens(&pre, &tok)) {
                (Some(only), _) => { header += 1; Some(only.clone()) }
                (None, Some(few)) => { tree += 1; Some(few) }
                (None, None) => { if pre.free_flags == 0 { too_many += 1 } else { free += 1 }; None }
            };
            if let Some(mut list) = list {
                list.sort_unstable();
                assert_eq!(list, legal, "state {n}");
            }
            let mut may = vec![false; MESSAGE_ID.max(START_ID) as usize + 1];
            legal.iter().for_each(|&id| may[id as usize] = true);
            for round in 0..2 {
                // Steps of 1/8, so that ties are common.
                let mut row = vec![f32::NEG_INFINITY; may.len()];
                ids().for_each(|id| row[id as usize] = (xorshift64(&mut rng) * 64.0).floor() as f32 * 0.125);
                for top_k in [0, 1, 20, 64, 65] {
                    let p = SampleParams { temperature: 0.7, top_k, top_p: 0.92, min_p: 0.0, ..Default::default() };
                    let want = masked_reference(&row, &p, |id| may[id as usize]);
                    let what = format!("state {n}, round {round}, k {top_k}");
                    assert_same_dist(&target_dist_guarded(&row, &p, gd, &tok), &want, &what);
                }
                let best = legal.iter().copied().min_by(|&a, &b| cmp_logit_desc_id_asc(&(a, row[a as usize]), &(b, row[b as usize]))).unwrap();
                assert_eq!(pick_best_guarded_token(&row, gd, &tok), best, "state {n}");
            }
        }
        println!("{header} states by header list, {tree} by the tree, {too_many} with too many for it, {free} in free text");
        assert!(header >= 6 && tree >= 15 && too_many >= 2 && free >= 2, "{header} {tree} {too_many} {free}");
    }

    #[test]
    fn tool_guard_does_not_read_a_started_reply_as_a_header() {
        let tok = GlimmerTokenizer::from_test_vocab(&[b"to=t"]);
        let tools = [serde_json::json!({"function": {"name": "t"}})];
        let mut g = ToolCallChannelGuard::new(&tools, None, true, false, true);
        for _ in 0..100 {
            g.commit_token(0, &tok);
        }
        assert!(g.header_buf.is_empty(), "reply text must not pile up in the header buffer");
        g.commit_token(START_ID, &tok);
        g.commit_token(0, &tok);
        g.commit_token(MESSAGE_ID, &tok);
        assert!(g.active_fsm.is_some());
    }

    #[test]
    fn a_required_call_may_follow_one_note() {
        let tok = GlimmerTokenizer::from_test_vocab(&[b" to=", b"commentary", b"self", b"weather", b"user", b"Let me check."]);
        let (to, note, own, tool, user, words) = (0, 1, 2, 3, 4, 5);
        let tools = [serde_json::json!({"function": {"name": "weather"}})];
        let mut g = ToolCallChannelGuard::new(&tools, None, false, true, false);
        g.commit_token(to, &tok);
        assert!(g.allows_token(note, &tok) && g.allows_token(tool, &tok));
        assert!(!g.allows_token(user, &tok) && !g.allows_token(own, &tok));
        for t in [note, MESSAGE_ID, words] {
            assert!(g.allows_token(t, &tok));
            g.commit_token(t, &tok);
        }
        assert!(!g.allows_token(EOT_ID, &tok), "the reply may not end before the call");
        for t in [EOM_ID, START_ID, to] {
            assert!(g.allows_token(t, &tok));
            g.commit_token(t, &tok);
        }
        assert!(!g.allows_token(note, &tok), "a second note could go on forever");
        g.commit_token(tool, &tok);
        g.commit_token(MESSAGE_ID, &tok);
        assert!(g.active_fsm.is_some() && !g.failed);
    }

    #[test]
    fn a_single_call_is_the_last_one() {
        let tok = GlimmerTokenizer::from_test_vocab(&[
            b" to=weather", b" to=user", b" to=self", b" to=commentary", b"assistant", b"</atem:invoke>",
            b"<atem:invoke name=\"weather\"></atem:invoke>",
        ]);
        let (tool, user, own, note, assistant, close, call) = (0, 1, 2, 3, 4, 5, 6);
        let tools = [serde_json::json!({"function": {"name": "weather"}})];
        let prefix = " to=weather<|message|><atem:function_calls>\n<atem:invoke name=\"weather\">\n";
        for (forced, required) in [(None, false), (None, true), (Some(prefix), false)] {
            for (single, answer_due) in [(false, false), (true, false), (true, true)] {
                let mut g = ToolCallChannelGuard::new(&tools, forced, false, required, true)
                    .allow_single_call(single, answer_due);
                let first = if forced.is_some() { vec![close] } else { vec![assistant, tool, MESSAGE_ID, call] };
                for t in first {
                    assert!(g.allows_token(t, &tok), "the first call is always fine");
                    g.commit_token(t, &tok);
                }
                assert!(g.allows_token(EOT_ID, &tok), "the reply may end here");
                assert_eq!(g.allows_token(EOM_ID, &tok), !single || answer_due, "and has to, if nothing may follow");
                g.commit_token(EOM_ID, &tok);
                g.commit_token(START_ID, &tok);
                for (header, legal) in [(tool, !single), (own, !single), (note, !single), (user, true)] {
                    assert_eq!(g.allows_token(header, &tok), legal);
                    assert_eq!(g.header_tokens(&tok).contains(&header), legal, "the shortcut must agree");
                }
                g.commit_token(tool, &tok);
                g.commit_token(MESSAGE_ID, &tok);
                assert_eq!(g.failed, single);
            }
        }
    }

    fn masked_reference(row: &[f32], p: &SampleParams, allowed: impl Fn(u32) -> bool) -> HashMap<u32, f64> {
        decision_check::definition(row, p, allowed).into_iter().collect()
    }

    fn assert_same_dist(got: &[(u32, f32)], want: &HashMap<u32, f64>, what: &str) {
        assert_eq!(got.len(), want.len(), "{what}: support");
        for (id, p) in got {
            let w = want.get(id).unwrap_or_else(|| panic!("{what}: token {id} is not legal here"));
            assert!((f64::from(*p) - w).abs() < 1e-5, "{what}: token {id} has {p} instead of {w}");
        }
    }

    /// Guards that are in private reasoning (or a finished note) and still owe a JSON answer or a tool call.
    fn owing(json: bool, tok: &GlimmerTokenizer, to_self: u32) -> SamplingGuards {
        let tools = [serde_json::json!({"function": {"name": "t"}})];
        let mut g = SamplingGuards {
            json: json.then(|| JsonChannelGuard::new(false, true)),
            tool: Some(ToolCallChannelGuard::new(&tools, None, false, !json, true)),
        };
        for id in [to_self, MESSAGE_ID] { g.commit_token(id, tok); }
        assert_eq!(g.limits(), Limits::Ending);
        g
    }

    #[test]
    fn tokens_that_may_not_end_the_reply_never_push_out_a_legal_one() {
        let mut pieces: Vec<Vec<u8>> = (0..100u32).map(|i| format!("w{i}").into_bytes()).collect();
        pieces.push(b" to=self".to_vec());
        let tok = GlimmerTokenizer::from_test_vocab(&pieces.iter().map(Vec::as_slice).collect::<Vec<_>>());
        // The case from the review: the legal top two are 0 and 1.
        let mut row = vec![-20.0f32; EOT_ID as usize + 1];
        (row[EOT_ID as usize], row[0], row[1]) = (0.01, 0.0, -0.01);
        let empty = HashMap::new();
        for json in [true, false] {
            let gd = owing(json, &tok, 100);
            let p = SampleParams { temperature: 1.0, top_k: 2, top_p: 1.0, ..Default::default() };
            let got = ExactVerifier::new(&p, &empty, Some(&gd), None, &tok).distribution(&row);
            assert!((got[1].1 - 0.497_500_03).abs() < 1e-5 && got[1].0 == 1, "{got:?}");
        }

        let gd = owing(true, &tok, 100);
        let legal = |id: u32| !matches!(id, EOT_ID | EOS_ID);
        let mut rng = init_rng_state(5);
        let mut fallbacks = 0;
        for round in 0..12 {
            let mut row = vec![-30.0f32; EOT_ID.max(EOS_ID) as usize + 1];
            for v in &mut row[..100] { *v = (xorshift64(&mut rng) * 24.0).floor() as f32 * 0.25; } // many ties
            row[EOM_ID as usize] = 3.0;
            if round % 4 != 0 { row[EOT_ID as usize] = xorshift64(&mut rng) as f32 * 7.0; }
            if round % 3 != 0 { row[EOS_ID as usize] = xorshift64(&mut rng) as f32 * 7.0; }
            let mut ranked: Vec<(u32, f32)> = (0u32..).zip(row.iter().copied()).collect();
            ranked.sort_unstable_by(cmp_logit_desc_id_asc);
            let (ids, vals): (Vec<u32>, Vec<f32>) = ranked[..64].iter().copied().unzip();
            for top_k in [0, 1, 2, 62, 63, 64, 65] {
                for (min_p, top_p) in [(0.0, 1.0), (0.1, 1.0), (0.0, 0.8), (0.05, 0.9)] {
                    let p = SampleParams { temperature: 0.8, top_k, min_p, top_p, ..Default::default() };
                    let want = masked_reference(&row, &p, legal);
                    let what = format!("round {round}, k {top_k}, min_p {min_p}, top_p {top_p}");
                    assert_same_dist(&ExactVerifier::new(&p, &empty, Some(&gd), None, &tok).distribution(&row), &want, &what);
                    if (1..=64).contains(&top_k) {
                        match dist_from_top64(&ids, &vals, &p, Some(&gd), &tok) {
                            Some(d) => assert_same_dist(&d, &want, &what),
                            None => {
                                assert!(top_k > 62, "{what}: two forbidden tokens leave 62");
                                fallbacks += 1;
                            }
                        }
                    }
                }
            }
            let greedy = SampleParams::default();
            let best = masked_reference(&row, &SampleParams { temperature: 1.0, top_k: 1, ..greedy }, legal);
            assert!(best.contains_key(&sample_host_logits_row(&mut row, &greedy, &mut 1, &empty, Some(&gd), None, &tok)));
        }
        assert!(fallbacks > 0, "k = 63 and 64 must sometimes need the complete row");
    }

    /// 200,005 unlikely tokens weigh 4e-8 each. An `f32` sum that already holds the likely ones can't
    /// resolve that, but together they have 0.8% of the probability.
    #[test]
    fn the_long_tail_keeps_its_probability() {
        let tok = GlimmerTokenizer::from_test_vocab(&[b"a", b"b", b" to=self"]);
        let gd = owing(true, &tok, 2);
        let mut row = vec![-17.0f32; EOT_ID as usize + 1];
        (row[0], row[EOS_ID as usize], row[EOT_ID as usize]) = (0.0, 1.0, 0.01);
        let empty = HashMap::new();
        let mass = |d: &[(u32, f32)]| d.iter().map(|x| f64::from(x.1)).sum::<f64>();
        for b in [-17.0f32, -2.25, -0.5] {
            row[1] = b;
            for (min_p, top_p) in [(0.0, 1.0), (0.0, 0.9), (0.0, 0.995), (1e-9, 0.9), (0.05, 0.95)] {
                for temperature in [1.0, 0.8, 1.3] {
                    let p = SampleParams { temperature, top_k: 0, min_p, top_p, ..Default::default() };
                    for guards in [None, Some(&gd)] {
                        let what = format!("b {b}, min_p {min_p}, top_p {top_p}, T {temperature}, guard {}", guards.is_some());
                        let got = ExactVerifier::new(&p, &empty, guards, None, &tok).distribution(&row);
                        let want = decision_check::definition(&row, &p, |id| guards.is_none() || (id != EOS_ID && id != EOT_ID));
                        assert_eq!(decision_check::difference(&got, &want), None, "{what}");
                        assert!((mass(&got) - 1.0).abs() < 1e-6, "{what}: the probabilities add up to {}", mass(&got));
                    }
                }
            }
        }
        // Worked out by hand: the first token has 89.79%, so 90% takes the second one as well.
        row[1] = -2.25;
        let p = SampleParams { temperature: 1.0, top_k: 0, top_p: 0.9, ..Default::default() };
        let nucleus = target_dist_guarded(&row, &p, &gd, &tok);
        assert!(nucleus.len() == 2 && nucleus[1].0 == 1 && (nucleus[1].1 - 0.095_349_46).abs() < 1e-7, "{:?}", &nucleus[..1]);

        // A draft that is certain of token 0 may be accepted with that token's probability only, and what is
        // drawn after a rejection is another token.
        row[1] = -17.0;
        let dist = target_dist_guarded(&row, &SampleParams { top_p: 1.0, ..p }, &gd, &tok);
        let expected = 1.0 / (1.0 + 200_006.0 * (-17.0f64).exp());
        assert!((f64::from(dist[0].1) - expected).abs() < 1e-7, "{} instead of {expected}", dist[0].1);
        let mut q_probs = [0.0; 16];
        q_probs[0] = 1.0;
        let sure = DraftProposal { token: 0, cand_ids: [0; 16], q_probs };
        let seeds = |range: std::ops::Range<f64>| {
            (1..).map(init_rng_state).filter(move |s| range.contains(&xorshift64(&mut s.clone()))).take(5)
        };
        for mut rng in seeds(0.0..expected - 1e-4) {
            assert_eq!(verify_proposal(&dist, Some(&sure), None, 0, &mut rng), (0, true));
        }
        for mut rng in seeds(expected + 1e-4..1.0) {
            let (id, accepted) = verify_proposal(&dist, Some(&sure), None, 0, &mut rng);
            assert!(!accepted && id != 0 && id != EOS_ID && id != EOT_ID, "{id}, accepted: {accepted}");
        }
    }

    /// One token more or less can hang on weights that vanish next to the others when they are added up.
    #[test]
    fn nothing_near_a_cutoff_is_rounded_away() {
        for case in &decision_check::CUTOFFS {
            let row = case.row();
            let mut best: Vec<(u32, f32)> = (0..).zip(row.iter().copied()).collect();
            best.sort_unstable_by(cmp_logit_desc_id_asc);
            let (ids, vals): (Vec<u32>, Vec<f32>) = best[..64].iter().copied().unzip();
            case.check(&row, &ids, &vals).unwrap();
        }
    }

    /// The size of the top-p set, from groups of equal scores (score and number of tokens, best first).
    /// Only the few tokens within one group are counted, so no sum has to hold large and tiny weights at once.
    fn nucleus_by_groups(groups: &[(f32, usize)], temperature: f32, top_p: f32) -> usize {
        let (t, share) = (f64::from(temperature), f64::from(top_p));
        let mut taken = 0;
        for (g, &(score, n)) in groups.iter().enumerate() {
            // In units of one token of this group.
            let mass = |part: &[(f32, usize)]| -> f64 {
                part.iter().rev().map(|&(s, n)| n as f64 * ((f64::from(s) - f64::from(score)) / t).exp().max(f64::MIN_POSITIVE)).sum()
            };
            // It takes the smallest j with before + j >= share * (before + n + after). `share * n` is exact.
            let whole = share * n as f64;
            let rest = share * mass(&groups[g + 1..]) - (1.0 - share) * mass(&groups[..g]);
            let j = whole.floor() + (whole.fract() + rest).ceil();
            if j <= n as f64 { return taken + (j as usize).max(1); }
            taken += n;
        }
        taken
    }

    #[test]
    fn ties_at_the_cutoff_are_settled_exactly() {
        let mut rng = init_rng_state(7);
        let mut below = |n: usize| (xorshift64(&mut rng) * n as f64) as usize;
        let (mut exact, mut hair) = (0, 0);
        for round in 0..40_000 {
            let mut score = [0.0f32, 3.5, -7.25][below(3)];
            let temperature = [0.125f32, 0.6, 1.0][below(3)];
            let mut groups = Vec::new();
            for _ in 0..1 + below(4) {
                groups.push((score, 1 + below(9)));
                score -= [0.5f32, 2.0, 4.625, 12.5, 100.0][below(5)];
            }
            let mut row: Vec<f32> = groups.iter().flat_map(|&(s, n)| vec![s; n]).collect();
            for i in (1..row.len()).rev() { row.swap(i, below(i + 1)); }
            let top_k = [0, 1, 2, 3, 5, 12, 20][below(7)];
            let min_p = [0.0f32, 0.0, 1e-30, 0.01][below(4)];
            let parts = [2, 4, 8, 3, 10][below(5)];
            let top_p = (1 + below(parts - 1)) as f32 / parts as f32;

            let mut left = if top_k == 0 { row.len() } else { top_k };
            let first = groups[0].0;
            groups.retain_mut(|g| {
                g.1 = g.1.min(left);
                left -= g.1;
                g.1 > 0 && ((g.0 - first) / temperature).exp() >= min_p
            });
            let want = nucleus_by_groups(&groups, temperature, top_p);
            let half = f64::from(top_p) * groups[0].1 as f64;
            if half.fract() == 0.0 { if groups.len() == 1 { exact += 1 } else { hair += 1 } }

            let what = format!("round {round}: {groups:?}, T {temperature}, top-k {top_k}, top-p {top_p}, min-p {min_p}");
            let p = SampleParams { temperature, top_k, top_p, min_p, ..Default::default() };
            let definition = decision_check::definition(&row, &p, |_| true);
            let got = build_target_dist(&row, temperature, top_k, min_p, top_p);
            assert_eq!((got.len(), definition.len()), (want, want), "{what} (engine, checker)");
            assert_eq!(decision_check::difference(&got, &definition), None, "{what}");
        }
        assert!(exact > 1000 && hair > 1000, "{exact} exact ties, {hair} that the tail decides");
    }

    /// Scores that were chosen so that the others weigh almost exactly as much as the first token, with a tail
    /// of tokens far too light to matter, or just heavy enough. The engine and the checker add them up in two
    /// different exact ways.
    #[test]
    fn near_ties_are_neither_rounded_up_nor_down() {
        let mut rng = init_rng_state(11);
        let (mut one, mut more) = (0, 0);
        for round in 0..20_000 {
            let temperature = [1.0f32, 0.7, 0.125, 1.3][round % 4];
            let mut row = vec![0.0f32];
            let mut left = 1.0f64;
            for _ in 0..2 + round % 4 {
                // The largest weight that still fits, or one step of an `f32` more.
                let mut score = (left.ln() * f64::from(temperature)) as f32;
                while (f64::from(score) / f64::from(temperature)).exp() > left { score = score.next_down(); }
                if xorshift64(&mut rng) < 0.1 { score = score.next_up(); }
                row.push(score);
                left -= (f64::from(score) / f64::from(temperature)).exp();
                if left <= 0.0 { break; }
            }
            let tail = [-30.0f32, -60.0, -100.0, -800.0, -2000.0][(xorshift64(&mut rng) * 5.0) as usize];
            row.resize(row.len() + (xorshift64(&mut rng) * 40.0) as usize, tail * temperature);
            for top_p in [0.5f32, 0.5f32.next_down(), 0.5f32.next_up()] {
                let p = SampleParams { temperature, top_k: 0, top_p, min_p: 0.0, ..Default::default() };
                let want = decision_check::definition(&row, &p, |_| true);
                let got = build_target_dist(&row, temperature, 0, 0.0, top_p);
                assert_eq!(decision_check::difference(&got, &want), None, "round {round}, top-p {top_p}, T {temperature}: {row:?}");
                *(if want.len() == 1 { &mut one } else { &mut more }) += 1;
            }
        }
        assert!(one > 5000 && more > 5000, "{one} with one token, {more} with more");
    }

    #[test]
    fn exact_sums_know_every_f64() {
        let sum = |weights: &[f64]| {
            let mut s = ExactSum::ZERO;
            weights.iter().for_each(|&w| s.add(w));
            s
        };
        let tiny = f64::from_bits(1);
        assert!(sum(&[1.0, tiny]) != sum(&[1.0]) && sum(&[1.0, tiny]).reaches(&sum(&[1.0])) && !sum(&[1.0]).reaches(&sum(&[1.0, tiny])));
        assert!(sum(&[f64::MIN_POSITIVE]) == sum(&[f64::MIN_POSITIVE / 2.0; 2]) && sum(&[0.0]) == ExactSum::ZERO);
        assert!(sum(&vec![1.0 - f64::EPSILON / 2.0; 1 << 12]).share(1.0 / 4096.0, false) == sum(&[1.0 - f64::EPSILON / 2.0]));
        let half = sum(&[1.0, 1.0]).share(0.5, false);
        assert!(half == sum(&[1.0]) && sum(&[1.0, 1.0]).share(0.5, true) == sum(&[1.0, tiny]));
        assert!(sum(&[1.0, 1.0, tiny]).share(0.5, false) == sum(&[1.0, tiny]), "rounded up to a whole step");
        assert!(sum(&[1.0]).share(f32::from_bits(1), false) == sum(&[f64::from(f32::from_bits(1))]));
        assert!(sum(&[1.0]).share(0.0, false) == ExactSum::ZERO);
    }

    /// Every temperature above 0 counts as it is.
    #[test]
    fn very_low_temperatures_are_not_raised() {
        for (t, second) in [(1e-5f32, 0.450_166), (1e-6, 0.119_202_92), (1e-7, 2.061e-9), (f32::from_bits(1), 0.0)] {
            let got = build_target_dist(&[0.0, -2e-6], t, 2, 0.0, 1.0);
            assert!((got[1].1 - second).abs() < 1e-6 * second.max(1e-3), "T {t}: {got:?}");
            let p = SampleParams { temperature: t, top_k: 2, top_p: 1.0, min_p: 0.0, ..Default::default() };
            assert_eq!(decision_check::difference(&got, &decision_check::definition(&[0.0, -2e-6], &p, |_| true)), None);
        }
    }

    #[test]
    fn a_probability_that_is_no_number_is_a_difference() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(decision_check::difference(&[(0, bad)], &[(0, 1.0)]).is_some());
            assert!(decision_check::difference(&[(0, 1.0)], &[(0, f64::from(bad))]).is_some());
            assert!(decision_check::difference(&[(0, bad)], &[(0, f64::from(bad))]).is_some());
        }
        assert_eq!(decision_check::difference(&[(0, 1.0)], &[(0, 1.0)]), None);
    }

    #[test]
    fn the_parent_of_a_node_comes_from_its_mask() {
        // 0 - 1 - 3, and 2 as another child of 0.
        let parents: Vec<_> = [0b1, 0b11, 0b101, 0b1011].iter().enumerate().map(|(j, &m)| tree_parent(m, j)).collect();
        assert_eq!(parents, [None, Some(0), Some(0), Some(1)]);
    }

    /// The ranking kernels compare numbers, so -0 and +0 tie and the smaller ID wins. The complete row has to
    /// give the same order, or the answer would depend on which of the two decides.
    #[test]
    fn signed_zeros_tie_like_on_the_gpu() {
        let mut pieces: Vec<Vec<u8>> = (0..150u32).map(|i| format!("w{i}").into_bytes()).collect();
        pieces.push(b" to=self".to_vec());
        let tok = GlimmerTokenizer::from_test_vocab(&pieces.iter().map(Vec::as_slice).collect::<Vec<_>>());
        let gd = owing(true, &tok, 150);
        for (even, odd) in [(-0.0f32, 0.0f32), (0.0, -0.0)] {
            // 100 equal scores, so that the last place of every top-k is a tie as well.
            let mut row = vec![-9.0f32; EOT_ID as usize + 1];
            for id in 20..120 { row[id] = if id % 2 == 0 { even } else { odd }; }
            row[EOS_ID as usize] = 3.0;
            // What `df_better` makes of it.
            let mut ids: Vec<u32> = (0..row.len() as u32).collect();
            ids.sort_by(|&a, &b| {
                let (x, y) = (row[a as usize], row[b as usize]);
                if x > y || (x == y && a < b) { std::cmp::Ordering::Less } else { std::cmp::Ordering::Greater }
            });
            ids.truncate(64);
            assert_eq!(ids[..3], [EOS_ID, 20, 21]);
            let vals: Vec<f32> = ids.iter().map(|&id| row[id as usize]).collect();
            for top_k in [1, 2, 20, 63, 64] {
                let p = SampleParams { temperature: 1.0, top_k, top_p: 1.0, ..Default::default() };
                for guards in [None, Some(&gd)] {
                    let complete = ExactVerifier::new(&p, &HashMap::new(), guards, None, &tok).distribution(&row);
                    let first = if guards.is_some() { 20 } else { EOS_ID };
                    assert_eq!((complete[0].0, complete.len()), (first, top_k));
                    match dist_from_top64(&ids, &vals, &p, guards, &tok) {
                        Some(short) => assert_eq!(short, complete, "k {top_k}"),
                        None => assert!(guards.is_some() && top_k == 64, "one of the 64 is forbidden"),
                    }
                }
            }
            assert_eq!(pick_best_guarded_token(&row, &gd, &tok), 20);
        }
    }

    /// Zero Entropy draws output number n of a request from the same numbers however it is produced: in one
    /// step or many, and whatever the drafter proposed. That holds from any starting position.
    #[test]
    fn positions_count_on_from_where_the_request_starts() {
        let tok = GlimmerTokenizer::from_test_vocab(&[b"a", b"b", b" to=self"]);
        let gd = owing(true, &tok, 2);
        let mut row = vec![-20.0f32; EOT_ID as usize + 1];
        (row[EOT_ID as usize], row[0], row[1]) = (10.0, 0.0, 0.0);
        let empty = HashMap::new();
        let mut rng = 9;
        for first in [0, 4, 1000] {
            for seed in [1, 3, 8] {
                let start = SampleParams { seed, ze_position: Some(first), temperature: 1.0, top_k: 2, top_p: 1.0, ..Default::default() };
                let alone: Vec<u32> = (0..40)
                    .map(|n| {
                        let p = SampleParams { ze_position: Some(first + n), ..start };
                        sample_host_logits_row(&mut row.clone(), &p, &mut rng, &empty, Some(&gd), None, &tok)
                    })
                    .collect();
                // The loop of `generate`: a token from the prompt, then steps that count on from there.
                let mut generated = vec![sample_host_logits_row(&mut row.clone(), &start, &mut rng, &empty, Some(&gd), None, &tok)];
                let mut rejections = 0;
                while generated.len() < alone.len() {
                    let p = start.after(generated.len());
                    let mut v = ExactVerifier::new(&p, &empty, Some(&gd), None, &tok);
                    // Every draft has a mistake in it, each time at another depth.
                    let wrong = generated.len() % 5;
                    for depth in 0..6 {
                        let Some(&next) = alone.get(generated.len()) else { break };
                        let token = if depth == wrong { 1 - next } else { next };
                        let draft = DraftProposal { token, cand_ids: [token; 16], q_probs: [1.0; 16] };
                        let (id, accepted) = v.sequence_step(&mut row.clone(), Some(&draft), &mut rng);
                        generated.push(id);
                        rejections += usize::from(!accepted);
                        if !accepted { break; }
                    }
                }
                assert_eq!(generated, alone, "seed {seed}, from position {first}");
                assert!(rejections > 5);
            }
        }
        assert_eq!(rng, 9, "the race has its own numbers");
        assert_eq!(SampleParams::default().after(7).ze_position, None);
    }

    /// The GPU's 64 best tokens may only decide a constrained row if the complete scores would give the
    /// same distribution.
    #[test]
    fn a_shortlist_decides_constrained_rows_exactly_or_not_at_all() {
        let mut pieces: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
        for i in 0..200 {
            pieces.extend([format!("name{i}"), format!("{}", i + 10), format!("\"key{i}\":"), format!(" to=t{i}")].map(String::into_bytes));
        }
        pieces.extend([" to=", "to", "\"}", "</atem:parameter>", "\u{e9}"].map(|s| s.as_bytes().to_vec()));
        let tok = GlimmerTokenizer::from_test_vocab(&pieces.iter().map(Vec::as_slice).collect::<Vec<_>>());
        let json = |schema: serde_json::Value, prefix: &str| {
            let mut gd = json_guard(schema);
            assert!(gd.json.as_mut().unwrap().fsm.advance_bytes(prefix.as_bytes()));
            gd
        };
        let tools: Vec<_> = (0..70)
            .map(|i| serde_json::json!({"function": {"name": format!("t{i}"), "parameters": {"type": "object", "properties": {
                "s": {"type": "string"}, "n": {"type": "integer"}}}}}))
            .collect();
        let tool = |forced: Option<&str>, must| SamplingGuards {
            json: None,
            tool: Some(ToolCallChannelGuard::new(&tools, forced, false, must, true)),
        };
        let open = "<atem:function_calls>\n<atem:invoke name=\"t1\">\n";
        let object = serde_json::json!({"type": "object"});
        let states = [
            json(object.clone(), ""), json(object.clone(), "{"), json(object.clone(), "{\"x\":"), json(object.clone(), "{\"x\":\""),
            json(object.clone(), "{\"x\":1"), json(object.clone(), "{\"x\":true}"), json(object, "{\"x\":\"\u{c3}"),
            json(serde_json::json!({"type": "integer", "minimum": 5}), ""),
            tool(None, false), tool(None, true),
            tool(Some(&format!(" to=t1<|message|>{open}")), false),
            tool(Some(&format!(" to=t1<|message|>{open}<atem:parameter name=\"s\">")), false),
            tool(Some(&format!(" to=t1<|message|>{open}<atem:parameter name=\"n\">4")), false),
        ];
        let mut rng = init_rng_state(301);
        let (mut decided, mut complete) = (0, 0);
        for (state, gd) in states.iter().enumerate() {
            for round in 0..24 {
                // Steps of 1/8, so that ties at the end of the shortlist are common.
                let row: Vec<f32> = (0..pieces.len()).map(|_| (xorshift64(&mut rng) * 64.0).floor() as f32 * 0.125).collect();
                let mut ranked: Vec<(u32, f32)> = (0u32..).zip(row.iter().copied()).collect();
                ranked.sort_unstable_by(cmp_logit_desc_id_asc);
                let (ids, vals): (Vec<u32>, Vec<f32>) = ranked[..64].iter().copied().unzip();
                for top_k in [1, 4, 16, 20, 40, 64] {
                    let p = SampleParams { temperature: 0.7, top_k, top_p: 0.92, min_p: 0.04, ..Default::default() };
                    let what = format!("state {state}, round {round}, k {top_k}");
                    if !(0..pieces.len() as u32).any(|id| gd.allows_token(id, &tok)) { continue; }
                    let want = masked_reference(&row, &p, |id| gd.allows_token(id, &tok));
                    assert_same_dist(&target_dist_guarded(&row, &p, gd, &tok), &want, &what);
                    match dist_from_top64(&ids, &vals, &p, Some(gd), &tok) {
                        Some(d) => { assert_same_dist(&d, &want, &what); decided += 1; }
                        None => complete += 1,
                    }
                }
            }
        }
        assert!(decided > 200 && complete > 200, "{decided} decided by the shortlist, {complete} not");
    }

    #[test]
    fn penalties_and_bias_come_before_the_forbidden_tokens_are_left_out() {
        let tok = GlimmerTokenizer::from_test_vocab(&[b"a", b"b", b"c", b" to=self"]);
        let gd = owing(true, &tok, 3);
        let mut row = vec![-20.0f32; EOT_ID as usize + 1];
        (row[EOT_ID as usize], row[0], row[1], row[2]) = (5.0, 1.0, 0.9, 0.0);
        let bias = HashMap::from([(2, 2.0), (EOT_ID, 3.0)]);
        let counts = HashMap::from([(0, 2)]);
        let p = SampleParams { temperature: 0.7, top_k: 2, top_p: 1.0, frequency_penalty: 0.4, ..Default::default() };
        let mut adjusted = row.clone();
        adjusted[0] -= 0.8;
        adjusted[2] += 2.0;
        let want = masked_reference(&adjusted, &p, |id| id != EOT_ID && id != EOS_ID);
        assert!(want.contains_key(&2) && want.contains_key(&1));
        let v = ExactVerifier::new(&p, &counts, Some(&gd), Some(&bias), &tok);
        v.adjust(&mut row);
        assert_same_dist(&v.distribution(&row), &want, "penalties and bias");
    }

    #[test]
    fn a_speculative_step_draws_like_plain_decoding_when_an_answer_is_still_owed() {
        // Zero Entropy makes every draw depend on the seed and position only, so all paths must agree exactly,
        // also where the reply passes from reasoning into the JSON answer within one step.
        let tok = GlimmerTokenizer::from_test_vocab(&[b"a", b"b", b" to=self", b" to=user", b"{", b"}", b"{}", b" "]);
        let gd = owing(true, &tok, 2);
        let vocab = [EOT_ID, EOS_ID, EOM_ID, START_ID, MESSAGE_ID].into_iter().max().unwrap() as usize + 1;
        let mut free = vec![-20.0f32; vocab];
        (free[EOT_ID as usize], free[0], free[1]) = (10.0, 0.0, 0.0);
        let certain = |id: u32| {
            let mut row = free.clone();
            row[id as usize] = 60.0;
            row
        };
        let mut answer = vec![1.0f32; vocab];
        answer[EOT_ID as usize] = 10.0;
        let rows = [free.clone(), free.clone(), certain(EOM_ID), certain(START_ID), certain(3), certain(MESSAGE_ID), answer];
        let node = |token, depth: usize, children| DraftTreeNode {
            token, parent: depth as i32 - 1, depth: depth as u32, anc_mask: 1, children, score: 1.0,
        };
        let empty = HashMap::new();
        let mut openings = [0; 2];
        for seed in 0..20 {
            let p = SampleParams { seed, ze_position: Some(4), temperature: 1.0, top_k: 2, top_p: 1.0, ..Default::default() };
            let (mut plain_guard, mut plain) = (gd.clone(), Vec::new());
            for (i, row) in rows.iter().enumerate() {
                let here = SampleParams { ze_position: Some(4 + i), ..p };
                let id = sample_host_logits_row(&mut row.clone(), &here, &mut 1, &empty, Some(&plain_guard), None, &tok);
                plain_guard.commit_token(id, &tok);
                plain.push(id);
            }
            assert_eq!(plain[2..6], [EOM_ID, START_ID, 3, MESSAGE_ID]);
            openings[usize::from(plain[6] == 6)] += 1;
            assert!(matches!(plain[6], 4 | 6), "the answer must open an object: {plain:?}");

            let chain: Vec<DraftProposal> =
                plain.iter().map(|&token| DraftProposal { token, cand_ids: [token; 16], q_probs: [0.0; 16] }).collect();
            let mut v = ExactVerifier::new(&p, &empty, Some(&gd), None, &tok);
            let by_chain: Vec<u32> =
                rows.iter().zip(&chain).map(|(r, d)| v.sequence_step(&mut r.clone(), Some(d), &mut 1).0).collect();
            assert_eq!(by_chain, plain, "chain, seed {seed}");

            let mut nodes = vec![node(0, 0, vec![1])];
            nodes.extend((1..rows.len()).map(|d| node(plain[d - 1], d, if d + 1 < rows.len() { vec![d + 1] } else { vec![] })));
            let tree = DraftTree { nodes, depths: [0; 16], masks: [1; 16] };
            let mut v = ExactVerifier::new(&p, &empty, Some(&gd), None, &tok);
            let (mut by_tree, mut next) = (Vec::new(), Some(0));
            while let Some(cur) = next {
                let (id, child) = v.tree_step(&mut rows[cur].clone(), &tree, cur, &mut 1);
                by_tree.push(id);
                next = child;
            }
            assert_eq!(by_tree, plain, "tree, seed {seed}");
        }
        assert!(openings.iter().all(|&n| n > 0), "{openings:?}");
    }

    /// What a client would get if the model wanted the tokens in `wish` whatever the guard says.
    fn guarded_reply(gd: &SamplingGuards, wish: &[u32], tok: &GlimmerTokenizer) -> std::result::Result<Vec<u32>, usize> {
        let mut gd = gd.clone();
        for (i, &id) in wish.iter().enumerate() {
            if !gd.allows_token(id, tok) { return Err(i); }
            gd.commit_token(id, tok);
            assert!(gd.failure().is_none());
        }
        Ok(wish.to_vec())
    }

    #[test]
    fn only_declared_tools_can_be_addressed() {
        let tok = GlimmerTokenizer::from_test_vocab(&[
            b" to=", b"forecast", b"unknown", b"user", b"self", b"commentary", b"fore", b"cast", b"assistant",
            b"{}", b"hi", b"<atem:invoke name=\"forecast\">", b"<atem:invoke name=\"unknown\">", b"</atem:invoke>",
        ]);
        let (to, forecast, unknown, user, own, note, fore, cast, assistant, empty, hi) = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10);
        let (open, open_other, close) = (11, 12, 13);
        let declared = [serde_json::json!({"function": {"name": "forecast", "parameters": {"type": "object"}}}),
                        serde_json::json!({"function": {"name": "user"}})];
        let guard = |tools: &[serde_json::Value], forced: Option<&str>, in_user, required| SamplingGuards {
            json: None,
            tool: Some(ToolCallChannelGuard::new(tools, forced, in_user, required, true)),
        };
        let auto = guard(&declared, None, false, false);
        let call = [to, forecast, MESSAGE_ID, open, close];
        let ok = |gd: &SamplingGuards, wish: &[u32]| assert!(guarded_reply(gd, wish, &tok).is_ok(), "{wish:?}");
        let stops_at = |gd: &SamplingGuards, wish: &[u32], at| assert_eq!(guarded_reply(gd, wish, &tok), Err(at), "{wish:?}");

        ok(&auto, &call);
        ok(&auto, &[to, fore, cast, MESSAGE_ID, open, close, EOT_ID]);
        for channel in [user, own, note] { ok(&auto, &[to, channel, MESSAGE_ID, hi, EOM_ID]); }
        ok(&auto, &[MESSAGE_ID, hi, EOT_ID]); // no recipient at all is an answer
        ok(&auto, &[EOT_ID]);
        stops_at(&auto, &[to, unknown], 1);
        stops_at(&auto, &[to, fore, MESSAGE_ID], 2);
        stops_at(&auto, &[to, forecast, MESSAGE_ID, empty], 3);
        stops_at(&auto, &[to, forecast, MESSAGE_ID, open_other], 3);
        stops_at(&auto, &[to, forecast, MESSAGE_ID, EOT_ID], 3);
        stops_at(&auto, &[to, forecast, EOT_ID], 2);
        // A second message is checked like the first.
        let second = |rest: &[u32]| [&call[..], &[EOM_ID, START_ID, assistant, to], rest].concat();
        ok(&auto, &second(&[user, MESSAGE_ID, hi, EOT_ID]));
        stops_at(&auto, &second(&[unknown]), 9);

        for none in [guard(&[], None, false, false), guard(&declared[1..], None, false, false)] {
            ok(&none, &[to, user, MESSAGE_ID, hi, EOT_ID]);
            stops_at(&none, &[to, forecast], 1);
        }
        stops_at(&guard(&[], None, true, false), &[hi, EOM_ID, START_ID, to, forecast], 4);

        let must = guard(&declared, None, false, true);
        stops_at(&must, &[to, user], 1);
        stops_at(&must, &[to, own, MESSAGE_ID, hi, EOT_ID], 4);
        ok(&must, &[&call[..], &[EOM_ID, START_ID, to, user, MESSAGE_ID, hi, EOT_ID]].concat());
        stops_at(&must, &second(&[unknown]), 9);

        // A named tool leaves no other, neither in this call nor in a later one.
        let two = [declared[0].clone(), serde_json::json!({"function": {"name": "unknown"}})];
        let named = guard(&two, Some(" to=forecast<|message|><atem:function_calls>\n<atem:invoke name=\"forecast\">\n"), false, false);
        assert_eq!(named.tool.as_ref().unwrap().tool_names().collect::<Vec<_>>(), ["forecast"]);
        stops_at(&named, &[EOT_ID], 0);
        stops_at(&named, &[close, EOM_ID, START_ID, to, unknown], 4);
        ok(&named, &[close, EOM_ID, START_ID, to, user, MESSAGE_ID, hi, EOT_ID]);
        ok(&guard(&two, None, false, false), &[to, unknown, MESSAGE_ID, open_other, close]);
    }

    /// Exact target distribution of one row, computed the slow and obvious way.
    fn reference_dist(row: &[f32], t: f32) -> Vec<f64> {
        let e: Vec<f64> = row.iter().map(|&v| f64::from(v / t).exp()).collect();
        let sum: f64 = e.iter().sum();
        e.iter().map(|v| v / sum).collect()
    }

    #[test]
    fn filler_is_never_accepted_even_if_the_model_repeats_the_root() {
        let certain = [(5u32, 1.0f32)];
        for n in [1, 2, 16] {
            let tree = crate::dflash::root_and_filler(5, n);
            assert_eq!(tree.nodes.len(), n);
            for (j, node) in tree.nodes.iter().enumerate() {
                assert!(node.children.is_empty() && node.token == 5);
                assert_eq!((node.anc_mask, node.depth as i32), (tree.masks[j], tree.depths[j]));
                assert_eq!(tree_parent(node.anc_mask, j), (j > 0).then_some(0));
            }
            for race in [None, Some(crate::zero_entropy::Race { seed: 1, position: 0 })] {
                assert_eq!(verify_tree_step_stochastic(&certain, &tree, 0, race, &mut 1), (5, None));
            }
        }
        // The same tree with the child listed goes on, which is what the control did before.
        let mut tree = crate::dflash::root_and_filler(5, 2);
        tree.nodes[0].children.push(1);
        assert_eq!(verify_tree_step_stochastic(&certain, &tree, 0, None, &mut 1), (5, Some(1)));
    }

    #[test]
    fn snapshots_of_another_arithmetic_or_of_earlier_versions_have_another_name() {
        let (model, options) = ((52, 6656), (1 << 20, false));
        let names: std::collections::HashSet<String> = (0..16).map(|a| snapshot_settings(model, options, a)).collect();
        assert_eq!(names.len(), 16);
        // v2.22.0 wrote this for every arithmetic, so not even the usual one may accept it.
        let before = format!("glimmer-kv-fp-v3 {model:?} {options:?}");
        assert!(names.iter().all(|name| !name.starts_with(&before)));
        assert_ne!(snapshot_settings(model, options, 0), snapshot_settings(model, (1 << 20, true), 0));
    }

    #[test]
    fn only_modes_the_kernels_have_are_accepted() {
        for good in [None, Some(""), Some("0"), Some("1"), Some("2"), Some("3")] {
            check_bm32(good).unwrap();
        }
        for bad in ["4", "-1", "01", "1 ", " 1", "1.0", "true", "3x", "\u{fffd}", "99999999999"] {
            let error = check_bm32(Some(bad)).unwrap_err().to_string();
            assert!(error.contains("must be 0, 1, 2 or 3") && error.contains(&format!("{bad:?}")), "{error}");
        }
    }

    #[test]
    fn speculative_sampling_keeps_the_target_distribution() {
        // First token of a step, with two of its candidates drafted: the drafts must not change its odds.
        let vocab = 6;
        let tok = make_test_tokenizer(4);
        let row = [0.3f32, 1.2, -0.4, 0.9, 0.0, 0.5];
        let node = |token, parent, children: Vec<usize>| DraftTreeNode {
            token, parent, depth: u32::from(parent >= 0), anc_mask: 1, children, score: 1.0,
        };
        let tree = DraftTree {
            nodes: vec![node(0, -1, vec![1, 2]), node(1, 0, vec![]), node(4, 0, vec![])],
            depths: [0; 16],
            masks: [1; 16],
        };
        let mut prop = DraftProposal { token: 0, cand_ids: [0; 16], q_probs: [0.0; 16] };
        prop.cand_ids[..2].copy_from_slice(&[1, 4]);
        prop.q_probs[..2].copy_from_slice(&[0.7, 0.3]);

        for (penalty, bias) in [(0.0, None), (0.8, Some(HashMap::from([(3u32, 1.0f32)])))] {
            let params =
                SampleParams { temperature: 0.7, top_k: 0, top_p: 1.0, presence_penalty: penalty, ..Default::default() };
            let counts = HashMap::from([(1u32, 1u32)]);
            let mut adjusted = row;
            adjusted[1] -= penalty;
            if let Some(b) = &bias {
                adjusted[3] += b[&3];
            }
            let want = reference_dist(&adjusted, 0.7);
            let n = 200_000;
            let mut rng = init_rng_state(11);
            let (mut tree_hits, mut seq_hits) = (vec![0usize; vocab], vec![0usize; vocab]);
            for _ in 0..n {
                let mut exact = ExactVerifier::new(&params, &counts, None, bias.as_ref(), &tok);
                tree_hits[exact.tree_step(&mut row.clone(), &tree, 0, &mut rng).0 as usize] += 1;
                // A linear draft proposes a token drawn from its own distribution.
                prop.token = if xorshift64(&mut rng) < 0.7 { 1 } else { 4 };
                let mut exact = ExactVerifier::new(&params, &counts, None, bias.as_ref(), &tok);
                seq_hits[exact.sequence_step(&mut row.clone(), Some(&prop), &mut rng).0 as usize] += 1;
            }
            for i in 0..vocab {
                for (name, hits) in [("tree", &tree_hits), ("chain", &seq_hits)] {
                    let got = hits[i] as f64 / n as f64;
                    assert!((got - want[i]).abs() < 0.006, "{name} token {i}: {got:.4} instead of {:.4}", want[i]);
                }
            }
        }
    }
}
