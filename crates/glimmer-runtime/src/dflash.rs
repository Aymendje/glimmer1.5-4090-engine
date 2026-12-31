use crate::weights::{
    expect_architecture, find_optional_gguf, positive_number, whole_number, FileStamp, ModelHparams, ModelWeights,
};
use crate::zero_entropy::Race;
use anyhow::{bail, ensure, Context, Result};
use glimmer_core::gguf::{
    dequantize_slice, expect_dims, f16_bits_to_f32, GgmlType, GgufFile, GgufTensorInfo, GgufValue,
};
use glimmer_cuda::runtime::{
    rt_add_f32, rt_batch_top16, rt_dflash_attn_noncausal_batched, rt_dflash_attn_noncausal_slot,
    rt_dflash_compact_taps, rt_dflash_conv, rt_dflash_conv_batched, rt_dflash_copy_tap,
    rt_dflash_qk_norm_rope_neox, rt_dflash_qk_norm_rope_neox_batched,
    rt_dflash_ring_append_batched, rt_dflash_ring_append_slot, rt_f16_linear, rt_q2k_linear_xoff,
    rt_q3k_linear_xoff, rt_q4k_linear_xoff, rt_q6k_gemm_m16_sub, rt_repack_kquant, rt_rmsnorm,
    rt_swiglu, CublasHandle, CudaEvent, CudaGraphExec, CudaStream, GpuBuf, PinnedHostBuf,
};
use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

/// Replies that can be drafted for in one step.
pub const MAX_DFLASH_SLOTS: usize = 8;
/// Candidates the selector weighs per draft position, and the size of its buffers on the stack.
const SELECTOR_MAX_RANK: usize = 256;
/// Rings kept on the GPU (50 MiB each). The last one belongs to the fast lane, so that a short question
/// is drafted at full speed even while other requests hold the rest.
pub const DFLASH_RING_SLOTS: usize = MAX_DFLASH_SLOTS + 1;
pub const FAST_RING_SLOT: usize = MAX_DFLASH_SLOTS;

/// How far ahead the drafter looks for each of `n` replies. Together with the last token of each, their
/// drafts fill the 16 rows of one pass.
pub fn draft_depth(n: usize) -> usize {
    match n {
        0..=2 => 7,
        3 => 4,
        n => (16 / n).saturating_sub(1),
    }
}

/// One node in a DFlash 2 DDTree (<=16 nodes in topological order: `parent < node_idx` always!).
#[derive(Debug, Clone)]
pub struct DraftTreeNode {
    pub token: u32,
    pub parent: i32,
    pub depth: u32,
    pub anc_mask: u32,
    pub children: Vec<usize>,
    pub score: f32,
}

/// Complete 1..=16-node DFlash 2 DDTree ready for single-pass tree verification on the target model!
#[derive(Debug, Clone)]
pub struct DraftTree {
    pub nodes: Vec<DraftTreeNode>,
    pub depths: [i32; 16],
    pub masks: [u32; 16],
}

/// One drafted position from DFlash 2's bilinear selector, carrying its exact top-16 proposal
/// distribution `q_probs` for mathematically lossless speculative rejection sampling when `temp > 0`!
#[derive(Debug, Clone, Copy)]
pub struct DraftProposal {
    pub token: u32,
    pub cand_ids: [u32; 16],
    pub q_probs: [f32; 16],
}

impl DraftProposal {
    #[inline]
    pub fn q_prob(&self, tok: u32) -> f32 {
        for j in 0..16 {
            if self.cand_ids[j] == tok {
                return self.q_probs[j];
            }
        }
        0.0
    }
}

fn dflash_xorshift64(state: &mut u64) -> f64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    (x >> 11) as f64 / ((1u64 << 53) as f64)
}

// A draw-dependent gate must stop the NEXT proposal. Dropping the token just drawn
// changes the proposal distribution seen by rejection sampling.
fn sample_proposal(q: &[f32], cumulative: &mut f32, cutoff: f32, rng: &mut u64) -> Option<usize> {
    if cutoff > 0.0 && *cumulative < cutoff { return None; }
    let mut u = dflash_xorshift64(rng) * q.iter().map(|&p| f64::from(p)).sum::<f64>();
    let mut last = None;
    for (idx, &p) in q.iter().enumerate() {
        if p <= 0.0 { continue; }
        last = Some(idx);
        u -= f64::from(p);
        if u < 0.0 { break; }
    }
    let pick = last?;
    *cumulative *= q[pick];
    Some(pick)
}

pub enum DrafterLinear {
    Q2K { data: GpuBuf, k: usize, n: usize },
    Q3K { data: GpuBuf, k: usize, n: usize },
    Q4K { data: GpuBuf, k: usize, n: usize },
    Fp16 { data: GpuBuf, k: usize, n: usize },
}

impl DrafterLinear {
    fn vram_bytes(&self) -> usize {
        match self {
            Self::Q2K { data, .. }
            | Self::Q3K { data, .. }
            | Self::Q4K { data, .. }
            | Self::Fp16 { data, .. } => data.len_bytes(),
        }
    }

    #[inline]
    fn is_kquant(&self) -> bool {
        matches!(self, Self::Q2K { .. } | Self::Q3K { .. } | Self::Q4K { .. })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_xoff(
        &self,
        stream: &CudaStream,
        cublas: &CublasHandle,
        x: &GpuBuf,
        y: &GpuBuf,
        ws_w16: &GpuBuf,
        ws_x16: &GpuBuf,
        ws_x16_off: usize,
        m: i32,
    ) -> Result<()> {
        match self {
            Self::Q2K { data, k, n } => {
                rt_q2k_linear_xoff(stream, cublas, x, data, y, ws_w16, ws_x16, ws_x16_off, m, *k as i32, *n as i32)
            }
            Self::Q3K { data, k, n } => {
                rt_q3k_linear_xoff(stream, cublas, x, data, y, ws_w16, ws_x16, ws_x16_off, m, *k as i32, *n as i32)
            }
            Self::Q4K { data, k, n } => {
                rt_q4k_linear_xoff(stream, cublas, x, data, y, ws_w16, ws_x16, ws_x16_off, m, *k as i32, *n as i32)
            }
            Self::Fp16 { data, k, n } => {
                rt_f16_linear(stream, cublas, x, data, y, ws_x16, m, *k as i32, *n as i32)
            }
        }
    }

    fn run(
        &self,
        stream: &CudaStream,
        cublas: &CublasHandle,
        x: &GpuBuf,
        y: &GpuBuf,
        ws_w16: &GpuBuf,
        ws_x16: &GpuBuf,
        m: i32,
    ) -> Result<()> {
        self.run_xoff(stream, cublas, x, y, ws_w16, ws_x16, 0, m)
    }
}

pub struct DrafterLayer {
    pub attn_norm: GpuBuf,
    pub aconv_base: GpuBuf,
    pub aconv_proj: DrafterLinear,
    pub wq: DrafterLinear,
    pub wk: DrafterLinear,
    pub wv: DrafterLinear,
    pub wo: DrafterLinear,
    pub q_norm: GpuBuf,
    pub k_norm: GpuBuf,

    pub ffn_norm: GpuBuf,
    pub fconv_base: GpuBuf,
    pub fconv_proj: DrafterLinear,
    pub ffn_gate: DrafterLinear,
    pub ffn_up: DrafterLinear,
    pub ffn_down: DrafterLinear,

    // F16 SWA KV ring buffer: [8 KV heads, ring_size, 128] (~20 MiB per layer -> 100 MiB total!)
    pub k_ring: GpuBuf,
    pub v_ring: GpuBuf,
}

pub struct DFlash2Drafter {
    /// The file it was loaded from. Its content decides whether saved rings can be used again.
    pub stamp: FileStamp,
    /// Kept mmap'd in host RAM so the 197 MiB BF16 selector_predecessor/successor tables stay off VRAM!
    gguf: GgufFile,
    pub n_layers: usize,
    pub d_model: usize,
    pub d_ff: usize,
    pub n_q_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub block_size: usize,
    pub conv_groups: usize,
    pub rank: usize,
    pub top_k: usize,
    pub swa_window: usize,
    pub ring_size: usize,
    pub max_slots: usize,
    /// How often drafts were asked for, so that a check can tell that nothing was drafted.
    pub calls: u64,
    pub rope_base: f32,
    pub eps: f32,
    pub mask_token_id: u32,
    pub target_layers: Vec<usize>,

    pub fc: DrafterLinear,
    pub enc_norm: GpuBuf,
    pub out_norm: GpuBuf,
    pub sel_h: DrafterLinear,
    pub layers: Vec<DrafterLayer>,

    // Pre-allocated drafter scratch buffers
    pub ws_taps: GpuBuf,     // [ubatch, 5 * d_model] f32 (~65 MiB)
    ws_x16: GpuBuf,          // [ubatch, 5 * d_model] fp16 (~32.5 MiB)
    ws_enc: GpuBuf,          // [ubatch, d_model] f32
    ws_inj_k: GpuBuf,        // [ubatch, 1024] f32
    ws_inj_v: GpuBuf,        // [ubatch, 1024] f32

    // Block draft scratch (B = 16)
    ws_cur: GpuBuf,          // [16, d_model] f32
    ws_norm: GpuBuf,         // [16, d_model] f32
    ws_conv: GpuBuf,         // [16, d_model] f32
    ws_dyn: GpuBuf,          // [16, 1664] f32
    ws_q: GpuBuf,            // [16, 4096] f32
    ws_k: GpuBuf,            // [16, 1024] f32
    ws_v: GpuBuf,            // [16, 1024] f32
    ws_attn_o: GpuBuf,       // [16, 4096] f32
    ws_branch: GpuBuf,       // [16, d_model] f32
    ws_ffn_g: GpuBuf,        // [16, d_ff] f32
    ws_ffn_u: GpuBuf,        // [16, d_ff] f32
    ws_offer_hid: GpuBuf,    // [15, d_model] f32
    ws_gate: GpuBuf,         // [15, 256] f32
    ws_top_ids: GpuBuf,      // [15, 16] u32
    ws_top_vals: GpuBuf,     // [15, 16] f32
    ws_top_tmp: GpuBuf,      // 2-stage Split-V top-16 scratch (64 KB)
    d_base_pos: GpuBuf,      // 1 x i32 (for draft CUDA Graph dynamic position!)
    d_min_pos: GpuBuf,       // 1 x i32 (earliest valid tap position for solo slot — prevents stale ring reads!)
    d_inj_pos: GpuBuf,       // 1 x i32 (for inject_taps CUDA Graph dynamic position!)
    d_batch_row_pos: GpuBuf,      // 16 x i32 per-row RoPE/append positions for single-pass B=2..8!
    d_batch_row_df_slots: GpuBuf, // 16 x i32 per-row drafter ring slot for single-pass B=2..8 inject!
    d_batch_seq_df_slots: GpuBuf, // 8 x i32 per-seq drafter ring slot for single-pass B=2..8 draft!
    d_batch_seq_base_pos: GpuBuf, // 8 x i32 per-seq base_pos for single-pass B=2..8 draft!
    d_batch_seq_min_pos: GpuBuf,  // 8 x i32 per-seq earliest valid tap position for single-pass B=2..8 draft!
    slot_valid_start: [usize; DFLASH_RING_SLOTS],
    ws_taps_stage: GpuBuf,   // [16, 5 * d_model] f32 staging for per-sequence slice inject in B=2..8!
    draft_graphs: HashMap<(usize, usize), CudaGraphExec>,         // (df_slot, offer)
    inject_graphs: HashMap<(usize, usize), CudaGraphExec>,        // (df_slot, seq_len)
    inject_slice_graphs: HashMap<(usize, usize), CudaGraphExec>,  // (df_slot, seq_len) from ws_taps_stage
    draft_batched_graphs: HashMap<(usize, usize), CudaGraphExec>, // (n_seqs, seq_len) single-pass B=2..8 draft!
    inject_batched_graph: Option<CudaGraphExec>,                  // single-pass M=16 B=2..8 tap inject!
    aux_streams: [CudaStream; 2],
    ev_fork: CudaEvent,
    ev_j1: CudaEvent,
    ev_j2: CudaEvent,

    /// Input rows in pinned memory, so uploading them doesn't stall the CPU.
    host_emb: PinnedHostBuf,
    /// Signals that the last upload from `host_emb` is done and the buffer may be rewritten.
    ev_emb: CudaEvent,
    cached_mask_emb: Vec<f32>,
    sel_pred_span: (GgmlType, usize, usize, usize),
    sel_succ_span: (GgmlType, usize, usize, usize),
    host_prev: Vec<f32>,
    host_next: Vec<f32>,
    host_gate: Vec<f32>,
    host_ids: Vec<u32>,
    host_vals: Vec<f32>,

    pub total_vram_bytes: usize,
}

/// Bytes of FP16 inputs that a pass over 16 rows needs. Up to three matrices run at once, and their inputs
/// are 256 KiB apart. The widest, `ffn_down`, runs alone.
const PASS_INPUT_BYTES: usize = 3 * 256 * 1024;

/// Size of the drafter's FP16 inputs: the target layers of a chunk side by side, or those of one pass.
fn input_scratch_bytes(chunk: usize, n_taps: usize, d_model: usize) -> usize {
    (chunk * n_taps * d_model * 2).max(PASS_INPUT_BYTES)
}

fn load_drafter_linear(
    gguf: &GgufFile,
    name: &str,
    expected_k: usize,
    expected_n: usize,
    stream: &CudaStream,
) -> Result<DrafterLinear> {
    gguf.expect_dims(name, &[expected_k, expected_n])?;
    let (info, raw) = gguf.tensor_bytes(name)?;
    let repack = |qtype: i32| -> Result<GpuBuf> {
        ensure!(expected_n % 8 == 0 && expected_k % 256 == 0, "DFlash {name} K-quant dims not aligned");
        let raw_gpu = GpuBuf::from_bytes(raw, stream)?;
        let dst = GpuBuf::alloc(raw.len())?;
        rt_repack_kquant(stream, &raw_gpu, &dst, expected_n as i32, (expected_k / 256) as i32, qtype)?;
        stream.sync()?;
        drop(raw_gpu);
        Ok(dst)
    };
    Ok(match info.dtype {
        GgmlType::Q2K => DrafterLinear::Q2K {
            data: repack(2)?,
            k: expected_k,
            n: expected_n,
        },
        GgmlType::Q3K => DrafterLinear::Q3K {
            data: repack(3)?,
            k: expected_k,
            n: expected_n,
        },
        GgmlType::Q4K => DrafterLinear::Q4K {
            data: repack(4)?,
            k: expected_k,
            n: expected_n,
        },
        _ => {
            let f16_bits = gguf.read_f16_bits_vec(name)?;
            DrafterLinear::Fp16 {
                data: GpuBuf::from_u16(&f16_bits, stream)?,
                k: expected_k,
                n: expected_n,
            }
        }
    })
}

fn load_f32_gpu(gguf: &GgufFile, name: &str, stream: &CudaStream) -> Result<GpuBuf> {
    let v = gguf.read_f32_vec(name)?;
    GpuBuf::from_f32(&v, stream)
}

/// The drafter's dimensions. `read` and `check_tensors` compare them with what the kernels, the buffers and
/// the target model can take, before anything is allocated or divided by them.
struct DrafterShape {
    n_layers: usize,
    d_model: usize,
    d_ff: usize,
    n_q_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    conv_groups: usize,
    rank: usize,
    top_k: usize,
    swa_window: usize,
    rope_base: f32,
    eps: f32,
    mask_token_id: u32,
    target_layers: Vec<usize>,
}

impl DrafterShape {
    /// The shape of the drafter in `gguf`, after checking all of the file.
    fn of(gguf: &GgufFile, target: &ModelHparams) -> Result<Self> {
        let shape = Self::read(&gguf.kv, target)?;
        shape.check_tensors(&gguf.tensors, target.vocab_size)?;
        shape.check_data(gguf)?;
        Ok(shape)
    }

    fn read(kv: &HashMap<String, GgufValue>, target: &ModelHparams) -> Result<Self> {
        let size = |key: &str, fallback: usize| whole_number(kv, key, fallback);
        // The kernels are written for exactly these.
        let fixed = |key: &str, value: usize| -> Result<usize> {
            let got = size(key, value)?;
            ensure!(got == value, "unsupported DFlash drafter: {key} is {got}, expected {value}");
            Ok(got)
        };
        expect_architecture(kv, "dflash")?;
        ensure!(target.packed_head, "unsupported main model: to draft, its output.weight has to be Q6_K");
        fixed("dflash.conv_kernel_size", 2)?;
        fixed("dflash.attention.value_length", 128)?;
        ensure!(
            matches!(kv.get("dflash.attention.causal"), None | Some(GgufValue::Bool(false))),
            "unsupported DFlash drafter: its attention is causal"
        );
        let n_layers = size("dflash.block_count", 5)?;
        ensure!((1..=64).contains(&n_layers), "unsupported DFlash drafter: {n_layers} layers");
        ensure!(
            match kv.get("dflash.attention.sliding_window_pattern") {
                None => true,
                Some(GgufValue::BoolArray(windowed)) => windowed.len() == n_layers && windowed.iter().all(|&w| w),
                Some(_) => false,
            },
            "unsupported DFlash drafter: sliding_window_pattern must be true for each of {n_layers} layers"
        );
        let d_model = fixed("dflash.embedding_length", target.d_model)?;
        let conv_group_size = size("dflash.conv_group_size", 16)?;
        ensure!(
            conv_group_size > 0 && d_model % conv_group_size == 0,
            "unsupported DFlash drafter: conv_group_size {conv_group_size} does not divide width {d_model}"
        );
        let rank = size("dflash.selector_rank", 256)?;
        ensure!(
            (1..=SELECTOR_MAX_RANK).contains(&rank),
            "unsupported DFlash drafter: selector_rank {rank} is not in 1..={SELECTOR_MAX_RANK}"
        );
        let mask_token_id = size("tokenizer.ggml.mask_token_id", 201818)?;
        ensure!(
            mask_token_id < target.vocab_size,
            "unsupported DFlash drafter: mask token {mask_token_id} is outside the vocabulary of {}",
            target.vocab_size
        );
        let target_layers: Vec<usize> = match kv.get("dflash.target_layers") {
            None => vec![2, 14, 26, 38, 50],
            Some(GgufValue::I32Array(v)) => {
                v.iter().map(|&x| usize::try_from(x)).collect::<std::result::Result<_, _>>().ok()
                    .with_context(|| format!("DFlash target_layers {v:?} has a negative entry"))?
            }
            Some(other) => bail!("DFlash target_layers must be a list of whole numbers, not {other:?}"),
        };
        ensure!(
            !target_layers.is_empty()
                && target_layers.windows(2).all(|w| w[0] < w[1])
                && target_layers.iter().all(|&l| l < target.n_layers),
            "DFlash target_layers {target_layers:?} must be ascending layers of a model with {}",
            target.n_layers
        );
        Ok(Self {
            n_layers,
            d_model,
            d_ff: fixed("dflash.feed_forward_length", 19968)?,
            n_q_heads: fixed("dflash.attention.head_count", 32)?,
            n_kv_heads: fixed("dflash.attention.head_count_kv", 8)?,
            head_dim: fixed("dflash.attention.key_length", 128)?,
            block_size: fixed("dflash.block_size", 16)?,
            conv_groups: d_model / conv_group_size,
            rank,
            top_k: fixed("dflash.selector_top_k", 16)?,
            swa_window: fixed("dflash.attention.sliding_window", target.swa_window)?,
            rope_base: positive_number(kv, "dflash.rope.freq_base", 500_000.0)?,
            eps: positive_number(kv, "dflash.attention.layer_norm_rms_epsilon", 1e-5)?,
            mask_token_id: mask_token_id as u32,
            target_layers,
        })
    }

    /// Every tensor the drafter uses, with the shape it must have.
    fn tensors(&self) -> Vec<(String, Vec<usize>)> {
        let (d, q, kv) = (self.d_model, self.n_q_heads * self.head_dim, self.n_kv_heads * self.head_dim);
        let mut all = vec![
            ("fc.weight".to_string(), vec![self.target_layers.len() * d, d]),
            ("enc.output_norm.weight".to_string(), vec![d]),
            ("output_norm.weight".to_string(), vec![d]),
            ("selector_hidden.weight".to_string(), vec![d, self.rank]),
        ];
        for il in 0..self.n_layers {
            for (name, dims) in [
                ("attn_norm.weight", vec![d]),
                ("ffn_norm.weight", vec![d]),
                ("attn_q_norm.weight", vec![self.head_dim]),
                ("attn_k_norm.weight", vec![self.head_dim]),
                ("attn_conv_proj.weight", vec![d, 4 * self.conv_groups]),
                ("ffn_conv_proj.weight", vec![d, 4 * self.conv_groups]),
                ("attn_q.weight", vec![d, q]),
                ("attn_k.weight", vec![d, kv]),
                ("attn_v.weight", vec![d, kv]),
                ("attn_output.weight", vec![q, d]),
                ("ffn_gate.weight", vec![d, self.d_ff]),
                ("ffn_up.weight", vec![d, self.d_ff]),
                ("ffn_down.weight", vec![self.d_ff, d]),
            ] {
                all.push((format!("blk.{il}.{name}"), dims));
            }
        }
        all
    }

    fn check_tensors(&self, tensors: &HashMap<String, GgufTensorInfo>, vocab: usize) -> Result<()> {
        for (name, dims) in self.tensors() {
            expect_dims(tensors, &name, &dims)?;
        }
        // The kernel reads 2 sides x 2 taps of one value per channel, however the file folds them.
        for il in 0..self.n_layers {
            for name in ["attn_conv_base", "ffn_conv_base"].map(|n| format!("blk.{il}.{n}")) {
                let info = tensors.get(&name).with_context(|| format!("missing GGUF tensor {name}"))?;
                ensure!(
                    info.n_elements() == 4 * self.d_model,
                    "GGUF tensor {name} has shape {:?}, expected {} values",
                    info.dims,
                    4 * self.d_model
                );
            }
        }
        // The selector looks up any token, by row.
        for name in ["selector_predecessor.weight", "selector_successor.weight"] {
            let info = tensors.get(name).with_context(|| format!("missing GGUF tensor {name}"))?;
            ensure!(
                info.dims.len() == 2 && info.dims[0] as usize == self.rank && info.dims[1] as usize >= vocab,
                "GGUF tensor {name} has shape {:?}, expected {} values for each of {vocab} tokens",
                info.dims,
                self.rank
            );
        }
        Ok(())
    }

    /// Check the file behind these shapes: every tensor has a type that can be used, and is completely there.
    fn check_data(&self, gguf: &GgufFile) -> Result<()> {
        for (name, dims) in self.tensors() {
            let info = gguf.check_data(&name)?;
            // These stay packed on the GPU, in groups of 8 rows.
            let packed = matches!(info.dtype, GgmlType::Q2K | GgmlType::Q3K | GgmlType::Q4K);
            ensure!(
                dims.len() < 2 || !packed || dims[1] % 8 == 0,
                "GGUF tensor {name} has {} rows of type {:?}, which must be a multiple of 8",
                dims[1],
                info.dtype
            );
        }
        for il in 0..self.n_layers {
            gguf.check_data(&format!("blk.{il}.attn_conv_base"))?;
            gguf.check_data(&format!("blk.{il}.ffn_conv_base"))?;
        }
        gguf.check_data("selector_predecessor.weight")?;
        gguf.check_data("selector_successor.weight")?;
        Ok(())
    }
}

impl DFlash2Drafter {
    pub fn try_load(model_dir: &Path, ubatch: usize, target: &ModelHparams, stream: &CudaStream) -> Result<Option<Self>> {
        let Some(path) = find_optional_gguf(model_dir, "dflash")? else {
            return Ok(None);
        };
        let t0 = Instant::now();
        let stamp = FileStamp::of(&path)?;
        let gguf = GgufFile::open(&path)?;
        let shape = DrafterShape::of(&gguf, target).with_context(|| format!("cannot use the drafter {}", path.display()))?;
        let DrafterShape {
            n_layers, d_model, d_ff, n_q_heads, n_kv_heads, head_dim, block_size, conv_groups, rank, top_k,
            swa_window, rope_base, eps, mask_token_id, target_layers,
        } = shape;
        let inj_cap = ubatch.min(512);
        let ring_size = swa_window + inj_cap; // Always 2560 (inject_taps_slot sub-chunks >512 cleanly!)
        let n_taps = target_layers.len();

        let mut vram = 0usize;
        let fc = load_drafter_linear(&gguf, "fc.weight", n_taps * d_model, d_model, stream)?;
        let enc_norm = load_f32_gpu(&gguf, "enc.output_norm.weight", stream)?;
        let out_norm = load_f32_gpu(&gguf, "output_norm.weight", stream)?;
        let sel_h = load_drafter_linear(&gguf, "selector_hidden.weight", d_model, rank, stream)?;
        vram += fc.vram_bytes() + enc_norm.len_bytes() + out_norm.len_bytes() + sel_h.vram_bytes();

        let q_dim = n_q_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        let max_slots = DFLASH_RING_SLOTS;
        let ring_half_bytes = n_kv_heads * ring_size * head_dim * 2;
        let ring_pool_half_bytes = ring_half_bytes * max_slots;

        let mut layers = Vec::with_capacity(n_layers);
        for il in 0..n_layers {
            let attn_norm = load_f32_gpu(&gguf, &format!("blk.{il}.attn_norm.weight"), stream)?;
            let aconv_base = load_f32_gpu(&gguf, &format!("blk.{il}.attn_conv_base"), stream)?;
            let aconv_proj = load_drafter_linear(&gguf, &format!("blk.{il}.attn_conv_proj.weight"), d_model, 4 * conv_groups, stream)?;
            let wq = load_drafter_linear(&gguf, &format!("blk.{il}.attn_q.weight"), d_model, q_dim, stream)?;
            let wk = load_drafter_linear(&gguf, &format!("blk.{il}.attn_k.weight"), d_model, kv_dim, stream)?;
            let wv = load_drafter_linear(&gguf, &format!("blk.{il}.attn_v.weight"), d_model, kv_dim, stream)?;
            let wo = load_drafter_linear(&gguf, &format!("blk.{il}.attn_output.weight"), q_dim, d_model, stream)?;
            let q_norm = load_f32_gpu(&gguf, &format!("blk.{il}.attn_q_norm.weight"), stream)?;
            let k_norm = load_f32_gpu(&gguf, &format!("blk.{il}.attn_k_norm.weight"), stream)?;

            let ffn_norm = load_f32_gpu(&gguf, &format!("blk.{il}.ffn_norm.weight"), stream)?;
            let fconv_base = load_f32_gpu(&gguf, &format!("blk.{il}.ffn_conv_base"), stream)?;
            let fconv_proj = load_drafter_linear(&gguf, &format!("blk.{il}.ffn_conv_proj.weight"), d_model, 4 * conv_groups, stream)?;
            let ffn_gate = load_drafter_linear(&gguf, &format!("blk.{il}.ffn_gate.weight"), d_model, d_ff, stream)?;
            let ffn_up = load_drafter_linear(&gguf, &format!("blk.{il}.ffn_up.weight"), d_model, d_ff, stream)?;
            let ffn_down = load_drafter_linear(&gguf, &format!("blk.{il}.ffn_down.weight"), d_ff, d_model, stream)?;

            let k_ring = GpuBuf::alloc(ring_pool_half_bytes)?;
            let v_ring = GpuBuf::alloc(ring_pool_half_bytes)?;

            vram += attn_norm.len_bytes()
                + aconv_base.len_bytes()
                + aconv_proj.vram_bytes()
                + wq.vram_bytes()
                + wk.vram_bytes()
                + wv.vram_bytes()
                + wo.vram_bytes()
                + q_norm.len_bytes()
                + k_norm.len_bytes()
                + ffn_norm.len_bytes()
                + fconv_base.len_bytes()
                + fconv_proj.vram_bytes()
                + ffn_gate.vram_bytes()
                + ffn_up.vram_bytes()
                + ffn_down.vram_bytes()
                + k_ring.len_bytes()
                + v_ring.len_bytes();

            layers.push(DrafterLayer {
                attn_norm,
                aconv_base,
                aconv_proj,
                wq,
                wk,
                wv,
                wo,
                q_norm,
                k_norm,
                ffn_norm,
                fconv_base,
                fconv_proj,
                ffn_gate,
                ffn_up,
                ffn_down,
                k_ring,
                v_ring,
            });
        }

        // Pre-allocate scratch buffers (inject scratch capped at 512 tokens -> saves ~50 MiB at ubatch=1024!)
        let ws_taps = GpuBuf::alloc(ubatch * n_taps * d_model * 4)?;
        let ws_x16 = GpuBuf::alloc(input_scratch_bytes(inj_cap, n_taps, d_model))?;
        let ws_enc = GpuBuf::alloc(inj_cap * d_model * 4)?;
        let ws_inj_k = GpuBuf::alloc(inj_cap * kv_dim * 4)?;
        let ws_inj_v = GpuBuf::alloc(inj_cap * kv_dim * 4)?;

        let ws_cur = GpuBuf::alloc(block_size * d_model * 4)?;
        let ws_norm = GpuBuf::alloc(block_size * d_model * 4)?;
        let ws_conv = GpuBuf::alloc(block_size * d_model * 4)?;
        let ws_dyn = GpuBuf::alloc(block_size * 4 * conv_groups * 4)?;
        let ws_q = GpuBuf::alloc(block_size * q_dim * 4)?;
        let ws_k = GpuBuf::alloc(block_size * kv_dim * 4)?;
        let ws_v = GpuBuf::alloc(block_size * kv_dim * 4)?;
        let ws_attn_o = GpuBuf::alloc(block_size * q_dim * 4)?;
        let ws_branch = GpuBuf::alloc(block_size * d_model * 4)?;
        let ws_ffn_g = GpuBuf::alloc(block_size * d_ff * 4)?;
        let ws_ffn_u = GpuBuf::alloc(block_size * d_ff * 4)?;
        let ws_offer_hid = GpuBuf::alloc((block_size - 1) * d_model * 4)?;
        let ws_gate = GpuBuf::alloc((block_size - 1) * rank * 4)?;
        let ws_top_ids = GpuBuf::alloc((block_size - 1) * top_k * 4)?;
        let ws_top_vals = GpuBuf::alloc((block_size - 1) * top_k * 4)?;
        let ws_top_tmp = GpuBuf::alloc((block_size - 1) * 16 * top_k * 8)?;
        let d_base_pos = GpuBuf::alloc(4)?;
        let d_min_pos = GpuBuf::alloc(4)?;
        let d_inj_pos = GpuBuf::alloc(4)?;
        let d_batch_row_pos = GpuBuf::alloc(16 * 4)?;
        let d_batch_row_df_slots = GpuBuf::alloc(16 * 4)?;
        let d_batch_seq_df_slots = GpuBuf::alloc(MAX_DFLASH_SLOTS * 4)?;
        let d_batch_seq_base_pos = GpuBuf::alloc(MAX_DFLASH_SLOTS * 4)?;
        let d_batch_seq_min_pos = GpuBuf::alloc(MAX_DFLASH_SLOTS * 4)?;
        d_min_pos.zero(stream)?;
        d_batch_seq_min_pos.zero(stream)?;
        let ws_taps_stage = GpuBuf::alloc(block_size * n_taps * d_model * 4)?;

        vram += ws_taps.len_bytes() + ws_x16.len_bytes() + ws_enc.len_bytes() + ws_taps_stage.len_bytes();
        stream.sync()?;

        let (sp_dt, sp_off, sp_rb, sp_rows, sp_cols) = gguf.tensor_data_span("selector_predecessor.weight")?;
        let (ss_dt, ss_off, ss_rb, ss_rows, ss_cols) = gguf.tensor_data_span("selector_successor.weight")?;
        debug_assert!(sp_cols == rank && ss_cols == rank, "checked above");

        eprintln!(
            "[glimmer-runtime] Loaded DFlash 2 drafter ({n_layers}L, block={block_size}, slots={max_slots}, taps={target_layers:?}, mask={mask_token_id}) in {:.2}s | VRAM={:.2} GiB (selector 197 MiB in host RAM)",
            t0.elapsed().as_secs_f64(),
            vram as f64 / (1024.0 * 1024.0 * 1024.0)
        );

        Ok(Some(Self {
            stamp,
            gguf,
            n_layers,
            d_model,
            d_ff,
            n_q_heads,
            n_kv_heads,
            head_dim,
            block_size,
            conv_groups,
            rank,
            top_k,
            swa_window,
            ring_size,
            max_slots,
            calls: 0,
            rope_base,
            eps,
            mask_token_id,
            target_layers,
            fc,
            enc_norm,
            out_norm,
            sel_h,
            layers,
            ws_taps,
            ws_x16,
            ws_enc,
            ws_inj_k,
            ws_inj_v,
            ws_cur,
            ws_norm,
            ws_conv,
            ws_dyn,
            ws_q,
            ws_k,
            ws_v,
            ws_attn_o,
            ws_branch,
            ws_ffn_g,
            ws_ffn_u,
            ws_offer_hid,
            ws_gate,
            ws_top_ids,
            ws_top_vals,
            ws_top_tmp,
            d_base_pos,
            d_min_pos,
            d_inj_pos,
            d_batch_row_pos,
            d_batch_row_df_slots,
            d_batch_seq_df_slots,
            d_batch_seq_base_pos,
            d_batch_seq_min_pos,
            slot_valid_start: [0usize; DFLASH_RING_SLOTS],
            ws_taps_stage,
            draft_graphs: HashMap::new(),
            inject_graphs: HashMap::new(),
            inject_slice_graphs: HashMap::new(),
            draft_batched_graphs: HashMap::new(),
            inject_batched_graph: None,
            aux_streams: [CudaStream::new()?, CudaStream::new()?],
            ev_fork: CudaEvent::new()?,
            ev_j1: CudaEvent::new()?,
            ev_j2: CudaEvent::new()?,
            host_emb: PinnedHostBuf::alloc(block_size * d_model * 4)?,
            ev_emb: CudaEvent::new()?,
            cached_mask_emb: Vec::new(),
            sel_pred_span: (sp_dt, sp_off, sp_rb, sp_rows),
            sel_succ_span: (ss_dt, ss_off, ss_rb, ss_rows),
            host_prev: vec![0.0f32; rank],
            host_next: vec![0.0f32; rank],
            host_gate: vec![0.0f32; (block_size - 1) * rank],
            host_ids: vec![0u32; (block_size - 1) * top_k],
            host_vals: vec![0.0f32; (block_size - 1) * top_k],
            total_vram_bytes: vram,
        }))
    }

    /// Direct zero-HashMap mmap lookup of `selector_predecessor[prev] * g_row` into `host_prev`.
    #[inline]
    fn load_gated_pred(&mut self, prev: u32, g_row: &[f32]) -> Result<()> {
        let (dt, base, rb, rows) = self.sel_pred_span;
        let idx = prev as usize;
        ensure!(idx < rows, "selector_predecessor idx {idx} >= {rows}");
        let raw = &self.gguf.mmap_bytes()[base + idx * rb..base + (idx + 1) * rb];
        match dt {
            GgmlType::Bf16 => {
                for (r, chunk) in raw.chunks_exact(2).enumerate() {
                    let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                    self.host_prev[r] = f32::from_bits((bits as u32) << 16) * g_row[r];
                }
            }
            GgmlType::F16 => {
                for (r, chunk) in raw.chunks_exact(2).enumerate() {
                    let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                    self.host_prev[r] = f16_bits_to_f32(bits) * g_row[r];
                }
            }
            GgmlType::F32 => {
                for (r, chunk) in raw.chunks_exact(4).enumerate() {
                    self.host_prev[r] = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) * g_row[r];
                }
            }
            _ => {
                dequantize_slice(dt, raw, &mut self.host_prev)?;
                for r in 0..self.rank {
                    self.host_prev[r] *= g_row[r];
                }
            }
        }
        Ok(())
    }

    /// Direct zero-HashMap zero-write dot product `dot(host_prev, selector_successor[cand])`.
    #[inline]
    fn dot_succ(&mut self, cand: u32) -> Result<f32> {
        let (dt, base, rb, rows) = self.sel_succ_span;
        let idx = cand as usize;
        ensure!(idx < rows, "selector_successor idx {idx} >= {rows}");
        let raw = &self.gguf.mmap_bytes()[base + idx * rb..base + (idx + 1) * rb];
        let mut dot = 0.0f32;
        match dt {
            GgmlType::Bf16 => {
                for (r, chunk) in raw.chunks_exact(2).enumerate() {
                    let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                    dot += self.host_prev[r] * f32::from_bits((bits as u32) << 16);
                }
            }
            GgmlType::F16 => {
                for (r, chunk) in raw.chunks_exact(2).enumerate() {
                    let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                    dot += self.host_prev[r] * f16_bits_to_f32(bits);
                }
            }
            GgmlType::F32 => {
                for (r, chunk) in raw.chunks_exact(4).enumerate() {
                    dot += self.host_prev[r] * f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                }
            }
            _ => {
                dequantize_slice(dt, raw, &mut self.host_next)?;
                for r in 0..self.rank {
                    dot += self.host_prev[r] * self.host_next[r];
                }
            }
        }
        Ok(dot)
    }

    /// Upload the drafter's input: `row_toks[r]` where it is a token, and the MASK embedding elsewhere.
    fn upload_rows(&mut self, weights: &ModelWeights, row_toks: &[Option<u32>], stream: &CudaStream) -> Result<()> {
        self.ensure_mask_emb(weights)?;
        self.ev_emb.sync()?;
        let rows = self.host_emb.as_f32_mut_slice().chunks_exact_mut(self.d_model);
        for (row, tok) in rows.zip(row_toks) {
            match tok {
                Some(t) => weights.embed_token_cpu(*t, row)?,
                None => row.copy_from_slice(&self.cached_mask_emb),
            }
        }
        self.ws_cur.copy_from_pinned_at(0, &self.host_emb, row_toks.len() * self.d_model * 4, stream)?;
        self.ev_emb.record(stream)
    }

    #[inline]
    fn ensure_mask_emb(&mut self, weights: &ModelWeights) -> Result<()> {
        if self.cached_mask_emb.len() != self.d_model {
            self.cached_mask_emb.resize(self.d_model, 0.0);
            weights.embed_token_cpu(self.mask_token_id, &mut self.cached_mask_emb)?;
        }
        Ok(())
    }

    #[inline]
    pub fn tap_index(&self, target_layer: usize) -> Option<usize> {
        self.target_layers.iter().position(|&l| l == target_layer)
    }

    pub fn compact_taps(&self, stream: &CudaStream, d_path: &GpuBuf, n_commit: usize) -> Result<()> {
        if n_commit <= 1 {
            return Ok(());
        }
        let tap_dim = (self.target_layers.len() * self.d_model) as i32;
        rt_dflash_compact_taps(stream, &self.ws_taps, d_path, n_commit as i32, tap_dim)
    }

    pub fn record_tap(&self, stream: &CudaStream, x_res: &GpuBuf, m: usize, tap_idx: usize) -> Result<()> {
        rt_dflash_copy_tap(
            stream,
            x_res,
            &self.ws_taps,
            m as i32,
            self.d_model as i32,
            self.target_layers.len() as i32,
            tap_idx as i32,
        )
    }

    #[inline]
    fn ring_slot_half_bytes(&self) -> usize {
        self.n_kv_heads * self.ring_size * self.head_dim * 2
    }

    /// Clear a drafter ring slot (zeroing its K/V rings for defense-in-depth isolation) and set
    /// its earliest valid tap position so drafter attention never reads stale K/V from prior jobs.
    pub fn reset_slot(&mut self, df_slot: usize, valid_start: usize, stream: &CudaStream) -> Result<()> {
        ensure!(df_slot < self.max_slots, "df_slot {df_slot} >= {}", self.max_slots);
        let half = self.ring_slot_half_bytes();
        let slot_off = df_slot * half;
        for layer in &self.layers {
            layer.k_ring.zero_range(slot_off, half, stream)?;
            layer.v_ring.zero_range(slot_off, half, stream)?;
        }
        self.slot_valid_start[df_slot] = valid_start;
        Ok(())
    }

    #[inline]
    pub fn set_slot_valid_start(&mut self, df_slot: usize, valid_start: usize) {
        if df_slot < self.max_slots {
            self.slot_valid_start[df_slot] = valid_start;
        }
    }

    #[inline]
    pub fn slot_valid_start(&self, df_slot: usize) -> usize {
        if df_slot < self.max_slots {
            self.slot_valid_start[df_slot]
        } else {
            usize::MAX
        }
    }

    /// Top-16 drafter candidate vocab IDs at draft depth `depth` (`0..15`) from the last solo draft step
    /// (used by zero-overhead env-gated `GLIMMER_LOG_TOP16_COVERAGE=1` diagnostic!).
    #[inline]
    pub fn last_solo_top16(&self, depth: usize) -> &[u32] {
        let start = depth * self.top_k;
        let end = (start + self.top_k).min(self.host_ids.len());
        if start < end {
            &self.host_ids[start..end]
        } else {
            &[]
        }
    }

    fn record_inject_taps(
        &self,
        df_slot: usize,
        taps_src: &GpuBuf,
        stream: &CudaStream,
        cublas: &CublasHandle,
        start_pos: usize,
        use_dpos: bool,
        seq_len: usize,
        ws_w16: &GpuBuf,
    ) -> Result<()> {
        let m = seq_len as i32;
        let dp = if use_dpos { Some(&self.d_inj_pos) } else { None };
        let slot_off = df_slot * self.ring_slot_half_bytes();
        self.fc.run(stream, cublas, taps_src, &self.ws_enc, ws_w16, &self.ws_x16, m)?;
        rt_rmsnorm(
            stream,
            &self.ws_enc,
            Some(&self.enc_norm),
            &self.ws_enc,
            m,
            self.d_model as i32,
            self.eps,
        )?;
        for layer in &self.layers {
            if seq_len <= 16 && layer.wv.is_kquant() {
                self.ev_fork.record(stream)?;
                self.aux_streams[0].wait_event(&self.ev_fork)?;
                layer.wk.run_xoff(stream, cublas, &self.ws_enc, &self.ws_inj_k, ws_w16, &self.ws_x16, 0, m)?;
                layer.wv.run_xoff(&self.aux_streams[0], cublas, &self.ws_enc, &self.ws_inj_v, ws_w16, &self.ws_x16, 256 * 1024, m)?;
                self.ev_j1.record(&self.aux_streams[0])?;
                stream.wait_event(&self.ev_j1)?;
            } else {
                layer.wk.run(stream, cublas, &self.ws_enc, &self.ws_inj_k, ws_w16, &self.ws_x16, m)?;
                layer.wv.run(stream, cublas, &self.ws_enc, &self.ws_inj_v, ws_w16, &self.ws_x16, m)?;
            }
            rt_dflash_qk_norm_rope_neox(
                stream,
                None,
                &self.ws_inj_k,
                None,
                &layer.k_norm,
                0,
                self.n_kv_heads as i32,
                start_pos as i32,
                dp,
                m,
                self.rope_base,
                self.eps,
            )?;
            rt_dflash_ring_append_slot(
                stream,
                &self.ws_inj_k,
                &self.ws_inj_v,
                &layer.k_ring,
                &layer.v_ring,
                slot_off,
                start_pos as i32,
                dp,
                m,
                self.ring_size as i32,
            )?;
        }
        Ok(())
    }

    /// Fuse tapped residual streams `[seq_len, 33280]` and inject into drafter slot `df_slot`!
    pub fn inject_taps_slot(
        &mut self,
        df_slot: usize,
        stream: &CudaStream,
        cublas: &CublasHandle,
        start_pos: usize,
        seq_len: usize,
        ws_w16: &GpuBuf,
        use_cuda_graphs: bool,
    ) -> Result<()> {
        if seq_len == 0 {
            return Ok(());
        }
        ensure!(df_slot < self.max_slots, "df_slot {df_slot} >= {}", self.max_slots);
        if use_cuda_graphs && seq_len <= self.block_size {
            let pos_i32 = start_pos as i32;
            self.d_inj_pos.copy_from_host(&pos_i32.to_le_bytes(), stream)?;
            let key = (df_slot, seq_len);
            if !self.inject_graphs.contains_key(&key) {
                stream.sync()?;
                let exec = CudaGraphExec::capture(stream, || {
                    self.record_inject_taps(df_slot, &self.ws_taps, stream, cublas, 0, true, seq_len, ws_w16)
                })?;
                self.inject_graphs.insert(key, exec);
            }
            return self.inject_graphs.get(&key).unwrap().launch(stream);
        }
        if seq_len > 512 {
            let row_bytes = self.target_layers.len() * self.d_model * 4;
            let mut off = 0usize;
            while off < seq_len {
                let sub = (seq_len - off).min(512);
                if off > 0 {
                    unsafe {
                        glimmer_cuda::runtime::rt_memcpy_d2d_offset(
                            &self.ws_taps,
                            0,
                            &self.ws_taps,
                            off * row_bytes,
                            sub * row_bytes,
                            stream,
                        )?;
                    }
                }
                self.record_inject_taps(df_slot, &self.ws_taps, stream, cublas, start_pos + off, false, sub, ws_w16)?;
                off += sub;
            }
            return Ok(());
        }
        self.record_inject_taps(df_slot, &self.ws_taps, stream, cublas, start_pos, false, seq_len, ws_w16)
    }

    /// Inject a slice `[tap_row_offset .. tap_row_offset + seq_len]` from `ws_taps` into drafter slot `df_slot`
    /// (used for `B = 2..8` Batched Speculative Decoding where all `B` sequences share one verify pass!).
    #[allow(clippy::too_many_arguments)]
    pub fn inject_taps_slice_slot(
        &mut self,
        df_slot: usize,
        tap_row_offset: usize,
        stream: &CudaStream,
        cublas: &CublasHandle,
        start_pos: usize,
        seq_len: usize,
        ws_w16: &GpuBuf,
        use_cuda_graphs: bool,
    ) -> Result<()> {
        if seq_len == 0 {
            return Ok(());
        }
        ensure!(df_slot < self.max_slots && seq_len <= self.block_size);
        let row_bytes = self.target_layers.len() * self.d_model * 4;
        self.ws_taps_stage.copy_from_device_offset(
            &self.ws_taps,
            tap_row_offset * row_bytes,
            seq_len * row_bytes,
            stream,
        )?;
        if use_cuda_graphs {
            let pos_i32 = start_pos as i32;
            self.d_inj_pos.copy_from_host(&pos_i32.to_le_bytes(), stream)?;
            let key = (df_slot, seq_len);
            if !self.inject_slice_graphs.contains_key(&key) {
                stream.sync()?;
                let exec = CudaGraphExec::capture(stream, || {
                    self.record_inject_taps(df_slot, &self.ws_taps_stage, stream, cublas, 0, true, seq_len, ws_w16)
                })?;
                self.inject_slice_graphs.insert(key, exec);
            }
            return self.inject_slice_graphs.get(&key).unwrap().launch(stream);
        }
        self.record_inject_taps(df_slot, &self.ws_taps_stage, stream, cublas, start_pos, false, seq_len, ws_w16)
    }

    /// Record the full 5-layer drafter + lm_head + top-16 + selector gate pass onto `stream` for `df_slot`.
    #[allow(clippy::too_many_arguments)]
    fn record_draft_gpu(
        &self,
        df_slot: usize,
        stream: &CudaStream,
        cublas: &CublasHandle,
        weights: &ModelWeights,
        base_pos: usize,
        use_dpos: bool,
        offer: usize,
        ws_w16: &GpuBuf,
        ws_logits_m16: &GpuBuf,
        part_o: &GpuBuf,
        part_m: &GpuBuf,
        part_l: &GpuBuf,
    ) -> Result<()> {
        let b = self.block_size;
        let b_i32 = b as i32;
        let d_model = self.d_model;
        let d_i32 = d_model as i32;
        let g_i32 = self.conv_groups as i32;
        let d_pos_opt = if use_dpos { Some(&self.d_base_pos) } else { None };
        let slot_off = df_slot * self.ring_slot_half_bytes();

        for layer in &self.layers {
            rt_rmsnorm(stream, &self.ws_cur, Some(&layer.attn_norm), &self.ws_norm, b_i32, d_i32, self.eps)?;
            layer.aconv_proj.run(stream, cublas, &self.ws_norm, &self.ws_dyn, ws_w16, &self.ws_x16, b_i32)?;
            rt_dflash_conv(stream, &self.ws_norm, &self.ws_dyn, &layer.aconv_base, &self.ws_conv, b_i32, d_i32, g_i32, 0)?;

            // Multi-stream CUDA Graph fork-join: wq || wk || wv (3 streams, disjoint 256 KiB slices of ws_x16!)
            let fk = layer.wk.is_kquant();
            let fv = layer.wv.is_kquant();
            if fk || fv {
                self.ev_fork.record(stream)?;
                if fk {
                    self.aux_streams[0].wait_event(&self.ev_fork)?;
                    layer.wk.run_xoff(&self.aux_streams[0], cublas, &self.ws_conv, &self.ws_k, ws_w16, &self.ws_x16, 256 * 1024, b_i32)?;
                }
                if fv {
                    self.aux_streams[1].wait_event(&self.ev_fork)?;
                    layer.wv.run_xoff(&self.aux_streams[1], cublas, &self.ws_conv, &self.ws_v, ws_w16, &self.ws_x16, 512 * 1024, b_i32)?;
                }
            }
            layer.wq.run_xoff(stream, cublas, &self.ws_conv, &self.ws_q, ws_w16, &self.ws_x16, 0, b_i32)?;
            if !fk {
                layer.wk.run(stream, cublas, &self.ws_conv, &self.ws_k, ws_w16, &self.ws_x16, b_i32)?;
            }
            if !fv {
                layer.wv.run(stream, cublas, &self.ws_conv, &self.ws_v, ws_w16, &self.ws_x16, b_i32)?;
            }
            if fk {
                self.ev_j1.record(&self.aux_streams[0])?;
                stream.wait_event(&self.ev_j1)?;
            }
            if fv {
                self.ev_j2.record(&self.aux_streams[1])?;
                stream.wait_event(&self.ev_j2)?;
            }

            rt_dflash_qk_norm_rope_neox(
                stream,
                Some(&self.ws_q),
                &self.ws_k,
                Some(&layer.q_norm),
                &layer.k_norm,
                self.n_q_heads as i32,
                self.n_kv_heads as i32,
                base_pos as i32,
                d_pos_opt,
                b_i32,
                self.rope_base,
                self.eps,
            )?;

            rt_dflash_attn_noncausal_slot(
                stream,
                &self.ws_q,
                &self.ws_k,
                &self.ws_v,
                &layer.k_ring,
                &layer.v_ring,
                slot_off,
                part_o,
                part_m,
                part_l,
                &self.ws_attn_o,
                base_pos as i32,
                d_pos_opt,
                Some(&self.d_min_pos),
                b_i32,
                self.ring_size as i32,
                self.swa_window as i32,
            )?;

            layer.wo.run(stream, cublas, &self.ws_attn_o, &self.ws_branch, ws_w16, &self.ws_x16, b_i32)?;
            rt_dflash_conv(stream, &self.ws_branch, &self.ws_dyn, &layer.aconv_base, &self.ws_conv, b_i32, d_i32, g_i32, 1)?;
            rt_add_f32(stream, &self.ws_conv, &self.ws_cur, &self.ws_cur, b * d_model)?;

            // FFN (2-stream fork-join: ffn_gate || ffn_up!)
            rt_rmsnorm(stream, &self.ws_cur, Some(&layer.ffn_norm), &self.ws_norm, b_i32, d_i32, self.eps)?;
            layer.fconv_proj.run(stream, cublas, &self.ws_norm, &self.ws_dyn, ws_w16, &self.ws_x16, b_i32)?;
            rt_dflash_conv(stream, &self.ws_norm, &self.ws_dyn, &layer.fconv_base, &self.ws_conv, b_i32, d_i32, g_i32, 0)?;

            if layer.ffn_up.is_kquant() {
                self.ev_fork.record(stream)?;
                self.aux_streams[0].wait_event(&self.ev_fork)?;
                layer.ffn_gate.run_xoff(stream, cublas, &self.ws_conv, &self.ws_ffn_g, ws_w16, &self.ws_x16, 0, b_i32)?;
                layer.ffn_up.run_xoff(&self.aux_streams[0], cublas, &self.ws_conv, &self.ws_ffn_u, ws_w16, &self.ws_x16, 256 * 1024, b_i32)?;
                self.ev_j1.record(&self.aux_streams[0])?;
                stream.wait_event(&self.ev_j1)?;
            } else {
                layer.ffn_gate.run(stream, cublas, &self.ws_conv, &self.ws_ffn_g, ws_w16, &self.ws_x16, b_i32)?;
                layer.ffn_up.run(stream, cublas, &self.ws_conv, &self.ws_ffn_u, ws_w16, &self.ws_x16, b_i32)?;
            }
            rt_swiglu(stream, &self.ws_ffn_g, &self.ws_ffn_u, &self.ws_ffn_g, b * self.d_ff)?;
            layer.ffn_down.run(stream, cublas, &self.ws_ffn_g, &self.ws_branch, ws_w16, &self.ws_x16, b_i32)?;
            rt_dflash_conv(stream, &self.ws_branch, &self.ws_dyn, &layer.fconv_base, &self.ws_conv, b_i32, d_i32, g_i32, 1)?;
            rt_add_f32(stream, &self.ws_conv, &self.ws_cur, &self.ws_cur, b * d_model)?;
        }

        rt_rmsnorm(stream, &self.ws_cur, Some(&self.out_norm), &self.ws_cur, b_i32, d_i32, self.eps)?;
        let row_bytes = d_model * 4;
        self.ws_offer_hid.copy_from_device_offset(&self.ws_cur, row_bytes, offer * row_bytes, stream)?;

        // 2-stream overlap: sel_h on aux_streams[0] completely hidden behind Q6_K lm_head + top16!
        let fork_sel = self.sel_h.is_kquant();
        if fork_sel {
            self.ev_fork.record(stream)?;
            self.aux_streams[0].wait_event(&self.ev_fork)?;
            self.sel_h.run_xoff(&self.aux_streams[0], cublas, &self.ws_offer_hid, &self.ws_gate, ws_w16, &self.ws_x16, 256 * 1024, offer as i32)?;
        }

        let draft_vocab = weights.draft_vocab_size() as i32;
        let full_vocab = weights.hparams.vocab_size as i32;
        match &weights.output_head {
            crate::weights::LinearWeight::Q6K { data, k, .. } => {
                rt_q6k_gemm_m16_sub(
                    stream,
                    &self.ws_offer_hid,
                    data,
                    ws_logits_m16,
                    &self.ws_x16,
                    offer as i32,
                    *k as i32,
                    draft_vocab,
                    full_vocab,
                )?;
            }
            _ => bail!("DFlash 2 expects Q6_K output.weight"),
        }
        rt_batch_top16(
            stream,
            ws_logits_m16,
            offer as i32,
            draft_vocab,
            &self.ws_top_ids,
            &self.ws_top_vals,
            &self.ws_top_tmp,
        )?;
        if fork_sel {
            self.ev_j1.record(&self.aux_streams[0])?;
            stream.wait_event(&self.ev_j1)?;
        } else {
            self.sel_h.run(stream, cublas, &self.ws_offer_hid, &self.ws_gate, ws_w16, &self.ws_x16, offer as i32)?;
        }
        Ok(())
    }

    /// Backwards-compatible slot-0 draft_block.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_block(
        &mut self,
        stream: &CudaStream,
        cublas: &CublasHandle,
        weights: &ModelWeights,
        last_tok: u32,
        base_pos: usize,
        max_offer: usize,
        ws_w16: &GpuBuf,
        ws_logits_m16: &GpuBuf,
        part_o: &GpuBuf,
        part_m: &GpuBuf,
        part_l: &GpuBuf,
        min_p: f32,
        use_cuda_graphs: bool,
        temperature: f32,
        top_p: f32,
        rng_state: &mut u64,
    ) -> Result<Vec<DraftProposal>> {
        self.draft_block_slot(
            0, stream, cublas, weights, last_tok, base_pos, max_offer, ws_w16, ws_logits_m16,
            part_o, part_m, part_l, min_p, use_cuda_graphs, temperature, top_p, rng_state,
        )
    }

    /// Run one full DFlash 2 block on drafter slot `df_slot` with CUDA Graph support for
    /// `offer ∈ {3, 4, 7, 15}` (enabling fast `B = 1..4` Batched Speculative Decoding!).
    #[allow(clippy::too_many_arguments)]
    pub fn draft_block_slot(
        &mut self,
        df_slot: usize,
        stream: &CudaStream,
        cublas: &CublasHandle,
        weights: &ModelWeights,
        last_tok: u32,
        base_pos: usize,
        max_offer: usize,
        ws_w16: &GpuBuf,
        ws_logits_m16: &GpuBuf,
        part_o: &GpuBuf,
        part_m: &GpuBuf,
        part_l: &GpuBuf,
        min_p: f32,
        use_cuda_graphs: bool,
        temperature: f32,
        top_p: f32,
        rng_state: &mut u64,
    ) -> Result<Vec<DraftProposal>> {
        let offer = max_offer.min(self.block_size - 1);
        if offer == 0 {
            return Ok(Vec::new());
        }
        self.calls += 1;
        ensure!(df_slot < self.max_slots, "df_slot {df_slot} >= {}", self.max_slots);
        let b = self.block_size;

        // 1. Embed [last_tok, MASK x 15] using cached MASK embedding (zero per-step Q6_K mask dequant!)
        let mut row_toks = vec![None; b];
        row_toks[0] = Some(last_tok);
        self.upload_rows(weights, &row_toks, stream)?;

        // 2. Run 5-layer drafter + lm_head + top-16 + selector gate (CUDA Graph for common B=1..4 offers!)
        let min_pos_i32 = self.slot_valid_start[df_slot] as i32;
        self.d_min_pos.copy_from_host(&min_pos_i32.to_le_bytes(), stream)?;
        if use_cuda_graphs && matches!(offer, 3 | 4 | 7 | 15) {
            let pos_i32 = base_pos as i32;
            self.d_base_pos.copy_from_host(&pos_i32.to_le_bytes(), stream)?;
            let key = (df_slot, offer);
            if !self.draft_graphs.contains_key(&key) {
                stream.sync()?;
                let exec = CudaGraphExec::capture(stream, || {
                    self.record_draft_gpu(
                        df_slot, stream, cublas, weights, 0, true, offer, ws_w16, ws_logits_m16,
                        part_o, part_m, part_l,
                    )
                })?;
                self.draft_graphs.insert(key, exec);
            }
            self.draft_graphs.get(&key).unwrap().launch(stream)?;
        } else {
            self.record_draft_gpu(
                df_slot, stream, cublas, weights, base_pos, false, offer, ws_w16, ws_logits_m16,
                part_o, part_m, part_l,
            )?;
        }

        // Copy tiny selector inputs (top-16 IDs/vals + gate [offer, 256] = ~17 KB total!) to CPU
        let ids_bytes = unsafe {
            std::slice::from_raw_parts_mut(self.host_ids.as_mut_ptr() as *mut u8, offer * self.top_k * 4)
        };
        self.ws_top_ids.copy_to_host(ids_bytes, stream)?;
        self.ws_top_vals.copy_to_f32(&mut self.host_vals[..offer * self.top_k], stream)?;
        self.ws_gate.copy_to_f32(&mut self.host_gate[..offer * self.rank], stream)?;
        stream.sync()?;
        if weights.is_output_permuted() {
            for id in &mut self.host_ids[..offer * self.top_k] {
                *id = weights.perm_to_vocab(*id);
            }
        }

        // 4. Exact DFlash 2 bilinear selector on CPU (<0.05 ms reading BF16 host-RAM tables!)
        let mut out = Vec::with_capacity(offer);
        let mut prev = last_tok;
        let mut all_prob = 1.0f32;
        let mut scores = [0.0f32; 16];
        let inv_t = if temperature > 0.0 { 1.0 / temperature.max(1e-5) } else { 1.0 };

        for i in 0..offer {
            let mut g_row = [0.0f32; SELECTOR_MAX_RANK];
            g_row[..self.rank].copy_from_slice(&self.host_gate[i * self.rank..(i + 1) * self.rank]);
            self.load_gated_pred(prev, &g_row[..self.rank])
                .context("selector_predecessor lookup failed")?;

            let mut best = 0usize;
            let mut cand_ids = [0u32; 16];
            for j in 0..self.top_k {
                let cand = self.host_ids[i * self.top_k + j];
                cand_ids[j] = cand;
                let dot = self.dot_succ(cand).context("selector_successor lookup failed")?;
                scores[j] = self.host_vals[i * self.top_k + j] + dot;
                if scores[j] > scores[best] {
                    best = j;
                }
            }

            let mut q_probs = [0.0f32; 16];
            let chosen_idx = if temperature <= 0.0 {
                if min_p > 0.0 {
                    let mut sum_exp = 0.0f32;
                    for j in 0..self.top_k {
                        sum_exp += (scores[j] - scores[best]).exp();
                    }
                    all_prob /= sum_exp;
                    if all_prob < min_p {
                        break;
                    }
                }
                q_probs[best] = 1.0;
                best
            } else {
                let max_s = scores[best];
                let mut sum_exp = 0.0f32;
                for j in 0..self.top_k {
                    let e = ((scores[j] - max_s) * inv_t).exp();
                    q_probs[j] = e;
                    sum_exp += e;
                }
                let inv_sum = 1.0 / sum_exp.max(1e-30);
                for j in 0..self.top_k {
                    q_probs[j] *= inv_sum;
                }
                // Match target top_p nucleus filtering on q_probs (tighter q ~= p_target, still 100% lossless!)
                if top_p > 0.0 && top_p < 1.0 {
                    let mut order: [usize; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
                    order[..self.top_k].sort_unstable_by(|&a, &b| q_probs[b].total_cmp(&q_probs[a]));
                    let mut cum = 0.0f32;
                    let mut keep = self.top_k;
                    for (rank_i, &idx) in order[..self.top_k].iter().enumerate() {
                        cum += q_probs[idx];
                        if cum >= top_p {
                            keep = rank_i + 1;
                            break;
                        }
                    }
                    for &idx in &order[keep..self.top_k] {
                        q_probs[idx] = 0.0;
                    }
                    let renorm: f32 = q_probs[..self.top_k].iter().sum();
                    if renorm > 0.0 {
                        let inv_r = 1.0 / renorm;
                        for j in 0..self.top_k {
                            q_probs[j] *= inv_r;
                        }
                    }
                }
                let Some(pick) = sample_proposal(&q_probs[..self.top_k], &mut all_prob, min_p, rng_state)
                    else { break };
                pick
            };

            let chosen = cand_ids[chosen_idx];
            out.push(DraftProposal {
                token: chosen,
                cand_ids,
                q_probs,
            });
            prev = chosen;
        }
        Ok(out)
    }

    /// Build a topologically-ordered DFlash 2 DDTree (`<= max_nodes`, `<= 16`) from already-fetched
    /// `host_ids / host_vals / host_gate` starting at `offer_offset`, using the exact bilinear
    /// predecessor/successor selector conditioned on each node's parent token!
    #[allow(clippy::too_many_arguments)]
    fn build_draft_tree(
        &mut self,
        root_tok: u32,
        offer_offset: usize,
        max_depth: usize,
        max_nodes: usize,
        max_branch: usize,
        min_p: f32,
        temperature: f32,
        logit_scale: f32,
        race: Option<Race>,
    ) -> Result<DraftTree> {
        let cap_nodes = max_nodes.clamp(1, 16);
        let branch_cap = max_branch.clamp(1, self.top_k);
        let mut nodes = Vec::with_capacity(cap_nodes);
        nodes.push(DraftTreeNode {
            token: root_tok,
            parent: -1,
            depth: 0,
            anc_mask: 1u32,
            children: Vec::new(),
            score: 1.0,
        });

        let tree_inv_t = tree_sharpness(temperature, logit_scale);

        if cap_nodes > 1 && max_depth > 0 {
            // (cum_prob, parent_idx, cand_token)
            let mut frontier: Vec<(f32, usize, u32)> = Vec::with_capacity(64);
            let mut g_row = [0.0f32; SELECTOR_MAX_RANK];
            let mut scores = [0.0f32; 16];
            let mut probs = [0.0f32; 16];
            let mut cand_ids = [0u32; 16];

            let mut expand = |this: &mut Self,
                              parent_idx: usize,
                              parent_tok: u32,
                              parent_score: f32,
                              depth: usize,
                              frontier: &mut Vec<(f32, usize, u32)>|
             -> Result<()> {
                let slot = offer_offset + depth;
                g_row[..this.rank].copy_from_slice(&this.host_gate[slot * this.rank..(slot + 1) * this.rank]);
                this.load_gated_pred(parent_tok, &g_row[..this.rank])
                    .context("DDTree selector_predecessor lookup failed")?;

                let mut max_s = f32::NEG_INFINITY;
                for j in 0..this.top_k {
                    let cand = this.host_ids[slot * this.top_k + j];
                    cand_ids[j] = cand;
                    let dot = this.dot_succ(cand).context("DDTree selector_successor lookup failed")?;
                    let s = this.host_vals[slot * this.top_k + j] + dot;
                    scores[j] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut sum_exp = 0.0f32;
                for j in 0..this.top_k {
                    let e = ((scores[j] - max_s) * tree_inv_t).exp();
                    probs[j] = e;
                    sum_exp += e;
                }
                let inv_sum = 1.0 / sum_exp.max(1e-30);
                for j in 0..this.top_k {
                    probs[j] *= inv_sum;
                }
                if let Some(race) = race {
                    race.transform(depth, &cand_ids[..this.top_k], &mut probs[..this.top_k]);
                }
                let mut order: [usize; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
                order[..this.top_k].sort_unstable_by(|&a, &b| probs[b].total_cmp(&probs[a]));
                let take = branch_cap.min(this.top_k);
                for &idx in &order[..take] {
                    frontier.push((parent_score * probs[idx], parent_idx, cand_ids[idx]));
                }
                Ok(())
            };

            expand(self, 0, root_tok, 1.0, 0, &mut frontier)?;

            while nodes.len() < cap_nodes && !frontier.is_empty() {
                // Find highest cumulative-probability valid candidate in frontier
                let mut best_fi: Option<usize> = None;
                let mut best_p = -1.0f32;
                let mut fi = 0usize;
                while fi < frontier.len() {
                    let (cp, p_idx, tok) = frontier[fi];
                    let dup = nodes[p_idx].children.iter().any(|&c| nodes[c].token == tok);
                    if dup || nodes[p_idx].children.len() >= branch_cap {
                        frontier.swap_remove(fi);
                        continue;
                    }
                    if cp > best_p {
                        best_p = cp;
                        best_fi = Some(fi);
                    }
                    fi += 1;
                }
                let Some(bi) = best_fi else { break };
                let (cum_p, p_idx, tok) = frontier.swap_remove(bi);
                if min_p > 0.0 && cum_p < min_p && nodes.len() >= 2 {
                    break;
                }
                let new_idx = nodes.len();
                let new_depth = nodes[p_idx].depth + 1;
                let new_mask = nodes[p_idx].anc_mask | (1u32 << new_idx);
                nodes[p_idx].children.push(new_idx);
                nodes.push(DraftTreeNode {
                    token: tok,
                    parent: p_idx as i32,
                    depth: new_depth,
                    anc_mask: new_mask,
                    children: Vec::new(),
                    score: cum_p,
                });
                if nodes.len() < cap_nodes && (new_depth as usize) < max_depth {
                    expand(self, new_idx, tok, cum_p, new_depth as usize, &mut frontier)?;
                }
            }
        }

        let mut depths = [0i32; 16];
        let mut masks = [1u32; 16];
        for (i, n) in nodes.iter().enumerate() {
            depths[i] = n.depth as i32;
            masks[i] = n.anc_mask;
        }
        Ok(DraftTree { nodes, depths, masks })
    }

    /// Run one full DFlash 2 block on drafter slot `df_slot` and construct a <=16-node DDTree!
    #[allow(clippy::too_many_arguments)]
    pub fn draft_tree_slot(
        &mut self,
        df_slot: usize,
        stream: &CudaStream,
        cublas: &CublasHandle,
        weights: &ModelWeights,
        last_tok: u32,
        base_pos: usize,
        max_offer: usize,
        max_branch: usize,
        ws_w16: &GpuBuf,
        ws_logits_m16: &GpuBuf,
        part_o: &GpuBuf,
        part_m: &GpuBuf,
        part_l: &GpuBuf,
        min_p: f32,
        use_cuda_graphs: bool,
        temperature: f32,
        race: Option<Race>,
    ) -> Result<DraftTree> {
        let offer = max_offer.min(self.block_size - 1);
        if offer == 0 {
            return self.build_draft_tree(last_tok, 0, 0, 1, 1, 0.0, temperature, weights.hparams.logit_scale, race);
        }
        self.calls += 1;
        ensure!(df_slot < self.max_slots, "df_slot {df_slot} >= {}", self.max_slots);
        let b = self.block_size;

        let mut row_toks = vec![None; b];
        row_toks[0] = Some(last_tok);
        self.upload_rows(weights, &row_toks, stream)?;

        let min_pos_i32 = self.slot_valid_start[df_slot] as i32;
        self.d_min_pos.copy_from_host(&min_pos_i32.to_le_bytes(), stream)?;
        if use_cuda_graphs && matches!(offer, 3 | 4 | 7 | 15) {
            let pos_i32 = base_pos as i32;
            self.d_base_pos.copy_from_host(&pos_i32.to_le_bytes(), stream)?;
            let key = (df_slot, offer);
            if !self.draft_graphs.contains_key(&key) {
                stream.sync()?;
                let exec = CudaGraphExec::capture(stream, || {
                    self.record_draft_gpu(
                        df_slot, stream, cublas, weights, 0, true, offer, ws_w16, ws_logits_m16,
                        part_o, part_m, part_l,
                    )
                })?;
                self.draft_graphs.insert(key, exec);
            }
            self.draft_graphs.get(&key).unwrap().launch(stream)?;
        } else {
            self.record_draft_gpu(
                df_slot, stream, cublas, weights, base_pos, false, offer, ws_w16, ws_logits_m16,
                part_o, part_m, part_l,
            )?;
        }

        let ids_bytes = unsafe {
            std::slice::from_raw_parts_mut(self.host_ids.as_mut_ptr() as *mut u8, offer * self.top_k * 4)
        };
        self.ws_top_ids.copy_to_host(ids_bytes, stream)?;
        self.ws_top_vals.copy_to_f32(&mut self.host_vals[..offer * self.top_k], stream)?;
        self.ws_gate.copy_to_f32(&mut self.host_gate[..offer * self.rank], stream)?;
        stream.sync()?;
        if weights.is_output_permuted() {
            for id in &mut self.host_ids[..offer * self.top_k] {
                *id = weights.perm_to_vocab(*id);
            }
        }

        self.build_draft_tree(
            last_tok,
            0,
            offer,
            (offer + 1).min(16),
            max_branch,
            min_p,
            temperature,
            weights.hparams.logit_scale,
            race,
        )
    }

    /// True Single-Pass Batched DFlash 2 Drafting for `B = 2..=8` concurrent sequences (`v2.4.0`)!
    /// Runs the 5-layer drafter ONCE (`total_rows <= 16`) and the 1.06 GiB Q6_K `lm_head` ONCE
    /// (`total_offers <= 14`) inside a single captured CUDA Graph — eliminating B-1 redundant weight reads!
    #[allow(clippy::too_many_arguments)]
    pub fn draft_block_batched(
        &mut self,
        df_slots: &[usize],
        stream: &CudaStream,
        cublas: &CublasHandle,
        weights: &ModelWeights,
        last_toks: &[u32],
        base_positions: &[usize],
        max_offers: &[usize],
        ws_w16: &GpuBuf,
        ws_logits_m16: &GpuBuf,
        part_o: &GpuBuf,
        part_m: &GpuBuf,
        part_l: &GpuBuf,
        min_p: f32,
        use_cuda_graphs: bool,
        temperatures: &[f32],
        top_ps: &[f32],
        rng_states: &mut [u64],
    ) -> Result<Vec<Vec<DraftProposal>>> {
        let n_seqs = df_slots.len();
        self.calls += 1;
        ensure!((2..=MAX_DFLASH_SLOTS).contains(&n_seqs), "draft_block_batched expects 2..={MAX_DFLASH_SLOTS} seqs, got {n_seqs}");
        let offer_per_seq = draft_depth(n_seqs);
        let seq_len = offer_per_seq + 1;
        let total_rows = n_seqs * seq_len;
        let total_offers = n_seqs * offer_per_seq;
        let d_model = self.d_model;

        // 1. Embed [last_tok[s], MASK x offer_per_seq] for all B sequences using cached MASK row!
        let mut row_toks = vec![None; total_rows];
        let mut row_pos = [-1i32; 16];
        let mut seq_df = [-1i32; MAX_DFLASH_SLOTS];
        let mut seq_base = [-1i32; MAX_DFLASH_SLOTS];
        let mut seq_min = [0i32; MAX_DFLASH_SLOTS];

        for s in 0..n_seqs {
            ensure!(df_slots[s] < self.max_slots, "df_slot out of bounds");
            seq_df[s] = df_slots[s] as i32;
            seq_base[s] = base_positions[s] as i32;
            seq_min[s] = self.slot_valid_start[df_slots[s]] as i32;
            let r0 = s * seq_len;
            row_toks[r0] = Some(last_toks[s]);
            row_pos[r0] = base_positions[s] as i32;
            for j in 1..seq_len {
                let r = r0 + j;
                row_pos[r] = (base_positions[s] + j) as i32;
            }
        }
        self.upload_rows(weights, &row_toks, stream)?;
        let rp_bytes = unsafe { std::slice::from_raw_parts(row_pos.as_ptr() as *const u8, total_rows * 4) };
        let sdf_bytes = unsafe { std::slice::from_raw_parts(seq_df.as_ptr() as *const u8, MAX_DFLASH_SLOTS * 4) };
        let sb_bytes = unsafe { std::slice::from_raw_parts(seq_base.as_ptr() as *const u8, MAX_DFLASH_SLOTS * 4) };
        let sm_bytes = unsafe { std::slice::from_raw_parts(seq_min.as_ptr() as *const u8, MAX_DFLASH_SLOTS * 4) };
        self.d_batch_row_pos.copy_from_host(rp_bytes, stream)?;
        self.d_batch_seq_df_slots.copy_from_host(sdf_bytes, stream)?;
        self.d_batch_seq_base_pos.copy_from_host(sb_bytes, stream)?;
        self.d_batch_seq_min_pos.copy_from_host(sm_bytes, stream)?;

        // 2. Single-pass 5-layer batched drafter + single Q6_K lm_head + single top-16 + single sel_h (CUDA Graph!)
        let record_batched_draft = || -> Result<()> {
            let m_i32 = total_rows as i32;
            let d_i32 = d_model as i32;
            let g_i32 = self.conv_groups as i32;
            let stride_halfs = self.n_kv_heads * self.ring_size * self.head_dim;

            for layer in &self.layers {
                rt_rmsnorm(stream, &self.ws_cur, Some(&layer.attn_norm), &self.ws_norm, m_i32, d_i32, self.eps)?;
                layer.aconv_proj.run(stream, cublas, &self.ws_norm, &self.ws_dyn, ws_w16, &self.ws_x16, m_i32)?;
                rt_dflash_conv_batched(stream, &self.ws_norm, &self.ws_dyn, &layer.aconv_base, &self.ws_conv, m_i32, seq_len as i32, d_i32, g_i32, 0)?;

                let fk = layer.wk.is_kquant();
                let fv = layer.wv.is_kquant();
                if fk || fv {
                    self.ev_fork.record(stream)?;
                    if fk {
                        self.aux_streams[0].wait_event(&self.ev_fork)?;
                        layer.wk.run_xoff(&self.aux_streams[0], cublas, &self.ws_conv, &self.ws_k, ws_w16, &self.ws_x16, 256 * 1024, m_i32)?;
                    }
                    if fv {
                        self.aux_streams[1].wait_event(&self.ev_fork)?;
                        layer.wv.run_xoff(&self.aux_streams[1], cublas, &self.ws_conv, &self.ws_v, ws_w16, &self.ws_x16, 512 * 1024, m_i32)?;
                    }
                }
                layer.wq.run_xoff(stream, cublas, &self.ws_conv, &self.ws_q, ws_w16, &self.ws_x16, 0, m_i32)?;
                if !fk {
                    layer.wk.run(stream, cublas, &self.ws_conv, &self.ws_k, ws_w16, &self.ws_x16, m_i32)?;
                }
                if !fv {
                    layer.wv.run(stream, cublas, &self.ws_conv, &self.ws_v, ws_w16, &self.ws_x16, m_i32)?;
                }
                if fk {
                    self.ev_j1.record(&self.aux_streams[0])?;
                    stream.wait_event(&self.ev_j1)?;
                }
                if fv {
                    self.ev_j2.record(&self.aux_streams[1])?;
                    stream.wait_event(&self.ev_j2)?;
                }

                rt_dflash_qk_norm_rope_neox_batched(
                    stream, Some(&self.ws_q), &self.ws_k, Some(&layer.q_norm), &layer.k_norm,
                    self.n_q_heads as i32, self.n_kv_heads as i32, &self.d_batch_row_pos, m_i32, self.rope_base, self.eps,
                )?;
                rt_dflash_attn_noncausal_batched(
                    stream, &self.ws_q, &self.ws_k, &self.ws_v,
                    &layer.k_ring, &layer.v_ring, stride_halfs, part_o, part_m, part_l, &self.ws_attn_o,
                    &self.d_batch_seq_df_slots, &self.d_batch_seq_base_pos, Some(&self.d_batch_seq_min_pos),
                    n_seqs as i32, seq_len as i32, self.ring_size as i32, self.swa_window as i32,
                )?;

                layer.wo.run(stream, cublas, &self.ws_attn_o, &self.ws_branch, ws_w16, &self.ws_x16, m_i32)?;
                rt_dflash_conv_batched(stream, &self.ws_branch, &self.ws_dyn, &layer.aconv_base, &self.ws_conv, m_i32, seq_len as i32, d_i32, g_i32, 1)?;
                rt_add_f32(stream, &self.ws_conv, &self.ws_cur, &self.ws_cur, total_rows * d_model)?;

                rt_rmsnorm(stream, &self.ws_cur, Some(&layer.ffn_norm), &self.ws_norm, m_i32, d_i32, self.eps)?;
                layer.fconv_proj.run(stream, cublas, &self.ws_norm, &self.ws_dyn, ws_w16, &self.ws_x16, m_i32)?;
                rt_dflash_conv_batched(stream, &self.ws_norm, &self.ws_dyn, &layer.fconv_base, &self.ws_conv, m_i32, seq_len as i32, d_i32, g_i32, 0)?;

                if layer.ffn_up.is_kquant() {
                    self.ev_fork.record(stream)?;
                    self.aux_streams[0].wait_event(&self.ev_fork)?;
                    layer.ffn_gate.run_xoff(stream, cublas, &self.ws_conv, &self.ws_ffn_g, ws_w16, &self.ws_x16, 0, m_i32)?;
                    layer.ffn_up.run_xoff(&self.aux_streams[0], cublas, &self.ws_conv, &self.ws_ffn_u, ws_w16, &self.ws_x16, 256 * 1024, m_i32)?;
                    self.ev_j1.record(&self.aux_streams[0])?;
                    stream.wait_event(&self.ev_j1)?;
                } else {
                    layer.ffn_gate.run(stream, cublas, &self.ws_conv, &self.ws_ffn_g, ws_w16, &self.ws_x16, m_i32)?;
                    layer.ffn_up.run(stream, cublas, &self.ws_conv, &self.ws_ffn_u, ws_w16, &self.ws_x16, m_i32)?;
                }
                rt_swiglu(stream, &self.ws_ffn_g, &self.ws_ffn_u, &self.ws_ffn_g, total_rows * self.d_ff)?;
                layer.ffn_down.run(stream, cublas, &self.ws_ffn_g, &self.ws_branch, ws_w16, &self.ws_x16, m_i32)?;
                rt_dflash_conv_batched(stream, &self.ws_branch, &self.ws_dyn, &layer.fconv_base, &self.ws_conv, m_i32, seq_len as i32, d_i32, g_i32, 1)?;
                rt_add_f32(stream, &self.ws_conv, &self.ws_cur, &self.ws_cur, total_rows * d_model)?;
            }

            rt_rmsnorm(stream, &self.ws_cur, Some(&self.out_norm), &self.ws_cur, m_i32, d_i32, self.eps)?;
            let row_bytes = d_model * 4;
            for s in 0..n_seqs {
                let src_off = (s * seq_len + 1) * row_bytes;
                let dst_off = (s * offer_per_seq) * row_bytes;
                let nbytes = offer_per_seq * row_bytes;
                unsafe {
                    glimmer_cuda::runtime::rt_memcpy_d2d_offset(
                        &self.ws_offer_hid, dst_off, &self.ws_cur, src_off, nbytes, stream,
                    )?;
                }
            }

            let fork_sel = self.sel_h.is_kquant();
            if fork_sel {
                self.ev_fork.record(stream)?;
                self.aux_streams[0].wait_event(&self.ev_fork)?;
                self.sel_h.run_xoff(&self.aux_streams[0], cublas, &self.ws_offer_hid, &self.ws_gate, ws_w16, &self.ws_x16, 256 * 1024, total_offers as i32)?;
            }

            let draft_vocab = weights.draft_vocab_size() as i32;
            let full_vocab = weights.hparams.vocab_size as i32;
            match &weights.output_head {
                crate::weights::LinearWeight::Q6K { data, k, .. } => {
                    rt_q6k_gemm_m16_sub(
                        stream,
                        &self.ws_offer_hid,
                        data,
                        ws_logits_m16,
                        &self.ws_x16,
                        total_offers as i32,
                        *k as i32,
                        draft_vocab,
                        full_vocab,
                    )?;
                }
                _ => bail!("DFlash 2 expects Q6_K output.weight"),
            }
            rt_batch_top16(
                stream, ws_logits_m16, total_offers as i32, draft_vocab,
                &self.ws_top_ids, &self.ws_top_vals, &self.ws_top_tmp,
            )?;
            if fork_sel {
                self.ev_j1.record(&self.aux_streams[0])?;
                stream.wait_event(&self.ev_j1)?;
            } else {
                self.sel_h.run(stream, cublas, &self.ws_offer_hid, &self.ws_gate, ws_w16, &self.ws_x16, total_offers as i32)?;
            }
            Ok(())
        };

        if use_cuda_graphs {
            let key = (n_seqs, seq_len);
            if !self.draft_batched_graphs.contains_key(&key) {
                stream.sync()?;
                let exec = CudaGraphExec::capture(stream, record_batched_draft)?;
                self.draft_batched_graphs.insert(key, exec);
            }
            self.draft_batched_graphs.get(&key).unwrap().launch(stream)?;
        } else {
            record_batched_draft()?;
        }

        // 3. Single D2H copy (~17 KB) + single sync for ALL B sequences!
        let ids_bytes = unsafe {
            std::slice::from_raw_parts_mut(self.host_ids.as_mut_ptr() as *mut u8, total_offers * self.top_k * 4)
        };
        self.ws_top_ids.copy_to_host(ids_bytes, stream)?;
        self.ws_top_vals.copy_to_f32(&mut self.host_vals[..total_offers * self.top_k], stream)?;
        self.ws_gate.copy_to_f32(&mut self.host_gate[..total_offers * self.rank], stream)?;
        stream.sync()?;
        if weights.is_output_permuted() {
            for id in &mut self.host_ids[..total_offers * self.top_k] {
                *id = weights.perm_to_vocab(*id);
            }
        }

        // 4. Exact CPU bilinear selector independently for each sequence `s in 0..n_seqs`
        let mut all_out = Vec::with_capacity(n_seqs);
        for s in 0..n_seqs {
            let want = max_offers[s].min(offer_per_seq);
            let mut out = Vec::with_capacity(want);
            let mut prev = last_toks[s];
            let mut all_prob = 1.0f32;
            let mut scores = [0.0f32; 16];
            let temperature = temperatures[s];
            let top_p = top_ps[s];
            let inv_t = if temperature > 0.0 { 1.0 / temperature.max(1e-5) } else { 1.0 };

            for local_i in 0..want {
                let i = s * offer_per_seq + local_i;
                let mut g_row = [0.0f32; SELECTOR_MAX_RANK];
                g_row[..self.rank].copy_from_slice(&self.host_gate[i * self.rank..(i + 1) * self.rank]);
                self.load_gated_pred(prev, &g_row[..self.rank])
                    .context("selector_predecessor lookup failed")?;
                let mut best = 0usize;
                let mut cand_ids = [0u32; 16];
                for j in 0..self.top_k {
                    let cand = self.host_ids[i * self.top_k + j];
                    cand_ids[j] = cand;
                    let dot = self.dot_succ(cand).context("selector_successor lookup failed")?;
                    scores[j] = self.host_vals[i * self.top_k + j] + dot;
                    if scores[j] > scores[best] {
                        best = j;
                    }
                }
                let mut q_probs = [0.0f32; 16];
                let chosen_idx = if temperature <= 0.0 {
                    if min_p > 0.0 {
                        let mut sum_exp = 0.0f32;
                        for j in 0..self.top_k {
                            sum_exp += (scores[j] - scores[best]).exp();
                        }
                        all_prob /= sum_exp;
                        if all_prob < min_p {
                            break;
                        }
                    }
                    q_probs[best] = 1.0;
                    best
                } else {
                    let max_s = scores[best];
                    let mut sum_exp = 0.0f32;
                    for j in 0..self.top_k {
                        let e = ((scores[j] - max_s) * inv_t).exp();
                        q_probs[j] = e;
                        sum_exp += e;
                    }
                    let inv_sum = 1.0 / sum_exp.max(1e-30);
                    for j in 0..self.top_k {
                        q_probs[j] *= inv_sum;
                    }
                    if top_p > 0.0 && top_p < 1.0 {
                        let mut order: [usize; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
                        order[..self.top_k].sort_unstable_by(|&a, &b| q_probs[b].total_cmp(&q_probs[a]));
                        let mut cum = 0.0f32;
                        let mut keep = self.top_k;
                        for (rank_i, &idx) in order[..self.top_k].iter().enumerate() {
                            cum += q_probs[idx];
                            if cum >= top_p {
                                keep = rank_i + 1;
                                break;
                            }
                        }
                        for &idx in &order[keep..self.top_k] {
                            q_probs[idx] = 0.0;
                        }
                        let renorm: f32 = q_probs[..self.top_k].iter().sum();
                        if renorm > 0.0 {
                            let inv_r = 1.0 / renorm;
                            for j in 0..self.top_k {
                                q_probs[j] *= inv_r;
                            }
                        }
                    }
                    let Some(pick) = sample_proposal(&q_probs[..self.top_k], &mut all_prob, min_p, &mut rng_states[s])
                        else { break };
                    pick
                };
                let chosen = cand_ids[chosen_idx];
                out.push(DraftProposal {
                    token: chosen,
                    cand_ids,
                    q_probs,
                });
                prev = chosen;
            }
            all_out.push(out);
        }
        Ok(all_out)
    }

    /// True Single-Pass Batched DFlash 2 Mini-DDTree Drafting for `B = 2..=8` concurrent sequences!
    /// v2.13.0 (Perf #1): Dynamic 16-row joint-frontier tree allocation across `B = 2..=8`!
    /// Reclaims the wasted 16th row at `B=3`, donates unused rows from near-EOS or `spec_cooldown`
    /// sequences (`max_offers[s] == 0`) to active sequences, and allocates remaining budget by
    /// calibrated cumulative probability across all sequences — zero drafter CUDA Graph changes!
    #[allow(clippy::too_many_arguments)]
    pub fn draft_trees_batched(
        &mut self,
        df_slots: &[usize],
        stream: &CudaStream,
        cublas: &CublasHandle,
        weights: &ModelWeights,
        last_toks: &[u32],
        base_positions: &[usize],
        max_offers: &[usize],
        max_nodes_per_seq: &[usize],
        max_branch: usize,
        ws_w16: &GpuBuf,
        ws_logits_m16: &GpuBuf,
        part_o: &GpuBuf,
        part_m: &GpuBuf,
        part_l: &GpuBuf,
        min_p: f32,
        use_cuda_graphs: bool,
        temperatures: &[f32],
        races: &[Option<Race>],
    ) -> Result<Vec<DraftTree>> {
        let n_seqs = df_slots.len();
        self.calls += 1;
        ensure!((2..=MAX_DFLASH_SLOTS).contains(&n_seqs), "draft_trees_batched expects 2..={MAX_DFLASH_SLOTS} seqs, got {n_seqs}");
        let offer_per_seq = draft_depth(n_seqs);
        let seq_len = offer_per_seq + 1;
        let total_rows = n_seqs * seq_len;
        let total_offers = n_seqs * offer_per_seq;
        let d_model = self.d_model;

        let mut row_toks = vec![None; total_rows];
        let mut row_pos = [-1i32; 16];
        let mut seq_df = [-1i32; MAX_DFLASH_SLOTS];
        let mut seq_base = [-1i32; MAX_DFLASH_SLOTS];
        let mut seq_min = [0i32; MAX_DFLASH_SLOTS];
        for s in 0..n_seqs {
            ensure!(df_slots[s] < self.max_slots, "df_slot out of bounds");
            seq_df[s] = df_slots[s] as i32;
            seq_base[s] = base_positions[s] as i32;
            seq_min[s] = self.slot_valid_start[df_slots[s]] as i32;
            let r0 = s * seq_len;
            row_toks[r0] = Some(last_toks[s]);
            row_pos[r0] = base_positions[s] as i32;
            for j in 1..seq_len {
                let r = r0 + j;
                row_pos[r] = (base_positions[s] + j) as i32;
            }
        }
        self.upload_rows(weights, &row_toks, stream)?;
        let rp_bytes = unsafe { std::slice::from_raw_parts(row_pos.as_ptr() as *const u8, total_rows * 4) };
        let sdf_bytes = unsafe { std::slice::from_raw_parts(seq_df.as_ptr() as *const u8, MAX_DFLASH_SLOTS * 4) };
        let sb_bytes = unsafe { std::slice::from_raw_parts(seq_base.as_ptr() as *const u8, MAX_DFLASH_SLOTS * 4) };
        let sm_bytes = unsafe { std::slice::from_raw_parts(seq_min.as_ptr() as *const u8, MAX_DFLASH_SLOTS * 4) };
        self.d_batch_row_pos.copy_from_host(rp_bytes, stream)?;
        self.d_batch_seq_df_slots.copy_from_host(sdf_bytes, stream)?;
        self.d_batch_seq_base_pos.copy_from_host(sb_bytes, stream)?;
        self.d_batch_seq_min_pos.copy_from_host(sm_bytes, stream)?;

        let record_batched_draft = || -> Result<()> {
            let m_i32 = total_rows as i32;
            let d_i32 = d_model as i32;
            let g_i32 = self.conv_groups as i32;
            let stride_halfs = self.n_kv_heads * self.ring_size * self.head_dim;

            for layer in &self.layers {
                rt_rmsnorm(stream, &self.ws_cur, Some(&layer.attn_norm), &self.ws_norm, m_i32, d_i32, self.eps)?;
                layer.aconv_proj.run(stream, cublas, &self.ws_norm, &self.ws_dyn, ws_w16, &self.ws_x16, m_i32)?;
                rt_dflash_conv_batched(stream, &self.ws_norm, &self.ws_dyn, &layer.aconv_base, &self.ws_conv, m_i32, seq_len as i32, d_i32, g_i32, 0)?;

                let fk = layer.wk.is_kquant();
                let fv = layer.wv.is_kquant();
                if fk || fv {
                    self.ev_fork.record(stream)?;
                    if fk {
                        self.aux_streams[0].wait_event(&self.ev_fork)?;
                        layer.wk.run_xoff(&self.aux_streams[0], cublas, &self.ws_conv, &self.ws_k, ws_w16, &self.ws_x16, 256 * 1024, m_i32)?;
                    }
                    if fv {
                        self.aux_streams[1].wait_event(&self.ev_fork)?;
                        layer.wv.run_xoff(&self.aux_streams[1], cublas, &self.ws_conv, &self.ws_v, ws_w16, &self.ws_x16, 512 * 1024, m_i32)?;
                    }
                }
                layer.wq.run_xoff(stream, cublas, &self.ws_conv, &self.ws_q, ws_w16, &self.ws_x16, 0, m_i32)?;
                if !fk { layer.wk.run(stream, cublas, &self.ws_conv, &self.ws_k, ws_w16, &self.ws_x16, m_i32)?; }
                if !fv { layer.wv.run(stream, cublas, &self.ws_conv, &self.ws_v, ws_w16, &self.ws_x16, m_i32)?; }
                if fk { self.ev_j1.record(&self.aux_streams[0])?; stream.wait_event(&self.ev_j1)?; }
                if fv { self.ev_j2.record(&self.aux_streams[1])?; stream.wait_event(&self.ev_j2)?; }

                rt_dflash_qk_norm_rope_neox_batched(
                    stream, Some(&self.ws_q), &self.ws_k, Some(&layer.q_norm), &layer.k_norm,
                    self.n_q_heads as i32, self.n_kv_heads as i32, &self.d_batch_row_pos, m_i32, self.rope_base, self.eps,
                )?;
                rt_dflash_attn_noncausal_batched(
                    stream, &self.ws_q, &self.ws_k, &self.ws_v,
                    &layer.k_ring, &layer.v_ring, stride_halfs, part_o, part_m, part_l, &self.ws_attn_o,
                    &self.d_batch_seq_df_slots, &self.d_batch_seq_base_pos, Some(&self.d_batch_seq_min_pos),
                    n_seqs as i32, seq_len as i32, self.ring_size as i32, self.swa_window as i32,
                )?;

                layer.wo.run(stream, cublas, &self.ws_attn_o, &self.ws_branch, ws_w16, &self.ws_x16, m_i32)?;
                rt_dflash_conv_batched(stream, &self.ws_branch, &self.ws_dyn, &layer.aconv_base, &self.ws_conv, m_i32, seq_len as i32, d_i32, g_i32, 1)?;
                rt_add_f32(stream, &self.ws_conv, &self.ws_cur, &self.ws_cur, total_rows * d_model)?;

                rt_rmsnorm(stream, &self.ws_cur, Some(&layer.ffn_norm), &self.ws_norm, m_i32, d_i32, self.eps)?;
                layer.fconv_proj.run(stream, cublas, &self.ws_norm, &self.ws_dyn, ws_w16, &self.ws_x16, m_i32)?;
                rt_dflash_conv_batched(stream, &self.ws_norm, &self.ws_dyn, &layer.fconv_base, &self.ws_conv, m_i32, seq_len as i32, d_i32, g_i32, 0)?;

                if layer.ffn_up.is_kquant() {
                    self.ev_fork.record(stream)?;
                    self.aux_streams[0].wait_event(&self.ev_fork)?;
                    layer.ffn_gate.run_xoff(stream, cublas, &self.ws_conv, &self.ws_ffn_g, ws_w16, &self.ws_x16, 0, m_i32)?;
                    layer.ffn_up.run_xoff(&self.aux_streams[0], cublas, &self.ws_conv, &self.ws_ffn_u, ws_w16, &self.ws_x16, 256 * 1024, m_i32)?;
                    self.ev_j1.record(&self.aux_streams[0])?;
                    stream.wait_event(&self.ev_j1)?;
                } else {
                    layer.ffn_gate.run(stream, cublas, &self.ws_conv, &self.ws_ffn_g, ws_w16, &self.ws_x16, m_i32)?;
                    layer.ffn_up.run(stream, cublas, &self.ws_conv, &self.ws_ffn_u, ws_w16, &self.ws_x16, m_i32)?;
                }
                rt_swiglu(stream, &self.ws_ffn_g, &self.ws_ffn_u, &self.ws_ffn_g, total_rows * self.d_ff)?;
                layer.ffn_down.run(stream, cublas, &self.ws_ffn_g, &self.ws_branch, ws_w16, &self.ws_x16, m_i32)?;
                rt_dflash_conv_batched(stream, &self.ws_branch, &self.ws_dyn, &layer.fconv_base, &self.ws_conv, m_i32, seq_len as i32, d_i32, g_i32, 1)?;
                rt_add_f32(stream, &self.ws_conv, &self.ws_cur, &self.ws_cur, total_rows * d_model)?;
            }

            rt_rmsnorm(stream, &self.ws_cur, Some(&self.out_norm), &self.ws_cur, m_i32, d_i32, self.eps)?;
            let row_bytes = d_model * 4;
            for s in 0..n_seqs {
                let src_off = (s * seq_len + 1) * row_bytes;
                let dst_off = (s * offer_per_seq) * row_bytes;
                let nbytes = offer_per_seq * row_bytes;
                unsafe {
                    glimmer_cuda::runtime::rt_memcpy_d2d_offset(
                        &self.ws_offer_hid, dst_off, &self.ws_cur, src_off, nbytes, stream,
                    )?;
                }
            }

            let fork_sel = self.sel_h.is_kquant();
            if fork_sel {
                self.ev_fork.record(stream)?;
                self.aux_streams[0].wait_event(&self.ev_fork)?;
                self.sel_h.run_xoff(&self.aux_streams[0], cublas, &self.ws_offer_hid, &self.ws_gate, ws_w16, &self.ws_x16, 256 * 1024, total_offers as i32)?;
            }

            let draft_vocab = weights.draft_vocab_size() as i32;
            let full_vocab = weights.hparams.vocab_size as i32;
            match &weights.output_head {
                crate::weights::LinearWeight::Q6K { data, k, .. } => {
                    rt_q6k_gemm_m16_sub(
                        stream, &self.ws_offer_hid, data, ws_logits_m16, &self.ws_x16,
                        total_offers as i32, *k as i32, draft_vocab, full_vocab,
                    )?;
                }
                _ => bail!("DFlash 2 expects Q6_K output.weight"),
            }
            rt_batch_top16(
                stream, ws_logits_m16, total_offers as i32, draft_vocab,
                &self.ws_top_ids, &self.ws_top_vals, &self.ws_top_tmp,
            )?;
            if fork_sel {
                self.ev_j1.record(&self.aux_streams[0])?;
                stream.wait_event(&self.ev_j1)?;
            } else {
                self.sel_h.run(stream, cublas, &self.ws_offer_hid, &self.ws_gate, ws_w16, &self.ws_x16, total_offers as i32)?;
            }
            Ok(())
        };

        if use_cuda_graphs {
            let key = (n_seqs, seq_len);
            if !self.draft_batched_graphs.contains_key(&key) {
                stream.sync()?;
                let exec = CudaGraphExec::capture(stream, record_batched_draft)?;
                self.draft_batched_graphs.insert(key, exec);
            }
            self.draft_batched_graphs.get(&key).unwrap().launch(stream)?;
        } else {
            record_batched_draft()?;
        }

        let ids_bytes = unsafe {
            std::slice::from_raw_parts_mut(self.host_ids.as_mut_ptr() as *mut u8, total_offers * self.top_k * 4)
        };
        self.ws_top_ids.copy_to_host(ids_bytes, stream)?;
        self.ws_top_vals.copy_to_f32(&mut self.host_vals[..total_offers * self.top_k], stream)?;
        self.ws_gate.copy_to_f32(&mut self.host_gate[..total_offers * self.rank], stream)?;
        stream.sync()?;
        if weights.is_output_permuted() {
            for id in &mut self.host_ids[..total_offers * self.top_k] {
                *id = weights.perm_to_vocab(*id);
            }
        }

        self.build_draft_trees_joint(
            last_toks,
            offer_per_seq,
            max_offers,
            max_nodes_per_seq,
            16,
            max_branch,
            min_p,
            temperatures,
            weights.hparams.logit_scale,
            races,
        )
    }

    /// Build `B` dynamically-sized DDTrees summing to `<= total_budget` (16) from already-fetched
    /// batched drafter candidates using calibrated joint-frontier allocation!
    #[allow(clippy::too_many_arguments)]
    fn build_draft_trees_joint(
        &mut self,
        root_toks: &[u32],
        offer_per_seq: usize,
        max_offers: &[usize],
        max_nodes_per_seq: &[usize],
        total_budget: usize,
        max_branch: usize,
        min_p: f32,
        temperatures: &[f32],
        logit_scale: f32,
        races: &[Option<Race>],
    ) -> Result<Vec<DraftTree>> {
        let inv_ts: Vec<f32> = temperatures.iter().map(|&t| tree_sharpness(t, logit_scale)).collect();
        let max_depths: Vec<usize> = max_offers.iter().map(|&o| o.min(offer_per_seq)).collect();
        let branch_cap = max_branch.clamp(1, self.top_k);
        let mut g_row = [0.0f32; SELECTOR_MAX_RANK];
        let mut scores = [0.0f32; 16];
        let mut probs = [0.0f32; 16];
        let mut cand_ids = [0u32; 16];

        allocate_joint_trees(
            root_toks,
            &max_depths,
            max_nodes_per_seq,
            total_budget,
            branch_cap,
            min_p,
            |seq_idx, depth, parent_tok, out_cands| {
                let slot = seq_idx * offer_per_seq + depth;
                g_row[..self.rank]
                    .copy_from_slice(&self.host_gate[slot * self.rank..(slot + 1) * self.rank]);
                self.load_gated_pred(parent_tok, &g_row[..self.rank])
                    .context("Joint DDTree selector_predecessor lookup failed")?;

                let mut max_s = f32::NEG_INFINITY;
                for j in 0..self.top_k {
                    let cand = self.host_ids[slot * self.top_k + j];
                    cand_ids[j] = cand;
                    let dot = self.dot_succ(cand).context("Joint DDTree selector_successor lookup failed")?;
                    let s = self.host_vals[slot * self.top_k + j] + dot;
                    scores[j] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let inv_t = inv_ts[seq_idx];
                let mut sum_exp = 0.0f32;
                for j in 0..self.top_k {
                    let e = ((scores[j] - max_s) * inv_t).exp();
                    probs[j] = e;
                    sum_exp += e;
                }
                let inv_sum = 1.0 / sum_exp.max(1e-30);
                for j in 0..self.top_k {
                    probs[j] *= inv_sum;
                }
                if let Some(race) = races[seq_idx] {
                    race.transform(depth, &cand_ids[..self.top_k], &mut probs[..self.top_k]);
                }
                let mut order: [usize; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
                order[..self.top_k].sort_unstable_by(|&a, &b| probs[b].total_cmp(&probs[a]));
                let take = branch_cap.min(self.top_k);
                out_cands.clear();
                for &idx in &order[..take] {
                    out_cands.push((cand_ids[idx], probs[idx]));
                }
                Ok(())
            },
        )
    }

    /// True Single-Pass Batched Tap Injection for `B = 2..=8` (`v2.4.0`)!
    /// Reads `ws_taps[0..16]` directly (ZERO staging copy!) and runs `fc` + 5x `wk/wv` + batched ring append
    /// ONCE inside ONE captured `M=16` CUDA Graph (`row_df_slots[r] < 0` rows are skipped!).
    pub fn inject_taps_batched(
        &mut self,
        row_df_slots: &[i32; 16],
        row_positions: &[i32; 16],
        stream: &CudaStream,
        cublas: &CublasHandle,
        ws_w16: &GpuBuf,
        use_cuda_graphs: bool,
    ) -> Result<()> {
        let df_bytes = unsafe { std::slice::from_raw_parts(row_df_slots.as_ptr() as *const u8, 16 * 4) };
        let pos_bytes = unsafe { std::slice::from_raw_parts(row_positions.as_ptr() as *const u8, 16 * 4) };
        self.d_batch_row_df_slots.copy_from_host(df_bytes, stream)?;
        self.d_batch_row_pos.copy_from_host(pos_bytes, stream)?;

        let record_batched_inject = || -> Result<()> {
            let m = 16i32;
            let stride_halfs = self.n_kv_heads * self.ring_size * self.head_dim;
            self.fc.run(stream, cublas, &self.ws_taps, &self.ws_enc, ws_w16, &self.ws_x16, m)?;
            rt_rmsnorm(stream, &self.ws_enc, Some(&self.enc_norm), &self.ws_enc, m, self.d_model as i32, self.eps)?;
            for layer in &self.layers {
                if layer.wv.is_kquant() {
                    self.ev_fork.record(stream)?;
                    self.aux_streams[0].wait_event(&self.ev_fork)?;
                    layer.wk.run_xoff(stream, cublas, &self.ws_enc, &self.ws_inj_k, ws_w16, &self.ws_x16, 0, m)?;
                    layer.wv.run_xoff(&self.aux_streams[0], cublas, &self.ws_enc, &self.ws_inj_v, ws_w16, &self.ws_x16, 256 * 1024, m)?;
                    self.ev_j1.record(&self.aux_streams[0])?;
                    stream.wait_event(&self.ev_j1)?;
                } else {
                    layer.wk.run(stream, cublas, &self.ws_enc, &self.ws_inj_k, ws_w16, &self.ws_x16, m)?;
                    layer.wv.run(stream, cublas, &self.ws_enc, &self.ws_inj_v, ws_w16, &self.ws_x16, m)?;
                }
                rt_dflash_qk_norm_rope_neox_batched(
                    stream, None, &self.ws_inj_k, None, &layer.k_norm,
                    0, self.n_kv_heads as i32, &self.d_batch_row_pos, m, self.rope_base, self.eps,
                )?;
                rt_dflash_ring_append_batched(
                    stream, &self.ws_inj_k, &self.ws_inj_v, &layer.k_ring, &layer.v_ring,
                    stride_halfs, &self.d_batch_row_df_slots, &self.d_batch_row_pos, m, self.ring_size as i32,
                )?;
            }
            Ok(())
        };

        if use_cuda_graphs {
            if self.inject_batched_graph.is_none() {
                stream.sync()?;
                let exec = CudaGraphExec::capture(stream, record_batched_inject)?;
                self.inject_batched_graph = Some(exec);
            }
            return self.inject_batched_graph.as_ref().unwrap().launch(stream);
        }
        record_batched_inject()
    }

    pub fn ring_total_bytes(&self) -> usize {
        self.n_layers * 2 * (self.n_kv_heads * self.ring_size * self.head_dim * 2)
    }

    pub fn park_rings(&self, stream: &CudaStream) -> Result<PinnedHostBuf> {
        self.park_rings_slot(0, stream)
    }

    pub fn park_rings_slot(&self, df_slot: usize, stream: &CudaStream) -> Result<PinnedHostBuf> {
        let mut buf = PinnedHostBuf::alloc(self.ring_total_bytes())?;
        self.park_rings_slot_into(df_slot, &mut buf, stream)?;
        Ok(buf)
    }

    /// Copy the ring of `df_slot` into `buf`. Wait for `stream` before reading it.
    pub fn park_rings_slot_into(&self, df_slot: usize, buf: &mut PinnedHostBuf, stream: &CudaStream) -> Result<()> {
        ensure!(buf.len_bytes() == self.ring_total_bytes(), "drafter ring buffer has the wrong size");
        let half = self.ring_slot_half_bytes();
        let slot_off = df_slot * half;
        let dst = buf.as_mut_slice();
        let mut off = 0usize;
        for layer in &self.layers {
            layer.k_ring.copy_to_host_from_offset(slot_off, &mut dst[off..off + half], stream)?;
            off += half;
            layer.v_ring.copy_to_host_from_offset(slot_off, &mut dst[off..off + half], stream)?;
            off += half;
        }
        Ok(())
    }

    pub fn restore_rings_slot(&self, df_slot: usize, buf: &PinnedHostBuf, stream: &CudaStream) -> Result<()> {
        let half = self.ring_slot_half_bytes();
        let slot_off = df_slot * half;
        let mut off = 0usize;
        for layer in &self.layers {
            unsafe {
                let sk = std::slice::from_raw_parts((buf.as_ptr() as *const u8).add(off), half);
                layer.k_ring.copy_from_host_at(slot_off, sk, stream)?;
                off += half;
                let sv = std::slice::from_raw_parts((buf.as_ptr() as *const u8).add(off), half);
                layer.v_ring.copy_from_host_at(slot_off, sv, stream)?;
                off += half;
            }
        }
        Ok(())
    }
}

/// What to multiply the drafter's raw scores by before they become probabilities in the draft tree. Too little gives
/// a wide and shallow tree, too much a single chain.
///
/// The drafter's scores are flatter than the model's, so for sampled replies they are doubled before they are divided
/// by the temperature, up to a limit. Measured in OPTIMIZATION_AND_LITERATURE.md, section 7.
fn tree_sharpness(temperature: f32, logit_scale: f32) -> f32 {
    fn setting(name: &str, default: f32) -> f32 {
        std::env::var(name).ok().and_then(|v| v.parse::<f32>().ok()).filter(|v| *v > 0.0 && v.is_finite()).unwrap_or(default)
    }
    static SETTINGS: std::sync::OnceLock<(f32, f32)> = std::sync::OnceLock::new();
    let &(greedy, sampled) = SETTINGS.get_or_init(|| (setting("GLIMMER_TREE_GREEDY_SCALE", 0.5), setting("GLIMMER_TREE_SAMPLE_MULT", 2.0)));
    let scale = if logit_scale > 0.0 { logit_scale } else { 1.0 };
    if temperature > 0.0 { (scale * sampled / temperature).min(0.7) } else { greedy }
}

/// Pure testable joint-frontier allocator for Dynamic 16-Row Batched Mini-DDTrees (Perf #1).
/// - Every sequence gets its root node (depth 0).
/// - Every eligible sequence (`max_depths[s] > 0 && max_nodes_per_seq[s] > 1`) receives a 1-child
///   fairness floor before remaining budget is awarded greedily across the joint calibrated frontier.
/// - Reclaims the wasted 16th row at `B=3` and donates rows from near-EOS or `spec_cooldown` sequences!
pub fn allocate_joint_trees<F>(
    root_toks: &[u32],
    max_depths: &[usize],
    max_nodes_per_seq: &[usize],
    total_budget: usize,
    branch_cap: usize,
    min_p: f32,
    mut expand_fn: F,
) -> Result<Vec<DraftTree>>
where
    F: FnMut(usize, usize, u32, &mut Vec<(u32, f32)>) -> Result<()>,
{
    let n_seqs = root_toks.len();
    let budget = total_budget.clamp(n_seqs, 16);
    let bcap = branch_cap.max(1);

    let mut nodes_per_seq: Vec<Vec<DraftTreeNode>> = (0..n_seqs)
        .map(|s| {
            let cap = max_nodes_per_seq[s].clamp(1, 16);
            let mut v = Vec::with_capacity(cap);
            v.push(DraftTreeNode {
                token: root_toks[s],
                parent: -1,
                depth: 0,
                anc_mask: 1u32,
                children: Vec::new(),
                score: 1.0,
            });
            v
        })
        .collect();

    let mut frontiers: Vec<Vec<(f32, usize, u32)>> = vec![Vec::with_capacity(32); n_seqs];
    let mut cands_buf: Vec<(u32, f32)> = Vec::with_capacity(16);
    let mut total_nodes = n_seqs;

    // Seed each eligible sequence's depth-0 frontier from its root token.
    for s in 0..n_seqs {
        let cap_s = max_nodes_per_seq[s].clamp(1, 16);
        if max_depths[s] > 0 && cap_s > 1 {
            expand_fn(s, 0, root_toks[s], &mut cands_buf)?;
            for &(tok, p) in &cands_buf {
                frontiers[s].push((p, 0, tok));
            }
        }
    }

    let commit_best_in_seq = |s: usize,
                                  frontiers: &mut [Vec<(f32, usize, u32)>],
                                  nodes_per_seq: &mut [Vec<DraftTreeNode>],
                                  total_nodes: &mut usize,
                                  expand_fn: &mut F,
                                  cands_buf: &mut Vec<(u32, f32)>|
     -> Result<bool> {
        let cap_s = max_nodes_per_seq[s].clamp(1, 16);
        if *total_nodes >= budget || nodes_per_seq[s].len() >= cap_s {
            return Ok(false);
        }
        let mut best_fi: Option<usize> = None;
        let mut best_p = -1.0f32;
        let mut fi = 0usize;
        while fi < frontiers[s].len() {
            let (cp, p_idx, tok) = frontiers[s][fi];
            let dup = nodes_per_seq[s][p_idx]
                .children
                .iter()
                .any(|&c| nodes_per_seq[s][c].token == tok);
            if dup || nodes_per_seq[s][p_idx].children.len() >= bcap {
                frontiers[s].swap_remove(fi);
                continue;
            }
            if cp > best_p {
                best_p = cp;
                best_fi = Some(fi);
            }
            fi += 1;
        }
        let Some(bi) = best_fi else { return Ok(false) };
        let (cum_p, p_idx, tok) = frontiers[s].swap_remove(bi);
        let new_idx = nodes_per_seq[s].len();
        let new_depth = nodes_per_seq[s][p_idx].depth + 1;
        let new_mask = nodes_per_seq[s][p_idx].anc_mask | (1u32 << new_idx);
        nodes_per_seq[s][p_idx].children.push(new_idx);
        nodes_per_seq[s].push(DraftTreeNode {
            token: tok,
            parent: p_idx as i32,
            depth: new_depth,
            anc_mask: new_mask,
            children: Vec::new(),
            score: cum_p,
        });
        *total_nodes += 1;
        if *total_nodes < budget
            && nodes_per_seq[s].len() < cap_s
            && (new_depth as usize) < max_depths[s]
        {
            expand_fn(s, new_depth as usize, tok, cands_buf)?;
            for &(ctok, cp) in cands_buf.iter() {
                frontiers[s].push((cum_p * cp, new_idx, ctok));
            }
        }
        Ok(true)
    };

    // Phase A: 1-child fairness floor so no eligible sequence is starved.
    for s in 0..n_seqs {
        if total_nodes >= budget {
            break;
        }
        let _ = commit_best_in_seq(
            s,
            &mut frontiers,
            &mut nodes_per_seq,
            &mut total_nodes,
            &mut expand_fn,
            &mut cands_buf,
        )?;
    }

    // Phase B: Allocate all remaining rows up to `budget` across the joint calibrated frontier.
    while total_nodes < budget {
        let mut best: Option<(usize, usize, f32)> = None;
        for s in 0..n_seqs {
            let cap_s = max_nodes_per_seq[s].clamp(1, 16);
            if nodes_per_seq[s].len() >= cap_s {
                continue;
            }
            let mut fi = 0usize;
            while fi < frontiers[s].len() {
                let (cp, p_idx, tok) = frontiers[s][fi];
                let dup = nodes_per_seq[s][p_idx]
                    .children
                    .iter()
                    .any(|&c| nodes_per_seq[s][c].token == tok);
                if dup || nodes_per_seq[s][p_idx].children.len() >= bcap {
                    frontiers[s].swap_remove(fi);
                    continue;
                }
                if best.map_or(true, |(_, _, bp)| cp > bp) {
                    best = Some((s, fi, cp));
                }
                fi += 1;
            }
        }
        let Some((bs, bfi, cum_p)) = best else { break };
        if min_p > 0.0 && cum_p < min_p {
            break;
        }
        let (_, p_idx, tok) = frontiers[bs].swap_remove(bfi);
        let new_idx = nodes_per_seq[bs].len();
        let new_depth = nodes_per_seq[bs][p_idx].depth + 1;
        let new_mask = nodes_per_seq[bs][p_idx].anc_mask | (1u32 << new_idx);
        nodes_per_seq[bs][p_idx].children.push(new_idx);
        nodes_per_seq[bs].push(DraftTreeNode {
            token: tok,
            parent: p_idx as i32,
            depth: new_depth,
            anc_mask: new_mask,
            children: Vec::new(),
            score: cum_p,
        });
        total_nodes += 1;
        let cap_s = max_nodes_per_seq[bs].clamp(1, 16);
        if total_nodes < budget
            && nodes_per_seq[bs].len() < cap_s
            && (new_depth as usize) < max_depths[bs]
        {
            expand_fn(bs, new_depth as usize, tok, &mut cands_buf)?;
            for &(ctok, cp) in &cands_buf {
                frontiers[bs].push((cum_p * cp, new_idx, ctok));
            }
        }
    }

    let mut trees = Vec::with_capacity(n_seqs);
    for nodes in nodes_per_seq {
        let mut depths = [0i32; 16];
        let mut masks = [1u32; 16];
        for (i, n) in nodes.iter().enumerate() {
            depths[i] = n.depth as i32;
            masks[i] = n.anc_mask;
        }
        trees.push(DraftTree { nodes, depths, masks });
    }
    Ok(trees)
}

/// Env-gated toggle for Research 6.2 (Graft / Suffix-Retrieval into the 16-row DDTree).
/// Default enabled (`true`); set `GLIMMER_SUFFIX_DRAFT=0` for controlled A/B benchmarking.
#[inline]
pub fn suffix_draft_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("GLIMMER_SUFFIX_DRAFT")
            .map(|v| !(v == "0" || v.eq_ignore_ascii_case("false")))
            .unwrap_or(true)
    })
}

/// Token IDs from here up are control tokens or image placeholders, not text. They are never
/// proposed as copied text: a placeholder has no embedding outside the prompt it came from.
const FIRST_NON_TEXT_ID: u32 = 200_000;

/// Find earlier text that matches the end of `history` + `next_tok`, and return
/// `(match_len, the tokens that followed it)`, at most `max_len` of them.
///
/// Searches the last 32,768 tokens on the CPU. The longest usable match wins, then the most recent.
/// How long a match must be depends on where it is: DFlash 2 already attends to the last 2,048
/// tokens, so a nearby match must be strong (12 tokens) to be worth evicting its proposals. Further
/// back the drafter can't see the text, so 6 tokens are enough.
pub fn find_suffix_continuation(
    history: &[u32],
    next_tok: u32,
    max_len: usize,
) -> Option<(usize, Vec<u32>)> {
    const WINDOW: usize = 32_768;
    const DRAFTER_WINDOW: usize = 2048;
    let n = history.len();
    if n < 8 || max_len == 0 {
        return None;
    }
    let start = n.saturating_sub(WINDOW);
    let tail = [history[n - 3], history[n - 2], history[n - 1], next_tok];

    let mut best: Option<(usize, usize)> = None;
    // `pos` is where the match ends, i.e. an earlier copy of `next_tok`.
    for pos in (start + 3..n - 1).rev() {
        if history[pos] != next_tok || history[pos - 3..=pos] != tail {
            continue;
        }
        let max_back = (pos - start).min(31);
        let mlen = (4..=max_back).find(|&k| history[pos - k] != history[n - k]).unwrap_or(max_back + 1);
        let required = if n - pos > DRAFTER_WINDOW { 6 } else { 12 };
        if mlen < required
            || best.is_some_and(|(len, _)| mlen <= len)
            || history[pos + 1] >= FIRST_NON_TEXT_ID
        {
            continue;
        }
        best = Some((mlen, pos));
        if mlen >= 24 {
            break; // already a very strong exact match
        }
    }
    let (mlen, pos) = best?;
    let chain = history[pos + 1..]
        .iter()
        .copied()
        .take(max_len)
        .take_while(|&t| t < FIRST_NON_TEXT_ID)
        .collect();
    Some((mlen, chain))
}

/// A tree of `root` and `n - 1` more nodes that fill its rows. The root lists no children, so none of them can be
/// accepted, whatever the model chooses. For checks.
pub(crate) fn root_and_filler(root: u32, n: usize) -> DraftTree {
    let mut tree = DraftTree { nodes: Vec::with_capacity(n), depths: [0; 16], masks: [1; 16] };
    for j in 0..n {
        let (parent, depth) = if j == 0 { (-1, 0) } else { (0, 1) };
        (tree.depths[j], tree.masks[j]) = (depth as i32, 1 | 1 << j);
        tree.nodes.push(DraftTreeNode { token: root, parent, depth, anc_mask: 1 | 1 << j, children: Vec::new(), score: 1.0 });
    }
    tree
}

/// Losslessly graft a retrieved suffix continuation chain into a DDTree of at most `max_nodes` nodes
/// (Research 6.2). The caller has reserved cache pages for exactly that many rows, so the tree must
/// not grow past it.
/// Walks any prefix already present in `tree`, then appends remaining retrieved tokens (evicting only
/// the lowest-probability unprotected leaves when `tree` is full) and re-normalizes topological order,
/// `children`, `depths[16]`, and `anc_mask[16]`. Returns number of newly grafted nodes.
pub fn graft_suffix_into_tree(
    tree: &mut DraftTree,
    chain: &[u32],
    match_len: usize,
    max_nodes: usize,
) -> usize {
    let max_nodes = max_nodes.min(16);
    if tree.nodes.is_empty() || tree.nodes.len() > max_nodes || chain.is_empty() || match_len < 6 {
        return 0;
    }

    // 1. Walk existing tree along `chain` as far as already present
    let mut cur = 0usize;
    let mut matched = 0usize;
    let mut protected_nodes = vec![0usize];
    // Always retain DFlash's primary depth-1 branch so an edit/divergence point never loses its
    // neural top-1 proposal in the same 16-row verify pass (`1 root + 1 top-1 + 14 grafted = 16`).
    if tree.nodes.len() > 1 && tree.nodes[1].parent == 0 {
        protected_nodes.push(1usize);
    }
    while matched < chain.len() {
        let tok = chain[matched];
        if let Some(&child) = tree.nodes[cur].children.iter().find(|&&c| tree.nodes[c].token == tok) {
            cur = child;
            protected_nodes.push(cur);
            matched += 1;
        } else {
            break;
        }
    }
    if matched >= chain.len() {
        return 0;
    }

    let remaining = &chain[matched..];
    let max_graft = if match_len >= 10 { 14usize } else { 6usize };
    let want = remaining.len().min(max_graft);
    let max_evict_score = if match_len >= 10 { 0.85f32 } else { 0.35f32 };

    // Work on a mutable parent/token/score list, then rebuild clean topological DraftTree at the end.
    #[derive(Clone)]
    struct TempNode {
        token: u32,
        parent: i32,
        score: f32,
        alive: bool,
        protected: bool,
    }
    let mut tmp: Vec<TempNode> = tree
        .nodes
        .iter()
        .enumerate()
        .map(|(i, n)| TempNode {
            token: n.token,
            parent: n.parent,
            score: n.score,
            alive: true,
            protected: protected_nodes.contains(&i),
        })
        .collect();

    let mut alive_count = tmp.len();
    let mut cur_tmp = cur;
    let mut grafted = 0usize;

    for &tok in &remaining[..want] {
        // Avoid adding a duplicate sibling token under `cur_tmp`
        if tmp.iter().any(|n| n.alive && n.parent == cur_tmp as i32 && n.token == tok) {
            break;
        }
        if alive_count >= max_nodes {
            // Find lowest-score unprotected alive leaf node
            let mut has_child = vec![false; tmp.len()];
            for n in &tmp {
                if n.alive && n.parent >= 0 {
                    has_child[n.parent as usize] = true;
                }
            }
            let victim = tmp
                .iter()
                .enumerate()
                .filter(|(i, n)| n.alive && !n.protected && !has_child[*i] && n.score < max_evict_score)
                .min_by(|(_, a), (_, b)| a.score.total_cmp(&b.score))
                .map(|(i, _)| i);
            let Some(v_idx) = victim else { break };
            tmp[v_idx].alive = false;
            alive_count -= 1;
        }
        let new_idx = tmp.len();
        tmp.push(TempNode {
            token: tok,
            parent: cur_tmp as i32,
            score: 0.99,
            alive: true,
            protected: true,
        });
        cur_tmp = new_idx;
        alive_count += 1;
        grafted += 1;
    }

    if grafted == 0 {
        return 0;
    }

    // 2. Rebuild topological order via BFS from root 0 (`parent < node_idx` guaranteed!)
    let mut old_to_new: Vec<Option<usize>> = vec![None; tmp.len()];
    let mut queue = std::collections::VecDeque::new();
    let mut new_nodes: Vec<DraftTreeNode> = Vec::with_capacity(alive_count);

    old_to_new[0] = Some(0);
    new_nodes.push(DraftTreeNode {
        token: tmp[0].token,
        parent: -1,
        depth: 0,
        anc_mask: 1u32,
        children: Vec::new(),
        score: tmp[0].score,
    });
    queue.push_back(0usize);

    while let Some(old_p) = queue.pop_front() {
        let new_p = old_to_new[old_p].unwrap();
        for (old_c, tn) in tmp.iter().enumerate() {
            if tn.alive && tn.parent == old_p as i32 && old_to_new[old_c].is_none() {
                let new_c = new_nodes.len();
                debug_assert!(new_c < max_nodes);
                let depth = new_nodes[new_p].depth + 1;
                let anc_mask = new_nodes[new_p].anc_mask | (1u32 << new_c);
                new_nodes[new_p].children.push(new_c);
                new_nodes.push(DraftTreeNode {
                    token: tn.token,
                    parent: new_p as i32,
                    depth,
                    anc_mask,
                    children: Vec::new(),
                    score: tn.score,
                });
                old_to_new[old_c] = Some(new_c);
                queue.push_back(old_c);
            }
        }
    }

    let mut depths = [0i32; 16];
    let mut masks = [1u32; 16];
    for (i, n) in new_nodes.iter().enumerate() {
        depths[i] = n.depth as i32;
        masks[i] = n.anc_mask;
    }
    tree.nodes = new_nodes;
    tree.depths = depths;
    tree.masks = masks;
    grafted
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_files::{Dir, Gguf, Meta, Tensor, F16, F32};

    fn hparams() -> ModelHparams {
        ModelHparams {
            n_layers: 52, d_model: 6656, d_ff: 19968, n_q_heads: 32, n_kv_heads: 2, head_dim: 128, vocab_size: 202_048,
            rope_base: 5e5, rms_eps: 1e-5, post_norm_eps: 1e-8, logit_scale: 0.196, logit_softcap: 20.0,
            swa_window: 2048, swa_pattern: Vec::new(), packed_head: true,
        }
    }

    /// The tensor list of a drafter with this shape, as its file would describe it.
    fn tensor_list(shape: &DrafterShape) -> HashMap<String, GgufTensorInfo> {
        let mut all = shape.tensors();
        for il in 0..shape.n_layers {
            all.push((format!("blk.{il}.attn_conv_base"), vec![shape.d_model, 2, 2]));
            all.push((format!("blk.{il}.ffn_conv_base"), vec![shape.d_model, 2, 2]));
        }
        for table in ["selector_predecessor.weight", "selector_successor.weight"] {
            all.push((table.to_string(), vec![shape.rank, 202_048]));
        }
        all.into_iter()
            .map(|(name, dims)| {
                let dims = dims.into_iter().map(|d| d as u64).collect();
                (name.clone(), GgufTensorInfo { name, dims, dtype: GgmlType::F16, offset: 0 })
            })
            .collect()
    }

    #[test]
    fn hotter_replies_get_wider_draft_trees() {
        let scale = 0.196_116;
        let at = |t| tree_sharpness(t, scale);
        assert_eq!((at(0.0), at(0.01), at(0.3)), (0.5, 0.7, 0.7));
        assert!((at(0.6) - 0.6537).abs() < 1e-3 && (at(1.0) - 0.3922).abs() < 1e-3 && (at(2.0) - 0.1961).abs() < 1e-3);
    }

    #[test]
    fn drafts_for_any_number_of_replies_fit_into_one_pass() {
        assert_eq!((2..=MAX_DFLASH_SLOTS).map(draft_depth).collect::<Vec<_>>(), [7, 4, 3, 2, 1, 1, 1]);
        assert!((2..=MAX_DFLASH_SLOTS).all(|n| n * (draft_depth(n) + 1) <= 16));
    }

    #[test]
    fn an_unusable_drafter_is_refused_before_it_is_loaded() {
        let target = hparams();
        let good = DrafterShape::read(&HashMap::new(), &target).unwrap();
        assert_eq!((good.conv_groups, good.rank, good.target_layers.len()), (416, 256, 5));
        good.check_tensors(&tensor_list(&good), target.vocab_size).unwrap();
        let read = |key: &str, value: GgufValue| DrafterShape::read(&HashMap::from([(key.to_string(), value)]), &target);
        // Still fine: another number of layers and taps, a smaller selector.
        for (key, value) in [
            ("dflash.block_count", GgufValue::U32(3)),
            ("dflash.selector_rank", GgufValue::U32(128)),
            ("dflash.conv_group_size", GgufValue::I32(32)),
            ("dflash.target_layers", GgufValue::I32Array(vec![0, 51])),
        ] {
            let shape = read(key, value).unwrap_or_else(|e| panic!("{key}: {e}"));
            shape.check_tensors(&tensor_list(&shape), target.vocab_size).unwrap();
        }
        for (key, value) in [
            ("dflash.conv_group_size", GgufValue::U32(0)),
            ("dflash.conv_group_size", GgufValue::U32(17)),
            ("dflash.selector_rank", GgufValue::U32(257)),
            ("dflash.selector_rank", GgufValue::U32(0)),
            ("dflash.selector_rank", GgufValue::I32(-1)),
            ("dflash.block_count", GgufValue::U32(0)),
            ("dflash.block_count", GgufValue::Str("5".into())),
            ("dflash.embedding_length", GgufValue::U32(4096)),
            ("dflash.attention.head_count", GgufValue::U32(16)),
            ("dflash.attention.head_count_kv", GgufValue::U32(4)),
            ("dflash.attention.sliding_window", GgufValue::U32(4096)),
            ("dflash.target_layers", GgufValue::I32Array(vec![2, 14, 26, 38, 52])),
            ("dflash.target_layers", GgufValue::I32Array(vec![2, 2])),
            ("dflash.target_layers", GgufValue::I32Array(vec![-1, 2])),
            ("dflash.target_layers", GgufValue::I32Array(vec![])),
            ("dflash.target_layers", GgufValue::SkippedArray(5)),
            ("dflash.rope.freq_base", GgufValue::F32(f32::NAN)),
            ("tokenizer.ggml.mask_token_id", GgufValue::U32(202_048)),
        ] {
            let what = format!("{key} = {value:?}");
            let err = read(key, value).err().unwrap_or_else(|| panic!("{what} was accepted")).to_string();
            assert!(err.contains(key.rsplit('.').next().unwrap()) || err.contains("layers") || err.contains("mask"), "{what}: {err}");
        }
        // Every single tensor is checked, also if the metadata is fine.
        let list = tensor_list(&good);
        for name in list.keys() {
            let mut missing = list.clone();
            missing.remove(name);
            assert!(good.check_tensors(&missing, target.vocab_size).is_err(), "{name} missing");
            let mut short = list.clone();
            *short.get_mut(name).unwrap().dims.last_mut().unwrap() -= 1;
            let err = good.check_tensors(&short, target.vocab_size).expect_err(name).to_string();
            assert!(err.contains(name.as_str()) && err.contains("expected"), "{err}");
        }
        // Matching tables of a rank that the metadata doesn't mention.
        let mut wide = list.clone();
        for table in ["selector_predecessor.weight", "selector_successor.weight"] {
            wide.get_mut(table).unwrap().dims[0] = 257;
        }
        assert!(good.check_tensors(&wide, target.vocab_size).is_err());
    }

    /// A drafter file of the real size, with the formats of the real one.
    fn drafter_file(shape: &DrafterShape) -> Gguf {
        let mut file = Gguf::default();
        file.set("general.architecture", Meta::Text("dflash"));
        file.set("dflash.attention.sliding_window_pattern", Meta::Bools(vec![true; shape.n_layers]));
        file.set("dflash.target_layers", Meta::Ints(shape.target_layers.iter().map(|&l| l as i32).collect()));
        let mut all: Vec<_> = tensor_list(shape).into_values().collect();
        all.sort_by(|a, b| a.name.cmp(&b.name));
        file.tensors = all.into_iter().map(|t| {
            let dims: Vec<usize> = t.dims.iter().map(|&d| d as usize).collect();
            let dtype = match () {
                _ if dims.len() == 1 || t.name.ends_with("_base") => F32,
                _ if t.name.starts_with("selector") => 30,
                _ if t.name.contains(".ffn_") && !t.name.contains("conv") => 11,
                _ => 12,
            };
            Tensor { name: t.name, dims, dtype }
        }).collect();
        file
    }

    #[test]
    fn a_pass_fits_into_the_scratch_of_the_smallest_chunk() {
        let shape = DrafterShape::read(&HashMap::new(), &hparams()).unwrap();
        let rows = |width: usize| shape.block_size * width * 2;
        for (chunk, taps) in [(32, 1), (32, 2), (57, 1), (512, 1), (512, 5)] {
            let bytes = input_scratch_bytes(chunk, taps, shape.d_model);
            assert!(bytes >= chunk * taps * shape.d_model * 2, "a chunk of {chunk}, {taps} layers");
            assert!(rows(shape.d_model) <= 256 * 1024 && 2 * 256 * 1024 + rows(shape.d_model) <= bytes, "three at once");
            assert!(rows(shape.d_ff) <= bytes && rows(taps * shape.d_model) <= bytes, "the widest alone");
        }
        assert_eq!(input_scratch_bytes(512, 5, 6656), 34_078_720, "unchanged for the real drafter");
    }

    #[test]
    fn a_drafter_file_is_checked_to_its_end() {
        let (dir, target) = (Dir::new("drafter"), hparams());
        let path = dir.0.join("dflash.gguf");
        let open = |file: &Gguf| {
            file.write(&path);
            GgufFile::open(&path).and_then(|g| DrafterShape::of(&g, &target))
        };
        let shape = DrafterShape::read(&HashMap::new(), &target).unwrap();
        let good = drafter_file(&shape);
        assert_eq!(open(&good).unwrap().target_layers, [2, 14, 26, 38, 50]);
        let other = ModelHparams { packed_head: false, ..hparams() };
        assert!(DrafterShape::read(&HashMap::new(), &other).err().unwrap().to_string().contains("output.weight"));
        let refused = |change: &dyn Fn(&mut Gguf), parts: &[&str]| {
            let mut bad = good.clone();
            change(&mut bad);
            let err = format!("{:#}", open(&bad).err().unwrap_or_else(|| panic!("accepted, expected {parts:?}")));
            assert!(parts.iter().all(|p| err.contains(p)), "{err}\nexpected {parts:?}");
        };
        refused(&|f| f.set("general.architecture", Meta::Text("clip")), &["for clip"]);
        refused(&|f| f.set("dflash.conv_kernel_size", Meta::Int(3)), &["conv_kernel_size is 3"]);
        refused(&|f| f.set("dflash.attention.value_length", Meta::Int(64)), &["value_length is 64"]);
        refused(&|f| f.set("dflash.attention.causal", Meta::Int(1)), &["causal"]);
        refused(&|f| f.set("dflash.attention.sliding_window_pattern", Meta::Bools(vec![true, true, false, true, true])), &["sliding_window_pattern"]);
        refused(&|f| f.set("dflash.attention.sliding_window_pattern", Meta::Bools(vec![true; 4])), &["sliding_window_pattern"]);
        refused(&|f| f.set("dflash.target_layers", Meta::Ints(vec![2, 14, 26, 38])), &["fc.weight"]);
        // The selector's tables are read on the CPU, row by row, while drafting.
        for table in ["selector_predecessor.weight", "selector_successor.weight"] {
            for dtype in [2, 8, 99] {
                refused(&|f| f.tensor(table).dtype = dtype, &[table, "unsupported type"]);
            }
            refused(&|f| f.tensor(table).dims[1] = 202_047, &[table, "202048 tokens"]);
            refused(&|f| f.tensor(table).dims[0] = 257, &[table, "257"]);
        }
        refused(&|f| f.tensor("blk.4.ffn_conv_base").dtype = 8, &["blk.4.ffn_conv_base", "unsupported type"]);
        refused(&|f| f.tensor("fc.weight").dtype = 99, &["fc.weight", "unsupported type"]);
        refused(&|f| f.cut = 1, &["out of bounds"]);
        // A selector of another rank is fine, but 4-bit rows come in groups of 8.
        let odd = |rank: usize, dtype: u32| {
            let mut file = good.clone();
            file.set("dflash.selector_rank", Meta::Int(rank as u32));
            for table in ["selector_predecessor.weight", "selector_successor.weight"] { file.tensor(table).dims[0] = rank; }
            file.tensor("selector_hidden.weight").dims[1] = rank;
            file.tensor("selector_hidden.weight").dtype = dtype;
            open(&file).map(|s| s.rank).map_err(|e| format!("{e:#}"))
        };
        assert_eq!((odd(100, F16), odd(96, 12)), (Ok(100), Ok(96)));
        assert!(odd(100, 12).unwrap_err().contains("multiple of 8"));
    }

    #[test]
    fn joint_tree_allocator_fills_all_16_rows_at_b3_and_donates_from_cooldown() {
        // Case 1: B=3 all active (max_depths=4) -> reclaims wasted 16th row (total == 16!).
        let trees = allocate_joint_trees(
            &[10, 20, 30],
            &[4, 4, 4],
            &[14, 14, 14],
            16,
            4,
            0.0,
            |seq, depth, _parent, out| {
                out.clear();
                let base = (seq as u32) * 1000 + (depth as u32) * 10;
                // Seq 0 is higher confidence than seq 1 & 2, so it should claim the 16th row!
                let p0 = if seq == 0 { 0.85 } else { 0.65 };
                out.push((base + 1, p0));
                out.push((base + 2, 0.20));
                out.push((base + 3, 0.10));
                Ok(())
            },
        )
        .unwrap();
        let total: usize = trees.iter().map(|t| t.nodes.len()).sum();
        assert_eq!(total, 16, "B=3 joint allocator must fill all 16/16 rows");
        assert!(trees[0].nodes.len() >= 6, "higher-confidence seq 0 should receive extra rows");
        assert!(trees.iter().all(|t| t.nodes.len() >= 2), "fairness floor guarantees >=1 draft per eligible seq");

        // Case 2: B=3 with seq 2 in cooldown / near-EOS (max_depth = 0) -> seq 2 gets 1 row, seq 0 & 1 split 15!
        let trees_asym = allocate_joint_trees(
            &[10, 20, 30],
            &[4, 4, 0],
            &[14, 14, 1],
            16,
            4,
            0.0,
            |seq, depth, _parent, out| {
                out.clear();
                let base = (seq as u32) * 1000 + (depth as u32) * 10;
                out.push((base + 1, 0.70));
                out.push((base + 2, 0.20));
                out.push((base + 3, 0.07));
                out.push((base + 4, 0.03));
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(trees_asym[2].nodes.len(), 1, "cooldown/near-EOS seq gets root only");
        assert_eq!(
            trees_asym[0].nodes.len() + trees_asym[1].nodes.len(),
            15,
            "active seqs must receive all 15 donated rows"
        );
        // Verify topological parent < child invariant and anc_mask correctness on every tree.
        for t in &trees_asym {
            for (idx, n) in t.nodes.iter().enumerate() {
                if idx == 0 {
                    assert_eq!(n.parent, -1);
                    assert_eq!(n.anc_mask, 1);
                } else {
                    assert!(n.parent >= 0 && (n.parent as usize) < idx);
                    assert_eq!(n.anc_mask, t.nodes[n.parent as usize].anc_mask | (1u32 << idx));
                }
            }
        }
    }

    #[test]
    fn suffix_retrieval_and_graft_preserve_tree_invariants_and_inject_missing_tokens() {
        // 1. Short inside-SWA boilerplate match (8 tokens < 12) must NOT trigger spurious grafting.
        let mut short_hist: Vec<u32> = vec![10, 11, 12, 13, 14, 15, 16, 17, 501, 502, 503];
        short_hist.extend_from_slice(&[99, 98, 10, 11, 12, 13, 14, 15, 16]);
        assert!(
            find_suffix_continuation(&short_hist, 17, 5).is_none(),
            "short <12-token match inside DFlash 2048-tok SWA must not evict neural branches"
        );

        // 2. Outside-SWA match (>2048 tokens ago, 8 tokens >= 6) MUST retrieve exact continuation.
        let mut far_hist: Vec<u32> = vec![10, 11, 12, 13, 14, 15, 16, 17, 501, 502, 503, 504, 505];
        far_hist.extend((0..2200u32).map(|i| 10_000 + i));
        far_hist.extend_from_slice(&[10, 11, 12, 13, 14, 15, 16]);
        let (far_mlen, far_chain) =
            find_suffix_continuation(&far_hist, 17, 5).expect("must find 8-token match outside SWA");
        assert_eq!(far_mlen, 8);
        assert_eq!(far_chain, vec![501, 502, 503, 504, 505]);

        // 3. Strong >= 12-token inside-SWA exact copy MUST retrieve & graft cleanly.
        let mut hist: Vec<u32> = vec![10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 501, 502, 503, 504, 505];
        hist.extend_from_slice(&[99, 98, 97, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]);
        let (mlen, chain) = find_suffix_continuation(&hist, 21, 5).expect("must find 12-token suffix match");
        assert_eq!(mlen, 12);
        assert_eq!(chain, vec![501, 502, 503, 504, 505]);

        // Build a full 16-node DDTree whose low-score leaves do NOT include 501..505
        let mut nodes = Vec::new();
        nodes.push(DraftTreeNode { token: 21, parent: -1, depth: 0, anc_mask: 1, children: vec![], score: 1.0 });
        for i in 1..16usize {
            let parent = if i <= 3 { 0 } else { (i - 1) / 3 };
            let depth = nodes[parent].depth + 1;
            let mask = nodes[parent].anc_mask | (1u32 << i);
            nodes[parent].children.push(i);
            nodes.push(DraftTreeNode {
                token: 800 + i as u32,
                parent: parent as i32,
                depth,
                anc_mask: mask,
                children: vec![],
                score: 0.90 / (i as f32 + 1.0),
            });
        }
        let mut tree = DraftTree { nodes, depths: [0; 16], masks: [1; 16] };
        let grafted = graft_suffix_into_tree(&mut tree, &chain, mlen, 16);
        assert_eq!(grafted, 5);
        assert_eq!(tree.nodes.len(), 16);

        // Verify grafted path 19 -> 501 -> 502 -> 503 -> 504 -> 505 exists and all tree invariants hold!
        let mut cur = 0usize;
        for &tok in &chain {
            let next = tree.nodes[cur]
                .children
                .iter()
                .copied()
                .find(|&c| tree.nodes[c].token == tok)
                .expect("grafted token must be reachable from root");
            cur = next;
        }
        for (idx, n) in tree.nodes.iter().enumerate() {
            assert_eq!(tree.depths[idx], n.depth as i32);
            assert_eq!(tree.masks[idx], n.anc_mask);
            if idx == 0 {
                assert_eq!(n.parent, -1);
                assert_eq!(n.anc_mask, 1);
            } else {
                assert!(n.parent >= 0 && (n.parent as usize) < idx);
                assert_eq!(n.anc_mask, tree.nodes[n.parent as usize].anc_mask | (1u32 << idx));
            }
        }
    }

    /// A straight chain of `drafts` low-confidence proposals under `root`.
    fn chain_tree(root: u32, drafts: usize) -> DraftTree {
        let mut tree = DraftTree { nodes: Vec::new(), depths: [0; 16], masks: [1; 16] };
        for i in 0..=drafts {
            let anc_mask = if i == 0 { 1 } else { tree.nodes[i - 1].anc_mask | 1 << i };
            if i > 0 {
                tree.nodes[i - 1].children.push(i);
            }
            (tree.depths[i], tree.masks[i]) = (i as i32, anc_mask);
            tree.nodes.push(DraftTreeNode {
                token: if i == 0 { root } else { 9000 + i as u32 },
                parent: i as i32 - 1,
                depth: i as u32,
                anc_mask,
                children: Vec::new(),
                score: 0.3,
            });
        }
        tree
    }

    #[test]
    fn suffix_graft_never_exceeds_the_reserved_rows() {
        let mut history: Vec<u32> = (100..160).collect();
        history.extend(500..520);
        history.extend(100..112);
        for offer in 1..=15usize {
            let (mlen, chain) = find_suffix_continuation(&history, 112, offer).unwrap();
            for drafted in 0..=offer {
                let mut tree = chain_tree(112, drafted);
                graft_suffix_into_tree(&mut tree, &chain, mlen, offer + 1);
                assert!(tree.nodes.len() <= offer + 1, "{} rows for offer {offer}", tree.nodes.len());
                assert!(tree.nodes.iter().all(|n| (n.depth as usize) < tree.nodes.len()));
            }
        }
    }

    #[test]
    fn suffix_match_stops_before_images() {
        // Text, then an image, then the same text again: only the image follows the match.
        let mut history: Vec<u32> = (1..30).collect();
        history.extend(200..212);
        history.extend((0..64).map(|i| 0x8000_0000u32 + i));
        history.extend(3000..3010);
        history.extend(200..211);
        assert!(find_suffix_continuation(&history, 211, 15).is_none());

        // With some text before the image, copy just that text.
        let mut history: Vec<u32> = (1..30).collect();
        history.extend(200..212);
        history.extend([70, 71]);
        history.extend((0..64).map(|i| 0x8000_0000u32 + i));
        history.extend(200..211);
        assert_eq!(find_suffix_continuation(&history, 211, 15), Some((12, vec![70, 71])));
    }

    #[test]
    fn a_weak_nearby_match_does_not_hide_a_usable_distant_one() {
        let mut history: Vec<u32> = vec![1, 2, 3, 4, 5, 6, 7, 8, 501, 502, 503];
        history.extend((0..2200u32).map(|i| 10_000 + i));
        history.extend([1, 2, 3, 4, 5, 6, 7, 8, 901, 902, 903]);
        history.extend((0..50u32).map(|i| 20_000 + i));
        history.extend([1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(find_suffix_continuation(&history, 8, 3), Some((8, vec![501, 502, 503])));
    }
}

#[test]
fn linear_cutoff_only_stops_after_the_complete_draw() {
    let mut state = 42;
    let mut rare = 0usize;
    for _ in 0..50_000 {
        let mut prob = 1.0;
        let first = sample_proposal(&[0.8, 0.0, 0.2], &mut prob, 0.3, &mut state).unwrap();
        assert_ne!(first, 1);
        let next = sample_proposal(&[1.0], &mut prob, 0.3, &mut state);
        assert_eq!(next.is_none(), first == 2);
        rare += usize::from(first == 2);
    }
    assert!(rare.abs_diff(10_000) < 500);
}
