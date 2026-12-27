use anyhow::{bail, ensure, Context, Result};
use glimmer_core::gguf::{GgufFile, GgufValue};
use glimmer_cuda::runtime::{
    rt_add_f32, rt_f16_linear_beta, rt_f16_linear_beta_off, rt_f16_linear_beta_xy_off,
    rt_f16_linear_precast_beta_off, rt_vit_add_bias_gelu_erf_off, rt_vit_add_bias_off,
    rt_vit_add_bias_residual_off, rt_vit_attn, rt_vit_avgpool_2x2, rt_vit_gather_rows,
    rt_vit_gelu_erf, rt_vit_layernorm, rt_vit_layernorm_off, rt_vit_pixel_shuffle,
    rt_vit_resize_patchify_rgb8, rt_vit_rope_2d, CublasHandle, CudaEvent, CudaStream, GpuBuf,
    PinnedHostBuf,
};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

static TMP_PATH_SEQ: AtomicU64 = AtomicU64::new(0);

/// Generate a collision-free temporary directory path unique across concurrent ingest workers.
fn unique_temp_dir(prefix: &str, hash: u64) -> PathBuf {
    let pid = std::process::id();
    let seq = TMP_PATH_SEQ.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("glimmer-{prefix}-{hash:016x}-{pid}-{seq}"))
}

/// Generate a collision-free temporary file path unique across concurrent ingest workers.
fn unique_temp_file(prefix: &str, hash: u64, ext: &str) -> PathBuf {
    let pid = std::process::id();
    let seq = TMP_PATH_SEQ.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("glimmer-{prefix}-{hash:016x}-{pid}-{seq}.{ext}"))
}

/// Bump whenever vision preprocessing or ViT math changes to invalidate cached embeddings & prefixes.
pub const VISION_ENCODER_REV: u32 = 2;

/// Fast deterministic 128-bit hash (two independent 64-bit FNV/SplitMix lanes) for media identity.
pub fn hash_bytes_128(bytes: &[u8]) -> u128 {
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h2: u64 = 0x8422_2325_cbf2_9ce4;
    for (idx, &b) in bytes.iter().enumerate() {
        h1 ^= b as u64;
        h1 = h1.wrapping_mul(0x0000_0100_0000_01b3);
        h2 ^= (b as u64).wrapping_add((idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        h2 = h2.rotate_left(13).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    }
    // Final SplitMix64 avalanche on both lanes
    let mix = |mut z: u64| -> u64 {
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    };
    ((mix(h1) as u128) << 64) | (mix(h2) as u128)
}

/// Ordered 128-bit identity covering encoder rev, pair mode, both frames, source dimensions,
/// target grid, token budget, and output token count.
#[allow(clippy::too_many_arguments)]
pub fn compute_media_identity(
    is_video_pair: bool,
    prev_hash: u128,
    cur_hash: u128,
    orig_w: u32,
    orig_h: u32,
    tw: usize,
    th: usize,
    max_tokens: usize,
    n_tokens: usize,
) -> u128 {
    let mut buf = Vec::with_capacity(72);
    buf.extend_from_slice(&VISION_ENCODER_REV.to_le_bytes());
    buf.push(u8::from(is_video_pair));
    buf.extend_from_slice(&prev_hash.to_le_bytes());
    buf.extend_from_slice(&cur_hash.to_le_bytes());
    buf.extend_from_slice(&orig_w.to_le_bytes());
    buf.extend_from_slice(&orig_h.to_le_bytes());
    buf.extend_from_slice(&(tw as u64).to_le_bytes());
    buf.extend_from_slice(&(th as u64).to_le_bytes());
    buf.extend_from_slice(&(max_tokens as u64).to_le_bytes());
    buf.extend_from_slice(&(n_tokens as u64).to_le_bytes());
    hash_bytes_128(&buf)
}

/// One encoded image or 2-frame video chunk, ready to splice into target prefill embeddings.
#[derive(Debug, Clone)]
pub struct EncodedMediaChunk {
    /// Timestamp in seconds (for video chunks; 0.0 for still images).
    pub time_s: f64,
    /// Number of projected vision tokens (`n_out`).
    pub n_tokens: usize,
    /// Shared immutable row-major `[n_tokens, 6656]` F32 embeddings in target LLM space (zero-copy across caches!).
    pub embeddings: Arc<Vec<f32>>,
    /// Deterministic 64-bit content hash (for logging/diagnostics).
    pub content_hash: u64,
    /// Full ordered 128-bit media identity (prev+cur frame, preprocess, grid, budget, pair mode, rev).
    pub identity: u128,
}

/// Reusable double-buffered pinned host staging + async DMA stream for 25 GB/s PCIe 4.0 x16 layer streaming.
struct AsyncVisionStreamer {
    copy_stream: CudaStream,
    pin_slots: [PinnedHostBuf; 2],
    ev_h2d_done: [CudaEvent; 2],
    ev_compute_done: [CudaEvent; 2],
    slot_stride_bytes: usize,
}

#[derive(Clone, Copy)]
struct PackedLayerOffsets {
    ln1_w: usize,
    ln1_b: usize,
    q_w: usize,
    q_b: usize,
    k_w: usize,
    k_b: usize,
    v_w: usize,
    v_b: usize,
    out_w: usize,
    out_b: usize,
    ln2_w: usize,
    ln2_b: usize,
    up_w: usize,
    up_b: usize,
    down_w: usize,
    down_b: usize,
    total_bytes: usize,
}

/// Muse Glimmer 1.5 GPU-Streamed Vision & Video Encoder (`mmproj-Muse-Glimmer-1.5-30B-f16.gguf`).
///
/// Keeps the 3.6 GB FP16 ViT weights mmap'd in host DDR4 RAM (**0.00 GiB permanent VRAM!**) and
/// double-buffers whole layers (~70.6 MiB) asynchronously over 25 GB/s PCIe 4.0 x16 into two ping-pong
/// halves of `engine.ws.ws_wtmp` (253.5 MiB) overlapped with sm_89 Tensor Core compute!
pub struct GlimmerVisionEncoder {
    gguf: GgufFile,
    streamer: Mutex<AsyncVisionStreamer>,
    pub n_layers: usize,
    pub d_vit: usize,
    pub d_ff: usize,
    pub n_heads: usize,
    pub patch_size: usize,
    pub n_merge: usize,
    pub sparse_factor: usize,
    pub video_pool_factor: usize,
    pub image_max_tokens: usize,
    pub video_max_frame_tokens: usize,
    pub video_max_frames: usize,
    pub proj_dim: usize,
    pub eps: f32,
    pub rope_base: f32,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    pub has_patch_embd_1: bool,
    pos_embd_f32: Vec<f32>,
    pos_grid_side: usize,
}

fn find_mmproj_gguf(model_dir: &Path) -> Option<PathBuf> {
    let entries = std::fs::read_dir(model_dir).ok()?;
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_file() {
            let name = entry.file_name().to_string_lossy().to_lowercase();
            if name.ends_with(".gguf") && name.contains("mmproj") {
                return Some(p);
            }
        }
    }
    None
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Exact replica of `muse_glimmer_grid_size` in llama.cpp `mtmd-image.cpp`.
pub fn muse_glimmer_grid_size(img_w: u32, img_h: u32, patch_hw: usize, max_tokens: usize) -> (usize, usize) {
    let mut i_nph = img_h as f64 / patch_hw as f64;
    let mut i_npw = img_w as f64 / patch_hw as f64;
    let ratio = if i_nph > 0.0 { i_npw / i_nph } else { 1.0 };
    if i_nph * i_npw > max_tokens as f64 {
        i_nph = (max_tokens as f64 / ratio).sqrt();
        i_npw = i_nph * ratio;
    }
    let hs = [i_nph.floor() as isize, i_nph.ceil() as isize];
    let ws = [i_npw.floor() as isize, i_npw.ceil() as isize];
    let target_ar = img_h as f64 / (img_w.max(1) as f64);

    let mut best_nph = -1isize;
    let mut best_npw = -1isize;
    let mut best_d = 0.0f64;
    for &nph in &hs {
        for &npw in &ws {
            if nph < 1 || npw < 1 || (nph * npw) as usize > max_tokens {
                continue;
            }
            let d = (nph as f64 / npw as f64 - target_ar).abs();
            let n_tok = nph * npw;
            let best_tok = best_nph * best_npw;
            if best_nph < 0 || d < best_d || ((d - best_d).abs() < 1e-12 && n_tok > best_tok) {
                best_nph = nph;
                best_npw = npw;
                best_d = d;
            }
        }
    }
    if best_nph < 0 {
        best_nph = (i_nph.round() as isize).max(1);
        best_npw = (i_npw.round() as isize).max(1);
    }
    (best_npw as usize * patch_hw, best_nph as usize * patch_hw)
}

/// Bilinear interpolation matching PyTorch `align_corners=False` / `GGML_SCALE_MODE_BILINEAR`.
fn bilinear_resize_pos_embd(
    src: &[f32],
    src_side: usize,
    dst_w: usize,
    dst_h: usize,
    dim: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; dst_h * dst_w * dim];
    let sf_w = dst_w as f32 / src_side as f32;
    let sf_h = dst_h as f32 / src_side as f32;
    let max_idx = (src_side - 1) as isize;

    for dy in 0..dst_h {
        let sy = ((dy as f32) + 0.5) / sf_h - 0.5;
        let y0_raw = sy.floor() as isize;
        let wy = sy - y0_raw as f32;
        let y0 = y0_raw.clamp(0, max_idx) as usize;
        let y1 = (y0_raw + 1).clamp(0, max_idx) as usize;

        for dx in 0..dst_w {
            let sx = ((dx as f32) + 0.5) / sf_w - 0.5;
            let x0_raw = sx.floor() as isize;
            let wx = sx - x0_raw as f32;
            let x0 = x0_raw.clamp(0, max_idx) as usize;
            let x1 = (x0_raw + 1).clamp(0, max_idx) as usize;

            let w00 = (1.0 - wy) * (1.0 - wx);
            let w01 = (1.0 - wy) * wx;
            let w10 = wy * (1.0 - wx);
            let w11 = wy * wx;

            let r00 = &src[(y0 * src_side + x0) * dim..(y0 * src_side + x0 + 1) * dim];
            let r01 = &src[(y0 * src_side + x1) * dim..(y0 * src_side + x1 + 1) * dim];
            let r10 = &src[(y1 * src_side + x0) * dim..(y1 * src_side + x0 + 1) * dim];
            let r11 = &src[(y1 * src_side + x1) * dim..(y1 * src_side + x1 + 1) * dim];
            let dst_row = &mut out[(dy * dst_w + dx) * dim..(dy * dst_w + dx + 1) * dim];

            for c in 0..dim {
                dst_row[c] = w00 * r00[c] + w01 * r01[c] + w10 * r10[c] + w11 * r11[c];
            }
        }
    }
    out
}

/// Extract `[grid_h * grid_w, 3 * 14 * 14]` normalized patches in `[c, ky, kx]` order from RGB8 buffer.
fn extract_rgb_patches(
    rgb: &[u8],
    w: usize,
    h: usize,
    patch: usize,
    mean: [f32; 3],
    std: [f32; 3],
) -> Vec<f32> {
    let gw = w / patch;
    let gh = h / patch;
    let p_area = patch * patch;
    let p_dim = 3 * p_area;
    let mut out = vec![0.0f32; gh * gw * p_dim];
    let inv_std = [1.0 / (255.0 * std[0]), 1.0 / (255.0 * std[1]), 1.0 / (255.0 * std[2])];
    let shift = [mean[0] / std[0], mean[1] / std[1], mean[2] / std[2]];

    for py in 0..gh {
        for px in 0..gw {
            let row = &mut out[(py * gw + px) * p_dim..(py * gw + px + 1) * p_dim];
            for ky in 0..patch {
                let y = py * patch + ky;
                let row_px_base = (y * w + px * patch) * 3;
                for kx in 0..patch {
                    let p_off = row_px_base + kx * 3;
                    let k_idx = ky * patch + kx;
                    row[k_idx] = rgb[p_off] as f32 * inv_std[0] - shift[0];
                    row[p_area + k_idx] = rgb[p_off + 1] as f32 * inv_std[1] - shift[1];
                    row[2 * p_area + k_idx] = rgb[p_off + 2] as f32 * inv_std[2] - shift[2];
                }
            }
        }
    }
    out
}

impl GlimmerVisionEncoder {
    pub fn try_load(model_dir: &Path) -> Result<Option<Self>> {
        let Some(path) = find_mmproj_gguf(model_dir) else {
            return Ok(None);
        };
        let t0 = Instant::now();
        let gguf = GgufFile::open(&path)?;

        let get_u32 = |k: &str, fb: usize| -> usize {
            match gguf.kv.get(k) {
                Some(GgufValue::U32(v)) => *v as usize,
                Some(GgufValue::I32(v)) => *v as usize,
                _ => fb,
            }
        };
        let get_f32 = |k: &str, fb: f32| -> f32 {
            match gguf.kv.get(k) {
                Some(GgufValue::F32(v)) => *v,
                Some(GgufValue::F64(v)) => *v as f32,
                _ => fb,
            }
        };

        let n_layers = get_u32("clip.vision.block_count", 50);
        let d_vit = get_u32("clip.vision.embedding_length", 1536);
        let d_ff = get_u32("clip.vision.feed_forward_length", 8960);
        let n_heads = get_u32("clip.vision.attention.head_count", 16);
        let patch_size = get_u32("clip.vision.patch_size", 14);
        let n_merge = get_u32("clip.vision.spatial_merge_size", 2);
        let proj_dim = get_u32("clip.vision.projection_dim", 6656);
        let eps = get_f32("clip.vision.attention.layer_norm_epsilon", 1e-5);
        let has_patch_embd_1 = gguf.tensors.contains_key("v.patch_embd.weight.1");

        let pos_embd_f32 = gguf.read_f32_vec("v.position_embd.weight")?;
        let pos_n = pos_embd_f32.len() / d_vit;
        let pos_grid_side = (pos_n as f64).sqrt().round() as usize;
        ensure!(
            pos_grid_side * pos_grid_side == pos_n,
            "unexpected position_embd size {pos_n}"
        );

        // Allocate 2x pinned host staging buffers (~75 MiB each in DDR4) + async copy stream + events
        let slot_stride_bytes = ((4 * d_vit * d_vit * 2 + 2 * d_vit * d_ff * 2 + (9 * d_vit + d_ff) * 4 + 65536) + 4095) & !4095;
        let streamer = AsyncVisionStreamer {
            copy_stream: CudaStream::new()?,
            pin_slots: [PinnedHostBuf::alloc(slot_stride_bytes)?, PinnedHostBuf::alloc(slot_stride_bytes)?],
            ev_h2d_done: [CudaEvent::new()?, CudaEvent::new()?],
            ev_compute_done: [CudaEvent::new()?, CudaEvent::new()?],
            slot_stride_bytes,
        };

        eprintln!(
            "[glimmer-runtime] Loaded Muse Glimmer 1.5 Vision/Video encoder ({n_layers}L ViT, d={d_vit}, ff={d_ff}, patch={patch_size}, pos={}x{}, pt2={has_patch_embd_1}) in {:.2}s | 0.00 GiB permanent VRAM (2x {:.1} MiB pinned async PCIe double-buffer)",
            pos_grid_side,
            pos_grid_side,
            t0.elapsed().as_secs_f64(),
            slot_stride_bytes as f64 / (1024.0 * 1024.0)
        );

        Ok(Some(Self {
            gguf,
            streamer: Mutex::new(streamer),
            n_layers,
            d_vit,
            d_ff,
            n_heads,
            patch_size,
            n_merge,
            sparse_factor: 4,
            video_pool_factor: 2,
            image_max_tokens: 4096, // max native 64x64 merged tokens (~1792x1792 / ~185 DPI Letter OCR!)
            video_max_frame_tokens: 256,
            video_max_frames: 600,
            proj_dim,
            eps,
            rope_base: 10_000.0,
            image_mean: [0.5, 0.5, 0.5],
            image_std: [0.5, 0.5, 0.5],
            has_patch_embd_1,
            pos_embd_f32,
            pos_grid_side,
        }))
    }

    fn upload_f16_tensor(&self, name: &str, dst_w: &GpuBuf, stream: &CudaStream) -> Result<()> {
        let (_info, raw) = self.gguf.tensor_bytes(name)?;
        ensure!(
            raw.len() <= dst_w.len_bytes(),
            "vision tensor {name} ({} bytes) exceeds ws_wtmp ({} bytes)",
            raw.len(),
            dst_w.len_bytes()
        );
        dst_w.copy_from_host(raw, stream)
    }

    fn upload_f32_tensor(&self, name: &str, dst: &GpuBuf, stream: &CudaStream) -> Result<()> {
        let (_info, raw) = self.gguf.tensor_bytes(name)?;
        ensure!(
            raw.len() <= dst.len_bytes(),
            "vision f32 tensor {name} ({} bytes) exceeds scratch ({} bytes)",
            raw.len(),
            dst.len_bytes()
        );
        dst.copy_from_host(raw, stream)
    }

    /// Pack ALL 16 tensors of ViT layer `il` (6 FP16 weight matrices + 10 FP32 norm/bias vectors)
    /// into a single contiguous 256-byte-aligned pinned host buffer using parallel memcpy for full DDR4 BW!
    fn pack_layer_into_pinned(&self, il: usize, pin: &mut PinnedHostBuf) -> Result<PackedLayerOffsets> {
        let names = [
            format!("v.blk.{il}.ln1.weight"),
            format!("v.blk.{il}.ln1.bias"),
            format!("v.blk.{il}.attn_q.weight"),
            format!("v.blk.{il}.attn_q.bias"),
            format!("v.blk.{il}.attn_k.weight"),
            format!("v.blk.{il}.attn_k.bias"),
            format!("v.blk.{il}.attn_v.weight"),
            format!("v.blk.{il}.attn_v.bias"),
            format!("v.blk.{il}.attn_out.weight"),
            format!("v.blk.{il}.attn_out.bias"),
            format!("v.blk.{il}.ln2.weight"),
            format!("v.blk.{il}.ln2.bias"),
            format!("v.blk.{il}.ffn_up.weight"),
            format!("v.blk.{il}.ffn_up.bias"),
            format!("v.blk.{il}.ffn_down.weight"),
            format!("v.blk.{il}.ffn_down.bias"),
        ];
        let mut raws: Vec<&[u8]> = Vec::with_capacity(16);
        let mut offs = [0usize; 16];
        let mut cursor = 0usize;
        let dst = pin.as_mut_slice();
        for (i, name) in names.iter().enumerate() {
            cursor = (cursor + 255) & !255;
            let (_info, raw) = self.gguf.tensor_bytes(name)?;
            ensure!(
                cursor + raw.len() <= dst.len(),
                "packed ViT layer {il} ({} bytes) exceeds pinned slot ({} bytes)",
                cursor + raw.len(),
                dst.len()
            );
            offs[i] = cursor;
            raws.push(raw);
            cursor += raw.len();
        }
        let total_bytes = (cursor + 255) & !255;

        // Parallel copy across 4 threads saturates DDR4 memory bandwidth (~1.5 ms for 70.6 MiB!)
        let dst_addr = dst.as_mut_ptr() as usize;
        std::thread::scope(|s| {
            // Large tensors (ffn_up=12, ffn_down=14 = 26.25 MiB each) get dedicated threads; rest share 2 threads!
            let up_raw = raws[12];
            let up_off = offs[12];
            let down_raw = raws[14];
            let down_off = offs[14];
            s.spawn(move || unsafe {
                std::ptr::copy_nonoverlapping(up_raw.as_ptr(), (dst_addr + up_off) as *mut u8, up_raw.len());
            });
            s.spawn(move || unsafe {
                std::ptr::copy_nonoverlapping(down_raw.as_ptr(), (dst_addr + down_off) as *mut u8, down_raw.len());
            });
            for i in 0..16 {
                if i == 12 || i == 14 { continue; }
                let raw = raws[i];
                let off = offs[i];
                unsafe {
                    std::ptr::copy_nonoverlapping(raw.as_ptr(), (dst_addr + off) as *mut u8, raw.len());
                }
            }
        });

        Ok(PackedLayerOffsets {
            ln1_w: offs[0], ln1_b: offs[1], q_w: offs[2], q_b: offs[3],
            k_w: offs[4], k_b: offs[5], v_w: offs[6], v_b: offs[7],
            out_w: offs[8], out_b: offs[9], ln2_w: offs[10], ln2_b: offs[11],
            up_w: offs[12], up_b: offs[13], down_w: offs[14], down_b: offs[15],
            total_bytes,
        })
    }

    fn upload_f16_via_pinned(&self, name: &str, dst_w: &GpuBuf, stream: &CudaStream) -> Result<()> {
        let (_info, raw) = self.gguf.tensor_bytes(name)?;
        ensure!(
            raw.len() <= dst_w.len_bytes(),
            "vision tensor {name} ({} bytes) exceeds ws_wtmp ({} bytes)",
            raw.len(),
            dst_w.len_bytes()
        );
        let mut st = self.streamer.lock().unwrap();
        if raw.len() <= st.pin_slots[0].len_bytes() {
            stream.sync()?;
            st.pin_slots[0].as_mut_slice()[..raw.len()].copy_from_slice(raw);
            dst_w.copy_from_pinned_at(0, &st.pin_slots[0], raw.len(), stream)?;
            return Ok(());
        }
        dst_w.copy_from_host(raw, stream)
    }

    /// Encode a batch of `B` identical-geometry frame pairs `[(rgb0, rgb1), ...]` through all 50 ViT layers
    /// in a SINGLE PCIe weight-streaming pass! When `src_wh` is `Some((sw, sh))` (still image path),
    /// resizing + patch extraction runs directly on the RTX 4090 (~1-2 ms vs ~500 ms CPU Lanczos!).
    #[allow(clippy::too_many_arguments)]
    fn encode_frame_pairs_gpu(
        &self,
        pairs: &[(&[u8], &[u8])],
        src_wh: Option<(usize, usize)>,
        img_w: usize,
        img_h: usize,
        is_video: bool,
        stream: &CudaStream,
        cublas: &CublasHandle,
        ws_wtmp: &GpuBuf,
    ) -> Result<Vec<Vec<f32>>> {
        let batch = pairs.len();
        ensure!(batch >= 1);
        let gw = img_w / self.patch_size;
        let gh = img_h / self.patch_size;
        let n_tok_one = gw * gh;
        let n_tok_total = batch * n_tok_one;
        let d = self.d_vit;
        let ff = self.d_ff;
        let pf = if is_video { self.video_pool_factor } else { 1 };
        let ds = self.n_merge;
        ensure!(gw % (ds * pf) == 0 && gh % (ds * pf) == 0);

        let pooled_w = gw / pf;
        let pooled_h = gh / pf;
        let n_pooled_one = pooled_w * pooled_h;
        let n_out_one = (pooled_w / ds) * (pooled_h / ds);
        let n_out_total = batch * n_out_one;

        // 1. Build sparse window permutation, 2D RoPE coords, and window bounds on CPU
        let win = self.pos_grid_side; // 32
        let nwin_h = (gh + win - 1) / win;
        let nwin_w = (gw + win - 1) / win;
        let mut sp_perm_one = Vec::with_capacity(n_tok_one);
        let mut sp_slens = Vec::new();
        for wy in 0..nwin_h {
            for wx in 0..nwin_w {
                let mut cnt = 0usize;
                for hh in 0..win {
                    for ww in 0..win {
                        let gy = wy * win + hh;
                        let gx = wx * win + ww;
                        if gy < gh && gx < gw {
                            sp_perm_one.push((gy * gw + gx) as i32);
                            cnt += 1;
                        }
                    }
                }
                if cnt > 0 {
                    sp_slens.push(cnt);
                }
            }
        }
        let mut inv_perm_one = vec![0i32; n_tok_one];
        let mut rpos_w_one = vec![0i32; n_tok_one];
        let mut rpos_h_one = vec![0i32; n_tok_one];
        for i in 0..n_tok_one {
            let orig = sp_perm_one[i] as usize;
            rpos_w_one[i] = (orig % gw + 1) as i32;
            rpos_h_one[i] = (orig / gw + 1) as i32;
            inv_perm_one[orig] = i as i32;
        }

        // Batched permutations & attention bounds (keeps every chunk isolated!)
        let mut sp_perm = Vec::with_capacity(n_tok_total);
        let mut inv_perm = Vec::with_capacity(n_tok_total);
        let mut pos_w = Vec::with_capacity(n_tok_total);
        let mut pos_h = Vec::with_capacity(n_tok_total);
        let mut sparse_ws = vec![0i32; n_tok_total];
        let mut sparse_we = vec![0i32; n_tok_total];
        let mut global_ws = vec![0i32; n_tok_total];
        let mut global_we = vec![0i32; n_tok_total];

        for b in 0..batch {
            let base = (b * n_tok_one) as i32;
            for &p in &sp_perm_one { sp_perm.push(base + p); }
            for &p in &inv_perm_one { inv_perm.push(base + p); }
            pos_w.extend_from_slice(&rpos_w_one);
            pos_h.extend_from_slice(&rpos_h_one);
            let mut off = 0usize;
            for &s in &sp_slens {
                let s0 = base + off as i32;
                let s1 = s0 + s as i32;
                for k in 0..s {
                    sparse_ws[b * n_tok_one + off + k] = s0;
                    sparse_we[b * n_tok_one + off + k] = s1;
                }
                off += s;
            }
            for k in 0..n_tok_one {
                global_ws[b * n_tok_one + k] = base;
                global_we[b * n_tok_one + k] = base + n_tok_one as i32;
            }
        }

        // Pixel-shuffle gather indices
        let mut ds_perm = Vec::with_capacity(batch * n_pooled_one);
        for b in 0..batch {
            let base = (b * n_pooled_one) as i32;
            for oy in 0..(pooled_h / ds) {
                for ox in 0..(pooled_w / ds) {
                    for ry in 0..ds {
                        for rx in 0..ds {
                            ds_perm.push(base + ((oy * ds + ry) * pooled_w + (ox * ds + rx)) as i32);
                        }
                    }
                }
            }
        }

        // 2. Temporary GPU activation workspace (freed automatically on return -> 0 permanent VRAM!)
        let i32_to_bytes = |v: &[i32]| -> &[u8] {
            unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
        };
        let d_sp_perm = GpuBuf::from_bytes(i32_to_bytes(&sp_perm), stream)?;
        let d_inv_perm = GpuBuf::from_bytes(i32_to_bytes(&inv_perm), stream)?;
        let d_pos_w = GpuBuf::from_bytes(i32_to_bytes(&pos_w), stream)?;
        let d_pos_h = GpuBuf::from_bytes(i32_to_bytes(&pos_h), stream)?;
        let d_sp_ws = GpuBuf::from_bytes(i32_to_bytes(&sparse_ws), stream)?;
        let d_sp_we = GpuBuf::from_bytes(i32_to_bytes(&sparse_we), stream)?;
        let d_gl_ws = GpuBuf::from_bytes(i32_to_bytes(&global_ws), stream)?;
        let d_gl_we = GpuBuf::from_bytes(i32_to_bytes(&global_we), stream)?;
        let d_ds_perm = GpuBuf::from_bytes(i32_to_bytes(&ds_perm), stream)?;

        let p_dim = 3 * self.patch_size * self.patch_size;
        let ffn_chunk = n_tok_total.min(2048); // chunk FFN in 2048-token tiles -> saves ~870 MiB peak ViT VRAM (0 quality loss!)
        let x16_elems = (n_tok_total * d)
            .max(ffn_chunk * ff)
            .max(n_out_total * 6144)
            .max(n_tok_total * p_dim);
        let d_patches = GpuBuf::alloc(n_tok_total * p_dim * 4)?;
        let d_x = GpuBuf::alloc(n_tok_total * d * 4)?;
        let d_x2 = GpuBuf::alloc(n_tok_total * d * 4)?;
        let d_x16 = GpuBuf::alloc(x16_elems * 2)?;

        let d_ln_w = GpuBuf::alloc(d * 4)?;
        let d_ln_b = GpuBuf::alloc(d * 4)?;

        // 3. Patchify (temporal pt=2: conv2d(W0, frame0) + conv2d(W1, frame1)) + bilinear pos_embd
        if let Some((sw, sh)) = src_wh {
            // Fast GPU resize + patchify directly from raw decoded RGB8! (~1-2 ms on RTX 4090!)
            ensure!(batch == 1, "GPU resize path expects single still image");
            let d_rgb = GpuBuf::from_bytes(pairs[0].0, stream)?;
            rt_vit_resize_patchify_rgb8(
                stream,
                &d_rgb,
                &d_patches,
                sw as i32,
                sh as i32,
                img_w as i32,
                img_h as i32,
                self.patch_size as i32,
                self.image_mean,
                self.image_std,
            )?;
            self.upload_f16_tensor("v.patch_embd.weight", ws_wtmp, stream)?;
            rt_f16_linear_beta(stream, cublas, &d_patches, ws_wtmp, &d_x, &d_x16, n_tok_total as i32, p_dim as i32, d as i32, 0.0)?;
            if self.has_patch_embd_1 {
                if !std::ptr::eq(pairs[0].0.as_ptr(), pairs[0].1.as_ptr()) {
                    let d_rgb1 = GpuBuf::from_bytes(pairs[0].1, stream)?;
                    rt_vit_resize_patchify_rgb8(
                        stream,
                        &d_rgb1,
                        &d_patches,
                        sw as i32,
                        sh as i32,
                        img_w as i32,
                        img_h as i32,
                        self.patch_size as i32,
                        self.image_mean,
                        self.image_std,
                    )?;
                    stream.sync()?;
                    drop(d_rgb1);
                }
                self.upload_f16_tensor("v.patch_embd.weight.1", ws_wtmp, stream)?;
                rt_f16_linear_beta(stream, cublas, &d_patches, ws_wtmp, &d_x, &d_x16, n_tok_total as i32, p_dim as i32, d as i32, 1.0)?;
            }
            stream.sync()?;
            drop(d_rgb);
            drop(d_patches);
        } else {
            let mut patches_0 = Vec::with_capacity(n_tok_total * p_dim);
            let mut patches_1 = Vec::with_capacity(n_tok_total * p_dim);
            let mut all_same = true;
            for &(r0, r1) in pairs {
                patches_0.extend_from_slice(&extract_rgb_patches(r0, img_w, img_h, self.patch_size, self.image_mean, self.image_std));
                if !std::ptr::eq(r0.as_ptr(), r1.as_ptr()) {
                    all_same = false;
                    patches_1.extend_from_slice(&extract_rgb_patches(r1, img_w, img_h, self.patch_size, self.image_mean, self.image_std));
                }
            }
            d_patches.copy_from_f32(&patches_0, stream)?;
            self.upload_f16_tensor("v.patch_embd.weight", ws_wtmp, stream)?;
            rt_f16_linear_beta(stream, cublas, &d_patches, ws_wtmp, &d_x, &d_x16, n_tok_total as i32, p_dim as i32, d as i32, 0.0)?;
            if self.has_patch_embd_1 {
                if !all_same {
                    d_patches.copy_from_f32(&patches_1, stream)?;
                }
                self.upload_f16_tensor("v.patch_embd.weight.1", ws_wtmp, stream)?;
                rt_f16_linear_beta(stream, cublas, &d_patches, ws_wtmp, &d_x, &d_x16, n_tok_total as i32, p_dim as i32, d as i32, 1.0)?;
            }
            stream.sync()?;
            drop(d_patches);
        }

        // Add bilinear-interpolated position embedding
        let pos_one = bilinear_resize_pos_embd(&self.pos_embd_f32, self.pos_grid_side, gw, gh, d);
        let mut pos_all = Vec::with_capacity(n_tok_total * d);
        for _ in 0..batch {
            pos_all.extend_from_slice(&pos_one);
        }
        d_x2.copy_from_f32(&pos_all, stream)?;
        rt_add_f32(stream, &d_x, &d_x2, &d_x, n_tok_total * d)?;

        // Permute into sparse window order + pre_ln
        rt_vit_gather_rows(stream, &d_x, &d_sp_perm, &d_x2, n_tok_total as i32, d as i32)?;
        self.upload_f32_tensor("v.pre_ln.weight", &d_ln_w, stream)?;
        self.upload_f32_tensor("v.pre_ln.bias", &d_ln_b, stream)?;
        rt_vit_layernorm(stream, &d_x2, &d_ln_w, &d_ln_b, &d_x, n_tok_total as i32, d as i32, self.eps)?;

        // Allocate ViT block scratch AFTER d_patches/d_rgb are freed (reuse d_x2 for attn_o -> saves ~760 MiB peak VRAM!)
        let d_norm = GpuBuf::alloc(n_tok_total * d * 4)?;
        let d_q = GpuBuf::alloc(n_tok_total * d * 4)?;
        let d_k = GpuBuf::alloc(n_tok_total * d * 4)?;
        let d_v = GpuBuf::alloc(n_tok_total * d * 4)?;
        let d_ffn = GpuBuf::alloc(ffn_chunk * ff * 4)?;

        // 4. Async Pinned Double-Buffered PCIe Streaming across all 50 ViT layers!
        //    Two ping-pong slots inside ws_wtmp (2 x 72 MiB = 144 MiB < 253.5 MiB!):
        //    copy_stream DMAs layer il+1 over 25 GB/s PCIe 4.0 x16 WHILE compute stream runs layer il!
        let m_i32 = n_tok_total as i32;
        let d_i32 = d as i32;
        let ff_i32 = ff as i32;
        {
            let mut st = self.streamer.lock().unwrap();
            let slot_stride = st.slot_stride_bytes;
            ensure!(
                slot_stride * 2 <= ws_wtmp.len_bytes(),
                "ws_wtmp ({} bytes) too small for 2x ViT layer slots ({} bytes)",
                ws_wtmp.len_bytes(),
                slot_stride * 2
            );
            // Make sure pre-loop patch_embd on compute `stream` finished reading ws_wtmp before copy_stream writes slot 0!
            st.ev_compute_done[0].record(stream)?;
            st.ev_compute_done[1].record(stream)?;

            // Prime layer 0 into slot 0 (GPU-side wait on ev_compute_done[0], zero CPU stall!)
            let mut cur_off = self.pack_layer_into_pinned(0, &mut st.pin_slots[0])?;
            st.copy_stream.wait_event(&st.ev_compute_done[0])?;
            ws_wtmp.copy_from_pinned_at(0, &st.pin_slots[0], cur_off.total_bytes, &st.copy_stream)?;
            st.ev_h2d_done[0].record(&st.copy_stream)?;

            for il in 0..self.n_layers {
                let cur_slot = il & 1;
                let next_slot = cur_slot ^ 1;
                let base_off = cur_slot * slot_stride;

                // Wait for layer `il` DMA to land in ws_wtmp[cur_slot], then queue ALL compute for layer `il`!
                stream.wait_event(&st.ev_h2d_done[cur_slot])?;

                // LN1
                rt_vit_layernorm_off(
                    stream, &d_x, ws_wtmp, base_off + cur_off.ln1_w, ws_wtmp, base_off + cur_off.ln1_b,
                    &d_norm, m_i32, d_i32, self.eps,
                )?;

                // Q casts d_norm -> d_x16 ONCE; K & V reuse precast d_x16 (eliminates 100 F32->F16 casts!)
                rt_f16_linear_beta_off(stream, cublas, &d_norm, ws_wtmp, base_off + cur_off.q_w, &d_q, &d_x16, m_i32, d_i32, d_i32, 0.0)?;
                rt_vit_add_bias_off(stream, &d_q, ws_wtmp, base_off + cur_off.q_b, m_i32, d_i32)?;

                rt_f16_linear_precast_beta_off(stream, cublas, ws_wtmp, base_off + cur_off.k_w, &d_k, &d_x16, m_i32, d_i32, d_i32, 0.0)?;
                rt_vit_add_bias_off(stream, &d_k, ws_wtmp, base_off + cur_off.k_b, m_i32, d_i32)?;

                rt_f16_linear_precast_beta_off(stream, cublas, ws_wtmp, base_off + cur_off.v_w, &d_v, &d_x16, m_i32, d_i32, d_i32, 0.0)?;
                rt_vit_add_bias_off(stream, &d_v, ws_wtmp, base_off + cur_off.v_b, m_i32, d_i32)?;

                // 2D RoPE + FlashAttention-2 Q64 FP16 (reuses dead d_norm for K16+V16 -> 0 MiB extra VRAM, 2.90x faster!)
                rt_vit_rope_2d(stream, &d_q, &d_k, &d_pos_w, &d_pos_h, m_i32, self.rope_base)?;
                let is_global = (il == self.n_layers - 1) || ((il + 1) % self.sparse_factor == 0);
                if is_global && batch == 1 {
                    rt_vit_attn(stream, &d_q, &d_k, &d_v, &d_x2, &d_norm, None, None, m_i32, true)?;
                } else if is_global {
                    rt_vit_attn(stream, &d_q, &d_k, &d_v, &d_x2, &d_norm, Some(&d_gl_ws), Some(&d_gl_we), m_i32, false)?;
                } else {
                    rt_vit_attn(stream, &d_q, &d_k, &d_v, &d_x2, &d_norm, Some(&d_sp_ws), Some(&d_sp_we), m_i32, false)?;
                }

                // Output proj (into d_norm) + fused float4 bias+residual directly into d_x!
                rt_f16_linear_beta_off(stream, cublas, &d_x2, ws_wtmp, base_off + cur_off.out_w, &d_norm, &d_x16, m_i32, d_i32, d_i32, 0.0)?;
                rt_vit_add_bias_residual_off(stream, &d_x, 0, &d_norm, 0, ws_wtmp, base_off + cur_off.out_b, m_i32, d_i32)?;

                // LN2 + Chunked FFN (2048-token tiles, fused float4 bias+exact-erf-GELU & fused bias+residual!)
                rt_vit_layernorm_off(
                    stream, &d_x, ws_wtmp, base_off + cur_off.ln2_w, ws_wtmp, base_off + cur_off.ln2_b,
                    &d_norm, m_i32, d_i32, self.eps,
                )?;
                let mut t_off = 0usize;
                while t_off < n_tok_total {
                    let cur_m = (n_tok_total - t_off).min(ffn_chunk);
                    let cur_m_i32 = cur_m as i32;
                    let row_byte_off = t_off * d * 4;
                    rt_f16_linear_beta_xy_off(
                        stream, cublas, &d_norm, row_byte_off, ws_wtmp, base_off + cur_off.up_w,
                        &d_ffn, 0, &d_x16, cur_m_i32, d_i32, ff_i32, 0.0,
                    )?;
                    rt_vit_add_bias_gelu_erf_off(stream, &d_ffn, ws_wtmp, base_off + cur_off.up_b, cur_m_i32, ff_i32)?;
                    rt_f16_linear_beta_xy_off(
                        stream, cublas, &d_ffn, 0, ws_wtmp, base_off + cur_off.down_w,
                        &d_x2, row_byte_off, &d_x16, cur_m_i32, ff_i32, d_i32, 0.0,
                    )?;
                    rt_vit_add_bias_residual_off(
                        stream, &d_x, row_byte_off, &d_x2, row_byte_off, ws_wtmp, base_off + cur_off.down_b, cur_m_i32, d_i32,
                    )?;
                    t_off += cur_m;
                }

                // Mark cur_slot free for next overwrite once compute finishes layer `il`
                st.ev_compute_done[cur_slot].record(stream)?;

                // Zero-stall async DMA: wait on CPU ONLY for previous H2D from `pin_slots[next_slot]`
                // (already done long ago!), pack `il+1` in parallel with GPU compute, and defer the
                // `ev_compute_done[next_slot]` wait to `copy_stream` on the GPU!
                if il + 1 < self.n_layers {
                    if il >= 1 {
                        st.ev_h2d_done[next_slot].sync()?;
                    }
                    let next_off = self.pack_layer_into_pinned(il + 1, &mut st.pin_slots[next_slot])?;
                    st.copy_stream.wait_event(&st.ev_compute_done[next_slot])?;
                    ws_wtmp.copy_from_pinned_at(
                        next_slot * slot_stride,
                        &st.pin_slots[next_slot],
                        next_off.total_bytes,
                        &st.copy_stream,
                    )?;
                    st.ev_h2d_done[next_slot].record(&st.copy_stream)?;
                    cur_off = next_off;
                }
            }
            st.copy_stream.sync()?;
        }

        // 5. post_ln + un-permute back to raster grid order
        self.upload_f32_tensor("v.post_ln.weight", &d_ln_w, stream)?;
        self.upload_f32_tensor("v.post_ln.bias", &d_ln_b, stream)?;
        rt_vit_layernorm(stream, &d_x, &d_ln_w, &d_ln_b, &d_norm, m_i32, d_i32, self.eps)?;
        rt_vit_gather_rows(stream, &d_norm, &d_inv_perm, &d_x, m_i32, d_i32)?;

        // 6. Optional 2x2 video average pooling (per chunk in batch)
        let pooled_src = if pf > 1 {
            // Each chunk has gh x gw patches; since rows are contiguous per chunk, stack vertically (gh * batch) x gw!
            rt_vit_avgpool_2x2(stream, &d_x, &d_x2, gw as i32, (gh * batch) as i32, d_i32)?;
            &d_x2
        } else {
            &d_x
        };

        // Free heavy ViT block buffers before allocating projector MLP buffers.
        stream.sync()?;
        drop(d_q);
        drop(d_k);
        drop(d_v);
        drop(d_ffn);
        drop(d_norm);

        // 7. Pixel-shuffle 2x2 -> [n_out_total, 6144], then adapter MLP: 6144 -> 4096 -> 4096 -> 6656
        let d_shuf = GpuBuf::alloc(n_out_total * (d * 4) * 4)?;
        let d_mm0 = GpuBuf::alloc(n_out_total * 4096 * 4)?;
        let d_mm1 = GpuBuf::alloc(n_out_total * 4096 * 4)?;
        let d_out = GpuBuf::alloc(n_out_total * self.proj_dim * 4)?;

        rt_vit_pixel_shuffle(stream, pooled_src, &d_ds_perm, &d_shuf, n_out_total as i32, d_i32)?;

        self.upload_f16_via_pinned("mm.0.weight", ws_wtmp, stream)?;
        rt_f16_linear_beta(stream, cublas, &d_shuf, ws_wtmp, &d_mm0, &d_x16, n_out_total as i32, (d * 4) as i32, 4096, 0.0)?;
        rt_vit_gelu_erf(stream, &d_mm0, n_out_total * 4096)?;

        self.upload_f16_via_pinned("mm.1.weight", ws_wtmp, stream)?;
        rt_f16_linear_beta(stream, cublas, &d_mm0, ws_wtmp, &d_mm1, &d_x16, n_out_total as i32, 4096, 4096, 0.0)?;
        rt_vit_gelu_erf(stream, &d_mm1, n_out_total * 4096)?;

        self.upload_f16_via_pinned("mm.2.weight", ws_wtmp, stream)?;
        rt_f16_linear_beta(stream, cublas, &d_mm1, ws_wtmp, &d_out, &d_x16, n_out_total as i32, 4096, self.proj_dim as i32, 0.0)?;

        let mut host_all = vec![0.0f32; n_out_total * self.proj_dim];
        d_out.copy_to_f32(&mut host_all, stream)?;
        stream.sync()?;

        let chunk_elems = n_out_one * self.proj_dim;
        let mut results = Vec::with_capacity(batch);
        for b in 0..batch {
            results.push(host_all[b * chunk_elems..(b + 1) * chunk_elems].to_vec());
        }
        Ok(results)
    }

    /// Encode an already-decoded RGB8 image buffer (or 2-frame temporal pair!) with an explicit
    /// vision token budget (`max_tokens`), used by both still images, PDFs, and live push streams.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_rgb_image_budget(
        &self,
        raw_rgb: &[u8],
        prev_rgb: Option<&[u8]>,
        orig_w: u32,
        orig_h: u32,
        content_hash: u64,
        max_tokens: usize,
        is_video_pair: bool,
        time_s: f64,
        stream: &CudaStream,
        cublas: &CublasHandle,
        ws_wtmp: &GpuBuf,
    ) -> Result<EncodedMediaChunk> {
        let t0 = Instant::now();
        let use_video = is_video_pair && prev_rgb.is_some_and(|p| p.len() == raw_rgb.len());
        let (patch_hw, cap_tokens) = if use_video {
            (
                self.patch_size * self.n_merge * self.video_pool_factor,
                max_tokens.clamp(64, self.image_max_tokens),
            )
        } else {
            (
                self.patch_size * self.n_merge,
                max_tokens.clamp(64, self.image_max_tokens),
            )
        };
        let (tw, th) = muse_glimmer_grid_size(orig_w, orig_h, patch_hw, cap_tokens);
        let f0 = if use_video { prev_rgb.unwrap() } else { raw_rgb };

        let mut embs = self.encode_frame_pairs_gpu(
            &[(f0, raw_rgb)],
            Some((orig_w as usize, orig_h as usize)),
            tw,
            th,
            use_video,
            stream,
            cublas,
            ws_wtmp,
        )?;
        let embeddings = embs.pop().unwrap();
        let n_tokens = embeddings.len() / self.proj_dim;
        let prev_h128 = if use_video { hash_bytes_128(f0) } else { 0u128 };
        let cur_h128 = hash_bytes_128(raw_rgb);
        let identity = compute_media_identity(
            use_video, prev_h128, cur_h128, orig_w, orig_h, tw, th, cap_tokens, n_tokens,
        );
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "[glimmer-vision] Encoded {} {orig_w}x{orig_h} -> {tw}x{th} ({n_tokens} tokens) in {ms:.1} ms",
            if use_video { "stream pair" } else { "image" }
        );
        Ok(EncodedMediaChunk {
            time_s,
            n_tokens,
            embeddings: Arc::new(embeddings),
            content_hash,
            identity,
        })
    }

    /// Encode an already-decoded RGB8 image buffer on GPU (used by both still images & pipelined PDFs).
    pub fn encode_rgb_image(
        &self,
        raw_rgb: &[u8],
        orig_w: u32,
        orig_h: u32,
        content_hash: u64,
        stream: &CudaStream,
        cublas: &CublasHandle,
        ws_wtmp: &GpuBuf,
    ) -> Result<EncodedMediaChunk> {
        self.encode_rgb_image_budget(
            raw_rgb,
            None,
            orig_w,
            orig_h,
            content_hash,
            self.image_max_tokens,
            false,
            0.0,
            stream,
            cublas,
            ws_wtmp,
        )
    }

    /// Decode & encode a still image (PNG, JPEG, WebP, GIF, BMP) into `[n_tokens, 6656]` embeddings.
    /// Resizing + normalization + patch extraction run directly on GPU (~1-2 ms vs ~500 ms CPU!).
    pub fn encode_image_bytes(
        &self,
        bytes: &[u8],
        stream: &CudaStream,
        cublas: &CublasHandle,
        ws_wtmp: &GpuBuf,
    ) -> Result<EncodedMediaChunk> {
        let dyn_img = image::load_from_memory(bytes).context("failed to decode image bytes")?;
        let (orig_w, orig_h) = (dyn_img.width(), dyn_img.height());
        let rgb = dyn_img.to_rgb8();
        self.encode_rgb_image(rgb.as_raw(), orig_w, orig_h, fnv1a_64(bytes), stream, cublas, ws_wtmp)
    }

    /// #6 (v2.2.0): Pipelined PDF rasterizer producing raw RGB8 pages via `pdftoppm` binary PPM (zero PNG encode/decode!)
    /// in a background thread 1–2 pages ahead so CPU rasterization is 100% hidden behind GPU ViT encoding!
    pub fn spawn_pdf_raster_pipeline(
        bytes: Vec<u8>,
        max_pages: usize,
        dpi: u32,
    ) -> std::sync::mpsc::Receiver<Result<(Vec<u8>, u32, u32, u64)>> {
        let (tx, rx) = std::sync::mpsc::sync_channel(2);
        std::thread::spawn(move || {
            let hash = fnv1a_64(&bytes);
            let dir = unique_temp_dir("pdf-ras", hash);
            if let Err(e) = std::fs::create_dir_all(&dir) {
                let _ = tx.send(Err(e.into()));
                return;
            }
            let _guard = TempDirGuard(dir.clone());
            let pdf_path = dir.join("doc.pdf");
            if let Err(e) = std::fs::write(&pdf_path, &bytes) {
                let _ = tx.send(Err(e.into()));
                return;
            }

            // Probe page count via pdfinfo (fast <10 ms), clamped to max_pages
            let mut n_pages = max_pages.max(1);
            if let Ok(info) = Command::new("pdfinfo").arg(&pdf_path).output() {
                if info.status.success() {
                    for line in String::from_utf8_lossy(&info.stdout).lines() {
                        if let Some(rest) = line.strip_prefix("Pages:") {
                            if let Ok(p) = rest.trim().parse::<usize>() {
                                n_pages = p.min(max_pages.max(1)).max(1);
                            }
                        }
                    }
                }
            }

            let dpi_str = dpi.clamp(72, 300).to_string();
            let mut produced = 0usize;
            for page_no in 1..=n_pages {
                let p_str = page_no.to_string();
                let out = Command::new("pdftoppm")
                    .args(["-r", &dpi_str, "-f", &p_str, "-l", &p_str])
                    .arg(&pdf_path)
                    .output();
                match out {
                    Ok(o) if o.status.success() && !o.stdout.is_empty() => {
                        match parse_ppm_p6(&o.stdout) {
                            Ok((rgb, w, h)) => {
                                let p_hash = fnv1a_64(&rgb);
                                produced += 1;
                                if tx.send(Ok((rgb, w, h, p_hash))).is_err() {
                                    return;
                                }
                            }
                            Err(e) => {
                                let _ = tx.send(Err(e));
                                return;
                            }
                        }
                    }
                    Ok(o) if produced > 0 && o.stdout.is_empty() => break,
                    Ok(o) => {
                        let _ = tx.send(Err(anyhow::anyhow!(
                            "pdftoppm failed on page {page_no}: {}",
                            String::from_utf8_lossy(&o.stderr)
                        )));
                        return;
                    }
                    Err(e) => {
                        let _ = tx.send(Err(anyhow::anyhow!("failed to execute pdftoppm: {e}")));
                        return;
                    }
                }
            }
            if produced == 0 {
                let _ = tx.send(Err(anyhow::anyhow!("pdftoppm produced 0 pages")));
            }
        });
        rx
    }

    /// Hybrid Digital + Scanned PDF pipeline (`v2.3.0`):
    /// - Inspects page count via `pdfinfo` (up to `max_pages`, default 128).
    /// - Checks `pdfimages -list` once (<20 ms) + `pdftotext` per page (~3 ms/page):
    ///   - Pure-text digital pages (>= 80 non-whitespace chars & 0 embedded raster images) emit exact
    ///     `PdfPageRaw::DigitalText` immediately (0 ms ViT, 0 OCR typos, 5-10x fewer tokens!).
    ///   - Scanned pages or pages containing charts/embedded images stream through pipelined zero-PNG
    ///     PPM `pdftoppm` -> GPU 50L ViT (with smooth auto-DPI scaling if > 16 visual pages!).
    pub fn spawn_pdf_hybrid_pipeline(
        bytes: Vec<u8>,
        max_pages: usize,
        dpi: u32,
    ) -> std::sync::mpsc::Receiver<Result<PdfPageRaw>> {
        let (tx, rx) = std::sync::mpsc::sync_channel(2);
        std::thread::spawn(move || {
            let hash = fnv1a_64(&bytes);
            let dir = unique_temp_dir("pdf-hyb", hash);
            if let Err(e) = std::fs::create_dir_all(&dir) {
                let _ = tx.send(Err(e.into()));
                return;
            }
            let _guard = TempDirGuard(dir.clone());
            let pdf_path = dir.join("doc.pdf");
            if let Err(e) = std::fs::write(&pdf_path, &bytes) {
                let _ = tx.send(Err(e.into()));
                return;
            }

            // 1. Probe total page count via pdfinfo so mid-document raster failures are never silently truncated!
            let mut n_pages = max_pages.max(1);
            let mut known_pages: Option<usize> = None;
            if let Ok(info) = Command::new("pdfinfo").arg(&pdf_path).output() {
                if info.status.success() {
                    for line in String::from_utf8_lossy(&info.stdout).lines() {
                        if let Some(rest) = line.strip_prefix("Pages:") {
                            if let Ok(p) = rest.trim().parse::<usize>() {
                                let clamped = p.min(max_pages.max(1)).max(1);
                                n_pages = clamped;
                                known_pages = Some(clamped);
                            }
                        }
                    }
                }
            }

            // 2. Detect pages with embedded raster images via `pdfimages -list`
            let mut pages_with_images: std::collections::HashSet<usize> = std::collections::HashSet::new();
            if let Ok(img_out) = Command::new("pdfimages").args(["-list"]).arg(&pdf_path).output() {
                if img_out.status.success() {
                    for line in String::from_utf8_lossy(&img_out.stdout).lines().skip(2) {
                        if let Some(tok) = line.split_whitespace().next() {
                            if let Ok(p) = tok.parse::<usize>() {
                                pages_with_images.insert(p);
                            }
                        }
                    }
                }
            }

            // 3. Single-pass `pdftotext -layout doc.pdf -` split on form-feed '\x0c' (~25x faster on 50-128p PDFs!)
            let bulk_pages: Vec<String> = Command::new("pdftotext")
                .args(["-f", "1", "-l", &n_pages.to_string(), "-layout"])
                .arg(&pdf_path)
                .arg("-")
                .output()
                .ok()
                .filter(|o| o.status.success())
                .map(|o| {
                    String::from_utf8_lossy(&o.stdout)
                        .split('\x0c')
                        .map(|s| s.trim().to_string())
                        .collect()
                })
                .unwrap_or_default();

            let mut page_texts: Vec<Option<String>> = Vec::with_capacity(n_pages);
            let mut n_visual = 0usize;
            for page_no in 1..=n_pages {
                let mut digital = None;
                if !pages_with_images.contains(&page_no) {
                    if let Some(text) = bulk_pages.get(page_no - 1) {
                        let non_ws = text.chars().filter(|c| !c.is_whitespace()).count();
                        if non_ws >= 80 {
                            digital = Some(text.clone());
                        }
                    }
                }
                if digital.is_none() {
                    n_visual += 1;
                }
                page_texts.push(digital);
            }

            // Auto-scale DPI smoothly ONLY when > 16 visual/scanned pages exist (<= 16 stays full 185 DPI!)
            let eff_dpi = if n_visual <= 16 {
                dpi.clamp(72, 300)
            } else if n_visual <= 32 {
                dpi.min(150).clamp(72, 300)
            } else if n_visual <= 64 {
                dpi.min(120).clamp(72, 300)
            } else {
                dpi.min(96).clamp(72, 300)
            };
            let n_digital = n_pages - n_visual;
            eprintln!(
                "[glimmer-pdf] Hybrid PDF ({n_pages} pages): {n_digital} digital text + {n_visual} visual/scanned @ {eff_dpi} DPI"
            );

            let dpi_str = eff_dpi.to_string();
            let mut produced = 0usize;
            for (idx, maybe_text) in page_texts.into_iter().enumerate() {
                let page_no = idx + 1;
                if let Some(text) = maybe_text {
                    produced += 1;
                    if tx.send(Ok(PdfPageRaw::DigitalText { page: page_no, text })).is_err() {
                        return;
                    }
                    continue;
                }
                let p_str = page_no.to_string();
                let out = Command::new("pdftoppm")
                    .args(["-r", &dpi_str, "-f", &p_str, "-l", &p_str])
                    .arg(&pdf_path)
                    .output();
                match out {
                    Ok(o) if o.status.success() && !o.stdout.is_empty() => match parse_ppm_p6(&o.stdout) {
                        Ok((rgb, w, h)) => {
                            let p_hash = fnv1a_64(&rgb);
                            produced += 1;
                            if tx
                                .send(Ok(PdfPageRaw::RasterRgb {
                                    page: page_no,
                                    rgb,
                                    w,
                                    h,
                                    hash: p_hash,
                                }))
                                .is_err()
                            {
                                return;
                            }
                        }
                        Err(e) => {
                            let _ = tx.send(Err(e));
                            return;
                        }
                    },
                    Ok(o) if known_pages.is_none() && produced > 0 && o.stdout.is_empty() => break,
                    Ok(o) => {
                        let _ = tx.send(Err(anyhow::anyhow!(
                            "pdftoppm failed on page {page_no} (expected {:?} pages): {}",
                            known_pages,
                            String::from_utf8_lossy(&o.stderr)
                        )));
                        return;
                    }
                    Err(e) => {
                        let _ = tx.send(Err(anyhow::anyhow!("failed to execute pdftoppm: {e}")));
                        return;
                    }
                }
            }
            if produced == 0 {
                let _ = tx.send(Err(anyhow::anyhow!("PDF produced 0 pages")));
            } else if let Some(expected) = known_pages {
                if produced != expected {
                    let _ = tx.send(Err(anyhow::anyhow!(
                        "PDF page count mismatch: produced {produced} pages, expected {expected}"
                    )));
                }
            }
        });
        rx
    }

    /// Rasterize a PDF document into PNG pages via `pdftoppm` (`poppler-utils`) at `dpi` (up to `max_pages`).
    pub fn rasterize_pdf_pages(bytes: &[u8], max_pages: usize, dpi: u32) -> Result<Vec<Vec<u8>>> {
        let hash = fnv1a_64(bytes);
        let dir = unique_temp_dir("pdf-png", hash);
        std::fs::create_dir_all(&dir).context("failed to create temp PDF dir")?;
        let _guard = TempDirGuard(dir.clone());

        let pdf_path = dir.join("doc.pdf");
        std::fs::write(&pdf_path, bytes).context("failed to write temp PDF")?;
        let prefix = dir.join("page");

        let out = Command::new("pdftoppm")
            .args(["-png", "-r", &dpi.clamp(72, 300).to_string(), "-f", "1", "-l", &max_pages.max(1).to_string()])
            .arg(&pdf_path)
            .arg(&prefix)
            .output()
            .context("failed to execute pdftoppm (is poppler-utils installed?)")?;
        ensure!(
            out.status.success(),
            "pdftoppm failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );

        let mut page_paths: Vec<PathBuf> = std::fs::read_dir(&dir)?
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("png"))
            .collect();
        page_paths.sort();
        ensure!(!page_paths.is_empty(), "pdftoppm produced 0 PNG pages");

        let mut pages = Vec::with_capacity(page_paths.len());
        for p in page_paths {
            pages.push(std::fs::read(&p)?);
        }
        Ok(pages)
    }

    /// Video frame grid parameters `(patch_hw, video_max_frame_tokens, video_max_frames)` for off-thread CPU extraction.
    pub fn video_grid_params(&self) -> (usize, usize, usize) {
        (
            self.patch_size * self.n_merge * self.video_pool_factor,
            self.video_max_frame_tokens,
            self.video_max_frames,
        )
    }

    /// Encode pre-extracted CPU video frames (`ExtractedVideoFrames`, produced off the GPU scheduler thread)
    /// into temporal-pair vision chunks on the 50L ViT, checking `cancel` between batches!
    #[allow(clippy::too_many_arguments)]
    pub fn encode_extracted_video_frames(
        &self,
        extracted: &ExtractedVideoFrames,
        stream: &CudaStream,
        cublas: &CublasHandle,
        ws_wtmp: &GpuBuf,
        cancel: Option<&AtomicBool>,
    ) -> Result<Vec<EncodedMediaChunk>> {
        let t0 = Instant::now();
        let tw = extracted.tw;
        let th = extracted.th;
        let orig_w = extracted.orig_w;
        let orig_h = extracted.orig_h;
        let frame_bytes = tw * th * 3;
        let n_frames = extracted.raw_frames.len() / frame_bytes;
        if n_frames == 0 {
            bail!("extracted video contains 0 frames");
        }

        let n_chunks = (n_frames + 1) / 2;
        let mut frame_pairs: Vec<(usize, usize, f64)> = Vec::with_capacity(n_chunks);
        for c in 0..n_chunks {
            let f0 = c * 2;
            let f1 = (f0 + 1).min(n_frames - 1);
            let time_s = extracted
                .frame_times
                .get(f0)
                .copied()
                .unwrap_or_else(|| (f0 as f64) / extracted.eff_fps);
            frame_pairs.push((f0, f1, time_s));
        }

        let n_tok_one = (tw / self.patch_size) * (th / self.patch_size);
        let max_batch = (8192 / n_tok_one).clamp(1, 8);
        let mut chunks = Vec::with_capacity(n_chunks);

        let mut idx = 0usize;
        while idx < n_chunks {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                bail!("request cancelled during video vision encoding");
            }
            let cur_b = (n_chunks - idx).min(max_batch);
            let mut slice_pairs = Vec::with_capacity(cur_b);
            for k in 0..cur_b {
                let (f0, f1, _) = frame_pairs[idx + k];
                let r0 = &extracted.raw_frames[f0 * frame_bytes..(f0 + 1) * frame_bytes];
                let r1 = &extracted.raw_frames[f1 * frame_bytes..(f1 + 1) * frame_bytes];
                slice_pairs.push((r0, r1));
            }
            let embs = self.encode_frame_pairs_gpu(&slice_pairs, None, tw, th, true, stream, cublas, ws_wtmp)?;
            for (k, emb) in embs.into_iter().enumerate() {
                let n_tokens = emb.len() / self.proj_dim;
                let (f0, f1, time_s) = frame_pairs[idx + k];
                let r0 = &extracted.raw_frames[f0 * frame_bytes..(f0 + 1) * frame_bytes];
                let r1 = &extracted.raw_frames[f1 * frame_bytes..(f1 + 1) * frame_bytes];
                let identity = compute_media_identity(
                    true,
                    hash_bytes_128(r0),
                    hash_bytes_128(r1),
                    orig_w,
                    orig_h,
                    tw,
                    th,
                    self.image_max_tokens,
                    n_tokens,
                );
                let c_hash = extracted
                    .hash_base
                    .wrapping_add(((idx + k) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                chunks.push(EncodedMediaChunk {
                    time_s,
                    n_tokens,
                    embeddings: Arc::new(emb),
                    content_hash: c_hash,
                    identity,
                });
            }
            idx += cur_b;
        }

        let total_toks: usize = chunks.iter().map(|c| c.n_tokens).sum();
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "[glimmer-vision] Encoded video {orig_w}x{orig_h} ({:.1}s, {n_frames} frames -> {n_chunks} chunks @ {tw}x{th}, scene={}, {total_toks} tokens, batch={max_batch}) in {ms:.1} ms",
            extracted.duration_s, extracted.used_scene
        );
        Ok(chunks)
    }

    /// Decode a video via `ffmpeg`, sample adaptive FPS OR scene-change + periodic keyframes up to `max_frames`,
    /// pair into 2-frame temporal chunks, and GPU-encode up to 4 chunks per PCIe weight pass!
    #[allow(clippy::too_many_arguments)]
    pub fn encode_video_bytes(
        &self,
        bytes: &[u8],
        max_frames: usize,
        target_fps: f32,
        scene_threshold: f32,
        stream: &CudaStream,
        cublas: &CublasHandle,
        ws_wtmp: &GpuBuf,
    ) -> Result<Vec<EncodedMediaChunk>> {
        let (patch_hw, video_max_frame_tokens, video_max_frames) = self.video_grid_params();
        let extracted = extract_video_frames_cpu(
            bytes,
            max_frames.min(video_max_frames),
            target_fps,
            scene_threshold,
            patch_hw,
            video_max_frame_tokens,
        )?;
        self.encode_extracted_video_frames(&extracted, stream, cublas, ws_wtmp, None)
    }
}

/// CPU-extracted RGB24 video frames produced off the GPU scheduler thread (`ffprobe` + `ffmpeg`).
pub struct ExtractedVideoFrames {
    pub hash_base: u64,
    pub orig_w: u32,
    pub orig_h: u32,
    pub tw: usize,
    pub th: usize,
    pub duration_s: f64,
    pub eff_fps: f64,
    pub used_scene: bool,
    pub raw_frames: Vec<u8>,
    pub frame_times: Vec<f64>,
}

/// Pure CPU `ffprobe` + `ffmpeg` frame extraction safe to run on bounded async ingest workers
/// (uses collision-free unique temp paths so simultaneous uploads of the same video never race!).
pub fn extract_video_frames_cpu(
    bytes: &[u8],
    max_frames: usize,
    target_fps: f32,
    scene_threshold: f32,
    patch_hw: usize,
    video_max_frame_tokens: usize,
) -> Result<ExtractedVideoFrames> {
    let hash_base = fnv1a_64(bytes);
    let tmp_path = unique_temp_file("vid", hash_base, "bin");
    std::fs::write(&tmp_path, bytes).context("failed to write temp video file")?;
    let _guard = TempFileGuard(tmp_path.clone());

    let probe = Command::new("ffprobe")
        .args([
            "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=width,height:format=duration",
            "-of", "csv=p=0:s=,",
        ])
        .arg(&tmp_path)
        .output()
        .context("failed to execute ffprobe (is ffmpeg installed?)")?;
    ensure!(
        probe.status.success(),
        "ffprobe failed: {}",
        String::from_utf8_lossy(&probe.stderr)
    );
    let probe_str = String::from_utf8_lossy(&probe.stdout);
    let mut lines = probe_str.lines().map(str::trim).filter(|l| !l.is_empty());
    let wh_line = lines.next().context("ffprobe returned no video stream")?;
    let mut wh = wh_line.split(',');
    let orig_w: u32 = wh.next().and_then(|s| s.parse().ok()).context("bad video width")?;
    let orig_h: u32 = wh.next().and_then(|s| s.parse().ok()).context("bad video height")?;
    let duration_s: f64 = lines
        .next()
        .and_then(|s| s.trim_matches(',').parse::<f64>().ok())
        .unwrap_or(10.0f64)
        .max(0.1);

    let cap_frames = max_frames.max(2);
    let eff_fps = (target_fps as f64).min(cap_frames as f64 / duration_s).max(0.05);

    let (tw, th) = muse_glimmer_grid_size(orig_w, orig_h, patch_hw.max(14), video_max_frame_tokens.max(16));
    let frame_bytes = tw * th * 3;

    let use_scene = scene_threshold > 0.0 && duration_s > (cap_frames as f64 / (target_fps.max(0.1) as f64));
    let mut raw_frames: Vec<u8> = Vec::new();
    let mut frame_times: Vec<f64> = Vec::new();
    let mut used_scene = false;

    if use_scene {
        let interval = (duration_s / ((cap_frames as f64) * 0.65)).max(1.0 / (target_fps.max(0.1) as f64));
        let vf = format!(
            "select='eq(n,0)+gt(scene,{:.3})+isnan(prev_selected_t)+gte(t-prev_selected_t,{:.3})',showinfo,scale={tw}:{th}:flags=lanczos",
            scene_threshold.clamp(0.05, 0.9),
            interval
        );
        if let Ok(ff_out) = Command::new("ffmpeg")
            .args(["-v", "info", "-i"])
            .arg(&tmp_path)
            .args([
                "-vf", &vf,
                "-vsync", "vfr",
                "-vframes", &cap_frames.to_string(),
                "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
            ])
            .output()
        {
            let nf = ff_out.stdout.len() / frame_bytes;
            if ff_out.status.success() && nf >= 2 {
                raw_frames = ff_out.stdout;
                for line in String::from_utf8_lossy(&ff_out.stderr).lines() {
                    if let Some(pos) = line.find("pts_time:") {
                        let rest = &line[pos + "pts_time:".len()..];
                        if let Some(tok) = rest.split_whitespace().next() {
                            if let Ok(ts) = tok.parse::<f64>() {
                                frame_times.push(ts);
                            }
                        }
                    }
                }
                used_scene = true;
            }
        }
    }

    if raw_frames.is_empty() {
        let vf = format!("fps={eff_fps:.4},scale={tw}:{th}:flags=lanczos");
        let ff_out = Command::new("ffmpeg")
            .args(["-v", "error", "-i"])
            .arg(&tmp_path)
            .args(["-vf", &vf, "-vframes", &cap_frames.to_string(), "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
            .output()
            .context("failed to execute ffmpeg")?;
        ensure!(
            ff_out.status.success(),
            "ffmpeg frame extraction failed: {}",
            String::from_utf8_lossy(&ff_out.stderr)
        );
        raw_frames = ff_out.stdout;
    }

    let n_frames = raw_frames.len() / frame_bytes;
    if n_frames == 0 {
        bail!("ffmpeg extracted 0 frames from video");
    }

    Ok(ExtractedVideoFrames {
        hash_base,
        orig_w,
        orig_h,
        tw,
        th,
        duration_s,
        eff_fps,
        used_scene,
        raw_frames,
        frame_times,
    })
}

/// Raw page yielded by `spawn_pdf_hybrid_pipeline`.
pub enum PdfPageRaw {
    DigitalText { page: usize, text: String },
    RasterRgb { page: usize, rgb: Vec<u8>, w: u32, h: u32, hash: u64 },
}

/// Encoded/extracted page returned by `GlimmerEngine::encode_pdf_hybrid_bytes`.
#[derive(Clone)]
pub enum PdfPageContent {
    DigitalText { page: usize, text: String },
    EncodedImage { page: usize, chunk: EncodedMediaChunk },
}

// -----------------------------------------------------------------------------
// Native Audio-Only & Video Audio-Track STT Bridge (ffmpeg + local/cohere-transcribe)
// -----------------------------------------------------------------------------

fn stt_post_wav(
    wav_path: &Path,
    stt_url: &str,
    stt_api_key: Option<&str>,
    stt_model: &str,
    stt_language: &str,
) -> Result<String> {
    let mut cmd = Command::new("curl");
    cmd.args(["-fsS", "--max-time", "120", "-X", "POST"]);
    if let Some(key) = stt_api_key.filter(|k| !k.is_empty()) {
        cmd.args(["-H", &format!("Authorization: Bearer {key}")]);
    }
    cmd.args([
        "-F",
        &format!("file=@{}", wav_path.display()),
        "-F",
        &format!("model={stt_model}"),
        "-F",
        &format!("language={stt_language}"),
        "-F",
        "response_format=json",
        stt_url,
    ]);
    let out = cmd.output().context("failed to execute curl for STT request")?;
    ensure!(
        out.status.success(),
        "STT request to {stt_url} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let body = String::from_utf8_lossy(&out.stdout);
    if let Ok(val) = serde_json::from_str::<serde_json::Value>(&body) {
        if let Some(text) = val.get("text").and_then(|t| t.as_str()) {
            return Ok(text.trim().to_string());
        }
    }
    Ok(body.trim().to_string())
}

/// Transcode audio bytes (MP3/WAV/M4A/OGG/FLAC/WebM/OPUS) to 16 kHz mono WAV (chunking >9 min segments)
/// and transcribe via the configured OpenAI-compatible STT endpoint (`local/cohere-transcribe`).
pub fn transcribe_audio_bytes(
    bytes: &[u8],
    ext_hint: &str,
    stt_url: &str,
    stt_api_key: Option<&str>,
    stt_model: &str,
    stt_language: &str,
) -> Result<String> {
    ensure!(!stt_url.is_empty(), "STT URL not configured (set --stt-url / GLIMMER_STT_URL)");
    let t0 = Instant::now();
    let hash = fnv1a_64(bytes);
    let dir = unique_temp_dir("aud", hash);
    std::fs::create_dir_all(&dir)?;
    let _guard = TempDirGuard(dir.clone());

    let ext = ext_hint
        .trim_start_matches('.')
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .collect::<String>();
    let in_path = dir.join(format!("in.{}", if ext.is_empty() { "bin" } else { &ext }));
    std::fs::write(&in_path, bytes)?;

    let seg_pattern = dir.join("seg_%03d.wav");
    let ff = Command::new("ffmpeg")
        .args(["-v", "error", "-y", "-i"])
        .arg(&in_path)
        .args([
            "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
            "-f", "segment", "-segment_time", "540", "-reset_timestamps", "1",
        ])
        .arg(&seg_pattern)
        .output()
        .context("failed to run ffmpeg audio transcode")?;
    ensure!(
        ff.status.success(),
        "ffmpeg audio transcode failed: {}",
        String::from_utf8_lossy(&ff.stderr)
    );

    let mut segs: Vec<PathBuf> = std::fs::read_dir(&dir)?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("wav"))
        .collect();
    segs.sort();
    ensure!(!segs.is_empty(), "ffmpeg produced 0 audio segments");

    let mut parts = Vec::with_capacity(segs.len());
    for (idx, seg) in segs.iter().enumerate() {
        let txt = stt_post_wav(seg, stt_url, stt_api_key, stt_model, stt_language)?;
        if !txt.is_empty() {
            if segs.len() > 1 {
                let start_m = idx * 9;
                parts.push(format!("[{start_m:02}:00+] {txt}"));
            } else {
                parts.push(txt);
            }
        }
    }
    let transcript = parts.join("\n");
    eprintln!(
        "[glimmer-audio] Transcribed {} segment(s) ({} chars) via {stt_model} in {:.1} ms",
        segs.len(),
        transcript.len(),
        t0.elapsed().as_secs_f64() * 1000.0
    );
    Ok(transcript)
}

/// Extract & transcribe the audio track of a video (returns `Ok(None)` cleanly if the video has no audio stream!).
pub fn extract_and_transcribe_video_audio(
    video_bytes: &[u8],
    stt_url: &str,
    stt_api_key: Option<&str>,
    stt_model: &str,
    stt_language: &str,
) -> Result<Option<String>> {
    if stt_url.is_empty() {
        return Ok(None);
    }
    let hash = fnv1a_64(video_bytes);
    let tmp_path = unique_temp_file("vidaud", hash, "bin");
    std::fs::write(&tmp_path, video_bytes)?;
    let _guard = TempFileGuard(tmp_path.clone());

    let probe = Command::new("ffprobe")
        .args([
            "-v", "error",
            "-select_streams", "a:0",
            "-show_entries", "stream=codec_type",
            "-of", "csv=p=0",
        ])
        .arg(&tmp_path)
        .output();
    let has_audio = probe
        .ok()
        .is_some_and(|o| o.status.success() && String::from_utf8_lossy(&o.stdout).contains("audio"));
    if !has_audio {
        return Ok(None);
    }
    let text = transcribe_audio_bytes(video_bytes, "mp4", stt_url, stt_api_key, stt_model, stt_language)?;
    if text.trim().is_empty() {
        Ok(None)
    } else {
        Ok(Some(text))
    }
}

// -----------------------------------------------------------------------------
// Native Office Document Ingestion (.docx, .xlsx, .pptx, .csv, .txt, .md)
// Security: Uses a pure character-level tag stripper (no DTD, no external entity /
// XXE expansion, no XInclude, and no network fetches). Archive entries are validated
// against zip-slip traversal and bounded to 16 MiB/entry & 32 MiB cumulative.
// TODO(security): Malware scanning and active-content CDR (macro stripping) for
// untrusted third-party attachments are delegated to upstream ingress proxies.
// -----------------------------------------------------------------------------

fn decode_xml_entities(s: &str) -> String {
    s.replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
}

fn strip_xml_tags(xml: &str, block_tags: &[&str], tab_tags: &[&str]) -> String {
    let mut out = String::with_capacity(xml.len() / 2);
    let mut in_tag = false;
    let mut tag_buf = String::new();
    let mut text_buf = String::new();
    for ch in xml.chars() {
        if ch == '<' {
            if !text_buf.is_empty() {
                out.push_str(&decode_xml_entities(&text_buf));
                text_buf.clear();
            }
            in_tag = true;
            tag_buf.clear();
        } else if ch == '>' && in_tag {
            in_tag = false;
            let t = tag_buf.trim();
            if block_tags.iter().any(|bt| t == *bt || t.starts_with(&format!("{bt} "))) {
                if !out.ends_with('\n') {
                    out.push('\n');
                }
            } else if tab_tags.iter().any(|tt| t == *tt || t.starts_with(&format!("{tt} "))) {
                out.push('\t');
            }
        } else if in_tag {
            tag_buf.push(ch);
        } else {
            text_buf.push(ch);
        }
    }
    if !text_buf.is_empty() {
        out.push_str(&decode_xml_entities(&text_buf));
    }
    out.trim().to_string()
}

const MAX_OFFICE_ENTRY_BYTES: u64 = 16 * 1024 * 1024;
const MAX_OFFICE_ARCHIVE_BYTES: usize = 32 * 1024 * 1024;

fn is_safe_zip_entry(entry: &str) -> bool {
    !entry.is_empty()
        && !entry.starts_with('/')
        && !entry.starts_with('\\')
        && !entry.contains("..")
        && !entry.contains('\0')
}

fn unzip_list(zip_path: &Path) -> Result<Vec<String>> {
    let out = Command::new("unzip")
        .args(["-Z1"])
        .arg(zip_path)
        .output()
        .context("failed to execute unzip (is unzip installed?)")?;
    ensure!(out.status.success(), "unzip -Z1 failed: {}", String::from_utf8_lossy(&out.stderr));
    Ok(String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(|s| s.trim().to_string())
        .filter(|s| is_safe_zip_entry(s))
        .collect())
}

fn unzip_entry(zip_path: &Path, entry: &str) -> Result<String> {
    use std::io::Read as _;
    ensure!(is_safe_zip_entry(entry), "unsafe zip entry path rejected: {entry}");
    let mut child = Command::new("unzip")
        .args(["-p"])
        .arg(zip_path)
        .arg("--")
        .arg(entry)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .context("failed to spawn unzip -p")?;
    let mut buf = Vec::new();
    if let Some(stdout) = child.stdout.take() {
        stdout
            .take(MAX_OFFICE_ENTRY_BYTES + 1)
            .read_to_end(&mut buf)
            .context("failed reading unzip -p stdout")?;
    }
    if buf.len() as u64 > MAX_OFFICE_ENTRY_BYTES {
        let _ = child.kill();
        let _ = child.wait();
        bail!(
            "Office archive entry '{entry}' exceeded max decompressed size ({MAX_OFFICE_ENTRY_BYTES} bytes)"
        );
    }
    let status = child.wait().context("failed waiting for unzip -p")?;
    ensure!(status.success(), "unzip -p {entry} failed");
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn parse_xlsx_shared_strings(xml: &str) -> Vec<String> {
    let mut strings = Vec::new();
    let mut rest = xml;
    while let Some(s) = rest.find("<si") {
        let Some(gt) = rest[s..].find('>') else { break };
        let after = &rest[s + gt + 1..];
        let Some(e) = after.find("</si>") else { break };
        strings.push(strip_xml_tags(&after[..e], &[], &[]));
        rest = &after[e + 5..];
    }
    strings
}

fn parse_xlsx_sheet(xml: &str, shared: &[String]) -> String {
    let mut rows_out = Vec::new();
    let mut rest = xml;
    while let Some(rs) = rest.find("<row") {
        let Some(gt) = rest[rs..].find('>') else { break };
        let after = &rest[rs + gt + 1..];
        let Some(re) = after.find("</row>") else { break };
        let row_xml = &after[..re];
        let mut cells = Vec::new();
        let mut crest = row_xml;
        while let Some(cs) = crest.find("<c ") {
            let Some(cgt) = crest[cs..].find('>') else { break };
            let tag_hdr = &crest[cs..cs + cgt];
            let is_shared = tag_hdr.contains("t=\"s\"");
            let is_inline = tag_hdr.contains("t=\"inlineStr\"");
            if tag_hdr.ends_with('/') {
                crest = &crest[cs + cgt + 1..];
                continue;
            }
            let cafter = &crest[cs + cgt + 1..];
            let Some(ce) = cafter.find("</c>") else { break };
            let cell_body = &cafter[..ce];
            let val = if is_inline {
                strip_xml_tags(cell_body, &[], &[])
            } else if let Some(vs) = cell_body.find("<v>") {
                let vafter = &cell_body[vs + 3..];
                let raw_v = vafter.split("</v>").next().unwrap_or("").trim();
                if is_shared {
                    raw_v
                        .parse::<usize>()
                        .ok()
                        .and_then(|idx| shared.get(idx))
                        .cloned()
                        .unwrap_or_else(|| raw_v.to_string())
                } else {
                    decode_xml_entities(raw_v)
                }
            } else {
                String::new()
            };
            cells.push(val.replace('\n', " "));
            crest = &cafter[ce + 4..];
        }
        if cells.iter().any(|c| !c.is_empty()) {
            rows_out.push(cells.join("\t"));
        }
        rest = &after[re + 6..];
    }
    rows_out.join("\n")
}

/// Extract clean structured text from Office documents (`.docx`, `.xlsx`, `.pptx`) or plain text/CSV/Markdown!
pub fn extract_office_document_text(bytes: &[u8], hint: &str) -> Result<String> {
    let lower = hint.to_lowercase();
    let is_zip = bytes.starts_with(b"PK\x03\x04");
    if !is_zip {
        // Plain text / CSV / TSV / Markdown / JSON / XML / HTML
        let raw = String::from_utf8_lossy(bytes).into_owned();
        if lower.contains("html") {
            return Ok(strip_xml_tags(&raw, &["/p", "/div", "/tr", "/li", "br", "br/"], &["/td", "/th"]));
        }
        return Ok(raw);
    }

    let hash = fnv1a_64(bytes);
    let tmp_zip = unique_temp_file("doc", hash, "zip");
    std::fs::write(&tmp_zip, bytes)?;
    let _guard = TempFileGuard(tmp_zip.clone());
    let entries = unzip_list(&tmp_zip)?;

    // 1. DOCX
    if entries.iter().any(|e| e == "word/document.xml") || lower.contains("docx") || lower.contains("wordprocessingml") {
        let xml = unzip_entry(&tmp_zip, "word/document.xml")?;
        let text = strip_xml_tags(&xml, &["/w:p", "/w:tr", "w:br", "w:br/"], &["w:tab", "w:tab/", "/w:tc"]);
        return Ok(text);
    }

    // 2. XLSX
    if entries.iter().any(|e| e.starts_with("xl/worksheets/sheet")) || lower.contains("xlsx") || lower.contains("spreadsheetml") {
        let mut total_bytes: usize = 0;
        let shared = if entries.iter().any(|e| e == "xl/sharedStrings.xml") {
            let xml = unzip_entry(&tmp_zip, "xl/sharedStrings.xml")?;
            total_bytes = total_bytes.saturating_add(xml.len());
            ensure!(
                total_bytes <= MAX_OFFICE_ARCHIVE_BYTES,
                "Office archive exceeded max total decompressed size ({MAX_OFFICE_ARCHIVE_BYTES} bytes)"
            );
            parse_xlsx_shared_strings(&xml)
        } else {
            Vec::new()
        };
        let mut sheets: Vec<String> = entries
            .iter()
            .filter(|e| e.starts_with("xl/worksheets/sheet") && e.ends_with(".xml"))
            .cloned()
            .collect();
        sheets.sort_by_key(|s| {
            s.trim_start_matches("xl/worksheets/sheet")
                .trim_end_matches(".xml")
                .parse::<usize>()
                .unwrap_or(9999)
        });
        let mut sections = Vec::new();
        for (i, sh) in sheets.iter().enumerate() {
            let xml = unzip_entry(&tmp_zip, sh)?;
            total_bytes = total_bytes.saturating_add(xml.len());
            ensure!(
                total_bytes <= MAX_OFFICE_ARCHIVE_BYTES,
                "Office archive exceeded max total decompressed size ({MAX_OFFICE_ARCHIVE_BYTES} bytes)"
            );
            let table = parse_xlsx_sheet(&xml, &shared);
            if !table.is_empty() {
                sections.push(format!("[Sheet {}]\n{table}", i + 1));
            }
        }
        return Ok(sections.join("\n\n"));
    }

    // 3. PPTX
    if entries.iter().any(|e| e.starts_with("ppt/slides/slide")) || lower.contains("pptx") || lower.contains("presentationml") {
        let mut total_bytes: usize = 0;
        let mut slides: Vec<String> = entries
            .iter()
            .filter(|e| e.starts_with("ppt/slides/slide") && e.ends_with(".xml"))
            .cloned()
            .collect();
        slides.sort_by_key(|s| {
            s.trim_start_matches("ppt/slides/slide")
                .trim_end_matches(".xml")
                .parse::<usize>()
                .unwrap_or(9999)
        });
        let mut sections = Vec::new();
        for (i, sl) in slides.iter().enumerate() {
            let xml = unzip_entry(&tmp_zip, sl)?;
            total_bytes = total_bytes.saturating_add(xml.len());
            ensure!(
                total_bytes <= MAX_OFFICE_ARCHIVE_BYTES,
                "Office archive exceeded max total decompressed size ({MAX_OFFICE_ARCHIVE_BYTES} bytes)"
            );
            let body = strip_xml_tags(&xml, &["/a:p", "/a:tr"], &["/a:tc"]);
            if !body.is_empty() {
                sections.push(format!("[Slide {}]\n{body}", i + 1));
            }
        }
        return Ok(sections.join("\n\n"));
    }

    bail!("unsupported ZIP archive format (expected .docx, .xlsx, or .pptx)")
}

struct TempFileGuard(PathBuf);
impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

struct TempDirGuard(PathBuf);
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Fast zero-dependency binary PPM (`P6`) parser for zero-PNG `pdftoppm` output!
fn parse_ppm_p6(data: &[u8]) -> Result<(Vec<u8>, u32, u32)> {
    let mut i = 0usize;
    let next_tok = |idx: &mut usize| -> Option<String> {
        while *idx < data.len() {
            if data[*idx].is_ascii_whitespace() {
                *idx += 1;
            } else if data[*idx] == b'#' {
                while *idx < data.len() && data[*idx] != b'\n' {
                    *idx += 1;
                }
            } else {
                break;
            }
        }
        let start = *idx;
        while *idx < data.len() && !data[*idx].is_ascii_whitespace() && data[*idx] != b'#' {
            *idx += 1;
        }
        if *idx > start {
            Some(String::from_utf8_lossy(&data[start..*idx]).into_owned())
        } else {
            None
        }
    };
    let magic = next_tok(&mut i).context("empty PPM stream")?;
    ensure!(magic == "P6", "expected binary PPM P6, got {magic:?}");
    let w: u32 = next_tok(&mut i).context("missing PPM width")?.parse()?;
    let h: u32 = next_tok(&mut i).context("missing PPM height")?.parse()?;
    let maxv: u32 = next_tok(&mut i).context("missing PPM maxval")?.parse()?;
    ensure!(maxv == 255, "unsupported PPM maxval {maxv}");
    ensure!(i < data.len() && data[i].is_ascii_whitespace(), "malformed PPM header");
    i += 1; // single whitespace byte separating header from raw RGB8 payload
    let expected = (w as usize) * (h as usize) * 3;
    ensure!(
        data.len() >= i + expected,
        "truncated PPM payload: {} < {}",
        data.len() - i,
        expected
    );
    Ok((data[i..i + expected].to_vec(), w, h))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zip_entry_validator_blocks_traversal_and_nulls() {
        assert!(is_safe_zip_entry("word/document.xml"));
        assert!(is_safe_zip_entry("xl/worksheets/sheet1.xml"));
        assert!(!is_safe_zip_entry(""));
        assert!(!is_safe_zip_entry("../etc/passwd"));
        assert!(!is_safe_zip_entry("word/../../etc/passwd"));
        assert!(!is_safe_zip_entry("/etc/passwd"));
        assert!(!is_safe_zip_entry("\\windows\\system32"));
        assert!(!is_safe_zip_entry("word/doc\0.xml"));
    }
}
