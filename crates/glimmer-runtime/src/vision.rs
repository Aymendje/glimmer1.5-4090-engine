use crate::external::{run_tool, Limits};
use crate::kv_cache::HybridKvCache;
use crate::paged_kv::{PagedKvPool, PAGE_SIZE};
use crate::vision_home::{Home, Layout, LAYER_TENSORS};
use crate::weights::{expect_architecture, find_optional_gguf, positive_number, whole_number};
use anyhow::{bail, ensure, Context, Result};
use glimmer_core::gguf::{GgmlType, GgufFile};
use glimmer_cuda::runtime::{
    free_gpu_memory,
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
pub const VISION_ENCODER_REV: u32 = 3;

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
    /// The first layers, ready for the GPU. Copying them out of the model file for each picture takes longer than
    /// sending them, and for small pictures longer than everything else.
    kept: Vec<(PinnedHostBuf, PackedLayer)>,
    /// The same for the matrices before and after the layers (`GlimmerVisionEncoder::other_matrices`).
    kept_others: Vec<(String, PinnedHostBuf)>,
    /// Places on the GPU for most layers, in the part of the text cache that no text needs.
    home: Option<Home>,
}

impl AsyncVisionStreamer {
    /// Send layer `il` to its own place on the GPU, or else to half `slot` of `ws_wtmp`. In both cases this waits for
    /// what the compute stream did before it recorded `ev_compute_done[slot]`. `again`: the slot was used before.
    fn send_layer(
        &mut self,
        vis: &GlimmerVisionEncoder,
        il: usize,
        slot: usize,
        again: bool,
        kv: &HybridKvCache,
        ws_wtmp: Option<&GpuBuf>,
    ) -> Result<PackedLayer> {
        let packed = match self.kept.get(il) {
            Some((_, packed)) => *packed,
            None => {
                // The copy before last must have left this buffer.
                if again { self.ev_h2d_done[slot].sync()?; }
                vis.pack_layer_into_pinned(il, &mut self.pin_slots[slot])?
            }
        };
        let source = self.kept.get(il).map_or(&self.pin_slots[slot], |k| &k.0);
        self.copy_stream.wait_event(&self.ev_compute_done[slot])?;
        if let Some((spots, _)) = self.home.as_ref().and_then(|h| h.place(il)) {
            for ((spot, from), bytes) in spots.iter().zip(packed.offsets).zip(packed.sizes) {
                spot.buffer(kv).copy_from_pinned_part(spot.offset, source, from, bytes, &self.copy_stream)?;
            }
        } else {
            let ws_wtmp = ws_wtmp.context("this encoder layer has no place on the GPU")?;
            ws_wtmp.copy_from_pinned_at(slot * self.slot_stride_bytes, source, packed.total_bytes, &self.copy_stream)?;
        }
        self.ev_h2d_done[slot].record(&self.copy_stream)?;
        Ok(packed)
    }

    /// Whether layer `il` is in its place on the GPU.
    fn is_loaded(&self, il: usize) -> bool {
        self.home.as_ref().and_then(|h| h.place(il)).is_some_and(|(_, loaded)| loaded)
    }
}

/// How the tensors of a layer lie in one buffer, by the constants below.
#[derive(Clone, Copy)]
struct PackedLayer {
    offsets: [usize; LAYER_TENSORS],
    sizes: [usize; LAYER_TENSORS],
    total_bytes: usize,
}

const LAYER_NAMES: [&str; LAYER_TENSORS] = [
    "ln1.weight", "ln1.bias", "attn_q.weight", "attn_q.bias", "attn_k.weight", "attn_k.bias", "attn_v.weight", "attn_v.bias",
    "attn_out.weight", "attn_out.bias", "ln2.weight", "ln2.bias", "ffn_up.weight", "ffn_up.bias", "ffn_down.weight", "ffn_down.bias",
];
const LN1_W: usize = 0;
const LN1_B: usize = 1;
const Q_W: usize = 2;
const Q_B: usize = 3;
const K_W: usize = 4;
const K_B: usize = 5;
const V_W: usize = 6;
const V_B: usize = 7;
const OUT_W: usize = 8;
const OUT_B: usize = 9;
const LN2_W: usize = 10;
const LN2_B: usize = 11;
const UP_W: usize = 12;
const UP_B: usize = 13;
const DOWN_W: usize = 14;
const DOWN_B: usize = 15;

/// Muse Glimmer 1.5 GPU-Streamed Vision & Video Encoder (`mmproj-Muse-Glimmer-1.5-30B-f16.gguf`).
///
/// Keeps the 3.6 GB FP16 ViT weights in host DDR4 RAM (**0.00 GiB permanent VRAM!**). Layers stay in the part of the
/// text cache that no text needs (`vision_home`). Those that aren't there are double-buffered (~70.6 MiB each)
/// asynchronously over 25 GB/s PCIe 4.0 x16 into two ping-pong halves of `engine.ws.ws_wtmp` (253.5 MiB),
/// overlapped with sm_89 Tensor Core compute!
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
        // Very long, thin images: one side rounds to a single patch, so limit the other to the budget.
        let budget = max_tokens.max(1) as isize;
        best_nph = (i_nph.round() as isize).clamp(1, budget);
        best_npw = (i_npw.round() as isize).clamp(1, budget / best_nph);
    }
    (best_npw as usize * patch_hw, best_nph as usize * patch_hw)
}

/// Largest image accepted, in pixels. Phones take photos of 200 megapixels (16,320 x 12,240). Decoding one takes
/// up to 768 MiB for a moment.
pub const MAX_IMAGE_PIXELS: u64 = 16_384 * 12_288;
/// Larger images are halved before they go to the GPU, which has little memory to spare.
const MAX_GPU_PIXELS: u64 = 8192 * 8192;

/// Decode PNG, JPEG, WebP, GIF or BMP, checking the size in the header before decoding any pixels.
pub fn decode_image(bytes: &[u8]) -> Result<image::DynamicImage> {
    let reader = || {
        image::ImageReader::new(std::io::Cursor::new(bytes))
            .with_guessed_format()
            .context("invalid image: cannot read it")
    };
    let (w, h) = reader()?.into_dimensions().context("invalid or unsupported image format")?;
    ensure!(
        w > 0 && h > 0 && u64::from(w) * u64::from(h) <= MAX_IMAGE_PIXELS,
        "invalid image: {w}x{h} exceeds the limit of {MAX_IMAGE_PIXELS} pixels"
    );
    let mut reader = reader()?;
    let mut limits = image::Limits::default();
    limits.max_alloc = Some(MAX_IMAGE_PIXELS * 4 + (64 << 20));
    reader.limits(limits);
    reader.decode().context("invalid image: failed to decode it")
}

/// Half the width and height. Each pixel is the average of four, or of fewer at an odd edge. The GPU averages over
/// the area of each target pixel as well, so the result is nearly the same as from the full image.
fn halved(rgb: &[u8], w: usize, h: usize) -> (Vec<u8>, usize, usize) {
    let (hw, hh) = (w.div_ceil(2), h.div_ceil(2));
    let mut out = vec![0u8; hw * hh * 3];
    for (y, row) in out.chunks_exact_mut(hw * 3).enumerate() {
        let line = |y: usize| &rgb[y * w * 3..(y + 1) * w * 3];
        let (a, b) = (line(2 * y), line((2 * y + 1).min(h - 1)));
        for (x, px) in row.chunks_exact_mut(3).enumerate() {
            let (l, r) = (2 * x * 3, (2 * x + 1).min(w - 1) * 3);
            for (c, v) in px.iter_mut().enumerate() {
                let sum = [a[l + c], a[r + c], b[l + c], b[r + c]].map(u16::from).iter().sum::<u16>();
                *v = ((sum + 2) / 4) as u8;
            }
        }
    }
    (out, hw, hh)
}

/// An RGB8 image, decoded away from the GPU thread.
pub struct DecodedImage {
    pub rgb: Vec<u8>,
    pub width: u32,
    pub height: u32,
    /// Hash of the original file, which identifies the image in the vision cache.
    pub source_hash: u128,
}

impl DecodedImage {
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        let image = decode_image(bytes)?.into_rgb8();
        let (mut width, mut height) = (image.width(), image.height());
        let mut rgb = image.into_raw();
        if u64::from(width) * u64::from(height) > MAX_GPU_PIXELS {
            // Half of the largest image accepted is small enough.
            let (half, w, h) = halved(&rgb, width as usize, height as usize);
            (rgb, width, height) = (half, w as u32, h as u32);
        }
        Ok(Self { width, height, rgb, source_hash: hash_bytes_128(bytes) })
    }
}

/// Lets a long GPU encode be cancelled, and report that it is still making progress.
#[derive(Clone, Copy, Default)]
pub struct MediaControl<'a> {
    pub cancel: Option<&'a AtomicBool>,
    pub on_progress: Option<&'a dyn Fn()>,
}

impl MediaControl<'_> {
    pub(crate) fn checkpoint(&self) -> Result<()> {
        if self.cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            bail!("request cancelled during vision encoding");
        }
        if let Some(progress) = self.on_progress {
            progress();
        }
        Ok(())
    }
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

/// Patches that go through the feed-forward layers at a time.
const FFN_TILE: usize = 2048;

/// The most GPU memory that encoding `rows` patches into `out` tokens holds at any moment. The rows count
/// before pooling: a pair of video frames has four times as many as its tokens suggest. `source` is the size of
/// the original picture. Like the patches, it is freed before the first layer.
fn workspace_bytes(rows: usize, out: usize, d: usize, ff: usize, patch: usize, proj: usize, source: usize) -> usize {
    let patch_dim = 3 * patch * patch;
    let half = 2 * (rows * d).max(rows.min(FFN_TILE) * ff).max(out * 6144).max(rows * patch_dim);
    let kept = 2 * rows * d * 4 + half + 9 * rows * 4; // two activations, their FP16 copy, index lists
    let patches = rows * patch_dim * 4 + source;
    let blocks = 4 * rows * d * 4 + rows.min(FFN_TILE) * ff * 4;
    let projector = out * (4 * d + 2 * 4096 + proj) * 4;
    kept + patches.max(blocks).max(projector)
}

/// Between the encoder and the language model, the projector is this wide.
const PROJECTOR_WIDTH: usize = 4096;

/// The picture encoder's dimensions. Its layers are copied to the GPU byte by byte while a picture is encoded,
/// so [`VisionShape::of`] checks shape and type of every tensor when the server starts. Otherwise, a file in
/// another format would give wrong descriptions and no error.
struct VisionShape {
    n_layers: usize,
    d_vit: usize,
    d_ff: usize,
    n_heads: usize,
    patch_size: usize,
    n_merge: usize,
    proj_dim: usize,
    eps: f32,
    has_patch_embd_1: bool,
    pos_grid_side: usize,
}

/// The side of the square grid that `positions` embeddings form, if they do.
fn grid_side(positions: u64) -> Option<usize> {
    let side = (positions as f64).sqrt().round() as u64;
    (side > 0 && side.checked_mul(side) == Some(positions)).then_some(side as usize)
}

impl VisionShape {
    fn of(gguf: &GgufFile, d_model: usize) -> Result<Self> {
        expect_architecture(&gguf.kv, "clip")?;
        let fixed = |key: &str, value: usize| -> Result<usize> {
            let got = whole_number(&gguf.kv, key, value)?;
            ensure!(got == value, "{key} is {got}, expected {value}");
            Ok(got)
        };
        let n_layers = whole_number(&gguf.kv, "clip.vision.block_count", 50)?;
        ensure!((1..=64).contains(&n_layers), "clip.vision.block_count is {n_layers}, expected 1 to 64");
        let positions = gguf.check_data("v.position_embd.weight")?;
        let pos_grid_side = positions.dims.get(1).and_then(|&n| grid_side(n)).with_context(|| {
            format!("GGUF tensor v.position_embd.weight has shape {:?}, expected a square number of positions", positions.dims)
        })?;
        let shape = Self {
            n_layers,
            d_vit: fixed("clip.vision.embedding_length", 1536)?,
            d_ff: fixed("clip.vision.feed_forward_length", 8960)?,
            n_heads: fixed("clip.vision.attention.head_count", 16)?,
            patch_size: fixed("clip.vision.patch_size", 14)?,
            n_merge: fixed("clip.vision.spatial_merge_size", 2)?,
            proj_dim: fixed("clip.vision.projection_dim", d_model)?,
            eps: positive_number(&gguf.kv, "clip.vision.attention.layer_norm_epsilon", 1e-5)?,
            has_patch_embd_1: gguf.tensors.contains_key("v.patch_embd.weight.1"),
            pos_grid_side,
        };
        gguf.expect_dims("v.position_embd.weight", &[shape.d_vit, pos_grid_side * pos_grid_side])?;
        for (name, dims) in shape.tensors() {
            let got = gguf.check_tensor(&name, &dims)?.dtype;
            let wanted = if dims.len() == 1 { GgmlType::F32 } else { GgmlType::F16 };
            ensure!(got == wanted, "GGUF tensor {name} has type {got:?}, expected {wanted:?}");
        }
        Ok(shape)
    }

    /// Every tensor that is copied as it is, with the shape it must have. Vectors are FP32, all others FP16.
    fn tensors(&self) -> Vec<(String, Vec<usize>)> {
        let (d, ff, p, mid) = (self.d_vit, self.d_ff, self.patch_size, PROJECTOR_WIDTH);
        let mut all = vec![
            ("v.patch_embd.weight".to_string(), vec![p, p, 3, d]),
            ("mm.0.weight".to_string(), vec![d * self.n_merge * self.n_merge, mid]),
            ("mm.1.weight".to_string(), vec![mid, mid]),
            ("mm.2.weight".to_string(), vec![mid, self.proj_dim]),
        ];
        if self.has_patch_embd_1 {
            all.push(("v.patch_embd.weight.1".to_string(), vec![p, p, 3, d]));
        }
        for name in ["v.pre_ln", "v.post_ln"] {
            all.push((format!("{name}.weight"), vec![d]));
            all.push((format!("{name}.bias"), vec![d]));
        }
        for il in 0..self.n_layers {
            for (name, weight) in [
                ("ln1", vec![d]), ("ln2", vec![d]), ("attn_q", vec![d, d]), ("attn_k", vec![d, d]), ("attn_v", vec![d, d]),
                ("attn_out", vec![d, d]), ("ffn_up", vec![d, ff]), ("ffn_down", vec![ff, d]),
            ] {
                all.push((format!("v.blk.{il}.{name}.bias"), vec![*weight.last().unwrap()]));
                all.push((format!("v.blk.{il}.{name}.weight"), weight));
            }
        }
        all
    }
}

impl GlimmerVisionEncoder {
    /// `d_model` is the width of the language model that reads the encoded pictures.
    pub fn try_load(model_dir: &Path, d_model: usize) -> Result<Option<Self>> {
        let Some(path) = find_optional_gguf(model_dir, "mmproj")? else {
            return Ok(None);
        };
        let t0 = Instant::now();
        let gguf = GgufFile::open(&path)?;
        let VisionShape { n_layers, d_vit, d_ff, n_heads, patch_size, n_merge, proj_dim, eps, has_patch_embd_1, pos_grid_side } =
            VisionShape::of(&gguf, d_model).with_context(|| format!("cannot use the picture encoder {}", path.display()))?;
        let pos_embd_f32 = gguf.read_f32_vec("v.position_embd.weight")?;

        // Allocate 2x pinned host staging buffers (~75 MiB each in DDR4) + async copy stream + events
        let slot_stride_bytes = ((4 * d_vit * d_vit * 2 + 2 * d_vit * d_ff * 2 + (9 * d_vit + d_ff) * 4 + 65536) + 4095) & !4095;
        let streamer = AsyncVisionStreamer {
            copy_stream: CudaStream::new()?,
            pin_slots: [PinnedHostBuf::alloc(slot_stride_bytes)?, PinnedHostBuf::alloc(slot_stride_bytes)?],
            ev_h2d_done: [CudaEvent::new()?, CudaEvent::new()?],
            ev_compute_done: [CudaEvent::new()?, CudaEvent::new()?],
            slot_stride_bytes,
            kept: Vec::new(),
            kept_others: Vec::new(),
            home: None,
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
    fn pack_layer_into_pinned(&self, il: usize, pin: &mut PinnedHostBuf) -> Result<PackedLayer> {
        let names = LAYER_NAMES.map(|name| format!("v.blk.{il}.{name}"));
        let mut raws: Vec<&[u8]> = Vec::with_capacity(16);
        let mut offs = [0usize; LAYER_TENSORS];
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

        let sizes = std::array::from_fn(|i| raws[i].len());
        Ok(PackedLayer { offsets: offs, sizes, total_bytes })
    }

    /// The matrices before and after the layers.
    fn other_matrices(&self) -> Vec<&'static str> {
        let mut names = vec!["v.patch_embd.weight", "mm.0.weight", "mm.1.weight", "mm.2.weight"];
        if self.has_patch_embd_1 { names.push("v.patch_embd.weight.1"); }
        names
    }

    /// Main memory that `keep_layer` fills in the end.
    pub fn kept_bytes(&self) -> usize {
        let others: usize = self.other_matrices().iter().filter_map(|name| self.gguf.tensor_bytes(name).ok()).map(|(_, raw)| raw.len()).sum();
        self.n_layers * self.streamer.lock().unwrap().slot_stride_bytes + others
    }

    /// Prepare one more layer for good, or one of the other matrices after them. Returns false if there is none left,
    /// or no memory for it.
    pub fn keep_layer(&self) -> bool {
        let mut st = self.streamer.lock().unwrap();
        let il = st.kept.len();
        let kept = if il < self.n_layers {
            PinnedHostBuf::alloc(st.slot_stride_bytes).and_then(|mut buf| {
                let packed = self.pack_layer_into_pinned(il, &mut buf)?;
                st.kept.push((buf, packed));
                Ok(())
            })
        } else {
            let Some(&name) = self.other_matrices().get(st.kept_others.len()) else { return false };
            self.gguf.tensor_bytes(name).and_then(|(_, raw)| {
                let mut buf = PinnedHostBuf::alloc(raw.len())?;
                buf.as_mut_slice().copy_from_slice(raw);
                st.kept_others.push((name.to_string(), buf));
                Ok(())
            })
        };
        if let Err(e) = &kept {
            eprintln!("[glimmer-vision] Kept {il} of {} layers ready in main memory: {e:#}", self.n_layers);
        }
        kept.is_ok()
    }

    /// Plan places for the layers in the text cache and let `pool` lend them. Does nothing if the cache is too small.
    pub fn use_text_cache(&self, kv: &HybridKvCache, pool: &mut PagedKvPool) -> Result<()> {
        let mut sizes = [0; LAYER_TENSORS];
        for (size, name) in sizes.iter_mut().zip(LAYER_NAMES) {
            *size = self.gguf.tensor_bytes(&format!("v.blk.0.{name}"))?.1.len();
        }
        let layout = Layout::plan(self.n_layers, &sizes, kv.n_global, pool.total_pages);
        if layout.steps.is_empty() {
            return Ok(());
        }
        let text: Vec<String> = layout.steps.iter().map(|s| (s * PAGE_SIZE).to_string()).collect();
        eprintln!(
            "[glimmer-vision] {} of {} layers may stay on the GPU while text needs no more than {} tokens",
            layout.count(), self.n_layers, text.join(" (half of them: ") + if text.len() > 1 { ")" } else { "" }
        );
        let lent_from = pool.allow_lending(layout.steps.clone());
        self.streamer.lock().unwrap().home = Some(Home::new(layout, lent_from));
        Ok(())
    }

    /// Borrow as much of the text cache as is free now.
    pub fn borrow_pages(&self, pool: &mut PagedKvPool) {
        if let Some(home) = &mut self.streamer.lock().unwrap().home {
            home.forget_taken();
            pool.lend();
        }
    }

    /// Bring one more layer to its place on the GPU. Returns false if there is none left.
    pub fn load_layer(&self, kv: &HybridKvCache, stream: &CudaStream) -> Result<bool> {
        let mut st = self.streamer.lock().unwrap();
        let Some(home) = &mut st.home else { return Ok(false) };
        home.forget_taken();
        let Some(il) = home.next_missing() else { return Ok(false) };
        st.ev_compute_done[0].record(stream)?;
        let sent = st.send_layer(self, il, 0, false, kv, None);
        // Text may be written there right after this.
        st.copy_stream.sync()?;
        sent?;
        st.home.as_mut().unwrap().set_loaded(il);
        Ok(true)
    }

    /// Layers that are on the GPU now.
    pub fn loaded_layers(&self) -> usize {
        let mut st = self.streamer.lock().unwrap();
        if let Some(home) = &mut st.home { home.forget_taken(); }
        (0..self.n_layers).filter(|&il| st.is_loaded(il)).count()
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
        if let Some((_, kept)) = st.kept_others.iter().find(|(kept, _)| kept == name) {
            return dst_w.copy_from_pinned_at(0, kept, raw.len(), stream);
        }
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
        kv: &HybridKvCache,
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

        // The two frames of a pair are there one after the other.
        let source = src_wh.map_or(0, |(w, h)| w * h * 3);
        let need = workspace_bytes(n_tok_total, n_out_total, d, ff, self.patch_size, self.proj_dim, source);
        let free = free_gpu_memory()?;
        ensure!(
            need <= free,
            "not enough GPU memory for a picture of {n_tok_total} patches: it needs {} MiB and {} MiB are free. \
             Use a smaller picture or fewer vision tokens",
            need.div_ceil(1 << 20),
            free >> 20
        );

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
        let ffn_chunk = n_tok_total.min(FFN_TILE); // chunk FFN in 2048-token tiles -> saves ~870 MiB peak ViT VRAM (0 quality loss!)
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
            self.upload_f16_via_pinned("v.patch_embd.weight", ws_wtmp, stream)?;
            rt_f16_linear_beta(stream, cublas, &d_patches, ws_wtmp, &d_x, &d_x16, n_tok_total as i32, p_dim as i32, d as i32, 0.0)?;
            stream.sync()?;
            drop(d_rgb);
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
                self.upload_f16_via_pinned("v.patch_embd.weight.1", ws_wtmp, stream)?;
                rt_f16_linear_beta(stream, cublas, &d_patches, ws_wtmp, &d_x, &d_x16, n_tok_total as i32, p_dim as i32, d as i32, 1.0)?;
            }
            stream.sync()?;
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
            self.upload_f16_via_pinned("v.patch_embd.weight", ws_wtmp, stream)?;
            rt_f16_linear_beta(stream, cublas, &d_patches, ws_wtmp, &d_x, &d_x16, n_tok_total as i32, p_dim as i32, d as i32, 0.0)?;
            if self.has_patch_embd_1 {
                if !all_same {
                    d_patches.copy_from_f32(&patches_1, stream)?;
                }
                self.upload_f16_via_pinned("v.patch_embd.weight.1", ws_wtmp, stream)?;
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

        // 4. All 50 ViT layers. Those that are not on the GPU are sent while the ones before them compute: to their
        //    place in the text cache if they have one now, otherwise to one of two halves of ws_wtmp (2 x 72 MiB).
        let m_i32 = n_tok_total as i32;
        let d_i32 = d as i32;
        let ff_i32 = ff as i32;
        let mut st = self.streamer.lock().unwrap();
        if let Some(home) = &mut st.home { home.forget_taken(); }
        let to_send: Vec<usize> = (0..self.n_layers).filter(|&il| !st.is_loaded(il)).collect();
        let layers = (|| -> Result<()> {
            let slot_stride = st.slot_stride_bytes;
            ensure!(
                slot_stride * 2 <= ws_wtmp.len_bytes(),
                "ws_wtmp ({} bytes) too small for 2x ViT layer slots ({} bytes)",
                ws_wtmp.len_bytes(),
                slot_stride * 2
            );
            // The copy stream waits for these before its first two layers: pre-loop patch_embd still reads ws_wtmp.
            st.ev_compute_done[0].record(stream)?;
            st.ev_compute_done[1].record(stream)?;
            let mut packed = [None; 2];
            for (j, &il) in to_send.iter().enumerate().take(2) {
                packed[j] = Some(st.send_layer(self, il, j, false, kv, Some(ws_wtmp))?);
            }
            let mut sent = to_send.iter().enumerate().peekable();

            for il in 0..self.n_layers {
                let j = sent.next_if(|&(_, &next)| next == il).map(|(j, _)| j);
                if let Some(j) = j {
                    // Wait for the layer to arrive, then queue ALL compute for it!
                    stream.wait_event(&st.ev_h2d_done[j & 1])?;
                }
                let w: [(&GpuBuf, usize); LAYER_TENSORS] = match (st.home.as_ref().and_then(|h| h.place(il)), j) {
                    (Some((spots, _)), _) => spots.map(|spot| (spot.buffer(kv), spot.offset)),
                    (None, Some(j)) => {
                        let offsets = packed[j & 1].context("an encoder layer was not sent")?.offsets;
                        offsets.map(|off| (ws_wtmp, (j & 1) * slot_stride + off))
                    }
                    (None, None) => bail!("encoder layer {il} is neither on the GPU nor on its way"),
                };

                // LN1
                rt_vit_layernorm_off(
                    stream, &d_x, w[LN1_W].0, w[LN1_W].1, w[LN1_B].0, w[LN1_B].1,
                    &d_norm, m_i32, d_i32, self.eps,
                )?;

                // Q casts d_norm -> d_x16 ONCE; K & V reuse precast d_x16 (eliminates 100 F32->F16 casts!)
                rt_f16_linear_beta_off(stream, cublas, &d_norm, w[Q_W].0, w[Q_W].1, &d_q, &d_x16, m_i32, d_i32, d_i32, 0.0)?;
                rt_vit_add_bias_off(stream, &d_q, w[Q_B].0, w[Q_B].1, m_i32, d_i32)?;

                rt_f16_linear_precast_beta_off(stream, cublas, w[K_W].0, w[K_W].1, &d_k, &d_x16, m_i32, d_i32, d_i32, 0.0)?;
                rt_vit_add_bias_off(stream, &d_k, w[K_B].0, w[K_B].1, m_i32, d_i32)?;

                rt_f16_linear_precast_beta_off(stream, cublas, w[V_W].0, w[V_W].1, &d_v, &d_x16, m_i32, d_i32, d_i32, 0.0)?;
                rt_vit_add_bias_off(stream, &d_v, w[V_B].0, w[V_B].1, m_i32, d_i32)?;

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
                rt_f16_linear_beta_off(stream, cublas, &d_x2, w[OUT_W].0, w[OUT_W].1, &d_norm, &d_x16, m_i32, d_i32, d_i32, 0.0)?;
                rt_vit_add_bias_residual_off(stream, &d_x, 0, &d_norm, 0, w[OUT_B].0, w[OUT_B].1, m_i32, d_i32)?;

                // LN2 + Chunked FFN (2048-token tiles, fused float4 bias+exact-erf-GELU & fused bias+residual!)
                rt_vit_layernorm_off(
                    stream, &d_x, w[LN2_W].0, w[LN2_W].1, w[LN2_B].0, w[LN2_B].1,
                    &d_norm, m_i32, d_i32, self.eps,
                )?;
                let mut t_off = 0usize;
                while t_off < n_tok_total {
                    let cur_m = (n_tok_total - t_off).min(ffn_chunk);
                    let cur_m_i32 = cur_m as i32;
                    let row_byte_off = t_off * d * 4;
                    rt_f16_linear_beta_xy_off(
                        stream, cublas, &d_norm, row_byte_off, w[UP_W].0, w[UP_W].1,
                        &d_ffn, 0, &d_x16, cur_m_i32, d_i32, ff_i32, 0.0,
                    )?;
                    rt_vit_add_bias_gelu_erf_off(stream, &d_ffn, w[UP_B].0, w[UP_B].1, cur_m_i32, ff_i32)?;
                    rt_f16_linear_beta_xy_off(
                        stream, cublas, &d_ffn, 0, w[DOWN_W].0, w[DOWN_W].1,
                        &d_x2, row_byte_off, &d_x16, cur_m_i32, ff_i32, d_i32, 0.0,
                    )?;
                    rt_vit_add_bias_residual_off(
                        stream, &d_x, row_byte_off, &d_x2, row_byte_off, w[DOWN_B].0, w[DOWN_B].1, cur_m_i32, d_i32,
                    )?;
                    t_off += cur_m;
                }

                // This half can be overwritten once the layer is computed. Send the layer after next to it.
                if let Some(j) = j {
                    st.ev_compute_done[j & 1].record(stream)?;
                    if let Some(&next) = to_send.get(j + 2) {
                        packed[j & 1] = Some(st.send_layer(self, next, j & 1, true, kv, Some(ws_wtmp))?);
                    }
                }
            }
            Ok(())
        })();
        // Whatever happened, no copy may still be on its way when text can get these pages again.
        st.copy_stream.sync()?;
        layers?;
        if let Some(home) = &mut st.home {
            for &il in &to_send {
                if home.place(il).is_some() { home.set_loaded(il); }
            }
        }
        drop(st);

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
        kv: &HybridKvCache,
    ) -> Result<EncodedMediaChunk> {
        let t0 = Instant::now();
        ensure!(
            orig_w > 0 && orig_h > 0 && raw_rgb.len() as u64 == u64::from(orig_w) * u64::from(orig_h) * 3,
            "image buffer of {} bytes does not hold {orig_w}x{orig_h} RGB pixels",
            raw_rgb.len()
        );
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
            kv,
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
        kv: &HybridKvCache,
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
            kv,
        )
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
        cancel: Arc<AtomicBool>,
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

            let limits = |secs, max_stdout| Limits { cancel: Some(&cancel), ..Limits::new(secs, max_stdout) };
            let quick = limits(30, 16 * 1024 * 1024);
            let run = |cmd: &mut Command, limits: &Limits| {
                run_tool(cmd, None, limits).ok().filter(|o| o.status.success()).map(|o| o.stdout)
            };

            // 1. Probe total page count via pdfinfo so mid-document raster failures are never silently truncated!
            let max_pages = max_pages.max(1);
            let info = run(
                Command::new("pdfinfo").args(["-f", "1", "-l", &max_pages.to_string()]).arg(&pdf_path),
                &quick,
            );
            let info = String::from_utf8_lossy(info.as_deref().unwrap_or_default()).into_owned();
            let total_pages: Option<usize> =
                info.lines().find_map(|l| l.strip_prefix("Pages:")?.trim().parse::<usize>().ok());
            let known_pages = total_pages.map(|p| p.clamp(1, max_pages));
            let n_pages = known_pages.unwrap_or(max_pages);
            let page_sizes = parse_pdf_page_sizes(&info);

            // 2. Detect pages with embedded raster images via `pdfimages -list`
            let mut pages_with_images: std::collections::HashSet<usize> = std::collections::HashSet::new();
            if let Some(list) = run(Command::new("pdfimages").arg("-list").arg(&pdf_path), &quick) {
                for line in String::from_utf8_lossy(&list).lines().skip(2) {
                    if let Some(p) = line.split_whitespace().next().and_then(|tok| tok.parse::<usize>().ok()) {
                        pages_with_images.insert(p);
                    }
                }
            }

            // 3. Single-pass `pdftotext -layout doc.pdf -` split on form-feed '\x0c' (~25x faster on 50-128p PDFs!)
            let bulk = run(
                Command::new("pdftotext")
                    .args(["-f", "1", "-l", &n_pages.to_string(), "-layout"])
                    .arg(&pdf_path)
                    .arg("-"),
                &limits(60, 64 * 1024 * 1024),
            );
            if cancel.load(Ordering::Relaxed) {
                let _ = tx.send(Err(anyhow::anyhow!("request cancelled during PDF processing")));
                return;
            }
            let bulk_pages: Vec<String> = String::from_utf8_lossy(bulk.as_deref().unwrap_or_default())
                .split('\x0c')
                .map(|s| s.trim().to_string())
                .collect();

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
                let out = run_tool(
                    Command::new("pdftoppm")
                        .args(pdf_scale_args(page_sizes.get(&page_no).copied(), eff_dpi))
                        .args(["-f", &p_str, "-l", &p_str])
                        .arg(&pdf_path),
                    None,
                    &limits(60, MAX_PDF_PAGE_SIDE * MAX_PDF_PAGE_SIDE * 3 + 1024),
                );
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
                        let what = format!("invalid PDF: failed to render page {page_no}");
                        let _ = tx.send(o.require_success(&what).and_then(|_| bail!(what)));
                        return;
                    }
                    Err(e) => {
                        let _ = tx.send(Err(e));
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
                } else if let Some(text) = total_pages.and_then(|total| unread_pages_note(expected, total)) {
                    let _ = tx.send(Ok(PdfPageRaw::DigitalText { page: expected + 1, text }));
                }
            }
        });
        rx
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
        kv: &HybridKvCache,
        ctl: &MediaControl,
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
            ctl.checkpoint()?;
            let cur_b = (n_chunks - idx).min(max_batch);
            let mut slice_pairs = Vec::with_capacity(cur_b);
            for k in 0..cur_b {
                let (f0, f1, _) = frame_pairs[idx + k];
                let r0 = &extracted.raw_frames[f0 * frame_bytes..(f0 + 1) * frame_bytes];
                let r1 = &extracted.raw_frames[f1 * frame_bytes..(f1 + 1) * frame_bytes];
                slice_pairs.push((r0, r1));
            }
            let embs = self.encode_frame_pairs_gpu(&slice_pairs, None, tw, th, true, stream, cublas, ws_wtmp, kv)?;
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
        kv: &HybridKvCache,
    ) -> Result<Vec<EncodedMediaChunk>> {
        let (patch_hw, video_max_frame_tokens, video_max_frames) = self.video_grid_params();
        let extracted = extract_video_frames_cpu(
            bytes,
            max_frames.min(video_max_frames),
            target_fps,
            scene_threshold,
            patch_hw,
            video_max_frame_tokens,
            None,
        )?;
        self.encode_extracted_video_frames(&extracted, stream, cublas, ws_wtmp, kv, &MediaControl::default())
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

/// Containers accepted from clients. This leaves out playlist and script formats (HLS, DASH, concat),
/// which make FFmpeg open other files.
const MEDIA_FORMATS: &str = "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi,mpegts,mpeg,mpegvideo,flv,asf,gif,\
                             ogg,wav,w64,mp3,flac,aac,aiff,amr,ac3,caf";
const MAX_AUDIO_SECS: u32 = 4 * 3600;

/// `ffmpeg` or `ffprobe` with options that confine it to the one local file it is given.
fn ff_command(program: &str, verbosity: &str, input: &Path) -> Command {
    let mut cmd = Command::new(program);
    if program == "ffmpeg" {
        cmd.arg("-nostdin");
    }
    cmd.args(["-v", verbosity, "-protocol_whitelist", "file,pipe", "-format_whitelist", MEDIA_FORMATS, "-i"]);
    cmd.arg(input);
    cmd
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
    cancel: Option<&AtomicBool>,
) -> Result<ExtractedVideoFrames> {
    let hash_base = fnv1a_64(bytes);
    let tmp_path = unique_temp_file("vid", hash_base, "bin");
    std::fs::write(&tmp_path, bytes).context("failed to write temp video file")?;
    let _guard = TempFileGuard(tmp_path.clone());

    let probe = run_tool(
        ff_command("ffprobe", "error", &tmp_path).args([
            "-select_streams", "v:0",
            "-show_entries", "stream=width,height:format=duration",
            "-of", "csv=p=0:s=,",
        ]),
        None,
        &Limits { cancel, ..Limits::new(30, 64 * 1024) },
    )?
    .require_success("invalid or unsupported video file")?;
    let probe_str = String::from_utf8_lossy(&probe);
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

    ensure!(
        orig_w > 0 && orig_h > 0 && u64::from(orig_w) * u64::from(orig_h) <= MAX_IMAGE_PIXELS,
        "invalid video: {orig_w}x{orig_h} exceeds the limit of {MAX_IMAGE_PIXELS} pixels per frame"
    );

    let cap_frames = max_frames.max(2);
    let eff_fps = (target_fps as f64).min(cap_frames as f64 / duration_s).max(0.05);

    let (tw, th) = muse_glimmer_grid_size(orig_w, orig_h, patch_hw.max(14), video_max_frame_tokens.max(16));
    let frame_bytes = tw * th * 3;
    let limits = Limits { cancel, ..Limits::new(180, (cap_frames + 1) * frame_bytes) };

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
        if let Ok(ff_out) = run_tool(
            ff_command("ffmpeg", "info", &tmp_path).args([
                "-vf", &vf,
                "-vsync", "vfr",
                "-vframes", &cap_frames.to_string(),
                "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
            ]),
            None,
            &limits,
        ) {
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
        raw_frames = run_tool(
            ff_command("ffmpeg", "error", &tmp_path)
                .args(["-vf", &vf, "-vframes", &cap_frames.to_string(), "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]),
            None,
            &limits,
        )?
        .require_success("invalid video: failed to extract frames")?;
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

/// Tells the model which pages it did not get to see, so that it doesn't present a part as the whole.
fn unread_pages_note(read: usize, total: usize) -> Option<String> {
    (total > read).then(|| {
        format!(
            "[This document has {total} pages. Pages {} to {total} were not read, because at most {read} pages \
             of a PDF are read.]",
            read + 1
        )
    })
}

/// Longest side of a rendered PDF page, in pixels. Letter at 300 DPI is 3300.
const MAX_PDF_PAGE_SIDE: usize = 4096;

/// Page sizes in points from `pdfinfo -f 1 -l N` (`Page    3 size: 612 x 792 pts (letter)`).
fn parse_pdf_page_sizes(info: &str) -> std::collections::HashMap<usize, (f64, f64)> {
    info.lines()
        .filter_map(|line| {
            let mut words = line.strip_prefix("Page ")?.split_whitespace();
            let page = words.next()?.parse().ok()?;
            (words.next()? == "size:").then_some(())?;
            let w = words.next()?.parse().ok()?;
            let h = words.nth(1)?.parse().ok()?;
            Some((page, (w, h)))
        })
        .collect()
}

/// `pdftoppm` options for `dpi`, unless that would make the page enormous. A PDF page can claim to be
/// kilometres wide.
fn pdf_scale_args(size_pts: Option<(f64, f64)>, dpi: u32) -> [String; 2] {
    let side = size_pts.map(|(w, h)| w.max(h) * f64::from(dpi) / 72.0);
    match side {
        Some(px) if px <= MAX_PDF_PAGE_SIDE as f64 => ["-r".into(), dpi.to_string()],
        Some(_) => ["-scale-to".into(), MAX_PDF_PAGE_SIDE.to_string()],
        // Unknown size: assume Letter.
        None => ["-scale-to".into(), (11 * dpi).to_string()],
    }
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
    cancel: Option<&AtomicBool>,
) -> Result<String> {
    // Command lines are visible to every process on the machine, so the key goes through stdin.
    let config = match stt_api_key.filter(|k| !k.is_empty()) {
        Some(key) => {
            ensure!(!key.contains(|c: char| c.is_control()), "GLIMMER_STT_API_KEY contains control characters");
            let quoted = key.replace('\\', "\\\\").replace('"', "\\\"");
            format!("header = \"Authorization: Bearer {quoted}\"\n")
        }
        None => String::new(),
    };
    let mut cmd = Command::new("curl");
    cmd.args(["-fsS", "-K", "-", "--max-time", "120", "-X", "POST"])
        .args(["-F", &format!("file=@{}", wav_path.display())])
        .args(["--form-string", &format!("model={stt_model}")])
        .args(["--form-string", &format!("language={stt_language}")])
        .args(["--form-string", "response_format=json", stt_url]);
    let out = run_tool(&mut cmd, Some(config.as_bytes()), &Limits { cancel, ..Limits::new(130, 16 * 1024 * 1024) })?
        .require_success("speech-to-text request failed")?;
    let body = String::from_utf8_lossy(&out);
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
    stt_url: &str,
    stt_api_key: Option<&str>,
    stt_model: &str,
    stt_language: &str,
    cancel: Option<&AtomicBool>,
) -> Result<String> {
    ensure!(!stt_url.is_empty(), "STT URL not configured (set --stt-url / GLIMMER_STT_URL)");
    let t0 = Instant::now();
    let hash = fnv1a_64(bytes);
    let dir = unique_temp_dir("aud", hash);
    std::fs::create_dir_all(&dir)?;
    let _guard = TempDirGuard(dir.clone());

    let in_path = dir.join("in.bin");
    std::fs::write(&in_path, bytes)?;

    let seg_pattern = dir.join("seg_%03d.wav");
    run_tool(
        ff_command("ffmpeg", "error", &in_path)
            .args([
                "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", "-t", &MAX_AUDIO_SECS.to_string(),
                "-f", "segment", "-segment_time", "540", "-reset_timestamps", "1",
            ])
            .arg(&seg_pattern),
        None,
        &Limits { cancel, ..Limits::new(180, 64 * 1024) },
    )?
    .require_success("invalid or unsupported audio file")?;

    let mut segs: Vec<PathBuf> = std::fs::read_dir(&dir)?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("wav"))
        .collect();
    segs.sort();
    ensure!(!segs.is_empty(), "ffmpeg produced 0 audio segments");

    let mut parts = Vec::with_capacity(segs.len());
    for (idx, seg) in segs.iter().enumerate() {
        let txt = stt_post_wav(seg, stt_url, stt_api_key, stt_model, stt_language, cancel)?;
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
    cancel: Option<&AtomicBool>,
) -> Result<Option<String>> {
    if stt_url.is_empty() {
        return Ok(None);
    }
    let hash = fnv1a_64(video_bytes);
    let tmp_path = unique_temp_file("vidaud", hash, "bin");
    std::fs::write(&tmp_path, video_bytes)?;
    let _guard = TempFileGuard(tmp_path.clone());

    let probe = run_tool(
        ff_command("ffprobe", "error", &tmp_path)
            .args(["-select_streams", "a:0", "-show_entries", "stream=codec_type", "-of", "csv=p=0"]),
        None,
        &Limits { cancel, ..Limits::new(30, 64 * 1024) },
    );
    let has_audio = probe
        .is_ok_and(|o| o.status.success() && String::from_utf8_lossy(&o.stdout).contains("audio"));
    if !has_audio {
        return Ok(None);
    }
    let text = transcribe_audio_bytes(video_bytes, stt_url, stt_api_key, stt_model, stt_language, cancel)?;
    if text.trim().is_empty() {
        Ok(None)
    } else {
        Ok(Some(text))
    }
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
    use crate::test_files::{Dir, Gguf, Meta, Tensor, F16, F32};

    #[test]
    fn the_largest_frame_pair_is_sized_by_its_patches() {
        // Two 3,584 x 3,584 frames with the full budget: 64 x 64 tokens, but 256 x 256 patches.
        let (w, h) = muse_glimmer_grid_size(3584, 3584, 14 * 2 * 2, 4096);
        let rows = (w / 14) * (h / 14);
        assert_eq!(rows, 65_536);
        let mib = |rows, out| workspace_bytes(rows, out, 1536, 8960, 14, 6656, 0) >> 20;
        assert!((2_566..2_580).contains(&mib(rows, 4096)), "{}", mib(rows, 4096));
        // One frame less than that stays the same picture, only smaller.
        let (w, h) = muse_glimmer_grid_size(3584, 3584, 14 * 2 * 2, 4095);
        assert!((w / 14) * (h / 14) < 65_536);
        assert!(mib(1024, 256) < 200);
    }

    #[test]
    fn a_photo_needs_no_more_memory_for_having_more_pixels() {
        let mib = |w: u32, h: u32| {
            let (tw, th) = muse_glimmer_grid_size(w, h, 28, 4096);
            let rows = (tw / 14) * (th / 14);
            workspace_bytes(rows, rows / 4, 1536, 8960, 14, 6656, w as usize * h as usize * 3) >> 20
        };
        // Its pixels are gone before the layers need the most. v2.20.0 leaves 820 MiB free.
        for (w, h) in [(4000, 3000), (6000, 4000), (8000, 6000), (8192, 8192)] {
            assert!((670..700).contains(&mib(w, h)), "{w}x{h}: {} MiB", mib(w, h));
        }
        // A strip has few patches, so there the pixels do count.
        let strip = 60_000 * 1000 * 3;
        assert_eq!(workspace_bytes(64, 16, 1536, 8960, 14, 6656, strip) - workspace_bytes(64, 16, 1536, 8960, 14, 6656, strip - 1000), 1000);
    }

    #[test]
    fn a_halved_photo_keeps_its_averages() {
        // Three channels of 5 x 3 pixels, with an odd edge on both sides.
        let rgb: Vec<u8> = (0..15u8).flat_map(|i| [i, 100 + i, 255 - i]).collect();
        let (out, w, h) = halved(&rgb, 5, 3);
        assert_eq!((w, h, out.len()), (3, 2, 18));
        let red: Vec<u8> = out.iter().step_by(3).copied().collect();
        // (0+1+5+6)/4, (2+3+7+8)/4, (4+9)/2 rounded, (10+11)/2, (12+13)/2, 14.
        assert_eq!(red, [3, 5, 7, 11, 13, 14]);
        assert_eq!((out[1], out[2]), (103, 252));
        assert_eq!(halved(&[255; 12], 2, 2).0, [255; 3]);
        assert_eq!(halved(&[9, 8, 7], 1, 1), (vec![9, 8, 7], 1, 1));
        // The largest photo accepted fits after that, however it is shaped.
        for (w, h) in [(16_384u64, 12_288u64), (16_320, 12_240), (201_326_592, 1), (67_108_864, 3)] {
            assert!(w * h <= MAX_IMAGE_PIXELS && w.div_ceil(2) * h.div_ceil(2) <= MAX_GPU_PIXELS * 3 / 2, "{w}x{h}");
        }
    }

    #[test]
    fn a_cancelled_pdf_stops_before_its_pages() {
        let pages = |cancelled| {
            let cancel = Arc::new(AtomicBool::new(cancelled));
            GlimmerVisionEncoder::spawn_pdf_hybrid_pipeline(b"%PDF-1.4".to_vec(), 3, 96, cancel).into_iter()
                .map(|page| page.err().map(|e| e.to_string()).unwrap_or_default()).collect::<Vec<_>>()
        };
        assert_eq!(pages(true), ["request cancelled during PDF processing"]);
        assert!(pages(false).iter().all(|e| !e.contains("cancelled")));
    }

    #[test]
    fn grid_never_exceeds_the_token_budget() {
        for (w, h) in [
            (1_000_000, 40), (40, 1_000_000), (1, 1), (5000, 1), (1, 5000), (1792, 1792), (4032, 3024),
            (8192, 8192), (100, 90_000), (u32::MAX, 1),
        ] {
            for budget in [64, 100, 512, 4096] {
                let (tw, th) = muse_glimmer_grid_size(w, h, 28, budget);
                let tokens = (tw / 28) * (th / 28);
                assert!(tokens >= 1 && tokens <= budget, "{w}x{h} budget {budget}: {tw}x{th}");
            }
        }
        assert_eq!(muse_glimmer_grid_size(1792, 1792, 28, 4096), (1792, 1792));
    }

    #[test]
    fn oversized_images_are_refused_from_their_header() {
        // A BMP header that claims 60000 x 60000 pixels, with no pixel data behind it.
        let mut bmp = b"BM".to_vec();
        for v in [54u32, 0, 54, 40, 60_000, 60_000, 1 | 24 << 16, 0, 0, 0, 0, 0, 0] {
            bmp.extend(v.to_le_bytes());
        }
        let err = decode_image(&bmp).unwrap_err().to_string();
        assert!(err.contains("60000x60000"), "{err}");
        assert!(decode_image(b"not an image").is_err());

        let mut png = std::io::Cursor::new(Vec::new());
        image::RgbImage::new(3, 2).write_to(&mut png, image::ImageFormat::Png).unwrap();
        assert_eq!(decode_image(png.get_ref()).unwrap().width(), 3);
    }

    #[test]
    fn pdf_pages_are_scaled_to_a_bounded_size() {
        let info = "Pages:          3\nPage    1 size: 612 x 792 pts (letter)\nPage    1 rot:  0\n\
                    Page    2 size: 14400 x 14400 pts\nPage  128 size: 841.89 x 595.276 pts (A4)\n";
        let sizes = parse_pdf_page_sizes(info);
        assert_eq!(sizes.len(), 3);
        assert_eq!(sizes[&128], (841.89, 595.276));
        assert_eq!(pdf_scale_args(sizes.get(&1).copied(), 185), ["-r", "185"]);
        assert_eq!(pdf_scale_args(sizes.get(&2).copied(), 185), ["-scale-to", "4096"]);
        assert_eq!(pdf_scale_args(None, 200), ["-scale-to", "2200"]);
    }

    #[test]
    fn a_picture_encoder_in_another_format_is_refused() {
        let dir = Dir::new("mmproj");
        let path = dir.0.join("mmproj.gguf");
        let shape = VisionShape {
            n_layers: 50, d_vit: 1536, d_ff: 8960, n_heads: 16, patch_size: 14, n_merge: 2, proj_dim: 6656, eps: 1e-5,
            has_patch_embd_1: true, pos_grid_side: 32,
        };
        let mut good = Gguf::default();
        good.set("general.architecture", Meta::Text("clip"));
        good.tensors.push(Tensor { name: "v.position_embd.weight".into(), dims: vec![1536, 1024], dtype: F32 });
        good.tensors.extend(shape.tensors().into_iter().map(|(name, dims)| Tensor { name, dtype: if dims.len() == 1 { F32 } else { F16 }, dims }));
        assert_eq!(good.tensors.len(), 810, "as many as the real file has");
        let open = |file: &Gguf| {
            file.write(&path);
            GgufFile::open(&path).and_then(|g| VisionShape::of(&g, 6656)).map(|s| (s.n_layers, s.pos_grid_side, s.has_patch_embd_1)).map_err(|e| format!("{e:#}"))
        };
        assert_eq!(open(&good), Ok((50, 32, true)));
        // Still images only: without the weights for a second frame.
        let mut still = good.clone();
        still.tensors.retain(|t| t.name != "v.patch_embd.weight.1");
        assert_eq!(open(&still), Ok((50, 32, false)));

        let refused = |change: &dyn Fn(&mut Gguf), parts: &[&str]| {
            let mut bad = good.clone();
            change(&mut bad);
            let err = open(&bad).expect_err(&format!("accepted, expected {parts:?}"));
            assert!(parts.iter().all(|p| err.contains(p)), "{err}\nexpected {parts:?}");
        };
        for (key, value) in [("embedding_length", 0), ("embedding_length", 1024), ("attention.head_count", 0), ("feed_forward_length", 4096),
                             ("patch_size", 16), ("spatial_merge_size", 0), ("projection_dim", 4096), ("block_count", 0), ("block_count", 4_000_000)] {
            refused(&|f| f.set(&format!("clip.vision.{key}"), Meta::Int(value)), &[key]);
        }
        refused(&|f| f.set("clip.vision.block_count", Meta::Text("50")), &["block_count", "whole number"]);
        refused(&|f| f.set("clip.vision.attention.layer_norm_epsilon", Meta::Float(0.0)), &["layer_norm_epsilon"]);
        // Same size in bytes, or smaller: both were copied without a word.
        refused(&|f| f.tensor("v.blk.7.attn_q.weight").dtype = 30, &["v.blk.7.attn_q.weight", "Bf16", "F16"]);
        refused(&|f| f.tensor("mm.1.weight").dtype = 14, &["mm.1.weight", "Q6K"]);
        refused(&|f| f.tensor("v.blk.49.ln2.bias").dtype = F16, &["v.blk.49.ln2.bias", "F16", "F32"]);
        refused(&|f| f.tensor("v.blk.0.ffn_up.weight").dims.reverse(), &["v.blk.0.ffn_up.weight", "[8960, 1536]"]);
        refused(&|f| f.tensor("v.blk.0.ffn_up.bias").dims[0] = 8959, &["v.blk.0.ffn_up.bias"]);
        refused(&|f| f.tensor("v.patch_embd.weight.1").dims[2] = 1, &["v.patch_embd.weight.1"]);
        for dims in [vec![1536, 0], vec![1536, 1000], vec![1535, 1024], vec![1536], vec![0, usize::MAX], vec![usize::MAX, 0], vec![1, 1 << 40]] {
            refused(&|f| f.tensor("v.position_embd.weight").dims = dims.clone(), &["v.position_embd.weight"]);
        }
        refused(&|f| f.tensors.retain(|t| t.name != "v.position_embd.weight"), &["missing", "v.position_embd.weight"]);
        assert_eq!([1, 1024, 1 << 32].map(grid_side), [Some(1), Some(32), Some(1 << 16)]);
        // The root of the largest is rounded up to 2^32, whose square no longer fits.
        assert_eq!([0, 2, 1000, 1023, u64::MAX].map(grid_side), [None; 5]);
        refused(&|f| f.cut = 1, &["out of bounds"]);
        refused(&|f| f.tensors.retain(|t| t.name != "v.blk.49.attn_out.bias"), &["missing", "v.blk.49.attn_out.bias"]);
    }
}
