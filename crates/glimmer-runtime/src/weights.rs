use anyhow::{bail, ensure, Context, Result};
use glimmer_core::config::Glimmer15Config;
use glimmer_core::exl3::Exl3Blob;
use glimmer_core::gguf::{dequantize_slice, GgmlType, GgufFile, GgufValue};
use glimmer_cuda::runtime::{rt_repack_kquant, rt_repack_q6k_permuted, CudaStream, GpuBuf, VocabOrder};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

/// Zero-copy mapping from synthetic vision token ID (`>= 0x8000_0000`) to `(shared_embeddings, start_offset)`.
pub type VisionEmbeddingMap = HashMap<u32, (Arc<Vec<f32>>, usize)>;

/// Clean backend-agnostic weight representation (EXL3 primary, Q6_K & FP16 for non-EXL3 tensors).
pub enum LinearWeight {
    Exl3 {
        suh: GpuBuf,
        svh: GpuBuf,
        trellis: GpuBuf,
        k: usize,
        n: usize,
        k2: i32,
    },
    Q6K {
        data: GpuBuf,
        k: usize,
        n: usize,
    },
    Fp16 {
        data: GpuBuf,
        k: usize,
        n: usize,
    },
}

impl LinearWeight {
    pub fn k(&self) -> usize {
        match self {
            Self::Exl3 { k, .. } | Self::Q6K { k, .. } | Self::Fp16 { k, .. } => *k,
        }
    }
    pub fn n(&self) -> usize {
        match self {
            Self::Exl3 { n, .. } | Self::Q6K { n, .. } | Self::Fp16 { n, .. } => *n,
        }
    }
    pub fn vram_bytes(&self) -> usize {
        match self {
            Self::Exl3 { suh, svh, trellis, .. } => {
                suh.len_bytes() + svh.len_bytes() + trellis.len_bytes()
            }
            Self::Q6K { data, .. } | Self::Fp16 { data, .. } => data.len_bytes(),
        }
    }
}

pub struct LayerWeights {
    pub is_swa: bool,
    pub attn_norm: GpuBuf,
    pub post_attn_norm: GpuBuf,
    pub ffn_norm: GpuBuf,
    pub post_ffn_norm: GpuBuf,
    pub attn_q_norm: GpuBuf,
    pub attn_k_norm: GpuBuf,

    pub attn_q: LinearWeight,
    pub attn_k: LinearWeight,
    pub attn_v: LinearWeight,
    pub attn_gate: LinearWeight,
    pub attn_output: LinearWeight,

    pub ffn_gate: LinearWeight,
    pub ffn_up: LinearWeight,
    pub ffn_down: LinearWeight,
}

pub struct ModelHparams {
    pub n_layers: usize,
    pub d_model: usize,
    pub d_ff: usize,
    pub n_q_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub rope_base: f32,
    pub rms_eps: f32,
    pub post_norm_eps: f32,
    pub logit_scale: f32,
    pub logit_softcap: f32,
    pub swa_window: usize,
    pub swa_pattern: Vec<bool>,
}

pub struct ModelWeights {
    pub files: ModelFiles,
    pub hparams: ModelHparams,
    /// Kept mmap'd in host RAM (~720 MiB Q4_K) for instant <5 us CPU embedding row lookups!
    pub gguf: GgufFile,
    /// Cached `(dtype, byte_offset, row_bytes, vocab_rows)` for zero-HashMap parallel embedding lookups!
    embd_span: (GgmlType, usize, usize, usize),
    pub output_norm: GpuBuf,
    pub output_head: LinearWeight,
    /// Zero-VRAM permuted draft vocab shortlist size (0 or vocab_size = full unpermuted vocab).
    pub draft_vocab: usize,
    /// The token each row of the output matrix belongs to. The GPU ranks scores by token, not by row.
    pub order: VocabOrder,
    pub layers: Vec<LayerWeights>,
    pub total_vram_bytes: usize,
}

/// The files that make up the main model. Loading and fingerprinting both use this one list, so a
/// saved cache can't outlive a file that the fingerprint forgot about.
#[derive(Debug, Clone)]
pub struct ModelFiles {
    pub gguf: PathBuf,
    pub exl3_dir: PathBuf,
    pub tokenizer_dir: PathBuf,
}

impl ModelFiles {
    /// Expects one main `.gguf`, one `<name>.exl3/` directory and `tokenizer/` in `model_dir`.
    pub fn find(model_dir: &Path) -> Result<Self> {
        let mut ggufs = Vec::new();
        let mut exl3_dirs = Vec::new();
        for entry in std::fs::read_dir(model_dir)
            .with_context(|| format!("failed to list model_dir {}", model_dir.display()))?
        {
            let path = entry?.path();
            let name = path.file_name().unwrap_or_default().to_string_lossy().to_ascii_lowercase();
            if path.is_dir() && name.ends_with(".exl3") {
                exl3_dirs.push(path);
            } else if path.is_file()
                && name.ends_with(".gguf")
                && !["mmproj", "dflash", "drafter"].iter().any(|k| name.contains(k))
            {
                ggufs.push(path);
            }
        }
        let only = |mut found: Vec<PathBuf>, what: &str| -> Result<PathBuf> {
            found.sort();
            ensure!(
                found.len() <= 1,
                "found {} candidates for {what} in {}: {found:?}; keep only one",
                found.len(),
                model_dir.display()
            );
            found.pop().with_context(|| format!("no {what} found in {}", model_dir.display()))
        };
        Ok(Self {
            gguf: only(ggufs, "the main model .gguf")?,
            exl3_dir: only(exl3_dirs, "the .exl3 directory")?,
            tokenizer_dir: model_dir.join("tokenizer"),
        })
    }

    /// Every file whose content affects the KV cache.
    pub fn content_files(&self) -> Vec<PathBuf> {
        let mut files = vec![
            self.gguf.clone(),
            self.exl3_dir.join("dense_exl3.txt"),
            self.exl3_dir.join("dense.exl3"),
            self.tokenizer_dir.join("vocab.json"),
            self.tokenizer_dir.join("merges.txt"),
        ];
        let meta = self.tokenizer_dir.join("tokenizer.json");
        if meta.exists() {
            files.push(meta);
        }
        files
    }
}

/// A size from a GGUF file's metadata, or `fallback` if the file doesn't say.
pub(crate) fn whole_number(kv: &HashMap<String, GgufValue>, key: &str, fallback: usize) -> Result<usize> {
    let value = match kv.get(key) {
        None => Some(fallback),
        Some(GgufValue::U32(v)) => usize::try_from(*v).ok(),
        Some(GgufValue::I32(v)) => usize::try_from(*v).ok(),
        Some(GgufValue::U64(v)) => usize::try_from(*v).ok(),
        Some(GgufValue::I64(v)) => usize::try_from(*v).ok(),
        Some(_) => None,
    };
    value.with_context(|| format!("GGUF field {key} must be a whole number, not {:?}", kv.get(key)))
}

/// The same for a positive factor or constant.
pub(crate) fn positive_number(kv: &HashMap<String, GgufValue>, key: &str, fallback: f32) -> Result<f32> {
    let value = match kv.get(key) {
        None => Some(fallback),
        Some(GgufValue::F32(v)) => Some(*v),
        Some(GgufValue::F64(v)) => Some(*v as f32),
        Some(_) => None,
    };
    value
        .filter(|v| v.is_finite() && *v > 0.0)
        .with_context(|| format!("GGUF field {key} must be a positive number, not {:?}", kv.get(key)))
}

fn load_linear(
    name: &str,
    expected_k: usize,
    expected_n: usize,
    exl3: &Exl3Blob,
    gguf: &GgufFile,
    stream: &CudaStream,
) -> Result<LinearWeight> {
    if let Some(s) = exl3.get(name)? {
        ensure!(
            s.k == expected_k && s.n == expected_n,
            "EXL3 {name} shape mismatch: got ({}, {}), expected ({expected_k}, {expected_n})",
            s.k, s.n
        );
        ensure!(s.cb == 2, "EXL3 {name} unsupported codebook cb={}", s.cb);
        let suh = GpuBuf::from_bytes(s.suh_f16, stream)?;
        let svh = GpuBuf::from_bytes(s.svh_f16, stream)?;
        let trellis = GpuBuf::from_bytes(s.trellis, stream)?;
        return Ok(LinearWeight::Exl3 {
            suh,
            svh,
            trellis,
            k: s.k,
            n: s.n,
            k2: s.k2 as i32,
        });
    }

    let (info, raw) = gguf.tensor_bytes(name)?;
    ensure!(
        info.dims.len() == 2 && info.dims[0] as usize == expected_k && info.dims[1] as usize == expected_n,
        "GGUF {name} shape mismatch: got {:?}, expected [{expected_k}, {expected_n}]",
        info.dims
    );

    // Keep large Q6_K tensors (output.weight, 2x FFN) compressed & repacked [nb, N/8, 8] on GPU;
    // dequantize small non-EXL3 tensors to FP16 (~245 MiB total) for direct cuBLAS / FP16 GEMV.
    if info.dtype == GgmlType::Q6K && expected_k * expected_n >= 6656 * 19968 {
        ensure!(expected_n % 8 == 0 && expected_k % 256 == 0, "Q6_K {name} dims not aligned");
        let raw_gpu = GpuBuf::from_bytes(raw, stream)?;
        let data = GpuBuf::alloc(raw.len())?;
        rt_repack_kquant(stream, &raw_gpu, &data, expected_n as i32, (expected_k / 256) as i32, 6)?;
        stream.sync()?;
        drop(raw_gpu);
        Ok(LinearWeight::Q6K {
            data,
            k: expected_k,
            n: expected_n,
        })
    } else {
        let f16_bits = gguf.read_f16_bits_vec(name)?;
        let data = GpuBuf::from_u16(&f16_bits, stream)?;
        Ok(LinearWeight::Fp16 {
            data,
            k: expected_k,
            n: expected_n,
        })
    }
}

fn load_output_head_permuted(
    expected_k: usize,
    expected_n: usize,
    draft_vocab: usize,
    exl3: &Exl3Blob,
    gguf: &GgufFile,
    stream: &CudaStream,
) -> Result<(LinearWeight, usize, VocabOrder)> {
    if draft_vocab > 0 && draft_vocab < expected_n && exl3.get("output.weight")?.is_none() {
        gguf.expect_dims("output.weight", &[expected_k, expected_n])?;
        let (info, raw) = gguf.tensor_bytes("output.weight")?;
        if info.dtype == GgmlType::Q6K && expected_n % 8 == 0 && expected_k % 256 == 0 {
            let dv = ((draft_vocab.max(4096) + 255) / 256) * 256;
            if dv < expected_n {
                let spec_start = 200_000usize.min(expected_n);
                let n_spec = expected_n - spec_start;
                let n_hot = dv.saturating_sub(n_spec);
                let order = VocabOrder { hot: n_hot as i32, cold: dv as i32, special: spec_start as i32 };
                let p2v: Vec<u32> = (0..expected_n as u32).map(|row| order.id(row)).collect();
                let p2v_bytes = unsafe {
                    std::slice::from_raw_parts(p2v.as_ptr() as *const u8, p2v.len() * 4)
                };
                let d_p2v = GpuBuf::from_bytes(p2v_bytes, stream)?;
                let raw_gpu = GpuBuf::from_bytes(raw, stream)?;
                let data = GpuBuf::alloc(raw.len())?;
                rt_repack_q6k_permuted(
                    stream,
                    &raw_gpu,
                    &data,
                    &d_p2v,
                    expected_n as i32,
                    (expected_k / 256) as i32,
                )?;
                stream.sync()?;
                drop(d_p2v);
                drop(raw_gpu);
                eprintln!(
                    "[glimmer-runtime] Permuted Q6_K output.weight in-place (0 MiB extra VRAM): draft_vocab={dv} ({n_hot} hot BPE + {n_spec} special; full target={expected_n})"
                );
                return Ok((
                    LinearWeight::Q6K {
                        data,
                        k: expected_k,
                        n: expected_n,
                    },
                    dv,
                    order,
                ));
            }
        }
    }
    let w = load_linear("output.weight", expected_k, expected_n, exl3, gguf, stream)?;
    Ok((w, 0, VocabOrder::plain(expected_n)))
}

fn load_f32_vec_gpu(gguf: &GgufFile, name: &str, len: usize, stream: &CudaStream) -> Result<GpuBuf> {
    gguf.expect_dims(name, &[len])?;
    let v = gguf.read_f32_vec(name)?;
    GpuBuf::from_f32(&v, stream)
}

impl ModelWeights {
    pub fn load(model_dir: &Path, stream: &CudaStream) -> Result<Self> {
        Self::load_with_draft_vocab(model_dir, 0, stream)
    }

    pub fn load_with_draft_vocab(
        model_dir: &Path,
        draft_vocab_req: usize,
        stream: &CudaStream,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let files = ModelFiles::find(model_dir)?;
        let gguf = GgufFile::open(&files.gguf)?;
        let exl3 = Exl3Blob::open(&files.exl3_dir)?;

        let def = Glimmer15Config::DEFAULT;
        let dimension = |k: &str, fallback: usize| whole_number(&gguf.kv, k, fallback);
        let get_f32 = |k: &str, fallback: f32| positive_number(&gguf.kv, k, fallback);

        let n_layers = dimension("muse-glimmer.block_count", def.n_layers)?;
        let d_model = dimension("muse-glimmer.embedding_length", def.d_model)?;
        let d_ff = dimension("muse-glimmer.feed_forward_length", def.d_ff)?;
        let n_q_heads = dimension("muse-glimmer.attention.head_count", def.n_heads_q)?;
        let n_kv_heads = dimension("muse-glimmer.attention.head_count_kv", def.n_heads_kv)?;
        let head_dim = dimension("muse-glimmer.attention.key_length", def.head_dim)?;
        let value_dim = dimension("muse-glimmer.attention.value_length", def.head_dim)?;
        ensure!(value_dim == def.head_dim, "incompatible value head dimension {value_dim}");
        let swa_window = dimension("muse-glimmer.attention.sliding_window", def.swa_window)?;
        ensure!(
            (n_layers, d_model, d_ff, n_q_heads, n_kv_heads, head_dim, swa_window)
                == (def.n_layers, def.d_model, def.d_ff, def.n_heads_q, def.n_heads_kv, def.head_dim, def.swa_window),
            "incompatible sm_89 model geometry: layers={n_layers}, width={d_model}, ffn={d_ff}, heads={n_q_heads}:{n_kv_heads}, dim={head_dim}, window={swa_window}"
        );
        let rope_base = get_f32("muse-glimmer.rope.freq_base", 500_000.0)?;
        let rms_eps = get_f32("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5)?;
        let logit_scale = get_f32("muse-glimmer.logit_scale", 0.19611613)?;
        let logit_softcap = get_f32("muse-glimmer.final_logit_softcapping", 20.0)?;

        let swa_pattern = match gguf.kv.get("muse-glimmer.attention.sliding_window_pattern") {
            Some(GgufValue::BoolArray(arr)) if arr.len() == n_layers => arr.clone(),
            Some(_) => anyhow::bail!("invalid sliding_window_pattern, expected {n_layers} booleans"),
            None => (0..n_layers).map(|il| !Glimmer15Config::is_global_layer(il)).collect(),
        };

        ensure!(swa_pattern.iter().enumerate().all(|(i, &swa)| swa != Glimmer15Config::is_global_layer(i)),
            "unsupported sliding-window layer pattern");
        let (e_dt, e_off, e_rb, e_rows, e_cols) = gguf.tensor_data_span("token_embd.weight")
            .context("missing token_embd.weight in GGUF")?;
        ensure!(e_cols == d_model, "token_embd.weight cols {e_cols} != d_model {d_model}");
        let vocab_size = e_rows;
        ensure!(
            vocab_size > glimmer_core::tokenizer::MAX_CONTROL_ID as usize && vocab_size % 8 == 0,
            "token_embd.weight has {vocab_size} rows, which leaves out control tokens or is not a multiple of 8"
        );
        let embd_span = (e_dt, e_off, e_rb, e_rows);

        let hparams = ModelHparams {
            n_layers,
            d_model,
            d_ff,
            n_q_heads,
            n_kv_heads,
            head_dim,
            vocab_size,
            rope_base,
            rms_eps,
            post_norm_eps: 1e-8,
            logit_scale,
            logit_softcap,
            swa_window,
            swa_pattern,
        };

        let mut total_vram_bytes = 0usize;
        let output_norm = load_f32_vec_gpu(&gguf, "output_norm.weight", d_model, stream)?;
        total_vram_bytes += output_norm.len_bytes();

        let (output_head, draft_vocab, order) =
            load_output_head_permuted(d_model, vocab_size, draft_vocab_req, &exl3, &gguf, stream)?;
        total_vram_bytes += output_head.vram_bytes();

        let q_dim = n_q_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;

        let mut layers = Vec::with_capacity(n_layers);
        let mut exl3_cnt = 0usize;
        let mut q6k_cnt = 0usize;
        let mut f16_cnt = 0usize;

        for il in 0..n_layers {
            let attn_norm = load_f32_vec_gpu(&gguf, &format!("blk.{il}.attn_norm.weight"), d_model, stream)?;
            let post_attn_norm = load_f32_vec_gpu(&gguf, &format!("blk.{il}.post_attention_norm.weight"), d_model, stream)?;
            let ffn_norm = load_f32_vec_gpu(&gguf, &format!("blk.{il}.ffn_norm.weight"), d_model, stream)?;
            let post_ffn_norm = load_f32_vec_gpu(&gguf, &format!("blk.{il}.post_ffw_norm.weight"), d_model, stream)?;
            let attn_q_norm = load_f32_vec_gpu(&gguf, &format!("blk.{il}.attn_q_norm.weight"), head_dim, stream)?;
            let attn_k_norm = load_f32_vec_gpu(&gguf, &format!("blk.{il}.attn_k_norm.weight"), head_dim, stream)?;

            let attn_q = load_linear(&format!("blk.{il}.attn_q.weight"), d_model, q_dim, &exl3, &gguf, stream)?;
            let attn_k = load_linear(&format!("blk.{il}.attn_k.weight"), d_model, kv_dim, &exl3, &gguf, stream)?;
            let attn_v = load_linear(&format!("blk.{il}.attn_v.weight"), d_model, kv_dim, &exl3, &gguf, stream)?;
            let attn_gate = load_linear(&format!("blk.{il}.attn_gate.weight"), d_model, q_dim, &exl3, &gguf, stream)?;
            let attn_output = load_linear(&format!("blk.{il}.attn_output.weight"), q_dim, d_model, &exl3, &gguf, stream)?;
            let ffn_gate = load_linear(&format!("blk.{il}.ffn_gate.weight"), d_model, d_ff, &exl3, &gguf, stream)?;
            let ffn_up = load_linear(&format!("blk.{il}.ffn_up.weight"), d_model, d_ff, &exl3, &gguf, stream)?;
            let ffn_down = load_linear(&format!("blk.{il}.ffn_down.weight"), d_ff, d_model, &exl3, &gguf, stream)?;

            for w in [&attn_q, &attn_k, &attn_v, &attn_gate, &attn_output, &ffn_gate, &ffn_up, &ffn_down] {
                total_vram_bytes += w.vram_bytes();
                match w {
                    LinearWeight::Exl3 { .. } => exl3_cnt += 1,
                    LinearWeight::Q6K { .. } => q6k_cnt += 1,
                    LinearWeight::Fp16 { .. } => f16_cnt += 1,
                }
            }
            total_vram_bytes += attn_norm.len_bytes()
                + post_attn_norm.len_bytes()
                + ffn_norm.len_bytes()
                + post_ffn_norm.len_bytes()
                + attn_q_norm.len_bytes()
                + attn_k_norm.len_bytes();

            layers.push(LayerWeights {
                is_swa: hparams.swa_pattern[il],
                attn_norm,
                post_attn_norm,
                ffn_norm,
                post_ffn_norm,
                attn_q_norm,
                attn_k_norm,
                attn_q,
                attn_k,
                attn_v,
                attn_gate,
                attn_output,
                ffn_gate,
                ffn_up,
                ffn_down,
            });
        }

        stream.sync()?;
        eprintln!(
            "[glimmer-runtime] Loaded Muse Glimmer 1.5 ({n_layers}L, vocab={vocab_size}) in {:.2}s | VRAM weights={:.2} GiB (EXL3={exl3_cnt}, Q6_K={}, FP16={f16_cnt}; token_embd in host RAM)",
            t0.elapsed().as_secs_f64(),
            total_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            q6k_cnt + 1
        );

        Ok(Self {
            files,
            hparams,
            gguf,
            embd_span,
            output_norm,
            output_head,
            draft_vocab,
            order,
            layers,
            total_vram_bytes,
        })
    }

    #[inline]
    pub fn is_output_permuted(&self) -> bool {
        self.order != VocabOrder::plain(self.hparams.vocab_size)
    }

    #[inline]
    pub fn draft_vocab_size(&self) -> usize {
        if self.draft_vocab > 0 {
            self.draft_vocab
        } else {
            self.hparams.vocab_size
        }
    }

    /// The token of row `perm_id` of the output matrix.
    #[inline]
    pub fn perm_to_vocab(&self, perm_id: u32) -> u32 {
        self.order.id(perm_id)
    }

    /// Scatter one permuted logits row into canonical vocab order (`dst[vocab_id] = src[perm_id]`).
    pub fn unpermute_logits_row(&self, src_perm: &[f32], dst_vocab: &mut [f32]) {
        if self.is_output_permuted() {
            for (row, &score) in (0u32..).zip(src_perm) {
                dst_vocab[self.order.id(row) as usize] = score;
            }
        } else {
            dst_vocab.copy_from_slice(src_perm);
        }
    }

    #[inline]
    pub fn embed_token_cpu(&self, token_id: u32, out: &mut [f32]) -> Result<()> {
        let (dt, base, rb, rows) = self.embd_span;
        let idx = token_id as usize;
        if idx >= rows {
            bail!("token_id {token_id} >= vocab_size {rows}");
        }
        let raw = &self.gguf.mmap_bytes()[base + idx * rb..base + (idx + 1) * rb];
        dequantize_slice(dt, raw, out)
    }

    /// Zero-HashMap parallel CPU embedding batch dequantization (4 threads for `tokens.len() >= 64`).
    pub fn embed_tokens_batch_cpu(
        &self,
        tokens: &[u32],
        vision_map: Option<&VisionEmbeddingMap>,
        dst: &mut [f32],
    ) -> Result<()> {
        let d_model = self.hparams.d_model;
        let n = tokens.len();
        ensure!(dst.len() >= n * d_model, "embed_tokens_batch_cpu dst too small");
        let (dt, base, rb, rows) = self.embd_span;
        let mmap = self.gguf.mmap_bytes();

        let run_slice = |toks: &[u32], out_buf: &mut [f32]| -> Result<()> {
            for (i, &tok) in toks.iter().enumerate() {
                let row_out = &mut out_buf[i * d_model..(i + 1) * d_model];
                if tok >= 0x8000_0000 {
                    let (arc_emb, off) = vision_map
                        .and_then(|vm| vm.get(&tok))
                        .with_context(|| format!("missing vision embedding for synthetic id {tok:#x}"))?;
                    row_out.copy_from_slice(&arc_emb[*off..*off + d_model]);
                } else {
                    let idx = tok as usize;
                    if idx >= rows {
                        bail!("token_id {tok} >= vocab_size {rows}");
                    }
                    let raw = &mmap[base + idx * rb..base + (idx + 1) * rb];
                    dequantize_slice(dt, raw, row_out)?;
                }
            }
            Ok(())
        };

        if n < 64 {
            return run_slice(tokens, &mut dst[..n * d_model]);
        }

        let n_threads = 4usize.min(n);
        let chunk_toks = (n + n_threads - 1) / n_threads;
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_threads);
            let mut rem_toks = tokens;
            let mut rem_dst = &mut dst[..n * d_model];
            while !rem_toks.is_empty() {
                let take = chunk_toks.min(rem_toks.len());
                let (t_part, t_rest) = rem_toks.split_at(take);
                let (d_part, d_rest) = rem_dst.split_at_mut(take * d_model);
                rem_toks = t_rest;
                rem_dst = d_rest;
                handles.push(s.spawn(move || run_slice(t_part, d_part)));
            }
            for h in handles {
                h.join().map_err(|_| anyhow::anyhow!("embed worker panicked"))??;
            }
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model_dir(tag: &str, files: &[&str]) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("glimmer-model-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        for f in files {
            let path = dir.join(f);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, f.as_bytes()).unwrap();
        }
        dir
    }

    const MODEL: &[&str] = &[
        "Muse.gguf", "muse-DFLASH-2.gguf", "mmproj-Muse.gguf", "Muse.exl3/dense.exl3", "Muse.exl3/dense_exl3.txt",
        "tokenizer/vocab.json", "tokenizer/merges.txt",
    ];

    #[test]
    fn the_drafter_is_never_the_main_model() {
        let dir = model_dir("pick", MODEL);
        assert_eq!(ModelFiles::find(&dir).unwrap().gguf, dir.join("Muse.gguf"));
        std::fs::write(dir.join("Other.GGUF"), b"x").unwrap();
        let err = ModelFiles::find(&dir).unwrap_err().to_string();
        assert!(err.contains("keep only one"), "{err}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_fingerprint_covers_every_file_the_loader_reads() {
        let dir = model_dir("digest", MODEL);
        let digest = |dir: &Path| {
            let files = ModelFiles::find(dir).unwrap().content_files();
            glimmer_core::digest::hash_files(files.iter().map(PathBuf::as_path))
        };
        let base = digest(&dir).unwrap();
        for f in ["Muse.gguf", "Muse.exl3/dense.exl3", "Muse.exl3/dense_exl3.txt", "tokenizer/vocab.json"] {
            let original = std::fs::read(dir.join(f)).unwrap();
            std::fs::write(dir.join(f), b"changed").unwrap();
            assert_ne!(digest(&dir).unwrap(), base, "{f}");
            std::fs::write(dir.join(f), original).unwrap();
        }
        assert_eq!(digest(&dir).unwrap(), base);
        std::fs::remove_file(dir.join("Muse.exl3/dense.exl3")).unwrap();
        assert!(digest(&dir).is_err(), "a missing file must not be skipped");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
