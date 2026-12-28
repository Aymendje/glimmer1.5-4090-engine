use anyhow::{bail, ensure, Context, Result};
use glimmer_cuda::runtime::{CudaStream, GpuBuf};
use std::path::{Path, PathBuf};
use std::time::Instant;

pub struct AblLayerProj {
    /// Row-major `[E, k_stride]` f32 orthonormal basis `Q` on GPU.
    pub q: GpuBuf,
    pub kk: usize,
    pub k_stride: usize,
    pub s0: f32, // attention post-norm site 0 scale
    pub s1: f32, // FFN post-norm site 1 scale
}

pub struct AblGateProbe {
    pub layer: usize,
    pub bias: f32,
    pub w: GpuBuf, // [E] f32 on GPU
}

/// `.abl2` (ABLQ/ABL2/ABL3) low-rank refusal switch + per-layer projection sidecar.
///
/// When `gates` is non-empty (e.g. `Muse-Glimmer-1.5-uncensor-switch.abl2`), normal prompts with
/// `mean(w_l · x_l + bias_l) <= 0` run bit-identically on plain weights with full CUDA Graphs;
/// only prompts whose gate score > 0 engage the fused `y -= s * Q (Q^T y)` projection!
pub struct AblSwitch {
    pub d_model: usize,
    pub k_max: usize,
    pub layers: Vec<Option<AblLayerProj>>,
    pub gates: Vec<AblGateProbe>,
    pub d_gate_scores: GpuBuf,
    pub summary: String,
    pub vram_bytes: usize,
}

pub(crate) fn find_abl_file(model_dir: &Path) -> Option<PathBuf> {
    let mut found: Vec<PathBuf> = std::fs::read_dir(model_dir)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            let name = p.to_string_lossy().to_lowercase();
            p.is_file() && [".abl2", ".abl3", ".ablq"].iter().any(|ext| name.ends_with(ext))
        })
        .collect();
    // Directory order is arbitrary; loading and fingerprinting must agree on the file.
    found.sort();
    found.into_iter().next()
}

fn read_i32_le(data: &[u8], off: &mut usize) -> Result<i32> {
    ensure!(*off + 4 <= data.len(), "unexpected EOF reading i32 in abl2 file");
    let v = i32::from_le_bytes(data[*off..*off + 4].try_into().unwrap());
    *off += 4;
    Ok(v)
}

fn read_f32_le(data: &[u8], off: &mut usize) -> Result<f32> {
    ensure!(*off + 4 <= data.len(), "unexpected EOF reading f32 in abl2 file");
    let v = f32::from_le_bytes(data[*off..*off + 4].try_into().unwrap());
    *off += 4;
    Ok(v)
}

fn read_f32_slice(data: &[u8], off: &mut usize, count: usize) -> Result<Vec<f32>> {
    let bytes = count * 4;
    ensure!(*off + bytes <= data.len(), "unexpected EOF reading {count} f32s in abl2 file");
    let mut out = Vec::with_capacity(count);
    for chunk in data[*off..*off + bytes].chunks_exact(4) {
        out.push(f32::from_le_bytes(chunk.try_into().unwrap()));
    }
    *off += bytes;
    Ok(out)
}

impl AblSwitch {
    pub fn try_load(
        model_dir: &Path,
        expected_layers: usize,
        expected_d_model: usize,
        scale: f32,
        stream: &CudaStream,
    ) -> Result<Option<Self>> {
        let Some(path) = find_abl_file(model_dir) else {
            return Ok(None);
        };
        let t0 = Instant::now();
        let data = std::fs::read(&path)
            .with_context(|| format!("failed to read ABL sidecar {}", path.display()))?;
        ensure!(data.len() >= 16, "ABL sidecar too small");

        let magic = &data[0..4];
        let mut off = 4usize;
        let e = read_i32_le(&data, &mut off)? as usize;
        ensure!(
            e == expected_d_model,
            "ABL sidecar d_model {e} != model d_model {expected_d_model}"
        );

        let mut layers: Vec<Option<AblLayerProj>> = (0..expected_layers).map(|_| None).collect();
        let mut vram_bytes = 0usize;
        let mut active_layers = 0usize;
        let k_max: usize;

        if magic == b"ABLQ" {
            k_max = read_i32_le(&data, &mut off)? as usize;
            ensure!((1..=8).contains(&k_max), "invalid ABLQ rank {k_max}");
            let q_host = read_f32_slice(&data, &mut off, e * k_max)?;
            for l in 0..expected_layers {
                let q = GpuBuf::from_f32(&q_host, stream)?;
                vram_bytes += q.len_bytes();
                layers[l] = Some(AblLayerProj {
                    q,
                    kk: k_max,
                    k_stride: k_max,
                    s0: scale,
                    s1: scale,
                });
                active_layers += 1;
            }
        } else if magic == b"ABL2" || magic == b"ABL3" {
            let is_v3 = magic == b"ABL3";
            let nl = read_i32_le(&data, &mut off)? as usize;
            k_max = read_i32_le(&data, &mut off)? as usize;
            ensure!((1..=8).contains(&k_max) && (1..=4096).contains(&nl), "invalid ABL header");
            for l in 0..nl {
                let kk = read_i32_le(&data, &mut off)?;
                let a = read_f32_le(&data, &mut off)? * scale;
                let b = if is_v3 { read_f32_le(&data, &mut off)? * scale } else { a };
                let q_host = read_f32_slice(&data, &mut off, e * k_max)?;
                ensure!(kk >= 0 && (kk as usize) <= k_max, "bad ABL layer {l} rank {kk}");
                if l < expected_layers && kk > 0 && (a != 0.0 || b != 0.0) {
                    let q = GpuBuf::from_f32(&q_host, stream)?;
                    vram_bytes += q.len_bytes();
                    layers[l] = Some(AblLayerProj {
                        q,
                        kk: kk as usize,
                        k_stride: k_max,
                        s0: a,
                        s1: b,
                    });
                    active_layers += 1;
                }
            }
        } else {
            bail!(
                "unsupported ABL sidecar magic {:?} in {}",
                String::from_utf8_lossy(magic),
                path.display()
            );
        }

        // Optional trailing GATE record: "GATE", i32 ng, ng x (i32 layer, f32 bias, f32 w[E])
        let mut gates = Vec::new();
        if off + 8 <= data.len() && &data[off..off + 4] == b"GATE" {
            off += 4;
            let ng = read_i32_le(&data, &mut off)? as usize;
            ensure!((1..=64).contains(&ng), "invalid ABL GATE count {ng}");
            for _ in 0..ng {
                let gl = read_i32_le(&data, &mut off)? as usize;
                let bias = read_f32_le(&data, &mut off)?;
                let w_host = read_f32_slice(&data, &mut off, e)?;
                ensure!(gl < expected_layers, "invalid ABL GATE layer {gl}");
                let w = GpuBuf::from_f32(&w_host, stream)?;
                vram_bytes += w.len_bytes();
                gates.push(AblGateProbe { layer: gl, bias, w });
            }
        }

        let d_gate_scores = GpuBuf::alloc(gates.len().max(1) * 4)?;
        vram_bytes += d_gate_scores.len_bytes();
        stream.sync()?;

        let magic_str = String::from_utf8_lossy(magic);
        let summary = format!(
            "{magic_str} rank<={k_max}, {active_layers}/{expected_layers} layers, scale x{scale:.2}, {}",
            if gates.is_empty() {
                "always-on".to_string()
            } else {
                format!("{}-layer GATE switch", gates.len())
            }
        );
        eprintln!(
            "[glimmer-runtime] Loaded ABL sidecar {} ({summary}) in {:.2}ms | VRAM={:.2} MiB",
            path.file_name().unwrap_or_default().to_string_lossy(),
            t0.elapsed().as_secs_f64() * 1000.0,
            vram_bytes as f64 / (1024.0 * 1024.0)
        );

        Ok(Some(Self {
            d_model: e,
            k_max,
            layers,
            gates,
            d_gate_scores,
            summary,
            vram_bytes,
        }))
    }

    #[inline]
    pub fn has_gate(&self) -> bool {
        !self.gates.is_empty()
    }

    /// Read back the `gates.len()` GPU probe scores and return their mean (`> 0.0` triggers ABL!).
    pub fn read_gate_score(&self, stream: &CudaStream) -> Result<f32> {
        if self.gates.is_empty() {
            return Ok(1.0);
        }
        let mut scores = vec![0.0f32; self.gates.len()];
        self.d_gate_scores.copy_to_f32(&mut scores, stream)?;
        stream.sync()?;
        let mean = scores.iter().sum::<f32>() / (scores.len() as f32);
        Ok(mean)
    }
}
