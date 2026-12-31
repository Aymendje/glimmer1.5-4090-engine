use crate::weights::{list_files, only_one, FileStamp};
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
/// When `gates` is non-empty (a sidecar with gate probes), normal prompts with
/// `mean(w_l · x_l + bias_l) <= 0` run bit-identically on plain weights with full CUDA Graphs;
/// only prompts whose gate score > 0 engage the fused `y -= s * Q (Q^T y)` projection!
pub struct AblSwitch {
    /// The file it was loaded from. It is part of what a saved cache belongs to.
    pub stamp: FileStamp,
    pub d_model: usize,
    pub k_max: usize,
    pub layers: Vec<Option<AblLayerProj>>,
    pub gates: Vec<AblGateProbe>,
    pub d_gate_scores: GpuBuf,
    pub summary: String,
    pub vram_bytes: usize,
}

/// The only `.abl*` file, if there is one.
fn find_abl_file(model_dir: &Path) -> Result<Option<PathBuf>> {
    let found = list_files(model_dir, |name, path| {
        [".abl2", ".abl3", ".ablq"].iter().any(|ext| name.ends_with(ext)) && path.is_file()
    })?;
    only_one(found, "the .abl2 file", model_dir)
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
    ensure!(out.iter().all(|v| v.is_finite()), "the abl2 file has a value that is not a number");
    *off += bytes;
    Ok(out)
}

/// One layer's projection as the file describes it: `[d_model, k_stride]` values, of which `kk` columns count.
struct AblFileLayer {
    q: Vec<f32>,
    kk: usize,
    s0: f32,
    s1: f32,
}

/// The content of a sidecar, checked against the model.
struct AblFile {
    kind: String,
    k_max: usize,
    layers: Vec<Option<AblFileLayer>>,
    /// Layer, bias and weights of each gate probe.
    gates: Vec<(usize, f32, Vec<f32>)>,
}

impl AblFile {
    fn parse(data: &[u8], n_layers: usize, d_model: usize, scale: f32) -> Result<Self> {
        ensure!(data.len() >= 16, "ABL sidecar too small");
        let magic = &data[0..4];
        let mut off = 4usize;
        let e = read_i32_le(data, &mut off)?;
        ensure!(usize::try_from(e).is_ok_and(|e| e == d_model), "ABL sidecar d_model {e} != model d_model {d_model}");
        let mut layers = Vec::with_capacity(n_layers);
        let k_max;
        match magic {
            b"ABLQ" => {
                k_max = read_i32_le(data, &mut off)?;
                ensure!((1..=8).contains(&k_max), "invalid ABLQ rank {k_max}");
                let q = read_f32_slice(data, &mut off, d_model * k_max as usize)?;
                layers.extend((0..n_layers).map(|_| Some(AblFileLayer { q: q.clone(), kk: k_max as usize, s0: scale, s1: scale })));
            }
            b"ABL2" | b"ABL3" => {
                let nl = read_i32_le(data, &mut off)?;
                k_max = read_i32_le(data, &mut off)?;
                ensure!((1..=8).contains(&k_max), "invalid ABL rank {k_max}");
                ensure!(usize::try_from(nl).is_ok_and(|n| n == n_layers), "ABL sidecar has {nl} layers, but the model has {n_layers}");
                for l in 0..n_layers {
                    let kk = read_i32_le(data, &mut off)?;
                    let a = read_f32_le(data, &mut off)? * scale;
                    let b = if magic == b"ABL3" { read_f32_le(data, &mut off)? * scale } else { a };
                    let q = read_f32_slice(data, &mut off, d_model * k_max as usize)?;
                    ensure!((0..=k_max).contains(&kk), "bad ABL layer {l} rank {kk}");
                    ensure!(a.is_finite() && b.is_finite(), "bad ABL layer {l} scale");
                    let used = kk > 0 && (a != 0.0 || b != 0.0);
                    layers.push(used.then_some(AblFileLayer { q, kk: kk as usize, s0: a, s1: b }));
                }
            }
            _ => bail!("unsupported ABL sidecar magic {:?}", String::from_utf8_lossy(magic)),
        }

        // Optional trailing GATE record: "GATE", i32 ng, ng x (i32 layer, f32 bias, f32 w[E]). Without one the
        // projection is always on, so a damaged record must not pass for none.
        let mut gates = Vec::new();
        if off < data.len() {
            ensure!(data[off..].starts_with(b"GATE"), "the ABL sidecar goes on after its layers, but not with a GATE record");
            off += 4;
            let ng = read_i32_le(data, &mut off)?;
            ensure!((1..=64).contains(&ng), "invalid ABL GATE count {ng}");
            for _ in 0..ng {
                let layer = read_i32_le(data, &mut off)?;
                let bias = read_f32_le(data, &mut off)?;
                ensure!((0..n_layers as i32).contains(&layer), "invalid ABL GATE layer {layer}");
                ensure!(bias.is_finite(), "invalid ABL GATE bias");
                gates.push((layer as usize, bias, read_f32_slice(data, &mut off, d_model)?));
            }
            ensure!(off == data.len(), "the ABL sidecar has {} bytes too many", data.len() - off);
        }
        Ok(Self { kind: String::from_utf8_lossy(magic).into_owned(), k_max: k_max as usize, layers, gates })
    }
}

impl AblSwitch {
    pub fn try_load(
        model_dir: &Path,
        expected_layers: usize,
        expected_d_model: usize,
        scale: f32,
        stream: &CudaStream,
    ) -> Result<Option<Self>> {
        let Some(path) = find_abl_file(model_dir)? else {
            return Ok(None);
        };
        let t0 = Instant::now();
        let stamp = FileStamp::of(&path)?;
        let data = std::fs::read(&path)
            .with_context(|| format!("failed to read ABL sidecar {}", path.display()))?;
        let AblFile { kind, k_max, layers: file_layers, gates: file_gates } =
            AblFile::parse(&data, expected_layers, expected_d_model, scale)
                .with_context(|| format!("cannot use the ABL sidecar {}", path.display()))?;

        let mut vram_bytes = 0usize;
        let mut layers = Vec::with_capacity(expected_layers);
        for layer in file_layers {
            layers.push(match layer {
                Some(AblFileLayer { q, kk, s0, s1 }) => {
                    let q = GpuBuf::from_f32(&q, stream)?;
                    vram_bytes += q.len_bytes();
                    Some(AblLayerProj { q, kk, k_stride: k_max, s0, s1 })
                }
                None => None,
            });
        }
        let active_layers = layers.iter().flatten().count();
        let mut gates = Vec::with_capacity(file_gates.len());
        for (layer, bias, w) in file_gates {
            let w = GpuBuf::from_f32(&w, stream)?;
            vram_bytes += w.len_bytes();
            gates.push(AblGateProbe { layer, bias, w });
        }

        let d_gate_scores = GpuBuf::alloc(gates.len().max(1) * 4)?;
        vram_bytes += d_gate_scores.len_bytes();
        stream.sync()?;

        let summary = format!(
            "{kind} rank<={k_max}, {active_layers}/{expected_layers} layers, scale x{scale:.2}, {}",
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
            stamp,
            d_model: expected_d_model,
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

#[cfg(test)]
mod tests {
    use super::*;

    const LAYERS: usize = 3;
    const WIDTH: usize = 8;

    fn put(out: &mut Vec<u8>, values: &[f32]) {
        out.extend(values.iter().flat_map(|v| v.to_le_bytes()));
    }

    /// Three layers of rank 2, of which the second is unused, and two gate probes.
    fn sidecar(magic: &[u8; 4], gates: bool) -> Vec<u8> {
        let int = |out: &mut Vec<u8>, v: usize| out.extend((v as i32).to_le_bytes());
        let mut out = magic.to_vec();
        int(&mut out, WIDTH);
        if magic != b"ABLQ" { int(&mut out, LAYERS); }
        int(&mut out, 2);
        for l in 0..if magic == b"ABLQ" { 1 } else { LAYERS } {
            if magic != b"ABLQ" { int(&mut out, if l == 1 { 0 } else { 2 }); put(&mut out, &[0.5]); }
            if magic == b"ABL3" { put(&mut out, &[0.25]); }
            put(&mut out, &[l as f32; WIDTH * 2]);
        }
        if gates {
            out.extend(b"GATE");
            int(&mut out, 2);
            for layer in [0, 2] { int(&mut out, layer); put(&mut out, &[1.5]); put(&mut out, &[2.0; WIDTH]); }
        }
        out
    }

    fn parse(data: &[u8]) -> Result<AblFile> { AblFile::parse(data, LAYERS, WIDTH, 2.0) }

    #[test]
    fn two_sidecars_are_refused() {
        let dir = crate::test_files::Dir::new("sidecars");
        assert_eq!(find_abl_file(&dir.0).unwrap(), None);
        for name in [".hidden.abl2", "switch.ABL2", "switch.abl2.json"] { std::fs::write(dir.0.join(name), "x").unwrap(); }
        assert_eq!(find_abl_file(&dir.0).unwrap(), Some(dir.0.join("switch.ABL2")));
        std::fs::write(dir.0.join("other.ablq"), "x").unwrap();
        let err = find_abl_file(&dir.0).unwrap_err().to_string();
        assert!(err.contains("keep only one"), "{err}");
    }

    #[test]
    fn a_damaged_sidecar_is_refused_and_never_loses_its_gate() {
        for magic in [b"ABLQ", b"ABL2", b"ABL3"] {
            let (bare, good) = (sidecar(magic, false), sidecar(magic, true));
            assert!(parse(&bare).unwrap().gates.is_empty());
            let file = parse(&good).unwrap();
            assert_eq!(file.gates.iter().map(|g| (g.0, g.1, g.2.len())).collect::<Vec<_>>(), [(0, 1.5, WIDTH), (2, 1.5, WIDTH)]);
            assert_eq!(file.layers.iter().map(Option::is_some).collect::<Vec<_>>(), [true, magic == b"ABLQ", true]);
            let last = file.layers[2].as_ref().unwrap();
            assert_eq!((file.k_max, last.kk, last.s0, last.s1), (2, 2, if magic == b"ABLQ" { 2.0 } else { 1.0 }, match magic { b"ABLQ" => 2.0, b"ABL2" => 1.0, _ => 0.5 }));
            // Cut off anywhere. Exactly between layers and gate, the file is a complete one without a gate.
            for len in (0..good.len()).filter(|&len| len != bare.len()) {
                assert!(parse(&good[..len]).is_err(), "{len} of {} bytes", good.len());
            }
            // The first bytes of the gate record damaged: before, the projection was then always on.
            for at in bare.len()..bare.len() + 4 {
                let mut bad = good.clone();
                bad[at] ^= 1;
                assert!(parse(&bad).is_err(), "byte {at}");
            }
            assert!(parse(&[&good[..], &[0]].concat()).is_err() && parse(&[&bare[..], &[0]].concat()).is_err());
            assert!(AblFile::parse(&good, LAYERS, WIDTH + 1, 1.0).is_err());
        }
        let good = sidecar(b"ABL2", true);
        for layers in [LAYERS - 1, LAYERS + 1] {
            let err = AblFile::parse(&good, layers, WIDTH, 1.0).err().unwrap().to_string();
            assert!(err.contains("has 3 layers"), "{err}");
        }
        // Rank, scale and a weight that make no sense.
        for (at, value) in [(12, 9i32.to_le_bytes()), (12, (-1i32).to_le_bytes()), (16, 3i32.to_le_bytes()), (16, (-1i32).to_le_bytes()),
                            (20, f32::NAN.to_le_bytes()), (28, f32::INFINITY.to_le_bytes())] {
            let mut bad = good.clone();
            bad[at..at + 4].copy_from_slice(&value);
            assert!(parse(&bad).is_err(), "at {at}");
        }
    }
}
