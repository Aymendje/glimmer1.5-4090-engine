mod ffi;
pub mod runtime;

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use std::ffi::{CStr, CString};
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeviceInfo {
    pub name: String,
    pub sm_major: i32,
    pub sm_minor: i32,
    pub sm_count: i32,
    pub l2_mib: f64,
    pub shared_mem_per_sm_kib: f64,
    pub total_vram_mib: f64,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct BandwidthResult {
    pub gddr_copy_gb_s: f64,
    pub pcie_h2d_gb_s: f64,
    pub pcie_d2h_gb_s: f64,
    pub kv_1m_park_ms: f64,
    pub kv_1m_restore_ms: f64,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub enum W4A16Mode {
    FusedSm89 = 0,
    TwoPassCublasFp32Acc = 1,
    TwoPassCublasFp16Acc = 2,
    FusedSm89Fp16Acc = 3,
    TwoPassCublasInt8 = 4,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub enum KvLayoutMode {
    LegacyQ4_0 = 0,
    PlanarUint4 = 1,
    PlanarUint4TensorCoreV2 = 2,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub enum Exl3Mode {
    FusedFp32Acc = 0,
    FusedFp16Acc = 1,
    TwoPassCublasInt8 = 2,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct GemmResult {
    pub m: i32,
    pub n: i32,
    pub k: i32,
    pub median_us: f64,
    pub p95_us: f64,
    pub eff_gb_s: f64,
    pub eff_tflops: f64,
    pub max_abs_err: f64,
    pub rel_l2_err: f64,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct FusedOpsResult {
    pub batch: i32,
    pub unfused_eager_us: f64,
    pub fused_eager_us: f64,
    pub fused_graph_us: f64,
    pub max_abs_err: f64,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct FlashDecodeResult {
    pub ctx_len: i32,
    pub single_layer_us: f64,
    pub all_13_layers_ms: f64,
    pub eff_gb_s: f64,
    pub max_abs_err: f64,
    pub rel_l2_err: f64,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Exl3Result {
    pub m: i32,
    pub n: i32,
    pub k: i32,
    pub k2: i32,
    pub median_us: f64,
    pub p95_us: f64,
    pub eff_gb_s: f64,
    pub eff_tflops: f64,
    pub max_abs_err: f64,
    pub rel_l2_err: f64,
}

pub fn device_info(device_id: i32) -> Result<DeviceInfo> {
    let mut raw = ffi::GlimmerDeviceInfo {
        name: [0; 128],
        sm_major: 0,
        sm_minor: 0,
        sm_count: 0,
        l2_bytes: 0,
        shared_mem_per_sm: 0,
        total_vram_bytes: 0,
    };
    let rc = unsafe { ffi::glimmer_get_device_info(device_id, &mut raw) };
    if rc != 0 {
        bail!("glimmer_get_device_info failed with code {rc}");
    }
    let name = unsafe { CStr::from_ptr(raw.name.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    Ok(DeviceInfo {
        name,
        sm_major: raw.sm_major,
        sm_minor: raw.sm_minor,
        sm_count: raw.sm_count,
        l2_mib: raw.l2_bytes as f64 / (1024.0 * 1024.0),
        shared_mem_per_sm_kib: raw.shared_mem_per_sm as f64 / 1024.0,
        total_vram_mib: raw.total_vram_bytes as f64 / (1024.0 * 1024.0),
    })
}

pub fn bench_bandwidth() -> Result<BandwidthResult> {
    let mut raw = ffi::GlimmerBwResult::default();
    let rc = unsafe { ffi::glimmer_bench_bandwidth(&mut raw) };
    if rc != 0 {
        bail!("glimmer_bench_bandwidth failed with code {rc}");
    }
    Ok(BandwidthResult {
        gddr_copy_gb_s: raw.gddr_copy_gb_s,
        pcie_h2d_gb_s: raw.pcie_h2d_gb_s,
        pcie_d2h_gb_s: raw.pcie_d2h_gb_s,
        kv_1m_park_ms: raw.kv_1m_park_ms,
        kv_1m_restore_ms: raw.kv_1m_restore_ms,
    })
}

pub fn bench_w4a16(m: i32, n: i32, k: i32, mode: W4A16Mode) -> Result<GemmResult> {
    let mut raw = ffi::GlimmerGemmResult::default();
    let rc = unsafe { ffi::glimmer_bench_w4a16(m, n, k, mode as i32, &mut raw) };
    if rc != 0 {
        bail!("glimmer_bench_w4a16(m={m}, n={n}, k={k}, mode={mode:?}) failed with code {rc}");
    }
    Ok(GemmResult {
        m: raw.m,
        n: raw.n,
        k: raw.k,
        median_us: raw.median_us,
        p95_us: raw.p95_us,
        eff_gb_s: raw.eff_gb_s,
        eff_tflops: raw.eff_tflops,
        max_abs_err: raw.max_abs_err,
        rel_l2_err: raw.rel_l2_err,
    })
}

pub fn bench_fused_ops(batch: i32) -> Result<FusedOpsResult> {
    let mut raw = ffi::GlimmerFusedOpsResult::default();
    let rc = unsafe { ffi::glimmer_bench_fused_ops(batch, &mut raw) };
    if rc != 0 {
        bail!("glimmer_bench_fused_ops(batch={batch}) failed with code {rc}");
    }
    Ok(FusedOpsResult {
        batch: raw.batch,
        unfused_eager_us: raw.unfused_eager_us,
        fused_eager_us: raw.fused_eager_us,
        fused_graph_us: raw.fused_graph_us,
        max_abs_err: raw.max_abs_err,
    })
}

pub fn bench_flash_decode_q4(ctx_len: i32, layout: KvLayoutMode) -> Result<FlashDecodeResult> {
    let mut raw = ffi::GlimmerFlashDecodeResult::default();
    let rc = unsafe { ffi::glimmer_bench_flash_decode_q4(ctx_len, layout as i32, &mut raw) };
    if rc != 0 {
        bail!(
            "glimmer_bench_flash_decode_q4(ctx_len={ctx_len}, layout={layout:?}) failed with code {rc}"
        );
    }
    Ok(FlashDecodeResult {
        ctx_len: raw.ctx_len,
        single_layer_us: raw.single_layer_us,
        all_13_layers_ms: raw.all_13_layers_ms,
        eff_gb_s: raw.eff_gb_s,
        max_abs_err: raw.max_abs_err,
        rel_l2_err: raw.rel_l2_err,
    })
}

pub fn bench_exl3_record(
    blob_path: &Path,
    file_off: u64,
    rec_bytes: u64,
    m: i32,
    mode: Exl3Mode,
) -> Result<Exl3Result> {
    let c_path = CString::new(blob_path.to_string_lossy().as_bytes())?;
    let mut raw = ffi::GlimmerExl3Result::default();
    let rc = unsafe {
        ffi::glimmer_bench_exl3_record(
            c_path.as_ptr(),
            file_off,
            rec_bytes,
            m,
            mode as i32,
            &mut raw,
        )
    };
    if rc != 0 {
        bail!("glimmer_bench_exl3_record(off={file_off}, m={m}, mode={mode:?}) failed with code {rc}");
    }
    Ok(Exl3Result {
        m: raw.m,
        n: raw.n,
        k: raw.k,
        k2: raw.k2,
        median_us: raw.median_us,
        p95_us: raw.p95_us,
        eff_gb_s: raw.eff_gb_s,
        eff_tflops: raw.eff_tflops,
        max_abs_err: raw.max_abs_err,
        rel_l2_err: raw.rel_l2_err,
    })
}
