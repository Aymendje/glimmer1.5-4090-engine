use crate::config::Glimmer15Config;
use serde::{Deserialize, Serialize};

/// Hardware roofline constants for NVIDIA GeForce RTX 4090 (AD102 / sm_89).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Rtx4090Spec {
    pub sm_count: u32,
    pub l2_cache_mib: u32,
    pub vram_mib: u32,
    pub mem_bw_gb_s: f64,
    pub fp16_tc_fp32acc_tflops: f64,
    pub fp16_tc_fp16acc_tflops: f64,
    pub int8_tc_tops: f64,
    pub pcie4_x16_peak_gb_s: f64,
}

impl Rtx4090Spec {
    pub const DEFAULT: Self = Self {
        sm_count: 128,
        l2_cache_mib: 72,
        vram_mib: 24_564,
        mem_bw_gb_s: 1008.0,
        fp16_tc_fp32acc_tflops: 165.2,
        fp16_tc_fp16acc_tflops: 330.3,
        int8_tc_tops: 660.6,
        pcie4_x16_peak_gb_s: 26.0,
    };

    /// Theoretical speed-of-light plain decode (tok/s) given resident model weight bytes.
    pub fn theoretical_decode_tok_s(&self, weight_bytes: u64) -> f64 {
        (self.mem_bw_gb_s * 1e9) / (weight_bytes as f64)
    }

    /// Theoretical compute ceiling (tok/s) for linear prefill using FP16 Tensor Cores (FP32 accum).
    pub fn theoretical_prefill_fp16_fp32acc_tok_s(&self, cfg: &Glimmer15Config) -> f64 {
        (self.fp16_tc_fp32acc_tflops * 1e12) / (cfg.linear_flops_per_token() as f64)
    }

    /// Theoretical compute ceiling (tok/s) for linear prefill using FP16 Tensor Cores (FP16 accum).
    pub fn theoretical_prefill_fp16_fp16acc_tok_s(&self, cfg: &Glimmer15Config) -> f64 {
        (self.fp16_tc_fp16acc_tflops * 1e12) / (cfg.linear_flops_per_token() as f64)
    }
}
