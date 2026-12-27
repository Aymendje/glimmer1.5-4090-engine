use serde::{Deserialize, Serialize};

/// Exact architectural constants for Meta Muse Glimmer 1.5 30B (dense hybrid SWA + NoPE).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Glimmer15Config {
    pub n_layers: usize,
    pub n_swa_layers: usize,
    pub n_global_layers: usize,
    pub d_model: usize,
    pub d_ff: usize,
    pub n_heads_q: usize,
    pub n_heads_kv: usize,
    pub head_dim: usize,
    pub swa_window: usize,
    pub rope_theta: f32,
    pub max_context: usize,
    pub rms_eps_pre: f32,
    pub rms_eps_post: f32,
    pub logit_scale: f32,
    pub logit_softcap: f32,
    pub dflash_layers: usize,
    pub dflash_max_draft: usize,
}

impl Glimmer15Config {
    pub const DEFAULT: Self = Self {
        n_layers: 52,
        n_swa_layers: 39,
        n_global_layers: 13,
        d_model: 6656,
        d_ff: 19968,
        n_heads_q: 32,
        n_heads_kv: 2,
        head_dim: 128,
        swa_window: 2048,
        rope_theta: 500_000.0,
        max_context: 1_048_576,
        rms_eps_pre: 1e-6,
        rms_eps_post: 1e-8,
        logit_scale: 0.196,
        logit_softcap: 20.0,
        dflash_layers: 5,
        dflash_max_draft: 15,
    };

    /// Layer `l` uses sliding window attention iff `l % 4 != 3`; every 4th layer is global NoPE.
    pub const fn is_global_layer(layer: usize) -> bool {
        layer % 4 == 3
    }

    /// Q projection output dim (`n_heads_q * head_dim = 4096`).
    pub const fn q_dim(&self) -> usize {
        self.n_heads_q * self.head_dim
    }

    /// K/V projection output dim (`n_heads_kv * head_dim = 256`).
    pub const fn kv_dim(&self) -> usize {
        self.n_heads_kv * self.head_dim
    }

    /// All 8 linear projection shapes `(name, k, n)` per layer.
    pub const fn layer_projections(&self) -> [(&'static str, usize, usize); 8] {
        let e = self.d_model;
        let q = self.q_dim();
        let kv = self.kv_dim();
        let ff = self.d_ff;
        [
            ("attn_q", e, q),
            ("attn_k", e, kv),
            ("attn_v", e, kv),
            ("attn_gate", e, q),
            ("attn_output", q, e),
            ("ffn_gate", e, ff),
            ("ffn_up", e, ff),
            ("ffn_down", ff, e),
        ]
    }

    /// Total FLOPs (2 * M * N * K) across all 52 layers' linear projections per token.
    pub fn linear_flops_per_token(&self) -> u64 {
        let per_layer: u64 = self
            .layer_projections()
            .iter()
            .map(|&(_, k, n)| 2u64 * (k as u64) * (n as u64))
            .sum();
        per_layer * (self.n_layers as u64)
    }

    /// Global `q4_0` KV bytes per token across all 13 global layers (18 bytes per 32 values).
    pub const fn global_kv_q4_bytes_per_token(&self) -> usize {
        let blocks_per_head = self.head_dim / 32; // 4 blocks of 32
        let bytes_per_head = blocks_per_head * 18; // 72 B
        // K + V across n_heads_kv * n_global_layers
        2 * self.n_heads_kv * bytes_per_head * self.n_global_layers
    }

    /// Total global `q4_0` KV size in bytes at `ctx_len` tokens.
    pub const fn global_kv_q4_bytes(&self, ctx_len: usize) -> u64 {
        (self.global_kv_q4_bytes_per_token() as u64) * (ctx_len as u64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dimensions_are_multiples_of_128() {
        let cfg = Glimmer15Config::DEFAULT;
        for (name, k, n) in cfg.layer_projections() {
            assert_eq!(k % 128, 0, "{name} k={k} not multiple of 128");
            assert_eq!(n % 128, 0, "{name} n={n} not multiple of 128");
        }
    }

    #[test]
    fn global_kv_1m_footprint_matches_measured() {
        let cfg = Glimmer15Config::DEFAULT;
        let gib = cfg.global_kv_q4_bytes(cfg.max_context) as f64 / (1024.0 * 1024.0 * 1024.0);
        // 13 * 2 * 2 * 72 = 3,744 B/tok -> 3.656 GiB at 1,048,576 tokens
        assert!((gib - 3.65625).abs() < 1e-4, "got {gib} GiB");
    }
}
