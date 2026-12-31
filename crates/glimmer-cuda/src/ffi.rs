use std::os::raw::{c_char, c_float, c_int, c_uint, c_void};

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GlimmerDeviceInfo {
    pub name: [c_char; 128],
    pub sm_major: c_int,
    pub sm_minor: c_int,
    pub sm_count: c_int,
    pub l2_bytes: c_int,
    pub shared_mem_per_sm: c_int,
    pub total_vram_bytes: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct GlimmerBwResult {
    pub gddr_copy_gb_s: f64,
    pub pcie_h2d_gb_s: f64,
    pub pcie_d2h_gb_s: f64,
    pub kv_1m_park_ms: f64,
    pub kv_1m_restore_ms: f64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct GlimmerGemmResult {
    pub m: c_int,
    pub n: c_int,
    pub k: c_int,
    pub median_us: f64,
    pub p95_us: f64,
    pub eff_gb_s: f64,
    pub eff_tflops: f64,
    pub max_abs_err: f64,
    pub rel_l2_err: f64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct GlimmerFusedOpsResult {
    pub batch: c_int,
    pub unfused_eager_us: f64,
    pub fused_eager_us: f64,
    pub fused_graph_us: f64,
    pub max_abs_err: f64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct GlimmerFlashDecodeResult {
    pub ctx_len: c_int,
    pub single_layer_us: f64,
    pub all_13_layers_ms: f64,
    pub eff_gb_s: f64,
    pub max_abs_err: f64,
    pub rel_l2_err: f64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct GlimmerExl3Result {
    pub m: c_int,
    pub n: c_int,
    pub k: c_int,
    pub k2: c_int,
    pub median_us: f64,
    pub p95_us: f64,
    pub eff_gb_s: f64,
    pub eff_tflops: f64,
    pub max_abs_err: f64,
    pub rel_l2_err: f64,
}

/// Which token each row of the output matrix belongs to. See `GlimmerVocabOrder` in `common.cuh`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VocabOrder {
    /// Rows before this one hold the token of the same number.
    pub hot: c_int,
    /// The special tokens lie between `hot` and this row; the remaining ordinary tokens follow.
    pub cold: c_int,
    /// ID of the first special token.
    pub special: c_int,
}

impl VocabOrder {
    /// Every row holds the token of the same number.
    pub fn plain(vocab: usize) -> Self {
        Self { hot: vocab as c_int, cold: vocab as c_int, special: vocab as c_int }
    }

    pub fn id(&self, row: u32) -> u32 {
        let row = row as c_int;
        let id = if row < self.hot {
            row
        } else if row < self.cold {
            row + (self.special - self.hot)
        } else {
            row - (self.cold - self.hot)
        };
        id as u32
    }
}

extern "C" {
    pub fn glimmer_get_device_info(device_id: c_int, out: *mut GlimmerDeviceInfo) -> c_int;
    pub fn glimmer_bench_bandwidth(out: *mut GlimmerBwResult) -> c_int;
    pub fn glimmer_bench_w4a16(
        m: c_int,
        n: c_int,
        k: c_int,
        mode: c_int,
        out: *mut GlimmerGemmResult,
    ) -> c_int;
    pub fn glimmer_bench_fused_ops(batch: c_int, out: *mut GlimmerFusedOpsResult) -> c_int;
    pub fn glimmer_bench_flash_decode_q4(
        ctx_len: c_int,
        layout_mode: c_int,
        out: *mut GlimmerFlashDecodeResult,
    ) -> c_int;
    pub fn glimmer_bench_exl3_record(
        blob_path: *const c_char,
        file_off: u64,
        rec_bytes: u64,
        m: c_int,
        mode: c_int,
        out: *mut GlimmerExl3Result,
    ) -> c_int;

    // Runtime memory, streams, cuBLAS, CUDA Graphs
    pub fn glimmer_cuda_mem_free(bytes: *mut usize) -> c_int;
    pub fn glimmer_cuda_malloc(ptr: *mut *mut c_void, bytes: usize) -> c_int;
    pub fn glimmer_cuda_free(ptr: *mut c_void) -> c_int;
    pub fn glimmer_cuda_host_alloc_pinned(ptr: *mut *mut c_void, bytes: usize) -> c_int;
    pub fn glimmer_cuda_host_free_pinned(ptr: *mut c_void) -> c_int;
    pub fn glimmer_cuda_memcpy_h2d(dst: *mut c_void, src: *const c_void, bytes: usize, stream: *mut c_void) -> c_int;
    pub fn glimmer_cuda_memcpy_d2h(dst: *mut c_void, src: *const c_void, bytes: usize, stream: *mut c_void) -> c_int;
    pub fn glimmer_cuda_memcpy_d2d(dst: *mut c_void, src: *const c_void, bytes: usize, stream: *mut c_void) -> c_int;
    pub fn glimmer_cuda_memset_zero(dst: *mut c_void, bytes: usize, stream: *mut c_void) -> c_int;
    pub fn glimmer_cuda_stream_create(out_stream: *mut *mut c_void) -> c_int;
    pub fn glimmer_cuda_stream_sync(stream: *mut c_void) -> c_int;
    pub fn glimmer_cuda_stream_destroy(stream: *mut c_void) -> c_int;
    pub fn glimmer_cuda_event_create(out_event: *mut *mut c_void) -> c_int;
    pub fn glimmer_cuda_timing_event_create(out_event: *mut *mut c_void) -> c_int;
    pub fn glimmer_cuda_elapsed_ms(start: *mut c_void, end: *mut c_void, ms: *mut c_float) -> c_int;
    pub fn glimmer_cuda_event_record(event: *mut c_void, stream: *mut c_void) -> c_int;
    pub fn glimmer_cuda_stream_wait_event(stream: *mut c_void, event: *mut c_void) -> c_int;
    pub fn glimmer_cuda_event_sync(event: *mut c_void) -> c_int;
    pub fn glimmer_cuda_event_destroy(event: *mut c_void) -> c_int;
    pub fn glimmer_cublas_create(out_handle: *mut *mut c_void, stream: *mut c_void) -> c_int;
    pub fn glimmer_cublas_destroy(handle: *mut c_void) -> c_int;
    pub fn glimmer_graph_begin_capture(stream: *mut c_void) -> c_int;
    pub fn glimmer_graph_end_capture(stream: *mut c_void, out_exec: *mut *mut c_void) -> c_int;
    pub fn glimmer_graph_launch(exec: *mut c_void, stream: *mut c_void) -> c_int;
    pub fn glimmer_graph_destroy(exec: *mut c_void) -> c_int;

    // Runtime ops
    pub fn glimmer_rt_rmsnorm(
        stream: *mut c_void, x: *const c_float, w: *const c_float, out: *mut c_float,
        rows: c_int, dim: c_int, eps: c_float,
    ) -> c_int;
    pub fn glimmer_rt_postnorm_res_add(
        stream: *mut c_void, branch: *const c_float, w: *const c_float, residual: *const c_float,
        out: *mut c_float, rows: c_int, dim: c_int, eps: c_float,
    ) -> c_int;
    pub fn glimmer_rt_postnorm_abl_res_add(
        stream: *mut c_void, branch: *const c_float, w: *const c_float, residual: *const c_float,
        q: *const c_float, out: *mut c_float, rows: c_int, dim: c_int, kk: c_int, k_stride: c_int,
        abl_scale: c_float, eps: c_float,
    ) -> c_int;
    pub fn glimmer_rt_abl_gate_dot(
        stream: *mut c_void, x_last: *const c_float, w_gate: *const c_float, out_scores: *mut c_float,
        gate_idx: c_int, dim: c_int, bias: c_float,
    ) -> c_int;
    pub fn glimmer_rt_qk_norm_rope(
        stream: *mut c_void, q: *mut c_float, k: *mut c_float, q_w: *const c_float, k_w: *const c_float,
        start_pos: c_int, d_pos: *const c_int, seq_len: c_int, apply_rope: c_int,
        rope_base: c_float, eps: c_float,
    ) -> c_int;
    pub fn glimmer_rt_qk_norm_rope_tree(
        stream: *mut c_void, q: *mut c_float, k: *mut c_float, q_w: *const c_float, k_w: *const c_float,
        start_pos: c_int, d_pos: *const c_int, d_tree_depths: *const c_int, seq_len: c_int, apply_rope: c_int,
        rope_base: c_float, eps: c_float,
    ) -> c_int;
    pub fn glimmer_rt_qk_norm_rope_batched(
        stream: *mut c_void, q: *mut c_float, k: *mut c_float, q_w: *const c_float, k_w: *const c_float,
        d_positions: *const c_int, batch: c_int, apply_rope: c_int, rope_base: c_float, eps: c_float,
    ) -> c_int;
    pub fn glimmer_rt_sigmoid_mul(
        stream: *mut c_void, attn_out: *const c_float, gate: *const c_float, out: *mut c_float, n: usize,
    ) -> c_int;
    pub fn glimmer_rt_swiglu(
        stream: *mut c_void, gate: *const c_float, up: *const c_float, out: *mut c_float, n: usize,
    ) -> c_int;
    pub fn glimmer_rt_logit_softcap_argmax(
        stream: *mut c_void, logits: *mut c_float, vocab_size: c_int, scale: c_float, softcap: c_float,
        order: VocabOrder, d_argmax_out: *mut u32,
    ) -> c_int;

    // Runtime linear backends
    #[allow(dead_code)]
    pub fn glimmer_rt_exl3_linear(
        stream: *mut c_void, cublas_handle: *mut c_void,
        x: *const c_float, suh_f16: *const c_void, svh_f16: *const c_void, trellis_u32: *const c_void,
        y: *mut c_float,
        ws_xr: *mut c_void, ws_z: *mut c_float, ws_xr_tmp: *mut c_float,
        ws_xi8: *mut i8, ws_wtmp: *mut c_void, ws_sx: *mut c_float, ws_ci32: *mut i32,
        m: c_int, k: c_int, n: c_int, k2: c_int, use_int8_prefill: c_int,
    ) -> c_int;
    pub fn glimmer_rt_exl3_linear_epilogue(
        stream: *mut c_void, cublas_handle: *mut c_void,
        x: *const c_float, suh_f16: *const c_void, svh_f16: *const c_void, trellis_u32: *const c_void,
        aux: *const c_float, y: *mut c_float,
        ws_xr: *mut c_void, ws_z: *mut c_float, ws_xr_tmp: *mut c_float,
        ws_xi8: *mut i8, ws_wtmp: *mut c_void, ws_sx: *mut c_float, ws_ci32: *mut i32,
        m: c_int, k: c_int, n: c_int, k2: c_int, use_int8_prefill: c_int, epilogue_mode: c_int,
    ) -> c_int;
    pub fn glimmer_rt_exl3_linear_fused(
        stream: *mut c_void, cublas_handle: *mut c_void,
        x: *const c_float, suh_f16: *const c_void, svh_f16: *const c_void, trellis_u32: *const c_void,
        aux: *const c_float, y: *mut c_float,
        next_suh_f16: *const c_void, next_xr_f16: *mut c_void,
        ws_xr: *mut c_void, ws_z: *mut c_float, ws_xr_tmp: *mut c_float,
        ws_xi8: *mut i8, ws_wtmp: *mut c_void, ws_sx: *mut c_float, ws_ci32: *mut i32,
        m: c_int, k: c_int, n: c_int, k2: c_int, use_int8_prefill: c_int, epilogue_mode: c_int, skip_prerot: c_int,
    ) -> c_int;
    pub fn glimmer_rt_set_f16_sums(choice: c_int) -> c_int;
    pub fn glimmer_rt_same_rows() -> c_int;
    pub fn glimmer_rt_arithmetic() -> c_uint;
    pub fn glimmer_rt_exl3_linear_ks(
        stream: *mut c_void, cublas_handle: *mut c_void,
        x: *const c_float, suh_f16: *const c_void, svh_f16: *const c_void, trellis_u32: *const c_void,
        aux: *const c_float, y: *mut c_float,
        next_suh_f16: *const c_void, next_xr_f16: *mut c_void,
        ws_xr: *mut c_void, ws_z: *mut c_float, ws_xr_tmp: *mut c_float,
        ws_xi8: *mut i8, ws_wtmp: *mut c_void, ws_sx: *mut c_float, ws_ci32: *mut i32,
        m: c_int, k: c_int, n: c_int, k2: c_int, use_int8_prefill: c_int, epilogue_mode: c_int, skip_prerot: c_int,
        ks_override: c_int,
    ) -> c_int;
    pub fn glimmer_rt_sigmoid_mul_prerot(
        stream: *mut c_void, attn_out: *const c_float, gate: *const c_float,
        next_suh_f16: *const c_void, next_xr_f16: *mut c_void, m: c_int, n: c_int,
    ) -> c_int;
    pub fn glimmer_rt_swiglu_prerot(
        stream: *mut c_void, gate: *const c_float, up: *const c_float,
        next_suh_f16: *const c_void, next_xr_f16: *mut c_void, m: c_int, n: c_int,
    ) -> c_int;
    pub fn glimmer_rt_q6k_linear(
        stream: *mut c_void, cublas_handle: *mut c_void,
        x: *const c_float, w_q6k: *const c_void, y: *mut c_float,
        ws_w16: *mut c_void, ws_x16: *mut c_void,
        m: c_int, k: c_int, n: c_int,
    ) -> c_int;
    pub fn glimmer_rt_f16_linear(
        stream: *mut c_void, cublas_handle: *mut c_void,
        x: *const c_float, w_f16: *const c_void, y: *mut c_float,
        ws_x16: *mut c_void,
        m: c_int, k: c_int, n: c_int,
    ) -> c_int;

    pub fn glimmer_rt_f16_linear_rows(
        stream: *mut c_void, x: *const c_float, w_f16: *const c_void, y: *mut c_float,
        ws_x16: *mut c_void, ws_parts: *mut c_float, ws_parts_bytes: usize, m: c_int, k: c_int, n: c_int,
    ) -> c_int;

    // Runtime attention & DDR4 KV park/restore
    pub fn glimmer_rt_swa_attn(
        stream: *mut c_void, q: *const c_float, k: *const c_float, v: *const c_float,
        k_ring: *mut c_void, v_ring: *mut c_void,
        part_o: *mut c_float, part_m: *mut c_float, part_l: *mut c_float, o: *mut c_float,
        start_pos: c_int, d_pos: *const c_int, seq_len: c_int, swa_ring: c_int, window: c_int,
    ) -> c_int;
    pub fn glimmer_rt_swa_attn_tree(
        stream: *mut c_void, q: *const c_float, k: *const c_float, v: *const c_float,
        k_ring: *mut c_void, v_ring: *mut c_void,
        part_o: *mut c_float, part_m: *mut c_float, part_l: *mut c_float, o: *mut c_float,
        start_pos: c_int, d_pos: *const c_int, d_slot: *const c_int,
        d_tree_depths: *const c_int, d_tree_masks: *const u32,
        seq_len: c_int, swa_ring: c_int, window: c_int,
    ) -> c_int;
    pub fn glimmer_rt_global_attn_q4(
        stream: *mut c_void, q: *const c_float, k: *const c_float, v: *const c_float,
        k_qs: *mut c_void, k_sc: *mut c_void, v_qs: *mut c_void, v_sc: *mut c_void,
        part_o: *mut c_float, part_m: *mut c_float, part_l: *mut c_float, o: *mut c_float,
        start_pos: c_int, d_pos: *const c_int, seq_len: c_int, max_ctx: c_int, use_tc_v2: c_int,
    ) -> c_int;
    pub fn glimmer_rt_kv_park_global_layer(
        stream: *mut c_void,
        d_kqs: *const c_void, d_ksc: *const c_void, d_vqs: *const c_void, d_vsc: *const c_void,
        h_pinned_dst: *mut c_void, seq_len: c_int, max_ctx: c_int,
    ) -> c_int;
    pub fn glimmer_rt_kv_restore_global_layer(
        stream: *mut c_void,
        d_kqs: *mut c_void, d_ksc: *mut c_void, d_vqs: *mut c_void, d_vsc: *mut c_void,
        h_pinned_src: *const c_void, seq_len: c_int, max_ctx: c_int,
    ) -> c_int;
    pub fn glimmer_rt_swa_decode_batched(
        stream: *mut c_void, q: *const c_float, k: *const c_float, v: *const c_float,
        k_pool: *mut c_void, v_pool: *mut c_void,
        part_o: *mut c_float, part_m: *mut c_float, part_l: *mut c_float, o: *mut c_float,
        d_slots: *const c_int, d_positions: *const c_int, batch: c_int, swa_ring: c_int, window: c_int,
    ) -> c_int;
    pub fn glimmer_rt_swa_decode_batched_tree(
        stream: *mut c_void, q: *const c_float, k: *const c_float, v: *const c_float,
        k_pool: *mut c_void, v_pool: *mut c_void,
        part_o: *mut c_float, part_m: *mut c_float, part_l: *mut c_float, o: *mut c_float,
        d_slots: *const c_int, d_positions: *const c_int,
        d_rope_positions: *const c_int, d_tree_base: *const c_int, d_tree_masks: *const u32,
        batch: c_int, swa_ring: c_int, window: c_int,
    ) -> c_int;
    pub fn glimmer_rt_global_prefill_q4_paged(
        stream: *mut c_void, q: *const c_float, k: *const c_float, v: *const c_float,
        k_qs: *mut c_void, k_sc: *mut c_void, v_qs: *mut c_void, v_sc: *mut c_void,
        d_block_table: *const c_int, o: *mut c_float, start_pos: c_int, seq_len: c_int, max_ctx: c_int,
    ) -> c_int;
    pub fn glimmer_rt_global_verify_q4_paged(
        stream: *mut c_void, q: *const c_float, k: *const c_float, v: *const c_float,
        k_qs: *mut c_void, k_sc: *mut c_void, v_qs: *mut c_void, v_sc: *mut c_void,
        d_block_table: *const c_int, part_o: *mut c_float, part_m: *mut c_float, part_l: *mut c_float, o: *mut c_float,
        start_pos: c_int, d_pos: *const c_int, seq_len: c_int, max_ctx: c_int,
    ) -> c_int;
    pub fn glimmer_rt_global_verify_q4_paged_tree(
        stream: *mut c_void, q: *const c_float, k: *const c_float, v: *const c_float,
        k_qs: *mut c_void, k_sc: *mut c_void, v_qs: *mut c_void, v_sc: *mut c_void,
        d_block_table: *const c_int, part_o: *mut c_float, part_m: *mut c_float, part_l: *mut c_float, o: *mut c_float,
        start_pos: c_int, d_pos: *const c_int, d_tree_masks: *const u32, seq_len: c_int, max_ctx: c_int,
    ) -> c_int;
    pub fn glimmer_rt_global_decode_q4_paged_batched(
        stream: *mut c_void, q: *const c_float, k: *const c_float, v: *const c_float,
        k_qs: *mut c_void, k_sc: *mut c_void, v_qs: *mut c_void, v_sc: *mut c_void,
        part_o: *mut c_float, part_m: *mut c_float, part_l: *mut c_float, o: *mut c_float,
        d_block_tables: *const c_int, bt_stride: c_int, d_positions: *const c_int, batch: c_int, max_ctx: c_int,
        use_tc_v2: c_int,
    ) -> c_int;
    pub fn glimmer_rt_global_decode_q4_paged_batched_tree(
        stream: *mut c_void, q: *const c_float, k: *const c_float, v: *const c_float,
        k_qs: *mut c_void, k_sc: *mut c_void, v_qs: *mut c_void, v_sc: *mut c_void,
        part_o: *mut c_float, part_m: *mut c_float, part_l: *mut c_float, o: *mut c_float,
        d_block_tables: *const c_int, bt_stride: c_int, d_positions: *const c_int,
        d_tree_base: *const c_int, d_tree_masks: *const u32,
        batch: c_int, max_ctx: c_int, use_tc_v2: c_int,
    ) -> c_int;
    pub fn glimmer_rt_global_decode_q4_paged_batched_qtiled(
        stream: *mut c_void, q: *const c_float, k: *const c_float, v: *const c_float,
        k_qs: *mut c_void, k_sc: *mut c_void, v_qs: *mut c_void, v_sc: *mut c_void,
        part_o: *mut c_float, part_m: *mut c_float, part_l: *mut c_float, o: *mut c_float,
        d_block_tables: *const c_int, bt_stride: c_int, d_positions: *const c_int,
        d_tree_base: *const c_int, d_tree_masks: *const u32,
        d_tile_row_start: *const c_int, d_tile_row_count: *const c_int,
        max_tiles: c_int, batch: c_int, max_ctx: c_int,
    ) -> c_int;
    pub fn glimmer_rt_swa_compact_f16(
        stream: *mut c_void, k_ring: *mut c_void, v_ring: *mut c_void,
        d_path: *const c_int, n_commit: c_int, base_pos: c_int, swa_ring: c_int,
    ) -> c_int;
    pub fn glimmer_rt_swa_compact_f16_all_layers(
        stream: *mut c_void, d_k_rings: *const *mut c_void, d_v_rings: *const *mut c_void,
        n_swa_layers: c_int, slot_idx: c_int, d_path: *const c_int, n_commit: c_int,
        base_pos: c_int, swa_ring: c_int,
    ) -> c_int;
    pub fn glimmer_rt_global_compact_q4_paged(
        stream: *mut c_void, k_qs: *mut c_void, k_sc: *mut c_void, v_qs: *mut c_void, v_sc: *mut c_void,
        d_block_table: *const c_int, d_path: *const c_int, n_commit: c_int, base_pos: c_int, max_ctx: c_int,
    ) -> c_int;
    pub fn glimmer_rt_global_compact_q4_paged_all_layers(
        stream: *mut c_void,
        d_k_qs_arr: *const *mut c_void, d_k_sc_arr: *const *mut c_void,
        d_v_qs_arr: *const *mut c_void, d_v_sc_arr: *const *mut c_void,
        n_glob_layers: c_int, d_block_table: *const c_int, d_path: *const c_int,
        n_commit: c_int, base_pos: c_int, max_ctx: c_int,
    ) -> c_int;
    pub fn glimmer_rt_swa_attn_q8(
        stream: *mut c_void, q: *const c_float, k: *const c_float, v: *const c_float,
        k_qs: *mut c_void, k_sc: *mut c_void, v_qs: *mut c_void, v_sc: *mut c_void,
        part_o: *mut c_float, part_m: *mut c_float, part_l: *mut c_float, o: *mut c_float,
        start_pos: c_int, d_pos: *const c_int, seq_len: c_int, swa_ring: c_int, window: c_int,
    ) -> c_int;
    pub fn glimmer_rt_swa_decode_batched_q8(
        stream: *mut c_void, q: *const c_float, k: *const c_float, v: *const c_float,
        k_qs_pool: *mut c_void, k_sc_pool: *mut c_void, v_qs_pool: *mut c_void, v_sc_pool: *mut c_void,
        part_o: *mut c_float, part_m: *mut c_float, part_l: *mut c_float, o: *mut c_float,
        d_slots: *const c_int, d_positions: *const c_int, batch: c_int, swa_ring: c_int, window: c_int,
    ) -> c_int;
    pub fn glimmer_rt_kv_park_pages_layer(
        stream: *mut c_void,
        d_kqs: *const c_void, d_ksc: *const c_void, d_vqs: *const c_void, d_vsc: *const c_void,
        h_pinned_dst: *mut c_void, h_pages: *const c_int, n_pages: c_int, max_ctx: c_int,
    ) -> c_int;
    pub fn glimmer_rt_kv_restore_pages_layer(
        stream: *mut c_void,
        d_kqs: *mut c_void, d_ksc: *mut c_void, d_vqs: *mut c_void, d_vsc: *mut c_void,
        h_pinned_src: *const c_void, h_pages: *const c_int, n_pages: c_int, max_ctx: c_int,
    ) -> c_int;

    // Phase 3 DFlash 2 drafter & M<=16 verification ops
    pub fn glimmer_rt_repack_kquant(
        stream: *mut c_void, src: *const c_void, dst: *mut c_void, n: c_int, nb: c_int, qtype: c_int,
    ) -> c_int;
    pub fn glimmer_rt_repack_q6k_permuted(
        stream: *mut c_void, src: *const c_void, dst: *mut c_void, d_perm_to_vocab: *const u32, n: c_int, nb: c_int,
    ) -> c_int;
    pub fn glimmer_rt_q6k_gemm_m16_sub(
        stream: *mut c_void, x: *const c_float, w_q6k: *const c_void, y: *mut c_float,
        ws_x16: *mut c_void, m: c_int, k: c_int, n_out: c_int, n_stride: c_int,
    ) -> c_int;
    pub fn glimmer_rt_dflash_compact_taps(
        stream: *mut c_void, taps: *mut c_float, d_path: *const c_int, n_commit: c_int, tap_dim: c_int,
    ) -> c_int;
    pub fn glimmer_rt_q2k_linear(
        stream: *mut c_void, cublas: *mut c_void, x: *const c_float, w: *const c_void, y: *mut c_float,
        ws_w16: *mut c_void, ws_w16_bytes: usize, ws_x16: *mut c_void, m: c_int, k: c_int, n: c_int,
    ) -> c_int;
    pub fn glimmer_rt_q3k_linear(
        stream: *mut c_void, cublas: *mut c_void, x: *const c_float, w: *const c_void, y: *mut c_float,
        ws_w16: *mut c_void, ws_w16_bytes: usize, ws_x16: *mut c_void, m: c_int, k: c_int, n: c_int,
    ) -> c_int;
    pub fn glimmer_rt_q4k_linear(
        stream: *mut c_void, cublas: *mut c_void, x: *const c_float, w: *const c_void, y: *mut c_float,
        ws_w16: *mut c_void, ws_w16_bytes: usize, ws_x16: *mut c_void, m: c_int, k: c_int, n: c_int,
    ) -> c_int;
    pub fn glimmer_rt_q6k_gemm_m16(
        stream: *mut c_void, x: *const c_float, w_q6k: *const c_void, y: *mut c_float,
        ws_x16: *mut c_void, m: c_int, k: c_int, n: c_int,
    ) -> c_int;
    pub fn glimmer_rt_batch_softcap_argmax(
        stream: *mut c_void, logits: *mut c_float, m: c_int, vocab_size: c_int,
        scale: c_float, softcap: c_float, apply_softcap: c_int, order: VocabOrder, d_argmax_out: *mut u32,
        ws_tmp: *mut c_void,
    ) -> c_int;
    pub fn glimmer_rt_batch_top16(
        stream: *mut c_void, logits: *const c_float, m: c_int, vocab_size: c_int,
        d_top_ids: *mut u32, d_top_vals: *mut c_float, ws_tmp: *mut c_void,
    ) -> c_int;
    pub fn glimmer_rt_batch_top64(
        stream: *mut c_void, logits: *const c_float, m: c_int, vocab_size: c_int, order: VocabOrder,
        d_top_ids: *mut u32, d_top_vals: *mut c_float, ws_tmp: *mut c_void,
    ) -> c_int;
    pub fn glimmer_rt_batch_softcap_top64(
        stream: *mut c_void, logits: *mut c_float, m: c_int, vocab_size: c_int,
        scale: c_float, softcap: c_float, order: VocabOrder,
        d_top_ids: *mut u32, d_top_vals: *mut c_float, ws_tmp: *mut c_void,
    ) -> c_int;
    pub fn glimmer_rt_dflash_conv(
        stream: *mut c_void, x: *const c_float, dyn_w: *const c_float, base: *const c_float,
        out: *mut c_float, b: c_int, e: c_int, g: c_int, side: c_int,
    ) -> c_int;
    pub fn glimmer_rt_dflash_conv_batched(
        stream: *mut c_void, x: *const c_float, dyn_w: *const c_float, base: *const c_float,
        out: *mut c_float, b_total: c_int, seq_len: c_int, e: c_int, g: c_int, side: c_int,
    ) -> c_int;
    pub fn glimmer_rt_dflash_qk_norm_rope_neox(
        stream: *mut c_void, q: *mut c_float, k: *mut c_float, q_w: *const c_float, k_w: *const c_float,
        n_q: c_int, n_kv: c_int, start_pos: c_int, d_pos: *const c_int, seq_len: c_int, rope_base: c_float, eps: c_float,
    ) -> c_int;
    pub fn glimmer_rt_dflash_qk_norm_rope_neox_batched(
        stream: *mut c_void, q: *mut c_float, k: *mut c_float, q_w: *const c_float, k_w: *const c_float,
        n_q: c_int, n_kv: c_int, d_positions: *const c_int, total_rows: c_int, rope_base: c_float, eps: c_float,
    ) -> c_int;
    pub fn glimmer_rt_dflash_ring_append(
        stream: *mut c_void, k: *const c_float, v: *const c_float,
        k_ring: *mut c_void, v_ring: *mut c_void, start_pos: c_int, d_pos: *const c_int,
        seq_len: c_int, ring_size: c_int,
    ) -> c_int;
    pub fn glimmer_rt_dflash_ring_append_batched(
        stream: *mut c_void, k: *const c_float, v: *const c_float,
        k_ring_pool: *mut c_void, v_ring_pool: *mut c_void, slot_stride_halfs: usize,
        d_df_slots: *const c_int, d_positions: *const c_int, total_rows: c_int, ring_size: c_int,
    ) -> c_int;
    pub fn glimmer_rt_dflash_attn_noncausal(
        stream: *mut c_void, q: *const c_float, k_blk: *const c_float, v_blk: *const c_float,
        k_ring: *const c_void, v_ring: *const c_void,
        part_o: *mut c_float, part_m: *mut c_float, part_l: *mut c_float, o: *mut c_float,
        base_pos: c_int, d_pos: *const c_int, d_min_pos: *const c_int,
        b: c_int, ring_size: c_int, window: c_int,
    ) -> c_int;
    pub fn glimmer_rt_dflash_attn_noncausal_batched(
        stream: *mut c_void, q: *const c_float, k_blk: *const c_float, v_blk: *const c_float,
        k_ring_pool: *const c_void, v_ring_pool: *const c_void, slot_stride_halfs: usize,
        part_o: *mut c_float, part_m: *mut c_float, part_l: *mut c_float, o: *mut c_float,
        d_seq_df_slots: *const c_int, d_seq_base_pos: *const c_int, d_seq_min_pos: *const c_int,
        n_seqs: c_int, seq_len: c_int, ring_size: c_int, window: c_int,
    ) -> c_int;
    pub fn glimmer_rt_dflash_copy_tap(
        stream: *mut c_void, src: *const c_float, dst_concat: *mut c_float,
        m: c_int, e: c_int, n_taps: c_int, tap_idx: c_int,
    ) -> c_int;
    pub fn glimmer_rt_add_f32(
        stream: *mut c_void, a: *const c_float, b: *const c_float, out: *mut c_float, n: usize,
    ) -> c_int;

    // Phase 5 Vision & Video ViT sm_89 ops
    pub fn glimmer_rt_vit_layernorm(
        stream: *mut c_void, x: *const c_float, w: *const c_float, b: *const c_float,
        out: *mut c_float, rows: c_int, dim: c_int, eps: c_float,
    ) -> c_int;
    pub fn glimmer_rt_vit_add_bias(
        stream: *mut c_void, y: *mut c_float, bias: *const c_float, rows: c_int, dim: c_int,
    ) -> c_int;
    pub fn glimmer_rt_vit_gelu_erf(stream: *mut c_void, x: *mut c_float, n: usize) -> c_int;
    pub fn glimmer_rt_vit_add_bias_gelu_erf(
        stream: *mut c_void, y: *mut c_float, bias: *const c_float, rows: c_int, dim: c_int,
    ) -> c_int;
    pub fn glimmer_rt_vit_add_bias_residual(
        stream: *mut c_void, res: *mut c_float, y: *const c_float, bias: *const c_float, rows: c_int, dim: c_int,
    ) -> c_int;
    pub fn glimmer_rt_f16_linear_precast_beta(
        stream: *mut c_void, cublas_handle: *mut c_void,
        w_f16: *const c_void, y: *mut c_float, ws_x16: *const c_void,
        m: c_int, k: c_int, n: c_int, beta: c_float,
    ) -> c_int;
    pub fn glimmer_rt_vit_rope_2d(
        stream: *mut c_void, q: *mut c_float, k: *mut c_float,
        pos_w: *const i32, pos_h: *const i32, n_tok: c_int, rope_base: c_float,
    ) -> c_int;
    pub fn glimmer_rt_vit_attn(
        stream: *mut c_void, q: *const c_float, k: *const c_float, v: *const c_float, o: *mut c_float,
        kv16_scratch: *mut c_void,
        win_start: *const i32, win_end: *const i32, n_tok: c_int, is_global: c_int,
    ) -> c_int;
    pub fn glimmer_rt_vit_gather_rows(
        stream: *mut c_void, src: *const c_float, perm: *const i32, dst: *mut c_float,
        n_rows: c_int, dim: c_int,
    ) -> c_int;
    pub fn glimmer_rt_vit_avgpool_2x2(
        stream: *mut c_void, src: *const c_float, dst: *mut c_float,
        grid_w: c_int, grid_h: c_int, c: c_int,
    ) -> c_int;
    pub fn glimmer_rt_vit_pixel_shuffle(
        stream: *mut c_void, src: *const c_float, ds_perm: *const i32, dst: *mut c_float,
        n_out: c_int, c: c_int,
    ) -> c_int;
    pub fn glimmer_rt_f16_linear_beta(
        stream: *mut c_void, cublas_handle: *mut c_void,
        x: *const c_float, w_f16: *const c_void, y: *mut c_float, ws_x16: *mut c_void,
        m: c_int, k: c_int, n: c_int, beta: c_float,
    ) -> c_int;
    pub fn glimmer_rt_vit_resize_patchify_rgb8(
        stream: *mut c_void, rgb: *const u8, out: *mut c_float,
        src_w: c_int, src_h: c_int, dst_w: c_int, dst_h: c_int, patch: c_int,
        m0: c_float, m1: c_float, m2: c_float, s0: c_float, s1: c_float, s2: c_float,
    ) -> c_int;
}
