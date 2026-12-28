mod kernel_checks;

use anyhow::{ensure, Result};
use clap::Parser;
use glimmer_core::config::Glimmer15Config;
use glimmer_core::exl3::{inspect_exl3_dir, Exl3Inventory, Exl3Record};
use glimmer_core::roofline::Rtx4090Spec;
use glimmer_cuda::{
    bench_bandwidth, bench_exl3_record, bench_flash_decode_q4, bench_fused_ops, bench_w4a16,
    device_info, BandwidthResult, DeviceInfo, Exl3Mode, Exl3Result, FlashDecodeResult,
    FusedOpsResult, GemmResult, KvLayoutMode, W4A16Mode,
};
use serde::Serialize;
use std::collections::BTreeMap;
use std::path::PathBuf;

#[derive(Parser, Debug)]
#[command(
    name = "glimmer-bench",
    about = "Phase 0.5 sm_89 cold-DRAM, real EXL3 mul1, INT8/FP16-acc prefill & planar FlashDecode benchmark suite"
)]
struct Args {
    /// Path to cached Muse-Glimmer-1.5 *.exl3 directory to inspect & benchmark real EXL3 mul1 tensors.
    #[arg(long)]
    exl3_dir: Option<PathBuf>,

    /// Write full structured JSON report to this path.
    #[arg(long)]
    json: Option<PathBuf>,

    /// Compare single kernels with the CPU on difficult inputs instead of measuring speed.
    #[arg(long)]
    check_kernels: bool,
}

#[derive(Serialize)]
struct GemmEntry {
    label: String,
    mode: String,
    result: GemmResult,
}

#[derive(Serialize)]
struct Exl3Entry {
    sample_name: String,
    count_in_model: usize,
    mode: String,
    result: Exl3Result,
}

#[derive(Serialize)]
struct FlashEntry {
    layout: String,
    result: FlashDecodeResult,
}

#[derive(Serialize)]
struct FullReport {
    device: DeviceInfo,
    exl3: Option<Exl3Inventory>,
    bandwidth: BandwidthResult,
    gemm: Vec<GemmEntry>,
    exl3_bench: Vec<Exl3Entry>,
    fused_ops: Vec<FusedOpsResult>,
    flash_decode: Vec<FlashEntry>,
    projected_w4a16_fused_decode_tok_s: f64,
    projected_w4a16_fused_verify16_ms: f64,
    projected_exl3_decode_tok_s: Option<f64>,
    projected_exl3_verify16_ms: Option<f64>,
    projected_exl3_prefill_f16_tok_s: Option<f64>,
    projected_exl3_prefill_int8_tok_s: Option<f64>,
}

fn check_parity(name: &str, max_abs: f64, rel_l2: f64, tol: f64) -> Result<()> {
    ensure!(
        rel_l2 <= tol,
        "PARITY FAILURE in {name}: rel_l2={rel_l2:.3e} (max_abs={max_abs:.3e}) > tol {tol:.3e}"
    );
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    if args.check_kernels {
        return kernel_checks::run();
    }
    let cfg = Glimmer15Config::DEFAULT;
    let hw = Rtx4090Spec::DEFAULT;

    let dev = device_info(0)?;
    println!("=================================================================================");
    println!(
        "Device: {} (sm_{}{}, {} SMs, {:.1} MiB L2, {:.0} MiB VRAM)",
        dev.name, dev.sm_major, dev.sm_minor, dev.sm_count, dev.l2_mib, dev.total_vram_mib
    );
    println!(
        "Model:  Muse Glimmer 1.5 ({}L = {} SWA + {} NoPE, d={}, ff={}, linear={:.2} GFLOPs/tok)",
        cfg.n_layers,
        cfg.n_swa_layers,
        cfg.n_global_layers,
        cfg.d_model,
        cfg.d_ff,
        cfg.linear_flops_per_token() as f64 / 1e9
    );
    println!("Note:   M<=16 timings use 100 MiB L2 cache flush (>72 MiB AD102 L2) for TRUE cold-DRAM!");
    println!("=================================================================================\n");

    let exl3 = if let Some(ref dir) = args.exl3_dir {
        let inv = inspect_exl3_dir(dir)?;
        let gib = inv.total_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        println!(
            "[EXL3 Inventory] {} records, {:.2} GiB ({:.2} GB decimal) | Theoretical 1008 GB/s decode ceiling: {:.1} tok/s",
            inv.records.len(),
            gib,
            inv.total_bytes as f64 / 1e9,
            hw.theoretical_decode_tok_s(inv.total_bytes)
        );
        for (shape, cnt) in &inv.shape_bitrate_counts {
            println!("  {cnt:3}x  {shape}");
        }
        println!();
        Some(inv)
    } else {
        None
    };

    // 1. Bandwidth & PCIe 4.0 x16 DMA
    let bw = bench_bandwidth()?;
    println!("[1. GDDR6X & PCIe 4.0 x16 DMA]");
    println!(
        "  GDDR6X copy (256 MiB):  {:6.1} GB/s  ({:.1}% of 1008 GB/s theoretical)",
        bw.gddr_copy_gb_s,
        bw.gddr_copy_gb_s / hw.mem_bw_gb_s * 100.0
    );
    println!(
        "  PCIe H2D (512 MiB):     {:6.2} GB/s  -> 1M KV (3.66 GiB) restore: {:5.1} ms",
        bw.pcie_h2d_gb_s, bw.kv_1m_restore_ms
    );
    println!(
        "  PCIe D2H (512 MiB):     {:6.2} GB/s  -> 1M KV (3.66 GiB) park:    {:5.1} ms\n",
        bw.pcie_d2h_gb_s, bw.kv_1m_park_ms
    );

    // 2. Cold-DRAM W4A16 (group-128) Linear Kernels — Fused vs Unfused + FP16-acc & INT8 Prefill
    println!("[2. W4A16 sm_89 Linear Kernels (Cold-DRAM L2-Flushed for M<=16)]");
    println!(
        "  {:26} {:18} {:>9} {:>9} {:>9} {:>9} {:>10}",
        "Shape (M, N, K)", "Mode", "Med (us)", "p95 (us)", "Eff GB/s", "TFLOPS", "rel_l2"
    );

    let mut gemm_entries = Vec::new();
    // Fused layer layout (4 linear calls per layer instead of 8!):
    //   1. qkv_gate:    (4096 + 4096 + 256 + 256) = 8704 x 6656
    //   2. attn_output: 6656 x 4096
    //   3. ffn_gate_up: (19968 + 19968) = 39936 x 6656
    //   4. ffn_down:    6656 x 19968
    let fused_layer_shapes = [
        ("ffn_gate_up", 39936, 6656),
        ("ffn_down", 6656, 19968),
        ("qkv_gate", 8704, 6656),
        ("attn_output", 6656, 4096),
    ];

    let mut w4_decode_us = 0.0;
    for &(name, n, k) in &fused_layer_shapes {
        let r = bench_w4a16(1, n, k, W4A16Mode::FusedSm89)?;
        check_parity(&format!("w4_m1_{name}"), r.max_abs_err, r.rel_l2_err, 5e-3)?;
        w4_decode_us += r.median_us;
        println!(
            "  {:26} {:18} {:9.1} {:9.1} {:9.1} {:9.2} {:10.2e}",
            format!("{name} (1,{n},{k})"),
            "fused_gemv_cold",
            r.median_us,
            r.p95_us,
            r.eff_gb_s,
            r.eff_tflops,
            r.rel_l2_err
        );
        gemm_entries.push(GemmEntry {
            label: name.to_string(),
            mode: "fused_gemv_cold".to_string(),
            result: r,
        });
    }

    let mut w4_verify16_us = 0.0;
    for &(name, n, k) in &fused_layer_shapes {
        let r = bench_w4a16(16, n, k, W4A16Mode::FusedSm89)?;
        check_parity(&format!("w4_m16_{name}"), r.max_abs_err, r.rel_l2_err, 5e-3)?;
        w4_verify16_us += r.median_us;
        println!(
            "  {:26} {:18} {:9.1} {:9.1} {:9.1} {:9.2} {:10.2e}",
            format!("{name} (16,{n},{k})"),
            "fused_m16_splitk",
            r.median_us,
            r.p95_us,
            r.eff_gb_s,
            r.eff_tflops,
            r.rel_l2_err
        );
        gemm_entries.push(GemmEntry {
            label: name.to_string(),
            mode: "fused_m16_splitk".to_string(),
            result: r,
        });
    }

    // Prefill M=512 across all 5 modes on fused layer shapes
    let mut prefill_us = [0.0f64; 5];
    let prefill_modes = [
        ("fused_mma_f32", W4A16Mode::FusedSm89, 1e-2),
        ("fused_mma_f16", W4A16Mode::FusedSm89Fp16Acc, 3e-2),
        ("2pass_cublas_f32", W4A16Mode::TwoPassCublasFp32Acc, 1e-2),
        ("2pass_cublas_f16", W4A16Mode::TwoPassCublasFp16Acc, 3e-2),
        ("2pass_cublas_i8", W4A16Mode::TwoPassCublasInt8, 4e-2),
    ];
    for &(name, n, k) in &fused_layer_shapes {
        for (idx, &(mode_label, mode, tol)) in prefill_modes.iter().enumerate() {
            let r = bench_w4a16(512, n, k, mode)?;
            check_parity(&format!("{mode_label}_{name}"), r.max_abs_err, r.rel_l2_err, tol)?;
            prefill_us[idx] += r.median_us;
            println!(
                "  {:26} {:18} {:9.1} {:9.1} {:9.1} {:9.2} {:10.2e}",
                format!("{name} (512,{n},{k})"),
                mode_label,
                r.median_us,
                r.p95_us,
                r.eff_gb_s,
                r.eff_tflops,
                r.rel_l2_err
            );
            gemm_entries.push(GemmEntry {
                label: name.to_string(),
                mode: mode_label.to_string(),
                result: r,
            });
        }
    }

    let w4_decode_ms = w4_decode_us * (cfg.n_layers as f64) / 1000.0;
    let w4_decode_tok_s = 1000.0 / w4_decode_ms;
    let w4_verify16_ms = w4_verify16_us * (cfg.n_layers as f64) / 1000.0;
    println!("\n  -> 52L Fused W4A16 (4.125 bpw) Cold-DRAM Summary:");
    println!(
        "     Plain decode (M=1):      {:6.2} ms/step => {:6.1} tok/s  (true cold-DRAM!)",
        w4_decode_ms, w4_decode_tok_s
    );
    println!(
        "     DFlash2 verify (M=16):   {:6.2} ms/step ({:.2}x M=1 cost for 16 tokens)",
        w4_verify16_ms,
        w4_verify16_ms / w4_decode_ms
    );
    for (idx, &(mode_label, _, _)) in prefill_modes.iter().enumerate() {
        let tok_s = 512.0 / (prefill_us[idx] * (cfg.n_layers as f64) * 1e-6);
        println!("     Prefill M=512 ({:16}): {:6.0} tok/s", mode_label, tok_s);
    }
    println!();

    // 3. Real EXL3 mul1 sm_89 Kernels on actual cached dense.exl3 records!
    let mut exl3_entries = Vec::new();
    let mut proj_exl3_decode_tok_s = None;
    let mut proj_exl3_verify16_ms = None;
    let mut proj_exl3_prefill_f16_tok_s = None;
    let mut proj_exl3_prefill_int8_tok_s = None;

    if let (Some(ref dir), Some(ref inv)) = (&args.exl3_dir, &exl3) {
        let blob_path = dir.join("dense.exl3");
        // Group all 372 records by (K, N, k2) so we benchmark every single unique shape x bitrate!
        let mut buckets: BTreeMap<(u32, u32, u16), (Exl3Record, usize)> = BTreeMap::new();
        for rec in &inv.records {
            buckets
                .entry((rec.k, rec.n, rec.k2))
                .and_modify(|e| e.1 += 1)
                .or_insert_with(|| (rec.clone(), 1));
        }

        println!(
            "[3. Real EXL3 mul1 sm_89 Kernels — All {} Unique (K, N, bpw) Buckets Across 372 Cached Tensors]",
            buckets.len()
        );
        println!(
            "  {:28} {:>4} {:15} {:>9} {:>9} {:>9} {:>8} {:>10}",
            "Bucket (K x N @ bpw)", "Cnt", "Mode", "Med (us)", "p95 (us)", "Eff GB/s", "TFLOPS", "CPU rel_l2"
        );

        let mut total_m1_us = 0.0;
        let mut total_m16_us = 0.0;
        let mut total_m512_f16_us = 0.0;
        let mut total_m512_i8_us = 0.0;

        for (&(k, n, k2), (rec, cnt)) in &buckets {
            let bucket_lbl = format!("{k}x{n} @{:.1}b", f64::from(k2) * 0.5);
            for (mode_lbl, m, mode, tol, acc_sum) in [
                ("exl3_v2_m1", 1, Exl3Mode::FusedFp32Acc, 5e-3, &mut total_m1_us),
                ("exl3_v2_m16", 16, Exl3Mode::FusedFp32Acc, 5e-3, &mut total_m16_us),
                ("exl3_v2_m512_f16", 512, Exl3Mode::FusedFp16Acc, 3e-2, &mut total_m512_f16_us),
                ("exl3_2p_m512_i8", 512, Exl3Mode::TwoPassCublasInt8, 4e-2, &mut total_m512_i8_us),
            ] {
                let r = bench_exl3_record(&blob_path, rec.offset, rec.bytes, m, mode)?;
                check_parity(
                    &format!("{mode_lbl}_{bucket_lbl}"),
                    r.max_abs_err,
                    r.rel_l2_err,
                    tol,
                )?;
                *acc_sum += r.median_us * (*cnt as f64);
                println!(
                    "  {:28} {:4} {:15} {:9.1} {:9.1} {:9.1} {:8.2} {:10.2e}",
                    bucket_lbl,
                    cnt,
                    mode_lbl,
                    r.median_us,
                    r.p95_us,
                    r.eff_gb_s,
                    r.eff_tflops,
                    r.rel_l2_err
                );
                exl3_entries.push(Exl3Entry {
                    sample_name: rec.name.clone(),
                    count_in_model: *cnt,
                    mode: mode_lbl.to_string(),
                    result: r,
                });
            }
        }

        let exl3_m1_ms = total_m1_us / 1000.0;
        let exl3_m1_tok_s = 1000.0 / exl3_m1_ms;
        let exl3_m16_ms = total_m16_us / 1000.0;
        let exl3_m512_f16_tok_s = 512.0 / (total_m512_f16_us * 1e-6);
        let exl3_m512_i8_tok_s = 512.0 / (total_m512_i8_us * 1e-6);
        proj_exl3_decode_tok_s = Some(exl3_m1_tok_s);
        proj_exl3_verify16_ms = Some(exl3_m16_ms);
        proj_exl3_prefill_f16_tok_s = Some(exl3_m512_f16_tok_s);
        proj_exl3_prefill_int8_tok_s = Some(exl3_m512_i8_tok_s);

        println!("\n  -> Full-Model (All 372 Real EXL3 Tensors, 12.76 GiB) Cold-DRAM v2 Summary:");
        println!(
            "     Plain decode (M=1):         {:6.2} ms/step => {:6.1} tok/s",
            exl3_m1_ms, exl3_m1_tok_s
        );
        println!(
            "     DFlash2 verify (M=16):      {:6.2} ms/step ({:.2}x M=1 cost for 16 tokens)",
            exl3_m16_ms,
            exl3_m16_ms / exl3_m1_ms
        );
        println!(
            "     Prefill M=512 (fused f16):  {:6.0} tok/s | (2pass INT8 cuBLAS): {:6.0} tok/s\n",
            exl3_m512_f16_tok_s, exl3_m512_i8_tok_s
        );
    }

    // 4. Fused Ops + CUDA Graph Launch Overhead
    println!("[4. 52-Layer Non-Matmul Ops (Residual+RMSNorm x2 + SwiGLU) & CUDA Graphs]");
    let mut fused_results = Vec::new();
    for batch in [1, 16] {
        let r = bench_fused_ops(batch)?;
        ensure!(
            r.max_abs_err <= 2e-3,
            "fused_ops parity failed for B={batch}: max_abs={}",
            r.max_abs_err
        );
        println!(
            "  B={:2}: unfused_eager={:7.1} us | fused_eager={:7.1} us ({:.2}x) | fused_cuda_graph={:7.1} us ({:.2}x) | err={:.2e}",
            batch,
            r.unfused_eager_us,
            r.fused_eager_us,
            r.unfused_eager_us / r.fused_eager_us,
            r.fused_graph_us,
            r.unfused_eager_us / r.fused_graph_us,
            r.max_abs_err
        );
        fused_results.push(r);
    }
    println!();

    // 5. Split-K 4-bit Global NoPE FlashDecoding: v0 (18B Q4_0) vs v1 (Planar scalar) vs v2 (Planar GQA-16 TC!)
    println!("[5. 1M Global NoPE FlashDecoding (GQA 32:2, D=128, 13L): v0 vs v1 (Planar) vs v2 (GQA-16 Tensor Core!)]");
    println!(
        "  {:>9} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10} {:>9} {:>9}",
        "Ctx Len", "v0 (ms)", "v1 (ms)", "v1 GB/s", "v2 (ms)", "v2 GB/s", "v2 rel_l2", "vs v0", "vs v1"
    );
    let mut flash_results = Vec::new();
    for ctx_len in [16_384, 131_072, 524_288, 1_048_576] {
        let r0 = bench_flash_decode_q4(ctx_len, KvLayoutMode::LegacyQ4_0)?;
        check_parity(&format!("flash_v0_{ctx_len}"), r0.max_abs_err, r0.rel_l2_err, 5e-3)?;
        let r1 = bench_flash_decode_q4(ctx_len, KvLayoutMode::PlanarUint4)?;
        check_parity(&format!("flash_v1_{ctx_len}"), r1.max_abs_err, r1.rel_l2_err, 5e-3)?;
        let r2 = bench_flash_decode_q4(ctx_len, KvLayoutMode::PlanarUint4TensorCoreV2)?;
        check_parity(&format!("flash_v2_{ctx_len}"), r2.max_abs_err, r2.rel_l2_err, 5e-3)?;
        println!(
            "  {:9} {:10.2} {:10.2} {:10.1} {:10.2} {:10.1} {:10.2e} {:8.2}x {:8.2}x",
            ctx_len,
            r0.all_13_layers_ms,
            r1.all_13_layers_ms,
            r1.eff_gb_s,
            r2.all_13_layers_ms,
            r2.eff_gb_s,
            r2.rel_l2_err,
            r0.all_13_layers_ms / r2.all_13_layers_ms,
            r1.all_13_layers_ms / r2.all_13_layers_ms
        );
        flash_results.push(FlashEntry { layout: "v0_legacy_q4_0".to_string(), result: r0 });
        flash_results.push(FlashEntry { layout: "v1_planar_uint4".to_string(), result: r1 });
        flash_results.push(FlashEntry { layout: "v2_planar_tc_gqa16".to_string(), result: r2 });
    }

    if let Some(ref json_path) = args.json {
        let report = FullReport {
            device: dev,
            exl3,
            bandwidth: bw,
            gemm: gemm_entries,
            exl3_bench: exl3_entries,
            fused_ops: fused_results,
            flash_decode: flash_results,
            projected_w4a16_fused_decode_tok_s: w4_decode_tok_s,
            projected_w4a16_fused_verify16_ms: w4_verify16_ms,
            projected_exl3_decode_tok_s: proj_exl3_decode_tok_s,
            projected_exl3_verify16_ms: proj_exl3_verify16_ms,
            projected_exl3_prefill_f16_tok_s: proj_exl3_prefill_f16_tok_s,
            projected_exl3_prefill_int8_tok_s: proj_exl3_prefill_int8_tok_s,
        };
        std::fs::write(json_path, serde_json::to_string_pretty(&report)?)?;
        println!("\nWrote structured JSON report to {}", json_path.display());
    }

    Ok(())
}
