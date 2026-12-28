use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let cuda_home = env::var("CUDA_HOME").unwrap_or_else(|_| "/usr/local/cuda".to_string());
    let nvcc = format!("{cuda_home}/bin/nvcc");

    let kernels = [
        "kernels/bandwidth.cu",
        "kernels/w4a16_gemm.cu",
        "kernels/fused_ops.cu",
        "kernels/flash_decode_q4.cu",
        "kernels/exl3_sm89.cu",
        "kernels/runtime_ops.cu",
        "kernels/runtime_linear.cu",
        "kernels/runtime_attn.cu",
        "kernels/runtime_dflash.cu",
        "kernels/runtime_vision.cu",
    ];

    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-changed=kernels/common.cuh");
    let mut objs = Vec::new();
    for src in &kernels {
        println!("cargo:rerun-if-changed={src}");
        let stem = PathBuf::from(src)
            .file_stem()
            .unwrap()
            .to_string_lossy()
            .into_owned();
        let obj = out_dir.join(format!("{stem}.o"));

        let status = Command::new(&nvcc)
            .args([
                "-c",
                src,
                "-o",
                obj.to_str().unwrap(),
                "-std=c++17",
                "-O3",
                "--use_fast_math",
                "-gencode=arch=compute_89,code=sm_89",
                "-Xcompiler",
                "-fPIC",
                "-Ikernels",
            ])
            .status()
            .expect("failed to invoke nvcc");
        assert!(status.success(), "nvcc failed compiling {src}");
        objs.push(obj);
    }

    let lib_path = out_dir.join("libglimmer_kernels.a");
    let mut ar = Command::new("ar");
    ar.arg("crs").arg(&lib_path);
    for obj in &objs {
        ar.arg(obj);
    }
    let status = ar.status().expect("failed to invoke ar");
    assert!(status.success(), "ar failed creating libglimmer_kernels.a");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-search=native={cuda_home}/lib64");
    println!("cargo:rustc-link-lib=static=glimmer_kernels");
    println!("cargo:rustc-link-lib=cudart");
    println!("cargo:rustc-link-lib=cublas");
    println!("cargo:rustc-link-lib=stdc++");
}
