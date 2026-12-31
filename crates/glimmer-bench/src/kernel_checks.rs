//! Checks of single kernels against the CPU, on inputs a normal run of the model rarely produces.
//! They need the card but no model: `glimmer-bench --check-kernels`.

use anyhow::{bail, ensure, Context, Result};
use glimmer_cuda::runtime::{
    rt_abl_gate_dot, rt_add_f32, rt_batch_softcap_argmax, rt_batch_softcap_top64, rt_batch_top16, rt_batch_top64,
    rt_exl3_linear_epilogue, rt_f16_linear_rows, rt_logit_softcap_argmax, rt_postnorm_abl_res_add, rt_rmsnorm, rt_sigmoid_mul, rt_swiglu,
    rt_vit_add_bias_residual_off, rt_vit_attn, rt_vit_avgpool_2x2, rt_vit_gather_rows, rt_vit_layernorm, rt_vit_pixel_shuffle,
    rt_vit_resize_patchify_rgb8, rt_vit_rope_2d, CublasHandle, CudaStream, GpuBuf, VocabOrder,
};

const VOCAB: usize = 202_048;
const SPECIAL: usize = 200_000;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() >> 11) as usize % n
    }
}

pub fn run() -> Result<()> {
    let stream = CudaStream::new()?;
    ranking(&stream)?;
    let lists = glimmer_runtime::check_cutoffs(&stream)?;
    println!("PASS sampler: {lists} score lists whose top-p cutoff hangs on very little");
    drafter_top16(&stream)?;
    in_place(&stream)?;
    exl3_in_place(&stream)?;
    exl3_long(&stream)?;
    fp16_rows(&stream)?;
    abl(&stream)?;
    vision_rope(&stream)?;
    vision_layers(&stream)?;
    failed_launch(&stream)
}

fn read_f32(buf: &GpuBuf, n: usize, stream: &CudaStream) -> Result<Vec<f32>> {
    Ok(read_u32(buf, n, stream)?.into_iter().map(f32::from_bits).collect())
}

/// `n` numbers from -4 to 4.
fn numbers(rng: &mut Rng, n: usize) -> Vec<f32> {
    (0..n).map(|_| rng.below(1 << 20) as f32 / (1 << 17) as f32 - 4.0).collect()
}

fn read_u32(buf: &GpuBuf, n: usize, stream: &CudaStream) -> Result<Vec<u32>> {
    let mut raw = vec![0u8; n * 4];
    buf.copy_to_host(&mut raw, stream)?;
    stream.sync()?;
    Ok(raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
}

/// Score lists by token, each with ties in a place where the wrong order would show.
fn score_rows(rng: &mut Rng) -> Vec<(&'static str, Vec<f32>)> {
    let noise = |rng: &mut Rng, steps: usize| -> Vec<f32> {
        (0..VOCAB).map(|_| rng.below(steps) as f32 * 0.125 - 40.0).collect()
    };
    let mut rows = vec![("all equal", vec![1.5f32; VOCAB]), ("few distinct scores", noise(rng, 6))];
    // The first token after the shortlist's ordinary ones, against the end of the text.
    let mut row = noise(rng, 100);
    (row[2048], row[200_001]) = (9.0, 9.0);
    rows.push(("rank 1: token 2048 and a special token", row));
    let mut row = noise(rng, 100);
    (row[VOCAB - 1], row[SPECIAL], row[SPECIAL - 1], row[2047]) = (9.0, 9.0, 9.0, 9.0);
    rows.push(("rank 1: both ends of each part", row));
    // 60 clear winners, then ten equal scores for the last four places.
    let mut row = noise(rng, 100);
    for i in 0..60 {
        row[rng.below(VOCAB)] = 20.0 + i as f32;
    }
    for id in [2_048, 2_049, 3_000, 90_000, 150_000, 199_999, 200_001, 200_008, 201_000, 202_047] {
        row[id] = 15.0;
    }
    rows.push(("rank 64: ordinary and special tokens", row));
    let mut row = noise(rng, 100);
    for i in 0..200 {
        let id = rng.below(VOCAB);
        row[id] = f32::from_bits(9.0f32.to_bits() + (i % 3)); // neighbours in the last bit
    }
    rows.push(("near ties", row));
    // More winners in one lane of the scan than it can hold at once.
    let mut row = noise(rng, 100);
    for i in 0..40 {
        row[5 + i * 256] = 12.0;
    }
    rows.push(("one lane", row));
    // Zeros of both signs are equal numbers. More of them than fit, with either sign first.
    for flip in [0, 1] {
        let mut row = noise(rng, 100);
        for i in 0..100 {
            row[7 + i * 1999] = if i % 2 == flip { 0.0 } else { -0.0 };
        }
        rows.push(("signed zeros", row));
    }
    while rows.len() < 16 {
        let steps = [30, 400, 100_000][rows.len() % 3];
        rows.push(("random", noise(rng, steps)));
    }
    rows
}

fn ranking(stream: &CudaStream) -> Result<()> {
    let shortlist = VocabOrder { hot: 2048, cold: 4096, special: SPECIAL as i32 };
    let rows = score_rows(&mut Rng(0x5EED));
    let m = rows.len();
    let (ids, vals, tmp) = (GpuBuf::alloc(m * 256)?, GpuBuf::alloc(m * 256)?, GpuBuf::alloc(m * 16 * 64 * 8)?);
    let best = GpuBuf::alloc(m * 4)?;
    let v = VOCAB as i32;
    for (layout, order) in [("plain", VocabOrder::plain(VOCAB)), ("shortlist", shortlist)] {
        let mut seen = vec![false; VOCAB];
        (0..VOCAB as u32).for_each(|row| seen[order.id(row) as usize] = true);
        ensure!(seen.iter().all(|&s| s), "{layout}: the order must cover every token once");
        let stored: Vec<f32> =
            rows.iter().flat_map(|(_, r)| (0..VOCAB as u32).map(|p| r[order.id(p) as usize])).collect();
        // The scale and soft cap are applied in place, so rank what the kernel itself wrote.
        for (scale, cap) in [(1.0f32, 0.0f32), (0.196_116_13, 20.0)] {
            for batch in [1, m] {
                for kernel in ["top64", "softcap+top64", "softcap+argmax", "argmax", "prefill argmax"] {
                    let logits = GpuBuf::from_f32(&stored[..batch * VOCAB], stream)?;
                    let b = batch as i32;
                    let k = if kernel.ends_with("top64") { 64 } else { 1 };
                    match kernel {
                        "top64" => rt_batch_top64(stream, &logits, b, v, order, &ids, &vals, &tmp)?,
                        "softcap+top64" => {
                            rt_batch_softcap_top64(stream, &logits, b, v, scale, cap, order, &ids, &vals, &tmp)?
                        }
                        "softcap+argmax" => rt_batch_softcap_argmax(
                            stream, &logits, b, v, scale, cap, true, order, Some(&best), Some(&tmp),
                        )?,
                        "argmax" => rt_batch_softcap_argmax(
                            stream, &logits, b, v, scale, cap, false, order, Some(&best), None,
                        )?,
                        _ if batch == 1 => rt_logit_softcap_argmax(stream, &logits, v, scale, cap, order, Some(&best))?,
                        _ => continue,
                    }
                    let mut after = vec![0.0f32; batch * VOCAB];
                    logits.copy_to_f32(&mut after, stream)?;
                    let got = read_u32(if k == 64 { &ids } else { &best }, batch * k, stream)?;
                    let scores = if k == 64 { read_f32(&vals, batch * k, stream)? } else { Vec::new() };
                    // Only these kernels apply the scale and the soft cap.
                    let capped = !matches!(kernel, "top64" | "argmax");
                    for (at, (&is, &was)) in after.iter().zip(&stored).enumerate() {
                        let (was, scale, cap) = (f64::from(was), f64::from(scale), f64::from(cap));
                        let want = if !capped { was } else if cap > 0.0 { cap * (was * scale / cap).tanh() } else { was * scale };
                        // The kernels are built with a faster and less exact tanh.
                        ensure!((f64::from(is) - want).abs() <= want.abs() * 1e-6 + cap * 3e-5 + 1e-6,
                            "{kernel}, {layout}, {batch} rows, cap {cap}: score {at} is {is} and not {want}");
                    }
                    for (i, row) in after.chunks_exact(VOCAB).enumerate() {
                        let mut want: Vec<(u32, f32)> = (0u32..).zip(row).map(|(p, &s)| (order.id(p), s)).collect();
                        let by_rank = |a: &(u32, f32), b: &(u32, f32)| {
                            b.1.partial_cmp(&a.1).expect("a score is not a number").then(a.0.cmp(&b.0))
                        };
                        want.select_nth_unstable_by(k, by_rank);
                        want.truncate(k);
                        want.sort_unstable_by(by_rank);
                        if k == 64 {
                            let same = scores[i * k..(i + 1) * k].iter().zip(&want).all(|(got, want)| *got == want.1);
                            ensure!(same, "{kernel}, {layout}, {batch} rows, cap {cap}, \"{}\": wrong scores", rows[i].0);
                        }
                        let want: Vec<u32> = want.into_iter().map(|x| x.0).collect();
                        ensure!(
                            got[i * k..(i + 1) * k] == want,
                            "{kernel}, {layout}, {batch} rows, cap {cap}, \"{}\":\n got {:?}\nwant {want:?}",
                            rows[i].0,
                            &got[i * k..(i + 1) * k]
                        );
                    }
                }
            }
        }
        println!("PASS ranking, {layout} vocabulary: {m} score lists, 5 kernels");
    }
    Ok(())
}

/// The 16 best tokens for each draft.
fn drafter_top16(stream: &CudaStream) -> Result<()> {
    let rows = score_rows(&mut Rng(0xD4AF));
    let m = rows.len();
    let logits = GpuBuf::from_f32(&rows.iter().flat_map(|r| r.1.iter().copied()).collect::<Vec<_>>(), stream)?;
    let (ids, vals, tmp) = (GpuBuf::alloc(m * 64)?, GpuBuf::alloc(m * 64)?, GpuBuf::alloc(m * 16 * 16 * 8)?);
    rt_batch_top16(stream, &logits, m as i32, VOCAB as i32, &ids, &vals, &tmp)?;
    let (ids, vals) = (read_u32(&ids, m * 16, stream)?, read_f32(&vals, m * 16, stream)?);
    for (i, (name, row)) in rows.iter().enumerate() {
        let mut want: Vec<(u32, f32)> = (0u32..).zip(row.iter().copied()).collect();
        want.sort_by(|a, b| b.1.partial_cmp(&a.1).expect("a score is not a number").then(a.0.cmp(&b.0)));
        let got: Vec<(u32, f32)> = (0..16).map(|j| (ids[i * 16 + j], vals[i * 16 + j])).collect();
        ensure!(got[..] == want[..16], "drafter top 16, \"{name}\":\n got {got:?}\nwant {:?}", &want[..16]);
    }
    println!("PASS drafter top 16: {m} score lists");
    Ok(())
}

/// The engine lets these kernels write into one of their inputs. That must give the same bits as a separate output.
fn in_place(stream: &CudaStream) -> Result<()> {
    let (rows, dim) = (17usize, 6656usize);
    let n = rows * dim + 3; // the last ones don't fill a vector of four
    let mut rng = Rng(4242);
    let (a, b, w) = (numbers(&mut rng, n), numbers(&mut rng, n), numbers(&mut rng, dim));
    let gpu = |v: &[f32]| GpuBuf::from_f32(v, stream);
    let weights = gpu(&w)?;
    type Op<'a> = &'a dyn Fn(&GpuBuf, &GpuBuf, &GpuBuf) -> Result<()>;
    let norm = |w| move |x: &GpuBuf, _: &GpuBuf, out: &GpuBuf| rt_rmsnorm(stream, x, w, out, rows as i32, dim as i32, 1e-5);
    let (plain, weighted) = (norm(None), norm(Some(&weights)));
    let ops: [(&str, usize, Op); 5] = [
        ("rmsnorm", rows * dim, &plain),
        ("rmsnorm with weights", rows * dim, &weighted),
        ("sigmoid_mul", n, &|x, y, out| rt_sigmoid_mul(stream, x, y, out, n)),
        ("swiglu", n, &|x, y, out| rt_swiglu(stream, x, y, out, n)),
        ("add", n, &|x, y, out| rt_add_f32(stream, x, y, out, n)),
    ];
    for (name, len, op) in ops {
        let (x, y, out) = (gpu(&a)?, gpu(&b)?, gpu(&vec![0.0; n])?);
        op(&x, &y, &out)?;
        let want = read_u32(&out, len, stream)?;
        op(&x, &y, &x)?;
        ensure!(read_u32(&x, len, stream)? == want, "{name}: writing into its first input changes the result");
        if !name.starts_with("rmsnorm") {
            let x = gpu(&a)?;
            op(&x, &y, &y)?;
            ensure!(read_u32(&y, len, stream)? == want, "{name}: writing into its second input changes the result");
        }
        // And against the CPU, at a few places.
        for _ in 0..2000 {
            let i = rng.below(len);
            let (p, q) = (f64::from(a[i]), f64::from(b[i]));
            let expected = match name {
                "sigmoid_mul" => p / (1.0 + (-q).exp()),
                "swiglu" => p / (1.0 + (-p).exp()) * q,
                "add" => p + q,
                _ => {
                    let row = &a[i / dim * dim..(i / dim + 1) * dim];
                    let rms = (row.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / dim as f64 + 1e-5).sqrt();
                    p / rms * if name == "rmsnorm" { 1.0 } else { f64::from(w[i % dim]) }
                }
            };
            let got = f64::from(f32::from_bits(want[i]));
            ensure!((got - expected).abs() < 2e-5, "{name}: number {i} is {got} and not {expected}");
        }
    }
    println!("PASS in place: rmsnorm, sigmoid_mul, swiglu, add");
    Ok(())
}

/// The same for the fused end of the EXL3 kernels, for each kernel they choose by the number of rows.
fn exl3_in_place(stream: &CudaStream) -> Result<()> {
    let (k, n, k2) = (6656usize, 4096usize, 8usize);
    let cublas = CublasHandle::new(stream)?;
    let mut rng = Rng(99);
    // Any bits are valid weights. The factors are one half and minus one half as FP16.
    let trellis: Vec<u8> = (0..k / 16 * (n / 16) * k2 * 2).flat_map(|_| rng.next().to_le_bytes()).collect();
    let trellis = GpuBuf::from_bytes(&trellis, stream)?;
    let mut signs = |n: usize| {
        let bytes: Vec<u8> = (0..n).flat_map(|_| [0x3800u16, 0xB800][rng.below(2)].to_le_bytes()).collect();
        GpuBuf::from_bytes(&bytes, stream)
    };
    let (suh, svh) = (signs(k)?, signs(n)?);
    let most = 300usize;
    let wide = most * k.max(n) * 4;
    let (xr, z, tmp) = (GpuBuf::alloc(wide)?, GpuBuf::alloc(wide.max(12 << 20) * 4)?, GpuBuf::alloc(wide)?);
    let (small, expanded) = (GpuBuf::alloc(wide)?, GpuBuf::alloc(k * n * 2)?);
    let mut rng = Rng(7);
    for m in [1usize, 2, 16, 17, 32, 33, 64, 96, 97, 256, 300] {
        let x = GpuBuf::from_f32(&numbers(&mut rng, m * k), stream)?;
        let aux = numbers(&mut rng, m * n);
        for mode in [1, 2] {
            let run = |apart: bool| -> Result<Vec<f32>> {
                let a = GpuBuf::from_f32(&aux, stream)?;
                let other = GpuBuf::from_f32(&vec![0.0; m * n], stream)?;
                let y = if apart { &other } else { &a };
                rt_exl3_linear_epilogue(
                    stream, &cublas, &x, &suh, &svh, &trellis, Some(&a), y, &xr, &z, &tmp, &small, &expanded, &small, &small,
                    m as i32, k as i32, n as i32, k2 as i32, false, mode,
                )?;
                read_f32(y, m * n, stream)
            };
            let (want, got) = (run(true)?, run(false)?);
            let size = (want.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / want.len() as f64).sqrt();
            ensure!(size.is_finite() && size > 0.0, "EXL3 with {m} rows gives nothing to compare: {size}");
            // Sums that are split up can add their parts in another order each time.
            ensure!(got.iter().all(|v| v.is_finite()), "EXL3, {m} rows, end {mode}: writing into its input gives something that is no number");
            let off = want.iter().zip(&got).map(|(a, b)| f64::from((a - b).abs())).fold(0.0, f64::max);
            ensure!(off < 1e-4 * size, "EXL3, {m} rows, end {mode}: writing into its input is off by {off}, of {size}");
        }
    }
    println!("PASS in place: EXL3 with a fused end, 1 to 300 rows");
    Ok(())
}

/// The kernels for long prompts add up in FP16. Their rows have to match the same rows sent 16 at a time, which go
/// through a kernel that adds up in FP32.
fn exl3_long(stream: &CudaStream) -> Result<()> {
    let k = 6656usize;
    let cublas = CublasHandle::new(stream)?;
    let mut rng = Rng(4321);
    let mut worst = 0.0f64;
    for (n, k2, sizes) in [(4096usize, 8usize, &[97usize, 128, 256, 257, 512][..]), (256, 6, &[130, 400]), (1024, 7, &[200, 511]), (512, 10, &[256, 300])] {
        let trellis: Vec<u8> = (0..k / 16 * (n / 16) * k2 * 2).flat_map(|_| rng.next().to_le_bytes()).collect();
        let trellis = GpuBuf::from_bytes(&trellis, stream)?;
        let mut factors = |n: usize| {
            let bytes: Vec<u8> = (0..n).flat_map(|_| [0x3800u16, 0xB800, 0x3C00, 0x3A00][rng.below(4)].to_le_bytes()).collect();
            GpuBuf::from_bytes(&bytes, stream)
        };
        let (suh, svh) = (factors(k)?, factors(n)?);
        let wide = 512 * k * 4;
        let (xr, z, tmp) = (GpuBuf::alloc(wide)?, GpuBuf::alloc(40 << 20)?, GpuBuf::alloc(wide)?);
        let (small, expanded) = (GpuBuf::alloc(wide)?, GpuBuf::alloc(k * n * 2)?);
        for &m in sizes {
            let mut x = numbers(&mut rng, m * k);
            // Some rows are tiny, and one is as large as FP16 can hold after the rotation.
            for v in &mut x[k..2 * k] { *v *= 0.01; }
            for v in &mut x[(m - 1) * k..] { *v *= 4000.0; }
            let run = |x: &[f32]| -> Result<Vec<f32>> {
                let rows = x.len() / k;
                let (x, y) = (GpuBuf::from_f32(x, stream)?, GpuBuf::from_f32(&vec![0.0; rows * n], stream)?);
                rt_exl3_linear_epilogue(
                    stream, &cublas, &x, &suh, &svh, &trellis, None, &y, &xr, &z, &tmp, &small, &expanded, &small, &small,
                    rows as i32, k as i32, n as i32, k2 as i32, false, 0,
                )?;
                read_f32(&y, rows * n, stream)
            };
            let got = run(&x)?;
            let mut want = Vec::with_capacity(m * n);
            for rows in x.chunks(16 * k) { want.extend(run(rows)?); }
            for (row, (a, b)) in want.chunks(n).zip(got.chunks(n)).enumerate() {
                let sum = |f: &dyn Fn(f64, f64) -> f64| a.iter().zip(b).map(|(a, b)| f(f64::from(*a), f64::from(*b))).sum::<f64>();
                let off = (sum(&|a, b| (a - b).powi(2)) / sum(&|a, _| a * a)).sqrt();
                ensure!(off < 1e-3, "EXL3 {k}x{n}, {m} rows: row {row} is off by {off:.1e} (relative)");
                worst = worst.max(off);
            }
        }
    }
    println!("PASS EXL3 for long prompts, 97 to 512 rows: at most {worst:.1e} from the rows 16 at a time");
    Ok(())
}

/// FP16 matrices: every row has to come out the same to the last bit, however many rows there are and whichever of
/// them it is. Compared with the CPU as well.
fn fp16_rows(stream: &CudaStream) -> Result<()> {
    let mut rng = Rng(808);
    let (mut worst, mut compared) = (0.0f64, 0);
    // The last one is wide enough not to be split into parts.
    for (k, n) in [(6656usize, 256usize), (4096, 6656), (64, 8194)] {
        let x = numbers(&mut rng, F16_ROWS * k);
        // FP16 numbers of all sizes up to 1/2.
        let bits: Vec<u16> = (0..k * n).map(|_| (rng.next() & 0xBBFF) as u16).map(|b| if b & 0x7C00 >= 0x3800 { b & !0x2000 } else { b }).collect();
        let w = GpuBuf::from_bytes(&bits.iter().flat_map(|b| b.to_le_bytes()).collect::<Vec<u8>>(), stream)?;
        let (x16, parts) = (GpuBuf::alloc(F16_ROWS * k * 2)?, GpuBuf::alloc(F16_ROWS * n.max(1024) * 4 * if n <= 1024 { 16 } else { 2 })?);
        // Into a buffer of its own, and into the one for the parts, as the engine does.
        let run = |from: usize, rows: usize, apart: bool| -> Result<Vec<f32>> {
            let x = GpuBuf::from_f32(&x[from * k..(from + rows) * k], stream)?;
            let own = GpuBuf::from_f32(&vec![f32::NAN; rows * n], stream)?;
            let y = if apart { &own } else { &parts };
            rt_f16_linear_rows(stream, &x, &w, y, &x16, &parts, rows as i32, k as i32, n as i32)?;
            read_f32(y, rows * n, stream)
        };
        let (off, rows) = check_f16_rows(&x, &bits, k, n, run)?;
        worst = worst.max(off);
        compared += rows;
    }
    ensure!(worst < 1e-3, "FP16 matrices are off by {worst:.1e} from the CPU (relative)");
    println!("PASS FP16 matrices: {compared} rows are the same in any company, and at most {worst:.1e} from the CPU");
    Ok(())
}

const F16_ROWS: usize = 512;

/// `run` multiplies some rows of `x` by the matrix `bits`: from which row, how many, and into which buffer. Returns how
/// far it is off at most, and how many rows were compared.
fn check_f16_rows(x: &[f32], bits: &[u16], k: usize, n: usize, run: impl Fn(usize, usize, bool) -> Result<Vec<f32>>) -> Result<(f64, usize)> {
    let run = |from: usize, rows: usize, apart: bool| -> Result<Vec<f32>> {
        let got = run(from, rows, apart)?;
        ensure!(got.len() == rows * n, "FP16 {k}x{n}: {} numbers instead of {}", got.len(), rows * n);
        // Comparing bits would accept the same wrong pattern twice, and a maximum passes over what is not a number.
        if let Some(at) = got.iter().position(|v| !v.is_finite()) {
            bail!("FP16 {k}x{n}: {} at row {}, column {} of rows {from}..{}", got[at], at / n, at % n, from + rows);
        }
        Ok(got)
    };
    let all = run(0, F16_ROWS, true)?;
    let mut compared = 0;
    for (from, rows) in [(0, 2), (0, 3), (5, 4), (0, 15), (7, 16), (0, 17), (3, 33), (0, 64), (64, 65), (1, 96), (100, 128), (0, 256), (9, 257), (0, 448), (1, 511), (0, 512)] {
        for apart in [true, false] {
            let got = run(from, rows, apart)?;
            let same = got.iter().zip(&all[from * n..]).all(|(a, b)| a.to_bits() == b.to_bits());
            ensure!(same, "FP16 {k}x{n}: rows {from}..{} are not the same alone as among {F16_ROWS}", from + rows);
            compared += rows;
        }
    }
    let value = |b: u16| { let (e, f) = (i32::from(b >> 10 & 31), f64::from(b & 1023) / 1024.0); (if b >> 15 == 1 { -1.0 } else { 1.0 }) * if e == 0 { f * 2f64.powi(-14) } else { (1.0 + f) * 2f64.powi(e - 15) } };
    let mut worst = 0.0f64;
    for row in [0, 1, 200, F16_ROWS - 1] {
        let columns = || (0..n).step_by((n / 64).max(1));
        // The inputs become FP16 first. These have at most 20 digits, so that matters a little.
        let want: Vec<f64> = columns().map(|out| (0..k).map(|i| f64::from(x[row * k + i]) * value(bits[out * k + i])).sum()).collect();
        let got: Vec<f64> = columns().map(|out| f64::from(all[row * n + out])).collect();
        worst = worst.max(relative_error(&got, &want).with_context(|| format!("FP16 {k}x{n}, row {row}"))?);
    }
    Ok((worst, compared))
}

/// How far a row is off, relative to its size. An error if that isn't a number, which every limit would let through.
fn relative_error(got: &[f64], want: &[f64]) -> Result<f64> {
    let off: f64 = got.iter().zip(want).map(|(a, b)| (a - b).powi(2)).sum();
    let size: f64 = want.iter().map(|b| b * b).sum();
    ensure!(got.len() == want.len() && off.is_finite() && size.is_finite() && size > 0.0, "a row that can't be compared: off by {off}, size {size}");
    Ok((off / size).sqrt())
}

/// The two kernels behind the `.abl2` sidecar, which none of the checks with the model load.
fn abl(stream: &CudaStream) -> Result<()> {
    let (rows, dim, stride) = (5usize, 6656usize, 8usize);
    let mut rng = Rng(2024);
    let (branch, residual) = (numbers(&mut rng, rows * dim), numbers(&mut rng, rows * dim));
    let (w, q) = (numbers(&mut rng, dim), numbers(&mut rng, dim * stride).iter().map(|v| v * 0.005).collect::<Vec<_>>());
    let gpu = |v: &[f32]| GpuBuf::from_f32(v, stream);
    let (d_branch, d_w, d_q) = (gpu(&branch)?, gpu(&w)?, gpu(&q)?);
    for rank in [1usize, 5, 8] {
        for scale in [0.0f32, 1.0, 0.7] {
            let out = gpu(&residual)?; // the engine adds in place
            rt_postnorm_abl_res_add(
                stream, &d_branch, &d_w, &out, &d_q, &out, rows as i32, dim as i32, rank as i32, stride as i32, scale, 1e-5,
            )?;
            let got = read_f32(&out, rows * dim, stream)?;
            for r in 0..rows {
                let row = &branch[r * dim..(r + 1) * dim];
                let rms = (row.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / dim as f64 + 1e-5).sqrt();
                let y: Vec<f64> = row.iter().zip(&w).map(|(v, w)| f64::from(*v) / rms * f64::from(*w)).collect();
                let along: Vec<f64> =
                    (0..rank).map(|j| (0..dim).map(|i| y[i] * f64::from(q[i * stride + j])).sum::<f64>()).collect();
                for i in 0..dim {
                    let removed: f64 = (0..rank).map(|j| along[j] * f64::from(q[i * stride + j])).sum();
                    let want = y[i] - f64::from(scale) * removed + f64::from(residual[r * dim + i]);
                    let is = f64::from(got[r * dim + i]);
                    ensure!((is - want).abs() < 1e-3, "ABL, rank {rank}, scale {scale}: row {r}, number {i} is {is} and not {want}");
                }
            }
        }
    }
    let scores = gpu(&[7.0; 4])?;
    for (gate, row) in [(0usize, 0usize), (2, rows - 1)] {
        rt_abl_gate_dot(stream, &d_branch, row, &d_w, &scores, gate as i32, dim as i32, 0.25)?;
        let want = branch[row * dim..(row + 1) * dim].iter().zip(&w).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum::<f64>() + 0.25;
        let got = read_f32(&scores, 4, stream)?;
        ensure!((f64::from(got[gate]) - want).abs() < 0.02 && got[3] == 7.0, "ABL gate {gate}: {got:?}, expected {want}");
    }
    for (row, gate) in [(rows, 0), (0, 4), (0, -1)] {
        ensure!(rt_abl_gate_dot(stream, &d_branch, row, &d_w, &scores, gate, dim as i32, 0.0).is_err(), "row {row}, gate {gate}");
    }
    println!("PASS ABL: projection with rank 1, 5 and 8, and the gate");
    Ok(())
}

/// The rotary embedding of the vision encoder, up to the largest picture: 65,536 patches.
fn vision_rope(stream: &CudaStream) -> Result<()> {
    const HEADS: usize = 16;
    const DIM: usize = 96;
    const BASE: f32 = 10_000.0;
    let mut rng = Rng(77);
    for n_tok in [64usize, 65_535, 65_536, 70_000] {
        // Different numbers for Q and K, so that mixing them up shows.
        let value = |k: usize, t: usize, h: usize, i: usize| ((k * 401 + t * 31 + h * 7 + i * 13) % 1009) as f32 / 504.0 - 1.0;
        let all = |k: usize| -> Vec<f32> {
            (0..n_tok * HEADS * DIM).map(|at| value(k, at / DIM / HEADS, at / DIM % HEADS, at % DIM)).collect()
        };
        let pos: Vec<[i32; 2]> = (0..n_tok).map(|t| [(t % 256) as i32 + 1, (t / 256) as i32 + 1]).collect();
        let bytes = |axis: usize| pos.iter().flat_map(|p| p[axis].to_le_bytes()).collect::<Vec<u8>>();
        let (d_w, d_h) = (GpuBuf::from_bytes(&bytes(0), stream)?, GpuBuf::from_bytes(&bytes(1), stream)?);
        let mut q = all(0);
        let (d_q, d_k) = (GpuBuf::from_f32(&q, stream)?, GpuBuf::from_f32(&all(1), stream)?);
        rt_vit_rope_2d(stream, &d_q, &d_k, &d_w, &d_h, n_tok as i32, BASE)?;
        stream.sync()?;
        for (which, name, buf) in [(0, "Q", &d_q), (1, "K", &d_k)] {
            buf.copy_to_f32(&mut q, stream)?;
            stream.sync()?;
            let some = (0..500).map(|_| rng.below(n_tok)).collect::<Vec<_>>();
            for t in [0, 1, n_tok / 2, n_tok - 2, n_tok - 1].into_iter().chain(some) {
                for h in 0..HEADS {
                    for pair in 0..DIM / 2 {
                        let half = pair / 24;
                        let freq = f64::from(BASE).powf(-2.0 * (pair % 24) as f64 / 48.0);
                        let (s, c) = (f64::from(pos[t][half]) * freq).sin_cos();
                        let (a, b) = (f64::from(value(which, t, h, 2 * pair)), f64::from(value(which, t, h, 2 * pair + 1)));
                        let at = (t * HEADS + h) * DIM + 2 * pair;
                        let off = (f64::from(q[at]) - (a * c - b * s)).abs() + (f64::from(q[at + 1]) - (a * s + b * c)).abs();
                        ensure!(off < 1e-3, "{name}, {n_tok} patches: patch {t}, head {h}, pair {pair} is off by {off}");
                    }
                }
            }
        }
        println!("PASS vision rotary embedding: {n_tok} patches");
    }
    Ok(())
}

fn read_all(buf: &GpuBuf, n: usize, stream: &CudaStream) -> Result<Vec<f32>> {
    let mut out = vec![0.0f32; n];
    buf.copy_to_f32(&mut out, stream)?;
    stream.sync()?;
    Ok(out)
}

fn ints(v: &[i32], stream: &CudaStream) -> Result<GpuBuf> {
    GpuBuf::from_bytes(&v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>(), stream)
}

/// The other kernels of the vision encoder with as many patches as the largest pair of frames has, and one less.
/// Every row is checked, so one that is left out or taken from another place shows.
fn vision_layers(stream: &CudaStream) -> Result<()> {
    const HEADS: usize = 16;
    const DIM: usize = 96;
    const D: usize = HEADS * DIM;
    for n in [65_535usize, 65_536] {
        let rows = n as i32;
        // Attention. A key is its patch number in binary, six times over, and a query asks for one patch. That one
        // outweighs all others by far, so the answer is its value. Values are different in every patch and head.
        let code = |t: usize, i: usize| if t >> (i % 16) & 1 == 1 { 4.0f32 } else { -4.0 };
        let value = |t: usize, h: usize, i: usize| ((t * 31 + h * 7 + i * 13) % 1021) as f32 / 512.0 - 1.0; // exact in FP16
        let k: Vec<f32> = (0..n * D).map(|at| code(at / D, at % DIM)).collect();
        let v: Vec<f32> = (0..n * D).map(|at| value(at / D, at / DIM % HEADS, at % DIM)).collect();
        let (d_k, d_v) = (GpuBuf::from_f32(&k, stream)?, GpuBuf::from_f32(&v, stream)?);
        drop((k, v));
        let (d_o, scratch) = (GpuBuf::alloc(n * D * 4)?, GpuBuf::alloc(n * D * 4)?);
        // Everything, then windows of 1,024 patches like those of the sparse layers. The last one can be shorter.
        for global in [true, false] {
            let window = |t: usize| if global { (0, n) } else { (t / 1024 * 1024, (t / 1024 * 1024 + 1024).min(n)) };
            let target = |t: usize, h: usize| {
                let (from, to) = window(t);
                match t % 4 { 0 => from, 1 => to - 1, _ => from + (t * 40_503 + h * 977) % (to - from) }
            };
            let q: Vec<f32> = (0..n * D).map(|at| code(target(at / D, at / DIM % HEADS), at % DIM)).collect();
            let d_q = GpuBuf::from_f32(&q, stream)?;
            let (from, to): (Vec<i32>, Vec<i32>) = (0..n).map(|t| window(t)).map(|(a, b)| (a as i32, b as i32)).unzip();
            let (d_from, d_to) = (ints(&from, stream)?, ints(&to, stream)?);
            let bounds = if global { (None, None) } else { (Some(&d_from), Some(&d_to)) };
            rt_vit_attn(stream, &d_q, &d_k, &d_v, &d_o, &scratch, bounds.0, bounds.1, rows, global)?;
            let o = read_all(&d_o, n * D, stream)?;
            for (at, &got) in o.iter().enumerate() {
                let (t, h, i) = (at / D, at / DIM % HEADS, at % DIM);
                let want = value(target(t, h), h, i);
                ensure!((got - want).abs() < 2e-3, "attention, {n} patches, global {global}: patch {t}, head {h}, number {i} is {got} and not {want}");
            }
        }
        drop((d_k, scratch));

        // Moving rows, with the first and the last changing places.
        let perm: Vec<i32> = (0..rows).rev().collect();
        rt_vit_gather_rows(stream, &d_v, &ints(&perm, stream)?, &d_o, rows, D as i32)?;
        let o = read_all(&d_o, n * D, stream)?;
        for (at, &got) in o.iter().enumerate() {
            let t = n - 1 - at / D;
            ensure!(got == value(t, at / DIM % HEADS, at % DIM), "moving rows, {n} patches: row {}, number {}", at / D, at % D);
        }

        // Normalizing, and adding a bias and what was there before.
        let mut rng = Rng(31);
        let (w, b) = (numbers(&mut rng, D), numbers(&mut rng, D));
        let (d_w, d_b) = (GpuBuf::from_f32(&w, stream)?, GpuBuf::from_f32(&b, stream)?);
        rt_vit_layernorm(stream, &d_v, &d_w, &d_b, &d_o, rows, D as i32, 1e-5)?;
        let normed = read_all(&d_o, n * D, stream)?;
        rt_vit_add_bias_residual_off(stream, &d_o, 0, &d_v, 0, &d_b, 0, rows, D as i32)?;
        let added = read_all(&d_o, n * D, stream)?;
        for t in 0..n {
            let x: Vec<f64> = (0..D).map(|i| f64::from(value(t, i / DIM, i % DIM))).collect();
            let mean = x.iter().sum::<f64>() / D as f64;
            let var = x.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / D as f64;
            for i in 0..D {
                let want = (x[i] - mean) / (var + 1e-5).sqrt() * f64::from(w[i]) + f64::from(b[i]);
                let (got, sum) = (f64::from(normed[t * D + i]), f64::from(added[t * D + i]));
                ensure!((got - want).abs() < 1e-4, "normalizing, {n} patches: row {t}, number {i} is {got} and not {want}");
                ensure!((sum - (got + x[i] + f64::from(b[i]))).abs() < 1e-5, "adding, {n} patches: row {t}, number {i} is {sum}");
            }
        }
        println!("PASS vision layers: {n} patches, attention over all and in windows, moving, normalizing, adding");
    }

    // 256 x 256 patches, halved in both directions and then folded four into one, as for a pair of frames.
    let side = 256usize;
    let value = |y: usize, x: usize, c: usize| ((y * 263 + x * 7 + c * 3) % 4093) as f32;
    let src: Vec<f32> = (0..side * side * D).map(|at| value(at / D / side, at / D % side, at % D)).collect();
    let (d_src, d_half) = (GpuBuf::from_f32(&src, stream)?, GpuBuf::alloc(side * side / 4 * D * 4)?);
    rt_vit_avgpool_2x2(stream, &d_src, &d_half, side as i32, side as i32, D as i32)?;
    let half = read_all(&d_half, side * side / 4 * D, stream)?;
    let of = |y: usize, x: usize, c: usize| (0..4).map(|i| value(2 * y + i / 2, 2 * x + i % 2, c)).sum::<f32>() / 4.0;
    for (at, &got) in half.iter().enumerate() {
        let (y, x, c) = (at / D / 128, at / D % 128, at % D);
        ensure!(got == of(y, x, c), "halving: {y}, {x}, number {c} is {got}");
    }
    let perm: Vec<i32> = (0..64 * 64).flat_map(|o| (0..4).map(move |s| ((o / 64 * 2 + s / 2) * 128 + o % 64 * 2 + s % 2) as i32)).collect();
    rt_vit_pixel_shuffle(stream, &d_half, &ints(&perm, stream)?, &d_src, 4096, D as i32)?;
    let folded = read_all(&d_src, 4096 * 4 * D, stream)?;
    for (at, &got) in folded.iter().enumerate() {
        let (o, c, s) = (at / (4 * D), at % (4 * D) / 4, at % 4);
        ensure!(got == of(o / 64 * 2 + s / 2, o % 64 * 2 + s % 2, c), "folding: token {o}, number {c}, part {s} is {got}");
    }
    drop((d_src, d_half));

    // A picture of 3,584 x 3,584 pixels, cut into 65,536 patches without changing its size.
    let (pixels, patch) = (3584usize, 14usize);
    let colour = |y: usize, x: usize, c: usize| ((y * 5 + x * 3 + c * 101) % 256) as u8;
    let rgb: Vec<u8> = (0..pixels * pixels * 3).map(|at| colour(at / 3 / pixels, at / 3 % pixels, at % 3)).collect();
    let (mean, std) = ([0.5f32, 0.4, 0.3], [0.25f32, 0.5, 0.2]);
    let size = 3 * patch * patch;
    let d_out = GpuBuf::alloc(side * side * size * 4)?;
    let p = pixels as i32;
    rt_vit_resize_patchify_rgb8(stream, &GpuBuf::from_bytes(&rgb, stream)?, &d_out, p, p, p, p, patch as i32, mean, std)?;
    stream.sync()?;
    for (at, &got) in read_all(&d_out, side * side * size, stream)?.iter().enumerate() {
        let (t, c, k) = (at / size, at % size / (patch * patch), at % (patch * patch));
        let want = (f32::from(colour(t / side * patch + k / patch, t % side * patch + k % patch, c)) / 255.0 - mean[c]) / std[c];
        ensure!((got - want).abs() < 1e-5, "patches: patch {t}, colour {c}, pixel {k} is {got} and not {want}");
    }
    println!("PASS vision grid: 65,536 patches cut, halved and folded into 4,096 tokens");
    Ok(())
}

/// A launch returns nothing, so one that fails has to show at the next sync, once, and not hurt what follows.
fn failed_launch(stream: &CudaStream) -> Result<()> {
    let ones = GpuBuf::from_f32(&[1.0; 1536], stream)?;
    let pos = ints(&[1], stream)?;
    stream.sync()?;
    eprintln!("The next message is expected:");
    rt_vit_rope_2d(stream, &ones, &ones, &pos, &pos, 0, 10_000.0)?; // a grid of 0
    ensure!(stream.sync().is_err(), "a launch that failed was not reported");
    stream.sync()?;
    rt_vit_rope_2d(stream, &ones, &ones, &pos, &pos, 1, 10_000.0)?;
    ensure!(read_all(&ones, 1536, stream)?[0] != 1.0, "nothing runs after a launch that failed");
    println!("PASS a launch that fails is reported, and the next one runs");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The check with a CPU stand-in for the kernel, which `spoil` can change.
    fn check(spoil: impl Fn(usize, usize, &mut [f32])) -> Result<(f64, usize)> {
        let (k, n) = (16, 130);
        let mut rng = Rng(808);
        let x = numbers(&mut rng, F16_ROWS * k);
        let bits: Vec<u16> = (0..k * n).map(|i| 0x3000 + (i % 700) as u16).collect(); // from 1/8 up
        let value = |b: u16| (1.0 + f32::from(b & 1023) / 1024.0) * 0.125;
        check_f16_rows(&x, &bits, k, n, |from, rows, _| {
            let mut y: Vec<f32> = (from..from + rows)
                .flat_map(|r| (0..n).map(move |o| (r, o)))
                .map(|(r, o)| (0..k).map(|i| x[r * k + i] * value(bits[o * k + i])).sum()).collect();
            spoil(from, rows, &mut y);
            Ok(y)
        })
    }

    #[test]
    fn rows_without_numbers_never_pass() {
        let (off, rows) = check(|_, _, _| ()).unwrap();
        assert!(off < 1e-5 && rows == 4854, "{off} {rows}");
        for bad in [f32::NAN, -f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(check(|_, _, y| y.fill(bad)).unwrap_err().to_string().contains("row 0, column 0"));
            // Every 2nd column is compared with the CPU (130 / 64), and only four rows. This is neither.
            assert!(check(|_, rows, y| if rows == F16_ROWS { y[77 * 130 + 1] = bad }).unwrap_err().to_string().contains("row 77, column 1 "));
            // In a later run only.
            assert!(check(|from, _, y| if from == 9 { y[256 * 130 + 129] = bad }).unwrap_err().to_string().contains("row 256, column 129 of rows 9..266"));
        }
        // Finite mistakes: another row than among all, or wrong in all of them.
        assert!(check(|from, _, y| if from == 9 { y[0] += 1.0 }).unwrap_err().to_string().contains("not the same alone"));
        assert!(check(|_, _, y| y.iter_mut().for_each(|v| *v *= 1.01)).unwrap().0 > 9e-3);
    }

    #[test]
    fn an_error_that_is_no_number_is_refused() {
        assert_eq!(relative_error(&[3.0, 4.0], &[3.0, 4.0]).unwrap(), 0.0);
        assert_eq!(relative_error(&[3.0, 9.0], &[3.0, 4.0]).unwrap(), 1.0);
        for (got, want) in [([f64::NAN, 0.0], [1.0, 1.0]), ([1.0, 1.0], [f64::NAN, 1.0]), ([1.0, 1.0], [0.0, 0.0]), ([f64::INFINITY, 1.0], [1.0, 1.0]), ([1.0, 1.0], [f64::INFINITY, 1.0])] {
            assert!(relative_error(&got, &want).is_err());
        }
    }
}
