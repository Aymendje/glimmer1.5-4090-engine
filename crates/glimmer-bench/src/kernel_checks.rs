//! Checks of single kernels against the CPU, on inputs a normal run of the model rarely produces.
//! They need the card but no model: `glimmer-bench --check-kernels`.

use anyhow::{ensure, Result};
use glimmer_cuda::runtime::{
    rt_batch_softcap_argmax, rt_batch_softcap_top64, rt_batch_top64, rt_logit_softcap_argmax, rt_vit_rope_2d,
    CudaStream, GpuBuf, VocabOrder,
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
    vision_rope(&stream)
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
                    for (i, row) in after.chunks_exact(VOCAB).enumerate() {
                        let mut want: Vec<(u32, f32)> = (0u32..).zip(row).map(|(p, &s)| (order.id(p), s)).collect();
                        let by_rank = |a: &(u32, f32), b: &(u32, f32)| {
                            b.1.partial_cmp(&a.1).expect("a score is not a number").then(a.0.cmp(&b.0))
                        };
                        want.select_nth_unstable_by(k, by_rank);
                        want.truncate(k);
                        want.sort_unstable_by(by_rank);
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

/// The rotary embedding of the vision encoder, up to the largest picture: 65,536 patches.
fn vision_rope(stream: &CudaStream) -> Result<()> {
    const HEADS: usize = 16;
    const DIM: usize = 96;
    const BASE: f32 = 10_000.0;
    let mut rng = Rng(77);
    for n_tok in [64usize, 65_535, 65_536, 70_000] {
        let value = |t: usize, h: usize, i: usize| ((t * 31 + h * 7 + i * 13) % 1009) as f32 / 504.0 - 1.0;
        let mut q = Vec::with_capacity(n_tok * HEADS * DIM);
        for t in 0..n_tok {
            for h in 0..HEADS {
                q.extend((0..DIM).map(|i| value(t, h, i)));
            }
        }
        let pos: Vec<[i32; 2]> = (0..n_tok).map(|t| [(t % 256) as i32 + 1, (t / 256) as i32 + 1]).collect();
        let bytes = |axis: usize| pos.iter().flat_map(|p| p[axis].to_le_bytes()).collect::<Vec<u8>>();
        let (d_w, d_h) = (GpuBuf::from_bytes(&bytes(0), stream)?, GpuBuf::from_bytes(&bytes(1), stream)?);
        let (d_q, d_k) = (GpuBuf::from_f32(&q, stream)?, GpuBuf::from_f32(&q, stream)?);
        rt_vit_rope_2d(stream, &d_q, &d_k, &d_w, &d_h, n_tok as i32, BASE)?;
        stream.sync()?;
        for (name, buf) in [("Q", &d_q), ("K", &d_k)] {
            buf.copy_to_f32(&mut q, stream)?;
            stream.sync()?;
            let some = (0..500).map(|_| rng.below(n_tok)).collect::<Vec<_>>();
            for t in [0, 1, n_tok / 2, n_tok - 2, n_tok - 1].into_iter().chain(some) {
                for h in 0..HEADS {
                    for pair in 0..DIM / 2 {
                        let half = pair / 24;
                        let freq = f64::from(BASE).powf(-2.0 * (pair % 24) as f64 / 48.0);
                        let (s, c) = (f64::from(pos[t][half]) * freq).sin_cos();
                        let (a, b) = (f64::from(value(t, h, 2 * pair)), f64::from(value(t, h, 2 * pair + 1)));
                        let at = (t * HEADS + h) * DIM + 2 * pair;
                        let off = (f64::from(q[at]) - (a * c - b * s)).abs().max((f64::from(q[at + 1]) - (a * s + b * c)).abs());
                        ensure!(off < 1e-3, "{name}, {n_tok} patches: patch {t}, head {h}, pair {pair} is off by {off}");
                    }
                }
            }
        }
        println!("PASS vision rotary embedding: {n_tok} patches");
    }
    Ok(())
}
