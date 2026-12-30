//! GPU check of the kernels that read long prompts: how much do faster sums change what the model predicts?
//!
//! Reads a text several ways and compares the predictions at the end of every 512 tokens with those of FP32 sums.
//! Reading in chunks of 256 is the control: it is just as correct, so its differences are ordinary rounding.

use super::{paged, Args};
use anyhow::{ensure, Context, Result};
use glimmer_runtime::{rt_set_f16_sums, GlimmerEngine, PagedKvPool};

const STEP: usize = 512;

/// Log-probabilities from scores.
fn log_softmax(scores: &[f32]) -> Vec<f64> {
    let top = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = scores.iter().map(|&s| f64::from(s - top).exp()).sum();
    scores.iter().map(|&s| f64::from(s - top) - sum.ln()).collect()
}

/// How one prediction differs from the reference.
#[derive(Default, Debug, PartialEq)]
struct Shift {
    /// Kullback-Leibler divergence from the reference.
    kl: f64,
    /// The change for the token that really comes next. Below 0 is a worse prediction.
    next: f64,
    /// Whether another token is the best one now.
    best: bool,
}

fn shift(reference: &[f32], other: &[f32], next: usize) -> Shift {
    let (p, q) = (log_softmax(reference), log_softmax(other));
    let best = |v: &[f64]| (0..v.len()).max_by(|&a, &b| v[a].total_cmp(&v[b]).then(b.cmp(&a)));
    Shift {
        kl: p.iter().zip(&q).filter(|(p, _)| **p > -50.0).map(|(p, q)| p.exp() * (p - q)).sum(),
        next: q[next] - p[next],
        best: best(&p) != best(&q),
    }
}

pub(super) fn run(e: &mut GlimmerEngine, args: &Args) -> Result<()> {
    let file = args.check_prefill.as_ref().context("no text")?;
    let text = std::fs::read_to_string(file).with_context(|| format!("cannot read {}", file.display()))?;
    let mut tokens = e.tokenizer.encode_plain(&text)?;
    tokens.truncate(60_001.min(e.kv.max_ctx));
    let places = (tokens.len().saturating_sub(1)) / STEP;
    ensure!(places >= 8, "the text has {} tokens, and the check needs 4,097", tokens.len());
    println!("{} tokens, {places} predictions", places * STEP);

    let mut read = |f16_sums: bool, chunk: usize| -> Result<(Vec<Vec<f32>>, f64)> {
        rt_set_f16_sums(Some(f16_sums));
        let mut pool = PagedKvPool::new(e.kv.max_ctx, 1);
        let mut table = Vec::new();
        pool.ensure_pages(&mut table, places * STEP)?;
        e.opts.ubatch = chunk;
        let (mut scores, mut ms) = (Vec::new(), 0.0);
        for end in (STEP..=places * STEP).step_by(STEP) {
            let t = std::time::Instant::now();
            paged::prefill(e, 0, &table, &tokens[..end], end - STEP, true, false)?;
            e.stream.sync()?;
            ms += t.elapsed().as_secs_f64() * 1000.0;
            scores.push(e.last_scores()?.to_vec());
        }
        Ok((scores, (places * STEP) as f64 * 1000.0 / ms))
    };
    let (reference, speed) = read(false, STEP)?;
    let loss = |scores: &[Vec<f32>]| -> f64 {
        scores.iter().enumerate().map(|(i, s)| -log_softmax(s)[tokens[(i + 1) * STEP] as usize]).sum::<f64>() / places as f64
    };
    println!("FP32 sums: {speed:.0} tokens/s, loss {:.4}", loss(&reference));
    let mut average = Vec::new();
    for (name, f16_sums, chunk) in [("FP32 sums, chunks of 256 (control)", false, 256), ("FP16 sums", true, STEP), ("FP16 sums, chunks of 256", true, 256)] {
        let (scores, speed) = read(f16_sums, chunk)?;
        let shifts: Vec<Shift> = reference.iter().zip(&scores).enumerate()
            .map(|(i, (a, b))| shift(a, b, tokens[(i + 1) * STEP] as usize)).collect();
        let mean = |f: &dyn Fn(&Shift) -> f64| shifts.iter().map(f).sum::<f64>() / places as f64;
        let mut kl: Vec<f64> = shifts.iter().map(|s| s.kl).collect();
        kl.sort_by(f64::total_cmp);
        // A few places tip over with the slightest change, so the average alone says little.
        let next = mean(&|s| s.next);
        let error = (mean(&|s| (s.next - next).powi(2)) / places as f64).sqrt();
        let worse = shifts.iter().filter(|s| s.next < 0.0).count();
        println!("{name}: {speed:.0} tokens/s, loss {:.4}. Against the reference: KL {:.2e} on average, {:.2e} median, {:.2e} at most, \
                  next token {next:+.4} on average (standard error {error:.4}), worse in {worse} places, another best token in {}",
            loss(&scores), mean(&|s| s.kl), kl[places / 2], kl[places - 1], shifts.iter().filter(|s| s.best).count());
        average.push(mean(&|s| s.kl));
    }
    rt_set_f16_sums(None);
    ensure!(average[1] <= (average[0] * 2.0).max(1e-3), "FP16 sums change the predictions more than ordinary rounding does");
    println!("PASS");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shifts_are_measured_against_the_reference() {
        let a = [2.0, 1.0, 0.0];
        let same = shift(&a, &[12.0, 11.0, 10.0], 1);
        assert!(same.kl.abs() < 1e-6 && same.next.abs() < 1e-6 && !same.best, "{same:?}");
        let other = shift(&a, &[1.0, 2.0, 0.0], 1);
        assert!(other.best && (other.next - 1.0).abs() < 1e-6 && other.kl > 0.0, "{other:?}");
        // p is 0.665, 0.245 and 0.090, and only the first two change places.
        assert!((other.kl - (0.66524 - 0.24473)).abs() < 1e-4, "{other:?}");
        assert!((log_softmax(&a).iter().map(|p| p.exp()).sum::<f64>() - 1.0).abs() < 1e-9);
    }
}
