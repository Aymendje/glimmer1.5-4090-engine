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

/// Name, FP16 sums, and tokens at once.
const RUNS: [(&str, bool, usize); 4] =
    [("FP32 sums", false, STEP), ("FP32 sums, chunks of 256", false, 256), ("FP16 sums", true, STEP), ("FP16 sums, chunks of 256", true, 256)];

/// A few places tip over with the slightest change, so the average alone says little.
#[derive(Debug, Clone, Default)]
struct Summary { kl: f64, median: f64, most: f64, next: f64, error: f64, worse: usize, best: usize }

impl Summary {
    fn of(shifts: &[Shift]) -> Self {
        let n = shifts.len() as f64;
        let mean = |f: &dyn Fn(&Shift) -> f64| shifts.iter().map(f).sum::<f64>() / n;
        let mut kl: Vec<f64> = shifts.iter().map(|s| s.kl).collect();
        kl.sort_by(f64::total_cmp);
        let next = mean(&|s| s.next);
        Self {
            kl: mean(&|s| s.kl), median: kl[kl.len() / 2], most: kl[kl.len() - 1], next, error: (mean(&|s| (s.next - next).powi(2)) / n).sqrt(),
            worse: shifts.iter().filter(|s| s.next < 0.0).count(), best: shifts.iter().filter(|s| s.best).count(),
        }
    }

    fn show(&self) -> String {
        format!("KL {:.2e} on average, {:.2e} median, {:.2e} at most, next token {:+.4} on average (standard error {:.4}), worse in {} places, another best token in {}",
            self.kl, self.median, self.most, self.next, self.error, self.worse, self.best)
    }

    /// What is worse than `rounding` explains. `speed` is relative to FP32 sums.
    fn problems(&self, rounding: &Summary, speed: f64) -> Vec<String> {
        let mut out = Vec::new();
        if !(self.kl <= (2.0 * rounding.kl).max(1e-3)) { out.push(format!("KL {:.2e}, against {:.2e} from rounding", self.kl, rounding.kl)); }
        if !(self.most <= (4.0 * rounding.most).max(0.1)) { out.push(format!("KL {:.2e} in one place, against {:.2e} from rounding", self.most, rounding.most)); }
        if !(self.next >= -3.0 * self.error - 0.01) { out.push(format!("the next token is {:.4} less likely, with a standard error of {:.4}", -self.next, self.error)); }
        if !(speed > 1.0) { out.push(format!("{speed:.2} times the speed of FP32 sums")); }
        out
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
    let next = |i: usize| tokens[(i + 1) * STEP] as usize;
    let mut runs = Vec::new();
    for (name, f16_sums, chunk) in RUNS {
        let (scores, speed) = read(f16_sums, chunk)?;
        ensure!(scores.iter().flatten().all(|s| s.is_finite()), "{name}: a score is not a finite number");
        println!("{name}: {speed:.0} tokens/s, loss {:.4}", scores.iter().enumerate().map(|(i, s)| -log_softmax(s)[next(i)]).sum::<f64>() / places as f64);
        runs.push((name, speed, scores));
    }
    rt_set_f16_sums(None);
    let against = |of: usize, reference: usize| -> Summary {
        let shifts: Vec<Shift> = runs[reference].2.iter().zip(&runs[of].2).enumerate().map(|(i, (a, b))| shift(a, b, next(i))).collect();
        let s = Summary::of(&shifts);
        println!("{} against {}: {}", runs[of].0, runs[reference].0, s.show());
        let mut order: Vec<usize> = (0..places).collect();
        order.sort_by(|&a, &b| shifts[b].kl.total_cmp(&shifts[a].kl));
        println!("    furthest off: {}", order.iter().take(3).map(|&i| format!("token {} (KL {:.3}, next token {:+.3})", (i + 1) * STEP, shifts[i].kl, shifts[i].next))
            .collect::<Vec<_>>().join(", "));
        s
    };
    // Each kernel is compared with exact sums at its own chunk size, and with what the chunk size alone changes.
    let rounding = against(1, 0);
    let mut problems = Vec::new();
    for (of, reference) in [(2, 0), (3, 1)] {
        problems.extend(against(of, reference).problems(&rounding, runs[of].1 / runs[reference].1).into_iter().map(|p| format!("{}: {p}", runs[of].0)));
    }
    ensure!(problems.is_empty(), "FP16 sums change more than ordinary rounding does: {}", problems.join("; "));
    println!("PASS");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_limit_counts_by_itself() {
        let shifts = |kl: f64, next: f64| [kl, 0.0, kl, 0.0].map(|kl| Shift { kl, next, best: false });
        let rounding = Summary::of(&shifts(0.02, 0.001));
        assert_eq!((rounding.kl, rounding.most, rounding.next, rounding.error), (0.01, 0.02, 0.001, 0.0));
        let problems = |s: &Summary, speed: f64| s.problems(&rounding, speed).len();
        assert_eq!(problems(&rounding, 1.3), 0);
        assert_eq!(problems(&Summary { kl: 0.021, ..rounding.clone() }, 1.3), 1);
        assert_eq!(problems(&Summary { most: 0.11, ..rounding.clone() }, 1.3), 1);
        assert_eq!(problems(&Summary { next: -0.02, ..rounding.clone() }, 1.3), 1);
        assert_eq!(problems(&Summary { next: -0.02, error: 0.01, ..rounding.clone() }, 1.3), 0);
        assert_eq!(problems(&rounding, 0.9), 1);
        assert_eq!(problems(&Summary { kl: f64::NAN, most: f64::NAN, next: f64::NAN, ..rounding.clone() }, f64::NAN), 4);
    }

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
