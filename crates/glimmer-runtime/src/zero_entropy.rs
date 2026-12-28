//! Exact Zero Entropy Speculation (arXiv:2612.25280, Algorithm 1).
//! A counter-based random tape shared by ordinary decoding, drafting and verification.
//! The seed is per request. No mutable cursor depends on the order of speculative work.

use crate::init_rng_state;

pub fn enabled() -> bool {
    std::env::var("GLIMMER_ZE").is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
}

#[derive(Clone, Copy, Debug)]
pub struct Race {
    pub seed: u64,
    pub position: usize,
}

impl Race {
    #[inline]
    fn score(self, offset: usize, token: u32, weight: f32) -> f64 {
        // Unique counter within a request (context < 2^32). Hash the seed separately
        // so neighbouring requests do not consume shifted copies of the same tape.
        let counter = (((self.position + offset) as u64) << 32) | u64::from(token);
        let bits = init_rng_state(init_rng_state(self.seed) ^ counter);
        // 52 bits plus half a bin keeps both endpoints out after rounding to f64.
        let u = ((bits >> 12) as f64 + 0.5) / (1u64 << 52) as f64;
        f64::from(weight) / -u.ln()
    }

    pub(crate) fn draw(self, offset: usize, distribution: &[(u32, f32)]) -> u32 {
        let mut winner = (distribution[0].0, 0.0);
        for &(id, p) in distribution {
            if p <= 0.0 { continue; }
            let score = self.score(offset, id, p);
            if score > winner.1 || (score == winner.1 && id < winner.0) {
                winner = (id, score);
            }
        }
        winner.0
    }

    // Transform the entire local proposal support BEFORE truncating to branch width.
    // Beta = 0.25. Both the cap and the global frontier operate on these weights.
    pub(crate) fn transform(self, depth: usize, ids: &[u32], weights: &mut [f32]) {
        let mut sum = 0.0;
        for (&id, w) in ids.iter().zip(weights.iter_mut()) {
            *w = self.score(depth, id, *w).sqrt().sqrt() as f32;
            sum += *w;
        }
        if sum > 0.0 {
            for w in weights { *w /= sum; }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_race_is_order_independent_and_categorical() {
        let mut count = 0;
        for seed in 0..50_000 {
            let r = Race { seed, position: 3 };
            let token = r.draw(2, &[(14, 0.75), (71, 0.25), (2, 0.0)]);
            let next = Race { position: 5, ..r };
            assert_eq!(token, next.draw(0, &[(71, 0.25), (14, 0.75)]));
            let mut weights = [0.75, 0.25, 0.0];
            r.transform(2, &[14, 71, 2], &mut weights);
            assert!((weights.iter().sum::<f32>() - 1.0).abs() < 1e-6);
            assert_eq!(weights[2], 0.0);
            assert_eq!(token, if weights[0] > weights[1] { 14 } else { 71 });
            count += usize::from(token == 14);
        }
        assert!(count.abs_diff(37_500) < 500);
    }
}
