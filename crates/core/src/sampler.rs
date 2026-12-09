//! Token sampling (greedy, temperature, top-k, top-p, min-p, repeat/presence/
//! frequency penalties, logit bias) and top-N probability extraction for
//! `llama-server` compatibility.

use std::cmp::Ordering;
use std::collections::HashMap;

/// Minimal deterministic PRNG (splitmix64 + xorshift64*) so sampling requires
/// zero extra crate dependencies.
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn from_seed(seed: u64) -> Self {
        let s = splitmix64(seed);
        Self {
            state: if s == 0 { 0x9e37_79b9_7f4a_7c15 } else { s },
        }
    }

    pub fn from_entropy() -> Self {
        use std::time::{SystemTime, UNIX_EPOCH};
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos() as u64);
        let addr = (&nanos as *const u64) as u64;
        Self::from_seed(nanos ^ addr.rotate_left(17))
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    /// Uniform float in `[0.0, 1.0)`.
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / ((1u32 << 24) as f32))
    }
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[derive(Clone, Debug)]
pub struct SamplerConfig {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub repeat_penalty: f32,
    pub repeat_last_n: usize,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    /// Per-token additive bias. Use `f32::NEG_INFINITY` to ban a token.
    pub logit_bias: Vec<(u32, f32)>,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_k: 40,
            top_p: 0.95,
            min_p: 0.05,
            repeat_penalty: 1.0,
            repeat_last_n: 64,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            logit_bias: Vec::new(),
        }
    }
}

/// Top candidate `(token_id, probability)` pair.
#[derive(Clone, Debug)]
pub struct TokenProb {
    pub id: u32,
    pub prob: f32,
}

/// Samples the next token ID from `logits` and optionally extracts the top
/// `n_probs` normalized probabilities (computed after penalties, logit bias,
/// and temperature, matching `llama.cpp`'s `completion_probabilities`).
pub fn sample_token(
    logits: &[f32],
    history: &[u32],
    cfg: &SamplerConfig,
    rng: &mut Rng,
    n_probs: usize,
) -> (u32, Vec<TokenProb>) {
    assert!(!logits.is_empty(), "logits must not be empty");

    let has_repeat = (cfg.repeat_penalty - 1.0).abs() > 1e-6;
    let has_presence = cfg.presence_penalty.abs() > 1e-6;
    let has_frequency = cfg.frequency_penalty.abs() > 1e-6;
    let has_penalty = (has_repeat || has_presence || has_frequency) && cfg.repeat_last_n > 0;
    let has_bias = !cfg.logit_bias.is_empty();
    let greedy = cfg.temperature <= 0.0;

    // Fast path: pure greedy without penalties, logit bias, or probability logging.
    if greedy && !has_penalty && !has_bias && n_probs == 0 {
        let (best_id, _) = crate::model::argmax_with_max(logits);
        return (best_id as u32, Vec::new());
    }

    let mut adjusted = logits.to_vec();

    // 1. Repetition / presence / frequency penalties over the trailing window.
    if has_penalty {
        let start = history.len().saturating_sub(cfg.repeat_last_n);
        let window = &history[start..];
        let mut counts: HashMap<u32, u32> = HashMap::with_capacity(window.len().min(64));
        for &tok in window {
            *counts.entry(tok).or_insert(0) += 1;
        }
        for (tok, count) in counts {
            if let Some(v) = adjusted.get_mut(tok as usize) {
                if has_repeat {
                    if *v > 0.0 {
                        *v /= cfg.repeat_penalty;
                    } else {
                        *v *= cfg.repeat_penalty;
                    }
                }
                if has_frequency {
                    *v -= cfg.frequency_penalty * (count as f32);
                }
                if has_presence {
                    *v -= cfg.presence_penalty;
                }
            }
        }
    }

    // 2. Per-token logit bias (including -inf token bans).
    if has_bias {
        for &(tok, bias) in &cfg.logit_bias {
            if let Some(v) = adjusted.get_mut(tok as usize) {
                if bias == f32::NEG_INFINITY {
                    *v = f32::NEG_INFINITY;
                } else {
                    *v += bias;
                }
            }
        }
    }

    if greedy {
        let mut best_id = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &v) in adjusted.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_id = i;
            }
        }
        let probs = if n_probs > 0 {
            top_n_probs(&adjusted, 1.0, n_probs)
        } else {
            Vec::new()
        };
        return (best_id as u32, probs);
    }

    let inv_temp = 1.0 / cfg.temperature.max(1e-6);
    let mut pairs: Vec<(u32, f32)> = adjusted
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let scaled = if v.is_finite() { v * inv_temp } else { v };
            (i as u32, scaled)
        })
        .collect();

    let k = if cfg.top_k > 0 && cfg.top_k < pairs.len() {
        cfg.top_k
    } else {
        pairs.len()
    };
    let sort_len = k.max(n_probs).min(pairs.len());
    if sort_len < pairs.len() {
        pairs.select_nth_unstable_by(sort_len - 1, cmp_desc);
        pairs[..sort_len].sort_unstable_by(cmp_desc);
    } else {
        pairs.sort_unstable_by(cmp_desc);
    }

    let full_probs = if n_probs > 0 {
        let max_l = pairs[0].1;
        if max_l.is_finite() {
            let sum: f64 = adjusted
                .iter()
                .map(|&v| {
                    if v.is_finite() {
                        ((v * inv_temp - max_l) as f64).exp()
                    } else {
                        0.0
                    }
                })
                .sum();
            let inv_sum = if sum > 0.0 { 1.0 / sum } else { 0.0 };
            pairs
                .iter()
                .take(n_probs)
                .map(|&(id, l)| TokenProb {
                    id,
                    prob: if l.is_finite() {
                        (((l - max_l) as f64).exp() * inv_sum) as f32
                    } else {
                        0.0
                    },
                })
                .collect()
        } else {
            Vec::new()
        }
    } else {
        Vec::new()
    };

    pairs.truncate(k);

    let max_l = pairs[0].1;
    if !max_l.is_finite() {
        return (pairs[0].0, full_probs);
    }
    let mut weights: Vec<f32> = pairs
        .iter()
        .map(|&(_, l)| if l.is_finite() { (l - max_l).exp() } else { 0.0 })
        .collect();
    let mut sum: f32 = weights.iter().sum();
    if sum <= 0.0 || !sum.is_finite() {
        return (pairs[0].0, full_probs);
    }

    if cfg.min_p > 0.0 && cfg.min_p < 1.0 {
        let threshold = weights[0] * cfg.min_p;
        let keep = weights
            .iter()
            .take_while(|&&w| w >= threshold)
            .count()
            .max(1);
        pairs.truncate(keep);
        weights.truncate(keep);
        sum = weights.iter().sum();
    }

    if cfg.top_p > 0.0 && cfg.top_p < 1.0 && pairs.len() > 1 {
        let cutoff = sum * cfg.top_p;
        let mut acc = 0.0f32;
        let mut keep = 0usize;
        for &w in &weights {
            acc += w;
            keep += 1;
            if acc >= cutoff {
                break;
            }
        }
        keep = keep.max(1);
        pairs.truncate(keep);
        weights.truncate(keep);
        sum = acc;
    }

    let r = rng.next_f32() * sum;
    let mut acc = 0.0f32;
    let mut chosen = pairs[0].0;
    for (&(id, _), &w) in pairs.iter().zip(&weights) {
        acc += w;
        if r <= acc {
            chosen = id;
            break;
        }
    }
    (chosen, full_probs)
}

fn cmp_desc(a: &(u32, f32), b: &(u32, f32)) -> Ordering {
    b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
}

fn top_n_probs(logits: &[f32], inv_temp: f32, n: usize) -> Vec<TokenProb> {
    let n = n.min(logits.len());
    if n == 0 {
        return Vec::new();
    }
    let mut pairs: Vec<(u32, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let scaled = if v.is_finite() { v * inv_temp } else { v };
            (i as u32, scaled)
        })
        .collect();
    if n < pairs.len() {
        pairs.select_nth_unstable_by(n - 1, cmp_desc);
        pairs[..n].sort_unstable_by(cmp_desc);
    } else {
        pairs.sort_unstable_by(cmp_desc);
    }
    let max_l = pairs[0].1;
    if !max_l.is_finite() {
        return Vec::new();
    }
    let sum: f64 = logits
        .iter()
        .map(|&v| {
            if v.is_finite() {
                ((v * inv_temp - max_l) as f64).exp()
            } else {
                0.0
            }
        })
        .sum();
    let inv_sum = if sum > 0.0 { 1.0 / sum } else { 0.0 };
    pairs
        .into_iter()
        .take(n)
        .map(|(id, l)| TokenProb {
            id,
            prob: if l.is_finite() {
                (((l - max_l) as f64).exp() * inv_sum) as f32
            } else {
                0.0
            },
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_picks_argmax() {
        let logits = [0.1, 2.5, -1.0, 2.4];
        let mut rng = Rng::from_seed(42);
        let (tok, probs) = sample_token(&logits, &[], &SamplerConfig::default(), &mut rng, 2);
        assert_eq!(tok, 1);
        assert_eq!(probs.len(), 2);
        assert_eq!(probs[0].id, 1);
        assert_eq!(probs[1].id, 3);
        assert!(probs[0].prob > probs[1].prob);
    }

    #[test]
    fn repeat_penalty_suppresses_recent_token() {
        let logits = [1.0, 1.2, 0.0];
        let cfg = SamplerConfig {
            temperature: 0.0,
            repeat_penalty: 1.5,
            repeat_last_n: 8,
            ..Default::default()
        };
        let mut rng = Rng::from_seed(1);
        let (tok, _) = sample_token(&logits, &[1], &cfg, &mut rng, 0);
        assert_eq!(tok, 0);
    }

    #[test]
    fn presence_and_frequency_penalties_scale_with_count() {
        // Token 1 appeared 3 times, token 0 appeared 1 time.
        // frequency_penalty = 0.5: token 0 -> 2.0 - 0.5 = 1.5, token 1 -> 2.8 - 1.5 = 1.3.
        let logits = [2.0, 2.8, 1.0];
        let cfg = SamplerConfig {
            temperature: 0.0,
            frequency_penalty: 0.5,
            presence_penalty: 0.0,
            repeat_last_n: 16,
            ..Default::default()
        };
        let mut rng = Rng::from_seed(1);
        let (tok, _) = sample_token(&logits, &[0, 1, 1, 1], &cfg, &mut rng, 0);
        assert_eq!(tok, 0);

        // presence_penalty = 2.0 penalizes both 0 (0.0) and 1 (0.8), so unseen token 2 (1.0) wins.
        let cfg2 = SamplerConfig {
            temperature: 0.0,
            presence_penalty: 2.0,
            repeat_last_n: 16,
            ..Default::default()
        };
        let (tok2, _) = sample_token(&logits, &[0, 1], &cfg2, &mut rng, 0);
        assert_eq!(tok2, 2);
    }

    #[test]
    fn logit_bias_boosts_and_bans_tokens() {
        let logits = [0.0, 5.0, 1.0];
        let cfg = SamplerConfig {
            temperature: 0.0,
            logit_bias: vec![(1, f32::NEG_INFINITY), (0, 2.0)],
            ..Default::default()
        };
        let mut rng = Rng::from_seed(1);
        let (tok, probs) = sample_token(&logits, &[], &cfg, &mut rng, 3);
        assert_eq!(tok, 0);
        assert_eq!(probs[0].id, 0);
        assert_eq!(probs[2].id, 1);
        assert_eq!(probs[2].prob, 0.0);
    }

    #[test]
    fn deterministic_sampling_with_seed() {
        let logits = [1.0, 1.1, 1.2, 0.9, 0.8];
        let cfg = SamplerConfig {
            temperature: 0.8,
            top_k: 4,
            top_p: 0.9,
            min_p: 0.0,
            repeat_penalty: 1.0,
            repeat_last_n: 0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            logit_bias: Vec::new(),
        };
        let mut r1 = Rng::from_seed(12345);
        let mut r2 = Rng::from_seed(12345);
        for _ in 0..16 {
            let (a, _) = sample_token(&logits, &[], &cfg, &mut r1, 0);
            let (b, _) = sample_token(&logits, &[], &cfg, &mut r2, 0);
            assert_eq!(a, b);
        }
    }
}
