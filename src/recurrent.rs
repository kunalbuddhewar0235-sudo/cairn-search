//! Elastic Latent Recurrent Ranker inspired by NVIDIA Nemotron-Labs Dory 2.0.
//!
//! Instead of growing checkpoint size with extra layers, a single compact shared
//! recurrent refinement block (`R_θ`, < 2 KB on disk) runs `k ∈ {1, 2, 3, 4}` loops
//! per query-document pair:
//!   1. **Input Encoder (`I`)**: projects 12 ranking features into latent vector `h_in`.
//!   2. **Shared Recurrent Block (`R_θ`, repeated `k` times)**: re-injects `h_in` and
//!      loop conditioning `c_i = (i / k, k / 4)` at every step with gated residual
//!      updates and RMS normalization.
//!   3. **Output Head (`O`)**: emits a bounded score refinement `Δs(x; k) ∈ [-2.5, 2.5]`.
//!
//! Online pairwise logistic SGD updates the shared weights in-place whenever the
//! user clicks, dwells on, or rates search results — so accuracy improves continuously
//! while checkpoint memory stays constant.

pub const IN_DIM: usize = 12;
pub const LATENT_DIM: usize = 12;
pub const MIN_LOOPS: u8 = 1;
pub const MAX_LOOPS: u8 = 4;
pub const DEFAULT_LOOPS: u8 = 2;

/// Cached forward trace used for lightweight online backpropagation.
#[derive(Debug, Clone, Copy)]
pub struct LatentTrace {
    pub h_in: [f64; LATENT_DIM],
    pub h_prev: [f64; LATENT_DIM],
    pub h_final: [f64; LATENT_DIM],
    pub gate: [f64; LATENT_DIM],
    pub cand: [f64; LATENT_DIM],
    pub delta: f64,
    pub loops: u8,
}

/// Compact shared-weight looped residual ranker with elastic compute dial `k ∈ {1..=4}`.
#[derive(Debug, Clone)]
pub struct ElasticRecurrentRanker {
    pub loop_count: u8,
    /// Input encoder scale and bias (`I`).
    pub w_in: [f64; LATENT_DIM],
    pub b_in: [f64; LATENT_DIM],
    /// Shared recurrent hidden transition (`R_θ`).
    pub w_h: [[f64; LATENT_DIM]; LATENT_DIM],
    /// Input reinjection weight (`h_in -> z_i`).
    pub w_rein: [f64; LATENT_DIM],
    /// Loop conditioning weights (`c_i = [i/k, k/4]`).
    pub w_c0: [f64; LATENT_DIM],
    pub w_c1: [f64; LATENT_DIM],
    pub b_r: [f64; LATENT_DIM],
    /// Residual gate bias.
    pub b_gate: [f64; LATENT_DIM],
    /// Output head (`O`).
    pub w_out: [f64; LATENT_DIM],
    pub updates: u64,
}

impl Default for ElasticRecurrentRanker {
    fn default() -> Self {
        Self::new()
    }
}

impl ElasticRecurrentRanker {
    /// Initialize with small deterministic, symmetry-breaking weights centered near zero
    /// so day-1 search ordering stays faithful to BM25F/CTR until feedback arrives.
    pub fn new() -> Self {
        let mut w_h = [[0.0; LATENT_DIM]; LATENT_DIM];
        let mut w_in = [0.0; LATENT_DIM];
        let mut w_rein = [0.0; LATENT_DIM];
        let mut w_c0 = [0.0; LATENT_DIM];
        let mut w_c1 = [0.0; LATENT_DIM];
        let mut w_out = [0.0; LATENT_DIM];

        for i in 0..LATENT_DIM {
            w_in[i] = 0.55;
            w_rein[i] = 0.35;
            w_c0[i] = if i % 2 == 0 { 0.08 } else { -0.06 };
            w_c1[i] = if i % 3 == 0 { 0.05 } else { -0.04 };
            // Subtle positive prior aligned with normalized feature signal.
            w_out[i] = 0.02 * if i % 2 == 0 { 1.0 } else { -0.5 };
            for (j, cell) in w_h[i].iter_mut().enumerate() {
                if i == j {
                    *cell = 0.18;
                } else {
                    let sign = if (i + j) % 2 == 0 { 1.0 } else { -1.0 };
                    *cell = sign * 0.03;
                }
            }
        }

        Self {
            loop_count: DEFAULT_LOOPS,
            w_in,
            b_in: [0.0; LATENT_DIM],
            w_h,
            w_rein,
            w_c0,
            w_c1,
            b_r: [0.0; LATENT_DIM],
            b_gate: [0.15; LATENT_DIM],
            w_out,
            updates: 0,
        }
    }

    pub fn set_loops(&mut self, k: u8) {
        self.loop_count = k.clamp(MIN_LOOPS, MAX_LOOPS);
    }

    pub fn reset(&mut self) {
        let keep_k = self.loop_count;
        *self = Self::new();
        self.loop_count = keep_k;
    }

    /// Run `k` shared recurrent refinement steps and return `(score_delta, trace)`.
    pub fn forward(&self, features: &[f64; IN_DIM], loops: u8) -> (f64, LatentTrace) {
        let k = loops.clamp(MIN_LOOPS, MAX_LOOPS);
        let mut h_in = [0.0; LATENT_DIM];
        for i in 0..LATENT_DIM {
            let x = features[i].clamp(-4.0, 4.0);
            h_in[i] = (self.w_in[i] * x + self.b_in[i]).tanh();
        }
        let mut h = h_in;
        let mut h_prev = h;
        let mut gate = [0.5; LATENT_DIM];
        let mut cand = [0.0; LATENT_DIM];

        let kf = k as f64;
        let c1 = kf / (MAX_LOOPS as f64);

        for step in 1..=k {
            h_prev = h;
            let c0 = (step as f64) / kf;
            let mut next = [0.0; LATENT_DIM];
            for i in 0..LATENT_DIM {
                let mut acc = self.b_r[i]
                    + self.w_rein[i] * h_in[i]
                    + self.w_c0[i] * c0
                    + self.w_c1[i] * c1;
                let row = &self.w_h[i];
                for j in 0..LATENT_DIM {
                    acc += row[j] * h_prev[j];
                }
                let z = acc.tanh();
                let g = sigmoid(self.b_gate[i] + 0.35 * (h_prev[i] * h_in[i]));
                cand[i] = z;
                gate[i] = g;
                next[i] = h_prev[i] + g * z;
            }
            h = rms_norm(next);
        }

        let mut raw_out = 0.0;
        for i in 0..LATENT_DIM {
            raw_out += self.w_out[i] * h[i];
        }
        let delta = (raw_out * 0.65).clamp(-2.5, 2.5);
        let safe_delta = if delta.is_finite() { delta } else { 0.0 };

        (
            safe_delta,
            LatentTrace {
                h_in,
                h_prev,
                h_final: h,
                gate,
                cand,
                delta: safe_delta,
                loops: k,
            },
        )
    }

    /// Convenience scoring wrapper using the configured elastic loop count.
    pub fn refine(&self, features: &[f64; IN_DIM]) -> f64 {
        self.forward(features, self.loop_count).0
    }

    /// Pairwise online logistic SGD update through the shared recurrent block & output head.
    pub fn train_pair(
        &mut self,
        winner: &[f64; IN_DIM],
        loser: &[f64; IN_DIM],
        lr: f64,
        l2_reg: f64,
    ) {
        let safe_lr = lr.clamp(0.001, 0.25);
        let (s_pos, tr_pos) = self.forward(winner, self.loop_count);
        let (s_neg, tr_neg) = self.forward(loser, self.loop_count);
        let margin = (s_pos - s_neg).clamp(-12.0, 12.0);
        // Gradient of -log(sigmoid(s_pos - s_neg)) = (sigmoid(margin) - 1) -> step magnitude (1 - p)
        let grad = (1.0 - sigmoid(margin)).clamp(0.0, 1.0);
        if grad < 1e-4 {
            return;
        }
        let decay = 1.0 - (safe_lr * l2_reg).clamp(0.0, 0.05);
        let scale = safe_lr * grad * 0.65;

        for i in 0..LATENT_DIM {
            let dh_pos = self.w_out[i] * scale;
            let dh_neg = -self.w_out[i] * scale;

            // Update output head O
            let dw_out = scale * (tr_pos.h_final[i] - tr_neg.h_final[i]);
            self.w_out[i] = (self.w_out[i] * decay + dw_out).clamp(-2.5, 2.5);

            // Backprop one step into shared recurrent block R_θ
            let dz_pos = dh_pos * tr_pos.gate[i] * (1.0 - tr_pos.cand[i] * tr_pos.cand[i]);
            let dz_neg = dh_neg * tr_neg.gate[i] * (1.0 - tr_neg.cand[i] * tr_neg.cand[i]);
            let dz = dz_pos + dz_neg;

            self.b_r[i] = (self.b_r[i] * decay + dz).clamp(-1.5, 1.5);
            self.w_rein[i] = (self.w_rein[i] * decay
                + (dz_pos * tr_pos.h_in[i] + dz_neg * tr_neg.h_in[i]))
                .clamp(-1.5, 1.5);
            let dg = dh_pos * tr_pos.cand[i] * tr_pos.gate[i] * (1.0 - tr_pos.gate[i])
                + dh_neg * tr_neg.cand[i] * tr_neg.gate[i] * (1.0 - tr_neg.gate[i]);
            self.b_gate[i] = (self.b_gate[i] + dg).clamp(-2.0, 2.0);

            for j in 0..LATENT_DIM {
                let dwh = dz_pos * tr_pos.h_prev[j] + dz_neg * tr_neg.h_prev[j];
                self.w_h[i][j] = (self.w_h[i][j] * decay + dwh).clamp(-1.2, 1.2);
            }
        }
        self.updates = self.updates.saturating_add(1);
    }

    /// Flat parameter vector count used by binary persistence (`storage.rs`).
    pub fn write_to_bytes(&self, out: &mut Vec<u8>) {
        out.push(self.loop_count);
        out.extend_from_slice(&self.updates.to_le_bytes());
        for arr in [
            &self.w_in,
            &self.b_in,
            &self.w_rein,
            &self.w_c0,
            &self.w_c1,
            &self.b_r,
            &self.b_gate,
            &self.w_out,
        ] {
            for &v in arr {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        for row in &self.w_h {
            for &v in row {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
    }

    pub fn byte_len() -> usize {
        1 + 8 + (8 * LATENT_DIM + LATENT_DIM * LATENT_DIM) * 8
    }

    pub fn read_from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() != Self::byte_len() {
            return Err("invalid ElasticRecurrentRanker byte length".to_string());
        }
        let mut pos = 0;
        let loop_count = bytes[pos].clamp(MIN_LOOPS, MAX_LOOPS);
        pos += 1;
        let updates = u64::from_le_bytes(bytes[pos..pos + 8].try_into().unwrap());
        pos += 8;

        let mut read_vec = || -> Result<[f64; LATENT_DIM], String> {
            let mut a = [0.0; LATENT_DIM];
            for slot in &mut a {
                let v = f64::from_le_bytes(bytes[pos..pos + 8].try_into().unwrap());
                pos += 8;
                if !v.is_finite() {
                    return Err("non-finite recurrent weight".to_string());
                }
                *slot = v;
            }
            Ok(a)
        };

        let w_in = read_vec()?;
        let b_in = read_vec()?;
        let w_rein = read_vec()?;
        let w_c0 = read_vec()?;
        let w_c1 = read_vec()?;
        let b_r = read_vec()?;
        let b_gate = read_vec()?;
        let w_out = read_vec()?;
        let mut w_h = [[0.0; LATENT_DIM]; LATENT_DIM];
        for row in &mut w_h {
            *row = read_vec()?;
        }

        Ok(Self {
            loop_count,
            w_in,
            b_in,
            w_h,
            w_rein,
            w_c0,
            w_c1,
            b_r,
            b_gate,
            w_out,
            updates,
        })
    }
}

fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

fn rms_norm(v: [f64; LATENT_DIM]) -> [f64; LATENT_DIM] {
    let mean_sq: f64 = v.iter().map(|x| x * x).sum::<f64>() / (LATENT_DIM as f64);
    let inv = 1.0 / (mean_sq + 1e-6).sqrt();
    let mut out = [0.0; LATENT_DIM];
    for i in 0..LATENT_DIM {
        out[i] = (v[i] * inv).clamp(-3.0, 3.0);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn elastic_loops_run_and_learn_online_with_fixed_size() {
        let mut model = ElasticRecurrentRanker::new();
        let good = [0.9, 0.8, 1.0, 0.6, 0.7, 0.8, 0.7, 0.9, 0.8, 0.7, 0.6, 0.2];
        let bad = [0.2, 0.1, 0.0, 0.0, 0.2, 0.0, 0.1, 0.1, 0.2, 0.0, 0.1, 0.1];

        let s1 = model.forward(&good, 1).0;
        let s4 = model.forward(&good, 4).0;
        assert!(s1.is_finite() && s4.is_finite());
        assert!((s4 - s1).abs() > 1e-6, "loop depth conditioning should refine latent score");

        let before = model.refine(&good) - model.refine(&bad);
        for _ in 0..25 {
            model.train_pair(&good, &bad, 0.08, 0.001);
        }
        let after = model.refine(&good) - model.refine(&bad);
        assert!(after > before, "expected margin to improve: {before} -> {after}");
        assert_eq!(model.updates, 25);

        model.set_loops(3);
        let mut buf = Vec::new();
        model.write_to_bytes(&mut buf);
        assert_eq!(buf.len(), ElasticRecurrentRanker::byte_len());
        let restored = ElasticRecurrentRanker::read_from_bytes(&buf).unwrap();
        assert_eq!(restored.loop_count, 3);
        assert_eq!(restored.updates, 25);
        assert!((restored.refine(&good) - model.refine(&good)).abs() < 1e-12);
    }
}
