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
/// Hard bound ensuring recurrent refinement never overpowers lexical BM25F relevance.
pub const MAX_RECURRENT_DELTA: f64 = 0.75;
const OUT_SCALE: f64 = 0.45;

/// Cached full forward trace across all `k ∈ {1..=4}` steps for exact BPTT.
#[derive(Debug, Clone, Copy)]
pub struct LatentTrace {
    pub x_clamped: [f64; IN_DIM],
    pub h_in: [f64; LATENT_DIM],
    pub h_states: [[f64; LATENT_DIM]; MAX_LOOPS as usize + 1],
    pub pre_norm: [[f64; LATENT_DIM]; MAX_LOOPS as usize],
    pub rms_inv: [f64; MAX_LOOPS as usize],
    pub gates: [[f64; LATENT_DIM]; MAX_LOOPS as usize],
    pub cands: [[f64; LATENT_DIM]; MAX_LOOPS as usize],
    pub c0_vals: [f64; MAX_LOOPS as usize],
    pub c1: f64,
    pub raw_out: f64,
    pub delta: f64,
    pub loops: u8,
}

#[derive(Debug, Clone, Copy)]
struct RankerGrads {
    w_in: [f64; LATENT_DIM],
    b_in: [f64; LATENT_DIM],
    w_h: [[f64; LATENT_DIM]; LATENT_DIM],
    w_rein: [f64; LATENT_DIM],
    w_c0: [f64; LATENT_DIM],
    w_c1: [f64; LATENT_DIM],
    b_r: [f64; LATENT_DIM],
    b_gate: [f64; LATENT_DIM],
    w_out: [f64; LATENT_DIM],
}

impl RankerGrads {
    fn zeros() -> Self {
        Self {
            w_in: [0.0; LATENT_DIM],
            b_in: [0.0; LATENT_DIM],
            w_h: [[0.0; LATENT_DIM]; LATENT_DIM],
            w_rein: [0.0; LATENT_DIM],
            w_c0: [0.0; LATENT_DIM],
            w_c1: [0.0; LATENT_DIM],
            b_r: [0.0; LATENT_DIM],
            b_gate: [0.0; LATENT_DIM],
            w_out: [0.0; LATENT_DIM],
        }
    }

    fn l2_norm(&self) -> f64 {
        let mut s = 0.0;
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
                s += v * v;
            }
        }
        for row in &self.w_h {
            for &v in row {
                s += v * v;
            }
        }
        s.sqrt()
    }

    fn scale(&mut self, factor: f64) {
        for arr in [
            &mut self.w_in,
            &mut self.b_in,
            &mut self.w_rein,
            &mut self.w_c0,
            &mut self.w_c1,
            &mut self.b_r,
            &mut self.b_gate,
            &mut self.w_out,
        ] {
            for v in arr {
                *v *= factor;
            }
        }
        for row in &mut self.w_h {
            for v in row {
                *v *= factor;
            }
        }
    }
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

    /// Run `k` shared recurrent refinement steps and return `(score_delta, full_trace)`.
    pub fn forward(&self, features: &[f64; IN_DIM], loops: u8) -> (f64, LatentTrace) {
        let k = loops.clamp(MIN_LOOPS, MAX_LOOPS);
        let mut x_clamped = [0.0; IN_DIM];
        let mut h_in = [0.0; LATENT_DIM];
        for i in 0..LATENT_DIM {
            let x = features[i].clamp(-4.0, 4.0);
            x_clamped[i] = x;
            h_in[i] = (self.w_in[i] * x + self.b_in[i]).tanh();
        }
        let mut h_states = [[0.0; LATENT_DIM]; MAX_LOOPS as usize + 1];
        let mut pre_norm = [[0.0; LATENT_DIM]; MAX_LOOPS as usize];
        let mut rms_inv = [1.0; MAX_LOOPS as usize];
        let mut gates = [[0.0; LATENT_DIM]; MAX_LOOPS as usize];
        let mut cands = [[0.0; LATENT_DIM]; MAX_LOOPS as usize];
        let mut c0_vals = [0.0; MAX_LOOPS as usize];

        h_states[0] = h_in;
        let kf = k as f64;
        let c1 = kf / (MAX_LOOPS as f64);

        for t in 0..(k as usize) {
            let h_prev = h_states[t];
            let c0 = ((t + 1) as f64) / kf;
            c0_vals[t] = c0;
            let mut next = [0.0; LATENT_DIM];
            for i in 0..LATENT_DIM {
                let mut acc =
                    self.b_r[i] + self.w_rein[i] * h_in[i] + self.w_c0[i] * c0 + self.w_c1[i] * c1;
                let row = &self.w_h[i];
                for j in 0..LATENT_DIM {
                    acc += row[j] * h_prev[j];
                }
                let z = acc.tanh();
                let g = sigmoid(self.b_gate[i] + 0.35 * (h_prev[i] * h_in[i]));
                cands[t][i] = z;
                gates[t][i] = g;
                next[i] = h_prev[i] + g * z;
            }
            pre_norm[t] = next;
            let (normed, inv) = rms_norm_with_inv(next);
            rms_inv[t] = inv;
            h_states[t + 1] = normed;
        }

        let h_final = h_states[k as usize];
        let mut raw_out = 0.0;
        for i in 0..LATENT_DIM {
            raw_out += self.w_out[i] * h_final[i];
        }
        let delta = (raw_out * OUT_SCALE).clamp(-MAX_RECURRENT_DELTA, MAX_RECURRENT_DELTA);
        let safe_delta = if delta.is_finite() { delta } else { 0.0 };

        (
            safe_delta,
            LatentTrace {
                x_clamped,
                h_in,
                h_states,
                pre_norm,
                rms_inv,
                gates,
                cands,
                c0_vals,
                c1,
                raw_out,
                delta: safe_delta,
                loops: k,
            },
        )
    }

    /// Query-conditioned inference: gates the bounded recurrent delta by original-query
    /// lexical coverage so weak/partial hits can never be elevated above strong matches.
    pub fn forward_conditioned(
        &self,
        features: &[f64; IN_DIM],
        loops: u8,
        lexical_coverage: f64,
    ) -> (f64, LatentTrace) {
        let (raw_delta, mut tr) = self.forward(features, loops);
        let gate = lexical_coverage.clamp(0.15, 1.0);
        let cond = (raw_delta * gate).clamp(-MAX_RECURRENT_DELTA, MAX_RECURRENT_DELTA);
        tr.delta = cond;
        (cond, tr)
    }

    /// Return `false` if any recurrent parameter became non-finite or exploded past safe bounds.
    pub fn is_healthy(&self) -> bool {
        let ok_arr =
            |a: &[f64; LATENT_DIM], lim: f64| a.iter().all(|v| v.is_finite() && v.abs() <= lim);
        ok_arr(&self.w_in, 2.6)
            && ok_arr(&self.b_in, 1.6)
            && ok_arr(&self.w_rein, 1.6)
            && ok_arr(&self.w_c0, 1.1)
            && ok_arr(&self.w_c1, 1.1)
            && ok_arr(&self.b_r, 1.6)
            && ok_arr(&self.b_gate, 2.1)
            && ok_arr(&self.w_out, 2.6)
            && self.w_h.iter().all(|r| ok_arr(r, 1.3))
    }

    /// Snapshot parameters for safe rollback after poor-quality updates.
    pub fn save_checkpoint(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(Self::byte_len());
        self.write_to_bytes(&mut buf);
        buf
    }

    /// Restore parameters from a previously captured checkpoint.
    pub fn restore_checkpoint(&mut self, bytes: &[u8]) -> Result<(), String> {
        let restored = Self::read_from_bytes(bytes)?;
        *self = restored;
        Ok(())
    }

    /// Convenience scoring wrapper using the configured elastic loop count.
    pub fn refine(&self, features: &[f64; IN_DIM]) -> f64 {
        self.forward(features, self.loop_count).0
    }

    /// Accumulate exact BPTT gradients of `score_delta` (scaled by `d_delta`) across all `k` loops.
    fn bptt_accumulate(&self, tr: &LatentTrace, d_delta: f64, g: &mut RankerGrads) {
        let k = tr.loops as usize;
        // Respect output clamp saturation cleanly.
        let unclipped = tr.raw_out * OUT_SCALE;
        if !(-MAX_RECURRENT_DELTA..=MAX_RECURRENT_DELTA).contains(&unclipped) {
            return;
        }
        let d_raw = d_delta * OUT_SCALE;
        let h_final = tr.h_states[k];
        let mut dh = [0.0; LATENT_DIM];
        for i in 0..LATENT_DIM {
            g.w_out[i] += d_raw * h_final[i];
            dh[i] = d_raw * self.w_out[i];
        }

        let mut dh_in = [0.0; LATENT_DIM];
        for t in (0..k).rev() {
            let h_prev = tr.h_states[t];
            let inv = tr.rms_inv[t];
            let mut dy = [0.0; LATENT_DIM];
            let mut y_unclamped = [0.0; LATENT_DIM];
            let mut dot_dy_y = 0.0;
            for i in 0..LATENT_DIM {
                let raw_y = tr.pre_norm[t][i] * inv;
                y_unclamped[i] = raw_y;
                if (-3.0..=3.0).contains(&raw_y) {
                    dy[i] = dh[i];
                    dot_dy_y += dy[i] * raw_y;
                }
            }
            let mean_dot = dot_dy_y / (LATENT_DIM as f64);

            let mut dh_prev = [0.0; LATENT_DIM];
            let c0 = tr.c0_vals[t];
            let c1 = tr.c1;
            for i in 0..LATENT_DIM {
                let d_next = inv * (dy[i] - y_unclamped[i] * mean_dot);
                let z = tr.cands[t][i];
                let gate = tr.gates[t][i];
                dh_prev[i] += d_next;

                let dz = d_next * gate * (1.0 - z * z);
                let dg_pre = d_next * z * gate * (1.0 - gate);

                g.b_r[i] += dz;
                g.w_rein[i] += dz * tr.h_in[i];
                dh_in[i] += dz * self.w_rein[i];
                g.w_c0[i] += dz * c0;
                g.w_c1[i] += dz * c1;

                g.b_gate[i] += dg_pre;
                dh_prev[i] += dg_pre * 0.35 * tr.h_in[i];
                dh_in[i] += dg_pre * 0.35 * h_prev[i];

                let row = &mut g.w_h[i];
                let w_row = &self.w_h[i];
                for j in 0..LATENT_DIM {
                    row[j] += dz * h_prev[j];
                    dh_prev[j] += dz * w_row[j];
                }
            }
            dh = dh_prev;
        }

        // Backprop `h_states[0] = h_in = tanh(w_in * x + b_in)` into the input encoder.
        for i in 0..LATENT_DIM {
            let d_in = (dh[i] + dh_in[i]) * (1.0 - tr.h_in[i] * tr.h_in[i]);
            g.w_in[i] += d_in * tr.x_clamped[i];
            g.b_in[i] += d_in;
        }
    }

    /// Pairwise online logistic SGD update using full BPTT across all `k` recurrent loops.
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
        // Gradient of log(sigmoid(s_pos - s_neg)) wrt margin is (1 - sigmoid(margin)).
        let grad = (1.0 - sigmoid(margin)).clamp(0.0, 1.0);
        if grad < 1e-4 {
            return;
        }

        let mut grads = RankerGrads::zeros();
        self.bptt_accumulate(&tr_pos, grad, &mut grads);
        self.bptt_accumulate(&tr_neg, -grad, &mut grads);

        let norm = grads.l2_norm();
        if !norm.is_finite() || norm == 0.0 {
            return;
        }
        const MAX_GRAD_NORM: f64 = 5.0;
        if norm > MAX_GRAD_NORM {
            grads.scale(MAX_GRAD_NORM / norm);
        }

        let decay = 1.0 - (safe_lr * l2_reg).clamp(0.0, 0.05);
        for i in 0..LATENT_DIM {
            self.w_in[i] = (self.w_in[i] * decay + safe_lr * grads.w_in[i]).clamp(-2.5, 2.5);
            self.b_in[i] = (self.b_in[i] * decay + safe_lr * grads.b_in[i]).clamp(-1.5, 1.5);
            self.w_rein[i] = (self.w_rein[i] * decay + safe_lr * grads.w_rein[i]).clamp(-1.5, 1.5);
            self.w_c0[i] = (self.w_c0[i] * decay + safe_lr * grads.w_c0[i]).clamp(-1.0, 1.0);
            self.w_c1[i] = (self.w_c1[i] * decay + safe_lr * grads.w_c1[i]).clamp(-1.0, 1.0);
            self.b_r[i] = (self.b_r[i] * decay + safe_lr * grads.b_r[i]).clamp(-1.5, 1.5);
            self.b_gate[i] = (self.b_gate[i] + safe_lr * grads.b_gate[i]).clamp(-2.0, 2.0);
            self.w_out[i] = (self.w_out[i] * decay + safe_lr * grads.w_out[i]).clamp(-2.5, 2.5);
            for j in 0..LATENT_DIM {
                self.w_h[i][j] =
                    (self.w_h[i][j] * decay + safe_lr * grads.w_h[i][j]).clamp(-1.2, 1.2);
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

fn rms_norm_with_inv(v: [f64; LATENT_DIM]) -> ([f64; LATENT_DIM], f64) {
    let mean_sq: f64 = v.iter().map(|x| x * x).sum::<f64>() / (LATENT_DIM as f64);
    let inv = 1.0 / (mean_sq + 1e-6).sqrt();
    let mut out = [0.0; LATENT_DIM];
    for i in 0..LATENT_DIM {
        out[i] = (v[i] * inv).clamp(-3.0, 3.0);
    }
    (out, inv)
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
        assert!(
            (s4 - s1).abs() > 1e-6,
            "loop depth conditioning should refine latent score"
        );

        let before = model.refine(&good) - model.refine(&bad);
        for _ in 0..25 {
            model.train_pair(&good, &bad, 0.08, 0.001);
        }
        let after = model.refine(&good) - model.refine(&bad);
        assert!(
            after > before,
            "expected margin to improve: {before} -> {after}"
        );
        assert!(
            model.refine(&good).abs() <= MAX_RECURRENT_DELTA + 1e-12
                && model.refine(&bad).abs() <= MAX_RECURRENT_DELTA + 1e-12,
            "recurrent delta must remain tightly bounded"
        );
        assert!(model.updates >= 1 && model.updates <= 25);
        let trained_updates = model.updates;

        model.set_loops(3);
        let mut buf = Vec::new();
        model.write_to_bytes(&mut buf);
        assert_eq!(buf.len(), ElasticRecurrentRanker::byte_len());
        let restored = ElasticRecurrentRanker::read_from_bytes(&buf).unwrap();
        assert_eq!(restored.loop_count, 3);
        assert_eq!(restored.updates, trained_updates);
        assert!((restored.refine(&good) - model.refine(&good)).abs() < 1e-12);
    }

    #[test]
    fn bptt_matches_finite_differences_across_all_loop_depths() {
        let x = [0.7, -0.2, 0.9, 0.3, 0.6, 0.8, -0.4, 0.5, 0.2, 0.9, 0.4, 0.1];
        let eps = 1e-6;
        for k in MIN_LOOPS..=MAX_LOOPS {
            let model = ElasticRecurrentRanker::new();
            let (_, tr) = model.forward(&x, k);
            let mut g = RankerGrads::zeros();
            model.bptt_accumulate(&tr, 1.0, &mut g);

            let check =
                |name: &str, analytic: f64, mutate: &dyn Fn(&mut ElasticRecurrentRanker, f64)| {
                    let mut plus = model.clone();
                    mutate(&mut plus, eps);
                    let mut minus = model.clone();
                    mutate(&mut minus, -eps);
                    let numeric = (plus.forward(&x, k).0 - minus.forward(&x, k).0) / (2.0 * eps);
                    let diff = (analytic - numeric).abs();
                    let denom = analytic.abs().max(numeric.abs()).max(1e-6);
                    assert!(
                        diff < 1e-6 || diff / denom < 1e-4,
                        "k={k} {name}: analytic={analytic:.8} numeric={numeric:.8} diff={diff:.8}"
                    );
                };

            check("w_in[0]", g.w_in[0], &|m, d| m.w_in[0] += d);
            check("b_in[3]", g.b_in[3], &|m, d| m.b_in[3] += d);
            check("w_rein[2]", g.w_rein[2], &|m, d| m.w_rein[2] += d);
            check("w_c0[4]", g.w_c0[4], &|m, d| m.w_c0[4] += d);
            check("w_c1[6]", g.w_c1[6], &|m, d| m.w_c1[6] += d);
            check("b_r[1]", g.b_r[1], &|m, d| m.b_r[1] += d);
            check("b_gate[5]", g.b_gate[5], &|m, d| m.b_gate[5] += d);
            check("w_out[7]", g.w_out[7], &|m, d| m.w_out[7] += d);
            check("w_h[2][5]", g.w_h[2][5], &|m, d| m.w_h[2][5] += d);
        }
    }
}
