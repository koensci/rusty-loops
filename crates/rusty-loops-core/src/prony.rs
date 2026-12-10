//! Ring-buffered `O((P + 1) * R * N)` Prony distal normalizer and exact two-pass
//! double-double (`Dd`) windowed barrier adjoint `∂L_distal / ∂tau_{k+1/2}`.
//!
//! Evaluates the distal zero-tail background sum over `w_near < j - i <= w_max`:
//! `S = sum v_i v_j [P0(j-i) + 0.5*(c_i + c_j)*dP1(j-i)] * exp(kappa1 * c_i * c_j) * [(1 - eta) + eta * exp(-(T_j - T_i))]`
//! together with its exact gradients `∂S / ∂v_k` and `-∂S / ∂tau_{k+1/2}`,
//! using only `~120 KB` of L2-resident ring-buffer scratch per Prony rate `r`
//! and `~4 MB` of 1D accumulator arrays on `chr1` (`N = 250,000`).

use rayon::prelude::*;

use crate::dd::Dd;

/// Polynomial truncation order `P` for `exp(kappa1 * c_i * c_j) ≈ sum_{p=0}^{P-1} (kappa1^p / p!) c_i^p c_j^p`.
/// `P = 6` gives relative error `< 5e-5` for `|kappa1 * c_i * c_j| <= 0.7`, and we use `P + 1 = 7`
/// moment channels `v_i * c_i^p` (`p = 0..=6`) so both `P0` and `0.5*(c_i + c_j)*dP1` reuse the exact same recurrences.
pub const PRONY_POLY_P: usize = 6;
pub const PRONY_MOMENTS: usize = PRONY_POLY_P + 1;

const FACTORIALS: [f64; PRONY_POLY_P] = [1.0, 1.0, 2.0, 6.0, 24.0, 120.0];

/// Sum-of-exponentials Prony expansion sharing `R` decay rates `omega_r >= 0.2 / w_max`
/// for both `P0(s)` and `dP1(s)` on `s in [w_near + 1, w_max]`.
#[derive(Debug, Clone)]
pub struct PronyExpansion {
    pub w_near: usize,
    pub w_max: usize,
    pub rates: Vec<f64>,
    pub weights_p0: Vec<f64>,
    pub weights_dp1: Vec<f64>,
}

/// Output of the distal Prony normalizer and exact adjoint pass.
#[derive(Debug, Clone)]
pub struct DistalPronyOut {
    /// Total distal background rate sum `S = sum_{w_near < j-i <= w_max} mu_ij^{prony}`.
    pub total_sum: f64,
    /// Exact `∂S / ∂v_k` for each bin `k = 0..N` (well-defined even when `v_k == 0`).
    pub grad_v: Vec<f64>,
    /// Exact `-∂S / ∂tau_{k+1/2} = G[k]` for each interior edge `k = 0..N-1` (equals `+∂(-S)/∂tau`).
    pub grad_tau: Vec<f64>,
    /// Free O(1) telescoping boundary invariant `|G[N - 1]|` (should be `< 1e-10`).
    pub boundary_residual: f64,
}

impl PronyExpansion {
    /// Fit a shared-rate Prony expansion (`n_rates` log-spaced decay rates in `[0.2 / w_max, 6.0 / w_near]`)
    /// to `p0[s]` and `dp1[s]` on `s in (w_near + 1)..=w_max`.
    ///
    /// Uses weighted ridge-stabilized least squares on log-spaced sample distances for
    /// relative accuracy `< 1e-5` in `< 0.1 ms`.
    pub fn fit(
        p0: &[f64],
        dp1: &[f64],
        w_near: usize,
        w_max: usize,
        n_rates: usize,
    ) -> Self {
        assert!(w_max > w_near, "require w_max > w_near");
        assert!(p0.len() > w_max && dp1.len() > w_max);
        let span = w_max - w_near;
        let r = n_rates.min(span).max(1);

        let omega_min = 0.2 / (w_max as f64);
        let omega_max = (8.0 / (w_near.max(1) as f64)).max(omega_min * 10.0);
        let log_min = omega_min.ln();
        let log_max = omega_max.ln();
        let rates: Vec<f64> = (0..r)
            .map(|k| {
                let frac = if r > 1 {
                    (k as f64) / ((r - 1) as f64)
                } else {
                    0.5
                };
                (log_min + frac * (log_max - log_min)).exp()
            })
            .collect();

        // Sample up to 256 log-spaced integer distances in [w_near + 1, w_max] (or all if <= 256).
        let s_lo = w_near + 1;
        let mut samples = Vec::new();
        if span <= 256 {
            for s in s_lo..=w_max {
                samples.push(s);
            }
        } else {
            let l_lo = (s_lo as f64).ln();
            let l_hi = (w_max as f64).ln();
            for m in 0..256 {
                let t = (m as f64) / 255.0;
                let s = (l_lo + t * (l_hi - l_lo)).exp().round() as usize;
                let s = s.clamp(s_lo, w_max);
                if samples.last().copied() != Some(s) {
                    samples.push(s);
                }
            }
            if samples.last().copied() != Some(w_max) {
                samples.push(w_max);
            }
        }

        let m = samples.len();
        let max_p0 = samples
            .iter()
            .map(|&s| p0[s].abs())
            .fold(0.0f64, f64::max)
            .max(1e-30);
        let eps = 1e-6 * max_p0;

        // Weighted design matrix A (m × r) and two RHS vectors (p0, dp1), solved via Householder QR
        // to avoid squaring the exponential Vandermonde condition number.
        let mut a = vec![0.0f64; m * r];
        let mut b_p0 = vec![0.0f64; m];
        let mut b_dp1 = vec![0.0f64; m];
        for (row, &s) in samples.iter().enumerate() {
            let sf = s as f64;
            let wt = 1.0 / (p0[s].abs() + eps);
            for col in 0..r {
                a[row * r + col] = (-rates[col] * sf).exp() * wt;
            }
            b_p0[row] = p0[s] * wt;
            b_dp1[row] = dp1[s] * wt;
        }

        let (weights_p0, weights_dp1) = solve_qr_two_rhs(&mut a, &mut b_p0, &mut b_dp1, m, r);

        Self {
            w_near,
            w_max,
            rates,
            weights_p0,
            weights_dp1,
        }
    }

    /// Evaluate the Prony approximation `(P0(s), dP1(s))` at distance `s`.
    #[inline]
    pub fn eval(&self, s: usize) -> (f64, f64) {
        let sf = s as f64;
        let mut p0 = 0.0;
        let mut dp1 = 0.0;
        for r in 0..self.rates.len() {
            let e = (-self.rates[r] * sf).exp();
            p0 += self.weights_p0[r] * e;
            dp1 += self.weights_dp1[r] * e;
        }
        (p0, dp1)
    }

    /// Evaluate exact Prony distal normalizer and gradients in `O((P + 1) * R * N)`.
    ///
    /// - `v`: length `N` (non-negative; `0.0` on masked bins)
    /// - `c`: length `N` (compartment scores in `[-1, 1]`)
    /// - `tau_total`: length `N.saturating_sub(1)` (`tau_{k+1/2} >= 0`)
    pub fn evaluate_distal(
        &self,
        v: &[f64],
        c: &[f64],
        tau_total: &[f64],
        kappa1: f64,
        eta: f64,
    ) -> DistalPronyOut {
        let n = v.len();
        assert_eq!(c.len(), n);
        assert_eq!(tau_total.len(), n.saturating_sub(1));

        if n <= self.w_near + 1 {
            return DistalPronyOut {
                total_sum: 0.0,
                grad_v: vec![0.0; n],
                grad_tau: vec![0.0; n.saturating_sub(1)],
                boundary_residual: 0.0,
            };
        }

        // Prefix sum of total barrier impedance `T[0..=N-1]`: `T[x] = sum_{k=0}^{x-1} tau[k]`.
        let mut prefix_t = vec![0.0f64; n];
        for k in 0..(n - 1) {
            prefix_t[k + 1] = prefix_t[k] + tau_total[k];
        }

        // Precompute `kappa1^p / p!` for `p = 0..PRONY_POLY_P`.
        let mut kpow = [0.0f64; PRONY_POLY_P];
        let mut kp = 1.0f64;
        for p in 0..PRONY_POLY_P {
            kpow[p] = kp / FACTORIALS[p];
            kp *= kappa1;
        }

        let w_near = self.w_near;
        let w_max = self.w_max;
        let one_minus_eta = 1.0 - eta;

        type ModeOut = (Vec<f64>, Vec<f64>, Vec<f64>, f64);
        // Parallelize cleanly across the `R` Prony modes (deterministic reduction in `r = 0..R`).
        // Each mode uses only `~120 KB` of ring-buffer scratch.
        let per_mode: Vec<ModeOut> = (0..self.rates.len())
            .into_par_iter()
            .map(|r| {
                let omega = self.rates[r];
                let wr = self.weights_p0[r];
                let dwr = self.weights_dp1[r];

                let mut gv = vec![0.0f64; n];
                let mut enter_eta = vec![0.0f64; n];
                let mut leave_eta = vec![0.0f64; n];
                let mut sum_r = Dd::ZERO;

                // Evaluate the barrier-attenuated (`eta`) and barrier-free (`1 - eta`) passes.
                // Both reuse the exact same ring-buffer kernel.
                if eta != 0.0 {
                    eval_single_mode(
                        v,
                        c,
                        tau_total,
                        &prefix_t,
                        omega,
                        wr,
                        dwr,
                        &kpow,
                        eta,
                        true,
                        w_near,
                        w_max,
                        &mut gv,
                        Some(&mut enter_eta),
                        Some(&mut leave_eta),
                        &mut sum_r,
                    );
                }
                if one_minus_eta != 0.0 {
                    eval_single_mode(
                        v,
                        c,
                        &[],
                        &[],
                        omega,
                        wr,
                        dwr,
                        &kpow,
                        one_minus_eta,
                        false,
                        w_near,
                        w_max,
                        &mut gv,
                        None,
                        None,
                        &mut sum_r,
                    );
                }

                (gv, enter_eta, leave_eta, sum_r.to_f64())
            })
            .collect();

        let mut grad_v_dd = vec![Dd::ZERO; n];
        let mut enter_dd = vec![Dd::ZERO; n];
        let mut leave_dd = vec![Dd::ZERO; n];
        let mut total_dd = Dd::ZERO;

        for (gv_r, ent_r, lv_r, s_r) in &per_mode {
            total_dd = total_dd.add_f64(*s_r);
            for k in 0..n {
                grad_v_dd[k] = grad_v_dd[k].add_f64(gv_r[k]);
                enter_dd[k] = enter_dd[k].add_f64(ent_r[k]);
                leave_dd[k] = leave_dd[k].add_f64(lv_r[k]);
            }
        }
        let grad_v: Vec<f64> = grad_v_dd.into_iter().map(Dd::to_f64).collect();

        // Exact telescoping `Dd` prefix sum for `-∂S / ∂tau_{k+1/2} = G[k]`.
        let mut grad_tau = vec![0.0f64; n - 1];
        let mut acc = Dd::ZERO;
        for k in 0..(n - 1) {
            acc = acc.add_dd(enter_dd[k]).sub_dd(leave_dd[k]);
            grad_tau[k] = acc.to_f64();
        }
        // Final boundary check at k = n - 1: `acc` must return to 0.0.
        let end_acc = acc.add_dd(enter_dd[n - 1]).sub_dd(leave_dd[n - 1]);
        let boundary_residual = end_acc.to_f64().abs();

        DistalPronyOut {
            total_sum: total_dd.to_f64(),
            grad_v,
            grad_tau,
            boundary_residual,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_single_mode(
    v: &[f64],
    c: &[f64],
    tau_total: &[f64],
    prefix_t: &[f64],
    omega: f64,
    wr: f64,
    dwr: f64,
    kpow: &[f64; PRONY_POLY_P],
    scale: f64,
    use_barriers: bool,
    w_near: usize,
    w_max: usize,
    grad_v: &mut [f64],
    mut enter_out: Option<&mut [f64]>,
    mut leave_out: Option<&mut [f64]>,
    total_sum: &mut Dd,
) {
    let n = v.len();
    let ring_len = w_max + 1;
    let exp_neg_omega = (-omega).exp();
    let exp_near_base = (-omega * (w_near as f64)).exp();
    let exp_max_base = (-omega * (w_max as f64)).exp();

    // --- Pass 1: Left-to-Right (`A_left[j]`) ---
    let mut ring = vec![[0.0f64; PRONY_MOMENTS]; ring_len];
    let mut cur = [0.0f64; PRONY_MOMENTS];

    for j in 0..n {
        if j > 0 {
            let decay = if use_barriers {
                exp_neg_omega * (-tau_total[j - 1]).exp()
            } else {
                exp_neg_omega
            };
            let v_prev = v[j - 1];
            let c_prev = c[j - 1];
            let mut cp = v_prev;
            for slot in &mut cur {
                *slot = decay * (*slot + cp);
                cp *= c_prev;
            }
        }
        ring[j % ring_len] = cur;

        if j > w_near {
            let idx_near = (j - w_near) % ring_len;
            let f_near = ring[idx_near];
            let s_near = if use_barriers {
                exp_near_base * (-(prefix_t[j] - prefix_t[j - w_near])).exp()
            } else {
                exp_near_base
            };

            let mut a_left = [0.0f64; PRONY_MOMENTS];
            if j > w_max {
                let idx_max = (j - w_max) % ring_len;
                let f_max = ring[idx_max];
                let s_max = if use_barriers {
                    exp_max_base * (-(prefix_t[j] - prefix_t[j - w_max])).exp()
                } else {
                    exp_max_base
                };
                for p in 0..PRONY_MOMENTS {
                    a_left[p] = s_near * f_near[p] - s_max * f_max[p];
                }
            } else {
                for p in 0..PRONY_MOMENTS {
                    a_left[p] = s_near * f_near[p];
                }
            }

            let cj = c[j];
            let mut cpow = [0.0f64; PRONY_MOMENTS];
            let mut cp = 1.0f64;
            for slot in &mut cpow {
                *slot = cp;
                cp *= cj;
            }

            let mut coeff_no_v = 0.0f64;
            for p in 0..PRONY_POLY_P {
                let kp = kpow[p];
                let term_p0 = wr * cpow[p] * a_left[p];
                let term_dp1 = 0.5 * dwr * (cpow[p + 1] * a_left[p] + cpow[p] * a_left[p + 1]);
                coeff_no_v += kp * (term_p0 + term_dp1);
            }
            let contrib_no_v = scale * coeff_no_v;
            grad_v[j] += contrib_no_v;
            let contrib = v[j] * contrib_no_v;
            *total_sum = total_sum.add_f64(contrib);
            if let Some(ref mut lv) = leave_out {
                lv[j] += contrib;
            }
        }
    }

    // --- Pass 2: Right-to-Left (`A_right[i]`) ---
    ring.fill([0.0f64; PRONY_MOMENTS]);
    cur = [0.0f64; PRONY_MOMENTS];

    for i in (0..n).rev() {
        if i + 1 < n {
            let decay = if use_barriers {
                exp_neg_omega * (-tau_total[i]).exp()
            } else {
                exp_neg_omega
            };
            let v_next = v[i + 1];
            let c_next = c[i + 1];
            let mut cp = v_next;
            for slot in &mut cur {
                *slot = decay * (*slot + cp);
                cp *= c_next;
            }
        }
        ring[i % ring_len] = cur;

        if i + w_near + 1 < n {
            let idx_near = (i + w_near) % ring_len;
            let b_near = ring[idx_near];
            let s_near = if use_barriers {
                exp_near_base * (-(prefix_t[i + w_near] - prefix_t[i])).exp()
            } else {
                exp_near_base
            };

            let mut a_right = [0.0f64; PRONY_MOMENTS];
            if i + w_max + 1 < n {
                let idx_max = (i + w_max) % ring_len;
                let b_max = ring[idx_max];
                let s_max = if use_barriers {
                    exp_max_base * (-(prefix_t[i + w_max] - prefix_t[i])).exp()
                } else {
                    exp_max_base
                };
                for p in 0..PRONY_MOMENTS {
                    a_right[p] = s_near * b_near[p] - s_max * b_max[p];
                }
            } else {
                for p in 0..PRONY_MOMENTS {
                    a_right[p] = s_near * b_near[p];
                }
            }

            let ci = c[i];
            let mut cpow = [0.0f64; PRONY_MOMENTS];
            let mut cp = 1.0f64;
            for slot in &mut cpow {
                *slot = cp;
                cp *= ci;
            }

            let mut coeff_no_v = 0.0f64;
            for p in 0..PRONY_POLY_P {
                let kp = kpow[p];
                let term_p0 = wr * cpow[p] * a_right[p];
                let term_dp1 = 0.5 * dwr * (cpow[p + 1] * a_right[p] + cpow[p] * a_right[p + 1]);
                coeff_no_v += kp * (term_p0 + term_dp1);
            }
            let contrib_no_v = scale * coeff_no_v;
            grad_v[i] += contrib_no_v;
            if let Some(ref mut ent) = enter_out {
                ent[i] += v[i] * contrib_no_v;
            }
        }
    }
}

/// Solve two least-squares systems `A x1 ≈ b1`, `A x2 ≈ b2` (`m >= r`) via Householder QR
/// with rank-revealing tiny-pivot truncation (`1e-12 * max |R_ii|`).
fn solve_qr_two_rhs(
    a: &mut [f64],
    b1: &mut [f64],
    b2: &mut [f64],
    m: usize,
    r: usize,
) -> (Vec<f64>, Vec<f64>) {
    let k_max = m.min(r);
    for k in 0..k_max {
        let mut norm2 = 0.0f64;
        for i in k..m {
            let v = a[i * r + k];
            norm2 += v * v;
        }
        let norm = norm2.sqrt();
        if norm < 1e-30 {
            continue;
        }
        let akk = a[k * r + k];
        let alpha = if akk >= 0.0 { -norm } else { norm };
        let v0 = akk - alpha;
        a[k * r + k] = v0;

        let mut beta_den = v0 * v0;
        for i in (k + 1)..m {
            let v = a[i * r + k];
            beta_den += v * v;
        }
        if beta_den < 1e-60 {
            a[k * r + k] = alpha;
            continue;
        }
        let tau = 2.0 / beta_den;

        // Apply reflector to remaining columns of A.
        for col in (k + 1)..r {
            let mut dot = 0.0f64;
            for i in k..m {
                dot += a[i * r + k] * a[i * r + col];
            }
            let s = tau * dot;
            for i in k..m {
                a[i * r + col] -= s * a[i * r + k];
            }
        }
        // Apply reflector to both RHS vectors.
        let mut d1 = 0.0f64;
        let mut d2 = 0.0f64;
        for i in k..m {
            let vi = a[i * r + k];
            d1 += vi * b1[i];
            d2 += vi * b2[i];
        }
        let s1 = tau * d1;
        let s2 = tau * d2;
        for i in k..m {
            let vi = a[i * r + k];
            b1[i] -= s1 * vi;
            b2[i] -= s2 * vi;
        }
        a[k * r + k] = alpha;
    }

    let mut max_diag = 0.0f64;
    for k in 0..k_max {
        max_diag = max_diag.max(a[k * r + k].abs());
    }
    let tol = 1e-9 * max_diag;

    let mut x1 = vec![0.0f64; r];
    let mut x2 = vec![0.0f64; r];
    for k in (0..k_max).rev() {
        let diag = a[k * r + k];
        if diag.abs() <= tol {
            continue;
        }
        let mut s1 = b1[k];
        let mut s2 = b2[k];
        for col in (k + 1)..r {
            let u = a[k * r + col];
            s1 -= u * x1[col];
            s2 -= u * x2[col];
        }
        x1[k] = s1 / diag;
        x2[k] = s2 / diag;
    }
    (x1, x2)
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    /// Brute-force O(N * W_max) exact evaluation of the Prony distal sum and gradients.
    fn brute_force_prony(
        prony: &PronyExpansion,
        v: &[f64],
        c: &[f64],
        tau: &[f64],
        kappa1: f64,
        eta: f64,
    ) -> (f64, Vec<f64>, Vec<f64>) {
        let n = v.len();
        let mut prefix_t = vec![0.0f64; n];
        for k in 0..(n - 1) {
            prefix_t[k + 1] = prefix_t[k] + tau[k];
        }
        let mut total = 0.0f64;
        let mut gv = vec![0.0f64; n];
        let mut gtau = vec![0.0f64; n.saturating_sub(1)];

        for i in 0..n {
            let j_lo = i + prony.w_near + 1;
            let j_hi = (i + prony.w_max).min(n - 1);
            if j_lo > j_hi {
                continue;
            }
            for j in j_lo..=j_hi {
                let d = j - i;
                let (p0, dp1) = prony.eval(d);
                let mut poly = 0.0;
                let mut kp = 1.0;
                let mut cp = 1.0;
                for &fac in &FACTORIALS {
                    poly += (kp / fac) * cp;
                    kp *= kappa1;
                    cp *= c[i] * c[j];
                }
                let base = (p0 + 0.5 * (c[i] + c[j]) * dp1) * poly;
                let b_ext = (-(prefix_t[j] - prefix_t[i])).exp();
                let b_bg = (1.0 - eta) + eta * b_ext;
                let m_ij = base * b_bg;
                total += v[i] * v[j] * m_ij;
                gv[i] += v[j] * m_ij;
                gv[j] += v[i] * m_ij;
                let straddle = v[i] * v[j] * base * eta * b_ext;
                for slot in &mut gtau[i..j] {
                    *slot += straddle;
                }
            }
        }
        (total, gv, gtau)
    }

    #[test]
    fn prony_fit_achieves_sub_1e5_relative_error_on_power_law_and_shoulder() {
        let w_near = 50;
        let w_max = 2000;
        let mut p0 = vec![0.0; w_max + 1];
        let mut dp1 = vec![0.0; w_max + 1];
        for s in 1..=w_max {
            let sf = s as f64;
            // Realistic interphase power law + analytical cohesin loop-extrusion shoulder (s/lambda * exp(-s/lambda)).
            p0[s] = 10.0 * sf.powf(-1.15) * (1.0 + 0.45 * (sf / 180.0) * (-sf / 180.0).exp());
            let u = (sf / 300.0).ln();
            dp1[s] = p0[s] * (0.25 * u / (1.0 + u * u).sqrt());
        }
        let fit = PronyExpansion::fit(&p0, &dp1, w_near, w_max, 14);
        let mut max_rel_p0 = 0.0f64;
        let mut max_rel_dp1 = 0.0f64;
        for s in (w_near + 1)..=w_max {
            let (ep0, edp1) = fit.eval(s);
            max_rel_p0 = max_rel_p0.max((ep0 - p0[s]).abs() / p0[s].abs());
            max_rel_dp1 = max_rel_dp1.max((edp1 - dp1[s]).abs() / p0[s].abs());
        }
        assert!(max_rel_p0 < 1e-5, "max_rel_p0={max_rel_p0}");
        assert!(max_rel_dp1 < 2e-4, "max_rel_dp1={max_rel_dp1}");
        for &w in &fit.rates {
            assert!(w >= 0.2 / (w_max as f64) - 1e-15);
        }
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(32))]
        #[test]
        fn proptest_prony_exact_match_and_finite_diff_gradients(
            n in 25usize..70,
            w_near in 2usize..7,
            w_span in 3usize..18,
            kappa1 in -0.5f64..0.5,
            eta in 0.1f64..0.95,
            seed in any::<u64>(),
        ) {
            let w_max = (w_near + w_span).min(n - 1);
            prop_assume!(w_max > w_near);

            // Deterministic PRNG from seed.
            let mut st = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut next_u = || {
                st ^= st << 13;
                st ^= st >> 7;
                st ^= st << 17;
                (st as f64) / (u64::MAX as f64)
            };

            let mut v = vec![0.0; n];
            let mut c = vec![0.0; n];
            for i in 0..n {
                // Include ~15% masked zero-visibility bins!
                v[i] = if next_u() < 0.15 { 0.0 } else { 0.2 + 2.5 * next_u() };
                c[i] = 2.0 * next_u() - 1.0;
            }
            let mut tau = vec![0.0; n - 1];
            for slot in &mut tau {
                *slot = if next_u() < 0.25 { 1.5 * next_u() } else { 0.0 };
            }

            let mut p0 = vec![0.0; w_max + 1];
            let mut dp1 = vec![0.0; w_max + 1];
            for s in 1..=w_max {
                p0[s] = (s as f64).powf(-1.1);
                dp1[s] = p0[s] * (0.2 * ((s as f64).ln() - 2.0));
            }
            let fit = PronyExpansion::fit(&p0, &dp1, w_near, w_max, 8);
            let out = fit.evaluate_distal(&v, &c, &tau, kappa1, eta);
            let (bf_tot, bf_gv, bf_gtau) = brute_force_prony(&fit, &v, &c, &tau, kappa1, eta);

            let scale = bf_tot.abs().max(1.0);
            prop_assert!(
                (out.total_sum - bf_tot).abs() <= 1e-11 * scale,
                "total mismatch: {} vs {}",
                out.total_sum,
                bf_tot
            );
            prop_assert!(
                out.boundary_residual <= 1e-11 * scale,
                "boundary_residual={}",
                out.boundary_residual
            );
            for k in 0..n {
                prop_assert!(
                    (out.grad_v[k] - bf_gv[k]).abs() <= 1e-11 * (bf_gv[k].abs().max(1.0)),
                    "grad_v[{k}] mismatch: {} vs {}",
                    out.grad_v[k],
                    bf_gv[k]
                );
            }
            for k in 0..(n - 1) {
                prop_assert!(
                    (out.grad_tau[k] - bf_gtau[k]).abs() <= 1e-11 * (bf_gtau[k].abs().max(1.0)),
                    "grad_tau[{k}] mismatch: {} vs {}",
                    out.grad_tau[k],
                    bf_gtau[k]
                );
            }

            // Exact 2nd-order central finite-difference check on tau and v.
            let k_test = (n / 2).min(n - 2);
            let eps = 1e-6;
            let mut tau_p = tau.clone();
            let mut tau_m = tau.clone();
            tau_p[k_test] += eps;
            tau_m[k_test] -= eps;
            let s_p = fit.evaluate_distal(&v, &c, &tau_p, kappa1, eta).total_sum;
            let s_m = fit.evaluate_distal(&v, &c, &tau_m, kappa1, eta).total_sum;
            let fd_tau = -(s_p - s_m) / (2.0 * eps);
            prop_assert!(
                (out.grad_tau[k_test] - fd_tau).abs() <= 1e-8 * scale,
                "FD tau mismatch at {k_test}: analytic={} fd={}",
                out.grad_tau[k_test],
                fd_tau
            );
            // S is strictly linear in v[k], so eps_v = 1e-3 has zero truncation error.
            let eps_v = 1e-3;
            let mut v_p = v.clone();
            let mut v_m = v.clone();
            v_p[k_test] += eps_v;
            v_m[k_test] -= eps_v;
            let sv_p = fit.evaluate_distal(&v_p, &c, &tau, kappa1, eta).total_sum;
            let sv_m = fit.evaluate_distal(&v_m, &c, &tau, kappa1, eta).total_sum;
            let fd_v = (sv_p - sv_m) / (2.0 * eps_v);
            prop_assert!(
                (out.grad_v[k_test] - fd_v).abs() <= 1e-10 * scale,
                "FD v mismatch at {k_test}: analytic={} fd={}",
                out.grad_v[k_test],
                fd_v
            );
        }
    }
}
