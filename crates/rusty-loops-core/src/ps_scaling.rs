//! Analytical $P(s)$ log-derivative unanchored loop extrusion summary (Polovnikov et al. *PRX* 2023;
//! Polovnikov & Starkov; Gassler et al. 2017) and analytic tail-bridged 1-kb cis probability
//! normalizer `Z_1kb` for resolution- and depth-invariant AbLE absolute looping probability.

use std::io::{self, Write};

use rayon::prelude::*;

use crate::matrix::{BandMatrix, BinMask};

/// Deterministic row slab size matching `model1d.rs`.
const DET_SLAB_ROWS: usize = 2048;

/// Configuration for $P(s)$ log-derivative unanchored loop extrusion analysis.
#[derive(Debug, Clone)]
pub struct PsScalingConfig {
    /// Effective cross-linking/capture length scale $v_0^{\text{eff}}$ in bp (`1_500.0` default for Micro-C,
    /// absorbing Polovnikov & Starkov's $O(1)$ geometric prefactor).
    pub capture_len_bp: f64,
    /// Log-space Gaussian smoothing bandwidth $\sigma_u$ (natural log; `0.22` ≈ 25% distance).
    pub smooth_sigma_u: f64,
    /// Log-bins per decade (`24`).
    pub bins_per_decade: usize,
}

impl Default for PsScalingConfig {
    fn default() -> Self {
        Self {
            capture_len_bp: 1_500.0,
            smooth_sigma_u: 0.22,
            bins_per_decade: 24,
        }
    }
}

/// Per-chromosome or genome-wide $P(s)$ log-derivative global extrusion summary.
#[derive(Debug, Clone)]
pub struct PsScalingSummary {
    pub chrom: String,
    /// Global cohesin-extruded loop/TAD scale $s_{\text{peak}}$ in bp from all cis contacts
    /// (both anchored and unanchored loops; `0.0` if no extrusion shoulder detected).
    pub global_loop_scale_bp: f64,
    /// Short-scale log-derivative dip position $s_{\text{dip}}$ in bp (`0.0` if no interior dip in `[max(2*res, 2 kb), s_peak)`).
    pub dip_scale_bp: f64,
    /// Smoothed log-derivative slope $g(s_{\text{peak}}) = \mathrm{d}\ln P/\mathrm{d}\ln s$ at the peak.
    pub peak_slope: f64,
    /// Smoothed log-derivative slope $g(s_{\text{dip}})$ at the short-scale dip.
    pub dip_slope: f64,
    /// Two-sided extrusion shoulder prominence $\min(\text{prom}_{\text{left}}, \text{prom}_{\text{right}})$.
    pub shoulder_prominence: f64,
    /// True iff a statistically clear interior extrusion hump (`prom_left >= 0.12 && prom_right >= 0.12`) is found.
    pub extrusion_shoulder_detected: bool,
    /// Nominal linear loop density $\hat{\rho}_{\text{loop}} = 10^6 v_0^{\text{eff}} / s_{\text{dip}}^2$ (loops/Mb),
    /// reported only when `extrusion_shoulder_detected` AND $s_{\text{dip}}$ is an interior minimum `>= 8 kb` (Hi-C regime).
    pub est_loop_density_per_mb: f64,
    /// Anchored extrusion stripe processivity $\lambda_{\text{bp}}$ from `Model1D` (`0.0` if no active stripes).
    pub anchored_lambda_bp: f64,
    /// Global excluded-volume scaling exponent $\alpha_{\text{psf}}$ (`10–200 kb`).
    pub alpha_psf: f64,
    /// Resolution- and `max_d`-invariant 1 kb-equivalent cis probability normalizer `Z_1kb`.
    pub z_1kb: f64,
}

/// Compute strictly unconditioned post-Sinkhorn empirical diagonal contact sums `obs[d] = sum_i Y_{i,i+d}`
/// and visibility denominators `denom[d] = sum_i v_i v_{i+d}` (no `B_bg`, no compartment `kappa1`, no `dP1`).
///
/// 100% bit-deterministic across thread counts via fixed `DET_SLAB_ROWS` partitioning.
pub fn compute_empirical_ps(
    mat: &BandMatrix,
    mask: &BinMask,
    v: &[f64],
    max_d: usize,
) -> (Vec<f64>, Vec<f64>) {
    let n = mat.n_bins;
    let max_d = max_d.min(n.saturating_sub(1));
    if n < 2 || max_d == 0 {
        return (vec![0.0; max_d + 1], vec![0.0; max_d + 1]);
    }

    let n_slabs = n.div_ceil(DET_SLAB_ROWS);
    let slab_obs: Vec<Vec<f64>> = (0..n_slabs)
        .into_par_iter()
        .map(|s| {
            let r_lo = s * DET_SLAB_ROWS;
            let r_hi = ((s + 1) * DET_SLAB_ROWS).min(n);
            let mut o = vec![0.0f64; max_d + 1];
            for i in r_lo..r_hi {
                if !mask.valid[i] || v[i] <= 0.0 {
                    continue;
                }
                let (cols, cnts) = mat.row_slice(i);
                for (&ju, &cnt) in cols.iter().zip(cnts.iter()) {
                    let j = ju as usize;
                    let d = j - i;
                    if d > 0 && d <= max_d && mask.valid[j] && v[j] > 0.0 {
                        o[d] += cnt as f64;
                    }
                }
            }
            o
        })
        .collect();

    let mut obs_sum = vec![0.0f64; max_d + 1];
    for o in slab_obs {
        for d in 1..=max_d {
            obs_sum[d] += o[d];
        }
    }

    // Exact diagonal denominator `sum_i v_i v_{i+d}` (strides only on large chromosomes `d > 20`).
    let use_stride = mask.n_valid() > 40_000;
    let denom_sum: Vec<f64> = (0..=max_d)
        .into_par_iter()
        .map(|d| {
            if d == 0 || d >= n {
                return 0.0;
            }
            let step = if use_stride && d > 20 { 4usize } else { 1usize };
            let mut dv = 0.0f64;
            let mut i = 0usize;
            while i < n - d {
                if mask.valid[i] && mask.valid[i + d] {
                    dv += v[i] * v[i + d];
                }
                i += step;
            }
            dv * (step as f64)
        })
        .collect();

    (obs_sum, denom_sum)
}

/// Compute analytic power-law tail integral $\int_a^b \rho_0(s_0) (s / s_0)^{-\alpha}\,\mathrm{d}s$.
#[inline]
fn power_law_tail_integral(a: f64, b: f64, s0: f64, rho0: f64, alpha: f64) -> f64 {
    if b <= a || a <= 0.0 || s0 <= 0.0 || rho0 <= 0.0 {
        return 0.0;
    }
    if (alpha - 1.0).abs() < 1e-4 {
        rho0 * s0 * (b / a).ln()
    } else {
        let p = 1.0 - alpha;
        rho0 * s0 * ((b / s0).powf(p) - (a / s0).powf(p)) / p
    }
}

/// Compute the resolution-, depth-, and `max_d`-invariant 1-kb-equivalent cis probability
/// normalizer `Z_1kb = 2 * (1000 bp) * \int_{4 kb}^{2 Mb} rho_0(s) ds`, using continuous
/// trapezoidal quadrature over valid interior diagonals plus analytic `alpha_psf` power-law
/// tail bridging for `[4 kb, s_lo]` (coarse `>= 5 kb` maps) and `[s_hi, 2 Mb]` (short captures).
pub fn compute_z_1kb(
    obs_sum: &[f64],
    denom_sum: &[f64],
    resolution: u64,
    ignore_diags: usize,
    alpha_psf: f64,
) -> f64 {
    let res = resolution.max(1) as f64;
    let max_d = obs_sum.len().saturating_sub(1).min(denom_sum.len().saturating_sub(1));
    if max_d == 0 {
        return 0.0;
    }
    let alpha = alpha_psf.clamp(0.6, 1.8);
    let target_lo = 4_000.0f64;
    let target_hi = 2_000_000.0f64;

    let d_lo = ((target_lo / res).ceil() as usize).max(ignore_diags.max(2));
    let d_hi = ((target_hi / res).floor() as usize).min(max_d);
    if d_lo > d_hi {
        return 0.0;
    }

    // Collect valid `(s_bp, rho_0 = P_emp(d) / res^2)` points over `[d_lo ..= d_hi]`.
    let inv_res2 = 1.0 / (res * res);
    let mut pts: Vec<(f64, f64)> = Vec::with_capacity(d_hi - d_lo + 1);
    for d in d_lo..=d_hi {
        if denom_sum[d] > 0.0 && obs_sum[d] > 0.0 {
            let s = (d as f64) * res;
            let rho = (obs_sum[d] / denom_sum[d]) * inv_res2;
            pts.push((s, rho));
        }
    }
    if pts.is_empty() {
        return 0.0;
    }

    // Continuous trapezoidal integral over observed interior `[pts[0].0 .. pts.last().0]`.
    let mut i_trap = 0.0f64;
    for w in pts.windows(2) {
        let ds = w[1].0 - w[0].0;
        if ds > 0.0 {
            i_trap += 0.5 * (w[0].1 + w[1].1) * ds;
        }
    }

    // Anchor lower tail on median of first 3 valid points to resist single-diagonal noise.
    let (s_lo_obs, rho_lo_obs) = {
        let k = pts.len().min(3);
        let s_ref = pts[0].0;
        let mut scaled: Vec<f64> = pts[..k]
            .iter()
            .map(|&(s, rho)| rho * (s / s_ref).powf(alpha))
            .collect();
        scaled.sort_unstable_by(|a, b| a.total_cmp(b));
        (s_ref, scaled[k / 2])
    };
    let i_lo = if s_lo_obs > target_lo {
        power_law_tail_integral(target_lo, s_lo_obs, s_lo_obs, rho_lo_obs, alpha)
    } else {
        0.0
    };

    // Anchor upper tail on geometric average of the last 8 valid points.
    let (s_hi_obs, rho_hi_obs) = {
        let k = pts.len().min(8);
        let tail = &pts[(pts.len() - k)..];
        let s_ref = tail.last().unwrap().0;
        let mut ln_sum = 0.0f64;
        for &(s, rho) in tail {
            ln_sum += (rho * (s / s_ref).powf(alpha)).ln();
        }
        (s_ref, (ln_sum / (k as f64)).exp())
    };
    let i_hi = if s_hi_obs < target_hi {
        power_law_tail_integral(s_hi_obs, target_hi, s_hi_obs, rho_hi_obs, alpha)
    } else {
        0.0
    };

    2.0 * 1_000.0 * (i_lo + i_trap + i_hi)
}

/// Fit local Gaussian-weighted quadratic to `(u, y)` at query point `u0` (3×3 normal equations),
/// returning the exact smoothed first derivative `dy/du(u0)`.
fn local_quad_deriv(us: &[f64], ys: &[f64], u0: f64, sigma_u: f64) -> Option<f64> {
    let inv_2s2 = 0.5 / (sigma_u * sigma_u).max(1e-6);
    let mut s0 = 0.0;
    let mut s1 = 0.0;
    let mut s2 = 0.0;
    let mut s3 = 0.0;
    let mut s4 = 0.0;
    let mut b0 = 0.0;
    let mut b1 = 0.0;
    let mut b2 = 0.0;
    let mut n_eff = 0usize;

    for (&u, &y) in us.iter().zip(ys.iter()) {
        let du = u - u0;
        // `4.5 * sigma_u` (`0.99` at default `sigma_u = 0.22`) retains `d = 2, 3, 4, 5` (`n_eff = 4`)
        // at `2 kb` on 1 kb Micro-C maps so `~3 kb` fiber dips are properly resolved as interior minima.
        if du.abs() > 4.5 * sigma_u {
            continue;
        }
        let w = (-du * du * inv_2s2).exp();
        if w < 1e-6 {
            continue;
        }
        n_eff += 1;
        let du2 = du * du;
        s0 += w;
        s1 += w * du;
        s2 += w * du2;
        s3 += w * du2 * du;
        s4 += w * du2 * du2;
        b0 += w * y;
        b1 += w * du * y;
        b2 += w * du2 * y;
    }
    if n_eff < 4 {
        return None;
    }
    // Solve symmetric 3×3 system via Cramer's rule with tiny ridge on quadratic term.
    let m00 = s0;
    let m01 = s1;
    let m02 = s2;
    let m11 = s2 + 1e-9;
    let m12 = s3;
    let m22 = s4 + 1e-9;

    let det = m00 * (m11 * m22 - m12 * m12)
        - m01 * (m01 * m22 - m12 * m02)
        + m02 * (m01 * m12 - m11 * m02);
    if det.abs() < 1e-18 {
        return None;
    }
    // Numerator for `a1` (second column replaced by `[b0, b1, b2]`).
    let det1 = m00 * (b1 * m22 - m12 * b2)
        - b0 * (m01 * m22 - m12 * m02)
        + m02 * (m01 * b2 - b1 * m02);
    Some(det1 / det)
}

/// Run Polovnikov / Gassler $P(s)$ log-derivative analysis on an empirical contact probability curve.
#[allow(clippy::too_many_arguments)]
pub fn analyze_ps_scaling(
    chrom: &str,
    obs_sum: &[f64],
    denom_sum: &[f64],
    resolution: u64,
    ignore_diags: usize,
    anchored_lambda_bp: f64,
    alpha_psf: f64,
    cfg: &PsScalingConfig,
) -> PsScalingSummary {
    let z_1kb = compute_z_1kb(obs_sum, denom_sum, resolution, ignore_diags, alpha_psf);
    let empty = PsScalingSummary {
        chrom: chrom.to_string(),
        global_loop_scale_bp: 0.0,
        dip_scale_bp: 0.0,
        peak_slope: 0.0,
        dip_slope: 0.0,
        shoulder_prominence: 0.0,
        extrusion_shoulder_detected: false,
        est_loop_density_per_mb: 0.0,
        anchored_lambda_bp,
        alpha_psf,
        z_1kb,
    };

    let res = resolution.max(1) as f64;
    let max_d = obs_sum.len().saturating_sub(1).min(denom_sum.len().saturating_sub(1));
    // Lower `d_min` to `2 kb` so 1 kb Micro-C resolves its `~3 kb` fiber/capture dip cleanly
    // while `prom_left` remains strictly restricted to `[10 kb, s_peak)` during shoulder detection.
    let d_min = ((2_000.0 / res).ceil() as usize).max(ignore_diags.max(2));
    let d_max = ((5_000_000.0 / res).floor() as usize).min(max_d);
    if d_min + 6 >= d_max {
        return empty;
    }

    let s_min = (d_min as f64) * res;
    let s_max = (d_max as f64) * res;
    let u_min = s_min.ln();
    let u_max = s_max.ln();
    let n_bins = (((u_max - u_min) / std::f64::consts::LN_10) * (cfg.bins_per_decade as f64))
        .round()
        .clamp(8.0, 200.0) as usize;
    let du_bin = (u_max - u_min) / (n_bins as f64);

    // Pool into non-empty log-bins using exact denominator-weighted mean log-distance `u_bar`!
    let mut bin_obs = vec![0.0f64; n_bins];
    let mut bin_den = vec![0.0f64; n_bins];
    let mut bin_uden = vec![0.0f64; n_bins];
    for d in d_min..=d_max {
        let den = denom_sum[d];
        let obs = obs_sum[d];
        if den <= 0.0 || obs < 0.0 {
            continue;
        }
        let u = ((d as f64) * res).ln();
        let bi = (((u - u_min) / du_bin).floor() as usize).min(n_bins - 1);
        bin_obs[bi] += obs;
        bin_den[bi] += den;
        bin_uden[bi] += u * den;
    }

    let mut us = Vec::with_capacity(n_bins);
    let mut ys = Vec::with_capacity(n_bins);
    for bi in 0..n_bins {
        if bin_obs[bi] > 0.0 && bin_den[bi] > 0.0 {
            us.push(bin_uden[bi] / bin_den[bi]);
            ys.push((bin_obs[bi] / bin_den[bi]).ln());
        }
    }
    if us.len() < 8 {
        return empty;
    }

    // Compute smooth log-derivative `g(s) = d ln P / d ln s` at every non-empty log-bin.
    let mut gs = Vec::with_capacity(us.len());
    let mut ss = Vec::with_capacity(us.len());
    for &u in &us {
        if let Some(g) = local_quad_deriv(&us, &ys, u, cfg.smooth_sigma_u)
            && g.is_finite()
        {
            ss.push(u.exp());
            gs.push(g);
        }
    }
    if gs.len() < 7 {
        return empty;
    }

    // Search strictly interior peak window `[25 kb, min(1.0 Mb, 0.65 * s_max)]` to avoid
    // right-boundary local-quadratic leverage and A/B compartment flattening (`> 1 Mb`).
    // Measure the left extrusion trough strictly over `[10 kb, s_peak)` so the `~3 kb` Micro-C
    // nucleosome-fiber dip never inflates prominence on cohesin-depleted (`RAD21-AID`) maps!
    let peak_lo = 25_000.0f64;
    let peak_hi = 1_000_000.0f64.min(0.65 * s_max);
    let trough_lo = 10_000.0f64;

    let mut best_idx: Option<usize> = None;
    let mut best_prom_two = -1.0f64;
    let mut best_prom_l = 0.0f64;
    let mut best_prom_r = 0.0f64;

    for m in 1..(gs.len() - 1) {
        let s = ss[m];
        if s < peak_lo || s > peak_hi {
            continue;
        }
        // Strict local maximum.
        if gs[m] < gs[m - 1] || gs[m] <= gs[m + 1] {
            continue;
        }
        // Left extrusion trough strictly over `[10 kb .. s_peak)` (falling back to `[s_min .. s_peak)` if needed)
        // so the `~3 kb` Micro-C fiber dip never inflates prominence on cohesin-depleted (`RAD21-AID`) maps.
        let mut min_l = f64::INFINITY;
        for (k, &gk) in gs.iter().enumerate().take(m) {
            if ss[k] >= trough_lo && gk < min_l {
                min_l = gk;
            }
        }
        if !min_l.is_finite() {
            for &gk in gs.iter().take(m) {
                if gk < min_l {
                    min_l = gk;
                }
            }
        }
        // Right trough over `(s_peak .. s_max]`.
        let mut min_r = f64::INFINITY;
        for &gk in gs.iter().skip(m + 1) {
            if gk < min_r {
                min_r = gk;
            }
        }
        let prom_l = gs[m] - min_l;
        let prom_r = gs[m] - min_r;
        let prom_two = prom_l.min(prom_r);
        if prom_two > best_prom_two {
            best_prom_two = prom_two;
            best_prom_l = prom_l;
            best_prom_r = prom_r;
            best_idx = Some(m);
        }
    }

    let Some(pm) = best_idx else {
        return empty;
    };

    // Two-sided prominence threshold `0.12 / 0.12` cleanly separates interphase extrusion shoulders
    // (`~0.30–0.85`) from cohesin-depleted compartment fluctuations (`0.00–0.09`).
    let detected = best_prom_l >= 0.12 && best_prom_r >= 0.12;
    let s_peak = ss[pm];
    let peak_slope = gs[pm];

    // Separate full-range short-scale dip scan over `[s_min, s_peak)` so Micro-C reports its
    // true `~3 kb` fiber/capture dip while keeping `[10 kb, s_peak)` prominence uncontaminated.
    let mut best_dip_idx = 0usize;
    let mut min_dip = f64::INFINITY;
    for (k, &gk) in gs.iter().enumerate().take(pm) {
        if gk < min_dip {
            min_dip = gk;
            best_dip_idx = k;
        }
    }
    let s_dip = ss[best_dip_idx];
    let dip_slope = gs[best_dip_idx];

    // Report Polovnikov linear loop density ONLY when the shoulder is detected AND `s_dip`
    // is a strict interior local minimum in the Hi-C regime (`>= 8 kb`, where Polovnikov & Starkov's
    // `s_dip ~ sqrt(T * v0_eff)` applies rather than the `~3 kb` Micro-C nucleosome-fiber dip).
    let dip_is_interior = best_dip_idx > 0
        && best_dip_idx + 1 < pm
        && gs[best_dip_idx] <= gs[best_dip_idx - 1]
        && gs[best_dip_idx] < gs[best_dip_idx + 1];
    let est_density = if detected && dip_is_interior && s_dip >= 8_000.0 {
        (1_000_000.0 * cfg.capture_len_bp) / (s_dip * s_dip)
    } else {
        0.0
    };

    PsScalingSummary {
        chrom: chrom.to_string(),
        global_loop_scale_bp: if detected { s_peak } else { 0.0 },
        dip_scale_bp: if dip_is_interior { s_dip } else { 0.0 },
        peak_slope,
        dip_slope,
        shoulder_prominence: best_prom_two.max(0.0),
        extrusion_shoulder_detected: detected,
        est_loop_density_per_mb: est_density,
        anchored_lambda_bp,
        alpha_psf,
        z_1kb,
    }
}

/// Streaming lightweight genome-wide $P(s)$ accumulator (`Z_1kb`-normalized across chromosomes
/// with `chrom_len_bp >= s_max`, avoiding contig-length/ploidy step jumps and keeping RAM minimal).
#[derive(Debug, Clone)]
pub struct GenomePsPool {
    pub resolution: u64,
    pub ignore_diags: usize,
    pub rows: Vec<PsScalingSummary>,
    pooled_obs_norm: Vec<f64>,
    pooled_den: Vec<f64>,
    active_lambdas: Vec<f64>,
    pooled_z_1kbs: Vec<f64>,
}

impl GenomePsPool {
    pub fn new(resolution: u64, ignore_diags: usize) -> Self {
        Self {
            resolution,
            ignore_diags,
            rows: Vec::new(),
            pooled_obs_norm: Vec::new(),
            pooled_den: Vec::new(),
            active_lambdas: Vec::new(),
            pooled_z_1kbs: Vec::new(),
        }
    }

    /// Add one chromosome's scaling summary and normalized empirical $P(s)$ curve.
    pub fn push_chrom(
        &mut self,
        summary: PsScalingSummary,
        obs_sum: &[f64],
        denom_sum: &[f64],
        chrom_len_bp: u64,
        has_active_stripes: bool,
    ) {
        if has_active_stripes && summary.anchored_lambda_bp > 0.0 {
            self.active_lambdas.push(summary.anchored_lambda_bp);
        }
        let max_d = obs_sum.len().saturating_sub(1).min(denom_sum.len().saturating_sub(1));
        let s_max_bp = (max_d as u64) * self.resolution.max(1);
        // Only pool chromosomes spanning at least `max(s_max_bp, 2 Mb)` with valid `z_1kb`
        // so short contigs/scaffolds (e.g. chrM) never introduce step jumps in the pooled curve.
        if summary.z_1kb > 1e-12 && chrom_len_bp >= s_max_bp.max(2_000_000) && max_d > 0 {
            self.pooled_z_1kbs.push(summary.z_1kb);
            if self.pooled_obs_norm.len() <= max_d {
                self.pooled_obs_norm.resize(max_d + 1, 0.0);
                self.pooled_den.resize(max_d + 1, 0.0);
            }
            let inv_z = 1.0 / summary.z_1kb;
            for d in 1..=max_d {
                self.pooled_obs_norm[d] += obs_sum[d] * inv_z;
                self.pooled_den[d] += denom_sum[d];
            }
        }
        self.rows.push(summary);
    }

    /// Compute the genome-wide pooled summary row (`chrom = "GENOME"`).
    pub fn genome_summary(&self, cfg: &PsScalingConfig) -> Option<PsScalingSummary> {
        if self.pooled_den.len() < 8 {
            return None;
        }
        let res = self.resolution.max(1);
        let max_d = self.pooled_den.len() - 1;
        // Re-fit `alpha_psf` on pooled `10–200 kb` curve.
        let alpha_g = if max_d < 3 {
            1.2
        } else {
            let d_lo = ((10_000u64 / res) as usize).clamp(2, max_d - 1);
            let d_hi = ((200_000u64 / res) as usize).clamp(d_lo + 1, max_d);
            let mut sx = 0.0;
            let mut sy = 0.0;
            let mut sxx = 0.0;
            let mut sxy = 0.0;
            let mut cnt = 0usize;
            for d in d_lo..=d_hi {
                if self.pooled_obs_norm[d] > 0.0 && self.pooled_den[d] > 0.0 {
                    let x = (d as f64).ln();
                    let y = (self.pooled_obs_norm[d] / self.pooled_den[d]).ln();
                    sx += x;
                    sy += y;
                    sxx += x * x;
                    sxy += x * y;
                    cnt += 1;
                }
            }
            if cnt >= 4 {
                let nf = cnt as f64;
                let denom = nf * sxx - sx * sx;
                if denom.abs() > 1e-12 {
                    (-((nf * sxy - sx * sy) / denom)).clamp(1.0, 1.5)
                } else {
                    1.2
                }
            } else {
                1.2
            }
        };

        let anchored_lam = if !self.active_lambdas.is_empty() {
            let mut lams = self.active_lambdas.clone();
            lams.sort_unstable_by(|a, b| a.total_cmp(b));
            lams[lams.len() / 2]
        } else {
            0.0
        };

        let mut g = analyze_ps_scaling(
            "GENOME",
            &self.pooled_obs_norm,
            &self.pooled_den,
            res,
            self.ignore_diags,
            anchored_lam,
            alpha_g,
            cfg,
        );
        // Report median per-chromosome `z_1kb` across pooled chromosomes (instead of the normalized ~1.0).
        let mut zs = if !self.pooled_z_1kbs.is_empty() {
            self.pooled_z_1kbs.clone()
        } else {
            self.rows
                .iter()
                .map(|r| r.z_1kb)
                .filter(|&z| z > 1e-12)
                .collect()
        };
        if !zs.is_empty() {
            zs.sort_unstable_by(|a, b| a.total_cmp(b));
            g.z_1kb = zs[zs.len() / 2];
        }
        Some(g)
    }
}

/// Write per-chromosome + `GENOME` pooled $P(s)$ log-derivative summary TSV.
pub fn write_scaling_tsv<W: Write>(
    mut w: W,
    pool: &GenomePsPool,
    cfg: &PsScalingConfig,
) -> io::Result<()> {
    writeln!(
        w,
        "chrom\tglobal_loop_scale_bp\tdip_scale_bp\tpeak_slope\tdip_slope\t\
         shoulder_prominence\textrusion_shoulder_detected\test_loop_density_per_mb\t\
         anchored_lambda_bp\talpha_psf\tz_1kb"
    )?;
    let write_row = |w: &mut W, r: &PsScalingSummary| -> io::Result<()> {
        writeln!(
            w,
            "{}\t{:.0}\t{:.0}\t{:.4}\t{:.4}\t{:.4}\t{}\t{:.3}\t{:.0}\t{:.4}\t{:.6e}",
            r.chrom,
            r.global_loop_scale_bp,
            r.dip_scale_bp,
            r.peak_slope,
            r.dip_slope,
            r.shoulder_prominence,
            r.extrusion_shoulder_detected,
            r.est_loop_density_per_mb,
            r.anchored_lambda_bp,
            r.alpha_psf,
            r.z_1kb,
        )
    };
    for r in &pool.rows {
        write_row(&mut w, r)?;
    }
    if pool.rows.len() > 1
        && let Some(g) = pool.genome_summary(cfg)
    {
        write_row(&mut w, &g)?;
    }
    w.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn z_1kb_is_invariant_across_resolutions_and_truncations() {
        // Exact continuous contact density rho(s) = 100.0 * (s / 5000)^{-1.15} per bp^2.
        let alpha = 1.15;
        let eval_z = |res: u64, max_bp: u64| -> f64 {
            let max_d = (max_bp / res) as usize;
            let mut obs = vec![0.0; max_d + 1];
            let mut den = vec![0.0; max_d + 1];
            for d in 1..=max_d {
                let s = (d as f64) * (res as f64);
                let rho = 100.0 * (s / 5_000.0).powf(-alpha);
                obs[d] = rho * (res as f64) * (res as f64) * 1_000.0;
                den[d] = 1_000.0;
            }
            compute_z_1kb(&obs, &den, res, 2, alpha)
        };

        let z_1k_2m = eval_z(1_000, 2_000_000);
        let z_500_2m = eval_z(500, 2_000_000);
        let z_2k_2m = eval_z(2_000, 2_000_000);
        let z_5k_2m = eval_z(5_000, 2_000_000);
        let z_1k_250k = eval_z(1_000, 250_000);

        for (label, z) in [
            ("500bp/2Mb", z_500_2m),
            ("2kb/2Mb", z_2k_2m),
            ("5kb/2Mb", z_5k_2m),
            ("1kb/250kb", z_1k_250k),
        ] {
            let rel = (z - z_1k_2m).abs() / z_1k_2m;
            assert!(
                rel < 0.02,
                "{label} diverged from 1kb/2Mb: z={z} vs ref={z_1k_2m} (rel={rel:.4})"
            );
        }
    }

    #[test]
    fn ps_log_derivative_detects_extrusion_shoulder_and_rejects_cohesin_null() {
        let res = 1_000u64;
        let max_d = 2_000usize;
        let cfg = PsScalingConfig::default();

        // 1. Pure power-law cohesin-depleted null (`RAD21-AID` analog): P(s) = s^{-1.20}.
        let mut obs_null = vec![0.0; max_d + 1];
        let mut den_null = vec![1.0; max_d + 1];
        for (d, slot) in obs_null.iter_mut().enumerate().take(max_d + 1).skip(1) {
            *slot = ((d as f64) * 1_000.0 / 5_000.0).powf(-1.20);
        }
        let s_null = analyze_ps_scaling("chrNull", &obs_null, &den_null, res, 2, 0.0, 1.20, &cfg);
        assert!(
            !s_null.extrusion_shoulder_detected,
            "pure power-law should not trigger extrusion shoulder: {s_null:?}"
        );
        assert_eq!(s_null.est_loop_density_per_mb, 0.0);

        // 2. Loopy interphase polymer with extrusion hump centered at 120 kb & short-scale dip ~16 kb.
        // Construct P(s) whose log-derivative g(s) = -1.25 - 0.18*exp(-(ln(s/16k))^2/(2*0.45^2))
        //                                            + 0.45*exp(-(ln(s/120k))^2/(2*0.55^2))
        let mut obs_wt = vec![0.0; max_d + 1];
        let mut ln_p = 0.0f64;
        for d in 1..=max_d {
            let s = (d as f64) * 1_000.0;
            if d > 1 {
                let s_prev = ((d - 1) as f64) * 1_000.0;
                let s_mid = (s * s_prev).sqrt();
                let du = (s / s_prev).ln();
                let g = -1.25
                    - 0.18 * (-(s_mid / 16_000.0).ln().powi(2) / (2.0 * 0.45 * 0.45)).exp()
                    + 0.45 * (-(s_mid / 120_000.0).ln().powi(2) / (2.0 * 0.55 * 0.55)).exp();
                ln_p += g * du;
            }
            obs_wt[d] = ln_p.exp();
            den_null[d] = 1.0;
        }
        let s_wt = analyze_ps_scaling("chrWT", &obs_wt, &den_null, res, 2, 250_000.0, 1.15, &cfg);
        assert!(
            s_wt.extrusion_shoulder_detected,
            "expected extrusion shoulder detection on WT curve: {s_wt:?}"
        );
        assert!(
            (s_wt.global_loop_scale_bp - 120_000.0).abs() / 120_000.0 < 0.20,
            "expected peak near 120 kb, got {:.0} bp",
            s_wt.global_loop_scale_bp
        );
        assert!(
            s_wt.dip_scale_bp > 10_000.0 && s_wt.dip_scale_bp < 25_000.0,
            "expected interior dip near 16 kb, got {:.0} bp",
            s_wt.dip_scale_bp
        );
        assert!(
            s_wt.est_loop_density_per_mb > 2.5 && s_wt.est_loop_density_per_mb < 15.0,
            "expected realistic loop density ~6/Mb, got {:.2}",
            s_wt.est_loop_density_per_mb
        );

        // 3. Micro-C 3.5 kb fiber dip reports `dip_scale_bp ~ 3.5 kb` while keeping
        //    `est_loop_density_per_mb == 0.0` (outside the >= 8 kb Hi-C Polovnikov regime).
        let mut obs_mc = vec![0.0; max_d + 1];
        let mut ln_p_mc = 0.0f64;
        for (d, slot) in obs_mc.iter_mut().enumerate().take(max_d + 1).skip(1) {
            let s = (d as f64) * 1_000.0;
            if d > 1 {
                let s_prev = ((d - 1) as f64) * 1_000.0;
                let s_mid = (s * s_prev).sqrt();
                let du = (s / s_prev).ln();
                let g = -1.25
                    - 0.55 * (-(s_mid / 3_500.0).ln().powi(2) / (2.0 * 0.25 * 0.25)).exp()
                    + 0.45 * (-(s_mid / 100_000.0).ln().powi(2) / (2.0 * 0.50 * 0.50)).exp();
                ln_p_mc += g * du;
            }
            *slot = ln_p_mc.exp();
        }
        let s_mc = analyze_ps_scaling("chrMC", &obs_mc, &den_null, res, 2, 200_000.0, 1.15, &cfg);
        assert!(s_mc.extrusion_shoulder_detected);
        assert!(
            s_mc.dip_scale_bp > 2_000.0 && s_mc.dip_scale_bp < 6_000.0,
            "expected Micro-C fiber dip near 3.5 kb, got {:.0} bp",
            s_mc.dip_scale_bp
        );
        assert_eq!(s_mc.est_loop_density_per_mb, 0.0);

        // 4. GenomePsPool reports median per-chrom z_1kb (not ~1.0).
        let mut pool = GenomePsPool::new(res, 2);
        let mut s1 = s_wt.clone();
        s1.chrom = "chr1".into();
        let mut s2 = s_wt.clone();
        s2.chrom = "chr2".into();
        let expected_z = s1.z_1kb;
        pool.push_chrom(s1, &obs_wt, &den_null, 5_000_000, true);
        pool.push_chrom(s2, &obs_wt, &den_null, 5_000_000, true);
        let gsum = pool.genome_summary(&cfg).expect("expected GENOME summary");
        assert!(
            (gsum.z_1kb - expected_z).abs() / expected_z.max(1e-12) < 1e-9,
            "GENOME z_1kb should equal median chrom z_1kb ({expected_z:e}), got {:e}",
            gsum.z_1kb
        );
    }
}
