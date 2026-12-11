//! 3-stage multigrid 1D biophysical field solver (`5 kb -> 1 kb / 500 bp`):
//! - Stage 1: Visibility `v_i` (NB-weighted damped Sinkhorn excluding `|j - i| < ignore_diags`),
//!   exact `< 5 kb` oligonucleosome diagonals + smooth `P0(s)`, gauge-fixed A/B shoulder `dP1(s)`,
//!   and homotypic compartment affinity `kappa1`.
//! - Stage 2: Sparse `L1` directional barriers `(tau_left, tau_right)` and split 1D/3D insulation `eta`
//!   using exact `Dd` Prony distal adjoint + Exact NB Zone gradients.
//! - Stage 3: Sparse directional extrusion stripes `(gamma_right, gamma_left, lambda)` with exact
//!   interior edge indexing `T_j - T_i`, polarity symmetry shrinkage, and fine-grid birth score scans.

use rayon::prelude::*;
use tracing::debug;

use crate::dd::Dd;
use crate::matrix::{BandMatrix, BinMask, ChromBundle, CoarseCisMatrix};
use crate::prony::PronyExpansion;

/// Configuration for 1D biophysical field estimation.
#[derive(Debug, Clone)]
pub struct Model1DConfig {
    /// Maximum adaptive `w_near` in bins on whole chromosomes (`<= 250` keeps Exact Zone fast & `< 4 GB`).
    pub max_w_near_bins: usize,
    /// Number of Prony exponential modes (`12–14`).
    pub prony_rates: usize,
    /// Co-oriented barrier read-through ratio `rho in [0, 1]`.
    pub rho: f64,
    /// Stripe distance power-law decay `beta_st in [0, 0.5]`.
    pub beta_st: f64,
    /// Default cohesin processivity `lambda` in base pairs (`~250 kb`).
    pub default_lambda_bp: f64,
    /// `L1` barrier sparsity penalty multiplier (in z-score / NB-score units).
    pub barrier_l1_z: f64,
    /// `L1` stripe sparsity z-score threshold.
    pub stripe_l1_z: f64,
    /// Maximum barrier impedance per edge (`tau_left + tau_right <= max_tau`).
    pub max_tau_edge: f64,
    /// Target coarse multigrid resolution in bp (`5_000` when fine resolution `< 5_000`).
    pub coarse_res_bp: u64,
}

impl Default for Model1DConfig {
    fn default() -> Self {
        Self {
            max_w_near_bins: 200,
            prony_rates: 12,
            rho: 0.15,
            beta_st: 0.25,
            default_lambda_bp: 250_000.0,
            barrier_l1_z: 3.5,
            stripe_l1_z: 6.0,
            max_tau_edge: 4.0,
            coarse_res_bp: 5_000,
        }
    }
}

/// Fitted 1D biophysical fields for a single chromosome at its working resolution.
#[derive(Debug, Clone)]
pub struct Model1D {
    pub n_bins: usize,
    pub resolution: u64,
    pub max_dist_bins: usize,
    pub w_near: usize,
    pub ignore_diags: usize,
    /// Technical visibility `v[0..N]` (`0.0` on masked bins, log-mean `0` on valid bins).
    pub v: Vec<f64>,
    /// Normalized compartment score `c[0..N]` in `[-1, 1]`.
    pub c: Vec<f64>,
    /// Exact `< 5 kb` + smooth `>= 5 kb` baseline polymer decay `P0[0..=max_dist_bins]`.
    pub p0: Vec<f64>,
    /// Zero-mean gauge-fixed A/B shoulder deviation `dP1[0..=max_dist_bins]`.
    pub dp1: Vec<f64>,
    /// Homotypic compartment affinity `kappa1` in `[-0.8, 0.8]`.
    pub kappa1: f64,
    /// Split 1D/3D insulation fraction `eta in [0.05, 0.95]`.
    pub eta: f64,
    /// Co-oriented barrier read-through ratio `rho`.
    pub rho: f64,
    /// Leftward-arresting barrier impedance `tau_{k+1/2}^{<-}` (forward `>` CTCF), length `N - 1`.
    pub tau_left: Vec<f64>,
    /// Rightward-arresting barrier impedance `tau_{k+1/2}^{->}` (reverse `<` CTCF), length `N - 1`.
    pub tau_right: Vec<f64>,
    /// Cached prefix sums of `tau_left + tau_right`, `tau_right + rho*tau_left`, `tau_left + rho*tau_right`.
    pub prefix_t: Vec<f64>,
    pub prefix_tr: Vec<f64>,
    pub prefix_tl: Vec<f64>,
    /// Rightward extrusion stripe strength `gamma_i^{->}` (anchored at `i`), length `N`.
    pub gamma_right: Vec<f64>,
    /// Leftward extrusion stripe strength `gamma_j^{<-}` (anchored at `j`), length `N`.
    pub gamma_left: Vec<f64>,
    /// Transverse-broadened rightward stripe rate `gamma_right_eff[0..N]` (absorbs `±1..3` bin shoulders).
    pub gamma_right_eff: Vec<f64>,
    /// Transverse-broadened leftward stripe rate `gamma_left_eff[0..N]` (absorbs `±1..3` bin shoulders).
    pub gamma_left_eff: Vec<f64>,
    /// Fitted monotone transverse shoulder weights `w_tr[0..r_tr]` at offsets `±1, ±2, ...` bins.
    pub stripe_transverse_weights: Vec<f64>,
    /// Active rightward stripe bin indices.
    pub active_right_stripes: Vec<usize>,
    /// Active leftward stripe bin indices.
    pub active_left_stripes: Vec<usize>,
    pub beta_st: f64,
    pub lambda_bins: f64,
    /// Smooth distance-trended NB overdispersion `phi[0..=max_dist_bins]`.
    pub phi: Vec<f64>,
    /// Fitted excluded-volume scaling exponent `alpha_psf in [1.0, 1.5]` from `P0(s)` slope (`10–200 kb`).
    pub alpha_psf: f64,
    /// Post-Sinkhorn unconditioned empirical diagonal contact sums `sum_i Y_{i, i+d}` (no `B_bg`/`kappa1`).
    pub p_emp_obs: Vec<f64>,
    /// Post-Sinkhorn unconditioned visibility denominators `sum_i v_i v_{i+d}` (no `B_bg`/`kappa1`).
    pub p_emp_denom: Vec<f64>,
    /// Analytic tail-bridged 1-kb-equivalent cis probability normalizer `Z_1kb` for AbLE calibration.
    pub z_1kb: f64,
}

impl Model1D {
    /// Recompute cached 1D barrier prefix sums and active stripe lists.
    pub fn refresh_caches(&mut self) {
        let n = self.n_bins;
        self.prefix_t.resize(n, 0.0);
        self.prefix_tr.resize(n, 0.0);
        self.prefix_tl.resize(n, 0.0);
        if n > 0 {
            self.prefix_t[0] = 0.0;
            self.prefix_tr[0] = 0.0;
            self.prefix_tl[0] = 0.0;
            for k in 0..(n - 1) {
                let tl = self.tau_left[k];
                let tr = self.tau_right[k];
                self.prefix_t[k + 1] = self.prefix_t[k] + (tl + tr);
                self.prefix_tr[k + 1] = self.prefix_tr[k] + (tr + self.rho * tl);
                self.prefix_tl[k + 1] = self.prefix_tl[k] + (tl + self.rho * tr);
            }
        }
        self.active_right_stripes.clear();
        self.active_left_stripes.clear();
        self.gamma_right_eff.resize(n, 0.0);
        self.gamma_left_eff.resize(n, 0.0);
        self.gamma_right_eff.fill(0.0);
        self.gamma_left_eff.fill(0.0);
        for i in 0..n {
            let gr = self.gamma_right[i];
            if gr > 0.0 {
                self.active_right_stripes.push(i);
                self.gamma_right_eff[i] += gr;
                for (off, &w) in self.stripe_transverse_weights.iter().enumerate() {
                    if w <= 0.0 {
                        continue;
                    }
                    let dt = off + 1;
                    if i >= dt {
                        self.gamma_right_eff[i - dt] += w * gr;
                    }
                    if i + dt < n {
                        self.gamma_right_eff[i + dt] += w * gr;
                    }
                }
            }
            let gl = self.gamma_left[i];
            if gl > 0.0 {
                self.active_left_stripes.push(i);
                self.gamma_left_eff[i] += gl;
                for (off, &w) in self.stripe_transverse_weights.iter().enumerate() {
                    if w <= 0.0 {
                        continue;
                    }
                    let dt = off + 1;
                    if i >= dt {
                        self.gamma_left_eff[i - dt] += w * gl;
                    }
                    if i + dt < n {
                        self.gamma_left_eff[i + dt] += w * gl;
                    }
                }
            }
        }
    }

    /// Un-barriered, un-striped polymer + compartment baseline rate `M_poly(i, j)` (`i < j`, `b_bg = 1.0`).
    #[inline]
    pub fn poly_rate(&self, i: usize, j: usize) -> f64 {
        let d = j - i;
        if d == 0 || d > self.max_dist_bins {
            return 0.0;
        }
        let ci = self.c[i];
        let cj = self.c[j];
        let p_base = (self.p0[d] + 0.5 * (ci + cj) * self.dp1[d]).max(1e-30);
        let k_prod = self.kappa1 * ci * cj;
        let comp = if k_prod == 0.0 { 1.0 } else { k_prod.exp() };
        p_base * comp
    }

    /// Polymer + compartment + background insulation rate `M_bg(i, j)` (`i < j`).
    #[inline]
    pub fn bg_rate(&self, i: usize, j: usize) -> f64 {
        let d = j - i;
        if d == 0 || d > self.max_dist_bins {
            return 0.0;
        }
        let ci = self.c[i];
        let cj = self.c[j];
        let p_base = (self.p0[d] + 0.5 * (ci + cj) * self.dp1[d]).max(1e-30);
        let k_prod = self.kappa1 * ci * cj;
        let comp = if k_prod == 0.0 { 1.0 } else { k_prod.exp() };
        let b_ext = (-(self.prefix_t[j] - self.prefix_t[i])).exp();
        let b_bg = (1.0 - self.eta) + self.eta * b_ext;
        p_base * comp * b_bg
    }

    /// Directional extrusion stripe rate `Delta_stripe(i, j)` (`i < j`, exact interior edges `T_j - T_i`,
    /// incorporating finite-width transverse stripe shoulders via `gamma_*_eff`).
    #[inline]
    pub fn stripe_rate(&self, i: usize, j: usize) -> f64 {
        let gr = self.gamma_right_eff[i];
        let gl = self.gamma_left_eff[j];
        if gr == 0.0 && gl == 0.0 {
            return 0.0;
        }
        let d = (j - i) as f64;
        let decay = d.powf(-self.beta_st) * (-d / self.lambda_bins).exp();
        let mut s = 0.0;
        if gr > 0.0 {
            s += gr * (-(self.prefix_tr[j] - self.prefix_tr[i])).exp();
        }
        if gl > 0.0 {
            s += gl * (-(self.prefix_tl[j] - self.prefix_tl[i])).exp();
        }
        s * decay
    }

    /// Total non-tether expected raw count `mu_0(i, j) = v_i v_j (M_bg + Delta_stripe)`.
    #[inline]
    pub fn mu_bg_stripe(&self, i: usize, j: usize) -> f64 {
        let vv = self.v[i] * self.v[j];
        if vv <= 0.0 {
            return 0.0;
        }
        vv * (self.bg_rate(i, j) + self.stripe_rate(i, j))
    }

    /// Distance-trended NB overdispersion `phi(d)`.
    #[inline]
    pub fn phi_at(&self, d: usize) -> f64 {
        self.phi[d.min(self.max_dist_bins)]
    }

    /// Raw dimensionless `(x_bb, x_sb)` 1D extrusion-corner basis features for loop `(a, b)`
    /// using symmetric `±10 kb` barrier windows and `±5 kb` L1 directional stripe windows.
    #[inline]
    pub fn extrusion_corner_features(&self, a: usize, b: usize) -> (f64, f64) {
        let (x_bb, x_sb, _, _, _, _, _, _) = self.extrusion_corner_features_full(a, b);
        (x_bb, x_sb)
    }

    /// Extended 1D extrusion-corner basis features `(x_bb, x_sb, p_a_tot, p_b_tot, la_lo, la_hi, rb_lo, rb_hi)`
    /// returning per-anchor total barrier probabilities and their exact disjoint edge ranges so
    /// downstream callers can deduplicate continuous diagonal insulation valleys against L1 `tau`.
    #[allow(clippy::type_complexity)]
    #[inline]
    pub fn extrusion_corner_features_full(
        &self,
        a: usize,
        b: usize,
    ) -> (f64, f64, f64, f64, usize, usize, usize, usize) {
        if b <= a || b >= self.n_bins {
            return (0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0);
        }
        let res = self.resolution.max(1);
        let d_bins = b - a;
        // Symmetric physical `±10 kb` edge window centered on bin `a` (edges `[a-w..a+w)`) and bin `b`,
        // clamped to prevent overlap across short `d_bins == 2` loops and safely bounded to `n_edges`.
        let n_edges = self.tau_left.len().min(self.tau_right.len());
        let w_bar = ((10_000u64 / res) as usize)
            .clamp(1, 15)
            .min((d_bins / 2).max(1));
        let la_lo = a.saturating_sub(w_bar).min(n_edges);
        let la_hi = (a + w_bar).min(n_edges);
        let rb_lo = b.saturating_sub(w_bar).max(la_hi).min(n_edges);
        let rb_hi = (b + w_bar).min(n_edges);
        let tau_a_l: f64 = if la_lo < la_hi {
            self.tau_left[la_lo..la_hi].iter().sum()
        } else {
            0.0
        };
        let tau_a_tot: f64 = if la_lo < la_hi {
            tau_a_l + self.tau_right[la_lo..la_hi].iter().sum::<f64>()
        } else {
            0.0
        };
        let tau_b_r: f64 = if rb_lo < rb_hi {
            self.tau_right[rb_lo..rb_hi].iter().sum()
        } else {
            0.0
        };
        let tau_b_tot: f64 = if rb_lo < rb_hi {
            self.tau_left[rb_lo..rb_hi].iter().sum::<f64>() + tau_b_r
        } else {
            0.0
        };

        let p_a_left = 1.0 - (-tau_a_l).exp();
        let p_b_right = 1.0 - (-tau_b_r).exp();
        let p_a_tot = 1.0 - (-tau_a_tot).exp();
        let p_b_tot = 1.0 - (-tau_b_tot).exp();

        let w_st = ((5_000u64 / res) as usize)
            .clamp(1, 8)
            .min((d_bins / 3).max(1));
        let ga_lo = a.saturating_sub(w_st);
        let ga_hi = (a + w_st + 1).min(self.n_bins);
        let ga_r = self.gamma_right[ga_lo..ga_hi]
            .iter()
            .copied()
            .fold(0.0f64, f64::max);
        let gb_lo = b.saturating_sub(w_st);
        let gb_hi = (b + w_st + 1).min(self.n_bins);
        let gb_l = self.gamma_left[gb_lo..gb_hi]
            .iter()
            .copied()
            .fold(0.0f64, f64::max);

        // Normalize L1 stripe amplitudes into dimensionless `[0, 1]` launch probabilities using `P0(10 kb)`.
        let max_d_ref = self.max_dist_bins.max(1);
        let d_lo_ref = self.ignore_diags.max(1).min(max_d_ref);
        let d_ref = ((10_000u64 / res) as usize).clamp(d_lo_ref, max_d_ref);
        let p_ref = self.p0.get(d_ref).copied().unwrap_or(1.0).max(1e-9);
        let st_scale = (d_ref as f64).powf(-self.beta_st) / p_ref;
        let p_a_sr = 1.0 - (-(ga_r * st_scale)).exp();
        let p_b_sl = 1.0 - (-(gb_l * st_scale)).exp();

        let x_bb = p_a_left * p_b_right;
        let x_sb = p_a_sr * p_b_sl + 0.4 * (p_a_sr * p_b_right + p_a_left * p_b_sl);
        (x_bb, x_sb, p_a_tot, p_b_tot, la_lo, la_hi, rb_lo, rb_hi)
    }

    /// Total edge barrier vector `tau_left + tau_right`.
    pub fn tau_total(&self) -> Vec<f64> {
        self.tau_left
            .iter()
            .zip(self.tau_right.iter())
            .map(|(&l, &r)| l + r)
            .collect()
    }
}

/// Fit the full 1D biophysical model via `5 kb -> fine` multigrid (when `resolution < coarse_res_bp`)
/// or directly at the working resolution.
pub fn fit_model_1d(bundle: &ChromBundle, cfg: &Model1DConfig) -> Model1D {
    let mat = &bundle.matrix;
    let mask = &bundle.mask;
    let n = mat.n_bins;
    let res = mat.resolution;

    // 1. Compute whole-chromosome 200 kb cis compartment eigenvector if available;
    //    auto-disable (`c_fine = 0`) on `< 10 Mb` / single-locus captures per Proposal v3.2 so
    //    local TAD domains are never absorbed into PC1 before Stage 2 barrier fitting!
    let c_fine = if let Some(ref cm) = bundle.coarse_cis {
        let ev = cm.compute_eigenvector();
        CoarseCisMatrix::prolongate_to_fine(&ev, cm.bin_size_bp, res, n)
    } else {
        vec![0.0; n]
    };

    if n < 8 || mat.max_dist_bins < 2 || mat.nnz() == 0 || mask.n_valid() < 4 {
        return empty_model(n, res, mat.max_dist_bins, mask.ignore_diags, c_fine, cfg);
    }

    // Decide whether to run coarse `~5 kb -> fine` multigrid initialization (supports 2 kb, 1 kb, 500 bp, 200 bp).
    let factor = if res < cfg.coarse_res_bp {
        (cfg.coarse_res_bp / res.max(1)).max(1) as usize
    } else {
        1
    };

    if factor > 1 && n / factor >= 32 {
        let coarse_mat = mat.coarsen(factor);
        let coarse_valid = BandMatrix::coarsen_mask(&mask.valid, factor);
        let coarse_mask = BinMask {
            valid: coarse_valid,
            cooler_weight: None,
            ignore_diags: BinMask::default_ignore_diags(coarse_mat.resolution),
        };
        if coarse_mat.nnz() > 0
            && coarse_mask.n_valid() >= 4
            && coarse_mat.max_dist_bins >= coarse_mask.ignore_diags + 4
        {
            let c_coarse: Vec<f64> = (0..coarse_mat.n_bins)
                .map(|ci| {
                    let s = ci * factor;
                    let e = ((ci + 1) * factor).min(n);
                    let len = (e - s).max(1) as f64;
                    c_fine[s..e].iter().sum::<f64>() / len
                })
                .collect();

            let coarse_model = fit_single_scale(&coarse_mat, &coarse_mask, c_coarse, None, cfg);
            debug!(
                chrom = %mat.chrom,
                coarse_res = coarse_mat.resolution,
                kappa1 = coarse_model.kappa1,
                eta = coarse_model.eta,
                n_barriers = coarse_model.tau_left.iter().zip(&coarse_model.tau_right).filter(|&(l, r)| l + r > 0.0).count(),
                n_stripes = coarse_model.active_right_stripes.len() + coarse_model.active_left_stripes.len(),
                "Completed coarse 3-stage 1D multigrid fit"
            );
            return fit_single_scale(mat, mask, c_fine, Some((&coarse_model, factor)), cfg);
        }
    }
    fit_single_scale(mat, mask, c_fine, None, cfg)
}

fn empty_model(
    n: usize,
    res: u64,
    max_dist: usize,
    ignore_diags: usize,
    c: Vec<f64>,
    cfg: &Model1DConfig,
) -> Model1D {
    let mut m = Model1D {
        n_bins: n,
        resolution: res,
        max_dist_bins: max_dist,
        w_near: max_dist.min(cfg.max_w_near_bins),
        ignore_diags,
        v: vec![0.0; n],
        c,
        p0: vec![0.0; max_dist + 1],
        dp1: vec![0.0; max_dist + 1],
        kappa1: 0.0,
        eta: 0.5,
        rho: cfg.rho,
        tau_left: vec![0.0; n.saturating_sub(1)],
        tau_right: vec![0.0; n.saturating_sub(1)],
        prefix_t: vec![0.0; n],
        prefix_tr: vec![0.0; n],
        prefix_tl: vec![0.0; n],
        gamma_right: vec![0.0; n],
        gamma_left: vec![0.0; n],
        gamma_right_eff: vec![0.0; n],
        gamma_left_eff: vec![0.0; n],
        stripe_transverse_weights: Vec::new(),
        active_right_stripes: Vec::new(),
        active_left_stripes: Vec::new(),
        beta_st: cfg.beta_st,
        lambda_bins: (cfg.default_lambda_bp / (res.max(1) as f64)).max(10.0),
        phi: vec![0.1; max_dist + 1],
        alpha_psf: 1.2,
        p_emp_obs: vec![0.0; max_dist + 1],
        p_emp_denom: vec![0.0; max_dist + 1],
        z_1kb: 0.0,
    };
    m.refresh_caches();
    m
}

/// Core 3-stage 1D solver at a single resolution (either cold-start at coarse `5 kb`
/// or warm-started by prolongating a coarse `Model1D` + fine-grid birth score scans).
fn fit_single_scale(
    mat: &BandMatrix,
    mask: &BinMask,
    c: Vec<f64>,
    coarse_init: Option<(&Model1D, usize)>,
    cfg: &Model1DConfig,
) -> Model1D {
    let n = mat.n_bins;
    let res = mat.resolution;
    let max_d = mat.max_dist_bins.min(n.saturating_sub(1));
    let ignore_d = mask.ignore_diags.min(max_d);

    let mut m = empty_model(n, res, max_d, ignore_d, c, cfg);

    // Initialize visibility `v_i`: warm-start from `1 / cooler_weight` if available, else `1.0` on valid bins.
    for i in 0..n {
        if !mask.valid[i] {
            m.v[i] = 0.0;
        } else if let Some(ref cw) = mask.cooler_weight
            && cw[i].is_finite()
            && cw[i] > 0.0
        {
            m.v[i] = 1.0 / cw[i];
        } else {
            m.v[i] = 1.0;
        }
    }
    gauge_fix_visibility(&mut m.v, &mask.valid);

    // Prolongate smooth global scalars & coarse barrier hints when warm-starting fine grid.
    if let Some((cm, factor)) = coarse_init {
        m.kappa1 = cm.kappa1;
        m.eta = cm.eta;
        m.lambda_bins = (cm.lambda_bins * (factor as f64)).max(10.0);
        // Prolongate coarse barriers to their exact fine boundary edge (refined below).
        for ck in 0..cm.tau_left.len() {
            let tl = cm.tau_left[ck];
            let tr = cm.tau_right[ck];
            if tl + tr > 0.0 {
                let fk = ((ck + 1) * factor).saturating_sub(1);
                if fk < m.tau_left.len() {
                    m.tau_left[fk] = tl;
                    m.tau_right[fk] = tr;
                }
            }
        }
        // Do NOT prolongate coarse `5 kb` stripes into fine Stage-1 Sinkhorn / Stage-2 barriers:
        // Stage 3 (`fit_directional_stripes`) refits fine stripes from scratch, and prolongating
        // coarse stripes into fine Stage-1/2 contaminates visibility and barrier estimates on dense loci.
        m.refresh_caches();
    }

    // --- Stage 1: Baseline P0(s), gauge-fixed dP1(s), kappa1, fine-grid phi(s), & damped Sinkhorn v_i ---
    let d_short = (5_000u64 / res.max(1)).clamp(2, 25) as usize;
    estimate_p0_and_dp1(mat, mask, &mut m, d_short);
    if coarse_init.is_none() {
        estimate_kappa1(mat, mask, &mut m);
        estimate_p0_and_dp1(mat, mask, &mut m, d_short);
    }

    // Always estimate overdispersion `phi(s)` directly at the working resolution (never prolongate!).
    m.w_near = max_d.min(cfg.max_w_near_bins).max(ignore_d + 1);
    estimate_phi_by_dist(mat, mask, &mut m);

    // Choose adaptive `w_near`: on single-locus capture / RCMC (`n_valid <= 6_000`),
    // keep the entire captured band inside the Exact NB Zone (`w_near = max_d`, exact NB everywhere!).
    // On whole chromosomes (`n_valid > 6_000`), cap `w_near <= max_w_near_bins` and use Prony distal tail.
    let w_near_lo = (ignore_d + 2).max(d_short + 1).min(max_d);
    if mask.n_valid() <= 6_000 {
        m.w_near = max_d;
    } else {
        let w_near_hi = cfg.max_w_near_bins.min(max_d).max(w_near_lo);
        let mut adaptive_near = w_near_lo;
        for d in w_near_lo..=w_near_hi {
            if m.phi[d] * m.p0[d] > 0.01 {
                adaptive_near = d;
            }
        }
        m.w_near = adaptive_near.min(w_near_hi);
    }

    // Run damped NB-Sinkhorn `v_i` sweeps (Stage 1: with `tau = gamma = 0` on cold start).
    let n_v_init = if coarse_init.is_some() { 2 } else { 4 };
    for _ in 0..n_v_init {
        damped_nb_sinkhorn_step(mat, mask, &mut m, cfg);
        estimate_p0_and_dp1(mat, mask, &mut m, d_short);
    }
    estimate_phi_by_dist(mat, mask, &mut m);
    m.alpha_psf = estimate_alpha_psf(&m.p0, res, max_d);

    // --- Stage 2: Sparse L1 Barriers `(tau_left, tau_right)` on compartment-residual insulation ---
    // Alternate barrier updates with `B_bg`-conditioned `P0(s)` re-estimation so `P0(s)` rises cleanly
    // to the true un-insulated intra-TAD polymer baseline instead of remaining depressed by cross-TAD pairs!
    let n_barrier_iters = if coarse_init.is_some() { 2 } else { 4 };
    for iter in 0..n_barrier_iters {
        barrier_proximal_step(mat, mask, &mut m, cfg, iter == 0 && coarse_init.is_none());
        estimate_p0_and_dp1(mat, mask, &mut m, d_short);
    }
    if coarse_init.is_none() {
        refine_eta(mat, mask, &mut m);
    }

    // --- Stage 3: Directional Extrusion Stripes `(gamma_right, gamma_left)` + Processivity `lambda` + Transverse Width + Polarity Split ---
    // Always scans all valid bins (including short `3–150 kb` promoter/sub-TAD stripes on fine grid!).
    let flanks = fit_directional_stripes(mat, mask, &mut m, cfg);
    estimate_lambda_from_stripes(mat, mask, &mut m);
    fit_stripe_transverse_profile(mat, mask, &mut m);
    refine_barrier_polarity(mask, &mut m, &flanks);

    // Final model-conditioned damped NB-Sinkhorn sweep (conditional on `M_bg + M_stripe` so hubs/stripes
    // do not depress `v_i`) + fresh fine-grid `phi(s)` calibration.
    damped_nb_sinkhorn_step(mat, mask, &mut m, cfg);
    estimate_p0_and_dp1(mat, mask, &mut m, d_short);
    estimate_phi_by_dist(mat, mask, &mut m);
    m.alpha_psf = estimate_alpha_psf(&m.p0, res, max_d);
    m.refresh_caches();

    // Compute strictly unconditioned post-Sinkhorn empirical P(s) (`no B_bg, no kappa1, no dP1`)
    // and analytic tail-bridged 1-kb cis normalizer `Z_1kb` for Polovnikov scaling & AbLE probability.
    let (emp_obs, emp_den) = crate::ps_scaling::compute_empirical_ps(mat, mask, &m.v, max_d);
    m.z_1kb = crate::ps_scaling::compute_z_1kb(&emp_obs, &emp_den, res, m.ignore_diags, m.alpha_psf);
    m.p_emp_obs = emp_obs;
    m.p_emp_denom = emp_den;

    m
}

/// Gauge-fix `v_i` on valid bins so `mean_{i in valid} log(v_i) = 0`, returning scale `g`.
fn gauge_fix_visibility(v: &mut [f64], valid: &[bool]) -> f64 {
    let mut sum_log = 0.0f64;
    let mut cnt = 0usize;
    for (i, &val) in v.iter().enumerate() {
        if valid[i] && val > 0.0 && val.is_finite() {
            sum_log += val.ln();
            cnt += 1;
        }
    }
    if cnt == 0 {
        return 1.0;
    }
    let g = (sum_log / (cnt as f64)).exp().max(1e-12);
    for (i, slot) in v.iter_mut().enumerate() {
        if valid[i] && *slot > 0.0 {
            *slot = (*slot / g).clamp(1e-3, 1e3);
        } else {
            *slot = 0.0;
        }
    }
    g
}

/// Fixed row slab size for 100% bit-deterministic Rayon reductions (independent of `-t`).
const DET_SLAB_ROWS: usize = 2048;

/// Estimate exact `< 5 kb` oligonucleosome diagonals + smooth `>= 5 kb` `P0(s)`,
/// plus zero-weighted-mean gauge-fixed A/B shoulder `dP1(s)`.
fn estimate_p0_and_dp1(mat: &BandMatrix, mask: &BinMask, m: &mut Model1D, d_short: usize) {
    let n = mat.n_bins;
    let max_d = m.max_dist_bins;
    let n_slabs = n.div_ceil(DET_SLAB_ROWS);

    // Deterministic slab-partitioned reduction (identical floating-point order across `-t`).
    let slab_outs: Vec<(Vec<f64>, Vec<f64>)> = (0..n_slabs)
        .into_par_iter()
        .map(|s| {
            let r_lo = s * DET_SLAB_ROWS;
            let r_hi = ((s + 1) * DET_SLAB_ROWS).min(n);
            let mut o0 = vec![0.0f64; max_d + 1];
            let mut o1 = vec![0.0f64; max_d + 1];
            for i in r_lo..r_hi {
                let vi = m.v[i];
                if !mask.valid[i] || vi <= 0.0 {
                    continue;
                }
                let ci = m.c[i];
                let (cols, cnts) = mat.row_slice(i);
                for (&ju, &cnt) in cols.iter().zip(cnts.iter()) {
                    let j = ju as usize;
                    let d = j - i;
                    if d > max_d || !mask.valid[j] || m.v[j] <= 0.0 {
                        continue;
                    }
                    let y = cnt as f64;
                    let comp = (m.kappa1 * ci * m.c[j]).exp();
                    let inv_comp = 1.0 / comp.max(1e-6);
                    o0[d] += y * inv_comp;
                    o1[d] += y * inv_comp * 0.5 * (ci + m.c[j]);
                }
            }
            (o0, o1)
        })
        .collect();

    let mut obs_sum = vec![0.0f64; max_d + 1];
    let mut obs_c_sum = vec![0.0f64; max_d + 1];
    for (o0, o1) in slab_outs {
        for d in 1..=max_d {
            obs_sum[d] += o0[d];
            obs_c_sum[d] += o1[d];
        }
    }

    // Exact diagonal denominator `sum_i v_i v_{i+d} B_bg(i, i+d)` and compartment-moment denominators
    // so `P0(s)` represents the true un-insulated intra-TAD polymer baseline!
    // Only strides on large whole-chromosome masks (`n_valid > 40_000`) and skips `exp()` when
    // no barriers are active yet.
    let has_barriers = m.prefix_t.last().copied().unwrap_or(0.0) > 0.0;
    let use_stride = mask.n_valid() > 40_000;
    let denoms: Vec<(f64, f64, f64)> = (0..=max_d)
        .into_par_iter()
        .map(|d| {
            if d == 0 || d >= n {
                return (0.0, 0.0, 0.0);
            }
            let step = if use_stride && d > 20 { 4usize } else { 1usize };
            let scale = step as f64;
            let mut dv = 0.0f64;
            let mut dvc = 0.0f64;
            let mut dvc2 = 0.0f64;
            let mut i = 0usize;
            while i < n - d {
                let vv = m.v[i] * m.v[i + d];
                if vv > 0.0 {
                    let b_bg = if has_barriers {
                        let dt = m.prefix_t[i + d] - m.prefix_t[i];
                        if dt > 0.0 {
                            (1.0 - m.eta) + m.eta * (-dt).exp()
                        } else {
                            1.0
                        }
                    } else {
                        1.0
                    };
                    let w_pair = vv * b_bg;
                    let cbar = 0.5 * (m.c[i] + m.c[i + d]);
                    dv += w_pair;
                    dvc += w_pair * cbar;
                    dvc2 += w_pair * cbar * cbar;
                }
                i += step;
            }
            (dv * scale, dvc * scale, dvc2 * scale)
        })
        .collect();

    let mut raw_p0 = vec![0.0f64; max_d + 1];
    let mut raw_rel_dp1 = vec![0.0f64; max_d + 1];
    let mut last_pos = 1e-6f64;

    for d in 1..=max_d {
        let (dv, dvc, dvc2) = denoms[d];
        if dv > 0.0 && obs_sum[d] > 0.0 {
            raw_p0[d] = obs_sum[d] / dv;
            last_pos = raw_p0[d];
        } else {
            raw_p0[d] = last_pos * 0.99;
        }
        // Solve 2×2 weighted regression `obs ~ P0 * dv + dP1 * dvc` for `dP1 / P0` when compartment varies.
        let det = dv * dvc2 - dvc * dvc;
        if det > 1e-9 * dv * dv && raw_p0[d] > 0.0 {
            let p0_est = (dvc2 * obs_sum[d] - dvc * obs_c_sum[d]) / det;
            let dp1_est = (dv * obs_c_sum[d] - dvc * obs_sum[d]) / det;
            if p0_est > 0.0 {
                raw_p0[d] = p0_est;
                raw_rel_dp1[d] = (dp1_est / p0_est).clamp(-0.8, 0.8);
            }
        }
    }

    // Keep exact unconstrained diagonals for `d <= d_short`, and log-space smooth `d > d_short`
    // with symmetric centering (`lo = d - half_w`, avoiding a one-sided cliff at `d_short + 1`).
    m.p0[0] = 0.0;
    m.dp1[0] = 0.0;
    for d in 1..=max_d {
        if d <= d_short {
            m.p0[d] = raw_p0[d].max(1e-12);
        } else {
            let half_w = ((d as f64) * 0.08).round() as usize;
            let lo = d.saturating_sub(half_w).max(1);
            let hi = (d + half_w).min(max_d);
            let mut sum_ln = 0.0f64;
            let mut cnt = 0usize;
            for &val in &raw_p0[lo..=hi] {
                if val > 0.0 {
                    sum_ln += val.ln();
                    cnt += 1;
                }
            }
            m.p0[d] = if cnt > 0 {
                (sum_ln / (cnt as f64)).exp().max(1e-12)
            } else {
                raw_p0[d].max(1e-12)
            };
        }
    }

    // Smooth `rel_dp1 = dP1 / P0` across log-distance bins and enforce exact zero-weighted-mean gauge!
    let mut smooth_rel = vec![0.0f64; max_d + 1];
    let has_comp = m.c.iter().any(|&x| x.abs() > 1e-3);
    if has_comp {
        for (d, slot) in smooth_rel.iter_mut().enumerate().take(max_d + 1).skip(1) {
            let half_w = ((d as f64) * 0.15).round().max(2.0) as usize;
            let lo = d.saturating_sub(half_w).max(1);
            let hi = (d + half_w).min(max_d);
            let s: f64 = raw_rel_dp1[lo..=hi].iter().sum();
            *slot = (s / ((hi - lo + 1) as f64)).clamp(-0.75, 0.75);
        }
        // Hard orthogonality gauge constraint: `sum_{d >= ignore_d} w(d) * (dP1(d)/P0(d)) = 0`
        // (two-pass so post-clamp residuals stay identically zero-mean).
        let mut centered = smooth_rel;
        for _ in 0..2 {
            let mut w_sum = 0.0f64;
            let mut wr_sum = 0.0f64;
            for d in m.ignore_diags.max(1)..=max_d {
                let w = denoms[d].0 * m.p0[d];
                w_sum += w;
                wr_sum += w * centered[d];
            }
            if w_sum > 0.0 {
                let mean_rel = wr_sum / w_sum;
                for slot in centered.iter_mut().take(max_d + 1).skip(1) {
                    *slot = (*slot - mean_rel).clamp(-0.75, 0.75);
                }
            }
        }
        for d in 1..=max_d {
            m.dp1[d] = centered[d] * m.p0[d];
        }
    } else {
        m.dp1.fill(0.0);
    }
}

/// Estimate homotypic compartment affinity `kappa1 in [-0.7, 0.7]` from distal log-O/E vs `c_i * c_j`.
fn estimate_kappa1(mat: &BandMatrix, mask: &BinMask, m: &mut Model1D) {
    let has_comp = m.c.iter().any(|&x| x.abs() > 1e-3);
    if !has_comp {
        m.kappa1 = 0.0;
        return;
    }
    let n = mat.n_bins;
    let d_lo = ((200_000u64 / m.resolution.max(1)) as usize)
        .max(m.ignore_diags)
        .min(m.max_dist_bins);
    let max_d = m.max_dist_bins;
    if d_lo >= max_d {
        m.kappa1 = 0.0;
        return;
    }

    // Deterministic slab reduction for `kappa1`, tracking empirical `mean(c_i c_j)` in both strata.
    let n_slabs = n.div_ceil(DET_SLAB_ROWS);
    let slab_k: Vec<[f64; 6]> = (0..n_slabs)
        .into_par_iter()
        .map(|s| {
            let r_lo = s * DET_SLAB_ROWS;
            let r_hi = ((s + 1) * DET_SLAB_ROWS).min(n);
            let mut acc = [0.0f64; 6]; // obs_pos, obs_neg, exp_pos, exp_neg, cc_exp_pos, cc_exp_neg
            let step = ((max_d - d_lo) / 64).max(1);
            for i in r_lo..r_hi {
                if !mask.valid[i] || m.v[i] <= 0.0 {
                    continue;
                }
                let ci = m.c[i];
                let (cols, cnts) = mat.row_slice(i);
                for (&ju, &cnt) in cols.iter().zip(cnts.iter()) {
                    let j = ju as usize;
                    let d = j - i;
                    if d < d_lo || d > max_d || !mask.valid[j] || m.v[j] <= 0.0 {
                        continue;
                    }
                    let prod = ci * m.c[j];
                    if prod > 0.1 {
                        acc[0] += cnt as f64;
                    } else if prod < -0.1 {
                        acc[1] += cnt as f64;
                    }
                }
                let mut d = d_lo + step / 2;
                while d <= max_d && i + d < n {
                    let j = i + d;
                    let vv = m.v[i] * m.v[j];
                    if vv > 0.0 {
                        let prod = ci * m.c[j];
                        let e = vv * m.p0[d] * (step as f64);
                        if prod > 0.1 {
                            acc[2] += e;
                            acc[4] += e * prod;
                        } else if prod < -0.1 {
                            acc[3] += e;
                            acc[5] += e * prod;
                        }
                    }
                    d += step;
                }
            }
            acc
        })
        .collect();
    let mut tot = [0.0f64; 6];
    for a in slab_k {
        for k in 0..6 {
            tot[k] += a[k];
        }
    }

    if tot[0] > 10.0 && tot[1] > 10.0 && tot[2] > 0.0 && tot[3] > 0.0 {
        let ratio = (tot[0] / tot[2]) / (tot[1] / tot[3]);
        let delta_cc = (tot[4] / tot[2] - tot[5] / tot[3]).max(0.25);
        m.kappa1 = (ratio.ln() / delta_cc).clamp(-0.7, 0.7);
    } else {
        m.kappa1 = 0.0;
    }
}

/// Estimate smooth distance-trended NB overdispersion `phi(s)` using the exact,
/// TAD-immune adjacent-diagonal difference estimator:
/// for adjacent same-distance pixels `(i, i+d)` and `(i+1, i+1+d)` with normalized counts
/// `R1 = Y1 / (v_i v_{i+d})` and `R2 = Y2 / (v_{i+1} v_{i+1+d})`:
/// `E[(R1 - R2)^2 - 0.5*(R1 + R2)*(1/a1 + 1/a2)] = 2 * phi * M_true^2`,
/// `E[2 * R1 * R2] = 2 * M_true^2` — canceling unmodeled TAD/compartment baseline shifts!
///
/// Outlier pairs straddling sharp CTCF walls or focal summits are Winsorized at `4.5 sigma`,
/// and slab-partitioned for 100% determinism across thread counts.
fn estimate_phi_by_dist(mat: &BandMatrix, mask: &BinMask, m: &mut Model1D) {
    let n = mat.n_bins;
    let max_d = m.max_dist_bins;
    let w_near = m.w_near.min(max_d);
    if n < 3 {
        return;
    }

    let n_slabs = (n - 1).div_ceil(DET_SLAB_ROWS);
    let slab_outs: Vec<(Vec<f64>, Vec<f64>)> = (0..n_slabs)
        .into_par_iter()
        .map(|s| {
            let r_lo = s * DET_SLAB_ROWS;
            let r_hi = ((s + 1) * DET_SLAB_ROWS).min(n - 1);
            let mut num = vec![0.0f64; max_d + 1];
            let mut den = vec![0.0f64; max_d + 1];

            for i in r_lo..r_hi {
                let vi = m.v[i];
                let vi1 = m.v[i + 1];
                if !mask.valid[i] || !mask.valid[i + 1] || vi <= 0.0 || vi1 <= 0.0 {
                    continue;
                }
                let (c0, v0) = mat.row_slice(i);
                let (c1, v1) = mat.row_slice(i + 1);
                let mut p0 = 0usize;
                let mut p1 = 0usize;
                let d_end = w_near.min(n - 2 - i);
                for d in 1..=d_end {
                    let j0 = i + d;
                    let j1 = i + 1 + d;
                    let y0 = if p0 < c0.len() && (c0[p0] as usize) == j0 {
                        let v = v0[p0] as f64;
                        p0 += 1;
                        v
                    } else {
                        0.0
                    };
                    let y1 = if p1 < c1.len() && (c1[p1] as usize) == j1 {
                        let v = v1[p1] as f64;
                        p1 += 1;
                        v
                    } else {
                        0.0
                    };
                    let vj0 = m.v[j0];
                    let vj1 = m.v[j1];
                    if !mask.valid[j0] || !mask.valid[j1] || vj0 <= 0.0 || vj1 <= 0.0 {
                        continue;
                    }
                    let a0 = vi * vj0;
                    let a1 = vi1 * vj1;
                    let r0 = y0 / a0;
                    let r1 = y1 / a1;
                    let r_bar = 0.5 * (r0 + r1);
                    let inv_a_sum = 1.0 / a0 + 1.0 / a1;
                    let diff = r0 - r1;
                    // Winsorize extreme focal-summit / TAD-wall jumps at `4.5 sigma` (instead of dropping
                    // high-diff pairs while keeping all diff=0 pairs, which biased `phi` downward).
                    let std_ref = (r_bar * inv_a_sum + 0.40 * r_bar * r_bar).max(1e-12).sqrt();
                    let diff_w = diff.clamp(-4.5 * std_ref, 4.5 * std_ref);
                    num[d] += diff_w * diff_w - r_bar * inv_a_sum;
                    den[d] += 2.0 * r0 * r1;
                }
            }
            (num, den)
        })
        .collect();

    let mut num_d = vec![0.0f64; max_d + 1];
    let mut den_d = vec![0.0f64; max_d + 1];
    for (num, den) in slab_outs {
        for d in 1..=max_d {
            num_d[d] += num[d];
            den_d[d] += den[d];
        }
    }

    let mut raw_phi = vec![0.05f64; max_d + 1];
    let mut last_phi = 0.05f64;
    for d in 1..=max_d {
        if den_d[d] > 10.0 {
            let est = (num_d[d] / den_d[d]).clamp(1e-3, 1.5);
            raw_phi[d] = est;
            last_phi = est;
        } else {
            raw_phi[d] = last_phi;
        }
    }
    if max_d == 0 {
        return;
    }
    m.phi[0] = raw_phi[1];
    for (d, slot) in m.phi.iter_mut().enumerate().take(max_d + 1).skip(1) {
        let hw = ((d as f64) * 0.25).round().max(2.0) as usize;
        let lo = d.saturating_sub(hw).max(1);
        let hi = (d + hw).min(max_d);
        let s: f64 = raw_phi[lo..=hi].iter().sum();
        *slot = (s / ((hi - lo + 1) as f64)).clamp(1e-3, 1.5);
    }
}

/// Estimate global excluded-volume scaling exponent `alpha_psf in [1.0, 1.5]` from `P0(s)` on `10–200 kb`.
fn estimate_alpha_psf(p0: &[f64], res: u64, max_d: usize) -> f64 {
    if max_d < 3 {
        return 1.2;
    }
    let d_lo = ((10_000u64 / res.max(1)) as usize).clamp(2, max_d - 1);
    let d_hi = ((200_000u64 / res.max(1)) as usize).clamp(d_lo + 1, max_d);
    let mut sx = 0.0;
    let mut sy = 0.0;
    let mut sxx = 0.0;
    let mut sxy = 0.0;
    let mut cnt = 0usize;
    for (d, &val) in p0.iter().enumerate().take(d_hi + 1).skip(d_lo) {
        if val > 0.0 {
            let x = (d as f64).ln();
            let y = val.ln();
            sx += x;
            sy += y;
            sxx += x * x;
            sxy += x * y;
            cnt += 1;
        }
    }
    if cnt < 4 {
        return 1.2;
    }
    let nf = cnt as f64;
    let denom = nf * sxx - sx * sx;
    if denom.abs() < 1e-12 {
        return 1.2;
    }
    let slope = (nf * sxy - sx * sy) / denom;
    (-slope).clamp(1.0, 1.5)
}

/// One NB-weighted geometric-mean-damped Sinkhorn update for `v_i` (excluding `|j - i| < ignore_diags`),
/// combining Exact NB Zone (`ignore_d <= d <= w_near` + distal nonzeros + active stripes) with
/// the `O((P+1)*R*N)` Prony distal normalizer via exact inclusion-exclusion!
fn damped_nb_sinkhorn_step(mat: &BandMatrix, mask: &BinMask, m: &mut Model1D, cfg: &Model1DConfig) {
    let n = mat.n_bins;
    let max_d = m.max_dist_bins;
    let w_near = m.w_near.min(max_d);
    let ignore_d = m.ignore_diags;

    // 1. Distal zero-tail denominator via Prony (`w_near < d <= max_d`).
    let mut den = if w_near < max_d {
        let prony = PronyExpansion::fit(&m.p0, &m.dp1, w_near, max_d, cfg.prony_rates);
        let tau_tot = m.tau_total();
        let out = prony.evaluate_distal(&m.v, &m.c, &tau_tot, m.kappa1, m.eta);
        out.grad_v
    } else {
        vec![0.0; n]
    };

    // 2. Exact NB Zone (`ignore_d <= d <= w_near` + distal nonzeros via inclusion-exclusion)
    // using sliced deterministic row slabs (`[r_lo .. span_end]`) so RAM stays O(N + max_d)
    // even at 200 bp – 500 bp while floating-point summation stays bit-identical across `-t`.
    let n_slabs = n.div_ceil(DET_SLAB_ROWS);
    let slab_sink: Vec<(usize, Vec<f64>, Vec<f64>)> = (0..n_slabs)
        .into_par_iter()
        .map(|s| {
            let r_lo = s * DET_SLAB_ROWS;
            let r_hi = ((s + 1) * DET_SLAB_ROWS).min(n);
            let span_end = (r_hi + max_d).min(n);
            let span_len = span_end - r_lo;
            let mut num_s = vec![0.0f64; span_len];
            let mut den_s = vec![0.0f64; span_len];
            for i in r_lo..r_hi {
                let vi = m.v[i];
                if !mask.valid[i] || vi <= 0.0 {
                    continue;
                }
                let li = i - r_lo;
                let (cols, cnts) = mat.row_slice(i);
                let mut p_idx = 0usize;
                while p_idx < cols.len() && (cols[p_idx] as usize) < i + ignore_d {
                    p_idx += 1;
                }

                let j_start = i + ignore_d;
                let j_end = (i + w_near).min(n - 1);
                for j in j_start..=j_end {
                    let y = if p_idx < cols.len() && (cols[p_idx] as usize) == j {
                        let v = cnts[p_idx] as f64;
                        p_idx += 1;
                        v
                    } else {
                        0.0
                    };
                    let vj = m.v[j];
                    if !mask.valid[j] || vj <= 0.0 {
                        continue;
                    }
                    let lj = j - r_lo;
                    let d = j - i;
                    let m_ij = m.bg_rate(i, j) + m.stripe_rate(i, j);
                    let mu = vi * vj * m_ij;
                    let w = 1.0 / (1.0 + m.phi_at(d) * mu);
                    if y > 0.0 {
                        let wy = w * y;
                        num_s[li] += wy;
                        num_s[lj] += wy;
                    }
                    den_s[li] += w * vj * m_ij;
                    den_s[lj] += w * vi * m_ij;
                }

                while p_idx < cols.len() {
                    let j = cols[p_idx] as usize;
                    let y = cnts[p_idx] as f64;
                    p_idx += 1;
                    let d = j - i;
                    let vj = m.v[j];
                    if d > max_d || !mask.valid[j] || vj <= 0.0 {
                        continue;
                    }
                    let lj = j - r_lo;
                    let bg = m.bg_rate(i, j);
                    let st = m.stripe_rate(i, j);
                    let m_ij = bg + st;
                    let mu = vi * vj * m_ij;
                    let w = 1.0 / (1.0 + m.phi_at(d) * mu);
                    let wy = w * y;
                    num_s[li] += wy;
                    num_s[lj] += wy;
                    den_s[li] += w * vj * m_ij - vj * bg;
                    den_s[lj] += w * vi * m_ij - vi * bg;
                }
            }
            (r_lo, num_s, den_s)
        })
        .collect();

    let mut num_exact = vec![0.0f64; n];
    for (r_lo, num_s, den_s) in slab_sink {
        for (off, (&ns, &ds)) in num_s.iter().zip(den_s.iter()).enumerate() {
            num_exact[r_lo + off] += ns;
            den[r_lo + off] += ds;
        }
    }

    // Include distal zero-count pixels along sparse active (and transverse-broadened) stripes (`w_near < d <= max_d`).
    for i in 0..n {
        if m.gamma_right_eff[i] <= 0.0 {
            continue;
        }
        let vi = m.v[i];
        if vi <= 0.0 {
            continue;
        }
        let j_lo = i + w_near + 1;
        let j_hi = (i + max_d).min(n - 1);
        if j_lo > j_hi {
            continue;
        }
        let (cols, _) = mat.row_slice(i);
        let mut p_idx = cols.partition_point(|&c| (c as usize) < j_lo);
        for j in j_lo..=j_hi {
            if p_idx < cols.len() && (cols[p_idx] as usize) == j {
                p_idx += 1;
                continue;
            }
            let vj = m.v[j];
            if vj <= 0.0 {
                continue;
            }
            let st = m.stripe_rate(i, j);
            let bg = m.bg_rate(i, j);
            let mu = vi * vj * (bg + st);
            let w = 1.0 / (1.0 + m.phi_at(j - i) * mu);
            den[i] += w * vj * (bg + st) - vj * bg;
            den[j] += w * vi * (bg + st) - vi * bg;
        }
    }
    for j in 0..n {
        if m.gamma_left_eff[j] <= 0.0 {
            continue;
        }
        let vj = m.v[j];
        if vj <= 0.0 || j <= w_near {
            continue;
        }
        let i_hi = j.saturating_sub(w_near + 1);
        let i_lo = j.saturating_sub(max_d);
        let ju = j as u32;
        for i in i_lo..=i_hi {
            let vi = m.v[i];
            if vi <= 0.0 || m.gamma_right_eff[i] > 0.0 {
                continue;
            }
            // Skip distal nonzero pixels (already included in the Exact Zone pass above!).
            let (cols, _) = mat.row_slice(i);
            if cols.binary_search(&ju).is_ok() {
                continue;
            }
            let st = m.stripe_rate(i, j);
            let bg = m.bg_rate(i, j);
            let mu = vi * vj * (bg + st);
            let w = 1.0 / (1.0 + m.phi_at(j - i) * mu);
            den[i] += w * vj * (bg + st) - vj * bg;
            den[j] += w * vi * (bg + st) - vi * bg;
        }
    }

    // Damped geometric-mean Sinkhorn update (clamping dimensionless step ratio) + log-mean gauge fix.
    for i in 0..n {
        if mask.valid[i] && m.v[i] > 0.0 && den[i] > 1e-12 {
            if num_exact[i] > 0.0 {
                let v_target = num_exact[i] / den[i];
                let step_ratio = (v_target / m.v[i]).clamp(0.05, 20.0);
                m.v[i] = (m.v[i] * step_ratio.sqrt()).clamp(1e-3, 1e3);
            } else {
                m.v[i] = (m.v[i] * 0.5).max(1e-3);
            }
        }
    }
    let g = gauge_fix_visibility(&mut m.v, &mask.valid);
    let g2 = g * g;
    for slot in &mut m.p0 {
        *slot *= g2;
    }
    for slot in &mut m.dp1 {
        *slot *= g2;
    }
    for slot in &mut m.gamma_right {
        *slot *= g2;
    }
    for slot in &mut m.gamma_left {
        *slot *= g2;
    }
    for slot in &mut m.gamma_right_eff {
        *slot *= g2;
    }
    for slot in &mut m.gamma_left_eff {
        *slot *= g2;
    }
}

/// Proximal L1 barrier gradient step on total edge impedance `tau_{k+1/2} = tau_left + tau_right`,
/// combining exact `Dd` Prony distal adjoint `+G[k]` with Exact NB Zone straddling scores.
fn barrier_proximal_step(
    mat: &BandMatrix,
    mask: &BinMask,
    m: &mut Model1D,
    cfg: &Model1DConfig,
    is_cold_start: bool,
) {
    let n = mat.n_bins;
    if n < 4 {
        return;
    }
    let max_d = m.max_dist_bins;
    let ignore_d = m.ignore_diags;
    if max_d <= ignore_d {
        return;
    }
    // On cold start (before `P0` rises above cross-TAD average), focus initial barrier birth on
    // TAD-scale separations (`<= 300 kb`) so long-range cross-TAD dilution cannot cancel insulation dips.
    let lo_tad = (ignore_d + 4).min(max_d);
    let tad_scale_bins = ((300_000u64 / m.resolution.max(1)) as usize).clamp(lo_tad, max_d);
    let w_eff_near = if is_cold_start {
        m.w_near.min(tad_scale_bins)
    } else {
        m.w_near.min(max_d)
    };
    let w_eff_max = if is_cold_start { tad_scale_bins } else { max_d };
    let tau_tot = m.tau_total();

    // 1. Exact distal zero-tail gradient `+G[k] = ∂(-S)/∂tau_{k+1/2}` via Prony `Dd` adjoint.
    let prony_grad = if w_eff_near < w_eff_max {
        let prony = PronyExpansion::fit(&m.p0, &m.dp1, w_eff_near, w_eff_max, cfg.prony_rates);
        let out = prony.evaluate_distal(&m.v, &m.c, &tau_tot, m.kappa1, m.eta);
        debug_assert!(
            out.boundary_residual <= 1e-8 * out.total_sum.abs().max(1.0),
            "Prony adjoint boundary residual exceeded tolerance: {}",
            out.boundary_residual
        );
        out.grad_tau
    } else {
        vec![0.0; n - 1]
    };
    let mut grad_tau = prony_grad.clone();

    // 2. Exact NB Zone straddling gradient + Fisher curvature via sliced deterministic slab arrays!
    let n_slabs = n.div_ceil(DET_SLAB_ROWS);
    let slab_bar: Vec<(usize, Vec<f64>, Vec<f64>)> = (0..n_slabs)
        .into_par_iter()
        .map(|s| {
            let r_lo = s * DET_SLAB_ROWS;
            let r_hi = ((s + 1) * DET_SLAB_ROWS).min(n);
            let span_end = (r_hi + w_eff_max).min(n);
            let span_len = span_end - r_lo;
            let mut dg_s = vec![0.0f64; span_len];
            let mut dh_s = vec![0.0f64; span_len];
            for i in r_lo..r_hi {
                let vi = m.v[i];
                if !mask.valid[i] || vi <= 0.0 {
                    continue;
                }
                let li = i - r_lo;
                let (cols, cnts) = mat.row_slice(i);
                let mut p_idx = 0usize;
                while p_idx < cols.len() && (cols[p_idx] as usize) < i + ignore_d {
                    p_idx += 1;
                }

                let j_start = i + ignore_d;
                let j_end = (i + w_eff_near).min(n - 1);
                for j in j_start..=j_end {
                    let y = if p_idx < cols.len() && (cols[p_idx] as usize) == j {
                        let v = cnts[p_idx] as f64;
                        p_idx += 1;
                        v
                    } else {
                        0.0
                    };
                    let vj = m.v[j];
                    if !mask.valid[j] || vj <= 0.0 {
                        continue;
                    }
                    let lj = j - r_lo;
                    let d = j - i;
                    let ci = m.c[i];
                    let cj = m.c[j];
                    let p_base = (m.p0[d] + 0.5 * (ci + cj) * m.dp1[d]).max(1e-30);
                    let comp = (m.kappa1 * ci * cj).exp();
                    let b_ext = (-(m.prefix_t[j] - m.prefix_t[i])).exp();
                    let b_bg = (1.0 - m.eta) + m.eta * b_ext;
                    let m_bg = p_base * comp * b_bg;
                    let m_st = m.stripe_rate(i, j);
                    let mu = vi * vj * (m_bg + m_st);
                    if mu <= 1e-30 {
                        continue;
                    }
                    let neg_dmu = vi * vj * p_base * comp * m.eta * b_ext;
                    let w = 1.0 / (1.0 + m.phi_at(d) * mu);
                    let dg = ((mu - y) / mu) * w * neg_dmu;
                    let dh = (w / mu) * neg_dmu * neg_dmu;
                    dg_s[li] += dg;
                    dg_s[lj] -= dg;
                    dh_s[li] += dh;
                    dh_s[lj] -= dh;
                }

                while p_idx < cols.len() {
                    let j = cols[p_idx] as usize;
                    let y = cnts[p_idx] as f64;
                    p_idx += 1;
                    let d = j - i;
                    let vj = m.v[j];
                    if d > w_eff_max || !mask.valid[j] || vj <= 0.0 {
                        continue;
                    }
                    let lj = j - r_lo;
                    let ci = m.c[i];
                    let cj = m.c[j];
                    let p_base = (m.p0[d] + 0.5 * (ci + cj) * m.dp1[d]).max(1e-30);
                    let comp = (m.kappa1 * ci * cj).exp();
                    let b_ext = (-(m.prefix_t[j] - m.prefix_t[i])).exp();
                    let b_bg = (1.0 - m.eta) + m.eta * b_ext;
                    let m_bg = p_base * comp * b_bg;
                    let m_st = m.stripe_rate(i, j);
                    let mu = vi * vj * (m_bg + m_st);
                    if mu <= 1e-30 {
                        continue;
                    }
                    let neg_dmu = vi * vj * p_base * comp * m.eta * b_ext;
                    let w = 1.0 / (1.0 + m.phi_at(d) * mu);
                    let dg = ((mu - y) / mu) * w * neg_dmu - neg_dmu;
                    // Inclusion-exclusion curvature adjustment so distal nonzeros are not double-counted
                    // against the Prony distal curvature proxy `eta * eta * prony_grad`.
                    let dh = (w / mu) * neg_dmu * neg_dmu - (m.eta * m.eta) * neg_dmu;
                    dg_s[li] += dg;
                    dg_s[lj] -= dg;
                    dh_s[li] += dh;
                    dh_s[lj] -= dh;
                }
            }
            (r_lo, dg_s, dh_s)
        })
        .collect();

    let mut diff_g = vec![0.0f64; n];
    let mut diff_h = vec![0.0f64; n];
    for (r_lo, dg_s, dh_s) in slab_bar {
        for (off, (&dg, &dh)) in dg_s.iter().zip(dh_s.iter()).enumerate() {
            diff_g[r_lo + off] += dg;
            diff_h[r_lo + off] += dh;
        }
    }

    let mut cur_g = Dd::ZERO;
    let mut cur_h = Dd::ZERO;
    let mut h_tau = vec![0.0f64; n - 1];
    for k in 0..(n - 1) {
        cur_g = cur_g.add_f64(diff_g[k]);
        cur_h = cur_h.add_f64(diff_h[k]);
        grad_tau[k] += cur_g.to_f64();
        let distal_h = (m.eta * m.eta) * prony_grad[k].max(0.0);
        h_tau[k] = (cur_h.to_f64() + distal_h).max(1.0);
    }

    // Proximal Newton step with multiple-testing-calibrated L1 soft-thresholding (`z_eff`) and
    // physical `5 kb` non-maximum suppression on initial birth to localize sharp TAD walls!
    let n_valid = mask.n_valid().max(100) as f64;
    let z_eff = cfg.barrier_l1_z.max((2.0 * n_valid.ln()).sqrt() + 1.2);
    let nms_r = (5_000u64 / m.resolution.max(1)).clamp(1, 5) as usize;
    let step_scale = 0.5;
    let mut new_tot = vec![0.0f64; n - 1];
    for k in 0..(n - 1) {
        if !mask.valid[k] || !mask.valid[k + 1] {
            continue;
        }
        let cur = tau_tot[k];
        let h = h_tau[k];
        let l1 = z_eff * h.sqrt();
        // Physical `5 kb` local peak birth check when `cur == 0` so one TAD wall never fragments into multiple edges.
        if cur == 0.0 {
            let score = grad_tau[k] / h.sqrt();
            if score <= z_eff {
                continue;
            }
            let lo = k.saturating_sub(nms_r);
            let hi = (k + nms_r).min(n - 2);
            let mut suppressed = false;
            for j in lo..=hi {
                if j == k {
                    continue;
                }
                let sj = grad_tau[j] / h_tau[j].sqrt();
                if (j < k && sj > score) || (j > k && sj >= score) {
                    suppressed = true;
                    break;
                }
            }
            if suppressed {
                continue;
            }
        }
        let target = cur + step_scale * (grad_tau[k] - l1) / h;
        new_tot[k] = target.clamp(0.0, cfg.max_tau_edge);
    }

    for k in 0..(n - 1) {
        let old = tau_tot[k];
        let nt = new_tot[k];
        if nt <= 0.0 {
            m.tau_left[k] = 0.0;
            m.tau_right[k] = 0.0;
        } else if is_cold_start || old <= 1e-12 {
            m.tau_left[k] = 0.5 * nt;
            m.tau_right[k] = 0.5 * nt;
        } else {
            let frac_l = (m.tau_left[k] / old).clamp(0.0, 1.0);
            m.tau_left[k] = nt * frac_l;
            m.tau_right[k] = nt * (1.0 - frac_l);
        }
    }
    m.refresh_caches();
}

/// Optimize 1D/3D insulation split `eta in [0.1, 0.95]` via grid search on Exact NB Zone log-likelihood.
fn refine_eta(mat: &BandMatrix, mask: &BinMask, m: &mut Model1D) {
    let has_barriers = m.tau_left.iter().zip(&m.tau_right).any(|(&l, &r)| l + r > 0.0);
    if !has_barriers {
        return;
    }
    let n = mat.n_bins;
    let w_near = m.w_near.min(m.max_dist_bins);
    let ignore_d = m.ignore_diags;
    let candidates = [0.2, 0.35, 0.5, 0.65, 0.8, 0.9];
    let mut best_eta = m.eta;
    let mut best_ll = f64::NEG_INFINITY;

    let n_slabs = n.div_ceil(DET_SLAB_ROWS);
    for &eta_cand in &candidates {
        let slab_ll: Vec<f64> = (0..n_slabs)
            .into_par_iter()
            .map(|s| {
                let r_lo = s * DET_SLAB_ROWS;
                let r_hi = ((s + 1) * DET_SLAB_ROWS).min(n);
                let mut acc = 0.0;
                for i in r_lo..r_hi {
                    let vi = m.v[i];
                    if !mask.valid[i] || vi <= 0.0 {
                        continue;
                    }
                    let (cols, cnts) = mat.row_slice(i);
                    let mut p_idx = 0usize;
                    while p_idx < cols.len() && (cols[p_idx] as usize) < i + ignore_d {
                        p_idx += 1;
                    }
                    let j_end = (i + w_near).min(n - 1);
                    for j in (i + ignore_d)..=j_end {
                        let y = if p_idx < cols.len() && (cols[p_idx] as usize) == j {
                            let v = cnts[p_idx] as f64;
                            p_idx += 1;
                            v
                        } else {
                            0.0
                        };
                        let vj = m.v[j];
                        if !mask.valid[j] || vj <= 0.0 {
                            continue;
                        }
                        let d = j - i;
                        let b_ext = (-(m.prefix_t[j] - m.prefix_t[i])).exp();
                        let p_base = (m.p0[d] + 0.5 * (m.c[i] + m.c[j]) * m.dp1[d]).max(1e-30);
                        let comp = (m.kappa1 * m.c[i] * m.c[j]).exp();
                        let mu = vi * vj * p_base * comp * ((1.0 - eta_cand) + eta_cand * b_ext);
                        acc += nb_loglik_kernel(y, mu, m.phi_at(d));
                    }
                }
                acc
            })
            .collect();
        let ll: f64 = slab_ll.into_iter().sum();
        if ll > best_ll {
            best_ll = ll;
            best_eta = eta_cand;
        }
    }
    m.eta = best_eta;
}

/// Cached directional flank sums reused by both stripe fitting and barrier polarity refinement.
struct FlankStats {
    left_y: Vec<f64>,
    left_m: Vec<f64>,
    right_y: Vec<f64>,
    right_m: Vec<f64>,
}

/// Shared, mathematically symmetric 1D directional stripe profiler (`(v_base, gamma)` joint LRT
/// with locally-trimmed `>= 60%` shaft continuity above `1.12x` against `v_cur` and top-25% focal-dot
/// trimming so dense E-P microcompartment rows cannot fake continuous extrusion stripes).
#[allow(clippy::too_many_arguments)]
fn fit_stripe_1d_profile(
    rows: &[(f64, f64, f64, f64)], // (y, bg_no_v, basis_no_v, phi)
    n_cont_rows: usize,
    v_cur: f64,
    v_base: f64,
    opp_y_sum: f64,
    opp_m_sum: f64,
    stripe_l1_z: f64,
    cont_block_bins: usize,
    dil_bins: usize,
) -> (f64, f64) {
    if rows.len() < 5 {
        return (0.0, v_cur);
    }
    // Check shaft continuity on resolution-invariant `~5 kb` blocks over the proximal intra-TAD shaft
    // (`d <= min(2*lambda, 300 kb)`, before strong opposing barriers) against `v_cur * bg_nv` (NEVER
    // depressed `v_base`!), AFTER excising focal-dot outliers (`y >= 2 && y > max(2.0, 1.8*med_oe) * mu_cur && z >= 2.5`)
    // dilated by `±dil_bins` (`±1–2 kb` halo), and requiring `sy > 1.12 * sm_cur` on `>= 60%` of remaining blocks.
    let cont_len = if n_cont_rows >= 5 {
        n_cont_rows.min(rows.len())
    } else {
        rows.len()
    };
    let blk = cont_block_bins.max(1);
    let mut raw_blk_oe: Vec<f64> = Vec::with_capacity(cont_len.div_ceil(blk));
    let mut rb_s = 0usize;
    while rb_s < cont_len {
        let rb_e = (rb_s + blk).min(cont_len);
        let mut sy = 0.0;
        let mut sm = 0.0;
        for &(y, bg_nv, _, _) in &rows[rb_s..rb_e] {
            sy += y;
            sm += v_cur * bg_nv;
        }
        if sm > 0.0 {
            raw_blk_oe.push(sy / sm);
        }
        rb_s = rb_e;
    }
    let med_oe = if raw_blk_oe.is_empty() {
        1.0
    } else {
        raw_blk_oe.sort_unstable_by(|a, b| a.total_cmp(b));
        let mid = raw_blk_oe.len() / 2;
        let m_val = if raw_blk_oe.len().is_multiple_of(2) {
            0.5 * (raw_blk_oe[mid - 1] + raw_blk_oe[mid])
        } else {
            raw_blk_oe[mid]
        };
        m_val.max(1.0)
    };
    let dot_fold_thr = (1.8 * med_oe).max(2.0);
    let mut cont_z: Vec<(f64, usize)> = (0..cont_len)
        .filter_map(|idx| {
            let (y, bg_nv, _, _) = rows[idx];
            let mu_cur = v_cur * bg_nv;
            let z = (y - mu_cur) / (mu_cur + 1.0).sqrt();
            if y >= 2.0 && y > dot_fold_thr * mu_cur && z >= 2.5 {
                Some((z, idx))
            } else {
                None
            }
        })
        .collect();
    cont_z.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let n_cont_trim = ((cont_len * 4) / 10).min(cont_len.saturating_sub(4));
    let mut cont_trimmed = vec![false; cont_len];
    let mut n_did_trim = 0usize;
    for &(_, idx) in &cont_z {
        if n_did_trim >= n_cont_trim {
            break;
        }
        // Trim the focal peak `idx` first, then symmetric halo offsets `1..=dil_bins`.
        if !cont_trimmed[idx] {
            cont_trimmed[idx] = true;
            n_did_trim += 1;
        }
        for off in 1..=dil_bins {
            if n_did_trim >= n_cont_trim {
                break;
            }
            if idx >= off && !cont_trimmed[idx - off] {
                cont_trimmed[idx - off] = true;
                n_did_trim += 1;
            }
            if n_did_trim < n_cont_trim && idx + off < cont_len && !cont_trimmed[idx + off] {
                cont_trimmed[idx + off] = true;
                n_did_trim += 1;
            }
        }
    }

    let mut n_blk_pos = 0usize;
    let mut n_blk_tot = 0usize;
    let mut b_start = 0usize;
    while b_start < cont_len {
        let b_end = (b_start + blk).min(cont_len);
        let mut sy = 0.0;
        let mut sm = 0.0;
        for idx in b_start..b_end {
            if cont_trimmed[idx] {
                continue;
            }
            let (y, bg_nv, _, _) = rows[idx];
            sy += y;
            sm += v_cur * bg_nv;
        }
        if sm > 0.0 {
            n_blk_tot += 1;
            if sy > 1.12 * sm {
                n_blk_pos += 1;
            }
        }
        b_start = b_end;
    }
    if n_blk_tot < 4 || (n_blk_pos as f64) / (n_blk_tot as f64) < 0.60 {
        return (0.0, v_cur);
    }
    let mut z_pairs: Vec<(f64, usize)> = rows
        .iter()
        .enumerate()
        .map(|(idx, &(y, bg_nv, _, _))| {
            let mu0 = v_base * bg_nv;
            ((y - mu0) / (mu0 + 1.0).sqrt(), idx)
        })
        .collect();
    z_pairs.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let n_trim = ((rows.len() / 4).max(2)).min(rows.len().saturating_sub(4));
    let mut is_trimmed = vec![false; rows.len()];
    for &(_, idx) in z_pairs.iter().take(n_trim) {
        is_trimmed[idx] = true;
    }

    let mut score0 = 0.0;
    let mut info0 = 0.0;
    for (idx, &(y, bg_nv, b_nv, phi)) in rows.iter().enumerate() {
        if is_trimmed[idx] {
            continue;
        }
        let mu = (v_base * bg_nv).max(1e-12);
        let basis = v_base * b_nv;
        let w = 1.0 / (1.0 + phi * mu);
        score0 += ((y - mu) / mu) * w * basis;
        info0 += (w / mu) * basis * basis;
    }
    if info0 <= 1e-12 || score0 / info0.sqrt() <= stripe_l1_z {
        return (0.0, v_cur);
    }

    let l1 = stripe_l1_z * info0.sqrt();
    let mut gamma = ((score0 - l1) / info0).max(0.0);
    for _ in 0..4 {
        let mut g = 0.0;
        let mut h = 0.0;
        for (idx, &(y, bg_nv, b_nv, phi)) in rows.iter().enumerate() {
            if is_trimmed[idx] {
                continue;
            }
            let basis = v_base * b_nv;
            let mu = (v_base * bg_nv + gamma * basis).max(1e-12);
            let w = 1.0 / (1.0 + phi * mu);
            g += ((y - mu) / mu) * w * basis;
            h += (w / mu) * basis * basis;
        }
        if h <= 1e-12 {
            break;
        }
        gamma = (gamma + (g - l1) / h).max(0.0);
    }
    let mut ll_h1 = 0.0;
    let mut ll_h0 = 0.0;
    for (idx, &(y, bg_nv, b_nv, phi)) in rows.iter().enumerate() {
        if is_trimmed[idx] {
            continue;
        }
        ll_h1 += nb_loglik_kernel(y, v_base * (bg_nv + gamma * b_nv), phi);
        ll_h0 += nb_loglik_kernel(y, v_cur * bg_nv, phi);
    }
    if opp_m_sum > 0.0 {
        ll_h1 += opp_y_sum * v_base.ln() - v_base * opp_m_sum;
        ll_h0 += opp_y_sum * v_cur.ln() - v_cur * opp_m_sum;
    }
    let lrt = 2.0 * (ll_h1 - ll_h0);
    if lrt > stripe_l1_z * stripe_l1_z && gamma > 0.0 {
        (gamma, v_base)
    } else {
        (0.0, v_cur)
    }
}

/// Fit sparse directional extrusion stripes `(gamma_right, gamma_left)` symmetrically via joint
/// 2-parameter `(v_anchor, gamma)` profiling using sliced O(N + w_stripe) slab buffers.
fn fit_directional_stripes(
    mat: &BandMatrix,
    mask: &BinMask,
    m: &mut Model1D,
    cfg: &Model1DConfig,
) -> FlankStats {
    let n = mat.n_bins;
    let max_d = m.max_dist_bins;
    let ignore_d = m.ignore_diags;
    if max_d <= ignore_d {
        return FlankStats {
            left_y: vec![0.0; n],
            left_m: vec![0.0; n],
            right_y: vec![0.0; n],
            right_m: vec![0.0; n],
        };
    }
    let lo_st = (ignore_d + 4).min(max_d);
    let w_stripe = ((3.0 * m.lambda_bins).round() as usize).clamp(lo_st, max_d);

    // Sliced deterministic slab reduction for flank sums (O(N + w_stripe) RAM even at 200 bp!).
    type FlankSlab = (usize, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);
    let n_slabs = n.div_ceil(DET_SLAB_ROWS);
    let slab_flanks: Vec<FlankSlab> = (0..n_slabs)
        .into_par_iter()
        .map(|s| {
            let r_lo = s * DET_SLAB_ROWS;
            let r_hi = ((s + 1) * DET_SLAB_ROWS).min(n);
            let span_end = (r_hi + w_stripe).min(n);
            let span_len = span_end - r_lo;
            let mut ly = vec![0.0f64; span_len];
            let mut lm = vec![0.0f64; span_len];
            let mut ry = vec![0.0f64; span_len];
            let mut rm = vec![0.0f64; span_len];
            for i in r_lo..r_hi {
                let vi = m.v[i];
                if !mask.valid[i] || vi <= 0.0 {
                    continue;
                }
                let li = i - r_lo;
                let (cols, cnts) = mat.row_slice(i);
                let mut p_idx = 0usize;
                while p_idx < cols.len() && (cols[p_idx] as usize) < i + ignore_d {
                    p_idx += 1;
                }
                let j_end = (i + w_stripe).min(n - 1);
                for j in (i + ignore_d)..=j_end {
                    let y = if p_idx < cols.len() && (cols[p_idx] as usize) == j {
                        let v = cnts[p_idx] as f64;
                        p_idx += 1;
                        v
                    } else {
                        0.0
                    };
                    let vj = m.v[j];
                    if !mask.valid[j] || vj <= 0.0 {
                        continue;
                    }
                    let lj = j - r_lo;
                    let bg = m.bg_rate(i, j);
                    let mu0 = (vi * vj * bg).max(1e-12);
                    let w = 1.0 / (1.0 + m.phi_at(j - i) * mu0);
                    ry[li] += w * y;
                    rm[li] += w * vj * bg;
                    ly[lj] += w * y;
                    lm[lj] += w * vi * bg;
                }
            }
            (r_lo, ly, lm, ry, rm)
        })
        .collect();

    let mut left_y_sum = vec![0.0f64; n];
    let mut left_m_sum = vec![0.0f64; n];
    let mut right_y_sum = vec![0.0f64; n];
    let mut right_m_sum = vec![0.0f64; n];
    for (r_lo, ly, lm, ry, rm) in slab_flanks {
        for off in 0..ly.len() {
            let k = r_lo + off;
            left_y_sum[k] += ly[off];
            left_m_sum[k] += lm[off];
            right_y_sum[k] += ry[off];
            right_m_sum[k] += rm[off];
        }
    }

    let cont_block_bins = (5_000u64 / m.resolution.max(1)).clamp(1, 25) as usize;
    let dil_bins = (1_500u64 / m.resolution.max(1)).clamp(0, 2) as usize;
    let lo_cont = (ignore_d + 4).min(w_stripe);
    let w_cont = ((300_000u64 / m.resolution.max(1)) as usize).clamp(lo_cont, w_stripe);

    // Precompute per-bin shaft O/E vectors for O(1) transverse ridge contrast: a true 1D extrusion
    // stripe is a thin ridge elevated above parallel flanking rows `i ± [4..12 kb]`, whereas a 2D
    // microcompartment/TAD domain edge shares elevated O/E with its adjacent domain-interior rows.
    let w_tr_in = (4_000u64 / m.resolution.max(1)).clamp(1, 10) as usize;
    let w_tr_out = (12_000u64 / m.resolution.max(1)).clamp(3, 25) as usize;
    let right_oe: Vec<f64> = (0..n)
        .map(|k| {
            let denom = m.v[k] * right_m_sum[k];
            if mask.valid[k] && denom > 1.0 {
                right_y_sum[k] / denom
            } else {
                f64::NAN
            }
        })
        .collect();
    let left_oe: Vec<f64> = (0..n)
        .map(|k| {
            let denom = m.v[k] * left_m_sum[k];
            if mask.valid[k] && denom > 1.0 {
                left_y_sum[k] / denom
            } else {
                f64::NAN
            }
        })
        .collect();
    let passes_transverse_ridge = |oes: &[f64], center: usize| -> bool {
        let c_val = oes[center];
        if !c_val.is_finite() || c_val <= 1.05 {
            return false;
        }
        let mut checked_any = false;
        let mut buf: Vec<f64> = Vec::with_capacity(w_tr_out);
        if center >= w_tr_in {
            let lo = center.saturating_sub(w_tr_out);
            let hi = center - w_tr_in;
            buf.clear();
            for &v in &oes[lo..=hi] {
                if v.is_finite() {
                    buf.push(v);
                }
            }
            if !buf.is_empty() {
                checked_any = true;
                buf.sort_unstable_by(|a, b| a.total_cmp(b));
                let mid = buf.len() / 2;
                let med = if buf.len().is_multiple_of(2) {
                    0.5 * (buf[mid - 1] + buf[mid])
                } else {
                    buf[mid]
                };
                if c_val < 1.12 * med {
                    return false;
                }
            }
        }
        if center + w_tr_in < oes.len() {
            let lo = center + w_tr_in;
            let hi = (center + w_tr_out).min(oes.len() - 1);
            buf.clear();
            for &v in &oes[lo..=hi] {
                if v.is_finite() {
                    buf.push(v);
                }
            }
            if !buf.is_empty() {
                checked_any = true;
                buf.sort_unstable_by(|a, b| a.total_cmp(b));
                let mid = buf.len() / 2;
                let med = if buf.len().is_multiple_of(2) {
                    0.5 * (buf[mid - 1] + buf[mid])
                } else {
                    buf[mid]
                };
                if c_val < 1.12 * med {
                    return false;
                }
            }
        }
        checked_any
    };

    // 1. Rightward stripes `gamma_right[i]`.
    let right_res: Vec<(f64, f64)> = (0..n)
        .into_par_iter()
        .map(|i| {
            let vi_cur = m.v[i];
            if !mask.valid[i] || vi_cur <= 0.0 || i + ignore_d + 3 >= n {
                return (0.0, vi_cur);
            }
            if !passes_transverse_ridge(&right_oe, i) {
                return (0.0, vi_cur);
            }
            let left_ratio = if left_m_sum[i] > 1.0 {
                left_y_sum[i] / left_m_sum[i]
            } else {
                0.0
            };
            let right_ratio = if right_m_sum[i] > 1.0 {
                right_y_sum[i] / right_m_sum[i]
            } else {
                0.0
            };
            if left_m_sum[i] > 1.0 && right_ratio <= 1.25 * left_ratio.max(0.1) {
                return (0.0, vi_cur);
            }
            let v_base = if left_m_sum[i] > 1.0 && left_y_sum[i] > 0.0 {
                left_ratio.clamp(0.15 * vi_cur, vi_cur)
            } else {
                vi_cur
            };

            let (cols, cnts) = mat.row_slice(i);
            let mut p_idx = 0usize;
            while p_idx < cols.len() && (cols[p_idx] as usize) < i + ignore_d {
                p_idx += 1;
            }
            let j_end = (i + w_stripe).min(n - 1);
            let mut rows_r: Vec<(f64, f64, f64, f64)> = Vec::new();
            let mut n_cont_rows = 0usize;
            for j in (i + ignore_d)..=j_end {
                let y = if p_idx < cols.len() && (cols[p_idx] as usize) == j {
                    let v = cnts[p_idx] as f64;
                    p_idx += 1;
                    v
                } else {
                    0.0
                };
                let vj = m.v[j];
                if !mask.valid[j] || vj <= 0.0 {
                    continue;
                }
                let d = j - i;
                let df = d as f64;
                let dt_bar = m.prefix_tr[j] - m.prefix_tr[i];
                let bg_no_v = vj * m.bg_rate(i, j);
                let basis_no_v = vj
                    * (-dt_bar).exp()
                    * df.powf(-m.beta_st)
                    * (-df / m.lambda_bins).exp();
                if basis_no_v > 1e-18 {
                    rows_r.push((y, bg_no_v, basis_no_v, m.phi_at(d)));
                    if d <= w_cont && dt_bar <= 1.5 {
                        n_cont_rows = rows_r.len();
                    }
                }
            }
            fit_stripe_1d_profile(
                &rows_r,
                n_cont_rows,
                vi_cur,
                v_base,
                left_y_sum[i],
                left_m_sum[i],
                cfg.stripe_l1_z,
                cont_block_bins,
                dil_bins,
            )
        })
        .collect();

    // 2. Leftward stripes `gamma_left[j]`: 100% symmetric with rightward stripes (same top-25% trim,
    //    4 NB Newton steps, and 2-flank LRT; only scans bins passing the 1.25x left-over-right screen!).
    let left_res: Vec<(f64, f64)> = (0..n)
        .into_par_iter()
        .map(|j| {
            let vj_cur = m.v[j];
            if !mask.valid[j] || vj_cur <= 0.0 || j < ignore_d + 4 {
                return (0.0, vj_cur);
            }
            if !passes_transverse_ridge(&left_oe, j) {
                return (0.0, vj_cur);
            }
            let left_ratio = if left_m_sum[j] > 1.0 {
                left_y_sum[j] / left_m_sum[j]
            } else {
                0.0
            };
            let right_ratio = if right_m_sum[j] > 1.0 {
                right_y_sum[j] / right_m_sum[j]
            } else {
                0.0
            };
            if right_m_sum[j] > 1.0 && left_ratio <= 1.25 * right_ratio.max(0.1) {
                return (0.0, vj_cur);
            }
            let v_base = if right_m_sum[j] > 1.0 && right_y_sum[j] > 0.0 {
                right_ratio.clamp(0.15 * vj_cur, vj_cur)
            } else {
                vj_cur
            };

            let i_lo = j.saturating_sub(w_stripe);
            let i_hi = j - ignore_d;
            let mut rows_l: Vec<(f64, f64, f64, f64)> = Vec::new();
            let mut n_cont_rows = 0usize;
            for i in (i_lo..=i_hi).rev() {
                let vi = m.v[i];
                if !mask.valid[i] || vi <= 0.0 {
                    continue;
                }
                let y = mat.get(i, j);
                let d = j - i;
                let df = d as f64;
                let dt_bar = m.prefix_tl[j] - m.prefix_tl[i];
                let bg_no_v = vi * m.bg_rate(i, j);
                let basis_no_v = vi
                    * (-dt_bar).exp()
                    * df.powf(-m.beta_st)
                    * (-df / m.lambda_bins).exp();
                if basis_no_v > 1e-18 {
                    rows_l.push((y, bg_no_v, basis_no_v, m.phi_at(d)));
                    if d <= w_cont && dt_bar <= 1.5 {
                        n_cont_rows = rows_l.len();
                    }
                }
            }
            fit_stripe_1d_profile(
                &rows_l,
                n_cont_rows,
                vj_cur,
                v_base,
                right_y_sum[j],
                right_m_sum[j],
                cfg.stripe_l1_z,
                cont_block_bins,
                dil_bins,
            )
        })
        .collect();

    let new_gr: Vec<f64> = right_res.iter().map(|x| x.0).collect();
    let new_gl: Vec<f64> = left_res.iter().map(|x| x.0).collect();

    // Non-maximum suppression within `+-1` bin so each stripe anchors cleanly at its summit bin,
    // restore unstriped visibility `v_base` at stripe anchors, and rescale rates by `g^2`!
    m.gamma_right = nms_1d(&new_gr);
    m.gamma_left = nms_1d(&new_gl);
    for i in 0..n {
        if m.gamma_right[i] > 0.0 {
            m.v[i] = right_res[i].1;
        } else if m.gamma_left[i] > 0.0 {
            m.v[i] = left_res[i].1;
        }
    }
    let g = gauge_fix_visibility(&mut m.v, &mask.valid);
    let g2 = g * g;
    for slot in &mut m.p0 {
        *slot *= g2;
    }
    for slot in &mut m.dp1 {
        *slot *= g2;
    }
    for slot in &mut m.gamma_right {
        *slot *= g2;
    }
    for slot in &mut m.gamma_left {
        *slot *= g2;
    }
    m.refresh_caches();

    FlankStats {
        left_y: left_y_sum,
        left_m: left_m_sum,
        right_y: right_y_sum,
        right_m: right_m_sum,
    }
}

/// Fit global cohesin extrusion processivity `lambda_bins` via 1D NB log-likelihood profile
/// along BOTH active rightward and leftward stripe shafts, trimming focal corner-loop dots
/// (top-20% excess + `±3 kb` around opposing stripe anchors) so corner peaks never pull `lambda`
/// to the upper boundary!
fn estimate_lambda_from_stripes(mat: &BandMatrix, mask: &BinMask, m: &mut Model1D) {
    let n_stripes = m.active_right_stripes.len() + m.active_left_stripes.len();
    if n_stripes < 2 {
        return;
    }
    let res = m.resolution.max(1) as f64;
    let max_d = m.max_dist_bins;
    let ignore_d = m.ignore_diags;
    if max_d <= ignore_d {
        return;
    }
    let w_corner = (3_000u64 / m.resolution.max(1)).clamp(1, 10) as usize;
    let lo_eval = (ignore_d + 4).min(max_d);
    let w_eval = ((1_500_000u64 / m.resolution.max(1)) as usize).clamp(lo_eval, max_d);

    // Build fast anchor masks to exclude opposing-anchor corner loops along stripe shafts.
    let mut near_left_anchor = vec![false; mat.n_bins];
    for &j in &m.active_left_stripes {
        let lo = j.saturating_sub(w_corner);
        let hi = (j + w_corner).min(mat.n_bins - 1);
        for slot in &mut near_left_anchor[lo..=hi] {
            *slot = true;
        }
    }
    let mut near_right_anchor = vec![false; mat.n_bins];
    for &i in &m.active_right_stripes {
        let lo = i.saturating_sub(w_corner);
        let hi = (i + w_corner).min(mat.n_bins - 1);
        for slot in &mut near_right_anchor[lo..=hi] {
            *slot = true;
        }
    }

    // Select up to 64 strongest rightward and 64 strongest leftward stripes (deterministic tie-break).
    let mut r_sorted = m.active_right_stripes.clone();
    r_sorted.sort_unstable_by(|&a, &b| {
        m.gamma_right[b]
            .total_cmp(&m.gamma_right[a])
            .then_with(|| a.cmp(&b))
    });
    r_sorted.truncate(64);

    let mut l_sorted = m.active_left_stripes.clone();
    l_sorted.sort_unstable_by(|&a, &b| {
        m.gamma_left[b]
            .total_cmp(&m.gamma_left[a])
            .then_with(|| a.cmp(&b))
    });
    l_sorted.truncate(64);

    // Collect corner-trimmed `(d, y, bg_mu, base_st_no_exp, phi)` shaft observations once!
    let mut base_pts: Vec<(f64, f64, f64, f64, f64)> = Vec::new();
    let trim_and_push = |shaft: &[(f64, f64, f64, f64, f64)],
                         out: &mut Vec<(f64, f64, f64, f64, f64)>| {
        if shaft.len() < 6 {
            return;
        }
        let mut z_idx: Vec<(f64, usize)> = shaft
            .iter()
            .enumerate()
            .map(|(k, &(_, y, bg_mu, _, _))| ((y - bg_mu) / (bg_mu + 1.0).sqrt(), k))
            .collect();
        z_idx.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let n_trim = ((shaft.len() / 5).max(1)).min(shaft.len().saturating_sub(4));
        let mut trimmed = vec![false; shaft.len()];
        for &(_, k) in z_idx.iter().take(n_trim) {
            trimmed[k] = true;
        }
        for (k, &pt) in shaft.iter().enumerate() {
            if !trimmed[k] {
                out.push(pt);
            }
        }
    };

    for &i in &r_sorted {
        let vi = m.v[i];
        if vi <= 0.0 {
            continue;
        }
        let gr = m.gamma_right[i];
        let (cols, cnts) = mat.row_slice(i);
        let mut p_idx = cols.partition_point(|&c| (c as usize) < i + ignore_d);
        let j_end = (i + w_eval).min(mat.n_bins - 1);
        let mut shaft = Vec::new();
        for j in (i + ignore_d)..=j_end {
            let y = if p_idx < cols.len() && (cols[p_idx] as usize) == j {
                let v = cnts[p_idx] as f64;
                p_idx += 1;
                v
            } else {
                0.0
            };
            let vj = m.v[j];
            if !mask.valid[j] || vj <= 0.0 || near_left_anchor[j] {
                continue;
            }
            let d = j - i;
            let df = d as f64;
            let bg_mu = (vi * vj * m.bg_rate(i, j)).max(1e-12);
            // Measure pure exponential processivity `exp(-d / lambda)` without `d^{-beta_st}` or
            // barrier-truncation confounding so short-range `d^{-beta_st}` decay cannot push `lambda`
            // to the upper boundary and WAPL read-through directly shifts `lambda` upward!
            let base_st = vi * vj * gr;
            if base_st > 1e-12 {
                shaft.push((df, y, bg_mu, base_st, m.phi_at(d)));
            }
        }
        trim_and_push(&shaft, &mut base_pts);
    }

    for &j in &l_sorted {
        let vj = m.v[j];
        if vj <= 0.0 || j <= ignore_d {
            continue;
        }
        let gl = m.gamma_left[j];
        let i_lo = j.saturating_sub(w_eval);
        let i_hi = j - ignore_d;
        let mut shaft = Vec::new();
        for i in i_lo..=i_hi {
            let vi = m.v[i];
            if !mask.valid[i] || vi <= 0.0 || near_right_anchor[i] {
                continue;
            }
            let y = mat.get(i, j);
            let d = j - i;
            let df = d as f64;
            let bg_mu = (vi * vj * m.bg_rate(i, j)).max(1e-12);
            let base_st = vi * vj * gl;
            if base_st > 1e-12 {
                shaft.push((df, y, bg_mu, base_st, m.phi_at(d)));
            }
        }
        trim_and_push(&shaft, &mut base_pts);
    }

    if base_pts.len() < 12 {
        return;
    }

    let lam_candidates_bp = [
        30_000.0, 45_000.0, 65_000.0, 90_000.0, 125_000.0, 175_000.0, 250_000.0, 350_000.0,
        500_000.0, 750_000.0, 1_100_000.0, 1_500_000.0,
    ];
    let max_lam_bp = (3.0 * (max_d as f64) * res).max(250_000.0);
    let old_lam = m.lambda_bins;

    let eval_lam_ll = |lam_b: f64| -> f64 {
        // Profile-optimize a single global amplitude multiplier `c_amp > 0` via 5 damped NB Newton steps
        // ONLY for evaluating the profile likelihood of `lam_b` (never remove L1 shrinkage from `gamma`!).
        let mut c_amp = 1.0f64;
        for _ in 0..5 {
            let mut g = 0.0;
            let mut h = 0.0;
            for &(df, y, bg_mu, base_st, phi) in &base_pts {
                let u = base_st * (-df / lam_b).exp();
                let mu = (bg_mu + c_amp * u).max(1e-12);
                let w = 1.0 / (1.0 + phi * mu);
                g += ((y - mu) / mu) * w * u;
                h += (w / mu) * u * u;
            }
            if h <= 1e-18 {
                break;
            }
            c_amp = (c_amp + 0.8 * (g / h)).clamp(0.05, 50.0);
        }
        let mut ll = 0.0f64;
        for &(df, y, bg_mu, base_st, phi) in &base_pts {
            let u = base_st * (-df / lam_b).exp();
            ll += nb_loglik_kernel(y, bg_mu + c_amp * u, phi);
        }
        ll
    };

    let valid_grid: Vec<f64> = lam_candidates_bp
        .iter()
        .copied()
        .filter(|&l| l <= max_lam_bp)
        .collect();
    if valid_grid.is_empty() {
        return;
    }

    let mut best_grid_idx = 0usize;
    let mut best_ll = f64::NEG_INFINITY;
    for (idx, &lam_bp) in valid_grid.iter().enumerate() {
        let lam_b = (lam_bp / res).max(10.0);
        let ll = eval_lam_ll(lam_b);
        if ll > best_ll {
            best_ll = ll;
            best_grid_idx = idx;
        }
    }

    // Continuous 8-step log-space golden-section refinement around `valid_grid[best_grid_idx]`
    // eliminating coarse ~1.4x grid-quantization ties in `< 0.5 ms`.
    let mut lo_ln = valid_grid[best_grid_idx.saturating_sub(1)].ln();
    let mut hi_ln = valid_grid[(best_grid_idx + 1).min(valid_grid.len() - 1)].ln();
    let mut best_lam = (valid_grid[best_grid_idx] / res).max(10.0);
    if hi_ln > lo_ln + 1e-4 {
        let inv_phi = 0.618_033_988_749_894_9_f64;
        let mut x1 = hi_ln - inv_phi * (hi_ln - lo_ln);
        let mut x2 = lo_ln + inv_phi * (hi_ln - lo_ln);
        let mut f1 = eval_lam_ll((x1.exp() / res).max(10.0));
        let mut f2 = eval_lam_ll((x2.exp() / res).max(10.0));
        if f1 > best_ll {
            best_ll = f1;
            best_lam = (x1.exp() / res).max(10.0);
        }
        if f2 > best_ll {
            best_ll = f2;
            best_lam = (x2.exp() / res).max(10.0);
        }
        for _ in 0..8 {
            if f1 < f2 {
                lo_ln = x1;
                x1 = x2;
                f1 = f2;
                x2 = lo_ln + inv_phi * (hi_ln - lo_ln);
                f2 = eval_lam_ll((x2.exp() / res).max(10.0));
                if f2 > best_ll {
                    best_ll = f2;
                    best_lam = (x2.exp() / res).max(10.0);
                }
            } else {
                hi_ln = x2;
                x2 = x1;
                f2 = f1;
                x1 = hi_ln - inv_phi * (hi_ln - lo_ln);
                f1 = eval_lam_ll((x1.exp() / res).max(10.0));
                if f1 > best_ll {
                    best_ll = f1;
                    best_lam = (x1.exp() / res).max(10.0);
                }
            }
        }
    }
    m.lambda_bins = best_lam;
    // Conserve stripe rate at representative mid-shaft distance `d_ref` when `lambda` shifts
    // (preserves L1 regularization; prevents longer `lambda` from inflating `mu_bg_stripe`!).
    let d_ref = ((100_000.0 / res).min(0.4 * (max_d as f64))).max(ignore_d as f64);
    let mass_conserve = (d_ref * (1.0 / best_lam - 1.0 / old_lam))
        .exp()
        .clamp(0.4, 1.5);
    for slot in &mut m.gamma_right {
        *slot *= mass_conserve;
    }
    for slot in &mut m.gamma_left {
        *slot *= mass_conserve;
    }
    m.refresh_caches();
}

/// Learn the empirical monotone transverse stripe shoulder profile `w_tr[1..=r_tr]` (`<= 2.5 kb`
/// physical half-width) directly from contact excess adjacent to active stripe anchors so finite-width
/// 3D polymer extrusion stripes don't leak transverse shoulders into 2D focal loop FPs!
fn fit_stripe_transverse_profile(mat: &BandMatrix, mask: &BinMask, m: &mut Model1D) {
    let r_tr = (2_500u64 / m.resolution.max(1)).clamp(0, 3) as usize;
    if r_tr == 0 || (m.active_right_stripes.is_empty() && m.active_left_stripes.is_empty()) {
        m.stripe_transverse_weights.clear();
        m.refresh_caches();
        return;
    }
    let n = mat.n_bins;
    let ignore_d = m.ignore_diags;
    if m.max_dist_bins <= ignore_d {
        m.stripe_transverse_weights.clear();
        m.refresh_caches();
        return;
    }
    let lo_tr = (ignore_d + 4).min(m.max_dist_bins);
    let w_eval = ((2.0 * m.lambda_bins).round() as usize).clamp(lo_tr, m.max_dist_bins);

    let mut num = vec![0.0f64; r_tr];
    let mut den = vec![0.0f64; r_tr];

    // Select top-64 strongest stripes per direction by descending `gamma` (deterministic bin tie-break)
    // so transverse shoulder estimation is unbiased across the whole chromosome.
    let mut top_right = m.active_right_stripes.clone();
    top_right.sort_by(|&a, &b| {
        m.gamma_right[b]
            .total_cmp(&m.gamma_right[a])
            .then_with(|| a.cmp(&b))
    });
    let mut top_left = m.active_left_stripes.clone();
    top_left.sort_by(|&a, &b| {
        m.gamma_left[b]
            .total_cmp(&m.gamma_left[a])
            .then_with(|| a.cmp(&b))
    });

    // Rightward stripe transverse shoulders (rows `i ± dt`).
    for &i in top_right.iter().take(64) {
        let gr = m.gamma_right[i];
        if gr <= 0.0 {
            continue;
        }
        for dt in 1..=r_tr {
            for &side in &[false, true] {
                let k = if side {
                    if i + dt >= n {
                        continue;
                    }
                    i + dt
                } else {
                    if i < dt {
                        continue;
                    }
                    i - dt
                };
                if !mask.valid[k] || m.v[k] <= 0.0 || m.gamma_right[k] > 0.0 {
                    continue;
                }
                let vk = m.v[k];
                let (cols, cnts) = mat.row_slice(k);
                let mut p_idx = cols.partition_point(|&c| (c as usize) < k + ignore_d);
                let j_end = (k + w_eval).min(n - 1);
                for j in (k + ignore_d)..=j_end {
                    let y = if p_idx < cols.len() && (cols[p_idx] as usize) == j {
                        let v = cnts[p_idx] as f64;
                        p_idx += 1;
                        v
                    } else {
                        0.0
                    };
                    let vj = m.v[j];
                    if !mask.valid[j] || vj <= 0.0 {
                        continue;
                    }
                    let d = j - k;
                    let df = d as f64;
                    let bg_mu = vk * vj * m.bg_rate(k, j);
                    let st_full = vk
                        * vj
                        * gr
                        * (-(m.prefix_tr[j] - m.prefix_tr[k])).exp()
                        * df.powf(-m.beta_st)
                        * (-df / m.lambda_bins).exp();
                    if st_full <= 1e-9 {
                        continue;
                    }
                    let w_nb = 1.0 / (1.0 + m.phi_at(d) * (bg_mu + 0.5 * st_full));
                    // Huber-cap per-pixel excess at `3 * st_full` so focal corner dots don't inflate `w_tr`.
                    let ex = (y - bg_mu).clamp(-2.0 * st_full, 2.5 * st_full);
                    num[dt - 1] += w_nb * ex;
                    den[dt - 1] += w_nb * st_full;
                }
            }
        }
    }

    // Leftward stripe transverse shoulders (cols `j ± dt`).
    for &j in top_left.iter().take(64) {
        let gl = m.gamma_left[j];
        if gl <= 0.0 || j <= ignore_d {
            continue;
        }
        for dt in 1..=r_tr {
            for &side in &[false, true] {
                let k = if side {
                    if j + dt >= n {
                        continue;
                    }
                    j + dt
                } else {
                    if j < dt {
                        continue;
                    }
                    j - dt
                };
                if k <= ignore_d || !mask.valid[k] || m.v[k] <= 0.0 || m.gamma_left[k] > 0.0 {
                    continue;
                }
                let vk = m.v[k];
                let i_lo = k.saturating_sub(w_eval);
                let i_hi = k - ignore_d;
                for i in i_lo..=i_hi {
                    let vi = m.v[i];
                    if !mask.valid[i] || vi <= 0.0 {
                        continue;
                    }
                    let y = mat.get(i, k);
                    let d = k - i;
                    let df = d as f64;
                    let bg_mu = vi * vk * m.bg_rate(i, k);
                    let st_full = vi
                        * vk
                        * gl
                        * (-(m.prefix_tl[k] - m.prefix_tl[i])).exp()
                        * df.powf(-m.beta_st)
                        * (-df / m.lambda_bins).exp();
                    if st_full <= 1e-9 {
                        continue;
                    }
                    let w_nb = 1.0 / (1.0 + m.phi_at(d) * (bg_mu + 0.5 * st_full));
                    let ex = (y - bg_mu).clamp(-2.0 * st_full, 2.5 * st_full);
                    num[dt - 1] += w_nb * ex;
                    den[dt - 1] += w_nb * st_full;
                }
            }
        }
    }

    let mut weights = vec![0.0f64; r_tr];
    let res_f = m.resolution.max(1) as f64;
    let mut prev_cap = 0.60f64;
    for dt in 0..r_tr {
        // Physical Gaussian envelope (`sigma_tr = 1.2 kb`) caps transverse shoulders so stripes
        // absorb `±1–2 kb` polymer blur without forming a flat multi-kb wall over adjacent loops.
        let dt_bp = ((dt + 1) as f64) * res_f;
        let phys_cap = (-0.5 * (dt_bp / 1_200.0).powi(2)).exp().min(prev_cap);
        let w = if den[dt] > 10.0 {
            (num[dt] / den[dt]).clamp(0.0, phys_cap)
        } else {
            0.0
        };
        let w_clean = if w >= 0.08 { w } else { 0.0 };
        weights[dt] = w_clean;
        prev_cap = w_clean;
    }
    m.stripe_transverse_weights = weights;
    m.refresh_caches();
}

/// Split each active barrier `tau_k = tau_left[k] + tau_right[k]` into directional components
/// `(tau_left, tau_right)` using:
/// 1. Physical `±5 kb` stripe-launch coupling (catching both native and `5 kb -> 1 kb` prolonged walls),
/// 2. Local directional flank asymmetry right at the barrier (`right_ratio` vs `left_ratio`).
///
/// Unstriped / symmetric barriers with weak directional evidence remain strictly symmetric (`0.5 / 0.5`)
/// instead of being randomly clamped by non-local residual bleed!
fn refine_barrier_polarity(mask: &BinMask, m: &mut Model1D, flanks: &FlankStats) {
    let n = m.n_bins;
    if n < 3 || m.max_dist_bins == 0 {
        return;
    }
    let w_pol = (5_000u64 / m.resolution.max(1)).clamp(1, 5) as usize;
    let d_ref = ((10_000u64 / m.resolution.max(1)) as usize).clamp(1, m.max_dist_bins);
    let p_ref = m.p0.get(d_ref).copied().unwrap_or(1.0).max(1e-9);
    let st_scale = (d_ref as f64).powf(-m.beta_st) / p_ref;

    for k in 0..(n - 1) {
        let tot = m.tau_left[k] + m.tau_right[k];
        if tot <= 0.0 {
            continue;
        }
        let lo = k.saturating_sub(w_pol);
        let hi = (k + 1 + w_pol).min(n - 1);

        // 1. Direct dimensionless stripe-launch evidence within `±5 kb` of barrier edge `k + 1/2`.
        let mut r_launch = 0.0f64;
        let mut l_launch = 0.0f64;
        for bin in lo..=hi {
            if m.gamma_right[bin] > 0.0 {
                r_launch = r_launch.max(m.gamma_right[bin] * st_scale);
            }
            if m.gamma_left[bin] > 0.0 {
                l_launch = l_launch.max(m.gamma_left[bin] * st_scale);
            }
        }
        let stripe_diff = r_launch - l_launch;

        // 2. Local directional flank asymmetry right at the barrier anchor bins `[k, k+1]` (`±2 kb`).
        let f_lo = k.saturating_sub(w_pol / 2);
        let f_hi = (k + 1 + w_pol / 2).min(n - 1);
        let mut ly = 0.0;
        let mut lm = 0.0;
        let mut ry = 0.0;
        let mut rm = 0.0;
        for bin in f_lo..=f_hi {
            if mask.valid[bin] {
                ly += flanks.left_y[bin];
                lm += flanks.left_m[bin];
                ry += flanks.right_y[bin];
                rm += flanks.right_m[bin];
            }
        }
        let flank_score = if lm > 5.0 && rm > 5.0 && ly > 2.0 && ry > 2.0 {
            let lr = ly / lm;
            let rr = ry / rm;
            let log_asym = (rr / lr).ln();
            // Approximate SE of log(rr / lr) ~ sqrt(1/ly + 1/ry); require >= 20% asymmetry AND z >= 2.5.
            let se = (1.0 / ly + 1.0 / ry).sqrt().max(0.05);
            if log_asym.abs() >= 0.18 && (log_asym.abs() / se) >= 2.5 {
                log_asym
            } else {
                0.0
            }
        } else {
            0.0
        };

        // Combine gated directional evidence smoothly; keep unpolarized walls strictly `0.5 / 0.5`.
        let f_left = if stripe_diff.abs() > 0.05 {
            let s = 2.5 * stripe_diff + 1.5 * flank_score;
            (1.0 / (1.0 + (-s).exp())).clamp(0.05, 0.95)
        } else if flank_score.abs() > 0.0 {
            let s = 2.5 * flank_score;
            (1.0 / (1.0 + (-s).exp())).clamp(0.15, 0.85)
        } else {
            0.5
        };

        m.tau_left[k] = tot * f_left;
        m.tau_right[k] = tot * (1.0 - f_left);
    }
    m.refresh_caches();
}

fn nms_1d(vals: &[f64]) -> Vec<f64> {
    let n = vals.len();
    let mut out = vec![0.0; n];
    for i in 0..n {
        let v = vals[i];
        if v <= 0.0 {
            continue;
        }
        let left_ok = i == 0 || v >= vals[i - 1];
        let right_ok = i + 1 == n || v > vals[i + 1];
        if left_ok && right_ok {
            out[i] = v;
        }
    }
    out
}

/// Precomputed `poly_rate`-normalized `W × W` sliding-diamond insulation sums shared by
/// canonical TAD boundary detection (`caller.rs`) and tether-subtracted `pi_ext` (`deconvolve.rs`).
#[derive(Debug, Clone)]
pub struct DiamondInsulation {
    pub obs_d: Vec<f64>,
    pub exp_d: Vec<f64>,
    pub area_d: Vec<usize>,
    pub max_area: usize,
    pub w_bins: usize,
    pub ignore_d: usize,
    pub max_span: usize,
}

/// Compute exact `O(nnz + n * w_bins)` `poly_rate`-normalized `W × W` sliding-diamond sums via
/// deterministic slab-parallel 1D double-double (`Dd`) difference arrays. Returns `None` if the
/// chromosome is too short for the `50–100 kb` diamond window.
pub fn compute_diamond_insulation(
    mat: &BandMatrix,
    mask: &BinMask,
    m: &Model1D,
) -> Option<DiamondInsulation> {
    let n = mat.n_bins;
    let bp = m.resolution.max(1);
    let n_edges = n.saturating_sub(1);
    let win_bp: u64 = if bp >= 5_000 { 100_000 } else { 50_000 };
    let w_bins = ((win_bp / bp) as usize).clamp(3, (m.max_dist_bins / 2).max(3));
    if n < 2 * w_bins + 6 || n_edges < 4 || m.max_dist_bins < w_bins {
        return None;
    }
    let ignore_d = m.ignore_diags.max(1);
    let max_span = (2 * w_bins).saturating_sub(1).min(m.max_dist_bins);
    if max_span <= ignore_d {
        return None;
    }

    const SLAB_ROWS: usize = 2_048;
    let n_slabs = n.div_ceil(SLAB_ROWS);
    let obs_slabs: Vec<(usize, Vec<Dd>)> = (0..n_slabs)
        .into_par_iter()
        .map(|s| {
            let r_lo = s * SLAB_ROWS;
            let r_hi = ((s + 1) * SLAB_ROWS).min(n);
            let k_end = (r_hi + w_bins + 1).min(n);
            let mut diff = vec![Dd::ZERO; k_end - r_lo + 1];
            for i in r_lo..r_hi {
                if !mask.valid[i] || m.v[i] <= 0.0 {
                    continue;
                }
                let (cols, cnts) = mat.row_slice(i);
                let mut p = cols.partition_point(|&c| (c as usize) < i + ignore_d);
                while p < cols.len() {
                    let j = cols[p] as usize;
                    let d = j - i;
                    if d > max_span {
                        break;
                    }
                    if mask.valid[j] && m.v[j] > 0.0 {
                        let k_lo = i.max(j.saturating_sub(w_bins));
                        let k_hi = (j - 1).min(i + w_bins - 1);
                        if k_lo <= k_hi {
                            let y = cnts[p] as f64;
                            let a_idx = k_lo - r_lo;
                            let b_idx = k_hi + 1 - r_lo;
                            diff[a_idx] = diff[a_idx].add_f64(y);
                            diff[b_idx] = diff[b_idx].sub_f64(y);
                        }
                    }
                    p += 1;
                }
            }
            (r_lo, diff)
        })
        .collect();

    let mut obs_diff = vec![Dd::ZERO; n + 1];
    for (r_lo, diff) in obs_slabs {
        for (off, val) in diff.into_iter().enumerate() {
            if val.hi != 0.0 || val.lo != 0.0 {
                let k = r_lo + off;
                obs_diff[k] = obs_diff[k].add_dd(val);
            }
        }
    }
    let mut obs_d = vec![0.0f64; n_edges];
    let mut run_obs = Dd::ZERO;
    for k in 0..n_edges {
        run_obs = run_obs.add_dd(obs_diff[k]);
        obs_d[k] = run_obs.to_f64().max(0.0);
    }

    let exp_slabs: Vec<(usize, Vec<Dd>, Vec<isize>)> = (0..n_slabs)
        .into_par_iter()
        .map(|s| {
            let r_lo = s * SLAB_ROWS;
            let r_hi = ((s + 1) * SLAB_ROWS).min(n);
            let k_end = (r_hi + w_bins + 1).min(n);
            let len = k_end - r_lo + 1;
            let mut e_diff = vec![Dd::ZERO; len];
            let mut a_diff = vec![0isize; len];
            for i in r_lo..r_hi {
                let vi = m.v[i];
                if !mask.valid[i] || vi <= 0.0 {
                    continue;
                }
                let j_hi = (i + max_span).min(n - 1);
                for j in (i + ignore_d)..=j_hi {
                    let vj = m.v[j];
                    if !mask.valid[j] || vj <= 0.0 {
                        continue;
                    }
                    let k_lo = i.max(j.saturating_sub(w_bins));
                    let k_hi = (j - 1).min(i + w_bins - 1);
                    if k_lo <= k_hi {
                        let e = vi * vj * m.poly_rate(i, j).max(0.0);
                        let a_idx = k_lo - r_lo;
                        let b_idx = k_hi + 1 - r_lo;
                        e_diff[a_idx] = e_diff[a_idx].add_f64(e);
                        e_diff[b_idx] = e_diff[b_idx].sub_f64(e);
                        a_diff[a_idx] += 1;
                        a_diff[b_idx] -= 1;
                    }
                }
            }
            (r_lo, e_diff, a_diff)
        })
        .collect();

    let mut exp_diff = vec![Dd::ZERO; n + 1];
    let mut area_diff = vec![0isize; n + 1];
    for (r_lo, ed, ad) in exp_slabs {
        for (off, (ev, av)) in ed.into_iter().zip(ad).enumerate() {
            let k = r_lo + off;
            if ev.hi != 0.0 || ev.lo != 0.0 {
                exp_diff[k] = exp_diff[k].add_dd(ev);
            }
            area_diff[k] += av;
        }
    }
    let mut exp_d = vec![0.0f64; n_edges];
    let mut area_d = vec![0usize; n_edges];
    let mut run_exp = Dd::ZERO;
    let mut run_area = 0isize;
    for k in 0..n_edges {
        run_exp = run_exp.add_dd(exp_diff[k]);
        run_area += area_diff[k];
        exp_d[k] = run_exp.to_f64().max(0.0);
        area_d[k] = run_area.max(0) as usize;
    }

    let max_area: usize = (ignore_d..=max_span)
        .map(|d| {
            if d <= w_bins {
                d
            } else {
                (2 * w_bins).saturating_sub(d)
            }
        })
        .sum::<usize>()
        .max(1);

    Some(DiamondInsulation {
        obs_d,
        exp_d,
        area_d,
        max_area,
        w_bins,
        ignore_d,
        max_span,
    })
}

/// Negative-Binomial log-likelihood kernel (up to `ln(Gamma(y+1))` constant independent of `mu`).
#[inline]
pub fn nb_loglik_kernel(y: f64, mu: f64, phi: f64) -> f64 {
    let m = mu.max(1e-30);
    if phi <= 1e-8 {
        return y * m.ln() - m;
    }
    let inv_phi = 1.0 / phi;
    let denom = inv_phi + m;
    y * (m / denom).ln() + inv_phi * (inv_phi / denom).ln()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn synthetic_barrier_and_rightward_stripe_recovered_and_gauge_fixed() {
        // 80 bins at 5 kb (`400 kb`), strong barrier at edge 39.5 (`tau = 1.8`),
        // rightward stripe launched from bin 40 (`gamma_right[40] > 0`) into `j > 40`.
        let n = 80usize;
        let max_d = 35usize;
        let mut triplets = Vec::new();
        let mut st = 42u64;
        let mut next_u = || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            (st as f64) / (u64::MAX as f64)
        };

        for i in 0..n {
            for j in (i + 1)..=(i + max_d).min(n - 1) {
                let d = (j - i) as f64;
                let p0 = 250.0 * d.powf(-1.05);
                let b_ext = if i < 40 && j >= 40 { (-1.8f64).exp() } else { 1.0 };
                let b_bg = 0.15 + 0.85 * b_ext;
                let stripe = if i == 40 && j >= 42 {
                    160.0 * d.powf(-0.25) * (-d / 50.0).exp()
                } else {
                    0.0
                };
                let mu = p0 * b_bg + stripe;
                // Deterministic low-noise integer count around `mu`.
                let jitter = 1.0 + 0.08 * (next_u() - 0.5);
                let y = (mu * jitter).round().max(0.0) as f32;
                if y > 0.0 {
                    triplets.push((i as u32, j as u32, y));
                }
            }
        }

        let mat = BandMatrix::from_triplets("chrSim".into(), (n as u64) * 5_000, 5_000, n, max_d, &triplets);
        let mask = BinMask::from_valid(vec![true; n], 5_000);
        let bundle = ChromBundle {
            matrix: mat,
            mask,
            coarse_cis: None,
        };
        let m = fit_model_1d(&bundle, &Model1DConfig::default());

        // 1. Barrier should localize right at edge 39 (between bin 39 and 40).
        let (best_k, best_tau) = m
            .tau_total()
            .into_iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap();
        assert!(
            best_k.abs_diff(39) <= 1 && best_tau > 0.4,
            "expected barrier near 39, got k={best_k} tau={best_tau}"
        );

        // 2. Rightward stripe should be detected specifically at anchor bin 40 (and NOT leftward!).
        assert!(
            m.gamma_right[40] > 1.0,
            "expected rightward stripe at bin 40, got {}",
            m.gamma_right[40]
        );
        assert_eq!(m.gamma_left[40], 0.0);

        // 3. Polarity at edge 39 should favor `tau_left` (forward `>` CTCF launching rightward stripe!).
        assert!(
            m.tau_left[39] > m.tau_right[39],
            "expected tau_left[39] > tau_right[39], got L={} R={}",
            m.tau_left[39],
            m.tau_right[39]
        );

        // 4. Visibility gauge `mean log(v) == 0` on valid bins.
        let mean_log_v = m.v.iter().map(|x| x.ln()).sum::<f64>() / (n as f64);
        assert!(mean_log_v.abs() < 1e-10, "mean_log_v={mean_log_v}");
    }

    #[test]
    fn punctate_ep_hub_row_is_not_absorbed_as_1d_stripe() {
        // 160 bins at 1 kb (`160 kb`): promoter at bin 30 has 6 strong focal E-P dots at
        // j = 42, 54, 66, 78, 90, 102 (each with a sharp ±1-bin halo) over a flat 1.0x baseline.
        // Because inter-dot baseline is flat once focal dots are locally trimmed, the 1D stripe
        // solver must NOT falsely absorb this E-P hub row as a continuous extrusion stripe.
        let n = 160usize;
        let max_d = 90usize;
        let ep_targets = [42usize, 54, 66, 78, 90, 102];
        let mut triplets = Vec::new();
        for i in 0..n {
            for j in (i + 1)..=(i + max_d).min(n - 1) {
                let d = (j - i) as f64;
                let mut mu = 80.0 * d.powf(-1.05);
                for &t in &ep_targets {
                    let l1 = i.abs_diff(30) + j.abs_diff(t);
                    if l1 <= 1 {
                        let boost = if l1 == 0 { 6.0 } else { 2.5 };
                        mu *= boost;
                    }
                }
                let y = mu.round().max(0.0) as f32;
                if y > 0.0 {
                    triplets.push((i as u32, j as u32, y));
                }
            }
        }
        let mat = BandMatrix::from_triplets("chrEP".into(), (n as u64) * 1_000, 1_000, n, max_d, &triplets);
        let mask = BinMask::from_valid(vec![true; n], 1_000);
        let bundle = ChromBundle {
            matrix: mat,
            mask,
            coarse_cis: None,
        };
        let m = fit_model_1d(&bundle, &Model1DConfig::default());
        assert_eq!(
            m.gamma_right[30], 0.0,
            "punctate E-P hub row must not be absorbed as a 1D extrusion stripe, got {}",
            m.gamma_right[30]
        );
    }

    #[test]
    fn sparse_1kb_poisson_real_stripe_survives_trimmed_continuity_gate() {
        // Sparse `1 kb` regime (`mu0 ~ 0.20`, real `2.5x` continuous stripe `mu_stripe ~ 0.50`
        // across 100 bins): `P(y >= 1) ~ 39%` so unconditional top-30% trimming would erase most
        // photons, whereas outlier-gated (`y >= 2 && y > 2*mu0`) trimming preserves single photons!
        let mut st = 1337u64;
        let mut next_u = || -> f64 {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            (st as f64) / (u64::MAX as f64)
        };
        let mut sample_pois = |lam: f64| -> f64 {
            let l = (-lam).exp();
            let mut k = 0u32;
            let mut p = 1.0f64;
            loop {
                k += 1;
                p *= next_u().max(1e-15);
                if p <= l {
                    return (k - 1) as f64;
                }
            }
        };
        let rows: Vec<(f64, f64, f64, f64)> = (0..100)
            .map(|k| {
                let d = (k + 4) as f64;
                let bg = 1.2;
                let basis = 1.5 * (d / 20.0).powf(-0.2) * (-d / 120.0).exp();
                let y = sample_pois(bg + 2.0 * basis);
                (y, bg, basis, 0.05)
            })
            .collect();
        let (gamma, _) = fit_stripe_1d_profile(&rows, 100, 1.0, 1.0, 20.0, 20.0, 4.0, 5, 1);
        assert!(
            gamma > 0.0,
            "sparse 1 kb continuous real stripe must survive trimmed continuity gate, got gamma={gamma}"
        );
    }

    #[test]
    fn broad_domain_edge_is_not_absorbed_as_1d_stripe() {
        // 160 bins at 1 kb (`160 kb`): a 40 kb 2D elevated microcompartment block `[60..100) x [60..100)`
        // sits inside a flat background. Bin 60 has higher right flank than left flank, yet shares the
        // exact same rightward elevation as parallel rows `64..72`, so transverse ridge contrast must
        // prevent bin 60 (and neighboring domain rows) from being falsely called as 1D stripes.
        let n = 160usize;
        let max_d = 90usize;
        let mut triplets = Vec::new();
        for i in 0..n {
            for j in (i + 1)..=(i + max_d).min(n - 1) {
                let d = (j - i) as f64;
                let mut mu = 80.0 * d.powf(-1.05);
                if (60..100).contains(&i) && (60..100).contains(&j) {
                    mu *= 2.0;
                }
                let y = mu.round().max(0.0) as f32;
                if y > 0.0 {
                    triplets.push((i as u32, j as u32, y));
                }
            }
        }
        let mat = BandMatrix::from_triplets("chrDom".into(), (n as u64) * 1_000, 1_000, n, max_d, &triplets);
        let mask = BinMask::from_valid(vec![true; n], 1_000);
        let bundle = ChromBundle {
            matrix: mat,
            mask,
            coarse_cis: None,
        };
        let m = fit_model_1d(&bundle, &Model1DConfig::default());
        assert_eq!(
            m.gamma_right[60], 0.0,
            "broad 2D domain edge must not be falsely called as a 1D stripe, got {}",
            m.gamma_right[60]
        );
    }

    #[test]
    fn multigrid_1kb_tad_boundary_stripe_is_recovered() {
        // 200 bins at 1 kb (`200 kb` -> triggers `5 kb -> 1 kb` multigrid, `200 / 5 = 40 >= 32`):
        // strong TAD barrier at edge 99.5 + rightward extrusion stripe launched from bin 100.
        let n = 200usize;
        let max_d = 90usize;
        let mut triplets = Vec::new();
        for i in 0..n {
            for j in (i + 1)..=(i + max_d).min(n - 1) {
                let d = (j - i) as f64;
                let p0 = 120.0 * d.powf(-1.05);
                let b_ext = if i < 100 && j >= 100 { (-1.6f64).exp() } else { 1.0 };
                let b_bg = 0.15 + 0.85 * b_ext;
                let stripe = if i == 100 && j >= 103 {
                    35.0 * d.powf(-0.20) * (-d / 120.0).exp()
                } else {
                    0.0
                };
                let y = (p0 * b_bg + stripe).round().max(0.0) as f32;
                if y > 0.0 {
                    triplets.push((i as u32, j as u32, y));
                }
            }
        }
        let mat = BandMatrix::from_triplets("chrMG".into(), (n as u64) * 1_000, 1_000, n, max_d, &triplets);
        let mask = BinMask::from_valid(vec![true; n], 1_000);
        let bundle = ChromBundle {
            matrix: mat,
            mask,
            coarse_cis: None,
        };
        let m = fit_model_1d(&bundle, &Model1DConfig::default());
        assert!(
            m.gamma_right[100] > 0.0,
            "multigrid 1 kb TAD-boundary rightward stripe at bin 100 should be recovered, got {}",
            m.gamma_right[100]
        );
    }

    #[test]
    fn moderate_5kb_stripe_passes_continuity_and_null_is_rejected() {
        // Verify `5 kb` single-bin (`blk = 1`, `dil_bins = 0`) continuity + even-length `med_oe`
        // cleanly separates a continuous `5 kb` extrusion stripe from a `1.0x` Poisson null.
        let mut st = 2026u64;
        let mut next_u = || -> f64 {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            (st as f64) / (u64::MAX as f64)
        };
        let mut sample_pois = |lam: f64| -> f64 {
            let l = (-lam).exp();
            let mut k = 0u32;
            let mut p = 1.0f64;
            loop {
                k += 1;
                p *= next_u().max(1e-15);
                if p <= l {
                    return (k - 1) as f64;
                }
            }
        };
        let mut stripe_rows = Vec::with_capacity(60);
        let mut null_rows = Vec::with_capacity(60);
        for k in 0..60 {
            let d = (k + 2) as f64;
            let bg = 2.2 * d.powf(-0.20);
            let basis = 2.5 * d.powf(-0.15) * (-d / 80.0).exp();
            stripe_rows.push((sample_pois(bg + 2.0 * basis), bg, basis, 0.05));
            null_rows.push((sample_pois(bg), bg, basis, 0.05));
        }
        let (g_real, _) = fit_stripe_1d_profile(&stripe_rows, 60, 1.0, 0.9, 60.0, 65.0, 4.0, 1, 0);
        let (g_null, _) = fit_stripe_1d_profile(&null_rows, 60, 1.0, 1.0, 65.0, 65.0, 4.0, 1, 0);
        assert!(g_real > 0.0, "continuous 5 kb stripe should survive continuity gate, got {g_real}");
        assert_eq!(g_null, 0.0, "5 kb null must be rejected, got {g_null}");
    }

    #[test]
    fn short_contigs_and_small_max_dist_do_not_panic() {
        // 1. Short 9 kb unplaced scaffold at 1 kb (`n_bins = 9`, `max_d = 8 < 10_000/1000`).
        let mut trips = Vec::new();
        for i in 0..9usize {
            for j in (i + 1)..9usize {
                trips.push((i as u32, j as u32, 3.0f32));
            }
        }
        let mat9 = BandMatrix::from_triplets("chrUn_short".into(), 9_000, 1_000, 9, 8, &trips);
        let bundle9 = ChromBundle {
            mask: BinMask {
                valid: vec![true; 9],
                cooler_weight: None,
                ignore_diags: 2,
            },
            matrix: mat9,
            coarse_cis: None,
        };
        let m9 = fit_model_1d(&bundle9, &Model1DConfig::default());
        assert_eq!(m9.n_bins, 9);

        // 2. Multigrid-eligible chromosome (`n_bins = 200`, `1 kb`) with small `--max-dist 25000`
        //    so `coarse_max_d = 4 < coarse_ignore + 4`.
        let mut trips2 = Vec::new();
        for i in 0..200usize {
            for d in 1..=25usize {
                if i + d < 200 {
                    trips2.push((i as u32, (i + d) as u32, (12.0 / (d as f32)).max(1.0)));
                }
            }
        }
        let mat200 = BandMatrix::from_triplets("chrSmallMaxD".into(), 200_000, 1_000, 200, 25, &trips2);
        let bundle200 = ChromBundle {
            mask: BinMask {
                valid: vec![true; 200],
                cooler_weight: None,
                ignore_diags: 2,
            },
            matrix: mat200,
            coarse_cis: None,
        };
        let m200 = fit_model_1d(&bundle200, &Model1DConfig::default());
        assert_eq!(m200.n_bins, 200);
        assert_eq!(m200.max_dist_bins, 25);
    }
}
