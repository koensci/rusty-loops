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
    /// Quadratic symmetry shrinkage `lambda_sym` pulling unstriped barriers toward `tau_L == tau_R`.
    pub barrier_sym_penalty: f64,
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
            barrier_sym_penalty: 0.25,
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
    /// Global extrusion-corner attribution scalars `(kappa_bb, kappa_sb, beta_ap)`.
    pub kappa_bb: f64,
    pub kappa_sb: f64,
    pub beta_ap: f64,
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
        for i in 0..n {
            if self.gamma_right[i] > 0.0 {
                self.active_right_stripes.push(i);
            }
            if self.gamma_left[i] > 0.0 {
                self.active_left_stripes.push(i);
            }
        }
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
        let comp = (self.kappa1 * ci * cj).exp();
        let b_ext = (-(self.prefix_t[j] - self.prefix_t[i])).exp();
        let b_bg = (1.0 - self.eta) + self.eta * b_ext;
        p_base * comp * b_bg
    }

    /// Directional extrusion stripe rate `Delta_stripe(i, j)` (`i < j`, exact interior edges `T_j - T_i`).
    #[inline]
    pub fn stripe_rate(&self, i: usize, j: usize) -> f64 {
        let gr = self.gamma_right[i];
        let gl = self.gamma_left[j];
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

    /// 1D-predicted convergent extrusion corner occupancy `f_ab^ext` (both double-barrier
    /// and one-sided stripe-into-barrier collisions; zero extra per-pair parameters).
    ///
    /// Pools barrier arrest over a symmetric physical `~5 kb` anchor window (`±w_bar`)
    /// so sub-kb loops offset by 1–3 kb from a multigrid CTCF edge are properly attributed,
    /// while interior attenuation integrates strictly between the anchors (`[a+w_bar..b-w_bar]`).
    #[inline]
    pub fn predicted_extrusion_corner(&self, a: usize, b: usize) -> f64 {
        if b <= a || b >= self.n_bins {
            return 0.0;
        }
        let w_bar = (3_000u64 / self.resolution.max(1)).clamp(1, 3) as usize;
        let la_lo = a.saturating_sub(w_bar);
        let la_hi = (a + 1).min(self.tau_left.len());
        let tau_a_l: f64 = self.tau_left[la_lo..la_hi].iter().sum();
        let rb_lo = b.saturating_sub(1);
        let rb_hi = (b + w_bar).min(self.tau_right.len());
        let tau_b_r: f64 = self.tau_right[rb_lo..rb_hi].iter().sum();

        let p_a_left = 1.0 - (-tau_a_l).exp();
        let p_b_right = 1.0 - (-tau_b_r).exp();

        let ga_lo = a.saturating_sub(w_bar);
        let ga_hi = (a + w_bar + 1).min(self.n_bins);
        let ga_r = self.gamma_right[ga_lo..ga_hi]
            .iter()
            .copied()
            .fold(0.0f64, f64::max);
        let gb_lo = b.saturating_sub(w_bar);
        let gb_hi = (b + w_bar + 1).min(self.n_bins);
        let gb_l = self.gamma_left[gb_lo..gb_hi]
            .iter()
            .copied()
            .fold(0.0f64, f64::max);

        // Normalize stripe amplitudes into dimensionless `[0, 1]` launch probabilities using `P0(10 kb)`
        // so convergent stripe-stripe (`R_a × L_b`) and stripe-barrier collisions share the exact same
        // depth-invariant scale as `p_a_left * p_b_right`!
        let d_ref = ((10_000u64 / self.resolution.max(1)) as usize).clamp(1, self.max_dist_bins);
        let p_ref = self.p0.get(d_ref).copied().unwrap_or(1.0).max(1e-9);
        let p_a_sr = 1.0 - (-(ga_r / p_ref)).exp();
        let p_b_sl = 1.0 - (-(gb_l / p_ref)).exp();

        let drive = self.kappa_bb * p_a_left * p_b_right
            + self.kappa_sb * (p_a_sr * p_b_sl + 0.5 * (p_a_sr * p_b_right + p_a_left * p_b_sl));
        if drive <= 0.0 {
            return 0.0;
        }
        let int_lo = (a + w_bar).min(b);
        let int_hi = b.saturating_sub(w_bar).max(int_lo);
        let interior = -0.5
            * ((self.prefix_tr[int_hi] - self.prefix_tr[int_lo])
                + (self.prefix_tl[int_hi] - self.prefix_tl[int_lo]));
        let d = (b - a) as f64;
        drive * interior.exp() * d.powf(-self.beta_ap) * (-d / self.lambda_bins).exp()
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

    // 1. Compute whole-chromosome 200 kb cis compartment eigenvector if available,
    //    or fall back to a fine-scale 20 kb local capture eigenvector on single-locus RCMC / Capture-C
    //    so sharp A/B microcompartment boundaries (especially in RAD21-IAA) do not recruit fake barriers!
    let mut c_fine = if let Some(ref cm) = bundle.coarse_cis {
        let ev = cm.compute_eigenvector();
        CoarseCisMatrix::prolongate_to_fine(&ev, cm.bin_size_bp, res, n)
    } else {
        vec![0.0; n]
    };
    if mask.n_valid() <= 6_000 && c_fine.iter().all(|&v| v == 0.0) {
        c_fine = CoarseCisMatrix::compute_local_capture_eigenvector(mat, &mask.valid, 20_000);
    }

    if n < 8 || mat.nnz() == 0 || mask.n_valid() < 4 {
        return empty_model(n, res, mat.max_dist_bins, mask.ignore_diags, c_fine, cfg);
    }

    // Decide whether to run coarse `5 kb -> fine` multigrid initialization.
    let factor = if res < cfg.coarse_res_bp && cfg.coarse_res_bp.is_multiple_of(res) {
        (cfg.coarse_res_bp / res) as usize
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
        fit_single_scale(mat, mask, c_fine, Some((&coarse_model, factor)), cfg)
    } else {
        fit_single_scale(mat, mask, c_fine, None, cfg)
    }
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
        active_right_stripes: Vec::new(),
        active_left_stripes: Vec::new(),
        beta_st: cfg.beta_st,
        lambda_bins: (cfg.default_lambda_bp / (res.max(1) as f64)).max(10.0),
        phi: vec![0.1; max_dist + 1],
        alpha_psf: 1.2,
        kappa_bb: 1.0,
        kappa_sb: 1.0,
        beta_ap: 0.25,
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

    // Prolongate smooth global scalars & coarse barrier/stripe hints when warm-starting fine grid.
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
        // Prolongate coarse stripes across their constituent fine bins (thinned/refined below).
        let scale_g = 1.0 / ((factor * factor) as f64);
        for &ci in &cm.active_right_stripes {
            let fi = (ci * factor + factor / 2).min(n - 1);
            if mask.valid[fi] {
                m.gamma_right[fi] = cm.gamma_right[ci] * scale_g;
            }
        }
        for &cj in &cm.active_left_stripes {
            let fj = (cj * factor + factor / 2).min(n - 1);
            if mask.valid[fj] {
                m.gamma_left[fj] = cm.gamma_left[cj] * scale_g;
            }
        }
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

    // --- Stage 3: Directional Extrusion Stripes `(gamma_right, gamma_left)` + Polarity Split ---
    // Always scans all valid bins (including short `3–150 kb` promoter/sub-TAD stripes on fine grid!).
    fit_directional_stripes(mat, mask, &mut m, cfg);
    refine_barrier_polarity(mat, mask, &mut m, cfg);

    // Final model-conditioned damped NB-Sinkhorn sweep (conditional on `M_bg + M_stripe` so hubs/stripes
    // do not depress `v_i`) + fresh fine-grid `phi(s)` calibration.
    damped_nb_sinkhorn_step(mat, mask, &mut m, cfg);
    estimate_p0_and_dp1(mat, mask, &mut m, d_short);
    estimate_phi_by_dist(mat, mask, &mut m);
    m.alpha_psf = estimate_alpha_psf(&m.p0, res, max_d);
    m.refresh_caches();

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
    // Uses deterministic striding on long diagonals (`d > 20`, `n > 40_000`) and skips `exp()` when
    // no barriers are active yet (`has_barriers == false`).
    let has_barriers = m.prefix_t.last().copied().unwrap_or(0.0) > 0.0;
    let denoms: Vec<(f64, f64, f64)> = (0..=max_d)
        .into_par_iter()
        .map(|d| {
            if d == 0 || d >= n {
                return (0.0, 0.0, 0.0);
            }
            let step = if n > 40_000 && d > 20 { 4usize } else { 1usize };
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

    // Keep exact unconstrained diagonals for `d <= d_short`, and log-space smooth `d > d_short`.
    m.p0[0] = 0.0;
    m.dp1[0] = 0.0;
    for d in 1..=max_d {
        if d <= d_short {
            m.p0[d] = raw_p0[d].max(1e-12);
        } else {
            let half_w = ((d as f64) * 0.08).round() as usize;
            let lo = d.saturating_sub(half_w).max(d_short + 1);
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
        // Hard orthogonality gauge constraint: `sum_{d >= ignore_d} w(d) * (dP1(d)/P0(d)) = 0`.
        let mut w_sum = 0.0f64;
        let mut wr_sum = 0.0f64;
        for d in m.ignore_diags.max(1)..=max_d {
            let w = denoms[d].0 * m.p0[d];
            w_sum += w;
            wr_sum += w * smooth_rel[d];
        }
        if w_sum > 0.0 {
            let mean_rel = wr_sum / w_sum;
            for d in 1..=max_d {
                m.dp1[d] = ((smooth_rel[d] - mean_rel).clamp(-0.75, 0.75)) * m.p0[d];
            }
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

    // Deterministic slab reduction for `kappa1`.
    let n_slabs = n.div_ceil(DET_SLAB_ROWS);
    let slab_k: Vec<(f64, f64, f64, f64)> = (0..n_slabs)
        .into_par_iter()
        .map(|s| {
            let r_lo = s * DET_SLAB_ROWS;
            let r_hi = ((s + 1) * DET_SLAB_ROWS).min(n);
            let mut acc = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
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
                        acc.0 += cnt as f64;
                    } else if prod < -0.1 {
                        acc.1 += cnt as f64;
                    }
                }
                let mut d = d_lo;
                while d <= max_d && i + d < n {
                    let j = i + d;
                    let vv = m.v[i] * m.v[j];
                    if vv > 0.0 {
                        let prod = ci * m.c[j];
                        let e = vv * m.p0[d] * (step as f64);
                        if prod > 0.1 {
                            acc.2 += e;
                        } else if prod < -0.1 {
                            acc.3 += e;
                        }
                    }
                    d += step;
                }
            }
            acc
        })
        .collect();
    let (mut obs_pos, mut obs_neg, mut exp_pos, mut exp_neg) = (0.0, 0.0, 0.0, 0.0);
    for (a0, a1, a2, a3) in slab_k {
        obs_pos += a0;
        obs_neg += a1;
        exp_pos += a2;
        exp_neg += a3;
    }

    if obs_pos > 10.0 && obs_neg > 10.0 && exp_pos > 0.0 && exp_neg > 0.0 {
        let ratio = (obs_pos / exp_pos) / (obs_neg / exp_neg);
        // Mean `c_i c_j` separation between positive and negative strata is roughly ~1.0.
        m.kappa1 = (0.5 * ratio.ln()).clamp(-0.7, 0.7);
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
/// Outlier pairs straddling sharp CTCF walls or focal summits are Huber-trimmed at `3.5 sigma`,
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
                    // Trim sharp boundary/loop jumps (`> 3.5 sigma` under moderate `phi = 0.15` prior).
                    let std_ref = (r_bar * inv_a_sum + 0.30 * r_bar * r_bar).max(1e-12).sqrt();
                    if diff.abs() > 3.5 * std_ref {
                        continue;
                    }
                    num[d] += diff * diff - r_bar * inv_a_sum;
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
            let est = (num_d[d] / den_d[d]).clamp(1e-3, 0.35);
            raw_phi[d] = est;
            last_phi = est;
        } else {
            raw_phi[d] = last_phi;
        }
    }
    m.phi[0] = raw_phi[1];
    for (d, slot) in m.phi.iter_mut().enumerate().take(max_d + 1).skip(1) {
        let hw = ((d as f64) * 0.25).round().max(2.0) as usize;
        let lo = d.saturating_sub(hw).max(1);
        let hi = (d + hw).min(max_d);
        let s: f64 = raw_phi[lo..=hi].iter().sum();
        *slot = (s / ((hi - lo + 1) as f64)).clamp(1e-3, 0.35);
    }
}

/// Estimate global excluded-volume scaling exponent `alpha_psf in [1.0, 1.5]` from `P0(s)` on `10–200 kb`.
fn estimate_alpha_psf(p0: &[f64], res: u64, max_d: usize) -> f64 {
    let d_lo = ((10_000u64 / res.max(1)) as usize).clamp(2, max_d);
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
    // using deterministic row slabs so floating-point summation is bit-identical across `-t`.
    let n_slabs = n.div_ceil(DET_SLAB_ROWS);
    let slab_sink: Vec<(Vec<f64>, Vec<f64>)> = (0..n_slabs)
        .into_par_iter()
        .map(|s| {
            let r_lo = s * DET_SLAB_ROWS;
            let r_hi = ((s + 1) * DET_SLAB_ROWS).min(n);
            let mut num_s = vec![0.0f64; n];
            let mut den_s = vec![0.0f64; n];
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
                    let d = j - i;
                    let m_ij = m.bg_rate(i, j) + m.stripe_rate(i, j);
                    let mu = vi * vj * m_ij;
                    let w = 1.0 / (1.0 + m.phi_at(d) * mu);
                    if y > 0.0 {
                        let wy = w * y;
                        num_s[i] += wy;
                        num_s[j] += wy;
                    }
                    den_s[i] += w * vj * m_ij;
                    den_s[j] += w * vi * m_ij;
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
                    let bg = m.bg_rate(i, j);
                    let st = m.stripe_rate(i, j);
                    let m_ij = bg + st;
                    let mu = vi * vj * m_ij;
                    let w = 1.0 / (1.0 + m.phi_at(d) * mu);
                    let wy = w * y;
                    num_s[i] += wy;
                    num_s[j] += wy;
                    den_s[i] += w * vj * m_ij - vj * bg;
                    den_s[j] += w * vi * m_ij - vi * bg;
                }
            }
            (num_s, den_s)
        })
        .collect();

    let mut num_exact = vec![0.0f64; n];
    for (num_s, den_s) in slab_sink {
        for i in 0..n {
            num_exact[i] += num_s[i];
            den[i] += den_s[i];
        }
    }

    // Include distal zero-count pixels along sparse active stripes (`gamma > 0`, `w_near < d <= max_d`).
    for &i in &m.active_right_stripes {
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
    for &j in &m.active_left_stripes {
        let vj = m.v[j];
        if vj <= 0.0 || j <= w_near + 1 {
            continue;
        }
        let i_hi = j.saturating_sub(w_near + 1);
        let i_lo = j.saturating_sub(max_d);
        for i in i_lo..=i_hi {
            let vi = m.v[i];
            if vi <= 0.0 || m.gamma_right[i] > 0.0 {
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

    // Damped geometric-mean Sinkhorn update + explicit log-mean gauge fix.
    for i in 0..n {
        if mask.valid[i] && m.v[i] > 0.0 && num_exact[i] > 0.0 && den[i] > 1e-12 {
            let ratio = (num_exact[i] / den[i]).clamp(0.05, 20.0);
            m.v[i] = (m.v[i] * ratio).sqrt();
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
    // On cold start (before `P0` rises above cross-TAD average), focus initial barrier birth on
    // TAD-scale separations (`<= 300 kb`) so long-range cross-TAD dilution cannot cancel insulation dips.
    let tad_scale_bins = ((300_000u64 / m.resolution.max(1)) as usize).clamp(ignore_d + 4, max_d);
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

    // 2. Exact NB Zone straddling gradient + Fisher curvature via deterministic slab difference arrays!
    let n_slabs = n.div_ceil(DET_SLAB_ROWS);
    let slab_bar: Vec<(Vec<f64>, Vec<f64>)> = (0..n_slabs)
        .into_par_iter()
        .map(|s| {
            let r_lo = s * DET_SLAB_ROWS;
            let r_hi = ((s + 1) * DET_SLAB_ROWS).min(n);
            let mut dg_s = vec![0.0f64; n];
            let mut dh_s = vec![0.0f64; n];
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
                    dg_s[i] += dg;
                    dg_s[j] -= dg;
                    dh_s[i] += dh;
                    dh_s[j] -= dh;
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
                    let dh = (w / mu) * neg_dmu * neg_dmu;
                    dg_s[i] += dg;
                    dg_s[j] -= dg;
                    dh_s[i] += dh;
                    dh_s[j] -= dh;
                }
            }
            (dg_s, dh_s)
        })
        .collect();

    let mut diff_g = vec![0.0f64; n];
    let mut diff_h = vec![0.0f64; n];
    for (dg_s, dh_s) in slab_bar {
        for k in 0..n {
            diff_g[k] += dg_s[k];
            diff_h[k] += dh_s[k];
        }
    }

    let mut cur_g = Dd::ZERO;
    let mut cur_h = Dd::ZERO;
    let mut h_tau = vec![0.0f64; n - 1];
    for k in 0..(n - 1) {
        cur_g = cur_g.add_f64(diff_g[k]);
        cur_h = cur_h.add_f64(diff_h[k]);
        grad_tau[k] += cur_g.to_f64();
        // Include distal Fisher curvature `eta * max(0, G_prony)` (`w ~ 1, dmu^2 / mu = mu_ext * (mu_ext/mu) ~ eta * G_prony`)
        // so whole-chromosome barrier z-scores & Newton steps match the Exact NB Zone scale!
        let distal_h = m.eta * prony_grad[k].max(0.0);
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

/// Fit sparse directional extrusion stripes `(gamma_right, gamma_left)` via joint 2-parameter
/// `(v_anchor, gamma)` profiling so Stage-1 visibility `v_i` cannot swallow one-sided stripes!
///
/// For each candidate anchor `i`, we profile `(v_i, gamma_right[i])` jointly across both flanks
/// (`left: k < i` and `right: j > i`) using the orthogonal distance scaling (`d^-0.25 e^{-d/lambda}`
/// vs `P0(d) ~ d^-1.15`) and left/right flank asymmetry; symmetrically for `gamma_left[j]`.
fn fit_directional_stripes(mat: &BandMatrix, mask: &BinMask, m: &mut Model1D, cfg: &Model1DConfig) {
    let n = mat.n_bins;
    let max_d = m.max_dist_bins;
    let ignore_d = m.ignore_diags;
    let w_stripe = ((3.0 * m.lambda_bins).round() as usize).clamp(ignore_d + 4, max_d);

    // Deterministic slab reduction for flank sums.
    type FlankOut = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);
    let n_slabs = n.div_ceil(DET_SLAB_ROWS);
    let slab_flanks: Vec<FlankOut> = (0..n_slabs)
        .into_par_iter()
        .map(|s| {
            let r_lo = s * DET_SLAB_ROWS;
            let r_hi = ((s + 1) * DET_SLAB_ROWS).min(n);
            let mut ly = vec![0.0f64; n];
            let mut lm = vec![0.0f64; n];
            let mut ry = vec![0.0f64; n];
            let mut rm = vec![0.0f64; n];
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
                    let bg = m.bg_rate(i, j);
                    let mu0 = (vi * vj * bg).max(1e-12);
                    let w = 1.0 / (1.0 + m.phi_at(j - i) * mu0);
                    ry[i] += w * y;
                    rm[i] += w * vj * bg;
                    ly[j] += w * y;
                    lm[j] += w * vi * bg;
                }
            }
            (ly, lm, ry, rm)
        })
        .collect();

    let mut left_y_sum = vec![0.0f64; n];
    let mut left_m_sum = vec![0.0f64; n];
    let mut right_y_sum = vec![0.0f64; n];
    let mut right_m_sum = vec![0.0f64; n];
    for (ly, lm, ry, rm) in slab_flanks {
        for k in 0..n {
            left_y_sum[k] += ly[k];
            left_m_sum[k] += lm[k];
            right_y_sum[k] += ry[k];
            right_m_sum[k] += rm[k];
        }
    }

    // 1. Rightward stripes `gamma_right[i]`: use unstriped-baseline `v_base` anchored on left flank
    // (or short-range contacts if near chromosome start) so `v_i` cannot absorb a rightward stripe!
    let right_res: Vec<(f64, f64)> = (0..n)
        .into_par_iter()
        .map(|i| {
            let vi_cur = m.v[i];
            if !mask.valid[i] || vi_cur <= 0.0 || i + ignore_d + 3 >= n {
                return (0.0, vi_cur);
            }
            // Baseline visibility estimate from opposite (left) flank if available, capped <= vi_cur.
            // Require genuine directional right-over-left asymmetry (`> 1.25x`), matching leftward stripes symmetrically.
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

            // Collect right-flank `(y, bg_no_v, basis_no_v, phi)`.
            let mut rows_r: Vec<(f64, f64, f64, f64)> = Vec::new();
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
                let bg_no_v = vj * m.bg_rate(i, j);
                let basis_no_v = vj
                    * (-(m.prefix_tr[j] - m.prefix_tr[i])).exp()
                    * df.powf(-m.beta_st)
                    * (-df / m.lambda_bins).exp();
                if basis_no_v <= 1e-18 {
                    continue;
                }
                rows_r.push((y, bg_no_v, basis_no_v, m.phi_at(d)));
            }
            if rows_r.len() < 5 {
                return (0.0, vi_cur);
            }

            // Continuity check + top-25% focal-dot trimming!
            // A genuine 1D extrusion stripe elevates the shaft continuously (`>= 55%` of shaft bins above `mu0`),
            // whereas a microcompartment E-P checkerboard row has isolated dots separated by baseline chromatin.
            let mut z_pairs: Vec<(f64, usize)> = rows_r
                .iter()
                .enumerate()
                .map(|(idx, &(y, bg_nv, _, _))| {
                    let mu0 = v_base * bg_nv;
                    ((y - mu0) / (mu0 + 1.0).sqrt(), idx)
                })
                .collect();
            let pos_frac = z_pairs.iter().filter(|&&(z, _)| z > 0.0).count() as f64
                / (z_pairs.len() as f64);
            if pos_frac < 0.55 {
                return (0.0, vi_cur);
            }
            z_pairs.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            let n_trim = ((rows_r.len() / 4).max(2)).min(rows_r.len().saturating_sub(4));
            let mut is_trimmed = vec![false; rows_r.len()];
            for &(_, idx) in z_pairs.iter().take(n_trim) {
                is_trimmed[idx] = true;
            }

            // Score test at `gamma = 0` under unstriped `v_base` on the continuous shaft (top 25% trimmed).
            let mut score0 = 0.0;
            let mut info0 = 0.0;
            for (idx, &(y, bg_nv, b_nv, phi)) in rows_r.iter().enumerate() {
                if is_trimmed[idx] {
                    continue;
                }
                let mu = (v_base * bg_nv).max(1e-12);
                let basis = v_base * b_nv;
                let w = 1.0 / (1.0 + phi * mu);
                score0 += ((y - mu) / mu) * w * basis;
                info0 += (w / mu) * basis * basis;
            }
            if info0 <= 1e-12 || score0 / info0.sqrt() <= cfg.stripe_l1_z {
                return (0.0, vi_cur);
            }

            let l1 = cfg.stripe_l1_z * info0.sqrt();
            let mut gamma = ((score0 - l1) / info0).max(0.0);
            for _ in 0..4 {
                let mut g = 0.0;
                let mut h = 0.0;
                for (idx, &(y, bg_nv, b_nv, phi)) in rows_r.iter().enumerate() {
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
            for (idx, &(y, bg_nv, b_nv, phi)) in rows_r.iter().enumerate() {
                if is_trimmed[idx] {
                    continue;
                }
                ll_h1 += nb_loglik_kernel(y, v_base * (bg_nv + gamma * b_nv), phi);
                ll_h0 += nb_loglik_kernel(y, vi_cur * bg_nv, phi);
            }
            // Include left-flank likelihood difference (`v_base` vs `vi_cur`) using Poisson/NB proxy.
            if left_m_sum[i] > 0.0 {
                ll_h1 += left_y_sum[i] * v_base.ln() - v_base * left_m_sum[i];
                ll_h0 += left_y_sum[i] * vi_cur.ln() - vi_cur * left_m_sum[i];
            }
            let lrt = 2.0 * (ll_h1 - ll_h0);
            if lrt > cfg.stripe_l1_z * cfg.stripe_l1_z && gamma > 0.0 {
                (gamma, v_base)
            } else {
                (0.0, vi_cur)
            }
        })
        .collect();

    let mut new_gr = vec![0.0; n];
    for i in 0..n {
        new_gr[i] = right_res[i].0;
    }

    // 2. Leftward stripes `gamma_left[j]`: use opposite (right) flank visibility `v_right[j]`
    // so Stage-1 `v[j]` cannot mask a leftward stripe either!
    let v_right_base: Vec<f64> = (0..n)
        .map(|j| {
            let vj_cur = m.v[j];
            if right_m_sum[j] > 1.0 && right_y_sum[j] > 0.0 {
                (right_y_sum[j] / right_m_sum[j]).clamp(0.1 * vj_cur, vj_cur)
            } else {
                vj_cur
            }
        })
        .collect();

    type LeftSlab = (Vec<f64>, Vec<f64>, Vec<u32>, Vec<u32>);
    let slab_l: Vec<LeftSlab> = (0..n_slabs)
        .into_par_iter()
        .map(|s| {
            let r_lo = s * DET_SLAB_ROWS;
            let r_hi = ((s + 1) * DET_SLAB_ROWS).min(n);
            let mut sc = vec![0.0f64; n];
            let mut inf = vec![0.0f64; n];
            let mut n_pos = vec![0u32; n];
            let mut n_tot = vec![0u32; n];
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
                let j_end = (i + w_stripe).min(n - 1);
                for j in (i + ignore_d)..=j_end {
                    let y = if p_idx < cols.len() && (cols[p_idx] as usize) == j {
                        let v = cnts[p_idx] as f64;
                        p_idx += 1;
                        v
                    } else {
                        0.0
                    };
                    let vj = v_right_base[j];
                    if !mask.valid[j] || vj <= 0.0 {
                        continue;
                    }
                    let d = j - i;
                    let df = d as f64;
                    let basis = vi
                        * vj
                        * (-(m.prefix_tl[j] - m.prefix_tl[i])).exp()
                        * df.powf(-m.beta_st)
                        * (-df / m.lambda_bins).exp();
                    if basis <= 1e-18 {
                        continue;
                    }
                    let mu0 = (vi * vj * m.bg_rate(i, j)).max(1e-12);
                    let w = 1.0 / (1.0 + m.phi_at(d) * mu0);
                    n_tot[j] += 1;
                    if y > mu0 {
                        n_pos[j] += 1;
                    }
                    // Huber-cap focal E-P dots tightly at `z = 2.5` so checkerboard dots cannot fake a leftward stripe!
                    let sd = (mu0 / w).sqrt();
                    let z_raw = (y - mu0) / sd;
                    let y_eff = if z_raw > 2.5 { mu0 + 2.5 * sd } else { y };
                    sc[j] += ((y_eff - mu0) / mu0) * w * basis;
                    inf[j] += (w / mu0) * basis * basis;
                }
            }
            (sc, inf, n_pos, n_tot)
        })
        .collect();
    let mut score_l = vec![0.0f64; n];
    let mut info_l = vec![0.0f64; n];
    let mut pos_l = vec![0u32; n];
    let mut tot_l = vec![0u32; n];
    for (sc, inf, np, nt) in slab_l {
        for j in 0..n {
            score_l[j] += sc[j];
            info_l[j] += inf[j];
            pos_l[j] += np[j];
            tot_l[j] += nt[j];
        }
    }

    let mut new_gl = vec![0.0f64; n];
    for j in 0..n {
        if mask.valid[j] && info_l[j] > 1e-12 && tot_l[j] >= 5 {
            let pos_frac = (pos_l[j] as f64) / (tot_l[j] as f64);
            let z = score_l[j] / info_l[j].sqrt();
            // Require continuous shaft (`>= 55%` positive bins) AND left-over-right asymmetry.
            let left_ratio = if left_m_sum[j] > 1.0 {
                left_y_sum[j] / left_m_sum[j]
            } else {
                0.0
            };
            let right_ratio = if right_m_sum[j] > 1.0 {
                right_y_sum[j] / right_m_sum[j]
            } else {
                left_ratio
            };
            if pos_frac >= 0.55 && z > cfg.stripe_l1_z && left_ratio > 1.25 * right_ratio.max(0.1) {
                let l1 = cfg.stripe_l1_z * info_l[j].sqrt();
                new_gl[j] = ((score_l[j] - l1) / info_l[j]).max(0.0);
            }
        }
    }

    // Non-maximum suppression within `+-1` bin so each stripe anchors cleanly at its summit bin,
    // and restore unstriped visibility `v_base` at newly discovered stripe anchors!
    m.gamma_right = nms_1d(&new_gr);
    m.gamma_left = nms_1d(&new_gl);
    for i in 0..n {
        if m.gamma_right[i] > 0.0 {
            m.v[i] = right_res[i].1;
        } else if m.gamma_left[i] > 0.0 {
            m.v[i] = v_right_base[i];
        }
    }
    gauge_fix_visibility(&mut m.v, &mask.valid);
    m.refresh_caches();
}

/// Split each active barrier `tau_k = tau_left[k] + tau_right[k]` into directional components
/// `(tau_left, tau_right)` using stripe-launch polarity + directional stripe termination,
/// regularized by `barrier_sym_penalty * (tau_left - tau_right)^2` on unstriped walls.
fn refine_barrier_polarity(mat: &BandMatrix, mask: &BinMask, m: &mut Model1D, cfg: &Model1DConfig) {
    let n = mat.n_bins;
    if n < 3 {
        return;
    }
    let mut asym_evidence = vec![0.0f64; n - 1];

    // 1. Direct anchor launch coupling:
    // Rightward stripe at bin `i` implies leftward-blocking wall `tau_left` at edge `i - 1/2` (`k = i - 1`).
    // Leftward stripe at bin `j` implies rightward-blocking wall `tau_right` at edge `j + 1/2` (`k = j`).
    for &i in &m.active_right_stripes {
        let strength = m.gamma_right[i];
        if i > 0 {
            asym_evidence[i - 1] += strength;
        }
    }
    for &j in &m.active_left_stripes {
        let strength = m.gamma_left[j];
        if j + 1 < n {
            asym_evidence[j] -= strength;
        }
    }

    // 2. Directional stripe termination along interior edges (using linear row slice scan + difference array!).
    let w_stripe = ((3.0 * m.lambda_bins).round() as usize).clamp(m.ignore_diags + 2, m.max_dist_bins);
    let one_minus_rho = 1.0 - m.rho;
    let mut asym_diff = vec![0.0f64; n];
    for &i in &m.active_right_stripes {
        let vi = m.v[i];
        if vi <= 0.0 {
            continue;
        }
        let j_lo = i + m.ignore_diags;
        let j_end = (i + w_stripe).min(n - 1);
        if j_lo > j_end {
            continue;
        }
        let (cols, cnts) = mat.row_slice(i);
        let mut p_idx = cols.partition_point(|&c| (c as usize) < j_lo);
        for j in j_lo..=j_end {
            let y = if p_idx < cols.len() && (cols[p_idx] as usize) == j {
                let v = cnts[p_idx] as f64;
                p_idx += 1;
                v
            } else {
                0.0
            };
            if !mask.valid[j] || m.v[j] <= 0.0 {
                continue;
            }
            let mu = m.mu_bg_stripe(i, j).max(1e-12);
            let st = vi * m.v[j] * m.stripe_rate(i, j);
            if st <= 1e-12 {
                continue;
            }
            let w = 1.0 / (1.0 + m.phi_at(j - i) * mu);
            let d_asym = ((y - mu) / mu) * w * one_minus_rho * st;
            asym_diff[i] += d_asym;
            asym_diff[j] -= d_asym;
        }
    }
    let mut run_asym = 0.0;
    for k in 0..(n - 1) {
        run_asym += asym_diff[k];
        asym_evidence[k] += run_asym;
    }

    // Update polarity fraction `f_left in [0, 1]` holding `tau_tot = tau_left + tau_right` fixed.
    for k in 0..(n - 1) {
        let tot = m.tau_left[k] + m.tau_right[k];
        if tot <= 0.0 {
            continue;
        }
        // Maximize `asym_evidence[k] * (tau_L - tau_R) - lambda_sym * (tau_L - tau_R)^2`
        // => `(tau_L - tau_R) = asym_evidence[k] / (2 * lambda_sym)`, clamped to `[-tot, tot]`.
        let delta = (asym_evidence[k] / (2.0 * cfg.barrier_sym_penalty.max(1e-6)))
            .clamp(-tot, tot);
        m.tau_left[k] = 0.5 * (tot + delta);
        m.tau_right[k] = 0.5 * (tot - delta);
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
}
