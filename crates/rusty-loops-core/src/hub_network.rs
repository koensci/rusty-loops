//! Per-hub fractional Brownian motion (fBm) Gaussian polymer network inversion
//! (PHi-C / HIPPS-DIMES / HLM bridge) separating direct physical tether couplings
//! from transitive polymer-mediated bystander triangles genome-wide in $O(K^3)$ per hub.

use std::collections::{HashMap, HashSet};

use rayon::prelude::*;

use crate::deconvolve::BiophysicalLoop;
use crate::matrix::{BandMatrix, BinMask};
use crate::model1d::Model1D;

/// Maximum hub size solved directly by $O(K^3)$ Cholesky inversion (larger components use
/// deterministic 2-hop / strongest-neighbor ego-subgraphs of size `<= MAX_HUB_K`).
const MAX_HUB_K: usize = 48;

/// Maximum pre-FDR component size for which all pairwise uncalled node patches are pre-cached
/// in `ChromHubCache` (larger components pre-cache all pairs inside 2-hop ego-subgraphs).
const MAX_DENSE_CACHE_K: usize = 256;

/// Dimensionless Gaussian capture-radius floor $\sigma_c^2$ anchored at $s_{\text{ref}} = 5\text{ kb}$.
const SIGMA_C2: f64 = 0.25;

/// Stage-1 active-set relaxed-Lasso relative distance tolerance $\tau_{uv} = 0.05 D_{uv}^{\text{obs}}$.
const LASSO_REL_TAU: f64 = 0.05;

/// Pre-measured un-barriered polymer patch statistics `(r_obs, z_score, raw_obs)`.
type PatchStats = (f64, f64, f64);
/// Canonical undirected node edge `(u, v)` (`u < v`).
type NodeEdge = (usize, usize);

/// Lightweight per-chromosome cache of pre-measured un-barriered polymer patch statistics
/// allowing exact post-global-BH-FDR hub re-annotation after `BandMatrix` is dropped (`< 1 MB`/chrom).
#[derive(Debug, Clone)]
pub struct ChromHubCache {
    pub chrom: String,
    pub alpha_psf: f64,
    /// Fixed pre-FDR node mapping: fine anchor bin -> node ID (`0..node_pos_bp.len()`).
    pub bin_to_node: HashMap<usize, usize>,
    /// Physical bp center of each node (anchored at its strongest-LRT anchor bin).
    pub node_pos_bp: Vec<f64>,
    /// Pre-measured `(r_obs, z, obs)` at exact called loop summits `(bin1, bin2)` (`bin1 < bin2`).
    pub summit_stats: HashMap<(u32, u32), PatchStats>,
    /// Pre-measured `(r_obs, z, obs)` for node pairs `(u, v)` (`u < v`) evaluated at `(node_bin[u], node_bin[v])`.
    pub pair_stats: HashMap<NodeEdge, PatchStats>,
}

impl ChromHubCache {
    pub fn empty(chrom: String, alpha_psf: f64) -> Self {
        Self {
            chrom,
            alpha_psf,
            bin_to_node: HashMap::new(),
            node_pos_bp: Vec::new(),
            summit_stats: HashMap::new(),
            pair_stats: HashMap::new(),
        }
    }
}

/// Pure-Rust `#![forbid(unsafe_code)]` Cholesky factorization `A = C C^T` of a symmetric positive
/// definite `k × k` row-major matrix, returning lower-triangular `C` (or `None` if not SPD).
fn cholesky_spd(a: &[f64], k: usize) -> Option<Vec<f64>> {
    let mut c = vec![0.0f64; k * k];
    for i in 0..k {
        for j in 0..=i {
            let mut sum = a[i * k + j];
            for p in 0..j {
                sum -= c[i * k + p] * c[j * k + p];
            }
            if i == j {
                if !sum.is_finite() || sum <= 1e-18 {
                    return None;
                }
                c[i * k + j] = sum.sqrt();
            } else {
                c[i * k + j] = sum / c[j * k + j];
            }
        }
    }
    Some(c)
}

/// Invert SPD matrix `A = C C^T` from its lower-triangular Cholesky factor `C`, returning `A^{-1}`
/// and `ln det(A) = 2 * sum_i ln C_{ii}`.
fn invert_from_chol(c: &[f64], k: usize) -> (Vec<f64>, f64) {
    let mut logdet = 0.0f64;
    // Compute lower-triangular `L_inv = C^{-1}` by forward substitution.
    let mut linv = vec![0.0f64; k * k];
    for i in 0..k {
        let diag = c[i * k + i];
        logdet += 2.0 * diag.ln();
        linv[i * k + i] = 1.0 / diag;
        for j in 0..i {
            let mut s = 0.0;
            for p in j..i {
                s += c[i * k + p] * linv[p * k + j];
            }
            linv[i * k + j] = -s / diag;
        }
    }
    // `A^{-1} = C^{-T} C^{-1}` (symmetric).
    let mut ainv = vec![0.0f64; k * k];
    for i in 0..k {
        for j in 0..=i {
            let mut s = 0.0;
            for p in i..k {
                s += linv[p * k + i] * linv[p * k + j];
            }
            ainv[i * k + j] = s;
            ainv[j * k + i] = s;
        }
    }
    (ainv, logdet)
}

/// Compute exact Moore–Penrose pseudoinverse $M^{+}$ and $\ln\det^{+}(M)$ for a rank-$(K-1)$
/// symmetric PSD matrix $M$ with nullspace $\text{span}(\mathbf{1})$, using optimal spectral
/// rank-1 shift $\beta = \operatorname{tr}(M) / (K(K-1))$:
/// $M^{+} = (M + \beta \mathbf{1}\mathbf{1}^T)^{-1} - \frac{1}{K^2\beta}\mathbf{1}\mathbf{1}^T$,
/// $\ln\det^{+}(M) = \ln\det(M + \beta \mathbf{1}\mathbf{1}^T) - \ln(K\beta)$.
fn pseudoinverse_and_logdet_rank_km1(m: &[f64], k: usize) -> Option<(Vec<f64>, f64)> {
    if k < 2 {
        return None;
    }
    let mut tr = 0.0f64;
    for i in 0..k {
        tr += m[i * k + i];
    }
    let kf = k as f64;
    let beta = (tr / (kf * (kf - 1.0))).max(1e-12);
    let mut shifted = m.to_vec();
    for v in &mut shifted {
        *v += beta;
    }
    let chol = cholesky_spd(&shifted, k)?;
    let (mut pinv, logdet_shifted) = invert_from_chol(&chol, k);
    let sub = 1.0 / (kf * kf * beta);
    for v in &mut pinv {
        *v -= sub;
    }
    let logdet_plus = logdet_shifted - (kf * beta).ln();
    Some((pinv, logdet_plus))
}

/// Build exact fractional Brownian motion (fBm) baseline squared-distance matrix $D^{(0)}$
/// and baseline precision Laplacian $L_0 = \Sigma_0^{+}$ for sorted anchor positions `pos_bp` (in bp).
fn build_fbm_baseline(pos_bp: &[f64], alpha_psf: f64) -> Option<(Vec<f64>, Vec<f64>)> {
    let k = pos_bp.len();
    if k < 2 {
        return None;
    }
    let two_nu = (2.0 * alpha_psf / 3.0).clamp(0.5, 1.0);
    let s_ref = 5_000.0f64;

    let mut d0 = vec![0.0f64; k * k];
    for i in 0..k {
        for j in (i + 1)..k {
            let sep = (pos_bp[j] - pos_bp[i]).abs().max(500.0);
            let val = (sep / s_ref).powf(two_nu);
            d0[i * k + j] = val;
            d0[j * k + i] = val;
        }
    }

    // Centered covariance `Sigma_0 = -0.5 * H * D0 * H`.
    let mut row_mean = vec![0.0f64; k];
    let mut grand_mean = 0.0f64;
    let kf = k as f64;
    for i in 0..k {
        let s: f64 = d0[(i * k)..((i + 1) * k)].iter().sum();
        row_mean[i] = s / kf;
        grand_mean += s;
    }
    grand_mean /= kf * kf;

    let mut sigma0 = vec![0.0f64; k * k];
    for i in 0..k {
        for j in 0..k {
            sigma0[i * k + j] = -0.5 * (d0[i * k + j] - row_mean[i] - row_mean[j] + grand_mean);
        }
    }

    let (l0, _) = pseudoinverse_and_logdet_rank_km1(&sigma0, k)?;
    Some((d0, l0))
}

/// Convert observed contact enhancement ratio `r_obs` into target squared spatial distance `d_obs`.
#[inline]
fn ratio_to_target_d2(d0: f64, r_obs: f64) -> f64 {
    let r = r_obs.clamp(0.25, 100.0);
    ((SIGMA_C2 + d0) * r.powf(-2.0 / 3.0) - SIGMA_C2).max(0.05 * SIGMA_C2)
}

/// Convert model squared spatial distance `d_mod` back into contact enhancement ratio `R`.
#[inline]
fn d2_to_ratio(d0: f64, d_mod: f64) -> f64 {
    ((SIGMA_C2 + d0) / (SIGMA_C2 + d_mod.max(0.0))).powf(1.5)
}

/// Solve the strictly convex HIPPS-DIMES objective:
/// `min_{k >= 0} -0.5 ln det^+(L_0 + sum k_e w_e w_e^T) + 0.5 sum k_e d_target_e`
/// via deterministic Spectral Projected Gradient (Barzilai–Borwein + Armijo backtracking).
fn solve_convex_springs(
    l0: &[f64],
    k: usize,
    edges: &[(usize, usize)],
    d_target: &[f64],
    k_init: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let m = edges.len();
    if m == 0 {
        let (g0, _) = pseudoinverse_and_logdet_rank_km1(l0, k)
            .unwrap_or_else(|| (vec![0.0; k * k], 0.0));
        return (Vec::new(), g0);
    }

    let eval_obj_grad = |ks: &[f64]| -> Option<(f64, Vec<f64>, Vec<f64>)> {
        let mut lmat = l0.to_vec();
        let mut lin = 0.0f64;
        for (e, &(u, v)) in edges.iter().enumerate() {
            let ke = ks[e];
            if ke > 0.0 {
                lmat[u * k + u] += ke;
                lmat[v * k + v] += ke;
                lmat[u * k + v] -= ke;
                lmat[v * k + u] -= ke;
                lin += ke * d_target[e];
            }
        }
        let (gmat, logdet) = pseudoinverse_and_logdet_rank_km1(&lmat, k)?;
        let obj = -0.5 * logdet + 0.5 * lin;
        let mut grad = vec![0.0f64; m];
        for (e, &(u, v)) in edges.iter().enumerate() {
            let d_mod = (gmat[u * k + u] + gmat[v * k + v] - 2.0 * gmat[u * k + v]).max(0.0);
            grad[e] = 0.5 * (d_target[e] - d_mod);
        }
        Some((obj, grad, gmat))
    };

    let mut ks = k_init.to_vec();
    let Some((mut obj, mut grad, mut gmat)) = eval_obj_grad(&ks) else {
        return (vec![0.0; m], vec![0.0; k * k]);
    };

    let mut step = 1.0f64;
    let mut recent_objs = [obj; 5];

    for iter in 0..150 {
        // Scale-invariant KKT projected-gradient residual check.
        let mut max_rel_kkt = 0.0f64;
        for e in 0..m {
            let pg = if ks[e] <= 0.0 {
                grad[e].min(0.0).abs()
            } else {
                grad[e].abs()
            };
            max_rel_kkt = max_rel_kkt.max(pg / d_target[e].max(1e-6));
        }
        if max_rel_kkt < 1e-6 {
            break;
        }

        // Non-monotone Grippo–Lampariello–Lucidi Armijo reference objective.
        let f_ref = recent_objs
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);

        let mut trial = vec![0.0f64; m];
        let mut accepted = false;
        let mut cur_step = step;
        for _ls in 0..20 {
            let mut dir_dot = 0.0f64;
            for e in 0..m {
                let next_k = (ks[e] - cur_step * grad[e]).clamp(0.0, 1e4);
                trial[e] = next_k;
                dir_dot += grad[e] * (next_k - ks[e]);
            }
            if let Some((new_obj, new_grad, new_gmat)) = eval_obj_grad(&trial)
                && new_obj <= f_ref + 1e-4 * dir_dot
            {
                // Barzilai–Borwein step update.
                let mut ss = 0.0;
                let mut sy = 0.0;
                for e in 0..m {
                    let dk = trial[e] - ks[e];
                    let dg = new_grad[e] - grad[e];
                    ss += dk * dk;
                    sy += dk * dg;
                }
                step = if sy > 1e-18 {
                    (ss / sy).clamp(1e-4, 1e3)
                } else {
                    (cur_step * 1.5).clamp(1e-4, 1e3)
                };
                ks = trial;
                obj = new_obj;
                grad = new_grad;
                gmat = new_gmat;
                recent_objs[(iter + 1) % 5] = obj;
                accepted = true;
                break;
            }
            cur_step *= 0.4;
        }
        if !accepted {
            break;
        }
    }

    (ks, gmat)
}

/// Core 2-stage active-set relaxed-Lasso hub network solver:
/// - Stage 1 fits with `tau_uv = LASSO_REL_TAU * d_obs` to select sparse active support `A`.
/// - Stage 2 refits `k_A >= 0` with `tau = 0` to eliminate Lasso shrinkage bias on active legs.
///
/// Returns `(k_map, direct_frac_map)` for every pair in `cand_edges`.
pub(crate) fn solve_hub_network(
    pos_bp: &[f64],
    alpha_psf: f64,
    cand_edges: &[(usize, usize)],
    cand_ratios: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let k = pos_bp.len();
    let m = cand_edges.len();
    if k < 2 || m == 0 {
        return (vec![0.0; m], vec![1.0; m]);
    }
    let Some((d0, l0)) = build_fbm_baseline(pos_bp, alpha_psf) else {
        return (vec![0.0; m], vec![1.0; m]);
    };

    // Exact closed-form for isolated `K = 2` pair (zero iterative cost, never NaN).
    if k == 2 {
        let mut ks = vec![0.0; m];
        let mut fracs = vec![0.0; m];
        for (e, &(u, v)) in cand_edges.iter().enumerate() {
            let r_obs = cand_ratios[e];
            if r_obs <= 1.05 {
                ks[e] = 0.0;
                fracs[e] = 0.0;
            } else {
                let d0_uv = d0[u * k + v];
                let d_obs = ratio_to_target_d2(d0_uv, r_obs);
                ks[e] = (1.0 / d_obs - 1.0 / d0_uv).max(0.0);
                fracs[e] = 1.0;
            }
        }
        return (ks, fracs);
    }

    let d_obs: Vec<f64> = cand_edges
        .iter()
        .enumerate()
        .map(|(e, &(u, v))| ratio_to_target_d2(d0[u * k + v], cand_ratios[e]))
        .collect();
    let d_pen: Vec<f64> = d_obs.iter().map(|&d| d * (1.0 + LASSO_REL_TAU)).collect();

    // Stage 1: Support selection with relative tolerance `LASSO_REL_TAU`.
    let init = vec![0.0; m];
    let (k_stage1, g_stage1) = solve_convex_springs(&l0, k, cand_edges, &d_pen, &init);

    // Collect active support `A = {e : k_stage1[e] > 1e-8}`.
    let active_idx: Vec<usize> = (0..m).filter(|&e| k_stage1[e] > 1e-8).collect();
    let (mut k_final, g_final) = if active_idx.is_empty() {
        (k_stage1, g_stage1)
    } else {
        let act_edges: Vec<(usize, usize)> = active_idx.iter().map(|&e| cand_edges[e]).collect();
        let act_d: Vec<f64> = active_idx.iter().map(|&e| d_obs[e]).collect();
        let act_init: Vec<f64> = active_idx.iter().map(|&e| k_stage1[e]).collect();
        let (k_act, g_act) = solve_convex_springs(&l0, k, &act_edges, &act_d, &act_init);
        let mut kf = vec![0.0f64; m];
        for (&orig_e, &kv) in active_idx.iter().zip(k_act.iter()) {
            kf[orig_e] = kv;
        }
        (kf, g_act)
    };

    // Build full precision matrix `L(k*)` only if needed for Sherman–Morrison fallback.
    let mut l_full_opt: Option<Vec<f64>> = None;

    let mut direct_fracs = vec![0.0f64; m];
    for (e, &(u, v)) in cand_edges.iter().enumerate() {
        let r_obs = cand_ratios[e];
        if r_obs <= 1.05 {
            k_final[e] = 0.0;
            direct_fracs[e] = 0.0;
            continue;
        }
        let d0_uv = d0[u * k + v];
        let ke = k_final[e];
        let d_mod = (g_final[u * k + u] + g_final[v * k + v] - 2.0 * g_final[u * k + v]).max(0.0);

        let d_lo_clamp = d_mod.min(d0_uv);
        let d_bystander = if ke <= 1e-12 {
            d_mod.clamp(0.0, d0_uv)
        } else {
            let denom = 1.0 - ke * d_mod;
            if denom > 1e-6 {
                (d_mod / denom).clamp(d_lo_clamp, d0_uv)
            } else {
                // Exact $O(K^3)$ Cholesky fallback when Sherman–Morrison approaches cancellation.
                let l_full = l_full_opt.get_or_insert_with(|| {
                    let mut lm = l0.clone();
                    for (idx2, &(a2, b2)) in cand_edges.iter().enumerate() {
                        let k2 = k_final[idx2];
                        if k2 > 0.0 {
                            lm[a2 * k + a2] += k2;
                            lm[b2 * k + b2] += k2;
                            lm[a2 * k + b2] -= k2;
                            lm[b2 * k + a2] -= k2;
                        }
                    }
                    lm
                });
                let mut l_minus = l_full.clone();
                l_minus[u * k + u] -= ke;
                l_minus[v * k + v] -= ke;
                l_minus[u * k + v] += ke;
                l_minus[v * k + u] += ke;
                if let Some((gm, _)) = pseudoinverse_and_logdet_rank_km1(&l_minus, k) {
                    (gm[u * k + u] + gm[v * k + v] - 2.0 * gm[u * k + v]).clamp(d_lo_clamp, d0_uv)
                } else {
                    d0_uv
                }
            }
        };

        let r_bystander = d2_to_ratio(d0_uv, d_bystander).max(1.0);
        direct_fracs[e] = ((r_obs - r_bystander) / (r_obs - 1.0)).clamp(0.0, 1.0);
    }

    (k_final, direct_fracs)
}

/// Measure un-barriered, un-striped polymer enhancement ratio `R_obs`, NB Z-score, and raw
/// patch observed count `obs` around bin pair `(bi, bj)` in `BandMatrix`.
fn measure_poly_patch_ratio(
    mat: &BandMatrix,
    mask: &BinMask,
    model: &Model1D,
    bi: usize,
    bj: usize,
    w_q: usize,
    max_d: usize,
) -> (f64, f64, f64) {
    if bj <= bi || bj - bi > max_d || bj >= mat.n_bins {
        return (1.0, 0.0, 0.0);
    }
    let w = w_q.min((bj - bi) / 3);
    let i_lo = bi.saturating_sub(w);
    let i_hi = (bi + w).min(mat.n_bins - 1);
    let j_lo = bj.saturating_sub(w);
    let j_hi = (bj + w).min(mat.n_bins - 1);

    let mut obs = 0.0f64;
    let mut exp = 0.0f64;
    let mut var = 0.0f64;
    for ri in i_lo..=i_hi {
        let vi = model.v[ri];
        if !mask.valid[ri] || vi <= 0.0 {
            continue;
        }
        let (cols, cnts) = mat.row_slice(ri);
        let mut p = cols.partition_point(|&c| (c as usize) < j_lo);
        for rj in j_lo..=j_hi {
            let y = if p < cols.len() && (cols[p] as usize) == rj {
                let v = cnts[p] as f64;
                p += 1;
                v
            } else {
                0.0
            };
            if rj <= ri
                || rj - ri < model.ignore_diags
                || rj - ri > max_d
                || !mask.valid[rj]
                || model.v[rj] <= 0.0
            {
                continue;
            }
            let mu = vi * model.v[rj] * model.poly_rate(ri, rj);
            if mu > 1e-12 {
                obs += y;
                exp += mu;
                let phi = model.phi_at(rj - ri);
                var += mu * (1.0 + phi * mu);
            }
        }
    }
    if exp <= 1e-9 {
        return (1.0, 0.0, obs);
    }
    // Adaptive empirical-Bayes shrinkage: avoids crushing sparse distal loops while flooring
    // single-read noise on sparse uncalled background pairs.
    let c0 = (0.25 * exp).clamp(0.5, 2.0);
    let ratio = ((obs + c0) / (exp + c0)).clamp(0.25, 100.0);
    let z = if var > 1e-12 {
        (obs - exp) / var.sqrt()
    } else {
        0.0
    };
    (ratio, z, obs)
}

#[inline]
fn uf_find(p: &mut [usize], mut x: usize) -> usize {
    while p[x] != x {
        p[x] = p[p[x]];
        x = p[x];
    }
    x
}

#[inline]
fn uf_union(p: &mut [usize], a: usize, b: usize) {
    let ra = uf_find(p, a);
    let rb = uf_find(p, b);
    if ra != rb {
        if ra < rb {
            p[rb] = ra;
        } else {
            p[ra] = rb;
        }
    }
}

/// Build a deterministic `<= MAX_HUB_K` true 2-hop ego-subgraph around edge `(u, v)`:
/// 1. `u` and `v`,
/// 2. common 1-hop neighbors (preserving all triangles incident to `(u, v)`),
/// 3. remaining strongest 1-hop neighbors of `u` and `v`,
/// 4. strongest 2-hop neighbors reached via BFS from the 1-hop frontier.
fn build_ego_nodes(u: usize, v: usize, adj: &[Vec<(usize, f64)>]) -> Vec<usize> {
    let mut ego_set: HashSet<usize> = HashSet::with_capacity(MAX_HUB_K);
    ego_set.insert(u);
    ego_set.insert(v);

    // 1. Common 1-hop neighbors sorted by combined incident LRT descending, then node ID ascending.
    let mut u_map: HashMap<usize, f64> = HashMap::with_capacity(adj[u].len());
    for &(nb, lrt) in &adj[u] {
        let entry = u_map.entry(nb).or_insert(0.0);
        if lrt > *entry {
            *entry = lrt;
        }
    }
    let mut common: Vec<(usize, f64)> = Vec::new();
    for &(nb, lrt_v) in &adj[v] {
        if let Some(&lrt_u) = u_map.get(&nb) {
            common.push((nb, lrt_u + lrt_v));
        }
    }
    common.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    for (nb, _) in common {
        if ego_set.len() >= MAX_HUB_K {
            break;
        }
        ego_set.insert(nb);
    }

    // 2. Remaining strongest 1-hop neighbors of `u` and `v`.
    let mut one_hop: Vec<(usize, f64)> = Vec::with_capacity(adj[u].len() + adj[v].len());
    one_hop.extend_from_slice(&adj[u]);
    one_hop.extend_from_slice(&adj[v]);
    one_hop.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    for (nb, _) in one_hop {
        if ego_set.len() >= MAX_HUB_K {
            break;
        }
        ego_set.insert(nb);
    }

    // 3. True 2-hop BFS expansion from the 1-hop frontier (ordered by max incident LRT, then node ID).
    if ego_set.len() < MAX_HUB_K {
        let mut frontier: Vec<usize> = ego_set.iter().copied().filter(|&x| x != u && x != v).collect();
        frontier.sort_unstable();
        let mut two_hop_best: HashMap<usize, f64> = HashMap::new();
        for w in frontier {
            for &(x, lrt) in &adj[w] {
                if !ego_set.contains(&x) {
                    let entry = two_hop_best.entry(x).or_insert(f64::NEG_INFINITY);
                    if lrt > *entry {
                        *entry = lrt;
                    }
                }
            }
        }
        let mut two_hop: Vec<(usize, f64)> = two_hop_best.into_iter().collect();
        two_hop.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        for (x, _) in two_hop {
            if ego_set.len() >= MAX_HUB_K {
                break;
            }
            ego_set.insert(x);
        }
    }

    let mut ego_nodes: Vec<usize> = ego_set.into_iter().collect();
    ego_nodes.sort_unstable();
    ego_nodes
}

/// Core pure-data hub solver operating on any subset of loops (pre-FDR or post-global-BH-FDR)
/// using pre-measured patch statistics from `ChromHubCache` (zero `BandMatrix` needed).
fn solve_indexed_loops_from_cache(
    cache: &ChromHubCache,
    loops: &[BiophysicalLoop],
    indices: &[usize],
) -> Vec<(usize, f64, f64, usize)> {
    if indices.is_empty() || cache.node_pos_bp.is_empty() {
        return Vec::new();
    }
    let n_nodes = cache.node_pos_bp.len();
    let mut parent: Vec<usize> = (0..n_nodes).collect();
    let mut adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_nodes];
    let mut active_nodes: Vec<bool> = vec![false; n_nodes];
    let mut loop_node_pair: Vec<(usize, (usize, usize))> = Vec::with_capacity(indices.len());
    // Track strongest-LRT surviving loop summit `(bin1, bin2)` for each unique node edge `(u, v)`.
    let mut best_edge_summit: HashMap<(usize, usize), (f64, u32, u32)> =
        HashMap::with_capacity(indices.len());
    let mut self_updates: Vec<(usize, f64, f64, usize)> = Vec::new();

    for &li in indices {
        let l = &loops[li];
        let Some(&u0) = cache.bin_to_node.get(&(l.bin1 as usize)) else {
            self_updates.push((li, 0.0, 0.0, 1));
            continue;
        };
        let Some(&v0) = cache.bin_to_node.get(&(l.bin2 as usize)) else {
            self_updates.push((li, 0.0, 0.0, 1));
            continue;
        };
        let (u, v) = if u0 <= v0 { (u0, v0) } else { (v0, u0) };
        if u == v {
            self_updates.push((li, 0.0, 1.0, 1));
            continue;
        }
        loop_node_pair.push((li, (u, v)));
        active_nodes[u] = true;
        active_nodes[v] = true;
        uf_union(&mut parent, u, v);
        adj[u].push((v, l.lrt));
        adj[v].push((u, l.lrt));

        let b1 = l.bin1.min(l.bin2);
        let b2 = l.bin1.max(l.bin2);
        best_edge_summit
            .entry((u, v))
            .and_modify(|cur| {
                if l.lrt > cur.0 || (l.lrt == cur.0 && (b1, b2) < (cur.1, cur.2)) {
                    *cur = (l.lrt, b1, b2);
                }
            })
            .or_insert((l.lrt, b1, b2));
    }

    for nbrs in &mut adj {
        nbrs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    }

    let mut comp_nodes: HashMap<usize, Vec<usize>> = HashMap::new();
    for (u, &is_act) in active_nodes.iter().enumerate() {
        if is_act {
            let r = uf_find(&mut parent, u);
            comp_nodes.entry(r).or_default().push(u);
        }
    }
    let mut comp_loops: HashMap<usize, Vec<(usize, NodeEdge)>> = HashMap::new();
    for (li, (u, v)) in loop_node_pair {
        let r = uf_find(&mut parent, u);
        comp_loops.entry(r).or_default().push((li, (u, v)));
    }

    let mut hub_roots: Vec<usize> = comp_loops.keys().copied().collect();
    hub_roots.sort_unstable();

    let solve_subgraph = |sub_nodes: &[usize],
                          called_edges: &HashMap<(usize, usize), (f64, f64, f64)>|
     -> HashMap<(usize, usize), (f64, f64)> {
        let k = sub_nodes.len();
        let sub_pos: Vec<f64> = sub_nodes.iter().map(|&gn| cache.node_pos_bp[gn]).collect();

        let mut cand_edges: Vec<(usize, usize)> = Vec::new();
        let mut cand_ratios: Vec<f64> = Vec::new();
        for a in 0..k {
            for b in (a + 1)..k {
                let ga = sub_nodes[a];
                let gb = sub_nodes[b];
                if let Some(&(r_obs, _, _)) = called_edges.get(&(ga, gb)) {
                    cand_edges.push((a, b));
                    cand_ratios.push(r_obs);
                } else if let Some(&(r_obs, z, obs)) = cache.pair_stats.get(&(ga, gb))
                    && obs >= 4.0
                    && z >= 3.0
                    && r_obs >= 1.5
                {
                    cand_edges.push((a, b));
                    cand_ratios.push(r_obs);
                }
            }
        }

        let (ks, fracs) = solve_hub_network(&sub_pos, cache.alpha_psf, &cand_edges, &cand_ratios);
        let mut res_map = HashMap::with_capacity(cand_edges.len());
        for (idx, &(a, b)) in cand_edges.iter().enumerate() {
            res_map.insert((sub_nodes[a], sub_nodes[b]), (ks[idx], fracs[idx]));
        }
        res_map
    };

    let per_hub_updates: Vec<Vec<(usize, f64, f64, usize)>> = hub_roots
        .into_par_iter()
        .map(|root| {
            let nodes = &comp_nodes[&root];
            let l_items = &comp_loops[&root];
            let hub_k = nodes.len();

            let mut called_edges: HashMap<(usize, usize), (f64, f64, f64)> =
                HashMap::with_capacity(l_items.len());
            for &(_, key) in l_items {
                called_edges.entry(key).or_insert_with(|| {
                    if let Some(&(_, b1, b2)) = best_edge_summit.get(&key)
                        && let Some(&st) = cache.summit_stats.get(&(b1, b2))
                    {
                        st
                    } else {
                        cache.pair_stats.get(&key).copied().unwrap_or((1.0, 0.0, 0.0))
                    }
                });
            }

            let mut updates = Vec::with_capacity(l_items.len());
            let use_direct = if hub_k <= MAX_HUB_K {
                let mut all_present = true;
                'check: for a in 0..hub_k {
                    for b in (a + 1)..hub_k {
                        let key = (nodes[a].min(nodes[b]), nodes[a].max(nodes[b]));
                        if !called_edges.contains_key(&key) && !cache.pair_stats.contains_key(&key) {
                            all_present = false;
                            break 'check;
                        }
                    }
                }
                all_present
            } else {
                false
            };

            if use_direct {
                let mut sorted_nodes = nodes.clone();
                sorted_nodes.sort_unstable();
                let res_map = solve_subgraph(&sorted_nodes, &called_edges);
                for &(li, key) in l_items {
                    let (kv, df) = res_map.get(&key).copied().unwrap_or((0.0, 0.0));
                    updates.push((li, kv, df, hub_k));
                }
            } else {
                let mut unique_edges: Vec<(usize, usize)> = called_edges.keys().copied().collect();
                unique_edges.sort_unstable();
                let mut edge_cache: HashMap<(usize, usize), (f64, f64)> =
                    HashMap::with_capacity(unique_edges.len());
                for &(u, v) in &unique_edges {
                    let ego_nodes = build_ego_nodes(u, v, &adj);
                    let sub_map = solve_subgraph(&ego_nodes, &called_edges);
                    let val = sub_map.get(&(u, v)).copied().unwrap_or((0.0, 0.0));
                    edge_cache.insert((u, v), val);
                }
                for &(li, key) in l_items {
                    let (kv, df) = edge_cache.get(&key).copied().unwrap_or((0.0, 0.0));
                    updates.push((li, kv, df, hub_k));
                }
            }
            updates
        })
        .collect();

    let mut out = self_updates;
    for hub_u in per_hub_updates {
        out.extend(hub_u);
    }
    out
}

/// Re-annotate loops on a single chromosome using its pre-computed `ChromHubCache`
/// (e.g., after global BH-FDR filtering drops marginal edges and splits hubs).
pub fn annotate_loops_from_cache(cache: &ChromHubCache, loops: &mut [BiophysicalLoop]) {
    if loops.is_empty() {
        return;
    }
    let indices: Vec<usize> = (0..loops.len()).collect();
    for (li, kv, df, hk) in solve_indexed_loops_from_cache(cache, loops, &indices) {
        loops[li].direct_spring_k = kv;
        loops[li].direct_fraction = df;
        loops[li].hub_size = hk;
    }
}

/// Re-annotate a genome-wide loop list after `apply_global_bh_fdr` using per-chromosome
/// `ChromHubCache`s so `hub_size`, `direct_fraction`, and `direct_spring_k` reflect the exact
/// surviving globally FDR-filtered loop set.
pub fn annotate_hub_network_from_caches(
    caches: &HashMap<String, ChromHubCache>,
    loops: &mut [BiophysicalLoop],
) {
    if loops.is_empty() || caches.is_empty() {
        return;
    }
    let mut by_chrom: HashMap<String, Vec<usize>> = HashMap::new();
    for (li, l) in loops.iter().enumerate() {
        by_chrom.entry(l.chrom.clone()).or_default().push(li);
    }
    let mut chroms: Vec<String> = by_chrom.keys().cloned().collect();
    chroms.sort_unstable();
    for chrom in chroms {
        if let Some(cache) = caches.get(&chrom) {
            let indices = &by_chrom[&chrom];
            let updates = solve_indexed_loops_from_cache(cache, loops, indices);
            for (li, kv, df, hk) in updates {
                loops[li].direct_spring_k = kv;
                loops[li].direct_fraction = df;
                loops[li].hub_size = hk;
            }
        }
    }
}

/// Annotate every called `BiophysicalLoop` on a chromosome with `direct_fraction`,
/// `direct_spring_k`, and `hub_size` via per-hub fBm Gaussian polymer network inversion,
/// returning a lightweight `ChromHubCache` for exact post-global-BH-FDR re-annotation.
pub fn annotate_hub_network(
    mat: &BandMatrix,
    mask: &BinMask,
    model: &Model1D,
    loops: &mut [BiophysicalLoop],
) -> ChromHubCache {
    if loops.is_empty() {
        return ChromHubCache::empty(mat.chrom.clone(), model.alpha_psf);
    }
    let res = mat.resolution.max(1);
    let max_d = model.max_dist_bins;
    let w_node = ((2_000u64 / res) as usize).max(1);
    let w_q = if res <= 2_500 { 1usize } else { 0usize };

    // 1. Collect unique loop anchor bins, per-bin strongest LRT, and forbidden same-loop pairs so
    //    close E-P loops (e.g. 5 kb spacing) NEVER collapse into self-loops!
    let mut raw_bins: Vec<usize> = Vec::with_capacity(loops.len() * 2);
    let mut bin_best_lrt: HashMap<usize, f64> = HashMap::with_capacity(loops.len() * 2);
    let mut loop_bin_pairs: HashSet<(usize, usize)> = HashSet::with_capacity(loops.len());
    let mut unique_summits: Vec<(u32, u32)> = Vec::with_capacity(loops.len());
    for l in loops.iter() {
        let a = l.bin1 as usize;
        let b = l.bin2 as usize;
        raw_bins.push(a);
        raw_bins.push(b);
        for &bin in &[a, b] {
            let entry = bin_best_lrt.entry(bin).or_insert(f64::NEG_INFINITY);
            if l.lrt > *entry {
                *entry = l.lrt;
            }
        }
        loop_bin_pairs.insert((a.min(b), a.max(b)));
        unique_summits.push((l.bin1.min(l.bin2), l.bin1.max(l.bin2)));
    }
    raw_bins.sort_unstable();
    raw_bins.dedup();
    unique_summits.sort_unstable();
    unique_summits.dedup();

    // Deterministic bounded-diameter anchor clustering (diameter <= 2 * w_node, never merging
    // two anchors that are directly connected by a called loop).
    let mut bin_to_node: HashMap<usize, usize> = HashMap::with_capacity(raw_bins.len());
    let mut node_members: Vec<Vec<usize>> = Vec::new();
    for &b in &raw_bins {
        let can_merge = if let Some(last) = node_members.last() {
            let first_b = last[0];
            let prev_b = *last.last().unwrap();
            b.saturating_sub(prev_b) <= w_node
                && b.saturating_sub(first_b) <= 2 * w_node
                && !last
                    .iter()
                    .any(|&m| loop_bin_pairs.contains(&(m.min(b), m.max(b))))
        } else {
            false
        };
        if can_merge {
            let nid = node_members.len() - 1;
            node_members[nid].push(b);
            bin_to_node.insert(b, nid);
        } else {
            let nid = node_members.len();
            node_members.push(vec![b]);
            bin_to_node.insert(b, nid);
        }
    }

    // Represent each node by its strongest-LRT member bin (tie-broken by smallest bin coordinate)
    // so node positions do not shift away from loop summits or drift after post-FDR edge pruning.
    let n_nodes = node_members.len();
    let node_bin: Vec<usize> = node_members
        .iter()
        .map(|ms| {
            ms.iter()
                .copied()
                .max_by(|&a, &b| {
                    let la = bin_best_lrt.get(&a).copied().unwrap_or(0.0);
                    let lb = bin_best_lrt.get(&b).copied().unwrap_or(0.0);
                    la.total_cmp(&lb).then_with(|| b.cmp(&a))
                })
                .unwrap_or(ms[0])
        })
        .collect();
    let node_pos_bp: Vec<f64> = node_bin
        .iter()
        .map(|&b| ((b as f64) + 0.5) * (res as f64))
        .collect();

    // 2. Pre-measure exact summit patch statistics in parallel.
    let summit_vec: Vec<((u32, u32), PatchStats)> = unique_summits
        .into_par_iter()
        .map(|(b1, b2)| {
            let st = measure_poly_patch_ratio(mat, mask, model, b1 as usize, b2 as usize, w_q, max_d);
            ((b1, b2), st)
        })
        .collect();
    let summit_stats: HashMap<(u32, u32), PatchStats> = summit_vec.into_iter().collect();

    // 3. Identify pre-FDR connected hubs and collect all node pairs needed for pre-caching.
    let mut parent: Vec<usize> = (0..n_nodes).collect();
    let mut adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_nodes];
    let mut comp_edges: HashMap<usize, Vec<(usize, usize)>> = HashMap::new();
    for l in loops.iter() {
        let u0 = bin_to_node[&(l.bin1 as usize)];
        let v0 = bin_to_node[&(l.bin2 as usize)];
        let (u, v) = if u0 <= v0 { (u0, v0) } else { (v0, u0) };
        if u != v {
            uf_union(&mut parent, u, v);
            adj[u].push((v, l.lrt));
            adj[v].push((u, l.lrt));
        }
    }
    for nbrs in &mut adj {
        nbrs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    }
    let mut comp_nodes: HashMap<usize, Vec<usize>> = HashMap::new();
    for u in 0..n_nodes {
        let r = uf_find(&mut parent, u);
        comp_nodes.entry(r).or_default().push(u);
    }
    for l in loops.iter() {
        let u0 = bin_to_node[&(l.bin1 as usize)];
        let v0 = bin_to_node[&(l.bin2 as usize)];
        let (u, v) = if u0 <= v0 { (u0, v0) } else { (v0, u0) };
        if u != v {
            let r = uf_find(&mut parent, u);
            comp_edges.entry(r).or_default().push((u, v));
        }
    }

    let mut pairs_to_measure: Vec<(usize, usize)> = Vec::new();
    let mut hub_roots: Vec<usize> = comp_edges.keys().copied().collect();
    hub_roots.sort_unstable();
    for root in hub_roots {
        let nodes = &comp_nodes[&root];
        if nodes.len() <= MAX_DENSE_CACHE_K {
            for a in 0..nodes.len() {
                for b in (a + 1)..nodes.len() {
                    let ga = nodes[a];
                    let gb = nodes[b];
                    pairs_to_measure.push((ga.min(gb), ga.max(gb)));
                }
            }
        } else {
            let mut uniq_e = comp_edges[&root].clone();
            uniq_e.sort_unstable();
            uniq_e.dedup();
            for (u, v) in uniq_e {
                let ego = build_ego_nodes(u, v, &adj);
                for a in 0..ego.len() {
                    for b in (a + 1)..ego.len() {
                        pairs_to_measure.push((ego[a], ego[b]));
                    }
                }
            }
        }
    }
    pairs_to_measure.sort_unstable();
    pairs_to_measure.dedup();

    let pair_vec: Vec<(NodeEdge, PatchStats)> = pairs_to_measure
        .into_par_iter()
        .map(|(u, v)| {
            let bi = node_bin[u].min(node_bin[v]);
            let bj = node_bin[u].max(node_bin[v]);
            let st = measure_poly_patch_ratio(mat, mask, model, bi, bj, w_q, max_d);
            ((u, v), st)
        })
        .collect();
    let pair_stats: HashMap<NodeEdge, PatchStats> = pair_vec.into_iter().collect();

    let cache = ChromHubCache {
        chrom: mat.chrom.clone(),
        alpha_psf: model.alpha_psf,
        bin_to_node,
        node_pos_bp,
        summit_stats,
        pair_stats,
    };

    annotate_loops_from_cache(&cache, loops);
    cache
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fbm_baseline_pseudoinverse_recovers_exact_squared_distances() {
        let pos = [10_000.0, 45_000.0, 90_000.0, 160_000.0, 300_000.0];
        for &alpha in &[1.0, 1.2, 1.5] {
            let (d0, l0) = build_fbm_baseline(&pos, alpha).unwrap();
            let k = pos.len();
            let (g0, _) = pseudoinverse_and_logdet_rank_km1(&l0, k).unwrap();
            for i in 0..k {
                for j in 0..k {
                    let d_rec = g0[i * k + i] + g0[j * k + j] - 2.0 * g0[i * k + j];
                    assert!(
                        (d_rec - d0[i * k + j]).abs() < 1e-10,
                        "alpha={alpha} ({i},{j}): d_rec={d_rec} vs d0={}",
                        d0[i * k + j]
                    );
                }
            }
        }
    }

    #[test]
    fn pure_bystander_triangle_gets_zero_spring_and_zero_direct_fraction() {
        // 3-node fBm polymer: A=0, B=50 kb, C=100 kb (`alpha = 1.2`).
        // Ground truth: strong direct springs ONLY on `(A, B)` and `(B, C)` (`k_AB = k_BC = 0.6`),
        // ZERO direct spring on `(A, C)` (`k_AC = 0.0`).
        let pos = [0.0, 50_000.0, 100_000.0];
        let alpha = 1.2;
        let (d0, l0) = build_fbm_baseline(&pos, alpha).unwrap();
        let k = 3usize;
        let mut l_true = l0.clone();
        for &(u, v, kv) in &[(0usize, 1usize, 0.6f64), (1, 2, 0.6)] {
            l_true[u * k + u] += kv;
            l_true[v * k + v] += kv;
            l_true[u * k + v] -= kv;
            l_true[v * k + u] -= kv;
        }
        let (g_true, _) = pseudoinverse_and_logdet_rank_km1(&l_true, k).unwrap();

        let edges = [(0, 1), (1, 2), (0, 2)];
        let ratios: Vec<f64> = edges
            .iter()
            .map(|&(u, v)| {
                let d_true = g_true[u * k + u] + g_true[v * k + v] - 2.0 * g_true[u * k + v];
                d2_to_ratio(d0[u * k + v], d_true)
            })
            .collect();
        // Verify `(A, C)` indeed has a nontrivial polymer-mediated bystander enrichment!
        assert!(ratios[2] > 1.3, "expected bystander enrichment on (A,C), got {}", ratios[2]);

        let (k_fit, fracs) = solve_hub_network(&pos, alpha, &edges, &ratios);
        assert!(
            k_fit[2] < 1e-6 && fracs[2] < 0.01,
            "pure bystander (A,C) should have k=0 & direct_fraction~0, got k={:.6} frac={:.4}",
            k_fit[2],
            fracs[2]
        );
        assert!(
            (k_fit[0] - 0.6).abs() < 1e-3 && fracs[0] > 0.85,
            "direct leg (A,B) recovery failed: k={:.4} frac={:.4}",
            k_fit[0],
            fracs[0]
        );
        assert!(
            (k_fit[1] - 0.6).abs() < 1e-3 && fracs[1] > 0.85,
            "direct leg (B,C) recovery failed: k={:.4} frac={:.4}",
            k_fit[1],
            fracs[1]
        );
    }

    #[test]
    fn direct_3way_clique_retains_positive_direct_fraction_on_all_edges() {
        let pos = [0.0, 40_000.0, 80_000.0];
        let alpha = 1.2;
        let (d0, l0) = build_fbm_baseline(&pos, alpha).unwrap();
        let k = 3usize;
        let mut l_true = l0.clone();
        for &(u, v, kv) in &[(0usize, 1usize, 0.4f64), (1, 2, 0.4), (0, 2, 0.5)] {
            l_true[u * k + u] += kv;
            l_true[v * k + v] += kv;
            l_true[u * k + v] -= kv;
            l_true[v * k + u] -= kv;
        }
        let (g_true, _) = pseudoinverse_and_logdet_rank_km1(&l_true, k).unwrap();
        let edges = [(0, 1), (1, 2), (0, 2)];
        let ratios: Vec<f64> = edges
            .iter()
            .map(|&(u, v)| {
                let d_true = g_true[u * k + u] + g_true[v * k + v] - 2.0 * g_true[u * k + v];
                d2_to_ratio(d0[u * k + v], d_true)
            })
            .collect();
        let (k_fit, fracs) = solve_hub_network(&pos, alpha, &edges, &ratios);
        for e in 0..3 {
            assert!(
                k_fit[e] > 0.3 && fracs[e] > 0.50,
                "direct clique edge {e} lost direct signal: k={:.4} frac={:.4}",
                k_fit[e],
                fracs[e]
            );
        }
    }

    #[test]
    fn low_ratio_edges_get_zero_spring_and_zero_direct_fraction() {
        // K = 2 isolated edge with r_obs <= 1.05 must yield k = 0 and direct_fraction = 0.0.
        let (k2, f2) = solve_hub_network(&[0.0, 50_000.0], 1.2, &[(0, 1)], &[1.02]);
        assert_eq!(k2[0], 0.0);
        assert_eq!(f2[0], 0.0);

        // K = 3 hub with one un-enriched edge (r_obs = 1.01) must yield k = 0 and direct_fraction = 0.0 on that edge.
        let (k3, f3) = solve_hub_network(
            &[0.0, 40_000.0, 80_000.0],
            1.2,
            &[(0, 1), (1, 2), (0, 2)],
            &[4.0, 1.01, 1.01],
        );
        assert!(k3[0] > 0.0 && f3[0] > 0.8);
        assert_eq!(k3[1], 0.0);
        assert_eq!(f3[1], 0.0);
        assert_eq!(k3[2], 0.0);
        assert_eq!(f3[2], 0.0);
    }

    #[test]
    fn two_hop_ego_subgraph_reaches_second_hop_neighbors() {
        // Chain 0 -- 1 -- 2 -- 3 -- 4: edge (0, 1) has 1-hop neighbor 2 and 2-hop neighbor 3.
        let adj = vec![
            vec![(1, 50.0)],
            vec![(0, 50.0), (2, 40.0)],
            vec![(1, 40.0), (3, 30.0)],
            vec![(2, 30.0), (4, 20.0)],
            vec![(3, 20.0)],
        ];
        let ego = build_ego_nodes(0, 1, &adj);
        assert_eq!(ego, vec![0, 1, 2, 3], "2-hop BFS must include 3 (2-hop) and not 4 (3-hop)");
    }

    #[test]
    fn post_fdr_cache_reannotation_splits_pruned_hub_cleanly() {
        let mut bin_to_node = HashMap::new();
        bin_to_node.insert(10, 0);
        bin_to_node.insert(50, 1);
        bin_to_node.insert(90, 2);
        let mut summit_stats = HashMap::new();
        summit_stats.insert((10, 50), (6.0, 12.0, 40.0));
        summit_stats.insert((50, 90), (6.0, 12.0, 40.0));
        let mut pair_stats = HashMap::new();
        pair_stats.insert((0, 1), (6.0, 12.0, 40.0));
        pair_stats.insert((1, 2), (6.0, 12.0, 40.0));
        pair_stats.insert((0, 2), (1.0, 0.0, 2.0));
        let cache = ChromHubCache {
            chrom: "chr1".into(),
            alpha_psf: 1.2,
            bin_to_node,
            node_pos_bp: vec![10_500.0, 50_500.0, 90_500.0],
            summit_stats,
            pair_stats,
        };
        let make_loop = |b1: u32, b2: u32| BiophysicalLoop {
            chrom: "chr1".into(),
            start1: (b1 as u64) * 1_000,
            end1: (b1 as u64 + 1) * 1_000,
            start2: (b2 as u64) * 1_000,
            end2: (b2 as u64 + 1) * 1_000,
            bin1: b1,
            bin2: b2,
            summit_obs: 40.0,
            summit_mu0: 5.0,
            support_obs: 100.0,
            support_mu_null: 20.0,
            rel_occupancy: 1.0,
            extrusion_pred: 0.5,
            extrusion_fraction: 0.5,
            affinity_occupancy: 0.5,
            lrt: 50.0,
            p_value: 1e-10,
            q_value: 1e-8,
            halo_deviance_frac: 0.5,
            component_tethers: 1,
            abs_loop_prob: 0.1,
            direct_fraction: 0.0,
            direct_spring_k: 0.0,
            hub_size: 0,
        };
        let mut loops = vec![make_loop(10, 50), make_loop(50, 90)];
        annotate_loops_from_cache(&cache, &mut loops);
        assert_eq!(loops[0].hub_size, 3);
        assert_eq!(loops[1].hub_size, 3);

        // Drop second loop (simulating global BH-FDR pruning) and re-annotate from cache.
        loops.pop();
        annotate_loops_from_cache(&cache, &mut loops);
        assert_eq!(loops[0].hub_size, 2);
        assert!(loops[0].direct_spring_k > 0.0);
        assert!((loops[0].direct_fraction - 1.0).abs() < 1e-9);
    }

    #[test]
    fn annotate_hub_network_uses_exact_summits_and_filters_sparse_uncalled_noise() {
        use crate::matrix::ChromBundle;
        use crate::model1d::{Model1DConfig, fit_model_1d};

        // 200 bins at 1 kb:
        // - Called loops `(20, 80)` (strongest LRT) and `(82, 140)` share node `{80, 82}` (within 2 kb).
        // - Uncalled pair `(20, 140)` has only a SINGLE random read (`obs = 1`, `exp ~ 0.15`), which
        //   MUST be rejected by the `obs >= 4 && z >= 3.0 && r_obs >= 1.5` uncalled-edge floor!
        // - Loop `(82, 140)` has its sharp signal at exact summit `(82, 140)` (NOT at node_bin `80`).
        let n = 200usize;
        let max_d = 150usize;
        let res = 1_000u64;
        let mut trips = Vec::new();
        for i in 0..n {
            for j in (i + 2)..=(i + max_d).min(n - 1) {
                let d = (j - i) as f64;
                let mut mu = 12.0 * d.powf(-1.1);
                if i.abs_diff(20) <= 1 && j.abs_diff(80) <= 1 {
                    mu += 25.0;
                }
                if i.abs_diff(82) <= 1 && j.abs_diff(140) <= 1 {
                    mu += 25.0;
                }
                if i == 20 && j == 140 {
                    mu = 1.0; // Single noisy read on uncalled distal pair!
                }
                if mu >= 0.5 {
                    trips.push((i as u32, j as u32, mu as f32));
                }
            }
        }
        let mat = BandMatrix::from_triplets("chrHub".into(), (n as u64) * res, res, n, max_d, &trips);
        let mask = BinMask::from_valid(vec![true; n], res);
        let bundle = ChromBundle {
            matrix: mat,
            mask,
            coarse_cis: None,
        };
        let mut model = fit_model_1d(&bundle, &Model1DConfig::default());
        model.v.fill(1.0);
        for (d, slot) in model.p0.iter_mut().enumerate().take(max_d + 1).skip(1) {
            *slot = 12.0 * (d as f64).powf(-1.1);
        }
        model.dp1.fill(0.0);
        model.kappa1 = 0.0;

        let make_l = |b1: u32, b2: u32, lrt: f64| BiophysicalLoop {
            chrom: "chrHub".into(),
            start1: (b1 as u64) * res,
            end1: (b1 as u64 + 1) * res,
            start2: (b2 as u64) * res,
            end2: (b2 as u64 + 1) * res,
            bin1: b1,
            bin2: b2,
            summit_obs: 25.0,
            summit_mu0: 1.0,
            support_obs: 100.0,
            support_mu_null: 10.0,
            rel_occupancy: 1.0,
            extrusion_pred: 0.0,
            extrusion_fraction: 0.0,
            affinity_occupancy: 1.0,
            lrt,
            p_value: 1e-10,
            q_value: 1e-8,
            halo_deviance_frac: 0.5,
            component_tethers: 1,
            abs_loop_prob: 0.1,
            direct_fraction: 0.0,
            direct_spring_k: 0.0,
            hub_size: 0,
        };
        let mut loops = vec![make_l(20, 80, 100.0), make_l(82, 140, 80.0)];
        let cache = annotate_hub_network(&bundle.matrix, &bundle.mask, &model, &mut loops);

        assert_eq!(loops[0].hub_size, 3);
        assert_eq!(loops[1].hub_size, 3);
        // Exact summit query on `(82, 140)` recovers strong positive spring even though node_bin is `80`!
        assert!(
            loops[1].direct_spring_k > 0.5 && loops[1].direct_fraction > 0.9,
            "exact summit query on (82, 140) failed: k={:.4}, df={:.4}",
            loops[1].direct_spring_k,
            loops[1].direct_fraction
        );
        // Uncalled distal pair `(0, 2)` had `obs ~ 1 < 4` so it must NOT steal direct_fraction from `(20, 80)`!
        assert!(
            loops[0].direct_spring_k > 0.5 && loops[0].direct_fraction > 0.9,
            "sparse 1-read uncalled pair polluted (20, 80): k={:.4}, df={:.4}",
            loops[0].direct_spring_k,
            loops[0].direct_fraction
        );
        assert!(cache.summit_stats.contains_key(&(82, 140)));
    }
}
