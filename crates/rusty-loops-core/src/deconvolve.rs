//! 2D biophysical loop & microcompartment deconvolution:
//! 1. Post-1D-barrier SV / rearrangement quadrant quarantine (non-TAD step geometries only)
//! 2. Slab-parallel Rouse-bridge matched-filter scan (`Z_PSF`) + `M_eff` hypothesis count (fixed 2 kb grid, decoupled from `lp_bp`)
//! 3. Independent connected PSF-overlap components solved in parallel via forward-backward
//!    active-set NB Orthogonal Matching Pursuit (OMP) + `+-1`-bin discrete coordinate snapping
//! 4. Calibrated leave-one-tether-out conditional LRT (`half_chi2` when `sum mu0 >= 15`,
//!    deterministic Lugannani–Rice NB saddlepoint when `sum mu0 < 15`, Šidák-adjusted on both) + `M_eff` BH-FDR
//! 5. Exact deviance-split polymer halo-consistency 1-bin spike filter
//! 6. Heuristic summit-disjoint extrusion-context score (`extrusion_fraction` / `pi_ext`) vs `affinity_occupancy` (`f_aff`)

use std::collections::{HashMap, HashSet};

use rayon::prelude::*;
use tracing::debug;

use crate::dd::Dd;
use crate::hub_network::ChromHubCache;
use crate::matrix::{BandMatrix, BinMask};
use crate::model1d::{DiamondInsulation, Model1D, compute_diamond_insulation, nb_loglik_kernel};
use crate::psf::{
    PolymerPsfConfig, PsfEntry, benjamini_hochberg_meff, build_psf_support, half_chi2_sf,
    nb_weighted_sum_saddlepoint_sf, norm_sf, psf_taper_radius_bins, sidak_adjust,
};

#[inline]
fn multiscale_lp_bounds(lp_bp: f64) -> (f64, f64) {
    let lo = (lp_bp * 0.35).max(100.0).min(lp_bp);
    let hi = (lp_bp * 2.2).min(10_000.0).max(lp_bp);
    (lo, hi)
}

/// Configuration for 2D biophysical deconvolution and hypothesis testing.
#[derive(Debug, Clone)]
pub struct DeconvolveConfig {
    pub psf: PolymerPsfConfig,
    /// Minimum interaction distance in bp (default: `max(ceil(4 kb / res), ignore_diags + 1)` bins).
    pub min_dist_bp: Option<u64>,
    /// Maximum interaction distance in bp (`None` = use `matrix.max_dist_bins * resolution`).
    pub max_dist_bp: Option<u64>,
    /// Initial matched-filter z-score threshold for candidate proposal (`3.5`).
    pub z_init: f64,
    /// Target Benjamini–Hochberg FDR (`0.05` default, `0.1` for relaxed discovery).
    pub fdr: f64,
    /// Minimum fold enrichment at the summit `(a, b)` over `mu_bg_stripe` (`1.5`).
    pub min_summit_fold: f64,
    /// Maximum active tethers allowed per single connected PSF-overlap component (`256`).
    pub max_tethers_per_component: usize,
    /// Enable post-1D-barrier SV breakpoint quarantine (`true`).
    pub quarantine_sv: bool,
    /// Enable deviance-split polymer halo-consistency 1-bin spike filter (`true`).
    pub filter_spikes: bool,
    /// Enable adaptive 3-scale Rouse-bridge PSF selection (`{0.35x, 1.0x, 2.2x} * lp_bp`) during OMP refinement (`false`).
    pub multiscale_psf: bool,
    /// Enable hybrid post-OMP 2D local pedestal (7-of-8 trimmed Donut + residual Lower-Left quadrant, `true`).
    pub hybrid_pedestal: bool,
    /// AbLE absolute looping probability calibration factor (`0.25` default for fixed `R_able = 5 kb` circle).
    pub able_k: f64,
}

impl Default for DeconvolveConfig {
    fn default() -> Self {
        Self {
            psf: PolymerPsfConfig::default(),
            min_dist_bp: None,
            max_dist_bp: None,
            z_init: 3.5,
            fdr: 0.05,
            min_summit_fold: 1.5,
            max_tethers_per_component: 256,
            quarantine_sv: true,
            filter_spikes: true,
            multiscale_psf: false,
            hybrid_pedestal: true,
            able_k: 0.25,
        }
    }
}

/// A quarantined off-diagonal structural variant / rearrangement step block.
#[derive(Debug, Clone)]
pub struct SvCandidate {
    pub chrom: String,
    pub start1: u64,
    pub end1: u64,
    pub start2: u64,
    pub end2: u64,
    pub observed: f64,
    pub expected: f64,
    pub fold: f64,
    pub reason: &'static str,
}

/// A deconvolved focal chromatin loop / microcompartment tether call.
#[derive(Debug, Clone)]
pub struct BiophysicalLoop {
    pub chrom: String,
    pub start1: u64,
    pub end1: u64,
    pub start2: u64,
    pub end2: u64,
    pub bin1: u32,
    pub bin2: u32,
    /// Raw observed count at the summit pixel `(bin1, bin2)`.
    pub summit_obs: f64,
    /// Null (background + directional stripe) expected count at summit.
    pub summit_mu0: f64,
    /// Total observed raw counts summed across the polymer PSF support.
    pub support_obs: f64,
    /// Total null (background + stripe + neighboring tethers) expected counts across PSF support.
    pub support_mu_null: f64,
    /// Fitted depth-invariant relative contact occupancy index `f_ab >= 0` (anchored at `s_ref = 5 kb`).
    pub rel_occupancy: f64,
    /// Summit-disjoint extrusion-attributed occupancy `pi_ext * rel_occupancy`.
    pub extrusion_pred: f64,
    /// Summit-disjoint extrusion-context score `pi_ext` in `[0, 1]` (combining convergent barriers,
    /// directional stripes, local TAD-corner insulation step, and inward-vs-outward arm asymmetry).
    pub extrusion_fraction: f64,
    /// Affinity / extrusion-independent excess occupancy `(1 - pi_ext) * rel_occupancy`.
    pub affinity_occupancy: f64,
    /// Conditional leave-one-tether-out likelihood-ratio deviance `Lambda_ab`.
    pub lrt: f64,
    /// Calibrated conditional p-value (`half_chi2` or Lugannani–Rice NB saddlepoint, Šidák-adjusted on both).
    pub p_value: f64,
    /// `M_eff` Benjamini–Hochberg q-value (fixed 2 kb grid up to 2 kb resolution, pixel-level above 2 kb).
    pub q_value: f64,
    /// Fraction of `Lambda_ab` supported by the flanking polymer halo (`Delta_ell_halo / Lambda_ab`).
    pub halo_deviance_frac: f64,
    /// Number of co-deconvolved tethers in this local overlap component.
    pub component_tethers: usize,
    /// AbLE-calibrated absolute single-cell looping probability in `[0, 1]`.
    pub abs_loop_prob: f64,
    /// Per-hub fBm Gaussian network leave-one-spring-out direct coupling fraction in `[0, 1]`.
    pub direct_fraction: f64,
    /// Per-hub HIPPS-DIMES fitted direct physical tether spring constant `k_uv >= 0`.
    pub direct_spring_k: f64,
    /// Number of anchor nodes `K` in this loop's connected polymer network hub.
    pub hub_size: usize,
}

/// Complete deconvolution output for one chromosome.
#[derive(Debug, Clone)]
pub struct DeconvolveOutput {
    pub loops: Vec<BiophysicalLoop>,
    pub sv_candidates: Vec<SvCandidate>,
    pub m_eff: usize,
    pub n_candidates: usize,
    pub n_spikes_rejected: usize,
    /// Lightweight pre-measured hub patch cache for exact post-global-BH-FDR re-annotation.
    pub hub_cache: Option<ChromHubCache>,
}

#[derive(Debug, Clone, Copy)]
struct SeedCandidate {
    a: usize,
    b: usize,
    z_psf: f64,
    r_bins: usize,
}

/// Post-1D-barrier coarse `50 kb` SV block mask.
struct SvMask {
    block_bins: usize,
    flagged: HashSet<(usize, usize)>,
}

impl SvMask {
    fn empty() -> Self {
        Self {
            block_bins: 1,
            flagged: HashSet::new(),
        }
    }

    #[inline]
    fn is_flagged(&self, i: usize, j: usize) -> bool {
        if self.flagged.is_empty() {
            return false;
        }
        self.flagged
            .contains(&(i / self.block_bins, j / self.block_bins))
    }
}

/// Distance-stratified Genomic-Control spatial-correlation variance inflation profile `tau(s_bp) >= 1.0`.
/// Because latent spatial correlation `tau(mu) = 1 + K_corr * phi*mu / (1 + phi*mu)` is naturally
/// larger at short high-depth distances (`< 50 kb`) and approaches `1.0` at distal distances,
/// interpolating smoothly across 4 physical distance strata prevents short-range inflation from
/// over-penalizing `150–500 kb` loops while keeping `< 50 kb` false positives strictly controlled.
#[derive(Debug, Clone, Copy)]
struct TauProfile {
    global: f64,
    strata: [f64; 4],
}

impl TauProfile {
    const LOG_KNOTS: [f64; 4] = [
        10.126_631_103_850_338, // ln(25_000 bp)
        11.407_564_949_312_402, // ln(90_000 bp)
        12.429_216_196_844_383, // ln(250_000 bp)
        13.384_727_641_871_82,  // ln(650_000 bp)
    ];

    #[inline]
    fn uniform(v: f64) -> Self {
        let c = v.max(1.0);
        Self {
            global: c,
            strata: [c; 4],
        }
    }

    #[inline]
    fn at_bp(self, s_bp: f64) -> f64 {
        let ls = s_bp.max(1.0).ln();
        if ls <= Self::LOG_KNOTS[0] {
            return self.strata[0];
        }
        if ls >= Self::LOG_KNOTS[3] {
            return self.strata[3];
        }
        for k in 0..3 {
            if ls <= Self::LOG_KNOTS[k + 1] {
                let t = (ls - Self::LOG_KNOTS[k]) / (Self::LOG_KNOTS[k + 1] - Self::LOG_KNOTS[k]);
                return (self.strata[k] * (1.0 - t) + self.strata[k + 1] * t).max(1.0);
            }
        }
        self.strata[3]
    }
}

/// Run the complete 2D biophysical deconvolution pipeline on a chromosome given its fitted `Model1D`.
pub fn deconvolve_chrom(
    mat: &BandMatrix,
    mask: &BinMask,
    model: &Model1D,
    cfg: &DeconvolveConfig,
) -> DeconvolveOutput {
    deconvolve_chrom_with_insulation(mat, mask, model, cfg, None)
}

/// Run the 2D biophysical deconvolution pipeline reusing a precomputed `DiamondInsulation` profile
/// when available (so `caller.rs` computes the sliding diamond only once per chromosome).
pub fn deconvolve_chrom_with_insulation(
    mat: &BandMatrix,
    mask: &BinMask,
    model: &Model1D,
    cfg: &DeconvolveConfig,
    ins_pre: Option<&DiamondInsulation>,
) -> DeconvolveOutput {
    let n = mat.n_bins;
    let res = mat.resolution;
    let max_d = cfg
        .max_dist_bp
        .map(|bp| (bp / res.max(1)) as usize)
        .unwrap_or(model.max_dist_bins)
        .min(model.max_dist_bins);
    let min_d = cfg
        .min_dist_bp
        .map(|bp| ((bp / res.max(1)) as usize).max(model.ignore_diags + 1))
        .unwrap_or_else(|| {
            let four_kb = 4_000u64.div_ceil(res.max(1)) as usize;
            four_kb.max(model.ignore_diags + 1)
        })
        .min(max_d);

    if n < 8 || mat.nnz() == 0 || min_d >= max_d {
        return DeconvolveOutput {
            loops: Vec::new(),
            sv_candidates: Vec::new(),
            m_eff: 0,
            n_candidates: 0,
            n_spikes_rejected: 0,
            hub_cache: None,
        };
    }

    // 1. Post-1D-barrier SV / rearrangement quadrant quarantine.
    let (sv_mask, sv_candidates) = if cfg.quarantine_sv {
        detect_sv_blocks(mat, mask, model, max_d)
    } else {
        (SvMask::empty(), Vec::new())
    };

    // 2. Empirical Genomic-Control spatial-correlation variance calibration (`tau_spatial >= 1.0`).
    // Directly measures `Var_null(Z_PSF)` on ~2,000 deterministic background PSF windows so spatially
    // correlated 3D polymer / Micro-C pixels never inflate LRTs or break nominal BH-FDR control!
    // When `multiscale_psf` is enabled, calibrate each physical stiffness scale `[0.35x, 1.0x, 2.2x]`
    // separately so broader `2.2x` kernels never get anti-conservative p-values from `1.0x` `tau`.
    let tau_spatial = estimate_psf_spatial_inflation(mat, mask, model, &sv_mask, min_d, max_d, cfg);
    let tau_scales = if cfg.multiscale_psf {
        let (lp_lo, lp_hi) = multiscale_lp_bounds(cfg.psf.lp_bp);
        let mut cfg_lo = cfg.clone();
        cfg_lo.psf.lp_bp = lp_lo;
        let mut cfg_hi = cfg.clone();
        cfg_hi.psf.lp_bp = lp_hi;
        [
            estimate_psf_spatial_inflation(mat, mask, model, &sv_mask, min_d, max_d, &cfg_lo),
            tau_spatial,
            estimate_psf_spatial_inflation(mat, mask, model, &sv_mask, min_d, max_d, &cfg_hi),
        ]
    } else {
        [tau_spatial, tau_spatial, tau_spatial]
    };

    // 3. Slab-parallel Rouse-bridge matched-filter scan (`Z_PSF`) + `M_eff` hypothesis count.
    //    Decouple `M_eff` cell size (fixed 2 kb physical grid, pixel-level above 2 kb) from the
    //    user-tunable PSF width `--lp-bp` so changing `lp_bp` never alters BH multiplicity.
    const M_EFF_CELL_BP: f64 = 2_000.0;
    let d_min_cell = ((M_EFF_CELL_BP / (res.max(1) as f64)).round() as usize).max(1);
    let omp_sep = ((2.0 * cfg.psf.lp_bp) / (res.max(1) as f64)).round().max(2.0) as usize;
    let (seeds, m_eff) = scan_psf_candidates(
        mat,
        mask,
        model,
        &sv_mask,
        min_d,
        max_d,
        d_min_cell,
        omp_sep,
        tau_spatial,
        cfg,
    );
    let n_candidates = seeds.len();
    if seeds.is_empty() {
        return DeconvolveOutput {
            loops: Vec::new(),
            sv_candidates,
            m_eff,
            n_candidates: 0,
            n_spikes_rejected: 0,
            hub_cache: None,
        };
    }

    // 4. Partition candidates into independent connected PSF-overlap components (deterministic union-find).
    let components = build_overlap_components(&seeds);
    debug!(
        chrom = %mat.chrom,
        m_eff,
        tau_spatial = tau_spatial.global,
        tau_s0 = tau_spatial.strata[0],
        tau_s1 = tau_spatial.strata[1],
        tau_s2 = tau_spatial.strata[2],
        tau_s3 = tau_spatial.strata[3],
        n_seeds = n_candidates,
        n_components = components.len(),
        n_sv = sv_candidates.len(),
        "Built independent PSF-overlap components for parallel OMP"
    );

    // 5. Solve each connected component independently in parallel via active-set NB OMP +
    //    `+-1`-bin coordinate snapping + profile leave-one-tether-out LRT + spike excision.
    let per_comp: Vec<CompOmpOutput> = components
        .into_par_iter()
        .map(|comp_indices| {
            let comp_seeds: Vec<SeedCandidate> = comp_indices.iter().map(|&idx| seeds[idx]).collect();
            solve_component_omp(
                mat,
                mask,
                model,
                &sv_mask,
                &comp_seeds,
                min_d,
                max_d,
                omp_sep,
                tau_scales,
                cfg,
            )
        })
        .collect();

    let mut raw_calls = Vec::new();
    let mut n_spikes_rejected = 0usize;
    let mut spike_clamps: HashMap<(u32, u32), f64> = HashMap::new();
    for (calls, spikes, clamps) in per_comp {
        raw_calls.extend(calls);
        n_spikes_rejected += spikes;
        for (si, sj, val) in clamps {
            spike_clamps.insert((si, sj), val);
        }
    }

    if raw_calls.is_empty() {
        return DeconvolveOutput {
            loops: Vec::new(),
            sv_candidates,
            m_eff,
            n_candidates,
            n_spikes_rejected,
            hub_cache: None,
        };
    }

    // Deterministic genomic sort before BH-FDR.
    raw_calls.sort_unstable_by_key(|c| (c.bin1, c.bin2));

    // 5. Resolution-invariant `M_eff` Benjamini–Hochberg FDR.
    let p_vals: Vec<f64> = raw_calls.iter().map(|c| c.p_value).collect();
    let q_vals = benjamini_hochberg_meff(&p_vals, m_eff);

    // 6. Compute summit-disjoint extrusion-context scores `pi_ext` AND fixed physical-radius
    //    AbLE excess `I_able` (`R_able = 5 kb`) in parallel across surviving `q <= fdr` loops.
    //    Computing `I_able` on surviving loops guarantees rejected/uncalled OMP shoulder ghosts
    //    never steal excess mass from real loops while still preventing double-counting in dense hubs.
    let surviving: Vec<(RawLoopCall, f64)> = raw_calls
        .into_iter()
        .zip(q_vals)
        .filter(|&(_, q)| q <= cfg.fdr)
        .collect();

    const R_ABLE_BP: f64 = 5_000.0;
    let res_f = res.max(1) as f64;
    let r_able_bins = (R_ABLE_BP / res_f).floor() as usize;
    let r_able_sq = R_ABLE_BP * R_ABLE_BP;
    let max_psf_r = cfg.psf.max_r_bins;
    // Cover both AbLE (`r_able_bins`) and near-field `pi_ext` (`r_nf <= 8`) neighbor subtractions.
    let reach_bins = r_able_bins.max(8) + max_psf_r;

    // Identify surviving loops that overlap at least one other surviving loop's `R_able = 5 kb` circle
    // and precompute their PSF supports once (90%+ of loops are isolated -> zero extra PSF work!).
    let has_overlap_nb: Vec<bool> = (0..surviving.len())
        .into_par_iter()
        .map(|idx| {
            let a = surviving[idx].0.bin1 as usize;
            let b = surviving[idx].0.bin2 as usize;
            let lo_bin = a.saturating_sub(reach_bins) as u32;
            let hi_bin = (a + reach_bins) as u32;
            let start = surviving.partition_point(|(c, _)| c.bin1 < lo_bin);
            for (k, (other, _)) in surviving.iter().enumerate().skip(start) {
                if other.bin1 > hi_bin {
                    break;
                }
                if k != idx
                    && (other.bin1 as usize).abs_diff(a) <= reach_bins
                    && (other.bin2 as usize).abs_diff(b) <= reach_bins
                {
                    return true;
                }
            }
            false
        })
        .collect();

    let surv_supps: Vec<Option<HashMap<(u32, u32), f64>>> = surviving
        .par_iter()
        .enumerate()
        .map(|(idx, (call, _))| {
            if !has_overlap_nb[idx] || call.pre_pedestal_f <= 0.0 {
                return None;
            }
            let mut psf_t = cfg.psf;
            psf_t.lp_bp = call.lp_bp;
            let supp = build_psf_support(call.bin1 as usize, call.bin2 as usize, model, &psf_t);
            let mut mp = HashMap::with_capacity(supp.len());
            for e in supp {
                mp.insert((e.i, e.j), call.pre_pedestal_f * e.unit_mu);
            }
            Some(mp)
        })
        .collect();

    // Compute tether-subtracted, strictly-negative two-sided EB-shrunk diagonal insulation valley
    // depth `valley_eb[k]` for every edge `k`, so `pi_ext` detects moderate CTCF TAD walls below
    // Model1D's L1 `tau` threshold without any positive-dome sign leak from bright `< 50 kb` E-P loops!
    let n_edges = mat.n_bins.saturating_sub(1);
    let ins_valid = ins_pre.filter(|ins| {
        ins.w_bins >= 1
            && ins.obs_d.len() == n_edges
            && ins.exp_d.len() == n_edges
            && ins.area_d.len() == n_edges
    });
    let ins_owned = if !surviving.is_empty() && ins_valid.is_none() {
        compute_diamond_insulation(mat, mask, model)
    } else {
        None
    };
    let ins_ref = ins_valid.or(ins_owned.as_ref());
    let valley_eb: Option<Vec<f64>> = if surviving.is_empty() {
        None
    } else {
        ins_ref.map(|ins| {
            let mut tether_diff = vec![Dd::ZERO; mat.n_bins + 1];
            for (idx, (call, _)) in surviving.iter().enumerate() {
                if call.pre_pedestal_f <= 0.0 {
                    continue;
                }
                let add_pix = |ei: usize, ej: usize, tmu: f64, td: &mut [Dd]| {
                    if ej <= ei || !mask.valid[ei] || !mask.valid[ej] {
                        return;
                    }
                    let d = ej - ei;
                    if d < ins.ignore_d || d > ins.max_span {
                        return;
                    }
                    let k_lo = ei.max(ej.saturating_sub(ins.w_bins));
                    let k_hi = (ej - 1).min(ei + ins.w_bins - 1);
                    if k_lo <= k_hi {
                        td[k_lo] = td[k_lo].add_f64(tmu);
                        td[k_hi + 1] = td[k_hi + 1].sub_f64(tmu);
                    }
                };
                if let Some(ref mp) = surv_supps[idx] {
                    // Deterministic pixel order via sorted keys so `-t 1 == -t 8` bit-determinism holds!
                    let mut keys: Vec<(u32, u32)> = mp.keys().copied().collect();
                    keys.sort_unstable();
                    for (ei, ej) in keys {
                        if let Some(&tmu) = mp.get(&(ei, ej)) {
                            add_pix(ei as usize, ej as usize, tmu, &mut tether_diff);
                        }
                    }
                } else {
                    let mut psf_t = cfg.psf;
                    psf_t.lp_bp = call.lp_bp;
                    let supp = build_psf_support(call.bin1 as usize, call.bin2 as usize, model, &psf_t);
                    for e in supp {
                        add_pix(
                            e.i as usize,
                            e.j as usize,
                            call.pre_pedestal_f * e.unit_mu,
                            &mut tether_diff,
                        );
                    }
                }
            }
            let mut obs_res = vec![0.0f64; n_edges];
            let mut run_t = Dd::ZERO;
            for k in 0..n_edges {
                run_t = run_t.add_dd(tether_diff[k]);
                obs_res[k] = (ins.obs_d[k] - run_t.to_f64()).max(0.0);
            }
            compute_valley_eb_from_obs(ins, &obs_res)
        })
    };

    let mut loops: Vec<BiophysicalLoop> = (0..surviving.len())
        .into_par_iter()
        .map(|idx| {
            let (ref call, q) = surviving[idx];
            let a = call.bin1 as usize;
            let b = call.bin2 as usize;

            // Collect overlapping surviving neighbor indices (if any) for pre-pedestal hub subtraction
            // (shared by near-field `pi_ext` asymmetry and fixed-radius AbLE integration).
            let mut nb_ids: Vec<usize> = Vec::new();
            if has_overlap_nb[idx] {
                let lo_bin = a.saturating_sub(reach_bins) as u32;
                let hi_bin = (a + reach_bins) as u32;
                let start = surviving.partition_point(|(c, _)| c.bin1 < lo_bin);
                for (k, (other, _)) in surviving.iter().enumerate().skip(start) {
                    if other.bin1 > hi_bin {
                        break;
                    }
                    if k != idx
                        && surv_supps[k].is_some()
                        && (other.bin1 as usize).abs_diff(a) <= reach_bins
                        && (other.bin2 as usize).abs_diff(b) <= reach_bins
                    {
                        nb_ids.push(k);
                    }
                }
            }

            let pi_ext = compute_extrusion_fraction(
                mat,
                mask,
                model,
                a,
                b,
                max_d,
                &cfg.psf,
                Some((&surv_supps, &nb_ids)),
                valley_eb.as_deref(),
            );
            let f_ext = pi_ext * call.rel_occupancy;
            let f_aff = ((1.0 - pi_ext) * call.rel_occupancy).max(0.0);

            let mut i_able_signed = 0.0f64;
            let able_i_lo = a.saturating_sub(r_able_bins);
            let able_i_hi = (a + r_able_bins).min(mat.n_bins - 1);
            let able_j_lo = b.saturating_sub(r_able_bins);
            let able_j_hi = (b + r_able_bins).min(mat.n_bins - 1);
            for ri in able_i_lo..=able_i_hi {
                if !mask.valid[ri] {
                    continue;
                }
                let vi = model.v[ri];
                if vi <= 0.0 {
                    continue;
                }
                let di_bp = ((ri as isize - a as isize) as f64) * res_f;
                let di_sq = di_bp * di_bp;
                let (cols, cnts) = mat.row_slice(ri);
                let mut p = cols.partition_point(|&c| (c as usize) < able_j_lo);
                for rj in able_j_lo..=able_j_hi {
                    while p < cols.len() && (cols[p] as usize) < rj {
                        p += 1;
                    }
                    let raw_y = if p < cols.len() && (cols[p] as usize) == rj {
                        cnts[p] as f64
                    } else {
                        0.0
                    };
                    if rj <= ri {
                        continue;
                    }
                    let d = rj - ri;
                    if d < model.ignore_diags || d > max_d || !mask.valid[rj] {
                        continue;
                    }
                    let vj = model.v[rj];
                    if vj <= 0.0 || sv_mask.is_flagged(ri, rj) {
                        continue;
                    }
                    let is_summit = ri == a && rj == b;
                    if !is_summit && (vi < 0.20 || vj < 0.20) {
                        continue;
                    }
                    let dj_bp = ((rj as isize - b as isize) as f64) * res_f;
                    let dist_sq = di_sq + dj_bp * dj_bp;
                    if dist_sq > r_able_sq + 1e-6 && !is_summit {
                        continue;
                    }
                    // Boundary pixels centered exactly on `dist == R_able` (e.g. `±1` cardinal bins at `5 kb`)
                    // straddle the `5 kb` circle boundary 50/50 -> weight by `0.5` (`75 kb²` vs `78.5 kb²` exact disk).
                    let pix_w = if !is_summit && dist_sq >= r_able_sq - 1e-3 {
                        0.5
                    } else {
                        1.0
                    };
                    let key = (ri as u32, rj as u32);
                    let y_val = spike_clamps.get(&key).copied().unwrap_or(raw_y);
                    let mut other_mu = 0.0f64;
                    for &nk in &nb_ids {
                        if let Some(ref mp) = surv_supps[nk]
                            && let Some(&mu_k) = mp.get(&key)
                        {
                            other_mu += mu_k;
                        }
                    }
                    let mu_bg = model.mu_bg_stripe(ri, rj);
                    let vv_safe = if is_summit { (vi * vj).max(0.05) } else { vi * vj };
                    i_able_signed += pix_w * (y_val - mu_bg - other_mu) / vv_safe;
                }
            }
            let integrated_excess = i_able_signed.max(0.0);

            let s1 = (call.bin1 as u64) * res;
            let e1 = (s1 + res).min(mat.chrom_len_bp);
            let s2 = (call.bin2 as u64) * res;
            let e2 = (s2 + res).min(mat.chrom_len_bp);

            let abs_loop_prob = if model.z_1kb > 1e-12 {
                (cfg.able_k * integrated_excess / model.z_1kb).clamp(0.0, 1.0)
            } else {
                0.0
            };

            BiophysicalLoop {
                chrom: mat.chrom.clone(),
                start1: s1,
                end1: e1,
                start2: s2,
                end2: e2,
                bin1: call.bin1,
                bin2: call.bin2,
                summit_obs: call.summit_obs,
                summit_mu0: call.summit_mu0,
                support_obs: call.support_obs,
                support_mu_null: call.support_mu_null,
                rel_occupancy: call.rel_occupancy,
                extrusion_pred: f_ext,
                extrusion_fraction: pi_ext,
                affinity_occupancy: f_aff,
                lrt: call.lrt,
                p_value: call.p_value,
                q_value: q,
                halo_deviance_frac: call.halo_deviance_frac,
                component_tethers: call.component_tethers,
                abs_loop_prob,
                direct_fraction: 1.0,
                direct_spring_k: 0.0,
                hub_size: 2,
            }
        })
        .collect();

    // 7. Per-hub fBm Gaussian polymer network inversion (separates direct tethers from
    //    transitive polymer-mediated bystander triangles before `BandMatrix` is dropped).
    let hub_cache = if loops.is_empty() {
        None
    } else {
        Some(crate::hub_network::annotate_hub_network(mat, mask, model, &mut loops))
    };

    DeconvolveOutput {
        loops,
        sv_candidates,
        m_eff,
        n_candidates,
        n_spikes_rejected,
        hub_cache,
    }
}

/// Detect post-1D-barrier off-diagonal SV / rearrangement step blocks (`50 kb` coarse grid).
/// Requires macroscopic multi-block continuity (`>= 3` contiguous `50 kb` anomalous blocks or a
/// `>= 2`-block detached upper-right step) so isolated strong CTCF loops and normal lower-left
/// TAD corners are NEVER falsely quarantined!
fn detect_sv_blocks(
    mat: &BandMatrix,
    mask: &BinMask,
    model: &Model1D,
    max_d: usize,
) -> (SvMask, Vec<SvCandidate>) {
    let res = mat.resolution;
    let block_bp = 50_000u64;
    let block_bins = (block_bp / res.max(1)).max(1) as usize;
    let n_blocks = mat.n_bins.div_ceil(block_bins);
    let max_b_dist = max_d.div_ceil(block_bins);
    if n_blocks < 6 || max_b_dist < 3 {
        return (SvMask::empty(), Vec::new());
    }

    // Deterministic per-coarse-row block aggregation (100% bit-identical across thread counts).
    let row_blocks: Vec<Vec<(usize, f64)>> = (0..n_blocks)
        .into_par_iter()
        .map(|bi| {
            let r_lo = bi * block_bins;
            let r_hi = ((bi + 1) * block_bins).min(mat.n_bins);
            let mut local: HashMap<usize, f64> = HashMap::new();
            for i in r_lo..r_hi {
                if !mask.valid[i] || model.v[i] <= 0.0 {
                    continue;
                }
                let (cols, cnts) = mat.row_slice(i);
                for (&ju, &c) in cols.iter().zip(cnts.iter()) {
                    let j = ju as usize;
                    if j - i > max_d || !mask.valid[j] || model.v[j] <= 0.0 {
                        continue;
                    }
                    let bj = j / block_bins;
                    if bj >= bi + 2 {
                        *local.entry(bj).or_insert(0.0) += c as f64;
                    }
                }
            }
            let mut entries: Vec<(usize, f64)> = local.into_iter().collect();
            entries.sort_unstable_by_key(|&(bj, _)| bj);
            entries
        })
        .collect();

    let mut block_obs: HashMap<(usize, usize), f64> = HashMap::new();
    for (bi, entries) in row_blocks.into_iter().enumerate() {
        for (bj, v) in entries {
            block_obs.insert((bi, bj), v);
        }
    }

    let block_expected = |bi: usize, bj: usize| -> f64 {
        let i0 = bi * block_bins;
        let i1 = ((bi + 1) * block_bins).min(mat.n_bins);
        let j0 = bj * block_bins;
        let j1 = ((bj + 1) * block_bins).min(mat.n_bins);
        let step = (block_bins / 8).max(1);
        let n_i_samp = (i1 - i0).div_ceil(step).max(1);
        let n_j_samp = (j1 - j0).div_ceil(step).max(1);
        // Exact area scaling using true sampled grid density (eliminates +16.6%..36x bias on partial blocks).
        let area_scale = (((i1 - i0) * (j1 - j0)) as f64) / ((n_i_samp * n_j_samp) as f64);
        let mut s = 0.0;
        let mut i = i0;
        while i < i1 {
            let mut j = j0;
            while j < j1 {
                if j > i && j - i <= max_d {
                    s += model.mu_bg_stripe(i, j);
                }
                j += step;
            }
            i += step;
        }
        s * area_scale
    };

    let mut fold_map: HashMap<(usize, usize), (f64, f64, f64)> = HashMap::new();
    for (&(bi, bj), &obs) in &block_obs {
        if obs < 250.0 {
            continue;
        }
        let exp = block_expected(bi, bj).max(1.0);
        let fold = obs / exp;
        if fold >= 6.0 {
            fold_map.insert((bi, bj), (obs, exp, fold));
        }
    }

    let mut flagged = HashSet::new();
    let mut svs = Vec::new();
    let mut keys: Vec<(usize, usize)> = fold_map.keys().copied().collect();
    keys.sort_unstable();

    for (bi, bj) in keys {
        let (obs, exp, fold) = fold_map[&(bi, bj)];
        // Require macroscopic contiguous rearrangement area (`>= 3` hot `50 kb` neighbors, `>= 200 kb` block!)
        // so normal diploid super-domains and strong CTCF loops are never falsely quarantined.
        let mut n_hot_neighbors = 0usize;
        for di in bi.saturating_sub(1)..=(bi + 1) {
            for dj in bj.saturating_sub(1)..=(bj + 1) {
                if (di != bi || dj != bj) && fold_map.contains_key(&(di, dj)) {
                    n_hot_neighbors += 1;
                }
            }
        }
        let ur_fold = if bi > 0 {
            fold_map.get(&(bi - 1, bj + 1)).map_or(1.0, |x| x.2)
        } else {
            1.0
        };
        // Compute true lower-left fold directly from `block_obs` / `block_expected` (never defaulting <6x TADs to 1.0!).
        let ll_fold = if bj > bi + 2 {
            if let Some(&x) = fold_map.get(&(bi + 1, bj - 1)) {
                x.2
            } else {
                let ll_obs = block_obs.get(&(bi + 1, bj - 1)).copied().unwrap_or(0.0);
                let ll_exp = block_expected(bi + 1, bj - 1).max(1.0);
                ll_obs / ll_exp
            }
        } else {
            1.0
        };

        let reason = if fold >= 15.0 && obs >= 400.0 && n_hot_neighbors >= 3 {
            Some("sustained_block_jump")
        } else if fold >= 6.0 && obs >= 300.0 && ll_fold < 1.5 && ur_fold >= 6.0 && n_hot_neighbors >= 3 {
            Some("non_tad_quadrant_step")
        } else {
            None
        };

        if let Some(r) = reason {
            flagged.insert((bi, bj));
            let s1 = ((bi * block_bins) as u64) * res;
            let e1 = (((bi + 1) * block_bins) as u64 * res).min(mat.chrom_len_bp);
            let s2 = ((bj * block_bins) as u64) * res;
            let e2 = (((bj + 1) * block_bins) as u64 * res).min(mat.chrom_len_bp);
            svs.push(SvCandidate {
                chrom: mat.chrom.clone(),
                start1: s1,
                end1: e1,
                start2: s2,
                end2: e2,
                observed: obs,
                expected: exp,
                fold,
                reason: r,
            });
        }
    }

    (
        SvMask {
            block_bins,
            flagged,
        },
        svs,
    )
}

/// Deterministic, **TAD- and compartment-immune** Genomic-Control estimator of PSF-level
/// spatial-correlation variance inflation `tau_spatial = Var_null(Z_contrast) >= 1.0`.
///
/// For ~2,400 background `(i, j)` windows across `[min_d ..= max_d]`, computes the exact
/// two-sample contrast between the PSF-weighted sum `S_in` and its disjoint outer ring `S_ring`
/// (`r_max + 2 < L1 <= r_max + 5`). Any flat local TAD/compartment multiplier `alpha` cancels identically
/// (`E[S_in - (mu_in / mu_ring) * S_ring] = 0`), while true 3D spatial correlation across neighboring
/// pixels inflates `Var(Z_contrast) = tau_spatial` cleanly!
fn estimate_psf_spatial_inflation(
    mat: &BandMatrix,
    mask: &BinMask,
    model: &Model1D,
    sv_mask: &SvMask,
    min_d: usize,
    max_d: usize,
    cfg: &DeconvolveConfig,
) -> TauProfile {
    let valid_bins: Vec<usize> = (0..mat.n_bins)
        .filter(|&i| mask.valid[i] && model.v[i] > 0.0)
        .collect();
    if valid_bins.len() < 32 || max_d <= min_d {
        return TauProfile::uniform(1.0);
    }

    let n_rows_target = 160usize.min(valid_bins.len());
    let row_step = (valid_bins.len() / n_rows_target).max(1);
    let n_d_target = 16usize;
    let d_span = max_d - min_d;

    let mut abs_z: Vec<f64> = Vec::with_capacity(n_rows_target * n_d_target);
    let mut strata_z: [Vec<f64>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let mut r_idx = 0usize;
    while r_idx < valid_bins.len() {
        let i = valid_bins[r_idx];
        let mut prev_d = usize::MAX;
        for di in 0..n_d_target {
            let frac = (di as f64 + 0.5) / (n_d_target as f64);
            let d = min_d + ((d_span as f64) * frac * frac).round() as usize;
            if d == prev_d {
                continue;
            }
            prev_d = d;
            let j = i + d;
            if d < min_d || d > max_d || j >= mat.n_bins || !mask.valid[j] || model.v[j] <= 0.0 {
                continue;
            }
            if sv_mask.is_flagged(i, j) {
                continue;
            }
            let supp = build_psf_support(i, j, model, &cfg.psf);
            if supp.is_empty() {
                continue;
            }
            let mut s_in = 0.0;
            let mut mu_in = 0.0;
            let mut in_terms: Vec<(f64, f64, f64)> = Vec::with_capacity(supp.len());
            for e in &supp {
                let ei = e.i as usize;
                let ej = e.j as usize;
                if sv_mask.is_flagged(ei, ej) {
                    continue;
                }
                let emu0 = model.mu_bg_stripe(ei, ej).max(1e-12);
                let ey = mat.get(ei, ej);
                s_in += e.psi * ey;
                mu_in += e.psi * emu0;
                in_terms.push((e.psi, emu0, model.phi_at(ej - ei)));
            }
            if mu_in < 8.0 {
                continue;
            }

            // Disjoint outer ring with a 2-bin correlation guard gap (`r_max + 2 < L1 <= r_max + 5`)
            // so local TAD/compartment shifts cancel identically while single-cell 3D proximity
            // covariance between `S_in` and `S_ring` vanishes!
            let s_bp = (d as f64) * (mat.resolution as f64);
            let r_max = psf_taper_radius_bins(s_bp, mat.resolution, &cfg.psf);
            let r_gap = r_max + 2;
            let r_out = r_max + 5;
            let ri_lo = i.saturating_sub(r_out);
            let ri_hi = (i + r_out).min(mat.n_bins - 1);
            let rj_lo = j.saturating_sub(r_out);
            let rj_hi = (j + r_out).min(mat.n_bins - 1);

            let mut s_ring = 0.0;
            let mut mu_ring = 0.0;
            let mut ring_terms: Vec<(f64, f64)> = Vec::new();
            for ri in ri_lo..=ri_hi {
                if !mask.valid[ri] || model.v[ri] <= 0.0 {
                    continue;
                }
                let dr = ri.abs_diff(i);
                let (r_cols, r_cnts) = mat.row_slice(ri);
                let mut p_idx = r_cols.partition_point(|&c| (c as usize) < rj_lo);
                for rj in rj_lo..=rj_hi {
                    let ey = if p_idx < r_cols.len() && (r_cols[p_idx] as usize) == rj {
                        let v = r_cnts[p_idx] as f64;
                        p_idx += 1;
                        v
                    } else {
                        0.0
                    };
                    if rj <= ri
                        || rj - ri < model.ignore_diags
                        || rj - ri > max_d
                        || !mask.valid[rj]
                        || model.v[rj] <= 0.0
                        || sv_mask.is_flagged(ri, rj)
                    {
                        continue;
                    }
                    let l1 = dr + rj.abs_diff(j);
                    if l1 <= r_gap || l1 > r_out {
                        continue;
                    }
                    let emu0 = model.mu_bg_stripe(ri, rj);
                    if emu0 > 1e-12 {
                        s_ring += ey;
                        mu_ring += emu0;
                        ring_terms.push((emu0, model.phi_at(rj - ri)));
                    }
                }
            }
            if mu_ring < 8.0 {
                continue;
            }

            let alpha_hat = ((s_in + s_ring) / (mu_in + mu_ring)).clamp(0.25, 4.0);
            let ratio = mu_in / mu_ring;
            let mut var_in = 0.0;
            for &(psi, m0, phi) in &in_terms {
                let mu = alpha_hat * m0;
                var_in += psi * psi * mu * (1.0 + phi * mu);
            }
            let mut var_ring = 0.0;
            for &(m0, phi) in &ring_terms {
                let mu = alpha_hat * m0;
                var_ring += mu * (1.0 + phi * mu);
            }
            let var_tot = var_in + ratio * ratio * var_ring;
            if var_tot > 1e-12 {
                let z_c = (s_in - ratio * s_ring) / var_tot.sqrt();
                let az = z_c.abs();
                abs_z.push(az);
                let st_idx = if s_bp < 50_000.0 {
                    0
                } else if s_bp < 150_000.0 {
                    1
                } else if s_bp < 400_000.0 {
                    2
                } else {
                    3
                };
                strata_z[st_idx].push(az);
            }
        }
        r_idx += row_step;
    }

    if abs_z.len() < 40 {
        return TauProfile::uniform(1.0);
    }
    let tau_from_vec = |v: &mut Vec<f64>| -> f64 {
        v.sort_unstable_by(|a, b| a.total_cmp(b));
        let med = v[v.len() / 2];
        let sigma = (med / 0.674_489_75).clamp(1.0, 3.0);
        sigma * sigma
    };
    let global = tau_from_vec(&mut abs_z);
    let mut raw_strata = [None; 4];
    for (k, v) in strata_z.iter_mut().enumerate() {
        if v.len() >= 40 {
            raw_strata[k] = Some(tau_from_vec(v));
        }
    }
    // Fill any sparse/empty stratum from its nearest populated neighbor (forward then backward),
    // falling back to `global` if fewer than 40 samples exist in every individual stratum.
    for k in 1..4 {
        if raw_strata[k].is_none() {
            raw_strata[k] = raw_strata[k - 1];
        }
    }
    for k in (0..3).rev() {
        if raw_strata[k].is_none() {
            raw_strata[k] = raw_strata[k + 1];
        }
    }
    let strata = [
        raw_strata[0].unwrap_or(global),
        raw_strata[1].unwrap_or(global),
        raw_strata[2].unwrap_or(global),
        raw_strata[3].unwrap_or(global),
    ];
    TauProfile { global, strata }
}

/// Slab-parallel Rouse-bridge matched-filter scan (`Z_PSF`) + exact count of non-empty
/// `d_min × d_min` physical PSF resolution cells (`M_eff`).
#[allow(clippy::too_many_arguments)]
fn scan_psf_candidates(
    mat: &BandMatrix,
    mask: &BinMask,
    model: &Model1D,
    sv_mask: &SvMask,
    min_d: usize,
    max_d: usize,
    d_min_cell: usize,
    omp_sep: usize,
    tau_spatial: TauProfile,
    cfg: &DeconvolveConfig,
) -> (Vec<SeedCandidate>, usize) {
    let n = mat.n_bins;
    let res = mat.resolution;
    let n_cell_rows = n.div_ceil(d_min_cell);

    // Unconditional geometric resolution-invariant `M_eff`: count valid physical `d_min_cell × d_min_cell`
    // cells across `[min_d ..= max_d]` regardless of whether a cell has zero or nonzero counts!
    let mut cell_valid = vec![0usize; n_cell_rows];
    for (ci, slot) in cell_valid.iter_mut().enumerate() {
        let r_start = ci * d_min_cell;
        let r_end = ((ci + 1) * d_min_cell).min(n);
        if (r_start..r_end).any(|i| mask.valid[i] && model.v[i] > 0.0) {
            *slot = 1;
        }
    }
    let mut cell_pref = vec![0usize; n_cell_rows + 1];
    for ci in 0..n_cell_rows {
        cell_pref[ci + 1] = cell_pref[ci] + cell_valid[ci];
    }
    let min_dc = (min_d / d_min_cell).max(1);
    let max_dc = max_d.div_ceil(d_min_cell);
    let mut m_eff = 0usize;
    for (ci, &valid_c) in cell_valid.iter().enumerate() {
        if valid_c == 0 {
            continue;
        }
        let j_lo = (ci + min_dc).min(n_cell_rows);
        let j_hi = (ci + max_dc + 1).min(n_cell_rows);
        if j_hi > j_lo {
            m_eff += cell_pref[j_hi] - cell_pref[j_lo];
        }
    }

    let strip_results: Vec<Vec<SeedCandidate>> = (0..n_cell_rows)
        .into_par_iter()
        .map(|ci| {
            let r_start = ci * d_min_cell;
            let r_end = ((ci + 1) * d_min_cell).min(n);
            let mut local_seeds: Vec<SeedCandidate> = Vec::new();

            for i in r_start..r_end {
                let vi = model.v[i];
                if !mask.valid[i] || vi <= 0.0 {
                    continue;
                }
                let (cols, cnts) = mat.row_slice(i);
                for (&ju, &cnt_f32) in cols.iter().zip(cnts.iter()) {
                    let j = ju as usize;
                    let d = j - i;
                    if d < min_d || d > max_d {
                        continue;
                    }
                    if !mask.valid[j] || model.v[j] <= 0.0 || sv_mask.is_flagged(i, j) {
                        continue;
                    }

                    let y = cnt_f32 as f64;
                    let mu0 = model.mu_bg_stripe(i, j).max(1e-12);
                    if y < cfg.min_summit_fold * mu0 || y < 2.0 {
                        continue;
                    }
                    let phi = model.phi_at(d);
                    let var0 = mu0 * (1.0 + phi * mu0);
                    let z_pix = (y - mu0) / var0.sqrt();
                    if z_pix < 2.5 {
                        continue;
                    }

                    let supp = build_psf_support(i, j, model, &cfg.psf);
                    if supp.is_empty() {
                        continue;
                    }
                    let mut score = 0.0;
                    let mut info = 0.0;
                    let mut cur_row = usize::MAX;
                    let mut r_cols: &[u32] = &[];
                    let mut r_cnts: &[f32] = &[];
                    let mut p_idx = 0usize;
                    for e in &supp {
                        let ei = e.i as usize;
                        let ej = e.j as usize;
                        if sv_mask.is_flagged(ei, ej) {
                            continue;
                        }
                        if ei != cur_row {
                            cur_row = ei;
                            let sl = mat.row_slice(ei);
                            r_cols = sl.0;
                            r_cnts = sl.1;
                            p_idx = r_cols.partition_point(|&c| (c as usize) < ej);
                        } else {
                            while p_idx < r_cols.len() && (r_cols[p_idx] as usize) < ej {
                                p_idx += 1;
                            }
                        }
                        let ey = if p_idx < r_cols.len() && (r_cols[p_idx] as usize) == ej {
                            let v = r_cnts[p_idx] as f64;
                            p_idx += 1;
                            v
                        } else {
                            0.0
                        };
                        let emu0 = model.mu_bg_stripe(ei, ej).max(1e-12);
                        let ephi = model.phi_at(ej - ei);
                        let ew = 1.0 / (1.0 + ephi * emu0);
                        score += ew * (ey - emu0) * e.unit_mu / emu0;
                        info += (ew / emu0) * e.unit_mu * e.unit_mu;
                    }
                    if info <= 1e-18 {
                        continue;
                    }
                    let s_bp = (d as f64) * (res as f64);
                    let z_psf = (score / info.sqrt()) / tau_spatial.at_bp(s_bp).sqrt();
                    if z_psf >= cfg.z_init {
                        let r_bins = psf_taper_radius_bins(s_bp, res, &cfg.psf);
                        local_seeds.push(SeedCandidate {
                            a: i,
                            b: j,
                            z_psf,
                            r_bins,
                        });
                    }
                }
            }

            local_seeds
        })
        .collect();

    let mut all_seeds = Vec::new();
    for s in strip_results {
        all_seeds.extend(s);
    }

    // Enforce minimum physical summit separation `omp_sep` via deterministic greedy NMS on `z_psf`
    // (tie-broken by `(a, b)`) so collinear sub-kb pixels inside the same peak don't flood OMP.
    all_seeds.sort_unstable_by(|x, y| {
        y.z_psf
            .total_cmp(&x.z_psf)
            .then_with(|| x.a.cmp(&y.a))
            .then_with(|| x.b.cmp(&y.b))
    });

    let sep = omp_sep.max(1);
    let mut grid: HashMap<(usize, usize), Vec<(usize, usize)>> = HashMap::new();
    let mut kept = Vec::new();
    for cand in all_seeds {
        let gx = cand.a / sep;
        let gy = cand.b / sep;
        let mut suppressed = false;
        'outer: for dx in gx.saturating_sub(1)..=(gx + 1) {
            for dy in gy.saturating_sub(1)..=(gy + 1) {
                if let Some(pts) = grid.get(&(dx, dy)) {
                    for &(pa, pb) in pts {
                        if cand.a.abs_diff(pa) < sep && cand.b.abs_diff(pb) < sep {
                            suppressed = true;
                            break 'outer;
                        }
                    }
                }
            }
        }
        if !suppressed {
            grid.entry((gx, gy)).or_default().push((cand.a, cand.b));
            kept.push(cand);
        }
    }

    // Sort kept seeds canonically by `(a, b)` for 100% deterministic union-find components.
    kept.sort_unstable_by_key(|s| (s.a, s.b));
    (kept, m_eff)
}

/// Partition candidates into connected PSF-overlap components (deterministic union-find).
fn build_overlap_components(seeds: &[SeedCandidate]) -> Vec<Vec<usize>> {
    let m = seeds.len();
    if m == 0 {
        return Vec::new();
    }
    let mut parent: Vec<usize> = (0..m).collect();
    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    fn union(parent: &mut [usize], a: usize, b: usize) {
        let ra = find(parent, a);
        let rb = find(parent, b);
        if ra != rb {
            if ra < rb {
                parent[rb] = ra;
            } else {
                parent[ra] = rb;
            }
        }
    }

    let max_r = seeds.iter().map(|s| s.r_bins).max().unwrap_or(4);
    let cell = (2 * max_r + 4).max(1);
    let mut grid: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
    for (idx, s) in seeds.iter().enumerate() {
        grid.entry((s.a / cell, s.b / cell)).or_default().push(idx);
    }

    for (idx, s) in seeds.iter().enumerate() {
        let gx = s.a / cell;
        let gy = s.b / cell;
        for dx in gx.saturating_sub(1)..=(gx + 1) {
            for dy in gy.saturating_sub(1)..=(gy + 1) {
                if let Some(bucket) = grid.get(&(dx, dy)) {
                    for &other in bucket {
                        if other <= idx {
                            continue;
                        }
                        let o = &seeds[other];
                        // Include `+ 4` snapping margin so `+-1`-bin shifts (plus any `+1` radius
                        // rounding step) can never overlap across components.
                        let reach = s.r_bins + o.r_bins + 4;
                        if s.a.abs_diff(o.a) <= reach && s.b.abs_diff(o.b) <= reach {
                            union(&mut parent, idx, other);
                        }
                    }
                }
            }
        }
    }

    let mut groups: HashMap<usize, Vec<usize>> = HashMap::new();
    for idx in 0..m {
        let root = find(&mut parent, idx);
        groups.entry(root).or_default().push(idx);
    }
    let mut out: Vec<Vec<usize>> = groups.into_values().collect();
    out.sort_unstable_by_key(|g| g[0]);
    out
}

#[derive(Debug, Clone)]
struct RawLoopCall {
    bin1: u32,
    bin2: u32,
    summit_obs: f64,
    summit_mu0: f64,
    support_obs: f64,
    support_mu_null: f64,
    rel_occupancy: f64,
    lrt: f64,
    p_value: f64,
    halo_deviance_frac: f64,
    component_tethers: usize,
    pre_pedestal_f: f64,
    lp_bp: f64,
}

struct ActiveTether {
    a: usize,
    b: usize,
    f: f64,
    lp_bp: f64,
    /// Scale index into `tau_scales` (`0 = 0.35x`, `1 = 1.0x`, `2 = 2.2x`).
    scale_idx: usize,
    r_bins: usize,
    supp: Vec<PsfEntry>,
    /// Indices into the component's dense pixel universe.
    pix_idx: Vec<usize>,
}

struct ComponentUniverse {
    map: HashMap<(u32, u32), usize>,
    y: Vec<f64>,
    mu0: Vec<f64>,
    phi: Vec<f64>,
    tether_mu: Vec<f64>,
}

impl ComponentUniverse {
    fn new() -> Self {
        Self {
            map: HashMap::new(),
            y: Vec::new(),
            mu0: Vec::new(),
            phi: Vec::new(),
            tether_mu: Vec::new(),
        }
    }

    fn register_support(
        &mut self,
        supp: &[PsfEntry],
        mat: &BandMatrix,
        model: &Model1D,
        sv_mask: &SvMask,
    ) -> (Vec<PsfEntry>, Vec<usize>) {
        let mut clean_supp = Vec::with_capacity(supp.len());
        let mut indices = Vec::with_capacity(supp.len());
        for &e in supp {
            let ei = e.i as usize;
            let ej = e.j as usize;
            if sv_mask.is_flagged(ei, ej) {
                continue;
            }
            let key = (e.i, e.j);
            let idx = *self.map.entry(key).or_insert_with(|| {
                let id = self.y.len();
                self.y.push(mat.get(ei, ej));
                self.mu0.push(model.mu_bg_stripe(ei, ej).max(1e-12));
                self.phi.push(model.phi_at(ej - ei));
                self.tether_mu.push(0.0);
                id
            });
            clean_supp.push(e);
            indices.push(idx);
        }
        (clean_supp, indices)
    }
}

type SpikeClamp = (u32, u32, f64);
type CompOmpOutput = (Vec<RawLoopCall>, usize, Vec<SpikeClamp>);

/// Solve a single connected PSF-overlap component via forward-backward active-set NB OMP,
/// `+-1`-bin discrete coordinate snapping, leave-one-out conditional LRT, and deviance-split spike filter.
#[allow(clippy::too_many_arguments)]
fn solve_component_omp(
    mat: &BandMatrix,
    mask: &BinMask,
    model: &Model1D,
    sv_mask: &SvMask,
    seeds: &[SeedCandidate],
    min_d: usize,
    max_d: usize,
    omp_sep: usize,
    tau_scales: [TauProfile; 3],
    cfg: &DeconvolveConfig,
) -> CompOmpOutput {
    let tau_spatial = tau_scales[1];
    // Sort seeds by descending `z_psf` for greedy OMP proposal.
    let mut ordered = seeds.to_vec();
    ordered.sort_unstable_by(|x, y| {
        y.z_psf
            .total_cmp(&x.z_psf)
            .then_with(|| x.a.cmp(&y.a))
            .then_with(|| x.b.cmp(&y.b))
    });

    let mut u = ComponentUniverse::new();
    let mut active: Vec<ActiveTether> = Vec::new();
    let mut active_r: Vec<usize> = Vec::new();
    let mut used = vec![false; ordered.len()];
    let mut cand_z: Vec<f64> = ordered.iter().map(|c| c.z_psf).collect();
    let mut dirty = vec![false; ordered.len()];
    let mut cand_supp: Vec<Option<Vec<PsfEntry>>> = vec![None; ordered.len()];

    // --- Forward OMP Loop (Exact Lazy Dirty-Tracking) ---
    // Only candidates overlapping an active tether whose amplitude changed need their `Z_PSF`
    // recomputed, eliminating `O(T * S * |PSF|)` blowup on large cancer amplicon components
    // while preserving exact greedy OMP selection!
    let max_tethers = cfg.max_tethers_per_component.min(ordered.len());
    for _step in 0..max_tethers {
        let mut best_si: Option<usize> = None;
        let mut best_z = cfg.z_init;

        for (si, cand) in ordered.iter().enumerate() {
            if used[si] {
                continue;
            }
            if active
                .iter()
                .any(|t| t.a.abs_diff(cand.a) < omp_sep && t.b.abs_diff(cand.b) < omp_sep)
            {
                used[si] = true;
                continue;
            }
            if dirty[si] {
                let supp = cand_supp[si]
                    .get_or_insert_with(|| build_psf_support(cand.a, cand.b, model, &cfg.psf));
                if supp.is_empty() {
                    used[si] = true;
                    continue;
                }
                let mut score = 0.0;
                let mut info = 0.0;
                for e in supp.iter() {
                    let ei = e.i as usize;
                    let ej = e.j as usize;
                    if sv_mask.is_flagged(ei, ej) {
                        continue;
                    }
                    let (y, mu_cur, phi) = if let Some(&pid) = u.map.get(&(e.i, e.j)) {
                        (u.y[pid], u.mu0[pid] + u.tether_mu[pid], u.phi[pid])
                    } else {
                        (
                            mat.get(ei, ej),
                            model.mu_bg_stripe(ei, ej).max(1e-12),
                            model.phi_at(ej - ei),
                        )
                    };
                    let w = 1.0 / (1.0 + phi * mu_cur);
                    score += ((y - mu_cur) / mu_cur) * w * e.unit_mu;
                    info += (w / mu_cur) * e.unit_mu * e.unit_mu;
                }
                let s_bp_cand = ((cand.b - cand.a) as f64) * (mat.resolution as f64);
                let inv_sqrt_tau_c = 1.0 / tau_spatial.at_bp(s_bp_cand).sqrt();
                cand_z[si] = if info > 1e-18 {
                    (score / info.sqrt()) * inv_sqrt_tau_c
                } else {
                    0.0
                };
                dirty[si] = false;
            }
            let z = cand_z[si];
            if z >= best_z && (best_si.is_none() || z > best_z) {
                best_z = z;
                best_si = Some(si);
            }
        }

        let Some(si) = best_si else {
            break;
        };
        used[si] = true;
        let cand = ordered[si];
        let raw_supp = cand_supp[si]
            .take()
            .unwrap_or_else(|| build_psf_support(cand.a, cand.b, model, &cfg.psf));
        let (supp, pix_idx) = u.register_support(&raw_supp, mat, model, sv_mask);
        if supp.is_empty() {
            continue;
        }
        let prev_f: Vec<f64> = active.iter().map(|t| t.f).collect();
        active.push(ActiveTether {
            a: cand.a,
            b: cand.b,
            f: 0.0,
            lp_bp: cfg.psf.lp_bp,
            scale_idx: 1,
            r_bins: cand.r_bins,
            supp,
            pix_idx,
        });
        active_r.push(cand.r_bins);

        fit_active_tethers_nb(&mut active, &u.y, &u.mu0, &u.phi, &mut u.tether_mu, 4);

        // Mark only unused candidates whose PSF support overlaps an active tether that moved.
        let mut moved: Vec<(usize, usize, usize)> = Vec::new();
        for (ti, t) in active.iter().enumerate() {
            let old = prev_f.get(ti).copied().unwrap_or(0.0);
            if (t.f - old).abs() > 1e-6 {
                moved.push((t.a, t.b, active_r[ti]));
            }
        }
        if !moved.is_empty() {
            for (ci, c) in ordered.iter().enumerate() {
                if used[ci] || dirty[ci] {
                    continue;
                }
                for &(ma, mb, mr) in &moved {
                    let reach = c.r_bins + mr;
                    if c.a.abs_diff(ma) <= reach && c.b.abs_diff(mb) <= reach {
                        dirty[ci] = true;
                        break;
                    }
                }
            }
        }
    }

    if active.is_empty() {
        return (Vec::new(), 0, Vec::new());
    }

    // --- `+-1`-Bin Discrete Coordinate Snapping ---
    for t_idx in 0..active.len() {
        let cur_a = active[t_idx].a;
        let cur_b = active[t_idx].b;
        let cur_f = active[t_idx].f;
        if cur_f <= 0.0 {
            continue;
        }
        for (&pid, e) in active[t_idx].pix_idx.iter().zip(active[t_idx].supp.iter()) {
            u.tether_mu[pid] = (u.tether_mu[pid] - cur_f * e.unit_mu).max(0.0);
        }

        let mut best_pos = (cur_a, cur_b);
        let mut best_ll = f64::NEG_INFINITY;
        let mut cur_ll = f64::NEG_INFINITY;
        let mut best_supp_opt: Option<Vec<PsfEntry>> = None;
        let mut best_f = cur_f;

        for da in -1isize..=1 {
            let na = cur_a as isize + da;
            if na < 0 || (na as usize) >= mat.n_bins {
                continue;
            }
            let na = na as usize;
            if !mask.valid[na] || model.v[na] <= 0.0 {
                continue;
            }
            for db in -1isize..=1 {
                let nb = cur_b as isize + db;
                if nb <= na as isize || (nb as usize) >= mat.n_bins {
                    continue;
                }
                let nb = nb as usize;
                let d = nb - na;
                if d < min_d
                    || d > max_d
                    || !mask.valid[nb]
                    || model.v[nb] <= 0.0
                    || sv_mask.is_flagged(na, nb)
                {
                    continue;
                }
                if active.iter().enumerate().any(|(k, other)| {
                    k != t_idx
                        && other.a.abs_diff(na) < omp_sep
                        && other.b.abs_diff(nb) < omp_sep
                }) {
                    continue;
                }
                let supp = build_psf_support(na, nb, model, &cfg.psf);
                if supp.is_empty() {
                    continue;
                }
                let (f_hat, ll_gain) = fit_single_tether_gain(
                    mat,
                    model,
                    sv_mask,
                    &supp,
                    &u.map,
                    &u.y,
                    &u.mu0,
                    &u.phi,
                    &u.tether_mu,
                );
                if da == 0 && db == 0 {
                    cur_ll = ll_gain;
                }
                if ll_gain > best_ll || (da == 0 && db == 0 && ll_gain == best_ll) {
                    best_ll = ll_gain;
                    best_pos = (na, nb);
                    best_f = f_hat;
                    best_supp_opt = Some(supp);
                }
            }
        }

        if let Some(best_supp) = best_supp_opt {
            if best_pos != (cur_a, cur_b) {
                let (clean_supp, new_pix) = u.register_support(&best_supp, mat, model, sv_mask);
                if !clean_supp.is_empty() {
                    let s_bp = ((best_pos.1 - best_pos.0) as f64) * (mat.resolution as f64);
                    active[t_idx].a = best_pos.0;
                    active[t_idx].b = best_pos.1;
                    active[t_idx].f = best_f;
                    active[t_idx].lp_bp = cfg.psf.lp_bp;
                    active[t_idx].scale_idx = 1;
                    active[t_idx].r_bins = psf_taper_radius_bins(s_bp, mat.resolution, &cfg.psf);
                    active[t_idx].supp = clean_supp;
                    active[t_idx].pix_idx = new_pix;
                }
            } else {
                active[t_idx].f = best_f;
            }
        }

        // Exact baseline log-likelihood at the active tether's actual post-snap position.
        let base_ll = if (active[t_idx].a, active[t_idx].b) == best_pos {
            best_ll
        } else {
            cur_ll
        };

        // Adaptive 3-scale Rouse-bridge PSF selection (`0.35x` sharp E-P, `1.0x` default, `2.2x` broad CTCF)
        // at the snapped summit, comparing both flanking scales symmetrically against the per-scale
        // spatially-calibrated threshold `base_ll + max(tau_scales[s_idx], tau_spatial, 1.0)` (note
        // `psf_taper_radius_bins` is scale-invariant so `r_bins` stays synchronized with `build_overlap_components`).
        if cfg.multiscale_psf && base_ll.is_finite() {
            let sa = active[t_idx].a;
            let sb = active[t_idx].b;
            let (lp_lo, lp_hi) = multiscale_lp_bounds(cfg.psf.lp_bp);
            let mut scale_best_ll = f64::NEG_INFINITY;
            let mut scale_best_f = active[t_idx].f;
            let mut scale_best_lp = active[t_idx].lp_bp;
            let mut scale_best_idx = active[t_idx].scale_idx;
            let mut scale_best_supp: Option<Vec<PsfEntry>> = None;
            for (s_idx, lp_cand) in [(0usize, lp_lo), (2usize, lp_hi)] {
                if (lp_cand - cfg.psf.lp_bp).abs() < 1e-6 {
                    continue;
                }
                let mut psf_s = cfg.psf;
                psf_s.lp_bp = lp_cand;
                let supp_s = build_psf_support(sa, sb, model, &psf_s);
                if supp_s.is_empty() {
                    continue;
                }
                let (f_s, ll_s) = fit_single_tether_gain(
                    mat,
                    model,
                    sv_mask,
                    &supp_s,
                    &u.map,
                    &u.y,
                    &u.mu0,
                    &u.phi,
                    &u.tether_mu,
                );
                let s_bp_s = ((sb - sa) as f64) * (mat.resolution as f64);
                let req = base_ll + tau_scales[s_idx].at_bp(s_bp_s).max(tau_spatial.at_bp(s_bp_s)).max(1.0);
                if ll_s > req && ll_s > scale_best_ll && f_s > 0.0 {
                    scale_best_ll = ll_s;
                    scale_best_f = f_s;
                    scale_best_lp = lp_cand;
                    scale_best_idx = s_idx;
                    scale_best_supp = Some(supp_s);
                }
            }
            if let Some(supp_s) = scale_best_supp {
                let (clean_supp, new_pix) = u.register_support(&supp_s, mat, model, sv_mask);
                if !clean_supp.is_empty() {
                    active[t_idx].f = scale_best_f;
                    active[t_idx].lp_bp = scale_best_lp;
                    active[t_idx].scale_idx = scale_best_idx;
                    active[t_idx].supp = clean_supp;
                    active[t_idx].pix_idx = new_pix;
                }
            }
        }
        let f_now = active[t_idx].f;
        for (&pid, e) in active[t_idx].pix_idx.iter().zip(active[t_idx].supp.iter()) {
            u.tether_mu[pid] += f_now * e.unit_mu;
        }
    }

    // Final joint active-set polish after coordinate snapping.
    fit_active_tethers_nb(&mut active, &u.y, &u.mu0, &u.phi, &mut u.tether_mu, 8);

    // Prune zero-amplitude tethers cleanly (subtracting tiny residuals from `u.tether_mu`).
    active.retain(|t| {
        if t.f > 1e-8 {
            true
        } else {
            for (&pid, e) in t.pix_idx.iter().zip(t.supp.iter()) {
                u.tether_mu[pid] = (u.tether_mu[pid] - t.f * e.unit_mu).max(0.0);
            }
            false
        }
    });
    if active.is_empty() {
        return (Vec::new(), 0, Vec::new());
    }

    // --- Pre-LRT 1-Bin Technical Spike Detection & Pixel Excision ---
    // Detect unphysical 1-bin spikes BEFORE final pedestal/LRT and mask those spike pixels
    // (`u.y[pid] = u.mu0[pid]`) + re-polish remaining tethers so a rejected spike's OMP residual
    // can NEVER generate a distance-3 halo ghost loop on a neighboring pixel!
    let mut spikes_rejected = 0usize;
    let mut excised_spikes: Vec<(u32, u32, f64)> = Vec::new();
    if cfg.filter_spikes {
        let mut is_spike = vec![false; active.len()];
        let mut spike_pids: Vec<(usize, u32, u32)> = Vec::new();
        for (ti, t) in active.iter().enumerate() {
            let a = t.a;
            let b = t.b;
            let f_hat = t.f;
            let mut ll_fc = 0.0;
            let mut ll_nc = 0.0;
            let mut ll_fh = 0.0;
            let mut ll_nh = 0.0;
            let mut halo_obs = 0.0;
            let mut halo_mu0_bg = 0.0;
            let mut halo_mu_null = 0.0;
            let mut halo_mu_tether = 0.0;
            let mut halo_unit_sum = 0.0;
            let mut halo_var_full = 0.0;
            let mut halo_phi_w = 0.0;
            let mut center_y = 0.0;
            let mut center_mu_null = 0.0;
            let mut center_unit_mu = 0.0;
            let mut center_pid = None;
            for (&pid, e) in t.pix_idx.iter().zip(t.supp.iter()) {
                let y = u.y[pid];
                let phi = u.phi[pid];
                let mu_full = (u.mu0[pid] + u.tether_mu[pid]).max(1e-12);
                let t_contrib = f_hat * e.unit_mu;
                let mu_null = (mu_full - t_contrib).max(1e-12);
                let ll_f = nb_loglik_kernel(y, mu_full, phi);
                let ll_n = nb_loglik_kernel(y, mu_null, phi);
                if e.i as usize == a && e.j as usize == b {
                    ll_fc += ll_f;
                    ll_nc += ll_n;
                    center_y = y;
                    center_mu_null = mu_null;
                    center_unit_mu = e.unit_mu;
                    center_pid = Some(pid);
                } else {
                    ll_fh += ll_f;
                    ll_nh += ll_n;
                    halo_obs += y;
                    halo_mu0_bg += u.mu0[pid];
                    halo_mu_null += mu_null;
                    halo_mu_tether += t_contrib;
                    halo_unit_sum += e.unit_mu;
                    halo_var_full += mu_full * (1.0 + phi * mu_full);
                    halo_phi_w += phi * mu_full;
                }
            }
            let delta_center = (2.0 * (ll_fc - ll_nc)).max(0.0);
            let delta_halo = 2.0 * (ll_fh - ll_nh);
            let lrt = (delta_center + delta_halo).max(0.0);
            let halo_frac = if lrt > 0.0 { delta_halo / lrt } else { 1.0 };
            let halo_bg_excess = halo_obs - halo_mu0_bg;
            // Under a true physical polymer tether, the summit excess `(y_c - mu_null_c)` implies
            // a halo excess `f_center * sum(unit_mu_halo)` (avoids dilution when a missing halo
            // drags `f_hat` downward!).
            let f_center = if center_unit_mu > 1e-12 {
                ((center_y - center_mu_null) / center_unit_mu).max(0.0)
            } else {
                0.0
            };
            let halo_mu_expected = (f_center * halo_unit_sum).max(halo_mu_tether);
            // At coarse resolutions (`> 2.5 kb`), a genuine 1–2 kb E-P loop legitimately concentrates
            // most excess into one bin; only reject when flanking halo excess is non-positive (`<= 0`).
            let halo_excess_cap = if mat.resolution <= 2_500 {
                0.25 * halo_mu_expected
            } else {
                0.0
            };
            if lrt > 0.0
                && halo_frac < 0.1
                && halo_mu_expected >= 3.0
                && halo_bg_excess <= halo_excess_cap
            {
                let halo_mu_full = halo_mu_null + halo_mu_expected;
                let avg_phi = halo_phi_w / (halo_mu_null + halo_mu_tether).max(1e-12);
                let halo_var_exp = halo_var_full
                    .max(halo_mu_full * (1.0 + avg_phi * (halo_mu_full / t.supp.len().max(2) as f64)));
                let z_deficit = (halo_mu_full - halo_obs) / halo_var_exp.max(1e-12).sqrt();
                let p_zero_nb = if halo_obs <= 0.5 {
                    if avg_phi > 1e-12 {
                        (-((1.0 / avg_phi) * (avg_phi * halo_mu_full).ln_1p())).exp()
                    } else {
                        (-halo_mu_full).exp()
                    }
                } else {
                    1.0
                };
                let negative_halo_spike =
                    mat.resolution <= 2_500 && halo_frac <= 0.0 && delta_center >= 15.0;
                if norm_sf(z_deficit) < 0.01 || p_zero_nb < 0.01 || negative_halo_spike {
                    is_spike[ti] = true;
                    spikes_rejected += 1;
                    if let Some(cp) = center_pid {
                        spike_pids.push((cp, t.a as u32, t.b as u32));
                    }
                }
            }
        }
        if spikes_rejected > 0 {
            for (cp, si, sj) in spike_pids {
                u.y[cp] = u.mu0[cp];
                excised_spikes.push((si, sj, u.mu0[cp]));
            }
            let mut clean = Vec::with_capacity(active.len());
            for (ti, t) in active.into_iter().enumerate() {
                if !is_spike[ti] {
                    clean.push(t);
                }
            }
            active = clean;
            if active.is_empty() {
                return (Vec::new(), spikes_rejected, excised_spikes);
            }
            u.tether_mu.fill(0.0);
            for t in &active {
                for (&pid, e) in t.pix_idx.iter().zip(t.supp.iter()) {
                    u.tether_mu[pid] += t.f * e.unit_mu;
                }
            }
            fit_active_tethers_nb(&mut active, &u.y, &u.mu0, &u.phi, &mut u.tether_mu, 8);
            active.retain(|t| t.f > 1e-8);
            if active.is_empty() {
                return (Vec::new(), spikes_rejected, excised_spikes);
            }
        }
    }

    // --- Per-Tether Hybrid 2D Local Pedestal `alpha_loc(a, b) >= 1.0` ---
    // 1. Groups the outer ring (`r_max < L1 <= r_max + r_ring`) into 8 octants using neighbor-tether-
    //    subtracted residuals `y_no_nb` (7-of-8 trimmed Donut when `hybrid_pedestal=true`, else 5-of-8).
    // 2. When `hybrid_pedestal=true` and `s_bp >= 15 kb` (avoiding `< 5 kb` oligonucleosome compaction),
    //    also checks the strictly interior Lower-Left (`di > 0 && dj < 0`) quadrant on `y_no_nb`—
    //    excluding both `di == 0` and `dj == 0` extrusion-stripe crosshairs for exact transpose symmetry!
    // 3. Also checks `min(+arm, -arm)` along all 4 continuous 1D ridge axes (Horizontal, Vertical,
    //    same-distance Diagonal, and Anti-Diagonal fountain).
    let r_ring = (3_000u64.div_ceil(mat.resolution.max(1)) as usize).clamp(2, 5);
    let compute_alpha_loc = |t: &ActiveTether| -> f64 {
        let a = t.a;
        let b = t.b;
        let d_ab = b - a;
        let s_bp = (d_ab as f64) * (mat.resolution as f64);
        let r_max = t.r_bins;
        let r_outer = r_max + r_ring;
        let r_scan = r_outer + 2;
        let i_lo = a.saturating_sub(r_scan);
        let i_hi = (a + r_scan).min(mat.n_bins - 1);
        let j_lo = b.saturating_sub(r_scan);
        let j_hi = (b + r_scan).min(mat.n_bins - 1);

        let mut oct_obs = [0.0f64; 8];
        let mut oct_mu0 = [0.0f64; 8];
        let mut ll_int_obs = 0.0f64;
        let mut ll_int_mu0 = 0.0f64;
        // 4 symmetric ridge axes: [H+, H-, V+, V-, Diag+, Diag-, Anti+, Anti-]
        // For H and V, subtract other deconvolved active tethers (`u.tether_mu`) outside `r_max + 1`
        // so clustered E-P checkerboards NEVER self-mask while continuous unmodeled stripes are absorbed;
        // keep raw `y` on Diag/AntiDiag so tiled OMP dots along near-diagonal compaction/fountain ridges
        // cannot mutually cancel each other out of the ridge pedestal!
        let mut ax_obs = [0.0f64; 8];
        let mut ax_mu0 = [0.0f64; 8];
        for ri in i_lo..=i_hi {
            if !mask.valid[ri] || model.v[ri] <= 0.0 {
                continue;
            }
            let di = ri as isize - a as isize;
            let dr = di.unsigned_abs();
            let (r_cols, r_cnts) = mat.row_slice(ri);
            let mut p_idx = r_cols.partition_point(|&c| (c as usize) < j_lo);
            for rj in j_lo..=j_hi {
                let raw_y = if p_idx < r_cols.len() && (r_cols[p_idx] as usize) == rj {
                    let v = r_cnts[p_idx] as f64;
                    p_idx += 1;
                    v
                } else {
                    0.0
                };
                if rj <= ri
                    || rj - ri < model.ignore_diags
                    || rj - ri > max_d
                    || !mask.valid[rj]
                    || model.v[rj] <= 0.0
                    || sv_mask.is_flagged(ri, rj)
                {
                    continue;
                }
                let dj = rj as isize - b as isize;
                let dc = dj.unsigned_abs();
                let l1 = dr + dc;
                if l1 <= r_max || l1 > r_scan {
                    continue;
                }
                let m0 = model.mu_bg_stripe(ri, rj);
                if m0 <= 1e-12 {
                    continue;
                }
                let (y, y_no_nb) = if let Some(&pid) = u.map.get(&(ri as u32, rj as u32)) {
                    // Since `l1 > r_max`, pixel `(ri, rj)` is strictly outside `t`'s own PSF support,
                    // so `u.tether_mu[pid]` consists purely of OTHER deconvolved neighbor tethers!
                    let y0 = u.y[pid];
                    (y0, (y0 - u.tether_mu[pid]).max(0.0))
                } else {
                    (raw_y, raw_y)
                };
                if l1 <= r_outer {
                    let oct = match (di >= 0, dj >= 0, dr >= dc) {
                        (true, true, true) => 0,
                        (true, true, false) => 1,
                        (true, false, true) => 2,
                        (true, false, false) => 3,
                        (false, true, true) => 4,
                        (false, true, false) => 5,
                        (false, false, true) => 6,
                        (false, false, false) => 7,
                    };
                    oct_obs[oct] += y_no_nb;
                    oct_mu0[oct] += m0;
                    // Strictly interior Lower-Left quadrant (`di > 0 && dj < 0`), excluding both
                    // `di == 0` (rightward stripe) and `dj == 0` (leftward stripe) axes!
                    if di > 0 && dj < 0 {
                        ll_int_obs += y_no_nb;
                        ll_int_mu0 += m0;
                    }
                }
                // Narrow horizontal & vertical ridge arms strictly beyond `r_max + 1`, with neighbor
                // focal tethers subtracted so dense E-P checkerboards never self-mask.
                if dr <= 1 && dc >= r_max + 2 {
                    let k = if dj > 0 { 0 } else { 1 };
                    ax_obs[k] += y_no_nb;
                    ax_mu0[k] += m0;
                }
                if dc <= 1 && dr >= r_max + 2 {
                    let k = if di > 0 { 2 } else { 3 };
                    ax_obs[k] += y_no_nb;
                    ax_mu0[k] += m0;
                }
                // Same-distance diagonal (`|di - dj| <= 1`) absorbs near-diagonal compaction domains.
                if (di - dj).unsigned_abs() <= 1 && dr > 0 && dc > 0 {
                    let k = if di > 0 { 4 } else { 5 };
                    ax_obs[k] += y;
                    ax_mu0[k] += m0;
                }
                // Near-diagonal anti-diagonal (`|di + dj| <= 1`) absorbs short-range fountain ridges (`<= 30 kb`).
                if s_bp <= 30_000.0 && (di + dj).unsigned_abs() <= 1 && dr > 0 && dc > 0 {
                    let k = if di > 0 { 6 } else { 7 };
                    ax_obs[k] += y;
                    ax_mu0[k] += m0;
                }
            }
        }

        let mut octs: Vec<(f64, f64, f64)> = Vec::with_capacity(8);
        for o in 0..8 {
            if oct_mu0[o] > 1e-6 {
                octs.push((oct_obs[o] / oct_mu0[o], oct_obs[o], oct_mu0[o]));
            }
        }
        let mut alpha = if octs.len() >= 4 {
            octs.sort_unstable_by(|x, y| x.0.total_cmp(&y.0));
            let keep = if cfg.hybrid_pedestal {
                // Trimmed Donut (7-of-8 octants on neighbor-subtracted residuals): absorbs flat 2D
                // microcompartment patches while still resisting 1 un-deconvolved neighboring octant.
                (octs.len() - 1).max(4)
            } else {
                ((octs.len() * 5).div_ceil(8)).min(octs.len())
            };
            let mut r_obs = 0.0;
            let mut r_mu = 0.0;
            for &(_, y, m0) in &octs[..keep] {
                r_obs += y;
                r_mu += m0;
            }
            if r_mu >= 2.0 {
                ((r_obs + 2.0) / (r_mu + 2.0)).clamp(1.0, 12.0)
            } else {
                1.0
            }
        } else {
            1.0
        };

        // Hybrid Lower-Left (`LL`) quadrant pedestal (`di > 0 && dj < 0`, strictly interior)
        // evaluated on post-OMP neighbor-subtracted residuals `y_no_nb` for `s_bp >= 15 kb`:
        // absorbs TAD-corner and 2D microcompartment square interiors just like HiCCUPS `E_LL`,
        // without stripe-axis asymmetry, near-diagonal `<5 kb` compaction bias, or E-P self-masking.
        if cfg.hybrid_pedestal && s_bp >= 15_000.0 && ll_int_mu0 >= 3.0 {
            let a_ll = ((ll_int_obs + 3.0) / (ll_int_mu0 + 3.0)).clamp(1.0, 12.0);
            alpha = alpha.max(a_ll);
        }

        // Symmetric `min(+arm, -arm)` ridge absorption across H, V, Diag, and short-range AntiDiag.
        for axis in 0..4 {
            let m_pos = ax_mu0[2 * axis];
            let m_neg = ax_mu0[2 * axis + 1];
            if m_pos >= 1.5 && m_neg >= 1.5 {
                let r_pos = (ax_obs[2 * axis] + 2.0) / (m_pos + 2.0);
                let r_neg = (ax_obs[2 * axis + 1] + 2.0) / (m_neg + 2.0);
                let a_ridge = r_pos.min(r_neg).clamp(1.0, 12.0);
                alpha = alpha.max(a_ridge);
            }
        }
        alpha
    };

    let n_before_screen = active.len();
    let mut alphas: Vec<f64> = Vec::with_capacity(n_before_screen);
    let mut kept_active: Vec<ActiveTether> = Vec::with_capacity(n_before_screen);
    for t in active {
        let a_loc = compute_alpha_loc(&t);
        let s_obs = u
            .map
            .get(&(t.a as u32, t.b as u32))
            .map_or_else(|| mat.get(t.a, t.b), |&pid| u.y[pid]);
        let s_mu0 = (a_loc * model.mu_bg_stripe(t.a, t.b)).max(1e-12);
        if s_obs >= cfg.min_summit_fold * s_mu0 {
            alphas.push(a_loc);
            kept_active.push(t);
        }
    }
    if kept_active.is_empty() {
        return (Vec::new(), spikes_rejected, excised_spikes);
    }

    // Snapshot pre-pedestal tether amplitudes before `alpha_loc` inflation so fixed-radius
    // AbLE integration (`I_able`) subtracts overlapping neighbor tethers on the exact same
    // un-pedestaled scale as `model.mu_bg_stripe`.
    let pre_pedestal_f: Vec<f64> = kept_active.iter().map(|t| t.f).collect();

    // Apply per-pixel local pedestal `alpha_pix` (weighted by covering surviving tethers) and re-polish.
    let mut alpha_pix_sum = vec![0.0f64; u.mu0.len()];
    let mut alpha_pix_wt = vec![0.0f64; u.mu0.len()];
    for (t, &a_loc) in kept_active.iter().zip(alphas.iter()) {
        for (&pid, e) in t.pix_idx.iter().zip(t.supp.iter()) {
            alpha_pix_sum[pid] += e.psi * a_loc;
            alpha_pix_wt[pid] += e.psi;
        }
    }
    let mut any_pedestal = false;
    for pid in 0..u.mu0.len() {
        if alpha_pix_wt[pid] > 0.0 {
            let a_eff = (alpha_pix_sum[pid] / alpha_pix_wt[pid]).max(1.0);
            if a_eff > 1.02 {
                u.mu0[pid] *= a_eff;
                any_pedestal = true;
            }
        }
    }
    if any_pedestal || kept_active.len() < n_before_screen {
        u.tether_mu.fill(0.0);
        for t in &kept_active {
            for (&pid, e) in t.pix_idx.iter().zip(t.supp.iter()) {
                u.tether_mu[pid] += t.f * e.unit_mu;
            }
        }
        fit_active_tethers_nb(&mut kept_active, &u.y, &u.mu0, &u.phi, &mut u.tether_mu, 8);
    }

    let mut active_final: Vec<ActiveTether> = Vec::with_capacity(kept_active.len());
    let mut pre_pedestal_f_final: Vec<f64> = Vec::with_capacity(kept_active.len());
    for (t, f_pre) in kept_active.into_iter().zip(pre_pedestal_f) {
        if t.f > 1e-8 {
            active_final.push(t);
            pre_pedestal_f_final.push(f_pre);
        } else {
            for (&pid, e) in t.pix_idx.iter().zip(t.supp.iter()) {
                u.tether_mu[pid] = (u.tether_mu[pid] - t.f * e.unit_mu).max(0.0);
            }
        }
    }
    if active_final.is_empty() {
        return (Vec::new(), spikes_rejected, excised_spikes);
    }

    // --- True Profile Leave-One-Tether-Out Conditional LRT ---
    // For multi-tether components, temporarily fix `f_t = 0` and re-optimize overlapping neighbor
    // tethers `f_{-ab}` under H0 so shoulder satellites cannot inflate LRT via frozen nuisances!
    let comp_size = active_final.len();
    let radii: Vec<usize> = active_final.iter().map(|t| t.r_bins).collect();
    let mut out = Vec::new();

    for idx in 0..comp_size {
        let a = active_final[idx].a;
        let b = active_final[idx].b;
        let f_hat = active_final[idx].f;
        let summit_pid = u.map.get(&(a as u32, b as u32)).copied();
        let summit_obs = summit_pid.map_or_else(|| mat.get(a, b), |pid| u.y[pid]);
        let summit_mu0 = summit_pid
            .map_or_else(|| model.mu_bg_stripe(a, b), |pid| u.mu0[pid])
            .max(1e-12);
        if summit_obs < cfg.min_summit_fold * summit_mu0 {
            continue;
        }

        // Find overlapping neighbors for true profile H0 re-optimization.
        let r_idx = radii[idx];
        let mut nb_ids: Vec<usize> = Vec::new();
        if comp_size > 1 {
            for (k, other) in active_final.iter().enumerate() {
                if k != idx
                    && other.a.abs_diff(a) <= r_idx + radii[k]
                    && other.b.abs_diff(b) <= r_idx + radii[k]
                {
                    nb_ids.push(k);
                }
            }
        }

        // Record full log-likelihood over union of `idx` + overlapping neighbors' support pixels.
        let mut eval_pids: Vec<usize> = active_final[idx].pix_idx.clone();
        for &nb in &nb_ids {
            eval_pids.extend_from_slice(&active_final[nb].pix_idx);
        }
        eval_pids.sort_unstable();
        eval_pids.dedup();

        let mut ll_full_total = 0.0;
        let mut ll_full_center = 0.0;
        let mut ll_full_halo = 0.0;
        let mut support_obs = 0.0;
        let mut halo_obs = 0.0;
        let mut halo_mu0_bg = 0.0;
        let mut halo_mu_tether = 0.0;
        let mut halo_var_full = 0.0;
        for &pid in &eval_pids {
            let mu_f = (u.mu0[pid] + u.tether_mu[pid]).max(1e-12);
            ll_full_total += nb_loglik_kernel(u.y[pid], mu_f, u.phi[pid]);
        }
        for (&pid, e) in active_final[idx].pix_idx.iter().zip(active_final[idx].supp.iter()) {
            let y = u.y[pid];
            let phi = u.phi[pid];
            let mu_f = (u.mu0[pid] + u.tether_mu[pid]).max(1e-12);
            let ll_f = nb_loglik_kernel(y, mu_f, phi);
            support_obs += y;
            if e.i as usize == a && e.j as usize == b {
                ll_full_center += ll_f;
            } else {
                ll_full_halo += ll_f;
                halo_obs += y;
                halo_mu0_bg += u.mu0[pid];
                halo_mu_tether += f_hat * e.unit_mu;
                halo_var_full += mu_f * (1.0 + phi * mu_f);
            }
        }

        // Snapshot `u.tether_mu` on `eval_pids` before setting `f[idx] = 0` and profile-refitting
        // overlapping neighbors `nb_ids` to the same convergence tolerance as H1 (zero float drift).
        let saved_tether_mu: Vec<f64> = eval_pids.iter().map(|&pid| u.tether_mu[pid]).collect();
        let saved_nb_f: Vec<f64> = nb_ids.iter().map(|&k| active_final[k].f).collect();
        for (&pid, e) in active_final[idx].pix_idx.iter().zip(active_final[idx].supp.iter()) {
            u.tether_mu[pid] = (u.tether_mu[pid] - f_hat * e.unit_mu).max(0.0);
        }
        if !nb_ids.is_empty() {
            for _ in 0..8 {
                let mut max_delta = 0.0f64;
                for &k in &nb_ids {
                    let old_f = active_final[k].f;
                    let mut g = 0.0;
                    let mut h = 0.0;
                    for (&pid, e) in active_final[k].pix_idx.iter().zip(active_final[k].supp.iter()) {
                        let mu = (u.mu0[pid] + u.tether_mu[pid]).max(1e-12);
                        let w = 1.0 / (1.0 + u.phi[pid] * mu);
                        g += ((u.y[pid] - mu) / mu) * w * e.unit_mu;
                        h += (w / mu) * e.unit_mu * e.unit_mu;
                    }
                    if h <= 1e-18 {
                        continue;
                    }
                    let step = (g / h).clamp(-10.0 * old_f.max(1.0), 50.0);
                    let new_f = (old_f + 0.85 * step).max(0.0);
                    let df = new_f - old_f;
                    if df.abs() > 0.0 {
                        active_final[k].f = new_f;
                        for (&pid, e) in active_final[k].pix_idx.iter().zip(active_final[k].supp.iter()) {
                            u.tether_mu[pid] = (u.tether_mu[pid] + df * e.unit_mu).max(0.0);
                        }
                        max_delta = max_delta.max(df.abs());
                    }
                }
                if max_delta < 1e-6 {
                    break;
                }
            }
        }

        let mut ll_null_total = 0.0;
        for &pid in &eval_pids {
            let mu_n = (u.mu0[pid] + u.tether_mu[pid]).max(1e-12);
            ll_null_total += nb_loglik_kernel(u.y[pid], mu_n, u.phi[pid]);
        }

        let mut ll_null_center = 0.0;
        let mut ll_null_halo = 0.0;
        let mut support_mu_null = 0.0;
        let mut halo_mu_null = 0.0;
        let mut sp_w = Vec::with_capacity(active_final[idx].supp.len());
        let mut sp_mu = Vec::with_capacity(active_final[idx].supp.len());
        let mut sp_phi = Vec::with_capacity(active_final[idx].supp.len());
        let mut s_obs = 0.0;

        for (&pid, e) in active_final[idx].pix_idx.iter().zip(active_final[idx].supp.iter()) {
            let y = u.y[pid];
            let phi = u.phi[pid];
            let mu_null = (u.mu0[pid] + u.tether_mu[pid]).max(1e-12);
            let ll_n = nb_loglik_kernel(y, mu_null, phi);
            support_mu_null += mu_null;
            if e.i as usize == a && e.j as usize == b {
                ll_null_center += ll_n;
            } else {
                ll_null_halo += ll_n;
                halo_mu_null += mu_null;
            }
            // Exact NB score weight `c_ij = unit_mu / (mu_null * (1 + phi * mu_null))` (zero across CTCF barriers!).
            let c_score = e.unit_mu / (mu_null * (1.0 + phi * mu_null));
            if c_score > 0.0 {
                sp_w.push(c_score);
                sp_mu.push(mu_null);
                sp_phi.push(phi);
                s_obs += c_score * y;
            }
        }

        // Restore `u.tether_mu` and neighbor `f` bit-identically from the pre-null snapshot.
        for (&k, &old_f) in nb_ids.iter().zip(saved_nb_f.iter()) {
            active_final[k].f = old_f;
        }
        for (&pid, &old_mu) in eval_pids.iter().zip(saved_tether_mu.iter()) {
            u.tether_mu[pid] = old_mu;
        }

        let lrt = (2.0 * (ll_full_total - ll_null_total)).max(0.0);
        if lrt <= 0.0 {
            continue;
        }
        let delta_halo = 2.0 * (ll_full_halo - ll_null_halo);
        let delta_center = 2.0 * (ll_full_center - ll_null_center);
        let denom_h = (delta_center + delta_halo).max(lrt).max(1e-12);
        let halo_frac = delta_halo / denom_h;

        // Post-pedestal spike safety check (in case pedestal raised `mu0` exposing a residual 1-bin spike).
        let halo_bg_excess = halo_obs - halo_mu0_bg;
        let post_halo_cap = if mat.resolution <= 2_500 {
            0.25 * halo_mu_tether
        } else {
            0.0
        };
        if cfg.filter_spikes
            && halo_frac < 0.1
            && halo_mu_tether >= 3.0
            && halo_bg_excess <= post_halo_cap
        {
            let halo_mu_full = halo_mu_null + halo_mu_tether;
            let z_deficit = (halo_mu_full - halo_obs) / halo_var_full.max(1e-12).sqrt();
            if norm_sf(z_deficit) < 0.01 {
                spikes_rejected += 1;
                excised_spikes.push((a as u32, b as u32, model.mu_bg_stripe(a, b)));
                // Remove the rejected spike's tether contribution so subsequent tethers in this component
                // do not inherit a phantom neighbor halo.
                active_final[idx].f = 0.0;
                for (&pid, e) in active_final[idx].pix_idx.iter().zip(active_final[idx].supp.iter()) {
                    u.tether_mu[pid] = (u.tether_mu[pid] - f_hat * e.unit_mu).max(0.0);
                }
                continue;
            }
        }

        // Per-scale, distance-stratified spatial-correlation Genomic-Control calibrated LRT (`lrt / tau(s_bp)`).
        let s_bp_t = ((b - a) as f64) * (mat.resolution as f64);
        let tau_t = tau_scales[active_final[idx].scale_idx].at_bp(s_bp_t).max(1.0);
        let lrt_cal = lrt / tau_t;
        let p_raw = if support_mu_null >= 15.0 {
            half_chi2_sf(lrt_cal)
        } else {
            let p_sp = nb_weighted_sum_saddlepoint_sf(&sp_w, &sp_mu, &sp_phi, s_obs);
            if tau_t > 1.05 {
                p_sp.max(half_chi2_sf(lrt_cal))
            } else {
                p_sp
            }
        };
        let n_trials = if cfg.multiscale_psf { 11 } else { 9 };
        let p_cal = sidak_adjust(p_raw, n_trials);

        out.push(RawLoopCall {
            bin1: a as u32,
            bin2: b as u32,
            summit_obs,
            summit_mu0,
            support_obs,
            support_mu_null,
            rel_occupancy: f_hat,
            lrt: lrt_cal,
            p_value: p_cal,
            halo_deviance_frac: halo_frac,
            component_tethers: comp_size,
            pre_pedestal_f: pre_pedestal_f_final[idx],
            lp_bp: active_final[idx].lp_bp,
        });
    }

    (out, spikes_rejected, excised_spikes)
}

/// Joint active-set projected Newton-coordinate updates on `f_t >= 0` for all active tethers in a component.
fn fit_active_tethers_nb(
    active: &mut [ActiveTether],
    pix_y: &[f64],
    pix_mu0: &[f64],
    pix_phi: &[f64],
    pix_tether_mu: &mut [f64],
    n_iters: usize,
) {
    for _ in 0..n_iters {
        let mut max_delta = 0.0f64;
        for t in active.iter_mut() {
            let old_f = t.f;
            let mut g = 0.0;
            let mut h = 0.0;
            for (&pid, e) in t.pix_idx.iter().zip(t.supp.iter()) {
                let mu = (pix_mu0[pid] + pix_tether_mu[pid]).max(1e-12);
                let w = 1.0 / (1.0 + pix_phi[pid] * mu);
                g += ((pix_y[pid] - mu) / mu) * w * e.unit_mu;
                h += (w / mu) * e.unit_mu * e.unit_mu;
            }
            if h <= 1e-18 {
                continue;
            }
            // Project to `f >= 0` AFTER damping so `f == 0.0` is reachable in 1–2 steps!
            let step = (g / h).clamp(-10.0 * old_f.max(1.0), 50.0);
            let new_f = (old_f + 0.85 * step).max(0.0);
            let df = new_f - old_f;
            if df.abs() > 0.0 {
                t.f = new_f;
                for (&pid, e) in t.pix_idx.iter().zip(t.supp.iter()) {
                    pix_tether_mu[pid] = (pix_tether_mu[pid] + df * e.unit_mu).max(0.0);
                }
                max_delta = max_delta.max(df.abs());
            }
        }
        if max_delta < 1e-6 {
            break;
        }
    }
}

/// Fit optimal scalar `f >= 0` and return `(f_hat, ll_gain)` for a candidate support against current residuals.
#[allow(clippy::too_many_arguments)]
fn fit_single_tether_gain(
    mat: &BandMatrix,
    model: &Model1D,
    sv_mask: &SvMask,
    supp: &[PsfEntry],
    pix_map: &HashMap<(u32, u32), usize>,
    pix_y: &[f64],
    pix_mu0: &[f64],
    pix_phi: &[f64],
    pix_tether_mu: &[f64],
) -> (f64, f64) {
    let mut vals = Vec::with_capacity(supp.len());
    for e in supp {
        let ei = e.i as usize;
        let ej = e.j as usize;
        if sv_mask.is_flagged(ei, ej) {
            continue;
        }
        let (y, mu_base, phi) = if let Some(&pid) = pix_map.get(&(e.i, e.j)) {
            (pix_y[pid], (pix_mu0[pid] + pix_tether_mu[pid]).max(1e-12), pix_phi[pid])
        } else {
            (mat.get(ei, ej), model.mu_bg_stripe(ei, ej).max(1e-12), model.phi_at(ej - ei))
        };
        vals.push((y, mu_base, phi, e.unit_mu));
    }

    let (mut sum_y, mut sum_m, mut sum_u) = (0.0, 0.0, 0.0);
    for &(y, mu_base, _, u) in &vals {
        sum_y += y;
        sum_m += mu_base;
        sum_u += u;
    }
    let mut f = if sum_u > 1e-12 {
        ((sum_y - sum_m) / sum_u).max(0.0)
    } else {
        0.0
    };
    for _ in 0..5 {
        let mut g = 0.0;
        let mut h = 0.0;
        for &(y, mu_base, phi, u) in &vals {
            let mu = (mu_base + f * u).max(1e-12);
            let w = 1.0 / (1.0 + phi * mu);
            g += ((y - mu) / mu) * w * u;
            h += (w / mu) * u * u;
        }
        if h <= 1e-18 {
            break;
        }
        let lim = 10.0 * f.max(2.5);
        let step = (g / h).clamp(-lim, lim);
        f = (f + 0.85 * step).max(0.0);
    }

    let mut ll_gain = 0.0;
    for &(y, mu_base, phi, u) in &vals {
        ll_gain += nb_loglik_kernel(y, mu_base + f * u, phi) - nb_loglik_kernel(y, mu_base, phi);
    }
    if ll_gain <= 0.0 {
        return (0.0, 0.0);
    }
    (f, ll_gain)
}

/// Compute strictly-negative, two-sided fixed-prior ridge-shrunk diagonal insulation valley depth
/// per edge `k` from a `DiamondInsulation` profile and tether-subtracted diamond counts `obs_res`.
fn compute_valley_eb_from_obs(ins: &DiamondInsulation, obs_res: &[f64]) -> Vec<f64> {
    let n_edges = obs_res.len();
    let mut log2_res = vec![f64::NAN; n_edges];
    for k in ins.w_bins..n_edges.saturating_sub(ins.w_bins) {
        if ins.area_d[k] * 2 >= ins.max_area && ins.exp_d[k] >= 5.0 {
            let oe = (obs_res[k] + 1.0) / (ins.exp_d[k] + 1.0);
            log2_res[k] = oe.ln() / std::f64::consts::LN_2;
        }
    }

    let inv_ln2_sq = 1.0 / (std::f64::consts::LN_2 * std::f64::consts::LN_2);
    let r_flank = ins.w_bins;
    let mut out_v = vec![0.0f64; n_edges];
    for k in ins.w_bins..n_edges.saturating_sub(ins.w_bins) {
        let sk = log2_res[k];
        if !sk.is_finite() || sk >= 0.0 {
            continue;
        }
        let mut max_left = sk;
        for l in (k.saturating_sub(r_flank)..k).rev() {
            let v = log2_res[l];
            if !v.is_finite() || v < sk {
                break;
            }
            if v > max_left {
                max_left = v;
            }
        }
        let mut max_right = sk;
        let r_hi = (k + r_flank).min(n_edges - 1);
        for &v in &log2_res[(k + 1)..=r_hi] {
            if !v.is_finite() || v < sk {
                break;
            }
            if v > max_right {
                max_right = v;
            }
        }
        let left_rise = (max_left - sk).max(0.0);
        let right_rise = (max_right - sk).max(0.0);
        let d_raw = (-sk).min(left_rise.min(right_rise));
        if d_raw > 0.0 {
            let var_k =
                (1.0 / (obs_res[k] + 1.0) + 1.0 / (ins.exp_d[k] + 1.0)) * inv_ln2_sq + 0.02;
            out_v[k] = d_raw * (0.25 / (0.25 + var_k));
        }
    }
    out_v
}

type NeighborPsfMap = HashMap<(u32, u32), f64>;

/// Compute a heuristic, summit-disjoint extrusion-context score `pi_ext in [0, 1]`
/// for focal loop `(a, b)` combining four non-summit signatures via fixed-prior ridge shrinkage:
/// 1. 1D convergent barrier, L1 directional stripe collision, and deduplicated geometric-mean
///    anchor barrier/insulation-valley strength (`max(p_tau_tot, p_ins_valley)` per anchor).
/// 2. Fixed-prior shrunk 2D TAD-corner quadrant insulation step (`O/E(LL)` vs `UL`/`LR`).
/// 3. Fixed-prior shrunk anchor-matched inward-vs-outward extrusion arm asymmetry.
/// 4. Summit-disjoint near-field (`1 <= L1 <= r_nf`) `poly_rate`-normalized, neighbor-subtracted
///    inward-vs-outward corner asymmetry (active even on short `< 20 kb` loops).
#[allow(clippy::too_many_arguments)]
fn compute_extrusion_fraction(
    mat: &BandMatrix,
    mask: &BinMask,
    model: &Model1D,
    a: usize,
    b: usize,
    max_d: usize,
    psf_cfg: &PolymerPsfConfig,
    nb_maps: Option<(&[Option<NeighborPsfMap>], &[usize])>,
    valley_eb: Option<&[f64]>,
) -> f64 {
    if b <= a || b >= mat.n_bins {
        return 0.0;
    }
    let res = mat.resolution.max(1);
    let d_bins = b - a;
    let s_bp = (d_bins as f64) * (res as f64);

    // 1. 1D convergent barrier + L1 directional stripe collision + deduplicated geometric-mean
    //    anchor barrier/insulation-valley strength (`max(p_tau_tot, p_ins_valley)` per anchor).
    let (x_bb, x_sb, p_a_tot, p_b_tot, la_lo, la_hi, rb_lo, rb_hi) =
        model.extrusion_corner_features_full(a, b);
    let (p_a_eff, p_b_eff) = if let Some(val) = valley_eb {
        let n_v = val.len();
        let d_a = if la_lo < la_hi.min(n_v) {
            val[la_lo..la_hi.min(n_v)]
                .iter()
                .copied()
                .fold(0.0f64, f64::max)
        } else {
            0.0
        };
        let d_b = if rb_lo < rb_hi.min(n_v) {
            val[rb_lo..rb_hi.min(n_v)]
                .iter()
                .copied()
                .fold(0.0f64, f64::max)
        } else {
            0.0
        };
        let p_ins_a = 1.0 - (-1.5 * d_a).exp();
        let p_ins_b = 1.0 - (-1.5 * d_b).exp();
        (p_a_tot.max(p_ins_a), p_b_tot.max(p_ins_b))
    } else {
        (p_a_tot, p_b_tot)
    };
    let x_bar_eff = (p_a_eff * p_b_eff).max(0.0).sqrt();
    let e_1d = 2.0 * x_bb + 2.5 * x_sb + 1.1 * x_bar_eff;

    // 2. Local 2D TAD-corner quadrant insulation step (only when loop span >= 20 kb so quadrants are disjoint),
    //    using signed empirical-Bayes shrinkage (eliminating `-1.5 * se` zero-clamping ties).
    let r_excl = psf_taper_radius_bins(s_bp, res, psf_cfg).max(1) + 1;
    let q_bins = ((35_000u64 / res) as usize)
        .clamp(2, 40)
        .min(d_bins.saturating_sub(2 * r_excl) / 2);
    let mut s_corner = 0.0f64;
    if s_bp >= 20_000.0 && q_bins >= 2 && a >= r_excl + q_bins && b + r_excl + q_bins < mat.n_bins {
        // Compute compartment-corrected `(obs, exp, sum_phi_mu2)` in box `[i0..i1) x [j0..j1)`
        // summing 100% of sparse CSR nonzeros for `obs` and exact (or valid-grid area-weighted)
        // `vi * vj * model.poly_rate(ri, rj)` for the smooth `exp` / NB overdispersion denominator.
        let box_oe = |i0: usize, i1: usize, j0: usize, j1: usize| -> (f64, f64, f64) {
            let mut obs = 0.0f64;
            let mut valid_rows: Vec<usize> = Vec::with_capacity(i1 - i0);
            for ri in i0..i1 {
                if !mask.valid[ri] || model.v[ri] <= 0.0 {
                    continue;
                }
                valid_rows.push(ri);
                let (cols, cnts) = mat.row_slice(ri);
                let mut p = cols.partition_point(|&c| (c as usize) < j0);
                while p < cols.len() {
                    let rj = cols[p] as usize;
                    if rj >= j1 {
                        break;
                    }
                    if rj > ri
                        && rj - ri >= model.ignore_diags
                        && rj - ri <= max_d
                        && mask.valid[rj]
                        && model.v[rj] > 0.0
                    {
                        obs += cnts[p] as f64;
                    }
                    p += 1;
                }
            }
            if valid_rows.is_empty() {
                return (obs, 0.0, 0.0);
            }
            let mut valid_cols: Vec<usize> = Vec::with_capacity(j1 - j0);
            for rj in j0..j1 {
                if mask.valid[rj] && model.v[rj] > 0.0 {
                    valid_cols.push(rj);
                }
            }
            if valid_cols.is_empty() {
                return (obs, 0.0, 0.0);
            }
            let mut exp = 0.0f64;
            let mut sum_phi_mu2 = 0.0f64;
            for &ri in &valid_rows {
                let vi = model.v[ri];
                for &rj in &valid_cols {
                    if rj > ri && rj - ri >= model.ignore_diags && rj - ri <= max_d {
                        let d = rj - ri;
                        let mu = vi * model.v[rj] * model.poly_rate(ri, rj).max(1e-12);
                        exp += mu;
                        sum_phi_mu2 += model.phi_at(d) * mu * mu;
                    }
                }
            }
            (obs, exp, sum_phi_mu2)
        };
        let (ll_y, ll_e, ll_pm2) =
            box_oe(a + r_excl, a + r_excl + q_bins, b - r_excl - q_bins, b - r_excl);
        let (ul_y, ul_e, ul_pm2) =
            box_oe(a - r_excl - q_bins, a - r_excl, b - r_excl - q_bins, b - r_excl);
        let (lr_y, lr_e, lr_pm2) =
            box_oe(a + r_excl, a + r_excl + q_bins, b + r_excl, b + r_excl + q_bins);
        if ll_e >= 2.0 && (ul_e + lr_e) >= 4.0 {
            let r_ll = (ll_y + 1.0) / (ll_e + 1.0);
            let cross_y = ul_y + lr_y;
            let cross_e = ul_e + lr_e;
            let r_cross = (cross_y + 2.0) / (cross_e + 2.0);
            let log_step = (r_ll / r_cross.max(1e-9)).ln();
            // Scale-consistent NB delta-method SE: Var(ln(Y+c)) ≈ 1/(y+c) + sum(phi*mu^2)/(e+c)^2.
            let var_ll = 1.0 / (ll_y + 1.0) + ll_pm2 / ((ll_e + 1.0) * (ll_e + 1.0));
            let var_cross =
                1.0 / (cross_y + 2.0) + (ul_pm2 + lr_pm2) / ((cross_e + 2.0) * (cross_e + 2.0));
            let var_tot = var_ll + var_cross;
            s_corner = (log_step * (0.25 / (0.25 + var_tot))).clamp(-1.5, 2.5);
        }
    }

    // 3. Anchor-matched inward-vs-outward extrusion arm asymmetry along `[a ± w_arm]` and `[b ± w_arm]`
    //    over identical genomic distance range `[d_lo ..= d_hi]` (canceling anchor visibility `v_a`, `v_b`!),
    //    using 100% of sparse CSR nonzeros via fused lockstep row-outer scans and `poly_rate`.
    let mut s_inward = 0.0f64;
    let d_lo_min = model.ignore_diags + 1;
    let d_lo = ((10_000u64 / res) as usize).clamp(d_lo_min, 20usize.max(d_lo_min));
    let d_hi = ((150_000u64 / res) as usize)
        .min(d_bins.saturating_sub(r_excl + 2))
        .min(max_d)
        .min(a)
        .min(mat.n_bins.saturating_sub(1 + b));
    if d_hi >= d_lo + 4 {
        let w_arm = ((4_000u64 / res) as usize).clamp(0, 4);
        let n_bins = mat.n_bins;

        // Rightward arm from anchor rows `[anch_lo ..= anch_hi]` to `rj in [ri + d_lo ..= ri + d_hi]`.
        let scan_right_arm = |anch_lo: usize, anch_hi: usize| -> (f64, f64, f64) {
            let mut y_sum = 0.0f64;
            let mut e_sum = 0.0f64;
            let mut pm2_sum = 0.0f64;
            for ri in anch_lo..=anch_hi {
                let vi = model.v[ri];
                if !mask.valid[ri] || vi <= 0.0 {
                    continue;
                }
                let j_lo = ri + d_lo;
                let j_hi = (ri + d_hi).min(n_bins - 1);
                if j_lo > j_hi {
                    continue;
                }
                // Fused lockstep CSR + dense scan so `poly_rate` is evaluated only once per valid pixel.
                let (cols, cnts) = mat.row_slice(ri);
                let mut p = cols.partition_point(|&c| (c as usize) < j_lo);
                for rj in j_lo..=j_hi {
                    while p < cols.len() && (cols[p] as usize) < rj {
                        p += 1;
                    }
                    let y = if p < cols.len() && (cols[p] as usize) == rj {
                        let v = cnts[p] as f64;
                        p += 1;
                        v
                    } else {
                        0.0
                    };
                    let vj = model.v[rj];
                    if mask.valid[rj] && vj > 0.0 {
                        let e = vi * vj * model.poly_rate(ri, rj).max(1e-12);
                        if y > 0.0 {
                            y_sum += y.min(4.0 * e + 2.0);
                        }
                        e_sum += e;
                        pm2_sum += model.phi_at(rj - ri) * e * e;
                    }
                }
            }
            (y_sum, e_sum, pm2_sum)
        };

        // Leftward arm into anchor columns `[anch_lo ..= anch_hi]` from `ri = cj - d` (`d in d_lo..=d_hi`),
        // scanned row-outer with fused lockstep CSR pointer (`1` binary search per row -> `9×` fewer lookups).
        let scan_left_arm = |anch_lo: usize, anch_hi: usize| -> (f64, f64, f64) {
            let mut y_sum = 0.0f64;
            let mut e_sum = 0.0f64;
            let mut pm2_sum = 0.0f64;
            let r_lo = anch_lo.saturating_sub(d_hi);
            let r_hi = anch_hi.saturating_sub(d_lo);
            for ri in r_lo..=r_hi {
                let vi = model.v[ri];
                if !mask.valid[ri] || vi <= 0.0 {
                    continue;
                }
                let col_lo = anch_lo.max(ri + d_lo);
                let col_hi = anch_hi.min(ri + d_hi);
                if col_lo > col_hi {
                    continue;
                }
                let (cols, cnts) = mat.row_slice(ri);
                let mut p = cols.partition_point(|&c| (c as usize) < col_lo);
                for rj in col_lo..=col_hi {
                    while p < cols.len() && (cols[p] as usize) < rj {
                        p += 1;
                    }
                    let y = if p < cols.len() && (cols[p] as usize) == rj {
                        let v = cnts[p] as f64;
                        p += 1;
                        v
                    } else {
                        0.0
                    };
                    let vj = model.v[rj];
                    if mask.valid[rj] && vj > 0.0 {
                        let e = vi * vj * model.poly_rate(ri, rj).max(1e-12);
                        if y > 0.0 {
                            y_sum += y.min(4.0 * e + 2.0);
                        }
                        e_sum += e;
                        pm2_sum += model.phi_at(rj - ri) * e * e;
                    }
                }
            }
            (y_sum, e_sum, pm2_sum)
        };

        let a_lo = a.saturating_sub(w_arm);
        let a_hi = (a + w_arm).min(n_bins - 1);
        let b_lo = b.saturating_sub(w_arm);
        let b_hi = (b + w_arm).min(n_bins - 1);

        let (in_a_y, in_a_e, in_a_pm2) = scan_right_arm(a_lo, a_hi);
        let (out_a_y, out_a_e, out_a_pm2) = scan_left_arm(a_lo, a_hi);
        let (in_b_y, in_b_e, in_b_pm2) = scan_left_arm(b_lo, b_hi);
        let (out_b_y, out_b_e, out_b_pm2) = scan_right_arm(b_lo, b_hi);

        if in_a_e >= 2.0 && out_a_e >= 2.0 && in_b_e >= 2.0 && out_b_e >= 2.0 {
            let la = (((in_a_y + 1.0) / (in_a_e + 1.0)) / ((out_a_y + 1.0) / (out_a_e + 1.0))).ln();
            let lb = (((in_b_y + 1.0) / (in_b_e + 1.0)) / ((out_b_y + 1.0) / (out_b_e + 1.0))).ln();
            let sum_l = la + lb;
            let var_sum = (1.0 / (in_a_y + 1.0) + in_a_pm2 / ((in_a_e + 1.0) * (in_a_e + 1.0)))
                + (1.0 / (out_a_y + 1.0) + out_a_pm2 / ((out_a_e + 1.0) * (out_a_e + 1.0)))
                + (1.0 / (in_b_y + 1.0) + in_b_pm2 / ((in_b_e + 1.0) * (in_b_e + 1.0)))
                + (1.0 / (out_b_y + 1.0) + out_b_pm2 / ((out_b_e + 1.0) * (out_b_e + 1.0)));
            s_inward = (sum_l * (0.36 / (0.36 + var_sum))).clamp(-1.5, 2.5);
        }
    }

    // 4. Summit-disjoint near-field (`1 <= L1 <= r_nf`) inward-corner (`di >= 0, dj <= 0`) vs outward
    //    (`di <= 0, dj >= 0`) `poly_rate`-normalized, neighbor-subtracted asymmetry: captures L-shaped
    //    extrusion corners even on short (`< 20 kb`) or sparse loops while remaining 0 on A/B corners.
    let mut s_near = 0.0f64;
    let r_nf = (psf_taper_radius_bins(s_bp, res, psf_cfg) + 2)
        .clamp(2, 8)
        .min((d_bins / 2).max(1));
    let nf_i_lo = a.saturating_sub(r_nf);
    let nf_i_hi = (a + r_nf).min(mat.n_bins - 1);
    let nf_j_lo = b.saturating_sub(r_nf);
    let nf_j_hi = (b + r_nf).min(mat.n_bins - 1);
    let mut nf_in_y = 0.0f64;
    let mut nf_in_e = 0.0f64;
    let mut nf_in_pm2 = 0.0f64;
    let mut nf_out_y = 0.0f64;
    let mut nf_out_e = 0.0f64;
    let mut nf_out_pm2 = 0.0f64;
    for ri in nf_i_lo..=nf_i_hi {
        let vi = model.v[ri];
        if !mask.valid[ri] || vi <= 0.0 {
            continue;
        }
        let di = ri as isize - a as isize;
        let dr = di.unsigned_abs();
        let (cols, cnts) = mat.row_slice(ri);
        let mut p = cols.partition_point(|&c| (c as usize) < nf_j_lo);
        for rj in nf_j_lo..=nf_j_hi {
            while p < cols.len() && (cols[p] as usize) < rj {
                p += 1;
            }
            let raw_y = if p < cols.len() && (cols[p] as usize) == rj {
                let v = cnts[p] as f64;
                p += 1;
                v
            } else {
                0.0
            };
            let dj = rj as isize - b as isize;
            let dc = dj.unsigned_abs();
            let l1 = dr + dc;
            if l1 == 0 || l1 > r_nf {
                continue;
            }
            let is_in = di >= 0 && dj <= 0;
            let is_out = di <= 0 && dj >= 0;
            if !is_in && !is_out {
                continue;
            }
            if rj <= ri
                || rj - ri < model.ignore_diags
                || rj - ri > max_d
                || !mask.valid[rj]
                || model.v[rj] <= 0.0
            {
                continue;
            }
            let e = vi * model.v[rj] * model.poly_rate(ri, rj).max(1e-12);
            let mut nb_mu = 0.0f64;
            if let Some((surv_supps, nb_ids)) = nb_maps {
                for &nb in nb_ids {
                    if let Some(ref mp) = surv_supps[nb]
                        && let Some(&v) = mp.get(&(ri as u32, rj as u32))
                    {
                        nb_mu += v;
                    }
                }
            }
            let y_use = (raw_y - nb_mu).max(0.0).min(4.0 * e + 2.0);
            let pm2 = model.phi_at(rj - ri) * e * e;
            if is_in {
                nf_in_y += y_use;
                nf_in_e += e;
                nf_in_pm2 += pm2;
            } else {
                nf_out_y += y_use;
                nf_out_e += e;
                nf_out_pm2 += pm2;
            }
        }
    }
    if nf_in_e >= 1.5 && nf_out_e >= 1.5 {
        let log_nf = (((nf_in_y + 1.0) / (nf_in_e + 1.0))
            / ((nf_out_y + 1.0) / (nf_out_e + 1.0)))
        .ln();
        let var_nf = (1.0 / (nf_in_y + 1.0) + nf_in_pm2 / ((nf_in_e + 1.0) * (nf_in_e + 1.0)))
            + (1.0 / (nf_out_y + 1.0) + nf_out_pm2 / ((nf_out_e + 1.0) * (nf_out_e + 1.0)));
        s_near = (log_nf * (0.25 / (0.25 + var_nf))).clamp(-1.5, 2.5);
    }

    // Smooth calibrated logistic mapping: neutral / pure A-B corners map to ~0.04 (< 0.05),
    // anti-extrusion loops rank strictly lower (~0.01), and extruded TAD/CTCF corners approach 1.0.
    let logit = -3.2 + 1.6 * e_1d + 2.2 * s_corner + 1.4 * s_inward + 1.2 * s_near;
    (1.0 / (1.0 + (-logit).exp())).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix::ChromBundle;
    use crate::model1d::{Model1DConfig, fit_model_1d};
    use crate::psf::rouse_bridge_raw;

    #[test]
    fn omp_unmasks_clustered_ep_microcompartments_and_rejects_1bin_technical_spike() {
        // 120 bins at 1 kb (`120 kb` locus):
        // - Two tightly spaced clustered E-P loops separated by only 4 kb: `(30, 60)` and `(34, 60)`!
        //   (In standard HiCCUPS `w = 7`, `(30, 60)` sits right inside `(34, 60)`'s Donut & Vertical strip!)
        // - One unphysical 1-bin technical spike at `(80, 105)` with `Y = 80` and zero flanking halo!
        let n = 120usize;
        let max_d = 60usize;
        let psf_cfg = PolymerPsfConfig::default();

        // Simple deterministic Poisson sampler (Knuth / normal approx for large lambda).
        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        let mut next_u = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            ((rng >> 11) as f64) / ((1u64 << 53) as f64)
        };
        let mut sample_pois = |lam: f64| -> f64 {
            if lam <= 0.0 {
                return 0.0;
            }
            if lam < 30.0 {
                let l = (-lam).exp();
                let mut k = 0usize;
                let mut p = 1.0;
                loop {
                    k += 1;
                    p *= next_u().max(1e-15);
                    if p <= l {
                        return (k - 1) as f64;
                    }
                }
            } else {
                // Box-Muller normal approx for `lam >= 30`.
                let u1 = next_u().max(1e-15);
                let u2 = next_u();
                let z = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
                (lam + lam.sqrt() * z).round().max(0.0)
            }
        };

        let r1 = psf_taper_radius_bins(30_000.0, 1_000, &psf_cfg);
        let r2 = psf_taper_radius_bins(26_000.0, 1_000, &psf_cfg);
        let peak1 = rouse_bridge_raw(30, 60, 30, 60, 1_000, 1.2, &psf_cfg);
        let peak2 = rouse_bridge_raw(34, 60, 34, 60, 1_000, 1.2, &psf_cfg);
        let mut triplets = Vec::new();
        for i in 0..n {
            for j in (i + 1)..=(i + max_d).min(n - 1) {
                let d = (j - i) as f64;
                let mut mu = 40.0 * d.powf(-1.15);
                let l1_1 = i.abs_diff(30) + j.abs_diff(60);
                if l1_1 <= r1 {
                    let taper = 0.5 * (1.0 + (std::f64::consts::PI * (l1_1 as f64) / ((r1 + 1) as f64)).cos());
                    let psi = rouse_bridge_raw(30, 60, i, j, 1_000, 1.2, &psf_cfg) / peak1 * taper;
                    mu += 28.0 * psi;
                }
                let l1_2 = i.abs_diff(34) + j.abs_diff(60);
                if l1_2 <= r2 {
                    let taper = 0.5 * (1.0 + (std::f64::consts::PI * (l1_2 as f64) / ((r2 + 1) as f64)).cos());
                    let psi = rouse_bridge_raw(34, 60, i, j, 1_000, 1.2, &psf_cfg) / peak2 * taper;
                    mu += 25.0 * psi;
                }
                let mut y = sample_pois(mu);
                // Inject pure 1-bin technical spike at `(80, 105)` with ZERO flanking halo excess!
                if i == 80 && j == 105 {
                    y += 80.0;
                }
                if y > 0.0 {
                    triplets.push((i as u32, j as u32, y as f32));
                }
            }
        }

        let mat = BandMatrix::from_triplets("chrMicro".into(), (n as u64) * 1_000, 1_000, n, max_d, &triplets);
        let mask = BinMask::from_valid(vec![true; n], 1_000);
        let bundle = ChromBundle {
            matrix: mat,
            mask,
            coarse_cis: None,
        };
        let m = fit_model_1d(&bundle, &Model1DConfig::default());
        let out = deconvolve_chrom(&bundle.matrix, &bundle.mask, &m, &DeconvolveConfig::default());

        let has_loop1 = out
            .loops
            .iter()
            .any(|l| (l.bin1 as usize).abs_diff(30) <= 1 && (l.bin2 as usize).abs_diff(60) <= 1);
        let has_loop2 = out
            .loops
            .iter()
            .any(|l| (l.bin1 as usize).abs_diff(34) <= 1 && (l.bin2 as usize).abs_diff(60) <= 1);
        let has_spike = out
            .loops
            .iter()
            .any(|l| (l.bin1 as usize).abs_diff(80) <= 1 && (l.bin2 as usize).abs_diff(105) <= 1);

        assert!(has_loop1, "missed E-P loop (30, 60); loops={:?}", out.loops);
        assert!(has_loop2, "missed clustered E-P loop (34, 60); loops={:?}", out.loops);
        assert!(!has_spike, "1-bin technical spike (80, 105) should have been rejected!");
        assert!(out.n_spikes_rejected >= 1, "expected >= 1 spike rejected");
    }

    #[test]
    fn extrusion_fraction_is_invariant_to_ab_compartment_corners_but_detects_tad_corners() {
        // 300 bins at 1 kb: A compartment [100..200) with c = +1, B outside with c = -1, kappa1 = 0.55.
        let n = 300usize;
        let max_d = 180usize;
        let res = 1_000u64;
        let kappa1 = 0.55f64;
        let c: Vec<f64> = (0..n).map(|i| if (100..200).contains(&i) { 1.0 } else { -1.0 }).collect();

        let make_model = |mat: BandMatrix| {
            let mask = BinMask::from_valid(vec![true; n], res);
            let bundle = ChromBundle {
                matrix: mat,
                mask,
                coarse_cis: None,
            };
            let mut m = fit_model_1d(&bundle, &Model1DConfig::default());
            m.c = c.clone();
            m.kappa1 = kappa1;
            m.tau_left.fill(0.0);
            m.tau_right.fill(0.0);
            m.gamma_right.fill(0.0);
            m.gamma_left.fill(0.0);
            m.refresh_caches();
            for d in 1..=max_d {
                m.p0[d] = 200.0 * (d as f64).powf(-1.1);
                m.dp1[d] = 0.0;
                m.phi[d] = 0.05;
            }
            m.v.fill(1.0);
            (bundle, m)
        };

        // 1. Pure A/B compartment block (NO TAD barriers, NO stripes) -> compartment-corrected pi_ext ~ 0.
        let mut comp_trips = Vec::new();
        for i in 0..n {
            for j in (i + 1)..=(i + max_d).min(n - 1) {
                let d = (j - i) as f64;
                let mu = 200.0 * d.powf(-1.1) * (kappa1 * c[i] * c[j]).exp();
                if mu > 0.0 {
                    comp_trips.push((i as u32, j as u32, mu as f32));
                }
            }
        }
        let mat_comp = BandMatrix::from_triplets("chrComp".into(), (n as u64) * res, res, n, max_d, &comp_trips);
        let (b_comp, m_comp) = make_model(mat_comp);
        let ins_comp = compute_diamond_insulation(&b_comp.matrix, &b_comp.mask, &m_comp)
            .expect("expected valid diamond insulation on 300-bin chrComp");
        let val_comp = compute_valley_eb_from_obs(&ins_comp, &ins_comp.obs_d);
        assert!(
            val_comp.iter().all(|&v| v < 1e-6),
            "pure A/B compartment switch must yield zero valley_eb after poly_rate normalization"
        );
        let pi_comp = compute_extrusion_fraction(
            &b_comp.matrix,
            &b_comp.mask,
            &m_comp,
            100,
            199,
            max_d,
            &PolymerPsfConfig::default(),
            None,
            Some(&val_comp),
        );
        assert!(
            pi_comp < 0.05,
            "pure A/B compartment corner should have pi_ext ~ 0 after poly_rate correction, got {pi_comp:.3}"
        );

        // 2. True TAD insulation step (3x drop across boundaries 100 and 199, flat compartment c = 0) -> high pi_ext.
        let mut tad_trips = Vec::new();
        for i in 0..n {
            for j in (i + 1)..=(i + max_d).min(n - 1) {
                let d = (j - i) as f64;
                let in_i = (100..=199).contains(&i);
                let in_j = (100..=199).contains(&j);
                let ins = if in_i == in_j { 1.0 } else { 0.30 };
                let mu = 200.0 * d.powf(-1.1) * ins;
                if mu > 0.0 {
                    tad_trips.push((i as u32, j as u32, mu as f32));
                }
            }
        }
        let mat_tad = BandMatrix::from_triplets("chrTad".into(), (n as u64) * res, res, n, max_d, &tad_trips);
        let (b_tad, mut m_tad) = make_model(mat_tad);
        m_tad.c.fill(0.0);
        m_tad.kappa1 = 0.0;
        let ins_tad = compute_diamond_insulation(&b_tad.matrix, &b_tad.mask, &m_tad)
            .expect("expected valid diamond insulation on 300-bin chrTad");
        let val_tad = compute_valley_eb_from_obs(&ins_tad, &ins_tad.obs_d);
        assert!(
            val_tad[99] > 0.3 && val_tad[199] > 0.3,
            "true TAD walls should register strong valley_eb even with tau=0, got ({:.3}, {:.3})",
            val_tad[99],
            val_tad[199]
        );
        let pi_tad = compute_extrusion_fraction(
            &b_tad.matrix,
            &b_tad.mask,
            &m_tad,
            100,
            199,
            max_d,
            &PolymerPsfConfig::default(),
            None,
            Some(&val_tad),
        );
        assert!(
            pi_tad > 0.45,
            "true insulated TAD corner should produce strong pi_ext > 0.45, got {pi_tad:.3}"
        );

        // 3. Neighbor-tether subtraction (`nb_maps: Some(...)`) prevents an adjacent inward E-P dot
        //    from inflating `pi_ext` on a short (< 20 kb) neutral affinity loop!
        let mut nb_trips = Vec::new();
        for i in 0..n {
            for j in (i + 1)..=(i + max_d).min(n - 1) {
                let d = (j - i) as f64;
                let mut mu = 120.0 * d.powf(-1.1);
                // Inject a strong neighbor E-P tether strictly inside `(100, 114)` at `(102, 112)`.
                if i.abs_diff(102) + j.abs_diff(112) <= 2 {
                    mu += 200.0;
                }
                nb_trips.push((i as u32, j as u32, mu as f32));
            }
        }
        let mat_nb = BandMatrix::from_triplets("chrNb".into(), (n as u64) * res, res, n, max_d, &nb_trips);
        let (b_nb, mut m_nb) = make_model(mat_nb);
        m_nb.c.fill(0.0);
        m_nb.kappa1 = 0.0;
        let mut nb_mp = HashMap::new();
        for ri in 100u32..=104 {
            for rj in 110u32..=114 {
                if ri.abs_diff(102) + rj.abs_diff(112) <= 2 {
                    nb_mp.insert((ri, rj), 200.0);
                }
            }
        }
        let surv_supps = vec![Some(nb_mp)];
        let nb_ids = vec![0usize];
        let pi_raw = compute_extrusion_fraction(
            &b_nb.matrix,
            &b_nb.mask,
            &m_nb,
            100,
            114,
            max_d,
            &PolymerPsfConfig::default(),
            None,
            None,
        );
        let pi_sub = compute_extrusion_fraction(
            &b_nb.matrix,
            &b_nb.mask,
            &m_nb,
            100,
            114,
            max_d,
            &PolymerPsfConfig::default(),
            Some((&surv_supps, &nb_ids)),
            None,
        );
        assert!(
            pi_sub < pi_raw && pi_sub < 0.08,
            "neighbor subtraction should remove inward E-P inflation: pi_raw={pi_raw:.3} pi_sub={pi_sub:.3}"
        );

        // 4. Short (25 kb) bright pure E-P loop inside a 50 kb diamond (`deconvolve_chrom` end-to-end):
        //    tether-subtracted `valley_eb` must NOT produce a positive-dome sign leak (`pi_ext < 0.10`).
        let n_ep = 200usize;
        let max_d_ep = 120usize;
        let psf_ep = PolymerPsfConfig::default();
        let r_ep = psf_taper_radius_bins(25_000.0, 1_000, &psf_ep);
        let pk_ep = rouse_bridge_raw(80, 105, 80, 105, 1_000, 1.15, &psf_ep);
        let mut ep_trips = Vec::new();
        for i in 0..n_ep {
            for j in (i + 1)..=(i + max_d_ep).min(n_ep - 1) {
                let d = (j - i) as f64;
                let mut mu = 120.0 * d.powf(-1.1);
                let l1 = i.abs_diff(80) + j.abs_diff(105);
                if l1 <= r_ep {
                    let taper =
                        0.5 * (1.0 + (std::f64::consts::PI * (l1 as f64) / ((r_ep + 1) as f64)).cos());
                    let psi = rouse_bridge_raw(80, 105, i, j, 1_000, 1.15, &psf_ep) / pk_ep * taper;
                    mu += 250.0 * psi;
                }
                ep_trips.push((i as u32, j as u32, mu.round() as f32));
            }
        }
        let mat_ep = BandMatrix::from_triplets("chrEpShort".into(), (n_ep as u64) * 1_000, 1_000, n_ep, max_d_ep, &ep_trips);
        let mask_ep = BinMask::from_valid(vec![true; n_ep], 1_000);
        let b_ep = ChromBundle {
            matrix: mat_ep,
            mask: mask_ep,
            coarse_cis: None,
        };
        let m_ep = fit_model_1d(&b_ep, &Model1DConfig::default());
        let out_ep = deconvolve_chrom(&b_ep.matrix, &b_ep.mask, &m_ep, &DeconvolveConfig::default());
        let ep_hit = out_ep
            .loops
            .iter()
            .find(|l| (l.bin1 as usize).abs_diff(80) <= 1 && (l.bin2 as usize).abs_diff(105) <= 1)
            .expect("expected bright 25 kb E-P loop to be called");
        assert!(
            ep_hit.extrusion_fraction < 0.10,
            "short 25 kb pure E-P loop must not suffer positive-dome sign leak, got pi_ext={:.3}",
            ep_hit.extrusion_fraction
        );
    }

    #[test]
    fn detect_sv_blocks_flags_macroscopic_rearrangement_and_ignores_isolated_loop() {
        // 1200 bins at 5 kb (= 6 Mb -> 120 coarse 50-kb blocks) so the SV occupies only ~2% of the diagonal.
        let n = 1_200usize;
        let res = 5_000u64;
        let max_d = 350usize;
        let mut trips = Vec::new();
        for i in 0..n {
            for j in (i + 2)..=(i + max_d).min(n - 1) {
                let d = (j - i) as f64;
                let mut mu = 250.0 * (d / 2.0).powf(-1.0);
                // Macroscopic detached SV inversion block: 4x2 contiguous 50 kb blocks (`200 kb × 100 kb`)
                // at `[50..90) × [280..300)` (`1.15 Mb` separation) with 25x excess (`fold ~ 11.5 >> 6.0`)!
                if (50..90).contains(&i) && (280..300).contains(&j) {
                    mu *= 25.0;
                }
                // Isolated strong CTCF loop at `(150, 210)` (`300 kb`, `3×3` patch only) -> must NOT be quarantined!
                if i.abs_diff(150) <= 1 && j.abs_diff(210) <= 1 {
                    mu += 80.0;
                }
                if mu > 0.0 {
                    trips.push((i as u32, j as u32, mu as f32));
                }
            }
        }
        let mat = BandMatrix::from_triplets("chrSV".into(), (n as u64) * res, res, n, max_d, &trips);
        let mask = BinMask::from_valid(vec![true; n], res);
        let bundle = ChromBundle {
            matrix: mat,
            mask,
            coarse_cis: None,
        };
        let m = fit_model_1d(&bundle, &Model1DConfig::default());
        let (sv_mask, sv_cands) = detect_sv_blocks(&bundle.matrix, &bundle.mask, &m, max_d);
        assert!(
            !sv_cands.is_empty(),
            "expected macroscopic 200 kb × 100 kb SV block to be quarantined"
        );
        assert!(
            sv_mask.is_flagged(65, 285),
            "interior of SV rearrangement block (65, 285) must be flagged"
        );
        assert!(
            !sv_mask.is_flagged(150, 210),
            "isolated focal CTCF loop (150, 210) must NOT be quarantined as SV"
        );
    }

    #[test]
    fn abs_loop_prob_is_invariant_across_distance_and_resolution() {
        // Construct an identical continuous physical contact map at 1 kb, 2 kb, and 5 kb with two
        // focal Gaussian loops of IDENTICAL total excess counts (`E_tot = 400`) at 40 kb and 160 kb!
        let len_bp = 400_000u64;
        let alpha = 1.15f64;
        let rho_bg = |s_bp: f64| -> f64 { 2.0e-5 * (s_bp / 5_000.0).powf(-alpha) };
        let sigma_bp = 2_200.0f64;

        let run_res = |res: u64| -> (f64, f64) {
            let n = (len_bp / res) as usize;
            let max_d = (250_000 / res) as usize;
            let res_f = res as f64;
            // Align centers to bin midpoints across 1 kb and 5 kb so 5 kb doesn't straddle a 4-way corner.
            let loop_centers = [(82_500.0f64, 122_500.0f64), (182_500.0f64, 342_500.0f64)];
            // Precompute discrete Gaussian normalization per loop inside Euclidean `R_able = 5 kb` so total
            // injected excess is identically `400.0` counts inside `B(a, b; 5 kb)` at every resolution!
            let mut norms = [0.0f64; 2];
            for (li, &(ca, cb)) in loop_centers.iter().enumerate() {
                let mut s = 0.0;
                for i in 0..n {
                    let xi = (i as f64 + 0.5) * res_f;
                    let di = xi - ca;
                    if di.abs() > 5_000.0 {
                        continue;
                    }
                    for j in (i + 2)..=(i + max_d).min(n - 1) {
                        let xj = (j as f64 + 0.5) * res_f;
                        let dj = xj - cb;
                        if di * di + dj * dj > 25_000_000.0 {
                            continue;
                        }
                        s += (-(di * di + dj * dj) / (2.0 * sigma_bp * sigma_bp)).exp();
                    }
                }
                norms[li] = s.max(1e-12);
            }

            let mut trips = Vec::new();
            for i in 0..n {
                let xi = (i as f64 + 0.5) * res_f;
                for j in (i + 1)..=(i + max_d).min(n - 1) {
                    let xj = (j as f64 + 0.5) * res_f;
                    let s_bp = ((j - i) as f64) * res_f;
                    let mut mu = rho_bg(s_bp) * res_f * res_f;
                    for (li, &(ca, cb)) in loop_centers.iter().enumerate() {
                        let di = xi - ca;
                        let dj = xj - cb;
                        if di * di + dj * dj <= 25_000_000.0 {
                            let g = (-(di * di + dj * dj) / (2.0 * sigma_bp * sigma_bp)).exp();
                            mu += 400.0 * g / norms[li];
                        }
                    }
                    if mu > 0.0 {
                        trips.push((i as u32, j as u32, mu as f32));
                    }
                }
            }
            let mat = BandMatrix::from_triplets("chrInv".into(), len_bp, res, n, max_d, &trips);
            let mask = BinMask::from_valid(vec![true; n], res);
            let bundle = ChromBundle {
                matrix: mat,
                mask,
                coarse_cis: None,
            };
            let m = fit_model_1d(&bundle, &Model1DConfig::default());
            let dcfg = DeconvolveConfig {
                quarantine_sv: false,
                ..DeconvolveConfig::default()
            };
            let out = deconvolve_chrom(&bundle.matrix, &bundle.mask, &m, &dcfg);
            let find_p = |ca: f64, cb: f64| -> f64 {
                out.loops
                    .iter()
                    .find(|l| {
                        let pa = (l.start1 + l.end1) as f64 * 0.5;
                        let pb = (l.start2 + l.end2) as f64 * 0.5;
                        (pa - ca).abs() <= res_f.max(2_500.0) && (pb - cb).abs() <= res_f.max(2_500.0)
                    })
                    .map(|l| l.abs_loop_prob)
                    .unwrap_or(0.0)
            };
            (find_p(82_500.0, 122_500.0), find_p(182_500.0, 342_500.0))
        };

        let (p40_1k, p160_1k) = run_res(1_000);
        let (p40_2k, p160_2k) = run_res(2_000);
        let (p40_5k, p160_5k) = run_res(5_000);
        assert!(p40_1k > 0.01 && p160_1k > 0.01, "1kb loops missed: {p40_1k}, {p160_1k}");
        assert!(p40_2k > 0.01 && p160_2k > 0.01, "2kb loops missed: {p40_2k}, {p160_2k}");
        assert!(p40_5k > 0.01 && p160_5k > 0.01, "5kb loops missed: {p40_5k}, {p160_5k}");
        // Distance invariance at 1 kb (`40 kb` vs `160 kb`) within 1.35x!
        let dist_ratio = (p40_1k / p160_1k).max(p160_1k / p40_1k);
        assert!(
            dist_ratio < 1.35,
            "abs_loop_prob distance drift too large: p40={p40_1k:.4} vs p160={p160_1k:.4} ({dist_ratio:.2}x)"
        );
        // Resolution invariance (`1 kb` vs `2 kb` vs `5 kb`) within 1.35x!
        let r_1_2 = (p160_1k / p160_2k).max(p160_2k / p160_1k);
        let r_1_5 = (p160_1k / p160_5k).max(p160_5k / p160_1k);
        assert!(
            r_1_2 < 1.35 && r_1_5 < 1.35,
            "abs_loop_prob resolution drift too large: 1kb={p160_1k:.4}, 2kb={p160_2k:.4}, 5kb={p160_5k:.4}"
        );
    }

    #[test]
    fn high_ignore_diags_and_explicit_zero_min_dist_do_not_panic() {
        // Verify `ignore_diags >= 20` (e.g., 100 bp map or custom Cooler) and explicit `--min-dist 0`
        // run cleanly without `clamp(min > max)` panics and floor `min_d` at `ignore_diags`.
        let n = 120usize;
        let max_d = 80usize;
        let mut trips = Vec::new();
        for i in 0..n {
            for d in 22..=max_d {
                if i + d < n {
                    let mut c = 15.0 / ((d as f64) / 20.0).powf(1.1);
                    if (28..=32).contains(&i) && (78..=82).contains(&(i + d)) {
                        c += 35.0;
                    }
                    trips.push((i as u32, (i + d) as u32, c as f32));
                }
            }
        }
        let mat = BandMatrix::from_triplets("chrHiIgnore".into(), (n as u64) * 100, 100, n, max_d, &trips);
        let mask = BinMask {
            valid: vec![true; n],
            cooler_weight: None,
            ignore_diags: 22,
        };
        let bundle = ChromBundle {
            matrix: mat,
            mask,
            coarse_cis: None,
        };
        let m = fit_model_1d(&bundle, &Model1DConfig::default());
        let dcfg = DeconvolveConfig {
            min_dist_bp: Some(0),
            quarantine_sv: false,
            ..DeconvolveConfig::default()
        };
        let out = deconvolve_chrom(&bundle.matrix, &bundle.mask, &m, &dcfg);
        for l in &out.loops {
            let d_bins = ((l.start2 - l.start1) / 100) as usize;
            assert!(
                d_bins >= 23,
                "explicit --min-dist 0 must still respect ignore_diags+1=23, got d_bins={d_bins}"
            );
        }
    }

    #[test]
    fn correlated_nb_null_controls_fdr_at_1kb_and_5kb() {
        // Empirical null-calibration test (T1): simulate zero-loop NB contact maps at 1 kb and 5 kb
        // under (a) independent NB noise (`phi = 0.20`), (b) spatially correlated NB noise
        // (`3x3` smoothed latent log-rate field with `sigma = 0.22`), and (c) correlated NB noise
        // plus an unmodeled flat `1.4x` 2D sub-TAD square (`40x40` bins). Verify `q <= 0.05` calls
        // stay controlled (`<= 1` FP per null chromosome across thousands of `M_eff` cells).
        use crate::matrix::ChromBundle;
        use crate::model1d::{Model1DConfig, fit_model_1d};

        let mut rng = 0x5EED_CAFE_1234_5678u64;
        let mut next_u = || -> f64 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            ((rng >> 11) as f64 + 0.5) / ((1u64 << 53) as f64)
        };
        let next_norm = |next_u: &mut dyn FnMut() -> f64| -> f64 {
            let u1 = next_u().max(1e-15);
            let u2 = next_u();
            (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
        };
        // Marsaglia-Tsang Gamma(shape, 1) for NB = Poisson(Gamma(1/phi, phi * mu)).
        let sample_nb = |mu: f64, phi: f64, next_u: &mut dyn FnMut() -> f64| -> u32 {
            if mu <= 0.0 {
                return 0;
            }
            let lam = if phi > 1e-9 {
                let shape = 1.0 / phi; // here phi=0.20 -> shape=5.0 >= 1.0
                let d = shape - 1.0 / 3.0;
                let c = 1.0 / (9.0 * d).sqrt();
                let g = loop {
                    let x = next_norm(next_u);
                    let v = (1.0 + c * x).powi(3);
                    if v <= 0.0 {
                        continue;
                    }
                    let u = next_u();
                    if u < 1.0 - 0.0331 * x.powi(4) || u.ln() < 0.5 * x * x + d * (1.0 - v + v.ln()) {
                        break d * v;
                    }
                };
                (g * phi * mu).max(0.0)
            } else {
                mu
            };
            if lam > 40.0 {
                (lam + lam.sqrt() * next_norm(next_u)).round().max(0.0) as u32
            } else {
                let l = (-lam).exp();
                let mut k = 0u32;
                let mut p = 1.0f64;
                loop {
                    k += 1;
                    p *= next_u().max(1e-15);
                    if p <= l {
                        return k - 1;
                    }
                }
            }
        };

        for &(res, label, corr_sigma, corr_rad, add_patch) in &[
            (1_000u64, "1kb_indep_nb", 0.0f64, 1isize, false),
            (1_000u64, "1kb_corr3x3_nb", 0.22f64, 1isize, false),
            (1_000u64, "1kb_corr5x5_strong", 0.35f64, 2isize, false),
            (1_000u64, "1kb_corr3x3_patch", 0.22f64, 1isize, true),
            (5_000u64, "5kb_corr3x3_nb", 0.22f64, 1isize, false),
        ] {
            let n = 260usize;
            let max_d = 100usize;
            let phi = 0.20;
            // Build raw iid standard normal grid for spatial smoothing when `corr_sigma > 0`.
            let mut z_raw = vec![0.0f64; n * (max_d + 1)];
            if corr_sigma > 0.0 {
                for slot in &mut z_raw {
                    *slot = next_norm(&mut next_u);
                }
            }
            let get_z = |i: usize, j: usize| -> f64 {
                if j <= i || j - i > max_d || j >= n {
                    0.0
                } else {
                    z_raw[i * (max_d + 1) + (j - i)]
                }
            };
            let mut trips = Vec::new();
            for i in 0..n {
                for d in 1..=max_d {
                    let j = i + d;
                    if j >= n {
                        break;
                    }
                    let base = if res == 1_000 { 18.0 } else { 28.0 }
                        * ((d as f64) / 10.0).powf(-1.08);
                    let patch = if add_patch && (90..130).contains(&i) && (90..130).contains(&j) {
                        1.4
                    } else {
                        1.0
                    };
                    let corr_mult = if corr_sigma > 0.0 {
                        // 3x3 equal-weight box average of iid N(0,1) has variance 1/9 -> multiply by 3*corr_sigma.
                        let mut s = 0.0f64;
                        let mut cnt = 0.0f64;
                        for di in -corr_rad..=corr_rad {
                            for dj in -corr_rad..=corr_rad {
                                let ni = i as isize + di;
                                let nj = j as isize + dj;
                                if ni >= 0 && nj > ni && (nj as usize) < n && ((nj - ni) as usize) <= max_d {
                                    s += get_z(ni as usize, nj as usize);
                                    cnt += 1.0;
                                }
                            }
                        }
                        let z_sm = if cnt > 0.0 { s / cnt.sqrt() } else { 0.0 };
                        // Mean-1 log-normal factor: `exp(sigma * z - 0.5 * sigma^2)`.
                        (corr_sigma * z_sm - 0.5 * corr_sigma * corr_sigma).exp()
                    } else {
                        1.0
                    };
                    let y = sample_nb(base * patch * corr_mult, phi, &mut next_u);
                    if y > 0 {
                        trips.push((i as u32, j as u32, y as f32));
                    }
                }
            }
            let mat = BandMatrix::from_triplets(
                label.into(),
                (n as u64) * res,
                res,
                n,
                max_d,
                &trips,
            );
            let mask = BinMask::from_valid(vec![true; n], res);
            let bundle = ChromBundle {
                matrix: mat,
                mask,
                coarse_cis: None,
            };
            let m = fit_model_1d(&bundle, &Model1DConfig::default());
            let dcfg = DeconvolveConfig {
                quarantine_sv: false,
                ..DeconvolveConfig::default()
            };
            let out = deconvolve_chrom(&bundle.matrix, &bundle.mask, &m, &dcfg);
            let fpr = (out.loops.len() as f64) / (out.m_eff.max(1) as f64);
            eprintln!(
                "[null-cal] {label}: m_eff={}, n_seeds={}, fp_q05={}, emp_fpr={fpr:.5}",
                out.m_eff,
                out.n_candidates,
                out.loops.len()
            );
            assert!(
                out.loops.len() <= 2 && fpr <= 0.002,
                "Null calibration failed on {label}: {} FPs across m_eff={} (FPR={fpr:.5})",
                out.loops.len(),
                out.m_eff
            );
        }
    }
}
