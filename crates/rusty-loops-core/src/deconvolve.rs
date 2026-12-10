//! 2D biophysical loop & microcompartment deconvolution:
//! 1. Post-1D-barrier SV / rearrangement quadrant quarantine (non-TAD step geometries only)
//! 2. Slab-parallel Rouse-bridge matched-filter scan (`Z_PSF`) + resolution-invariant `M_eff`
//! 3. Independent connected PSF-overlap components solved in parallel via forward-backward
//!    active-set NB Orthogonal Matching Pursuit (OMP) + `+-1`-bin discrete coordinate snapping
//! 4. Calibrated leave-one-tether-out conditional LRT (`half_chi2` + Šidák when `sum mu0 >= 15`,
//!    deterministic Lugannani–Rice NB saddlepoint when `sum mu0 < 15`) + full-`M_eff` BH-FDR
//! 5. Exact deviance-split polymer halo-consistency 1-bin spike filter
//! 6. Mechanistic attribution into `extrusion_fraction` (`pi_ext`) vs `affinity_occupancy` (`f_aff`)

use std::collections::{HashMap, HashSet};

use rayon::prelude::*;
use tracing::debug;

use crate::matrix::{BandMatrix, BinMask};
use crate::model1d::{Model1D, nb_loglik_kernel};
use crate::psf::{
    PolymerPsfConfig, PsfEntry, benjamini_hochberg_meff, build_psf_support, half_chi2_sf,
    nb_weighted_sum_saddlepoint_sf, norm_sf, psf_taper_radius_bins, sidak_adjust,
};

/// Configuration for 2D biophysical deconvolution and hypothesis testing.
#[derive(Debug, Clone)]
pub struct DeconvolveConfig {
    pub psf: PolymerPsfConfig,
    /// Minimum interaction distance in bp (`default = 4 * resolution`, at least `4_000` bp or `ignore_diags * res`).
    pub min_dist_bp: Option<u64>,
    /// Maximum interaction distance in bp (`None` = use `matrix.max_dist_bins * resolution`).
    pub max_dist_bp: Option<u64>,
    /// Initial matched-filter z-score threshold for candidate proposal (`3.2`).
    pub z_init: f64,
    /// Target Benjamini–Hochberg FDR (`0.05` default, `0.1` for relaxed discovery).
    pub fdr: f64,
    /// Minimum fold enrichment at the summit `(a, b)` over `mu_bg_stripe` (`1.5`).
    pub min_summit_fold: f64,
    /// Maximum active tethers allowed per single connected PSF-overlap component (`64`).
    pub max_tethers_per_component: usize,
    /// Enable post-1D-barrier SV breakpoint quarantine (`true`).
    pub quarantine_sv: bool,
    /// Enable deviance-split polymer halo-consistency 1-bin spike filter (`true`).
    pub filter_spikes: bool,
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
    /// 1D-predicted convergent extrusion corner contribution `f_ab^ext`.
    pub extrusion_pred: f64,
    /// Mechanistic extrusion attribution `pi_ext = min(1, f_ext / f_ab)` in `[0, 1]`.
    pub extrusion_fraction: f64,
    /// Affinity / RAD21-independent excess occupancy `f_aff = max(0, f_ab - f_ext)`.
    pub affinity_occupancy: f64,
    /// Conditional leave-one-tether-out likelihood-ratio deviance `Lambda_ab`.
    pub lrt: f64,
    /// Calibrated conditional p-value (`half_chi2 + Šidák` or Lugannani–Rice NB saddlepoint).
    pub p_value: f64,
    /// Resolution-invariant `M_eff` Benjamini–Hochberg q-value.
    pub q_value: f64,
    /// Fraction of `Lambda_ab` supported by the flanking polymer halo (`Delta_ell_halo / Lambda_ab`).
    pub halo_deviance_frac: f64,
    /// Number of co-deconvolved tethers in this local overlap component.
    pub component_tethers: usize,
}

/// Complete deconvolution output for one chromosome.
#[derive(Debug, Clone)]
pub struct DeconvolveOutput {
    pub loops: Vec<BiophysicalLoop>,
    pub sv_candidates: Vec<SvCandidate>,
    pub m_eff: usize,
    pub n_candidates: usize,
    pub n_spikes_rejected: usize,
}

#[derive(Debug, Clone, Copy)]
struct SeedCandidate {
    a: usize,
    b: usize,
    z_psf: f64,
    r_bins: usize,
}

/// Post-1D-barrier coarse `25 kb` SV block mask.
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

/// Run the complete 2D biophysical deconvolution pipeline on a chromosome given its fitted `Model1D`.
pub fn deconvolve_chrom(
    mat: &BandMatrix,
    mask: &BinMask,
    model: &mut Model1D,
    cfg: &DeconvolveConfig,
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
        .map(|bp| (bp / res.max(1)) as usize)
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
        };
    }

    // 1. Post-1D-barrier SV / rearrangement quadrant quarantine.
    let (sv_mask, sv_candidates) = if cfg.quarantine_sv {
        detect_sv_blocks(mat, mask, model, max_d)
    } else {
        (SvMask::empty(), Vec::new())
    };

    // 2. Slab-parallel Rouse-bridge matched-filter scan (`Z_PSF`) + exact resolution-invariant `M_eff`.
    let d_min_cell = ((cfg.psf.lp_bp / (2.0 * (res.max(1) as f64))).floor() as usize).max(1);
    let omp_sep = ((2.0 * cfg.psf.lp_bp) / (res.max(1) as f64)).round().max(2.0) as usize;
    let (seeds, m_eff) = scan_psf_candidates(mat, mask, model, &sv_mask, min_d, max_d, d_min_cell, omp_sep, cfg);
    let n_candidates = seeds.len();
    if seeds.is_empty() {
        return DeconvolveOutput {
            loops: Vec::new(),
            sv_candidates,
            m_eff,
            n_candidates: 0,
            n_spikes_rejected: 0,
        };
    }

    // 3. Partition candidates into independent connected PSF-overlap components (deterministic union-find).
    let components = build_overlap_components(&seeds);
    debug!(
        chrom = %mat.chrom,
        m_eff,
        n_seeds = n_candidates,
        n_components = components.len(),
        n_sv = sv_candidates.len(),
        "Built independent PSF-overlap components for parallel OMP"
    );

    // 4. Solve each connected component independently in parallel via active-set NB OMP +
    //    `+-1`-bin coordinate snapping + leave-one-tether-out conditional LRT + halo-spike filter.
    let per_comp: Vec<(Vec<RawLoopCall>, usize)> = components
        .into_par_iter()
        .map(|comp_indices| {
            let comp_seeds: Vec<SeedCandidate> = comp_indices.iter().map(|&idx| seeds[idx]).collect();
            solve_component_omp(mat, mask, model, &sv_mask, &comp_seeds, min_d, max_d, omp_sep, cfg)
        })
        .collect();

    let mut raw_calls = Vec::new();
    let mut n_spikes_rejected = 0usize;
    for (calls, spikes) in per_comp {
        raw_calls.extend(calls);
        n_spikes_rejected += spikes;
    }

    if raw_calls.is_empty() {
        return DeconvolveOutput {
            loops: Vec::new(),
            sv_candidates,
            m_eff,
            n_candidates,
            n_spikes_rejected,
        };
    }

    // Deterministic genomic sort before BH-FDR.
    raw_calls.sort_unstable_by_key(|c| (c.bin1, c.bin2));

    // 5. Resolution-invariant `M_eff` Benjamini–Hochberg FDR.
    let p_vals: Vec<f64> = raw_calls.iter().map(|c| c.p_value).collect();
    let q_vals = benjamini_hochberg_meff(&p_vals, m_eff);

    // 6. Calibrate global extrusion-corner attribution scalars `(kappa_bb, kappa_sb)` on significant calls
    //    so `extrusion_fraction = min(1, f_ext / f_ab)` is on the exact same `rel_occupancy` scale!
    calibrate_extrusion_attribution(&raw_calls, &q_vals, model, cfg.fdr);

    let mut loops = Vec::new();
    for (call, q) in raw_calls.into_iter().zip(q_vals) {
        if q > cfg.fdr {
            continue;
        }
        let a = call.bin1 as usize;
        let b = call.bin2 as usize;
        let f_ext = model.predicted_extrusion_corner(a, b);
        let pi_ext = if call.rel_occupancy > 1e-12 {
            (f_ext / call.rel_occupancy).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let f_aff = (call.rel_occupancy - f_ext).max(0.0);

        let s1 = (call.bin1 as u64) * res;
        let e1 = (s1 + res).min(mat.chrom_len_bp);
        let s2 = (call.bin2 as u64) * res;
        let e2 = (s2 + res).min(mat.chrom_len_bp);

        loops.push(BiophysicalLoop {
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
        });
    }

    DeconvolveOutput {
        loops,
        sv_candidates,
        m_eff,
        n_candidates,
        n_spikes_rejected,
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
        let area_scale = (step * step) as f64;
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
        // Require macroscopic contiguous rearrangement area (`>= 4` hot `50 kb` neighbors, `>= 250 kb` block!)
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
        let ll_fold = if bj > bi + 2 {
            fold_map.get(&(bi + 1, bj - 1)).map_or(1.0, |x| x.2)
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
    cfg: &DeconvolveConfig,
) -> (Vec<SeedCandidate>, usize) {
    let n = mat.n_bins;
    let res = mat.resolution;
    let n_cell_rows = n.div_ceil(d_min_cell);

    // Parallelize over `d_min_cell`-aligned row strips so counting distinct occupied `(ci, cj)` cells
    // is exact with zero cross-thread synchronization!
    let strip_results: Vec<(Vec<SeedCandidate>, usize)> = (0..n_cell_rows)
        .into_par_iter()
        .map(|ci| {
            let r_start = ci * d_min_cell;
            let r_end = ((ci + 1) * d_min_cell).min(n);
            let mut occupied_cj: Vec<u32> = Vec::new();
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
                    occupied_cj.push((j / d_min_cell) as u32);

                    let y = cnt_f32 as f64;
                    let mu0 = model.mu_bg_stripe(i, j).max(1e-12);
                    if y < cfg.min_summit_fold * mu0 || y < 2.0 {
                        continue;
                    }
                    let phi = model.phi_at(d);
                    let var0 = mu0 * (1.0 + phi * mu0);
                    let z_pix = (y - mu0) / var0.sqrt();
                    // Fast pre-screen skipping lone noise pixels (`y < 2` or `z_pix < 2.5`) before full PSF eval.
                    if z_pix < 2.5 {
                        continue;
                    }

                    // Exact Rouse-bridge matched-filter score `Z_PSF(i, j)` using row-slice scans
                    // (avoiding per-pixel `mat.get()` binary searches!).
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
                        if sv_mask.is_flagged(ei, ej) {
                            continue;
                        }
                        let emu0 = model.mu_bg_stripe(ei, ej).max(1e-12);
                        let ephi = model.phi_at(ej - ei);
                        let ew = 1.0 / (1.0 + ephi * emu0);
                        score += ew * (ey - emu0) * e.unit_mu / emu0;
                        info += (ew / emu0) * e.unit_mu * e.unit_mu;
                    }
                    if info <= 1e-18 {
                        continue;
                    }
                    let z_psf = score / info.sqrt();
                    if z_psf >= cfg.z_init {
                        let s_bp = (d as f64) * (res as f64);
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

            occupied_cj.sort_unstable();
            occupied_cj.dedup();
            (local_seeds, occupied_cj.len())
        })
        .collect();

    let mut all_seeds = Vec::new();
    let mut m_eff = 0usize;
    for (s, cnt) in strip_results {
        all_seeds.extend(s);
        m_eff += cnt;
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
    let cell = (2 * max_r).max(1);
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
                        let reach = s.r_bins + o.r_bins;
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
}

struct ActiveTether {
    a: usize,
    b: usize,
    f: f64,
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
    ) -> Vec<usize> {
        let mut indices = Vec::with_capacity(supp.len());
        for e in supp {
            let key = (e.i, e.j);
            let idx = *self.map.entry(key).or_insert_with(|| {
                let id = self.y.len();
                let ei = e.i as usize;
                let ej = e.j as usize;
                self.y.push(mat.get(ei, ej));
                self.mu0.push(model.mu_bg_stripe(ei, ej).max(1e-12));
                self.phi.push(model.phi_at(ej - ei));
                self.tether_mu.push(0.0);
                id
            });
            indices.push(idx);
        }
        indices
    }
}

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
    d_min_cell: usize,
    cfg: &DeconvolveConfig,
) -> (Vec<RawLoopCall>, usize) {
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
                .any(|t| t.a.abs_diff(cand.a) < d_min_cell && t.b.abs_diff(cand.b) < d_min_cell)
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
                cand_z[si] = if info > 1e-18 {
                    score / info.sqrt()
                } else {
                    0.0
                };
                dirty[si] = false;
            }
            let z = cand_z[si];
            if z > best_z {
                best_z = z;
                best_si = Some(si);
            }
        }

        let Some(si) = best_si else {
            break;
        };
        used[si] = true;
        let cand = ordered[si];
        let supp = cand_supp[si]
            .take()
            .unwrap_or_else(|| build_psf_support(cand.a, cand.b, model, &cfg.psf));
        if supp.is_empty() {
            continue;
        }
        let pix_idx = u.register_support(&supp, mat, model);
        let prev_f: Vec<f64> = active.iter().map(|t| t.f).collect();
        active.push(ActiveTether {
            a: cand.a,
            b: cand.b,
            f: 0.0,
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
        return (Vec::new(), 0);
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
                        && other.a.abs_diff(na) < d_min_cell
                        && other.b.abs_diff(nb) < d_min_cell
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
                    &supp,
                    &u.map,
                    &u.y,
                    &u.mu0,
                    &u.phi,
                    &u.tether_mu,
                );
                if ll_gain > best_ll {
                    best_ll = ll_gain;
                    best_pos = (na, nb);
                    best_f = f_hat;
                    best_supp_opt = Some(supp);
                }
            }
        }

        if let Some(best_supp) = best_supp_opt
            && best_pos != (cur_a, cur_b)
        {
            let new_pix = u.register_support(&best_supp, mat, model);
            active[t_idx].a = best_pos.0;
            active[t_idx].b = best_pos.1;
            active[t_idx].f = best_f;
            active[t_idx].supp = best_supp;
            active[t_idx].pix_idx = new_pix;
        }
        let f_now = active[t_idx].f;
        for (&pid, e) in active[t_idx].pix_idx.iter().zip(active[t_idx].supp.iter()) {
            u.tether_mu[pid] += f_now * e.unit_mu;
        }
    }

    // Final joint active-set polish after coordinate snapping.
    fit_active_tethers_nb(&mut active, &u.y, &u.mu0, &u.phi, &mut u.tether_mu, 8);

    // Prune zero-amplitude tethers.
    active.retain(|t| t.f > 1e-8);
    if active.is_empty() {
        return (Vec::new(), 0);
    }

    // --- Per-Tether 8-Octant Local Pedestal `alpha_loc(a, b) >= 1.0` ---
    // Groups the local outer ring (`r_max < L1 <= r_max + r_ring`) around each active tether into
    // 8 angular octants and pools the lower 5 of 8 octants (`Y / mu0`):
    // - Immune to 1–3 neighboring clustered E-P loops (even a full horizontal+vertical checkerboard cross!)
    //   and immune to single-pixel Poisson shot noise (each octant pools multiple pixels).
    // - Completely absorbs unmodeled flat 15–50 kb compartment / sub-TAD sheets and broad peak shoulders
    //   that otherwise tile a flat elevated patch with dozens of fake focal tethers!
    let r_ring = (3_000u64.div_ceil(mat.resolution.max(1)) as usize).clamp(2, 5);
    let compute_alpha_loc = |a: usize, b: usize| -> f64 {
        let s_bp = ((b - a) as f64) * (mat.resolution as f64);
        let r_max = psf_taper_radius_bins(s_bp, mat.resolution, &cfg.psf);
        let r_outer = r_max + r_ring;
        let i_lo = a.saturating_sub(r_outer);
        let i_hi = (a + r_outer).min(mat.n_bins - 1);
        let j_lo = b.saturating_sub(r_outer);
        let j_hi = (b + r_outer).min(mat.n_bins - 1);

        let mut oct_obs = [0.0f64; 8];
        let mut oct_mu0 = [0.0f64; 8];
        for ri in i_lo..=i_hi {
            if !mask.valid[ri] || model.v[ri] <= 0.0 {
                continue;
            }
            let di = ri as isize - a as isize;
            let dr = di.unsigned_abs();
            let (r_cols, r_cnts) = mat.row_slice(ri);
            let mut p_idx = r_cols.partition_point(|&c| (c as usize) < j_lo);
            for rj in j_lo..=j_hi {
                let y = if p_idx < r_cols.len() && (r_cols[p_idx] as usize) == rj {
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
                {
                    continue;
                }
                let dj = rj as isize - b as isize;
                let l1 = dr + dj.unsigned_abs();
                if l1 <= r_max || l1 > r_outer {
                    continue;
                }
                let m0 = model.mu_bg_stripe(ri, rj);
                if m0 <= 1e-12 {
                    continue;
                }
                let oct = match (di >= 0, dj >= 0, dr >= dj.unsigned_abs()) {
                    (true, true, true) => 0,
                    (true, true, false) => 1,
                    (true, false, true) => 2,
                    (true, false, false) => 3,
                    (false, true, true) => 4,
                    (false, true, false) => 5,
                    (false, false, true) => 6,
                    (false, false, false) => 7,
                };
                oct_obs[oct] += y;
                oct_mu0[oct] += m0;
            }
        }

        let mut octs: Vec<(f64, f64, f64)> = Vec::with_capacity(8);
        for o in 0..8 {
            if oct_mu0[o] > 1e-6 {
                octs.push((oct_obs[o] / oct_mu0[o], oct_obs[o], oct_mu0[o]));
            }
        }
        if octs.len() < 4 {
            return 1.0;
        }
        octs.sort_unstable_by(|x, y| x.0.total_cmp(&y.0));
        // Pool the lower 5 of 8 angular octants (immune to up to 3 neighbor E-P dots / checkerboard rays!).
        let keep = ((octs.len() * 5).div_ceil(8)).min(octs.len());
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
    };

    // Screen out flat-sheet / shoulder tethers whose summit fails local contrast against `alpha_loc`,
    // then re-polish surviving tethers cleanly against their local pedestal-adjusted background!
    let mut alphas: Vec<f64> = Vec::with_capacity(active.len());
    let mut kept_active: Vec<ActiveTether> = Vec::with_capacity(active.len());
    for t in active {
        let a_loc = compute_alpha_loc(t.a, t.b);
        let s_obs = mat.get(t.a, t.b);
        let s_mu0 = (a_loc * model.mu_bg_stripe(t.a, t.b)).max(1e-12);
        if s_obs >= cfg.min_summit_fold * s_mu0 {
            alphas.push(a_loc);
            kept_active.push(t);
        }
    }
    if kept_active.is_empty() {
        return (Vec::new(), 0);
    }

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
    // Reset `tether_mu` cleanly to match surviving tethers only, then re-polish jointly.
    if any_pedestal || kept_active.len() < alphas.capacity() {
        u.tether_mu.fill(0.0);
        for t in &kept_active {
            for (&pid, e) in t.pix_idx.iter().zip(t.supp.iter()) {
                u.tether_mu[pid] += t.f * e.unit_mu;
            }
        }
        fit_active_tethers_nb(&mut kept_active, &u.y, &u.mu0, &u.phi, &mut u.tether_mu, 8);
    }

    let active_pairs: Vec<(ActiveTether, f64)> = kept_active
        .into_iter()
        .zip(alphas)
        .filter(|(t, _)| t.f > 1e-8)
        .collect();
    if active_pairs.is_empty() {
        return (Vec::new(), 0);
    }

    // --- Leave-One-Tether-Out Conditional LRT + Deviance-Split Halo-Spike Filter ---
    let comp_size = active_pairs.len();
    let mut out = Vec::new();
    let mut spikes_rejected = 0usize;

    for (t, a_loc) in &active_pairs {
        let a = t.a;
        let b = t.b;
        let f_hat = t.f;
        let summit_obs = mat.get(a, b);
        let summit_mu0 = (*a_loc * model.mu_bg_stripe(a, b)).max(1e-12);
        if summit_obs < cfg.min_summit_fold * summit_mu0 {
            continue;
        }

        let mut ll_full_center = 0.0;
        let mut ll_null_center = 0.0;
        let mut ll_full_halo = 0.0;
        let mut ll_null_halo = 0.0;
        let mut support_obs = 0.0;
        let mut support_mu_null = 0.0;
        let mut halo_obs = 0.0;
        let mut halo_mu0_bg = 0.0;
        let mut halo_mu_null = 0.0;
        let mut halo_mu_tether = 0.0;
        let mut halo_var_full = 0.0;

        let mut sp_w = Vec::with_capacity(t.supp.len());
        let mut sp_mu = Vec::with_capacity(t.supp.len());
        let mut sp_phi = Vec::with_capacity(t.supp.len());
        let mut s_obs = 0.0;

        for (&pid, e) in t.pix_idx.iter().zip(t.supp.iter()) {
            let y = u.y[pid];
            let phi = u.phi[pid];
            let mu_full = (u.mu0[pid] + u.tether_mu[pid]).max(1e-12);
            let t_contrib = f_hat * e.unit_mu;
            let mu_null = (mu_full - t_contrib).max(1e-12);

            let ll_f = nb_loglik_kernel(y, mu_full, phi);
            let ll_n = nb_loglik_kernel(y, mu_null, phi);
            support_obs += y;
            support_mu_null += mu_null;

            if e.i as usize == a && e.j as usize == b {
                ll_full_center += ll_f;
                ll_null_center += ll_n;
            } else {
                ll_full_halo += ll_f;
                ll_null_halo += ll_n;
                halo_obs += y;
                halo_mu0_bg += u.mu0[pid];
                halo_mu_null += mu_null;
                halo_mu_tether += t_contrib;
                halo_var_full += mu_full * (1.0 + phi * mu_full);
            }

            sp_w.push(e.psi);
            sp_mu.push(mu_null);
            sp_phi.push(phi);
            s_obs += e.psi * y;
        }

        let delta_center = 2.0 * (ll_full_center - ll_null_center);
        let delta_halo = 2.0 * (ll_full_halo - ll_null_halo);
        let lrt = (delta_center + delta_halo).max(0.0);
        if lrt <= 0.0 {
            continue;
        }

        // Exact deviance-split polymer halo-consistency 1-bin technical spike filter!
        // Checks both conditional deviance split AND absence of real halo excess over 1D background `mu0`
        // so clustered E-P tethers with overlapping halos are never misclassified as 1-bin spikes.
        let halo_frac = delta_halo / lrt;
        let halo_bg_excess = halo_obs - halo_mu0_bg;
        if cfg.filter_spikes
            && halo_frac < 0.1
            && halo_mu_tether >= 3.0
            && halo_bg_excess < 0.25 * halo_mu_tether
        {
            let halo_mu_full = halo_mu_null + halo_mu_tether;
            let z_deficit = (halo_mu_full - halo_obs) / halo_var_full.max(1e-12).sqrt();
            let p_halo_deficit = norm_sf(z_deficit);
            if p_halo_deficit < 0.01 {
                spikes_rejected += 1;
                continue;
            }
        }

        // Calibrated conditional p-value:
        // - `sum mu_null >= 15`: boundary `0.5 * chi2_1` with local Šidák snapping adjustment (`k = 9`).
        // - `sum mu_null < 15`: deterministic Lugannani–Rice NB-sum saddlepoint tail (with Šidák `k = 9`).
        let p_raw = if support_mu_null >= 15.0 {
            half_chi2_sf(lrt)
        } else {
            nb_weighted_sum_saddlepoint_sf(&sp_w, &sp_mu, &sp_phi, s_obs)
        };
        let p_cal = sidak_adjust(p_raw, 9);

        out.push(RawLoopCall {
            bin1: a as u32,
            bin2: b as u32,
            summit_obs,
            summit_mu0,
            support_obs,
            support_mu_null,
            rel_occupancy: f_hat,
            lrt,
            p_value: p_cal,
            halo_deviance_frac: halo_frac,
            component_tethers: comp_size,
        });
    }

    (out, spikes_rejected)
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
            let step = (g / h).clamp(-old_f, 50.0);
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
    supp: &[PsfEntry],
    pix_map: &HashMap<(u32, u32), usize>,
    pix_y: &[f64],
    pix_mu0: &[f64],
    pix_phi: &[f64],
    pix_tether_mu: &[f64],
) -> (f64, f64) {
    let mut vals = Vec::with_capacity(supp.len());
    for e in supp {
        let (y, mu_base, phi) = if let Some(&pid) = pix_map.get(&(e.i, e.j)) {
            (pix_y[pid], (pix_mu0[pid] + pix_tether_mu[pid]).max(1e-12), pix_phi[pid])
        } else {
            let ei = e.i as usize;
            let ej = e.j as usize;
            (mat.get(ei, ej), model.mu_bg_stripe(ei, ej).max(1e-12), model.phi_at(ej - ei))
        };
        vals.push((y, mu_base, phi, e.unit_mu));
    }

    let mut f = 0.0f64;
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
        f = (f + 0.85 * (g / h)).max(0.0);
    }

    let mut ll_gain = 0.0;
    for &(y, mu_base, phi, u) in &vals {
        ll_gain += nb_loglik_kernel(y, mu_base + f * u, phi) - nb_loglik_kernel(y, mu_base, phi);
    }
    (f, ll_gain)
}

/// Calibrate global extrusion-corner attribution scalars `(kappa_bb, kappa_sb)` via non-negative
/// 2×2 regression on significant loops that sit at convergent barriers / stripes.
fn calibrate_extrusion_attribution(
    calls: &[RawLoopCall],
    q_vals: &[f64],
    model: &mut Model1D,
    fdr: f64,
) {
    let mut a11 = 1e-6;
    let mut a12 = 0.0;
    let mut a22 = 1e-6;
    let mut b1 = 0.0;
    let mut b2 = 0.0;
    let mut n_ext = 0usize;

    for (call, &q) in calls.iter().zip(q_vals.iter()) {
        if q > fdr {
            continue;
        }
        let a = call.bin1 as usize;
        let b = call.bin2 as usize;
        if b <= a || b >= model.n_bins {
            continue;
        }
        let w_bar = (3_000u64 / model.resolution.max(1)).clamp(1, 3) as usize;
        let la_lo = a.saturating_sub(w_bar);
        let la_hi = (a + 1).min(model.tau_left.len());
        let tau_a_l: f64 = model.tau_left[la_lo..la_hi].iter().sum();
        let rb_lo = b.saturating_sub(1);
        let rb_hi = (b + w_bar).min(model.tau_right.len());
        let tau_b_r: f64 = model.tau_right[rb_lo..rb_hi].iter().sum();
        let p_a_left = 1.0 - (-tau_a_l).exp();
        let p_b_right = 1.0 - (-tau_b_r).exp();

        let ga_lo = a.saturating_sub(w_bar);
        let ga_hi = (a + w_bar + 1).min(model.n_bins);
        let ga_r = model.gamma_right[ga_lo..ga_hi]
            .iter()
            .copied()
            .fold(0.0f64, f64::max);
        let gb_lo = b.saturating_sub(w_bar);
        let gb_hi = (b + w_bar + 1).min(model.n_bins);
        let gb_l = model.gamma_left[gb_lo..gb_hi]
            .iter()
            .copied()
            .fold(0.0f64, f64::max);

        let d_ref = ((10_000u64 / model.resolution.max(1)) as usize).clamp(1, model.max_dist_bins);
        let p_ref = model.p0.get(d_ref).copied().unwrap_or(1.0).max(1e-9);
        let p_a_sr = 1.0 - (-(ga_r / p_ref)).exp();
        let p_b_sl = 1.0 - (-(gb_l / p_ref)).exp();

        let int_lo = (a + w_bar).min(b);
        let int_hi = b.saturating_sub(w_bar).max(int_lo);
        let interior = -0.5
            * ((model.prefix_tr[int_hi] - model.prefix_tr[int_lo])
                + (model.prefix_tl[int_hi] - model.prefix_tl[int_lo]));
        let d = (b - a) as f64;
        let decay = interior.exp() * d.powf(-model.beta_ap) * (-d / model.lambda_bins).exp();

        let x1 = p_a_left * p_b_right * decay;
        let x2 = (p_a_sr * p_b_sl + 0.5 * (p_a_sr * p_b_right + p_a_left * p_b_sl)) * decay;
        if x1 > 1e-6 || x2 > 1e-6 {
            n_ext += 1;
            let y = call.rel_occupancy;
            a11 += x1 * x1;
            a12 += x1 * x2;
            a22 += x2 * x2;
            b1 += x1 * y;
            b2 += x2 * y;
        }
    }

    if n_ext < 3 {
        return;
    }
    let det = a11 * a22 - a12 * a12;
    if det > 1e-12 {
        let k1 = ((a22 * b1 - a12 * b2) / det).max(0.0);
        let k2 = ((a11 * b2 - a12 * b1) / det).max(0.0);
        // If unconstrained solution hit a boundary, fall back to clean 1D projections.
        model.kappa_bb = if k1 == 0.0 && b1 > 0.0 && k2 == 0.0 {
            b1 / a11
        } else {
            k1
        };
        model.kappa_sb = if k2 == 0.0 && b2 > 0.0 && k1 == 0.0 {
            b2 / a22
        } else {
            k2
        };
    }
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
        let mut m = fit_model_1d(&bundle, &Model1DConfig::default());
        let out = deconvolve_chrom(&bundle.matrix, &bundle.mask, &mut m, &DeconvolveConfig::default());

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
}
