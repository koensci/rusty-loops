//! End-to-end chromosome biophysical loop, barrier, stripe, and SV calling pipeline
//! plus BEDPE / BED output writers.

use std::io::{self, Write};

use rayon::prelude::*;
use tracing::info;

use crate::dd::Dd;
use crate::deconvolve::{BiophysicalLoop, DeconvolveConfig, DeconvolveOutput, SvCandidate, deconvolve_chrom};
use crate::matrix::{BandMatrix, BinMask, ChromBundle};
use crate::model1d::{Model1D, Model1DConfig, fit_model_1d};
use crate::ps_scaling::{PsScalingConfig, PsScalingSummary, analyze_ps_scaling};

/// Top-level configuration for `rusty-loops`.
#[derive(Debug, Clone, Default)]
pub struct BiophysicalConfig {
    pub model1d: Model1DConfig,
    pub deconvolve: DeconvolveConfig,
    pub scaling: PsScalingConfig,
}

/// Canonical TAD barrier call ranked by `O(nnz + n * w_bins)` `poly_rate`-normalized sliding-diamond
/// insulation prominence while inheriting directional polarity `(tau_left, tau_right)` from `Model1D`.
#[derive(Debug, Clone)]
pub struct BarrierCall {
    pub chrom: String,
    pub start: u64,
    pub end: u64,
    pub insulation_prominence: f64,
    pub polarity: char,
    pub tau_left: f64,
    pub tau_right: f64,
    pub tau_total: f64,
    pub log2_insulation: f64,
}

/// Complete per-chromosome biophysical deconvolution result.
#[derive(Debug, Clone)]
pub struct ChromBiophysicalResult {
    pub chrom: String,
    pub chrom_len_bp: u64,
    pub model: Model1D,
    pub barriers: Vec<BarrierCall>,
    pub output: DeconvolveOutput,
    pub scaling: PsScalingSummary,
}

/// Exact Li minimum-cross-entropy threshold on positive boundary prominences.
fn li_threshold(vals: &[f64]) -> f64 {
    let pos: Vec<f64> = vals.iter().copied().filter(|&v| v.is_finite() && v > 1e-9).collect();
    if pos.len() < 4 {
        return 0.15;
    }
    let mut t = pos.iter().sum::<f64>() / (pos.len() as f64);
    for _ in 0..50 {
        let mut s_lo = 0.0;
        let mut n_lo = 0usize;
        let mut s_hi = 0.0;
        let mut n_hi = 0usize;
        for &v in &pos {
            if v <= t {
                s_lo += v;
                n_lo += 1;
            } else {
                s_hi += v;
                n_hi += 1;
            }
        }
        if n_lo == 0 || n_hi == 0 {
            break;
        }
        let m_lo = (s_lo / (n_lo as f64)).max(1e-9);
        let m_hi = (s_hi / (n_hi as f64)).max(1e-9);
        if (m_hi - m_lo).abs() < 1e-12 {
            break;
        }
        let t_next = (m_hi - m_lo) / (m_hi.ln() - m_lo.ln());
        if !t_next.is_finite() {
            break;
        }
        let converged = (t_next - t).abs() < 1e-6;
        t = t_next;
        if converged {
            break;
        }
    }
    t.max(0.15)
}

/// Detect canonical TAD boundaries via an exact `O(nnz + n * w_bins)` `poly_rate`-normalized `W × W`
/// sliding-diamond insulation scan (1D double-double difference arrays for zero cancellation and bit-determinism),
/// paired with Li thresholding, physical NMS, and `Model1D` directional polarity `(tau_left, tau_right)`.
/// Leaves `Model1D` `tau` completely untouched so 2D loop calling stays 100% decoupled.
pub fn detect_insulation_barriers(
    mat: &BandMatrix,
    mask: &BinMask,
    m: &Model1D,
) -> Vec<BarrierCall> {
    let n = mat.n_bins;
    let bp = m.resolution.max(1);
    let n_edges = n.saturating_sub(1);
    let fallback_from_tau = || -> Vec<BarrierCall> {
        let mut out = Vec::new();
        for k in 0..m.tau_left.len() {
            let tl = m.tau_left[k];
            let tr = m.tau_right[k];
            let tot = tl + tr;
            if tot <= 1e-4 {
                continue;
            }
            let pos = ((k + 1) as u64) * bp;
            let pol = if tl > tr * 1.15 {
                '+'
            } else if tr > tl * 1.15 {
                '-'
            } else {
                '.'
            };
            out.push(BarrierCall {
                chrom: mat.chrom.clone(),
                start: pos.saturating_sub(bp / 2).min(mat.chrom_len_bp),
                end: (pos + bp / 2).min(mat.chrom_len_bp),
                insulation_prominence: tot,
                polarity: pol,
                tau_left: tl,
                tau_right: tr,
                tau_total: tot,
                log2_insulation: 0.0,
            });
        }
        out
    };

    let win_bp: u64 = if bp >= 5_000 { 100_000 } else { 50_000 };
    let w_bins = ((win_bp / bp) as usize).clamp(3, (m.max_dist_bins / 2).max(3));
    if n < 2 * w_bins + 6 || n_edges < 4 || m.max_dist_bins < w_bins {
        return fallback_from_tau();
    }
    let ignore_d = m.ignore_diags.max(1);
    let max_span = (2 * w_bins).saturating_sub(1).min(m.max_dist_bins);
    if max_span <= ignore_d {
        return fallback_from_tau();
    }

    // 1. Slab-parallel exact `O(nnz)` observed diamond difference array using 106-bit `Dd`.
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

    // 2. Slab-parallel exact `poly_rate`-normalized expected diamond sum & valid-pair area.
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

    // 3. Log2 poly_rate-normalized insulation profile with exact attainable diamond area & flank guards.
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
    let mut log2_ins = vec![f64::NAN; n_edges];
    for k in w_bins..n_edges.saturating_sub(w_bins) {
        if area_d[k] * 2 >= max_area && exp_d[k] >= 5.0 {
            let oe = (obs_d[k] + 1.0) / (exp_d[k] + 1.0);
            log2_ins[k] = oe.ln() / std::f64::consts::LN_2;
        }
    }

    // 4. Find local minima and exact peak-to-trough valley prominence (`left_rise + right_rise`),
    //    rejecting gap edges and one-sided ramps.
    let search_r = (2 * w_bins).max(4);
    let min_flank_valid = (w_bins / 2).max(2);
    let mut cands: Vec<(usize, f64, f64)> = Vec::new();
    for k in w_bins..n_edges.saturating_sub(w_bins) {
        let sk = log2_ins[k];
        if !sk.is_finite() {
            continue;
        }
        let sl = log2_ins[k - 1];
        let sr = log2_ins[k + 1];
        if !sl.is_finite() || !sr.is_finite() || sk > sl || sk >= sr {
            continue;
        }
        let n_l_val = (k.saturating_sub(w_bins)..k)
            .filter(|&x| log2_ins[x].is_finite())
            .count();
        let n_r_val = ((k + 1)..=(k + w_bins).min(n_edges - 1))
            .filter(|&x| log2_ins[x].is_finite())
            .count();
        if n_l_val < min_flank_valid || n_r_val < min_flank_valid {
            continue;
        }
        let mut max_left = sk;
        let l_lo = k.saturating_sub(search_r);
        for l in (l_lo..k).rev() {
            let v = log2_ins[l];
            if !v.is_finite() || v < sk {
                break;
            }
            if v > max_left {
                max_left = v;
            }
        }
        let mut max_right = sk;
        let r_hi = (k + search_r).min(n_edges - 1);
        for &v in &log2_ins[(k + 1)..=r_hi] {
            if !v.is_finite() || v < sk {
                break;
            }
            if v > max_right {
                max_right = v;
            }
        }
        let left_rise = (max_left - sk).max(0.0);
        let right_rise = (max_right - sk).max(0.0);
        let prom = left_rise + right_rise;
        if prom > 0.0 && left_rise.min(right_rise) >= 0.15 * prom {
            cands.push((k, prom, sk));
        }
    }

    if cands.is_empty() {
        return fallback_from_tau();
    }

    let proms: Vec<f64> = cands.iter().map(|c| c.1).collect();
    let thr = li_threshold(&proms);
    let mut filtered: Vec<(usize, f64, f64)> =
        cands.into_iter().filter(|c| c.1 >= thr).collect();
    // Deterministic prominence-ordered physical NMS so split valleys don't double-call a boundary.
    filtered.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let nms_r = ((20_000u64 / bp) as usize).clamp(2, (w_bins / 2).max(2));
    let mut taken = vec![false; n_edges];
    let mut kept: Vec<(usize, f64, f64)> = Vec::new();
    for (k, prom, sk) in filtered {
        let lo = k.saturating_sub(nms_r);
        let hi = (k + nms_r).min(n_edges - 1);
        if taken[lo..=hi].iter().any(|&t| t) {
            continue;
        }
        taken[k] = true;
        kept.push((k, prom, sk));
    }
    kept.sort_unstable_by_key(|c| c.0);

    let r_tau = ((10_000u64 / bp) as usize).clamp(1, 20);
    kept.into_iter()
        .map(|(k, prom, sk)| {
            let t_lo = k.saturating_sub(r_tau);
            let t_hi = (k + r_tau + 1).min(m.tau_left.len());
            let tl: f64 = m.tau_left[t_lo..t_hi].iter().sum();
            let tr: f64 = m.tau_right[t_lo..t_hi].iter().sum();
            let tot = tl + tr;
            let pol = if tl > tr * 1.15 {
                '+'
            } else if tr > tl * 1.15 {
                '-'
            } else {
                '.'
            };
            let pos = ((k + 1) as u64) * bp;
            BarrierCall {
                chrom: mat.chrom.clone(),
                start: pos.saturating_sub(bp / 2).min(mat.chrom_len_bp),
                end: (pos + bp / 2).min(mat.chrom_len_bp),
                insulation_prominence: prom,
                polarity: pol,
                tau_left: tl,
                tau_right: tr,
                tau_total: tot,
                log2_insulation: sk,
            }
        })
        .collect()
}

/// Run the full multigrid 1D + local 2D biophysical deconvolution pipeline on one chromosome.
pub fn call_chrom_biophysical(
    bundle: &ChromBundle,
    cfg: &BiophysicalConfig,
) -> ChromBiophysicalResult {
    let model = fit_model_1d(bundle, &cfg.model1d);
    let barriers = detect_insulation_barriers(&bundle.matrix, &bundle.mask, &model);
    let output = deconvolve_chrom(&bundle.matrix, &bundle.mask, &model, &cfg.deconvolve);

    let n_barriers = barriers.len();
    let n_stripes = model.active_right_stripes.len() + model.active_left_stripes.len();
    let anchored_lam_bp = if n_stripes > 0 {
        model.lambda_bins * (model.resolution as f64)
    } else {
        0.0
    };
    let scaling = analyze_ps_scaling(
        &bundle.matrix.chrom,
        &model.p_emp_obs,
        &model.p_emp_denom,
        model.resolution,
        model.ignore_diags,
        anchored_lam_bp,
        model.alpha_psf,
        &cfg.scaling,
    );

    info!(
        chrom = %bundle.matrix.chrom,
        n_bins = bundle.matrix.n_bins,
        nnz = bundle.matrix.nnz(),
        barriers = n_barriers,
        stripes = n_stripes,
        loops = output.loops.len(),
        spikes_rejected = output.n_spikes_rejected,
        sv_blocks = output.sv_candidates.len(),
        global_loop_kb = format_args!("{:.0}", scaling.global_loop_scale_bp / 1_000.0),
        shoulder_prom = format_args!("{:.3}", scaling.shoulder_prominence),
        "Completed biophysical chromosome deconvolution"
    );

    ChromBiophysicalResult {
        chrom: bundle.matrix.chrom.clone(),
        chrom_len_bp: bundle.matrix.chrom_len_bp,
        model,
        barriers,
        output,
        scaling,
    }
}

/// Recompute genome-wide Benjamini–Hochberg q-values across all chromosomes using the sum of
/// per-chromosome `M_eff` hypothesis counts, filtering to `q <= fdr`.
pub fn apply_global_bh_fdr(loops: &mut Vec<BiophysicalLoop>, total_m_eff: usize, fdr: f64) {
    if loops.is_empty() {
        return;
    }
    let p_vals: Vec<f64> = loops.iter().map(|l| l.p_value).collect();
    let q_vals = crate::psf::benjamini_hochberg_meff(&p_vals, total_m_eff);
    let mut keep = Vec::with_capacity(loops.len());
    for (mut l, q) in loops.drain(..).zip(q_vals) {
        if q <= fdr {
            l.q_value = q;
            keep.push(l);
        }
    }
    *loops = keep;
}

/// Write deconvolved chromatin loops / microcompartments in rich BEDPE format.
pub fn write_loops_bedpe<W: Write>(mut w: W, loops: &[BiophysicalLoop]) -> io::Result<()> {
    writeln!(
        w,
        "chrom1\tstart1\tend1\tchrom2\tstart2\tend2\tname\tscore\tstrand1\tstrand2\t\
         summit_obs\tsummit_mu0\tsupport_obs\tsupport_mu_null\trel_occupancy\t\
         extrusion_pred\textrusion_fraction\taffinity_occupancy\tlrt\tp_value\tq_value\t\
         halo_deviance_frac\tcomponent_tethers\tabs_loop_prob\tdirect_fraction\tdirect_spring_k\thub_size"
    )?;
    for (idx, l) in loops.iter().enumerate() {
        writeln!(
            w,
            "{}\t{}\t{}\t{}\t{}\t{}\tloop_{}\t{:.6}\t.\t.\t\
             {:.0}\t{:.6}\t{:.0}\t{:.6}\t{:.6}\t\
             {:.6}\t{:.4}\t{:.6}\t{:.4}\t{:.6e}\t{:.6e}\t\
             {:.4}\t{}\t{:.5}\t{:.4}\t{:.5}\t{}",
            l.chrom,
            l.start1,
            l.end1,
            l.chrom,
            l.start2,
            l.end2,
            idx + 1,
            l.rel_occupancy,
            l.summit_obs,
            l.summit_mu0,
            l.support_obs,
            l.support_mu_null,
            l.rel_occupancy,
            l.extrusion_pred,
            l.extrusion_fraction,
            l.affinity_occupancy,
            l.lrt,
            l.p_value,
            l.q_value,
            l.halo_deviance_frac,
            l.component_tethers,
            l.abs_loop_prob,
            l.direct_fraction,
            l.direct_spring_k,
            l.hub_size,
        )?;
    }
    w.flush()
}

/// Write header line for canonical TAD barriers BED output.
pub fn write_barriers_bed_header<W: Write>(w: &mut W) -> io::Result<()> {
    writeln!(
        w,
        "chrom\tstart\tend\tname\tinsulation_prominence\tpolarity\ttau_left\ttau_right\ttau_total\tlog2_insulation"
    )
}

/// Stream one chromosome's canonical TAD barriers in BED format,
/// incrementing `next_id` deterministically so whole-genome callers never retain `Model1D` in RAM.
pub fn write_chrom_barriers_bed<W: Write>(
    w: &mut W,
    barriers: &[BarrierCall],
    next_id: &mut usize,
) -> io::Result<()> {
    for b in barriers {
        *next_id += 1;
        writeln!(
            w,
            "{}\t{}\t{}\tbarrier_{}\t{:.4}\t{}\t{:.4}\t{:.4}\t{:.4}\t{:.4}",
            b.chrom,
            b.start,
            b.end,
            *next_id,
            b.insulation_prominence,
            b.polarity,
            b.tau_left,
            b.tau_right,
            b.tau_total,
            b.log2_insulation
        )?;
    }
    Ok(())
}

/// Write canonical TAD barriers in BED format.
pub fn write_barriers_bed<W: Write>(mut w: W, results: &[ChromBiophysicalResult]) -> io::Result<()> {
    write_barriers_bed_header(&mut w)?;
    let mut id = 0usize;
    for res in results {
        write_chrom_barriers_bed(&mut w, &res.barriers, &mut id)?;
    }
    w.flush()
}

/// Write header line for directional 1D extrusion stripes BED output.
pub fn write_stripes_bed_header<W: Write>(w: &mut W) -> io::Result<()> {
    writeln!(w, "chrom\tstart\tend\tname\tgamma\tdirection\tlambda_bp")
}

/// Stream one chromosome's directional 1D extrusion stripes `(gamma_right, gamma_left)` in
/// coordinate-sorted BED format, incrementing `next_id` deterministically.
pub fn write_chrom_stripes_bed<W: Write>(
    w: &mut W,
    chrom: &str,
    chrom_len_bp: u64,
    m: &Model1D,
    next_id: &mut usize,
) -> io::Result<()> {
    let bp = m.resolution;
    let lam_bp = m.lambda_bins * (bp as f64);
    let mut entries: Vec<(u64, u64, f64, char)> = Vec::with_capacity(
        m.active_right_stripes.len() + m.active_left_stripes.len(),
    );
    for &i in &m.active_right_stripes {
        let s = ((i as u64) * bp).min(chrom_len_bp);
        let e = (s + bp).min(chrom_len_bp);
        entries.push((s, e, m.gamma_right[i], '+'));
    }
    for &j in &m.active_left_stripes {
        let s = ((j as u64) * bp).min(chrom_len_bp);
        let e = (s + bp).min(chrom_len_bp);
        entries.push((s, e, m.gamma_left[j], '-'));
    }
    entries.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.3.cmp(&b.3)));
    for (s, e, g, dir) in entries {
        *next_id += 1;
        writeln!(
            w,
            "{}\t{}\t{}\tstripe_{}\t{:.4}\t{}\t{:.0}",
            chrom, s, e, *next_id, g, dir, lam_bp
        )?;
    }
    Ok(())
}

/// Write directional 1D extrusion stripes `(gamma_right, gamma_left)` in coordinate-sorted BED format.
pub fn write_stripes_bed<W: Write>(mut w: W, results: &[ChromBiophysicalResult]) -> io::Result<()> {
    write_stripes_bed_header(&mut w)?;
    let mut id = 0usize;
    for res in results {
        write_chrom_stripes_bed(&mut w, &res.chrom, res.chrom_len_bp, &res.model, &mut id)?;
    }
    w.flush()
}

/// Write quarantined off-diagonal SV candidate blocks in BEDPE format.
pub fn write_sv_bedpe<W: Write>(mut w: W, svs: &[SvCandidate]) -> io::Result<()> {
    writeln!(
        w,
        "chrom1\tstart1\tend1\tchrom2\tstart2\tend2\tname\tfold\tstrand1\tstrand2\tobserved\texpected\treason"
    )?;
    for (idx, s) in svs.iter().enumerate() {
        writeln!(
            w,
            "{}\t{}\t{}\t{}\t{}\t{}\tsv_{}\t{:.3}\t.\t.\t{:.0}\t{:.2}\t{}",
            s.chrom,
            s.start1,
            s.end1,
            s.chrom,
            s.start2,
            s.end2,
            idx + 1,
            s.fold,
            s.observed,
            s.expected,
            s.reason
        )?;
    }
    w.flush()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix::{BandMatrix, BinMask};
    use crate::psf::{PolymerPsfConfig, psf_taper_radius_bins, rouse_bridge_raw};

    fn make_synthetic_bundle() -> ChromBundle {
        let n = 120usize;
        let max_d = 60usize;
        let psf_cfg = PolymerPsfConfig::default();
        let r1 = psf_taper_radius_bins(30_000.0, 1_000, &psf_cfg);
        let peak1 = rouse_bridge_raw(30, 60, 30, 60, 1_000, 1.2, &psf_cfg);
        let mut trips = Vec::new();
        for i in 0..n {
            for j in (i + 1)..=(i + max_d).min(n - 1) {
                let d = (j - i) as f64;
                let mut mu = 35.0 * d.powf(-1.15);
                let l1 = i.abs_diff(30) + j.abs_diff(60);
                if l1 <= r1 {
                    let taper =
                        0.5 * (1.0 + (std::f64::consts::PI * (l1 as f64) / ((r1 + 1) as f64)).cos());
                    let psi = rouse_bridge_raw(30, 60, i, j, 1_000, 1.2, &psf_cfg) / peak1 * taper;
                    mu += 30.0 * psi;
                }
                let y = mu.round();
                if y > 0.0 {
                    trips.push((i as u32, j as u32, y as f32));
                }
            }
        }
        let mat = BandMatrix::from_triplets("chrDet".into(), (n as u64) * 1_000, 1_000, n, max_d, &trips);
        let mask = BinMask::from_valid(vec![true; n], 1_000);
        ChromBundle {
            matrix: mat,
            mask,
            coarse_cis: None,
        }
    }

    #[test]
    fn apply_global_bh_fdr_filters_and_updates_q_values() {
        let make_l = |p: f64, b1: u32, b2: u32| BiophysicalLoop {
            chrom: "chr1".into(),
            start1: (b1 as u64) * 1_000,
            end1: (b1 as u64 + 1) * 1_000,
            start2: (b2 as u64) * 1_000,
            end2: (b2 as u64 + 1) * 1_000,
            bin1: b1,
            bin2: b2,
            summit_obs: 30.0,
            summit_mu0: 5.0,
            support_obs: 90.0,
            support_mu_null: 20.0,
            rel_occupancy: 1.0,
            extrusion_pred: 0.5,
            extrusion_fraction: 0.5,
            affinity_occupancy: 0.5,
            lrt: 40.0,
            p_value: p,
            q_value: 0.01,
            halo_deviance_frac: 0.5,
            component_tethers: 1,
            abs_loop_prob: 0.1,
            direct_fraction: 1.0,
            direct_spring_k: 0.2,
            hub_size: 2,
        };
        let mut loops = vec![make_l(1e-6, 10, 50), make_l(1e-4, 20, 60), make_l(1e-2, 30, 70)];
        apply_global_bh_fdr(&mut loops, 1_000, 0.05);
        assert_eq!(loops.len(), 2, "expected 2 loops surviving global BH at M_eff=1000");
        assert!((loops[0].q_value - 1e-3).abs() < 1e-12);
        assert!((loops[1].q_value - 0.05).abs() < 1e-12);
    }

    #[test]
    fn streaming_writers_match_batch_writers_byte_for_byte() {
        let bundle = make_synthetic_bundle();
        let res = call_chrom_biophysical(&bundle, &BiophysicalConfig::default());

        let mut batch_bar = Vec::new();
        write_barriers_bed(&mut batch_bar, std::slice::from_ref(&res)).unwrap();
        let mut stream_bar = Vec::new();
        write_barriers_bed_header(&mut stream_bar).unwrap();
        let mut bid = 0usize;
        write_chrom_barriers_bed(&mut stream_bar, &res.barriers, &mut bid).unwrap();
        assert_eq!(batch_bar, stream_bar);

        let mut batch_str = Vec::new();
        write_stripes_bed(&mut batch_str, std::slice::from_ref(&res)).unwrap();
        let mut stream_str = Vec::new();
        write_stripes_bed_header(&mut stream_str).unwrap();
        let mut sid = 0usize;
        write_chrom_stripes_bed(&mut stream_str, &res.chrom, res.chrom_len_bp, &res.model, &mut sid)
            .unwrap();
        assert_eq!(batch_str, stream_str);

        let mut bedpe = Vec::new();
        write_loops_bedpe(&mut bedpe, &res.output.loops).unwrap();
        let bedpe_str = String::from_utf8(bedpe).unwrap();
        assert!(bedpe_str.starts_with("chrom1\tstart1\tend1\t"));
        assert!(bedpe_str.contains("abs_loop_prob\tdirect_fraction\tdirect_spring_k\thub_size"));
    }

    #[test]
    fn call_chrom_biophysical_is_bit_deterministic_across_thread_counts() {
        let bundle = make_synthetic_bundle();
        let cfg = BiophysicalConfig::default();

        let run_in_pool = |n_threads: usize| -> (Vec<u8>, Vec<u8>, Vec<u8>) {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(n_threads)
                .build()
                .unwrap();
            let res = pool.install(|| call_chrom_biophysical(&bundle, &cfg));
            let mut b_loops = Vec::new();
            let mut b_bars = Vec::new();
            let mut b_strs = Vec::new();
            write_loops_bedpe(&mut b_loops, &res.output.loops).unwrap();
            write_barriers_bed(&mut b_bars, std::slice::from_ref(&res)).unwrap();
            write_stripes_bed(&mut b_strs, std::slice::from_ref(&res)).unwrap();
            (b_loops, b_bars, b_strs)
        };

        let out_t1 = run_in_pool(1);
        let out_t4 = run_in_pool(4);
        assert_eq!(out_t1.0, out_t4.0, "BEDPE output differed between -t 1 and -t 4");
        assert_eq!(out_t1.1, out_t4.1, "Barriers BED differed between -t 1 and -t 4");
        assert_eq!(out_t1.2, out_t4.2, "Stripes BED differed between -t 1 and -t 4");
    }

    #[test]
    fn insulation_barriers_recovers_tad_boundary_and_ignores_masked_gap() {
        // 120 bins at 10 kb (`1.2 Mb`), strong TAD boundary at edge 59.5 (`3x` drop across bin 60),
        // plus a 6-bin masked assembly gap at `90..96`.
        let n = 120usize;
        let res = 10_000u64;
        let max_d = 40usize;
        let mut valid = vec![true; n];
        for slot in &mut valid[90..96] {
            *slot = false;
        }
        let mut trips = Vec::new();
        for i in 0..n {
            if !valid[i] {
                continue;
            }
            for (j, &vj_ok) in valid.iter().enumerate().take((i + max_d).min(n - 1) + 1).skip(i + 1) {
                if !vj_ok {
                    continue;
                }
                let d = (j - i) as f64;
                let cross = i < 60 && j >= 60;
                let mu = 250.0 * d.powf(-1.05) * if cross { 0.30 } else { 1.0 };
                trips.push((i as u32, j as u32, mu.round() as f32));
            }
        }
        let mat = BandMatrix::from_triplets("chrIns".into(), (n as u64) * res, res, n, max_d, &trips);
        let mask = BinMask::from_valid(valid, res);
        let bundle = ChromBundle {
            matrix: mat,
            mask,
            coarse_cis: None,
        };
        let model = fit_model_1d(&bundle, &Model1DConfig::default());
        let bars = detect_insulation_barriers(&bundle.matrix, &bundle.mask, &model);
        assert!(
            bars.iter().any(|b| b.start.abs_diff(600_000) <= 15_000 && b.insulation_prominence > 0.5),
            "expected canonical TAD boundary near 600 kb, got {bars:?}"
        );
        assert!(
            bars.iter().all(|b| b.start.abs_diff(900_000) > 10_000 && b.start.abs_diff(960_000) > 10_000),
            "masked gap edges must not trigger fake insulation boundaries: {bars:?}"
        );
    }

    #[test]
    fn insulation_barriers_multislab_is_bit_deterministic_and_li_handles_degenerate_input() {
        // Verify Li threshold handles identical/extreme inputs cleanly without NaN/+Inf.
        assert!((li_threshold(&[2.0, 2.0, 2.0, 2.0]) - 2.0).abs() < 1e-9);
        assert!(li_threshold(&[1e-9, 1e12, 1e12, 1e12]).is_finite());

        // Verify multi-slab (`n = 2400 > SLAB_ROWS = 2048`) insulation barrier detection is
        // bit-identical across thread counts `-t 1` vs `-t 4`.
        let n = 2_400usize;
        let res = 10_000u64;
        let max_d = 30usize;
        let mut trips = Vec::new();
        for i in 0..n {
            for j in (i + 1)..=(i + max_d).min(n - 1) {
                let d = (j - i) as f64;
                let cross = (i < 1_000 && j >= 1_000) || (i < 2_100 && j >= 2_100);
                let mu = 120.0 * d.powf(-1.05) * if cross { 0.30 } else { 1.0 };
                trips.push((i as u32, j as u32, mu.round() as f32));
            }
        }
        let mat = BandMatrix::from_triplets("chrMulti".into(), (n as u64) * res, res, n, max_d, &trips);
        let mask = BinMask::from_valid(vec![true; n], res);
        let bundle = ChromBundle {
            matrix: mat,
            mask,
            coarse_cis: None,
        };
        let model = fit_model_1d(&bundle, &Model1DConfig::default());

        let run_bars = |n_threads: usize| -> Vec<u8> {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(n_threads)
                .build()
                .unwrap();
            let bars = pool.install(|| detect_insulation_barriers(&bundle.matrix, &bundle.mask, &model));
            assert!(
                bars.iter().any(|b| b.start.abs_diff(21_000_000) <= 20_000),
                "expected boundary near 21 Mb (second slab), got {bars:?}"
            );
            let mut buf = Vec::new();
            write_barriers_bed_header(&mut buf).unwrap();
            let mut id = 0usize;
            write_chrom_barriers_bed(&mut buf, &bars, &mut id).unwrap();
            buf
        };
        let b1 = run_bars(1);
        let b4 = run_bars(4);
        assert_eq!(b1, b4, "multi-slab insulation barriers differed between -t 1 and -t 4");
    }
}
