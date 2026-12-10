//! End-to-end chromosome biophysical loop, barrier, stripe, and SV calling pipeline
//! plus BEDPE / BED output writers.

use std::io::{self, Write};

use tracing::info;

use crate::deconvolve::{BiophysicalLoop, DeconvolveConfig, DeconvolveOutput, SvCandidate, deconvolve_chrom};
use crate::matrix::ChromBundle;
use crate::model1d::{Model1D, Model1DConfig, fit_model_1d};
use crate::ps_scaling::{PsScalingConfig, PsScalingSummary, analyze_ps_scaling};

/// Top-level configuration for `rusty-loops`.
#[derive(Debug, Clone, Default)]
pub struct BiophysicalConfig {
    pub model1d: Model1DConfig,
    pub deconvolve: DeconvolveConfig,
    pub scaling: PsScalingConfig,
}

/// Complete per-chromosome biophysical deconvolution result.
#[derive(Debug, Clone)]
pub struct ChromBiophysicalResult {
    pub chrom: String,
    pub chrom_len_bp: u64,
    pub model: Model1D,
    pub output: DeconvolveOutput,
    pub scaling: PsScalingSummary,
}

/// Run the full multigrid 1D + local 2D biophysical deconvolution pipeline on one chromosome.
pub fn call_chrom_biophysical(
    bundle: &ChromBundle,
    cfg: &BiophysicalConfig,
) -> ChromBiophysicalResult {
    let mut model = fit_model_1d(bundle, &cfg.model1d);
    let output = deconvolve_chrom(&bundle.matrix, &bundle.mask, &mut model, &cfg.deconvolve);

    let n_barriers = model
        .tau_left
        .iter()
        .zip(&model.tau_right)
        .filter(|&(l, r)| l + r > 0.0)
        .count();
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
        unanchored_loop_kb = format_args!("{:.0}", scaling.unanchored_loop_size_bp / 1_000.0),
        shoulder_prom = format_args!("{:.3}", scaling.shoulder_prominence),
        "Completed biophysical chromosome deconvolution"
    );

    ChromBiophysicalResult {
        chrom: bundle.matrix.chrom.clone(),
        chrom_len_bp: bundle.matrix.chrom_len_bp,
        model,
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

/// Write directional 1D barriers `(tau_left, tau_right)` in BED format.
pub fn write_barriers_bed<W: Write>(mut w: W, results: &[ChromBiophysicalResult]) -> io::Result<()> {
    writeln!(
        w,
        "chrom\tstart\tend\tname\ttau_total\tpolarity\ttau_left\ttau_right"
    )?;
    let mut id = 0usize;
    for res in results {
        let m = &res.model;
        let bp = m.resolution;
        for k in 0..m.tau_left.len() {
            let tl = m.tau_left[k];
            let tr = m.tau_right[k];
            let tot = tl + tr;
            if tot <= 1e-4 {
                continue;
            }
            id += 1;
            let pos = ((k + 1) as u64) * bp;
            let pol = if tl > tr * 1.15 {
                "+"
            } else if tr > tl * 1.15 {
                "-"
            } else {
                "."
            };
            let start = pos.saturating_sub(bp / 2).min(res.chrom_len_bp);
            let end = (pos + bp / 2).min(res.chrom_len_bp);
            writeln!(
                w,
                "{}\t{}\t{}\tbarrier_{}\t{:.4}\t{}\t{:.4}\t{:.4}",
                res.chrom,
                start,
                end,
                id,
                tot,
                pol,
                tl,
                tr
            )?;
        }
    }
    w.flush()
}

/// Write directional 1D extrusion stripes `(gamma_right, gamma_left)` in coordinate-sorted BED format.
pub fn write_stripes_bed<W: Write>(mut w: W, results: &[ChromBiophysicalResult]) -> io::Result<()> {
    writeln!(w, "chrom\tstart\tend\tname\tgamma\tdirection\tlambda_bp")?;
    let mut id = 0usize;
    for res in results {
        let m = &res.model;
        let bp = m.resolution;
        let lam_bp = m.lambda_bins * (bp as f64);
        let mut entries: Vec<(u64, u64, f64, char)> = Vec::with_capacity(
            m.active_right_stripes.len() + m.active_left_stripes.len(),
        );
        for &i in &m.active_right_stripes {
            let s = ((i as u64) * bp).min(res.chrom_len_bp);
            let e = (s + bp).min(res.chrom_len_bp);
            entries.push((s, e, m.gamma_right[i], '+'));
        }
        for &j in &m.active_left_stripes {
            let s = ((j as u64) * bp).min(res.chrom_len_bp);
            let e = (s + bp).min(res.chrom_len_bp);
            entries.push((s, e, m.gamma_left[j], '-'));
        }
        entries.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.3.cmp(&b.3)));
        for (s, e, g, dir) in entries {
            id += 1;
            writeln!(
                w,
                "{}\t{}\t{}\tstripe_{}\t{:.4}\t{}\t{:.0}",
                res.chrom, s, e, id, g, dir, lam_bp
            )?;
        }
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
