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
    let model = fit_model_1d(bundle, &cfg.model1d);
    let output = deconvolve_chrom(&bundle.matrix, &bundle.mask, &model, &cfg.deconvolve);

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
        global_loop_kb = format_args!("{:.0}", scaling.global_loop_scale_bp / 1_000.0),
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

/// Write header line for directional 1D barriers BED output.
pub fn write_barriers_bed_header<W: Write>(w: &mut W) -> io::Result<()> {
    writeln!(
        w,
        "chrom\tstart\tend\tname\ttau_total\tpolarity\ttau_left\ttau_right"
    )
}

/// Stream one chromosome's directional 1D barriers `(tau_left, tau_right)` in BED format,
/// incrementing `next_id` deterministically so whole-genome callers never retain `Model1D` in RAM.
pub fn write_chrom_barriers_bed<W: Write>(
    w: &mut W,
    chrom: &str,
    chrom_len_bp: u64,
    m: &Model1D,
    next_id: &mut usize,
) -> io::Result<()> {
    let bp = m.resolution;
    for k in 0..m.tau_left.len() {
        let tl = m.tau_left[k];
        let tr = m.tau_right[k];
        let tot = tl + tr;
        if tot <= 1e-4 {
            continue;
        }
        *next_id += 1;
        let pos = ((k + 1) as u64) * bp;
        let pol = if tl > tr * 1.15 {
            "+"
        } else if tr > tl * 1.15 {
            "-"
        } else {
            "."
        };
        let start = pos.saturating_sub(bp / 2).min(chrom_len_bp);
        let end = (pos + bp / 2).min(chrom_len_bp);
        writeln!(
            w,
            "{}\t{}\t{}\tbarrier_{}\t{:.4}\t{}\t{:.4}\t{:.4}",
            chrom, start, end, *next_id, tot, pol, tl, tr
        )?;
    }
    Ok(())
}

/// Write directional 1D barriers `(tau_left, tau_right)` in BED format.
pub fn write_barriers_bed<W: Write>(mut w: W, results: &[ChromBiophysicalResult]) -> io::Result<()> {
    write_barriers_bed_header(&mut w)?;
    let mut id = 0usize;
    for res in results {
        write_chrom_barriers_bed(&mut w, &res.chrom, res.chrom_len_bp, &res.model, &mut id)?;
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
        write_chrom_barriers_bed(&mut stream_bar, &res.chrom, res.chrom_len_bp, &res.model, &mut bid)
            .unwrap();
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
}
