#![forbid(unsafe_code)]
use std::collections::HashSet;
use std::fs::File;
use std::io::BufWriter;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use clap::Parser;
use tracing::info;
use tracing_subscriber::EnvFilter;

use rusty_loops_core::caller::{
    BiophysicalConfig, apply_global_bh_fdr, call_chrom_biophysical, write_barriers_bed,
    write_loops_bedpe, write_stripes_bed, write_sv_bedpe,
};
use rusty_loops_core::io::{
    CoolerLoadOptions, CoolerReader, PairsLoadOptions, load_pairs_file, read_chrom_sizes,
};
use rusty_loops_core::ps_scaling::{GenomePsPool, write_scaling_tsv};

#[derive(Debug, Parser)]
#[command(
    name = "rusty-loops",
    version,
    about = "Pure-Rust biophysical deconvolution of chromatin loops, stripes, barriers, and microcompartments"
)]
struct Cli {
    /// Input `.mcool`/`.cool` URI (e.g. `file.mcool::resolutions/1000`) or `.pairs`/`.pairs.gz`
    input: String,

    /// Output loops BEDPE path
    #[arg(short = 'o', long = "output")]
    output: PathBuf,

    /// Optional output path for directional 1D barriers BED
    #[arg(long = "barriers-out")]
    barriers_out: Option<PathBuf>,

    /// Optional output path for directional 1D extrusion stripes BED
    #[arg(long = "stripes-out")]
    stripes_out: Option<PathBuf>,

    /// Optional output path for quarantined off-diagonal SV blocks BEDPE
    #[arg(long = "sv-out")]
    sv_out: Option<PathBuf>,

    /// Optional output path for per-chromosome & genome-wide P(s) log-derivative scaling TSV
    #[arg(long = "scaling-out")]
    scaling_out: Option<PathBuf>,

    /// AbLE absolute looping probability calibration factor (default: 0.25)
    #[arg(long = "able-k", default_value_t = 0.25)]
    able_k: f64,

    /// Effective cross-linking/capture length scale v0_eff in bp for Polovnikov dip density (default: 1500)
    #[arg(long = "capture-len-bp", default_value_t = 1500.0)]
    capture_len_bp: f64,

    /// Resolution in base pairs (required for `.pairs`/`.pairs.gz` or `.mcool` without `::resolutions/<bp>`)
    #[arg(short = 'r', long = "resolution")]
    resolution: Option<u64>,

    /// Comma-separated subset of chromosomes to process
    #[arg(short = 'c', long = "chroms", value_delimiter = ',')]
    chroms: Vec<String>,

    /// Maximum genomic interaction distance in bp (default: 2 Mb at <=2 kb, 5 Mb at >2 kb)
    #[arg(long = "max-dist")]
    max_dist_bp: Option<u64>,

    /// Minimum genomic interaction distance in bp
    #[arg(long = "min-dist")]
    min_dist_bp: Option<u64>,

    /// Target Benjamini–Hochberg FDR threshold
    #[arg(long = "fdr", default_value_t = 0.05)]
    fdr: f64,

    /// Initial matched-filter z-score threshold
    #[arg(long = "z-init", default_value_t = 3.5)]
    z_init: f64,

    /// Cooler balancing weight column name used for masked-bin detection and warm-start
    #[arg(long = "weight-name", default_value = "weight")]
    weight_name: String,

    /// Optional `.chrom.sizes` file for `.pairs`/`.pairs.gz` inputs
    #[arg(long = "chrom-sizes")]
    chrom_sizes: Option<PathBuf>,

    /// Disable post-1D-barrier SV quarantine
    #[arg(long = "no-sv-quarantine")]
    no_sv_quarantine: bool,

    /// Disable polymer halo-consistency 1-bin spike filter
    #[arg(long = "no-spike-filter")]
    no_spike_filter: bool,

    /// Number of Rayon worker threads (default: all logical cores; output is 100% deterministic)
    #[arg(short = 't', long = "threads")]
    threads: Option<usize>,

    /// Verbose progress logging
    #[arg(short = 'v', long = "verbose")]
    verbose: bool,
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    let level = if cli.verbose { "info" } else { "warn" };
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(level)))
        .with_target(true)
        .init();

    if let Some(t) = cli.threads {
        rayon::ThreadPoolBuilder::new()
            .num_threads(t.max(1))
            .build_global()
            .context("Failed to initialize Rayon thread pool")?;
    }

    if !cli.fdr.is_finite() || cli.fdr <= 0.0 || cli.fdr > 1.0 {
        bail!("--fdr must be finite and in (0, 1], got {}", cli.fdr);
    }
    if let Some(r) = cli.resolution
        && r == 0
    {
        bail!("--resolution must be > 0");
    }
    if let (Some(mn), Some(mx)) = (cli.min_dist_bp, cli.max_dist_bp)
        && mn >= mx
    {
        bail!("--min-dist ({mn}) must be strictly less than --max-dist ({mx})");
    }

    if !cli.able_k.is_finite() || cli.able_k <= 0.0 {
        bail!("--able-k must be finite and > 0, got {}", cli.able_k);
    }
    if !cli.capture_len_bp.is_finite() || cli.capture_len_bp <= 0.0 {
        bail!(
            "--capture-len-bp must be finite and > 0, got {}",
            cli.capture_len_bp
        );
    }

    let mut dedup_chroms = Vec::new();
    let mut seen_chroms = HashSet::new();
    for c in &cli.chroms {
        if seen_chroms.insert(c.clone()) {
            dedup_chroms.push(c.clone());
        }
    }

    let t0 = Instant::now();
    let mut cfg = BiophysicalConfig::default();
    cfg.deconvolve.fdr = cli.fdr;
    cfg.deconvolve.z_init = cli.z_init;
    cfg.deconvolve.min_dist_bp = cli.min_dist_bp;
    cfg.deconvolve.max_dist_bp = cli.max_dist_bp;
    cfg.deconvolve.quarantine_sv = !cli.no_sv_quarantine;
    cfg.deconvolve.filter_spikes = !cli.no_spike_filter;
    cfg.deconvolve.able_k = cli.able_k;
    cfg.scaling.capture_len_bp = cli.capture_len_bp;

    let is_pairs = cli.input.ends_with(".pairs")
        || cli.input.ends_with(".pairs.gz")
        || cli.input.ends_with(".pairs.bgz");

    let mut all_loops = Vec::new();
    let mut all_svs = Vec::new();
    let mut all_results = Vec::new();
    let mut ps_pool: Option<GenomePsPool> = None;
    let mut total_m_eff = 0usize;
    let mut n_chroms_run = 0usize;

    if is_pairs {
        let res = cli
            .resolution
            .context("--resolution is required for .pairs/.pairs.gz inputs")?;
        let max_dist_bp = cli
            .max_dist_bp
            .unwrap_or(if res <= 2_000 { 2_000_000 } else { 5_000_000 });
        let max_dist_bins = (max_dist_bp / res.max(1)) as usize;
        let chrom_sizes = match &cli.chrom_sizes {
            Some(p) => read_chrom_sizes(p)?,
            None => Default::default(),
        };
        let bundles = load_pairs_file(
            &PathBuf::from(&cli.input),
            &PairsLoadOptions {
                resolution: res,
                max_dist_bins,
                chrom_filter: dedup_chroms.clone(),
                chrom_sizes,
            },
        )?;
        for bundle in bundles {
            let r = call_chrom_biophysical(&bundle, &cfg);
            total_m_eff += r.output.m_eff;
            n_chroms_run += 1;
            all_loops.extend(r.output.loops.clone());
            all_svs.extend(r.output.sv_candidates.clone());
            if cli.scaling_out.is_some() {
                let has_st =
                    !r.model.active_right_stripes.is_empty() || !r.model.active_left_stripes.is_empty();
                let pool = ps_pool
                    .get_or_insert_with(|| GenomePsPool::new(r.model.resolution, r.model.ignore_diags));
                pool.push_chrom(
                    r.scaling.clone(),
                    &r.model.p_emp_obs,
                    &r.model.p_emp_denom,
                    r.chrom_len_bp,
                    has_st,
                );
            }
            if cli.barriers_out.is_some() || cli.stripes_out.is_some() {
                all_results.push(r);
            }
        }
    } else {
        let reader = CoolerReader::open(&cli.input, cli.resolution)?;
        let res = reader.resolution();
        let max_dist_bp = cli
            .max_dist_bp
            .unwrap_or(if res <= 2_000 { 2_000_000 } else { 5_000_000 });
        let max_dist_bins = (max_dist_bp / res.max(1)) as usize;
        let load_opts = CoolerLoadOptions {
            weight_name: cli.weight_name.clone(),
            max_dist_bins,
            build_coarse_cis: true,
        };
        let target_chroms: Vec<String> = if dedup_chroms.is_empty() {
            reader.chroms().iter().map(|c| c.name.clone()).collect()
        } else {
            dedup_chroms.clone()
        };

        for chrom in &target_chroms {
            let t_load = Instant::now();
            let bundle = reader.load_chrom(chrom, &load_opts)?;
            info!(
                chrom = %chrom,
                n_bins = bundle.matrix.n_bins,
                nnz = bundle.matrix.nnz(),
                csr_mb = format_args!("{:.1}", bundle.matrix.heap_bytes() as f64 / 1e6),
                load_secs = format_args!("{:.3}", t_load.elapsed().as_secs_f64()),
                "Loaded chromosome f32 banded CSR"
            );
            let r = call_chrom_biophysical(&bundle, &cfg);
            total_m_eff += r.output.m_eff;
            n_chroms_run += 1;
            all_loops.extend(r.output.loops.clone());
            all_svs.extend(r.output.sv_candidates.clone());
            if cli.scaling_out.is_some() {
                let has_st =
                    !r.model.active_right_stripes.is_empty() || !r.model.active_left_stripes.is_empty();
                let pool = ps_pool
                    .get_or_insert_with(|| GenomePsPool::new(r.model.resolution, r.model.ignore_diags));
                pool.push_chrom(
                    r.scaling.clone(),
                    &r.model.p_emp_obs,
                    &r.model.p_emp_denom,
                    r.chrom_len_bp,
                    has_st,
                );
            }
            if cli.barriers_out.is_some() || cli.stripes_out.is_some() {
                all_results.push(r);
            }
        }
    }

    // Apply genome-wide BH-FDR across all processed chromosomes to control global FDR strictly.
    if n_chroms_run > 1 {
        apply_global_bh_fdr(&mut all_loops, total_m_eff, cfg.deconvolve.fdr);
    }

    write_loops_bedpe(BufWriter::new(File::create(&cli.output)?), &all_loops)?;
    if let Some(ref p) = cli.barriers_out {
        write_barriers_bed(BufWriter::new(File::create(p)?), &all_results)?;
    }
    if let Some(ref p) = cli.stripes_out {
        write_stripes_bed(BufWriter::new(File::create(p)?), &all_results)?;
    }
    if let Some(ref p) = cli.sv_out {
        write_sv_bedpe(BufWriter::new(File::create(p)?), &all_svs)?;
    }
    if let (Some(p), Some(pool)) = (&cli.scaling_out, &ps_pool) {
        write_scaling_tsv(BufWriter::new(File::create(p)?), pool, &cfg.scaling)?;
    }

    info!(
        total_loops = all_loops.len(),
        total_svs = all_svs.len(),
        elapsed_secs = format_args!("{:.3}", t0.elapsed().as_secs_f64()),
        "Finished rusty-loops"
    );
    Ok(())
}
