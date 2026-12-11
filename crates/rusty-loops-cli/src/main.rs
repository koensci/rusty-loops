#![forbid(unsafe_code)]
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use clap::Parser;
use tracing::info;
use tracing_subscriber::EnvFilter;

use rusty_loops_core::caller::{
    BiophysicalConfig, apply_global_bh_fdr, call_chrom_biophysical, write_barriers_bed_header,
    write_chrom_barriers_bed, write_chrom_stripes_bed, write_loops_bedpe, write_stripes_bed_header,
    write_sv_bedpe,
};
use rusty_loops_core::hub_network::{ChromHubCache, annotate_hub_network_from_caches};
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

    /// Output loops BEDPE path (`-` writes to stdout)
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

    /// Minimum fold enrichment at loop summit over local null background (default: 1.5)
    #[arg(long = "min-summit-fold", default_value_t = 1.5)]
    min_summit_fold: f64,

    /// L1 barrier sparsity z-score threshold (default: 3.5)
    #[arg(long = "barrier-l1-z", default_value_t = 3.5)]
    barrier_l1_z: f64,

    /// L1 directional extrusion stripe sparsity z-score threshold (default: 6.0)
    #[arg(long = "stripe-l1-z", default_value_t = 6.0)]
    stripe_l1_z: f64,

    /// Effective chromatin persistence length l_p in bp for Rouse-bridge PSF (default: 1500)
    #[arg(long = "lp-bp", default_value_t = 1500.0)]
    lp_bp: f64,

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

    /// Enable experimental adaptive 3-scale Rouse-bridge PSF selection during OMP refinement
    #[arg(long = "multiscale-psf")]
    multiscale_psf: bool,

    /// Disable hybrid 2D local pedestal (7-of-8 trimmed Donut + strictly interior post-OMP Lower-Left quadrant)
    #[arg(long = "no-hybrid-pedestal")]
    no_hybrid_pedestal: bool,

    /// Maximum active tethers deconvolved per connected PSF-overlap component (default: 256; set 1 for single-pass ablation)
    #[arg(long = "max-component-tethers", default_value_t = 256)]
    max_component_tethers: usize,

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
        .with_writer(std::io::stderr)
        .with_env_filter(EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(level)))
        .with_target(true)
        .init();

    if let Some(t) = cli.threads {
        if t == 0 {
            bail!("--threads must be >= 1");
        }
        rayon::ThreadPoolBuilder::new()
            .num_threads(t)
            .build_global()
            .context("Failed to initialize Rayon thread pool")?;
    }

    if !cli.fdr.is_finite() || cli.fdr <= 0.0 || cli.fdr > 1.0 {
        bail!("--fdr must be finite and in (0, 1], got {}", cli.fdr);
    }
    if !cli.z_init.is_finite() || cli.z_init <= 0.0 {
        bail!("--z-init must be finite and > 0, got {}", cli.z_init);
    }
    if !cli.min_summit_fold.is_finite() || cli.min_summit_fold < 1.0 {
        bail!(
            "--min-summit-fold must be finite and >= 1.0, got {}",
            cli.min_summit_fold
        );
    }
    if !cli.barrier_l1_z.is_finite() || cli.barrier_l1_z <= 0.0 {
        bail!(
            "--barrier-l1-z must be finite and > 0, got {}",
            cli.barrier_l1_z
        );
    }
    if !cli.stripe_l1_z.is_finite() || cli.stripe_l1_z <= 0.0 {
        bail!(
            "--stripe-l1-z must be finite and > 0, got {}",
            cli.stripe_l1_z
        );
    }
    if !cli.lp_bp.is_finite() || cli.lp_bp <= 0.0 {
        bail!("--lp-bp must be finite and > 0, got {}", cli.lp_bp);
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

    if cli.max_component_tethers == 0 {
        bail!("--max-component-tethers must be >= 1");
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
        let trimmed = c.trim();
        if !trimmed.is_empty() && seen_chroms.insert(trimmed.to_string()) {
            dedup_chroms.push(trimmed.to_string());
        }
    }

    let t0 = Instant::now();
    let mut cfg = BiophysicalConfig::default();
    cfg.model1d.barrier_l1_z = cli.barrier_l1_z;
    cfg.model1d.stripe_l1_z = cli.stripe_l1_z;
    cfg.deconvolve.fdr = cli.fdr;
    cfg.deconvolve.z_init = cli.z_init;
    cfg.deconvolve.min_summit_fold = cli.min_summit_fold;
    cfg.deconvolve.psf.lp_bp = cli.lp_bp;
    cfg.deconvolve.min_dist_bp = cli.min_dist_bp;
    cfg.deconvolve.max_dist_bp = cli.max_dist_bp;
    cfg.deconvolve.quarantine_sv = !cli.no_sv_quarantine;
    cfg.deconvolve.filter_spikes = !cli.no_spike_filter;
    cfg.deconvolve.multiscale_psf = cli.multiscale_psf;
    cfg.deconvolve.hybrid_pedestal = !cli.no_hybrid_pedestal;
    cfg.deconvolve.max_tethers_per_component = cli.max_component_tethers;
    cfg.deconvolve.able_k = cli.able_k;
    cfg.scaling.capture_len_bp = cli.capture_len_bp;

    let is_pairs = cli.input.ends_with(".pairs")
        || cli.input.ends_with(".pairs.gz")
        || cli.input.ends_with(".pairs.bgz");

    // Stream barriers and stripes per chromosome so `Model1D` is dropped immediately after each chrom.
    let mut barriers_writer = match &cli.barriers_out {
        Some(p) => {
            let mut w = BufWriter::new(File::create(p)?);
            write_barriers_bed_header(&mut w)?;
            Some(w)
        }
        None => None,
    };
    let mut stripes_writer = match &cli.stripes_out {
        Some(p) => {
            let mut w = BufWriter::new(File::create(p)?);
            write_stripes_bed_header(&mut w)?;
            Some(w)
        }
        None => None,
    };
    let mut barrier_id = 0usize;
    let mut stripe_id = 0usize;

    let mut all_loops = Vec::new();
    let mut all_svs = Vec::new();
    let mut hub_caches: HashMap<String, ChromHubCache> = HashMap::new();
    let mut ps_pool: Option<GenomePsPool> = None;
    let mut total_m_eff = 0usize;
    let mut n_chroms_run = 0usize;

    let mut record_chrom = |r: rusty_loops_core::caller::ChromBiophysicalResult| -> Result<()> {
        total_m_eff += r.output.m_eff;
        n_chroms_run += 1;
        all_loops.extend(r.output.loops);
        all_svs.extend(r.output.sv_candidates);
        if let Some(cache) = r.output.hub_cache {
            hub_caches.insert(r.chrom.clone(), cache);
        }
        if cli.scaling_out.is_some() {
            let has_st =
                !r.model.active_right_stripes.is_empty() || !r.model.active_left_stripes.is_empty();
            let pool = ps_pool
                .get_or_insert_with(|| GenomePsPool::new(r.model.resolution, r.model.ignore_diags));
            pool.push_chrom(
                r.scaling,
                &r.model.p_emp_obs,
                &r.model.p_emp_denom,
                r.chrom_len_bp,
                has_st,
            );
        }
        if let Some(ref mut w) = barriers_writer {
            write_chrom_barriers_bed(w, &r.barriers, &mut barrier_id)?;
        }
        if let Some(ref mut w) = stripes_writer {
            write_chrom_stripes_bed(w, &r.chrom, r.chrom_len_bp, &r.model, &mut stripe_id)?;
        }
        Ok(())
    };

    let effective_res = if is_pairs {
        let res = cli
            .resolution
            .context("--resolution is required for .pairs/.pairs.gz inputs")?;
        let max_dist_bp = cli
            .max_dist_bp
            .unwrap_or(if res <= 2_000 { 2_000_000 } else { 5_000_000 });
        if max_dist_bp < res {
            bail!("--max-dist ({max_dist_bp}) must be >= resolution ({res})");
        }
        if let Some(mn) = cli.min_dist_bp
            && mn >= max_dist_bp
        {
            bail!("--min-dist ({mn}) must be strictly less than effective --max-dist ({max_dist_bp})");
        }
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
            record_chrom(r)?;
        }
        res
    } else {
        let reader = CoolerReader::open(&cli.input, cli.resolution)?;
        let res = reader.resolution();
        let max_dist_bp = cli
            .max_dist_bp
            .unwrap_or(if res <= 2_000 { 2_000_000 } else { 5_000_000 });
        if max_dist_bp < res {
            bail!("--max-dist ({max_dist_bp}) must be >= resolution ({res})");
        }
        if let Some(mn) = cli.min_dist_bp
            && mn >= max_dist_bp
        {
            bail!("--min-dist ({mn}) must be strictly less than effective --max-dist ({max_dist_bp})");
        }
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
            record_chrom(r)?;
        }
        res
    };

    if let Some(ref mut w) = barriers_writer {
        w.flush()?;
    }
    if let Some(ref mut w) = stripes_writer {
        w.flush()?;
    }

    // Apply genome-wide BH-FDR across all processed chromosomes and re-annotate polymer hubs
    // on the exact surviving globally FDR-filtered loop set.
    if n_chroms_run > 1 {
        apply_global_bh_fdr(&mut all_loops, total_m_eff, cfg.deconvolve.fdr);
        annotate_hub_network_from_caches(&hub_caches, &mut all_loops);
    }

    if cli.output.as_os_str() == "-" {
        let stdout = std::io::stdout();
        write_loops_bedpe(BufWriter::new(stdout.lock()), &all_loops)?;
    } else {
        write_loops_bedpe(BufWriter::new(File::create(&cli.output)?), &all_loops)?;
    }
    if let Some(ref p) = cli.sv_out {
        write_sv_bedpe(BufWriter::new(File::create(p)?), &all_svs)?;
    }
    if let Some(ref p) = cli.scaling_out {
        let empty_pool = GenomePsPool::new(effective_res.max(1), 2);
        let pool = ps_pool.as_ref().unwrap_or(&empty_pool);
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
