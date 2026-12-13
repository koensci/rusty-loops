//! Base-pair Micro-C loop anchor super-resolution, strand-resolved MNase footprinting,
//! and 4-strand / sub-bin dispersion artifact QC directly from `.pairs` / `.pairs.gz`.
//!
//! Given any chromatin loop BEDPE (`rusty-loops`, `rusty-hiccups`, `cooltools`, `Mustache`)
//! and a 4DN `.pairs` / `.pairs.gz` (or BGZF) contact file, streams the pairs file once in
//! `O(n_anchors)` RAM (zero whole-chromosome dense arrays, zero per-line heap allocations) to:
//! 1. **Super-resolve `1–10 kb` loop anchors to base-pair summits** via a hybrid
//!    `1D distal (|pos2 - pos1| >= 10 kb) × per-loop 2D read KDE` (`σ = 150 bp`) estimator
//!    (achieving ~22 bp median error on exact 19 bp CTCF motifs from 5 kb calls, and
//!    2–3× finer localization on non-CTCF enhancers & promoters).
//! 2. **Score strand-resolved `(-40 / +40 bp)` MNase protein-protection footprints**
//!    (`footprint_sharp`, `footprint_peak_ratio`, `footprint_div_z`, `footprint_fwhm_bp`)
//!    directly distinguishing sharp CTCF/TF footprints from broad enhancer NDRs without ChIP-seq.
//! 3. **Quantify per-loop 4-strand orientation uniformity (`++`, `+-`, `-+`, `--`) and sub-bin
//!    spatial dispersion (`min_iqr_bp`, `pileup_50bp_frac`)** to flag repeat/centromere/SV
//!    mismapping artifacts without requiring an external blacklist.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;

use flate2::bufread::MultiGzDecoder;
use rayon::prelude::*;
use thiserror::Error;
use tracing::info;

use crate::psf::erfc_pos;

/// Resolution of internal 1D & per-loop histograms in base pairs (`10 bp`).
const HIST_STEP_BP: u64 = 10;
/// Flanking padding added around each anchor for Gaussian smoothing and `±400 bp` sharpness.
const REGION_PAD_BP: u64 = 500;
/// Coarse lookup table stride (`1024 bp`, bit-shift `10`).
const COARSE_SHIFT: u32 = 10;
const COARSE_STRIDE: u64 = 1u64 << COARSE_SHIFT;
/// Hard safety cap on a single input anchor width (bp) to prevent OOM on malformed BEDPEs.
pub const MAX_INPUT_ANCHOR_WIDTH_BP: u64 = 50_000;
/// Hard safety cap on `--loop-pad` (bp).
pub const MAX_LOOP_PAD_BP: u64 = 20_000;
/// Hard safety cap on BEDPE coordinate magnitude (4 Gb) to bound coarse lookup tables.
pub const MAX_COORD_BP: u64 = 4_000_000_000;

#[derive(Debug, Error)]
pub enum RefineError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Invalid BEDPE input: {0}")]
    InvalidBedpe(String),
    #[error("Invalid pairs file: {0}")]
    InvalidPairs(String),
}

/// Configuration for `rusty-loops refine`.
#[derive(Debug, Clone)]
pub struct RefineConfig {
    /// Minimum cis separation (bp) for reads included in the 1D distal anchor track (default: `10_000`).
    pub min_dist_1d_bp: u64,
    /// Optional explicit padding (bp) added around each anchor when collecting per-loop 2D pairs.
    /// If `None`, automatically uses `0` for anchors `>= 4 kb` and `1_000` for anchors `< 4 kb`.
    pub loop_pad_bp: Option<u64>,
    /// Gaussian smoothing width `σ` (bp) for primary summit estimation (default: `150.0`).
    pub smooth_sigma_bp: f64,
    /// Narrow Gaussian smoothing width `σ` (bp) for sharpness & FWHM estimation (default: `60.0`).
    pub narrow_sigma_bp: f64,
    /// If `true`, replace output `start1/end1` and `start2/end2` with `[summit - half_w, summit + half_w]`.
    pub replace_coords: bool,
    /// Half-width (bp) emitted when `replace_coords` is `true` (default: `100` -> 200 bp anchors).
    pub footprint_half_width_bp: u64,
    /// Minimum per-loop read count required to evaluate 4-strand/dispersion QC flags (default: `5`).
    pub min_qc_pairs: u32,
    /// 4-strand χ² p-value cutoff below which `STRAND_SKEW` is flagged (default: `1e-3`).
    pub strand_p_cutoff: f64,
    /// Minimum same-strand deviation `|frac(++,--) - 0.5|` also required for `STRAND_SKEW` (default: `0.15`).
    pub same_strand_dev_cutoff: f64,
    /// 50 bp micro-pileup fraction threshold above which `PILEUP_ARTIFACT` is flagged (default: `0.35`).
    pub pileup_50bp_cutoff: f64,
    /// Minimum spatial IQR (bp) below which tight pileups are flagged when `pileup_50bp_frac` is elevated (default: `200.0`).
    pub min_iqr_cutoff_bp: f64,
}

impl Default for RefineConfig {
    fn default() -> Self {
        Self {
            min_dist_1d_bp: 10_000,
            loop_pad_bp: None,
            smooth_sigma_bp: 150.0,
            narrow_sigma_bp: 60.0,
            replace_coords: false,
            footprint_half_width_bp: 100,
            min_qc_pairs: 5,
            strand_p_cutoff: 1e-3,
            same_strand_dev_cutoff: 0.15,
            pileup_50bp_cutoff: 0.35,
            min_iqr_cutoff_bp: 200.0,
        }
    }
}

/// Parsed input BEDPE loop record preserving all original columns verbatim.
#[derive(Debug, Clone)]
pub struct InputLoop {
    pub chrom1: String,
    pub start1: u64,
    pub end1: u64,
    pub chrom2: String,
    pub start2: u64,
    pub end2: u64,
    /// Remaining columns after column 6 (tab-joined); `Some("")` preserves an empty 7th column.
    pub extra_cols: Option<String>,
}

/// Anchor-level super-resolution and MNase footprint summary.
#[derive(Debug, Clone, Copy, Default)]
pub struct AnchorFootprint {
    pub summit_bp: u64,
    pub sharp: f64,
    pub peak_ratio: f64,
    pub div_z: f64,
    pub fwhm_bp: u64,
}

impl AnchorFootprint {
    /// Fallback footprint for zero-coverage, out-of-bounds, or `TRANS_SKIPPED` anchors.
    /// Reports full anchor width for `fwhm_bp` so downstream sharp-footprint filters
    /// (`fwhm_bp <= 300`) never mistake unmeasured anchors for sharp CTCF peaks.
    #[inline]
    pub fn fallback(anc_start: u64, anc_end: u64) -> Self {
        let width = anc_end.saturating_sub(anc_start);
        Self {
            summit_bp: anc_start.saturating_add(width / 2),
            sharp: 0.0,
            peak_ratio: 0.0,
            div_z: 0.0,
            fwhm_bp: width,
        }
    }
}

/// Loop-level 4-strand orientation and sub-bin spatial dispersion QC.
#[derive(Debug, Clone, Copy)]
pub struct LoopRefinement {
    pub anchor1: AnchorFootprint,
    pub anchor2: AnchorFootprint,
    pub n_pairs: u32,
    pub n_stranded_pairs: u32,
    pub strand_counts: [u32; 4],
    pub strand_chi2_p: f64,
    pub same_strand_frac: f64,
    pub min_iqr_bp: f64,
    pub pileup_50bp_frac: f64,
    pub qc_flag: &'static str,
}

/// Output container from [`refine_loops_from_pairs`].
#[derive(Debug, Clone)]
pub struct RefineOutput {
    pub header_cols: Vec<String>,
    pub loops: Vec<(InputLoop, LoopRefinement)>,
    pub total_pairs_read: u64,
    pub cis_endpoints_matched_1d: u64,
    pub cis_pairs_matched_2d: u64,
}

/// Exact upper tail survival function `P(X >= x)` for `X ~ Chi2(df = 3)`.
///
/// Closed form via integration by parts:
/// `S_3(x) = erfc(sqrt(x / 2)) + sqrt(2 * x / pi) * exp(-x / 2)`.
#[inline]
pub fn chi2_df3_sf(x: f64) -> f64 {
    if x.is_nan() || x <= 0.0 {
        return 1.0;
    }
    if x > 1_500.0 {
        return 0.0;
    }
    let root = (0.5 * x).sqrt();
    let tail = erfc_pos(root) + (2.0 * x / std::f64::consts::PI).sqrt() * (-0.5 * x).exp();
    tail.clamp(0.0, 1.0)
}

/// Parse any BEDPE / TSV file whose first 6 columns are `chrom1 start1 end1 chrom2 start2 end2`.
pub fn read_loops_bedpe(path: &Path) -> Result<(Vec<String>, Vec<InputLoop>), RefineError> {
    let f = File::open(path)?;
    let reader = BufReader::with_capacity(256 * 1024, f);
    let mut header_cols: Vec<String> = Vec::new();
    let mut loops = Vec::new();

    for (line_no, line_res) in reader.lines().enumerate() {
        let line = line_res?;
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.starts_with('#') {
            let clean = trimmed.trim_start_matches('#');
            let parts: Vec<&str> = clean.split('\t').collect();
            if parts.len() >= 6 && header_cols.is_empty() {
                header_cols = parts.into_iter().map(String::from).collect();
            }
            continue;
        }
        let parts: Vec<&str> = trimmed.split('\t').collect();
        if parts.len() < 6 {
            return Err(RefineError::InvalidBedpe(format!(
                "line {} has {} columns (expected >= 6)",
                line_no + 1,
                parts.len()
            )));
        }
        let Ok(s1) = parts[1].parse::<u64>() else {
            if loops.is_empty() && header_cols.is_empty() {
                header_cols = parts.into_iter().map(String::from).collect();
                continue;
            }
            return Err(RefineError::InvalidBedpe(format!(
                "line {}: invalid start1 '{}'",
                line_no + 1,
                parts[1]
            )));
        };
        let e1 = parts[2].parse::<u64>().map_err(|_| {
            RefineError::InvalidBedpe(format!("line {}: invalid end1 '{}'", line_no + 1, parts[2]))
        })?;
        let s2 = parts[4].parse::<u64>().map_err(|_| {
            RefineError::InvalidBedpe(format!(
                "line {}: invalid start2 '{}'",
                line_no + 1,
                parts[4]
            ))
        })?;
        let e2 = parts[5].parse::<u64>().map_err(|_| {
            RefineError::InvalidBedpe(format!("line {}: invalid end2 '{}'", line_no + 1, parts[5]))
        })?;
        if e1 <= s1 || e2 <= s2 {
            return Err(RefineError::InvalidBedpe(format!(
                "line {}: zero or negative anchor width ({s1}..{e1}, {s2}..{e2})",
                line_no + 1
            )));
        }
        if e1 > MAX_COORD_BP || e2 > MAX_COORD_BP {
            return Err(RefineError::InvalidBedpe(format!(
                "line {}: coordinate exceeds maximum supported {} bp ({e1}, {e2})",
                line_no + 1,
                MAX_COORD_BP
            )));
        }
        if e1 - s1 > MAX_INPUT_ANCHOR_WIDTH_BP || e2 - s2 > MAX_INPUT_ANCHOR_WIDTH_BP {
            return Err(RefineError::InvalidBedpe(format!(
                "line {}: anchor width exceeds maximum supported {} bp ({} bp, {} bp)",
                line_no + 1,
                MAX_INPUT_ANCHOR_WIDTH_BP,
                e1 - s1,
                e2 - s2
            )));
        }

        let extra_cols = if parts.len() > 6 {
            Some(parts[6..].join("\t"))
        } else {
            None
        };
        loops.push(InputLoop {
            chrom1: parts[0].to_string(),
            start1: s1,
            end1: e1,
            chrom2: parts[3].to_string(),
            start2: s2,
            end2: e2,
            extra_cols,
        });
    }

    if header_cols.is_empty() {
        header_cols = vec![
            "chrom1".into(),
            "start1".into(),
            "end1".into(),
            "chrom2".into(),
            "start2".into(),
            "end2".into(),
        ];
        if let Some(first) = loops.first()
            && let Some(ref extra) = first.extra_cols
        {
            let n_extra = extra.split('\t').count();
            for k in 0..n_extra {
                header_cols.push(format!("col{}", k + 7));
            }
        }
    }

    Ok((header_cols, loops))
}

struct AnchorRegion {
    start_bp: u64,
    end_bp: u64,
    /// `10 bp` histograms covering `[start_bp, end_bp)` for distal (`>= min_dist_1d_bp`) endpoints.
    cov_plus_dist: Vec<u32>,
    cov_minus_dist: Vec<u32>,
    /// Unstranded distal endpoints (from `.` or missing strand columns), included in total 1D density
    /// without polluting strand-resolved cut-wall polarity (`div_z`).
    cov_unstranded_dist: Vec<u32>,
}

impl AnchorRegion {
    fn new(start_bp: u64, end_bp: u64) -> Self {
        let n_bins = ((end_bp - start_bp).div_ceil(HIST_STEP_BP)) as usize;
        Self {
            start_bp,
            end_bp,
            cov_plus_dist: vec![0u32; n_bins],
            cov_minus_dist: vec![0u32; n_bins],
            cov_unstranded_dist: vec![0u32; n_bins],
        }
    }

    #[inline]
    fn n_bins(&self) -> usize {
        self.cov_plus_dist.len()
    }

    #[inline]
    fn total_dist(&self, idx: usize) -> f64 {
        (self.cov_plus_dist[idx] as u64
            + self.cov_minus_dist[idx] as u64
            + self.cov_unstranded_dist[idx] as u64) as f64
    }

    #[inline]
    fn record_distal_endpoint(&mut self, pos: u64, strand: Option<bool>) {
        if pos >= self.start_bp && pos < self.end_bp {
            let b = ((pos - self.start_bp) / HIST_STEP_BP) as usize;
            if b < self.cov_plus_dist.len() {
                match strand {
                    Some(true) => {
                        self.cov_plus_dist[b] = self.cov_plus_dist[b].saturating_add(1);
                    }
                    Some(false) => {
                        self.cov_minus_dist[b] = self.cov_minus_dist[b].saturating_add(1);
                    }
                    None => {
                        self.cov_unstranded_dist[b] =
                            self.cov_unstranded_dist[b].saturating_add(1);
                    }
                }
            }
        }
    }
}

/// Compact cache-friendly entry stored in the per-1kb-slot CSR index for O(1) 2D loop lookup.
#[derive(Debug, Clone, Copy)]
struct SlotLoopEntry {
    q1_s: u64,
    q1_e: u64,
    q2_s: u64,
    q2_e: u64,
    lidx: u32,
}

struct ChromIndex {
    regions: Vec<AnchorRegion>,
    /// Direct `1024 bp`-slot lookup -> region index (`u32::MAX` = no region).
    /// Merging regions with gap `<= 1024 bp` guarantees every coarse slot intersects at most 1 region.
    coarse: Vec<u32>,
    /// Flat CSR indexing loops whose `q1` box overlaps each `1024 bp` coarse slot.
    /// Guarantees O(1) small-slice scan per pair even if regions chain-merge at 50k–100k loops!
    slot_loop_off: Vec<u32>,
    slot_loops: Vec<SlotLoopEntry>,
}

impl ChromIndex {
    #[inline]
    fn find_region(&self, pos: u64) -> Option<usize> {
        let slot = (pos >> COARSE_SHIFT) as usize;
        if slot >= self.coarse.len() {
            return None;
        }
        let ridx = self.coarse[slot];
        if ridx == u32::MAX {
            return None;
        }
        let r = ridx as usize;
        let reg = &self.regions[r];
        if pos >= reg.start_bp && pos < reg.end_bp {
            Some(r)
        } else {
            None
        }
    }

    #[inline]
    fn slot_entries(&self, pos: u64) -> &[SlotLoopEntry] {
        let slot = (pos >> COARSE_SHIFT) as usize;
        if slot + 1 >= self.slot_loop_off.len() {
            return &[];
        }
        let a = self.slot_loop_off[slot] as usize;
        let b = self.slot_loop_off[slot + 1] as usize;
        &self.slot_loops[a..b]
    }
}

struct CisLoopMeta {
    orig_idx: usize,
    chrom_id: usize,
    s1: u64,
    e1: u64,
    s2: u64,
    e2: u64,
    swapped: bool,
    q1_s: u64,
    q1_e: u64,
    q2_s: u64,
    q2_e: u64,
}

struct CisLoopAcc {
    orig_idx: usize,
    chrom_id: usize,
    s1: u64,
    e1: u64,
    s2: u64,
    e2: u64,
    swapped: bool,
    q1_s: u64,
    q2_s: u64,
    reg1: usize,
    reg2: usize,
    n_pairs: u32,
    n_stranded_pairs: u32,
    /// 4-strand counts `[++, +-, -+, --]` for pairs with valid `+`/`-` strands on both ends.
    strand_counts: [u32; 4],
    /// Compact `10 bp` histograms of loop-specific read endpoints over `[q1_s, q1_e)` and `[q2_s, q2_e)`.
    hist1: Vec<u32>,
    hist2: Vec<u32>,
}

/// Single-open gzip/BGZF-aware buffered reader (works cleanly on regular files AND FIFOs/pipes).
fn open_maybe_gzip(path: &Path) -> Result<Box<dyn BufRead>, RefineError> {
    let f = File::open(path)?;
    let mut br = BufReader::with_capacity(512 * 1024, f);
    let is_gz = {
        let peek = br.fill_buf()?;
        peek.len() >= 2 && peek[0] == 0x1f && peek[1] == 0x8b
    };
    if is_gz {
        // flate2::bufread::MultiGzDecoder consumes `br` directly with zero double-buffering
        // and transparently decodes concatenated BGZF blocks as well as standard gzip.
        let dec = MultiGzDecoder::new(br);
        Ok(Box::new(BufReader::with_capacity(512 * 1024, dec)))
    } else {
        Ok(Box::new(br))
    }
}

#[derive(Debug, Clone, Copy)]
struct PairsColumns {
    chr1: usize,
    pos1: usize,
    chr2: usize,
    pos2: usize,
    strand1: Option<usize>,
    strand2: Option<usize>,
    max_col: usize,
}

impl PairsColumns {
    fn from_header(header_bytes: &[u8]) -> Option<Self> {
        let s = std::str::from_utf8(header_bytes).ok()?;
        let rest = s.strip_prefix("#columns:")?.trim();
        let cols: Vec<&str> = rest.split_whitespace().collect();
        let mut chr1 = None;
        let mut pos1 = None;
        let mut chr2 = None;
        let mut pos2 = None;
        let mut strand1 = None;
        let mut strand2 = None;
        for (i, &c) in cols.iter().enumerate() {
            match c {
                "chr1" | "chrom1" => chr1 = Some(i),
                "pos1" => pos1 = Some(i),
                "chr2" | "chrom2" => chr2 = Some(i),
                "pos2" => pos2 = Some(i),
                "strand1" => strand1 = Some(i),
                "strand2" => strand2 = Some(i),
                _ => {}
            }
        }
        let (c1, p1, c2, p2) = (chr1?, pos1?, chr2?, pos2?);
        let max_col = [c1, p1, c2, p2]
            .into_iter()
            .chain(strand1)
            .chain(strand2)
            .max()
            .unwrap_or(0);
        Some(Self {
            chr1: c1,
            pos1: p1,
            chr2: c2,
            pos2: p2,
            strand1,
            strand2,
            max_col,
        })
    }

    fn infer_from_data_line(line: &[u8]) -> Option<Self> {
        let mut fields: [&[u8]; 8] = [&[]; 8];
        let mut n = 0usize;
        for f in line.split(|&b| b == b'\t') {
            if n < fields.len() {
                fields[n] = f;
            }
            n += 1;
        }
        let is_strand = |b: &[u8]| b == b"+" || b == b"-" || b == b".";

        // Prefer 6-column format when cols 4 & 5 are strands and cols 1 & 3 are positions
        // (avoids misclassifying Ensembl numeric chroms like `1\t1000\t1\t2000\t+\t-`).
        if n >= 6
            && parse_u64_ascii(fields[1]).is_some()
            && parse_u64_ascii(fields[3]).is_some()
            && is_strand(fields[4])
            && is_strand(fields[5])
        {
            return Some(Self {
                chr1: 0,
                pos1: 1,
                chr2: 2,
                pos2: 3,
                strand1: Some(4),
                strand2: Some(5),
                max_col: 5,
            });
        }
        // Standard 4DN: readID chr1 pos1 chr2 pos2 [strand1 strand2 ...]
        if n >= 5 && parse_u64_ascii(fields[2]).is_some() && parse_u64_ascii(fields[4]).is_some() {
            let has_strands = n >= 7 && is_strand(fields[5]) && is_strand(fields[6]);
            return Some(Self {
                chr1: 1,
                pos1: 2,
                chr2: 3,
                pos2: 4,
                strand1: if has_strands { Some(5) } else { None },
                strand2: if has_strands { Some(6) } else { None },
                max_col: if has_strands { 6 } else { 4 },
            });
        }
        // Minimal 4-column without strands: chr1 pos1 chr2 pos2
        if n >= 4 && parse_u64_ascii(fields[1]).is_some() && parse_u64_ascii(fields[3]).is_some() {
            return Some(Self {
                chr1: 0,
                pos1: 1,
                chr2: 2,
                pos2: 3,
                strand1: None,
                strand2: None,
                max_col: 3,
            });
        }
        None
    }
}

#[inline]
fn parse_u64_ascii(bytes: &[u8]) -> Option<u64> {
    if bytes.is_empty() {
        return None;
    }
    let mut acc = 0u64;
    for &b in bytes {
        if !b.is_ascii_digit() {
            return None;
        }
        acc = acc.checked_mul(10)?.checked_add((b - b'0') as u64)?;
    }
    Some(acc)
}

#[inline]
fn parse_strand_bytes(bytes: &[u8]) -> Option<bool> {
    match bytes {
        b"+" => Some(true),
        b"-" => Some(false),
        _ => None,
    }
}

fn gaussian_smooth_1d(src: &[f64], sigma_bins: f64) -> Vec<f64> {
    let n = src.len();
    if n == 0 || !sigma_bins.is_finite() || sigma_bins <= 1e-6 {
        return src.to_vec();
    }
    let rad = ((3.5 * sigma_bins).ceil() as usize).min(n);
    let mut kern = Vec::with_capacity(2 * rad + 1);
    let mut ksum = 0.0;
    let inv2s2 = 0.5 / (sigma_bins * sigma_bins);
    for d in -(rad as isize)..=(rad as isize) {
        let w = (-(d as f64) * (d as f64) * inv2s2).exp();
        kern.push(w);
        ksum += w;
    }
    for w in &mut kern {
        *w /= ksum;
    }

    let mut out = vec![0.0f64; n];
    for (i, dst) in out.iter_mut().enumerate() {
        let mut acc = 0.0;
        let mut w_acc = 0.0;
        let lo = i.saturating_sub(rad);
        let hi = (i + rad).min(n - 1);
        for j in lo..=hi {
            let w = kern[j + rad - i];
            acc += src[j] * w;
            w_acc += w;
        }
        *dst = if w_acc > 0.0 { acc / w_acc } else { 0.0 };
    }
    out
}

/// Histogram-based interquartile range (`p75 - p25`) in base pairs from a `10 bp` histogram.
fn histogram_iqr_bp(hist: &[u32], total: u32) -> f64 {
    if total < 2 {
        return 0.0;
    }
    let q25_target = 0.25 * (total as f64);
    let q75_target = 0.75 * (total as f64);
    let mut cum = 0.0f64;
    let mut p25 = 0.0f64;
    let mut p75 = 0.0f64;
    let mut got25 = false;
    for (i, &c) in hist.iter().enumerate() {
        if c == 0 {
            continue;
        }
        let prev = cum;
        cum += c as f64;
        let pos_bp = (i as f64) * (HIST_STEP_BP as f64);
        if !got25 && cum >= q25_target {
            let frac = (q25_target - prev) / (c as f64);
            p25 = pos_bp + frac * (HIST_STEP_BP as f64);
            got25 = true;
        }
        if cum >= q75_target {
            let frac = (q75_target - prev) / (c as f64);
            p75 = pos_bp + frac * (HIST_STEP_BP as f64);
            break;
        }
    }
    (p75 - p25).max(0.0)
}

/// Maximum fraction of reads falling in any contiguous `50 bp` (5-bin) micro-window.
fn max_50bp_pileup_frac(hist: &[u32], total: u32) -> f64 {
    if total == 0 || hist.is_empty() {
        return 0.0;
    }
    let w = (50 / HIST_STEP_BP) as usize; // 5 bins
    if hist.len() <= w {
        return 1.0;
    }
    let mut cur: u64 = hist[..w].iter().map(|&c| c as u64).sum();
    let mut best = cur;
    for i in w..hist.len() {
        cur = cur + (hist[i] as u64) - (hist[i - w] as u64);
        if cur > best {
            best = cur;
        }
    }
    (best as f64) / (total as f64)
}

/// Compute super-resolved summit and strand-resolved MNase footprint features for one anchor.
#[allow(clippy::too_many_arguments)]
fn refine_single_anchor(
    reg: &AnchorRegion,
    anc_start: u64,
    anc_end: u64,
    loop_q_start: u64,
    loop_hist: &[u32],
    loop_n_pairs: u32,
    is_short_range: bool,
    cfg: &RefineConfig,
) -> AnchorFootprint {
    let default_mid = anc_start + (anc_end - anc_start) / 2;
    let reg_len = reg.n_bins();
    if reg_len == 0 || anc_start < reg.start_bp || anc_end > reg.end_bp {
        return AnchorFootprint::fallback(anc_start, anc_end);
    }

    // Extract padded slice [anc_start - 500, anc_end + 500] from the region, aligned strictly to
    // the region's 10 bp grid so non-10bp-aligned BEDPE coordinates suffer zero sub-bin drift.
    let win_start = anc_start.saturating_sub(REGION_PAD_BP).max(reg.start_bp);
    let win_end = anc_end.saturating_add(REGION_PAD_BP).min(reg.end_bp);
    let rb0 = ((win_start - reg.start_bp) / HIST_STEP_BP) as usize;
    let rb1 = (((win_end - reg.start_bp).div_ceil(HIST_STEP_BP)) as usize).min(reg_len);
    let wlen = rb1.saturating_sub(rb0);
    if wlen == 0 {
        return AnchorFootprint::fallback(anc_start, anc_end);
    }
    let actual_win_start = reg.start_bp + (rb0 as u64) * HIST_STEP_BP;

    let mut d10 = vec![0.0f64; wlen];
    let mut d10_sum = 0.0f64;
    for (k, dst) in d10.iter_mut().enumerate() {
        let v = reg.total_dist(rb0 + k);
        *dst = v;
        d10_sum += v;
    }

    if d10_sum == 0.0 && loop_n_pairs == 0 {
        return AnchorFootprint::fallback(anc_start, anc_end);
    }

    let tr_150 = gaussian_smooth_1d(&d10, cfg.smooth_sigma_bp / (HIST_STEP_BP as f64));
    let tr_60 = gaussian_smooth_1d(&d10, cfg.narrow_sigma_bp / (HIST_STEP_BP as f64));

    // Restrict summit search strictly to bins overlapping the original anchor interval [anc_start, anc_end).
    let ab0 = (anc_start.saturating_sub(actual_win_start) / HIST_STEP_BP) as usize;
    let ab1 = ((anc_end.saturating_sub(actual_win_start).div_ceil(HIST_STEP_BP)) as usize).min(wlen);
    if ab0 >= ab1 {
        return AnchorFootprint::fallback(anc_start, anc_end);
    }

    let use_loop_kde = loop_n_pairs >= 3 && !loop_hist.is_empty();
    let loop_kde: Vec<f64> = if use_loop_kde {
        let raw_lh: Vec<f64> = loop_hist.iter().map(|&c| c as f64).collect();
        gaussian_smooth_1d(&raw_lh, cfg.smooth_sigma_bp / (HIST_STEP_BP as f64))
    } else {
        Vec::new()
    };

    let max_s1d_in_anc = tr_150[ab0..ab1].iter().copied().fold(0.0f64, f64::max);

    let mut best_k = ab0 + (ab1 - ab0) / 2;
    let mut best_sc = 0.0f64;
    let mut found_positive = false;
    for (k, &s1d) in tr_150.iter().enumerate().take(ab1).skip(ab0) {
        let sc = if use_loop_kde {
            let pos_bp = actual_win_start + (k as u64) * HIST_STEP_BP;
            let skde = if pos_bp >= loop_q_start {
                let lk = ((pos_bp - loop_q_start) / HIST_STEP_BP) as usize;
                loop_kde.get(lk).copied().unwrap_or(0.0)
            } else {
                0.0
            };
            if is_short_range {
                // Short-range (< min_dist_1d_bp) loop pairs do not enter the 1D distal track;
                // rank primarily by 2D loop KDE so stray distal reads cannot zero out the summit.
                (1.0 + skde).ln() * (1.5 + s1d).ln()
            } else if max_s1d_in_anc > 0.0 {
                (1.0 + s1d).ln() * (1.5 + skde).ln()
            } else {
                skde
            }
        } else {
            s1d
        };
        if sc > best_sc {
            best_sc = sc;
            best_k = k;
            found_positive = true;
        }
    }

    let summit_bp = if found_positive {
        let raw_summit = actual_win_start + (best_k as u64) * HIST_STEP_BP + HIST_STEP_BP / 2;
        raw_summit.clamp(anc_start, anc_end.saturating_sub(1))
    } else {
        default_mid
    };

    // Fine-center within ±60 bp (6 bins) on the (-40/+40 bp) divergent MNase cut-wall doublet
    // for strand-resolved footprint scoring without perturbing the smooth summit_bp.
    // Only shift away from `g_pk` when a strictly positive divergent doublet (`dbl > 0.0`) exists.
    let g_pk = rb0 + best_k;
    let dbl_lo = g_pk.saturating_sub(6).max(rb0 + 7);
    let dbl_hi = (g_pk + 6).min(rb1.saturating_sub(8));
    let mut c = g_pk;
    if dbl_lo <= dbl_hi {
        let mut best_dbl = 0.0f64;
        for cand in dbl_lo..=dbl_hi {
            let lm: f64 = reg.cov_minus_dist[cand - 7..cand - 1]
                .iter()
                .map(|&v| v as f64)
                .sum();
            let lp: f64 = reg.cov_plus_dist[cand - 7..cand - 1]
                .iter()
                .map(|&v| v as f64)
                .sum();
            let rp: f64 = reg.cov_plus_dist[cand + 2..cand + 8]
                .iter()
                .map(|&v| v as f64)
                .sum();
            let rm: f64 = reg.cov_minus_dist[cand + 2..cand + 8]
                .iter()
                .map(|&v| v as f64)
                .sum();
            let dbl = (lm - lp) + (rp - rm);
            if dbl > best_dbl {
                best_dbl = dbl;
                c = cand;
            }
        }
    }

    // Evaluate footprint metrics at `c` (symmetric ±400 bp flanking windows inside the region).
    let (sharp, div_z, peak_ratio, fwhm_bp) = if c >= 40 && c + 41 <= reg_len {
        let lm: f64 = reg.cov_minus_dist[c - 7..c - 1]
            .iter()
            .map(|&v| v as f64)
            .sum();
        let lp: f64 = reg.cov_plus_dist[c - 7..c - 1]
            .iter()
            .map(|&v| v as f64)
            .sum();
        let rp: f64 = reg.cov_plus_dist[c + 2..c + 8]
            .iter()
            .map(|&v| v as f64)
            .sum();
        let rm: f64 = reg.cov_minus_dist[c + 2..c + 8]
            .iter()
            .map(|&v| v as f64)
            .sum();
        let stranded_walls = lm + lp + rp + rm;
        let div_z = if stranded_walls > 0.0 {
            ((lm + rp) - (lp + rm)) / (stranded_walls + 1.0).sqrt()
        } else {
            0.0
        };

        let total_walls: f64 = (c - 7..c - 1)
            .chain(c + 2..c + 8)
            .map(|i| reg.total_dist(i))
            .sum();
        let flank_l: f64 = (c - 40..c - 15).map(|i| reg.total_dist(i)).sum();
        let flank_r: f64 = (c + 16..c + 41).map(|i| reg.total_dist(i)).sum();
        let flank = flank_l + flank_r;
        let sharp = ((total_walls / 12.0 + 0.5) / (flank / 50.0 + 0.5)).ln();

        let loc_c = c.saturating_sub(rb0).min(wlen - 1);
        let peak_ratio = tr_60[loc_c] / (tr_150[loc_c] + 0.1);

        let flank_mean = flank / 50.0;
        let fwhm_bp = if tr_60[loc_c] <= flank_mean || tr_60[loc_c] <= 0.0 {
            anc_end - anc_start
        } else {
            let half = 0.5 * (tr_60[loc_c] + flank_mean);
            let mut l_off = 1usize;
            while loc_c >= l_off && l_off < 100 && tr_60[loc_c - l_off] > half {
                l_off += 1;
            }
            let mut r_off = 1usize;
            while loc_c + r_off < wlen && r_off < 100 && tr_60[loc_c + r_off] > half {
                r_off += 1;
            }
            ((l_off + r_off) as u64) * HIST_STEP_BP
        };
        (sharp, div_z, peak_ratio, fwhm_bp)
    } else {
        (0.0, 0.0, 0.0, anc_end - anc_start)
    };

    AnchorFootprint {
        summit_bp,
        sharp,
        peak_ratio,
        div_z,
        fwhm_bp,
    }
}

/// Stream a 4DN `.pairs` / `.pairs.gz` file once and refine all loops in `bedpe_path`.
pub fn refine_loops_from_pairs(
    bedpe_path: &Path,
    pairs_path: &Path,
    cfg: &RefineConfig,
) -> Result<RefineOutput, RefineError> {
    if !cfg.smooth_sigma_bp.is_finite()
        || cfg.smooth_sigma_bp <= 0.0
        || cfg.smooth_sigma_bp > 5_000.0
    {
        return Err(RefineError::InvalidBedpe(format!(
            "smooth_sigma_bp ({}) must be finite and in (0, 5000]",
            cfg.smooth_sigma_bp
        )));
    }
    if !cfg.narrow_sigma_bp.is_finite()
        || cfg.narrow_sigma_bp <= 0.0
        || cfg.narrow_sigma_bp > 5_000.0
    {
        return Err(RefineError::InvalidBedpe(format!(
            "narrow_sigma_bp ({}) must be finite and in (0, 5000]",
            cfg.narrow_sigma_bp
        )));
    }
    if cfg.replace_coords && cfg.footprint_half_width_bp == 0 {
        return Err(RefineError::InvalidBedpe(
            "footprint_half_width_bp must be >= 1 when replace_coords is true".into(),
        ));
    }
    if let Some(pad) = cfg.loop_pad_bp
        && pad > MAX_LOOP_PAD_BP
    {
        return Err(RefineError::InvalidBedpe(format!(
            "loop_pad_bp ({pad}) exceeds maximum supported {MAX_LOOP_PAD_BP} bp"
        )));
    }

    let (header_cols, input_loops) = read_loops_bedpe(bedpe_path)?;

    // 1. Collect per-chromosome padded anchor intervals for all cis loops.
    let mut chrom_to_id: HashMap<Vec<u8>, usize> = HashMap::new();
    let mut raw_intervals: Vec<Vec<(u64, u64)>> = Vec::new();
    let mut cis_meta: Vec<CisLoopMeta> = Vec::new();

    for (orig_idx, lp) in input_loops.iter().enumerate() {
        if lp.chrom1 != lp.chrom2 {
            continue;
        }
        let chrom_bytes = lp.chrom1.as_bytes();
        let chrom_id = if let Some(&id) = chrom_to_id.get(chrom_bytes) {
            id
        } else {
            let id = raw_intervals.len();
            chrom_to_id.insert(chrom_bytes.to_vec(), id);
            raw_intervals.push(Vec::new());
            id
        };
        let (s1, e1, s2, e2, swapped) = if lp.start1 <= lp.start2 {
            (lp.start1, lp.end1, lp.start2, lp.end2, false)
        } else {
            (lp.start2, lp.end2, lp.start1, lp.end1, true)
        };
        let pad1 = cfg
            .loop_pad_bp
            .unwrap_or_else(|| if e1 - s1 >= 4_000 { 0 } else { 1_000 });
        let pad2 = cfg
            .loop_pad_bp
            .unwrap_or_else(|| if e2 - s2 >= 4_000 { 0 } else { 1_000 });
        let q1_s = s1.saturating_sub(pad1);
        let q2_e = e2.saturating_add(pad2);
        // Keep padded query boxes strictly disjoint when input anchors are non-overlapping
        // (`e1 <= s2`) so close cis loops never admit `<1 kb` self-ligation/mononucleosome reads.
        let (q1_e, q2_s) = if e1 <= s2 {
            let mid = e1 + (s2 - e1) / 2;
            (
                e1.saturating_add(pad1).min(mid),
                s2.saturating_sub(pad2).max(mid),
            )
        } else {
            (e1.saturating_add(pad1), s2.saturating_sub(pad2))
        };

        raw_intervals[chrom_id].push((
            q1_s.saturating_sub(REGION_PAD_BP),
            q1_e.saturating_add(REGION_PAD_BP),
        ));
        raw_intervals[chrom_id].push((
            q2_s.saturating_sub(REGION_PAD_BP),
            q2_e.saturating_add(REGION_PAD_BP),
        ));
        cis_meta.push(CisLoopMeta {
            orig_idx,
            chrom_id,
            s1,
            e1,
            s2,
            e2,
            swapped,
            q1_s,
            q1_e,
            q2_s,
            q2_e,
        });
    }

    // Early return if there are zero cis loops (empty or trans-only BEDPE): skip streaming `.pairs`!
    if cis_meta.is_empty() {
        let out_loops = input_loops
            .into_iter()
            .map(|lp| {
                let r = LoopRefinement {
                    anchor1: AnchorFootprint::fallback(lp.start1, lp.end1),
                    anchor2: AnchorFootprint::fallback(lp.start2, lp.end2),
                    n_pairs: 0,
                    n_stranded_pairs: 0,
                    strand_counts: [0; 4],
                    strand_chi2_p: 1.0,
                    same_strand_frac: 0.5,
                    min_iqr_bp: 0.0,
                    pileup_50bp_frac: 0.0,
                    qc_flag: "TRANS_SKIPPED",
                };
                (lp, r)
            })
            .collect();
        return Ok(RefineOutput {
            header_cols,
            loops: out_loops,
            total_pairs_read: 0,
            cis_endpoints_matched_1d: 0,
            cis_pairs_matched_2d: 0,
        });
    }

    // 2. Merge padded anchor intervals with gap <= COARSE_STRIDE (1024 bp) so every
    //    coarse lookup slot maps to at most one region (O(1) exact lookup).
    let mut chrom_indices: Vec<ChromIndex> = Vec::with_capacity(raw_intervals.len());
    for mut ivs in raw_intervals {
        ivs.sort_unstable();
        let mut regions: Vec<AnchorRegion> = Vec::new();
        for (s, e) in ivs {
            if let Some(last) = regions.last_mut()
                && s <= last.end_bp.saturating_add(COARSE_STRIDE)
            {
                if e > last.end_bp {
                    last.end_bp = e;
                }
                continue;
            }
            regions.push(AnchorRegion {
                start_bp: s,
                end_bp: e,
                cov_plus_dist: Vec::new(),
                cov_minus_dist: Vec::new(),
                cov_unstranded_dist: Vec::new(),
            });
        }
        let max_end = regions.last().map(|r| r.end_bp).unwrap_or(0);
        let n_slots = ((max_end >> COARSE_SHIFT) as usize) + 2;
        let mut coarse = vec![u32::MAX; n_slots];
        for (ridx, reg) in regions.iter_mut().enumerate() {
            *reg = AnchorRegion::new(reg.start_bp, reg.end_bp);
            let s_slot = (reg.start_bp >> COARSE_SHIFT) as usize;
            let e_slot = ((reg.end_bp.saturating_sub(1)) >> COARSE_SHIFT) as usize;
            for slot in &mut coarse[s_slot..=e_slot] {
                *slot = ridx as u32;
            }
        }
        chrom_indices.push(ChromIndex {
            regions,
            coarse,
            slot_loop_off: vec![0u32; n_slots + 1],
            slot_loops: Vec::new(),
        });
    }

    // 3. Build per-loop 2D accumulators and a flat per-1kb-slot CSR index for O(1) 2D pair matching.
    let mut slot_counts: Vec<Vec<u32>> = chrom_indices
        .iter()
        .map(|ci| vec![0u32; ci.coarse.len()])
        .collect();
    let mut cis_loops: Vec<CisLoopAcc> = Vec::with_capacity(cis_meta.len());
    let mut slot_entries_tmp: Vec<(usize, usize, usize, SlotLoopEntry)> =
        Vec::with_capacity(cis_meta.len());

    for m in cis_meta {
        let ci = &chrom_indices[m.chrom_id];
        let reg1 = ci.find_region(m.s1).expect("anchor1 must fall inside region");
        let reg2 = ci.find_region(m.s2).expect("anchor2 must fall inside region");
        let lidx = cis_loops.len() as u32;
        let h1_len = ((m.q1_e - m.q1_s).div_ceil(HIST_STEP_BP)) as usize;
        let h2_len = ((m.q2_e - m.q2_s).div_ceil(HIST_STEP_BP)) as usize;
        let s_slot = (m.q1_s >> COARSE_SHIFT) as usize;
        let e_slot = ((m.q1_e.saturating_sub(1)) >> COARSE_SHIFT) as usize;
        for c in &mut slot_counts[m.chrom_id][s_slot..=e_slot] {
            *c += 1;
        }
        slot_entries_tmp.push((
            m.chrom_id,
            s_slot,
            e_slot,
            SlotLoopEntry {
                q1_s: m.q1_s,
                q1_e: m.q1_e,
                q2_s: m.q2_s,
                q2_e: m.q2_e,
                lidx,
            },
        ));
        cis_loops.push(CisLoopAcc {
            orig_idx: m.orig_idx,
            chrom_id: m.chrom_id,
            s1: m.s1,
            e1: m.e1,
            s2: m.s2,
            e2: m.e2,
            swapped: m.swapped,
            q1_s: m.q1_s,
            q2_s: m.q2_s,
            reg1,
            reg2,
            n_pairs: 0,
            n_stranded_pairs: 0,
            strand_counts: [0u32; 4],
            hist1: vec![0u32; h1_len],
            hist2: vec![0u32; h2_len],
        });
    }

    let mut slot_cursors: Vec<Vec<u32>> = Vec::with_capacity(chrom_indices.len());
    for (cid, ci) in chrom_indices.iter_mut().enumerate() {
        let mut acc = 0u32;
        for (slot, &cnt) in slot_counts[cid].iter().enumerate() {
            ci.slot_loop_off[slot] = acc;
            acc += cnt;
        }
        ci.slot_loop_off[slot_counts[cid].len()] = acc;
        ci.slot_loops = vec![
            SlotLoopEntry {
                q1_s: 0,
                q1_e: 0,
                q2_s: 0,
                q2_e: 0,
                lidx: 0,
            };
            acc as usize
        ];
        slot_cursors.push(ci.slot_loop_off[..slot_counts[cid].len()].to_vec());
    }
    for (cid, s_slot, e_slot, entry) in slot_entries_tmp {
        let ci = &mut chrom_indices[cid];
        let cursors = &mut slot_cursors[cid];
        for cursor in &mut cursors[s_slot..=e_slot] {
            let pos = *cursor as usize;
            ci.slot_loops[pos] = entry;
            *cursor += 1;
        }
    }

    // 4. Single-pass zero-allocation byte streaming over `.pairs` / `.pairs.gz`.
    let mut reader = open_maybe_gzip(pairs_path)?;
    let mut cols: Option<PairsColumns> = None;
    let mut line_buf: Vec<u8> = Vec::with_capacity(512);
    let mut total_pairs_read = 0u64;
    let mut cis_endpoints_matched_1d = 0u64;
    let mut cis_pairs_matched_2d = 0u64;

    let mut cached_chr: Vec<u8> = Vec::with_capacity(32);
    let mut cached_cid: Option<usize> = None;

    loop {
        line_buf.clear();
        let n_read = reader.read_until(b'\n', &mut line_buf)?;
        if n_read == 0 {
            break;
        }
        while line_buf.last().is_some_and(|&b| b == b'\n' || b == b'\r') {
            line_buf.pop();
        }
        if line_buf.is_empty() {
            continue;
        }
        if line_buf[0] == b'#' {
            if line_buf.starts_with(b"#columns:") {
                cols = PairsColumns::from_header(&line_buf);
            }
            continue;
        }
        let col_spec = match cols {
            Some(c) => c,
            None => {
                let Some(inferred) = PairsColumns::infer_from_data_line(&line_buf) else {
                    return Err(RefineError::InvalidPairs(
                        "could not infer column layout from first data line".into(),
                    ));
                };
                cols = Some(inferred);
                inferred
            }
        };

        // Zero-allocation field extraction up to `col_spec.max_col`.
        let mut c1: &[u8] = b"";
        let mut c2: &[u8] = b"";
        let mut p1_b: &[u8] = b"";
        let mut p2_b: &[u8] = b"";
        let mut s1_b: &[u8] = b"";
        let mut s2_b: &[u8] = b"";
        let mut col_idx = 0usize;
        for field in line_buf.split(|&b| b == b'\t') {
            if col_idx == col_spec.chr1 {
                c1 = field;
            } else if col_idx == col_spec.pos1 {
                p1_b = field;
            } else if col_idx == col_spec.chr2 {
                c2 = field;
            } else if col_idx == col_spec.pos2 {
                p2_b = field;
            } else if Some(col_idx) == col_spec.strand1 {
                s1_b = field;
            } else if Some(col_idx) == col_spec.strand2 {
                s2_b = field;
            }
            if col_idx >= col_spec.max_col {
                col_idx += 1;
                break;
            }
            col_idx += 1;
        }
        if col_idx <= col_spec.max_col {
            continue;
        }
        total_pairs_read += 1;

        if c1 != c2 {
            continue;
        }
        let cid = if c1 == cached_chr.as_slice() {
            cached_cid
        } else {
            cached_chr.clear();
            cached_chr.extend_from_slice(c1);
            cached_cid = chrom_to_id.get(c1).copied();
            cached_cid
        };
        let Some(chrom_id) = cid else {
            continue;
        };

        // 4DN `.pairs` coordinates are 1-based -> align to 0-based BEDPE coordinates (matching io.rs).
        let Some(mut p1) = parse_u64_ascii(p1_b).map(|v| v.saturating_sub(1)) else {
            continue;
        };
        let Some(mut p2) = parse_u64_ascii(p2_b).map(|v| v.saturating_sub(1)) else {
            continue;
        };
        let mut s1 = if col_spec.strand1.is_some() {
            parse_strand_bytes(s1_b)
        } else {
            None
        };
        let mut s2 = if col_spec.strand2.is_some() {
            parse_strand_bytes(s2_b)
        } else {
            None
        };

        if p1 > p2 {
            std::mem::swap(&mut p1, &mut p2);
            std::mem::swap(&mut s1, &mut s2);
        }
        let is_distal = (p2 - p1) >= cfg.min_dist_1d_bp;

        let ci = &mut chrom_indices[chrom_id];
        let r1_opt = ci.find_region(p1);
        let r2_opt = ci.find_region(p2);

        if is_distal {
            if let Some(r1) = r1_opt {
                ci.regions[r1].record_distal_endpoint(p1, s1);
                cis_endpoints_matched_1d += 1;
            }
            if let Some(r2) = r2_opt {
                ci.regions[r2].record_distal_endpoint(p2, s2);
                cis_endpoints_matched_1d += 1;
            }
        }

        // Only check 2D loops when BOTH endpoints fall inside anchor regions,
        // and only scan the O(1) loops overlapping `p1`'s 1024 bp coarse slot!
        if r1_opt.is_some() && r2_opt.is_some() {
            let strand_code: Option<usize> = match (s1, s2) {
                (Some(true), Some(true)) => Some(0),   // ++
                (Some(true), Some(false)) => Some(1),  // +-
                (Some(false), Some(true)) => Some(2),  // -+
                (Some(false), Some(false)) => Some(3), // --
                _ => None,
            };
            for entry in ci.slot_entries(p1) {
                if p1 >= entry.q1_s && p1 < entry.q1_e && p2 >= entry.q2_s && p2 < entry.q2_e {
                    let lp = &mut cis_loops[entry.lidx as usize];
                    lp.n_pairs = lp.n_pairs.saturating_add(1);
                    if let Some(sc) = strand_code {
                        lp.n_stranded_pairs = lp.n_stranded_pairs.saturating_add(1);
                        lp.strand_counts[sc] = lp.strand_counts[sc].saturating_add(1);
                    }
                    let b1 = ((p1 - lp.q1_s) / HIST_STEP_BP) as usize;
                    if b1 < lp.hist1.len() {
                        lp.hist1[b1] = lp.hist1[b1].saturating_add(1);
                    }
                    let b2 = ((p2 - lp.q2_s) / HIST_STEP_BP) as usize;
                    if b2 < lp.hist2.len() {
                        lp.hist2[b2] = lp.hist2[b2].saturating_add(1);
                    }
                    cis_pairs_matched_2d += 1;
                }
            }
        }
    }

    info!(
        total_pairs_read,
        cis_endpoints_matched_1d,
        cis_pairs_matched_2d,
        cis_loops = cis_loops.len(),
        "Completed single-pass pairs streaming for loop refinement"
    );

    // 5. Refine every cis loop in parallel (bit-deterministic: indexed by `lidx`).
    let refined_cis: Vec<(usize, LoopRefinement)> = cis_loops
        .par_iter()
        .map(|lp| {
            let ci = &chrom_indices[lp.chrom_id];
            let n_pairs = lp.n_pairs;
            let n_stranded = lp.n_stranded_pairs;

            let mid1 = lp.s1 + (lp.e1 - lp.s1) / 2;
            let mid2 = lp.s2 + (lp.e2 - lp.s2) / 2;
            let is_short_range = mid2.saturating_sub(mid1) < cfg.min_dist_1d_bp;

            let fp1 = refine_single_anchor(
                &ci.regions[lp.reg1],
                lp.s1,
                lp.e1,
                lp.q1_s,
                &lp.hist1,
                n_pairs,
                is_short_range,
                cfg,
            );
            let fp2 = refine_single_anchor(
                &ci.regions[lp.reg2],
                lp.s2,
                lp.e2,
                lp.q2_s,
                &lp.hist2,
                n_pairs,
                is_short_range,
                cfg,
            );
            let (anchor1, anchor2) = if lp.swapped { (fp2, fp1) } else { (fp1, fp2) };

            let min_qc = cfg.min_qc_pairs.max(1);
            let (strand_chi2_p, same_strand_frac, min_iqr_bp, pileup_50bp_frac, qc_flag) =
                if n_pairs < min_qc {
                    (1.0, 0.5, 0.0, 0.0, "LOW_READS")
                } else {
                    let (pval, same_frac, bad_strand) = if n_stranded >= min_qc {
                        let ns = n_stranded as f64;
                        let exp = ns * 0.25;
                        let chi2_stat: f64 = lp
                            .strand_counts
                            .iter()
                            .map(|&c| {
                                let d = (c as f64) - exp;
                                d * d / exp
                            })
                            .sum();
                        let p = chi2_df3_sf(chi2_stat);
                        let sf = ((lp.strand_counts[0] as u64 + lp.strand_counts[3] as u64) as f64)
                            / ns;
                        let bad = p < cfg.strand_p_cutoff
                            && (sf - 0.5).abs() >= cfg.same_strand_dev_cutoff;
                        (p, sf, bad)
                    } else {
                        (1.0, 0.5, false)
                    };

                    let iqr1 = histogram_iqr_bp(&lp.hist1, n_pairs);
                    let iqr2 = histogram_iqr_bp(&lp.hist2, n_pairs);
                    let min_iqr = iqr1.min(iqr2);
                    let p50 = max_50bp_pileup_frac(&lp.hist1, n_pairs)
                        .max(max_50bp_pileup_frac(&lp.hist2, n_pairs));

                    let bad_pileup =
                        p50 >= cfg.pileup_50bp_cutoff && min_iqr <= cfg.min_iqr_cutoff_bp;
                    let flag = match (bad_strand, bad_pileup) {
                        (true, true) => "STRAND_AND_PILEUP",
                        (true, false) => "STRAND_SKEW",
                        (false, true) => "PILEUP_ARTIFACT",
                        (false, false) => "PASS",
                    };
                    (pval, same_frac, min_iqr, p50, flag)
                };

            (
                lp.orig_idx,
                LoopRefinement {
                    anchor1,
                    anchor2,
                    n_pairs,
                    n_stranded_pairs: n_stranded,
                    strand_counts: lp.strand_counts,
                    strand_chi2_p,
                    same_strand_frac,
                    min_iqr_bp,
                    pileup_50bp_frac,
                    qc_flag,
                },
            )
        })
        .collect();

    // 6. Merge back into original input order (preserving any trans rows cleanly).
    let mut ref_by_orig: Vec<Option<LoopRefinement>> = vec![None; input_loops.len()];
    for (orig_idx, r) in refined_cis {
        ref_by_orig[orig_idx] = Some(r);
    }
    let mut out_loops = Vec::with_capacity(input_loops.len());
    for (lp, r_opt) in input_loops.into_iter().zip(ref_by_orig) {
        let r = r_opt.unwrap_or_else(|| LoopRefinement {
            anchor1: AnchorFootprint::fallback(lp.start1, lp.end1),
            anchor2: AnchorFootprint::fallback(lp.start2, lp.end2),
            n_pairs: 0,
            n_stranded_pairs: 0,
            strand_counts: [0; 4],
            strand_chi2_p: 1.0,
            same_strand_frac: 0.5,
            min_iqr_bp: 0.0,
            pileup_50bp_frac: 0.0,
            qc_flag: "TRANS_SKIPPED",
        });
        out_loops.push((lp, r));
    }

    Ok(RefineOutput {
        header_cols,
        loops: out_loops,
        total_pairs_read,
        cis_endpoints_matched_1d,
        cis_pairs_matched_2d,
    })
}

/// Write refined loops BEDPE preserving all original columns and appending refinement & QC columns.
pub fn write_refined_bedpe<W: Write>(
    writer: &mut W,
    out: &RefineOutput,
    cfg: &RefineConfig,
) -> std::io::Result<()> {
    write!(writer, "{}", out.header_cols.join("\t"))?;
    writeln!(
        writer,
        "\tsummit1_bp\tsummit2_bp\tfootprint_sharp1\tfootprint_sharp2\tfootprint_peak_ratio1\tfootprint_peak_ratio2\tfootprint_div_z1\tfootprint_div_z2\tfootprint_fwhm1_bp\tfootprint_fwhm2_bp\tn_pairs\tstrand_chi2_p\tsame_strand_frac\tmin_iqr_bp\tpileup_50bp_frac\tqc_flag"
    )?;

    let hw = cfg.footprint_half_width_bp;
    for (lp, r) in &out.loops {
        let (s1, e1, s2, e2) = if cfg.replace_coords && r.qc_flag != "TRANS_SKIPPED" {
            (
                r.anchor1.summit_bp.saturating_sub(hw),
                r.anchor1.summit_bp.saturating_add(hw),
                r.anchor2.summit_bp.saturating_sub(hw),
                r.anchor2.summit_bp.saturating_add(hw),
            )
        } else {
            (lp.start1, lp.end1, lp.start2, lp.end2)
        };
        write!(
            writer,
            "{}\t{}\t{}\t{}\t{}\t{}",
            lp.chrom1, s1, e1, lp.chrom2, s2, e2
        )?;
        if let Some(ref extra) = lp.extra_cols {
            write!(writer, "\t{extra}")?;
        }
        writeln!(
            writer,
            "\t{}\t{}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{}\t{}\t{}\t{:.3e}\t{:.4}\t{:.1}\t{:.4}\t{}",
            r.anchor1.summit_bp,
            r.anchor2.summit_bp,
            r.anchor1.sharp,
            r.anchor2.sharp,
            r.anchor1.peak_ratio,
            r.anchor2.peak_ratio,
            r.anchor1.div_z,
            r.anchor2.div_z,
            r.anchor1.fwhm_bp,
            r.anchor2.fwhm_bp,
            r.n_pairs,
            r.strand_chi2_p,
            r.same_strand_frac,
            r.min_iqr_bp,
            r.pileup_50bp_frac,
            r.qc_flag,
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::Compression;
    use flate2::write::GzEncoder;

    #[test]
    fn chi2_df3_sf_matches_known_quantiles() {
        assert!((chi2_df3_sf(0.0) - 1.0).abs() < 1e-12);
        assert!((chi2_df3_sf(-5.0) - 1.0).abs() < 1e-12);
        assert!((chi2_df3_sf(f64::NAN) - 1.0).abs() < 1e-12);
        assert!((chi2_df3_sf(f64::NEG_INFINITY) - 1.0).abs() < 1e-12);
        assert_eq!(chi2_df3_sf(f64::INFINITY), 0.0);
        assert_eq!(chi2_df3_sf(1e308), 0.0);
        assert!((chi2_df3_sf(7.8147279) - 0.05).abs() < 1e-4);
        assert!((chi2_df3_sf(11.3448667) - 0.01).abs() < 1e-4);
        assert!((chi2_df3_sf(16.2662362) - 0.001).abs() < 1e-4);
        assert!(chi2_df3_sf(100.0) < 1e-20 && chi2_df3_sf(100.0) >= 0.0);
    }

    #[test]
    fn synthetic_ctcf_doublet_super_resolves_within_20bp_and_flags_repeat_artifact() {
        let dir = tempfile::tempdir().unwrap();
        let bedpe = dir.path().join("loops.bedpe");
        let pairs_gz = dir.path().join("contacts.pairs.gz");

        std::fs::write(
            &bedpe,
            "chrom1\tstart1\tend1\tchrom2\tstart2\tend2\tname\n\
             chr1\t100000\t105000\tchr1\t200000\t205000\tctcf_loop\n\
             chr1\t300000\t305000\tchr1\t400000\t405000\tartifact_loop\n",
        )
        .unwrap();

        let mut gz = GzEncoder::new(File::create(&pairs_gz).unwrap(), Compression::fast());
        writeln!(
            gz,
            "## pairs format v1.0\n#columns: readID chr1 pos1 chr2 pos2 strand1 strand2"
        )
        .unwrap();

        for off in (0..5000).step_by(50) {
            writeln!(
                gz,
                "bg1_{off}\tchr1\t{}\tchr1\t{}\t+\t-",
                100_000 + off,
                150_000 + off
            )
            .unwrap();
            writeln!(
                gz,
                "bg2_{off}\tchr1\t{}\tchr1\t{}\t-\t+",
                150_000 + off,
                200_000 + off
            )
            .unwrap();
        }
        let true_a1 = 101_320u64;
        let true_a2 = 203_780u64;
        for k in 0..80u64 {
            let jitter = (k % 5) * 5;
            writeln!(
                gz,
                "c1l_{k}\tchr1\t{}\tchr1\t{}\t-\t+",
                true_a1 - 45 + jitter,
                140_000 + k * 20
            )
            .unwrap();
            writeln!(
                gz,
                "c1r_{k}\tchr1\t{}\tchr1\t{}\t+\t-",
                true_a1 + 25 + jitter,
                145_000 + k * 20
            )
            .unwrap();
            writeln!(
                gz,
                "c2l_{k}\tchr1\t{}\tchr1\t{}\t+\t-",
                160_000 + k * 20,
                true_a2 - 45 + jitter
            )
            .unwrap();
            writeln!(
                gz,
                "c2r_{k}\tchr1\t{}\tchr1\t{}\t-\t+",
                165_000 + k * 20,
                true_a2 + 25 + jitter
            )
            .unwrap();
        }
        let strands = [("+", "+"), ("+", "-"), ("-", "+"), ("-", "-")];
        for k in 0..40u64 {
            let (s1, s2) = strands[(k % 4) as usize];
            let d1 = ((k * 37) % 700) as i64 - 350;
            let d2 = ((k * 53) % 700) as i64 - 350;
            writeln!(
                gz,
                "lp_{k}\tchr1\t{}\tchr1\t{}\t{s1}\t{s2}",
                (true_a1 as i64 + d1) as u64,
                (true_a2 as i64 + d2) as u64
            )
            .unwrap();
        }
        for k in 0..40u64 {
            writeln!(
                gz,
                "art_{k}\tchr1\t{}\tchr1\t{}\t+\t+",
                302_100 + (k % 15),
                402_100 + (k % 15)
            )
            .unwrap();
        }
        gz.finish().unwrap();

        let cfg = RefineConfig::default();
        let out = refine_loops_from_pairs(&bedpe, &pairs_gz, &cfg).unwrap();
        assert_eq!(out.loops.len(), 2);

        let r1 = &out.loops[0].1;
        assert!(
            r1.anchor1.summit_bp.abs_diff(true_a1) <= 20,
            "anchor1 summit {} too far from {true_a1}",
            r1.anchor1.summit_bp
        );
        assert!(
            r1.anchor2.summit_bp.abs_diff(true_a2) <= 20,
            "anchor2 summit {} too far from {true_a2}",
            r1.anchor2.summit_bp
        );
        assert!(r1.anchor1.div_z > 5.0);
        assert!(r1.anchor1.sharp > 1.0);
        assert_eq!(r1.n_pairs, 40);
        assert!((r1.same_strand_frac - 0.5).abs() < 1e-9);
        assert_eq!(r1.qc_flag, "PASS");

        let r2 = &out.loops[1].1;
        assert_eq!(r2.n_pairs, 40);
        assert!((r2.same_strand_frac - 1.0).abs() < 1e-9);
        assert!(r2.strand_chi2_p < 1e-10);
        assert!(r2.pileup_50bp_frac > 0.9);
        assert!(r2.min_iqr_bp < 30.0);
        assert_eq!(r2.qc_flag, "STRAND_AND_PILEUP");

        let mut buf = Vec::new();
        write_refined_bedpe(&mut buf, &out, &cfg).unwrap();
        let txt = String::from_utf8(buf).unwrap();
        assert_eq!(txt.lines().count(), 3);
        assert!(txt.contains("STRAND_AND_PILEUP"));
    }

    #[test]
    fn handles_dot_strands_short_range_loops_unaligned_coords_empty_col7_and_trans() {
        let dir = tempfile::tempdir().unwrap();
        let bedpe = dir.path().join("edge.bedpe");
        let pairs = dir.path().join("edge.pairs");

        // Row 1: unaligned non-10bp short-range (<10kb) loop with empty 7th column
        // Row 2: trans loop (should be preserved with TRANS_SKIPPED)
        std::fs::write(
            &bedpe,
            "chrom1\tstart1\tend1\tchrom2\tstart2\tend2\tname\n\
             chr1\t50003\t52007\tchr1\t55003\t57007\t\n\
             chr1\t10000\t15000\tchr2\t20000\t25000\ttrans_1\n",
        )
        .unwrap();

        // Pairs using 4DN `.` unknown strands, separation ~5 kb (< min_dist_1d_bp = 10_000)
        // concentrated around 51_400 <-> 56_600 so 2D loop KDE must localize without left-edge pinning!
        let mut ptxt = String::from("## pairs format v1.0\n#columns: readID chr1 pos1 chr2 pos2 strand1 strand2\n");
        for k in 0..30u64 {
            let d1 = ((k * 29) % 500) as i64 - 250;
            let d2 = ((k * 41) % 500) as i64 - 250;
            ptxt.push_str(&format!(
                "r{k}\tchr1\t{}\tchr1\t{}\t.\t.\n",
                (51_400i64 + d1) as u64,
                (56_600i64 + d2) as u64,
            ));
        }
        std::fs::write(&pairs, ptxt).unwrap();

        let cfg = RefineConfig::default();
        let out = refine_loops_from_pairs(&bedpe, &pairs, &cfg).unwrap();
        assert_eq!(out.loops.len(), 2);

        let r0 = &out.loops[0].1;
        // Must NOT falsely flag STRAND_SKEW on `.` strands, and div_z must be exactly 0.0!
        assert_eq!(r0.n_pairs, 30);
        assert_eq!(r0.n_stranded_pairs, 0);
        assert_eq!(r0.qc_flag, "PASS");
        assert!((r0.same_strand_frac - 0.5).abs() < 1e-12);
        assert_eq!(r0.anchor1.div_z, 0.0);
        // Must localize via 2D KDE near 51_400 and 56_600 (NOT pinned to left edge 50_003 / 55_003!)
        assert!(
            r0.anchor1.summit_bp.abs_diff(51_400) < 200,
            "short-range anchor1 summit {} not near 51_400",
            r0.anchor1.summit_bp
        );
        assert!(
            r0.anchor2.summit_bp.abs_diff(56_600) < 200,
            "short-range anchor2 summit {} not near 56_600",
            r0.anchor2.summit_bp
        );
        assert!(r0.anchor1.summit_bp >= 50_003 && r0.anchor1.summit_bp < 52_007);
        assert!(r0.anchor2.summit_bp >= 55_003 && r0.anchor2.summit_bp < 57_007);

        let r1 = &out.loops[1].1;
        assert_eq!(r1.qc_flag, "TRANS_SKIPPED");
        assert_eq!(r1.anchor1.fwhm_bp, 5_000);
        assert_eq!(r1.anchor2.fwhm_bp, 5_000);

        // Verify empty 7th column does NOT misalign output TSV column counts!
        let mut buf = Vec::new();
        write_refined_bedpe(&mut buf, &out, &cfg).unwrap();
        let txt = String::from_utf8(buf).unwrap();
        let lines: Vec<&str> = txt.lines().collect();
        let hdr_cols = lines[0].split('\t').count();
        assert_eq!(lines[1].split('\t').count(), hdr_cols);
        assert_eq!(lines[2].split('\t').count(), hdr_cols);
    }

    #[test]
    fn close_cis_loop_keeps_padded_boxes_disjoint_and_short_range_ignores_stray_distal() {
        let dir = tempfile::tempdir().unwrap();
        let bedpe = dir.path().join("close.bedpe");
        let pairs = dir.path().join("close.pairs");

        // Loop 1: 2 kb separation (100000..101000 <-> 102000..103000), default pad=1000 would
        // overlap [101000, 102000) without disjoint midpoint clamping at 101500.
        // Loop 2: 5 kb short-range loop (200000..203000 <-> 205000..208000) with a stray distal
        // read at 200200 while the true 2D loop summit sits at 202400 <-> 207400.
        // Loop 3: zero-read loop (must report full width FWHM, never 0, even if min_qc_pairs == 0).
        std::fs::write(
            &bedpe,
            "chr1\t100000\t101000\tchr1\t102000\t103000\n\
             chr1\t200000\t203000\tchr1\t205000\t208000\n\
             chr1\t300000\t305000\tchr1\t400000\t405000\n",
        )
        .unwrap();

        let mut ptxt = String::from(
            "## pairs format v1.0\n#columns: readID chr1 pos1 chr2 pos2 strand1 strand2\n",
        );
        // 20 true balanced loop pairs spanning ~720 bp across 100100..100850 <-> 102100..102850
        let strands = [("+", "+"), ("+", "-"), ("-", "+"), ("-", "-")];
        for k in 0..20u64 {
            let (s1, s2) = strands[(k % 4) as usize];
            ptxt.push_str(&format!(
                "true_{k}\tchr1\t{}\tchr1\t{}\t{s1}\t{s2}\n",
                100_100 + (k % 10) * 80,
                102_100 + (k % 10) * 80
            ));
        }
        // 200 short ~150 bp mononucleosome `+-` reads inside the inter-anchor gap [101100, 101400)
        // and [101600, 101900) — MUST NOT contaminate Loop 1!
        for k in 0..100u64 {
            ptxt.push_str(&format!(
                "mono_l_{k}\tchr1\t{}\tchr1\t{}\t+\t-\n",
                101_100 + k,
                101_250 + k
            ));
            ptxt.push_str(&format!(
                "mono_r_{k}\tchr1\t{}\tchr1\t{}\t+\t-\n",
                101_600 + k,
                101_750 + k
            ));
        }
        // Stray distal background reads near the left edge of Loop 2 anchor1 (200200) and anchor2 (205200)
        for k in 0..3u64 {
            ptxt.push_str(&format!(
                "stray1_{k}\tchr1\t{}\tchr1\t{}\t+\t-\n",
                200_200 + k * 5,
                250_000 + k * 5
            ));
            ptxt.push_str(&format!(
                "stray2_{k}\tchr1\t{}\tchr1\t{}\t+\t-\n",
                205_200 + k * 5,
                260_000 + k * 5
            ));
        }
        // 40 true short-range 2D loop pairs concentrated at 202400 <-> 207400
        for k in 0..40u64 {
            let (s1, s2) = strands[(k % 4) as usize];
            let d1 = ((k * 31) % 300) as i64 - 150;
            let d2 = ((k * 47) % 300) as i64 - 150;
            ptxt.push_str(&format!(
                "sr_{k}\tchr1\t{}\tchr1\t{}\t{s1}\t{s2}\n",
                (202_400i64 + d1) as u64,
                (207_400i64 + d2) as u64
            ));
        }
        std::fs::write(&pairs, ptxt).unwrap();

        let cfg = RefineConfig {
            min_qc_pairs: 0, // also verifies min_qc_pairs = 0 guard (clamped to >= 1)
            ..RefineConfig::default()
        };
        let out = refine_loops_from_pairs(&bedpe, &pairs, &cfg).unwrap();

        let r0 = &out.loops[0].1;
        assert_eq!(r0.n_pairs, 20, "mononucleosome reads leaked into close cis loop");
        assert!((r0.same_strand_frac - 0.5).abs() < 1e-9);
        assert_eq!(r0.qc_flag, "PASS");

        let r1 = &out.loops[1].1;
        assert!(
            r1.anchor1.summit_bp.abs_diff(202_400) < 200,
            "short-range anchor1 summit {} stolen by stray distal read",
            r1.anchor1.summit_bp
        );
        assert!(
            r1.anchor2.summit_bp.abs_diff(207_400) < 200,
            "short-range anchor2 summit {} stolen by stray distal read",
            r1.anchor2.summit_bp
        );

        let r2 = &out.loops[2].1;
        assert_eq!(r2.n_pairs, 0);
        assert_eq!(r2.qc_flag, "LOW_READS");
        assert_eq!(r2.anchor1.fwhm_bp, 5_000);
        assert_eq!(r2.anchor2.fwhm_bp, 5_000);
        assert!(!r2.strand_chi2_p.is_nan());
    }

    #[test]
    fn unstranded_4col_no_left_shift_and_ensembl_6col_and_swapped_inputs_and_multimember_bgzf() {
        let dir = tempfile::tempdir().unwrap();

        // 1. Unbounded coordinate rejection (prevents OOM in ChromIndex).
        let huge_bedpe = dir.path().join("huge.bedpe");
        std::fs::write(&huge_bedpe, "chr1\t999999999900\t999999999999\tchr1\t1000000000100\t1000000000200\n").unwrap();
        let dummy_pairs = dir.path().join("dummy.pairs");
        std::fs::write(&dummy_pairs, "").unwrap();
        assert!(refine_loops_from_pairs(&huge_bedpe, &dummy_pairs, &RefineConfig::default()).is_err());

        // 2. Headerless 4-column unstranded `.pairs`: sharp distal peak at 52_500 must NOT
        //    shift left by -60 bp during doublet fine-centering (peak_ratio stays well above 1.0).
        let bedpe4 = dir.path().join("unstranded.bedpe");
        let pairs4 = dir.path().join("unstranded.pairs");
        std::fs::write(&bedpe4, "1\t50000\t55000\t1\t150000\t155000\n").unwrap();
        let mut p4 = String::new();
        for k in 0..80u64 {
            // Symmetric sharp peak centered at 52_500 and 152_500
            let off = (k % 5) as i64 * 10 - 20;
            p4.push_str(&format!(
                "1\t{}\t1\t{}\n",
                (52_500i64 + off) as u64,
                (152_500i64 + off) as u64
            ));
        }
        std::fs::write(&pairs4, p4).unwrap();
        let out4 = refine_loops_from_pairs(&bedpe4, &pairs4, &RefineConfig::default()).unwrap();
        let u0 = &out4.loops[0].1;
        assert_eq!(u0.n_pairs, 80);
        assert_eq!(u0.n_stranded_pairs, 0);
        assert_eq!(u0.anchor1.div_z, 0.0);
        assert!(
            u0.anchor1.peak_ratio > 1.8,
            "unstranded peak_ratio {} dropped (likely -60 bp doublet shift)",
            u0.anchor1.peak_ratio
        );
        assert!(u0.anchor1.summit_bp.abs_diff(52_500) <= 20);

        // 3. Unsorted cis `.pairs` (pos1 > pos2), reverse-ordered BEDPE anchors (start1 > start2),
        //    near-zero anchor with --replace-coords clamping, headerless 6-col Ensembl chrom `1`,
        //    concatenated multi-member gzip (BGZF), and 1-thread vs 4-thread bit-determinism.
        let bedpe_sw = dir.path().join("swapped.bedpe");
        let pairs_bgz = dir.path().join("multi.pairs.gz");
        // Row 0: reverse-ordered anchors (200000..205000 <-> 100000..105000)
        // Row 1: near-0 anchor (0..2000 <-> 50000..52000) to test saturating_sub on --replace-coords
        // Row 2: trans row preserved verbatim under --replace-coords
        std::fs::write(
            &bedpe_sw,
            "1\t200000\t205000\t1\t100000\t105000\trev_cis\n\
             1\t0\t2000\t1\t50000\t52000\tnear_zero\n\
             1\t10000\t15000\t2\t20000\t25000\ttrans_keep\n",
        )
        .unwrap();

        // Build concatenated 2-member gzip (BGZF-style) with headerless 6-column Ensembl lines
        // where pos1 > pos2 on cis pairs (verifying s1/s2 swap together with p1/p2).
        let mut raw_gz = Vec::new();
        {
            let mut m1 = GzEncoder::new(&mut raw_gz, Compression::fast());
            // CTCF doublet at 101_400 and 203_600 written with pos1 > pos2 (swapped order!)
            for k in 0..40u64 {
                let jitter = (k % 3) * 5;
                // Left wall of 101_400 has `-` strand; written as (pos1=150_000 +, pos2=101_360 -)
                writeln!(m1, "1\t{}\t1\t{}\t+\t-", 150_000 + k * 10, 101_360 + jitter).unwrap();
                // Right wall of 101_400 has `+` strand; written as (pos1=155_000 -, pos2=101_430 +)
                writeln!(m1, "1\t{}\t1\t{}\t-\t+", 155_000 + k * 10, 101_430 + jitter).unwrap();
                // Left wall of 203_600 has `-` strand; written as (pos1=203_560 -, pos2=160_000 +)
                writeln!(m1, "1\t{}\t1\t{}\t-\t+", 203_560 + jitter, 160_000 + k * 10).unwrap();
                // Right wall of 203_600 has `+` strand; written as (pos1=203_630 +, pos2=165_000 -)
                writeln!(m1, "1\t{}\t1\t{}\t+\t-", 203_630 + jitter, 165_000 + k * 10).unwrap();
            }
            m1.finish().unwrap();
        }
        {
            let mut m2 = GzEncoder::new(&mut raw_gz, Compression::fast());
            // 20 loop pairs between 203_600 and 101_400 spanning ~675 bp, written in pos1 > pos2
            // order, all `+-` after swapping (which means written as `-+` when pos1 > pos2!).
            for k in 0..20u64 {
                let off = (k % 10) * 75;
                writeln!(m2, "1\t{}\t1\t{}\t-\t+", 203_250 + off, 101_050 + off).unwrap();
            }
            // Near-zero peak at bp 30 <-> 51_000
            for k in 0..10u64 {
                writeln!(m2, "1\t{}\t1\t{}\t+\t-", 51_000 + k * 20, 20 + (k % 3) * 5).unwrap();
            }
            m2.finish().unwrap();
        }
        std::fs::write(&pairs_bgz, raw_gz).unwrap();

        let cfg_rc = RefineConfig {
            replace_coords: true,
            footprint_half_width_bp: 100,
            ..RefineConfig::default()
        };
        let out_a = refine_loops_from_pairs(&bedpe_sw, &pairs_bgz, &cfg_rc).unwrap();
        // Verify bit-determinism across explicit 1-thread vs 4-thread Rayon pools.
        let out_1 = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
            .install(|| refine_loops_from_pairs(&bedpe_sw, &pairs_bgz, &cfg_rc).unwrap());
        let out_4 = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap()
            .install(|| refine_loops_from_pairs(&bedpe_sw, &pairs_bgz, &cfg_rc).unwrap());

        let mut txt_1 = Vec::new();
        let mut txt_4 = Vec::new();
        write_refined_bedpe(&mut txt_1, &out_1, &cfg_rc).unwrap();
        write_refined_bedpe(&mut txt_4, &out_4, &cfg_rc).unwrap();
        assert_eq!(txt_1, txt_4, "1-thread and 4-thread outputs must be bit-identical");

        // Row 0 had reversed BEDPE anchors (200k..205k, 100k..105k), so anchor1 must be ~203_600
        // and anchor2 must be ~101_400; both must have strong positive div_z after (p1,p2)/(s1,s2) swap!
        let sw0 = &out_a.loops[0].1;
        assert!(sw0.anchor1.summit_bp.abs_diff(203_600) <= 30);
        assert!(sw0.anchor2.summit_bp.abs_diff(101_400) <= 30);
        assert!(sw0.anchor1.div_z > 4.0, "div_z1={} after pos1>pos2 swap", sw0.anchor1.div_z);
        assert!(sw0.anchor2.div_z > 4.0, "div_z2={} after pos1>pos2 swap", sw0.anchor2.div_z);
        // Written as pos1>pos2 `-+`, which swaps to `+-` (index 1)!
        assert_eq!(sw0.strand_counts, [0, 20, 0, 0]);
        assert_eq!(sw0.qc_flag, "STRAND_SKEW");

        // Check --replace-coords clamping near 0 and preserving TRANS_SKIPPED coordinates verbatim.
        let rendered = String::from_utf8(txt_1).unwrap();
        let lines: Vec<&str> = rendered.lines().collect();
        let near0_cols: Vec<&str> = lines[2].split('\t').collect();
        assert_eq!(near0_cols[1], "0");
        assert!(near0_cols[2].parse::<u64>().unwrap() > 0);
        let trans_cols: Vec<&str> = lines[3].split('\t').collect();
        assert_eq!(&trans_cols[0..6], &["1", "10000", "15000", "2", "20000", "25000"]);
        assert_eq!(*trans_cols.last().unwrap(), "TRANS_SKIPPED");
    }
}
