//! Streaming `.mcool`/`.cool` (pure-Rust `hdf5-pure`) and 4DN `.pairs`/`.pairs.gz` I/O
//! directly into compact `f32` `BandMatrix` + free `200 kb` `CoarseCisMatrix` for
//! whole-chromosome A/B compartment eigenvector estimation.

use std::collections::HashMap;
use std::fs::File as StdFile;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use flate2::read::MultiGzDecoder;
use thiserror::Error;
#[cfg(feature = "hdf5-pure")]
use tracing::{debug, info};

use crate::matrix::{BandMatrix, BinMask, ChromBundle, CoarseCisMatrix};

#[cfg(any(feature = "hdf5-pure", feature = "hdf5-c"))]
const PIXEL_READ_CHUNK: u64 = 500_000;
#[cfg(feature = "hdf5-pure")]
const CSR_GROW_STEP: usize = 4_000_000;
const COARSE_COMPARTMENT_BP: u64 = 200_000;

/// Robust low-coverage and repeat bin masking for unbalanced `.cool` and `.pairs`/`.pairs.gz` inputs
/// where Cooler `bins/weight` is absent or all-NaN.
///
/// Computes symmetric cis marginals over `|j - i| >= ignore_diags`, applies a consistency-scaled
/// floored log-MAD lower cutoff, and masks upper repeat spikes ONLY when a bin ALSO exceeds `5×`
/// its local `±25–100 kb` neighborhood median (`(25 kb / res).clamp(10, 50)` bins, preserving contiguous
/// deep capture loci like RCMC).
pub fn mask_unbalanced_bins(mat: &BandMatrix, ignore_diags: usize) -> Vec<bool> {
    let n = mat.n_bins;
    if n == 0 {
        return Vec::new();
    }
    let mut marg = vec![0.0f64; n];
    for i in 0..n {
        let (cols, cnts) = mat.row_slice(i);
        for (&ju, &c) in cols.iter().zip(cnts.iter()) {
            let j = ju as usize;
            if j > i && j - i >= ignore_diags && c.is_finite() && c > 0.0 {
                let cf = c as f64;
                marg[i] += cf;
                marg[j] += cf;
            }
        }
    }

    let mut ln_nz: Vec<f64> = marg
        .iter()
        .copied()
        .filter(|&m| m > 0.0)
        .map(f64::ln)
        .collect();
    if ln_nz.len() < 32 {
        return marg.into_iter().map(|m| m > 0.0).collect();
    }

    ln_nz.sort_unstable_by(|a, b| a.total_cmp(b));
    let med_ln = ln_nz[ln_nz.len() / 2];
    let mut abs_dev: Vec<f64> = ln_nz.iter().map(|&x| (x - med_ln).abs()).collect();
    abs_dev.sort_unstable_by(|a, b| a.total_cmp(b));
    let mad_ln = abs_dev[abs_dev.len() / 2];
    let sigma_ln = (1.4826 * mad_ln).max(0.25);

    let med_val = med_ln.exp();
    let min_floor = if med_val >= 3.0 { 3.0 } else { 1.0 };
    let lower_cut = (med_ln - 3.0 * sigma_ln).exp().max(min_floor);
    let upper_global = (med_ln + 6.0 * sigma_ln).exp();

    let w_loc = ((25_000u64 / mat.resolution.max(1)) as usize).clamp(10, 50);
    let mut valid = vec![false; n];
    let mut loc_buf: Vec<f64> = Vec::with_capacity(2 * w_loc + 1);
    for i in 0..n {
        let m = marg[i];
        if m < lower_cut {
            continue;
        }
        if m > upper_global {
            let lo = i.saturating_sub(w_loc);
            let hi = (i + w_loc).min(n - 1);
            loc_buf.clear();
            for &mv in &marg[lo..=hi] {
                if mv > 0.0 {
                    loc_buf.push(mv);
                }
            }
            if !loc_buf.is_empty() {
                loc_buf.sort_unstable_by(|a, b| a.total_cmp(b));
                let loc_med = loc_buf[loc_buf.len() / 2];
                if m > 5.0 * loc_med {
                    continue;
                }
            }
        }
        valid[i] = true;
    }

    if !valid.iter().any(|&v| v) {
        return marg.into_iter().map(|m| m > 0.0).collect();
    }
    valid
}

#[derive(Debug, Error)]
pub enum IoError {
    #[error("I/O error: {0}")]
    StdIo(#[from] std::io::Error),

    #[cfg(feature = "hdf5-pure")]
    #[error("HDF5 error: {0}")]
    Hdf5Pure(#[from] hdf5_pure::Error),

    #[cfg(feature = "hdf5-c")]
    #[error("HDF5 C error: {0}")]
    Hdf5C(#[from] hdf5_metno::Error),

    #[error("Invalid Cooler URI or missing resolution: {0}")]
    InvalidCoolerUri(String),

    #[error("Chromosome '{0}' not found in dataset")]
    ChromNotFound(String),

    #[error("Malformed input data: {0}")]
    Malformed(String),

    #[error("No HDF5 backend feature enabled (enable `hdf5-pure` or `hdf5-c`)")]
    NoHdf5Backend,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChromInfo {
    pub name: String,
    pub length: u64,
    pub bin_start: usize,
    pub bin_end: usize,
}

impl ChromInfo {
    #[inline]
    pub fn n_bins(&self) -> usize {
        self.bin_end.saturating_sub(self.bin_start)
    }
}

#[derive(Debug, Clone)]
pub struct CoolerUri {
    pub path: PathBuf,
    pub group: String,
}

impl CoolerUri {
    pub fn parse(uri: &str, resolution: Option<u64>) -> Result<Self, IoError> {
        if let Some((path_part, group_part)) = uri.split_once("::") {
            Ok(Self {
                path: PathBuf::from(path_part),
                group: group_part.trim_matches('/').to_string(),
            })
        } else if let Some(res) = resolution {
            Ok(Self {
                path: PathBuf::from(uri),
                group: format!("resolutions/{res}"),
            })
        } else {
            Ok(Self {
                path: PathBuf::from(uri),
                group: String::new(),
            })
        }
    }
}

#[derive(Debug, Clone)]
pub struct CoolerLoadOptions {
    /// Optional weight column under `bins/` used to detect masked bins and warm-start `v_i`.
    pub weight_name: String,
    /// Maximum cis distance to retain in `BandMatrix` (in bins).
    pub max_dist_bins: usize,
    /// If true and `chrom_len_bp >= 10 Mb`, accumulate a `200 kb` cis matrix in the same pass.
    pub build_coarse_cis: bool,
}

impl Default for CoolerLoadOptions {
    fn default() -> Self {
        Self {
            weight_name: "weight".to_string(),
            max_dist_bins: 3_000,
            build_coarse_cis: true,
        }
    }
}

pub struct CoolerReader {
    #[allow(dead_code)]
    uri: CoolerUri,
    resolution: u64,
    chroms: Vec<ChromInfo>,
    #[cfg(feature = "hdf5-pure")]
    file: hdf5_pure::File,
    #[cfg(feature = "hdf5-pure")]
    ds_bin1_off: hdf5_pure::Dataset,
    #[cfg(feature = "hdf5-pure")]
    ds_b1: hdf5_pure::Dataset,
    #[cfg(feature = "hdf5-pure")]
    ds_b2: hdf5_pure::Dataset,
    #[cfg(feature = "hdf5-pure")]
    ds_cnt: hdf5_pure::Dataset,
    #[cfg(all(feature = "hdf5-c", not(feature = "hdf5-pure")))]
    file: hdf5_metno::File,
}

impl CoolerReader {
    pub fn open(uri: &str, resolution: Option<u64>) -> Result<Self, IoError> {
        #[allow(unused_mut)]
        let mut parsed = CoolerUri::parse(uri, resolution)?;

        #[cfg(feature = "hdf5-pure")]
        {
            let file = hdf5_pure::File::open_streaming(&parsed.path)?;

            if parsed.group.is_empty() {
                let groups = file.root().groups()?;
                if groups.iter().any(|g| g == "chroms") {
                    // Single-resolution `.cool` at root.
                } else if groups.iter().any(|g| g == "resolutions") {
                    let avail = file.group("resolutions")?.groups()?;
                    return Err(IoError::InvalidCoolerUri(format!(
                        "{} is an .mcool file; pass --resolution <bp> or `::resolutions/<bp>` (available: {})",
                        parsed.path.display(),
                        avail.join(", ")
                    )));
                } else {
                    return Err(IoError::InvalidCoolerUri(format!(
                        "{} does not contain Cooler `chroms` or `resolutions` groups",
                        parsed.path.display()
                    )));
                }
            } else if file.group(&parsed.group).is_err() {
                if file.root().groups()?.iter().any(|g| g == "chroms") {
                    parsed.group.clear();
                } else {
                    let avail = file
                        .group("resolutions")
                        .and_then(|g| g.groups())
                        .unwrap_or_default();
                    return Err(IoError::InvalidCoolerUri(format!(
                        "Group '{}' not found in {} (available: {})",
                        parsed.group,
                        parsed.path.display(),
                        avail.join(", ")
                    )));
                }
            }

            let base_group = if parsed.group.is_empty() {
                file.root()
            } else {
                file.group(&parsed.group)?
            };

            let res_bp = read_cooler_resolution_pure(&base_group, resolution)?;
            let chroms = read_cooler_chroms_pure(&base_group)?;
            let ds_bin1_off = base_group.dataset("indexes/bin1_offset")?;
            let ds_b1 = base_group.dataset("pixels/bin1_id")?;
            let ds_b2 = base_group.dataset("pixels/bin2_id")?;
            let ds_cnt = base_group.dataset("pixels/count")?;

            info!(
                path = %parsed.path.display(),
                group = %if parsed.group.is_empty() { "/" } else { &parsed.group },
                resolution = res_bp,
                n_chroms = chroms.len(),
                "Opened Cooler via hdf5-pure streaming reader"
            );

            Ok(Self {
                uri: parsed,
                resolution: res_bp,
                chroms,
                file,
                ds_bin1_off,
                ds_b1,
                ds_b2,
                ds_cnt,
            })
        }

        #[cfg(all(feature = "hdf5-c", not(feature = "hdf5-pure")))]
        {
            let file = hdf5_metno::File::open(&parsed.path)?;
            if parsed.group.is_empty() && file.group("chroms").is_err() {
                return Err(IoError::InvalidCoolerUri(format!(
                    "{} requires --resolution or `::resolutions/<bp>`",
                    parsed.path.display()
                )));
            } else if !parsed.group.is_empty()
                && file.group(&parsed.group).is_err()
                && file.group("chroms").is_ok()
            {
                parsed.group.clear();
            }
            let grp_path = if parsed.group.is_empty() {
                "/"
            } else {
                parsed.group.as_str()
            };
            let base_group = file.group(grp_path)?;
            let res_bp = base_group
                .attr("bin-size")
                .ok()
                .and_then(|a| a.read_scalar::<i64>().ok())
                .and_then(|v| u64::try_from(v).ok())
                .filter(|&v| v > 0)
                .or(resolution)
                .ok_or_else(|| {
                    IoError::InvalidCoolerUri("Could not determine Cooler bin-size".into())
                })?;
            let names_raw: Vec<hdf5_metno::types::FixedAscii<64>> = base_group
                .dataset("chroms/name")?
                .read_1d()?
                .into_iter()
                .collect();
            let lengths: Vec<i64> = base_group
                .dataset("chroms/length")?
                .read_1d()?
                .into_iter()
                .collect();
            let offsets: Vec<i64> = base_group
                .dataset("indexes/chrom_offset")?
                .read_1d()?
                .into_iter()
                .collect();
            if lengths.len() < names_raw.len() || offsets.len() <= names_raw.len() {
                return Err(IoError::InvalidCoolerUri(
                    "Corrupt Cooler: chroms/name, chroms/length, and indexes/chrom_offset lengths mismatch"
                        .into(),
                ));
            }
            let mut chroms = Vec::with_capacity(names_raw.len());
            for (idx, name) in names_raw.into_iter().enumerate() {
                chroms.push(ChromInfo {
                    name: name.as_str().trim_end_matches('\0').to_string(),
                    length: lengths[idx].max(0) as u64,
                    bin_start: offsets[idx].max(0) as usize,
                    bin_end: offsets[idx + 1].max(0) as usize,
                });
            }
            Ok(Self {
                uri: parsed,
                resolution: res_bp,
                chroms,
                file,
            })
        }

        #[cfg(not(any(feature = "hdf5-pure", feature = "hdf5-c")))]
        {
            let _ = parsed;
            Err(IoError::NoHdf5Backend)
        }
    }

    #[inline]
    pub fn resolution(&self) -> u64 {
        self.resolution
    }

    #[inline]
    pub fn chroms(&self) -> &[ChromInfo] {
        &self.chroms
    }

    pub fn load_chrom(
        &self,
        chrom_name: &str,
        opts: &CoolerLoadOptions,
    ) -> Result<ChromBundle, IoError> {
        let info = self
            .chroms
            .iter()
            .find(|c| c.name == chrom_name)
            .ok_or_else(|| IoError::ChromNotFound(chrom_name.to_string()))?;

        #[cfg(feature = "hdf5-pure")]
        {
            self.load_chrom_pure(info, opts)
        }

        #[cfg(all(feature = "hdf5-c", not(feature = "hdf5-pure")))]
        {
            self.load_chrom_c(info, opts)
        }

        #[cfg(not(any(feature = "hdf5-pure", feature = "hdf5-c")))]
        {
            let _ = (info, opts);
            Err(IoError::NoHdf5Backend)
        }
    }

    #[cfg(feature = "hdf5-pure")]
    fn load_chrom_pure(
        &self,
        info: &ChromInfo,
        opts: &CoolerLoadOptions,
    ) -> Result<ChromBundle, IoError> {
        let grp = if self.uri.group.is_empty() {
            self.file.root()
        } else {
            self.file.group(&self.uri.group)?
        };
        let n_bins = info.n_bins();
        if n_bins == 0 {
            let matrix = BandMatrix::from_triplets(
                info.name.clone(),
                info.length,
                self.resolution,
                0,
                opts.max_dist_bins,
                &[],
            );
            let ignore_default = BinMask::default_ignore_diags(self.resolution);
            return Ok(ChromBundle {
                matrix,
                mask: BinMask {
                    valid: Vec::new(),
                    cooler_weight: None,
                    ignore_diags: ignore_default,
                },
                coarse_cis: None,
            });
        }
        let bin_start = info.bin_start as u64;
        let bin_end = info.bin_end as u64;

        let offsets = self
            .ds_bin1_off
            .read_i64_region(&[bin_start], &[(n_bins as u64) + 1])?;
        if offsets.len() <= n_bins || offsets[0] < 0 || offsets[n_bins] < offsets[0] {
            return Err(IoError::InvalidCoolerUri(format!(
                "Corrupt Cooler bin1_offset for chromosome '{}'",
                info.name
            )));
        }
        let pix_start = offsets[0] as u64;
        let pix_end = offsets[n_bins] as u64;
        let total_pix = pix_end.saturating_sub(pix_start);

        debug!(
            chrom = %info.name,
            n_bins,
            total_pix,
            max_dist_bins = opts.max_dist_bins,
            "Streaming chromosome pixels into f32 BandMatrix"
        );

        let mut coarse_cis = if opts.build_coarse_cis && info.length >= 10_000_000 {
            Some(CoarseCisMatrix::zeros(info.length, COARSE_COMPARTMENT_BP))
        } else {
            None
        };
        let res_u64 = self.resolution.max(1);

        let init_cap = (total_pix as usize).min(CSR_GROW_STEP);
        let mut row_ptr = vec![0usize; n_bins + 1];
        let mut col_idx: Vec<u32> = Vec::with_capacity(init_cap);
        let mut counts: Vec<f32> = Vec::with_capacity(init_cap);
        let mut row_has_contact = vec![false; n_bins];
        let mut is_sorted = true;
        let mut last_row: usize = 0;
        let mut last_col: u32 = 0;
        let mut has_prev = false;

        let max_d = opts.max_dist_bins as u64;
        let mut cursor = pix_start;
        while cursor < pix_end {
            let chunk_len = (pix_end - cursor).min(PIXEL_READ_CHUNK);
            let b1_chunk = self.ds_b1.read_i64_region(&[cursor], &[chunk_len])?;
            let b2_chunk = self.ds_b2.read_i64_region(&[cursor], &[chunk_len])?;
            let cnt_chunk = self.ds_cnt.read_f64_region(&[cursor], &[chunk_len])?;

            for k in 0..(chunk_len as usize) {
                let raw_b1 = b1_chunk[k];
                let raw_b2 = b2_chunk[k];
                if raw_b1 < 0 || raw_b2 < 0 {
                    continue;
                }
                let u1 = raw_b1 as u64;
                let u2 = raw_b2 as u64;
                if u1 < bin_start || u1 >= bin_end || u2 <= u1 || u2 >= bin_end {
                    continue;
                }
                let val = cnt_chunk[k];
                if !val.is_finite() || val <= 0.0 {
                    continue;
                }
                let local_r = (u1 - bin_start) as usize;
                let local_c = (u2 - bin_start) as usize;
                let val_f32 = val as f32;

                // Accumulate whole-chromosome 200 kb cis matrix for free in the same pass
                // using exact bp coordinates so non-divisor resolutions never phase-drift.
                if let Some(ref mut cm) = coarse_cis {
                    let cr = (((local_r as u64) * res_u64) / COARSE_COMPARTMENT_BP) as usize;
                    let cc = (((local_c as u64) * res_u64) / COARSE_COMPARTMENT_BP) as usize;
                    if cr != cc {
                        cm.add_sym(cr, cc, val_f32);
                    }
                }

                let d = u2 - u1;
                if d > max_d {
                    continue;
                }

                row_has_contact[local_r] = true;
                row_has_contact[local_c] = true;

                let local_c_u32 = local_c as u32;
                if has_prev
                    && (local_r < last_row || (local_r == last_row && local_c_u32 <= last_col))
                {
                    is_sorted = false;
                }
                has_prev = true;
                last_row = local_r;
                last_col = local_c_u32;

                if col_idx.len() == col_idx.capacity() {
                    let rem_est = (pix_end - cursor) as usize;
                    let step = rem_est.clamp(65_536, CSR_GROW_STEP);
                    col_idx.reserve_exact(step);
                    counts.reserve_exact(step);
                }

                row_ptr[local_r + 1] += 1;
                col_idx.push(local_c_u32);
                counts.push(val_f32);
            }
            cursor += chunk_len;
        }

        let matrix = if is_sorted {
            for r in 0..n_bins {
                row_ptr[r + 1] += row_ptr[r];
            }
            BandMatrix {
                chrom: info.name.clone(),
                chrom_len_bp: info.length,
                resolution: self.resolution,
                n_bins,
                max_dist_bins: opts.max_dist_bins,
                row_ptr,
                col_idx,
                counts,
            }
        } else {
            let mut triplets = Vec::with_capacity(col_idx.len());
            let mut cursor2 = pix_start;
            while cursor2 < pix_end {
                let chunk_len = (pix_end - cursor2).min(PIXEL_READ_CHUNK);
                let b1_chunk = self.ds_b1.read_i64_region(&[cursor2], &[chunk_len])?;
                let b2_chunk = self.ds_b2.read_i64_region(&[cursor2], &[chunk_len])?;
                let cnt_chunk = self.ds_cnt.read_f64_region(&[cursor2], &[chunk_len])?;
                for k in 0..(chunk_len as usize) {
                    if b1_chunk[k] < 0 || b2_chunk[k] < 0 {
                        continue;
                    }
                    let u1 = b1_chunk[k] as u64;
                    let u2 = b2_chunk[k] as u64;
                    if u1 >= bin_start
                        && u1 < bin_end
                        && u2 > u1
                        && u2 < bin_end
                        && u2 - u1 <= max_d
                        && cnt_chunk[k].is_finite()
                        && cnt_chunk[k] > 0.0
                    {
                        triplets.push((
                            (u1 - bin_start) as u32,
                            (u2 - bin_start) as u32,
                            cnt_chunk[k] as f32,
                        ));
                    }
                }
                cursor2 += chunk_len;
            }
            BandMatrix::from_triplets(
                info.name.clone(),
                info.length,
                self.resolution,
                n_bins,
                opts.max_dist_bins,
                &triplets,
            )
        };

        let ignore_default = BinMask::default_ignore_diags(self.resolution);
        let weight_path = format!("bins/{}", opts.weight_name);
        let mask = match grp.dataset(&weight_path) {
            Ok(ds_w) => {
                let attrs = ds_w.attrs().unwrap_or_default();
                let divisive = attrs
                    .get("divisive_weights")
                    .is_some_and(attr_is_truthy_pure);
                let ignore_diags = attrs
                    .get("ignore_diags")
                    .and_then(attr_as_usize_pure)
                    .unwrap_or(ignore_default)
                    .max(ignore_default);
                let raw_w = ds_w.read_f64_region(&[bin_start], &[n_bins as u64])?;
                let mut valid = vec![false; n_bins];
                let mut mult_w = vec![f64::NAN; n_bins];
                for i in 0..n_bins {
                    let w = raw_w[i];
                    if w.is_finite() && w > 0.0 && row_has_contact[i] {
                        valid[i] = true;
                        mult_w[i] = if divisive { 1.0 / w } else { w };
                    }
                }
                if valid.iter().any(|&v| v) {
                    BinMask {
                        valid,
                        cooler_weight: Some(mult_w),
                        ignore_diags,
                    }
                } else {
                    BinMask {
                        valid: mask_unbalanced_bins(&matrix, ignore_diags),
                        cooler_weight: None,
                        ignore_diags,
                    }
                }
            }
            Err(_) => BinMask {
                valid: mask_unbalanced_bins(&matrix, ignore_default),
                cooler_weight: None,
                ignore_diags: ignore_default,
            },
        };

        Ok(ChromBundle {
            matrix,
            mask,
            coarse_cis,
        })
    }

    #[cfg(all(feature = "hdf5-c", not(feature = "hdf5-pure")))]
    fn load_chrom_c(
        &self,
        info: &ChromInfo,
        opts: &CoolerLoadOptions,
    ) -> Result<ChromBundle, IoError> {
        let grp_path = if self.uri.group.is_empty() {
            "/"
        } else {
            self.uri.group.as_str()
        };
        let grp = self.file.group(grp_path)?;
        let n_bins = info.n_bins();
        if n_bins == 0 {
            let matrix = BandMatrix::from_triplets(
                info.name.clone(),
                info.length,
                self.resolution,
                0,
                opts.max_dist_bins,
                &[],
            );
            let ignore_default = BinMask::default_ignore_diags(self.resolution);
            return Ok(ChromBundle {
                matrix,
                mask: BinMask {
                    valid: Vec::new(),
                    cooler_weight: None,
                    ignore_diags: ignore_default,
                },
                coarse_cis: None,
            });
        }
        let bin_start = info.bin_start;
        let bin_end = info.bin_end;
        let offsets: Vec<i64> = grp
            .dataset("indexes/bin1_offset")?
            .read_slice_1d(bin_start..=bin_end)?
            .to_vec();
        if offsets.len() <= n_bins || offsets[0] < 0 || offsets[n_bins] < offsets[0] {
            return Err(IoError::InvalidCoolerUri(format!(
                "Corrupt Cooler bin1_offset for chromosome '{}'",
                info.name
            )));
        }
        let pix_start = offsets[0] as usize;
        let pix_end = offsets[n_bins] as usize;
        let ds_b1 = grp.dataset("pixels/bin1_id")?;
        let ds_b2 = grp.dataset("pixels/bin2_id")?;
        let ds_cnt = grp.dataset("pixels/count")?;
        let mut triplets = Vec::new();
        let mut row_has_contact = vec![false; n_bins];
        let mut coarse_cis = if opts.build_coarse_cis && info.length >= 10_000_000 {
            Some(CoarseCisMatrix::zeros(info.length, COARSE_COMPARTMENT_BP))
        } else {
            None
        };
        let res_u64 = self.resolution.max(1);
        let mut cursor = pix_start;
        while cursor < pix_end {
            let end = (cursor + PIXEL_READ_CHUNK as usize).min(pix_end);
            let b1: Vec<i64> = ds_b1.read_slice_1d(cursor..end)?.to_vec();
            let b2: Vec<i64> = ds_b2.read_slice_1d(cursor..end)?.to_vec();
            let cnt: Vec<f64> = ds_cnt.read_slice_1d(cursor..end)?.to_vec();
            for k in 0..b1.len() {
                if b1[k] < 0 || b2[k] < 0 {
                    continue;
                }
                let u1 = b1[k] as usize;
                let u2 = b2[k] as usize;
                if u1 < bin_start || u1 >= bin_end || u2 <= u1 || u2 >= bin_end {
                    continue;
                }
                let val = cnt[k];
                if !val.is_finite() || val <= 0.0 {
                    continue;
                }
                let lr = u1 - bin_start;
                let lc = u2 - bin_start;
                if let Some(ref mut cm) = coarse_cis {
                    let cr = (((lr as u64) * res_u64) / COARSE_COMPARTMENT_BP) as usize;
                    let cc = (((lc as u64) * res_u64) / COARSE_COMPARTMENT_BP) as usize;
                    if cr != cc {
                        cm.add_sym(cr, cc, val as f32);
                    }
                }
                if lc - lr <= opts.max_dist_bins {
                    row_has_contact[lr] = true;
                    row_has_contact[lc] = true;
                    triplets.push((lr as u32, lc as u32, val as f32));
                }
            }
            cursor = end;
        }
        let matrix = BandMatrix::from_triplets(
            info.name.clone(),
            info.length,
            self.resolution,
            n_bins,
            opts.max_dist_bins,
            &triplets,
        );
        let ignore_default = BinMask::default_ignore_diags(self.resolution);
        let weight_path = format!("bins/{}", opts.weight_name);
        let mask = match grp.dataset(&weight_path) {
            Ok(ds_w) => {
                let divisive = ds_w
                    .attr("divisive_weights")
                    .ok()
                    .and_then(|a| {
                        a.read_scalar::<bool>()
                            .ok()
                            .or_else(|| a.read_scalar::<i64>().ok().map(|v| v != 0))
                    })
                    .unwrap_or(false);
                let ignore_diags = ds_w
                    .attr("ignore_diags")
                    .ok()
                    .and_then(|a| a.read_scalar::<i64>().ok())
                    .and_then(|v| usize::try_from(v).ok())
                    .unwrap_or(ignore_default)
                    .max(ignore_default);
                let raw_w: Vec<f64> = ds_w.read_slice_1d(bin_start..bin_end)?.to_vec();
                let mut valid = vec![false; n_bins];
                let mut mult_w = vec![f64::NAN; n_bins];
                for i in 0..n_bins {
                    let w = raw_w[i];
                    if w.is_finite() && w > 0.0 && row_has_contact[i] {
                        valid[i] = true;
                        mult_w[i] = if divisive { 1.0 / w } else { w };
                    }
                }
                if valid.iter().any(|&v| v) {
                    BinMask {
                        valid,
                        cooler_weight: Some(mult_w),
                        ignore_diags,
                    }
                } else {
                    BinMask {
                        valid: mask_unbalanced_bins(&matrix, ignore_diags),
                        cooler_weight: None,
                        ignore_diags,
                    }
                }
            }
            Err(_) => BinMask {
                valid: mask_unbalanced_bins(&matrix, ignore_default),
                cooler_weight: None,
                ignore_diags: ignore_default,
            },
        };
        Ok(ChromBundle {
            matrix,
            mask,
            coarse_cis,
        })
    }
}

#[cfg(feature = "hdf5-pure")]
fn read_cooler_resolution_pure(
    grp: &hdf5_pure::Group,
    override_res: Option<u64>,
) -> Result<u64, IoError> {
    if let Ok(attrs) = grp.attrs()
        && let Some(val) = attrs.get("bin-size").and_then(attr_as_u64_pure)
        && val > 0
    {
        return Ok(val);
    }
    if let Some(res) = override_res {
        return Ok(res);
    }
    let starts = grp.dataset("bins/start")?.read_i64_region(&[0], &[1])?;
    let ends = grp.dataset("bins/end")?.read_i64_region(&[0], &[1])?;
    if !starts.is_empty() && ends[0] > starts[0] {
        return Ok((ends[0] - starts[0]) as u64);
    }
    Err(IoError::InvalidCoolerUri(
        "Could not determine bin-size from Cooler metadata".into(),
    ))
}

#[cfg(feature = "hdf5-pure")]
fn read_cooler_chroms_pure(grp: &hdf5_pure::Group) -> Result<Vec<ChromInfo>, IoError> {
    let names = grp.dataset("chroms/name")?.read_string()?;
    let lengths = grp.dataset("chroms/length")?.read_i64()?;
    let offsets = grp.dataset("indexes/chrom_offset")?.read_i64()?;
    if names.len() != lengths.len() || offsets.len() != names.len() + 1 {
        return Err(IoError::Malformed(format!(
            "Cooler chrom metadata mismatch: names={}, lengths={}, chrom_offset={}",
            names.len(),
            lengths.len(),
            offsets.len()
        )));
    }
    let mut out = Vec::with_capacity(names.len());
    for i in 0..names.len() {
        out.push(ChromInfo {
            name: names[i].trim_end_matches('\0').to_string(),
            length: lengths[i].max(0) as u64,
            bin_start: offsets[i].max(0) as usize,
            bin_end: offsets[i + 1].max(0) as usize,
        });
    }
    Ok(out)
}

#[cfg(feature = "hdf5-pure")]
fn attr_as_u64_pure(val: &hdf5_pure::AttrValue) -> Option<u64> {
    use hdf5_pure::AttrValue;
    match *val {
        AttrValue::U8(v) => Some(u64::from(v)),
        AttrValue::U16(v) => Some(u64::from(v)),
        AttrValue::U32(v) => Some(u64::from(v)),
        AttrValue::U64(v) => Some(v),
        AttrValue::I8(v) => u64::try_from(v).ok(),
        AttrValue::I16(v) => u64::try_from(v).ok(),
        AttrValue::I32(v) => u64::try_from(v).ok(),
        AttrValue::I64(v) => u64::try_from(v).ok(),
        _ => None,
    }
}

#[cfg(feature = "hdf5-pure")]
fn attr_as_usize_pure(val: &hdf5_pure::AttrValue) -> Option<usize> {
    attr_as_u64_pure(val).and_then(|v| usize::try_from(v).ok())
}

#[cfg(feature = "hdf5-pure")]
fn attr_is_truthy_pure(val: &hdf5_pure::AttrValue) -> bool {
    if let Some(n) = attr_as_u64_pure(val) {
        return n != 0;
    }
    match val {
        hdf5_pure::AttrValue::String(s) | hdf5_pure::AttrValue::AsciiString(s) => {
            matches!(s.trim().to_ascii_lowercase().as_str(), "true" | "1" | "yes")
        }
        _ => false,
    }
}

/// Options for streaming a 4DN `.pairs` or `.pairs.gz` contact file.
#[derive(Debug, Clone)]
pub struct PairsLoadOptions {
    pub resolution: u64,
    pub max_dist_bins: usize,
    pub chrom_filter: Vec<String>,
    pub chrom_sizes: HashMap<String, u64>,
}

/// Read chromosome sizes from a tab-separated `.chrom.sizes` file.
pub fn read_chrom_sizes(path: &Path) -> Result<HashMap<String, u64>, IoError> {
    let reader = BufReader::new(StdFile::open(path)?);
    let mut map = HashMap::new();
    for line in reader.lines() {
        let line = line?;
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        let mut parts = t.split_whitespace();
        if let (Some(c), Some(l)) = (parts.next(), parts.next())
            && let Ok(len) = l.parse::<u64>()
        {
            map.insert(c.to_string(), len);
        }
    }
    Ok(map)
}

/// Stream a 4DN `.pairs` or `.pairs.gz` file directly into per-chromosome `ChromBundle`s.
pub fn load_pairs_file(
    path: &Path,
    opts: &PairsLoadOptions,
) -> Result<Vec<ChromBundle>, IoError> {
    let f = StdFile::open(path)?;
    let is_gz = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gz") || e.eq_ignore_ascii_case("bgz"));
    let reader: Box<dyn BufRead> = if is_gz {
        Box::new(BufReader::new(MultiGzDecoder::new(f)))
    } else {
        Box::new(BufReader::new(f))
    };

    let mut chrom_sizes = opts.chrom_sizes.clone();
    let mut chrom_order: Vec<String> = Vec::new();
    let mut chrom_seen: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut col_chr1 = 1usize;
    let mut col_pos1 = 2usize;
    let mut col_chr2 = 3usize;
    let mut col_pos2 = 4usize;

    let mut triplets_by_chr: HashMap<String, Vec<(u32, u32, f32)>> = HashMap::new();
    let mut coarse_by_chr: HashMap<String, HashMap<(u32, u32), f32>> = HashMap::new();
    let mut max_pos_by_chr: HashMap<String, u64> = HashMap::new();
    let res = opts.resolution.max(1);
    let max_d = opts.max_dist_bins;

    for line_res in reader.lines() {
        let line = line_res?;
        if line.starts_with('#') {
            if let Some(rest) = line.strip_prefix("#chromsize:") {
                let mut parts = rest.split_whitespace();
                if let (Some(c), Some(l)) = (parts.next(), parts.next())
                    && let Ok(len) = l.parse::<u64>()
                {
                    if chrom_seen.insert(c.to_string()) {
                        chrom_order.push(c.to_string());
                    }
                    chrom_sizes.entry(c.to_string()).or_insert(len);
                }
            } else if let Some(rest) = line.strip_prefix("#columns:") {
                for (idx, name) in rest.split_whitespace().enumerate() {
                    match name {
                        "chr1" | "chrom1" => col_chr1 = idx,
                        "pos1" => col_pos1 = idx,
                        "chr2" | "chrom2" => col_chr2 = idx,
                        "pos2" => col_pos2 = idx,
                        _ => {}
                    }
                }
            }
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        let req = col_chr1.max(col_pos1).max(col_chr2).max(col_pos2);
        if cols.len() <= req {
            continue;
        }
        let c1 = cols[col_chr1];
        let c2 = cols[col_chr2];
        if c1 != c2 {
            continue;
        }
        if !opts.chrom_filter.is_empty() && !opts.chrom_filter.iter().any(|x| x == c1) {
            continue;
        }
        let Ok(p1) = cols[col_pos1].parse::<u64>() else {
            continue;
        };
        let Ok(p2) = cols[col_pos2].parse::<u64>() else {
            continue;
        };
        let b1 = (p1.saturating_sub(1) / res) as usize;
        let b2 = (p2.saturating_sub(1) / res) as usize;
        if b1 == b2 {
            continue;
        }
        let (lo, hi) = if b1 < b2 { (b1, b2) } else { (b2, b1) };
        if hi - lo <= max_d {
            triplets_by_chr
                .entry(c1.to_string())
                .or_default()
                .push((lo as u32, hi as u32, 1.0));
        }
        let cr = (p1.saturating_sub(1) / COARSE_COMPARTMENT_BP) as u32;
        let cc = (p2.saturating_sub(1) / COARSE_COMPARTMENT_BP) as u32;
        if cr != cc {
            let (clo, chi) = if cr < cc { (cr, cc) } else { (cc, cr) };
            *coarse_by_chr
                .entry(c1.to_string())
                .or_default()
                .entry((clo, chi))
                .or_insert(0.0) += 1.0;
        }
        let m = max_pos_by_chr.entry(c1.to_string()).or_insert(0);
        *m = (*m).max(p1).max(p2);
        if !chrom_seen.contains(c1) {
            chrom_seen.insert(c1.to_string());
            chrom_order.push(c1.to_string());
        }
    }

    let mut bundles = Vec::new();
    for chrom in chrom_order {
        if !opts.chrom_filter.is_empty() && !opts.chrom_filter.iter().any(|x| x == &chrom) {
            continue;
        }
        let len_bp = chrom_sizes
            .get(&chrom)
            .copied()
            .or_else(|| max_pos_by_chr.get(&chrom).copied())
            .unwrap_or(0);
        if len_bp == 0 {
            continue;
        }
        let n_bins = len_bp.div_ceil(res) as usize;
        let trips = triplets_by_chr.remove(&chrom).unwrap_or_default();
        let matrix = BandMatrix::from_triplets(chrom.clone(), len_bp, res, n_bins, max_d, &trips);
        let ignore_default = BinMask::default_ignore_diags(res);
        let valid = mask_unbalanced_bins(&matrix, ignore_default);
        let mask = BinMask {
            valid,
            cooler_weight: None,
            ignore_diags: ignore_default,
        };
        let coarse_cis = if len_bp >= 10_000_000 {
            let mut cm = CoarseCisMatrix::zeros(len_bp, COARSE_COMPARTMENT_BP);
            if let Some(cmap) = coarse_by_chr.remove(&chrom) {
                for ((cr, cc), val) in cmap {
                    cm.add_sym(cr as usize, cc as usize, val);
                }
            }
            Some(cm)
        } else {
            None
        };
        bundles.push(ChromBundle {
            matrix,
            mask,
            coarse_cis,
        });
    }
    Ok(bundles)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn mask_unbalanced_bins_filters_low_cov_and_repeats_but_preserves_capture_locus() {
        let n = 500usize;
        let res = 1_000u64;
        let max_d = 40usize;
        let mut trips = Vec::new();
        // Normal background: uniform ~100 contacts per bin (`10` neighbors × `10` reads each).
        for i in 0..n {
            if i == 10 {
                // Single 1-read low-coverage artifact bin.
                trips.push((10u32, 15u32, 1.0f32));
                continue;
            }
            for d in 2..=11 {
                if i + d < n && i + d != 10 {
                    trips.push((i as u32, (i + d) as u32, 5.0f32));
                }
            }
        }
        // Single isolated repeat spike at bin 250 (`50x` local coverage).
        for d in 2..=11 {
            trips.push((250u32, (250 + d) as u32, 400.0f32));
        }
        let mat = BandMatrix::from_triplets("chr1".into(), (n as u64) * res, res, n, max_d, &trips);
        let valid = mask_unbalanced_bins(&mat, 2);
        assert!(!valid[10], "1-read low-coverage bin must be masked");
        assert!(!valid[250], "isolated 50x repeat spike must be masked");
        assert!(valid[100], "normal bin 100 must remain valid");
        assert!(valid[400], "normal bin 400 must remain valid");

        // Unbalanced capture locus: 400 off-target bins (~6 reads) + 100 contiguous capture bins (~2000 reads).
        let mut cap_trips = Vec::new();
        for i in 0..400 {
            if i + 3 < 400 {
                cap_trips.push((i as u32, (i + 3) as u32, 3.0f32));
            }
        }
        for i in 400..500 {
            for d in 2..=11 {
                if i + d < 500 {
                    cap_trips.push((i as u32, (i + d) as u32, 100.0f32));
                }
            }
        }
        let cap_mat = BandMatrix::from_triplets("chrCap".into(), (n as u64) * res, res, n, max_d, &cap_trips);
        let cap_valid = mask_unbalanced_bins(&cap_mat, 2);
        let kept_cap = (405..495).filter(|&i| cap_valid[i]).count();
        assert_eq!(
            kept_cap, 90,
            "contiguous deep capture locus must NOT be falsely masked as a repeat"
        );
    }

    #[test]
    fn load_pairs_file_parses_4dn_header_and_cis_contacts() {
        let tmp_dir = std::env::temp_dir();
        let path = tmp_dir.join(format!(
            "rusty_loops_test_pairs_{}.pairs",
            std::process::id()
        ));
        {
            let mut f = StdFile::create(&path).expect("create temp pairs");
            writeln!(f, "## pairs format v1.0").unwrap();
            writeln!(f, "#chromsize: chr1 100000").unwrap();
            writeln!(f, "#columns: readID chr1 pos1 chr2 pos2 strand1 strand2").unwrap();
            writeln!(f, "r1\tchr1\t5500\tchr1\t25500\t+\t-").unwrap();
            writeln!(f, "r2\tchr1\t5600\tchr1\t25400\t+\t-").unwrap();
            writeln!(f, "r3\tchr1\t5500\tchr2\t10500\t+\t-").unwrap();
        }
        let bundles = load_pairs_file(
            &path,
            &PairsLoadOptions {
                resolution: 1_000,
                max_dist_bins: 50,
                chrom_filter: vec!["chr1".into()],
                chrom_sizes: HashMap::new(),
            },
        )
        .expect("load pairs");
        let _ = std::fs::remove_file(&path);
        assert_eq!(bundles.len(), 1);
        assert_eq!(bundles[0].matrix.chrom, "chr1");
        assert_eq!(bundles[0].matrix.n_bins, 100);
        assert!((bundles[0].matrix.get(5, 25) - 2.0).abs() < 1e-6);
        assert!(bundles[0].mask.valid[5] && bundles[0].mask.valid[25]);
    }
}
