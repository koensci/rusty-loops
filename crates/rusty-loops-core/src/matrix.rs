//! Compact `f32` upper-triangular banded CSR contact matrix, on-the-fly integer
//! coarsening (`1 kb -> 5 kb`), and built-in cis O/E compartment eigenvector.

use rayon::prelude::*;

/// Compact upper-triangular banded CSR matrix (`1 <= j - i <= max_dist_bins`)
/// storing raw contact counts as `f32` (exact integers up to `16,777,216`,
/// saving ~50% CSR memory vs `f64` while supporting fractional `.cool` counts).
#[derive(Debug, Clone)]
pub struct BandMatrix {
    pub chrom: String,
    pub chrom_len_bp: u64,
    pub resolution: u64,
    pub n_bins: usize,
    pub max_dist_bins: usize,
    /// Row pointers of length `n_bins + 1`.
    pub row_ptr: Vec<usize>,
    /// Strictly ascending upper-triangular column indices `j` per row (`1 <= j - i <= max_dist_bins`).
    pub col_idx: Vec<u32>,
    /// Raw contact counts `Y_{ij} > 0`.
    pub counts: Vec<f32>,
}

/// Dense upper-triangular coarse chromosome cis contact matrix (e.g., 200 kb bins)
/// accumulated for free during streaming I/O for full-chromosome A/B compartment scoring.
#[derive(Debug, Clone)]
pub struct CoarseCisMatrix {
    pub bin_size_bp: u64,
    pub n_bins: usize,
    /// Full symmetric `n_bins × n_bins` raw counts (`f32`).
    pub counts: Vec<f32>,
}

/// Per-bin validity mask and initial visibility metadata.
#[derive(Debug, Clone)]
pub struct BinMask {
    /// `true` for unmasked/mappable bins.
    pub valid: Vec<bool>,
    /// Optional initial balancing weight (from `.cool` `weight` column if present; `NaN` for masked).
    pub cooler_weight: Option<Vec<f64>>,
    /// Number of ultra-near diagonals `d < ignore_diags` excluded from visibility `v_i` Sinkhorn updates
    /// (matches Cooler ICE: `s < 2 kb` in Micro-C and `d < 2` at `>= 2 kb`).
    pub ignore_diags: usize,
}

/// Complete chromosome bundle loaded in a single streaming pass.
#[derive(Debug, Clone)]
pub struct ChromBundle {
    pub matrix: BandMatrix,
    pub mask: BinMask,
    /// Optional whole-chromosome coarse cis matrix (~200 kb bins) for A/B compartment scoring.
    pub coarse_cis: Option<CoarseCisMatrix>,
}

impl BinMask {
    /// Standard near-diagonal exclusion matching Cooler/Micro-C (`s < 2 kb` or `d < 2`).
    pub fn default_ignore_diags(resolution: u64) -> usize {
        let two_kb = 2_000u64.div_ceil(resolution.max(1)) as usize;
        two_kb.max(2)
    }

    pub fn from_valid(valid: Vec<bool>, resolution: u64) -> Self {
        Self {
            valid,
            cooler_weight: None,
            ignore_diags: Self::default_ignore_diags(resolution),
        }
    }

    pub fn n_valid(&self) -> usize {
        self.valid.iter().filter(|&&v| v).count()
    }
}

impl BandMatrix {
    pub fn nnz(&self) -> usize {
        self.col_idx.len()
    }

    /// Approximate heap bytes occupied by CSR arrays.
    pub fn heap_bytes(&self) -> usize {
        self.row_ptr.len() * std::mem::size_of::<usize>()
            + self.col_idx.len() * std::mem::size_of::<u32>()
            + self.counts.len() * std::mem::size_of::<f32>()
    }

    #[inline]
    pub fn row_slice(&self, row: usize) -> (&[u32], &[f32]) {
        let start = self.row_ptr[row];
        let end = self.row_ptr[row + 1];
        (&self.col_idx[start..end], &self.counts[start..end])
    }

    /// Binary search for exact raw count `Y_{ij}` (`i < j`). Returns `0.0` if absent.
    #[inline]
    pub fn get(&self, i: usize, j: usize) -> f64 {
        if j <= i || j - i > self.max_dist_bins || i >= self.n_bins {
            return 0.0;
        }
        let (cols, cnts) = self.row_slice(i);
        match cols.binary_search(&(j as u32)) {
            Ok(idx) => cnts[idx] as f64,
            Err(_) => 0.0,
        }
    }

    /// Build a `BandMatrix` from unsorted `(i, j, count)` triplets (summing duplicates,
    /// folding `i > j` to upper triangle, keeping `1 <= j - i <= max_dist_bins`).
    pub fn from_triplets(
        chrom: String,
        chrom_len_bp: u64,
        resolution: u64,
        n_bins: usize,
        max_dist_bins: usize,
        triplets: &[(u32, u32, f32)],
    ) -> Self {
        let mut counts_per_row = vec![0usize; n_bins];
        for &(a, b, c) in triplets {
            if c <= 0.0 || !c.is_finite() {
                continue;
            }
            let (i, j) = if a <= b {
                (a as usize, b as usize)
            } else {
                (b as usize, a as usize)
            };
            if i < j && j < n_bins && j - i <= max_dist_bins {
                counts_per_row[i] += 1;
            }
        }
        let mut buckets: Vec<Vec<(u32, f32)>> = counts_per_row
            .iter()
            .map(|&n| Vec::with_capacity(n))
            .collect();
        for &(a, b, c) in triplets {
            if c <= 0.0 || !c.is_finite() {
                continue;
            }
            let (i, j) = if a <= b {
                (a as usize, b as usize)
            } else {
                (b as usize, a as usize)
            };
            if i < j && j < n_bins && j - i <= max_dist_bins {
                buckets[i].push((j as u32, c));
            }
        }

        let mut row_ptr = Vec::with_capacity(n_bins + 1);
        let mut col_idx = Vec::new();
        let mut counts = Vec::new();
        row_ptr.push(0);
        for mut row in buckets {
            if !row.is_empty() {
                row.sort_unstable_by_key(|&(j, _)| j);
                let mut cur_j = row[0].0;
                let mut cur_c = row[0].1 as f64;
                for &(j, c) in &row[1..] {
                    if j == cur_j {
                        cur_c += c as f64;
                    } else {
                        col_idx.push(cur_j);
                        counts.push(cur_c as f32);
                        cur_j = j;
                        cur_c = c as f64;
                    }
                }
                col_idx.push(cur_j);
                counts.push(cur_c as f32);
            }
            row_ptr.push(col_idx.len());
        }
        Self {
            chrom,
            chrom_len_bp,
            resolution,
            n_bins,
            max_dist_bins,
            row_ptr,
            col_idx,
            counts,
        }
    }

    /// Coarsen this `BandMatrix` on the fly by an integer factor `factor >= 1`
    /// (e.g., `factor = 5` aggregates `1 kb -> 5 kb` in a few milliseconds).
    ///
    /// Self-bin pairs (`ci == cj`) are dropped (`d = 0`), and `coarse_max_dist`
    /// is set to `ceil(max_dist_bins / factor)`.
    pub fn coarsen(&self, factor: usize) -> Self {
        assert!(factor >= 1, "coarsen factor must be >= 1");
        if factor == 1 {
            return self.clone();
        }
        let coarse_n = self.n_bins.div_ceil(factor);
        let coarse_res = self.resolution.saturating_mul(factor as u64);
        // Keep only coarse diagonals with 100% complete fine-diagonal coverage so the outermost
        // coarse diagonal never suffers a 40%–96% truncation cliff that distorts P0(s) and Prony fits.
        let coarse_max_d = ((self.max_dist_bins + 1) / factor)
            .saturating_sub(1)
            .max(1)
            .min(coarse_n.saturating_sub(1));

        // Process coarse rows in parallel (deterministic order via `collect`).
        let coarse_rows: Vec<(Vec<u32>, Vec<f32>)> = (0..coarse_n)
            .into_par_iter()
            .map(|ci| {
                let fine_start = ci * factor;
                let fine_end = ((ci + 1) * factor).min(self.n_bins);
                let mut entries: Vec<(u32, f32)> = Vec::new();
                for fi in fine_start..fine_end {
                    let (cols, cnts) = self.row_slice(fi);
                    for (&fj, &c) in cols.iter().zip(cnts.iter()) {
                        let cj = (fj as usize) / factor;
                        if cj > ci && cj - ci <= coarse_max_d {
                            entries.push((cj as u32, c));
                        }
                    }
                }
                if entries.is_empty() {
                    return (Vec::new(), Vec::new());
                }
                entries.sort_unstable_by_key(|&(cj, _)| cj);
                let mut out_cols = Vec::with_capacity(entries.len());
                let mut out_cnts = Vec::with_capacity(entries.len());
                let mut cur_j = entries[0].0;
                let mut cur_c = entries[0].1 as f64;
                for &(cj, c) in &entries[1..] {
                    if cj == cur_j {
                        cur_c += c as f64;
                    } else {
                        out_cols.push(cur_j);
                        out_cnts.push(cur_c as f32);
                        cur_j = cj;
                        cur_c = c as f64;
                    }
                }
                out_cols.push(cur_j);
                out_cnts.push(cur_c as f32);
                (out_cols, out_cnts)
            })
            .collect();

        let total_nnz: usize = coarse_rows.iter().map(|(c, _)| c.len()).sum();
        let mut row_ptr = Vec::with_capacity(coarse_n + 1);
        let mut col_idx = Vec::with_capacity(total_nnz);
        let mut counts = Vec::with_capacity(total_nnz);
        row_ptr.push(0);
        for (cols, cnts) in coarse_rows {
            col_idx.extend_from_slice(&cols);
            counts.extend_from_slice(&cnts);
            row_ptr.push(col_idx.len());
        }

        Self {
            chrom: self.chrom.clone(),
            chrom_len_bp: self.chrom_len_bp,
            resolution: coarse_res,
            n_bins: coarse_n,
            max_dist_bins: coarse_max_d,
            row_ptr,
            col_idx,
            counts,
        }
    }

    /// Coarsen a fine validity mask: a coarse bin is valid if at least one constituent fine bin is valid.
    pub fn coarsen_mask(valid: &[bool], factor: usize) -> Vec<bool> {
        if factor <= 1 {
            return valid.to_vec();
        }
        let coarse_n = valid.len().div_ceil(factor);
        (0..coarse_n)
            .map(|ci| {
                let s = ci * factor;
                let e = ((ci + 1) * factor).min(valid.len());
                valid[s..e].iter().any(|&v| v)
            })
            .collect()
    }
}

impl CoarseCisMatrix {
    /// Create a zeroed coarse cis matrix at `bin_size_bp` (e.g., `200_000` bp).
    pub fn zeros(chrom_len_bp: u64, bin_size_bp: u64) -> Self {
        let n_bins = chrom_len_bp.div_ceil(bin_size_bp.max(1)) as usize;
        Self {
            bin_size_bp,
            n_bins,
            counts: vec![0.0f32; n_bins * n_bins],
        }
    }

    #[inline]
    pub fn add_sym(&mut self, ci: usize, cj: usize, c: f32) {
        if ci < self.n_bins && cj < self.n_bins && ci != cj {
            self.counts[ci * self.n_bins + cj] += c;
            self.counts[cj * self.n_bins + ci] += c;
        }
    }

    /// Compute the normalized cis A/B compartment eigenvector `c_coarse[0..n_bins]` in `[-1, 1]`
    /// via ICE-normalized O/E correlation power iteration (100% deterministic).
    ///
    /// Returns all zeros if `n_bins < 20` or the chromosome is `< 10 Mb` (e.g., single-locus RCMC).
    pub fn compute_eigenvector(&self) -> Vec<f64> {
        let n = self.n_bins;
        if n < 20 || (n as u64) * self.bin_size_bp < 10_000_000 {
            return vec![0.0; n];
        }
        self.compute_eigenvector_min_bins(20)
    }

    /// Compute a fine-scale local A/B compartment eigenvector (e.g., `20 kb` bins) directly over the
    /// active valid span of a single-locus capture (`RCMC` / `Capture-C`, where `200 kb` bins span `< 10`
    /// blocks), returning a fine-resolution vector `c_fine[0..mat.n_bins]` in `[-1, 1]`.
    pub fn compute_local_capture_eigenvector(
        mat: &BandMatrix,
        valid: &[bool],
        block_bp: u64,
    ) -> Vec<f64> {
        let n = mat.n_bins;
        let first = match valid.iter().position(|&v| v) {
            Some(i) => i,
            None => return vec![0.0; n],
        };
        let last = valid.iter().rposition(|&v| v).unwrap_or(first);
        let span_bins = last - first + 1;
        let factor = (block_bp / mat.resolution.max(1)).max(1) as usize;
        let m_blocks = span_bins.div_ceil(factor);
        if !(16..=400).contains(&m_blocks) {
            return vec![0.0; n];
        }
        let mut local = Self {
            bin_size_bp: block_bp,
            n_bins: m_blocks,
            counts: vec![0.0f32; m_blocks * m_blocks],
        };
        for i in first..=last {
            if !valid[i] {
                continue;
            }
            let bi = (i - first) / factor;
            let (cols, cnts) = mat.row_slice(i);
            for (&ju, &c) in cols.iter().zip(cnts.iter()) {
                let j = ju as usize;
                if j > last || !valid[j] {
                    continue;
                }
                let bj = (j - first) / factor;
                if bi != bj {
                    local.add_sym(bi, bj, c);
                }
            }
        }
        let ev = local.compute_eigenvector_min_bins(12);
        let mut out = vec![0.0f64; n];
        for i in first..=last {
            if valid[i] {
                let bi = ((i - first) / factor).min(m_blocks - 1);
                out[i] = ev[bi];
            }
        }
        out
    }

    fn compute_eigenvector_min_bins(&self, min_valid: usize) -> Vec<f64> {
        let n = self.n_bins;
        if n < min_valid {
            return vec![0.0; n];
        }

        // 1. Identify valid coarse bins with nonzero off-diagonal contact mass.
        let mut row_sums = vec![0.0f64; n];
        for i in 0..n {
            let row = &self.counts[i * n..(i + 1) * n];
            let mut s = 0.0f64;
            for (j, &v) in row.iter().enumerate() {
                if i != j {
                    s += v as f64;
                }
            }
            row_sums[i] = s;
        }
        let mut nonzero_sums: Vec<f64> = row_sums.iter().copied().filter(|&s| s > 0.0).collect();
        if nonzero_sums.len() < min_valid {
            return vec![0.0; n];
        }
        nonzero_sums.sort_by(|a, b| a.total_cmp(b));
        let med_sum = nonzero_sums[nonzero_sums.len() / 2];
        let min_thresh = 0.1 * med_sum;
        let valid: Vec<bool> = row_sums.iter().map(|&s| s >= min_thresh).collect();
        let n_valid = valid.iter().filter(|&&v| v).count();
        if n_valid < min_valid {
            return vec![0.0; n];
        }

        // 2. Quick 25-iteration damped ICE on the small coarse matrix (`M <= ~1500`).
        let mut w = vec![1.0f64; n];
        for i in 0..n {
            if !valid[i] {
                w[i] = 0.0;
            }
        }
        let mut tmp = vec![0.0f64; n];
        for _ in 0..25 {
            for i in 0..n {
                if !valid[i] {
                    tmp[i] = 0.0;
                    continue;
                }
                let row = &self.counts[i * n..(i + 1) * n];
                let mut s = 0.0f64;
                for j in 0..n {
                    if i != j && valid[j] {
                        s += (row[j] as f64) * w[j];
                    }
                }
                tmp[i] = w[i] * s;
            }
            let mean_s = tmp.iter().sum::<f64>() / (n_valid as f64);
            if mean_s <= 0.0 {
                return vec![0.0; n];
            }
            for i in 0..n {
                if valid[i] && tmp[i] > 0.0 {
                    w[i] *= (mean_s / tmp[i]).sqrt();
                } else {
                    w[i] = 0.0;
                }
            }
        }

        // 3. Distance-dependent expected O/E matrix (valid bins only, d >= 1).
        let mut diag_sum = vec![0.0f64; n];
        let mut diag_cnt = vec![0usize; n];
        for i in 0..n {
            if !valid[i] {
                continue;
            }
            let row = &self.counts[i * n..(i + 1) * n];
            let wi = w[i];
            for j in (i + 1)..n {
                if !valid[j] {
                    continue;
                }
                let d = j - i;
                diag_sum[d] += (row[j] as f64) * wi * w[j];
                diag_cnt[d] += 1;
            }
        }
        let mut expected = vec![0.0f64; n];
        for d in 1..n {
            if diag_cnt[d] > 0 {
                expected[d] = diag_sum[d] / (diag_cnt[d] as f64);
            }
        }

        // Build centered log(O/E + 1) rows for valid bins and compute top eigenvector of X X^T
        // via deterministic power iteration without forming the full correlation matrix explicitly.
        let valid_idx: Vec<usize> = (0..n).filter(|&i| valid[i]).collect();
        let m = valid_idx.len();
        let mut x = vec![0.0f64; m * m];
        for (a, &i) in valid_idx.iter().enumerate() {
            let row = &self.counts[i * n..(i + 1) * n];
            let wi = w[i];
            let mut mean = 0.0f64;
            for (b, &j) in valid_idx.iter().enumerate() {
                let val = if i == j {
                    1.0
                } else {
                    let d = i.abs_diff(j);
                    let e = expected[d];
                    if e > 0.0 {
                        (((row[j] as f64) * wi * w[j]) / e).min(10.0)
                    } else {
                        1.0
                    }
                };
                let lv = val.ln_1p();
                x[a * m + b] = lv;
                mean += lv;
            }
            mean /= m as f64;
            let mut var = 0.0f64;
            for b in 0..m {
                let c = x[a * m + b] - mean;
                x[a * m + b] = c;
                var += c * c;
            }
            let inv_std = if var > 1e-12 { 1.0 / var.sqrt() } else { 0.0 };
            for b in 0..m {
                x[a * m + b] *= inv_std;
            }
        }

        // Power iteration on C = X X^T (since X rows are standardized, C_{ab} = corr(row_a, row_b)).
        let mut v: Vec<f64> = (0..m)
            .map(|a| {
                // Deterministic non-uniform seed avoiding orthogonal symmetries.
                ((a as f64 + 1.0) * 0.618_033_988_75).sin()
            })
            .collect();
        let mut u = vec![0.0f64; m];
        let mut next = vec![0.0f64; m];
        for _ in 0..60 {
            // u = X^T v
            u.fill(0.0);
            for a in 0..m {
                let va = v[a];
                let row = &x[a * m..(a + 1) * m];
                for b in 0..m {
                    u[b] += row[b] * va;
                }
            }
            // next = X u
            let mut norm2 = 0.0f64;
            for a in 0..m {
                let row = &x[a * m..(a + 1) * m];
                let mut dot = 0.0f64;
                for b in 0..m {
                    dot += row[b] * u[b];
                }
                next[a] = dot;
                norm2 += dot * dot;
            }
            if norm2 <= 1e-18 {
                return vec![0.0; n];
            }
            let inv_norm = 1.0 / norm2.sqrt();
            for a in 0..m {
                v[a] = next[a] * inv_norm;
            }
        }

        // Orient deterministically: make higher-marginal-contact (typically active/open) compartment positive,
        // or tie-break by first nonzero entry > 0.
        let mut corr_deg = 0.0f64;
        for (a, &i) in valid_idx.iter().enumerate() {
            corr_deg += v[a] * (row_sums[i] - med_sum);
        }
        let sign = if corr_deg < -1e-12 {
            -1.0
        } else if corr_deg > 1e-12 {
            1.0
        } else {
            let first_nz = v.iter().copied().find(|&x| x.abs() > 1e-12).unwrap_or(1.0);
            if first_nz < 0.0 { -1.0 } else { 1.0 }
        };

        // Standardize to robust [-1, 1] via 95th percentile absolute value clamp.
        let mut abs_vals: Vec<f64> = v.iter().map(|x| x.abs()).collect();
        abs_vals.sort_by(|a, b| a.total_cmp(b));
        let scale = abs_vals[(m * 95) / 100].max(1e-12);

        let mut out = vec![0.0f64; n];
        for (a, &i) in valid_idx.iter().enumerate() {
            out[i] = ((sign * v[a]) / scale).clamp(-1.0, 1.0);
        }
        out
    }

    /// Prolongate coarse compartment scores to fine bins of resolution `fine_res`.
    pub fn prolongate_to_fine(coarse: &[f64], coarse_bp: u64, fine_res: u64, fine_n: usize) -> Vec<f64> {
        let mut out = vec![0.0f64; fine_n];
        if coarse.is_empty() || coarse_bp == 0 {
            return out;
        }
        for (i, slot) in out.iter_mut().enumerate() {
            let pos = (i as u64) * fine_res + fine_res / 2;
            let ci = ((pos / coarse_bp) as usize).min(coarse.len() - 1);
            *slot = coarse[ci];
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coarsen_sums_upper_triangle_and_drops_diagonal() {
        // 10 fine bins at 1 kb, factor = 5 -> 2 coarse bins at 5 kb.
        // (1, 3) stays inside coarse bin 0 -> dropped.
        // (2, 6) and (4, 8) both map to coarse (0, 1) -> summed (3 + 7 = 10).
        let trips = vec![(1, 3, 5.0), (2, 6, 3.0), (4, 8, 7.0)];
        let fine = BandMatrix::from_triplets("chr1".into(), 10_000, 1_000, 10, 9, &trips);
        let coarse = fine.coarsen(5);
        assert_eq!(coarse.n_bins, 2);
        assert_eq!(coarse.resolution, 5_000);
        assert_eq!(coarse.nnz(), 1);
        assert!((coarse.get(0, 1) - 10.0).abs() < 1e-6);
    }

    #[test]
    fn coarse_eigenvector_recovers_ab_blocks() {
        // 60 bins at 200 kb = 12 Mb chromosome with alternating A/B blocks of 15 bins.
        let mut cm = CoarseCisMatrix::zeros(12_000_000, 200_000);
        let state = |i: usize| if (i / 15).is_multiple_of(2) { 1.0f64 } else { -1.0f64 };
        for i in 0..60 {
            for j in (i + 1)..60 {
                let d = (j - i) as f64;
                let base = 100.0 * d.powf(-1.0);
                let comp = (0.6 * state(i) * state(j)).exp();
                cm.add_sym(i, j, (base * comp) as f32);
            }
        }
        let ev = cm.compute_eigenvector();
        // Same-state bins should have same sign; opposite-state bins opposite sign.
        let s0 = ev[5].signum();
        assert!(s0 != 0.0);
        for (i, &val) in ev.iter().enumerate().take(60) {
            let expected_sign = s0 * state(i);
            assert!(
                val * expected_sign > 0.3,
                "bin {i}: ev={val} expected_sign={expected_sign}"
            );
        }
    }
}
