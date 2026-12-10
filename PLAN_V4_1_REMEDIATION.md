# Plan v4.1 (Audited): Complete Remediation of Independent Peer-Review Findings

**Target:** Address every mathematical, statistical, engineering, and benchmarking defect identified in the independent critical peer review of `rusty-loops` (`8b0dbc6`), incorporating all 7 MUST-FIX revisions from the adversarial plan audit (`418c960f`), while keeping `#![forbid(unsafe_code)]`, `0` clippy warnings (`-D warnings`), 100% bit-determinism across `-t`, and `< 2 GB` RAM genome-wide at 1 kb.

---

## 1. Fix `abs_loop_prob` & `rel_occupancy` Distance / Resolution Scaling (`psf.rs`, `deconvolve.rs`)

### Defects Fixed
- Variable cosine-tapered PSF (`r_max(s)` growing `4 → 11 kb`, `min_r_bins = 2` jumping to `10–20 kb` at `5–10 kb`, `max_r_bins = 12` clipping at `500 bp`) caused `3.3×` distance bias and `5.7×` resolution drift.
- `alpha_loc` pedestal inflation (`up to 12×`) prior to refitting `f_hat` — worsened by `oct_obs[oct] += y` (raw `y` instead of `y_no_nb` at `deconvolve.rs:1463`) — crushed RCMC `abs_loop_prob` to `0.43%`.
- `d_ref = (5000 / res).round().clamp(1, ..)` shifted `s_ref` to `6 kb` at `2 kb` and `10 kb` at `10 kb`.

### Exact Audited Fix
1. **Exact `5,000 bp` reference anchoring in native `p0` units (`psf.rs`):**
   - Interpolate `p0_at_bp(model, 5_000.0)` in log-log space on `model.p0` (keeping native counts-per-`res × res`-bin units so Newton step clamps stay well-conditioned!).
   - When `res > 5_000` (e.g. `10 kb`), anchor power-law extrapolation at `d_lo = model.ignore_diags.max(1)` via `model.p0[d_lo] * ((d_lo as f64) * res / 5_000.0).powf(model.alpha_psf)`.
   - Fix stale doc comment (`max_r_bins = 12`).
2. **Fixed physical-radius AbLE integration (`R_able = 5,000 bp`) outside `alpha_loc` (`deconvolve.rs`):**
   - Fix `deconvolve.rs:1463`: accumulate `oct_obs[oct] += y_no_nb` (not raw `y`) so dense neighbor tethers in RCMC/E–P hubs do not artificially inflate `alpha_loc`!
   - Snapshot pre-pedestal `pre_pedestal_f` for `kept_active` immediately before `alpha_loc` inflation so `mu_other_tethers` is on the exact same un-pedestaled scale as `mu_bg_stripe`.
   - For each surviving loop `(a, b)`, integrate visibility-normalized excess with unit weight (`w = 1.0`, NO `w_area` discontinuity!) over all valid pixels `(ri, rj)` in the fixed physical circle $B(a, b;\, R_{\text{able}} = 5\text{ kb})$ (`(di * res)^2 + (dj * res)^2 <= R_able^2`, always including `(a, b)`):
     $$I_{\text{able}}(a, b) = \max\!\left(0,\; \sum_{(i, j) \in B(a, b;\, R_{\text{able}})} \frac{Y_{ij} - \mu_{\text{bg+stripe}}(i, j) - \mu_{\text{other\_tethers,pre}}(i, j)}{v_i v_j}\right)$$
   - Guard every pixel `(ri, rj)` with `ri < n_bins && rj < n_bins && rj > ri && rj - ri >= ignore_diags && rj - ri <= max_d && mask.valid[ri] && mask.valid[rj] && v[ri] > 0.0 && v[rj] > 0.0 && !sv_mask.is_flagged(ri, rj)`.
   - Read `Y_ij` from `u.y[pid]` whenever `(ri, rj)` is inside `u.map` (preserving 1-bin spike excision!) and from `mat.get(ri, rj)` otherwise; compute `mu_other_tethers,pre` from the pre-pedestal `pre_pedestal_f` sum over all `other != idx` active tethers whose support contains `(ri, rj)`.
   - Put `max(0, ...)` **outside** the pixel sum (`E[Y - mu] = 0` on background pixels -> zero noise-floor bias).
   - Normalize by the resolution-invariant `Z_1kb`: `abs_loop_prob = (cfg.able_k * I_able / model.z_1kb).clamp(0.0, 1.0)`.
   - Re-verify `--able-k` against `p_true` in `polymer3d_bench` and cross-resolution `1 kb / 2 kb / 5 kb / 10 kb` Micro-C.

---

## 2. Fix `compute_extrusion_fraction` ($\pi_{\text{ext}}$) & Remove Dead Code (`deconvolve.rs`, `model1d.rs`, `matrix.rs`)

### Defects Fixed
- Subsampling `step = (i1 - i0) / 8` and `arm_step = (d_hi - d_lo) / 16` discarded `93.4%` of corner pixels and `87.5%` of arm pixels at `1 kb`.
- Poisson SE ignored NB overdispersion, while naive `Var_NB / (y + 1)^2` would inflate SE on insulated TAD corners (`y << e`).
- `e_corner` normalized by `model.p0[d]` without compartment terms (`kappa1`, `dP1`), confounding A/B & Polycomb compartment corners.
- Dead `calibrate_extrusion_attribution`, `kappa_bb`, `kappa_sb`, `beta_ap`, `predicted_extrusion_corner`, `barrier_sym_penalty`, and `compute_local_capture_eigenvector` cluttered the codebase and forced `&mut Model1D`.

### Exact Audited Fix
1. **Zero count subsampling + compartment-corrected `poly_rate` + scale-consistent NB SE (`deconvolve.rs`):**
   - For `e_corner` (`LL`, `UL`, `LR`): sum **100% of observed sparse CSR nonzeros** inside `[i0..i1) × [j0..j1)` via `mat.row_slice(ri)` + `partition_point`. Compute `exp` and `sum_phi_mu2 = sum phi_d * mu^2` using `mu = vi * model.v[rj] * model.poly_rate(ri, rj)` (which includes `p0[d]`, `dp1[d]`, `exp(kappa1 * c_i * c_j)` and EXCLUDES barriers/stripes!), using exact summation for `q_bins <= 12` and area-scaled grid sampling (`exp *= area_scale`, `sum_phi_mu2 *= area_scale`, linear!) ONLY for the smooth denominator when `q_bins > 12`.
   - For `e_inward` (`[a ± w_arm]` and `[b ± w_arm]`): sum **100% of sparse CSR nonzeros** (Winsorized at `4 * e + 2`) using **row-outer** scans for `out_a` and `in_b` (`1` `partition_point` per row -> `9×` fewer binary searches), compartment-corrected `vi * v_j * poly_rate(ri, rj)`, and short-circuiting `(kappa1 * ci * cj).exp()` to `1.0` when `kappa1 == 0 || ci == 0 || cj == 0`.
   - Scale-consistent NB delta-method SE under $Y_k \sim \text{NB}(\hat{r}\mu_k, \phi_k)$:
     $$\text{Var}(\ln(Y + c)) \approx \frac{1}{y + c} + \frac{\sum_k \phi_k \mu_k^2}{(e + c)^2}$$
     with `c = 1.0` for `LL` / arms and `c = 2.0` for `UL + LR`.
   - Parallelize `compute_extrusion_fraction` across surviving loops via `rayon::into_par_iter()` (100% deterministic).
2. **Delete all dead code:** Remove `calibrate_extrusion_attribution`, `Model1D::predicted_extrusion_corner`, `Model1D::kappa_bb`, `Model1D::kappa_sb`, `Model1D::beta_ap`, `Model1DConfig::barrier_sym_penalty`, and `CoarseCisMatrix::compute_local_capture_eigenvector`. Change `deconvolve_chrom` to take `model: &Model1D` (immutable).
3. **Honest documentation:** Describe `extrusion_fraction` ($\pi_{\text{ext}}$) accurately as a **summit-disjoint extrusion-context score**.

---

## 3. Fix `hub_network.rs` Bugs, Post-Global-FDR Consistency & Honest Evaluation

### Defects Fixed
- Centroid shift (`node_bin`) missed loop summits at `500 bp` / `1 kb` with `w_q = 1`.
- `r_obs <= 1.05` hardcoded `direct_fraction = 1.0` even with `direct_spring_k = 0.0`.
- Fixed `RATIO_PSEUDOCOUNT = 2.0` crushed sparse distal `1 kb` loops, while too-small `c0 = 0.25` without a count floor would let single random reads spawn false uncalled springs.
- `K > 48` ego-subgraphs only gathered 1-hop neighbors (never 2-hop).
- `annotate_hub_network` ran BEFORE `apply_global_bh_fdr`, leaving stale `hub_size` / `direct_fraction` after global pruning.

### Exact Audited Fix
1. **Exact summit queries, safe adaptive `c0`, and uncalled-edge count floor (`hub_network.rs`):**
   - For every called hub edge `(u, v)`, evaluate `measure_poly_patch_ratio` at the **strongest-LRT called loop summit `(bin1, bin2)`** mapping to `(u, v)` (not the shifted `node_bin` centroid).
   - Scale shrinkage with `c0 = (0.25 * exp).clamp(0.5, 2.0)`.
   - Return `(r_obs, z, obs)` from `measure_poly_patch_ratio`, and require `obs >= 4.0 && z >= 3.0 && r_obs >= 1.5` before adding an uncalled background pair as a candidate spring!
2. **Fix `r_obs <= 1.05` contradiction in BOTH `K == 2` and `K >= 3`:** Set `direct_spring_k = 0.0` AND `direct_fraction = 0.0` whenever `r_obs <= 1.05`.
3. **True 2-hop BFS ego-subgraph for `K > 48`:** Deterministic expansion ordered by `(incident_lrt desc, node_id asc)` with deduplication up to `MAX_HUB_K = 48`.
4. **Cache-miss-free post-global-FDR consistency (`hub_network.rs`, `caller.rs`, `main.rs`):**
   - Build `ChromHubCache` during per-chrom processing (while `BandMatrix` is in RAM):
     - Define each pre-FDR node's representative bin as its **strongest-LRT (max LRT, tie-broken by min `(bin1, bin2)`) anchor bin**, NOT an arithmetic mean that drifts when edges are pruned!
     - Store per-chrom pre-FDR node assignments (`bin -> node_id`, `node_bin`), called-edge summit `(r_obs, z, obs)`, and uncalled-pair `(node_u, node_v) -> (r_obs, z, obs)` for all pairs in pre-FDR components (`K <= 256` all pairs, `K > 256` all pairs within 2-hop ego-subgraphs).
   - After `apply_global_bh_fdr(&mut all_loops, ...)`, re-run `annotate_hub_network_from_cache(&hub_caches, &mut all_loops)` on the exact surviving loops using those fixed node IDs & pre-cached patch statistics (splitting disconnected sub-components cleanly after pruned edges are removed; falling back to ego-subgraphs if any pair wasn't pre-cached in a giant `K > 256` hub). Zero cache misses, `< 1 MB` RAM per chrom, `< 20 ms` genome-wide!
5. **Honest scientific validation:** Evaluate asynchronous bystander triangle (`p_active = 0.35`, both called status and direct `solve_hub_network`) + well-separated `35 kb` clique in `polymer3d_bench.rs`, and 5-fold CV logistic regression (`LRT` vs `LRT + direct_fraction`) restricted to `hub_size >= 3` on HFFc6 `4DNFI32J1C6W`.

---

## 4. Fix `ps_scaling.rs` Naming, Threshold Consistency, `RAD21-AID` Specificity & `GENOME` `z_1kb`

### Exact Audited Fix
1. **Honest naming:** Rename `unanchored_loop_size_bp` → `global_loop_scale_bp` in `PsScalingSummary` and TSV header.
2. **Clean extrusion-hump detection:** Require two-sided prominence `prom_left >= 0.12 && prom_right >= 0.12` (keeping `prom_left` strictly over `[10 kb, s_peak)` and `prom_right` over `(s_peak, s_max]`). Sync `PROPOSAL_V4.md` and doc comments to `0.12 / 0.12`.
3. **Decouple `~3 kb` Micro-C fiber dip from `[10 kb, s_peak)` peak prominence:**
   - Lower `d_min` in `compute_ps_scaling` from `4 kb` to `((2_000.0 / res).ceil() as usize).max(ignore_diags.max(2))` so `ss` reaches `2 kb` at `res <= 1 kb`.
   - Keep `prom_left` strictly over `[10 kb, s_peak)` during peak selection so the `~3 kb` nucleosome fiber dip never triggers false shoulders on `RAD21-AID`.
   - After selecting `pm`, perform a separate argmin scan over `[s_min, s_peak)` for `dip_scale_bp` and `dip_slope`, while setting `est_loop_density_per_mb > 0` ONLY when `extrusion_shoulder_detected && dip_scale_bp >= 8_000.0`.
4. **Fix `GENOME` row `z_1kb`:** Report the median `z_1kb` across pooled chromosomes (`chrom_len_bp >= s_max_bp && z_1kb > 1e-12`, falling back to all rows with `z_1kb > 1e-12`).

---

## 5. Fix Engineering Bugs, Memory Streaming, Unbalanced Masking, CLI Ergonomics & Test Suite

1. **Fix `hdf5-c` compile error & parity (`io.rs:524–605`):** Replace undefined `coarse_div` with `(((lr as u64) * res_u64) / COARSE_COMPARTMENT_BP) as usize`, read `bins/{opts.weight_name}`, honor `divisive_weights` and `ignore_diags`, and fall back to `mask_unbalanced_bins` if weights are absent or all-NaN (matching `load_chrom_pure`).
2. **Capture-safe unbalanced MAD masking (`io.rs`):**
   - Implement `mask_unbalanced_bins(mat: &BandMatrix, ignore_diags: usize) -> Vec<bool>` using **symmetric** cis marginals (`marg[i] += c; marg[j] += c` for `d >= ignore_diags`).
   - Skip MAD masking on tiny synthetic matrices (`< 32` nonzero bins; mark only `marg[i] > 0` valid).
   - Use consistency-scaled floored dispersion `sigma_ln = (1.4826 * mad_ln).max(0.25)`.
   - Mask low-coverage bins (`marg[i] < max(3.0, exp(med_ln - 3.0 * sigma_ln))`).
   - Protect unbalanced capture loci (e.g., RCMC) from false repeat masking: only mask an upper outlier (`marg[i] > exp(med_ln + 6.0 * sigma_ln)`) when it ALSO spikes sharply above its local `±100 kb` neighborhood (`marg[i] > 5.0 * local_med_100kb`)!
   - Also apply fallback in BOTH `load_chrom_pure` and `load_chrom_c` when `bins/weight` exists but is all-NaN (`!valid.iter().any(|&v| v)` -> `cooler_weight: None` + `mask_unbalanced_bins`).
3. **Stream `--barriers-out` & `--stripes-out` per chromosome (`caller.rs`, `main.rs`):** Open buffered writers before the chromosome loop, write headers once, and flush each chromosome's barriers and stripes immediately with running deterministic IDs instead of retaining `Vec<ChromBiophysicalResult>` in RAM.
4. **CLI ergonomics & doc-sync (`main.rs`, `deconvolve.rs`, `psf.rs`):**
   - Direct `tracing_subscriber::fmt()` to `.with_writer(std::io::stderr)` and support `-o -` for clean stdout BEDPE output on macOS/Linux.
   - Expose and validate `--min-summit-fold` (`1.5`, `>= 1.0`), `--barrier-l1-z` (`3.5`, `> 0.0`), `--stripe-l1-z` (`6.0`, `> 0.0`), `--lp-bp` (`1500.0`, `> 0.0`), and validate `--z-init` (`> 0.0`).
   - Fix all stale doc comments (`z_init = 3.5`, `max_tethers_per_component = 256`, `max_r_bins = 12`).
5. **Expand automated test suite (`15 → 25+` tests):**
   - `io.rs`: `.pairs` loader + `mask_unbalanced_bins` (low-coverage/repeat masking + capture-locus preservation).
   - `caller.rs`: `apply_global_bh_fdr` + BEDPE/BED/TSV writers.
   - `deconvolve.rs`: `compute_extrusion_fraction` compartment-corner invariance, `detect_sv_blocks`, `abs_loop_prob` distance & resolution invariance (`1 kb / 2 kb / 5 kb`).
   - `hub_network.rs`: `r_obs <= 1.05 => direct_fraction == 0.0` (`K=2` & `K=3`), exact summit query vs centroid shift, uncalled count floor, 2-hop ego-subgraph traversal, post-global-FDR re-annotation.
   - Thread determinism test: `-t 1` vs `-t 4` bit-identical `call_chrom_biophysical` output.

---

## 6. Upgrade Benchmarks for Complete Scientific Rigor (Run ONLY after user gives permission)

1. **`polymer3d_bench.rs`:**
   - Add Fudenberg-2016 extruder-extruder steric blocking, higher extruder density (`18` extruders on `600 kb`), tight divergent `< >` boundary pairs (`220/222`, `390/392`), and `n_sweeps = 500` so cross-boundary insulation genuinely drops `< 0.7×`.
   - Test asynchronous bystander triangle (`p_active = 0.35`, reporting both called status & direct `solve_hub_network`) + well-separated (`35 kb`) 3-way direct clique.
   - Report ALL metrics transparently (WT empirical FDR, CTCF barriers, `abs_loop_prob` vs `p_true` median ratio & RMSE, bystander triangle & direct clique).
2. **Depth-matched `GSE178982` (`RAD21-AID` & `WAPL-AID`):** Exact binomial pixel thinning to match UT depth across `chr1–chr19` at `2 kb` & `5 kb`, reporting ALL strata (including `2 kb 500 kb–2 Mb`) and per-chrom `RAD21-AID` detection counts.
3. **LRT-controlled `direct_fraction` evaluation on HFFc6 `4DNFI32J1C6W`:** Restrict to `hub_size >= 3`, run 5-fold CV logistic regression (`LRT` vs `LRT + direct_fraction`) on orthogonal antibody assays, plus cross-resolution `abs_loop_prob` ratio (`1 kb` vs `10 kb`), and report every result honestly in `README.md`.
