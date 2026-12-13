# rusty-loops (`v0.1.0` Experimental Proof-of-Concept)

Pure-Rust, CPU-only, bit-deterministic **structured Negative-Binomial + sparse OMP deconvolution + local-2D guard engine** for high-resolution chromatin **loops, directional extrusion stripes, TAD insulation barriers, global $P(s)$ loop scale, fixed-radius loop excess, and effective-equilibrium hub annotations** (500 bp – 10 kb Micro-C, RCMC, and deep Hi-C).

See [BLOGPOST.md](BLOGPOST.md) for the narrative write-up, schematics (`docs/figures/`), references, and caveats. Archived `v0.0.1` deep-dive tables live in [docs/BENCHMARKS_v001.md](docs/BENCHMARKS_v001.md); design history lives in [PROPOSAL.md](PROPOSAL.md), [PROPOSAL_V4.md](PROPOSAL_V4.md), and [PLAN_V4_1_REMEDIATION.md](PLAN_V4_1_REMEDIATION.md).

## Quick Start

```bash
cargo build --release

# Deconvolve 1–2 kb Micro-C / RCMC into loops, streamed barriers & directional stripes,
# P(s) log-derivative scaling, and quarantined SV blocks (`-o -` writes BEDPE to stdout)
./target/release/rusty-loops sample.mcool::resolutions/1000 \
  -o loops.bedpe \
  --barriers-out barriers.bed \
  --stripes-out stripes.bed \
  --scaling-out scaling.tsv \
  --sv-out sv_blocks.bedpe \
  --max-dist 2000000 -t 8 -v

# Super-resolve any 1–10 kb loop BEDPE to base-pair summits, score strand-resolved
# MNase footprints, and run 4-strand / spatial dispersion artifact QC from `.pairs.gz`
./target/release/rusty-loops refine loops.bedpe contacts.pairs.gz \
  -o loops.refined.bedpe -t 8 -v

# Optionally replace BEDPE anchor intervals with `[summit - 100, summit + 100]`
./target/release/rusty-loops refine loops.bedpe contacts.pairs.gz \
  --replace-coords --footprint-half-width 100 -o loops.200bp.bedpe

# Run unit & property tests (45 tests, incl. correlated-NB null calibration & refine super-resolution)
cargo test --workspace

# Run the synthetic 3D off-lattice Langevin polymer sanity check
cargo run --release --example polymer3d_bench
```

## Output Columns (`loops.bedpe`)

| Column | Meaning |
|---|---|
| `chrom1..end2`, `name`, `score` | Anchor bin coordinates (`[start, end)`), loop ID, and `-log10(q_value)` score |
| `summit_obs`, `summit_mu0` | Raw observed count and post-pedestal local null expectation at summit `(a, b)` |
| `support_obs`, `support_mu_null` | Summed observed count and leave-one-tether-out null expectation across the PSF support |
| `rel_occupancy` | Fitted Rouse-shaped PSF amplitude $f_{ab}$ relative to $P_0(5\text{ kb})$ |
| `extrusion_fraction` | Heuristic summit-disjoint extrusion-context score ($\pi_{\mathrm{ext}} \in [0, 1]$) via fixed-prior ridge shrinkage |
| `extrusion_pred`, `affinity_occupancy` | Heuristic partition $\pi_{\mathrm{ext}} \cdot f_{ab}$ and $(1 - \pi_{\mathrm{ext}}) \cdot f_{ab}$ |
| `lrt`, `p_value`, `q_value` | $\tau(s)$-calibrated leave-one-tether-out LRT, Šidák-adjusted p-value, and `M_eff` BH q-value |
| `halo_deviance_frac`, `component_tethers` | Fraction of LRT deviance supported by flanking halo pixels; number of co-deconvolved peaks in component |
| `abs_loop_prob` | Fixed-radius (`5 kb`) excess integral scaled by `--able-k` (default `0.25`, empirical Micro-C calibration) |
| `direct_fraction`, `direct_spring_k`, `hub_size` | Effective-equilibrium fBm Gaussian network leave-one-spring-out score, spring constant $k_{uv}$, and hub degree |

## Architecture (`#![forbid(unsafe_code)]`, MIT)

- `crates/rusty-loops-core`:
  - `dd`: 106-bit compensated double-double arithmetic (`Dd`) for zero-cancellation Prony adjoints and insulation difference arrays.
  - `matrix` & `io`: Compact `f32` upper-triangular banded CSR (`BandMatrix`), complete-diagonal coarsening (`1 kb → 5 kb`), `200 kb` cis compartment eigenvector (auto-disabled on `< 10 Mb` captures), streaming pure-Rust HDF5 `.mcool`/`.cool` (`hdf5-pure`, optional `hdf5-c`), and `.pairs`/`.pairs.gz` I/O.
  - `prony`: 12-rate ridge Householder-QR Prony distal normalizer (`P = 6` compartment Taylor terms, `< 5e-5` rel. error) and exact two-pass `Dd` windowed barrier adjoint (`< 1e-11` vs. brute force).
  - `model1d` & `caller`: `5 kb → fine` multigrid 1D solver using deterministic slabs, `P_0(s)`, adjacent-diagonal NB overdispersion $\phi(d)$, L1 directional barriers $(\tau_L, \tau_R)$, decoupled `poly_rate`-normalized sliding-diamond insulation barriers (`--barriers-out`, Li thresholding), directional stripes $(\gamma_+, \gamma_-)$ with focal-dot halo dilation and `O(1)` transverse ridge contrast, golden-section processivity $\lambda$, and damped NB-Sinkhorn visibility.
  - `psf` & `deconvolve`: Rouse Brownian-bridge PSF, Butler lattice-corrected Lugannani–Rice NB saddlepoint, distance-stratified genomic-control `TauProfile`, fixed `2 kb` physical-grid `M_eff` (decoupled from `--lp-bp`) with conservative two-stage streaming BH-FDR, `50 kb` SV quarantine, parallel connected-component OMP with `±1`-bin snapping, exact NB-zero 1-bin spike filter, post-OMP hybrid 2D local pedestal (7-of-8 trimmed Donut + interior Lower-Left `LL` + 4-axis ridge guard), converged profile leave-one-tether-out LRT, fixed-prior ridge-shrunk `extrusion_fraction` ($\pi_{\mathrm{ext}}$), and `5 kb` disk `abs_loop_prob`.
  - `hub_network` & `ps_scaling`: Per-hub effective-equilibrium fBm Gaussian network inversion (rank-1 shifted Cholesky, relaxed-Lasso springs, Sherman–Morrison `direct_fraction`) and Polovnikov $P(s)$ log-derivative extrusion scaling (`--scaling-out`).
  - `refine`: Single-pass `O(n_anchors)`-RAM `.pairs`/`.pairs.gz` (BGZF-safe `MultiGzDecoder`) engine for base-pair anchor super-resolution (`1D distal × 2D loop KDE`), strand-resolved `(-40 / +40 bp)` MNase protein-protection footprinting, and per-loop 4-strand uniformity ($\chi^2_3$) & `50 bp` pileup/IQR artifact QC.
- `crates/rusty-loops-cli`: Thin `clap` CLI (`rusty-loops` + `rusty-loops refine`) streaming one chromosome at a time with validated parameters.

## Base-Pair Anchor Refinement & Micro-C QC (`rusty-loops refine`)

Works on **any** BEDPE (`rusty-loops`, `rusty-hiccups`, `cooltools`, `Mustache`) paired with a 4DN `.pairs`/`.pairs.gz`/`.pairs.bgz` file, appending 16 columns while preserving all input columns verbatim:

- **Super-resolution summits:** `summit1_bp`, `summit2_bp` (`--replace-coords` optionally rewrites `start1..end2` to `summit ± footprint_half_width`).
- **Strand-resolved MNase footprint scores (ChIP-free):** `footprint_sharp{1,2}` (wall-to-flank log-ratio), `footprint_peak_ratio{1,2}` (`60 bp / 150 bp` concentration), `footprint_div_z{1,2}` (`-40 bp` `-`-strand / `+40 bp` `+`-strand divergent cut-wall z-score), `footprint_fwhm{1,2}_bp`.
- **4-strand & sub-bin dispersion QC (blacklist-free):** `n_pairs`, `strand_chi2_p` (exact $\chi^2_3$ test of `[++, +-, -+, --]` uniformity), `same_strand_frac`, `min_iqr_bp`, `pileup_50bp_frac`, `qc_flag` (`PASS`, `LOW_READS`, `STRAND_SKEW`, `PILEUP_ARTIFACT`, `STRAND_AND_PILEUP`, `TRANS_SKIPPED`).

**Verified on ENCODE A673 Micro-C (`ENCFF446XQA.pairs.gz`, `12.18M` real cis pairs across `chr1:10–30 Mb` + `chr1:121.5–125.5 Mb`, see `docs/figures/fig6_refine_footprint.png`):**
- **Speed & RAM:** **`0.60 s`** wall time, **`8.8 MB`** peak RSS (`~20M pairs/s`; `0.62 s` / `15.1 MB` on `1,218` dense `1 kb` loops).
- **Base-pair CTCF super-resolution (single-motif `5 kb` anchors, `n = 190`, zero ChIP/sequence):** median error drops from **`1,094 bp` (midpoint) → `21 bp`** (**52× finer**; **`76.3%` within `±50 bp`**, **`84.2%` within `±100 bp`**, **`86.3%` within `±200 bp`**). On strictly CTCF-free `H3K27ac+` enhancers (`n = 34`), error drops `933 bp → 318 bp` (`<=500 bp`: `29.4% → 82.4%`).
- ***De novo* CTCF vs. non-CTCF anchor classification (`n = 297`, zero ChIP/sequence):** `footprint_sharp` **AUROC = `0.861`**, `footprint_peak_ratio` **AUROC = `0.846`**, `footprint_div_z` **AUROC = `0.786`**.
- **Artifact QC (`1 kb` euchromatin vs. centromeric hotspot, zero blacklist):** `95.0%` (`207/218`) euchromatin `PASS`; `pileup_50bp_frac` AUROC = `0.775`, `same_strand_dev` AUROC = `0.739` (`0.826` combined).

Key CLI options (`rusty-loops refine --help`): `--min-dist-1d` (default `10000` bp), `--loop-pad` (auto: `0` for `>=4 kb` anchors, `1000` for `<4 kb`, clamped disjoint on close cis loops), `--smooth-sigma-bp` (default `150.0`), `--replace-coords`, `--footprint-half-width` (default `100` bp), `-o -` (stdout), `-t` (threads, bit-deterministic).

## Verified `v0.1.0` Benchmarks (Apple Silicon, `-t 8`, Strict 1:1 Bipartite Matching)

### 1. Whole-Chromosome 4DN HFFc6 `1 kb` (`chr2+chr17`, `±5 kb`, strict 1:1)
- **Independent non-Micro-C truth (`Ortho>=2`, $\ge 2$ non-Micro-C assays, $N = 4{,}707$):**
  - **Matched top-`3,419` precision:** **`rusty-loops 0.1.0` `51.7%`** (**#1**, `+4.3` to `+6.4 pp` above all competitors) vs `Mustache 1.3.3` `47.4%`, `rusty-hiccups` `46.7%`, `cooltools` API `45.3%`.
  - **Default-threshold 1:1 F1:** `rusty-loops 0.1.0` `37.4%` (`P=27.8, R=57.2`, `n=9,684`, **`17.1 s`**, `1.16 GiB`) vs `Mustache pt<0.05` `39.4%` (`1,838.8 s`, `6.98 GiB`, **108× slower**), `rusty-hiccups` `39.1%` (`3.14 s`, `1.56 GiB`), `cooltools` API `38.1%` (`363.3 s`, `3.53 GiB`, **21× slower**).
- **4DN `Multi>=2` ($N = 8{,}154$, includes HFF Micro-C calls):** `rusty-loops 0.1.0` **`46.3%`** (`P=42.7, R=50.7`, top-`3,419` P **`69.6%`**) vs `rusty-hiccups` `39.7%` (`67.0%`), `cooltools` `38.4%` (`65.0%`), `Mustache` `37.5%` (`62.9%`). `hub_size >= 3` CV AUROC: `0.694 → 0.708` (`+0.013`).

### 2. Targeted RCMC (`WT_BR1`, `chr5+chr8` dev & `chr3,6,18` held-out unseen loci)
- **Development loci (`chr5+chr8`, strict 1:1 `±5 kb`):**
  - `1 kb`: `rusty-loops 0.1.0` **`5.15 s`** / `156 MiB` (`33.9%` F1, `P=64.2, R=23.0`) vs `cooltools` `295.5 s` (`33.7%`), `rusty-hiccups` `0.25 s` (`38.6%`), `Mustache 1.3.3` `497.1 s` (`48.9%`).
  - `500 bp`: `rusty-loops 0.1.0` **`9.86 s`** / `246 MiB` (`41.0%` F1, `P=62.9, R=30.5`) vs `cooltools` `859.4 s` (`44.1%`), `rusty-hiccups` `0.67 s` (`47.2%`), `Mustache` (`19.9%`).
- **Held-out unseen loci (`chr3` *Sox2*, `chr6` *Nanog*, `chr18` *Fbn2*, frozen defaults):**
  - `WT_BR1 → WT_BR2` strict 1:1 `±5 kb` matched-$K$ reproducibility: **`1 kb` (`K=48`): `rusty-loops 91.7%` vs `rusty-hiccups 66.7%` (`+25.0 pp`)**; **`500 bp` (`K=55`): `rusty-loops 90.9%` vs `rusty-hiccups 58.2%` (`+32.7 pp`)**.
  - `DMSO_BR1 → IAA_BR1` persistent loops: `rusty-loops` recovers `150` (`1 kb`) and `189` (`500 bp`) persistent calls vs `36` and `35` for `rusty-hiccups`. *(On `< 2 Mb` capture-only windows, raw $\pi_{\mathrm{ext}}$ degrades to `0.48` because flanking TAD boundaries truncate at capture edges.)*

### 3. Barriers, Stripes, `GSE178982` Controlled CV, Null Calibration, & `2×2×2` Factorial
- **Barriers (`HFF chr2`, random CTCF = `15.7%` at `±5 kb`, `27.2%` at `±10 kb`):** `1 kb` **`56.8%`** vs `cooltools` `43.7%` top-`2,545` / `38.1%` all (`12.28 s` vs `99.27 s`, **8.1× faster**); `10 kb` **`82.7%`** vs `cooltools` `82.7%` top-`658` / `81.9%` all (`1.21 s` vs `2.31 s`).
- **Stripes (`HFF chr2 10 kb`, random CTCF = `27.2%`):** `rusty-loops 0.1.0` **`95.6%` CTCF**, `96.4%` (`27/28`) strand (`1.21 s`, `152 MiB`, `n=319`) vs `Stripenn` `77.6%` CTCF, `86.7%` (`13/15`, Fisher $p = 0.28$) strand (`51.48 s`, `9.56 GiB`, `n=210`, **43× faster, 64× less RAM**). `GSE chr1 5 kb`: `rusty-loops` `26 → 0` (`1.42 s`, `153 MiB`) vs `Stripenn` `158 → 12` (`104.94 s`, `18.7 GiB`).
- **Depth-matched `GSE178982 2 kb` (`chr1–19`, `n=7,524`, `1,225` persistent):** 5-fold CV predicting cohesin loss controlling for `dist + lrt` lifts AUROC **`0.711 → 0.786` (`+0.075`)** (`<100 kb`: `+0.045`, `100–500 kb`: `+0.075`, `500 kb–2 Mb`: `+0.011`; raw `0.758`).
- **Empirical null calibration:** `0` FPs across `40,817` tested cells over 5 zero-loop correlated-NB null regimes (`1 kb` & `5 kb`, `3×3` & `5×5` spatial correlation, plus `1.4×` unmodeled 2D patch); `0` pure-null FPs and `9/9` TP / `3` FP on `polymer3d_bench`.

#### Full `2×2×2` Factorial Ablation (`rusty-loops 0.1.0`, development set, many-to-one)

| Variant (`1D`, `OMP`, `2D`) | HFF `1 kb` `Multi>=2` F1 (P / R) | HFF `AnyAb` F1 | HFF Top-`3,419` P* | RCMC `1 kb` `±5 kb` F1 (P) | RCMC `500 bp` `±5 kb` F1 (P) | `GSE 2 kb` UT / AID |
|---|---:|---:|---:|---:|---:|---:|
| `P(s)` only `(0,0,0)` | `28.4%` (`63.8` / `18.3`) | `16.4%` | `63.8%` | `7.9%` (`100.0`) | `11.5%` (`93.9`) | `4,480` / `723` |
| `+ 2D Img only` `(0,0,1)` | `24.3%` (`68.7` / `14.8`) | `13.6%` | `68.7%` | `7.6%` (`100.0`) | `10.9%` (`93.3`) | `3,232` / `605` |
| `+ 1D Bio only` `(1,0,0)` | `33.9%` (`65.7` / `22.8`) | `19.6%` | `65.7%` | `10.0%` (`86.8`) | `11.0%` (`91.8`) | `4,374` / `725` |
| `1D + 2D (no OMP)` `(1,0,1)` | `29.3%` (`69.6` / `18.5`) | `16.9%` | `69.6%` | `9.1%` (`90.6`) | `10.7%` (`91.5`) | `3,008` / `609` |
| `P(s) + OMP` `(0,1,0)` | `40.7%` (`29.2` / `67.1`) | `30.6%` | `68.3%` | `47.0%` (`61.6`) | `50.5%` (`61.0`) | `13,818` / `1,910` |
| `OMP + 2D Img` `(0,1,1)` | `45.7%` (`36.7` / `60.4`) | `32.7%` | `69.3%` | `46.9%` (`65.5`) | `49.9%` (`62.9`) | `9,748` / `1,626` |
| `1D + OMP` (Pure Bio) `(1,1,0)` | `48.2%` (`40.2` / `60.1`) | `34.6%` | `71.2%` | **`48.6%`** (`63.0`) | **`51.8%`** (`64.5`) | `9,998` / `1,823` |
| **Full `rusty-loops 0.1.0` `(1,1,1)`** | **`50.1%`** (**`47.1`** / `53.6`) | **`34.6%`** | **`71.3%`** | `48.1%` (**`66.5`**) | `51.7%` (**`68.0`**) | **`7,524`** / **`1,572`** |
| `0.1.0 w/o 1D barriers` | `46.0%` (`38.2` / `57.8`) | `32.7%` | `68.3%` | `45.5%` (`63.1`) | `48.7%` (`62.0`) | `9,757` / `1,622` |
| `0.1.0 w/o 1D stripes` | `50.1%` (`46.9` / `53.8`) | `34.7%` | `71.4%` | `49.2%` (`68.9`) | `52.4%` (`69.1`) | `7,834` / `1,575` |

*\*Evaluated at `min(n, 3,419)`; the four `no-OMP` rows emit `1,563–2,553` total loops.*

## Known Limitations
- **Equilibrium hub annotation (`hub_network`):** Models hubs as an effective-equilibrium Gaussian spring network (same approximation as PHi-C / HIPPS-DIMES / HLM); active extrusion is absorbed into effective springs, and the CV AUROC gain over `LRT` on `hub_size >= 3` is modest (`+0.013`).
- **Capture-only `< 2 Mb` windows:** `extrusion_fraction` and `abs_loop_prob` rely on whole-chromosome TAD context and $Z_{1\text{kb}}$; both degrade on isolated `< 2 Mb` capture loci (seen on unseen RCMC `chr3/6/18`).
- **Coarse `5–10 kb` Hi-C and RCMC microcompartments:** Use `rusty-hiccups` at `5–10 kb` Hi-C or when highest raw precision on targeted RCMC squares is the priority.
- **Long-range `> 2 Mb` $\pi_{\mathrm{ext}}$:** Beyond `2 Mb`, `extrusion_fraction` has no predictive power (`AUROC = 0.47`) because >2 Mb loops reflect Polycomb/compartment clustering rather than intra-TAD extrusion corners.
