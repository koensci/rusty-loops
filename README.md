# loris (`rusty-loops`, `v0.1.0` Experimental Proof-of-Concept)

Pure-Rust, CPU-only, bit-deterministic **mixed biophysical + local-2D deconvolution engine** for ultra-high-resolution chromatin **loops, directional extrusion stripes, barrier impedances, cohesin processivity ($\lambda$), global $P(s)$ loop scale, AbLE looping probabilities, and enhancer–promoter microcompartments** (500 bp – 10 kb Micro-C, RCMC, and deep Hi-C).

See [BLOGPOST.md](BLOGPOST.md) for the full write-up, explanatory schematics (`docs/figures/`), standard-tool benchmarks (`cooltools`, `Mustache 1.3.3`, `Stripenn 1.1.65.22`, `rusty-hiccups`), 9-variant `0.0.1` ablation study, `2×2×2` biophysical vs. image-processing factorial ablation on `0.1.0`, and the `0.0.1 → 0.1.0` mixed-model upgrade. Design history lives in [PROPOSAL.md](PROPOSAL.md), [PROPOSAL_V4.md](PROPOSAL_V4.md), and [PLAN_V4_1_REMEDIATION.md](PLAN_V4_1_REMEDIATION.md).

## Quick Start

```bash
cargo build --release

# Deconvolve 1–2 kb Micro-C / RCMC into loops (with abs_loop_prob & direct_fraction),
# streamed barriers & directional stripes, P(s) log-derivative scaling, and quarantined SV blocks
# (`-o -` writes BEDPE cleanly to stdout with logs on stderr)
./target/release/rusty-loops sample.mcool::resolutions/1000 \
  -o loops.bedpe \
  --barriers-out barriers.bed \
  --stripes-out stripes.bed \
  --scaling-out scaling.tsv \
  --sv-out sv_blocks.bedpe \
  --max-dist 2000000 -t 8 -v

# Run unit & property tests (37 tests: Prony adjoint, insulation barriers, stripes, TauProfile, fBm hubs, P(s) scaling, Z_1kb, edge cases, I/O, determinism)
cargo test --workspace

# Run the pure-Rust decorrelated 3D off-lattice Langevin bead-spring polymer benchmark
cargo run --release --example polymer3d_bench
```

## Architecture (`#![forbid(unsafe_code)]`, MIT)
- `crates/rusty-loops-core`:
  - `dd`: 106-bit compensated double-double arithmetic (`Dd`) for zero-cancellation Prony adjoints.
  - `matrix`: Compact `f32` upper-triangular banded CSR (`BandMatrix`), complete-diagonal integer-factor coarsening (`1 kb → 5 kb`), and whole-chromosome `200 kb` cis O/E compartment eigenvector (auto-disabled on `< 10 Mb` single-locus captures).
  - `io`: Pure-Rust streaming HDF5 `.mcool`/`.cool` reader (`hdf5-pure`, plus optional `hdf5-c` feature) and `.pairs`/`.pairs.gz` reader with single-pass `200 kb` coarse cis accumulation and capture-safe symmetric log-MAD low-coverage/repeat masking (`mask_unbalanced_bins`, with all-NaN weight fallback).
  - `prony`: Householder-QR 12-rate Prony distal normalizer (`P = 6` compartment Taylor terms, `< 5e-5` rel. error) and exact two-pass `Dd` windowed barrier adjoint $\partial\mathcal{L}_{\text{distal}}/\partial\tau_{k+1/2}$ (`< 1e-11` vs. brute force).
  - `model1d` & `caller`: `5 kb → fine` multigrid 1D field solver using sliced $O(N + W_{\max})$ deterministic slabs, `B_bg`-conditioned $P_0(s)$, post-Sinkhorn unconditioned $P_{\text{emp}}(s)$, TAD-immune adjacent-diagonal NB overdispersion $\phi(s)$, L1 proximal barriers $(\tau^{\leftarrow}, \tau^{\rightarrow})$ with `±5 kb` stripe-launch & flank-asymmetry polarity, decoupled `O(nnz + n * w_bins)` `poly_rate`-normalized sliding-diamond insulation barriers (`--barriers-out`, 106-bit `Dd` difference arrays + Li thresholding), symmetric intra-TAD continuous-shaft directional extrusion stripes $(\gamma^{\rightarrow}, \gamma^{\leftarrow})$ with focal-dot dilation, `O(1)` transverse ridge contrast, finite-width transverse shoulder learning (`gamma_*_eff`), continuous golden-section refined processivity $\lambda$, and damped NB-Sinkhorn visibility.
  - `psf` & `deconvolve`: Excluded-volume Rouse Brownian-bridge PSF anchored at exact log-log interpolated `P0(5 kb)`, Butler lattice-corrected Lugannani–Rice NB-sum saddlepoint (with NB score weights & positive-tail guard), TAD-immune distance-stratified Genomic-Control spatial-correlation calibration (`TauProfile`, 4 log-interpolated physical strata), unconditional geometric resolution-invariant $M_{\text{eff}}$ with genome-wide BH-FDR, post-1D-barrier `50 kb` SV quarantine, lazy dirty-tracked parallel connected-component OMP with `±1`-bin snapping, resolution-aware 1-bin spike excision, post-OMP hybrid 2D local pedestal (7-of-8 trimmed neighbor-subtracted Donut + strictly interior Lower-Left `LL` quadrant + 4-axis ridge guard), true profile leave-one-out LRT, signed empirical-Bayes summit-disjoint extrusion-context score ($\pi_{\text{ext}} \in [0, 1]$ with tether-subtracted anchor insulation valleys and near-field asymmetry), and fixed physical-radius (`R_able = 5 kb`) un-pedestaled AbLE looping probability (`abs_loop_prob`, `--able-k`).
  - `hub_network`: Per-hub fractional Brownian motion (fBm) Gaussian polymer network inversion (PHi-C / HIPPS-DIMES / HLM bridge) via rank-1 shifted Cholesky, 2-stage relaxed-Lasso convex maximum-entropy direct springs $k_{uv} \ge 0$, true 2-hop BFS ego-subgraphs for `K > 48`, exact summit queries, uncalled-pair count/Z guard (`obs >= 4, z >= 3.0, r_obs >= 1.5`), Sherman–Morrison leave-one-spring-out `direct_fraction`, and lightweight `ChromHubCache` post-global-BH-FDR re-annotation.
  - `ps_scaling`: Analytical $P(s)$ log-derivative global extrusion summary (`--scaling-out`, `global_loop_scale_bp`, two-sided `[10 kb, s_peak)` prominence `>= 0.12 / 0.12`, full `[max(2*res, 2 kb), s_peak)` short-scale dip scan with Hi-C-regime `>= 8 kb` loop-density gating), analytic tail-bridged 1-kb cis normalizer `Z_1kb`, and streaming `Z_1kb`-normalized genome-wide pooling (`GENOME` row reports median per-chrom `z_1kb`).
- `crates/rusty-loops-cli`: Thin `clap` CLI (binary name `rusty-loops`) streaming one chromosome at a time (including per-chromosome streamed `--barriers-out` and `--stripes-out`), `-o -` stdout support with `stderr` tracing, and validated parameters (`--fdr`, `--z-init`, `--min-summit-fold`, `--barrier-l1-z`, `--stripe-l1-z`, `--lp-bp`, `--able-k`, `--capture-len-bp`, `--no-hybrid-pedestal`, `--multiscale-psf`, `--max-component-tethers`).

## Verified Benchmarks (`v0.1.0` Mixed Model & Standard-Tool Comparisons, Apple Silicon, `-t 8`)

### Standard-Tool & `0.0.1 → 0.1.0` Mixed-Model Summary

- **4DN HFFc6 `1 kb` (`chr2+chr17` vs `4DNFI32J1C6W`, `±5 kb`):**
  - **`loris 0.1.0` (Mixed Model):** **`17.4 s`**, `1.16 GiB`, `n = 9,684` — **`Multi>=2` F1 = `50.11%`** (`P = 47.1%`, `R = 53.6%`, **`+10.9 pp` precision / `+4.5 pp` F1** vs `0.0.1`; **`62.9%` F1** at `±10 kb`), **`AnyAb` F1 = `34.65%`**, matched top-`3,419` **`Multi>=2` P = `71.3%` / F1 = `44.52%`** (**#1 of all 4 callers**, `AnyAb` P `60.5%`), `hub_size >= 3` CV AUROC `0.694 → 0.708` (`+0.013–0.014`).
  - `loris 0.0.1` *(pure 1D+PSF)*: `24.8 s`, `1.21 GiB`, `n = 14,681` — `Multi>=2` F1 = `45.62%` (`P = 36.2%`, `R = 61.7%`), `AnyAb` F1 = `32.97%`.
  - `rusty-hiccups` (`p=5, w=10`): `3.14 s`, `1.56 GiB`, `n = 3,490` — `Multi>=2` F1 = `42.64%` (`P = 66.3%`, `R = 31.4%`), `AnyAb` F1 = `29.13%`.
  - `cooltools dots` Python API (`p=5, w=10`): `363.3 s` (**21× slower**), `3.53 GiB`, `n = 3,419` — `Multi>=2` F1 = `41.36%`, `AnyAb` F1 = `28.43%`.
  - `Mustache 1.3.3` (`pt < 0.05` / `< 0.10`): `1,838.8 s` (**105× slower**), `6.98 GiB`, `n = 3,665 / 4,395` — `Multi>=2` F1 = `40.94% / 40.53%`, `AnyAb` F1 = `30.70% / 31.66%`.
- **Targeted RCMC `WT_BR1` (`chr5+chr8` vs `MicrocompartmentLoops_PlusMin1kb.bedpe`):**
  - `1 kb`: `loris 0.1.0` **`5.15 s`** / `156 MiB` (`±3 kb` P=`59.1%` F1=`38.87%`, `±5 kb` **F1=`48.10%`** — **`+4.1 pp` vs `0.0.1`, matching `cooltools` `48.26%` in 57× less time**; `chr5` `54.6%`) vs `cooltools` API `295.5 s` (`48.26%`), `rusty-hiccups` `0.25 s` (`54.41%`), and `Mustache 1.3.3` `497.1 s` (`64.59%`).
  - `500 bp`: `loris 0.1.0` **`9.86 s`** / `246 MiB` (`±3 kb` F1=`44.05%`, `±5 kb` P=`68.0%` F1=`51.67%`; `chr5` `58.5%`, `chr8` P `72.8%`) vs `cooltools` API `859.4 s` / `2.18 GiB` (`±5 kb` F1=`59.41%`, **87× slower**), `rusty-hiccups` `0.67 s` / `116 MiB` (`±5 kb` F1=`61.88%`), and `Mustache 1.3.3` (`22.85%`).
- **TAD Barriers vs `cooltools insulation` (`HFF chr2`, blind ENCODE CTCF):**
  - `10 kb`: `loris 0.1.0` **`1.21 s` / `152 MiB`** (`n = 658`, **`82.7%` CTCF**, matched top-`658` `82.7%`) vs `cooltools insulation` `2.31 s` / `1.19 GiB` (`n = 689`, `81.9%` all / `82.7%` top-`658`) — **matches top-$K$ precision and beats all-calls in 1.9× less time and 8.0× less RAM**.
  - `1 kb`: `loris 0.1.0` **`12.28 s` / `1.02 GiB`** (`n = 2,545`, **`56.8%` CTCF**, matched top-`2,545` `56.8%`) vs `cooltools insulation` `99.27 s` / `2.99 GiB` (`n = 4,190`, `38.1%` all / `43.7%` top-`2,545`) — **`+13.1 pp` matched-$K$ (`+18.7 pp` all) CTCF precision in 8.1× less time**.
- **Directional 1D Stripes vs `Stripenn 1.1.65.22` (`-n 8`):**
  - `HFF chr2 10 kb`: `loris 0.1.0` **`1.21 s` / `152 MiB`** (`n = 319`, **`95.6%` CTCF**, **`96.4%` JASPAR strand**, `n_unamb = 28`) vs `Stripenn` `51.48 s` / `9.56 GiB` (`n = 210`, `77.6%` CTCF, `86.7%` strand, `n_unamb = 15`) — **43× faster, 64× less RAM, `+18 pp` CTCF**. At `1 kb`, `loris 0.1.0` achieves **`92.4%` CTCF** and **`100.0%` (`32/32`) strand concordance** (`chr17 10 kb`: **`97.4%` CTCF / `90.0%` strand** in `0.34 s`, `78×` faster than `Stripenn` `26.49 s`).
  - Depth-matched `GSE178982 chr1 5 kb`: `loris 0.1.0` **`1.42 s` / `153 MiB`** (`26 → 0`, **`100.0%` collapse**) vs `Stripenn` `104.94 s` / **`18.7 GiB`** (`158 → 12`, `92.4%` collapse) — **74× faster, 125× less RAM** (with a more conservative `5 kb` threshold).
- **$P(s)$ Scaling vs `cooltools expected-cis`:** agrees within `3–11%` across HFF `1 kb`/`10 kb`, `RAD21-UT`, `WAPL-UT`, and `WAPL-AID`, while cleanly flagging `RAD21-AID` as having no cohesin shoulder (`0 bp`, `shoulder = false`).
- **SV Quarantine on Rearranged Cancer Map (`ENCODE A673 10 kb`, 24 chroms):** flags `526` rearrangement blocks and quarantines **`477` spurious loops** (`17,919` vs `18,396`, whole genome in `35.7 s` / `588 MiB`), with zero recall loss on diploid HFF/RCMC.
- **Ablation & `2×2×2` Factorial Studies (`BLOGPOST.md`):** on `0.1.0`, biophysical `1D + OMP` (`48.21%` HFF F1, `71.2%` top-`3,419` P) beats `OMP + 2D` (`45.70%`, `69.3%`) on every dataset; ~60% of 1D TAD-barrier F1 gain (`+4.41 pp` LOO, `-2,224` GSE UT calls) stays orthogonal to the 2D Donut+LL pedestal, which adds `+6.8 pp` HFF precision (`+1.90 pp` F1) and `+0.020` `GSE` `pi_ext` AUROC (`0.7373 → 0.7576`); `loris 0.1.0` cuts `polymer3d_bench` WT FPs by `73%` (`11 → 3`, `F1 = 0.857`, `0` pure-null FPs, `100%` recall, `pi_ext` `1.00` vs `0.05`, perfect permanent & async bystander inversion).

---

## Historical `v0.0.1` Deep-Dive Benchmarks *(Prior to `v0.1.0` Mixed Model)*

> The sections below archive our detailed `v0.0.1` (pure 1D+PSF) validation across depth-matched RAD21/WAPL degrons, `±10 kb` 4DN strata, and `polymer3d_bench` gates prior to the `v0.1.0` upgrades summarized above.

All `GSE178982` comparisons below are **strictly depth-matched** via exact binomial pixel thinning (`RAD21-AID` thinned to `RAD21-UT` cis contact count at `p_keep = 0.330` at 2 kb / `0.337` at 5 kb; `WAPL-AID` thinned to `WAPL-UT` at `p_keep = 0.430` / `0.424`) with identical `--max-dist` across callers. All strata and unfavorable metrics are reported transparently.

### 1. Gate 4 & Gate 5c — Depth-Matched Acute RAD21-AID & WAPL-AID Micro-C (Hsieh et al. *Nat. Genet.* 2022 `GSE178982`, `chr1–chr19`)

**A. Depth-Matched Cohesin Loss & Persistent Loops (`RAD21-UT` vs depth-matched `RAD21-AID`):**
- **Wall time (`chr1–chr19`, `-t 8`):** `31.6 s` (`RAD21-UT` 2 kb), `28.1 s` (`RAD21-AID` 2 kb), `16.6 s` (`RAD21-UT` 5 kb), `16.0 s` (`RAD21-AID` 5 kb).
- **1D extrusion stripes (depth-matched):** collapse **`-88.6%`** at `2 kb` (`88 → 10`) and **`-97.3%`** at `5 kb` (`1,769 → 47`).
- **Cohesin-independent persistent loops (depth-matched, UT loops still called in `RAD21-AID`):**
  - `2 kb`: `rusty-loops` **`1,499 / 10,753` (`13.9%`)** vs `rusty-hiccups` `381 / 3,981` (`9.6%`) — **`3.9×` more persistent loops** at identical sequencing depth.
  - `5 kb`: `rusty-loops` **`1,385 / 7,496` (`18.5%`)** vs `rusty-hiccups` `403 / 7,612` (`5.3%`) — **`3.4×` more persistent loops** at identical sequencing depth.
- **WT-only $\pi_{\text{ext}}$ predicting cohesin loss (5-fold CV logistic regression, ALL distance strata):**

| Resolution & Distance Stratum | $n$ (lost / persisted) | AUROC ($\pi_{\text{ext}}$ alone) | Baseline CV (`dist + lrt`) | `+pi_ext` CV ($\Delta$AUROC) |
|---|---:|---:|---:|---:|
| **`2 kb` ALL** | `10,753` (`9,254` / `1,499`) | `0.713` | `0.718` | **`0.790` (`+0.071`)** |
| `2 kb` `< 100 kb` | `2,709` (`2,272` / `437`) | `0.738` | `0.749` | **`0.805` (`+0.056`)** |
| `2 kb` `100–500 kb` | `5,603` (`5,116` / `487`) | `0.673` | `0.714` | **`0.761` (`+0.047`)** |
| `2 kb` `500 kb–2 Mb` | `2,441` (`1,866` / `575`) | `0.655` | `0.793` | `0.800` (`+0.008`) |
| **`5 kb` ALL** | `7,496` (`6,111` / `1,385`) | `0.736` | `0.690` | **`0.803` (`+0.113`)** |
| `5 kb` `< 100 kb` | `2,644` (`2,114` / `530`) | `0.704` | `0.793` | `0.800` (`+0.007`) |
| `5 kb` `100–500 kb` | `3,515` (`3,158` / `357`) | `0.724` | `0.743` | **`0.811` (`+0.068`)** |
| `5 kb` `500 kb–2 Mb` | `1,048` (`679` / `369`) | `0.667` | `0.773` | **`0.804` (`+0.031`)** |
| `5 kb` `2–5 Mb` | `289` (`160` / `129`) | `0.470` | `0.847` | `0.845` (`-0.002`) |

**B. Depth-Matched WAPL-AID Shift & Global $P(s)$ Log-Derivative (`--scaling-out`, `chr1–chr19`):**
- **`RAD21-UT` & `WAPL-UT`:** detect canonical interphase extrusion shoulder on **`19/19` chromosomes** (`GENOME` `global_loop_scale_bp = 98.0 kb` at 2 kb / `95.0 kb` at 5 kb; prominence `0.514–0.650`; `GENOME z_1kb = 130.0` at 2 kb vs `123.5` at 5 kb — `5.0%` cross-resolution agreement).
- **`RAD21-AID` (depth-matched):** `GENOME` `extrusion_shoulder_detected = false` (`prominence = 0.000`) at both `2 kb` and `5 kb` (per-chromosome false detections: `2/19` at 2 kb, `4/19` at 5 kb).
- **`WAPL-AID` (depth-matched):** `global_loop_scale_bp` shifts upward on **`19/19` chromosomes** at both `2 kb` (`98.0 → 119.0 kb`, paired Wilcoxon **$p = 3.81 \times 10^{-6}$**) and `5 kb` (`95.0 → 127.5 kb`, **$p = 3.81 \times 10^{-6}$**); continuous golden-section anchored stripe $\lambda$ shifts upward at both `2 kb` (`350 → 500 kb`, $p = 5.90 \times 10^{-4}$) and `5 kb` (**median `332.5 → 396.6 kb`**, mean `332.9 → 402.8 kb`, `17/19` chroms up, **$p = 1.91 \times 10^{-5}$**); total loops increase `11,230 → 16,090` (`2 kb`) / `8,103 → 8,626` (`5 kb`).
- **Cross-resolution `abs_loop_prob` invariance (`RAD21-UT`, `n = 5,457` matched loops):** median ratio **`5 kb / 2 kb = 0.863×`** (`13.7%` drift; overall median `4.34%` at `2 kb` vs `5.04%` at `5 kb`, squarely in AbLE's published `4–7%` live-cell mESC range).

### 2. Orthogonal Multi-Platform Ground Truth — 4DN HFFc6 (`4DNFI32J1C6W`, `chr2 + chr17`, `HFF_MicroC.mcool`)
Evaluated against the 4D Nucleome flagship HFFc6 catalog (`18,656` loops on `chr2+chr17` across CTCF ChIA-PET, RNAPII ChIA-PET, H3K4me3 PLAC-Seq, Hi-C, and Micro-C; `±10 kb` tolerance at `1 kb`, `26.65 s` wall time at `-t 8`, bit-identical `-t 1` vs `-t 8` across `.bedpe`, `_bar.bed`, `_str.bed`, `_scaling.tsv`):

| HFFc6 `1 kb` Ground Truth (`chr2+chr17`) | `rusty-loops` ALL (`n=14,694`) | `rusty-hiccups` ALL (`n=2,981`) | Matched-K `rusty-loops` (`top 2,981`) | Matched-K `rusty-hiccups` (`top 2,981`) |
|---|---:|---:|---:|---:|
| **4DN Multi-Platform ($\ge 2$ assays, $N=8{,}200$)** | P=`54.3%` R=`69.2%` **F1=`0.608`** | P=`74.7%` R=`32.1%` F1=`0.449` | **P=`83.1%` R=`33.0%` F1=`0.473`** | P=`74.7%` R=`32.1%` F1=`0.449` |
| **Orthogonal CTCF ChIA-PET ($N=3{,}248$)** | P=`27.1%` **R=`74.4%`** F1=`0.398` | P=`44.8%` R=`49.8%` F1=`0.472` | **P=`53.9%` R=`54.2%` F1=`0.541`** | P=`44.8%` R=`49.8%` F1=`0.472` |
| **Any Orthogonal Antibody (ChIA-PET / PLAC, $N=13{,}158$)** | P=`48.2%` **R=`39.9%` F1=`0.436`** | P=`71.8%` R=`20.5%` F1=`0.319` | P=`71.0%` R=`18.5%` F1=`0.293` | **P=`71.8%` R=`20.5%` F1=`0.319`** |

- **LRT-controlled `hub_network` evaluation (`hub_size >= 3`, `n = 13,893 / 14,694`, 5-fold CV logistic regression):**
  - `CTCF ChIA-PET`: `CV(LRT) = 0.6859` → `CV(LRT + direct_fraction) = 0.6977` (**`+0.0119`**) → `CV(LRT + df + k) = 0.7029` (**`+0.0170`**); precision `26.0%` (`df < 0.25`) vs `36.2%` (`df > 0.75`).
  - `Any Orthogonal Antibody`: `CV(LRT) = 0.6431` → `CV(LRT + direct_fraction) = 0.6438` (`+0.0007`) → `CV(LRT + df + k) = 0.6521` (`+0.0090`); precision `45.3%` (`df < 0.25`) vs `58.3%` (`df > 0.75`).
- **AbLE `abs_loop_prob` across `10×` resolution (`1 kb` vs `10 kb`):** overall median `2.24%` (`1 kb`) vs `3.23%` (`10 kb`, `1.44×`); matched 10 kb bin ratio `2.478×` (`n = 4,014`, reflecting multiple `1 kb` hub peaks merging into a single `10 kb × 10 kb` pixel). By distance at `1 kb`: `4.12%` (`10–50 kb`), `3.00%` (`50–200 kb`), `1.53%` (`200 kb–1 Mb`), `0.56%` (`1–2 Mb`).
- **At `10 kb` (`chr2+chr17`, prior baseline):** `rusty-hiccups` clearly outperforms `rusty-loops` (`4DN Multi >= 2` `F1 = 0.512` vs `0.274`).
- **Blind ENCODE CTCF (`chr2`, `ENCSR163ULN` + JASPAR `MA0139.1`, prior baseline):** `1 kb` directional stripes achieve `92.0%` CTCF occupancy and **`94.6%` (`87/92`) strand concordance**; top-1000 loops `91.9%` both-CTCF, `87.8%` convergent (`0.6%` divergent).

### 3. Curated RCMC Microcompartments (Goel et al. 2023 `GSE207225`, `WT_BR1`, `chr5 + chr8`, `1 kb`)
- **`5.14 s` wall time (`370` calls vs `1,091` curated microcompartment loops):**
  - `±3 kb` (apples-to-apples tight tolerance): **`P = 57.0%, R = 26.4%, F1 = 0.361`** (`chr5` *Ppm1g*: `P = 51.4%, R = 39.0%, F1 = 0.443`; `chr8` *Klf1*: `P = 62.4%, R = 22.7%, F1 = 0.333`).
  - `±5 kb`: **`P = 62.2%, R = 34.0%, F1 = 0.440`** (note that ~30–40% of non-curated calls are RAD21-sensitive cohesin loops excluded from Goel's microcompartment-only list).
- **AbLE `abs_loop_prob`:** median **`0.59%`**, reflecting RCMC's extreme local sequencing depth detecting sub-1% transient E–P microcompartments.

### 4. Decorrelated 3D Off-Lattice Langevin Polymer (`examples/polymer3d_bench.rs`, `1,600` Independent Cells/Condition)
Includes Fudenberg-2016 steric extruder–extruder blocking, 18 extruders on 600 kb, tight `< >` divergent TAD boundaries (`220/224`, `390/394`, cross-boundary/intra-TAD contact ratio `0.267×`), and `500` Langevin sweeps per cell:
- **Pure-null control:** `1` loop across `m_eff = 29,326` (**`empirical FPR = 0.0000`**), `0` stripes.
- **1D barriers & stripes:** **`6/6` CTCF barriers detected** (`fwd = 3/3`, `rev = 3/3`, polarity `5/6`), `9` directional stripes localized across the 6 CTCF anchor windows (`0` in IAA; 3 adjacent-bin duplicates).
- **2D loops & attribution:** **`100%` recall** (`3/3` CTCF, `6/6` E–P incl. `5 kb` spacing), **`0/3` spikes called**, **`pi_ext`: CTCF `0.98` (`0.95–1.00`) vs E–P `0.13` (`0.00–0.44`)**, **IAA persistence: `0/3` CTCF vs `6/6` E–P**. WT total calls = `20` (`9` TP, `11` FP -> `P = 45.0%, F1 = 0.621`; `10/11` FPs sit along the intense 18-extruder stripes where finite-TAD pileups deviate from a 1D exponential stripe).
- **Gate 5a (Asynchronous Bystander Triangle `p_active = 0.35` & `35 kb` Direct Clique):**
  - Asynchronous bystander triangle `(290, 325) + (325, 360)` with zero `(290, 360)` attraction (all 3 pairs called as focal loops by `deconvolve_chrom` AND verified identically via direct hub solve): direct legs **`direct_fraction = 1.000 / 1.000`** (`k = 1.56 / 1.49`), pure bystander **`0.000` (`k = 0.000`)**.
  - Well-separated `35 kb` 3-way direct clique `(430, 465, 500)`: **`0.816 / 0.830 / 0.464`** (mean **`0.703`**, all `k > 0`).
  - Ultra-tight `5 kb`-spaced 4-anchor E–P clique `(110, 145, 150, 175)`: mean `direct_fraction = 0.346` (illustrating the equilibrium Gaussian model's expected colinearity when anchors sit `5 kb` apart).
- **Gate 5b (AbLE `5×` Depth Invariance & Calibration):** `5×` depth drop median ratio **`1.097`** (`< 10%` drift); `abs_loop_prob / p_true` stays uniform at `0.24–0.27×` across all five `25–65 kb` E–P loops and `0.50–0.70×` across `140–166 kb` CTCF loops (overall Pearson `r = 0.702`, `RMSE = 0.326` against raw unsubtracted `p_true`, which already includes `~0.45` free-polymer background at `5 kb` separation).

### 5. Whole-Genome 1 kb Scaling (ENCODE A673, 24 chroms, `1.68B` contacts, `--max-dist 2000000`, prior baseline)
- **`159.6 s`** wall time (`chr1` in `12.5 s`), **`1.43 GB` peak footprint** (`2.01 GB` max RSS; `--barriers-out`/`--stripes-out` now stream per chromosome without retaining `Model1D` in RAM).

## Known Limitations & Honest Caveats
- **Equilibrium Gaussian hub assumption (`hub_network`):** `direct_fraction` models hubs as an equilibrium Gaussian polymer network. While it cleanly separates asynchronous bystander triangles (`1.000 / 1.000 / 0.000`) and `35 kb`-spaced cliques (`0.703`) in 3D simulations and adds `+0.012–0.017` CV AUROC above `LRT` for CTCF ChIA-PET (`+0.013–0.014` on `AnyAb` at `±5 kb` in `v0.1.0`, `+0.001–0.009` at `±10 kb` in `v0.0.1`), anchors spaced `<= 5 kb` apart exhibit mechanical colinearity. `direct_fraction` and `direct_spring_k` are therefore strictly non-destructive annotations.
- **AbLE absolute scale (`--able-k`):** Fixed-radius `I_able / Z_1kb` achieves strong depth (`1.10×` across `5×`) and cross-resolution (`0.86×` across `5 kb / 2 kb`) stability, but the default scalar `--able-k 0.25` is an empirical Micro-C calibration (yielding `~2–5%` median on whole-genome Micro-C and `~0.25–0.70×` of raw single-cell contact fraction on the Langevin polymer) rather than an exact first-principles constant across all crosslinking protocols.
- **Micro-C `< 2 kb` fiber dip (`ps_scaling`):** In mammalian Micro-C, the short-scale nucleosome-fiber log-derivative minimum lies below `2 kb` (`g(2 kb) ≈ -2.04` still falling), so `dip_scale_bp` and `est_loop_density_per_mb` honestly report `0.0` on Micro-C maps; `est_loop_density_per_mb` activates only in the Hi-C regime (`dip_scale_bp >= 8 kb`). On `RAD21-AID`, `GENOME` `extrusion_shoulder_detected` is `false` (`prom = 0.000`), though `2–4 / 19` individual chromosomes can still exhibit weak compartment humps near `0.12`.
- **Long-range `> 2 Mb` $\pi_{\text{ext}}$ limit:** Beyond `2 Mb` (`5 kb 2–5 Mb` stratum), `pi_ext` has no predictive power (`AUROC = 0.470`) because >2 Mb contacts are dominated by Polycomb/compartment clustering rather than intra-TAD extrusion corners.
- **Coarse resolutions (`5–10 kb`):** Use `rusty-hiccups` at standard Hi-C resolutions (`5–10 kb`), where the polymer PSF collapses to 1 bin and 4-kernel HiCCUPS is faster and achieves higher `10 kb` F1 (`0.512` vs `0.274`). Use `rusty-loops` at ultra-high resolution (`500 bp – 2 kb` Micro-C / RCMC) for higher sensitivity, clustered `< 50 kb` E–P microcompartments, directional barriers/stripes/$\lambda$, 1-bin spike excision, and cohesin-dependence attribution ($\pi_{\text{ext}}$).
