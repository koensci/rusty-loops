# rusty-loops

Pure-Rust, CPU-only, bit-deterministic biophysical deconvolution engine for ultra-high-resolution chromatin **loops, directional extrusion stripes, barrier impedances, cohesin processivity ($\lambda$), and enhancer–promoter microcompartments** (200 bp – 10 kb Micro-C, RCMC, and deep Hi-C).

See [PROPOSAL.md](PROPOSAL.md) (v3.2 baseline) and [PROPOSAL_V4.md](PROPOSAL_V4.md) (v4.0 audit-approved biophysical extensions) for the mathematical specifications and validation gates.

## Quick Start

```bash
cargo build --release

# Deconvolve 1–2 kb Micro-C / RCMC into loops (with abs_loop_prob & direct_fraction),
# barriers, directional stripes, P(s) log-derivative scaling, and quarantined SV blocks
./target/release/rusty-loops sample.mcool::resolutions/1000 \
  -o loops.bedpe \
  --barriers-out barriers.bed \
  --stripes-out stripes.bed \
  --scaling-out scaling.tsv \
  --sv-out sv_blocks.bedpe \
  --max-dist 2000000 -t 8 -v

# Run unit tests & property tests (Prony adjoint, fBm hub inversion, P(s) scaling, Z_1kb)
cargo test --workspace

# Run the pure-Rust decorrelated 3D off-lattice Langevin bead-spring polymer benchmark
cargo run --release --example polymer3d_bench
```

## Architecture (`#![forbid(unsafe_code)]`, MIT)
- `crates/rusty-loops-core`:
  - `dd`: 106-bit compensated double-double arithmetic (`Dd`) for zero-cancellation Prony adjoints.
  - `matrix`: Compact `f32` upper-triangular banded CSR (`BandMatrix`), complete-diagonal integer-factor coarsening (`1 kb → 5 kb`), and whole-chromosome `200 kb` cis O/E compartment eigenvector (auto-disabled on `< 10 Mb` single-locus captures).
  - `io`: Pure-Rust streaming HDF5 `.mcool`/`.cool` reader (`hdf5-pure`) and `.pairs`/`.pairs.gz` reader with single-pass `200 kb` coarse cis accumulation.
  - `prony`: Householder-QR Prony distal normalizer (`P = 6` Taylor channels, `< 5e-5` rel. error) and exact two-pass `Dd` windowed barrier adjoint $\partial\mathcal{L}_{\text{distal}}/\partial\tau_{k+1/2}$ (`< 1e-11` vs. brute force).
  - `model1d`: `5 kb → fine` multigrid 1D field solver using sliced $O(N + W_{\max})$ deterministic slabs, `B_bg`-conditioned $P_0(s)$, post-Sinkhorn unconditioned $P_{\text{emp}}(s)$, TAD-immune adjacent-diagonal NB overdispersion $\phi(s)$, L1 proximal barriers $(\tau^{\leftarrow}, \tau^{\rightarrow})$ with `±5 kb` stripe-launch & flank-asymmetry polarity, symmetric intra-TAD continuous-shaft directional extrusion stripes $(\gamma^{\rightarrow}, \gamma^{\leftarrow})$ with finite-width Gaussian-capped transverse shoulder learning (`gamma_*_eff`) and corner-trimmed pure-exponential processivity $\lambda$, and damped NB-Sinkhorn visibility.
  - `psf` & `deconvolve`: Excluded-volume Rouse Brownian-bridge PSF, Butler lattice-corrected Lugannani–Rice NB-sum saddlepoint (with NB score weights & positive-tail guard), TAD-immune Genomic-Control PSF spatial-correlation calibration (`tau_spatial`), unconditional geometric resolution-invariant $M_{\text{eff}}$ with genome-wide BH-FDR, post-1D-barrier `50 kb` SV quarantine, lazy dirty-tracked parallel connected-component OMP with `±1`-bin snapping, summit-implied pre-LRT 1-bin spike excision, per-tether 8-octant + 4-axis symmetric ridge pedestal `alpha_loc`, true profile leave-one-out LRT, scale-free summit-disjoint mechanistic extrusion attribution ($\pi_{\text{ext}} \in [0, 1]$), and AbLE-calibrated absolute single-cell looping probability (`abs_loop_prob`, `--able-k`).
  - `hub_network`: Per-hub fractional Brownian motion (fBm) Gaussian polymer network inversion (PHi-C / HIPPS-DIMES / HLM bridge) via rank-1 shifted Cholesky, 2-stage relaxed-Lasso convex maximum-entropy direct springs $k_{uv} \ge 0$, and Sherman–Morrison leave-one-spring-out `direct_fraction` separating direct physical tethers from transitive polymer-mediated bystander triangles genome-wide.
  - `ps_scaling`: Analytical $P(s)$ log-derivative unanchored loop extrusion summary (Polovnikov et al. *PRX* 2023; Gassler et al. 2017) with denominator-weighted log-bins, Gaussian local-quadratic smoothing, two-sided interior hump detection (`--scaling-out`), analytic tail-bridged 1-kb cis normalizer `Z_1kb`, and streaming `Z_1kb`-normalized genome-wide pooling.
- `crates/rusty-loops-cli`: Thin `clap` CLI streaming one chromosome at a time with validated flags (`--scaling-out`, `--able-k`, `--capture-len-bp`, `--barriers-out`, `--stripes-out`, `--sv-out`) and flushed BED/BEDPE/TSV writers.

## Verified Benchmarks (Apple Silicon, `-t 8`)

### 1. Gate 4 — Whole-Genome Acute RAD21-AID & WAPL-AID Micro-C (Hsieh et al. *Nat. Genet.* 2022 `GSE178982`, `chr1–chr19`)

**A. Causal Cohesin-Dependence Attribution (`RAD21-UT → RAD21-AID`, WT-only $\pi_{\text{ext}}$, zero ChIP/degron input):**
- **Runtime:** `37 s` (`RAD21-UT`, `chr1–chr19`, `5 kb` + `2 kb`), `61 s` (`RAD21-AID`, `14 GB` `.mcool`, `5 kb` + `2 kb`).
- **1D extrusion stripes (`5 kb`):** collapse **`-69%`** (`1,821 → 571`) despite ~3× deeper sequencing in `RAD21-AID`.
- **Reproducible cohesin-independent loops (`2 kb`, WT → RAD21-AID persistent):** `rusty-loops` recovers **`1,909`** vs `543` for `rusty-hiccups` (**`3.5×` more**; **`622` vs `153` = `4.1×` more** under `100 kb`, while recovering `76.6%` of `rusty-hiccups`'s `RAD21-AID` calls).
- **Overall separation by WT-only $\pi_{\text{ext}}$ (`5 kb`, $N_{\text{WT}} = 5{,}948$):**
  - Predicted regulatory / cohesin-independent ($\pi_{\text{ext}} < 0.15$, $n = 2{,}237$): median `log2FC(AID/UT) = -0.62`, only **`36.9%`** lose $> 2\times$ contacts (**`63.1%` persist**).
  - Predicted structural / cohesin-extrusion ($\pi_{\text{ext}} \ge 0.50$, $n = 1{,}706$): median `log2FC(AID/UT) = -2.51` (`5.7×` collapse), **`90.9%`** lose $> 2\times$ contacts.

| Resolution & Distance Stratum | $n$ (lost) | AUROC ($\pi_{\text{ext}}$) | Baseline (`dist + lrt`) | `+pi_ext` ($\Delta$AUROC) | Partial Spearman $\rho$ (ctrl `dist`, `lrt`) | Median `log2FC` ($\pi_{\text{ext}} < 0.15$ vs $\ge 0.50$) |
|---|---:|---:|---:|---:|---:|---:|
| **`5 kb` ALL** | `5,948` (`4,170`) | **`0.838`** | `0.645` | **`0.844` (`+0.200`)** | **`-0.566`** ($p < 10^{-300}$) | **`-0.62` vs `-2.51`** |
| `5 kb` `25–75 kb` | `1,260` (`881`) | **`0.764`** | `0.761` | `0.791` (`+0.030`) | `-0.298` ($p = 2.9 \times 10^{-27}$) | `-1.08` vs `-1.91` |
| `5 kb` `75–200 kb` | `2,239` (`2,040`) | **`0.793`** | `0.628` | **`0.810` (`+0.183`)** | `-0.309` ($p = 7.0 \times 10^{-51}$) | `-1.60` vs `-2.51` |
| `5 kb` `200–500 kb` | `1,285` (`1,059`) | **`0.749`** | `0.757` | **`0.829` (`+0.072`)** | `-0.278` ($p = 3.1 \times 10^{-24}$) | `-1.05` vs `-2.72` |
| `5 kb` `500 kb–2 Mb` | `843` (`351`) | **`0.706`** | `0.783` | `0.811` (`+0.028`) | `-0.306` ($p = 8.7 \times 10^{-20}$) | `-0.54` vs `-1.88` |
| **`2 kb` ALL** | `7,055` (`5,210`) | **`0.804`** | `0.709` | **`0.840` (`+0.131`)** | **`-0.485`** ($p < 10^{-300}$) | **`-1.07` vs `-2.73`** |
| **`2 kb` `25–75 kb`** | `801` (`657`) | **`0.814`** | `0.680` | **`0.829` (`+0.148`)** | **`-0.459`** ($p = 5.1 \times 10^{-43}$) | **`-0.98` vs `-2.37`** |
| **`2 kb` `75–200 kb`** | `1,934` (`1,712`) | **`0.770`** | `0.677` | **`0.804` (`+0.126`)** | `-0.263` ($p = 5.2 \times 10^{-32}$) | `-2.35` vs `-2.89` |
| `2 kb` `200–500 kb` | `1,953` (`1,703`) | **`0.752`** | `0.771` | **`0.839` (`+0.068`)** | `-0.205` ($p = 5.8 \times 10^{-20}$) | `-2.53` vs `-2.81` |

**B. Acute WAPL-AID Cohesin Processivity Shift (`WAPL-UT → WAPL-AID`, `chr1–chr19`):**
- **`2 kb`:** fitted $\lambda_{\text{bp}}$ shifts **`329 → 492 kb` (`1.50×`, median `350 → 500 kb`, `12` chroms up / `6` tied / `1` down, Wilcoxon $p = 1.25 \times 10^{-3}$)**; stripes surge **`6.9×`** (`203 → 1,395`); `> 500 kb` loops surge **`5.5×`** (`1,930 → 10,629`, median span `228 → 470 kb`).
- **`5 kb`:** fitted $\lambda_{\text{bp}}$ shifts **`334 → 374 kb` (`6` up / `13` tied / `0` down, Wilcoxon $p = 0.0122$)**; stripes surge **`2.6×`** (`2,051 → 5,349`); `> 500 kb` loops surge **`3.7×`** (`1,156 → 4,284`, median span `150 → 255 kb`).

**C. Gate 5c — Whole-Genome Unanchored $P(s)$ Log-Derivative (`--scaling-out`, `chr1–chr19`):**
- **`RAD21-UT` & `WAPL-UT`:** detect canonical interphase extrusion shoulder on **`19/19` chromosomes**, with identical GENOME `unanchored_loop_size_bp = 98 kb` (`2 kb`) / `97 kb` (`5 kb`), prominence `0.473–0.477` (`5 kb`, `[10 kb..s_peak]` trough), and AbLE median `abs_loop_prob = 3.88%–4.27%` (`2 kb`, matching published live-imaging mESC `4–7%`).
- **`RAD21-AID` (cohesin depletion):** GENOME `extrusion_shoulder_detected = false`, prominence collapses **`-99.4%`** (`0.482 → 0.003` median across 19 chroms, GENOME `0.000`).
- **`WAPL-AID` (WAPL depletion):** `unanchored_loop_size_bp` shifts upward on **`19/19` chromosomes** at both `2 kb` (`98 → 119 kb`, Wilcoxon **$p = 1.91 \times 10^{-6}$**) and `5 kb` (`97 → 127 kb`, **$p = 1.91 \times 10^{-6}$**).

### 2. Orthogonal Multi-Platform Ground Truth — 4DN HFFc6 (`4DNFI32J1C6W`, `chr2 + chr17`, `HFF_MicroC.mcool`)
Evaluated against the 4D Nucleome flagship HFFc6 loop catalog (integrating **CTCF ChIA-PET, RNAPII ChIA-PET, H3K4me3 PLAC-Seq**, Hi-C, and Micro-C on hg38; `±10 kb` at `1 kb`, `±15 kb` at `10 kb`):

| HFFc6 Ground Truth (`chr2+chr17`) | `rusty-loops` ALL | `rusty-hiccups` ALL | Matched-K `rusty-loops` | Matched-K `rusty-hiccups` |
|---|---:|---:|---:|---:|
| **`1 kb` — 4DN Multi-Platform ($\ge 2$ assays, $N=8{,}154$)** | `n=8,485` P=`58.1%` R=`59.1%` **F1=`0.586`** | `n=2,981` P=`74.7%` R=`32.3%` F1=`0.451` | `top 2,981` **P=`80.8%` R=`34.1%` F1=`0.479`** | `top 2,981` P=`74.7%` R=`32.3%` F1=`0.451` |
| **`1 kb` — Orthogonal CTCF ChIA-PET ($N=3{,}129$)** | P=`28.0%` **R=`72.6%`** F1=`0.404` | P=`44.8%` R=`51.7%` F1=`0.480` | `top 2,981` **P=`50.1%` R=`56.3%` F1=`0.530`** | `top 2,981` P=`44.8%` R=`51.7%` F1=`0.480` |
| **`1 kb` — Any Orthogonal Antibody (ChIA-PET / PLAC, $N=12{,}527$)** | P=`50.1%` **R=`34.8%` F1=`0.411`** | P=`71.8%` R=`21.5%` F1=`0.331` | `top 2,981` P=`67.9%` R=`19.7%` F1=`0.305` | `top 2,981` **P=`71.8%` R=`21.5%` F1=`0.331`** |
| **`10 kb` — 4DN Multi-Platform ($\ge 2$ assays, $N=8{,}154$)** | `n=1,097` P=`81.2%` R=`16.5%` F1=`0.274` | `n=2,961` P=`82.7%` R=`37.1%` **F1=`0.512`** | `top 1,097` P=`81.2%` R=`16.5%` F1=`0.274` | `top 1,097` **P=`98.5%` R=`18.8%` F1=`0.315`** |

- **Blind ENCODE CTCF (`chr2`, `ENCSR163ULN` + JASPAR `MA0139.1`):**
  - `10 kb` (`V4_BIT_IDENTICAL=OK` across `-t 1` vs `-t 8` for both `.bedpe` and `_scaling.tsv`): `n = 759`, `87.6%` both-CTCF, **`92.1%` convergent (`0.0%` divergent)**.
  - `1 kb`: `n = 6,212` (`60.2%` both-CTCF; top-1000 **`91.9%` both-CTCF, `87.8%` convergent, `0.6%` divergent**); **`150` directional stripes** (`92.0%` CTCF, **`94.6%` (`87/92`) strand concordance**, $\lambda = 500\text{ kb}$); polarized barriers **`73.7%`** ($p = 1.6 \times 10^{-15}$).
- **v4.0 Biophysical Metrics on HFFc6 (`chr2 + chr17`):**
  - **Per-hub fBm `direct_fraction` (`1 kb`):** Direct hub tethers (`direct_frac >= 0.5`, $n = 2{,}721$) validate against strictly orthogonal antibody ground truth (CTCF/RNAPII ChIA-PET + H3K4me3 PLAC-Seq) at **`63.0%`** vs **`43.2%`** for bystander candidates (`direct_frac < 0.1`, $n = 3{,}735$) — a **`+19.8%`** orthogonal precision separation.
  - **AbLE `abs_loop_prob` (`1 kb`):** Top-1000 LRT loops median **`4.85%` (IQR `3.55%–6.71%`)**, matching AbLE's live-imaging range (`4–7%`); `Z_1kb` matches within `10%` across `1 kb` vs `10 kb`.
  - **$P(s)$ log-derivative:** GENOME `unanchored_loop_size_bp = 89.5 kb` (`1 kb`) vs `90.0 kb` (`10 kb`) — **`0.6%` cross-resolution agreement** (`chr2`: `108.5 kb` vs `110.0 kb`; `chr17`: `81.5 kb` vs `80.0 kb`).

### 3. Curated RCMC Microcompartments (Goel et al. 2023 `GSE207225`, `1,091` curated loops on `chr5`+`chr8`, ±3 kb)
- **Bio-replicate stability (`WT_BR1` vs `WT_BR2`, `1 kb`):** matched `rel_occupancy` Pearson **`r = 0.9684`**; `1 kb → 500 bp` retention **`73.0%`**.
- **Train (*Klf1* `chr8`) vs. Strict Holdout (*Ppm1g* `chr5`):**
  - `1 kb ALL`: `n = 228`, `P = 79.8%`, `R = 23.2%`, `F1 = 0.359` (`< 50 kb`: **`F1 = 0.416`** vs `rusty-hiccups` `0.280`); holdout `chr5` ALL `n = 113`, `P = 78.8%`, `R = 38.6%`, `F1 = 0.518` (top-84 `P = 86.9%`; `< 50 kb` **`F1 = 0.533`** vs `0.497`).
  - `500 bp ALL`: `n = 376`, `P = 73.7%`, `R = 32.9%`, `F1 = 0.455`; holdout `chr5` ALL `n = 147`, `P = 74.8%`, **`R = 46.2%`**, **`F1 = 0.571`** vs `rusty-hiccups` `F1 = 0.472` (`< 50 kb` `R = 72.5%`, `F1 = 0.659`).
  - Direct `DMSO/IAA` inspection of non-curated `1 kb` calls confirms ~30–40% are genuine RAD21-sensitive cohesin structural loops (`log2FC = -1.7 to -1.9`) excluded from Goel's microcompartment-only list.

### 4. Decorrelated 3D Off-Lattice Langevin Polymer (`examples/polymer3d_bench.rs`, `1,600` Independent Cells/Condition)
- **Pure-null control:** **`0` loops** across `m_eff = 29,326` cells (**`empirical FPR = 0.0000`**), `0` stripes.
- **WT (3 CTCF TADs + 6 sticky E–P pairs incl. `5 kb` spacing + 3 unphysical 1-bin spikes):** **`100%` recall** (`3/3` CTCF, `6/6` E–P), **`6/6` exact-bin stripes** (`0` in IAA), **`0/3` spikes called (`3/3` excised)**, `17` total calls (`9` TP, `8` FP, **`F1 = 0.692`**), **WT $\lambda = 250\text{ kb}$ → WAPL $\lambda = 750\text{ kb}$** (`3.00×` vs `2.80×` simulated truth), **`pi_ext`: CTCF `0.88` (`0.77–0.95`) vs E–P `0.15` (`0.00–0.30`)** (`AUROC = 1.000`).
- **Gate 5a (Pure-Bystander Triangle vs. Direct E–P Clique):** On `(290, 325) + (325, 360)` with zero direct `(290, 360)` force, direct legs obtain **`direct_fraction = 1.000`** (`k = 1.50 / 1.43`) while the pure bystander `(290, 360)` obtains **`direct_fraction = 0.000` (`k = 0.0000`)**; mean 4-anchor direct E–P clique `direct_fraction = 0.499`.
- **Gate 5b (AbLE Calibration & 5× Depth Invariance):** Pearson **`r = 0.9019`** between `abs_loop_prob` and exact single-cell 3D contact fraction $p_{\text{true}}$; `5×` depth drop (`p_capture = 0.35 → 0.07`) yields median ratio **`1.034`** (`3.4%` drift).

### 5. Whole-Genome 1 kb Scaling (ENCODE A673, 24 chroms, `1.68B` contacts, `--max-dist 2000000`)
- **`159.6 s`** wall time (`chr1` in `12.5 s`), **`1.43 GB` peak footprint** (`2.01 GB` max RSS).

## When to Use `rusty-loops` vs. `rusty-hiccups`
- **Use `rusty-loops`** at ultra-high resolution (`500 bp – 2 kb` Micro-C / RCMC) when you want higher sensitivity and matched-K F1 on multi-platform / CTCF / clustered `< 50 kb` E–P microcompartments, directional extrusion stripes & barriers, cohesin processivity ($\lambda$), physical 1-bin spike rejection, or cohesin-dependence attribution ($\pi_{\text{ext}}$).
- **Use `rusty-hiccups`** at standard Hi-C resolutions (`5–10 kb`) where the polymer PSF collapses to 1 bin and classic 4-kernel HiCCUPS is faster and achieves higher recall and top-K precision (`4DN_MULTI_>=2` `10 kb` `F1 = 0.512` vs `0.274`).
