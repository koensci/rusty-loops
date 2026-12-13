# Building `rusty-loops`: Mixing Polymer-Inspired Statistics and Local 2D Guards for High-Resolution Micro-C

*An experimental proof-of-concept (`v0.1.0`; CLI binary `rusty-loops`) asking a concrete question: when you replace pure image-processing loop callers with a structured Negative-Binomial model and sparse deconvolution, what actually improves on real data—and where do simpler 2D callers still win?*

---

## Why Try Something Beyond 2D Image Filters?

Standard chromatin loop callers—Juicer HiCCUPS [1], `cooltools dots` [2], Mustache [3], Chromosight—treat a Hi-C or Micro-C contact map as a **2D photograph of independent pixels**. That computer-vision abstraction works remarkably well for isolated CTCF loops at 5–10 kb resolution, and if you just want fast HiCCUPS parity, a pure-Rust implementation like [`rusty-hiccups`](https://github.com/koensci/rusty-hiccups) already runs 20–100× faster than `cooltools` in a fraction of the RAM.

At **500 bp – 2 kb Micro-C and RCMC resolution**, however, treating pixels as independent misses four structural features of chromatin contact maps:

1. **TAD boundaries and extrusion stripes masquerade as focal dots.** Local 2D donuts frequently call chains of peaks along cohesin extrusion stripes or TAD corners that are really 1D barriers or directional arms.
2. **Clustered enhancer–promoter (E–P) hubs blind local donuts.** When two regulatory tethers sit 5–10 kb apart, each peak's contact halo sits inside the other's donut background window, suppressing enrichment right where regulatory hubs are densest.
3. **Raw fold enrichment (`O/E`) drifts with resolution and depth.** Summit `O/E` nearly halves from 2 kb to 5 kb and inflates >1.6× when sequencing depth drops to 30%.
4. **Pairwise contacts conflate direct tethers with chain bystanders.** If anchor $A$ binds $B$ and $B$ binds $C$, polymer connectivity pulls $A$ and $C$ closer even with zero direct $A\!-\!C$ attraction.

Inverse-polymer methods (PHi-C [4], HIPPS-DIMES [5], HLM [6], AbLE [7], and Polovnikov $P(s)$ log-derivative inversion [8]) each address part of this gap, but full inverse-polymer solvers rarely scale to $2.5 \times 10^5$ bins per chromosome at 1 kb. **`rusty-loops` (`v0.1.0`)** is a single-pass, CPU-only, bit-deterministic Rust engine combining a **structured Negative-Binomial 1D null, polymer-shaped sparse OMP deconvolution, and local 2D guards**—running genome-wide at 500 bp – 10 kb in seconds.

**The honest headline up front:** under strict one-to-one matching against independent non-Micro-C ground truth, `rusty-loops` does **not** magically beat every caller at its default threshold (default-threshold F1 is a four-way tie because `rusty-loops` operates at a more liberal recall point). Where `rusty-loops` genuinely wins is **loop ranking** (**`+4.3` to `+6.4 pp`** matched-$K$ precision on independent non-Micro-C truth; **`+25` to `+33 pp`** matched-$K$ biological replicate reproducibility on unseen RCMC loci), **`1 kb` TAD barriers**, **directional stripes**, and **21–108× speed over Python tools**.

---

## How `rusty-loops` Works

![Joint 1D + 2D biophysical decomposition in rusty-loops](docs/figures/fig1_biophysical_decomposition.png)

Instead of scoring pixels independently against a square donut, `rusty-loops` fits raw cis counts $Y_{ij}$ inside a sparse banded CSR slab ($1 \le j - i \le d_{\max}$) with a Negative-Binomial generative model:

$$
Y_{ij} \sim \mathrm{NB}\!\left(\mu_{ij},\,\phi(j-i)\right), \qquad
\mu_{ij} = \underbrace{v_i v_j\, P_0(j-i)\, e^{-\sum_{k=i}^{j-1}(\tau_L[k] + \tau_R[k])}}_{\text{1D } P(s) \times \text{ directional TAD barriers}}
\;+\; \underbrace{v_i v_j\, S_{ij}(\gamma_+,\gamma_-,\lambda)}_{\text{1D directional extrusion stripes}}
\;+\; \underbrace{\sum_{(a,b)\in\mathcal{T}} f_{ab}\, v_i v_j\, P_0(s_{\mathrm{ref}})\,\psi_{ab}(i,j)}_{\text{2D focal tethers (Rouse-shaped PSF)}}.
$$

*(For readability, the display omits the whole-chromosome A/B compartment eigenvector factor, split 1D/3D insulation fraction $\eta$, and barrier-shear factor on $\psi_{ab}$ included in the full solver.)*

Five sparse stages run per chromosome (`#![forbid(unsafe_code)]`, bit-identical across `-t 1` and `-t 8`):

1. **$P(s)$ Scaling & Prony Multi-Exponential Normalizer:** Fits $P_0(s)$ plus a 12-rate Prony exponential expansion (coupled with a 6-term compartment Taylor expansion via Householder QR) so the distal 1D barrier normalizer and its exact 106-bit double-double adjoint gradients evaluate in `O(N)` per iteration alongside an exact near-diagonal NB zone (`<= 200` bins). Simultaneously estimates the Polovnikov $P(s)$ log-derivative extrusion peak (`global_loop_scale_bp`) [8].
2. **1D Directional Barriers, Stripes, and Insulation:** Solves for bin visibilities $v_i$, sparse L1 directional barriers $(\tau_L, \tau_R)$, directional 3'/5' extrusion stripes $(\gamma_+, \gamma_-)$ screened by transverse ridge contrast against parallel flanking rows `±[4..12 kb]`, continuous extrusion processivity $\lambda$, and adjacent-diagonal NB overdispersion $\phi(d)$. Canonical TAD boundaries (`--barriers-out`) are reported by a decoupled sliding-diamond insulation scan normalized by the 1D polymer/compartment rate (using Li thresholding and inheriting polarity from the 1D barrier fit).
3. **Rearrangement Quarantine (`--sv-out`):** Scans coarse 50 kb blocks for macroscopic translocation/inversion step geometries before loop calling so cancer structural variants do not pollute reference cis loops (quarantining `477` rearrangement-corner calls on ENCODE A673 `10 kb`, with zero recall loss on diploid maps).
4. **Parallel Rouse-Shaped PSF OMP + Post-OMP 2D Local Guard:** Candidate seeds are partitioned into connected overlap components and deconvolved via active-set NB Orthogonal Matching Pursuit (OMP) using a Rouse Brownian-bridge kernel $\psi_{ab}$ (default width $l_p = 1500\text{ bp}$), $\pm 1$-bin snapping, and a deviance-split 1-bin spike filter using exact NB zero probability $(1+\phi\mu)^{-1/\phi}$. After OMP subtracts neighboring peak halos, each tether is guarded by a **post-OMP 2D local pedestal** (7-of-8 trimmed neighbor-subtracted Donut + interior Lower-Left quadrant), scored by a converged leave-one-tether-out profile LRT deflated by a distance-stratified genomic-control factor $\tau(s)$, and adjusted via Šidák and Benjamini–Hochberg FDR using a fixed 2 kb physical grid $M_{\mathrm{eff}}$ (decoupled from $l_p$; across multiple chromosomes, streaming applies per-chromosome BH followed by a conservative pooled BH intersection).
5. **Non-Destructive Secondary Annotations:**
   - **Extrusion-context score (`extrusion_fraction`, $\pi_{\mathrm{ext}} \in [0, 1]$):** A heuristic logistic combining convergent 1D barriers, tether-subtracted anchor insulation valleys, directional stripes, TAD-corner insulation step, and near-field/arm asymmetry via fixed-prior ridge shrinkage.
   - **Fixed-radius loop excess (`abs_loop_prob`):** Integrates post-deconvolution excess within a 5 kb disk scaled by `--able-k 0.25` (an empirical Micro-C calibration inspired by AbLE [7], not a first-principles constant across assays).
   - **Effective-equilibrium Gaussian hub network (`direct_fraction`, `direct_spring_k`):** For multi-anchor hubs (`hub_size >= 3`), fits a fractional Brownian motion (fBm) maximum-entropy spring network $L = L_0(\mathrm{fBm}) + \sum k_{uv}(e_u - e_v)(e_u - e_v)^\top$ (same equilibrium approximation as PHi-C / HIPPS-DIMES / HLM [4–6]) to flag likely direct tethers vs. polymer bystanders.

![Core biophysical mechanisms inside rusty-loops: Rouse-bridge PSF OMP and per-hub fBm network inversion](docs/figures/fig2_psf_omp_and_hub_schematic.png)

---

## Lesson 1 (`0.0.1` Ablations): Why Pure 1D Physics Wasn't Enough

We first built a pure 1D+PSF baseline (`rusty-loops 0.0.1`) and ran a 9-variant leave-one-out ablation across 4DN HFFc6 `1 kb` [9], mESC RCMC `1 kb`/`500 bp` [10], depth-matched `GSE178982` `2 kb` (`RAD21-UT` vs `RAD21-AID`) [11], and ENCODE A673 `10 kb`.

![Biophysical ablation study across HFFc6, RCMC, GSE178982, and AbLE calibration](docs/figures/fig3_ablation_study.png)

Four findings drove the `v0.1.0` redesign:

1. **1D TAD barriers and multi-tether OMP do the heavy lifting.** Removing 1D barriers dropped HFF `1 kb` F1 by `-5.7 pp` and inflated `RAD21-UT` calls by **`+44%`** (`10,717 → 15,470`) while `RAD21-AID` barely moved (`1,845 → 1,944`). Disabling iterative OMP (`--max-component-tethers 1`) collapsed RCMC F1 **4×** (`36.1% → 9.2%` at `1 kb`, `43.8% → 12.3%` at `500 bp`).
2. **Naive 1D stripes absorbed dense RCMC E–P rows.** On RCMC `1 kb`, `0.0.1` called `202` bogus capture stripes; turning stripes off jumped RCMC F1 by `+5.2 pp`. Adding transverse ridge contrast and focal-dot halo dilation in `0.1.0` cut bogus RCMC stripes from `202 → 12`.
3. **$l_p$ behaves as a tunable kernel width.** Narrowing `--lp-bp` to `500 bp` raised HFF `1 kb` F1 (`+2.3 pp`) by tightening halos, but hurt RCMC `500 bp` (`-1.5 pp`). Default `1500 bp` compromises across `500 bp – 2 kb`.
4. **Fixed-radius excess beats raw summit `O/E` for stability.** On `GSE178982 RAD21-UT`, raw summit `O/E` drifted `0.57×` from `2 kb → 5 kb` ($\rho = 0.76$) and `1.62×` under `30%` depth thinning ($\rho = 0.78$), whereas `abs_loop_prob` stayed at `0.83×` ($\rho = 0.83$) and `1.22×` ($\rho = 0.86$).

In **`rusty-loops 0.1.0`**, we kept the biophysical core and added targeted local-2D guards: the **post-OMP 2D Donut+LL pedestal**, **transverse-ridge stripe filtering**, **polymer-normalized sliding-diamond TAD barriers**, **distance-stratified $\tau(s)$ calibration**, and **tether-subtracted anchor insulation inside $\pi_{\mathrm{ext}}$**. *(We also tested fixed-box 3-scale PSF selection `--multiscale-psf`; it shifted F1 by `-0.15` to `-0.70 pp`, so it remains opt-in.)*

---

## Benchmarks: Strict 1:1 Matching, Independent Truth, and Held-Out Generalization

All benchmarks ran on Apple Silicon (`8` threads) against unmodified **`cooltools` 0.7.1** [2], **`Mustache` 1.3.3** [3], **`Stripenn` 1.1.65.22** [12], and **`rusty-hiccups` `v0.0.2`**.

> **Important methodological notes:**
> 1. **Strict one-to-one matching:** Standard many-to-one BEDPE matching lets dense loop clusters claim the same truth call multiple times (inflating `rusty-loops` by `+3.8 pp` F1 vs `<= 0.7 pp` precision for NMS callers). Every loop F1/precision below uses **strict 1:1 maximum-cardinality bipartite matching**.
> 2. **Removing same-data Micro-C circularity:** `88.4%` of 4DN's `Multi>=2` HFFc6 truth (`4DNFI32J1C6W`) includes Micro-C calls from the *same* HFFc6 map. We therefore report **independent orthogonal truth (`Ortho>=2`: $\ge 2$ non-Micro-C assays, $N = 4{,}707$)** alongside `Multi>=2` ($N = 8{,}154$).
> 3. **Development vs. held-out data:** HFF `chr2+chr17`, RCMC `chr5+chr8`, and `GSE178982` were inspected during development (so they are development-set benchmarks). Section 4 evaluates **three completely unseen RCMC loci** (`chr3` *Sox2*, `chr6` *Nanog*, `chr18` *Fbn2*) with frozen parameters.

![Standard-tool strict 1:1 orthogonal PR curves, runtime scaling, and held-out RCMC generalization](docs/figures/fig4_std_tools_and_v010.png)

### 1. Whole-Chromosome Micro-C: 4DN HFFc6 `1 kb` (`chr2 + chr17`, strict 1:1 `±5 kb`)

| Caller | Wall Time | Peak RSS | Loops | **`Ortho>=2` Top-`3,419` P** *(non-Micro-C)* | `Ortho>=2` All F1 (P / R) | `Multi>=2` All F1 (P / R) | `Multi>=2` Top-`3,419` P |
|---|---:|---:|---:|---:|---|---|---:|
| **`rusty-loops 0.1.0`** | **17.1 s** | **1.16 GiB** | 9,684 | **51.7%** | 37.4% (27.8 / **57.2**) | **46.3%** (42.7 / **50.7**) | **69.6%** |
| `rusty-loops 0.0.1` | 24.8 s | 1.21 GiB | 14,681 | 51.0% | 30.4% (20.1 / 62.6) | 42.1% (32.7 / 58.9) | 68.9% |
| `rusty-hiccups` (`p=5, w=10`) | **3.14 s** | 1.56 GiB | 3,490 | 46.7% | 39.1% (**46.0** / 34.1) | 39.7% (**66.2** / 28.3) | 67.0% |
| `cooltools` API (`p=5, w=10`)* | 363.3 s | 3.53 GiB | 3,419 | 45.3% | 38.1% (45.3 / 32.9) | 38.4% (65.0 / 27.3) | 65.0% |
| `Mustache 1.3.3` (`pt < 0.05`) | 1,838.8 s | 6.98 GiB | 3,665 | 47.4% | **39.4%** (45.0 / 35.0) | 37.5% (60.4 / 27.1) | 62.9% |

*\*`cooltools dots` CLI rejects `< 4 kb`; timings use `cooltools.dots()` API. Diagonal-shifted chance precision is `1.0–1.5%` for all callers.*

**Takeaway:** On completely Micro-C-independent `Ortho>=2` truth, default-threshold F1 is essentially a tie (`37.4–39.4%`) because `rusty-loops` calls `2.8×` more loops (`+20 pp` higher recall, lower raw precision). **At matched call count (`K = 3,419`), `rusty-loops 0.1.0` clearly leads every caller (`51.7%` vs `45.3–47.4%`, `+4.3` to `+6.4 pp`)** while running **21× faster than `cooltools`** and **108× faster than `Mustache`** in **6× less RAM**. Controlling for `LRT` on `hub_size >= 3` loops, `direct_fraction` adds a modest **`+0.013`** 5-fold CV AUROC (`0.694 → 0.708`) for predicting antibody-supported loops.

### 2. Targeted RCMC (`WT_BR1`, `chr5 + chr8`, strict 1:1 `±5 kb`) — Where 2D Callers Lead

| Resolution | `rusty-loops 0.1.0` (time / F1) | `cooltools` API (time / F1) | `rusty-hiccups` (time / F1) | `Mustache 1.3.3` (time / F1) |
|---|---|---|---|---|
| **1 kb** | `5.15 s` / **33.9%** (`P=64.2, R=23.0`) | `295.5 s` / 33.7% (`P=94.5, R=20.5`) | **`0.25 s`** / 38.6% (`P=95.0, R=24.2`) | `497.1 s` / **48.9%** (`P=75.6, R=36.1`) |
| **500 bp** | `9.86 s` / 41.0% (`P=62.9, R=30.5`) | `859.4 s` / 44.1% (`P=94.0, R=28.8`) | **`0.67 s`** / **47.2%** (`P=93.0, R=31.6`) | — / 19.9% (`P=63.2, R=11.8`) |

On Goel et al.'s manually HiGlass-curated E–P microcompartment catalog [10], `rusty-loops 0.1.0` matches `cooltools` at `1 kb` in **57× less time**, but **`Mustache 1.3.3` (`1 kb`) and `rusty-hiccups` (`500 bp`, `0.67 s`) achieve clearly higher strict 1:1 F1**. Two reasons explain the gap: (i) Goel et al. intentionally excluded cohesin-dependent loops (in `DMSO_BR1` vs `IAA_BR1` + `WT_BR2`, `42.3%` of `rusty-loops`'s non-catalog calls replicate in `WT_BR2`, roughly half vanishing in `IAA`), and (ii) variable-width `3–10 kb` microcompartment squares reward multi-scale 2D contrast (`Mustache`'s DoG pyramid at `1 kb`, though it collapses at `500 bp`).

### 3. Barriers, Stripes, $P(s)$ Scaling, and `GSE178982` Cohesin Degron

- **TAD Barriers (`HFF chr2`, blind ENCODE CTCF; random background = `15.7%` at `±5 kb`, `27.2%` at `±10 kb`):**
  - `1 kb`: `rusty-loops 0.1.0` (`12.28 s`, `1.02 GiB`, `n = 2,545`) hits **`56.8%` CTCF** (`3.6×` random) vs `cooltools insulation` (`99.27 s`, `2.99 GiB`, `n = 4,190`) at `38.1%` all / **`43.7%` matched top-`2,545`** (`+13.1 pp`, **8.1× faster**).
  - `10 kb`: `rusty-loops 0.1.0` (`1.21 s`, `152 MiB`, `n = 658`) matches `cooltools` identically at matched top-`658` (**`82.7%` vs `82.7%`**, `3.0×` random; `82.7%` vs `81.9%` all) in **1.9× less time and 8.0× less RAM**.
- **Directional 1D Stripes (`HFF chr2 10 kb`, random CTCF = `27.2%`; `chr2 1 kb`, random = `15.7%`):**
  - `chr2 10 kb`: `rusty-loops 0.1.0` (`1.21 s`, `152 MiB`, `n = 319`) achieves **`95.6%` CTCF** (`3.5×` random) and `96.4%` (`27/28`) JASPAR strand concordance vs `Stripenn 1.1.65.22` (`51.48 s`, `9.56 GiB`, `n = 210`) at `77.6%` CTCF and `86.7%` (`13/15`) strand—**43× faster, 64× less RAM, `+18 pp` CTCF**, with comparable strand fidelity (Fisher $p = 0.28$, not significant). On `chr2 1 kb`, `rusty-loops` hits `92.4%` CTCF (`100%`, `32/32` strand). On depth-matched `GSE178982 chr1 5 kb`, `rusty-loops` (`1.42 s`, `153 MiB`) collapses `26 → 0` (`100%`) vs `Stripenn` (`104.94 s`, `18.7 GiB`, `158 → 12`, `92.4%`), noting `rusty-loops`'s `5 kb` threshold is substantially more conservative.
- **$P(s)$ Scaling (`--scaling-out`):** Agrees within `3–11%` of `cooltools expected-cis` across HFF `1 kb`/`10 kb`, `RAD21-UT`, `WAPL-UT`, and `WAPL-AID`, while cleanly flagging `RAD21-AID` as having no cohesin shoulder (`0 bp`, `shoulder = false`).
- **Cohesin-Loss Prediction on Depth-Matched `GSE178982 2 kb` (`chr1–19`, `n = 7,524`, `1,225` persistent in `RAD21-AID`):** Controlling for loop distance and statistical strength in 5-fold CV logistic regression, adding `extrusion_fraction` ($\pi_{\mathrm{ext}}$) lifts CV AUROC from **`0.711 → 0.786` (`+0.075`)** overall—and improves every distance stratum (`<100 kb`: `0.738 → 0.783`, `100–500 kb`: `0.695 → 0.770`, `500 kb–2 Mb`: `0.772 → 0.783`; raw AUROC `0.758`).
- **Null Calibration & Sanity Checks:** Across 5 simulated zero-loop NB null regimes at `1 kb` and `5 kb` (independent, `3×3` and `5×5` spatially correlated latent fields, plus an unmodeled `1.4×` 2D sub-TAD patch), `rusty-loops 0.1.0` emits **`0` false positives across `40,817` tested `M_eff` cells** (`FPR = 0.0000`). On our small synthetic 3D Langevin polymer sanity check (`examples/polymer3d_bench.rs`, 9 planted loops + 1 designed bystander triangle), it hits `0` pure-null FPs, `9/9` recall with `3` FPs, `0/3` spikes, and cleanly separates the bystander triangle (`1.00 / 1.00 / 0.00`).

### 4. Held-Out Unseen Loci: RCMC *Sox2* (`chr3`), *Nanog* (`chr6`), and *Fbn2* (`chr18`)

To test generalization without any parameter tuning, we ran frozen `rusty-loops 0.1.0` and `rusty-hiccups` on the **three RCMC capture chromosomes never touched during development** across `WT_BR1`, `WT_BR2`, `DMSO_BR1`, and `IAA_BR1`:

- **Biological replicate reproducibility (`WT_BR1` → `WT_BR2`, strict 1:1 `±5 kb`):**
  - At **`1 kb`**, `rusty-loops` calls `295` loops vs `48` for `rusty-hiccups` (overall 1:1 P `51.5%` vs `66.7%`). At **matched top-`48`**, `rusty-loops` hits **`91.7%` (`44/48`)** vs `rusty-hiccups` **`66.7%` (`32/48`, `+25.0 pp`)**.
  - At **`500 bp`**, `rusty-loops` calls `346` loops vs `55` (overall P `60.7%` vs `58.2%`). At **matched top-`55`**, `rusty-loops` hits **`90.9%` (`50/55`)** vs `rusty-hiccups` **`58.2%` (`32/55`, `+32.7 pp`)**.
- **Cohesin-independent persistence (`DMSO_BR1` → `IAA_BR1`):** `rusty-loops` recovers **`150` (`1 kb`) and `189` (`500 bp`) persistent loops** (`49–52%` persistence) vs `36` and `35` for `rusty-hiccups` (~5× more persistent E–P loops).
- **Important held-out limitation discovered:** On these `< 2 Mb` capture-only windows, raw $\pi_{\mathrm{ext}}$ AUROC for predicting `DMSO → IAA` loss drops to **`0.48`** (only `+0.009–0.013` above `dist + lrt` CV: `0.755 → 0.764` at `1 kb`, `0.681 → 0.694` at `500 bp`), and *Fbn2* `abs_loop_prob` reads `1.12%` at `500 bp` (`0.40%` at `1 kb`, below Gabriele et al.'s `~3–6%` live-cell estimate [13]). Both degradations have a clear physical cause: $\pi_{\mathrm{ext}}$ relies on whole-chromosome TAD boundaries and `±150 kb` flanking arms that truncate at capture boundaries, and local capture depth inflates $Z_{1\text{kb}}$ relative to a whole-chromosome baseline.

---

## Biophysical vs. Image-Processing Contributions (`2×2×2` Factorial Ablation)

To separate what the polymer-inspired 1D/OMP components contribute versus the local 2D pedestal in `rusty-loops 0.1.0`, we ran a full `2×2×2` factorial crossing **`1D` (Model1D barriers + stripes)**, **`OMP` (multi-tether Rouse PSF)**, and **`2D` (post-OMP Donut+LL pedestal)** (full 10-row table in [README.md](README.md)):

![Biophysical vs. Image-Processing 2x2x2 Factorial Ablation](docs/figures/fig5_bio_vs_img_ablation.png)

| Configuration (`OMP = ON`) | HFF `1 kb` `Multi>=2` F1 (P / R) | HFF Top-`3,419` P | RCMC `1 kb` `±5 kb` F1 (P) | RCMC `500 bp` `±5 kb` F1 (P) | `GSE 2 kb` UT / AID |
|---|---:|---:|---:|---:|---:|
| `P(s) + OMP` *(neither 1D nor 2D)* | `40.7%` (`29.2` / `67.1`) | `68.3%` | `47.0%` (`61.6`) | `50.5%` (`61.0`) | `13,818` / `1,910` |
| **`OMP + 2D Img`** *(no 1D null)* | `45.7%` (`36.7` / `60.4`) | `69.3%` | `46.9%` (`65.5`) | `49.9%` (`62.9`) | `9,748` / `1,626` |
| **`1D + OMP`** *(pure bio, no 2D)* | `48.2%` (`40.2` / `60.1`) | `71.2%` | **`48.6%`** (`63.0`) | **`51.8%`** (`64.5`) | `9,998` / `1,823` |
| **Full `rusty-loops 0.1.0`** *(mixed)* | **`50.1%`** (**`47.1`** / `53.6`) | **`71.3%`** | `48.1%` (**`66.5`**) | `51.7%` (**`68.0`**) | **`7,524`** / **`1,572`** |

*(Many-to-one development F1 shown here for direct comparison with the `0.0.1` ablation panel; in Figure 5 Panel C, `Pure Biophysical` shows `0.1.0 (1D+OMP, no 2D)` for loops and `Model1D` L1 $\tau/\gamma_\pm$ for barriers and stripes.)*

1. **Sparse OMP + 1D barriers drive ranking and recall:** OMP is the largest contributor (`+20.8 pp` HFF F1, `+39–41 pp` RCMC) and unlocks the 2D pedestal (`+6.5 pp` `OMP × 2D` synergy: without OMP, adding 2D *hurts* F1 `33.9% → 29.3%`). Head-to-head on top of `P(s)+OMP`, the 1D null (`48.2%`, `71.2%` top-`3,419` P) beats the 2D pedestal (`45.7%`, `69.3%`) on every dataset—and ~60% of the 1D gain (`+4.4 pp` LOO, `-2,224` `GSE` UT calls) stays orthogonal even when 2D is active. *(Nearly all loop-F1 gain comes from 1D TAD barriers; 1D stripes are loop-neutral on HFF and slightly conservative on RCMC, earning their keep as `--stripes-out`.)*
2. **The 2D pedestal provides local precision cleanup:** On top of `1D + OMP`, adding 2D boosts HFF precision `+6.8 pp` (`+1.9 pp` F1) and RCMC precision `+3.5 pp`, without moving top-`3,419` ranking (`71.2% → 71.3%`).
3. **Barriers and stripes show the same synergy (Panel C):** Combining 2D sliding-diamond insulation with biophysical polymer-rate normalization lifts `1 kb` CTCF precision from `38.1%` (`cooltools`) and `38.4%` (1D $\tau$) to **`56.8%`**; combining 1D L1 stripes with 2D halo dilation and transverse ridge contrast lifts `10 kb` CTCF precision from `67.4%` (1D $\gamma_\pm$) and `77.6%` (`Stripenn`) to **`95.6%`**.

---

## Beyond Bins: Base-Pair Super-Resolution, MNase Footprints, and Blacklist-Free QC (`rusty-loops refine`)

Even a 1 kb contact matrix discards two pieces of information present in every Micro-C `.pairs` file: **exact base-pair MNase cleavage coordinates** and **read-pair strand orientation (`++`, `+-`, `-+`, `--`)**. Once any loop caller—`rusty-loops`, `rusty-hiccups`, `cooltools`, or `Mustache`—emits a BEDPE of `1–10 kb` loop calls, `rusty-loops refine` streams the raw `.pairs` / `.pairs.gz` / `.pairs.bgz` file once in **`O(n_anchors)` RAM** (zero dense chromosome arrays, zero per-line heap allocations, flat `1 kb` CSR lookup) to extract three base-pair features:

![Base-pair Micro-C anchor super-resolution, strand-resolved MNase CTCF footprinting, and blacklist-free artifact QC](docs/figures/fig6_refine_footprint.png)

1. **Base-pair anchor super-resolution (`summit1_bp`, `summit2_bp`):** For each loop anchor, `refine` combines the `10 bp` 1D distal (`|pos2 - pos1| >= 10 kb`) endpoint track with the loop's own 2D read KDE (`σ = 150 bp`)—weighting short-range `< 10 kb` loops by their 2D KDE so stray distal background reads never steal the summit. On ENCODE A673 Micro-C (`ENCFF446XQA.pairs.gz`, `12.18M` real cis pairs across `chr1:10–30 Mb` + `chr1:121.5–125.5 Mb`), single-motif `5 kb` CTCF anchor error drops from **`1,094 bp` (bin midpoint) → `21 bp` median** (**52× finer**, **`76.3%` within `±50 bp`**, **`84.2%` within `±100 bp`**, **`86.3%` within `±200 bp`**; `n = 190`, zero ChIP or sequence). On strictly CTCF-free `H3K27ac+` enhancers (`n = 34`), error drops `933 bp → 318 bp` (`≤ 500 bp`: `29.4% → 82.4%`). Passing `--replace-coords` optionally rewrites `start1..end2` to `[summit ± half_width]` (default `±100 bp`).
2. **ChIP-free strand-resolved MNase footprinting (`footprint_sharp`, `footprint_peak_ratio`, `footprint_div_z`, `footprint_fwhm_bp`):** Because MNase digests DNA right up to the edges of bound protein complexes, distal Micro-C endpoints around CTCF form a sharp symmetric doublet: a **`−40 bp` (`−`-strand) wall** and a **`+40 bp` (`+`-strand) wall** flanking the protected `0 bp` zinc-finger dip, bounded by phased `±240 bp` nucleosomes (Panel A). Scoring wall-to-flank contrast and `−40 / +40 bp` strand divergence separates CTCF from non-CTCF `5 kb` loop anchors *de novo* (`n = 297`, `212` CTCF+) at **`footprint_sharp` AUROC = `0.861`**, **`footprint_peak_ratio` = `0.846`**, and **`footprint_div_z` = `0.786`** without ChIP-seq or motif scanning.
3. **Blacklist-free 4-strand & sub-bin dispersion QC (`strand_chi2_p`, `same_strand_frac`, `min_iqr_bp`, `pileup_50bp_frac`, `qc_flag`):** True long-range cross-linked chromatin loops exhibit uniform `[++, +-, -+, --]` strand counts (exact $\chi^2_3$ test) and reads distributed across nucleosomes, whereas centromeric repeat mismapping and structural-variant junctions pile up into tight `50 bp` spikes with skewed strand ratios. Across `1,218` `1 kb` loops (`218` euchromatin vs. `1,000` unblacklisted centromeric hotspot calls), **`95.0%` (`207/218`)** of euchromatic loops `PASS`, while `pileup_50bp_frac` (**AUROC `0.775`**) and `|same_strand_frac − 0.5|` (**AUROC `0.739`**; **`0.826`** combined) flag repeat artifacts with zero external blacklist—running in **`0.60 s` / `8.8 MB` RSS** (`5 kb`) and **`0.62 s` / `15.1 MB` RSS** (`1 kb`, `~19–20M pairs/s`).

*(Scope caveat: unlike the multi-dataset loop benchmarks above, `rusty-loops refine` has so far been validated on these two ENCODE A673 `chr1` slices (`12.18M` cis pairs) plus synthetic unit tests; multi-cell-line genome-wide benchmarking and non-MNase Hi-C characterization remain future work.)*

---

## Honest Limitations & Practical Takeaway

- **Use `rusty-hiccups`** if you want a fast, conservative 4-kernel HiCCUPS caller at `500 bp – 10 kb` or highest raw precision on targeted RCMC microcompartments.
- **Use `rusty-loops 0.1.0`** if you want top-ranked `1 kb` Micro-C loops (`51.7%` matched-$K$ precision on independent non-Micro-C truth; `91%` matched-$K$ reproducibility on unseen RCMC loci), strong `1 kb`/`10 kb` TAD barriers, fast directional stripes, $P(s)$ loop-scale tracking, and whole-chromosome cohesin-dependence scores in one deterministic CPU pass.
- **Pipe either caller's BEDPE into `rusty-loops refine`** whenever you have Micro-C `.pairs.gz` files and want base-pair anchor coordinates, ChIP-free CTCF footprint scores, or blacklist-free repeat/mismapping QC.
- **Open gaps for a future `v0.2`:** multi-resolution `1+2+5+10 kb` pooling to recover long-range `>250 kb` loops, variable-radius PSFs for broad `3–10 kb` RCMC squares, capture-aware normalization for `< 2 Mb` $\pi_{\mathrm{ext}}$ / `abs_loop_prob`, genome-wide multi-assay validation of `refine`, and breakpoint-stitching neo-loop callers (`EagleC` / `NeoLoopFinder`) for cancer rearrangements.

```bash
cargo build --release
./target/release/rusty-loops sample.mcool::resolutions/1000 \
  -o loops.bedpe --barriers-out barriers.bed --stripes-out stripes.bed \
  --scaling-out scaling.tsv --sv-out sv_blocks.bedpe --max-dist 2000000 -t 8

# Super-resolve any caller's BEDPE to base-pair summits + MNase footprints + QC
./target/release/rusty-loops refine loops.bedpe contacts.pairs.gz \
  -o loops.refined.bedpe -t 8 -v
```

---

## References

1. Rao, S. S. P. *et al.* A 3D map of the human genome at kilobase resolution reveals principles of chromatin looping. *Cell* **159**, 1665–1680 (2014).
2. Open2C *et al.* Cooltools: enabling high-resolution Hi-C analysis in Python. *PLOS Comput. Biol.* **20**, e1012067 (2024).
3. Roayaei Ardakany, A. *et al.* Mustache: multi-scale detection of chromatin loops from Hi-C and Micro-C maps using scale-space representation. *Genome Biol.* **21**, 256 (2020).
4. Shinkai, S. *et al.* PHi-C: deciphering Hi-C data into polymer dynamics. *NAR Genom. Bioinform.* **2**, lqaa020 (2020).
5. Shi, G. & Thirumalai, D. From Hi-C contact map to three-dimensional organization of interphase human chromosomes (HIPPS-DIMES). *Phys. Rev. X* **11**, 011051 (2021).
6. Liu, L., Kim, M. H. & Hyeon, C. Heterogeneous loop model to infer 3D chromosome structures from Hi-C. *Biophys. J.* **117**, 613–625 (2019).
7. Brandão, H. B. *et al.* Absolute looping estimator (AbLE) for calibrating Micro-C looping probabilities via polymer simulations and live-cell imaging (preprint / Micro-C calibration framework).
8. Polovnikov, K. E. *et al.* Crumpled polymer with loops recapitulates key features of chromosome organization. *Phys. Rev. X* **13**, 041029 (2023).
9. Krietenstein, N. *et al.* Ultrastructural details of mammalian chromosome architecture (4DN HFFc6 Micro-C, `4DNFI32J1C6W`). *Mol. Cell* **78**, 554–565 (2020).
10. Goel, V. Y., Huseyin, M. K. & Hansen, A. S. Region Capture Micro-C reveals coalescence of enhancers and promoters into nested microcompartments (`GSE207225`). *Nat. Genet.* **55**, 1048–1056 (2023).
11. Hsieh, T.-H. S. *et al.* Enhancer–promoter interactions and transcription are largely maintained upon acute loss of CTCF, cohesin, WAPL or YY1 (`GSE178982`). *Nat. Genet.* **54**, 1919–1932 (2022).
12. Yoon, S., Chandra, A. & Vahedi, G. Stripenn detects architectural stripes from chromatin conformation data using computer vision. *Nat. Commun.* **13**, 1602 (2022).
13. Gabriele, M. *et al.* Dynamics of CTCF- and cohesin-mediated chromatin looping revealed by live-cell imaging (*Fbn2*). *Science* **376**, 496–501 (2022).
14. Fudenberg, G. *et al.* Formation of chromosomal domains by loop extrusion. *Cell Rep.* **15**, 2038–2049 (2016).
