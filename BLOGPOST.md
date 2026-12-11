# Building `loris`: What Happens When You Replace Image-Processing Loop Callers with a Sparse Biophysical Solver in Rust?

*An experimental proof-of-concept (`v0.1.0`), a 9-variant biophysical ablation study, the empirical case for a mixed biophysical + local-2D model, honest benchmarks against `cooltools`, `Mustache`, and `Stripenn`, and a `2×2×2` factorial decomposition.*

---

## Why Build Yet Another Chromatin Loop Caller?

Standard chromatin loop callers—Juicer HiCCUPS, `cooltools dots`, Mustache, Chromosight—treat a Micro-C or Hi-C contact map as a **2D photograph of independent pixels**. That computer-vision view works remarkably well for isolated CTCF loops at 5–10 kb resolution, and if you just want fast, exact HiCCUPS parity, a pure-Rust reimplementation like [`rusty-hiccups`](https://github.com/koensci/rusty-hiccups) already runs 17–94× faster than `cooltools dots` in a fraction of the RAM.

At **500 bp – 2 kb Micro-C and RCMC resolution**, however, the "2D image" abstraction starts leaking physics in four distinct ways:

1. **TAD boundaries and extrusion stripes masquerade as focal dots.** A 2D donut filter sees elevated contact along a cohesin extrusion stripe or at the sharp corner of a TAD boundary and calls strings of "loops" where there is really a 1D barrier or directional stripe.
2. **Dense enhancer–promoter (E–P) microcompartments blind local donuts.** When two regulatory tethers sit 5–10 kb apart inside a microcompartment hub, each tether's polymer halo contaminates the other's local background window—suppressing enrichment right where chromatin biology is densest.
3. **Raw enrichment scores drift with resolution and sequencing depth.** Fold enrichment (`O/E`) at a loop summit collapses nearly in half when you coarsen a map from 2 kb to 5 kb, and inflates by >1.6× when sequencing depth drops to 30%, making cross-condition comparisons brittle.
4. **Pairwise contact maps conflate direct physical tethers with polymer bystanders.** If anchor $A$ is tethered to $B$ and $B$ is tethered to $C$, polymer chain connectivity pulls $A$ and $C$ closer in 3D space even with zero direct $A\!-\!C$ attraction.

Existing biophysical approaches (PHi-C, HIPPS-DIMES, Ising Hi-C inversion, AbLE, Polovnikov $P(s)$ log-derivative inversion) each solve one piece of this puzzle, but full 3D or inverse-polymer solvers rarely scale to $2.5 \times 10^5$ bins per chromosome at 1 kb resolution.

**`loris`** (`v0.1.0`, experimental proof-of-concept; CLI binary `rusty-loops`) started as a concrete engineering and biophysics question:

> *Can a single-pass, CPU-only, sparse Rust engine jointly fit a 1D biophysical null ($P(s)$ + directional TAD barriers + directional extrusion stripes), deconvolve 2D focal tethers with a Rouse-bridge polymer PSF, calibrate absolute looping probabilities (AbLE), and invert multi-way hub networks—genome-wide at 500 bp – 10 kb in seconds?*

And more importantly: **which pieces of that physics actually earn their keep on real data, where do simpler 2D image callers still win, and can a hybrid mixed model combine the best of both?**

---

## Inside `loris`: The Joint 1D + 2D Biophysical Model

![Joint 1D + 2D biophysical decomposition in loris](docs/figures/fig1_biophysical_decomposition.png)

Instead of scoring pixels independently against a local square donut, `loris` models raw cis contact counts $Y_{ij}$ inside a sparse banded CSR slab ($1 \le j - i \le d_{\max}$) directly as a Negative Binomial generative model:

$$
Y_{ij} \sim \mathrm{NB}\!\left(\mu_{ij},\,\phi(j-i)\right), \qquad
\mu_{ij} = \underbrace{v_i v_j\, P_0(j-i)\, e^{-\sum_{k=i}^{j-1}(\tau_L[k] + \tau_R[k])}}_{\text{1D homopolymer } P(s) \times \text{ directional TAD barriers}}
\;+\; \underbrace{v_i v_j\, S_{ij}(\gamma_+,\gamma_-,\lambda)}_{\text{1D directional extrusion stripes}}
\;+\; \underbrace{\sum_{(a,b)\in\mathcal{T}} f_{ab}\, v_i v_j\, P_0(s_{\mathrm{ref}})\,\psi_{ab}(i,j)}_{\text{2D focal tethers (Rouse-bridge PSF)}}.
$$

*(For readability, the simplified display above omits the whole-chromosome A/B compartment eigenvector modulation, the split 1D/3D insulation fraction $\eta$, and the barrier-shear factor on $\psi_{ab}(i,j)$ that are included in the full solver.)*

Every term is computed strictly on sparse nonzero banded contacts—never materializing a dense $N \times N$ matrix—in five stages per chromosome:

1. **$P(s)$ Scaling & Prony Multi-Exponential Decomposition (`O(nnz)`):** Fits an empirical contact-decay curve $P_0(s)$ plus a **12-rate Prony exponential expansion** (coupled with a 6-term compartment Taylor expansion) via ridge-stabilized Householder QR so the distal 1D barrier normalizer and its exact 106-bit double-double adjoint gradients evaluate in `O(N)` per iteration alongside an exact near-diagonal NB zone (`<= 200` bins). Simultaneously computes the genome-wide Polovnikov $P(s)$ log-derivative extrusion peak (`global_loop_scale_bp`) and explicitly detects whether an active cohesin shoulder exists (`extrusion_shoulder_detected`).
2. **Joint 1D Directional Barriers & Extrusion Stripes:** Solves for bin visibilities $v_i$, sparse L1-penalized directional TAD barriers $(\tau_L, \tau_R)$, sparse directional 3'/5' extrusion stripes $(\gamma_+, \gamma_-)$ with continuous golden-section refined extrusion processivity $\lambda$, and TAD-immune adjacent-diagonal NB overdispersion $\phi(d)$.
3. **Post-1D-Barrier SV Breakpoint Quarantine:** Before calling focal loops, scans coarse 50 kb blocks for macroscopic contiguous rearrangement jumps ($\ge 3$ contiguous anomalous blocks or detached upper-right step geometry—the opposite corner geometry of a normal TAD) so translocation/inversion corners in cancer genomes are quarantined cleanly (`--sv-out`) with zero recall loss on diploid maps.
4. **Parallel Rouse-Bridge PSF Orthogonal Matching Pursuit (OMP):** Candidate peaks are partitioned into independent connected PSF-overlap components and solved in parallel via active-set NB OMP with a distance-adaptive Rouse-bridge polymer PSF $\psi_{ab}(i,j)$ parameterized by persistence length $l_p$ (default `1500 bp`), $\pm 1$-bin snapping, leave-one-tether-out conditional profile LRT (`half_chi2 + Šidák` or deterministic Lugannani–Rice NB saddlepoint), and a deviance-split **halo-consistency filter** that excises 1-bin alignment/ligation spikes lacking a flanking polymer halo.
5. **Downstream Physical Readouts (Single Pass):**
   - **Mechanistic attribution ($\pi_{\mathrm{ext}}$):** Summit-disjoint score combining convergent barriers, anchor insulation valleys, directional stripes, local TAD-corner insulation step, and inward-vs-outward arm asymmetry to separate extrusion-associated loops from affinity/microcompartment loops.
   - **AbLE absolute looping probability (`abs_loop_prob`):** Integrates post-deconvolution excess contacts inside a fixed physical radius $R_{\mathrm{AbLE}} = 5\text{ kb}$ with exact `0.5` circle-boundary weighting, stabilizing loop strength across bin sizes and sequencing depths.
   - **Per-hub fBm Gaussian network inversion (`direct_fraction`, `direct_spring_k`):** For every multi-anchor connected hub (`hub_size >= 3`), inverts the observed contact submatrix against a fractional Brownian motion (fBm) baseline precision matrix $L = L_0(\mathrm{fBm}) + \sum k_{uv}(e_u - e_v)(e_u - e_v)^\top$ to separate direct physical tethers ($k_{uv} > 0$) from polymer-mediated bystander triangles ($k_{AC} \approx 0$).

![Core biophysical mechanisms inside loris: Rouse-bridge PSF OMP and per-hub fBm network inversion](docs/figures/fig2_psf_omp_and_hub_schematic.png)

All stages are 100% safe Rust (`#![forbid(unsafe_code)]`), streaming `.mcool`/`.cool` or `.pairs.gz` one chromosome at a time with **100% bit-for-bit deterministic output** across thread counts (`-t 1` vs `-t 8` SHA-256 verified).

---

## First Milestone (`0.0.1` Ablation Study): Which Pieces of Physics Actually Earn Their Keep?

Before touching any local 2D image-processing components, we built a **pure biophysical baseline (`loris 0.0.1`)** and ran a **9-variant leave-one-out ablation study** across 4DN HFFc6 `1 kb` (`chr2+chr17`), mESC RCMC `1 kb` & `500 bp` (`chr5+chr8`), depth-matched `GSE178982` `2 kb` (`RAD21-UT` vs `RAD21-AID`, `chr1–19`), and rearranged Ewing sarcoma ENCODE A673 (`10 kb`, 24 chroms).

![Biophysical ablation study across HFFc6, RCMC, GSE178982, and AbLE calibration](docs/figures/fig3_ablation_study.png)

| Variant (`0.0.1` baseline) | HFFc6 `1 kb` Loops | HFF `Multi>=2` F1 (P / R) | RCMC `1 kb` `±3 kb` F1 (P / R) | RCMC `500 bp` `±3 kb` F1 (P / R) | `GSE178982` `2 kb` UT / AID | $\pi_{\mathrm{ext}}$ AUROC (GSE `2 kb`) |
|---|---:|---|---:|---:|---:|---:|
| **Full `loris 0.0.1`** | 14,681 | **45.62%** (36.2 / 61.7) | 36.09% (57.0 / 26.4) | 43.82% (56.5 / 35.8) | 10,717 / 1,845 | **0.7139** |
| **w/o 1D TAD barriers** (`--barrier-l1-z 1e6`) | 20,017 *(+36%)* | **39.90%** (28.7 / 65.6) | 32.73% (51.4 / 24.0) | 41.48% (53.8 / 33.8) | **15,470 *(+44%)*** / 1,944 | 0.6998 |
| **w/o 1D stripes** (`--stripe-l1-z 1e6`) | 14,773 | 45.60% (36.1 / 62.0) | **41.32%** (62.4 / 30.9) | **44.23%** (54.8 / 37.1) | 10,623 / 1,848 | 0.7127 |
| **Pure $P(s)$ null** (no barriers & no stripes) | 21,144 *(+44%)* | 39.31% (27.8 / 66.9) | 38.29% (55.5 / 29.2) | 42.15% (52.3 / 35.3) | 15,521 / 1,952 | 0.6943 |
| **w/o multi-tether OMP** (`--max-component-tethers 1`) | 2,813 | **33.45%** (60.7 / 23.1) | **9.23%** (91.5 / 4.9) | **12.29%** (87.7 / 6.6) | 4,798 / 767 | 0.7646* |
| **w/o spike filter** (`--no-spike-filter`) | 14,679 | 45.62% (36.2 / 61.7) | 36.09% (57.0 / 26.4) | 43.82% (56.5 / 35.8) | 10,866 / 1,952 | 0.7201 |
| **w/o SV quarantine** (`--no-sv-quarantine`) | 14,684 | 45.63% (36.2 / 61.7) | 36.09% (57.0 / 26.4) | 43.82% (56.5 / 35.8) | — | — |
| **Softer PSF** (`--lp-bp 500`) | 11,531 | **47.96%** (41.8 / 56.3) | 36.68% (58.7 / 26.7) | 42.30% (52.7 / 35.3) | — | — |
| **Stiffer PSF** (`--lp-bp 5000`) | 15,481 | 41.08% (30.6 / 62.6) | 31.68% (59.2 / 21.6) | 38.88% (78.2 / 25.9) | — | — |

*\*`w/o multi-tether OMP` restricts calls to the single strongest peak per connected component (mostly isolated strong CTCF loops), losing 70–85% of recall.*

### Five Key Lessons From the `0.0.1` Ablations

1. **The two core heavy-hitters are 1D TAD barriers and iterative 2D Rouse-bridge OMP.**
   - Turning off **1D TAD barriers** hurts every single dataset: HFFc6 `1 kb` `Multi>=2` F1 drops **-5.7 pp** (`45.62% → 39.90%`) as calls inflate `+36%`, RCMC F1 drops at both `1 kb` and `500 bp`, and depth-matched `GSE178982` `RAD21-UT` calls explode **`+44%` (`10,717 → 15,470`)** while cohesin-depleted `RAD21-AID` barely moves (`1,845 → 1,944`). Nearly 5,000 extra WT calls under a pure-$P(s)$ null are cohesin-driven domain-boundary contacts rather than focal loops.
   - Disabling **iterative multi-tether OMP** collapses RCMC F1 **4×** (`36.1% → 9.2%` at `1 kb`, `43.8% → 12.3%` at `500 bp`) and drops HFFc6 matched-K `AnyAb` F1 from `25.3% → 19.9%`.
2. **The biggest surprise: naive 1D stripes partially absorbed dense RCMC E–P rows.**
   - On ultra-deep capture **RCMC `1 kb`**, disabling 1D stripes (`--stripe-l1-z 1e6`) *lifted* F1 by **`+5.2 pp`** (`36.09% → 41.32%` at `±3 kb`, `43.96% → 49.89%` at `±5 kb`) because a promoter contacting 6–10 nearby enhancers along one row/column looked partially like a short 1D stripe (`202` bogus stripes on `chr5+chr8`!).
3. **PSF width (`l_p`) trades off `1 kb` sharpness against `500 bp` capture coverage.**
   - A narrower PSF (`--lp-bp 500`) lifted HFFc6 `1 kb` F1 by `+2.34 pp` (`47.96%`) by tightening halo precision, but dropped RCMC `500 bp` F1 by `-1.52 pp` (`42.30%`) because broader microcompartment peaks lost support. The default `1500 bp` balances physical persistence length across `500 bp – 2 kb`.
4. **Safety modules (`SV quarantine` and `spike filter`) have zero recall cost on diploid maps and earn their keep on cancer genomes.**
   - Zero recall loss on diploid HFFc6 and RCMC (`370 vs 370`, `559 vs 559`), while on rearranged Ewing sarcoma **ENCODE A673 (`10 kb`, 24 chroms)** SV quarantine flags `526` rearrangement blocks and removes **`477` spurious rearrangement-corner loops** (`17,919` vs `18,396`, whole human genome in `35.7 s` and `588 MB` peak RSS).
5. **Downstream physical readouts (AbLE calibration and fBm hub inversion) genuinely outperform raw proxies.**
   - **AbLE calibration vs. raw summit O/E (`GSE178982 RAD21-UT`):** Across `2 kb → 5 kb` (`n = 5,931`), raw summit `O/E` collapses to **`0.57×`** ($\rho = 0.759$), whereas AbLE `abs_loop_prob` holds **`0.83×`** ($\rho = 0.830$). Under `30%` depth thinning (`n = 2,208`), raw `O/E` inflates **`1.62×`** ($\rho = 0.784$) while AbLE stays at **`1.22×`** ($\rho = 0.861$).
   - **Per-hub fBm network inversion (`HFFc6 1 kb`, `hub_size >= 3`):** Controlling for statistical strength in 5-fold CV logistic regression predicting antibody-supported loops (`AnyAb`), adding `direct_fraction` lifts CV AUROC from **`0.701 → 0.720`** (`0.0.1`) and **`0.694 → 0.708`** (`0.1.0`).

---

## Closing the Loop: Building the `loris 0.1.0` Mixed Model

Our `0.0.1` results pointed straight to a unifying conclusion: **neither pure 2D local callers nor a pure global-1D null is sufficient alone.**

- Pure 2D callers (`cooltools`, `rusty-hiccups`, `Mustache`) get high precision inside localized 2D microcompartment squares, but miss 1D extrusion physics and self-mask dense hubs.
- Pure 1D biophysical null + PSF OMP (`loris 0.0.1`) dominated genome-wide ranking, AbLE occupancy, and hub inversion, but left raw HFF `1 kb` precision at `36.2%` (because a 1D null cannot absorb localized 2D micro-domain pedestals), leaked bogus 1D stripes on dense RCMC rows, and trailed `cooltools insulation` on `10 kb` TAD barriers (`61.5%` vs `81.9%` CTCF).

In **`loris 0.1.0`**, we turned those exact findings into a **mixed biophysical + local-2D model**—auditing every candidate upgrade rigorously and keeping only what empirically won:

1. **Post-OMP Hybrid 2D Local Pedestal (kept — big precision win):** After OMP subtracts neighboring Rouse-bridge halos from the contact map, each surviving tether is guarded by a local 2D background combining a 7-of-8 trimmed Donut ring and the strictly interior Lower-Left (`LL`) TAD quadrant (excluding both extrusion-stripe crosshairs to preserve exact transpose symmetry, while keeping raw counts on diagonal/anti-diagonal compaction ridges). This adds HiCCUPS's TAD-corner and 2D-patch precision guard *without* self-masking clustered E–P hubs.
2. **Transverse-Ridge Contrast & Unbiased Shaft Continuity for 1D Stripes (kept — big win):** Fixed a flank-depression loophole in stripe shaft continuity, dilated focal loop halos (`±1–2 kb`) before testing stripe persistence, stopped carrying coarse `5 kb` stripes down into `1 kb` fits, and screened candidates against parallel flanking rows `±[4..12 kb]` so broad 2D domain edges cannot masquerade as thin 1D ridges. This cut bogus RCMC `1 kb` capture stripes from `202 → 12` (recovering `+4.1 pp` RCMC `1 kb` F1!) while raising HFF `chr2 10 kb` stripe CTCF occupancy from `67.4% → 95.6%` (`96.4%` strand concordance).
3. **Polymer-Normalized Sliding-Diamond TAD Barriers (kept — big win):** Decoupled `--barriers-out` from the fine-scale L1 1D null via an exact `O(nnz + n * w_bins)` sliding-diamond insulation scan normalized by the 1D polymer/compartment rate (using 106-bit double-double difference arrays, Li thresholding, and directional polarity from the 1D barrier fit). This lifted blind CTCF precision from `61.5% → 82.7%` at `10 kb` and `38.4% → 56.8%` at `1 kb` with zero impact on loop calls.
4. **Empirical-Bayes $\pi_{\mathrm{ext}}$ with Tether-Subtracted Anchor Insulation & Near-Field Asymmetry (kept):** Replaced hard zero-clamping with signed empirical-Bayes shrinkage, incorporated tether-subtracted anchor insulation valleys (deduplicated against 1D barriers), and added summit-disjoint near-field inward-vs-outward corner asymmetry—lifting `GSE178982 2 kb` AUROC from `0.7139 → 0.7576` (`0.779` within distance-matched `20–150 kb` strata) and sharpening synthetic 3D polymer CTCF vs. E–P separation to `1.00` vs. `0.05`.
5. **Distance-Stratified Spatial-Correlation Calibration (`TauProfile`, kept — big win):** Because latent spatial pixel correlation decays naturally with genomic separation $s$, interpolating Genomic-Control variance inflation $\tau(s)$ smoothly in $\ln(s)$ across 4 physical distance strata (`<50`, `50–150`, `150–400`, `>400 kb`) tightened short-range calibration while recovering long-range sensitivity—pushing HFFc6 `1 kb` past `50%` F1 (`50.11%`) and cutting synthetic 3D polymer false positives from `11 → 3` (`F1 = 0.857`, `0.0000` pure-null FPR).
6. **Fixed-Box 3-Scale PSF Selection (`--multiscale-psf`, tested & left opt-in):** A 3-scale `{0.35×, 1.0×, 2.2×} l_p` refinement inside a fixed outer support box moved F1 by `-0.15 pp` on HFF `1 kb` and `-0.70 pp` on RCMC `500 bp` once corrected for multiple testing, so we left it opt-in rather than complicating defaults.

### Before vs. After: `loris 0.0.1` → `loris 0.1.0` Mixed Model

| Benchmark | `loris 0.0.1` (Pure 1D+PSF) | **`loris 0.1.0` (Mixed Model)** | Delta |
|---|---:|---:|---|
| **HFFc6 `1 kb` `Multi>=2` Precision / F1** | `36.2%` / `45.62%` | **`47.1%` / `50.11%`** | **`+10.9 pp` Prec, `+4.49 pp` F1** |
| **HFFc6 `1 kb` `AnyAb` F1** | `32.97%` | **`34.65%`** | **`+1.68 pp`** |
| **HFFc6 `1 kb` Top-`3,419` Precision / F1** | `69.8%` / `43.79%` | **`71.3%` / `44.52%`** | **#1 of all 4 callers** (`AnyAb` P `60.5%`) |
| **HFFc6 `1 kb` Wall Time (`chr2+17`)** | `24.8 s` | **`17.4 s`** | **30% faster** (`21×` vs `cooltools`, `105×` vs `Mustache`) |
| **RCMC `1 kb` `±3 kb` / `±5 kb` F1** | `36.09%` / `43.96%` | **`38.87%` / `48.10%`** | **`+2.78` / `+4.14 pp` F1** (`chr5` `54.6%`, `57×` vs `cooltools`) |
| **RCMC `500 bp` `±3 kb` / `±5 kb` F1 (Prec)** | `43.82%` / `51.68%` (`66.2%`) | **`44.05%` / `51.67%` (`68.0%`)** | **`+1.8 pp` Prec** (`chr5` `58.5%`, `chr8` P `72.8%`) |
| **HFF `chr2` TAD Barriers (`10 kb` / `1 kb` CTCF)** | `61.5%` / `38.4%` | **`82.7%` / `56.8%`** | **`+21.2` / `+18.4 pp` CTCF** (beats/matches `cooltools`) |
| **HFF `chr2` Stripes (`10 kb` / `1 kb` CTCF)** | `67.4%` / `90.8%` | **`95.6%` / `92.4%`** (`96.4%` / `100%` strand) | **`+28.2 pp` CTCF** (beats `Stripenn` `77.6%`, `43×` faster) |
| **Depth-matched `GSE178982` `2 kb` $\pi_{\mathrm{ext}}$ AUROC** | `0.7139` | **`0.7576`** | **`+0.0437` AUROC** (`0%` zero-tie mass) |
| **3D Langevin Polymer (`polymer3d_bench`)** | Pure-null FPR `0.0000`, `9/9` TP, `11` FP (`F1=0.62`) | **Pure-null FPR `0.0000`, `9/9` TP, `3` FP (`F1=0.86`)** | **73% fewer FPs**, `0/3` spikes, **`pi_ext` `1.00` vs `0.05`**, perfect bystander inversion |

---

## Standard-Tool Benchmarks: Where `loris 0.1.0` Wins and Where It Loses

All benchmarks ran uncontended on Apple Silicon (`-t 8` / `-p 8` / `-n 8`) against unmodified standard releases: **`cooltools` 0.7.1**, **`Mustache` 1.3.3**, **`Stripenn` 1.1.65.22** (with `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1` so `Stripenn`'s 8-core `joblib` pool avoids macOS OpenCV thread oversubscription), and our pure-Rust 4-kernel HiCCUPS implementation **`rusty-hiccups` (`v0.0.2`)**. Wall times and peak RSS (in binary `GiB` / `MiB` reported as `GB` / `MB` via `/ 1024`) were measured with `/usr/bin/time -l`.

![Standard-tool precision-recall curves, runtime scaling, and 0.0.1 to 0.1.0 mixed-model upgrade](docs/figures/fig4_std_tools_and_v010.png)

### 1. Whole-Chromosome Micro-C Loops: 4DN HFFc6 `1 kb` (`chr2 + chr17` vs. `4DNFI32J1C6W`, `±5 kb`)

| Caller | Wall Time | Peak RSS | Loops | `Multi>=2` F1 (P / R) | `AnyAb` F1 | Top-`3,419` `Multi>=2` P / F1 |
|---|---:|---:|---:|---|---|---|
| **`loris 0.1.0` (Mixed Model)** | **17.4 s** | **1.16 GiB** | 9,684 | **50.11%** (47.1 / 53.6) | **34.65%** | **71.3%** / **44.52%** |
| `loris 0.0.1` *(pure 1D+PSF)* | 24.8 s | 1.21 GiB | 14,681 | 45.62% (36.2 / **61.7**) | 32.97% | 69.8% / 43.79% |
| `rusty-hiccups` (`p=5, w=10`) | **3.14 s** | 1.56 GiB | 3,490 | 42.64% (**66.3** / 31.4) | 29.13% | 67.0% / 42.56% |
| `cooltools dots` API (`p=5, w=10`)* | 363.3 s (6m 03s) | 3.53 GiB | 3,419 | 41.36% (65.1 / 30.3) | 28.43% | 65.0% / 41.36% |
| `Mustache 1.3.3` (`pt < 0.05`) | 1,838.8 s (30m 39s) | 6.98 GiB | 3,665 | 40.94% (60.9 / 30.8) | 30.70% | 63.4% / 40.76% |
| `Mustache 1.3.3` (`pt < 0.10`) | 1,838.8 s (30m 39s) | 6.98 GiB | 4,395 | 40.53% (53.9 / 32.5) | 31.66% | 63.4% / 40.76% |

*\*Ground truth is the 4D Nucleome HFFc6 multi-assay union (`4DNFI32J1C6W`, `<= 2 Mb` on `chr2+chr17`): `Multi>=2` ($N = 8{,}154$) are loops supported by $\ge 2$ orthogonal assays (Micro-C, Hi-C, CTCF ChIA-PET, RNAPII ChIA-PET, H3K4me3 PLAC-Seq); `AnyAb` ($N = 12{,}527$) are loops supported by any antibody assay (ChIA-PET or PLAC-Seq). `cooltools dots` CLI rejects `< 4 kb` resolutions, so `cooltools` uses the Python API `cooltools.dots()` with `get_kernel(10, 5, ...)`, `n_lambda_bins=50`, `lambda_bin_fdr=0.1`.*

**Takeaway:** On whole-chromosome `1 kb` Micro-C, `loris 0.1.0` beats `cooltools`, `Mustache 1.3.3`, and `rusty-hiccups` across all medium-to-high recall regimes (`Recall ≥ 20%`, including at matched `K = 3,419` and every tool's default operating point)—breaking **`50.11%` overall `Multi>=2` F1** (`+8.8 pp` over `cooltools`, `+9.2 pp` over `Mustache`; **`62.9%` F1** at the standard 4DN `±10 kb` tolerance) and **`71.3%` matched-K precision** while running **21× faster than `cooltools`** and **105× faster than `Mustache 1.3.3`** in **6.0× less RAM**. *(At ultra-low recall `< 15%`, `Mustache` and 4-kernel HiCCUPS reach slightly higher top-few-hundred precision, and `Mustache` still edges `loris` on matched-K `AnyAb` precision, `62.8%` vs `60.5%`, driven by RNAPII-only calls.)*

### 2. Targeted Microcompartments: mESC RCMC `WT_BR1` (`chr5 + chr8` vs. `MicrocompartmentLoops_PlusMin1kb.bedpe`)

| Resolution | Caller | Wall Time | Peak RSS | Loops | `±3 kb` F1 (P / R) | `±5 kb` F1 (P / R) |
|---|---|---:|---:|---:|---|---|
| **1 kb** | **`loris 0.1.0` (Mixed)** | **5.15 s** | **156 MiB** | 391 | 38.87% (59.1 / 29.0) | 48.10% (66.5 / 37.7) |
| **1 kb** | `loris 0.0.1` *(pure 1D+PSF)* | 4.20 s | 133 MiB | 370 | 36.09% (57.0 / 26.4) | 43.96% (62.2 / 34.0) |
| **1 kb** | `loris 0.0.1` (`--stripe-l1-z 1e6`) | 5.65 s | 133 MiB | 415 | 41.32% (62.4 / 30.9) | 49.89% |
| **1 kb** | `cooltools dots` API (`p=5, w=10`) | 295.5 s (4m 55s) | 2.18 GiB | 237 | 40.10% | 48.26% |
| **1 kb** | **`rusty-hiccups`** (`p=5, w=10`) | **0.25 s** | **58 MiB** | 278 | 45.44% (**93.9** / 30.0) | 54.41% |
| **1 kb** | **`Mustache 1.3.3`** (`pt < 0.10` / `< 0.05`) | 497.1 s (8m 17s) | 1.79 GiB | 521 / 384 | **57.44%** / 52.85% | **64.59%** / 60.50% |
| **500 bp** | **`loris 0.1.0` (Mixed)** | **9.86 s** | **246 MiB** | 516 | 44.05% (60.1 / 34.8) | 51.67% (68.0 / 41.7) |
| **500 bp** | `loris 0.0.1` *(pure 1D+PSF)* | 10.07 s | 240 MiB | 559 | 43.82% (56.5 / 35.8) | 51.68% (66.2 / 42.4) |
| **500 bp** | `cooltools dots` API (`p=6, w=12`) | 859.4 s (14m 19s) | 2.18 GiB | 334 | 49.72% | 59.41% |
| **500 bp** | **`rusty-hiccups`** (`p=6, w=12`) | **0.67 s** | **116 MiB** | 371 | **52.81%** (**93.0** / 36.9) | **61.88%** |
| **500 bp** | `Mustache 1.3.3` (`pt < 0.10`) | — | — | 204 | 19.62% | 22.85% |

**Honest takeaway:** Eliminating `94%` of bogus RCMC capture stripes (`202 → 12` at `1 kb`) lifted `loris 0.1.0` RCMC `1 kb` `±5 kb` F1 by **`+4.1 pp` (`43.96% → 48.10%`, matching `cooltools dots` `48.26%` while running 57× faster in 14× less RAM; `chr5` alone hits `54.6%` at `1 kb` and `58.5%` at `500 bp`)**. Still, on targeted RCMC capture maps, **dedicated 2D local callers beat `loris` on raw focal-dot F1**: `Mustache 1.3.3` hits `57.4%` (`±3 kb`) / `64.6%` (`±5 kb`) at `1 kb` (in `8m 17s`, though it drops to `22.9%` at `500 bp`), while plain 4-kernel **`rusty-hiccups`** hits `52.8%` / `61.9%` at `500 bp` in **`0.67 s`** (**1,283× faster** than `cooltools`!). Two reasons explain the gap: (i) Goel et al.'s catalog was manually annotated in HiGlass specifically for E–P microcompartments (on depth-matched `DMSO_BR1` vs `IAA_BR1` + `WT_BR2`, `69.4%` of `loris`'s in-catalog calls persist in `IAA`, while `42.3%` of non-catalog calls replicate in `WT_BR2`—roughly half vanishing in `IAA` as cohesin-dependent loops and half persisting as unannotated microcompartments), and (ii) variable-width `3–10 kb` RCMC microcompartment squares still reward dedicated 2D multi-scale contrast.

### 3. $P(s)$ Log-Derivative Scaling vs. `cooltools expected-cis`

| Dataset | `loris --scaling-out` (`global_loop_scale_bp`) | Shoulder Detected | `cooltools expected-cis` (`logbin` peak) | Agreement |
|---|---:|:---:|---:|---|
| HFFc6 `chr2` `1 kb` | **107.5 kb** | Yes | 100.1 kb | Within 7% |
| HFFc6 `chr2` `10 kb` | **110.0 kb** | Yes | 124.1 kb | Within 11% (`loris` varies <3% across 10× res) |
| mESC `RAD21-UT` `5 kb` (`chr1–19`) | **95.0 kb** | Yes | 98.1 kb | Within 3% |
| mESC `RAD21-AID` `5 kb` (`chr1–19`) | **0 bp** (none) | **No** | 1,588.1 kb *(window-edge argmax)* | `loris` cleanly rejects absent cohesin shoulder |
| mESC `WAPL-UT` `5 kb` (`chr1–19`) | **102.5 kb** | Yes | 98.1 kb | Within 4% |
| mESC `WAPL-AID` `5 kb` (`chr1–19`) | **127.5 kb** | Yes | 157.6 kb | Both cleanly shift upward on WAPL loss |

### 4. TAD Barriers vs. `cooltools insulation` (Blind ENCODE CTCF `ENCFF414XTM`)

| Dataset | Tool | Wall Time | Peak RSS | Barriers | Blind CTCF (All) | Blind CTCF (Matched Top-$K$) |
|---|---|---:|---:|---:|---:|---:|
| HFFc6 `chr2` `1 kb` (`±5 kb`) | **`loris 0.1.0 --barriers-out`** *(full pipeline)* | **12.28 s** | **1.02 GiB** | 2,545 | **56.8%** | **56.8%** ($K=2,545$) |
| HFFc6 `chr2` `1 kb` (`±5 kb`) | `cooltools insulation` (`50 kb`, Li) | 99.27 s | 2.99 GiB | 4,190 | 38.1% | 43.7% ($K=2,545$) |
| HFFc6 `chr2` `10 kb` (`±10 kb`) | **`loris 0.1.0 --barriers-out`** *(full pipeline)* | **1.21 s** | **152 MiB** | 658 | **82.7%** | **82.7%** ($K=658$) |
| HFFc6 `chr2` `10 kb` (`±10 kb`) | `cooltools insulation` (`100 kb`, Li) | 2.31 s | 1.19 GiB | 689 | 81.9% | **82.7%** ($K=658$) |

**Takeaway:** Normalizing the sliding-diamond insulation scan by `loris`'s 1D polymer/compartment rate removes A/B compartment switches that pollute raw insulation valleys—**matching `cooltools insulation` identically at `10 kb` matched-$K$ (`82.7%` vs `82.7%`, `82.7%` vs `81.9%` all, 1.9× faster, 8.0× less RAM) and outperforming it decisively at `1 kb` (`56.8%` vs `43.7%` matched-$K$ / `38.1%` all, 8.1× faster, 2.9× less RAM)**.

### 5. Directional 1D Extrusion Stripes vs. `Stripenn 1.1.65.22`

| Dataset | Tool | Wall Time | Peak RSS | Stripes | Blind ENCODE CTCF | JASPAR `MA0139.1` Strand Concordance* | `RAD21-AID` Collapse |
|---|---|---:|---:|---:|---:|---:|---:|
| HFFc6 `chr17` `10 kb` | **`loris 0.1.0 --stripes-out`** *(full pipeline)* | **0.34 s** | **65 MiB** | 116 | **97.4%** | **90.0%** ($n=10$) | — |
| HFFc6 `chr17` `10 kb` | `Stripenn` 1.1.65.22 (`-n 8`) | 26.49 s | 1.56 GiB | 57 | 77.2% | 50.0% ($n=2$) | — |
| HFFc6 `chr2` `10 kb` | **`loris 0.1.0 --stripes-out`** *(full pipeline)* | **1.21 s** | **152 MiB** | 319 | **95.6%** | **96.4%** ($n=28$) | — |
| HFFc6 `chr2` `10 kb` | `Stripenn` 1.1.65.22 (`-n 8`) | 51.48 s | 9.56 GiB | 210 | 77.6% | 86.7% ($n=15$) | — |
| HFFc6 `chr2` `1 kb` | **`loris 0.1.0 --stripes-out`** *(full pipeline)* | **12.28 s** | **1.02 GiB** | 132 | **92.4%** | **100.0%** ($n=32$) | — |
| `GSE178982` `chr1` `5 kb` *(depth-matched)* | **`loris 0.1.0 --stripes-out`** *(full pipeline)* | **1.42 s** | **153 MiB** | 26 → 0 | — | — | **100.0%** |
| `GSE178982` `chr1` `5 kb` *(depth-matched)* | `Stripenn` 1.1.65.22 (`-n 8`) | 104.94 s | **18.7 GiB** | 158 → 12 | — | — | 92.4% |

*\*`n` reports the subset of CTCF-bound stripe anchors overlapping an unambiguous single-orientation JASPAR `MA0139.1` motif within tolerance.*

**Takeaway:** On `chr2 10 kb`, `loris 0.1.0` finds **1.5× more stripes** than `Stripenn` at **`+18 pp` higher blind CTCF occupancy (`95.6%` vs `77.6%`)** and **`+10 pp` higher JASPAR strand fidelity (`96.4%` vs `86.7%`)**, running **43× faster** in **64× less RAM** (and `97.4%` CTCF on `chr17`, `78×` faster). On `chr2 1 kb`, `loris` hits **`92.4%` CTCF and `100.0%` (`32/32`) strand concordance**. On depth-matched `GSE178982 chr1 5 kb`, `loris` runs **74× faster** in **125× less RAM** (`153 MiB` vs `18.7 GiB`) with **`100.0%` (`26 → 0`) RAD21-AID collapse**, though note that `0.1.0`'s strict transverse-ridge filter is substantially more conservative on sparser `5 kb` maps (`26` vs `Stripenn`'s `158` calls).

---

## Biophysical vs. Image-Processing Contributions (`2×2×2` Factorial Ablation on `loris 0.1.0`)

Because `loris 0.1.0` combines biophysical modeling with a local 2D image-processing pedestal, a fair question is **which side actually drives performance—and whether the 2D Donut+LL pedestal makes the 1D biophysical null redundant.** Crossing all 8 combinations of **`1D` (Biophysical `Model1D` barriers + stripes)**, **`OMP` (Biophysical multi-tether Rouse-PSF deconvolution)**, and **`2D` (Image-processing post-OMP Donut+LL pedestal)** gives a clean answer:

![Biophysical vs. Image-Processing 2x2x2 Factorial Ablation](docs/figures/fig5_bio_vs_img_ablation.png)

| Variant (`1D`, `OMP`, `2D`) | HFF `1 kb` `Multi>=2` F1 (P / R) | HFF `AnyAb` F1 | HFF Top-`3,419` P* | RCMC `1 kb` `±5 kb` F1 (P) | RCMC `500 bp` `±5 kb` F1 (P) | `GSE 2 kb` UT / AID | `GSE` $\pi_{\mathrm{ext}}$ AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|
| `P(s)` only `(0,0,0)` | `28.41%` (`63.8` / `18.3`) | `16.39%` | `63.8%` | `7.92%` (`100.0`) | `11.54%` (`93.9`) | `4,480` / `723` | `0.7797` |
| `+ 2D Img only` `(0,0,1)` | `24.29%` (`68.7` / `14.8`) | `13.63%` | `68.7%` | `7.58%` (`100.0`) | `10.89%` (`93.3`) | `3,232` / `605` | `0.7859` |
| `+ 1D Bio only` `(1,0,0)` | `33.85%` (`65.7` / `22.8`) | `19.63%` | `65.7%` | `10.02%` (`86.8`) | `11.04%` (`91.8`) | `4,374` / `725` | `0.7698` |
| `1D + 2D (no OMP)` `(1,0,1)` | `29.27%` (`69.6` / `18.5`) | `16.87%` | `69.6%` | `9.06%` (`90.6`) | `10.71%` (`91.5`) | `3,008` / `609` | `0.7798` |
| `P(s) + OMP` `(0,1,0)` | `40.72%` (`29.2` / `67.1`) | `30.57%` | `68.3%` | `47.04%` (`61.6`) | `50.53%` (`61.0`) | `13,818` / `1,910` | `0.7236` |
| **`OMP + 2D Img` `(0,1,1)`** | `45.70%` (`36.7` / `60.4`) | `32.69%` | `69.3%` | `46.86%` (`65.5`) | `49.85%` (`62.9`) | `9,748` / `1,626` | `0.7471` |
| **`1D + OMP` (Pure Bio) `(1,1,0)`** | **`48.21%`** (`40.2` / `60.1`) | **`34.59%`** | **`71.2%`** | **`48.55%`** (`63.0`) | **`51.82%`** (`64.5`) | `9,998` / `1,823` | `0.7373` |
| **Full `loris 0.1.0` `(1,1,1)`** | **`50.11%`** (**`47.1`** / `53.6`) | **`34.64%`** | **`71.3%`** | `48.10%` (**`66.5`**) | `51.67%` (**`68.0`**) | **`7,524`** / **`1,572`** | **`0.7576`** |
| `0.1.0 w/o 1D barriers` | `46.00%` (`38.2` / `57.8`) | `32.73%` | `68.3%` | `45.49%` (`63.1`) | `48.70%` (`62.0`) | `9,757` / `1,622` | `0.7488` |
| `0.1.0 w/o 1D stripes` | `50.10%` (`46.9` / `53.8`) | `34.68%` | `71.4%` | `49.18%` (`68.9`) | `52.41%` (`69.1`) | `7,834` / `1,575` | `0.7554` |

*\*`HFF Top-3,419 P` evaluates the top `min(n, 3,419)` calls; the four `no-OMP` rows emit only `1,563–2,553` total loops, so their values reflect smaller-$K$ precision. In Panel C of Figure 5, `Pure Biophysical` shows `0.1.0 (1D+OMP, no 2D pedestal)` for loops and `Model1D` L1 $\tau$/$\gamma_\pm$ for barriers and stripes.*

Four takeaways stand out:

1. **Biophysics carries most of F1 and top-K ranking:** Iterative Rouse-PSF `OMP` is the #1 driver (`+20.8 pp` LOO on HFF `1 kb`, `+39–41 pp` on RCMC) and exhibits a **`+6.5 pp` `OMP × 2D` synergy** on HFF `1 kb` (at `1D=1`: without OMP, adding the 2D Donut+LL pedestal *hurts* F1 `33.9% → 29.3%`, and `28.4% → 24.3%` without `1D`, whereas with OMP it adds `+1.9 pp`). Head-to-head on top of `P(s)+OMP`, the biophysical `1D` null (`48.21%` HFF F1, `71.2%` top-`3,419` P, `48.55%`/`51.82%` RCMC) beats the `2D` image pedestal (`45.70%`, `69.3%`, `46.86%`/`49.85%`) on every dataset.
2. **The 2D pedestal does not make 1D TAD barriers redundant:** Even with both `OMP` and `2D` active, removing `1D` still drops HFF `1 kb` `Multi>=2` F1 by **`-4.41 pp`** (precision **`-10.3 pp`**), `AnyAb` F1 by **`-1.95 pp`**, top-`3,419` precision by **`-2.0 pp`**, RCMC `500 bp` F1 by **`-1.82 pp`** (`-3.0 pp` for `no_barriers`), and inflates `GSE178982 RAD21-UT` calls by **`+2,224` (`+30%`)** while `RAD21-AID` barely moves (`+54`). About **60%** of the 1D TAD-barrier F1 gain (`+4.41` of `+7.49 pp`) is orthogonal to the 2D Donut+LL pedestal. *(Candidly, nearly 100% of that loop-F1 gain comes from 1D TAD barriers; 1D stripes are loop-neutral on HFF `1 kb` and slightly conservative on RCMC—`49.18%` / `52.41%` without stripes—earning their keep as a first-class `--stripes-out` output and GSE WT noise guard.)*
3. **The 2D pedestal's unique contribution is local-patch precision cleanup:** On top of `1D + OMP`, adding `2D` boosts HFF `1 kb` precision by **`+6.8 pp`** (`+1.90 pp` F1, pruning `3,263` calls), lifts RCMC precision **`+3.5 pp`** at both `1 kb` and `500 bp`, cuts `2,474` residual `GSE` UT calls, and adds `+0.020` to `GSE` $\pi_{\mathrm{ext}}$ AUROC (`0.7373 → 0.7576`)—while adding essentially zero to top-`3,419` ranking (`71.2% → 71.3%`) or `AnyAb` F1 (`34.59% → 34.64%`). Across the full `0.0.1 → 0.1.0` HFF F1 jump (`+4.49 pp`), **`+2.59 pp` (58%)** came from `0.1.0`'s distance-stratified `TauProfile` variance calibration and **`+1.90 pp` (42%)** from the 2D pedestal.
4. **The same Biophysics × Image-Processing synergy repeats for barriers and stripes (Panel C):** On HFF `chr2`, pure biophysical `Model1D` $\tau$ (`38.4%`) and pure 2D diamond `cooltools insulation` (`38.1%`) tie at `1 kb`, whereas combining the 2D diamond with biophysical `poly_rate` normalization reaches **`56.8%`** (`+18.4 pp`). Likewise, `10 kb` stripes jump from `67.4%` (pure 1D L1 $\gamma_\pm$) and `77.6%` (pure 2D `Stripenn`) to **`95.6%`** (`96.4%` strand) when combining 1D L1 $\gamma_\pm$ with 2D halo dilation and transverse ridge contrast.

---

## Honest Caveats & What We'd Build Next

`loris 0.1.0` is an **experimental proof-of-concept**, and its remaining gaps are clear:

- **Targeted RCMC capture F1:** Even after `0.1.0`'s `+4.1 pp` `1 kb` jump (`48.10%` at `±5 kb`, matching `cooltools`), dedicated 2D callers (`rusty-hiccups` `61.9%` at `500 bp` in `0.67 s`, `Mustache 1.3.3` `64.6%` at `1 kb` in `8m 17s`) still achieve higher F1 on Goel's microcompartment-only catalog—partly due to cohesin-dependent loops outside the curated list and partly because variable-radius multi-scale PSFs remain to be built.
- **Coarse `10 kb` conventional Hi-C loops:** At `5–10 kb`, 4-kernel `rusty-hiccups` remains sharper and faster for canonical CTCF dot calling; closing the remaining long-range `>250 kb` recall gap on HFF `1 kb` (`50.1%` toward the `~62–66%` multi-resolution ceiling) would require multi-resolution `1+2+5+10 kb` fusion.
- **SV quarantine vs. neo-loop calling:** `loris` quarantines macroscopic rearrangement blocks so cancer SVs don't pollute reference cis calls (`477` quarantined on A673 `10 kb`), but calling true *neo-loops* across translocations/inversions still requires breakpoint-stitching tools like `EagleC` + `NeoLoopFinder`.
- **Equilibrium fBm prior for active extrusion:** Per-hub `direct_fraction` absorbs active extrusion into an effective spring constant $k_{uv}$ and is best used as a non-destructive ranking annotation on `hub_size >= 3` loci.

### Practical Takeaway & Quick Start

- Want a drop-in, blazing-fast 4-kernel HiCCUPS replacement at `500 bp – 10 kb`? Use **`rusty-hiccups`**.
- Want to experiment with a **mixed 1D biophysical + post-OMP 2D local solver** that delivers top-ranked `1 kb` Micro-C loops (`50.1%` F1, `71.3%` matched-K precision in `17.4 s`), canonical TAD barriers (`82.7%` at `10 kb` / `56.8%` at `1 kb` CTCF), directional extrusion stripes (`95.6%` CTCF / `96.4%` strand, `43–78×` faster and `64–125×` less RAM than `Stripenn`), $P(s)$ scaling, AbLE looping probabilities, cohesin-dependence attribution ($\pi_{\mathrm{ext}}$), and per-hub network inversion in one deterministic CPU pass? Build `loris` (`v0.1.0`, CLI binary `rusty-loops`):

```bash
cargo build --release
./target/release/rusty-loops sample.mcool::resolutions/1000 \
  -o loops.bedpe --barriers-out barriers.bed --stripes-out stripes.bed \
  --scaling-out scaling.tsv --sv-out sv_blocks.bedpe --max-dist 2000000 -t 8
```
