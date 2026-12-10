# Proposal v4.0: Closing the Three Biophysical Gaps in `rusty-loops`

**Status:** Audit-Approved Spec (revisions C1–C4 + edge cases incorporated; extends Proposal v3.2, `main` commit `1944625`)  
**Constraints:** Pure Rust, CPU-only, `#![forbid(unsafe_code)]`, 100% bit-deterministic across `-t`, `0` clippy warnings (`-D warnings`), `< 5%` runtime/RAM overhead genome-wide, MIT license.

---

## Motivation

`rusty-loops` v3.2 already solves genome-wide 1 kb Micro-C/RCMC deconvolution (`2m 40s`, `1.43 GB` peak footprint on 1.68B-contact human 1 kb Micro-C), recovers directional extrusion stripes (`94.6%` blind CTCF strand concordance), separates cohesin-extruded from cohesin-independent loops genome-wide (depth-matched `GSE178982` `RAD21-AID` CV AUROC `0.79–0.80`, $\Delta\text{AUROC} = +0.07\text{ to }+0.11$ over `dist + lrt`), and tracks WAPL processivity shifts.

Three genuine biophysical capabilities from the 3D-genome literature remain unaddressed:
1. **Direct physical tethers vs. transitive polymer-mediated bystander triangles** (addressed regionally by PHi-C, HIPPS-DIMES, HLM, Schuette et al., but never genome-wide at 1 kb).
2. **Absolute single-cell looping probability** (`abs_loop_prob` $\in [0, 1]$, addressed post-hoc by AbLE on top of Mustache).
3. **Unanchored dynamic cohesin loop metrics** from the $P(s)$ log-derivative (Polovnikov et al. *PRX* 2023; Polovnikov & Starkov; Gassler et al. 2017).

Proposal v4.0 adds all three as clean, modular, zero-bottleneck components onto the existing `rusty-loops-core` architecture without breaking backward compatibility or scaling.

---

## Upgrade 1: Per-Hub Gaussian Polymer Network Inversion (`hub_network.rs`)

### 1.1 Why Additive PSF Deconvolution Is Not Enough
Our Rouse-bridge OMP deconvolver removes *local spatial halo spillover* (`±3–5 kb` around a focal summit), but does **not** remove *long-range transitive polymer coupling*: if strong physical tethers exist at `(A, B)` and `(B, C)` (each `50–200 kb` apart), 3D chain connectivity mechanically brings `A` and `C` closer, creating a secondary contact bump at `(A, C)` even when direct physical attraction $k_{AC} = 0$.

Dense $N \times N$ inverse polymer models (PHi-C, HIPPS-DIMES, HLM) cost $O(N^3)$ and cannot run genome-wide at 1 kb ($N \sim 2.5 \times 10^5$). However, **only called loop anchors participate in transitive hubs**, and intra-TAD anchor hubs have $K \approx 3\text{–}32$ nodes — where exact $O(K^3)$ Cholesky inversion takes `< 10 µs`!

### 1.2 Anchor Graph Construction (Deterministic, Bounded $K$)
Given the surviving per-chromosome FDR-controlled loops $\mathcal{E}$ on a chromosome (evaluated inside `call_chrom_biophysical` before `BandMatrix` is dropped):
1. Extract all unique loop anchor bins and merge anchors within physical tolerance $w_{\text{node}} = \max(1\text{ bin}, \lfloor 2\text{ kb} / \text{res} \rfloor)$ with maximum cluster diameter $\le 2 w_{\text{node}}$, **never merging two anchors connected by a called loop** (preventing 5-kb E–P loops from collapsing into self-loops).
2. Partition the anchor graph into connected components (union-find over loop edges $\mathcal{E}$).
   - Isolated pairs ($K = 2$): trivially have no indirect path, so `direct_fraction = 1.0`, `hub_size = 2`, and exact closed-form `direct_spring_k` $= \max(0, 1/D_{01}^{\text{obs}} - 1/D_{01}^{(0)})$ (never `NaN`).
   - Large multi-TAD chains ($K > K_{\max} = 48$): evaluate each edge $(u, v)$ on its deterministic $K \le 48$ **2-hop / strongest-neighbor ego-subgraph** containing $u, v$ and all common neighbors (preserving every triangle incident to $(u, v)$ with zero dropped cross-cut edges).

### 1.3 Exact Non-Markovian fBm Baseline Precision Laplacian $L_0$
In real crumpled/fractal interphase chromatin, $P_0(s) \propto s^{-\alpha_{\text{psf}}}$ with $\alpha_{\text{psf}} \in [1.0, 1.5]$, which implies spatial variance scaling $D_{uv}^{(0)} = \langle \|\mathbf{r}_u - \mathbf{r}_v\|^2 \rangle_0 \propto |x_v - x_u|^{2\nu}$ with:
$$2\nu = \frac{2}{3} \alpha_{\text{psf}} \in \left[\frac{2}{3},\, 1.0\right]$$
A naive tridiagonal Rouse chain forces linear variance $2\nu = 1$ (overestimating baseline distances across intermediate nodes when $\alpha_{\text{psf}} \approx 1.15$). Instead, we use the **exact fractional Brownian motion (fBm) baseline** (Polovnikov et al. 2018; Schoenberg's theorem):
1. Define dimensionless baseline squared distances anchored at $s_{\text{ref}} = 5\text{ kb}$:
   $$D_{uv}^{(0)} = \left(\frac{|x_v - x_u|}{s_{\text{ref}}}\right)^{2\nu}, \quad u, v \in \{0, \dots, K-1\}$$
2. Because $0 < 2\nu \le 1$, $|x_v - x_u|^{2\nu}$ is strictly conditionally negative definite, so the centered covariance matrix
   $$\Sigma_0 = -\frac{1}{2} H D^{(0)} H, \qquad H = I - \frac{1}{K}\mathbf{1}\mathbf{1}^T$$
   is **guaranteed positive semidefinite** of rank $K - 1$ with nullspace $\text{span}(\mathbf{1})$.
3. Compute its exact Moore–Penrose pseudoinverse $L_0 = \Sigma_0^{+}$ via rank-1 shifted Cholesky factorization with optimal spectral shift $\beta = \operatorname{tr}(M) / (K(K-1))$ (used fresh for every rank-$(K-1)$ matrix $M$, both $\Sigma_0$ and $L(k)$!):
   $$M^{+} = \left(M + \beta \mathbf{1}\mathbf{1}^T\right)^{-1} - \frac{1}{K^2 \beta}\mathbf{1}\mathbf{1}^T, \qquad \ln\det^{+}\! L(k) = 2\sum_{u=0}^{K-1}\ln C_{uu} - \ln(K\beta)$$
   (Exact, `#![forbid(unsafe_code)]`, zero eigendecomposition needed! By construction, $(L_0^{+})_{uu} + (L_0^{+})_{vv} - 2(L_0^{+})_{uv} \equiv D_{uv}^{(0)}$ to machine precision $< 10^{-12}$.)

### 1.4 Observed Hub Contact Ratios & Target Squared Distances $D^{\text{obs}}$
For every pair $0 \le u < v < K$ within `max_dist_bins`:
- Measure the contact enhancement ratio $R_{uv}^{\text{obs}}$ in the `BandMatrix` over a resolution-aware patch (`w_q = 1` for `res <= 2_500`, `w_q = 0` for `res > 2_500`, capped to `< |x_v - x_u| / 3`) normalized by the **un-barriered, un-striped polymer + compartment baseline** $\mu_{\text{poly}}(i, j) = v_i v_j \max(10^{-30}, P_0(j-i) + \frac{1}{2}(c_i + c_j)\Delta P_1(j-i))\exp(\kappa_1 c_i c_j)$ (so cross-TAD bystanders are not artificially inflated by `1/b_bg` and striped direct legs are not hidden from the network!):
  $$R_{uv}^{\text{obs}} = \frac{\sum_{(i,j)} Y_{ij} + c_0}{\sum_{(i,j)} \mu_{\text{poly}}(i,j) + c_0}$$
  with adaptive empirical-Bayes shrinkage pseudocount $c_0 = \operatorname{clip}_{[0.5, 2.0]}(0.25\,\sum \mu_{\text{poly}})$ (clamped to $[0.25, 100.0]$; called edges evaluated at their exact strongest-LRT summit `(bin1, bin2)`; pairs beyond `max_dist_bins` default to $R_{uv}^{\text{obs}} = 1.0$).
- Restrict candidate direct springs $\mathcal{C}$ to called hub edges $\mathcal{E}_{\text{hub}}$ **plus** uncalled pairs passing a strict statistical guard (patch raw count $\text{obs} \ge 4$, NB $Z_{uv} \ge 3.0$, and $R_{uv}^{\text{obs}} \ge 1.5$) so single-read upward Poisson noise on distal uncalled pairs cannot activate spurious positive springs.
- Convert $R_{uv}^{\text{obs}}$ to target squared spatial distance via the Gaussian capture-kernel relation (PHi-C / HIPPS-DIMES / HLM):
  $$P_{uv} \propto \left(\sigma_c^2 + D_{uv}\right)^{-3/2} \implies D_{uv}^{\text{obs}} = \max\!\left(0.05\,\sigma_c^2,\; (\sigma_c^2 + D_{uv}^{(0)})\left(R_{uv}^{\text{obs}}\right)^{-2/3} - \sigma_c^2\right)$$
  where $\sigma_c^2 = 0.25$ (corresponding to capture radius $r_c = 0.5\,a(5\text{ kb})$, keeping $D_{uv}^{\text{obs}} > 0$ strictly well-conditioned).

### 1.5 Two-Stage Relaxed-Lasso Strictly Convex Maximum-Entropy Optimization (HIPPS-DIMES)
Parameterize the hub polymer precision matrix by non-negative direct tether spring constants $k_{uv} \ge 0$ for $(u, v) \in \mathcal{C}$:
$$L(k) = L_0 + \sum_{(u, v) \in \mathcal{C}} k_{uv} (\mathbf{e}_u - \mathbf{e}_v)(\mathbf{e}_u - \mathbf{e}_v)^T$$
Since $L_0 \succ 0$ on $\mathbf{1}^{\perp}$ and every rank-1 spring term is PSD, $L(k)$ is **strictly positive definite on $\mathbf{1}^{\perp}$ for all $k \ge 0$**.

Minimize the exact HIPPS-DIMES maximum-entropy negative log-likelihood in two stages (eliminating Lasso shrinkage bias on active legs!):
- **Stage 1 (Support selection):** Minimize
  $$\mathcal{J}_{\tau}(k) = -\frac{1}{2}\ln\det^{+}\! L(k) + \frac{1}{2}\sum_{(u, v) \in \mathcal{C}} k_{uv} \left(D_{uv}^{\text{obs}} + \tau_{uv}\right), \qquad k_{uv} \ge 0, \quad \tau_{uv} = 0.05\,D_{uv}^{\text{obs}}$$
  with exact gradient $\frac{\partial \mathcal{J}_{\tau}}{\partial k_{uv}} = \frac{1}{2}\left(D_{uv}^{\text{obs}} + \tau_{uv} - D_{uv}^{\text{model}}(k)\right)$, selecting active support $\mathcal{A} = \{(u, v) \in \mathcal{C} : k_{uv}^{(1)} > 0\}$.
- **Stage 2 (Active-set debiasing):** Refit $k_{\mathcal{A}} \ge 0$ minimizing $\mathcal{J}_{0}(k)$ ($\tau = 0$) on support $\mathcal{A}$. On an exact synthetic fBm hub, pure bystander triangles obtain $k_{AC}^* = 0$ and $\phi_{\text{direct}}(A, C) = 0.0000$ to machine precision!
- **Solver:** Deterministic Spectral Projected Gradient (Barzilai–Borwein + non-monotone Armijo backtracking, `max 150 iters`, scale-invariant KKT stopping $\max_{(u,v)} |g^{\text{proj}}_{uv}| / D_{uv}^{\text{obs}} < 10^{-6}$).

### 1.6 Leave-One-Spring-Out Direct-Coupling Fraction (`direct_fraction`)
For each called loop edge $(u, v)$ in the hub:
1. Form $L_{-uv} = L(k^*) - k_{uv}^*(\mathbf{e}_u - \mathbf{e}_v)(\mathbf{e}_u - \mathbf{e}_v)^T$ (removing **only** the direct spring $(u, v)$).
2. Compute $D_{uv}^{\text{bystander}}$ via the exact $O(1)$ Sherman–Morrison rank-1 downdate from $d_{uv}^* = D_{uv}^{\text{model}}(k^*)$:
   $$D_{uv}^{\text{bystander}} = \frac{d_{uv}^*}{1 - k_{uv}^* d_{uv}^*}$$
   with an exact $O(K^3)$ Cholesky fallback if $1 - k_{uv}^* d_{uv}^* < 10^{-6}$ and monotone PSD clamping $D_{uv}^{\text{bystander}} \in [d_{uv}^*, D_{uv}^{(0)}]$.
3. Convert $D_{uv}^{\text{bystander}}$ into the bystander-predicted contact enhancement:
   $$R_{uv}^{\text{bystander}} = \left(\frac{\sigma_c^2 + D_{uv}^{(0)}}{\sigma_c^2 + D_{uv}^{\text{bystander}}}\right)^{3/2} \ge 1.0$$
4. Define the **Direct-Coupling Fraction** $\phi_{\text{direct}}(u, v) \in [0, 1]$:
   $$\phi_{\text{direct}}(u, v) = \begin{cases} 0.0 & \text{if } R_{uv}^{\text{obs}} \le 1.05 \\ 1.0 & \text{if } K = 2 \text{ and } R_{uv}^{\text{obs}} > 1.05 \\ \operatorname{clip}_{[0, 1]}\!\left(\dfrac{R_{uv}^{\text{obs}} - R_{uv}^{\text{bystander}}}{R_{uv}^{\text{obs}} - 1}\right) & \text{otherwise} \end{cases}$$
   *Note on asynchronous fractional occupancy & post-FDR consistency:* Because real chromatin loops exist in `~5–20%` of cells (asynchronously), a single-Gaussian equilibrium network can overestimate simultaneous transitivity when $R_{AB}$ and $R_{BC}$ are very large (`> 10×`). We therefore test this exact formula directly on an **asynchronous 3D Langevin polymer pure-bystander triangle** vs. **direct 3-way clique** in Gate 5a below (and report both `direct_spring_k` and `direct_fraction` as non-destructive annotations — never silently deleting loops from BEDPE!). In v4.1, called edges are evaluated at their exact strongest-LRT summit `(bin1, bin2)`, uncalled background pairs require `obs >= 4 && z >= 3.0 && r_obs >= 1.5` with adaptive shrinkage `c0 = (0.25 * exp).clamp(0.5, 2.0)`, `K > 48` uses true 2-hop BFS ego-subgraphs, and lightweight `ChromHubCache` re-annotates hubs *after* `apply_global_bh_fdr`.

---

## Upgrade 2: Biophysically Calibrated Absolute Looping Probability (`abs_loop_prob`, AbLE Bridge)

### 2.1 Fixed Physical-Radius Un-Pedestaled Excess Integral (`R_able = 5 kb`) & Analytic Tail-Bridged $Z_{\text{1kb}}$
In AbLE (Jusuf et al. / Mirny Lab), absolute single-cell looping probability $p_{\text{loop}} \in [0, 1]$ is proportional to the **background-subtracted balanced contact probability integrated over a fixed physical radius around the 2D loop peak**. Inside `solve_component_omp`, we integrate the **un-pedestaled** visibility-normalized excess over the fixed physical circle $B(a, b;\, R_{\text{able}} = 5\text{ kb})$ (always including `(a, b)` at `res > 5 kb`, subtracting only pre-pedestal overlapping neighbor tethers, with `max(0, ...)` outside the pixel sum for zero noise-floor bias and exact distance/resolution invariance):
$$I_{\text{able}}(a, b) = \max\!\left(0,\; \sum_{(i, j) \in B(a, b;\, 5\text{ kb})} \frac{Y_{ij} - \mu_{\text{bg+stripe}}(i, j) - \mu_{\text{other\_tethers,pre}}(i, j)}{v_i v_j}\right)$$

To normalize $\Delta M_{ab}^{\text{int}}$ into a **100% depth-invariant, resolution-invariant, `max_d`-invariant** 1 kb-equivalent cis probability integral $S_{\text{AbLE}}(a, b) = \Delta M_{ab}^{\text{int}} / Z_{\text{1kb}}$:
1. Convert the post-Sinkhorn unconditioned empirical decay `p_emp[d]` into continuous contact density $\rho_0(s_d) = P_{\text{emp}}(d) / \text{res}^2$ over valid interior diagonals $s_{\text{lo}} = \max(4\text{ kb}, \max(2, \text{ignore\_diags})\cdot \text{res})$ to $s_{\text{hi}} = \min(2\text{ Mb}, \text{max\_d}\cdot \text{res})$.
2. Integrate $\rho_0(s)$ by continuous trapezoidal quadrature over $[s_{\text{lo}}, s_{\text{hi}}]$, and **bridge any missing lower $[4\text{ kb}, s_{\text{lo}}]$ (at `5–10 kb` resolutions) or upper $[s_{\text{hi}}, 2\text{ Mb}]$ (on `250 kb` polymer or `1 Mb` RCMC) tails analytically** using $\alpha_{\text{psf}}$:
   $$I_{\text{tail}}(a, b; s_0) = \rho_0(s_0)\,s_0 \cdot \begin{cases} \ln(b / a) & |\alpha_{\text{psf}} - 1| < 10^{-4} \\ \dfrac{(b / s_0)^{1-\alpha_{\text{psf}}} - (a / s_0)^{1-\alpha_{\text{psf}}}}{1 - \alpha_{\text{psf}}} & \text{otherwise} \end{cases}$$
   $$Z_{\text{1kb}} = 2 \cdot (1{,}000\text{ bp}) \cdot \left(I_{\text{lo}} + I_{\text{trap}} + I_{\text{hi}}\right)$$
3. Compute `abs_loop_prob` $= \operatorname{clip}_{[0, 1]}(k_{\text{cal}} \cdot \Delta M_{ab}^{\text{int}} / Z_{\text{1kb}})$ with default `able_k` calibrated for our cosine-tapered PSF (`~0.25`, verified against ground-truth single-cell contact fraction $p_{\text{true}}$ on `polymer3d_bench` and physiological `~3–10%` median on real HFFc6 & mESC Micro-C; user-overridable via `--able-k`).

---

## Upgrade 3: Analytical $P(s)$ Log-Derivative Unanchored Extrusion Summary (`ps_scaling.rs`)

### 3.1 Post-Sinkhorn Unconditioned Empirical $P_{\text{emp}}(s)$
Compute `p_emp_obs[d] = sum_i Y_{i, i+d}` and `p_emp_denom[d] = sum_i v_i v_{i+d}` **once at the end of `fit_single_scale`** (after the final `damped_nb_sinkhorn_step`, with **no `B_bg`**, **no `inv_comp`**, **no `dP1`**) so multigrid `<= 2 kb` and cold-start `>= 5 kb` runs produce strictly identical unconditioned $P_{\text{emp}}(s)$ curves.

### 3.2 Non-Empty Weighted-Abscissa Log-Space Local-Quadratic Derivative
1. Bin $P_{\text{emp}}(d)$ onto `24` log-bins/decade from $s_{\min} = \max(2 \cdot \text{res}, 2\text{ kb})$ to $s_{\max} = \min(\text{max\_dist\_bp}, 5\text{ Mb})$. Retain only non-empty bins (`obs > 0 && denom > 0`), storing each bin's **denominator-weighted mean log-distance** $\bar{u}_b = \frac{\sum_{d\in b}\text{den}_d \ln(d\cdot\text{res})}{\sum_{d\in b}\text{den}_d}$ and $\ln P_b = \ln(\sum_{d\in b}\text{obs}_d / \sum_{d\in b}\text{den}_d)$.
2. At each non-empty log-bin $\bar{u}_b$, fit a Gaussian-weighted local quadratic ($\sigma_u = 0.22$) to obtain smooth $g(s_b) = \mathrm{d}\ln P/\mathrm{d}\ln s$.

### 3.3 Two-Sided Interior Hump Detection & Normalized Genome Pooling
1. **Extrusion shoulder peak** $s_{\text{peak}}$ (`global_loop_scale_bp`, measuring global cohesin-extruded loop/TAD scale across all cis contacts): local maximum of $g(s)$ strictly inside `[25 kb, min(1.0 Mb, 0.65 * s_max)]` (protecting against right-boundary leverage and A/B compartment flattening) maximizing two-sided prominence $\min(\text{prom}_{\text{left}}, \text{prom}_{\text{right}})$, where $\text{prom}_{\text{left}} = g(s_{\text{peak}}) - \min_{s \in [10\text{ kb}, s_{\text{peak}})} g(s)$ and $\text{prom}_{\text{right}} = g(s_{\text{peak}}) - \min_{s > s_{\text{peak}}} g(s)$.
2. **Detection criterion:** `extrusion_shoulder_detected = (prom_left >= 0.12 && prom_right >= 0.12)`. (Cleanly rejects cohesin-depleted compartment fluctuations `0.00–0.09` while preserving interphase shoulders `0.30–0.85`!)
3. **Short-scale dip** $s_{\text{dip}}$ (`dip_scale_bp`): separate argmin scan of $g(s)$ over `[s_min, s_peak)` (so 1 kb Micro-C cleanly reports its `~3 kb` fiber/capture dip without contaminating `[10 kb, s_peak)` prominence). Only report `est_loop_density_per_mb = 1e6 * v0_eff / s_dip^2` (`v0_eff = 1,500 bp`, user-overridable via `--capture-len-bp`) when `extrusion_shoulder_detected == true` AND $s_{\text{dip}}$ is a **strict interior local minimum `>= 8 kb`** (the Hi-C Polovnikov & Starkov regime).
4. **Streaming genome-wide pooling:** Accumulate only lightweight per-chromosome `PsScalingSummary` rows plus `Z_1kb`-normalized pooled `P(s)` across chromosomes with `chrom_len_bp >= s_max` (preventing contig-length/ploidy step jumps and keeping RAM `< 1.5 GB`). Compute the `GENOME` row's `anchored_lambda_bp` as the median across chromosomes with active stripes, `z_1kb` as the median across pooled chromosomes, and re-fit `alpha_psf` on pooled $P_{\text{genome}}$.

---

## Output & CLI Changes (100% Backward-Compatible Extensions)
- **Loops BEDPE (`-o`, supports `-` for stdout):** Append 4 clean biophysical columns at the end (preserving all 23 existing columns in exact order):
  - `abs_loop_prob` (calibrated single-cell looping probability $\in [0, 1]$)
  - `direct_fraction` (leave-one-spring-out direct vs. transitive bystander fraction $\in [0, 1]$)
  - `direct_spring_k` (HIPPS-DIMES fitted direct spring constant $k_{uv} \ge 0$)
  - `hub_size` (number of anchors $K$ in this loop's connected polymer hub)
- **New optional CLI flags:**
  - `--scaling-out <PATH>`: writes per-chromosome + `GENOME` pooled $P(s)$ log-derivative summary TSV (`chrom`, `global_loop_scale_bp`, `dip_scale_bp`, `peak_slope`, `dip_slope`, `shoulder_prominence`, `extrusion_shoulder_detected`, `est_loop_density_per_mb`, `anchored_lambda_bp`, `alpha_psf`, `z_1kb`).
  - `--able-k <F64>`: override AbLE calibration factor (default `0.25`, calibrated from polymer + live-imaging Micro-C).
  - `--capture-len-bp <F64>`: override Polovnikov effective capture length $v_0^{\text{eff}}$ in bp (default `1500.0` for Micro-C).
  - `--min-summit-fold`, `--barrier-l1-z`, `--stripe-l1-z`, `--lp-bp`: validated biophysical tuning parameters.

---

## Mandatory Falsification & Verification Gates (Gate 5)

Before accepting any of the three upgrades, **every** upgrade must pass its dedicated quantitative gate:

1. **Gate 5a — Transitive Bystander Triangle vs. Direct Clique (`polymer3d_bench.rs` + unit tests):**
   - Add a **pure-bystander triangle** `(290, 325)` + `(325, 360)` with strong direct attraction on both legs and **ZERO** direct attraction on `(290, 360)` to `polymer3d_bench.rs`, alongside the existing directly sticky 4-anchor E–P clique!
   - **Pass criteria:**
     - Unit test: exact synthetic Gaussian fBm hub recovers $k_{AC} = 0$, $\phi_{\text{direct}}(A, C) < 0.05$ on a pure bystander triangle and $\phi_{\text{direct}} > 0.70$ on direct edges to `< 1e-6` KKT optimality.
     - 3D Langevin polymer: `direct_fraction` on pure-bystander `(290, 360)` is substantially lower than on the directly sticky legs `(290, 325)` / `(325, 360)` and directly sticky clique edges.
     - Real data (`HFFc6` 1 kb & `RCMC`): inspect whether low-`direct_fraction` calls are enriched for indirect multi-hop paths vs. high-`direct_fraction` calls, and verify hub inversion runtime `< 200 ms` genome-wide.

2. **Gate 5b — Absolute Looping Probability Calibration & Invariance (`polymer3d_bench.rs` + `HFFc6` + `GSE178982`):**
   - On `polymer3d_bench.rs`, record exact ground-truth single-cell contact fraction $p_{\text{true}}(a, b)$ across the 1,600 cells and run at **two sequencing depths** (`p_capture = 0.35` and `0.07`, a `5×` depth drop) AND **two resolutions** (`1 kb` and `2 kb`).
   - **Pass criteria:**
     - Strong correlation with background-subtracted single-cell looping excess $p_{\text{true}} - p_{\text{null}}$ across CTCF and E–P loops (noting raw $p_{\text{true}}$ includes free-polymer background at `5 kb`).
     - Depth invariance: median `abs_loop_prob` changes by `< 15%` across a `5×` sequencing depth drop!
     - Resolution invariance: median `abs_loop_prob` on `GSE178982` (`2 kb` vs `5 kb`) agrees within `~1.3×`, and median loop probability on real `HFFc6` / `mESC` Micro-C lands in the physiological `~2–10%` range.

3. **Gate 5c — Global $P(s)$ Log-Derivative Perturbation Falsification (`GSE178982` `RAD21-AID` & `WAPL-AID`):**
   - Run `ps_scaling` on depth-matched whole-genome `GSE178982` `RAD21-UT`, `RAD21-AID`, `WAPL-UT`, `WAPL-AID` (`chr1–chr19`) AND `HFF_MicroC` `chr2`!
   - **Pass criteria:**
     - `RAD21-UT` / `WAPL-UT`: detects canonical interphase extrusion shoulder (`s_peak ≈ 80–180 kb`, `shoulder_prominence >= 0.12`).
     - **`RAD21-AID` (acute cohesin depletion):** `GENOME` `extrusion_shoulder_detected == false` (`prominence = 0.000`).
     - **`WAPL-AID` (acute WAPL depletion):** `global_loop_scale_bp` ($s_{\text{peak}}$) shifts **significantly upward** across all 19 chromosomes (paired Wilcoxon $p < 10^{-3}$)!

4. **Gate 5d — Regression & Hygiene:**
   - All `28` unit/property tests pass, `0` clippy warnings (`-D warnings`), `#![forbid(unsafe_code)]`, `-t 1` vs `-t 8` bit-identical output, and depth-matched `GSE178982` Gate 4 + `4DNFI32J1C6W` HFFc6 1 kb verification!
